# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M3.2 3-Arm `GTS-IR-Net` Fast Validation Harness (`prepare-splits` + `eval-suites`).

Prepares strictly disjoint `119/30` character splits from `REGISTRY_V2` (`--mix-random 0.0`
safe), selects 15 realistic mock balance patches over lifted `FAST_OP_NUMS` combat slots,
and evaluates Arms A (`V2`/baseline), B (`V3`/no-IR-Net), and C (`GTS-IR-Net`) across:
  - Suite 0: Seen Meta 119 guard (`decks/meta.toml` subset)
  - Suite 1: Unseen 30 (`id_emb[unseen_vids] = 0`)
  - Suite 2: Day-0 2-Seen + 1-Unseen (`id_emb[unseen_vids] = 0`)
  - Suite 3: 15 Mock-Patched Cards (`FAST_OP_NUMS` runtime patch, `0` gradient steps)
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import tomllib
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from retaim_train import _retaim_native as native
from retaim_train.cuda_arena import ArenaPoolResult, _alloc_eval_host, load_eval_net, run_cuda_arena_pool
from retaim_train.gts_ir_net import load_embedded_gts_ir, load_gts_encoder_sidecar
from retaim_train.model_v9 import RetaimNetV9

REPO_ROOT = Path(__file__).resolve().parents[2]
GTS_IR_VOCAB_TOML = REPO_ROOT / "schema" / "gts_ir_vocab.toml"

COMBAT_PATCH_OPS: frozenset[str] = frozenset(
    {
        ":damage",
        ":e.increaseDamage",
        ":e.decreaseDamage",
        ":heal",
        ":drawCards",
        ":generateDice",
        ":gainEnergy",
    }
)
MIN_ONE_OPS: frozenset[str] = frozenset({":damage", ":e.increaseDamage", ":e.decreaseDamage", ":heal"})


def _toml_quote(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _write_deck_toml(path: Path, decks: list[dict[str, Any]], header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {header}", ""]
    for d in decks:
        lines.append("[[deck]]")
        lines.append(f"name = {_toml_quote(str(d.get('name', 'deck')))}")
        lines.append(f"share_code = {_toml_quote(str(d['share_code']))}")
        lines.append(f"weight = {float(d.get('weight', 1.0)):.6f}")
        tags = [str(t) for t in d.get("tags", [])]
        if tags:
            tag_items = ", ".join(_toml_quote(t) for t in tags)
            lines.append(f"tags = [{tag_items}]")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _load_toml_decks(path: Path) -> list[dict[str, Any]]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return list(raw.get("deck", []))


def _synthesize_legal_deck(
    trio: list[int],
    rng: random.Random,
    legend_ids: set[int],
    blessing_ids: set[int],
    max_attempts: int = 32,
) -> tuple[list[int], str] | None:
    legal = list(native.legal_cards_for_team(trio, True))
    if len(legal) < 16:
        return None
    for _ in range(max_attempts):
        pool = list(legal)
        rng.shuffle(pool)
        cards: list[int] = []
        counts: Counter[int] = Counter()
        has_legend = False
        has_blessing = False
        # Add pairs first for natural TCG decks, then fill singletons if needed.
        for cid in pool:
            if len(cards) >= 30:
                break
            is_leg = cid in legend_ids
            is_bls = cid in blessing_ids
            if is_leg and has_legend:
                continue
            if is_bls and has_blessing:
                continue
            if is_leg or is_bls:
                cards.append(cid)
                counts[cid] += 1
                has_legend = has_legend or is_leg
                has_blessing = has_blessing or is_bls
                continue
            if len(cards) <= 28 and counts[cid] == 0:
                cards.extend((cid, cid))
                counts[cid] += 2
        if len(cards) < 30:
            for cid in pool:
                if len(cards) >= 30:
                    break
                is_leg = cid in legend_ids
                is_bls = cid in blessing_ids
                if (is_leg and has_legend) or (is_bls and has_blessing):
                    continue
                if counts[cid] < (1 if (is_leg or is_bls) else 2):
                    cards.append(cid)
                    counts[cid] += 1
                    has_legend = has_legend or is_leg
                    has_blessing = has_blessing or is_bls
        if len(cards) != 30:
            continue
        cards.sort()
        try:
            code = native.encode_share_code_strict(trio, cards)
            return cards, code
        except ValueError:
            continue
    return None


def _stratified_select_unseen(
    catalog: list[tuple[int, int, int, list[int], list[int]]],
    unseen_count: int,
    seed: int,
) -> tuple[list[tuple[int, int, int, list[int], list[int]]], list[tuple[int, int, int, list[int], list[int]]]]:
    if unseen_count <= 0 or unseen_count >= len(catalog):
        raise ValueError(f"unseen_count ({unseen_count}) must be in 1..{len(catalog) - 1}")
    rng = random.Random(seed)
    by_elem: dict[int, list[tuple[int, int, int, list[int], list[int]]]] = defaultdict(list)
    for row in catalog:
        by_elem[int(row[1])].append(row)
    for elem in sorted(by_elem):
        by_elem[elem].sort(key=lambda r: r[0])
        rng.shuffle(by_elem[elem])

    total = len(catalog)
    alloc: dict[int, int] = {}
    remainders: list[tuple[float, int]] = []
    for elem in sorted(by_elem):
        exact = (len(by_elem[elem]) * unseen_count) / total
        base = min(len(by_elem[elem]), int(exact))
        alloc[elem] = base
        remainders.append((exact - base, elem))
    remainders.sort(key=lambda x: (-x[0], x[1]))
    left = unseen_count - sum(alloc.values())
    ri = 0
    while left > 0:
        _, elem = remainders[ri % len(remainders)]
        if alloc[elem] < len(by_elem[elem]):
            alloc[elem] += 1
            left -= 1
        ri += 1

    unseen: list[tuple[int, int, int, list[int], list[int]]] = []
    seen: list[tuple[int, int, int, list[int], list[int]]] = []
    for elem in sorted(by_elem):
        k = alloc[elem]
        unseen.extend(by_elem[elem][:k])
        seen.extend(by_elem[elem][k:])
    seen.sort(key=lambda r: r[0])
    unseen.sort(key=lambda r: r[0])
    assert len(unseen) == unseen_count
    assert len(seen) + len(unseen) == total
    return seen, unseen


def prepare_splits(
    out_dir: str | Path,
    *,
    seed: int = 42,
    unseen_count: int = 30,
    universal_path: str | Path = REPO_ROOT / "decks" / "universal_v6.toml",
    meta_path: str | Path = REPO_ROOT / "decks" / "meta.toml",
    min_eval_decks: int = 128,
    num_mock_patches: int = 15,
    suite3_max_decks: int = 256,
    narrow_count: int = 40,
    min_narrow_decks: int = 512,
) -> dict[str, Any]:
    """Generate strictly disjoint `train_119`, `train_40`, `sharp_{119,40}`, `adapt_mix`,
    `seen_meta_119`, `unseen_30`, `patch_day0_2s1u`, and `suite3_patched`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    catalog = native.playable_char_catalog()
    oid_to_vids: dict[int, list[int]] = {int(k): [int(v) for v in vs] for k, vs in native.official_id_vocab_ids().items()}
    seen_rows, unseen_rows = _stratified_select_unseen(catalog, unseen_count, seed)

    seen_chars = {int(r[0]) for r in seen_rows}
    unseen_chars = {int(r[0]) for r in unseen_rows}
    assert seen_chars.isdisjoint(unseen_chars)

    unseen_talent_ids: set[int] = set()
    unseen_vocab_ids: set[int] = set()
    for cid, _elem, cvid, sk_ids, t_ids in unseen_rows:
        unseen_vocab_ids.add(int(cvid))
        unseen_vocab_ids.update(oid_to_vids.get(int(cid), []))
        for sid in sk_ids:
            unseen_vocab_ids.update(oid_to_vids.get(int(sid), []))
        for tid in t_ids:
            unseen_talent_ids.add(int(tid))
            unseen_vocab_ids.update(oid_to_vids.get(int(tid), []))

    seen_owner_ids: set[int] = set(seen_chars)
    seen_talent_ids: set[int] = set()
    seen_vocab_ids: set[int] = set()
    for cid, _elem, cvid, sk_ids, t_ids in seen_rows:
        seen_owner_ids.add(int(cid))
        seen_vocab_ids.add(int(cvid))
        seen_vocab_ids.update(oid_to_vids.get(int(cid), []))
        for sid in sk_ids:
            seen_vocab_ids.update(oid_to_vids.get(int(sid), []))
        for tid in t_ids:
            seen_talent_ids.add(int(tid))
            seen_owner_ids.add(int(tid))
            seen_vocab_ids.update(oid_to_vids.get(int(tid), []))

    # Include 6-digit derived entity/status/summon vocab IDs (`1<cid>*` / `2<cid>*`) for unseen chars.
    unseen_prefixes = {str(c) for c in unseen_chars}
    for oid, vids in oid_to_vids.items():
        s = str(oid)
        if len(s) == 6 and s[0] in ("1", "2") and s[1:5] in unseen_prefixes:
            unseen_vocab_ids.update(vids)
    assert unseen_vocab_ids.isdisjoint(seen_vocab_ids), "unseen_vocab_ids overlapped seen_vocab_ids"

    universal_decks = _load_toml_decks(Path(universal_path))
    meta_decks = _load_toml_decks(Path(meta_path))

    train_119: list[dict[str, Any]] = []
    train_119_decoded: list[tuple[dict[str, Any], set[int], set[int]]] = []
    train_119_char_freq: Counter[int] = Counter()
    unseen_30: list[dict[str, Any]] = []
    unseen_30_codes: set[str] = set()
    patch_2s1u: list[dict[str, Any]] = []
    patch_2s1u_codes: set[str] = set()

    for d in universal_decks:
        code = str(d["share_code"])
        try:
            chars, cards = native.decode_share_code_full(code)
        except ValueError:
            continue
        c_set = {int(c) for c in chars}
        card_set = {int(c) for c in cards}
        n_unseen = len(c_set & unseen_chars)
        if n_unseen == 0 and c_set.issubset(seen_chars) and card_set.isdisjoint(unseen_talent_ids):
            train_119.append(d)
            train_119_decoded.append((d, c_set, card_set))
            for c in c_set:
                train_119_char_freq[c] += 1
        elif n_unseen == 3 and c_set.issubset(unseen_chars):
            if code not in unseen_30_codes:
                unseen_30.append(d)
                unseen_30_codes.add(code)
        elif n_unseen == 1 and len(c_set & seen_chars) == 2 and code not in patch_2s1u_codes:
            patch_2s1u.append(d)
            patch_2s1u_codes.add(code)

    if len(train_119) < 100:
        raise RuntimeError(f"train_119 too small ({len(train_119)} < 100) from {universal_path}")

    # Hard startup disjointness assertion on train_119.
    for d in train_119:
        chars, cards = native.decode_share_code_full(str(d["share_code"]))
        assert {int(c) for c in chars}.isdisjoint(unseen_chars), "unseen char leaked into train_119"
        assert {int(c) for c in cards}.isdisjoint(unseen_talent_ids), "unseen talent leaked into train_119"

    seen_meta_119: list[dict[str, Any]] = []
    for d in meta_decks:
        try:
            chars, cards = native.decode_share_code_full(str(d["share_code"]))
        except ValueError:
            continue
        if {int(c) for c in chars}.issubset(seen_chars) and {int(c) for c in cards}.isdisjoint(unseen_talent_ids):
            seen_meta_119.append(d)
    if not seen_meta_119:
        seen_meta_119 = list(train_119[: min(32, len(train_119))])

    # Supplement `unseen_30` and `patch_day0_2s1u` up to `min_eval_decks` deterministically.
    legend_raw, blessing_raw = native.singleton_card_ids()
    legend_ids = {int(x) for x in legend_raw}
    blessing_ids = {int(x) for x in blessing_raw}
    unseen_list = sorted(unseen_chars)
    seen_list = sorted(seen_chars)

    attempts = 0
    while len(unseen_30) < min_eval_decks and attempts < min_eval_decks * 12:
        attempts += 1
        trio = sorted(rng.sample(unseen_list, 3))
        syn = _synthesize_legal_deck(trio, rng, legend_ids, blessing_ids)
        if syn is None:
            continue
        _cards, code = syn
        if code not in unseen_30_codes:
            unseen_30_codes.add(code)
            unseen_30.append(
                {
                    "name": f"synth-unseen30-{len(unseen_30)}",
                    "share_code": code,
                    "weight": 1.0,
                    "tags": ["m3.2", "unseen_30", "synth"],
                }
            )

    attempts = 0
    while len(patch_2s1u) < min_eval_decks and attempts < min_eval_decks * 12:
        attempts += 1
        trio = sorted(rng.sample(seen_list, 2) + [rng.choice(unseen_list)])
        syn = _synthesize_legal_deck(trio, rng, legend_ids, blessing_ids)
        if syn is None:
            continue
        _cards, code = syn
        if code not in patch_2s1u_codes:
            patch_2s1u_codes.add(code)
            patch_2s1u.append(
                {
                    "name": f"synth-2s1u-{len(patch_2s1u)}",
                    "share_code": code,
                    "weight": 1.0,
                    "tags": ["m3.2", "patch_2s1u", "synth"],
                }
            )

    # Select `num_mock_patches` distinct combat FastOp slots owned by seen chars/talents.
    slots = native.fast_op_num_slots()
    cand_slots: list[tuple[int, int, int, int, int, str, int]] = []
    for slot_idx, (owner_id, skill_id, sub_id, _hook_idx, _op_idx, op_name, default_val) in enumerate(slots):
        oid = int(owner_id)
        if oid not in seen_owner_ids:
            continue
        if op_name not in COMBAT_PATCH_OPS:
            continue
        if int(default_val) < 1:
            continue
        cand_slots.append((slot_idx, oid, int(skill_id), int(sub_id), int(default_val), str(op_name), train_119_char_freq.get(oid, 0)))

    # Prefer seen characters with high frequency in `train_119`, deterministic tie-break.
    cand_slots.sort(key=lambda r: (-r[6], r[1], r[2], r[0]))
    seen_pairs: set[tuple[int, int]] = set()
    mock_patches: list[dict[str, Any]] = []
    patched_owners: set[int] = set()
    for slot_idx, oid, sid, sub_id, old_val, op_name, freq in cand_slots:
        if len(mock_patches) >= num_mock_patches:
            break
        pair_key = (oid, sid)
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        want_buff = (len(mock_patches) % 2) == 0
        min_val = 1 if op_name in MIN_ONE_OPS else 0
        if want_buff:
            delta = 2 if (len(mock_patches) % 4 == 0 and op_name == ":damage") else 1
            new_val = old_val + delta
        else:
            if old_val - 1 >= min_val:
                new_val = old_val - 1
            else:
                new_val = old_val + 1
        vids = sorted(set(oid_to_vids.get(sid, []) + oid_to_vids.get(oid, [])))
        mock_patches.append(
            {
                "slot_idx": slot_idx,
                "owner_id": oid,
                "skill_id": sid,
                "sub_id": sub_id,
                "op_name": op_name,
                "old_val": old_val,
                "new_val": new_val,
                "delta": new_val - old_val,
                "train_119_freq": freq,
                "vocab_ids": vids,
            }
        )
        patched_owners.add(oid)

    if len(mock_patches) < num_mock_patches:
        raise RuntimeError(
            f"Could only find {len(mock_patches)} distinct seen combat FastOp slots (< {num_mock_patches})"
        )

    # Select up to `suite3_max_decks` decks containing at least one patched char or talent card.
    suite3_decks: list[dict[str, Any]] = []
    for d, c_set, card_set in train_119_decoded:
        if (c_set & patched_owners) or (card_set & patched_owners):
            suite3_decks.append(d)
            if len(suite3_decks) >= suite3_max_decks:
                break
    if not suite3_decks:
        raise RuntimeError("No decks in train_119 reference any selected mock-patch owner_id")

    # Select nested `narrow_count` subset strictly inside `seen_chars` by `train_119`
    # character frequency (deterministic, outcome-blind) so `train_40` & `sharp_40` match
    # `train_119`'s real community deck distribution (avoiding random-synth quality confounds).
    if narrow_count <= 0 or narrow_count >= len(seen_chars):
        raise ValueError(f"narrow_count ({narrow_count}) must be in 1..{len(seen_chars) - 1}")
    ranked_seen = sorted(seen_chars, key=lambda c: (-train_119_char_freq.get(c, 0), c))
    narrow_chars = set(ranked_seen[:narrow_count])
    assert narrow_chars.issubset(seen_chars) and narrow_chars.isdisjoint(unseen_chars)
    narrow_list = sorted(narrow_chars)

    train_40: list[dict[str, Any]] = []
    train_40_codes: set[str] = set()
    train_40_real_count = 0
    train_40_synth_count = 0
    for d, c_set, card_set in train_119_decoded:
        if c_set.issubset(narrow_chars) and card_set.isdisjoint(unseen_talent_ids):
            code = str(d["share_code"])
            if code not in train_40_codes:
                train_40.append(d)
                train_40_codes.add(code)
                train_40_real_count += 1
    attempts = 0
    while len(train_40) < min_narrow_decks and attempts < min_narrow_decks * 20:
        attempts += 1
        trio = sorted(rng.sample(narrow_list, 3))
        syn = _synthesize_legal_deck(trio, rng, legend_ids, blessing_ids)
        if syn is None:
            continue
        _cards, code = syn
        if code not in train_40_codes:
            train_40_codes.add(code)
            train_40.append(
                {
                    "name": f"synth-train40-{len(train_40)}",
                    "share_code": code,
                    "weight": 1.0,
                    "tags": ["exp11.3b", "train_40", "synth"],
                }
            )
            train_40_synth_count += 1
    if len(train_40) < min_narrow_decks:
        raise RuntimeError(f"train_40 could only reach {len(train_40)} (< {min_narrow_decks}) decks")

    # Build non-leaking sharp pools (`sharp_119`, `sharp_40`) with >= 32 decks each when available.
    def _supplement_sharp(
        base: list[dict[str, Any]],
        fallback_pool: list[dict[str, Any]],
        target_min: int = 32,
    ) -> list[dict[str, Any]]:
        out_sharp: list[dict[str, Any]] = []
        used: set[str] = set()
        for d in base:
            code = str(d["share_code"])
            if code not in used:
                out_sharp.append(d)
                used.add(code)
        ranked = sorted(fallback_pool, key=lambda d: (-float(d.get("weight", 1.0)), str(d["share_code"])))
        for d in ranked:
            if len(out_sharp) >= target_min:
                break
            code = str(d["share_code"])
            if code not in used:
                out_sharp.append(d)
                used.add(code)
        return out_sharp

    def _deck_quality(pool_decks: list[dict[str, Any]]) -> dict[str, float | int]:
        real_c = 0
        synth_c = 0
        real_w = 0.0
        total_w = 0.0
        for d in pool_decks:
            w = float(d.get("weight", 1.0))
            total_w += w
            if "synth" in [str(t) for t in d.get("tags", [])]:
                synth_c += 1
            else:
                real_c += 1
                real_w += w
        return {
            "real_count": real_c,
            "synth_count": synth_c,
            "real_weight_frac": (real_w / total_w) if total_w > 0.0 else 0.0,
        }

    sharp_119 = _supplement_sharp(seen_meta_119, train_119, target_min=min(32, len(train_119)))
    seen_meta_40 = [
        d
        for d in seen_meta_119
        if {int(c) for c in native.decode_share_code_full(str(d["share_code"]))[0]}.issubset(narrow_chars)
    ]
    sharp_40 = _supplement_sharp(seen_meta_40, train_40, target_min=min(32, len(train_40)))

    # Hard disjointness assertions across all training & sharp pools.
    for pool_name, pool_decks, req_sub in (
        ("train_119", train_119, seen_chars),
        ("sharp_119", sharp_119, seen_chars),
        ("train_40", train_40, narrow_chars),
        ("sharp_40", sharp_40, narrow_chars),
    ):
        for d in pool_decks:
            chars, cards = native.decode_share_code_full(str(d["share_code"]))
            c_set = {int(c) for c in chars}
            card_set = {int(c) for c in cards}
            assert c_set.isdisjoint(unseen_chars), f"unseen char leaked into {pool_name}"
            assert card_set.isdisjoint(unseen_talent_ids), f"unseen talent leaked into {pool_name}"
            assert c_set.issubset(req_sub), f"out-of-subset char leaked into {pool_name}"

    # Build exact 50/25/25 `adapt_mix.toml` (uniform intra-group weights) scaled so every
    # deck weight >= 0.05 (above `DeckPool`'s 0.01 clamp). Fail closed if any group is empty.
    adapt_groups = [
        ("seen_meta_119", seen_meta_119, 0.50),
        ("unseen_30", unseen_30, 0.25),
        ("patch_day0_2s1u", patch_2s1u, 0.25),
    ]
    for gname, gdecks, _ in adapt_groups:
        if not gdecks:
            raise RuntimeError(f"adapt_mix group {gname!r} is empty")
    scale = max([1.0] + [0.05 * len(g) / m for _, g, m in adapt_groups])
    adapt_mix: list[dict[str, Any]] = []
    adapt_seen_codes: set[str] = set()
    for gname, grp_decks, grp_mass in adapt_groups:
        per_w = (grp_mass * scale) / len(grp_decks)
        for d in grp_decks:
            code = str(d["share_code"])
            if code in adapt_seen_codes:
                raise RuntimeError(f"duplicate share_code across adapt_mix in group {gname!r}")
            adapt_seen_codes.add(code)
            copied = dict(d)
            copied["weight"] = per_w
            adapt_mix.append(copied)

    _write_deck_toml(out / "train_119.toml", train_119, "M3.2 disjoint training pool (119 seen chars, 0 unseen talents)")
    _write_deck_toml(out / "train_40.toml", train_40, f"Exp 11.3-B narrow training pool ({narrow_count} chars ⊂ seen_119, 0 unseen talents)")
    _write_deck_toml(out / "sharp_119.toml", sharp_119, "Exp 11.3-B leak-free sharp pool for train_119")
    _write_deck_toml(out / "sharp_40.toml", sharp_40, f"Exp 11.3-B leak-free sharp pool for train_{narrow_count}")
    _write_deck_toml(out / "adapt_mix.toml", adapt_mix, "Exp 11.3-B 50/25/25 adaptation mix (seen_meta_119/unseen_30/2s1u)")
    _write_deck_toml(out / "seen_meta_119.toml", seen_meta_119, "M3.2 Suite 0 seen meta guard pool")
    _write_deck_toml(out / "unseen_30.toml", unseen_30, "M3.2 Suite 1 held-out 30-unseen-char pool")
    _write_deck_toml(out / "patch_day0_2s1u.toml", patch_2s1u, "M3.2 Suite 2 Day-0 2-seen + 1-unseen pool")
    _write_deck_toml(out / "suite3_patched.toml", suite3_decks, "M3.2 Suite 3 mock-patched 15-card pool")

    manifest: dict[str, Any] = {
        "seed": seed,
        "total_playable_chars": len(catalog),
        "narrow_count": narrow_count,
        "seen_chars": sorted(seen_chars),
        "narrow_40_chars": sorted(narrow_chars),
        "unseen_chars": sorted(unseen_chars),
        "unseen_talent_ids": sorted(unseen_talent_ids),
        "unseen_vocab_ids": sorted(unseen_vocab_ids),
        "counts": {
            "train_119": len(train_119),
            "train_40": len(train_40),
            "train_40_real": train_40_real_count,
            "train_40_synth": train_40_synth_count,
            "sharp_119": len(sharp_119),
            "sharp_40": len(sharp_40),
            "seen_meta_40": len(seen_meta_40),
            "adapt_mix": len(adapt_mix),
            "seen_meta_119": len(seen_meta_119),
            "unseen_30": len(unseen_30),
            "patch_day0_2s1u": len(patch_2s1u),
            "suite3_patched": len(suite3_decks),
        },
        "split_quality": {
            "train_119": _deck_quality(train_119),
            "train_40": _deck_quality(train_40),
            "sharp_119": _deck_quality(sharp_119),
            "sharp_40": _deck_quality(sharp_40),
        },
        "mock_patches": mock_patches,
        "files": {
            "train_119": str(out / "train_119.toml"),
            "train_40": str(out / "train_40.toml"),
            "sharp_119": str(out / "sharp_119.toml"),
            "sharp_40": str(out / "sharp_40.toml"),
            "adapt_mix": str(out / "adapt_mix.toml"),
            "seen_meta_119": str(out / "seen_meta_119.toml"),
            "unseen_30": str(out / "unseen_30.toml"),
            "patch_day0_2s1u": str(out / "patch_day0_2s1u.toml"),
            "suite3_patched": str(out / "suite3_patched.toml"),
        },
    }
    (out / "splits_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _ckpt_stem(path: str | Path) -> str:
    s = str(path)
    return s.removesuffix(".safetensors")


def _zero_id_emb_copy(net: RetaimNetV9, vocab_ids: list[int]) -> RetaimNetV9:
    cloned = copy.deepcopy(net).eval()
    v_cap = int(cloned.id_emb.weight.shape[0])
    valid_ids = [int(v) for v in vocab_ids if 0 < int(v) < v_cap]
    if valid_ids:
        with torch.no_grad():
            idx = torch.tensor(valid_ids, dtype=torch.long, device=cloned.id_emb.weight.device)
            cloned.id_emb.weight.index_fill_(0, idx, 0.0)
    return cloned


def _load_op_name_to_id(vocab_toml: Path = GTS_IR_VOCAB_TOML) -> dict[str, int]:
    raw = tomllib.loads(vocab_toml.read_text(encoding="utf-8"))
    ops = raw.get("ops", {})
    return {str(name): int(op_id) for op_id, name in ops.items()}


def _rebake_arm_c_for_patches(
    arm_c_ckpt: str | Path,
    arm_c_net: RetaimNetV9,
    patches: list[dict[str, Any]],
    device: torch.device,
) -> tuple[RetaimNetV9, list[int], int, float]:
    """Rebake Arm C `gts_sem.weight` in-memory (`0` grad steps) for the 15 mock-patched slots."""
    stem = _ckpt_stem(arm_c_ckpt)
    sidecar = Path(f"{stem}.gts_encoder.safetensors")
    if not sidecar.exists():
        raise FileNotFoundError(f"Arm C GTS-IR sidecar not found: {sidecar}")
    ir_data = load_embedded_gts_ir()
    enc, _row_hashes, _meta = load_gts_encoder_sidecar(sidecar, device=device, ir_data=ir_data)
    enc.eval()

    op_name_to_id = _load_op_name_to_id()
    op_nums = ir_data.op_nums.clone()
    op_ids = ir_data.op_id
    v_act = ir_data.v_act

    patched_vids_set: set[int] = set()
    slots_updated = 0
    for p in patches:
        vids = [int(v) for v in p["vocab_ids"] if 0 < int(v) < v_act]
        patched_vids_set.update(vids)
        target_op_id = op_name_to_id.get(str(p["op_name"]), 0)
        old_val = float(p["old_val"])
        new_val = float(p["new_val"])
        for vid in vids:
            matched_vid = 0
            if target_op_id > 0:
                for k in range(ir_data.k_ops):
                    if int(op_ids[vid, k].item()) != target_op_id:
                        continue
                    for j in range(ir_data.num_vals):
                        if abs(float(op_nums[vid, k, j].item()) - old_val) < 1e-5:
                            op_nums[vid, k, j] = new_val
                            matched_vid += 1
            if matched_vid == 0:
                for k in range(ir_data.k_ops):
                    if int(op_ids[vid, k].item()) <= 0:
                        continue
                    for j in range(ir_data.num_vals):
                        if abs(float(op_nums[vid, k, j].item()) - old_val) < 1e-5:
                            op_nums[vid, k, j] = new_val
                            matched_vid += 1
            slots_updated += matched_vid

    enc.ir_op_nums.copy_(op_nums.to(device=device))
    with torch.no_grad():
        new_sem = enc(arm_c_net.static_sem.to(device=device), ir_slot_dropout=0.0, return_hidden=False)
        assert isinstance(new_sem, torch.Tensor)

    patched_vids = sorted(patched_vids_set)
    patched_net = _zero_id_emb_copy(arm_c_net, patched_vids).to(device).eval()
    with torch.no_grad():
        old_slice = patched_net.gts_sem.weight[:v_act].float()
        new_slice = new_sem[:v_act].to(device=device, dtype=torch.float32)
        sem_diff = float((new_slice - old_slice).norm(dim=-1).max().item())
        patched_net.gts_sem.weight[:v_act].copy_(new_slice.to(dtype=patched_net.gts_sem.weight.dtype))
    return patched_net, patched_vids, slots_updated, sem_diff


@torch.no_grad()
def _measure_policy_prob_shift(
    net_rebaked: RetaimNetV9,
    net_stale: RetaimNetV9,
    decks_path: str,
    fast_op_patches: list[tuple[int, int]],
    device: torch.device,
    *,
    num_states: int = 128,
    seed: int = 42,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    n = max(2, num_states + (num_states % 2))
    env = native.PyBatchEnv.paired_eval(n, seed, decks_path)
    if fast_op_patches:
        env.patch_fast_op_nums(fast_op_patches)
    buf, ptrs = _alloc_eval_host(n)
    env.encode_all_into_ptrs(ptrs)
    obs_t = buf["obs"].to(device)
    tok_t = buf["tok"].to(device)
    eq_t = buf["eq"].to(device)
    msk_t = buf["mask"].to(device)
    md_t = buf["my_deck"].to(device)

    use_amp = amp_dtype is not None and device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        lp_r, _ = net_rebaked.forward_search(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)
        lp_s, _ = net_stale.forward_search(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)

    m_bool = msk_t > 0.5
    pr = torch.where(m_bool, torch.exp(lp_r.float()), torch.zeros_like(lp_r, dtype=torch.float32))
    ps = torch.where(m_bool, torch.exp(lp_s.float()), torch.zeros_like(lp_s, dtype=torch.float32))
    diff = (pr - ps).abs()
    l1_per_state = diff.sum(dim=-1)
    return {
        "num_states": float(n),
        "mean_abs_prob_shift": float(diff.mean().item()),
        "mean_l1_prob_shift": float(l1_per_state.mean().item()),
        "mean_tv_shift": float((0.5 * l1_per_state).mean().item()),
        "argmax_change_frac": float((lp_r.argmax(dim=-1) != lp_s.argmax(dim=-1)).float().mean().item()),
    }


def _res_dict(r: ArenaPoolResult) -> dict[str, Any]:
    return asdict(r)


def _render_md_report(report: dict[str, Any]) -> str:
    lines = [
        "# M3.2 `GTS-IR-Net` 3-Arm Fast Validation Report",
        "",
        f"- Games/pair-match: `{report['games_per_match']}` | Seed: `{report['seed']}` | Device: `{report['device']}`",
        (
            f"- Suite 3 rebake: `{report['suite3_rebake']['slots_updated']}` IR slots updated, "
            f"`max_row_l2_diff={report['suite3_rebake']['sem_max_row_l2_diff']:.6f}`, "
            f"`mean_tv_shift={report['suite3_policy_shift']['mean_tv_shift']:.6f}`, "
            f"`argmax_change={report['suite3_policy_shift']['argmax_change_frac'] * 100:.2f}%`"
        ),
        "",
        "| Suite | Matchup | Score | Elo Δ | 95% Elo CI | W-L-D | ECE(A) |",
        "| --- | --- | ---: | ---: | --- | --- | ---: |",
    ]
    for suite_key, suite_vals in report["suites"].items():
        for match_key, rec in suite_vals.items():
            ci = rec["paired_elo_ci_95"]
            ece_a = f"{rec['ece_a']:.4f}" if rec["ece_a"] is not None else "n/a"
            lines.append(
                f"| {suite_key} | {match_key} | {rec['a_score'] * 100:.2f}% | "
                f"{rec['elo_delta']:+.1f} | [{ci[0]:+.1f}, {ci[1]:+.1f}] | "
                f"{rec['a_wins']}-{rec['a_losses']}-{rec['draws']} | {ece_a} |"
            )
    lines.append("")
    lines.append("## Gate Summary")
    lines.append("")
    for gk, gv in report["gates"].items():
        status = "PASS" if gv["pass"] else "FAIL"
        lines.append(f"- **{gk}**: `{status}` — {gv['detail']}")
    return "\n".join(lines) + "\n"


def eval_suites(
    arm_a_ckpt: str | Path,
    arm_b_ckpt: str | Path,
    arm_c_ckpt: str | Path,
    splits_dir: str | Path,
    *,
    games: int = 1024,
    device_str: str = "cuda",
    seed: int = 42,
    out_path: str | Path,
    md_out: str | Path | None = None,
    prob_shift_states: int = 128,
) -> dict[str, Any]:
    """Run Suites 0..3 across Arms A/B/C and evaluate M3.2 decision gates."""
    device = torch.device(device_str)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None

    net_a, arch_a = load_eval_net(arm_a_ckpt, device)
    net_b, arch_b = load_eval_net(arm_b_ckpt, device)
    net_c, arch_c = load_eval_net(arm_c_ckpt, device)
    if not (isinstance(net_a, RetaimNetV9) and isinstance(net_b, RetaimNetV9) and isinstance(net_c, RetaimNetV9)):
        raise TypeError(f"M3.2 expects v9 checkpoints, got archs=({arch_a}, {arch_b}, {arch_c})")

    splits_p = Path(splits_dir)
    manifest = json.loads((splits_p / "splits_manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    unseen_vids = [int(v) for v in manifest["unseen_vocab_ids"]]
    patches = list(manifest["mock_patches"])
    fast_op_patches = [(int(p["slot_idx"]), int(p["new_val"])) for p in patches]

    # Suite 0: Seen Meta 119 guard (full embeddings intact).
    s0_ca = run_cuda_arena_pool(net_c, net_a, device, files["seen_meta_119"], "s0_c_vs_a", games, seed, amp_dtype)
    s0_cb = run_cuda_arena_pool(net_c, net_b, device, files["seen_meta_119"], "s0_c_vs_b", games, seed + 1, amp_dtype)
    s0_ba = run_cuda_arena_pool(net_b, net_a, device, files["seen_meta_119"], "s0_b_vs_a", games, seed + 2, amp_dtype)

    # Suites 1 & 2: zero `id_emb[unseen_vocab_ids]` on all 3 arms.
    a_u = _zero_id_emb_copy(net_a, unseen_vids).to(device)
    b_u = _zero_id_emb_copy(net_b, unseen_vids).to(device)
    c_u = _zero_id_emb_copy(net_c, unseen_vids).to(device)

    s1_ca = run_cuda_arena_pool(c_u, a_u, device, files["unseen_30"], "s1_c_vs_a", games, seed + 10, amp_dtype)
    s1_cb = run_cuda_arena_pool(c_u, b_u, device, files["unseen_30"], "s1_c_vs_b", games, seed + 11, amp_dtype)
    s1_ba = run_cuda_arena_pool(b_u, a_u, device, files["unseen_30"], "s1_b_vs_a", games, seed + 12, amp_dtype)

    s2_ca = run_cuda_arena_pool(c_u, a_u, device, files["patch_day0_2s1u"], "s2_c_vs_a", games, seed + 20, amp_dtype)
    s2_cb = run_cuda_arena_pool(c_u, b_u, device, files["patch_day0_2s1u"], "s2_c_vs_b", games, seed + 21, amp_dtype)
    s2_ba = run_cuda_arena_pool(b_u, a_u, device, files["patch_day0_2s1u"], "s2_b_vs_a", games, seed + 22, amp_dtype)

    # Suite 3: 15 Mock-Patched Cards (`FAST_OP_NUMS` runtime patch + Day-0 `id_emb[patched]=0` + 0-grad rebake).
    c_rebaked, patched_vids, slots_updated, sem_diff = _rebake_arm_c_for_patches(
        arm_c_ckpt, net_c, patches, device
    )
    c_stale = _zero_id_emb_copy(net_c, patched_vids).to(device)
    b_s3 = _zero_id_emb_copy(net_b, patched_vids).to(device)
    a_s3 = _zero_id_emb_copy(net_a, patched_vids).to(device)

    s3_cs = run_cuda_arena_pool(
        c_rebaked,
        c_stale,
        device,
        files["suite3_patched"],
        "s3_c_rebaked_vs_stale",
        games,
        seed + 30,
        amp_dtype,
        fast_op_patches=fast_op_patches,
    )
    s3_cb = run_cuda_arena_pool(
        c_rebaked,
        b_s3,
        device,
        files["suite3_patched"],
        "s3_c_rebaked_vs_b",
        games,
        seed + 31,
        amp_dtype,
        fast_op_patches=fast_op_patches,
    )
    s3_ca = run_cuda_arena_pool(
        c_rebaked,
        a_s3,
        device,
        files["suite3_patched"],
        "s3_c_rebaked_vs_a",
        games,
        seed + 32,
        amp_dtype,
        fast_op_patches=fast_op_patches,
    )
    shift_stats = _measure_policy_prob_shift(
        c_rebaked,
        c_stale,
        files["suite3_patched"],
        fast_op_patches,
        device,
        num_states=prob_shift_states,
        seed=seed + 40,
        amp_dtype=amp_dtype,
    )

    gates = {
        "G1_unseen_30": {
            "pass": (s1_ca.elo_delta >= 45.0) and (s1_cb.elo_delta >= 20.0),
            "detail": f"C vs A={s1_ca.elo_delta:+.1f} (>=+45), C vs B={s1_cb.elo_delta:+.1f} (>=+20)",
        },
        "G2_day0_2s1u": {
            "pass": (s2_ca.elo_delta >= 25.0) and (s2_cb.paired_elo_ci_95[0] > 0.0),
            "detail": f"C vs A={s2_ca.elo_delta:+.1f} (>=+25), C vs B CI_lo={s2_cb.paired_elo_ci_95[0]:+.1f} (>0)",
        },
        "G3_mock_patch_15": {
            "pass": (s3_cs.elo_delta >= 15.0) and (s3_ca.elo_delta >= 15.0) and (shift_stats["mean_abs_prob_shift"] > 0.0),
            "detail": (
                f"C_rebaked vs stale={s3_cs.elo_delta:+.1f} (>=+15), vs A={s3_ca.elo_delta:+.1f} (>=+15), "
                f"mean_abs_prob_shift={shift_stats['mean_abs_prob_shift']:.6f}"
            ),
        },
        "G4_seen_meta_guard": {
            "pass": (s0_ca.elo_delta >= -5.0) and (s0_ca.ece_a is None or s0_ca.ece_a <= 0.035),
            "detail": f"C vs A={s0_ca.elo_delta:+.1f} (>=-5), ECE(C)={s0_ca.ece_a}",
        },
    }

    report: dict[str, Any] = {
        "arms": {"a": str(arm_a_ckpt), "b": str(arm_b_ckpt), "c": str(arm_c_ckpt)},
        "games_per_match": games,
        "seed": seed,
        "device": device_str,
        "suite3_rebake": {
            "patched_vocab_count": len(patched_vids),
            "slots_updated": slots_updated,
            "sem_max_row_l2_diff": sem_diff,
        },
        "suite3_policy_shift": shift_stats,
        "suites": {
            "suite0_seen_meta_119": {
                "c_vs_a": _res_dict(s0_ca),
                "c_vs_b": _res_dict(s0_cb),
                "b_vs_a": _res_dict(s0_ba),
            },
            "suite1_unseen_30": {
                "c_vs_a": _res_dict(s1_ca),
                "c_vs_b": _res_dict(s1_cb),
                "b_vs_a": _res_dict(s1_ba),
            },
            "suite2_2s1u": {
                "c_vs_a": _res_dict(s2_ca),
                "c_vs_b": _res_dict(s2_cb),
                "b_vs_a": _res_dict(s2_ba),
            },
            "suite3_mock_patch_15": {
                "c_rebaked_vs_stale": _res_dict(s3_cs),
                "c_rebaked_vs_b": _res_dict(s3_cb),
                "c_rebaked_vs_a": _res_dict(s3_ca),
            },
        },
        "gates": gates,
    }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_p = Path(md_out) if md_out is not None else out_p.with_suffix(".md")
    md_p.write_text(_render_md_report(report), encoding="utf-8")
    return report


def verify_split_leak_free(
    manifest_path: str | Path,
    deck_paths: list[str | Path],
    *,
    allowed_subset: str = "train_119",
    allow_empty: bool = False,
) -> dict[str, int]:
    """Fail-closed check ensuring zero unseen-char, unseen-talent, or out-of-subset leaks."""
    if allowed_subset not in {"train_119", "train_40"}:
        raise ValueError(f"allowed_subset must be 'train_119' or 'train_40', got {allowed_subset!r}")
    man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    seen_chars = {int(x) for x in man["seen_chars"]}
    narrow_chars = {int(x) for x in man["narrow_40_chars"]}
    unseen_chars = {int(x) for x in man["unseen_chars"]}
    unseen_talents = {int(x) for x in man["unseen_talent_ids"]}
    if not seen_chars or not unseen_chars or not narrow_chars:
        raise ValueError("manifest char sets must be non-empty")
    if seen_chars & unseen_chars:
        raise ValueError(f"malformed manifest: seen_chars overlaps unseen_chars {sorted(seen_chars & unseen_chars)}")
    if not narrow_chars.issubset(seen_chars):
        raise ValueError("malformed manifest: narrow_40_chars is not a subset of seen_chars")
    allowed_chars = narrow_chars if allowed_subset == "train_40" else seen_chars
    decks_checked = 0
    for dp in deck_paths:
        decks = _load_toml_decks(Path(dp))
        if not decks and not allow_empty:
            raise ValueError(f"deck pool {dp} is empty")
        for idx, d in enumerate(decks):
            chars, cards = native.decode_share_code_full(str(d["share_code"]))
            c_set = {int(c) for c in chars}
            card_set = {int(c) for c in cards}
            bad_unseen = c_set & unseen_chars
            if bad_unseen:
                raise ValueError(f"unseen char leak {sorted(bad_unseen)} in {dp} deck[{idx}]")
            bad_talents = card_set & unseen_talents
            if bad_talents:
                raise ValueError(f"unseen talent leak {sorted(bad_talents)} in {dp} deck[{idx}]")
            bad_sub = c_set - allowed_chars
            if bad_sub:
                raise ValueError(f"out-of-{allowed_subset} char leak {sorted(bad_sub)} in {dp} deck[{idx}]")
            decks_checked += 1
    return {
        "decks_checked": decks_checked,
        "unseen_char_leaks": 0,
        "unseen_talent_leaks": 0,
        "subset_leaks": 0,
    }


def _parse_kv_ckpts(spec: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not spec:
        return out
    for item in spec.split(","):
        raw = item.strip()
        if not raw:
            continue
        if "=" not in raw:
            raise ValueError(f"expected step=path entry, got {raw!r}")
        k, v = raw.split("=", 1)
        key = k.strip()
        val = v.strip()
        if not key or not val:
            raise ValueError(f"empty step or path in {raw!r}")
        if key in out:
            raise ValueError(f"duplicate step key {key!r} in adapt checkpoints")
        if not Path(val).is_file():
            raise ValueError(f"checkpoint file not found for {key!r}: {val!r}")
        out[key] = val
    return out


def _render_breadth_md(report: dict[str, Any]) -> str:
    lines = [
        "# Exp 11.3-B Breadth Transfer Report",
        "",
        f"- Broad u0: `{report['broad_u0']}`",
        f"- Narrow u0: `{report['narrow_u0']}`",
        f"- Games/match: `{report['games_per_match']}` | Seed: `{report['seed']}` | AMP: `{report['amp']}`",
        "",
        "## Broad vs Narrow (ΔElo [95% CI], Brier/ECE)",
        "",
        "| Step | Pool | ΔElo [95% CI] | W-L-D | Brier (B/N) | ECE (B/N) |",
        "| --- | --- | ---: | :---: | :---: | :---: |",
    ]
    for step_lbl, pools in report["steps"].items():
        for pool_name, r in pools.items():
            lo, hi = r["paired_elo_ci_95"]
            ba = f"{r['brier_a']:.4f}" if r["brier_a"] is not None else "n/a"
            bb = f"{r['brier_b']:.4f}" if r["brier_b"] is not None else "n/a"
            ea = f"{r['ece_a']:.4f}" if r["ece_a"] is not None else "n/a"
            eb = f"{r['ece_b']:.4f}" if r["ece_b"] is not None else "n/a"
            lines.append(
                f"| `{step_lbl}` | `{pool_name}` | `{r['elo_delta']:+.1f} [{lo:+.1f}, {hi:+.1f}]` | "
                f"`{r['a_wins']}-{r['a_losses']}-{r['draws']}` | `{ba}/{bb}` | `{ea}/{eb}` |"
            )
    if report["forgetting_seen_meta_119"]:
        lines.extend(
            [
                "",
                "## Adaptation Retention vs u0 (`seen_meta_119`)",
                "",
                "| Step | Side | ΔElo vs u0 [95% CI] | W-L-D |",
                "| --- | --- | ---: | :---: |",
            ]
        )
        for step_lbl, sides in report["forgetting_seen_meta_119"].items():
            for side_name, r in sides.items():
                lo, hi = r["paired_elo_ci_95"]
                lines.append(
                    f"| `{step_lbl}` | `{side_name}` | `{r['elo_delta']:+.1f} [{lo:+.1f}, {hi:+.1f}]` | "
                    f"`{r['a_wins']}-{r['a_losses']}-{r['draws']}` |"
                )
    lines.extend(["", "## Gates", ""])
    for gk, gv in report["gates"].items():
        status = "PENDING" if gv["pass"] is None else ("PASS" if gv["pass"] else "FAIL")
        lines.append(f"- **{gk}**: `{status}` — {gv['detail']}")
    lines.append("")
    return "\n".join(lines)


def eval_breadth(
    manifest_path: str | Path,
    broad_u0_ckpt: str | Path,
    narrow_u0_ckpt: str | Path,
    *,
    broad_adapt: dict[str, str] | None = None,
    narrow_adapt: dict[str, str] | None = None,
    games: int = 256,
    seed: int = 42,
    device_str: str = "cuda",
    amp: str = "bf16",
    out_json: str | Path,
    out_md: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate `Base-Broad (119c)` vs `Base-Narrow (40c)` at `u0` (zeroed unseen `id_emb`)
    and optional adapted checkpoints (`u50/u100/u200`)."""
    man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    unseen_vids = [int(v) for v in man["unseen_vocab_ids"]]
    device = torch.device(device_str)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and amp == "bf16") else None
    attn_backend = "hybrid" if device.type == "cuda" else "math"

    b_u0_raw, _ = load_eval_net(broad_u0_ckpt, device, attn_backend=attn_backend)
    n_u0_raw, _ = load_eval_net(narrow_u0_ckpt, device, attn_backend=attn_backend)
    if not isinstance(b_u0_raw, RetaimNetV9) or not isinstance(n_u0_raw, RetaimNetV9):
        raise TypeError("eval-breadth expects v9 checkpoints")
    b_u0_z = _zero_id_emb_copy(b_u0_raw, unseen_vids)
    n_u0_z = _zero_id_emb_copy(n_u0_raw, unseen_vids)

    eval_pools = [
        ("seen_meta_119", str(man["files"]["seen_meta_119"])),
        ("unseen_30", str(man["files"]["unseen_30"])),
        ("patch_day0_2s1u", str(man["files"]["patch_day0_2s1u"])),
    ]

    steps_out: dict[str, dict[str, Any]] = {"u0": {}}
    for p_idx, (p_name, p_path) in enumerate(eval_pools):
        res = run_cuda_arena_pool(
            b_u0_z,
            n_u0_z,
            device,
            p_path,
            p_name,
            num_games=games,
            seed=seed + 101 * p_idx,
            amp_dtype=amp_dtype,
        )
        steps_out["u0"][p_name] = _res_dict(res)

    b_map = broad_adapt or {}
    n_map = narrow_adapt or {}
    if set(b_map) != set(n_map):
        raise ValueError(f"mismatched adapt step keys: broad={sorted(b_map)} vs narrow={sorted(n_map)}")
    if "u0" in b_map:
        raise ValueError("adapt checkpoints must not include 'u0' (reserved for --broad-u0/--narrow-u0)")
    shared_steps = list(b_map.keys())
    forgetting_out: dict[str, dict[str, Any]] = {}
    for s_idx, step_lbl in enumerate(shared_steps):
        b_net, _ = load_eval_net(b_map[step_lbl], device, attn_backend=attn_backend)
        n_net, _ = load_eval_net(n_map[step_lbl], device, attn_backend=attn_backend)
        if not isinstance(b_net, RetaimNetV9) or not isinstance(n_net, RetaimNetV9):
            raise TypeError(f"eval-breadth expects v9 checkpoints at step {step_lbl!r}")
        steps_out[step_lbl] = {}
        for p_idx, (p_name, p_path) in enumerate(eval_pools):
            res = run_cuda_arena_pool(
                b_net,
                n_net,
                device,
                p_path,
                p_name,
                num_games=games,
                seed=seed + 1000 * (s_idx + 1) + 101 * p_idx,
                amp_dtype=amp_dtype,
            )
            steps_out[step_lbl][p_name] = _res_dict(res)
        seen_path = str(man["files"]["seen_meta_119"])
        forget_seed = seed + 5000 + 101 * s_idx
        fb = run_cuda_arena_pool(
            b_net,
            b_u0_raw,
            device,
            seen_path,
            "seen_meta_119",
            num_games=games,
            seed=forget_seed,
            amp_dtype=amp_dtype,
        )
        fn = run_cuda_arena_pool(
            n_net,
            n_u0_raw,
            device,
            seen_path,
            "seen_meta_119",
            num_games=games,
            seed=forget_seed,
            amp_dtype=amp_dtype,
        )
        forgetting_out[step_lbl] = {"broad": _res_dict(fb), "narrow": _res_dict(fn)}

    actual_games = int(steps_out["u0"]["seen_meta_119"]["total_games"])
    u0_unseen = steps_out["u0"]["unseen_30"]
    u100_unseen = steps_out.get("u100", {}).get("unseen_30")
    min_retention: float | None = None
    for sides in forgetting_out.values():
        for r in sides.values():
            val = float(r["elo_delta"])
            min_retention = val if min_retention is None else min(min_retention, val)

    gates: dict[str, dict[str, Any]] = {
        "u0_unseen_ge_25": {
            "pass": float(u0_unseen["elo_delta"]) >= 25.0,
            "detail": f"u0 unseen_30 broad-vs-narrow={u0_unseen['elo_delta']:+.1f} (>=+25.0)",
        },
        "u100_unseen_ge_15_sig": {
            "pass": (
                None
                if u100_unseen is None
                else (float(u100_unseen["elo_delta"]) >= 15.0 and float(u100_unseen["paired_elo_ci_95"][0]) > 0.0)
            ),
            "detail": (
                "u100 checkpoints not provided"
                if u100_unseen is None
                else f"u100 unseen_30={u100_unseen['elo_delta']:+.1f} CI_lo={u100_unseen['paired_elo_ci_95'][0]:+.1f} (>=+15, CI_lo>0)"
            ),
        },
        "seen_meta_forgetting_lt_5": {
            "pass": None if min_retention is None else (min_retention > -5.0),
            "detail": (
                "no adapted checkpoints provided"
                if min_retention is None
                else f"min seen_meta_119 delta vs u0={min_retention:+.1f} (>-5.0)"
            ),
        },
    }

    report: dict[str, Any] = {
        "broad_u0": str(broad_u0_ckpt),
        "narrow_u0": str(narrow_u0_ckpt),
        "broad_adapt": b_map,
        "narrow_adapt": n_map,
        "games_requested": games,
        "games_per_match": actual_games,
        "seed": seed,
        "device": device_str,
        "amp": amp if device.type == "cuda" else "fp32",
        "steps": steps_out,
        "forgetting_seen_meta_119": forgetting_out,
        "gates": gates,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_p = Path(out_md) if out_md is not None else out_p.with_suffix(".md")
    md_p.write_text(_render_breadth_md(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.2 / Exp 11.3-B Fast Validation & Breadth Transfer Harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-splits", help="Build strictly disjoint 119/40/30 splits and 15 mock patches")
    p_prep.add_argument("--out-dir", type=str, required=True)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--unseen-count", type=int, default=30)
    p_prep.add_argument("--narrow-count", type=int, default=40)
    p_prep.add_argument("--min-narrow-decks", type=int, default=512)
    p_prep.add_argument("--universal", type=str, default=str(REPO_ROOT / "decks" / "universal_v6.toml"))
    p_prep.add_argument("--meta", type=str, default=str(REPO_ROOT / "decks" / "meta.toml"))
    p_prep.add_argument("--min-eval-decks", type=int, default=128)
    p_prep.add_argument("--num-mock-patches", type=int, default=15)

    p_chk = sub.add_parser("check-leaks", help="Verify TOML deck pools are strictly leak-free against manifest")
    p_chk.add_argument("--manifest", type=str, required=True)
    p_chk.add_argument("--decks", nargs="+", required=True)
    p_chk.add_argument("--allowed-subset", choices=["train_119", "train_40"], default="train_119")

    p_br = sub.add_parser("eval-breadth", help="Evaluate Exp 11.3-B Base-Broad (119c) vs Base-Narrow (40c)")
    p_br.add_argument("--manifest", type=str, required=True)
    p_br.add_argument("--broad-u0", type=str, required=True)
    p_br.add_argument("--narrow-u0", type=str, required=True)
    p_br.add_argument("--broad-adapt", type=str, default=None, help="Comma-separated step=ckpt pairs (e.g. u50=...,u100=...)")
    p_br.add_argument("--narrow-adapt", type=str, default=None, help="Comma-separated step=ckpt pairs (e.g. u50=...,u100=...)")
    p_br.add_argument("--games", type=int, default=256)
    p_br.add_argument("--seed", type=int, default=42)
    p_br.add_argument("--device", type=str, default="cuda")
    p_br.add_argument("--amp", choices=["bf16", "fp32"], default="bf16")
    p_br.add_argument("--out-json", type=str, required=True)
    p_br.add_argument("--out-md", type=str, default=None)

    p_eval = sub.add_parser("eval-suites", help="Evaluate Arms A/B/C on Suites 0..3")
    p_eval.add_argument("--arm-a", type=str, required=True)
    p_eval.add_argument("--arm-b", type=str, required=True)
    p_eval.add_argument("--arm-c", type=str, required=True)
    p_eval.add_argument("--splits-dir", type=str, required=True)
    p_eval.add_argument("--games", type=int, default=1024)
    p_eval.add_argument("--device", type=str, default="cuda")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--out", type=str, required=True)
    p_eval.add_argument("--md-out", type=str, default=None)
    p_eval.add_argument("--prob-shift-states", type=int, default=128)

    args = parser.parse_args()
    if args.cmd == "prepare-splits":
        man = prepare_splits(
            args.out_dir,
            seed=args.seed,
            unseen_count=args.unseen_count,
            narrow_count=args.narrow_count,
            min_narrow_decks=args.min_narrow_decks,
            universal_path=args.universal,
            meta_path=args.meta,
            min_eval_decks=args.min_eval_decks,
            num_mock_patches=args.num_mock_patches,
        )
        print(
            f"[fast-val-v9] splits ready in {args.out_dir}: "
            f"seen={len(man['seen_chars'])} narrow={len(man['narrow_40_chars'])} unseen={len(man['unseen_chars'])} "
            f"counts={man['counts']} patches={len(man['mock_patches'])}"
        )
    elif args.cmd == "check-leaks":
        res = verify_split_leak_free(args.manifest, args.decks, allowed_subset=args.allowed_subset)
        print(f"[fast-val-v9] leak check PASS ({args.allowed_subset}): {res}")
    elif args.cmd == "eval-breadth":
        rep = eval_breadth(
            args.manifest,
            args.broad_u0,
            args.narrow_u0,
            broad_adapt=_parse_kv_ckpts(args.broad_adapt),
            narrow_adapt=_parse_kv_ckpts(args.narrow_adapt),
            games=args.games,
            seed=args.seed,
            device_str=args.device,
            amp=args.amp,
            out_json=args.out_json,
            out_md=args.out_md,
        )
        print(f"[fast-val-v9] breadth report written to {args.out_json}")
        for gk, gv in rep["gates"].items():
            status = "PENDING" if gv["pass"] is None else ("PASS" if gv["pass"] else "FAIL")
            print(f"  {gk}: {status} — {gv['detail']}")
    else:
        rep = eval_suites(
            args.arm_a,
            args.arm_b,
            args.arm_c,
            args.splits_dir,
            games=args.games,
            device_str=args.device,
            seed=args.seed,
            out_path=args.out,
            md_out=args.md_out,
            prob_shift_states=args.prob_shift_states,
        )
        print(f"[fast-val-v9] report written to {args.out}")
        for gk, gv in rep["gates"].items():
            print(f"  {gk}: {'PASS' if gv['pass'] else 'FAIL'} — {gv['detail']}")


if __name__ == "__main__":
    main()
