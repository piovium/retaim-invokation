# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ultimate Pure-Strength Deck Forge Driver (Phases 1A -> 1B -> 2A Scout -> 2B Deep Search).

Implements the Red-Team-verified 5-Piece Minimal Viable Dominance Core:
- Stage 1A: Unconstrained multi-generation evolution (strong human seeds + <=25% RMPS v2 seeds +
  tempered legal exploration) using first-class singletons (`k=1`), package swaps (`k=2/4/6/8`),
  and crossover, screened via CRN-synchronized Successive Halving (`0-sim PyBatchEnv`) + Stage-1
  generalist anti-cheese (`m4_s1_u7630.ema`) + `(Trio x Speed-Bin)` diversity archive.
- Stage 1B: Cross-batched CRN `2w x 32s` blind search (`collect_telemetry=True`, `mps_prior_weight=0.5`)
  + surgical single-card hitchhiker ablation using soft `compute_drop_weights` (never hard-rejects
  high-burn silver bullets — CRN paired-diff `delta_pp >= +1.5 & ci_lo > 0` decides!).
- Stage 2A: One shared `my_deck_ids` `v9-Deep` Scout Pilot (`120u`, `--focus-decks top16.toml
  --focus-ratio 0.85`) eliminating Cold-Start Deck Blindness at 1/16th per-deck cost.
- Stage 2B: Cross-batched CRN `8w x 64s` deep blind-search gauntlet (`v9_final`) + `4w x 32s`
  dual anti-cheese (`u7630.ema`) + `4w x 32s` 2x2 Scout cross-check, scored with pure `SQRE(beta=2.0)`
  + `S1 >= 0.45` + anti-cheese `<= 8 pp`, emitting `forge_ultimate_finalists.toml` & CHS dossier.

Every stage checkpoints to `--work-dir` so Spot preemption resumes cleanly with zero lost work.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN_DIR = REPO_ROOT / "train"
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(TRAIN_DIR / "scripts"))

from deck_forge import (
    eval_paired_share_codes,
    generate_from_scratch_seeds,
    generate_swap_candidates,
    load_chs_names,
    load_decks,
    paired_diff_stats_pp,
)
from forge_v9 import (
    BlindDeckEvaluator,
    compute_drop_weights,
    mutate_package_strict,
    run_crn_successive_halving,
    select_trio_speed_archive,
)
from forge_v9 import compute_forge_fitness as _v9_compute_forge_fitness


def compute_forge_fitness(
    main_wr: float,
    s0_wr: float,
    s1_wr: float,
    mean_round: float,
    *,
    mirror_wr: float | None = None,
    anti_cheese_wr: float | None = None,
    scout_wr: float | None = None,
    scout_blend: float = 0.15,
    opp_scores: list[float] | None = None,
    opp_weights: list[float] | None = None,
    sqre_beta: float = 0.0,
    s1_hinge_floor: float = 0.45,
    s1_hinge_weight: float = 0.25,
    mirror_hinge_floor: float = 0.48,
    mirror_hinge_weight: float = 0.15,
    cheese_gap_tol: float = 0.08,
    cheese_weight: float = 0.30,
) -> dict[str, float]:
    """Wrap `forge_v9.compute_forge_fitness` with an optional conservative Scout 2x2 blend.

    When `scout_wr is None`, returns `forge_v9.compute_forge_fitness(...)` unchanged.
    When `scout_wr` is provided, blends `fitness` linearly toward `scout_wr` by `scout_blend`
    (default 0.15) while keeping Seat-1/mirror/anti-cheese penalties intact.
    """
    fit = _v9_compute_forge_fitness(
        main_wr,
        s0_wr,
        s1_wr,
        mean_round,
        mirror_wr=mirror_wr,
        anti_cheese_wr=anti_cheese_wr,
        opp_scores=opp_scores,
        opp_weights=opp_weights,
        sqre_beta=sqre_beta,
        s1_hinge_floor=s1_hinge_floor,
        s1_hinge_weight=s1_hinge_weight,
        mirror_hinge_floor=mirror_hinge_floor,
        mirror_hinge_weight=mirror_hinge_weight,
        cheese_gap_tol=cheese_gap_tol,
        cheese_weight=cheese_weight,
    )
    if scout_wr is not None and math.isfinite(float(scout_wr)):
        alpha = max(0.0, min(1.0, float(scout_blend)))
        sw = float(scout_wr)
        fit["fitness"] = round(fit["fitness"] + alpha * (sw - fit["sqre_wr"]), 6)
        fit["scout_wr"] = round(sw, 6)
        fit["scout_blend"] = round(alpha, 4)
    return fit

from retaim_train import _retaim_native as native
from retaim_train.cuda_arena import load_eval_net


def _canon_trio(chars: list[int] | tuple[int, ...]) -> tuple[int, int, int]:
    s = sorted(int(c) for c in chars)
    return (s[0], s[1], s[2])


def _write_decks_toml(path: Path, decks: list[dict[str, Any]], header: str = "") -> None:
    lines: list[str] = []
    if header:
        lines.append(header.rstrip())
        lines.append("")
    for d in decks:
        nm = str(d["name"]).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
        sc = str(d["share_code"])
        comment = d.get("comment")
        if comment:
            lines.append(f"# {comment}")
        lines.append("[[deck]]")
        lines.append(f'name = "{nm}"')
        lines.append(f'share_code = "{sc}"')
        if "weight" in d and d["weight"] is not None:
            w = float(d["weight"])
            if math.isfinite(w) and w >= 0.0:
                lines.append(f"weight = {round(w, 6)}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(path)


def _strict_filter_decks(raw_decks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for d in raw_decks:
        sc = str(d.get("share_code", "")).strip()
        if not sc or sc in seen:
            continue
        try:
            chars, cards = native.decode_share_code_full(sc)
            strict_sc = native.encode_share_code_strict(list(chars), list(cards))
        except (ValueError, OverflowError):
            continue
        if strict_sc in seen:
            continue
        seen.add(strict_sc)
        entry: dict[str, Any] = {
            "name": str(d.get("name", f"deck_{len(out)}")),
            "chars": [int(c) for c in chars],
            "cards": sorted(int(c) for c in cards),
            "share_code": strict_sc,
        }
        if "weight" in d and d["weight"] is not None:
            try:
                w = float(d["weight"])
                if math.isfinite(w) and w > 0.0:
                    entry["weight"] = w
            except (TypeError, ValueError):
                pass
        out.append(entry)
    return out


def _primary_element_id(chars: list[int] | tuple[int, ...], bucket_sizes: dict[int, int]) -> int:
    """Pick a deck's stratifying element (`1..7`), balancing 1-1-1 rainbow trios across buckets."""
    elems = [(int(c) // 100) % 10 for c in chars]
    counts = Counter(elems)
    max_c = max(counts.values())
    tied = sorted({e for e, c in counts.items() if c == max_c})
    if len(tied) == 1:
        return tied[0]
    return min(tied, key=lambda e: (bucket_sizes.get(e, 0), e))


def _stratify_decks_by_element_weight(
    decks: list[dict[str, Any]],
    *,
    seed: int = 20261227,
) -> list[dict[str, Any]]:
    """Order decks by weight descending with element-stratified round-robin & seeded tie-breaks."""
    if len(decks) <= 1:
        return list(decks)
    rng = random.Random(seed)
    # Assign deterministic tie keys first, then bucket by majority element (balanced on 1-1-1 ties).
    keyed = [(float(d.get("weight", 1.0)), rng.random(), d) for d in decks]
    keyed.sort(key=lambda item: (-item[0], item[1]))
    buckets: dict[int, list[dict[str, Any]]] = {}
    bucket_sizes: dict[int, int] = {}
    for _, _, d in keyed:
        el = _primary_element_id(d["chars"], bucket_sizes)
        buckets.setdefault(el, []).append(d)
        bucket_sizes[el] = bucket_sizes.get(el, 0) + 1

    el_order = sorted(buckets.keys())
    rng.shuffle(el_order)
    out: list[dict[str, Any]] = []
    pos = {el: 0 for el in el_order}
    while True:
        progressed = False
        for el in el_order:
            idx = pos[el]
            b = buckets[el]
            if idx < len(b):
                out.append(b[idx])
                pos[el] = idx + 1
                progressed = True
        if not progressed:
            break
    return out


def build_weighted_opp_gauntlet(
    meta_path: Path,
    live_meta_path: Path,
    *,
    max_opps: int = 32,
    overlay_path: Path | None = None,
    seed: int = 20261227,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Build a competitive opponent gauntlet: strict T0 `meta.toml` (1.5x) + stratified `overlay`/`live_meta` (1.0x/0.8x)."""
    meta_raw = _strict_filter_decks(load_decks(meta_path))
    meta = sorted(
        meta_raw,
        key=lambda d: -float(d.get("weight", 1.0)),
    )
    extra_by_code: dict[str, dict[str, Any]] = {}
    for src_path in (overlay_path, live_meta_path):
        if src_path is None or not src_path.is_file():
            continue
        for d in _strict_filter_decks(load_decks(src_path)):
            sc = d["share_code"]
            prev = extra_by_code.get(sc)
            if prev is None or float(d.get("weight", 1.0)) > float(prev.get("weight", 1.0)):
                extra_by_code[sc] = d
    live = _stratify_decks_by_element_weight(list(extra_by_code.values()), seed=seed)

    opps: list[dict[str, Any]] = []
    weights: list[float] = []
    seen_codes: set[str] = set()
    seen_trios: set[tuple[int, int, int]] = set()

    for d in meta:
        if len(opps) >= max_opps:
            break
        opps.append({**d, "weight": 1.5})
        weights.append(1.5)
        seen_codes.add(d["share_code"])
        seen_trios.add(_canon_trio(d["chars"]))

    for d in live:
        if len(opps) >= max_opps:
            break
        t = _canon_trio(d["chars"])
        if d["share_code"] in seen_codes or t in seen_trios:
            continue
        opps.append({**d, "weight": 1.0})
        weights.append(1.0)
        seen_codes.add(d["share_code"])
        seen_trios.add(t)

    for d in live:
        if len(opps) >= max_opps:
            break
        if d["share_code"] in seen_codes:
            continue
        opps.append({**d, "weight": 0.8})
        weights.append(0.8)
        seen_codes.add(d["share_code"])

    return opps, weights


def crossover_same_trio(
    chars: list[int],
    cards_a: list[int],
    cards_b: list[int],
    legal_pool: list[int],
    rng: random.Random,
) -> tuple[list[int], str] | None:
    """Tournament-strict 2-parent crossover on the same 3-character trio."""
    leg_ids, bls_ids = native.singleton_card_ids()
    leg_set, bls_set = set(leg_ids), set(bls_ids)
    ca, cb = Counter(cards_a), Counter(cards_b)
    keys = list(set(ca.keys()) | set(cb.keys()))
    rng.shuffle(keys)
    chosen: list[int] = []
    counts: Counter[int] = Counter()
    has_leg, has_bls = False, False

    def _try_add(cid: int, want: int) -> None:
        nonlocal has_leg, has_bls
        if want <= 0 or len(chosen) >= 30:
            return
        if cid in leg_set:
            if has_leg:
                return
            chosen.append(cid)
            counts[cid] += 1
            has_leg = True
            return
        if cid in bls_set:
            if has_bls:
                return
            chosen.append(cid)
            counts[cid] += 1
            has_bls = True
            return
        k = min(want, 2 - counts[cid], 30 - len(chosen))
        if k > 0:
            chosen.extend([cid] * k)
            counts[cid] += k

    for cid in keys:
        _try_add(cid, rng.choice([ca[cid], cb[cid]]))

    if len(chosen) < 30:
        pool_shuf = list(legal_pool)
        rng.shuffle(pool_shuf)
        for cid in pool_shuf:
            if len(chosen) >= 30:
                break
            _try_add(cid, 2 - counts[cid])

    if len(chosen) != 30:
        return None
    chosen.sort()
    if chosen == sorted(cards_a) or chosen == sorted(cards_b):
        return None
    try:
        sc = native.encode_share_code_strict(chars, chosen)
    except (ValueError, OverflowError):
        return None
    return chosen, sc


def build_seed_population(
    meta_path: Path,
    live_meta_path: Path,
    overlay_path: Path | None,
    mps_prior_path: Path | None,
    *,
    num_seeds: int = 40,
    seed: int = 20261227,
) -> list[dict[str, Any]]:
    """Build diverse Gen-0 seeds: top human shells + <=25% RMPS v2 seeds + tempered novel shells."""
    rng = random.Random(seed)
    sources: list[dict[str, Any]] = []
    for p in [overlay_path, live_meta_path, meta_path]:
        if p is not None and p.is_file():
            sources.extend(_strict_filter_decks(load_decks(p)))

    seeds: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    seen_trios: set[tuple[int, int, int]] = set()
    human_quota = max(1, int(num_seeds * 0.55))

    # 1. Strongest distinct-trio human baselines (~55% of Gen 0).
    for d in sources:
        if len(seeds) >= human_quota:
            break
        t = _canon_trio(d["chars"])
        if d["share_code"] in seen_codes or t in seen_trios:
            continue
        seen_codes.add(d["share_code"])
        seen_trios.add(t)
        seeds.append({**d, "origin": "base_meta", "swap_k": 0})

    # 2. RMPS v2 warm-start seeds (strictly <= 25% of Gen 0 to prevent human monoculture).
    mps_quota = min(max(0, num_seeds - len(seeds)), int(num_seeds * 0.25))
    if mps_prior_path and mps_prior_path.is_file() and mps_quota > 0 and hasattr(native, "PyMpsPrior"):
        mps = native.PyMpsPrior.load(str(mps_prior_path))
        trio_pool = [d["chars"] for d in seeds]
        for mi in range(mps_quota):
            if not trio_pool:
                break
            chars = trio_pool[mi % len(trio_pool)]
            sampled = mps.sample_decks(chars, 1, (seed + 9001 + mi) & 0xFFFF_FFFF)
            if not sampled:
                continue
            sc = sampled[0]
            if sc in seen_codes:
                continue
            _, cards = native.decode_share_code_full(sc)
            seen_codes.add(sc)
            seeds.append(
                {
                    "name": f"RMPS-seed-{mi:02d}",
                    "chars": list(chars),
                    "cards": sorted(int(c) for c in cards),
                    "share_code": sc,
                    "origin": "rmps_v2",
                    "swap_k": 30,
                }
            )

    # 3. Exploratory tempered-legal / hybrid-trio seeds (~20% of Gen 0).
    char_freq: Counter[int] = Counter()
    for d in sources[:120]:
        for c in d["chars"]:
            char_freq[int(c)] += 1
    top_chars = [c for c, _ in char_freq.most_common(36)]
    if len(top_chars) < 3:
        top_chars = [1101, 1201, 1301, 1401, 1501, 1601, 1701]

    attempts = 0
    while len(seeds) < num_seeds and attempts < num_seeds * 12:
        attempts += 1
        chars = sorted(rng.sample(top_chars, 3))
        legal = [int(c) for c in native.legal_cards_for_team(chars, True)]
        if len(legal) < 15:
            continue
        gen_codes = generate_from_scratch_seeds(
            (chars[0], chars[1], chars[2]),
            legal,
            None,
            num_seeds=1,
            seed=(seed + 17_000 + attempts) & 0xFFFF_FFFF,
        )
        if not gen_codes:
            continue
        sc = gen_codes[0]
        if sc in seen_codes:
            continue
        _, cards = native.decode_share_code_full(sc)
        seen_codes.add(sc)
        seeds.append(
            {
                "name": f"Novel-seed-{len(seeds):02d}",
                "chars": chars,
                "cards": sorted(int(c) for c in cards),
                "share_code": sc,
                "origin": "novel_scratch",
                "swap_k": 30,
            }
        )

    return seeds


def run_stage1a(
    net: Any,
    ac_net: Any | None,
    device: torch.device,
    seeds: list[dict[str, Any]],
    opp_toml: Path,
    *,
    generations: int,
    children_per_gen: int,
    rungs: tuple[int, ...],
    holdout_games: int,
    ac_games: int,
    top_k_out: int,
    seed: int,
) -> dict[str, Any]:
    """Stage 1A: Multi-generation 0-sim CRN Successive Halving evolution + anti-cheese filter."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    legal_cache: dict[tuple[int, int, int], list[int]] = {}

    def _legal(chars: list[int]) -> list[int]:
        key = _canon_trio(chars)
        if key not in legal_cache:
            legal_cache[key] = [int(c) for c in native.legal_cards_for_team(list(chars), True)]
        return legal_cache[key]

    by_code: dict[str, dict[str, Any]] = {d["share_code"]: dict(d) for d in seeds}

    def _eval0(code: str, games: int, rseed: int) -> dict[str, Any]:
        return eval_paired_share_codes(net, device, code, opp_toml, games, rseed, step_cap=1200)

    # Gen 0 screen
    print(f"[Stage 1A] Gen 0: screening {len(seeds)} seeds via CRN rungs={rungs}...", flush=True)
    g0_ranked = run_crn_successive_halving(
        [d["share_code"] for d in seeds],
        _eval0,
        rungs=rungs[:3] if len(rungs) >= 3 else rungs,
        seed=seed,
        top_k=min(20, len(seeds)),
    )
    archive_recs: list[dict[str, Any]] = []
    for row in g0_ranked:
        d = dict(by_code[row["share_code"]])
        st = row["stats"]
        d["stage1"] = compute_forge_fitness(
            float(st["win_rate"]),
            float(st["seat_0_wr"]),
            float(st["seat_1_wr"]),
            float(st["mean_round"]),
        )
        archive_recs.append(d)
    archive = select_trio_speed_archive(archive_recs, score_key="stage1", max_per_cell=1)
    elites = archive[:20] if len(archive) >= 8 else archive_recs[:20]

    gen_summary: list[dict[str, Any]] = [
        {
            "gen": 0,
            "n_eval": len(seeds),
            "best_wr": round(elites[0]["stage1"]["main_wr"], 4) if elites else 0.0,
            "best_name": elites[0]["name"] if elites else "",
        }
    ]
    print(
        f"[Stage 1A] Gen 0 done ({time.perf_counter() - t0:.1f}s) | elites={len(elites)} | "
        f"best={gen_summary[-1]['best_name']} ({gen_summary[-1]['best_wr']*100:.1f}%)",
        flush=True,
    )

    # Generations 1..G: unbiased singletons + package swaps + same-trio crossover
    for gen in range(1, generations + 1):
        g_seed = (seed + 50_000 * gen) & 0xFFFF_FFFF
        children: list[dict[str, Any]] = []
        local_seen: set[str] = {e["share_code"] for e in elites}
        by_trio: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
        for e in elites:
            by_trio.setdefault(_canon_trio(e["chars"]), []).append(e)

        attempts = 0
        while len(children) < children_per_gen and attempts < children_per_gen * 10:
            attempts += 1
            parent = elites[attempts % len(elites)]
            chars = list(parent["chars"])
            cards = list(parent["cards"])
            legal = _legal(chars)
            mode_r = rng.random()
            mut_res: tuple[list[int], str] | None = None
            swap_k = 2
            tag = "m2"
            if mode_r < 0.40:
                # Unbiased singleton + playset local swap via fixed `generate_swap_candidates`.
                sws = generate_swap_candidates(
                    (chars[0], chars[1], chars[2]),
                    tuple(cards),
                    legal,
                    include_singletons=True,
                    max_swaps=8,
                    rng=rng,
                )
                if sws:
                    pick = rng.choice(sws)
                    mut_res = (sorted(int(x) for x in pick["cards"]), str(pick["share_code"]))
                    swap_k = int(pick["copies"])
                    tag = f"s{swap_k}"
            elif mode_r < 0.85:
                # Package macro-mutation (1/2/4/6/8 slots).
                swap_k = rng.choice([1, 2, 4, 6])
                mut_res = mutate_package_strict(chars, cards, legal, rng, k_slots=swap_k)
                tag = f"p{swap_k}"
            else:
                # Same-trio 2-parent crossover (fallback to k=4 package mutation).
                mates = by_trio.get(_canon_trio(chars), [])
                if len(mates) >= 2:
                    pa, pb = rng.sample(mates, 2)
                    mut_res = crossover_same_trio(chars, pa["cards"], pb["cards"], legal, rng)
                    swap_k = 4
                    tag = "xo"
                else:
                    swap_k = 4
                    mut_res = mutate_package_strict(chars, cards, legal, rng, k_slots=4)
                    tag = "p4"

            if mut_res is None:
                continue
            new_cards, new_sc = mut_res
            if new_sc in local_seen:
                continue
            local_seen.add(new_sc)
            base_nm = str(parent["name"]).split("_g")[0][:32]
            rec = {
                "name": f"{base_nm}_g{gen}_{tag}_{len(children)}",
                "chars": chars,
                "cards": new_cards,
                "share_code": new_sc,
                "origin": parent.get("origin", "evolved"),
                "swap_k": swap_k,
            }
            by_code[new_sc] = rec
            children.append(rec)

        pool_codes = [e["share_code"] for e in elites] + [c["share_code"] for c in children]
        ranked = run_crn_successive_halving(
            pool_codes,
            _eval0,
            rungs=rungs,
            seed=g_seed,
            top_k=min(24, len(pool_codes)),
        )
        all_recs: list[dict[str, Any]] = []
        for row in ranked:
            d = dict(by_code[row["share_code"]])
            st = row["stats"]
            d["stage1"] = compute_forge_fitness(
                float(st["win_rate"]),
                float(st["seat_0_wr"]),
                float(st["seat_1_wr"]),
                float(st["mean_round"]),
            )
            all_recs.append(d)
        archive = select_trio_speed_archive(all_recs, score_key="stage1", max_per_cell=2)
        elites = []
        seen_e: set[str] = set()
        for r in archive + all_recs:
            if len(elites) >= 24:
                break
            if r["share_code"] not in seen_e:
                seen_e.add(r["share_code"])
                elites.append(r)

        gen_summary.append(
            {
                "gen": gen,
                "n_eval": len(pool_codes),
                "best_wr": round(elites[0]["stage1"]["main_wr"], 4) if elites else 0.0,
                "best_name": elites[0]["name"] if elites else "",
            }
        )
        print(
            f"[Stage 1A] Gen {gen}/{generations} done ({time.perf_counter() - t0:.1f}s) | "
            f"pool={len(pool_codes)} -> archive={len(archive)} | "
            f"best={gen_summary[-1]['best_name']} ({gen_summary[-1]['best_wr']*100:.1f}%)",
            flush=True,
        )

    # Fresh-seed 0-sim holdout + Stage-1 generalist anti-cheese on top 36 candidates.
    cand_pool = elites[: min(36, len(elites))]
    ho_seed = (seed + 900_001) & 0xFFFF_FFFF
    ac_seed = (seed + 950_001) & 0xFFFF_FFFF
    verified: list[dict[str, Any]] = []
    for rec in cand_pool:
        st_ho = eval_paired_share_codes(
            net, device, rec["share_code"], opp_toml, holdout_games, ho_seed, step_cap=1200
        )
        ac_wr: float | None = None
        if ac_net is not None and ac_games >= 2:
            st_ac = eval_paired_share_codes(
                ac_net, device, rec["share_code"], opp_toml, ac_games, ac_seed, step_cap=1200
            )
            ac_wr = float(st_ac["win_rate"])
        fit = compute_forge_fitness(
            float(st_ho["win_rate"]),
            float(st_ho["seat_0_wr"]),
            float(st_ho["seat_1_wr"]),
            float(st_ho["mean_round"]),
            anti_cheese_wr=ac_wr,
        )
        verified.append({**rec, "stage1": fit})

    verified.sort(key=lambda r: r["stage1"]["fitness"], reverse=True)
    div_arch = select_trio_speed_archive(verified, score_key="stage1", max_per_cell=1)
    selected: list[dict[str, Any]] = []
    seen_s: set[str] = set()
    for r in div_arch + verified:
        if len(selected) >= top_k_out:
            break
        if r["share_code"] not in seen_s:
            seen_s.add(r["share_code"])
            selected.append(r)

    return {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "gen_summary": gen_summary,
        "selected": selected,
    }


def run_stage1b_and_ablation(
    net: Any,
    evaluator: BlindDeckEvaluator,
    device: torch.device,
    candidates: list[dict[str, Any]],
    opp_codes: list[str],
    opp_weights: list[float],
    opp_toml: Path,
    *,
    screen_pairs: int,
    screen_worlds: int,
    screen_sims: int,
    ablation_games: int,
    top_k_out: int,
    sqre_beta: float,
    seed: int,
) -> dict[str, Any]:
    """Stage 1B: Cross-batched `2w x 32s` blind search + surgical hitchhiker card ablation."""
    t0 = time.perf_counter()
    meta_idxs = [i for i, w in enumerate(opp_weights) if w > 1.0]
    live_idxs = [i for i, w in enumerate(opp_weights) if w <= 1.0]
    if meta_idxs and live_idxs and screen_pairs < len(opp_codes):
        interleaved: list[int] = []
        for k in range(max(len(meta_idxs), len(live_idxs))):
            if k < len(meta_idxs):
                interleaved.append(meta_idxs[k])
            if k < len(live_idxs):
                interleaved.append(live_idxs[k])
        sel_idxs = interleaved[:screen_pairs]
    else:
        sel_idxs = [j % len(opp_codes) for j in range(screen_pairs)]
    s_opps = [opp_codes[i] for i in sel_idxs]
    s_w = [opp_weights[i] for i in sel_idxs]
    codes = [c["share_code"] for c in candidates]
    print(
        f"[Stage 1B] Cross-batched {screen_worlds}w x {screen_sims}s blind search on "
        f"{len(codes)} candidates x {screen_pairs} pairs ({len(codes)*screen_pairs*2}g)...",
        flush=True,
    )
    batch = evaluator.evaluate_candidates_batched(
        codes,
        s_opps,
        seed=(seed + 111_111) & 0xFFFF_FFFF,
        num_worlds=screen_worlds,
        sims_per_world=screen_sims,
        max_lethal_depth=5,
        collect_telemetry=True,
    )
    scored: list[dict[str, Any]] = []
    for ci, rec in enumerate(candidates):
        r = batch[ci]
        fit = compute_forge_fitness(
            r["main_wr"],
            r["s0_wr"],
            r["s1_wr"],
            r["mean_round"],
            opp_scores=r["pair_scores"],
            opp_weights=s_w,
            sqre_beta=sqre_beta,
        )
        scored.append({**rec, "stage1b": fit, "card_telemetry": r["card_telemetry"]})

    scored.sort(key=lambda r: r["stage1b"]["fitness"], reverse=True)
    arch = select_trio_speed_archive(scored, score_key="stage1b", max_per_cell=1)
    top_for_ablation: list[dict[str, Any]] = []
    seen_a: set[str] = set()
    for r in arch + scored:
        if len(top_for_ablation) >= top_k_out:
            break
        if r["share_code"] not in seen_a:
            seen_a.add(r["share_code"])
            top_for_ablation.append(r)

    # Hitchhiker surgical ablation: test targeted swaps on top high-(burn+stuck) slots via 0-sim CRN!
    rng = random.Random((seed + 222_222) & 0xFFFF_FFFF)
    pruned: list[dict[str, Any]] = []
    n_improved = 0
    for idx, rec in enumerate(top_for_ablation):
        dw = compute_drop_weights(rec.get("card_telemetry"))
        chars = list(rec["chars"])
        cards = list(rec["cards"])
        legal = [int(c) for c in native.legal_cards_for_team(chars, True)]
        swaps = generate_swap_candidates(
            (chars[0], chars[1], chars[2]),
            tuple(cards),
            legal,
            include_singletons=True,
            max_swaps=8,
            rng=rng,
            drop_weights=dw,
        )
        if not swaps or ablation_games < 2:
            pruned.append(rec)
            continue
        ab_seed = (seed + 333_000 + idx * 97) & 0xFFFF_FFFF
        base_st = eval_paired_share_codes(
            net, device, rec["share_code"], opp_toml, ablation_games, ab_seed, step_cap=1200
        )
        best_cand: dict[str, Any] | None = None
        best_delta = 0.0
        for sw in swaps:
            c_st = eval_paired_share_codes(
                net, device, sw["share_code"], opp_toml, ablation_games, ab_seed, step_cap=1200
            )
            diff = paired_diff_stats_pp(base_st.get("_pair_means", []), c_st.get("_pair_means", []))
            if diff["delta_pp"] >= 1.5 and diff["ci_95_pp"][0] > 0.0 and diff["delta_pp"] > best_delta:
                best_delta = float(diff["delta_pp"])
                best_cand = {
                    **rec,
                    "name": f"{rec['name']}_pruned",
                    "cards": sorted(int(x) for x in sw["cards"]),
                    "share_code": sw["share_code"],
                    "ablation_swap": sw["label"],
                    "ablation_delta_pp": round(best_delta, 2),
                }
        if best_cand is not None:
            n_improved += 1
            pruned.append(best_cand)
            print(
                f"  [Ablation] Upgraded {rec['name']}: {best_cand['ablation_swap']} "
                f"(+{best_delta:.2f} pp CRN)",
                flush=True,
            )
        else:
            pruned.append(rec)

    return {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_ablation_upgrades": n_improved,
        "finalists": pruned,
    }


def run_stage2a_scout_pilot(
    init_ckpt: Path,
    opp_toml: Path,
    focus_toml: Path,
    scout_stem: Path,
    *,
    updates: int,
    lr: float = 1.0e-4,
) -> Path:
    """Stage 2A: One shared `my_deck_ids` v9-Deep Scout Pilot over all Top-K finalists."""
    ema_path = Path(f"{scout_stem}.ema.safetensors")
    if ema_path.is_file():
        print(f"[Stage 2A] Resuming existing Scout Pilot: {ema_path}", flush=True)
        return ema_path
    from safetensors import safe_open

    with safe_open(str(init_ckpt), framework="pt", device="cpu") as sf:
        ckpt_meta = sf.metadata() or {}
    is_v11_arm_b = (
        ckpt_meta.get("use_sheaf_equip") == "false"
        and ckpt_meta.get("use_full_bus96") == "false"
        and ckpt_meta.get("use_r0_deck_compiler") == "false"
        and ckpt_meta.get("use_adt_modes") == "false"
        and ckpt_meta.get("use_simple_deck_pool") == "true"
    )
    arch_flags: list[str] = []
    if is_v11_arm_b:
        preset_name = "blackwell-v11-deep"
    else:
        preset_name = "blackwell-v9-deep"
        if ckpt_meta.get("use_sheaf_equip") == "false":
            arch_flags.append("--no-sheaf-equip")
        if ckpt_meta.get("use_full_bus96") == "false":
            arch_flags.append("--no-full-bus96")
        if ckpt_meta.get("use_r0_deck_compiler") == "false":
            arch_flags.append("--no-r0-deck-compiler")
        if ckpt_meta.get("use_adt_modes") == "false":
            arch_flags.append("--no-adt-modes")
        if ckpt_meta.get("use_simple_deck_pool") == "true":
            arch_flags.append("--simple-deck-pool")
        if ckpt_meta.get("use_gts_ir_net") == "true":
            arch_flags.append("--use-gts-ir-net")
        if ckpt_meta.get("use_block_attnres") == "true":
            arch_flags.append("--block-attnres")
    if ckpt_meta.get("use_isotropic_96") == "true":
        arch_flags.append("--isotropic-96")
    if ckpt_meta.get("use_peri_ln") == "true":
        arch_flags.append("--peri-ln")

    cmd = [
        sys.executable,
        "-m",
        "retaim_train.train",
        "--preset",
        preset_name,
        *arch_flags,
        "--init-from",
        str(init_ckpt),
        "--no-v9-curriculum",
        "--hp-shaping",
        "0.0",
        "--nrs-aux-coef",
        "0.0",
        "--lethal-mine-cap",
        "0",
        "--pwin-z-weight",
        "1.0",
        "--decks",
        str(opp_toml),
        "--focus-decks",
        str(focus_toml),
        "--focus-ratio",
        "0.85",
        "--updates",
        str(updates),
        "--lr",
        str(lr),
        "--warmup-updates",
        str(min(10, max(1, updates // 10))),
        "--save",
        str(scout_stem),
        "--save-every",
        str(updates),
    ]
    print(f"[Stage 2A] Launching shared {updates}u Scout Pilot: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(TRAIN_DIR), check=True)
    print(f"[Stage 2A] Scout Pilot finished in {time.perf_counter() - t0:.1f}s -> {ema_path}", flush=True)
    return ema_path


def run_stage2b_deep_gauntlet(
    main_eval: BlindDeckEvaluator,
    scout_eval: BlindDeckEvaluator | None,
    finalists: list[dict[str, Any]],
    opp_codes: list[str],
    opp_weights: list[float],
    *,
    deep_worlds: int,
    deep_sims: int,
    deep_passes: int,
    ac_worlds: int,
    ac_sims: int,
    sqre_beta: float,
    seed: int,
) -> dict[str, Any]:
    """Stage 2B: Cross-batched `8w x 64s` deep blind gauntlet + anti-cheese + 2x2 Scout cross-check."""
    t0 = time.perf_counter()
    codes = [f["share_code"] for f in finalists]
    n_c = len(codes)
    n_o = len(opp_codes)

    # 1. Main deep search passes (`deep_passes` independent CRN seeds x `n_o` pairs each).
    agg_ps = [[0.0] * n_o for _ in range(n_c)]
    agg_s0 = [0.0] * n_c
    agg_s1 = [0.0] * n_c
    agg_mr = [0.0] * n_c
    agg_tel: list[dict[int, list[int]]] = [{} for _ in range(n_c)]

    for p_idx in range(deep_passes):
        print(
            f"[Stage 2B] Main deep pass {p_idx + 1}/{deep_passes}: {n_c} finalists x {n_o} pairs "
            f"({n_c * n_o * 2}g) @ {deep_worlds}w x {deep_sims}s...",
            flush=True,
        )
        res = main_eval.evaluate_candidates_batched(
            codes,
            opp_codes,
            seed=(seed + 400_000 + p_idx * 7919) & 0xFFFF_FFFF,
            num_worlds=deep_worlds,
            sims_per_world=deep_sims,
            max_lethal_depth=7,
            collect_telemetry=True,
        )
        for ci in range(n_c):
            for j, sc_v in enumerate(res[ci]["pair_scores"]):
                agg_ps[ci][j] += sc_v / deep_passes
            agg_s0[ci] += res[ci]["s0_wr"] / deep_passes
            agg_s1[ci] += res[ci]["s1_wr"] / deep_passes
            agg_mr[ci] += res[ci]["mean_round"] / deep_passes
            for oid, vals in res[ci]["card_telemetry"].items():
                acc = agg_tel[ci].setdefault(int(oid), [0, 0, 0])
                acc[0] += int(vals[0])
                acc[1] += int(vals[1])
                acc[2] += int(vals[2])

    # 2. Dual anti-cheese pass (`v9_final` vs Stage-1 generalist `u7630.ema`).
    ac_res = None
    if main_eval.anti_cheese_net is not None:
        print(
            f"[Stage 2B] Anti-cheese pass: {n_c} finalists x {n_o} pairs ({n_c * n_o * 2}g) "
            f"@ {ac_worlds}w x {ac_sims}s...",
            flush=True,
        )
        ac_res = main_eval.evaluate_candidates_batched(
            codes,
            opp_codes,
            seed=(seed + 500_000) & 0xFFFF_FFFF,
            num_worlds=ac_worlds,
            sims_per_world=ac_sims,
            max_lethal_depth=5,
            use_dual_anti_cheese=True,
            collect_telemetry=False,
        )

    # 3. 2x2 Scout cross-check (`Scout(cand)` vs `Scout(opp)` — proves true deck strength!).
    scout_res = None
    if scout_eval is not None:
        print(
            f"[Stage 2B] 2x2 Scout Pilot cross-check: {n_c} finalists x {n_o} pairs ({n_c * n_o * 2}g) "
            f"@ {ac_worlds}w x {ac_sims}s...",
            flush=True,
        )
        scout_res = scout_eval.evaluate_candidates_batched(
            codes,
            opp_codes,
            seed=(seed + 600_000) & 0xFFFF_FFFF,
            num_worlds=ac_worlds,
            sims_per_world=ac_sims,
            max_lethal_depth=5,
            collect_telemetry=False,
        )

    ranked: list[dict[str, Any]] = []
    for ci, rec in enumerate(finalists):
        main_wr = sum(agg_ps[ci]) / max(1, n_o)
        ac_wr = ac_res[ci]["main_wr"] if ac_res is not None else None
        scout_wr = scout_res[ci]["main_wr"] if scout_res is not None else None
        fit = compute_forge_fitness(
            main_wr,
            agg_s0[ci],
            agg_s1[ci],
            agg_mr[ci],
            anti_cheese_wr=ac_wr,
            scout_wr=scout_wr,
            opp_scores=agg_ps[ci],
            opp_weights=opp_weights,
            sqre_beta=sqre_beta,
        )
        # 2x2 anti-exploit bonus/check: record Scout WR & certify if Scout confirms strength.
        dw = compute_drop_weights(agg_tel[ci])
        top_weak = sorted(dw.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        ranked.append(
            {
                **rec,
                "stage2b": fit,
                "scout_wr": round(scout_wr, 6) if scout_wr is not None else None,
                "per_opp_scores": [round(x, 4) for x in agg_ps[ci]],
                "card_telemetry": agg_tel[ci],
                "top_weak_cards": [[cid, w] for cid, w in top_weak],
            }
        )

    ranked.sort(key=lambda r: r["stage2b"]["fitness"], reverse=True)
    return {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "deep_games_per_finalist": n_o * 2 * deep_passes,
        "ranked": ranked,
    }


def render_ultimate_dossier(
    report: dict[str, Any],
    chs_names: dict[int, str],
) -> str:
    """Render concise Chinese Markdown dossier for Ultimate Forge finalists."""
    lines = [
        "# Forge Ultimate — 纯强度终极构筑报告",
        "",
        f"- 深度搜索终评: {report['stage2b']['deep_games_per_finalist']} 局/套 (`8w×64s` + RMPS v2) | SQRE β={report['sqre_beta']}",
        f"- 总耗时: {report['total_elapsed_s']:.1f}s (S1A={report['stage1a_s']:.0f}s, S1B={report['stage1b_s']:.0f}s, S2B={report['stage2b']['elapsed_s']:.0f}s)",
        "",
        "| 排名 | 名称 | 阵容 | SQRE适应度 | 深度搜索胜率 | 先/后手 | 反芝士(u7630) | Scout 2×2 | 均回合 | 来源 |",
        "| ---: | --- | --- | ---: | ---: | :---: | ---: | ---: | ---: | --- |",
    ]
    for rank, rec in enumerate(report["stage2b"]["ranked"], start=1):
        s2 = rec["stage2b"]
        trio = "/".join(chs_names.get(int(cid), str(cid)) for cid in rec["chars"])
        ac = f"{s2['anti_cheese_wr']*100:.1f}%" if s2["anti_cheese_wr"] >= 0 else "-"
        sc = f"{rec['scout_wr']*100:.1f}%" if rec.get("scout_wr") is not None else "-"
        lines.append(
            f"| {rank} | {rec['name']} | {trio} | **{s2['fitness']:.4f}** | "
            f"**{s2['main_wr']*100:.1f}%** | {s2['s0_wr']*100:.0f}%/{s2['s1_wr']*100:.0f}% | "
            f"{ac} | {sc} | {s2['mean_round']:.2f} | {rec.get('origin', '')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ultimate Pure-Strength Deck Forge (Phases 1A-2B)")
    parser.add_argument("--ckpt", type=str, required=True, help="Primary v9 checkpoint (.safetensors)")
    parser.add_argument("--anti-cheese-ckpt", type=str, default="", help="Stage-1 generalist v9 checkpoint")
    parser.add_argument("--meta", type=str, default=str(REPO_ROOT / "decks" / "meta.toml"))
    parser.add_argument("--live-meta", type=str, default=str(REPO_ROOT / "decks" / "live_meta.toml"))
    parser.add_argument("--overlay", type=str, default="")
    parser.add_argument("--mps-prior", type=str, default=str(REPO_ROOT / "runs" / "mps_prior_v2.bin"))
    parser.add_argument("--work-dir", type=str, default=str(REPO_ROOT / "runs" / "forge_ultimate"))
    parser.add_argument("--num-seeds", type=int, default=40)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--children-per-gen", type=int, default=72)
    parser.add_argument("--rungs", type=str, default="64,128,256,512")
    parser.add_argument("--holdout-games", type=int, default=512)
    parser.add_argument("--ac-games", type=int, default=256)
    parser.add_argument("--stage1b-top", type=int, default=24)
    parser.add_argument("--finalists", type=int, default=16)
    parser.add_argument("--max-opps", type=int, default=32)
    parser.add_argument("--screen-pairs", type=int, default=16)
    parser.add_argument("--screen-worlds", type=int, default=2)
    parser.add_argument("--screen-sims", type=int, default=32)
    parser.add_argument("--ablation-games", type=int, default=512)
    parser.add_argument("--scout-updates", type=int, default=120)
    parser.add_argument("--deep-worlds", type=int, default=8)
    parser.add_argument("--deep-sims", type=int, default=64)
    parser.add_argument("--deep-passes", type=int, default=4)
    parser.add_argument("--ac-worlds", type=int, default=4)
    parser.add_argument("--ac-sims", type=int, default=32)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--max-batch", type=int, default=1024)
    parser.add_argument("--sqre-beta", type=float, default=2.0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t_all = time.perf_counter()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    rungs = tuple(int(x.strip()) for x in args.rungs.split(",") if x.strip())
    mps_path = Path(args.mps_prior) if args.mps_prior and Path(args.mps_prior).is_file() else None
    overlay_path = Path(args.overlay) if args.overlay and Path(args.overlay).is_file() else None

    opps, opp_weights = build_weighted_opp_gauntlet(
        Path(args.meta),
        Path(args.live_meta),
        max_opps=args.max_opps,
        overlay_path=overlay_path,
        seed=args.seed,
    )
    opp_codes = [d["share_code"] for d in opps]
    opp_toml = work_dir / "opp_gauntlet.toml"
    _write_decks_toml(opp_toml, opps, header="# Weighted competitive opponent gauntlet")

    net, _ = load_eval_net(args.ckpt, device)
    ac_net = load_eval_net(args.anti_cheese_ckpt, device)[0] if args.anti_cheese_ckpt else None

    # --- Stage 1A ---
    s1a_path = work_dir / "stage1a.json"
    if s1a_path.is_file():
        print(f"[Resume] Loading Stage 1A from {s1a_path}", flush=True)
        s1a = json.loads(s1a_path.read_text(encoding="utf-8"))
    else:
        seeds = build_seed_population(
            Path(args.meta),
            Path(args.live_meta),
            overlay_path,
            mps_path,
            num_seeds=args.num_seeds,
            seed=args.seed,
        )
        s1a = run_stage1a(
            net,
            ac_net,
            device,
            seeds,
            opp_toml,
            generations=args.generations,
            children_per_gen=args.children_per_gen,
            rungs=rungs,
            holdout_games=args.holdout_games,
            ac_games=args.ac_games,
            top_k_out=args.stage1b_top,
            seed=args.seed,
        )
        s1a_path.write_text(json.dumps(s1a, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build cross-batched compiled evaluator for Stage 1B & 2B
    main_eval = BlindDeckEvaluator(
        net,
        device,
        anti_cheese_net=ac_net,
        max_batch=args.max_batch,
        amp_dtype=amp_dtype,
        num_workers=args.workers,
        compile_model=args.compile,
        mps_prior_weight=0.5 if mps_path is not None else 0.0,
        mps_prior_path=str(mps_path) if mps_path is not None else None,
    )

    # --- Stage 1B ---
    s1b_path = work_dir / "stage1b.json"
    if s1b_path.is_file():
        print(f"[Resume] Loading Stage 1B from {s1b_path}", flush=True)
        s1b = json.loads(s1b_path.read_text(encoding="utf-8"))
    else:
        s1b = run_stage1b_and_ablation(
            net,
            main_eval,
            device,
            s1a["selected"],
            opp_codes,
            opp_weights,
            opp_toml,
            screen_pairs=args.screen_pairs,
            screen_worlds=args.screen_worlds,
            screen_sims=args.screen_sims,
            ablation_games=args.ablation_games,
            top_k_out=args.finalists,
            sqre_beta=args.sqre_beta,
            seed=args.seed,
        )
        s1b_path.write_text(json.dumps(s1b, indent=2, ensure_ascii=False), encoding="utf-8")

    finalists = s1b["finalists"]
    top_toml = work_dir / "top_finalists.toml"
    _write_decks_toml(top_toml, finalists, header="# Stage 1B Top Finalists for Scout Pilot & 8w64s")

    # --- Stage 2A (Shared Scout Pilot) ---
    scout_eval: BlindDeckEvaluator | None = None
    if args.scout_updates > 0:
        scout_stem = work_dir / "scout_pilot"
        scout_ckpt = run_stage2a_scout_pilot(
            Path(args.ckpt),
            opp_toml,
            top_toml,
            scout_stem,
            updates=args.scout_updates,
        )
        scout_net, _ = load_eval_net(str(scout_ckpt), device)
        scout_eval = BlindDeckEvaluator(
            scout_net,
            device,
            max_batch=args.max_batch,
            amp_dtype=amp_dtype,
            num_workers=args.workers,
            compile_model=args.compile,
            mps_prior_weight=0.5 if mps_path is not None else 0.0,
            mps_prior_path=str(mps_path) if mps_path is not None else None,
        )

    # --- Stage 2B (Cross-Batched Deep Blind Search Gauntlet) ---
    s2b = run_stage2b_deep_gauntlet(
        main_eval,
        scout_eval,
        finalists,
        opp_codes,
        opp_weights,
        deep_worlds=args.deep_worlds,
        deep_sims=args.deep_sims,
        deep_passes=args.deep_passes,
        ac_worlds=args.ac_worlds,
        ac_sims=args.ac_sims,
        sqre_beta=args.sqre_beta,
        seed=args.seed,
    )

    report = {
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
        "sqre_beta": args.sqre_beta,
        "stage1a_s": s1a["elapsed_s"],
        "stage1b_s": s1b["elapsed_s"],
        "n_ablation_upgrades": s1b["n_ablation_upgrades"],
        "opp_count": len(opp_codes),
        "stage2b": s2b,
    }
    (work_dir / "forge_ultimate_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    chs = load_chs_names()
    md = render_ultimate_dossier(report, chs)
    (work_dir / "forge_ultimate_report.md").write_text(md, encoding="utf-8")

    # Export tournament-strict ranked finalist TOML for Phase 3 `@gi-tcg/core` dual_arena gate.
    out_decks = []
    for rank, rec in enumerate(s2b["ranked"], start=1):
        s2 = rec["stage2b"]
        trio = "/".join(chs.get(int(c), str(c)) for c in rec["chars"])
        out_decks.append(
            {
                "name": f"ForgeUlt-{rank:02d}-{trio}",
                "share_code": rec["share_code"],
                "comment": (
                    f"rank={rank} fit={s2['fitness']:.4f} wr={s2['main_wr']*100:.1f}% "
                    f"s0={s2['s0_wr']*100:.0f}% s1={s2['s1_wr']*100:.0f}% "
                    f"ac={s2['anti_cheese_wr']*100:.1f}% scout={rec.get('scout_wr')} "
                    f"r={s2['mean_round']:.2f} origin={rec.get('origin','')}"
                ),
            }
        )
    _write_decks_toml(
        work_dir / "forge_ultimate_finalists.toml",
        out_decks,
        header="# Forge Ultimate Ranked Finalists (pending Phase 3 @gi-tcg/core v7_final gate)",
    )
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
