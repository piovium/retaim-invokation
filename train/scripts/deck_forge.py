# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase C2+: Tournament-strict Deck Forge (`refine` & from-scratch `build` modes).

Hardened against Red-Team statistical & legality findings:
- Uses `legal_cards_for_team(chars, filter_weapons=True)` so unequippable dead weapons
  are excluded from candidate pools.
- Evaluates with `step_cap=1200` (matching `retaim-ai arena`) and computes exact CRN
  paired-difference variance `d_k = cand_p - base_p` across shared `(opp, seed)` pairs.
- Stage-2 fresh-seed holdout (`--holdout-games`, default `2048` on CLI) eliminates
  fixed-seed Winner's Curse from `--games` screening (`512` on CLI).
- Optional per-opponent archetype breakdown (`--matchup-games`) exposes targeted tech swings.
- Mode 2 (`build`) constructs tournament-strict 30-card decks from scratch for a target
  3-character trio via weighted playset seeds + iterative refinement (zero full-deck copying).
- Renders Chinese Markdown dossiers directly from `vendor/genius-invokation/.../CHS/names.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
import time
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from retaim_train.model_v9 import RetaimNetV9

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHS_NAMES_JSON = (
    REPO_ROOT
    / "vendor"
    / "genius-invokation"
    / "packages"
    / "assets-manager"
    / "src"
    / "data"
    / "CHS"
    / "names.json"
)


def load_decks(path: Path) -> list[dict[str, Any]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return list(data["deck"])


def load_chs_names(path: Path | None = None) -> dict[int, str]:
    """Load official ID -> Chinese name mapping from `CHS/names.json`."""
    target = path if path is not None else DEFAULT_CHS_NAMES_JSON
    if not target.is_file():
        return {}
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    out: dict[int, str] = {}
    for k, v in raw.items():
        if isinstance(v, str):
            try:
                out[int(k)] = v
            except (TypeError, ValueError):
                continue
    return out


def _elo_from_score(score: float) -> float:
    s = min(max(score, 1e-4), 1.0 - 1e-4)
    return 400.0 * math.log10(s / (1.0 - s))


def _write_single_deck_toml(path: Path, name: str, share_code: str) -> None:
    safe_name = (
        name.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", " ")
        .replace("\r", " ")
    )
    path.write_text(
        f'[[deck]]\nname = "{safe_name}"\nshare_code = "{share_code}"\n',
        encoding="utf-8",
    )


def _strip_private_fields(stats: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in stats.items() if not k.startswith("_")}


def paired_diff_stats_pp(
    base_pairs: list[float | None],
    cand_pairs: list[float | None],
) -> dict[str, Any]:
    """Compute CRN paired-difference stats `d_k = cand_k - base_k` in percentage points."""
    if len(base_pairs) != len(cand_pairs):
        raise ValueError(
            f"mismatched pair list lengths: base={len(base_pairs)} cand={len(cand_pairs)}"
        )
    diffs = [
        (float(c) - float(b)) * 100.0
        for b, c in zip(base_pairs, cand_pairs)
        if b is not None and c is not None and math.isfinite(float(b)) and math.isfinite(float(c))
    ]
    n = len(diffs)
    if n == 0:
        return {
            "n_pairs": 0,
            "delta_pp": 0.0,
            "se_pp": 0.0,
            "ci_95_pp": [-100.0, 100.0],
        }
    mean_d = sum(diffs) / n
    if n < 2:
        return {
            "n_pairs": n,
            "delta_pp": round(mean_d, 3),
            "se_pp": 0.0,
            "ci_95_pp": [-100.0, 100.0],
        }
    var = sum((x - mean_d) ** 2 for x in diffs) / (n - 1)
    se = math.sqrt(var / n)
    half = 1.96 * se
    lo = max(-100.0, mean_d - half)
    hi = min(100.0, mean_d + half)
    return {
        "n_pairs": n,
        "delta_pp": round(mean_d, 3),
        "se_pp": round(se, 3),
        "ci_95_pp": [round(lo, 3), round(hi, 3)],
    }


def build_candidate_cards(
    characters: tuple[int, int, int],
    *,
    candidate_pools: list[Path] | None = None,
    all_legal: bool = False,
    filter_weapons: bool = True,
) -> list[int]:
    """Return sorted legal card official IDs for `characters` (weapon-filtered by default)."""
    from retaim_train import _retaim_native as native

    legal = [
        int(c)
        for c in native.legal_cards_for_team(list(characters), filter_weapons=filter_weapons)
    ]
    if all_legal or not candidate_pools:
        return legal
    legal_set = set(legal)
    observed: set[int] = set()
    for pool_path in candidate_pools:
        for d in load_decks(pool_path):
            sc = d.get("share_code")
            if not sc:
                continue
            _, cards = native.decode_share_code_full(str(sc))
            for cid in cards:
                ci = int(cid)
                if ci in legal_set:
                    observed.add(ci)
    return sorted(observed)


def build_card_weights(
    candidate_pool: list[int],
    weight_pools: list[Path] | None = None,
    *,
    smoothing: float = 0.25,
    day0_floor: float = 0.0,
    day0_ids: set[int] | None = None,
) -> dict[int, float]:
    """Estimate smooth sampling weights for `candidate_pool` from deck pools.

    By default (`day0_floor=0.0`), weights are strictly `count + smoothing` so `--all-legal`
    never inflates hundreds of unplayable `count == 0` cards. Pass `day0_floor > 0` (optionally
    scoped to `day0_ids`) to give Day-0 / newly released unseen cards a sampling floor.
    """
    if smoothing < 0.0:
        raise ValueError(f"smoothing must be >= 0, got {smoothing}")
    if day0_floor < 0.0:
        raise ValueError(f"day0_floor must be >= 0, got {day0_floor}")
    from retaim_train import _retaim_native as native

    pool_set = {int(c) for c in candidate_pool}
    counts: Counter[int] = Counter()
    if weight_pools:
        for pool_path in weight_pools:
            if not pool_path.is_file():
                continue
            for d in load_decks(pool_path):
                sc = d.get("share_code")
                if not sc:
                    continue
                try:
                    _, cards = native.decode_share_code_full(str(sc))
                except ValueError:
                    continue
                for cid in cards:
                    ci = int(cid)
                    if ci in pool_set:
                        counts[ci] += 1
    out: dict[int, float] = {}
    for c in candidate_pool:
        ci = int(c)
        cnt = counts.get(ci, 0)
        w = float(cnt) + smoothing
        if day0_floor > 0.0 and cnt == 0 and (day0_ids is None or ci in day0_ids):
            w = max(w, day0_floor)
        out[ci] = w
    return out


def generate_swap_candidates(
    characters: tuple[int, int, int],
    base_cards: tuple[int, ...],
    candidate_pool: list[int],
    *,
    include_singletons: bool = False,
    max_swaps: int | None = None,
    rng: random.Random | None = None,
    drop_weights: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    """Generate tournament-strict legal `-k x old -> +k x new` swap candidates.

    When `rng` or `drop_weights` is provided, removable slots and replacement cards are
    ordered/sampled across the full deck & legal pool (weighted by `drop_weights` when given)
    instead of deterministically truncating at the lowest official card IDs.
    """
    from retaim_train import _retaim_native as native

    if len(base_cards) != 30:
        raise ValueError(f"base_cards must have length 30, got {len(base_cards)}")
    if max_swaps is not None and max_swaps <= 0:
        return []
    counts = Counter(int(c) for c in base_cards)
    char_list = list(characters)
    pool_set = sorted({int(c) for c in candidate_pool})
    seen_sigs: set[tuple[int, ...]] = {tuple(sorted(int(c) for c in base_cards))}
    out: list[dict[str, Any]] = []

    removable_2 = sorted(cid for cid, cnt in counts.items() if cnt == 2)
    removable_1 = sorted(cid for cid, cnt in counts.items() if cnt >= 1)

    if rng is not None or drop_weights is not None:
        dw = drop_weights or {}
        if rng is not None:
            # Efraimidis-Spirakis weighted key ordering so every slot & card across the full
            # ID range has fair coverage even under small `max_swaps`.
            def _order_drops(items: list[int]) -> list[int]:
                scored = []
                for cid in items:
                    w = max(1e-3, float(dw.get(cid, 1.0)))
                    u = max(1e-12, rng.random())
                    scored.append((u ** (1.0 / w), cid))
                scored.sort(key=lambda x: x[0], reverse=True)
                return [cid for _, cid in scored]

            rem2_ord = _order_drops(removable_2)
            rem1_ord = _order_drops(removable_1)
            pool_ord = list(pool_set)
            rng.shuffle(pool_ord)
        else:
            rem2_ord = sorted(removable_2, key=lambda c: (-float(dw.get(c, 1.0)), c))
            rem1_ord = sorted(removable_1, key=lambda c: (-float(dw.get(c, 1.0)), c))
            pool_ord = pool_set

        # Diagonal stride across `(rems × pool_ord)` so EVERY emitted swap varies BOTH `old_id`
        # AND `new_id` across the full deck and full legal pool, even under small `max_swaps`.
        def _emit_round_robin(rems: list[int], copies: int, cap: int | None) -> bool:
            if not rems or not pool_ord:
                return False
            n_r = len(rems)
            n_p = len(pool_ord)
            for offset in range(n_r):
                for step in range(n_p):
                    old_id = rems[(step + offset) % n_r]
                    new_id = pool_ord[step]
                    if copies == 2:
                        if counts.get(new_id, 0) != 0:
                            continue
                        new_cards = [new_id if int(c) == old_id else int(c) for c in base_cards]
                    else:
                        if new_id == old_id or counts.get(new_id, 0) >= 2:
                            continue
                        new_cards = [int(c) for c in base_cards]
                        new_cards[new_cards.index(old_id)] = new_id
                    sig = tuple(sorted(new_cards))
                    if sig in seen_sigs:
                        continue
                    try:
                        new_code = native.encode_share_code_strict(char_list, new_cards)
                    except (ValueError, OverflowError):
                        continue
                    seen_sigs.add(sig)
                    out.append(
                        {
                            "copies": copies,
                            "remove": [old_id] * copies,
                            "add": [new_id] * copies,
                            "cards": new_cards,
                            "share_code": new_code,
                            "label": f"-{copies}x{old_id}+{copies}x{new_id}",
                        }
                    )
                    if cap is not None and len(out) >= cap:
                        return True
            return False

        if include_singletons:
            # Interleave 2-copy and 1-copy (including 2->1+1 splits) fairly under `max_swaps`.
            pair_cap = max_swaps // 2 if max_swaps is not None else None
            if pair_cap is not None and pair_cap > 0:
                _emit_round_robin(rem2_ord, 2, pair_cap)
                _emit_round_robin(rem1_ord, 1, max_swaps)
                if len(out) < max_swaps:
                    _emit_round_robin(rem2_ord, 2, max_swaps)
            else:
                if not _emit_round_robin(rem2_ord, 2, max_swaps):
                    _emit_round_robin(rem1_ord, 1, max_swaps)
        else:
            _emit_round_robin(rem2_ord, 2, max_swaps)
        return out

    for old_id in removable_2:
        for new_id in pool_set:
            if counts.get(new_id, 0) != 0:
                continue
            new_cards = [new_id if int(c) == old_id else int(c) for c in base_cards]
            sig = tuple(sorted(new_cards))
            if sig in seen_sigs:
                continue
            try:
                new_code = native.encode_share_code_strict(char_list, new_cards)
            except (ValueError, OverflowError):
                continue
            seen_sigs.add(sig)
            out.append(
                {
                    "copies": 2,
                    "remove": [old_id, old_id],
                    "add": [new_id, new_id],
                    "cards": new_cards,
                    "share_code": new_code,
                    "label": f"-2x{old_id}+2x{new_id}",
                }
            )
            if max_swaps is not None and len(out) >= max_swaps:
                return out

    if include_singletons:
        for old_id in removable_1:
            for new_id in pool_set:
                if new_id == old_id or counts.get(new_id, 0) >= 2:
                    continue
                new_cards = [int(c) for c in base_cards]
                pos = new_cards.index(old_id)
                new_cards[pos] = new_id
                sig = tuple(sorted(new_cards))
                if sig in seen_sigs:
                    continue
                try:
                    new_code = native.encode_share_code_strict(char_list, new_cards)
                except ValueError:
                    continue
                seen_sigs.add(sig)
                out.append(
                    {
                        "copies": 1,
                        "remove": [old_id],
                        "add": [new_id],
                        "cards": new_cards,
                        "share_code": new_code,
                        "label": f"-1x{old_id}+1x{new_id}",
                    }
                )
                if max_swaps is not None and len(out) >= max_swaps:
                    return out

    return out


def generate_from_scratch_seeds(
    characters: tuple[int, int, int],
    candidate_pool: list[int],
    card_weights: dict[int, float] | None = None,
    *,
    num_seeds: int = 16,
    seed: int = 42,
) -> list[str]:
    """Synthesize diverse tournament-strict 30-card decks from scratch for `characters`."""
    from retaim_train import _retaim_native as native

    if num_seeds <= 0:
        return []
    char_list = list(characters)
    pool = sorted({int(c) for c in candidate_pool})
    if len(pool) < 15:
        raise ValueError(f"need >= 15 legal cards to build a 30-card deck, got {len(pool)}")
    weights_map = {
        int(c): max(1e-3, float((card_weights or {}).get(int(c), 1.0))) for c in pool
    }
    rng = random.Random(seed)
    seen: set[tuple[int, ...]] = set()
    seeds: list[str] = []

    def _weighted_pick(items: list[int]) -> int:
        ws = [weights_map[c] for c in items]
        return rng.choices(items, weights=ws, k=1)[0]

    # Hoist REGISTRY_V2 singleton Legend/Blessing tag-bit lookups and buckets outside retry loop.
    # Final legality is always verified by `encode_share_code_strict`.
    legend_raw, blessing_raw = native.singleton_card_ids()
    legend_ids = {int(c) for c in legend_raw}
    blessing_ids = {int(c) for c in blessing_raw}
    talents = [c for c in pool if 200_000 <= c < 300_000]
    legends = [c for c in pool if c in legend_ids]
    blessings = [c for c in pool if c in blessing_ids]
    resonances = [
        c
        for c in pool
        if 331_000 <= c < 332_000 and c not in blessing_ids and c not in legend_ids
    ]
    general = [c for c in pool if c not in legend_ids and c not in blessing_ids]

    max_attempts = max(num_seeds * 16, 64)
    for _ in range(max_attempts):
        if len(seeds) >= num_seeds:
            break
        cards: list[int] = []
        used: Counter[int] = Counter()

        # Include 0..1 Arcane Legend in ~75% of seeds to diversify without forcing one.
        if legends and rng.random() < 0.75:
            leg = _weighted_pick(legends)
            cards.append(leg)
            used[leg] = 1

        # Include 0..1 Elemental Blessing (strict singleton) in ~65% of seeds.
        if blessings and len(cards) < 30 and rng.random() < 0.65:
            bls = _weighted_pick(blessings)
            cards.append(bls)
            used[bls] = 1

        # Include 2x of 0..2 legal resonances when available.
        if resonances and rng.random() < 0.85:
            res_pool = list(resonances)
            for _ in range(min(2, len(res_pool))):
                if len(cards) + 2 > 30:
                    break
                if rng.random() < 0.70:
                    pick = _weighted_pick(res_pool)
                    res_pool.remove(pick)
                    if used[pick] == 0:
                        cards.extend([pick, pick])
                        used[pick] = 2

        # Optionally include 2x of 1 legal talent in ~60% of seeds.
        if talents and len(cards) + 2 <= 30 and rng.random() < 0.60:
            t_pick = _weighted_pick(talents)
            if used[t_pick] == 0:
                cards.extend([t_pick, t_pick])
                used[t_pick] = 2

        # Fill remainder with frequency-weighted 2x playsets (falling back to 1x to hit 30).
        guard = 0
        while len(cards) < 30 and guard < 200:
            guard += 1
            rem = 30 - len(cards)
            avail = [c for c in general if used[c] == 0]
            if not avail:
                avail = [c for c in general if used[c] < 2]
            if not avail:
                break
            pick = _weighted_pick(avail)
            add_n = 2 if (rem >= 2 and used[pick] == 0 and (rem > 2 or rng.random() < 0.85)) else 1
            if add_n == 2:
                trial = cards + [pick, pick]
            else:
                trial = cards + [pick]
            if len(trial) == 30:
                try:
                    native.encode_share_code_strict(char_list, trial)
                except (ValueError, OverflowError):
                    continue
            cards = trial
            used[pick] += add_n

        if len(cards) != 30:
            continue
        sig = tuple(sorted(cards))
        if sig in seen:
            continue
        try:
            code = native.encode_share_code_strict(char_list, cards)
        except (ValueError, OverflowError):
            continue
        seen.add(sig)
        seeds.append(code)

    return seeds


@torch.no_grad()
def eval_paired_share_codes(
    net: Any,
    device: torch.device,
    cand_code: str,
    opp_toml_path: Path,
    num_games: int,
    seed: int,
    *,
    step_cap: int = 1200,
) -> dict[str, Any]:
    """Evaluate `cand_code` vs `opp_toml_path` using paired-seat CRN `paired_focus_eval`."""
    from retaim_train import _retaim_native as native
    from retaim_train.cuda_arena import paired_score_ci_95
    from retaim_train.eval import _alloc_eval_host

    if num_games < 2 or num_games % 2 != 0:
        raise ValueError(f"num_games must be an even integer >= 2, got {num_games}")
    if step_cap < 1:
        raise ValueError(f"step_cap must be >= 1, got {step_cap}")
    if not opp_toml_path.is_file():
        raise FileNotFoundError(f"opponent deck TOML not found: {opp_toml_path}")

    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    with tempfile.TemporaryDirectory() as tmpdir:
        cand_toml = Path(tmpdir) / "cand.toml"
        _write_single_deck_toml(cand_toml, "Cand", cand_code)
        env = native.PyBatchEnv.paired_focus_eval(
            num_games,
            seed,
            str(cand_toml),
            str(opp_toml_path),
        )
        buf, ptrs = _alloc_eval_host(num_games)
        env.encode_all_into_ptrs(ptrs)

        finished = [False] * num_games
        scores = [0.5] * num_games
        fin_rounds = [0] * num_games
        chosen = torch.full((num_games,), 67, dtype=torch.int64)
        for _ in range(step_cap):
            active_idx = [k for k in range(num_games) if not finished[k]]
            if not active_idx:
                break
            chosen.fill_(67)
            idx_t = torch.tensor(active_idx, dtype=torch.long)
            obs_t = buf["obs"].index_select(0, idx_t).to(device)
            tok_t = buf["tok"].index_select(0, idx_t).to(device)
            eq_t = buf["eq"].index_select(0, idx_t).to(device)
            msk_t = buf["mask"].index_select(0, idx_t).to(device)
            md_t = (
                buf["my_deck"].index_select(0, idx_t).to(device)
                if isinstance(getattr(net, "_orig_mod", net), RetaimNetV9)
                else None
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                if md_t is not None:
                    lp_t, _ = net.forward_policy(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)
                else:
                    lp_t, _ = net.forward_policy(obs_t, tok_t, eq_t, msk_t)
            preds = lp_t.argmax(dim=-1).cpu().tolist()
            for gi, act in zip(active_idx, preds):
                chosen[gi] = int(act)
            env.step_range_into_ptrs(0, num_games, chosen.data_ptr(), True, ptrs)
            dones = buf["dones"].tolist()
            winners = buf["winners"].tolist()
            rounds_now = buf["fin_rounds"].tolist()
            for k in range(num_games):
                if dones[k] and not finished[k]:
                    finished[k] = True
                    fin_rounds[k] = int(rounds_now[k])
                    seat_cand = k % 2
                    if winners[k] == seat_cand:
                        scores[k] = 1.0
                    elif winners[k] <= 1:
                        scores[k] = 0.0
                    else:
                        scores[k] = 0.5

    done_scores = [scores[k] for k in range(num_games) if finished[k]]
    s0_scores = [scores[k] for k in range(num_games) if finished[k] and k % 2 == 0]
    s1_scores = [scores[k] for k in range(num_games) if finished[k] and k % 2 == 1]
    done_rounds = [fin_rounds[k] for k in range(num_games) if finished[k]]
    played = len(done_scores)
    wins = sum(1.0 for s in done_scores if s == 1.0)
    draws = sum(1.0 for s in done_scores if s == 0.5)
    losses = sum(1.0 for s in done_scores if s == 0.0)
    wr = (sum(done_scores) / played) if played > 0 else 0.5
    s0_wr = (sum(s0_scores) / len(s0_scores)) if s0_scores else 0.5
    s1_wr = (sum(s1_scores) / len(s1_scores)) if s1_scores else 0.5
    mean_round = (sum(done_rounds) / played) if played > 0 else 0.0

    pair_means_opt: list[float | None] = [
        (0.5 * (scores[2 * p] + scores[2 * p + 1]))
        if (finished[2 * p] and finished[2 * p + 1])
        else None
        for p in range(num_games // 2)
    ]
    pair_means = [m for m in pair_means_opt if m is not None]
    ci_lo, ci_hi = paired_score_ci_95(pair_means) if pair_means else (0.0, 1.0)
    return {
        "played": played,
        "unfinished": num_games - played,
        "wins": int(wins),
        "losses": int(losses),
        "draws": int(draws),
        "win_rate": round(wr, 6),
        "seat_0_wr": round(s0_wr, 6),
        "seat_1_wr": round(s1_wr, 6),
        "mean_round": round(mean_round, 3),
        "paired_score_ci_95": [round(ci_lo, 6), round(ci_hi, 6)],
        "elo_delta": round(_elo_from_score(wr), 2),
        "paired_elo_ci_95": [round(_elo_from_score(ci_lo), 2), round(_elo_from_score(ci_hi), 2)],
        "_pair_means": pair_means_opt,
    }


def _select_stratified_opponents(
    raw_opps: list[dict[str, Any]],
    top_n: int,
) -> list[dict[str, Any]]:
    """Select up to `top_n` opponents by descending weight, striding distinct trios on ties."""
    from retaim_train import _retaim_native as native

    if top_n <= 0:
        return []
    if len(raw_opps) <= top_n:
        return list(raw_opps)

    bands: dict[float, list[dict[str, Any]]] = {}
    for opp in raw_opps:
        w = float(opp.get("weight", 1.0))
        key = round(w if math.isfinite(w) else 0.0, 6)
        bands.setdefault(key, []).append(opp)

    selected: list[dict[str, Any]] = []
    for w_key in sorted(bands.keys(), reverse=True):
        if len(selected) >= top_n:
            break
        need = top_n - len(selected)
        group = bands[w_key]
        distinct: list[dict[str, Any]] = []
        dups: list[dict[str, Any]] = []
        seen_trios: set[tuple[int, int, int] | str] = set()
        for opp in group:
            sc = str(opp.get("share_code", ""))
            trio_key: tuple[int, int, int] | str
            if sc:
                try:
                    ch, _ = native.decode_share_code_full(sc)
                    s_ch = sorted(int(c) for c in ch)
                    trio_key = (s_ch[0], s_ch[1], s_ch[2])
                except ValueError:
                    trio_key = str(opp.get("name", sc))
            else:
                trio_key = str(opp.get("name", ""))
            if trio_key not in seen_trios:
                seen_trios.add(trio_key)
                distinct.append(opp)
            else:
                dups.append(opp)

        if len(distinct) >= need:
            if need == 1:
                selected.append(distinct[0])
            else:
                m = len(distinct)
                idxs = [round(i * (m - 1) / (need - 1)) for i in range(need)]
                selected.extend(distinct[idx] for idx in idxs)
        else:
            selected.extend(distinct)
            rem = need - len(distinct)
            selected.extend(dups[:rem])
    return selected


def eval_per_opponent_breakdown(
    net: Any,
    device: torch.device,
    base_code: str,
    cand_code: str,
    opp_toml_path: Path,
    *,
    games_per_opp: int,
    top_n: int,
    seed: int,
    step_cap: int = 1200,
) -> list[dict[str, Any]]:
    """Evaluate baseline vs candidate separately against `top_n` weight-sorted/strided opponents."""
    from retaim_train import _retaim_native as native

    if games_per_opp <= 0 or top_n <= 0:
        return []
    opps = _select_stratified_opponents(load_decks(opp_toml_path), top_n)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, opp in enumerate(opps):
            sc = opp.get("share_code")
            if not sc:
                continue
            opp_name = str(opp.get("name", f"opp_{i}"))
            opp_p = Path(tmpdir) / f"opp_{i}.toml"
            _write_single_deck_toml(opp_p, opp_name, str(sc))
            opp_seed = (seed + 7_919 * (i + 1)) & 0xFFFF_FFFF
            b_st = eval_paired_share_codes(
                net, device, base_code, opp_p, games_per_opp, opp_seed, step_cap=step_cap
            )
            c_st = eval_paired_share_codes(
                net, device, cand_code, opp_p, games_per_opp, opp_seed, step_cap=step_cap
            )
            diff = paired_diff_stats_pp(b_st.get("_pair_means", []), c_st.get("_pair_means", []))
            try:
                opp_chars = [int(x) for x in native.decode_share_code_full(str(sc))[0]]
            except ValueError:
                opp_chars = []
            rows.append(
                {
                    "name": opp_name,
                    "characters": opp_chars,
                    "base_wr": b_st["win_rate"],
                    "cand_wr": c_st["win_rate"],
                    "delta_pp": diff["delta_pp"],
                    "paired_diff_ci_95_pp": diff["ci_95_pp"],
                    "n_pairs": diff["n_pairs"],
                }
            )
    return rows


def select_promoted_swap(
    base_wr: float,
    ranked_results: list[dict[str, Any]],
    *,
    min_delta_pp: float = 3.0,
    h2h_min_ci_low: float = 0.50,
    require_h2h: bool = False,
    require_holdout: bool = False,
) -> dict[str, Any] | None:
    """Fail-closed Day-0 significance gate for promoting a refined deck."""
    if not ranked_results:
        return None
    if not math.isfinite(base_wr) or not math.isfinite(min_delta_pp):
        return None
    best = ranked_results[0]
    best_wr = float(best.get("win_rate", float("nan")))
    if not math.isfinite(best_wr):
        return None
    if int(best.get("played", 0)) <= 0:
        return None

    if require_holdout:
        ho = best.get("holdout")
        if ho is None or int(ho.get("played", 0)) <= 0:
            return None
        ho_delta = float(ho.get("delta_pp", float("nan")))
        ho_ci = ho.get("paired_diff_ci_95_pp", [-100.0, 100.0])
        ho_ci_lo = float(ho_ci[0]) if len(ho_ci) >= 1 else float("nan")
        if not (math.isfinite(ho_delta) and math.isfinite(ho_ci_lo)):
            return None
        if ho_delta < min_delta_pp or ho_ci_lo <= 0.0:
            return None
    else:
        delta_pp = (best_wr - float(base_wr)) * 100.0
        if delta_pp < min_delta_pp:
            return None

    h2h = best.get("h2h")
    if require_h2h and h2h is None:
        return None
    if h2h is not None:
        if "played" in h2h and int(h2h["played"]) <= 0:
            return None
        h2h_wr = float(h2h.get("win_rate", float("nan")))
        h2h_ci_lo = float(h2h["paired_score_ci_95"][0])
        if not math.isfinite(h2h_wr) or not math.isfinite(h2h_ci_lo):
            return None
        if h2h_wr <= 0.5:
            return None
        if h2h_ci_lo < h2h_min_ci_low:
            return None
    return best


def refine_deck(
    net: Any,
    device: torch.device,
    base_code: str,
    opp_toml_path: Path,
    candidate_pool: list[int],
    *,
    games: int = 128,
    holdout_games: int = 0,
    holdout_topk: int = 4,
    holdout_seed: int | None = None,
    h2h_games: int = 0,
    matchup_games: int = 0,
    matchup_top_n: int = 8,
    seed: int = 42,
    step_cap: int = 1200,
    include_singletons: bool = False,
    max_swaps: int | None = None,
    top_k: int = 10,
    min_delta_pp: float = 3.0,
    h2h_min_ci_low: float = 0.50,
) -> dict[str, Any]:
    """Run Red-Team-gated deck refinement (`refine` mode) with optional fresh-seed holdout."""
    from retaim_train import _retaim_native as native

    if games < 2 or games % 2 != 0:
        raise ValueError(f"games must be an even integer >= 2, got {games}")
    if holdout_games < 0 or (holdout_games != 0 and (holdout_games < 2 or holdout_games % 2 != 0)):
        raise ValueError(f"holdout_games must be 0 or an even integer >= 2, got {holdout_games}")
    if h2h_games < 0 or (h2h_games != 0 and (h2h_games < 2 or h2h_games % 2 != 0)):
        raise ValueError(f"h2h_games must be 0 or an even integer >= 2, got {h2h_games}")
    if matchup_games < 0 or (matchup_games != 0 and (matchup_games < 2 or matchup_games % 2 != 0)):
        raise ValueError(f"matchup_games must be 0 or an even integer >= 2, got {matchup_games}")
    if not (math.isfinite(h2h_min_ci_low) and 0.0 < h2h_min_ci_low <= 1.0):
        raise ValueError(f"h2h_min_ci_low must be in (0, 1], got {h2h_min_ci_low}")
    if not math.isfinite(min_delta_pp):
        raise ValueError(f"min_delta_pp must be finite, got {min_delta_pp}")
    if not opp_toml_path.is_file():
        raise FileNotFoundError(f"opponent deck TOML not found: {opp_toml_path}")

    chars_raw, cards_raw = native.decode_share_code_full(base_code)
    chars = (int(chars_raw[0]), int(chars_raw[1]), int(chars_raw[2]))
    cards = tuple(int(c) for c in cards_raw)
    try:
        canonical_base = native.encode_share_code_strict(list(chars), list(cards))
        base_is_strict_legal = True
    except ValueError:
        canonical_base = base_code
        base_is_strict_legal = False

    swaps = generate_swap_candidates(
        chars,
        cards,
        candidate_pool,
        include_singletons=include_singletons,
        max_swaps=max_swaps,
        rng=random.Random(seed),
    )
    t0 = time.perf_counter()
    base_raw = eval_paired_share_codes(
        net, device, canonical_base, opp_toml_path, games, seed, step_cap=step_cap
    )
    if int(base_raw["played"]) <= 0:
        raise RuntimeError(
            "baseline evaluation finished 0 games; refusing to promote against phantom baseline"
        )
    base_wr = float(base_raw["win_rate"])
    base_pairs = base_raw.get("_pair_means", [])

    scored: list[dict[str, Any]] = []
    for idx, sw in enumerate(swaps):
        st = eval_paired_share_codes(
            net, device, sw["share_code"], opp_toml_path, games, seed, step_cap=step_cap
        )
        diff = paired_diff_stats_pp(base_pairs, st.get("_pair_means", []))
        delta_pp = diff["delta_pp"] if diff["n_pairs"] > 0 else round((float(st["win_rate"]) - base_wr) * 100.0, 3)
        scored.append(
            {
                "label": sw["label"],
                "copies": sw["copies"],
                "remove": sw["remove"],
                "add": sw["add"],
                "share_code": sw["share_code"],
                "win_rate": st["win_rate"],
                "delta_pp": delta_pp,
                "paired_diff_ci_95_pp": diff["ci_95_pp"],
                "paired_score_ci_95": st["paired_score_ci_95"],
                "played": st["played"],
            }
        )
        if (idx + 1) % 25 == 0 or idx + 1 == len(swaps):
            print(f"[DeckForge] {idx + 1}/{len(swaps)} swaps evaluated in {time.perf_counter() - t0:.1f}s")

    scored.sort(key=lambda r: (float(r["delta_pp"]), float(r["paired_diff_ci_95_pp"][0])), reverse=True)
    top_results = scored[: max(1, top_k)]

    holdout_base_stats: dict[str, Any] | None = None
    eff_holdout_seed: int | None = None
    require_holdout = holdout_games > 0
    if require_holdout and top_results:
        eff_holdout_seed = (
            int(holdout_seed) & 0xFFFF_FFFF
            if holdout_seed is not None
            else ((seed + 500_003) & 0xFFFF_FFFF)
        )
        if eff_holdout_seed == (seed & 0xFFFF_FFFF):
            eff_holdout_seed = (eff_holdout_seed + 1) & 0xFFFF_FFFF
        ho_base = eval_paired_share_codes(
            net,
            device,
            canonical_base,
            opp_toml_path,
            holdout_games,
            eff_holdout_seed,
            step_cap=step_cap,
        )
        ho_base_pairs = ho_base.get("_pair_means", [])
        holdout_base_stats = _strip_private_fields(ho_base)
        for cand in top_results[: max(1, holdout_topk)]:
            ho_st = eval_paired_share_codes(
                net,
                device,
                cand["share_code"],
                opp_toml_path,
                holdout_games,
                eff_holdout_seed,
                step_cap=step_cap,
            )
            ho_diff = paired_diff_stats_pp(ho_base_pairs, ho_st.get("_pair_means", []))
            cand["holdout"] = {
                "seed": eff_holdout_seed,
                "played": ho_st["played"],
                "win_rate": ho_st["win_rate"],
                "base_win_rate": ho_base["win_rate"],
                "delta_pp": ho_diff["delta_pp"],
                "se_pp": ho_diff["se_pp"],
                "paired_diff_ci_95_pp": ho_diff["ci_95_pp"],
            }
        # Re-rank holdout-evaluated candidates by holdout paired delta_pp.
        top_results.sort(
            key=lambda r: (
                1 if "holdout" in r else 0,
                float(r["holdout"]["delta_pp"]) if "holdout" in r else float(r["delta_pp"]),
                float(r["holdout"]["paired_diff_ci_95_pp"][0]) if "holdout" in r else -100.0,
            ),
            reverse=True,
        )

    require_h2h = h2h_games > 0
    if require_h2h and top_results:
        best = top_results[0]
        raw_delta_pp = float(best["holdout"]["delta_pp"]) if "holdout" in best else float(best["delta_pp"])
        if int(best["played"]) > 0 and math.isfinite(raw_delta_pp) and raw_delta_pp >= min_delta_pp:
            with tempfile.TemporaryDirectory() as tmpdir:
                base_toml = Path(tmpdir) / "base.toml"
                _write_single_deck_toml(base_toml, "Base", canonical_base)
                h2h_seed = (seed + 100_000) & 0xFFFF_FFFF
                h2h_raw = eval_paired_share_codes(
                    net, device, best["share_code"], base_toml, h2h_games, h2h_seed, step_cap=step_cap
                )
                best["h2h"] = _strip_private_fields(h2h_raw)

    matchups: list[dict[str, Any]] = []
    if matchup_games > 0 and top_results:
        m_seed = (eff_holdout_seed if eff_holdout_seed is not None else seed)
        matchups = eval_per_opponent_breakdown(
            net,
            device,
            canonical_base,
            top_results[0]["share_code"],
            opp_toml_path,
            games_per_opp=matchup_games,
            top_n=matchup_top_n,
            seed=m_seed,
            step_cap=step_cap,
        )

    promoted = select_promoted_swap(
        base_wr,
        top_results,
        min_delta_pp=min_delta_pp,
        h2h_min_ci_low=h2h_min_ci_low,
        require_h2h=require_h2h,
        require_holdout=require_holdout,
    )
    verdict = "promoted" if promoted is not None else "no_promotion_base_near_optimal"
    return {
        "mode": "refine",
        "characters": list(chars),
        "base_share_code": canonical_base,
        "base_cards": list(cards),
        "base_is_strict_legal": base_is_strict_legal,
        "base_stats": _strip_private_fields(base_raw),
        "holdout_base_stats": holdout_base_stats,
        "holdout_games": holdout_games,
        "holdout_seed": eff_holdout_seed,
        "num_candidate_cards": len(candidate_pool),
        "num_swaps_evaluated": len(scored),
        "min_delta_pp": min_delta_pp,
        "h2h_games": h2h_games,
        "h2h_min_ci_low": h2h_min_ci_low,
        "step_cap": step_cap,
        "search_verified": False,
        "verdict": verdict,
        "top_swaps": top_results,
        "matchups": matchups,
        "promoted": promoted,
        "promoted_share_code": promoted["share_code"] if promoted is not None else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def build_deck(
    net: Any,
    device: torch.device,
    characters: tuple[int, int, int],
    opp_toml_path: Path,
    candidate_pool: list[int],
    card_weights: dict[int, float] | None = None,
    *,
    num_seeds: int = 16,
    games: int = 256,
    build_rounds: int = 2,
    max_swaps_per_round: int = 64,
    holdout_games: int = 0,
    holdout_seed: int | None = None,
    reference_code: str = "",
    matchup_games: int = 0,
    matchup_top_n: int = 8,
    seed: int = 42,
    step_cap: int = 1200,
) -> dict[str, Any]:
    """Build a tournament-strict 30-card deck from scratch for `characters` (`build` mode)."""
    from retaim_train import _retaim_native as native

    if games < 2 or games % 2 != 0:
        raise ValueError(f"games must be an even integer >= 2, got {games}")
    if holdout_games < 0 or (holdout_games != 0 and (holdout_games < 2 or holdout_games % 2 != 0)):
        raise ValueError(f"holdout_games must be 0 or an even integer >= 2, got {holdout_games}")
    if matchup_games < 0 or (matchup_games != 0 and (matchup_games < 2 or matchup_games % 2 != 0)):
        raise ValueError(f"matchup_games must be 0 or an even integer >= 2, got {matchup_games}")
    if not opp_toml_path.is_file():
        raise FileNotFoundError(f"opponent deck TOML not found: {opp_toml_path}")

    t0 = time.perf_counter()
    seeds = generate_from_scratch_seeds(
        characters, candidate_pool, card_weights, num_seeds=num_seeds, seed=seed
    )
    if not seeds:
        raise RuntimeError("failed to generate any strict-legal from-scratch seed deck")

    seed_scores: list[dict[str, Any]] = []
    for idx, sc in enumerate(seeds):
        st = eval_paired_share_codes(
            net, device, sc, opp_toml_path, games, seed, step_cap=step_cap
        )
        seed_scores.append(
            {
                "seed_idx": idx,
                "share_code": sc,
                "win_rate": st["win_rate"],
                "played": st["played"],
                "paired_score_ci_95": st["paired_score_ci_95"],
                "_pair_means": st.get("_pair_means", []),
            }
        )
    valid_seed_scores = [
        r for r in seed_scores if int(r["played"]) > 0 and math.isfinite(float(r["win_rate"]))
    ]
    if not valid_seed_scores:
        raise RuntimeError("all from-scratch seeds finished 0 valid games")
    valid_seed_scores.sort(key=lambda r: float(r["win_rate"]), reverse=True)
    seed_scores = valid_seed_scores
    cur_code = str(seed_scores[0]["share_code"])
    cur_stats = seed_scores[0]
    cur_pairs = cur_stats["_pair_means"]
    history: list[dict[str, Any]] = []
    used_seeds: set[int] = {seed & 0xFFFF_FFFF}
    rng = random.Random(seed + 1337)

    for rnd in range(max(0, build_rounds)):
        _, cur_cards_raw = native.decode_share_code_full(cur_code)
        cur_cards = tuple(int(c) for c in cur_cards_raw)
        all_swaps = generate_swap_candidates(characters, cur_cards, candidate_pool, max_swaps=None)
        if not all_swaps:
            break
        if len(all_swaps) > max_swaps_per_round:
            swaps = rng.sample(all_swaps, max_swaps_per_round)
        else:
            swaps = all_swaps
        rnd_seed = (seed + 1_009 * (rnd + 1)) & 0xFFFF_FFFF
        used_seeds.add(rnd_seed)
        base_r = eval_paired_share_codes(
            net, device, cur_code, opp_toml_path, games, rnd_seed, step_cap=step_cap
        )
        if int(base_r["played"]) <= 0:
            history.append({"round": rnd + 1, "swaps_tested": 0, "accepted": None})
            break
        base_r_pairs = base_r.get("_pair_means", [])
        best_sw: dict[str, Any] | None = None
        best_diff: dict[str, Any] | None = None
        best_st: dict[str, Any] | None = None
        for sw in swaps:
            st = eval_paired_share_codes(
                net, device, sw["share_code"], opp_toml_path, games, rnd_seed, step_cap=step_cap
            )
            diff = paired_diff_stats_pp(base_r_pairs, st.get("_pair_means", []))
            if (
                int(st["played"]) > 0
                and int(diff["n_pairs"]) >= 2
                and math.isfinite(float(diff["delta_pp"]))
                and math.isfinite(float(diff["ci_95_pp"][0]))
                and float(diff["delta_pp"]) > 0.0
                and float(diff["ci_95_pp"][0]) > 0.0
                and (best_diff is None or float(diff["delta_pp"]) > float(best_diff["delta_pp"]))
            ):
                best_sw = sw
                best_diff = diff
                best_st = st
        if best_sw is None or best_diff is None or best_st is None:
            history.append({"round": rnd + 1, "swaps_tested": len(swaps), "accepted": None})
            break
        history.append(
            {
                "round": rnd + 1,
                "swaps_tested": len(swaps),
                "accepted": best_sw["label"],
                "remove": best_sw["remove"],
                "add": best_sw["add"],
                "delta_pp": best_diff["delta_pp"],
                "paired_diff_ci_95_pp": best_diff["ci_95_pp"],
                "win_rate": best_st["win_rate"],
            }
        )
        cur_code = best_sw["share_code"]
        cur_stats = _strip_private_fields(best_st)
        cur_pairs = best_st.get("_pair_means", [])

    _, final_cards_raw = native.decode_share_code_full(cur_code)
    final_cards = [int(c) for c in final_cards_raw]
    # Re-verify strict legality on final output.
    native.encode_share_code_strict(list(characters), final_cards)

    holdout_info: dict[str, Any] | None = None
    eff_ho_seed: int | None = None
    if holdout_games > 0:
        eff_ho_seed = (
            int(holdout_seed) & 0xFFFF_FFFF
            if holdout_seed is not None
            else ((seed + 500_003) & 0xFFFF_FFFF)
        )
        while eff_ho_seed in used_seeds:
            eff_ho_seed = (eff_ho_seed + 1) & 0xFFFF_FFFF
        ho_cand = eval_paired_share_codes(
            net, device, cur_code, opp_toml_path, holdout_games, eff_ho_seed, step_cap=step_cap
        )
        holdout_info = {
            "seed": eff_ho_seed,
            "played": ho_cand["played"],
            "win_rate": ho_cand["win_rate"],
            "paired_score_ci_95": ho_cand["paired_score_ci_95"],
        }
        if reference_code:
            ho_ref = eval_paired_share_codes(
                net, device, reference_code, opp_toml_path, holdout_games, eff_ho_seed, step_cap=step_cap
            )
            diff = paired_diff_stats_pp(ho_ref.get("_pair_means", []), ho_cand.get("_pair_means", []))
            holdout_info["reference_share_code"] = reference_code
            holdout_info["reference_win_rate"] = ho_ref["win_rate"]
            holdout_info["delta_vs_ref_pp"] = diff["delta_pp"]
            holdout_info["paired_diff_vs_ref_ci_95_pp"] = diff["ci_95_pp"]

    matchups: list[dict[str, Any]] = []
    if matchup_games > 0 and reference_code:
        m_seed = eff_ho_seed if eff_ho_seed is not None else seed
        matchups = eval_per_opponent_breakdown(
            net,
            device,
            reference_code,
            cur_code,
            opp_toml_path,
            games_per_opp=matchup_games,
            top_n=matchup_top_n,
            seed=m_seed,
            step_cap=step_cap,
        )

    del cur_pairs
    return {
        "mode": "build",
        "characters": list(characters),
        "num_candidate_cards": len(candidate_pool),
        "num_seeds_evaluated": len(seed_scores),
        "seed_leaderboard": [_strip_private_fields(r) for r in seed_scores[:5]],
        "refine_history": history,
        "built_share_code": cur_code,
        "built_cards": final_cards,
        "built_stats": _strip_private_fields(cur_stats),
        "holdout": holdout_info,
        "matchups": matchups,
        "step_cap": step_cap,
        "search_verified": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _name_of(oid: int, chs_names: dict[int, str]) -> str:
    return chs_names.get(int(oid), f"#{oid}")


def render_chs_dossier(result: dict[str, Any], chs_names: dict[int, str]) -> str:
    """Render a Chinese Markdown deck evaluation dossier for community review."""
    chars = [int(c) for c in result.get("characters", [])]
    trio_str = " / ".join(_name_of(c, chs_names) for c in chars)
    mode = str(result.get("mode", "refine"))
    lines: list[str] = [f"## AI 构筑提案：{trio_str}（`{mode}`）", ""]
    if not result.get("search_verified", False):
        lines.append(
            "> **提示**：当前结果基于 0-sim 策略评估（尚未经过 `SO-ISMCTS` 搜索终审复核），"
            "仅作候选假设供交流与反制检验。"
        )
        lines.append("")

    if mode == "refine":
        verdict = result.get("verdict", "")
        has_holdout = int(result.get("holdout_games", 0)) > 0
        if verdict == "promoted":
            verdict_cn = (
                "通过留出集门控（建议复核）"
                if has_holdout
                else "仅通过粗筛门控（未跑留出集，谨慎采信）"
            )
        else:
            verdict_cn = "未触发替换（原版已接近当前评估上限，请勿强换）"
        lines.append(f"- **结论**：{verdict_cn}")
        lines.append(f"- **原版分享码**：`{result.get('base_share_code', '')}`")
        if result.get("promoted_share_code"):
            lines.append(f"- **提案分享码**：`{result['promoted_share_code']}`")
        b_st = result.get("base_stats", {})
        lines.append(
            f"- **粗筛基准**：{float(b_st.get('win_rate', 0.0)) * 100:.2f}% "
            f"（`n={b_st.get('played', 0)}`，扫描 `{result.get('num_swaps_evaluated', 0)}` 个换牌）"
        )
        lines.append("")
        top = result.get("top_swaps", [])[:5]
        if top:
            lines.append("### Top 候选换牌（中文卡名 + CRN 配对差）")
            lines.append("")
            lines.append("| 改动 | 粗筛 `ΔWR`（95% CI） | 新种子留出 `ΔWR`（95% CI） | 分享码 |")
            lines.append("| --- | --- | --- | --- |")
            for sw in top:
                rm = Counter(int(x) for x in sw.get("remove", []))
                ad = Counter(int(x) for x in sw.get("add", []))
                rm_s = " + ".join(f"{cnt}×{_name_of(cid, chs_names)}" for cid, cnt in sorted(rm.items()))
                ad_s = " + ".join(f"{cnt}×{_name_of(cid, chs_names)}" for cid, cnt in sorted(ad.items()))
                s_ci = sw.get("paired_diff_ci_95_pp", [0.0, 0.0])
                s_txt = f"{float(sw.get('delta_pp', 0.0)):+.2f} pp ([{s_ci[0]:+.2f}, {s_ci[1]:+.2f}])"
                if "holdout" in sw:
                    ho = sw["holdout"]
                    h_ci = ho.get("paired_diff_ci_95_pp", [0.0, 0.0])
                    h_txt = f"{float(ho.get('delta_pp', 0.0)):+.2f} pp ([{h_ci[0]:+.2f}, {h_ci[1]:+.2f}])"
                else:
                    h_txt = "未跑"
                lines.append(f"| -{rm_s} → +{ad_s} | {s_txt} | {h_txt} | `{sw.get('share_code', '')}` |")
            lines.append("")
    else:
        lines.append(f"- **从零自组分享码**：`{result.get('built_share_code', '')}`")
        b_st = result.get("built_stats", {})
        lines.append(
            f"- **筛选胜率**：{float(b_st.get('win_rate', 0.0)) * 100:.2f}% "
            f"（`n={b_st.get('played', 0)}`，种子数 `{result.get('num_seeds_evaluated', 0)}`）"
        )
        ho = result.get("holdout")
        if ho:
            ho_txt = f"{float(ho.get('win_rate', 0.0)) * 100:.2f}% (`n={ho.get('played', 0)}`)"
            if "delta_vs_ref_pp" in ho:
                ci = ho.get("paired_diff_vs_ref_ci_95_pp", [0.0, 0.0])
                ho_txt += f" | 相对参考套牌 {float(ho['delta_vs_ref_pp']):+.2f} pp ([{ci[0]:+.2f}, {ci[1]:+.2f}])"
            lines.append(f"- **新种子留出**：{ho_txt}")
        lines.append("")
        cards = [int(c) for c in result.get("built_cards", [])]
        if cards:
            counts = Counter(cards)
            lines.append("### 完整 30 张卡表（严格比赛合规，已过滤不可装备武器）")
            lines.append("")
            for cnt in (2, 1):
                group = sorted(cid for cid, n in counts.items() if n == cnt)
                if group:
                    items = "、".join(f"{cnt}×{_name_of(cid, chs_names)}" for cid in group)
                    lines.append(f"- **{cnt} 张**：{items}")
            lines.append("")

        hist = result.get("refine_history", [])
        if hist:
            lines.append("### 迭代换牌轨迹")
            lines.append("")
            for h in hist:
                if h.get("accepted") is None:
                    lines.append(f"- 第 {h['round']} 轮：测试 `{h['swaps_tested']}` 组换牌，无正向改进，停止。")
                else:
                    rm = Counter(int(x) for x in h.get("remove", []))
                    ad = Counter(int(x) for x in h.get("add", []))
                    rm_s = " + ".join(f"{cnt}×{_name_of(cid, chs_names)}" for cid, cnt in sorted(rm.items()))
                    ad_s = " + ".join(f"{cnt}×{_name_of(cid, chs_names)}" for cid, cnt in sorted(ad.items()))
                    ci = h.get("paired_diff_ci_95_pp", [0.0, 0.0])
                    lines.append(
                        f"- 第 {h['round']} 轮：-{rm_s} → +{ad_s} "
                        f"（`{float(h['delta_pp']):+.2f} pp`, 95% CI `[{ci[0]:+.2f}, {ci[1]:+.2f}]`）"
                    )
            lines.append("")

    matchups = result.get("matchups", [])
    if matchups:
        lines.append("### 分对手胜率变化")
        lines.append("")
        lines.append("| 对手阵容 | 基准胜率 | 候选胜率 | `ΔWR`（95% CI） |")
        lines.append("| --- | --- | --- | --- |")
        for m in matchups:
            opp_chars = m.get("characters", [])
            label = (
                " / ".join(_name_of(c, chs_names) for c in opp_chars)
                if opp_chars
                else str(m.get("name", ""))
            )
            ci = m.get("paired_diff_ci_95_pp", [0.0, 0.0])
            lines.append(
                f"| {label} | {float(m['base_wr']) * 100:.1f}% | {float(m['cand_wr']) * 100:.1f}% | "
                f"{float(m['delta_pp']):+.2f} pp ([{ci[0]:+.2f}, {ci[1]:+.2f}]) |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _resolve_target_code(args: argparse.Namespace) -> str:
    if args.share_code:
        return str(args.share_code).strip()
    if not args.decks:
        raise ValueError("provide either --share-code or --decks (+ --deck-idx)")
    decks = load_decks(Path(args.decks))
    if args.deck_idx < 0 or args.deck_idx >= len(decks):
        raise ValueError(f"--deck-idx {args.deck_idx} out of range [0, {len(decks)})")
    return str(decks[args.deck_idx]["share_code"])


def _resolve_target_chars(args: argparse.Namespace) -> tuple[int, int, int]:
    from retaim_train import _retaim_native as native

    if args.chars:
        parts = [int(x.strip()) for x in args.chars.split(",") if x.strip()]
        if len(parts) != 3:
            raise ValueError(f"--chars requires exactly 3 character IDs, got {parts}")
        return (parts[0], parts[1], parts[2])
    base_code = _resolve_target_code(args)
    chars_raw, _ = native.decode_share_code_full(base_code)
    return (int(chars_raw[0]), int(chars_raw[1]), int(chars_raw[2]))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Tournament-Strict Deck Forge (`refine` & from-scratch `build` modes)"
    )
    ap.add_argument("mode", nargs="?", choices=["refine", "build"], default="refine")
    ap.add_argument("--ckpt", required=True, help="v6/v7/v9 .safetensors checkpoint")
    ap.add_argument("--share-code", default="", help="Target 68-char deck share code")
    ap.add_argument("--chars", default="", help="Comma-separated 3 char official IDs for `build`")
    ap.add_argument("--reference-code", default="", help="Optional reference deck for `build` holdout")
    ap.add_argument("--decks", default="", help="TOML pool to select target deck from")
    ap.add_argument("--deck-idx", type=int, default=0, help="Deck index inside --decks")
    ap.add_argument(
        "--opp-decks",
        default="../decks/live_meta.toml",
        help="Opponent evaluation pool TOML",
    )
    ap.add_argument(
        "--candidate-pools",
        default="../decks/meta.toml,../decks/live_meta.toml",
        help="Comma-separated TOML pools supplying candidate cards (ignored if --all-legal)",
    )
    ap.add_argument("--all-legal", action="store_true", help="Consider all legal action cards")
    ap.add_argument("--include-singletons", action="store_true", help="Also evaluate 1-copy swaps")
    ap.add_argument("--max-swaps", type=int, default=0, help="0 = evaluate all legal swaps")
    ap.add_argument("--num-seeds", type=int, default=16, help="From-scratch seed count (`build`)")
    ap.add_argument("--build-rounds", type=int, default=2, help="Refinement rounds (`build`)")
    ap.add_argument("--max-swaps-per-round", type=int, default=64, help="Swaps/round (`build`)")
    ap.add_argument("--games", type=int, default=512, help="Stage-1 paired CRN games")
    ap.add_argument("--holdout-games", type=int, default=2048, help="Stage-2 fresh-seed CRN games")
    ap.add_argument("--holdout-topk", type=int, default=4, help="Top candidates sent to holdout")
    ap.add_argument("--h2h-games", type=int, default=0, help="Optional direct mirror H2H games")
    ap.add_argument("--matchup-games", type=int, default=0, help="Optional per-opp breakdown games")
    ap.add_argument("--matchup-top-n", type=int, default=8, help="Opponents in matchup table")
    ap.add_argument("--min-delta-pp", type=float, default=3.0, help="Promotion gate (pp)")
    ap.add_argument("--h2h-min-ci-low", type=float, default=0.50, help="Mirror H2H lower CI gate")
    ap.add_argument("--step-cap", type=int, default=1200, help="Max steps per game")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chs-names-json", default="", help="Optional path to CHS/names.json")
    ap.add_argument("--md-out", default="", help="Optional Chinese Markdown dossier output path")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from retaim_train.cuda_arena import load_eval_net

    pool_paths = [Path(p.strip()) for p in args.candidate_pools.split(",") if p.strip()]
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    net, arch = load_eval_net(Path(args.ckpt), device)

    if args.mode == "build":
        chars = _resolve_target_chars(args)
        cand_pool = build_candidate_cards(chars, candidate_pools=pool_paths, all_legal=args.all_legal)
        card_weights = build_card_weights(cand_pool, pool_paths)
        print(
            f"[DeckForge:build] Loaded {args.ckpt} (arch={arch}) on {device} "
            f"| chars={chars} candidates={len(cand_pool)}"
        )
        res = build_deck(
            net,
            device,
            chars,
            Path(args.opp_decks),
            cand_pool,
            card_weights,
            num_seeds=args.num_seeds,
            games=args.games,
            build_rounds=args.build_rounds,
            max_swaps_per_round=args.max_swaps_per_round,
            holdout_games=args.holdout_games,
            reference_code=args.reference_code.strip(),
            matchup_games=args.matchup_games,
            matchup_top_n=args.matchup_top_n,
            seed=args.seed,
            step_cap=args.step_cap,
        )
    else:
        base_code = _resolve_target_code(args)
        from retaim_train import _retaim_native as native

        chars_raw, _ = native.decode_share_code_full(base_code)
        chars = (int(chars_raw[0]), int(chars_raw[1]), int(chars_raw[2]))
        cand_pool = build_candidate_cards(chars, candidate_pools=pool_paths, all_legal=args.all_legal)
        print(
            f"[DeckForge:refine] Loaded {args.ckpt} (arch={arch}) on {device} "
            f"| candidates={len(cand_pool)}"
        )
        max_swaps = args.max_swaps if args.max_swaps > 0 else None
        res = refine_deck(
            net,
            device,
            base_code,
            Path(args.opp_decks),
            cand_pool,
            games=args.games,
            holdout_games=args.holdout_games,
            holdout_topk=args.holdout_topk,
            h2h_games=args.h2h_games,
            matchup_games=args.matchup_games,
            matchup_top_n=args.matchup_top_n,
            seed=args.seed,
            step_cap=args.step_cap,
            include_singletons=args.include_singletons,
            max_swaps=max_swaps,
            top_k=args.top_k,
            min_delta_pp=args.min_delta_pp,
            h2h_min_ci_low=args.h2h_min_ci_low,
        )

    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt, encoding="utf-8")
    if args.md_out:
        chs_path = Path(args.chs_names_json) if args.chs_names_json else DEFAULT_CHS_NAMES_JSON
        chs_names = load_chs_names(chs_path)
        md = render_chs_dossier(res, chs_names)
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(md, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
