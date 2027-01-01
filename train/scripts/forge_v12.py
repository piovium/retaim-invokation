# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""`Forge v12` open-pool MAP-Elites deck evolution engine.

Key upgrades over `forge_v9.py` / `forge_ultimate.py` (reusing their helpers without modifying them):
- Open pool across ALL playable characters (`native.playable_char_catalog()`) and ALL
  `DECK_LEGAL` action cards (`native.legal_cards_for_team(chars, True)`) — no `top_36` lock.
- `MAP-Elites` archive keyed by **exact `trio`** + `speed_bin` (`fast <4R`, `mid 4-5R`, `slow >5R`)
  with a configurable per-archetype-cluster cap (`--cluster-cap 4`) so distinct 3-char shells
  never collapse under a single dominant elemental shell.
- Explicit `--seed-trios` injection (default includes `#13` seed `1214-1612-1614`).
- `mutate_char_swap_strict`: 1-character swap (`c_i -> c'_i`, uniform or element-preserving),
  dropping newly illegal talent/resonance/weapon cards and repairing to 30 tournament-strict
  cards via `native.singleton_card_ids()` + `native.encode_share_code_strict(...)`.
- `validate_draw_delta_spearman`: `$0` offline Spearman `ρ >= 0.50` validator comparing
  card-present vs card-absent expected value deltas against CRN ground truth (never in RL loop).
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
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from retaim_train import _retaim_native as native

if __package__:
    from .deck_forge import (
        eval_paired_share_codes,
        generate_from_scratch_seeds,
        generate_swap_candidates,
        load_chs_names,
        load_decks,
    )
    from .forge_ultimate import (
        _canon_trio,
        _stratify_decks_by_element_weight,
        _strict_filter_decks,
        _write_decks_toml,
        build_weighted_opp_gauntlet,
        crossover_same_trio,
        run_stage1b_and_ablation,
        run_stage2a_scout_pilot,
        run_stage2b_deep_gauntlet,
    )
    from .forge_v9 import (
        BlindDeckEvaluator,
        compute_drop_weights,
        compute_forge_fitness,
        compute_sqre_fitness,
        mutate_package_strict,
        run_crn_successive_halving,
    )
else:
    from deck_forge import (
        eval_paired_share_codes,
        generate_from_scratch_seeds,
        generate_swap_candidates,
        load_chs_names,
        load_decks,
    )
    from forge_ultimate import (
        _canon_trio,
        _stratify_decks_by_element_weight,
        _strict_filter_decks,
        _write_decks_toml,
        build_weighted_opp_gauntlet,
        crossover_same_trio,
        run_stage1b_and_ablation,
        run_stage2a_scout_pilot,
        run_stage2b_deep_gauntlet,
    )
    from forge_v9 import (
        BlindDeckEvaluator,
        compute_drop_weights,
        compute_forge_fitness,
        compute_sqre_fitness,
        mutate_package_strict,
        run_crn_successive_halving,
    )

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN_DIR = REPO_ROOT / "train"
DEFAULT_SEED_TRIOS: tuple[str, ...] = ("1214-1612-1614",)

__all__ = [
    "DEFAULT_SEED_TRIOS",
    "BlindDeckEvaluator",
    "build_open_char_pool",
    "build_v12_seed_population",
    "compute_draw_delta_scores",
    "compute_drop_weights",
    "compute_forge_fitness",
    "compute_sqre_fitness",
    "crossover_same_trio",
    "mutate_char_swap_strict",
    "mutate_package_strict",
    "parse_seed_trios",
    "render_forge_v12_dossier",
    "run_stage1a_v12",
    "select_map_elites_archive",
    "trio_archetype_cluster",
    "validate_draw_delta_spearman",
]


def build_open_char_pool() -> tuple[list[int], dict[int, int]]:
    """Return `(all_playable_char_ids, char_id_to_element_u8)` with zero `top_36` truncation."""
    catalog = native.playable_char_catalog()
    char_ids = sorted(int(row[0]) for row in catalog)
    char_elements = {int(row[0]): int(row[1]) for row in catalog}
    return char_ids, char_elements


def parse_seed_trios(raw: str | Sequence[str] | None) -> list[tuple[int, int, int]]:
    """Parse comma-separated `c0-c1-c2` trio specs into canonical sorted 3-tuples."""
    if raw is None:
        return []
    tokens: list[str] = []
    if isinstance(raw, str):
        tokens.extend(part.strip() for part in raw.split(",") if part.strip())
    else:
        for item in raw:
            tokens.extend(part.strip() for part in str(item).split(",") if part.strip())

    out: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for tok in tokens:
        sep = "-" if "-" in tok else (":" if ":" in tok else "/")
        parts = [p.strip() for p in tok.split(sep) if p.strip()]
        if len(parts) != 3:
            raise ValueError(f"seed trio must have 3 char IDs (got {tok!r})")
        trio = _canon_trio([int(p) for p in parts])
        if len(set(trio)) != 3:
            raise ValueError(f"seed trio must have 3 distinct char IDs (got {tok!r})")
        if trio not in seen:
            seen.add(trio)
            out.append(trio)
    return out


def trio_archetype_cluster(
    trio: tuple[int, int, int],
    char_elements: dict[int, int] | None = None,
) -> tuple[int, int, int]:
    """Coarse elemental archetype cluster key `(sorted element IDs)` for diversity capping."""
    elems: list[int] = []
    for cid in trio:
        if char_elements is not None and int(cid) in char_elements:
            elems.append(int(char_elements[int(cid)]))
        else:
            # Official GI-TCG char IDs encode element in the hundreds digit (`11xx..17xx`).
            elems.append((int(cid) // 100) % 10)
    elems.sort()
    return (elems[0], elems[1], elems[2])


def select_map_elites_archive(
    records: list[dict[str, Any]],
    *,
    score_key: str = "stage1",
    max_per_cell: int = 1,
    cluster_cap: int = 4,
    char_elements: dict[int, int] | None = None,
    cluster_fn: Callable[[tuple[int, int, int]], Any] | None = None,
) -> list[dict[str, Any]]:
    """Select a `MAP-Elites` archive keyed by `(exact_trio, speed_bin)` with cluster cap.

    - Preserves exact 3-character shells (`exact_trio` is never collapsed into an element cluster).
    - Keeps up to `max_per_cell` champions per `(exact_trio, speed_bin)` cell.
    - When `cluster_cap > 0`, limits how many distinct `exact_trio`s share the same archetype
      cluster (so one trio spanning `fast`/`mid`/`slow` consumes only 1 slot of its cluster quota).
    """
    cells: dict[tuple[tuple[int, int, int], str], list[dict[str, Any]]] = {}
    for rec in records:
        st = rec.get(score_key) or {}
        mr = float(st.get("mean_round", 4.0))
        speed_bin = "fast" if mr < 4.0 else ("mid" if mr <= 5.0 else "slow")
        trio = _canon_trio(rec["chars"])
        cell_key = (trio, speed_bin)
        cells.setdefault(cell_key, []).append(rec)

    cell_champions: list[dict[str, Any]] = []
    for bucket in cells.values():
        bucket.sort(
            key=lambda r: float((r.get(score_key) or {}).get("fitness", 0.0)),
            reverse=True,
        )
        cell_champions.extend(bucket[: max(1, max_per_cell)])

    cell_champions.sort(
        key=lambda r: float((r.get(score_key) or {}).get("fitness", 0.0)),
        reverse=True,
    )

    if cluster_cap <= 0:
        return cell_champions

    kept: list[dict[str, Any]] = []
    cluster_trios: dict[Any, set[tuple[int, int, int]]] = {}
    for rec in cell_champions:
        trio = _canon_trio(rec["chars"])
        ckey = (
            cluster_fn(trio)
            if cluster_fn is not None
            else trio_archetype_cluster(trio, char_elements=char_elements)
        )
        seen_trios = cluster_trios.setdefault(ckey, set())
        if trio not in seen_trios and len(seen_trios) >= cluster_cap:
            continue
        seen_trios.add(trio)
        kept.append(rec)
    return kept


def mutate_char_swap_strict(
    chars: Sequence[int],
    cards: Sequence[int],
    playable_chars: Sequence[int],
    rng: random.Random,
    *,
    char_elements: dict[int, int] | None = None,
    preserve_element: bool = False,
    max_attempts: int = 32,
) -> tuple[list[int], list[int], str] | None:
    """Swap 1 character `c_i -> c'_i`, drop newly illegal cards, and repair to 30 strict cards."""
    if len(chars) != 3 or len(playable_chars) < 4:
        return None
    base_chars = [int(c) for c in chars]
    base_set = set(base_chars)
    legend_raw, blessing_raw = native.singleton_card_ids()
    legend_set = set(legend_raw)
    blessing_set = set(blessing_raw)

    if char_elements is None and preserve_element:
        _, char_elements = build_open_char_pool()

    for _ in range(max_attempts):
        slot = rng.randrange(3)
        old_c = base_chars[slot]
        if preserve_element and char_elements is not None and old_c in char_elements:
            old_el = char_elements[old_c]
            candidates = [
                int(c)
                for c in playable_chars
                if int(c) not in base_set and char_elements.get(int(c)) == old_el
            ]
            if not candidates:
                candidates = [int(c) for c in playable_chars if int(c) not in base_set]
        else:
            candidates = [int(c) for c in playable_chars if int(c) not in base_set]
        if not candidates:
            return None

        new_c = candidates[rng.randrange(len(candidates))]
        new_chars = list(base_chars)
        new_chars[slot] = new_c
        new_chars.sort()

        try:
            legal_pool = [int(c) for c in native.legal_cards_for_team(new_chars, True)]
        except (ValueError, OverflowError):
            continue
        if len(legal_pool) < 15:
            continue
        legal_set = set(legal_pool)

        # Keep legal cards (dropping replaced char's talents, broken resonances, invalid weapons).
        repaired: list[int] = []
        counts: Counter[int] = Counter()
        has_legend = False
        has_blessing = False
        for raw_cid in cards:
            cid = int(raw_cid)
            if cid not in legal_set or len(repaired) >= 30:
                continue
            if cid in legend_set:
                if has_legend:
                    continue
                has_legend = True
                repaired.append(cid)
                counts[cid] += 1
            elif cid in blessing_set:
                if has_blessing:
                    continue
                has_blessing = True
                repaired.append(cid)
                counts[cid] += 1
            elif counts[cid] < 2:
                repaired.append(cid)
                counts[cid] += 1

        # Repair to exactly 30 cards from the new trio's full legal pool.
        if len(repaired) < 30:
            fill_pool = list(legal_pool)
            rng.shuffle(fill_pool)
            idx = 0
            guard = 0
            while len(repaired) < 30 and guard < 4096:
                guard += 1
                cand = fill_pool[idx % len(fill_pool)]
                idx += 1
                if idx % len(fill_pool) == 0:
                    rng.shuffle(fill_pool)
                if cand in legend_set and has_legend:
                    continue
                if cand in blessing_set and has_blessing:
                    continue
                max_c = 1 if (cand in legend_set or cand in blessing_set) else 2
                if counts[cand] >= max_c:
                    continue
                repaired.append(cand)
                counts[cand] += 1
                if cand in legend_set:
                    has_legend = True
                if cand in blessing_set:
                    has_blessing = True

        if len(repaired) != 30:
            continue
        repaired.sort()
        try:
            share_code = native.encode_share_code_strict(new_chars, repaired)
        except (ValueError, OverflowError):
            continue
        return new_chars, repaired, share_code
    return None


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Compute 1-based average ranks with exact tie handling (zero external dependencies)."""
    n = len(values)
    indexed = sorted((float(v), i) for i, v in enumerate(values))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][0] == indexed[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][1]] = avg_rank
        i = j
    return ranks


def compute_draw_delta_scores(
    present_values: dict[int, Sequence[float]],
    absent_values: dict[int, Sequence[float]],
) -> dict[int, float]:
    """Compute offline `E[v | card present] - E[v | card absent]` per card ID."""
    deltas: dict[int, float] = {}
    for cid in sorted(set(present_values.keys()) & set(absent_values.keys())):
        pv = [float(x) for x in present_values[cid]]
        av = [float(x) for x in absent_values[cid]]
        if not pv or not av:
            continue
        deltas[int(cid)] = (sum(pv) / len(pv)) - (sum(av) / len(av))
    return deltas


def validate_draw_delta_spearman(
    predicted_deltas: Sequence[float],
    crn_ground_truth_deltas: Sequence[float],
    *,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """`$0` offline Spearman `ρ` validator for Draw-Delta vs CRN ground truth.

    Strictly an offline heuristic/diagnostic gate — never used inside the RL training loop.
    Accepts iff `spearman_rho >= threshold` (default `0.50`).
    """
    if len(predicted_deltas) != len(crn_ground_truth_deltas):
        raise ValueError(
            f"length mismatch: predicted={len(predicted_deltas)} vs gt={len(crn_ground_truth_deltas)}"
        )
    n = len(predicted_deltas)
    if n < 2:
        return {
            "spearman_rho": 0.0,
            "threshold": float(threshold),
            "n": n,
            "accepted": False,
        }

    rx = _average_ranks(predicted_deltas)
    ry = _average_ranks(crn_ground_truth_deltas)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx)
    dy = sum((b - my) ** 2 for b in ry)
    if dx <= 0.0 or dy <= 0.0:
        rho = 0.0
    else:
        rho = max(-1.0, min(1.0, num / math.sqrt(dx * dy)))
    return {
        "spearman_rho": round(rho, 6),
        "threshold": float(threshold),
        "n": n,
        "accepted": bool(rho >= threshold),
    }


def build_v12_seed_population(
    meta_path: Path,
    live_meta_path: Path,
    *,
    overlay_path: Path | None = None,
    seed_trios: Sequence[tuple[int, int, int]] = (),
    mps_prior_path: Path | None = None,
    num_seeds: int = 48,
    seed: int = 20261229,
) -> list[dict[str, Any]]:
    """Build Gen-0 seeds over the FULL 149-char / 493-card open pool + explicit `--seed-trios`."""
    rng = random.Random(seed)
    playable_chars, _ = build_open_char_pool()
    meta_sources = _stratify_decks_by_element_weight(
        _strict_filter_decks(load_decks(meta_path)) if meta_path.is_file() else [],
        seed=(seed + 101) & 0xFFFF_FFFF,
    )
    extra_by_code: dict[str, dict[str, Any]] = {}
    for p in (overlay_path, live_meta_path):
        if p is None or not p.is_file():
            continue
        for d in _strict_filter_decks(load_decks(p)):
            sc = d["share_code"]
            prev = extra_by_code.get(sc)
            if prev is None or float(d.get("weight", 1.0)) > float(prev.get("weight", 1.0)):
                extra_by_code[sc] = d
    extra_sources = _stratify_decks_by_element_weight(
        list(extra_by_code.values()),
        seed=(seed + 211) & 0xFFFF_FFFF,
    )
    # Put curated `meta.toml` first (spanning all elements), followed by element-stratified,
    # weight-sorted `overlay` + `live_meta` so human seeds never collapse onto 11xx Cryo prefix.
    sources = meta_sources + extra_sources

    by_trio: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for d in sources:
        by_trio.setdefault(_canon_trio(d["chars"]), []).append(d)

    seeds: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    seen_trios: set[tuple[int, int, int]] = set()

    # 1. Explicit `--seed-trios` injected first (never dropped by quotas or caps).
    for idx, trio in enumerate(seed_trios):
        matched = by_trio.get(trio)
        if matched:
            d = matched[0]
            sc = d["share_code"]
            if sc not in seen_codes:
                seen_codes.add(sc)
                seen_trios.add(trio)
                seeds.append({**d, "origin": "explicit_seed_trio", "swap_k": 0})
                continue
        chars = list(trio)
        legal = [int(c) for c in native.legal_cards_for_team(chars, True)]
        if len(legal) < 15:
            continue
        gen_codes = generate_from_scratch_seeds(
            trio,
            legal,
            None,
            num_seeds=1,
            seed=(seed + 31_000 + idx) & 0xFFFF_FFFF,
        )
        if not gen_codes:
            continue
        sc = gen_codes[0]
        if sc in seen_codes:
            continue
        _, cards = native.decode_share_code_full(sc)
        seen_codes.add(sc)
        seen_trios.add(trio)
        seeds.append(
            {
                "name": f"Seed-{trio[0]}-{trio[1]}-{trio[2]}",
                "chars": chars,
                "cards": sorted(int(c) for c in cards),
                "share_code": sc,
                "origin": "explicit_seed_trio",
                "swap_k": 30,
            }
        )

    # 2. Diverse distinct-trio human baselines (~55% of total budget).
    human_cap = max(len(seeds), int(num_seeds * 0.55))
    for d in sources:
        if len(seeds) >= human_cap:
            break
        t = _canon_trio(d["chars"])
        if d["share_code"] in seen_codes or t in seen_trios:
            continue
        seen_codes.add(d["share_code"])
        seen_trios.add(t)
        seeds.append({**d, "origin": "base_meta", "swap_k": 0})

    # 3. Optional RMPS warm-start seeds (strictly <= 25% of Gen 0 to avoid human monoculture).
    mps_quota = min(max(0, num_seeds - len(seeds)), int(num_seeds * 0.25))
    if mps_prior_path is not None and mps_prior_path.is_file() and mps_quota > 0 and hasattr(native, "PyMpsPrior"):
        mps_hdr_bytes = mps_prior_path.read_bytes()[:8]
        mps_ver = int.from_bytes(mps_hdr_bytes[4:8], "little") if len(mps_hdr_bytes) == 8 else 1
        mps_origin = "rmps_v3" if mps_ver >= 2 else "rmps_v1"
        mps = native.PyMpsPrior.load(str(mps_prior_path))
        diversified_trios = _stratify_decks_by_element_weight(
            list(seeds), seed=(seed + 307) & 0xFFFF_FFFF
        )
        trio_pool = [list(d["chars"]) for d in diversified_trios]
        for mi in range(mps_quota):
            if not trio_pool:
                break
            chars = trio_pool[mi % len(trio_pool)]
            sampled = mps.sample_decks(chars, 1, (seed + 9_001 + mi) & 0xFFFF_FFFF)
            if not sampled:
                continue
            sc = sampled[0]
            if sc in seen_codes:
                continue
            _, cards = native.decode_share_code_full(sc)
            seen_codes.add(sc)
            seen_trios.add(_canon_trio(chars))
            seeds.append(
                {
                    "name": f"RMPS-seed-{mi:02d}",
                    "chars": list(chars),
                    "cards": sorted(int(c) for c in cards),
                    "share_code": sc,
                    "origin": mps_origin,
                    "swap_k": 30,
                }
            )

    # 4. Open-pool novel trios sampled uniformly across ALL playable characters (zero top_36 lock).
    attempts = 0
    while len(seeds) < num_seeds and attempts < num_seeds * 16:
        attempts += 1
        chars = sorted(rng.sample(playable_chars, 3))
        trio = (chars[0], chars[1], chars[2])
        if trio in seen_trios:
            continue
        legal = [int(c) for c in native.legal_cards_for_team(chars, True)]
        if len(legal) < 15:
            continue
        gen_codes = generate_from_scratch_seeds(
            trio,
            legal,
            None,
            num_seeds=1,
            seed=(seed + 47_000 + attempts) & 0xFFFF_FFFF,
        )
        if not gen_codes:
            continue
        sc = gen_codes[0]
        if sc in seen_codes:
            continue
        _, cards = native.decode_share_code_full(sc)
        seen_codes.add(sc)
        seen_trios.add(trio)
        seeds.append(
            {
                "name": f"OpenPool-{len(seeds):02d}",
                "chars": chars,
                "cards": sorted(int(c) for c in cards),
                "share_code": sc,
                "origin": "open_pool_scratch",
                "swap_k": 30,
            }
        )
    return seeds


def run_stage1a_v12(
    net: Any,
    ac_net: Any | None,
    device: Any,
    seeds: list[dict[str, Any]],
    opp_toml: Path,
    *,
    playable_chars: Sequence[int] | None = None,
    char_elements: dict[int, int] | None = None,
    generations: int = 4,
    children_per_gen: int = 72,
    rungs: tuple[int, ...] = (64, 128, 256, 512),
    holdout_games: int = 512,
    ac_games: int = 256,
    top_k_out: int = 24,
    cluster_cap: int = 4,
    char_swap_prob: float = 0.25,
    seed: int = 20261229,
    eval_fn: Callable[[str, int, int], dict[str, Any]] | None = None,
    ac_eval_fn: Callable[[str, int, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Stage 1A (v12): Open-pool MAP-Elites evolution with 1-char swaps and cluster cap."""
    if not seeds:
        raise ValueError("run_stage1a_v12 requires at least one seed deck")
    t0 = time.perf_counter()
    rng = random.Random(seed)
    if playable_chars is None or char_elements is None:
        pool_chars, pool_elems = build_open_char_pool()
        if playable_chars is None:
            playable_chars = pool_chars
        if char_elements is None:
            char_elements = pool_elems

    legal_cache: dict[tuple[int, int, int], list[int]] = {}

    def _legal(chars: Sequence[int]) -> list[int]:
        key = _canon_trio(chars)
        if key not in legal_cache:
            legal_cache[key] = [int(c) for c in native.legal_cards_for_team(list(key), True)]
        return legal_cache[key]

    by_code: dict[str, dict[str, Any]] = {d["share_code"]: dict(d) for d in seeds}

    def _eval0(code: str, games: int, rseed: int) -> dict[str, Any]:
        if eval_fn is not None:
            return eval_fn(code, games, rseed)
        return eval_paired_share_codes(net, device, code, opp_toml, games, rseed, step_cap=1200)

    def _eval_ac(code: str, games: int, rseed: int) -> dict[str, Any] | None:
        if games < 2:
            return None
        if ac_eval_fn is not None:
            return ac_eval_fn(code, games, rseed)
        if ac_net is not None:
            return eval_paired_share_codes(ac_net, device, code, opp_toml, games, rseed, step_cap=1200)
        return None

    # Gen 0 screen (keep all survivors on final rung so MAP-Elites diversity sees full pool)
    print(f"[Stage 1A v12] Gen 0: screening {len(seeds)} seeds via CRN rungs={rungs}...", flush=True)
    g0_ranked = run_crn_successive_halving(
        [d["share_code"] for d in seeds],
        _eval0,
        rungs=rungs[:3] if len(rungs) >= 3 else rungs,
        seed=seed,
        top_k=len(seeds),
    )
    archive_recs: list[dict[str, Any]] = []
    for row in g0_ranked:
        d = dict(by_code[row["share_code"]])
        st = row["stats"]
        d["stage1"] = compute_forge_fitness(
            float(st["win_rate"]),
            float(st.get("seat_0_wr", st["win_rate"])),
            float(st.get("seat_1_wr", st["win_rate"])),
            float(st.get("mean_round", 4.5)),
        )
        archive_recs.append(d)
    archive = select_map_elites_archive(
        archive_recs,
        score_key="stage1",
        max_per_cell=1,
        cluster_cap=cluster_cap,
        char_elements=char_elements,
    )
    elites = archive[:24] if len(archive) >= 8 else archive_recs[:24]

    gen_summary: list[dict[str, Any]] = [
        {
            "gen": 0,
            "n_eval": len(seeds),
            "n_archive": len(archive),
            "distinct_trios": len({_canon_trio(e["chars"]) for e in elites}),
            "best_wr": round(elites[0]["stage1"]["main_wr"], 4) if elites else 0.0,
            "best_name": elites[0]["name"] if elites else "",
        }
    ]
    print(
        f"[Stage 1A v12] Gen 0 done ({time.perf_counter() - t0:.1f}s) | "
        f"elites={len(elites)} trios={gen_summary[-1]['distinct_trios']} | "
        f"best={gen_summary[-1]['best_name']} ({gen_summary[-1]['best_wr']*100:.1f}%)",
        flush=True,
    )

    clamped_swap_prob = max(0.0, min(1.0, float(char_swap_prob)))

    for gen in range(1, generations + 1):
        g_seed = (seed + 50_000 * gen) & 0xFFFF_FFFF
        children: list[dict[str, Any]] = []
        local_seen: set[str] = {e["share_code"] for e in elites}
        by_trio: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
        for e in elites:
            by_trio.setdefault(_canon_trio(e["chars"]), []).append(e)

        attempts = 0
        while elites and len(children) < children_per_gen and attempts < max(16, children_per_gen * 12):
            parent = elites[attempts % len(elites)]
            attempts += 1
            chars = list(parent["chars"])
            cards = list(parent["cards"])
            new_chars = chars
            mut_res: tuple[list[int], str] | None = None
            swap_k = 2
            tag = "m2"
            origin = parent.get("origin", "evolved")

            if rng.random() < clamped_swap_prob:
                preserve_el = rng.random() < 0.5
                cs_res = mutate_char_swap_strict(
                    chars,
                    cards,
                    playable_chars,
                    rng,
                    char_elements=char_elements,
                    preserve_element=preserve_el,
                )
                if cs_res is not None:
                    new_chars, new_cards, new_sc = cs_res
                    mut_res = (new_cards, new_sc)
                    swap_k = 1
                    tag = "cs_el" if preserve_el else "cs_u"
                    origin = "char_swap"
            else:
                legal = _legal(chars)
                rem_r = rng.random()
                if rem_r < 0.40:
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
                elif rem_r < 0.85:
                    swap_k = rng.choice([1, 2, 4, 6])
                    mut_res = mutate_package_strict(chars, cards, legal, rng, k_slots=swap_k)
                    tag = f"p{swap_k}"
                else:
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
                "chars": new_chars,
                "cards": new_cards,
                "share_code": new_sc,
                "origin": origin,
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
            top_k=max(28, len(pool_codes) // 2),
        )
        all_recs: list[dict[str, Any]] = []
        for row in ranked:
            d = dict(by_code[row["share_code"]])
            st = row["stats"]
            d["stage1"] = compute_forge_fitness(
                float(st["win_rate"]),
                float(st.get("seat_0_wr", st["win_rate"])),
                float(st.get("seat_1_wr", st["win_rate"])),
                float(st.get("mean_round", 4.5)),
            )
            all_recs.append(d)
        archive = select_map_elites_archive(
            all_recs,
            score_key="stage1",
            max_per_cell=2,
            cluster_cap=cluster_cap,
            char_elements=char_elements,
        )
        elites = archive[:28] if archive else all_recs[:28]

        gen_summary.append(
            {
                "gen": gen,
                "n_eval": len(pool_codes),
                "n_children": len(children),
                "n_archive": len(archive),
                "distinct_trios": len({_canon_trio(e["chars"]) for e in elites}),
                "best_wr": round(elites[0]["stage1"]["main_wr"], 4) if elites else 0.0,
                "best_name": elites[0]["name"] if elites else "",
            }
        )
        print(
            f"[Stage 1A v12] Gen {gen}/{generations} done ({time.perf_counter() - t0:.1f}s) | "
            f"pool={len(pool_codes)} -> archive={len(archive)} trios={gen_summary[-1]['distinct_trios']} | "
            f"best={gen_summary[-1]['best_name']} ({gen_summary[-1]['best_wr']*100:.1f}%)",
            flush=True,
        )

    # Fresh-seed holdout + anti-cheese verification on top candidates.
    cand_pool = elites[: min(36, len(elites))]
    ho_seed = (seed + 900_001) & 0xFFFF_FFFF
    ac_seed = (seed + 950_001) & 0xFFFF_FFFF
    verified: list[dict[str, Any]] = []
    for rec in cand_pool:
        st_ho = _eval0(rec["share_code"], holdout_games, ho_seed)
        st_ac = _eval_ac(rec["share_code"], ac_games, ac_seed)
        ac_wr = float(st_ac["win_rate"]) if st_ac is not None else None
        fit = compute_forge_fitness(
            float(st_ho["win_rate"]),
            float(st_ho.get("seat_0_wr", st_ho["win_rate"])),
            float(st_ho.get("seat_1_wr", st_ho["win_rate"])),
            float(st_ho.get("mean_round", 4.5)),
            anti_cheese_wr=ac_wr,
        )
        verified.append({**rec, "stage1": fit})

    div_arch = select_map_elites_archive(
        verified,
        score_key="stage1",
        max_per_cell=1,
        cluster_cap=cluster_cap,
        char_elements=char_elements,
    )
    selected = div_arch[:top_k_out]
    return {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "cluster_cap": cluster_cap,
        "char_swap_prob": clamped_swap_prob,
        "gen_summary": gen_summary,
        "selected": selected,
    }


def render_forge_v12_dossier(report: dict[str, Any], chs_names: dict[int, str]) -> str:
    """Render a compact Markdown dossier summarizing a `Forge v12` dry-run or full archive."""
    lines = [
        "# Forge v12 Open-Pool MAP-Elites Dossier",
        "",
        f"- Playable chars: `{report.get('open_char_count', 0)}`",
        f"- Cluster cap: `{report.get('cluster_cap', 0)}`",
        f"- Seed trios: `{', '.join(report.get('seed_trios', []))}`",
    ]
    if "stage2b" in report:
        s2b = report["stage2b"]
        lines.extend(
            [
                f"- Deep eval: `{s2b.get('deep_games_per_finalist', 0)}` games/deck | SQRE β=`{report.get('sqre_beta', 2.0)}`",
                (
                    f"- Elapsed: `{report.get('total_elapsed_s', 0.0):.1f}s` "
                    f"(S1A=`{report.get('stage1a_s', 0.0):.0f}s`, S1B=`{report.get('stage1b_s', 0.0):.0f}s`, "
                    f"S2B=`{s2b.get('elapsed_s', 0.0):.0f}s`)"
                ),
                "",
                "| # | Name | Trio | SQRE Fit | Deep WR | S0/S1 | AC | Scout 2×2 | Rnd | Origin | Share Code |",
                "| ---: | --- | --- | ---: | ---: | :---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for rank, rec in enumerate(s2b.get("ranked", [])[:32], start=1):
            s2 = rec["stage2b"]
            trio_names = "/".join(chs_names.get(int(c), str(c)) for c in rec["chars"])
            ac = f"{s2['anti_cheese_wr']*100:.1f}%" if s2.get("anti_cheese_wr", -1.0) >= 0 else "-"
            sc = f"{rec['scout_wr']*100:.1f}%" if rec.get("scout_wr") is not None else "-"
            lines.append(
                f"| {rank} | {rec['name']} | {trio_names} | **{s2['fitness']:.4f}** | "
                f"**{s2['main_wr']*100:.1f}%** | {s2['s0_wr']*100:.0f}%/{s2['s1_wr']*100:.0f}% | "
                f"{ac} | {sc} | {s2['mean_round']:.2f} | {rec.get('origin', '')} | `{rec['share_code']}` |"
            )
        if report.get("conquest_bo3"):
            lines.extend(["", f"- Conquest Bo3 Field-Regret: `{report['conquest_bo3']}`"])
    else:
        lines.extend(
            [
                f"- Archive cells kept: `{len(report.get('archive', []))}`",
                "",
                "| # | Trio | Speed | Origin | Share Code |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for idx, rec in enumerate(report.get("archive", [])[:32], start=1):
            trio_names = " / ".join(chs_names.get(int(c), str(c)) for c in rec["chars"])
            mr = float((rec.get("stage1") or {}).get("mean_round", 4.0))
            sp = "fast" if mr < 4.0 else ("mid" if mr <= 5.0 else "slow")
            lines.append(
                f"| {idx} | {trio_names} | {sp} | {rec.get('origin', '')} | `{rec['share_code']}` |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Forge v12 Open-Pool MAP-Elites Deck Builder")
    parser.add_argument("--ckpt", type=str, default="", help="Primary checkpoint (.safetensors) for live arena run.")
    parser.add_argument("--anti-cheese-ckpt", type=str, default="", help="Optional Stage-1 generalist anti-cheese ckpt.")
    parser.add_argument("--meta", type=Path, default=REPO_ROOT / "decks/meta.toml")
    parser.add_argument("--live-meta", type=Path, default=REPO_ROOT / "decks/live_meta.toml")
    parser.add_argument("--overlay", type=Path, default=None, help="Optional live_meta_overlay.toml path.")
    parser.add_argument(
        "--mps-prior",
        type=Path,
        default=None,
        help="Optional RMPS prior binary path (defaults to runs/mps_prior_v3.bin if present).",
    )
    parser.add_argument(
        "--seed-trios",
        type=str,
        default=",".join(DEFAULT_SEED_TRIOS),
        help="Comma-separated exact char trios (e.g. '1214-1612-1614') explicitly injected into Gen 0.",
    )
    parser.add_argument(
        "--cluster-cap",
        type=int,
        default=4,
        help="Max surviving MAP-Elites distinct trios sharing the same elemental archetype cluster (<=0 disables).",
    )
    parser.add_argument("--num-seeds", type=int, default=48)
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
    parser.add_argument("--char-swap-prob", type=float, default=0.25)
    parser.add_argument("--conquest-games-per-pair", type=int, default=0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/forge_v12")
    parser.add_argument("--dry-run", action="store_true", help="Build & write Gen-0 open-pool seeds only.")
    args = parser.parse_args()

    if not args.dry_run and not args.ckpt:
        raise SystemExit(
            "forge_v12.py requires --ckpt <path> for full arena execution "
            "(or pass --dry-run to generate Gen-0 open-pool seeds only)."
        )

    t_all = time.perf_counter()
    playable_chars, char_elements = build_open_char_pool()
    seed_trios = parse_seed_trios(args.seed_trios)
    out_dir = args.out_dir.resolve()
    meta_path = args.meta.resolve()
    live_meta_path = args.live_meta.resolve()
    overlay_path = args.overlay.resolve() if args.overlay is not None and args.overlay.is_file() else None
    if args.mps_prior is not None:
        mps_candidate = args.mps_prior.resolve()
        if not mps_candidate.is_file():
            raise SystemExit(f"Explicit --mps-prior file not found: {mps_candidate}")
        mps_path: Path | None = mps_candidate
    else:
        default_mps = (REPO_ROOT / "runs/mps_prior_v3.bin").resolve()
        mps_path = default_mps if default_mps.is_file() else None
    opps, opp_weights = build_weighted_opp_gauntlet(
        meta_path,
        live_meta_path,
        max_opps=args.max_opps,
        overlay_path=overlay_path,
        seed=args.seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    chs_names = load_chs_names()

    if args.dry_run:
        seeds = build_v12_seed_population(
            meta_path,
            live_meta_path,
            overlay_path=overlay_path,
            seed_trios=seed_trios,
            mps_prior_path=mps_path,
            num_seeds=args.num_seeds,
            seed=args.seed,
        )
        stub_records = [{**d, "stage1": {"fitness": 0.5, "mean_round": 4.5}} for d in seeds]
        archive = select_map_elites_archive(
            stub_records,
            score_key="stage1",
            cluster_cap=args.cluster_cap,
            char_elements=char_elements,
        )
        report = {
            "open_char_count": len(playable_chars),
            "cluster_cap": args.cluster_cap,
            "char_swap_prob": args.char_swap_prob,
            "seed_trios": [f"{t[0]}-{t[1]}-{t[2]}" for t in seed_trios],
            "seed_count": len(seeds),
            "opp_count": len(opps),
            "dry_run": True,
            "archive": archive,
        }
        _write_decks_toml(out_dir / "seeds_v12.toml", seeds, header="# Forge v12 open-pool Gen-0 seeds")
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "dossier.md").write_text(
            render_forge_v12_dossier(report, chs_names), encoding="utf-8"
        )
        print(
            f"Forge v12 prepared {len(seeds)} seeds ({len(archive)} after cluster_cap={args.cluster_cap}) "
            f"across {len(playable_chars)} playable chars -> {out_dir}",
            flush=True,
        )
        return

    import torch

    from retaim_train.cuda_arena import load_eval_net

    ckpt_path = Path(args.ckpt).resolve()
    ac_ckpt_path = Path(args.anti_cheese_ckpt).resolve() if args.anti_cheese_ckpt else None
    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    rungs = tuple(int(x.strip()) for x in args.rungs.split(",") if x.strip())

    opp_codes = [d["share_code"] for d in opps]
    opp_toml = out_dir / "opp_gauntlet.toml"
    _write_decks_toml(opp_toml, opps, header="# Forge v12 weighted competitive opponent gauntlet")

    net, _ = load_eval_net(str(ckpt_path), device)
    ac_net = load_eval_net(str(ac_ckpt_path), device)[0] if ac_ckpt_path is not None else None

    # --- Stage 1A (restart-safe; cluster_cap enforced here) ---
    s1a_path = out_dir / "stage1a.json"
    if s1a_path.is_file():
        print(f"[Resume] Loading Stage 1A from {s1a_path}", flush=True)
        s1a = json.loads(s1a_path.read_text(encoding="utf-8"))
    else:
        seeds = build_v12_seed_population(
            meta_path,
            live_meta_path,
            overlay_path=overlay_path,
            seed_trios=seed_trios,
            mps_prior_path=mps_path,
            num_seeds=args.num_seeds,
            seed=args.seed,
        )
        _write_decks_toml(out_dir / "seeds_v12.toml", seeds, header="# Forge v12 open-pool Gen-0 seeds")
        s1a = run_stage1a_v12(
            net,
            ac_net,
            device,
            seeds,
            opp_toml,
            playable_chars=playable_chars,
            char_elements=char_elements,
            generations=args.generations,
            children_per_gen=args.children_per_gen,
            rungs=rungs,
            holdout_games=args.holdout_games,
            ac_games=args.ac_games,
            top_k_out=args.stage1b_top,
            cluster_cap=args.cluster_cap,
            char_swap_prob=args.char_swap_prob,
            seed=args.seed,
        )
        s1a_path.write_text(json.dumps(s1a, indent=2, ensure_ascii=False), encoding="utf-8")

    # Cross-batched evaluator for Stages 1B & 2B (auto-enables RMPS when available).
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

    # --- Stage 1B (restart-safe; reuses forge_ultimate trio-speed archive) ---
    s1b_path = out_dir / "stage1b.json"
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
    top_toml = out_dir / "top_finalists.toml"
    _write_decks_toml(top_toml, finalists, header="# Forge v12 Stage 1B Top Finalists")

    # --- Stage 2A (shared Scout Pilot, restart-safe inside helper) ---
    scout_eval: BlindDeckEvaluator | None = None
    if args.scout_updates > 0:
        scout_ckpt = run_stage2a_scout_pilot(
            ckpt_path,
            opp_toml,
            top_toml,
            out_dir / "scout_pilot",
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

    # --- Stage 2B (restart-safe deep blind search gauntlet) ---
    s2b_path = out_dir / "stage2b.json"
    if s2b_path.is_file():
        print(f"[Resume] Loading Stage 2B from {s2b_path}", flush=True)
        s2b = json.loads(s2b_path.read_text(encoding="utf-8"))
    else:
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
        s2b_path.write_text(json.dumps(s2b, indent=2, ensure_ascii=False), encoding="utf-8")

    out_decks = []
    for rank, rec in enumerate(s2b["ranked"], start=1):
        s2 = rec["stage2b"]
        trio = "/".join(chs_names.get(int(c), str(c)) for c in rec["chars"])
        out_decks.append(
            {
                "name": f"ForgeV12-{rank:02d}-{trio}",
                "share_code": rec["share_code"],
                "comment": (
                    f"rank={rank} fit={s2['fitness']:.4f} wr={s2['main_wr']*100:.1f}% "
                    f"s0={s2['s0_wr']*100:.0f}% s1={s2['s1_wr']*100:.0f}% "
                    f"ac={s2['anti_cheese_wr']*100:.1f}% scout={rec.get('scout_wr')} "
                    f"r={s2['mean_round']:.2f} origin={rec.get('origin','')}"
                ),
            }
        )
    finalists_toml = out_dir / "forge_v12_finalists.toml"
    _write_decks_toml(
        finalists_toml,
        out_decks,
        header="# Forge v12 Ranked Finalists (pending @gi-tcg/core dual_arena gate)",
    )

    conquest_out: str | None = None
    if args.conquest_games_per_pair > 0:
        cq_path = out_dir / "conquest_bo3.json"
        if cq_path.is_file():
            print(f"[Resume] Using existing Conquest Bo3 output: {cq_path}", flush=True)
            conquest_out = str(cq_path)
        else:
            cmd = [
                sys.executable,
                str(TRAIN_DIR / "scripts" / "conquest.py"),
                "--decks",
                str(finalists_toml),
                "--format",
                "bo3",
                "--no-shared-chars",
                "--field-regret",
                "--ckpt",
                str(ckpt_path),
                "--games-per-pair",
                str(args.conquest_games_per_pair),
                "--seed",
                str(args.seed),
                "--out",
                str(cq_path),
            ]
            print(f"[Conquest Bo3] Running: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=str(TRAIN_DIR), check=True)
            conquest_out = str(cq_path)

    report = {
        "open_char_count": len(playable_chars),
        "cluster_cap": args.cluster_cap,
        "char_swap_prob": args.char_swap_prob,
        "seed_trios": [f"{t[0]}-{t[1]}-{t[2]}" for t in seed_trios],
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
        "sqre_beta": args.sqre_beta,
        "stage1a_s": s1a["elapsed_s"],
        "stage1b_s": s1b["elapsed_s"],
        "n_ablation_upgrades": s1b["n_ablation_upgrades"],
        "opp_count": len(opp_codes),
        "mps_prior": str(mps_path) if mps_path is not None else "",
        "conquest_bo3": conquest_out,
        "dry_run": False,
        "stage2b": s2b,
    }
    (out_dir / "forge_v12_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = render_forge_v12_dossier(report, chs_names)
    (out_dir / "forge_v12_dossier.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
