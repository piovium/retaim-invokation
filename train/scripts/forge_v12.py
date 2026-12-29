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
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from retaim_train import _retaim_native as native

if __package__:
    from .deck_forge import generate_from_scratch_seeds, load_chs_names, load_decks
    from .forge_ultimate import (
        _canon_trio,
        _strict_filter_decks,
        _write_decks_toml,
        build_weighted_opp_gauntlet,
        crossover_same_trio,
    )
    from .forge_v9 import (
        BlindDeckEvaluator,
        compute_drop_weights,
        compute_forge_fitness,
        compute_sqre_fitness,
        mutate_package_strict,
    )
else:
    from deck_forge import generate_from_scratch_seeds, load_chs_names, load_decks
    from forge_ultimate import (
        _canon_trio,
        _strict_filter_decks,
        _write_decks_toml,
        build_weighted_opp_gauntlet,
        crossover_same_trio,
    )
    from forge_v9 import (
        BlindDeckEvaluator,
        compute_drop_weights,
        compute_forge_fitness,
        compute_sqre_fitness,
        mutate_package_strict,
    )

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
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
    seed_trios: Sequence[tuple[int, int, int]] = (),
    num_seeds: int = 48,
    seed: int = 20261229,
) -> list[dict[str, Any]]:
    """Build Gen-0 seeds over the FULL 149-char / 493-card open pool + explicit `--seed-trios`."""
    rng = random.Random(seed)
    playable_chars, _ = build_open_char_pool()
    sources: list[dict[str, Any]] = []
    for p in (live_meta_path, meta_path):
        if p.is_file():
            sources.extend(_strict_filter_decks(load_decks(p)))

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

    # 2. Diverse distinct-trio human baselines (~50% of remaining budget).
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

    # 3. Open-pool novel trios sampled uniformly across ALL playable characters (zero top_36 lock).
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


def render_forge_v12_dossier(report: dict[str, Any], chs_names: dict[int, str]) -> str:
    """Render a compact Markdown dossier summarizing a `Forge v12` MAP-Elites archive."""
    lines = [
        "# Forge v12 Open-Pool MAP-Elites Dossier",
        "",
        f"- Playable chars: `{report.get('open_char_count', 0)}`",
        f"- Cluster cap: `{report.get('cluster_cap', 0)}`",
        f"- Seed trios: `{', '.join(report.get('seed_trios', []))}`",
        f"- Archive cells kept: `{len(report.get('archive', []))}`",
        "",
        "| # | Trio | Speed | Origin | Share Code |",
        "| --- | --- | --- | --- | --- |",
    ]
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
    parser.add_argument("--meta", type=Path, default=REPO_ROOT / "decks/meta.toml")
    parser.add_argument("--live-meta", type=Path, default=REPO_ROOT / "decks/live_meta.toml")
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
        help="Max surviving MAP-Elites cells sharing the same elemental archetype cluster (<=0 disables).",
    )
    parser.add_argument("--num-seeds", type=int, default=48)
    parser.add_argument("--max-opps", type=int, default=32)
    parser.add_argument("--char-swap-prob", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/forge_v12")
    parser.add_argument("--dry-run", action="store_true", help="Build & write Gen-0 open-pool seeds only.")
    args = parser.parse_args()

    if not args.dry_run:
        raise SystemExit(
            "forge_v12.py currently runs in --dry-run / library mode only until the "
            "Wave 3 eval runner is wired; refusing to write stub placeholder scores as real eval output."
        )

    playable_chars, char_elements = build_open_char_pool()
    seed_trios = parse_seed_trios(args.seed_trios)
    seeds = build_v12_seed_population(
        args.meta,
        args.live_meta,
        seed_trios=seed_trios,
        num_seeds=args.num_seeds,
        seed=args.seed,
    )
    opps, _opp_weights = build_weighted_opp_gauntlet(
        args.meta,
        args.live_meta,
        max_opps=args.max_opps,
    )
    # Apply initial MAP-Elites placeholder view when dry-running.
    stub_records = [
        {**d, "stage1": {"fitness": 0.5, "mean_round": 4.5}} for d in seeds
    ]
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
        "dry_run": bool(args.dry_run),
        "archive": archive,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_decks_toml(args.out_dir / "seeds_v12.toml", seeds, header="# Forge v12 open-pool Gen-0 seeds")
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    chs_names = load_chs_names()
    (args.out_dir / "dossier.md").write_text(
        render_forge_v12_dossier(report, chs_names), encoding="utf-8"
    )
    print(
        f"Forge v12 prepared {len(seeds)} seeds ({len(archive)} after cluster_cap={args.cluster_cap}) "
        f"across {len(playable_chars)} playable chars -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
