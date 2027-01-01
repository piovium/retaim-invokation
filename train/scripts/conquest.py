# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase C1: Exact Bo3 (3-deck Ban-1 -> 2v2) & Bo5 (4-deck Ban-1 -> 3v3) Conquest Solver.

Capabilities:
- Arbitrary `(k_a, k_b)` recursive memoized Conquest DP (`k <= 4`) using exact closed-form
  `solve_2x2_zero_sum` for `2x2` subgames and optimistic Hedge (`solve_zero_sum_mw`) for
  `3x3` / `4x4` subgames.
- Exact Ban-1 outer zero-sum game returning win probability, optimal Ban distributions, and
  optimal Game-1 pick distributions for every post-ban pair/triple.
- Symmetric Double-Oracle Nash lineup solver with optional `--no-shared-chars` official
  tournament constraint (no two decks in a lineup may share any character).
- Unified `v6`/`v7`/`v8` checkpoint matchup evaluator (`cuda_arena.load_eval_net`) plus
  cached `--matrix-in` / `--matrix-out` JSON and instant `< 50 ms` `--advise` CLI.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from retaim_train.model_v9 import RetaimNetV9


def solve_2x2_zero_sum(m: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact value & optimal mixed strategies of a 2x2 zero-sum game (row maximizes)."""
    a, b = float(m[0, 0]), float(m[0, 1])
    c, d = float(m[1, 0]), float(m[1, 1])
    # Check pure saddle points first.
    if a <= b and a >= c:
        return a, np.array([1.0, 0.0]), np.array([1.0, 0.0])
    if b <= a and b >= d:
        return b, np.array([1.0, 0.0]), np.array([0.0, 1.0])
    if c <= d and c >= a:
        return c, np.array([0.0, 1.0]), np.array([1.0, 0.0])
    if d <= c and d >= b:
        return d, np.array([0.0, 1.0]), np.array([0.0, 1.0])
    denom = a - b - c + d
    if abs(denom) <= 1e-12:
        row_mins = (min(a, b), min(c, d))
        col_maxs = (max(a, c), max(b, d))
        i_b = 0 if row_mins[0] >= row_mins[1] else 1
        j_b = 0 if col_maxs[0] <= col_maxs[1] else 1
        p = np.zeros(2, dtype=np.float64)
        q = np.zeros(2, dtype=np.float64)
        p[i_b] = 1.0
        q[j_b] = 1.0
        return float(0.5 * (row_mins[i_b] + col_maxs[j_b])), p, q
    p0 = float(np.clip((d - c) / denom, 0.0, 1.0))
    q0 = float(np.clip((d - b) / denom, 0.0, 1.0))
    val = (a * d - b * c) / denom
    return float(val), np.array([p0, 1.0 - p0]), np.array([q0, 1.0 - q0])


def _duality_gap(m: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    """Zero-sum duality gap `max_i (m @ q)_i - min_j (p @ m)_j`."""
    return float((m @ q).max() - (p @ m).min())


def solve_zero_sum_mw_with_gap(
    m: np.ndarray,
    iters: int = 2000,
    tol: float = 1e-4,
    max_iters: int = 32000,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Solve arbitrary `k x l` zero-sum matrix game via centered optimistic Hedge."""
    k, l_dim = m.shape
    if k == 1 and l_dim == 1:
        v = float(m[0, 0])
        return v, np.array([1.0]), np.array([1.0]), 0.0
    if k == 2 and l_dim == 2:
        v, p, q = solve_2x2_zero_sum(m)
        return v, p, q, _duality_gap(m, p, q)

    row_min = m.min(axis=1)
    col_max = m.max(axis=0)
    i_best = int(np.argmax(row_min))
    j_best = int(np.argmin(col_max))
    if row_min[i_best] >= col_max[j_best] - 1e-12:
        p = np.zeros(k, dtype=np.float64)
        q = np.zeros(l_dim, dtype=np.float64)
        p[i_best] = 1.0
        q[j_best] = 1.0
        v = float(0.5 * (row_min[i_best] + col_max[j_best]))
        return v, p, q, _duality_gap(m, p, q)

    m_min = float(m.min())
    m_max = float(m.max())
    mid = 0.5 * (m_max + m_min)
    half = max(0.5 * (m_max - m_min), 1e-12)
    mn = (m - mid) / half
    eta = 0.5
    budget = max(iters, 1)
    cap = max(max_iters, budget)
    best_out: tuple[float, np.ndarray, np.ndarray, float] | None = None

    while True:
        p = np.full(k, 1.0 / k, dtype=np.float64)
        q = np.full(l_dim, 1.0 / l_dim, dtype=np.float64)
        p_avg = np.zeros(k, dtype=np.float64)
        q_avg = np.zeros(l_dim, dtype=np.float64)
        prev_gp = np.zeros(k, dtype=np.float64)
        prev_gq = np.zeros(l_dim, dtype=np.float64)
        for _ in range(budget):
            gp = mn @ q
            gq = p @ mn
            lp = np.log(np.maximum(p, 1e-30)) + eta * (2.0 * gp - prev_gp)
            lp -= lp.max()
            p = np.exp(lp)
            p /= p.sum()
            lq = np.log(np.maximum(q, 1e-30)) - eta * (2.0 * gq - prev_gq)
            lq -= lq.max()
            q = np.exp(lq)
            q /= q.sum()
            prev_gp = gp
            prev_gq = gq
            p_avg += p
            q_avg += q
        p_avg /= budget
        q_avg /= budget
        val = float(p_avg @ m @ q_avg)
        gap = _duality_gap(m, p_avg, q_avg)
        if best_out is None or gap < best_out[3]:
            best_out = (val, p_avg, q_avg, gap)
        if gap <= tol * (2.0 * half) or budget >= cap:
            return best_out
        budget = min(budget * 2, cap)


def solve_zero_sum_mw(m: np.ndarray, iters: int = 2000) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve arbitrary `k x l` zero-sum matrix game via centered optimistic Hedge."""
    val, p_avg, q_avg, _ = solve_zero_sum_mw_with_gap(m, iters=iters)
    return val, p_avg, q_avg


class ConquestDpSolver:
    """Exact memoized recursive Conquest DP for arbitrary `(k_a, k_b)` remaining decks (`k <= 4`)."""

    def __init__(self, w_mat: np.ndarray, mw_iters: int = 2000) -> None:
        self.w = np.asarray(w_mat, dtype=np.float64)
        self.mw_iters = mw_iters
        self._memo: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[float, np.ndarray, np.ndarray]] = {}

    def solve(
        self, a_rem: tuple[int, ...], b_rem: tuple[int, ...]
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Return `(win_prob_a, pick_dist_a, pick_dist_b)` for remaining distinct deck tuples."""
        if len(set(a_rem)) != len(a_rem) or len(set(b_rem)) != len(b_rem):
            raise ValueError("remaining deck tuples in ConquestDpSolver.solve must contain distinct indices")
        a_key = tuple(sorted(a_rem))
        b_key = tuple(sorted(b_rem))
        ka, kb = len(a_key), len(b_key)
        if ka == 0:
            return 1.0, np.empty(0, dtype=np.float64), np.full(kb, 1.0 / max(1, kb), dtype=np.float64)
        if kb == 0:
            return 0.0, np.full(ka, 1.0 / max(1, ka), dtype=np.float64), np.empty(0, dtype=np.float64)

        state = (a_key, b_key)
        if state in self._memo:
            val, pa, pb = self._memo[state]
        elif ka == 1:
            a0 = a_key[0]
            lose_all = 1.0
            for b in b_key:
                lose_all *= 1.0 - float(self.w[a0, b])
            val = 1.0 - lose_all
            pa = np.array([1.0], dtype=np.float64)
            pb = np.full(kb, 1.0 / kb, dtype=np.float64)
            self._memo[state] = (val, pa, pb)
        elif kb == 1:
            b0 = b_key[0]
            win_all = 1.0
            for a in a_key:
                win_all *= float(self.w[a, b0])
            val = win_all
            pa = np.full(ka, 1.0 / ka, dtype=np.float64)
            pb = np.array([1.0], dtype=np.float64)
            self._memo[state] = (val, pa, pb)
        else:
            mat = np.empty((ka, kb), dtype=np.float64)
            for i, a in enumerate(a_key):
                a_next = a_key[:i] + a_key[i + 1 :]
                for j, b in enumerate(b_key):
                    b_next = b_key[:j] + b_key[j + 1 :]
                    p_win = float(self.w[a, b])
                    v_if_win, _, _ = self.solve(a_next, b_key)
                    v_if_lose, _, _ = self.solve(a_key, b_next)
                    mat[i, j] = p_win * v_if_win + (1.0 - p_win) * v_if_lose
            val, pa, pb = solve_zero_sum_mw(mat, iters=self.mw_iters)
            self._memo[state] = (val, pa, pb)

        # Re-index probabilities back to caller's original ordering if unsorted.
        if a_key != a_rem:
            idx_a = {d: i for i, d in enumerate(a_key)}
            pa_out = np.array([pa[idx_a[d]] for d in a_rem], dtype=np.float64)
        else:
            pa_out = pa
        if b_key != b_rem:
            idx_b = {d: i for i, d in enumerate(b_key)}
            pb_out = np.array([pb[idx_b[d]] for d in b_rem], dtype=np.float64)
        else:
            pb_out = pb
        return val, pa_out, pb_out


def ban1_conquest_value(
    w_mat: np.ndarray,
    la: tuple[int, ...],
    lb: tuple[int, ...],
    *,
    solver: ConquestDpSolver | None = None,
    mw_iters: int = 2000,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact Ban-1 Conquest Bo3 (`m=3`) or Bo5 (`m=4`) value & optimal ban distributions."""
    m_a, m_b = len(la), len(lb)
    if m_a < 2 or m_b < 2:
        raise ValueError("Ban-1 Conquest requires at least 2 decks per lineup")
    dp = solver if solver is not None else ConquestDpSolver(w_mat, mw_iters=mw_iters)
    # Row i = A bans lb[i]; Col j = B bans la[j].
    bm = np.empty((m_b, m_a), dtype=np.float64)
    for i in range(m_b):
        b_rem = lb[:i] + lb[i + 1 :]
        for j in range(m_a):
            a_rem = la[:j] + la[j + 1 :]
            bm[i, j], _, _ = dp.solve(a_rem, b_rem)
    return solve_zero_sum_mw(bm, iters=mw_iters)


def validate_win_matrix(w_mat: np.ndarray, num_decks: int) -> np.ndarray:
    """Validate square `[0, 1]` finite matchup matrix matching `num_decks`."""
    w = np.asarray(w_mat, dtype=np.float64)
    if w.ndim != 2 or w.shape != (num_decks, num_decks):
        raise ValueError(f"w_mat shape {w.shape} does not match num_decks={num_decks}")
    if not np.all(np.isfinite(w)):
        raise ValueError("w_mat contains non-finite values")
    if float(w.min()) < -1e-9 or float(w.max()) > 1.0 + 1e-9:
        raise ValueError(f"w_mat entries must be in [0, 1], got [{w.min():.4f}, {w.max():.4f}]")
    antisym_err = float(np.max(np.abs(w + w.T - 1.0)))
    if antisym_err > 0.05:
        raise ValueError(f"w_mat violates antisymmetry (max |W + W^T - 1| = {antisym_err:.4f} > 0.05)")
    return w


def validate_lineup(lineup: tuple[int, ...], num_decks: int, label: str = "lineup") -> None:
    if len(set(lineup)) != len(lineup):
        raise ValueError(f"{label} contains duplicate deck indices: {lineup}")
    for idx in lineup:
        if idx < 0 or idx >= num_decks:
            raise ValueError(f"{label} index {idx} out of range [0, {num_decks})")


def extract_deck_chars(deck: dict[str, Any], *, strict: bool = False) -> tuple[str, ...]:
    """Extract the 3 canonical character identifiers from a TOML deck entry.

    Prefers decoding the official `share_code` via `_retaim_native.decode_share_code_chars`
    so aliases, hyphens, and community names never collide or falsely split.
    """
    if deck.get("characters"):
        chars = tuple(str(c).strip().lower() for c in deck["characters"] if str(c).strip())
        if strict and len(chars) != 3:
            raise ValueError(f"deck {deck.get('name')!r} has {len(chars)} characters, expected 3")
        return chars
    share_code = deck.get("share_code")
    if share_code:
        from retaim_train import _retaim_native as native

        oids = native.decode_share_code_chars(str(share_code))
        return tuple(str(int(oid)) for oid in oids)
    name = str(deck.get("name", ""))
    # Try parenthesized triple first (handles community names like "莉邪-1 (Linnea-Columbina-HydroTulpa)").
    if "(" in name and ")" in name:
        inside = name.rsplit("(", 1)[1].split(")", 1)[0].strip()
        in_parts = [p.strip().lower() for p in inside.split("-") if p.strip()]
        if len(in_parts) == 3:
            return tuple(in_parts)
    head = name.split(" (", 1)[0].strip()
    parts = [p.strip().lower() for p in head.split("-") if p.strip()]
    if strict and len(parts) != 3:
        raise ValueError(
            f"cannot reliably extract 3 characters from deck {name!r}; add share_code or characters=[...]"
        )
    return tuple(parts)


def has_shared_chars(lineup: tuple[int, ...], char_sets: list[frozenset[str]]) -> bool:
    seen: set[str] = set()
    for idx in lineup:
        cs = char_sets[idx]
        if seen & cs:
            return True
        seen |= cs
    return False


def enumerate_lineups(
    decks: list[dict[str, Any]],
    lineup_size: int,
    no_shared_chars: bool,
) -> list[tuple[int, ...]]:
    n = len(decks)
    if lineup_size > n:
        raise ValueError(f"lineup_size={lineup_size} exceeds deck count {n}")
    if not no_shared_chars:
        return list(itertools.combinations(range(n), lineup_size))
    char_sets = [frozenset(extract_deck_chars(d, strict=True)) for d in decks]
    valid = [lu for lu in itertools.combinations(range(n), lineup_size) if not has_shared_chars(lu, char_sets)]
    if not valid:
        raise ValueError(f"no valid {lineup_size}-deck lineups remain with --no-shared-chars")
    return valid


def advise_match(
    w_mat: np.ndarray,
    decks: list[dict[str, Any]],
    our_lineup: tuple[int, ...],
    opp_lineup: tuple[int, ...],
    *,
    mw_iters: int = 4000,
    no_shared_chars: bool = False,
) -> dict[str, Any]:
    """Return exact Ban-1 strategy and Game-1 pick distributions for every post-ban pair/triple."""
    w = validate_win_matrix(w_mat, len(decks))
    validate_lineup(our_lineup, len(decks), "our_lineup")
    validate_lineup(opp_lineup, len(decks), "opp_lineup")
    if no_shared_chars:
        char_sets = [frozenset(extract_deck_chars(d, strict=True)) for d in decks]
        if has_shared_chars(our_lineup, char_sets):
            raise ValueError(f"our_lineup {our_lineup} violates --no-shared-chars")
        if has_shared_chars(opp_lineup, char_sets):
            raise ValueError(f"opp_lineup {opp_lineup} violates --no-shared-chars")
    dp = ConquestDpSolver(w, mw_iters=mw_iters)
    val, ban_ours, ban_opps = ban1_conquest_value(w, our_lineup, opp_lineup, solver=dp, mw_iters=mw_iters)
    post_ban: list[dict[str, Any]] = []
    for i, opp_ban_d in enumerate(opp_lineup):
        b_rem = opp_lineup[:i] + opp_lineup[i + 1 :]
        for j, our_ban_d in enumerate(our_lineup):
            a_rem = our_lineup[:j] + our_lineup[j + 1 :]
            sub_v, pick_a, pick_b = dp.solve(a_rem, b_rem)
            post_ban.append(
                {
                    "we_ban": opp_ban_d,
                    "we_ban_name": decks[opp_ban_d]["name"],
                    "opp_bans": our_ban_d,
                    "opp_bans_name": decks[our_ban_d]["name"],
                    "win_prob": round(float(sub_v), 6),
                    "our_g1_pick": [
                        {"idx": int(d), "name": decks[d]["name"], "prob": round(float(p), 4)}
                        for d, p in zip(a_rem, pick_a)
                    ],
                    "opp_g1_pick": [
                        {"idx": int(d), "name": decks[d]["name"], "prob": round(float(p), 4)}
                        for d, p in zip(b_rem, pick_b)
                    ],
                }
            )
    return {
        "win_prob": round(float(val), 6),
        "our_lineup": [{"idx": int(d), "name": decks[d]["name"]} for d in our_lineup],
        "opp_lineup": [{"idx": int(d), "name": decks[d]["name"]} for d in opp_lineup],
        "our_ban": [
            {"idx": int(d), "name": decks[d]["name"], "prob": round(float(p), 4)}
            for d, p in zip(opp_lineup, ban_ours)
        ],
        "opp_ban": [
            {"idx": int(d), "name": decks[d]["name"], "prob": round(float(p), 4)}
            for d, p in zip(our_lineup, ban_opps)
        ],
        "post_ban": post_ban,
    }


def _select_pareto_counter_candidates(
    all_lineups: list[tuple[int, ...]],
    w: np.ndarray,
    avg_wr: np.ndarray,
    max_candidates: int,
) -> list[tuple[int, ...]]:
    """Truncate `all_lineups` keeping top generalists plus polarized meta-counter specialists.

    Allocates half the budget to highest `sum(avg_wr)` lineups and the remaining half via
    round-robin best-response selection against individual decks (ordered by descending `avg_wr`),
    preserving strong counter lineups that pure average-WR pruning discards.
    """
    if max_candidates <= 0:
        raise ValueError(f"max_candidates must be > 0, got {max_candidates}")
    if len(all_lineups) <= max_candidates:
        return list(all_lineups)
    by_avg = sorted(all_lineups, key=lambda lu: sum(float(avg_wr[i]) for i in lu), reverse=True)
    gen_quota = max(1, max_candidates // 2)
    selected: list[tuple[int, ...]] = list(by_avg[:gen_quota])
    selected_set = set(selected)
    if len(selected) >= max_candidates:
        return selected[:max_candidates]

    # First add direct counters to the top generalist lineups (`by_avg[:min(3, gen_quota)]`),
    # then round-robin best-response lineups against individual decks ordered by descending `avg_wr`.
    for target_lu in by_avg[: min(3, len(by_avg))]:
        if len(selected) >= max_candidates:
            break
        best_counter = max(
            (lu for lu in all_lineups if lu not in selected_set),
            key=lambda lu, tl=target_lu: (
                sum(float(w[i, t]) for i in lu for t in tl),
                sum(float(avg_wr[i]) for i in lu),
            ),
            default=None,
        )
        if best_counter is not None:
            selected.append(best_counter)
            selected_set.add(best_counter)

    meta_order = [int(d) for d in np.argsort(-avg_wr)]
    per_target_ranks: dict[int, list[tuple[int, ...]]] = {}
    for target in meta_order:
        ranked_t = sorted(
            (lu for lu in all_lineups if lu not in selected_set),
            key=lambda lu, t=target: (
                sum(float(w[i, t]) for i in lu),
                sum(float(avg_wr[i]) for i in lu),
            ),
            reverse=True,
        )
        per_target_ranks[target] = ranked_t

    cursors = {t: 0 for t in meta_order}
    while len(selected) < max_candidates:
        added_any = False
        for target in meta_order:
            if len(selected) >= max_candidates:
                break
            ranked_t = per_target_ranks[target]
            cur = cursors[target]
            while cur < len(ranked_t) and ranked_t[cur] in selected_set:
                cur += 1
            if cur < len(ranked_t):
                pick = ranked_t[cur]
                selected.append(pick)
                selected_set.add(pick)
                cur += 1
                added_any = True
            cursors[target] = cur
        if not added_any:
            break
    return selected


def apply_eb_shrinkage(w_mat: np.ndarray, games_per_pair: int, shrink_k: float) -> np.ndarray:
    """Apply symmetric Empirical-Bayes shrinkage toward `0.5` on off-diagonal win rates."""
    if shrink_k <= 0.0:
        return w_mat
    if games_per_pair <= 0:
        raise ValueError("games_per_pair must be > 0 for EB shrinkage")
    g = float(games_per_pair)
    out = (w_mat * g + 0.5 * shrink_k) / (g + shrink_k)
    np.fill_diagonal(out, 0.5)
    return out


def double_oracle_conquest(
    w_mat: np.ndarray,
    decks: list[dict[str, Any]],
    *,
    lineup_size: int = 3,
    no_shared_chars: bool = False,
    max_iters: int = 25,
    max_candidates: int | None = None,
    mw_iters: int = 1200,
) -> dict[str, Any]:
    """Symmetric Ban-1 Conquest Double-Oracle Nash solver for Bo3 (`3`) or Bo5 (`4`)."""
    n = len(decks)
    w = validate_win_matrix(w_mat, n)
    all_lineups = enumerate_lineups(decks, lineup_size, no_shared_chars)
    total_lineups = len(all_lineups)
    truncated = False
    candidate_seeding = "exact"
    avg_wr = w.mean(axis=1)
    if max_candidates is not None and len(all_lineups) > max_candidates:
        truncated = True
        candidate_seeding = "pareto_counter_coverage"
        all_lineups = _select_pareto_counter_candidates(all_lineups, w, avg_wr, max_candidates)
    naive = max(all_lineups, key=lambda lu: sum(float(avg_wr[i]) for i in lu))

    dp = ConquestDpSolver(w, mw_iters=mw_iters)
    support: list[tuple[int, ...]] = [naive]
    cache: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}

    def payoff(la: tuple[int, ...], lb: tuple[int, ...]) -> float:
        if la == lb:
            return 0.5
        key = (la, lb)
        if key in cache:
            return cache[key]
        if (lb, la) in cache:
            return 1.0 - cache[(lb, la)]
        v, _, _ = ban1_conquest_value(w, la, lb, solver=dp, mw_iters=mw_iters)
        cache[key] = v
        cache[(lb, la)] = 1.0 - v
        return v

    p_eq = np.array([1.0], dtype=np.float64)
    iters_used = 0
    converged = False
    exploitability = 0.0
    for it in range(max_iters):
        iters_used = it + 1
        best_br = support[0]
        best_val = -1.0
        for cand in all_lineups:
            ev = 0.0
            for idx_s, prob in enumerate(p_eq):
                if prob > 1e-6:
                    ev += prob * payoff(cand, support[idx_s])
            if ev > best_val:
                best_val = ev
                best_br = cand
        exploitability = max(0.0, float(best_val - 0.5))
        if exploitability < 1e-4 or best_br in support:
            converged = exploitability < 1e-4
            break
        support.append(best_br)
        m = len(support)
        mat = np.empty((m, m), dtype=np.float64)
        for r in range(m):
            for c in range(m):
                mat[r, c] = payoff(support[r], support[c])
        _, p_eq, _, _ = solve_zero_sum_mw_with_gap(mat, iters=3000)
        p_eq = np.maximum(p_eq, 0.0)
        p_eq /= p_eq.sum()

    # Recompute final exploitability against candidate pool if we exited on loop end.
    final_br_ev = max(
        sum(float(p_eq[idx_s]) * payoff(cand, support[idx_s]) for idx_s in range(len(support)) if p_eq[idx_s] > 1e-9)
        for cand in all_lineups
    )
    exploitability = max(0.0, float(final_br_ev - 0.5))
    converged = exploitability < 1e-3

    nash_vs_naive = sum(float(p_eq[k]) * payoff(support[k], naive) for k in range(len(support)))
    br_val, br_lu = max((payoff(cand, naive), cand) for cand in all_lineups)
    kept_idx = [int(k) for k in np.argsort(-p_eq) if p_eq[k] > 0.01]
    omitted_tail_mass = float(1.0 - sum(float(p_eq[k]) for k in kept_idx))
    return {
        "mode": f"bo{2 * lineup_size - 3}" if lineup_size in (3, 4) else f"{lineup_size}-deck-ban1",
        "lineup_size": lineup_size,
        "no_shared_chars": no_shared_chars,
        "num_candidates": len(all_lineups),
        "total_lineups": total_lineups,
        "truncated": truncated,
        "candidate_seeding": candidate_seeding,
        "num_decks": n,
        "iters": iters_used,
        "converged": converged,
        "exploitability": round(exploitability, 6),
        "omitted_tail_mass": round(max(0.0, omitted_tail_mass), 6),
        "naive_top": [decks[i]["name"] for i in naive],
        "naive_top_idx": list(naive),
        "nash_vs_naive_wr": round(float(nash_vs_naive), 6),
        "nash_vs_naive_pp": round(float((nash_vs_naive - 0.5) * 100.0), 3),
        "br_vs_naive_wr": round(float(br_val), 6),
        "br_vs_naive_pp": round(float((br_val - 0.5) * 100.0), 3),
        "br_vs_naive_lineup": [decks[i]["name"] for i in br_lu],
        "support": [
            {
                "prob": round(float(p_eq[k]), 5),
                "lineup": [decks[i]["name"] for i in support[k]],
                "idx": list(support[k]),
            }
            for k in kept_idx
        ],
    }


def field_regret_analysis(
    w_mat: np.ndarray,
    decks: list[dict[str, Any]],
    field_weights: list[float] | np.ndarray | None = None,
    *,
    lineup_size: int = 3,
    no_shared_chars: bool = False,
    max_candidates: int | None = None,
    max_field_lineups: int = 120,
    mw_iters: int = 1200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute minimax-regret and field-EV optimal lineups against an empirical deck field."""
    n = len(decks)
    w = validate_win_matrix(w_mat, n)
    if field_weights is None:
        fw = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        fw = np.asarray(field_weights, dtype=np.float64)
        if fw.shape != (n,):
            raise ValueError(f"field_weights must have length {n}, got {fw.shape}")
        if not np.all(np.isfinite(fw)) or np.any(fw < 0.0) or float(fw.sum()) <= 0.0:
            raise ValueError("field_weights must be finite, non-negative, with positive sum")
        fw = fw / float(fw.sum())

    all_lineups = enumerate_lineups(decks, lineup_size, no_shared_chars)
    total_lineups = len(all_lineups)
    avg_wr = w.mean(axis=1)
    truncated = False
    candidate_seeding = "exact"
    cand_lineups = all_lineups
    if max_candidates is not None and len(cand_lineups) > max_candidates:
        truncated = True
        candidate_seeding = "pareto_counter_coverage"
        cand_lineups = _select_pareto_counter_candidates(cand_lineups, w, avg_wr, max_candidates)

    def _lu_prior(lu: tuple[int, ...]) -> float:
        p = 1.0
        for idx in lu:
            p *= float(fw[idx])
        return p

    weighted_field = [(_lu_prior(lu), lu) for lu in all_lineups]
    field_pairs = [(p, lu) for p, lu in weighted_field if p > 0.0]
    if not field_pairs:
        raise ValueError("field_weights yield zero positive-probability lineups")
    if max_field_lineups > 0 and len(field_pairs) > max_field_lineups:
        # Break equal/near-equal prior ties deterministically with a seeded shuffle so
        # uniform fields never collapse onto the lexicographic (0, 1, x) prefix.
        rng = random.Random(seed)
        tie_keys = {lu: rng.random() for _, lu in field_pairs}
        field_pairs.sort(key=lambda pair: (-round(pair[0], 12), tie_keys[pair[1]]))
        field_pairs = field_pairs[:max_field_lineups]
    else:
        field_pairs.sort(key=lambda pair: pair[0], reverse=True)
    total_fp = sum(p for p, _ in field_pairs)
    field_lineups = [lu for _, lu in field_pairs]
    field_probs = np.array([p / total_fp for p, _ in field_pairs], dtype=np.float64)

    dp = ConquestDpSolver(w, mw_iters=mw_iters)
    cache: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}

    def payoff(la: tuple[int, ...], lb: tuple[int, ...]) -> float:
        if la == lb:
            return 0.5
        key = (la, lb)
        if key in cache:
            return cache[key]
        if (lb, la) in cache:
            return 1.0 - cache[(lb, la)]
        v, _, _ = ban1_conquest_value(w, la, lb, solver=dp, mw_iters=mw_iters)
        cache[key] = v
        cache[(lb, la)] = 1.0 - v
        return v

    m = len(cand_lineups)
    k = len(field_lineups)
    v_mat = np.empty((m, k), dtype=np.float64)
    for r, la in enumerate(cand_lineups):
        for c, lb in enumerate(field_lineups):
            v_mat[r, c] = payoff(la, lb)

    col_best = v_mat.max(axis=0)
    regret_mat = np.maximum(0.0, col_best[None, :] - v_mat)
    max_regrets = regret_mat.max(axis=1)
    exp_regrets = regret_mat @ field_probs
    exp_wrs = v_mat @ field_probs
    worst_wrs = v_mat.min(axis=1)

    naive = max(cand_lineups, key=lambda lu: sum(float(avg_wr[i]) for i in lu))
    naive_idx = cand_lineups.index(naive)

    def _entry(i: int) -> dict[str, Any]:
        lu = cand_lineups[i]
        return {
            "lineup": [decks[d]["name"] for d in lu],
            "idx": list(lu),
            "expected_wr": round(float(exp_wrs[i]), 6),
            "worst_wr": round(float(worst_wrs[i]), 6),
            "max_regret": round(float(max_regrets[i]), 6),
            "expected_regret": round(float(exp_regrets[i]), 6),
        }

    by_regret = sorted(
        range(m),
        key=lambda i: (float(max_regrets[i]), float(exp_regrets[i]), -float(exp_wrs[i])),
    )
    by_ev = sorted(
        range(m),
        key=lambda i: (-float(exp_wrs[i]), float(max_regrets[i])),
    )
    return {
        "mode": "field_regret",
        "lineup_size": lineup_size,
        "no_shared_chars": no_shared_chars,
        "num_candidates": m,
        "num_field_lineups": k,
        "total_lineups": total_lineups,
        "truncated": truncated,
        "candidate_seeding": candidate_seeding,
        "naive_top": _entry(naive_idx),
        "minimax_regret_top": [_entry(i) for i in by_regret[:5]],
        "max_field_ev_top": [_entry(i) for i in by_ev[:5]],
    }


def load_decks(path: Path) -> list[dict[str, Any]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return list(data["deck"])


@torch.no_grad()
def eval_matchup_matrix(
    ckpt_path: Path,
    decks: list[dict[str, Any]],
    games_per_pair: int,
    device: torch.device,
    seed: int,
) -> np.ndarray:
    """Evaluate all `N*(N-1)/2` paired fixed-deck matchups via `PyBatchEnv.paired_focus_eval`."""
    from retaim_train import _retaim_native as native
    from retaim_train.cuda_arena import load_eval_net
    from retaim_train.eval import _alloc_eval_host

    n = len(decks)
    if games_per_pair < 2 or games_per_pair % 2 != 0:
        raise ValueError("games_per_pair must be an even integer >= 2")

    net, arch = load_eval_net(ckpt_path, device)
    print(f"[Conquest] Loaded {ckpt_path} (arch={arch}) on {device}")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    w_mat = np.full((n, n), 0.5, dtype=np.float64)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmpdir:
        deck_tomls: list[Path] = []
        for idx, d in enumerate(decks):
            p = Path(tmpdir) / f"deck_{idx}.toml"
            p.write_text(
                f'[[deck]]\nname = "D{idx}"\nshare_code = "{d["share_code"]}"\n',
                encoding="utf-8",
            )
            deck_tomls.append(p)

        for p_idx, (i, j) in enumerate(pairs):
            env = native.PyBatchEnv.paired_focus_eval(
                games_per_pair,
                seed + i * 97 + j,
                str(deck_tomls[i]),
                str(deck_tomls[j]),
            )
            buf, ptrs = _alloc_eval_host(games_per_pair)
            env.encode_all_into_ptrs(ptrs)
            finished = [False] * games_per_pair
            wins_a = 0.0
            played = 0
            chosen = torch.full((games_per_pair,), 67, dtype=torch.int64)
            for _ in range(1200):
                active_idx = [k for k in range(games_per_pair) if not finished[k]]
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
                env.step_range_into_ptrs(0, games_per_pair, chosen.data_ptr(), True, ptrs)
                dones = buf["dones"].tolist()
                winners = buf["winners"].tolist()
                for k in range(games_per_pair):
                    if dones[k] and not finished[k]:
                        finished[k] = True
                        played += 1
                        seat_a = k % 2
                        if winners[k] == seat_a:
                            wins_a += 1.0
                        elif winners[k] > 1:
                            wins_a += 0.5
            wr = (wins_a / played) if played > 0 else 0.5
            w_mat[i, j] = wr
            w_mat[j, i] = 1.0 - wr
            if (p_idx + 1) % 20 == 0 or p_idx + 1 == len(pairs):
                print(f"[Conquest] {p_idx + 1}/{len(pairs)} pairs in {time.perf_counter() - t0:.1f}s")
    return w_mat


def _parse_int_tuple(raw: str) -> tuple[int, ...]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if len(vals) < 2:
        raise ValueError(f"lineup must contain at least 2 indices, got {raw!r}")
    return tuple(vals)


def main() -> None:
    ap = argparse.ArgumentParser(description="Bo3/Bo5 Ban-1 Conquest Equilibrium & Advice CLI")
    ap.add_argument("--decks", default="../decks/meta.toml")
    ap.add_argument("--format", dest="fmt", choices=["bo3", "bo5"], default="bo3")
    ap.add_argument("--no-shared-chars", action="store_true")
    ap.add_argument("--max-candidates", type=int, default=0, help="0 = no truncation (exact pool)")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--matrix-in", default="")
    ap.add_argument("--matrix-out", default="")
    ap.add_argument("--games-per-pair", type=int, default=64)
    ap.add_argument(
        "--eb-shrink-k",
        type=float,
        default=0.0,
        help="Optional Empirical-Bayes prior pseudocount toward 0.50 (off-diagonal)",
    )
    ap.add_argument("--field-regret", action="store_true")
    ap.add_argument(
        "--field-weights",
        default="",
        help="Optional JSON file with per-deck field weights (list or {name: weight})",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    ap.add_argument("--advise", action="store_true")
    ap.add_argument("--our-lineup", default="")
    ap.add_argument("--opp-lineup", default="")
    args = ap.parse_args()

    decks = load_decks(Path(args.decks))
    if args.matrix_in:
        data = json.loads(Path(args.matrix_in).read_text(encoding="utf-8"))
        w_mat = np.array(data["w_mat"], dtype=np.float64)
        prior_k = float(data.get("eb_shrink_k", 0.0))
        if args.eb_shrink_k > 0.0:
            if prior_k > 0.0:
                ap.error(
                    f"--matrix-in is already EB-shrunk (eb_shrink_k={prior_k}); "
                    "refusing to double-shrink"
                )
            if "games_per_pair" not in data:
                print(
                    f"[Conquest] WARNING: --matrix-in lacks games_per_pair; "
                    f"using --games-per-pair={args.games_per_pair} for EB shrinkage",
                    file=sys.stderr,
                )
            g_used = int(data.get("games_per_pair", args.games_per_pair))
            w_mat = apply_eb_shrinkage(w_mat, g_used, args.eb_shrink_k)
    elif args.ckpt:
        if args.games_per_pair < 64:
            se = 0.5 / (max(1, args.games_per_pair) ** 0.5)
            print(
                f"[Conquest] WARNING: --games-per-pair={args.games_per_pair} < 64 "
                f"(binomial SE ~{se * 100:.1f} pp per matchup); consider >= 64 or --eb-shrink-k",
                file=sys.stderr,
            )
        device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        w_mat = eval_matchup_matrix(Path(args.ckpt), decks, args.games_per_pair, device, args.seed)
        if args.eb_shrink_k > 0.0:
            w_mat = apply_eb_shrinkage(w_mat, args.games_per_pair, args.eb_shrink_k)
        if args.matrix_out:
            Path(args.matrix_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.matrix_out).write_text(
                json.dumps(
                    {
                        "decks": [d["name"] for d in decks],
                        "games_per_pair": args.games_per_pair,
                        "eb_shrink_k": args.eb_shrink_k,
                        "w_mat": w_mat.tolist(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    else:
        ap.error("provide either --matrix-in or --ckpt")

    lineup_size = 3 if args.fmt == "bo3" else 4
    if args.advise:
        if not args.our_lineup or not args.opp_lineup:
            ap.error("--advise requires --our-lineup and --opp-lineup")
        our_lu = _parse_int_tuple(args.our_lineup)
        opp_lu = _parse_int_tuple(args.opp_lineup)
        if len(our_lu) != lineup_size or len(opp_lu) != lineup_size:
            ap.error(f"--format {args.fmt} requires lineups of length {lineup_size}")
        res = advise_match(
            w_mat,
            decks,
            our_lu,
            opp_lu,
            no_shared_chars=args.no_shared_chars,
        )
    elif args.field_regret:
        fw: list[float] | None = None
        if args.field_weights:
            raw_fw = json.loads(Path(args.field_weights).read_text(encoding="utf-8"))
            if isinstance(raw_fw, dict):
                known_names = {d["name"] for d in decks}
                unknown_keys = sorted(set(raw_fw.keys()) - known_names)
                if unknown_keys:
                    print(
                        f"[Conquest] WARNING: ignoring unknown --field-weights keys: {unknown_keys[:10]}",
                        file=sys.stderr,
                    )
                fw = [float(raw_fw.get(d["name"], 0.0)) for d in decks]
            elif isinstance(raw_fw, list):
                fw = [float(x) for x in raw_fw]
            else:
                ap.error("--field-weights JSON must be a list or {deck_name: weight} object")
        max_cands = args.max_candidates if args.max_candidates > 0 else None
        res = field_regret_analysis(
            w_mat,
            decks,
            fw,
            lineup_size=lineup_size,
            no_shared_chars=args.no_shared_chars,
            max_candidates=max_cands,
            seed=args.seed,
        )
    else:
        max_cands = args.max_candidates if args.max_candidates > 0 else None
        res = double_oracle_conquest(
            w_mat,
            decks,
            lineup_size=lineup_size,
            no_shared_chars=args.no_shared_chars,
            max_candidates=max_cands,
        )

    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
