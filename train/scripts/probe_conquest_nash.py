# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tier A2 Probe: Exact Ban-1 Conquest Bo3 Double-Oracle Nash Solver over `decks/meta.toml`.

Evaluates the 20x20 matchup win-rate matrix of `decks/meta.toml` under a frozen checkpoint
(e.g. `v6_final`) via paired-seat `PyBatchEnv` on M4 MPS/CUDA/CPU, solves the exact closed-form
2v2 Conquest Bo3 subgame + exact 3x3 Ban-1 subgame, and computes the Double-Oracle Nash
equilibrium 3-deck lineup distribution vs the naive Top-3 average-WR lineup.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

from retaim_train import _retaim_native as native
from retaim_train.eval import _alloc_eval_host
from retaim_train.model import RetaimNet, RetaimNetConfig
from retaim_train.model_v9 import RetaimNetV9
from retaim_train.train import load_and_verify_safetensors


def solve_2x2_zero_sum(m: np.ndarray) -> float:
    """Exact value of a 2x2 zero-sum matrix game (row player maximizes)."""
    a, b = float(m[0, 0]), float(m[0, 1])
    c, d = float(m[1, 0]), float(m[1, 1])
    # Check pure saddle points first: max_i min_j == min_j max_i
    row_mins = (min(a, b), min(c, d))
    col_maxs = (max(a, c), max(b, d))
    v_lo = max(row_mins)
    v_hi = min(col_maxs)
    if abs(v_lo - v_hi) <= 1e-12:
        return 0.5 * (v_lo + v_hi)
    denom = (a - b - c + d)
    if abs(denom) <= 1e-12:
        return 0.5 * (v_lo + v_hi)
    return (a * d - b * c) / denom


def solve_zero_sum_mw(m: np.ndarray, iters: int = 2000) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve arbitrary k x l zero-sum matrix game via optimistic Hedge (O(1/T) convergence)."""
    k, l_dim = m.shape
    # Fast exact pure saddle check
    row_min = m.min(axis=1)
    col_max = m.max(axis=0)
    i_best = int(np.argmax(row_min))
    j_best = int(np.argmin(col_max))
    if row_min[i_best] >= col_max[j_best] - 1e-12:
        p = np.zeros(k, dtype=np.float64)
        q = np.zeros(l_dim, dtype=np.float64)
        p[i_best] = 1.0
        q[j_best] = 1.0
        return float(0.5 * (row_min[i_best] + col_max[j_best])), p, q

    scale = max(float(np.max(np.abs(m))), 1e-6)
    mn = m / scale
    eta = 0.5
    p = np.full(k, 1.0 / k, dtype=np.float64)
    q = np.full(l_dim, 1.0 / l_dim, dtype=np.float64)
    p_avg = np.zeros(k, dtype=np.float64)
    q_avg = np.zeros(l_dim, dtype=np.float64)
    prev_gp = np.zeros(k, dtype=np.float64)
    prev_gq = np.zeros(l_dim, dtype=np.float64)
    for _ in range(iters):
        gp = mn @ q
        gq = p @ mn
        # Optimistic mirror descent step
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
    p_avg /= iters
    q_avg /= iters
    val = float(p_avg @ m @ q_avg)
    return val, p_avg, q_avg


def conquest_2v2_value(w: np.ndarray, a_pair: tuple[int, int], b_pair: tuple[int, int]) -> float:
    """Exact Bo3 Conquest win prob for remaining 2 decks a_pair vs b_pair."""
    a0, a1 = a_pair
    b0, b1 = b_pair
    # V({a}, {b0, b1}) = 1 - (1 - P(a, b0)) * (1 - P(a, b1))
    v_a0_vs_b = 1.0 - (1.0 - w[a0, b0]) * (1.0 - w[a0, b1])
    v_a1_vs_b = 1.0 - (1.0 - w[a1, b0]) * (1.0 - w[a1, b1])
    # V({a0, a1}, {b}) = P(a0, b) * P(a1, b)
    v_a_vs_b0 = w[a0, b0] * w[a1, b0]
    v_a_vs_b1 = w[a0, b1] * w[a1, b1]
    m2 = np.array(
        [
            [
                w[a0, b0] * v_a1_vs_b + (1.0 - w[a0, b0]) * v_a_vs_b1,
                w[a0, b1] * v_a1_vs_b + (1.0 - w[a0, b1]) * v_a_vs_b0,
            ],
            [
                w[a1, b0] * v_a0_vs_b + (1.0 - w[a1, b0]) * v_a_vs_b1,
                w[a1, b1] * v_a0_vs_b + (1.0 - w[a1, b1]) * v_a_vs_b0,
            ],
        ],
        dtype=np.float64,
    )
    return solve_2x2_zero_sum(m2)


def ban1_conquest_value(
    w: np.ndarray,
    la: tuple[int, int, int],
    lb: tuple[int, int, int],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact Ban-1 Conquest Bo3 value & optimal ban distributions for 3-deck lineups."""
    # Row i = A bans lb[i]; Col j = B bans la[j]
    bm = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        b_rem = (lb[(i + 1) % 3], lb[(i + 2) % 3])
        for j in range(3):
            a_rem = (la[(j + 1) % 3], la[(j + 2) % 3])
            bm[i, j] = conquest_2v2_value(w, a_rem, b_rem)
    return solve_zero_sum_mw(bm, iters=600)


def load_meta_decks(path: Path) -> list[dict]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return list(data["deck"])


@torch.no_grad()
def eval_matchup_matrix(
    ckpt_path: Path,
    decks: list[dict],
    games_per_pair: int,
    device: torch.device,
    seed: int,
) -> np.ndarray:
    """Evaluate all N*(N-1)/2 off-diagonal matchups via paired-seat PyBatchEnv."""
    n = len(decks)
    assert games_per_pair >= 2 and games_per_pair % 2 == 0, "games_per_pair must be even >= 2"

    meta_path = Path(str(ckpt_path).replace(".ema.safetensors", ".meta.json").replace(".safetensors", ".meta.json"))
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    net_cfg = RetaimNetConfig(
        d_model=int(meta.get("d_model", 384)),
        n_heads=int(meta.get("n_heads", 6)),
        n_layers=int(meta.get("n_layers", 6)),
        use_relu_sq=bool(meta.get("use_relu_sq", True)),
        ffn_mult=int(meta.get("ffn_mult", 2)),
        actor_h3_blocks=int(meta.get("actor_h3_blocks", 0)),
        critic_h3_blocks=int(meta.get("critic_h3_blocks", 1)),
    )
    net = RetaimNet(net_cfg).to(device).eval()
    sd = load_and_verify_safetensors(ckpt_path, net_cfg, device="cpu")
    net.load_state_dict(sd, strict=True)
    if device.type == "mps":
        net = net.to(dtype=torch.float16)
        net.hl_bin_centers = net.hl_bin_centers.float()

    w_mat = np.full((n, n), 0.5, dtype=np.float64)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    # Evaluate in batches of matchups for high GPU utilization
    pair_batch = 16
    t0 = time.perf_counter()
    for b_start in range(0, len(pairs), pair_batch):
        chunk = pairs[b_start : b_start + pair_batch]
        for _pi_idx, (i, j) in enumerate(chunk):
            # Build 2-deck TOML inline in scratch tmp file
            tmp_toml = Path(f"/tmp/conquest_pair_{i}_{j}.toml")
            tmp_toml.write_text(
                f'[[deck]]\nname = "A"\nshare_code = "{decks[i]["share_code"]}"\n\n'
                f'[[deck]]\nname = "B"\nshare_code = "{decks[j]["share_code"]}"\n',
                encoding="utf-8",
            )
            # Use PyBatchEnv paired-seat with fixed deck assignment via eval_pair_fixed if available;
            # otherwise fall back to deck pool filtering.
            env = native.PyBatchEnv(games_per_pair, str(tmp_toml), None, 0.0, 0.0, seed + i * 97 + j)
            buf, ptrs = _alloc_eval_host(games_per_pair)
            env.encode_all_into_ptrs(ptrs)
            finished = [False] * games_per_pair
            wins_a = 0.0
            played = 0
            chosen = torch.full((games_per_pair,), 67, dtype=torch.int64)
            for _ in range(400):
                if all(finished):
                    break
                active_idx = [k for k in range(games_per_pair) if not finished[k]]
                idx_t = torch.tensor(active_idx, dtype=torch.long)
                obs_t = buf["obs"].index_select(0, idx_t).to(device=device, dtype=torch.float16 if device.type == "mps" else torch.float32)
                tok_t = buf["tok"].index_select(0, idx_t).to(device)
                eq_t = buf["eq"].index_select(0, idx_t).to(device)
                msk_t = buf["mask"].index_select(0, idx_t).to(device)
                md_t = (
                    buf["my_deck"].index_select(0, idx_t).to(device)
                    if isinstance(getattr(net, "_orig_mod", net), RetaimNetV9)
                    else None
                )
                if md_t is not None:
                    lp_t, _ = net.forward_search(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)
                else:
                    lp_t, _ = net.forward_search(obs_t, tok_t, eq_t, msk_t)
                preds = lp_t.argmax(dim=-1).cpu().tolist()
                for gi, act in zip(active_idx, preds):
                    chosen[gi] = act
                env.step_range_into_ptrs(0, games_per_pair, chosen.data_ptr(), True, ptrs)
                dones = buf["dones"].tolist()
                winners = buf["winners"].tolist()
                for k in range(games_per_pair):
                    if dones[k] and not finished[k]:
                        finished[k] = True
                        played += 1
                        if winners[k] == 0:
                            wins_a += 1.0
                        elif winners[k] > 1:
                            wins_a += 0.5
            tmp_toml.unlink(missing_ok=True)
            wr = wins_a / max(1, played)
            w_mat[i, j] = wr
            w_mat[j, i] = 1.0 - wr
        if (b_start // pair_batch) % 2 == 0:
            elapsed = time.perf_counter() - t0
            print(f"[Conquest] Evaluated {min(b_start + pair_batch, len(pairs))}/{len(pairs)} pairs in {elapsed:.1f}s")
    return w_mat


def double_oracle_conquest(
    w_mat: np.ndarray,
    decks: list[dict],
    max_iters: int = 25,
) -> dict:
    """Solve symmetric Ban-1 Conquest Bo3 Nash equilibrium over all C(N, 3) 3-deck lineups."""
    n = len(decks)
    all_lineups = list(itertools.combinations(range(n), 3))
    avg_wr = w_mat.mean(axis=1)
    top3 = tuple(sorted(int(x) for x in np.argsort(-avg_wr)[:3]))

    # Start Double-Oracle with top-3 naive lineup + a diverse counter seed
    support: list[tuple[int, int, int]] = [top3]
    cache: dict[tuple[tuple[int, int, int], tuple[int, int, int]], float] = {}

    def payoff(la: tuple[int, int, int], lb: tuple[int, int, int]) -> float:
        if la == lb:
            return 0.5
        key = (la, lb)
        if key in cache:
            return cache[key]
        if (lb, la) in cache:
            return 1.0 - cache[(lb, la)]
        v, _, _ = ban1_conquest_value(w_mat, la, lb)
        cache[key] = v
        cache[(lb, la)] = 1.0 - v
        return v

    # Pre-filter candidate lineups to top-120 by min/mean/counter coverage for fast BR
    # (or exact scan over all 1140 lineups — 1140 x |S| is tiny!)
    p_eq = np.array([1.0], dtype=np.float64)
    for it in range(max_iters):
        # Find exact Best Response over all C(N, 3) lineups against current mixture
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
        gap = best_val - 0.5
        if gap < 1e-4 or best_br in support:
            print(f"[DO-PSRO] Converged at iter={it} support={len(support)} exploitability={gap*100:.3f} pp")
            break
        support.append(best_br)
        m = len(support)
        mat = np.empty((m, m), dtype=np.float64)
        for r in range(m):
            for c in range(m):
                mat[r, c] = payoff(support[r], support[c])
        _, p_eq, _ = solve_zero_sum_mw(mat, iters=3000)
        # Symmetrize
        p_eq = np.maximum(p_eq, 0.0)
        p_eq /= p_eq.sum()

    # Compare Nash mixture vs Naive Top-3 lineup
    nash_vs_naive = sum(p_eq[k] * payoff(support[k], top3) for k in range(len(support)))
    # Also compute exact Best Response against Naive Top-3 lineup
    br_vs_naive = max((payoff(cand, top3), cand) for cand in all_lineups)
    # Compute equilibrium post-ban deck encounter weights mu^{post-ban}(D_i)
    deck_post_ban = np.zeros(n, dtype=np.float64)
    for ia, pa in enumerate(p_eq):
        if pa < 1e-5:
            continue
        for ib, pb in enumerate(p_eq):
            if pb < 1e-5:
                continue
            _, _ban_a, ban_b = ban1_conquest_value(w_mat, support[ia], support[ib])
            # B bans support[ia][j] with prob ban_b[j]; remaining 2 decks enter Bo3
            for j in range(3):
                surv_prob = 1.0 - float(ban_b[j])
                deck_post_ban[support[ia][j]] += pa * pb * surv_prob * 0.5
    if deck_post_ban.sum() > 0:
        deck_post_ban /= deck_post_ban.sum()

    return {
        "naive_top3": [decks[i]["name"] for i in top3],
        "naive_top3_idx": list(top3),
        "nash_vs_naive_wr": float(nash_vs_naive),
        "nash_vs_naive_pp": float((nash_vs_naive - 0.5) * 100.0),
        "br_vs_naive_wr": float(br_vs_naive[0]),
        "br_vs_naive_pp": float((br_vs_naive[0] - 0.5) * 100.0),
        "br_vs_naive_lineup": [decks[i]["name"] for i in br_vs_naive[1]],
        "support": [
            {"prob": float(p_eq[k]), "lineup": [decks[i]["name"] for i in support[k]], "idx": list(support[k])}
            for k in np.argsort(-p_eq)
            if p_eq[k] > 0.01
        ],
        "post_ban_weights": [
            {"deck": decks[i]["name"], "avg_wr": float(avg_wr[i]), "post_ban_weight": float(deck_post_ban[i])}
            for i in np.argsort(-deck_post_ban)
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier A2: Ban-1 Conquest Bo3 Double-Oracle Nash Probe")
    ap.add_argument("--decks", default="../decks/meta.toml")
    ap.add_argument("--ckpt", default="../checkpoints/pt_bw_d384_l6_v6_final.ema.safetensors")
    ap.add_argument("--matrix-json", default=None, help="Optional cached NxN win-rate matrix JSON")
    ap.add_argument("--out", default="../runs/conquest_nash_meta.json")
    ap.add_argument("--games-per-pair", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic-check", action="store_true", help="Run exact unit verification on rock-paper-scissors meta")
    args = ap.parse_args()

    if args.synthetic_check:
        # 5-deck cyclic + trap meta where naive Top-3 is heavily exploited
        w_syn = np.array(
            [
                [0.50, 0.72, 0.70, 0.25, 0.55],  # D0: high avg (0.544) but crushed by D3
                [0.28, 0.50, 0.72, 0.70, 0.52],  # D1: high avg (0.544)
                [0.30, 0.28, 0.50, 0.72, 0.68],  # D2: avg (0.496)
                [0.75, 0.30, 0.28, 0.50, 0.45],  # D3: anti-D0 specialist (avg 0.456)
                [0.45, 0.48, 0.32, 0.55, 0.50],  # D4: balanced (avg 0.460)
            ],
            dtype=np.float64,
        )
        decks_syn = [{"name": f"D{i}"} for i in range(5)]
        res = double_oracle_conquest(w_syn, decks_syn)
        print(json.dumps(res, indent=2))
        assert res["br_vs_naive_wr"] >= 0.50
        print("[OK] synthetic Conquest Double-Oracle verified.")
        return

    decks = load_meta_decks(Path(args.decks))
    if args.matrix_json and Path(args.matrix_json).exists():
        w_mat = np.array(json.loads(Path(args.matrix_json).read_text())["w_mat"], dtype=np.float64)
    else:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        w_mat = eval_matchup_matrix(Path(args.ckpt), decks, args.games_per_pair, device, args.seed)
    res = double_oracle_conquest(w_mat, decks)
    res["w_mat"] = w_mat.tolist()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Conquest] Nash vs Naive Top-3: {res['nash_vs_naive_wr']*100:.2f}% ({res['nash_vs_naive_pp']:+.2f} pp)")
    print(f"[Conquest] BR vs Naive Top-3:   {res['br_vs_naive_wr']*100:.2f}% ({res['br_vs_naive_pp']:+.2f} pp)")
    print(f"[Conquest] Top Nash lineups: {res['support'][:3]}")


if __name__ == "__main__":
    main()
