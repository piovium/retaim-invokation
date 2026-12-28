# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unified `Exp 11.1 + Exp 11.2` Search Scaling & Value-Swap Harness.

Evaluates two models (`net_a` candidate vs `net_b` baseline, e.g. Arm B vs Arm A)
across:
  - `--grid`: search budget grid (`0,4x2,8x4,16x8` or up to `16x64`) on `meta`,
    `live_meta`, `cold_96`, and `live_meta:6d` (`roll_dice_count=6`) with
    `probe_voi=False`, `max_considered_actions=8`, `c_puct=1.5`. Defaults to pure
    `SoTree` (`--max-lethal-depth 0 --disable-def-guard`) so `S=0 -> S>0` does not
    conflate tree search with lethal DFS or defensive guards; pass
    `--max-lethal-depth 9 --no-disable-def-guard` for guarded production gates.
  - `--self-recovery`: `A(S)` vs `A(0)` and `B(S)` vs `B(0)` per non-zero budget.
  - `--value-swap`: `(A_pi + B_{v,bel})` vs `(B_pi + A_{v,bel})` at non-zero
    `--value-swap-budget` to isolate policy vs value/belief contributions.
  - `--diag-roots`: confound controls (`H(pi_root)`, `delta_H`, `Brier`,
    `10-bin ECE`, `Log-Loss`) sampled from completed greedy `S=0` `paired_eval`
    rollouts (excluding truncated games).
  - Inverse-variance weighted linear regression of `delta_Elo` vs `log2(1 + S)`
    over unsaturated points with overdispersion-adjusted SE.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from retaim_train import _retaim_native as native
from retaim_train.cuda_arena import (
    Z_95,
    EvalNet,
    compute_brier_ece,
    elo_delta_from_score,
    load_eval_net,
    paired_score_ci_95,
)
from retaim_train.eval import _alloc_eval_host, _net_schema_version
from retaim_train.model_v9 import RetaimNetV9, RetaimNetV9Config

REPO_ROOT = Path(__file__).resolve().parents[2]
DECK_POOLS: dict[str, Path] = {
    "meta": REPO_ROOT / "decks" / "meta.toml",
    "live_meta": REPO_ROOT / "decks" / "live_meta.toml",
    "cold_96": REPO_ROOT / "decks" / "cold_96.toml",
    "community": REPO_ROOT / "decks" / "community.toml",
    "classic": REPO_ROOT / "decks" / "classic.toml",
}


def _is_ascii_uint(text: str) -> bool:
    return bool(text) and text.isascii() and text.isdigit()


def parse_pool_spec(spec: str) -> tuple[str, Path, int]:
    """Parse pool spec like `live_meta:6d` -> `(label, path, roll_dice_count)`."""
    raw = spec.strip()
    if ":" in raw:
        name, suffix = raw.split(":", 1)
        if suffix.endswith("d") and _is_ascii_uint(suffix[:-1]):
            dice = int(suffix[:-1])
        else:
            raise ValueError(f"invalid pool modifier in {spec!r} (expected e.g. live_meta:6d)")
    else:
        name, dice = raw, 8
    if not (1 <= dice <= 16):
        raise ValueError(f"roll_dice_count={dice} out of range 1..16 for pool {spec!r}")
    if name in DECK_POOLS:
        path = DECK_POOLS[name]
    else:
        cand = Path(name)
        if not cand.is_file():
            raise ValueError(f"unknown pool {name!r} (not in DECK_POOLS and file not found)")
        path = cand
    return raw, path, dice


def parse_budget_token(token: str) -> tuple[str, int, int, int]:
    """Parse budget string `0` or `WxS` -> `(label, num_worlds, sims_per_world, S)`."""
    tok = token.strip().lower()
    if tok == "0":
        return "0", 1, 0, 0
    if "x" not in tok:
        raise ValueError(f"invalid budget token {token!r} (expected '0' or 'WxS')")
    ws, ss = tok.split("x", 1)
    if not (_is_ascii_uint(ws) and _is_ascii_uint(ss)):
        raise ValueError(f"invalid budget token {token!r} (expected positive integers 'WxS')")
    w, s = int(ws), int(ss)
    if w < 1 or s < 1:
        raise ValueError(f"budget token {token!r} must have W>=1 and S>=1 (or '0')")
    return f"{w}x{s}", w, s, w * s


def load_pool_share_codes(path: Path) -> list[str]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    codes = [str(d["share_code"]) for d in raw.get("deck", []) if d.get("share_code")]
    if not codes:
        raise ValueError(f"no share_code entries in {path}")
    return codes


def build_deck_pairs(codes: list[str], num_pairs: int, seed: int) -> tuple[list[str], list[str]]:
    """Build deterministic shuffled paired-eval `(decks_a, decks_b)`."""
    rng = random.Random(seed)
    pool = list(codes)
    rng.shuffle(pool)
    n = len(pool)
    decks_a: list[str] = []
    decks_b: list[str] = []
    for k in range(num_pairs):
        i = k % n
        if n == 1:
            j = 0
        else:
            offset = 1 + rng.randrange(n - 1)
            j = (i + offset) % n
        decks_a.append(pool[i])
        decks_b.append(pool[j])
    return decks_a, decks_b


def _alloc_search_io(max_batch: int) -> tuple[dict[str, torch.Tensor], native.SearchIoPtrs]:
    bufs = {
        "in_obs": torch.zeros((max_batch, native.ACTOR_OBS_DIM), dtype=torch.float32),
        "in_tok": torch.zeros((max_batch, native.NUM_ENTITY_TOKENS), dtype=torch.int32),
        "in_eq": torch.zeros((max_batch, native.CHAR_EQUIP_SLOTS), dtype=torch.int32),
        "in_mask": torch.zeros((max_batch, native.ACTION_SPACE_SIZE), dtype=torch.float32),
        "in_my_deck": torch.zeros((max_batch, native.MY_DECK_SLOTS), dtype=torch.int32),
        "out_root": torch.zeros((max_batch, native.ROOT_BELIEF_STRIDE), dtype=torch.float32),
        "out_leaves": torch.zeros((max_batch, native.LEAVES_STRIDE), dtype=torch.float32),
        "out_anchor": torch.zeros((max_batch,), dtype=torch.int32),
    }
    ptrs = native.SearchIoPtrs(
        max_batch,
        bufs["in_obs"].data_ptr(),
        bufs["in_tok"].data_ptr(),
        bufs["in_eq"].data_ptr(),
        bufs["in_mask"].data_ptr(),
        bufs["out_root"].data_ptr(),
        bufs["out_leaves"].data_ptr(),
        bufs["out_anchor"].data_ptr(),
        bufs["in_my_deck"].data_ptr(),
    )
    return bufs, ptrs


def _is_v9_model(model: EvalNet) -> bool:
    return isinstance(getattr(model, "_orig_mod", model), RetaimNetV9)


def _forward_root(
    model: EvalNet,
    obs: torch.Tensor,
    tok: torch.Tensor,
    eq: torch.Tensor,
    msk: torch.Tensor,
    md: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kwargs = {"my_deck_ids": md} if _is_v9_model(model) else {}
    if amp_dtype is not None and device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            return model.forward_search_with_belief(obs, tok, eq, msk, **kwargs)
    return model.forward_search_with_belief(obs, tok, eq, msk, **kwargs)


def _forward_leaves(
    model: EvalNet,
    obs: torch.Tensor,
    tok: torch.Tensor,
    eq: torch.Tensor,
    msk: torch.Tensor,
    md: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    kwargs = {"my_deck_ids": md} if _is_v9_model(model) else {}
    if amp_dtype is not None and device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            return model.forward_search(obs, tok, eq, msk, **kwargs)
    return model.forward_search(obs, tok, eq, msk, **kwargs)


def make_mixed_callbacks(
    pi_net: EvalNet,
    val_net: EvalNet,
    device: torch.device,
    bufs: dict[str, torch.Tensor],
    *,
    amp_dtype: torch.dtype | None = None,
):
    """Build `(eval_root, eval_leaves)` taking `lp` from `pi_net` and `(v_pub, bel)` from `val_net`."""
    same = pi_net is val_net
    act_dim = int(native.ACTION_SPACE_SIZE)

    def _eval_root(bsz: int) -> None:
        obs = bufs["in_obs"][:bsz].to(device)
        tok = bufs["in_tok"][:bsz].to(device)
        eq = bufs["in_eq"][:bsz].to(device)
        msk = bufs["in_mask"][:bsz].to(device)
        md = bufs["in_my_deck"][:bsz].to(device)
        with torch.no_grad():
            lp, val, bel = _forward_root(pi_net, obs, tok, eq, msk, md, device, amp_dtype)
            if not same:
                _, val, bel = _forward_root(val_net, obs, tok, eq, msk, md, device, amp_dtype)
        out = bufs["out_root"][:bsz]
        out[:, :act_dim] = lp.float().cpu()
        out[:, act_dim] = val.float().cpu()
        out[:, act_dim + 1 :] = bel.float().cpu()

    def _eval_leaves(bsz: int) -> None:
        obs = bufs["in_obs"][:bsz].to(device)
        tok = bufs["in_tok"][:bsz].to(device)
        eq = bufs["in_eq"][:bsz].to(device)
        msk = bufs["in_mask"][:bsz].to(device)
        md = bufs["in_my_deck"][:bsz].to(device)
        with torch.no_grad():
            lp, val = _forward_leaves(pi_net, obs, tok, eq, msk, md, device, amp_dtype)
            if not same:
                _, val = _forward_leaves(val_net, obs, tok, eq, msk, md, device, amp_dtype)
        out = bufs["out_leaves"][:bsz]
        out[:, :act_dim] = lp.float().cpu()
        out[:, act_dim] = val.float().cpu()

    return _eval_root, _eval_leaves


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta `I_x(a, b)`."""
    max_iter = 200
    eps = 3e-12
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided Student's `t` p-value via regularized incomplete beta (stdlib only)."""
    if df <= 0:
        return 1.0
    if df >= 200:
        return math.erfc(abs(t_stat) / math.sqrt(2.0))
    x = df / (df + t_stat * t_stat)
    return min(1.0, max(0.0, _betainc(0.5 * df, 0.5, x)))


def summarize_paired_result(res: dict[str, Any]) -> dict[str, Any]:
    pair_scores = [float(x) for x in res["pair_scores_a"]]
    n_pairs = len(pair_scores)
    a_wins = int(res["a_wins"])
    b_wins = int(res["b_wins"])
    draws = int(res["draws"])
    total = a_wins + b_wins + draws
    score = (a_wins + 0.5 * draws) / total if total > 0 else 0.5
    ci_lo, ci_hi = paired_score_ci_95(pair_scores)
    elo = elo_delta_from_score(score)
    elo_lo = elo_delta_from_score(ci_lo)
    elo_hi = elo_delta_from_score(ci_hi)
    p_method = "degenerate"
    if n_pairs >= 2:
        mean = sum(pair_scores) / n_pairs
        var = sum((x - mean) ** 2 for x in pair_scores) / (n_pairs - 1)
        if var > 0.0:
            t_stat = (mean - 0.5) / math.sqrt(var / n_pairs)
            p_val = _student_t_two_sided_p(t_stat, n_pairs - 1)
            p_method = "student_t" if (n_pairs - 1) < 200 else "normal"
        else:
            n_eff = sum(1 for x in pair_scores if x != 0.5)
            p_val = min(1.0, 2.0 * (0.5**n_eff)) if n_eff > 0 else 1.0
            p_method = "exact_sign"
    else:
        p_val = 1.0
    return {
        "num_pairs": n_pairs,
        "total_games": total,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "a_s0_wins": int(res["a_s0_wins"]),
        "a_s1_wins": int(res["a_s1_wins"]),
        "a_score": score,
        "paired_score_ci_95": [ci_lo, ci_hi],
        "elo_delta": elo,
        "paired_elo_ci_95": [elo_lo, elo_hi],
        "p_value": p_val,
        "p_method": p_method,
        "mean_round": float(res["mean_round"]),
        "root_eval_calls": int(res["root_eval_calls"]),
        "leaf_eval_calls": int(res["leaf_eval_calls"]),
        "root_eval_items": int(res["root_eval_items"]),
        "leaf_eval_items": int(res["leaf_eval_items"]),
        "elapsed_ms": float(res["elapsed_ms"]),
    }


def weighted_elo_log_slope(
    points: list[tuple[int, float, float, float] | tuple[int, float, float, float, float]],
) -> dict[str, Any]:
    """Inverse-variance WLS fit of `delta_Elo = intercept + slope * log2(1 + S)`.

    Each point is `(S, elo, ci_lo, ci_hi)` or `(S, elo, ci_lo, ci_hi, a_score)`.
    Excludes saturated points (`a_score in {0, 1}`, clamped `±1600`, or `ci_hi <= ci_lo`)
    and applies multiplicative overdispersion adjustment `sqrt(max(1.0, chi2_red))`.
    """
    crn_note = "shared pool_seed across budgets induces positive covariance"
    kept: list[tuple[int, float, float, float]] = []
    n_excluded_saturated = 0
    for pt in points:
        s, elo, lo, hi = pt[0], float(pt[1]), float(pt[2]), float(pt[3])
        a_score = float(pt[4]) if len(pt) >= 5 else None
        is_sat = (
            (hi - lo) <= 1e-3
            or lo <= -1599.0
            or hi >= 1599.0
            or abs(elo) >= 1599.0
            or (a_score is not None and (a_score <= 0.0 or a_score >= 1.0))
        )
        if is_sat:
            n_excluded_saturated += 1
        else:
            kept.append((int(s), elo, lo, hi))
    n = len(kept)
    if n < 2:
        return {
            "n_points": n,
            "n_excluded_saturated": n_excluded_saturated,
            "slope": None,
            "intercept": None,
            "se": None,
            "chi2_red": None,
            "z": None,
            "p_value": None,
            "r2": None,
            "crn_note": crn_note,
        }
    xs = [math.log2(1.0 + max(0, s)) for s, _, _, _ in kept]
    ys = [elo for _, elo, _, _ in kept]
    ws = [1.0 / (max((hi - lo) / (2.0 * Z_95), 1e-3) ** 2) for _, _, lo, hi in kept]
    w_sum = sum(ws)
    x_bar = sum(w * x for w, x in zip(ws, xs)) / w_sum
    y_bar = sum(w * y for w, y in zip(ws, ys)) / w_sum
    sxx = sum(w * (x - x_bar) ** 2 for w, x in zip(ws, xs))
    if sxx <= 1e-12:
        return {
            "n_points": n,
            "n_excluded_saturated": n_excluded_saturated,
            "slope": None,
            "intercept": None,
            "se": None,
            "chi2_red": None,
            "z": None,
            "p_value": None,
            "r2": None,
            "crn_note": crn_note,
        }
    sxy = sum(w * (x - x_bar) * (y - y_bar) for w, x, y in zip(ws, xs, ys))
    slope = sxy / sxx
    intercept = y_bar - slope * x_bar
    ss_tot = sum(w * (y - y_bar) ** 2 for w, y in zip(ws, ys))
    ss_res = sum(w * (y - (intercept + slope * x)) ** 2 for w, x, y in zip(ws, xs, ys))
    chi2_red = (ss_res / (n - 2)) if n > 2 else 1.0
    se_slope = math.sqrt(max(1.0, chi2_red) / sxx)
    z = slope / se_slope
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {
        "n_points": n,
        "n_excluded_saturated": n_excluded_saturated,
        "slope": slope,
        "intercept": intercept,
        "se": se_slope,
        "chi2_red": chi2_red,
        "z": z,
        "p_value": p_val,
        "r2": r2,
        "crn_note": crn_note,
    }


def _policy_entropy(logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    probs = torch.where(mask > 0.5, logp.float().exp(), torch.zeros_like(logp, dtype=torch.float32))
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    safe_logp = torch.where(probs > 0.0, probs.clamp_min(1e-12).log(), torch.zeros_like(probs))
    return -(probs * safe_logp).sum(dim=-1)


def _compute_log_loss(preds: list[float], labels: list[float]) -> float | None:
    if not preds:
        return None
    eps = 1e-6
    total = 0.0
    for p, y in zip(preds, labels):
        pc = min(max(p, eps), 1.0 - eps)
        yc = min(max(y, 0.0), 1.0)
        total += -(yc * math.log(pc) + (1.0 - yc) * math.log(1.0 - pc))
    return total / len(preds)


@torch.no_grad()
def run_diag_roots(
    net_a: EvalNet,
    net_b: EvalNet,
    device: torch.device,
    pool_path: Path,
    roll_dice_count: int,
    *,
    num_roots: int = 512,
    seed: int = 42,
    max_steps: int = 512,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Sample up to `num_roots` decision states from greedy `S=0` `PyBatchEnv.paired_eval`
    rollouts (excluding truncated games) and report root policy entropy (`H(pi)`, `delta_H`)
    and outcome calibration (`Brier`, `ECE`, `Log-Loss`)."""
    sv_a = _net_schema_version(net_a)
    sv_b = _net_schema_version(net_b)
    if sv_a != 9 or sv_b != 9:
        raise ValueError(
            f"paired_deck_eval currently supports schema_version==9 only (got A=v{sv_a}, B=v{sv_b})"
        )
    pdim = int(native.PRIVILEGED_DIM)
    num_games = max(16, min(128, ((max(16, num_roots // 4) + 1) // 2) * 2))
    env = native.PyBatchEnv.paired_eval(num_games, seed, str(pool_path), schema_version=sv_a)
    if roll_dice_count != 8:
        env.set_roll_dice_count(roll_dice_count)
    buf, ptrs = _alloc_eval_host(num_games, priv_dim=pdim)
    env.encode_all_into_ptrs(ptrs)

    finished = [False] * num_games
    winners = [255] * num_games
    # Store tuples: (game_idx, actor, h_a, h_b, p_a, p_b)
    samples: list[tuple[int, int, float, float, float, float]] = []
    rng = random.Random(seed ^ 0x5EED111)
    seen_candidates = 0
    chosen = torch.full((num_games,), 67, dtype=torch.int64)

    for _step in range(max_steps):
        if all(finished):
            break
        active = [i for i in range(num_games) if not finished[i]]
        next_actors = buf["next_actors"].tolist()
        idx_t = torch.tensor(active, dtype=torch.long)
        obs_t = buf["obs"].index_select(0, idx_t).to(device)
        tok_t = buf["tok"].index_select(0, idx_t).to(device)
        eq_t = buf["eq"].index_select(0, idx_t).to(device)
        msk_t = buf["mask"].index_select(0, idx_t).to(device)
        md_t = buf["my_deck"].index_select(0, idx_t).to(device)

        lp_a, val_a = _forward_leaves(net_a, obs_t, tok_t, eq_t, msk_t, md_t, device, amp_dtype)
        lp_b, val_b = _forward_leaves(net_b, obs_t, tok_t, eq_t, msk_t, md_t, device, amp_dtype)
        h_a_list = _policy_entropy(lp_a, msk_t).cpu().tolist()
        h_b_list = _policy_entropy(lp_b, msk_t).cpu().tolist()
        p_a_list = ((val_a.float() + 1.0) * 0.5).clamp(0.0, 1.0).cpu().tolist()
        p_b_list = ((val_b.float() + 1.0) * 0.5).clamp(0.0, 1.0).cpu().tolist()
        masked_lp_a = torch.where(msk_t > 0.5, lp_a, torch.full_like(lp_a, -1e9))
        masked_lp_b = torch.where(msk_t > 0.5, lp_b, torch.full_like(lp_b, -1e9))
        acts_a = masked_lp_a.argmax(dim=-1).cpu().tolist()
        acts_b = masked_lp_b.argmax(dim=-1).cpu().tolist()
        n_legal_list = (msk_t > 0.5).sum(dim=-1).cpu().tolist()

        pred_map: dict[int, int] = {}
        for pos, gi in enumerate(active):
            actor = int(next_actors[gi])
            a_seat = gi % 2
            pred_map[gi] = int(acts_a[pos]) if actor == a_seat else int(acts_b[pos])
            if int(n_legal_list[pos]) >= 2:
                rec = (gi, actor, float(h_a_list[pos]), float(h_b_list[pos]), float(p_a_list[pos]), float(p_b_list[pos]))
                seen_candidates += 1
                if len(samples) < num_roots:
                    samples.append(rec)
                else:
                    j = rng.randrange(seen_candidates)
                    if j < num_roots:
                        samples[j] = rec

        for i in range(num_games):
            chosen[i] = 67 if finished[i] else pred_map.get(i, 67)
        env.step_range_into_ptrs(0, num_games, chosen.data_ptr(), True, ptrs)
        dones = buf["dones"].tolist()
        win_row = buf["winners"].tolist()
        for i in range(num_games):
            if dones[i] and not finished[i]:
                finished[i] = True
                winners[i] = int(win_row[i])

    trunc_games = sum(1 for done in finished if not done)
    preds_a: list[float] = []
    preds_b: list[float] = []
    labels: list[float] = []
    h_a_all: list[float] = []
    h_b_all: list[float] = []
    for gi, actor, ha, hb, pa, pb in samples:
        if not finished[gi]:
            continue
        w = winners[gi]
        if w == actor:
            y = 1.0
        elif w == (actor ^ 1):
            y = 0.0
        else:
            y = 0.5
        preds_a.append(pa)
        preds_b.append(pb)
        labels.append(y)
        h_a_all.append(ha)
        h_b_all.append(hb)

    brier_a, ece_a = compute_brier_ece(preds_a, labels)
    brier_b, ece_b = compute_brier_ece(preds_b, labels)
    mean_ha = sum(h_a_all) / len(h_a_all) if h_a_all else None
    mean_hb = sum(h_b_all) / len(h_b_all) if h_b_all else None
    delta_h = (mean_ha - mean_hb) if (mean_ha is not None and mean_hb is not None) else None
    return {
        "rollout_mode": "greedy_s0_paired_eval",
        "n_roots": len(labels),
        "seen_candidates": seen_candidates,
        "num_games": num_games,
        "trunc_games": trunc_games,
        "h_pi_a": mean_ha,
        "h_pi_b": mean_hb,
        "delta_h_pi": delta_h,
        "brier_a": brier_a,
        "ece_a": ece_a,
        "log_loss_a": _compute_log_loss(preds_a, labels),
        "brier_b": brier_b,
        "ece_b": ece_b,
        "log_loss_b": _compute_log_loss(preds_b, labels),
    }


def _make_smoke_net(seed: int, *, plain_b: bool) -> RetaimNetV9:
    torch.manual_seed(seed)
    cfg = RetaimNetV9Config(
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_mult=2,
        actor_h3_blocks=1,
        critic_h3_blocks=1,
        attn_backend="math",
        use_gts_ir_net=False,
        use_block_attnres=False,
        use_full_bus96=not plain_b,
        use_r0_deck_compiler=not plain_b,
        use_adt_modes=not plain_b,
        use_sheaf_equip=not plain_b,
        use_simple_deck_pool=plain_b,
        use_critic_opp_hand=False,
    )
    net = RetaimNetV9(cfg)
    net.eval()
    return net


def run_exp111(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and args.amp == "bf16") else None

    if args.smoke:
        net_a = _make_smoke_net(101, plain_b=True).to(device)
        net_b = _make_smoke_net(202, plain_b=False).to(device)
        label_a, label_b = "smoke_arm_b", "smoke_arm_a"
        num_pairs = args.pairs if args.pairs is not None else 2
        grid_spec = args.grid if args.grid is not None else "0,2x2"
        pools_spec = args.pools if args.pools is not None else "meta,meta:6d"
        diag_roots = args.diag_roots if args.diag_roots is not None else 16
        vs_budget_spec = args.value_swap_budget if args.value_swap_budget is not None else "2x2"
        num_workers = args.num_workers if args.num_workers is not None else 4
        max_batch = args.max_batch if args.max_batch is not None else 64
    else:
        if not args.ckpt_a or not args.ckpt_b:
            raise ValueError("--ckpt-a and --ckpt-b are required unless --smoke is set")
        attn_backend = "hybrid" if device.type == "cuda" else "math"
        net_a, _ = load_eval_net(args.ckpt_a, device, attn_backend=attn_backend)
        net_b, _ = load_eval_net(args.ckpt_b, device, attn_backend=attn_backend)
        label_a = Path(args.ckpt_a).stem
        label_b = Path(args.ckpt_b).stem
        num_pairs = args.pairs if args.pairs is not None else 64
        grid_spec = args.grid if args.grid is not None else "0,4x2,8x4,16x8"
        pools_spec = args.pools if args.pools is not None else "meta,live_meta,cold_96,live_meta:6d"
        diag_roots = args.diag_roots if args.diag_roots is not None else 512
        vs_budget_spec = args.value_swap_budget if args.value_swap_budget is not None else "8x4"
        num_workers = args.num_workers if args.num_workers is not None else 64
        max_batch = args.max_batch if args.max_batch is not None else 512

    sv_a = _net_schema_version(net_a)
    sv_b = _net_schema_version(net_b)
    if sv_a != 9 or sv_b != 9:
        raise ValueError(
            f"paired_deck_eval currently supports schema_version==9 only (got A=v{sv_a}, B=v{sv_b})"
        )

    vs_label, vs_w, vs_s, vs_total = parse_budget_token(vs_budget_spec)
    if args.value_swap and vs_total == 0:
        raise ValueError("--value-swap-budget must be non-zero")

    grid = [parse_budget_token(t) for t in grid_spec.split(",") if t.strip()]
    pools = [parse_pool_spec(p) for p in pools_spec.split(",") if p.strip()]
    bufs, ptrs = _alloc_search_io(max_batch)

    ra, la = make_mixed_callbacks(net_a, net_a, device, bufs, amp_dtype=amp_dtype)
    rb, lb = make_mixed_callbacks(net_b, net_b, device, bufs, amp_dtype=amp_dtype)

    worker_wm = min(max_batch, max(1, min(num_workers // 2, max_batch // 4)))
    leaf_wm = min(max_batch, max(16, max_batch // 2))
    common_kw: dict[str, Any] = {
        "max_considered_actions": int(args.max_considered_actions),
        "c_puct": float(args.c_puct),
        "max_lethal_depth": int(args.max_lethal_depth),
        "disable_def_guard": bool(args.disable_def_guard),
        "num_workers": int(num_workers),
        "worker_wm": worker_wm,
        "leaf_wm": leaf_wm,
        "coalesce_us": int(args.coalesce_us),
        "probe_voi": False,
        "mps_prior_weight": float(args.mps_prior_weight),
        "mps_prior_path": args.mps_prior_path,
    }

    report: dict[str, Any] = {
        "model_a": label_a,
        "model_b": label_b,
        "device": str(device),
        "amp": args.amp if device.type == "cuda" else "fp32",
        "num_pairs": num_pairs,
        "seed": int(args.seed),
        "probe_voi": False,
        "max_considered_actions": int(args.max_considered_actions),
        "c_puct": float(args.c_puct),
        "max_lethal_depth": int(args.max_lethal_depth),
        "disable_def_guard": bool(args.disable_def_guard),
        "grid_tokens": [g[0] for g in grid],
        "pools": [p[0] for p in pools],
        "grid": {},
        "slopes": {},
        "self_recovery": {},
        "value_swap": {},
        "diag_roots": {},
    }

    for p_idx, (p_label, p_path, dice) in enumerate(pools):
        codes = load_pool_share_codes(p_path)
        pool_seed = int(args.seed + 1009 * (p_idx + 1))
        decks_a, decks_b = build_deck_pairs(codes, num_pairs, pool_seed)

        if args.run_grid:
            report["grid"][p_label] = {}
            slope_pts: list[tuple[int, float, float, float, float]] = []
            for b_label, nw, spw, total_s in grid:
                res = native.PyBatchBlindSearch.paired_deck_eval(
                    decks_a,
                    decks_b,
                    ra,
                    la,
                    ptrs,
                    seed=pool_seed,
                    num_worlds=nw,
                    sims_per_world=spw,
                    eval_root_b_fn=rb,
                    eval_leaves_b_fn=lb,
                    roll_dice_count=dice,
                    **common_kw,
                )
                summary = summarize_paired_result(res)
                summary["budget_S"] = total_s
                summary["num_worlds"] = nw
                summary["sims_per_world"] = spw
                summary["roll_dice_count"] = dice
                report["grid"][p_label][b_label] = summary
                lo, hi = summary["paired_elo_ci_95"]
                slope_pts.append((total_s, summary["elo_delta"], lo, hi, summary["a_score"]))
                print(
                    f"[grid] pool={p_label} budget={b_label} (S={total_s}): "
                    f"Elo={summary['elo_delta']:+.1f} [{lo:+.1f},{hi:+.1f}] "
                    f"p={summary['p_value']:.4f} ({summary['p_method']}) "
                    f"({summary['a_wins']}W-{summary['b_wins']}L-{summary['draws']}D)"
                )
            report["slopes"][p_label] = weighted_elo_log_slope(slope_pts)

        if args.self_recovery:
            sr_out: dict[str, Any] = {}
            for side_name, r_fn, l_fn in (("a", ra, la), ("b", rb, lb)):
                sr_out[side_name] = {}
                for b_label, nw, spw, total_s in grid:
                    if total_s == 0:
                        continue
                    res = native.PyBatchBlindSearch.paired_deck_eval(
                        decks_a,
                        decks_b,
                        r_fn,
                        l_fn,
                        ptrs,
                        seed=pool_seed,
                        num_worlds=nw,
                        sims_per_world=spw,
                        num_worlds_b=1,
                        sims_per_world_b=0,
                        roll_dice_count=dice,
                        **common_kw,
                    )
                    summary = summarize_paired_result(res)
                    summary["budget_S"] = total_s
                    summary["roll_dice_count"] = dice
                    sr_out[side_name][b_label] = summary
                    lo, hi = summary["paired_elo_ci_95"]
                    print(
                        f"[self_recovery:{side_name}] pool={p_label} {b_label} vs 0: "
                        f"Elo={summary['elo_delta']:+.1f} [{lo:+.1f},{hi:+.1f}] "
                        f"p={summary['p_value']:.4f} ({summary['p_method']})"
                    )
            report["self_recovery"][p_label] = sr_out

        if args.value_swap:
            r_ab, l_ab = make_mixed_callbacks(net_a, net_b, device, bufs, amp_dtype=amp_dtype)
            r_ba, l_ba = make_mixed_callbacks(net_b, net_a, device, bufs, amp_dtype=amp_dtype)
            res = native.PyBatchBlindSearch.paired_deck_eval(
                decks_a,
                decks_b,
                r_ab,
                l_ab,
                ptrs,
                seed=pool_seed,
                num_worlds=vs_w,
                sims_per_world=vs_s,
                eval_root_b_fn=r_ba,
                eval_leaves_b_fn=l_ba,
                roll_dice_count=dice,
                **common_kw,
            )
            summary = summarize_paired_result(res)
            summary["budget"] = vs_label
            summary["budget_S"] = vs_total
            summary["comparison"] = "A_pi+B_{v,bel} vs B_pi+A_{v,bel}"
            summary["roll_dice_count"] = dice
            report["value_swap"][p_label] = summary
            lo, hi = summary["paired_elo_ci_95"]
            print(
                f"[value_swap] pool={p_label} budget={vs_label} (A_pi+B_{{v,bel}} vs B_pi+A_{{v,bel}}): "
                f"Elo={summary['elo_delta']:+.1f} [{lo:+.1f},{hi:+.1f}] "
                f"p={summary['p_value']:.4f} ({summary['p_method']})"
            )

        if diag_roots > 0:
            diag = run_diag_roots(
                net_a,
                net_b,
                device,
                p_path,
                dice,
                num_roots=diag_roots,
                seed=pool_seed,
                amp_dtype=amp_dtype,
            )
            report["diag_roots"][p_label] = diag
            print(
                f"[diag_roots] pool={p_label} n={diag['n_roots']} trunc={diag['trunc_games']}: "
                f"H_a={diag['h_pi_a']:.3f} H_b={diag['h_pi_b']:.3f} dH={diag['delta_h_pi']:+.3f} "
                f"Brier={diag['brier_a']:.4f}/{diag['brier_b']:.4f} "
                f"ECE={diag['ece_a']:.4f}/{diag['ece_b']:.4f}"
            )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote report to {out_path}")

    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp 11.1 + 11.2 Search Scaling & Value-Swap Harness")
    p.add_argument("--ckpt-a", type=str, default=None, help="Candidate checkpoint (e.g. Arm B)")
    p.add_argument("--ckpt-b", type=str, default=None, help="Baseline checkpoint (e.g. Arm A)")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--amp", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--pairs", type=int, default=None, help="Paired deals per pool (2*pairs games)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grid", type=str, default=None, help="Comma-separated budgets (default: 0,4x2,8x4,16x8)")
    p.add_argument(
        "--pools",
        type=str,
        default=None,
        help="Comma-separated pools (default: meta,live_meta,cold_96,live_meta:6d)",
    )
    p.add_argument("--run-grid", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--self-recovery", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--value-swap", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--value-swap-budget", type=str, default=None, help="Budget for Value-Swap (default: 8x4)")
    p.add_argument("--diag-roots", type=int, default=None, help="Confound diagnostic roots per pool (default: 512)")
    p.add_argument("--max-considered-actions", type=int, default=8)
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument(
        "--max-lethal-depth",
        type=int,
        default=0,
        help="Lethal DFS max depth (default: 0 for pure SoTree scaling; use 9 for guarded gate)",
    )
    p.add_argument(
        "--disable-def-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable 3-ply defensive opponent-lethal guard (default: True for pure SoTree scaling)",
    )
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--max-batch", type=int, default=None)
    p.add_argument("--coalesce-us", type=int, default=250)
    p.add_argument("--mps-prior-weight", type=float, default=0.0)
    p.add_argument("--mps-prior-path", type=str, default=None)
    p.add_argument("--smoke", action="store_true", help="Run fast CPU smoke with tiny random Arm B/A nets")
    p.add_argument("--out", type=str, default=None, help="Output JSON report path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke:
        if not args.self_recovery:
            args.self_recovery = True
        if not args.value_swap:
            args.value_swap = True
    run_exp111(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
