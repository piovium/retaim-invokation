# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""`Forge v9` autonomous deck-building engine (`DSA-ME` + `R0DuelOracleNet` + blind CRN search).

Key components:
- `R0DuelOracleNet`: lightweight dual-seat Bradley-Terry pairwise oracle `(p_s0, p_s1)` for
  cheap pre-screening of candidate decks before expensive blind tree evaluations.
- `compute_forge_fitness`: asymmetric Seat-1 hinge + mirror hinge + optional dual-model
  anti-cheese filter (`--anti-cheese-ckpt`).
- `BlindDeckEvaluator`: wraps `native.PyBatchBlindSearch.paired_deck_eval` with a PyTorch
  `EvalNet` (`v6` / `v7` / `v9`) and optional secondary anti-cheese evaluator.
- `mutate_package_strict`: `2 / 4 / 6 / 8`-slot tournament-strict package swaps verified via
  `native.encode_share_code_strict` and `native.singleton_card_ids`.
- `run_forge_v9`: two-stage `8x32 -> 16x64` evolution loop enforcing distinct-trio diversity
  (`>= 20` trios cap when pool supports it) and rendering CHS Markdown dossiers.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from retaim_train import _retaim_native as native
from retaim_train.cuda_arena import EvalNet, load_eval_net
from retaim_train.model_v9 import RetaimNetV9

if __package__:
    from .deck_forge import load_chs_names, load_decks
else:
    from deck_forge import load_chs_names, load_decks

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class R0DuelOracleNet(nn.Module):
    """Dual-seat `(p_s0, p_s1)` Bradley-Terry deck-vs-deck oracle for fast screening."""

    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),  # [logit_s0, logit_s1] from deck A perspective
        )

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ha = self.enc(feat_a)
        hb = self.enc(feat_b)
        joint = torch.cat((ha, hb, ha - hb, ha * hb), dim=-1)
        logits = self.head(joint)
        return logits[:, 0], logits[:, 1]


def train_r0_duel_oracle(
    oracle: R0DuelOracleNet,
    feat_a: torch.Tensor,
    feat_b: torch.Tensor,
    target_s0: torch.Tensor,
    target_s1: torch.Tensor,
    *,
    epochs: int = 40,
    lr: float = 1e-3,
    batch_size: int = 64,
) -> list[float]:
    """Train `R0DuelOracleNet` with symmetric dual-seat Bradley-Terry BCE loss."""
    opt = torch.optim.AdamW(oracle.parameters(), lr=lr, weight_decay=1e-4)
    n = int(feat_a.shape[0])
    if n == 0:
        return []
    losses: list[float] = []
    oracle.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=feat_a.device)
        ep_loss = 0.0
        steps = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            la0, la1 = oracle(feat_a[idx], feat_b[idx])
            lb0, lb1 = oracle(feat_b[idx], feat_a[idx])
            loss = 0.25 * (
                F.binary_cross_entropy_with_logits(la0, target_s0[idx])
                + F.binary_cross_entropy_with_logits(la1, target_s1[idx])
                + F.binary_cross_entropy_with_logits(lb0, 1.0 - target_s1[idx])
                + F.binary_cross_entropy_with_logits(lb1, 1.0 - target_s0[idx])
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        losses.append(ep_loss / max(1, steps))
    oracle.eval()
    return losses


def compute_sqre_fitness(
    opp_scores: list[float],
    opp_weights: list[float] | None = None,
    *,
    beta: float = 2.0,
) -> float:
    """Stackelberg Quantal-Response Equilibrium (SQRE) win rate against an adapting meta.

    `q_beta(j) ∝ p_j * exp(-beta * w_j)`, `J_SQRE = sum_j q_beta(j) * w_j`.
    Reduces smoothly to meta-weighted average (`beta == 0`) and minimax worst-case (`beta -> inf`).
    """
    if not opp_scores:
        return 0.5
    ws = (
        [max(0.0, float(w)) for w in opp_weights]
        if opp_weights is not None and len(opp_weights) == len(opp_scores)
        else [1.0] * len(opp_scores)
    )
    if sum(ws) <= 0.0:
        ws = [1.0] * len(opp_scores)
    active = [(p, float(s)) for p, s in zip(ws, opp_scores) if p > 0.0]
    if not active:
        return 0.5
    if math.isnan(beta):
        raise ValueError("sqre beta must not be NaN")
    if math.isinf(beta):
        return min(s for _, s in active) if beta > 0.0 else max(s for _, s in active)
    b = max(0.0, float(beta))
    if b == 0.0:
        tot = sum(p for p, _ in active)
        return sum(p * s for p, s in active) / tot
    exps = [-b * s for _, s in active]
    m_exp = max(exps)
    q_unnorm = [p * math.exp(e - m_exp) for (p, _), e in zip(active, exps)]
    q_sum = sum(q_unnorm)
    if q_sum <= 0.0 or not math.isfinite(q_sum):
        return min(s for _, s in active)
    return sum(q * s for q, (_, s) in zip(q_unnorm, active)) / q_sum


def compute_drop_weights(
    card_telemetry: dict[int, list[int]] | None,
) -> dict[int, float]:
    """Convert per-card `[played, tuned, stuck]` counts into soft drop-proposal weights.

    Strictly a soft proposal priority heuristic (never hard-rejects high-burn silver bullets):
    slots that are frequently tuned or left stuck unplayed are tested for replacement first,
    while CRN rollout win rate remains the sole arbiter.
    """
    if not card_telemetry:
        return {}
    out: dict[int, float] = {}
    for cid, vals in card_telemetry.items():
        if not vals or len(vals) < 3:
            continue
        p, t, s = max(0, int(vals[0])), max(0, int(vals[1])), max(0, int(vals[2]))
        actions = p + t
        burn_rate = (t / actions) if actions > 0 else 0.0
        stuck_rate = s / max(1, p + t + s)
        out[int(cid)] = round(1.0 + 2.0 * burn_rate + 1.0 * stuck_rate, 4)
    return out


def select_trio_speed_archive(
    records: list[dict[str, Any]],
    *,
    score_key: str = "stage1",
    max_per_cell: int = 1,
) -> list[dict[str, Any]]:
    """Maintain a `(Trio × Speed-Bin)` diversity archive (`Fast <4R, Mid 4-5R, Slow >5R`).

    Prevents premature convergence to a single tempo archetype so Fast/Mid/Slow shells co-exist
    for Conquest Ban-1 coverage without imposing any hard `mean_round` penalty.
    """
    cells: dict[tuple[tuple[int, int, int], str], list[dict[str, Any]]] = {}
    for rec in records:
        st = rec.get(score_key) or {}
        mr = float(st.get("mean_round", 4.0))
        speed_bin = "fast" if mr < 4.0 else ("mid" if mr <= 5.0 else "slow")
        trio = tuple(sorted(int(c) for c in rec["chars"]))
        assert len(trio) == 3
        cell_key = (trio, speed_bin)
        cells.setdefault(cell_key, []).append(rec)

    kept: list[dict[str, Any]] = []
    for bucket in cells.values():
        bucket.sort(key=lambda r: float((r.get(score_key) or {}).get("fitness", 0.0)), reverse=True)
        kept.extend(bucket[: max(1, max_per_cell)])
    kept.sort(key=lambda r: float((r.get(score_key) or {}).get("fitness", 0.0)), reverse=True)
    return kept


def compute_forge_fitness(
    main_wr: float,
    s0_wr: float,
    s1_wr: float,
    mean_round: float,
    *,
    mirror_wr: float | None = None,
    anti_cheese_wr: float | None = None,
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
    """Compute regime-clean fitness (`SQRE(beta)` when `sqre_beta > 0`, plus Seat-1/anti-cheese hinges)."""
    eff_wr = (
        compute_sqre_fitness(opp_scores, opp_weights, beta=sqre_beta)
        if (sqre_beta > 0.0 and opp_scores)
        else main_wr
    )
    s1_pen = s1_hinge_weight * max(0.0, s1_hinge_floor - s1_wr)
    mir_pen = (
        mirror_hinge_weight * max(0.0, mirror_hinge_floor - mirror_wr)
        if mirror_wr is not None
        else 0.0
    )
    cheese_pen = 0.0
    if anti_cheese_wr is not None:
        gap = max(0.0, (main_wr - anti_cheese_wr) - cheese_gap_tol)
        cheese_pen = cheese_weight * gap
    fitness = eff_wr - s1_pen - mir_pen - cheese_pen
    return {
        "fitness": round(fitness, 6),
        "main_wr": round(main_wr, 6),
        "sqre_wr": round(eff_wr, 6),
        "s0_wr": round(s0_wr, 6),
        "s1_wr": round(s1_wr, 6),
        "mean_round": round(mean_round, 4),
        "s1_penalty": round(s1_pen, 6),
        "mirror_penalty": round(mir_pen, 6),
        "cheese_penalty": round(cheese_pen, 6),
        "anti_cheese_wr": round(anti_cheese_wr, 6) if anti_cheese_wr is not None else -1.0,
    }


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


class BlindDeckEvaluator:
    """Wraps `PyBatchBlindSearch.paired_deck_eval` for single- or dual-model anti-cheese eval."""

    def __init__(
        self,
        net: EvalNet,
        device: torch.device,
        *,
        anti_cheese_net: EvalNet | None = None,
        max_batch: int = 256,
        amp_dtype: torch.dtype | None = None,
        num_workers: int = 4,
        compile_model: bool = False,
        mps_prior_weight: float = 0.0,
        mps_prior_path: str | None = None,
    ) -> None:
        net_eval = net.eval()
        ac_eval = anti_cheese_net.eval() if anti_cheese_net is not None else None
        if compile_model and device.type == "cuda":
            net_eval = torch.compile(net_eval)  # type: ignore[assignment]
            if ac_eval is not None:
                ac_eval = torch.compile(ac_eval)  # type: ignore[assignment]
        self.net = net_eval
        self.anti_cheese_net = ac_eval
        self.device = device
        self.amp_dtype = amp_dtype
        self.num_workers = num_workers
        self.mps_prior_weight = float(mps_prior_weight)
        self.mps_prior_path = mps_prior_path
        self.bufs, self.ptrs = _alloc_search_io(max_batch)

    def _make_callbacks(self, model: EvalNet):
        is_v9 = isinstance(getattr(model, "_orig_mod", model), RetaimNetV9)

        def _eval_root(bsz: int) -> None:
            obs = self.bufs["in_obs"][:bsz].to(self.device)
            tok = self.bufs["in_tok"][:bsz].to(self.device)
            eq = self.bufs["in_eq"][:bsz].to(self.device)
            msk = self.bufs["in_mask"][:bsz].to(self.device)
            kwargs = (
                {"my_deck_ids": self.bufs["in_my_deck"][:bsz].to(self.device)}
                if is_v9
                else {}
            )
            with torch.no_grad():
                if self.amp_dtype is not None and self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                        lp, val, bel = model.forward_search_with_belief(obs, tok, eq, msk, **kwargs)
                else:
                    lp, val, bel = model.forward_search_with_belief(obs, tok, eq, msk, **kwargs)
            out = self.bufs["out_root"][:bsz]
            act_dim = native.ACTION_SPACE_SIZE
            out[:, :act_dim] = lp.float().cpu()
            out[:, act_dim] = val.float().cpu()
            out[:, act_dim + 1 :] = bel.float().cpu()

        def _eval_leaves(bsz: int) -> None:
            obs = self.bufs["in_obs"][:bsz].to(self.device)
            tok = self.bufs["in_tok"][:bsz].to(self.device)
            eq = self.bufs["in_eq"][:bsz].to(self.device)
            msk = self.bufs["in_mask"][:bsz].to(self.device)
            kwargs = (
                {"my_deck_ids": self.bufs["in_my_deck"][:bsz].to(self.device)}
                if is_v9
                else {}
            )
            with torch.no_grad():
                if self.amp_dtype is not None and self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                        lp, val = model.forward_search(obs, tok, eq, msk, **kwargs)
                else:
                    lp, val = model.forward_search(obs, tok, eq, msk, **kwargs)
            out = self.bufs["out_leaves"][:bsz]
            act_dim = native.ACTION_SPACE_SIZE
            out[:, :act_dim] = lp.float().cpu()
            out[:, act_dim] = val.float().cpu()

        return _eval_root, _eval_leaves

    def evaluate_pairs(
        self,
        decks_a: list[str],
        decks_b: list[str],
        *,
        seed: int,
        num_worlds: int = 2,
        sims_per_world: int = 32,
        max_considered_actions: int = 12,
        c_puct: float = 1.5,
        max_lethal_depth: int = 5,
        use_dual_anti_cheese: bool = False,
        collect_telemetry: bool = False,
        crn_group_size: int = 0,
    ) -> dict[str, Any]:
        ra, la = self._make_callbacks(self.net)
        kwargs: dict[str, Any] = {
            "seed": seed,
            "num_worlds": num_worlds,
            "sims_per_world": sims_per_world,
            "max_considered_actions": max_considered_actions,
            "c_puct": c_puct,
            "max_lethal_depth": max_lethal_depth,
            "num_workers": self.num_workers,
            "collect_telemetry": collect_telemetry,
            "crn_group_size": crn_group_size,
            "mps_prior_weight": self.mps_prior_weight,
            "mps_prior_path": self.mps_prior_path,
        }
        if use_dual_anti_cheese and self.anti_cheese_net is not None:
            rb, lb = self._make_callbacks(self.anti_cheese_net)
            kwargs["eval_root_b_fn"] = rb
            kwargs["eval_leaves_b_fn"] = lb
        return native.PyBatchBlindSearch.paired_deck_eval(decks_a, decks_b, ra, la, self.ptrs, **kwargs)

    def evaluate_candidates_batched(
        self,
        cand_codes: list[str],
        opp_codes: list[str],
        *,
        seed: int,
        num_worlds: int = 2,
        sims_per_world: int = 32,
        max_considered_actions: int = 12,
        c_puct: float = 1.5,
        max_lethal_depth: int = 5,
        use_dual_anti_cheese: bool = False,
        collect_telemetry: bool = True,
    ) -> list[dict[str, Any]]:
        """Evaluate ALL candidates against the EXACT same `(opp, seed, seat)` CRN matrix in ONE
        cross-batched `paired_deck_eval` call (5-8x GPU throughput + zero CRN drift)."""
        if not cand_codes or not opp_codes:
            return []
        n_opps = len(opp_codes)
        flat_a: list[str] = []
        flat_b: list[str] = []
        for code in cand_codes:
            flat_a.extend([code] * n_opps)
            flat_b.extend(opp_codes)
        res = self.evaluate_pairs(
            flat_a,
            flat_b,
            seed=seed,
            num_worlds=num_worlds,
            sims_per_world=sims_per_world,
            max_considered_actions=max_considered_actions,
            c_puct=c_puct,
            max_lethal_depth=max_lethal_depth,
            use_dual_anti_cheese=use_dual_anti_cheese,
            collect_telemetry=collect_telemetry,
            crn_group_size=n_opps,
        )
        winners = list(res["game_winners"])
        rounds = list(res["game_rounds"])
        pair_scores = [float(x) for x in res["pair_scores_a"]]
        pair_tel = res.get("pair_card_telemetry") if collect_telemetry else None

        out: list[dict[str, Any]] = []
        for ci in range(len(cand_codes)):
            p0 = ci * n_opps
            p1 = p0 + n_opps
            g0 = 2 * p0
            g1 = 2 * p1
            sub_w = winners[g0:g1]
            sub_r = rounds[g0:g1]
            sub_ps = pair_scores[p0:p1]
            s0_games = sub_w[0::2]
            s1_games = sub_w[1::2]
            s0_wr = sum(1.0 if w == 0 else (0.0 if w == 1 else 0.5) for w in s0_games) / max(1, len(s0_games))
            s1_wr = sum(1.0 if w == 0 else (0.0 if w == 1 else 0.5) for w in s1_games) / max(1, len(s1_games))
            main_wr = sum(sub_ps) / max(1, len(sub_ps))
            mean_r = sum(sub_r) / max(1, len(sub_r))
            agg_tel: dict[int, list[int]] = {}
            if pair_tel is not None:
                for entry in pair_tel[p0:p1]:
                    for oid, vals in entry.items():
                        k = int(oid)
                        acc = agg_tel.setdefault(k, [0, 0, 0])
                        acc[0] += int(vals[0])
                        acc[1] += int(vals[1])
                        acc[2] += int(vals[2])
            out.append(
                {
                    "main_wr": main_wr,
                    "s0_wr": s0_wr,
                    "s1_wr": s1_wr,
                    "mean_round": mean_r,
                    "pair_scores": sub_ps,
                    "card_telemetry": agg_tel,
                }
            )
        return out


def mutate_package_strict(
    chars: list[int],
    cards: list[int],
    legal_pool: list[int],
    rng: random.Random,
    k_slots: int = 2,
    *,
    max_attempts: int = 32,
    drop_weights: dict[int, float] | None = None,
) -> tuple[list[int], str] | None:
    """Apply a tournament-strict `k_slots` (`1/2/4/6/8`) swap preserving playset & singleton rules.

    Supports first-class singletons (`k_slots=1`, including `2->1+1` splits) and soft telemetry-guided
    `drop_weights` (prioritizing frequently tuned/stuck slots while letting CRN rollouts decide).
    """
    if k_slots not in (1, 2, 4, 6, 8):
        raise ValueError(f"k_slots must be one of (1, 2, 4, 6, 8), got {k_slots}")
    if not legal_pool:
        return None
    legend_raw, blessing_raw = native.singleton_card_ids()
    legend_set = set(legend_raw)
    blessing_set = set(blessing_raw)

    for _ in range(max_attempts):
        trial = list(cards)
        n_drop = min(k_slots, len(trial))
        if drop_weights:
            # Weighted without-replacement sampling via Efraimidis-Spirakis keys.
            scored_idxs = []
            for idx, cid in enumerate(trial):
                w = max(1e-3, float(drop_weights.get(int(cid), 1.0)))
                u = max(1e-12, rng.random())
                scored_idxs.append((u ** (1.0 / w), idx))
            scored_idxs.sort(key=lambda x: x[0], reverse=True)
            drop_idxs = [idx for _, idx in scored_idxs[:n_drop]]
        else:
            drop_idxs = rng.sample(range(len(trial)), n_drop)
        counts = Counter(trial)
        for idx in drop_idxs:
            old_c = trial[idx]
            counts[old_c] -= 1
            if counts[old_c] <= 0:
                del counts[old_c]
        has_legend = any(c in legend_set for c in counts)
        has_blessing = any(c in blessing_set for c in counts)
        added_ok = True
        for idx in drop_idxs:
            picked: int | None = None
            for _try in range(24):
                cand = legal_pool[rng.randrange(len(legal_pool))]
                if counts[cand] >= 2:
                    continue
                if cand in legend_set and has_legend:
                    continue
                if cand in blessing_set and has_blessing:
                    continue
                picked = cand
                break
            if picked is None:
                added_ok = False
                break
            trial[idx] = picked
            counts[picked] += 1
            if picked in legend_set:
                has_legend = True
            if picked in blessing_set:
                has_blessing = True
        if not added_ok:
            continue
        trial.sort()
        if trial == sorted(cards):
            continue
        try:
            code = native.encode_share_code_strict(chars, trial)
        except ValueError:
            # Illegal weapon/card combo rejected by tournament-strict share-code encoder
            continue
        return trial, code
    return None


def _summarize_eval(res: dict[str, Any]) -> tuple[float, float, float, float]:
    total = max(1, int(res["a_wins"]) + int(res["b_wins"]) + int(res["draws"]))
    main_wr = (float(res["a_wins"]) + 0.5 * float(res["draws"])) / float(total)
    winners = res.get("game_winners")
    if winners is not None and len(winners) >= 2:
        s0_games = list(winners[0::2])
        s1_games = list(winners[1::2])
        s0_wr = sum(1.0 if w == 0 else (0.0 if w == 1 else 0.5) for w in s0_games) / max(1, len(s0_games))
        s1_wr = sum(1.0 if w == 0 else (0.0 if w == 1 else 0.5) for w in s1_games) / max(1, len(s1_games))
    else:
        n_pairs = max(1, len(res["pair_scores_a"]))
        s0_wr = float(res["a_s0_wins"]) / float(n_pairs)
        s1_wr = float(res["a_s1_wins"]) / float(n_pairs)
    mean_r = float(res["mean_round"])
    return main_wr, s0_wr, s1_wr, mean_r


def run_crn_successive_halving(
    cand_codes: list[str],
    eval_fn: Any,
    *,
    rungs: tuple[int, ...] = (64, 128, 256, 512),
    seed: int = 42,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """CRN-synchronized Successive Halving over shared `(opp, seed)` prefixes per rung.

    `eval_fn(code, num_games, rung_seed)` must return a dict with `win_rate` (and optional
    `_pair_means`). All surviving candidates share the exact same `rung_seed` at each rung to
    minimize paired-difference variance and eliminate fixed-seed Winner's Curse.
    """
    if not cand_codes or not rungs:
        return []
    survivors = list(dict.fromkeys(cand_codes))
    history: dict[str, dict[str, Any]] = {}
    for ri, g_budget in enumerate(rungs):
        r_seed = (seed + 10_007 * (ri + 1)) & 0xFFFF_FFFF
        rung_rows: list[tuple[float, str, dict[str, Any]]] = []
        for code in survivors:
            st = eval_fn(code, int(g_budget), r_seed)
            wr = float(st.get("win_rate", 0.5))
            history[code] = {
                "share_code": code,
                "rung_games": int(g_budget),
                "win_rate": wr,
                "stats": st,
            }
            rung_rows.append((wr, code, st))
        rung_rows.sort(key=lambda x: x[0], reverse=True)
        if ri + 1 < len(rungs):
            keep = max(top_k, math.ceil(len(rung_rows) / 2))
            survivors = [c for _, c, _ in rung_rows[:keep]]
        else:
            survivors = [c for _, c, _ in rung_rows]
    return [history[c] for c in survivors]


def run_forge_v9(
    evaluator: BlindDeckEvaluator,
    seed_decks: list[dict[str, Any]],
    opp_codes: list[str],
    *,
    num_candidates: int = 8,
    stage1_pairs: int = 8,
    stage1_sims: int = 32,
    stage2_top: int = 4,
    stage2_pairs: int = 16,
    stage2_sims: int = 64,
    min_trios_cap: int = 20,
    num_worlds: int = 2,
    max_lethal_depth: int = 5,
    seed: int = 20261225,
    sqre_beta: float = 0.0,
    opp_weights: list[float] | None = None,
    mps_prior_path: str | None = None,
    mps_seed_fraction: float = 0.25,
    collect_telemetry: bool = True,
) -> dict[str, Any]:
    """Run two-stage cross-batched CRN `DSA-ME` (`8x32 -> 16x64`) with trio×speed diversity."""
    rng = random.Random(seed)
    if not seed_decks or not opp_codes:
        raise ValueError("seed_decks and opp_codes must be non-empty")
    if opp_weights is not None and len(opp_weights) != len(opp_codes):
        raise ValueError(
            f"opp_weights length ({len(opp_weights)}) must match opp_codes ({len(opp_codes)})"
        )
    if mps_prior_path and not Path(mps_prior_path).is_file():
        raise FileNotFoundError(f"mps_prior_path not found: {mps_prior_path}")

    # Build shared legal action card pool from seed decks (tournament-strict validated on every swap).
    candidates: list[dict[str, Any]] = []
    legal_union: set[int] = set()
    parsed_seeds: list[tuple[str, list[int], list[int], str]] = []
    for rec in seed_decks:
        code = str(rec["share_code"])
        chars, cards = native.decode_share_code_full(code)
        chars_l = list(chars)
        cards_l = sorted(int(c) for c in cards)
        legal_union.update(cards_l)
        parsed_seeds.append((str(rec.get("name", "seed")), chars_l, cards_l, code))
    legal_pool = sorted(legal_union)

    trio_counts: Counter[tuple[int, int, int]] = Counter()
    seen_codes: set[str] = set()

    # Reserve up to half the candidate budget for unmutated seeds (distinct trios first) so
    # `mutate_package_strict` always explores 1/2/4/6/8-slot swaps even with large seed pools.
    seed_quota = (
        min(len(parsed_seeds), max(1, num_candidates // 2))
        if num_candidates >= 2
        else 1
    )
    deferred_seeds: list[tuple[str, list[int], list[int], str]] = []
    for rec in parsed_seeds:
        if len(candidates) >= seed_quota:
            break
        name, chars_l, cards_l, code = rec
        trio_key = tuple(sorted(chars_l))
        assert len(trio_key) == 3
        if code in seen_codes:
            continue
        if trio_counts[trio_key] > 0:
            deferred_seeds.append(rec)
            continue
        seen_codes.add(code)
        trio_counts[trio_key] += 1
        candidates.append({"name": name, "chars": chars_l, "cards": cards_l, "share_code": code, "swap_k": 0})
    for name, chars_l, cards_l, code in deferred_seeds:
        if len(candidates) >= seed_quota:
            break
        trio_key = tuple(sorted(chars_l))
        assert len(trio_key) == 3
        if code not in seen_codes:
            seen_codes.add(code)
            trio_counts[trio_key] += 1
            candidates.append({"name": name, "chars": chars_l, "cards": cards_l, "share_code": code, "swap_k": 0})

    # Optional RMPS v2 warm-start seeds (strictly capped at <= 25% of candidate budget to avoid
    # human-netdeck monoculture, with Blessing-singleton repair enforced inside `PyMpsPrior`).
    if mps_prior_path and Path(mps_prior_path).is_file() and mps_seed_fraction > 0.0:
        mps_cap = min(
            max(0, num_candidates - len(candidates)),
            int(num_candidates * min(0.25, mps_seed_fraction)),
        )
        if mps_cap > 0 and hasattr(native, "PyMpsPrior"):
            mps = native.PyMpsPrior.load(str(mps_prior_path))
            for mi in range(mps_cap):
                base_name, chars_l, _, _ = parsed_seeds[mi % len(parsed_seeds)]
                sampled = mps.sample_decks(chars_l, 1, (seed + 7001 + mi) & 0xFFFF_FFFF)
                if not sampled:
                    continue
                sc = sampled[0]
                if sc in seen_codes:
                    continue
                _, s_cards = native.decode_share_code_full(sc)
                seen_codes.add(sc)
                trio_key = tuple(sorted(chars_l))
                assert len(trio_key) == 3
                trio_counts[trio_key] += 1
                candidates.append(
                    {
                        "name": f"{base_name}_mps_{len(candidates)}",
                        "chars": chars_l,
                        "cards": sorted(int(c) for c in s_cards),
                        "share_code": sc,
                        "swap_k": 30,
                    }
                )

    swap_choices = (1, 2, 4, 6, 8)
    attempts = 0
    while len(candidates) < num_candidates and attempts < num_candidates * 8:
        attempts += 1
        base_name, chars_l, cards_l, _ = parsed_seeds[rng.randrange(len(parsed_seeds))]
        k_slots = swap_choices[rng.randrange(len(swap_choices))]
        mut = mutate_package_strict(chars_l, cards_l, legal_pool, rng, k_slots=k_slots)
        if mut is None:
            continue
        new_cards, new_code = mut
        if new_code in seen_codes:
            continue
        trio_key = tuple(sorted(chars_l))
        assert len(trio_key) == 3
        seen_codes.add(new_code)
        trio_counts[trio_key] += 1
        candidates.append(
            {
                "name": f"{base_name}_m{k_slots}_{len(candidates)}",
                "chars": chars_l,
                "cards": new_cards,
                "share_code": new_code,
                "swap_k": k_slots,
            }
        )

    # Stage 1 screening — cross-candidate batched with EXACT shared CRN `(opp, seed, seat)` streams!
    stage1_opps = [opp_codes[j % len(opp_codes)] for j in range(stage1_pairs)]
    stage1_w = (
        [opp_weights[j % len(opp_weights)] for j in range(stage1_pairs)]
        if opp_weights
        else None
    )
    cand_codes_1 = [c["share_code"] for c in candidates]
    batch1 = evaluator.evaluate_candidates_batched(
        cand_codes_1,
        stage1_opps,
        seed=(seed + 101) & 0xFFFF_FFFF,
        num_worlds=num_worlds,
        sims_per_world=stage1_sims,
        max_lethal_depth=max_lethal_depth,
        collect_telemetry=collect_telemetry,
    )
    batch1_ac = (
        evaluator.evaluate_candidates_batched(
            cand_codes_1,
            stage1_opps,
            seed=(seed + 50_101) & 0xFFFF_FFFF,
            num_worlds=num_worlds,
            sims_per_world=stage1_sims,
            max_lethal_depth=max_lethal_depth,
            use_dual_anti_cheese=True,
            collect_telemetry=False,
        )
        if evaluator.anti_cheese_net is not None
        else None
    )

    stage1_results: list[dict[str, Any]] = []
    for ci, cand in enumerate(candidates):
        r1 = batch1[ci]
        ac_wr = batch1_ac[ci]["main_wr"] if batch1_ac is not None else None
        fit = compute_forge_fitness(
            r1["main_wr"],
            r1["s0_wr"],
            r1["s1_wr"],
            r1["mean_round"],
            anti_cheese_wr=ac_wr,
            opp_scores=r1["pair_scores"],
            opp_weights=stage1_w,
            sqre_beta=sqre_beta,
        )
        stage1_results.append(
            {
                **cand,
                "stage1": fit,
                "card_telemetry": r1["card_telemetry"],
            }
        )

    stage1_results.sort(key=lambda r: r["stage1"]["fitness"], reverse=True)
    archive = select_trio_speed_archive(stage1_results, score_key="stage1", max_per_cell=1)

    # Seed Stage 2 finalists from the `(Trio × Speed-Bin)` diversity archive first, then backfill
    # any remaining slots up to `stage2_top` from overall `stage1_results`.
    target_top = min(stage2_top, len(stage1_results))
    finalists: list[dict[str, Any]] = []
    seen_fin: set[str] = set()
    for rec in archive:
        if len(finalists) >= target_top:
            break
        sc = str(rec["share_code"])
        if sc not in seen_fin:
            seen_fin.add(sc)
            finalists.append(rec)
    for rec in stage1_results:
        if len(finalists) >= target_top:
            break
        sc = str(rec["share_code"])
        if sc not in seen_fin:
            seen_fin.add(sc)
            finalists.append(rec)

    stage2_opps = [opp_codes[j % len(opp_codes)] for j in range(stage2_pairs)]
    stage2_w = (
        [opp_weights[j % len(opp_weights)] for j in range(stage2_pairs)]
        if opp_weights
        else None
    )
    cand_codes_2 = [c["share_code"] for c in finalists]
    batch2 = evaluator.evaluate_candidates_batched(
        cand_codes_2,
        stage2_opps,
        seed=(seed + 100_131) & 0xFFFF_FFFF,
        num_worlds=num_worlds,
        sims_per_world=stage2_sims,
        max_lethal_depth=max_lethal_depth,
        collect_telemetry=collect_telemetry,
    )
    batch2_ac = (
        evaluator.evaluate_candidates_batched(
            cand_codes_2,
            stage2_opps,
            seed=(seed + 150_131) & 0xFFFF_FFFF,
            num_worlds=num_worlds,
            sims_per_world=stage2_sims,
            max_lethal_depth=max_lethal_depth,
            use_dual_anti_cheese=True,
            collect_telemetry=False,
        )
        if evaluator.anti_cheese_net is not None
        else None
    )

    stage2_results: list[dict[str, Any]] = []
    for fi, cand in enumerate(finalists):
        r2 = batch2[fi]
        ac_wr = batch2_ac[fi]["main_wr"] if batch2_ac is not None else None
        fit2 = compute_forge_fitness(
            r2["main_wr"],
            r2["s0_wr"],
            r2["s1_wr"],
            r2["mean_round"],
            anti_cheese_wr=ac_wr,
            opp_scores=r2["pair_scores"],
            opp_weights=stage2_w,
            sqre_beta=sqre_beta,
        )
        dw = compute_drop_weights(r2["card_telemetry"])
        top_weak = sorted(dw.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        stage2_results.append(
            {
                **cand,
                "stage2": fit2,
                "card_telemetry": r2["card_telemetry"],
                "top_weak_cards": [[cid, w] for cid, w in top_weak],
            }
        )

    stage2_results.sort(key=lambda r: r["stage2"]["fitness"], reverse=True)
    distinct_trios = len({tuple(sorted(c["chars"])) for c in candidates})
    return {
        "distinct_trios": distinct_trios,
        "min_trios_cap": min_trios_cap,
        "num_candidates": len(candidates),
        "anti_cheese_active": evaluator.anti_cheese_net is not None,
        "sqre_beta": sqre_beta,
        "archive_cells": len(archive),
        "stage1_count": len(stage1_results),
        "stage2_results": stage2_results,
    }


def render_forge_v9_dossier(report: dict[str, Any], chs_names: dict[int, str]) -> str:
    """Render concise Chinese Markdown report for `Forge v9` finalists."""
    lines = [
        "# Forge v9 自主构筑报告",
        "",
        f"- 候选数: {report['num_candidates']} | 不同三人组: {report['distinct_trios']} (目标上限 >= {report['min_trios_cap']})",
        f"- 双模型反芝士过滤: {'开启' if report['anti_cheese_active'] else '关闭'}",
        "",
        "| 排名 | 名称 | 阵容 | 适应度 | 胜率 | 先手/后手 | 平均回合 | 换牌槽数 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, rec in enumerate(report["stage2_results"], start=1):
        s2 = rec["stage2"]
        trio = " / ".join(chs_names.get(cid, str(cid)) for cid in rec["chars"])
        lines.append(
            f"| {rank} | {rec['name']} | {trio} | {s2['fitness']:.4f} | "
            f"{s2['main_wr'] * 100:.1f}% | {s2['s0_wr'] * 100:.1f}%/{s2['s1_wr'] * 100:.1f}% | "
            f"{s2['mean_round']:.2f} | {rec['swap_k']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Forge v9 autonomous deck evolution (blind CRN)")
    parser.add_argument("--ckpt", type=str, required=True, help="Primary evaluation checkpoint (.safetensors)")
    parser.add_argument("--anti-cheese-ckpt", type=str, default="", help="Optional secondary checkpoint for dual-model filter")
    parser.add_argument("--decks", type=str, default=str(REPO_ROOT / "decks" / "meta.toml"))
    parser.add_argument("--opps", type=str, default=str(REPO_ROOT / "decks" / "meta.toml"))
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--stage1-pairs", type=int, default=8)
    parser.add_argument("--stage1-sims", type=int, default=32)
    parser.add_argument("--stage2-top", type=int, default=4)
    parser.add_argument("--stage2-pairs", type=int, default=16)
    parser.add_argument("--stage2-sims", type=int, default=64)
    parser.add_argument("--worlds", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-batch", type=int, default=1024)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    parser.add_argument("--sqre-beta", type=float, default=2.0, help="SQRE meta-adaptation beta (0=mean)")
    parser.add_argument("--mps-prior-path", type=str, default="", help="Optional RMPS v2 binary path")
    parser.add_argument("--mps-prior-weight", type=float, default=0.0, help="RMPS prior blend inside blind search")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--md-out", type=str, default="")
    args = parser.parse_args()

    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    net, _ = load_eval_net(args.ckpt, device)
    ac_net = load_eval_net(args.anti_cheese_ckpt, device)[0] if args.anti_cheese_ckpt else None
    evaluator = BlindDeckEvaluator(
        net,
        device,
        anti_cheese_net=ac_net,
        max_batch=args.max_batch,
        amp_dtype=amp_dtype,
        num_workers=args.workers,
        compile_model=args.compile,
        mps_prior_weight=args.mps_prior_weight,
        mps_prior_path=args.mps_prior_path or None,
    )
    seed_decks = load_decks(Path(args.decks))
    opp_codes = [str(d["share_code"]) for d in load_decks(Path(args.opps))]
    report = run_forge_v9(
        evaluator,
        seed_decks,
        opp_codes,
        num_candidates=args.candidates,
        stage1_pairs=args.stage1_pairs,
        stage1_sims=args.stage1_sims,
        stage2_top=args.stage2_top,
        stage2_pairs=args.stage2_pairs,
        stage2_sims=args.stage2_sims,
        num_worlds=args.worlds,
        seed=args.seed,
        sqre_beta=args.sqre_beta,
        mps_prior_path=args.mps_prior_path or None,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_forge_v9_dossier(report, load_chs_names())
    if args.md_out:
        md_p = Path(args.md_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
