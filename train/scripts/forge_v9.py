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


def compute_forge_fitness(
    main_wr: float,
    s0_wr: float,
    s1_wr: float,
    mean_round: float,
    *,
    mirror_wr: float | None = None,
    anti_cheese_wr: float | None = None,
    s1_hinge_floor: float = 0.45,
    s1_hinge_weight: float = 0.25,
    mirror_hinge_floor: float = 0.48,
    mirror_hinge_weight: float = 0.15,
    cheese_gap_tol: float = 0.08,
    cheese_weight: float = 0.30,
) -> dict[str, float]:
    """Compute asymmetric Seat-1 / mirror / anti-cheese penalized fitness."""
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
    fitness = main_wr - s1_pen - mir_pen - cheese_pen
    return {
        "fitness": round(fitness, 6),
        "main_wr": round(main_wr, 6),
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
    ) -> None:
        self.net = net.eval()
        self.anti_cheese_net = anti_cheese_net.eval() if anti_cheese_net is not None else None
        self.device = device
        self.amp_dtype = amp_dtype
        self.num_workers = num_workers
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
        }
        if use_dual_anti_cheese and self.anti_cheese_net is not None:
            rb, lb = self._make_callbacks(self.anti_cheese_net)
            kwargs["eval_root_b_fn"] = rb
            kwargs["eval_leaves_b_fn"] = lb
        return native.PyBatchBlindSearch.paired_deck_eval(decks_a, decks_b, ra, la, self.ptrs, **kwargs)


def mutate_package_strict(
    chars: list[int],
    cards: list[int],
    legal_pool: list[int],
    rng: random.Random,
    k_slots: int = 2,
    *,
    max_attempts: int = 32,
) -> tuple[list[int], str] | None:
    """Apply a tournament-strict `k_slots` (`2/4/6/8`) swap preserving playset & singleton rules."""
    if k_slots not in (2, 4, 6, 8):
        raise ValueError(f"k_slots must be one of (2, 4, 6, 8), got {k_slots}")
    if not legal_pool:
        return None
    legend_raw, blessing_raw = native.singleton_card_ids()
    legend_set = set(legend_raw)
    blessing_set = set(blessing_raw)

    for _ in range(max_attempts):
        trial = list(cards)
        drop_idxs = rng.sample(range(len(trial)), min(k_slots, len(trial)))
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
) -> dict[str, Any]:
    """Run two-stage `DSA-ME` (`8x32 -> 16x64`) deck evolution with distinct-trio tracking."""
    rng = random.Random(seed)
    if not seed_decks or not opp_codes:
        raise ValueError("seed_decks and opp_codes must be non-empty")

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
    # `mutate_package_strict` always explores 2/4/6/8-slot swaps even with large seed pools.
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

    swap_choices = (2, 4, 6, 8)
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

    # Stage 1 screening (`8x32`)
    stage1_results: list[dict[str, Any]] = []
    for ci, cand in enumerate(candidates):
        opps = [opp_codes[(ci * 3 + j) % len(opp_codes)] for j in range(stage1_pairs)]
        decks_a = [cand["share_code"]] * stage1_pairs
        res1 = evaluator.evaluate_pairs(
            decks_a,
            opps,
            seed=seed + ci * 101,
            num_worlds=num_worlds,
            sims_per_world=stage1_sims,
            max_lethal_depth=max_lethal_depth,
        )
        m_wr, s0_wr, s1_wr, mr = _summarize_eval(res1)
        ac_wr: float | None = None
        if evaluator.anti_cheese_net is not None:
            res_ac = evaluator.evaluate_pairs(
                decks_a,
                opps,
                seed=seed + 50_000 + ci * 101,
                num_worlds=num_worlds,
                sims_per_world=stage1_sims,
                max_lethal_depth=max_lethal_depth,
                use_dual_anti_cheese=True,
            )
            ac_wr, _, _, _ = _summarize_eval(res_ac)
        fit = compute_forge_fitness(m_wr, s0_wr, s1_wr, mr, anti_cheese_wr=ac_wr)
        stage1_results.append({**cand, "stage1": fit})

    stage1_results.sort(key=lambda r: r["stage1"]["fitness"], reverse=True)

    # Stage 2 finalist evaluation (`16x64`)
    finalists = stage1_results[: min(stage2_top, len(stage1_results))]
    stage2_results: list[dict[str, Any]] = []
    for fi, cand in enumerate(finalists):
        opps = [opp_codes[(fi * 5 + j) % len(opp_codes)] for j in range(stage2_pairs)]
        decks_a = [cand["share_code"]] * stage2_pairs
        res2 = evaluator.evaluate_pairs(
            decks_a,
            opps,
            seed=seed + 100_000 + fi * 131,
            num_worlds=num_worlds,
            sims_per_world=stage2_sims,
            max_lethal_depth=max_lethal_depth,
        )
        m_wr, s0_wr, s1_wr, mr = _summarize_eval(res2)
        ac_wr = None
        if evaluator.anti_cheese_net is not None:
            res_ac2 = evaluator.evaluate_pairs(
                decks_a,
                opps,
                seed=seed + 150_000 + fi * 131,
                num_worlds=num_worlds,
                sims_per_world=stage2_sims,
                max_lethal_depth=max_lethal_depth,
                use_dual_anti_cheese=True,
            )
            ac_wr, _, _, _ = _summarize_eval(res_ac2)
        fit2 = compute_forge_fitness(m_wr, s0_wr, s1_wr, mr, anti_cheese_wr=ac_wr)
        stage2_results.append({**cand, "stage2": fit2})

    stage2_results.sort(key=lambda r: r["stage2"]["fitness"], reverse=True)
    distinct_trios = len({tuple(sorted(c["chars"])) for c in candidates})
    return {
        "distinct_trios": distinct_trios,
        "min_trios_cap": min_trios_cap,
        "num_candidates": len(candidates),
        "anti_cheese_active": evaluator.anti_cheese_net is not None,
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
        amp_dtype=amp_dtype,
        num_workers=args.workers,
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
