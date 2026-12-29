# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Wave-2 v12 exploration probe helpers (`12.2a` multi-slot PFSP + SelectCard entropy floor,
and `12.2b` Stage-1 deck de-skew config).

Designed to be imported cleanly by `train.py` with zero behavior change when all parameters are
left at their defaults (`active_opps=1`, `select_ent_floor=0.0`, `deck_temp_alpha=1.0`,
`min_char_card_floor=False`, `cross_slice_sharp_prob=0.0`).

TRAIN_PY_GLUE_NOTES
-------------------
Exact 3-hook integration in `train.py`:
1. After constructing `env` (and before/after `env.configure_v9_curriculum(...)`):
       env.configure_deck_deskew(cfg.deck_temp_alpha, cfg.min_char_card_floor, cfg.cross_slice_sharp_prob)
2. Replace single `active_opp_id` refresh + win/loss tally with `MultiSlotPfspManager`:
       pfsp_mgr = MultiSlotPfspManager(cfg.active_opps, pfsp_envs_total, primary_opp_net=opp_net, net_factory=make_opp_net, switch_every=cfg.pfsp_switch_every)
       active_ids = pfsp_mgr.refresh(pfsp_pool, py_rng, update_idx=upd, start_update=start_update, exploiter_ratio=cfg.exploiter_ratio, use_focus=use_focus)
       pfsp_mgr.record_env_outcomes(pfsp_pool, done_pfsp_envs, done_learner_scores, done_is_focus)
3. Inside `_compute_ppo_loss(...)`, when `select_ent_floor > 0.0`:
       total_loss = total_loss + select_card_entropy_floor_loss(logits, mask, select_ent_floor, target_ent_ratio=select_ent_target_ratio)
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .pfsp import MAX_ACTIVE_PFSP_OPPS, AnyPfspNet, StratifiedPfspPool, copy_state_into_net_

# Matches `crates/retaim-core/src/action.rs` (`IDX_SELECT_BASE = 116`, 5 slots: `116..121`).
IDX_SELECT_BASE = 116
IDX_SELECT_END = 121


@dataclass(frozen=True)
class V12ProbeConfig:
    """Default configuration reproduces baseline training bit-for-bit."""

    active_opps: int = 1
    select_ent_floor: float = 0.0
    select_ent_target_ratio: float = 0.0
    deck_temp_alpha: float = 1.0
    min_char_card_floor: bool = False
    cross_slice_sharp_prob: float = 0.0

    def validate(self) -> None:
        if not (1 <= self.active_opps <= MAX_ACTIVE_PFSP_OPPS):
            raise ValueError(
                f"active_opps={self.active_opps} must be in 1..={MAX_ACTIVE_PFSP_OPPS}"
            )
        if self.select_ent_floor < 0.0:
            raise ValueError(f"select_ent_floor={self.select_ent_floor} must be >= 0.0")
        if not (0.0 <= self.select_ent_target_ratio <= 1.0):
            raise ValueError(
                f"select_ent_target_ratio={self.select_ent_target_ratio} must be in [0.0, 1.0]"
            )
        if self.deck_temp_alpha < 0.0:
            raise ValueError(f"deck_temp_alpha={self.deck_temp_alpha} must be >= 0.0")
        if not (0.0 <= self.cross_slice_sharp_prob <= 1.0):
            raise ValueError(
                f"cross_slice_sharp_prob={self.cross_slice_sharp_prob} must be in [0.0, 1.0]"
            )


def partition_pfsp_slices(pfsp_envs_total: int, num_slots: int) -> list[tuple[int, int]]:
    """Split `[0, pfsp_envs_total)` into up to `num_slots` contiguous non-empty `(start, end)` ranges.

    Distributes `pfsp_envs_total % effective_slots` remainder envs one each to the leading slots so
    every env in `[0, pfsp_envs_total)` belongs to exactly one slice with zero gaps or overlaps.
    """
    if pfsp_envs_total <= 0 or num_slots <= 0:
        return []
    eff_slots = min(pfsp_envs_total, num_slots)
    base, rem = divmod(pfsp_envs_total, eff_slots)
    slices: list[tuple[int, int]] = []
    cursor = 0
    for i in range(eff_slots):
        width = base + (1 if i < rem else 0)
        slices.append((cursor, cursor + width))
        cursor += width
    return slices


@dataclass
class _PfspSlotState:
    slot_idx: int
    entry_id: int | None = None
    env_start: int = 0
    env_end: int = 0
    games_recorded: int = 0
    score_sum: float = 0.0


class MultiSlotPfspManager:
    """Manages `1..=MAX_ACTIVE_PFSP_OPPS` concurrent PFSP shadow-net opponent slots.

    - Reuses `primary_opp_net` for slot 0 so `max_slots=1` adds zero extra VRAM.
    - Lazily instantiates additional shadow nets via `net_factory` only when `active_count > 1`.
    - Tracks contiguous env slices per slot and routes win/loss attribution back to the exact
      `entry_id` occupying each env's slot.
    """

    def __init__(
        self,
        max_slots: int,
        pfsp_envs_total: int,
        *,
        primary_opp_net: AnyPfspNet | None = None,
        net_factory: Callable[[], AnyPfspNet] | None = None,
        switch_every: int = 1,
    ) -> None:
        if not (1 <= max_slots <= MAX_ACTIVE_PFSP_OPPS):
            raise ValueError(
                f"max_slots={max_slots} must be in 1..={MAX_ACTIVE_PFSP_OPPS}"
            )
        if pfsp_envs_total < 0:
            raise ValueError(f"pfsp_envs_total={pfsp_envs_total} must be >= 0")
        self.max_slots = int(max_slots)
        self.pfsp_envs_total = int(pfsp_envs_total)
        self.switch_every = max(1, int(switch_every))
        self._net_factory = net_factory
        self._nets: list[AnyPfspNet | None] = [primary_opp_net]
        self._slots: list[_PfspSlotState] = []

    @property
    def active_count(self) -> int:
        return len(self._slots)

    @property
    def active_entry_ids(self) -> list[int]:
        return [s.entry_id for s in self._slots if s.entry_id is not None]

    @property
    def slot_slices(self) -> list[tuple[int, int]]:
        return [(s.env_start, s.env_end) for s in self._slots]

    def net_for_slot(self, slot_idx: int) -> AnyPfspNet | None:
        if slot_idx < len(self._nets):
            return self._nets[slot_idx]
        return None

    def _ensure_net(self, slot_idx: int) -> AnyPfspNet | None:
        while len(self._nets) <= slot_idx:
            if self._net_factory is None:
                return None
            self._nets.append(self._net_factory())
        if self._nets[slot_idx] is None and self._net_factory is not None:
            self._nets[slot_idx] = self._net_factory()
        return self._nets[slot_idx]

    def refresh(
        self,
        pool: StratifiedPfspPool,
        rng: random.Random,
        *,
        update_idx: int = 0,
        start_update: int = 0,
        exploiter_ratio: float = 0.0,
        use_focus: bool = False,
        force: bool = False,
    ) -> list[int]:
        """Refresh active opponent slots when due (or missing from `pool`) and update env slices."""
        if pool.is_empty() or self.pfsp_envs_total == 0:
            self._slots = []
            return []

        missing = not self._slots or any(
            s.entry_id is None or pool.find_by_id(s.entry_id) is None for s in self._slots
        )
        switch_due = force or missing or ((update_idx - start_update) % self.switch_every == 0)
        if not switch_due:
            return self.active_entry_ids

        target_k = min(self.max_slots, self.pfsp_envs_total)
        entries = pool.sample_active_opponents(
            target_k,
            rng,
            exploiter_ratio=exploiter_ratio,
            use_focus=use_focus,
        )
        slices = partition_pfsp_slices(self.pfsp_envs_total, len(entries))
        new_slots: list[_PfspSlotState] = []
        for slot_idx, (entry, (start, end)) in enumerate(zip(entries, slices)):
            net = self._ensure_net(slot_idx)
            if net is not None:
                copy_state_into_net_(net, entry.cpu_state)
            new_slots.append(
                _PfspSlotState(
                    slot_idx=slot_idx,
                    entry_id=entry.entry_id,
                    env_start=start,
                    env_end=end,
                )
            )
        self._slots = new_slots
        return self.active_entry_ids

    def slot_for_env(self, pfsp_env_idx: int) -> int | None:
        """Map a local PFSP env index (`0 <= pfsp_env_idx < pfsp_envs_total`) to its active slot."""
        for s in self._slots:
            if s.env_start <= pfsp_env_idx < s.env_end:
                return s.slot_idx
        return None

    def entry_id_for_env(self, pfsp_env_idx: int) -> int | None:
        idx = self.slot_for_env(pfsp_env_idx)
        if idx is None:
            return None
        return self._slots[idx].entry_id

    def record_slot_results(
        self,
        pool: StratifiedPfspPool,
        slot_idx: int,
        n_games: int,
        score_sum: float,
        n_focus: int = 0,
        focus_score_sum: float = 0.0,
    ) -> bool:
        """Attribute completed games from `slot_idx` directly to its occupying `PfspEntry`."""
        if n_games <= 0 or not (0 <= slot_idx < len(self._slots)):
            return False
        slot = self._slots[slot_idx]
        if slot.entry_id is None:
            return False
        entry = pool.find_by_id(slot.entry_id)
        if entry is None:
            return False
        entry.record_batch(
            n_games=n_games,
            score_sum=score_sum,
            n_focus=n_focus,
            focus_score_sum=focus_score_sum,
        )
        slot.games_recorded += n_games
        slot.score_sum += score_sum
        return True

    def record_env_outcomes(
        self,
        pool: StratifiedPfspPool,
        pfsp_env_indices: Sequence[int],
        learner_scores: Sequence[float],
        is_focus_flags: Sequence[bool] | None = None,
    ) -> dict[int, int]:
        """Group finished PFSP env outcomes by slot and update each occupant's PFSP EMA once per call."""
        if len(pfsp_env_indices) != len(learner_scores):
            raise ValueError("pfsp_env_indices and learner_scores must have equal length")
        if is_focus_flags is not None and len(is_focus_flags) != len(learner_scores):
            raise ValueError("is_focus_flags and learner_scores must have equal length")

        # slot_idx -> [n_games, score_sum, n_focus, focus_score_sum]
        agg: dict[int, list[Any]] = {}
        for i, (env_idx, score) in enumerate(zip(pfsp_env_indices, learner_scores)):
            s_idx = self.slot_for_env(int(env_idx))
            if s_idx is None:
                continue
            bucket = agg.setdefault(s_idx, [0, 0.0, 0, 0.0])
            sc = float(score)
            bucket[0] += 1
            bucket[1] += sc
            if is_focus_flags is not None and bool(is_focus_flags[i]):
                bucket[2] += 1
                bucket[3] += sc

        updated: dict[int, int] = {}
        for s_idx, (n_g, s_sum, n_f, f_sum) in agg.items():
            eid = self._slots[s_idx].entry_id
            if eid is not None and self.record_slot_results(pool, s_idx, n_g, s_sum, n_f, f_sum):
                updated[eid] = n_g
        return updated

    def run_shadow_infer_by_slice(
        self,
        infer_fn: Callable[[AnyPfspNet, int, int], Any],
    ) -> list[tuple[int, int, Any]]:
        """Invoke `infer_fn(slot_net, env_start, env_end)` once per active contiguous slot.

        Looping over contiguous slices runs at most `k <= 4` small forward passes with zero extra
        stacked-weight VRAM allocation.
        """
        results: list[tuple[int, int, Any]] = []
        for slot in self._slots:
            net = self.net_for_slot(slot.slot_idx)
            if net is None or slot.env_end <= slot.env_start:
                continue
            out = infer_fn(net, slot.env_start, slot.env_end)
            results.append((slot.env_start, slot.env_end, out))
        return results

    def slot_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "slot": s.slot_idx,
                "entry_id": s.entry_id,
                "env_start": s.env_start,
                "env_end": s.env_end,
                "games_recorded": s.games_recorded,
                "mean_score": (s.score_sum / s.games_recorded) if s.games_recorded > 0 else None,
            }
            for s in self._slots
        ]


def select_card_entropy_floor_loss(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    floor_coef: float,
    target_ent_ratio: float = 0.0,
) -> torch.Tensor:
    """Extra entropy regularization strictly on `SelectCard` / `SelectOption` decision rows.

    Applies ONLY to rows where `legal_mask[:, 116:121].sum(-1) > 1`.
    - When `floor_coef == 0.0`: returns a finite scalar zero on `logits.device`/`logits.dtype`.
    - When `target_ent_ratio == 0.0`: returns `-floor_coef * mean_select(H)` (pure entropy bonus).
    - When `target_ent_ratio > 0.0`: returns `floor_coef * mean_select(relu(r * log(k) - H))`
      (hinge floor penalizing entropy deficits below `target_ent_ratio * log(k)`).

    Fully branchless over tensor values (zero graph breaks under `torch.compile`) and safe against
    NaN values/gradients when no `SelectCard` rows appear in a minibatch.
    """
    coef = float(floor_coef)
    if coef == 0.0:
        return logits.new_zeros(())

    sel_logits = logits[:, IDX_SELECT_BASE:IDX_SELECT_END].float()
    sel_mask = legal_mask[:, IDX_SELECT_BASE:IDX_SELECT_END].to(dtype=torch.float32)
    sel_active = sel_mask > 0.5
    sel_count = sel_mask.sum(dim=-1)
    is_select_row = (sel_count > 1.0).to(dtype=torch.float32)

    # Guard rows with zero legal select actions so `log_softmax` never evaluates `-inf - (-inf)`.
    neg_large = sel_logits.new_tensor(-1e9)
    safe_logits = torch.where(sel_active, sel_logits, neg_large)
    has_any = (sel_count > 0.0).unsqueeze(-1)
    safe_logits = torch.where(has_any, safe_logits, torch.zeros_like(safe_logits))

    sel_lp = torch.log_softmax(safe_logits, dim=-1)
    sel_p = torch.where(sel_active, sel_lp.exp(), torch.zeros_like(sel_lp))
    sel_ent = -(sel_p * sel_lp).sum(dim=-1)

    ratio = float(target_ent_ratio)
    if ratio > 0.0:
        target_ent = ratio * torch.log(sel_count.clamp_min(2.0))
        per_row = torch.relu(target_ent - sel_ent) * is_select_row
    else:
        per_row = -sel_ent * is_select_row

    denom = is_select_row.sum().clamp_min(1.0)
    loss = (per_row.sum() / denom) * coef
    return loss.to(dtype=logits.dtype)
