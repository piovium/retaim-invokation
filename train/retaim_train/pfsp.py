# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stratified 3-tier Reservoir PFSP opponent pool with Exploiter slot and static GPU shadow net."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .model import RetaimNet, RetaimNetConfig, export_safetensors, load_and_verify_safetensors
from .model_v7 import RetaimNetV7, RetaimNetV7Config, export_safetensors_v7, load_and_verify_safetensors_v7
from .model_v9 import (
    _TRAIN_ONLY_EXPORT_PREFIXES,
    RetaimNetV9,
    RetaimNetV9Config,
    export_safetensors_v9,
    load_and_verify_safetensors_v9,
)
from .model_v12 import (
    RetaimNetV12,
    RetaimNetV12Config,
    export_safetensors_v12,
    load_and_verify_safetensors_v12,
)

AnyPfspNet = RetaimNet | RetaimNetV7 | RetaimNetV9 | RetaimNetV12
AnyPfspCfg = RetaimNetConfig | RetaimNetV7Config | RetaimNetV9Config | RetaimNetV12Config

MAX_ACTIVE_PFSP_OPPS = 4
PFSP_ANCHOR_SLOTS = 6
PFSP_RECENT_SLOTS = 6
PFSP_ANCHOR_MILESTONES = (
    100_000_000,
    300_000_000,
    700_000_000,
    1_500_000_000,
    2_500_000_000,
    3_500_000_000,
)


@dataclass
class PfspEntry:
    entry_id: int
    global_steps: int
    cpu_state: dict[str, torch.Tensor]
    ema_wr: float = 0.5
    ema_focus_wr: float = 0.5
    ema_general_wr: float = 0.5
    games: float = 0.0
    focus_games: float = 0.0

    def priority(self) -> float:
        x = max(0.0, min(1.0, 1.0 - self.ema_wr))
        return x * x + 0.015

    def record_outcome(self, learner_score: float, is_focus: bool) -> None:
        g_games = max(0.0, self.games - self.focus_games)
        alpha = 0.05 if self.games >= 20.0 else (1.0 / (self.games + 1.0))
        self.ema_wr = (1.0 - alpha) * self.ema_wr + alpha * learner_score
        self.games += 1.0
        if is_focus:
            f_alpha = 0.05 if self.focus_games >= 20.0 else (1.0 / (self.focus_games + 1.0))
            self.ema_focus_wr = (1.0 - f_alpha) * self.ema_focus_wr + f_alpha * learner_score
            self.focus_games += 1.0
        else:
            g_alpha = 0.05 if g_games >= 20.0 else (1.0 / (g_games + 1.0))
            self.ema_general_wr = (1.0 - g_alpha) * self.ema_general_wr + g_alpha * learner_score

    def record_batch(
        self, n_games: int, score_sum: float, n_focus: int = 0, focus_score_sum: float = 0.0
    ) -> None:
        """Update PFSP EMAs over a full update batch (true EMA once matured, capped at 0.15)."""
        if n_games > 0:
            batch_wr = score_sum / float(n_games)
            if self.games < 20.0:
                w = float(n_games) / (self.games + float(n_games))
            else:
                w = min(0.15, 1.0 - (0.95 ** n_games))
            self.ema_wr = (1.0 - w) * self.ema_wr + w * batch_wr
            self.games += float(n_games)
        if n_focus > 0:
            f_wr = focus_score_sum / float(n_focus)
            if self.focus_games < 20.0:
                fw = float(n_focus) / (self.focus_games + float(n_focus))
            else:
                fw = min(0.15, 1.0 - (0.95 ** n_focus))
            self.ema_focus_wr = (1.0 - fw) * self.ema_focus_wr + fw * f_wr
            self.focus_games += float(n_focus)
        n_gen = max(0, n_games - n_focus)
        if n_gen > 0:
            gen_games = max(0.0, self.games - self.focus_games - float(n_gen))
            g_wr = (score_sum - focus_score_sum) / float(n_gen)
            if gen_games < 20.0:
                gw = float(n_gen) / (gen_games + float(n_gen))
            else:
                gw = min(0.15, 1.0 - (0.95 ** n_gen))
            self.ema_general_wr = (1.0 - gw) * self.ema_general_wr + gw * g_wr

    def to_meta_json(self, tier: str) -> dict[str, Any]:
        return {
            "id": self.entry_id,
            "tier": tier,
            "global_steps": self.global_steps,
            "ema_wr": self.ema_wr,
            "ema_focus_wr": self.ema_focus_wr,
            "ema_general_wr": self.ema_general_wr,
            "games": self.games,
            "focus_games": self.focus_games,
        }


def _snapshot_cpu_state(net: AnyPfspNet, snap_dtype: torch.dtype) -> dict[str, torch.Tensor]:
    if isinstance(net, RetaimNetV9):
        net.refresh_baked_gts_sem_()
    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, p in net.named_parameters():
            if isinstance(net, RetaimNetV9):
                if any(name.startswith(pref) for pref in _TRAIN_ONLY_EXPORT_PREFIXES):
                    continue
            elif name.startswith("critic_opp_hand_"):
                continue
            out[name] = p.detach().to(device="cpu", dtype=snap_dtype, copy=True)
    return out


def copy_state_into_net_(
    target: AnyPfspNet,
    cpu_state: dict[str, torch.Tensor],
    *,
    id_emb_baked: bool = False,
) -> None:
    """Copy a CPU snapshot strictly in-place so CUDA Graphs stay bound to fixed GPU addresses."""
    with torch.no_grad():
        for name, p in target.named_parameters():
            if name in cpu_state:
                p.copy_(cpu_state[name], non_blocking=True)
    if isinstance(target, RetaimNetV9):
        target._id_emb_baked = id_emb_baked


class StratifiedPfspPool:
    def __init__(self, max_total: int = 24, snap_dtype: torch.dtype = torch.float32) -> None:
        self.max_total = max_total
        self.snap_dtype = snap_dtype
        self.anchors: list[PfspEntry] = []
        self.reservoir: list[PfspEntry] = []
        self.recent: list[PfspEntry] = []
        self.total_seen = 0
        self.next_id = 1
        self.next_anchor_milestone = 0
        self.picks_exploiter = 0
        self.picks_priority = 0

    def __len__(self) -> int:
        return len(self.anchors) + len(self.reservoir) + len(self.recent)

    def is_empty(self) -> bool:
        return len(self) == 0

    def _all_entries(self) -> list[PfspEntry]:
        return self.anchors + self.reservoir + self.recent

    def get(self, flat_idx: int) -> PfspEntry:
        a = len(self.anchors)
        if flat_idx < a:
            return self.anchors[flat_idx]
        r = len(self.reservoir)
        if flat_idx < a + r:
            return self.reservoir[flat_idx - a]
        return self.recent[flat_idx - a - r]

    def find_by_id(self, entry_id: int) -> PfspEntry | None:
        for e in self._all_entries():
            if e.entry_id == entry_id:
                return e
        return None

    def tier_win_rates(self) -> tuple[float | None, float | None, float | None]:
        def agg(entries: list[PfspEntry]) -> float | None:
            scored = [e.ema_wr for e in entries if e.games > 0.0]
            return (sum(scored) / len(scored)) if scored else None

        return agg(self.anchors), agg(self.reservoir), agg(self.recent)

    def priority_entropy(self) -> float:
        import math

        weights = [e.priority() for e in self._all_entries()]
        wsum = sum(weights)
        if wsum <= 1e-12 or len(weights) <= 1:
            return 0.0
        return -sum((w / wsum) * math.log(max(w / wsum, 1e-12)) for w in weights)

    def min_wr(self) -> float | None:
        scored = [e.ema_wr for e in self._all_entries() if e.games > 0.0]
        return min(scored) if scored else None

    def total_focus_games(self) -> float:
        return sum(e.focus_games for e in self._all_entries())

    def meta(self) -> dict[str, Any]:
        return {
            "total_seen": self.total_seen,
            "num_anchors": len(self.anchors),
            "num_reservoir": len(self.reservoir),
            "num_recent": len(self.recent),
            "picks_exploiter": self.picks_exploiter,
            "picks_priority": self.picks_priority,
            "priority_entropy": round(self.priority_entropy(), 4),
            "min_wr": self.min_wr(),
            "total_focus_games": self.total_focus_games(),
        }

    def push_snapshot(
        self,
        net: AnyPfspNet,
        global_steps: int,
        total_target_steps: int,
        rng: random.Random,
    ) -> None:
        if self.max_total == 0:
            return
        self.total_seen += 1
        eid = self.next_id
        self.next_id += 1
        anchor_slots = PFSP_ANCHOR_SLOTS if self.max_total >= 24 else min(4, self.max_total)
        anchor_cap = min(anchor_slots, self.max_total)
        recent_cap = min(PFSP_RECENT_SLOTS, max(1, self.max_total - anchor_cap))
        reservoir_cap = max(0, self.max_total - anchor_cap - recent_cap)
        cpu_state = _snapshot_cpu_state(net, self.snap_dtype)

        hit_milestone = (
            self.next_anchor_milestone < len(PFSP_ANCHOR_MILESTONES)
            and global_steps >= PFSP_ANCHOR_MILESTONES[self.next_anchor_milestone]
        )
        smoke_fallback = (
            not self.anchors
            and self.total_seen == 1
            and total_target_steps < PFSP_ANCHOR_MILESTONES[0]
        )
        if len(self.anchors) < anchor_cap and (hit_milestone or smoke_fallback):
            # When resuming older max_total=24 pools (4+14+6=24), trim excess reservoir slots
            # so the new 2.5B/3.5B anchor milestones are not permanently blocked.
            while len(self) >= self.max_total and len(self.reservoir) > reservoir_cap:
                self.reservoir.pop()
            if len(self) < self.max_total:
                if hit_milestone:
                    while (
                        self.next_anchor_milestone < len(PFSP_ANCHOR_MILESTONES)
                        and global_steps >= PFSP_ANCHOR_MILESTONES[self.next_anchor_milestone]
                    ):
                        self.next_anchor_milestone += 1
                self.anchors.append(PfspEntry(eid, global_steps, cpu_state))
                return

        if len(self.recent) >= recent_cap:
            evicted = self.recent.pop(0)
            if reservoir_cap > 0:
                if len(self.reservoir) < reservoir_cap:
                    self.reservoir.append(evicted)
                else:
                    slot = rng.randrange(max(1, self.total_seen))
                    if slot < reservoir_cap:
                        self.reservoir[slot] = evicted
        if len(self) < self.max_total or self.recent:
            self.recent.append(PfspEntry(eid, global_steps, cpu_state))

    def pick_hardest_focus_opponent(self) -> int | None:
        best: tuple[int, float] | None = None
        for i in range(len(self)):
            e = self.get(i)
            if e.focus_games > 0.0 and (best is None or e.ema_focus_wr < best[1]):
                best = (i, e.ema_focus_wr)
        return best[0] if best is not None else None

    def pick_hardest_opponent(self, use_focus: bool) -> int | None:
        if use_focus:
            focus_best = self.pick_hardest_focus_opponent()
            if focus_best is not None:
                return focus_best
        best: tuple[int, float] | None = None
        for i in range(len(self)):
            e = self.get(i)
            if e.games > 0.0 and (best is None or e.ema_wr < best[1]):
                best = (i, e.ema_wr)
        return best[0] if best is not None else None

    def sample_opponent(self, rng: random.Random, exploiter_ratio: float, use_focus: bool) -> int | None:
        total = len(self)
        if total == 0:
            return None
        if exploiter_ratio > 0.0 and rng.random() < exploiter_ratio:
            hardest = self.pick_hardest_opponent(use_focus)
            if hardest is not None:
                self.picks_exploiter += 1
                return hardest
        self.picks_priority += 1
        weights = [self.get(i).priority() for i in range(total)]
        wsum = sum(weights)
        if wsum <= 1e-8:
            return rng.randrange(total)
        u = rng.random() * wsum
        acc = 0.0
        for i, w in enumerate(weights):
            acc += w
            if acc >= u:
                return i
        return total - 1

    def sample_active_opponents(
        self,
        k: int,
        rng: random.Random,
        exploiter_ratio: float = 0.0,
        use_focus: bool = False,
    ) -> list[PfspEntry]:
        """Sample up to `min(k, MAX_ACTIVE_PFSP_OPPS, len(self))` distinct opponents without replacement.

        Preserves the existing PFSP priority rule (`(1 - ema_wr)^2 + 0.015`, with uniform fallback
        when total weight is degenerate) and optional exploiter pick for slot 0.
        """
        total = len(self)
        target_k = min(max(0, int(k)), MAX_ACTIVE_PFSP_OPPS, total)
        if target_k == 0:
            return []

        remaining = list(range(total))
        chosen: list[PfspEntry] = []

        if exploiter_ratio > 0.0 and rng.random() < exploiter_ratio:
            hardest = self.pick_hardest_opponent(use_focus)
            if hardest is not None:
                self.picks_exploiter += 1
                chosen.append(self.get(hardest))
                remaining.remove(hardest)

        while len(chosen) < target_k and remaining:
            self.picks_priority += 1
            weights = [self.get(i).priority() for i in remaining]
            wsum = sum(weights)
            if wsum <= 1e-8:
                pos = rng.randrange(len(remaining))
            else:
                u = rng.random() * wsum
                acc = 0.0
                pos = len(remaining) - 1
                for idx, w in enumerate(weights):
                    acc += w
                    if acc >= u:
                        pos = idx
                        break
            chosen.append(self.get(remaining.pop(pos)))

        return chosen

    def save_to_dir(self, stem: str, cfg: AnyPfspCfg) -> dict[str, Any]:
        pdir = Path(f"{stem}.pfsp")
        if self.is_empty() and not pdir.exists():
            return {
                "total_seen": self.total_seen,
                "next_id": self.next_id,
                "next_anchor_milestone": self.next_anchor_milestone,
                "entries": [],
            }
        pdir.mkdir(parents=True, exist_ok=True)
        keep_files: set[str] = set()
        entries_json: list[dict[str, Any]] = []
        for tier, bucket in (
            ("anchor", self.anchors),
            ("reservoir", self.reservoir),
            ("recent", self.recent),
        ):
            for e in bucket:
                fname = f"{e.entry_id}.safetensors"
                fpath = pdir / fname
                keep_files.add(fname)
                if not fpath.exists():
                    if isinstance(cfg, RetaimNetV12Config):
                        export_safetensors_v12(e.cpu_state, fpath, cfg, dtype=torch.float32)
                    elif isinstance(cfg, RetaimNetV9Config):
                        export_safetensors_v9(e.cpu_state, fpath, cfg, dtype=torch.float32, bake_serving=False)
                    elif isinstance(cfg, RetaimNetV7Config):
                        export_safetensors_v7(e.cpu_state, fpath, cfg, dtype=torch.float32)
                    else:
                        export_safetensors(e.cpu_state, fpath, cfg, dtype=torch.float32)
                entries_json.append(e.to_meta_json(tier))
        for fname in os.listdir(pdir):
            if fname.endswith(".safetensors") and fname not in keep_files:
                try:
                    (pdir / fname).unlink()
                except OSError:
                    pass
        return {
            "total_seen": self.total_seen,
            "next_id": self.next_id,
            "next_anchor_milestone": self.next_anchor_milestone,
            "entries": entries_json,
        }

    def load_from_state(
        self,
        stem: str,
        pfsp_state: dict[str, Any],
        cfg: AnyPfspCfg,
        *,
        allow_legacy_arch: bool = False,
    ) -> int:
        if self.max_total == 0:
            return 0
        pdir = Path(f"{stem}.pfsp")
        self.total_seen = int(pfsp_state.get("total_seen", 0))
        self.next_id = max(1, int(pfsp_state.get("next_id", 1)))
        self.next_anchor_milestone = int(pfsp_state.get("next_anchor_milestone", 0))
        loaded = 0
        max_id = 0
        for item in pfsp_state.get("entries", []):
            eid = int(item["id"])
            max_id = max(max_id, eid)
            fpath = pdir / f"{eid}.safetensors"
            if not fpath.exists():
                continue
            if isinstance(cfg, RetaimNetV12Config):
                raw, _meta = load_and_verify_safetensors_v12(
                    fpath,
                    cfg,
                    device="cpu",
                    dtype=self.snap_dtype,
                )
            elif isinstance(cfg, RetaimNetV9Config):
                raw, _meta = load_and_verify_safetensors_v9(
                    fpath,
                    cfg,
                    device="cpu",
                    dtype=self.snap_dtype,
                    strict_meta=True,
                )
            elif isinstance(cfg, RetaimNetV7Config):
                raw = load_and_verify_safetensors_v7(
                    fpath,
                    cfg,
                    device="cpu",
                    dtype=self.snap_dtype,
                )
            else:
                raw = load_and_verify_safetensors(
                    fpath,
                    cfg,
                    device="cpu",
                    dtype=self.snap_dtype,
                    allow_legacy_arch=allow_legacy_arch,
                )
            cpu_state = raw
            entry = PfspEntry(
                entry_id=eid,
                global_steps=int(item.get("global_steps", 0)),
                cpu_state=cpu_state,
                ema_wr=float(item.get("ema_wr", 0.5)),
                ema_focus_wr=float(item.get("ema_focus_wr", 0.5)),
                ema_general_wr=float(item.get("ema_general_wr", 0.5)),
                games=float(item.get("games", 0.0)),
                focus_games=float(item.get("focus_games", 0.0)),
            )
            tier = item.get("tier", "recent")
            if tier == "anchor":
                self.anchors.append(entry)
            elif tier == "reservoir":
                self.reservoir.append(entry)
            else:
                self.recent.append(entry)
            loaded += 1
        if self.next_id <= max_id:
            self.next_id = max_id + 1
        return loaded


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)
