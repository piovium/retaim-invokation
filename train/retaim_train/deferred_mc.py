# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross-rollout deferred exact-MC episode buffer for zero-bias `p_win` / `oracle_win` supervision.

Eliminates BOTH:
1. Self-bootstrap inflation on truncated episodes (only exact terminal outcomes `z_mc` are used).
2. `T=128` aggro survivorship bias (long R2..R6 episodes that cross rollout boundaries are buffered
   on CPU RAM and drained with exact terminal outcomes when they finish in later rollouts).
"""

from __future__ import annotations

from collections import deque

import torch


class DeferredMcBuffer:
    """CPU-side ring buffer holding incomplete self-play episode tails across rollouts."""

    def __init__(
        self,
        num_envs: int,
        max_pending_per_env: int = 512,
        max_ready_cap: int = 262_144,
    ) -> None:
        self.num_envs = num_envs
        self.max_pending_per_env = max_pending_per_env
        self.max_ready_cap = max_ready_cap
        self.dropped_pending_steps: int = 0
        self.dropped_ready_steps: int = 0
        self._dropped_pending_call: int = 0
        # Each pending entry is a list of compact CPU chunks:
        # (obs, tok, eq, priv, actor, my_deck, opp_hand, mask_bool, my_pile_bag, opp_played_bag)
        self._pending: list[
            list[
                tuple[
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    torch.Tensor | None,
                ]
            ]
        ] = [[] for _ in range(num_envs)]
        self._pending_lens: list[int] = [0] * num_envs
        self._ready: deque[
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
            ]
        ] = deque()
        self._ready_steps: int = 0

    def _clear_env(self, env_idx: int) -> None:
        self._pending[env_idx].clear()
        self._pending_lens[env_idx] = 0

    def _append_pending(
        self,
        env_idx: int,
        obs_c: torch.Tensor,
        tok_c: torch.Tensor,
        eq_c: torch.Tensor,
        priv_c: torch.Tensor,
        act_c: torch.Tensor,
        md_c: torch.Tensor | None = None,
        oh_c: torch.Tensor | None = None,
        msk_c: torch.Tensor | None = None,
        mpb_c: torch.Tensor | None = None,
        opb_c: torch.Tensor | None = None,
    ) -> None:
        length = int(obs_c.shape[0])
        if length <= 0:
            return
        self._pending[env_idx].append(
            (obs_c, tok_c, eq_c, priv_c, act_c, md_c, oh_c, msk_c, mpb_c, opb_c)
        )
        self._pending_lens[env_idx] += length
        while self._pending_lens[env_idx] > self.max_pending_per_env and self._pending[env_idx]:
            dropped = self._pending[env_idx].pop(0)
            drop_len = int(dropped[0].shape[0])
            self._pending_lens[env_idx] -= drop_len
            self._dropped_pending_call += drop_len
            self.dropped_pending_steps += drop_len

    def ingest_rollout(
        self,
        obs: torch.Tensor,
        tok: torch.Tensor,
        eq: torch.Tensor,
        priv: torch.Tensor,
        actor: torch.Tensor,
        keep_mask: torch.Tensor,
        done: torch.Tensor,
        winner: torch.Tensor,
        valid_env_mask: torch.Tensor | None = None,
        my_deck: torch.Tensor | None = None,
        opp_hand: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        my_pile_bag: torch.Tensor | None = None,
        opp_played_bag: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None, dict[str, int]]:
        """Process one `[T, N, ...]` CPU rollout and return grounded mask + drained MC batch.

        Args:
            keep_mask: `[T, N]` mask of timesteps to count/buffer (`h_sp` for self-play-only
                value loss, or `h_lm` when training value on learner moves across PFSP/frozen-opp).
            valid_env_mask: optional `[T, N]` mask indicating whether an env's terminal outcome
                is valid to resolve pending tails (`h_sp` for self-play-only, or all-ones for
                `h_lm` mode so opponent terminal moves / step-0 moves never drop pending tails).
            my_deck: optional `[T, N, 30]` int32 actor starting deck IDs (`v9`).
            opp_hand: optional `[T, N, 10]` int32 opponent hand IDs (training-only IAAC).

        Returns:
            - `mc_grounded`: `[T, N]` float32 mask (`1.0` iff `t <= last_done[env]` in this rollout).
            - `ready_batch`: dict of `{"obs", "tok", "eq", "priv", "z_mc"}` (plus `"my_deck"` /
              `"opp_hand"` when provided) on CPU, or `None`.
            - `stats`: `{"in_grounded", "deferred_drained", "pending_steps", "ready_steps",
              "dropped_pending_steps", "dropped_ready_steps"}`. (The `dropped_*` fields report
              cap-evicted steps during this `ingest_rollout` call; cumulative totals live on
              `self.dropped_pending_steps` / `self.dropped_ready_steps`.)
        """
        t_steps, n = int(done.shape[0]), int(done.shape[1])
        if n != self.num_envs:
            raise ValueError(f"Expected num_envs={self.num_envs}, got {n}")
        self._dropped_pending_call = 0
        dropped_ready_call = 0
        eff_env_mask = keep_mask if valid_env_mask is None else valid_env_mask

        done_bool = done != 0
        mc_grounded = torch.zeros((t_steps, n), dtype=torch.float32)

        # Group terminal step indices by env cleanly in one pass.
        done_by_env: dict[int, list[int]] = {}
        nz = done_bool.nonzero(as_tuple=False)
        if nz.numel() > 0:
            for t_val, i_val in nz.tolist():
                done_by_env.setdefault(i_val, []).append(t_val)
        for i_val, ts in done_by_env.items():
            ts.sort()
            mc_grounded[: ts[-1] + 1, i_val] = 1.0

        # Resolve pending tails and buffer new unfinished tails matching `keep_mask`.
        for i in range(n):
            ts = done_by_env.get(i)
            if self._pending[i]:
                if ts:
                    first_t = ts[0]
                    if float(eff_env_mask[first_t, i].item()) > 0.5:
                        w = int(winner[first_t, i].item())
                        for p_obs, p_tok, p_eq, p_priv, p_act, p_md, p_oh, p_msk, p_mpb, p_opb in self._pending[i]:
                            if w in (0, 1):
                                z_mc = (p_act == w).to(torch.float32)
                            else:
                                z_mc = torch.full((p_act.shape[0],), 0.5, dtype=torch.float32)
                            self._ready.append(
                                (p_obs, p_tok, p_eq, p_priv, z_mc, p_md, p_oh, p_msk, p_mpb, p_opb)
                            )
                            self._ready_steps += int(p_obs.shape[0])
                        while self._ready_steps > self.max_ready_cap and self._ready:
                            old_chunk = self._ready.popleft()
                            drop_len = int(old_chunk[0].shape[0])
                            self._ready_steps -= drop_len
                            dropped_ready_call += drop_len
                            self.dropped_ready_steps += drop_len
                    self._clear_env(i)
                elif float(eff_env_mask[0, i].item()) <= 0.5:
                    # Switched away from valid value scope before finishing -> drop stale tail.
                    self._clear_env(i)

            tail_start = (ts[-1] + 1) if ts else 0
            if tail_start < t_steps:
                keep_tail = keep_mask[tail_start:t_steps, i] > 0.5
                if bool(keep_tail.all().item()):
                    self._append_pending(
                        i,
                        obs[tail_start:t_steps, i].contiguous().clone(),
                        tok[tail_start:t_steps, i].contiguous().clone(),
                        eq[tail_start:t_steps, i].contiguous().clone(),
                        priv[tail_start:t_steps, i].contiguous().clone(),
                        actor[tail_start:t_steps, i].contiguous().clone(),
                        my_deck[tail_start:t_steps, i].contiguous().clone() if my_deck is not None else None,
                        opp_hand[tail_start:t_steps, i].contiguous().clone() if opp_hand is not None else None,
                        (
                            mask[tail_start:t_steps, i]
                            if mask.dtype == torch.bool
                            else (mask[tail_start:t_steps, i] > 0.5)
                        ).contiguous().clone() if mask is not None else None,
                        my_pile_bag[tail_start:t_steps, i].contiguous().clone()
                        if my_pile_bag is not None
                        else None,
                        opp_played_bag[tail_start:t_steps, i].contiguous().clone()
                        if opp_played_bag is not None
                        else None,
                    )
                elif bool(keep_tail.any().item()):
                    idx_keep = keep_tail.nonzero(as_tuple=False).squeeze(-1) + tail_start
                    self._append_pending(
                        i,
                        obs[idx_keep, i].contiguous().clone(),
                        tok[idx_keep, i].contiguous().clone(),
                        eq[idx_keep, i].contiguous().clone(),
                        priv[idx_keep, i].contiguous().clone(),
                        actor[idx_keep, i].contiguous().clone(),
                        my_deck[idx_keep, i].contiguous().clone() if my_deck is not None else None,
                        opp_hand[idx_keep, i].contiguous().clone() if opp_hand is not None else None,
                        (
                            mask[idx_keep, i]
                            if mask.dtype == torch.bool
                            else (mask[idx_keep, i] > 0.5)
                        ).contiguous().clone() if mask is not None else None,
                        my_pile_bag[idx_keep, i].contiguous().clone()
                        if my_pile_bag is not None
                        else None,
                        opp_played_bag[idx_keep, i].contiguous().clone()
                        if opp_played_bag is not None
                        else None,
                    )

        # Drain up to `T * N` transitions into one flat batch.
        max_drain = t_steps * n
        drained_chunks: list[
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
            ]
        ] = []
        drained_n = 0
        while self._ready and drained_n < max_drain:
            head = self._ready[0]
            h_len = int(head[0].shape[0])
            if drained_n + h_len <= max_drain:
                self._ready.popleft()
                self._ready_steps -= h_len
                drained_chunks.append(head)
                drained_n += h_len
            else:
                take = max_drain - drained_n
                h_obs, h_tok, h_eq, h_priv, h_z, h_md, h_oh, h_msk, h_mpb, h_opb = self._ready.popleft()
                self._ready_steps -= h_len
                drained_chunks.append(
                    (
                        h_obs[:take],
                        h_tok[:take],
                        h_eq[:take],
                        h_priv[:take],
                        h_z[:take],
                        h_md[:take] if h_md is not None else None,
                        h_oh[:take] if h_oh is not None else None,
                        h_msk[:take] if h_msk is not None else None,
                        h_mpb[:take] if h_mpb is not None else None,
                        h_opb[:take] if h_opb is not None else None,
                    )
                )
                self._ready.appendleft(
                    (
                        h_obs[take:],
                        h_tok[take:],
                        h_eq[take:],
                        h_priv[take:],
                        h_z[take:],
                        h_md[take:] if h_md is not None else None,
                        h_oh[take:] if h_oh is not None else None,
                        h_msk[take:] if h_msk is not None else None,
                        h_mpb[take:] if h_mpb is not None else None,
                        h_opb[take:] if h_opb is not None else None,
                    )
                )
                self._ready_steps += h_len - take
                drained_n += take

        ready_batch: dict[str, torch.Tensor] | None = None
        if drained_chunks:
            ready_batch = {
                "obs": torch.cat([c[0] for c in drained_chunks], dim=0),
                "tok": torch.cat([c[1] for c in drained_chunks], dim=0),
                "eq": torch.cat([c[2] for c in drained_chunks], dim=0),
                "priv": torch.cat([c[3] for c in drained_chunks], dim=0),
                "z_mc": torch.cat([c[4] for c in drained_chunks], dim=0),
            }
            if all(c[5] is not None for c in drained_chunks):
                ready_batch["my_deck"] = torch.cat([c[5] for c in drained_chunks if c[5] is not None], dim=0)
            if all(c[6] is not None for c in drained_chunks):
                ready_batch["opp_hand"] = torch.cat([c[6] for c in drained_chunks if c[6] is not None], dim=0)
            if all(c[7] is not None for c in drained_chunks):
                ready_batch["mask"] = torch.cat([c[7] for c in drained_chunks if c[7] is not None], dim=0)
            if all(c[8] is not None for c in drained_chunks):
                ready_batch["my_pile_bag"] = torch.cat([c[8] for c in drained_chunks if c[8] is not None], dim=0)
            if all(c[9] is not None for c in drained_chunks):
                ready_batch["opp_played_bag"] = torch.cat([c[9] for c in drained_chunks if c[9] is not None], dim=0)

        in_grounded = int((mc_grounded * (keep_mask > 0.5).to(torch.float32)).sum().item())
        stats = {
            "in_grounded": in_grounded,
            "deferred_drained": drained_n,
            "pending_steps": sum(self._pending_lens),
            "ready_steps": self._ready_steps,
            "dropped_pending_steps": self._dropped_pending_call,
            "dropped_ready_steps": dropped_ready_call,
        }
        return mc_grounded, ready_batch, stats


class GpuDeferredMcBuffer:
    """GPU-resident vectorized ring buffer for cross-rollout deferred exact-MC value supervision.

    Uses fixed pre-allocated device ring tensors (`[N, P, ...]` pending + `[R, ...]` ready) with
    fully vectorized device-side `done` compaction (zero Python per-env loops, zero `.item()` per
    env). Drops oldest steps per env (pending) and globally FIFO (ready) when capacity is exceeded
    to maximize retained exact-MC history per GiB of VRAM.
    """

    def __init__(
        self,
        num_envs: int,
        max_pending_per_env: int = 256,
        max_ready_cap: int = 262_144,
        device: torch.device | str = "cpu",
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if max_pending_per_env < 1:
            raise ValueError(f"max_pending_per_env must be >= 1, got {max_pending_per_env}")
        if max_ready_cap < 1:
            raise ValueError(f"max_ready_cap must be >= 1, got {max_ready_cap}")
        self.num_envs = int(num_envs)
        self.max_pending_per_env = int(max_pending_per_env)
        self.max_ready_cap = int(max_ready_cap)
        self.device = torch.device(device)

        self._p_len = torch.zeros((self.num_envs,), dtype=torch.int64, device=self.device)
        self._p_head = torch.zeros((self.num_envs,), dtype=torch.int64, device=self.device)
        self._env_arange = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
        self._p_arange = torch.arange(self.max_pending_per_env, dtype=torch.int64, device=self.device)

        self._r_head: int = 0
        self._r_len: int = 0

        self._dropped_pending_dev = torch.zeros((), dtype=torch.int64, device=self.device)
        self._dropped_ready_dev = torch.zeros((), dtype=torch.int64, device=self.device)
        self._dropped_pending_total: int = 0
        self._dropped_ready_total: int = 0

        self._allocated: bool = False
        self._p_obs: torch.Tensor | None = None
        self._p_tok: torch.Tensor | None = None
        self._p_eq: torch.Tensor | None = None
        self._p_priv: torch.Tensor | None = None
        self._p_act: torch.Tensor | None = None
        self._p_md: torch.Tensor | None = None
        self._p_oh: torch.Tensor | None = None
        self._p_mask: torch.Tensor | None = None
        self._p_mpb: torch.Tensor | None = None
        self._p_opb: torch.Tensor | None = None

        self._r_obs: torch.Tensor | None = None
        self._r_tok: torch.Tensor | None = None
        self._r_eq: torch.Tensor | None = None
        self._r_priv: torch.Tensor | None = None
        self._r_z: torch.Tensor | None = None
        self._r_md: torch.Tensor | None = None
        self._r_oh: torch.Tensor | None = None
        self._r_mask: torch.Tensor | None = None
        self._r_mpb: torch.Tensor | None = None
        self._r_opb: torch.Tensor | None = None

    @property
    def dropped_pending_steps(self) -> int:
        return self._dropped_pending_total

    @property
    def dropped_ready_steps(self) -> int:
        return self._dropped_ready_total

    def _ensure_allocated(
        self,
        obs: torch.Tensor,
        tok: torch.Tensor,
        eq: torch.Tensor,
        priv: torch.Tensor,
        actor: torch.Tensor,
        my_deck: torch.Tensor | None,
        opp_hand: torch.Tensor | None,
        mask: torch.Tensor | None,
        my_pile_bag: torch.Tensor | None = None,
        opp_played_bag: torch.Tensor | None = None,
    ) -> None:
        if self._allocated:
            return
        n = self.num_envs
        p = self.max_pending_per_env
        r = self.max_ready_cap
        dev = self.device

        self._p_obs = torch.empty((n, p, *obs.shape[2:]), dtype=obs.dtype, device=dev)
        self._p_tok = torch.empty((n, p, *tok.shape[2:]), dtype=tok.dtype, device=dev)
        self._p_eq = torch.empty((n, p, *eq.shape[2:]), dtype=eq.dtype, device=dev)
        self._p_priv = torch.empty((n, p, *priv.shape[2:]), dtype=priv.dtype, device=dev)
        self._p_act = torch.empty((n, p), dtype=actor.dtype, device=dev)
        self._p_md = (
            torch.empty((n, p, *my_deck.shape[2:]), dtype=my_deck.dtype, device=dev)
            if my_deck is not None
            else None
        )
        self._p_oh = (
            torch.empty((n, p, *opp_hand.shape[2:]), dtype=opp_hand.dtype, device=dev)
            if opp_hand is not None
            else None
        )
        self._p_mask = (
            torch.empty((n, p, *mask.shape[2:]), dtype=torch.bool, device=dev)
            if mask is not None
            else None
        )
        self._p_mpb = (
            torch.empty((n, p, *my_pile_bag.shape[2:]), dtype=my_pile_bag.dtype, device=dev)
            if my_pile_bag is not None
            else None
        )
        self._p_opb = (
            torch.empty((n, p, *opp_played_bag.shape[2:]), dtype=opp_played_bag.dtype, device=dev)
            if opp_played_bag is not None
            else None
        )

        self._r_obs = torch.empty((r, *obs.shape[2:]), dtype=obs.dtype, device=dev)
        self._r_tok = torch.empty((r, *tok.shape[2:]), dtype=tok.dtype, device=dev)
        self._r_eq = torch.empty((r, *eq.shape[2:]), dtype=eq.dtype, device=dev)
        self._r_priv = torch.empty((r, *priv.shape[2:]), dtype=priv.dtype, device=dev)
        self._r_z = torch.empty((r,), dtype=torch.float32, device=dev)
        self._r_md = (
            torch.empty((r, *my_deck.shape[2:]), dtype=my_deck.dtype, device=dev)
            if my_deck is not None
            else None
        )
        self._r_oh = (
            torch.empty((r, *opp_hand.shape[2:]), dtype=opp_hand.dtype, device=dev)
            if opp_hand is not None
            else None
        )
        self._r_mask = (
            torch.empty((r, *mask.shape[2:]), dtype=torch.bool, device=dev)
            if mask is not None
            else None
        )
        self._r_mpb = (
            torch.empty((r, *my_pile_bag.shape[2:]), dtype=my_pile_bag.dtype, device=dev)
            if my_pile_bag is not None
            else None
        )
        self._r_opb = (
            torch.empty((r, *opp_played_bag.shape[2:]), dtype=opp_played_bag.dtype, device=dev)
            if opp_played_bag is not None
            else None
        )
        self._allocated = True

    def _to_dev(self, t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        if t.device == self.device:
            return t
        return t.to(self.device, non_blocking=self.device.type == "cuda")

    def _push_ready(
        self,
        r_obs: torch.Tensor,
        r_tok: torch.Tensor,
        r_eq: torch.Tensor,
        r_priv: torch.Tensor,
        r_z: torch.Tensor,
        r_md: torch.Tensor | None,
        r_oh: torch.Tensor | None,
        r_mask: torch.Tensor | None,
        r_mpb: torch.Tensor | None = None,
        r_opb: torch.Tensor | None = None,
    ) -> int:
        m = int(r_obs.shape[0])
        if m <= 0:
            return 0
        assert (
            self._r_obs is not None
            and self._r_tok is not None
            and self._r_eq is not None
            and self._r_priv is not None
            and self._r_z is not None
        )
        cap = self.max_ready_cap
        dropped = 0
        if m >= cap:
            # Keep only the newest `cap` transitions; evict everything older.
            dropped = self._r_len + (m - cap)
            start_src = m - cap
            self._r_obs.copy_(r_obs[start_src:])
            self._r_tok.copy_(r_tok[start_src:])
            self._r_eq.copy_(r_eq[start_src:])
            self._r_priv.copy_(r_priv[start_src:])
            self._r_z.copy_(r_z[start_src:])
            if self._r_md is not None and r_md is not None:
                self._r_md.copy_(r_md[start_src:])
            if self._r_oh is not None and r_oh is not None:
                self._r_oh.copy_(r_oh[start_src:])
            if self._r_mask is not None and r_mask is not None:
                self._r_mask.copy_(r_mask[start_src:])
            if self._r_mpb is not None and r_mpb is not None:
                self._r_mpb.copy_(r_mpb[start_src:])
            if self._r_opb is not None and r_opb is not None:
                self._r_opb.copy_(r_opb[start_src:])
            self._r_head = 0
            self._r_len = cap
            return dropped

        overflow = (self._r_len + m) - cap
        if overflow > 0:
            self._r_head = (self._r_head + overflow) % cap
            self._r_len -= overflow
            dropped = overflow

        write_start = (self._r_head + self._r_len) % cap
        first = min(m, cap - write_start)
        second = m - first
        sl1 = slice(write_start, write_start + first)
        self._r_obs[sl1].copy_(r_obs[:first])
        self._r_tok[sl1].copy_(r_tok[:first])
        self._r_eq[sl1].copy_(r_eq[:first])
        self._r_priv[sl1].copy_(r_priv[:first])
        self._r_z[sl1].copy_(r_z[:first])
        if self._r_md is not None and r_md is not None:
            self._r_md[sl1].copy_(r_md[:first])
        if self._r_oh is not None and r_oh is not None:
            self._r_oh[sl1].copy_(r_oh[:first])
        if self._r_mask is not None and r_mask is not None:
            self._r_mask[sl1].copy_(r_mask[:first])
        if self._r_mpb is not None and r_mpb is not None:
            self._r_mpb[sl1].copy_(r_mpb[:first])
        if self._r_opb is not None and r_opb is not None:
            self._r_opb[sl1].copy_(r_opb[:first])
        if second > 0:
            sl2 = slice(0, second)
            self._r_obs[sl2].copy_(r_obs[first:])
            self._r_tok[sl2].copy_(r_tok[first:])
            self._r_eq[sl2].copy_(r_eq[first:])
            self._r_priv[sl2].copy_(r_priv[first:])
            self._r_z[sl2].copy_(r_z[first:])
            if self._r_md is not None and r_md is not None:
                self._r_md[sl2].copy_(r_md[first:])
            if self._r_oh is not None and r_oh is not None:
                self._r_oh[sl2].copy_(r_oh[first:])
            if self._r_mask is not None and r_mask is not None:
                self._r_mask[sl2].copy_(r_mask[first:])
            if self._r_mpb is not None and r_mpb is not None:
                self._r_mpb[sl2].copy_(r_mpb[first:])
            if self._r_opb is not None and r_opb is not None:
                self._r_opb[sl2].copy_(r_opb[first:])
        self._r_len += m
        return dropped

    @torch.no_grad()
    def ingest_rollout(
        self,
        obs: torch.Tensor,
        tok: torch.Tensor,
        eq: torch.Tensor,
        priv: torch.Tensor,
        actor: torch.Tensor,
        keep_mask: torch.Tensor,
        done: torch.Tensor,
        winner: torch.Tensor,
        valid_env_mask: torch.Tensor | None = None,
        my_deck: torch.Tensor | None = None,
        opp_hand: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        my_pile_bag: torch.Tensor | None = None,
        opp_played_bag: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None, dict[str, int]]:
        """Vectorized device-side ingest matching `DeferredMcBuffer` API.

        Returns `(mc_grounded, ready_batch, stats)` with `mc_grounded` and `ready_batch`
        resident on `self.device` (zero CPU staging, zero H2D re-upload).
        """
        t_steps, n = int(done.shape[0]), int(done.shape[1])
        if n != self.num_envs:
            raise ValueError(f"Expected num_envs={self.num_envs}, got {n}")
        dev = self.device
        p_cap = self.max_pending_per_env

        obs_d = self._to_dev(obs)
        tok_d = self._to_dev(tok)
        eq_d = self._to_dev(eq)
        priv_d = self._to_dev(priv)
        actor_d = self._to_dev(actor)
        keep_d = self._to_dev(keep_mask)
        done_d = self._to_dev(done)
        winner_d = self._to_dev(winner)
        valid_d = self._to_dev(valid_env_mask) if valid_env_mask is not None else None
        md_d = self._to_dev(my_deck)
        oh_d = self._to_dev(opp_hand)
        mask_raw = self._to_dev(mask)
        mask_d = (
            (mask_raw if mask_raw.dtype == torch.bool else (mask_raw > 0.5))
            if mask_raw is not None
            else None
        )
        mpb_d = self._to_dev(my_pile_bag)
        opb_d = self._to_dev(opp_played_bag)
        assert (
            obs_d is not None
            and tok_d is not None
            and eq_d is not None
            and priv_d is not None
            and actor_d is not None
            and keep_d is not None
            and done_d is not None
            and winner_d is not None
        )

        self._ensure_allocated(obs_d, tok_d, eq_d, priv_d, actor_d, md_d, oh_d, mask_d, mpb_d, opb_d)
        assert (
            self._p_obs is not None
            and self._p_tok is not None
            and self._p_eq is not None
            and self._p_priv is not None
            and self._p_act is not None
            and self._r_obs is not None
            and self._r_tok is not None
            and self._r_eq is not None
            and self._r_priv is not None
            and self._r_z is not None
        )

        keep_bool = keep_d > 0.5
        eff_bool = keep_bool if valid_d is None else (valid_d > 0.5)
        done_bool = done_d != 0
        t_idx = torch.arange(t_steps, dtype=torch.int64, device=dev).unsqueeze(1)

        has_done = done_bool.any(dim=0)
        first_done_t = torch.where(done_bool, t_idx, t_steps).min(dim=0).values
        last_done_t = torch.where(done_bool, t_idx, -1).max(dim=0).values
        mc_grounded = (t_idx <= last_done_t.unsqueeze(0)).to(torch.float32)

        first_t_clamped = first_done_t.clamp_max(max(0, t_steps - 1))
        valid_resolve = (
            has_done
            & (self._p_len > 0)
            & eff_bool[first_t_clamped, self._env_arange]
        )
        drop_stale = (~has_done) & (self._p_len > 0) & (~eff_bool[0])
        clear_env = has_done | drop_stale

        dropped_ready_call = 0
        resolve_envs = valid_resolve.nonzero(as_tuple=False).squeeze(-1)
        if resolve_envs.numel() > 0:
            r_lens = self._p_len.index_select(0, resolve_envs)
            r_heads = self._p_head.index_select(0, resolve_envs)
            phys = (r_heads.unsqueeze(1) + self._p_arange.unsqueeze(0)) % p_cap
            valid_pos = self._p_arange.unsqueeze(0) < r_lens.unsqueeze(1)
            flat_pos = valid_pos.nonzero(as_tuple=False)
            k_i = flat_pos[:, 0]
            s_i = flat_pos[:, 1]
            e_i = resolve_envs.index_select(0, k_i)
            slot_i = phys[k_i, s_i]

            w_first = winner_d[first_t_clamped, self._env_arange]
            w_flat = w_first.index_select(0, e_i)
            act_flat = self._p_act[e_i, slot_i]
            is_wd = (w_flat == 0) | (w_flat == 1)
            z_flat = torch.where(
                is_wd,
                (act_flat == w_flat).to(torch.float32),
                torch.full((e_i.shape[0],), 0.5, dtype=torch.float32, device=dev),
            )
            dropped_ready_call = self._push_ready(
                self._p_obs[e_i, slot_i],
                self._p_tok[e_i, slot_i],
                self._p_eq[e_i, slot_i],
                self._p_priv[e_i, slot_i],
                z_flat,
                self._p_md[e_i, slot_i] if self._p_md is not None else None,
                self._p_oh[e_i, slot_i] if self._p_oh is not None else None,
                self._p_mask[e_i, slot_i] if self._p_mask is not None else None,
                self._p_mpb[e_i, slot_i] if self._p_mpb is not None else None,
                self._p_opb[e_i, slot_i] if self._p_opb is not None else None,
            )
            if dropped_ready_call > 0:
                self._dropped_ready_dev.add_(dropped_ready_call)

        self._p_len = torch.where(clear_env, torch.zeros_like(self._p_len), self._p_len)
        self._p_head = torch.where(clear_env, torch.zeros_like(self._p_head), self._p_head)

        # Append unfinished tails matching `keep_mask` in one vectorized pass.
        tail_mask = ((t_idx > last_done_t.unsqueeze(0)) & keep_bool).T  # [N, T]
        new_cnt = tail_mask.sum(dim=1)
        pos_in_tail = tail_mask.cumsum(dim=1) - 1  # [N, T]
        overflow_new = (new_cnt - p_cap).clamp_min(0)
        write_mask = tail_mask & (pos_in_tail >= overflow_new.unsqueeze(1))
        write_cnt = new_cnt - overflow_new
        old_drop = (self._p_len + write_cnt - p_cap).clamp_min(0).clamp_max(self._p_len)
        dropped_pending_t = (old_drop + overflow_new).sum()
        self._dropped_pending_dev.add_(dropped_pending_t)
        self._p_head = (self._p_head + old_drop) % p_cap
        self._p_len = self._p_len - old_drop

        write_nz = write_mask.nonzero(as_tuple=False)
        if write_nz.numel() > 0:
            we = write_nz[:, 0]
            wt = write_nz[:, 1]
            wo = pos_in_tail[we, wt] - overflow_new[we]
            dst_slot = (self._p_head[we] + self._p_len[we] + wo) % p_cap
            self._p_obs[we, dst_slot] = obs_d[wt, we]
            self._p_tok[we, dst_slot] = tok_d[wt, we]
            self._p_eq[we, dst_slot] = eq_d[wt, we]
            self._p_priv[we, dst_slot] = priv_d[wt, we]
            self._p_act[we, dst_slot] = actor_d[wt, we]
            if self._p_md is not None and md_d is not None:
                self._p_md[we, dst_slot] = md_d[wt, we]
            if self._p_oh is not None and oh_d is not None:
                self._p_oh[we, dst_slot] = oh_d[wt, we]
            if self._p_mask is not None and mask_d is not None:
                self._p_mask[we, dst_slot] = mask_d[wt, we]
            if self._p_mpb is not None and mpb_d is not None:
                self._p_mpb[we, dst_slot] = mpb_d[wt, we]
            if self._p_opb is not None and opb_d is not None:
                self._p_opb[we, dst_slot] = opb_d[wt, we]
        self._p_len = self._p_len + write_cnt

        # Drain up to `T * N` transitions from ready ring buffer.
        max_drain = t_steps * n
        take = min(self._r_len, max_drain)
        ready_batch: dict[str, torch.Tensor] | None = None
        if take > 0:
            cap = self.max_ready_cap
            if self._r_head + take <= cap:
                sl = slice(self._r_head, self._r_head + take)
                ready_batch = {
                    "obs": self._r_obs[sl].clone(),
                    "tok": self._r_tok[sl].clone(),
                    "eq": self._r_eq[sl].clone(),
                    "priv": self._r_priv[sl].clone(),
                    "z_mc": self._r_z[sl].clone(),
                }
                if self._r_md is not None:
                    ready_batch["my_deck"] = self._r_md[sl].clone()
                if self._r_oh is not None:
                    ready_batch["opp_hand"] = self._r_oh[sl].clone()
                if self._r_mask is not None:
                    ready_batch["mask"] = self._r_mask[sl].clone()
                if self._r_mpb is not None:
                    ready_batch["my_pile_bag"] = self._r_mpb[sl].clone()
                if self._r_opb is not None:
                    ready_batch["opp_played_bag"] = self._r_opb[sl].clone()
            else:
                idx = (torch.arange(take, dtype=torch.int64, device=dev) + self._r_head) % cap
                ready_batch = {
                    "obs": self._r_obs.index_select(0, idx),
                    "tok": self._r_tok.index_select(0, idx),
                    "eq": self._r_eq.index_select(0, idx),
                    "priv": self._r_priv.index_select(0, idx),
                    "z_mc": self._r_z.index_select(0, idx),
                }
                if self._r_md is not None:
                    ready_batch["my_deck"] = self._r_md.index_select(0, idx)
                if self._r_oh is not None:
                    ready_batch["opp_hand"] = self._r_oh.index_select(0, idx)
                if self._r_mask is not None:
                    ready_batch["mask"] = self._r_mask.index_select(0, idx)
                if self._r_mpb is not None:
                    ready_batch["my_pile_bag"] = self._r_mpb.index_select(0, idx)
                if self._r_opb is not None:
                    ready_batch["opp_played_bag"] = self._r_opb.index_select(0, idx)
            self._r_len -= take
            self._r_head = 0 if self._r_len == 0 else ((self._r_head + take) % cap)

        # Single compact device->host read outside the rollout/PPO hot loops.
        in_grounded_t = (mc_grounded * keep_bool.to(torch.float32)).sum().to(torch.int64)
        pending_t = self._p_len.sum()
        in_grounded_v, pending_v, dropped_p_call_v, tot_dp_v, tot_dr_v = torch.stack(
            (
                in_grounded_t,
                pending_t,
                dropped_pending_t,
                self._dropped_pending_dev,
                self._dropped_ready_dev,
            )
        ).cpu().tolist()
        self._dropped_pending_total = int(tot_dp_v)
        self._dropped_ready_total = int(tot_dr_v)
        stats = {
            "in_grounded": int(in_grounded_v),
            "deferred_drained": take,
            "pending_steps": int(pending_v),
            "ready_steps": self._r_len,
            "dropped_pending_steps": int(dropped_p_call_v),
            "dropped_ready_steps": dropped_ready_call,
        }
        return mc_grounded, ready_batch, stats
