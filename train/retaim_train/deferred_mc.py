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
        # (obs, tok, eq, priv, actor, my_deck, opp_hand, mask_bool)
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
    ) -> None:
        length = int(obs_c.shape[0])
        if length <= 0:
            return
        self._pending[env_idx].append((obs_c, tok_c, eq_c, priv_c, act_c, md_c, oh_c, msk_c))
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
                        for p_obs, p_tok, p_eq, p_priv, p_act, p_md, p_oh, p_msk in self._pending[i]:
                            if w in (0, 1):
                                z_mc = (p_act == w).to(torch.float32)
                            else:
                                z_mc = torch.full((p_act.shape[0],), 0.5, dtype=torch.float32)
                            self._ready.append((p_obs, p_tok, p_eq, p_priv, z_mc, p_md, p_oh, p_msk))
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
                h_obs, h_tok, h_eq, h_priv, h_z, h_md, h_oh, h_msk = self._ready.popleft()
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
