# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for cross-rollout `DeferredMcBuffer`."""

from __future__ import annotations

import unittest

import torch

from retaim_train.deferred_mc import DeferredMcBuffer, GpuDeferredMcBuffer
from retaim_train.train import TrainConfig, validate_train_cfg


def _make_rollout(t: int, n: int, offset: float = 0.0) -> tuple[torch.Tensor, ...]:
    obs = torch.arange(t * n, dtype=torch.float32).view(t, n, 1) + offset
    tok = torch.zeros((t, n, 2), dtype=torch.int32)
    eq = torch.zeros((t, n, 2), dtype=torch.int32)
    priv = torch.zeros((t, n, 4), dtype=torch.float32)
    actor = (torch.arange(t, dtype=torch.uint8).unsqueeze(1) % 2).expand(t, n).contiguous()
    sp = torch.ones((t, n), dtype=torch.float32)
    done = torch.zeros((t, n), dtype=torch.uint8)
    winner = torch.full((t, n), 255, dtype=torch.uint8)
    return obs, tok, eq, priv, actor, sp, done, winner


class TestDeferredMcBuffer(unittest.TestCase):
    def test_multi_rollout_episode_win_and_draw_exact_labels(self) -> None:
        buf = DeferredMcBuffer(num_envs=2)

        # Rollout 1: neither env finishes -> 0 grounded, 0 drained, 8 pending
        o1, t1, e1, p1, a1, sp1, d1, w1 = _make_rollout(4, 2, offset=0.0)
        g1, r1, s1 = buf.ingest_rollout(o1, t1, e1, p1, a1, sp1, d1, w1)
        self.assertEqual(float(g1.sum().item()), 0.0)
        self.assertIsNone(r1)
        self.assertEqual(s1["pending_steps"], 8)

        # Rollout 2: still unfinished -> 16 pending
        o2, t2, e2, p2, a2, sp2, d2, w2 = _make_rollout(4, 2, offset=100.0)
        g2, r2, s2 = buf.ingest_rollout(o2, t2, e2, p2, a2, sp2, d2, w2)
        self.assertEqual(float(g2.sum().item()), 0.0)
        self.assertIsNone(r2)
        self.assertEqual(s2["pending_steps"], 16)

        # Rollout 3: env 0 wins with seat 0 at t=1; env 1 draws (winner=255) at t=2
        o3, t3, e3, p3, a3, sp3, d3, w3 = _make_rollout(4, 2, offset=200.0)
        d3[1, 0] = 1
        w3[1, 0] = 0
        d3[2, 1] = 1
        w3[2, 1] = 255
        g3, r3, s3 = buf.ingest_rollout(o3, t3, e3, p3, a3, sp3, d3, w3)
        # In-rollout grounded: env 0 has t=0,1 (2), env 1 has t=0,1,2 (3) -> 5
        self.assertEqual(s3["in_grounded"], 5)
        self.assertEqual(float(g3[:, 0].tolist() == [1.0, 1.0, 0.0, 0.0]), 1.0)
        self.assertEqual(float(g3[:, 1].tolist() == [1.0, 1.0, 1.0, 0.0]), 1.0)
        assert r3 is not None
        # Note: drained cap is T*N=8, so first 8 drain now, remaining 8 on next ingest!
        self.assertEqual(s3["deferred_drained"], 8)
        self.assertEqual(s3["ready_steps"], 8)
        # First 8 drained come from env 0 (winner=0 -> actor==0 gets 1.0, actor==1 gets 0.0)
        self.assertEqual(r3["z_mc"].tolist(), [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])

        # Rollout 4: drain remaining 8 (env 1 draw -> all 0.5)
        o4, t4, e4, p4, a4, sp4, d4, w4 = _make_rollout(4, 2, offset=300.0)
        _, r4, s4 = buf.ingest_rollout(o4, t4, e4, p4, a4, sp4, d4, w4)
        assert r4 is not None
        self.assertEqual(s4["deferred_drained"], 8)
        self.assertTrue(torch.allclose(r4["z_mc"], torch.full((8,), 0.5)))

    def test_mixed_short_and_long_episodes_no_double_count(self) -> None:
        buf = DeferredMcBuffer(num_envs=2)
        total_sup = 0
        # 10 steps across 2 envs = 20 total transitions
        o1, t1, e1, p1, a1, sp1, d1, w1 = _make_rollout(5, 2)
        d1[2, 0] = 1
        w1[2, 0] = 1
        _, r1, s1 = buf.ingest_rollout(o1, t1, e1, p1, a1, sp1, d1, w1)
        self.assertIsNone(r1)
        total_sup += s1["in_grounded"] + s1["deferred_drained"]  # 3

        o2, t2, e2, p2, a2, sp2, d2, w2 = _make_rollout(5, 2)
        d2[4, 0] = 1
        w2[4, 0] = 0
        d2[4, 1] = 1
        w2[4, 1] = 1
        _, _, s2 = buf.ingest_rollout(o2, t2, e2, p2, a2, sp2, d2, w2)
        total_sup += s2["in_grounded"] + s2["deferred_drained"]  # 10 + 7 = 17
        self.assertEqual(total_sup, 20)
        self.assertEqual(s2["pending_steps"], 0)
        self.assertEqual(s2["ready_steps"], 0)

    def test_pfsp_steps_never_buffered_and_drop_stale_pending(self) -> None:
        buf = DeferredMcBuffer(num_envs=2)
        o1, t1, e1, p1, a1, sp1, d1, w1 = _make_rollout(4, 2)
        sp1[:, 0] = 0.0  # env 0 is PFSP
        _, r1, s1 = buf.ingest_rollout(o1, t1, e1, p1, a1, sp1, d1, w1)
        self.assertIsNone(r1)
        self.assertEqual(s1["pending_steps"], 4)  # only env 1 buffered

        # Switch env 1 to PFSP before it terminates -> pending dropped
        o2, t2, e2, p2, a2, sp2, d2, w2 = _make_rollout(4, 2)
        sp2[:, :] = 0.0
        _, r2, s2 = buf.ingest_rollout(o2, t2, e2, p2, a2, sp2, d2, w2)
        self.assertIsNone(r2)
        self.assertEqual(s2["pending_steps"], 0)

    def test_dual_mask_frozen_opp_retains_when_opp_moves_at_start_or_end(self) -> None:
        buf = DeferredMcBuffer(num_envs=2)
        valid_all = torch.ones((4, 2), dtype=torch.float32)

        # Rollout 1: learner plays even steps, opponent plays odd steps (`keep_mask = lm`)
        o1, t1, e1, p1, a1, _, d1, w1 = _make_rollout(4, 2)
        lm1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        _, r1, s1 = buf.ingest_rollout(o1, t1, e1, p1, a1, lm1, d1, w1, valid_env_mask=valid_all)
        self.assertIsNone(r1)
        self.assertEqual(s1["pending_steps"], 4)

        # Rollout 2: opponent plays step 0 AND terminal step (env 0 ends at t=1 where lm==0; env 1 no done).
        o2, t2, e2, p2, a2, _, d2, w2 = _make_rollout(4, 2, offset=50.0)
        lm2 = torch.zeros((4, 2), dtype=torch.float32)
        d2[1, 0] = 1
        w2[1, 0] = 0
        _, r2, s2 = buf.ingest_rollout(o2, t2, e2, p2, a2, lm2, d2, w2, valid_env_mask=valid_all)
        assert r2 is not None
        # Env 0's 2 buffered learner steps resolved even though opponent played terminal move!
        self.assertEqual(s2["deferred_drained"], 2)
        # Env 1's 2 buffered learner steps retained even though lm[0, 1] == 0!
        self.assertEqual(s2["pending_steps"], 2)

    def test_default_max_pending_is_512_and_drop_counters_track_evictions(self) -> None:
        buf = DeferredMcBuffer(num_envs=1)
        self.assertEqual(buf.max_pending_per_env, 512)
        self.assertEqual(buf.dropped_pending_steps, 0)
        self.assertEqual(buf.dropped_ready_steps, 0)

        # Exceed pending cap (cap=6, rollout=4 -> 2nd rollout drops 2, 3rd drops 4)
        cap_buf = DeferredMcBuffer(num_envs=1, max_pending_per_env=6, max_ready_cap=5)
        o1, t1, e1, p1, a1, sp1, d1, w1 = _make_rollout(4, 1)
        _, _, s1 = cap_buf.ingest_rollout(o1, t1, e1, p1, a1, sp1, d1, w1)
        self.assertEqual(s1["dropped_pending_steps"], 0)
        self.assertEqual(s1["dropped_ready_steps"], 0)

        o2, t2, e2, p2, a2, sp2, d2, w2 = _make_rollout(4, 1, offset=10.0)
        _, _, s2 = cap_buf.ingest_rollout(o2, t2, e2, p2, a2, sp2, d2, w2)
        self.assertEqual(s2["dropped_pending_steps"], 4)  # whole first 4-step chunk evicted
        self.assertEqual(cap_buf.dropped_pending_steps, 4)

        # Finish episode: 4 pending resolved + 2 more? Wait: ready cap=5 drops 0 for 4 steps,
        # so test ready eviction explicitly with cap=3.
        o3, t3, e3, p3, a3, sp3, d3, w3 = _make_rollout(4, 1, offset=20.0)
        d3[0, 0] = 1
        w3[0, 0] = 0
        _, _, s3 = cap_buf.ingest_rollout(o3, t3, e3, p3, a3, sp3, d3, w3)
        self.assertEqual(s3["dropped_pending_steps"], 0)
        self.assertEqual(s3["dropped_ready_steps"], 0)

        rbuf = DeferredMcBuffer(num_envs=1, max_pending_per_env=16, max_ready_cap=3)
        o4, t4, e4, p4, a4, sp4, d4, w4 = _make_rollout(6, 1)
        rbuf.ingest_rollout(o4, t4, e4, p4, a4, sp4, d4, w4)
        o5, t5, e5, p5, a5, sp5, d5, w5 = _make_rollout(2, 1, offset=10.0)
        d5[0, 0] = 1
        w5[0, 0] = 1
        _, _, s5 = rbuf.ingest_rollout(o5, t5, e5, p5, a5, sp5, d5, w5)
        self.assertEqual(s5["dropped_ready_steps"], 6)  # 6-step chunk evicted to satisfy cap=3
        self.assertEqual(rbuf.dropped_ready_steps, 6)
        self.assertEqual(s5["ready_steps"], 0)


class TestGpuDeferredMcBuffer(unittest.TestCase):
    def test_exact_parity_with_cpu_buffer_multi_rollout_and_dual_mask(self) -> None:
        cpu_buf = DeferredMcBuffer(num_envs=3, max_pending_per_env=64, max_ready_cap=64)
        gpu_buf = GpuDeferredMcBuffer(
            num_envs=3, max_pending_per_env=64, max_ready_cap=64, device="cpu"
        )
        valid_all = torch.ones((4, 3), dtype=torch.float32)

        def _check_step(
            o: torch.Tensor,
            t: torch.Tensor,
            e: torch.Tensor,
            p: torch.Tensor,
            a: torch.Tensor,
            keep: torch.Tensor,
            d: torch.Tensor,
            w: torch.Tensor,
            *,
            valid_env_mask: torch.Tensor | None = None,
            md: torch.Tensor | None = None,
            oh: torch.Tensor | None = None,
            msk: torch.Tensor | None = None,
        ) -> None:
            g_c, r_c, s_c = cpu_buf.ingest_rollout(
                o, t, e, p, a, keep, d, w,
                valid_env_mask=valid_env_mask, my_deck=md, opp_hand=oh, mask=msk,
            )
            g_g, r_g, s_g = gpu_buf.ingest_rollout(
                o, t, e, p, a, keep, d, w,
                valid_env_mask=valid_env_mask, my_deck=md, opp_hand=oh, mask=msk,
            )
            self.assertTrue(torch.equal(g_c, g_g))
            self.assertEqual(s_c, s_g)
            if r_c is None:
                self.assertIsNone(r_g)
            else:
                assert r_g is not None
                self.assertEqual(set(r_c.keys()), set(r_g.keys()))
                for k in r_c:
                    self.assertTrue(torch.equal(r_c[k], r_g[k]), f"mismatch on key {k}")

        # Rollout 1: interleaved learner mask across all 3 envs with optional tensors
        o1, t1, e1, p1, a1, _, d1, w1 = _make_rollout(4, 3, offset=0.0)
        md1 = torch.arange(4 * 3 * 3, dtype=torch.int32).view(4, 3, 3)
        oh1 = torch.arange(4 * 3 * 2, dtype=torch.int32).view(4, 3, 2)
        msk1 = (torch.arange(4 * 3 * 5) % 2 == 0).view(4, 3, 5)
        lm1 = torch.tensor(
            [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]
        )
        _check_step(o1, t1, e1, p1, a1, lm1, d1, w1, valid_env_mask=valid_all, md=md1, oh=oh1, msk=msk1)

        # Rollout 2: env 0 wins (seat 0) at t=1 (where lm==0), env 1 draws at t=2, env 2 continues
        o2, t2, e2, p2, a2, _, d2, w2 = _make_rollout(4, 3, offset=100.0)
        md2 = md1 + 100
        oh2 = oh1 + 100
        msk2 = ~msk1
        lm2 = torch.zeros((4, 3), dtype=torch.float32)
        lm2[3, 2] = 1.0
        d2[1, 0] = 1
        w2[1, 0] = 0
        d2[2, 1] = 1
        w2[2, 1] = 255
        _check_step(o2, t2, e2, p2, a2, lm2, d2, w2, valid_env_mask=valid_all, md=md2, oh=oh2, msk=msk2)

        # Rollout 3: env 2 wins (seat 1) at t=0, draining its buffered tail across rollouts 1+2
        o3, t3, e3, p3, a3, _, d3, w3 = _make_rollout(4, 3, offset=200.0)
        d3[0, 2] = 1
        w3[0, 2] = 1
        _check_step(o3, t3, e3, p3, a3, torch.ones((4, 3)), d3, w3, valid_env_mask=valid_all, md=md2 + 100, oh=oh2 + 100, msk=msk1)

        # Rollout 4: PFSP switch drops stale pending env
        o4, t4, e4, p4, a4, sp4, d4, w4 = _make_rollout(4, 3, offset=300.0)
        sp4[:, 0] = 0.0
        _check_step(o4, t4, e4, p4, a4, sp4, d4, w4, md=md2 + 200, oh=oh2 + 200, msk=msk2)
        o5, t5, e5, p5, a5, sp5, d5, w5 = _make_rollout(4, 3, offset=400.0)
        sp5[:, :] = 0.0
        _check_step(o5, t5, e5, p5, a5, sp5, d5, w5, md=md2 + 300, oh=oh2 + 300, msk=msk1)

    def test_ring_eviction_and_wraparound_counters(self) -> None:
        buf = GpuDeferredMcBuffer(num_envs=1, max_pending_per_env=6, max_ready_cap=5, device="cpu")
        o1, t1, e1, p1, a1, sp1, d1, w1 = _make_rollout(4, 1, offset=0.0)
        _, _, s1 = buf.ingest_rollout(o1, t1, e1, p1, a1, sp1, d1, w1)
        self.assertEqual(s1["pending_steps"], 4)
        self.assertEqual(s1["dropped_pending_steps"], 0)

        # Exceed pending cap=6 with 4 more steps -> FIFO drops oldest 2 steps, keeps newest 6
        o2, t2, e2, p2, a2, sp2, d2, w2 = _make_rollout(4, 1, offset=10.0)
        _, _, s2 = buf.ingest_rollout(o2, t2, e2, p2, a2, sp2, d2, w2)
        self.assertEqual(s2["pending_steps"], 6)
        self.assertEqual(s2["dropped_pending_steps"], 2)
        self.assertEqual(buf.dropped_pending_steps, 2)

        # Resolve 6 pending into ready cap=5 -> drops 1 oldest ready step, drains 2 (`T*N=2`)
        o3, t3, e3, p3, a3, sp3, d3, w3 = _make_rollout(2, 1, offset=20.0)
        d3[0, 0] = 1
        w3[0, 0] = 0
        _, r3, s3 = buf.ingest_rollout(o3, t3, e3, p3, a3, sp3, d3, w3)
        assert r3 is not None
        self.assertEqual(s3["dropped_ready_steps"], 1)
        self.assertEqual(buf.dropped_ready_steps, 1)
        self.assertEqual(s3["deferred_drained"], 2)
        self.assertEqual(s3["ready_steps"], 3)
        # Oldest kept step after dropping 2 pending (0, 1) + 1 ready (2) is obs=3.0, then obs=10.0!
        self.assertEqual(r3["obs"].squeeze(-1).tolist(), [3.0, 10.0])

        # Drain remaining 3 (wraparound exercise)
        o4, t4, e4, p4, a4, sp4, d4, w4 = _make_rollout(4, 1, offset=30.0)
        _, r4, s4 = buf.ingest_rollout(o4, t4, e4, p4, a4, sp4, d4, w4)
        assert r4 is not None
        self.assertEqual(s4["deferred_drained"], 3)
        self.assertEqual(s4["ready_steps"], 0)
        self.assertEqual(r4["obs"].squeeze(-1).tolist(), [11.0, 12.0, 13.0])

    def test_hard_oom_guard_rejects_4096_and_32768(self) -> None:
        with self.assertRaisesRegex(ValueError, "gpu_deferred_mc=True"):
            validate_train_cfg(
                TrainConfig(
                    deferred_mc_value=True,
                    gpu_deferred_mc=True,
                    num_envs=4096,
                    minibatch_size=32768,
                )
            )
        # Safe configurations remain valid
        validate_train_cfg(
            TrainConfig(
                deferred_mc_value=True,
                gpu_deferred_mc=True,
                num_envs=2048,
                minibatch_size=16384,
            )
        )
        validate_train_cfg(
            TrainConfig(
                deferred_mc_value=True,
                gpu_deferred_mc=False,
                num_envs=4096,
                minibatch_size=32768,
            )
        )


if __name__ == "__main__":
    unittest.main()
