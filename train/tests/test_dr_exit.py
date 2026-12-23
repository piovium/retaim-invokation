# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CPU unit tests for Stage-3 DR-ExIt (`expand_topk_into_ptrs`, Gumbel targets, MC DR math, & smoke run)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

# Ensure `train/scripts` is importable in unittest discovery
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import dr_exit_v7 as dr

from retaim_train import _retaim_native as native
from retaim_train.model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    HL_NUM_BINS,
    NUM_ENTITY_TOKENS,
    PRIVILEGED_DIM,
)
from retaim_train.model_v7 import (
    RetaimNetV7,
    RetaimNetV7Config,
    load_and_verify_safetensors_v7,
)
from retaim_train.train import alloc_step_host_buf


class TestDrExitEngine(unittest.TestCase):
    def test_py_batch_env_expand_topk_1ply_and_2ply(self) -> None:
        n_roots = 4
        k = 4
        env = native.PyBatchEnv(n_roots, 1234, 0.0, None, 0.0, 0.0, None, 0.0, 1.0)
        root_buf, root_ptrs = alloc_step_host_buf(n_roots, is_bf16=False, pin=False)
        env.encode_all_into_ptrs(root_ptrs)

        # Snapshot root obs/mask/tok before probing
        snap_obs = root_buf["obs"].clone()
        snap_mask = root_buf["mask"].clone()
        snap_tok = root_buf["tok"].clone()

        # Pick up to 3 legal actions + 1 pad (-1) per root
        actions1 = torch.full((n_roots, k), -1, dtype=torch.int64)
        for r in range(n_roots):
            legal = torch.nonzero(snap_mask[r] > 0.5, as_tuple=False).squeeze(-1)
            cnt = min(int(legal.numel()), k - 1)
            if cnt > 0:
                actions1[r, :cnt] = legal[:cnt].to(torch.int64)

        child1_buf, child1_ptrs = alloc_step_host_buf(n_roots * k, is_bf16=False, pin=False)
        env.expand_topk_into_ptrs(n_roots, k, actions1.data_ptr(), child1_ptrs)

        dones1 = child1_buf["dones"].view(n_roots, k)
        # Last column was explicit pad (-1) -> must be dones == 2
        self.assertTrue(bool((dones1[:, -1] == 2).all()))
        # First column was legal -> must be live (0) or terminal (1)
        self.assertTrue(bool((dones1[:, 0] != 2).all()))
        self.assertTrue(bool(torch.isfinite(child1_buf["obs"]).all()))
        self.assertTrue(bool(torch.isfinite(child1_buf["priv"]).all()))

        # 2-ply expansion with determinize_seed: pick first legal action on every live child1
        actions2 = torch.full((n_roots, k), -1, dtype=torch.int64)
        mask1 = child1_buf["mask"].view(n_roots, k, ACTION_SPACE_SIZE)
        for r in range(n_roots):
            for j in range(k):
                if int(dones1[r, j].item()) == 0:
                    legal2 = torch.nonzero(mask1[r, j] > 0.5, as_tuple=False).squeeze(-1)
                    if legal2.numel() > 0:
                        actions2[r, j] = int(legal2[0].item())

        child2_buf, child2_ptrs = alloc_step_host_buf(n_roots * k, is_bf16=False, pin=False)
        env.expand_topk_2ply_into_ptrs(
            n_roots, k, actions1.data_ptr(), actions2.data_ptr(), child2_ptrs, 123456
        )
        dones2 = child2_buf["dones"].view(n_roots, k)
        self.assertTrue(bool((dones2[:, -1] == 2).all()))
        self.assertTrue(bool(torch.isfinite(child2_buf["obs"]).all()))

        # Determinized 1-ply must be repeatable for same seed and preserve roots
        det_a, det_a_ptrs = alloc_step_host_buf(n_roots * k, is_bf16=False, pin=False)
        det_b, det_b_ptrs = alloc_step_host_buf(n_roots * k, is_bf16=False, pin=False)
        env.expand_topk_into_ptrs(n_roots, k, actions1.data_ptr(), det_a_ptrs, 99999)
        env.expand_topk_into_ptrs(n_roots, k, actions1.data_ptr(), det_b_ptrs, 99999)
        self.assertTrue(torch.equal(det_a["obs"], det_b["obs"]))
        self.assertTrue(torch.equal(det_a["dones"], det_b["dones"]))

        # Re-encode roots and confirm bit-identical immutability
        root_after, root_after_ptrs = alloc_step_host_buf(n_roots, is_bf16=False, pin=False)
        env.encode_all_into_ptrs(root_after_ptrs)
        self.assertTrue(torch.equal(snap_obs, root_after["obs"]))
        self.assertTrue(torch.equal(snap_mask, root_after["mask"]))
        self.assertTrue(torch.equal(snap_tok, root_after["tok"]))

    def test_gumbel_completed_policy_math(self) -> None:
        # Row 0: 4 legal moves (0,1,2,3), uniform prior; top-2 visited are (0 -> +1.0 win, 1 -> -1.0 loss),
        #        unvisited legal moves (2,3) should preserve equal probability ratio.
        # Row 1: forced 1 legal move (5), valid_child all False -> pi_exit[5] == 1.0, v_search == v_root.
        mask = torch.zeros((2, ACTION_SPACE_SIZE), dtype=torch.bool)
        mask[0, :4] = True
        mask[1, 5] = True

        logits = torch.full((2, ACTION_SPACE_SIZE), -1e9, dtype=torch.float32)
        logits[0, :4] = 0.0
        logits[1, 5] = 0.0
        log_pi_0 = torch.log_softmax(logits, dim=-1)

        v_root = torch.tensor([0.0, 0.25], dtype=torch.float32)
        topk_idx = torch.tensor([[0, 1], [5, 0]], dtype=torch.int64)
        q_vals = torch.tensor([[1.0, -1.0], [0.0, 0.0]], dtype=torch.float32)
        valid_child = torch.tensor([[True, True], [False, False]], dtype=torch.bool)

        pi_exit, v_search, v_mix = dr.build_gumbel_exit_targets(
            log_pi_0, mask, v_root, topk_idx, q_vals, valid_child, c_scale=4.0
        )
        # Sums to 1, zero on illegal moves
        self.assertTrue(torch.allclose(pi_exit.sum(dim=-1), torch.ones(2), atol=1e-5))
        self.assertEqual(float(pi_exit[~mask].abs().max().item()), 0.0)
        # Winning action 0 vastly dominates losing action 1; unvisited actions 2 and 3 remain tied
        self.assertGreater(float(pi_exit[0, 0].item()), 0.90)
        self.assertLess(float(pi_exit[0, 1].item()), 0.002)
        self.assertAlmostEqual(float(pi_exit[0, 2].item()), float(pi_exit[0, 3].item()), places=6)
        # Unbiased value target (P0-1): v_search == v_mix (NOT max_a Q == 1.0)
        self.assertAlmostEqual(float(v_search[0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(v_mix[0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(v_search[0].item()), float(v_mix[0].item()), places=6)
        # Forced row 1
        self.assertAlmostEqual(float(pi_exit[1, 5].item()), 1.0, places=6)
        self.assertAlmostEqual(float(v_search[1].item()), 0.25, places=6)

    def test_doubly_robust_mc_targets(self) -> None:
        # T=4, N=3:
        # Env 0: actors [0, 1, 0, 1], done at t=2 with winner=0 (then t=3 is a truncated new ep)
        # Env 1: actors [0, 0, 1, 1], never finishes (truncated)
        # Env 2: actors [0, 1, 0, 1], done at t=1 with winner=255 (finished DRAW!)
        v_search = torch.tensor(
            [
                [0.2, 0.4, 0.5],
                [-0.3, 0.5, -0.4],
                [0.6, -0.2, 0.1],
                [0.1, -0.1, 0.2],
            ],
            dtype=torch.float32,
        )
        actor = torch.tensor(
            [
                [0, 0, 0],
                [1, 0, 1],
                [0, 1, 0],
                [1, 1, 1],
            ],
            dtype=torch.uint8,
        )
        done = torch.tensor(
            [
                [0, 0, 0],
                [0, 0, 1],
                [1, 0, 0],
                [0, 0, 0],
            ],
            dtype=torch.uint8,
        )
        winner = torch.tensor(
            [
                [255, 255, 255],
                [255, 255, 255],
                [0, 255, 255],
                [255, 255, 255],
            ],
            dtype=torch.uint8,
        )
        alpha_mc = 0.4
        v_dr, z_prob, mc_valid = dr.compute_dr_mc_targets(v_search, actor, done, winner, alpha_mc)

        # Env 0 steps 0..2 are MC-grounded (winner=0 -> +1 for actor 0, -1 for actor 1)
        self.assertTrue(bool(mc_valid[:3, 0].all()))
        self.assertFalse(bool(mc_valid[3, 0].item()))
        self.assertFalse(bool(mc_valid[:, 1].any()))
        # Env 2 steps 0..1 are finished DRAW (done=1, winner=255 -> mc_valid=True, z_mc=0, z_prob=0.5)
        self.assertTrue(bool(mc_valid[:2, 2].all()))
        self.assertFalse(bool(mc_valid[2:, 2].any()))

        self.assertAlmostEqual(float(v_dr[0, 0].item()), 0.6 * 0.2 + 0.4 * 1.0, places=5)
        self.assertAlmostEqual(float(v_dr[1, 0].item()), 0.6 * (-0.3) + 0.4 * (-1.0), places=5)
        self.assertAlmostEqual(float(v_dr[2, 0].item()), 0.6 * 0.6 + 0.4 * 1.0, places=5)
        self.assertAlmostEqual(float(z_prob[0, 0].item()), 1.0, places=5)
        self.assertAlmostEqual(float(z_prob[1, 0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(v_dr[0, 2].item()), 0.6 * 0.5, places=5)
        self.assertAlmostEqual(float(v_dr[1, 2].item()), 0.6 * (-0.4), places=5)
        self.assertAlmostEqual(float(z_prob[0, 2].item()), 0.5, places=5)
        self.assertAlmostEqual(float(z_prob[1, 2].item()), 0.5, places=5)
        # Truncated env 1 equals pure v_search
        self.assertTrue(torch.allclose(v_dr[:, 1], v_search[:, 1], atol=1e-6))

    def test_hl_gauss_targets_torch_expectation(self) -> None:
        vals = torch.tensor([-1.0, -0.35, 0.0, 0.72, 1.0], dtype=torch.float32)
        probs = dr.hl_gauss_targets_torch(vals)
        centers = torch.tensor(native.hl_bin_centers(), dtype=torch.float32)
        self.assertEqual(tuple(probs.shape), (5, 31))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(5), atol=1e-5))
        exp_v = (probs * centers.unsqueeze(0)).sum(dim=-1)
        self.assertTrue(torch.allclose(exp_v, vals, atol=2e-3))

    def test_dr_exit_smoke_and_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_stem = Path(tmpdir) / "dr_exit_smoke"
            cfg = dr.DrExitConfig(smoke=True, out=str(out_stem), seed=7)
            summary = dr.run_dr_exit(cfg)
            self.assertEqual(len(summary["history"]), 2)
            for rec in summary["history"]:
                self.assertLess(rec["epoch_last"]["total"], rec["epoch_first"]["total"])
            out_model = Path(summary["out_model"])
            out_ema = Path(summary["out_ema"])
            self.assertTrue(out_model.exists())
            self.assertTrue(out_ema.exists())

            net_cfg = RetaimNetV7Config.v7_locked(d_model=64, n_heads=4, n_layers=2, attn_backend="math")
            load_and_verify_safetensors_v7(out_model, net_cfg, device="cpu")
            load_and_verify_safetensors_v7(out_ema, net_cfg, device="cpu")

            # Verify --init-from round-trip loading with inferred config
            inferred = dr.infer_v7_config_from_safetensors(out_ema, attn_backend="math")
            self.assertEqual(inferred.d_model, 64)
            self.assertEqual(inferred.n_heads, 4)
            self.assertEqual(inferred.n_layers, 2)
            self.assertTrue(inferred.use_sheaf_bus)
            self.assertTrue(inferred.use_r0_hypernet)
            self.assertFalse(inferred.use_sheaf_sdpa)
            self.assertFalse(inferred.use_mini_evoformer)

    def test_cli_defaults_and_reject_reduce_overhead(self) -> None:
        cfg = dr.parse_args([])
        self.assertEqual(cfg.attn_backend, "hybrid")
        self.assertEqual(cfg.compile_mode, "default")
        with self.assertRaises(SystemExit):
            dr.parse_args(["--compile", "reduce-overhead"])

    def test_eval_children_compacts_live_rows_with_static_buckets(self) -> None:
        net_cfg = RetaimNetV7Config.v7_locked(
            d_model=32, n_heads=2, n_layers=1, r0_d_model=32, r0_n_heads=2, r0_n_layers=1, attn_backend="math"
        )
        net = RetaimNetV7(net_cfg).eval()
        n = 6
        obs = torch.zeros((n, ACTOR_OBS_DIM), dtype=torch.float32)
        priv = torch.zeros((n, PRIVILEGED_DIM), dtype=torch.float32)
        tok = torch.zeros((n, NUM_ENTITY_TOKENS), dtype=torch.int32)
        eq = torch.zeros((n, CHAR_EQUIP_SLOTS), dtype=torch.int32)
        mask = torch.ones((n, ACTION_SPACE_SIZE), dtype=torch.float32)
        for i in range(n):
            obs[i, 0] = float(i + 1)
        dones_mixed = torch.tensor([0, 2, 1, 0, 0, 2], dtype=torch.uint8)
        seen_batch_sizes: list[int] = []

        def fake_boot(c_obs, c_tok, c_eq, c_priv):
            seen_batch_sizes.append(int(c_obs.shape[0]))
            return c_obs[:, 0], torch.sigmoid(c_obs[:, 0] * 0.1)

        lp, v_ora, pwin = dr._eval_children_batched(
            net,
            obs,
            priv,
            tok,
            eq,
            mask,
            dones_mixed,
            need_policy=False,
            eval_chunk=8,
            device=torch.device("cpu"),
            amp_dtype=None,
            bootstrap_fn=fake_boot,
            bucket_size=4,
        )
        self.assertIsNone(lp)
        self.assertEqual(seen_batch_sizes, [4])
        for live_i in (0, 3, 4):
            self.assertAlmostEqual(float(v_ora[live_i].item()), float(live_i + 1), places=5)
            self.assertAlmostEqual(
                float(pwin[live_i].item()), float(torch.sigmoid(torch.tensor((live_i + 1) * 0.1)).item()), places=5
            )
        for dead_i in (1, 2, 5):
            self.assertEqual(float(v_ora[dead_i].item()), 0.0)
            self.assertEqual(float(pwin[dead_i].item()), 0.5)

        seen_batch_sizes.clear()
        lp2, v2, p2 = dr._eval_children_batched(
            net,
            obs,
            priv,
            tok,
            eq,
            mask,
            torch.tensor([1, 2, 1, 2, 1, 2], dtype=torch.uint8),
            need_policy=True,
            eval_chunk=8,
            device=torch.device("cpu"),
            amp_dtype=None,
            bootstrap_fn=fake_boot,
            bucket_size=4,
        )
        self.assertEqual(seen_batch_sizes, [])
        assert lp2 is not None
        self.assertEqual(tuple(lp2.shape), (n, ACTION_SPACE_SIZE))
        self.assertTrue(bool((v2 == 0.0).all()))
        self.assertTrue(bool((p2 == 0.5).all()))

    def test_branchless_dr_exit_loss_all_false_masks_and_callable(self) -> None:
        net_cfg = RetaimNetV7Config.v7_locked(
            d_model=32, n_heads=2, n_layers=1, r0_d_model=32, r0_n_heads=2, r0_n_layers=1, attn_backend="math"
        )
        net = RetaimNetV7(net_cfg)
        mask = torch.zeros((2, ACTION_SPACE_SIZE), dtype=torch.float32)
        mask[:, :4] = 1.0
        pi_exit = mask / 4.0
        belief_col_w = torch.full((1, 32), 1.0 / 32.0, dtype=torch.float32)
        loss, metrics = dr.compute_dr_exit_loss(
            net.forward_all,
            torch.zeros((2, ACTOR_OBS_DIM), dtype=torch.float32),
            torch.zeros((2, NUM_ENTITY_TOKENS), dtype=torch.int32),
            torch.zeros((2, CHAR_EQUIP_SLOTS), dtype=torch.int32),
            torch.zeros((2, PRIVILEGED_DIM), dtype=torch.float32),
            mask,
            pi_exit,
            torch.zeros((2, ACTION_SPACE_SIZE), dtype=torch.float32),
            torch.zeros((2,), dtype=torch.float32),
            torch.full((2,), 0.5, dtype=torch.float32),
            torch.zeros((2,), dtype=torch.float32),
            torch.full((2, HL_NUM_BINS), 1.0 / HL_NUM_BINS, dtype=torch.float32),
            torch.zeros((2, 8), dtype=torch.float32),
            torch.zeros((2,), dtype=torch.bool),
            torch.zeros((2,), dtype=torch.bool),
            belief_col_w,
            beta_anchor=0.2,
            vf_coef=0.18,
            belief_coef=0.25,
            ent_coef=0.004,
            amp_dtype=None,
        )
        self.assertTrue(bool(torch.isfinite(loss).item()))
        self.assertEqual(float(metrics["v_loss"].item()), 0.0)
        for v in metrics.values():
            self.assertIsInstance(v, torch.Tensor)
            self.assertFalse(v.requires_grad)


if __name__ == "__main__":
    unittest.main()
