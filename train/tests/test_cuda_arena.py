# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for `retaim_train.cuda_arena`."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from retaim_train.cuda_arena import (
    compute_brier_ece,
    elo_delta_from_score,
    load_eval_net,
    measure_on_policy_1ply_markout,
    paired_score_ci_95,
    run_cuda_arena_pool,
)
from retaim_train.model import RetaimNet, RetaimNetConfig, export_safetensors
from retaim_train.model_v7 import RetaimNetV7, RetaimNetV7Config, export_safetensors_v7


class TestCudaArena(unittest.TestCase):
    def test_paired_ci_and_brier_ece(self) -> None:
        pair_means = [0.5] * 68 + [1.0] * 16 + [0.0] * 16
        lo, hi = paired_score_ci_95(pair_means)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertAlmostEqual(elo_delta_from_score(0.5), 0.0, places=6)
        brier, ece = compute_brier_ece([0.8, 0.8], [1.0, 0.0])
        assert brier is not None and ece is not None
        self.assertAlmostEqual(brier, 0.34, places=6)
        self.assertAlmostEqual(ece, 0.30, places=6)

    def test_smoke_v6_vs_v7_cpu(self) -> None:
        meta_path = Path(__file__).resolve().parents[2] / "decks" / "meta.toml"
        device = torch.device("cpu")
        net_a = RetaimNet(RetaimNetConfig(d_model=64, n_heads=4, n_layers=2)).eval()
        net_b = RetaimNetV7(RetaimNetV7Config(d_model=64, n_heads=4, n_layers=2)).eval()
        res = run_cuda_arena_pool(
            net_a,
            net_b,
            device,
            str(meta_path),
            "meta_smoke",
            num_games=8,
            seed=7,
            amp_dtype=None,
            max_steps=32,
            markout_sample=8,
        )
        self.assertEqual(res.total_games, 8)
        self.assertEqual(res.a_2_0 + res.split_1_1 + res.a_0_2, 4)
        self.assertIsNotNone(res.on_policy_q_minus_v)
        assert res.on_policy_q_minus_v is not None
        self.assertGreaterEqual(res.on_policy_q_minus_v, -2.0)
        self.assertLessEqual(res.on_policy_q_minus_v, 2.0)

    def test_paired_ci_zero_var_falls_back_to_wilson(self) -> None:
        lo, hi = paired_score_ci_95([0.5] * 16)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        wlo, whi = paired_score_ci_95([1.0] * 16)
        self.assertLess(wlo, 1.0)
        self.assertGreater(whi - wlo, 0.01)

    def test_load_eval_net_roundtrip_v6_and_v7_locked(self) -> None:
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            p6 = Path(tmp) / "v6.safetensors"
            cfg6 = RetaimNetConfig(d_model=64, n_heads=4, n_layers=2, use_relu_sq=True, ffn_mult=2)
            net6 = RetaimNet(cfg6).eval()
            export_safetensors(net6.state_dict(), p6, cfg6)
            re6, arch6 = load_eval_net(p6, device)
            self.assertIsInstance(re6, RetaimNet)
            self.assertTrue(arch6)
            for k, v in net6.state_dict().items():
                self.assertTrue(torch.allclose(v, re6.state_dict()[k], atol=0.0, rtol=0.0), msg=f"v6 mismatch: {k}")

            p7 = Path(tmp) / "v7_locked.safetensors"
            cfg7 = RetaimNetV7Config.v7_locked(
                d_model=64,
                n_heads=4,
                n_layers=2,
                r0_d_model=32,
                r0_n_heads=2,
                r0_n_layers=1,
            )
            net7 = RetaimNetV7(cfg7).eval()
            export_safetensors_v7(net7.state_dict(), p7, cfg7)
            re7, arch7 = load_eval_net(p7, device)
            self.assertIsInstance(re7, RetaimNetV7)
            self.assertIn("v7", arch7)
            for k, v in net7.state_dict().items():
                self.assertTrue(torch.allclose(v, re7.state_dict()[k], atol=0.0, rtol=0.0), msg=f"v7 mismatch: {k}")

    def test_in_dist_stochastic_multidepth_markout_cpu(self) -> None:
        meta_path = Path(__file__).resolve().parents[2] / "decks" / "meta.toml"
        device = torch.device("cpu")
        net = RetaimNetV7(RetaimNetV7Config(d_model=64, n_heads=4, n_layers=2)).eval()
        qv = measure_on_policy_1ply_markout(
            net,
            device,
            str(meta_path),
            num_roots=12,
            seed=19,
            amp_dtype=None,
            warmup_steps=(4, 8),
            stochastic_warmup=True,
            v9_curriculum=True,
            sharp_decks_path=str(meta_path),
            v9_slice_probs=(0.30, 0.05, 0.45, 0.20),
            v9_sharp_mirror_prob=0.5,
            independent_envs=True,
        )
        self.assertIsNotNone(qv)
        assert qv is not None
        self.assertGreaterEqual(qv, -2.0)
        self.assertLessEqual(qv, 2.0)

    def test_smoke_roll_dice_count_six_cpu(self) -> None:
        meta_path = Path(__file__).resolve().parents[2] / "decks" / "meta.toml"
        device = torch.device("cpu")
        net_a = RetaimNet(RetaimNetConfig(d_model=64, n_heads=4, n_layers=2)).eval()
        net_b = RetaimNetV7(RetaimNetV7Config(d_model=64, n_heads=4, n_layers=2)).eval()
        res = run_cuda_arena_pool(
            net_a,
            net_b,
            device,
            str(meta_path),
            "meta_6dice",
            num_games=4,
            seed=11,
            amp_dtype=None,
            max_steps=32,
            roll_dice_count=6,
        )
        self.assertEqual(res.total_games, 4)
        self.assertEqual(res.a_2_0 + res.split_1_1 + res.a_0_2, 2)
        from retaim_train import _retaim_native as native
        from retaim_train.eval import _alloc_eval_host

        env = native.PyBatchEnv.paired_eval(2, 11, str(meta_path))
        self.assertEqual(env.roll_dice_count, 8)
        with self.assertRaises(ValueError):
            env.set_roll_dice_count(0)
        with self.assertRaises(ValueError):
            env.set_roll_dice_count(17)
        env.set_roll_dice_count(6)
        self.assertEqual(env.roll_dice_count, 6)
        buf, ptrs = _alloc_eval_host(2)
        env.encode_all_into_ptrs(ptrs)
        for _ in range(8):
            if env.phase_tag(0) == 2:  # Roll
                break
            acts = torch.tensor(
                [int(buf["mask"][i].argmax().item()) for i in range(2)], dtype=torch.int64
            )
            env.step_range_into_ptrs(0, 2, acts.data_ptr(), True, ptrs)
        self.assertEqual(env.phase_tag(0), 2)
        self.assertAlmostEqual(float(buf["obs"][0, 16].item()), 6.0 / 16.0, places=5)
        with self.assertRaises(ValueError):
            run_cuda_arena_pool(
                net_a,
                net_b,
                device,
                str(meta_path),
                "bad_dice",
                num_games=2,
                roll_dice_count=0,
            )


if __name__ == "__main__":
    unittest.main()
