# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import unittest

import torch
from torch import nn

from retaim_train.health_gate import RedoDeadFfnMonitor
from retaim_train.train import (
    TrainConfig,
    _check_nan_skips_abort,
    _fp8_module_filter,
    _record_nan_grad_skip,
    _warn_dead_focus_ratio,
    _zero_sync_step_optimizers,
    validate_train_cfg,
)


class TrainGuardsTest(unittest.TestCase):
    def test_fp8_module_filter_exempts_relu_sq_down_proj_and_non_block_layers(self) -> None:
        lin_384 = nn.Linear(384, 384, bias=False)
        lin_128 = nn.Linear(128, 128, bias=False)
        lin_300 = nn.Linear(300, 300, bias=False)

        self.assertFalse(_fp8_module_filter(lin_384, "blocks.0.relu_fc2", use_relu_sq=True))
        self.assertFalse(_fp8_module_filter(lin_384, "blocks.0.ffn_down", use_relu_sq=True))
        self.assertTrue(_fp8_module_filter(lin_384, "blocks.0.relu_fc2", use_relu_sq=False))
        self.assertTrue(_fp8_module_filter(lin_384, "blocks.0.relu_fc1", use_relu_sq=True))
        self.assertTrue(_fp8_module_filter(lin_384, "blocks.0.o_proj", use_relu_sq=True))
        self.assertFalse(_fp8_module_filter(lin_384, "head.policy", use_relu_sq=True))
        self.assertFalse(_fp8_module_filter(lin_384, "r0.blocks.0.relu_fc1", use_relu_sq=True))
        self.assertFalse(_fp8_module_filter(lin_128, "blocks.0.o_proj", use_relu_sq=True))
        self.assertFalse(_fp8_module_filter(lin_300, "blocks.0.o_proj", use_relu_sq=True))
        self.assertFalse(_fp8_module_filter(nn.RMSNorm(384), "blocks.0.norm", use_relu_sq=True))

    def test_nan_skip_helpers_track_ppo_and_ppg_and_abort_at_limit(self) -> None:
        nan_count_gpu = torch.zeros((), dtype=torch.int32)
        # Finite PPO grads leave counter at 0 and return True
        self.assertTrue(bool(_record_nan_grad_skip(nan_count_gpu, torch.tensor(0.5)).item()))
        self.assertEqual(_check_nan_skips_abort(nan_count_gpu, update=1), 0)
        # Cumulative PPO (2) + PPG (2) stays below abort limit (5)
        self.assertFalse(bool(_record_nan_grad_skip(nan_count_gpu, torch.tensor(float("nan"))).item()))
        self.assertFalse(bool(_record_nan_grad_skip(nan_count_gpu, torch.tensor(float("inf"))).item()))
        self.assertEqual(_check_nan_skips_abort(nan_count_gpu, update=2), 2)
        self.assertFalse(bool(_record_nan_grad_skip(nan_count_gpu, torch.tensor(float("-inf"))).item()))
        self.assertFalse(bool(_record_nan_grad_skip(nan_count_gpu, torch.tensor(float("nan"))).item()))
        self.assertEqual(_check_nan_skips_abort(nan_count_gpu, update=2), 4)
        # 5th non-finite grad triggers fail-closed abort
        self.assertFalse(bool(_record_nan_grad_skip(nan_count_gpu, torch.tensor(float("nan"))).item()))
        with self.assertRaisesRegex(RuntimeError, "5 non-finite grad skips"):
            _check_nan_skips_abort(nan_count_gpu, update=2)

    def test_warn_dead_focus_ratio(self) -> None:
        self.assertIsNone(_warn_dead_focus_ratio(TrainConfig(v9_curriculum=True, focus_ratio=0.85)))
        self.assertIsNone(_warn_dead_focus_ratio(TrainConfig(v9_curriculum=False, focus_ratio=0.25)))
        msg = _warn_dead_focus_ratio(TrainConfig(v9_curriculum=True, focus_ratio=0.25))
        assert msg is not None
        self.assertIn("--focus-ratio=0.25", msg)
        self.assertIn("v9_curriculum=True", msg)

    def test_zero_sync_step_optimizers_lockstep_and_cleanup(self) -> None:
        from retaim_train.sliced_soap import SlicedSOAP

        p = nn.Parameter(torch.randn(12, 4))
        p_init = p.detach().clone()
        opt = SlicedSOAP([{"params": [p], "slice_dim0": 3}], lr=1e-2)
        p.grad = torch.full_like(p, float("nan"))
        _zero_sync_step_optimizers(
            [opt],
            torch.ones((), dtype=torch.float32),
            grad_scale=torch.ones((), dtype=torch.float32),
        )
        self.assertTrue(torch.equal(p.detach(), p_init))
        self.assertFalse(hasattr(opt, "found_inf"))
        self.assertFalse(hasattr(opt, "grad_scale"))

        non_amp_opt = torch.optim.AdamW([p], fused=False)
        with self.assertRaisesRegex(RuntimeError, "does not support device-side found_inf"):
            _zero_sync_step_optimizers(
                [opt, non_amp_opt],
                torch.zeros((), dtype=torch.float32),
            )
        self.assertFalse(hasattr(opt, "found_inf"))
        self.assertFalse(hasattr(non_amp_opt, "found_inf"))

    def test_validate_train_cfg_wave1a_guards(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_precond_dim"):
            validate_train_cfg(TrainConfig(max_precond_dim=-1))
        with self.assertRaisesRegex(ValueError, "def_mc_max_pending"):
            validate_train_cfg(TrainConfig(def_mc_max_pending=0))
        # Blocks N=4096 even with smaller minibatch (11.18+ GiB > 10 GiB)
        with self.assertRaisesRegex(ValueError, "gpu_deferred_mc=True"):
            validate_train_cfg(
                TrainConfig(
                    deferred_mc_value=True,
                    gpu_deferred_mc=True,
                    num_envs=4096,
                    rollout_steps=128,
                    minibatch_size=16384,
                    def_mc_max_pending=256,
                    precision="bf16",
                )
            )
        # Blocks FP32 N=2048 P=512 (15.65+ GiB > 10 GiB)
        with self.assertRaisesRegex(ValueError, "gpu_deferred_mc=True"):
            validate_train_cfg(
                TrainConfig(
                    deferred_mc_value=True,
                    gpu_deferred_mc=True,
                    num_envs=2048,
                    rollout_steps=128,
                    def_mc_max_pending=512,
                    precision="f32",
                )
            )
        # Allows BF16 N=2048 P=256 and P=512 (<= 10 GiB peak)
        validate_train_cfg(
            TrainConfig(
                deferred_mc_value=True,
                gpu_deferred_mc=True,
                num_envs=2048,
                rollout_steps=128,
                def_mc_max_pending=256,
                precision="bf16",
                use_critic_opp_hand=True,
                ppg_deferred_anchor=True,
            )
        )
        validate_train_cfg(
            TrainConfig(
                deferred_mc_value=True,
                gpu_deferred_mc=True,
                num_envs=2048,
                rollout_steps=128,
                def_mc_max_pending=512,
                precision="bf16",
                use_critic_opp_hand=True,
                ppg_deferred_anchor=True,
            )
        )

    def test_ppg_aux_raw_signature_matches_compute_ppg_aux_loss(self) -> None:
        import inspect
        from pathlib import Path

        from retaim_train.train import _compute_ppg_aux_loss

        ppg_sig = inspect.signature(_compute_ppg_aux_loss)
        self.assertNotIn("select_ent_floor", ppg_sig.parameters)
        self.assertNotIn("select_ent_target_ratio", ppg_sig.parameters)
        train_src = Path(__file__).resolve().parents[1] / "retaim_train" / "train.py"
        text = train_src.read_text(encoding="utf-8")
        idx = text.index("def _ppg_aux_raw(")
        block = text[idx : text.index("raw_model = model._orig_mod", idx)]
        self.assertNotIn("select_ent_floor", block)
        self.assertNotIn("select_ent_target_ratio", block)

    def test_redo_dead_ffn_monitor_readonly(self) -> None:
        class _DummyReluBlk(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.relu_fc1 = nn.Linear(4, 4, bias=False)
                with torch.no_grad():
                    self.relu_fc1.weight.zero_()
                    # Half of neurons strictly active, half strictly dead
                    self.relu_fc1.weight[0, 0] = 1.0
                    self.relu_fc1.weight[1, 1] = 1.0

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.relu(self.relu_fc1(x)).square()

        class _DummySwiGluBlk(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_up = nn.Linear(4, 8, bias=False)
                with torch.no_grad():
                    self.gate_up.weight.zero_()
                    self.gate_up.weight[0, 0] = 1.0
                    self.gate_up.weight[4, 0] = 1.0  # unit 0 active; units 1,2,3 dead

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                g, u = self.gate_up(x).chunk(2, dim=-1)
                return torch.nn.functional.silu(g) * u

        class _DummyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList([_DummyReluBlk(), _DummySwiGluBlk()])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for b in self.blocks:
                    _ = b(x)
                return x

        m = _DummyModel()
        w0_before = m.blocks[0].relu_fc1.weight.detach().clone()
        w1_before = m.blocks[1].gate_up.weight.detach().clone()
        x = torch.ones((8, 4))
        with RedoDeadFfnMonitor(m) as mon:
            _ = m(x)
        # 2/4 dead in blk0 + 3/4 dead in blk1 = 5/8 = 62.5%
        self.assertAlmostEqual(mon.dead_pct, 62.5, places=3)
        # 100% read-only: zero weight mutations and hooks removed
        self.assertTrue(torch.equal(m.blocks[0].relu_fc1.weight, w0_before))
        self.assertTrue(torch.equal(m.blocks[1].gate_up.weight, w1_before))
        self.assertEqual(len(m.blocks[0].relu_fc1._forward_hooks), 0)
        self.assertEqual(len(m.blocks[1].gate_up._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
