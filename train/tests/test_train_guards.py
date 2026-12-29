# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import unittest

import torch
from torch import nn

from retaim_train.train import (
    TrainConfig,
    _check_nan_skips_abort,
    _fp8_module_filter,
    _record_nan_grad_skip,
    _warn_dead_focus_ratio,
    _zero_sync_step_optimizers,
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


if __name__ == "__main__":
    unittest.main()
