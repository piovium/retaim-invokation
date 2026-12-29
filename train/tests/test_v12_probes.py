# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for Wave-2 v12 probe helpers (`MultiSlotPfspManager`, `select_card_entropy_floor_loss`)."""

from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_TRAIN_ROOT = Path(__file__).resolve().parents[1]
if str(_TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAIN_ROOT))

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

from tests.test_v6_rl_core import _ensure_native_stub_if_missing


def _load_v12_modules():
    _ensure_native_stub_if_missing()
    from retaim_train import pfsp, v12_probes

    return pfsp, v12_probes


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestMultiSlotPfspManager(unittest.TestCase):
    def setUp(self) -> None:
        self.pfsp, self.v12 = _load_v12_modules()

    def test_config_defaults_and_validation(self) -> None:
        cfg = self.v12.V12ProbeConfig()
        cfg.validate()
        self.assertEqual(cfg.active_opps, 1)
        self.assertEqual(cfg.select_ent_floor, 0.0)
        self.assertEqual(cfg.deck_temp_alpha, 1.0)
        self.assertFalse(cfg.min_char_card_floor)
        self.assertEqual(cfg.cross_slice_sharp_prob, 0.0)

        with self.assertRaises(ValueError):
            self.v12.V12ProbeConfig(active_opps=0).validate()
        with self.assertRaises(ValueError):
            self.v12.V12ProbeConfig(active_opps=5).validate()
        with self.assertRaises(ValueError):
            self.v12.V12ProbeConfig(select_ent_floor=-0.1).validate()
        with self.assertRaises(ValueError):
            self.v12.V12ProbeConfig(cross_slice_sharp_prob=1.5).validate()

    def test_partition_pfsp_slices_exact_cover(self) -> None:
        self.assertEqual(self.v12.partition_pfsp_slices(0, 4), [])
        self.assertEqual(self.v12.partition_pfsp_slices(10, 0), [])
        self.assertEqual(
            self.v12.partition_pfsp_slices(10, 4),
            [(0, 3), (3, 6), (6, 8), (8, 10)],
        )
        self.assertEqual(
            self.v12.partition_pfsp_slices(2, 4),
            [(0, 1), (1, 2)],
        )

    def test_manager_partition_attribution_and_shadow_infer(self) -> None:
        pool = self.pfsp.StratifiedPfspPool(max_total=12)
        pool.recent = [
            self.pfsp.PfspEntry(i + 1, (i + 1) * 100, {"w": torch.tensor([float(i)])}, ema_wr=0.5, games=0.0)
            for i in range(6)
        ]
        created_nets: list[dict[str, int]] = []

        def _make_net() -> dict[str, int]:
            net = {"idx": len(created_nets)}
            created_nets.append(net)
            return net

        mgr = self.v12.MultiSlotPfspManager(
            max_slots=4,
            pfsp_envs_total=10,
            primary_opp_net=_make_net(),
            net_factory=_make_net,
            switch_every=2,
        )
        rng = random.Random(42)
        with patch.object(self.v12, "copy_state_into_net_") as mock_copy:
            ids = mgr.refresh(pool, rng, update_idx=0, start_update=0)
            self.assertEqual(len(ids), 4)
            self.assertEqual(len(set(ids)), 4)
            self.assertEqual(len(created_nets), 4)
            self.assertEqual(mock_copy.call_count, 4)
            self.assertEqual(mgr.slot_slices, [(0, 3), (3, 6), (6, 8), (8, 10)])

            # Non-switch update keeps exact same active slots without copying weights.
            ids_same = mgr.refresh(pool, rng, update_idx=1, start_update=0)
            self.assertEqual(ids_same, ids)
            self.assertEqual(mock_copy.call_count, 4)

        # Record wins exclusively on slot 0 (envs 0, 1) and losses exclusively on slot 3 (env 9).
        e0 = pool.find_by_id(ids[0])
        e3 = pool.find_by_id(ids[3])
        assert e0 is not None and e3 is not None
        updated = mgr.record_env_outcomes(
            pool,
            pfsp_env_indices=[0, 1, 9],
            learner_scores=[1.0, 1.0, 0.0],
            is_focus_flags=[True, False, False],
        )
        self.assertEqual(updated, {ids[0]: 2, ids[3]: 1})
        self.assertAlmostEqual(e0.ema_wr, 1.0, places=6)
        self.assertAlmostEqual(e0.games, 2.0, places=6)
        self.assertAlmostEqual(e0.focus_games, 1.0, places=6)
        self.assertAlmostEqual(e3.ema_wr, 0.0, places=6)
        self.assertAlmostEqual(e3.games, 1.0, places=6)

        # Shadow inference loops cleanly over each active contiguous slice.
        infer_calls = mgr.run_shadow_infer_by_slice(lambda net, s, e: (net["idx"], e - s))
        self.assertEqual(
            infer_calls,
            [
                (0, 3, (0, 3)),
                (3, 6, (1, 3)),
                (6, 8, (2, 2)),
                (8, 10, (3, 2)),
            ],
        )

    def test_single_slot_reuses_primary_net_with_zero_extra_alloc(self) -> None:
        pool = self.pfsp.StratifiedPfspPool(max_total=8)
        pool.recent = [self.pfsp.PfspEntry(1, 100, {}, ema_wr=0.5, games=0.0)]
        primary = {"primary": True}
        extra_calls = 0

        def _factory():
            nonlocal extra_calls
            extra_calls += 1
            return {"primary": False}

        mgr = self.v12.MultiSlotPfspManager(
            max_slots=1,
            pfsp_envs_total=8,
            primary_opp_net=primary,
            net_factory=_factory,
        )
        with patch.object(self.v12, "copy_state_into_net_"):
            ids = mgr.refresh(pool, random.Random(0))
        self.assertEqual(ids, [1])
        self.assertEqual(extra_calls, 0)
        self.assertIs(mgr.net_for_slot(0), primary)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestSelectCardEntropyFloorLoss(unittest.TestCase):
    def setUp(self) -> None:
        _, self.v12 = _load_v12_modules()

    def test_zero_coef_and_empty_select_batch_are_finite_zero_with_zero_grad(self) -> None:
        logits = torch.randn(4, 122, requires_grad=True)
        mask_no_select = torch.zeros(4, 122)
        mask_no_select[:, 3:6] = 1.0  # regular skill actions only
        mask_no_select[3, 116] = 1.0  # forced single SelectCard (count == 1 -> excluded)

        loss0 = self.v12.select_card_entropy_floor_loss(logits, mask_no_select, floor_coef=0.0)
        self.assertTrue(torch.isfinite(loss0))
        self.assertEqual(loss0.item(), 0.0)

        loss_empty = self.v12.select_card_entropy_floor_loss(
            logits, mask_no_select, floor_coef=0.05, target_ent_ratio=0.5
        )
        self.assertTrue(torch.isfinite(loss_empty))
        self.assertEqual(loss_empty.item(), 0.0)
        loss_empty.backward()
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad.abs().max().item(), 0.0)

    def test_grad_only_on_multi_option_select_rows(self) -> None:
        logits = torch.zeros(3, 122, requires_grad=True)
        with torch.no_grad():
            # Make row 1 (SelectCard with 3 options) strongly peaked so entropy < max.
            logits[1, 116] = 4.0
            logits[1, 117] = 0.0
            logits[1, 118] = -2.0
        mask = torch.zeros(3, 122)
        mask[0, 0:4] = 1.0  # non-select row
        mask[1, 116:119] = 1.0  # SelectCard row with 3 options -> included
        mask[2, 116] = 1.0  # SelectCard row with 1 option -> excluded

        # Pure entropy bonus (`target_ent_ratio=0.0`): negative of mean entropy.
        loss = self.v12.select_card_entropy_floor_loss(logits, mask, floor_coef=0.1, target_ent_ratio=0.0)
        self.assertTrue(torch.isfinite(loss))
        self.assertLess(loss.item(), 0.0)
        loss.backward()
        assert logits.grad is not None
        self.assertEqual(logits.grad[0].abs().max().item(), 0.0)
        self.assertEqual(logits.grad[2].abs().max().item(), 0.0)
        self.assertGreater(logits.grad[1, 116:119].abs().sum().item(), 1e-4)
        # Minimizing loss should lower the peaked option's logit (positive grad).
        self.assertGreater(logits.grad[1, 116].item(), 0.0)
        # Non-select columns on row 1 have strictly zero grad.
        self.assertEqual(logits.grad[1, :116].abs().max().item(), 0.0)
        self.assertEqual(logits.grad[1, 121].abs().max().item(), 0.0)

    def test_hinge_target_ratio_zero_when_uniform_and_positive_when_collapsed(self) -> None:
        mask = torch.zeros(2, 122)
        mask[:, 116:120] = 1.0  # 4 legal select options (max H = log(4))

        # Uniform policy: H == log(4) > 0.7 * log(4) -> hinge loss == 0.
        logits_u = torch.zeros(2, 122, requires_grad=True)
        loss_u = self.v12.select_card_entropy_floor_loss(
            logits_u, mask, floor_coef=0.2, target_ent_ratio=0.7
        )
        self.assertAlmostEqual(loss_u.item(), 0.0, places=6)

        # Collapsed policy: H << 0.7 * log(4) -> hinge loss > 0.
        logits_c = torch.zeros(2, 122, requires_grad=True)
        with torch.no_grad():
            logits_c[:, 116] = 10.0
        loss_c = self.v12.select_card_entropy_floor_loss(
            logits_c, mask, floor_coef=0.2, target_ent_ratio=0.7
        )
        expected = 0.2 * 0.7 * math.log(4.0)
        self.assertAlmostEqual(loss_c.item(), expected, places=3)


if __name__ == "__main__":
    unittest.main()
