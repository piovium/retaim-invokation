# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CPU unit tests for v6.0 clean RL core helpers, PFSP fixes, and SlicedMuon.

Runs without CUDA or a compiled `_retaim_native` extension (lightweight stubs are injected
only when `_retaim_native` is absent from the environment).
"""

from __future__ import annotations

import copy
import importlib.util
import math
import random
import sys
import types
import unittest
from pathlib import Path

_TRAIN_ROOT = Path(__file__).resolve().parents[1]
if str(_TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAIN_ROOT))

try:
    import torch
    from torch import nn

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


def _ensure_native_stub_if_missing() -> None:
    """Allow importing `pfsp`, `eval`, and `train` on CPU dev hosts without `_retaim_native`."""
    if "retaim_train" in sys.modules:
        return
    try:
        if importlib.util.find_spec("retaim_train._retaim_native") is not None:
            return
    except ImportError:
        sys.modules.pop("retaim_train", None)

    pkg = types.ModuleType("retaim_train")
    pkg.__path__ = [str(_TRAIN_ROOT / "retaim_train")]
    sys.modules["retaim_train"] = pkg

    native_stub = types.ModuleType("retaim_train._retaim_native")
    native_stub.ARCH_NAME = "v9.0-gts-core-g144"
    native_stub.VOCAB_HASH_HEX = "0" * 16
    native_stub.ACTOR_OBS_DIM = 2448
    native_stub.GLOBAL_FEAT_DIM = 144
    native_stub.NUM_ENTITY_TOKENS = 96
    native_stub.CORE_TOKENS = 32
    native_stub.CONTEXT_TOKENS = 64
    native_stub.TOKEN_FEAT_DIM = 24
    native_stub.CHAR_EQUIP_SLOTS = 24
    native_stub.PRIVILEGED_DIM = 64
    native_stub.ACTION_SPACE_SIZE = 122
    native_stub.NUM_REROLL_PRESETS = 16
    native_stub.PLAY_TARGETS_PER_CARD = 5
    native_stub.VOCAB_SIZE = 8192
    native_stub.DENSE_VOCAB_SIZE = 5400
    native_stub.STATIC_SEM_DIM = 64
    native_stub.HL_NUM_BINS = 31
    native_stub.HL_VMIN = -1.5
    native_stub.HL_VMAX = 1.5
    native_stub.MY_CHARS_TOK_START = 0
    native_stub.OPP_CHARS_TOK_START = 3
    native_stub.MY_HANDS_TOK_START = 6
    native_stub.ACTIVE_SKILLS_TOK_START = 16
    native_stub.MY_SUPPORTS_TOK_START = 21
    native_stub.OPP_SUMMONS_TOK_START = 25
    native_stub.GLOBAL_CLS_TOK_IDX = 29
    native_stub.REGISTER_TOK_IDX = 31
    native_stub.HAND_BANK_FEAT_START = 14
    native_stub.HAND_BANK_FEAT_END = 19
    native_stub.SELECT_CANDS_TOK_START = 32
    native_stub.MY_SUMMONS_TOK_START = 37
    native_stub.OPP_KNOWN_HAND_TOK_START = 77
    native_stub.MAX_OPP_KNOWN_HAND = 4
    native_stub.OPP_DECK_TOK_IDX = 95
    native_stub.SAFETENSORS_DIMS_STR = "2448,96,24,122,64,64"
    native_stub.upstream_info = lambda: ("stub", "stub")
    native_stub.hl_bin_centers = lambda: [0.0] * 31
    native_stub.dense_to_vocab_lut = lambda: [0] * 5400
    native_stub.static_sem_table = lambda: [0.0] * (8192 * 64)
    sys.modules["retaim_train._retaim_native"] = native_stub

    if importlib.util.find_spec("safetensors") is None:
        st_pkg = types.ModuleType("safetensors")
        st_pkg.safe_open = lambda *_a, **_kw: None
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.load_file = lambda *_a, **_kw: {}
        st_torch.save_file = lambda *_a, **_kw: None
        sys.modules["safetensors"] = st_pkg
        sys.modules["safetensors.torch"] = st_torch


def _load_modules():
    _ensure_native_stub_if_missing()
    from retaim_train import pfsp, sliced_muon
    from retaim_train import train as train_mod

    return sliced_muon, pfsp, train_mod


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestSlicedMuon(unittest.TestCase):
    def setUp(self) -> None:
        self.sm, _, _ = _load_modules()

    def test_sliced_qkv_matches_independent_matrices(self) -> None:
        torch.manual_seed(0)
        d = 16
        base = torch.randn(3 * d, d, dtype=torch.float32)

        p_fused = nn.Parameter(base.clone())
        opt_fused = self.sm.SlicedMuon(
            [{"params": [p_fused], "slice_dim0": 3}],
            lr=1e-2,
            momentum=0.95,
            weight_decay=1e-3,
            nesterov=True,
            ns_steps=5,
        )

        p_parts = [nn.Parameter(c.clone()) for c in base.chunk(3, dim=0)]
        opt_parts = self.sm.SlicedMuon(
            [{"params": p_parts, "slice_dim0": 1}],
            lr=1e-2,
            momentum=0.95,
            weight_decay=1e-3,
            nesterov=True,
            ns_steps=5,
        )

        for _ in range(3):
            g = torch.randn_like(base)
            p_fused.grad = g.clone()
            for p_i, g_i in zip(p_parts, g.chunk(3, dim=0)):
                p_i.grad = g_i.clone()
            opt_fused.step()
            opt_parts.step()

        recombined = torch.cat([p.detach() for p in p_parts], dim=0)
        max_diff = (p_fused.detach() - recombined).abs().max().item()
        self.assertLess(max_diff, 1e-5)

    def test_sliced_kv_matches_independent_matrices(self) -> None:
        torch.manual_seed(1)
        d = 12
        base = torch.randn(2 * d, d, dtype=torch.float32)

        p_fused = nn.Parameter(base.clone())
        opt_fused = self.sm.SlicedMuon(
            [{"params": [p_fused], "slice_dim0": 2}],
            lr=5e-3,
            momentum=0.9,
            weight_decay=0.0,
            nesterov=True,
            ns_steps=5,
        )

        p_parts = [nn.Parameter(c.clone()) for c in base.chunk(2, dim=0)]
        opt_parts = self.sm.SlicedMuon(
            [{"params": p_parts, "slice_dim0": 1}],
            lr=5e-3,
            momentum=0.9,
            weight_decay=0.0,
            nesterov=True,
            ns_steps=5,
        )

        g = torch.randn_like(base)
        p_fused.grad = g.clone()
        for p_i, g_i in zip(p_parts, g.chunk(2, dim=0)):
            p_i.grad = g_i.clone()
        opt_fused.step()
        opt_parts.step()

        recombined = torch.cat([p.detach() for p in p_parts], dim=0)
        max_diff = (p_fused.detach() - recombined).abs().max().item()
        self.assertLess(max_diff, 1e-5)

    def test_non_square_and_indivisible_fallback(self) -> None:
        torch.manual_seed(2)
        shapes = [(32, 16), (16, 32), (24, 88), (10, 8)]
        params = [nn.Parameter(torch.randn(r, c, dtype=torch.float32)) for r, c in shapes]
        opt = self.sm.SlicedMuon(
            [
                {"params": params[:3], "slice_dim0": 1},
                {"params": params[3:], "slice_dim0": 3},  # indivisible -> fallback to whole matrix
            ],
            lr=1e-2,
            momentum=0.95,
            weight_decay=1e-2,
        )
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()
        for p in params:
            self.assertTrue(torch.isfinite(p).all())

    def test_matches_torch_muon_match_rms_adamw(self) -> None:
        if not hasattr(torch.optim, "Muon"):
            self.skipTest("torch.optim.Muon not available in this PyTorch version")
        for seed, shape in ((11, (384, 384)), (12, (384, 1152)), (13, (1152, 384))):
            torch.manual_seed(seed)
            base = torch.randn(shape)
            grad = torch.randn(shape)
            p_sliced = nn.Parameter(base.clone())
            p_ref = nn.Parameter(base.clone())
            p_sliced.grad = grad.clone()
            p_ref.grad = grad.clone()
            lr = 2.5e-4
            momentum = 0.95
            weight_decay = 1e-3
            opt_sliced = self.sm.SlicedMuon(
                [{"params": [p_sliced], "slice_dim0": 1}],
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                nesterov=True,
                ns_steps=5,
            )
            opt_ref = torch.optim.Muon(
                [p_ref],
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                nesterov=True,
                ns_steps=5,
                adjust_lr_fn="match_rms_adamw",
            )
            opt_sliced.step()
            opt_ref.step()
            max_abs_diff = (p_sliced.detach() - p_ref.detach()).abs().max().item()
            dp_sliced = p_sliced.detach() - base
            dp_ref = p_ref.detach() - base
            rel_rms = ((dp_sliced - dp_ref).norm() / dp_ref.norm().clamp_min(1e-12)).item()
            self.assertLess(max_abs_diff, 1e-4, f"shape={shape} max_abs_diff={max_abs_diff:.3e} rel_rms={rel_rms:.3e}")
            self.assertLess(rel_rms, 2e-2, f"shape={shape} max_abs_diff={max_abs_diff:.3e} rel_rms={rel_rms:.3e}")

    def test_build_param_groups_and_coverage(self) -> None:
        d = 64

        class _DummyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.qkv = nn.Linear(d, 3 * d, bias=False)
                self.o_proj = nn.Linear(d, d, bias=False)
                self.cross_q = nn.Linear(d, d, bias=False)
                self.cross_o = nn.Linear(d, d, bias=False)
                self.relu_fc1 = nn.Linear(d, 3 * d, bias=False)
                self.relu_fc2 = nn.Linear(3 * d, d, bias=False)

        class _DummyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.id_emb = nn.Embedding(128, 32)
                self.core_pos_emb = nn.Embedding(32, d)
                self.ctx_pos_emb = nn.Embedding(64, d)
                self.global_fc = nn.Linear(64, d, bias=True)
                self.token_fc = nn.Linear(88, d, bias=False)
                self.char_equip_fc = nn.Linear(64, d, bias=False)
                self.cross_kv = nn.Linear(d, 2 * d, bias=False)
                self.blocks = nn.ModuleList([_DummyBlock(), _DummyBlock()])
                self.ctx_fc = nn.Linear(3 * d, d, bias=True)
                self.ptr_switch = nn.Linear(d, 1, bias=False)
                self.ptr_card_q = nn.Linear(d, 32, bias=False)
                self.ptr_my_char_k = nn.Linear(d, 32, bias=False)
                self.head_meta = nn.Linear(d, 23, bias=True)
                self.critic_fc1 = nn.Linear(d + 64, d, bias=True)
                self.critic_hl = nn.Linear(d, 31, bias=True)
                self.pwin_fc1 = nn.Linear(d, d // 2, bias=True)
                self.pwin_fc2 = nn.Linear(d // 2, 1, bias=True)
                self.belief_fc1 = nn.Linear(d, d, bias=True)
                self.belief_fc2 = nn.Linear(d, 64, bias=True)
                self.aux_eor_hp = nn.Linear(d, 1, bias=True)

        net = _DummyNet()
        muon_groups, adam_groups = self.sm.build_sliced_muon_param_groups(
            net, lr=2.5e-4, momentum=0.95, weight_decay=1e-3, adamw_lr=2.5e-4, adamw_wd=1e-3
        )
        by_slice = {g["slice_dim0"]: {id(p) for p in g["params"]} for g in muon_groups}
        self.assertIn(id(net.blocks[0].qkv.weight), by_slice[3])
        self.assertIn(id(net.cross_kv.weight), by_slice[2])
        self.assertIn(id(net.blocks[0].o_proj.weight), by_slice[1])
        self.assertIn(id(net.ctx_fc.weight), by_slice[1])
        self.assertIn(id(net.critic_fc1.weight), by_slice[1])
        self.assertIn(id(net.belief_fc1.weight), by_slice[1])

        adam_ids = {id(p) for g in adam_groups for p in g["params"]}
        for excluded in (
            net.id_emb.weight,
            net.core_pos_emb.weight,
            net.ctx_pos_emb.weight,
            net.global_fc.weight,
            net.global_fc.bias,
            net.token_fc.weight,
            net.char_equip_fc.weight,
            net.ptr_switch.weight,
            net.ptr_card_q.weight,
            net.ptr_my_char_k.weight,
            net.head_meta.weight,
            net.critic_hl.weight,
            net.pwin_fc1.weight,
            net.pwin_fc2.weight,
            net.belief_fc2.weight,
            net.aux_eor_hp.weight,
        ):
            self.assertIn(id(excluded), adam_ids)

        cov = self.sm.sliced_muon_coverage(net, muon_groups)
        self.assertEqual(cov["muon_params"] + cov["adamw_params"], cov["total_params"])
        self.assertGreater(cov["coverage_frac"], 0.70)

    def test_state_dict_roundtrip(self) -> None:
        torch.manual_seed(3)
        p1 = nn.Parameter(torch.randn(24, 8))
        opt1 = self.sm.SlicedMuon([{"params": [p1], "slice_dim0": 3}], lr=1e-2)
        for _ in range(2):
            p1.grad = torch.randn_like(p1)
            opt1.step()

        saved_p = p1.detach().clone()
        saved_opt = copy.deepcopy(opt1.state_dict())

        p2 = nn.Parameter(saved_p.clone())
        opt2 = self.sm.SlicedMuon([{"params": [p2], "slice_dim0": 3}], lr=1e-2)
        opt2.load_state_dict(saved_opt)

        g3 = torch.randn_like(p1)
        p1.grad = g3.clone()
        p2.grad = g3.clone()
        opt1.step()
        opt2.step()
        self.assertTrue(torch.equal(p1.detach(), p2.detach()))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestPfspV6(unittest.TestCase):
    def setUp(self) -> None:
        _, self.pfsp, _ = _load_modules()

    def test_record_batch_alpha_capped(self) -> None:
        entry = self.pfsp.PfspEntry(
            entry_id=1,
            global_steps=1000,
            cpu_state={},
            ema_wr=0.5,
            ema_focus_wr=0.5,
            ema_general_wr=0.5,
            games=20.0,
            focus_games=20.0,
        )
        # Note: prior general games == 0, so test general cap separately below.
        entry.record_batch(n_games=100, score_sum=100.0, n_focus=50, focus_score_sum=50.0)
        alpha_wr = (entry.ema_wr - 0.5) / 0.5
        alpha_focus = (entry.ema_focus_wr - 0.5) / 0.5
        self.assertAlmostEqual(alpha_wr, 0.15, places=12)
        self.assertAlmostEqual(alpha_focus, 0.15, places=12)

        entry_gen = self.pfsp.PfspEntry(
            entry_id=2,
            global_steps=2000,
            cpu_state={},
            ema_wr=0.5,
            ema_focus_wr=0.5,
            ema_general_wr=0.5,
            games=40.0,
            focus_games=10.0,
        )
        entry_gen.record_batch(n_games=200, score_sum=200.0, n_focus=0, focus_score_sum=0.0)
        alpha_gen = (entry_gen.ema_general_wr - 0.5) / 0.5
        self.assertLessEqual(alpha_gen, 0.15 + 1e-12)
        self.assertAlmostEqual(alpha_gen, 0.15, places=12)

        entry_mature = self.pfsp.PfspEntry(
            entry_id=3,
            global_steps=3000,
            cpu_state={},
            ema_wr=0.5,
            games=1000.0,
            focus_games=0.0,
        )
        entry_mature.record_batch(n_games=50, score_sum=50.0)
        self.assertAlmostEqual((entry_mature.ema_wr - 0.5) / 0.5, 0.15, places=12)

        entry_very_mature = self.pfsp.PfspEntry(
            entry_id=4,
            global_steps=50_000,
            cpu_state={},
            ema_wr=0.5,
            games=100_000.0,
            focus_games=0.0,
        )
        entry_very_mature.record_batch(n_games=1, score_sum=1.0)
        self.assertAlmostEqual((entry_very_mature.ema_wr - 0.5) / 0.5, 0.05, places=12)
        entry_very_mature.ema_wr = 0.5
        entry_very_mature.record_batch(n_games=50, score_sum=50.0)
        self.assertAlmostEqual((entry_very_mature.ema_wr - 0.5) / 0.5, 0.15, places=12)

    def test_exploiter_picks_lowest_ema_wr_without_focus(self) -> None:
        pool = self.pfsp.StratifiedPfspPool(max_total=8)
        pool.recent = [
            self.pfsp.PfspEntry(1, 100, {}, ema_wr=0.70, games=50.0, focus_games=0.0),
            self.pfsp.PfspEntry(2, 200, {}, ema_wr=0.25, games=50.0, focus_games=0.0),
            self.pfsp.PfspEntry(3, 300, {}, ema_wr=0.55, games=50.0, focus_games=0.0),
        ]
        rng = random.Random(0)
        idx = pool.sample_opponent(rng, exploiter_ratio=1.0, use_focus=False)
        self.assertEqual(idx, 1)
        self.assertEqual(pool.picks_exploiter, 1)

        # Even if `use_focus=True`, fallback to lowest `ema_wr` when `focus_games == 0`.
        idx_fb = pool.sample_opponent(rng, exploiter_ratio=1.0, use_focus=True)
        self.assertEqual(idx_fb, 1)
        self.assertEqual(pool.picks_exploiter, 2)

    def test_exploiter_prefers_focus_when_present(self) -> None:
        pool = self.pfsp.StratifiedPfspPool(max_total=8)
        pool.recent = [
            self.pfsp.PfspEntry(1, 100, {}, ema_wr=0.10, ema_focus_wr=0.50, games=50.0, focus_games=0.0),
            self.pfsp.PfspEntry(2, 200, {}, ema_wr=0.60, ema_focus_wr=0.30, games=50.0, focus_games=10.0),
            self.pfsp.PfspEntry(3, 300, {}, ema_wr=0.40, ema_focus_wr=0.45, games=50.0, focus_games=10.0),
        ]
        self.assertEqual(pool.pick_hardest_opponent(use_focus=True), 1)
        self.assertEqual(pool.pick_hardest_opponent(use_focus=False), 0)

    def test_pool_size_above_24_scales_reservoir_and_late_anchor_milestones(self) -> None:
        from unittest.mock import patch

        self.assertEqual(self.pfsp.PFSP_ANCHOR_SLOTS, 6)
        self.assertEqual(
            self.pfsp.PFSP_ANCHOR_MILESTONES,
            (100_000_000, 300_000_000, 700_000_000, 1_500_000_000, 2_500_000_000, 3_500_000_000),
        )
        rng = random.Random(0)
        with patch.object(self.pfsp, "_snapshot_cpu_state", return_value={}):
            # Large pool (max_total=32): 6 anchors + 6 recent + 20 reservoir = 32 (not capped at 24).
            big = self.pfsp.StratifiedPfspPool(max_total=32)
            for ms in self.pfsp.PFSP_ANCHOR_MILESTONES:
                big.push_snapshot(None, ms, 4_000_000_000, rng)
            self.assertEqual(len(big.anchors), 6)
            for i in range(40):
                big.push_snapshot(None, 3_600_000_000 + i, 4_000_000_000, rng)
            self.assertEqual(len(big.anchors), 6)
            self.assertEqual(len(big.recent), 6)
            self.assertEqual(len(big.reservoir), 20)
            self.assertEqual(len(big), 32)

            # Small pool (max_total=8): anchors capped at 4 so recent still has 4 slots.
            small = self.pfsp.StratifiedPfspPool(max_total=8)
            for ms in self.pfsp.PFSP_ANCHOR_MILESTONES:
                small.push_snapshot(None, ms, 4_000_000_000, rng)
            for i in range(10):
                small.push_snapshot(None, 3_600_000_000 + i, 4_000_000_000, rng)
            self.assertEqual(len(small.anchors), 4)
            self.assertEqual(len(small.recent), 4)
            self.assertEqual(len(small.reservoir), 0)
            self.assertEqual(len(small), 8)

    def test_resume_legacy_24_pool_trims_reservoir_for_late_anchors(self) -> None:
        from unittest.mock import patch

        rng = random.Random(0)
        pool = self.pfsp.StratifiedPfspPool(max_total=24)
        pool.anchors = [self.pfsp.PfspEntry(i + 1, (i + 1) * 100_000_000, {}) for i in range(4)]
        pool.reservoir = [self.pfsp.PfspEntry(100 + i, 500_000_000 + i, {}) for i in range(14)]
        pool.recent = [self.pfsp.PfspEntry(200 + i, 1_600_000_000 + i, {}) for i in range(6)]
        pool.next_id = 300
        pool.next_anchor_milestone = 4
        self.assertEqual(len(pool), 24)

        with patch.object(self.pfsp, "_snapshot_cpu_state", return_value={}):
            pool.push_snapshot(None, 2_500_000_000, 4_000_000_000, rng)
            self.assertEqual(len(pool.anchors), 5)
            self.assertEqual(len(pool.reservoir), 13)
            self.assertEqual(len(pool.recent), 6)
            self.assertEqual(len(pool), 24)
            self.assertEqual(pool.next_anchor_milestone, 5)

            pool.push_snapshot(None, 3_500_000_000, 4_000_000_000, rng)
            self.assertEqual(len(pool.anchors), 6)
            self.assertEqual(len(pool.reservoir), 12)
            self.assertEqual(len(pool.recent), 6)
            self.assertEqual(len(pool), 24)
            self.assertEqual(pool.next_anchor_milestone, 6)

    def test_sample_active_opponents_distinct_and_small_pools(self) -> None:
        self.assertEqual(self.pfsp.MAX_ACTIVE_PFSP_OPPS, 4)
        rng = random.Random(7)

        # Empty pool -> []
        empty = self.pfsp.StratifiedPfspPool(max_total=8)
        self.assertEqual(empty.sample_active_opponents(4, rng), [])

        # Small pools (1..3) return all entries with distinct IDs.
        for sz in (1, 2, 3):
            small = self.pfsp.StratifiedPfspPool(max_total=8)
            small.recent = [
                self.pfsp.PfspEntry(i + 1, (i + 1) * 100, {}, ema_wr=0.3 + 0.1 * i, games=20.0)
                for i in range(sz)
            ]
            picks = small.sample_active_opponents(4, rng)
            self.assertEqual(len(picks), sz)
            self.assertEqual(len({e.entry_id for e in picks}), sz)

        # Larger pool (6 entries): requesting 4 returns 4 distinct; requesting 8 caps at MAX_ACTIVE_PFSP_OPPS=4.
        pool = self.pfsp.StratifiedPfspPool(max_total=12)
        pool.recent = [
            self.pfsp.PfspEntry(i + 1, (i + 1) * 100, {}, ema_wr=0.2 + 0.1 * i, games=30.0)
            for i in range(6)
        ]
        picks4 = pool.sample_active_opponents(4, rng)
        self.assertEqual(len(picks4), 4)
        self.assertEqual(len({e.entry_id for e in picks4}), 4)
        picks_cap = pool.sample_active_opponents(8, rng)
        self.assertEqual(len(picks_cap), self.pfsp.MAX_ACTIVE_PFSP_OPPS)
        self.assertEqual(len({e.entry_id for e in picks_cap}), self.pfsp.MAX_ACTIVE_PFSP_OPPS)

        # Exploiter pick places hardest entry in slot 0 while keeping all picks distinct.
        picks_exp = pool.sample_active_opponents(4, rng, exploiter_ratio=1.0, use_focus=False)
        self.assertEqual(len(picks_exp), 4)
        self.assertEqual(picks_exp[0].entry_id, 1)
        self.assertEqual(len({e.entry_id for e in picks_exp}), 4)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestSchedulesAndPresets(unittest.TestCase):
    def setUp(self) -> None:
        _, _, self.train_mod = _load_modules()

    def test_compute_lr_wsd(self) -> None:
        peak = 2.5e-4
        lrs = [
            self.train_mod.compute_lr(i, 100, peak, warmup_updates=10, min_lr_frac=0.10, schedule="wsd")
            for i in range(100)
        ]
        self.assertAlmostEqual(lrs[0], peak * 0.1, places=12)
        self.assertAlmostEqual(lrs[9], peak, places=12)
        for i in range(10, 85):
            self.assertAlmostEqual(lrs[i], peak, places=12)
        self.assertAlmostEqual(lrs[85], peak, places=12)
        self.assertAlmostEqual(lrs[99], peak * 0.10, places=12)
        for i in range(85, 99):
            self.assertGreaterEqual(lrs[i], lrs[i + 1])

    def test_compute_lr_cosine(self) -> None:
        peak = 3e-4
        lrs = [
            self.train_mod.compute_lr(i, 100, peak, warmup_updates=10, min_lr_frac=0.10, schedule="cosine")
            for i in range(100)
        ]
        self.assertAlmostEqual(lrs[0], peak * 0.1, places=12)
        self.assertAlmostEqual(lrs[9], peak, places=12)
        for i in range(10, 99):
            self.assertGreaterEqual(lrs[i], lrs[i + 1])
        self.assertGreaterEqual(lrs[99], peak * 0.10)

    def test_compute_rnad_eta(self) -> None:
        for i in range(10):
            self.assertAlmostEqual(
                self.train_mod.compute_rnad_eta(i, 100, 0.025, None, 0.015, 0.004), 0.025, places=12
            )
        etas = [
            self.train_mod.compute_rnad_eta(i, 100, 0.025, 0.005, 0.015, 0.004)
            for i in range(100)
        ]
        self.assertAlmostEqual(etas[0], 0.025, places=12)
        for i in range(99):
            self.assertGreaterEqual(etas[i], etas[i + 1])
        self.assertAlmostEqual(etas[99], 0.005, delta=1e-4)

        # Equal start/end entropy does not divide by zero.
        flat_eta = self.train_mod.compute_rnad_eta(50, 100, 0.02, 0.005, 0.01, 0.01)
        self.assertTrue(math.isfinite(flat_eta))

    def test_presets_v6_prep_and_legacy_intact(self) -> None:
        v6 = self.train_mod.preset_config("blackwell-v6-prep")
        self.assertEqual(v6.num_envs, 2048)
        self.assertEqual(v6.rollout_steps, 128)
        self.assertEqual(v6.gamma, 1.0)
        self.assertEqual(v6.d_model, 384)
        self.assertEqual(v6.n_heads, 6)
        self.assertEqual(v6.n_layers, 6)
        self.assertEqual(v6.optimizer, "sliced-muon")
        self.assertTrue(v6.sp_only_value_loss)
        self.assertAlmostEqual(v6.pwin_z_weight, 0.75)
        self.assertEqual(v6.lr_schedule, "wsd")
        self.assertAlmostEqual(v6.reg_ema_tau, 0.02)
        self.assertAlmostEqual(v6.ent_coef, 0.015)
        self.assertAlmostEqual(v6.ent_coef_end, 0.004)
        self.assertAlmostEqual(v6.rnad_eta_end, 0.005)

        v5 = self.train_mod.preset_config("blackwell-384-l6")
        self.assertEqual(v5.num_envs, 4096)
        self.assertEqual(v5.rollout_steps, 64)
        self.assertEqual(v5.gamma, 0.999)
        self.assertEqual(v5.optimizer, "adamw")
        self.assertEqual(v5.lr_schedule, "cosine")
        self.assertFalse(v5.sp_only_value_loss)
        self.assertAlmostEqual(v5.pwin_z_weight, 0.50)
        self.assertAlmostEqual(v5.reg_ema_tau, 0.0)
        self.assertIsNone(v5.rnad_eta_end)
        self.assertIsNone(v5.ent_coef_end)

    def test_preset_blackwell_v6_fields(self) -> None:
        cfg = self.train_mod.preset_config("blackwell-v6")
        self.assertEqual(cfg.preset, "blackwell-v6")
        self.assertEqual(cfg.decks_path, "decks/universal_v6.toml")
        self.assertEqual(cfg.num_envs, 2048)
        self.assertEqual(cfg.rollout_steps, 128)
        self.assertEqual(cfg.minibatch_size, 16384)
        self.assertEqual(cfg.gamma, 1.0)
        self.assertEqual(cfg.d_model, 384)
        self.assertEqual(cfg.n_heads, 6)
        self.assertEqual(cfg.n_layers, 6)
        self.assertTrue(cfg.use_relu_sq)
        self.assertEqual(cfg.ffn_mult, 2)
        self.assertEqual(cfg.actor_h3_blocks, 0)
        self.assertEqual(cfg.critic_h3_blocks, 1)
        self.assertAlmostEqual(cfg.id_dropout, 0.0)
        self.assertEqual(cfg.optimizer, "adamw")
        self.assertAlmostEqual(cfg.lr, 2.5e-4)
        self.assertAlmostEqual(cfg.weight_decay, 1e-2)
        self.assertEqual(cfg.lr_schedule, "wsd")
        self.assertAlmostEqual(cfg.reg_ema_tau, 0.0)
        self.assertEqual(cfg.rnad_sync_every, 50)
        self.assertAlmostEqual(cfg.rnad_eta, 0.025)
        self.assertIsNone(cfg.rnad_eta_end)
        self.assertAlmostEqual(cfg.ent_coef, 0.015)
        self.assertIsNone(cfg.ent_coef_end)
        self.assertTrue(cfg.sp_only_value_loss)
        self.assertAlmostEqual(cfg.pwin_z_weight, 0.50)
        self.assertAlmostEqual(cfg.mutate_ratio, 0.15)
        self.assertAlmostEqual(cfg.mix_random, 0.05)
        self.assertEqual(cfg.total_updates, 5725)
        self.assertIsNone(cfg.blend_decks_path)
        self.assertAlmostEqual(cfg.blend_ratio, 0.0)

    def test_rnad_kl_uses_sp_denom_and_ent_dec_and_val_mask_ev(self) -> None:
        from retaim_train.model import ForwardAllOut

        B, A, HL = 4, 122, 31
        # Rows 0, 1: 8 legal actions (included in ent_dec); rows 2, 3: 2 legal actions (excluded).
        mask = torch.zeros((B, A), dtype=torch.float32)
        mask[0, :8] = 1.0
        mask[1, :8] = 1.0
        mask[2, :2] = 1.0
        mask[3, :2] = 1.0

        logits = torch.full((B, A), -1e9, dtype=torch.float32)
        logits[0, :8] = 0.0
        logits[1, :8] = 0.0
        logits[2, :2] = 0.0
        logits[3, :2] = 0.0
        log_probs = torch.log_softmax(logits, dim=1)

        # Frozen reg policy differs on self-play rows 0, 1 (`sp=[1,1,0,0]`, `lm=[1,1,1,1]`).
        reg_lp = torch.where(mask > 0.5, log_probs, torch.zeros_like(log_probs))
        reg_lp[0, :8] = log_probs[0, :8] - 1.0  # KL(p || reg) = 1.0 on row 0
        reg_lp[1, :8] = log_probs[1, :8] - 1.0  # KL(p || reg) = 1.0 on row 1

        # Value predictions match returns perfectly on sp rows 0..1, inverted on non-sp rows 2..3.
        ret = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32)
        hl_centers = torch.linspace(-1.5, 1.5, HL).view(1, HL)
        v_oracle_logits = torch.full((B, HL), -20.0, dtype=torch.float32)
        v_oracle_logits[0, 25] = 20.0  # +1.0 (matches ret[0])
        v_oracle_logits[1, 5] = 20.0   # -1.0 (matches ret[1])
        v_oracle_logits[2, 5] = 20.0   # -1.0 (wrong vs ret[2]=+1.0)
        v_oracle_logits[3, 25] = 20.0  # +1.0 (wrong vs ret[3]=-1.0)
        p_win_logit = torch.tensor([10.0, -10.0, -10.0, 10.0], dtype=torch.float32)

        class _DummyLossNet(nn.Module):
            def forward_all(self, obs, tok, eq, priv, m):
                return ForwardAllOut(
                    log_probs=log_probs.clone().requires_grad_(True),
                    v_oracle_logits=v_oracle_logits.clone().requires_grad_(True),
                    oracle_win_logit=torch.zeros((B,), requires_grad=True),
                    p_win_logit=p_win_logit.clone().requires_grad_(True),
                    belief_pred=torch.zeros((B, 64), requires_grad=True),
                    aux_eor_hp=torch.zeros((B,), requires_grad=True),
                    aux_eor_ko=torch.zeros((B, 2), requires_grad=True),
                    aux_char_surv=torch.zeros((B, 6), requires_grad=True),
                )

        tgt = torch.zeros((B, 9), dtype=torch.float32)
        tgt[:, 3] = ret
        tgt[:, 4] = torch.tensor([1.0, 0.0, 1.0, 0.0])
        tgt[:, 5] = torch.ones((B,))  # lm sum = 4
        tgt[:, 6] = torch.tensor([1.0, 1.0, 0.0, 0.0])  # sp sum = 2 (sp_denom=2, lm_denom=4)

        _, metrics = self.train_mod._compute_ppo_loss(
            _DummyLossNet(),
            torch.zeros((B, 10)),
            torch.zeros((B, 96), dtype=torch.int32),
            torch.zeros((B, 24), dtype=torch.int32),
            torch.zeros((B, 64)),
            mask,
            torch.zeros((B,), dtype=torch.int32),
            tgt,
            torch.full((B, HL), 1.0 / HL),
            torch.zeros((B, 2)),
            torch.zeros((B, 6)),
            reg_lp,
            torch.full((1, 32), 1.0 / 32.0),
            hl_centers,
            clip_coef=0.2,
            vf_coef=0.18,
            belief_coef=0.25,
            cur_ent_coef=0.015,
            lambda_kl=0.05,
            amp_dtype=None,
            sp_only_value_loss=True,
            pwin_z_weight=0.5,
        )
        self.assertEqual(metrics.numel(), 14)
        # With `sp_denom=2` (NOT `lm_denom=4`), rnad_kl must equal 1.0 (not 0.5).
        self.assertAlmostEqual(metrics[9].item(), 1.0, places=5)
        # ent_dec covers only rows 0, 1 (8 uniform actions -> log(8)).
        self.assertAlmostEqual(metrics[12].item(), math.log(8.0), places=5)
        # overall ent covers all 4 rows -> 0.5 * (log(8) + log(2)).
        self.assertAlmostEqual(metrics[6].item(), 0.5 * (math.log(8.0) + math.log(2.0)), places=5)
        # vo_ev / vp_ev computed over val_mask=sp (1.0 on sp, would be -1.0 if computed over lm).
        self.assertAlmostEqual(metrics[10].item(), 1.0, places=3)
        self.assertAlmostEqual(metrics[11].item(), 1.0, places=3)

    def test_build_blended_deck_toml_exact_weights(self) -> None:
        import tempfile
        import tomllib

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_a = td_p / "a.toml"
            p_b = td_p / "b.toml"
            p_a.write_text(
                '[[deck]]\nname = "A1"\nshare_code = "CODE_SHARED"\nweight = 1.0\ntags = ["t1"]\n\n'
                '[[deck]]\nname = "A2"\nshare_code = "CODE_A"\nweight = 3.0\ntags = ["t2"]\n',
                encoding="utf-8",
            )
            p_b.write_text(
                '[[deck]]\nname = "B1"\nshare_code = "CODE_SHARED"\nweight = 2.0\ntags = ["t3"]\n\n'
                '[[deck]]\nname = "B2"\nshare_code = "CODE_B"\nweight = 8.0\ntags = ["t4"]\n',
                encoding="utf-8",
            )
            out_file = self.train_mod._build_blended_deck_toml(
                str(p_a), str(p_b), blend_ratio=0.30, cache_dir=td_p / "cache"
            )
            decks = tomllib.loads(Path(out_file).read_text(encoding="utf-8"))["deck"]
            by_code = {d["share_code"]: d for d in decks}
            self.assertEqual(len(by_code), 3)
            # Primary=7000 (1:3 -> 1750, 5250); Blend=3000 (2:8 -> 600, 2400)
            self.assertAlmostEqual(by_code["CODE_SHARED"]["weight"], 2350.0, places=3)
            self.assertEqual(by_code["CODE_SHARED"]["tags"], ["t1", "t3"])
            self.assertAlmostEqual(by_code["CODE_A"]["weight"], 5250.0, places=3)
            self.assertAlmostEqual(by_code["CODE_B"]["weight"], 2400.0, places=3)

    def test_resolve_resume_seed_and_init_from_hp_shaping_default(self) -> None:
        self.assertEqual(self.train_mod.resolve_resume_seed(42, 0), 42)
        s1 = self.train_mod.resolve_resume_seed(42, 3134)
        s2 = self.train_mod.resolve_resume_seed(42, 3135)
        self.assertNotEqual(s1, 42)
        self.assertNotEqual(s1, s2)
        self.assertTrue(0 <= s1 <= 0x7FFF_FFFF)
        self.assertTrue(0 <= s2 <= 0x7FFF_FFFF)

        cfg_default = self.train_mod.TrainConfig(init_from_path="ckpt.safetensors", hp_shaping=0.015)
        self.assertTrue(self.train_mod.apply_init_from_defaults(cfg_default))
        self.assertEqual(cfg_default.hp_shaping, 0.0)

        cfg_explicit = self.train_mod.TrainConfig(
            init_from_path="ckpt.safetensors",
            hp_shaping=0.01,
            explicit_hp_shaping=True,
        )
        self.assertFalse(self.train_mod.apply_init_from_defaults(cfg_explicit))
        self.assertAlmostEqual(cfg_explicit.hp_shaping, 0.01, places=12)


if __name__ == "__main__":
    unittest.main()
