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
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


def _ensure_native_stub_if_missing() -> None:
    """Allow importing `pfsp` and `train` on CPU dev hosts without `_retaim_native`."""
    if "retaim_train" in sys.modules:
        return
    if importlib.util.find_spec("retaim_train._retaim_native") is not None:
        return

    pkg = types.ModuleType("retaim_train")
    pkg.__path__ = [str(_TRAIN_ROOT / "retaim_train")]
    sys.modules["retaim_train"] = pkg

    native_stub = types.ModuleType("retaim_train._retaim_native")
    native_stub.ARCH_NAME = "v6.0-alt-a1-fixed-h3-qwen-g144"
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
    native_stub.HAND_BANK_FEAT_START = 14
    native_stub.HAND_BANK_FEAT_END = 19
    native_stub.MY_SUMMONS_TOK_START = 37
    native_stub.SELECT_CANDS_TOK_START = 32
    native_stub.OPP_KNOWN_HAND_TOK_START = 83
    native_stub.MAX_OPP_KNOWN_HAND = 4
    native_stub.upstream_info = lambda: ("stub", "stub")
    native_stub.hl_bin_centers = lambda: [0.0] * 31
    sys.modules["retaim_train._retaim_native"] = native_stub

    if importlib.util.find_spec("safetensors") is None:
        st_pkg = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.load_file = lambda *_a, **_kw: {}
        st_torch.save_file = lambda *_a, **_kw: None
        sys.modules["safetensors"] = st_pkg
        sys.modules["safetensors.torch"] = st_torch

    eval_stub = types.ModuleType("retaim_train.eval")
    for fn_name in (
        "evaluate_focus_vs_pool",
        "evaluate_generalization_suite",
        "evaluate_pool",
        "evaluate_pool_detailed",
    ):
        setattr(eval_stub, fn_name, lambda *_a, **_kw: None)
    sys.modules["retaim_train.eval"] = eval_stub


def _load_modules():
    _ensure_native_stub_if_missing()
    from retaim_train import pfsp, sliced_muon, train as train_mod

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
            self.skipTest("torch.optim.Muon requires PyTorch >= 2.9")
        torch.manual_seed(7)
        lr = 2.5e-4
        momentum = 0.95
        weight_decay = 1e-3
        for shape in ((384, 384), (384, 1152), (1152, 384)):
            base = torch.randn(*shape, dtype=torch.float32)
            grad = torch.randn(*shape, dtype=torch.float32)

            p_sliced = nn.Parameter(base.clone())
            p_ref = nn.Parameter(base.clone())
            p_sliced.grad = grad.clone()
            p_ref.grad = grad.clone()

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
            rel_rms = (
                (dp_sliced - dp_ref).norm() / dp_ref.norm().clamp_min(1e-12)
            ).item()
            self.assertLess(
                max_abs_diff,
                1e-4,
                f"shape={shape} max_abs_diff={max_abs_diff:.3e} rel_rms={rel_rms:.3e}",
            )
            # torch.optim.Muon uses BF16/slightly different NS eps vs CPU FP32 NS-5;
            # on Blackwell torch 2.11 max_abs_diff was 3.338e-6 (rel_rms 1.23e-2).
            self.assertLess(
                rel_rms,
                2e-2,
                f"shape={shape} max_abs_diff={max_abs_diff:.3e} rel_rms={rel_rms:.3e}",
            )

    def test_build_param_groups_and_coverage(self) -> None:
        d = 64

        class _DummyResBlock(nn.Module):
            def __init__(self, dim: int, hidden: int) -> None:
                super().__init__()
                self.fc1 = nn.Linear(dim, hidden, bias=False)
                self.fc2 = nn.Linear(hidden, dim, bias=False)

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
                self.global_fc = nn.Linear(144, d, bias=True)
                self.token_fc = nn.Linear(120, d, bias=False)
                self.char_equip_fc = nn.Linear(96, d, bias=False)
                self.cross_kv = nn.Linear(d, 2 * d, bias=False)
                self.blocks = nn.ModuleList([_DummyBlock(), _DummyBlock()])
                self.ptr_ctx_q = nn.Linear(d, d, bias=False)
                self.ptr_ctx_o = nn.Linear(d, d, bias=False)
                self.ctx_fc = nn.Linear(3 * d, d, bias=True)
                self.actor_h3 = nn.ModuleList([_DummyResBlock(d, 2 * d) for _ in range(3)])
                self.critic_h3 = nn.ModuleList([_DummyResBlock(d, 2 * d) for _ in range(2)])
                self.ptr_switch = nn.Linear(d, 1, bias=False)
                self.ptr_card_q = nn.Linear(d, 32, bias=False)
                self.ptr_my_char_k = nn.Linear(d, 32, bias=False)
                self.ptr_select_q = nn.Linear(d, 32, bias=False)
                self.ptr_select_k = nn.Linear(d, 32, bias=False)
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
        by_slice = {g["slice_dim0"]: set(id(p) for p in g["params"]) for g in muon_groups}
        for blk in net.blocks:
            self.assertIn(id(blk.qkv.weight), by_slice[3])
            self.assertIn(id(blk.o_proj.weight), by_slice[1])
            self.assertIn(id(blk.cross_q.weight), by_slice[1])
            self.assertIn(id(blk.cross_o.weight), by_slice[1])
            self.assertIn(id(blk.relu_fc1.weight), by_slice[1])
            self.assertIn(id(blk.relu_fc2.weight), by_slice[1])
        self.assertIn(id(net.cross_kv.weight), by_slice[2])
        self.assertIn(id(net.ptr_ctx_q.weight), by_slice[1])
        self.assertIn(id(net.ptr_ctx_o.weight), by_slice[1])
        self.assertIn(id(net.ctx_fc.weight), by_slice[1])
        for blk in net.actor_h3:
            self.assertIn(id(blk.fc1.weight), by_slice[1])
            self.assertIn(id(blk.fc2.weight), by_slice[1])
        self.assertIn(id(net.critic_fc1.weight), by_slice[1])
        for blk in net.critic_h3:
            self.assertIn(id(blk.fc1.weight), by_slice[1])
            self.assertIn(id(blk.fc2.weight), by_slice[1])
        self.assertIn(id(net.belief_fc1.weight), by_slice[1])

        adam_ids = {id(p) for g in adam_groups for p in g["params"]}
        adam_decay_ids = {
            id(p) for g in adam_groups if g["weight_decay"] > 0.0 for p in g["params"]
        }
        adam_nodecay_ids = {
            id(p) for g in adam_groups if g["weight_decay"] == 0.0 for p in g["params"]
        }
        for excluded_decay in (
            net.token_fc.weight,
            net.global_fc.weight,
            net.char_equip_fc.weight,
            net.ptr_switch.weight,
            net.ptr_card_q.weight,
            net.ptr_my_char_k.weight,
            net.ptr_select_q.weight,
            net.ptr_select_k.weight,
            net.head_meta.weight,
            net.critic_hl.weight,
            net.pwin_fc1.weight,
            net.pwin_fc2.weight,
            net.belief_fc2.weight,
            net.aux_eor_hp.weight,
        ):
            self.assertIn(id(excluded_decay), adam_ids)
            self.assertIn(id(excluded_decay), adam_decay_ids)
        for excluded_nodecay in (
            net.id_emb.weight,
            net.core_pos_emb.weight,
            net.ctx_pos_emb.weight,
            net.global_fc.bias,
        ):
            self.assertIn(id(excluded_nodecay), adam_ids)
            self.assertIn(id(excluded_nodecay), adam_nodecay_ids)

        cov = self.sm.sliced_muon_coverage(net, muon_groups)
        self.assertEqual(cov["muon_params"] + cov["adamw_params"], cov["total_params"])
        self.assertGreater(cov["coverage_frac"], 0.80)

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
        self.assertAlmostEqual((entry_mature.ema_wr - 0.5) / 0.5, 50.0 / 1050.0, places=12)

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
        self.assertEqual(cfg.decks_path, "decks/v6_curriculum.toml")
        self.assertEqual(cfg.num_envs, 2048)
        self.assertEqual(cfg.rollout_steps, 128)
        self.assertEqual(cfg.gamma, 1.0)
        self.assertEqual(cfg.d_model, 384)
        self.assertEqual(cfg.n_heads, 6)
        self.assertEqual(cfg.n_layers, 6)
        self.assertTrue(cfg.use_relu_sq)
        self.assertEqual(cfg.optimizer, "sliced-muon")
        self.assertTrue(cfg.sp_only_value_loss)
        self.assertAlmostEqual(cfg.pwin_z_weight, 0.75)
        self.assertEqual(cfg.lr_schedule, "wsd")
        self.assertAlmostEqual(cfg.reg_ema_tau, 0.02)
        self.assertAlmostEqual(cfg.lr, 2.5e-4)
        self.assertAlmostEqual(cfg.ent_coef, 0.015)
        self.assertAlmostEqual(cfg.ent_coef_end, 0.004)
        self.assertAlmostEqual(cfg.rnad_eta, 0.025)
        self.assertAlmostEqual(cfg.rnad_eta_end, 0.005)
        self.assertEqual(cfg.total_updates, 5725)


if __name__ == "__main__":
    unittest.main()
