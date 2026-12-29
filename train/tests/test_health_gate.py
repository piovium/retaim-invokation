# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for `retaim_train.health_gate` calibrated against historical runs."""

from __future__ import annotations

import unittest

import torch

from retaim_train.health_gate import HealthGateConfig, HealthGateState


class TestHealthGate(unittest.TestCase):
    def test_zero_grad_detects_missing_and_skips_legacy_dead_head(self) -> None:
        gate = HealthGateState()
        p_ok = torch.nn.Parameter(torch.ones(4))
        p_ok.grad = torch.tensor([0.1, 0.0, 0.0, 0.0])
        p_dead = torch.nn.Parameter(torch.ones(4))
        p_dead.grad = None
        p_legacy = torch.nn.Parameter(torch.ones(4))
        p_legacy.grad = None

        missing = gate.check_zero_grad(
            [
                ("trunk.weight", p_ok),
                ("new_aux.weight", p_dead),
                ("pmp_lambda_head.weight", p_legacy),
            ]
        )
        self.assertEqual(missing, ["new_aux.weight"])

    def test_lp_consistency_gate_triggers_on_mismatch(self) -> None:
        gate = HealthGateState()
        ok, _ = gate.check_lp_consistency(0.0005)
        self.assertTrue(ok)
        ok_bad, msg = gate.check_lp_consistency(0.015)
        self.assertFalse(ok_bad)
        self.assertIn("id_dropout", msg)

    def test_pg_loss_window_catches_v7_s1_and_passes_clean_v6_s1(self) -> None:
        # Clean v6_s1-like negative pg_loss passes with zero false positives.
        clean = HealthGateState()
        for u in range(50, 101):
            errs = clean.check_update_metrics(u, {"pg_loss": -0.004})
            self.assertEqual(errs, [])

        # Broken v7_s1-like positive pg_loss triggers cleanly at u100.
        broken = HealthGateState()
        all_errs: list[str] = []
        for u in range(50, 101):
            all_errs.extend(broken.check_update_metrics(u, {"pg_loss": 0.0014}))
        self.assertEqual(len(all_errs), 1)
        self.assertIn("pg_loss", all_errs[0])

        # Resuming at u99 (< pg_loss_min_samples=10) must NOT false-abort on 1-2 noisy updates.
        resumed = HealthGateState()
        self.assertEqual(resumed.check_update_metrics(99, {"pg_loss": 0.02}), [])
        self.assertEqual(resumed.check_update_metrics(100, {"pg_loss": 0.02}), [])
        self.assertTrue(resumed.pg_window_checked)

    def test_sp_s0_wr_warns_only_never_aborts(self) -> None:
        gate = HealthGateState(HealthGateConfig())
        # Too few games -> no warning
        self.assertEqual(
            gate.check_update_warnings(25, {"sp_s0_wr": 0.25, "ep_sp_s0_done": 20}),
            [],
        )
        # Healthy seat split -> passes
        self.assertEqual(
            gate.check_update_warnings(25, {"sp_s0_wr": 0.51, "ep_sp_s0_done": 250}),
            [],
        )
        # Pre-fix MinStdRng bug (0.28) -> emits warning, NEVER hard-aborts
        warns = gate.check_update_warnings(25, {"sp_s0_wr": 0.28, "ep_sp_s0_done": 250})
        self.assertEqual(len(warns), 1)
        self.assertIn("sp_s0_wr", warns[0])
        self.assertEqual(
            gate.check_update_metrics(25, {"sp_s0_wr": 0.28, "ep_sp_s0_done": 250}),
            [],
        )

    def test_on_policy_markout_gate(self) -> None:
        gate = HealthGateState()
        # Ignored before markout_min_update=50.
        self.assertEqual(gate.check_update_metrics(40, {"on_policy_q_minus_v": -0.09}), [])
        # Single soft-bound strike (-0.066) does NOT abort.
        self.assertEqual(gate.check_update_metrics(60, {"on_policy_q_minus_v": -0.066}), [])
        self.assertEqual(gate.markout_consec_fails, 1)
        # Clean eval resets consecutive streak.
        self.assertEqual(gate.check_update_metrics(70, {"on_policy_q_minus_v": -0.015}), [])
        self.assertEqual(gate.markout_consec_fails, 0)
        # Two consecutive soft-bound strikes fail.
        self.assertEqual(gate.check_update_metrics(80, {"on_policy_q_minus_v": -0.066}), [])
        errs = gate.check_update_metrics(90, {"on_policy_q_minus_v": -0.066})
        self.assertEqual(len(errs), 1)
        self.assertIn("Q_1ply - V_pub", errs[0])
        self.assertIn("2 consecutive", errs[0])
        # Single hard-bound breach (> 0.090) fails immediately.
        gate_hard = HealthGateState()
        hard_errs = gate_hard.check_update_metrics(60, {"on_policy_q_minus_v": -0.095})
        self.assertEqual(len(hard_errs), 1)
        self.assertIn("hard", hard_errs[0])

    def test_lp_consistency_chosen_action_fallback(self) -> None:
        # Simulate the train.py chosen-action fallback when all_old_lp is None (`tgt[:, 0]`).
        new_lp = torch.tensor([[-0.5, -1.2, -2.0], [-0.1, -3.0, -4.0]])
        act_idx = torch.tensor([1, 0])
        old_lp_ok = torch.tensor([-1.2002, -0.1003])
        diff_ok = float((new_lp.gather(1, act_idx.unsqueeze(1)).squeeze(1) - old_lp_ok).abs().mean().item())
        gate_ok = HealthGateState()
        self.assertTrue(gate_ok.check_lp_consistency(diff_ok)[0])

        old_lp_bad = torch.tensor([-1.15, -0.15])
        diff_bad = float((new_lp.gather(1, act_idx.unsqueeze(1)).squeeze(1) - old_lp_bad).abs().mean().item())
        gate_bad = HealthGateState()
        ok_bad, msg = gate_bad.check_lp_consistency(diff_bad)
        self.assertFalse(ok_bad)
        self.assertIn("mismatch", msg)

    def test_lp_consistency_amp_tolerance_and_akl_check(self) -> None:
        # Typical BF16 AOTAutograd rounding passes with low symmetric akl.
        gate_ok = HealthGateState()
        ok, _ = gate_ok.check_lp_consistency(0.010, is_amp=True, approx_kl=0.00025)
        self.assertTrue(ok)

        # Excessive mean_abs_lr still fails even under AMP.
        gate_hi_lr = HealthGateState()
        ok_lr, msg_lr = gate_hi_lr.check_lp_consistency(0.030, is_amp=True, approx_kl=0.00025)
        self.assertFalse(ok_lr)
        self.assertIn("is_amp=True", msg_lr)

        # High asymmetric approx_kl fails even when mean_abs_lr is within AMP bound.
        gate_hi_kl = HealthGateState()
        ok_kl, msg_kl = gate_hi_kl.check_lp_consistency(0.010, is_amp=True, approx_kl=0.005)
        self.assertFalse(ok_kl)
        self.assertIn("approx_kl", msg_kl)

    def test_periodic_lp_consistency_gate_2b(self) -> None:
        gate = HealthGateState()
        ok, msg = gate.check_periodic_lp_consistency(40, 0.0002)
        self.assertTrue(ok)
        self.assertEqual(msg, "")
        ok_bad, msg_bad = gate.check_periodic_lp_consistency(40, 0.0012)
        self.assertFalse(ok_bad)
        self.assertIn("Gate 2b", msg_bad)
        # Under AMP, threshold relaxes to lp_consistency_akl_max (2e-3).
        ok_amp, _ = gate.check_periodic_lp_consistency(40, 0.0012, is_amp=True)
        self.assertTrue(ok_amp)
        ok_amp_bad, _ = gate.check_periodic_lp_consistency(40, 0.0025, is_amp=True)
        self.assertFalse(ok_amp_bad)
        # Non-finite values must fail closed in both Gate 2 and Gate 2b.
        ok_nan_2b, msg_nan_2b = gate.check_periodic_lp_consistency(40, float("nan"), is_amp=True)
        self.assertFalse(ok_nan_2b)
        self.assertIn("non-finite", msg_nan_2b)
        ok_nan_2, msg_nan_2 = gate.check_lp_consistency(float("nan"))
        self.assertFalse(ok_nan_2)
        self.assertIn("non-finite", msg_nan_2)
        ok_nan_akl, msg_nan_akl = gate.check_lp_consistency(0.0001, approx_kl=float("inf"))
        self.assertFalse(ok_nan_akl)
        self.assertIn("non-finite", msg_nan_akl)
        # Gate 2b optional mean_abs_lp_diff checks.
        ok_lr_amp, _ = gate.check_periodic_lp_consistency(
            40, 0.0002, is_amp=True, mean_abs_lp_diff=0.005
        )
        self.assertTrue(ok_lr_amp)
        ok_lr_amp_bad, msg_lr_amp_bad = gate.check_periodic_lp_consistency(
            40, 0.0002, is_amp=True, mean_abs_lp_diff=0.030
        )
        self.assertFalse(ok_lr_amp_bad)
        self.assertIn("mean_abs_lr", msg_lr_amp_bad)
        ok_lr_f32_bad, msg_lr_f32_bad = gate.check_periodic_lp_consistency(
            40, 0.0002, is_amp=False, mean_abs_lp_diff=0.005
        )
        self.assertFalse(ok_lr_f32_bad)
        self.assertIn("mean_abs_lr", msg_lr_f32_bad)
        ok_lr_nan, msg_lr_nan = gate.check_periodic_lp_consistency(
            40, 0.0002, is_amp=True, mean_abs_lp_diff=float("nan")
        )
        self.assertFalse(ok_lr_nan)
        self.assertIn("non-finite", msg_lr_nan)

    def test_pg_loss_gate_single_epoch_vs_multi_epoch(self) -> None:
        # 1-epoch PPO passes +0.0015 (healthy out-of-sample clipping tax) and fails +0.0055.
        ok_1ep = HealthGateState(cfg=HealthGateConfig(ppo_epochs=1))
        for u in range(50, 101):
            self.assertEqual(ok_1ep.check_update_metrics(u, {"pg_loss": 0.0015}), [])

        bad_1ep = HealthGateState(cfg=HealthGateConfig(ppo_epochs=1))
        errs_1ep: list[str] = []
        for u in range(50, 101):
            errs_1ep.extend(bad_1ep.check_update_metrics(u, {"pg_loss": 0.0055}))
        self.assertEqual(len(errs_1ep), 1)
        self.assertIn("ppo_epochs=1", errs_1ep[0])

        # 2-epoch PPO still fails +0.0014.
        bad_2ep = HealthGateState(cfg=HealthGateConfig(ppo_epochs=2))
        errs_2ep: list[str] = []
        for u in range(50, 101):
            errs_2ep.extend(bad_2ep.check_update_metrics(u, {"pg_loss": 0.0014}))
        self.assertEqual(len(errs_2ep), 1)
        self.assertIn("ppo_epochs=2", errs_2ep[0])

    def test_preflight_ratio_probe_detects_dropout_mismatch(self) -> None:
        from retaim_train.health_gate import preflight_ratio_probe

        class _DummyNet(torch.nn.Module):
            def __init__(self, drop: bool) -> None:
                super().__init__()
                self.lin = torch.nn.Linear(4, 4, bias=False)
                torch.nn.init.eye_(self.lin.weight)
                self.drop = drop

            def forward_policy(self, obs, tok, eq, mask):
                x = obs
                if self.drop and self.training:
                    x = x * 0.5
                logits = self.lin(x)
                return torch.log_softmax(logits, dim=-1), None

        obs = torch.randn(16, 4)
        tok = torch.zeros(16, 1, dtype=torch.long)
        eq = torch.zeros(16, 1, dtype=torch.long)
        mask = torch.ones(16, 4)
        acts = torch.zeros(16, dtype=torch.long)

        clean = preflight_ratio_probe(_DummyNet(False), _DummyNet(False), obs, tok, eq, mask, acts)
        self.assertLess(clean["mean_abs_lr"], 1e-6)
        self.assertLess(clean["approx_kl"], 1e-6)
        self.assertAlmostEqual(clean["jensen_pg_loss"], 0.0, places=6)

        noisy = preflight_ratio_probe(_DummyNet(True), _DummyNet(False), obs, tok, eq, mask, acts)
        self.assertGreater(noisy["mean_abs_lr"], 0.05)
        self.assertGreater(noisy["approx_kl"], 0.01)

    def test_preflight_ratio_probe_forwards_my_deck_ids(self) -> None:
        from retaim_train.health_gate import preflight_ratio_probe

        seen: list[torch.Tensor | None] = []

        class _DeckNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = torch.nn.Linear(4, 4, bias=False)
                torch.nn.init.eye_(self.lin.weight)

            def forward_policy(self, obs, tok, eq, mask, *, my_deck_ids=None):
                seen.append(my_deck_ids)
                if my_deck_ids is None:
                    raise ValueError("my_deck_ids required")
                return torch.log_softmax(self.lin(obs), dim=-1), None

        obs = torch.randn(8, 4)
        tok = torch.zeros(8, 1, dtype=torch.long)
        eq = torch.zeros(8, 1, dtype=torch.long)
        mask = torch.ones(8, 4)
        acts = torch.zeros(8, dtype=torch.long)
        md = torch.ones(8, 30, dtype=torch.int32)

        res = preflight_ratio_probe(_DeckNet(), _DeckNet(), obs, tok, eq, mask, acts, my_deck_ids=md)
        self.assertEqual(len(seen), 2)
        self.assertIs(seen[0], md)
        self.assertIs(seen[1], md)
        self.assertLess(res["mean_abs_lr"], 1e-6)

    def test_preflight_ratio_probe_v9_live_encoder_and_training_restore(self) -> None:
        from retaim_train import _retaim_native as native
        from retaim_train.health_gate import preflight_ratio_probe
        from retaim_train.model_v9 import MY_DECK_SLOTS, RetaimNetV9, RetaimNetV9Config

        torch.manual_seed(31)
        cfg = RetaimNetV9Config.v9_base(
            d_model=32, n_heads=2, n_layers=2, attn_backend="math", use_gts_ir_net=True
        )
        model = RetaimNetV9(cfg).train()
        infer_net = RetaimNetV9(cfg).eval()
        infer_net.load_state_dict(model.state_dict(), strict=True)
        model.refresh_baked_gts_sem_()
        infer_net.refresh_baked_gts_sem_()

        obs = torch.zeros((4, native.ACTOR_OBS_DIM), dtype=torch.float32)
        tok = torch.zeros((4, native.NUM_ENTITY_TOKENS), dtype=torch.int32)
        eq = torch.zeros((4, native.CHAR_EQUIP_SLOTS), dtype=torch.int32)
        mask = torch.ones((4, native.ACTION_SPACE_SIZE), dtype=torch.float32)
        acts = torch.zeros((4,), dtype=torch.long)
        md = torch.full((4, MY_DECK_SLOTS), 201, dtype=torch.int32)

        res = preflight_ratio_probe(
            model,
            infer_net,
            obs,
            tok,
            eq,
            mask,
            acts,
            my_deck_ids=md,
            use_live_encoder=True,
        )
        self.assertLess(res["mean_abs_lr"], 1e-5)
        self.assertTrue(model.training)
        self.assertFalse(infer_net.training)

    def test_trunk_rms_ratio_and_r3p_brier_drift_gates(self) -> None:
        from retaim_train.health_gate import HealthGateConfig, HealthGateState, check_trunk_rms_ratio
        from retaim_train.model_v9 import RetaimNetV9, RetaimNetV9Config

        torch.manual_seed(41)
        cfg = RetaimNetV9Config.v9_base(
            d_model=32, n_heads=2, n_layers=2, attn_backend="math", use_gts_ir_net=False
        )
        model = RetaimNetV9(cfg).eval()
        self.assertEqual(check_trunk_rms_ratio(model, max_ratio=5.0, aux_ceiling=50.0), [])
        # Artificially inflate block 1 RMS -> must fire homogeneous trunk ratio violation.
        with torch.no_grad():
            for p in model.blocks[1].parameters():
                p.mul_(8.0)
        issues = check_trunk_rms_ratio(model, max_ratio=5.0, aux_ceiling=50.0)
        self.assertTrue(any("trunk block RMS ratio" in s for s in issues), f"unexpected: {issues}")

        # Bin-free R3+ vs R0-2 Brier drift requires upd >= 200 and 3 consecutive triggers.
        st = HealthGateState(HealthGateConfig())
        self.assertEqual(
            st.check_update_metrics(150, {"pwin_brier_mc_r3p": 0.30, "pwin_brier_mc_r0_2": 0.15}),
            [],
        )
        self.assertEqual(
            st.check_update_metrics(200, {"pwin_brier_mc_r3p": 0.25, "pwin_brier_mc_r0_2": 0.20}),
            [],
        )
        self.assertEqual(
            st.check_update_metrics(210, {"pwin_brier_mc_r3p": 0.25, "pwin_brier_mc_r0_2": 0.20}),
            [],
        )
        # Reset counter on clean eval.
        self.assertEqual(
            st.check_update_metrics(220, {"pwin_brier_mc_r3p": 0.21, "pwin_brier_mc_r0_2": 0.20}),
            [],
        )
        self.assertEqual(
            st.check_update_metrics(230, {"pwin_brier_mc_r3p": 0.25, "pwin_brier_mc_r0_2": 0.20}),
            [],
        )
        self.assertEqual(
            st.check_update_metrics(240, {"pwin_brier_mc_r3p": 0.25, "pwin_brier_mc_r0_2": 0.20}),
            [],
        )
        v = st.check_update_metrics(250, {"pwin_brier_mc_r3p": 0.25, "pwin_brier_mc_r0_2": 0.20})
        self.assertTrue(any("late-round calibration drift" in s for s in v), f"unexpected: {v}")

    def test_blind_exit_search_policy_parity_preflight(self) -> None:
        import sys
        from pathlib import Path

        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from blind_exit_v8 import preflight_search_policy_parity

        from retaim_train.model_v9 import RetaimNetV9, RetaimNetV9Config

        torch.manual_seed(53)
        cfg = RetaimNetV9Config.v9_base(
            d_model=32, n_heads=2, n_layers=2, attn_backend="math", use_gts_ir_net=False
        )
        net = RetaimNetV9(cfg).eval()
        diff = preflight_search_policy_parity(net, is_v9=True, device=torch.device("cpu"))
        self.assertLess(diff, 1e-4)

    def test_gate8_trunk_rms_explosion(self) -> None:
        st = HealthGateState(HealthGateConfig())
        w, v = st.check_trunk_rms_explosion(1, 1.5)
        self.assertEqual((w, v), ([], []))
        self.assertEqual(st.trunk_rms_base, 1.5)
        # Flat RMS stays silent.
        self.assertEqual(st.check_trunk_rms_explosion(50, 2.0), ([], []))
        # >4x warns without failing.
        w4, v4 = st.check_trunk_rms_explosion(100, 7.0)
        self.assertEqual(len(w4), 1)
        self.assertEqual(v4, [])
        # >8x fails.
        _, v8 = st.check_trunk_rms_explosion(120, 13.0)
        self.assertEqual(len(v8), 1)
        self.assertIn("trunk_rms", v8[0])
        # Non-finite / zero / negative fail immediately.
        for bad_val in (float("nan"), float("inf"), 0.0, -1.0):
            _, vbad = st.check_trunk_rms_explosion(130, bad_val)
            self.assertEqual(len(vbad), 1)
            self.assertIn("non-finite", vbad[0])


if __name__ == "__main__":
    unittest.main()
