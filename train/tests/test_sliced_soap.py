# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CPU unit tests for Tier B1 `SlicedSOAP` optimizer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from retaim_train.sliced_muon import SlicedMuon
from retaim_train.sliced_soap import SlicedSOAP
from retaim_train.spot_ops import load_optimizer_safetensors, save_optimizer_safetensors


class SlicedSoapTest(unittest.TestCase):
    def test_sliced_qkv_matches_independent_matrices(self) -> None:
        torch.manual_seed(0)
        d = 12
        base = torch.randn(3 * d, d, dtype=torch.float32)

        p_fused = nn.Parameter(base.clone())
        opt_fused = SlicedSOAP(
            [{"params": [p_fused], "slice_dim0": 3}],
            lr=1e-2,
            precondition_frequency=2,
            weight_decay=1e-2,
        )

        chunks = [nn.Parameter(c.clone()) for c in base.chunk(3, dim=0)]
        opt_sep = SlicedSOAP(
            [{"params": chunks, "slice_dim0": 1}],
            lr=1e-2,
            precondition_frequency=2,
            weight_decay=1e-2,
        )

        for step in range(5):
            torch.manual_seed(100 + step)
            g = torch.randn_like(base)
            p_fused.grad = g.clone()
            for c, gc in zip(chunks, g.chunk(3, dim=0)):
                c.grad = gc.clone()
            opt_fused.step()
            opt_sep.step()

        sep_cat = torch.cat([c.detach() for c in chunks], dim=0)
        self.assertTrue(
            torch.allclose(p_fused.detach(), sep_cat, atol=1e-5, rtol=1e-5),
            f"max_diff={(p_fused.detach() - sep_cat).abs().max().item():.2e}",
        )

    def test_beats_adamw_on_rotated_ill_conditioned_quadratic(self) -> None:
        torch.manual_seed(42)
        d = 16
        # Random orthogonal input covariance rotation so AdamW's diagonal preconditioner
        # is blind to low-curvature rotated directions (cond(X^T X) = 1e6).
        q_in, _ = torch.linalg.qr(torch.randn(d, d))
        s_in = torch.logspace(-1.5, 1.5, d)
        cov_sqrt = q_in @ torch.diag(s_in) @ q_in.T
        w_star = torch.randn(d, d)

        def run_opt(opt_cls, **kwargs) -> float:
            torch.manual_seed(7)
            w = nn.Parameter(torch.zeros(d, d))
            opt = opt_cls([w], **kwargs)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
            for _ in range(200):
                x = torch.randn(64, d) @ cov_sqrt
                opt.zero_grad()
                loss = 0.5 * ((x @ (w - w_star).T) ** 2).mean()
                loss.backward()
                opt.step()
                sched.step()
            with torch.no_grad():
                return float((w - w_star).pow(2).mean().item())

        err_adam = run_opt(torch.optim.AdamW, lr=0.05, betas=(0.9, 0.999), weight_decay=0.0)
        err_soap = run_opt(
            SlicedSOAP,
            lr=0.05,
            betas=(0.9, 0.999),
            weight_decay=0.0,
            precondition_frequency=5,
            use_qr_refresh=True,
        )
        self.assertLess(
            err_soap,
            err_adam * 0.5,
            f"Expected SlicedSOAP param_mse ({err_soap:.4f}) to beat AdamW ({err_adam:.4f}) on rotated regression",
        )

    def test_optimizer_safetensors_roundtrip(self) -> None:
        torch.manual_seed(3)
        p = nn.Parameter(torch.randn(24, 8))
        opt = SlicedSOAP([{"params": [p], "slice_dim0": 3}], lr=1e-3, precondition_frequency=2)
        for _ in range(3):
            p.grad = torch.randn_like(p)
            opt.step()

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "soap.opt.safetensors"
            save_optimizer_safetensors(path, [opt])
            opt2 = SlicedSOAP([{"params": [p], "slice_dim0": 3}], lr=1e-3, precondition_frequency=2)
            load_optimizer_safetensors(path, [opt2])
            for k, v in opt.state[p].items():
                v2 = opt2.state[p][k]
                self.assertTrue(torch.equal(v.cpu(), v2.cpu()), f"mismatch on state key {k}")

    def test_batched_3d_matches_single_param_reference_mixed_shapes(self) -> None:
        torch.manual_seed(2026)
        d = 8
        shapes_and_slices = [
            ((3 * d, d), 3),
            ((2 * d, d), 2),
            ((d, 2 * d), 1),
            ((d, d), 1),
        ]
        params_batched: list[nn.Parameter] = []
        params_ref: list[nn.Parameter] = []
        groups_batched: list[dict] = []
        opts_ref: list[SlicedSOAP] = []

        for (r, c), sd in shapes_and_slices:
            init = torch.randn(r, c, dtype=torch.float32)
            pb = nn.Parameter(init.clone())
            pr = nn.Parameter(init.clone())
            params_batched.append(pb)
            params_ref.append(pr)
            groups_batched.append({"params": [pb], "slice_dim0": sd})
            opts_ref.append(
                SlicedSOAP(
                    [{"params": [pr], "slice_dim0": sd}],
                    lr=1e-2,
                    betas=(0.9, 0.95),
                    shampoo_beta=0.95,
                    weight_decay=1e-2,
                    precondition_frequency=2,
                    max_precond_dim=d,
                    use_qr_refresh=True,
                )
            )

        opt_batched = SlicedSOAP(
            groups_batched,
            lr=1e-2,
            betas=(0.9, 0.95),
            shampoo_beta=0.95,
            weight_decay=1e-2,
            precondition_frequency=2,
            max_precond_dim=d,
            use_qr_refresh=True,
        )

        for step in range(6):
            torch.manual_seed(500 + step)
            for pb, pr in zip(params_batched, params_ref):
                g = torch.randn_like(pb)
                pb.grad = g.clone()
                pr.grad = g.clone()
            opt_batched.step()
            for o in opts_ref:
                o.step()

        for pb, pr in zip(params_batched, params_ref):
            diff = (pb.detach() - pr.detach()).abs().max().item()
            self.assertLess(diff, 1e-5, f"shape {tuple(pb.shape)} max_diff={diff:.2e}")

    def test_zero_sync_found_inf_skip_preserves_state_and_matches_finite(self) -> None:
        class _NoItemTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor):
                return torch.Tensor._make_subclass(cls, data)

            def item(self):
                raise AssertionError("SlicedSOAP must not call .item() on found_inf")

        torch.manual_seed(99)
        base = torch.randn(24, 8, dtype=torch.float32)
        p_ref = nn.Parameter(base.clone())
        p_skip = nn.Parameter(base.clone())
        opt_ref = SlicedSOAP([{"params": [p_ref], "slice_dim0": 3}], lr=1e-2, precondition_frequency=2)
        opt_skip = SlicedSOAP([{"params": [p_skip], "slice_dim0": 3}], lr=1e-2, precondition_frequency=2)
        self.assertTrue(getattr(opt_skip, "_step_supports_amp_scaling", False))

        # Finite step with found_inf=0 must match reference bit-for-bit without calling .item().
        g1 = torch.randn_like(base)
        p_ref.grad = g1.clone()
        p_skip.grad = g1.clone()
        opt_ref.step()
        opt_skip.step(found_inf=_NoItemTensor(torch.zeros((), dtype=torch.float32)))
        self.assertTrue(torch.equal(p_ref.detach(), p_skip.detach()))

        # Snapshot ALL device tensors (including `step`) before non-finite steps.
        snap_p = p_skip.detach().clone()
        snap_st = {k: v.detach().clone() for k, v in opt_skip.state[p_skip].items()}

        for bad_val in (float("nan"), float("inf"), float("-inf")):
            g_bad = torch.randn_like(base)
            g_bad[0, 0] = bad_val
            p_skip.grad = g_bad
            opt_skip.step(found_inf=_NoItemTensor(torch.ones((), dtype=torch.float32)))
            self.assertTrue(torch.equal(p_skip.detach(), snap_p), f"param mutated on {bad_val}")
            for k, old_v in snap_st.items():
                self.assertTrue(
                    torch.equal(opt_skip.state[p_skip][k], old_v),
                    f"state[{k}] mutated on {bad_val}",
                )

        # Subsequent finite step must continue cleanly with all finite params/state.
        g2 = torch.randn_like(base)
        p_skip.grad = g2
        opt_skip.step(found_inf=_NoItemTensor(torch.zeros((), dtype=torch.float32)))
        self.assertTrue(torch.isfinite(p_skip.detach()).all())
        self.assertFalse(torch.equal(p_skip.detach(), snap_p))
        for k, v in opt_skip.state[p_skip].items():
            self.assertTrue(torch.isfinite(v).all(), f"non-finite state[{k}] after recovery")

    def test_step1_nan_skip_matches_fresh_optimizer_on_first_finite_step(self) -> None:
        class _NoItemTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor):
                return torch.Tensor._make_subclass(cls, data)

            def item(self):
                raise AssertionError("SlicedSOAP must not call .item() on found_inf")

        torch.manual_seed(123)
        base = torch.randn(24, 8, dtype=torch.float32)
        g_real = torch.randn_like(base)

        p_ref = nn.Parameter(base.clone())
        opt_ref = SlicedSOAP([{"params": [p_ref], "slice_dim0": 3}], lr=1e-2, precondition_frequency=2)
        p_ref.grad = g_real.clone()
        opt_ref.step()

        p_skip = nn.Parameter(base.clone())
        opt_skip = SlicedSOAP([{"params": [p_skip], "slice_dim0": 3}], lr=1e-2, precondition_frequency=2)
        g_bad = torch.randn_like(base)
        g_bad[1, 2] = float("nan")
        p_skip.grad = g_bad
        opt_skip.step(found_inf=_NoItemTensor(torch.ones((), dtype=torch.float32)))
        self.assertTrue(torch.equal(p_skip.detach(), base))
        self.assertEqual(opt_skip.state[p_skip]["step"].dtype, torch.float32)
        self.assertEqual(float(opt_skip.state[p_skip]["step"].item()), 0.0)

        p_skip.grad = g_real.clone()
        opt_skip.step(found_inf=_NoItemTensor(torch.zeros((), dtype=torch.float32)))
        self.assertTrue(torch.equal(p_skip.detach(), p_ref.detach()))
        for k, v_ref in opt_ref.state[p_ref].items():
            self.assertTrue(
                torch.equal(opt_skip.state[p_skip][k], v_ref),
                f"mismatch on state[{k}] after skipped step 1",
            )

    def test_persistent_slabs_share_storage_and_resume_cleanly(self) -> None:
        torch.manual_seed(77)
        p1 = nn.Parameter(torch.randn(16, 8))
        p2 = nn.Parameter(torch.randn(16, 8))
        opt = SlicedSOAP([{"params": [p1, p2], "slice_dim0": 2}], lr=1e-2, precondition_frequency=2)
        for _ in range(2):
            p1.grad = torch.randn_like(p1)
            p2.grad = torch.randn_like(p2)
            opt.step()

        # Verify views share exact storage with the bucket's persistent 3D slab.
        self.assertEqual(len(opt._slabs), 1)
        slab = next(iter(opt._slabs.values()))
        for key in ("exp_avg", "exp_avg_sq", "L", "QL", "R", "QR", "step"):
            self.assertEqual(
                opt.state[p1][key].untyped_storage().data_ptr(),
                slab[key].untyped_storage().data_ptr(),
                f"state[{key}] not backed by persistent slab",
            )
            self.assertEqual(
                opt.state[p2][key].untyped_storage().data_ptr(),
                slab[key].untyped_storage().data_ptr(),
                f"state[{key}] not backed by persistent slab",
            )

        # Resume via safetensors must re-bind cleanly and match uninterrupted continuation!
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "soap_slab.opt.safetensors"
            save_optimizer_safetensors(path, [opt])
            p1_r = nn.Parameter(p1.detach().clone())
            p2_r = nn.Parameter(p2.detach().clone())
            opt_r = SlicedSOAP([{"params": [p1_r, p2_r], "slice_dim0": 2}], lr=1e-2, precondition_frequency=2)
            load_optimizer_safetensors(path, [opt_r])

            for step in range(3):
                torch.manual_seed(900 + step)
                g1 = torch.randn_like(p1)
                g2 = torch.randn_like(p2)
                p1.grad = g1.clone()
                p2.grad = g2.clone()
                p1_r.grad = g1.clone()
                p2_r.grad = g2.clone()
                opt.step()
                opt_r.step()

            self.assertTrue(torch.allclose(p1.detach(), p1_r.detach(), atol=1e-6, rtol=1e-6))
            self.assertTrue(torch.allclose(p2.detach(), p2_r.detach(), atol=1e-6, rtol=1e-6))
            self.assertEqual(len(opt_r._slabs), 1)

    def test_cadence_resets_on_step_ptrs_mismatch_and_zero_scale_guard(self) -> None:
        torch.manual_seed(55)
        p = nn.Parameter(torch.randn(12, 4))
        opt = SlicedSOAP([{"params": [p], "slice_dim0": 3}], lr=1e-2, precondition_frequency=2)
        for _ in range(4):
            p.grad = torch.randn_like(p)
            opt.step()
        self.assertEqual(opt._cadence_steps[id(p)], 4)

        # Simulate replacing state dict with a reset `step=0` tensor (new data_ptr).
        opt.state[p]["step"] = torch.zeros((), dtype=torch.float32)
        p.grad = torch.full_like(p, float("nan"))
        opt.grad_scale = torch.zeros((), dtype=torch.float32)
        opt.found_inf = torch.ones((), dtype=torch.float32)
        try:
            opt.step()
        finally:
            delattr(opt, "grad_scale")
            delattr(opt, "found_inf")
        self.assertEqual(opt._cadence_steps[id(p)], 0)
        self.assertTrue(torch.isfinite(p.detach()).all())
        for k, v in opt.state[p].items():
            self.assertTrue(torch.isfinite(v).all(), f"non-finite state[{k}] on grad_scale=0+found_inf=1")


class SlicedMuonZeroSyncTest(unittest.TestCase):
    def test_zero_sync_found_inf_skip_and_step1_recovery(self) -> None:
        class _NoItemTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor):
                return torch.Tensor._make_subclass(cls, data)

            def item(self):
                raise AssertionError("SlicedMuon must not call .item() on found_inf")

        torch.manual_seed(321)
        base = torch.randn(24, 8, dtype=torch.float32)
        g_real = torch.randn_like(base)

        p_ref = nn.Parameter(base.clone())
        opt_ref = SlicedMuon([{"params": [p_ref], "slice_dim0": 3}], lr=1e-2, weight_decay=1e-2)
        p_ref.grad = g_real.clone()
        opt_ref.step()

        p_skip = nn.Parameter(base.clone())
        opt_skip = SlicedMuon([{"params": [p_skip], "slice_dim0": 3}], lr=1e-2, weight_decay=1e-2)
        self.assertTrue(getattr(opt_skip, "_step_supports_amp_scaling", False))

        # Step-1 NaN / Inf / -Inf must leave param, momentum_buffer, and step bit-exact unchanged!
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            g_bad = torch.randn_like(base)
            g_bad[0, 1] = bad_val
            p_skip.grad = g_bad
            opt_skip.step(found_inf=_NoItemTensor(torch.ones((), dtype=torch.float32)))
            self.assertTrue(torch.equal(p_skip.detach(), base), f"param mutated on {bad_val}")
            self.assertEqual(float(opt_skip.state[p_skip]["step"].item()), 0.0)
            self.assertTrue(torch.equal(opt_skip.state[p_skip]["momentum_buffer"], torch.zeros_like(base)))

        # First finite step must match a fresh optimizer bit-for-bit!
        p_skip.grad = g_real.clone()
        opt_skip.step(found_inf=_NoItemTensor(torch.zeros((), dtype=torch.float32)))
        self.assertTrue(torch.equal(p_skip.detach(), p_ref.detach()))
        self.assertTrue(
            torch.equal(
                opt_skip.state[p_skip]["momentum_buffer"],
                opt_ref.state[p_ref]["momentum_buffer"],
            )
        )
        self.assertEqual(float(opt_skip.state[p_skip]["step"].item()), 1.0)

        # Mid-run NaN skip must preserve exact non-zero momentum & params.
        snap_p = p_skip.detach().clone()
        snap_buf = opt_skip.state[p_skip]["momentum_buffer"].detach().clone()
        g_bad2 = torch.randn_like(base)
        g_bad2[2, 3] = float("nan")
        p_skip.grad = g_bad2
        opt_skip.step(found_inf=_NoItemTensor(torch.ones((), dtype=torch.float32)))
        self.assertTrue(torch.equal(p_skip.detach(), snap_p))
        self.assertTrue(torch.equal(opt_skip.state[p_skip]["momentum_buffer"], snap_buf))
        self.assertEqual(float(opt_skip.state[p_skip]["step"].item()), 1.0)

        # Subsequent finite step with grad_scale=2.0 stays finite and updates cleanly.
        p_skip.grad = torch.randn_like(base) * 2.0
        opt_skip.grad_scale = _NoItemTensor(torch.tensor(2.0, dtype=torch.float32))
        opt_skip.found_inf = _NoItemTensor(torch.zeros((), dtype=torch.float32))
        try:
            opt_skip.step()
        finally:
            delattr(opt_skip, "grad_scale")
            delattr(opt_skip, "found_inf")
        self.assertTrue(torch.isfinite(p_skip.detach()).all())
        self.assertFalse(torch.equal(p_skip.detach(), snap_p))
        self.assertEqual(float(opt_skip.state[p_skip]["step"].item()), 2.0)

        # Zero grad_scale + found_inf=1 must not emit 0/0 = NaN.
        snap_p2 = p_skip.detach().clone()
        p_skip.grad = torch.zeros_like(p_skip)
        opt_skip.grad_scale = _NoItemTensor(torch.zeros((), dtype=torch.float32))
        opt_skip.found_inf = _NoItemTensor(torch.ones((), dtype=torch.float32))
        try:
            opt_skip.step()
        finally:
            delattr(opt_skip, "grad_scale")
            delattr(opt_skip, "found_inf")
        self.assertTrue(torch.equal(p_skip.detach(), snap_p2))
        self.assertTrue(torch.isfinite(opt_skip.state[p_skip]["momentum_buffer"]).all())
        self.assertEqual(float(opt_skip.state[p_skip]["step"].item()), 2.0)


if __name__ == "__main__":
    unittest.main()
