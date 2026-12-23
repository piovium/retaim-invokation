# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CPU unit tests for Tier B3 `IMEX-Strang-RNaD`, `AndersonAccelerator`, and `PastExtragradientHelper`."""

from __future__ import annotations

import math
import unittest

import torch
from torch import nn

from retaim_train.saddle_solver import (
    AndersonAccelerator,
    PastExtragradientHelper,
    imex_rnad_forward_kl_loss,
    imex_rnad_target_logprobs,
)


class SaddleSolverTest(unittest.TestCase):
    def test_imex_rnad_pfsp_rows_get_exact_maxent_softening_and_zero_kl(self) -> None:
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
        base_logits = torch.tensor([[2.0, 0.0, -1.0, -1e9], [3.0, 0.0, -1e9, -1e9]])
        base_lp = torch.log_softmax(base_logits, dim=-1)
        reg_logits = torch.tensor([[-2.0, 1.0, 2.0, -1e9], [-5.0, 5.0, -1e9, -1e9]])
        reg_lp = torch.log_softmax(reg_logits, dim=-1)
        # Row 0: self-play (sp=1), Row 1: PFSP learner (sp=0)
        sp_mask = torch.tensor([1.0, 0.0])
        h_eff = 0.5
        ent = 0.2
        lam = 1.0

        tgt_lp = imex_rnad_target_logprobs(base_lp, reg_lp, mask, sp_mask, lam, ent, h_eff=h_eff)
        # Row 1 (PFSP) MUST ignore reg_lp and match exact analytic MaxEnt softening: log_softmax(exp(-h*ent)*base_lp)
        alpha_pfsp = math.exp(-h_eff * ent)
        expected_r1 = torch.log_softmax(
            torch.tensor([alpha_pfsp * base_lp[1, 0].item(), alpha_pfsp * base_lp[1, 1].item(), -1e9, -1e9]),
            dim=-1,
        )
        self.assertTrue(torch.allclose(tgt_lp[1, :2], expected_r1[:2], atol=1e-6))
        # Row 0 (SP) MUST move strictly toward reg_lp (action 2 probability increases)
        self.assertGreater(tgt_lp[0, 2].exp().item(), base_lp[0, 2].exp().item())
        # Illegal actions have ~0 probability
        self.assertLess(tgt_lp[0, 3].exp().item(), 1e-6)
        self.assertLess(tgt_lp[1, 2].exp().item(), 1e-6)

    def test_imex_forward_kl_a_stable_under_huge_lambda_and_finite_grads(self) -> None:
        logits = nn.Parameter(torch.randn(8, 12))
        mask = torch.ones(8, 12)
        mask[:, 8:] = 0.0
        cur_lp = torch.log_softmax(logits.masked_fill(mask < 0.5, -1e9), dim=-1)
        base_lp = cur_lp.detach().clone()
        reg_lp = torch.log_softmax(torch.randn(8, 12).masked_fill(mask < 0.5, -1e9), dim=-1)
        lm = torch.ones(8)
        sp = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

        loss = imex_rnad_forward_kl_loss(
            cur_lp, base_lp, reg_lp, mask, lm, sp, lambda_kl=100.0, ent_coef=1.0, h_eff=1.0
        )
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(logits.grad)
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_anderson_accelerator_converges_bilinear_rotation_to_origin(self) -> None:
        # Pure bilinear zero-sum cycle: z_{k+1} = R(theta) z_k (fixed point at 0, norm never shrinks!)
        # Anderson Acceleration MUST extrapolate directly to the equilibrium 0.
        theta = 0.35
        rot = torch.tensor(
            [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
            dtype=torch.float32,
        )
        z = torch.tensor([1.0, 0.0], dtype=torch.float32)
        aa = AndersonAccelerator(m=6, reg=1e-6)
        for _ in range(8):
            aa.record([("z", z)])
            z = rot @ z
        sd = aa.extrapolate_state_dict()
        self.assertIsNotNone(sd)
        assert sd is not None
        self.assertLess(sd["z"].norm().item(), 1e-2, f"Expected AA near equilibrium 0, got {sd['z']}")

    def test_past_extragradient_lookahead_exact_formula(self) -> None:
        src = nn.Linear(4, 2, bias=False)
        dst = nn.Linear(4, 2, bias=False)
        peg = PastExtragradientHelper(beta=0.5)
        with torch.no_grad():
            src.weight.fill_(1.0)
        peg.write_lookahead_into_(dst, src)
        self.assertTrue(torch.allclose(dst.weight, torch.ones_like(dst.weight)))
        with torch.no_grad():
            src.weight.fill_(3.0)
        peg.write_lookahead_into_(dst, src)
        # theta_hat = 3.0 + 0.5 * (3.0 - 1.0) = 4.0
        self.assertTrue(torch.allclose(dst.weight, torch.full_like(dst.weight, 4.0)))


if __name__ == "__main__":
    unittest.main()
