# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for Probe `12.3` Python-only `v12` schema (`model_v12.py`).

Includes:
- `Core-32 + Context-96` (`ACTOR_OBS_DIM=3220`, `GLOBAL=148`, `RESERVED[7]` zero-masked)
- 0-token `my_pile_bag_fc` (tok 30) & `opp_played_bag_fc` (tok 120) + empty-bag NaN safety
- Full 7-point `@CherryC9H13N` regression suite for `#14` factored Bernoulli mulligan
- `#15` factored 4-way bilinear `ptr_sub_target` safe bypass (`sub_mask.sum(-1) == 0`) & bank routing
"""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from retaim_train.model_v12 import (
    SUB_TARGET_SKILL_IDS,
    SUB_TARGET_SLOTS,
    V12_ACTOR_OBS_DIM,
    V12_GLOBAL_FEAT_DIM,
    V12_MY_PILE_BAG_SLOTS,
    V12_NUM_ENTITY_TOKENS,
    V12_OPP_PLAYED_BAG_SLOTS,
    V12_PRIVILEGED_DIM,
    V12_RESERVED_TOK_LEN,
    V12_RESERVED_TOK_START,
    V12_TOKEN_FEAT_DIM,
    RetaimNetV12,
    RetaimNetV12Config,
    factored_mulligan_logprob_entropy_kl,
    factored_mulligan_sample,
    factored_sub_target_logprob_entropy_kl,
    factored_sub_target_logprobs,
)


def _reference_32way_mulligan_no_bmull(
    w_slots: torch.Tensor,
    n: int,
    ref_w_slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Explicit 32-way enumeration over `m = 0..2^n-1` with zero `b_mull`."""
    num_masks = 1 << n
    bits = torch.zeros((10, num_masks), dtype=torch.float32)
    for i in range(n):
        for m in range(num_masks):
            if ((m >> i) & 1) != 0:
                bits[i, m] = 1.0
    logits = w_slots.float() @ bits  # [B, 2^n], explicit zero b_mull!
    lsm = F.log_softmax(logits, dim=-1)
    probs = torch.exp(lsm)
    ent = -(probs * lsm).sum(dim=-1)
    kl: torch.Tensor | None = None
    if ref_w_slots is not None:
        rlogits = ref_w_slots.float() @ bits
        rlsm = F.log_softmax(rlogits, dim=-1)
        rprobs = torch.exp(rlsm)
        kl = (rprobs * (rlsm - lsm)).sum(dim=-1)
    return lsm, ent, kl


class TestV12Schema(unittest.TestCase):
    def _small_model(self) -> RetaimNetV12:
        cfg = RetaimNetV12Config(
            d_model=64,
            n_heads=4,
            n_layers=2,
            ffn_mult=2,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            attn_backend="math",
            use_peri_ln=False,
        )
        return RetaimNetV12(cfg)

    def _dummy_batch(self, bsz: int = 3) -> tuple[torch.Tensor, ...]:
        obs = torch.zeros((bsz, V12_ACTOR_OBS_DIM), dtype=torch.float32)
        obs[:, 0] = 0.2
        # Mark Core-32 + active ctx slots present; RESERVED[121..128] strictly 0.0
        for tok in range(V12_RESERVED_TOK_START):
            obs[:, V12_GLOBAL_FEAT_DIM + tok * V12_TOKEN_FEAT_DIM] = 1.0
        tok_ids = torch.zeros((bsz, V12_NUM_ENTITY_TOKENS), dtype=torch.long)
        tok_ids[:, :6] = 1
        eq_ids = torch.zeros((bsz, 24), dtype=torch.long)
        mask = torch.zeros((bsz, 122), dtype=torch.float32)
        mask[:, 67] = 1.0  # DeclareEnd legal
        mask[:, 3] = 1.0
        priv = torch.zeros((bsz, V12_PRIVILEGED_DIM), dtype=torch.float32)
        my_bag = torch.zeros((bsz, V12_MY_PILE_BAG_SLOTS), dtype=torch.long)
        opp_bag = torch.zeros((bsz, V12_OPP_PLAYED_BAG_SLOTS), dtype=torch.long)
        my_bag[:, :3] = 201
        opp_bag[:, :2] = 205
        return obs, tok_ids, eq_ids, mask, priv, my_bag, opp_bag

    def test_model_v12_forward_backward_and_empty_bags(self) -> None:
        torch.manual_seed(0)
        model = self._small_model()
        obs, tok_ids, eq_ids, mask, priv, my_bag, opp_bag = self._dummy_batch(bsz=3)
        sub_mask = torch.tensor(
            [
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],  # all-zero safe bypass
                [0.0, 1.0, 1.0, 1.0],
            ]
        )
        use_summons = torch.tensor([False, False, True])
        out = model(
            obs,
            tok_ids,
            eq_ids,
            mask,
            priv,
            my_pile_bag_ids=my_bag,
            opp_played_bag_ids=opp_bag,
            sub_target_mask=sub_mask,
            sub_target_use_summons=use_summons,
        )
        self.assertEqual(out.log_probs.shape, (3, 122))
        self.assertEqual(out.mull_w_slots.shape, (3, 10))
        self.assertEqual(out.sub_target_log_probs.shape, (3, SUB_TARGET_SLOTS))
        self.assertEqual(out.v_oracle_logits.shape, (3, 31))
        self.assertEqual(out.belief_pred.shape, (3, V12_PRIVILEGED_DIM))
        self.assertTrue(torch.isfinite(out.log_probs).all())
        self.assertTrue(torch.isfinite(out.sub_target_log_probs).all())
        self.assertTrue((out.sub_target_log_probs[1] == 0.0).all())

        # Empty bag inputs produce finite output & grads (no 0/0 NaN)
        out_empty = model(
            obs,
            tok_ids,
            eq_ids,
            mask,
            priv,
            my_pile_bag_ids=torch.zeros_like(my_bag),
            opp_played_bag_ids=torch.zeros_like(opp_bag),
            sub_target_mask=torch.zeros_like(sub_mask),
        )
        loss = (
            out.log_probs[:, 67].mean()
            + out.mull_w_slots.mean()
            + out.sub_target_log_probs.mean()
            + out.oracle_win_logit.mean()
            + out_empty.p_win_logit.mean()
        )
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"non-finite grad in {name}")

        # Verify RESERVED[7] layout constants
        self.assertEqual(V12_RESERVED_TOK_START, 121)
        self.assertEqual(V12_RESERVED_TOK_LEN, 7)
        self.assertEqual(V12_ACTOR_OBS_DIM, 3220)
        self.assertEqual(SUB_TARGET_SKILL_IDS, (17092, 3130031, 332010, 332011))

    # ------------------------------------------------------------------
    # Full 7-point @CherryC9H13N regression suite for `#14` Mulligan
    # ------------------------------------------------------------------

    def test_14_point1_exact_match_vs_32way_softmax_no_bmull_n0_to_5(self) -> None:
        torch.manual_seed(14)
        for n in range(6):
            w = torch.randn(4, 10) * 1.2
            ref_w = torch.randn(4, 10) * 0.9
            occ = torch.zeros(4, 10)
            if n > 0:
                occ[:, :n] = 1.0
            ref_lsm, ref_ent, ref_kl = _reference_32way_mulligan_no_bmull(w, n, ref_w)
            assert ref_kl is not None
            for m in range(1 << n):
                act = torch.full((4,), m, dtype=torch.long)
                lp, ent, kl = factored_mulligan_logprob_entropy_kl(w, act, occ, ref_w)
                assert kl is not None
                torch.testing.assert_close(lp, ref_lsm[:, m], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(ent, ref_ent, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(kl, ref_kl, atol=1e-5, rtol=1e-5)

    def test_14_point2_full_normalization_n6_8_10(self) -> None:
        torch.manual_seed(15)
        for n in (6, 8, 10):
            w = torch.randn(10) * 0.8
            occ = torch.zeros(10)
            occ[:n] = 1.0
            num_masks = 1 << n
            acts = torch.arange(num_masks, dtype=torch.long)
            lps, ents, _ = factored_mulligan_logprob_entropy_kl(
                w.unsqueeze(0).expand(num_masks, -1),
                acts,
                occ.unsqueeze(0).expand(num_masks, -1),
            )
            total_prob = torch.exp(lps).sum().item()
            self.assertAlmostEqual(total_prob, 1.0, places=5)
            # Check exact entropy = -sum p log p
            expected_ent = -(torch.exp(lps) * lps).sum().item()
            self.assertAlmostEqual(ents[0].item(), expected_ent, places=5)

    def test_14_point3_edge_actions_last_all_none_and_n0_no_nan(self) -> None:
        w = torch.randn(4, 10, requires_grad=True)
        ref_w = torch.randn(4, 10)
        occ = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # last-card only (bit 9)
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # all cards
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # none
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # n=0 empty hand
            ],
            dtype=torch.float32,
        )
        acts = torch.tensor([1 << 9, (1 << 10) - 1, 0, 0], dtype=torch.long)
        lp, ent, kl = factored_mulligan_logprob_entropy_kl(w, acts, occ, ref_w)
        assert kl is not None
        self.assertTrue(torch.isfinite(lp).all())
        self.assertTrue(torch.isfinite(ent).all())
        self.assertTrue(torch.isfinite(kl).all())
        self.assertEqual(lp[3].item(), 0.0)
        self.assertEqual(ent[3].item(), 0.0)
        self.assertEqual(kl[3].item(), 0.0)
        (lp.sum() + ent.sum() + kl.sum()).backward()
        assert w.grad is not None
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertTrue((w.grad[3] == 0.0).all())

    def test_14_point4_duplicate_slots_5_and_6_independent(self) -> None:
        w = torch.zeros(1, 10)
        w[0, 5] = 2.0
        w[0, 6] = -2.0
        occ = torch.zeros(1, 10)
        occ[0, 5] = 1.0
        occ[0, 6] = 1.0
        lp_5, _, _ = factored_mulligan_logprob_entropy_kl(w, torch.tensor([1 << 5]), occ)
        lp_6, _, _ = factored_mulligan_logprob_entropy_kl(w, torch.tensor([1 << 6]), occ)
        lp_both, _, _ = factored_mulligan_logprob_entropy_kl(
            w, torch.tensor([(1 << 5) | (1 << 6)]), occ
        )
        lp_none, _, _ = factored_mulligan_logprob_entropy_kl(w, torch.tensor([0]), occ)
        self.assertGreater(lp_5.item(), lp_6.item())
        total = (
            torch.exp(lp_5) + torch.exp(lp_6) + torch.exp(lp_both) + torch.exp(lp_none)
        ).item()
        self.assertAlmostEqual(total, 1.0, places=6)

    def test_14_point5_gradient_isolation_unoccupied_slots(self) -> None:
        torch.manual_seed(16)
        w = torch.randn(3, 10, requires_grad=True)
        ref_w = torch.randn(3, 10)
        occ = torch.tensor(
            [
                [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 1, 0, 1, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.float32,
        )
        acts = torch.tensor([0b101, 0b10101, 0b1111111111], dtype=torch.long)
        lp, ent, kl = factored_mulligan_logprob_entropy_kl(w, acts, occ, ref_w)
        assert kl is not None
        (lp.sum() + 0.5 * ent.sum() + 0.2 * kl.sum()).backward()
        assert w.grad is not None
        self.assertTrue((w.grad[occ == 0] == 0.0).all())
        self.assertTrue(torch.isfinite(w.grad).all())

    def test_14_point6_torch_compile_fixed_shape_smoke(self) -> None:
        @torch.compile(backend="eager")
        def compiled_fn(w: torch.Tensor, act: torch.Tensor, occ: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            lp, ent, _ = factored_mulligan_logprob_entropy_kl(w, act, occ)
            return lp, ent

        w = torch.randn(4, 10, requires_grad=True)
        act = torch.tensor([0, 5, 1 << 9, (1 << 10) - 1], dtype=torch.long)
        occ_a = torch.tensor(
            [
                [0] * 10,
                [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
                [1] * 10,
                [1] * 10,
            ],
            dtype=torch.float32,
        )
        lp_a, ent_a = compiled_fn(w, act, occ_a)
        lp_ref, ent_ref, _ = factored_mulligan_logprob_entropy_kl(w, act, occ_a)
        torch.testing.assert_close(lp_a, lp_ref)
        torch.testing.assert_close(ent_a, ent_ref)
        (lp_a.sum() + ent_a.sum()).backward()
        assert w.grad is not None
        self.assertTrue(torch.isfinite(w.grad).all())

    def test_14_point7_sample_matches_exact_logprob(self) -> None:
        g = torch.Generator().manual_seed(99)
        w = torch.randn(8, 10)
        occ = torch.zeros(8, 10)
        occ[:, :6] = 1.0
        bitmask, lp_sample = factored_mulligan_sample(w, occ, generator=g)
        # Never sets unoccupied bits
        self.assertTrue(((bitmask >> 6) == 0).all())
        lp_check, _, _ = factored_mulligan_logprob_entropy_kl(w, bitmask, occ)
        torch.testing.assert_close(lp_sample, lp_check)

    # ------------------------------------------------------------------
    # `#15` Factored 4-way bilinear `ptr_sub_target` tests
    # ------------------------------------------------------------------

    def test_15_sub_target_zero_mask_safe_bypass_and_grad(self) -> None:
        torch.manual_seed(21)
        q = torch.randn(4, 32, requires_grad=True)
        k = torch.randn(4, 4, 32, requires_grad=True)
        ref_lsm = torch.zeros(4, 4)
        sub_mask = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],  # safe bypass
                [1.0, 1.0, 1.0, 0.0],  # 3 valid slots (my_chars)
                [1.0, 1.0, 1.0, 1.0],  # 4 valid slots (my_summons)
                [0.0, 0.0, 0.0, 0.0],  # safe bypass
            ]
        )
        lsm = factored_sub_target_logprobs(q, k, sub_mask)
        self.assertTrue(torch.isfinite(lsm).all())
        self.assertTrue((lsm[0] == 0.0).all())
        self.assertTrue((lsm[3] == 0.0).all())
        self.assertAlmostEqual(torch.exp(lsm[1, :3]).sum().item(), 1.0, places=5)
        self.assertAlmostEqual(torch.exp(lsm[2, :4]).sum().item(), 1.0, places=5)

        chosen = torch.tensor([0, 2, 3, 1], dtype=torch.long)
        lp, ent, kl = factored_sub_target_logprob_entropy_kl(lsm, chosen, sub_mask, ref_lsm)
        assert kl is not None
        self.assertTrue(torch.isfinite(lp).all())
        self.assertTrue(torch.isfinite(ent).all())
        self.assertTrue(torch.isfinite(kl).all())
        self.assertEqual(lp[0].item(), 0.0)
        self.assertEqual(lp[3].item(), 0.0)
        (lp.sum() + ent.sum() + kl.sum()).backward()
        assert q.grad is not None and k.grad is not None
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertTrue(torch.isfinite(k.grad).all())
        self.assertTrue((q.grad[0] == 0.0).all())
        self.assertTrue((q.grad[3] == 0.0).all())
        self.assertTrue((k.grad[1, 3] == 0.0).all())


if __name__ == "__main__":
    unittest.main()
