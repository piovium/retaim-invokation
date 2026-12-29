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

import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from retaim_train import _retaim_native as native
from retaim_train.cuda_arena import load_eval_net, run_cuda_arena_pool
from retaim_train.deferred_mc import DeferredMcBuffer
from retaim_train.model_v9 import RetaimNetV9, RetaimNetV9Config, export_safetensors_v9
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
    build_bus128_prio_feat_v12,
    export_safetensors_v12,
    factored_mulligan_logprob_entropy_kl,
    factored_mulligan_sample,
    factored_sub_target_logprob_entropy_kl,
    factored_sub_target_logprobs,
    load_and_verify_safetensors_v12,
)
from retaim_train.sliced_muon import classify_param_for_muon
from retaim_train.train import TrainConfig, alloc_step_host_buf, run_training, validate_train_cfg

REPO_ROOT = Path(__file__).resolve().parents[2]
META_TOML = str(REPO_ROOT / "decks" / "meta.toml")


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

    # ------------------------------------------------------------------
    # Probe 12.3 end-to-end Rust PyBatchEnv + train.py + arena wiring
    # ------------------------------------------------------------------

    def test_bus128_prio_feat_matches_rust_bit_exact(self) -> None:
        rust_t = torch.tensor(native.bus128_prio_feat_v12(), dtype=torch.float32).view(128, 3)
        py_t = build_bus128_prio_feat_v12()
        self.assertTrue(torch.equal(rust_t, py_t))

    def test_pybatchenv_v12_steps_finite_and_preserves_v9(self) -> None:
        # Default schema_version=9 hashes and dims must remain untouched.
        self.assertEqual(native.SCHEMA_HASH, 0x127CA9CC2B7AD384)
        self.assertEqual(native.VOCAB_HASH_HEX, "0x65c4c90d1f1ae51c")
        env9 = native.PyBatchEnv(4, 42, 0.0, META_TOML, 0.0)
        self.assertEqual(env9.schema_version, 9)
        self.assertEqual(env9.actor_obs_dim, 2448)
        self.assertEqual(env9.num_entity_tokens, 96)
        self.assertEqual(env9.priv_dim, 64)

        env12 = native.PyBatchEnv(4, 42, 0.0, META_TOML, 0.0, schema_version=12)
        self.assertEqual(env12.schema_version, 12)
        self.assertEqual(env12.actor_obs_dim, V12_ACTOR_OBS_DIM)
        self.assertEqual(env12.num_entity_tokens, V12_NUM_ENTITY_TOKENS)
        self.assertEqual(env12.priv_dim, V12_PRIVILEGED_DIM)

        # Mismatched StepBufPtrs MUST fail closed.
        _buf9, ptrs9 = alloc_step_host_buf(4, is_bf16=False, pin=False, priv_dim=64, schema_version=9)
        with self.assertRaises(ValueError):
            env12.encode_all_into_ptrs(ptrs9)

        buf12, ptrs12 = alloc_step_host_buf(
            4, is_bf16=False, pin=False, priv_dim=V12_PRIVILEGED_DIM, schema_version=12
        )
        buf12["obs"].fill_(1.0)
        buf12["tok"].fill_(7)
        buf12["my_pile_bag"].fill_(-1)
        buf12["opp_played_bag"].fill_(-1)
        env12.encode_all_into_ptrs(ptrs12)
        self.assertTrue(torch.isfinite(buf12["obs"]).all())
        self.assertTrue(torch.isfinite(buf12["priv"]).all())
        self.assertTrue((buf12["tok"][:, V12_RESERVED_TOK_START:] == 0).all())
        res_start = V12_GLOBAL_FEAT_DIM + V12_RESERVED_TOK_START * V12_TOKEN_FEAT_DIM
        self.assertTrue((buf12["obs"][:, res_start:] == 0.0).all())
        self.assertTrue((buf12["my_pile_bag"] >= 0).all())
        self.assertTrue((buf12["my_pile_bag"] > 0).any())
        self.assertTrue((buf12["opp_played_bag"] == 0).all())

        # Step cleanly for 4 ticks
        for _ in range(4):
            acts = buf12["mask"].argmax(dim=-1).to(torch.int64).contiguous()
            env12.step_range_into_ptrs(0, 4, acts.data_ptr(), True, ptrs12)
            self.assertTrue(torch.isfinite(buf12["obs"]).all())
            self.assertTrue((buf12["my_pile_bag"] >= 0).all())
            self.assertTrue((buf12["opp_played_bag"] >= 0).all())

        # mine_lethal_into_ptrs fails closed on schema_version=12
        dummy = torch.zeros((1,), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "schema_version=12"):
            env12.mine_lethal_into_ptrs(
                1,
                dummy.data_ptr(),
                dummy.data_ptr(),
                dummy.data_ptr(),
                dummy.data_ptr(),
                dummy.data_ptr(),
            )

    def test_v12_mulligan_toggle_export_reload_and_deferred_mc_bags(self) -> None:
        torch.manual_seed(3)
        cfg_std = RetaimNetV12Config(
            d_model=64, n_heads=4, n_layers=2, attn_backend="math", use_factored_mulligan=False
        )
        cfg_fac = RetaimNetV12Config(
            d_model=64, n_heads=4, n_layers=2, attn_backend="math", use_factored_mulligan=True
        )
        m_std = RetaimNetV12(cfg_std)
        m_fac = RetaimNetV12(cfg_fac)
        m_fac.load_state_dict(m_std.state_dict(), strict=True)

        obs, tok_ids, eq_ids, _mask, priv, my_bag, opp_bag = self._dummy_batch(bsz=2)
        mull_mask = torch.zeros((2, 122), dtype=torch.float32)
        mull_mask[:, 68:100] = 1.0  # all 32 mulligan actions legal

        out_std = m_std(obs, tok_ids, eq_ids, mull_mask, priv, my_pile_bag_ids=my_bag, opp_played_bag_ids=opp_bag)
        out_fac = m_fac(obs, tok_ids, eq_ids, mull_mask, priv, my_pile_bag_ids=my_bag, opp_played_bag_ids=opp_bag)
        self.assertEqual(out_std.mull_w_slots.shape, (2, 10))
        self.assertEqual(out_fac.mull_w_slots.shape, (2, 10))
        # Factored mode zeroes mulligan slice -> uniform log(1/32); standard mode is non-uniform.
        expected_unif = -torch.log(torch.tensor(32.0))
        torch.testing.assert_close(
            out_fac.log_probs[:, 68:100], torch.full((2, 32), expected_unif.item()), atol=1e-5, rtol=1e-5
        )
        self.assertGreater(out_std.log_probs[:, 68:100].std().item(), 1e-4)

        with tempfile.TemporaryDirectory(prefix="retaim_v12_export_") as td:
            p_std = Path(td) / "v12_std.safetensors"
            meta = export_safetensors_v12(m_std, p_std, cfg_std)
            self.assertEqual(meta["schema_version"], "12")
            self.assertEqual(meta["factored_mulligan"], "false")
            load_and_verify_safetensors_v12(p_std, cfg_std, device="cpu")
            with self.assertRaises(ValueError):
                load_and_verify_safetensors_v12(p_std, cfg_fac, device="cpu")

            # Cross-schema arena v12 vs v9 smoke
            cfg9 = RetaimNetV9Config(
                d_model=64,
                n_heads=4,
                n_layers=2,
                attn_backend="math",
                use_gts_ir_net=False,
                use_block_attnres=False,
            )
            p9 = Path(td) / "v9.safetensors"
            export_safetensors_v9(RetaimNetV9(cfg9), p9, cfg9)
            l12, _ = load_eval_net(p_std, torch.device("cpu"), attn_backend="math")
            l9, _ = load_eval_net(p9, torch.device("cpu"), attn_backend="math")
            res = run_cuda_arena_pool(
                l12, l9, torch.device("cpu"), META_TOML, "meta", num_games=4, seed=42, amp_dtype=None, max_steps=32
            )
            self.assertEqual(res.total_games, 4)
            # Reverse orientation: sv_a=9 vs sv_b=12
            res_rev = run_cuda_arena_pool(
                l9, l12, torch.device("cpu"), META_TOML, "meta", num_games=4, seed=42, amp_dtype=None, max_steps=32
            )
            self.assertEqual(res_rev.total_games, 4)

        # DeferredMcBuffer preserves v12 bag tensors across rollout boundary
        dmc = DeferredMcBuffer(num_envs=2, max_pending_per_env=16, max_ready_cap=64)
        obs_r = torch.zeros((2, 2, V12_ACTOR_OBS_DIM))
        tok_r = torch.zeros((2, 2, V12_NUM_ENTITY_TOKENS), dtype=torch.int32)
        eq_r = torch.zeros((2, 2, 24), dtype=torch.int32)
        priv_r = torch.zeros((2, 2, V12_PRIVILEGED_DIM))
        act_r = torch.zeros((2, 2), dtype=torch.uint8)
        keep_r = torch.ones((2, 2))
        done_r = torch.zeros((2, 2), dtype=torch.uint8)
        win_r = torch.full((2, 2), 255, dtype=torch.uint8)
        mpb_r = torch.full((2, 2, V12_MY_PILE_BAG_SLOTS), 11, dtype=torch.int32)
        opb_r = torch.full((2, 2, V12_OPP_PLAYED_BAG_SLOTS), 22, dtype=torch.int32)
        _mcg, ready0, _st0 = dmc.ingest_rollout(
            obs_r, tok_r, eq_r, priv_r, act_r, keep_r, done_r, win_r,
            my_pile_bag=mpb_r, opp_played_bag=opb_r,
        )
        self.assertIsNone(ready0)
        done_r[0, 0] = 1
        win_r[0, 0] = 0
        _mcg, ready1, _st1 = dmc.ingest_rollout(
            obs_r, tok_r, eq_r, priv_r, act_r, keep_r, done_r, win_r,
            my_pile_bag=mpb_r, opp_played_bag=opb_r,
        )
        assert ready1 is not None
        self.assertIn("my_pile_bag", ready1)
        self.assertIn("opp_played_bag", ready1)
        self.assertTrue((ready1["my_pile_bag"] == 11).all())
        self.assertTrue((ready1["opp_played_bag"] == 22).all())

    def test_v12_forward_rollout_and_bootstrap_return_pwin_probs(self) -> None:
        cfg = RetaimNetV12Config(d_model=64, n_heads=4, n_layers=2)
        net = RetaimNetV12(cfg).eval()
        with torch.no_grad():
            net.pwin_fc2.bias.fill_(6.0)
        obs = torch.zeros((2, V12_ACTOR_OBS_DIM), dtype=torch.float32)
        tok = torch.zeros((2, V12_NUM_ENTITY_TOKENS), dtype=torch.long)
        eq = torch.zeros((2, int(native.CHAR_EQUIP_SLOTS)), dtype=torch.long)
        priv = torch.zeros((2, V12_PRIVILEGED_DIM), dtype=torch.float32)
        mask = torch.ones((2, int(native.ACTION_SPACE_SIZE)), dtype=torch.float32)
        with torch.no_grad():
            _lp, _vo, pw_roll = net.forward_rollout(obs, tok, eq, priv, mask)
            _vb, pw_boot = net.forward_bootstrap(obs, tok, eq, priv)
            _owl, pw_logit = net.forward_win_heads(obs, tok, eq, priv)
            _lps, v_search = net.forward_search(obs, tok, eq, mask)
        self.assertTrue((pw_logit > 5.0).all())
        self.assertTrue(((pw_roll > 0.99) & (pw_roll <= 1.0)).all())
        self.assertTrue(((pw_boot > 0.99) & (pw_boot <= 1.0)).all())
        self.assertTrue(torch.allclose(pw_roll, torch.sigmoid(pw_logit), atol=1e-6))
        self.assertTrue(torch.allclose(pw_boot, torch.sigmoid(pw_logit), atol=1e-6))
        self.assertTrue(torch.allclose(v_search, 2.0 * pw_roll - 1.0, atol=1e-6))

    def test_v12_train_py_cpu_smoke(self) -> None:
        with self.assertRaisesRegex(ValueError, "factored-mulligan"):
            validate_train_cfg(
                TrainConfig(preset="cpu", arch="v12", schema_version=12, use_factored_mulligan=True)
            )
        with tempfile.TemporaryDirectory(prefix="retaim_v12_train_smoke_") as td:
            save_p = str(Path(td) / "v12_smoke")
            cfg = TrainConfig(
                preset="cpu",
                arch="v12",
                schema_version=12,
                num_envs=8,
                rollout_steps=8,
                total_updates=1,
                minibatch_size=16,
                grad_accum=1,
                ppo_epochs=1,
                ppg_every=1,
                ppg_deferred_anchor=True,
                deferred_mc_value=True,
                lr=3e-4,
                d_model=64,
                n_heads=4,
                n_layers=2,
                attn_backend="math",
                compile_mode="none",
                precision="f32",
                optimizer="adamw",
                eval_every=0,
                save_every=1,
                log_every=1,
                pfsp_pool_size=2,
                pfsp_snapshot_every=1,
                decks_path=META_TOML,
                save_path=save_p,
                seed=7,
            )
            run_training(cfg)
            self.assertTrue(Path(f"{save_p}_gen/LATEST.json").exists())

    def test_v12_sidecar_metadata_and_sha256_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="retaim_v12_sidecar_") as td:
            sem_p = Path(td) / "static_sem_v12.bin"
            bus_p = Path(td) / "gts_bus_v12.bin"
            # Minimal valid 1-record sparse files: u16LE vocab_id=1 + 64*f32LE
            sem_p.write_bytes(struct.pack("<H64f", 1, *([0.25] * 64)))
            bus_p.write_bytes(struct.pack("<H64f", 1, *([0.125] * 64)))
            cfg_sc = RetaimNetV12Config(
                d_model=64,
                n_heads=4,
                n_layers=2,
                attn_backend="math",
                static_sem_v12_path=str(sem_p),
                gts_bus_v12_path=str(bus_p),
            )
            m_sc = RetaimNetV12(cfg_sc)
            ckpt_p = Path(td) / "v12_sc.safetensors"
            meta = export_safetensors_v12(m_sc, ckpt_p, cfg_sc)
            self.assertEqual(meta["sem_table_source"], "sidecar:static_sem_v12.bin")
            self.assertEqual(meta["bus_table_source"], "sidecar:gts_bus_v12.bin")
            self.assertEqual(len(meta["sem_table_sha256"]), 64)
            self.assertEqual(len(meta["bus_table_sha256"]), 64)

            # Structural config mismatch MUST fail closed.
            for bad_cfg in (
                RetaimNetV12Config(d_model=64, n_heads=4, n_layers=2, attn_backend="math", use_peri_ln=True, static_sem_v12_path=str(sem_p), gts_bus_v12_path=str(bus_p)),
                RetaimNetV12Config(d_model=64, n_heads=4, n_layers=2, attn_backend="math", ffn_mult=3, static_sem_v12_path=str(sem_p), gts_bus_v12_path=str(bus_p)),
                RetaimNetV12Config(d_model=64, n_heads=4, n_layers=2, attn_backend="math", id_soft_cap_radius=2.0, static_sem_v12_path=str(sem_p), gts_bus_v12_path=str(bus_p)),
                RetaimNetV12Config(d_model=64, n_heads=4, n_layers=2, attn_backend="math"),  # missing sidecars
            ):
                with self.assertRaises(ValueError):
                    load_and_verify_safetensors_v12(ckpt_p, bad_cfg, device="cpu")

            # load_eval_net MUST fail closed without sidecar env vars, and succeed with matching env vars.
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("RETAIM_V12_STATIC_SEM_BIN", None)
                os.environ.pop("RETAIM_V12_GTS_BUS_BIN", None)
                with self.assertRaisesRegex(ValueError, "RETAIM_V12_STATIC_SEM_BIN"):
                    load_eval_net(ckpt_p, torch.device("cpu"), attn_backend="math")

            with patch.dict(
                os.environ,
                {"RETAIM_V12_STATIC_SEM_BIN": str(sem_p), "RETAIM_V12_GTS_BUS_BIN": str(bus_p)},
                clear=False,
            ):
                loaded, _ = load_eval_net(ckpt_p, torch.device("cpu"), attn_backend="math")
                self.assertIsInstance(loaded, RetaimNetV12)

            # Mutating sidecar bytes -> SHA-256 mismatch MUST fail closed.
            sem_p.write_bytes(struct.pack("<H64f", 1, *([0.5] * 64)))
            with (
                patch.dict(
                    os.environ,
                    {"RETAIM_V12_STATIC_SEM_BIN": str(sem_p), "RETAIM_V12_GTS_BUS_BIN": str(bus_p)},
                    clear=False,
                ),
                self.assertRaisesRegex(ValueError, "sem_table_sha256"),
            ):
                load_eval_net(ckpt_p, torch.device("cpu"), attn_backend="math")

    def test_v12_sliced_muon_adamw_routing(self) -> None:
        m = self._small_model()
        params = dict(m.named_parameters())
        for name in (
            "full_bus128.bus_gate.weight",
            "full_bus128.bus_prio_proj.weight",
            "my_pile_bag_fc.weight",
            "opp_played_bag_fc.weight",
            "ptr_sub_target_q.weight",
        ):
            self.assertIn(name, params, f"missing expected v12 param {name}")
            self.assertEqual(
                classify_param_for_muon(name, params[name]),
                0,
                f"expected {name} routed to AdamW (0), not SlicedSOAP/Muon",
            )


if __name__ == "__main__":
    unittest.main()
