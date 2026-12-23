# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Comprehensive CPU unit, mathematical-identity, and ablation tests for `RetaimNetV7`."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from retaim_train.model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    GLOBAL_FEAT_DIM,
    HAND_BANK_FEAT_START,
    MY_HANDS_LEN,
    MY_HANDS_TOK_START,
    NUM_ENTITY_TOKENS,
    PRIVILEGED_DIM,
    TOKEN_FEAT_DIM,
    TOTAL_CHARS_LEN,
    VOCAB_SIZE,
    RetaimNet,
    RetaimNetConfig,
)
from retaim_train.model_v7 import (
    ADT_NUM_MODES,
    BUS_CHANNELS,
    HJI_CBF_DIM,
    PMP_DICE_LANES,
    ForwardAllV7Out,
    RetaimNetV7,
    RetaimNetV7Config,
    adt_dwell_js_loss,
    adt_mode_entropy,
    apply_givens,
    apply_givens_transpose,
    compute_givens_cs,
    expectile_loss,
    export_safetensors_v7,
    load_and_verify_safetensors_v7,
)


def _make_batch(
    bsz: int = 4,
    seed: int = 12345,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    actor_obs = torch.randn((bsz, ACTOR_OBS_DIM), generator=g, dtype=torch.float32) * 0.1
    # Mark entity tokens live (feature 0 = 1.0) and populate valid 5-bank one-hot on hand tokens
    # so pair-aware PlayCard pointer and live-core masking exercise all paths.
    t_view = actor_obs[:, GLOBAL_FEAT_DIM : GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM].view(
        bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM
    )
    t_view[:, :, 0] = 1.0
    t_view[:, MY_HANDS_TOK_START : MY_HANDS_TOK_START + MY_HANDS_LEN, HAND_BANK_FEAT_START : HAND_BANK_FEAT_START + 5] = 0.0
    for h_idx in range(MY_HANDS_LEN):
        bank = h_idx % 5
        t_view[:, MY_HANDS_TOK_START + h_idx, HAND_BANK_FEAT_START + bank] = 1.0

    token_ids = torch.randint(1, 50, (bsz, NUM_ENTITY_TOKENS), generator=g, dtype=torch.int64)
    char_equip_ids = torch.randint(1, 50, (bsz, CHAR_EQUIP_SLOTS), generator=g, dtype=torch.int64)
    critic_priv = torch.randn((bsz, PRIVILEGED_DIM), generator=g, dtype=torch.float32) * 0.1
    action_mask = torch.zeros((bsz, ACTION_SPACE_SIZE), dtype=torch.float32)
    # Enable actions across switch, skill, play-card (banks 0..4), tuning, declare-end, mulligan, reroll, select, tech
    action_mask[:, :20] = 1.0
    action_mask[:, 57:75] = 1.0
    action_mask[:, 100:122] = 1.0
    return actor_obs, token_ids, char_equip_ids, critic_priv, action_mask


def _small_cfg(**overrides) -> RetaimNetV7Config:
    base = {
        "d_model": 32,
        "n_heads": 2,
        "n_layers": 4,
        "ffn_mult": 2,
        "actor_h3_blocks": 0,
        "critic_h3_blocks": 1,
        "r0_d_model": 24,
        "r0_n_heads": 2,
        "r0_n_layers": 2,
        "pair_dim": 8,
        "bus_channels": 16,
        "attn_backend": "math",
    }
    base.update(overrides)
    return RetaimNetV7Config(**base)


def _count_params(mod: torch.nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


def _full_v7_loss(out: ForwardAllV7Out) -> torch.Tensor:
    loss = (
        -out.log_probs[:, :20].mean()
        + out.v_oracle_logits.square().mean()
        + out.oracle_win_logit.square().mean()
        + out.p_win_logit.square().mean()
        + out.belief_pred.square().mean()
        + out.aux_eor_hp.square().mean()
        + out.aux_eor_ko.square().mean()
        + out.aux_char_surv.square().mean()
    )
    if out.mode_probs is not None:
        loss = loss - 0.01 * adt_mode_entropy(out.mode_probs)
    if out.belief_static is not None:
        loss = loss + out.belief_static.square().mean()
    if out.log_bf is not None:
        loss = loss + 0.1 * out.log_bf.square().mean()
    if out.hji_cbf is not None:
        loss = loss + expectile_loss(out.hji_cbf, torch.zeros_like(out.hji_cbf), tau=0.15)
    if out.pmp_lambda is not None:
        loss = loss + out.pmp_lambda.square().mean()
    if out.v_jump is not None:
        loss = loss + out.v_jump.square().mean()
    return loss


class ModelV7Test(unittest.TestCase):
    def test_parameter_counts_and_ablation_ladder(self) -> None:
        """Verify exact v6 baseline parity, per-stack deltas, and C1/C2/C3/C4 parameter budgets."""
        v6_ref = RetaimNet(RetaimNetConfig(d_model=384, n_heads=6, n_layers=6, ffn_mult=2))
        n_v6 = _count_params(v6_ref)

        n_base = _count_params(RetaimNetV7(RetaimNetV7Config.v6_baseline(d_model=384, n_heads=6, n_layers=6)))
        self.assertEqual(n_base, n_v6)

        # Individual stack deltas at d=384, h=6, L=6, ffn_mult=2
        stack_bounds = {
            "use_sheaf_bus": (250_000, 450_000),         # spec: +~0.35M
            "use_r0_hypernet": (750_000, 1_050_000),     # spec: +~0.90M
            "use_sheaf_sdpa": (300_000, 500_000),        # spec: +~0.37M
            "use_mini_evoformer": (100_000, 250_000),    # spec: +~0.18M
            "use_adt_modes": (5_000, 40_000),            # spec: +~0.02M
            "use_structured_heads": (15_000, 60_000),    # spec: +~0.04M
        }
        for flag, (lo, hi) in stack_bounds.items():
            cfg = RetaimNetV7Config.v6_baseline(d_model=384, n_heads=6, n_layers=6, **{flag: True})
            delta = _count_params(RetaimNetV7(cfg)) - n_base
            self.assertGreaterEqual(delta, lo, f"{flag} delta={delta:,} < {lo:,}")
            self.assertLessEqual(delta, hi, f"{flag} delta={delta:,} > {hi:,}")

        # Monotonic ablation ladder C0 < C1 < C2 < C3 < C4
        n_c1 = _count_params(RetaimNetV7(RetaimNetV7Config.c1_sheaf_r0(d_model=384, n_heads=6, n_layers=6)))
        n_c2 = _count_params(RetaimNetV7(RetaimNetV7Config.c2_sheaf_sdpa(d_model=384, n_heads=6, n_layers=6)))
        n_c3 = _count_params(RetaimNetV7(RetaimNetV7Config.c3_evoformer(d_model=384, n_heads=6, n_layers=6)))
        n_c4 = _count_params(RetaimNetV7(RetaimNetV7Config.c4_full(d_model=384, n_heads=6, n_layers=6)))
        n_c4_ffn3 = _count_params(
            RetaimNetV7(RetaimNetV7Config.c4_full(d_model=384, n_heads=6, n_layers=6, ffn_mult=3))
        )

        self.assertLess(n_base, n_c1)
        self.assertLess(n_c1, n_c2)
        self.assertLess(n_c2, n_c3)
        self.assertLess(n_c3, n_c4)
        # Full C4: ffn_mult=2 adds ~1.81M over 8.51M v6 (~10.32M); ffn_mult=3 is ~12.09M (in 11.5M-13.5M).
        self.assertTrue(10_000_000 <= n_c4 <= 11_000_000, f"unexpected C4(ffn=2) params: {n_c4:,}")
        self.assertTrue(11_500_000 <= n_c4_ffn3 <= 13_500_000, f"unexpected C4(ffn=3) params: {n_c4_ffn3:,}")

    def test_v6_baseline_exact_parity_with_v6_model(self) -> None:
        """When all six v7 toggles are False, RetaimNetV7 matches v6 RetaimNet bit-for-bit."""
        batch = _make_batch()
        torch.manual_seed(7)
        v6 = RetaimNet(RetaimNetConfig(d_model=32, n_heads=2, n_layers=4, ffn_mult=2, attn_backend="math"))
        v7 = RetaimNetV7(
            RetaimNetV7Config.v6_baseline(d_model=32, n_heads=2, n_layers=4, ffn_mult=2, attn_backend="math")
        )
        v7.load_state_dict(v6.state_dict(), strict=True)
        v6.eval()
        v7.eval()
        with torch.no_grad():
            o6 = v6.forward_all(*batch)
            o7 = v7.forward_all(*batch)
        for a, b in zip(o6, o7[:8], strict=True):
            self.assertLessEqual(float((a - b).abs().max().item()), 1e-6)
        self.assertIsNone(o7.mode_probs)
        self.assertIsNone(o7.belief_static)
        self.assertIsNone(o7.log_bf)
        self.assertIsNone(o7.hji_cbf)
        self.assertIsNone(o7.pmp_lambda)
        self.assertIsNone(o7.v_jump)

    def test_so2_givens_orthogonality_and_antagonistic_transport(self) -> None:
        """Verify exact ||G^T (G x) - x|| < 1e-6, norm preservation, and -I antagonistic transport."""
        g = torch.Generator().manual_seed(99)
        bsz, heads, seq, dh = 4, 6, 32, 64
        x = torch.randn((bsz, heads, seq, dh), generator=g, dtype=torch.float32)
        raw = torch.randn((bsz, heads, seq, dh // 2, 2), generator=g, dtype=torch.float32)

        c, s = compute_givens_cs(raw)
        # Unit-circle norm preservation
        unit_err = float(((c * c + s * s) - 1.0).abs().max().item())
        self.assertLess(unit_err, 1e-6)

        # Exact pullback identity G^T (G x) == x
        gx = apply_givens(x, c, s)
        rec = apply_givens_transpose(gx, c, s)
        err = float((rec - x).abs().max().item())
        self.assertLess(err, 1e-6)

        # Exact Euclidean norm preservation ||G x||_2 == ||x||_2
        norm_err = float((gx.norm(dim=-1) - x.norm(dim=-1)).abs().max().item())
        self.assertLess(norm_err, 1e-5)

        # Exact -I antagonistic transport when cos_raw = -1, sin_raw = 0
        raw_neg = torch.zeros_like(raw)
        raw_neg[..., 0] = -1.0
        c_neg, s_neg = compute_givens_cs(raw_neg)
        neg_x = apply_givens(x, c_neg, s_neg)
        self.assertLess(float((neg_x + x).abs().max().item()), 1e-6)

    def test_r0_hypernet_cache_equivalence_and_broadcast(self) -> None:
        """Verify cached vs uncached forward_search & forward_all match to < 1e-6 (including B=1 broadcast)."""
        actor_obs, token_ids, char_equip_ids, critic_priv, action_mask = _make_batch(bsz=4)
        torch.manual_seed(11)
        net = RetaimNetV7(_small_cfg())
        net.eval()

        with torch.no_grad():
            char_vocab_ids = net.remap_dense_ids(token_ids[:, :TOTAL_CHARS_LEN])
            cache = net.compile_matchup(char_vocab_ids)
            self.assertEqual(tuple(cache.z_char.shape), (4, TOTAL_CHARS_LEN, 32))
            self.assertEqual(tuple(cache.z_matchup.shape), (4, 32))

            lp_u, v_u = net.forward_search(actor_obs, token_ids, char_equip_ids, action_mask)
            lp_c, v_c = net.forward_search(actor_obs, token_ids, char_equip_ids, action_mask, matchup_cache=cache)
            self.assertLess(float((lp_u - lp_c).abs().max().item()), 1e-6)
            self.assertLess(float((v_u - v_c).abs().max().item()), 1e-6)

            out_u = net.forward_all(actor_obs, token_ids, char_equip_ids, critic_priv, action_mask)
            out_c = net.forward_all(
                actor_obs, token_ids, char_equip_ids, critic_priv, action_mask, matchup_cache=cache
            )
            for a, b in zip(out_u, out_c, strict=True):
                assert a is not None and b is not None
                self.assertLess(float((a - b).abs().max().item()), 1e-6)

            # B=1 cached matchup broadcast across B=4 search leaves sharing the same 6 characters
            same_tok = token_ids.clone()
            same_tok[:, :TOTAL_CHARS_LEN] = token_ids[0:1, :TOTAL_CHARS_LEN]
            cache_b1 = net.compile_matchup_from_dense(same_tok[0:1, :TOTAL_CHARS_LEN])
            lp_u2, v_u2 = net.forward_search(actor_obs, same_tok, char_equip_ids, action_mask)
            lp_b1, v_b1 = net.forward_search(
                actor_obs, same_tok, char_equip_ids, action_mask, matchup_cache=cache_b1
            )
            self.assertLess(float((lp_u2 - lp_b1).abs().max().item()), 1e-6)
            self.assertLess(float((v_u2 - v_b1).abs().max().item()), 1e-6)

            # Verify all remaining forward entrypoints accept matchup_cache identically
            for fn_args in (
                (net.forward_policy, (actor_obs, token_ids, char_equip_ids, action_mask)),
                (net.forward_bootstrap, (actor_obs, token_ids, char_equip_ids, critic_priv)),
                (net.forward_rollout, (actor_obs, token_ids, char_equip_ids, critic_priv, action_mask)),
                (net.forward_search_with_belief, (actor_obs, token_ids, char_equip_ids, action_mask)),
                (net.forward_search_with_oracle, (actor_obs, token_ids, char_equip_ids, critic_priv, action_mask)),
            ):
                fn, args = fn_args
                res_u = fn(*args)
                res_c = fn(*args, matchup_cache=cache)
                for a, b in zip(res_u, res_c, strict=True):
                    self.assertLess(float((a - b).abs().max().item()), 1e-6)

    def test_id_dropout_preserves_static_sem_and_noop_in_eval(self) -> None:
        """Verify id_dropout drops learned IDs only (preserving STATIC_SEM/bus) and is a no-op in .eval()."""
        batch = _make_batch()
        torch.manual_seed(42)
        net_off = RetaimNetV7(_small_cfg(id_dropout=0.0))
        net_on = RetaimNetV7(_small_cfg(id_dropout=0.5))
        net_on.load_state_dict(net_off.state_dict())

        # With zeroed id_emb, forced 100% id_dropout MUST leave all outputs identical (STATIC_SEM preserved).
        with torch.no_grad():
            net_off.id_emb.weight.zero_()
            net_on.id_emb.weight.zero_()
        net_off.train()
        net_on.train()
        out_off = net_off.forward_all(*batch)
        with mock.patch("torch.rand", side_effect=lambda shape, **_kw: torch.ones(shape)):
            out_on = net_on.forward_all(*batch)
        for a, b in zip(out_off, out_on, strict=True):
            assert a is not None and b is not None
            self.assertLessEqual(float((a - b).abs().max().item()), 1e-6)

        # With non-zero id_emb, forced 100% id_dropout MUST actually alter policy outputs.
        torch.manual_seed(43)
        nz_off = RetaimNetV7(_small_cfg(id_dropout=0.0))
        nz_on = RetaimNetV7(_small_cfg(id_dropout=0.5))
        nz_on.load_state_dict(nz_off.state_dict())
        nz_off.train()
        nz_on.train()
        o_nz_off = nz_off.forward_all(*batch)
        with mock.patch("torch.rand", side_effect=lambda shape, **_kw: torch.ones(shape)):
            o_nz_on = nz_on.forward_all(*batch)
        self.assertGreater(float((o_nz_off.log_probs - o_nz_on.log_probs).abs().max().item()), 1e-3)

        # In .eval(), id_dropout MUST be an exact no-op.
        nz_off.eval()
        nz_on.eval()
        with torch.no_grad():
            ev_off = nz_off.forward_all(*batch)
            ev_on = nz_on.forward_all(*batch)
        for a, b in zip(ev_off, ev_on, strict=True):
            assert a is not None and b is not None
            self.assertEqual(float((a - b).abs().max().item()), 0.0)

    def test_belief_static_invariant_to_dynamic_board_and_pmp_nonneg(self) -> None:
        """Verify belief_static uses R0 static matchup only, log_bf = belief - static, and pmp_lambda >= 0."""
        obs1, tok1, eq1, priv, mask = _make_batch(bsz=4, seed=101)
        obs2, tok2, eq2, _, _ = _make_batch(bsz=4, seed=202)
        # Keep the 6 character IDs identical while completely changing dynamic board, hand, and equip
        tok2[:, :TOTAL_CHARS_LEN] = tok1[:, :TOTAL_CHARS_LEN]

        for use_r0 in (True, False):
            torch.manual_seed(77)
            net = RetaimNetV7(_small_cfg(use_r0_hypernet=use_r0, use_structured_heads=True))
            net.eval()
            with torch.no_grad():
                o1 = net.forward_all(obs1, tok1, eq1, priv, mask)
                o2 = net.forward_all(obs2, tok2, eq2, priv, mask)
            assert o1.belief_static is not None and o2.belief_static is not None
            assert o1.log_bf is not None and o1.pmp_lambda is not None
            assert o1.hji_cbf is not None and o1.v_jump is not None
            self.assertEqual(float((o1.belief_static - o2.belief_static).abs().max().item()), 0.0)
            self.assertGreater(float((o1.belief_pred - o2.belief_pred).abs().max().item()), 1e-4)
            self.assertLess(float((o1.log_bf - (o1.belief_pred - o1.belief_static)).abs().max().item()), 1e-6)
            self.assertTrue(bool((o1.pmp_lambda >= 0.0).all().item()))
            self.assertEqual(tuple(o1.hji_cbf.shape), (4, HJI_CBF_DIM))
            self.assertEqual(tuple(o1.pmp_lambda.shape), (4, PMP_DICE_LANES))
            self.assertEqual(tuple(o1.v_jump.shape), (4,))

    def test_sheaf_equip_masks_empty_slots_and_bus_table_swap(self) -> None:
        """Verify empty equipment slots (`eq_id == 0`) contribute exact zero and bus_prod/cons can be swapped."""
        obs, tok, eq, priv, mask = _make_batch(bsz=2)
        eq_zero = torch.zeros_like(eq)
        torch.manual_seed(55)
        net = RetaimNetV7(_small_cfg(use_sheaf_bus=True))
        net.eval()
        with torch.no_grad():
            o1 = net.forward_all(obs, tok, eq_zero, priv, mask)
            assert net.sheaf_equip is not None
            net.sheaf_equip.w_v.weight.mul_(5.0)
            o2 = net.forward_all(obs, tok, eq_zero, priv, mask)
        self.assertEqual(float((o1.log_probs - o2.log_probs).abs().max().item()), 0.0)

        # Clean AOT `.gts` bus table replacement interface
        custom_prod = torch.ones((VOCAB_SIZE, net.cfg.bus_channels), dtype=torch.float32) * 0.25
        custom_cons = torch.ones((VOCAB_SIZE, net.cfg.bus_channels), dtype=torch.float32) * 0.5
        custom_prod[0].zero_()
        custom_cons[0].zero_()
        net.load_bus_incidence(custom_prod, custom_cons)
        self.assertEqual(float((net.bus_prod - custom_prod).abs().max().item()), 0.0)
        self.assertEqual(float((net.bus_cons - custom_cons).abs().max().item()), 0.0)

    def test_adt_mode_simplex_entropy_dwell_and_expectile_math(self) -> None:
        """Verify ADT mode probabilities, entropy, JS dwell loss, and expectile asymmetry."""
        obs, tok, eq, priv, mask = _make_batch(bsz=4)
        net = RetaimNetV7(_small_cfg(use_adt_modes=True))
        net.eval()
        with torch.no_grad():
            out = net.forward_all(obs, tok, eq, priv, mask)
        assert out.mode_probs is not None
        self.assertEqual(tuple(out.mode_probs.shape), (4, ADT_NUM_MODES))
        self.assertLess(float((out.mode_probs.sum(dim=-1) - 1.0).abs().max().item()), 1e-6)
        self.assertTrue(bool((out.mode_probs >= 0.0).all().item()))

        uniform = torch.full((8, ADT_NUM_MODES), 1.0 / ADT_NUM_MODES)
        self.assertAlmostEqual(float(adt_mode_entropy(uniform).item()), math.log(ADT_NUM_MODES), places=5)
        self.assertAlmostEqual(float(adt_dwell_js_loss(uniform, uniform).item()), 0.0, places=6)

        # Expectile loss tau=0.15 penalizes over-prediction (pred > target) by 0.85/0.15 vs under-prediction
        target = torch.zeros(4)
        l_over = float(expectile_loss(torch.ones(4), target, tau=0.15).item())
        l_under = float(expectile_loss(-torch.ones(4), target, tau=0.15).item())
        self.assertAlmostEqual(l_over, 0.85, places=6)
        self.assertAlmostEqual(l_under, 0.15, places=6)

    def test_finite_forward_and_backward_grads_all_ablations(self) -> None:
        """Verify finite forward outputs and backward gradients on C1, C2, C3, C4, and every single stack."""
        batch = _make_batch(bsz=4)
        configs = {
            "v6_baseline": _small_cfg(
                use_sheaf_bus=False,
                use_r0_hypernet=False,
                use_sheaf_sdpa=False,
                use_mini_evoformer=False,
                use_adt_modes=False,
                use_structured_heads=False,
            ),
            "only_A1_sheaf_bus": _small_cfg(
                use_sheaf_bus=True,
                use_r0_hypernet=False,
                use_sheaf_sdpa=False,
                use_mini_evoformer=False,
                use_adt_modes=False,
                use_structured_heads=False,
            ),
            "only_A2_r0_hypernet": _small_cfg(
                use_sheaf_bus=False,
                use_r0_hypernet=True,
                use_sheaf_sdpa=False,
                use_mini_evoformer=False,
                use_adt_modes=False,
                use_structured_heads=False,
            ),
            "only_A3_sheaf_sdpa": _small_cfg(
                use_sheaf_bus=False,
                use_r0_hypernet=False,
                use_sheaf_sdpa=True,
                use_mini_evoformer=False,
                use_adt_modes=False,
                use_structured_heads=False,
            ),
            "only_A4_mini_evoformer": _small_cfg(
                use_sheaf_bus=False,
                use_r0_hypernet=False,
                use_sheaf_sdpa=False,
                use_mini_evoformer=True,
                use_adt_modes=False,
                use_structured_heads=False,
            ),
            "only_A5_adt_modes": _small_cfg(
                use_sheaf_bus=False,
                use_r0_hypernet=False,
                use_sheaf_sdpa=False,
                use_mini_evoformer=False,
                use_adt_modes=True,
                use_structured_heads=False,
            ),
            "only_A6_structured_heads": _small_cfg(
                use_sheaf_bus=False,
                use_r0_hypernet=False,
                use_sheaf_sdpa=False,
                use_mini_evoformer=False,
                use_adt_modes=False,
                use_structured_heads=True,
            ),
            "C1_sheaf_r0": _small_cfg(
                use_sheaf_bus=True,
                use_r0_hypernet=True,
                use_sheaf_sdpa=False,
                use_mini_evoformer=False,
                use_adt_modes=False,
                use_structured_heads=False,
            ),
            "C2_sheaf_sdpa": _small_cfg(
                use_sheaf_bus=True,
                use_r0_hypernet=True,
                use_sheaf_sdpa=True,
                use_mini_evoformer=False,
                use_adt_modes=False,
                use_structured_heads=False,
            ),
            "C3_evoformer": _small_cfg(
                use_sheaf_bus=True,
                use_r0_hypernet=True,
                use_sheaf_sdpa=True,
                use_mini_evoformer=True,
                use_adt_modes=False,
                use_structured_heads=False,
            ),
            "C4_full": _small_cfg(
                use_sheaf_bus=True,
                use_r0_hypernet=True,
                use_sheaf_sdpa=True,
                use_mini_evoformer=True,
                use_adt_modes=True,
                use_structured_heads=True,
                id_dropout=0.15,
            ),
        }

        for name, cfg in configs.items():
            with self.subTest(ablation=name):
                torch.manual_seed(123)
                net = RetaimNetV7(cfg)
                net.train()
                out = net.forward_all(*batch)
                for field_name, val in zip(out._fields, out, strict=True):
                    if val is not None:
                        self.assertTrue(
                            bool(torch.isfinite(val).all().item()),
                            f"{name}: non-finite output `{field_name}`",
                        )
                loss = _full_v7_loss(out)
                self.assertTrue(bool(torch.isfinite(loss).item()), f"{name}: non-finite loss")
                loss.backward()
                for p_name, param in net.named_parameters():
                    self.assertIsNotNone(param.grad, f"{name}: missing grad for `{p_name}`")
                    assert param.grad is not None
                    self.assertTrue(
                        bool(torch.isfinite(param.grad).all().item()),
                        f"{name}: non-finite grad for `{p_name}`",
                    )

    def test_safetensors_v7_roundtrip_and_fail_closed(self) -> None:
        """Verify v7 safetensors export/load roundtrip and fail-closed toggle mismatch rejection."""
        cfg = _small_cfg(bus_channels=BUS_CHANNELS)
        net = RetaimNetV7(cfg)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "v7_test.safetensors"
            export_safetensors_v7(net.state_dict(), ckpt, cfg)
            loaded = load_and_verify_safetensors_v7(ckpt, cfg)
            net2 = RetaimNetV7(cfg)
            net2.load_state_dict(loaded, strict=True)

            bad_cfg = _small_cfg(bus_channels=BUS_CHANNELS, use_sheaf_sdpa=False)
            with self.assertRaises(ValueError):
                load_and_verify_safetensors_v7(ckpt, bad_cfg)


if __name__ == "__main__":
    unittest.main()
