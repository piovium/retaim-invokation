# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""G1: Autograd graph ownership contracts across PPO, PPG, and R0-aux phases."""

from __future__ import annotations

import pathlib
import unittest

import torch
import torch.nn.functional as F

from retaim_train import _retaim_native as native
from retaim_train.health_gate import expected_active_params_for_phase
from retaim_train.model_v9 import (
    GLOBAL_FEAT_DIM,
    HAND_BANK_FEAT_END,
    HAND_BANK_FEAT_START,
    MY_DECK_SLOTS,
    MY_HANDS_TOK_START,
    TOKEN_FEAT_DIM,
    RetaimNetV9,
    RetaimNetV9Config,
)
from retaim_train.train import alloc_step_host_buf

META_TOML = pathlib.Path(__file__).resolve().parents[2] / "decks" / "meta.toml"


class GraphContractsTest(unittest.TestCase):
    def _make_tiny_v9(self) -> tuple[RetaimNetV9, RetaimNetV9Config]:
        torch.manual_seed(17)
        cfg = RetaimNetV9Config.v9_base(
            d_model=32,
            n_heads=2,
            n_layers=2,
            ffn_mult=2,
            attn_backend="math",
            use_gts_ir_net=False,
            use_block_attnres=False,
        )
        model = RetaimNetV9(cfg).train()
        # Ensure synthetic random token IDs exercise non-empty GTS bus incidence channels.
        if float(model.bus_prod.abs().sum().item()) == 0.0:
            with torch.no_grad():
                model.bus_prod.copy_(torch.rand_like(model.bus_prod) * 0.1)
                model.bus_cons.copy_(torch.rand_like(model.bus_cons) * 0.1)
        return model, cfg

    def _synthetic_inputs(
        self, bsz: int = 4
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        # Pull a real encoded batch from PyBatchEnv after stepping into Action phase
        # so `all_present` flags and context tokens are populated, then open all action banks
        # in the loss mask so every pointer bank / skill / select head is exercised.
        env = native.PyBatchEnv(bsz, 20261227, 0.0, str(META_TOML), 0.0, 0.0, None, 0.0, 1.0)
        buf, ptrs = alloc_step_host_buf(bsz, is_bf16=False, pin=False)
        for _ in range(6):
            env.encode_all_into_ptrs(ptrs)
            step_acts = torch.zeros((bsz,), dtype=torch.int32)
            for i in range(bsz):
                legal = torch.nonzero(buf["mask"][i] > 0.5, as_tuple=False).squeeze(-1)
                step_acts[i] = legal[0].to(torch.int32)
            pfsp_am = torch.full((bsz,), -1, dtype=torch.int32)
            env.step_range_into_ptrs_with_argmax(
                0, bsz, step_acts.data_ptr(), False, ptrs, pfsp_am.data_ptr(), False
            )
        env.encode_all_into_ptrs(ptrs)
        obs = buf["obs"].clone().float()
        # Activate all 5 pointer target banks across hand slots 0..5 so every bank key gets grad.
        t_view = obs[:, GLOBAL_FEAT_DIM : GLOBAL_FEAT_DIM + native.NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM].view(
            bsz, native.NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM
        )
        n_banks = HAND_BANK_FEAT_END - HAND_BANK_FEAT_START
        for bank in range(n_banks):
            t_view[:, MY_HANDS_TOK_START + bank, HAND_BANK_FEAT_START:HAND_BANK_FEAT_END] = 0.0
            t_view[:, MY_HANDS_TOK_START + bank, HAND_BANK_FEAT_START + bank] = 1.0
        tok = buf["tok"].clone().to(torch.int32)
        eq = torch.randint(1, 32, (bsz, native.CHAR_EQUIP_SLOTS), dtype=torch.int32)
        priv = buf["priv"].clone().float()
        mask = torch.ones((bsz, native.ACTION_SPACE_SIZE), dtype=torch.float32)
        my_deck = buf["my_deck"].clone().to(torch.int32) if "my_deck" in buf else torch.randint(1, 64, (bsz, MY_DECK_SLOTS), dtype=torch.int32)
        opp_hand = torch.randint(1, 64, (bsz, 10), dtype=torch.int32)
        return obs, tok, eq, priv, mask, my_deck, opp_hand

    def _nonzero_grad_names(self, model: RetaimNetV9) -> set[str]:
        out: set[str] = set()
        for name, p in model.named_parameters():
            if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0:
                out.add(name)
        return out

    def test_ppo_ppg_and_r0_aux_phase_grad_ownership(self) -> None:
        model, cfg = self._make_tiny_v9()
        obs, tok, eq, priv, mask, my_deck, opp_hand = self._synthetic_inputs(4)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        # 1. PPO (2-step forward_all with real optimizer step) must deliver gradients to every expected PPO parameter.
        for step in range(2):
            model.zero_grad(set_to_none=True)
            out = model.forward_all(
                obs, tok, eq, priv, mask, my_deck_ids=my_deck, opp_hand_ids=opp_hand
            )
            loss = (
                out.log_probs.pow(2).mean()
                + out.v_oracle_logits.pow(2).mean()
                + out.p_win_logit.pow(2).mean()
                + out.oracle_win_logit.pow(2).mean()
                + out.oracle_win_iaac_logit.pow(2).mean()
                + out.belief_pred.pow(2).mean()
                + out.log_bf.pow(2).mean()
                + out.aux_eor_hp.pow(2).mean()
                + out.aux_eor_ko.pow(2).mean()
                + out.aux_char_surv.pow(2).mean()
            )
            loss.backward()
            if step == 0:
                opt.step()
        got_ppo = self._nonzero_grad_names(model)
        exp_ppo = expected_active_params_for_phase(model, "ppo", cfg)
        missing_ppo = sorted(exp_ppo - got_ppo)
        self.assertEqual(missing_ppo, [], f"detached/dead PPO params: {missing_ppo}")

        # 2. PPG deferred win heads must keep trunk + win heads connected.
        model.zero_grad(set_to_none=True)
        w_orc, w_iaac, p_win = model.forward_deferred_win_heads(
            obs,
            tok,
            eq,
            priv,
            my_deck_ids=my_deck,
            opp_hand_ids=opp_hand,
            use_live_encoder=False,
        )
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])
        ppg_loss = (
            F.binary_cross_entropy_with_logits(w_orc, y)
            + F.binary_cross_entropy_with_logits(w_iaac, y)
            + F.binary_cross_entropy_with_logits(p_win, y)
        )
        ppg_loss.backward()
        got_ppg = self._nonzero_grad_names(model)
        exp_ppg = expected_active_params_for_phase(model, "ppg", cfg)
        missing_ppg = sorted(exp_ppg - got_ppg)
        self.assertEqual(missing_ppg, [], f"detached/dead PPG params: {missing_ppg}")

        # 3. R0-aux forward must flow into r0_compiler + all 3 R0 heads.
        model.zero_grad(set_to_none=True)
        spd, fko, duel = model.forward_r0_aux(tok, my_deck, use_live_encoder=False)
        r0_loss = spd.pow(2).mean() + fko.pow(2).mean() + duel.pow(2).mean()
        r0_loss.backward()
        got_r0 = self._nonzero_grad_names(model)
        exp_r0 = expected_active_params_for_phase(model, "r0_aux", cfg)
        self.assertTrue(exp_r0, "expected non-empty R0-aux parameter set")
        missing_r0 = sorted(exp_r0 - got_r0)
        self.assertEqual(missing_r0, [], f"detached/dead R0-aux params: {missing_r0}")


if __name__ == "__main__":
    unittest.main()
