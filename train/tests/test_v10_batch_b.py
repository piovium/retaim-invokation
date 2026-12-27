# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for v10-M0.2 Batch B trainer/RL fixes and C0 vs P1 control harness."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from retaim_train import _retaim_native as native
from retaim_train import cuda_arena as ca_mod
from retaim_train import train as train_mod
from retaim_train.deferred_mc import DeferredMcBuffer
from retaim_train.model_v7 import adt_mode_entropy
from retaim_train.model_v9 import RetaimNetV9, RetaimNetV9Config
from retaim_train.pfsp import StratifiedPfspPool
from retaim_train.train import (
    R0EpisodeBuffer,
    TrainConfig,
    _compute_ppg_aux_loss,
    _compute_ppo_loss,
    ckpt_stem,
    compute_hp_shaping_scale,
    preset_config,
    run_training,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
META_TOML = str(REPO_ROOT / "decks" / "meta.toml")


def _tiny_v9_model(seed: int = 0) -> RetaimNetV9:
    torch.manual_seed(seed)
    cfg = RetaimNetV9Config.v9_base(
        d_model=64,
        n_heads=4,
        n_layers=2,
        attn_backend="math",
        use_gts_ir_net=False,
        use_block_attnres=False,
        ffn_mult=2,
    )
    return RetaimNetV9(cfg)


def _synthetic_v9_batch(bsz: int = 4, *, sp_val: float = 1.0, seed: int = 3) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn((bsz, native.ACTOR_OBS_DIM), generator=g)
    tok = torch.zeros((bsz, native.NUM_ENTITY_TOKENS), dtype=torch.int32)
    tok[:, :6] = torch.randint(1, 100, (bsz, 6), generator=g, dtype=torch.int32)
    eq = torch.zeros((bsz, native.CHAR_EQUIP_SLOTS), dtype=torch.int32)
    priv = torch.rand((bsz, native.PRIVILEGED_DIM), generator=g)
    mask = torch.zeros((bsz, native.ACTION_SPACE_SIZE), dtype=torch.float32)
    mask[:, :4] = 1.0
    act = torch.zeros((bsz,), dtype=torch.int64)
    tgt = torch.zeros((bsz, 9), dtype=torch.float32)
    tgt[:, 4] = torch.tensor([0.0, 1.0] * (bsz // 2) + [1.0] * (bsz % 2))
    tgt[:, 5] = 1.0  # lm
    tgt[:, 6] = sp_val  # sp
    tgt[:, 7] = 1.0  # aux_valid
    hl = torch.zeros((bsz, native.HL_NUM_BINS), dtype=torch.float32)
    hl[:, native.HL_NUM_BINS // 2] = 1.0
    ko = torch.zeros((bsz, 2), dtype=torch.float32)
    surv = torch.zeros((bsz, 6), dtype=torch.float32)
    md = torch.randint(1, 50, (bsz, native.MY_DECK_SLOTS), generator=g, dtype=torch.int32)
    oh = torch.randint(1, 50, (bsz, native.OPP_HAND_SLOTS), generator=g, dtype=torch.int32)
    return {
        "obs": obs,
        "tok": tok,
        "eq": eq,
        "priv": priv,
        "mask": mask,
        "act": act,
        "tgt": tgt,
        "hl": hl,
        "ko": ko,
        "surv": surv,
        "md": md,
        "oh": oh,
        "bc_w": torch.ones((32,), dtype=torch.float32),
        "hl_c": torch.linspace(-1.0, 1.0, native.HL_NUM_BINS),
        "anc_lp": torch.full((bsz, native.ACTION_SPACE_SIZE), -1.3863),
    }


class TestV10BatchB(unittest.TestCase):
    def test_iaac_pwin_teacher_init_parity_and_gradient_flow(self) -> None:
        m = _tiny_v9_model(11).train()
        self.assertTrue(torch.equal(m.critic_win_iaac.weight, m.critic_win.weight))
        self.assertTrue(torch.equal(m.critic_win_iaac.bias, m.critic_win.bias))

        b = _synthetic_v9_batch(4, sp_val=1.0, seed=5)
        with torch.no_grad():
            m.critic_win_iaac.bias.add_(2.5)

        def _pwin_grad(use_iaac: bool, opp_hand: torch.Tensor | None, ppg: bool = False) -> torch.Tensor:
            m.zero_grad()
            if ppg:
                loss = _compute_ppg_aux_loss(
                    m, b["obs"], b["tok"], b["eq"], b["priv"], b["mask"],
                    b["tgt"], b["hl"], b["ko"], b["surv"], b["anc_lp"], b["bc_w"],
                    vf_coef=0.5, belief_coef=0.1, ppg_beta_kl=1.0, amp_dtype=None,
                    pwin_z_weight=0.0, opp_hand=opp_hand, my_deck=b["md"],
                    use_iaac_pwin_teacher=use_iaac,
                )
            else:
                loss, _ = _compute_ppo_loss(
                    m, b["obs"], b["tok"], b["eq"], b["priv"], b["mask"], b["act"],
                    b["tgt"], b["hl"], b["ko"], b["surv"], None, b["bc_w"], b["hl_c"],
                    clip_coef=0.2, vf_coef=0.5, belief_coef=0.1, cur_ent_coef=0.01,
                    lambda_kl=0.0, amp_dtype=None, pwin_z_weight=0.0,
                    opp_hand=opp_hand, my_deck=b["md"], use_iaac_pwin_teacher=use_iaac,
                )
            loss.backward()
            assert m.pwin_fc2.bias.grad is not None
            return m.pwin_fc2.bias.grad.detach().clone()

        g_ppo_off = _pwin_grad(False, b["oh"], ppg=False)
        g_ppo_on = _pwin_grad(True, b["oh"], ppg=False)
        g_ppo_no_oh = _pwin_grad(True, None, ppg=False)
        self.assertGreater(float((g_ppo_on - g_ppo_off).abs().item()), 1e-3)
        g_ppo_off_no_oh = _pwin_grad(False, None, ppg=False)
        self.assertTrue(torch.allclose(g_ppo_no_oh, g_ppo_off_no_oh, atol=1e-6))

        g_ppg_off = _pwin_grad(False, b["oh"], ppg=True)
        g_ppg_on = _pwin_grad(True, b["oh"], ppg=True)
        self.assertGreater(float((g_ppg_on - g_ppg_off).abs().item()), 1e-3)

    def test_sp_only_value_loss_false_trains_pfsp_values(self) -> None:
        m = _tiny_v9_model(12).train()
        b = _synthetic_v9_batch(4, sp_val=0.0, seed=7)  # 100% PFSP learner moves (lm=1, sp=0)

        m.zero_grad()
        loss_sp, _ = _compute_ppo_loss(
            m, b["obs"], b["tok"], b["eq"], b["priv"], b["mask"], b["act"],
            b["tgt"], b["hl"], b["ko"], b["surv"], None, b["bc_w"], b["hl_c"],
            clip_coef=0.2, vf_coef=0.5, belief_coef=0.1, cur_ent_coef=0.01,
            lambda_kl=0.0, amp_dtype=None, sp_only_value_loss=True,
            opp_hand=b["oh"], my_deck=b["md"],
        )
        loss_sp.backward()
        self.assertEqual(float(m.critic_hl.weight.grad.abs().sum().item()), 0.0)
        self.assertEqual(float(m.pwin_fc2.weight.grad.abs().sum().item()), 0.0)

        m.zero_grad()
        loss_lm, _ = _compute_ppo_loss(
            m, b["obs"], b["tok"], b["eq"], b["priv"], b["mask"], b["act"],
            b["tgt"], b["hl"], b["ko"], b["surv"], None, b["bc_w"], b["hl_c"],
            clip_coef=0.2, vf_coef=0.5, belief_coef=0.1, cur_ent_coef=0.01,
            lambda_kl=0.0, amp_dtype=None, sp_only_value_loss=False,
            opp_hand=b["oh"], my_deck=b["md"],
        )
        loss_lm.backward()
        self.assertGreater(float(m.critic_hl.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(m.pwin_fc2.weight.grad.abs().sum().item()), 0.0)

    def test_r0_episode_buffer_seat_balance(self) -> None:
        buf_old = R0EpisodeBuffer(8, max_cap=64)
        for i in range(8):
            buf_old.capture_start(i, torch.full((96,), i * 2 + 1, dtype=torch.int32), torch.full((30,), i + 1, dtype=torch.int32), 0)
            buf_old.capture_start(i, torch.full((96,), i * 2 + 2, dtype=torch.int32), torch.full((30,), i + 101, dtype=torch.int32), 1)
            buf_old.finish_env(i, winner=0, fin_round=4, ko_who=0, record=True)
        self.assertEqual(len(buf_old), 8)
        self.assertTrue(all(r[2] == 0 for r in buf_old._rows))

        buf_sp = R0EpisodeBuffer(8, max_cap=64, balance_seats=True)
        for i in range(8):
            buf_sp.capture_start(i, torch.full((96,), 10, dtype=torch.int32), torch.full((30,), 10, dtype=torch.int32), 0)
            self.assertIn(i, buf_sp._pending)
            buf_sp.capture_start(i, torch.full((96,), 20, dtype=torch.int32), torch.full((30,), 20, dtype=torch.int32), 1)
            self.assertNotIn(i, buf_sp._pending)
            buf_sp.finish_env(i, winner=0, fin_round=4, ko_who=0, record=True, learner_seat=None)
        self.assertEqual(len(buf_sp), 16)
        s0_rows = [r for r in buf_sp._rows if r[2] == 0]
        s1_rows = [r for r in buf_sp._rows if r[2] == 1]
        self.assertEqual(len(s0_rows), 8)
        self.assertEqual(len(s1_rows), 8)
        batch = buf_sp.sample_batch(16, torch.device("cpu"), random.Random(0))
        assert batch is not None
        self.assertAlmostEqual(float(batch["z"].mean().item()), 0.5, places=6)
        self.assertEqual(int((batch["ko"] == 0).sum().item()), 8)
        self.assertEqual(int((batch["ko"] == 1).sum().item()), 8)

        buf_pfsp = R0EpisodeBuffer(8, max_cap=64, balance_seats=True)
        for i in range(8):
            buf_pfsp.capture_start(i, torch.full((96,), 10, dtype=torch.int32), torch.full((30,), 10, dtype=torch.int32), 0)
            buf_pfsp.capture_start(i, torch.full((96,), 20, dtype=torch.int32), torch.full((30,), 20, dtype=torch.int32), 1)
            buf_pfsp.finish_env(i, winner=0, fin_round=4, ko_who=0, record=True, learner_seat=(i & 1))
        self.assertEqual(len(buf_pfsp), 8)
        self.assertEqual(sum(1 for r in buf_pfsp._rows if r[2] == 0), 4)
        self.assertEqual(sum(1 for r in buf_pfsp._rows if r[2] == 1), 4)

    def test_deferred_ppg_anchor_and_id_dropout(self) -> None:
        dmb = DeferredMcBuffer(num_envs=2)
        t_steps, n = 4, 2
        obs = torch.randn((t_steps, n, 8))
        tok = torch.zeros((t_steps, n, 6), dtype=torch.int32)
        eq = torch.zeros((t_steps, n, 2), dtype=torch.int32)
        priv = torch.zeros((t_steps, n, 4))
        actor = torch.zeros((t_steps, n), dtype=torch.int64)
        keep = torch.ones((t_steps, n))
        done0 = torch.zeros((t_steps, n), dtype=torch.uint8)
        win = torch.zeros((t_steps, n), dtype=torch.uint8)
        mask = torch.zeros((t_steps, n, 122), dtype=torch.float32)
        for tt in range(t_steps):
            mask[tt, :, tt] = 1.0

        _, ready_no_mask, _ = DeferredMcBuffer(2).ingest_rollout(obs, tok, eq, priv, actor, keep, done0, win)
        self.assertIsNone(ready_no_mask)

        dmb.ingest_rollout(obs, tok, eq, priv, actor, keep, done0, win, mask=mask)
        done1 = torch.zeros((t_steps, n), dtype=torch.uint8)
        done1[0, 0] = 1
        done1[1, 1] = 1
        _, ready, _ = dmb.ingest_rollout(obs, tok, eq, priv, actor, keep, done1, win, mask=mask)
        assert ready is not None
        self.assertIn("mask", ready)
        self.assertEqual(ready["mask"].dtype, torch.bool)
        self.assertEqual(ready["mask"].shape, (8, 122))
        self.assertTrue(bool(ready["mask"][0, 0].item()))
        self.assertTrue(bool(ready["mask"][3, 3].item()))

        m = _tiny_v9_model(13)
        b = _synthetic_v9_batch(4, sp_val=1.0, seed=13)
        m.eval()
        with torch.no_grad():
            o1 = m.forward_deferred_ppg_heads(
                b["obs"], b["tok"], b["eq"], b["priv"], b["mask"],
                my_deck_ids=b["md"], opp_hand_ids=b["oh"],
                ppg_id_dropout=0.5, ppg_char_id_dropout=0.5,
            )
            o2 = m.forward_deferred_ppg_heads(
                b["obs"], b["tok"], b["eq"], b["priv"], b["mask"],
                my_deck_ids=b["md"], opp_hand_ids=b["oh"],
                ppg_id_dropout=0.0, ppg_char_id_dropout=0.0,
            )
        self.assertTrue(torch.allclose(o1[0], o2[0], atol=1e-6))
        self.assertTrue(torch.allclose(o1[3], o2[3], atol=1e-6))

        # Check zero-dropout 3-tuple PPO deferred head unchanged.
        w3 = m.forward_deferred_win_heads(
            b["obs"], b["tok"], b["eq"], b["priv"], my_deck_ids=b["md"], opp_hand_ids=b["oh"]
        )
        self.assertEqual(len(w3), 3)

        # In .train(), dropout perturbs output & bc_kl gives exact 0 when matched, >0 with grad when perturbed.
        m.train()
        _, _, _, lp_ref = m.forward_deferred_ppg_heads(
            b["obs"], b["tok"], b["eq"], b["priv"], b["mask"],
            my_deck_ids=b["md"], opp_hand_ids=b["oh"], ppg_id_dropout=0.0,
        )
        m_bool = b["mask"] > 0.5
        anc_same = torch.where(m_bool, lp_ref.detach(), torch.zeros_like(lp_ref))
        anc_p = torch.where(m_bool, torch.exp(anc_same), torch.zeros_like(lp_ref))
        kl_zero = (anc_p * (anc_same - torch.where(m_bool, lp_ref, torch.zeros_like(lp_ref)))).sum(dim=1).mean()
        self.assertAlmostEqual(float(kl_zero.item()), 0.0, places=5)

        anc_pert = anc_same.clone()
        anc_pert[:, :4] = torch.log_softmax(torch.tensor([1.0, 0.0, -1.0, -2.0]), dim=0)
        anc_pp = torch.where(m_bool, torch.exp(anc_pert), torch.zeros_like(lp_ref))
        m.zero_grad()
        kl_pos = (anc_pp * (anc_pert - torch.where(m_bool, lp_ref, torch.zeros_like(lp_ref)))).sum(dim=1).mean()
        self.assertGreater(float(kl_pos.item()), 1e-4)
        kl_pos.backward()
        assert m.blocks[0].o_proj is not None and m.blocks[0].o_proj.weight.grad is not None
        self.assertGreater(float(m.blocks[0].o_proj.weight.grad.abs().sum().item()), 0.0)

        torch.manual_seed(99)
        ow_d, _, _, lp_d = m.forward_deferred_ppg_heads(
            b["obs"], b["tok"], b["eq"], b["priv"], b["mask"],
            my_deck_ids=b["md"], opp_hand_ids=b["oh"],
            ppg_id_dropout=0.8, ppg_char_id_dropout=0.8,
        )
        self.assertFalse(torch.allclose(ow_d, o2[0], atol=1e-5) and torch.allclose(lp_d, o2[3], atol=1e-5))

    def test_bc_loss_applied_on_kl_early_stop_and_soap_lockstep(self) -> None:
        with tempfile.TemporaryDirectory(prefix="retaim_v10_klbc_") as td:
            save_p = str(Path(td) / "v10_klbc")
            stem = ckpt_stem(save_p)
            cfg = TrainConfig(
                preset="cpu",
                arch="v9",
                num_envs=8,
                rollout_steps=8,
                total_updates=1,
                minibatch_size=16,
                grad_accum=1,
                ppo_epochs=2,
                ppg_every=0,
                lr=3e-4,
                d_model=64,
                n_heads=4,
                n_layers=2,
                attn_backend="math",
                compile_mode="none",
                optimizer="sliced-soap",
                soap_freq=20,
                use_gts_ir_net=False,
                use_block_attnres=False,
                lethal_mine_cap=8,
                lethal_mine_coef=0.05,
                preserve_bc_on_kl_stop=True,
                decks_path=META_TOML,
                save_path=save_p,
                save_every=1,
                eval_every=0,
                pfsp_pool_size=0,
                seed=17,
            )
            bc_calls = 0
            orig_fwd_policy = RetaimNetV9.forward_policy

            def _fake_mine(_env, _cap, lm_obs, lm_tok, lm_eq, lm_mask, lm_tgt, lm_md):
                lm_obs[:4].zero_()
                lm_tok[:4].zero_()
                lm_eq[:4].zero_()
                lm_mask[:4].zero_()
                lm_mask[:4, 0] = 1.0
                lm_tgt[:4] = 0
                lm_md[:4].zero_()
                return {"candidates_seen": 4, "mined_total": 4, "written": 4}

            def _spy_fwd_policy(self_m, obs, *args, **kwargs):
                nonlocal bc_calls
                if kwargs.get("use_live_encoder") and obs.shape[0] == 4:
                    bc_calls += 1
                return orig_fwd_policy(self_m, obs, *args, **kwargs)

            with (
                patch.object(train_mod, "PPO_TARGET_KL", -1.0),
                patch.object(train_mod, "_mine_lethal_into_buffers", side_effect=_fake_mine),
                patch.object(RetaimNetV9, "forward_policy", _spy_fwd_policy),
            ):
                run_training(cfg)

            self.assertEqual(bc_calls, 1)
            lines = [json.loads(line) for line in Path(f"{stem}.metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            train_row = [r for r in lines if r.get("type") == "train"][-1]
            self.assertTrue(train_row["early_stopped"])
            with safe_open(f"{stem}.opt.safetensors", framework="pt", device="cpu") as sf:
                soap_steps = {
                    int(sf.get_tensor(k).item())
                    for k in sf.keys()  # noqa: SIM118
                    if k.startswith("opt0.") and k.endswith(".step")
                }
            self.assertEqual(len(soap_steps), 1, f"SlicedSOAP step desync: {soap_steps}")

    def test_stratified_adv_by_sp(self) -> None:
        n, t_steps = 4, 1
        bt = n * t_steps
        val = torch.zeros((bt,), dtype=torch.float32)
        pwin = torch.full((bt,), 0.5, dtype=torch.float32)
        logp = torch.full((bt,), -0.1, dtype=torch.float32)
        rew = torch.tensor([-1.0, 1.0, 9.0, 11.0], dtype=torch.float32)
        done = torch.ones((bt,), dtype=torch.uint8)
        winner = torch.zeros((bt,), dtype=torch.uint8)
        actor = torch.zeros((bt,), dtype=torch.uint8)
        lm = torch.ones((bt,), dtype=torch.float32)
        sp = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32)
        cur_round = torch.full((bt,), 3, dtype=torch.int16)
        cur_hp = torch.zeros((bt,), dtype=torch.int16)
        cur_alive = torch.full((bt,), 0x3F, dtype=torch.uint8)
        fin_hp = torch.zeros((bt,), dtype=torch.int16)
        fin_alive = torch.full((bt,), 0x3F, dtype=torch.uint8)
        next_v = torch.zeros((n,), dtype=torch.float32)
        next_p = torch.full((n,), 0.5, dtype=torch.float32)
        b_act = torch.zeros((n,), dtype=torch.uint8)
        b_rnd = torch.full((n,), 3, dtype=torch.int16)
        b_hp = torch.zeros((n,), dtype=torch.int16)
        b_alv = torch.full((n,), 0x3F, dtype=torch.uint8)

        def _call(strat: bool) -> tuple[dict[str, float], torch.Tensor]:
            packed = torch.zeros((bt, 9), dtype=torch.float32)
            hl = torch.zeros((bt, native.HL_NUM_BINS), dtype=torch.float32)
            ko = torch.zeros((bt, 2), dtype=torch.float32)
            surv = torch.zeros((bt, 6), dtype=torch.float32)
            s = native.compute_gae_eor_hl_targets_ptrs(
                n, t_steps, 1.0, 0.95, 1.0,
                val.data_ptr(), pwin.data_ptr(), logp.data_ptr(), rew.data_ptr(),
                done.data_ptr(), winner.data_ptr(), actor.data_ptr(), lm.data_ptr(), sp.data_ptr(),
                cur_round.data_ptr(), cur_hp.data_ptr(), cur_alive.data_ptr(),
                fin_hp.data_ptr(), fin_alive.data_ptr(),
                next_v.data_ptr(), next_p.data_ptr(),
                b_act.data_ptr(), b_rnd.data_ptr(), b_hp.data_ptr(), b_alv.data_ptr(),
                packed.data_ptr(), hl.data_ptr(), ko.data_ptr(), surv.data_ptr(),
                False, 0.99, 0.92, strat,
            )
            return s, packed

        s_pool, p_pool = _call(False)
        s_strat, p_strat = _call(True)
        self.assertLess(float(p_pool[:2, 2].mean().item()), -0.5)
        self.assertGreater(float(s_pool["adv_std"]), 4.0)
        self.assertAlmostEqual(float(s_strat["adv_mean_sp"]), 0.0, places=5)
        self.assertAlmostEqual(float(s_strat["adv_mean_pfsp"]), 10.0, places=5)
        self.assertAlmostEqual(float(s_strat["adv_std"]), 1.0, places=4)
        self.assertAlmostEqual(float(p_strat[:2, 2].mean().item()), 0.0, places=5)
        self.assertAlmostEqual(float(p_strat[2:, 2].mean().item()), 0.0, places=5)
        self.assertIn("pwin_brier_mc_sp", s_strat)
        self.assertIn("pwin_bias_sp", s_strat)

    def test_hp_shaping_resume_continuity(self) -> None:
        self.assertAlmostEqual(
            compute_hp_shaping_scale(5_000_000, is_resume=True, continuous_on_resume=True),
            0.8,
            places=6,
        )
        self.assertEqual(
            compute_hp_shaping_scale(5_000_000, is_resume=True, continuous_on_resume=False),
            0.0,
        )
        self.assertEqual(
            compute_hp_shaping_scale(25_000_000, is_resume=True, continuous_on_resume=True),
            0.0,
        )
        self.assertAlmostEqual(
            compute_hp_shaping_scale(
                0,
                is_resume=True,
                continuous_on_resume=True,
                start_update=10,
                fallback_steps_per_update=500_000,
            ),
            0.8,
            places=6,
        )

    def test_rb_tail_markout_zero_bias_and_edge_cases(self) -> None:
        # 16 legal actions: top-4 have p=0.15, Q=+0.8; tail-12 have p=0.40/12, Q=-0.4.
        # True V_pi = 0.60 * 0.8 + 0.40 * (-0.4) = +0.32.
        n_act = 16
        probs = torch.zeros((1, native.ACTION_SPACE_SIZE), dtype=torch.float32)
        probs[0, :4] = 0.15
        probs[0, 4:n_act] = 0.40 / 12.0
        root_lp = torch.where(probs > 0, probs.log(), torch.full_like(probs, -1e9))
        q_table = torch.zeros((native.ACTION_SPACE_SIZE,), dtype=torch.float32)
        q_table[:4] = 0.8
        q_table[4:n_act] = -0.4
        true_v = float((probs[0] * q_table).sum().item())

        class _MockNet:
            def forward_search(self, obs, tok, eq, msk, my_deck_ids=None):
                if obs.shape[1] == native.ACTOR_OBS_DIM and bool((obs[:, 0] == 0.0).all()):
                    return root_lp.expand(obs.shape[0], -1), torch.full((obs.shape[0],), true_v)
                c_idx = obs[:, 0].long() - 1
                c_v = q_table[c_idx.clamp(0, native.ACTION_SPACE_SIZE - 1)]
                return torch.zeros((obs.shape[0], native.ACTION_SPACE_SIZE)), c_v

        class _MockEnv:
            def expand_topk_into_ptrs(self, n, k, top_a_ptr, c_ptrs, _flag):
                pass

        last_top_a: list[torch.Tensor] = []
        orig_alloc = ca_mod._alloc_eval_host

        def _fake_alloc(nk: int, priv_dim: int | None = None):
            c_buf = {
                "obs": torch.zeros((nk, native.ACTOR_OBS_DIM)),
                "tok": torch.zeros((nk, native.NUM_ENTITY_TOKENS), dtype=torch.int32),
                "eq": torch.zeros((nk, native.CHAR_EQUIP_SLOTS), dtype=torch.int32),
                "mask": torch.ones((nk, native.ACTION_SPACE_SIZE)),
                "my_deck": torch.zeros((nk, native.MY_DECK_SLOTS), dtype=torch.int32),
                "dones": torch.zeros((nk,), dtype=torch.uint8),
                "winners": torch.full((nk,), 255, dtype=torch.uint8),
                "next_actors": torch.zeros((nk,), dtype=torch.uint8),
            }
            last_top_a.append(c_buf["obs"])  # handle stored for mock env fill
            return c_buf, None

        class _FilledEnv:
            def expand_topk_into_ptrs(self, n, k, top_a_ptr, _c_ptrs, _flag):
                import ctypes
                arr = (ctypes.c_int64 * (n * k)).from_address(top_a_ptr)
                obs_dst = last_top_a[-1]
                for idx in range(n * k):
                    obs_dst[idx, 0] = float(arr[idx] + 1)

        mask = torch.zeros((2, native.ACTION_SPACE_SIZE), dtype=torch.float32)
        mask[0, :n_act] = 1.0
        mask[1, :2] = 1.0  # row 1 has zero tail mass when top_k=4!
        buf = {
            "obs": torch.zeros((2, native.ACTOR_OBS_DIM)),
            "tok": torch.zeros((2, native.NUM_ENTITY_TOKENS), dtype=torch.int32),
            "eq": torch.zeros((2, native.CHAR_EQUIP_SLOTS), dtype=torch.int32),
            "mask": mask,
            "my_deck": torch.zeros((2, native.MY_DECK_SLOTS), dtype=torch.int32),
            "next_actors": torch.zeros((2,), dtype=torch.uint8),
        }
        # Only evaluate row 0 for analytical bias check, then both rows for zero-mass + top_k=1 safety.
        with patch.object(ca_mod, "_alloc_eval_host", side_effect=_fake_alloc):
            s_trunc, c_trunc = ca_mod._compute_on_policy_1ply_markout_weighted(
                _MockNet(), torch.device("cpu"), buf, _FilledEnv(), [False, True],
                num_roots=2, top_k=4, all_active_roots=True, unbiased_tail=False,
            )
            self.assertEqual(c_trunc, 1)
            self.assertAlmostEqual(s_trunc / c_trunc, 0.80 - true_v, places=3)

            gaps = []
            for seed in range(200):
                s_rb, c_rb = ca_mod._compute_on_policy_1ply_markout_weighted(
                    _MockNet(), torch.device("cpu"), buf, _FilledEnv(), [False, True],
                    num_roots=2, top_k=4, all_active_roots=True, unbiased_tail=True, tail_seed=seed,
                )
                self.assertEqual(c_rb, 1)
                gaps.append(s_rb / c_rb)
            self.assertAlmostEqual(sum(gaps) / len(gaps), 0.0, delta=0.04)

            # Edge cases: zero-tail row included + top_k=1 (k_det == 0).
            s_e1, c_e1 = ca_mod._compute_on_policy_1ply_markout_weighted(
                _MockNet(), torch.device("cpu"), buf, _FilledEnv(), [False, False],
                num_roots=2, top_k=4, all_active_roots=True, unbiased_tail=True, tail_seed=7,
            )
            self.assertEqual(c_e1, 2)
            self.assertTrue(abs(s_e1) < 10.0)
            s_k1, c_k1 = ca_mod._compute_on_policy_1ply_markout_weighted(
                _MockNet(), torch.device("cpu"), buf, _FilledEnv(), [False, False],
                num_roots=2, top_k=1, all_active_roots=True, unbiased_tail=True, tail_seed=9,
            )
            self.assertEqual(c_k1, 2)
            self.assertTrue(abs(s_k1) < 10.0)
        self.assertIsNotNone(orig_alloc)

    def test_hygiene_r0_adt_pfsp(self) -> None:
        m = _tiny_v9_model(19).eval()
        b = _synthetic_v9_batch(2, sp_val=1.0, seed=19)
        with torch.no_grad():
            o_off = m.forward_all(b["obs"], b["tok"], b["eq"], b["priv"], b["mask"], my_deck_ids=b["md"])
            o_on = m.forward_all(
                b["obs"], b["tok"], b["eq"], b["priv"], b["mask"], my_deck_ids=b["md"], include_r0_heads=True
            )
        self.assertIsNone(o_off.r0_speed_pred)
        self.assertIsNone(o_off.r0_first_ko_logits)
        self.assertIsNone(o_off.r0_duel_oracle_logit)
        self.assertIsNotNone(o_on.r0_speed_pred)
        self.assertIsNotNone(o_on.r0_first_ko_logits)
        self.assertIsNotNone(o_on.r0_duel_oracle_logit)

        mp = torch.tensor([[0.7, 0.1, 0.1, 0.1], [0.01, 0.97, 0.01, 0.01]], requires_grad=True)
        lm = torch.tensor([1.0, 0.0])
        h = adt_mode_entropy(mp, mask=lm)
        h.backward()
        assert mp.grad is not None
        self.assertEqual(float(mp.grad[1].abs().sum().item()), 0.0)
        h_zero = adt_mode_entropy(mp.detach(), mask=torch.zeros((2,)))
        self.assertEqual(float(h_zero.item()), 0.0)

        compiled_ent = torch.compile(adt_mode_entropy, backend="aot_eager", fullgraph=True)
        mp_c1 = mp.detach().clone().requires_grad_(True)
        h_c1 = compiled_ent(mp_c1, mask=lm)
        self.assertTrue(torch.allclose(h_c1, h.detach(), atol=1e-6))
        h_c1.backward()
        assert mp_c1.grad is not None
        self.assertTrue(torch.isfinite(mp_c1.grad).all())
        self.assertEqual(float(mp_c1.grad[1].abs().sum().item()), 0.0)

        mp_c0 = mp.detach().clone().requires_grad_(True)
        h_c0 = compiled_ent(mp_c0, mask=torch.zeros((2,)))
        self.assertEqual(float(h_c0.item()), 0.0)
        h_c0.backward()
        assert mp_c0.grad is not None
        self.assertTrue(torch.isfinite(mp_c0.grad).all())
        self.assertEqual(float(mp_c0.grad.abs().sum().item()), 0.0)

        pool = StratifiedPfspPool(max_total=4)
        self.assertEqual(pool.snap_dtype, torch.float32)
        with torch.no_grad():
            m.critic_win.bias.fill_(1.0 + 1e-4)
        pool.push_snapshot(m, global_steps=100, total_target_steps=1000, rng=random.Random(0))
        self.assertEqual(len(pool), 1)
        snap_b = pool.get(0).cpu_state["critic_win.bias"]
        self.assertEqual(snap_b.dtype, torch.float32)
        self.assertTrue(torch.equal(snap_b, m.critic_win.bias.detach().cpu()))

    def test_v10_presets_exact_1factor_contract(self) -> None:
        def _diff_keys(a: TrainConfig, b: TrainConfig) -> dict[str, tuple[object, object]]:
            da, db = asdict(a), asdict(b)
            return {k: (da[k], db[k]) for k in da if da[k] != db[k]}

        v9f = preset_config("blackwell-v9-fast")
        p1 = preset_config("blackwell-v10-p1-fast")
        self.assertEqual(
            set(_diff_keys(v9f, p1).keys()),
            {"preset", "save_path", "sp_only_value_loss", "use_iaac_pwin_teacher", "stratify_adv_by_sp"},
        )
        full_flags = {
            "preset",
            "save_path",
            "sp_only_value_loss",
            "use_iaac_pwin_teacher",
            "r0_balance_seats",
            "ppg_deferred_anchor",
            "preserve_bc_on_kl_stop",
            "stratify_adv_by_sp",
            "resume_continuous_hp_shaping",
            "mask_adt_entropy",
            "pfsp_fp32_snapshots",
        }
        for suf in ("fast", "base", "deep"):
            d = _diff_keys(preset_config(f"blackwell-v9-{suf}"), preset_config(f"blackwell-v10-{suf}"))
            self.assertEqual(set(d.keys()), full_flags, suf)


if __name__ == "__main__":
    unittest.main()
