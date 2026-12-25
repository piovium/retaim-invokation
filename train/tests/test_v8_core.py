# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit & CPU end-to-end smoke tests for Phase B0 `v8` core training upgrades."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from retaim_train.model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    HL_NUM_BINS,
    NUM_ENTITY_TOKENS,
    OPP_HAND_SLOTS,
    PRIVILEGED_DIM,
    RetaimNet,
    RetaimNetConfig,
    export_safetensors,
    load_and_verify_safetensors,
)
from retaim_train.train import TrainConfig, _compute_ppo_loss, preset_config, run_training


class TestV8Core(unittest.TestCase):
    def test_blackwell_v8_preset_contract(self) -> None:
        cfg = preset_config("blackwell-v8")
        self.assertEqual(cfg.arch, "v6")
        self.assertEqual(cfg.d_model, 384)
        self.assertEqual(cfg.n_heads, 6)
        self.assertEqual(cfg.n_layers, 6)
        self.assertEqual(cfg.ffn_mult, 3)
        self.assertEqual(cfg.optimizer, "adamw")
        self.assertEqual(cfg.attn_backend, "hybrid")
        self.assertEqual(cfg.ppo_epochs, 2)
        self.assertEqual(cfg.ppg_every, 0)
        self.assertEqual(cfg.id_dropout, 0.0)
        self.assertTrue(cfg.use_critic_opp_hand)
        self.assertTrue(cfg.deferred_mc_value)
        self.assertTrue(cfg.sp_only_value_loss)

    def test_critic_opp_hand_iaac_isolation_grad_and_stripped_export(self) -> None:
        torch.manual_seed(7)
        cfg_base = RetaimNetConfig(d_model=64, n_heads=4, n_layers=2, use_critic_opp_hand=False)
        cfg_oh = RetaimNetConfig(d_model=64, n_heads=4, n_layers=2, use_critic_opp_hand=True)
        net_base = RetaimNet(cfg_base).eval()
        net_oh = RetaimNet(cfg_oh).eval()
        incompatible = net_oh.load_state_dict(net_base.state_dict(), strict=False)
        self.assertTrue(all(k.startswith("critic_opp_hand_") for k in incompatible.missing_keys))
        self.assertEqual(incompatible.unexpected_keys, [])

        bsz = 4
        obs = torch.randn(bsz, ACTOR_OBS_DIM)
        tok = torch.zeros(bsz, NUM_ENTITY_TOKENS, dtype=torch.int32)
        eq = torch.zeros(bsz, CHAR_EQUIP_SLOTS, dtype=torch.int32)
        priv = torch.randn(bsz, PRIVILEGED_DIM)
        mask = torch.ones(bsz, ACTION_SPACE_SIZE)
        oh = torch.randint(1, 200, (bsz, OPP_HAND_SLOTS), dtype=torch.int32)

        # At init (`critic_opp_hand_proj == 0`), outputs match vanilla baseline bit-identically.
        out_b = net_base.forward_all(obs, tok, eq, priv, mask)
        out_o = net_oh.forward_all(obs, tok, eq, priv, mask, opp_hand_ids=oh)
        self.assertTrue(torch.equal(out_b.v_oracle_logits, out_o.v_oracle_logits))
        self.assertTrue(torch.equal(out_b.oracle_win_logit, out_o.oracle_win_logit))
        self.assertTrue(torch.equal(out_b.log_probs, out_o.log_probs))

        # Verify `oracle_win_logit` receives ZERO gradient from `critic_opp_hand_*`.
        assert net_oh.critic_opp_hand_proj is not None and net_oh.critic_opp_hand_fc is not None
        net_oh.zero_grad(set_to_none=True)
        out_o = net_oh.forward_all(obs, tok, eq, priv, mask, opp_hand_ids=oh)
        out_o.oracle_win_logit.sum().backward()
        self.assertIsNone(net_oh.critic_opp_hand_proj.weight.grad)
        self.assertIsNone(net_oh.critic_opp_hand_fc.weight.grad)

        # Verify `v_oracle_logits` trains `critic_opp_hand_proj`.
        net_oh.zero_grad(set_to_none=True)
        out_o = net_oh.forward_all(obs, tok, eq, priv, mask, opp_hand_ids=oh)
        out_o.v_oracle_logits.sum().backward()
        assert net_oh.critic_opp_hand_proj.weight.grad is not None
        self.assertGreater(float(net_oh.critic_opp_hand_proj.weight.grad.abs().sum().item()), 0.0)

        # Perturb `critic_opp_hand_proj`, export, and confirm serving checkpoint strips it cleanly.
        with torch.no_grad():
            net_oh.critic_opp_hand_proj.weight.fill_(0.1)
        out_pert = net_oh.forward_all(obs, tok, eq, priv, mask, opp_hand_ids=oh)
        self.assertFalse(torch.allclose(out_b.v_oracle_logits, out_pert.v_oracle_logits))
        self.assertTrue(torch.equal(out_b.oracle_win_logit, out_pert.oracle_win_logit))
        self.assertTrue(torch.equal(out_b.p_win_logit, out_pert.p_win_logit))

        # MF-5 regression: `forward_bootstrap` must honor `opp_hand_ids` identically to `forward_rollout`.
        _, v_roll_oh, _ = net_oh.forward_rollout(obs, tok, eq, priv, mask, opp_hand_ids=oh)
        v_boot_oh, _ = net_oh.forward_bootstrap(obs, tok, eq, priv, opp_hand_ids=oh)
        v_boot_no, _ = net_oh.forward_bootstrap(obs, tok, eq, priv, opp_hand_ids=None)
        self.assertTrue(torch.equal(v_roll_oh, v_boot_oh))
        self.assertFalse(torch.allclose(v_boot_oh, v_boot_no))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "v8_stripped.safetensors"
            export_safetensors(net_oh.state_dict(), ckpt, cfg_oh)
            sd = load_and_verify_safetensors(ckpt, cfg_base, device="cpu")
            self.assertFalse(any(k.startswith("critic_opp_hand_") for k in sd))
            reloaded = RetaimNet(cfg_base).eval()
            reloaded.load_state_dict(sd, strict=True)
            lp_oh, v_oh = net_oh.forward_search(obs, tok, eq, mask)
            lp_re, v_re = reloaded.forward_search(obs, tok, eq, mask)
            self.assertTrue(torch.allclose(lp_oh, lp_re, atol=0.0, rtol=0.0))
            self.assertTrue(torch.allclose(v_oh, v_re, atol=0.0, rtol=0.0))

    def test_cpu_e2e_v8_critic_opp_hand_deferred_mc_and_frozen_opp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            stem = tmp_p / "v8_smoke"
            cfg = TrainConfig(
                preset="cpu",
                arch="v6",
                num_envs=8,
                rollout_steps=16,
                total_updates=2,
                minibatch_size=64,
                ppo_epochs=1,
                d_model=64,
                n_heads=4,
                n_layers=2,
                ffn_mult=2,
                compile_mode="none",
                precision="f32",
                use_critic_opp_hand=True,
                deferred_mc_value=True,
                sp_only_value_loss=True,
                pfsp_pool_size=0,
                eval_every=0,
                log_every=1,
                save_every=2,
                save_path=str(stem),
                seed=11,
            )
            run_training(cfg)
            self.assertTrue(Path(f"{stem}.safetensors").exists())
            self.assertTrue(Path(f"{stem}.aux_critic.safetensors").exists())

            # Resume 1 more update cleanly.
            cfg_res = TrainConfig(
                preset="cpu",
                arch="v6",
                num_envs=8,
                rollout_steps=16,
                total_updates=1,
                minibatch_size=64,
                ppo_epochs=1,
                d_model=64,
                n_heads=4,
                n_layers=2,
                ffn_mult=2,
                compile_mode="none",
                precision="f32",
                use_critic_opp_hand=True,
                deferred_mc_value=True,
                sp_only_value_loss=True,
                pfsp_pool_size=0,
                eval_every=0,
                log_every=1,
                save_every=1,
                save_path=str(stem),
                resume_path=str(stem),
                target_updates=4,
                seed=11,
            )
            run_training(cfg_res)

            # Test `--frozen-opp` BR exploiter probe mode.
            br_stem = tmp_p / "br_smoke"
            cfg_br = TrainConfig(
                preset="cpu",
                arch="v6",
                num_envs=8,
                rollout_steps=16,
                total_updates=2,
                minibatch_size=64,
                ppo_epochs=1,
                d_model=64,
                n_heads=4,
                n_layers=2,
                ffn_mult=2,
                compile_mode="none",
                precision="f32",
                frozen_opp_path=str(f"{stem}.ema.safetensors"),
                frozen_opp_ratio=1.0,
                sp_only_value_loss=True,  # must auto-flip to False
                pfsp_pool_size=0,
                eval_every=0,
                log_every=1,
                save_every=2,
                save_path=str(br_stem),
                seed=17,
            )
            run_training(cfg_br)
            rows = [
                json.loads(line)
                for line in Path(f"{br_stem}.metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            train_rows = [r for r in rows if r.get("type") == "train"]
            self.assertEqual(len(train_rows), 2)
            self.assertEqual(train_rows[-1]["val_mask_scope"], "lm")

    def test_mf1_pfsp_resume_with_critic_opp_hand_and_mf2_frozen_opp_deferred_mc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # MF-1: `use_critic_opp_hand=True` + PFSP snapshots saved (stripped) + `--resume` must not KeyError.
            pfsp_stem = tmp_p / "v8_pfsp"
            cfg_p = TrainConfig(
                preset="cpu",
                arch="v6",
                num_envs=8,
                rollout_steps=16,
                total_updates=2,
                minibatch_size=64,
                ppo_epochs=1,
                d_model=64,
                n_heads=4,
                n_layers=2,
                ffn_mult=2,
                compile_mode="none",
                precision="f32",
                use_critic_opp_hand=True,
                deferred_mc_value=True,
                sp_only_value_loss=True,
                pfsp_pool_size=4,
                pfsp_snapshot_every=1,
                pfsp_switch_every=1,
                eval_every=0,
                log_every=1,
                save_every=2,
                save_path=str(pfsp_stem),
                seed=23,
            )
            run_training(cfg_p)
            cfg_p_res = TrainConfig(
                preset="cpu",
                arch="v6",
                num_envs=8,
                rollout_steps=16,
                total_updates=2,
                minibatch_size=64,
                ppo_epochs=1,
                d_model=64,
                n_heads=4,
                n_layers=2,
                ffn_mult=2,
                compile_mode="none",
                precision="f32",
                use_critic_opp_hand=True,
                deferred_mc_value=True,
                sp_only_value_loss=True,
                pfsp_pool_size=4,
                pfsp_snapshot_every=1,
                pfsp_switch_every=1,
                eval_every=0,
                log_every=1,
                save_every=2,
                save_path=str(pfsp_stem),
                resume_path=str(pfsp_stem),
                target_updates=4,
                seed=23,
            )
            run_training(cfg_p_res)

            # MF-2: `--frozen-opp-ratio 1.0` + `deferred_mc_value=True` must train BOTH win heads!
            br_stem = tmp_p / "v8_br_def"
            cfg_br = TrainConfig(
                preset="cpu",
                arch="v6",
                num_envs=8,
                rollout_steps=128,
                total_updates=2,
                minibatch_size=128,
                ppo_epochs=1,
                d_model=64,
                n_heads=4,
                n_layers=2,
                ffn_mult=2,
                compile_mode="none",
                precision="f32",
                frozen_opp_path=str(f"{pfsp_stem}.ema.safetensors"),
                frozen_opp_ratio=1.0,
                deferred_mc_value=True,
                sp_only_value_loss=True,
                pfsp_pool_size=4,
                eval_every=0,
                log_every=1,
                save_every=2,
                save_path=str(br_stem),
                seed=29,
            )
            run_training(cfg_br)
            rows = [
                json.loads(line)
                for line in Path(f"{br_stem}.metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            t_rows = [r for r in rows if r.get("type") == "train"]
            self.assertEqual(len(t_rows), 2)
            self.assertGreater(
                sum(int(r.get("def_in_grounded", 0)) for r in t_rows),
                0,
                "MF-2 regression: --frozen-opp + deferred_mc_value must supervise non-zero grounded steps!",
            )
            self.assertEqual(t_rows[-1]["val_mask_scope"], "lm")

    def test_ppo_loss_reports_mean_abs_log_ratio_metric(self) -> None:
        torch.manual_seed(7)
        cfg = RetaimNetConfig(d_model=64, n_heads=4, n_layers=2, ffn_mult=2)
        net = RetaimNet(cfg)
        b = 8
        obs = torch.randn(b, ACTOR_OBS_DIM)
        tok = torch.zeros(b, NUM_ENTITY_TOKENS, dtype=torch.int32)
        eq = torch.zeros(b, CHAR_EQUIP_SLOTS, dtype=torch.int32)
        priv = torch.randn(b, PRIVILEGED_DIM)
        mask = torch.zeros(b, ACTION_SPACE_SIZE)
        mask[:, :4] = 1.0
        act = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32)
        with torch.no_grad():
            lp, _ = net.forward_policy(obs, tok, eq, mask)
            true_old = lp.gather(1, act.long().unsqueeze(1)).squeeze(1)
        deltas = torch.tensor([0.05, -0.03, 0.01, -0.07, 0.99, 0.88, 0.02, -0.04])
        old_lp = true_old - deltas
        lm = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
        tgt = torch.zeros(b, 9)
        tgt[:, 0] = old_lp
        tgt[:, 5] = lm
        tgt[:, 6] = 1.0
        hl = torch.full((b, HL_NUM_BINS), 1.0 / HL_NUM_BINS)
        ko = torch.zeros(b, 2)
        surv = torch.zeros(b, 6)
        col_w = torch.full((1, 32), 1.0 / 32.0)
        centers = torch.linspace(-1.0, 1.0, HL_NUM_BINS).view(1, HL_NUM_BINS)
        _, metrics = _compute_ppo_loss(
            net, obs, tok, eq, priv, mask, act, tgt, hl, ko, surv,
            None, col_w, centers,
            clip_coef=0.2, vf_coef=0.5, belief_coef=0.1,
            cur_ent_coef=0.01, lambda_kl=0.0, amp_dtype=None,
        )
        self.assertEqual(tuple(metrics.shape), (14,))
        expected = float(deltas[lm > 0.5].abs().mean().item())
        self.assertAlmostEqual(float(metrics[13].item()), expected, places=5)


if __name__ == "__main__":
    unittest.main()
