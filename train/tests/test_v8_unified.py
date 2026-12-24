# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit and CPU end-to-end smoke tests for `blackwell-v8-unified` (`v7 + IAAC + DefMC + SlicedSOAP + Lean-PPG`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from retaim_train.model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    NUM_ENTITY_TOKENS,
    OPP_HAND_SLOTS,
    PRIVILEGED_DIM,
)
from retaim_train.model_v7 import (
    RetaimNetV7,
    RetaimNetV7Config,
    export_safetensors_v7,
    load_and_verify_safetensors_v7,
)
from retaim_train.pfsp import StratifiedPfspPool
from retaim_train.sliced_soap import SlicedSOAP
from retaim_train.train import (
    TrainConfig,
    _compute_effective_ema_decay,
    build_optimizers,
    preset_config,
    run_training,
)


class TestV8Unified(unittest.TestCase):
    def test_v7_iaac_zero_init_identity_grads_and_id_dropout_alignment(self) -> None:
        torch.manual_seed(7)
        cfg = RetaimNetV7Config.v7_locked(
            d_model=64,
            n_heads=4,
            n_layers=2,
            ffn_mult=2,
            id_dropout=0.0,
            attn_backend="math",
            use_critic_opp_hand=True,
        )
        net = RetaimNetV7(cfg).eval()
        assert net.critic_opp_hand_fc is not None and net.critic_opp_hand_proj is not None
        b = 4
        obs = torch.randn(b, ACTOR_OBS_DIM)
        tok = torch.zeros(b, NUM_ENTITY_TOKENS, dtype=torch.long)
        eq = torch.zeros(b, CHAR_EQUIP_SLOTS, dtype=torch.long)
        priv = torch.randn(b, PRIVILEGED_DIM)
        opp_hand = torch.randint(1, 200, (b, OPP_HAND_SLOTS), dtype=torch.long)
        mask = torch.ones(b, ACTION_SPACE_SIZE)

        with torch.no_grad():
            out_with = net.forward_all(obs, tok, eq, priv, mask, opp_hand_ids=opp_hand)
            out_none = net.forward_all(obs, tok, eq, priv, mask, opp_hand_ids=None)
            self.assertLess((out_with.v_oracle_logits - out_none.v_oracle_logits).abs().max().item(), 1e-6)
            self.assertLess((out_with.oracle_win_logit - out_none.oracle_win_logit).abs().max().item(), 1e-6)

            vl_w, ow_w, pw_w = net.forward_value_and_win_heads(obs, tok, eq, priv, opp_hand_ids=opp_hand)
            self.assertLess((vl_w - out_with.v_oracle_logits).abs().max().item(), 1e-5)
            self.assertLess((ow_w - out_with.oracle_win_logit).abs().max().item(), 1e-5)
            self.assertLess((pw_w - out_with.p_win_logit).abs().max().item(), 1e-5)

        # After step 0, backward through v_oracle_logits gives non-zero grad to proj, then fc.
        net.train()
        out_tr = net.forward_all(obs, tok, eq, priv, mask, opp_hand_ids=opp_hand)
        out_tr.v_oracle_logits.sum().backward()
        self.assertIsNotNone(net.critic_opp_hand_proj.weight.grad)
        self.assertGreater(float(net.critic_opp_hand_proj.weight.grad.abs().sum().item()), 0.0)
        with torch.no_grad():
            torch.nn.init.normal_(net.critic_opp_hand_proj.weight, std=0.1)
        net.zero_grad(set_to_none=True)
        out_tr2 = net.forward_all(obs, tok, eq, priv, mask, opp_hand_ids=opp_hand)
        out_tr2.v_oracle_logits.sum().backward()
        self.assertIsNotNone(net.critic_opp_hand_fc.weight.grad)
        self.assertGreater(float(net.critic_opp_hand_fc.weight.grad.abs().sum().item()), 0.0)

        # Verify `id_dropout=0.99` (all dropped via mocked rand=0) keeps `static_sem` active.
        cfg_drop = RetaimNetV7Config.v7_locked(
            d_model=64,
            n_heads=4,
            n_layers=2,
            ffn_mult=2,
            id_dropout=0.99,
            attn_backend="math",
            use_critic_opp_hand=True,
        )
        net_drop = RetaimNetV7(cfg_drop)
        net_drop.load_state_dict(net.state_dict(), strict=True)
        net_drop.train()
        from unittest.mock import patch

        with torch.no_grad(), patch("torch.rand", side_effect=lambda *a, **kw: torch.zeros(*a, **kw)):
            net_drop.static_sem[1:201].fill_(0.5)
            v_h = torch.zeros(b, 64)
            out_d = net_drop._apply_critic_opp_hand(v_h, opp_hand)
            self.assertGreater(float(out_d.abs().sum().item()), 0.0)

    def test_export_strips_iaac_and_pfsp_v7_roundtrip(self) -> None:
        cfg_train = RetaimNetV7Config.v7_locked(
            d_model=64,
            n_heads=4,
            n_layers=2,
            ffn_mult=2,
            attn_backend="math",
            use_critic_opp_hand=True,
        )
        cfg_serve = RetaimNetV7Config.v7_locked(
            d_model=64,
            n_heads=4,
            n_layers=2,
            ffn_mult=2,
            attn_backend="math",
            use_critic_opp_hand=False,
        )
        net = RetaimNetV7(cfg_train).eval()
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "v7_iaac.safetensors"
            export_safetensors_v7(net.state_dict(), ckpt, cfg_train, dtype=torch.float32)
            sd_loaded = load_and_verify_safetensors_v7(ckpt, cfg_serve, device="cpu")
            self.assertFalse(any(k.startswith("critic_opp_hand_") for k in sd_loaded))
            serve_net = RetaimNetV7(cfg_serve).eval()
            serve_net.load_state_dict(sd_loaded, strict=True)

            # PFSP snapshot save/load must preserve v7 metadata and exclude critic_opp_hand_*.
            import random

            pool = StratifiedPfspPool(max_total=4, snap_dtype=torch.float32)
            pool.push_snapshot(net, global_steps=100, total_target_steps=1000, rng=random.Random(1))
            stem = str(Path(td) / "pfsp_v7")
            st = pool.save_to_dir(stem, cfg_serve)
            pool2 = StratifiedPfspPool(max_total=4, snap_dtype=torch.float32)
            loaded = pool2.load_from_state(stem, st, cfg_serve)
            self.assertEqual(loaded, 1)
            all_entries = pool2.anchors + pool2.reservoir + pool2.recent
            self.assertEqual(len(all_entries), 1)
            self.assertFalse(any(k.startswith("critic_opp_hand_") for k in all_entries[0].cpu_state))

    def test_sliced_soap_excludes_critic_opp_hand(self) -> None:
        cfg_train = RetaimNetV7Config.v7_locked(
            d_model=64,
            n_heads=4,
            n_layers=2,
            ffn_mult=2,
            attn_backend="math",
            use_critic_opp_hand=True,
        )
        net = RetaimNetV7(cfg_train)
        tcfg = TrainConfig(
            arch="v7",
            optimizer="sliced-soap",
            d_model=64,
            n_heads=4,
            n_layers=2,
            ffn_mult=2,
            use_critic_opp_hand=True,
        )
        opts, _ = build_optimizers(net, tcfg, torch.device("cpu"))
        soap_params: set[int] = set()
        adam_params: set[int] = set()
        for opt in opts:
            bucket = soap_params if isinstance(opt, SlicedSOAP) else adam_params
            for g in opt.param_groups:
                for p in g["params"]:
                    bucket.add(id(p))
        for name, p in net.named_parameters():
            if name.startswith("critic_opp_hand_"):
                self.assertNotIn(id(p), soap_params, f"{name} must not enter SlicedSOAP")
                self.assertIn(id(p), adam_params, f"{name} must enter AdamW")

    def test_wsd_ema_decay_taper(self) -> None:
        self.assertAlmostEqual(
            _compute_effective_ema_decay(0.995, 2000, 2000, 4500, "wsd", warmup_updates=50),
            0.995,
            places=6,
        )
        # Short smoke run where cfg.warmup_updates > total_updates uses eff_warmup properly.
        self.assertAlmostEqual(
            _compute_effective_ema_decay(0.995, 2000, 19, 20, "wsd", warmup_updates=0),
            0.80,
            places=6,
        )
        mid = _compute_effective_ema_decay(0.995, 4162, 4162, 4500, "wsd", warmup_updates=50)
        self.assertLess(mid, 0.995)
        self.assertGreater(mid, 0.80)
        self.assertAlmostEqual(
            _compute_effective_ema_decay(0.995, 4499, 4499, 4500, "wsd", warmup_updates=50),
            0.80,
            places=6,
        )
        # Cosine schedule keeps fixed ema_decay (after warmup ramp).
        self.assertAlmostEqual(
            _compute_effective_ema_decay(0.995, 4499, 4499, 4500, "cosine", warmup_updates=50),
            0.995,
            places=6,
        )

    def test_blackwell_v8_unified_preset_and_cpu_smoke(self) -> None:
        p = preset_config("blackwell-v8-unified")
        self.assertEqual(p.arch, "v7")
        self.assertTrue(p.use_critic_opp_hand)
        self.assertTrue(p.deferred_mc_value)
        self.assertEqual(p.optimizer, "sliced-soap")
        self.assertEqual(p.ppg_every, 4)
        self.assertAlmostEqual(p.id_dropout, 0.12)
        self.assertEqual(p.ffn_mult, 2)
        self.assertEqual(p.total_updates, 4500)

        with tempfile.TemporaryDirectory() as td:
            stem = str(Path(td) / "v8u_cpu")
            cfg = TrainConfig(
                preset="blackwell-v8-unified",
                arch="v7",
                num_envs=8,
                rollout_steps=32,
                total_updates=4,
                minibatch_size=64,
                ppo_epochs=1,
                ppg_every=2,
                ppg_beta_kl=1.0,
                lr=1e-4,
                lr_schedule="wsd",
                warmup_updates=1,
                use_critic_opp_hand=True,
                deferred_mc_value=True,
                d_model=64,
                n_heads=4,
                n_layers=2,
                ffn_mult=2,
                id_dropout=0.12,
                attn_backend="math",
                compile_mode="none",
                precision="f32",
                optimizer="sliced-soap",
                soap_freq=2,
                pfsp_pool_size=4,
                pfsp_snapshot_every=2,
                pfsp_switch_every=1,
                log_every=2,
                eval_every=0,
                save_every=4,
                decks_path="decks/meta.toml",
                save_path=stem,
                seed=13,
            )
            run_training(cfg)
            ema_p = Path(f"{stem}.ema.safetensors")
            self.assertTrue(ema_p.exists())
            serve_cfg = RetaimNetV7Config.v7_locked(
                d_model=64, n_heads=4, n_layers=2, ffn_mult=2, id_dropout=0.0, attn_backend="math"
            )
            sd = load_and_verify_safetensors_v7(ema_p, serve_cfg, device="cpu")
            self.assertFalse(any(k.startswith("critic_opp_hand_") for k in sd))

    def test_target_updates_and_removed_simba_validation(self) -> None:
        from retaim_train.train import validate_train_cfg

        cfg_ok = TrainConfig(target_updates=5000, d_model=64, n_heads=4, n_layers=2, minibatch_size=64, num_envs=8, rollout_steps=32)
        validate_train_cfg(cfg_ok)
        cfg_bad_t = TrainConfig(target_updates=0, d_model=64, n_heads=4, n_layers=2, minibatch_size=64, num_envs=8, rollout_steps=32)
        with self.assertRaises(ValueError):
            validate_train_cfg(cfg_bad_t)
        cfg_simba = TrainConfig(simba_proj=True, d_model=64, n_heads=4, n_layers=2, minibatch_size=64, num_envs=8, rollout_steps=32)
        with self.assertRaises(ValueError):
            validate_train_cfg(cfg_simba)
        cfg_missing_champ = TrainConfig(
            champ_ckpt_path="/nonexistent/champ.safetensors",
            champ_eval_every=10,
            d_model=64,
            n_heads=4,
            n_layers=2,
            minibatch_size=64,
            num_envs=8,
            rollout_steps=32,
        )
        with self.assertRaises(ValueError):
            validate_train_cfg(cfg_missing_champ)
        cfg_every_no_ckpt = TrainConfig(
            champ_eval_every=10,
            d_model=64,
            n_heads=4,
            n_layers=2,
            minibatch_size=64,
            num_envs=8,
            rollout_steps=32,
        )
        with self.assertRaises(ValueError):
            validate_train_cfg(cfg_every_no_ckpt)
        with tempfile.TemporaryDirectory() as td:
            fake_ckpt = Path(td) / "champ.safetensors"
            fake_ckpt.write_bytes(b"ok")
            cfg_ckpt_no_every = TrainConfig(
                champ_ckpt_path=str(fake_ckpt),
                champ_eval_every=0,
                d_model=64,
                n_heads=4,
                n_layers=2,
                minibatch_size=64,
                num_envs=8,
                rollout_steps=32,
            )
            with self.assertRaises(ValueError):
                validate_train_cfg(cfg_ckpt_no_every)


if __name__ == "__main__":
    unittest.main()
