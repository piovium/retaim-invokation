# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CPU unit & end-to-end training smoke tests for `RetaimNet-v7` + `SlicedSOAP` + `Lean-PPG`."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open

from retaim_train import eval as eval_mod
from retaim_train import train as train_mod
from retaim_train import verify_parity
from retaim_train.model import (
    ACTION_SPACE_SIZE,
    ACTOR_OBS_DIM,
    CHAR_EQUIP_SLOTS,
    GLOBAL_FEAT_DIM,
    HL_NUM_BINS,
    NUM_ENTITY_TOKENS,
    PRIVILEGED_DIM,
    TOKEN_FEAT_DIM,
    RetaimNet,
    RetaimNetConfig,
)
from retaim_train.model_v7 import (
    ARCH_V7_NAME,
    HJI_CBF_DIM,
    RetaimNetV7,
    RetaimNetV7Config,
    load_and_verify_safetensors_v7,
)
from retaim_train.sliced_muon import build_sliced_muon_param_groups, sliced_muon_coverage


class V7TrainerTest(unittest.TestCase):
    def test_blackwell_v7_preset_fields(self) -> None:
        self.assertIn("blackwell-v7", train_mod.PRESETS)
        self.assertEqual(train_mod.TrainConfig().arch, "v6")

        cfg = train_mod.preset_config("blackwell-v7")
        self.assertEqual(cfg.preset, "blackwell-v7")
        self.assertEqual(cfg.arch, "v7")
        self.assertEqual(cfg.num_envs, 2048)
        self.assertEqual(cfg.rollout_steps, 128)
        self.assertEqual(cfg.minibatch_size, 16384)
        self.assertEqual(cfg.ppo_epochs, 1)
        self.assertEqual(cfg.d_model, 384)
        self.assertEqual(cfg.n_heads, 6)
        self.assertEqual(cfg.n_layers, 6)
        self.assertEqual(cfg.ffn_mult, 2)
        self.assertEqual(cfg.actor_h3_blocks, 0)
        self.assertEqual(cfg.critic_h3_blocks, 1)
        self.assertTrue(cfg.use_relu_sq)
        self.assertEqual(cfg.optimizer, "sliced-soap")
        self.assertEqual(cfg.soap_freq, 10)
        self.assertEqual(cfg.ppg_every, 4)
        self.assertAlmostEqual(cfg.ppg_beta_kl, 1.0)
        self.assertAlmostEqual(cfg.lr, 2.5e-4)
        self.assertEqual(cfg.lr_schedule, "wsd")
        self.assertAlmostEqual(cfg.weight_decay, 1e-2)
        self.assertAlmostEqual(cfg.gamma, 1.0)
        self.assertAlmostEqual(cfg.id_dropout, 0.12)
        self.assertTrue(cfg.sp_only_value_loss)
        self.assertAlmostEqual(cfg.pwin_z_weight, 0.50)
        self.assertAlmostEqual(cfg.ent_coef, 0.015)
        self.assertAlmostEqual(cfg.ent_coef_end, 0.004)
        self.assertAlmostEqual(cfg.rnad_eta, 0.025)
        self.assertAlmostEqual(cfg.rnad_eta_end, 0.008)
        self.assertEqual(cfg.decks_path, "decks/universal_v6.toml")
        self.assertAlmostEqual(cfg.mutate_ratio, 0.15)
        self.assertEqual(cfg.attn_backend, "hybrid")
        self.assertEqual(cfg.compile_mode, "default")
        train_mod.validate_train_cfg(cfg)

        # Verify v7_locked net config built from blackwell-v7
        net_cfg = train_mod._build_net_cfg(cfg)
        self.assertIsInstance(net_cfg, RetaimNetV7Config)
        assert isinstance(net_cfg, RetaimNetV7Config)
        self.assertTrue(net_cfg.use_sheaf_bus)
        self.assertTrue(net_cfg.use_r0_hypernet)
        self.assertFalse(net_cfg.use_sheaf_sdpa)
        self.assertFalse(net_cfg.use_mini_evoformer)
        self.assertTrue(net_cfg.use_adt_modes)
        self.assertTrue(net_cfg.use_structured_heads)

    def test_sliced_soap_coverage_on_v7_locked(self) -> None:
        cfg = RetaimNetV7Config.v7_locked(
            d_model=384,
            n_heads=6,
            n_layers=6,
            ffn_mult=2,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            use_relu_sq=True,
        )
        model = RetaimNetV7(cfg)
        muon_groups, adam_groups = build_sliced_muon_param_groups(
            model,
            lr=2.5e-4,
            weight_decay=1e-2,
            adamw_lr=2.5e-4,
            adamw_wd=1e-2,
        )
        cov = sliced_muon_coverage(model, muon_groups)
        self.assertGreater(cov["coverage_frac"], 0.90, f"coverage too low: {cov}")
        self.assertTrue(len(adam_groups) > 0)

        # Ensure key v7 modules are explicitly covered by SlicedSOAP (including sliced R0 QKV)
        soap_slice_by_id = {
            id(p): grp["slice_dim0"] for grp in muon_groups for p in grp["params"]
        }
        named = dict(model.named_parameters())
        for key in (
            "sheaf_equip.w_r.weight",
            "sheaf_equip.w_v.weight",
            "sheaf_bus.bus_in.weight",
            "sheaf_bus.bus_out.weight",
            "sheaf_bus.bus_gate.weight",
            "r0_hypernet.blocks.0.o_proj.weight",
            "r0_hypernet.blocks.0.relu_fc1.weight",
            "r0_hypernet.blocks.0.relu_fc2.weight",
            "r0_hypernet.out_char_proj.weight",
            "r0_hypernet.out_matchup_proj.weight",
        ):
            self.assertIn(id(named[key]), soap_slice_by_id, f"{key} missing from SlicedSOAP")
        self.assertEqual(soap_slice_by_id[id(named["r0_hypernet.blocks.0.qkv.weight"])], 3)
        self.assertEqual(soap_slice_by_id[id(named["r0_hypernet.blocks.1.qkv.weight"])], 3)

    def test_hji_downside_targets_perspective_and_done_boundaries(self) -> None:
        # T=5, N=2
        val_tn = torch.tensor(
            [
                [0.5, 0.2],
                [0.8, -0.6],  # env 0 switches actor -> aligned is -0.8; env 1 same actor -> -0.6
                [0.4, -0.9],  # env 0 done at t=1 so t=2 is a new episode and must NOT affect t=0/1
                [-0.3, 0.1],
                [0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        ret_tn = torch.full_like(val_tn, 0.9)
        actor_tn = torch.tensor(
            [
                [0, 0],
                [1, 0],
                [0, 0],
                [0, 1],
                [0, 0],
            ],
            dtype=torch.uint8,
        )
        done_tn = torch.tensor(
            [
                [False, False],
                [True, False],
                [False, True],
                [False, False],
                [False, False],
            ],
            dtype=torch.bool,
        )
        ds = train_mod._compute_hji_downside_targets(val_tn, ret_tn, actor_tn, done_tn)
        self.assertEqual(tuple(ds.shape), (10, HJI_CBF_DIM))
        ds_3d = ds.view(5, 2, HJI_CBF_DIM)

        # Env 0, t=0: step 1 sees opp val=0.8 -> aligned=-0.8; step 2 blocked by done[1,0]=True!
        self.assertAlmostEqual(float(ds_3d[0, 0, 0].item()), -0.8, places=5)
        self.assertAlmostEqual(float(ds_3d[0, 0, 7].item()), -0.8, places=5)

        # Env 0, t=1: done[1,0]=True so no future steps included; stays min(val[1,0]=0.8, ret=0.9)=0.8
        self.assertAlmostEqual(float(ds_3d[1, 0, 0].item()), 0.8, places=5)

        # Env 1, t=0: step 1 sees same actor -0.6; step 2 sees same actor -0.9; step 3 blocked by done[2,1]=True
        self.assertAlmostEqual(float(ds_3d[0, 1, 0].item()), -0.6, places=5)
        self.assertAlmostEqual(float(ds_3d[0, 1, 1].item()), -0.9, places=5)
        self.assertAlmostEqual(float(ds_3d[0, 1, 7].item()), -0.9, places=5)

    def test_v7_structured_aux_losses_and_v6_noop(self) -> None:
        torch.manual_seed(17)
        bsz = 8
        obs = torch.randn((bsz, ACTOR_OBS_DIM), dtype=torch.float32) * 0.1
        t_view = obs[:, GLOBAL_FEAT_DIM : GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM].view(
            bsz, NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM
        )
        t_view[:, :, 0] = 1.0
        tok = torch.randint(1, 500, (bsz, NUM_ENTITY_TOKENS), dtype=torch.int32)
        eq = torch.randint(1, 500, (bsz, CHAR_EQUIP_SLOTS), dtype=torch.int32)
        priv = torch.rand((bsz, PRIVILEGED_DIM), dtype=torch.float32)
        mask = torch.zeros((bsz, ACTION_SPACE_SIZE), dtype=torch.float32)
        mask[:, :12] = 1.0
        act = torch.randint(0, 12, (bsz,), dtype=torch.int32)
        tgt = torch.zeros((bsz, 9), dtype=torch.float32)
        tgt[:, 0] = -2.0  # old_lp
        tgt[:, 1] = 0.2   # v_old
        tgt[:, 2] = 0.3   # adv
        tgt[:, 3] = 0.5   # ret
        tgt[:, 4] = 0.7   # z_t
        tgt[:6, 5] = 1.0  # lm (last 2 rows masked out)
        tgt[:6, 6] = 1.0  # sp
        tgt[:6, 7] = 1.0  # aux_valid
        hl_tgt = torch.full((bsz, HL_NUM_BINS), 1.0 / HL_NUM_BINS, dtype=torch.float32)
        ko_tgt = torch.zeros((bsz, 2), dtype=torch.float32)
        surv_tgt = torch.ones((bsz, 6), dtype=torch.float32)
        belief_col_w = torch.full((1, 32), 1.0 / 32.0, dtype=torch.float32)
        hl_centers = torch.linspace(-1.5, 1.5, HL_NUM_BINS).view(1, HL_NUM_BINS)
        downside = torch.full((bsz, HJI_CBF_DIM), -0.25, dtype=torch.float32)

        # 1. Verify v6 returns None from _compute_v7_structured_aux_loss
        v6 = RetaimNet(RetaimNetConfig(d_model=32, n_heads=2, n_layers=2, attn_backend="math"))
        out_v6 = v6.forward_all(obs, tok, eq, priv, mask)
        self.assertIsNone(
            train_mod._compute_v7_structured_aux_loss(
                out_v6, priv, belief_col_w, tgt[:, 1], tgt[:, 3], tgt[:, 5], tgt[:, 5].sum(), downside
            )
        )

        # 2. Verify v7 PPO + PPG losses backprop finite non-zero gradients to all v7 structured heads
        v7_cfg = RetaimNetV7Config.v7_locked(
            d_model=32, n_heads=2, n_layers=2, r0_d_model=32, r0_n_heads=2, r0_n_layers=1, attn_backend="math"
        )
        v7 = RetaimNetV7(v7_cfg)
        v7_copy = copy.deepcopy(v7)
        self.assertEqual(set(v7.state_dict().keys()), set(v7_copy.state_dict().keys()))

        loss_ppo, metrics = train_mod._compute_ppo_loss(
            v7, obs, tok, eq, priv, mask, act, tgt, hl_tgt, ko_tgt, surv_tgt,
            None, belief_col_w, hl_centers, 0.2, 0.18, 0.25, 0.015, 0.0, None,
            downside_tgt=downside,
        )
        self.assertTrue(bool(torch.isfinite(loss_ppo).item()))
        self.assertTrue(bool(torch.isfinite(metrics).all().item()))
        loss_ppo.backward()
        for name in (
            "belief_static_fc1.weight",
            "belief_static_fc2.weight",
            "v_jump_head.weight",
            "hji_cbf_head.weight",
            "adt_mode_router.weight",
            "sheaf_equip.w_r.weight",
            "sheaf_bus.bus_in.weight",
            "r0_hypernet.blocks.0.qkv.weight",
        ):
            p = dict(v7.named_parameters())[name]
            assert p.grad is not None, f"missing grad on {name}"
            self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"non-finite grad on {name}")
            self.assertGreater(float(p.grad.abs().max().item()), 0.0, f"zero grad on {name}")

        # 3. Verify PPG auxiliary loss also trains v7 structured heads cleanly
        v7.zero_grad(set_to_none=True)
        with torch.no_grad():
            anchor_lp, _ = v7.forward_policy(obs, tok, eq, mask)
        loss_ppg = train_mod._compute_ppg_aux_loss(
            v7, obs, tok, eq, priv, mask, tgt, hl_tgt, ko_tgt, surv_tgt,
            anchor_lp, belief_col_w, 0.18, 0.25, 1.0, None, downside_tgt=downside,
        )
        self.assertTrue(bool(torch.isfinite(loss_ppg).item()))
        loss_ppg.backward()
        for name in ("belief_static_fc2.weight", "v_jump_head.weight", "hji_cbf_head.weight", "adt_mode_router.weight"):
            p = dict(v7.named_parameters())[name]
            assert p.grad is not None
            self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
            self.assertGreater(float(p.grad.abs().max().item()), 0.0)

    def test_eval_and_verify_parity_export_golden_v7(self) -> None:
        torch.manual_seed(9)
        cfg = RetaimNetV7Config.v7_locked(
            d_model=64, n_heads=4, n_layers=2, attn_backend="math"
        )
        net = RetaimNetV7(cfg).eval()
        metrics = eval_mod.evaluate_pool_detailed(
            net, torch.device("cpu"), "classic", "meta", 2, vs_search=False
        )
        self.assertTrue(0.0 <= metrics.wr <= 1.0)

        states = verify_parity.collect_diverse_states(4, num_synthetic=2)
        with tempfile.TemporaryDirectory(prefix="retaim_v7_golden_") as td:
            ckpt_p, golden_p = verify_parity.export_golden_v7(
                Path(td),
                use_relu_sq=True,
                d_model=64,
                n_heads=4,
                n_layers=2,
                ffn_mult=2,
                actor_h3_blocks=0,
                critic_h3_blocks=1,
                seed=42,
                states=states,
            )
            self.assertTrue(ckpt_p.exists())
            self.assertTrue(golden_p.exists())
            with safe_open(str(golden_p), framework="pt", device="cpu") as gf:
                keys = set(gf.keys())
            for req in (
                "log_probs",
                "value",
                "belief",
                "mode_probs",
                "belief_static",
                "log_bf",
                "hji_cbf",
                "pmp_lambda",
                "v_jump",
            ):
                self.assertIn(req, keys)

    def test_end_to_end_v7_cpu_train_ppg_soap_and_resume(self) -> None:
        with tempfile.TemporaryDirectory(prefix="retaim_v7_e2e_") as td:
            save_stem = Path(td) / "v7_smoke"
            base_cmd = [
                sys.executable,
                "-m",
                "retaim_train.train",
                "--arch",
                "v7",
                "--preset",
                "cpu",
                "--optimizer",
                "sliced-soap",
                "--ppg-every",
                "2",
                "--pfsp-snapshot-every",
                "1",
                "--log-every",
                "1",
                "--eval-every",
                "0",
                "--decks",
                "classic",
                "--save",
                str(save_stem),
            ]
            # 1. Fresh 2-update training run (exercises PPO, SlicedSOAP, PFSP snapshot, and Lean-PPG at upd=2)
            res1 = subprocess.run(
                [*base_cmd, "--updates", "2"],
                check=False,
                text=True,
                capture_output=True,
            )
            self.assertEqual(
                res1.returncode,
                0,
                f"v7 fresh train failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}",
            )

            ckpt_p = Path(f"{save_stem}.safetensors")
            ema_p = Path(f"{save_stem}.ema.safetensors")
            opt_p = Path(f"{save_stem}.opt.safetensors")
            state_p = Path(f"{save_stem}.state.json")
            meta_p = Path(f"{save_stem}.meta.json")
            metrics_p = Path(f"{save_stem}.metrics.jsonl")
            pfsp_snap_p = Path(f"{save_stem}.pfsp") / "1.safetensors"

            for p in (ckpt_p, ema_p, opt_p, state_p, meta_p, metrics_p, pfsp_snap_p):
                self.assertTrue(p.exists(), f"missing expected artifact {p}")

            expected_cfg = RetaimNetV7Config.v7_locked(
                d_model=64,
                n_heads=4,
                n_layers=2,
                use_relu_sq=True,
                ffn_mult=2,
                actor_h3_blocks=0,
                critic_h3_blocks=1,
            )
            sd_main = load_and_verify_safetensors_v7(ckpt_p, expected_cfg)
            sd_ema = load_and_verify_safetensors_v7(ema_p, expected_cfg)
            sd_pfsp = load_and_verify_safetensors_v7(pfsp_snap_p, expected_cfg)
            self.assertEqual(set(sd_main.keys()), set(sd_ema.keys()))
            self.assertEqual(set(sd_main.keys()), set(sd_pfsp.keys()))
            for k, t in sd_main.items():
                self.assertTrue(bool(torch.isfinite(t).all().item()), f"non-finite weight {k}")

            st = json.loads(state_p.read_text(encoding="utf-8"))
            self.assertEqual(st["update"], 2)
            self.assertEqual(st["arch"], ARCH_V7_NAME)
            self.assertEqual(st["optimizer_classes"], ["SlicedSOAP", "AdamW"])

            train_rows = [
                json.loads(line)
                for line in metrics_p.read_text(encoding="utf-8").splitlines()
                if json.loads(line).get("type") == "train"
            ]
            self.assertEqual(len(train_rows), 2)
            for row in train_rows:
                self.assertTrue(math.isfinite(row["loss"]), f"non-finite loss: {row}")
                self.assertTrue(math.isfinite(row["grad_norm"]), f"non-finite grad_norm: {row}")
                self.assertEqual(row["nan_grad_skips"], 0)

            # 2. Resume for 1 more update (reaches update=3, loads opt.safetensors + PFSP v7 snapshots)
            res2 = subprocess.run(
                [*base_cmd, "--resume", str(save_stem), "--target-updates", "3"],
                check=False,
                text=True,
                capture_output=True,
            )
            self.assertEqual(
                res2.returncode,
                0,
                f"v7 resume failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}",
            )
            st2 = json.loads(state_p.read_text(encoding="utf-8"))
            self.assertEqual(st2["update"], 3)
            sd_resumed = load_and_verify_safetensors_v7(ckpt_p, expected_cfg)
            self.assertEqual(set(sd_resumed.keys()), set(sd_main.keys()))
            train_rows2 = [
                json.loads(line)
                for line in metrics_p.read_text(encoding="utf-8").splitlines()
                if json.loads(line).get("type") == "train"
            ]
            self.assertEqual(len(train_rows2), 3)
            self.assertTrue(math.isfinite(train_rows2[-1]["loss"]))
            self.assertTrue(math.isfinite(train_rows2[-1]["grad_norm"]))

            # 3. Verify --init-from + --keep-pfsp-from works cleanly on v7 checkpoints
            init_stem = Path(td) / "v7_init"
            res3 = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "retaim_train.train",
                    "--arch",
                    "v7",
                    "--preset",
                    "cpu",
                    "--optimizer",
                    "sliced-soap",
                    "--init-from",
                    str(ckpt_p),
                    "--keep-pfsp-from",
                    str(save_stem),
                    "--updates",
                    "1",
                    "--eval-every",
                    "0",
                    "--decks",
                    "classic",
                    "--save",
                    str(init_stem),
                ],
                check=False,
                text=True,
                capture_output=True,
            )
            self.assertEqual(
                res3.returncode,
                0,
                f"v7 --init-from failed:\nSTDOUT:\n{res3.stdout}\nSTDERR:\n{res3.stderr}",
            )
            load_and_verify_safetensors_v7(Path(f"{init_stem}.safetensors"), expected_cfg)


if __name__ == "__main__":
    unittest.main()
