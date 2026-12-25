# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integration tests for M2.3b (`v9` training loop, checkpoint/resume, `export_golden_v9`, `forge_v9`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from retaim_train.cuda_arena import load_eval_net, measure_on_policy_1ply_markout
from retaim_train.eval import evaluate_pool
from retaim_train.model_v9 import RetaimNetV9, RetaimNetV9Config
from retaim_train.sliced_muon import build_sliced_muon_param_groups
from retaim_train.train import TrainConfig, build_optimizers, preset_config, run_training
from retaim_train.verify_parity import collect_diverse_states_v9, export_golden_v9

REPO_ROOT = Path(__file__).resolve().parents[2]
META_TOML = REPO_ROOT / "decks" / "meta.toml"
SCRIPTS_DIR = REPO_ROOT / "train" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import forge_v9


class TestV9Train(unittest.TestCase):
    def test_v9_presets_and_optimizer_routing(self) -> None:
        p_fast = preset_config("blackwell-v9-fast")
        p_base = preset_config("blackwell-v9-base")
        p_deep = preset_config("blackwell-v9-deep")
        self.assertEqual((p_fast.arch, p_fast.d_model, p_fast.n_layers, p_fast.total_updates), ("v9", 256, 4, 800))
        self.assertEqual((p_base.arch, p_base.d_model, p_base.n_layers, p_base.use_block_attnres), ("v9", 384, 6, False))
        self.assertEqual((p_deep.arch, p_deep.d_model, p_deep.n_layers, p_deep.use_block_attnres), ("v9", 384, 8, True))
        for p in (p_fast, p_base, p_deep):
            self.assertEqual(p.optimizer, "sliced-soap")
            self.assertEqual(p.soap_freq, 20)
            self.assertEqual(p.id_dropout, 0.0)
            self.assertTrue(p.v9_curriculum)
            self.assertEqual(p.lethal_mine_cap, 64)
            self.assertEqual(p.ppg_every, 4)
            self.assertTrue(p.use_critic_opp_hand)
            self.assertTrue(p.deferred_mc_value)

        cfg = RetaimNetV9Config.v9_deep(d_model=64, n_heads=4, n_layers=8, r0_d_model=64, r0_n_heads=4)
        model = RetaimNetV9(cfg)
        muon_groups, _ = build_sliced_muon_param_groups(model, lr=1e-3)
        muon_names = {
            n for n, p in model.named_parameters() if any(p is mp for grp in muon_groups for mp in grp["params"])
        }
        # Trunk/R0/Bus/Sheaf kept in SlicedSOAP
        self.assertTrue(any(n.startswith("full_bus96.bus_in") for n in muon_names))
        self.assertTrue(any(n.startswith("full_bus96.bus_out") for n in muon_names))
        self.assertTrue(any(n.startswith("sheaf_equip.w_r") for n in muon_names))
        self.assertTrue(any("deck_kv_proj" in n for n in muon_names))
        # Excluded non-SOAP modules
        self.assertFalse(any(n.startswith("gts_encoder.") for n in muon_names))
        self.assertFalse(any(n.startswith("gts_sem.") for n in muon_names))
        self.assertFalse(any(n.startswith("block_attnres.") for n in muon_names))
        self.assertFalse(any("bus_gate" in n or "bus_prio_proj" in n for n in muon_names))
        self.assertFalse(any("adt_mode_router" in n or "adt_mod_fused" in n for n in muon_names))
        self.assertFalse(any("nrs_head" in n or "r0_speed_head" in n or "r0_duel_oracle_head" in n for n in muon_names))

        tcfg = TrainConfig(
            arch="v9",
            optimizer="sliced-soap",
            d_model=64,
            n_heads=4,
            n_layers=8,
            lr=1e-3,
            soap_freq=20,
            id_emb_wd=0.08,
            gts_encoder_lr_scale=0.5,
        )
        opts, _ = build_optimizers(model, tcfg, torch.device("cpu"))
        self.assertEqual(len(opts), 2)
        self.assertEqual(type(opts[0]).__name__, "SlicedSOAP")
        self.assertEqual(opts[0].defaults["max_precond_dim"], 64)
        adam_groups = opts[1].param_groups
        self.assertTrue(any(abs(g.get("lr_scale", 1.0) - 0.5) < 1e-9 for g in adam_groups))
        self.assertTrue(any(abs(g.get("weight_decay", 0.0) - 0.08) < 1e-9 for g in adam_groups))

    def test_v9_cpu_train_resume_and_eval_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="retaim_v9_train_") as td:
            stem = str(Path(td) / "v9_smoke")
            cfg = TrainConfig(
                preset="cpu",
                arch="v9",
                num_envs=8,
                rollout_steps=8,
                total_updates=2,
                minibatch_size=32,
                ppo_epochs=1,
                ppg_every=2,
                d_model=64,
                n_heads=4,
                n_layers=4,
                use_block_attnres=True,
                attnres_groups=2,
                compile_mode="none",
                precision="f32",
                optimizer="sliced-soap",
                soap_freq=20,
                use_critic_opp_hand=True,
                deferred_mc_value=True,
                v9_curriculum=True,
                lethal_mine_cap=16,
                pfsp_pool_size=2,
                pfsp_snapshot_every=1,
                eval_every=0,
                save_every=2,
                log_every=1,
                save_path=stem,
                decks_path=str(META_TOML),
                seed=7,
            )
            run_training(cfg)

            self.assertTrue(Path(f"{stem}.safetensors").exists())
            self.assertTrue(Path(f"{stem}.train_weights.safetensors").exists())
            self.assertTrue(Path(f"{stem}.gts_encoder.safetensors").exists())
            self.assertTrue(Path(f"{stem}.ema.safetensors").exists())
            self.assertTrue(Path(f"{stem}.ema.gts_encoder.safetensors").exists())
            self.assertTrue(Path(f"{stem}.state.json").exists())

            st = json.loads(Path(f"{stem}.state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["update"], 2)

            # Verify serving load in `cuda_arena` + `eval` + `measure_on_policy_1ply_markout`
            eval_net, arch = load_eval_net(f"{stem}.safetensors", torch.device("cpu"))
            self.assertIn("v9", arch)
            self.assertIsInstance(eval_net, RetaimNetV9)
            wr = evaluate_pool(eval_net, torch.device("cpu"), str(META_TOML), "meta", 4, False, 0, None)
            self.assertTrue(0.0 <= wr <= 1.0)
            qv = measure_on_policy_1ply_markout(
                eval_net, torch.device("cpu"), str(META_TOML), num_roots=4, seed=9, amp_dtype=None, warmup_steps=2, top_k=2
            )
            self.assertTrue(qv is None or (-2.0 <= qv <= 2.0))

            # Resume for 1 additional update from `.train_weights.safetensors`
            cfg_res = TrainConfig(**{**cfg.__dict__, "resume_path": stem, "total_updates": 1, "save_every": 1})
            run_training(cfg_res)
            st2 = json.loads(Path(f"{stem}.state.json").read_text(encoding="utf-8"))
            self.assertEqual(st2["update"], 3)

    def test_export_golden_v9_base_and_deep(self) -> None:
        states = collect_diverse_states_v9(4, num_synthetic=2)
        with tempfile.TemporaryDirectory(prefix="retaim_v9_gold_") as td:
            for variant, layers in (("base", 6), ("deep", 8)):
                ckpt, gold = export_golden_v9(
                    Path(td) / variant,
                    variant=variant,
                    use_relu_sq=True,
                    d_model=64,
                    n_heads=4,
                    n_layers=layers,
                    ffn_mult=2,
                    actor_h3_blocks=0,
                    critic_h3_blocks=1,
                    seed=42,
                    states=states,
                )
                self.assertTrue(ckpt.exists())
                self.assertTrue(gold.exists())

    def test_forge_v9_cpu_smoke_single_and_dual(self) -> None:
        oracle = forge_v9.R0DuelOracleNet(in_dim=16, hidden_dim=32)
        fa = torch.randn((12, 16))
        fb = torch.randn((12, 16))
        ts0 = torch.randint(0, 2, (12,)).float()
        ts1 = torch.randint(0, 2, (12,)).float()
        losses = forge_v9.train_r0_duel_oracle(oracle, fa, fb, ts0, ts1, epochs=4, batch_size=6)
        self.assertEqual(len(losses), 4)
        self.assertTrue(all(x >= 0.0 for x in losses))

        decks = forge_v9.load_decks(META_TOML)[:3]
        opps = [str(d["share_code"]) for d in decks]
        net_a = RetaimNetV9(RetaimNetV9Config.v9_fast_val(d_model=64, n_heads=4, n_layers=2)).eval()
        net_b = RetaimNetV9(RetaimNetV9Config.v9_fast_val(d_model=64, n_heads=4, n_layers=2)).eval()
        ev_single = forge_v9.BlindDeckEvaluator(net_a, torch.device("cpu"), num_workers=2)
        rep1 = forge_v9.run_forge_v9(
            ev_single,
            decks,
            opps,
            num_candidates=3,
            stage1_pairs=1,
            stage1_sims=2,
            stage2_top=2,
            stage2_pairs=1,
            stage2_sims=2,
            num_worlds=1,
            max_lethal_depth=3,
            seed=123,
        )
        self.assertEqual(len(rep1["stage2_results"]), 2)
        self.assertFalse(rep1["anti_cheese_active"])

        ev_dual = forge_v9.BlindDeckEvaluator(net_a, torch.device("cpu"), anti_cheese_net=net_b, num_workers=2)
        rep2 = forge_v9.run_forge_v9(
            ev_dual,
            decks,
            opps,
            num_candidates=2,
            stage1_pairs=1,
            stage1_sims=2,
            stage2_top=1,
            stage2_pairs=1,
            stage2_sims=2,
            num_worlds=1,
            max_lethal_depth=3,
            seed=456,
        )
        self.assertEqual(len(rep2["stage2_results"]), 1)
        self.assertTrue(rep2["anti_cheese_active"])
        md = forge_v9.render_forge_v9_dossier(rep2, forge_v9.load_chs_names())
        self.assertIn("Forge v9", md)


if __name__ == "__main__":
    unittest.main()
