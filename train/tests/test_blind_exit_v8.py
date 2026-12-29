# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU unit & smoke tests for `PyBatchBlindSearch` and `scripts/blind_exit_v8.py`."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from retaim_train import _retaim_native as native
from retaim_train.model import (
    ACTION_SPACE_SIZE,
    RetaimNetConfig,
    load_and_verify_safetensors,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import blind_exit_v8 as be


class TestBlindExitV8(unittest.TestCase):
    def test_py_batch_blind_search_simplex_bounds_and_no_deadlock_on_error(self) -> None:
        n = 8
        env = native.PyBatchBlindSearch(
            n,
            seed=101,
            decks_path="../decks/meta.toml",
            mix_random=0.0,
            mutate_ratio=0.0,
            num_worlds=2,
            sims_per_world=4,
            max_considered_actions=4,
            c_puct=1.5,
            c_scale=1.25,
            max_lethal_depth=3,
            anchor_opp_ratio=0.50,
            num_workers=4,
        )
        env.warmup_random(12)
        io_bufs, io_ptrs = be.alloc_search_io(256, pin=False)
        out_bufs, out_ptrs = be.alloc_step_out(n)

        seen_root_md = 0
        seen_leaf_md = 0
        seen_anchor_md = 0

        def eval_root(bsz: int) -> None:
            nonlocal seen_root_md
            self.assertTrue(bool((io_bufs["in_my_deck"][:bsz] > 0).all().item()))
            seen_root_md += bsz
            m = io_bufs["in_mask"][:bsz]
            out = io_bufs["out_root"][:bsz]
            out.zero_()
            n_leg = m.sum(dim=1, keepdim=True).clamp_min(1.0)
            out[:, :ACTION_SPACE_SIZE] = torch.where(m > 0.5, -torch.log(n_leg), torch.full_like(m, -1e9))
            out[:, ACTION_SPACE_SIZE] = 0.05

        def eval_leaves(bsz: int) -> None:
            nonlocal seen_leaf_md
            md = io_bufs["in_my_deck"][:bsz]
            self.assertTrue(bool((md >= 0).all().item()))
            # Own leaves have 30/30 initial card IDs; blind-determinized opp leaves zero-pad
            # any created/non-initial cards omitted from `initial_pile_defs`.
            self.assertTrue(bool(((md > 0).sum(dim=1) >= 20).all().item()))
            seen_leaf_md += bsz
            m = io_bufs["in_mask"][:bsz]
            out = io_bufs["out_leaves"][:bsz]
            out.zero_()
            n_leg = m.sum(dim=1, keepdim=True).clamp_min(1.0)
            out[:, :ACTION_SPACE_SIZE] = torch.where(m > 0.5, -torch.log(n_leg), torch.full_like(m, -1e9))
            out[:, ACTION_SPACE_SIZE] = -0.02

        def eval_anchor(bsz: int) -> None:
            nonlocal seen_anchor_md
            self.assertTrue(bool((io_bufs["in_my_deck"][:bsz] > 0).all().item()))
            seen_anchor_md += bsz
            m = io_bufs["in_mask"][:bsz]
            io_bufs["out_anchor_act"][:bsz].copy_(m.argmax(dim=1).to(torch.int32))

        for _ in range(3):
            st = env.step_search_batch(1.0, eval_root, eval_leaves, eval_anchor, io_ptrs, out_ptrs)
            self.assertEqual(int(st["learner_steps"]) + int(st["anchor_steps"]), n)
            self.assertTrue(bool((out_bufs["my_deck"] > 0).all().item()))
            mask = out_bufs["mask"]
            pi = out_bufs["pi_exit"]
            vmix = out_bufs["v_mix"]
            lm = out_bufs["learner_mask"]
            acts = out_bufs["actions"]
            for i in range(n):
                a = int(acts[i].item())
                self.assertGreater(float(mask[i, a].item()), 0.5, f"illegal chosen action {a}")
                if lm[i].item() > 0.5:
                    s = float(pi[i].sum().item())
                    self.assertTrue(math.isclose(s, 1.0, abs_tol=1e-3), f"pi_exit sum={s}")
                    self.assertTrue(-1.0 <= float(vmix[i].item()) <= 1.0)
                    illegal_mass = float(pi[i][mask[i] < 0.5].sum().item())
                    self.assertEqual(illegal_mass, 0.0)

        # clear_caches() must succeed and allow subsequent search steps cleanly.
        self.assertGreater(seen_root_md, 0)
        self.assertGreater(seen_leaf_md, 0)
        self.assertGreater(seen_anchor_md, 0)
        env.clear_caches()
        st_after = env.step_search_batch(1.0, eval_root, eval_leaves, eval_anchor, io_ptrs, out_ptrs)
        self.assertEqual(int(st_after["learner_steps"]) + int(st_after["anchor_steps"]), n)

        # Error propagation test: callback raising RuntimeError must abort cleanly with zero deadlock.
        def boom_root(_bsz: int) -> None:
            raise RuntimeError("boom-test")

        with self.assertRaisesRegex(RuntimeError, "boom-test"):
            env.step_search_batch(1.0, boom_root, eval_leaves, eval_anchor, io_ptrs, out_ptrs)

    def test_blind_exit_rejects_reduce_overhead(self) -> None:
        script = Path(__file__).resolve().parent.parent / "scripts" / "blind_exit_v8.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--compile", "reduce-overhead"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_smoke_blind_exit_end_to_end_and_export_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_stem = str(Path(tmp) / "blind_exit_smoke")
            cfg = be.BlindExitConfig(smoke=True, out=out_stem, seed=19)
            res = be.run_blind_exit(cfg)
            self.assertEqual(len(res["gens"]), 2)
            for row in res["gens"]:
                self.assertTrue(math.isfinite(row["loss"]))
                self.assertTrue(math.isfinite(row["pi_ce"]))
            ckpt_p = Path(f"{out_stem}.ema.safetensors")
            self.assertTrue(ckpt_p.exists())
            net_cfg = RetaimNetConfig(
                d_model=64, n_heads=4, n_layers=2, ffn_mult=2, use_critic_opp_hand=False
            )
            sd = load_and_verify_safetensors(ckpt_p, net_cfg, device="cpu")
            self.assertGreater(len(sd), 10)

    def test_forward_value_and_win_heads_matches_forward_all_and_cli_flags(self) -> None:
        from retaim_train.model import (
            ACTOR_OBS_DIM,
            CHAR_EQUIP_SLOTS,
            NUM_ENTITY_TOKENS,
            OPP_HAND_SLOTS,
            PRIVILEGED_DIM,
            RetaimNet,
        )

        torch.manual_seed(7)
        for use_opp_hand, a_h3 in ((False, 0), (True, 1)):
            cfg = RetaimNetConfig(
                d_model=64,
                n_heads=4,
                n_layers=2,
                ffn_mult=2,
                actor_h3_blocks=a_h3,
                use_critic_opp_hand=use_opp_hand,
            )
            net = RetaimNet(cfg).eval()
            if use_opp_hand:
                torch.nn.init.normal_(net.critic_opp_hand_proj.weight, std=0.1)
            b = 4
            obs = torch.randn(b, ACTOR_OBS_DIM)
            tok = torch.zeros(b, NUM_ENTITY_TOKENS, dtype=torch.long)
            eq = torch.zeros(b, CHAR_EQUIP_SLOTS, dtype=torch.long)
            priv = torch.randn(b, PRIVILEGED_DIM)
            opp_hand = (
                torch.randint(0, 100, (b, OPP_HAND_SLOTS), dtype=torch.long)
                if use_opp_hand
                else None
            )
            mask = torch.ones(b, ACTION_SPACE_SIZE)
            with torch.no_grad():
                full = net.forward_all(obs, tok, eq, priv, mask, opp_hand_ids=opp_hand)
                vl, ow, pw = net.forward_value_and_win_heads(
                    obs, tok, eq, priv, opp_hand_ids=opp_hand
                )
            self.assertLess((vl - full.v_oracle_logits).abs().max().item(), 1e-5)
            self.assertLess((ow - full.oracle_win_logit).abs().max().item(), 1e-5)
            self.assertLess((pw - full.p_win_logit).abs().max().item(), 1e-5)

        script = Path(__file__).resolve().parent.parent / "scripts" / "blind_exit_v8.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        for flag in (
            "--arch",
            "--blend-decks",
            "--blend-ratio",
            "--c-scale",
            "--alpha-mc",
            "--max-abs-qv-gate",
            "--max-ece-gate",
            "--markout-sample",
            "--keep-last",
        ):
            self.assertIn(flag, proc.stdout)

    def test_v7_forward_value_and_win_heads_matches_forward_all(self) -> None:
        from retaim_train.model import (
            ACTOR_OBS_DIM,
            CHAR_EQUIP_SLOTS,
            NUM_ENTITY_TOKENS,
            PRIVILEGED_DIM,
        )
        from retaim_train.model_v7 import RetaimNetV7, RetaimNetV7Config

        torch.manual_seed(11)
        cfg = RetaimNetV7Config.v7_locked(
            d_model=64,
            n_heads=4,
            n_layers=2,
            ffn_mult=2,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            id_dropout=0.0,
            attn_backend="math",
        )
        net = RetaimNetV7(cfg).eval()
        b = 4
        obs = torch.randn(b, ACTOR_OBS_DIM)
        tok = torch.zeros(b, NUM_ENTITY_TOKENS, dtype=torch.long)
        eq = torch.zeros(b, CHAR_EQUIP_SLOTS, dtype=torch.long)
        priv = torch.randn(b, PRIVILEGED_DIM)
        mask = torch.ones(b, ACTION_SPACE_SIZE)
        with torch.no_grad():
            full = net.forward_all(obs, tok, eq, priv, mask)
            vl, ow, pw = net.forward_value_and_win_heads(obs, tok, eq, priv)
        self.assertLess((vl - full.v_oracle_logits).abs().max().item(), 1e-5)
        self.assertLess((ow - full.oracle_win_logit).abs().max().item(), 1e-5)
        self.assertLess((pw - full.p_win_logit).abs().max().item(), 1e-5)

    def test_smoke_blind_exit_v7_end_to_end_and_export_roundtrip(self) -> None:
        from retaim_train.model_v7 import RetaimNetV7Config, load_and_verify_safetensors_v7

        with tempfile.TemporaryDirectory() as tmp:
            out_stem = str(Path(tmp) / "blind_exit_v7_smoke")
            cfg = be.BlindExitConfig(smoke=True, arch="v7", out=out_stem, seed=23)
            res = be.run_blind_exit(cfg)
            self.assertEqual(len(res["gens"]), 2)
            for row in res["gens"]:
                self.assertTrue(math.isfinite(row["loss"]))
                self.assertTrue(math.isfinite(row["pi_ce"]))
                self.assertIn("adt_ent", row)
                self.assertTrue(math.isfinite(row["adt_ent"]))
            raw_p = Path(f"{out_stem}.safetensors")
            ema_p = Path(f"{out_stem}.ema.safetensors")
            self.assertTrue(raw_p.exists())
            self.assertTrue(ema_p.exists())
            net_cfg = RetaimNetV7Config.v7_locked(
                d_model=64,
                n_heads=4,
                n_layers=2,
                ffn_mult=2,
                id_dropout=0.0,
                attn_backend="math",
            )
            sd_raw = load_and_verify_safetensors_v7(raw_p, net_cfg, device="cpu")
            sd_ema = load_and_verify_safetensors_v7(ema_p, net_cfg, device="cpu")
            self.assertGreater(len(sd_raw), 10)
            self.assertEqual(set(sd_raw.keys()), set(sd_ema.keys()))
            inferred = be.infer_config_from_safetensors(ema_p, attn_backend="math")
            self.assertIsInstance(inferred, RetaimNetV7Config)

    def test_v9_forward_value_and_win_heads_matches_forward_all(self) -> None:
        from retaim_train.model import (
            ACTOR_OBS_DIM,
            CHAR_EQUIP_SLOTS,
            NUM_ENTITY_TOKENS,
            PRIVILEGED_DIM,
        )
        from retaim_train.model_v9 import MY_DECK_SLOTS, RetaimNetV9, RetaimNetV9Config

        torch.manual_seed(17)
        cfg = RetaimNetV9Config(
            d_model=64,
            n_heads=4,
            n_layers=2,
            ffn_mult=2,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            attn_backend="math",
            use_gts_ir_net=False,
            use_block_attnres=False,
            id_soft_cap_radius=1.5,
            deck_dropout=0.0,
            use_critic_opp_hand=False,
        )
        net = RetaimNetV9(cfg).eval()
        b = 4
        obs = torch.randn(b, ACTOR_OBS_DIM)
        tok = torch.randint(1, 200, (b, NUM_ENTITY_TOKENS), dtype=torch.long)
        eq = torch.zeros(b, CHAR_EQUIP_SLOTS, dtype=torch.long)
        my_deck = torch.randint(1, 200, (b, MY_DECK_SLOTS), dtype=torch.long)
        priv = torch.randn(b, PRIVILEGED_DIM)
        mask = torch.ones(b, ACTION_SPACE_SIZE)
        with torch.no_grad():
            full = net.forward_all(obs, tok, eq, priv, mask, my_deck_ids=my_deck)
            vl, ow, pw = net.forward_value_and_win_heads(
                obs, tok, eq, priv, my_deck_ids=my_deck
            )
        self.assertLess((vl - full.v_oracle_logits).abs().max().item(), 1e-5)
        self.assertLess((ow - full.oracle_win_logit).abs().max().item(), 1e-5)
        self.assertLess((pw - full.p_win_logit).abs().max().item(), 1e-5)

    def test_smoke_blind_exit_v9_end_to_end_and_baked_init_from_roundtrip(self) -> None:
        from retaim_train.model import ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS
        from retaim_train.model_v9 import (
            MY_DECK_SLOTS,
            RetaimNetV9,
            RetaimNetV9Config,
            invert_radial_soft_cap,
            load_and_verify_safetensors_v9,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_stem = str(Path(tmp) / "blind_exit_v9_smoke")
            cfg = be.BlindExitConfig(smoke=True, arch="v9", out=out_stem, seed=29)
            res = be.run_blind_exit(cfg)
            self.assertEqual(len(res["gens"]), 2)
            for row in res["gens"]:
                self.assertTrue(math.isfinite(row["loss"]))
                self.assertTrue(math.isfinite(row["pi_ce"]))
                self.assertIn("adt_ent", row)
                self.assertTrue(math.isfinite(row["adt_ent"]))
            raw_p = Path(f"{out_stem}.safetensors")
            ema_p = Path(f"{out_stem}.ema.safetensors")
            self.assertTrue(raw_p.exists())
            self.assertTrue(ema_p.exists())
            inferred = be.infer_config_from_safetensors(ema_p, attn_backend="math")
            self.assertIsInstance(inferred, RetaimNetV9Config)
            sd_raw, meta_raw = load_and_verify_safetensors_v9(raw_p, inferred, device="cpu", strict_meta=True)
            sd_ema, meta_ema = load_and_verify_safetensors_v9(ema_p, inferred, device="cpu", strict_meta=True)
            self.assertEqual(meta_raw.get("id_emb_baked"), "true")
            self.assertEqual(meta_ema.get("id_emb_baked"), "true")
            self.assertEqual(set(sd_raw.keys()), set(sd_ema.keys()))

            # Verify invert_radial_soft_cap parity (no double soft-cap when loading baked v9 ckpt).
            net_baked = RetaimNetV9(inferred).eval()
            net_baked.load_state_dict(sd_ema, strict=False)
            net_baked._id_emb_baked = True
            net_unbaked = RetaimNetV9(inferred).eval()
            net_unbaked.load_state_dict(sd_ema, strict=False)
            with torch.no_grad():
                net_unbaked.id_emb.weight.copy_(
                    invert_radial_soft_cap(net_unbaked.id_emb.weight, inferred.id_soft_cap_radius)
                )
            net_unbaked._id_emb_baked = False
            obs = torch.randn(4, ACTOR_OBS_DIM)
            tok = torch.randint(1, 200, (4, NUM_ENTITY_TOKENS), dtype=torch.long)
            eq = torch.zeros(4, CHAR_EQUIP_SLOTS, dtype=torch.long)
            md = torch.randint(1, 200, (4, MY_DECK_SLOTS), dtype=torch.long)
            mask = torch.ones(4, ACTION_SPACE_SIZE)
            with torch.no_grad():
                lp_b, _ = net_baked.forward_policy(obs, tok, eq, mask, my_deck_ids=md)
                lp_u, _ = net_unbaked.forward_policy(obs, tok, eq, mask, my_deck_ids=md)
            self.assertLess((lp_b - lp_u).abs().max().item(), 1e-5)

            # Second run starting from baked v9 ema checkpoint via --init-from path.
            out_stem2 = str(Path(tmp) / "blind_exit_v9_resume")
            cfg2 = be.BlindExitConfig(smoke=True, init_from=str(ema_p), out=out_stem2, seed=31)
            res2 = be.run_blind_exit(cfg2)
            self.assertEqual(len(res2["gens"]), 2)
            ema_p2 = Path(f"{out_stem2}.ema.safetensors")
            self.assertTrue(ema_p2.exists())
            _, meta2 = load_and_verify_safetensors_v9(ema_p2, inferred, device="cpu", strict_meta=True)
            self.assertEqual(meta2.get("id_emb_baked"), "true")

    def test_adamw_param_groups_and_promotion_gate(self) -> None:
        from retaim_train.model_v7 import RetaimNetV7, RetaimNetV7Config

        net = RetaimNetV7(
            RetaimNetV7Config.v7_locked(
                d_model=64, n_heads=4, n_layers=2, ffn_mult=2, attn_backend="math"
            )
        )
        groups = be._build_adamw_param_groups(net, weight_decay=0.01)
        self.assertEqual(len(groups), 2)
        decay_ids = {id(p) for p in groups[0]["params"]}
        no_decay_ids = {id(p) for p in groups[1]["params"]}
        self.assertEqual(groups[0]["weight_decay"], 0.01)
        self.assertEqual(groups[1]["weight_decay"], 0.0)
        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "embed" in name.lower():
                self.assertIn(id(p), no_decay_ids, f"{name} should be in no_decay")
            else:
                self.assertIn(id(p), decay_ids, f"{name} should be in decay")

        # Negative-Elo regressions must NEVER be promoted; highest gate-passing positive Elo wins.
        self.assertIsNone(
            be._select_best_passing_variant(
                {
                    "raw": {"mean_elo": -1.5, "max_abs_qv": 0.01, "max_ece": 0.02, "missing_ece": False},
                    "ema": {"mean_elo": 0.0, "max_abs_qv": 0.01, "max_ece": 0.02, "missing_ece": False},
                },
                best_elo=0.0,
                max_abs_qv_gate=0.035,
                max_ece_gate=0.035,
            )
        )
        # NaN metrics must never bypass gates or poison best_elo.
        self.assertEqual(
            be._select_best_passing_variant(
                {
                    "raw": {"mean_elo": float("nan"), "max_abs_qv": 0.01, "max_ece": 0.02, "missing_ece": False},
                    "ema": {"mean_elo": 12.0, "max_abs_qv": float("nan"), "max_ece": 0.02, "missing_ece": False},
                },
                best_elo=0.0,
                max_abs_qv_gate=0.035,
                max_ece_gate=0.035,
            ),
            None,
        )
        self.assertEqual(
            be._select_best_passing_variant(
                {
                    "raw": {"mean_elo": 12.0, "max_abs_qv": 0.01, "max_ece": 0.02, "missing_ece": False},
                    "ema": {"mean_elo": 20.0, "max_abs_qv": 0.01, "max_ece": 0.05, "missing_ece": False},
                },
                best_elo=0.0,
                max_abs_qv_gate=0.035,
                max_ece_gate=0.035,
            ),
            "raw",
        )

    def test_infer_config_rejects_v10_schema_checkpoint(self) -> None:
        from safetensors.torch import save_file

        from retaim_train.model_v9 import ARCH_V9_NAME

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "v10.safetensors"
            save_file(
                {"dummy": torch.zeros((1,), dtype=torch.float32)},
                str(ckpt),
                metadata={"arch": ARCH_V9_NAME, "schema_version": "10", "d_model": "64"},
            )
            with self.assertRaisesRegex(ValueError, "schema_version==9 only"):
                be.infer_config_from_safetensors(ckpt, attn_backend="math")


if __name__ == "__main__":
    unittest.main()
