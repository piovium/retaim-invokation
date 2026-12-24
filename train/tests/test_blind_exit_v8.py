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

        def eval_root(bsz: int) -> None:
            m = io_bufs["in_mask"][:bsz]
            out = io_bufs["out_root"][:bsz]
            out.zero_()
            n_leg = m.sum(dim=1, keepdim=True).clamp_min(1.0)
            out[:, :ACTION_SPACE_SIZE] = torch.where(m > 0.5, -torch.log(n_leg), torch.full_like(m, -1e9))
            out[:, ACTION_SPACE_SIZE] = 0.05

        def eval_leaves(bsz: int) -> None:
            m = io_bufs["in_mask"][:bsz]
            out = io_bufs["out_leaves"][:bsz]
            out.zero_()
            n_leg = m.sum(dim=1, keepdim=True).clamp_min(1.0)
            out[:, :ACTION_SPACE_SIZE] = torch.where(m > 0.5, -torch.log(n_leg), torch.full_like(m, -1e9))
            out[:, ACTION_SPACE_SIZE] = -0.02

        def eval_anchor(bsz: int) -> None:
            m = io_bufs["in_mask"][:bsz]
            io_bufs["out_anchor_act"][:bsz].copy_(m.argmax(dim=1).to(torch.int32))

        for _ in range(3):
            st = env.step_search_batch(1.0, eval_root, eval_leaves, eval_anchor, io_ptrs, out_ptrs)
            self.assertEqual(int(st["learner_steps"]) + int(st["anchor_steps"]), n)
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
            "--c-scale",
            "--alpha-mc",
            "--max-abs-qv-gate",
            "--max-ece-gate",
            "--markout-sample",
            "--keep-last",
        ):
            self.assertIn(flag, proc.stdout)


if __name__ == "__main__":
    unittest.main()
