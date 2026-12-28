# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for M3.2 `fast_val_v9.py` (`prepare-splits` disjointness & `eval-suites` CPU smoke)."""

from __future__ import annotations

import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

import torch

from retaim_train import _retaim_native as native
from retaim_train.model_v9 import RetaimNetV9, RetaimNetV9Config, export_safetensors_v9

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "train" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fast_val_v9


class TestFastValV9(unittest.TestCase):
    def test_prepare_splits_disjointness_and_mock_patches(self) -> None:
        catalog = native.playable_char_catalog()
        with tempfile.TemporaryDirectory(prefix="retaim_fv9_splits_") as td:
            man = fast_val_v9.prepare_splits(td, seed=42, unseen_count=30)
            seen = set(man["seen_chars"])
            unseen = set(man["unseen_chars"])
            unseen_talents = set(man["unseen_talent_ids"])
            self.assertEqual(len(unseen), 30)
            self.assertEqual(len(seen) + len(unseen), len(catalog))
            self.assertTrue(seen.isdisjoint(unseen))

            train_decks = tomllib.loads(Path(man["files"]["train_119"]).read_text(encoding="utf-8"))["deck"]
            self.assertGreaterEqual(len(train_decks), 100)
            for d in train_decks:
                chars, cards = native.decode_share_code_full(str(d["share_code"]))
                self.assertTrue(set(chars).isdisjoint(unseen))
                self.assertTrue(set(cards).isdisjoint(unseen_talents))

            unseen_decks = tomllib.loads(Path(man["files"]["unseen_30"]).read_text(encoding="utf-8"))["deck"]
            self.assertGreaterEqual(len(unseen_decks), 128)
            for d in unseen_decks:
                chars, _ = native.decode_share_code_full(str(d["share_code"]))
                self.assertTrue(set(chars).issubset(unseen))

            d21 = tomllib.loads(Path(man["files"]["patch_day0_2s1u"]).read_text(encoding="utf-8"))["deck"]
            self.assertGreaterEqual(len(d21), 128)
            for d in d21:
                chars, _ = native.decode_share_code_full(str(d["share_code"]))
                self.assertEqual(len(set(chars) & unseen), 1)
                self.assertEqual(len(set(chars) & seen), 2)

            patches = man["mock_patches"]
            self.assertEqual(len(patches), 15)
            for p in patches:
                self.assertTrue(0 <= int(p["slot_idx"]) < int(native.FAST_OP_NUMS_LEN))
                self.assertNotEqual(int(p["old_val"]), int(p["new_val"]))
                self.assertTrue(len(p["vocab_ids"]) > 0)

    def test_eval_suites_cpu_smoke_and_nonzero_rebake(self) -> None:
        with tempfile.TemporaryDirectory(prefix="retaim_fv9_eval_") as td:
            td_p = Path(td)
            splits_dir = td_p / "splits"
            fast_val_v9.prepare_splits(splits_dir, seed=7, unseen_count=30, min_eval_decks=16, suite3_max_decks=32)

            cfg_no_ir = RetaimNetV9Config.v9_fast_val(d_model=64, n_heads=4, n_layers=2, use_gts_ir_net=False)
            cfg_ir = RetaimNetV9Config.v9_fast_val(d_model=64, n_heads=4, n_layers=2, use_gts_ir_net=True)
            torch.manual_seed(1)
            net_a = RetaimNetV9(cfg_no_ir).eval()
            torch.manual_seed(2)
            net_b = RetaimNetV9(cfg_no_ir).eval()
            torch.manual_seed(3)
            net_c = RetaimNetV9(cfg_ir).eval()
            net_c.refresh_baked_gts_sem_()

            arm_a = td_p / "arm_a.safetensors"
            arm_b = td_p / "arm_b.safetensors"
            arm_c = td_p / "arm_c.safetensors"
            arm_c_sidecar = td_p / "arm_c.gts_encoder.safetensors"
            export_safetensors_v9(net_a, arm_a, cfg_no_ir, bake_serving=True)
            export_safetensors_v9(net_b, arm_b, cfg_no_ir, bake_serving=True)
            export_safetensors_v9(net_c, arm_c, cfg_ir, bake_serving=True, sidecar_path=arm_c_sidecar)

            out_json = td_p / "report.json"
            out_md = td_p / "report.md"
            rep = fast_val_v9.eval_suites(
                arm_a,
                arm_b,
                arm_c,
                splits_dir,
                games=4,
                device_str="cpu",
                seed=19,
                out_path=out_json,
                md_out=out_md,
                prob_shift_states=8,
            )
            self.assertTrue(out_json.exists())
            self.assertTrue(out_md.exists())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(set(loaded["suites"].keys()), {
                "suite0_seen_meta_119",
                "suite1_unseen_30",
                "suite2_2s1u",
                "suite3_mock_patch_15",
            })
            self.assertGreater(int(rep["suite3_rebake"]["slots_updated"]), 0)
            self.assertGreater(float(rep["suite3_rebake"]["sem_max_row_l2_diff"]), 0.0)
            self.assertIn("G1_unseen_30", rep["gates"])
            self.assertIn("M3.2", out_md.read_text(encoding="utf-8"))

    def test_exp113b_narrow_splits_leak_checker_and_eval_breadth(self) -> None:
        with tempfile.TemporaryDirectory(prefix="retaim_fv9_113b_") as td:
            td_p = Path(td)
            splits_dir = td_p / "splits"
            man = fast_val_v9.prepare_splits(splits_dir, seed=13, unseen_count=30, min_eval_decks=16, suite3_max_decks=32)
            man_path = splits_dir / "splits_manifest.json"
            seen = set(man["seen_chars"])
            narrow = set(man["narrow_40_chars"])
            unseen = set(man["unseen_chars"])
            self.assertEqual(len(narrow), 40)
            self.assertTrue(narrow.issubset(seen))
            self.assertTrue(narrow.isdisjoint(unseen))
            self.assertGreaterEqual(man["counts"]["train_40"], 512)
            self.assertGreaterEqual(man["counts"]["sharp_119"], 32)
            self.assertGreaterEqual(man["counts"]["sharp_40"], 32)
            # Frequency-based top-40 yields 100% real community decks (0% random-synth confound).
            self.assertEqual(man["split_quality"]["train_40"]["synth_count"], 0)
            self.assertEqual(man["split_quality"]["sharp_40"]["synth_count"], 0)
            self.assertAlmostEqual(man["split_quality"]["train_40"]["real_weight_frac"], 1.0, places=6)
            self.assertAlmostEqual(man["split_quality"]["sharp_40"]["real_weight_frac"], 1.0, places=6)
            # Derived 6-digit entity/status/summon vocab IDs included (>> 286 base).
            self.assertGreater(len(man["unseen_vocab_ids"]), 500)

            # Exact 50/25/25 mass check on adapt_mix (no dupes, every weight >= 0.01).
            adapt = tomllib.loads(Path(man["files"]["adapt_mix"]).read_text(encoding="utf-8"))["deck"]
            codes_seen = [str(d["share_code"]) for d in adapt]
            self.assertEqual(len(codes_seen), len(set(codes_seen)))
            total_w = sum(float(d["weight"]) for d in adapt)
            mass_seen = mass_unseen = mass_2s1u = 0.0
            for d in adapt:
                w = float(d["weight"])
                self.assertGreaterEqual(w, 0.01)
                chars, _ = native.decode_share_code_full(str(d["share_code"]))
                nu = len(set(chars) & unseen)
                if nu == 0:
                    mass_seen += w
                elif nu == 3:
                    mass_unseen += w
                elif nu == 1:
                    mass_2s1u += w
            self.assertAlmostEqual(mass_seen / total_w, 0.50, places=3)
            self.assertAlmostEqual(mass_unseen / total_w, 0.25, places=3)
            self.assertAlmostEqual(mass_2s1u / total_w, 0.25, places=3)

            # Leak checker passes on clean splits.
            r119 = fast_val_v9.verify_split_leak_free(
                man_path, [man["files"]["train_119"], man["files"]["sharp_119"]], allowed_subset="train_119"
            )
            self.assertEqual(r119["unseen_char_leaks"], 0)
            r40 = fast_val_v9.verify_split_leak_free(
                man_path, [man["files"]["train_40"], man["files"]["sharp_40"]], allowed_subset="train_40"
            )
            self.assertEqual(r40["subset_leaks"], 0)

            # Error paths: unseen deck, non-narrow deck, empty TOML, malformed manifest, bad allowed_subset.
            with self.assertRaises(ValueError):
                fast_val_v9.verify_split_leak_free(
                    man_path, [man["files"]["unseen_30"]], allowed_subset="train_119"
                )
            with self.assertRaises(ValueError):
                fast_val_v9.verify_split_leak_free(
                    man_path, [man["files"]["train_119"]], allowed_subset="train_40"
                )
            empty_toml = td_p / "empty.toml"
            empty_toml.write_text("# empty\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty"):
                fast_val_v9.verify_split_leak_free(man_path, [empty_toml], allowed_subset="train_119")
            bad_man = dict(man)
            bad_man["seen_chars"] = list(man["seen_chars"]) + [man["unseen_chars"][0]]
            bad_man_path = td_p / "bad_manifest.json"
            bad_man_path.write_text(json.dumps(bad_man), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlaps"):
                fast_val_v9.verify_split_leak_free(bad_man_path, [man["files"]["train_119"]])
            with self.assertRaises(ValueError):
                fast_val_v9.verify_split_leak_free(man_path, [man["files"]["train_119"]], allowed_subset="bad")

            # _parse_kv_ckpts validation error paths.
            for bad_spec in ("u100", "=foo", "u100=", f"u100={td_p / 'missing.safetensors'}"):
                with self.assertRaises(ValueError):
                    fast_val_v9._parse_kv_ckpts(bad_spec)

            # End-to-end eval-breadth CPU smoke on locked Arm B (Plain Core-32/Ctx-64).
            cfg_b = RetaimNetV9Config(
                d_model=64,
                n_heads=4,
                n_layers=2,
                ffn_mult=2,
                actor_h3_blocks=1,
                critic_h3_blocks=1,
                attn_backend="math",
                use_gts_ir_net=False,
                use_block_attnres=False,
                use_full_bus96=False,
                use_r0_deck_compiler=False,
                use_adt_modes=False,
                use_sheaf_equip=False,
                use_simple_deck_pool=True,
                use_critic_opp_hand=False,
            )
            torch.manual_seed(10)
            net_b0 = RetaimNetV9(cfg_b).eval()
            torch.manual_seed(20)
            net_n0 = RetaimNetV9(cfg_b).eval()
            torch.manual_seed(30)
            net_b100 = RetaimNetV9(cfg_b).eval()
            torch.manual_seed(40)
            net_n100 = RetaimNetV9(cfg_b).eval()
            pb0, pn0 = td_p / "b0.safetensors", td_p / "n0.safetensors"
            pb100, pn100 = td_p / "b100.safetensors", td_p / "n100.safetensors"
            for net, path in ((net_b0, pb0), (net_n0, pn0), (net_b100, pb100), (net_n100, pn100)):
                export_safetensors_v9(net, path, cfg_b, bake_serving=True)

            with self.assertRaises(ValueError):
                fast_val_v9._parse_kv_ckpts(f"u100={pb100},u100={pn100}")
            with self.assertRaisesRegex(ValueError, "mismatched"):
                fast_val_v9.eval_breadth(
                    man_path, pb0, pn0, broad_adapt={"u100": str(pb100)}, narrow_adapt={}, device_str="cpu", out_json=td_p / "x.json"
                )
            with self.assertRaisesRegex(ValueError, "u0"):
                fast_val_v9.eval_breadth(
                    man_path, pb0, pn0, broad_adapt={"u0": str(pb0)}, narrow_adapt={"u0": str(pn0)}, device_str="cpu", out_json=td_p / "x.json"
                )

            out_json = td_p / "breadth.json"
            out_md = td_p / "breadth.md"
            rep = fast_val_v9.eval_breadth(
                man_path,
                pb0,
                pn0,
                broad_adapt={"u100": str(pb100)},
                narrow_adapt={"u100": str(pn100)},
                games=4,
                seed=23,
                device_str="cpu",
                amp="fp32",
                out_json=out_json,
                out_md=out_md,
            )
            self.assertTrue(out_json.exists())
            self.assertTrue(out_md.exists())
            self.assertEqual(set(rep["steps"].keys()), {"u0", "u100"})
            self.assertEqual(set(rep["steps"]["u0"].keys()), {"seen_meta_119", "unseen_30", "patch_day0_2s1u"})
            self.assertIn("u100", rep["forgetting_seen_meta_119"])
            self.assertIsNotNone(rep["gates"]["u100_unseen_ge_15_sig"]["pass"])
            self.assertIn("Exp 11.3-B", out_md.read_text(encoding="utf-8"))

            # Omitting adapt maps leaves adapted gates PENDING (None).
            rep_u0 = fast_val_v9.eval_breadth(
                man_path, pb0, pn0, games=4, seed=23, device_str="cpu", amp="fp32", out_json=td_p / "b_u0.json"
            )
            self.assertIsNone(rep_u0["gates"]["u100_unseen_ge_15_sig"]["pass"])
            self.assertIsNone(rep_u0["gates"]["seen_meta_forgetting_lt_5"]["pass"])


if __name__ == "__main__":
    unittest.main()
