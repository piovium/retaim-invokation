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


if __name__ == "__main__":
    unittest.main()
