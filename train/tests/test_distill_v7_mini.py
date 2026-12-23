# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CPU unit tests for `v7.0-mini` knowledge distillation (`scripts/distill_v7_mini.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure `train/scripts` is importable in unittest discovery
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import distill_v7_mini as distill

from retaim_train.model_v7 import (
    RetaimNetV7Config,
    load_and_verify_safetensors_v7,
)


class TestDistillV7Mini(unittest.TestCase):
    def test_smoke_distill_and_explicit_teacher_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_stem = Path(tmp) / "mini_smoke"
            summary = distill.run_distill(distill.DistillConfig(smoke=True, out=str(out_stem)))

            out_model = Path(summary["out_model"])
            out_ema = Path(summary["out_ema"])
            summary_json = out_model.with_suffix(".summary.json")
            self.assertTrue(out_model.is_file())
            self.assertTrue(out_ema.is_file())
            self.assertTrue(summary_json.is_file())

            # Summary JSON matches exported metrics and shows loss + KL decrease across rounds
            loaded_summary = json.loads(summary_json.read_text(encoding="utf-8"))
            hist = loaded_summary["history"]
            self.assertEqual(len(hist), 2)
            self.assertLess(hist[1]["epoch_last"]["total"], hist[0]["epoch_first"]["total"])
            self.assertLess(hist[1]["epoch_last"]["kl_pi"], hist[0]["epoch_first"]["kl_pi"])

            # Verify exact student metadata on both raw and EMA checkpoints
            expected_student_cfg = RetaimNetV7Config.v7_locked(
                d_model=32,
                n_heads=2,
                n_layers=2,
                use_relu_sq=True,
                ffn_mult=2,
                actor_h3_blocks=0,
                critic_h3_blocks=1,
                r0_d_model=32,
                r0_n_heads=2,
                r0_n_layers=1,
                id_dropout=0.0,
                attn_backend="math",
            )
            load_and_verify_safetensors_v7(out_model, expected_student_cfg, device="cpu")
            load_and_verify_safetensors_v7(out_ema, expected_student_cfg, device="cpu")
            inferred_cfg = distill.infer_v7_config_from_safetensors(out_model, attn_backend="math")
            self.assertEqual(inferred_cfg, expected_student_cfg)

            # Explicit --teacher reload using the just-exported checkpoint
            out_stem_2 = Path(tmp) / "mini_from_teacher"
            summary_2 = distill.run_distill(
                distill.DistillConfig(
                    smoke=True,
                    teacher=str(out_ema),
                    out=str(out_stem_2),
                    seed=7,
                )
            )
            self.assertTrue(Path(summary_2["out_model"]).is_file())
            self.assertTrue(Path(summary_2["out_ema"]).is_file())
            self.assertEqual(summary_2["teacher_cfg"]["d_model"], "32")
            self.assertEqual(summary_2["student_cfg"]["d_model"], "32")


if __name__ == "__main__":
    unittest.main()
