# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CPU unit tests for `v7.0-mini` knowledge distillation (`scripts/distill_v7_mini.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

# Ensure `train/scripts` is importable in unittest discovery
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import distill_v7_mini as distill

from retaim_train.model import ACTION_SPACE_SIZE
from retaim_train.model_v7 import (
    RetaimNetV7,
    RetaimNetV7Config,
    load_and_verify_safetensors_v7,
)


class TestDistillV7Mini(unittest.TestCase):
    def test_shared_weight_transfer_exact_copy(self) -> None:
        t_cfg = RetaimNetV7Config.v7_locked(
            d_model=64, n_heads=2, n_layers=2, r0_d_model=32, r0_n_heads=2, r0_n_layers=1, attn_backend="math"
        )
        s_cfg = RetaimNetV7Config.v7_locked(
            d_model=32, n_heads=2, n_layers=2, r0_d_model=32, r0_n_heads=2, r0_n_layers=1, attn_backend="math"
        )
        teacher = RetaimNetV7(t_cfg)
        student = RetaimNetV7(s_cfg)
        names = distill.transfer_shared_teacher_weights(student, teacher)
        self.assertIn("id_emb.weight", names)
        self.assertIn("equip_slot_emb.weight", names)
        self.assertTrue(any(n.startswith("r0_hypernet.blocks.") for n in names))
        t_map = dict(teacher.named_parameters())
        s_map = dict(student.named_parameters())
        for n in names:
            self.assertTrue(torch.equal(t_map[n], s_map[n]), f"mismatch on transferred tensor {n}")

    def test_masked_sampling_never_picks_illegal_action_at_high_temp(self) -> None:
        torch.manual_seed(123)
        for _ in range(256):
            mask = torch.zeros((4, ACTION_SPACE_SIZE), dtype=torch.bool)
            for row in range(4):
                legal_idx = torch.randperm(ACTION_SPACE_SIZE)[:3]
                mask[row, legal_idx] = True
            probs = mask.float()
            acts = distill._sample_actions_from_probs(probs, mask, temp=10.0)
            for row in range(4):
                self.assertTrue(bool(mask[row, int(acts[row].item())].item()))

    def test_hinton_policy_kl_scaling_and_zero_at_match(self) -> None:
        mask = torch.zeros((2, ACTION_SPACE_SIZE), dtype=torch.bool)
        mask[:, :5] = True
        t_lp = torch.randn((2, ACTION_SPACE_SIZE))
        s_lp_diff = t_lp + 0.3 * torch.randn_like(t_lp)

        self.assertAlmostEqual(
            float(distill._hinton_policy_kl(t_lp, t_lp, mask, temp=2.0).item()), 0.0, places=5
        )
        kl_t1 = float(distill._hinton_policy_kl(t_lp, s_lp_diff, mask, temp=1.0).item())
        kl_t2 = float(distill._hinton_policy_kl(t_lp, s_lp_diff, mask, temp=2.0).item())
        self.assertGreater(kl_t1, 0.0)
        self.assertGreater(kl_t2, 0.0)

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
            self.assertGreater(summary["transferred_tensors"], 5)

            loaded_summary = json.loads(summary_json.read_text(encoding="utf-8"))
            hist = loaded_summary["history"]
            self.assertEqual(len(hist), 2)
            self.assertLess(hist[1]["epoch_last"]["total"], hist[0]["epoch_first"]["total"])
            self.assertLess(hist[1]["epoch_last"]["kl_pi"], hist[0]["epoch_first"]["kl_pi"])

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
