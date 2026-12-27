# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for `scripts/distill_v9_fastleaf.py` (B1 transfer & CPU smoke)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch

from retaim_train.cuda_arena import load_eval_net
from retaim_train.model_v9 import (
    RetaimNetV9,
    RetaimNetV9Config,
    export_safetensors_v9,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
META_TOML = str(REPO_ROOT / "decks" / "meta.toml")
SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "distill_v9_fastleaf.py"


def _load_distill_mod():
    spec = importlib.util.spec_from_file_location("distill_v9_fastleaf", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestDistillV9FastLeaf(unittest.TestCase):
    def test_b1_baked_id_emb_inversion_prevents_double_soft_cap(self) -> None:
        mod = _load_distill_mod()
        torch.manual_seed(3)
        t_cfg = RetaimNetV9Config.v9_base(
            d_model=128,
            n_heads=4,
            n_layers=2,
            attn_backend="math",
            use_gts_ir_net=False,
            use_block_attnres=False,
            id_soft_cap_radius=1.5,
        )
        s_cfg = RetaimNetV9Config.v9_base(
            d_model=64,
            n_heads=2,
            n_layers=2,
            attn_backend="math",
            use_gts_ir_net=False,
            use_block_attnres=False,
            use_r0_deck_compiler=False,
            id_soft_cap_radius=1.5,
        )
        teacher = RetaimNetV9(t_cfg).eval()
        student = RetaimNetV9(s_cfg).eval()
        # Simulate exporting teacher with `id_emb_baked=True`
        with tempfile.TemporaryDirectory(prefix="retaim_fl_b1_") as td:
            tp = Path(td) / "t.safetensors"
            export_safetensors_v9(teacher, tp, t_cfg, bake_serving=True)
            t_baked, _ = load_eval_net(tp, torch.device("cpu"), attn_backend="math")
            assert isinstance(t_baked, RetaimNetV9)
            self.assertTrue(t_baked._id_emb_baked)

            keys = mod.transfer_shared_teacher_weights_v9(student, t_baked, teacher_id_emb_baked=True)
            self.assertIn("id_emb.weight", keys)
            self.assertIn("equip_slot_emb.weight", keys)
            self.assertFalse(any(k.startswith("r0_compiler.") for k in keys))

            ids = torch.tensor([[1, 10, 200, 1600, 0]], dtype=torch.long)
            e_t = t_baked._embed_ids(ids, torch.float32)
            e_s = student._embed_ids(ids, torch.float32)
            self.assertTrue(
                torch.allclose(e_t, e_s, atol=1e-4),
                f"double radial_soft_cap mismatch: max_diff={(e_t - e_s).abs().max().item()}",
            )

    def test_b1_partial_r0_transfer_skips_dout_projections(self) -> None:
        mod = _load_distill_mod()
        torch.manual_seed(5)
        t_cfg = RetaimNetV9Config.v9_base(
            d_model=192,
            n_heads=3,
            n_layers=2,
            r0_d_model=64,
            r0_n_heads=2,
            r0_n_layers=1,
            attn_backend="math",
            use_gts_ir_net=False,
            use_block_attnres=False,
            use_r0_deck_compiler=True,
        )
        s_cfg = RetaimNetV9Config.v9_base(
            d_model=128,
            n_heads=2,
            n_layers=2,
            r0_d_model=64,
            r0_n_heads=2,
            r0_n_layers=1,
            attn_backend="math",
            use_gts_ir_net=False,
            use_block_attnres=False,
            use_r0_deck_compiler=True,
        )
        teacher = RetaimNetV9(t_cfg).eval()
        student = RetaimNetV9(s_cfg).eval()
        keys = mod.transfer_shared_teacher_weights_v9(student, teacher, teacher_id_emb_baked=False)
        self.assertTrue(any(k.startswith("r0_compiler.char_compiler.") for k in keys))
        self.assertTrue(any(k.startswith("r0_compiler.deck_in_proj") for k in keys))
        for bad in ("out_char_proj", "out_matchup_proj", "deck_out_proj", "deck_matchup_proj", "speed_proj"):
            self.assertFalse(any(bad in k for k in keys), f"should not copy {bad}")

    def test_smoke_distill_v9_fastleaf_exports_and_reloads(self) -> None:
        mod = _load_distill_mod()
        with tempfile.TemporaryDirectory(prefix="retaim_fl_smoke_") as td:
            out_stem = str(Path(td) / "fastleaf")
            cfg = mod.DistillV9Config(
                out=out_stem,
                decks=META_TOML,
                smoke=True,
                use_r0_deck_compiler=False,
            )
            ema_path = mod.run_distill(cfg)
            self.assertTrue(ema_path.exists())
            reloaded, _ = load_eval_net(ema_path, torch.device("cpu"), attn_backend="math")
            self.assertIsInstance(reloaded, RetaimNetV9)
            self.assertFalse(reloaded.cfg.use_r0_deck_compiler)  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
