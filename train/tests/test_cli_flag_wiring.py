# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Static and config regression tests verifying CLI flag wiring and CRN invariants."""

from __future__ import annotations

import unittest
from pathlib import Path

from retaim_train.train import _build_net_cfg, preset_config

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PY = REPO_ROOT / "train" / "retaim_train" / "train.py"

KNOWN_PRESETS = (
    "cpu",
    "l4",
    "blackwell",
    "blackwell-v9-fast",
    "blackwell-v9-base",
    "blackwell-v9-deep",
    "blackwell-v11-deep",
)


class TestCliFlagWiring(unittest.TestCase):
    def test_all_core_presets_build_net_cfg_cleanly(self) -> None:
        for preset in KNOWN_PRESETS:
            cfg = preset_config(preset)
            net_cfg = _build_net_cfg(cfg)
            self.assertEqual(net_cfg.d_model, cfg.d_model, f"preset={preset}")
            self.assertEqual(net_cfg.n_layers, cfg.n_layers, f"preset={preset}")

    def test_champ_arena_uses_fixed_crn_seed(self) -> None:
        src = TRAIN_PY.read_text(encoding="utf-8")
        idx = src.index("run_cuda_arena_pool(")
        block = src[idx : idx + 500]
        self.assertIn("seed=cfg.seed,", block)
        self.assertNotIn("seed=cfg.seed + done_upd", block)

    def test_id_dropout_cannot_weaken_v9_health_gate(self) -> None:
        src = TRAIN_PY.read_text(encoding="utf-8")
        self.assertIn('effective_ppo_id_dropout = 0.0 if cfg.arch == "v9" else cfg.id_dropout', src)
        self.assertNotIn('has_id_dropout=(cfg.id_dropout > 0.0)', src)


if __name__ == "__main__":
    unittest.main()
