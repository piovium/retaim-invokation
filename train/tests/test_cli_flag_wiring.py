# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Static and config regression tests verifying CLI flag wiring and CRN invariants."""

from __future__ import annotations

import unittest
from pathlib import Path

from retaim_train.model_v9 import layer_schedule_v9
from retaim_train.train import TrainConfig, _build_net_cfg, preset_config, validate_train_cfg

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PY = REPO_ROOT / "train" / "retaim_train" / "train.py"

KNOWN_PRESETS = (
    "cpu",
    "l4",
    "blackwell",
    "blackwell-v9-fast",
    "blackwell-v9-base",
    "blackwell-v9-deep",
    "blackwell-v10-fast",
    "blackwell-v10-base",
    "blackwell-v10-deep",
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
        self.assertIn('effective_ppo_id_dropout = 0.0 if cfg.arch in ("v9", "v12") else cfg.id_dropout', src)
        self.assertNotIn('has_id_dropout=(cfg.id_dropout > 0.0)', src)

    def test_health_gate_r3p_brier_consec_fails_persisted(self) -> None:
        src = TRAIN_PY.read_text(encoding="utf-8")
        self.assertIn('"r3p_brier_consec_fails": health_gate.r3p_brier_consec_fails', src)
        self.assertIn('hg_st.get("r3p_brier_consec_fails", 0)', src)
        self.assertIn("r3p_brier_consec_fails=restored_r3p_brier_consec_fails", src)

    def test_forge_ultimate_emits_valid_train_flags(self) -> None:
        forge_src = (REPO_ROOT / "train" / "scripts" / "forge_ultimate.py").read_text(encoding="utf-8")
        self.assertNotIn('"--gts-ir-net"', forge_src)
        self.assertIn('"--use-gts-ir-net"', forge_src)
        train_src = TRAIN_PY.read_text(encoding="utf-8")
        # BooleanOptionalAction flags define `--<name>` and auto-generate `--no-<name>`.
        for flag in (
            "--use-gts-ir-net",
            "--block-attnres",
            "--isotropic-96",
            "--peri-ln",
            "--sheaf-equip",
            "--full-bus96",
            "--r0-deck-compiler",
            "--adt-modes",
            "--simple-deck-pool",
            "--max-precond-dim",
            "--gpu-deferred-mc",
            "--def-mc-max-pending",
            "--compile-mode",
            "--active-pfsp-opps",
            "--select-ent-floor",
            "--select-ent-target-ratio",
            "--deck-temp-alpha",
            "--min-char-card-floor",
            "--cross-slice-sharp-prob",
        ):
            self.assertIn(f'"{flag}"', train_src, f"missing CLI flag {flag} in train.py")

    def test_v12_probe_flags_validate_via_train_cfg(self) -> None:
        # Defaults match baseline bit-for-bit and pass validation
        validate_train_cfg(TrainConfig())
        # Valid non-default values pass
        validate_train_cfg(
            TrainConfig(
                active_pfsp_opps=4,
                select_ent_floor=0.02,
                select_ent_target_ratio=0.5,
                deck_temp_alpha=0.7,
                min_char_card_floor=True,
                cross_slice_sharp_prob=0.15,
            )
        )
        # Out-of-range values fail closed via V12ProbeConfig.validate()
        with self.assertRaisesRegex(ValueError, "active_opps"):
            validate_train_cfg(TrainConfig(active_pfsp_opps=5))
        with self.assertRaisesRegex(ValueError, "select_ent_floor"):
            validate_train_cfg(TrainConfig(select_ent_floor=-0.01))
        with self.assertRaisesRegex(ValueError, "select_ent_target_ratio"):
            validate_train_cfg(TrainConfig(select_ent_target_ratio=1.5))
        with self.assertRaisesRegex(ValueError, "deck_temp_alpha"):
            validate_train_cfg(TrainConfig(deck_temp_alpha=-0.1))
        with self.assertRaisesRegex(ValueError, "cross_slice_sharp_prob"):
            validate_train_cfg(TrainConfig(cross_slice_sharp_prob=1.2))

    def test_zero_sync_skip_includes_sliced_muon(self) -> None:
        train_src = TRAIN_PY.read_text(encoding="utf-8")
        self.assertIn('cfg.optimizer in ("adamw", "sliced-soap", "sliced-muon")', train_src)

    def test_v9_deep_l10_schedule_explicit(self) -> None:
        sched = [layer_schedule_v9(i, 10) for i in range(10)]
        self.assertEqual(len(sched), 10)
        self.assertEqual(sched[0], (True, True))
        self.assertEqual(sched[-1], (False, True))
        self.assertEqual(sum(1 for c, _ in sched if c), 3)
        self.assertEqual(sum(1 for _, s in sched if s), 5)


if __name__ == "__main__":
    unittest.main()
