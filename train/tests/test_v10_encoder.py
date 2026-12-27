# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit and smoke tests for v10-M0.3 opt-in encoder_v10 + PyBatchEnv(schema_version=10)."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from retaim_train import _retaim_native as native
from retaim_train.cuda_arena import (
    load_eval_net,
    measure_on_policy_1ply_markout,
    run_cuda_arena_pool,
)
from retaim_train.model_v9 import (
    RetaimNetV9,
    RetaimNetV9Config,
    _build_bus96_prio_feat,
    export_safetensors_v9,
    load_and_verify_safetensors_v9,
)
from retaim_train.train import TrainConfig, alloc_step_host_buf, preset_config, run_training

REPO_ROOT = Path(__file__).resolve().parents[2]
META_TOML = str(REPO_ROOT / "decks" / "meta.toml")


def _tiny_cfg(schema_version: int) -> RetaimNetV9Config:
    pdim = int(native.V10_PRIVILEGED_DIM) if schema_version == 10 else int(native.PRIVILEGED_DIM)
    return RetaimNetV9Config(
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_mult=2,
        attn_backend="math",
        use_gts_ir_net=False,
        use_block_attnres=False,
        schema_version=schema_version,
        privileged_dim=pdim,
        use_v10_bus_tables=(schema_version == 10),
    )


class TestV10Encoder(unittest.TestCase):
    def test_bus96_prio_feat_v10_matches_rust_bit_exact(self) -> None:
        rust_v10 = torch.tensor(native.bus96_prio_feat_v10(), dtype=torch.float32).view(96, 3)
        py_v10 = _build_bus96_prio_feat(10)
        self.assertTrue(torch.equal(rust_v10, py_v10))
        py_v9 = _build_bus96_prio_feat(9)
        self.assertFalse(torch.equal(py_v10, py_v9))

    def test_v10_export_reload_and_cross_schema_fail_closed(self) -> None:
        torch.manual_seed(7)
        cfg10 = _tiny_cfg(10)
        cfg9 = _tiny_cfg(9)
        m10 = RetaimNetV9(cfg10).eval()
        m9 = RetaimNetV9(cfg9).eval()

        with tempfile.TemporaryDirectory(prefix="retaim_v10_enc_") as td:
            p10 = Path(td) / "v10.safetensors"
            p9 = Path(td) / "v9.safetensors"
            meta10 = export_safetensors_v9(m10, p10, cfg10)
            meta9 = export_safetensors_v9(m9, p9, cfg9)
            self.assertEqual(meta10["schema_version"], "10")
            self.assertEqual(meta10["dims"], str(native.V10_SAFETENSORS_DIMS_STR))
            self.assertNotIn("schema_version", meta9)

            # Matching reload passes.
            load_and_verify_safetensors_v9(p10, cfg10, device="cpu")
            load_and_verify_safetensors_v9(p9, cfg9, device="cpu")

            # Cross-schema reload MUST fail closed in both directions.
            with self.assertRaises(ValueError):
                load_and_verify_safetensors_v9(p10, cfg9, device="cpu")
            with self.assertRaises(ValueError):
                load_and_verify_safetensors_v9(p9, cfg10, device="cpu")

            # load_eval_net auto-detects schema_version=10 and runs cross-schema arena + markout.
            l10, _ = load_eval_net(p10, torch.device("cpu"), attn_backend="math")
            l9, _ = load_eval_net(p9, torch.device("cpu"), attn_backend="math")
            self.assertEqual(l10.cfg.schema_version, 10)  # type: ignore[union-attr]
            self.assertEqual(l9.cfg.schema_version, 9)  # type: ignore[union-attr]

            res = run_cuda_arena_pool(
                l10, l9, torch.device("cpu"), META_TOML, "meta", num_games=4, seed=42, amp_dtype=None, max_steps=64
            )
            self.assertEqual(res.total_games, 4)

            qv = measure_on_policy_1ply_markout(
                l10, torch.device("cpu"), META_TOML, num_roots=4, seed=42, amp_dtype=None, warmup_steps=2, top_k=4
            )
            self.assertIsNotNone(qv)

    def test_v10_train_smoke_with_deferred_mc_and_ppg_anchor(self) -> None:
        with tempfile.TemporaryDirectory(prefix="retaim_v10_p3_smoke_") as td:
            save_p = str(Path(td) / "v10_p3")
            cfg = TrainConfig(
                preset="cpu",
                arch="v9",
                schema_version=10,
                use_v10_bus_tables=True,
                num_envs=8,
                rollout_steps=8,
                total_updates=1,
                minibatch_size=16,
                grad_accum=1,
                ppo_epochs=1,
                ppg_every=1,
                ppg_deferred_anchor=True,
                deferred_mc_value=True,
                lr=3e-4,
                d_model=64,
                n_heads=4,
                n_layers=2,
                attn_backend="math",
                compile_mode="none",
                optimizer="sliced-soap",
                soap_freq=20,
                use_gts_ir_net=False,
                use_block_attnres=False,
                decks_path=META_TOML,
                save_path=save_p,
                save_every=1,
                eval_every=0,
                pfsp_pool_size=0,
                seed=23,
            )
            run_training(cfg)
            self.assertTrue(Path(f"{save_p}.safetensors").exists())

    def test_blackwell_v10_p3_fast_exact_1factor_delta(self) -> None:
        a = asdict(preset_config("blackwell-v10-fast"))
        b = asdict(preset_config("blackwell-v10-p3-fast"))
        diff = {k for k in a if a[k] != b[k]}
        self.assertEqual(diff, {"preset", "save_path", "schema_version", "use_v10_bus_tables"})
        self.assertEqual(b["schema_version"], 10)
        self.assertTrue(b["use_v10_bus_tables"])

    def test_step_buf_ptrs_priv_dim_mismatch_fails_closed(self) -> None:
        env10 = native.PyBatchEnv(4, 202612, 0.0, META_TOML, 0.0, 0.0, None, 0.0, 1.0, 10)
        _buf64, ptrs64 = alloc_step_host_buf(4, is_bf16=False, pin=False, priv_dim=64)
        self.assertEqual(ptrs64.priv_dim, 64)
        with self.assertRaises(ValueError):
            env10.encode_all_into_ptrs(ptrs64)

        _buf96, ptrs96 = alloc_step_host_buf(4, is_bf16=False, pin=False, priv_dim=96)
        self.assertEqual(ptrs96.priv_dim, 96)
        env10.encode_all_into_ptrs(ptrs96)

    def test_frozen_opp_cross_schema_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="retaim_v10_fopp_") as td:
            v9_path = Path(td) / "v9_opp.safetensors"
            cfg9 = _tiny_cfg(9)
            m9 = RetaimNetV9(cfg9).eval()
            export_safetensors_v9(m9, v9_path, cfg9)
            cfg = TrainConfig(
                preset="cpu",
                arch="v9",
                schema_version=10,
                use_v10_bus_tables=True,
                frozen_opp_path=str(v9_path),
                num_envs=4,
                rollout_steps=4,
                total_updates=1,
                minibatch_size=8,
                d_model=64,
                n_heads=4,
                n_layers=2,
                attn_backend="math",
                compile_mode="none",
                use_gts_ir_net=False,
                use_block_attnres=False,
                decks_path=META_TOML,
                save_path=str(Path(td) / "out"),
                eval_every=0,
                pfsp_pool_size=0,
            )
            with self.assertRaises(ValueError):
                run_training(cfg)


if __name__ == "__main__":
    unittest.main()
