# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""CPU unit tests for Wave E1 spot resilience & zero-pickle optimizer safetensors."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from retaim_train.sliced_muon import SlicedMuon
from retaim_train.spot_ops import (
    AsyncGenerationCheckpointer,
    SpotPreemptionWatcher,
    load_optimizer_safetensors,
    save_optimizer_safetensors,
)


class SpotOpsTest(unittest.TestCase):
    def test_optimizer_safetensors_roundtrip_adamw_and_sliced_muon(self) -> None:
        torch.manual_seed(7)
        lin1 = nn.Linear(16, 48, bias=False)
        lin2 = nn.Linear(48, 8, bias=True)
        opt_muon = SlicedMuon([{"params": [lin1.weight], "slice_dim0": 3}], lr=1e-2)
        opt_adam = torch.optim.AdamW([lin2.weight, lin2.bias], lr=3e-4, weight_decay=1e-2)

        for _ in range(3):
            x = torch.randn(4, 16)
            loss = lin2(lin1(x)).pow(2).mean()
            opt_muon.zero_grad()
            opt_adam.zero_grad()
            loss.backward()
            opt_muon.step()
            opt_adam.step()

        extra_in = {"ema_w0": lin1.weight.detach().clone()}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "opt.safetensors"
            save_optimizer_safetensors(p, [opt_muon, opt_adam], extra_tensors=extra_in)

            opt_muon_2 = SlicedMuon([{"params": [lin1.weight], "slice_dim0": 3}], lr=1e-2)
            opt_adam_2 = torch.optim.AdamW([lin2.weight, lin2.bias], lr=3e-4, weight_decay=1e-2)
            extras_out = load_optimizer_safetensors(p, [opt_muon_2, opt_adam_2])

            self.assertIn("ema_w0", extras_out)
            self.assertTrue(torch.equal(extras_out["ema_w0"], extra_in["ema_w0"]))
            for orig, restored in [
                (opt_muon.state_dict(), opt_muon_2.state_dict()),
                (opt_adam.state_dict(), opt_adam_2.state_dict()),
            ]:
                self.assertEqual(orig["state"].keys(), restored["state"].keys())
                for pid in orig["state"]:
                    for k, v in orig["state"][pid].items():
                        v2 = restored["state"][pid][k]
                        if isinstance(v, torch.Tensor):
                            self.assertTrue(torch.equal(v.cpu(), v2.cpu()))
                        else:
                            self.assertEqual(v, v2)

    def test_async_generation_checkpointer_atomic_and_prunes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run_gen"
            ckpt = AsyncGenerationCheckpointer(gcs_prefix=None, keep_generations=2)
            try:
                for upd in (10, 20, 30):
                    ckpt.submit_generation(
                        root,
                        upd,
                        lambda d, u=upd: (d / "marker.txt").write_text(str(u), encoding="utf-8"),
                    )
                ckpt.wait()
            finally:
                ckpt.close()

            latest = json.loads((root / "LATEST.json").read_text(encoding="utf-8"))
            self.assertEqual(latest["update"], 30)
            self.assertEqual(latest["dir"], "u000030")
            gen_dirs = sorted(p.name for p in root.iterdir() if p.is_dir())
            self.assertEqual(gen_dirs, ["u000020", "u000030"])

    def test_preemption_watcher_non_gcp_clean_lifecycle(self) -> None:
        w = SpotPreemptionWatcher(poll_interval_s=0.2, enable_gcp_poll=False)
        w.start()
        self.assertFalse(w.should_stop())
        w._trigger("test_reason")
        self.assertTrue(w.should_stop())
        self.assertEqual(w.reason, "test_reason")
        w.close()

    def test_compact_lm_indices_static_shape_and_exact_coverage(self) -> None:
        from retaim_train.train import compact_lm_indices

        # Pure self-play (all lm=1) -> None (no savings)
        self.assertIsNone(compact_lm_indices(torch.ones(64), mb=16))
        # 25% PFSP (50% opp moves -> 12.5% dead, i.e. 8 dead of 64 -> 56 valid -> padded 64 -> None)
        lm = torch.ones(128)
        lm[:24] = 0.0  # 104 valid -> padded to 112 (7*16), saves 1 full minibatch of 16!
        idx = compact_lm_indices(lm, mb=16)
        self.assertIsNotNone(idx)
        assert idx is not None
        self.assertEqual(idx.numel(), 112)
        # Every valid (lm=1) row must appear exactly once, and tail padding has lm=0
        valid_mask = lm.index_select(0, idx)
        self.assertEqual(int((valid_mask > 0.5).sum().item()), 104)
        self.assertEqual(int(torch.unique(idx).numel()), 112)


if __name__ == "__main__":
    unittest.main()
