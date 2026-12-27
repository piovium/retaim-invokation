# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""G2: RL tensor and target label contract tests on live PyBatchEnv rollouts."""

from __future__ import annotations

import pathlib
import unittest

import torch

from retaim_train import _retaim_native as native
from retaim_train.train import alloc_step_host_buf

SCHEMA_VERSION = "v9"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
META_TOML = REPO_ROOT / "decks" / "meta.toml"


class TensorContractsTest(unittest.TestCase):
    def test_pybatchenv_32_steps_and_gae_eor_hl_contracts(self) -> None:
        n = 4
        t_steps = 8
        batch_total = n * t_steps
        n_bins = int(getattr(native, "HL_NUM_BINS", 31))
        env = native.PyBatchEnv(n, 20261227, 0.0, str(META_TOML), 0.0, 0.0, None, 0.0, 1.0)
        buf, ptrs = alloc_step_host_buf(n, is_bf16=False, pin=False)

        h_obs = torch.zeros((t_steps, n, native.ACTOR_OBS_DIM), dtype=torch.float32)
        h_priv = torch.zeros((t_steps, n, native.PRIVILEGED_DIM), dtype=torch.float32)
        h_mask = torch.zeros((t_steps, n, native.ACTION_SPACE_SIZE), dtype=torch.float32)
        h_logp = torch.zeros((t_steps, n), dtype=torch.float32)
        h_val = torch.zeros((t_steps, n), dtype=torch.float32)
        h_pwin = torch.full((t_steps, n), 0.5, dtype=torch.float32)
        h_rew = torch.zeros((t_steps, n), dtype=torch.float32)
        h_done = torch.zeros((t_steps, n), dtype=torch.uint8)
        h_win = torch.full((t_steps, n), 255, dtype=torch.uint8)
        h_actor = torch.zeros((t_steps, n), dtype=torch.uint8)
        h_lm = torch.ones((t_steps, n), dtype=torch.float32)
        h_sp = torch.ones((t_steps, n), dtype=torch.float32)
        h_cur_round = torch.ones((t_steps, n), dtype=torch.uint16)
        h_cur_hp = torch.zeros((t_steps, n), dtype=torch.int16)
        h_cur_alive = torch.full((t_steps, n), 6, dtype=torch.uint8)
        h_fin_hp = torch.zeros((t_steps, n), dtype=torch.int16)
        h_fin_alive = torch.full((t_steps, n), 6, dtype=torch.uint8)

        for t in range(t_steps):
            env.encode_all_into_ptrs(ptrs)
            h_obs[t].copy_(buf["obs"])
            h_priv[t].copy_(buf["priv"])
            h_mask[t].copy_(buf["mask"])
            h_actor[t].copy_(buf["next_actors"].to(torch.uint8))
            if "cur_rounds" in buf:
                h_cur_round[t].copy_(buf["cur_rounds"].to(torch.uint16))
            if "cur_hp_diff" in buf:
                h_cur_hp[t].copy_(buf["cur_hp_diff"].to(torch.int16))
            if "cur_alive" in buf:
                h_cur_alive[t].copy_(buf["cur_alive"].to(torch.uint8))

            self.assertTrue(bool(torch.isfinite(h_obs[t]).all()), f"non-finite obs at step {t}")
            self.assertTrue(bool(torch.isfinite(h_priv[t]).all()), f"non-finite priv at step {t}")
            legal_counts = (h_mask[t] > 0.5).sum(dim=1)
            self.assertTrue(
                bool((legal_counts >= 1).all()),
                f"active state with 0 legal actions at step {t}: {legal_counts.tolist()}",
            )
            # Under v9 schema, `priv[:, 32:]` must remain finite and inside [0, 1].
            priv_tail = h_priv[t, :, 32:]
            self.assertTrue(bool(torch.isfinite(priv_tail).all()), f"non-finite priv[:,32:] at step {t}")
            self.assertTrue(
                bool((priv_tail >= -1e-5).all() and (priv_tail <= 1.0 + 1e-5).all()),
                f"priv[:,32:] out of [0,1] at step {t}: min={priv_tail.min().item()} max={priv_tail.max().item()}",
            )

            acts = torch.zeros((n,), dtype=torch.int32)
            for i in range(n):
                legal = torch.nonzero(buf["mask"][i] > 0.5, as_tuple=False).squeeze(-1)
                acts[i] = legal[0].to(torch.int32)
            pfsp_am = torch.full((n,), -1, dtype=torch.int32)
            env.step_range_into_ptrs_with_argmax(
                0, n, acts.data_ptr(), False, ptrs, pfsp_am.data_ptr(), False
            )
            h_rew[t].copy_(buf["rewards"].to(torch.float32))
            h_done[t].copy_(buf["dones"].to(torch.uint8))
            if "winners" in buf:
                h_win[t].copy_(buf["winners"].to(torch.uint8))
            if "fin_hp_diff" in buf:
                h_fin_hp[t].copy_(buf["fin_hp_diff"].to(torch.int16))
            if "fin_alive" in buf:
                h_fin_alive[t].copy_(buf["fin_alive"].to(torch.uint8))

        env.encode_all_into_ptrs(ptrs)
        next_vals = torch.zeros((n,), dtype=torch.float32)
        next_pwins = torch.full((n,), 0.5, dtype=torch.float32)
        h_boot_actor = buf["next_actors"].to(torch.uint8).contiguous()
        h_boot_round = torch.ones((n,), dtype=torch.uint16)
        h_boot_hp = torch.zeros((n,), dtype=torch.int16)
        h_boot_alive = torch.full((n,), 6, dtype=torch.uint8)

        h_packed_tgt = torch.empty((batch_total, 9), dtype=torch.float32)
        h_hl_tgt = torch.empty((batch_total, n_bins), dtype=torch.float32)
        h_aux_ko = torch.empty((batch_total, 2), dtype=torch.float32)
        h_aux_surv = torch.empty((batch_total, 6), dtype=torch.float32)

        gae_sum = native.compute_gae_eor_hl_targets_ptrs(
            n,
            t_steps,
            0.99,
            0.95,
            1.0,
            h_val.data_ptr(),
            h_pwin.data_ptr(),
            h_logp.data_ptr(),
            h_rew.data_ptr(),
            h_done.data_ptr(),
            h_win.data_ptr(),
            h_actor.data_ptr(),
            h_lm.data_ptr(),
            h_sp.data_ptr(),
            h_cur_round.data_ptr(),
            h_cur_hp.data_ptr(),
            h_cur_alive.data_ptr(),
            h_fin_hp.data_ptr(),
            h_fin_alive.data_ptr(),
            next_vals.data_ptr(),
            next_pwins.data_ptr(),
            h_boot_actor.data_ptr(),
            h_boot_round.data_ptr(),
            h_boot_hp.data_ptr(),
            h_boot_alive.data_ptr(),
            h_packed_tgt.data_ptr(),
            h_hl_tgt.data_ptr(),
            h_aux_ko.data_ptr(),
            h_aux_surv.data_ptr(),
            False,
            0.95,
            0.95,
        )
        self.assertIn("ema_adv_std", gae_sum)
        self.assertTrue(bool(torch.isfinite(h_packed_tgt).all()), "non-finite packed targets")
        self.assertTrue(bool(torch.isfinite(h_hl_tgt).all()), "non-finite hl_tgt")
        self.assertTrue(bool(torch.isfinite(h_aux_ko).all()), "non-finite aux_ko")
        self.assertTrue(bool(torch.isfinite(h_aux_surv).all()), "non-finite aux_surv")
        row_sums = h_hl_tgt.sum(dim=1)
        self.assertTrue(
            bool(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4)),
            f"hl_tgt row sums deviated from 1.0: min={row_sums.min().item()} max={row_sums.max().item()}",
        )

        if SCHEMA_VERSION == "v10":
            # Forward-looking strict v10 contracts (disabled under v9 schema).
            priv_bce = h_priv[:, :, 32:]
            is_binary = (priv_bce == 0.0) | (priv_bce == 1.0)
            self.assertTrue(bool(is_binary.all()), "v10 requires strict {0,1} BCE targets")
            active_bins = (h_hl_tgt.sum(dim=0) > 0.0).float().mean().item()
            self.assertGreaterEqual(active_bins, 0.85, "v10 requires >= 85% active HL bins")

    def test_pybatchenv_v10_schema_strict_binary_contracts(self) -> None:
        n = 4
        t_steps = 8
        batch_total = n * t_steps
        n_bins = int(getattr(native, "HL_NUM_BINS", 31))
        priv_dim = int(native.V10_PRIVILEGED_DIM)
        self.assertEqual(priv_dim, 96)
        env = native.PyBatchEnv(
            n, 20261227, 0.0, str(META_TOML), 0.0, 0.0, None, 0.0, 1.0, int(native.V10_SCHEMA_VERSION)
        )
        self.assertEqual(env.schema_version, 10)
        self.assertEqual(env.priv_dim, 96)
        buf, ptrs = alloc_step_host_buf(n, is_bf16=False, pin=False, priv_dim=priv_dim)

        h_priv = torch.zeros((t_steps, n, priv_dim), dtype=torch.float32)
        h_val = torch.zeros((t_steps, n), dtype=torch.float32)
        h_pwin = torch.full((t_steps, n), 0.5, dtype=torch.float32)
        h_logp = torch.zeros((t_steps, n), dtype=torch.float32)
        h_rew = torch.zeros((t_steps, n), dtype=torch.float32)
        h_done = torch.zeros((t_steps, n), dtype=torch.uint8)
        h_win = torch.full((t_steps, n), 255, dtype=torch.uint8)
        h_actor = torch.zeros((t_steps, n), dtype=torch.uint8)
        h_lm = torch.ones((t_steps, n), dtype=torch.float32)
        h_sp = torch.ones((t_steps, n), dtype=torch.float32)
        h_cur_round = torch.ones((t_steps, n), dtype=torch.uint16)
        h_cur_hp = torch.zeros((t_steps, n), dtype=torch.int16)
        h_cur_alive = torch.full((t_steps, n), 6, dtype=torch.uint8)
        h_fin_hp = torch.zeros((t_steps, n), dtype=torch.int16)
        h_fin_alive = torch.full((t_steps, n), 6, dtype=torch.uint8)

        for t in range(t_steps):
            env.encode_all_into_ptrs(ptrs)
            h_priv[t].copy_(buf["priv"])
            h_actor[t].copy_(buf["next_actors"].to(torch.uint8))
            self.assertTrue(bool(torch.isfinite(buf["obs"]).all()))
            self.assertTrue(bool(torch.isfinite(h_priv[t]).all()))
            priv_tail = h_priv[t, :, 32:]
            is_binary = (priv_tail == 0.0) | (priv_tail == 1.0)
            self.assertTrue(bool(is_binary.all()), f"non-binary v10 priv tail at step {t}")

            acts = torch.zeros((n,), dtype=torch.int32)
            for i in range(n):
                legal = torch.nonzero(buf["mask"][i] > 0.5, as_tuple=False).squeeze(-1)
                acts[i] = legal[0].to(torch.int32)
            env.step_range_into_ptrs(0, n, acts.data_ptr(), False, ptrs)
            h_rew[t].copy_(buf["rewards"].to(torch.float32))
            h_done[t].copy_(buf["dones"].to(torch.uint8))

        env.encode_all_into_ptrs(ptrs)
        next_vals = torch.zeros((n,), dtype=torch.float32)
        next_pwins = torch.full((n,), 0.5, dtype=torch.float32)
        h_boot_actor = buf["next_actors"].to(torch.uint8).contiguous()
        h_boot_round = torch.ones((n,), dtype=torch.uint16)
        h_boot_hp = torch.zeros((n,), dtype=torch.int16)
        h_boot_alive = torch.full((n,), 6, dtype=torch.uint8)
        h_packed_tgt = torch.empty((batch_total, 9), dtype=torch.float32)
        h_hl_tgt = torch.empty((batch_total, n_bins), dtype=torch.float32)
        h_aux_ko = torch.empty((batch_total, 2), dtype=torch.float32)
        h_aux_surv = torch.empty((batch_total, 6), dtype=torch.float32)
        gae_sum = native.compute_gae_eor_hl_targets_ptrs(
            n, t_steps, 0.99, 0.95, 1.0,
            h_val.data_ptr(), h_pwin.data_ptr(), h_logp.data_ptr(), h_rew.data_ptr(),
            h_done.data_ptr(), h_win.data_ptr(), h_actor.data_ptr(), h_lm.data_ptr(), h_sp.data_ptr(),
            h_cur_round.data_ptr(), h_cur_hp.data_ptr(), h_cur_alive.data_ptr(),
            h_fin_hp.data_ptr(), h_fin_alive.data_ptr(),
            next_vals.data_ptr(), next_pwins.data_ptr(),
            h_boot_actor.data_ptr(), h_boot_round.data_ptr(), h_boot_hp.data_ptr(), h_boot_alive.data_ptr(),
            h_packed_tgt.data_ptr(), h_hl_tgt.data_ptr(), h_aux_ko.data_ptr(), h_aux_surv.data_ptr(),
            False, 0.95, 0.95,
        )
        self.assertIn("ema_adv_std", gae_sum)
        self.assertTrue(bool(torch.isfinite(h_hl_tgt).all()))


if __name__ == "__main__":
    unittest.main()
