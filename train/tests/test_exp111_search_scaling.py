# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit & integration tests for `paired_deck_eval` v11 kwargs and `exp111_search_scaling.py`."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

import torch

from retaim_train import _retaim_native as native

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import exp111_search_scaling as exp111


def _load_meta_codes(n: int = 2) -> list[str]:
    meta_path = Path(__file__).resolve().parents[2] / "decks" / "meta.toml"
    raw = tomllib.loads(meta_path.read_text(encoding="utf-8"))
    return [d["share_code"] for d in raw["deck"][:n]]


def _uniform_root(bufs: dict[str, torch.Tensor]):
    def _fn(bsz: int) -> None:
        m = bufs["in_mask"][:bsz]
        logits = torch.where(m > 0.5, torch.zeros_like(m), torch.full_like(m, -1e9))
        out = bufs["out_root"][:bsz]
        out.zero_()
        out[:, : native.ACTION_SPACE_SIZE] = torch.log_softmax(logits, dim=-1)

    return _fn


def _uniform_leaves(bufs: dict[str, torch.Tensor]):
    def _fn(bsz: int) -> None:
        m = bufs["in_mask"][:bsz]
        logits = torch.where(m > 0.5, torch.zeros_like(m), torch.full_like(m, -1e9))
        out = bufs["out_leaves"][:bsz]
        out.zero_()
        out[:, : native.ACTION_SPACE_SIZE] = torch.log_softmax(logits, dim=-1)

    return _fn


class _StubNet(torch.nn.Module):
    """Deterministic stub returning fixed `(lp, val, bel)` distinct per instance."""

    def __init__(self, prefer_action: int, val_scalar: float, bel_scalar: float) -> None:
        super().__init__()
        self.prefer_action = prefer_action
        self.val_scalar = val_scalar
        self.bel_scalar = bel_scalar

    def forward_search_with_belief(
        self,
        obs: torch.Tensor,
        tok: torch.Tensor,
        eq: torch.Tensor,
        msk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = obs.shape[0]
        logits = torch.where(msk > 0.5, torch.zeros_like(msk), torch.full_like(msk, -1e9))
        if 0 <= self.prefer_action < msk.shape[1]:
            logits[:, self.prefer_action] = logits[:, self.prefer_action] + 5.0
        lp = torch.log_softmax(logits, dim=-1)
        val = torch.full((bsz,), self.val_scalar, dtype=torch.float32)
        bel_dim = int(native.ROOT_BELIEF_STRIDE) - int(native.ACTION_SPACE_SIZE) - 1
        bel = torch.full((bsz, bel_dim), self.bel_scalar, dtype=torch.float32)
        return lp, val, bel

    def forward_search(
        self,
        obs: torch.Tensor,
        tok: torch.Tensor,
        eq: torch.Tensor,
        msk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lp, val, _ = self.forward_search_with_belief(obs, tok, eq, msk)
        return lp, val


class TestExp111SearchScaling(unittest.TestCase):
    def test_parse_pool_and_budget_specs(self) -> None:
        lbl, path, dice = exp111.parse_pool_spec("live_meta:6d")
        self.assertEqual(lbl, "live_meta:6d")
        self.assertTrue(path.is_file())
        self.assertEqual(dice, 6)
        for bad in ("meta:0d", "meta:17d", "meta:bad", "meta:⁶d", "nonexistent_pool"):
            with self.assertRaises(ValueError):
                exp111.parse_pool_spec(bad)

        self.assertEqual(exp111.parse_budget_token("0"), ("0", 1, 0, 0))
        self.assertEqual(exp111.parse_budget_token("16x8"), ("16x8", 16, 8, 128))
        for bad in ("0x4", "4x0", "-1x2", "abc", "⁴x²"):
            with self.assertRaises(ValueError):
                exp111.parse_budget_token(bad)

    def test_build_deck_pairs_shuffle_and_edge_cases(self) -> None:
        codes = [f"d{i}" for i in range(10)]
        a1, b1 = exp111.build_deck_pairs(codes, 6, seed=42)
        a2, b2 = exp111.build_deck_pairs(codes, 6, seed=42)
        self.assertEqual((a1, b1), (a2, b2))
        self.assertTrue(all(x != y for x, y in zip(a1, b1)))
        self.assertNotEqual(a1, codes[:6])

        sa, sb = exp111.build_deck_pairs(["only"], 4, seed=7)
        self.assertEqual(sa, ["only"] * 4)
        self.assertEqual(sb, ["only"] * 4)

        ma, mb = exp111.build_deck_pairs(["x", "y", "z"], 8, seed=9)
        self.assertEqual(len(ma), 8)
        self.assertTrue(all(x != y for x, y in zip(ma, mb)))

    def test_summarize_paired_result_small_sample_and_student_t(self) -> None:
        # 4W-0L-0D with 2 pairs => var=0, exact two-sided sign test p = 2 * 0.5^2 = 0.5.
        r_sat = exp111.summarize_paired_result(
            {
                "pair_scores_a": [1.0, 1.0],
                "a_wins": 4,
                "b_wins": 0,
                "draws": 0,
                "a_s0_wins": 2,
                "a_s1_wins": 2,
                "mean_round": 4.0,
                "root_eval_calls": 1,
                "leaf_eval_calls": 0,
                "root_eval_items": 1,
                "leaf_eval_items": 0,
                "elapsed_ms": 1.0,
            }
        )
        self.assertAlmostEqual(r_sat["p_value"], 0.5, places=12)
        self.assertEqual(r_sat["p_method"], "exact_sign")

        # All draws => p = 1.0.
        r_draw = exp111.summarize_paired_result(
            {
                "pair_scores_a": [0.5, 0.5, 0.5],
                "a_wins": 0,
                "b_wins": 0,
                "draws": 6,
                "a_s0_wins": 0,
                "a_s1_wins": 0,
                "mean_round": 10.0,
                "root_eval_calls": 1,
                "leaf_eval_calls": 0,
                "root_eval_items": 1,
                "leaf_eval_items": 0,
                "elapsed_ms": 1.0,
            }
        )
        self.assertAlmostEqual(r_draw["p_value"], 1.0, places=12)

        # Exact closed-form checks for Student's t: df=1 (Cauchy) and df=2.
        self.assertAlmostEqual(exp111._student_t_two_sided_p(1.0, 1), 0.5, places=9)
        self.assertAlmostEqual(
            exp111._student_t_two_sided_p(1.0, 2),
            1.0 - 1.0 / math.sqrt(3.0),
            places=9,
        )

    def test_weighted_elo_log_slope_excludes_saturated_and_fits_linear(self) -> None:
        pts = [
            (0, 0.0, -20.0, 20.0, 0.50),
            (3, 40.0, 20.0, 60.0, 0.56),
            (7, 60.0, 40.0, 80.0, 0.59),
            (15, 1600.0, 1600.0, 1600.0, 1.00),  # saturated, must be excluded
        ]
        fit = exp111.weighted_elo_log_slope(pts)
        self.assertEqual(fit["n_points"], 3)
        self.assertEqual(fit["n_excluded_saturated"], 1)
        self.assertAlmostEqual(fit["slope"], 20.0, places=6)
        self.assertAlmostEqual(fit["intercept"], 0.0, places=6)
        self.assertAlmostEqual(fit["r2"], 1.0, places=6)
        self.assertGreater(fit["se"], 0.0)
        self.assertIn("crn_note", fit)

        fit_few = exp111.weighted_elo_log_slope([(0, 1600.0, 1600.0, 1600.0, 1.0)])
        self.assertIsNone(fit_few["slope"])
        self.assertEqual(fit_few["n_excluded_saturated"], 1)

    def test_paired_deck_eval_validation_and_boundaries(self) -> None:
        codes = _load_meta_codes(2)
        bufs, ptrs = exp111._alloc_search_io(64)
        rf, lf = _uniform_root(bufs), _uniform_leaves(bufs)

        for bad in (0, 17):
            with self.assertRaises(ValueError):
                native.PyBatchBlindSearch.paired_deck_eval(
                    [codes[0]],
                    [codes[1]],
                    rf,
                    lf,
                    ptrs,
                    seed=7,
                    num_worlds=1,
                    sims_per_world=2,
                    num_workers=2,
                    roll_dice_count=bad,
                )

        # num_worlds=0 rejected when sims > 0.
        with self.assertRaises(ValueError):
            native.PyBatchBlindSearch.paired_deck_eval(
                [codes[0]],
                [codes[1]],
                rf,
                lf,
                ptrs,
                seed=7,
                num_worlds=0,
                sims_per_world=2,
                num_workers=2,
            )
        with self.assertRaises(ValueError):
            native.PyBatchBlindSearch.paired_deck_eval(
                [codes[0]],
                [codes[1]],
                rf,
                lf,
                ptrs,
                seed=7,
                num_worlds=1,
                sims_per_world=2,
                num_worlds_b=0,
                sims_per_world_b=2,
                num_workers=2,
            )

        # Mismatched eval_root_b_fn / eval_leaves_b_fn rejected.
        with self.assertRaises(ValueError):
            native.PyBatchBlindSearch.paired_deck_eval(
                [codes[0]],
                [codes[1]],
                rf,
                lf,
                ptrs,
                seed=7,
                num_worlds=1,
                sims_per_world=2,
                num_workers=2,
                eval_root_b_fn=rf,
            )

        # Boundary roll_dice_count in {1, 16} + disable_def_guard=True accepted.
        for dice in (1, 16):
            r = native.PyBatchBlindSearch.paired_deck_eval(
                [codes[0]],
                [codes[1]],
                rf,
                lf,
                ptrs,
                seed=11,
                num_worlds=1,
                sims_per_world=2,
                max_lethal_depth=0,
                disable_def_guard=True,
                num_workers=2,
                roll_dice_count=dice,
                probe_voi=False,
            )
            self.assertEqual(r["a_wins"] + r["b_wins"] + r["draws"], 2)

    def test_roll_dice_6_and_probe_voi_false_observed_at_root(self) -> None:
        codes = _load_meta_codes(2)
        bufs, ptrs = exp111._alloc_search_io(64)
        seen_dice_ratio: list[float] = []

        def _capture_root(bsz: int) -> None:
            seen_dice_ratio.extend(bufs["in_obs"][:bsz, 16].tolist())
            _uniform_root(bufs)(bsz)

        res = native.PyBatchBlindSearch.paired_deck_eval(
            [codes[0]],
            [codes[1]],
            _capture_root,
            _uniform_leaves(bufs),
            ptrs,
            seed=19,
            num_worlds=2,
            sims_per_world=2,
            max_considered_actions=6,
            max_lethal_depth=0,
            disable_def_guard=True,
            num_workers=2,
            roll_dice_count=6,
            probe_voi=False,
        )
        self.assertEqual(res["a_wins"] + res["b_wins"] + res["draws"], 2)
        self.assertGreater(len(seen_dice_ratio), 0)
        self.assertIn(round(6.0 / 16.0, 5), {round(x, 5) for x in seen_dice_ratio})

    def test_zero_sims_greedy_and_asymmetric_b(self) -> None:
        codes = _load_meta_codes(2)
        bufs, ptrs = exp111._alloc_search_io(64)

        r_both0 = native.PyBatchBlindSearch.paired_deck_eval(
            [codes[0]],
            [codes[1]],
            _uniform_root(bufs),
            _uniform_leaves(bufs),
            ptrs,
            seed=31,
            num_worlds=1,
            sims_per_world=0,
            max_lethal_depth=0,
            disable_def_guard=True,
            num_workers=2,
            probe_voi=False,
        )
        self.assertEqual(r_both0["a_wins"] + r_both0["b_wins"] + r_both0["draws"], 2)
        self.assertGreater(r_both0["root_eval_calls"], 0)
        self.assertEqual(r_both0["leaf_eval_calls"], 0)

        r_asym = native.PyBatchBlindSearch.paired_deck_eval(
            [codes[0]],
            [codes[1]],
            _uniform_root(bufs),
            _uniform_leaves(bufs),
            ptrs,
            seed=31,
            num_worlds=2,
            sims_per_world=2,
            num_worlds_b=1,
            sims_per_world_b=0,
            max_considered_actions=6,
            max_lethal_depth=0,
            disable_def_guard=True,
            num_workers=2,
            probe_voi=False,
        )
        self.assertEqual(r_asym["a_wins"] + r_asym["b_wins"] + r_asym["draws"], 2)
        self.assertGreater(r_asym["root_eval_calls"], 0)
        self.assertGreater(r_asym["leaf_eval_calls"], 0)

    def test_mixed_callbacks_route_policy_and_value_independently(self) -> None:
        bufs, _ = exp111._alloc_search_io(8)
        bsz = 4
        bufs["in_mask"][:bsz, :10] = 1.0
        pi_net = _StubNet(prefer_action=3, val_scalar=-0.75, bel_scalar=0.11)
        val_net = _StubNet(prefer_action=7, val_scalar=0.625, bel_scalar=0.88)

        r_mix, l_mix = exp111.make_mixed_callbacks(pi_net, val_net, torch.device("cpu"), bufs)
        r_mix(bsz)
        l_mix(bsz)

        act_dim = int(native.ACTION_SPACE_SIZE)
        bel_dim = int(native.ROOT_BELIEF_STRIDE) - act_dim - 1
        out_r = bufs["out_root"][:bsz]
        out_l = bufs["out_leaves"][:bsz]
        self.assertEqual(out_r[:, :act_dim].argmax(dim=-1).tolist(), [3] * bsz)
        self.assertEqual(out_l[:, :act_dim].argmax(dim=-1).tolist(), [3] * bsz)
        self.assertTrue(torch.allclose(out_r[:, act_dim], torch.full((bsz,), 0.625)))
        self.assertTrue(torch.allclose(out_l[:, act_dim], torch.full((bsz,), 0.625)))
        self.assertTrue(torch.allclose(out_r[:, act_dim + 1 :], torch.full((bsz, bel_dim), 0.88)))

    def test_value_swap_budget_zero_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-zero"):
            exp111.main(["--smoke", "--value-swap", "--value-swap-budget", "0"])

    def test_schema_version_10_rejected(self) -> None:
        from unittest.mock import patch

        stub = _StubNet(0, 0.0, 0.0)
        with (
            patch.object(exp111, "_net_schema_version", return_value=10),
            self.assertRaisesRegex(ValueError, "schema_version==9 only"),
        ):
            exp111.run_diag_roots(
                stub,
                stub,
                torch.device("cpu"),
                exp111.DECK_POOLS["meta"],
                8,
                num_roots=8,
            )

    def test_smoke_cli_end_to_end_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "exp111_smoke.json"
            rc = exp111.main(["--smoke", "--out", str(out_path)])
            self.assertEqual(rc, 0)
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(data["max_lethal_depth"], 0)
            self.assertTrue(data["disable_def_guard"])
            for pool_label in ("meta", "meta:6d"):
                self.assertIn("0", data["grid"][pool_label])
                self.assertIn("2x2", data["grid"][pool_label])
                slope_info = data["slopes"][pool_label]
                self.assertIn("n_excluded_saturated", slope_info)
                slope = slope_info["slope"]
                self.assertTrue(slope is None or math.isfinite(slope))
                self.assertIn("2x2", data["self_recovery"][pool_label]["a"])
                self.assertIn("2x2", data["self_recovery"][pool_label]["b"])
                self.assertEqual(data["value_swap"][pool_label]["budget"], "2x2")
                self.assertEqual(
                    data["value_swap"][pool_label]["comparison"],
                    "A_pi+B_{v,bel} vs B_pi+A_{v,bel}",
                )
                diag = data["diag_roots"][pool_label]
                self.assertEqual(diag["rollout_mode"], "greedy_s0_paired_eval")
                self.assertIn("trunc_games", diag)
                self.assertGreater(diag["n_roots"], 0)


if __name__ == "__main__":
    unittest.main()
