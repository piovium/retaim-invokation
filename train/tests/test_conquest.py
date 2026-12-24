# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for Phase C1 `scripts/conquest.py` (Bo3 & Bo5 exact DP, Nash, `--advise`)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import conquest as cq
import probe_conquest_nash as pcn


def _random_antisym_matrix(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.15, 0.85, size=(n, n))
    w = 0.5 * (raw + (1.0 - raw.T))
    np.fill_diagonal(w, 0.5)
    return w


class TestConquestSolver(unittest.TestCase):
    def test_bo3_matches_probe_conquest_nash_exact(self) -> None:
        w = _random_antisym_matrix(6, seed=11)
        dp = cq.ConquestDpSolver(w, mw_iters=2000)
        pairs = [(0, 1), (1, 2), (2, 4), (3, 5)]
        for a in pairs:
            for b in pairs:
                v_new, pa, pb = dp.solve(a, b)
                v_ref = pcn.conquest_2v2_value(w, a, b)
                self.assertAlmostEqual(v_new, v_ref, places=9)
                self.assertAlmostEqual(float(pa.sum()), 1.0, places=9)
                self.assertAlmostEqual(float(pb.sum()), 1.0, places=9)

    def test_antisymmetry_bo3_and_bo5(self) -> None:
        w = _random_antisym_matrix(8, seed=23)
        dp = cq.ConquestDpSolver(w, mw_iters=3000)
        # Bo3 2v2 & Ban-1 3v3
        v_ab, _, _ = dp.solve((0, 2), (3, 5))
        v_ba, _, _ = dp.solve((3, 5), (0, 2))
        self.assertAlmostEqual(v_ab + v_ba, 1.0, places=6)

        v_ab3, _, _ = cq.ban1_conquest_value(w, (0, 1, 2), (3, 4, 5), solver=dp, mw_iters=3000)
        v_ba3, _, _ = cq.ban1_conquest_value(w, (3, 4, 5), (0, 1, 2), solver=dp, mw_iters=3000)
        self.assertAlmostEqual(v_ab3 + v_ba3, 1.0, places=3)

        # Bo5 3v3 & Ban-1 4v4
        v_ab_3, _, _ = dp.solve((0, 1, 2), (3, 4, 5))
        v_ba_3, _, _ = dp.solve((3, 4, 5), (0, 1, 2))
        self.assertAlmostEqual(v_ab_3 + v_ba_3, 1.0, places=3)

        v_ab4, _, _ = cq.ban1_conquest_value(w, (0, 1, 2, 6), (3, 4, 5, 7), solver=dp, mw_iters=3000)
        v_ba4, _, _ = cq.ban1_conquest_value(w, (3, 4, 5, 7), (0, 1, 2, 6), solver=dp, mw_iters=3000)
        self.assertAlmostEqual(v_ab4 + v_ba4, 1.0, places=3)

    def test_no_shared_chars_filter(self) -> None:
        decks = [
            {"name": "Furina-A-B (x)"},
            {"name": "Furina-C-D (y)"},
            {"name": "E-F-G (z)"},
            {"name": "H-I-J (w)"},
            {"name": "K-L-M (u)"},
        ]
        all_lu = cq.enumerate_lineups(decks, 3, no_shared_chars=False)
        filt_lu = cq.enumerate_lineups(decks, 3, no_shared_chars=True)
        self.assertEqual(len(all_lu), 10)
        for lu in filt_lu:
            self.assertFalse({0, 1}.issubset(set(lu)), f"shared Furina leaked in {lu}")
        self.assertEqual(len(filt_lu), 7)

    def test_advise_cli_returns_optimal_ban_on_dominant_deck(self) -> None:
        # Deck 3 crushes decks 0, 1, 2; decks 4 and 5 are strictly weak against 0, 1, 2.
        w = np.full((6, 6), 0.5, dtype=np.float64)
        for i in (0, 1, 2):
            w[i, 3] = 0.05
            w[3, i] = 0.95
            w[i, 4] = 0.70
            w[4, i] = 0.30
            w[i, 5] = 0.70
            w[5, i] = 0.30
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            decks_toml = tmp_p / "decks.toml"
            decks_toml.write_text(
                "\n".join(f'[[deck]]\nname = "A{i}-B{i}-C{i} (d{i})"\n' for i in range(6)),
                encoding="utf-8",
            )
            mat_json = tmp_p / "mat.json"
            mat_json.write_text(json.dumps({"w_mat": w.tolist()}), encoding="utf-8")
            script = Path(__file__).resolve().parent.parent / "scripts" / "conquest.py"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--decks",
                    str(decks_toml),
                    "--matrix-in",
                    str(mat_json),
                    "--advise",
                    "--our-lineup",
                    "0,1,2",
                    "--opp-lineup",
                    "3,4,5",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            out = json.loads(proc.stdout)
            ban_by_idx = {e["idx"]: e["prob"] for e in out["our_ban"]}
            self.assertGreater(ban_by_idx[3], 0.95, f"must ban dominant deck 3: {ban_by_idx}")
            self.assertGreater(out["win_prob"], 0.75)

    def test_extract_deck_chars_real_share_codes_live_meta_and_community(self) -> None:
        root = Path(__file__).resolve().parent.parent.parent
        for pool in ("live_meta.toml", "community.toml", "meta.toml"):
            decks = cq.load_decks(root / "decks" / pool)
            for d in decks[:30]:
                chars = cq.extract_deck_chars(d, strict=True)
                self.assertEqual(len(chars), 3, f"{pool}: {d['name']} -> {chars}")
                self.assertEqual(len(set(chars)), 3, f"duplicate chars in {pool}: {d['name']} -> {chars}")
        # Verify community decks sharing Columbina are correctly rejected under --no-shared-chars.
        comm = cq.load_decks(root / "decks" / "community.toml")
        char_sets = [frozenset(cq.extract_deck_chars(d, strict=True)) for d in comm]
        # Find two decks that share at least one character OID.
        found_pair = None
        for i in range(min(40, len(comm))):
            for j in range(i + 1, min(40, len(comm))):
                if char_sets[i] & char_sets[j]:
                    found_pair = (i, j)
                    break
            if found_pair:
                break
        self.assertIsNotNone(found_pair)
        self.assertTrue(cq.has_shared_chars(found_pair, char_sets))

    def test_centered_mwu_and_no_truncation_double_oracle(self) -> None:
        # Shifted payoff matrix 1000 +/- 0.2 should achieve tight duality gap after centering.
        base = np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]], dtype=np.float64)
        shifted = 1000.0 + 0.2 * base
        val, p, q, gap = cq.solve_zero_sum_mw_with_gap(shifted, iters=2000)
        self.assertAlmostEqual(val, 1000.0, places=3)
        self.assertLess(gap, 1e-3)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=9)
        self.assertAlmostEqual(float(q.sum()), 1.0, places=9)

        # 11-deck cyclic meta: naive trio is {0,1,2}, beaten strongly by {3,4,5}.
        w = np.full((11, 11), 0.5, dtype=np.float64)
        for a in (0, 1, 2):
            for c in (6, 7, 8, 9, 10):
                w[a, c], w[c, a] = 0.85, 0.15
            for b in (3, 4, 5):
                w[b, a], w[a, b] = 0.85, 0.15
        for b in (3, 4, 5):
            for c in (6, 7, 8, 9, 10):
                w[c, b], w[b, c] = 0.70, 0.30
        decks = [{"name": f"A{i}-B{i}-C{i} (d{i})"} for i in range(11)]
        res = cq.double_oracle_conquest(w, decks, lineup_size=3, no_shared_chars=False)
        self.assertFalse(res["truncated"])
        self.assertEqual(res["total_lineups"], 165)
        self.assertGreater(res["br_vs_naive_wr"], 0.85)
        self.assertGreaterEqual(res["nash_vs_naive_wr"], 0.499)

    def test_input_validation_and_duplicate_guards(self) -> None:
        w = _random_antisym_matrix(4, seed=7)
        decks = [{"name": f"A{i}-B{i}-C{i}"} for i in range(4)]
        dp = cq.ConquestDpSolver(w)
        with self.assertRaises(ValueError):
            dp.solve((2, 0, 2), (1, 3))
        with self.assertRaises(ValueError):
            cq.advise_match(w, decks, (0, 0, 1), (1, 2, 3))
        with self.assertRaises(ValueError):
            cq.advise_match(w, decks, (-1, 0, 1), (1, 2, 3))
        with self.assertRaises(ValueError):
            cq.validate_win_matrix(np.zeros((3, 3)), 4)
        bad_range = w.copy()
        bad_range[0, 1] = 1.5
        bad_range[1, 0] = -0.5
        with self.assertRaises(ValueError):
            cq.validate_win_matrix(bad_range, 4)

    def test_eval_matchup_matrix_uses_paired_focus_eval_and_int64(self) -> None:
        import ctypes
        from unittest import mock

        import torch

        from retaim_train import _retaim_native as native

        seen_calls: list[dict[str, object]] = []

        class _FakeNet:
            def forward_policy(self, obs_t, tok_t, eq_t, msk_t):
                b = obs_t.shape[0]
                logits = torch.zeros((b, native.ACTION_SPACE_SIZE), dtype=torch.float32)
                logits[:, 67] = 1.0
                return logits, None

        class _FakeEnv:
            def __init__(self, n: int) -> None:
                self.n = n
                self.stepped = 0

            def encode_all_into_ptrs(self, _ptrs) -> None:
                pass

            def step_range_into_ptrs(self, _s, _e, actions_ptr, is_i64, ptrs) -> None:
                seen_calls.append({"is_i64": is_i64, "actions_ptr": actions_ptr})
                # Verify buffer reads validly as i64 action=67 for every slot.
                arr = (ctypes.c_int64 * self.n).from_address(actions_ptr)
                assert all(arr[k] == 67 for k in range(self.n)), list(arr)
                # Finish all games with seat k % 2 winning (deck A wins 100%!).
                dones = (ctypes.c_uint8 * self.n).from_address(ptrs.dones)
                winners = (ctypes.c_uint8 * self.n).from_address(ptrs.winners)
                for k in range(self.n):
                    dones[k] = 1
                    winners[k] = k % 2
                self.stepped += 1

        def _fake_paired(num_games, _seed, path_a, path_b):
            seen_calls.append({"paired": (num_games, Path(path_a).name, Path(path_b).name)})
            return _FakeEnv(num_games)

        decks = [
            {"name": "D0", "share_code": "CODE0"},
            {"name": "D1", "share_code": "CODE1"},
        ]
        with (
            mock.patch.object(native.PyBatchEnv, "paired_focus_eval", side_effect=_fake_paired),
            mock.patch("retaim_train.cuda_arena.load_eval_net", return_value=(_FakeNet(), "v6")),
        ):
            w_mat = cq.eval_matchup_matrix(Path("dummy.safetensors"), decks, 4, torch.device("cpu"), 42)
        self.assertEqual(w_mat[0, 1], 1.0)
        self.assertEqual(w_mat[1, 0], 0.0)
        self.assertEqual(seen_calls[0], {"paired": (4, "deck_0.toml", "deck_1.toml")})
        self.assertTrue(seen_calls[1]["is_i64"])

    def test_pareto_counter_seeding_eb_shrinkage_and_field_regret(self) -> None:
        # 12-deck meta: {0, 1, 2} are highest average-WR generalists (crushing 3..8), while
        # polarized counter lineup (9, 10, 11) crushes {0, 1, 2} (0.95) despite weak avg WR vs 3..8.
        n = 12
        w = np.full((n, n), 0.5, dtype=np.float64)
        for g, wr in ((0, 0.90), (1, 0.86), (2, 0.82)):
            for j in range(3, 9):
                w[g, j], w[j, g] = wr, 1.0 - wr
        w[0, 1], w[1, 0] = 0.56, 0.44
        w[0, 2], w[2, 0] = 0.58, 0.42
        w[1, 2], w[2, 1] = 0.54, 0.46
        for c in (9, 10, 11):
            for g in (0, 1, 2):
                w[c, g], w[g, c] = 0.95, 0.05
            for j in range(3, 9):
                w[c, j], w[j, c] = 0.15, 0.85
        decks = [{"name": f"A{i}-B{i}-C{i} (d{i})"} for i in range(n)]
        all_lu = cq.enumerate_lineups(decks, 3, no_shared_chars=False)
        avg_wr = w.mean(axis=1)
        # Verify (0, 1, 2) is top generalist, pure avg_wr top-8 excludes (9, 10, 11), and Pareto keeps it!
        pure_avg = sorted(all_lu, key=lambda lu: sum(float(avg_wr[i]) for i in lu), reverse=True)[:8]
        self.assertEqual(pure_avg[0], (0, 1, 2))
        self.assertNotIn((9, 10, 11), pure_avg)
        pareto_cands = cq._select_pareto_counter_candidates(all_lu, w, avg_wr, max_candidates=8)
        self.assertEqual(len(pareto_cands), 8)
        self.assertIn((9, 10, 11), pareto_cands)

        res_trunc = cq.double_oracle_conquest(w, decks, lineup_size=3, max_candidates=8)
        self.assertTrue(res_trunc["truncated"])
        self.assertEqual(res_trunc["candidate_seeding"], "pareto_counter_coverage")

        # EB shrinkage moves extreme 0.95 toward 0.50 and preserves diagonal 0.50.
        w_eb = cq.apply_eb_shrinkage(w, games_per_pair=16, shrink_k=16.0)
        self.assertAlmostEqual(float(w_eb[9, 0]), 0.725, places=6)
        self.assertTrue(np.allclose(np.diag(w_eb), 0.5))

        # Field-regret analysis: heavy weight on decks {0, 1, 2} makes counter lineup (9, 10, 11) beat naive.
        res_fr = cq.field_regret_analysis(
            w,
            decks,
            field_weights=[10.0, 8.0, 6.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.2, 0.2, 0.2],
            lineup_size=3,
            max_candidates=24,
        )
        self.assertEqual(res_fr["mode"], "field_regret")
        self.assertGreater(res_fr["minimax_regret_top"][0]["expected_wr"], 0.45)
        self.assertLessEqual(
            res_fr["minimax_regret_top"][0]["max_regret"],
            res_fr["naive_top"]["max_regret"] + 1e-9,
        )

        # CLI smoke for --field-regret
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            decks_toml = tmp_p / "decks.toml"
            decks_toml.write_text(
                "\n".join(f'[[deck]]\nname = "A{i}-B{i}-C{i} (d{i})"\n' for i in range(n)),
                encoding="utf-8",
            )
            mat_json = tmp_p / "mat.json"
            mat_json.write_text(json.dumps({"w_mat": w.tolist()}), encoding="utf-8")
            script = Path(__file__).resolve().parent.parent / "scripts" / "conquest.py"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--decks",
                    str(decks_toml),
                    "--matrix-in",
                    str(mat_json),
                    "--field-regret",
                    "--max-candidates",
                    "16",
                    "--eb-shrink-k",
                    "8",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            out = json.loads(proc.stdout)
            self.assertEqual(out["mode"], "field_regret")

            # Refuse double EB shrinkage on an already-shrunk matrix JSON.
            shrunk_json = tmp_p / "shrunk.json"
            shrunk_json.write_text(
                json.dumps({"w_mat": w_eb.tolist(), "games_per_pair": 16, "eb_shrink_k": 16.0}),
                encoding="utf-8",
            )
            bad = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--decks",
                    str(decks_toml),
                    "--matrix-in",
                    str(shrunk_json),
                    "--eb-shrink-k",
                    "8",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("double-shrink", bad.stderr)

            # Truncated field_regret must still draw opponent field lineups from ALL lineups.
            fw_heavy_counter = [0.0] * 9 + [1.0, 1.0, 1.0]
            res_fr_all = cq.field_regret_analysis(
                w, decks, field_weights=fw_heavy_counter, lineup_size=3, max_candidates=4
            )
            self.assertEqual(res_fr_all["num_field_lineups"], 1)


if __name__ == "__main__":
    unittest.main()
