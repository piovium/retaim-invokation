# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for `forge_v12.py` and `probe_mps_prior.py` v3 special-energy prep."""

from __future__ import annotations

import random
import sys
import unittest
from collections import Counter
from pathlib import Path

TRAIN_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = TRAIN_ROOT / "scripts"
REPO_ROOT = TRAIN_ROOT.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import forge_v12
import probe_mps_prior

from retaim_train import _retaim_native as native


class TestForgeV12(unittest.TestCase):
    def test_open_pool_covers_all_149_playable_chars(self) -> None:
        playable_chars, char_elements = forge_v12.build_open_char_pool()
        self.assertGreaterEqual(len(playable_chars), 149)
        self.assertEqual(len(playable_chars), len(char_elements))
        self.assertIn(1214, char_elements)
        self.assertIn(1612, char_elements)
        self.assertIn(1614, char_elements)

    def test_map_elites_exact_trio_preservation_and_cluster_cap(self) -> None:
        # 6 distinct Hydro-Geo-Geo shells (cluster=(2, 6, 6)) + 1 Cryo-Hydro-Geo shell (cluster=(1, 2, 6)).
        records = [
            {"chars": [1214, 1612, 1614], "stage1": {"fitness": 0.90, "mean_round": 4.2}},
            {"chars": [1214, 1612, 1614], "stage1": {"fitness": 0.85, "mean_round": 4.6}},  # same cell, lower
            {"chars": [1214, 1612, 1614], "stage1": {"fitness": 0.88, "mean_round": 3.4}},  # same trio, fast bin
            {"chars": [1201, 1601, 1602], "stage1": {"fitness": 0.84, "mean_round": 4.4}},
            {"chars": [1202, 1603, 1604], "stage1": {"fitness": 0.83, "mean_round": 4.5}},
            {"chars": [1203, 1605, 1606], "stage1": {"fitness": 0.82, "mean_round": 4.7}},
            {"chars": [1204, 1607, 1608], "stage1": {"fitness": 0.81, "mean_round": 4.8}},
            {"chars": [1116, 1214, 1612], "stage1": {"fitness": 0.70, "mean_round": 4.3}},  # distinct cluster
        ]
        # Exact trio preservation with cluster_cap=0 keeps all 7 distinct (trio, speed_bin) cells.
        kept_all = forge_v12.select_map_elites_archive(records, cluster_cap=0)
        self.assertEqual(len(kept_all), 7)

        # With cluster_cap=4 on DISTINCT exact trios, (1214, 1612, 1614) spanning fast+mid
        # counts as 1 trio (not 2!), so 4 distinct (2, 6, 6) trios (5 cells) + 1 (1, 2, 6) survive.
        kept_capped = forge_v12.select_map_elites_archive(records, cluster_cap=4)
        self.assertEqual(len(kept_capped), 6)
        kept_trios = [tuple(sorted(r["chars"])) for r in kept_capped]
        self.assertIn((1214, 1612, 1614), kept_trios)
        self.assertIn((1203, 1605, 1606), kept_trios)
        self.assertNotIn((1204, 1607, 1608), kept_trios)
        self.assertIn((1116, 1214, 1612), kept_trios)
        distinct_by_cluster: dict[tuple[int, int, int], set[tuple[int, int, int]]] = {}
        for t in kept_trios:
            distinct_by_cluster.setdefault(forge_v12.trio_archetype_cluster(t), set()).add(t)
        self.assertEqual(len(distinct_by_cluster[(2, 6, 6)]), 4)
        self.assertEqual(len(distinct_by_cluster[(1, 2, 6)]), 1)

    def test_cli_refuses_non_dry_run_stub_output(self) -> None:
        old_argv = sys.argv
        try:
            sys.argv = ["forge_v12.py"]
            with self.assertRaises(SystemExit) as ctx:
                forge_v12.main()
            self.assertIn("dry-run", str(ctx.exception))
        finally:
            sys.argv = old_argv

    def test_seed_population_injects_1214_1612_1614(self) -> None:
        seed_trios = forge_v12.parse_seed_trios("1214-1612-1614")
        self.assertEqual(seed_trios, [(1214, 1612, 1614)])
        seeds = forge_v12.build_v12_seed_population(
            REPO_ROOT / "decks/meta.toml",
            REPO_ROOT / "decks/live_meta.toml",
            seed_trios=seed_trios,
            num_seeds=12,
            seed=123,
        )
        self.assertEqual(len(seeds), 12)
        seed_trio_set = {tuple(sorted(d["chars"])) for d in seeds}
        self.assertIn((1214, 1612, 1614), seed_trio_set)
        target = next(d for d in seeds if tuple(sorted(d["chars"])) == (1214, 1612, 1614))
        self.assertEqual(target["origin"], "explicit_seed_trio")
        # Round-trip tournament-strict validation.
        chars_rt, cards_rt = native.decode_share_code_full(target["share_code"])
        self.assertEqual(tuple(sorted(chars_rt)), (1214, 1612, 1614))
        self.assertEqual(len(cards_rt), 30)
        reencoded = native.encode_share_code_strict(list(chars_rt), list(cards_rt))
        self.assertTrue(reencoded)

    def test_mutate_char_swap_strict_produces_valid_30_card_decks(self) -> None:
        playable_chars, char_elements = forge_v12.build_open_char_pool()
        legend_raw, blessing_raw = native.singleton_card_ids()
        legend_set, blessing_set = set(legend_raw), set(blessing_raw)

        start_chars = [1214, 1612, 1614]
        legal = [int(c) for c in native.legal_cards_for_team(start_chars, True)]
        start_codes = forge_v12.generate_from_scratch_seeds(
            (1214, 1612, 1614),
            legal,
            None,
            num_seeds=1,
            seed=777,
        )
        self.assertTrue(start_codes)
        _, start_cards = native.decode_share_code_full(start_codes[0])
        rng = random.Random(2026)

        for preserve_el in (False, True):
            res = forge_v12.mutate_char_swap_strict(
                start_chars,
                list(start_cards),
                playable_chars,
                rng,
                char_elements=char_elements,
                preserve_element=preserve_el,
            )
            self.assertIsNotNone(res)
            new_chars, new_cards, share_code = res
            self.assertEqual(len(new_chars), 3)
            self.assertEqual(len(set(new_chars)), 3)
            # Exactly one character changed.
            self.assertEqual(len(set(new_chars) & set(start_chars)), 2)
            self.assertEqual(len(new_cards), 30)
            counts = Counter(new_cards)
            self.assertTrue(all(v <= 2 for v in counts.values()))
            self.assertLessEqual(sum(v for k, v in counts.items() if k in legend_set), 1)
            self.assertLessEqual(sum(v for k, v in counts.items() if k in blessing_set), 1)
            # Strict round-trip confirms all cards are legal for the swapped trio.
            self.assertEqual(
                native.encode_share_code_strict(new_chars, new_cards),
                share_code,
            )
            if preserve_el:
                old_el = sorted(char_elements[c] for c in start_chars)
                new_el = sorted(char_elements[c] for c in new_chars)
                self.assertEqual(old_el, new_el)

    def test_validate_draw_delta_spearman_gate(self) -> None:
        # Monotonically aligned -> accepted (rho == 1.0 >= 0.50).
        good = forge_v12.validate_draw_delta_spearman(
            [0.01, 0.05, 0.08, 0.12, 0.20],
            [0.02, 0.04, 0.09, 0.15, 0.25],
        )
        self.assertTrue(good["accepted"])
        self.assertAlmostEqual(good["spearman_rho"], 1.0, places=5)

        # Anti-correlated -> rejected (rho == -1.0 < 0.50).
        bad = forge_v12.validate_draw_delta_spearman(
            [0.20, 0.12, 0.08, 0.05, 0.01],
            [0.02, 0.04, 0.09, 0.15, 0.25],
        )
        self.assertFalse(bad["accepted"])
        self.assertAlmostEqual(bad["spearman_rho"], -1.0, places=5)

        # Ties handled deterministically; constant predictions fail gate.
        const = forge_v12.validate_draw_delta_spearman([0.1, 0.1, 0.1], [0.1, 0.2, 0.3])
        self.assertFalse(const["accepted"])
        self.assertEqual(const["spearman_rho"], 0.0)

        # Helper computes E[present] - E[absent] accurately.
        deltas = forge_v12.compute_draw_delta_scores(
            {312004: [0.6, 0.8], 332005: [0.4, 0.4]},
            {312004: [0.5, 0.5], 332005: [0.5, 0.5]},
        )
        self.assertAlmostEqual(deltas[312004], 0.2, places=6)
        self.assertAlmostEqual(deltas[332005], -0.1, places=6)

    def test_probe_mps_prior_v3_special_energy_extraction(self) -> None:
        cat_v2 = probe_mps_prior.load_catalog(REPO_ROOT, v3_special_energy=False)
        cat_v3 = probe_mps_prior.load_catalog(REPO_ROOT, v3_special_energy=True)
        # Skirk (1116): max_energy=0, special_energy_max=7.
        self.assertEqual(cat_v2.chars[1116]["energy"], 0)
        self.assertEqual(cat_v2.chars[1116]["special_energy_max"], 7)
        # Mavuika (1315): max_energy=0, special_energy_max=3.
        self.assertEqual(cat_v2.chars[1315]["energy"], 0)
        self.assertEqual(cat_v2.chars[1315]["special_energy_max"], 3)

        # Feature index map in team_features_np:
        # 7+7 (elem) + 21 (pairs) + 12+12 (faction) + 5+5 (weapon) = 69
        # 69: sum_hp/36, 70: max_hp/15, 71: sum_en/denom, 72: max_en/denom.
        trio = (1116, 1214, 1315)
        _, tf_v2 = probe_mps_prior.team_features_np(cat_v2, trio)
        _, tf_v3 = probe_mps_prior.team_features_np(cat_v3, trio)
        self.assertEqual(tf_v2.shape, tf_v3.shape)

        e_1214 = cat_v2.chars[1214]["energy"]
        expected_v2_sum = (0 + e_1214 + 0) / 9.0
        expected_v2_max = max(0, e_1214, 0) / 4.0
        expected_v3_sum = (7 + e_1214 + 3) / 15.0
        expected_v3_max = max(7, e_1214, 3) / 7.0

        self.assertAlmostEqual(float(tf_v2[71]), expected_v2_sum, places=6)
        self.assertAlmostEqual(float(tf_v2[72]), expected_v2_max, places=6)
        self.assertAlmostEqual(float(tf_v3[71]), expected_v3_sum, places=6)
        self.assertAlmostEqual(float(tf_v3[72]), expected_v3_max, places=6)


if __name__ == "__main__":
    unittest.main()
