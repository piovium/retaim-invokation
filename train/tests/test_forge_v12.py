# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for `forge_v12.py` and `probe_mps_prior.py` v3 special-energy prep."""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch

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

    def test_python_rust_rmps_v1_and_v3_marginals_parity(self) -> None:
        trio = (1116, 1214, 1315)
        with tempfile.TemporaryDirectory() as tmpdir:
            for label, use_v3, chi in (("v1_c8", False, 8), ("v3_c8", True, 8), ("v3_c12", True, 12)):
                cat = probe_mps_prior.load_catalog(REPO_ROOT, v3_special_energy=use_v3)
                _, tf_np = probe_mps_prior.team_features_np(cat, trio)
                torch.manual_seed(20261230 if use_v3 else 20261229)
                mdl = probe_mps_prior.U1Z2MpsDeckPrior(
                    num_chars=len(cat.char_ids),
                    team_feat_dim=int(tf_np.shape[0]),
                    num_sites=len(cat.site_oids),
                    n_legend_sites=cat.n_legend_sites,
                    site_max_copies=cat.site_max_copies,
                    card_sem_mat=cat.card_sem_mat,
                    chi=chi,
                    mode="full",
                    hidden_dim=16,
                    dropout=0.0,
                )
                mdl.eval()
                out_path = Path(tmpdir) / f"mps_{label}_parity.bin"
                probe_mps_prior.export_mps_binary(cat, mdl, out_path)
                header_ver = int.from_bytes(out_path.read_bytes()[4:8], "little")
                expected_ver = (
                    probe_mps_prior.RMPS_VERSION_V3 if use_v3 else probe_mps_prior.RMPS_VERSION
                )
                self.assertEqual(header_ver, expected_ver)

                params = mdl.export_numpy_params()
                vl, u1, u2 = mdl.get_team_params_np(cat, trio)
                legal = probe_mps_prior.legal_mask_for_team(cat, trio, filter_weapon=True)
                r0 = probe_mps_prior.r0_precontract_team(
                    params, vl, u1, u2, legal, cat.n_legend_sites, mdl.mode
                )
                kept_cards = [int(cat.site_oids[i]) for i in range(len(cat.site_oids)) if legal[i] and not cat.site_is_legend[i]][:2]
                seen_sites = {cat.oid_to_site[oid]: 1 for oid in kept_cards}
                _p_n, exp_rem, _log_z = probe_mps_prior.r0_forward_backward(r0, seen_sites)
                py_map = {int(cat.site_oids[i]): float(exp_rem[i]) for i in range(len(cat.site_oids)) if legal[i]}

                rust_mps = native.PyMpsPrior.load(str(out_path))
                rs_pairs = rust_mps.marginals(list(trio), kept_cards)
                rs_map = {int(oid): float(val) for oid, val in rs_pairs}
                self.assertEqual(set(py_map.keys()), set(rs_map.keys()), f"legal site mismatch ({label})")
                max_diff = max(abs(py_map[oid] - rs_map[oid]) for oid in py_map)
                self.assertLess(max_diff, 1e-5, f"RMPS {label} Python vs Rust parity diff={max_diff:.3e}")

    def test_run_stage1a_v12_discovers_novel_trios_and_keeps_seed(self) -> None:
        playable_chars, char_elements = forge_v12.build_open_char_pool()
        seed_trios = forge_v12.parse_seed_trios("1214-1612-1614")
        seeds = forge_v12.build_v12_seed_population(
            REPO_ROOT / "decks/meta.toml",
            REPO_ROOT / "decks/live_meta.toml",
            seed_trios=seed_trios,
            num_seeds=10,
            seed=321,
        )
        seed_trio_set = {tuple(sorted(d["chars"])) for d in seeds}

        def fake_eval(code: str, _games: int, _seed: int) -> dict[str, float]:
            chars_rt, _ = native.decode_share_code_full(code)
            t = tuple(sorted(chars_rt))
            # Reward explicit #13 seed and any novel trio discovered via 1-char swap.
            if t == (1214, 1612, 1614):
                wr = 0.72
            elif t not in seed_trio_set:
                wr = 0.68
            else:
                wr = 0.50 + (sum(t) % 13) * 0.005
            return {"win_rate": wr, "seat_0_wr": wr, "seat_1_wr": wr, "mean_round": 4.2}

        with tempfile.TemporaryDirectory() as tmpdir:
            res = forge_v12.run_stage1a_v12(
                net=None,
                ac_net=None,
                device="cpu",
                seeds=seeds,
                opp_toml=Path(tmpdir) / "unused.toml",
                playable_chars=playable_chars,
                char_elements=char_elements,
                generations=2,
                children_per_gen=12,
                rungs=(4, 8),
                holdout_games=8,
                ac_games=0,
                top_k_out=12,
                cluster_cap=2,
                char_swap_prob=0.50,
                seed=99,
                eval_fn=fake_eval,
            )
            self.assertEqual(len(res["gen_summary"]), 3)
            selected = res["selected"]
            self.assertTrue(selected)
            sel_trios = [tuple(sorted(r["chars"])) for r in selected]
            self.assertIn((1214, 1612, 1614), sel_trios)
            # Enforce cluster_cap=2 on distinct exact trios.
            by_cluster: dict[tuple[int, int, int], set[tuple[int, int, int]]] = {}
            for t in sel_trios:
                by_cluster.setdefault(
                    forge_v12.trio_archetype_cluster(t, char_elements=char_elements), set()
                ).add(t)
            for ckey, trios in by_cluster.items():
                self.assertLessEqual(len(trios), 2, f"cluster {ckey} exceeded cap=2: {trios}")
            # Verify char-swap mutations explicitly introduced at least one novel trio.
            self.assertTrue(
                any(r.get("origin") == "char_swap" for r in selected),
                "expected char_swap to introduce novel trios into archive",
            )

    def test_cli_explicit_missing_mps_prior_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "does_not_exist.bin"
            old_argv = sys.argv
            try:
                sys.argv = [
                    "forge_v12.py",
                    "--dry-run",
                    "--mps-prior",
                    str(missing),
                    "--out-dir",
                    tmpdir,
                ]
                with self.assertRaises(SystemExit) as ctx:
                    forge_v12.main()
                self.assertIn("not found", str(ctx.exception))
            finally:
                sys.argv = old_argv

    def test_cli_dry_run_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "dry"
            old_argv = sys.argv
            try:
                sys.argv = [
                    "forge_v12.py",
                    "--dry-run",
                    "--num-seeds",
                    "8",
                    "--max-opps",
                    "4",
                    "--cluster-cap",
                    "2",
                    "--out-dir",
                    str(out_dir),
                ]
                forge_v12.main()
            finally:
                sys.argv = old_argv
            self.assertTrue((out_dir / "seeds_v12.toml").is_file())
            self.assertTrue((out_dir / "report.json").is_file())
            self.assertTrue((out_dir / "dossier.md").is_file())


if __name__ == "__main__":
    unittest.main()
