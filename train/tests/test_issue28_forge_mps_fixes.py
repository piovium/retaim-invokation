# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Focused unit tests for Issue #28 Forge, Conquest, deck_forge, MPS, and train.py fixes."""

from __future__ import annotations

import random
import sys
import tempfile
import tomllib
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import torch

TRAIN_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = TRAIN_ROOT / "scripts"
REPO_ROOT = TRAIN_ROOT.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import conquest as cq
import deck_forge as df
import forge_ultimate as fu
import forge_v9
import forge_v12
import probe_mps_prior as pmp

from retaim_train import _retaim_native as native
from retaim_train.train import TrainConfig, _warn_dead_mix_random


class TestIssue28ForgeMpsFixes(unittest.TestCase):
    def test_build_v12_seed_population_spans_multiple_elements(self) -> None:
        seeds = forge_v12.build_v12_seed_population(
            REPO_ROOT / "decks/meta.toml",
            REPO_ROOT / "decks/live_meta.toml",
            seed_trios=(),
            num_seeds=40,
            seed=20261229,
        )
        human_seeds = [d for d in seeds if d["origin"] == "base_meta"]
        self.assertGreaterEqual(len(human_seeds), 18)
        lead_elems = {((int(c) // 100) % 10) for d in human_seeds for c in d["chars"]}
        # Previously 25/25 live_meta prefix seeds were 11xx Cryo-anchored.
        cryo_anchored = sum(1 for d in human_seeds if min(int(c) for c in d["chars"]) < 1200)
        self.assertLess(cryo_anchored, len(human_seeds) * 0.65)
        self.assertGreaterEqual(len(lead_elems), 6)

        # Verify RMPS warm-start trio pool spans all elements (not Cryo-only trios).
        mps_bin = REPO_ROOT / "runs/mps_prior_v3.bin"
        if not mps_bin.is_file():
            mps_bin = REPO_ROOT / "runs/mps_prior_v2.bin"
        if mps_bin.is_file():
            seeds_mps = forge_v12.build_v12_seed_population(
                REPO_ROOT / "decks/meta.toml",
                REPO_ROOT / "decks/live_meta.toml",
                seed_trios=(),
                mps_prior_path=mps_bin,
                num_seeds=48,
                seed=77,
            )
            rmps_seeds = [d for d in seeds_mps if str(d["origin"]).startswith("rmps_")]
            self.assertGreaterEqual(len(rmps_seeds), 6)
            rmps_elems = {((int(c) // 100) % 10) for d in rmps_seeds for c in d["chars"]}
            self.assertGreaterEqual(len(rmps_elems), 5)

    def test_build_weighted_opp_gauntlet_and_write_decks_toml_weight(self) -> None:
        opps, weights = fu.build_weighted_opp_gauntlet(
            REPO_ROOT / "decks/meta.toml",
            REPO_ROOT / "decks/live_meta.toml",
            max_opps=32,
            seed=42,
        )
        self.assertEqual(len(opps), 32)
        self.assertEqual(len(opps), len(weights))
        live_part = [d for d, w in zip(opps, weights) if w <= 1.0]
        self.assertGreaterEqual(len(live_part), 10)
        # Every opponent dict carries its gauntlet weight and live_meta is not Cryo-only.
        for d, w in zip(opps, weights):
            self.assertIn("weight", d)
            self.assertAlmostEqual(float(d["weight"]), float(w), places=6)
        non_cryo_live = sum(1 for d in live_part if min(int(c) for c in d["chars"]) >= 1200)
        self.assertGreaterEqual(non_cryo_live, 4)

        with tempfile.TemporaryDirectory() as tmp:
            out_toml = Path(tmp) / "opps.toml"
            fu._write_decks_toml(
                out_toml,
                [
                    {"name": "WithW", "share_code": opps[0]["share_code"], "weight": 1.5},
                    {"name": "NoW", "share_code": opps[1]["share_code"]},
                ],
            )
            parsed = tomllib.loads(out_toml.read_text(encoding="utf-8"))["deck"]
            self.assertAlmostEqual(float(parsed[0]["weight"]), 1.5, places=6)
            self.assertNotIn("weight", parsed[1])

    def test_stage1b_interleaves_meta_and_live_meta_opponents(self) -> None:
        seen_opps: list[str] = []

        class _FakeEval:
            def evaluate_candidates_batched(self, codes, s_opps, **_kw):
                seen_opps.extend(s_opps)
                return [
                    {
                        "main_wr": 0.5,
                        "s0_wr": 0.5,
                        "s1_wr": 0.5,
                        "mean_round": 4.0,
                        "pair_scores": [0.5] * len(s_opps),
                        "card_telemetry": {},
                    }
                    for _ in codes
                ]

        meta_codes = [f"M{i}" for i in range(19)]
        live_codes = [f"L{i}" for i in range(13)]
        opp_codes = meta_codes + live_codes
        opp_weights = [1.5] * 19 + [1.0] * 13
        cands = [{"name": "c0", "chars": [1101, 1201, 1301], "cards": [332004] * 30, "share_code": "S0"}]
        fu.run_stage1b_and_ablation(
            None,
            _FakeEval(),
            torch.device("cpu"),
            cands,
            opp_codes,
            opp_weights,
            Path("/unused.toml"),
            screen_pairs=16,
            screen_worlds=1,
            screen_sims=1,
            ablation_games=0,
            top_k_out=1,
            sqre_beta=2.0,
            seed=42,
        )
        n_meta = sum(1 for c in seen_opps if c.startswith("M"))
        n_live = sum(1 for c in seen_opps if c.startswith("L"))
        self.assertEqual(n_meta, 8)
        self.assertEqual(n_live, 8)

    def test_stage2a_scout_flags_and_compute_forge_fitness_scout_blend(self) -> None:
        captured: list[list[str]] = []

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "dummy.safetensors"
            from safetensors.torch import save_file

            save_file(
                {"w": torch.zeros(1)},
                str(ckpt),
                metadata={
                    "use_sheaf_equip": "false",
                    "use_full_bus96": "false",
                    "use_r0_deck_compiler": "false",
                    "use_adt_modes": "false",
                    "use_simple_deck_pool": "true",
                },
            )
            stem = Path(tmp) / "scout"
            with mock.patch.object(fu.subprocess, "run", side_effect=lambda cmd, **_kw: captured.append(cmd)):
                fu.run_stage2a_scout_pilot(ckpt, Path(tmp) / "o.toml", Path(tmp) / "f.toml", stem, updates=20)
        self.assertEqual(len(captured), 1)
        cmd = captured[0]
        self.assertIn("--no-v9-curriculum", cmd)
        for flag, val in (
            ("--hp-shaping", "0.0"),
            ("--nrs-aux-coef", "0.0"),
            ("--lethal-mine-cap", "0"),
            ("--pwin-z-weight", "1.0"),
        ):
            idx = cmd.index(flag)
            self.assertEqual(cmd[idx + 1], val)

        # scout_wr=None stays bit-identical to forge_v9.compute_forge_fitness.
        base_v9 = forge_v9.compute_forge_fitness(
            0.60, 0.65, 0.55, 4.2, opp_scores=[0.60, 0.60], sqre_beta=2.0
        )
        base_fu = fu.compute_forge_fitness(
            0.60, 0.65, 0.55, 4.2, opp_scores=[0.60, 0.60], sqre_beta=2.0, scout_wr=None
        )
        self.assertEqual(base_v9, base_fu)
        blended = fu.compute_forge_fitness(
            0.60, 0.65, 0.55, 4.2, opp_scores=[0.60, 0.60], sqre_beta=2.0, scout_wr=0.40, scout_blend=0.15
        )
        self.assertAlmostEqual(blended["fitness"], 0.60 + 0.15 * (0.40 - 0.60), places=6)
        self.assertEqual(blended["scout_wr"], 0.4)

    def test_conquest_field_regret_uniform_weights_balanced_coverage(self) -> None:
        n = 16
        w = np.full((n, n), 0.5, dtype=np.float64)
        decks = [{"name": f"A{i}-B{i}-C{i} (d{i})"} for i in range(n)]
        captured_fields: list[tuple[int, ...]] = []
        orig_value = cq.ban1_conquest_value

        def _spy_value(wm, la, lb, **kw):
            captured_fields.append(lb)
            return orig_value(wm, la, lb, **kw)

        with mock.patch.object(cq, "ban1_conquest_value", side_effect=_spy_value):
            r1 = cq.field_regret_analysis(
                w,
                decks,
                field_weights=None,
                lineup_size=3,
                max_candidates=1,
                max_field_lineups=120,
                seed=123,
            )
            field_1 = list(captured_fields)
            captured_fields.clear()
            r2 = cq.field_regret_analysis(
                w,
                decks,
                field_weights=None,
                lineup_size=3,
                max_candidates=1,
                max_field_lineups=120,
                seed=123,
            )
            field_2 = list(captured_fields)
        self.assertEqual(r1, r2)
        self.assertEqual(field_1, field_2)
        counts: Counter[int] = Counter()
        for lu in field_1:
            counts.update(lu)
        # Uniform sample of 120/560 lineups gives ~22.5 appearances per deck (never 105/120 on Deck 0).
        self.assertLess(counts[0], 50)
        self.assertEqual(len(counts), n)

    def test_deck_forge_stratified_breakdown_and_seeded_refine_rng(self) -> None:
        live = df.load_decks(REPO_ROOT / "decks/live_meta.toml")
        selected = df._select_stratified_opponents(live, 8)
        self.assertEqual(len(selected), 8)
        lead_elems = {
            (min(int(c) for c in native.decode_share_code_full(d["share_code"])[0]) // 100) % 10
            for d in selected
        }
        self.assertGreaterEqual(len(lead_elems), 4)

        # Higher weight strictly precedes lower weight.
        weighted = [
            {**live[0], "name": "low", "weight": 0.5},
            {**live[1], "name": "high", "weight": 5.0},
            {**live[2], "name": "mid", "weight": 2.0},
        ]
        self.assertEqual([d["name"] for d in df._select_stratified_opponents(weighted, 2)], ["high", "mid"])

        # refine_deck passes seeded rng into generate_swap_candidates.
        meta = df.load_decks(REPO_ROOT / "decks/meta.toml")
        base_code = meta[0]["share_code"]
        chars, _ = native.decode_share_code_full(base_code)
        cand_pool = [int(c) for c in native.legal_cards_for_team(list(chars), True)]
        seen_rng: list[random.Random | None] = []
        orig_gen = df.generate_swap_candidates

        def _spy_gen(*args, **kwargs):
            seen_rng.append(kwargs.get("rng"))
            return orig_gen(*args, **kwargs)

        def _fake_eval(_net, _dev, _code, _opp, n, _seed, *, step_cap=1200):
            return {
                "played": n,
                "unfinished": 0,
                "wins": n // 2,
                "losses": n // 2,
                "draws": 0,
                "win_rate": 0.5,
                "paired_score_ci_95": [0.4, 0.6],
                "elo_delta": 0.0,
                "paired_elo_ci_95": [0.0, 0.0],
                "_pair_means": [0.5] * max(1, n // 2),
            }

        with (
            mock.patch.object(df, "generate_swap_candidates", side_effect=_spy_gen),
            mock.patch.object(df, "eval_paired_share_codes", side_effect=_fake_eval),
        ):
            df.refine_deck(
                None,
                torch.device("cpu"),
                base_code,
                REPO_ROOT / "decks/meta.toml",
                cand_pool,
                games=4,
                max_swaps=8,
                seed=777,
            )
        self.assertEqual(len(seen_rng), 1)
        self.assertIsInstance(seen_rng[0], random.Random)

    def test_probe_mps_prior_extra_pool_dedup_bias_weights_and_blessing_filter(self) -> None:
        p, m = pmp.parse_extra_pool_spec("../decks/live_meta.toml:8.0")
        self.assertEqual(p, Path("../decks/live_meta.toml"))
        self.assertAlmostEqual(m, 8.0)
        with self.assertRaises(ValueError):
            pmp.parse_extra_pool_spec("../decks/live_meta.toml")
        with self.assertRaises(ValueError):
            pmp.parse_extra_pool_spec("../decks/live_meta.toml:0")

        cat = pmp.load_catalog(REPO_ROOT)
        univ = pmp.load_deck_pool(cat, REPO_ROOT / "decks/universal_v6.toml")
        live = pmp.load_deck_pool(cat, REPO_ROOT / "decks/live_meta.toml")

        # Duplicate canonical deck keeps max effective weight.
        dup_base = univ[0]
        dup_high = pmp.DeckRecord(
            trio=dup_base.trio,
            cards=dup_base.cards,
            weight=2.0,
            name="dup_high",
            source="live_meta.toml",
        )
        merged, summary = pmp.merge_weighted_pools([dup_base, univ[1]], [([dup_high], 8.0)])
        self.assertEqual(len(merged), 2)
        kept_dup = next(d for d in merged if (d.trio, d.cards) == (dup_base.trio, dup_base.cards))
        self.assertAlmostEqual(kept_dup.sample_scale, 8.0, places=6)
        self.assertAlmostEqual(kept_dup.weight, 2.0, places=6)
        self.assertGreater(summary["live_meta.toml"]["mass_frac"], 0.80)

        # Real pool gradient mass scaling: live_meta:8.0 gives meaningful (~10%+) gradient mass.
        _, real_sum = pmp.merge_weighted_pools(univ, [(live, 8.0)])
        self.assertGreater(real_sum["live_meta.toml"]["mass_frac"], 0.08)

        # Blessing filter removes >1 Blessing decks when enabled and keeps them when disabled.
        bless_decks = [
            d
            for d in univ
            if sum(1 for c in d.cards if cat.action_cards[c]["is_blessing"]) > 1
        ]
        self.assertTrue(bless_decks)
        kept_bf, drop_bf = pmp.filter_decks_for_support(
            cat, bless_decks[:5], filter_weapon=False, filter_blessing=True
        )
        self.assertEqual(len(kept_bf), 0)
        self.assertGreater(drop_bf["blessing"], 0)
        kept_nobf, drop_nobf = pmp.filter_decks_for_support(
            cat, bless_decks[:5], filter_weapon=False, filter_blessing=False
        )
        self.assertEqual(len(kept_nobf), sum(1 for d in bless_decks[:5] if sum(1 for c in d.cards if cat.action_cards[c]["is_legend"]) <= 1))
        self.assertEqual(drop_nobf["blessing"], 0)

        # Sample-weighted empirical bias initialization tilts bias toward the high-weight deck.
        d_a, d_b = univ[0], next(d for d in univ if set(d.cards) != set(univ[0].cards))
        only_a = next(c for c in d_a.cards if c not in d_b.cards)
        _, tf = pmp.team_features_np(cat, d_a.trio)
        mdl = pmp.U1Z2MpsDeckPrior(
            num_chars=len(cat.char_ids),
            team_feat_dim=int(tf.shape[0]),
            num_sites=len(cat.site_oids),
            n_legend_sites=cat.n_legend_sites,
            site_max_copies=cat.site_max_copies,
            card_sem_mat=cat.card_sem_mat,
            chi=4,
            mode="factorized",
        )
        si = cat.oid_to_site[only_a]
        mdl.init_biases_from_empirical([d_a, d_b], cat, filter_weapon=False, sample_weights=[100.0, 1.0])
        hi_bias = max(float(mdl.bias1[si].detach().item()), float(mdl.bias2[si].detach().item()))
        mdl.init_biases_from_empirical([d_a, d_b], cat, filter_weapon=False, sample_weights=[1.0, 100.0])
        lo_bias = max(float(mdl.bias1[si].detach().item()), float(mdl.bias2[si].detach().item()))
        self.assertGreater(hi_bias, lo_bias + 1.5)

    def test_warn_dead_mix_random(self) -> None:
        self.assertIsNone(_warn_dead_mix_random(TrainConfig(v9_curriculum=False, mix_random=0.30, focus_decks_path="x.toml")))
        self.assertIsNone(_warn_dead_mix_random(TrainConfig(v9_curriculum=True, mix_random=0.0, focus_decks_path=None)))
        w_mr = _warn_dead_mix_random(TrainConfig(v9_curriculum=True, mix_random=0.05))
        assert w_mr is not None
        self.assertIn("--mix-random=0.05", w_mr)
        self.assertNotIn("--focus-decks", w_mr)
        w_both = _warn_dead_mix_random(
            TrainConfig(v9_curriculum=True, mix_random=0.05, focus_decks_path="decks/meta.toml")
        )
        assert w_both is not None
        self.assertIn("--mix-random=0.05", w_both)
        self.assertIn("--focus-decks=decks/meta.toml", w_both)


if __name__ == "__main__":
    unittest.main()
