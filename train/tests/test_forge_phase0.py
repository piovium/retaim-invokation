# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit & integration tests for Forge Phase 0 (PyMpsPrior, CRN batched telemetry, SQRE, grounding)."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import card_grounding as cg
import deck_forge as df
import forge_v9

from retaim_train import _retaim_native as native
from retaim_train.model_v9 import RetaimNetV9, RetaimNetV9Config

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
META_TOML = REPO_ROOT / "decks" / "meta.toml"
MPS_V2_BIN = REPO_ROOT / "runs" / "mps_prior_v2.bin"


class TestForgePhase0(unittest.TestCase):
    def test_py_mps_prior_samples_strict_legal_and_repairs_blessings(self) -> None:
        if not MPS_V2_BIN.is_file():
            self.skipTest(f"RMPS binary not present: {MPS_V2_BIN}")
        mps = native.PyMpsPrior.load(str(MPS_V2_BIN))
        decks = df.load_decks(META_TOML)
        chars_raw, cards_raw = native.decode_share_code_full(decks[0]["share_code"])
        chars = [int(c) for c in chars_raw]
        leg_ids, bls_ids = native.singleton_card_ids()
        leg_set = set(leg_ids)
        bls_set = set(bls_ids)

        marg = mps.marginals(chars)
        self.assertGreater(len(marg), 100)
        self.assertGreaterEqual(marg[0][1], marg[-1][1])

        # Sample 24 full decks from scratch and verify 100% tournament-strict legality
        # (including <= 1 Arcane Legend and <= 1 Elemental Blessing!).
        codes = mps.sample_decks(chars, 24, 12345)
        self.assertGreaterEqual(len(codes), 16)
        self.assertEqual(len(codes), len(set(codes)))
        for sc in codes:
            c2, k2 = native.decode_share_code_full(sc)
            self.assertEqual([int(x) for x in c2], chars)
            self.assertEqual(len(k2), 30)
            self.assertLessEqual(sum(1 for x in k2 if int(x) in leg_set), 1)
            self.assertLessEqual(sum(1 for x in k2 if int(x) in bls_set), 1)
            # Roundtrip strict check
            native.encode_share_code_strict(chars, [int(x) for x in k2])

        # Conditional completion from 24 kept cards must preserve exact prefix.
        kept = [int(c) for c in cards_raw[:24]]
        completed = mps.sample_decks(chars, 4, 777, kept)
        self.assertGreaterEqual(len(completed), 1)
        kept_cnt = Counter(kept)
        for sc in completed:
            _, k2 = native.decode_share_code_full(sc)
            k2_cnt = Counter(int(x) for x in k2)
            for cid, cnt in kept_cnt.items():
                self.assertGreaterEqual(k2_cnt[cid], cnt)

        # Reject invalid inputs cleanly (short team, duplicate chars, unknown char, illegal kept card).
        with self.assertRaises(ValueError):
            mps.sample_decks([1101, 1201], 1, 1)
        with self.assertRaises(ValueError):
            mps.sample_decks([1101, 1101, 1201], 1, 1)
        with self.assertRaises(ValueError):
            mps.sample_decks([999999, 1101, 1201], 1, 1)
        # Ganyu talent (211011) is illegal on a non-Ganyu team.
        non_ganyu = next(
            [int(x) for x in native.decode_share_code_full(d["share_code"])[0]]
            for d in decks
            if 1101 not in native.decode_share_code_full(d["share_code"])[0]
        )
        with self.assertRaises(ValueError):
            mps.sample_decks(non_ganyu, 1, 1, [211011])
        with self.assertRaises(ValueError):
            native.PyMpsPrior.load("/nonexistent/path/mps.bin")

    def test_generate_swap_candidates_unbiased_sampling_and_singletons(self) -> None:
        decks = df.load_decks(META_TOML)
        chars_raw, cards_raw = native.decode_share_code_full(decks[0]["share_code"])
        chars = (int(chars_raw[0]), int(chars_raw[1]), int(chars_raw[2]))
        cards = tuple(int(c) for c in cards_raw)
        legal = [int(c) for c in native.legal_cards_for_team(list(chars), True)]

        rng = random.Random(2026)
        swaps = df.generate_swap_candidates(
            chars,
            cards,
            legal,
            include_singletons=True,
            max_swaps=24,
            rng=rng,
        )
        self.assertEqual(len(swaps), 24)
        # Must touch > 1 distinct removed card AND reach high-ID 332xxx event cards (no ID truncation!).
        removed_set = {sw["remove"][0] for sw in swaps}
        added_set = {sw["add"][0] for sw in swaps}
        self.assertGreater(len(removed_set), 3)
        self.assertGreater(len(added_set), 5)
        self.assertTrue(any(cid >= 332_000 for cid in added_set))
        # Must include both 2-copy and 1-copy (singleton/split) swaps.
        copies_seen = {sw["copies"] for sw in swaps}
        self.assertEqual(copies_seen, {1, 2})

    def test_sqre_drop_weights_archive_and_crn_halving(self) -> None:
        # Balanced [0.56, 0.56] beats polarized [0.76, 0.28] under SQRE(beta=2.0) despite lower mean.
        bal = forge_v9.compute_sqre_fitness([0.56, 0.56], beta=2.0)
        pol = forge_v9.compute_sqre_fitness([0.76, 0.28], beta=2.0)
        self.assertAlmostEqual(bal, 0.56, places=6)
        self.assertGreater(bal, pol)
        # SQRE edge cases: zero-weight opponent must not poison large-beta scaling; inf -> minimax.
        self.assertAlmostEqual(
            forge_v9.compute_sqre_fitness([0.0, 0.8, 0.6], [0.0, 0.5, 0.5], beta=1000.0),
            0.6,
            places=6,
        )
        self.assertAlmostEqual(
            forge_v9.compute_sqre_fitness([0.0, 0.8, 0.6], [0.0, 0.5, 0.5], beta=float("inf")),
            0.6,
            places=6,
        )
        self.assertEqual(forge_v9.run_crn_successive_halving(["a"], lambda *_: {}, rungs=()), [])

        # Soft drop weights prioritize high-burn / high-stuck slots while keeping >= 1.0 everywhere.
        dw = forge_v9.compute_drop_weights({100: [10, 0, 0], 200: [0, 8, 4], 300: [2, 2, 2]})
        self.assertGreater(dw[200], dw[300])
        self.assertGreater(dw[300], dw[100])
        self.assertGreaterEqual(dw[100], 1.0)

        # Trio x Speed-Bin archive keeps distinct tempo bins on the same trio.
        recs = [
            {"chars": [1101, 1201, 1301], "name": "fast_a", "stage1": {"fitness": 0.62, "mean_round": 3.1}},
            {"chars": [1101, 1201, 1301], "name": "fast_b", "stage1": {"fitness": 0.58, "mean_round": 3.5}},
            {"chars": [1101, 1201, 1301], "name": "slow_a", "stage1": {"fitness": 0.55, "mean_round": 5.8}},
        ]
        arch = forge_v9.select_trio_speed_archive(recs, max_per_cell=1)
        self.assertEqual([r["name"] for r in arch], ["fast_a", "slow_a"])

        # CRN Successive Halving shares exact rung_seed across all survivors per rung.
        seen_seeds: dict[int, set[int]] = {}

        def _fake_eval(code: str, games: int, rseed: int) -> dict[str, float]:
            seen_seeds.setdefault(games, set()).add(rseed)
            return {"win_rate": 0.9 if code == "best" else 0.4}

        res = forge_v9.run_crn_successive_halving(
            ["d1", "d2", "best", "d3", "d4", "d5"],
            _fake_eval,
            rungs=(16, 32, 64),
            seed=99,
            top_k=2,
        )
        self.assertEqual(res[0]["share_code"], "best")
        for g_b, seeds_used in seen_seeds.items():
            self.assertEqual(len(seeds_used), 1, f"rung {g_b} did not share CRN seed")

        # mutate_package_strict supports k_slots=1 singletons + drop_weights.
        decks = df.load_decks(META_TOML)
        ch, cr = native.decode_share_code_full(decks[0]["share_code"])
        legal = [int(c) for c in native.legal_cards_for_team([int(x) for x in ch], True)]
        mut1 = forge_v9.mutate_package_strict(
            [int(x) for x in ch],
            sorted(int(x) for x in cr),
            legal,
            random.Random(7),
            k_slots=1,
            drop_weights={int(cr[0]): 10.0},
        )
        self.assertIsNotNone(mut1)
        assert mut1 is not None
        self.assertEqual(len(mut1[0]), 30)

    def test_cross_batched_crn_invariance_and_card_telemetry(self) -> None:
        decks = df.load_decks(META_TOML)[:3]
        net = RetaimNetV9(RetaimNetV9Config.v9_fast_val(d_model=64, n_heads=4, n_layers=2)).eval()
        ev = forge_v9.BlindDeckEvaluator(net, torch.device("cpu"), num_workers=2, max_batch=64)
        c0 = str(decks[0]["share_code"])
        opps = [str(decks[1]["share_code"]), str(decks[2]["share_code"])]

        # Passing the exact same candidate twice in one cross-batched call MUST yield 100%
        # bit-identical scores and card telemetry (proving crn_group_size CRN invariance!).
        batched = ev.evaluate_candidates_batched(
            [c0, c0],
            opps,
            seed=20261227,
            num_worlds=1,
            sims_per_world=2,
            max_lethal_depth=3,
            collect_telemetry=True,
        )
        self.assertEqual(len(batched), 2)
        self.assertEqual(batched[0]["pair_scores"], batched[1]["pair_scores"])
        self.assertEqual(batched[0]["main_wr"], batched[1]["main_wr"])
        self.assertEqual(batched[0]["card_telemetry"], batched[1]["card_telemetry"])
        # At least one starting-30 card should be played, tuned, or left stuck at DeclareEnd.
        tot_events = sum(sum(v) for v in batched[0]["card_telemetry"].values())
        self.assertGreater(tot_events, 0)

    def test_card_grounding_prompt_and_strict_proposal_validation(self) -> None:
        decks = df.load_decks(META_TOML)
        chars_raw, cards_raw = native.decode_share_code_full(decks[0]["share_code"])
        chars = (int(chars_raw[0]), int(chars_raw[1]), int(chars_raw[2]))
        cards = [int(c) for c in cards_raw]
        legal = [int(c) for c in native.legal_cards_for_team(list(chars), True)]

        if (cg.DEFAULT_ASSETS_DATA_DIR / "CHS" / "characters.json").is_file():
            store = cg.CardFactStore.load(lang="CHS")
        else:
            with tempfile.TemporaryDirectory() as td:
                chs_dir = Path(td) / "CHS"
                chs_dir.mkdir(parents=True, exist_ok=True)
                chars_payload = [
                    {
                        "id": cid,
                        "name": f"Char_{cid}",
                        "tags": ["GCG_TAG_ELEMENT_PYRO"],
                        "skills": [
                            {
                                "name": "SkillA",
                                "type": "GCG_SKILL_TAG_E",
                                "playCost": [{"type": "GCG_COST_DICE_PYRO", "count": 3}],
                                "description": "Deal 3 DMG.",
                            }
                        ],
                    }
                    for cid in chars
                ]
                ents_payload = [
                    {
                        "id": eid,
                        "name": f"Card_{eid}",
                        "tags": ["GCG_TAG_EVENT"],
                        "playCost": [{"type": "GCG_COST_DICE_SAME", "count": 1}],
                        "description": "Draw 1 card.",
                    }
                    for eid in sorted(set(cards) | set(legal[:40]))
                ]
                (chs_dir / "characters.json").write_text(
                    json.dumps(chars_payload), encoding="utf-8"
                )
                (chs_dir / "entities.json").write_text(
                    json.dumps(ents_payload), encoding="utf-8"
                )
                store = cg.CardFactStore.load(data_dir=Path(td), lang="CHS")

        prompt = store.build_reevo_prompt(
            chars,
            cards,
            legal,
            card_telemetry={cards[0]: [1, 5, 3]},
            losing_matchups=["vs MetaAggro: 38.0%"],
            max_shortlist=30,
        )
        self.assertIn("play=1 tune=5(83%) stuck=3", prompt)
        self.assertIn("vs MetaAggro: 38.0%", prompt)
        self.assertLess(len(prompt), 25_000)

        # Find a legal non-singleton card not currently at 2 copies to build a valid swap.
        leg_ids, bls_ids = native.singleton_card_ids()
        sing_set = set(leg_ids) | set(bls_ids)
        cnts = Counter(cards)
        rem_card = next(cid for cid, c in cnts.items() if c == 2 and cid not in sing_set)
        add_card = next(cid for cid in legal if cnts.get(cid, 0) == 0 and cid not in sing_set)

        payload = {
            "proposals": [
                # Valid 1-card split (2->1+1)
                {"remove": [rem_card], "add": [add_card], "rationale": "1-of flex split"},
                # Invalid: 2 Arcane Legends
                {"remove": [rem_card, rem_card], "add": [leg_ids[0], leg_ids[1]], "rationale": "illegal legends"},
                # Invalid: 2 Elemental Blessings
                {"remove": [rem_card, rem_card], "add": [bls_ids[0], bls_ids[1]], "rationale": "illegal blessings"},
                # Invalid: mismatched length
                {"remove": [rem_card], "add": [add_card, add_card], "rationale": "bad len"},
            ]
        }
        # Wrap JSON in prose containing curly-brace tags (e.g. {SUPPORT}, {FOOD}) to verify
        # non-greedy extraction; also verify unequippable weapon & bool IDs are rejected.
        unequippable_weapons = [
            int(c)
            for c in native.legal_cards_for_team(list(chars), False)
            if int(c) not in set(legal)
        ]
        if unequippable_weapons:
            payload["proposals"].append(
                {
                    "remove": [rem_card],
                    "add": [unequippable_weapons[0]],
                    "rationale": "unequippable weapon",
                }
            )
        payload["proposals"].append(
            {"remove": [rem_card], "add": [True], "rationale": "bool id"}
        )
        wrapped = (
            "Analysis: replace {SUPPORT} and {FOOD} bricks with a 1-of flex.\n"
            "```json\n"
            + json.dumps(payload)
            + "\n```\nDone {OK}."
        )
        valid, rej = cg.parse_and_validate_proposals(chars, cards, wrapped)
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0]["swap_k"], 1)
        self.assertEqual(len(rej), 4 + (1 if unequippable_weapons else 0))


if __name__ == "__main__":
    unittest.main()
