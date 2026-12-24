# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for Phase C2 `scripts/deck_forge.py` and strict share-code PyO3 helpers."""

from __future__ import annotations

import ctypes
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import deck_forge as df

from retaim_train import _retaim_native as native

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class TestDeckForge(unittest.TestCase):
    def test_share_code_roundtrip_and_strict_rejects(self) -> None:
        # All classic.toml decks must satisfy tournament-strict validation.
        classic = df.load_decks(REPO_ROOT / "decks" / "classic.toml")
        for d in classic:
            chars, cards = native.decode_share_code_full(d["share_code"])
            re_encoded = native.encode_share_code_strict(list(chars), list(cards))
            chars2, cards2 = native.decode_share_code_full(re_encoded)
            self.assertEqual(list(chars), list(chars2))
            self.assertEqual(Counter(cards), Counter(cards2))

        # meta.toml: 19/20 strict-legal; deck 14 (Citlali-Yelan-Mavuika) has 2 Arcane Legends
        # (server-legal under verify_deck_parts, rejected by tournament-strict verify_deck_strict).
        decks = df.load_decks(REPO_ROOT / "decks" / "meta.toml")
        strict_fail_indices: list[int] = []
        for idx, d in enumerate(decks):
            chars, cards = native.decode_share_code_full(d["share_code"])
            self.assertEqual(len(chars), 3)
            self.assertEqual(len(cards), 30)
            try:
                re_encoded = native.encode_share_code_strict(list(chars), list(cards))
            except ValueError as exc:
                self.assertIn("Arcane Legend", str(exc))
                strict_fail_indices.append(idx)
                continue
            chars2, cards2 = native.decode_share_code_full(re_encoded)
            self.assertEqual(list(chars), list(chars2))
            self.assertEqual(Counter(cards), Counter(cards2))
        self.assertEqual(strict_fail_indices, [14])

        # Reject 2 distinct Arcane Legends (330001 + 330002) under verify_deck_strict.
        base_chars, base_cards = native.decode_share_code_full(decks[0]["share_code"])
        bad_legend_cards = list(base_cards)
        bad_legend_cards[0] = 330001
        bad_legend_cards[1] = 330002
        with self.assertRaises(ValueError):
            native.encode_share_code_strict(list(base_chars), bad_legend_cards)

        # Reject a talent card belonging to a character not on the team (1101 Ganyu -> 211011).
        non_ganyu = next(
            d for d in decks if 1101 not in native.decode_share_code_full(d["share_code"])[0]
        )
        nk_chars, nk_cards = native.decode_share_code_full(non_ganyu["share_code"])
        bad_talent_cards = list(nk_cards)
        bad_talent_cards[0] = 211011
        with self.assertRaises(ValueError):
            native.encode_share_code_strict(list(nk_chars), bad_talent_cards)

    def test_legal_cards_for_team_and_swap_generation(self) -> None:
        decks = df.load_decks(REPO_ROOT / "decks" / "meta.toml")
        base_code = decks[0]["share_code"]
        chars_raw, cards_raw = native.decode_share_code_full(base_code)
        chars = (int(chars_raw[0]), int(chars_raw[1]), int(chars_raw[2]))
        cards = tuple(int(c) for c in cards_raw)

        legal = native.legal_cards_for_team(list(chars))
        self.assertGreater(len(legal), 100)
        self.assertEqual(legal, sorted(set(legal)))
        # Every card currently in the valid deck must be in legal_cards_for_team.
        legal_set = set(legal)
        for cid in cards:
            self.assertIn(cid, legal_set)

        cand_pool = df.build_candidate_cards(
            chars,
            candidate_pools=[REPO_ROOT / "decks" / "meta.toml"],
            all_legal=False,
        )
        self.assertTrue(set(cand_pool).issubset(legal_set))
        swaps = df.generate_swap_candidates(chars, cards, cand_pool, max_swaps=12)
        self.assertEqual(len(swaps), 12)
        for sw in swaps:
            self.assertEqual(sw["copies"], 2)
            self.assertEqual(len(sw["cards"]), 30)
            # Re-verify roundtrip legality of every emitted share code.
            c2, k2 = native.decode_share_code_full(sw["share_code"])
            self.assertEqual(list(chars), list(c2))
            self.assertEqual(len(k2), 30)

        # max_swaps=0 returns empty list cleanly.
        self.assertEqual(df.generate_swap_candidates(chars, cards, cand_pool, max_swaps=0), [])

        # Singletons toggle adds 1-copy swaps.
        swaps_1 = df.generate_swap_candidates(
            chars, cards, cand_pool[:10], include_singletons=True, max_swaps=None
        )
        self.assertTrue(any(sw["copies"] == 1 for sw in swaps_1))

    def test_eval_paired_share_codes_uses_int64_and_seat_parity(self) -> None:
        decks = df.load_decks(REPO_ROOT / "decks" / "meta.toml")
        code = decks[0]["share_code"]
        seen: list[dict[str, object]] = []

        class _FakeNet:
            def forward_policy(self, obs_t, tok_t, eq_t, msk_t):
                b = obs_t.shape[0]
                logits = torch.zeros((b, native.ACTION_SPACE_SIZE), dtype=torch.float32)
                logits[:, 67] = 1.0
                return logits, None

        class _FakeEnv:
            def __init__(self, n: int) -> None:
                self.n = n

            def encode_all_into_ptrs(self, _ptrs) -> None:
                pass

            def step_range_into_ptrs(self, _s, _e, actions_ptr, is_i64, ptrs) -> None:
                seen.append({"is_i64": is_i64})
                arr = (ctypes.c_int64 * self.n).from_address(actions_ptr)
                assert all(arr[k] == 67 for k in range(self.n))
                dones = (ctypes.c_uint8 * self.n).from_address(ptrs.dones)
                winners = (ctypes.c_uint8 * self.n).from_address(ptrs.winners)
                for k in range(self.n):
                    dones[k] = 1
                    # Candidate at seat k % 2 wins 3 of 4 games (pair 0: 1,1 -> 1.0; pair 1: 1,0 -> 0.5).
                    winners[k] = (k % 2) if k != 3 else (1 - (k % 2))

        def _fake_paired(num_games, seed, path_a, path_b):
            seen.append({"n": num_games, "seed": seed, "a": Path(path_a).name, "b": Path(path_b).name})
            return _FakeEnv(num_games)

        with mock.patch.object(native.PyBatchEnv, "paired_focus_eval", side_effect=_fake_paired):
            st = df.eval_paired_share_codes(
                _FakeNet(),
                torch.device("cpu"),
                code,
                REPO_ROOT / "decks" / "meta.toml",
                4,
                77,
            )
        self.assertTrue(seen[1]["is_i64"])
        self.assertEqual(seen[0]["a"], "cand.toml")
        self.assertEqual(st["played"], 4)
        self.assertEqual(st["wins"], 3)
        self.assertEqual(st["losses"], 1)
        self.assertAlmostEqual(st["win_rate"], 0.75, places=6)
        self.assertAlmostEqual(st["seat_0_wr"], 1.0, places=6)
        self.assertAlmostEqual(st["seat_1_wr"], 0.5, places=6)
        self.assertIn("mean_round", st)

    def test_significance_gate_accepts_real_and_rejects_noise(self) -> None:
        # Noise-floor +0.5 pp swap must be rejected.
        noise = [{"label": "-2x1+2x2", "win_rate": 0.505, "played": 128, "share_code": "X"}]
        self.assertIsNone(df.select_promoted_swap(0.50, noise, min_delta_pp=3.0))

        # 0-game or NaN swaps must be rejected fail-closed.
        zero_g = [{"label": "-2x1+2x2", "win_rate": 0.50, "played": 0, "share_code": "BAD"}]
        self.assertIsNone(df.select_promoted_swap(0.40, zero_g, min_delta_pp=3.0))
        nan_wr = [{"label": "-2x1+2x2", "win_rate": float("nan"), "played": 128, "share_code": "BAD"}]
        self.assertIsNone(df.select_promoted_swap(0.50, nan_wr, min_delta_pp=3.0))
        self.assertIsNone(
            df.select_promoted_swap(float("nan"), [{"label": "x", "win_rate": 0.8, "played": 128}], min_delta_pp=3.0)
        )

        # +6.0 pp swap with weak H2H CI low (< 0.50) must be rejected.
        weak_h2h = [
            {
                "label": "-2x1+2x2",
                "win_rate": 0.56,
                "played": 128,
                "share_code": "X",
                "h2h": {"win_rate": 0.54, "played": 128, "paired_score_ci_95": [0.46, 0.62]},
            }
        ]
        self.assertIsNone(
            df.select_promoted_swap(0.50, weak_h2h, min_delta_pp=3.0, h2h_min_ci_low=0.50, require_h2h=True)
        )

        # +8.0 pp swap with confirmed H2H CI >= 0.50 must be promoted.
        strong = [
            {
                "label": "-2x1+2x2",
                "win_rate": 0.58,
                "played": 128,
                "share_code": "VALID",
                "h2h": {"win_rate": 0.625, "played": 128, "paired_score_ci_95": [0.53, 0.72]},
            }
        ]
        promoted = df.select_promoted_swap(
            0.50, strong, min_delta_pp=3.0, h2h_min_ci_low=0.50, require_h2h=True
        )
        self.assertIsNotNone(promoted)
        self.assertEqual(promoted["share_code"], "VALID")

        # Require H2H rejects missing H2H or 0-game H2H fail-closed.
        no_h2h = [{"label": "-2x1+2x2", "win_rate": 0.60, "played": 128, "share_code": "X"}]
        self.assertIsNone(df.select_promoted_swap(0.50, no_h2h, min_delta_pp=3.0, require_h2h=True))
        zero_h2h = [
            {
                "label": "-2x1+2x2",
                "win_rate": 0.60,
                "played": 128,
                "share_code": "X",
                "h2h": {"win_rate": 0.65, "played": 0, "paired_score_ci_95": [0.55, 0.75]},
            }
        ]
        self.assertIsNone(df.select_promoted_swap(0.50, zero_h2h, min_delta_pp=3.0, require_h2h=True))

    def test_refine_deck_validation_and_multi_legend_base(self) -> None:
        decks = df.load_decks(REPO_ROOT / "decks" / "meta.toml")
        multi_legend_code = decks[14]["share_code"]
        opp_path = REPO_ROOT / "decks" / "meta.toml"

        with self.assertRaises(ValueError):
            df.refine_deck(None, torch.device("cpu"), multi_legend_code, opp_path, [], h2h_games=-4)
        with self.assertRaises(ValueError):
            df.refine_deck(None, torch.device("cpu"), multi_legend_code, opp_path, [], h2h_min_ci_low=0.0)
        with self.assertRaises(FileNotFoundError):
            df.refine_deck(None, torch.device("cpu"), multi_legend_code, Path("/nonexistent.toml"), [])

        # Mock eval_paired_share_codes to confirm multi-legend base runs & records base_is_strict_legal=False.
        def _fake_eval(_net, _dev, code, _opp, n, _seed, *, step_cap=1200):
            wr = 0.50 if code == multi_legend_code else 0.625
            return {
                "played": n,
                "unfinished": 0,
                "wins": int(wr * n),
                "losses": int((1.0 - wr) * n),
                "draws": 0,
                "win_rate": wr,
                "paired_score_ci_95": [max(0.0, wr - 0.05), min(1.0, wr + 0.05)],
                "elo_delta": 0.0,
                "paired_elo_ci_95": [0.0, 0.0],
            }

        # Multi-legend base (meta.toml[14]) does not crash; all 2-copy swaps remain non-strict-legal.
        with mock.patch.object(df, "eval_paired_share_codes", side_effect=_fake_eval):
            res_ml = df.refine_deck(
                None,
                torch.device("cpu"),
                multi_legend_code,
                opp_path,
                [331202, 331201, 332004],
                games=16,
                h2h_games=16,
                max_swaps=2,
                seed=0xFFFF_FFF0,
            )
        self.assertFalse(res_ml["base_is_strict_legal"])
        self.assertEqual(res_ml["num_swaps_evaluated"], 0)
        self.assertIsNone(res_ml["promoted"])

        # Strict-legal base (meta.toml[0]) evaluates 2 swaps, wraps u32 h2h_seed, and promotes.
        strict_code = decks[0]["share_code"]
        strict_chars = native.decode_share_code_full(strict_code)[0]
        strict_pool = df.build_candidate_cards(
            (int(strict_chars[0]), int(strict_chars[1]), int(strict_chars[2])),
            candidate_pools=[opp_path],
            all_legal=False,
        )
        def _fake_eval_strict(_net, _dev, code, _opp, n, _seed, *, step_cap=1200):
            wr = 0.50 if code == strict_code else 0.625
            return {
                "played": n,
                "unfinished": 0,
                "wins": int(wr * n),
                "losses": int((1.0 - wr) * n),
                "draws": 0,
                "win_rate": wr,
                "paired_score_ci_95": [max(0.0, wr - 0.05), min(1.0, wr + 0.05)],
                "elo_delta": 0.0,
                "paired_elo_ci_95": [0.0, 0.0],
            }

        with mock.patch.object(df, "eval_paired_share_codes", side_effect=_fake_eval_strict):
            res = df.refine_deck(
                None,
                torch.device("cpu"),
                strict_code,
                opp_path,
                strict_pool,
                games=16,
                h2h_games=16,
                max_swaps=2,
                seed=0xFFFF_FFF0,
            )
        self.assertTrue(res["base_is_strict_legal"])
        self.assertEqual(res["num_swaps_evaluated"], 2)
        self.assertIsNotNone(res["promoted"])

    def test_legal_cards_weapon_filter(self) -> None:
        # [1101 Ganyu (Bow), 1201 Barbara (Catalyst), 1301 Diluc (Claymore)]? Pick a 0-Claymore team!
        # 1101 Ganyu (Bow), 1201 Barbara (Catalyst), 1401 Fischl (Bow) -> 0 Claymore users.
        team = [1101, 1201, 1401]
        filtered = set(native.legal_cards_for_team(team))
        unfiltered = set(native.legal_cards_for_team(team, filter_weapons=False))
        # 311301 (White Iron Greatsword) & 311303 (Wolf's Gravestone) are Claymores.
        self.assertIn(311301, unfiltered)
        self.assertIn(311303, unfiltered)
        self.assertNotIn(311301, filtered)
        self.assertNotIn(311303, filtered)
        # 311101 (Magic Guide, Catalyst) and 311201 (Raven Bow, Bow) must remain legal.
        self.assertIn(311101, filtered)
        self.assertIn(311201, filtered)
        self.assertTrue(filtered.issubset(unfiltered))

    def test_paired_diff_stats_and_holdout_gate(self) -> None:
        # Exact paired diff math: d = [+0.5, +0.5, +0.5, +0.5] -> +50.0 pp, SE=0.0.
        st_const = df.paired_diff_stats_pp([0.0, 0.5, 0.0, 0.5], [0.5, 1.0, 0.5, 1.0])
        self.assertEqual(st_const["n_pairs"], 4)
        self.assertAlmostEqual(st_const["delta_pp"], 50.0, places=3)
        self.assertAlmostEqual(st_const["se_pp"], 0.0, places=3)
        self.assertEqual(st_const["ci_95_pp"], [50.0, 50.0])

        # Fail-closed when < 2 valid pairs or mismatched lengths; CI clamped to [-100, 100].
        st_one = df.paired_diff_stats_pp([0.5], [1.0])
        self.assertEqual(st_one["ci_95_pp"], [-100.0, 100.0])
        st_zero = df.paired_diff_stats_pp([None], [1.0])
        self.assertEqual(st_zero["n_pairs"], 0)
        self.assertEqual(st_zero["ci_95_pp"], [-100.0, 100.0])
        with self.assertRaises(ValueError):
            df.paired_diff_stats_pp([0.0, 0.5], [1.0, 1.0, 0.0])
        st_clamp = df.paired_diff_stats_pp([0.0, 0.5], [1.0, 1.0])
        self.assertLessEqual(st_clamp["ci_95_pp"][1], 100.0)
        self.assertGreaterEqual(st_clamp["ci_95_pp"][0], -100.0)

        # Heavy Blessing weight (331004) must still produce strict-legal seeds with <= 1 Blessing.
        _, blessing_raw = native.singleton_card_ids()
        blessing_ids = {int(c) for c in blessing_raw}
        self.assertGreaterEqual(len(blessing_ids), 2)
        blessing_pool = sorted(set(df.build_candidate_cards((1101, 1201, 1401), all_legal=False)) | {331004, 331005})
        heavy_weights = {c: (100.0 if c in (331004, 331005) else 1.0) for c in blessing_pool}
        b_seeds = df.generate_from_scratch_seeds(
            (1101, 1201, 1401), blessing_pool, heavy_weights, num_seeds=8, seed=99
        )
        self.assertEqual(len(b_seeds), 8)
        for sc in b_seeds:
            ch_s, ca_s = native.decode_share_code_full(sc)
            native.encode_share_code_strict(list(ch_s), list(ca_s))
            blessing_cnt = sum(1 for c in ca_s if int(c) in blessing_ids)
            self.assertLessEqual(blessing_cnt, 1)

        # Day-0 card weight floor is opt-in (default 0.0) and can be scoped to `day0_ids`.
        day0_cid = 999999
        junk_cid = 999998
        w_default = df.build_card_weights(
            [day0_cid, junk_cid, 332004], [REPO_ROOT / "decks" / "meta.toml"], smoothing=0.25
        )
        self.assertEqual(w_default[day0_cid], 0.25)
        self.assertEqual(w_default[junk_cid], 0.25)
        self.assertGreater(w_default[332004], 1.0)
        w_scoped = df.build_card_weights(
            [day0_cid, junk_cid],
            [REPO_ROOT / "decks" / "meta.toml"],
            smoothing=0.25,
            day0_floor=1.0,
            day0_ids={day0_cid},
        )
        self.assertEqual(w_scoped[day0_cid], 1.0)
        self.assertEqual(w_scoped[junk_cid], 0.25)
        with self.assertRaises(ValueError):
            df.build_card_weights([day0_cid], day0_floor=-0.1)

        # Stage-2 fresh-seed holdout gate: reject Winner's-Curse mirage, accept confirmed swap.
        mirage = [
            {
                "label": "-2x1+2x2",
                "win_rate": 0.62,
                "played": 512,
                "share_code": "MIRAGE",
                "holdout": {
                    "played": 2048,
                    "delta_pp": 0.8,
                    "paired_diff_ci_95_pp": [-1.1, 2.7],
                },
            }
        ]
        self.assertIsNone(
            df.select_promoted_swap(0.50, mirage, min_delta_pp=3.0, require_holdout=True)
        )
        # Fails closed when holdout dict is missing or played == 0.
        self.assertIsNone(
            df.select_promoted_swap(
                0.50,
                [{"label": "x", "win_rate": 0.65, "played": 512, "share_code": "X"}],
                min_delta_pp=3.0,
                require_holdout=True,
            )
        )
        confirmed = [
            {
                "label": "-2x1+2x2",
                "win_rate": 0.58,
                "played": 512,
                "share_code": "REAL",
                "holdout": {
                    "played": 2048,
                    "delta_pp": 4.2,
                    "paired_diff_ci_95_pp": [1.8, 6.6],
                },
            }
        ]
        got = df.select_promoted_swap(0.50, confirmed, min_delta_pp=3.0, require_holdout=True)
        self.assertIsNotNone(got)
        self.assertEqual(got["share_code"], "REAL")

    def test_build_deck_from_scratch_cpu_smoke_and_chs_dossier(self) -> None:
        opp_path = REPO_ROOT / "decks" / "meta.toml"
        chars = (1101, 1201, 1401)
        cand_pool = df.build_candidate_cards(chars, candidate_pools=[opp_path], all_legal=False)
        self.assertNotIn(311301, cand_pool)
        weights = df.build_card_weights(cand_pool, [opp_path])

        def _fake_eval(_net, _dev, code, _opp, n, _seed, *, step_cap=1200):
            self.assertEqual(step_cap, 1200)
            _, k = native.decode_share_code_full(code)
            score = 0.5 + 0.01 * (sum(int(c) % 7 for c in k) % 10)
            pairs = [score if (i % 2 == 0) else 0.5 for i in range(n // 2)]
            return {
                "played": n,
                "unfinished": 0,
                "wins": int(score * n),
                "losses": int((1.0 - score) * n),
                "draws": 0,
                "win_rate": round(score, 6),
                "paired_score_ci_95": [0.4, 0.7],
                "elo_delta": 0.0,
                "paired_elo_ci_95": [0.0, 0.0],
                "_pair_means": pairs,
            }

        with mock.patch.object(df, "eval_paired_share_codes", side_effect=_fake_eval):
            res = df.build_deck(
                None,
                torch.device("cpu"),
                chars,
                opp_path,
                cand_pool,
                weights,
                num_seeds=4,
                games=8,
                build_rounds=1,
                max_swaps_per_round=4,
                holdout_games=8,
                seed=11,
            )
        self.assertEqual(res["mode"], "build")
        self.assertEqual(len(res["built_cards"]), 30)
        # Re-verify strict legality and zero Claymores on 0-Claymore team.
        native.encode_share_code_strict(list(chars), res["built_cards"])
        self.assertNotIn(311301, res["built_cards"])
        self.assertNotIn(311303, res["built_cards"])
        self.assertFalse(res["search_verified"])

        # Deterministic CHS dossier fixture (upstream `CHS/names.json` is untracked in fresh CI checkouts).
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fixture_path = tmp_p / "names.json"
            fixture_path.write_text(
                json.dumps(
                    {
                        "1101": "甘雨",
                        "1201": "芭芭拉",
                        "1401": "菲谢尔",
                        "332004": "运筹帷幄",
                        "331101": "元素共鸣：交织之冰",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            chs = df.load_chs_names(fixture_path)
            self.assertEqual(len(chs), 5)
            self.assertEqual(df.load_chs_names(tmp_p / "missing.json"), {})

        md = df.render_chs_dossier(res, chs)
        self.assertIn("甘雨", md)
        self.assertIn("芭芭拉", md)
        self.assertIn("菲谢尔", md)
        self.assertIn(res["built_share_code"], md)
        self.assertIn("SO-ISMCTS", md)

        # Refine dossier renders Chinese card names cleanly (no raw -2x332004).
        fake_refine = {
            "mode": "refine",
            "characters": list(chars),
            "base_share_code": res["built_share_code"],
            "promoted_share_code": None,
            "verdict": "no_promotion_base_near_optimal",
            "search_verified": False,
            "base_stats": {"win_rate": 0.5, "played": 512},
            "num_swaps_evaluated": 20,
            "top_swaps": [
                {
                    "remove": [332004, 332004],
                    "add": [331101, 331101],
                    "delta_pp": 2.1,
                    "paired_diff_ci_95_pp": [-0.5, 4.7],
                    "share_code": res["built_share_code"],
                }
            ],
            "matchups": [],
        }
        md_ref = df.render_chs_dossier(fake_refine, chs)
        self.assertIn("运筹帷幄", md_ref)
        self.assertIn("元素共鸣：交织之冰", md_ref)

        # Also verify real upstream CHS/names.json when present (e.g., local dev checkouts).
        if df.DEFAULT_CHS_NAMES_JSON.is_file():
            real_chs = df.load_chs_names()
            self.assertGreater(len(real_chs), 1000)
            self.assertIn("甘雨", df.render_chs_dossier(res, real_chs))
            self.assertIn("运筹帷幄", df.render_chs_dossier(fake_refine, real_chs))


if __name__ == "__main__":
    unittest.main()
