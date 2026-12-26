# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integration tests for M2.2b PyO3 native APIs (`v9` curriculum, lethal miner, `paired_deck_eval`)."""

from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

import torch

from retaim_train import _retaim_native as native

REPO_ROOT = Path(__file__).resolve().parents[2]
META_TOML = REPO_ROOT / "decks" / "meta.toml"


def _alloc_step_buffers(n: int) -> tuple[dict[str, torch.Tensor], native.StepBufPtrs]:
    bufs = {
        "actor_obs": torch.zeros((n, native.ACTOR_OBS_DIM), dtype=torch.float32),
        "critic_priv": torch.zeros((n, native.PRIVILEGED_DIM), dtype=torch.float32),
        "token_ids": torch.zeros((n, native.NUM_ENTITY_TOKENS), dtype=torch.int32),
        "char_equip_ids": torch.zeros((n, native.CHAR_EQUIP_SLOTS), dtype=torch.int32),
        "action_mask_f32": torch.zeros((n, native.ACTION_SPACE_SIZE), dtype=torch.float32),
        "next_actors": torch.zeros((n,), dtype=torch.uint8),
        "rewards": torch.zeros((n,), dtype=torch.float32),
        "dones": torch.zeros((n,), dtype=torch.uint8),
        "winners": torch.full((n,), 255, dtype=torch.uint8),
        "finished_rounds": torch.zeros((n,), dtype=torch.uint16),
        "finished_focus_seat": torch.full((n,), 255, dtype=torch.uint8),
        "cur_rounds": torch.zeros((n,), dtype=torch.uint16),
        "cur_hp_diff_p0": torch.zeros((n,), dtype=torch.int16),
        "cur_char_alive_bits": torch.zeros((n,), dtype=torch.uint8),
        "finished_hp_diff_p0": torch.zeros((n,), dtype=torch.int16),
        "finished_char_alive_bits": torch.zeros((n,), dtype=torch.uint8),
        "opp_hand_ids": torch.zeros((n, native.OPP_HAND_SLOTS), dtype=torch.int32),
        "my_deck_ids": torch.zeros((n, native.MY_DECK_SLOTS), dtype=torch.int32),
        "cur_nrs_packed": torch.zeros((n,), dtype=torch.uint32),
        "finished_first_ko_who": torch.full((n,), 255, dtype=torch.uint8),
        "finished_first_ko_round": torch.zeros((n,), dtype=torch.uint8),
        "finished_slice_id": torch.full((n,), 255, dtype=torch.uint8),
    }
    ptrs = native.StepBufPtrs(
        n,
        False,
        bufs["actor_obs"].data_ptr(),
        bufs["critic_priv"].data_ptr(),
        bufs["token_ids"].data_ptr(),
        bufs["char_equip_ids"].data_ptr(),
        bufs["action_mask_f32"].data_ptr(),
        bufs["next_actors"].data_ptr(),
        bufs["rewards"].data_ptr(),
        bufs["dones"].data_ptr(),
        bufs["winners"].data_ptr(),
        bufs["finished_rounds"].data_ptr(),
        bufs["finished_focus_seat"].data_ptr(),
        bufs["cur_rounds"].data_ptr(),
        bufs["cur_hp_diff_p0"].data_ptr(),
        bufs["cur_char_alive_bits"].data_ptr(),
        bufs["finished_hp_diff_p0"].data_ptr(),
        bufs["finished_char_alive_bits"].data_ptr(),
        bufs["opp_hand_ids"].data_ptr(),
        bufs["my_deck_ids"].data_ptr(),
        bufs["cur_nrs_packed"].data_ptr(),
        bufs["finished_first_ko_who"].data_ptr(),
        bufs["finished_first_ko_round"].data_ptr(),
        bufs["finished_slice_id"].data_ptr(),
    )
    return bufs, ptrs


def _alloc_search_io(max_batch: int) -> tuple[dict[str, torch.Tensor], native.SearchIoPtrs]:
    bufs = {
        "in_obs": torch.zeros((max_batch, native.ACTOR_OBS_DIM), dtype=torch.float32),
        "in_tok": torch.zeros((max_batch, native.NUM_ENTITY_TOKENS), dtype=torch.int32),
        "in_eq": torch.zeros((max_batch, native.CHAR_EQUIP_SLOTS), dtype=torch.int32),
        "in_mask": torch.zeros((max_batch, native.ACTION_SPACE_SIZE), dtype=torch.float32),
        "out_root": torch.zeros((max_batch, native.ROOT_BELIEF_STRIDE), dtype=torch.float32),
        "out_leaves": torch.zeros((max_batch, native.LEAVES_STRIDE), dtype=torch.float32),
        "out_anchor": torch.zeros((max_batch,), dtype=torch.int32),
    }
    ptrs = native.SearchIoPtrs(
        max_batch,
        bufs["in_obs"].data_ptr(),
        bufs["in_tok"].data_ptr(),
        bufs["in_eq"].data_ptr(),
        bufs["in_mask"].data_ptr(),
        bufs["out_root"].data_ptr(),
        bufs["out_leaves"].data_ptr(),
        bufs["out_anchor"].data_ptr(),
    )
    return bufs, ptrs


def _pick_skill_or_first(mask: torch.Tensor) -> torch.Tensor:
    n = mask.shape[0]
    acts = torch.zeros((n,), dtype=torch.int32)
    for i in range(n):
        row = mask[i]
        chosen = None
        for idx in range(3, 7):
            if row[idx] > 0.5:
                chosen = idx
                break
        if chosen is None:
            nz = torch.nonzero(row > 0.5, as_tuple=False)
            chosen = int(nz[0].item()) if nz.numel() > 0 else 67
        acts[i] = chosen
    return acts


def _load_meta_share_codes(count: int = 2) -> list[str]:
    with META_TOML.open("rb") as f:
        data = tomllib.load(f)
    return [d["share_code"] for d in data["deck"][:count]]


class TestM22bNative(unittest.TestCase):
    def test_v9_curriculum_nrs_and_my_deck_ids(self) -> None:
        n = 64
        env = native.PyBatchEnv(n, 20261225, 0.0, str(META_TOML), 0.0)
        with self.assertRaises(ValueError):
            env.configure_v9_curriculum(None, [0.0, 0.0, 0.0, 0.0])
        for bad_mirror in (-0.1, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                env.configure_v9_curriculum(None, [0.25, 0.20, 0.40, 0.15], bad_mirror)
        env.configure_v9_curriculum(None, [1.0, 0.0, 0.0, 0.0], 1.0)
        m_bufs, m_ptrs = _alloc_step_buffers(n)
        env.encode_all_into_ptrs(m_ptrs)
        tok = m_bufs["token_ids"]
        for i in range(n):
            self.assertEqual(sorted(tok[i, 0:3].tolist()), sorted(tok[i, 3:6].tolist()))
        env.configure_v9_curriculum(None, [0.25, 0.20, 0.40, 0.15])

        bufs, ptrs = _alloc_step_buffers(n)
        env.encode_all_into_ptrs(ptrs)

        md = bufs["my_deck_ids"]
        self.assertEqual(tuple(md.shape), (n, native.MY_DECK_SLOTS))
        self.assertTrue(bool((md > 0).all().item()))
        self.assertTrue(bool((md < native.DENSE_VOCAB_SIZE).all().item()))
        self.assertTrue(bool((md[:, 1:] >= md[:, :-1]).all().item()))

        nrs = bufs["cur_nrs_packed"].to(torch.int64)
        self.assertTrue(bool((((nrs >> 28) & 0x3) == 3).all().item()))
        for shift in (0, 4, 8, 12, 16, 20, 24):
            field = (nrs >> shift) & 0xF
            self.assertTrue(bool(((field >= 0) & (field <= 15)).all().item()))

        seen_slices: set[int] = set()
        saw_ko = False
        for _ in range(240):
            acts = _pick_skill_or_first(bufs["action_mask_f32"])
            env.step_range_into_ptrs(0, n, acts.data_ptr(), False, ptrs)
            dones = bufs["dones"]
            if bool((dones != 0).any().item()):
                idx = torch.nonzero(dones != 0, as_tuple=False).squeeze(-1).tolist()
                for i in idx:
                    sid = int(bufs["finished_slice_id"][i].item())
                    self.assertIn(sid, (0, 1, 2, 3))
                    seen_slices.add(sid)
                    ko_who = int(bufs["finished_first_ko_who"][i].item())
                    ko_round = int(bufs["finished_first_ko_round"][i].item())
                    if ko_who in (0, 1, 2) and ko_round >= 1:
                        saw_ko = True
            if len(seen_slices) == 4 and saw_ko:
                break

        self.assertEqual(seen_slices, {0, 1, 2, 3})
        self.assertTrue(saw_ko)

    def test_lethal_capture_and_mine_into_ptrs(self) -> None:
        n = 64
        env = native.PyBatchEnv(n, 77777, 0.0, str(META_TOML), 0.0)
        env.configure_v9_curriculum(None, [0.25, 0.20, 0.40, 0.15])
        env.enable_lethal_capture(64)

        bufs, ptrs = _alloc_step_buffers(n)
        env.encode_all_into_ptrs(ptrs)
        for _ in range(40):
            acts = _pick_skill_or_first(bufs["action_mask_f32"])
            argmax = torch.full((n,), 67, dtype=torch.int32)
            env.step_range_into_ptrs_with_argmax(
                0, n, acts.data_ptr(), False, ptrs, argmax.data_ptr(), False
            )

        max_out = 64
        out_obs = torch.zeros((max_out, native.ACTOR_OBS_DIM), dtype=torch.float32)
        out_tok = torch.zeros((max_out, native.NUM_ENTITY_TOKENS), dtype=torch.int32)
        out_eq = torch.zeros((max_out, native.CHAR_EQUIP_SLOTS), dtype=torch.int32)
        out_mask = torch.zeros((max_out, native.ACTION_SPACE_SIZE), dtype=torch.float32)
        out_target = torch.full((max_out,), -1, dtype=torch.int32)
        out_md = torch.zeros((max_out, native.MY_DECK_SLOTS), dtype=torch.int32)

        stats = env.mine_lethal_into_ptrs(
            max_out,
            out_obs.data_ptr(),
            out_tok.data_ptr(),
            out_eq.data_ptr(),
            out_mask.data_ptr(),
            out_target.data_ptr(),
            out_md.data_ptr(),
            9,
            512,
            2,
        )
        self.assertEqual(set(stats.keys()), {"candidates_seen", "mined_total", "written"})
        self.assertGreaterEqual(stats["candidates_seen"], 1)
        written = stats["written"]
        self.assertLessEqual(written, max_out)
        for i in range(written):
            t_act = int(out_target[i].item())
            self.assertGreaterEqual(t_act, 0)
            self.assertLess(t_act, native.ACTION_SPACE_SIZE)
            self.assertEqual(float(out_mask[i, t_act].item()), 1.0)
            row_md = out_md[i]
            self.assertTrue(bool((row_md > 0).all().item()))
            self.assertTrue(bool((row_md[1:] >= row_md[:-1]).all().item()))

    def test_paired_deck_eval_single_model_and_crn_determinism(self) -> None:
        codes = _load_meta_share_codes(2)
        decks_a = [codes[0], codes[1]]
        decks_b = [codes[1], codes[0]]
        io_bufs, io_ptrs = _alloc_search_io(128)

        def fill_uniform_root(bsz: int) -> None:
            m = io_bufs["in_mask"][:bsz]
            logits = torch.where(m > 0.5, torch.zeros_like(m), torch.full_like(m, -1e9))
            logp = torch.log_softmax(logits, dim=-1)
            out = io_bufs["out_root"][:bsz]
            out.zero_()
            out[:, : native.ACTION_SPACE_SIZE] = logp

        def fill_uniform_leaves(bsz: int) -> None:
            m = io_bufs["in_mask"][:bsz]
            logits = torch.where(m > 0.5, torch.zeros_like(m), torch.full_like(m, -1e9))
            logp = torch.log_softmax(logits, dim=-1)
            out = io_bufs["out_leaves"][:bsz]
            out.zero_()
            out[:, : native.ACTION_SPACE_SIZE] = logp

        kwargs = {
            "seed": 12345,
            "num_worlds": 2,
            "sims_per_world": 4,
            "max_considered_actions": 6,
            "c_puct": 1.5,
            "max_lethal_depth": 3,
            "num_workers": 4,
            "worker_wm": 2,
            "leaf_wm": 64,
            "coalesce_us": 250,
        }
        r1 = native.PyBatchBlindSearch.paired_deck_eval(
            decks_a, decks_b, fill_uniform_root, fill_uniform_leaves, io_ptrs, **kwargs
        )
        r2 = native.PyBatchBlindSearch.paired_deck_eval(
            decks_a, decks_b, fill_uniform_root, fill_uniform_leaves, io_ptrs, **kwargs
        )

        expected_keys = {
            "pair_scores_a",
            "game_winners",
            "game_rounds",
            "a_wins",
            "b_wins",
            "draws",
            "a_s0_wins",
            "a_s1_wins",
            "mean_round",
            "root_eval_calls",
            "leaf_eval_calls",
            "root_eval_items",
            "leaf_eval_items",
            "elapsed_ms",
        }
        self.assertEqual(set(r1.keys()), expected_keys)
        self.assertEqual(r1["a_wins"] + r1["b_wins"] + r1["draws"], 4)
        self.assertEqual(len(r1["pair_scores_a"]), 2)
        self.assertEqual(len(r1["game_winners"]), 4)
        self.assertEqual(r1["game_winners"], r2["game_winners"])
        self.assertEqual(r1["game_rounds"], r2["game_rounds"])
        self.assertEqual(r1["pair_scores_a"], r2["pair_scores_a"])
        self.assertGreater(r1["root_eval_calls"], 0)
        self.assertGreater(r1["leaf_eval_calls"], 0)

    def test_paired_deck_eval_dual_model_and_exception_safety(self) -> None:
        codes = _load_meta_share_codes(2)
        io_bufs, io_ptrs = _alloc_search_io(128)
        calls = {"ra": 0, "la": 0, "rb": 0, "lb": 0}

        def make_root(tag: str, bias: float):
            def _fn(bsz: int) -> None:
                calls[tag] += 1
                m = io_bufs["in_mask"][:bsz]
                logits = torch.where(m > 0.5, torch.zeros_like(m), torch.full_like(m, -1e9))
                logp = torch.log_softmax(logits, dim=-1)
                out = io_bufs["out_root"][:bsz]
                out.zero_()
                out[:, : native.ACTION_SPACE_SIZE] = logp
                out[:, native.ACTION_SPACE_SIZE] = bias

            return _fn

        def make_leaves(tag: str, bias: float):
            def _fn(bsz: int) -> None:
                calls[tag] += 1
                m = io_bufs["in_mask"][:bsz]
                logits = torch.where(m > 0.5, torch.zeros_like(m), torch.full_like(m, -1e9))
                logp = torch.log_softmax(logits, dim=-1)
                out = io_bufs["out_leaves"][:bsz]
                out.zero_()
                out[:, : native.ACTION_SPACE_SIZE] = logp
                out[:, native.ACTION_SPACE_SIZE] = bias

            return _fn

        res = native.PyBatchBlindSearch.paired_deck_eval(
            [codes[0]],
            [codes[1]],
            make_root("ra", 0.1),
            make_leaves("la", 0.1),
            io_ptrs,
            seed=99,
            num_worlds=2,
            sims_per_world=4,
            max_considered_actions=6,
            max_lethal_depth=3,
            num_workers=2,
            eval_root_b_fn=make_root("rb", -0.1),
            eval_leaves_b_fn=make_leaves("lb", -0.1),
        )
        self.assertEqual(res["a_wins"] + res["b_wins"] + res["draws"], 2)
        self.assertGreater(calls["ra"], 0)
        self.assertGreater(calls["rb"], 0)
        self.assertGreater(calls["la"], 0)
        self.assertGreater(calls["lb"], 0)

        def boom_root(_bsz: int) -> None:
            raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            native.PyBatchBlindSearch.paired_deck_eval(
                [codes[0]],
                [codes[1]],
                boom_root,
                make_leaves("la", 0.0),
                io_ptrs,
                seed=99,
                num_worlds=2,
                sims_per_world=4,
                max_considered_actions=6,
                max_lethal_depth=3,
                num_workers=2,
            )


if __name__ == "__main__":
    unittest.main()
