# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Paired-seat duplicate evaluation & held-out generalization suite via Rust `PyBatchEnv`."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from . import _retaim_native as native
from .model import RetaimNet


@dataclass
class GeneralizationReport:
    meta_wr: float
    mutated_meta_wr: float
    unseen_synergy_wr: float


def _alloc_eval_host(num_games: int) -> tuple[dict[str, torch.Tensor], native.StepBufPtrs]:
    buf = {
        "obs": torch.zeros((num_games, native.ACTOR_OBS_DIM), dtype=torch.float32),
        "priv": torch.zeros((num_games, native.PRIVILEGED_DIM), dtype=torch.float32),
        "tok": torch.zeros((num_games, native.NUM_ENTITY_TOKENS), dtype=torch.int32),
        "eq": torch.zeros((num_games, native.CHAR_EQUIP_SLOTS), dtype=torch.int32),
        "mask": torch.zeros((num_games, native.ACTION_SPACE_SIZE), dtype=torch.float32),
        "next_actors": torch.zeros((num_games,), dtype=torch.uint8),
        "rewards": torch.zeros((num_games,), dtype=torch.float32),
        "dones": torch.zeros((num_games,), dtype=torch.uint8),
        "winners": torch.zeros((num_games,), dtype=torch.uint8),
        "fin_rounds": torch.zeros((num_games,), dtype=torch.uint16),
        "fin_focus": torch.zeros((num_games,), dtype=torch.uint8),
        "cur_rounds": torch.zeros((num_games,), dtype=torch.uint16),
        "cur_hp_diff": torch.zeros((num_games,), dtype=torch.int16),
        "cur_alive": torch.zeros((num_games,), dtype=torch.uint8),
        "fin_hp_diff": torch.zeros((num_games,), dtype=torch.int16),
        "fin_alive": torch.zeros((num_games,), dtype=torch.uint8),
    }
    ptrs = native.StepBufPtrs(
        num_games,
        False,
        buf["obs"].data_ptr(),
        buf["priv"].data_ptr(),
        buf["tok"].data_ptr(),
        buf["eq"].data_ptr(),
        buf["mask"].data_ptr(),
        buf["next_actors"].data_ptr(),
        buf["rewards"].data_ptr(),
        buf["dones"].data_ptr(),
        buf["winners"].data_ptr(),
        buf["fin_rounds"].data_ptr(),
        buf["fin_focus"].data_ptr(),
        buf["cur_rounds"].data_ptr(),
        buf["cur_hp_diff"].data_ptr(),
        buf["cur_alive"].data_ptr(),
        buf["fin_hp_diff"].data_ptr(),
        buf["fin_alive"].data_ptr(),
    )
    return buf, ptrs


@torch.no_grad()
def _run_eval_env(
    net: RetaimNet,
    device: torch.device,
    env: native.PyBatchEnv,
    num_games: int,
    vs_search: bool,
    search_depth: int,
    amp_dtype: torch.dtype | None,
) -> float:
    buf, ptrs = _alloc_eval_host(num_games)
    env.encode_all_into_ptrs(ptrs)
    finished = [False] * num_games
    chosen = torch.full((num_games,), 67, dtype=torch.int64)
    wins = 0.0
    rng = random.Random(12345)

    for _ in range(1200):
        if all(finished):
            break
        next_actors = buf["next_actors"].tolist()
        model_indices = [
            i for i in range(num_games) if (not finished[i]) and next_actors[i] == (i % 2)
        ]
        opp_need_search = [
            (not finished[i]) and next_actors[i] != (i % 2) for i in range(num_games)
        ]

        if model_indices:
            idx_t = torch.tensor(model_indices, dtype=torch.long)
            obs_t = buf["obs"].index_select(0, idx_t).to(device)
            tok_t = buf["tok"].index_select(0, idx_t).to(device)
            eq_t = buf["eq"].index_select(0, idx_t).to(device)
            msk_t = buf["mask"].index_select(0, idx_t).to(device)
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    lp_t, _ = net.forward_policy(obs_t, tok_t, eq_t, msk_t)
            else:
                lp_t, _ = net.forward_policy(obs_t, tok_t, eq_t, msk_t)
            preds = lp_t.argmax(dim=-1).cpu().tolist()
            pred_map = dict(zip(model_indices, preds))
        else:
            pred_map = {}

        search_acts = (
            env.search_actions_masked(search_depth, opp_need_search)
            if (vs_search and any(opp_need_search))
            else None
        )
        mask_cpu = buf["mask"]
        for i in range(num_games):
            if finished[i]:
                chosen[i] = 67
            elif i in pred_map:
                chosen[i] = pred_map[i]
            elif search_acts is not None:
                chosen[i] = search_acts[i]
            else:
                valid = (mask_cpu[i] > 0.5).nonzero(as_tuple=False).squeeze(-1).tolist()
                chosen[i] = valid[rng.randrange(len(valid))] if valid else 67

        env.step_range_into_ptrs(0, num_games, chosen.data_ptr(), True, ptrs)
        dones = buf["dones"].tolist()
        winners = buf["winners"].tolist()
        for i in range(num_games):
            if dones[i] and not finished[i]:
                finished[i] = True
                if winners[i] == (i % 2):
                    wins += 1.0
                elif winners[i] > 1:
                    wins += 0.5

    return wins / float(num_games)


def evaluate_pool(
    net: RetaimNet,
    device: torch.device,
    decks_path: str | None,
    split: str,
    num_games: int,
    vs_search: bool,
    search_depth: int = 2,
    amp_dtype: torch.dtype | None = None,
) -> float:
    if num_games <= 0:
        return 0.0
    games = max(2, num_games) & ~1
    seed = 99991 if vs_search else 77773
    env = native.PyBatchEnv.paired_eval(games, seed, decks_path, split)
    return _run_eval_env(net, device, env, games, vs_search, search_depth, amp_dtype)


def evaluate_generalization_suite(
    net: RetaimNet,
    device: torch.device,
    decks_path: str | None,
    games_per_split: int,
    amp_dtype: torch.dtype | None = None,
) -> GeneralizationReport:
    return GeneralizationReport(
        meta_wr=evaluate_pool(net, device, decks_path, "meta", games_per_split, False, 0, amp_dtype),
        mutated_meta_wr=evaluate_pool(net, device, decks_path, "mutated", games_per_split, False, 0, amp_dtype),
        unseen_synergy_wr=evaluate_pool(net, device, decks_path, "unseen", games_per_split, False, 0, amp_dtype),
    )


def evaluate_focus_vs_pool(
    net: RetaimNet,
    device: torch.device,
    focus_decks_path: str,
    opp_decks_path: str | None,
    num_games: int,
    vs_search: bool,
    search_depth: int = 2,
    amp_dtype: torch.dtype | None = None,
) -> float:
    if num_games <= 0:
        return 0.0
    games = max(2, num_games) & ~1
    seed = 99991 if vs_search else 77773
    env = native.PyBatchEnv.paired_focus_eval(games, seed, focus_decks_path, opp_decks_path)
    return _run_eval_env(net, device, env, games, vs_search, search_depth, amp_dtype)
