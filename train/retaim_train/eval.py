# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Paired-seat duplicate evaluation & held-out generalization suite via Rust `PyBatchEnv`."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from . import _retaim_native as native
from .model import RetaimNet
from .model_v7 import RetaimNetV7
from .model_v9 import RetaimNetV9
from .model_v12 import (
    V12_ACTOR_OBS_DIM,
    V12_MY_PILE_BAG_SLOTS,
    V12_NUM_ENTITY_TOKENS,
    V12_OPP_PLAYED_BAG_SLOTS,
    RetaimNetV12,
)

EvalNet = RetaimNet | RetaimNetV7 | RetaimNetV9 | RetaimNetV12


@dataclass
class EvalMetrics:
    wr: float
    s0_wr: float
    s1_wr: float
    avg_rounds: float
    r5p_frac: float
    r5p_wr: float | None
    draw_frac: float
    trunc_frac: float
    pwin_mc_brier: float
    pwin_ece: float
    both_win: int
    split: int
    both_loss: int


@dataclass
class GeneralizationReport:
    meta_wr: float
    mutated_meta_wr: float
    unseen_synergy_wr: float


def _net_schema_version(net: EvalNet) -> int:
    return int(getattr(getattr(net, "cfg", None), "schema_version", 9))


def _alloc_eval_host(
    num_games: int,
    *,
    priv_dim: int | None = None,
    schema_version: int = 9,
) -> tuple[dict[str, torch.Tensor], native.StepBufPtrs]:
    is_v12 = int(schema_version) == 12
    obs_dim = V12_ACTOR_OBS_DIM if is_v12 else int(native.ACTOR_OBS_DIM)
    tok_dim = V12_NUM_ENTITY_TOKENS if is_v12 else int(native.NUM_ENTITY_TOKENS)
    pdim = int(native.PRIVILEGED_DIM) if priv_dim is None else int(priv_dim)
    buf = {
        "obs": torch.zeros((num_games, obs_dim), dtype=torch.float32),
        "priv": torch.zeros((num_games, pdim), dtype=torch.float32),
        "tok": torch.zeros((num_games, tok_dim), dtype=torch.int32),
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
        "my_deck": torch.zeros((num_games, native.MY_DECK_SLOTS), dtype=torch.int32),
    }
    my_bag_ptr = 0
    opp_bag_ptr = 0
    if is_v12:
        buf["my_pile_bag"] = torch.zeros((num_games, V12_MY_PILE_BAG_SLOTS), dtype=torch.int32)
        buf["opp_played_bag"] = torch.zeros((num_games, V12_OPP_PLAYED_BAG_SLOTS), dtype=torch.int32)
        my_bag_ptr = buf["my_pile_bag"].data_ptr()
        opp_bag_ptr = buf["opp_played_bag"].data_ptr()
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
        0,
        buf["my_deck"].data_ptr(),
        priv_dim=pdim,
        my_pile_bag_ids=my_bag_ptr,
        opp_played_bag_ids=opp_bag_ptr,
        actor_obs_dim=obs_dim,
        num_entity_tokens=tok_dim,
    )
    return buf, ptrs


def _compute_ece_10(preds: list[float], labels: list[float]) -> float:
    if not preds:
        return 0.0
    n = len(preds)
    bins_cnt = [0] * 10
    bins_p = [0.0] * 10
    bins_y = [0.0] * 10
    for p, y in zip(preds, labels):
        bi = min(9, max(0, int(p * 10.0)))
        bins_cnt[bi] += 1
        bins_p[bi] += p
        bins_y[bi] += y
    ece = 0.0
    for c, sp, sy in zip(bins_cnt, bins_p, bins_y):
        if c > 0:
            ece += abs((sy / c) - (sp / c)) * (c / n)
    return ece


@torch.no_grad()
def _run_eval_env_detailed(
    net: EvalNet,
    device: torch.device,
    env: native.PyBatchEnv,
    num_games: int,
    vs_search: bool,
    search_depth: int,
    amp_dtype: torch.dtype | None,
) -> EvalMetrics:
    buf, ptrs = _alloc_eval_host(num_games, priv_dim=env.priv_dim, schema_version=env.schema_version)
    env.encode_all_into_ptrs(ptrs)
    finished = [False] * num_games
    outcomes = [0.5] * num_games
    fin_rounds = [0] * num_games
    per_game_pwins: list[list[float]] = [[] for _ in range(num_games)]
    chosen = torch.full((num_games,), 67, dtype=torch.int64)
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
            md_t = buf["my_deck"].index_select(0, idx_t).to(device) if isinstance(net, RetaimNetV9) else None
            mb_t = (
                buf["my_pile_bag"].index_select(0, idx_t).to(device)
                if (isinstance(net, RetaimNetV12) and "my_pile_bag" in buf)
                else None
            )
            ob_t = (
                buf["opp_played_bag"].index_select(0, idx_t).to(device)
                if (isinstance(net, RetaimNetV12) and "opp_played_bag" in buf)
                else None
            )
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    if isinstance(net, RetaimNetV12):
                        lp_t, val_t = net.forward_search(
                            obs_t, tok_t, eq_t, msk_t, my_pile_bag_ids=mb_t, opp_played_bag_ids=ob_t
                        )
                    elif md_t is not None:
                        lp_t, val_t = net.forward_search(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)
                    else:
                        lp_t, val_t = net.forward_search(obs_t, tok_t, eq_t, msk_t)
            else:
                if isinstance(net, RetaimNetV12):
                    lp_t, val_t = net.forward_search(
                        obs_t, tok_t, eq_t, msk_t, my_pile_bag_ids=mb_t, opp_played_bag_ids=ob_t
                    )
                elif md_t is not None:
                    lp_t, val_t = net.forward_search(obs_t, tok_t, eq_t, msk_t, my_deck_ids=md_t)
                else:
                    lp_t, val_t = net.forward_search(obs_t, tok_t, eq_t, msk_t)
            preds = lp_t.argmax(dim=-1).cpu().tolist()
            pwins = ((val_t.float() + 1.0) * 0.5).clamp(0.0, 1.0).cpu().tolist()
            pred_map = dict(zip(model_indices, preds))
            for gi, pw in zip(model_indices, pwins):
                per_game_pwins[gi].append(pw)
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
        fr_list = buf["fin_rounds"].tolist()
        for i in range(num_games):
            if dones[i] and not finished[i]:
                finished[i] = True
                fin_rounds[i] = int(fr_list[i])
                if winners[i] == (i % 2):
                    outcomes[i] = 1.0
                elif winners[i] > 1:
                    outcomes[i] = 0.5
                else:
                    outcomes[i] = 0.0

    s0 = [outcomes[i] for i in range(num_games) if i % 2 == 0]
    s1 = [outcomes[i] for i in range(num_games) if i % 2 == 1]
    done_idx = [i for i in range(num_games) if finished[i]]
    r5p = [outcomes[i] for i in done_idx if fin_rounds[i] >= 5]
    draws = sum(1 for i in done_idx if outcomes[i] == 0.5)
    truncs = num_games - len(done_idx)
    both_win = 0
    split = 0
    both_loss = 0
    for k in range(0, num_games - 1, 2):
        o0, o1 = outcomes[k], outcomes[k + 1]
        if o0 == 1.0 and o1 == 1.0:
            both_win += 1
        elif o0 == 0.0 and o1 == 0.0:
            both_loss += 1
        else:
            split += 1
    cal_p: list[float] = []
    cal_y: list[float] = []
    for i in done_idx:
        y = outcomes[i]
        for pw in per_game_pwins[i]:
            cal_p.append(pw)
            cal_y.append(y)
    brier = (sum((p - y) ** 2 for p, y in zip(cal_p, cal_y)) / len(cal_p)) if cal_p else 0.0
    ece = _compute_ece_10(cal_p, cal_y)
    return EvalMetrics(
        wr=sum(outcomes) / float(num_games),
        s0_wr=(sum(s0) / len(s0)) if s0 else 0.0,
        s1_wr=(sum(s1) / len(s1)) if s1 else 0.0,
        avg_rounds=(sum(fin_rounds[i] for i in done_idx) / len(done_idx)) if done_idx else 0.0,
        r5p_frac=(len(r5p) / len(done_idx)) if done_idx else 0.0,
        r5p_wr=(sum(r5p) / len(r5p)) if r5p else None,
        draw_frac=(draws / len(done_idx)) if done_idx else 0.0,
        trunc_frac=truncs / float(num_games),
        pwin_mc_brier=brier,
        pwin_ece=ece,
        both_win=both_win,
        split=split,
        both_loss=both_loss,
    )


def _run_eval_env(
    net: EvalNet,
    device: torch.device,
    env: native.PyBatchEnv,
    num_games: int,
    vs_search: bool,
    search_depth: int,
    amp_dtype: torch.dtype | None,
) -> float:
    return _run_eval_env_detailed(net, device, env, num_games, vs_search, search_depth, amp_dtype).wr


def evaluate_pool_detailed(
    net: EvalNet,
    device: torch.device,
    decks_path: str | None,
    split: str,
    num_games: int,
    vs_search: bool,
    search_depth: int = 2,
    amp_dtype: torch.dtype | None = None,
) -> EvalMetrics:
    if num_games <= 0:
        return EvalMetrics(0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0, 0.0, 0.0, 0.0, 0, 0, 0)
    games = max(2, num_games) & ~1
    seed = 99991 if vs_search else 77773
    env = native.PyBatchEnv.paired_eval(
        games, seed, decks_path, split, schema_version=_net_schema_version(net)
    )
    return _run_eval_env_detailed(net, device, env, games, vs_search, search_depth, amp_dtype)


def evaluate_pool(
    net: EvalNet,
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
    env = native.PyBatchEnv.paired_eval(
        games, seed, decks_path, split, schema_version=_net_schema_version(net)
    )
    return _run_eval_env(net, device, env, games, vs_search, search_depth, amp_dtype)


def evaluate_generalization_suite(
    net: EvalNet,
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
    net: EvalNet,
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
    env = native.PyBatchEnv.paired_focus_eval(
        games, seed, focus_decks_path, opp_decks_path, schema_version=_net_schema_version(net)
    )
    return _run_eval_env(net, device, env, games, vs_search, search_depth, amp_dtype)
