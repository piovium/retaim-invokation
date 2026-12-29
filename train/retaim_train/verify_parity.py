# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Automated PyTorch <-> pure-Rust Burn `SafetensorsStore` golden-vector parity verifier."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file

from . import _retaim_native as native
from .eval import _alloc_eval_host
from .model import (
    REGISTER_TOK_IDX,
    SAFETENSORS_DIMS_STR,
    TOTAL_CHARS_LEN,
    RetaimNet,
    RetaimNetConfig,
    export_safetensors,
    load_and_verify_safetensors,
)
from .model_v7 import (
    ARCH_V7_NAME,
    RetaimNetV7,
    RetaimNetV7Config,
    export_safetensors_v7,
    load_and_verify_safetensors_v7,
)
from .model_v9 import (
    _TRAIN_ONLY_EXPORT_PREFIXES,
    ARCH_V9_NAME,
    MY_DECK_SLOTS,
    RetaimNetV9,
    RetaimNetV9Config,
    export_safetensors_v9,
    load_and_verify_safetensors_v9,
)


def _build_synthetic_v6_states(
    num_synthetic: int = 4, *, priv_dim: int | None = None
) -> dict[str, torch.Tensor]:
    """Build deterministic synthetic states exercising all v6.0-final paths with non-zero inputs."""
    g_dim = native.GLOBAL_FEAT_DIM
    n_tok = native.NUM_ENTITY_TOKENS
    t_dim = native.TOKEN_FEAT_DIM
    core_n = native.CORE_TOKENS
    eq_slots = native.CHAR_EQUIP_SLOTS
    pdim = int(native.PRIVILEGED_DIM) if priv_dim is None else int(priv_dim)
    act_dim = native.ACTION_SPACE_SIZE

    sel_start = native.SELECT_CANDS_TOK_START
    sel_len = 5
    my_summ_start = native.MY_SUMMONS_TOK_START
    my_summ_len = 4
    opp_kh_start = native.OPP_KNOWN_HAND_TOK_START
    opp_kh_len = native.MAX_OPP_KNOWN_HAND
    hand_start = native.MY_HANDS_TOK_START
    hand_len = 10
    hb_start = native.HAND_BANK_FEAT_START
    hb_end = native.HAND_BANK_FEAT_END
    n_banks = hb_end - hb_start

    gen = torch.Generator().manual_seed(20261221)

    obs = torch.zeros((num_synthetic, g_dim + n_tok * t_dim), dtype=torch.float32)
    obs[:, :g_dim] = (torch.rand((num_synthetic, g_dim), generator=gen) - 0.5) * 0.8
    t_feat = obs[:, g_dim:].view(num_synthetic, n_tok, t_dim)

    tok = torch.zeros((num_synthetic, n_tok), dtype=torch.int32)
    eq = torch.zeros((num_synthetic, eq_slots), dtype=torch.int32)
    mask = torch.zeros((num_synthetic, act_dim), dtype=torch.float32)

    active_ctx_ranges = (
        (sel_start, sel_start + sel_len),
        (my_summ_start, my_summ_start + my_summ_len),
        (opp_kh_start, opp_kh_start + opp_kh_len),
    )

    for b in range(num_synthetic):
        # Core tokens present with distinct features & IDs
        t_feat[b, :core_n, 0] = 1.0
        t_feat[b, :core_n, 1:] = (torch.rand((core_n, t_dim - 1), generator=gen) - 0.5) * 0.8
        # Exercise both pad-token and explicit REGISTER_TOK_IDX exclusion in masked live-Core mean
        if b < 2:
            t_feat[b, REGISTER_TOK_IDX, 0] = 0.0
        else:
            # Deliberately mark REGISTER_TOK_IDX feature[0]=1.0 and pad empty support/summon slots
            t_feat[b, REGISTER_TOK_IDX, 0] = 1.0
            t_feat[b, native.MY_SUPPORTS_TOK_START + 2 : native.MY_SUPPORTS_TOK_START + 4, 0] = 0.0
            t_feat[b, native.OPP_SUMMONS_TOK_START + 3, 0] = 0.0

        for i in range(native.MY_CHARS_TOK_START, native.MY_CHARS_TOK_START + 3):
            tok[b, i] = 1 + ((b * 17 + i * 7) % 150)
        for i in range(native.OPP_CHARS_TOK_START, native.OPP_CHARS_TOK_START + 3):
            tok[b, i] = 1 + ((b * 19 + i * 11) % 150)
        for i in range(hand_start, hand_start + hand_len):
            tok[b, i] = 200 + ((b * 31 + i * 13) % 1200)
            t_feat[b, i, hb_start:hb_end] = 0.0
            t_feat[b, i, hb_start + ((i + b) % n_banks)] = 1.0
        for i in range(native.ACTIVE_SKILLS_TOK_START, native.ACTIVE_SKILLS_TOK_START + 5):
            tok[b, i] = 1600 + ((b * 29 + i * 17) % 1800)
        for i in range(native.MY_SUPPORTS_TOK_START, native.MY_SUPPORTS_TOK_START + 4):
            tok[b, i] = 200 + ((b * 37 + i * 19) % 1200)
        for i in range(native.OPP_SUMMONS_TOK_START, native.OPP_SUMMONS_TOK_START + 4):
            tok[b, i] = 200 + ((b * 41 + i * 23) % 1200)
        tok[b, native.GLOBAL_CLS_TOK_IDX] = 1 + b

        # Non-zero SelectCard, my_summons, and opp_known_hand (index 83..87) context tokens
        for r_idx, (start, end) in enumerate(active_ctx_ranges):
            t_feat[b, start:end, 0] = 1.0
            t_feat[b, start:end, 1:] = (
                torch.rand((end - start, t_dim - 1), generator=gen) - 0.5
            ) * 0.8
            for offset, pos in enumerate(range(start, end)):
                tok[b, pos] = 250 + ((b * 73 + r_idx * 97 + offset * 29) % 1200)

        # OPP_DECK_TOK_IDX is always present in real observations
        t_feat[b, native.OPP_DECK_TOK_IDX, 0] = 1.0
        t_feat[b, native.OPP_DECK_TOK_IDX, 1:] = (
            torch.rand((t_dim - 1,), generator=gen) - 0.5
        ) * 0.8
        tok[b, native.OPP_DECK_TOK_IDX] = 200 + ((b * 53) % 1200)

        # Non-zero char_equip_ids across all 4 equipment slots on multiple characters
        n_chars = eq_slots // 4
        for ch in range(n_chars):
            if b % 2 == 0 or ch < n_chars - 2:
                for slot in range(4):
                    eq[b, ch * 4 + slot] = 200 + ((b * 89 + ch * 37 + slot * 19) % 1200)

        # Legal actions covering SelectCard (116..121) plus core/play/meta/technique banks
        mask[b, 0:3] = 1.0
        mask[b, 3:7] = 1.0
        mask[b, 7 + (b * 5) : 7 + (b * 5) + 5] = 1.0
        mask[b, 57 + b] = 1.0
        mask[b, 67] = 1.0
        mask[b, 116:121] = 1.0
        mask[b, 121] = 1.0

    priv = torch.rand((num_synthetic, pdim), generator=gen, dtype=torch.float32) * 0.5
    return {
        "actor_obs": obs,
        "token_ids": tok,
        "char_equip_ids": eq,
        "critic_priv": priv,
        "action_mask": mask,
    }


def collect_diverse_states(batch_size: int = 8, num_synthetic: int = 4) -> dict[str, torch.Tensor]:
    """Collect `batch_size` real `GameV2` states plus `num_synthetic` rich synthetic v6.0-final states."""
    env = native.PyBatchEnv(batch_size, 202612, 0.0, "classic", 0.0, 0.0, None, 0.0, 0.999)
    buf, ptrs = _alloc_eval_host(batch_size)
    env.reset_range_into_ptrs(0, batch_size, ptrs)
    # Step subsets differently so we mix Mulligan, Roll, and Action states in one batch
    for env_i in range(batch_size):
        steps = env_i * 2
        for _ in range(steps):
            m = buf["mask"][env_i]
            valid = (m > 0.5).nonzero(as_tuple=False).squeeze(-1)
            act = int(valid[env_i % len(valid)].item()) if len(valid) > 0 else 67
            chosen = torch.full((1,), act, dtype=torch.int64)
            tmp_buf, tmp_ptrs = _alloc_eval_host(1)
            env.step_range_into_ptrs(env_i, env_i + 1, chosen.data_ptr(), True, tmp_ptrs)
            for k in buf:
                buf[k][env_i : env_i + 1] = tmp_buf[k]
    real = {
        "actor_obs": buf["obs"].clone().float(),
        "token_ids": buf["tok"].clone().int(),
        "char_equip_ids": buf["eq"].clone().int(),
        "critic_priv": buf["priv"].clone().float(),
        "action_mask": buf["mask"].clone().float(),
    }
    if num_synthetic <= 0:
        return real
    syn = _build_synthetic_v6_states(num_synthetic)
    return {k: torch.cat((real[k], syn[k]), dim=0).contiguous() for k in real}


def _check_exported_metadata(ckpt_path: Path, cfg: RetaimNetConfig) -> None:
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    expected = cfg.metadata_dict()
    for key in (
        "arch",
        "vocab_hash",
        "dims",
        "d_model",
        "n_heads",
        "n_layers",
        "use_relu_sq",
        "ffn_mult",
        "actor_h3_blocks",
        "critic_h3_blocks",
    ):
        assert meta.get(key) == expected[key], (
            f"safetensors metadata mismatch for `{key}`: got={meta.get(key)!r} expected={expected[key]!r}"
        )
    assert meta["arch"] == native.ARCH_NAME
    assert meta["dims"] == SAFETENSORS_DIMS_STR


def verify_one(
    retaim_ai_bin: Path,
    *,
    use_relu_sq: bool,
    d_model: int,
    n_heads: int,
    n_layers: int,
    ffn_mult: int,
    actor_h3_blocks: int,
    critic_h3_blocks: int,
    tol: float,
    seed: int,
    states: dict[str, torch.Tensor],
) -> None:
    torch.manual_seed(seed)
    cfg = RetaimNetConfig(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        use_relu_sq=use_relu_sq,
        ffn_mult=ffn_mult,
        actor_h3_blocks=actor_h3_blocks,
        critic_h3_blocks=critic_h3_blocks,
        id_dropout=0.25,  # Verify train-only id_dropout is a strict no-op in .eval()
        attn_backend="math",
    )
    model = RetaimNet(cfg).eval()
    cfg_nodrop = RetaimNetConfig(**{**cfg.__dict__, "id_dropout": 0.0})
    model_nodrop = RetaimNet(cfg_nodrop).eval()
    model_nodrop.load_state_dict(model.state_dict())

    with torch.no_grad():
        lp, val, bel = model.forward_search_with_belief(
            states["actor_obs"], states["token_ids"], states["char_equip_ids"], states["action_mask"]
        )
        fs_lp, fs_val = model.forward_search(
            states["actor_obs"], states["token_ids"], states["char_equip_ids"], states["action_mask"]
        )
        assert torch.allclose(fs_lp, lp, atol=1e-6), "PyTorch forward_search log_probs mismatch"
        assert torch.allclose(fs_val, val, atol=1e-6), "PyTorch forward_search value mismatch"
        print(
            f"[parity] forward_search OK (max_lp_diff={(fs_lp - lp).abs().max().item():.2e}, "
            f"max_val_diff={(fs_val - val).abs().max().item():.2e})"
        )
        lp_nd, val_nd, bel_nd = model_nodrop.forward_search_with_belief(
            states["actor_obs"], states["token_ids"], states["char_equip_ids"], states["action_mask"]
        )
        assert torch.allclose(lp, lp_nd, atol=0.0), "id_dropout leaked into .eval() log_probs"
        assert torch.allclose(val, val_nd, atol=0.0), "id_dropout leaked into .eval() value"
        assert torch.allclose(bel, bel_nd, atol=0.0), "id_dropout leaked into .eval() belief"

        out_all = model.forward_all(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["critic_priv"],
            states["action_mask"],
        )
        so_lp, so_pwin, so_owin = model.forward_search_with_oracle(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["critic_priv"],
            states["action_mask"],
        )
        assert torch.allclose(so_lp, lp, atol=1e-6), "PyTorch forward_search_with_oracle log_probs mismatch"
        assert torch.allclose(so_pwin, val, atol=1e-6), "PyTorch forward_search_with_oracle p_win_val mismatch"
        assert torch.allclose(
            so_owin, torch.sigmoid(out_all.oracle_win_logit) * 2.0 - 1.0, atol=1e-6
        ), "PyTorch forward_search_with_oracle oracle_win_val mismatch"

    with tempfile.TemporaryDirectory(prefix="retaim_parity_") as td:
        ckpt_path = Path(td) / "model.safetensors"
        golden_path = Path(td) / "golden.safetensors"
        export_safetensors(model.state_dict(), ckpt_path, cfg, dtype=torch.float32)
        _check_exported_metadata(ckpt_path, cfg)
        reloaded = load_and_verify_safetensors(ckpt_path, cfg, device="cpu", dtype=torch.float32)
        assert set(reloaded.keys()) == set(model.state_dict().keys()), (
            "load_and_verify_safetensors key mismatch"
        )
        st_save_file(
            {
                **states,
                "log_probs": lp.contiguous(),
                "value": val.contiguous(),
                "belief": bel.contiguous(),
                "v_oracle_logits": out_all.v_oracle_logits.contiguous(),
                "oracle_win_logit": out_all.oracle_win_logit.contiguous(),
                "p_win_logit": out_all.p_win_logit.contiguous(),
                "p_win_val_oracle": so_pwin.contiguous(),
                "oracle_win_val": so_owin.contiguous(),
                "aux_eor_hp": out_all.aux_eor_hp.contiguous(),
                "aux_eor_ko": out_all.aux_eor_ko.contiguous(),
                "aux_char_surv": out_all.aux_char_surv.contiguous(),
            },
            str(golden_path),
        )
        cmd = [
            str(retaim_ai_bin),
            "verify-parity",
            "--checkpoint",
            str(ckpt_path),
            "--golden",
            str(golden_path),
            "--tol",
            str(tol),
        ]
        res = subprocess.run(cmd, check=True, text=True, capture_output=True)
        print(res.stdout.strip())
        if res.stderr.strip():
            print(res.stderr.strip())


def _check_exported_metadata_v7(ckpt_path: Path, cfg: RetaimNetV7Config) -> None:
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    expected = cfg.metadata_dict()
    for key in (
        "arch",
        "vocab_hash",
        "dims",
        "d_model",
        "n_heads",
        "n_layers",
        "use_relu_sq",
        "ffn_mult",
        "actor_h3_blocks",
        "critic_h3_blocks",
        "use_sheaf_bus",
        "use_r0_hypernet",
        "use_sheaf_sdpa",
        "use_mini_evoformer",
        "use_adt_modes",
        "use_structured_heads",
        "bus_channels",
        "r0_d_model",
        "r0_n_heads",
        "r0_n_layers",
        "pair_dim",
        "adt_num_modes",
    ):
        assert meta.get(key) == expected[key], (
            f"safetensors v7 metadata mismatch for `{key}`: got={meta.get(key)!r} expected={expected[key]!r}"
        )
    assert meta["arch"] == ARCH_V7_NAME
    assert meta["dims"] == SAFETENSORS_DIMS_STR


def export_golden_v7(
    out_dir: Path,
    *,
    use_relu_sq: bool,
    d_model: int,
    n_heads: int,
    n_layers: int,
    ffn_mult: int,
    actor_h3_blocks: int,
    critic_h3_blocks: int,
    seed: int,
    states: dict[str, torch.Tensor],
) -> tuple[Path, Path]:
    """Export a `RetaimNetV7(v7_locked)` golden checkpoint + golden input/output safetensors."""
    torch.manual_seed(seed)
    cfg = RetaimNetV7Config.v7_locked(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        use_relu_sq=use_relu_sq,
        ffn_mult=ffn_mult,
        actor_h3_blocks=actor_h3_blocks,
        critic_h3_blocks=critic_h3_blocks,
        id_dropout=0.25,  # Verify train-only id_dropout is a strict no-op in .eval()
        attn_backend="math",
    )
    model = RetaimNetV7(cfg).eval()
    cfg_nodrop = RetaimNetV7Config(**{**cfg.__dict__, "id_dropout": 0.0})
    model_nodrop = RetaimNetV7(cfg_nodrop).eval()
    model_nodrop.load_state_dict(model.state_dict())

    with torch.no_grad():
        lp, val, bel = model.forward_search_with_belief(
            states["actor_obs"], states["token_ids"], states["char_equip_ids"], states["action_mask"]
        )
        fs_lp, fs_val = model.forward_search(
            states["actor_obs"], states["token_ids"], states["char_equip_ids"], states["action_mask"]
        )
        assert torch.allclose(fs_lp, lp, atol=1e-6), "PyTorch v7 forward_search log_probs mismatch"
        assert torch.allclose(fs_val, val, atol=1e-6), "PyTorch v7 forward_search value mismatch"
        cache = model.compile_matchup_from_dense(states["token_ids"][:, :TOTAL_CHARS_LEN])
        c_lp, c_val = model.forward_search(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["action_mask"],
            matchup_cache=cache,
        )
        assert torch.allclose(c_lp, lp, atol=1e-6), "PyTorch v7 cached matchup log_probs mismatch"
        assert torch.allclose(c_val, val, atol=1e-6), "PyTorch v7 cached matchup value mismatch"
        print(
            f"[parity-v7] forward_search OK (max_lp_diff={(fs_lp - lp).abs().max().item():.2e}, "
            f"max_val_diff={(fs_val - val).abs().max().item():.2e}, "
            f"cache_diff={(c_lp - lp).abs().max().item():.2e})"
        )
        lp_nd, val_nd, bel_nd = model_nodrop.forward_search_with_belief(
            states["actor_obs"], states["token_ids"], states["char_equip_ids"], states["action_mask"]
        )
        assert torch.allclose(lp, lp_nd, atol=0.0), "v7 id_dropout leaked into .eval() log_probs"
        assert torch.allclose(val, val_nd, atol=0.0), "v7 id_dropout leaked into .eval() value"
        assert torch.allclose(bel, bel_nd, atol=0.0), "v7 id_dropout leaked into .eval() belief"

        out_all = model.forward_all(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["critic_priv"],
            states["action_mask"],
        )
        so_lp, so_pwin, so_owin = model.forward_search_with_oracle(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["critic_priv"],
            states["action_mask"],
        )
        assert torch.allclose(so_lp, lp, atol=1e-6), "PyTorch v7 forward_search_with_oracle log_probs mismatch"
        assert torch.allclose(so_pwin, val, atol=1e-6), "PyTorch v7 forward_search_with_oracle p_win_val mismatch"
        assert torch.allclose(
            so_owin, torch.sigmoid(out_all.oracle_win_logit) * 2.0 - 1.0, atol=1e-6
        ), "PyTorch v7 forward_search_with_oracle oracle_win_val mismatch"

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model_v7.safetensors"
    golden_path = out_dir / "golden_v7.safetensors"
    export_safetensors_v7(model.state_dict(), ckpt_path, cfg, dtype=torch.float32)
    _check_exported_metadata_v7(ckpt_path, cfg)
    reloaded = load_and_verify_safetensors_v7(ckpt_path, cfg, device="cpu", dtype=torch.float32)
    assert set(reloaded.keys()) == set(model.state_dict().keys()), (
        "load_and_verify_safetensors_v7 key mismatch"
    )
    golden_tensors: dict[str, torch.Tensor] = {
        **states,
        "log_probs": lp.contiguous(),
        "value": val.contiguous(),
        "belief": bel.contiguous(),
        "v_oracle_logits": out_all.v_oracle_logits.contiguous(),
        "oracle_win_logit": out_all.oracle_win_logit.contiguous(),
        "p_win_logit": out_all.p_win_logit.contiguous(),
        "p_win_val_oracle": so_pwin.contiguous(),
        "oracle_win_val": so_owin.contiguous(),
        "aux_eor_hp": out_all.aux_eor_hp.contiguous(),
        "aux_eor_ko": out_all.aux_eor_ko.contiguous(),
        "aux_char_surv": out_all.aux_char_surv.contiguous(),
    }
    for key in ("mode_probs", "belief_static", "log_bf", "hji_cbf", "pmp_lambda", "v_jump"):
        val_t = getattr(out_all, key)
        if val_t is not None:
            golden_tensors[key] = val_t.contiguous()
    st_save_file(golden_tensors, str(golden_path))
    return ckpt_path, golden_path


def verify_one_v7(
    retaim_ai_bin: Path,
    *,
    use_relu_sq: bool,
    d_model: int,
    n_heads: int,
    n_layers: int,
    ffn_mult: int,
    actor_h3_blocks: int,
    critic_h3_blocks: int,
    tol: float,
    seed: int,
    states: dict[str, torch.Tensor],
) -> None:
    with tempfile.TemporaryDirectory(prefix="retaim_parity_v7_") as td:
        ckpt_path, golden_path = export_golden_v7(
            Path(td),
            use_relu_sq=use_relu_sq,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            ffn_mult=ffn_mult,
            actor_h3_blocks=actor_h3_blocks,
            critic_h3_blocks=critic_h3_blocks,
            seed=seed,
            states=states,
        )
        cmd = [
            str(retaim_ai_bin),
            "verify-parity",
            "--checkpoint",
            str(ckpt_path),
            "--golden",
            str(golden_path),
            "--tol",
            str(tol),
        ]
        res = subprocess.run(cmd, check=True, text=True, capture_output=True)
        print(res.stdout.strip())
        if res.stderr.strip():
            print(res.stderr.strip())


def collect_diverse_states_v9(
    batch_size: int = 8, num_synthetic: int = 4, *, schema_version: int = 9
) -> dict[str, torch.Tensor]:
    """Collect `batch_size` real `GameV2` states plus `num_synthetic` synthetic states with `my_deck_ids`."""
    priv_dim = (
        int(native.V10_PRIVILEGED_DIM) if schema_version == 10 else int(native.PRIVILEGED_DIM)
    )
    env = native.PyBatchEnv(
        batch_size, 202612, 0.0, "classic", 0.0, 0.0, None, 0.0, 0.999, schema_version
    )
    buf, ptrs = _alloc_eval_host(batch_size, priv_dim=priv_dim)
    env.reset_range_into_ptrs(0, batch_size, ptrs)
    for env_i in range(batch_size):
        steps = env_i * 2
        for _ in range(steps):
            m = buf["mask"][env_i]
            valid = (m > 0.5).nonzero(as_tuple=False).squeeze(-1)
            act = int(valid[env_i % len(valid)].item()) if len(valid) > 0 else 67
            chosen = torch.full((1,), act, dtype=torch.int64)
            tmp_buf, tmp_ptrs = _alloc_eval_host(1, priv_dim=priv_dim)
            env.step_range_into_ptrs(env_i, env_i + 1, chosen.data_ptr(), True, tmp_ptrs)
            for k in buf:
                buf[k][env_i : env_i + 1] = tmp_buf[k]
    real = {
        "actor_obs": buf["obs"].clone().float(),
        "token_ids": buf["tok"].clone().int(),
        "char_equip_ids": buf["eq"].clone().int(),
        "critic_priv": buf["priv"].clone().float(),
        "action_mask": buf["mask"].clone().float(),
        "my_deck_ids": buf["my_deck"].clone().int(),
    }
    if num_synthetic <= 0:
        return real
    syn = _build_synthetic_v6_states(num_synthetic, priv_dim=priv_dim)
    syn_md = torch.zeros((num_synthetic, MY_DECK_SLOTS), dtype=torch.int32)
    for b in range(num_synthetic):
        base = 200 + b * 23
        ids = sorted(base + (i * 11) % 450 for i in range(MY_DECK_SLOTS))
        syn_md[b] = torch.tensor(ids, dtype=torch.int32)
    syn["my_deck_ids"] = syn_md
    return {k: torch.cat((real[k], syn[k]), dim=0).contiguous() for k in real}


def _check_exported_metadata_v9(
    ckpt_path: Path, cfg: RetaimNetV9Config, *, id_emb_baked: bool = True
) -> None:
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    expected = cfg.metadata_dict(id_emb_baked=id_emb_baked)
    for key in (
        "arch",
        "vocab_hash",
        "vocab_prefix_hash",
        "vocab_active_len",
        "gts_ir_schema_hash",
        "schema_hash",
        "threat_bucket_prefix_hash",
        "gts_bus_prefix_hash",
        "dims",
        "d_model",
        "n_heads",
        "n_layers",
        "use_relu_sq",
        "ffn_mult",
        "actor_h3_blocks",
        "critic_h3_blocks",
        "use_gts_ir_net",
        "use_block_attnres",
        "attnres_groups",
        "use_full_bus96",
        "use_r0_deck_compiler",
        "use_adt_modes",
        "bus_channels",
        "r0_d_model",
        "r0_n_heads",
        "r0_n_layers",
        "adt_num_modes",
        "id_soft_cap_radius",
        "id_emb_baked",
    ):
        assert meta.get(key) == expected[key], (
            f"safetensors v9 metadata mismatch for `{key}`: got={meta.get(key)!r} expected={expected[key]!r}"
        )
    assert meta["arch"] == ARCH_V9_NAME
    assert meta["dims"] == expected["dims"]
    assert meta.get("schema_version", "9") == str(cfg.schema_version), (
        f"safetensors v9 metadata mismatch for `schema_version`: "
        f"got={meta.get('schema_version', '9')!r} expected={str(cfg.schema_version)!r}"
    )
    for opt_key, default_val in (
        ("use_sheaf_equip", "true"),
        ("use_simple_deck_pool", "false"),
        ("use_isotropic_96", "false"),
        ("use_peri_ln", "false"),
    ):
        got_v = meta.get(opt_key, default_val)
        exp_v = expected.get(opt_key, default_val)
        assert got_v == exp_v, (
            f"safetensors v9 metadata mismatch for `{opt_key}`: got={got_v!r} expected={exp_v!r}"
        )


def export_golden_v9(
    out_dir: Path,
    *,
    variant: str,
    use_relu_sq: bool,
    d_model: int,
    n_heads: int,
    n_layers: int,
    ffn_mult: int,
    actor_h3_blocks: int,
    critic_h3_blocks: int,
    use_gts_ir_net: bool = True,
    use_block_attnres: bool = True,
    v11_arm_b: bool = False,
    bake_serving: bool = True,
    schema_version: int = 9,
    use_v10_bus_tables: bool = False,
    seed: int,
    states: dict[str, torch.Tensor],
) -> tuple[Path, Path]:
    """Export a baked or unbaked `RetaimNetV9` checkpoint + golden input/output safetensors."""
    from dataclasses import replace

    torch.manual_seed(seed)
    privileged_dim = (
        int(native.V10_PRIVILEGED_DIM) if schema_version == 10 else int(native.PRIVILEGED_DIM)
    )
    overrides = {
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "use_relu_sq": use_relu_sq,
        "ffn_mult": ffn_mult,
        "actor_h3_blocks": actor_h3_blocks,
        "critic_h3_blocks": critic_h3_blocks,
        "use_gts_ir_net": use_gts_ir_net,
        "use_block_attnres": use_block_attnres,
        "schema_version": schema_version,
        "privileged_dim": privileged_dim,
        "use_v10_bus_tables": use_v10_bus_tables,
        "attn_backend": "math",
    }
    if v11_arm_b:
        overrides.update(
            {
                "use_sheaf_equip": False,
                "use_full_bus96": False,
                "use_r0_deck_compiler": False,
                "use_adt_modes": False,
                "use_simple_deck_pool": True,
                "use_gts_ir_net": False,
                "use_block_attnres": False,
            }
        )
    cfg = RetaimNetV9Config.v9_deep(**overrides) if variant == "deep" else RetaimNetV9Config.v9_base(**overrides)
    model = RetaimNetV9(cfg).eval()
    my_deck = states["my_deck_ids"]

    with torch.no_grad():
        # Verify fail-closed my_deck_ids guard + explicit allow_empty_deck=True finiteness.
        try:
            model.forward_search(
                states["actor_obs"],
                states["token_ids"],
                states["char_equip_ids"],
                states["action_mask"],
            )
            raise AssertionError("RetaimNetV9.forward_search should fail closed when my_deck_ids is None")
        except ValueError:
            pass
        emp_lp, emp_val = model.forward_search(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["action_mask"],
            allow_empty_deck=True,
        )
        assert bool(torch.isfinite(emp_lp).all().item()) and bool(torch.isfinite(emp_val).all().item()), (
            "RetaimNetV9 allow_empty_deck=True produced non-finite output"
        )

        lp, val, bel = model.forward_search_with_belief(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["action_mask"],
            my_deck_ids=my_deck,
        )
        fs_lp, fs_val = model.forward_search(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["action_mask"],
            my_deck_ids=my_deck,
        )
        assert torch.allclose(fs_lp, lp, atol=1e-6), "PyTorch v9 forward_search log_probs mismatch"
        assert torch.allclose(fs_val, val, atol=1e-6), "PyTorch v9 forward_search value mismatch"

        cache = model.compile_matchup_from_dense(states["token_ids"][:, :TOTAL_CHARS_LEN], my_deck)
        c_lp, c_val = model.forward_search(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["action_mask"],
            matchup_cache=cache,
        )
        assert torch.allclose(c_lp, lp, atol=1e-6), "PyTorch v9 MatchupCacheV9 log_probs mismatch"
        assert torch.allclose(c_val, val, atol=1e-6), "PyTorch v9 MatchupCacheV9 value mismatch"

        out_all = model.forward_all(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["critic_priv"],
            states["action_mask"],
            my_deck_ids=my_deck,
            use_live_encoder=True,
            ir_slot_dropout=0.25,
            ppg_id_dropout=0.25,
            ppg_char_id_dropout=0.15,
            apply_deck_dropout=True,
        )
        assert torch.allclose(out_all.log_probs, lp, atol=0.0), "v9 dropout leaked into .eval() log_probs"
        assert torch.allclose(out_all.belief_pred, bel, atol=0.0), "v9 dropout leaked into .eval() belief"

        so_lp, so_pwin, so_owin = model.forward_search_with_oracle(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["critic_priv"],
            states["action_mask"],
            my_deck_ids=my_deck,
        )
        assert torch.allclose(so_lp, lp, atol=1e-6), "v9 forward_search_with_oracle log_probs mismatch"
        assert torch.allclose(so_pwin, val, atol=1e-6), "v9 forward_search_with_oracle p_win_val mismatch"
        assert torch.allclose(
            so_owin, torch.sigmoid(out_all.oracle_win_logit) * 2.0 - 1.0, atol=1e-6
        ), "v9 forward_search_with_oracle oracle_win_val mismatch"

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model_v9.safetensors"
    golden_path = out_dir / "golden_v9.safetensors"
    sidecar_path = out_dir / "model_v9.gts_encoder.safetensors"
    if not bake_serving:
        model.refresh_baked_gts_sem_()
    export_safetensors_v9(
        model,
        ckpt_path,
        cfg,
        dtype=torch.float32,
        bake_serving=bake_serving,
        sidecar_path=(sidecar_path if (bake_serving and use_gts_ir_net) else None),
    )
    _check_exported_metadata_v9(ckpt_path, cfg, id_emb_baked=bake_serving)

    # Verify serving reload matches live .eval() model within < 1e-5
    serving_cfg = replace(cfg, use_gts_ir_net=False, use_critic_opp_hand=False)
    reloaded_sd, reloaded_meta = load_and_verify_safetensors_v9(
        ckpt_path, cfg, device="cpu", dtype=torch.float32, strict_meta=True
    )
    serving_model = RetaimNetV9(serving_cfg).eval()
    incompat = serving_model.load_state_dict(reloaded_sd, strict=False)
    bad_missing = [
        k for k in incompat.missing_keys if not any(k.startswith(pref) for pref in _TRAIN_ONLY_EXPORT_PREFIXES)
    ]
    bad_unexpected = [
        k
        for k in incompat.unexpected_keys
        if bake_serving or not any(k.startswith(pref) for pref in _TRAIN_ONLY_EXPORT_PREFIXES)
    ]
    assert not bad_missing and not bad_unexpected, (
        f"v9 serving reload mismatch: missing={bad_missing}, unexpected={bad_unexpected}"
    )
    serving_model._id_emb_baked = reloaded_meta.get("id_emb_baked") == "true"
    with torch.no_grad():
        s_lp, s_val, s_bel = serving_model.forward_search_with_belief(
            states["actor_obs"],
            states["token_ids"],
            states["char_equip_ids"],
            states["action_mask"],
            my_deck_ids=my_deck,
        )
    max_lp_d = (s_lp - lp).abs().max().item()
    max_val_d = (s_val - val).abs().max().item()
    max_bel_d = (s_bel - bel).abs().max().item()
    assert max(max_lp_d, max_val_d, max_bel_d) < 1e-5, (
        f"v9 serving self-parity failed: lp={max_lp_d:.2e} val={max_val_d:.2e} bel={max_bel_d:.2e}"
    )
    mode_tag = (
        f"ir={int(use_gts_ir_net)},ar={int(use_block_attnres)},baked={int(bake_serving)}"
    )
    print(
        f"[parity-v9-{variant} {mode_tag}] self-parity OK (lp={max_lp_d:.2e}, val={max_val_d:.2e}, "
        f"bel={max_bel_d:.2e}, cache_diff={(c_lp - lp).abs().max().item():.2e})"
    )

    golden_tensors: dict[str, torch.Tensor] = {
        **states,
        "log_probs": lp.contiguous(),
        "value": val.contiguous(),
        "belief": bel.contiguous(),
        "v_oracle_logits": out_all.v_oracle_logits.contiguous(),
        "oracle_win_logit": out_all.oracle_win_logit.contiguous(),
        "p_win_logit": out_all.p_win_logit.contiguous(),
        "p_win_val_oracle": so_pwin.contiguous(),
        "oracle_win_val": so_owin.contiguous(),
        "aux_eor_hp": out_all.aux_eor_hp.contiguous(),
        "aux_eor_ko": out_all.aux_eor_ko.contiguous(),
        "aux_char_surv": out_all.aux_char_surv.contiguous(),
    }
    for key in ("mode_probs", "belief_static", "log_bf"):
        val_t = getattr(out_all, key)
        if val_t is not None:
            golden_tensors[key] = val_t.contiguous()
    st_save_file(golden_tensors, str(golden_path))
    return ckpt_path, golden_path


def verify_one_v9(
    retaim_ai_bin: Path,
    *,
    variant: str,
    use_relu_sq: bool,
    d_model: int,
    n_heads: int,
    n_layers: int,
    ffn_mult: int,
    actor_h3_blocks: int,
    critic_h3_blocks: int,
    use_gts_ir_net: bool = True,
    use_block_attnres: bool = True,
    v11_arm_b: bool = False,
    bake_serving: bool = True,
    schema_version: int = 9,
    use_v10_bus_tables: bool = False,
    tol: float,
    seed: int,
    states: dict[str, torch.Tensor],
) -> None:
    with tempfile.TemporaryDirectory(prefix="retaim_parity_v9_") as td:
        ckpt_path, golden_path = export_golden_v9(
            Path(td),
            variant=variant,
            use_relu_sq=use_relu_sq,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            ffn_mult=ffn_mult,
            actor_h3_blocks=actor_h3_blocks,
            critic_h3_blocks=critic_h3_blocks,
            use_gts_ir_net=use_gts_ir_net,
            use_block_attnres=use_block_attnres,
            v11_arm_b=v11_arm_b,
            bake_serving=bake_serving,
            schema_version=schema_version,
            use_v10_bus_tables=use_v10_bus_tables,
            seed=seed,
            states=states,
        )
        cmd = [
            str(retaim_ai_bin),
            "verify-parity",
            "--checkpoint",
            str(ckpt_path),
            "--golden",
            str(golden_path),
            "--tol",
            str(tol),
        ]
        res = subprocess.run(cmd, check=True, text=True, capture_output=True)
        print(res.stdout.strip())
        if res.stderr.strip():
            print(res.stderr.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PyTorch <-> Burn SafetensorsStore parity")
    parser.add_argument("--retaim-ai", type=Path, default=Path("../target/release/retaim-ai"))
    parser.add_argument("--arch", choices=["v6", "v7", "v9"], default="v6")
    parser.add_argument("--v9-variant", choices=["base", "deep"], default="deep")
    parser.add_argument("--no-gts-ir-net", action="store_true")
    parser.add_argument("--no-block-attnres", action="store_true")
    parser.add_argument(
        "--v11-arm-b",
        action="store_true",
        help="Verify Exp 11.2 Arm B (Plain Core-32/Ctx-64: no sheaf/bus96/r0/adt, simple deck pool)",
    )
    parser.add_argument("--unbaked-id-emb", action="store_true")
    parser.add_argument("--schema-version", type=int, choices=[9, 10], default=9)
    parser.add_argument("--v10-bus-tables", action="store_true")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--tol", type=float, default=1e-4)
    args = parser.parse_args()
    if args.arch != "v9" and (args.schema_version != 9 or args.v10_bus_tables):
        parser.error("--schema-version 10 and --v10-bus-tables require --arch v9")
    if not os.path.exists(args.retaim_ai):
        raise FileNotFoundError(f"retaim-ai binary not found at {args.retaim_ai}")

    if args.arch == "v9":
        states_v9 = collect_diverse_states_v9(
            8, num_synthetic=4, schema_version=args.schema_version
        )
        eff_layers = (
            args.layers
            if args.layers is not None
            else (8 if args.v9_variant == "deep" else 6)
        )
        if args.v11_arm_b:
            cases = [(False, False, not args.unbaked_id_emb, True, 45)]
        elif args.no_gts_ir_net or args.no_block_attnres or args.unbaked_id_emb:
            cases = [
                (
                    not args.no_gts_ir_net,
                    not args.no_block_attnres,
                    not args.unbaked_id_emb,
                    False,
                    42,
                )
            ]
        else:
            cases = [
                (False, False, True, False, 42),   # Legacy v9.0 M3.2 Arm B baked
                (True, True, True, False, 43),     # Full Arm A baked
                (False, False, False, False, 44),  # Unbaked v9.0 M3.2 Arm B
                (False, False, True, True, 45),    # v11 Exp 11.2 Arm B (Plain Core-32/Ctx-64) baked
            ]
        for use_ir, use_ar, bake, is_v11_b, seed in cases:
            verify_one_v9(
                args.retaim_ai,
                variant=args.v9_variant,
                use_relu_sq=True,
                d_model=args.d_model,
                n_heads=args.heads,
                n_layers=eff_layers,
                ffn_mult=2,
                actor_h3_blocks=0,
                critic_h3_blocks=1,
                use_gts_ir_net=use_ir,
                use_block_attnres=use_ar,
                v11_arm_b=is_v11_b,
                bake_serving=bake,
                schema_version=args.schema_version,
                use_v10_bus_tables=bool(args.v10_bus_tables),
                tol=args.tol,
                seed=seed,
                states=states_v9,
            )
        return

    v67_layers = args.layers if args.layers is not None else 6
    states = collect_diverse_states(8, num_synthetic=4)
    if args.arch == "v7":
        # 1. `blackwell-v7` locked default: ReLU², ffn_mult=2, actor_h3=0, critic_h3=1
        verify_one_v7(
            args.retaim_ai,
            use_relu_sq=True,
            d_model=args.d_model,
            n_heads=args.heads,
            n_layers=v67_layers,
            ffn_mult=2,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            tol=args.tol,
            seed=42,
            states=states,
        )
        # 2. SwiGLU fallback on v7_locked
        verify_one_v7(
            args.retaim_ai,
            use_relu_sq=False,
            d_model=args.d_model,
            n_heads=args.heads,
            n_layers=v67_layers,
            ffn_mult=2,
            actor_h3_blocks=0,
            critic_h3_blocks=1,
            tol=args.tol,
            seed=44,
            states=states,
        )
        return

    # 1. Arbiter-B A0 / `blackwell-v6` default: ReLU², ffn_mult=2, actor_h3=0, critic_h3=1
    verify_one(
        args.retaim_ai,
        use_relu_sq=True,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=v67_layers,
        ffn_mult=2,
        actor_h3_blocks=0,
        critic_h3_blocks=1,
        tol=args.tol,
        seed=42,
        states=states,
    )
    # 2. Expanded ablation: ReLU², ffn_mult=3, actor_h3=1, critic_h3=1
    verify_one(
        args.retaim_ai,
        use_relu_sq=True,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=v67_layers,
        ffn_mult=3,
        actor_h3_blocks=1,
        critic_h3_blocks=1,
        tol=args.tol,
        seed=43,
        states=states,
    )
    # 3. SwiGLU fallback: relu_sq=False, ffn_mult=2, actor_h3=0, critic_h3=1
    verify_one(
        args.retaim_ai,
        use_relu_sq=False,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=v67_layers,
        ffn_mult=2,
        actor_h3_blocks=0,
        critic_h3_blocks=1,
        tol=args.tol,
        seed=44,
        states=states,
    )


if __name__ == "__main__":
    main()
