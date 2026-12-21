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
from safetensors.torch import save_file as st_save_file

from . import _retaim_native as native
from .eval import _alloc_eval_host
from .model import RetaimNet, RetaimNetConfig, export_safetensors


def _build_synthetic_v6_states(num_synthetic: int = 4) -> dict[str, torch.Tensor]:
    """Build deterministic synthetic states exercising all v6.0 paths with non-zero inputs."""
    g_dim = native.GLOBAL_FEAT_DIM
    n_tok = native.NUM_ENTITY_TOKENS
    t_dim = native.TOKEN_FEAT_DIM
    core_n = native.CORE_TOKENS
    eq_slots = native.CHAR_EQUIP_SLOTS
    priv_dim = native.PRIVILEGED_DIM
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

        # Non-zero SelectCard, my_summons, and opp_known_hand context tokens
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
            # Populate all 4 slots on all 6 chars for even rows and 4 chars for odd rows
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

    priv = torch.rand((num_synthetic, priv_dim), generator=gen, dtype=torch.float32) * 0.5
    return {
        "actor_obs": obs,
        "token_ids": tok,
        "char_equip_ids": eq,
        "critic_priv": priv,
        "action_mask": mask,
    }


def collect_diverse_states(batch_size: int = 8, num_synthetic: int = 4) -> dict[str, torch.Tensor]:
    """Collect `batch_size` real `GameV2` states plus `num_synthetic` rich synthetic v6.0 states."""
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


def verify_one(retaim_ai_bin: Path, use_relu_sq: bool, d_model: int, n_heads: int, n_layers: int, tol: float) -> None:
    torch.manual_seed(42 if use_relu_sq else 43)
    cfg = RetaimNetConfig(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        use_relu_sq=use_relu_sq,
        attn_backend="math",
    )
    model = RetaimNet(cfg).eval()
    states = collect_diverse_states(8, num_synthetic=4)
    with torch.no_grad():
        lp, val, bel = model.forward_search_with_belief(
            states["actor_obs"], states["token_ids"], states["char_equip_ids"], states["action_mask"]
        )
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PyTorch <-> Burn SafetensorsStore parity")
    parser.add_argument("--retaim-ai", type=Path, default=Path("../target/release/retaim-ai"))
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--tol", type=float, default=1e-4)
    args = parser.parse_args()
    if not os.path.exists(args.retaim_ai):
        raise FileNotFoundError(f"retaim-ai binary not found at {args.retaim_ai}")
    verify_one(args.retaim_ai, True, args.d_model, args.heads, args.layers, args.tol)
    verify_one(args.retaim_ai, False, args.d_model, args.heads, args.layers, args.tol)


if __name__ == "__main__":
    main()
