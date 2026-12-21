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


def collect_diverse_states(batch_size: int = 8) -> dict[str, torch.Tensor]:
    """Collect `batch_size` real `GameV2` states spanning Mulligan, Roll, and Action phases."""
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
    return {
        "actor_obs": buf["obs"].clone().float(),
        "token_ids": buf["tok"].clone().int(),
        "char_equip_ids": buf["eq"].clone().int(),
        "critic_priv": buf["priv"].clone().float(),
        "action_mask": buf["mask"].clone().float(),
    }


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
    states = collect_diverse_states(8)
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
