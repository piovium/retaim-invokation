# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Patch Day-0 `<20 ms` CPU `GTS-IR-Net` rebaker.

Updates a serving v9 `.safetensors` checkpoint's baked `gts_sem.weight` from a fresh
`gts_ir_tokens.bin` (+ optional `static_sem.bin`) using either a frozen `GtsIrNet` sidecar
or direct `--static-sem-only` mode (for `use_gts_ir_net=False` Arm B checkpoints).
Strictly fails closed on `gts_ir_schema_hash` or append-only `vocab_prefix_hash` mismatch,
and resets `id_emb.weight[v] = 0.0` for all newly appended or mutated rows while leaving
unchanged rows bit-identical.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file

from retaim_train import _retaim_native as native
from retaim_train.gts_ir_net import (
    STATIC_SEM_DIM,
    VOCAB_SIZE,
    load_embedded_gts_ir,
    load_gts_encoder_sidecar,
    load_gts_ir_file,
)


def _load_static_sem(static_sem_bin_path: str | Path | None) -> torch.Tensor:
    if static_sem_bin_path is None:
        return torch.tensor(native.static_sem_v9_table(), dtype=torch.float32).view(
            VOCAB_SIZE, STATIC_SEM_DIM
        )
    raw = Path(static_sem_bin_path).read_bytes()
    dense_bytes = VOCAB_SIZE * STATIC_SEM_DIM * 4
    if len(raw) == dense_bytes:
        return (
            torch.frombuffer(bytearray(raw), dtype=torch.float32)
            .view(VOCAB_SIZE, STATIC_SEM_DIM)
            .clone()
            .contiguous()
        )
    rec_bytes = 2 + STATIC_SEM_DIM * 4
    if len(raw) == 0 or len(raw) % rec_bytes != 0:
        raise ValueError(
            f"static_sem.bin byte length mismatch: got {len(raw)} "
            f"(expected dense {dense_bytes} or multiple of sparse record {rec_bytes})"
        )
    out = torch.zeros((VOCAB_SIZE, STATIC_SEM_DIM), dtype=torch.float32)
    fmt = f"<H{STATIC_SEM_DIM}f"
    for off in range(0, len(raw), rec_bytes):
        vals = struct.unpack_from(fmt, raw, off)
        vid = vals[0]
        if vid < VOCAB_SIZE:
            out[vid] = torch.tensor(vals[1:], dtype=torch.float32)
    return out


def rebake_checkpoint(
    ckpt_path: str | Path,
    sidecar_path: str | Path | None,
    out_path: str | Path,
    *,
    gts_ir_bin_path: str | Path | None = None,
    static_sem_bin_path: str | Path | None = None,
) -> dict[str, Any]:
    """Re-bake `gts_sem.weight` on CPU and selectively zero `id_emb.weight` for changed/new rows."""
    ckpt_p = Path(ckpt_path)
    with safe_open(str(ckpt_p), framework="pt", device="cpu") as f:
        ckpt_meta = dict(f.metadata() or {})
        tensors: dict[str, torch.Tensor] = {k: f.get_tensor(k).clone() for k in f.keys()}  # noqa: SIM118

    if "gts_sem.weight" not in tensors or "id_emb.weight" not in tensors:
        raise ValueError(f"checkpoint {ckpt_p} missing `gts_sem.weight` or `id_emb.weight`")

    new_ir = load_gts_ir_file(gts_ir_bin_path) if gts_ir_bin_path is not None else load_embedded_gts_ir()
    new_static_sem = _load_static_sem(static_sem_bin_path)
    old_gts_sem = tensors["gts_sem.weight"]
    new_schema_hex = f"{new_ir.gts_ir_schema_hash:#018x}"
    ckpt_schema_hex = ckpt_meta.get("gts_ir_schema_hash")

    static_sem_only = sidecar_path is None
    if static_sem_only:
        if ckpt_schema_hex != new_schema_hex:
            raise ValueError(
                "gts_ir_schema_hash mismatch (fail-closed): "
                f"ckpt={ckpt_schema_hex!r} new_ir={new_schema_hex!r}"
            )
        old_active_len = int(ckpt_meta.get("vocab_active_len", "0"))
        old_prefix_hex = ckpt_meta.get("vocab_prefix_hash")
        if old_active_len <= 1 or old_active_len > new_ir.vocab_active_len:
            raise ValueError(
                f"non-append-only vocab_active_len: old={old_active_len} new={new_ir.vocab_active_len}"
            )
        if gts_ir_bin_path is None:
            cur_prefix = native.vocab_prefix_hash(old_active_len - 1)
            cur_prefix_hex = f"{cur_prefix:#018x}" if cur_prefix is not None else None
            if cur_prefix_hex != old_prefix_hex:
                raise ValueError(
                    "vocab_prefix_hash mismatch (non-append-only vocab mutation): "
                    f"old={old_prefix_hex!r} current={cur_prefix_hex!r}"
                )
        t0 = time.perf_counter()
        if tuple(new_static_sem.shape) != tuple(old_gts_sem.shape):
            raise ValueError(
                f"static_sem shape mismatch: new={tuple(new_static_sem.shape)} old={tuple(old_gts_sem.shape)}"
            )
        new_gts_sem = new_static_sem.to(dtype=old_gts_sem.dtype).contiguous()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        id_emb = tensors["id_emb.weight"]
        reset_changed_rows = 0
        reset_new_rows = 0
        unchanged_rows = 0
        with torch.no_grad():
            id_emb[0].zero_()
            row_diff = (new_gts_sem.float() - old_gts_sem.float()).abs().max(dim=1).values
            max_active = min(new_ir.vocab_active_len, id_emb.shape[0], new_gts_sem.shape[0])
            for v in range(1, max_active):
                if v >= old_active_len:
                    if bool((id_emb[v] != 0).any().item()):
                        id_emb[v].zero_()
                    reset_new_rows += 1
                elif float(row_diff[v].item()) > 1e-6:
                    id_emb[v].zero_()
                    reset_changed_rows += 1
                else:
                    unchanged_rows += 1
            # Ensure unused padding rows beyond vocab_active_len stay zeroed.
            if max_active < id_emb.shape[0]:
                id_emb[max_active:].zero_()
    else:
        encoder, old_ir_row_hash, sidecar_meta = load_gts_encoder_sidecar(
            sidecar_path, device="cpu", ir_data=new_ir
        )
        encoder.eval()

        sidecar_schema_hex = sidecar_meta.get("gts_ir_schema_hash")
        if ckpt_schema_hex != new_schema_hex or sidecar_schema_hex != new_schema_hex:
            raise ValueError(
                "gts_ir_schema_hash mismatch (fail-closed): "
                f"ckpt={ckpt_schema_hex!r} sidecar={sidecar_schema_hex!r} new_ir={new_schema_hex!r}"
            )

        old_active_len = int(sidecar_meta.get("vocab_active_len", ckpt_meta.get("vocab_active_len", "0")))
        old_prefix_hex = sidecar_meta.get("vocab_prefix_hash", ckpt_meta.get("vocab_prefix_hash"))
        if old_active_len <= 1 or old_active_len > new_ir.vocab_active_len:
            raise ValueError(
                f"non-append-only vocab_active_len: old={old_active_len} new={new_ir.vocab_active_len}"
            )
        if gts_ir_bin_path is None:
            cur_prefix = native.vocab_prefix_hash(old_active_len - 1)
            cur_prefix_hex = f"{cur_prefix:#018x}" if cur_prefix is not None else None
            if cur_prefix_hex != old_prefix_hex:
                raise ValueError(
                    "vocab_prefix_hash mismatch (non-append-only vocab mutation): "
                    f"old={old_prefix_hex!r} current={cur_prefix_hex!r}"
                )

        t0 = time.perf_counter()
        with torch.no_grad():
            new_gts_sem = encoder(new_static_sem, ir_slot_dropout=0.0, return_hidden=False)
            assert isinstance(new_gts_sem, torch.Tensor)
            new_gts_sem = new_gts_sem.to(dtype=old_gts_sem.dtype).contiguous()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        id_emb = tensors["id_emb.weight"]
        old_v_act = len(old_ir_row_hash)
        reset_changed_rows = 0
        reset_new_rows = 0
        unchanged_rows = 0

        with torch.no_grad():
            id_emb[0].zero_()
            for v in range(1, new_ir.v_act):
                if v >= old_v_act:
                    if bool((id_emb[v] != 0).any().item()):
                        id_emb[v].zero_()
                    reset_new_rows += 1
                elif new_ir.ir_row_hash[v] != old_ir_row_hash[v]:
                    id_emb[v].zero_()
                    reset_changed_rows += 1
                else:
                    unchanged_rows += 1

    tensors["gts_sem.weight"] = new_gts_sem
    ckpt_meta["vocab_hash"] = f"{new_ir.vocab_hash:#018x}"
    ckpt_meta["vocab_prefix_hash"] = f"{new_ir.vocab_prefix_hash:#018x}"
    ckpt_meta["vocab_active_len"] = str(new_ir.vocab_active_len)
    ckpt_meta["gts_ir_schema_hash"] = new_schema_hex

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_name(out_p.name + ".tmp")
    st_save_file(tensors, str(tmp), metadata=ckpt_meta)
    os.replace(tmp, out_p)

    return {
        "mode": "static_sem_only" if static_sem_only else "gts_ir_net",
        "elapsed_ms": round(elapsed_ms, 3),
        "reset_changed_rows": reset_changed_rows,
        "reset_new_rows": reset_new_rows,
        "unchanged_rows": unchanged_rows,
        "v_act": new_ir.v_act,
        "vocab_active_len": new_ir.vocab_active_len,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch Day-0 CPU GTS-IR-Net / static_sem checkpoint rebaker")
    parser.add_argument("--ckpt", required=True, help="Input serving v9 .safetensors checkpoint")
    parser.add_argument("--sidecar", default=None, help="Frozen .gts_encoder.safetensors sidecar (omit with --static-sem-only)")
    parser.add_argument("--static-sem-only", action="store_true", help="Rebake directly from static_sem.bin without a GtsIrNet sidecar")
    parser.add_argument("--out", required=True, help="Output rebaked .safetensors path")
    parser.add_argument("--gts-ir-bin", default=None, help="Optional override path to gts_ir_tokens.bin")
    parser.add_argument("--static-sem-bin", default=None, help="Optional override path to static_sem.bin")
    args = parser.parse_args()

    if args.static_sem_only and args.sidecar is not None:
        parser.error("--static-sem-only and --sidecar are mutually exclusive")
    if not args.static_sem_only and args.sidecar is None:
        parser.error("either --sidecar or --static-sem-only is required")

    stats = rebake_checkpoint(
        args.ckpt,
        None if args.static_sem_only else args.sidecar,
        args.out,
        gts_ir_bin_path=args.gts_ir_bin,
        static_sem_bin_path=args.static_sem_bin,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
