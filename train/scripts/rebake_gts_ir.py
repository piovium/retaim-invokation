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
import re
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
from retaim_train.model_v9 import ARCH_V9_NAME

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOCAB_REGISTRY = REPO_ROOT / "vocab_registry.json"


_HEX64_RE = re.compile(r"^0x[0-9a-f]{16}$")


def _validate_hex64(val: str, name: str) -> str:
    if not _HEX64_RE.fullmatch(val):
        raise ValueError(f"invalid {name} hex64 format (expected lowercase 0x + 16 hex chars): {val!r}")
    return val


def _fnv1a64_vocab_registry_hashes(
    entries: dict[str, int], old_prefix_len: int, new_prefix_len: int
) -> tuple[str, str, str]:
    offset_basis = 0xCBF29CE484222325
    prime = 0x100000001B3
    mask = 0xFFFFFFFFFFFFFFFF

    sorted_pairs = sorted(entries.items(), key=lambda kv: kv[0])
    full_h = offset_basis
    for key, vid in sorted_pairs:
        for b in f"{key}={vid}\n".encode():
            full_h ^= b
            full_h = (full_h * prime) & mask

    by_vid = sorted(entries.items(), key=lambda kv: kv[1])
    if old_prefix_len > new_prefix_len or len(by_vid) < new_prefix_len:
        raise ValueError(
            f"vocab_registry has {len(by_vid)} entries, need old_prefix_len={old_prefix_len} <= new_prefix_len={new_prefix_len}"
        )
    pref_h = offset_basis
    old_pref_h = offset_basis
    for expect_vid, (key, vid) in enumerate(by_vid[:new_prefix_len], start=1):
        if vid != expect_vid:
            raise ValueError(
                f"vocab_registry non-contiguous vid at index {expect_vid}: got {vid} ({key!r})"
            )
        for b in f"{vid}:{key}\n".encode():
            pref_h ^= b
            pref_h = (pref_h * prime) & mask
        if expect_vid == old_prefix_len:
            old_pref_h = pref_h

    return f"{full_h:#018x}", f"{old_pref_h:#018x}", f"{pref_h:#018x}"


def _verify_vocab_prefix(
    *,
    old_active_len: int,
    old_prefix_hex: str | None,
    new_ir: Any,
    gts_ir_bin_path: str | Path | None,
    vocab_registry_path: str | Path | None,
) -> None:
    if old_active_len <= 1 or old_active_len > new_ir.vocab_active_len:
        raise ValueError(
            f"non-append-only vocab_active_len: old={old_active_len} new={new_ir.vocab_active_len}"
        )
    if not old_prefix_hex:
        raise ValueError("checkpoint missing required `vocab_prefix_hash` metadata")

    old_prefix_len = old_active_len - 1
    new_prefix_len = new_ir.vocab_active_len - 1
    new_vocab_hex = f"{new_ir.vocab_hash:#018x}"
    got_new_prefix_hex = f"{new_ir.vocab_prefix_hash:#018x}"
    if old_active_len == new_ir.vocab_active_len:
        if got_new_prefix_hex != old_prefix_hex:
            raise ValueError(
                "vocab_prefix_hash mismatch (non-append-only vocab mutation): "
                f"old={old_prefix_hex!r} new={got_new_prefix_hex!r}"
            )
        return

    if gts_ir_bin_path is None or new_vocab_hex == native.VOCAB_HASH_HEX:
        cur_old = native.vocab_prefix_hash(old_prefix_len)
        cur_old_hex = f"{cur_old:#018x}" if cur_old is not None else None
        if cur_old_hex != old_prefix_hex:
            raise ValueError(
                "vocab_prefix_hash mismatch (non-append-only vocab mutation): "
                f"old={old_prefix_hex!r} current={cur_old_hex!r}"
            )
        cur_new = native.vocab_prefix_hash(new_prefix_len)
        cur_new_hex = f"{cur_new:#018x}" if cur_new is not None else None
        if cur_new_hex != got_new_prefix_hex:
            raise ValueError(
                "new gts_ir vocab_prefix_hash mismatch against native vocab: "
                f"header={got_new_prefix_hex!r} native={cur_new_hex!r}"
            )
        return

    reg_path = Path(vocab_registry_path) if vocab_registry_path is not None else DEFAULT_VOCAB_REGISTRY
    if not reg_path.is_file():
        raise ValueError(
            "cannot verify append-only vocab_prefix_hash for external --gts-ir-bin "
            f"(old_active_len={old_active_len} < new={new_ir.vocab_active_len}): "
            f"vocab registry not found at {reg_path}"
        )
    reg_data = json.loads(reg_path.read_text(encoding="utf-8"))
    entries = reg_data.get("entries")
    if not isinstance(entries, dict):
        raise TypeError(f"invalid vocab registry format in {reg_path}: missing `entries` object")
    full_hex, reg_old_pref_hex, reg_new_pref_hex = _fnv1a64_vocab_registry_hashes(
        entries, old_prefix_len, new_prefix_len
    )
    if full_hex != new_vocab_hex:
        raise ValueError(
            "vocab_registry.json vocab_hash mismatch against external --gts-ir-bin: "
            f"registry={full_hex!r} new_ir={new_vocab_hex!r}"
        )
    if reg_old_pref_hex != old_prefix_hex:
        raise ValueError(
            "vocab_prefix_hash mismatch (non-append-only vocab mutation): "
            f"old={old_prefix_hex!r} registry_prefix={reg_old_pref_hex!r}"
        )
    if reg_new_pref_hex != got_new_prefix_hex:
        raise ValueError(
            "new gts_ir vocab_prefix_hash mismatch against vocab_registry.json: "
            f"header={got_new_prefix_hex!r} registry={reg_new_pref_hex!r}"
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
    vocab_registry_path: str | Path | None = None,
    threat_bucket_prefix_hash: str | None = None,
    gts_bus_prefix_hash: str | None = None,
) -> dict[str, Any]:
    """Re-bake `gts_sem.weight` on CPU and selectively zero `id_emb.weight` for changed/new rows."""
    ckpt_p = Path(ckpt_path)
    with safe_open(str(ckpt_p), framework="pt", device="cpu") as f:
        ckpt_meta = dict(f.metadata() or {})
        tensors: dict[str, torch.Tensor] = {k: f.get_tensor(k).clone() for k in f.keys()}  # noqa: SIM118

    if ckpt_meta.get("arch") != ARCH_V9_NAME:
        raise ValueError(
            f"checkpoint arch mismatch (fail-closed): got={ckpt_meta.get('arch')!r} expected={ARCH_V9_NAME!r}"
        )

    if "gts_sem.weight" not in tensors or "id_emb.weight" not in tensors:
        raise ValueError(f"checkpoint {ckpt_p} missing `gts_sem.weight` or `id_emb.weight`")

    new_schema_enc_hex = f"{int(native.SCHEMA_HASH):#018x}"
    if "schema_hash" in ckpt_meta and ckpt_meta["schema_hash"] != new_schema_enc_hex:
        raise ValueError(
            "schema_hash mismatch (fail-closed): "
            f"ckpt={ckpt_meta['schema_hash']!r} current={new_schema_enc_hex!r}"
        )

    new_ir = load_gts_ir_file(gts_ir_bin_path) if gts_ir_bin_path is not None else load_embedded_gts_ir()
    new_static_sem = _load_static_sem(static_sem_bin_path)
    old_gts_sem = tensors["gts_sem.weight"]
    new_schema_hex = f"{new_ir.gts_ir_schema_hash:#018x}"
    ckpt_schema_hex = ckpt_meta.get("gts_ir_schema_hash")

    static_sem_only = sidecar_path is None
    if static_sem_only:
        if ckpt_meta.get("use_gts_ir_net") != "false":
            raise ValueError(
                "--static-sem-only requires checkpoint `use_gts_ir_net` == 'false' "
                f"(got {ckpt_meta.get('use_gts_ir_net')!r})"
            )
        if ckpt_schema_hex != new_schema_hex:
            raise ValueError(
                "gts_ir_schema_hash mismatch (fail-closed): "
                f"ckpt={ckpt_schema_hex!r} new_ir={new_schema_hex!r}"
            )
        old_active_len = int(ckpt_meta.get("vocab_active_len", "0"))
        old_prefix_hex = ckpt_meta.get("vocab_prefix_hash")
        _verify_vocab_prefix(
            old_active_len=old_active_len,
            old_prefix_hex=old_prefix_hex,
            new_ir=new_ir,
            gts_ir_bin_path=gts_ir_bin_path,
            vocab_registry_path=vocab_registry_path,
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
        if ckpt_meta.get("use_gts_ir_net") != "true":
            raise ValueError(
                "--sidecar requires checkpoint `use_gts_ir_net` == 'true' "
                f"(got {ckpt_meta.get('use_gts_ir_net')!r}; use --static-sem-only for Arm B)"
            )
        encoder, old_ir_row_hash, sidecar_meta = load_gts_encoder_sidecar(
            sidecar_path, device="cpu", ir_data=new_ir
        )
        encoder.eval()

        if sidecar_meta.get("arch") != "gts-ir-net-v1":
            raise ValueError(
                "sidecar arch mismatch (fail-closed): "
                f"got={sidecar_meta.get('arch')!r} expected='gts-ir-net-v1'"
            )

        sidecar_schema_hex = sidecar_meta.get("gts_ir_schema_hash")
        if ckpt_schema_hex != new_schema_hex or sidecar_schema_hex != new_schema_hex:
            raise ValueError(
                "gts_ir_schema_hash mismatch (fail-closed): "
                f"ckpt={ckpt_schema_hex!r} sidecar={sidecar_schema_hex!r} new_ir={new_schema_hex!r}"
            )

        for key in ("vocab_active_len", "vocab_prefix_hash", "vocab_hash"):
            c_val = ckpt_meta.get(key)
            s_val = sidecar_meta.get(key)
            if not c_val or not s_val or c_val != s_val:
                raise ValueError(
                    f"ckpt/sidecar `{key}` mismatch (fail-closed): ckpt={c_val!r} sidecar={s_val!r}"
                )

        old_active_len = int(ckpt_meta["vocab_active_len"])
        old_prefix_hex = ckpt_meta["vocab_prefix_hash"]
        _verify_vocab_prefix(
            old_active_len=old_active_len,
            old_prefix_hex=old_prefix_hex,
            new_ir=new_ir,
            gts_ir_bin_path=gts_ir_bin_path,
            vocab_registry_path=vocab_registry_path,
        )

        t0 = time.perf_counter()
        with torch.no_grad():
            new_gts_sem = encoder(new_static_sem, ir_slot_dropout=0.0, return_hidden=False)
            assert isinstance(new_gts_sem, torch.Tensor)
            if tuple(new_gts_sem.shape) != tuple(old_gts_sem.shape):
                raise ValueError(
                    f"rebaked gts_sem shape mismatch: new={tuple(new_gts_sem.shape)} old={tuple(old_gts_sem.shape)}"
                )
            new_gts_sem = new_gts_sem.to(dtype=old_gts_sem.dtype).contiguous()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        id_emb = tensors["id_emb.weight"]
        old_v_act = len(old_ir_row_hash)
        reset_changed_rows = 0
        reset_new_rows = 0
        unchanged_rows = 0
        max_active = min(new_ir.vocab_active_len, new_ir.v_act, id_emb.shape[0])

        with torch.no_grad():
            id_emb[0].zero_()
            for v in range(1, max_active):
                if v >= old_active_len:
                    if bool((id_emb[v] != 0).any().item()):
                        id_emb[v].zero_()
                    reset_new_rows += 1
                elif v >= old_v_act or new_ir.ir_row_hash[v] != old_ir_row_hash[v]:
                    id_emb[v].zero_()
                    reset_changed_rows += 1
                else:
                    unchanged_rows += 1
            if max_active < id_emb.shape[0]:
                id_emb[max_active:].zero_()

    new_vocab_hex = f"{new_ir.vocab_hash:#018x}"
    if gts_ir_bin_path is None or new_vocab_hex == native.VOCAB_HASH_HEX:
        old_prefix_len = old_active_len - 1
        if "threat_bucket_prefix_hash" in ckpt_meta and old_prefix_len <= native.VOCAB_ACTIVE_LEN:
            cur_tb_old = native.compute_threat_bucket_prefix_hash_py(old_prefix_len)
            if cur_tb_old is not None:
                cur_tb_old_hex = f"{int(cur_tb_old):#018x}"
                if cur_tb_old_hex != ckpt_meta["threat_bucket_prefix_hash"]:
                    raise ValueError(
                        "threat_bucket_prefix_hash mismatch (non-append-only bucket mutation): "
                        f"old={ckpt_meta['threat_bucket_prefix_hash']!r} current={cur_tb_old_hex!r}"
                    )
        new_prefix_len = new_ir.vocab_active_len - 1
        new_tb = native.compute_threat_bucket_prefix_hash_py(new_prefix_len)
        if new_tb is not None:
            native_tb_hex = f"{int(new_tb):#018x}"
            if threat_bucket_prefix_hash is not None:
                override_tb = _validate_hex64(threat_bucket_prefix_hash, "threat_bucket_prefix_hash")
                if override_tb != native_tb_hex:
                    raise ValueError(
                        f"threat_bucket_prefix_hash override mismatch vs native: "
                        f"override={override_tb!r} native={native_tb_hex!r}"
                    )
            ckpt_meta["threat_bucket_prefix_hash"] = native_tb_hex
        new_bus = native.compute_gts_bus_v9_prefix_hash_py(new_prefix_len)
        if new_bus is not None:
            native_bus_hex = f"{int(new_bus):#018x}"
            if gts_bus_prefix_hash is not None:
                override_bus = _validate_hex64(gts_bus_prefix_hash, "gts_bus_prefix_hash")
                if override_bus != native_bus_hex:
                    raise ValueError(
                        f"gts_bus_prefix_hash override mismatch vs native: "
                        f"override={override_bus!r} native={native_bus_hex!r}"
                    )
            ckpt_meta["gts_bus_prefix_hash"] = native_bus_hex
    else:
        if threat_bucket_prefix_hash is None or gts_bus_prefix_hash is None:
            raise ValueError(
                "external --gts-ir-bin with new vocab_hash requires rebuilding `_retaim_native` "
                "or passing explicit --threat-bucket-prefix-hash and --gts-bus-prefix-hash "
                "(refusing to leave stale hashes in checkpoint metadata)"
            )
        ckpt_meta["threat_bucket_prefix_hash"] = _validate_hex64(
            threat_bucket_prefix_hash, "threat_bucket_prefix_hash"
        )
        ckpt_meta["gts_bus_prefix_hash"] = _validate_hex64(
            gts_bus_prefix_hash, "gts_bus_prefix_hash"
        )

    tensors["gts_sem.weight"] = new_gts_sem
    ckpt_meta["schema_hash"] = new_schema_enc_hex
    ckpt_meta["vocab_hash"] = new_vocab_hex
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
    parser.add_argument("--vocab-registry", default=None, help="Optional path to vocab_registry.json for append-only prefix check")
    parser.add_argument("--threat-bucket-prefix-hash", default=None, help="Explicit 0x... hash required for external new-vocab rebakes")
    parser.add_argument("--gts-bus-prefix-hash", default=None, help="Explicit 0x... hash required for external new-vocab rebakes")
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
        vocab_registry_path=args.vocab_registry,
        threat_bucket_prefix_hash=args.threat_bucket_prefix_hash,
        gts_bus_prefix_hash=args.gts_bus_prefix_hash,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
