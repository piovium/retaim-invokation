# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Cycle-safe `GTS-IR-Net` hyper-encoder over compiled `.gts` IR (`gts_ir_tokens.bin`).

Compiles executable AST op slots (`K_ops=16`) and 1-hop typed neighbor edges (`K_nbr=16`) into
a static `[VOCAB_SIZE, STATIC_SEM_DIM]` table `gts_sem.weight` that is baked at export / shadow
sync for **0.000 ms** serving overhead in Burn 0.22 and native Apple Silicon Metal.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file
from torch import nn

from . import _retaim_native as native

GTS_IR_MAGIC = b"GTSIR01\0"
GTS_IR_VERSION = 1
GTS_IR_HEADER_BYTES = 64

# Frozen append-only grammar caps matching `schema/gts_ir_vocab.toml`
OP_CAP = 128
TRIG_CAP = 64
ELEM_TAG_CAP = 64
REL_CAP = 16
NUM_FREQS = (1.0, 2.0, 4.0)
STATIC_SEM_DIM = int(native.STATIC_SEM_DIM)
VOCAB_SIZE = int(native.VOCAB_SIZE)
RMS_EPS = 1e-5


def _rms_norm(x: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight=None, eps=eps)


def _unpack_u16_bits(raw_u16_le: bytes, v_act: int, k_ops: int) -> torch.Tensor:
    u16_i32 = (
        torch.frombuffer(bytearray(raw_u16_le), dtype=torch.int16)
        .to(dtype=torch.int32)
        .bitwise_and(0xFFFF)
        .view(v_act, k_ops, 1)
    )
    shifts = torch.arange(16, dtype=torch.int32).view(1, 1, 16)
    return u16_i32.bitwise_right_shift(shifts).bitwise_and(1).to(dtype=torch.float32).contiguous()


@dataclass(frozen=True)
class GtsIrData:
    """Parsed contiguous tensor representation of `gts_ir_tokens.bin`."""

    version: int
    v_act: int
    vocab_active_len: int
    k_ops: int
    k_nbr: int
    num_vals: int
    gts_ir_schema_hash: int
    vocab_prefix_hash: int
    vocab_hash: int
    row_active: torch.Tensor      # float32 [v_act]
    op_trig: torch.Tensor         # int64   [v_act, k_ops]
    op_id: torch.Tensor           # int64   [v_act, k_ops]
    op_elem: torch.Tensor         # int64   [v_act, k_ops]
    op_qmask_bits: torch.Tensor   # float32 [v_act, k_ops, 16]
    op_fmask_bits: torch.Tensor   # float32 [v_act, k_ops, 16]
    op_nums: torch.Tensor         # float32 [v_act, k_ops, num_vals]
    nbr_vid: torch.Tensor         # int64   [v_act, k_nbr]
    nbr_rel: torch.Tensor         # int64   [v_act, k_nbr]
    ir_row_hash: tuple[int, ...]  # len == v_act, unsigned 64-bit hashes


def parse_gts_ir_binary(raw: bytes) -> GtsIrData:
    """Parse and validate `gts_ir_tokens.bin` bytes into contiguous PyTorch tensors."""
    if len(raw) < GTS_IR_HEADER_BYTES:
        raise ValueError(
            f"gts_ir_tokens.bin truncated header: {len(raw)} < {GTS_IR_HEADER_BYTES}"
        )
    if raw[0:8] != GTS_IR_MAGIC:
        raise ValueError(f"invalid GTS-IR magic: {raw[0:8]!r}")

    version, v_act, vocab_active_len, k_ops, k_nbr, num_vals = struct.unpack_from(
        "<IIIIII", raw, 8
    )
    gts_ir_schema_hash, vocab_prefix_hash, vocab_hash = struct.unpack_from("<QQQ", raw, 32)
    if version != GTS_IR_VERSION:
        raise ValueError(f"unsupported GTS-IR version {version} (expected {GTS_IR_VERSION})")
    if v_act <= 0 or (v_act % 64) != 0 or v_act > VOCAB_SIZE:
        raise ValueError(
            f"invalid GTS-IR v_act={v_act} (must be multiple of 64 and <= {VOCAB_SIZE})"
        )
    expected_bytes = (
        GTS_IR_HEADER_BYTES
        + v_act
        + v_act * k_ops * 3
        + v_act * k_ops * 2 * 2
        + v_act * k_ops * num_vals * 4
        + v_act * k_nbr * 2
        + v_act * k_nbr
        + v_act * 8
    )
    if len(raw) != expected_bytes:
        raise ValueError(
            f"gts_ir_tokens.bin length mismatch: got {len(raw)} expected {expected_bytes}"
        )

    pos = GTS_IR_HEADER_BYTES

    def _take(n_bytes: int) -> bytes:
        nonlocal pos
        chunk = raw[pos : pos + n_bytes]
        pos += n_bytes
        return chunk

    row_active_u8 = torch.frombuffer(bytearray(_take(v_act)), dtype=torch.uint8)
    if int(row_active_u8[0].item()) != 0:
        raise ValueError("PAD row 0 must have row_active == 0")
    row_active = (row_active_u8 != 0).to(dtype=torch.float32).contiguous()

    n_op = v_act * k_ops
    op_trig = (
        torch.frombuffer(bytearray(_take(n_op)), dtype=torch.uint8)
        .to(dtype=torch.long)
        .view(v_act, k_ops)
        .clamp(0, TRIG_CAP - 1)
        .contiguous()
    )
    op_id = (
        torch.frombuffer(bytearray(_take(n_op)), dtype=torch.uint8)
        .to(dtype=torch.long)
        .view(v_act, k_ops)
        .clamp(0, OP_CAP - 1)
        .contiguous()
    )
    op_elem = (
        torch.frombuffer(bytearray(_take(n_op)), dtype=torch.uint8)
        .to(dtype=torch.long)
        .view(v_act, k_ops)
        .clamp(0, ELEM_TAG_CAP - 1)
        .contiguous()
    )
    op_qmask_bits = _unpack_u16_bits(_take(n_op * 2), v_act, k_ops)
    op_fmask_bits = _unpack_u16_bits(_take(n_op * 2), v_act, k_ops)
    op_nums = (
        torch.frombuffer(bytearray(_take(n_op * num_vals * 4)), dtype=torch.float32)
        .view(v_act, k_ops, num_vals)
        .clone()
        .contiguous()
    )

    n_nbr = v_act * k_nbr
    nbr_vid = (
        torch.frombuffer(bytearray(_take(n_nbr * 2)), dtype=torch.int16)
        .to(dtype=torch.int32)
        .bitwise_and(0xFFFF)
        .to(dtype=torch.long)
        .view(v_act, k_nbr)
        .clamp(0, v_act - 1)
        .contiguous()
    )
    nbr_rel = (
        torch.frombuffer(bytearray(_take(n_nbr)), dtype=torch.uint8)
        .to(dtype=torch.long)
        .view(v_act, k_nbr)
        .clamp(0, REL_CAP - 1)
        .contiguous()
    )
    ir_row_hash = struct.unpack_from(f"<{v_act}Q", raw, pos)
    pos += v_act * 8
    assert pos == len(raw)

    return GtsIrData(
        version=version,
        v_act=v_act,
        vocab_active_len=vocab_active_len,
        k_ops=k_ops,
        k_nbr=k_nbr,
        num_vals=num_vals,
        gts_ir_schema_hash=gts_ir_schema_hash,
        vocab_prefix_hash=vocab_prefix_hash,
        vocab_hash=vocab_hash,
        row_active=row_active,
        op_trig=op_trig,
        op_id=op_id,
        op_elem=op_elem,
        op_qmask_bits=op_qmask_bits,
        op_fmask_bits=op_fmask_bits,
        op_nums=op_nums,
        nbr_vid=nbr_vid,
        nbr_rel=nbr_rel,
        ir_row_hash=ir_row_hash,
    )


def load_embedded_gts_ir() -> GtsIrData:
    """Load `gts_ir_tokens.bin` embedded in `_retaim_native`."""
    return parse_gts_ir_binary(bytes(native.gts_ir_tokens_bytes()))


def load_gts_ir_file(path: str | Path) -> GtsIrData:
    """Load `gts_ir_tokens.bin` from disk."""
    return parse_gts_ir_binary(Path(path).read_bytes())


def u64_hashes_to_i32_pairs(hashes: tuple[int, ...] | list[int]) -> torch.Tensor:
    """Encode unsigned 64-bit hashes as portable `int32[N, 2]` `(lo, hi)` tensor."""
    n = len(hashes)
    out = torch.zeros((n, 2), dtype=torch.int32)
    for i, h in enumerate(hashes):
        u = int(h) & 0xFFFFFFFFFFFFFFFF
        lo = u & 0xFFFFFFFF
        hi = (u >> 32) & 0xFFFFFFFF
        if lo >= 0x80000000:
            lo -= 0x100000000
        if hi >= 0x80000000:
            hi -= 0x100000000
        out[i, 0] = lo
        out[i, 1] = hi
    return out


def i32_pairs_to_u64_hashes(pairs: torch.Tensor) -> tuple[int, ...]:
    """Decode `int32[N, 2]` `(lo, hi)` back into unsigned 64-bit Python ints."""
    rows = pairs.detach().to(device="cpu", dtype=torch.int32).tolist()
    return tuple((int(lo) & 0xFFFFFFFF) | ((int(hi) & 0xFFFFFFFF) << 32) for lo, hi in rows)


class GtsIrNet(nn.Module):
    """Cycle-safe 2-hop synchronous residual gated typed-GNN over compiled `.gts` IR."""

    def __init__(
        self,
        ir_data: GtsIrData | None = None,
        *,
        d_ir: int = 96,
        d_out: int = STATIC_SEM_DIM,
        vocab_size: int = VOCAB_SIZE,
        hop_alpha: float = 0.25,
    ) -> None:
        super().__init__()
        if ir_data is None:
            ir_data = load_embedded_gts_ir()
        if d_ir < 16 or (d_ir % 4 != 0):
            raise ValueError(f"GtsIrNet requires d_ir >= 16 divisible by 4, got {d_ir}")

        self.d_ir = d_ir
        self.d_out = d_out
        self.vocab_size = vocab_size
        self.hop_alpha = hop_alpha

        # Op slot encoders (`16+32+16+16+16+16 = 112 -> d_ir`)
        self.trig_emb = nn.Embedding(TRIG_CAP, 16, padding_idx=0)
        self.op_emb = nn.Embedding(OP_CAP, 32, padding_idx=0)
        self.elem_emb = nn.Embedding(ELEM_TAG_CAP, 16, padding_idx=0)
        num_in_dim = ir_data.num_vals * (1 + 2 * len(NUM_FREQS))  # 4 * 7 = 28
        self.num_proj = nn.Linear(num_in_dim, 16, bias=False)
        self.qmask_proj = nn.Linear(16, 16, bias=False)
        self.fmask_proj = nn.Linear(16, 16, bias=False)

        op_concat_dim = 16 + 32 + 16 + 16 + 16 + 16  # 112
        self.op_mlp_fc1 = nn.Linear(op_concat_dim, d_ir, bias=False)
        self.op_mlp_fc2 = nn.Linear(d_ir, d_ir, bias=False)

        # 4-head attentive op pooling over K_ops
        self.pool_score = nn.Linear(d_ir, 4, bias=False)
        self.pool_proj = nn.Linear(4 * d_ir, d_ir, bias=False)
        self.sem_in_proj = nn.Linear(d_out, d_ir, bias=False)

        # 2-hop synchronous residual gated typed-GNN (cycle-safe, NO topo sort)
        self.rel_emb = nn.Embedding(REL_CAP, 32, padding_idx=0)
        self.edge_msg = nn.ModuleList([nn.Linear(d_ir + 32, d_ir, bias=False) for _ in range(2)])
        self.edge_gate = nn.ModuleList(
            [nn.Linear(d_ir * 2 + 32, d_ir, bias=True) for _ in range(2)]
        )
        self.hop_ffn_fc1 = nn.ModuleList([nn.Linear(d_ir, d_ir * 2, bias=False) for _ in range(2)])
        self.hop_ffn_fc2 = nn.ModuleList([nn.Linear(d_ir * 2, d_ir, bias=False) for _ in range(2)])

        # Identity-initialized skip preserves STATIC_SEM_V3 at step 0
        self.w_skip = nn.Linear(d_out, d_out, bias=False)
        self.w_out = nn.Linear(d_ir, d_out, bias=False)
        with torch.no_grad():
            self.w_skip.weight.copy_(torch.eye(d_out))
        nn.init.normal_(self.w_out.weight, mean=0.0, std=0.02)

        # Training-only uniform 1/V_act auxiliary heads (read strictly from h_ir, no w_skip)
        self.aux_bus_head = nn.Linear(d_ir, 64, bias=True)
        self.aux_sem_head = nn.Linear(d_ir, d_out, bias=True)

        # Non-persistent graph buffers
        self.register_buffer("ir_row_active", ir_data.row_active, persistent=False)
        self.register_buffer("ir_op_trig", ir_data.op_trig, persistent=False)
        self.register_buffer("ir_op_id", ir_data.op_id, persistent=False)
        self.register_buffer("ir_op_elem", ir_data.op_elem, persistent=False)
        self.register_buffer("ir_op_qmask_bits", ir_data.op_qmask_bits, persistent=False)
        self.register_buffer("ir_op_fmask_bits", ir_data.op_fmask_bits, persistent=False)
        self.register_buffer("ir_op_nums", ir_data.op_nums, persistent=False)
        self.register_buffer("ir_nbr_vid", ir_data.nbr_vid, persistent=False)
        self.register_buffer("ir_nbr_rel", ir_data.nbr_rel, persistent=False)

        self.v_act: int = ir_data.v_act
        self.vocab_active_len: int = ir_data.vocab_active_len
        self.k_ops: int = ir_data.k_ops
        self.k_nbr: int = ir_data.k_nbr
        self.num_vals: int = ir_data.num_vals
        self.gts_ir_schema_hash: int = ir_data.gts_ir_schema_hash
        self.vocab_prefix_hash: int = ir_data.vocab_prefix_hash
        self.vocab_hash: int = ir_data.vocab_hash
        self.ir_row_hash: tuple[int, ...] = ir_data.ir_row_hash

    def load_ir_data(self, ir_data: GtsIrData) -> None:
        """Swap parsed GTS-IR graph buffers onto the module's current device."""
        device = self.w_out.weight.device
        self.ir_row_active = ir_data.row_active.to(device=device)
        self.ir_op_trig = ir_data.op_trig.to(device=device)
        self.ir_op_id = ir_data.op_id.to(device=device)
        self.ir_op_elem = ir_data.op_elem.to(device=device)
        self.ir_op_qmask_bits = ir_data.op_qmask_bits.to(device=device)
        self.ir_op_fmask_bits = ir_data.op_fmask_bits.to(device=device)
        self.ir_op_nums = ir_data.op_nums.to(device=device)
        self.ir_nbr_vid = ir_data.nbr_vid.to(device=device)
        self.ir_nbr_rel = ir_data.nbr_rel.to(device=device)
        self.v_act = ir_data.v_act
        self.vocab_active_len = ir_data.vocab_active_len
        self.k_ops = ir_data.k_ops
        self.k_nbr = ir_data.k_nbr
        self.num_vals = ir_data.num_vals
        self.gts_ir_schema_hash = ir_data.gts_ir_schema_hash
        self.vocab_prefix_hash = ir_data.vocab_prefix_hash
        self.vocab_hash = ir_data.vocab_hash
        self.ir_row_hash = ir_data.ir_row_hash

    @staticmethod
    def _fourier_encode_nums(nums: torch.Tensor) -> torch.Tensor:
        x = nums.float()
        y = torch.sign(x) * torch.log1p(x.abs())
        feats = [y]
        for freq in NUM_FREQS:
            fy = y * freq
            feats.append(torch.sin(fy))
            feats.append(torch.cos(fy))
        return torch.cat(feats, dim=-1)

    def forward(
        self,
        static_sem: torch.Tensor,
        *,
        ir_slot_dropout: float = 0.0,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        dtype = (
            torch.get_autocast_dtype("cuda")
            if (static_sem.is_cuda and torch.is_autocast_enabled("cuda"))
            else self.w_out.weight.dtype
        )
        v = self.v_act
        active = self.ir_row_active.to(dtype=dtype).unsqueeze(-1)  # [V, 1]

        op_trig_e = self.trig_emb(self.ir_op_trig).to(dtype)
        op_id_e = self.op_emb(self.ir_op_id).to(dtype)
        op_elem_e = self.elem_emb(self.ir_op_elem).to(dtype)
        num_e = self.num_proj(self._fourier_encode_nums(self.ir_op_nums).to(dtype))
        q_e = self.qmask_proj(self.ir_op_qmask_bits.to(dtype))
        f_e = self.fmask_proj(self.ir_op_fmask_bits.to(dtype))

        op_cat = torch.cat((op_trig_e, op_id_e, op_elem_e, num_e, q_e, f_e), dim=-1)
        op_h = F.silu(_rms_norm(self.op_mlp_fc1(op_cat)))
        op_h = self.op_mlp_fc2(op_h)  # [V, K_ops, d_ir]

        op_valid = self.ir_op_id > 0  # [V, K_ops]
        if self.training and ir_slot_dropout > 0.0:
            rand = torch.rand(op_valid.shape, device=op_valid.device, dtype=torch.float32)
            # Force-keep the argmax-rand valid slot per row so non-empty rows stay non-empty.
            masked_rand = torch.where(op_valid, rand, torch.full_like(rand, -1.0))
            force_keep = torch.zeros_like(op_valid)
            force_keep.scatter_(1, masked_rand.argmax(dim=1, keepdim=True), True)
            op_valid = op_valid & ((rand >= ir_slot_dropout) | force_keep)

        has_any_op = op_valid.any(dim=1, keepdim=True).to(dtype)  # [V, 1]
        scores = self.pool_score(op_h).float()  # [V, K_ops, 4]
        scores = scores.masked_fill(~op_valid.unsqueeze(-1), -1e9)
        weights = F.softmax(scores, dim=1).to(dtype) * op_valid.unsqueeze(-1).to(dtype)
        pooled = torch.einsum("vkh,vkd->vhd", weights, op_h).reshape(v, 4 * self.d_ir)
        h_ops = self.pool_proj(pooled) * has_any_op

        sem_act = static_sem[:v].to(dtype=dtype, device=h_ops.device)
        h = active * _rms_norm(h_ops + self.sem_in_proj(sem_act))

        # 2-hop synchronous residual gated typed-GNN
        nbr_vid = self.ir_nbr_vid
        nbr_valid = (nbr_vid > 0).to(dtype=dtype).unsqueeze(-1)  # [V, K_nbr, 1]
        nbr_denom = nbr_valid.sum(dim=1).clamp_min(1.0)  # [V, 1]
        rel_e = self.rel_emb(self.ir_nbr_rel).to(dtype)  # [V, K_nbr, 32]
        alpha = self.hop_alpha

        for hop in range(2):
            h_nbr = F.embedding(nbr_vid, h)  # [V, K_nbr, d_ir]
            h_self = h.unsqueeze(1).expand(-1, self.k_nbr, -1)
            msg = self.edge_msg[hop](torch.cat((h_nbr, rel_e), dim=-1))
            gate = torch.sigmoid(self.edge_gate[hop](torch.cat((h_self, h_nbr, rel_e), dim=-1)))
            agg = (msg * gate * nbr_valid).sum(dim=1) / nbr_denom
            h = active * _rms_norm(h + alpha * agg)
            r = F.relu(self.hop_ffn_fc1[hop](h))
            ff = self.hop_ffn_fc2[hop](r * r)
            h = active * _rms_norm(h + alpha * ff)

        e_act = active * _rms_norm(self.w_skip(sem_act) + self.w_out(h))
        if v < self.vocab_size:
            pad = e_act.new_zeros((self.vocab_size - v, self.d_out))
            e_full = torch.cat((e_act, pad), dim=0)
        else:
            e_full = e_act[: self.vocab_size]
        if return_hidden:
            return e_full, h
        return e_full

    def compute_aux_loss(
        self,
        h_ir: torch.Tensor,
        static_sem: torch.Tensor,
        bus_prod: torch.Tensor,
        bus_cons: torch.Tensor,
    ) -> torch.Tensor:
        """Uniform `1 / V_act` MSE aux loss reading strictly from `h_ir` (no `w_skip` shortcut)."""
        v = self.v_act
        active = self.ir_row_active.float()
        w = active / active.sum().clamp_min(1.0)
        target_bus = torch.cat((bus_prod[:v], bus_cons[:v]), dim=-1).float()
        target_sem = static_sem[:v].float()
        h_in = h_ir.to(dtype=self.aux_bus_head.weight.dtype)
        pred_bus = self.aux_bus_head(h_in).float()
        pred_sem = self.aux_sem_head(h_in).float()
        loss_bus = ((pred_bus - target_bus).square().mean(dim=-1) * w).sum()
        loss_sem = ((pred_sem - target_sem).square().mean(dim=-1) * w).sum()
        return 0.5 * (loss_bus + loss_sem)


def export_gts_encoder_sidecar(encoder: GtsIrNet, path: str | Path) -> None:
    """Atomically export `GtsIrNet` weights + `ir_row_hash[v_act]` sidecar for Day-0 rebaking."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tensors: dict[str, torch.Tensor] = {
        k: v.detach().to(device="cpu", dtype=torch.float32).contiguous()
        for k, v in encoder.state_dict().items()
    }
    tensors["ir_row_hash_i32"] = u64_hashes_to_i32_pairs(encoder.ir_row_hash)
    metadata = {
        "arch": "gts-ir-net-v1",
        "d_ir": str(encoder.d_ir),
        "d_out": str(encoder.d_out),
        "v_act": str(encoder.v_act),
        "vocab_active_len": str(encoder.vocab_active_len),
        "gts_ir_schema_hash": f"{encoder.gts_ir_schema_hash:#018x}",
        "vocab_prefix_hash": f"{encoder.vocab_prefix_hash:#018x}",
        "vocab_hash": f"{encoder.vocab_hash:#018x}",
    }
    st_save_file(tensors, str(tmp), metadata=metadata)
    os.replace(tmp, p)


def load_gts_encoder_sidecar(
    path: str | Path,
    device: str | torch.device = "cpu",
    ir_data: GtsIrData | None = None,
) -> tuple[GtsIrNet, tuple[int, ...], dict[str, str]]:
    """Load `GtsIrNet` sidecar weights, stored `ir_row_hash`, and metadata."""
    p = Path(path)
    with safe_open(str(p), framework="pt", device=str(device)) as f:
        meta = f.metadata() or {}
        d_ir = int(meta["d_ir"])
        d_out = int(meta["d_out"])
        state: dict[str, torch.Tensor] = {}
        hash_pairs: torch.Tensor | None = None
        for k in f.keys():  # noqa: SIM118
            if k == "ir_row_hash_i32":
                hash_pairs = f.get_tensor(k)
            else:
                state[k] = f.get_tensor(k)
    if hash_pairs is None:
        raise ValueError(f"GTS encoder sidecar {p} missing `ir_row_hash_i32`")
    encoder = GtsIrNet(ir_data=ir_data, d_ir=d_ir, d_out=d_out).to(device)
    encoder.load_state_dict(state, strict=True)
    return encoder, i32_pairs_to_u64_hashes(hash_pairs), meta


__all__ = [
    "ELEM_TAG_CAP",
    "GTS_IR_HEADER_BYTES",
    "GTS_IR_MAGIC",
    "GTS_IR_VERSION",
    "OP_CAP",
    "REL_CAP",
    "TRIG_CAP",
    "GtsIrData",
    "GtsIrNet",
    "export_gts_encoder_sidecar",
    "i32_pairs_to_u64_hashes",
    "load_embedded_gts_ir",
    "load_gts_encoder_sidecar",
    "load_gts_ir_file",
    "parse_gts_ir_binary",
    "u64_hashes_to_i32_pairs",
]
