# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""SlicedMuon optimizer: per-projection Newton-Schulz-5 orthogonalization for fused matrices.

Standard Muon orthogonalizes fused `qkv [3d, d]` or `cross_kv [2d, d]` weights as a single matrix,
coupling the singular spectra of Q, K, and V projections. `SlicedMuon` splits the momentum-adjusted
gradient along `dim=0` into `slice_dim0` equal chunks, runs quintic Newton-Schulz-5 independently
on each projection (scaled by `0.2 * sqrt(max(rows, cols))`, matching PyTorch's
`torch.optim.Muon(..., adjust_lr_fn="match_rms_adamw")`), and concatenates before applying
decoupled weight decay and the step update.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch

_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315

_EXCLUDED_NAME_SUBSTRS = (
    "emb",
    "embed",
    "norm",
    "bias",
    "vocab",
    "lm_head",
    # Qwen per-head attention gates (do NOT exclude bare "gate": SwiGLU `gate_up` stays in Muon!)
    "cross_gate",
    "self_gate",
    "ptr_ctx_gate",
    # Heterogeneous input projections
    "token_fc",
    "global_fc",
    "char_equip_fc",
    "deck_simple_fc",
    # Pointer / output heads
    "ptr_card_q",
    "ptr_my_char_k",
    "ptr_opp_char_k",
    "ptr_my_supp_k",
    "ptr_my_summ_k",
    "ptr_opp_summ_k",
    "ptr_select_q",
    "ptr_select_k",
    "ptr_switch",
    "ptr_skill",
    "ptr_hand_scalars",
    "ptr_mulligan",
    "head_meta",
    "belief_fc2",
    "critic_hl",
    "critic_win",
    "critic_opp_hand_",
    "pwin_fc",
    "aux_",
    # v9 GTS-Core non-SOAP modules (keep R0/Bus/Sheaf trunk matrices in SlicedSOAP)
    "gts_encoder.",
    "gts_sem.",
    "block_attnres.",
    "full_bus96.bus_gate",
    "full_bus96.bus_prio_proj",
    # v12 Probe 12.3 non-SOAP modules (match v9/v11 Arm B routing)
    "full_bus128.bus_gate",
    "full_bus128.bus_prio_proj",
    "my_pile_bag_fc",
    "opp_played_bag_fc",
    "ptr_sub_target_q",
    "deck_bus_gate",
    "deck_attn_gate",
    "deck_queries",
    "adt_mode_router",
    "adt_mod_fused",
    "belief_static_fc",
    "nrs_head",
    "r0_speed_head",
    "r0_first_ko_head",
    "r0_duel_oracle_head",
)


def _zeropower_via_newtonschulz5(
    g: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate `G -> U V^T` via quintic Newton-Schulz iteration (supports 2D `[R, C]` and 3D `[B, R, C]`).

    Runs in BF16 on CUDA for Tensor Core throughput and keeps FP32/FP64 on CPU
    (upcasting FP16/BF16 CPU tensors to FP32 for numerical safety).
    """
    if g.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tensor for Newton-Schulz-5, got shape {tuple(g.shape)}")
    orig_dtype = g.dtype
    if g.is_cuda:
        work_dtype = torch.bfloat16
    elif orig_dtype in (torch.float16, torch.bfloat16):
        work_dtype = torch.float32
    else:
        work_dtype = orig_dtype

    x = g.to(dtype=work_dtype)
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        a = x @ x.mT
        b = _NS_B * a + _NS_C * (a @ a)
        x = _NS_A * x + b @ x
    if transposed:
        x = x.mT
    return x.to(dtype=orig_dtype)


class SlicedMuon(torch.optim.Optimizer):
    """Self-contained Muon optimizer supporting per-projection `dim=0` slicing."""

    _step_supports_amp_scaling = True

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        nesterov: bool = True,
        ns_steps: int = 5,
        slice_dim0: int = 1,
        eps: float = 1e-7,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if ns_steps < 1:
            raise ValueError(f"Invalid ns_steps value: {ns_steps}")
        if slice_dim0 < 1:
            raise ValueError(f"Invalid slice_dim0 value: {slice_dim0}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps value: {eps}")

        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "slice_dim0": slice_dim0,
            "eps": eps,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None, found_inf: torch.Tensor | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        eff_found_inf = found_inf if found_inf is not None else getattr(self, "found_inf", None)
        eff_grad_scale = getattr(self, "grad_scale", None)
        skip_flags: dict[torch.device, torch.Tensor] = {}
        scale_cache: dict[torch.device, torch.Tensor] = {}

        def _get_skip(dev: torch.device) -> torch.Tensor | None:
            if eff_found_inf is None:
                return None
            sk = skip_flags.get(dev)
            if sk is None:
                if eff_found_inf.dtype == torch.bool:
                    sk = eff_found_inf.to(device=dev, non_blocking=True).reshape(1, 1)
                else:
                    sk = (eff_found_inf.to(device=dev, non_blocking=True) != 0).reshape(1, 1)
                skip_flags[dev] = sk
            return sk

        def _get_scale(dev: torch.device) -> torch.Tensor | None:
            if eff_grad_scale is None:
                return None
            sc = scale_cache.get(dev)
            if sc is None:
                sc = eff_grad_scale.to(device=dev, dtype=torch.float32, non_blocking=True)
                scale_cache[dev] = sc
            return sc

        for group in self.param_groups:
            lr: float = group["lr"]
            momentum: float = group["momentum"]
            weight_decay: float = group["weight_decay"]
            nesterov: bool = group["nesterov"]
            ns_steps: int = group["ns_steps"]
            slice_dim0: int = group["slice_dim0"]
            eps: float = group["eps"]

            # Group identical slice shapes within the param_group into batched 3D Newton-Schulz calls.
            buckets: dict[tuple[int, int, torch.dtype, torch.device], list[tuple[torch.nn.Parameter, int, torch.Tensor]]] = {}
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(
                        f"SlicedMuon only supports 2D weight matrices, got shape {tuple(p.shape)}"
                    )
                if grad.is_sparse:
                    raise RuntimeError("SlicedMuon does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    state["momentum_buffer"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )
                elif "step" not in state:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                elif state["step"].dtype != torch.float32 or state["step"].device != p.device:
                    state["step"] = state["step"].to(device=p.device, dtype=torch.float32)

                skip_p = _get_skip(p.device)
                scale_p = _get_scale(p.device)
                if skip_p is not None:
                    state["step"].add_((~skip_p.reshape(())).to(dtype=torch.float32))
                else:
                    state["step"].add_(1.0)

                g = grad
                if skip_p is not None:
                    # Zero out non-finite grads BEFORE momentum & NS-5 matmuls so `NaN * 0` never leaks.
                    g = torch.where(skip_p, torch.zeros_like(g), g)
                if scale_p is not None:
                    if skip_p is not None:
                        safe_scale = torch.where(
                            skip_p.reshape(()), torch.ones_like(scale_p), scale_p
                        )
                        g = torch.where(skip_p, g, g / safe_scale.to(dtype=g.dtype))
                    else:
                        g = g / scale_p.to(dtype=g.dtype)

                buf: torch.Tensor = state["momentum_buffer"]
                if skip_p is not None:
                    buf_new = torch.lerp(buf, g, 1.0 - momentum)
                    buf_eff = torch.where(skip_p, buf, buf_new)
                    buf.copy_(buf_eff)
                else:
                    buf.lerp_(g, 1.0 - momentum)
                    buf_eff = buf
                update = g.lerp(buf_eff, momentum) if nesterov else buf_eff

                n_slices = slice_dim0 if (slice_dim0 > 1 and p.shape[0] % slice_dim0 == 0) else 1
                sub_rows = p.shape[0] // n_slices
                sub_cols = p.shape[1]
                key = (sub_rows, sub_cols, update.dtype, update.device)
                buckets.setdefault(key, []).append((p, n_slices, update.view(n_slices, sub_rows, sub_cols)))

            for (sub_rows, sub_cols, _dt, dev), items in buckets.items():
                scale = 0.2 * math.sqrt(max(sub_rows, sub_cols))
                stacked = torch.cat([u for _, _, u in items], dim=0)  # [N_tot, R, C]
                ortho_all = _zeropower_via_newtonschulz5(stacked, steps=ns_steps, eps=eps) * scale
                skip_p = _get_skip(dev)
                offset = 0
                for p, n_slices, _ in items:
                    ortho = ortho_all[offset : offset + n_slices].reshape_as(p)
                    offset += n_slices
                    if skip_p is not None:
                        p_new = p.mul(1.0 - lr * weight_decay) if weight_decay != 0.0 else p
                        p_new = p_new.add(ortho.to(dtype=p.dtype), alpha=-lr)
                        p.copy_(torch.where(skip_p, p, p_new))
                    else:
                        if weight_decay != 0.0:
                            p.mul_(1.0 - lr * weight_decay)
                        p.add_(ortho.to(dtype=p.dtype), alpha=-lr)

        return loss


def classify_param_for_muon(
    name: str,
    p: torch.Tensor,
    *,
    include_qkv: bool = True,
) -> int:
    """Single SSOT classifier routing a parameter to AdamW vs Muon / SlicedMuon.

    Returns:
        0: AdamW (non-2D, `min(shape) < 32`, excluded name including Qwen gates
           `cross_gate`/`self_gate`/`ptr_ctx_gate`, or fused QKV/KV when `include_qkv=False`)
        1: Un-sliced Muon (`slice_dim0=1`; keeps SwiGLU `gate_up` in Muon)
        2: Sliced Muon for fused `cross_kv` / `kv` (`slice_dim0=2`, `rows == 2 * cols`)
        3: Sliced Muon for fused `qkv` (`slice_dim0=3`, `rows == 3 * cols`)
    """
    if p.ndim != 2:
        return 0
    rows, cols = p.shape
    if min(rows, cols) < 32:
        return 0
    lname = name.lower()
    if any(tok in lname for tok in _EXCLUDED_NAME_SUBSTRS):
        return 0
    if "qkv" in lname and rows == 3 * cols:
        return 3 if include_qkv else 0
    if "kv" in lname and rows == 2 * cols:
        return 2 if include_qkv else 0
    return 1


def build_sliced_muon_param_groups(
    model: torch.nn.Module,
    lr: float,
    momentum: float = 0.95,
    weight_decay: float = 0.0,
    adamw_lr: float | None = None,
    adamw_wd: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition `model.named_parameters()` into `(muon_param_groups, adamw_param_groups)`.

    Routing rules (for parameters with `requires_grad=True`):
    - Fused `qkv` 2D weights (`"qkv"` in name, `shape[0] == 3 * shape[1]`) -> `slice_dim0=3`.
    - Fused `cross_kv` / `kv` 2D weights (`"kv"` in name, `shape[0] == 2 * shape[1]`) -> `slice_dim0=2`.
    - Other trunk 2D hidden weights (`blocks.*.{cross_q,cross_o,o_proj,relu_fc1,relu_fc2,gate_up,down}`,
      `ptr_ctx_q`, `ptr_ctx_o`, `ctx_fc`, `actor_h3.*.{fc1,fc2}`, `critic_fc1`, `critic_h3.*.{fc1,fc2}`,
      `belief_fc1`), excluding embeddings, norms, biases, vocab/output heads, heterogeneous input
      projections (`token_fc`, `global_fc`, `char_equip_fc`), pointer/output heads, and tiny
      matrices with `min(shape) < 32` -> `slice_dim0=1`.
    - Everything else -> `AdamW` (with weight decay on 2D non-embedding matrices, 0.0 otherwise).
    """
    eff_adamw_lr = lr if adamw_lr is None else adamw_lr
    eff_adamw_wd = weight_decay if adamw_wd is None else adamw_wd

    slice3: list[torch.nn.Parameter] = []
    slice2: list[torch.nn.Parameter] = []
    slice1: list[torch.nn.Parameter] = []
    adamw_decay: list[torch.nn.Parameter] = []
    adamw_nodecay: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        cls = classify_param_for_muon(name, p, include_qkv=True)
        if cls == 3:
            slice3.append(p)
        elif cls == 2:
            slice2.append(p)
        elif cls == 1:
            slice1.append(p)
        else:
            lname = name.lower()
            if p.ndim >= 2 and "emb" not in lname and "norm" not in lname and "bias" not in lname:
                adamw_decay.append(p)
            else:
                adamw_nodecay.append(p)

    muon_groups: list[dict[str, Any]] = []
    for slice_dim0, params in ((3, slice3), (2, slice2), (1, slice1)):
        if params:
            muon_groups.append(
                {
                    "params": params,
                    "lr": lr,
                    "momentum": momentum,
                    "weight_decay": weight_decay,
                    "nesterov": True,
                    "ns_steps": 5,
                    "slice_dim0": slice_dim0,
                }
            )

    adamw_groups: list[dict[str, Any]] = []
    if adamw_decay:
        adamw_groups.append(
            {"params": adamw_decay, "lr": eff_adamw_lr, "weight_decay": eff_adamw_wd}
        )
    if adamw_nodecay:
        adamw_groups.append(
            {"params": adamw_nodecay, "lr": eff_adamw_lr, "weight_decay": 0.0}
        )

    return muon_groups, adamw_groups


def sliced_muon_coverage(
    model: torch.nn.Module,
    muon_param_groups: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize parameter count and fraction covered by `SlicedMuon` vs `AdamW`."""
    muon_slice_by_id: dict[int, int] = {}
    for grp in muon_param_groups:
        s = int(grp.get("slice_dim0", 1))
        for p in grp["params"]:
            muon_slice_by_id[id(p)] = s

    total_params = 0
    muon_params = 0
    slice_tensor_counts: dict[int, int] = {}
    slice_param_counts: dict[int, int] = {}

    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n = p.numel()
        total_params += n
        s = muon_slice_by_id.get(id(p))
        if s is not None:
            muon_params += n
            slice_tensor_counts[s] = slice_tensor_counts.get(s, 0) + 1
            slice_param_counts[s] = slice_param_counts.get(s, 0) + n

    return {
        "total_params": total_params,
        "muon_params": muon_params,
        "adamw_params": total_params - muon_params,
        "coverage_frac": (muon_params / total_params) if total_params > 0 else 0.0,
        "slice_tensor_counts": dict(sorted(slice_tensor_counts.items())),
        "slice_param_counts": dict(sorted(slice_param_counts.items())),
    }
