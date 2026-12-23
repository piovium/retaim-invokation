# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""SlicedSOAP optimizer (Tier B1): Per-projection Shampoo eigenbasis + AdamW in eigenbasis.

Implements SOAP (Vyas et al., 2024) with `slice_dim0` support so fused projections
(`qkv [3d, d]`, `cross_kv [2d, d]`, `gate_up [2*h, d]`) maintain decoupled Kronecker
preconditioners `(L_s, R_s)` and orthogonal eigenbases `(Q_L,s, Q_R,s)` per logical matrix.

For each logical 2D slice `W_s in R^{r x c}`:
  1. Update Kronecker statistics:
       L_s <- beta2_s * L_s + (1 - beta2_s) * (G_s @ G_s^T)
       R_s <- beta2_s * R_s + (1 - beta2_s) * (G_s^T @ G_s)
  2. Every `precondition_frequency` steps (and on step 1), update `(Q_L, Q_R)` via
     exact symmetric eigendecomposition (`torch.linalg.eigh` in FP32, damped with `1e-6 I`)
     or fast single-step orthogonal iteration (`QR(L @ Q_L)` when `use_qr=True`) — preserving
     per-slice eigenbasis alignment and avoiding `exp_avg_sq` basis shocks.
  3. Project momentum `m_s` and gradient `g_s` into the eigenbasis:
       g_rot = Q_L^T @ g_s @ Q_R
       m_rot = Q_L^T @ m_s @ Q_R
     Update AdamW second moment `v_rot` in the rotated basis, compute `u_rot = m_rot / (sqrt(v_rot) + eps)`,
     and project back `u = Q_L @ u_rot @ Q_R^T` with bias correction and decoupled weight decay.

100% pure-tensor state (compatible with `save_optimizer_safetensors` zero-pickle persistence).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch


def _refresh_eigenbasis(
    stat: torch.Tensor,
    prev_q: torch.Tensor,
    *,
    use_qr: bool,
    damping: float = 1e-6,
) -> torch.Tensor:
    """Refresh orthogonal basis `Q [S, D, D]` for symmetric PSD matrix `stat [S, D, D]`."""
    s_cnt, d, _ = stat.shape
    eye = torch.eye(d, device=stat.device, dtype=torch.float32).unsqueeze(0).expand(s_cnt, d, d)
    mat = stat.float() + damping * eye
    if use_qr:
        # 1-step subspace iteration (SOAP paper Algorithm 1): sorts columns by Rayleigh quotient
        # while keeping Q smoothly aligned with `prev_q` so `v_rot` stays well-calibrated.
        y = mat @ prev_q.float()
        q_new, _ = torch.linalg.qr(y)
        # Preserve column signs relative to prev_q for smooth `v_rot` continuity
        dots = (q_new * prev_q.float()).sum(dim=-2, keepdim=True)
        signs = torch.where(dots >= 0.0, torch.ones_like(dots), -torch.ones_like(dots))
        return (q_new * signs).to(dtype=prev_q.dtype)
    # Exact symmetric eigendecomposition (sorted descending so largest curvature directions come first)
    _evals, evecs = torch.linalg.eigh(mat)
    evecs = torch.flip(evecs, dims=(-1,))
    return evecs.to(dtype=prev_q.dtype)


class SlicedSOAP(torch.optim.Optimizer):
    """Per-slice SOAP optimizer (Shampoo eigenbasis + AdamW in eigenbasis) for 2D matrices."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        precondition_frequency: int = 10,
        max_precond_dim: int = 2048,
        slice_dim0: int = 1,
        use_qr_refresh: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if not (0.0 <= shampoo_beta < 1.0):
            raise ValueError(f"Invalid shampoo_beta: {shampoo_beta}")
        if precondition_frequency < 1:
            raise ValueError(f"Invalid precondition_frequency: {precondition_frequency}")
        if slice_dim0 < 1:
            raise ValueError(f"Invalid slice_dim0: {slice_dim0}")

        defaults = {
            "lr": lr,
            "betas": betas,
            "shampoo_beta": shampoo_beta,
            "eps": eps,
            "weight_decay": weight_decay,
            "precondition_frequency": precondition_frequency,
            "max_precond_dim": max_precond_dim,
            "slice_dim0": slice_dim0,
            "use_qr_refresh": use_qr_refresh,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            shampoo_beta: float = group["shampoo_beta"]
            eps: float = group["eps"]
            weight_decay: float = group["weight_decay"]
            freq: int = group["precondition_frequency"]
            max_dim: int = group["max_precond_dim"]
            slice_dim0: int = group["slice_dim0"]
            use_qr: bool = group["use_qr_refresh"]

            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(f"SlicedSOAP expects 2D matrices, got shape {tuple(p.shape)}")
                if grad.is_sparse:
                    raise RuntimeError("SlicedSOAP does not support sparse gradients")

                n_slices = slice_dim0 if (slice_dim0 > 1 and p.shape[0] % slice_dim0 == 0) else 1
                rows = p.shape[0] // n_slices
                cols = p.shape[1]
                precond_l = rows <= max_dim
                precond_r = cols <= max_dim

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.int64, device="cpu")
                    state["exp_avg"] = torch.zeros((n_slices, rows, cols), dtype=torch.float32, device=p.device)
                    state["exp_avg_sq"] = torch.zeros((n_slices, rows, cols), dtype=torch.float32, device=p.device)
                    if precond_l:
                        state["L"] = torch.zeros((n_slices, rows, rows), dtype=torch.float32, device=p.device)
                        state["QL"] = (
                            torch.eye(rows, dtype=torch.float32, device=p.device)
                            .unsqueeze(0)
                            .expand(n_slices, rows, rows)
                            .clone()
                        )
                    if precond_r:
                        state["R"] = torch.zeros((n_slices, cols, cols), dtype=torch.float32, device=p.device)
                        state["QR"] = (
                            torch.eye(cols, dtype=torch.float32, device=p.device)
                            .unsqueeze(0)
                            .expand(n_slices, cols, cols)
                            .clone()
                        )

                state["step"] += 1
                step_num = int(state["step"].item())

                g = grad.float().view(n_slices, rows, cols)
                m = state["exp_avg"]
                v = state["exp_avg_sq"]

                # 1. Update Kronecker statistics in FP32
                if precond_l:
                    gg_t = g @ g.mT  # [S, R, R]
                    state["L"].lerp_(gg_t, 1.0 - shampoo_beta)
                if precond_r:
                    gt_g = g.mT @ g  # [S, C, C]
                    state["R"].lerp_(gt_g, 1.0 - shampoo_beta)

                # 2. Refresh eigenbasis periodically (exact eigh on step 1, QR/eigh on schedule)
                if step_num == 1 or (step_num % freq == 0):
                    qr_now = use_qr and (step_num > 1)
                    if precond_l:
                        state["QL"] = _refresh_eigenbasis(state["L"], state["QL"], use_qr=qr_now)
                    if precond_r:
                        state["QR"] = _refresh_eigenbasis(state["R"], state["QR"], use_qr=qr_now)

                # 3. Update first moment in original basis; rotate both m & g into eigenbasis
                m.lerp_(g, 1.0 - beta1)
                g_rot = g
                m_rot = m
                if precond_l:
                    ql_t = state["QL"].mT
                    g_rot = ql_t @ g_rot
                    m_rot = ql_t @ m_rot
                if precond_r:
                    qr = state["QR"]
                    g_rot = g_rot @ qr
                    m_rot = m_rot @ qr

                # 4. AdamW second moment & step in rotated eigenbasis
                v.lerp_(g_rot.square(), 1.0 - beta2)
                bc1 = 1.0 - (beta1**step_num)
                bc2 = 1.0 - (beta2**step_num)
                u_rot = (m_rot / bc1) / ((v / bc2).sqrt() + eps)

                # 5. Rotate update back to parameter basis & apply decoupled weight decay
                u = u_rot
                if precond_l:
                    u = state["QL"] @ u
                if precond_r:
                    u = u @ state["QR"].mT

                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)
                p.add_(u.reshape_as(p).to(dtype=p.dtype), alpha=-lr)

        return loss
