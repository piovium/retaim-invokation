# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Two-Level Batched 3D `SlicedSOAP` optimizer (Tier B1 / v9).

Per-projection Shampoo eigenbasis + AdamW in eigenbasis with `slice_dim0` support so fused
projections (`qkv [3d, d]`, `cross_kv [2d, d]`, `gate_up [2h, d]`) maintain decoupled Kronecker
preconditioners `(L_s, R_s)` and orthogonal eigenbases `(Q_L,s, Q_R,s)` per logical matrix.

Level-1 shape batching stacks all slices sharing `(group_idx, device, rows, cols, precond_l, precond_r)`
for a single batched `bmm` / `lerp_` / rotated-basis update per bucket.
Level-2 square-`D` batching gathers all `L` / `R` eigenbasis refreshes across ALL buckets sharing
`(device, D, qr_now)` into a single batched `qr` / `eigh` call per `(D, qr_now)`.

100% pure-tensor per-parameter `self.state[p]` layout (bit-compatible with
`save_optimizer_safetensors` / `load_optimizer_safetensors`).
"""

from __future__ import annotations

from collections import defaultdict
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
        y = mat @ prev_q.float()
        q_new, _ = torch.linalg.qr(y)
        dots = (q_new * prev_q.float()).sum(dim=-2, keepdim=True)
        signs = torch.where(dots >= 0.0, torch.ones_like(dots), -torch.ones_like(dots))
        return (q_new * signs).to(dtype=prev_q.dtype)
    _evals, evecs = torch.linalg.eigh(mat)
    evecs = torch.flip(evecs, dims=(-1,))
    return evecs.to(dtype=prev_q.dtype)


class SlicedSOAP(torch.optim.Optimizer):
    """Two-level batched 3D per-slice SOAP optimizer for 2D matrices."""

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

        # Level-1 buckets: `(group_idx, device, rows, cols, precond_l, precond_r)` -> list of entries
        shape_buckets: dict[tuple[Any, ...], list[tuple[torch.nn.Parameter, dict[str, Any], int, int]]] = (
            defaultdict(list)
        )
        # Level-2 square-D refresh queues: `(device, D, qr_now)` -> list of `(stat, prev_q, target_state, key)`
        refresh_queues: dict[tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor, dict[str, Any], str]]] = (
            defaultdict(list)
        )
        # Cache stacked Kronecker tensors per shape bucket to avoid re-stacking in Phase 3
        bucket_data: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}

        # Phase 1: Init missing states, increment step, group into Level-1 buckets
        for group_idx, group in enumerate(self.param_groups):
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
                    state["exp_avg"] = torch.zeros(
                        (n_slices, rows, cols), dtype=torch.float32, device=p.device
                    )
                    state["exp_avg_sq"] = torch.zeros(
                        (n_slices, rows, cols), dtype=torch.float32, device=p.device
                    )
                    if precond_l:
                        state["L"] = torch.zeros(
                            (n_slices, rows, rows), dtype=torch.float32, device=p.device
                        )
                        state["QL"] = (
                            torch.eye(rows, dtype=torch.float32, device=p.device)
                            .unsqueeze(0)
                            .expand(n_slices, rows, rows)
                            .clone()
                        )
                    if precond_r:
                        state["R"] = torch.zeros(
                            (n_slices, cols, cols), dtype=torch.float32, device=p.device
                        )
                        state["QR"] = (
                            torch.eye(cols, dtype=torch.float32, device=p.device)
                            .unsqueeze(0)
                            .expand(n_slices, cols, cols)
                            .clone()
                        )

                state["step"] += 1
                step_num = int(state["step"].item())
                bkey = (group_idx, p.device, rows, cols, precond_l, precond_r)
                shape_buckets[bkey].append((p, state, n_slices, step_num))

                if step_num == 1 or (step_num % freq == 0):
                    qr_now = use_qr and (step_num > 1)
                    if precond_l:
                        refresh_queues[(p.device, rows, qr_now)].append(
                            (state["L"], state["QL"], state, "QL")
                        )
                    if precond_r:
                        refresh_queues[(p.device, cols, qr_now)].append(
                            (state["R"], state["QR"], state, "QR")
                        )

        # Phase 1b: Level-1 batched Kronecker EMA updates per shape bucket
        for bkey, entries in shape_buckets.items():
            group_idx, _dev, rows, cols, precond_l, precond_r = bkey
            shampoo_beta: float = self.param_groups[group_idx]["shampoo_beta"]
            g_cat = torch.cat([p.grad.float().view(ns, rows, cols) for p, _, ns, _ in entries], dim=0)
            m_cat = torch.cat([st["exp_avg"] for _, st, _, _ in entries], dim=0)
            v_cat = torch.cat([st["exp_avg_sq"] for _, st, _, _ in entries], dim=0)

            l_cat: torch.Tensor | None = None
            r_cat: torch.Tensor | None = None
            if precond_l:
                l_cat = torch.cat([st["L"] for _, st, _, _ in entries], dim=0)
                l_cat.lerp_(torch.bmm(g_cat, g_cat.mT), 1.0 - shampoo_beta)
                off = 0
                for _, st, ns, _ in entries:
                    st["L"].copy_(l_cat[off : off + ns])
                    off += ns
            if precond_r:
                r_cat = torch.cat([st["R"] for _, st, _, _ in entries], dim=0)
                r_cat.lerp_(torch.bmm(g_cat.mT, g_cat), 1.0 - shampoo_beta)
                off = 0
                for _, st, ns, _ in entries:
                    st["R"].copy_(r_cat[off : off + ns])
                    off += ns
            bucket_data[bkey] = (g_cat, m_cat, v_cat, l_cat, r_cat)

        # Phase 2: Level-2 square-D batched eigenbasis refresh across ALL buckets
        for (_dev, _dim_d, qr_now), items in refresh_queues.items():
            stat_cat = torch.cat([s for s, _, _, _ in items], dim=0)
            q_cat = torch.cat([q for _, q, _, _ in items], dim=0)
            q_new_cat = _refresh_eigenbasis(stat_cat, q_cat, use_qr=qr_now)
            off = 0
            for _s, q_prev, st, key in items:
                ns = q_prev.shape[0]
                st[key].copy_(q_new_cat[off : off + ns])
                off += ns

        # Phase 3: Level-1 batched eigenbasis rotation, AdamW step, and scatter back
        for bkey, entries in shape_buckets.items():
            group_idx, _dev, _rows, _cols, precond_l, precond_r = bkey
            group = self.param_groups[group_idx]
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            eps: float = group["eps"]
            weight_decay: float = group["weight_decay"]

            g_cat, m_cat, v_cat, _, _ = bucket_data[bkey]
            m_cat.lerp_(g_cat, 1.0 - beta1)
            g_rot = g_cat
            m_rot = m_cat

            ql_cat: torch.Tensor | None = None
            qr_cat: torch.Tensor | None = None
            if precond_l:
                ql_cat = torch.cat([st["QL"] for _, st, _, _ in entries], dim=0)
                ql_t = ql_cat.mT
                g_rot = torch.bmm(ql_t, g_rot)
                m_rot = torch.bmm(ql_t, m_rot)
            if precond_r:
                qr_cat = torch.cat([st["QR"] for _, st, _, _ in entries], dim=0)
                g_rot = torch.bmm(g_rot, qr_cat)
                m_rot = torch.bmm(m_rot, qr_cat)

            v_cat.lerp_(g_rot.square(), 1.0 - beta2)

            # Bias correction per entry (supports mixed step counts after resume)
            first_step = entries[0][3]
            if all(step_num == first_step for _, _, _, step_num in entries):
                bc1 = 1.0 - (beta1**first_step)
                bc2 = 1.0 - (beta2**first_step)
                u_rot = (m_rot / bc1) / ((v_cat / bc2).sqrt() + eps)
            else:
                u_parts = []
                off = 0
                for _, _, ns, step_num in entries:
                    bc1 = 1.0 - (beta1**step_num)
                    bc2 = 1.0 - (beta2**step_num)
                    u_parts.append(
                        (m_rot[off : off + ns] / bc1)
                        / ((v_cat[off : off + ns] / bc2).sqrt() + eps)
                    )
                    off += ns
                u_rot = torch.cat(u_parts, dim=0)

            u_cat = u_rot
            if ql_cat is not None:
                u_cat = torch.bmm(ql_cat, u_cat)
            if qr_cat is not None:
                u_cat = torch.bmm(u_cat, qr_cat.mT)

            off = 0
            for p, st, ns, _ in entries:
                st["exp_avg"].copy_(m_cat[off : off + ns])
                st["exp_avg_sq"].copy_(v_cat[off : off + ns])
                u_slice = u_cat[off : off + ns]
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)
                p.add_(u_slice.reshape_as(p).to(dtype=p.dtype), alpha=-lr)
                off += ns

        return loss
