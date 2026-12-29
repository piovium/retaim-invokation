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

    _step_supports_amp_scaling = True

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
        self._cadence_steps: dict[int, int] = {}
        self._slabs: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _ensure_bucket_slab(
        self,
        bkey: tuple[Any, ...],
        entries: list[tuple[torch.nn.Parameter, dict[str, Any], int]],
    ) -> dict[str, Any]:
        """Ensure a persistent contiguous 3D slab exists for `bkey` and bind views in `self.state[p]`."""
        _group_idx, dev, rows, cols, precond_l, precond_r = bkey
        sig = tuple(id(p) for p, _, _ in entries)
        slab = self._slabs.get(bkey)
        reset_cadence = False
        if slab is not None and slab["sig"] == sig:
            bound_ptrs = tuple(st["exp_avg"].data_ptr() for _, st, _ in entries)
            step_ptrs = tuple(st["step"].data_ptr() for _, st, _ in entries)
            if bound_ptrs == slab["bound_ptrs"] and step_ptrs == slab["step_ptrs"]:
                return slab
            if step_ptrs != slab["step_ptrs"]:
                reset_cadence = True

        total_slices = sum(ns for _, _, ns in entries)
        n_entries = len(entries)
        m_slab = torch.empty((total_slices, rows, cols), dtype=torch.float32, device=dev)
        v_slab = torch.empty((total_slices, rows, cols), dtype=torch.float32, device=dev)
        step_slab = torch.empty((n_entries,), dtype=torch.float32, device=dev)
        l_slab = (
            torch.empty((total_slices, rows, rows), dtype=torch.float32, device=dev)
            if precond_l
            else None
        )
        ql_slab = (
            torch.empty((total_slices, rows, rows), dtype=torch.float32, device=dev)
            if precond_l
            else None
        )
        r_slab = (
            torch.empty((total_slices, cols, cols), dtype=torch.float32, device=dev)
            if precond_r
            else None
        )
        qr_slab = (
            torch.empty((total_slices, cols, cols), dtype=torch.float32, device=dev)
            if precond_r
            else None
        )

        slice_to_param: list[int] = []
        off = 0
        for idx, (p, st, ns) in enumerate(entries):
            m_slab[off : off + ns].copy_(st["exp_avg"].to(device=dev, dtype=torch.float32))
            v_slab[off : off + ns].copy_(st["exp_avg_sq"].to(device=dev, dtype=torch.float32))
            st["exp_avg"] = m_slab[off : off + ns]
            st["exp_avg_sq"] = v_slab[off : off + ns]
            step_slab[idx].copy_(st["step"].to(device=dev, dtype=torch.float32))
            st["step"] = step_slab[idx]
            if reset_cadence:
                self._cadence_steps[id(p)] = int(st["step"].item())
            if l_slab is not None and ql_slab is not None:
                l_slab[off : off + ns].copy_(st["L"].to(device=dev, dtype=torch.float32))
                ql_slab[off : off + ns].copy_(st["QL"].to(device=dev, dtype=torch.float32))
                st["L"] = l_slab[off : off + ns]
                st["QL"] = ql_slab[off : off + ns]
            if r_slab is not None and qr_slab is not None:
                r_slab[off : off + ns].copy_(st["R"].to(device=dev, dtype=torch.float32))
                qr_slab[off : off + ns].copy_(st["QR"].to(device=dev, dtype=torch.float32))
                st["R"] = r_slab[off : off + ns]
                st["QR"] = qr_slab[off : off + ns]
            slice_to_param.extend([idx] * ns)
            off += ns

        slab = {
            "sig": sig,
            "bound_ptrs": tuple(st["exp_avg"].data_ptr() for _, st, _ in entries),
            "step_ptrs": tuple(st["step"].data_ptr() for _, st, _ in entries),
            "exp_avg": m_slab,
            "exp_avg_sq": v_slab,
            "step": step_slab,
            "L": l_slab,
            "QL": ql_slab,
            "R": r_slab,
            "QR": qr_slab,
            "slice_to_param": torch.tensor(slice_to_param, dtype=torch.long, device=dev),
        }
        self._slabs[bkey] = slab
        return slab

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
                    sk = eff_found_inf.to(device=dev, non_blocking=True).reshape(1, 1, 1)
                else:
                    sk = (eff_found_inf.to(device=dev, non_blocking=True) != 0).reshape(1, 1, 1)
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

        # Level-1 buckets: `(group_idx, device, rows, cols, precond_l, precond_r)` -> list of entries
        shape_buckets: dict[tuple[Any, ...], list[tuple[torch.nn.Parameter, dict[str, Any], int]]] = (
            defaultdict(list)
        )
        # Per-bucket refresh decision cache to enable whole-slab Level-2 batching
        bucket_refresh_meta: dict[tuple[Any, ...], list[tuple[bool, bool, int, int]]] = defaultdict(list)
        # Level-2 square-D refresh queues: `(device, D, qr_now)` -> list of `(stat_view, q_view)`
        refresh_queues: dict[tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor]]] = (
            defaultdict(list)
        )
        bucket_grads: dict[tuple[Any, ...], torch.Tensor] = {}
        bucket_slabs: dict[tuple[Any, ...], dict[str, Any]] = {}

        # Phase 1: Init missing states, update cadence, group into Level-1 buckets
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

                pid = id(p)
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    self._cadence_steps[pid] = 0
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
                else:
                    if state["step"].dtype != torch.float32 or state["step"].device != p.device:
                        state["step"] = state["step"].to(device=p.device, dtype=torch.float32)
                    if pid not in self._cadence_steps:
                        # One-time cadence init after checkpoint resume (never runs per-step).
                        self._cadence_steps[pid] = int(state["step"].item())

                cadence = self._cadence_steps[pid] + 1
                self._cadence_steps[pid] = cadence

                bkey = (group_idx, p.device, rows, cols, precond_l, precond_r)
                shape_buckets[bkey].append((p, state, n_slices))

                # Under device-side `found_inf`, run exact `eigh` during the first 5 calls
                # so the first non-skipped step is guaranteed exact `eigh` init even if step 1
                # (or consecutive early steps before abort) were skipped with zero `.item()` sync.
                if eff_found_inf is not None and cadence <= 5:
                    do_refresh = True
                    qr_now = False
                elif cadence == 1 or (cadence % freq == 0):
                    do_refresh = True
                    qr_now = use_qr and (cadence > 1)
                else:
                    do_refresh = False
                    qr_now = False

                prev_off = (
                    sum(m[2] for m in bucket_refresh_meta[bkey]) if bkey in bucket_refresh_meta else 0
                )
                bucket_refresh_meta[bkey].append((do_refresh, qr_now, n_slices, prev_off))

        # Phase 1b: Ensure persistent 3D slabs, update steps & Kronecker EMA in-place
        for bkey, entries in shape_buckets.items():
            group_idx, dev, rows, cols, precond_l, precond_r = bkey
            shampoo_beta: float = self.param_groups[group_idx]["shampoo_beta"]
            skip_b = _get_skip(dev)
            scale_b = _get_scale(dev)
            slab = self._ensure_bucket_slab(bkey, entries)
            bucket_slabs[bkey] = slab

            step_slab: torch.Tensor = slab["step"]
            if skip_b is not None:
                inc = (~skip_b.reshape(())).to(dtype=torch.float32)
                step_slab.add_(inc)
            else:
                step_slab.add_(1.0)

            g_cat = torch.cat([p.grad.float().view(ns, rows, cols) for p, _, ns in entries], dim=0)
            if skip_b is not None:
                # Zero out gradients on non-finite step BEFORE any matmul/QR/eigh so
                # `NaN * 0` never leaks into Kronecker factors or triggers cusolver errors.
                g_cat = torch.where(skip_b, torch.zeros_like(g_cat), g_cat)
            if scale_b is not None:
                if skip_b is not None:
                    safe_scale = torch.where(skip_b.reshape(()), torch.ones_like(scale_b), scale_b)
                    g_cat = torch.where(skip_b, g_cat, g_cat / safe_scale)
                else:
                    g_cat = g_cat / scale_b
            bucket_grads[bkey] = g_cat

            l_slab: torch.Tensor | None = slab["L"]
            ql_slab: torch.Tensor | None = slab["QL"]
            r_slab: torch.Tensor | None = slab["R"]
            qr_slab: torch.Tensor | None = slab["QR"]
            if precond_l and l_slab is not None:
                if skip_b is not None:
                    l_new = torch.lerp(l_slab, torch.bmm(g_cat, g_cat.mT), 1.0 - shampoo_beta)
                    l_slab.copy_(torch.where(skip_b, l_slab, l_new))
                else:
                    l_slab.lerp_(torch.bmm(g_cat, g_cat.mT), 1.0 - shampoo_beta)
            if precond_r and r_slab is not None:
                if skip_b is not None:
                    r_new = torch.lerp(r_slab, torch.bmm(g_cat.mT, g_cat), 1.0 - shampoo_beta)
                    r_slab.copy_(torch.where(skip_b, r_slab, r_new))
                else:
                    r_slab.lerp_(torch.bmm(g_cat.mT, g_cat), 1.0 - shampoo_beta)

            rmeta = bucket_refresh_meta[bkey]
            all_same = all(r[0] == rmeta[0][0] and r[1] == rmeta[0][1] for r in rmeta)
            if all_same:
                do_r, qr_r, _, _ = rmeta[0]
                if do_r:
                    if precond_l and l_slab is not None and ql_slab is not None:
                        refresh_queues[(dev, rows, qr_r)].append((l_slab, ql_slab))
                    if precond_r and r_slab is not None and qr_slab is not None:
                        refresh_queues[(dev, cols, qr_r)].append((r_slab, qr_slab))
            else:
                for do_r, qr_r, ns, off in rmeta:
                    if do_r:
                        if precond_l and l_slab is not None and ql_slab is not None:
                            refresh_queues[(dev, rows, qr_r)].append(
                                (l_slab[off : off + ns], ql_slab[off : off + ns])
                            )
                        if precond_r and r_slab is not None and qr_slab is not None:
                            refresh_queues[(dev, cols, qr_r)].append(
                                (r_slab[off : off + ns], qr_slab[off : off + ns])
                            )

        # Phase 2: Level-2 square-D batched eigenbasis refresh across ALL buckets
        for (dev, _dim_d, qr_now), items in refresh_queues.items():
            skip_b = _get_skip(dev)
            if len(items) == 1:
                stat_s, q_s = items[0]
                q_new = _refresh_eigenbasis(stat_s, q_s, use_qr=qr_now)
                if skip_b is not None:
                    q_s.copy_(torch.where(skip_b, q_s, q_new))
                else:
                    q_s.copy_(q_new)
            else:
                stat_cat = torch.cat([s for s, _ in items], dim=0)
                q_cat = torch.cat([q for _, q in items], dim=0)
                q_new_cat = _refresh_eigenbasis(stat_cat, q_cat, use_qr=qr_now)
                if skip_b is not None:
                    q_new_cat = torch.where(skip_b, q_cat, q_new_cat)
                off = 0
                for _s, q_view in items:
                    ns = q_view.shape[0]
                    q_view.copy_(q_new_cat[off : off + ns])
                    off += ns

        # Phase 3: Level-1 batched eigenbasis rotation, AdamW step on persistent slabs, weight update
        for bkey, entries in shape_buckets.items():
            group_idx, dev, _rows, _cols, precond_l, precond_r = bkey
            group = self.param_groups[group_idx]
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            eps: float = group["eps"]
            weight_decay: float = group["weight_decay"]
            skip_b = _get_skip(dev)

            slab = bucket_slabs[bkey]
            g_cat = bucket_grads[bkey]
            m_slab: torch.Tensor = slab["exp_avg"]
            v_slab: torch.Tensor = slab["exp_avg_sq"]
            ql_slab: torch.Tensor | None = slab["QL"]
            qr_slab: torch.Tensor | None = slab["QR"]

            if skip_b is not None:
                m_new = torch.lerp(m_slab, g_cat, 1.0 - beta1)
                m_slab.copy_(torch.where(skip_b, m_slab, m_new))
            else:
                m_slab.lerp_(g_cat, 1.0 - beta1)
            g_rot = g_cat
            m_rot = m_slab

            if precond_l and ql_slab is not None:
                ql_t = ql_slab.mT
                g_rot = torch.bmm(ql_t, g_rot)
                m_rot = torch.bmm(ql_t, m_rot)
            if precond_r and qr_slab is not None:
                g_rot = torch.bmm(g_rot, qr_slab)
                m_rot = torch.bmm(m_rot, qr_slab)

            if skip_b is not None:
                v_new = torch.lerp(v_slab, g_rot.square(), 1.0 - beta2)
                v_slab.copy_(torch.where(skip_b, v_slab, v_new))
            else:
                v_slab.lerp_(g_rot.square(), 1.0 - beta2)

            # Zero-sync device-side bias correction (supports mixed step counts & skipped step 1).
            step_vec = (
                slab["step"]
                .index_select(0, slab["slice_to_param"])
                .clamp_min(1.0)
                .view(-1, 1, 1)
            )
            bc1 = 1.0 - (beta1**step_vec)
            bc2 = 1.0 - (beta2**step_vec)
            u_rot = (m_rot / bc1) / ((v_slab / bc2).sqrt() + eps)

            u_cat = u_rot
            if precond_l and ql_slab is not None:
                u_cat = torch.bmm(ql_slab, u_cat)
            if precond_r and qr_slab is not None:
                u_cat = torch.bmm(u_cat, qr_slab.mT)

            skip_p = skip_b.reshape(1, 1) if skip_b is not None else None
            off = 0
            for p, _st, ns in entries:
                u_slice = u_cat[off : off + ns]
                if skip_p is not None:
                    p_new = p.mul(1.0 - lr * weight_decay) if weight_decay != 0.0 else p
                    p_new = p_new.add(u_slice.reshape_as(p).to(dtype=p.dtype), alpha=-lr)
                    p.copy_(torch.where(skip_p, p, p_new))
                else:
                    if weight_decay != 0.0:
                        p.mul_(1.0 - lr * weight_decay)
                    p.add_(u_slice.reshape_as(p).to(dtype=p.dtype), alpha=-lr)
                off += ns

        return loss
