# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tier B3 Saddle-Point & Zero-Sum Equilibrium Solvers:
- `imex_rnad_target_logprobs` & `imex_rnad_forward_kl_loss`: Unconditionally A-stable IMEX
  Forward-KL projection for R-NaD + MaxEnt (Steel-Man 1 Rescue #3: uses base `l_theta_k`,
  masks by `lm`, and applies exact analytic MaxEnt softening with `lambda_kl = 0` on PFSP rows).
- `AndersonAccelerator`: CPU Type-I/II Anderson Acceleration (`m=8`, Tikhonov damped, `0 B` VRAM)
  for zero-sum last-iterate convergence (`aa.safetensors`).
- `PastExtragradientHelper`: Popov Past-Extragradient (`PEG`) optimistic lookahead state
  `theta_hat_k = theta_k + beta * (theta_k - theta_{k-1})` for bilinear oscillation damping.
"""

from __future__ import annotations

from collections import deque

import torch
import torch.nn.functional as F


def imex_rnad_target_logprobs(
    base_lp: torch.Tensor,
    reg_lp: torch.Tensor | None,
    mask: torch.Tensor,
    sp_mask: torch.Tensor,
    lambda_kl: float | torch.Tensor,
    ent_coef: float | torch.Tensor,
    h_eff: float = 0.25,
) -> torch.Tensor:
    """Compute exact closed-form A-stable IMEX target log-policy `l_IMEX` `[B, A]`.

    For self-play rows (`sp > 0.5` and `reg_lp is not None`):
      rate = lambda_kl + ent_coef
      alpha = exp(-h_eff * rate)
      w_reg = (1 - alpha) * (lambda_kl / max(rate, 1e-12))
      l_target = log_softmax(alpha * base_lp + w_reg * reg_lp)  (masked on legal actions)

    For PFSP learner rows (`sp <= 0.5`, Rescue #3b):
      lambda_kl_row = 0 -> alpha = exp(-h_eff * ent_coef), w_reg = 0
      l_target = log_softmax(alpha * base_lp)  (exact analytic MaxEnt softening!)
    """
    m_bool = mask > 0.5
    base_f = torch.where(m_bool, base_lp.float(), torch.zeros_like(base_lp, dtype=torch.float32))
    ent_t = torch.as_tensor(ent_coef, device=base_lp.device, dtype=torch.float32).clamp_min(0.0)
    lam_scalar = torch.as_tensor(lambda_kl, device=base_lp.device, dtype=torch.float32).clamp_min(0.0)

    if reg_lp is not None:
        lam_row = lam_scalar * (sp_mask.float() > 0.5).float()  # [B]
        reg_f = torch.where(m_bool, reg_lp.float(), torch.zeros_like(reg_lp, dtype=torch.float32))
    else:
        lam_row = torch.zeros_like(sp_mask, dtype=torch.float32)
        reg_f = torch.zeros_like(base_f)

    rate = lam_row + ent_t  # [B]
    alpha = torch.exp(-h_eff * rate)  # [B]
    # Safe ratio: when rate == 0, (1 - alpha) == 0 so w_reg == 0
    w_reg = (1.0 - alpha) * (lam_row / rate.clamp_min(1e-12))  # [B]
    raw_logits = alpha.unsqueeze(1) * base_f + w_reg.unsqueeze(1) * reg_f
    masked_logits = torch.where(m_bool, raw_logits, torch.full_like(raw_logits, -1e9))
    return F.log_softmax(masked_logits, dim=-1)


def imex_rnad_forward_kl_loss(
    cur_lp: torch.Tensor,
    base_lp: torch.Tensor,
    reg_lp: torch.Tensor | None,
    mask: torch.Tensor,
    lm_mask: torch.Tensor,
    sp_mask: torch.Tensor,
    lambda_kl: float | torch.Tensor,
    ent_coef: float | torch.Tensor,
    h_eff: float = 0.25,
    imex_weight: float = 1.0,
) -> torch.Tensor:
    """Forward-KL projection loss `imex_weight * E_lm[ KL(softmax(l_IMEX) || pi_theta) ]`.

    Unconditionally A-stable even at `2x–10x` `rnad_eta` because the target distribution
    `p_imex = softmax(l_IMEX)` is strictly bounded on the probability simplex.
    """
    with torch.no_grad():
        target_lp = imex_rnad_target_logprobs(
            base_lp, reg_lp, mask, sp_mask, lambda_kl, ent_coef, h_eff=h_eff
        )
        target_p = torch.where(mask > 0.5, torch.exp(target_lp), torch.zeros_like(target_lp))

    cur_f = torch.where(mask > 0.5, cur_lp.float(), torch.zeros_like(cur_lp, dtype=torch.float32))
    # Forward KL: sum_a p_imex(a) * (log p_imex(a) - log pi_theta(a))
    per_row_kl = (target_p * (target_lp - cur_f)).sum(dim=-1)
    lm_f = lm_mask.float()
    return imex_weight * (per_row_kl * lm_f).sum() / lm_f.sum().clamp_min(1.0)


class AndersonAccelerator:
    """CPU Type-II Anderson Acceleration (`m=8`, Tikhonov-damped) for zero-sum saddle iterates.

    Maintains a rolling CPU history of flattened FP32 parameter vectors `x_k` and update
    residuals `g_k = x_k - x_{k-1}` (zero GPU VRAM overhead). Solves the `m x m` constrained
    least-squares problem `min_{sum c_i = 1} ||sum c_i g_i||^2 + reg ||c||^2` and outputs
    the extrapolated iterate `x_AA = sum c_i x_i`.
    """

    def __init__(self, m: int = 8, reg: float = 1e-4, beta: float = 1.0, max_l1: float = 20.0) -> None:
        if m < 2:
            raise ValueError(f"Anderson window m must be >= 2, got {m}")
        self.m = m
        self.reg = reg
        self.beta = beta
        self.max_l1 = max_l1
        self._xs: deque[torch.Tensor] = deque(maxlen=m + 1)
        self._shapes: list[tuple[str, torch.Size]] | None = None

    @torch.no_grad()
    def record(self, named_params: list[tuple[str, torch.Tensor]]) -> None:
        if self._shapes is None:
            self._shapes = [(n, p.shape) for n, p in named_params]
        flat = torch.cat([p.detach().float().cpu().reshape(-1) for _, p in named_params])
        self._xs.append(flat)

    @torch.no_grad()
    def extrapolate_state_dict(self) -> dict[str, torch.Tensor] | None:
        if self._shapes is None or len(self._xs) < 2:
            return None
        xs = list(self._xs)
        k = len(xs) - 1  # number of residuals g_i = x_{i+1} - x_i
        # Stack residuals G: [N, k] -> Gram matrix M = G^T G: [k, k]
        gs = [xs[i + 1] - xs[i] for i in range(k)]
        gram = torch.zeros((k, k), dtype=torch.float64)
        for i in range(k):
            for j in range(i, k):
                val = float(torch.dot(gs[i], gs[j]).item())
                gram[i, j] = val
                gram[j, i] = val
        trace_scale = max(float(torch.diagonal(gram).mean().item()), 1e-12)
        gram += (self.reg * trace_scale) * torch.eye(k, dtype=torch.float64)
        # Solve KKT system: [gram, 1; 1^T, 0] [c; mu] = [0; 1]
        kkt = torch.zeros((k + 1, k + 1), dtype=torch.float64)
        kkt[:k, :k] = gram
        kkt[:k, k] = 1.0
        kkt[k, :k] = 1.0
        rhs = torch.zeros((k + 1,), dtype=torch.float64)
        rhs[k] = 1.0
        try:
            sol = torch.linalg.solve(kkt, rhs)
            c = sol[:k]
        except RuntimeError:
            c = torch.full((k,), 1.0 / k, dtype=torch.float64)
        # Guard against wildly oscillatory extrapolation weights (norm cap)
        if not torch.isfinite(c).all() or float(c.abs().sum().item()) > self.max_l1:
            c = torch.full((k,), 1.0 / k, dtype=torch.float64)
        # Extrapolated iterate: sum_{i=0}^{k-1} c_i * ((1 - beta)*x_i + beta*x_{i+1})
        out_flat = torch.zeros_like(xs[-1])
        for i in range(k):
            w = float(c[i].item())
            if abs(w) > 1e-12:
                term = xs[i + 1] if self.beta == 1.0 else ((1.0 - self.beta) * xs[i] + self.beta * xs[i + 1])
                out_flat.add_(term, alpha=w)
        sd: dict[str, torch.Tensor] = {}
        offset = 0
        for name, shape in self._shapes:
            numel = int(torch.tensor(shape).prod().item()) if len(shape) > 0 else 1
            sd[name] = out_flat[offset : offset + numel].view(shape).clone()
            offset += numel
        return sd


class PastExtragradientHelper:
    """Popov Past-Extragradient (PEG) lookahead for `infer_net`: `theta_hat = theta_k + beta * (theta_k - theta_{k-1})`."""

    def __init__(self, beta: float = 0.5) -> None:
        self.beta = beta
        self._prev_params: list[torch.Tensor] | None = None

    @torch.no_grad()
    def write_lookahead_into_(self, target_net: torch.nn.Module, src_model: torch.nn.Module) -> None:
        src_params = [p.detach() for p in src_model.parameters()]
        if self._prev_params is None or self.beta == 0.0:
            for dst, src in zip(target_net.parameters(), src_params):
                dst.copy_(src.to(dtype=dst.dtype), non_blocking=True)
            self._prev_params = [p.float().clone() for p in src_params]
            return
        for dst, src, prev in zip(target_net.parameters(), src_params, self._prev_params):
            src_f = src.float()
            lookahead = src_f + self.beta * (src_f - prev)
            dst.copy_(lookahead.to(dtype=dst.dtype), non_blocking=True)
            prev.copy_(src_f)
