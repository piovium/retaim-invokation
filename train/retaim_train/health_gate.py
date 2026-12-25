# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Red-Team-calibrated fail-fast training health gates for Retaim PyTorch RL runs."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field


@dataclass
class HealthGateConfig:
    """Thresholds calibrated against historical `v6_s1`/`v6_abl_A3`/`v7_s1`/`v7_final` runs."""

    lp_consistency_max: float = 2e-3
    lp_consistency_max_amp: float = 2.5e-2
    lp_consistency_akl_max: float = 2e-3
    lp_periodic_every: int = 20
    lp_periodic_akl_max: float = 5e-4
    pg_loss_window_start: int = 50
    pg_loss_window_end: int = 100
    pg_loss_min_samples: int = 10
    pg_loss_max_mean: float = 5e-4
    pg_loss_max_mean_single_epoch: float = 4e-3
    ppo_epochs: int = 2
    sp_s0_min_done: int = 100
    sp_s0_wr_low: float = 0.35
    sp_s0_wr_high: float = 0.65
    markout_min_update: int = 50
    markout_max_abs_gap: float = 0.045
    markout_hard_abs_gap: float = 0.090
    markout_consec_required: int = 2
    ignored_dead_param_substrings: tuple[str, ...] = (
        "pmp_lambda_head",
        "gts_encoder.aux_",
        "nrs_head.",
        "r0_speed_head.",
        "r0_first_ko_head.",
        "r0_duel_oracle_head.",
    )


@dataclass
class HealthGateState:
    """Stateful tracker accumulating update-window metrics across a training run."""

    cfg: HealthGateConfig = field(default_factory=HealthGateConfig)
    pg_losses_window: list[float] = field(default_factory=list)
    pg_window_checked: bool = False
    zero_grad_checked: bool = False
    lp_consistency_checked: bool = False
    markout_consec_fails: int = 0

    def check_zero_grad(self, named_parameters: Iterable[tuple[str, object]]) -> list[str]:
        """Update-1 gate: verify 100% of active `requires_grad` parameters received non-zero grad."""
        missing: list[str] = []
        for name, param in named_parameters:
            if any(sub in name for sub in self.cfg.ignored_dead_param_substrings):
                continue
            req = getattr(param, "requires_grad", False)
            if not req:
                continue
            grad = getattr(param, "grad", None)
            if grad is None or float(grad.abs().sum().item()) <= 0.0:
                missing.append(name)
        self.zero_grad_checked = True
        return missing

    def check_lp_consistency(
        self,
        mean_abs_lp_diff: float,
        *,
        is_amp: bool = False,
        approx_kl: float | None = None,
        has_id_dropout: bool = False,
    ) -> tuple[bool, str]:
        """Update-1 gate (epoch 0, mb 0 before optimizer step): detect train/rollout mismatch."""
        self.lp_consistency_checked = True
        if not math.isfinite(mean_abs_lp_diff):
            return (
                False,
                f"train-vs-rollout log_prob mismatch: non-finite mean_abs_lr={mean_abs_lp_diff}",
            )
        if approx_kl is not None and not math.isfinite(approx_kl):
            return (
                False,
                f"train-vs-rollout approx_kl mismatch: non-finite akl={approx_kl}",
            )
        limit = (
            self.cfg.lp_consistency_max_amp
            if (is_amp or has_id_dropout)
            else self.cfg.lp_consistency_max
        )
        if mean_abs_lp_diff > limit:
            return (
                False,
                (
                    f"train-vs-rollout log_prob mismatch: mean(|new_lp - old_lp|)={mean_abs_lp_diff:.6f} "
                    f"> {limit:.6f} (is_amp={is_amp}, has_id_dropout={has_id_dropout}; check eval-vs-train mode)"
                ),
            )
        if approx_kl is not None and approx_kl > self.cfg.lp_consistency_akl_max:
            return (
                False,
                (
                    f"train-vs-rollout approx_kl mismatch: akl={approx_kl:.6f} "
                    f"> {self.cfg.lp_consistency_akl_max:.6f} (mean_abs_lr={mean_abs_lp_diff:.6f}; "
                    f"check id_dropout / eval-vs-train mode)"
                ),
            )
        return (True, "")

    def check_periodic_lp_consistency(
        self,
        update: int,
        approx_kl: float,
        *,
        is_amp: bool = False,
        mean_abs_lp_diff: float | None = None,
    ) -> tuple[bool, str]:
        """Gate 2b: periodic `mb=0` pre-step `approx_kl` (and optional `mean_abs_lr`) drift check."""
        if not math.isfinite(approx_kl):
            return (
                False,
                f"Gate 2b periodic mb=0 rollout-vs-train drift at upd={update}: non-finite approx_kl={approx_kl}",
            )
        if mean_abs_lp_diff is not None:
            if not math.isfinite(mean_abs_lp_diff):
                return (
                    False,
                    (
                        f"Gate 2b periodic mb=0 rollout-vs-train drift at upd={update}: "
                        f"non-finite mean_abs_lr={mean_abs_lp_diff}"
                    ),
                )
            lr_limit = self.cfg.lp_consistency_max_amp if is_amp else self.cfg.lp_consistency_max
            if mean_abs_lp_diff > lr_limit:
                return (
                    False,
                    (
                        f"Gate 2b periodic mb=0 rollout-vs-train drift at upd={update}: "
                        f"mean_abs_lr={mean_abs_lp_diff:.6f} > {lr_limit:.6f} (is_amp={is_amp})"
                    ),
                )
        limit = self.cfg.lp_consistency_akl_max if is_amp else self.cfg.lp_periodic_akl_max
        if approx_kl > limit:
            return (
                False,
                (
                    f"Gate 2b periodic mb=0 rollout-vs-train drift at upd={update}: "
                    f"approx_kl={approx_kl:.6f} > {limit:.6f} (is_amp={is_amp})"
                ),
            )
        return (True, "")

    def check_update_warnings(
        self,
        update: int,
        metrics: Mapping[str, float],
    ) -> list[str]:
        """Check non-fatal per-update health warnings (warn-only; never aborts training)."""
        warnings: list[str] = []
        cfg = self.cfg
        # Gate 5 (warn-only per docs/ROADMAP_ARCHIVE.md §7): u20+ sp_s0_wr outside [0.35, 0.65] once >= 100 games done.
        if update >= 20:
            done_s0 = int(metrics.get("ep_sp_s0_done", 0))
            if done_s0 >= cfg.sp_s0_min_done and "sp_s0_wr" in metrics:
                wr = float(metrics["sp_s0_wr"])
                if not (cfg.sp_s0_wr_low <= wr <= cfg.sp_s0_wr_high):
                    warnings.append(
                        f"u{update} sp_s0_wr={wr:.4f} outside [{cfg.sp_s0_wr_low:.2f}, {cfg.sp_s0_wr_high:.2f}] "
                        f"(n={done_s0}; possible seat/RNG asymmetry bug)"
                    )
        return warnings

    def check_update_metrics(
        self,
        update: int,
        metrics: Mapping[str, float],
    ) -> list[str]:
        """Check per-update health invariants; returns a list of violation strings (empty = OK)."""
        violations: list[str] = []
        cfg = self.cfg

        # Gate 4: u50..100 mean(pg_loss) bound (calibrated separately for ppo_epochs<=1 vs >=2).
        if cfg.pg_loss_window_start <= update <= cfg.pg_loss_window_end and "pg_loss" in metrics:
            self.pg_losses_window.append(float(metrics["pg_loss"]))
        if not self.pg_window_checked and update >= cfg.pg_loss_window_end:
            self.pg_window_checked = True
            if len(self.pg_losses_window) >= cfg.pg_loss_min_samples:
                mean_pg = sum(self.pg_losses_window) / len(self.pg_losses_window)
                pg_limit = (
                    cfg.pg_loss_max_mean_single_epoch if cfg.ppo_epochs <= 1 else cfg.pg_loss_max_mean
                )
                if mean_pg > pg_limit:
                    violations.append(
                        f"u{cfg.pg_loss_window_start}..{cfg.pg_loss_window_end} mean(pg_loss)={mean_pg:+.6f} "
                        f"> {pg_limit:+.6f} (ppo_epochs={cfg.ppo_epochs}; policy-ratio drift / id_dropout mismatch)"
                    )

        # Gate 6: upd >= 50 on-policy |E_{a~pi}[Q_1ply] - V_pub| (NOT max_a Q_1ply!).
        # Single-eval > hard bound aborts immediately; soft bound requires `markout_consec_required`
        # consecutive evals to avoid false aborts from finite-root sampling variance.
        if update >= cfg.markout_min_update and "on_policy_q_minus_v" in metrics:
            gap = float(metrics["on_policy_q_minus_v"])
            if abs(gap) > cfg.markout_hard_abs_gap:
                self.markout_consec_fails += 1
                violations.append(
                    f"u{update} on-policy E_pi[Q_1ply - V_pub]={gap:+.4f} exceeds hard "
                    f"+/-{cfg.markout_hard_abs_gap:.3f} (value-head sharpness drift)"
                )
            elif abs(gap) > cfg.markout_max_abs_gap:
                self.markout_consec_fails += 1
                if self.markout_consec_fails >= cfg.markout_consec_required:
                    violations.append(
                        f"u{update} on-policy E_pi[Q_1ply - V_pub]={gap:+.4f} exceeds "
                        f"+/-{cfg.markout_max_abs_gap:.3f} ({self.markout_consec_fails} consecutive evals; "
                        "value-head sharpness drift)"
                    )
            else:
                self.markout_consec_fails = 0

        return violations


def preflight_ratio_probe(
    model: object,
    infer_net: object,
    obs: object,
    tok: object,
    eq: object,
    mask: object,
    acts: object,
    *,
    amp_dtype: object | None = None,
    use_cuda: bool = False,
    my_deck_ids: object | None = None,
    use_live_encoder: bool = False,
) -> dict[str, float]:
    """Converged-weight zero-step probe comparing `model.train()` vs `infer_net.eval()` ratios.

    Measures step-0 `mean_abs_lr`, `approx_kl`, `clip_frac`, and Jensen `pg_loss` on synthetic
    unit-std zero-mean advantages (catching `id_dropout`/AMP mismatch masked at random `u1` init).
    """
    import torch

    was_training = getattr(model, "training", True)
    was_infer_training = getattr(infer_net, "training", False)
    infer_net.eval()  # type: ignore[attr-defined]
    model.train()  # type: ignore[attr-defined]
    try:
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype is not None):
                infer_kwargs: dict[str, object] = {}
                model_kwargs: dict[str, object] = {}
                if my_deck_ids is not None:
                    infer_kwargs["my_deck_ids"] = my_deck_ids
                    model_kwargs["my_deck_ids"] = my_deck_ids
                if use_live_encoder:
                    model_kwargs["use_live_encoder"] = True
                old_lp_all, _ = infer_net.forward_policy(obs, tok, eq, mask, **infer_kwargs)  # type: ignore[attr-defined]
                new_lp_all, _ = model.forward_policy(obs, tok, eq, mask, **model_kwargs)  # type: ignore[attr-defined]
            idx = acts.long().unsqueeze(1)  # type: ignore[attr-defined]
            old_lp = old_lp_all.float().gather(1, idx).squeeze(1)
            new_lp = new_lp_all.float().gather(1, idx).squeeze(1)
            log_ratio = new_lp - old_lp
            ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
            mean_abs_lr = float(log_ratio.abs().mean().item())
            approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
            clip_frac = float(((ratio - 1.0).abs() > 0.2).float().mean().item())
            # Paired ±1 advantages test pure Jensen concavity bias under zero true signal.
            adv_pos = torch.ones_like(ratio)
            adv_neg = -torch.ones_like(ratio)
            pg_pos = -torch.minimum(ratio * adv_pos, ratio.clamp(0.8, 1.2) * adv_pos).mean()
            pg_neg = -torch.minimum(ratio * adv_neg, ratio.clamp(0.8, 1.2) * adv_neg).mean()
            jensen_pg = float((0.5 * (pg_pos + pg_neg)).item())
    finally:
        model.train(was_training)  # type: ignore[attr-defined]
        infer_net.train(was_infer_training)  # type: ignore[attr-defined]
    return {
        "mean_abs_lr": mean_abs_lr,
        "approx_kl": approx_kl,
        "clip_frac": clip_frac,
        "jensen_pg_loss": jensen_pg,
    }
