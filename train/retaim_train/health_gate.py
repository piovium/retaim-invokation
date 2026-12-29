# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Red-Team-calibrated fail-fast training health gates for Retaim PyTorch RL runs."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Self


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
    r3p_brier_min_update: int = 200
    r3p_brier_max_excess: float = 0.03
    r3p_brier_consec_required: int = 3
    trunk_rms_warn_mult: float = 4.0
    trunk_rms_fail_mult: float = 8.0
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
    r3p_brier_consec_fails: int = 0
    trunk_rms_base: float | None = None

    def check_trunk_rms_explosion(self, update: int, trunk_rms: float) -> tuple[list[str], list[str]]:
        """Gate 8: latch first finite positive RMS as baseline; warn > 4x, fail > 8x or non-finite."""
        warnings: list[str] = []
        violations: list[str] = []
        if not math.isfinite(trunk_rms) or trunk_rms <= 0.0:
            violations.append(f"u{update} non-finite/non-positive trunk_rms={trunk_rms}")
            return warnings, violations
        if self.trunk_rms_base is None:
            self.trunk_rms_base = trunk_rms
            return warnings, violations
        ratio = trunk_rms / self.trunk_rms_base
        if ratio > self.cfg.trunk_rms_fail_mult:
            violations.append(
                f"u{update} trunk_rms={trunk_rms:.3f} > {self.cfg.trunk_rms_fail_mult:.1f}x baseline "
                f"({self.trunk_rms_base:.3f}, ratio={ratio:.2f}x)"
            )
        elif ratio > self.cfg.trunk_rms_warn_mult:
            warnings.append(
                f"u{update} trunk_rms={trunk_rms:.3f} > {self.cfg.trunk_rms_warn_mult:.1f}x baseline "
                f"({self.trunk_rms_base:.3f}, ratio={ratio:.2f}x)"
            )
        return warnings, violations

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

        # Gate 7 (G3): bin-free late-round calibration drift (upd >= 200, 3 consecutive triggers).
        if (
            update >= cfg.r3p_brier_min_update
            and "pwin_brier_mc_r3p" in metrics
            and "pwin_brier_mc_r0_2" in metrics
        ):
            b_r3p = float(metrics["pwin_brier_mc_r3p"])
            b_r02 = float(metrics["pwin_brier_mc_r0_2"])
            if b_r3p > b_r02 + cfg.r3p_brier_max_excess:
                self.r3p_brier_consec_fails += 1
                if self.r3p_brier_consec_fails >= cfg.r3p_brier_consec_required:
                    violations.append(
                        f"u{update} pwin_brier_mc_r3p={b_r3p:.4f} > pwin_brier_mc_r0_2={b_r02:.4f} "
                        f"+ {cfg.r3p_brier_max_excess:.2f} ({self.r3p_brier_consec_fails} consecutive evals; "
                        "late-round calibration drift)"
                    )
            else:
                self.r3p_brier_consec_fails = 0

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
    my_pile_bag_ids: object | None = None,
    opp_played_bag_ids: object | None = None,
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
                if my_pile_bag_ids is not None:
                    infer_kwargs["my_pile_bag_ids"] = my_pile_bag_ids
                    model_kwargs["my_pile_bag_ids"] = my_pile_bag_ids
                if opp_played_bag_ids is not None:
                    infer_kwargs["opp_played_bag_ids"] = opp_played_bag_ids
                    model_kwargs["opp_played_bag_ids"] = opp_played_bag_ids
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


def expected_active_params_for_phase(
    model: object,
    phase: str,
    cfg: object | None = None,
    *,
    ignored_dead_param_substrings: tuple[str, ...] | None = None,
) -> set[str]:
    """Return parameter names expected to receive non-zero `.grad` in `phase`.

    Supported phases: `"ppo"`, `"ppg"`, `"r0_aux"`.
    Honors `cfg.use_gts_ir_net`, `cfg.use_block_attnres`, and `cfg.r0_aux`.
    """
    if phase not in {"ppo", "ppg", "r0_aux"}:
        raise ValueError(f"unsupported phase {phase!r}; expected one of ppo, ppg, r0_aux")
    ignored = (
        ignored_dead_param_substrings
        if ignored_dead_param_substrings is not None
        else HealthGateConfig().ignored_dead_param_substrings
    )
    use_gts_ir = bool(getattr(cfg, "use_gts_ir_net", getattr(model, "gts_encoder", None) is not None))
    use_attnres = bool(getattr(cfg, "use_block_attnres", False))
    has_r0 = getattr(model, "r0_compiler", None) is not None and bool(getattr(cfg, "r0_aux", True))

    r0_prefixes = ("r0_compiler.", "r0_speed_head.", "r0_first_ko_head.", "r0_duel_oracle_head.")
    ppg_prefixes = ("critic_win.", "critic_win_iaac.", "pwin_head.", "pwin_", "actor_h3.", "critic_h3.")
    active: set[str] = set()
    for name, param in model.named_parameters():  # type: ignore[attr-defined]
        if not getattr(param, "requires_grad", False):
            continue
        if not use_gts_ir and name.startswith("gts_encoder."):
            continue
        if not use_attnres and "attn_res" in name:
            continue
        if phase == "r0_aux":
            # `out_char_proj` feeds the main Transformer trunk (`z_char`), not `forward_r0_aux` (`z_speed`, `z_matchup`).
            if name == "r0_compiler.char_compiler.out_char_proj.weight":
                continue
            if has_r0 and (
                name.startswith(r0_prefixes)
                or name in {"id_emb.weight"}
                or (use_gts_ir and name.startswith("gts_encoder."))
            ):
                active.add(name)
            continue
        if phase == "ppg":
            if any(sub in name for sub in ignored):
                continue
            if name.startswith(ppg_prefixes) or name.startswith("blocks."):
                active.add(name)
            continue
        # phase == "ppo"
        if any(sub in name for sub in ignored):
            continue
        if name.startswith("r0_") and not has_r0:
            continue
        active.add(name)
    return active


def check_trunk_rms_ratio(
    model: object,
    *,
    max_ratio: float = 5.0,
    aux_ceiling: float = 50.0,
) -> list[str]:
    """Check homogeneous trunk `blocks[0..L-1]` weight RMS ratio and auxiliary module RMS ceiling."""

    issues: list[str] = []
    blocks = getattr(model, "blocks", None)
    if blocks is not None and len(blocks) >= 2:
        rms_vals: list[float] = []
        for blk in blocks:
            sq_sum = 0.0
            n_el = 0
            for p in blk.parameters():
                t = p.detach().float()
                sq_sum += float((t * t).sum().item())
                n_el += t.numel()
            if n_el > 0:
                rms_vals.append(math.sqrt(sq_sum / n_el))
        if len(rms_vals) >= 2:
            min_rms = min(rms_vals)
            max_rms = max(rms_vals)
            if min_rms <= 0.0 or not math.isfinite(min_rms) or not math.isfinite(max_rms):
                issues.append(f"non-finite or zero trunk block RMS: {rms_vals}")
            elif (max_rms / min_rms) > max_ratio:
                issues.append(
                    f"trunk block RMS ratio {max_rms / min_rms:.2f} > {max_ratio:.2f} (rms={rms_vals})"
                )

    for attr in ("r0_compiler", "full_bus96"):
        mod = getattr(model, attr, None)
        if mod is None:
            continue
        sq_sum = 0.0
        n_el = 0
        for p in mod.parameters():
            t = p.detach().float()
            sq_sum += float((t * t).sum().item())
            n_el += t.numel()
        if n_el > 0:
            rms = math.sqrt(sq_sum / n_el)
            if not math.isfinite(rms) or rms > aux_ceiling:
                issues.append(f"{attr} weight RMS {rms:.2f} > ceiling {aux_ceiling:.2f}")
    return issues


class RedoDeadFfnMonitor:
    """Read-only context manager measuring ReDo dormant/dead FFN neuron percentage.

    Attaches temporary forward hooks to `blocks.*.relu_fc1` (ReLU^2) and `blocks.*.gate_up`
    (SwiGLU) during a single `no_grad()` eval pass and performs zero weight resets.
    """

    def __init__(self, model: object, *, threshold: float = 0.025) -> None:
        self._model = model
        self._threshold = float(threshold)
        self._handles: list[object] = []
        self._dead_count: int = 0
        self._total_count: int = 0

    def _record_activations(self, act: object) -> None:
        import torch

        t = act.detach()  # type: ignore[attr-defined]
        if t.numel() == 0:
            return
        col_mean = t.float().reshape(-1, t.shape[-1]).mean(dim=0)
        layer_mean = col_mean.mean()
        n_units = int(col_mean.numel())
        if not torch.isfinite(layer_mean) or float(layer_mean.item()) <= 0.0:
            self._dead_count += n_units
        else:
            self._dead_count += int((col_mean <= (self._threshold * layer_mean)).sum().item())
        self._total_count += n_units

    def __enter__(self) -> Self:
        import torch.nn.functional as F

        self._dead_count = 0
        self._total_count = 0
        self._handles = []
        blocks = getattr(self._model, "blocks", None)
        if blocks is None:
            return self
        for blk in blocks:
            relu_fc1 = getattr(blk, "relu_fc1", None)
            if relu_fc1 is not None and hasattr(relu_fc1, "register_forward_hook"):

                def _hook_relu(_mod: object, _inp: object, out: object) -> None:
                    self._record_activations(F.relu(out).square())  # type: ignore[arg-type]

                self._handles.append(relu_fc1.register_forward_hook(_hook_relu))
                continue
            gate_up = getattr(blk, "gate_up", None)
            if gate_up is not None and hasattr(gate_up, "register_forward_hook"):

                def _hook_swiglu(_mod: object, _inp: object, out: object) -> None:
                    gate, up = out.chunk(2, dim=-1)  # type: ignore[attr-defined]
                    self._record_activations((F.silu(gate.float()) * up.float()).abs())

                self._handles.append(gate_up.register_forward_hook(_hook_swiglu))
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        for h in self._handles:
            h.remove()  # type: ignore[attr-defined]
        self._handles.clear()

    @property
    def dead_pct(self) -> float:
        if self._total_count <= 0:
            return 0.0
        return 100.0 * (self._dead_count / self._total_count)
