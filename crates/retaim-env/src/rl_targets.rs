// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Shared HL-Gauss 31-bin distributional targets, alternating-turn zero-sum GAE,
// gamma=1.0 z_targets, KataGo End-of-Round (EOR) auxiliary targets, and EMA advantage scaling.

use rayon::prelude::*;

pub use retaim_core::generated_schema::HL_NUM_BINS;
pub const HL_VMIN: f32 = -1.5;
pub const HL_VMAX: f32 = 1.5;
pub const EMA_ADV_DECAY: f32 = 0.95;
pub const ADV_SCALE_MIN: f32 = 0.10;
pub const ADV_SCALE_MAX: f32 = 1.0;

#[inline]
pub fn hl_bin_centers_f32() -> [f32; HL_NUM_BINS] {
    let step = (HL_VMAX - HL_VMIN) / (HL_NUM_BINS - 1) as f32;
    let mut centers = [0.0f32; HL_NUM_BINS];
    for (k, slot) in centers.iter_mut().enumerate() {
        *slot = HL_VMIN + (k as f32) * step;
    }
    centers
}

/// Complementary error function `erfc(x)` for `x >= 0` using Abramowitz & Stegun 7.1.26
/// (max absolute error `< 1.5e-7`).
#[inline]
fn erfc_nonneg(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    poly * (-x * x).exp()
}

/// Exact Gaussian interval mass `Phi(hi) - Phi(lo)` without catastrophic cancellation in tails.
#[inline]
fn normal_interval_mass(lo: f64, hi: f64) -> f64 {
    let a = lo * std::f64::consts::FRAC_1_SQRT_2;
    let b = hi * std::f64::consts::FRAC_1_SQRT_2;
    if a >= 0.0 {
        0.5 * (erfc_nonneg(a) - erfc_nonneg(b))
    } else if b <= 0.0 {
        0.5 * (erfc_nonneg(-b) - erfc_nonneg(-a))
    } else {
        1.0 - 0.5 * (erfc_nonneg(b) + erfc_nonneg(-a))
    }
}

/// Write exact CDF-based HL-Gauss 31-bin target probabilities (`delta = 0.1`, `sigma = 0.075`)
/// for scalar returns clamped to `[HL_VMIN, HL_VMAX]` into `out` (`len == values.len() * 31`).
pub fn hl_gauss_targets_into(values: &[f32], out: &mut [f32]) {
    assert_eq!(out.len(), values.len() * HL_NUM_BINS);
    if values.is_empty() {
        return;
    }
    let delta = f64::from(HL_VMAX - HL_VMIN) / (HL_NUM_BINS - 1) as f64;
    let sigma = 0.75 * delta;
    let inv_sigma = 1.0 / sigma;
    let left_edge0 = f64::from(HL_VMIN) - 0.5 * delta;

    let mut edges = [0.0f64; HL_NUM_BINS + 1];
    for (k, slot) in edges.iter_mut().enumerate() {
        *slot = left_edge0 + (k as f64) * delta;
    }

    let fill_row = |raw_v: f32, row: &mut [f32]| {
        let v = if raw_v.is_finite() {
            f64::from(raw_v.clamp(HL_VMIN, HL_VMAX))
        } else {
            0.0
        };
        let mut total = 0.0f64;
        let mut raw_probs = [0.0f64; HL_NUM_BINS];
        for k in 0..HL_NUM_BINS {
            let lo = (edges[k] - v) * inv_sigma;
            let hi = (edges[k + 1] - v) * inv_sigma;
            let p = normal_interval_mass(lo, hi).max(0.0);
            raw_probs[k] = p;
            total += p;
        }
        let inv_total = if total > 0.0 { 1.0 / total } else { 0.0 };
        for (dst, &p) in row.iter_mut().zip(raw_probs.iter()) {
            *dst = (p * inv_total) as f32;
        }
    };

    if values.len() >= 1024 {
        const CHUNK_ROWS: usize = 256;
        out.par_chunks_mut(CHUNK_ROWS * HL_NUM_BINS)
            .enumerate()
            .for_each(|(ci, out_chunk)| {
                let start = ci * CHUNK_ROWS;
                let count = out_chunk.len() / HL_NUM_BINS;
                for j in 0..count {
                    fill_row(
                        values[start + j],
                        &mut out_chunk[j * HL_NUM_BINS..(j + 1) * HL_NUM_BINS],
                    );
                }
            });
    } else {
        for (i, &raw_v) in values.iter().enumerate() {
            fill_row(raw_v, &mut out[i * HL_NUM_BINS..(i + 1) * HL_NUM_BINS]);
        }
    }
}

/// Exact CDF-based HL-Gauss 31-bin target probabilities (`delta = 0.1`, `sigma = 0.75 * delta = 0.075`)
/// for scalar returns clamped to `[HL_VMIN, HL_VMAX]`. Output length = `values.len() * HL_NUM_BINS`.
pub fn hl_gauss_targets_f32(values: &[f32]) -> Vec<f32> {
    if values.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0f32; values.len() * HL_NUM_BINS];
    hl_gauss_targets_into(values, &mut out);
    out
}

#[derive(Clone, Copy, Debug)]
pub struct GaeTargetsSummary {
    pub ema_adv_std: f32,
    pub adv_scale: f32,
    pub pwin_brier: f32,
    pub adv_std: f32,
    pub mc_grounded_frac: f32,
    pub pwin_brier_mc: f32,
    pub pwin_brier_boot: f32,
    pub pwin_brier_mc_r0_2: f32,
    pub pwin_brier_mc_r3p: f32,
    pub pwin_log_loss_mc: f32,
    pub adv_mean_s0: f32,
    pub adv_mean_s1: f32,
    pub pwin_bias_s0: f32,
    pub pwin_bias_s1: f32,
    pub mc_brier_s0: f32,
    pub mc_brier_s1: f32,
    pub adv_mean_sp: f32,
    pub adv_mean_pfsp: f32,
    pub pwin_brier_mc_sp: f32,
    pub pwin_bias_sp: f32,
}

pub struct GaeTargetsInput<'a> {
    pub n: usize,
    pub t_steps: usize,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub ema_adv_std: f32,
    pub val_buf: &'a [f32],
    pub pwin_buf: &'a [f32],
    pub logp_buf: &'a [f32],
    pub rew_buf: &'a [f32],
    pub done_buf: &'a [u8],
    pub winner_buf: &'a [u8],
    pub actor_id_buf: &'a [u8],
    pub learner_mask_buf: &'a [f32],
    pub sp_mask_buf: &'a [f32],
    pub cur_round_buf: &'a [u16],
    pub cur_hp_diff_buf: &'a [i16],
    pub cur_alive_buf: &'a [u8],
    pub fin_hp_diff_buf: &'a [i16],
    pub fin_alive_buf: &'a [u8],
    pub next_vals: &'a [f32],
    pub next_pwins: &'a [f32],
    pub boot_actors: &'a [u8],
    pub boot_rounds: &'a [u16],
    pub boot_hp_diff: &'a [i16],
    pub boot_alive: &'a [u8],
}

pub struct GaeTargetsOutput<'a> {
    pub packed_targets: &'a mut [f32], // [T*N, 9]
    pub hl_targets: &'a mut [f32],     // [T*N, 31]
    pub aux_eor_ko: &'a mut [f32],     // [T*N, 2]
    pub aux_char_surv: &'a mut [f32],  // [T*N, 6]
}

/// Compute alternating-turn zero-sum GAE, `gamma = 1.0` `z_targets`, KataGo EOR auxiliary targets,
/// `p_win` Brier calibration, EMA advantage scaling, and HL-Gauss 31-bin target distributions.
pub fn compute_gae_eor_hl_targets(
    inp: GaeTargetsInput<'_>,
    out: GaeTargetsOutput<'_>,
) -> GaeTargetsSummary {
    compute_gae_eor_hl_targets_opts(inp, out, false, 0.99, 0.92)
}

/// Extended variant supporting **Tier B2 `MG-TurnClock-GAE`** (`mg_gae = true`):
/// - Pass 1 builds coarse round-boundary residuals (`done || next_round > cur_round`, `e_H = 0` at `T` truncation)
///   with slow cross-round decay `mg_lambda_coarse` (default `0.99`).
/// - Pass 2 prolongates inside each round on a **Turn-Clock** where same-actor fast-action chains have
///   `Delta_tau = 0` (`lambda = 1.0`, zero combo dilution) and turn handoffs decay by `mg_lambda_fine` (`0.92`).
pub fn compute_gae_eor_hl_targets_opts(
    inp: GaeTargetsInput<'_>,
    out: GaeTargetsOutput<'_>,
    mg_gae: bool,
    mg_lambda_coarse: f32,
    mg_lambda_fine: f32,
) -> GaeTargetsSummary {
    compute_gae_eor_hl_targets_full(inp, out, mg_gae, mg_lambda_coarse, mg_lambda_fine, false)
}

/// Full variant additionally supporting `stratify_adv_by_sp`: centers SP (`sp_mask > 0.5`)
/// and PFSP (`sp_mask <= 0.5`) learner moves by their respective group means with pooled
/// within-group variance so asymmetric PFSP win rates cannot bias SP advantages.
pub fn compute_gae_eor_hl_targets_full(
    inp: GaeTargetsInput<'_>,
    out: GaeTargetsOutput<'_>,
    mg_gae: bool,
    mg_lambda_coarse: f32,
    mg_lambda_fine: f32,
    stratify_adv_by_sp: bool,
) -> GaeTargetsSummary {
    let n = inp.n;
    let t_steps = inp.t_steps;
    let batch_total = n * t_steps;
    assert_eq!(inp.val_buf.len(), batch_total);
    assert_eq!(inp.pwin_buf.len(), batch_total);
    assert_eq!(inp.logp_buf.len(), batch_total);
    assert_eq!(inp.rew_buf.len(), batch_total);
    assert_eq!(inp.done_buf.len(), batch_total);
    assert_eq!(inp.winner_buf.len(), batch_total);
    assert_eq!(inp.actor_id_buf.len(), batch_total);
    assert_eq!(inp.learner_mask_buf.len(), batch_total);
    assert_eq!(inp.sp_mask_buf.len(), batch_total);
    assert_eq!(inp.cur_round_buf.len(), batch_total);
    assert_eq!(inp.cur_hp_diff_buf.len(), batch_total);
    assert_eq!(inp.cur_alive_buf.len(), batch_total);
    assert_eq!(inp.fin_hp_diff_buf.len(), batch_total);
    assert_eq!(inp.fin_alive_buf.len(), batch_total);
    assert_eq!(inp.next_vals.len(), n);
    assert_eq!(inp.next_pwins.len(), n);
    assert_eq!(inp.boot_actors.len(), n);
    assert_eq!(inp.boot_rounds.len(), n);
    assert_eq!(inp.boot_hp_diff.len(), n);
    assert_eq!(inp.boot_alive.len(), n);
    assert_eq!(out.packed_targets.len(), batch_total * 9);
    assert_eq!(out.hl_targets.len(), batch_total * HL_NUM_BINS);
    assert_eq!(out.aux_eor_ko.len(), batch_total * 2);
    assert_eq!(out.aux_char_surv.len(), batch_total * 6);

    let mut last_gae = vec![0.0f32; n];
    let mut is_mc_grounded = vec![false; n];
    let mut grounded_buf = vec![0u8; batch_total];
    let mut advantages = vec![0.0f32; batch_total];
    let mut returns = vec![0.0f32; batch_total];
    let mut z_targets = vec![0.0f32; batch_total];
    let mut aux_valid_buf = vec![0.0f32; batch_total];
    let mut aux_eor_hp_buf = vec![0.0f32; batch_total];

    if mg_gae {
        // Tier B2 MG-TurnClock-GAE (Steel-Man 1 Rescue #2): exact 2-pass coarse-round + fine turn-clock.
        let mut deltas = vec![0.0f32; t_steps];
        let mut same_act = vec![true; t_steps];
        let mut is_rb = vec![false; t_steps];
        let mut segs: Vec<(usize, usize, bool)> = Vec::with_capacity(16);
        let mut e_h_start = vec![0.0f32; t_steps];

        for i in 0..n {
            segs.clear();
            let mut seg_start = 0usize;
            for t in 0..t_steps {
                let idx = t * n + i;
                let is_done = inp.done_buf[idx] != 0;
                let non_term = if is_done { 0.0 } else { 1.0 };
                let (nv, na, nr) = if t == t_steps - 1 {
                    (inp.next_vals[i], inp.boot_actors[i], inp.boot_rounds[i])
                } else {
                    let nxt = (t + 1) * n + i;
                    (
                        inp.val_buf[nxt],
                        inp.actor_id_buf[nxt],
                        inp.cur_round_buf[nxt],
                    )
                };
                let sa = na == inp.actor_id_buf[idx];
                same_act[t] = sa;
                let sign = if sa { 1.0 } else { -1.0 };
                deltas[t] = inp.rew_buf[idx] + inp.gamma * non_term * sign * nv - inp.val_buf[idx];
                let rb = is_done || nr > inp.cur_round_buf[idx];
                is_rb[t] = rb;
                if rb {
                    segs.push((seg_start, t, is_done));
                    seg_start = t + 1;
                }
            }
            if seg_start < t_steps {
                // Trailing partial round truncated at T: boundary e_H = 0.0 (Rescue #2).
                segs.push((seg_start, t_steps - 1, false));
            }

            // Pass 1: backward coarse recursion over round boundaries.
            e_h_start.fill(0.0);
            let mut next_eh = 0.0f32;
            let mut next_anchor_actor = inp.boot_actors[i];
            let mut has_next_seg = false;
            for &(s_m, e_m, ends_done) in segs.iter().rev() {
                let anchor_actor = inp.actor_id_buf[s_m * n + i];
                let mut r_h = 0.0f32;
                let mut g_pow = 1.0f32;
                for t in s_m..=e_m {
                    let sgn = if inp.actor_id_buf[t * n + i] == anchor_actor {
                        1.0
                    } else {
                        -1.0
                    };
                    r_h += g_pow * sgn * deltas[t];
                    g_pow *= inp.gamma;
                }
                let seg_eh = if ends_done || !has_next_seg {
                    r_h
                } else {
                    let seg_sign = if next_anchor_actor == anchor_actor {
                        1.0
                    } else {
                        -1.0
                    };
                    r_h + g_pow * mg_lambda_coarse * seg_sign * next_eh
                };
                e_h_start[s_m] = seg_eh;
                next_eh = seg_eh;
                next_anchor_actor = anchor_actor;
                has_next_seg = true;
            }

            // Pass 2: backward Turn-Clock fine prolongation + exact z_targets & MC grounding.
            let mut carry = 0.0f32;
            let mut grounded = false;
            for t in (0..t_steps).rev() {
                let idx = t * n + i;
                let is_done = inp.done_buf[idx] != 0;
                if is_done {
                    grounded = true;
                }
                grounded_buf[idx] = u8::from(grounded);
                let sa = same_act[t];
                let sign = if sa { 1.0 } else { -1.0 };
                if is_done {
                    carry = deltas[t];
                } else if is_rb[t] {
                    // Cross-round boundary: inject coarse-grid round residual `e_H[t+1]` (0 at T).
                    let eh_next = if t + 1 < t_steps {
                        e_h_start[t + 1]
                    } else {
                        0.0
                    };
                    carry = deltas[t] + inp.gamma * mg_lambda_coarse * sign * eh_next;
                } else {
                    // Intra-round Turn-Clock: same-actor chain -> lambda=1.0 (zero dilution); turn switch -> lambda_fine.
                    let lam_step = if sa { 1.0 } else { mg_lambda_fine };
                    carry = deltas[t] + inp.gamma * lam_step * sign * carry;
                }
                advantages[idx] = carry;
                returns[idx] = carry + inp.val_buf[idx];

                z_targets[idx] = if is_done {
                    let w = inp.winner_buf[idx];
                    if w == inp.actor_id_buf[idx] {
                        1.0
                    } else if w == 1u8.wrapping_sub(inp.actor_id_buf[idx]) {
                        0.0
                    } else {
                        0.5
                    }
                } else {
                    let z_next = if t == t_steps - 1 {
                        inp.next_pwins[i].clamp(0.0, 1.0)
                    } else {
                        z_targets[(t + 1) * n + i]
                    };
                    if sa { z_next } else { 1.0 - z_next }
                };
            }
        }
    } else {
        for t in (0..t_steps).rev() {
            let row = t * n;
            for (i, gae_slot) in last_gae.iter_mut().enumerate() {
                let idx = row + i;
                let is_done = inp.done_buf[idx] != 0;
                if is_done {
                    is_mc_grounded[i] = true;
                }
                grounded_buf[idx] = u8::from(is_mc_grounded[i]);
                let non_term = if is_done { 0.0 } else { 1.0 };
                let (nv, na) = if t == t_steps - 1 {
                    (inp.next_vals[i], inp.boot_actors[i])
                } else {
                    (
                        inp.val_buf[(t + 1) * n + i],
                        inp.actor_id_buf[(t + 1) * n + i],
                    )
                };
                let same_actor = na == inp.actor_id_buf[idx];
                let sign = if same_actor { 1.0 } else { -1.0 };
                let delta = inp.rew_buf[idx] + inp.gamma * non_term * sign * nv - inp.val_buf[idx];
                *gae_slot = delta + inp.gamma * inp.gae_lambda * non_term * sign * (*gae_slot);
                advantages[idx] = *gae_slot;
                returns[idx] = *gae_slot + inp.val_buf[idx];

                z_targets[idx] = if is_done {
                    let w = inp.winner_buf[idx];
                    if w == inp.actor_id_buf[idx] {
                        1.0
                    } else if w == 1u8.wrapping_sub(inp.actor_id_buf[idx]) {
                        0.0
                    } else {
                        0.5
                    }
                } else {
                    let z_next = if t == t_steps - 1 {
                        inp.next_pwins[i].clamp(0.0, 1.0)
                    } else {
                        z_targets[(t + 1) * n + i]
                    };
                    if same_actor { z_next } else { 1.0 - z_next }
                };
            }
        }
    }

    // Backward scan KataGo End-of-Round (EOR) auxiliary targets per environment
    for i in 0..n {
        let mut eor_valid = false;
        let mut eor_hp_diff_p0 = 0i16;
        let mut eor_alive_bits = 0x3Fu8;
        for t in (0..t_steps).rev() {
            let idx = t * n + i;
            if inp.done_buf[idx] != 0 {
                eor_valid = true;
                eor_hp_diff_p0 = inp.fin_hp_diff_buf[idx];
                eor_alive_bits = inp.fin_alive_buf[idx];
            } else {
                let next_round = if t == t_steps - 1 {
                    inp.boot_rounds[i]
                } else {
                    inp.cur_round_buf[(t + 1) * n + i]
                };
                if next_round > inp.cur_round_buf[idx] {
                    eor_valid = true;
                    if t == t_steps - 1 {
                        eor_hp_diff_p0 = inp.boot_hp_diff[i];
                        eor_alive_bits = inp.boot_alive[i];
                    } else {
                        eor_hp_diff_p0 = inp.cur_hp_diff_buf[(t + 1) * n + i];
                        eor_alive_bits = inp.cur_alive_buf[(t + 1) * n + i];
                    }
                }
            }
            if eor_valid && inp.cur_round_buf[idx] >= 1 {
                let actor = inp.actor_id_buf[idx];
                let (cur_hp_me, eor_hp_me, cur_my_al, cur_opp_al, eor_my_al, eor_opp_al) =
                    if actor == 0 {
                        (
                            inp.cur_hp_diff_buf[idx],
                            eor_hp_diff_p0,
                            inp.cur_alive_buf[idx] & 0x7,
                            (inp.cur_alive_buf[idx] >> 3) & 0x7,
                            eor_alive_bits & 0x7,
                            (eor_alive_bits >> 3) & 0x7,
                        )
                    } else {
                        (
                            -inp.cur_hp_diff_buf[idx],
                            -eor_hp_diff_p0,
                            (inp.cur_alive_buf[idx] >> 3) & 0x7,
                            inp.cur_alive_buf[idx] & 0x7,
                            (eor_alive_bits >> 3) & 0x7,
                            eor_alive_bits & 0x7,
                        )
                    };
                aux_valid_buf[idx] = 1.0;
                aux_eor_hp_buf[idx] = ((eor_hp_me - cur_hp_me) as f32 / 10.0).clamp(-3.0, 3.0);
                out.aux_eor_ko[idx * 2] = if (cur_my_al & !eor_my_al) != 0 {
                    1.0
                } else {
                    0.0
                };
                out.aux_eor_ko[idx * 2 + 1] = if (cur_opp_al & !eor_opp_al) != 0 {
                    1.0
                } else {
                    0.0
                };
                for ci in 0..3 {
                    out.aux_char_surv[idx * 6 + ci] = if (eor_my_al & (1 << ci)) != 0 {
                        1.0
                    } else {
                        0.0
                    };
                    out.aux_char_surv[idx * 6 + 3 + ci] = if (eor_opp_al & (1 << ci)) != 0 {
                        1.0
                    } else {
                        0.0
                    };
                }
            } else {
                aux_valid_buf[idx] = 0.0;
                aux_eor_hp_buf[idx] = 0.0;
                out.aux_eor_ko[idx * 2] = 0.0;
                out.aux_eor_ko[idx * 2 + 1] = 0.0;
                out.aux_char_surv[idx * 6..idx * 6 + 6].fill(0.0);
            }
        }
    }

    let mut brier_sum = 0.0f32;
    let mut lm_sum = 0.0f32;
    let mut adv_sum = 0.0f32;
    let mut adv_sum_seat = [0.0f32; 2];
    let mut lm_sum_seat = [0.0f32; 2];
    let mut mc_cnt = 0.0f32;
    let mut boot_cnt = 0.0f32;
    let mut mc_brier_sum = 0.0f32;
    let mut boot_brier_sum = 0.0f32;
    let mut mc_ll_sum = 0.0f32;
    let mut mc_r02_sum = 0.0f32;
    let mut mc_r02_cnt = 0.0f32;
    let mut mc_r3p_sum = 0.0f32;
    let mut mc_r3p_cnt = 0.0f32;
    let mut mc_cnt_seat = [0.0f32; 2];
    let mut mc_brier_seat = [0.0f32; 2];
    let mut mc_bias_seat = [0.0f32; 2];
    let mut adv_sum_sp = 0.0f32;
    let mut sp_cnt = 0.0f32;
    let mut adv_sum_pfsp = 0.0f32;
    let mut pfsp_cnt = 0.0f32;
    let mut mc_cnt_sp = 0.0f32;
    let mut mc_brier_sp = 0.0f32;
    let mut mc_bias_sp = 0.0f32;
    for i in 0..batch_total {
        let lm = inp.learner_mask_buf[i];
        let seat = usize::from(inp.actor_id_buf[i] & 1);
        let is_sp = inp.sp_mask_buf[i] > 0.5;
        adv_sum += advantages[i] * lm;
        lm_sum += lm;
        if lm > 0.5 {
            adv_sum_seat[seat] += advantages[i];
            lm_sum_seat[seat] += 1.0;
            if is_sp {
                adv_sum_sp += advantages[i];
                sp_cnt += 1.0;
            } else {
                adv_sum_pfsp += advantages[i];
                pfsp_cnt += 1.0;
            }
            let p = inp.pwin_buf[i];
            let z = z_targets[i];
            let d = p - z;
            let sq = d * d;
            brier_sum += sq;
            if grounded_buf[i] != 0 {
                mc_cnt += 1.0;
                mc_brier_sum += sq;
                let pc = p.clamp(1e-6, 1.0 - 1e-6);
                mc_ll_sum += -(z * pc.ln() + (1.0 - z) * (1.0 - pc).ln());
                if inp.cur_round_buf[i] <= 2 {
                    mc_r02_sum += sq;
                    mc_r02_cnt += 1.0;
                } else {
                    mc_r3p_sum += sq;
                    mc_r3p_cnt += 1.0;
                }
                mc_cnt_seat[seat] += 1.0;
                mc_brier_seat[seat] += sq;
                mc_bias_seat[seat] += d;
                if is_sp {
                    mc_cnt_sp += 1.0;
                    mc_brier_sp += sq;
                    mc_bias_sp += d;
                }
            } else {
                boot_cnt += 1.0;
                boot_brier_sum += sq;
            }
        }
    }
    let lm_denom = lm_sum.max(1.0);
    let adv_mean = adv_sum / lm_denom;
    let adv_mean_sp = if sp_cnt > 0.0 {
        adv_sum_sp / sp_cnt
    } else {
        0.0
    };
    let adv_mean_pfsp = if pfsp_cnt > 0.0 {
        adv_sum_pfsp / pfsp_cnt
    } else {
        0.0
    };
    // Guard H3: single-group batches (100% SP or 100% PFSP) fall back bit-identically.
    let use_strat = stratify_adv_by_sp && sp_cnt > 0.0 && pfsp_cnt > 0.0;
    let mut adv_var_sum = 0.0f32;
    for i in 0..batch_total {
        let lm = inp.learner_mask_buf[i];
        let mu = if use_strat {
            if inp.sp_mask_buf[i] > 0.5 {
                adv_mean_sp
            } else {
                adv_mean_pfsp
            }
        } else {
            adv_mean
        };
        let d = advantages[i] - mu;
        adv_var_sum += d * d * lm;
    }
    let adv_std = (adv_var_sum / lm_denom + 1e-8).sqrt();
    let mut ema_adv_std = inp.ema_adv_std;
    if adv_std.is_finite() && adv_std > 1e-6 {
        ema_adv_std = EMA_ADV_DECAY * ema_adv_std + (1.0 - EMA_ADV_DECAY) * adv_std;
    }
    let adv_scale = ema_adv_std.clamp(ADV_SCALE_MIN, ADV_SCALE_MAX);
    let pwin_brier = brier_sum / lm_denom;
    let mc_grounded_frac = mc_cnt / lm_denom;
    let pwin_brier_mc = if mc_cnt > 0.0 {
        mc_brier_sum / mc_cnt
    } else {
        0.0
    };
    let pwin_brier_boot = if boot_cnt > 0.0 {
        boot_brier_sum / boot_cnt
    } else {
        0.0
    };
    let pwin_brier_mc_r0_2 = if mc_r02_cnt > 0.0 {
        mc_r02_sum / mc_r02_cnt
    } else {
        0.0
    };
    let pwin_brier_mc_r3p = if mc_r3p_cnt > 0.0 {
        mc_r3p_sum / mc_r3p_cnt
    } else {
        0.0
    };
    let pwin_log_loss_mc = if mc_cnt > 0.0 {
        mc_ll_sum / mc_cnt
    } else {
        0.0
    };
    let adv_mean_s0 = if lm_sum_seat[0] > 0.0 {
        adv_sum_seat[0] / lm_sum_seat[0]
    } else {
        0.0
    };
    let adv_mean_s1 = if lm_sum_seat[1] > 0.0 {
        adv_sum_seat[1] / lm_sum_seat[1]
    } else {
        0.0
    };
    let pwin_bias_s0 = if mc_cnt_seat[0] > 0.0 {
        mc_bias_seat[0] / mc_cnt_seat[0]
    } else {
        0.0
    };
    let pwin_bias_s1 = if mc_cnt_seat[1] > 0.0 {
        mc_bias_seat[1] / mc_cnt_seat[1]
    } else {
        0.0
    };
    let mc_brier_s0 = if mc_cnt_seat[0] > 0.0 {
        mc_brier_seat[0] / mc_cnt_seat[0]
    } else {
        0.0
    };
    let mc_brier_s1 = if mc_cnt_seat[1] > 0.0 {
        mc_brier_seat[1] / mc_cnt_seat[1]
    } else {
        0.0
    };
    let pwin_brier_mc_sp = if mc_cnt_sp > 0.0 {
        mc_brier_sp / mc_cnt_sp
    } else {
        0.0
    };
    let pwin_bias_sp = if mc_cnt_sp > 0.0 {
        mc_bias_sp / mc_cnt_sp
    } else {
        0.0
    };

    hl_gauss_targets_into(&returns, out.hl_targets);
    let pack_row = |i: usize, dst: &mut [f32]| {
        let lm = inp.learner_mask_buf[i];
        let scope_mean = if use_strat {
            if inp.sp_mask_buf[i] > 0.5 {
                adv_mean_sp
            } else {
                adv_mean_pfsp
            }
        } else {
            adv_mean
        };
        let norm_adv = if lm > 0.5 {
            (advantages[i] - scope_mean) / adv_scale
        } else {
            0.0
        };
        dst[0] = inp.logp_buf[i];
        dst[1] = inp.val_buf[i];
        dst[2] = norm_adv;
        dst[3] = returns[i];
        dst[4] = z_targets[i];
        dst[5] = lm;
        dst[6] = inp.sp_mask_buf[i];
        dst[7] = aux_valid_buf[i];
        dst[8] = aux_eor_hp_buf[i];
    };
    if batch_total >= 4096 {
        const CHUNK_ROWS: usize = 512;
        out.packed_targets
            .par_chunks_mut(CHUNK_ROWS * 9)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let start = ci * CHUNK_ROWS;
                let count = chunk.len() / 9;
                for j in 0..count {
                    pack_row(start + j, &mut chunk[j * 9..(j + 1) * 9]);
                }
            });
    } else {
        for i in 0..batch_total {
            pack_row(i, &mut out.packed_targets[i * 9..(i + 1) * 9]);
        }
    }

    GaeTargetsSummary {
        ema_adv_std,
        adv_scale,
        pwin_brier,
        adv_std,
        mc_grounded_frac,
        pwin_brier_mc,
        pwin_brier_boot,
        pwin_brier_mc_r0_2,
        pwin_brier_mc_r3p,
        pwin_log_loss_mc,
        adv_mean_s0,
        adv_mean_s1,
        pwin_bias_s0,
        pwin_bias_s1,
        mc_brier_s0,
        mc_brier_s1,
        adv_mean_sp,
        adv_mean_pfsp,
        pwin_brier_mc_sp,
        pwin_bias_sp,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_mc_grounded_brier_from_bootstrap_and_tracks_per_seat() {
        // n=2 envs, t=2 steps. Env 0 finishes at t=1 (seat 0 wins -> z=1 for t=1, z=1 for t=0).
        // Env 1 never finishes (pure bootstrap off next_pwins=0.5).
        let n = 2;
        let t = 2;
        let bt = n * t;
        let val = vec![0.0f32; bt];
        let pwin = vec![0.5f32, 0.5, 0.5, 0.5];
        let logp = vec![-0.1f32; bt];
        let rew = vec![0.0f32, 0.0, 1.0, 0.0];
        let done = vec![0u8, 0, 1, 0];
        let winner = vec![255u8, 255, 0, 255];
        let actor_id = vec![0u8, 1, 0, 1];
        let lm = vec![1.0f32; bt];
        let sp = vec![1.0f32; bt];
        let cur_round = vec![1u16, 1, 3, 2];
        let cur_hp = vec![0i16; bt];
        let cur_alive = vec![0x3Fu8; bt];
        let fin_hp = vec![0i16; bt];
        let fin_alive = vec![0x3Fu8; bt];
        let next_vals = vec![0.0f32; n];
        let next_pwins = vec![0.5f32; n];
        let boot_actors = vec![0u8, 1];
        let boot_rounds = vec![3u16, 2];
        let boot_hp = vec![0i16; n];
        let boot_alive = vec![0x3Fu8; n];
        let mut packed = vec![0.0f32; bt * 9];
        let mut hl = vec![0.0f32; bt * HL_NUM_BINS];
        let mut ko = vec![0.0f32; bt * 2];
        let mut surv = vec![0.0f32; bt * 6];
        let s = compute_gae_eor_hl_targets(
            GaeTargetsInput {
                n,
                t_steps: t,
                gamma: 1.0,
                gae_lambda: 0.95,
                ema_adv_std: 0.5,
                val_buf: &val,
                pwin_buf: &pwin,
                logp_buf: &logp,
                rew_buf: &rew,
                done_buf: &done,
                winner_buf: &winner,
                actor_id_buf: &actor_id,
                learner_mask_buf: &lm,
                sp_mask_buf: &sp,
                cur_round_buf: &cur_round,
                cur_hp_diff_buf: &cur_hp,
                cur_alive_buf: &cur_alive,
                fin_hp_diff_buf: &fin_hp,
                fin_alive_buf: &fin_alive,
                next_vals: &next_vals,
                next_pwins: &next_pwins,
                boot_actors: &boot_actors,
                boot_rounds: &boot_rounds,
                boot_hp_diff: &boot_hp,
                boot_alive: &boot_alive,
            },
            GaeTargetsOutput {
                packed_targets: &mut packed,
                hl_targets: &mut hl,
                aux_eor_ko: &mut ko,
                aux_char_surv: &mut surv,
            },
        );
        assert!((s.mc_grounded_frac - 0.5).abs() < 1e-6);
        // Env 0 has p=0.5 vs z=1.0 -> sq=0.25; Env 1 has p=0.5 vs z=0.5 -> sq=0.0.
        assert!((s.pwin_brier_mc - 0.25).abs() < 1e-6);
        assert!(s.pwin_brier_boot < 1e-6);
        assert!((s.pwin_brier - 0.125).abs() < 1e-6);
        assert!((s.pwin_brier_mc_r0_2 - 0.25).abs() < 1e-6);
        assert!((s.pwin_brier_mc_r3p - 0.25).abs() < 1e-6);
        assert!(s.adv_mean_s0 > s.adv_mean_s1);
        assert!((s.pwin_bias_s0 + 0.5).abs() < 1e-6);
    }

    #[test]
    fn mg_turnclock_gae_recovers_exact_mc_at_lambda_one_and_preserves_combo_credit() {
        // 1 env, 6 steps across 2 rounds:
        // R1: actor 0 plays 3 consecutive fast actions (t=0,1,2), then actor 1 plays (t=3, end of R1)
        // R2: actor 0 plays (t=4), then actor 0 wins at t=5 (done=1, rew=+1.0)
        let n = 1usize;
        let t_steps = 6usize;
        let bt = n * t_steps;
        let val = [0.1f32, 0.2, 0.3, -0.2, 0.4, 0.5];
        let pwin = [0.5f32; 6];
        let logp = [-0.5f32; 6];
        let rew = [0.0f32, 0.0, 0.0, 0.0, 0.0, 1.0];
        let done = [0u8, 0, 0, 0, 0, 1];
        let winner = [255u8, 255, 255, 255, 255, 0];
        let actor = [0u8, 0, 0, 1, 0, 0];
        let lm = [1.0f32; 6];
        let sp = [1.0f32; 6];
        let cur_round = [1u16, 1, 1, 1, 2, 2];
        let cur_hp = [0i16; 6];
        let cur_alive = [0x3Fu8; 6];
        let fin_hp = [0i16; 6];
        let fin_alive = [0x3Fu8; 6];
        let next_vals = [0.0f32];
        let next_pwins = [0.5f32];
        let boot_actors = [0u8];
        let boot_rounds = [2u16];
        let boot_hp = [0i16];
        let boot_alive = [0x3Fu8];

        let mut packed_mc = vec![0.0f32; bt * 9];
        let mut hl = vec![0.0f32; bt * HL_NUM_BINS];
        let mut ko = vec![0.0f32; bt * 2];
        let mut surv = vec![0.0f32; bt * 6];
        compute_gae_eor_hl_targets_opts(
            GaeTargetsInput {
                n,
                t_steps,
                gamma: 1.0,
                gae_lambda: 0.95,
                ema_adv_std: 0.5,
                val_buf: &val,
                pwin_buf: &pwin,
                logp_buf: &logp,
                rew_buf: &rew,
                done_buf: &done,
                winner_buf: &winner,
                actor_id_buf: &actor,
                learner_mask_buf: &lm,
                sp_mask_buf: &sp,
                cur_round_buf: &cur_round,
                cur_hp_diff_buf: &cur_hp,
                cur_alive_buf: &cur_alive,
                fin_hp_diff_buf: &fin_hp,
                fin_alive_buf: &fin_alive,
                next_vals: &next_vals,
                next_pwins: &next_pwins,
                boot_actors: &boot_actors,
                boot_rounds: &boot_rounds,
                boot_hp_diff: &boot_hp,
                boot_alive: &boot_alive,
            },
            GaeTargetsOutput {
                packed_targets: &mut packed_mc,
                hl_targets: &mut hl,
                aux_eor_ko: &mut ko,
                aux_char_surv: &mut surv,
            },
            true,
            1.0,
            1.0,
        );
        // At lambda_coarse=1.0, lambda_fine=1.0, gamma=1.0, returns must equal exact MC (+1 for P0, -1 for P1)
        for t in 0..t_steps {
            let ret = packed_mc[t * 9 + 3];
            let exp = if actor[t] == 0 { 1.0 } else { -1.0 };
            assert!(
                (ret - exp).abs() < 1e-5,
                "t={t} expected exact MC return {exp}, got {ret}"
            );
        }

        // Now with MG-TurnClock (0.99, 0.92): t=0,1,2 are same-actor fast chain so return[0] == return[1] == return[2]
        let mut packed_mg = vec![0.0f32; bt * 9];
        compute_gae_eor_hl_targets_opts(
            GaeTargetsInput {
                n,
                t_steps,
                gamma: 1.0,
                gae_lambda: 0.95,
                ema_adv_std: 0.5,
                val_buf: &val,
                pwin_buf: &pwin,
                logp_buf: &logp,
                rew_buf: &rew,
                done_buf: &done,
                winner_buf: &winner,
                actor_id_buf: &actor,
                learner_mask_buf: &lm,
                sp_mask_buf: &sp,
                cur_round_buf: &cur_round,
                cur_hp_diff_buf: &cur_hp,
                cur_alive_buf: &cur_alive,
                fin_hp_diff_buf: &fin_hp,
                fin_alive_buf: &fin_alive,
                next_vals: &next_vals,
                next_pwins: &next_pwins,
                boot_actors: &boot_actors,
                boot_rounds: &boot_rounds,
                boot_hp_diff: &boot_hp,
                boot_alive: &boot_alive,
            },
            GaeTargetsOutput {
                packed_targets: &mut packed_mg,
                hl_targets: &mut hl,
                aux_eor_ko: &mut ko,
                aux_char_surv: &mut surv,
            },
            true,
            0.99,
            0.92,
        );
        // Zero dilution across same-actor fast chain t=0,1,2: all share exact same return target!
        let r0 = packed_mg[3];
        let r1 = packed_mg[9 + 3];
        let r2 = packed_mg[18 + 3];
        assert!(
            (r0 - r1).abs() < 1e-5 && (r1 - r2).abs() < 1e-5,
            "r0={r0} r1={r1} r2={r2}"
        );
    }

    #[test]
    fn stratify_adv_by_sp_zeroes_group_means_and_removes_between_group_std() {
        // 4 terminal 1-step envs: 2 SP (adv = -1, +1 -> mean 0) and 2 PFSP (adv = +9, +11 -> mean +10).
        let n = 4;
        let t = 1;
        let bt = n * t;
        let val = vec![0.0f32; bt];
        let pwin = vec![0.5f32; bt];
        let logp = vec![-0.1f32; bt];
        let rew = vec![-1.0f32, 1.0, 9.0, 11.0];
        let done = vec![1u8; bt];
        let winner = vec![0u8; bt];
        let actor = vec![0u8; bt];
        let lm = vec![1.0f32; bt];
        let sp = vec![1.0f32, 1.0, 0.0, 0.0];
        let cur_round = vec![3u16; bt];
        let cur_hp = vec![0i16; bt];
        let cur_alive = vec![0x3Fu8; bt];
        let fin_hp = vec![0i16; bt];
        let fin_alive = vec![0x3Fu8; bt];
        let next_vals = vec![0.0f32; n];
        let next_pwins = vec![0.5f32; n];
        let boot_actors = vec![0u8; n];
        let boot_rounds = vec![3u16; n];
        let boot_hp = vec![0i16; n];
        let boot_alive = vec![0x3Fu8; n];

        let run = |strat: bool, sp_override: &[f32]| {
            let mut packed = vec![0.0f32; bt * 9];
            let mut hl = vec![0.0f32; bt * HL_NUM_BINS];
            let mut ko = vec![0.0f32; bt * 2];
            let mut surv = vec![0.0f32; bt * 6];
            let s = compute_gae_eor_hl_targets_full(
                GaeTargetsInput {
                    n,
                    t_steps: t,
                    gamma: 1.0,
                    gae_lambda: 0.95,
                    ema_adv_std: 1.0,
                    val_buf: &val,
                    pwin_buf: &pwin,
                    logp_buf: &logp,
                    rew_buf: &rew,
                    done_buf: &done,
                    winner_buf: &winner,
                    actor_id_buf: &actor,
                    learner_mask_buf: &lm,
                    sp_mask_buf: sp_override,
                    cur_round_buf: &cur_round,
                    cur_hp_diff_buf: &cur_hp,
                    cur_alive_buf: &cur_alive,
                    fin_hp_diff_buf: &fin_hp,
                    fin_alive_buf: &fin_alive,
                    next_vals: &next_vals,
                    next_pwins: &next_pwins,
                    boot_actors: &boot_actors,
                    boot_rounds: &boot_rounds,
                    boot_hp_diff: &boot_hp,
                    boot_alive: &boot_alive,
                },
                GaeTargetsOutput {
                    packed_targets: &mut packed,
                    hl_targets: &mut hl,
                    aux_eor_ko: &mut ko,
                    aux_char_surv: &mut surv,
                },
                false,
                0.99,
                0.92,
                strat,
            );
            (s, packed)
        };

        let (s_pool, p_pool) = run(false, &sp);
        let (s_strat, p_strat) = run(true, &sp);
        assert!(0.5 * (p_pool[2] + p_pool[9 + 2]) < -0.5);
        assert!((s_strat.adv_mean_sp - 0.0).abs() < 1e-6);
        assert!((s_strat.adv_mean_pfsp - 10.0).abs() < 1e-6);
        assert!((s_strat.adv_std - 1.0).abs() < 1e-5);
        assert!(s_pool.adv_std > 4.0);
        assert!((0.5 * (p_strat[2] + p_strat[9 + 2])).abs() < 1e-6);
        assert!((0.5 * (p_strat[18 + 2] + p_strat[27 + 2])).abs() < 1e-6);

        // Single-group fallback: 100% SP must be bit-identical regardless of flag.
        let all_sp = vec![1.0f32; bt];
        let (s0, p0) = run(false, &all_sp);
        let (s1, p1) = run(true, &all_sp);
        assert_eq!(s0.adv_std.to_bits(), s1.adv_std.to_bits());
        assert_eq!(p0, p1);
    }
}
