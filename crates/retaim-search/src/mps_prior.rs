// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// R0-contracted U(1) x Z_2 Non-Negative Matrix Product State (MPS) Deck Prior.
//
// Enforces exact U(1) 30-card count conservation (`sum_k n_k == 30`) and exact Z_2
// Arcane Legend conservation (`sum_{k in Legends} n_k <= 1`) over the action-card chain.
// Placing all Arcane Legend sites contiguously at `[0..n_legend_sites)` allows the Z_2
// charge `ell in {0, 1}` to collapse directly onto `q in {0, 1}` before the non-legend
// tail, halving DP state size with zero approximation.
//
// Illegal sites for a given 3-character opponent team are pre-contracted once at Round 0:
//     M_tilde^{[j]}(n) = u_n^{[k_j]} * W^{[k_j]}(n) * prod_{r = k_j + 1}^{k_{j+1} - 1} W^{[r]}(0)
// preserving exact normalization `Z` and exact conditional marginals `P(n_k | S, T)` under
// exact hypergeometric observation weights `C(n_k, s_k) * 1[n_k >= s_k]`.

use retaim_core::rng::MinStdRng;
use retaim_core::types::OfficialId;

/// Default bond dimension `chi = 8` (validated sweet spot on held-out trios & joint NLL).
pub const MPS_CHI: usize = 8;
/// Official deck size (`U(1)` conserved total card count).
pub const DECK_SIZE: usize = 30;
/// Number of `U(1)` cumulative count states (`0..=30`).
pub const Q_STATES: usize = DECK_SIZE + 1;

/// Bond-space vector of dimension `MPS_CHI`.
pub type BondVec = [f32; MPS_CHI];
/// Row-major bond transfer matrix (`m[row][col]`) of shape `[MPS_CHI, MPS_CHI]`.
pub type BondMat = [[f32; MPS_CHI]; MPS_CHI];

const ZERO_VEC: BondVec = [0.0; MPS_CHI];
const ZERO_MAT: BondMat = [[0.0; MPS_CHI]; MPS_CHI];

#[inline]
const fn eye_mat() -> BondMat {
    let mut m = ZERO_MAT;
    let mut i = 0;
    while i < MPS_CHI {
        m[i][i] = 1.0;
        i += 1;
    }
    m
}

/// Matrix-matrix product `C = A * B` for `[MPS_CHI, MPS_CHI]`.
#[inline]
fn mat_mul(a: &BondMat, b: &BondMat) -> BondMat {
    let mut c = ZERO_MAT;
    for r in 0..MPS_CHI {
        for k in 0..MPS_CHI {
            let ark = a[r][k];
            for col in 0..MPS_CHI {
                c[r][col] += ark * b[k][col];
            }
        }
    }
    c
}

/// Scale matrix `A` by scalar `s`.
#[inline]
fn mat_scale(a: &BondMat, s: f32) -> BondMat {
    let mut out = ZERO_MAT;
    for r in 0..MPS_CHI {
        for c in 0..MPS_CHI {
            out[r][c] = a[r][c] * s;
        }
    }
    out
}

/// Transpose `[MPS_CHI, MPS_CHI]` matrix for contiguous row access in backward sweeps.
#[inline]
fn mat_transpose(a: &BondMat) -> BondMat {
    let mut out = ZERO_MAT;
    for r in 0..MPS_CHI {
        for c in 0..MPS_CHI {
            out[c][r] = a[r][c];
        }
    }
    out
}

/// Vector-matrix product `dst += scale * (v * M)` (`v: [1, chi]`, `M: [chi, chi]`).
#[inline(always)]
fn vec_mat_mul_add(v: &BondVec, m: &BondMat, scale: f32, dst: &mut BondVec) {
    for r in 0..MPS_CHI {
        let vr = v[r] * scale;
        let row = &m[r];
        for c in 0..MPS_CHI {
            dst[c] += vr * row[c];
        }
    }
}

/// Vector-matrix product `out = v * M`.
#[inline(always)]
fn vec_mat_mul(v: &BondVec, m: &BondMat) -> BondVec {
    let mut out = ZERO_VEC;
    vec_mat_mul_add(v, m, 1.0, &mut out);
    out
}

/// Bilinear contraction `(v * M) . u`.
#[inline(always)]
fn vec_mat_dot(v: &BondVec, m: &BondMat, u: &BondVec) -> f32 {
    let tmp = vec_mat_mul(v, m);
    let mut sum = 0.0f32;
    for c in 0..MPS_CHI {
        sum += tmp[c] * u[c];
    }
    sum
}

#[inline(always)]
fn max_abs_vec(v: &BondVec) -> f32 {
    let mut m = 0.0f32;
    for &x in v {
        if x > m {
            m = x;
        }
    }
    m
}

/// Shared non-negative site transfer matrices for one obtainable action card.
#[derive(Clone, Debug)]
pub struct MpsSiteCore {
    pub official_id: OfficialId,
    pub max_copies: u8,
    pub is_legend: bool,
    pub w0: BondMat,
    pub w1: BondMat,
    pub w2: BondMat,
}

/// Full-vocabulary `U(1) x Z_2` Non-Negative MPS model.
/// All Arcane Legend sites MUST occupy `[0..n_legend_sites)`.
#[derive(Clone, Debug)]
pub struct U1Z2MpsModel {
    pub sites: Vec<MpsSiteCore>,
    pub n_legend_sites: usize,
}

/// One legal site after Round-0 illegal-site pre-contraction.
/// Stores both `m*` and pre-transposed `m*_t` so forward and backward sweeps both stream row-major.
#[derive(Clone, Debug)]
pub struct R0ContractedSite {
    pub site_idx: usize,
    pub official_id: OfficialId,
    pub max_copies: u8,
    pub m0: BondMat,
    pub m1: BondMat,
    pub m2: BondMat,
    m0_t: BondMat,
    m1_t: BondMat,
    m2_t: BondMat,
}

/// Compact legal-only R0-contracted chain cached once per opponent team at Round 0.
#[derive(Clone, Debug)]
pub struct R0ContractedChain {
    pub v_left: BondVec,
    pub lead_leg: BondMat,
    pub leg_sites: Vec<R0ContractedSite>,
    pub lead_non: BondMat,
    lead_non_t: BondMat,
    pub non_sites: Vec<R0ContractedSite>,
    pub total_sites: usize,
}

/// Reusable scratch buffers for zero-allocation repeated forward-backward sweeps.
#[derive(Clone, Debug, Default)]
pub struct MpsSweepScratch {
    alpha_leg: Vec<[BondVec; 2]>,
    alpha_non: Vec<[BondVec; Q_STATES]>,
    beta_non: Vec<[BondVec; Q_STATES]>,
    beta_leg: Vec<[BondVec; 2]>,
    leg_c0: Vec<f32>,
    leg_c1: Vec<f32>,
    non_c0: Vec<f32>,
    non_c1: Vec<f32>,
    non_c2: Vec<f32>,
    leg_seen: Vec<u8>,
    non_seen: Vec<u8>,
}

/// Exact conditional marginals returned by [`R0ContractedChain::forward_backward`].
#[derive(Clone, Debug)]
pub struct MpsPosteriorMarginals {
    /// Per-site exact conditional probabilities `[P(n=0|S), P(n=1|S), P(n=2|S)]`.
    pub p_copies: Vec<[f32; 3]>,
    /// Per-site exact expected remaining unseen copies `E[n_k - s_k | S]` (sums to `30 - K_seen`).
    pub exp_remaining: Vec<f32>,
    /// Exact log partition function `ln Z(S, T)` under hypergeometric observation weights.
    pub log_z: f64,
}

impl U1Z2MpsModel {
    /// Pre-contract all illegal sites for an opponent team at Round 0:
    /// `M_tilde^{[j]}(n) = u_n^{[k_j]} * W^{[k_j]}(n) * prod_{r = k_j + 1}^{k_{j+1} - 1} W^{[r]}(0)`.
    pub fn precontract_r0(
        &self,
        v_left: BondVec,
        legal_mask: &[bool],
        u1: &[f32],
        u2: &[f32],
    ) -> R0ContractedChain {
        let total = self.sites.len();
        debug_assert_eq!(legal_mask.len(), total);
        debug_assert_eq!(u1.len(), total);
        debug_assert_eq!(u2.len(), total);

        let contract_block = |start: usize, end: usize| -> (BondMat, Vec<R0ContractedSite>) {
            let leg_indices: Vec<usize> = (start..end).filter(|&k| legal_mask[k]).collect();
            let mut lead = eye_mat();
            let first = leg_indices.first().copied().unwrap_or(end);
            for site in &self.sites[start..first] {
                lead = mat_mul(&lead, &site.w0);
            }
            let mut out = Vec::with_capacity(leg_indices.len());
            for (idx, &kj) in leg_indices.iter().enumerate() {
                let nxt_k = leg_indices.get(idx + 1).copied().unwrap_or(end);
                let mut tail = eye_mat();
                for site in &self.sites[(kj + 1)..nxt_k] {
                    tail = mat_mul(&tail, &site.w0);
                }
                let core = &self.sites[kj];
                let m0 = mat_mul(&core.w0, &tail);
                let m1 = mat_mul(&mat_scale(&core.w1, u1[kj]), &tail);
                let m2 = if core.max_copies >= 2 {
                    mat_mul(&mat_scale(&core.w2, u2[kj]), &tail)
                } else {
                    ZERO_MAT
                };
                out.push(R0ContractedSite {
                    site_idx: kj,
                    official_id: core.official_id,
                    max_copies: core.max_copies,
                    m0_t: mat_transpose(&m0),
                    m1_t: mat_transpose(&m1),
                    m2_t: mat_transpose(&m2),
                    m0,
                    m1,
                    m2,
                });
            }
            (lead, out)
        };

        let (lead_leg, leg_sites) = contract_block(0, self.n_legend_sites);
        let (lead_non, non_sites) = contract_block(self.n_legend_sites, total);

        R0ContractedChain {
            v_left,
            lead_leg,
            leg_sites,
            lead_non_t: mat_transpose(&lead_non),
            lead_non,
            non_sites,
            total_sites: total,
        }
    }
}

impl R0ContractedChain {
    #[inline]
    pub fn num_legal_sites(&self) -> usize {
        self.leg_sites.len() + self.non_sites.len()
    }

    fn prepare_hypergeom_weights(
        &self,
        seen_counts: &[(OfficialId, u8)],
        scratch: &mut MpsSweepScratch,
    ) {
        let j_leg = self.leg_sites.len();
        let j_non = self.non_sites.len();

        scratch.leg_c0.resize(j_leg, 1.0);
        scratch.leg_c1.resize(j_leg, 1.0);
        scratch.leg_seen.resize(j_leg, 0);
        scratch.non_c0.resize(j_non, 1.0);
        scratch.non_c1.resize(j_non, 1.0);
        scratch.non_c2.resize(j_non, 1.0);
        scratch.non_seen.resize(j_non, 0);

        let mut leg_observed = 0usize;
        for (j, site) in self.leg_sites.iter().enumerate() {
            let s = seen_counts
                .iter()
                .filter(|&&(oid, _)| oid == site.official_id)
                .map(|&(_, c)| c)
                .fold(0u8, u8::saturating_add)
                .min(1);
            // Under hard Z_2 (<=1 Legend), guard against rare >1 observed-legend decks.
            let eff_s = if s > 0 && leg_observed == 0 {
                leg_observed += 1;
                1
            } else {
                0
            };
            scratch.leg_seen[j] = eff_s;
            scratch.leg_c0[j] = if eff_s >= 1 { 0.0 } else { 1.0 };
            scratch.leg_c1[j] = 1.0;
        }

        for (j, site) in self.non_sites.iter().enumerate() {
            let s = seen_counts
                .iter()
                .filter(|&&(oid, _)| oid == site.official_id)
                .map(|&(_, c)| c)
                .fold(0u8, u8::saturating_add)
                .min(site.max_copies);
            scratch.non_seen[j] = s;
            match s {
                0 => {
                    scratch.non_c0[j] = 1.0;
                    scratch.non_c1[j] = 1.0;
                    scratch.non_c2[j] = if site.max_copies >= 2 { 1.0 } else { 0.0 };
                }
                1 => {
                    scratch.non_c0[j] = 0.0;
                    scratch.non_c1[j] = 1.0;
                    scratch.non_c2[j] = if site.max_copies >= 2 { 2.0 } else { 0.0 };
                }
                _ => {
                    scratch.non_c0[j] = 0.0;
                    scratch.non_c1[j] = 0.0;
                    scratch.non_c2[j] = 1.0;
                }
            }
        }
    }

    fn run_forward_and_backward(
        &self,
        seen_counts: &[(OfficialId, u8)],
        scratch: &mut MpsSweepScratch,
    ) -> f64 {
        self.prepare_hypergeom_weights(seen_counts, scratch);
        let j_leg = self.leg_sites.len();
        let j_non = self.non_sites.len();

        scratch.alpha_leg.resize(j_leg + 1, [ZERO_VEC; 2]);
        scratch.alpha_non.resize(j_non + 1, [ZERO_VEC; Q_STATES]);
        scratch.beta_non.resize(j_non + 1, [ZERO_VEC; Q_STATES]);
        scratch.beta_leg.resize(j_leg + 1, [ZERO_VEC; 2]);

        // --- FORWARD PASS ---
        scratch.alpha_leg[0][0] = vec_mat_mul(&self.v_left, &self.lead_leg);
        scratch.alpha_leg[0][1] = ZERO_VEC;
        let mut log_s = 0.0f64;

        for (j, site) in self.leg_sites.iter().enumerate() {
            let a0 = scratch.alpha_leg[j][0];
            let a1 = scratch.alpha_leg[j][1];
            let c0 = scratch.leg_c0[j];
            let c1 = scratch.leg_c1[j];
            let mut n0 = ZERO_VEC;
            let mut n1 = ZERO_VEC;
            if c0 > 0.0 {
                vec_mat_mul_add(&a0, &site.m0, c0, &mut n0);
                vec_mat_mul_add(&a1, &site.m0, c0, &mut n1);
            }
            if c1 > 0.0 {
                vec_mat_mul_add(&a0, &site.m1, c1, &mut n1);
            }
            let sc = max_abs_vec(&n0).max(max_abs_vec(&n1)).max(1e-30);
            let inv = 1.0 / sc;
            for c in 0..MPS_CHI {
                n0[c] *= inv;
                n1[c] *= inv;
            }
            scratch.alpha_leg[j + 1][0] = n0;
            scratch.alpha_leg[j + 1][1] = n1;
            log_s += f64::from(sc).ln();
        }

        scratch.alpha_non[0] = [ZERO_VEC; Q_STATES];
        scratch.alpha_non[0][0] = vec_mat_mul(&scratch.alpha_leg[j_leg][0], &self.lead_non);
        scratch.alpha_non[0][1] = vec_mat_mul(&scratch.alpha_leg[j_leg][1], &self.lead_non);

        for (j, site) in self.non_sites.iter().enumerate() {
            let c0 = scratch.non_c0[j];
            let c1 = scratch.non_c1[j];
            let c2 = scratch.non_c2[j];
            let mut nxt = [ZERO_VEC; Q_STATES];
            let cur = &scratch.alpha_non[j];
            if c0 > 0.0 {
                for q in 0..Q_STATES {
                    vec_mat_mul_add(&cur[q], &site.m0, c0, &mut nxt[q]);
                }
            }
            if c1 > 0.0 {
                for q in 0..(Q_STATES - 1) {
                    vec_mat_mul_add(&cur[q], &site.m1, c1, &mut nxt[q + 1]);
                }
            }
            if c2 > 0.0 {
                for q in 0..(Q_STATES - 2) {
                    vec_mat_mul_add(&cur[q], &site.m2, c2, &mut nxt[q + 2]);
                }
            }
            let mut sc = 1e-30f32;
            for row in &nxt {
                let m = max_abs_vec(row);
                if m > sc {
                    sc = m;
                }
            }
            let inv = 1.0 / sc;
            for row in &mut nxt {
                for x in row.iter_mut() {
                    *x *= inv;
                }
            }
            scratch.alpha_non[j + 1] = nxt;
            log_s += f64::from(sc).ln();
        }

        let z_end: f64 = scratch.alpha_non[j_non][DECK_SIZE]
            .iter()
            .map(|&x| f64::from(x))
            .sum();
        let log_z = log_s + z_end.max(1e-300).ln();

        // --- BACKWARD PASS ---
        scratch.beta_non[j_non] = [ZERO_VEC; Q_STATES];
        scratch.beta_non[j_non][DECK_SIZE] = [1.0; MPS_CHI];

        for j in (0..j_non).rev() {
            let site = &self.non_sites[j];
            let c0 = scratch.non_c0[j];
            let c1 = scratch.non_c1[j];
            let c2 = scratch.non_c2[j];
            let mut prv = [ZERO_VEC; Q_STATES];
            let nxt = &scratch.beta_non[j + 1];
            if c0 > 0.0 {
                for q in 0..Q_STATES {
                    vec_mat_mul_add(&nxt[q], &site.m0_t, c0, &mut prv[q]);
                }
            }
            if c1 > 0.0 {
                for q in 0..(Q_STATES - 1) {
                    vec_mat_mul_add(&nxt[q + 1], &site.m1_t, c1, &mut prv[q]);
                }
            }
            if c2 > 0.0 {
                for q in 0..(Q_STATES - 2) {
                    vec_mat_mul_add(&nxt[q + 2], &site.m2_t, c2, &mut prv[q]);
                }
            }
            let mut sc = 1e-30f32;
            for row in &prv {
                let m = max_abs_vec(row);
                if m > sc {
                    sc = m;
                }
            }
            let inv = 1.0 / sc;
            for row in &mut prv {
                for x in row.iter_mut() {
                    *x *= inv;
                }
            }
            scratch.beta_non[j] = prv;
        }

        scratch.beta_leg[j_leg][0] = vec_mat_mul(&scratch.beta_non[0][0], &self.lead_non_t);
        scratch.beta_leg[j_leg][1] = vec_mat_mul(&scratch.beta_non[0][1], &self.lead_non_t);
        for j in (0..j_leg).rev() {
            let site = &self.leg_sites[j];
            let b0 = scratch.beta_leg[j + 1][0];
            let b1 = scratch.beta_leg[j + 1][1];
            let c0 = scratch.leg_c0[j];
            let c1 = scratch.leg_c1[j];
            let mut p0 = ZERO_VEC;
            let mut p1 = ZERO_VEC;
            if c0 > 0.0 {
                vec_mat_mul_add(&b0, &site.m0_t, c0, &mut p0);
                vec_mat_mul_add(&b1, &site.m0_t, c0, &mut p1);
            }
            if c1 > 0.0 {
                vec_mat_mul_add(&b1, &site.m1_t, c1, &mut p0);
            }
            let sc = max_abs_vec(&p0).max(max_abs_vec(&p1)).max(1e-30);
            let inv = 1.0 / sc;
            for c in 0..MPS_CHI {
                p0[c] *= inv;
                p1[c] *= inv;
            }
            scratch.beta_leg[j][0] = p0;
            scratch.beta_leg[j][1] = p1;
        }

        log_z
    }

    /// Execute an exact `U(1) x Z_2` conditional forward-backward sweep over the R0-contracted
    /// legal chain and return exact per-site copy marginals, expected remaining copies, and `log_z`.
    pub fn forward_backward(
        &self,
        seen_counts: &[(OfficialId, u8)],
        scratch: &mut MpsSweepScratch,
    ) -> MpsPosteriorMarginals {
        let log_z = self.run_forward_and_backward(seen_counts, scratch);
        let mut p_copies = vec![[1.0f32, 0.0, 0.0]; self.total_sites];
        let mut exp_remaining = vec![0.0f32; self.total_sites];

        for (j, site) in self.leg_sites.iter().enumerate() {
            let c0 = scratch.leg_c0[j];
            let c1 = scratch.leg_c1[j];
            let w0 = if c0 > 0.0 {
                (vec_mat_dot(
                    &scratch.alpha_leg[j][0],
                    &site.m0,
                    &scratch.beta_leg[j + 1][0],
                ) + vec_mat_dot(
                    &scratch.alpha_leg[j][1],
                    &site.m0,
                    &scratch.beta_leg[j + 1][1],
                )) * c0
            } else {
                0.0
            };
            let w1 = if c1 > 0.0 {
                vec_mat_dot(
                    &scratch.alpha_leg[j][0],
                    &site.m1,
                    &scratch.beta_leg[j + 1][1],
                ) * c1
            } else {
                0.0
            };
            let tot = (w0 + w1).max(1e-30);
            let p0 = w0 / tot;
            let p1 = w1 / tot;
            p_copies[site.site_idx] = [p0, p1, 0.0];
            exp_remaining[site.site_idx] = (p1 - f32::from(scratch.leg_seen[j])).max(0.0);
        }

        for (j, site) in self.non_sites.iter().enumerate() {
            let c0 = scratch.non_c0[j];
            let c1 = scratch.non_c1[j];
            let c2 = scratch.non_c2[j];
            let a = &scratch.alpha_non[j];
            let b = &scratch.beta_non[j + 1];
            let mut w0 = 0.0f32;
            if c0 > 0.0 {
                for q in 0..Q_STATES {
                    w0 += vec_mat_dot(&a[q], &site.m0, &b[q]);
                }
                w0 *= c0;
            }
            let mut w1 = 0.0f32;
            if c1 > 0.0 {
                for q in 0..(Q_STATES - 1) {
                    w1 += vec_mat_dot(&a[q], &site.m1, &b[q + 1]);
                }
                w1 *= c1;
            }
            let mut w2 = 0.0f32;
            if c2 > 0.0 {
                for q in 0..(Q_STATES - 2) {
                    w2 += vec_mat_dot(&a[q], &site.m2, &b[q + 2]);
                }
                w2 *= c2;
            }
            let tot = (w0 + w1 + w2).max(1e-30);
            let p0 = w0 / tot;
            let p1 = w1 / tot;
            let p2 = w2 / tot;
            p_copies[site.site_idx] = [p0, p1, p2];
            exp_remaining[site.site_idx] =
                (p1 + 2.0 * p2 - f32::from(scratch.non_seen[j])).max(0.0);
        }

        MpsPosteriorMarginals {
            p_copies,
            exp_remaining,
            log_z,
        }
    }

    /// Exact ancestral left-to-right sampling of remaining unseen cards from `P(n | S, T)`.
    /// Strictly conserves `U(1)` (`len == 30 - K_seen`), `max_copies`, and `Z_2` (`<= 1` Legend)
    /// with zero rejection sampling.
    pub fn sample_exact_remaining(
        &self,
        seen_counts: &[(OfficialId, u8)],
        scratch: &mut MpsSweepScratch,
        rng: &mut MinStdRng,
    ) -> Vec<OfficialId> {
        let _ = self.run_forward_and_backward(seen_counts, scratch);
        let mut out = Vec::with_capacity(DECK_SIZE);

        let mut cur_vec = vec_mat_mul(&self.v_left, &self.lead_leg);
        let mut cur_q = 0usize;

        for (j, site) in self.leg_sites.iter().enumerate() {
            let c0 = scratch.leg_c0[j];
            let c1 = scratch.leg_c1[j];
            let v0 = vec_mat_mul(&cur_vec, &site.m0);
            let w0 = if c0 > 0.0 {
                dot_vec(&v0, &scratch.beta_leg[j + 1][cur_q]) * c0
            } else {
                0.0
            };
            let (v1, w1) = if cur_q == 0 && c1 > 0.0 {
                let v1 = vec_mat_mul(&cur_vec, &site.m1);
                let w1 = dot_vec(&v1, &scratch.beta_leg[j + 1][1]) * c1;
                (v1, w1)
            } else {
                (ZERO_VEC, 0.0)
            };
            let tot = (w0 + w1).max(1e-30);
            let u = (rng.next_u32() as f32) / 2_147_483_647.0;
            let chosen_n: u8 = if u * tot < w0 { 0 } else { 1 };
            if chosen_n == 1 {
                cur_vec = normalize_vec(v1);
                cur_q = 1;
            } else {
                cur_vec = normalize_vec(v0);
            }
            for _ in scratch.leg_seen[j]..chosen_n {
                out.push(site.official_id);
            }
        }

        cur_vec = normalize_vec(vec_mat_mul(&cur_vec, &self.lead_non));

        for (j, site) in self.non_sites.iter().enumerate() {
            let c0 = scratch.non_c0[j];
            let c1 = scratch.non_c1[j];
            let c2 = scratch.non_c2[j];
            let b = &scratch.beta_non[j + 1];

            let (v0, w0) = if c0 > 0.0 {
                let v = vec_mat_mul(&cur_vec, &site.m0);
                let w = dot_vec(&v, &b[cur_q]) * c0;
                (v, w)
            } else {
                (ZERO_VEC, 0.0)
            };
            let (v1, w1) = if c1 > 0.0 && cur_q < DECK_SIZE {
                let v = vec_mat_mul(&cur_vec, &site.m1);
                let w = dot_vec(&v, &b[cur_q + 1]) * c1;
                (v, w)
            } else {
                (ZERO_VEC, 0.0)
            };
            let (v2, w2) = if c2 > 0.0 && cur_q + 2 <= DECK_SIZE {
                let v = vec_mat_mul(&cur_vec, &site.m2);
                let w = dot_vec(&v, &b[cur_q + 2]) * c2;
                (v, w)
            } else {
                (ZERO_VEC, 0.0)
            };

            let tot = (w0 + w1 + w2).max(1e-30);
            let r = ((rng.next_u32() as f32) / 2_147_483_647.0) * tot;
            let chosen_n: u8 = if r < w0 {
                cur_vec = normalize_vec(v0);
                0
            } else if r < w0 + w1 {
                cur_vec = normalize_vec(v1);
                cur_q += 1;
                1
            } else {
                cur_vec = normalize_vec(v2);
                cur_q += 2;
                2
            };
            for _ in scratch.non_seen[j]..chosen_n {
                out.push(site.official_id);
            }
        }

        out
    }
}

/// Smooth Empirical-Bayes / Bayes-factor template weight `w_lib in (0, 1)` for combining
/// `OppDeckPosterior` (in-library templates) with `U1Z2MpsModel` (generalizing prior).
#[inline]
pub fn hybrid_bayes_weight(n_exact_templates: u16, log_ev_opp: f32, exact_team_bonus: f32) -> f32 {
    let n = f32::from(n_exact_templates);
    let prior_w = if n > 0.0 { n / (n + 4.0) } else { 0.15 };
    let excess_pen = (log_ev_opp - exact_team_bonus).min(0.0);
    let logit = (prior_w.max(1e-4) / (1.0 - prior_w).max(1e-4)).ln() + 0.6 * excess_pen;
    1.0 / (1.0 + (-logit.clamp(-20.0, 20.0)).exp())
}

#[inline(always)]
fn dot_vec(a: &BondVec, b: &BondVec) -> f32 {
    let mut s = 0.0f32;
    for i in 0..MPS_CHI {
        s += a[i] * b[i];
    }
    s
}

#[inline(always)]
fn normalize_vec(mut v: BondVec) -> BondVec {
    let m = max_abs_vec(&v).max(1e-30);
    let inv = 1.0 / m;
    for x in &mut v {
        *x *= inv;
    }
    v
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::Instant;

    use super::*;

    fn build_synthetic_model(n_legend: usize, n_non_legend: usize) -> U1Z2MpsModel {
        let mut rng = MinStdRng::new(20261223);
        let next_f = |r: &mut MinStdRng| -> f32 { (r.next_u32() as f32) / 2_147_483_647.0 };

        let total = n_legend + n_non_legend;
        let mut sites = Vec::with_capacity(total);
        for k in 0..total {
            let is_legend = k < n_legend;
            let mut w0 = ZERO_MAT;
            let mut w1 = ZERO_MAT;
            let mut w2 = ZERO_MAT;
            for r in 0..MPS_CHI {
                let mut row_sum = 0.0f32;
                for c in 0..MPS_CHI {
                    let v0 = if r == c {
                        0.92 + 0.08 * next_f(&mut rng)
                    } else {
                        0.004 * next_f(&mut rng)
                    };
                    w0[r][c] = v0;
                    row_sum += v0;
                    w1[r][c] = if r == c {
                        0.08 + 0.12 * next_f(&mut rng)
                    } else {
                        0.01 * next_f(&mut rng)
                    };
                    w2[r][c] = if is_legend {
                        0.0
                    } else if r == c {
                        0.10 + 0.15 * next_f(&mut rng)
                    } else {
                        0.01 * next_f(&mut rng)
                    };
                }
                for val in &mut w0[r] {
                    *val /= row_sum;
                }
            }
            sites.push(MpsSiteCore {
                official_id: 300_000 + k as u32,
                max_copies: if is_legend { 1 } else { 2 },
                is_legend,
                w0,
                w1,
                w2,
            });
        }
        U1Z2MpsModel {
            sites,
            n_legend_sites: n_legend,
        }
    }

    #[test]
    fn r0_precontraction_preserves_exact_logz_and_marginals() {
        let model = build_synthetic_model(15, 478);
        let total = model.sites.len();
        let mut legal = vec![false; total];
        legal[..15].fill(true);
        // Mark 105 non-legend sites legal (120 legal sites total, 373 illegal pre-contracted).
        for i in 0..105 {
            legal[15 + i * 4] = true;
        }
        let u1: Vec<f32> = (0..total).map(|k| 0.06 + 0.01 * ((k % 7) as f32)).collect();
        let u2: Vec<f32> = (0..total).map(|k| 0.08 + 0.01 * ((k % 5) as f32)).collect();
        let u1_masked: Vec<f32> = (0..total)
            .map(|k| if legal[k] { u1[k] } else { 0.0 })
            .collect();
        let u2_masked: Vec<f32> = (0..total)
            .map(|k| if legal[k] { u2[k] } else { 0.0 })
            .collect();
        let v_left: BondVec = [0.20, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.10];

        let all_legal = vec![true; total];
        let full_chain = model.precontract_r0(v_left, &all_legal, &u1_masked, &u2_masked);
        let r0_chain = model.precontract_r0(v_left, &legal, &u1, &u2);
        assert_eq!(full_chain.num_legal_sites(), 493);
        assert_eq!(r0_chain.num_legal_sites(), 120);

        let seen = [
            (model.sites[3].official_id, 1u8),  // 1 observed Legend
            (model.sites[19].official_id, 1u8), // 1 copy of legal non-legend
            (model.sites[35].official_id, 2u8), // 2 copies of legal non-legend
            (model.sites[55].official_id, 1u8), // 1 copy of legal non-legend
        ];
        let mut scratch = MpsSweepScratch::default();
        let m_full = full_chain.forward_backward(&seen, &mut scratch);
        let m_r0 = r0_chain.forward_backward(&seen, &mut scratch);

        let logz_diff = (m_full.log_z - m_r0.log_z).abs();
        assert!(
            logz_diff < 1e-4,
            "R0 pre-contraction must preserve exact logZ: diff={logz_diff:.3e}"
        );
        let mut max_p_diff = 0.0f32;
        for k in 0..total {
            for c in 0..3 {
                let d = (m_full.p_copies[k][c] - m_r0.p_copies[k][c]).abs();
                if d > max_p_diff {
                    max_p_diff = d;
                }
            }
        }
        assert!(
            max_p_diff < 1e-4,
            "R0 pre-contraction must preserve exact marginals: max_diff={max_p_diff:.3e}"
        );

        let sum_rem: f32 = m_r0.exp_remaining.iter().sum();
        assert!(
            (sum_rem - 25.0).abs() < 1e-3,
            "exact U(1) conservation: expected remaining sum 25.0, got {sum_rem}"
        );
        // Because Legend #3 was observed, all other Legend sites must have P(n=1) == 0.
        for (k, probs) in m_r0.p_copies.iter().enumerate().take(15) {
            let p1 = probs[1];
            if k == 3 {
                assert!((p1 - 1.0).abs() < 1e-5, "observed legend must have P=1");
            } else {
                assert!(p1 < 1e-6, "other legend {k} must have P=0, got {p1}");
            }
        }
    }

    #[test]
    fn exact_ancestral_sampling_conserves_u1_and_z2() {
        let model = build_synthetic_model(15, 285);
        let total = model.sites.len();
        let mut legal = vec![false; total];
        legal[..15].fill(true);
        for i in 0..105 {
            legal[15 + i * 2] = true;
        }
        let u1 = vec![0.08f32; total];
        let u2 = vec![0.10f32; total];
        let v_left: BondVec = [0.125; MPS_CHI];
        let chain = model.precontract_r0(v_left, &legal, &u1, &u2);
        let mut scratch = MpsSweepScratch::default();
        let mut rng = MinStdRng::new(99991);

        // Case 1: k = 0 observed cards -> 30 sampled cards, <= 1 Legend, <= max_copies.
        for _ in 0..100 {
            let sample = chain.sample_exact_remaining(&[], &mut scratch, &mut rng);
            assert_eq!(sample.len(), 30);
            let mut counts: HashMap<OfficialId, u8> = HashMap::new();
            let mut legs = 0usize;
            for &oid in &sample {
                *counts.entry(oid).or_insert(0) += 1;
                if oid < 300_015 {
                    legs += 1;
                }
            }
            assert!(legs <= 1, "Z_2 violated: got {legs} legends");
            for (&oid, &c) in &counts {
                let max_c = if oid < 300_015 { 1 } else { 2 };
                assert!(c <= max_c, "copy limit violated for {oid}: {c} > {max_c}");
            }
        }

        // Case 2: k = 5 observed cards including 1 Legend -> 25 sampled cards, 0 extra Legends.
        let seen = [
            (model.sites[2].official_id, 1u8),
            (model.sites[17].official_id, 2u8),
            (model.sites[21].official_id, 1u8),
            (model.sites[25].official_id, 1u8),
        ];
        for _ in 0..100 {
            let sample = chain.sample_exact_remaining(&seen, &mut scratch, &mut rng);
            assert_eq!(sample.len(), 25);
            let mut counts: HashMap<OfficialId, u8> = HashMap::new();
            for &(oid, c) in &seen {
                counts.insert(oid, c);
            }
            for &oid in &sample {
                assert!(
                    oid >= 300_015,
                    "0 additional legends allowed when legend already observed"
                );
                let c = counts.entry(oid).or_insert(0);
                *c += 1;
                assert!(*c <= 2, "copy limit violated for {oid}: {c}");
            }
        }
    }

    #[test]
    fn r0_forward_backward_cpu_latency_under_half_ms() {
        let model = build_synthetic_model(15, 478);
        let total = model.sites.len();
        let u1 = vec![0.08f32; total];
        let u2 = vec![0.10f32; total];
        let v_left: BondVec = [0.125; MPS_CHI];

        // 120 legal sites (15 legends + 105 non-legends)
        let mut legal_120 = vec![false; total];
        legal_120[..15].fill(true);
        for i in 0..105 {
            legal_120[15 + i * 4] = true;
        }
        // 316 legal sites (full legal pool for a typical team)
        let mut legal_316 = vec![false; total];
        legal_316[..316].fill(true);

        let t0 = Instant::now();
        let chain_120 = model.precontract_r0(v_left, &legal_120, &u1, &u2);
        let pre_120_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let chain_316 = model.precontract_r0(v_left, &legal_316, &u1, &u2);
        let pre_316_ms = t1.elapsed().as_secs_f64() * 1e3;

        let seen = [
            (model.sites[1].official_id, 1u8),
            (model.sites[19].official_id, 1u8),
            (model.sites[23].official_id, 2u8),
        ];
        let mut scratch = MpsSweepScratch::default();

        // Warmup
        let _ = chain_120.forward_backward(&seen, &mut scratch);
        let _ = chain_316.forward_backward(&seen, &mut scratch);

        let iters = if cfg!(debug_assertions) { 10 } else { 200 };
        let t_fb120 = Instant::now();
        let mut acc = 0.0f64;
        for _ in 0..iters {
            acc += chain_120.forward_backward(&seen, &mut scratch).log_z;
        }
        let fb_120_ms = t_fb120.elapsed().as_secs_f64() * 1e3 / (iters as f64);

        let t_fb316 = Instant::now();
        for _ in 0..iters {
            acc += chain_316.forward_backward(&seen, &mut scratch).log_z;
        }
        let fb_316_ms = t_fb316.elapsed().as_secs_f64() * 1e3 / (iters as f64);

        println!(
            "=== PURE-RUST R0-MPS (chi={MPS_CHI}) CPU LATENCY ===\n\
             precontract(120)={pre_120_ms:.3} ms, precontract(316)={pre_316_ms:.3} ms\n\
             FB_sweep(120)={fb_120_ms:.4} ms, FB_sweep(316)={fb_316_ms:.4} ms (checksum={acc:.1})"
        );
        if !cfg!(debug_assertions) {
            assert!(
                fb_120_ms < 0.5,
                "expected R0-contracted 120-site FB sweep < 0.5 ms on M4 CPU, got {fb_120_ms:.4} ms"
            );
        }
    }
}
