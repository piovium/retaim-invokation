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

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use retaim_core::deck_pool::{
    card_required_char_tag, card_required_element, talent_required_char_id,
};
use retaim_core::rng::MinStdRng;
use retaim_core::types::OfficialId;
use retaim_core::v2::generated::registry::REGISTRY_V2;
use retaim_core::v2::generated::vocab::{
    CHAR_VOCAB_ID, STATIC_SEM_DIM, build_static_sem_table, build_static_sem_v10_table,
};
use retaim_core::v2::types::tag_bit;

/// Magic header for compact little-endian RMPS binary checkpoints.
pub const RMPS_MAGIC: &[u8; 4] = b"RMPS";
/// Binary format version for legacy RMPS v1/v2 checkpoints (`static_sem.bin`, `max_energy`).
pub const RMPS_VERSION: u32 = 1;
/// Binary format version for RMPS v3 checkpoints (`static_sem_v10.bin`, `max(max_energy, special_energy_max)`).
pub const RMPS_VERSION_V3: u32 = 2;
/// Team feature vector length matching `train/scripts/probe_mps_prior.py::team_features_np`.
pub const MPS_TEAM_FEAT_DIM: usize = 142;
/// Default legacy relative path kept for compatibility and golden parity checks.
pub const DEFAULT_MPS_PRIOR_REL_PATH: &str = "runs/mps_prior_chi8.bin";
/// Priority-ordered default RMPS checkpoint paths auto-loaded when `mps_prior_path` is omitted.
pub const DEFAULT_MPS_PRIOR_CANDIDATES: &[&str] = &[
    "runs/mps_prior_v4.bin",
    "runs/mps_prior_v3.bin",
    "runs/mps_prior_v2.bin",
    "runs/mps_prior_chi8.bin",
];

/// Default bond dimension `chi = 8` (RMPS v1 baseline).
pub const MPS_CHI: usize = 8;
/// Expanded bond dimension `chi = 12` (`Semantic-MPS v2`).
pub const MPS_CHI_V2: usize = 12;
/// Official deck size (`U(1)` conserved total card count).
pub const DECK_SIZE: usize = 30;
/// Number of `U(1)` cumulative count states (`0..=30`).
pub const Q_STATES: usize = DECK_SIZE + 1;

/// Bond-space vector of dimension `MPS_CHI`.
pub type BondVec = [f32; MPS_CHI];
/// Row-major bond transfer matrix (`m[row][col]`) of shape `[MPS_CHI, MPS_CHI]`.
pub type BondMat = [[f32; MPS_CHI]; MPS_CHI];

#[inline]
const fn eye_mat<const CHI: usize>() -> [[f32; CHI]; CHI] {
    let mut m = [[0.0f32; CHI]; CHI];
    let mut i = 0;
    while i < CHI {
        m[i][i] = 1.0;
        i += 1;
    }
    m
}

/// Matrix-matrix product `C = A * B` for `[CHI, CHI]`.
#[inline]
fn mat_mul<const CHI: usize>(a: &[[f32; CHI]; CHI], b: &[[f32; CHI]; CHI]) -> [[f32; CHI]; CHI] {
    let mut c = [[0.0f32; CHI]; CHI];
    for r in 0..CHI {
        for k in 0..CHI {
            let ark = a[r][k];
            for col in 0..CHI {
                c[r][col] += ark * b[k][col];
            }
        }
    }
    c
}

/// Scale matrix `A` by scalar `s`.
#[inline]
fn mat_scale<const CHI: usize>(a: &[[f32; CHI]; CHI], s: f32) -> [[f32; CHI]; CHI] {
    let mut out = [[0.0f32; CHI]; CHI];
    for r in 0..CHI {
        for c in 0..CHI {
            out[r][c] = a[r][c] * s;
        }
    }
    out
}

/// Transpose `[CHI, CHI]` matrix for contiguous row access in backward sweeps.
#[inline]
fn mat_transpose<const CHI: usize>(a: &[[f32; CHI]; CHI]) -> [[f32; CHI]; CHI] {
    let mut out = [[0.0f32; CHI]; CHI];
    for r in 0..CHI {
        for c in 0..CHI {
            out[c][r] = a[r][c];
        }
    }
    out
}

/// Vector-matrix product `dst += scale * (v * M)` (`v: [1, chi]`, `M: [chi, chi]`).
#[inline(always)]
fn vec_mat_mul_add<const CHI: usize>(
    v: &[f32; CHI],
    m: &[[f32; CHI]; CHI],
    scale: f32,
    dst: &mut [f32; CHI],
) {
    for r in 0..CHI {
        let vr = v[r] * scale;
        let row = &m[r];
        for c in 0..CHI {
            dst[c] += vr * row[c];
        }
    }
}

/// Vector-matrix product `out = v * M`.
#[inline(always)]
fn vec_mat_mul<const CHI: usize>(v: &[f32; CHI], m: &[[f32; CHI]; CHI]) -> [f32; CHI] {
    let mut out = [0.0f32; CHI];
    vec_mat_mul_add(v, m, 1.0, &mut out);
    out
}

/// Bilinear contraction `(v * M) . u`.
#[inline(always)]
fn vec_mat_dot<const CHI: usize>(v: &[f32; CHI], m: &[[f32; CHI]; CHI], u: &[f32; CHI]) -> f32 {
    let tmp = vec_mat_mul(v, m);
    let mut sum = 0.0f32;
    for c in 0..CHI {
        sum += tmp[c] * u[c];
    }
    sum
}

#[inline(always)]
fn max_abs_vec<const CHI: usize>(v: &[f32; CHI]) -> f32 {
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
pub struct MpsSiteCore<const CHI: usize = MPS_CHI> {
    pub official_id: OfficialId,
    pub max_copies: u8,
    pub is_legend: bool,
    pub w0: [[f32; CHI]; CHI],
    pub w1: [[f32; CHI]; CHI],
    pub w2: [[f32; CHI]; CHI],
}

/// Team-conditioned neural encoder serialized inside RMPS v1/v3 binaries.
/// Maps a 3-character opponent team to `(v_left [MPS_CHI], u1 [L], u2 [L])`, matching
/// `U1Z2MpsDeckPrior::encode_teams` in `train/scripts/probe_mps_prior.py`.
#[derive(Clone, Debug)]
pub struct MpsTeamEncoder {
    pub rmps_version: u32,
    pub char_ids: Vec<OfficialId>,
    char_id_to_idx: HashMap<OfficialId, usize>,
    pub char_emb_dim: usize,
    pub n_char_feats: usize,
    pub hidden_dim: usize,
    pub char_emb: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
    pub vl_w: Vec<f32>,
    pub vl_b: Vec<f32>,
    pub aff_w: Vec<f32>,
    pub aff_b: Vec<f32>,
    pub bias1: Vec<f32>,
    pub bias2: Vec<f32>,
}

/// Full-vocabulary `U(1) x Z_2` Non-Negative MPS model.
/// All Arcane Legend sites MUST occupy `[0..n_legend_sites)`.
#[derive(Clone, Debug)]
pub struct U1Z2MpsModel<const CHI: usize = MPS_CHI> {
    pub sites: Vec<MpsSiteCore<CHI>>,
    pub n_legend_sites: usize,
    pub team_encoder: Option<MpsTeamEncoder>,
}

/// One legal site after Round-0 illegal-site pre-contraction.
/// Stores both `m*` and pre-transposed `m*_t` so forward and backward sweeps both stream row-major.
#[derive(Clone, Debug)]
pub struct R0ContractedSite<const CHI: usize = MPS_CHI> {
    pub site_idx: usize,
    pub official_id: OfficialId,
    pub max_copies: u8,
    pub m0: [[f32; CHI]; CHI],
    pub m1: [[f32; CHI]; CHI],
    pub m2: [[f32; CHI]; CHI],
    m0_t: [[f32; CHI]; CHI],
    m1_t: [[f32; CHI]; CHI],
    m2_t: [[f32; CHI]; CHI],
}

/// Compact legal-only R0-contracted chain cached once per opponent team at Round 0.
#[derive(Clone, Debug)]
pub struct R0ContractedChain<const CHI: usize = MPS_CHI> {
    pub v_left: [f32; CHI],
    pub lead_leg: [[f32; CHI]; CHI],
    pub leg_sites: Vec<R0ContractedSite<CHI>>,
    pub lead_non: [[f32; CHI]; CHI],
    lead_non_t: [[f32; CHI]; CHI],
    pub non_sites: Vec<R0ContractedSite<CHI>>,
    pub total_sites: usize,
}

/// Reusable scratch buffers for zero-allocation repeated forward-backward sweeps.
#[derive(Clone, Debug, Default)]
pub struct MpsSweepScratch<const CHI: usize = MPS_CHI> {
    alpha_leg: Vec<[[f32; CHI]; 2]>,
    alpha_non: Vec<[[f32; CHI]; Q_STATES]>,
    beta_non: Vec<[[f32; CHI]; Q_STATES]>,
    beta_leg: Vec<[[f32; CHI]; 2]>,
    leg_c0: Vec<f32>,
    leg_c1: Vec<f32>,
    non_c0: Vec<f32>,
    non_c1: Vec<f32>,
    non_c2: Vec<f32>,
    leg_seen: Vec<u8>,
    non_seen: Vec<u8>,
    cached_chain: Option<Weak<LoadedR0Chain>>,
    cached_seen: Vec<(OfficialId, u8)>,
    cached_forbid_legends: bool,
    cached_log_z: f64,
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

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn linear_row_dot(weights: &[f32], row: usize, cols: usize, x: &[f32]) -> f32 {
    let base = row * cols;
    let mut sum = 0.0f32;
    for (w, &xv) in weights[base..base + cols].iter().zip(x.iter()) {
        sum += *w * xv;
    }
    sum
}

fn build_char_unit_sem(sem_table: &[f32]) -> Vec<[f32; STATIC_SEM_DIM]> {
    let mut out = vec![[0.0f32; STATIC_SEM_DIM]; REGISTRY_V2.characters.len()];
    for (ci, dst) in out.iter_mut().enumerate() {
        if let Some(&vid) = CHAR_VOCAB_ID.get(ci) {
            let start = usize::from(vid) * STATIC_SEM_DIM;
            if let Some(src) = sem_table.get(start..start + STATIC_SEM_DIM) {
                let norm_sq: f32 = src.iter().map(|&v| v * v).sum();
                let norm = norm_sq.sqrt();
                if norm > 1e-6 {
                    let inv = norm.recip();
                    for (d, &v) in dst.iter_mut().zip(src.iter()) {
                        *d = v * inv;
                    }
                } else {
                    dst.copy_from_slice(src);
                }
            }
        }
    }
    out
}

fn char_unit_sem_table() -> &'static Vec<[f32; STATIC_SEM_DIM]> {
    static CHAR_SEM: OnceLock<Vec<[f32; STATIC_SEM_DIM]>> = OnceLock::new();
    CHAR_SEM.get_or_init(|| build_char_unit_sem(&build_static_sem_table()))
}

fn char_unit_sem_v10_table() -> &'static Vec<[f32; STATIC_SEM_DIM]> {
    static CHAR_SEM_V10: OnceLock<Vec<[f32; STATIC_SEM_DIM]>> = OnceLock::new();
    CHAR_SEM_V10.get_or_init(|| build_char_unit_sem(&build_static_sem_v10_table()))
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "RMPS binary offset overflow".to_string())?;
        if end > self.bytes.len() {
            return Err(format!(
                "RMPS binary truncated at byte {} (need {n} more bytes, total {})",
                self.pos,
                self.bytes.len()
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_exact(4)?;
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if !v.is_finite() {
            return Err(format!(
                "RMPS binary contains non-finite f32 at byte {}",
                self.pos - 4
            ));
        }
        Ok(v)
    }

    fn read_u32_vec(&mut self, count: usize) -> Result<Vec<u32>, String> {
        let n_bytes = count
            .checked_mul(4)
            .ok_or_else(|| "RMPS u32 array size overflow".to_string())?;
        let raw = self.read_exact(n_bytes)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in raw.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let n_bytes = count
            .checked_mul(4)
            .ok_or_else(|| "RMPS f32 array size overflow".to_string())?;
        let raw = self.read_exact(n_bytes)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in raw.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            if !v.is_finite() {
                return Err("RMPS binary contains non-finite weight".to_string());
            }
            out.push(v);
        }
        Ok(out)
    }

    fn read_bond_mat<const CHI: usize>(&mut self) -> Result<[[f32; CHI]; CHI], String> {
        let mut m = [[0.0f32; CHI]; CHI];
        for row in &mut m {
            for val in row.iter_mut() {
                let v = self.read_f32()?;
                if v < 0.0 {
                    return Err(format!("RMPS site transfer core has negative entry {v}"));
                }
                *val = v;
            }
        }
        Ok(m)
    }
}

impl<const CHI: usize> U1Z2MpsModel<CHI> {
    /// Load a compact little-endian RMPS v1/v3 binary buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = ByteReader::new(bytes);
        let magic = r.read_exact(4)?;
        if magic != RMPS_MAGIC {
            return Err(format!(
                "invalid RMPS magic: expected {:?}, got {:?}",
                RMPS_MAGIC, magic
            ));
        }
        let version = r.read_u32()?;
        if version != RMPS_VERSION && version != RMPS_VERSION_V3 {
            return Err(format!(
                "unsupported RMPS version {version} (expected {RMPS_VERSION} or {RMPS_VERSION_V3})"
            ));
        }
        let chi = r.read_u32()? as usize;
        if chi != CHI {
            return Err(format!(
                "unsupported RMPS bond dimension chi={chi} (expected chi={CHI})"
            ));
        }
        let n_sites = r.read_u32()? as usize;
        let n_legend_sites = r.read_u32()? as usize;
        let n_chars = r.read_u32()? as usize;
        let char_emb_dim = r.read_u32()? as usize;
        let n_char_feats = r.read_u32()? as usize;
        let hidden_dim = r.read_u32()? as usize;

        if n_sites == 0 || n_legend_sites > n_sites {
            return Err(format!(
                "invalid RMPS site counts: n_sites={n_sites}, n_legend_sites={n_legend_sites}"
            ));
        }
        if char_emb_dim == 0 || hidden_dim == 0 || n_char_feats != MPS_TEAM_FEAT_DIM {
            return Err(format!(
                "invalid RMPS encoder dims: char_emb_dim={char_emb_dim}, n_char_feats={n_char_feats} (expected {MPS_TEAM_FEAT_DIM}), hidden_dim={hidden_dim}"
            ));
        }
        let in_dim = 3usize
            .checked_mul(char_emb_dim)
            .and_then(|v| v.checked_add(n_char_feats))
            .ok_or_else(|| "RMPS in_dim overflow".to_string())?;

        let char_ids = r.read_u32_vec(n_chars)?;
        let char_emb = r.read_f32_vec(
            n_chars
                .checked_mul(char_emb_dim)
                .ok_or_else(|| "RMPS char_emb size overflow".to_string())?,
        )?;
        let fc1_w = r.read_f32_vec(
            hidden_dim
                .checked_mul(in_dim)
                .ok_or_else(|| "RMPS fc1_w size overflow".to_string())?,
        )?;
        let fc1_b = r.read_f32_vec(hidden_dim)?;
        let fc2_w = r.read_f32_vec(
            hidden_dim
                .checked_mul(hidden_dim)
                .ok_or_else(|| "RMPS fc2_w size overflow".to_string())?,
        )?;
        let fc2_b = r.read_f32_vec(hidden_dim)?;
        let vl_w = r.read_f32_vec(
            chi.checked_mul(hidden_dim)
                .ok_or_else(|| "RMPS vl_w size overflow".to_string())?,
        )?;
        let vl_b = r.read_f32_vec(chi)?;
        let aff_w = r.read_f32_vec(
            n_sites
                .checked_mul(hidden_dim)
                .ok_or_else(|| "RMPS aff_w size overflow".to_string())?,
        )?;
        let aff_b = r.read_f32_vec(n_sites)?;
        let bias1 = r.read_f32_vec(n_sites)?;
        let bias2 = r.read_f32_vec(n_sites)?;

        let mut sites = Vec::with_capacity(n_sites);
        for k in 0..n_sites {
            let official_id = r.read_u32()?;
            let max_copies = r.read_u8()?;
            let is_leg_byte = r.read_u8()?;
            let _pad = r.read_exact(2)?;
            if max_copies == 0 || max_copies > 2 {
                return Err(format!(
                    "RMPS site {k} ({official_id}) has invalid max_copies={max_copies}"
                ));
            }
            let is_legend = match is_leg_byte {
                0 => false,
                1 => true,
                other => {
                    return Err(format!(
                        "RMPS site {k} ({official_id}) has invalid is_legend={other}"
                    ));
                }
            };
            if (k < n_legend_sites) != is_legend {
                return Err(format!(
                    "RMPS site {k} ({official_id}) violates contiguous legend prefix [0..{n_legend_sites})"
                ));
            }
            let w0 = r.read_bond_mat()?;
            let w1 = r.read_bond_mat()?;
            let w2 = r.read_bond_mat()?;
            sites.push(MpsSiteCore {
                official_id,
                max_copies,
                is_legend,
                w0,
                w1,
                w2,
            });
        }
        if r.pos != bytes.len() {
            return Err(format!(
                "RMPS binary has {} trailing bytes",
                bytes.len() - r.pos
            ));
        }

        let mut char_id_to_idx = HashMap::with_capacity(n_chars);
        for (idx, &cid) in char_ids.iter().enumerate() {
            char_id_to_idx.insert(cid, idx);
        }

        Ok(Self {
            sites,
            n_legend_sites,
            team_encoder: Some(MpsTeamEncoder {
                rmps_version: version,
                char_ids,
                char_id_to_idx,
                char_emb_dim,
                n_char_feats,
                hidden_dim,
                char_emb,
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b,
                vl_w,
                vl_b,
                aff_w,
                aff_b,
                bias1,
                bias2,
            }),
        })
    }

    /// Load a compact little-endian RMPS v1 binary file from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read RMPS file `{}`: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Serialize this model into compact little-endian RMPS v1/v3 bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let enc = self
            .team_encoder
            .as_ref()
            .ok_or_else(|| "cannot serialize U1Z2MpsModel without team_encoder".to_string())?;
        if enc.rmps_version != RMPS_VERSION && enc.rmps_version != RMPS_VERSION_V3 {
            return Err(format!(
                "unsupported RMPS encoder version {} (expected {RMPS_VERSION} or {RMPS_VERSION_V3})",
                enc.rmps_version
            ));
        }
        let n_sites = self.sites.len();
        let n_chars = enc.char_ids.len();
        let in_dim = 3 * enc.char_emb_dim + enc.n_char_feats;
        let expected_cap = 36
            + 4 * (n_chars
                + enc.char_emb.len()
                + enc.fc1_w.len()
                + enc.fc1_b.len()
                + enc.fc2_w.len()
                + enc.fc2_b.len()
                + enc.vl_w.len()
                + enc.vl_b.len()
                + enc.aff_w.len()
                + enc.aff_b.len()
                + enc.bias1.len()
                + enc.bias2.len())
            + n_sites * (8 + 3 * CHI * CHI * 4);
        if enc.fc1_w.len() != enc.hidden_dim * in_dim
            || enc.fc1_b.len() != enc.hidden_dim
            || enc.fc2_w.len() != enc.hidden_dim * enc.hidden_dim
            || enc.fc2_b.len() != enc.hidden_dim
            || enc.vl_w.len() != CHI * enc.hidden_dim
            || enc.vl_b.len() != CHI
            || enc.aff_w.len() != n_sites * enc.hidden_dim
            || enc.aff_b.len() != n_sites
            || enc.bias1.len() != n_sites
            || enc.bias2.len() != n_sites
        {
            return Err("MpsTeamEncoder tensor dimensions mismatch".to_string());
        }

        let mut buf = Vec::with_capacity(expected_cap);
        buf.extend_from_slice(RMPS_MAGIC);
        for v in [
            enc.rmps_version,
            CHI as u32,
            n_sites as u32,
            self.n_legend_sites as u32,
            n_chars as u32,
            enc.char_emb_dim as u32,
            enc.n_char_feats as u32,
            enc.hidden_dim as u32,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &cid in &enc.char_ids {
            buf.extend_from_slice(&cid.to_le_bytes());
        }
        for slice in [
            enc.char_emb.as_slice(),
            enc.fc1_w.as_slice(),
            enc.fc1_b.as_slice(),
            enc.fc2_w.as_slice(),
            enc.fc2_b.as_slice(),
            enc.vl_w.as_slice(),
            enc.vl_b.as_slice(),
            enc.aff_w.as_slice(),
            enc.aff_b.as_slice(),
            enc.bias1.as_slice(),
            enc.bias2.as_slice(),
        ] {
            for &v in slice {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        for site in &self.sites {
            buf.extend_from_slice(&site.official_id.to_le_bytes());
            buf.push(site.max_copies);
            buf.push(u8::from(site.is_legend));
            buf.extend_from_slice(&[0u8; 2]);
            for mat in [&site.w0, &site.w1, &site.w2] {
                for row in mat {
                    for &v in row {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        Ok(buf)
    }

    /// Compute the exact 142-dim permutation-invariant team feature vector matching
    /// `train/scripts/probe_mps_prior.py::team_features_np` for legacy RMPS v1/v2.
    pub fn team_features(team_char_ids: [OfficialId; 3]) -> [f32; MPS_TEAM_FEAT_DIM] {
        Self::team_features_for_version(team_char_ids, RMPS_VERSION)
    }

    /// Compute the exact 142-dim permutation-invariant team feature vector for RMPS v3
    /// (`max(max_energy, special_energy_max)`, `/15.0`, `/7.0`, and `static_sem_v10.bin`).
    pub fn team_features_v3(team_char_ids: [OfficialId; 3]) -> [f32; MPS_TEAM_FEAT_DIM] {
        Self::team_features_for_version(team_char_ids, RMPS_VERSION_V3)
    }

    /// Compute the exact 142-dim permutation-invariant team feature vector matching
    /// `train/scripts/probe_mps_prior.py::team_features_np` for the given RMPS format version.
    pub fn team_features_for_version(
        mut team_char_ids: [OfficialId; 3],
        rmps_version: u32,
    ) -> [f32; MPS_TEAM_FEAT_DIM] {
        team_char_ids.sort_unstable();
        debug_assert!(matches!(rmps_version, RMPS_VERSION | RMPS_VERSION_V3));
        let use_v3 = rmps_version == RMPS_VERSION_V3;
        let sem_table = if use_v3 {
            char_unit_sem_v10_table()
        } else {
            char_unit_sem_table()
        };
        let mut tags = [0u128; 3];
        let mut hps = [0i32; 3];
        let mut ens = [0i32; 3];
        let mut lunars = [0u8; 3];
        let mut c_indices = [None::<usize>; 3];
        for (i, &cid) in team_char_ids.iter().enumerate() {
            if let Some(ci) = REGISTRY_V2.find_char(cid) {
                let idx = usize::from(ci);
                let cdef = &REGISTRY_V2.characters[idx];
                tags[i] = cdef.tags;
                hps[i] = cdef.max_health;
                ens[i] = if use_v3 {
                    cdef.max_energy.max(cdef.special_energy_max)
                } else {
                    cdef.max_energy
                };
                lunars[i] = cdef.enabled_lunar_mask;
                c_indices[i] = Some(idx);
            }
        }

        let mut feats = [0.0f32; MPS_TEAM_FEAT_DIM];
        let mut off = 0usize;

        // 1. Element counts (7) + >=2 indicators (7)
        const ELEM_TAGS: [u128; 7] = [
            tag_bit::CRYO,
            tag_bit::HYDRO,
            tag_bit::PYRO,
            tag_bit::ELECTRO,
            tag_bit::ANEMO,
            tag_bit::GEO,
            tag_bit::DENDRO,
        ];
        let mut elem_cnts = [0u8; 7];
        for (ei, &bit) in ELEM_TAGS.iter().enumerate() {
            let cnt = tags.iter().filter(|&&t| (t & bit) != 0).count() as u8;
            elem_cnts[ei] = cnt;
            feats[off] = f32::from(cnt) / 3.0;
            off += 1;
        }
        for &cnt in &elem_cnts {
            feats[off] = if cnt >= 2 { 1.0 } else { 0.0 };
            off += 1;
        }

        // 2. Pairwise element reaction indicators (21 pairs)
        for i in 0..7 {
            for j in (i + 1)..7 {
                feats[off] = if elem_cnts[i] > 0 && elem_cnts[j] > 0 {
                    1.0
                } else {
                    0.0
                };
                off += 1;
            }
        }

        // 3. Faction counts (12) + >=2 indicators (12), interleaved
        const FACTION_TAGS: [u128; 12] = [
            tag_bit::MONDSTADT,
            tag_bit::LIYUE,
            tag_bit::INAZUMA,
            tag_bit::SUMERU,
            tag_bit::FONTAINE,
            tag_bit::NATLAN,
            tag_bit::NODKRAI,
            tag_bit::MONSTER,
            tag_bit::FATUI,
            tag_bit::HEXENZIRKEL,
            tag_bit::HILICHURL,
            tag_bit::EREMITE,
        ];
        for &bit in &FACTION_TAGS {
            let fc = tags.iter().filter(|&&t| (t & bit) != 0).count();
            feats[off] = (fc as f32) / 3.0;
            off += 1;
            feats[off] = if fc >= 2 { 1.0 } else { 0.0 };
            off += 1;
        }

        // 4. Weapon counts (5) + presence (5), interleaved
        const WEAPON_TAGS: [u128; 5] = [
            tag_bit::BOW,
            tag_bit::CATALYST,
            tag_bit::CLAYMORE,
            tag_bit::POLE,
            tag_bit::SWORD,
        ];
        for &bit in &WEAPON_TAGS {
            let wc = tags.iter().filter(|&&t| (t & bit) != 0).count();
            feats[off] = (wc as f32) / 3.0;
            off += 1;
            feats[off] = if wc > 0 { 1.0 } else { 0.0 };
            off += 1;
        }

        // 5. Special mechanics & stats (9)
        let hp_sum: i32 = hps.iter().sum();
        let hp_max: i32 = hps.iter().copied().max().unwrap_or(0);
        let en_sum: i32 = ens.iter().sum();
        let en_max: i32 = ens.iter().copied().max().unwrap_or(0);
        feats[off] = (hp_sum as f32) / 36.0;
        off += 1;
        feats[off] = (hp_max as f32) / 15.0;
        off += 1;
        let (en_sum_denom, en_max_denom) = if use_v3 { (15.0, 7.0) } else { (9.0, 4.0) };
        feats[off] = (en_sum as f32) / en_sum_denom;
        off += 1;
        feats[off] = (en_max as f32) / en_max_denom;
        off += 1;
        for &bit in &[
            tag_bit::NIGHTSOULS_BLESSING,
            tag_bit::OUSIA,
            tag_bit::PNEUMA,
            tag_bit::BOND_OF_LIFE,
        ] {
            let mc = tags.iter().filter(|&&t| (t & bit) != 0).count();
            feats[off] = (mc as f32) / 3.0;
            off += 1;
        }
        let lunar_cnt = lunars.iter().filter(|&&m| m > 0).count();
        feats[off] = (lunar_cnt as f32) / 3.0;
        off += 1;

        // 6. Mean char static_sem (64)
        for (d, dst) in feats[off..off + STATIC_SEM_DIM].iter_mut().enumerate() {
            let mut s = 0.0f32;
            for ci in c_indices.into_iter().flatten() {
                s += sem_table[ci][d];
            }
            *dst = s / 3.0;
        }
        off += STATIC_SEM_DIM;
        debug_assert_eq!(off, MPS_TEAM_FEAT_DIM);
        feats
    }

    /// Compute team-conditioned `(v_left, u1, u2)` matching `U1Z2MpsDeckPrior::get_team_params_np`.
    pub fn encode_team(
        &self,
        mut team_char_ids: [OfficialId; 3],
    ) -> ([f32; CHI], Vec<f32>, Vec<f32>) {
        let n_sites = self.sites.len();
        let Some(enc) = self.team_encoder.as_ref() else {
            return (
                [1.0 / (CHI as f32); CHI],
                vec![1.0; n_sites],
                vec![1.0; n_sites],
            );
        };
        team_char_ids.sort_unstable();
        let d = enc.char_emb_dim;
        let in_dim = 3 * d + enc.n_char_feats;
        let team_feats = Self::team_features_for_version(team_char_ids, enc.rmps_version);

        let mut e = [vec![0.0f32; d], vec![0.0f32; d], vec![0.0f32; d]];
        for (i, &cid) in team_char_ids.iter().enumerate() {
            if let Some(&idx) = enc.char_id_to_idx.get(&cid) {
                let start = idx * d;
                e[i].copy_from_slice(&enc.char_emb[start..start + d]);
            }
        }

        let mut x = Vec::with_capacity(in_dim);
        // [sum_char, pair_hadamard, max_char, team_feats]
        for j in 0..d {
            x.push(e[0][j] + e[1][j] + e[2][j]);
        }
        for j in 0..d {
            x.push(e[0][j] * e[1][j] + e[0][j] * e[2][j] + e[1][j] * e[2][j]);
        }
        for j in 0..d {
            x.push(e[0][j].max(e[1][j]).max(e[2][j]));
        }
        x.extend_from_slice(&team_feats[..enc.n_char_feats]);

        let hid = enc.hidden_dim;
        let mut h1 = vec![0.0f32; hid];
        for (r, dst) in h1.iter_mut().enumerate() {
            *dst = silu(linear_row_dot(&enc.fc1_w, r, in_dim, &x) + enc.fc1_b[r]);
        }
        let mut h2 = vec![0.0f32; hid];
        for (r, dst) in h2.iter_mut().enumerate() {
            *dst = silu(linear_row_dot(&enc.fc2_w, r, hid, &h1) + enc.fc2_b[r]);
        }

        // v_left = softmax(vl_w @ h2 + vl_b)
        let mut logits = [0.0f32; CHI];
        let mut max_l = f32::NEG_INFINITY;
        for (c, dst) in logits.iter_mut().enumerate() {
            let v = linear_row_dot(&enc.vl_w, c, hid, &h2) + enc.vl_b[c];
            *dst = v;
            if v > max_l {
                max_l = v;
            }
        }
        let mut v_left = [0.0f32; CHI];
        let mut sum_v = 0.0f32;
        for c in 0..CHI {
            let w = (logits[c] - max_l).exp();
            v_left[c] = w;
            sum_v += w;
        }
        if sum_v > 0.0 && sum_v.is_finite() {
            let inv = sum_v.recip();
            for v in &mut v_left {
                *v *= inv;
            }
        } else {
            v_left = [1.0 / (CHI as f32); CHI];
        }

        let mut u1 = Vec::with_capacity(n_sites);
        let mut u2 = Vec::with_capacity(n_sites);
        for k in 0..n_sites {
            let aff = (linear_row_dot(&enc.aff_w, k, hid, &h2) + enc.aff_b[k]).clamp(-8.0, 8.0);
            let lu1 = (aff + enc.bias1[k]).clamp(-12.0, 8.0);
            let lu2 = (2.0 * aff + enc.bias2[k]).clamp(-12.0, 8.0);
            u1.push(lu1.exp());
            u2.push(lu2.exp());
        }
        (v_left, u1, u2)
    }

    /// Exact deck-legality mask over `self.sites` for a 3-character team (enforcing
    /// talent, elemental resonance, faction resonance, and weapon-type legality).
    pub fn legal_mask_for_team(&self, team_char_ids: [OfficialId; 3]) -> Vec<bool> {
        let mut elem_counts = [0u8; 8];
        let mut team_tags = [0u128; 3];
        let mut weapon_mask = 0u128;
        for (i, &cid) in team_char_ids.iter().enumerate() {
            if let Some(ci) = REGISTRY_V2.find_char(cid) {
                let cdef = &REGISTRY_V2.characters[usize::from(ci)];
                team_tags[i] = cdef.tags;
                weapon_mask |= cdef.tags & tag_bit::WEAPON_MASK;
                let elem = tag_bit::element_from_tags(cdef.tags) as usize;
                if (1..=7).contains(&elem) {
                    elem_counts[elem] = elem_counts[elem].saturating_add(1);
                }
            }
        }

        let mut mask = vec![true; self.sites.len()];
        for (k, site) in self.sites.iter().enumerate() {
            let Some(di) = REGISTRY_V2.find_entity(site.official_id) else {
                mask[k] = false;
                continue;
            };
            let ed = &REGISTRY_V2.entities[usize::from(di)];
            if (ed.tags & tag_bit::WEAPON) != 0
                && (ed.tags & tag_bit::WEAPON_MASK & weapon_mask) == 0
            {
                mask[k] = false;
                continue;
            }
            if let Some(req_char) = talent_required_char_id(ed)
                && !team_char_ids.contains(&req_char)
            {
                mask[k] = false;
                continue;
            }
            if let Some(re) = card_required_element(site.official_id) {
                let ei = re as usize;
                if !(1..=7).contains(&ei) || elem_counts[ei] < 2 {
                    mask[k] = false;
                    continue;
                }
            }
            if let Some((rt, _)) = card_required_char_tag(site.official_id) {
                let match_cnt = team_tags.iter().filter(|&&t| (t & rt) != 0).count();
                if match_cnt < 2 {
                    mask[k] = false;
                    continue;
                }
            }
        }
        mask
    }

    /// Compute team-conditioned `(v_left, u1, u2)` + deck-legality mask and run Round-0
    /// illegal-site pre-contraction for a 3-character opponent team.
    pub fn precontract_for_team(&self, team_char_ids: [OfficialId; 3]) -> R0ContractedChain<CHI> {
        let (v_left, u1, u2) = self.encode_team(team_char_ids);
        let legal = self.legal_mask_for_team(team_char_ids);
        self.precontract_r0(v_left, &legal, &u1, &u2)
    }

    /// Pre-contract all illegal sites for an opponent team at Round 0:
    /// `M_tilde^{[j]}(n) = u_n^{[k_j]} * W^{[k_j]}(n) * prod_{r = k_j + 1}^{k_{j+1} - 1} W^{[r]}(0)`.
    pub fn precontract_r0(
        &self,
        v_left: [f32; CHI],
        legal_mask: &[bool],
        u1: &[f32],
        u2: &[f32],
    ) -> R0ContractedChain<CHI> {
        let total = self.sites.len();
        debug_assert_eq!(legal_mask.len(), total);
        debug_assert_eq!(u1.len(), total);
        debug_assert_eq!(u2.len(), total);

        let contract_block =
            |start: usize, end: usize| -> ([[f32; CHI]; CHI], Vec<R0ContractedSite<CHI>>) {
                let leg_indices: Vec<usize> = (start..end).filter(|&k| legal_mask[k]).collect();
                let mut lead = eye_mat::<CHI>();
                let first = leg_indices.first().copied().unwrap_or(end);
                for site in &self.sites[start..first] {
                    lead = mat_mul(&lead, &site.w0);
                }
                let mut out = Vec::with_capacity(leg_indices.len());
                for (idx, &kj) in leg_indices.iter().enumerate() {
                    let nxt_k = leg_indices.get(idx + 1).copied().unwrap_or(end);
                    let mut tail = eye_mat::<CHI>();
                    for site in &self.sites[(kj + 1)..nxt_k] {
                        tail = mat_mul(&tail, &site.w0);
                    }
                    let core = &self.sites[kj];
                    let m0 = mat_mul(&core.w0, &tail);
                    let m1 = mat_mul(&mat_scale(&core.w1, u1[kj]), &tail);
                    let m2 = if core.max_copies >= 2 {
                        mat_mul(&mat_scale(&core.w2, u2[kj]), &tail)
                    } else {
                        [[0.0f32; CHI]; CHI]
                    };
                    out.push(R0ContractedSite::<CHI> {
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

        R0ContractedChain::<CHI> {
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

impl<const CHI: usize> R0ContractedChain<CHI> {
    #[inline]
    pub fn num_legal_sites(&self) -> usize {
        self.leg_sites.len() + self.non_sites.len()
    }

    fn prepare_hypergeom_weights_ex(
        &self,
        seen_counts: &[(OfficialId, u8)],
        forbid_unseen_legends: bool,
        scratch: &mut MpsSweepScratch<CHI>,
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
        // When an Arcane Legend is externally known to be impossible/used (e.g. `legend_used` or
        // `OppLegendHint::Impossible`) without a specific seen Legend card ID, forbid all unseen Legends.
        if forbid_unseen_legends && leg_observed == 0 {
            scratch.leg_c1.fill(0.0);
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

    fn run_forward_and_backward_ex(
        &self,
        seen_counts: &[(OfficialId, u8)],
        forbid_unseen_legends: bool,
        scratch: &mut MpsSweepScratch<CHI>,
    ) -> f64 {
        self.prepare_hypergeom_weights_ex(seen_counts, forbid_unseen_legends, scratch);
        let j_leg = self.leg_sites.len();
        let j_non = self.non_sites.len();

        scratch.alpha_leg.resize(j_leg + 1, [[0.0f32; CHI]; 2]);
        scratch
            .alpha_non
            .resize(j_non + 1, [[0.0f32; CHI]; Q_STATES]);
        scratch
            .beta_non
            .resize(j_non + 1, [[0.0f32; CHI]; Q_STATES]);
        scratch.beta_leg.resize(j_leg + 1, [[0.0f32; CHI]; 2]);

        // --- FORWARD PASS ---
        scratch.alpha_leg[0][0] = vec_mat_mul(&self.v_left, &self.lead_leg);
        scratch.alpha_leg[0][1] = [0.0f32; CHI];
        let mut log_s = 0.0f64;

        for (j, site) in self.leg_sites.iter().enumerate() {
            let a0 = scratch.alpha_leg[j][0];
            let a1 = scratch.alpha_leg[j][1];
            let c0 = scratch.leg_c0[j];
            let c1 = scratch.leg_c1[j];
            let mut n0 = [0.0f32; CHI];
            let mut n1 = [0.0f32; CHI];
            if c0 > 0.0 {
                vec_mat_mul_add(&a0, &site.m0, c0, &mut n0);
                vec_mat_mul_add(&a1, &site.m0, c0, &mut n1);
            }
            if c1 > 0.0 {
                vec_mat_mul_add(&a0, &site.m1, c1, &mut n1);
            }
            let sc = max_abs_vec(&n0).max(max_abs_vec(&n1)).max(1e-30);
            let inv = 1.0 / sc;
            for c in 0..CHI {
                n0[c] *= inv;
                n1[c] *= inv;
            }
            scratch.alpha_leg[j + 1][0] = n0;
            scratch.alpha_leg[j + 1][1] = n1;
            log_s += f64::from(sc).ln();
        }

        scratch.alpha_non[0] = [[0.0f32; CHI]; Q_STATES];
        scratch.alpha_non[0][0] = vec_mat_mul(&scratch.alpha_leg[j_leg][0], &self.lead_non);
        scratch.alpha_non[0][1] = vec_mat_mul(&scratch.alpha_leg[j_leg][1], &self.lead_non);

        for (j, site) in self.non_sites.iter().enumerate() {
            let c0 = scratch.non_c0[j];
            let c1 = scratch.non_c1[j];
            let c2 = scratch.non_c2[j];
            let mut nxt = [[0.0f32; CHI]; Q_STATES];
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
        scratch.beta_non[j_non] = [[0.0f32; CHI]; Q_STATES];
        scratch.beta_non[j_non][DECK_SIZE] = [1.0; CHI];

        for j in (0..j_non).rev() {
            let site = &self.non_sites[j];
            let c0 = scratch.non_c0[j];
            let c1 = scratch.non_c1[j];
            let c2 = scratch.non_c2[j];
            let mut prv = [[0.0f32; CHI]; Q_STATES];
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
            let mut p0 = [0.0f32; CHI];
            let mut p1 = [0.0f32; CHI];
            if c0 > 0.0 {
                vec_mat_mul_add(&b0, &site.m0_t, c0, &mut p0);
                vec_mat_mul_add(&b1, &site.m0_t, c0, &mut p1);
            }
            if c1 > 0.0 {
                vec_mat_mul_add(&b1, &site.m1_t, c1, &mut p0);
            }
            let sc = max_abs_vec(&p0).max(max_abs_vec(&p1)).max(1e-30);
            let inv = 1.0 / sc;
            for c in 0..CHI {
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
        scratch: &mut MpsSweepScratch<CHI>,
    ) -> MpsPosteriorMarginals {
        self.forward_backward_with_legend_forbid(seen_counts, false, scratch)
    }

    /// Variant of [`Self::forward_backward`] that can also forbid all unseen Arcane Legends when
    /// `legend_used` / `OppLegendHint::Impossible` is known without a specific seen Legend card ID.
    pub fn forward_backward_with_legend_forbid(
        &self,
        seen_counts: &[(OfficialId, u8)],
        forbid_unseen_legends: bool,
        scratch: &mut MpsSweepScratch<CHI>,
    ) -> MpsPosteriorMarginals {
        let log_z = self.run_forward_and_backward_ex(seen_counts, forbid_unseen_legends, scratch);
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

    /// Compute `(official_id, exp_remaining)` pairs for all legal sites from an already-computed
    /// forward-backward `scratch` state (sorted ascending by `OfficialId` for binary search).
    fn extract_exp_remaining_from_scratch(
        &self,
        scratch: &MpsSweepScratch<CHI>,
        out_pairs: &mut Vec<(OfficialId, f32)>,
    ) {
        out_pairs.clear();
        out_pairs.reserve(self.num_legal_sites());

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
            let p1 = w1 / tot;
            let rem = (p1 - f32::from(scratch.leg_seen[j])).max(0.0);
            out_pairs.push((site.official_id, rem));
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
            let p1 = w1 / tot;
            let p2 = w2 / tot;
            let rem = (p1 + 2.0 * p2 - f32::from(scratch.non_seen[j])).max(0.0);
            out_pairs.push((site.official_id, rem));
        }

        out_pairs.sort_unstable_by_key(|&(oid, _)| oid);
    }

    /// Exact ancestral left-to-right sampling of remaining unseen cards from `P(n | S, T)`.
    /// Strictly conserves `U(1)` (`len == 30 - K_seen`), `max_copies`, and `Z_2` (`<= 1` Legend)
    /// with zero rejection sampling.
    pub fn sample_exact_remaining(
        &self,
        seen_counts: &[(OfficialId, u8)],
        scratch: &mut MpsSweepScratch<CHI>,
        rng: &mut MinStdRng,
    ) -> Vec<OfficialId> {
        self.sample_exact_remaining_with_legend_forbid(seen_counts, false, scratch, rng)
    }

    /// Variant of [`Self::sample_exact_remaining`] honoring `forbid_unseen_legends`.
    pub fn sample_exact_remaining_with_legend_forbid(
        &self,
        seen_counts: &[(OfficialId, u8)],
        forbid_unseen_legends: bool,
        scratch: &mut MpsSweepScratch<CHI>,
        rng: &mut MinStdRng,
    ) -> Vec<OfficialId> {
        let _ = self.run_forward_and_backward_ex(seen_counts, forbid_unseen_legends, scratch);
        self.sample_exact_remaining_from_scratch(scratch, rng)
    }

    /// Draw one exact ancestral sample from an already-computed backward table in `scratch`.
    pub fn sample_exact_remaining_from_scratch(
        &self,
        scratch: &MpsSweepScratch<CHI>,
        rng: &mut MinStdRng,
    ) -> Vec<OfficialId> {
        let mut out = Vec::with_capacity(DECK_SIZE);

        let mut cur_vec = vec_mat_mul(&self.v_left, &self.lead_leg);
        let mut cur_q = 0usize;

        for (j, site) in self.leg_sites.iter().enumerate() {
            if cur_q > 1 {
                return Vec::new();
            }
            let c0 = scratch.leg_c0[j];
            let c1 = scratch.leg_c1[j];
            let v0 = vec_mat_mul(&cur_vec, &site.m0);
            let w0 = if c0 > 0.0 {
                let w = dot_vec(&v0, &scratch.beta_leg[j + 1][cur_q]) * c0;
                if w.is_finite() && w > 0.0 { w } else { 0.0 }
            } else {
                0.0
            };
            let (v1, w1) = if cur_q == 0 && c1 > 0.0 {
                let v1 = vec_mat_mul(&cur_vec, &site.m1);
                let w = dot_vec(&v1, &scratch.beta_leg[j + 1][1]) * c1;
                (v1, if w.is_finite() && w > 0.0 { w } else { 0.0 })
            } else {
                ([0.0f32; CHI], 0.0)
            };
            let tot = w0 + w1;
            if !(tot > 0.0 && tot.is_finite()) {
                return Vec::new();
            }
            let r =
                ((rng.next_u32() as f32) / 2_147_483_648.0).clamp(0.0, 1.0 - f32::EPSILON) * tot;
            let chosen_n: u8 = if w0 > 0.0 && (w1 <= 0.0 || r < w0) {
                cur_vec = normalize_vec(v0);
                0
            } else if w1 > 0.0 && cur_q == 0 {
                cur_vec = normalize_vec(v1);
                cur_q = 1;
                1
            } else {
                return Vec::new();
            };
            for _ in scratch.leg_seen[j]..chosen_n {
                out.push(site.official_id);
            }
        }

        cur_vec = normalize_vec(vec_mat_mul(&cur_vec, &self.lead_non));

        for (j, site) in self.non_sites.iter().enumerate() {
            if cur_q > DECK_SIZE {
                return Vec::new();
            }
            let c0 = scratch.non_c0[j];
            let c1 = scratch.non_c1[j];
            let c2 = scratch.non_c2[j];
            let b = &scratch.beta_non[j + 1];

            let (v0, w0) = if c0 > 0.0 {
                let v = vec_mat_mul(&cur_vec, &site.m0);
                let w = dot_vec(&v, &b[cur_q]) * c0;
                (v, if w.is_finite() && w > 0.0 { w } else { 0.0 })
            } else {
                ([0.0f32; CHI], 0.0)
            };
            let (v1, w1) = if c1 > 0.0 && cur_q < DECK_SIZE {
                let v = vec_mat_mul(&cur_vec, &site.m1);
                let w = dot_vec(&v, &b[cur_q + 1]) * c1;
                (v, if w.is_finite() && w > 0.0 { w } else { 0.0 })
            } else {
                ([0.0f32; CHI], 0.0)
            };
            let (v2, w2) = if c2 > 0.0 && cur_q + 2 <= DECK_SIZE {
                let v = vec_mat_mul(&cur_vec, &site.m2);
                let w = dot_vec(&v, &b[cur_q + 2]) * c2;
                (v, if w.is_finite() && w > 0.0 { w } else { 0.0 })
            } else {
                ([0.0f32; CHI], 0.0)
            };

            let tot = w0 + w1 + w2;
            if !(tot > 0.0 && tot.is_finite()) {
                return Vec::new();
            }
            let r =
                ((rng.next_u32() as f32) / 2_147_483_648.0).clamp(0.0, 1.0 - f32::EPSILON) * tot;
            let chosen_n: u8 = if w0 > 0.0 && (r < w0 || (w1 <= 0.0 && w2 <= 0.0)) {
                cur_vec = normalize_vec(v0);
                0
            } else if w1 > 0.0 && cur_q < DECK_SIZE && (r < w0 + w1 || w2 <= 0.0) {
                cur_vec = normalize_vec(v1);
                cur_q += 1;
                1
            } else if w2 > 0.0 && cur_q + 2 <= DECK_SIZE {
                cur_vec = normalize_vec(v2);
                cur_q += 2;
                2
            } else {
                return Vec::new();
            };
            for _ in scratch.non_seen[j]..chosen_n {
                out.push(site.official_id);
            }
        }

        out
    }
}

/// Runtime-dispatched `U(1) x Z_2` MPS model supporting both `chi = 8` (v1) and `chi = 12` (v2).
#[derive(Debug)]
pub enum LoadedMpsModel {
    Chi8(Box<U1Z2MpsModel<MPS_CHI>>),
    Chi12(Box<U1Z2MpsModel<MPS_CHI_V2>>),
}

impl LoadedMpsModel {
    /// Load an RMPS v1/v3 binary buffer, auto-dispatching `chi = 8` or `chi = 12`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 {
            return Err("unexpected EOF reading RMPS header".to_string());
        }
        if &bytes[0..4] != RMPS_MAGIC {
            return Err(format!(
                "invalid RMPS magic: expected {:?}, got {:?}",
                RMPS_MAGIC,
                &bytes[0..4]
            ));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != RMPS_VERSION && version != RMPS_VERSION_V3 {
            return Err(format!(
                "unsupported RMPS version {version} (expected {RMPS_VERSION} or {RMPS_VERSION_V3})"
            ));
        }
        let chi = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        match chi {
            MPS_CHI => Ok(Self::Chi8(Box::new(U1Z2MpsModel::<MPS_CHI>::from_bytes(
                bytes,
            )?))),
            MPS_CHI_V2 => Ok(Self::Chi12(Box::new(
                U1Z2MpsModel::<MPS_CHI_V2>::from_bytes(bytes)?,
            ))),
            other => Err(format!(
                "unsupported RMPS bond dimension chi={other} (supported: {MPS_CHI}, {MPS_CHI_V2})"
            )),
        }
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read RMPS file `{}`: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    #[inline]
    pub fn chi(&self) -> usize {
        match self {
            Self::Chi8(_) => MPS_CHI,
            Self::Chi12(_) => MPS_CHI_V2,
        }
    }

    #[inline]
    pub fn precontract_for_team(&self, team_char_ids: [OfficialId; 3]) -> LoadedR0Chain {
        match self {
            Self::Chi8(m) => LoadedR0Chain::Chi8(Box::new(m.precontract_for_team(team_char_ids))),
            Self::Chi12(m) => LoadedR0Chain::Chi12(Box::new(m.precontract_for_team(team_char_ids))),
        }
    }
}

/// Runtime-dispatched Round-0 pre-contracted MPS chain (`chi = 8` or `chi = 12`).
#[derive(Clone, Debug)]
pub enum LoadedR0Chain {
    Chi8(Box<R0ContractedChain<MPS_CHI>>),
    Chi12(Box<R0ContractedChain<MPS_CHI_V2>>),
}

impl LoadedR0Chain {
    #[inline]
    pub fn num_legal_sites(&self) -> usize {
        match self {
            Self::Chi8(c) => c.num_legal_sites(),
            Self::Chi12(c) => c.num_legal_sites(),
        }
    }
}

/// Thread-safe loaded MPS model (`chi = 8` or `chi = 12`) with per-team R0-contracted chain cache.
/// Pre-contracts each opponent 3-character team once (Round 0) so per-move inference
/// performs zero R0 pre-contractions and zero sweep-buffer allocations.
#[derive(Debug)]
pub struct CachedMpsPrior {
    model: LoadedMpsModel,
    r0_cache: RwLock<HashMap<[OfficialId; 3], Arc<LoadedR0Chain>>>,
}

impl CachedMpsPrior {
    pub fn new(model: U1Z2MpsModel<MPS_CHI>) -> Self {
        Self::new_loaded(LoadedMpsModel::Chi8(Box::new(model)))
    }

    pub fn new_loaded(model: LoadedMpsModel) -> Self {
        Self {
            model,
            r0_cache: RwLock::new(HashMap::new()),
        }
    }

    #[inline]
    pub fn model(&self) -> &LoadedMpsModel {
        &self.model
    }

    /// Look up or pre-contract the Round-0 legal chain for `team_char_ids` (order-invariant).
    pub fn get_or_precontract(&self, mut team_char_ids: [OfficialId; 3]) -> Arc<LoadedR0Chain> {
        team_char_ids.sort_unstable();
        if let Ok(guard) = self.r0_cache.read()
            && let Some(chain) = guard.get(&team_char_ids)
        {
            return Arc::clone(chain);
        }
        let chain = Arc::new(self.model.precontract_for_team(team_char_ids));
        if let Ok(mut guard) = self.r0_cache.write() {
            let entry = guard
                .entry(team_char_ids)
                .or_insert_with(|| Arc::clone(&chain));
            return Arc::clone(entry);
        }
        chain
    }
}

#[derive(Default)]
struct TlsMpsScratchPair {
    chi8: MpsSweepScratch<MPS_CHI>,
    chi12: MpsSweepScratch<MPS_CHI_V2>,
}

thread_local! {
    static TLS_MPS_SCRATCH: RefCell<TlsMpsScratchPair> = RefCell::new(TlsMpsScratchPair::default());
}

fn ensure_tls_sweep_loaded(
    chain: &Arc<LoadedR0Chain>,
    seen_counts: &[(OfficialId, u8)],
    forbid_unseen_legends: bool,
    pair: &mut TlsMpsScratchPair,
) -> f64 {
    match chain.as_ref() {
        LoadedR0Chain::Chi8(c) => {
            let sc = &mut pair.chi8;
            let hit = sc
                .cached_chain
                .as_ref()
                .is_some_and(|w| w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, chain)))
                && sc.cached_forbid_legends == forbid_unseen_legends
                && sc.cached_seen.as_slice() == seen_counts;
            if hit {
                return sc.cached_log_z;
            }
            let log_z = c.run_forward_and_backward_ex(seen_counts, forbid_unseen_legends, sc);
            sc.cached_chain = Some(Arc::downgrade(chain));
            sc.cached_seen.clear();
            sc.cached_seen.extend_from_slice(seen_counts);
            sc.cached_forbid_legends = forbid_unseen_legends;
            sc.cached_log_z = log_z;
            log_z
        }
        LoadedR0Chain::Chi12(c) => {
            let sc = &mut pair.chi12;
            let hit = sc
                .cached_chain
                .as_ref()
                .is_some_and(|w| w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, chain)))
                && sc.cached_forbid_legends == forbid_unseen_legends
                && sc.cached_seen.as_slice() == seen_counts;
            if hit {
                return sc.cached_log_z;
            }
            let log_z = c.run_forward_and_backward_ex(seen_counts, forbid_unseen_legends, sc);
            sc.cached_chain = Some(Arc::downgrade(chain));
            sc.cached_seen.clear();
            sc.cached_seen.extend_from_slice(seen_counts);
            sc.cached_forbid_legends = forbid_unseen_legends;
            sc.cached_log_z = log_z;
            log_z
        }
    }
}

/// Run forward-backward on the thread-local zero-alloc `MpsSweepScratch` (also warming the
/// backward table for subsequent [`sample_exact_remaining_cached`] calls on the same root state).
pub fn forward_backward_exp_remaining_cached(
    chain: &Arc<LoadedR0Chain>,
    seen_counts: &[(OfficialId, u8)],
    forbid_unseen_legends: bool,
) -> (Vec<(OfficialId, f32)>, f64) {
    TLS_MPS_SCRATCH.with(|cell| {
        let mut pair = cell.borrow_mut();
        let log_z = ensure_tls_sweep_loaded(chain, seen_counts, forbid_unseen_legends, &mut pair);
        let mut pairs = Vec::with_capacity(chain.num_legal_sites());
        match chain.as_ref() {
            LoadedR0Chain::Chi8(c) => {
                c.extract_exp_remaining_from_scratch(&pair.chi8, &mut pairs);
            }
            LoadedR0Chain::Chi12(c) => {
                c.extract_exp_remaining_from_scratch(&pair.chi12, &mut pairs);
            }
        }
        (pairs, log_z)
    })
}

/// Draw one exact ancestral sample reusing the thread-local cached backward sweep when
/// `(chain, seen_counts, forbid_unseen_legends)` matches the last root sweep.
pub fn sample_exact_remaining_cached(
    chain: &Arc<LoadedR0Chain>,
    seen_counts: &[(OfficialId, u8)],
    forbid_unseen_legends: bool,
    rng: &mut MinStdRng,
) -> Vec<OfficialId> {
    TLS_MPS_SCRATCH.with(|cell| {
        let mut pair = cell.borrow_mut();
        let _ = ensure_tls_sweep_loaded(chain, seen_counts, forbid_unseen_legends, &mut pair);
        match chain.as_ref() {
            LoadedR0Chain::Chi8(c) => c.sample_exact_remaining_from_scratch(&pair.chi8, rng),
            LoadedR0Chain::Chi12(c) => c.sample_exact_remaining_from_scratch(&pair.chi12, rng),
        }
    })
}

fn resolve_default_mps_prior_path() -> Option<PathBuf> {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for rel in DEFAULT_MPS_PRIOR_CANDIDATES {
        let cwd_p = PathBuf::from(rel);
        if cwd_p.exists() {
            return Some(cwd_p);
        }
        let repo_p = repo_root.join(rel);
        if repo_p.exists() {
            return Some(repo_p);
        }
    }
    None
}

/// Validate default RMPS checkpoint candidates in priority order
/// (`v4` -> `v3` -> `v2` -> `chi8`), returning the first existing valid path.
pub fn validate_default_mps_prior() -> Result<PathBuf, String> {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut errors: Vec<String> = Vec::new();
    for rel in DEFAULT_MPS_PRIOR_CANDIDATES {
        for cand in [PathBuf::from(rel), repo_root.join(rel)] {
            if !cand.exists() {
                continue;
            }
            match LoadedMpsModel::from_file(&cand) {
                Ok(_) => return Ok(cand),
                Err(e) => errors.push(format!("{}: {e}", cand.display())),
            }
        }
    }
    if errors.is_empty() {
        Err(format!(
            "no default MPS prior found (checked {:?})",
            DEFAULT_MPS_PRIOR_CANDIDATES
        ))
    } else {
        Err(format!(
            "no valid default MPS prior found (parse errors: {})",
            errors.join("; ")
        ))
    }
}

/// Validate that an explicitly configured `--mps-prior-path` exists and parses cleanly.
pub fn validate_mps_prior_path(path: &str) -> Result<(), String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("MPS prior path is empty".to_string());
    }
    let p = PathBuf::from(trimmed);
    LoadedMpsModel::from_file(&p)
        .map(|_| ())
        .map_err(|e| format!("failed to load --mps-prior-path {}: {e}", p.display()))
}

/// Load and process-cache a `CachedMpsPrior` by path (or auto-resolve
/// `runs/mps_prior_{v4,v3,v2,chi8}.bin` when `path` is `None`). Logs parse errors
/// unconditionally and avoids caching `None` for explicit paths.
pub fn load_cached_mps_prior(path: Option<&str>) -> Option<Arc<CachedMpsPrior>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Option<Arc<CachedMpsPrior>>>>> = OnceLock::new();
    let explicit = path.map(str::trim).filter(|s| !s.is_empty());
    let resolved = match explicit {
        Some(p) => PathBuf::from(p),
        None => resolve_default_mps_prior_path()?,
    };
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = map.lock()
        && let Some(entry) = guard.get(&resolved)
    {
        return entry.clone();
    }
    let loaded = match LoadedMpsModel::from_file(&resolved) {
        Ok(m) => Some(Arc::new(CachedMpsPrior::new_loaded(m))),
        Err(e) => {
            eprintln!(
                "[retaim-search] ERROR: failed to load MPS prior {}: {e}",
                resolved.display()
            );
            if explicit.is_some() {
                return None;
            }
            None
        }
    };
    if let Ok(mut guard) = map.lock() {
        let entry = guard.entry(resolved).or_insert_with(|| loaded.clone());
        return entry.clone();
    }
    loaded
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
fn dot_vec<const CHI: usize>(a: &[f32; CHI], b: &[f32; CHI]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..CHI {
        s += a[i] * b[i];
    }
    s
}

#[inline(always)]
fn normalize_vec<const CHI: usize>(mut v: [f32; CHI]) -> [f32; CHI] {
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
            let mut w0 = [[0.0f32; MPS_CHI]; MPS_CHI];
            let mut w1 = [[0.0f32; MPS_CHI]; MPS_CHI];
            let mut w2 = [[0.0f32; MPS_CHI]; MPS_CHI];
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
            team_encoder: None,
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

    fn build_synthetic_model_with_encoder() -> U1Z2MpsModel {
        use retaim_core::deck_pool::is_obtainable_action_card;

        let mut legends = Vec::new();
        let mut non_legends = Vec::new();
        for ed in REGISTRY_V2.entities {
            if !is_obtainable_action_card(ed) {
                continue;
            }
            if (ed.tags & tag_bit::LEGEND) != 0 {
                legends.push(ed.official_id);
            } else {
                non_legends.push(ed.official_id);
            }
        }
        legends.sort_unstable();
        non_legends.sort_unstable();
        let n_legend = legends.len();
        let all_oids: Vec<OfficialId> = legends.into_iter().chain(non_legends).collect();
        let mut base = build_synthetic_model(n_legend, all_oids.len() - n_legend);
        for (site, &oid) in base.sites.iter_mut().zip(all_oids.iter()) {
            site.official_id = oid;
            if let Some(di) = REGISTRY_V2.find_entity(oid) {
                let ed = &REGISTRY_V2.entities[usize::from(di)];
                site.max_copies = retaim_core::deck_pool::card_max_copies(ed) as u8;
                site.is_legend = (ed.tags & tag_bit::LEGEND) != 0;
            }
        }

        let char_ids: Vec<OfficialId> = REGISTRY_V2
            .characters
            .iter()
            .map(|c| c.official_id)
            .collect();
        let n_chars = char_ids.len();
        let char_emb_dim = 8usize;
        let hidden_dim = 16usize;
        let in_dim = 3 * char_emb_dim + MPS_TEAM_FEAT_DIM;
        let n_sites = base.sites.len();
        let mut rng = MinStdRng::new(1234567);
        let mut rand_vec = |len: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    let u = (rng.next_u32() as f32) / 2_147_483_647.0;
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let mut char_id_to_idx = HashMap::with_capacity(n_chars);
        for (i, &cid) in char_ids.iter().enumerate() {
            char_id_to_idx.insert(cid, i);
        }
        base.team_encoder = Some(MpsTeamEncoder {
            rmps_version: RMPS_VERSION,
            char_ids,
            char_id_to_idx,
            char_emb_dim,
            n_char_feats: MPS_TEAM_FEAT_DIM,
            hidden_dim,
            char_emb: rand_vec(n_chars * char_emb_dim, 0.2),
            fc1_w: rand_vec(hidden_dim * in_dim, 0.1),
            fc1_b: rand_vec(hidden_dim, 0.05),
            fc2_w: rand_vec(hidden_dim * hidden_dim, 0.1),
            fc2_b: rand_vec(hidden_dim, 0.05),
            vl_w: rand_vec(MPS_CHI * hidden_dim, 0.1),
            vl_b: rand_vec(MPS_CHI, 0.05),
            aff_w: rand_vec(n_sites * hidden_dim, 0.1),
            aff_b: rand_vec(n_sites, 0.05),
            bias1: vec![-2.5; n_sites],
            bias2: vec![-3.0; n_sites],
        });
        base
    }

    #[test]
    fn binary_roundtrip_team_conditioning_and_u1_z2_conservation() {
        let model = build_synthetic_model_with_encoder();
        let bytes = model.to_bytes().expect("serialize synthetic RMPS");
        let loaded = U1Z2MpsModel::from_bytes(&bytes).expect("deserialize RMPS");
        assert_eq!(loaded.sites.len(), model.sites.len());
        assert_eq!(loaded.n_legend_sites, model.n_legend_sites);

        // Corrupt magic / truncated buffer must fail cleanly.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(U1Z2MpsModel::<MPS_CHI>::from_bytes(&bad_magic).is_err());
        assert!(U1Z2MpsModel::<MPS_CHI>::from_bytes(&bytes[..bytes.len() - 4]).is_err());

        // Team conditioning must be permutation-invariant and produce valid simplex v_left & positive u1/u2.
        let team_a = [
            REGISTRY_V2.characters[0].official_id,
            REGISTRY_V2.characters[1].official_id,
            REGISTRY_V2.characters[2].official_id,
        ];
        let team_b = [team_a[2], team_a[0], team_a[1]];
        let (vl_orig, u1_orig, u2_orig) = model.encode_team(team_a);
        let (vl_a, u1_a, u2_a) = loaded.encode_team(team_a);
        let (vl_b, u1_b, u2_b) = loaded.encode_team(team_b);
        let vl_sum: f32 = vl_a.iter().sum();
        assert!((vl_sum - 1.0).abs() < 1e-5, "v_left sum={vl_sum}");
        for c in 0..MPS_CHI {
            assert!((vl_orig[c] - vl_a[c]).abs() < 1e-6);
            assert!((vl_a[c] - vl_b[c]).abs() < 1e-6);
            assert!(vl_a[c] >= 0.0);
        }
        for k in 0..loaded.sites.len() {
            assert!((u1_orig[k] - u1_a[k]).abs() < 1e-6);
            assert!((u2_orig[k] - u2_a[k]).abs() < 1e-6);
            assert!((u1_a[k] - u1_b[k]).abs() < 1e-6);
            assert!((u2_a[k] - u2_b[k]).abs() < 1e-6);
            assert!(u1_a[k] > 0.0 && u2_a[k] > 0.0);
        }

        // R0 precontraction + forward-backward + cached sampling enforce exact U(1) x Z_2.
        let cached = CachedMpsPrior::new(loaded);
        let chain1 = cached.get_or_precontract(team_a);
        let chain2 = cached.get_or_precontract(team_b);
        assert!(
            Arc::ptr_eq(&chain1, &chain2),
            "permuted team must hit R0 cache"
        );
        let LoadedR0Chain::Chi8(ref c1_inner) = *chain1 else {
            panic!("expected Chi8");
        };
        let seen = [
            (c1_inner.non_sites[0].official_id, 1u8),
            (c1_inner.non_sites[1].official_id, 2u8),
        ];
        let (exp_rem_open, lz_open) = forward_backward_exp_remaining_cached(&chain1, &seen, false);
        assert!(lz_open.is_finite());
        let sum_open: f32 = exp_rem_open.iter().map(|&(_, v)| v).sum();
        assert!(
            (sum_open - 27.0).abs() < 1e-3,
            "expected U(1) remaining sum 27.0, got {sum_open}"
        );

        let (exp_rem_noleg, lz_noleg) = forward_backward_exp_remaining_cached(&chain1, &seen, true);
        assert!(lz_noleg.is_finite());
        let sum_noleg: f32 = exp_rem_noleg.iter().map(|&(_, v)| v).sum();
        assert!(
            (sum_noleg - 27.0).abs() < 1e-3,
            "expected U(1) remaining sum 27.0 with forbid_legends, got {sum_noleg}"
        );
        for site in &c1_inner.leg_sites {
            let p = exp_rem_noleg
                .binary_search_by_key(&site.official_id, |&(id, _)| id)
                .map_or(0.0, |i| exp_rem_noleg[i].1);
            assert!(
                p < 1e-6,
                "forbid_unseen_legends must zero legend prob, got {p}"
            );
        }

        let mut rng = MinStdRng::new(7777);
        for _ in 0..20 {
            let sample = sample_exact_remaining_cached(&chain1, &seen, true, &mut rng);
            assert_eq!(sample.len(), 27);
            for &oid in &sample {
                let is_leg = c1_inner.leg_sites.iter().any(|s| s.official_id == oid);
                assert!(
                    !is_leg,
                    "sampled legend {oid} when forbid_unseen_legends=true"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn verify_exported_rmps_golden_parity() {
        let p = if Path::new("runs/mps_prior_chi8.bin").exists() {
            "runs/mps_prior_chi8.bin".to_string()
        } else {
            format!(
                "{}/../../runs/mps_prior_chi8.bin",
                env!("CARGO_MANIFEST_DIR")
            )
        };
        let cached = load_cached_mps_prior(Some(&p))
            .expect("runs/mps_prior_chi8.bin must exist for golden parity check");
        let team = [1101u32, 1105, 1202];
        let seen = [(211011u32, 2u8), (212021, 1), (312004, 2)];

        let LoadedMpsModel::Chi8(ref mdl8) = *cached.model() else {
            panic!("expected Chi8");
        };
        let (vl_rust, _u1, _u2) = mdl8.encode_team(team);
        let chain = cached.get_or_precontract(team);
        let LoadedR0Chain::Chi8(ref c_inner) = *chain else {
            panic!("expected Chi8");
        };
        let mut scratch = MpsSweepScratch::default();
        let marg = c_inner.forward_backward(&seen, &mut scratch);

        let py_vl: [f32; MPS_CHI] = [
            0.462_108_88,
            0.138_386_93,
            0.024_559_766,
            0.021_702_304,
            0.041_110_076,
            0.278_443_5,
            0.010_624_804,
            0.023_063_779,
        ];
        let py_log_z = 29.191_868_551_548_03f64;
        let py_top5: [(OfficialId, f32); 5] = [
            (331102, 1.195_496_5),
            (331101, 1.174_169_3),
            (332004, 1.068_890_1),
            (332006, 0.779_285_1),
            (311204, 0.714_900_3),
        ];

        let max_vl_diff = vl_rust
            .iter()
            .zip(py_vl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let log_z_diff = (marg.log_z - py_log_z).abs();
        let sum_rem: f32 = marg.exp_remaining.iter().sum();

        let mut indexed: Vec<(OfficialId, f32)> = mdl8
            .sites
            .iter()
            .enumerate()
            .map(|(k, s)| (s.official_id, marg.exp_remaining[k]))
            .collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut max_top5_diff = 0.0f32;
        for (i, &(py_oid, py_val)) in py_top5.iter().enumerate() {
            let (rs_oid, rs_val) = indexed[i];
            assert_eq!(rs_oid, py_oid, "top5 rank {i} oid mismatch");
            let d = (rs_val - py_val).abs();
            if d > max_top5_diff {
                max_top5_diff = d;
            }
        }
        println!(
            "=== RMPS GOLDEN PARITY (Python vs Rust) ===\n\
             max_v_left_diff = {max_vl_diff:.3e}\n\
             log_z_diff      = {log_z_diff:.3e} (rust={:.6}, py={py_log_z:.6})\n\
             sum_exp_rem     = {sum_rem:.6}\n\
             max_top5_diff   = {max_top5_diff:.3e}",
            marg.log_z,
        );
        assert!(max_vl_diff < 1e-4, "v_left diff {max_vl_diff}");
        assert!(log_z_diff < 1e-4, "log_z diff {log_z_diff}");
        assert!((sum_rem - 25.0).abs() < 1e-3, "sum_rem {sum_rem}");
        assert!(max_top5_diff < 1e-4, "top5 diff {max_top5_diff}");
    }

    #[test]
    fn chi12_loaded_model_roundtrip_and_cached_sampling_enforce_constraints() {
        let mut rng = MinStdRng::new(20261225);
        let next_f = |r: &mut MinStdRng| -> f32 { (r.next_u32() as f32) / 2_147_483_647.0 };
        let n_leg = 4usize;
        let n_non = 40usize;
        let total = n_leg + n_non;
        let mut sites = Vec::with_capacity(total);
        for k in 0..total {
            let is_legend = k < n_leg;
            let mut w0 = [[0.0f32; MPS_CHI_V2]; MPS_CHI_V2];
            let mut w1 = [[0.0f32; MPS_CHI_V2]; MPS_CHI_V2];
            let mut w2 = [[0.0f32; MPS_CHI_V2]; MPS_CHI_V2];
            for r in 0..MPS_CHI_V2 {
                let mut rs = 0.0f32;
                for c in 0..MPS_CHI_V2 {
                    let v = if r == c { 1.0 } else { 0.04 * next_f(&mut rng) };
                    w0[r][c] = v;
                    rs += v;
                    w1[r][c] = if r == c { 0.7 } else { 0.06 * next_f(&mut rng) };
                    w2[r][c] = if is_legend {
                        0.0
                    } else if r == c {
                        0.5
                    } else {
                        0.05 * next_f(&mut rng)
                    };
                }
                for v in &mut w0[r] {
                    *v /= rs;
                }
            }
            sites.push(MpsSiteCore::<MPS_CHI_V2> {
                official_id: 300_000 + k as u32,
                max_copies: if is_legend { 1 } else { 2 },
                is_legend,
                w0,
                w1,
                w2,
            });
        }
        let m12 = U1Z2MpsModel::<MPS_CHI_V2> {
            sites,
            n_legend_sites: n_leg,
            team_encoder: None,
        };
        let chain12 = Arc::new(LoadedR0Chain::Chi12(Box::new(m12.precontract_r0(
            [1.0 / (MPS_CHI_V2 as f32); MPS_CHI_V2],
            &vec![true; total],
            &vec![1.0; total],
            &vec![1.0; total],
        ))));
        let seen = [(300_004u32, 1u8), (300_005, 2)];
        let (exp_rem, lz) = forward_backward_exp_remaining_cached(&chain12, &seen, true);
        assert!(lz.is_finite());
        let sum_rem: f32 = exp_rem.iter().map(|&(_, v)| v).sum();
        assert!((sum_rem - 27.0).abs() < 1e-3, "sum_rem={sum_rem}");
        let sample = sample_exact_remaining_cached(&chain12, &seen, true, &mut rng);
        assert_eq!(sample.len(), 27);
        assert!(sample.iter().all(|&oid| oid >= 300_004));
        let mut bad = Vec::new();
        bad.extend_from_slice(RMPS_MAGIC);
        bad.extend_from_slice(&RMPS_VERSION.to_le_bytes());
        bad.extend_from_slice(&7u32.to_le_bytes());
        assert!(LoadedMpsModel::from_bytes(&bad).is_err());
    }

    #[test]
    #[ignore]
    fn verify_exported_rmps_v2_golden_parity() {
        let cached = load_cached_mps_prior(Some("../../runs/mps_prior_v2.bin"))
            .or_else(|| load_cached_mps_prior(Some("runs/mps_prior_v2.bin")))
            .expect("runs/mps_prior_v2.bin must exist for v2 golden parity check");
        let team = [1101u32, 1105, 1202];
        let seen = [(211011u32, 2u8), (212021, 1), (312004, 2)];

        let LoadedMpsModel::Chi8(ref mdl8) = *cached.model() else {
            panic!("expected Chi8");
        };
        let (vl_rust, _u1, _u2) = mdl8.encode_team(team);
        let chain = cached.get_or_precontract(team);
        let LoadedR0Chain::Chi8(ref c_inner) = *chain else {
            panic!("expected Chi8");
        };
        let mut scratch = MpsSweepScratch::default();
        let marg = c_inner.forward_backward(&seen, &mut scratch);

        let py_vl: [f32; MPS_CHI] = [
            0.488_695_1,
            0.101_452_94,
            0.013_431_985,
            0.005_284_548,
            0.037_012_59,
            0.289_318_77,
            0.006_907_504,
            0.057_896_61,
        ];
        let py_log_z = 31.891_695_338_953_88_f64;
        let py_top5: [(OfficialId, f32); 5] = [
            (331102, 1.601_798_9),
            (331101, 1.587_138),
            (332004, 1.205_089_2),
            (332006, 0.891_027_3),
            (333003, 0.767_518_5),
        ];

        let max_vl_diff = vl_rust
            .iter()
            .zip(py_vl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let log_z_diff = (marg.log_z - py_log_z).abs();
        let sum_rem: f32 = marg.exp_remaining.iter().sum();

        let mut indexed: Vec<(OfficialId, f32)> = mdl8
            .sites
            .iter()
            .enumerate()
            .map(|(k, s)| (s.official_id, marg.exp_remaining[k]))
            .collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut max_top5_diff = 0.0f32;
        for (i, &(py_oid, py_val)) in py_top5.iter().enumerate() {
            let (rs_oid, rs_val) = indexed[i];
            assert_eq!(rs_oid, py_oid, "v2 top5 rank {i} oid mismatch");
            let d = (rs_val - py_val).abs();
            if d > max_top5_diff {
                max_top5_diff = d;
            }
        }
        println!(
            "=== RMPS V2 GOLDEN PARITY (Python vs Rust) ===\n\
             max_v_left_diff = {max_vl_diff:.3e}\n\
             log_z_diff      = {log_z_diff:.3e} (rust={:.6}, py={py_log_z:.6})\n\
             sum_exp_rem     = {sum_rem:.6}\n\
             max_top5_diff   = {max_top5_diff:.3e}",
            marg.log_z,
        );
        assert!(max_vl_diff < 1e-4, "v2 v_left diff {max_vl_diff}");
        assert!(log_z_diff < 1e-4, "v2 log_z diff {log_z_diff}");
        assert!((sum_rem - 25.0).abs() < 1e-3, "v2 sum_rem {sum_rem}");
        assert!(max_top5_diff < 1e-4, "v2 top5 diff {max_top5_diff}");
    }

    #[test]
    fn sample_exact_remaining_zero_mass_or_impossible_evidence_returns_empty_without_panic() {
        let n_leg = 2usize;
        let n_non = 18usize;
        let total = n_leg + n_non;
        let mut sites = Vec::with_capacity(total);
        for k in 0..total {
            let is_legend = k < n_leg;
            let mut w0 = [[0.0f32; MPS_CHI]; MPS_CHI];
            let mut w1 = [[0.0f32; MPS_CHI]; MPS_CHI];
            let mut w2 = [[0.0f32; MPS_CHI]; MPS_CHI];
            for r in 0..MPS_CHI {
                w0[r][r] = 1.0;
                w1[r][r] = 1.0;
                if !is_legend {
                    w2[r][r] = 1.0;
                }
            }
            sites.push(MpsSiteCore::<MPS_CHI> {
                official_id: 300_000 + k as u32,
                max_copies: if is_legend { 1 } else { 2 },
                is_legend,
                w0,
                w1,
                w2,
            });
        }
        let model = U1Z2MpsModel::<MPS_CHI> {
            sites,
            n_legend_sites: n_leg,
            team_encoder: None,
        };
        let chain = model.precontract_r0(
            [1.0 / (MPS_CHI as f32); MPS_CHI],
            &vec![true; total],
            &vec![1.0; total],
            &vec![1.0; total],
        );

        let mut rng = MinStdRng::new(42);
        let mut scratch = MpsSweepScratch::default();

        // 1. Impossible evidence: 16 non-legend cards x 2 copies = 32 > DECK_SIZE (30).
        let overfull_seen: Vec<(OfficialId, u8)> = (0..16)
            .map(|i| (300_000 + (n_leg + i) as u32, 2u8))
            .collect();
        for _ in 0..20 {
            let s = chain.sample_exact_remaining_with_legend_forbid(
                &overfull_seen,
                true,
                &mut scratch,
                &mut rng,
            );
            assert!(s.is_empty(), "expected empty fallback on >DECK_SIZE seen");
        }

        // 2. Zeroed backward tables in both `beta_leg` and `beta_non` must return empty cleanly.
        let valid_seen = [(300_002u32, 1u8)];
        let _ = chain.run_forward_and_backward_ex(&valid_seen, false, &mut scratch);
        scratch.beta_non.fill([[0.0f32; MPS_CHI]; Q_STATES]);
        assert!(
            chain
                .sample_exact_remaining_from_scratch(&scratch, &mut rng)
                .is_empty()
        );
        let _ = chain.run_forward_and_backward_ex(&valid_seen, false, &mut scratch);
        scratch.beta_leg.fill([[0.0f32; MPS_CHI]; 2]);
        assert!(
            chain
                .sample_exact_remaining_from_scratch(&scratch, &mut rng)
                .is_empty()
        );

        // 3. Exact 30-copy boundary with zero `w2` continuation across 100 seeds.
        let _ = chain.run_forward_and_backward_ex(&valid_seen, false, &mut scratch);
        for site_beta in &mut scratch.beta_non {
            for row in site_beta.iter_mut() {
                *row = [0.0f32; MPS_CHI];
            }
            site_beta[DECK_SIZE] = [1.0f32; MPS_CHI];
            site_beta[DECK_SIZE - 1] = [1.0f32; MPS_CHI];
        }
        scratch.non_c0.fill(1.0);
        scratch.non_c1.fill(1.0);
        scratch.non_c2.fill(1.0);
        scratch.non_seen.fill(0);
        for seed in 1..=100u32 {
            let mut r = MinStdRng::new(seed);
            let _ = chain.sample_exact_remaining_from_scratch(&scratch, &mut r);
        }
    }

    #[test]
    fn validate_explicit_mps_prior_path_rejects_missing_and_does_not_cache_none() {
        let missing = std::env::temp_dir().join(format!(
            "retaim_missing_mps_prior_{}_{}.bin",
            std::process::id(),
            987654
        ));
        let _ = std::fs::remove_file(&missing);
        let missing_str = missing.to_string_lossy();
        let err = validate_mps_prior_path(&missing_str).expect_err("missing path must fail");
        assert!(
            err.contains("failed to load --mps-prior-path"),
            "unexpected error: {err}"
        );
        assert!(load_cached_mps_prior(Some(&missing_str)).is_none());
        // Write a corrupt file first and confirm still rejected loudly and not cached as `None`.
        std::fs::write(&missing, b"bad").expect("write corrupt mps fixture");
        let err2 = validate_mps_prior_path(&missing_str).expect_err("corrupt file must fail");
        assert!(
            err2.contains("failed to load --mps-prior-path"),
            "unexpected corrupt error: {err2}"
        );
        assert!(load_cached_mps_prior(Some(&missing_str)).is_none());
        // Now write a valid RMPS binary at the exact same path: proves `load_cached_mps_prior`
        // did NOT cache `None` from the earlier failed loads.
        let valid_bytes = build_synthetic_model_with_encoder()
            .to_bytes()
            .expect("serialize synthetic RMPS");
        std::fs::write(&missing, &valid_bytes).expect("write valid mps fixture");
        assert!(
            load_cached_mps_prior(Some(&missing_str)).is_some(),
            "load_cached_mps_prior must load valid file written after earlier failure (no cached None)"
        );
        let _ = std::fs::remove_file(&missing);
    }

    #[test]
    fn rmps_v3_special_energy_features_and_roundtrip_parity() {
        let trio = [1116u32, 1214, 1315]; // Skirk (sp=7), Furina/col (std), Mavuika (sp=3)
        let e_1214 = REGISTRY_V2
            .find_char(1214)
            .map(|ci| REGISTRY_V2.characters[usize::from(ci)].max_energy)
            .expect("char 1214 must exist");
        let f_v1 = U1Z2MpsModel::<MPS_CHI>::team_features(trio);
        let f_v3 = U1Z2MpsModel::<MPS_CHI>::team_features_v3(trio);
        assert!(
            (f_v1[71] - (e_1214 as f32) / 9.0).abs() < 1e-6,
            "v1 en_sum mismatch: {}",
            f_v1[71]
        );
        assert!(
            (f_v1[72] - (e_1214 as f32) / 4.0).abs() < 1e-6,
            "v1 en_max mismatch: {}",
            f_v1[72]
        );
        assert!(
            (f_v3[71] - ((7 + e_1214 + 3) as f32) / 15.0).abs() < 1e-6,
            "v3 en_sum mismatch: {}",
            f_v3[71]
        );
        assert!(
            (f_v3[72] - (7.0f32.max(e_1214 as f32).max(3.0)) / 7.0).abs() < 1e-6,
            "v3 en_max mismatch: {}",
            f_v3[72]
        );

        let mut model_v3 = build_synthetic_model_with_encoder();
        model_v3
            .team_encoder
            .as_mut()
            .expect("encoder")
            .rmps_version = RMPS_VERSION_V3;
        let bytes_v3 = model_v3.to_bytes().expect("serialize RMPS v3");
        assert_eq!(
            u32::from_le_bytes([bytes_v3[4], bytes_v3[5], bytes_v3[6], bytes_v3[7]]),
            RMPS_VERSION_V3
        );
        let loaded = LoadedMpsModel::from_bytes(&bytes_v3).expect("load RMPS v3");
        let LoadedMpsModel::Chi8(ref m_loaded) = loaded else {
            panic!("expected Chi8");
        };
        assert_eq!(
            m_loaded
                .team_encoder
                .as_ref()
                .expect("encoder")
                .rmps_version,
            RMPS_VERSION_V3
        );

        let (vl_orig, u1_orig, u2_orig) = model_v3.encode_team(trio);
        let (vl_load, u1_load, u2_load) = m_loaded.encode_team(trio);
        for c in 0..MPS_CHI {
            assert!((vl_orig[c] - vl_load[c]).abs() < 1e-6);
        }
        for k in 0..model_v3.sites.len() {
            assert!((u1_orig[k] - u1_load[k]).abs() < 1e-6);
            assert!((u2_orig[k] - u2_load[k]).abs() < 1e-6);
        }

        // Compare against v1 with identical weights: outputs on [1116, 1214, 1315] must differ.
        let mut model_v1 = model_v3.clone();
        model_v1
            .team_encoder
            .as_mut()
            .expect("encoder")
            .rmps_version = RMPS_VERSION;
        let (vl_v1, _, _) = model_v1.encode_team(trio);
        let max_vl_delta = vl_orig
            .iter()
            .zip(vl_v1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_vl_delta > 1e-5,
            "expected v3 vs v1 team conditioning to differ on [1116, 1214, 1315], delta={max_vl_delta}"
        );

        // Unsupported version 99 must fail cleanly in both decoders.
        let mut bad_ver = bytes_v3;
        bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(U1Z2MpsModel::<MPS_CHI>::from_bytes(&bad_ver).is_err());
        assert!(LoadedMpsModel::from_bytes(&bad_ver).is_err());
    }
}
