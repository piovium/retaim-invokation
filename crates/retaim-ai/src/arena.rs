// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Paired-mirror local evaluation arena for comparing two `RetaimNet` checkpoints (with optional
// independent Gumbel SO-ISMCTS search budgets, strictly `blind_opp_deck = true`):
// - Identical `(deck0, deck1, game_seed)` played with swapped seats `(A=0, B=1)` and `(B=0, A=1)`
// - Wilson 95% CI, Elo delta + 95% CI, pair outcomes (`2-0 / 1-1 / 0-2`), exact two-sided McNemar
// - Per-side mean move latency and terminal MC `V_pub` calibration (Brier score & 10-bin ECE)

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(feature = "burn-infer")]
use burn::prelude::*;
use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, Action, IDX_DECLARE_END};
use retaim_core::deck_pool::{DeckPool, card_max_copies, is_obtainable_action_card};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, encode_actor_f32_mask_with_bits,
    expand_bits_to_bool,
};
use retaim_core::rng::MinStdRng;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::state::GameConfigV2;
use retaim_core::v2::types::{OppLegendHint, PhaseKind, Uid, tag_bit};
use retaim_search::search_nn::{
    BeliefSearchConfig, MatchEvalCache, OppDeckEvidence, SearchCarryover,
    belief_puct_search_blind_detailed_with_eval_cache_and_carryover,
};
use serde_json::json;

use crate::checkpoint::argmax_masked;
#[cfg(feature = "burn-infer")]
use crate::inference::DirectEvaluator;
use crate::inference::SearchEvaluator;
#[cfg(feature = "burn-infer")]
use crate::model_v7::BurnSearchModel;

const MAX_STEPS_PER_GAME: u32 = 1200;
const ECE_BINS: usize = 10;
const WILSON_Z_95: f64 = 1.959_963_984_540_054;
const ELO_PROB_EPS: f64 = 1e-4;

/// Per-side search configuration (`sims_per_world == 0` uses raw 0-sim argmax policy).
#[derive(Clone, Debug)]
pub struct ArenaSideConfig {
    pub num_worlds: usize,
    pub sims_per_world: usize,
    pub max_considered_actions: usize,
    pub c_puct: f32,
    /// `None` = deterministic sim-capped search (no wall-clock cutoff).
    pub deadline_ms: Option<u64>,
    /// Use asymmetric oracle value head on opponent leaves (encodes observer's own hand/dice).
    pub use_opp_oracle_leaf: bool,
    /// Threshold on pre-halving `root_rel_lp` below which Action roots incur linear OOD tail penalty.
    pub ood_tail_threshold: f32,
    /// Minimum number of top-prior root candidates preserved by Action-root nucleus pruning.
    pub root_min_keep: usize,
    /// Opt-in posterior tilt favoring unseen burst-staple cards (`0.0` = disabled).
    pub opp_burst_tilt: f32,
    /// Opt-in archetype-blind Dirichlet tech-swap prior floor on exact-team draws (`0.0` = disabled).
    pub opp_tech_floor: f32,
    /// Opt-in dynamic early-stopping based on paired-CRN inter-world Q-diff variance.
    pub adaptive_budget: bool,
    /// Opt-in tempered Belief Head `[32..64]` hand-vs-pile ordering inside template sampling.
    pub belief_hand_order: bool,
    /// Opt-in `deck.weight` prior weighting inside `OppDeckPosterior` template scoring.
    pub weight_opp_templates: bool,
    /// Opt-in 6-ply Lethal DFS + `min_known_dice` `def_guard` around raw 0-sim policy argmax.
    pub raw_tactical: bool,
    /// Opt-in ESS-floored Soft/Ridge Meucci Entropy Pooling over live 32-bucket Belief Head.
    pub meucci_ep: bool,
    /// Opt-in multiplicative chi^2-regularized RPO-MCTS selection at interior `SoTree` nodes.
    pub rpo_mcts: bool,
    /// Opt-in finalist-only (`m=2`, `min_cnt>=8`) pooled-DOF cumulant-debiased SDE-ERM beta.
    pub dro_beta: f32,
    /// Opt-in MG-Round Cutoff: treat round-crossing nodes (`round > root_round`) as leaves.
    pub mg_round_cutoff: bool,
    /// Opt-in Rescued NA-ST-MPC Dual Progressive Hedging weight (`0.0` = disabled).
    pub na_st_mpc_rho: f32,
    /// Opt-in Root Quantal `ε`-Pooling EV tolerance (`0.0` = disabled).
    pub quantal_eps_pool: f32,
    /// Opt-in `U(1) x Z_2` Full-MPS deck prior blend weight in `[0.0, 1.0]` (`0.0` = disabled).
    pub mps_prior_weight: f32,
    /// Optional explicit path to an RMPS v1 binary.
    pub mps_prior_path: Option<String>,
    /// Opt-in Public-Obs Observer Merge DAG (`opp` remains strictly particle-partitioned).
    pub public_obs_merge: bool,
    /// Opt-in stratified Binomial RollPhase CRN across persistent search particles.
    pub stratified_roll_crn: bool,
    /// Opt-in symmetric oracle critic leaf value on both observer and opponent leaves (`V_world` gate).
    pub use_sym_oracle_leaf: bool,
    /// Arena-only toggle disabling all M1 search/belief upgrades for A/B benchmarking.
    pub legacy_search: bool,
}

impl ArenaSideConfig {
    pub fn to_belief_search_config(&self) -> Option<BeliefSearchConfig> {
        (self.sims_per_world > 0).then(|| {
            let mut cfg = BeliefSearchConfig {
                num_worlds: self.num_worlds.max(1),
                sims_per_world: self.sims_per_world,
                c_puct: self.c_puct,
                max_considered_actions: self.max_considered_actions.max(1),
                deadline_ms: self.deadline_ms,
                blind_opp_deck: true,
                use_opp_oracle_leaf: self.use_opp_oracle_leaf,
                ood_tail_threshold: self.ood_tail_threshold,
                root_min_keep: self.root_min_keep.max(2),
                opp_burst_tilt: self.opp_burst_tilt,
                opp_tech_floor: self.opp_tech_floor,
                adaptive_budget: self.adaptive_budget,
                belief_hand_order: self.belief_hand_order,
                weight_opp_templates: self.weight_opp_templates,
                meucci_ep: self.meucci_ep,
                rpo_mcts: self.rpo_mcts,
                dro_beta: self.dro_beta,
                mg_round_cutoff: self.mg_round_cutoff,
                na_st_mpc_rho: self.na_st_mpc_rho,
                quantal_eps_pool: self.quantal_eps_pool,
                mps_prior_weight: self.mps_prior_weight,
                mps_prior_path: self.mps_prior_path.clone(),
                public_obs_merge: self.public_obs_merge,
                stratified_roll_crn: self.stratified_roll_crn,
                use_sym_oracle_leaf: self.use_sym_oracle_leaf,
                ..BeliefSearchConfig::default()
            };
            if self.legacy_search {
                cfg.disable_m1_features();
            }
            cfg
        })
    }

    pub fn label(&self) -> String {
        if self.sims_per_world == 0 {
            if self.raw_tactical {
                "policy(0-sim+tactical)".to_string()
            } else {
                "policy(0-sim)".to_string()
            }
        } else {
            let dl = match self.deadline_ms {
                Some(ms) => format!("{ms}ms"),
                None => "nodl".to_string(),
            };
            let oracle_tag = if self.use_opp_oracle_leaf {
                ", opp_oracle"
            } else {
                ""
            };
            let ood_tag = if (self.ood_tail_threshold - (-18.0)).abs() > 1e-4 {
                format!(", ood={:.1}", self.ood_tail_threshold)
            } else {
                String::new()
            };
            let mk_tag = if self.root_min_keep.max(2) != 2 {
                format!(", mk={}", self.root_min_keep.max(2))
            } else {
                String::new()
            };
            let bt_tag = if self.opp_burst_tilt.is_finite() && self.opp_burst_tilt > 0.0 {
                format!(", bt={:.2}", self.opp_burst_tilt.min(3.0))
            } else {
                String::new()
            };
            let tf_tag = if self.opp_tech_floor.is_finite() && self.opp_tech_floor > 0.0 {
                format!(", tf={:.2}", self.opp_tech_floor.min(0.25))
            } else {
                String::new()
            };
            let ab_tag = if self.adaptive_budget { ", ab" } else { "" };
            let bh_tag = if self.belief_hand_order { ", bho" } else { "" };
            let wt_tag = if self.weight_opp_templates {
                ", wt"
            } else {
                ""
            };
            let ep_tag = if self.meucci_ep { ", ep" } else { "" };
            let rpo_tag = if self.rpo_mcts { ", rpo" } else { "" };
            let dro_tag = if self.dro_beta.is_finite() && self.dro_beta > 0.0 {
                format!(", dro={:.2}", self.dro_beta)
            } else {
                String::new()
            };
            let mg_tag = if self.mg_round_cutoff { ", mg" } else { "" };
            let na_tag = if self.na_st_mpc_rho.is_finite() && self.na_st_mpc_rho > 0.0 {
                format!(", na={:.2}", self.na_st_mpc_rho)
            } else {
                String::new()
            };
            let qep_tag = if self.quantal_eps_pool.is_finite() && self.quantal_eps_pool > 0.0 {
                format!(", qep={:.3}", self.quantal_eps_pool)
            } else {
                String::new()
            };
            let mps_tag = if self.mps_prior_weight.is_finite() && self.mps_prior_weight > 0.0 {
                format!(", mps={:.2}", self.mps_prior_weight.clamp(0.0, 1.0))
            } else {
                String::new()
            };
            let pom_tag = if self.public_obs_merge { ", pom" } else { "" };
            let sr_tag = if self.stratified_roll_crn { ", sr" } else { "" };
            let sym_tag = if self.use_sym_oracle_leaf {
                ", sym"
            } else {
                ""
            };
            let leg_tag = if self.legacy_search { ", legacy" } else { "" };
            format!(
                "SO-ISMCTS({}x{}, m={}, c={:.2}, {dl}, blind{oracle_tag}{ood_tag}{mk_tag}{bt_tag}{tf_tag}{ab_tag}{bh_tag}{wt_tag}{ep_tag}{rpo_tag}{dro_tag}{mg_tag}{na_tag}{qep_tag}{mps_tag}{pom_tag}{sr_tag}{sym_tag}{leg_tag})",
                self.num_worlds.max(1),
                self.sims_per_world,
                self.max_considered_actions.max(1),
                self.c_puct,
            )
        }
    }
}

/// Top-level configuration for a paired-mirror arena match.
#[derive(Clone, Debug)]
pub struct ArenaConfig {
    pub ckpt_a: String,
    pub ckpt_b: String,
    pub side_a: ArenaSideConfig,
    pub side_b: ArenaSideConfig,
    pub num_games: usize,
    pub seed: u64,
    pub out_path: Option<String>,
    pub precision: Option<String>,
    pub no_ledger: bool,
    pub native_metal: bool,
    pub workers: usize,
    pub roll_dice_count: u8,
}

fn compile_time_backend() -> &'static str {
    if cfg!(all(feature = "native-metal", not(feature = "burn-infer"))) {
        "native-metal"
    } else if cfg!(feature = "metal") {
        "metal"
    } else if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(feature = "amx") {
        "amx"
    } else if cfg!(feature = "wgpu") {
        "wgpu"
    } else {
        "flex"
    }
}

fn side_cfg_to_json(side: &ArenaSideConfig) -> serde_json::Value {
    json!({
        "label": side.label(),
        "num_worlds": side.num_worlds,
        "sims_per_world": side.sims_per_world,
        "max_considered_actions": side.max_considered_actions,
        "c_puct": side.c_puct,
        "deadline_ms": side.deadline_ms,
        "blind_opp_deck": true,
        "use_opp_oracle_leaf": side.use_opp_oracle_leaf,
        "ood_tail_threshold": side.ood_tail_threshold,
        "root_min_keep": side.root_min_keep.max(2),
        "opp_burst_tilt": side.opp_burst_tilt,
        "opp_tech_floor": side.opp_tech_floor,
        "adaptive_budget": side.adaptive_budget,
        "belief_hand_order": side.belief_hand_order,
        "weight_opp_templates": side.weight_opp_templates,
        "meucci_ep": side.meucci_ep,
        "rpo_mcts": side.rpo_mcts,
        "dro_beta": side.dro_beta,
        "mg_round_cutoff": side.mg_round_cutoff,
        "na_st_mpc_rho": side.na_st_mpc_rho,
        "quantal_eps_pool": side.quantal_eps_pool,
        "mps_prior_weight": side.mps_prior_weight,
        "mps_prior_path": side.mps_prior_path,
        "public_obs_merge": side.public_obs_merge,
        "stratified_roll_crn": side.stratified_roll_crn,
        "use_sym_oracle_leaf": side.use_sym_oracle_leaf,
        "legacy_search": side.legacy_search,
    })
}

fn utc_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameOutcome {
    WinA,
    LossA,
    Draw,
}

impl GameOutcome {
    pub fn score_a(self) -> f64 {
        match self {
            Self::WinA => 1.0,
            Self::Draw => 0.5,
            Self::LossA => 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PairStats {
    pub a_2_0: usize,
    pub split_1_1: usize,
    pub a_0_2: usize,
    /// Pairs where A strictly outperformed B (`score_a_pair > 1.0`, i.e. `2-0` or `1.5-0.5`).
    pub mcnemar_n10: usize,
    /// Pairs where B strictly outperformed A (`score_a_pair < 1.0`, i.e. `0-2` or `0.5-1.5`).
    pub mcnemar_n01: usize,
}

impl PairStats {
    pub fn record_pair(&mut self, seat0_outcome: GameOutcome, seat1_outcome: GameOutcome) {
        match (seat0_outcome, seat1_outcome) {
            (GameOutcome::WinA, GameOutcome::WinA) => self.a_2_0 += 1,
            (GameOutcome::LossA, GameOutcome::LossA) => self.a_0_2 += 1,
            _ => self.split_1_1 += 1,
        }
        let pair_score = seat0_outcome.score_a() + seat1_outcome.score_a();
        if pair_score > 1.0 {
            self.mcnemar_n10 += 1;
        } else if pair_score < 1.0 {
            self.mcnemar_n01 += 1;
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct CalibrationAccum {
    count: u64,
    brier_sum: f64,
    bin_count: [u64; ECE_BINS],
    bin_pred_sum: [f64; ECE_BINS],
    bin_obs_sum: [f64; ECE_BINS],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalibrationReport {
    pub count: u64,
    pub brier: Option<f64>,
    pub ece: Option<f64>,
}

impl CalibrationAccum {
    pub fn record(&mut self, p_win: f32, outcome: f32) {
        if !p_win.is_finite() || !outcome.is_finite() {
            return;
        }
        let p = f64::from(p_win).clamp(0.0, 1.0);
        let y = f64::from(outcome).clamp(0.0, 1.0);
        let diff = p - y;
        self.count += 1;
        self.brier_sum += diff * diff;
        let bin = ((p * (ECE_BINS as f64)) as usize).min(ECE_BINS - 1);
        self.bin_count[bin] += 1;
        self.bin_pred_sum[bin] += p;
        self.bin_obs_sum[bin] += y;
    }

    pub fn flush_game(&mut self, preds: &[f32], outcome: f32) {
        for &p in preds {
            self.record(p, outcome);
        }
    }

    pub fn report(&self) -> CalibrationReport {
        if self.count == 0 {
            return CalibrationReport {
                count: 0,
                brier: None,
                ece: None,
            };
        }
        let nf = self.count as f64;
        let brier = self.brier_sum / nf;
        let mut ece = 0.0f64;
        for b in 0..ECE_BINS {
            let bc = self.bin_count[b];
            if bc > 0 {
                let bcf = bc as f64;
                let avg_p = self.bin_pred_sum[b] / bcf;
                let avg_y = self.bin_obs_sum[b] / bcf;
                ece += (bcf / nf) * (avg_p - avg_y).abs();
            }
        }
        CalibrationReport {
            count: self.count,
            brier: Some(brier),
            ece: Some(ece),
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct ArenaReport {
    pub num_pairs: usize,
    pub total_games: usize,
    pub a_wins: usize,
    pub a_losses: usize,
    pub draws: usize,
    pub a_score: f64,
    pub wilson_ci_95: (f64, f64),
    pub paired_score_ci_95: (f64, f64),
    pub elo_delta: f64,
    pub elo_ci_95: (f64, f64),
    pub paired_elo_ci_95: (f64, f64),
    pub a_seat0_score: f64,
    pub a_seat1_score: f64,
    pub pairs: PairStats,
    pub mcnemar_p_two_sided: f64,
    pub mean_rounds: f64,
    pub moves_a: u64,
    pub moves_b: u64,
    pub mean_ms_per_move_a: f64,
    pub mean_ms_per_move_b: f64,
    pub cal_a: CalibrationReport,
    pub cal_b: CalibrationReport,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Wilson score 95% confidence interval for a score sum in `[0, n]`.
pub fn wilson_ci_95(score_sum: f64, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let nf = n as f64;
    let p = (score_sum / nf).clamp(0.0, 1.0);
    let z2 = WILSON_Z_95 * WILSON_Z_95;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let half = (WILSON_Z_95 / denom)
        * ((p * (1.0 - p) / nf) + z2 / (4.0 * nf * nf))
            .max(0.0)
            .sqrt();
    (
        (center - half).clamp(0.0, 1.0),
        (center + half).clamp(0.0, 1.0),
    )
}

/// Paired-mirror 95% confidence interval computed from empirical variance of pair mean scores
/// `D_k = (s_{k,0} + s_{k,1}) / 2 in [0, 1]`. Recovers the true statistical power when `1-1`
/// splits dominate (`1.56x` at 68% splits, `4.0x` at 87.5% splits). Falls back to Wilson 95% CI
/// when empirical pair variance is zero (e.g., all pairs `2-0` or all `1-1`).
pub fn paired_score_ci_95(pair_means: &[f64]) -> (f64, f64) {
    let m = pair_means.len();
    if m < 2 {
        return (0.0, 1.0);
    }
    let mean = pair_means.iter().sum::<f64>() / (m as f64);
    let var = pair_means
        .iter()
        .map(|&d| {
            let diff = d - mean;
            diff * diff
        })
        .sum::<f64>()
        / ((m - 1) as f64);
    if var == 0.0 {
        let score_sum = 2.0 * pair_means.iter().sum::<f64>();
        return wilson_ci_95(score_sum, 2 * m);
    }
    let se = (var / (m as f64)).sqrt();
    let half = WILSON_Z_95 * se;
    ((mean - half).clamp(0.0, 1.0), (mean + half).clamp(0.0, 1.0))
}

/// Convert expected score `p in [0, 1]` to Elo difference, clamping extremes to `±1e-4`.
pub fn elo_delta_from_score(p: f64) -> f64 {
    let pc = p.clamp(ELO_PROB_EPS, 1.0 - ELO_PROB_EPS);
    400.0 * (pc / (1.0 - pc)).log10()
}

/// Lanczos approximation for `ln(Gamma(z))`, `z > 0`.
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        std::f64::consts::PI.ln() - (std::f64::consts::PI * z).sin().ln() - ln_gamma(1.0 - z)
    } else {
        let z1 = z - 1.0;
        let mut x = COEFFS[0];
        for (i, &c) in COEFFS.iter().enumerate().skip(1) {
            x += c / (z1 + i as f64);
        }
        let t = z1 + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z1 + 0.5) * t.ln() - t + x.ln()
    }
}

/// Exact two-sided McNemar / sign-test p-value (`H0: p = 0.5`) computed in log-space.
pub fn mcnemar_exact_two_sided_p(n10: usize, n01: usize) -> f64 {
    let n = n10 + n01;
    if n == 0 {
        return 1.0;
    }
    let k = n10.min(n01);
    let nf = n as f64;
    let ln_n_fact = ln_gamma(nf + 1.0);
    let ln_half_pow_n = nf * std::f64::consts::LN_2;
    let ln_pmf = |i: usize| -> f64 {
        ln_n_fact - ln_gamma(i as f64 + 1.0) - ln_gamma((n - i) as f64 + 1.0) - ln_half_pow_n
    };
    let max_ln = ln_pmf(k);
    let mut sum_scaled = 0.0f64;
    for i in 0..=k {
        sum_scaled += (ln_pmf(i) - max_ln).exp();
    }
    (2.0 * (max_ln + sum_scaled.ln()).exp()).clamp(0.0, 1.0)
}

struct MoveScratch {
    actor_obs: [f32; ACTOR_OBS_DIM],
    token_ids: [i32; NUM_ENTITY_TOKENS],
    char_equip_ids: [i32; CHAR_EQUIP_SLOTS],
    mask_f32: [f32; ACTION_SPACE_SIZE],
    mask_bool: [bool; ACTION_SPACE_SIZE],
}

impl MoveScratch {
    fn new() -> Self {
        Self {
            actor_obs: [0.0; ACTOR_OBS_DIM],
            token_ids: [0; NUM_ENTITY_TOKENS],
            char_equip_ids: [0; CHAR_EQUIP_SLOTS],
            mask_f32: [0.0; ACTION_SPACE_SIZE],
            mask_bool: [false; ACTION_SPACE_SIZE],
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SearchTelemetryAccum {
    searches: u64,
    carry_hits: u64,
    tt_probes: u64,
    tt_hits: u64,
    na_st_mpc_fired: u64,
    obs_dag_merges: u64,
    opp_unseen_appended: u64,
    budget_util_sum: f64,
    deadline_hits: u64,
}

impl SearchTelemetryAccum {
    fn merge(&mut self, other: Self) {
        self.searches = self.searches.saturating_add(other.searches);
        self.carry_hits = self.carry_hits.saturating_add(other.carry_hits);
        self.tt_probes = self.tt_probes.saturating_add(other.tt_probes);
        self.tt_hits = self.tt_hits.saturating_add(other.tt_hits);
        self.na_st_mpc_fired = self.na_st_mpc_fired.saturating_add(other.na_st_mpc_fired);
        self.obs_dag_merges = self.obs_dag_merges.saturating_add(other.obs_dag_merges);
        self.opp_unseen_appended = self
            .opp_unseen_appended
            .saturating_add(other.opp_unseen_appended);
        self.budget_util_sum += other.budget_util_sum;
        self.deadline_hits = self.deadline_hits.saturating_add(other.deadline_hits);
    }

    fn carry_rate(self) -> f64 {
        if self.searches > 0 {
            (self.carry_hits as f64) / (self.searches as f64)
        } else {
            0.0
        }
    }

    fn tt_hit_rate(self) -> f64 {
        if self.tt_probes > 0 {
            (self.tt_hits as f64) / (self.tt_probes as f64)
        } else {
            0.0
        }
    }

    fn budget_util(self) -> f64 {
        if self.searches > 0 {
            self.budget_util_sum / (self.searches as f64)
        } else {
            0.0
        }
    }

    fn deadline_rate(self) -> f64 {
        if self.searches > 0 {
            (self.deadline_hits as f64) / (self.searches as f64)
        } else {
            0.0
        }
    }
}

/// Strictly public opponent card-appearance, dice-bound, and Legend-card tracker for blind `arena`.
/// NEVER inspects hidden opponent `hands`, `pile`, `initial_pile_defs`, or per-lane `dice` counts.
#[derive(Clone, Debug, Default)]
struct ArenaPublicEvidenceTracker {
    seen_uids: [HashSet<Uid>; 2],
    seen_counts: [BTreeMap<u32, u8>; 2],
    hidden_initial_removed: [u8; 2],
    min_known_dice: [[u8; 8]; 2],
    last_round: u16,
    last_phase: PhaseKind,
    legend_seen: [bool; 2],
    pending_action: Option<(usize, [u8; 2], Option<u32>, bool)>,
}

impl ArenaPublicEvidenceTracker {
    #[inline]
    fn dice_lane_for_kind(kind: u8) -> Option<usize> {
        match kind {
            8 => Some(0),
            1..=7 => Some(usize::from(kind)),
            _ => None,
        }
    }

    #[inline]
    fn active_char_element_lane(game: &GameV2, who: usize) -> Option<usize> {
        let p = &game.state.players[who & 1];
        let slot = p.active_slot()?;
        let def_idx = p.characters[slot].def_idx;
        let tags = REGISTRY_V2.characters.get(usize::from(def_idx))?.tags;
        let elem = tag_bit::element_from_tags(tags) as u8;
        Self::dice_lane_for_kind(elem)
    }

    #[inline]
    fn cap_lanes_to_total(lanes: &mut [u8; 8], total: u8) {
        let mut sum = 0u16;
        for c in lanes.iter_mut() {
            if *c > total {
                *c = total;
            }
            sum += u16::from(*c);
        }
        if sum > u16::from(total) {
            *lanes = [0; 8];
        }
    }

    fn maybe_reset_dice_for_phase(&mut self, game: &GameV2) {
        if game.state.round != self.last_round || game.state.phase == PhaseKind::Roll {
            self.min_known_dice = [[0; 8]; 2];
        }
        self.last_round = game.state.round;
        self.last_phase = game.state.phase;
    }

    fn observe_pre_action(&mut self, game: &GameV2, actor: usize, action: Action) {
        self.maybe_reset_dice_for_phase(game);
        let who = actor & 1;
        // Strictly `.total()` only — never read per-lane `dice` counts!
        let prev_totals = [
            game.state.players[0].dice.total(),
            game.state.players[1].dice.total(),
        ];
        let mut played_oid = None;
        let mut is_play_card = false;
        match action {
            Action::PlayCard { hand_idx, .. } => {
                is_play_card = true;
                if let Some(hc) = game.state.players[who]
                    .hands
                    .as_slice()
                    .get(usize::from(hand_idx))
                    && let Some(ed) = REGISTRY_V2.entities.get(usize::from(hc.def_idx))
                {
                    played_oid = Some(ed.official_id);
                    if (ed.tags & tag_bit::LEGEND) != 0 {
                        self.legend_seen[who] = true;
                    }
                    if !hc.not_initial
                        && self.seen_uids[who].insert(hc.uid)
                        && is_obtainable_action_card(ed)
                    {
                        let max_c = card_max_copies(ed) as u8;
                        let e = self.seen_counts[who].entry(ed.official_id).or_insert(0);
                        *e = e.saturating_add(1).min(max_c);
                    }
                }
            }
            Action::ElementalTuning { hand_idx, .. } => {
                if let Some(hc) = game.state.players[who]
                    .hands
                    .as_slice()
                    .get(usize::from(hand_idx))
                    && !hc.not_initial
                    && self.seen_uids[who].insert(hc.uid)
                {
                    self.hidden_initial_removed[who] =
                        self.hidden_initial_removed[who].saturating_add(1);
                }
                let target_lane = Self::active_char_element_lane(game, who);
                for (lane, slot) in self.min_known_dice[who].iter_mut().enumerate() {
                    if Some(lane) != target_lane {
                        *slot = slot.saturating_sub(1);
                    }
                }
                if let Some(tl) = target_lane {
                    self.min_known_dice[who][tl] = self.min_known_dice[who][tl].saturating_add(1);
                }
                Self::cap_lanes_to_total(&mut self.min_known_dice[who], prev_totals[who]);
            }
            _ => {}
        }
        self.pending_action = Some((who, prev_totals, played_oid, is_play_card));
    }

    fn observe_post_action(&mut self, game: &GameV2) {
        let pending = self.pending_action.take();
        if game.state.round != self.last_round || game.state.phase == PhaseKind::Roll {
            self.min_known_dice = [[0; 8]; 2];
            self.last_round = game.state.round;
            self.last_phase = game.state.phase;
            return;
        }
        self.last_phase = game.state.phase;
        let Some((actor, prev_totals, played_oid, is_play_card)) = pending else {
            return;
        };
        for s in 0..2 {
            // Strictly `.total()` only — never read per-lane `dice` counts!
            let post_total = game.state.players[s].dice.total();
            if s == actor
                && is_play_card
                && let Some(oid) = played_oid
            {
                if REGISTRY_V2.converts_all_dice_for(0, oid) {
                    self.min_known_dice[s] = [0; 8];
                } else if post_total < prev_totals[s] {
                    let spent = prev_totals[s] - post_total;
                    for c in &mut self.min_known_dice[s] {
                        *c = c.saturating_sub(spent);
                    }
                } else if post_total > prev_totals[s] {
                    let added = post_total - prev_totals[s];
                    if let Some(kind) = REGISTRY_V2.generated_dice_kind_for(0, oid) {
                        let lane_opt = if kind == retaim_core::v2::defs::DICE_GEN_ACTIVE_ELEMENT {
                            Self::active_char_element_lane(game, s)
                        } else {
                            Self::dice_lane_for_kind(kind)
                        };
                        if let Some(lane) = lane_opt {
                            self.min_known_dice[s][lane] =
                                self.min_known_dice[s][lane].saturating_add(added);
                        } else {
                            self.min_known_dice[s] = [0; 8];
                        }
                    } else {
                        // Unattributed dice gain / potential conversion: clear defensively.
                        self.min_known_dice[s] = [0; 8];
                    }
                }
            } else if post_total < prev_totals[s] {
                let spent = prev_totals[s] - post_total;
                for c in &mut self.min_known_dice[s] {
                    *c = c.saturating_sub(spent);
                }
            } else if post_total > prev_totals[s] {
                self.min_known_dice[s] = [0; 8];
            }
            Self::cap_lanes_to_total(&mut self.min_known_dice[s], post_total);
        }
    }

    fn evidence_for_observer(&self, observer: usize, game: &GameV2) -> OppDeckEvidence {
        let opp = (observer & 1) ^ 1;
        let mut counts = self.seen_counts[opp].clone();
        // Union with currently visible board supports/attachments (public info only).
        let p_opp = &game.state.players[opp];
        let mut legend_seen = self.legend_seen[opp] || p_opp.legend_used;
        let mut board_counts: BTreeMap<u32, u8> = BTreeMap::new();
        for ch in &p_opp.characters {
            for ent in ch.entities.as_slice() {
                if let Some(ed) = REGISTRY_V2.entities.get(usize::from(ent.def_idx)) {
                    if (ed.tags & tag_bit::LEGEND) != 0 {
                        legend_seen = true;
                    }
                    if is_obtainable_action_card(ed) {
                        let e = board_counts.entry(ed.official_id).or_insert(0);
                        *e = e.saturating_add(1).min(card_max_copies(ed) as u8);
                    }
                }
            }
        }
        for sp in p_opp.supports.as_slice() {
            if let Some(ed) = REGISTRY_V2.entities.get(usize::from(sp.def_idx)) {
                if (ed.tags & tag_bit::LEGEND) != 0 {
                    legend_seen = true;
                }
                if is_obtainable_action_card(ed) {
                    let e = board_counts.entry(ed.official_id).or_insert(0);
                    *e = e.saturating_add(1).min(card_max_copies(ed) as u8);
                }
            }
        }
        for (oid, bc) in board_counts {
            let e = counts.entry(oid).or_insert(0);
            if bc > *e {
                *e = bc;
            }
        }
        if !legend_seen {
            for &oid in counts.keys() {
                if let Some(di) = REGISTRY_V2.find_entity(oid)
                    && (REGISTRY_V2.entities[usize::from(di)].tags & tag_bit::LEGEND) != 0
                {
                    legend_seen = true;
                    break;
                }
            }
        }
        let mut min_known_dice =
            if game.state.round != self.last_round || game.state.phase == PhaseKind::Roll {
                [0u8; 8]
            } else {
                self.min_known_dice[opp]
            };
        Self::cap_lanes_to_total(&mut min_known_dice, p_opp.dice.total());
        let legend_hint = if legend_seen {
            OppLegendHint::Impossible
        } else {
            OppLegendHint::Unconstrained
        };
        OppDeckEvidence {
            seen_initial_counts: counts.into_iter().collect(),
            hidden_initial_removed: self.hidden_initial_removed[opp],
            min_known_dice,
            legend_hint,
            ..OppDeckEvidence::default()
        }
    }
}

/// Choose a strictly legal action and optional NN `p_win = 0.5 * (V_pub + 1)` prediction.
#[allow(clippy::too_many_arguments)]
fn choose_action<E: SearchEvaluator>(
    game: &GameV2,
    eval: &E,
    search_cfg: Option<&BeliefSearchConfig>,
    raw_tactical: bool,
    move_seed: u32,
    scratch: &mut MoveScratch,
    eval_cache: Option<&mut MatchEvalCache>,
    carryover: Option<&mut SearchCarryover>,
    evidence: Option<&OppDeckEvidence>,
    tel: &mut SearchTelemetryAccum,
) -> (usize, u8, Option<f32>) {
    if let Some(scfg) = search_cfg {
        let deadline = scfg
            .deadline_ms
            .map(|ms| Instant::now() + Duration::from_millis(ms));
        let dec = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
            &REGISTRY_V2,
            game,
            eval,
            scfg.clone(),
            move_seed,
            deadline,
            None,
            evidence,
            eval_cache,
            carryover,
        );
        // Exclude forced/`single_cand`/lethal (`unique_evals == 0 && stop_reason != "deadline"`)
        // from search counts and budget utilization so real timeouts stay visible.
        let is_real_search = dec.unique_evals > 0 || dec.stats.stop_reason == "deadline";
        if is_real_search {
            tel.searches = tel.searches.saturating_add(1);
            if dec.stats.carryover_hit {
                tel.carry_hits = tel.carry_hits.saturating_add(1);
            }
            let budget = (scfg.num_worlds.max(1) * scfg.sims_per_world.max(1)) as f64;
            tel.budget_util_sum += ((dec.sims_used as f64) / budget).clamp(0.0, 1.0);
        }
        tel.tt_probes = tel
            .tt_probes
            .saturating_add(u64::from(dec.stats.intra_pid_tt_probes));
        tel.tt_hits = tel
            .tt_hits
            .saturating_add(u64::from(dec.stats.intra_pid_tt_hits));
        tel.na_st_mpc_fired = tel
            .na_st_mpc_fired
            .saturating_add(u64::from(dec.stats.na_st_mpc_fired));
        tel.obs_dag_merges = tel
            .obs_dag_merges
            .saturating_add(u64::from(dec.stats.obs_dag_merges));
        tel.opp_unseen_appended = tel
            .opp_unseen_appended
            .saturating_add(u64::from(dec.stats.opp_unseen_appended));
        if dec.stats.stop_reason == "deadline" {
            tel.deadline_hits = tel.deadline_hits.saturating_add(1);
        }
        let bits = game.legal_action_bits(&REGISTRY_V2);
        expand_bits_to_bool(bits, &mut scratch.mask_bool);
        let (idx, sub_target) =
            if dec.action_idx < ACTION_SPACE_SIZE && scratch.mask_bool[dec.action_idx] {
                (dec.action_idx, dec.sub_target)
            } else {
                (
                    scratch
                        .mask_bool
                        .iter()
                        .position(|&m| m)
                        .unwrap_or(IDX_DECLARE_END),
                    0,
                )
            };
        let p_win = (dec.unique_evals > 0 && dec.root_v_pub.is_finite())
            .then(|| (0.5 * (dec.root_v_pub + 1.0)).clamp(0.0, 1.0));
        (idx, sub_target, p_win)
    } else {
        let bits = game.legal_action_bits(&REGISTRY_V2);
        if bits.count_ones() == 1 {
            return (bits.trailing_zeros() as usize, 0, None);
        }
        let bits = if eval.schema_version() == 10 {
            retaim_core::encoder_v10::encode_actor_f32_mask_with_bits_v10(
                &REGISTRY_V2,
                game,
                bits,
                &mut scratch.actor_obs,
                &mut scratch.token_ids,
                &mut scratch.char_equip_ids,
                &mut scratch.mask_f32,
            )
        } else {
            encode_actor_f32_mask_with_bits(
                &REGISTRY_V2,
                game,
                bits,
                &mut scratch.actor_obs,
                &mut scratch.token_ids,
                &mut scratch.char_equip_ids,
                &mut scratch.mask_f32,
            )
        };
        let mut md_buf = [0i32; retaim_core::encoder::MY_DECK_SLOTS];
        retaim_core::encoder::encode_my_deck_ids(game, &mut md_buf);
        let (lp_vec, v_pub) = eval.eval_policy_and_value_deck(
            &scratch.actor_obs,
            &scratch.token_ids,
            &scratch.char_equip_ids,
            Some(&md_buf),
            &scratch.mask_f32,
        );
        let (best, best_sub) = if raw_tactical {
            let actor = game.state.current_actor().unwrap_or(0);
            let (a, sub, _) = retaim_search::search_nn::choose_raw_tactical_action_with_sub_ev(
                &REGISTRY_V2,
                game,
                actor,
                bits,
                &lp_vec,
                evidence,
            );
            (a, sub)
        } else {
            (argmax_masked(&lp_vec, &scratch.mask_f32), 0)
        };
        let p_win = (bits.count_ones() > 1 && v_pub.is_finite())
            .then(|| (0.5 * (v_pub + 1.0)).clamp(0.0, 1.0));
        (best, best_sub, p_win)
    }
}

#[allow(clippy::too_many_arguments)]
fn play_single_game<EA: SearchEvaluator, EB: SearchEvaluator>(
    eval_a: &EA,
    eval_b: &EB,
    scfg_a: Option<&BeliefSearchConfig>,
    scfg_b: Option<&BeliefSearchConfig>,
    raw_tactical_a: bool,
    raw_tactical_b: bool,
    d0: &retaim_core::deck_pool::OwnedDeckSpec,
    d1: &retaim_core::deck_pool::OwnedDeckSpec,
    game_seed: u32,
    a_seat: u8,
    roll_dice_count: u8,
    scratch: &mut MoveScratch,
    preds_a: &mut Vec<f32>,
    preds_b: &mut Vec<f32>,
) -> (
    GameOutcome,
    u16,
    u64,
    u64,
    u128,
    u128,
    SearchTelemetryAccum,
    SearchTelemetryAccum,
) {
    preds_a.clear();
    preds_b.clear();
    let mut game = GameV2::new_game(
        &REGISTRY_V2,
        d0.characters,
        &d0.cards,
        d1.characters,
        &d1.cards,
        GameConfigV2 {
            roll_dice_count,
            ..GameConfigV2::default()
        },
        game_seed,
    )
    .expect("deck pool valid");

    let mut step_i = 0u32;
    let mut moves_a = 0u64;
    let mut moves_b = 0u64;
    let mut ns_a = 0u128;
    let mut ns_b = 0u128;
    let mut tel_a = SearchTelemetryAccum::default();
    let mut tel_b = SearchTelemetryAccum::default();
    // Independent per-game eval caches & particle carryovers (never shared across Side A/B).
    let mut cache_a = scfg_a.map(|_| MatchEvalCache::with_capacity(2048));
    let mut cache_b = scfg_b.map(|_| MatchEvalCache::with_capacity(2048));
    let mut carry_a = scfg_a.map(|_| SearchCarryover::default());
    let mut carry_b = scfg_b.map(|_| SearchCarryover::default());
    let mut pub_ev = ArenaPublicEvidenceTracker::default();

    while !game.state.is_terminal() && step_i < MAX_STEPS_PER_GAME {
        let actor = game.state.current_actor().unwrap_or(0);
        let is_a = actor == a_seat;
        let move_seed = game_seed
            .wrapping_mul(1_009)
            .wrapping_add(step_i.wrapping_mul(997))
            .wrapping_add(u32::from(actor).wrapping_mul(31))
            .wrapping_add(1);
        let ev = pub_ev.evidence_for_observer(actor as usize, &game);
        let t0 = Instant::now();
        let (chosen_idx, chosen_sub, p_win) = if is_a {
            choose_action(
                &game,
                eval_a,
                scfg_a,
                raw_tactical_a,
                move_seed,
                scratch,
                cache_a.as_mut(),
                carry_a.as_mut(),
                Some(&ev),
                &mut tel_a,
            )
        } else {
            choose_action(
                &game,
                eval_b,
                scfg_b,
                raw_tactical_b,
                move_seed,
                scratch,
                cache_b.as_mut(),
                carry_b.as_mut(),
                Some(&ev),
                &mut tel_b,
            )
        };
        let dt = t0.elapsed().as_nanos();
        if is_a {
            moves_a += 1;
            ns_a = ns_a.saturating_add(dt);
            if let Some(p) = p_win {
                preds_a.push(p);
            }
        } else {
            moves_b += 1;
            ns_b = ns_b.saturating_add(dt);
            if let Some(p) = p_win {
                preds_b.push(p);
            }
        }
        let action = Action::from_index(chosen_idx, game.state.waiting.is_choose_active())
            .unwrap_or(Action::DeclareEnd);
        pub_ev.observe_pre_action(&game, actor as usize, action);
        game.step_rl_sub(&REGISTRY_V2, action, chosen_sub);
        pub_ev.observe_post_action(&game);
        step_i += 1;
    }

    let outcome = match game.state.winner {
        w if w == a_seat => GameOutcome::WinA,
        0 | 1 => GameOutcome::LossA,
        _ => GameOutcome::Draw,
    };
    (
        outcome,
        game.state.round,
        moves_a,
        moves_b,
        ns_a,
        ns_b,
        tel_a,
        tel_b,
    )
}

fn format_opt_f64(val: Option<f64>) -> String {
    match val {
        Some(v) => format!("{v:.4}"),
        None => "N/A".to_string(),
    }
}

/// Run a paired-mirror arena evaluation between `net_a` and `net_b` (`v6` or `v7`), print a
/// summary table, and optionally write a structured JSON report to `cfg.out_path`.
#[cfg(feature = "burn-infer")]
pub fn run_arena<MA: BurnSearchModel, MB: BurnSearchModel>(
    cfg: &ArenaConfig,
    net_a: &MA,
    net_b: &MB,
    device: &Device,
    deck_pool: &DeckPool,
    deck_pool_a: Option<&DeckPool>,
    deck_pool_b: Option<&DeckPool>,
) -> ArenaReport {
    run_arena_with_eval(
        cfg,
        &DirectEvaluator(net_a, device),
        &DirectEvaluator(net_b, device),
        deck_pool,
        deck_pool_a,
        deck_pool_b,
    )
}

/// Backend-agnostic paired-mirror arena evaluation (supports Burn `DirectEvaluator` and native Metal `MetalBatchEvaluator`).
pub fn run_arena_with_eval<EA: SearchEvaluator, EB: SearchEvaluator>(
    cfg: &ArenaConfig,
    eval_a: &EA,
    eval_b: &EB,
    deck_pool: &DeckPool,
    deck_pool_a: Option<&DeckPool>,
    deck_pool_b: Option<&DeckPool>,
) -> ArenaReport {
    run_arena_inner(
        cfg,
        eval_a,
        eval_b,
        deck_pool,
        deck_pool_a,
        deck_pool_b,
        None,
    )
}

/// Multi-threaded backend-agnostic paired-mirror arena evaluation over `Sync` evaluators
/// (e.g., `InferenceClient` backed by `InferenceServer`). NEVER pass `!Sync` `MetalBatchEvaluator`
/// directly across threads.
pub fn run_arena_with_eval_mt<EA: SearchEvaluator + Sync, EB: SearchEvaluator + Sync>(
    cfg: &ArenaConfig,
    eval_a: &EA,
    eval_b: &EB,
    deck_pool: &DeckPool,
    deck_pool_a: Option<&DeckPool>,
    deck_pool_b: Option<&DeckPool>,
) -> ArenaReport {
    let w = cfg.workers.max(1);
    let num_pairs = cfg.num_games.div_ceil(2);
    let effective_w = w.min(num_pairs.max(1));
    if effective_w <= 1 {
        return run_arena_inner(
            cfg,
            eval_a,
            eval_b,
            deck_pool,
            deck_pool_a,
            deck_pool_b,
            None,
        );
    }
    let mt_exec = |schedules: &[(
        retaim_core::deck_pool::OwnedDeckSpec,
        retaim_core::deck_pool::OwnedDeckSpec,
        u32,
    )],
                   asymmetric_decks: bool,
                   scfg_a: Option<&BeliefSearchConfig>,
                   scfg_b: Option<&BeliefSearchConfig>| {
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let done_pairs = std::sync::atomic::AtomicUsize::new(0);
        let live_w = std::sync::atomic::AtomicUsize::new(0);
        let live_l = std::sync::atomic::AtomicUsize::new(0);
        let live_d = std::sync::atomic::AtomicUsize::new(0);
        let live_2_0 = std::sync::atomic::AtomicUsize::new(0);
        let live_1_1 = std::sync::atomic::AtomicUsize::new(0);
        let live_0_2 = std::sync::atomic::AtomicUsize::new(0);
        let t_mt = Instant::now();
        let total_pairs_mt = schedules.len();
        let raw_t_a = cfg.side_a.raw_tactical;
        let raw_t_b = cfg.side_b.raw_tactical;
        let roll_dice_count = cfg.roll_dice_count;
        let mut sorted: Vec<_> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(effective_w);
            for _ in 0..effective_w {
                let next_idx_ref = &next_idx;
                let done_pairs_ref = &done_pairs;
                let live_w_ref = &live_w;
                let live_l_ref = &live_l;
                let live_d_ref = &live_d;
                let live_2_0_ref = &live_2_0;
                let live_1_1_ref = &live_1_1;
                let live_0_2_ref = &live_0_2;
                handles.push(s.spawn(move || {
                    let mut scratch = MoveScratch::new();
                    let mut preds_a = Vec::with_capacity(64);
                    let mut preds_b = Vec::with_capacity(64);
                    let mut local = Vec::new();
                    loop {
                        let pair_idx =
                            next_idx_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if pair_idx >= schedules.len() {
                            break;
                        }
                        let (da, db, game_seed) = &schedules[pair_idx];
                        let mut outs = [GameOutcome::Draw; 2];
                        let mut l_rounds = 0u64;
                        let mut l_ma = 0u64;
                        let mut l_mb = 0u64;
                        let mut l_na = 0u128;
                        let mut l_nb = 0u128;
                        let mut l_cal_a = CalibrationAccum::default();
                        let mut l_cal_b = CalibrationAccum::default();
                        let mut l_tel_a = SearchTelemetryAccum::default();
                        let mut l_tel_b = SearchTelemetryAccum::default();
                        for (seat_idx, slot) in outs.iter_mut().enumerate() {
                            let a_seat = seat_idx as u8;
                            let (d0, d1) = if asymmetric_decks && seat_idx == 1 {
                                (db, da)
                            } else {
                                (da, db)
                            };
                            let (outcome, round, ma, mb, tna, tnb, ta, tb) = play_single_game(
                                eval_a,
                                eval_b,
                                scfg_a,
                                scfg_b,
                                raw_t_a,
                                raw_t_b,
                                d0,
                                d1,
                                *game_seed,
                                a_seat,
                                roll_dice_count,
                                &mut scratch,
                                &mut preds_a,
                                &mut preds_b,
                            );
                            *slot = outcome;
                            l_rounds = l_rounds.saturating_add(u64::from(round));
                            l_ma = l_ma.saturating_add(ma);
                            l_mb = l_mb.saturating_add(mb);
                            l_na = l_na.saturating_add(tna);
                            l_nb = l_nb.saturating_add(tnb);
                            l_tel_a.merge(ta);
                            l_tel_b.merge(tb);
                            let ya = outcome.score_a() as f32;
                            l_cal_a.flush_game(&preds_a, ya);
                            l_cal_b.flush_game(&preds_b, 1.0 - ya);
                        }
                        for &o in &outs {
                            match o {
                                GameOutcome::WinA => {
                                    live_w_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                                GameOutcome::LossA => {
                                    live_l_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                                GameOutcome::Draw => {
                                    live_d_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        }
                        match (outs[0], outs[1]) {
                            (GameOutcome::WinA, GameOutcome::WinA) => {
                                live_2_0_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            (GameOutcome::LossA, GameOutcome::LossA) => {
                                live_0_2_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            _ => {
                                live_1_1_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        let done =
                            done_pairs_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        if done.is_multiple_of(8) && done < total_pairs_mt {
                            let w = live_w_ref.load(std::sync::atomic::Ordering::Relaxed);
                            let l = live_l_ref.load(std::sync::atomic::Ordering::Relaxed);
                            let d = live_d_ref.load(std::sync::atomic::Ordering::Relaxed);
                            let p20 = live_2_0_ref.load(std::sync::atomic::Ordering::Relaxed);
                            let p11 = live_1_1_ref.load(std::sync::atomic::Ordering::Relaxed);
                            let p02 = live_0_2_ref.load(std::sync::atomic::Ordering::Relaxed);
                            let games = w + l + d;
                            let pct = ((w as f64 + 0.5 * d as f64) / (games.max(1) as f64)) * 100.0;
                            println!(
                                "[Arena] progress {done}/{total_pairs_mt} pairs ({games} games) | A: {w}W-{l}L-{d}D ({pct:.1}%) | pairs {p20}-{p11}-{p02} | {:.1}s",
                                t_mt.elapsed().as_secs_f64()
                            );
                            let _ = std::io::stdout().flush();
                        }
                        local.push((
                            pair_idx, outs, l_rounds, l_ma, l_mb, l_na, l_nb, l_cal_a, l_cal_b,
                            l_tel_a, l_tel_b,
                        ));
                    }
                    local
                }));
            }
            let mut merged = Vec::with_capacity(schedules.len());
            for h in handles {
                merged.extend(h.join().expect("arena worker thread panicked"));
            }
            merged
        });
        sorted.sort_unstable_by_key(|r| r.0);
        sorted
    };
    run_arena_inner(
        cfg,
        eval_a,
        eval_b,
        deck_pool,
        deck_pool_a,
        deck_pool_b,
        Some(&mt_exec),
    )
}

type MtPairResult = (
    usize,
    [GameOutcome; 2],
    u64,
    u64,
    u64,
    u128,
    u128,
    CalibrationAccum,
    CalibrationAccum,
    SearchTelemetryAccum,
    SearchTelemetryAccum,
);

#[allow(clippy::type_complexity)]
fn run_arena_inner<EA: SearchEvaluator, EB: SearchEvaluator>(
    cfg: &ArenaConfig,
    eval_a: &EA,
    eval_b: &EB,
    deck_pool: &DeckPool,
    deck_pool_a: Option<&DeckPool>,
    deck_pool_b: Option<&DeckPool>,
    mt_runner: Option<
        &dyn Fn(
            &[(
                retaim_core::deck_pool::OwnedDeckSpec,
                retaim_core::deck_pool::OwnedDeckSpec,
                u32,
            )],
            bool,
            Option<&BeliefSearchConfig>,
            Option<&BeliefSearchConfig>,
        ) -> Vec<MtPairResult>,
    >,
) -> ArenaReport {
    let num_pairs = cfg.num_games.div_ceil(2);
    let total_games = num_pairs * 2;
    let scfg_a = cfg.side_a.to_belief_search_config();
    let scfg_b = cfg.side_b.to_belief_search_config();
    let asymmetric_decks = deck_pool_a.is_some() || deck_pool_b.is_some();
    let pool_a = deck_pool_a.unwrap_or(deck_pool);
    let pool_b = deck_pool_b.unwrap_or(deck_pool);
    let workers = if mt_runner.is_some() {
        cfg.workers.max(1).min(num_pairs.max(1))
    } else {
        1
    };

    let mut rng_state = cfg.seed;
    let mut schedules = Vec::with_capacity(num_pairs);
    for _ in 0..num_pairs {
        let pair_rng_seed = (splitmix64(&mut rng_state) as u32) & 0x7FFF_FFFF;
        let mut pair_rng = MinStdRng::new(pair_rng_seed);
        let (da, db) = if asymmetric_decks {
            (
                pool_a.sample(&mut pair_rng).clone(),
                pool_b.sample(&mut pair_rng).clone(),
            )
        } else {
            (
                deck_pool.sample(&mut pair_rng).clone(),
                deck_pool.sample(&mut pair_rng).clone(),
            )
        };
        let game_seed = (splitmix64(&mut rng_state) as u32).max(1);
        schedules.push((da, db, game_seed));
    }

    let mut a_wins = 0usize;
    let mut a_losses = 0usize;
    let mut draws = 0usize;
    let mut seat0_score_sum = 0.0f64;
    let mut seat1_score_sum = 0.0f64;
    let mut pairs = PairStats::default();
    let mut pair_means = vec![0.5f64; num_pairs];
    let mut total_rounds = 0u64;
    let mut moves_a = 0u64;
    let mut moves_b = 0u64;
    let mut ns_a = 0u128;
    let mut ns_b = 0u128;
    let mut cal_a = CalibrationAccum::default();
    let mut cal_b = CalibrationAccum::default();
    let mut tel_a = SearchTelemetryAccum::default();
    let mut tel_b = SearchTelemetryAccum::default();

    if asymmetric_decks {
        println!(
            "[Arena] Starting {total_games} games ({num_pairs} paired asymmetric deck matches, workers={workers}) on decks_a={} ({} decks) vs decks_b={} ({} decks) seed={}",
            pool_a.source,
            pool_a.len(),
            pool_b.source,
            pool_b.len(),
            cfg.seed,
        );
    } else {
        println!(
            "[Arena] Starting {total_games} games ({num_pairs} paired mirrors, workers={workers}) on decks={} ({} decks) seed={}",
            deck_pool.source,
            deck_pool.len(),
            cfg.seed,
        );
    }
    println!("[Arena] Side A: {} | {}", cfg.ckpt_a, cfg.side_a.label());
    println!("[Arena] Side B: {} | {}", cfg.ckpt_b, cfg.side_b.label());
    if cfg.roll_dice_count != 8 {
        println!(
            "[Arena] Perturbed rule: roll_dice_count={}",
            cfg.roll_dice_count
        );
    }

    let t_start = Instant::now();
    if let Some(runner) = mt_runner {
        let sorted = runner(
            &schedules,
            asymmetric_decks,
            scfg_a.as_ref(),
            scfg_b.as_ref(),
        );
        for (pair_idx, outs, l_rounds, l_ma, l_mb, l_na, l_nb, l_cal_a, l_cal_b, l_ta, l_tb) in
            sorted
        {
            tel_a.merge(l_ta);
            tel_b.merge(l_tb);
            for (seat_idx, &outcome) in outs.iter().enumerate() {
                match outcome {
                    GameOutcome::WinA => a_wins += 1,
                    GameOutcome::LossA => a_losses += 1,
                    GameOutcome::Draw => draws += 1,
                }
                let sa = outcome.score_a();
                if seat_idx == 0 {
                    seat0_score_sum += sa;
                } else {
                    seat1_score_sum += sa;
                }
            }
            pairs.record_pair(outs[0], outs[1]);
            pair_means[pair_idx] = 0.5 * (outs[0].score_a() + outs[1].score_a());
            total_rounds = total_rounds.saturating_add(l_rounds);
            moves_a = moves_a.saturating_add(l_ma);
            moves_b = moves_b.saturating_add(l_mb);
            ns_a = ns_a.saturating_add(l_na);
            ns_b = ns_b.saturating_add(l_nb);
            cal_a.count += l_cal_a.count;
            cal_a.brier_sum += l_cal_a.brier_sum;
            cal_b.count += l_cal_b.count;
            cal_b.brier_sum += l_cal_b.brier_sum;
            for b in 0..ECE_BINS {
                cal_a.bin_count[b] += l_cal_a.bin_count[b];
                cal_a.bin_pred_sum[b] += l_cal_a.bin_pred_sum[b];
                cal_a.bin_obs_sum[b] += l_cal_a.bin_obs_sum[b];
                cal_b.bin_count[b] += l_cal_b.bin_count[b];
                cal_b.bin_pred_sum[b] += l_cal_b.bin_pred_sum[b];
                cal_b.bin_obs_sum[b] += l_cal_b.bin_obs_sum[b];
            }
        }
        println!(
            "[Arena] progress {num_pairs}/{num_pairs} pairs ({total_games} games) | A: {a_wins}W-{a_losses}L-{draws}D ({:.1}%) | pairs {}-{}-{} | {:.1}s",
            ((a_wins as f64 + 0.5 * draws as f64) / (total_games.max(1) as f64)) * 100.0,
            pairs.a_2_0,
            pairs.split_1_1,
            pairs.a_0_2,
            t_start.elapsed().as_secs_f64(),
        );
    } else {
        let mut scratch = MoveScratch::new();
        let mut preds_a = Vec::with_capacity(64);
        let mut preds_b = Vec::with_capacity(64);
        for (pair_idx, (da, db, game_seed)) in schedules.iter().enumerate() {
            let mut pair_outcomes = [GameOutcome::Draw; 2];
            for (seat_idx, slot) in pair_outcomes.iter_mut().enumerate() {
                let a_seat = seat_idx as u8;
                let (d0, d1) = if asymmetric_decks && seat_idx == 1 {
                    (db, da)
                } else {
                    (da, db)
                };
                let (outcome, round, ma, mb, tna, tnb, ta, tb) = play_single_game(
                    eval_a,
                    eval_b,
                    scfg_a.as_ref(),
                    scfg_b.as_ref(),
                    cfg.side_a.raw_tactical,
                    cfg.side_b.raw_tactical,
                    d0,
                    d1,
                    *game_seed,
                    a_seat,
                    cfg.roll_dice_count,
                    &mut scratch,
                    &mut preds_a,
                    &mut preds_b,
                );
                tel_a.merge(ta);
                tel_b.merge(tb);
                *slot = outcome;
                match outcome {
                    GameOutcome::WinA => a_wins += 1,
                    GameOutcome::LossA => a_losses += 1,
                    GameOutcome::Draw => draws += 1,
                }
                let sa = outcome.score_a();
                if seat_idx == 0 {
                    seat0_score_sum += sa;
                } else {
                    seat1_score_sum += sa;
                }
                total_rounds = total_rounds.saturating_add(u64::from(round));
                moves_a = moves_a.saturating_add(ma);
                moves_b = moves_b.saturating_add(mb);
                ns_a = ns_a.saturating_add(tna);
                ns_b = ns_b.saturating_add(tnb);
                let ya = sa as f32;
                cal_a.flush_game(&preds_a, ya);
                cal_b.flush_game(&preds_b, 1.0 - ya);
            }
            pairs.record_pair(pair_outcomes[0], pair_outcomes[1]);
            pair_means[pair_idx] = 0.5 * (pair_outcomes[0].score_a() + pair_outcomes[1].score_a());
            let done_pairs = pair_idx + 1;
            if done_pairs == num_pairs || done_pairs.is_multiple_of(8) {
                let done_games = done_pairs * 2;
                let cur_score = (a_wins as f64 + 0.5 * draws as f64) / (done_games as f64);
                println!(
                    "[Arena] progress {done_pairs}/{num_pairs} pairs ({done_games} games) | A: {a_wins}W-{a_losses}L-{draws}D ({:.1}%) | pairs {}-{}-{} | {:.1}s",
                    cur_score * 100.0,
                    pairs.a_2_0,
                    pairs.split_1_1,
                    pairs.a_0_2,
                    t_start.elapsed().as_secs_f64(),
                );
            }
        }
    }

    let score_sum = a_wins as f64 + 0.5 * draws as f64;
    let a_score = if total_games > 0 {
        score_sum / (total_games as f64)
    } else {
        0.5
    };
    let wilson = wilson_ci_95(score_sum, total_games);
    let paired_ci = paired_score_ci_95(&pair_means);
    let elo_delta = elo_delta_from_score(a_score);
    let elo_ci_95 = (
        elo_delta_from_score(wilson.0),
        elo_delta_from_score(wilson.1),
    );
    let paired_elo_ci_95 = (
        elo_delta_from_score(paired_ci.0),
        elo_delta_from_score(paired_ci.1),
    );
    let a_seat0_score = if num_pairs > 0 {
        seat0_score_sum / (num_pairs as f64)
    } else {
        0.5
    };
    let a_seat1_score = if num_pairs > 0 {
        seat1_score_sum / (num_pairs as f64)
    } else {
        0.5
    };
    let mcnemar_p = mcnemar_exact_two_sided_p(pairs.mcnemar_n10, pairs.mcnemar_n01);
    let mean_rounds = if total_games > 0 {
        (total_rounds as f64) / (total_games as f64)
    } else {
        0.0
    };
    let mean_ms_per_move_a = if moves_a > 0 {
        (ns_a as f64) / 1_000_000.0 / (moves_a as f64)
    } else {
        0.0
    };
    let mean_ms_per_move_b = if moves_b > 0 {
        (ns_b as f64) / 1_000_000.0 / (moves_b as f64)
    } else {
        0.0
    };
    let cal_rep_a = cal_a.report();
    let cal_rep_b = cal_b.report();

    let report = ArenaReport {
        num_pairs,
        total_games,
        a_wins,
        a_losses,
        draws,
        a_score,
        wilson_ci_95: wilson,
        paired_score_ci_95: paired_ci,
        elo_delta,
        elo_ci_95,
        paired_elo_ci_95,
        a_seat0_score,
        a_seat1_score,
        pairs,
        mcnemar_p_two_sided: mcnemar_p,
        mean_rounds,
        moves_a,
        moves_b,
        mean_ms_per_move_a,
        mean_ms_per_move_b,
        cal_a: cal_rep_a,
        cal_b: cal_rep_b,
    };

    println!("============================================================");
    println!("[Arena Summary] A vs B ({total_games} games, {num_pairs} pairs)");
    println!(
        "  Record (A)     : {a_wins}W - {a_losses}L - {draws}D | score = {:.2}% (95% Wilson [{:.2}%, {:.2}%])",
        report.a_score * 100.0,
        report.wilson_ci_95.0 * 100.0,
        report.wilson_ci_95.1 * 100.0,
    );
    println!(
        "  Elo delta (A-B): {:+.1} (95% paired CI [{:+.1}, {:+.1}] | Wilson [{:+.1}, {:+.1}])",
        report.elo_delta,
        report.paired_elo_ci_95.0,
        report.paired_elo_ci_95.1,
        report.elo_ci_95.0,
        report.elo_ci_95.1,
    );
    println!(
        "  Seat splits (A): Seat 0 = {:.2}% | Seat 1 = {:.2}%",
        report.a_seat0_score * 100.0,
        report.a_seat1_score * 100.0,
    );
    println!(
        "  Pair outcomes  : 2-0 = {} | 1-1 = {} | 0-2 = {} | McNemar n10={} n01={} exact p={:.4}",
        pairs.a_2_0, pairs.split_1_1, pairs.a_0_2, pairs.mcnemar_n10, pairs.mcnemar_n01, mcnemar_p,
    );
    println!("  Mean rounds    : {:.2}", report.mean_rounds);
    println!(
        "  Mean ms/move   : A = {:.2}ms ({} moves) | B = {:.2}ms ({} moves)",
        report.mean_ms_per_move_a, report.moves_a, report.mean_ms_per_move_b, report.moves_b,
    );
    if tel_a.searches > 0 || tel_b.searches > 0 {
        let na_suffix = if tel_a.na_st_mpc_fired > 0 || tel_b.na_st_mpc_fired > 0 {
            format!(
                " | na_st_mpc: A={} B={}",
                tel_a.na_st_mpc_fired, tel_b.na_st_mpc_fired
            )
        } else {
            String::new()
        };
        println!(
            "  Search probes  : A carry={:.1}% ({}/{}) tt={:.1}% ({}/{}) util={:.1}% dl={:.1}% | B carry={:.1}% ({}/{}) tt={:.1}% ({}/{}) util={:.1}% dl={:.1}%{}",
            tel_a.carry_rate() * 100.0,
            tel_a.carry_hits,
            tel_a.searches,
            tel_a.tt_hit_rate() * 100.0,
            tel_a.tt_hits,
            tel_a.tt_probes,
            tel_a.budget_util() * 100.0,
            tel_a.deadline_rate() * 100.0,
            tel_b.carry_rate() * 100.0,
            tel_b.carry_hits,
            tel_b.searches,
            tel_b.tt_hit_rate() * 100.0,
            tel_b.tt_hits,
            tel_b.tt_probes,
            tel_b.budget_util() * 100.0,
            tel_b.deadline_rate() * 100.0,
            na_suffix,
        );
    }
    println!("  V_pub cal (p=0.5*(V+1)=sigmoid(p_win_logit)):");
    println!(
        "    Side A       : Brier = {} | 10-bin ECE = {} (n={})",
        format_opt_f64(cal_rep_a.brier),
        format_opt_f64(cal_rep_a.ece),
        cal_rep_a.count,
    );
    println!(
        "    Side B       : Brier = {} | 10-bin ECE = {} (n={})",
        format_opt_f64(cal_rep_b.brier),
        format_opt_f64(cal_rep_b.ece),
        cal_rep_b.count,
    );
    println!("============================================================");

    let wall_time_s = t_start.elapsed().as_secs_f64();
    let provenance = json!({
        "timestamp_utc_s": utc_epoch_secs(),
        "git_sha": retaim_build_info::git_sha(),
        "build_utc": retaim_build_info::build_utc(),
        "backend": if cfg.native_metal { "native-metal" } else { compile_time_backend() },
        "precision": cfg.precision.as_deref().unwrap_or("default"),
        "schema_hash": format!("{:#018x}", retaim_core::generated_schema::SCHEMA_HASH),
        "vocab_hash": format!("{:#018x}", retaim_core::encoder::VOCAB_HASH),
        "wall_time_s": wall_time_s,
        "ckpt_a": cfg.ckpt_a,
        "ckpt_b": cfg.ckpt_b,
        "decks": deck_pool.source,
        "asymmetric_decks": asymmetric_decks,
        "decks_a": deck_pool_a.map(|p| p.source.as_str()),
        "decks_b": deck_pool_b.map(|p| p.source.as_str()),
        "workers": workers,
        "seed": cfg.seed,
        "games": total_games,
    });

    if let Some(ref out_path) = cfg.out_path {
        let payload = json!({
            "provenance": provenance,
            "config": {
                "ckpt_a": cfg.ckpt_a,
                "ckpt_b": cfg.ckpt_b,
                "decks": deck_pool.source,
                "deck_count": deck_pool.len(),
                "asymmetric_decks": asymmetric_decks,
                "decks_a": deck_pool_a.map(|p| p.source.as_str()),
                "decks_b": deck_pool_b.map(|p| p.source.as_str()),
                "requested_games": cfg.num_games,
                "total_games": total_games,
                "num_pairs": num_pairs,
                "seed": cfg.seed,
                "roll_dice_count": cfg.roll_dice_count,
                "side_a": side_cfg_to_json(&cfg.side_a),
                "side_b": side_cfg_to_json(&cfg.side_b),
            },
            "results": {
                "a_wins": report.a_wins,
                "a_losses": report.a_losses,
                "draws": report.draws,
                "a_score": report.a_score,
                "wilson_ci_95": [report.wilson_ci_95.0, report.wilson_ci_95.1],
                "paired_score_ci_95": [report.paired_score_ci_95.0, report.paired_score_ci_95.1],
                "elo_delta": report.elo_delta,
                "elo_ci_95": [report.elo_ci_95.0, report.elo_ci_95.1],
                "paired_elo_ci_95": [report.paired_elo_ci_95.0, report.paired_elo_ci_95.1],
                "mean_rounds": report.mean_rounds,
            },
            "seat_splits": {
                "a_seat0_score": report.a_seat0_score,
                "a_seat1_score": report.a_seat1_score,
            },
            "pairs": {
                "a_2_0": pairs.a_2_0,
                "split_1_1": pairs.split_1_1,
                "a_0_2": pairs.a_0_2,
            },
            "mcnemar": {
                "n10": pairs.mcnemar_n10,
                "n01": pairs.mcnemar_n01,
                "p_two_sided_exact": report.mcnemar_p_two_sided,
            },
            "timing": {
                "moves_a": report.moves_a,
                "moves_b": report.moves_b,
                "mean_ms_per_move_a": report.mean_ms_per_move_a,
                "mean_ms_per_move_b": report.mean_ms_per_move_b,
            },
            "search_telemetry": {
                "a_searches": tel_a.searches,
                "a_carryover_hit_rate": tel_a.carry_rate(),
                "a_intra_pid_tt_probes": tel_a.tt_probes,
                "a_intra_pid_tt_hit_rate": tel_a.tt_hit_rate(),
                "a_na_st_mpc_fired": tel_a.na_st_mpc_fired,
                "a_obs_dag_merges": tel_a.obs_dag_merges,
                "a_opp_unseen_appended": tel_a.opp_unseen_appended,
                "a_budget_util": tel_a.budget_util(),
                "a_deadline_rate": tel_a.deadline_rate(),
                "b_searches": tel_b.searches,
                "b_carryover_hit_rate": tel_b.carry_rate(),
                "b_intra_pid_tt_probes": tel_b.tt_probes,
                "b_intra_pid_tt_hit_rate": tel_b.tt_hit_rate(),
                "b_na_st_mpc_fired": tel_b.na_st_mpc_fired,
                "b_obs_dag_merges": tel_b.obs_dag_merges,
                "b_opp_unseen_appended": tel_b.opp_unseen_appended,
                "b_budget_util": tel_b.budget_util(),
                "b_deadline_rate": tel_b.deadline_rate(),
            },
            "calibration_a": {
                "metric": "terminal_mc_v_pub",
                "count": cal_rep_a.count,
                "brier": cal_rep_a.brier,
                "ece_10bin": cal_rep_a.ece,
            },
            "calibration_b": {
                "metric": "terminal_mc_v_pub",
                "count": cal_rep_b.count,
                "brier": cal_rep_b.brier,
                "ece_10bin": cal_rep_b.ece,
            },
        });
        let p = Path::new(out_path);
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).unwrap_or_else(|e| {
                panic!(
                    "failed to create arena output dir {}: {e}",
                    parent.display()
                )
            });
        }
        let body = serde_json::to_string_pretty(&payload).expect("serialize arena JSON");
        fs::write(p, body)
            .unwrap_or_else(|e| panic!("failed to write arena report {}: {e}", p.display()));
        println!("[Arena] Wrote JSON report -> {}", p.display());
    }

    let ledger_disabled = cfg.no_ledger
        || cfg.roll_dice_count != 8
        || cfg!(test)
        || std::env::var("RETAIM_NO_LEDGER")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if !ledger_disabled {
        let ledger_path = Path::new("runs/ledger.jsonl");
        let ledger_entry = json!({
            "kind": "arena",
            "provenance": provenance,
            "roll_dice_count": cfg.roll_dice_count,
            "side_a": cfg.side_a.label(),
            "side_b": cfg.side_b.label(),
            "a_wins": report.a_wins,
            "a_losses": report.a_losses,
            "draws": report.draws,
            "a_score": report.a_score,
            "elo_delta": report.elo_delta,
            "elo_ci_95": [report.elo_ci_95.0, report.elo_ci_95.1],
            "paired_elo_ci_95": [report.paired_elo_ci_95.0, report.paired_elo_ci_95.1],
            "mcnemar_p": report.mcnemar_p_two_sided,
            "mean_rounds": report.mean_rounds,
            "mean_ms_per_move_a": report.mean_ms_per_move_a,
            "mean_ms_per_move_b": report.mean_ms_per_move_b,
            "brier_a": cal_rep_a.brier,
            "ece_a": cal_rep_a.ece,
            "brier_b": cal_rep_b.brier,
            "ece_b": cal_rep_b.ece,
            "out_path": cfg.out_path,
        });
        let write_res = (|| -> std::io::Result<()> {
            if let Some(parent) = ledger_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(ledger_path)?;
            writeln!(f, "{ledger_entry}")
        })();
        if let Err(e) = write_res {
            eprintln!(
                "[Arena] warning: failed to append {}: {e}",
                ledger_path.display()
            );
        }
    }

    report
}

#[cfg(test)]
mod tests {
    use super::{
        CalibrationAccum, GameOutcome, PairStats, elo_delta_from_score, mcnemar_exact_two_sided_p,
        wilson_ci_95,
    };

    #[test]
    fn wilson_ci_95_matches_textbook_values() {
        let (lo, hi) = wilson_ci_95(50.0, 100);
        assert!((lo - 0.4038).abs() < 1e-3, "unexpected lo={lo}");
        assert!((hi - 0.5962).abs() < 1e-3, "unexpected hi={hi}");

        let (lo0, hi0) = wilson_ci_95(0.0, 20);
        assert!(lo0.abs() < 1e-12, "unexpected lo0={lo0}");
        assert!((hi0 - 0.1611).abs() < 1e-3, "unexpected hi0={hi0}");

        let (lo1, hi1) = wilson_ci_95(20.0, 20);
        assert!((lo1 - 0.8389).abs() < 1e-3, "unexpected lo1={lo1}");
        assert!((hi1 - 1.0).abs() < 1e-12, "unexpected hi1={hi1}");

        assert_eq!(wilson_ci_95(0.0, 0), (0.0, 1.0));
    }

    #[test]
    fn elo_delta_conversions_and_clamps() {
        assert!((elo_delta_from_score(0.5) - 0.0).abs() < 1e-9);
        let expected_75 = 400.0 * 3.0_f64.log10();
        assert!((elo_delta_from_score(0.75) - expected_75).abs() < 1e-6);
        assert!((elo_delta_from_score(0.25) + expected_75).abs() < 1e-6);

        let hi = elo_delta_from_score(1.0);
        let lo = elo_delta_from_score(0.0);
        assert!(hi.is_finite() && hi > 1500.0);
        assert!(lo.is_finite() && lo < -1500.0);
        assert!((hi + lo).abs() < 1e-9);
    }

    #[test]
    fn mcnemar_exact_two_sided_matches_known_binomial_sums() {
        assert_eq!(mcnemar_exact_two_sided_p(0, 0), 1.0);

        // n=10, k=0 -> 2 * (1 / 1024)
        let p_10_0 = mcnemar_exact_two_sided_p(10, 0);
        assert!((p_10_0 - 2.0 / 1024.0).abs() < 1e-12, "got {p_10_0}");

        // Symmetric ordering invariant
        assert!((p_10_0 - mcnemar_exact_two_sided_p(0, 10)).abs() < 1e-12);

        // n=6, k=1 -> 2 * (1 + 6) / 64 = 14 / 64
        let p_6_1 = mcnemar_exact_two_sided_p(5, 1);
        assert!((p_6_1 - 14.0 / 64.0).abs() < 1e-12, "got {p_6_1}");

        // n=10, k=5 -> clamped to 1.0
        assert!((mcnemar_exact_two_sided_p(5, 5) - 1.0).abs() < 1e-12);

        // Large n stability (no overflow/NaN)
        let p_large = mcnemar_exact_two_sided_p(600, 500);
        assert!(p_large.is_finite() && p_large > 0.0 && p_large < 0.005);
    }

    #[test]
    fn calibration_brier_and_ece_behave_accurately() {
        let empty = CalibrationAccum::default().report();
        assert_eq!(empty.count, 0);
        assert_eq!(empty.brier, None);
        assert_eq!(empty.ece, None);

        let mut perfect = CalibrationAccum::default();
        perfect.record(1.0, 1.0);
        perfect.record(0.0, 0.0);
        let rp = perfect.report();
        assert_eq!(rp.count, 2);
        assert!((rp.brier.unwrap() - 0.0).abs() < 1e-12);
        assert!((rp.ece.unwrap() - 0.0).abs() < 1e-12);

        let mut half = CalibrationAccum::default();
        half.record(0.5, 1.0);
        half.record(0.5, 0.0);
        let rh = half.report();
        assert!((rh.brier.unwrap() - 0.25).abs() < 1e-12);
        assert!((rh.ece.unwrap() - 0.0).abs() < 1e-12);

        let mut miscal = CalibrationAccum::default();
        miscal.record(0.8, 1.0);
        miscal.record(0.8, 0.0);
        let rm = miscal.report();
        assert!((rm.brier.unwrap() - 0.34).abs() < 1e-6);
        assert!((rm.ece.unwrap() - 0.30).abs() < 1e-6);
    }

    #[test]
    fn pair_stats_counts_wins_losses_splits_and_draws() {
        let mut ps = PairStats::default();
        ps.record_pair(GameOutcome::WinA, GameOutcome::WinA);
        ps.record_pair(GameOutcome::WinA, GameOutcome::LossA);
        ps.record_pair(GameOutcome::LossA, GameOutcome::WinA);
        ps.record_pair(GameOutcome::LossA, GameOutcome::LossA);
        ps.record_pair(GameOutcome::Draw, GameOutcome::Draw);
        ps.record_pair(GameOutcome::WinA, GameOutcome::Draw);
        ps.record_pair(GameOutcome::Draw, GameOutcome::LossA);

        assert_eq!(ps.a_2_0, 1);
        assert_eq!(ps.a_0_2, 1);
        assert_eq!(ps.split_1_1, 5);
        assert_eq!(ps.mcnemar_n10, 2); // (W,W) and (W,D)
        assert_eq!(ps.mcnemar_n01, 2); // (L,L) and (D,L)
    }

    #[test]
    fn paired_score_ci_narrows_with_high_split_rate() {
        let mut pair_means = vec![0.5f64; 68];
        pair_means.extend(std::iter::repeat_n(1.0, 16));
        pair_means.extend(std::iter::repeat_n(0.0, 16));
        let (plo, phi) = super::paired_score_ci_95(&pair_means);
        let (wlo, whi) = wilson_ci_95(100.0, 200);
        assert!(
            (phi - plo) < (whi - wlo),
            "paired CI width ({:.4}) must be narrower than unpaired Wilson ({:.4}) at 68% splits",
            phi - plo,
            whi - wlo
        );
    }

    #[test]
    fn paired_score_ci_zero_variance_falls_back_to_wilson() {
        let all_split = vec![0.5f64; 16];
        let (slo, shi) = super::paired_score_ci_95(&all_split);
        assert!(shi > slo && slo < 0.5 && shi > 0.5, "got [{slo}, {shi}]");

        let all_win = vec![1.0f64; 16];
        let (wlo, whi) = super::paired_score_ci_95(&all_win);
        assert!(wlo < 1.0 && (whi - wlo) > 0.01, "got [{wlo}, {whi}]");
    }

    #[test]
    fn arena_public_evidence_tracker_never_peeks_hidden_hand_or_pile() {
        let pool = retaim_core::deck_pool::DeckPool::builtin_v73();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let game = retaim_core::v2::game::GameV2::new_game(
            &retaim_core::REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            retaim_core::v2::state::GameConfigV2::default(),
            42,
        )
        .expect("valid game");
        let mut tracker = super::ArenaPublicEvidenceTracker::default();
        let ev0 = tracker.evidence_for_observer(0, &game);
        let ev1 = tracker.evidence_for_observer(1, &game);
        assert!(
            ev0.seen_initial_counts.is_empty(),
            "unplayed hidden opp cards leaked into seat-0 evidence: {:?}",
            ev0.seen_initial_counts
        );
        assert!(
            ev1.seen_initial_counts.is_empty(),
            "unplayed hidden opp cards leaked into seat-1 evidence: {:?}",
            ev1.seen_initial_counts
        );
        // Tuning an initial card increments `hidden_initial_removed` without leaking card ID.
        tracker.observe_pre_action(
            &game,
            1,
            retaim_core::action::Action::ElementalTuning {
                hand_idx: 0,
                burn_die: retaim_core::types::DiceType::Cryo,
            },
        );
        let ev0_tuned = tracker.evidence_for_observer(0, &game);
        assert_eq!(ev0_tuned.hidden_initial_removed, 1);
        assert!(
            ev0_tuned.seen_initial_counts.is_empty(),
            "tuned card ID must never leak into seen_initial_counts: {:?}",
            ev0_tuned.seen_initial_counts
        );
    }

    #[test]
    fn arena_public_evidence_tracker_dice_zero_leak_permutation_and_legend_hint() {
        let pool = retaim_core::deck_pool::DeckPool::builtin_v73();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let mut game_a = retaim_core::v2::game::GameV2::new_game(
            &retaim_core::REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            retaim_core::v2::state::GameConfigV2::default(),
            42,
        )
        .expect("valid game");
        // Advance into Action phase with 8 known-total dice.
        game_a.step_rl(
            &retaim_core::REGISTRY_V2,
            retaim_core::action::Action::SwitchHands(0),
        );
        game_a.step_rl(
            &retaim_core::REGISTRY_V2,
            retaim_core::action::Action::SwitchHands(0),
        );
        game_a.step_rl(
            &retaim_core::REGISTRY_V2,
            retaim_core::action::Action::ChooseActive(0),
        );
        game_a.step_rl(
            &retaim_core::REGISTRY_V2,
            retaim_core::action::Action::ChooseActive(0),
        );
        while matches!(
            game_a.state.waiting,
            retaim_core::v2::state::WaitingV2::RerollDice { .. }
        ) {
            let bits = game_a.legal_action_bits(&retaim_core::REGISTRY_V2);
            let act =
                retaim_core::action::Action::from_index(bits.trailing_zeros() as usize, false)
                    .unwrap();
            game_a.step_rl(&retaim_core::REGISTRY_V2, act);
        }
        let mut dice_a = retaim_core::v2::state::DicePoolV2::EMPTY;
        dice_a.add(retaim_core::v2::types::DiceKind::OmniOrAligned, 2);
        dice_a.add(retaim_core::v2::types::DiceKind::Cryo, 2);
        dice_a.add(retaim_core::v2::types::DiceKind::Pyro, 2);
        dice_a.add(retaim_core::v2::types::DiceKind::Hydro, 2);
        game_a.state.players[1].dice = dice_a;

        // Permute seat 1's dice lanes while preserving total=8.
        let mut game_b = game_a;
        let mut dice_b = retaim_core::v2::state::DicePoolV2::EMPTY;
        dice_b.add(retaim_core::v2::types::DiceKind::Dendro, 3);
        dice_b.add(retaim_core::v2::types::DiceKind::Geo, 3);
        dice_b.add(retaim_core::v2::types::DiceKind::Anemo, 2);
        game_b.state.players[1].dice = dice_b;

        let mut tr_a = super::ArenaPublicEvidenceTracker::default();
        let mut tr_b = super::ArenaPublicEvidenceTracker::default();
        let tune_act = retaim_core::action::Action::ElementalTuning {
            hand_idx: 0,
            burn_die: retaim_core::types::DiceType::Cryo,
        };
        tr_a.observe_pre_action(&game_a, 1, tune_act);
        tr_b.observe_pre_action(&game_b, 1, tune_act);
        let ev_a = tr_a.evidence_for_observer(0, &game_a);
        let ev_b = tr_b.evidence_for_observer(0, &game_b);
        assert_eq!(ev_a.min_known_dice, ev_b.min_known_dice);
        assert_eq!(ev_a.min_known_dice.iter().sum::<u8>(), 1);
        assert_eq!(ev_a.seen_initial_counts, ev_b.seen_initial_counts);
        assert_eq!(ev_a.hidden_initial_removed, ev_b.hidden_initial_removed);
        assert_eq!(ev_a.legend_hint, ev_b.legend_hint);

        // Spending 1 die decays pinned count via saturating_sub(spent).
        game_a.state.players[1]
            .dice
            .remove(retaim_core::v2::types::DiceKind::Hydro, 1);
        tr_a.observe_post_action(&game_a);
        assert_eq!(
            tr_a.evidence_for_observer(0, &game_a).min_known_dice,
            [0; 8]
        );

        // Legend flag forces OppLegendHint::Impossible.
        game_a.state.players[1].legend_used = true;
        assert_eq!(
            tr_a.evidence_for_observer(0, &game_a).legend_hint,
            retaim_core::v2::types::OppLegendHint::Impossible
        );

        // Round change / Roll phase clears min_known_dice.
        tr_a.observe_pre_action(&game_a, 1, tune_act);
        assert_eq!(
            tr_a.evidence_for_observer(0, &game_a)
                .min_known_dice
                .iter()
                .sum::<u8>(),
            1
        );
        game_a.state.round += 1;
        game_a.state.phase = retaim_core::v2::types::PhaseKind::Roll;
        assert_eq!(
            tr_a.evidence_for_observer(0, &game_a).min_known_dice,
            [0; 8]
        );
    }
}
