// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-Burn, zero-Proto pure-Rust search crate:
// - `evaluator`: backend-agnostic `SearchEvaluator` trait & output strides
// - `opp_card_prior`: empirical opponent deck template & card prior
// - `search_nn`: Gumbel Sequential Halving + coherent-particle SO-ISMCTS + lethal DFS
// - `generated_cli`: SSOT search CLI flags generated from `schema/model_spec.toml`

pub mod evaluator;
pub mod generated_cli;
pub mod mps_prior;
pub mod opp_card_prior;
pub mod search_nn;

pub use evaluator::{
    LEAVES_ORACLE_STRIDE, LEAVES_STRIDE, ROOT_BELIEF_STRIDE, SearchEvaluator, eval_batch_bucket_gpu,
};
pub use search_nn::{
    BeliefSearchConfig, MATCH_EVAL_CACHE_CAP, MAX_PARTICLES, MAX_PV_LEN, MAX_REPORTED_CANDIDATES,
    MatchEvalCache, OppDeckEvidence, SearchCandidate, SearchDecision, SearchExitTarget,
    SearchStats, belief_puct_search_blind_detailed_with_eval,
    belief_puct_search_blind_detailed_with_eval_cache,
    belief_puct_search_blind_exit_with_eval_cache,
    belief_puct_search_detailed_masked_with_evidence_eval,
    belief_puct_search_detailed_masked_with_evidence_eval_cache, choose_raw_tactical_action,
    choose_raw_tactical_action_with_sub, choose_raw_tactical_action_with_sub_ev,
    find_forced_lethal_line, find_forced_lethal_line_with_sub,
    iterative_deepening_lethal_dfs_bounded, iterative_deepening_lethal_dfs_bounded_sub,
};
