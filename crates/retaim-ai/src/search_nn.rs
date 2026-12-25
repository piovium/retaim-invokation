// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Thin Burn (`&RetaimNet, &Device`) convenience facade over zero-Burn `retaim_search::search_nn`.

#[cfg(test)]
use std::time::Duration;
use std::time::Instant;

use burn::prelude::*;
use retaim_core::v2::defs::RegistryV2;
use retaim_core::v2::game::GameV2;

pub use retaim_search::search_nn::*;

use crate::model::RetaimNet;

/// Run Gumbel Sequential Halving (`g = 0` at test time) + Belief-Sampled SO-ISMCTS search,
/// returning a strictly legal RL action index `0..ACTION_SPACE_SIZE`.
#[cfg(test)]
pub fn belief_puct_search(
    reg: &RegistryV2,
    game: &GameV2,
    net: &RetaimNet,
    device: &Device,
    cfg: BeliefSearchConfig,
    seed: u32,
) -> usize {
    let deadline = cfg
        .deadline_ms
        .map(|ms| Instant::now() + Duration::from_millis(ms));
    belief_puct_search_with_deadline(reg, game, net, device, cfg, seed, deadline)
}

/// Deadline-bounded Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS search
/// (accepts an explicit `Option<Instant>` deadline derived from live `SSERpc.timer`).
#[cfg(test)]
pub fn belief_puct_search_with_deadline(
    reg: &RegistryV2,
    game: &GameV2,
    net: &RetaimNet,
    device: &Device,
    cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
) -> usize {
    belief_puct_search_detailed(reg, game, net, device, cfg, seed, deadline).action_idx
}

/// Deadline-bounded Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS search returning full
/// decision telemetry (`action_idx`, `root_v_pub`, `best_q`, `sims_used`, `used_lethal`).
pub fn belief_puct_search_detailed(
    reg: &RegistryV2,
    game: &GameV2,
    net: &RetaimNet,
    device: &Device,
    cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
) -> SearchDecision {
    belief_puct_search_detailed_masked(reg, game, net, device, cfg, seed, deadline, None)
}

/// Deadline-bounded Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS search accepting an
/// optional authoritative `root_mask_bits` (from live server `pb::Request::Action`) so root
/// selection strictly stays within server-valid actions.
#[allow(clippy::too_many_arguments)]
pub fn belief_puct_search_detailed_masked(
    reg: &RegistryV2,
    game: &GameV2,
    net: &RetaimNet,
    device: &Device,
    cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
    root_mask_bits: Option<u128>,
) -> SearchDecision {
    belief_puct_search_detailed_masked_with_evidence(
        reg,
        game,
        net,
        device,
        cfg,
        seed,
        deadline,
        root_mask_bits,
        None,
    )
}

/// Deadline-bounded Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS search accepting both
/// authoritative `root_mask_bits` and public `OppDeckEvidence` from `ShadowSession::opp_seen_initial_counts`.
#[allow(clippy::too_many_arguments)]
pub fn belief_puct_search_detailed_masked_with_evidence(
    reg: &RegistryV2,
    game: &GameV2,
    net: &RetaimNet,
    device: &Device,
    cfg: BeliefSearchConfig,
    seed: u32,
    deadline: Option<Instant>,
    root_mask_bits: Option<u128>,
    evidence: Option<&OppDeckEvidence>,
) -> SearchDecision {
    belief_puct_search_detailed_masked_with_evidence_eval(
        reg,
        game,
        &crate::inference::DirectEvaluator(net, device),
        cfg,
        seed,
        deadline,
        root_mask_bits,
        evidence,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use retaim_core::action::{ACTION_SPACE_SIZE, IDX_DECLARE_END, IDX_SKILL_BASE, IDX_TUNE_BASE};
    use retaim_core::v2::generated::registry::REGISTRY_V2;
    use retaim_core::v2::state::{DicePoolV2, GameConfigV2, WaitingV2};
    use retaim_core::v2::types::{DiceKind, PhaseKind};

    #[test]
    fn search_decision_reports_ordered_top_candidates() {
        let reg = &REGISTRY_V2;
        let cards: Vec<u32> = (0..30).map(|i| 332001 + (i % 10)).collect();
        let game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            7,
        )
        .expect("valid test game");
        let device = Device::default();
        let net = crate::model::RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1)
            .init(&device);
        let cfg = BeliefSearchConfig {
            num_worlds: 2,
            sims_per_world: 4,
            max_considered_actions: 4,
            ..BeliefSearchConfig::default()
        };
        let dec = belief_puct_search_detailed(&REGISTRY_V2, &game, &net, &device, cfg, 11, None);
        assert!(dec.top_len >= 1);
        assert!(dec.top_len <= MAX_REPORTED_CANDIDATES);
        assert_eq!(dec.top_candidates[0].action_idx, dec.action_idx);
        for c in &dec.top_candidates[..dec.top_len] {
            assert!(c.action_idx < ACTION_SPACE_SIZE);
            assert!(c.q.is_finite());
            assert!(c.prior.is_finite());
            assert!((c.pv_len as usize) <= MAX_PV_LEN);
            for &pa in &c.pv_actions[..c.pv_len as usize] {
                assert!((pa as usize) < ACTION_SPACE_SIZE);
            }
        }
    }

    #[test]
    fn fast_action_lethal_dfs_finds_multi_ply_tuning_then_skill_kill() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[1].characters[0].hp = 1;
        game.state.players[1].characters[1].hp = 0;
        game.state.players[1].characters[1].alive = false;
        game.state.players[1].characters[2].hp = 0;
        game.state.players[1].characters[2].alive = false;

        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::Pyro, 3);
        assert!(!game.state.players[0].hands.is_empty());

        let bits = game.legal_action_bits(reg);
        assert_eq!(
            (bits >> IDX_SKILL_BASE) & 1,
            0,
            "Normal attack should need 1 Cryo die"
        );
        assert_ne!(
            (bits >> IDX_TUNE_BASE) & 1,
            0,
            "Elemental tuning hand card 0 should be legal"
        );

        let device = Device::default();
        let net = crate::model::RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1)
            .init(&device);
        let cfg = BeliefSearchConfig {
            num_worlds: 2,
            sims_per_world: 2,
            max_considered_actions: 4,
            ..BeliefSearchConfig::default()
        };
        let dec = belief_puct_search_detailed(&REGISTRY_V2, &game, &net, &device, cfg, 11, None);
        assert!(dec.used_lethal, "expected DFS to find tune -> kill lethal");
        assert!(
            (IDX_TUNE_BASE..IDX_DECLARE_END).contains(&dec.action_idx),
            "expected tuning action ({IDX_TUNE_BASE}..{IDX_DECLARE_END}), got {}",
            dec.action_idx
        );
    }

    #[test]
    fn multi_particle_search_reports_zero_opp_unseen_appended() {
        let reg = &REGISTRY_V2;
        let cards: Vec<u32> = (0..30).map(|i| 332001 + (i % 10)).collect();
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            19,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
        game.state.players[1].dice = DicePoolV2::EMPTY;
        game.state.players[1].dice.add(DiceKind::OmniOrAligned, 8);

        let device = Device::default();
        let net = crate::model::RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1)
            .init(&device);
        let cfg = BeliefSearchConfig {
            num_worlds: 4,
            sims_per_world: 8,
            max_considered_actions: 4,
            ..BeliefSearchConfig::default()
        };
        let dec = belief_puct_search_detailed(reg, &game, &net, &device, cfg, 23, None);
        assert_eq!(
            dec.stats.opp_unseen_appended, 0,
            "persistent K-particle search on Action root must have 0 opp_unseen_appended"
        );
        assert_eq!(dec.stats.opp_unseen_visits, 0);
        assert_eq!(dec.stats.opp_unseen_picks, 0);
    }

    #[test]
    fn opp_oracle_leaf_runs_without_nan_and_matches_api() {
        let reg = &REGISTRY_V2;
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            303,
        )
        .expect("valid test game");
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
        game.state.players[1].dice = DicePoolV2::EMPTY;
        game.state.players[1].dice.add(DiceKind::OmniOrAligned, 8);

        let device = Device::default();
        let net = crate::model::RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1)
            .init(&device);
        let cfg = BeliefSearchConfig {
            num_worlds: 4,
            sims_per_world: 8,
            max_considered_actions: 4,
            use_opp_oracle_leaf: true,
            ood_tail_threshold: -14.0,
            ..BeliefSearchConfig::default()
        };
        let dec = belief_puct_search_detailed(reg, &game, &net, &device, cfg, 31, None);
        assert!(dec.action_idx < ACTION_SPACE_SIZE);
        assert!(dec.root_v_pub.is_finite());
        assert!(dec.best_q.is_finite());
        assert!(dec.sims_used > 0);
        for c in &dec.top_candidates[..dec.top_len] {
            assert!(c.q.is_finite() && c.prior.is_finite());
        }
    }
}
