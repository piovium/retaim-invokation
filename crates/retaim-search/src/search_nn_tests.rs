// SPDX-License-Identifier: AGPL-3.0-or-later

use std::collections::HashSet;

use retaim_core::v2::generated::registry::REGISTRY_V2;
use retaim_core::v2::state::GameConfigV2;

use super::*;

/// Perspective-symmetric mock evaluator enforcing `V(opp) == -V(me)` by construction.
/// `score_side(obs, tok, eq, is_me_view)` returns the absolute board score for the viewer
/// (`is_me_view = true`) vs opponent (`is_me_view = false`), so leaf value is always
/// `(score(me) - score(opp)).clamp(-1.0, 1.0)`.
struct PerspectiveSymEval<F> {
    score_side: F,
}

impl<F> SearchEvaluator for PerspectiveSymEval<F>
where
    F: Fn(&[f32], &[i32], &[i32], bool) -> f32 + Sync,
{
    fn eval_root_with_belief(
        &self,
        _obs: &[f32],
        _tok: &[i32],
        _eq: &[i32],
        mask: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
        for i in 0..ACTION_SPACE_SIZE {
            out[i] = if mask[i] > 0.5 {
                -0.5
            } else {
                f32::NEG_INFINITY
            };
        }
        out[ACTION_SPACE_SIZE] = 0.0;
        out
    }

    fn eval_leaves(
        &self,
        obs: &[f32],
        tok: &[i32],
        eq: &[i32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
        for b in 0..bsz {
            let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
            for i in 0..ACTION_SPACE_SIZE {
                row[i] = if mask[b * ACTION_SPACE_SIZE + i] > 0.5 {
                    -1.0
                } else {
                    f32::NEG_INFINITY
                };
            }
            let o = &obs[b * ACTOR_OBS_DIM..(b + 1) * ACTOR_OBS_DIM];
            let t = &tok[b * NUM_ENTITY_TOKENS..(b + 1) * NUM_ENTITY_TOKENS];
            let ceq = &eq[b * CHAR_EQUIP_SLOTS..(b + 1) * CHAR_EQUIP_SLOTS];
            let my_s = (self.score_side)(o, t, ceq, true);
            let opp_s = (self.score_side)(o, t, ceq, false);
            row[ACTION_SPACE_SIZE] = (my_s - opp_s).clamp(-1.0, 1.0);
        }
        out
    }

    fn eval_leaves_with_oracle(
        &self,
        _obs: &[f32],
        _tok: &[i32],
        _eq: &[i32],
        _priv_vec: &[f32],
        _mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
    }
}

#[test]
fn sample_belief_det_synthesizes_diverse_cards_for_live_placeholders() {
    let reg = &REGISTRY_V2;
    let fallback = reg.find_entity(332004).expect("332004 exists");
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

    let opp = 1usize;
    game.state.players[opp].dice = DicePoolV2::EMPTY;
    game.state.players[opp].dice.add(DiceKind::OmniOrAligned, 8);
    game.state.players[opp].hands.clear();
    for i in 0..5 {
        game.state.players[opp].hands.push(CardInst {
            uid: retaim_core::v2::types::Uid(500 + i),
            def_idx: fallback,
            ..CardInst::default()
        });
    }
    game.state.players[opp].pile.clear();
    for i in 0..10 {
        game.state.players[opp].pile.push(CardInst {
            uid: retaim_core::v2::types::Uid(600 + i),
            def_idx: fallback,
            ..CardInst::default()
        });
    }

    let mut belief = [0.0f32; PRIVILEGED_DIM];
    belief[0] = 2.0;
    belief[32] = 3.0;
    let mut rng = MinStdRng::new(12345);
    let det = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);

    assert_eq!(det.state.players[opp].dice.total(), 8);
    let distinct: HashSet<DefIdx> = det.state.players[opp]
        .hands
        .as_slice()
        .iter()
        .chain(det.state.players[opp].pile.as_slice().iter())
        .map(|c| c.def_idx)
        .collect();
    assert!(
        distinct.len() > 1,
        "expected synthesized diverse opponent cards, got only {:?}",
        distinct
    );
}

#[test]
fn virtual_loss_apply_and_revert_balance_to_zero() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    let mut tree = SoTree::new(0, 4);
    let lp = [0.0f32; ACTION_SPACE_SIZE];
    tree.expand_node(0, 0, reg, &game.state, &lp, 0b111, 0.0);
    let path = [(0usize, 0usize), (0usize, 1usize)];
    tree.apply_virtual_loss(&path);
    assert_eq!(tree.edges[0].in_flight, 1);
    assert_eq!(tree.edges[1].in_flight, 1);
    tree.revert_virtual_loss(&path);
    assert!(tree.edges.iter().all(|e| e.in_flight == 0));
}

#[test]
fn descend_from_root_edge_guards_against_actor_mismatch() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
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
    let root_actor = game.state.current_actor().unwrap_or(0);
    let root_bits = game.legal_action_bits(reg);
    let first_act = root_bits.trailing_zeros() as usize;

    let mut tree = SoTree::new(root_actor, 4);
    let lp = [0.0f32; ACTION_SPACE_SIZE];
    tree.expand_node(0, root_actor, reg, &game.state, &lp, root_bits, 0.0);
    let root_ei = tree.find_root_edge(first_act).expect("root edge exists");

    // Advance one step to find the actual next actor, then poison child bucket with opposite actor.
    let mut probe = game;
    if let Some(a) = Action::from_index(first_act, probe.state.waiting.is_choose_active()) {
        probe.step_rl(reg, a);
    }
    advance_forced_1_action(reg, &mut probe);
    let expected_next_actor = probe.state.current_actor().unwrap_or(0);
    let wrong_actor = expected_next_actor ^ 1;
    let (rkey, _) = child_route_key(
        outcome_bucket_key(&probe.state),
        expected_next_actor,
        root_actor,
        SHARED_PARTICLE,
        0,
    );
    tree.nodes.push(SoNode::new_with_particle(wrong_actor, 0));
    let ci = tree.children.len() as i32;
    tree.children.push(SoChild {
        route_key: rkey,
        node_idx: 1,
        next_child: tree.edges[root_ei].first_child,
    });
    tree.edges[root_ei].first_child = ci;

    let mut path = Vec::new();
    let (expand_target, _det, leaf_actor, term) =
        tree.descend_from_root_edge(reg, game, root_ei, 1.5, &mut path);
    assert!(term.is_none());
    assert_eq!(leaf_actor, expected_next_actor);
    assert!(
        expand_target.is_none(),
        "must NOT expand or overwrite a child node owned by a different actor"
    );
    assert_eq!(tree.nodes[1].actor, wrong_actor);
}

#[test]
fn sample_belief_det_reseeds_rng_and_shuffles_own_pile() {
    let reg = &REGISTRY_V2;
    let cards: Vec<u32> = (0..30).map(|i| 332001 + (i % 10)).collect();
    let game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    let belief = [0.0f32; PRIVILEGED_DIM];
    let mut rng = MinStdRng::new(98765);
    let det1 = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);
    let det2 = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);

    assert_ne!(
        det1.state.rng, det2.state.rng,
        "sample_belief_determinization must reseed det.state.rng across worlds"
    );
    let orig_pile: Vec<DefIdx> = game.state.players[0]
        .pile
        .as_slice()
        .iter()
        .map(|c| c.def_idx)
        .collect();
    let det1_pile: Vec<DefIdx> = det1.state.players[0]
        .pile
        .as_slice()
        .iter()
        .map(|c| c.def_idx)
        .collect();
    assert_ne!(
        orig_pile, det1_pile,
        "sample_belief_determinization must shuffle observer's own draw pile"
    );
}

#[test]
fn so_tree_dynamically_adds_newly_legal_edges_preserving_visits() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    let mut tree = SoTree::new(0, 4);
    let lp = [0.0f32; ACTION_SPACE_SIZE];
    tree.expand_node(0, 0, reg, &game.state, &lp, 0b0011, 0.2);
    let e0 = tree.find_root_edge(0).expect("edge 0 exists");
    tree.edges[e0].visits = 7;
    tree.edges[e0].value_sum = 3.5;

    // Expand with newly legal action bit 2
    tree.expand_node(0, 0, reg, &game.state, &lp, 0b0111, 0.2);
    let e0_after = tree.find_root_edge(0).expect("edge 0 still exists");
    let e2 = tree.find_root_edge(2).expect("edge 2 dynamically added");
    assert_eq!(e0_after, e0);
    assert_eq!(tree.edges[e0_after].visits, 7);
    assert_eq!(tree.edges[e2].visits, 0);
    assert!(tree.has_edge_key(0, SemanticMoveKey::from_state_action(reg, &game.state, 2)));
}

#[test]
fn sample_belief_det_synthesizes_eight_opp_dice_in_roll_phase() {
    let reg = &REGISTRY_V2;
    let cards: Vec<u32> = (0..30).map(|i| 332001 + (i % 10)).collect();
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
    let belief = [0.0f32; PRIVILEGED_DIM];
    let mut rng = MinStdRng::new(54321);

    game.state.phase = PhaseKind::Roll;
    game.state.waiting = WaitingV2::RerollDice {
        who: 0,
        remaining: 1,
    };
    game.state.players[1].dice = DicePoolV2::EMPTY;
    let det_roll = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);
    assert_eq!(det_roll.state.players[1].dice.total(), 8);

    // Stale leftover opponent die (1) during Roll+RerollDice must still sample 8 dice.
    game.state.players[1].dice = DicePoolV2::EMPTY;
    game.state.players[1].dice.add(DiceKind::Pyro, 1);
    let det_stale = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);
    assert_eq!(det_stale.state.players[1].dice.total(), 8);

    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[1].dice = DicePoolV2::EMPTY;
    let det_action = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);
    assert_eq!(det_action.state.players[1].dice.total(), 0);
}

#[test]
fn halving_score_does_not_veto_higher_q_under_collapsed_prior() {
    // room162 rpc 88: q=-0.527 must beat q=-0.543 even with collapsed prior rel_lp = -18.0
    let better_162 = halving_score(-18.0, -0.527, 2000, 2000);
    let worse_162 = halving_score(0.0, -0.543, 2000, 2000);
    assert!(
        better_162 > worse_162,
        "room162 rpc 88 regression: {better_162} <= {worse_162}"
    );

    // room8858 rpc 28: q=-0.563 must beat q=-0.625 even with collapsed prior rel_lp = -18.0
    let better_8858 = halving_score(-18.0, -0.563, 2000, 2000);
    let worse_8858 = halving_score(0.0, -0.625, 2000, 2000);
    assert!(
        better_8858 > worse_8858,
        "room8858 rpc 28 regression: {better_8858} <= {worse_8858}"
    );
}

#[test]
fn stochastic_root_preserves_prior_floor_against_mc_noise() {
    // room4083 rpc 1: tiny-prior mulligan (rel_lp=-12.5) with +0.0008 MC noise must NOT beat top prior
    let noise_pick = halving_score_with_phase(-12.5, -12.5, 0.5495, 898, 898, true, 0.022);
    let top_prior_pick = halving_score_with_phase(0.0, 0.0, 0.5487, 898, 898, true, 0.022);
    assert!(
        top_prior_pick > noise_pick,
        "stochastic mulligan noise regression: {top_prior_pick} <= {noise_pick}"
    );

    // A genuine +0.08 Q advantage CAN still override a mildly lower prior (rel_lp=-1.5)
    let strong_alt = halving_score_with_phase(-1.5, -1.5, 0.62, 898, 898, true, 0.022);
    let weaker_top = halving_score_with_phase(0.0, 0.0, 0.54, 898, 898, true, 0.022);
    assert!(
        strong_alt > weaker_top,
        "expected genuine +0.08 Q edge to beat mildly lower prior: {strong_alt} <= {weaker_top}"
    );

    // room5242 rpc 8: extreme-OOD 6-dice DeclareEnd (rel_lp=-48.8, prior=6.26e-22) must be
    // penalized enough not to beat a reasonable alternative at Q=-0.071 with rel_lp=-18.
    let ood_end = halving_score_with_phase(-48.8, -48.8, 0.048, 3949, 3949, false, 0.0);
    let normal_alt = halving_score_with_phase(-18.0, -18.0, -0.071, 3949, 3949, false, 0.0);
    assert!(
        normal_alt > ood_end,
        "extreme OOD tail regression: normal_alt={normal_alt} <= ood_end={ood_end}"
    );

    // Even after top-prior elimination shifts surviving rel_lp to (-30.8, 0.0), anchoring
    // ood_tail to pre-halving root_max_lp (-48.8, -18.0) keeps normal_alt ahead of ood_end.
    let ood_after_elim = halving_score_with_phase(-30.8, -48.8, 0.048, 3949, 3949, false, 0.0);
    let alt_after_elim = halving_score_with_phase(0.0, -18.0, -0.071, 3949, 3949, false, 0.0);
    assert!(
        alt_after_elim > ood_after_elim,
        "OOD tail must stay anchored to pre-halving root_max_lp: {alt_after_elim} <= {ood_after_elim}"
    );
}

#[test]
fn descend_lazily_appends_unseen_edges_instead_of_aborting_depth1() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        7,
    )
    .expect("valid test game");
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);

    let root_bits = game.legal_action_bits(reg);
    let first_act = root_bits.trailing_zeros() as usize;
    let mut probe = game;
    if let Some(a) = Action::from_index(first_act, false) {
        probe.step_rl(reg, a);
    }
    advance_forced_1_action(reg, &mut probe);
    let child_actor = probe.state.current_actor().unwrap_or(0);

    let mut tree = SoTree::new(0, 8);
    let lp = [0.0f32; ACTION_SPACE_SIZE];
    tree.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
    let root_ei = tree.find_root_edge(first_act).expect("root edge exists");

    // Pre-expand child node 1 with one tiny-prior existing edge so all other legal actions
    // are unseen and we also verify `unseen_prior` stays bounded by existing legal avg prior.
    let child_bits = probe.legal_action_bits(reg);
    let child_is_opp = child_actor != 0;
    let mut child_reps = [(SemanticMoveKey(0), 0u8); ACTION_SPACE_SIZE];
    let n_child_reps =
        build_legal_semantic_reps(reg, &probe.state, child_bits, child_is_opp, &mut child_reps);
    assert!(n_child_reps >= 2, "need at least 2 legal moves at child");
    let existing_key = child_reps[0].0;
    let existing_act = child_reps[0].1;
    let existing_ei = tree.edges.len() as i32;
    tree.edges.push(SoEdge {
        key: existing_key,
        action_idx: existing_act,
        sub_target: 0,
        prior: 0.002,
        prior_count: 1,
        visits: 0,
        in_flight: 0,
        avail_count: 0,
        value_sum: 0.0,
        first_child: -1,
        next_edge: -1,
    });
    let (rkey, child_pid) = child_route_key(
        outcome_bucket_key(&probe.state),
        child_actor,
        0,
        SHARED_PARTICLE,
        0,
    );
    tree.nodes.push(SoNode {
        actor: child_actor,
        particle_id: child_pid,
        expanded: true,
        in_flight_expand: false,
        is_action_prompt: false,
        round: 0,
        eval_value: 0.0,
        first_edge: existing_ei,
        pub_infoset_hash: 0,
    });
    let ci = tree.children.len() as i32;
    tree.children.push(SoChild {
        route_key: rkey,
        node_idx: 1,
        next_child: tree.edges[root_ei].first_child,
    });
    tree.edges[root_ei].first_child = ci;
    let first_edge = existing_ei;
    assert!(first_edge >= 0);

    let mut path = Vec::new();
    let (expand_target, _det, _leaf_actor, _term) =
        tree.descend_from_root_edge(reg, game, root_ei, 1.5, &mut path);
    assert!(
        tree.nodes[1].first_edge != existing_ei,
        "expected unseen legal edges to be lazily appended on child node 1"
    );
    // Post-`v5.1`: unseen opponent-node edges cap at `<= 0.04` (tuning `<= 0.005`) to prevent
    // PUCT exploration blowup while avoiding World-0 starvation; own nodes remain `<= avg (0.002)`.
    let mut cur_e = tree.nodes[1].first_edge;
    while cur_e >= 0 {
        let e = &tree.edges[cur_e as usize];
        if e.action_idx != existing_act {
            if child_actor != 0 {
                let cap = if is_opp_tune_bucket(e.key)
                    || (IDX_TUNE_BASE..IDX_DECLARE_END).contains(&(e.action_idx as usize))
                {
                    0.005
                } else {
                    0.04
                };
                assert!(
                    e.prior > 0.0 && e.prior <= cap + 1e-6,
                    "opp unseen prior {} outside (0, {cap}]",
                    e.prior
                );
            } else {
                assert!(
                    e.prior <= 0.002 + 1e-6,
                    "own unseen prior {} exceeded existing avg 0.002",
                    e.prior
                );
            }
        }
        cur_e = e.next_edge;
    }
    assert!(
        path.len() >= 2,
        "expected descent to step through child node 1 instead of aborting at depth 1 (got path len {})",
        path.len()
    );
    assert_ne!(expand_target, Some(1));
}

#[test]
fn sample_belief_det_synthesizes_unattached_placeholders_when_hand_has_attachment() {
    use retaim_core::v2::state::AttachmentInst;
    use retaim_core::v2::types::Uid;

    let reg = &REGISTRY_V2;
    let fallback = reg.find_entity(332004).expect("332004 exists");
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

    let opp = 1usize;
    game.state.players[opp].hands.clear();
    for i in 0..5 {
        game.state.players[opp].hands.push(CardInst {
            uid: Uid(500 + i),
            def_idx: fallback,
            ..CardInst::default()
        });
    }
    game.state.players[opp].pile.clear();
    for i in 0..10 {
        game.state.players[opp].pile.push(CardInst {
            uid: Uid(600 + i),
            def_idx: fallback,
            ..CardInst::default()
        });
    }
    // Attach a status to hand card UID 500 so opp.attachments is non-empty.
    game.state.players[opp].attachments.push(AttachmentInst {
        uid: Uid(900),
        def_idx: reg.common_defs.conductive,
        host_uid: Uid(500),
        ..AttachmentInst::default()
    });

    let mut belief = [0.0f32; PRIVILEGED_DIM];
    belief[32] = 2.0;
    let mut rng = MinStdRng::new(777);
    let det = sample_belief_determinization(reg, &game, 0, &belief, &mut rng);

    // Attached card UID 500 must stay pinned in slot 0 with attachment intact, while its
    // def_idx is synthesized across determinizations instead of frozen to `fallback` (332004).
    assert_eq!(det.state.players[opp].hands.as_slice()[0].uid, Uid(500));
    assert_eq!(det.state.players[opp].attachments.len(), 1);
    assert_eq!(
        det.state.players[opp].attachments.as_slice()[0].host_uid,
        Uid(500)
    );
    let mut slot0_defs: HashSet<DefIdx> = HashSet::new();
    for s in 1..12u32 {
        let mut r2 = MinStdRng::new(777 + s * 31);
        let d2 = sample_belief_determinization(reg, &game, 0, &belief, &mut r2);
        assert_eq!(d2.state.players[opp].hands.as_slice()[0].uid, Uid(500));
        slot0_defs.insert(d2.state.players[opp].hands.as_slice()[0].def_idx);
    }
    assert!(
        slot0_defs.len() > 1,
        "expected attached placeholder slot 0 to be synthesized (not pinned to 332004), got {:?}",
        slot0_defs
    );
    // All opponent hand+pile slots must be synthesized into diverse cards.
    let all_defs: HashSet<DefIdx> = det.state.players[opp]
        .hands
        .as_slice()
        .iter()
        .chain(det.state.players[opp].pile.as_slice().iter())
        .map(|c| c.def_idx)
        .collect();
    assert!(
        all_defs.len() > 1,
        "expected opponent placeholders to be synthesized even when one card has attachment, got {:?}",
        all_defs
    );
}

#[test]
fn reroll_dedup_collapses_equivalent_presets_and_sums_priors() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1601, 1602, 1603],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    game.state.phase = PhaseKind::Roll;
    game.state.waiting = WaitingV2::RerollDice {
        who: 0,
        remaining: 1,
    };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::Geo, 6);
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 2);

    let mut root_lp = [-10.0f32; ACTION_SPACE_SIZE];
    root_lp[IDX_REROLL_BASE] = -1.0; // keep all
    root_lp[IDX_REROLL_BASE + 1] = -2.0; // keep active (Geo) -> identical keep pool (none rerolled)
    root_lp[IDX_REROLL_BASE + 2] = -3.0; // keep team (Geo) -> identical keep pool
    let mut bits = 0u128;
    bits |= (1u128 << IDX_REROLL_BASE)
        | (1u128 << (IDX_REROLL_BASE + 1))
        | (1u128 << (IDX_REROLL_BASE + 2));

    let mut tree = SoTree::new(0, 4);
    tree.expand_node(0, 0, reg, &game.state, &root_lp, bits, 0.0);
    let p_before: f32 = (IDX_REROLL_BASE..=IDX_REROLL_BASE + 2)
        .map(|a| tree.edges[tree.find_root_edge(a).unwrap()].prior)
        .sum();

    let mut candidates = vec![
        (
            IDX_REROLL_BASE,
            tree.find_root_edge(IDX_REROLL_BASE).unwrap(),
        ),
        (
            IDX_REROLL_BASE + 1,
            tree.find_root_edge(IDX_REROLL_BASE + 1).unwrap(),
        ),
        (
            IDX_REROLL_BASE + 2,
            tree.find_root_edge(IDX_REROLL_BASE + 2).unwrap(),
        ),
    ];
    dedup_reroll_candidates(reg, &game, 0, &mut root_lp, &mut tree, &mut candidates);
    assert_eq!(candidates.len(), 1);
    let (kept_a, kept_ei) = candidates[0];
    assert_eq!(kept_a, IDX_REROLL_BASE);
    assert!((tree.edges[kept_ei].prior - p_before).abs() < 1e-5);
    assert!(root_lp[kept_a] > -1.0);
    for dropped_a in [IDX_REROLL_BASE + 1, IDX_REROLL_BASE + 2] {
        let dropped_ei = tree.find_root_edge(dropped_a).unwrap();
        assert_eq!(tree.edges[dropped_ei].prior, 0.0);
        assert!(root_lp[dropped_a].is_infinite() && root_lp[dropped_a].is_sign_negative());
    }
}

#[test]
fn semantic_move_key_invariant_to_hand_shift_and_sums_duplicate_priors() {
    use retaim_core::v2::state::AttachmentInst;

    let reg = &REGISTRY_V2;
    let strategize = reg.find_entity(332004).expect("332004 exists");
    let paimon = reg.find_entity(322001).expect("322001 exists");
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
    game.state.players[0].hands.clear();
    game.state.players[0].attachments.clear();
    game.state.players[0].hands.push(CardInst {
        uid: Uid(10),
        def_idx: strategize,
        ..CardInst::default()
    });
    game.state.players[0].hands.push(CardInst {
        uid: Uid(11),
        def_idx: paimon,
        ..CardInst::default()
    });
    game.state.players[0].hands.push(CardInst {
        uid: Uid(12),
        def_idx: strategize,
        ..CardInst::default()
    });

    let k0 = SemanticMoveKey::from_state_action(reg, &game.state, IDX_PLAY_BASE);
    let k2 = SemanticMoveKey::from_state_action(
        reg,
        &game.state,
        IDX_PLAY_BASE + 2 * PLAY_TARGETS_PER_CARD,
    );
    assert_eq!(
        k0, k2,
        "identical unattached hand cards must share SemanticMoveKey"
    );

    let mut lp = [-10.0f32; ACTION_SPACE_SIZE];
    lp[IDX_PLAY_BASE] = -1.0;
    lp[IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD] = -2.0;
    lp[IDX_PLAY_BASE + 2 * PLAY_TARGETS_PER_CARD] = -1.0;
    let bits = (1u128 << IDX_PLAY_BASE)
        | (1u128 << (IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD))
        | (1u128 << (IDX_PLAY_BASE + 2 * PLAY_TARGETS_PER_CARD));
    let mut tree = SoTree::new(0, 4);
    tree.expand_node(0, 0, reg, &game.state, &lp, bits, 0.0);

    let e_strat = tree
        .find_root_edge(IDX_PLAY_BASE)
        .expect("collapsed edge keeps lowest legal action_idx");
    assert!(
        tree.find_root_edge(IDX_PLAY_BASE + 2 * PLAY_TARGETS_PER_CARD)
            .is_none(),
        "duplicate unattached copy must merge into one semantic edge"
    );
    let e_paimon = tree
        .find_root_edge(IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD)
        .expect("distinct card keeps its own edge");
    assert!(
        (tree.edges[e_strat].prior + tree.edges[e_paimon].prior - 1.0).abs() < 1e-5,
        "priors must sum to 1.0"
    );
    assert!(
        tree.edges[e_strat].prior > 0.80,
        "duplicate unattached priors must sum together, got {}",
        tree.edges[e_strat].prior
    );

    // Shifting `Strategize` to hand slot 1 yields the exact same SemanticMoveKey.
    let mut shifted = game;
    shifted.state.players[0].hands.clear();
    shifted.state.players[0].hands.push(CardInst {
        uid: Uid(11),
        def_idx: paimon,
        ..CardInst::default()
    });
    shifted.state.players[0].hands.push(CardInst {
        uid: Uid(12),
        def_idx: strategize,
        ..CardInst::default()
    });
    let k_shifted = SemanticMoveKey::from_state_action(
        reg,
        &shifted.state,
        IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD,
    );
    assert_eq!(k_shifted, k0);

    // Attaching CostReduction to slot 0 copy separates its SemanticMoveKey from unattached slot 2.
    game.state.players[0].attachments.push(AttachmentInst {
        uid: Uid(99),
        host_uid: Uid(10),
        def_idx: reg.common_defs.cost_reduction,
        layer: 1,
        ..AttachmentInst::default()
    });
    let k0_att = SemanticMoveKey::from_state_action(reg, &game.state, IDX_PLAY_BASE);
    assert_ne!(k0_att, k2);
}

#[test]
fn blind_det_zero_leak_legend_cap_and_deck_legality() {
    let reg = &REGISTRY_V2;
    let liben = reg.find_entity(322008).expect("322008 exists");
    let secret_cards = [322008u32; 30];
    let own_cards = [332004u32; 30];
    // Opponent: Ganyu (Cryo Bow), Kaeya (Cryo Sword), Sucrose (Anemo Catalyst)
    let mut game = GameV2::new_game(
        reg,
        [1301, 1202, 1303],
        &own_cards,
        [1101, 1103, 1501],
        &secret_cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    let opp = 1usize;
    game.state.players[opp].hands.clear();
    for i in 0..5 {
        game.state.players[opp].hands.push(CardInst {
            uid: Uid(500 + i),
            def_idx: liben,
            ..CardInst::default()
        });
    }
    game.state.players[opp].pile.clear();
    for i in 0..10 {
        game.state.players[opp].pile.push(CardInst {
            uid: Uid(600 + i),
            def_idx: liben,
            ..CardInst::default()
        });
    }

    // Case 1: no Legend seen -> <= 1 Legend total, strict Resonance/Weapon/Talent legality, zero leak.
    let pool_open = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
    let belief = [0.0f32; PRIVILEGED_DIM];
    let mut rng = MinStdRng::new(2026);
    let mut saw_non_liben = false;
    for _ in 0..16 {
        let det = sample_belief_determinization_with_pool(
            reg,
            &game,
            0,
            &belief,
            Some(&pool_open),
            true,
            &mut rng,
        );
        let mut counts: HashMap<DefIdx, u8> = HashMap::new();
        let mut legend_cnt = 0usize;
        for c in det.state.players[opp]
            .hands
            .as_slice()
            .iter()
            .chain(det.state.players[opp].pile.as_slice())
        {
            if c.def_idx != liben {
                saw_non_liben = true;
            }
            let ed = &reg.entities[usize::from(c.def_idx)];
            assert!(is_obtainable_action_card(ed));
            if let Some(req_char) = talent_required_char_id(ed) {
                assert!(
                    [1101, 1103, 1501].contains(&req_char),
                    "illegal talent {} leaked",
                    ed.official_id
                );
            }
            if let Some(re) = card_required_element(ed.official_id) {
                assert_eq!(
                    re,
                    retaim_core::types::DiceType::Cryo,
                    "illegal elemental resonance {} leaked",
                    ed.official_id
                );
            }
            if let Some((rt, _)) = card_required_char_tag(ed.official_id) {
                assert_eq!(
                    rt,
                    tag_bit::MONDSTADT,
                    "illegal faction resonance {}",
                    ed.official_id
                );
            }
            if (ed.tags & tag_bit::WEAPON) != 0 {
                assert_eq!(
                    ed.tags & (tag_bit::CLAYMORE | tag_bit::POLE),
                    0,
                    "unusable weapon {} sampled",
                    ed.official_id
                );
            }
            if (ed.tags & tag_bit::LEGEND) != 0 {
                legend_cnt += 1;
            }
            let cnt = counts.entry(c.def_idx).or_insert(0);
            *cnt += 1;
            assert!(
                usize::from(*cnt) <= card_max_copies(ed),
                "card {} exceeded copy limit",
                ed.official_id
            );
        }
        assert!(
            legend_cnt <= 1,
            "expected <= 1 Arcane Legend, got {legend_cnt}"
        );
        assert!(
            !det.state.players[opp]
                .initial_pile_defs
                .as_slice()
                .iter()
                .all(|&d| d == liben),
            "opponent secret initial_pile_defs must be overwritten under blind_opp_deck"
        );
    }
    assert!(
        saw_non_liben,
        "blind determinization must NOT peek at secret all-Liben hand/pile"
    );

    // Case 2: Arcane Legend already seen in evidence + budget cap -> 0 Legends sampled, extra slots flagged not_initial.
    let ev = OppDeckEvidence {
        seen_initial_counts: vec![(330001, 1), (332004, 2)],
        hidden_initial_removed: 25, // unseen_budget = 30 - 28 = 2
        known_hand_slots: Vec::new(),
        ..OppDeckEvidence::default()
    };
    let pool_ev = OppLegalCardPool::build(reg, &game, 0, Some(&ev), 0.0);
    assert_eq!(pool_ev.unseen_budget, 2);
    assert!(pool_ev.legend_already_seen);
    let det_ev = sample_belief_determinization_with_pool(
        reg,
        &game,
        0,
        &belief,
        Some(&pool_ev),
        true,
        &mut rng,
    );
    let mut initial_slots = 0usize;
    let mut legend_cnt = 0usize;
    for c in det_ev.state.players[opp]
        .hands
        .as_slice()
        .iter()
        .chain(det_ev.state.players[opp].pile.as_slice())
    {
        if !c.not_initial {
            initial_slots += 1;
        }
        let ed = &reg.entities[usize::from(c.def_idx)];
        if (ed.tags & tag_bit::LEGEND) != 0 {
            legend_cnt += 1;
        }
    }
    assert_eq!(legend_cnt, 0, "0 Legends may be sampled once one is seen");
    assert_eq!(
        initial_slots, 2,
        "unseen_budget must cap initial slots to 2"
    );
}

#[test]
fn lethal_dfs_handles_switch_skill_declare_end_and_choose_active_forall() {
    use retaim_core::v2::state::SummonInst;
    use retaim_core::v2::types::EntryStatusKind;

    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];

    // A. Switch -> Skill lethal (active char Ganyu has 0 Pyro/Cryo? Give Ganyu dead? No:
    //    put Barbara (1201, 1 dmg normal) active with 0 Energy, Diluc (1301, 3 Pyro dmg skill)
    //    standby, 4 Pyro dice, opp 1 alive char at 3 HP -> Switch to Diluc -> Elemental Skill!)
    let mut g_switch = GameV2::new_game(
        reg,
        [1201, 1301, 1101],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    g_switch.state.phase = PhaseKind::Action;
    g_switch.state.waiting = WaitingV2::Action { who: 0 };
    g_switch.state.players[0].active_char_uid = g_switch.state.players[0].characters[0].uid;
    g_switch.state.players[0].hands.clear();
    g_switch.state.players[0].dice = DicePoolV2::EMPTY;
    g_switch.state.players[0].dice.add(DiceKind::Pyro, 4);
    g_switch.state.players[1].declared_end = true;
    g_switch.state.players[1].active_char_uid = g_switch.state.players[1].characters[0].uid;
    g_switch.state.players[1].characters[0].hp = 3;
    g_switch.state.players[1].characters[1].hp = 0;
    g_switch.state.players[1].characters[1].alive = false;
    g_switch.state.players[1].characters[2].hp = 0;
    g_switch.state.players[1].characters[2].alive = false;
    let bits_sw = g_switch.legal_action_bits(reg);
    let sw_kill = iterative_deepening_lethal_dfs(reg, &g_switch, 0, bits_sw, None);
    assert_eq!(
        sw_kill,
        Some(IDX_SWITCH_BASE + 1),
        "expected DFS to find Switch to Diluc (slot 1) -> Elemental Skill lethal"
    );

    // B. DeclareEnd end-phase summon kill when opp.declared_end == true (Oz 114011 deals 1 Electro dmg).
    let oz_def = reg.find_entity(114011).expect("Oz 114011 exists");
    let mut g_end = GameV2::new_game(
        reg,
        [1401, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    g_end.state.phase = PhaseKind::Action;
    g_end.state.waiting = WaitingV2::Action { who: 0 };
    g_end.state.players[0].active_char_uid = g_end.state.players[0].characters[0].uid;
    g_end.state.players[0].hands.clear();
    g_end.state.players[0].dice = DicePoolV2::EMPTY;
    g_end.state.players[0].summons.push(SummonInst {
        uid: Uid(800),
        def_idx: oz_def,
        entry_status: EntryStatusKind::Settled,
        // var_configs for Oz (114011): vars[0] = element (4 = Electro), vars[1] = usage (1)
        vars: [4, 1, 0, 0],
    });
    g_end.state.players[1].active_char_uid = g_end.state.players[1].characters[0].uid;
    g_end.state.players[1].characters[0].hp = 1;
    g_end.state.players[1].characters[1].hp = 0;
    g_end.state.players[1].characters[1].alive = false;
    g_end.state.players[1].characters[2].hp = 0;
    g_end.state.players[1].characters[2].alive = false;
    g_end.state.players[1].declared_end = false;
    g_end.state.players[0].listen_dirty = true;
    retaim_core::v2::primitives::ensure_listen_masks(reg, &mut g_end.state);
    assert_eq!(
        iterative_deepening_lethal_dfs(reg, &g_end, 0, g_end.legal_action_bits(reg), None),
        None,
        "must NOT return DeclareEnd lethal while opp.declared_end == false"
    );
    g_end.state.players[1].declared_end = true;
    g_end.state.first_end_player = 1;
    assert_eq!(
        iterative_deepening_lethal_dfs(reg, &g_end, 0, g_end.legal_action_bits(reg), None),
        Some(IDX_DECLARE_END),
        "expected DFS to find DeclareEnd end-phase Oz summon kill when opp.declared_end == true"
    );

    // C. 2-char & 3-char ChooseActive universal quantification (∀):
    //    Diluc (1301, strictly single-target with 0 energy) active; opp declared_end = true.
    let mut g_forall = GameV2::new_game(
        reg,
        [1301, 1201, 1101],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    g_forall.state.phase = PhaseKind::Action;
    g_forall.state.waiting = WaitingV2::Action { who: 0 };
    g_forall.state.players[0].active_char_uid = g_forall.state.players[0].characters[0].uid;
    g_forall.state.players[0].characters[0].energy = 0;
    g_forall.state.players[0].hands.clear();
    g_forall.state.players[0].dice = DicePoolV2::EMPTY;
    g_forall.state.players[0].dice.add(DiceKind::Pyro, 6);
    g_forall.state.players[1].declared_end = true;
    g_forall.state.players[1].active_char_uid = g_forall.state.players[1].characters[0].uid;
    g_forall.state.players[1].characters[0].hp = 1;
    g_forall.state.players[1].characters[1].hp = 1;
    g_forall.state.players[1].characters[2].hp = 1;
    // With 3 alive single-target 1-HP chars and only 6 Pyro dice (2 actions), NOT forced lethal:
    assert_eq!(
        iterative_deepening_lethal_dfs(reg, &g_forall, 0, g_forall.legal_action_bits(reg), None),
        None,
        "3 alive 1-HP chars with only 2 single-target actions must NOT prove forced lethal"
    );
    // With 2 alive chars (active 1 HP, standby 10 HP), NOT forced lethal:
    g_forall.state.players[1].characters[2].hp = 0;
    g_forall.state.players[1].characters[2].alive = false;
    g_forall.state.players[1].characters[1].hp = 10;
    assert_eq!(
        iterative_deepening_lethal_dfs(reg, &g_forall, 0, g_forall.legal_action_bits(reg), None),
        None,
        "surviving 10-HP standby must defeat ∀ ChooseActive lethal proof"
    );
    // With 9 Pyro dice and 3 alive 1-HP chars: ∀ opponent standby choices, Diluc wipes all 3!
    g_forall.state.players[0].dice = DicePoolV2::EMPTY;
    g_forall.state.players[0].dice.add(DiceKind::Pyro, 9);
    g_forall.state.players[1].characters[1].hp = 1;
    g_forall.state.players[1].characters[2].hp = 1;
    g_forall.state.players[1].characters[2].alive = true;
    let forall_kill =
        iterative_deepening_lethal_dfs(reg, &g_forall, 0, g_forall.legal_action_bits(reg), None);
    assert!(
        forall_kill.is_some_and(|a| (IDX_SKILL_BASE..IDX_PLAY_BASE).contains(&a)),
        "expected ∀ ChooseActive forced lethal skill across 3 1-HP chars, got {forall_kill:?}"
    );
}

#[test]
fn init_active_prior_floor_blocks_r0_noise_but_allows_real_counter_start() {
    // `p = 2e-6` vs top-prior `p ≈ 1.0` -> `rel_lp ≈ -13.1`, clamped to `-4.0`.
    // With `prior_floor = 0.010` (InitActives), penalty is `-0.040 Q`:
    // - Blocks R0 dice-noise blunder (`+0.030 Q`).
    let top_init = halving_score_with_phase(0.0, 0.0, 0.100, 128, 128, false, 0.010);
    let noise_init = halving_score_with_phase(-13.1, -13.1, 0.130, 128, 128, false, 0.010);
    assert!(
        top_init > noise_init,
        "InitActives prior_floor=0.010 must block +0.030 Q noise override ({top_init} vs {noise_init})"
    );

    // - Still allows a genuine matchup counter-start (`+0.055 Q`).
    let counter_init = halving_score_with_phase(-13.1, -13.1, 0.155, 128, 128, false, 0.010);
    assert!(
        counter_init > top_init,
        "InitActives prior_floor=0.010 must still allow +0.055 Q counter-start ({counter_init} vs {top_init})"
    );

    // With `prior_floor = 0.0` (mid-combat `ChooseActive { is_init: false }`), `+0.030 Q` wins.
    let top_mid = halving_score_with_phase(0.0, 0.0, 0.100, 128, 128, false, 0.0);
    let mid_override = halving_score_with_phase(-13.1, -13.1, 0.130, 128, 128, false, 0.0);
    assert!(
        mid_override > top_mid,
        "mid-combat ChooseActive (prior_floor=0.0) must keep allowing +0.030 Q ({mid_override} vs {top_mid})"
    );
}

#[test]
fn blind_det_pins_public_and_generated_opp_hand_slots() {
    let reg = &REGISTRY_V2;
    let lumi = reg.find_entity(116143).expect("Lumi token card 116143");
    let friendly = reg.find_entity(116146).expect("FriendlyCompanion 116146");
    let fierce = reg.find_entity(116147).expect("FierceCompanion 116147");
    let silver = reg.find_entity(116149).expect("SilverCapybara 116149");

    // Verify AOT-compiled registry tables directly (zero hardcoded card IDs in runtime!).
    assert_eq!(reg.generated_hand_cards_for(16142, 0), &[lumi]);
    assert_eq!(reg.generated_hand_cards_for(16143, 0), &[lumi]);
    assert_eq!(
        reg.generated_hand_cards_for(0, 216141),
        &[friendly, fierce, silver]
    );
    let aedon = reg.find_entity(116121).expect("Aedon token card 116121");
    assert_eq!(reg.generated_hand_cards_for(16122, 0), &[aedon]);
    assert_eq!(reg.generated_hand_cards_for(0, 216121), &[aedon]);

    let cards = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1102, 1202, 1302],
        &cards,
        GameConfigV2::default(),
        2026,
    )
    .expect("new_game");
    let opp = 1usize;
    let fallback = reg.find_entity(332004).unwrap();
    while game.state.players[opp].hands.len() < 4 {
        let uid = game.state.alloc_uid();
        game.state.players[opp].hands.push(CardInst {
            uid,
            def_idx: fallback,
            ..CardInst::default()
        });
    }
    let orig_uid0 = game.state.players[opp].hands.as_slice()[0].uid;
    let orig_uid1 = game.state.players[opp].hands.as_slice()[1].uid;

    let ev = OppDeckEvidence {
        seen_initial_counts: Vec::new(),
        hidden_initial_removed: 0,
        known_hand_slots: vec![
            (0, vec![116143], true),
            (1, vec![116146, 116147, 116149], true),
        ],
        ..OppDeckEvidence::default()
    };
    let pool = OppLegalCardPool::build(reg, &game, 0, Some(&ev), 0.0);
    let belief = [0.0f32; PRIVILEGED_DIM];
    let mut rng = MinStdRng::new(987654);
    let mut seen_slot1 = [false; 3];
    for _ in 0..48 {
        let det = sample_belief_determinization_with_pool(
            reg,
            &game,
            0,
            &belief,
            Some(&pool),
            true,
            &mut rng,
        );
        let h = det.state.players[opp].hands.as_slice();
        assert_eq!(h[0].uid, orig_uid0);
        assert_eq!(h[1].uid, orig_uid1);
        assert_eq!(h[0].def_idx, lumi);
        assert!(h[0].not_initial);
        assert!(h[1].not_initial);
        if h[1].def_idx == friendly {
            seen_slot1[0] = true;
        } else if h[1].def_idx == fierce {
            seen_slot1[1] = true;
        } else if h[1].def_idx == silver {
            seen_slot1[2] = true;
        } else {
            panic!("slot 1 sampled unexpected def_idx {}", h[1].def_idx);
        }
        let init_defs = det.state.players[opp].initial_pile_defs.as_slice();
        assert!(!init_defs.contains(&lumi));
        assert!(!init_defs.contains(&friendly));
        assert!(!init_defs.contains(&fierce));
        assert!(!init_defs.contains(&silver));
        // Unpinned slot 2 must remain a legal obtainable initial-deck card.
        assert!(is_obtainable_action_card(
            &reg.entities[usize::from(h[2].def_idx)]
        ));
    }
    assert_eq!(
        seen_slot1,
        [true, true, true],
        "expected slot 1 to sample all 3 AOT-compiled Linnea talent tokens"
    );
}

#[test]
fn wave_in_flight_expand_skips_duplicate_observer_node_and_clears_on_expand() {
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
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::Pyro, 4);

    let root_bits = game.legal_action_bits(reg);
    // ElementalTuning keeps the turn on observer (actor 0) deterministically.
    let tune_act = (IDX_TUNE_BASE..IDX_DECLARE_END)
        .find(|&a| (root_bits >> a) & 1 != 0)
        .expect("tuning action must be legal");

    let mut tree = SoTree::new(0, 8);
    let lp = [0.0f32; ACTION_SPACE_SIZE];
    tree.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
    let root_ei = tree.find_root_edge(tune_act).expect("tune edge exists");

    let mut path = Vec::new();
    let mut stats = SearchStats::default();
    let first = tree
        .descend_from_root_edge_inner(
            reg, &mut game, root_ei, 0, 1.5, &mut path, true, false, false, 0, false, 0.0, false,
            &mut stats,
        )
        .expect("first descent creates child and succeeds");
    let child_idx = first.0.expect("must return unexpanded child node");
    assert_eq!(first.1, 0, "tuning keeps turn on observer 0");
    assert!(tree.nodes[child_idx].in_flight_expand);
    assert_eq!(tree.edges[root_ei].avail_count, 1);

    // Second descent in the same wave hits the in-flight observer child and is skipped
    // without bumping `avail_count`.
    let mut game_dup = game;
    let second = tree.descend_from_root_edge_inner(
        reg,
        &mut game_dup,
        root_ei,
        0,
        1.5,
        &mut path,
        true,
        false,
        false,
        0,
        false,
        0.0,
        false,
        &mut stats,
    );
    assert!(
        second.is_none(),
        "duplicate in-flight observer node must be skipped"
    );
    assert_eq!(tree.edges[root_ei].avail_count, 1);

    // Expanding clears `in_flight_expand` so subsequent waves descend through it.
    let child_bits = game.legal_action_bits(reg);
    tree.expand_node(child_idx, 0, reg, &game.state, &lp, child_bits, 0.0);
    assert!(!tree.nodes[child_idx].in_flight_expand);
    assert!(tree.nodes[child_idx].expanded);
    let third = tree
        .descend_from_root_edge_inner(
            reg,
            &mut game_dup,
            root_ei,
            0,
            1.5,
            &mut path,
            true,
            false,
            false,
            0,
            false,
            0.0,
            false,
            &mut stats,
        )
        .expect("descent after expand must succeed");
    assert!(
        path.len() >= 2,
        "must descend past newly expanded observer child"
    );
    assert_ne!(third.0, Some(child_idx));
}

#[test]
fn opp_node_unseen_prior_clamps_to_band_and_prevents_world1_suppression() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        7,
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

    let root_bits = game.legal_action_bits(reg);
    let first_act = IDX_DECLARE_END;
    let mut probe = game;
    probe.step_rl(reg, Action::DeclareEnd);
    advance_forced_1_action(reg, &mut probe);
    let child_actor = probe.state.current_actor().unwrap_or(1);
    assert_eq!(child_actor, 1, "DeclareEnd hands turn to opponent 1");

    let child_bits = probe.legal_action_bits(reg);
    let mut child_reps = [(SemanticMoveKey(0), 0u8); ACTION_SPACE_SIZE];
    let n_reps = build_legal_semantic_reps(reg, &probe.state, child_bits, true, &mut child_reps);
    assert!(n_reps >= 2);

    // Test high existing avg (0.5) clamps down under the rare lazy-append fallback, and a
    // heavily visited existing edge is not suppressed by a 1-world unseen edge under avail_scale.
    let mut tree = SoTree::new(0, 8);
    let lp = [0.0f32; ACTION_SPACE_SIZE];
    tree.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
    let root_ei = tree
        .find_root_edge(first_act)
        .expect("DeclareEnd edge exists");
    let existing_ei = tree.edges.len() as i32;
    tree.edges.push(SoEdge {
        key: child_reps[0].0,
        action_idx: child_reps[0].1,
        sub_target: 0,
        prior: 0.5,
        prior_count: 1,
        visits: 16,
        in_flight: 0,
        avail_count: 16,
        value_sum: 0.0,
        first_child: -1,
        next_edge: -1,
    });
    let (rkey, child_pid) = child_route_key(
        outcome_bucket_key(&probe.state),
        child_actor,
        0,
        SHARED_PARTICLE,
        0,
    );
    tree.nodes.push(SoNode {
        actor: child_actor,
        particle_id: child_pid,
        expanded: true,
        in_flight_expand: false,
        is_action_prompt: false,
        round: 0,
        eval_value: 0.0,
        first_edge: existing_ei,
        pub_infoset_hash: 0,
    });
    let ci = tree.children.len() as i32;
    tree.children.push(SoChild {
        route_key: rkey,
        node_idx: 1,
        next_child: tree.edges[root_ei].first_child,
    });
    tree.edges[root_ei].first_child = ci;
    let first_edge = existing_ei;
    assert!(first_edge >= 0);

    let mut path = Vec::new();
    let _ = tree.descend_from_root_edge_with_particle(reg, game, root_ei, 0, 1.5, &mut path);
    let mut total_unseen_prior = 0.0f32;
    let mut n_unseen_edges = 0usize;
    let mut cur_e = tree.nodes[1].first_edge;
    while cur_e >= 0 {
        let e = &tree.edges[cur_e as usize];
        if e.action_idx != child_reps[0].1 {
            n_unseen_edges += 1;
            total_unseen_prior += e.prior;
            let max_cap = if is_opp_tune_bucket(e.key)
                || (IDX_TUNE_BASE..IDX_DECLARE_END).contains(&(e.action_idx as usize))
            {
                0.005 + 1e-6
            } else {
                0.04 + 1e-6
            };
            assert!(
                e.prior <= max_cap,
                "unseen opp edge prior {} exceeded cap {max_cap} (action={})",
                e.prior,
                e.action_idx
            );
        }
        cur_e = e.next_edge;
    }
    assert!(n_unseen_edges > 0);
    assert!(
        total_unseen_prior <= 0.08 + 1e-5,
        "total unseen opp prior budget {total_unseen_prior} exceeded 0.08"
    );
    assert!(path.len() >= 2);
    assert_eq!(
        path[1].1, existing_ei as usize,
        "16-visit existing opp edge must not be hijacked by 1-world unseen edge under true avail_scale"
    );
}

#[test]
fn action_root_prior_floor_filters_noise_but_allows_tactical_rescue() {
    // At v=2048, prior_floor=0.006 with bounded_lp clamped to [-4, 0] -> max prior margin = 0.024 Q.
    let top_prior = halving_score_with_phase(0.0, 0.0, 0.40, 2048, 2048, false, 0.006);
    let noise_override = halving_score_with_phase(-6.0, -6.0, 0.415, 2048, 2048, false, 0.006);
    assert!(
        top_prior > noise_override,
        "expected prior_floor=0.006 to block +0.015 noise override from p~0.002"
    );
    let tactical_rescue = halving_score_with_phase(-6.0, -6.0, 0.48, 2048, 2048, false, 0.006);
    assert!(
        tactical_rescue > top_prior,
        "expected prior_floor=0.006 to still permit genuine +0.08 tactical rescue"
    );
}

#[test]
fn mulligan_dedup_collapses_duplicate_kept_multisets_and_sums_priors() {
    let reg = &REGISTRY_V2;
    let strat = reg.find_entity(332004).expect("332004 exists");
    let liben = reg.find_entity(322008).expect("322008 exists");
    let paimon = reg.find_entity(322001).expect("322001 exists");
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
    game.state.waiting = WaitingV2::SwitchHands { who: 0 };
    game.state.players[0].hands.clear();
    for (i, d) in [strat, strat, liben, paimon, liben].into_iter().enumerate() {
        game.state.players[0].hands.push(CardInst {
            uid: Uid(100 + i as u16),
            def_idx: d,
            ..CardInst::default()
        });
    }

    // Mask 0b00001 replaces slot 0 (keeps {strat, liben, paimon, liben})
    // Mask 0b00010 replaces slot 1 (keeps {strat, liben, paimon, liben}) -> equivalent!
    // Mask 0b00100 replaces slot 2 (keeps {strat, strat, paimon, liben}) -> distinct!
    let m1 = IDX_MULLIGAN_BASE + 0b00001;
    let m2 = IDX_MULLIGAN_BASE + 0b00010;
    let m3 = IDX_MULLIGAN_BASE + 0b00100;
    let mut root_lp = [-10.0f32; ACTION_SPACE_SIZE];
    root_lp[m1] = -1.0;
    root_lp[m2] = -2.0;
    root_lp[m3] = -3.0;
    let bits = (1u128 << m1) | (1u128 << m2) | (1u128 << m3);

    let mut tree = SoTree::new(0, 4);
    tree.expand_node(0, 0, reg, &game.state, &root_lp, bits, 0.0);
    let p_dup_before = tree.edges[tree.find_root_edge(m1).unwrap()].prior
        + tree.edges[tree.find_root_edge(m2).unwrap()].prior;

    let mut candidates = vec![
        (m1, tree.find_root_edge(m1).unwrap()),
        (m2, tree.find_root_edge(m2).unwrap()),
        (m3, tree.find_root_edge(m3).unwrap()),
    ];
    dedup_mulligan_candidates(&game, 0, &mut root_lp, &mut tree, &mut candidates);
    assert_eq!(
        candidates.len(),
        2,
        "equivalent mulligan masks must collapse to 2"
    );
    let e1 = tree.find_root_edge(m1).unwrap();
    let e2 = tree.find_root_edge(m2).unwrap();
    assert!((tree.edges[e1].prior - p_dup_before).abs() < 1e-5);
    assert_eq!(tree.edges[e2].prior, 0.0);
    assert!(root_lp[m1] > -1.0);
    assert!(root_lp[m2].is_infinite() && root_lp[m2].is_sign_negative());
}

#[test]
fn defensive_opp_lethal_guard_catches_summon_kill_and_ignores_hidden_hand() {
    use retaim_core::v2::state::SummonInst;
    use retaim_core::v2::types::EntryStatusKind;

    let reg = &REGISTRY_V2;
    let oz_def = reg.find_entity(114011).expect("Oz 114011 exists");
    let cards = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1401, 1201, 1301],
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
    game.state.players[0].characters[0].hp = 1;
    game.state.players[0].characters[1].hp = 0;
    game.state.players[0].characters[1].alive = false;
    game.state.players[0].characters[2].hp = 0;
    game.state.players[0].characters[2].alive = false;
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
    game.state.players[1].dice = DicePoolV2::EMPTY;
    game.state.players[1].declared_end = true;
    game.state.first_end_player = 1;
    game.state.players[1].summons.push(SummonInst {
        uid: Uid(850),
        def_idx: oz_def,
        entry_status: EntryStatusKind::Settled,
        vars: [4, 1, 0, 0],
    });
    game.state.players[1].listen_dirty = true;
    retaim_core::v2::primitives::ensure_listen_masks(reg, &mut game.state);

    // Zero belief & empty opp dice: DeclareEnd resolves End Phase and Oz kills player 0.
    let belief = [0.0f32; PRIVILEGED_DIM];
    let cands = vec![(IDX_DECLARE_END, 0usize)];
    let flags = find_defensive_opp_lethal_candidates(reg, &game, 0, &belief, &cands, None);
    assert_eq!(
        flags,
        vec![true],
        "DeclareEnd into Oz summon kill must be flagged lethal"
    );

    // Danger gate inactive when healthy (> 1 alive and total HP > 12).
    game.state.players[0].characters[1].hp = 10;
    game.state.players[0].characters[1].alive = true;
    game.state.players[0].characters[2].hp = 10;
    game.state.players[0].characters[2].alive = true;
    let healthy_flags = find_defensive_opp_lethal_candidates(reg, &game, 0, &belief, &cands, None);
    assert_eq!(healthy_flags, vec![false]);

    // Zero-leak check: when opponent has hidden dice faces (0 belief) and player 0 has
    // 1 alive char at 3 HP (survives 0-dice turn), guard must NOT peek at opponent's raw Pyro dice.
    let mut g_leak = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1301, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    g_leak.state.phase = PhaseKind::Action;
    g_leak.state.waiting = WaitingV2::Action { who: 0 };
    g_leak.state.players[0].active_char_uid = g_leak.state.players[0].characters[0].uid;
    g_leak.state.players[0].characters[0].hp = 3;
    g_leak.state.players[0].characters[1].hp = 0;
    g_leak.state.players[0].characters[1].alive = false;
    g_leak.state.players[0].characters[2].hp = 0;
    g_leak.state.players[0].characters[2].alive = false;
    g_leak.state.players[1].active_char_uid = g_leak.state.players[1].characters[0].uid;
    g_leak.state.players[1].dice = DicePoolV2::EMPTY;
    g_leak.state.players[1].dice.add(DiceKind::Pyro, 3);
    let no_leak_flags =
        find_defensive_opp_lethal_candidates(reg, &g_leak, 0, &belief, &cands, None);
    assert_eq!(
        no_leak_flags,
        vec![false],
        "guard must not peek at raw hidden opponent dice lanes when belief is zero"
    );
}

#[test]
fn gpu_batch_bucket_selector_uses_finer_buckets() {
    let cases = [
        (0, 1),
        (1, 1),
        (8, 8),
        (9, 16),
        (16, 16),
        (17, 24),
        (24, 24),
        (25, 32),
        (32, 32),
        (33, 48),
        (48, 48),
        (49, 64),
        (64, 64),
        (65, 96),
        (96, 96),
        (97, 128),
        (128, 128),
        (129, 129),
    ];
    for (input, expected) in cases {
        assert_eq!(
            crate::evaluator::eval_batch_bucket_gpu(input),
            expected,
            "eval_batch_bucket_gpu({input}) expected {expected}"
        );
    }
}

#[test]
fn flat_child_arena_handles_all_16_particles_without_collision() {
    let mut tree = SoTree::new(0, 8);
    tree.edges.push(SoEdge {
        key: SemanticMoveKey::pack(5, 0, 0, 0),
        action_idx: IDX_DECLARE_END as u8,
        sub_target: 0,
        prior: 1.0,
        prior_count: 1,
        visits: 0,
        in_flight: 0,
        avail_count: 0,
        value_sum: 0.0,
        first_child: -1,
        next_edge: -1,
    });
    tree.nodes[0].first_edge = 0;

    let mut node_ids = HashSet::new();
    for p in 0..MAX_PARTICLES as u8 {
        let (rkey, child_pid) = child_route_key(0x0105, 1, 0, SHARED_PARTICLE, p);
        let (nid, created) = tree.get_or_insert_child(0, rkey, 1, child_pid);
        assert!(created, "particle {p} must allocate its own child node");
        assert_eq!(tree.nodes[nid].particle_id, p);
        assert!(node_ids.insert(nid));
    }
    assert_eq!(tree.children.len(), MAX_PARTICLES);
    assert_eq!(node_ids.len(), MAX_PARTICLES);

    // Re-querying returns the exact same node indices without allocating extra children.
    for p in 0..MAX_PARTICLES as u8 {
        let (rkey, child_pid) = child_route_key(0x0105, 1, 0, SHARED_PARTICLE, p);
        let (nid, created) = tree.get_or_insert_child(0, rkey, 1, child_pid);
        assert!(!created);
        assert_eq!(tree.nodes[nid].particle_id, p);
    }
    assert_eq!(tree.children.len(), MAX_PARTICLES);
}

#[test]
fn particle_partitioned_opp_nodes_have_zero_unseen_and_isolated_priors() {
    let reg = &REGISTRY_V2;
    let strat = reg.find_entity(332004).expect("332004 exists");
    let paimon = reg.find_entity(322001).expect("322001 exists");
    let cards = [332004u32; 30];
    let mut base = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        7,
    )
    .expect("valid test game");
    base.state.phase = PhaseKind::Action;
    base.state.waiting = WaitingV2::Action { who: 0 };
    base.state.players[0].active_char_uid = base.state.players[0].characters[0].uid;
    base.state.players[1].active_char_uid = base.state.players[1].characters[0].uid;
    base.state.players[0].dice = DicePoolV2::EMPTY;
    base.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
    base.state.players[1].dice = DicePoolV2::EMPTY;
    base.state.players[1].dice.add(DiceKind::OmniOrAligned, 8);

    let mut g_p0 = base;
    g_p0.state.players[1].hands.clear();
    g_p0.state.players[1].hands.push(CardInst {
        uid: Uid(901),
        def_idx: strat,
        ..CardInst::default()
    });
    let mut g_p1 = base;
    g_p1.state.players[1].hands.clear();
    g_p1.state.players[1].hands.push(CardInst {
        uid: Uid(902),
        def_idx: paimon,
        ..CardInst::default()
    });

    let root_bits = base.legal_action_bits(reg);
    let mut tree = SoTree::new(0, 16);
    let lp = [0.0f32; ACTION_SPACE_SIZE];
    tree.expand_node(0, 0, reg, &base.state, &lp, root_bits, 0.0);
    let root_ei = tree
        .find_root_edge(IDX_DECLARE_END)
        .expect("DeclareEnd edge exists");

    let mut path = Vec::new();
    let mut stats = SearchStats::default();

    // Particle 0 creates & expands opponent node O_0 with exact full priors.
    let mut g_p0_work = g_p0;
    let r0 = tree
        .descend_from_root_edge_inner(
            reg,
            &mut g_p0_work,
            root_ei,
            0,
            1.5,
            &mut path,
            true,
            false,
            false,
            0,
            false,
            0.0,
            false,
            &mut stats,
        )
        .expect("p0 first descend");
    let o0 = r0.0.expect("creates O_0");
    assert_eq!(r0.1, 1);
    assert_eq!(tree.nodes[o0].particle_id, 0);
    tree.expand_node(
        o0,
        1,
        reg,
        &g_p0_work.state,
        &lp,
        g_p0_work.legal_action_bits(reg),
        0.0,
    );

    // Particle 1 creates & expands a DISTINCT opponent node O_1 with exact full priors.
    let mut g_p1_work = g_p1;
    let r1 = tree
        .descend_from_root_edge_inner(
            reg,
            &mut g_p1_work,
            root_ei,
            1,
            1.5,
            &mut path,
            true,
            false,
            false,
            0,
            false,
            0.0,
            false,
            &mut stats,
        )
        .expect("p1 first descend");
    let o1 = r1.0.expect("creates O_1");
    assert_eq!(r1.1, 1);
    assert_eq!(tree.nodes[o1].particle_id, 1);
    assert_ne!(o0, o1, "particles 0 and 1 must NOT share an opponent node");
    tree.expand_node(
        o1,
        1,
        reg,
        &g_p1_work.state,
        &lp,
        g_p1_work.legal_action_bits(reg),
        0.0,
    );

    // Verify exact full priors (prior_count == 1, sum == 1.0) and isolation between O_0 and O_1.
    for &(oidx, exp_def) in &[(o0, strat), (o1, paimon)] {
        let mut sum_p = 0.0f32;
        let mut saw_own_card = false;
        let mut cur_e = tree.nodes[oidx].first_edge;
        while cur_e >= 0 {
            let e = &tree.edges[cur_e as usize];
            assert_eq!(e.prior_count, 1, "partitioned opp edges use exact prior");
            sum_p += e.prior;
            if e.key == SemanticMoveKey::pack(3, exp_def, 0, 0) {
                saw_own_card = true;
            }
            cur_e = e.next_edge;
        }
        assert!(
            (sum_p - 1.0).abs() < 1e-4,
            "opp priors sum to 1.0 ({sum_p})"
        );
        assert!(
            saw_own_card,
            "expected particle's own hand card in opp node"
        );
    }
    let paimon_key = SemanticMoveKey::pack(3, paimon, 0, 0);
    let strat_key = SemanticMoveKey::pack(3, strat, 0, 0);
    assert!(!tree.has_edge_key(o0, paimon_key));
    assert!(!tree.has_edge_key(o1, strat_key));

    // Re-descending both particles yields strictly zero unseen opponent appends.
    let mut g_p0_re = g_p0;
    let mut g_p1_re = g_p1;
    let _ = tree.descend_from_root_edge_inner(
        reg,
        &mut g_p0_re,
        root_ei,
        0,
        1.5,
        &mut path,
        true,
        false,
        false,
        0,
        false,
        0.0,
        false,
        &mut stats,
    );
    let _ = tree.descend_from_root_edge_inner(
        reg,
        &mut g_p1_re,
        root_ei,
        1,
        1.5,
        &mut path,
        true,
        false,
        false,
        0,
        false,
        0.0,
        false,
        &mut stats,
    );
    assert_eq!(stats.opp_unseen_appended, 0);
}

#[test]
fn observer_nodes_aggregate_across_particles_before_splitting_at_opp() {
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
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::Pyro, 4);
    game.state.players[1].dice = DicePoolV2::EMPTY;
    game.state.players[1].dice.add(DiceKind::OmniOrAligned, 4);

    let root_bits = game.legal_action_bits(reg);
    let tune_act = (IDX_TUNE_BASE..IDX_DECLARE_END)
        .find(|&a| (root_bits >> a) & 1 != 0)
        .expect("tuning action must be legal");

    let mut tree = SoTree::new(0, 16);
    let lp = [0.0f32; ACTION_SPACE_SIZE];
    tree.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
    let root_ei = tree.find_root_edge(tune_act).expect("tune edge exists");

    let mut path = Vec::new();
    let mut stats = SearchStats::default();
    let mut g0 = game;
    let r0 = tree
        .descend_from_root_edge_inner(
            reg, &mut g0, root_ei, 0, 1.5, &mut path, true, false, false, 0, false, 0.0, false,
            &mut stats,
        )
        .expect("p0 creates shared observer node");
    let obs_child = r0.0.expect("shared observer child");
    assert_eq!(tree.nodes[obs_child].particle_id, SHARED_PARTICLE);
    tree.expand_node(
        obs_child,
        0,
        reg,
        &g0.state,
        &lp,
        g0.legal_action_bits(reg),
        0.0,
    );
    tree.backup(&path, r0.1, 0.5);

    // Particle 1 traverses the exact SAME shared observer node (accumulating visits on root_ei).
    let mut g1 = game;
    let r1 = tree
        .descend_from_root_edge_inner(
            reg, &mut g1, root_ei, 1, 1.5, &mut path, true, false, false, 0, false, 0.0, false,
            &mut stats,
        )
        .expect("p1 reuses shared observer node");
    assert_eq!(path[0].1, root_ei);
    assert_eq!(path[1].0, obs_child);
    tree.backup(&path, r1.1, 0.25);
    assert_eq!(tree.edges[root_ei].visits, 2);

    // Force both particles to take DeclareEnd from the shared observer node -> splits into 2 opp nodes.
    let end_ei = {
        let mut cur = tree.nodes[obs_child].first_edge;
        let mut found = None;
        while cur >= 0 {
            if tree.edges[cur as usize].action_idx as usize == IDX_DECLARE_END {
                found = Some(cur as usize);
                break;
            }
            cur = tree.edges[cur as usize].next_edge;
        }
        found.expect("DeclareEnd exists on shared observer node")
    };
    let (rkey0, pid0) = child_route_key(0x0105, 1, 0, SHARED_PARTICLE, 0);
    let (rkey1, pid1) = child_route_key(0x0105, 1, 0, SHARED_PARTICLE, 1);
    let (o0, c0) = tree.get_or_insert_child(end_ei, rkey0, 1, pid0);
    let (o1, c1) = tree.get_or_insert_child(end_ei, rkey1, 1, pid1);
    assert!(c0 && c1 && o0 != o1);
    assert_eq!(tree.nodes[o0].particle_id, 0);
    assert_eq!(tree.nodes[o1].particle_id, 1);
}

#[test]
fn opp_tuning_collapses_to_single_edge_while_observer_tuning_stays_split() {
    let reg = &REGISTRY_V2;
    let strat = reg.find_entity(332004).expect("332004 exists");
    let paimon = reg.find_entity(322001).expect("322001 exists");
    let liben = reg.find_entity(322008).expect("322008 exists");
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
    game.state.waiting = WaitingV2::Action { who: 1 };
    game.state.players[1].hands.clear();
    for (i, d) in [strat, paimon, liben].into_iter().enumerate() {
        game.state.players[1].hands.push(CardInst {
            uid: Uid(200 + i as u16),
            def_idx: d,
            ..CardInst::default()
        });
    }

    let mut lp = [-10.0f32; ACTION_SPACE_SIZE];
    lp[IDX_TUNE_BASE] = -3.0;
    lp[IDX_TUNE_BASE + 1] = -0.5; // highest-prior tuning card!
    lp[IDX_TUNE_BASE + 2] = -2.0;
    let bits =
        (1u128 << IDX_TUNE_BASE) | (1u128 << (IDX_TUNE_BASE + 1)) | (1u128 << (IDX_TUNE_BASE + 2));

    // Opponent node (actor 1 != root actor 0): collapses all 3 tuning bits into 1 edge.
    let mut tree_opp = SoTree::new(0, 4);
    tree_opp.nodes.push(SoNode::new_with_particle(1, 0));
    tree_opp.expand_node(1, 1, reg, &game.state, &lp, bits, 0.0);
    let mut opp_edges = Vec::new();
    let mut cur = tree_opp.nodes[1].first_edge;
    while cur >= 0 {
        opp_edges.push(tree_opp.edges[cur as usize]);
        cur = tree_opp.edges[cur as usize].next_edge;
    }
    assert_eq!(
        opp_edges.len(),
        1,
        "all opp tuning must collapse into 1 edge"
    );
    assert_eq!(opp_edges[0].key, OPP_TUNE_COLLAPSED_KEY);
    assert_eq!(
        opp_edges[0].action_idx as usize,
        IDX_TUNE_BASE + 1,
        "collapsed opp tuning must retain highest-prior legal action index"
    );
    assert!((opp_edges[0].prior - 1.0).abs() < 1e-5);

    // Observer node (actor 0 == root actor 0): keeps distinct tuning cards separate!
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].hands.clear();
    for (i, d) in [strat, paimon, liben].into_iter().enumerate() {
        game.state.players[0].hands.push(CardInst {
            uid: Uid(300 + i as u16),
            def_idx: d,
            ..CardInst::default()
        });
    }
    let mut tree_obs = SoTree::new(0, 4);
    tree_obs.expand_node(0, 0, reg, &game.state, &lp, bits, 0.0);
    let mut obs_count = 0usize;
    let mut cur = tree_obs.nodes[0].first_edge;
    while cur >= 0 {
        obs_count += 1;
        cur = tree_obs.edges[cur as usize].next_edge;
    }
    assert_eq!(
        obs_count, 3,
        "observer tuning must NOT collapse distinct cards"
    );
}

#[test]
fn st_ibi_pins_min_known_dice_within_total_budget() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        101,
    )
    .expect("valid test game");
    let opp = 1usize;
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[opp].active_char_uid = game.state.players[opp].characters[0].uid;

    let belief = [0.0f32; PRIVILEGED_DIM];
    let mut rng = MinStdRng::new(2026);

    // Case 1: multimodal path (total_dice = 8, pinned sum = 5).
    game.state.players[opp].dice = DicePoolV2::EMPTY;
    game.state.players[opp].dice.add(DiceKind::Anemo, 8);
    let ev_mm = OppDeckEvidence {
        min_known_dice: [2, 0, 1, 2, 0, 0, 0, 0], // Omni=2, Hydro=1, Pyro=2
        ..OppDeckEvidence::default()
    };
    let pool_mm = OppLegalCardPool::build(reg, &game, 0, Some(&ev_mm), 0.0);
    for _ in 0..24 {
        let det = sample_belief_determinization_with_pool(
            reg,
            &game,
            0,
            &belief,
            Some(&pool_mm),
            true,
            &mut rng,
        );
        let d = det.state.players[opp].dice;
        assert_eq!(d.total(), 8);
        assert!(d.count_lane(0) >= 2, "Omni pin violated: {d:?}");
        assert!(d.count_lane(2) >= 1, "Hydro pin violated: {d:?}");
        assert!(d.count_lane(3) >= 2, "Pyro pin violated: {d:?}");
    }

    // Case 2: weighted low-dice path (total_dice = 3, pinned sum = 2).
    game.state.players[opp].dice = DicePoolV2::EMPTY;
    game.state.players[opp].dice.add(DiceKind::Anemo, 3);
    let ev_low = OppDeckEvidence {
        min_known_dice: [0, 1, 0, 1, 0, 0, 0, 0], // Cryo=1, Pyro=1
        ..OppDeckEvidence::default()
    };
    let pool_low = OppLegalCardPool::build(reg, &game, 0, Some(&ev_low), 0.0);
    for _ in 0..24 {
        let det = sample_belief_determinization_with_pool(
            reg,
            &game,
            0,
            &belief,
            Some(&pool_low),
            true,
            &mut rng,
        );
        let d = det.state.players[opp].dice;
        assert_eq!(d.total(), 3);
        assert!(d.count_lane(1) >= 1, "Cryo pin violated: {d:?}");
        assert!(d.count_lane(3) >= 1, "Pyro pin violated: {d:?}");
    }

    // Case 3: contradictory sum (10 > total_dice = 4) clears safely without overflowing total_dice.
    game.state.players[opp].dice = DicePoolV2::EMPTY;
    game.state.players[opp].dice.add(DiceKind::Anemo, 4);
    let ev_bad = OppDeckEvidence {
        min_known_dice: [3, 3, 2, 2, 0, 0, 0, 0],
        ..OppDeckEvidence::default()
    };
    let pool_bad = OppLegalCardPool::build(reg, &game, 0, Some(&ev_bad), 0.0);
    for _ in 0..16 {
        let det = sample_belief_determinization_with_pool(
            reg,
            &game,
            0,
            &belief,
            Some(&pool_bad),
            true,
            &mut rng,
        );
        assert_eq!(det.state.players[opp].dice.total(), 4);
    }
}

#[test]
fn st_ibi_legend_hint_impossible_and_only_hand_slot() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        202,
    )
    .expect("valid test game");
    let opp = 1usize;
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[opp].active_char_uid = game.state.players[opp].characters[0].uid;
    // Ensure at least 4 hand cards for slot 2 testing.
    let fallback = reg.find_entity(332004).unwrap();
    while game.state.players[opp].hands.len() < 4 {
        let uid = game.state.alloc_uid();
        game.state.players[opp].hands.push(CardInst {
            uid,
            def_idx: fallback,
            ..CardInst::default()
        });
    }
    let belief = [0.0f32; PRIVILEGED_DIM];
    let mut rng = MinStdRng::new(3030);
    let is_legend = |didx: DefIdx| (reg.entities[usize::from(didx)].tags & tag_bit::LEGEND) != 0;

    // Impossible: zero Arcane Legends anywhere in opp hand or pile.
    let ev_imp = OppDeckEvidence {
        legend_hint: OppLegendHint::Impossible,
        ..OppDeckEvidence::default()
    };
    let pool_imp = OppLegalCardPool::build(reg, &game, 0, Some(&ev_imp), 0.0);
    assert!(pool_imp.legend_already_seen);
    for _ in 0..32 {
        let det = sample_belief_determinization_with_pool(
            reg,
            &game,
            0,
            &belief,
            Some(&pool_imp),
            true,
            &mut rng,
        );
        for c in det.state.players[opp]
            .hands
            .as_slice()
            .iter()
            .chain(det.state.players[opp].pile.as_slice())
        {
            assert!(
                !is_legend(c.def_idx),
                "OppLegendHint::Impossible sampled a Legend card"
            );
        }
    }

    // OnlyHandSlot(2): Legends may appear ONLY at opp hand slot 2.
    let ev_slot = OppDeckEvidence {
        legend_hint: OppLegendHint::OnlyHandSlot(2),
        ..OppDeckEvidence::default()
    };
    let pool_slot = OppLegalCardPool::build(reg, &game, 0, Some(&ev_slot), 0.0);
    for _ in 0..32 {
        let det = sample_belief_determinization_with_pool(
            reg,
            &game,
            0,
            &belief,
            Some(&pool_slot),
            true,
            &mut rng,
        );
        for (s, hc) in det.state.players[opp].hands.as_slice().iter().enumerate() {
            if s != 2 {
                assert!(
                    !is_legend(hc.def_idx),
                    "OnlyHandSlot(2) placed Legend at hand slot {s}"
                );
            }
        }
        for pc in det.state.players[opp].pile.as_slice() {
            assert!(
                !is_legend(pc.def_idx),
                "OnlyHandSlot(2) placed Legend in pile"
            );
        }
    }

    // OnlyHandSlot(2) when slot 2 is already pinned to a non-legend card: never overwrite pin, 0 legends anywhere.
    let ev_pinned = OppDeckEvidence {
        known_hand_slots: vec![(2, vec![332004], false)],
        legend_hint: OppLegendHint::OnlyHandSlot(2),
        ..OppDeckEvidence::default()
    };
    let pool_pinned = OppLegalCardPool::build(reg, &game, 0, Some(&ev_pinned), 0.0);
    for _ in 0..24 {
        let det = sample_belief_determinization_with_pool(
            reg,
            &game,
            0,
            &belief,
            Some(&pool_pinned),
            true,
            &mut rng,
        );
        assert_eq!(det.state.players[opp].hands.as_slice()[2].def_idx, fallback);
        for c in det.state.players[opp]
            .hands
            .as_slice()
            .iter()
            .chain(det.state.players[opp].pile.as_slice())
        {
            assert!(
                !is_legend(c.def_idx),
                "pinned non-legend slot must forbid Legends across all unpinned slots"
            );
        }
    }
}

#[test]
fn ood_tail_penalty_gate_thresholds() {
    assert!(ood_tail_penalty(-15.0, false, -14.0) < 0.0);
    assert_eq!(ood_tail_penalty(-15.0, false, -18.0), 0.0);
    assert_eq!(ood_tail_penalty(-15.0, true, -14.0), 0.0);
}

#[test]
fn defensive_opp_lethal_guard_uses_depth3_budget() {
    assert_eq!(DEFENSIVE_LETHAL_MAX_DEPTH, 3);
    assert_eq!(DEFENSIVE_LETHAL_MAX_NODES, 160);
    assert_eq!(DEFENSIVE_LETHAL_PER_CAND_US, 1_500);
    assert_eq!(DEFENSIVE_LETHAL_TIME_CAP_MS, 12);

    // Verify pinned `min_known_dice` allows the guard to detect Diluc lethal on 3 HP
    // without leaking raw hidden dice when `evidence` is None.
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1301, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        404,
    )
    .expect("valid test game");
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[0].characters[0].hp = 3;
    game.state.players[0].characters[1].hp = 0;
    game.state.players[0].characters[1].alive = false;
    game.state.players[0].characters[2].hp = 0;
    game.state.players[0].characters[2].alive = false;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
    game.state.players[1].dice = DicePoolV2::EMPTY;
    game.state.players[1].dice.add(DiceKind::Pyro, 3);

    let belief = [0.0f32; PRIVILEGED_DIM];
    let cands = vec![(IDX_DECLARE_END, 0usize)];
    let no_ev = find_defensive_opp_lethal_candidates_with_evidence(
        reg, &game, 0, &belief, &cands, None, None,
    );
    assert_eq!(no_ev, vec![false], "must not leak raw hidden Pyro dice");

    let ev_known = OppDeckEvidence {
        min_known_dice: [0, 0, 0, 3, 0, 0, 0, 0], // 3 known Pyro dice
        ..OppDeckEvidence::default()
    };
    let with_ev = find_defensive_opp_lethal_candidates_with_evidence(
        reg,
        &game,
        0,
        &belief,
        &cands,
        None,
        Some(&ev_known),
    );
    assert_eq!(
        with_ev,
        vec![true],
        "3 known Pyro dice should flag Diluc Searing Onslaught lethal on 3 HP"
    );
}

#[test]
fn adaptive_early_stop_reason_respects_mode_variance_and_blowout() {
    let mk = |diff_std: f32, n_shared: u32| -> PairedCrnStats {
        PairedCrnStats {
            diff_std,
            std_a: diff_std,
            std_b: diff_std,
            n_shared,
        }
    };
    // Default mode suppresses early_high_conf under high inter-world variance (> 0.28),
    // while permitting moderate/unavailable variance and LCB-verified early_blowout.
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            0.30,
            0.95,
            true,
            Some(mk(0.50, 16)),
            false,
            true,
            false
        ),
        None
    );
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            0.30,
            0.95,
            true,
            Some(mk(0.87, 16)),
            false,
            true,
            false
        ),
        None
    );
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            0.30,
            0.95,
            true,
            Some(mk(0.20, 32)),
            false,
            true,
            false
        ),
        Some("early_high_conf")
    );
    assert_eq!(
        adaptive_early_stop_reason(128, 128, 0.30, 0.95, true, None, false, true, false),
        Some("early_high_conf")
    );
    assert_eq!(
        adaptive_early_stop_reason(
            96,
            96,
            0.23,
            0.50,
            true,
            Some(mk(0.05, 16)),
            false,
            true,
            false
        ),
        None
    );
    // Clean blowout (diff_std=0.25 <= 0.28, n=16 -> LCB = 0.45 - 2.58*0.25/4 = 0.28875 > 0.20) passes.
    assert_eq!(
        adaptive_early_stop_reason(
            256,
            256,
            0.45,
            0.30,
            false,
            Some(mk(0.25, 16)),
            false,
            true,
            false
        ),
        Some("early_blowout")
    );
    // High-variance blowout (diff_std=0.30 > 0.28) blocked.
    assert_eq!(
        adaptive_early_stop_reason(
            256,
            256,
            0.45,
            0.30,
            false,
            Some(mk(0.30, 16)),
            false,
            true,
            false
        ),
        None
    );
    // Noisy blowout (diff_std=0.70, n=16 -> LCB = 0.45 - 2.58*0.70/4 = -0.0015 <= 0.20) blocked.
    assert_eq!(
        adaptive_early_stop_reason(
            256,
            256,
            0.45,
            0.30,
            false,
            Some(mk(0.70, 16)),
            false,
            true,
            false
        ),
        None
    );
    // Def-penalized leader NEVER early-stops on any branch.
    assert_eq!(
        adaptive_early_stop_reason(
            256,
            256,
            0.90,
            0.99,
            true,
            Some(mk(0.05, 32)),
            true,
            true,
            true
        ),
        None
    );
    // Non-eligible root (`allows_high_conf = false`, e.g. InitActives/Mulligan) blocks early_high_conf
    // while still permitting early_low_var / early_blowout.
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            0.30,
            0.95,
            true,
            Some(mk(0.20, 32)),
            false,
            false,
            false
        ),
        None
    );
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            0.23,
            0.60,
            true,
            Some(mk(0.11, 32)),
            false,
            false,
            true
        ),
        Some("early_low_var")
    );
    assert_eq!(
        adaptive_early_stop_reason(
            256,
            256,
            0.45,
            0.30,
            false,
            Some(mk(0.30, 16)),
            false,
            false,
            true
        ),
        None
    );
    assert_eq!(
        adaptive_early_stop_reason(
            256,
            256,
            0.45,
            0.30,
            false,
            Some(mk(0.20, 16)),
            false,
            true,
            true
        ),
        Some("early_blowout")
    );

    // Adaptive mode suppresses early_high_conf under high inter-world variance (> 0.28).
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            0.30,
            0.95,
            true,
            Some(mk(0.29, 32)),
            false,
            true,
            true
        ),
        None
    );
    // Still allows early_high_conf when variance is moderate or unavailable.
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            0.30,
            0.95,
            true,
            Some(mk(0.20, 32)),
            false,
            true,
            true
        ),
        Some("early_high_conf")
    );
    assert_eq!(
        adaptive_early_stop_reason(128, 128, 0.30, 0.95, true, None, false, true, true),
        Some("early_high_conf")
    );

    // Adaptive mode triggers early_low_var when paired-CRN diff std < 0.12, visits >= 128,
    // q_gap > 0.22, lcb_gap > 0.14, and top-prior agrees.
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            0.23,
            0.60,
            true,
            Some(mk(0.11, 32)),
            false,
            true,
            true
        ),
        Some("early_low_var")
    );
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            0.23,
            0.60,
            false,
            Some(mk(0.11, 32)),
            false,
            true,
            true
        ),
        None
    );
    assert_eq!(
        adaptive_early_stop_reason(
            127,
            128,
            0.23,
            0.60,
            true,
            Some(mk(0.11, 32)),
            false,
            true,
            true
        ),
        None
    );
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            0.23,
            0.60,
            true,
            Some(mk(0.12, 32)),
            false,
            true,
            true
        ),
        None
    );

    // High-variance blowout (diff_std=0.35 > 0.28) is now blocked by !high_var guard.
    assert_eq!(
        adaptive_early_stop_reason(
            256,
            256,
            0.45,
            0.30,
            false,
            Some(mk(0.35, 32)),
            false,
            true,
            true
        ),
        None
    );
    // Non-finite diff_std fails closed.
    assert_eq!(
        adaptive_early_stop_reason(
            256,
            256,
            0.90,
            0.99,
            true,
            Some(mk(f32::NAN, 32)),
            false,
            true,
            true
        ),
        None
    );
}

#[test]
fn paired_crn_diff_std_ignores_action_gap_and_detects_disagreement() {
    let k = 8usize;
    let n_edges = 2usize;
    // Action 0 = +0.9, Action 1 = -0.9 on EVERY particle -> paired diff is constant +1.8, std = 0.0!
    let mut sum = vec![0.0f64; n_edges * k];
    let mut cnt = vec![1u32; n_edges * k];
    for p in 0..k {
        sum[p] = 0.9;
        sum[k + p] = -0.9;
    }
    let st_const = paired_crn_stats(&sum, &cnt, k, n_edges, 0, 1).expect("8 shared");
    assert!(
        st_const.diff_std < 1e-6,
        "expected ~0.0, got {}",
        st_const.diff_std
    );
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            1.80,
            0.95,
            true,
            Some(st_const),
            false,
            true,
            true
        ),
        Some("early_high_conf")
    );

    // Flip half the particles -> massive true inter-world disagreement.
    for p in 0..(k / 2) {
        sum[p] = -0.9;
        sum[k + p] = 0.9;
    }
    let st_split = paired_crn_stats(&sum, &cnt, k, n_edges, 0, 1).expect("8 shared");
    assert!(
        st_split.diff_std > 1.5,
        "expected high disagreement, got {}",
        st_split.diff_std
    );
    assert_eq!(
        adaptive_early_stop_reason(
            128,
            128,
            0.30,
            0.95,
            true,
            Some(st_split),
            false,
            true,
            true
        ),
        None
    );

    // Fewer than 6 shared particles -> None.
    cnt[5..k].fill(0);
    assert!(paired_crn_stats(&sum, &cnt, k, n_edges, 0, 1).is_none());
}

#[test]
fn action_root_nucleus_root_min_keep_preserves_four_candidates_above_99pct() {
    let candidates: Vec<(usize, usize)> = (0..6).map(|i| (i, i)).collect();
    let mut root_lp = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
    // top1_p > 0.99 and remaining candidates each have p < 0.005.
    root_lp[0] = 0.0;
    root_lp[1] = -6.0;
    root_lp[2] = -6.5;
    root_lp[3] = -7.0;
    root_lp[4] = -8.0;
    root_lp[5] = -9.0;

    let sum_exp: f32 = (0..6).map(|i| root_lp[i].exp()).sum();
    let top1_p = root_lp[0].exp() / sum_exp;
    assert!(top1_p > 0.99, "expected top1_p > 0.99, got {top1_p}");

    assert_eq!(action_root_nucleus_keep(&candidates, &root_lp, 16, 2), 2);
    assert_eq!(action_root_nucleus_keep(&candidates, &root_lp, 16, 4), 4);
}

#[test]
fn blind_det_preserves_is_revealed_without_evidence_and_clears_unpinned() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        77,
    )
    .expect("valid test game");
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    let paimon = reg.find_entity(322001).expect("Paimon");
    let opp_hand = game.state.players[1].hands.as_mut_slice();
    assert!(opp_hand.len() >= 2);
    opp_hand[0].def_idx = paimon;
    opp_hand[0].is_revealed = true;
    opp_hand[0].not_initial = true;
    // Mark slot 1 also revealed on input ONLY to verify unpinned slots explicitly clear it
    // when we construct a pool with only slot 0 pinned.
    let mut pool = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
    assert!(
        pool.known_hand_slots
            .iter()
            .any(|&(s, ref ds, ni, rev)| s == 0 && ds == &[paimon] && ni && rev),
        "revealed opponent hand slot must be pinned even when evidence == None"
    );
    // Simulate stale `is_revealed = true` on unpinned slot 1 in source game.
    game.state.players[1].hands.as_mut_slice()[1].is_revealed = true;
    pool.known_hand_slots.retain(|&(s, _, _, _)| s == 0);
    let belief = [0.0f32; PRIVILEGED_DIM];
    let mut rng = MinStdRng::new(12345);
    let det = sample_belief_determinization_with_pool(
        reg,
        &game,
        0,
        &belief,
        Some(&pool),
        true,
        &mut rng,
    );
    let det_hand = det.state.players[1].hands.as_slice();
    assert_eq!(det_hand[0].def_idx, paimon);
    assert!(det_hand[0].is_revealed);
    assert!(det_hand[0].not_initial);
    assert!(
        !det_hand[1].is_revealed,
        "unpinned sampled hand slot must explicitly clear is_revealed"
    );
    for pc in det.state.players[1].pile.as_slice() {
        assert!(!pc.is_revealed, "pile cards must have is_revealed=false");
    }
}

#[test]
fn double_element_opp_dice_sampler_does_not_leak_active_elem_into_standby() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    // Double Pyro (Diluc 1301, Bennett 1303) + Hydro (Xingqiu 1202), active = slot 1 (Bennett, Pyro)
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1301, 1303, 1202],
        &cards,
        GameConfigV2::default(),
        99,
    )
    .expect("valid test game");
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[1].active_char_uid = game.state.players[1].characters[1].uid;
    game.state.players[1].dice = DicePoolV2::EMPTY;
    game.state.players[1].dice.add(DiceKind::OmniOrAligned, 8);

    // Belief strongly favors Pyro (index 2 -> elem 3) and zero on Hydro (index 1 -> elem 2).
    // With the bug, slot 0 (Pyro) was pushed to standby_elems while active_elem was still 0,
    // giving Pyro a bogus standby bonus instead of the active bonus (+0.65 vs +0.35).
    // Here we verify directly via high-sample average dice count: active Pyro must dominate
    // significantly over Hydro (slot 2) and Cryo/others.
    let mut belief = [0.0f32; PRIVILEGED_DIM];
    belief[2] = 0.0; // equal belief weights so only +0.65 active vs +0.35 standby applies
    let mut rng = MinStdRng::new(2026);
    let mut pyro_sum = 0u64;
    let mut hydro_sum = 0u64;
    for _ in 0..400 {
        let det =
            sample_belief_determinization_with_pool(reg, &game, 0, &belief, None, false, &mut rng);
        pyro_sum += u64::from(
            det.state.players[1]
                .dice
                .count_lane(DiceKind::Pyro as usize),
        );
        hydro_sum += u64::from(
            det.state.players[1]
                .dice
                .count_lane(DiceKind::Hydro as usize),
        );
    }
    assert!(
        pyro_sum > hydro_sum + 150,
        "active slot 1 Pyro ({pyro_sum}) must strongly beat standby Hydro ({hydro_sum})"
    );
}

#[test]
fn def_guard_unchecked_on_timeout_never_returns_verified_safe() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1301, 1501, 1601],
        &cards,
        [1301, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[0].characters[0].hp = 3;
    game.state.players[0].characters[1].hp = 0;
    game.state.players[0].characters[1].alive = false;
    game.state.players[0].characters[2].hp = 0;
    game.state.players[0].characters[2].alive = false;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
    let belief = [0.0f32; PRIVILEGED_DIM];
    let cands = vec![(IDX_DECLARE_END, 0usize), (IDX_SKILL_BASE, 1usize)];
    let expired = Instant::now().checked_sub(Duration::from_secs(1));
    let (verdicts, checked, timed_out) =
        find_defensive_opp_lethal_candidates_tracked(reg, &game, 0, &belief, &cands, expired, None);
    assert_eq!(checked, 0);
    assert_eq!(timed_out, 2);
    assert_eq!(
        verdicts,
        vec![
            DefGuardVerdict::Unchecked(UncheckedReason::TimedOut),
            DefGuardVerdict::Unchecked(UncheckedReason::TimedOut),
        ]
    );
}

#[test]
fn world_q_std_populated_after_normal_halving_to_single_survivor() {
    struct DisagreeEval {
        a0: usize,
        a1: usize,
        call: std::cell::Cell<usize>,
    }
    impl SearchEvaluator for DisagreeEval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for i in 0..ACTION_SPACE_SIZE {
                out[i] = if mask[i] > 0.5 {
                    -10.0
                } else {
                    f32::NEG_INFINITY
                };
            }
            out[self.a0] = -0.1;
            out[self.a1] = -0.12;
            out[ACTION_SPACE_SIZE] = 0.0;
            out
        }

        fn eval_leaves(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let c = self.call.get();
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    row[i] = if mask[b * ACTION_SPACE_SIZE + i] > 0.5 {
                        -2.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                // Deterministic pseudo-random spread across batch slots & calls so
                // paired CRN diffs vary across particles.
                let mix = ((c * 31 + b * 17 + 7) % 11) as f32;
                row[ACTION_SPACE_SIZE] = (mix / 5.0) - 1.0;
            }
            self.call.set(c + 1);
            out
        }

        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_vec: &[f32],
            _mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
        }
    }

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
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 6);
    let bits = game.legal_action_bits(reg);
    let legal: Vec<usize> = (0..ACTION_SPACE_SIZE)
        .filter(|&i| (bits >> i) & 1 != 0)
        .collect();
    assert!(legal.len() >= 2);
    let eval = DisagreeEval {
        a0: legal[0],
        a1: legal[1],
        call: std::cell::Cell::new(0),
    };
    let cfg = BeliefSearchConfig {
        num_worlds: 8,
        sims_per_world: 4,
        max_considered_actions: 2,
        ..BeliefSearchConfig::default()
    };
    let dec =
        belief_puct_search_blind_detailed_with_eval(reg, &game, &eval, cfg, 7, None, None, None);
    assert_eq!(dec.stats.stop_reason, "budget");
    assert!(
        dec.stats.world_q_std > 0.0,
        "expected world_q_std > 0.0 after halving to 1 survivor, got {}",
        dec.stats.world_q_std
    );
}

#[test]
fn final_selection_keeps_both_finalists_so_dro_beta_is_reachable() {
    use std::cell::RefCell;
    use std::collections::HashMap;

    struct ParticleSpreadEval {
        a0: usize,
        a1: usize,
        obs_stride: usize,
        diff_idx: usize,
        a0_diff_val: f32,
        /// Maps each distinct `a0` obs hash to a fixed particle outcome in `{-0.90, +0.80}`.
        a0_vals: RefCell<HashMap<u64, f32>>,
    }
    impl ParticleSpreadEval {
        fn obs_key(slice: &[f32]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &v in slice {
                h ^= v.to_bits() as u64;
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
            h
        }
    }
    impl SearchEvaluator for ParticleSpreadEval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for i in 0..ACTION_SPACE_SIZE {
                out[i] = if mask[i] > 0.5 {
                    -20.0
                } else {
                    f32::NEG_INFINITY
                };
            }
            // Give `a0` a slight prior advantage so risk-neutral search picks `a0`,
            // while high `dro_beta` flips to steady `a1` inside Final Selection.
            out[self.a0] = -0.01;
            out[self.a1] = -0.011;
            out[ACTION_SPACE_SIZE] = 0.0;
            out
        }

        fn eval_leaves(
            &self,
            obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            let stride = self.obs_stride;
            let mut a0_vals = self.a0_vals.borrow_mut();
            for b in 0..bsz {
                let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                let row_mask = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                for i in 0..ACTION_SPACE_SIZE {
                    row[i] = if row_mask[i] > 0.5 {
                        if i == retaim_core::action::IDX_DECLARE_END {
                            0.0
                        } else {
                            -20.0
                        }
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                let slice = &obs[b * stride..(b + 1) * stride];
                if (slice[self.diff_idx] - self.a0_diff_val).abs() < 1e-6 {
                    let key = Self::obs_key(slice);
                    let n = a0_vals.len();
                    let val = *a0_vals
                        .entry(key)
                        .or_insert_with(|| if n.is_multiple_of(2) { -0.90 } else { 0.80 });
                    row[ACTION_SPACE_SIZE] = val;
                } else {
                    row[ACTION_SPACE_SIZE] = 0.0;
                }
            }
            out
        }

        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_vec: &[f32],
            _mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
        }
    }

    let reg = &REGISTRY_V2;
    let pool = retaim_core::deck_pool::DeckPool::from_toml_str(
        reg,
        "meta",
        retaim_core::deck_pool::EMBEDDED_META_TOML,
    )
    .expect("meta");
    let opp_deck = pool
        .decks
        .iter()
        .find(|d| d.characters != pool.decks[0].characters)
        .expect("distinct opponent trio in meta pool");
    let mut game = GameV2::new_game(
        reg,
        pool.decks[0].characters,
        &pool.decks[0].cards,
        opp_deck.characters,
        &opp_deck.cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 6);
    let bits = game.legal_action_bits(reg);
    let legal: Vec<usize> = (0..ACTION_SPACE_SIZE)
        .filter(|&i| (bits >> i) & 1 != 0)
        .collect();
    // Pick a non-fast UseSkill (3..7) vs DeclareEnd (67) so opp acts immediately after both.
    let a_hi_var = legal
        .iter()
        .copied()
        .find(|&a| (3..7).contains(&a))
        .unwrap_or(legal[0]);
    let a_steady = retaim_core::action::IDX_DECLARE_END;
    assert!((bits >> a_steady) & 1 != 0);

    let mut g0 = game;
    g0.step_rl(
        reg,
        retaim_core::action::Action::from_index(a_hi_var, false).unwrap(),
    );
    let mut g1 = game;
    g1.step_rl(
        reg,
        retaim_core::action::Action::from_index(a_steady, false).unwrap(),
    );
    // Find an obs slot that differs between `g0` and `g1` (e.g., opp_declared_end flag).
    let stride = retaim_core::encoder::ACTOR_OBS_DIM;
    let mut obs0 = [0.0f32; retaim_core::encoder::ACTOR_OBS_DIM];
    let mut tok0 = [0i32; retaim_core::encoder::NUM_ENTITY_TOKENS];
    let mut eq0 = [0i32; retaim_core::encoder::CHAR_EQUIP_SLOTS];
    let mut obs1 = [0.0f32; retaim_core::encoder::ACTOR_OBS_DIM];
    let mut tok1 = [0i32; retaim_core::encoder::NUM_ENTITY_TOKENS];
    let mut eq1 = [0i32; retaim_core::encoder::CHAR_EQUIP_SLOTS];
    retaim_core::encoder::encode_actor_features(
        reg,
        &g0.state,
        &[],
        1,
        &mut obs0,
        &mut tok0,
        &mut eq0,
    );
    retaim_core::encoder::encode_actor_features(
        reg,
        &g1.state,
        &[],
        1,
        &mut obs1,
        &mut tok1,
        &mut eq1,
    );
    let (diff_idx, a0_diff_val) = obs0
        .iter()
        .zip(obs1.iter())
        .enumerate()
        .find(|(_, (x, y))| (*x - *y).abs() > 1e-4)
        .map(|(i, (x, _))| (i, *x))
        .expect("g0 and g1 must differ in opp actor obs");

    let run = |dro_beta: f32| {
        let eval = ParticleSpreadEval {
            a0: a_hi_var,
            a1: a_steady,
            obs_stride: stride,
            diff_idx,
            a0_diff_val,
            a0_vals: RefCell::new(HashMap::new()),
        };
        let cfg = BeliefSearchConfig {
            num_worlds: 8,
            sims_per_world: 16,
            max_considered_actions: 2,
            dro_beta,
            ..BeliefSearchConfig::default()
        };
        belief_puct_search_blind_detailed_with_eval(reg, &game, &eval, cfg, 11, None, None, None)
    };
    let dec_neutral = run(0.0);
    let dec_dro = run(10.0);
    assert_eq!(dec_neutral.stats.stop_reason, "budget");
    assert_eq!(dec_dro.stats.stop_reason, "budget");
    assert_ne!(
        dec_neutral.action_idx, dec_dro.action_idx,
        "both finalists must reach Final Selection so dro_beta flips the choice (neutral={}, dro={})",
        dec_neutral.action_idx, dec_dro.action_idx
    );
}

#[test]
fn deadband_trim_fires_only_when_winning_not_losing() {
    use retaim_core::encoder::{MY_CHARS_TOK_START, NUM_ENTITY_TOKENS};

    struct ConstSeatEval {
        root_v: f32,
        alt_v: f32,
        split_margin: bool,
        root_char_toks: [i32; 3],
    }
    impl SearchEvaluator for ConstSeatEval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for i in 0..ACTION_SPACE_SIZE {
                out[i] = if mask[i] > 0.5 {
                    -1.0
                } else {
                    f32::NEG_INFINITY
                };
            }
            out[ACTION_SPACE_SIZE] = self.root_v;
            out
        }

        fn eval_leaves(
            &self,
            obs: &[f32],
            tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                let row_mask = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                for i in 0..ACTION_SPACE_SIZE {
                    row[i] = if row_mask[i] > 0.5 {
                        -1.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                let base = b * NUM_ENTITY_TOKENS + MY_CHARS_TOK_START;
                let is_root_seat = tok[base..base + 3] == self.root_char_toks;
                let v = if self.split_margin {
                    let root_tok_start = if is_root_seat {
                        MY_CHARS_TOK_START
                    } else {
                        retaim_core::encoder::OPP_CHARS_TOK_START
                    };
                    let act_idx = b * retaim_core::encoder::ACTOR_OBS_DIM
                        + retaim_core::encoder::GLOBAL_FEAT_DIM
                        + (root_tok_start + 1) * retaim_core::encoder::TOKEN_FEAT_DIM
                        + 3;
                    if obs[act_idx] > 0.5 {
                        self.root_v
                    } else {
                        self.alt_v
                    }
                } else {
                    self.root_v
                };
                row[ACTION_SPACE_SIZE] = if is_root_seat { v } else { -v };
            }
            out
        }

        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_vec: &[f32],
            _mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
        }
    }

    let reg = &REGISTRY_V2;
    let pool = retaim_core::deck_pool::DeckPool::from_toml_str(
        reg,
        "meta",
        retaim_core::deck_pool::EMBEDDED_META_TOML,
    )
    .expect("meta");
    let opp_deck = pool
        .decks
        .iter()
        .find(|d| d.characters != pool.decks[0].characters)
        .expect("distinct opponent trio in meta pool");
    let mut game = GameV2::new_game(
        reg,
        pool.decks[0].characters,
        &pool.decks[0].cards,
        opp_deck.characters,
        &opp_deck.cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid test game");
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
    game.state.players[0].hands.clear();
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 6);
    let mut obs0 = [0.0f32; retaim_core::encoder::ACTOR_OBS_DIM];
    let mut tok0 = [0i32; NUM_ENTITY_TOKENS];
    let mut eq0 = [0i32; retaim_core::encoder::CHAR_EQUIP_SLOTS];
    retaim_core::encoder::encode_actor_features(
        reg,
        &game.state,
        &[],
        0,
        &mut obs0,
        &mut tok0,
        &mut eq0,
    );
    let mut obs1 = [0.0f32; retaim_core::encoder::ACTOR_OBS_DIM];
    let mut tok1 = [0i32; NUM_ENTITY_TOKENS];
    let mut eq1 = [0i32; retaim_core::encoder::CHAR_EQUIP_SLOTS];
    game.state.waiting = WaitingV2::Action { who: 1 };
    retaim_core::encoder::encode_actor_features(
        reg,
        &game.state,
        &[],
        0,
        &mut obs1,
        &mut tok1,
        &mut eq1,
    );
    game.state.waiting = WaitingV2::Action { who: 0 };
    let root_char_toks: [i32; 3] = tok0[MY_CHARS_TOK_START..MY_CHARS_TOK_START + 3]
        .try_into()
        .unwrap();
    let opp_char_toks: [i32; 3] = tok1[MY_CHARS_TOK_START..MY_CHARS_TOK_START + 3]
        .try_into()
        .unwrap();
    assert_ne!(root_char_toks, opp_char_toks);

    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 16,
        max_considered_actions: 4,
        ..BeliefSearchConfig::default()
    };

    let win_dec = belief_puct_search_blind_detailed_with_eval(
        reg,
        &game,
        &ConstSeatEval {
            root_v: 0.98,
            alt_v: 0.70,
            split_margin: true,
            root_char_toks,
        },
        cfg.clone(),
        11,
        None,
        None,
        None,
    );
    let lose_dec = belief_puct_search_blind_detailed_with_eval(
        reg,
        &game,
        &ConstSeatEval {
            root_v: -0.98,
            alt_v: -0.98,
            split_margin: false,
            root_char_toks,
        },
        cfg,
        11,
        None,
        None,
        None,
    );
    assert_eq!(win_dec.stats.stop_reason, "deadband_trim");
    assert_ne!(lose_dec.stats.stop_reason, "deadband_trim");
    assert!(
        win_dec.sims_used > 32,
        "deadband_trim must still execute Phase-1+ refinement instead of aborting at Phase 0 (sims_used={})",
        win_dec.sims_used
    );
    assert!(
        lose_dec.sims_used > win_dec.sims_used,
        "losing search ({}) must keep full budget vs deadband-trimmed winning search ({})",
        lose_dec.sims_used,
        win_dec.sims_used
    );
}

#[test]
fn belief_hand_order_shuffles_pile_suffix_across_seeds() {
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
    let pool = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
    let mut belief = [0.0f32; PRIVILEGED_DIM];
    // Strong monotonic belief gradient across threat buckets so an unshuffled pile suffix
    // would always place the highest-weighted cards at the front of the draw pile.
    for bi in 0..NUM_THREAT_BUCKETS {
        belief[32 + bi] = if bi % 2 == 0 { 4.0 } else { -4.0 };
    }
    let prepped = precompute_weighted_slots(&pool, &belief, true);
    let pref = (prepped.0.as_slice(), prepped.1.as_deref());
    let mut first_pile_defs: Vec<DefIdx> = Vec::new();
    for seed in 1u32..=12 {
        let mut rng = MinStdRng::new(seed * 9973);
        let det = sample_belief_determinization_with_prepped(
            reg,
            &game,
            0,
            &belief,
            Some(&pool),
            Some(pref),
            true,
            None,
            &mut rng,
        );
        first_pile_defs.push(det.state.players[1].pile.as_slice()[0].def_idx);
    }
    let unique: std::collections::HashSet<DefIdx> = first_pile_defs.into_iter().collect();
    assert!(
        unique.len() >= 3,
        "pile suffix should be uniformly shuffled across seeds, saw only {} distinct top cards",
        unique.len()
    );
}

#[test]
fn opp_legal_pool_uses_initial_char_ids_across_form_change() {
    let reg = &REGISTRY_V2;
    let pool = retaim_core::deck_pool::DeckPool::builtin_v73();
    // Furina-Columbina-Lauma is deck 0 in builtin_v73 (contains Furina 1211).
    let furina_deck = pool
        .decks
        .iter()
        .find(|d| d.characters.contains(&1211))
        .expect("builtin_v73 contains a Furina (1211) deck");
    let mut game = GameV2::new_game(
        reg,
        pool.decks[1].characters,
        &pool.decks[1].cards,
        furina_deck.characters,
        &furina_deck.cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid game");
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };

    let before = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
    assert!(
        before.posterior.n_exact_templates() > 0,
        "expected exact templates for Furina team before form change"
    );
    // Simulate Furina form change (`1211 -> 1212`) on opponent's runtime `CharInst.def_idx`.
    let pneuma_idx = reg.find_char(1212).expect("Furina Pneuma 1212 exists");
    let slot = game.state.players[1]
        .initial_char_ids
        .iter()
        .position(|&id| id == 1211)
        .unwrap();
    game.state.players[1].characters[slot].def_idx = pneuma_idx;

    let after = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
    assert_eq!(
        after.posterior.n_exact_templates(),
        before.posterior.n_exact_templates(),
        "form change must NOT collapse OppDeckPosterior exact templates"
    );
}

#[test]
fn expected_dice_from_belief_subtracts_pinned_lanes() {
    // Belief expects 2 Omni (`belief[7]=0.5 -> 2.0`) and 2 Pyro (`belief[2]=0.5 -> 2.0`).
    // With 2 Omni already pinned (`pinned[0]=2`), the remaining 2 dice must allocate to Pyro,
    // NOT double-count Omni!
    let mut belief = [0.0f32; PRIVILEGED_DIM];
    belief[2] = 0.5; // Pyro (lane 3)
    belief[7] = 0.5; // Omni (lane 0)
    let mut pinned = [0u8; 8];
    pinned[0] = 2; // 2 Omni already pinned
    let rem_pool = expected_dice_from_belief(2, &belief, pinned);
    assert_eq!(rem_pool.count(DiceKind::OmniOrAligned), 0);
    assert_eq!(rem_pool.count(DiceKind::Pyro), 2);
    assert_eq!(rem_pool.total(), 2);
}

#[test]
fn sample_belief_det_small_dice_subtracts_pinned_counts() {
    let reg = &retaim_core::REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        retaim_core::v2::state::GameConfigV2::default(),
        7,
    )
    .unwrap();
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[1].dice = DicePoolV2::EMPTY;
    game.state.players[1].dice.add(DiceKind::OmniOrAligned, 3);

    // Belief predicts 1 Omni (0.25*4=1.0) and 2 Pyro (0.5*4=2.0).
    // With 1 Omni already pinned, remaining 2 dice should overwhelmingly be Pyro,
    // not double-counting Omni.
    let mut belief = [0.0f32; PRIVILEGED_DIM];
    belief[2] = 0.5; // Pyro (lane 3)
    belief[7] = 0.25; // Omni (lane 0)
    let mut pool = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
    pool.min_known_dice = [0u8; 8];
    pool.min_known_dice[0] = 1; // 1 Omni pinned

    let mut rng = MinStdRng::new(12345);
    let mut total_omni = 0u32;
    let mut total_pyro = 0u32;
    for _ in 0..200 {
        let det = sample_belief_determinization_with_prepped(
            reg,
            &game,
            0,
            &belief,
            Some(&pool),
            None,
            true,
            None,
            &mut rng,
        );
        total_omni += u32::from(det.state.players[1].dice.count(DiceKind::OmniOrAligned));
        total_pyro += u32::from(det.state.players[1].dice.count(DiceKind::Pyro));
    }
    // Only the 200 pinned Omni dice should appear (+ tiny ~0.005 epsilon noise).
    assert!(total_omni <= 210, "expected ~200 omni, got {total_omni}");
    assert!(total_pyro >= 380, "expected ~400 pyro, got {total_pyro}");
}

#[test]
fn chi2_rpo_policy_simplex_and_temperature_limits() {
    let q = [0.8f32, 0.2, -0.5, 0.1];
    let p = [0.25f32, 0.35, 0.20, 0.20];
    let mut out_mid = [0.0f32; 4];
    assert!(solve_chi2_rpo_policy(&q, &p, 0.5, &mut out_mid));
    let s: f32 = out_mid.iter().sum();
    assert!((s - 1.0).abs() < 1e-5, "sum={s}");
    assert!(out_mid.iter().all(|&v| v >= 0.0));
    assert!(out_mid[0] > p[0] && out_mid[2] < p[2]);

    // Small lambda concentrates strictly on the highest-Q action.
    let mut out_sharp = [0.0f32; 4];
    assert!(solve_chi2_rpo_policy(&q, &p, 0.05, &mut out_sharp));
    assert!((out_sharp[0] - 1.0).abs() < 1e-5, "sharp={out_sharp:?}");

    // Huge lambda converges back to the prior `p`.
    let mut out_soft = [0.0f32; 4];
    assert!(solve_chi2_rpo_policy(&q, &p, 1e4, &mut out_soft));
    for i in 0..4 {
        assert!(
            (out_soft[i] - p[i]).abs() < 1e-3,
            "soft[{i}]={} vs {}",
            out_soft[i],
            p[i]
        );
    }
}

#[test]
fn sde_erm_finalist_penalty_gates_and_penalizes_variance() {
    let k = 8usize;
    let n_edges = 2usize;
    let mut pq_sum = vec![0.0f64; n_edges * k];
    let mut pq_sum2 = vec![0.0f64; n_edges * k];
    let mut pq_cnt = vec![10u32; n_edges * k];
    for p in 0..k {
        // Edge 0: constant Q=0.0 across particles (zero variance).
        pq_sum[p] = 0.0;
        pq_sum2[p] = 0.0;
        // Edge 1: polarized +0.8 / -0.8 across particles (high cross-particle variance).
        let q = if p % 2 == 0 { 0.8 } else { -0.8 };
        pq_sum[k + p] = q * 10.0;
        pq_sum2[k + p] = q * q * 10.0;
    }
    // dro_beta == 0 is a strict no-op.
    assert_eq!(
        compute_sde_erm_finalist_penalties(&pq_sum, &pq_sum2, &pq_cnt, k, n_edges, 0, 1, 0.0),
        [0.0, 0.0]
    );
    // dro_beta > 0 penalizes high-variance edge 1 strictly more than edge 0.
    let pens =
        compute_sde_erm_finalist_penalties(&pq_sum, &pq_sum2, &pq_cnt, k, n_edges, 0, 1, 1.0);
    assert!(pens[0].abs() < 1e-6 && pens[1] < -0.1, "pens={pens:?}");
    // Low visit count (< 8) gates strictly off.
    pq_cnt[0] = 7;
    assert_eq!(
        compute_sde_erm_finalist_penalties(&pq_sum, &pq_sum2, &pq_cnt, k, n_edges, 0, 1, 1.0),
        [0.0, 0.0]
    );
}

/// Completely unpruned, no-POR, no-TT, unbounded-nodes exhaustive reference DFS
/// used strictly to differentially verify 0 false negatives & 0 false positives of A5.
fn exhaustive_ref_choose_active(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    chooser: u8,
    rem_depth: usize,
    p0_pile: usize,
    p1_pile: usize,
    rng_before: RngV2,
) -> bool {
    let cb = game.legal_action_bits(reg);
    if cb == 0 {
        return false;
    }
    let is_opp = chooser != observer;
    let mut scan = cb;
    while scan != 0 {
        let c_idx = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let Some(ca) = Action::from_index(c_idx, true) else {
            if is_opp {
                return false;
            }
            continue;
        };
        let mut next = *game;
        next.step_rl(reg, ca);
        if next.state.players[0].pile.len() != p0_pile
            || next.state.players[1].pile.len() != p1_pile
        {
            if is_opp {
                return false;
            }
            continue;
        }
        if next.state.is_terminal() {
            let win_ok = next.state.winner == observer
                && (next.state.rng == rng_before
                    || verify_rng_invariant_1ply_win(
                        reg, game, ca, 0, observer, p0_pile, p1_pile, rng_before,
                    ));
            if is_opp && !win_ok {
                return false;
            }
            if !is_opp && win_ok {
                return true;
            }
            continue;
        }
        if next.state.rng != rng_before {
            if is_opp {
                return false;
            }
            continue;
        }
        let wins = match next.state.waiting {
            WaitingV2::ChooseActive { who, .. } => exhaustive_ref_choose_active(
                reg, &next, observer, who, rem_depth, p0_pile, p1_pile, rng_before,
            ),
            WaitingV2::Action { who } if who == observer && rem_depth > 0 => {
                exhaustive_ref_lethal_dfs(reg, &next, observer, rem_depth).is_some()
            }
            _ => false,
        };
        if is_opp && !wins {
            return false;
        }
        if !is_opp && wins {
            return true;
        }
    }
    is_opp
}

fn exhaustive_ref_lethal_dfs(
    reg: &RegistryV2,
    game: &GameV2,
    observer: u8,
    rem_depth: usize,
) -> Option<usize> {
    if rem_depth == 0 || !matches!(game.state.waiting, WaitingV2::Action { who } if who == observer)
    {
        return None;
    }
    let opp = ((observer & 1) ^ 1) as usize;
    let opp_declared_end = game.state.players[opp].declared_end;
    let bits = game.legal_action_bits(reg);
    let p0_pile = game.state.players[0].pile.len();
    let p1_pile = game.state.players[1].pile.len();
    let rng_before = game.state.rng;
    let mut scan = bits;
    while scan != 0 {
        let idx = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if idx == IDX_DECLARE_END && !opp_declared_end {
            continue;
        }
        let Some(act) = Action::from_index(idx, false) else {
            continue;
        };
        let mut next = *game;
        next.step_rl(reg, act);
        if next.state.players[0].pile.len() != p0_pile
            || next.state.players[1].pile.len() != p1_pile
        {
            continue;
        }
        if next.state.is_terminal() {
            if next.state.winner == observer
                && (next.state.rng == rng_before
                    || verify_rng_invariant_1ply_win(
                        reg, game, act, 0, observer, p0_pile, p1_pile, rng_before,
                    ))
            {
                return Some(idx);
            }
            continue;
        }
        if next.state.rng != rng_before {
            continue;
        }
        let wins = match next.state.waiting {
            WaitingV2::ChooseActive { who, .. } => exhaustive_ref_choose_active(
                reg,
                &next,
                observer,
                who,
                rem_depth - 1,
                p0_pile,
                p1_pile,
                rng_before,
            ),
            WaitingV2::Action { who } if who == observer && rem_depth > 1 => {
                exhaustive_ref_lethal_dfs(reg, &next, observer, rem_depth - 1).is_some()
            }
            _ => false,
        };
        if wins {
            return Some(idx);
        }
    }
    None
}

fn make_hand_card(reg: &RegistryV2, game: &mut GameV2, oid: u32) -> CardInst {
    let didx = reg
        .find_entity(oid)
        .unwrap_or_else(|| panic!("missing entity {oid}"));
    let uid = game.state.alloc_uid();
    CardInst {
        uid,
        def_idx: didx,
        uninit_vars: false,
        vars: retaim_core::v2::primitives::compute_inserted_vars(
            reg.entities[usize::from(didx)].var_configs,
            None,
            &[],
            false,
        ),
        ..CardInst::default()
    }
}

#[test]
fn lethal_dfs_por_cdcl_matches_exhaustive_reference_with_zero_false_negatives() {
    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];

    // Build a diverse suite of synthetic combat puzzles (lethal & near-lethal)
    // at depth 4 where unbounded exhaustive DFS finishes instantaneously.
    let mut cases: Vec<(&str, GameV2, usize)> = Vec::new();

    // 1. 3-ply: Tune 2 distinct cards -> Diluc Searing Onslaught (3 Pyro) kills 3-HP opp.
    {
        let mut g = GameV2::new_game(
            reg,
            [1301, 1101, 1201],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            101,
        )
        .unwrap();
        g.state.phase = PhaseKind::Action;
        g.state.waiting = WaitingV2::Action { who: 0 };
        g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
        g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
        g.state.players[1].characters[0].hp = 3;
        g.state.players[1].characters[1].alive = false;
        g.state.players[1].characters[1].hp = 0;
        g.state.players[1].characters[2].alive = false;
        g.state.players[1].characters[2].hp = 0;
        g.state.players[0].dice = DicePoolV2::EMPTY;
        g.state.players[0].dice.add(DiceKind::Pyro, 1);
        g.state.players[0].dice.add(DiceKind::Cryo, 1);
        g.state.players[0].dice.add(DiceKind::Hydro, 1);
        g.state.players[0].hands.clear();
        for oid in [332004u32, 332004, 333008, 332006] {
            let c = make_hand_card(reg, &mut g, oid);
            g.state.players[0].hands.push(c);
        }
        g.state.players[0].invalidate_listen();
        cases.push(("2_tune_dup_and_distinct_lethal", g, 3));

        // 2. Near-lethal (4 HP vs 3 DMG skill): must return None in both!
        let mut g_miss = g;
        g_miss.state.players[1].characters[0].hp = 4;
        cases.push(("2_tune_near_lethal_miss", g_miss, 3));
    }

    // 3. 4-ply: Leave it to Me! -> Switch to Diluc -> Tune 1 -> Searing Onslaught lethal.
    {
        let mut g = GameV2::new_game(
            reg,
            [1101, 1301, 1201],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            102,
        )
        .unwrap();
        g.state.phase = PhaseKind::Action;
        g.state.waiting = WaitingV2::Action { who: 0 };
        g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
        g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
        g.state.players[1].characters[0].hp = 3;
        g.state.players[1].characters[1].alive = false;
        g.state.players[1].characters[1].hp = 0;
        g.state.players[1].characters[2].alive = false;
        g.state.players[1].characters[2].hp = 0;
        g.state.players[0].dice = DicePoolV2::EMPTY;
        g.state.players[0].dice.add(DiceKind::Pyro, 2);
        g.state.players[0].dice.add(DiceKind::Hydro, 1);
        g.state.players[0].dice.add(DiceKind::Geo, 1);
        g.state.players[0].hands.clear();
        for oid in [332005u32, 333008, 332006] {
            let c = make_hand_card(reg, &mut g, oid);
            g.state.players[0].hands.push(c);
        }
        g.state.players[0].invalidate_listen();
        cases.push(("fast_switch_tune_skill_4ply", g, 4));
    }

    // 4. Board with DiscardOrTuneCard listener support (322026) — verifies POR auto-disables cleanly.
    {
        let mut g = GameV2::new_game(
            reg,
            [1301, 1101, 1201],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            103,
        )
        .unwrap();
        g.state.phase = PhaseKind::Action;
        g.state.waiting = WaitingV2::Action { who: 0 };
        g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
        g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
        g.state.players[1].characters[0].hp = 3;
        g.state.players[1].characters[1].alive = false;
        g.state.players[1].characters[1].hp = 0;
        g.state.players[1].characters[2].alive = false;
        g.state.players[1].characters[2].hp = 0;
        g.state.players[0].dice = DicePoolV2::EMPTY;
        g.state.players[0].dice.add(DiceKind::Pyro, 1);
        g.state.players[0].dice.add(DiceKind::Cryo, 2);
        g.state.players[0].hands.clear();
        for oid in [332004u32, 333008, 332006] {
            let c = make_hand_card(reg, &mut g, oid);
            g.state.players[0].hands.push(c);
        }
        if let Some(sup_def) = reg.find_entity(322026) {
            let uid = g.state.alloc_uid();
            g.state.players[0]
                .supports
                .push(retaim_core::v2::state::SupportInst {
                    uid,
                    def_idx: sup_def,
                    vars: retaim_core::v2::primitives::compute_inserted_vars(
                        reg.entities[usize::from(sup_def)].var_configs,
                        None,
                        &[],
                        false,
                    ),
                    ..retaim_core::v2::state::SupportInst::default()
                });
        }
        g.state.players[0].invalidate_listen();
        assert!(
            has_tune_side_effect_listener(reg, &g.state, 0),
            "support 322026 must be detected as a tune side-effect listener"
        );
        cases.push(("discard_or_tune_listener_board", g, 3));
    }

    // 5. 0-dice dead-end (no 0-cost lethal): must prove dead immediately and match ref.
    {
        let mut g = GameV2::new_game(
            reg,
            [1301, 1101, 1201],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            104,
        )
        .unwrap();
        g.state.phase = PhaseKind::Action;
        g.state.waiting = WaitingV2::Action { who: 0 };
        g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
        g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
        g.state.players[0].dice = DicePoolV2::EMPTY;
        g.state.players[0].hands.clear();
        g.state.players[0].invalidate_listen();
        cases.push(("zero_dice_dead_end", g, 4));
    }

    // 6. ∀ ChooseActive forced lethal (2 alive 1-HP opp chars, opp declared end, Diluc 6 Pyro dice).
    {
        let mut g = GameV2::new_game(
            reg,
            [1301, 1101, 1201],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            105,
        )
        .unwrap();
        g.state.phase = PhaseKind::Action;
        g.state.waiting = WaitingV2::Action { who: 0 };
        g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
        g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
        g.state.players[1].declared_end = true;
        g.state.players[1].characters[0].hp = 2;
        g.state.players[1].characters[1].hp = 2;
        g.state.players[1].characters[2].alive = false;
        g.state.players[1].characters[2].hp = 0;
        g.state.players[0].dice = DicePoolV2::EMPTY;
        g.state.players[0].dice.add(DiceKind::Pyro, 5);
        g.state.players[0].dice.add(DiceKind::Cryo, 1);
        g.state.players[0].hands.clear();
        let c = make_hand_card(reg, &mut g, 333008);
        g.state.players[0].hands.push(c);
        g.state.players[0].invalidate_listen();
        cases.push(("choose_active_tune_kill_3ply", g, 3));
    }

    // 7. Reverse-order unequippable weapon fodder (`311503` before `311403`) to verify monotone
    //    fodder dedup + POR has zero false negatives regardless of hand ordering.
    {
        let mut g = GameV2::new_game(
            reg,
            [1301, 1101, 1201],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            106,
        )
        .unwrap();
        g.state.phase = PhaseKind::Action;
        g.state.waiting = WaitingV2::Action { who: 0 };
        g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
        g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
        g.state.players[1].characters[0].hp = 3;
        g.state.players[1].characters[1].alive = false;
        g.state.players[1].characters[1].hp = 0;
        g.state.players[1].characters[2].alive = false;
        g.state.players[1].characters[2].hp = 0;
        g.state.players[0].dice = DicePoolV2::EMPTY;
        g.state.players[0].dice.add(DiceKind::Pyro, 1);
        g.state.players[0].dice.add(DiceKind::Hydro, 2);
        g.state.players[0].hands.clear();
        for oid in [311503u32, 311403] {
            let c = make_hand_card(reg, &mut g, oid);
            g.state.players[0].hands.push(c);
        }
        g.state.players[0].invalidate_listen();
        cases.push(("reverse_order_fodder_2tune_lethal", g, 3));
    }

    for (name, g, max_d) in cases {
        let bits = g.legal_action_bits(reg);
        let ref_res = exhaustive_ref_lethal_dfs(reg, &g, 0, max_d);
        let por_res =
            iterative_deepening_lethal_dfs_bounded(reg, &g, 0, bits, None, max_d, 1024, 500);
        assert_eq!(
            por_res.is_some(),
            ref_res.is_some(),
            "case `{name}`: POR+CDCL ({por_res:?}) disagreed with exhaustive reference ({ref_res:?})"
        );
        if let Some(a) = por_res {
            assert_ne!(
                (bits >> a) & 1,
                0,
                "case `{name}` returned illegal action {a}"
            );
        }
    }
}

#[test]
fn lethal_dfs_finds_7_and_8_ply_lethals_that_depth6_misses() {
    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];

    // Construct an exact 8-ply lethal line:
    // Active Ganyu (slot 0), standby Diluc (slot 1, 3/3 Energy, Dawn costs 4 Pyro = 8 DMG).
    // Opponent has 1 alive char at 10 HP (so Dawn alone = 8 DMG is NOT lethal; must also
    // play Adeptus' Temptation (+3 Burst DMG = 11 DMG)!).
    // Hand: Leave it to Me! (332005, 0 dice), Adeptus' Temptation (333002, 2 dice),
    //       plus 4 distinct non-playable/tunable cards (4 tunes needed to build 4 Pyro dice!).
    // Starting dice: 7 non-Pyro dice (3 Hydro, 2 Electro, 2 Geo) -> 0 Pyro!
    // Exact 8-ply line:
    //   1. Leave it to Me! (0 dice -> next Switch is fast)
    //   2. Switch to Diluc (1 die -> 6 non-Pyro left)
    //   3..6. Tune 4 cards (4 non-Pyro -> 4 Pyro; 2 non-Pyro remain)
    //   7. Adeptus' Temptation on Diluc (2 non-Pyro -> +3 Burst DMG)
    //   8. Diluc Burst Dawn (4 Pyro -> 11 DMG kills 10 HP opp!)
    let mut g8 = GameV2::new_game(
        reg,
        [1101, 1301, 1201],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        2026,
    )
    .unwrap();
    g8.state.phase = PhaseKind::Action;
    g8.state.waiting = WaitingV2::Action { who: 0 };
    g8.state.players[0].active_char_uid = g8.state.players[0].characters[0].uid;
    g8.state.players[0].characters[1].energy = 3; // Diluc full energy for Dawn (4 Pyro, 8 DMG)
    g8.state.players[1].active_char_uid = g8.state.players[1].characters[0].uid;
    g8.state.players[1].characters[0].hp = 10;
    g8.state.players[1].characters[1].alive = false;
    g8.state.players[1].characters[1].hp = 0;
    g8.state.players[1].characters[2].alive = false;
    g8.state.players[1].characters[2].hp = 0;
    g8.state.players[0].dice = DicePoolV2::EMPTY;
    g8.state.players[0].dice.add(DiceKind::Hydro, 3);
    g8.state.players[0].dice.add(DiceKind::Electro, 2);
    g8.state.players[0].dice.add(DiceKind::Geo, 2);
    g8.state.players[0].hands.clear();
    // 2x2 realistic deck copies of unequippable Polearm/Sword weapons +
    // Leave it to Me! (332006) + Adeptus' Temptation (333002).
    for oid in [332006u32, 333002, 311403, 311403, 311503, 311503] {
        let c = make_hand_card(reg, &mut g8, oid);
        g8.state.players[0].hands.push(c);
    }
    g8.state.players[0].invalidate_listen();
    let bits8 = g8.legal_action_bits(reg);

    // Legacy depth=6 MUST miss this 8-ply lethal!
    assert_eq!(
        iterative_deepening_lethal_dfs_bounded(reg, &g8, 0, bits8, None, 6, 512, 100),
        None,
        "legacy depth=6 must NOT find an exact 8-ply lethal"
    );

    // 7-ply variant with ALL 4 DISTINCT unequippable cards (opp HP = 8, no Adeptus' Temptation):
    //   Leave it to Me! (332006) + Switch + 4 Tunes + Dawn = 7 plies!
    let mut g7 = g8;
    g7.state.players[1].characters[0].hp = 8;
    g7.state.players[0].dice = DicePoolV2::EMPTY;
    g7.state.players[0].dice.add(DiceKind::Hydro, 2);
    g7.state.players[0].dice.add(DiceKind::Electro, 2);
    g7.state.players[0].dice.add(DiceKind::Geo, 1);
    g7.state.players[0].hands.clear();
    for oid in [332006u32, 311402, 311403, 311502, 311503] {
        let c = make_hand_card(reg, &mut g7, oid);
        g7.state.players[0].hands.push(c);
    }
    g7.state.players[0].invalidate_listen();
    let bits7 = g7.legal_action_bits(reg);
    assert_eq!(
        iterative_deepening_lethal_dfs_bounded(reg, &g7, 0, bits7, None, 6, 512, 100),
        None,
        "legacy depth=6 must NOT find an exact 7-ply lethal"
    );

    let t0 = Instant::now();
    let kill7 = if cfg!(debug_assertions) {
        // Unoptimized debug CI runners can exceed 10ms wall-clock even with identical depth/nodes.
        iterative_deepening_lethal_dfs_bounded(
            reg,
            &g7,
            0,
            bits7,
            None,
            LETHAL_DFS_MAX_DEPTH,
            LETHAL_DFS_MAX_NODES,
            250,
        )
    } else {
        iterative_deepening_lethal_dfs(reg, &g7, 0, bits7, None)
    };
    let dt7 = t0.elapsed();
    assert!(
        kill7.is_some(),
        "A5 POR+CDCL lethal DFS must find the 7-ply lethal (elapsed={dt7:?})"
    );

    let t1 = Instant::now();
    let kill8 = if cfg!(debug_assertions) {
        iterative_deepening_lethal_dfs_bounded(
            reg,
            &g8,
            0,
            bits8,
            None,
            LETHAL_DFS_MAX_DEPTH,
            LETHAL_DFS_MAX_NODES,
            250,
        )
    } else {
        iterative_deepening_lethal_dfs(reg, &g8, 0, bits8, None)
    };
    let dt8 = t1.elapsed();
    assert!(
        kill8.is_some(),
        "A5 POR+CDCL lethal DFS must find the 8-ply lethal (elapsed={dt8:?})"
    );
    let line = find_forced_lethal_line(
        reg,
        &g8,
        0,
        9,
        1024,
        if cfg!(debug_assertions) { 250 } else { 50 },
    );
    assert!(
        matches!(line, Some((d, ref pv)) if (1..=9).contains(&d) && !pv.is_empty()),
        "find_forced_lethal_line must return (depth, non-empty pv) on 8-ply lethal: {line:?}"
    );
    let g_start = GameV2::new_game(
        reg,
        [1101, 1301, 1201],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        42,
    )
    .unwrap();
    assert!(find_forced_lethal_line(reg, &g_start, 0, 9, 1024, 20).is_none());
    // Verify strict <= 10 ms wall-clock budget in release builds (debug builds are ~10x slower).
    if !cfg!(debug_assertions) {
        assert!(
            dt7 <= Duration::from_millis(LETHAL_DFS_TIME_CAP_MS),
            "7-ply lethal exceeded 10ms cap: {dt7:?}"
        );
        assert!(
            dt8 <= Duration::from_millis(LETHAL_DFS_TIME_CAP_MS),
            "8-ply lethal exceeded 10ms cap: {dt8:?}"
        );
    }
}

#[test]
fn mg_round_cutoff_treats_next_round_as_leaf_without_expanding() {
    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        77,
    )
    .unwrap();
    game.state.phase = PhaseKind::Action;
    game.state.round = 1;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
    game.state.players[1].declared_end = true; // DeclareEnd by P0 ends Round 1 -> Round 2!
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 4);

    let root_bits = game.legal_action_bits(reg);
    let lp = [0.0f32; ACTION_SPACE_SIZE];

    // Baseline (`mg_round_cutoff = false`): creates a Round-2 child node in SoTree.
    let mut tree_off = SoTree::new(0, 16);
    tree_off.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
    let root_ei_off = tree_off
        .find_root_edge(IDX_DECLARE_END)
        .expect("DeclareEnd edge");
    let mut g_off = game;
    let mut path = Vec::new();
    let mut stats = SearchStats::default();
    let (ln_off, _, term_off, _) = tree_off
        .descend_from_root_edge_inner(
            reg,
            &mut g_off,
            root_ei_off,
            0,
            1.5,
            &mut path,
            true,
            false,
            false,
            1,
            false,
            0.0,
            false,
            &mut stats,
        )
        .expect("baseline descent");
    assert!(term_off.is_none());
    assert!(
        g_off.state.round > 1,
        "DeclareEnd when opp declared_end must advance to round 2"
    );
    assert!(
        ln_off.is_some(),
        "mg_round_cutoff=false must create a child node for Round 2"
    );
    assert_eq!(tree_off.nodes.len(), 2);

    // Enabled (`mg_round_cutoff = true`): stops immediately as a round-boundary leaf (`None`)!
    let mut tree_on = SoTree::new(0, 16);
    tree_on.expand_node(0, 0, reg, &game.state, &lp, root_bits, 0.0);
    let root_ei_on = tree_on
        .find_root_edge(IDX_DECLARE_END)
        .expect("DeclareEnd edge");
    let mut g_on = game;
    let (ln_on, _, term_on, _) = tree_on
        .descend_from_root_edge_inner(
            reg, &mut g_on, root_ei_on, 0, 1.5, &mut path, true, false, false, 1, true, 0.0, false,
            &mut stats,
        )
        .expect("mg_round_cutoff descent");
    assert!(term_on.is_none());
    assert!(g_on.state.round > 1);
    assert!(
        ln_on.is_none(),
        "mg_round_cutoff=true must return leaf_node=None on round crossing"
    );
    assert_eq!(
        tree_on.nodes.len(),
        1,
        "mg_round_cutoff=true must NOT allocate a Round-2 SoNode"
    );
}

#[test]
fn mg_round_cutoff_does_not_truncate_round_zero_init_actives() {
    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        78,
    )
    .unwrap();
    let _ = game.step_rl(reg, Action::SwitchHands(0)); // player 0 keep hand
    let _ = game.step_rl(reg, Action::SwitchHands(0)); // player 1 keep hand -> InitActives
    let _ = game.step_rl(reg, Action::ChooseActive(0)); // player 0 chooses char 0
    assert_eq!(game.state.phase, PhaseKind::InitActives);
    assert_eq!(game.state.round, 0);
    assert_eq!(
        game.state.waiting,
        WaitingV2::ChooseActive {
            who: 1,
            is_init: true,
        }
    );

    let root_bits = game.legal_action_bits(reg);
    let lp = [0.0f32; ACTION_SPACE_SIZE];
    let mut tree = SoTree::new(1, 16);
    tree.expand_node(0, 1, reg, &game.state, &lp, root_bits, 0.0);
    let root_ei = tree.find_root_edge(0).expect("ChooseActive(0) edge");
    let mut g = game;
    let mut path = Vec::new();
    let mut stats = SearchStats::default();
    let (leaf_node, _, term, _) = tree
        .descend_from_root_edge_inner(
            reg, &mut g, root_ei, 1, 1.5, &mut path, true, false, false, 0, true, 0.0, false,
            &mut stats,
        )
        .expect("R0 InitActives descent");
    assert!(term.is_none());
    assert!(
        g.state.round >= 1,
        "InitActives switch should advance round 0 -> 1"
    );
    assert!(
        leaf_node.is_some(),
        "mg_round_cutoff=true must NOT truncate root_round=0 at 1-ply"
    );
    assert_eq!(tree.nodes.len(), 2);
}

#[test]
fn pub_infoset_hash_has_zero_hidden_info_leak() {
    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut g = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        42,
    )
    .unwrap();
    g.state.phase = PhaseKind::Action;
    g.state.round = 2;
    g.state.waiting = WaitingV2::Action { who: 0 };
    g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
    g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
    g.state.players[1].dice = DicePoolV2::EMPTY;
    g.state.players[1].dice.add(DiceKind::Cryo, 4);
    g.state.players[1].dice.add(DiceKind::Hydro, 2);

    let h_base = pub_infoset_hash(reg, &g.state, 0);

    // Mutate ALL hidden opponent info + observer own draw pile order: hash MUST stay identical!
    let mut g_mut = g;
    let alt_card = reg.find_entity(332005).unwrap();
    let alt_card2 = reg.find_entity(333008).unwrap();
    for hc in g_mut.state.players[1].hands.as_mut_slice() {
        hc.def_idx = alt_card;
        hc.is_revealed = false;
        hc.not_initial = true;
        hc.vars = [9, 8, 7, 6];
    }
    for pc in g_mut.state.players[1].pile.as_mut_slice() {
        pc.def_idx = alt_card2;
    }
    g_mut.state.players[1].initial_pile_defs.clear();
    // Change opponent hidden dice faces while preserving `total() == 6`:
    g_mut.state.players[1].dice = DicePoolV2::EMPTY;
    g_mut.state.players[1].dice.add(DiceKind::Pyro, 5);
    g_mut.state.players[1].dice.add(DiceKind::OmniOrAligned, 1);
    // Mutate opponent `non_initial_played` (hidden):
    g_mut.state.extensions.non_initial_played[1].push(alt_card);
    // Reverse observer's own hidden draw pile:
    g_mut.state.players[0].pile.as_mut_slice().reverse();

    let h_mut = pub_infoset_hash(reg, &g_mut.state, 0);
    assert_eq!(
        h_base, h_mut,
        "pub_infoset_hash leaked hidden opponent cards/dice/pile or own pile order!"
    );

    // Mutating a PUBLIC field (opp dice total or opp HP) MUST change the hash!
    let mut g_pub = g;
    g_pub.state.players[1].dice.add(DiceKind::Pyro, 1);
    assert_ne!(
        h_base,
        pub_infoset_hash(reg, &g_pub.state, 0),
        "pub_infoset_hash must reflect public opponent dice total"
    );
}

#[test]
fn na_st_mpc_progressive_hedging_gates_and_pulls_toward_consensus() {
    let mut tree = SoTree::new(0, 16);
    let k_a = SemanticMoveKey::pack(1, 10, 0, 0);
    let k_b = SemanticMoveKey::pack(1, 11, 1, 0);
    let legal_reps = [(k_a, 3u8, 0u8), (k_b, 4u8, 0u8)];
    let ih = 0x1234_5678_9abc_def0u64;

    // Create 5 particle-partitioned observer nodes (`pid = 0..5`) sharing public infoset `ih`.
    // Particles 0..3 strongly prefer `k_a` (visits = [10, 0]); particle 4 prefers `k_b` (visits = [0, 10]).
    let mut node_ids = [0usize; 5];
    for (pid, slot) in node_ids.iter_mut().enumerate() {
        let e0 = tree.edges.len() as i32;
        let (va, vb) = if pid < 4 {
            (10u32, 0u32)
        } else {
            (0u32, 10u32)
        };
        tree.edges.push(SoEdge {
            key: k_a,
            action_idx: 3,
            sub_target: 0,
            prior: 0.5,
            prior_count: 1,
            visits: if pid < 3 { va } else { 2 }, // Start with only 3 qualifying particles!
            in_flight: 0,
            avail_count: 10,
            value_sum: 0.0,
            first_child: -1,
            next_edge: -1,
        });
        let e1 = tree.edges.len() as i32;
        tree.edges.push(SoEdge {
            key: k_b,
            action_idx: 4,
            sub_target: 0,
            prior: 0.5,
            prior_count: 1,
            visits: if pid < 4 { vb } else { 10 },
            in_flight: 0,
            avail_count: 10,
            value_sum: 0.0,
            first_child: -1,
            next_edge: e0,
        });
        let ni = tree.nodes.len();
        tree.nodes.push(SoNode {
            actor: 0,
            particle_id: pid as u8,
            expanded: true,
            in_flight_expand: false,
            is_action_prompt: false,
            round: 0,
            eval_value: 0.0,
            first_edge: e1,
            pub_infoset_hash: 0,
        });
        tree.register_observer_infoset(ni, ih);
        *slot = ni;
    }

    // Only 3 particles (0, 1, 2) have >= 3 visits when pid 3 has 2 and pid 4 has (0, 2) -> must gate OFF!
    let p4_e1 = tree.nodes[node_ids[4]].first_edge as usize;
    let p4_e0 = tree.edges[p4_e1].next_edge as usize;
    tree.edges[p4_e0].visits = 0;
    tree.edges[p4_e1].visits = 2;
    let mut deltas = [0.0f32; MAX_SEMANTIC_EDGES];
    assert!(
        !tree.compute_na_st_mpc_deltas(node_ids[4], &legal_reps, 0.5, &mut deltas),
        "NA-ST-MPC must gate OFF when fewer than 4 particles have visits >= 3"
    );

    // Now bump pid 3 to 10 visits and pid 4 to 10 visits -> 5 qualifying particles!
    let p3_e0 = tree.edges[tree.nodes[node_ids[3]].first_edge as usize].next_edge as usize;
    tree.edges[p3_e0].visits = 10;
    tree.edges[p4_e1].visits = 10;

    assert!(
        tree.compute_na_st_mpc_deltas(node_ids[4], &legal_reps, 0.5, &mut deltas),
        "NA-ST-MPC must activate when >= 4 particles have visits >= 3"
    );
    // Particle 4 over-visited `k_b` and under-visited `k_a` relative to consensus:
    // must get positive bonus for `k_a` and equal negative penalty for `k_b`!
    assert!(
        deltas[0] > 0.2,
        "expected positive consensus pull on k_a, got {}",
        deltas[0]
    );
    assert!(
        deltas[1] < -0.2,
        "expected negative divergence penalty on k_b, got {}",
        deltas[1]
    );
    assert!(
        (deltas[0] + deltas[1]).abs() < 1e-5,
        "NA-ST-MPC deltas must sum to 0 on simplex: {} + {}",
        deltas[0],
        deltas[1]
    );
}

#[test]
fn quantal_eps_pool_bounds_ev_loss_and_is_deterministic() {
    // Disabled (`eps == 0.0`) is a strict no-op.
    let finalists = [
        (3usize, 0.50f32, 32u32),
        (4usize, 0.48f32, 32u32),
        (67usize, 0.10f32, 16u32),
    ];
    assert_eq!(
        select_quantal_eps_pool_action(&finalists, 0.0, 42, 999),
        None
    );

    // Single visited finalist returns None.
    let one_vis = [(3usize, 0.50f32, 32u32), (4usize, 0.48f32, 0u32)];
    assert_eq!(
        select_quantal_eps_pool_action(&one_vis, 0.05, 42, 999),
        None
    );

    // Tight eps (0.01) excludes action 4 (gap = 0.02 > 0.01) -> only 1 eligible -> None.
    assert_eq!(
        select_quantal_eps_pool_action(&finalists, 0.01, 42, 999),
        None
    );

    // A 1-visit fluke with q=1.0 must never beat/enter the pool alongside a 100-visit finalist.
    let fluke = [(3usize, 1.00f32, 1u32), (4usize, 0.98f32, 100u32)];
    assert_eq!(select_quantal_eps_pool_action(&fluke, 0.05, 42, 999), None);
    // Low-visit finalist below max_v / 8 (= 12) is also excluded.
    let under_ratio = [(3usize, 1.00f32, 11u32), (4usize, 0.98f32, 100u32)];
    assert_eq!(
        select_quantal_eps_pool_action(&under_ratio, 0.05, 42, 999),
        None
    );

    // With eps = 0.05: actions 3 (0.50) and 4 (0.48) qualify; action 67 (0.10) is NEVER sampled!
    let mut c3 = 0usize;
    let mut c4 = 0usize;
    for s in 1u32..=2000 {
        let pick = select_quantal_eps_pool_action(&finalists, 0.05, s, 0xdead_beef)
            .expect("2 finalists within eps");
        // Determinism check for same `(seed, state_hash)`:
        assert_eq!(
            Some(pick),
            select_quantal_eps_pool_action(&finalists, 0.05, s, 0xdead_beef)
        );
        assert_ne!(
            pick.0, 67,
            "out-of-band low-EV action must NEVER be sampled"
        );
        if pick.0 == 3 {
            c3 += 1;
        } else if pick.0 == 4 {
            c4 += 1;
        }
    }
    // Theoretical weight ratio: w3 / w4 = 1 / exp(-0.02 / 0.025) = exp(0.8) ≈ 2.2255 -> p3 ≈ 69.0%.
    let p3 = (c3 as f64) / ((c3 + c4) as f64);
    assert!(
        (0.64..=0.74).contains(&p3),
        "expected quantal frequency p3 ≈ 0.690, got {p3:.3} (c3={c3}, c4={c4})"
    );
}

#[test]
fn default_belief_search_config_disables_all_a3_knobs_and_is_deterministic() {
    struct FlatEval;
    impl SearchEvaluator for FlatEval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for i in 0..ACTION_SPACE_SIZE {
                out[i] = if mask[i] > 0.5 {
                    -1.0
                } else {
                    f32::NEG_INFINITY
                };
            }
            out[ACTION_SPACE_SIZE] = 0.05;
            out
        }

        fn eval_leaves(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    row[i] = if mask[b * ACTION_SPACE_SIZE + i] > 0.5 {
                        -1.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                row[ACTION_SPACE_SIZE] = 0.05;
            }
            out
        }

        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_vec: &[f32],
            _mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
        }
    }

    let cfg = BeliefSearchConfig::default();
    assert!(!cfg.mg_round_cutoff);
    assert_eq!(cfg.na_st_mpc_rho, 0.0);
    assert_eq!(cfg.quantal_eps_pool, 0.0);
    assert_eq!(cfg.mps_prior_weight, 0.0);
    assert!(cfg.mps_prior_path.is_none());

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        42,
    )
    .unwrap();
    game.state.phase = PhaseKind::Action;
    game.state.round = 1;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 6);
    game.state.players[1].dice = DicePoolV2::EMPTY;
    game.state.players[1].dice.add(DiceKind::OmniOrAligned, 6);

    let base_cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 4,
        max_considered_actions: 4,
        ..BeliefSearchConfig::default()
    };
    let d1 = belief_puct_search_blind_detailed_with_eval(
        reg,
        &game,
        &FlatEval,
        base_cfg.clone(),
        123,
        None,
        None,
        None,
    );
    let d2 = belief_puct_search_blind_detailed_with_eval(
        reg,
        &game,
        &FlatEval,
        base_cfg.clone(),
        123,
        None,
        None,
        None,
    );
    assert_eq!(d1.action_idx, d2.action_idx);
    assert_eq!(d1.best_q.to_bits(), d2.best_q.to_bits());
    assert_eq!(d1.sims_used, d2.sims_used);
    assert_eq!(d1.unique_evals, d2.unique_evals);
    assert_eq!(
        d1.stats.na_st_mpc_fired, 0,
        "na_st_mpc_fired must stay 0 when na_st_mpc_rho == 0.0"
    );

    // End-to-end smoke with all three A3 knobs enabled simultaneously.
    let a3_cfg = BeliefSearchConfig {
        mg_round_cutoff: true,
        na_st_mpc_rho: 0.25,
        quantal_eps_pool: 0.05,
        ..base_cfg
    };
    let d_a3 = belief_puct_search_blind_detailed_with_eval(
        reg, &game, &FlatEval, a3_cfg, 123, None, None, None,
    );
    let bits = game.legal_action_bits(reg);
    assert_ne!((bits >> d_a3.action_idx) & 1, 0);
    assert!(d_a3.sims_used > 0);

    // Dedicated firing test: with >= 4 particle worlds and sufficient per-world sims,
    // observer-partitioned nodes at depth >= 2 must trigger NA-ST-MPC and increment `na_st_mpc_fired`.
    let na_fire_cfg = BeliefSearchConfig {
        num_worlds: 8,
        sims_per_world: 24,
        max_considered_actions: 8,
        na_st_mpc_rho: 0.25,
        ..BeliefSearchConfig::default()
    };
    let d_na_fire = belief_puct_search_blind_detailed_with_eval(
        reg,
        &game,
        &FlatEval,
        na_fire_cfg,
        123,
        None,
        None,
        None,
    );
    assert!(
        d_na_fire.stats.na_st_mpc_fired > 0,
        "na_st_mpc_fired must increment when na_st_mpc_rho > 0.0 activates across >= 4 particles"
    );
}

#[test]
fn def_guard_ignores_unpinned_belief_dice() {
    let reg = &retaim_core::REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1301, 1201, 1101],
        &deck,
        retaim_core::v2::state::GameConfigV2::default(),
        42,
    )
    .unwrap();
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.round = 2;
    // Observer's active char is at 2 HP (lethal range if opponent had 3 Pyro/Omni dice).
    game.state.players[0].characters[0].hp = 2;
    game.state.players[0].characters[1].alive = false;
    game.state.players[0].characters[1].hp = 0;
    game.state.players[0].characters[2].alive = false;
    game.state.players[0].characters[2].hp = 0;
    // Give opponent 8 dice total, but 0 pinned in `min_known_dice`, while `root_belief`
    // strongly suggests 100% Omni dice. Fixed def_guard must NOT hallucinate opp lethal.
    game.state.players[1].dice = DicePoolV2::EMPTY;
    game.state.players[1].dice.add(DiceKind::OmniOrAligned, 8);
    let mut belief = [0.0f32; PRIVILEGED_DIM];
    belief[7] = 1.0;
    let ev_unpinned = OppDeckEvidence {
        min_known_dice: [0u8; 8],
        ..OppDeckEvidence::default()
    };
    let cands = [(IDX_DECLARE_END, 0usize)];
    let (verdicts_unpinned, _, _) = find_defensive_opp_lethal_candidates_tracked(
        reg,
        &game,
        0,
        &belief,
        &cands,
        None,
        Some(&ev_unpinned),
    );
    assert_ne!(
        verdicts_unpinned[0],
        DefGuardVerdict::OppLethal,
        "unpinned belief dice must NOT trigger hard def_guard OppLethal veto"
    );
}

#[test]
fn advance_interior_reroll_steps_to_action_phase() {
    let reg = &retaim_core::REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        retaim_core::v2::state::GameConfigV2 {
            always_omni: false,
            ..retaim_core::v2::state::GameConfigV2::default()
        },
        99,
    )
    .unwrap();
    game.step_rl(reg, Action::SwitchHands(0));
    game.step_rl(reg, Action::SwitchHands(0));
    game.step_rl(reg, Action::ChooseActive(0));
    game.step_rl(reg, Action::ChooseActive(0));
    assert!(matches!(game.state.waiting, WaitingV2::RerollDice { .. }));
    let bits = advance_interior_forced_and_reroll(reg, &mut game);
    assert!(
        matches!(game.state.waiting, WaitingV2::Action { .. }),
        "interior reroll resolver must land cleanly on Action phase, got {:?}",
        game.state.waiting
    );
    assert!(bits != 0);
}

#[test]
fn pick_interior_reroll_keeps_active_elem_and_pairs() {
    let reg = &retaim_core::REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        retaim_core::v2::state::GameConfigV2 {
            always_omni: false,
            ..retaim_core::v2::state::GameConfigV2::default()
        },
        99,
    )
    .unwrap();
    game.step_rl(reg, Action::SwitchHands(0));
    game.step_rl(reg, Action::SwitchHands(0));
    game.step_rl(reg, Action::ChooseActive(0));
    game.step_rl(reg, Action::ChooseActive(0));
    let who = match game.state.waiting {
        WaitingV2::RerollDice { who, .. } => who,
        other => panic!("expected RerollDice, got {other:?}"),
    };
    let active_elem = {
        let p = &game.state.players[who as usize];
        let ac = p
            .characters
            .iter()
            .find(|c| c.uid == p.active_char_uid && c.alive)
            .unwrap();
        tag_bit::element_from_tags(reg.characters[ac.def_idx as usize].tags) as usize
    };
    let pair_elem = ((active_elem % 7) + 1) as u8;
    let mut pool = DicePoolV2::EMPTY;
    pool.add(DiceKind::from_u8(active_elem as u8), 2);
    pool.add(DiceKind::from_u8(pair_elem), 2);
    let mut singles = 0u8;
    for e in 1..=7u8 {
        if usize::from(e) != active_elem && e != pair_elem && singles < 4 {
            pool.add(DiceKind::from_u8(e), 1);
            singles += 1;
        }
    }
    game.state.players[who as usize].dice = pool;
    let bits = game.legal_action_bits(reg);
    let ra = pick_interior_reroll_action(reg, &game, bits).expect("reroll action");
    let preset = (ra - IDX_REROLL_BASE) as u8;
    let keep_mask = reroll_preset_to_keep_mask_v2(reg, &game.state, who, preset);
    assert_ne!(
        keep_mask & (1u8 << (active_elem - 1)),
        0,
        "interior reroll must KEEP active element {active_elem}, got keep_mask={keep_mask:#b}"
    );
    assert_ne!(
        keep_mask & (1u8 << (pair_elem - 1)),
        0,
        "interior reroll must KEEP standby teammate pair {pair_elem}, got keep_mask={keep_mask:#b}"
    );
}

#[test]
fn pick_interior_reroll_rerolls_off_element_pairs() {
    let reg = &retaim_core::REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        retaim_core::v2::state::GameConfigV2 {
            always_omni: false,
            ..retaim_core::v2::state::GameConfigV2::default()
        },
        99,
    )
    .unwrap();
    game.step_rl(reg, Action::SwitchHands(0));
    game.step_rl(reg, Action::SwitchHands(0));
    game.step_rl(reg, Action::ChooseActive(0));
    game.step_rl(reg, Action::ChooseActive(0));
    let who = match game.state.waiting {
        WaitingV2::RerollDice { who, .. } => who,
        other => panic!("expected RerollDice, got {other:?}"),
    };
    let (active_elem, team_mask) = {
        let p = &game.state.players[who as usize];
        let ac = p
            .characters
            .iter()
            .find(|c| c.uid == p.active_char_uid && c.alive)
            .unwrap();
        let active = tag_bit::element_from_tags(reg.characters[ac.def_idx as usize].tags) as usize;
        let mut mask = 0u8;
        for c in &p.characters {
            if c.alive {
                let e =
                    tag_bit::element_from_tags(reg.characters[c.def_idx as usize].tags) as usize;
                if (1..=7).contains(&e) {
                    mask |= 1u8 << (e - 1);
                }
            }
        }
        (active, mask)
    };
    let off_pair_elem = (1..=7u8)
        .find(|&e| (team_mask & (1u8 << (e - 1))) == 0)
        .expect("team must leave at least one off-element");
    let mut pool = DicePoolV2::EMPTY;
    pool.add(DiceKind::from_u8(active_elem as u8), 2);
    pool.add(DiceKind::from_u8(off_pair_elem), 2);
    let mut singles = 0u8;
    for e in 1..=7u8 {
        if usize::from(e) != active_elem && e != off_pair_elem && singles < 4 {
            pool.add(DiceKind::from_u8(e), 1);
            singles += 1;
        }
    }
    game.state.players[who as usize].dice = pool;
    let bits = game.legal_action_bits(reg);
    let ra = pick_interior_reroll_action(reg, &game, bits).expect("reroll action");
    let preset = (ra - IDX_REROLL_BASE) as u8;
    let keep_mask = reroll_preset_to_keep_mask_v2(reg, &game.state, who, preset);
    assert_ne!(
        keep_mask & (1u8 << (active_elem - 1)),
        0,
        "interior reroll must KEEP active element {active_elem}, got keep_mask={keep_mask:#b}"
    );
    assert_eq!(
        keep_mask & (1u8 << (off_pair_elem - 1)),
        0,
        "interior reroll must REROLL off-element pair {off_pair_elem}, got keep_mask={keep_mask:#b}"
    );
}

#[test]
fn unique_evals_reports_per_rpc_not_cumulative_cache_len() {
    struct DummyEval;
    impl SearchEvaluator for DummyEval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for i in 0..ACTION_SPACE_SIZE {
                out[i] = if mask[i] > 0.5 {
                    0.0
                } else {
                    f32::NEG_INFINITY
                };
            }
            out[ACTION_SPACE_SIZE] = 0.1;
            out
        }
        fn eval_leaves(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let stride = ACTION_SPACE_SIZE + 1;
            let mut out = vec![0.0f32; bsz * stride];
            for b in 0..bsz {
                let row_m = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                for i in 0..ACTION_SPACE_SIZE {
                    out[b * stride + i] = if row_m[i] > 0.5 {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                out[b * stride + ACTION_SPACE_SIZE] = 0.1;
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_v: &[f32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let stride = ACTION_SPACE_SIZE + 2;
            let mut out = vec![0.0f32; bsz * stride];
            for b in 0..bsz {
                let row_m = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                for i in 0..ACTION_SPACE_SIZE {
                    out[b * stride + i] = if row_m[i] > 0.5 {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                out[b * stride + ACTION_SPACE_SIZE] = 0.1;
                out[b * stride + ACTION_SPACE_SIZE + 1] = 0.1;
            }
            out
        }
    }
    let reg = &retaim_core::REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        retaim_core::v2::state::GameConfigV2::default(),
        42,
    )
    .unwrap();
    game.step_rl(reg, Action::SwitchHands(0));
    game.step_rl(reg, Action::SwitchHands(0));
    game.step_rl(reg, Action::ChooseActive(0));
    game.step_rl(reg, Action::ChooseActive(0));
    let mut cache = MatchEvalCache::with_capacity(128);
    let cfg = BeliefSearchConfig {
        num_worlds: 2,
        sims_per_world: 4,
        max_considered_actions: 4,
        ..BeliefSearchConfig::default()
    };
    let d1 = belief_puct_search_detailed_masked_with_evidence_eval_cache(
        reg,
        &game,
        &DummyEval,
        cfg.clone(),
        1,
        None,
        None,
        None,
        Some(&mut cache),
    );
    let cache_len_after_1 = cache.len();
    assert!(cache_len_after_1 >= 2);
    assert_eq!(d1.unique_evals, cache_len_after_1);

    let d2 = belief_puct_search_detailed_masked_with_evidence_eval_cache(
        reg,
        &game,
        &DummyEval,
        cfg,
        1,
        None,
        None,
        None,
        Some(&mut cache),
    );
    assert_eq!(
        d2.unique_evals,
        1,
        "second identical RPC hitting MatchEvalCache must report only root eval (1), not cumulative cache len ({})",
        cache.len()
    );
}

#[test]
fn blind_exit_target_simplex_symmetry_stochastic_and_zero_leak() {
    struct BiasEval;
    impl SearchEvaluator for BiasEval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            let mut cnt = 0usize;
            for (i, &m) in mask.iter().enumerate() {
                if m > 0.5 {
                    out[i] = -((i % 5) as f32) * 0.25;
                    cnt += 1;
                } else {
                    out[i] = -1e9;
                }
            }
            let max_l = out[..ACTION_SPACE_SIZE]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum_e: f32 = mask
                .iter()
                .enumerate()
                .filter(|&(_, &m)| m > 0.5)
                .map(|(i, _)| (out[i] - max_l).exp())
                .sum();
            let lse = max_l + sum_e.max(1e-9).ln();
            if cnt > 0 {
                for (i, &m) in mask.iter().enumerate() {
                    out[i] = if m > 0.5 { out[i] - lse } else { -1e9 };
                }
            }
            out[ACTION_SPACE_SIZE] = 0.15;
            out
        }

        fn eval_leaves(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for r in 0..bsz {
                let mrow = &mask[r * ACTION_SPACE_SIZE..(r + 1) * ACTION_SPACE_SIZE];
                let orow = &mut out[r * LEAVES_STRIDE..(r + 1) * LEAVES_STRIDE];
                let n_leg = mrow.iter().filter(|&&m| m > 0.5).count().max(1);
                let lp = -(n_leg as f32).ln();
                for (i, &m) in mrow.iter().enumerate() {
                    orow[i] = if m > 0.5 { lp } else { -1e9 };
                }
                orow[ACTION_SPACE_SIZE] = ((r as f32) * 0.07).sin() * 0.4;
            }
            out
        }

        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_v: &[f32],
            _mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
        }
    }

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        77,
    )
    .unwrap();
    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 4,
        max_considered_actions: 6,
        disable_def_guard: true,
        max_lethal_depth: 5,
        ..BeliefSearchConfig::default()
    };

    // 1. Stochastic mulligan root must set policy_valid = false and sum to 1.0 over legal bits.
    let mull_t = belief_puct_search_blind_exit_with_eval_cache(
        reg,
        &game,
        &BiasEval,
        cfg.clone(),
        11,
        1.25,
        None,
    );
    assert!(!mull_t.policy_valid);
    let mull_sum: f32 = mull_t.pi_exit.iter().sum();
    assert!((mull_sum - 1.0).abs() < 1e-4, "mull sum={mull_sum}");

    // Advance to an Action phase decision.
    game.step_rl(reg, Action::SwitchHands(0));
    game.step_rl(reg, Action::SwitchHands(0));
    game.step_rl(reg, Action::ChooseActive(0));
    game.step_rl(reg, Action::ChooseActive(0));
    let mut guard = 0;
    while matches!(game.state.waiting, WaitingV2::RerollDice { .. }) && guard < 8 {
        let bits_r = game.legal_action_bits(reg);
        let a_r = bits_r.trailing_zeros() as usize;
        if let Some(act) = Action::from_index(a_r, game.state.waiting.is_choose_active()) {
            game.step_rl(reg, act);
        }
        guard += 1;
    }
    let obs_actor = game.state.current_actor().unwrap();
    let opp = ((obs_actor & 1) ^ 1) as usize;
    let bits = game.legal_action_bits(reg);

    let t1 = belief_puct_search_blind_exit_with_eval_cache(
        reg,
        &game,
        &BiasEval,
        cfg.clone(),
        123,
        1.25,
        None,
    );
    assert!(t1.policy_valid);
    assert!((-1.0..=1.0).contains(&t1.v_mix));
    let sum_pi: f32 = t1.pi_exit.iter().sum();
    assert!((sum_pi - 1.0).abs() < 1e-4, "pi_exit sum={sum_pi}");
    for (a, &p) in t1.pi_exit.iter().enumerate() {
        if ((bits >> a) & 1) == 0 {
            assert_eq!(p, 0.0, "illegal action {a} got nonzero prob");
        }
    }

    // 2. Zero-leak invariance: mutate opponent hidden hand & pile cards completely.
    let mut g_pert = game;
    let alt_oid = 332020u32;
    if let Some(alt_def) = reg.find_entity(alt_oid) {
        let p_opp = &mut g_pert.state.players[opp];
        for hi in p_opp.hands.as_mut_slice() {
            hi.def_idx = alt_def;
        }
        for pi in p_opp.pile.as_mut_slice() {
            pi.def_idx = alt_def;
        }
        for ip in p_opp.initial_pile_defs.as_mut_slice() {
            *ip = alt_def;
        }
    }
    let t2 = belief_puct_search_blind_exit_with_eval_cache(
        reg, &g_pert, &BiasEval, cfg, 123, 1.25, None,
    );
    assert_eq!(t1.decision.action_idx, t2.decision.action_idx);
    assert_eq!(t1.v_mix.to_bits(), t2.v_mix.to_bits());
    for a in 0..ACTION_SPACE_SIZE {
        assert_eq!(t1.pi_exit[a].to_bits(), t2.pi_exit[a].to_bits());
    }
}

#[test]
fn large_gpu_wave_does_not_starve_budget_on_skipped_inflight() {
    struct LargeWaveEval;
    impl SearchEvaluator for LargeWaveEval {
        fn prefers_large_gpu_waves(&self) -> bool {
            true
        }
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for i in 0..ACTION_SPACE_SIZE {
                out[i] = if mask[i] > 0.5 { 0.0 } else { -1e9 };
            }
            out[ACTION_SPACE_SIZE] = 0.05;
            out
        }
        fn eval_leaves(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                for i in 0..ACTION_SPACE_SIZE {
                    let m = mask[b * ACTION_SPACE_SIZE + i];
                    out[b * LEAVES_STRIDE + i] = if m > 0.5 { 0.0 } else { -1e9 };
                }
                out[b * LEAVES_STRIDE + ACTION_SPACE_SIZE] = 0.0;
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_v: &[f32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            for b in 0..bsz {
                for i in 0..ACTION_SPACE_SIZE {
                    let m = mask[b * ACTION_SPACE_SIZE + i];
                    out[b * LEAVES_ORACLE_STRIDE + i] = if m > 0.5 { 0.0 } else { -1e9 };
                }
            }
            out
        }
    }

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1301, 1201],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        2026,
    )
    .unwrap();
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
    game.state.players[0].invalidate_listen();

    let cfg = BeliefSearchConfig {
        num_worlds: 8,
        sims_per_world: 16,
        max_considered_actions: 4,
        c_puct: 1.5,
        deadline_ms: None,
        adaptive_budget: false,
        blind_opp_deck: true,
        ..BeliefSearchConfig::default()
    };
    let dec = belief_puct_search_blind_detailed_with_eval(
        reg,
        &game,
        &LargeWaveEval,
        cfg,
        77,
        None,
        None,
        None,
    );
    assert!(dec.root_v_pub.is_finite());
    assert!(
        dec.sims_used >= 120,
        "skipped_inflight must not starve nominal 128-sim budget: sims_used={} skipped={} stop={}",
        dec.sims_used,
        dec.stats.skipped_inflight,
        dec.stats.stop_reason
    );
}

#[test]
fn f16_match_eval_cache_roundtrips_and_caps() {
    let mut cache = MatchEvalCache::with_capacity(8);
    let mut lp = [0.0f32; ACTION_SPACE_SIZE];
    lp[0] = -0.25;
    lp[1] = -1.5;
    lp[2] = -1e9;
    cache.insert(42, (lp, 0.375));
    let (got_lp, got_v) = cache.get(&42).expect("cache hit");
    assert!((got_lp[0] - (-0.25)).abs() < 1e-3);
    assert!((got_lp[1] - (-1.5)).abs() < 1e-3);
    assert!(!got_lp[2].is_finite() && got_lp[2].is_sign_negative());
    assert!((got_v - 0.375).abs() < 1e-6);
}

#[test]
fn p0_6b_standby_aware_reroll_prefers_standby_when_active_covered() {
    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    // Diluc (Pyro=3), Xingqiu (Hydro=2), Fischl (Electro=4)
    let mut game = GameV2::new_game(
        reg,
        [1301, 1202, 1401],
        &deck,
        [1101, 1201, 1301],
        &deck,
        GameConfigV2::default(),
        17,
    )
    .unwrap();
    game.state.waiting = WaitingV2::RerollDice {
        who: 0,
        remaining: 1,
    };
    game.state.phase = PhaseKind::Roll;
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[0].dice = DicePoolV2::EMPTY;
    // 3 Pyro (active), 1 Hydro (standby), 1 Cryo (off-element), 1 Omni -> active+omni = 4 >= 3
    game.state.players[0].dice.add(DiceKind::Pyro, 3);
    game.state.players[0].dice.add(DiceKind::Hydro, 1);
    game.state.players[0].dice.add(DiceKind::Cryo, 1);
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 1);
    let bits = game.legal_action_bits(reg);
    let picked = pick_interior_reroll_action(reg, &game, bits).expect("reroll preset");
    let keep_mask =
        reroll_preset_to_keep_mask_v2(reg, &game.state, 0, (picked - IDX_REROLL_BASE) as u8);
    assert_ne!(
        keep_mask & (1u8 << (DiceKind::Pyro as u8 - 1)),
        0,
        "must keep active Pyro"
    );
    assert_ne!(
        keep_mask & (1u8 << (DiceKind::Hydro as u8 - 1)),
        0,
        "must keep standby Hydro singleton when active+omni >= 3 (keep_mask={keep_mask:#x})"
    );
    assert_eq!(
        keep_mask & (1u8 << (DiceKind::Cryo as u8 - 1)),
        0,
        "must reroll off-element Cryo singleton"
    );
}

#[test]
fn p0_1b_init_actives_seat1_is_invariant_to_seat0_hidden_choice() {
    struct DetEval;
    impl SearchEvaluator for DetEval {
        fn eval_root_with_belief(&self, _o: &[f32], _t: &[i32], _e: &[i32], m: &[f32]) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for (i, &mv) in m.iter().enumerate() {
                out[i] = if mv > 0.5 { -0.1 * (i as f32) } else { -1e9 };
            }
            out
        }
        fn eval_leaves(
            &self,
            _o: &[f32],
            _t: &[i32],
            _e: &[i32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for r in 0..bsz {
                for i in 0..ACTION_SPACE_SIZE {
                    out[r * LEAVES_STRIDE + i] = if m[r * ACTION_SPACE_SIZE + i] > 0.5 {
                        if i == 2 { 1.0 } else { -0.5 }
                    } else {
                        -1e9
                    };
                }
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            o: &[f32],
            t: &[i32],
            e: &[i32],
            _p: &[f32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            let base = self.eval_leaves(o, t, e, m, bsz);
            for r in 0..bsz {
                out[r * LEAVES_ORACLE_STRIDE..r * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE]
                    .copy_from_slice(
                        &base[r * LEAVES_STRIDE..r * LEAVES_STRIDE + ACTION_SPACE_SIZE],
                    );
            }
            out
        }
    }

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let make_seat1_game = |seat0_pick: usize| {
        let mut g = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            91,
        )
        .unwrap();
        let _ = g.step_rl(reg, Action::SwitchHands(0));
        let _ = g.step_rl(reg, Action::SwitchHands(0));
        let _ = g.step_rl(reg, Action::ChooseActive(seat0_pick as u8));
        assert_eq!(
            g.state.waiting,
            WaitingV2::ChooseActive {
                who: 1,
                is_init: true,
            }
        );
        g
    };
    let g_s0_0 = make_seat1_game(0);
    let g_s0_2 = make_seat1_game(2);
    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 8,
        max_considered_actions: 3,
        ..BeliefSearchConfig::default()
    };
    let dec0 = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &g_s0_0,
        &DetEval,
        cfg.clone(),
        123,
        None,
        None,
        None,
        None,
        None,
    );
    let dec2 = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg, &g_s0_2, &DetEval, cfg, 123, None, None, None, None, None,
    );
    assert_eq!(dec0.action_idx, dec2.action_idx);
    assert_eq!(dec0.sims_used, dec2.sims_used);
    assert!((dec0.best_q - dec2.best_q).abs() < 1e-6);
    assert!(dec0.action_idx < 3);
}

#[test]
fn search_carryover_hits_on_unchanged_opp_and_survives_own_draw() {
    struct ConstEval;
    impl SearchEvaluator for ConstEval {
        fn eval_root_with_belief(&self, _o: &[f32], _t: &[i32], _e: &[i32], m: &[f32]) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for (i, &mv) in m.iter().enumerate() {
                out[i] = if mv > 0.5 { 0.0 } else { -1e9 };
            }
            out
        }
        fn eval_leaves(
            &self,
            _o: &[f32],
            _t: &[i32],
            _e: &[i32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for r in 0..bsz {
                for i in 0..ACTION_SPACE_SIZE {
                    out[r * LEAVES_STRIDE + i] = if m[r * ACTION_SPACE_SIZE + i] > 0.5 {
                        0.0
                    } else {
                        -1e9
                    };
                }
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            o: &[f32],
            t: &[i32],
            e: &[i32],
            _p: &[f32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            let base = self.eval_leaves(o, t, e, m, bsz);
            for r in 0..bsz {
                out[r * LEAVES_ORACLE_STRIDE..r * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE]
                    .copy_from_slice(
                        &base[r * LEAVES_STRIDE..r * LEAVES_STRIDE + ACTION_SPACE_SIZE],
                    );
            }
            out
        }
    }

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        31,
    )
    .unwrap();
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
    game.state.players[0].invalidate_listen();
    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 8,
        max_considered_actions: 4,
        ..BeliefSearchConfig::default()
    };
    let mut carry = SearchCarryover::default();
    let d1 = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &game,
        &ConstEval,
        cfg.clone(),
        1,
        None,
        None,
        None,
        None,
        Some(&mut carry),
    );
    assert!(!d1.stats.carryover_hit);
    let d2 = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &game,
        &ConstEval,
        cfg.clone(),
        2,
        None,
        None,
        None,
        None,
        Some(&mut carry),
    );
    assert!(
        d2.stats.carryover_hit,
        "identical fast-action state must hit carryover"
    );
    // Simulate own draw (shrinks `my_pile_len`) -> must still hit carryover because
    // own pile is hidden from opponent and does not alter opponent belief or legal action space.
    let _ = game.state.players[0].pile.pop();
    let d3 = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &game,
        &ConstEval,
        cfg,
        3,
        None,
        None,
        None,
        None,
        Some(&mut carry),
    );
    assert!(
        d3.stats.carryover_hit,
        "own fast-action draw must preserve carryover"
    );
}

#[test]
fn sample_belief_determinization_scrubs_seat0_init_active_even_without_marginalization() {
    struct DetEval;
    impl SearchEvaluator for DetEval {
        fn eval_root_with_belief(&self, _o: &[f32], _t: &[i32], _e: &[i32], m: &[f32]) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for (i, &mv) in m.iter().enumerate() {
                out[i] = if mv > 0.5 { -0.01 * (i as f32) } else { -1e9 };
            }
            out
        }
        fn eval_leaves(
            &self,
            _o: &[f32],
            _t: &[i32],
            _e: &[i32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for r in 0..bsz {
                for i in 0..ACTION_SPACE_SIZE {
                    out[r * LEAVES_STRIDE + i] = if m[r * ACTION_SPACE_SIZE + i] > 0.5 {
                        0.0
                    } else {
                        -1e9
                    };
                }
                out[r * LEAVES_STRIDE + ACTION_SPACE_SIZE] = 0.0;
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            o: &[f32],
            t: &[i32],
            e: &[i32],
            _p: &[f32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            let base = self.eval_leaves(o, t, e, m, bsz);
            for r in 0..bsz {
                out[r * LEAVES_ORACLE_STRIDE..r * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE]
                    .copy_from_slice(
                        &base[r * LEAVES_STRIDE..r * LEAVES_STRIDE + ACTION_SPACE_SIZE],
                    );
            }
            out
        }
    }

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let make_seat1_game = |seat0_pick: usize| {
        let mut g = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            91,
        )
        .unwrap();
        let _ = g.step_rl(reg, Action::SwitchHands(0));
        let _ = g.step_rl(reg, Action::SwitchHands(0));
        let _ = g.step_rl(reg, Action::ChooseActive(seat0_pick as u8));
        g
    };
    let g0 = make_seat1_game(0);
    let g2 = make_seat1_game(2);
    let belief = [0.0f32; PRIVILEGED_DIM];
    let mut r0 = MinStdRng::new(55);
    let mut r2 = MinStdRng::new(55);
    let d0 = sample_belief_determinization_with_pool(reg, &g0, 1, &belief, None, true, &mut r0);
    let d2 = sample_belief_determinization_with_pool(reg, &g2, 1, &belief, None, true, &mut r2);
    assert_eq!(d0.stack.top_frame(), d2.stack.top_frame());
    let mut cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 8,
        max_considered_actions: 3,
        ..BeliefSearchConfig::default()
    };
    cfg.disable_m1_features();
    let dec0 = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &g0,
        &DetEval,
        cfg.clone(),
        123,
        None,
        None,
        None,
        None,
        None,
    );
    let dec2 = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg, &g2, &DetEval, cfg, 123, None, None, None, None, None,
    );
    assert_eq!(dec0.action_idx, dec2.action_idx);
    assert_eq!(dec0.sims_used, dec2.sims_used);
    assert!((dec0.best_q - dec2.best_q).abs() < 1e-6);
}

#[test]
fn carryover_sets_listen_dirty_and_invalidates_on_opp_legend_or_board_change() {
    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        31,
    )
    .unwrap();
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[1].listen_dirty = false;
    let fp0 = compute_carryover_fingerprint(reg, &game, 0, 2, true, None);
    let mut carry = SearchCarryover::default();
    capture_carryover(
        &[game, game],
        0,
        fp0,
        CarryoverOppStats::default(),
        &mut carry,
    );
    let mut rng = MinStdRng::new(7);
    let transplanted = try_transplant_carryover(reg, &game, 0, fp0, &carry, &mut rng)
        .expect("matching fingerprint must transplant");
    assert_eq!(transplanted.len(), 2);
    for det in &transplanted {
        assert!(
            det.state.players[1].listen_dirty,
            "transplanted opp particle must mark listen_dirty = true"
        );
    }
    // Legend used invalidates fingerprint.
    let mut g_leg = game;
    g_leg.state.players[1].legend_used = true;
    assert_ne!(
        compute_carryover_fingerprint(reg, &g_leg, 0, 2, true, None),
        fp0
    );
    // Standby HP change invalidates fingerprint.
    let mut g_hp = game;
    g_hp.state.players[1].characters[2].hp -= 1;
    assert_ne!(
        compute_carryover_fingerprint(reg, &g_hp, 0, 2, true, None),
        fp0
    );
    // Public played bucket change invalidates fingerprint.
    let mut g_pub = game;
    g_pub.state.public_played_buckets[1][0] += 1;
    assert_ne!(
        compute_carryover_fingerprint(reg, &g_pub, 0, 2, true, None),
        fp0
    );
}

#[test]
fn p0_4_structural_safety_floor_keeps_declare_end_and_switch() {
    struct SkewEval;
    impl SearchEvaluator for SkewEval {
        fn eval_root_with_belief(&self, _o: &[f32], _t: &[i32], _e: &[i32], m: &[f32]) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for (i, &mv) in m.iter().enumerate() {
                if mv > 0.5 {
                    out[i] = if i == IDX_DECLARE_END {
                        -5.5
                    } else if (IDX_SWITCH_BASE..IDX_SKILL_BASE).contains(&i) {
                        -12.0
                    } else {
                        -0.1 * (i as f32)
                    };
                } else {
                    out[i] = -1e9;
                }
            }
            out
        }
        fn eval_leaves(
            &self,
            _o: &[f32],
            _t: &[i32],
            _e: &[i32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for r in 0..bsz {
                for i in 0..ACTION_SPACE_SIZE {
                    out[r * LEAVES_STRIDE + i] = if m[r * ACTION_SPACE_SIZE + i] > 0.5 {
                        if i == IDX_DECLARE_END { 0.9 } else { -0.5 }
                    } else {
                        -1e9
                    };
                }
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            o: &[f32],
            t: &[i32],
            e: &[i32],
            _p: &[f32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            let base = self.eval_leaves(o, t, e, m, bsz);
            for r in 0..bsz {
                out[r * LEAVES_ORACLE_STRIDE..r * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE]
                    .copy_from_slice(
                        &base[r * LEAVES_STRIDE..r * LEAVES_STRIDE + ACTION_SPACE_SIZE],
                    );
            }
            out
        }
    }

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        45,
    )
    .unwrap();
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 2);
    game.state.players[1].dice = DicePoolV2::EMPTY;
    game.state.players[1].dice.add(DiceKind::OmniOrAligned, 4);
    game.state.players[1].declared_end = false;
    game.state.players[0].characters[0].hp = 4;
    game.state.players[0].invalidate_listen();
    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 16,
        max_considered_actions: 2,
        root_min_keep: 2,
        ..BeliefSearchConfig::default()
    };
    let dec = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg, &game, &SkewEval, cfg, 9, None, None, None, None, None,
    );
    let visited_count = dec.top_candidates[..dec.top_len]
        .iter()
        .filter(|c| c.visits > 0)
        .count();
    assert!(
        visited_count <= 2,
        "P0-4 must never visit more than max_considered_actions=2 (got {visited_count}: {:?})",
        &dec.top_candidates[..dec.top_len]
    );
    assert!(
        dec.top_candidates[..dec.top_len]
            .iter()
            .any(|c| c.action_idx == IDX_DECLARE_END && c.visits > 0)
            || dec.action_idx == IDX_DECLARE_END,
        "P0-4 safety floor must retain IDX_DECLARE_END when rel_lp >= -6.0 & my dice <= 2"
    );
    assert!(
        !dec.top_candidates[..dec.top_len]
            .iter()
            .any(|c| (IDX_SWITCH_BASE..IDX_SKILL_BASE).contains(&c.action_idx) && c.visits > 0),
        "P0-4 must NOT visit -12.0 logit SwitchActive action"
    );
}

#[test]
fn p0_1b_init_actives_samples_from_opp_view_policy_and_separates_seat0_leads() {
    use retaim_core::encoder::{GLOBAL_FEAT_DIM, OPP_CHARS_TOK_START, TOKEN_FEAT_DIM};

    struct LeadPolicyEval;
    impl SearchEvaluator for LeadPolicyEval {
        fn eval_root_with_belief(&self, _o: &[f32], _t: &[i32], _e: &[i32], m: &[f32]) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for (i, &mv) in m.iter().enumerate() {
                out[i] = if mv > 0.5 { -0.01 * (i as f32) } else { -1e9 };
            }
            out
        }
        fn eval_leaves(
            &self,
            obs: &[f32],
            _t: &[i32],
            _e: &[i32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let opp0_active_off = GLOBAL_FEAT_DIM + OPP_CHARS_TOK_START * TOKEN_FEAT_DIM + 3;
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for r in 0..bsz {
                let row_m = &m[r * ACTION_SPACE_SIZE..(r + 1) * ACTION_SPACE_SIZE];
                let row_o = &obs[r * ACTOR_OBS_DIM..(r + 1) * ACTOR_OBS_DIM];
                let is_init_choose = row_m[0] > 0.5
                    && row_m[1] > 0.5
                    && row_m[2] > 0.5
                    && row_m[IDX_DECLARE_END] < 0.5;
                for i in 0..ACTION_SPACE_SIZE {
                    out[r * LEAVES_STRIDE + i] = if row_m[i] > 0.5 {
                        if is_init_choose {
                            if i == 0 { 10.0 } else { -10.0 }
                        } else {
                            0.0
                        }
                    } else {
                        -1e9
                    };
                }
                if !is_init_choose {
                    // Reward +0.9 ONLY when opponent's opening active is slot 0 (fails if pinned to slot 2!).
                    out[r * LEAVES_STRIDE + ACTION_SPACE_SIZE] = if row_o[opp0_active_off] > 0.5 {
                        0.9
                    } else {
                        -0.9
                    };
                }
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            o: &[f32],
            t: &[i32],
            e: &[i32],
            _p: &[f32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            let base = self.eval_leaves(o, t, e, m, bsz);
            for r in 0..bsz {
                out[r * LEAVES_ORACLE_STRIDE..r * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE]
                    .copy_from_slice(
                        &base[r * LEAVES_STRIDE..r * LEAVES_STRIDE + ACTION_SPACE_SIZE],
                    );
                out[r * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE] =
                    base[r * LEAVES_STRIDE + ACTION_SPACE_SIZE];
            }
            out
        }
    }

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut g = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        91,
    )
    .unwrap();
    let _ = g.step_rl(reg, Action::SwitchHands(0));
    let _ = g.step_rl(reg, Action::SwitchHands(0));
    assert_eq!(
        g.state.waiting,
        WaitingV2::ChooseActive {
            who: 0,
            is_init: true,
        }
    );

    // Part A (P0 regression): opp-view policy assigns ~100% mass to slot 0, so leaf value MUST be > 0.5.
    let cfg = BeliefSearchConfig {
        num_worlds: 8,
        sims_per_world: 16,
        max_considered_actions: 2,
        ..BeliefSearchConfig::default()
    };
    let dec = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &g,
        &LeadPolicyEval,
        cfg,
        77,
        None,
        None,
        None,
        None,
        None,
    );
    assert!(
        dec.best_q > 0.5,
        "P0-1b must sample opponent opening lead from opp-view policy (got best_q={}, expected > 0.5; missing `break` pins slot 2 -> -0.9)",
        dec.best_q
    );

    // Part B (P1 regression): Seat-0 InitActives MUST route different revealed opponent leads to distinct depth-1 nodes.
    let mut g_opp0 = g;
    let mut g_opp1 = g;
    let _ = g_opp0.stack.pop_frame();
    let _ = g_opp0
        .stack
        .push_frame(retaim_core::v2::events::ContFrame::InitActives {
            chosen: [255, 0],
            next_who: 0,
        });
    let _ = g_opp1.stack.pop_frame();
    let _ = g_opp1
        .stack
        .push_frame(retaim_core::v2::events::ContFrame::InitActives {
            chosen: [255, 1],
            next_who: 0,
        });
    let mut tree = SoTree::new(0, 64);
    let lp = [0.0f32; ACTION_SPACE_SIZE];
    let bits = g.legal_action_bits(reg);
    tree.expand_node(0, 0, reg, &g.state, &lp, bits, 0.0);
    let root_ei = tree.nodes[0].first_edge as usize;
    let mut path0 = Vec::new();
    let mut path1 = Vec::new();
    let mut stats = SearchStats::default();
    let res0 = tree
        .descend_from_root_edge_inner(
            reg,
            &mut g_opp0,
            root_ei,
            0,
            1.5,
            &mut path0,
            false,
            true,
            false,
            g.state.round,
            false,
            0.0,
            false,
            &mut stats,
        )
        .expect("descent 0");
    let res1 = tree
        .descend_from_root_edge_inner(
            reg,
            &mut g_opp1,
            root_ei,
            1,
            1.5,
            &mut path1,
            false,
            true,
            false,
            g.state.round,
            false,
            0.0,
            false,
            &mut stats,
        )
        .expect("descent 1");
    assert_ne!(
        res0.0, res1.0,
        "Seat-0 InitActives must partition distinct revealed opponent leads into separate depth-1 nodes"
    );
}

#[test]
fn hash_mix_my_deck_distinguishes_identical_boards_with_different_decks() {
    let obs = [0.25f32; ACTOR_OBS_DIM];
    let toks = [1i32; NUM_ENTITY_TOKENS];
    let eqs = [0i32; CHAR_EQUIP_SLOTS];
    let base = hash_public_obs(&obs, &toks, &eqs, 0x5a);
    let mut md_a = [332004i32; MY_DECK_SLOTS];
    let mut md_b = [332004i32; MY_DECK_SLOTS];
    md_a[0] = 311101;
    md_b[0] = 311202;
    assert_ne!(
        hash_mix_my_deck(base, &md_a),
        hash_mix_my_deck(base, &md_b),
        "identical public board with distinct my_deck_ids must not collide in eval cache"
    );
}

#[test]
fn issue16_non_adjacent_split_adjacent_merge_shift_inv_and_exit_target() {
    let reg = &REGISTRY_V2;
    let strat = reg.find_entity(332004).expect("Strategize");
    let paimon = reg.find_entity(322001).expect("Paimon");
    let liben = reg.find_entity(322008).expect("Liben");
    let mist = reg.find_entity(332059).expect("332059 Morning Mist");
    let cards = [332004u32; 30];

    let mk_game = |hand_defs: &[DefIdx]| {
        let mut g = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &cards,
            [1401, 1501, 1601],
            &cards,
            GameConfigV2::default(),
            77,
        )
        .expect("game");
        g.state.phase = PhaseKind::Action;
        g.state.waiting = WaitingV2::Action { who: 0 };
        g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
        g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
        g.state.players[0].dice = DicePoolV2::EMPTY;
        g.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
        g.state.players[0].hands.clear();
        for (i, &d) in hand_defs.iter().enumerate() {
            g.state.players[0].hands.push(CardInst {
                uid: Uid(200 + i as u16),
                def_idx: d,
                ..CardInst::default()
            });
        }
        g
    };

    // (a) Non-adjacent `[A1, B, C, A2, D=332059]` splits A1 (run_occ=0) and A2 (run_occ=1)
    //     and `SearchExitTarget` assigns distinct `completed_q`/probabilities.
    let g_split = mk_game(&[strat, paimon, liben, strat, mist]);
    assert!(has_visible_hand_order_effect(reg, &g_split.state, 0, true));
    let a1 = IDX_PLAY_BASE;
    let a2 = IDX_PLAY_BASE + 3 * PLAY_TARGETS_PER_CARD;
    let k_a1 = semantic_move_key_for_node(reg, &g_split.state, a1, false, true);
    let k_a2 = semantic_move_key_for_node(reg, &g_split.state, a2, false, true);
    assert_ne!(
        k_a1, k_a2,
        "non-adjacent copies must split when hand_order_live"
    );
    assert_eq!(k_a1.base_group_key(), k_a2.base_group_key());

    let mut lp = [-10.0f32; ACTION_SPACE_SIZE];
    lp[a1] = -0.5;
    lp[a2] = -0.5;
    let bits = (1u128 << a1) | (1u128 << a2);
    let mut tree = SoTree::new(0, 8);
    tree.expand_node(0, 0, reg, &g_split.state, &lp, bits, 0.0);
    assert!(tree.find_root_edge(a1).is_some());
    assert!(tree.find_root_edge(a2).is_some());

    // Verify `SearchExitTarget` does NOT copy A1's `completed_q` onto A2.
    // Use 0-cost `ChangingShifts` (`332002`) so playing A1 vs A2 leaves genuinely different
    // cards in hand slot 0 without drawing cards (`tok[MY_HANDS_TOK_START]`).
    let cs = reg.find_entity(332002).expect("ChangingShifts");
    struct Slot0Eval {
        cs_dense_id: i32,
        paimon_dense_id: i32,
    }
    impl SearchEvaluator for Slot0Eval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for i in 0..ACTION_SPACE_SIZE {
                out[i] = if mask[i] > 0.5 {
                    -0.5
                } else {
                    f32::NEG_INFINITY
                };
            }
            out[ACTION_SPACE_SIZE] = 0.0;
            out
        }
        fn eval_leaves(
            &self,
            _obs: &[f32],
            tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    row[i] = if mask[b * ACTION_SPACE_SIZE + i] > 0.5 {
                        -1.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                let t = &tok[b * NUM_ENTITY_TOKENS..(b + 1) * NUM_ENTITY_TOKENS];
                let slot0 = t[retaim_core::encoder::MY_HANDS_TOK_START];
                row[ACTION_SPACE_SIZE] = if slot0 == self.cs_dense_id {
                    0.8
                } else if slot0 == self.paimon_dense_id {
                    -0.8
                } else {
                    0.0
                };
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_vec: &[f32],
            _mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
        }
    }
    let exit_eval = Slot0Eval {
        cs_dense_id: retaim_core::encoder::ENTITY_ID_BASE + i32::from(cs),
        paimon_dense_id: retaim_core::encoder::ENTITY_ID_BASE + i32::from(paimon),
    };
    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 16,
        max_considered_actions: 16,
        ..BeliefSearchConfig::default()
    };
    let mut cache = MatchEvalCache::with_capacity(64);
    let g_exit = mk_game(&[cs, paimon, liben, cs, mist]);
    let exit = belief_puct_search_blind_exit_with_eval_cache(
        reg,
        &g_exit,
        &exit_eval,
        cfg,
        7,
        4.0,
        Some(&mut cache),
    );
    assert!(exit.policy_valid);
    assert!(
        (exit.pi_exit[a1] - exit.pi_exit[a2]).abs() > 1e-4,
        "SearchExitTarget must not copy A1 completed_q onto A2: p[a1]={} p[a2]={}",
        exit.pi_exit[a1],
        exit.pi_exit[a2]
    );
    assert!(
        exit.pi_exit[a2] > exit.pi_exit[a1],
        "playing A2 keeps ChangingShifts in slot 0 (+0.8) vs Paimon (-0.8): p[a1]={} p[a2]={}",
        exit.pi_exit[a1],
        exit.pi_exit[a2]
    );

    // (b) Adjacent `[A1, A2, B, D=332059]` still merges A1 and A2 (`run_occ=0`) with summed prior.
    let g_adj = mk_game(&[strat, strat, paimon, mist]);
    let ka1 = semantic_move_key_for_node(reg, &g_adj.state, IDX_PLAY_BASE, false, true);
    let ka2 = semantic_move_key_for_node(
        reg,
        &g_adj.state,
        IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD,
        false,
        true,
    );
    assert_eq!(ka1, ka2, "adjacent identical copies must stay merged");
    let mut lp_adj = [-10.0f32; ACTION_SPACE_SIZE];
    lp_adj[IDX_PLAY_BASE] = -1.0;
    lp_adj[IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD] = -1.0;
    lp_adj[IDX_PLAY_BASE + 2 * PLAY_TARGETS_PER_CARD] = -2.0;
    let bits_adj = (1u128 << IDX_PLAY_BASE)
        | (1u128 << (IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD))
        | (1u128 << (IDX_PLAY_BASE + 2 * PLAY_TARGETS_PER_CARD));
    let mut tree_adj = SoTree::new(0, 4);
    tree_adj.expand_node(0, 0, reg, &g_adj.state, &lp_adj, bits_adj, 0.0);
    assert!(tree_adj.find_root_edge(IDX_PLAY_BASE).is_some());
    assert!(
        tree_adj
            .find_root_edge(IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD)
            .is_none()
    );
    assert!(tree_adj.edges[tree_adj.find_root_edge(IDX_PLAY_BASE).unwrap()].prior > 0.80);

    // (c) Unique card shift-invariance preserved.
    let g_s0 = mk_game(&[strat, paimon, mist]);
    let g_s1 = mk_game(&[paimon, strat, mist]);
    assert_eq!(
        semantic_move_key_for_node(reg, &g_s0.state, IDX_PLAY_BASE, false, true),
        semantic_move_key_for_node(
            reg,
            &g_s1.state,
            IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD,
            false,
            true
        ),
        "unique card must remain shift-invariant even when hand_order_live"
    );

    // (d) Adjacent `is_revealed` (`true` vs `false`) stays distinct even when `!hand_order_live`.
    let mut g_rev = mk_game(&[strat, strat]);
    assert!(!has_visible_hand_order_effect(reg, &g_rev.state, 0, true));
    g_rev.state.players[0].hands.as_mut_slice()[0].is_revealed = true;
    g_rev.state.players[0].hands.as_mut_slice()[1].is_revealed = false;
    assert_ne!(
        semantic_move_key_for_node(reg, &g_rev.state, IDX_PLAY_BASE, false, false),
        semantic_move_key_for_node(
            reg,
            &g_rev.state,
            IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD,
            false,
            false
        ),
        "revealed vs unrevealed adjacent copies must stay distinct"
    );

    // (h) Zero hidden-info leak: putting 332059 ONLY in opponent's hidden hand/pile must NOT trigger!
    let mut g_hid = mk_game(&[strat, paimon]);
    g_hid.state.players[1].hands.push(CardInst {
        uid: Uid(901),
        def_idx: mist,
        ..CardInst::default()
    });
    g_hid.state.players[1].pile.push(CardInst {
        uid: Uid(902),
        def_idx: mist,
        ..CardInst::default()
    });
    assert!(
        !has_visible_hand_order_effect(reg, &g_hid.state, 0, true),
        "opponent hidden hand/pile must never leak into has_visible_hand_order_effect"
    );
}

#[test]
fn issue16_mulligan_preserves_order_and_card_state() {
    let reg = &REGISTRY_V2;
    let strat = reg.find_entity(332004).expect("Strategize");
    let paimon = reg.find_entity(322001).expect("Paimon");
    let liben = reg.find_entity(322008).expect("Liben");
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
    .expect("game");
    game.state.waiting = WaitingV2::SwitchHands { who: 0 };
    game.state.players[0].hands.clear();
    // Non-adjacent `[strat, paimon, strat, liben, liben]`:
    // mask `0b00001` drops slot 0 -> keeps [paimon, strat, liben, liben]
    // mask `0b00100` drops slot 2 -> keeps [strat, paimon, liben, liben] (DISTINCT order!)
    for (i, &d) in [strat, paimon, strat, liben, liben].iter().enumerate() {
        game.state.players[0].hands.push(CardInst {
            uid: Uid(300 + i as u16),
            def_idx: d,
            ..CardInst::default()
        });
    }
    let m0 = IDX_MULLIGAN_BASE + 0b00001;
    let m2 = IDX_MULLIGAN_BASE + 0b00100;
    let mut root_lp = [-10.0f32; ACTION_SPACE_SIZE];
    root_lp[m0] = -1.0;
    root_lp[m2] = -1.0;
    let bits = (1u128 << m0) | (1u128 << m2);
    let mut tree = SoTree::new(0, 4);
    tree.expand_node(0, 0, reg, &game.state, &root_lp, bits, 0.0);
    let mut cands = vec![
        (m0, tree.find_root_edge(m0).unwrap()),
        (m2, tree.find_root_edge(m2).unwrap()),
    ];
    dedup_mulligan_candidates(&game, 0, &mut root_lp, &mut tree, &mut cands);
    assert_eq!(
        cands.len(),
        2,
        "non-adjacent mulligan masks keeping different orders must stay distinct"
    );

    // Adjacent copies differing in `is_revealed` or `vars` must also stay distinct.
    game.state.players[0].hands.as_mut_slice()[3].is_revealed = true;
    let m3 = IDX_MULLIGAN_BASE + 0b01000;
    let m4 = IDX_MULLIGAN_BASE + 0b10000;
    let mut root_lp2 = [-10.0f32; ACTION_SPACE_SIZE];
    root_lp2[m3] = -1.0;
    root_lp2[m4] = -1.0;
    let bits2 = (1u128 << m3) | (1u128 << m4);
    let mut tree2 = SoTree::new(0, 4);
    tree2.expand_node(0, 0, reg, &game.state, &root_lp2, bits2, 0.0);
    let mut cands2 = vec![
        (m3, tree2.find_root_edge(m3).unwrap()),
        (m4, tree2.find_root_edge(m4).unwrap()),
    ];
    dedup_mulligan_candidates(&game, 0, &mut root_lp2, &mut tree2, &mut cands2);
    assert_eq!(
        cands2.len(),
        2,
        "adjacent mulligan copies with different is_revealed must stay distinct"
    );
}

#[test]
fn issue16_nucleus_keep_grouped_preserves_split_siblings() {
    let mut tree = SoTree::new(0, 4);
    let k_top = SemanticMoveKey::pack(1, 1, 0, 0);
    let k_mid = SemanticMoveKey::pack(1, 2, 0, 0);
    let k_sib0 = SemanticMoveKey::pack_full(3, 10, 0, 0, 0, 0, false, false, 0);
    let k_sib1 = SemanticMoveKey::pack_full(3, 10, 0, 0, 0, 1, false, false, 0);
    for (ei, (k, a)) in [(k_top, 3u8), (k_mid, 4), (k_sib0, 7), (k_sib1, 17)]
        .into_iter()
        .enumerate()
    {
        let _ = ei;
        tree.edges.push(SoEdge {
            key: k,
            action_idx: a,
            sub_target: 0,
            prior: 0.0,
            prior_count: 1,
            visits: 0,
            in_flight: 0,
            avail_count: 0,
            value_sum: 0.0,
            first_child: -1,
            next_edge: -1,
        });
    }
    // Set log-probs matching probs: [0.990, 0.004, 0.003, 0.003].
    // Ungrouped 0.004 is below 0.005, while siblings sum to 0.006 >= 0.005!
    let mut root_lp = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
    root_lp[3] = 0.990f32.ln();
    root_lp[4] = 0.004f32.ln();
    root_lp[7] = 0.003f32.ln();
    root_lp[17] = 0.003f32.ln();
    let mut cands = vec![(3, 0), (4, 1), (7, 2), (17, 3)];
    action_root_nucleus_keep_grouped(&mut cands, &root_lp, &tree, 16, 2);
    let kept_acts: Vec<usize> = cands.iter().map(|&(a, _)| a).collect();
    assert!(kept_acts.contains(&7) && kept_acts.contains(&17));
}

#[test]
fn issue16_sibling_tie_early_stop_guards_all_edge_cases() {
    let mk_tree = |q_sib0: f32, q_sib1: f32, q_other: f32, v_sib: u32, v_other: u32| {
        let mut tree = SoTree::new(0, 4);
        let k_sib0 = SemanticMoveKey::pack_full(3, 10, 0, 0, 0, 0, false, false, 0);
        let k_sib1 = SemanticMoveKey::pack_full(3, 10, 0, 0, 0, 1, false, false, 0);
        let k_other = SemanticMoveKey::pack(1, 20, 0, 0);
        for (k, a, q, v) in [
            (k_sib0, 7u8, q_sib0, v_sib),
            (k_sib1, 17u8, q_sib1, v_sib),
            (k_other, 3u8, q_other, v_other),
        ] {
            tree.edges.push(SoEdge {
                key: k,
                action_idx: a,
                sub_target: 0,
                prior: 0.3,
                prior_count: 1,
                visits: v,
                in_flight: 0,
                avail_count: v,
                value_sum: q * (v as f32),
                first_child: -1,
                next_edge: -1,
            });
        }
        let cands = vec![(7usize, 0usize), (17, 1), (3, 2)];
        (tree, cands)
    };
    let no_pen = [false, false, false];

    // 1. Valid sibling tie with top_prior in group (128 visits, gap 0.30 > 0.25).
    let (tree, cands) = mk_tree(0.50, 0.495, 0.20, 128, 128);
    assert!(sibling_tie_early_stop(
        &cands,
        &tree,
        &no_pen,
        7,
        0,
        1,
        0.50,
        0.495,
        128,
        128,
        Some(0.10),
        true
    ));
    // 2. Without top_prior in group: rejected at 128/0.30, accepted at 256/0.45.
    assert!(!sibling_tie_early_stop(
        &cands,
        &tree,
        &no_pen,
        3,
        0,
        1,
        0.50,
        0.495,
        128,
        128,
        Some(0.10),
        true
    ));
    let (tree_big, cands_big) = mk_tree(0.50, 0.495, 0.05, 256, 256);
    assert!(sibling_tie_early_stop(
        &cands_big,
        &tree_big,
        &no_pen,
        3,
        0,
        1,
        0.50,
        0.495,
        256,
        256,
        Some(0.10),
        true
    ));
    // 3. def_penalized sibling rejected.
    assert!(!sibling_tie_early_stop(
        &cands,
        &tree,
        &[true, false, false],
        7,
        0,
        1,
        0.50,
        0.495,
        128,
        128,
        Some(0.10),
        true
    ));
    // 4. NaN in best_q, second_q, or non-sibling q rejected.
    assert!(!sibling_tie_early_stop(
        &cands,
        &tree,
        &no_pen,
        7,
        0,
        1,
        f32::NAN,
        0.495,
        128,
        128,
        Some(0.10),
        true
    ));
    assert!(!sibling_tie_early_stop(
        &cands,
        &tree,
        &no_pen,
        7,
        0,
        1,
        0.50,
        f32::NAN,
        128,
        128,
        Some(0.10),
        true
    ));
    let (tree_nan, cands_nan) = mk_tree(0.50, 0.495, f32::NAN, 128, 128);
    assert!(!sibling_tie_early_stop(
        &cands_nan,
        &tree_nan,
        &no_pen,
        7,
        0,
        1,
        0.50,
        0.495,
        128,
        128,
        Some(0.10),
        true
    ));
    // 5. best_ei == second_ei rejected.
    assert!(!sibling_tie_early_stop(
        &cands,
        &tree,
        &no_pen,
        7,
        0,
        0,
        0.50,
        0.50,
        128,
        128,
        Some(0.10),
        true
    ));
    // 6. Non-sibling within 0.25 rejected.
    let (tree_close, cands_close) = mk_tree(0.50, 0.495, 0.26, 128, 128);
    assert!(!sibling_tie_early_stop(
        &cands_close,
        &tree_close,
        &no_pen,
        7,
        0,
        1,
        0.50,
        0.495,
        128,
        128,
        Some(0.10),
        true
    ));
    // 7. High non_sib_paired_q_std (> 0.28) rejected regardless of adaptive_budget.
    assert!(!sibling_tie_early_stop(
        &cands,
        &tree,
        &no_pen,
        7,
        0,
        1,
        0.50,
        0.495,
        128,
        128,
        Some(0.29),
        true
    ));
    assert!(!sibling_tie_early_stop(
        &cands,
        &tree,
        &no_pen,
        7,
        0,
        1,
        0.50,
        0.495,
        128,
        128,
        Some(0.29),
        false
    ));
}

#[test]
fn issue16_lethal_dfs_with_tideseal_stone_explores_non_adjacent_copy() {
    use retaim_core::v2::state::SupportInst;
    let reg = &REGISTRY_V2;
    let katheryne = reg.find_entity(322002).expect("Katheryne");
    let calx = reg.find_entity(332009).expect("Calx's Arts");
    let tideseal = reg.find_entity(321036).expect("TidesealStone");
    let cards = [332004u32; 30];

    // Active Ganyu (1101, FULL energy 3/3 -> Calx's Arts is ILLEGAL at ply 1),
    // standby Diluc (1301, energy 2/3), 7 Omni dice exact, opp active HP = 8 (standbys dead),
    // opp support TidesealStone (usage=1).
    // Hand: [A1=322002 (Katheryne, 1-cost), B=332009 (Calx's Arts, 1-cost), A2=322002 (Katheryne, 1-cost)].
    // Playing A1 taxes B to 2-cost (1+1+2+4=8 > 7 dice -> fails).
    // ONLY Play(A2) taxes A1, keeping B at 1-cost -> fast-switch Diluc -> Calx's Arts -> Diluc Q (8 DMG)!
    let mut g = GameV2::new_game(
        reg,
        [1101, 1301, 1201],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        99,
    )
    .expect("game");
    g.state.phase = PhaseKind::Action;
    g.state.waiting = WaitingV2::Action { who: 0 };
    g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
    g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
    g.state.players[0].characters[0].energy = g.state.players[0].characters[0].max_energy;
    g.state.players[0].characters[1].energy = g.state.players[0].characters[1].max_energy - 1;
    g.state.players[1].characters[0].hp = 8;
    g.state.players[1].characters[1].hp = 0;
    g.state.players[1].characters[1].alive = false;
    g.state.players[1].characters[2].hp = 0;
    g.state.players[1].characters[2].alive = false;
    g.state.players[0].dice = DicePoolV2::EMPTY;
    g.state.players[0].dice.add(DiceKind::OmniOrAligned, 7);
    g.state.players[0].hands.clear();
    for (i, &d) in [katheryne, calx, katheryne].iter().enumerate() {
        g.state.players[0].hands.push(CardInst {
            uid: Uid(500 + i as u16),
            def_idx: d,
            ..CardInst::default()
        });
    }
    g.state.players[1].supports.push(SupportInst {
        uid: Uid(600),
        def_idx: tideseal,
        vars: [1, 0, 0, 0],
        ..SupportInst::default()
    });
    g.state.players[1].listen_dirty = true;
    g.state.next_uid = g.state.next_uid.max(700);
    retaim_core::v2::primitives::ensure_listen_masks(reg, &mut g.state);
    assert!(has_visible_hand_order_effect(reg, &g.state, 0, false));
    // Prove B (Calx's Arts) is NOT legal at ply 1 so Play(A2) is strictly load-bearing for `run_occ`.
    let bits = g.legal_action_bits(reg);
    assert_eq!(
        (bits >> (IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD)) & 1,
        0,
        "Calx's Arts must be illegal at ply 1 while active Ganyu has full energy"
    );
    let a2_idx = IDX_PLAY_BASE + 2 * PLAY_TARGETS_PER_CARD;
    let lethal = find_forced_lethal_line(reg, &g, 0, 5, 4096, 500);
    assert_eq!(
        lethal.and_then(|(d, pv)| pv.first().copied().map(|a| (d, a))),
        Some((4, a2_idx)),
        "Lethal DFS must find strictly unique 4-ply forced lethal starting with Play(A2) under TidesealStone"
    );
}

#[test]
fn issue15_so_tree_splits_multi_rl_target_conserves_prior_and_exit_max_sub() {
    use retaim_core::v2::primitives::{compute_inserted_vars, ensure_listen_masks};
    use retaim_core::v2::state::CharEntityInst;

    let reg = &REGISTRY_V2;
    let divine_relic = reg.find_entity(332011).expect("332011 Divine Relic");
    let bandana = reg.find_entity(312001).expect("312001 Bandana");
    let cards = [332004u32; 30];

    let mut g = GameV2::new_game(
        reg,
        [1103, 1202, 1101],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        301,
    )
    .expect("game");
    g.state.phase = PhaseKind::Action;
    g.state.waiting = WaitingV2::Action { who: 0 };
    g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
    g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
    g.state.players[0].dice = DicePoolV2::EMPTY;
    g.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
    g.state.next_uid = g.state.next_uid.max(800);
    g.state.players[0].hands.clear();
    g.state.players[0].hands.push(CardInst {
        uid: Uid(801),
        def_idx: divine_relic,
        ..CardInst::default()
    });
    g.state.players[0].characters[0]
        .entities
        .push(CharEntityInst {
            uid: Uid(820),
            def_idx: bandana,
            vars: compute_inserted_vars(
                reg.entities[usize::from(bandana)].var_configs,
                None,
                &[],
                false,
            ),
            ..CharEntityInst::default()
        });
    g.state.players[0].listen_dirty = true;
    ensure_listen_masks(reg, &mut g.state);

    let rl_src = IDX_PLAY_BASE + 1; // hand 0, target slot 1 (char 0)
    let mut lp = [-10.0f32; ACTION_SPACE_SIZE];
    lp[rl_src] = -0.5;
    lp[IDX_DECLARE_END] = -1.5;
    let bits = (1u128 << rl_src) | (1u128 << IDX_DECLARE_END);
    let mut tree = SoTree::new(0, 8);
    tree.expand_node_game(0, 0, reg, &g, &lp, bits, 0.0);

    let mut split_edges = Vec::new();
    let mut ei = tree.nodes[0].first_edge;
    while ei >= 0 {
        let e = &tree.edges[ei as usize];
        if e.action_idx as usize == rl_src {
            split_edges.push((e.sub_target, e.key, e.prior));
        }
        ei = e.next_edge;
    }
    split_edges.sort_by_key(|&(st, _, _)| st);
    assert_eq!(split_edges.len(), 2, "332011 must split into 2 edges");
    assert_eq!(split_edges[0].0, 2);
    assert_eq!(split_edges[1].0, 3);
    assert_ne!(split_edges[0].1, split_edges[1].1);
    assert_eq!(
        split_edges[0].1.base_group_key(),
        split_edges[1].1.base_group_key()
    );
    let expected_unsplit_p = 1.0 / (1.0 + (-1.0f32).exp());
    assert!(
        (split_edges[0].2 + split_edges[1].2 - expected_unsplit_p).abs() < 1e-5,
        "split priors must conserve exact unsplit probability mass"
    );

    // SearchExitTarget takes `max_sub(completed_q)` across sub_targets:
    // Reward Bandana moving onto slot 2 (`sub_target = 3`) with +0.9 vs slot 1 (`sub_target = 2`) with -0.9.
    let bandana_dense = retaim_core::encoder::ENTITY_ID_BASE + i32::from(bandana);
    let eval = PerspectiveSymEval {
        score_side: move |_obs: &[f32], _tok: &[i32], ceq: &[i32], is_me: bool| {
            let (slot1, slot2) = if is_me {
                (&ceq[4..8], &ceq[8..12])
            } else {
                (&ceq[16..20], &ceq[20..24])
            };
            if slot2.contains(&bandana_dense) {
                0.9
            } else if slot1.contains(&bandana_dense) {
                -0.9
            } else {
                0.0
            }
        },
    };
    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 12,
        max_considered_actions: 16,
        ..BeliefSearchConfig::default()
    };
    let mut cache = MatchEvalCache::with_capacity(64);
    let exit = belief_puct_search_blind_exit_with_eval_cache(
        reg,
        &g,
        &eval,
        cfg,
        11,
        4.0,
        Some(&mut cache),
    );
    assert!(exit.policy_valid);
    assert_eq!(exit.decision.action_idx, rl_src);
    assert_eq!(exit.decision.sub_target, 3);
    assert!(
        exit.pi_exit[rl_src] > 0.85 && exit.pi_exit[rl_src] > exit.pi_exit[IDX_DECLARE_END] * 5.0,
        "SearchExitTarget must take max_sub(completed_q), got pi_exit[rl_src]={} vs pi_exit[end]={}",
        exit.pi_exit[rl_src],
        exit.pi_exit[IDX_DECLARE_END]
    );
}

#[test]
fn issue15_lethal_dfs_finds_non_default_sub_target_3130031_and_332010() {
    use retaim_core::v2::primitives::{compute_inserted_vars, ensure_listen_masks};
    use retaim_core::v2::state::{CharEntityInst, SummonInst};

    let reg = &REGISTRY_V2;
    let kohola = reg.find_entity(313003).expect("313003 Koholasaurus");
    let melody = reg.find_entity(112011).expect("112011 MelodyLoop");
    let oz = reg.find_entity(114011).expect("114011 Oz");
    let master_wpn = reg.find_entity(332010).expect("332010 Master of Weaponry");
    let sword = reg.find_entity(311501).expect("311501 TravelersHandySword");
    let cards = [332004u32; 30];

    // 1. Koholasaurus Spiritway: summon 0 = MelodyLoop (heal only), summon 1 = Oz (1 Electro DMG).
    //    Opp active has 1 HP (standbys dead). ONLY sub_target=2 finishes opp in 1 ply!
    let mut g_koh = GameV2::new_game(
        reg,
        [1103, 1202, 1101],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        401,
    )
    .expect("game");
    g_koh.state.phase = PhaseKind::Action;
    g_koh.state.waiting = WaitingV2::Action { who: 0 };
    g_koh.state.players[0].active_char_uid = g_koh.state.players[0].characters[0].uid;
    g_koh.state.players[1].active_char_uid = g_koh.state.players[1].characters[0].uid;
    g_koh.state.players[1].characters[0].hp = 1;
    g_koh.state.players[1].characters[1].hp = 0;
    g_koh.state.players[1].characters[1].alive = false;
    g_koh.state.players[1].characters[2].hp = 0;
    g_koh.state.players[1].characters[2].alive = false;
    g_koh.state.players[0].dice = DicePoolV2::EMPTY;
    g_koh.state.players[0].dice.add(DiceKind::OmniOrAligned, 1);
    g_koh.state.next_uid = g_koh.state.next_uid.max(900);
    g_koh.state.players[0].hands.clear();
    g_koh.state.players[0].characters[0]
        .entities
        .push(CharEntityInst {
            uid: Uid(901),
            def_idx: kohola,
            vars: compute_inserted_vars(
                reg.entities[usize::from(kohola)].var_configs,
                None,
                &[],
                false,
            ),
            ..CharEntityInst::default()
        });
    g_koh.state.players[0].summons.clear();
    for (i, &sd) in [melody, oz].iter().enumerate() {
        g_koh.state.players[0].summons.push(SummonInst {
            uid: Uid(910 + i as u16),
            def_idx: sd,
            vars: compute_inserted_vars(
                reg.entities[usize::from(sd)].var_configs,
                None,
                &[],
                false,
            ),
            ..SummonInst::default()
        });
    }
    g_koh.state.players[0].listen_dirty = true;
    ensure_listen_masks(reg, &mut g_koh.state);
    let lethal_koh = find_forced_lethal_line_with_sub(reg, &g_koh, 0, 3, 2048, 500);
    assert_eq!(
        lethal_koh.and_then(|(d, pv)| pv.first().copied().map(|p| (d, p))),
        Some((1, (IDX_TECHNIQUE, 2))),
        "Koholasaurus Spiritway must find 1-ply lethal targeting Oz (sub_target=2)"
    );
    let raw_koh = choose_raw_tactical_action_with_sub(
        reg,
        &g_koh,
        0,
        g_koh.legal_action_bits(reg),
        &[0.0f32; ACTION_SPACE_SIZE],
    );
    assert_eq!(
        raw_koh,
        (IDX_TECHNIQUE, 2, true),
        "choose_raw_tactical_action_with_sub must preserve Koholasaurus sub_target=2"
    );

    // 2. 332010 Master of Weaponry: Diluc? Use 3 sword chars [Kaeya(0), Xingqiu(1), Keqing(2)]:
    //    Keqing (slot 2, active, 3 Omni exact, E=3 DMG natively, w/ sword=4 DMG).
    //    Opp active HP = 4 (standbys dead). Keqing E (3) misses lethal!
    //    ONLY sub_target = 3 (transferring sword to active Keqing!) enables 4 DMG lethal in 2 plies!
    let mut g_wpn = GameV2::new_game(
        reg,
        [1103, 1202, 1403],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        402,
    )
    .expect("game");
    g_wpn.state.phase = PhaseKind::Action;
    g_wpn.state.waiting = WaitingV2::Action { who: 0 };
    g_wpn.state.players[0].active_char_uid = g_wpn.state.players[0].characters[2].uid;
    g_wpn.state.players[1].active_char_uid = g_wpn.state.players[1].characters[0].uid;
    g_wpn.state.players[1].characters[0].hp = 4;
    g_wpn.state.players[1].characters[1].hp = 0;
    g_wpn.state.players[1].characters[1].alive = false;
    g_wpn.state.players[1].characters[2].hp = 0;
    g_wpn.state.players[1].characters[2].alive = false;
    g_wpn.state.players[0].dice = DicePoolV2::EMPTY;
    g_wpn.state.players[0].dice.add(DiceKind::OmniOrAligned, 3);
    g_wpn.state.next_uid = g_wpn.state.next_uid.max(800);
    g_wpn.state.players[0].hands.clear();
    g_wpn.state.players[0].hands.push(CardInst {
        uid: Uid(801),
        def_idx: master_wpn,
        ..CardInst::default()
    });
    g_wpn.state.players[0].characters[0]
        .entities
        .push(CharEntityInst {
            uid: Uid(810),
            def_idx: sword,
            vars: compute_inserted_vars(
                reg.entities[usize::from(sword)].var_configs,
                None,
                &[],
                false,
            ),
            ..CharEntityInst::default()
        });
    g_wpn.state.players[0].listen_dirty = true;
    ensure_listen_masks(reg, &mut g_wpn.state);
    let lethal_wpn = find_forced_lethal_line_with_sub(reg, &g_wpn, 0, 3, 2048, 500);
    assert_eq!(
        lethal_wpn.and_then(|(d, pv)| pv.first().copied().map(|p| (d, p))),
        Some((2, (IDX_PLAY_BASE + 1, 3))),
        "332010 must find 2-ply forced lethal transferring sword to active Keqing (sub_target=3)"
    );
    let raw_wpn = choose_raw_tactical_action_with_sub(
        reg,
        &g_wpn,
        0,
        g_wpn.legal_action_bits(reg),
        &[0.0f32; ACTION_SPACE_SIZE],
    );
    assert_eq!(
        raw_wpn,
        (IDX_PLAY_BASE + 1, 3, true),
        "choose_raw_tactical_action_with_sub must preserve 332010 sub_target=3"
    );
}

#[test]
fn issue15_sibling_tie_early_stop_distinguishes_sub_target_but_merges_run_occ() {
    let mut tree = SoTree::new(0, 8);
    let key_sub2_ro0 = SemanticMoveKey::pack_full(1, 42, 1, 0, 2, 0, false, false, 0);
    let key_sub3_ro0 = SemanticMoveKey::pack_full(1, 42, 1, 0, 3, 0, false, false, 0);
    let key_sub2_ro1 = SemanticMoveKey::pack_full(1, 42, 1, 0, 2, 1, false, false, 0);
    assert_eq!(key_sub2_ro0.base_group_key(), key_sub3_ro0.base_group_key());
    assert_ne!(
        key_sub2_ro0.run_occ_group_key(),
        key_sub3_ro0.run_occ_group_key()
    );
    assert_eq!(
        key_sub2_ro0.run_occ_group_key(),
        key_sub2_ro1.run_occ_group_key()
    );
    for (ei, (sub, key)) in [
        (2u8, key_sub2_ro0),
        (3u8, key_sub3_ro0),
        (2u8, key_sub2_ro1),
    ]
    .into_iter()
    .enumerate()
    {
        tree.edges.push(SoEdge {
            action_idx: (IDX_PLAY_BASE + 1 + ei) as u8,
            sub_target: sub,
            key,
            prior: 0.33,
            prior_count: 1,
            visits: 200,
            in_flight: 0,
            avail_count: 200,
            value_sum: 200.0 * 0.25,
            first_child: -1,
            next_edge: -1,
        });
    }
    let def_pen = [false; 3];
    // Distinct sub_targets (2 vs 3) must NOT early-stop even when candidates.len() == 2.
    assert!(!sibling_tie_early_stop(
        &[(IDX_PLAY_BASE + 1, 0), (IDX_PLAY_BASE + 2, 1)],
        &tree,
        &def_pen,
        IDX_PLAY_BASE + 1,
        0,
        1,
        0.25,
        0.25,
        200,
        200,
        None,
        false,
    ));
    // Same sub_target differing only in run_occ MUST early-stop.
    assert!(sibling_tie_early_stop(
        &[(IDX_PLAY_BASE + 1, 0), (IDX_PLAY_BASE + 3, 2)],
        &tree,
        &def_pen,
        IDX_PLAY_BASE + 1,
        0,
        2,
        0.25,
        0.25,
        200,
        200,
        None,
        false,
    ));
}

#[test]
fn stage1_def_guard_retains_hand_attachments_and_revealed_opp_cards() {
    use retaim_core::v2::primitives::{compute_inserted_vars, ensure_listen_masks};
    use retaim_core::v2::state::{AttachmentInst, CharEntityInst};
    use retaim_core::v2::types::EntryStatusKind;

    let reg = &REGISTRY_V2;
    let taroumaru_savings = reg.find_entity(302202).expect("302202 Taroumaru's Savings");
    let technique_dmg = reg.find_entity(313001).expect("313001 dmg Technique");
    let placeholder = reg.find_entity(332004).expect("332004 placeholder");
    let cost_inc = reg.find_entity(201).expect("201 CostIncrease");
    let ineffective = reg.find_entity(208).expect("208 IneffectiveWhenPlayed");
    let cards = [332004u32; 30];
    let zero_belief = [0.0f32; PRIVILEGED_DIM];

    // Case 1 (def_guard + opp_evidence = None, Arena 0-dice lethal via revealed 302202 + 313001):
    let mut g1 = GameV2::new_game(
        reg,
        [1103, 1202, 1101],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        707,
    )
    .expect("game1");
    g1.state.phase = PhaseKind::Action;
    g1.state.waiting = WaitingV2::Action { who: 0 };
    g1.state.players[0].active_char_uid = g1.state.players[0].characters[0].uid;
    g1.state.players[0].characters[0].hp = 1;
    g1.state.players[0].characters[1].hp = 0;
    g1.state.players[0].characters[1].alive = false;
    g1.state.players[0].characters[2].hp = 0;
    g1.state.players[0].characters[2].alive = false;
    g1.state.players[1].active_char_uid = g1.state.players[1].characters[0].uid;
    g1.state.players[1].dice = DicePoolV2::EMPTY;
    g1.state.next_uid = g1.state.next_uid.max(900);
    g1.state.players[1].characters[0]
        .entities
        .push(CharEntityInst {
            uid: Uid(905),
            def_idx: technique_dmg,
            vars: compute_inserted_vars(
                reg.entities[usize::from(technique_dmg)].var_configs,
                None,
                &[],
                false,
            ),
            ..CharEntityInst::default()
        });
    g1.state.players[1].hands.clear();
    g1.state.players[1].hands.push(CardInst {
        uid: Uid(910),
        def_idx: taroumaru_savings,
        is_revealed: false,
        ..CardInst::default()
    });
    g1.state.players[1].hands.push(CardInst {
        uid: Uid(911),
        def_idx: taroumaru_savings,
        is_revealed: false,
        ..CardInst::default()
    });
    g1.state.players[0].listen_dirty = true;
    g1.state.players[1].listen_dirty = true;
    ensure_listen_masks(reg, &mut g1.state);

    // 1a. Unrevealed: def_guard strips both 302202 cards -> opp has 0 dice -> VerifiedSafe.
    let (v1a, _, _) = find_defensive_opp_lethal_candidates_tracked(
        reg,
        &g1,
        0,
        &zero_belief,
        &[(IDX_DECLARE_END, 0)],
        None,
        None,
    );
    assert_eq!(v1a, vec![DefGuardVerdict::VerifiedSafe]);

    // 1b. Revealed without attachments: 302202 + 302202 + 3130011 kills p0 in 3 plies -> OppLethal.
    g1.state.players[1].hands.as_mut_slice()[0].is_revealed = true;
    g1.state.players[1].hands.as_mut_slice()[1].is_revealed = true;
    let (v1b, _, _) = find_defensive_opp_lethal_candidates_tracked(
        reg,
        &g1,
        0,
        &zero_belief,
        &[(IDX_DECLARE_END, 0)],
        None,
        None,
    );
    assert_eq!(v1b, vec![DefGuardVerdict::OppLethal]);

    // 1c. Revealed with IneffectiveWhenPlayed (208) attached to Uid(910): only 1 die -> VerifiedSafe.
    g1.state.players[1].attachments.push(AttachmentInst {
        uid: Uid(920),
        host_uid: Uid(910),
        def_idx: ineffective,
        entry_status: EntryStatusKind::Settled,
        layer: 1,
    });
    g1.state.players[1].listen_dirty = true;
    ensure_listen_masks(reg, &mut g1.state);
    let (v1c, _, _) = find_defensive_opp_lethal_candidates_tracked(
        reg,
        &g1,
        0,
        &zero_belief,
        &[(IDX_DECLARE_END, 0)],
        None,
        None,
    );
    assert_eq!(v1c, vec![DefGuardVerdict::VerifiedSafe]);

    // Case 2 (def_guard + Some(&ev), known_hand_slots preserves hc.uid + CostIncrease attachment):
    let mut g2 = GameV2::new_game(
        reg,
        [1103, 1202, 1101],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        708,
    )
    .expect("game2");
    g2.state.phase = PhaseKind::Action;
    g2.state.waiting = WaitingV2::Action { who: 0 };
    g2.state.players[0].active_char_uid = g2.state.players[0].characters[0].uid;
    g2.state.players[0].characters[0].hp = 3;
    g2.state.players[0].characters[1].hp = 0;
    g2.state.players[0].characters[1].alive = false;
    g2.state.players[0].characters[2].hp = 0;
    g2.state.players[0].characters[2].alive = false;
    g2.state.players[1].active_char_uid = g2.state.players[1].characters[0].uid;
    g2.state.players[1].characters[0].energy = 0;
    g2.state.players[1].dice = DicePoolV2::EMPTY;
    g2.state.players[1].dice.add(DiceKind::OmniOrAligned, 3);
    g2.state.next_uid = g2.state.next_uid.max(900);
    g2.state.players[1].hands.clear();
    g2.state.players[1].hands.push(CardInst {
        uid: Uid(910),
        def_idx: placeholder,
        is_revealed: false,
        ..CardInst::default()
    });
    g2.state.players[0].listen_dirty = true;
    g2.state.players[1].listen_dirty = true;
    ensure_listen_masks(reg, &mut g2.state);

    let ev = OppDeckEvidence {
        known_hand_slots: vec![(0, vec![333001], false)],
        min_known_dice: [3, 0, 0, 0, 0, 0, 0, 0],
        ..OppDeckEvidence::default()
    };

    // 2a. No attachment: 0-cost 333001 + 3-die Fischl Normal Attack (2+1=3 dmg) -> OppLethal.
    let (v2a, _, _) = find_defensive_opp_lethal_candidates_tracked(
        reg,
        &g2,
        0,
        &zero_belief,
        &[(IDX_DECLARE_END, 0)],
        None,
        Some(&ev),
    );
    assert_eq!(v2a, vec![DefGuardVerdict::OppLethal]);

    // 2b. CostIncrease (201) attached to Uid(910): preserved in-place -> 333001 costs 1 -> VerifiedSafe.
    g2.state.players[1].attachments.push(AttachmentInst {
        uid: Uid(920),
        host_uid: Uid(910),
        def_idx: cost_inc,
        entry_status: EntryStatusKind::Settled,
        layer: 1,
    });
    g2.state.players[1].listen_dirty = true;
    ensure_listen_masks(reg, &mut g2.state);
    let (v2b, _, _) = find_defensive_opp_lethal_candidates_tracked(
        reg,
        &g2,
        0,
        &zero_belief,
        &[(IDX_DECLARE_END, 0)],
        None,
        Some(&ev),
    );
    assert_eq!(v2b, vec![DefGuardVerdict::VerifiedSafe]);

    // Case 3 (S1 P2 #9: unattached is_revealed opp hand card stays pinned in non-blind determinization):
    let unrev_def = reg.find_entity(332004).expect("332004");
    let pile_def = reg.find_entity(332005).expect("332005");
    let mut g_det = GameV2::new_game(
        reg,
        [1103, 1202, 1101],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        709,
    )
    .expect("game_det");
    g_det.state.next_uid = g_det.state.next_uid.max(900);
    g_det.state.players[1].attachments.clear();
    assert!(g_det.state.players[1].attachments.is_empty());
    g_det.state.players[1].hands.clear();
    g_det.state.players[1].hands.push(CardInst {
        uid: Uid(910),
        def_idx: taroumaru_savings,
        is_revealed: true,
        ..CardInst::default()
    });
    g_det.state.players[1].hands.push(CardInst {
        uid: Uid(911),
        def_idx: unrev_def,
        is_revealed: false,
        ..CardInst::default()
    });
    g_det.state.players[1].hands.push(CardInst {
        uid: Uid(912),
        def_idx: unrev_def,
        is_revealed: false,
        ..CardInst::default()
    });
    g_det.state.players[1].pile.clear();
    for i in 0..10u16 {
        g_det.state.players[1].pile.push(CardInst {
            uid: Uid(930 + i),
            def_idx: if i < 6 { pile_def } else { unrev_def },
            ..CardInst::default()
        });
    }
    let mut unrevealed_changed = false;
    for seed in 1..=32u32 {
        let mut rng = MinStdRng::new(seed);
        let det = sample_belief_determinization(reg, &g_det, 0, &zero_belief, &mut rng);
        let h = det.state.players[1].hands.as_slice();
        assert!(
            h.iter()
                .any(|c| c.uid == Uid(910) && c.def_idx == taroumaru_savings && c.is_revealed),
            "seed={seed}: unattached revealed card Uid(910) must stay pinned in hand"
        );
        if h.iter().any(|c| !c.is_revealed && c.def_idx == pile_def) {
            unrevealed_changed = true;
        }
    }
    assert!(
        unrevealed_changed,
        "pile shuffle must swap at least one unrevealed hand slot across 32 seeds"
    );
}

#[test]
fn stage1_lethal_dfs_por_pruned_copy_does_not_poison_seen_unatt() {
    use retaim_core::v2::primitives::ensure_listen_masks;

    let reg = &REGISTRY_V2;
    let tune_def = reg.find_entity(332004).expect("332004 pure tune card");
    let cards = [332004u32; 30];

    let mut g = GameV2::new_game(
        reg,
        [1401, 1501, 1601],
        &cards,
        [1103, 1202, 1101],
        &cards,
        GameConfigV2::default(),
        710,
    )
    .expect("game");
    g.state.phase = PhaseKind::Action;
    g.state.waiting = WaitingV2::Action { who: 0 };
    g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
    g.state.players[0].characters[0].energy = 3;
    g.state.players[0].dice = DicePoolV2::EMPTY;
    g.state.players[0].dice.add(DiceKind::Electro, 2);
    g.state.players[0].dice.add(DiceKind::Pyro, 1);
    g.state.players[1].active_char_uid = g.state.players[1].characters[0].uid;
    g.state.players[1].characters[0].hp = 4;
    g.state.players[1].characters[1].hp = 0;
    g.state.players[1].characters[1].alive = false;
    g.state.players[1].characters[2].hp = 0;
    g.state.players[1].characters[2].alive = false;
    g.state.next_uid = g.state.next_uid.max(900);
    g.state.players[0].hands.clear();
    g.state.players[0].hands.push(CardInst {
        uid: Uid(901),
        def_idx: tune_def,
        is_revealed: false,
        ..CardInst::default()
    });
    g.state.players[0].hands.push(CardInst {
        uid: Uid(903),
        def_idx: tune_def,
        is_revealed: false,
        ..CardInst::default()
    });
    g.state.players[0].listen_dirty = true;
    g.state.players[1].listen_dirty = true;
    ensure_listen_masks(reg, &mut g.state);
    assert!(is_pure_tune_card(
        reg,
        &g.state.players[0],
        &g.state.players[0].hands.as_slice()[0]
    ));
    assert!(is_pure_tune_card(
        reg,
        &g.state.players[0],
        &g.state.players[0].hands.as_slice()[1]
    ));

    let root_bits = g.legal_action_bits(reg);
    let mut ctx = LethalSolverCtx {
        reg,
        root_game: &g,
        observer: 0,
        root_bits,
        nodes_left: 5_000,
        time_cap: Instant::now() + std::time::Duration::from_secs(5),
        aborted: false,
        hit_depth_limit: false,
        failed_depth: HashMap::new(),
        scratch: Vec::new(),
    };
    let ans = ctx.solve_action(None, 2, false, Some((tune_def, 902)));
    assert_eq!(
        ans,
        Some((IDX_TUNE_BASE + 1, 0)),
        "POR-pruned Uid(901) must not poison seen_unatt for eligible Uid(903) at slot 1"
    );
}

#[test]
fn carryover_fingerprint_tracks_safe_public_fields_without_hidden_leak() {
    use retaim_core::v2::state::{AttachmentInst, CombatStatusInst};
    use retaim_core::v2::types::AuraKind;

    struct ConstEval;
    impl SearchEvaluator for ConstEval {
        fn eval_root_with_belief(&self, _o: &[f32], _t: &[i32], _e: &[i32], m: &[f32]) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for (i, &mv) in m.iter().enumerate() {
                out[i] = if mv > 0.5 { 0.0 } else { -1e9 };
            }
            out
        }
        fn eval_leaves(
            &self,
            _o: &[f32],
            _t: &[i32],
            _e: &[i32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                for i in 0..ACTION_SPACE_SIZE {
                    out[b * LEAVES_STRIDE + i] = if m[b * ACTION_SPACE_SIZE + i] > 0.5 {
                        0.0
                    } else {
                        -1e9
                    };
                }
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            _o: &[f32],
            _t: &[i32],
            _e: &[i32],
            _p: &[f32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let stride = ACTION_SPACE_SIZE + 2;
            let mut out = vec![0.0f32; bsz * stride];
            for b in 0..bsz {
                for i in 0..ACTION_SPACE_SIZE {
                    out[b * stride + i] = if m[b * ACTION_SPACE_SIZE + i] > 0.5 {
                        0.0
                    } else {
                        -1e9
                    };
                }
            }
            out
        }
    }

    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        77,
    )
    .expect("valid test game");
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
    // Add 122041 (DeepDevourersDomain): vars[0] = card0Cost (hidden), vars[2] = cardCount (visible).
    let narwhal_def = reg.find_entity(122041).expect("122041 exists");
    let _ = game.state.players[1]
        .combat_statuses
        .push(CombatStatusInst {
            uid: Uid(880),
            def_idx: narwhal_def,
            vars: [1, 0, 1, 0, 0, 0],
            ..CombatStatusInst::default()
        });
    // Ensure opponent has at least one unrevealed hand card.
    assert!(!game.state.players[1].hands.is_empty());
    game.state.players[1].hands.as_mut_slice()[0].is_revealed = false;
    game.state.players[0].invalidate_listen();
    game.state.players[1].invalidate_listen();

    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 8,
        max_considered_actions: 4,
        ..BeliefSearchConfig::default()
    };
    let mut carry = SearchCarryover::default();
    let base_fp = compute_carryover_fingerprint(reg, &game, 0, 4, false, None);

    // 1. Zero hidden-info leak: mutating unrevealed opp hand card def_idx/not_initial/vars/uninit_vars keeps fp identical.
    let mut hidden_mut = game;
    let alt_def = reg.find_entity(332012).expect("332012 exists");
    let opp_hc0 = &mut hidden_mut.state.players[1].hands.as_mut_slice()[0];
    opp_hc0.def_idx = alt_def;
    opp_hc0.not_initial = true;
    opp_hc0.vars = [7, 8, 9, 10];
    opp_hc0.uninit_vars = true;
    assert_eq!(
        compute_carryover_fingerprint(reg, &hidden_mut, 0, 4, false, None),
        base_fp,
        "unrevealed opp hand fields must NOT affect CarryoverFingerprint"
    );
    // Safe public player/char/extension fields MUST invalidate CarryoverFingerprint.
    let mut pub_mut = game;
    pub_mut.state.players[1].can_charged = !pub_mut.state.players[1].can_charged;
    assert_ne!(
        compute_carryover_fingerprint(reg, &pub_mut, 0, 4, false, None),
        base_fp,
        "opp can_charged change must invalidate CarryoverFingerprint"
    );
    let mut ext_mut = game;
    ext_mut.state.extensions.lunar_reaction_count[1] =
        ext_mut.state.extensions.lunar_reaction_count[1].wrapping_add(1);
    assert_ne!(
        compute_carryover_fingerprint(reg, &ext_mut, 0, 4, false, None),
        base_fp,
        "opp public extension counter change must invalidate CarryoverFingerprint"
    );
    let mut char_mut = game;
    char_mut.state.players[1].characters[0].extra_vars[0] =
        char_mut.state.players[1].characters[0].extra_vars[0].wrapping_add(1);
    assert_ne!(
        compute_carryover_fingerprint(reg, &char_mut, 0, 4, false, None),
        base_fp,
        "opp character extra_vars change must invalidate CarryoverFingerprint"
    );

    // 2. Capture carryover on base state, then confirm identical hit.
    let d1 = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &game,
        &ConstEval,
        cfg.clone(),
        1,
        None,
        None,
        None,
        None,
        Some(&mut carry),
    );
    assert!(!d1.stats.carryover_hit);
    let d2 = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &game,
        &ConstEval,
        cfg.clone(),
        2,
        None,
        None,
        None,
        None,
        Some(&mut carry),
    );
    assert!(d2.stats.carryover_hit);

    // 3. Changing hidden var vars[0] (card0Cost) on 122041 MUST preserve carryover.
    game.state.players[1].combat_statuses.as_mut_slice()[0].vars[0] = 3;
    let d_hidden_var = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &game,
        &ConstEval,
        cfg.clone(),
        3,
        None,
        None,
        None,
        None,
        Some(&mut carry),
    );
    assert!(
        d_hidden_var.stats.carryover_hit,
        "hidden board entity var must not affect CarryoverFingerprint"
    );

    // 4. Changing visible_var vars[2] (cardCount) on 122041 MUST invalidate carryover.
    game.state.players[1].combat_statuses.as_mut_slice()[0].vars[2] = 2;
    let d_vis_var = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &game,
        &ConstEval,
        cfg.clone(),
        4,
        None,
        None,
        None,
        None,
        Some(&mut carry),
    );
    assert!(
        !d_vis_var.stats.carryover_hit,
        "slot >= 2 visible_var change on combat status must invalidate carryover"
    );

    // 5. Changing opponent character aura MUST invalidate carryover.
    game.state.players[1].characters[0].aura = AuraKind::Cryo;
    let d_aura = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &game,
        &ConstEval,
        cfg.clone(),
        5,
        None,
        None,
        None,
        None,
        Some(&mut carry),
    );
    assert!(
        !d_aura.stats.carryover_hit,
        "opponent character aura change must invalidate carryover"
    );

    // 6. Public attachment on an UNREVEALED opponent hand card MUST invalidate carryover.
    let opp_hand_uid = game.state.players[1].hands.as_slice()[0].uid;
    let att_def = reg.find_entity(300012).unwrap_or(narwhal_def);
    let _ = game.state.players[1].attachments.push(AttachmentInst {
        uid: Uid(999),
        host_uid: opp_hand_uid,
        def_idx: att_def,
        layer: 1,
        ..AttachmentInst::default()
    });
    let d_att = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &game,
        &ConstEval,
        cfg,
        6,
        None,
        None,
        None,
        None,
        Some(&mut carry),
    );
    assert!(
        !d_att.stats.carryover_hit,
        "public attachment on unrevealed opponent hand card must invalidate carryover"
    );
}

#[test]
fn batch_j_opp_tune_multi_bucket_empowerment_and_narwhal() {
    use retaim_core::v2::state::{AttachmentInst, CombatStatusInst, GameConfigV2};
    use retaim_core::v2::types::common_id;

    let reg = &REGISTRY_V2;
    let emp_def = reg
        .find_entity(common_id::EMPOWERMENT)
        .expect("206 Empowerment");
    let narwhal_def = reg.find_entity(122041).expect("122041 DeepDevourersDomain");
    let cost0 = reg
        .find_entity(332005)
        .expect("332005 Changing Shifts cost 0");
    let cost3 = reg
        .find_entity(311303)
        .expect("311303 Wolf's Gravestone cost 3");
    let paimon = reg.find_entity(322001).expect("322001 Paimon cost 3");
    let cards = [332004u32; 30];

    let mut game = GameV2::new_game(
        reg,
        [1103, 1202, 1101],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        0xBA7C_1001,
    )
    .expect("valid test game");
    game.state.phase = retaim_core::v2::types::PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 1 };
    game.state.players[1].hands.clear();
    // Slot 0: cost 3 (Empowerment attached -> tunes to Omni), Slot 1: cost 0 normal, Slot 2: cost 3 normal.
    for (i, d) in [cost3, cost0, paimon].into_iter().enumerate() {
        let _ = game.state.players[1].hands.push(CardInst {
            uid: Uid(400 + i as u16),
            def_idx: d,
            ..CardInst::default()
        });
    }
    let _ = game.state.players[1].attachments.push(AttachmentInst {
        uid: Uid(900),
        host_uid: Uid(400),
        def_idx: emp_def,
        layer: 1,
        ..AttachmentInst::default()
    });
    let bits =
        (1u128 << IDX_TUNE_BASE) | (1u128 << (IDX_TUNE_BASE + 1)) | (1u128 << (IDX_TUNE_BASE + 2));
    let mut lp = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
    lp[IDX_TUNE_BASE] = -1.0; // Empowerment slot 0
    lp[IDX_TUNE_BASE + 1] = -2.0; // cost 0 slot 1
    lp[IDX_TUNE_BASE + 2] = -0.5; // cost 3 slot 2 (highest prior among normal)

    // 1. Empowerment 206 splits Omni-yield tuning from the 2 normal cards (exactly 2 buckets).
    let mut out_emp = [(SemanticMoveKey::pack(0, 0, 0, 0), 0u8, 0u8, 0.0f32); MAX_SEMANTIC_EDGES];
    let n_emp =
        build_semantic_groups_game(reg, Some(&game), &game.state, bits, &lp, true, &mut out_emp);
    assert_eq!(n_emp, 2, "Empowerment must split into 2 opp tune buckets");
    for &(k, _, _, _) in &out_emp[..n_emp] {
        assert!(is_opp_tune_bucket(k));
    }
    let normal_grp = out_emp[..n_emp]
        .iter()
        .find(|g| g.0 == OPP_TUNE_COLLAPSED_KEY)
        .expect("normal opp tune bucket present");
    assert_eq!(
        normal_grp.1 as usize,
        IDX_TUNE_BASE + 2,
        "normal bucket must keep its own highest-prior slot"
    );
    let omni_grp = out_emp[..n_emp]
        .iter()
        .find(|g| g.0 != OPP_TUNE_COLLAPSED_KEY)
        .expect("Empowerment Omni bucket present");
    assert_eq!(omni_grp.1 as usize, IDX_TUNE_BASE);

    // 2. Without 122041, removing Empowerment collapses all 3 into OPP_TUNE_COLLAPSED_KEY.
    game.state.players[1].attachments.clear();
    let mut out_plain = [(SemanticMoveKey::pack(0, 0, 0, 0), 0u8, 0u8, 0.0f32); MAX_SEMANTIC_EDGES];
    let n_plain = build_semantic_groups_game(
        reg,
        Some(&game),
        &game.state,
        bits,
        &lp,
        true,
        &mut out_plain,
    );
    assert_eq!(n_plain, 1);
    assert_eq!(out_plain[0].0, OPP_TUNE_COLLAPSED_KEY);
    assert_eq!(out_plain[0].1 as usize, IDX_TUNE_BASE + 2);

    // 3. With Narwhal 122041 on board, cost-0 and cost-3 split into 2 buckets, while the two cost-3 cards collapse!
    let _ = game.state.players[1]
        .combat_statuses
        .push(CombatStatusInst {
            uid: Uid(901),
            def_idx: narwhal_def,
            entry_status: retaim_core::v2::types::EntryStatusKind::Settled,
            vars: [0; 6],
        });
    let mut out_nar = [(SemanticMoveKey::pack(0, 0, 0, 0), 0u8, 0u8, 0.0f32); MAX_SEMANTIC_EDGES];
    let n_nar =
        build_semantic_groups_game(reg, Some(&game), &game.state, bits, &lp, true, &mut out_nar);
    assert_eq!(
        n_nar, 2,
        "Narwhal 122041 must split cost-0 vs cost-3 tuning"
    );
    for &(k, _, _, _) in &out_nar[..n_nar] {
        assert!(is_opp_tune_bucket(k));
        assert_ne!(k, OPP_TUNE_COLLAPSED_KEY);
    }
    let c3_grp = out_nar[..n_nar]
        .iter()
        .find(|g| g.0 == opp_tune_bucket_key(reg, &game.state, IDX_TUNE_BASE))
        .expect("cost-3 bucket present");
    assert_eq!(
        c3_grp.1 as usize,
        IDX_TUNE_BASE + 2,
        "cost-3 bucket must retain highest-prior slot 2 over slot 0"
    );
}

#[test]
fn batch_j_perspective_sym_eval_negates_swapped_seats() {
    let reg = &REGISTRY_V2;
    let bandana = reg.find_entity(312011).expect("312011");
    let bandana_dense = retaim_core::encoder::ENTITY_ID_BASE + i32::from(bandana);

    let eval = PerspectiveSymEval {
        score_side: move |_: &[f32], _: &[i32], ceq: &[i32], is_me: bool| {
            let (s1, s2) = if is_me {
                (&ceq[4..8], &ceq[8..12])
            } else {
                (&ceq[16..20], &ceq[20..24])
            };
            if s2.contains(&bandana_dense) {
                0.75
            } else if s1.contains(&bandana_dense) {
                -0.25
            } else {
                0.0
            }
        },
    };

    let mut eq_p0 = vec![0i32; CHAR_EQUIP_SLOTS];
    eq_p0[8] = bandana_dense; // me slot 2 -> +0.75
    eq_p0[16] = bandana_dense; // opp slot 1 -> -0.25
    let mut eq_p1 = vec![0i32; CHAR_EQUIP_SLOTS];
    eq_p1[4] = bandana_dense; // swapped: me slot 1 -> -0.25
    eq_p1[20] = bandana_dense; // swapped: opp slot 2 -> +0.75

    let obs = vec![0.0f32; ACTOR_OBS_DIM];
    let tok = vec![0i32; NUM_ENTITY_TOKENS];
    let mask = vec![1.0f32; ACTION_SPACE_SIZE];
    let v0 = eval.eval_leaves(&obs, &tok, &eq_p0, &mask, 1)[ACTION_SPACE_SIZE];
    let v1 = eval.eval_leaves(&obs, &tok, &eq_p1, &mask, 1)[ACTION_SPACE_SIZE];
    assert!((v0 - 1.0).abs() < 1e-6 && (v0 + v1).abs() < 1e-6);
}

#[test]
fn high_var_prior_penalty_blocks_noisy_overrides_and_preserves_tactical_gems() {
    // 1. Low/moderate inter-world variance (<= 0.25) or unavailable -> exact 0.0 (preserves
    //    all deterministic / low-variance superhuman overrides regardless of prior).
    assert_eq!(high_var_prior_penalty(-6.82, Some(0.118), false), 0.0);
    assert_eq!(high_var_prior_penalty(-4.77, Some(0.156), false), 0.0);
    assert_eq!(high_var_prior_penalty(-9.50, Some(0.25), false), 0.0);
    assert_eq!(high_var_prior_penalty(-9.50, None, false), 0.0);
    // Stochastic / InitActives roots always return 0.0.
    assert_eq!(high_var_prior_penalty(-9.50, Some(0.50), true), 0.0);

    // 2. High-variance extreme-prior noise overrides (e.g. p=1e-4, wstd=0.359, dQ=+0.032 or
    //    wstd=0.325, dQ=+0.091) are cleanly outweighed by base prior_floor (-0.024) + var penalty.
    let base_floor = 0.006 * (-4.0f32);
    let pen_r3_end = high_var_prior_penalty(-9.22, Some(0.359), false);
    assert!(
        0.032 + base_floor + pen_r3_end < 0.0,
        "expected p=1e-4 wstd=0.359 +0.032 noise override to be blocked (pen={pen_r3_end})"
    );
    let pen_r1_greed = high_var_prior_penalty(-9.76, Some(0.325), false);
    assert!(
        0.091 + base_floor + pen_r1_greed < 0.0,
        "expected p=1e-4 wstd=0.325 +0.091 noise override to be blocked (pen={pen_r1_greed})"
    );

    // 3. Genuine large tactical finds (+0.40 Q) still easily win even under high variance
    //    because the penalty is capped at -0.25 Q.
    let pen_mod_var = high_var_prior_penalty(-3.61, Some(0.273), false);
    assert!(
        0.402 + base_floor + pen_mod_var > 0.35,
        "expected +0.402 tactical find at wstd=0.273 to win cleanly (pen={pen_mod_var})"
    );
    let pen_extreme = high_var_prior_penalty(-12.0, Some(0.90), false);
    assert!((pen_extreme + 0.25).abs() < 1e-6);
    assert!(0.40 + base_floor + pen_extreme > 0.10);

    // 4. Red-Team blocker regression: a `def_penalized` top-prior blunder must NEVER anchor
    //    `high_var_prior_penalty` against a safe lower-prior counter-move and overpower `-0.18`.
    let cands_def = [(0usize, 0usize), (1usize, 1usize)];
    let lps_def = [-0.01f32, -9.20f32];
    let def_pen_flags = [true, false];
    let anchor_safe = high_var_prior_anchor(&cands_def, &lps_def, &def_pen_flags);
    assert_eq!(anchor_safe, Some((-9.20, 1)));
    // Safe move `1` is the anchor -> `0.0` penalty; lethal move `0` gets `var_rel > 0 -> 0.0`
    // and keeps its `-0.18` `def_pen`, so safe move `1` cleanly beats `0`.
    let score_lethal = 0.10 - 0.18 + high_var_prior_penalty(-0.01 - (-9.20), Some(0.45), false);
    let score_safe = 0.15 + base_floor;
    assert!(
        score_safe > score_lethal,
        "safe move ({score_safe}) must beat def_penalized top-prior ({score_lethal}) under high variance"
    );

    // 5. With 3 survivors [A(def_pen, -0.01), B(safe, -2.0), C(safe, -9.5)], anchor is safe B.
    let cands_3 = [(0, 0), (1, 1), (2, 2)];
    let lps_3 = [-0.01f32, -2.0, -9.5];
    let def_3 = [true, false, false];
    assert_eq!(
        high_var_prior_anchor(&cands_3, &lps_3, &def_3),
        Some((-2.0, 1))
    );

    // 6. When no eligible survivor has a finite log-prior, anchor is None (no phantom penalty).
    let lps_nonfinite = [f32::NEG_INFINITY, f32::NAN];
    let no_def = [false, false];
    assert_eq!(
        high_var_prior_anchor(&cands_def, &lps_nonfinite, &no_def),
        None
    );
}

#[test]
fn probe_voi_uses_searching_rooms_scope() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct ScopedRoomsEval {
        searching: Arc<AtomicUsize>,
        observed_rooms: Arc<AtomicUsize>,
    }
    impl SearchEvaluator for ScopedRoomsEval {
        fn active_rooms(&self) -> usize {
            self.searching.load(Ordering::Relaxed).max(1)
        }
        fn enter_search_scope(&self) -> Option<crate::evaluator::InMatchRoomGuard> {
            Some(crate::evaluator::InMatchRoomGuard::acquire(Arc::clone(
                &self.searching,
            )))
        }
        fn eval_root_with_belief(&self, _o: &[f32], _t: &[i32], _e: &[i32], m: &[f32]) -> Vec<f32> {
            self.observed_rooms
                .store(self.active_rooms(), Ordering::Relaxed);
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for (i, &mv) in m.iter().enumerate() {
                out[i] = if mv > 0.5 { 0.0 } else { -1e9 };
            }
            out
        }
        fn eval_leaves(
            &self,
            _o: &[f32],
            _t: &[i32],
            _e: &[i32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for r in 0..bsz {
                for i in 0..ACTION_SPACE_SIZE {
                    out[r * LEAVES_STRIDE + i] = if m[r * ACTION_SPACE_SIZE + i] > 0.5 {
                        0.0
                    } else {
                        -1e9
                    };
                }
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            o: &[f32],
            t: &[i32],
            e: &[i32],
            _p: &[f32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            let base = self.eval_leaves(o, t, e, m, bsz);
            for r in 0..bsz {
                out[r * LEAVES_ORACLE_STRIDE..r * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE]
                    .copy_from_slice(
                        &base[r * LEAVES_STRIDE..r * LEAVES_STRIDE + ACTION_SPACE_SIZE],
                    );
            }
            out
        }
    }

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        19,
    )
    .unwrap();
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
    game.state.players[0].invalidate_listen();

    let searching = Arc::new(AtomicUsize::new(0));
    let observed = Arc::new(AtomicUsize::new(0));
    let eval = ScopedRoomsEval {
        searching: Arc::clone(&searching),
        observed_rooms: Arc::clone(&observed),
    };
    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 8,
        max_considered_actions: 4,
        probe_voi: true,
        ..BeliefSearchConfig::default()
    };
    let _ = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg, &game, &eval, cfg, 7, None, None, None, None, None,
    );
    assert_eq!(
        observed.load(Ordering::Relaxed),
        1,
        "only this room is searching, so probe_voi scope must report active_rooms == 1"
    );
    assert_eq!(
        searching.load(Ordering::Relaxed),
        0,
        "search scope guard must decrement searching_rooms on exit"
    );
}

#[test]
fn phase_budget_conservation_rolls_unspent_sims_into_final_phase() {
    struct FlatEval;
    impl SearchEvaluator for FlatEval {
        fn eval_root_with_belief(&self, _o: &[f32], _t: &[i32], _e: &[i32], m: &[f32]) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for (i, &mv) in m.iter().enumerate() {
                out[i] = if mv > 0.5 { 0.0 } else { -1e9 };
            }
            out
        }
        fn eval_leaves(
            &self,
            _o: &[f32],
            _t: &[i32],
            _e: &[i32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for r in 0..bsz {
                for i in 0..ACTION_SPACE_SIZE {
                    out[r * LEAVES_STRIDE + i] = if m[r * ACTION_SPACE_SIZE + i] > 0.5 {
                        0.0
                    } else {
                        -1e9
                    };
                }
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            o: &[f32],
            t: &[i32],
            e: &[i32],
            _p: &[f32],
            m: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            let base = self.eval_leaves(o, t, e, m, bsz);
            for r in 0..bsz {
                out[r * LEAVES_ORACLE_STRIDE..r * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE]
                    .copy_from_slice(
                        &base[r * LEAVES_STRIDE..r * LEAVES_STRIDE + ACTION_SPACE_SIZE],
                    );
            }
            out
        }
    }

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        43,
    )
    .unwrap();
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
    game.state.players[0].invalidate_listen();

    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 24,
        max_considered_actions: 8,
        adaptive_budget: false,
        ..BeliefSearchConfig::default()
    };
    let total_budget = cfg.num_worlds * cfg.sims_per_world;
    let d = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg, &game, &FlatEval, cfg, 99, None, None, None, None, None,
    );
    // Dynamic `rem_budget / phases_left` should spend nearly the entire budget (no stranded remainder).
    assert!(
        d.sims_used + 4 >= total_budget,
        "expected dynamic phase budget to conserve sims: sims_used={} total_budget={}",
        d.sims_used,
        total_budget
    );
}

#[test]
fn two_tier_fast_leaf_routes_depth2_and_prevents_cache_poisoning() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TwoTierMock {
        flagship_calls: AtomicUsize,
        fast_calls: AtomicUsize,
    }

    impl SearchEvaluator for TwoTierMock {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for i in 0..ACTION_SPACE_SIZE {
                out[i] = if mask[i] > 0.5 {
                    -0.5
                } else {
                    f32::NEG_INFINITY
                };
            }
            out
        }

        fn eval_leaves(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            self.flagship_calls.fetch_add(bsz, Ordering::Relaxed);
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    row[i] = if mask[b * ACTION_SPACE_SIZE + i] > 0.5 {
                        -0.5
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                row[ACTION_SPACE_SIZE] = 0.25;
            }
            out
        }

        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_v: &[f32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            for b in 0..bsz {
                let row = &mut out[b * LEAVES_ORACLE_STRIDE..(b + 1) * LEAVES_ORACLE_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    row[i] = if mask[b * ACTION_SPACE_SIZE + i] > 0.5 {
                        -0.5
                    } else {
                        f32::NEG_INFINITY
                    };
                }
            }
            out
        }

        fn has_fast_leaf(&self) -> bool {
            true
        }

        fn eval_fast_leaves_deck(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _my_deck: Option<&[i32]>,
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            self.fast_calls.fetch_add(bsz, Ordering::Relaxed);
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                for i in 0..ACTION_SPACE_SIZE {
                    row[i] = if mask[b * ACTION_SPACE_SIZE + i] > 0.5 {
                        -0.5
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                row[ACTION_SPACE_SIZE] = -0.25;
            }
            out
        }
    }

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        42,
    )
    .unwrap();
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::SwitchHands(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::ChooseActive(0));
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    let _ = game.step_rl(reg, Action::from_index(IDX_REROLL_BASE, false).unwrap());
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
    game.state.players[0].invalidate_listen();

    let eval = TwoTierMock {
        flagship_calls: AtomicUsize::new(0),
        fast_calls: AtomicUsize::new(0),
    };
    let mut cache = MatchEvalCache::with_capacity(256);
    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 32,
        max_considered_actions: 4,
        adaptive_budget: false,
        ..BeliefSearchConfig::default()
    };
    let d = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
        reg,
        &game,
        &eval,
        cfg,
        77,
        None,
        None,
        None,
        Some(&mut cache),
        None,
    );
    assert!(d.stats.max_depth >= 2);
    let fc = eval.flagship_calls.load(Ordering::Relaxed);
    let fastc = eval.fast_calls.load(Ordering::Relaxed);
    assert!(fc > 0, "d == 1 leaves must route to Flagship");
    assert!(fastc > 0, "d >= 2 leaves must route to FastLeaf");

    // Verify anti-poisoning salt: a FastLeaf entry at `h ^ SALT` never satisfies a Flagship `d == 1` lookup.
    const SALT: u64 = 0x517C_C1B7_2722_0A95;
    let sentinel_h = 0x1234_5678_9ABC_DEF0_u64;
    let mut test_cache = MatchEvalCache::with_capacity(8);
    test_cache.insert(sentinel_h ^ SALT, ([0.0; ACTION_SPACE_SIZE], -0.9));
    assert!(test_cache.get(&sentinel_h).is_none());
    assert!(test_cache.get(&(sentinel_h ^ SALT)).is_some());
    test_cache.insert(sentinel_h, ([0.0; ACTION_SPACE_SIZE], 0.9));
    let hit_flagship_first = test_cache
        .get(&sentinel_h)
        .or_else(|| test_cache.get(&(sentinel_h ^ SALT)))
        .unwrap();
    assert!((hit_flagship_first.1 - 0.9).abs() < 1e-6);
}

#[test]
fn schema_version_10_dispatches_v10_encoder_and_priv96() {
    use std::cell::RefCell;

    struct RecordingEval {
        schema: u32,
        last_root_obs: RefCell<Vec<f32>>,
        oracle_priv_lens: RefCell<Vec<usize>>,
    }

    impl SearchEvaluator for RecordingEval {
        fn schema_version(&self) -> u32 {
            self.schema
        }
        fn eval_root_with_belief(
            &self,
            obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            *self.last_root_obs.borrow_mut() = obs.to_vec();
            let mut row = vec![0.0f32; ROOT_BELIEF_STRIDE];
            let legal = mask.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
            let lp = -(legal.ln());
            for i in 0..ACTION_SPACE_SIZE {
                row[i] = if mask[i] > 0.5 { lp } else { -1e9 };
            }
            row
        }
        fn eval_leaves(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                let m = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                let legal = m.iter().filter(|&&x| x > 0.5).count().max(1) as f32;
                let lp = -(legal.ln());
                for i in 0..ACTION_SPACE_SIZE {
                    out[b * LEAVES_STRIDE + i] = if m[i] > 0.5 { lp } else { -1e9 };
                }
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            priv_v: &[f32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            assert_eq!(priv_v.len() % bsz, 0, "priv_v len not divisible by bsz");
            self.oracle_priv_lens.borrow_mut().push(priv_v.len() / bsz);
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            for b in 0..bsz {
                let m = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                let legal = m.iter().filter(|&&x| x > 0.5).count().max(1) as f32;
                let lp = -(legal.ln());
                for i in 0..ACTION_SPACE_SIZE {
                    out[b * LEAVES_ORACLE_STRIDE + i] = if m[i] > 0.5 { lp } else { -1e9 };
                }
                out[b * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE] = 0.5;
                out[b * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE + 1] = 0.5;
            }
            out
        }
    }

    let deck = [332004u32; 30];
    let mut g = GameV2::new_game(
        &REGISTRY_V2,
        [1101, 1201, 1301],
        &deck,
        [1401, 1501, 1601],
        &deck,
        GameConfigV2::default(),
        42,
    )
    .unwrap();
    let _ = g.step_rl(&REGISTRY_V2, Action::SwitchHands(0));
    let _ = g.step_rl(&REGISTRY_V2, Action::SwitchHands(0));
    let _ = g.step_rl(&REGISTRY_V2, Action::ChooseActive(0));
    let _ = g.step_rl(&REGISTRY_V2, Action::ChooseActive(0));
    let _ = g.step_rl(
        &REGISTRY_V2,
        Action::from_index(IDX_REROLL_BASE, false).unwrap(),
    );
    let _ = g.step_rl(
        &REGISTRY_V2,
        Action::from_index(IDX_REROLL_BASE, false).unwrap(),
    );
    g.state.phase = PhaseKind::Action;
    g.state.waiting = WaitingV2::Action { who: 0 };
    g.state.players[0].dice = DicePoolV2::EMPTY;
    g.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
    g.state.players[0].invalidate_listen();
    let mut exp_v9 = [0.0f32; ACTOR_OBS_DIM];
    let mut exp_v10 = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut eq = [0i32; CHAR_EQUIP_SLOTS];
    let mut mask = [0.0f32; ACTION_SPACE_SIZE];
    let bits = g.legal_action_bits(&REGISTRY_V2);
    retaim_core::encoder::encode_actor_f32_mask_with_bits(
        &REGISTRY_V2,
        &g,
        bits,
        &mut exp_v9,
        &mut tok,
        &mut eq,
        &mut mask,
    );
    retaim_core::encoder_v10::encode_actor_f32_mask_with_bits_v10(
        &REGISTRY_V2,
        &g,
        bits,
        &mut exp_v10,
        &mut tok,
        &mut eq,
        &mut mask,
    );

    let cfg = BeliefSearchConfig {
        num_worlds: 2,
        sims_per_world: 4,
        max_considered_actions: 4,
        use_opp_oracle_leaf: true,
        ..BeliefSearchConfig::default()
    };
    let e9 = RecordingEval {
        schema: 9,
        last_root_obs: RefCell::new(Vec::new()),
        oracle_priv_lens: RefCell::new(Vec::new()),
    };
    let e10 = RecordingEval {
        schema: 10,
        last_root_obs: RefCell::new(Vec::new()),
        oracle_priv_lens: RefCell::new(Vec::new()),
    };
    let _ = belief_puct_search_blind_detailed_with_eval(
        &REGISTRY_V2,
        &g,
        &e9,
        cfg.clone(),
        7,
        None,
        None,
        None,
    );
    let _ = belief_puct_search_blind_detailed_with_eval(
        &REGISTRY_V2,
        &g,
        &e10,
        cfg,
        7,
        None,
        None,
        None,
    );

    assert_ne!(exp_v9, exp_v10, "v9 and v10 actor obs must differ");
    assert_eq!(e9.last_root_obs.borrow().as_slice(), &exp_v9);
    assert_eq!(e10.last_root_obs.borrow().as_slice(), &exp_v10);
    assert!(!e9.oracle_priv_lens.borrow().is_empty());
    assert!(!e10.oracle_priv_lens.borrow().is_empty());
    for &len in e9.oracle_priv_lens.borrow().iter() {
        assert_eq!(len, PRIVILEGED_DIM);
    }
    for &len in e10.oracle_priv_lens.borrow().iter() {
        assert_eq!(len, retaim_core::encoder_v10::V10_PRIVILEGED_DIM);
    }
}

#[test]
fn root_kind_matrix_isolates_non_action_roots() {
    let cases = [
        (
            WaitingV2::Action { who: 0 },
            RootKind::Action,
            false,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            0.006,
            false,
        ),
        (
            WaitingV2::ChooseActive {
                who: 0,
                is_init: true,
            },
            RootKind::InitActives,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            true,
            false,
            false,
            0.010,
            true,
        ),
        (
            WaitingV2::ChooseActive {
                who: 0,
                is_init: false,
            },
            RootKind::DeathSwitch,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            true,
            true,
            true,
            true,
            0.006,
            false,
        ),
        (
            WaitingV2::SelectCard {
                who: 0,
                candidates: [0; 5],
                count: 3,
                kind: 0,
            },
            RootKind::SelectCard,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            true,
            true,
            true,
            true,
            0.006,
            false,
        ),
        (
            WaitingV2::SelectOption { who: 0, count: 3 },
            RootKind::SelectOption,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            true,
            true,
            true,
            true,
            0.006,
            false,
        ),
        (
            WaitingV2::SwitchHands { who: 0 },
            RootKind::Mulligan,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            0.022,
            true,
        ),
        (
            WaitingV2::RerollDice {
                who: 0,
                remaining: 2,
            },
            RootKind::Reroll,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            0.022,
            true,
        ),
    ];
    for (
        w,
        exp_kind,
        stoch,
        nucleus,
        ood,
        hv,
        dg,
        ldfs,
        voi,
        sib,
        hc,
        qep,
        carry,
        exit_ok,
        pfloor,
        resample,
    ) in cases
    {
        let rk = RootKind::from_waiting(w);
        assert_eq!(rk, exp_kind);
        assert_eq!(rk.is_stochastic_root(), stoch);
        assert_eq!(rk.allows_nucleus_pruning(), nucleus);
        assert_eq!(rk.allows_ood_tail(), ood);
        assert_eq!(rk.allows_high_var_penalty(), hv);
        assert_eq!(rk.allows_def_guard(), dg);
        assert_eq!(rk.allows_lethal_dfs(), ldfs);
        assert_eq!(rk.allows_voi_probe_commit(), voi);
        assert_eq!(rk.allows_sibling_tie_stop(), sib);
        assert_eq!(rk.allows_high_conf_stop(), hc);
        assert_eq!(rk.allows_quantal_eps_pool(), qep);
        assert_eq!(rk.allows_particle_carryover(), carry);
        assert_eq!(rk.is_exit_policy_valid_root(), exit_ok);
        assert!((rk.prior_floor() - pfloor).abs() < 1e-6);
        assert_eq!(rk.resamples_rng(), resample);
    }
    assert_eq!(RootKind::Mulligan.budget_cap(4096), 1024);
    assert_eq!(RootKind::Reroll.budget_cap(4096), 1024);
    assert_eq!(RootKind::InitActives.budget_cap(4096), 1536);
    assert_eq!(RootKind::DeathSwitch.budget_cap(4096), 1536);
    assert_eq!(RootKind::SelectCard.budget_cap(4096), 2048);
    assert_eq!(RootKind::SelectOption.budget_cap(4096), 2048);
    assert_eq!(RootKind::Action.budget_cap(4096), 4096);
}

#[test]
fn challenger_attributed_std_fixes_high_var_anchor_inversion() {
    // Safe challenger (std_a = 0.08) vs high-variance 332044 anchor (std_b = 0.55): zero penalty!
    let safe_vs_gamble = challenger_attributed_std(PairedCrnStats {
        diff_std: 0.55,
        std_a: 0.08,
        std_b: 0.55,
        n_shared: 16,
    });
    assert!(
        safe_vs_gamble < 0.01,
        "expected safe challenger attribution ~0, got {safe_vs_gamble}"
    );
    assert_eq!(
        high_var_prior_penalty(-6.0, Some(safe_vs_gamble), false),
        0.0
    );

    // Noisy 332044 challenger (std_a = 0.55) vs safe anchor (std_b = 0.08): full skepticism preserved!
    let gamble_vs_safe = challenger_attributed_std(PairedCrnStats {
        diff_std: 0.55,
        std_a: 0.55,
        std_b: 0.08,
        n_shared: 16,
    });
    assert!(
        gamble_vs_safe > 0.50,
        "expected gamble challenger attribution >0.50, got {gamble_vs_safe}"
    );
    assert!(high_var_prior_penalty(-9.2, Some(gamble_vs_safe), false) < -0.20);

    // Correlated board uncertainty (both 0.50, diff_std = 0.05): CRN invariance preserved!
    let correlated = challenger_attributed_std(PairedCrnStats {
        diff_std: 0.05,
        std_a: 0.50,
        std_b: 0.50,
        n_shared: 16,
    });
    assert!((correlated - 0.05).abs() < 1e-4);
    assert_eq!(high_var_prior_penalty(-9.2, Some(correlated), false), 0.0);
}

#[test]
fn match_eval_cache_recency_eviction_keeps_hot_entries_without_cliff() {
    let mut cache = MatchEvalCache::with_capacity(MATCH_EVAL_CACHE_CAP);
    let lp = [0.0f32; ACTION_SPACE_SIZE];
    for k in 0..MATCH_EVAL_CACHE_CAP as u64 {
        cache.insert(k, (lp, k as f32));
    }
    assert_eq!(cache.len(), MATCH_EVAL_CACHE_CAP);
    // Touch key 0 via `&self` `get` right before eviction trigger so it is the hottest entry.
    assert!(cache.get(&0).is_some());
    // Insert one more key -> evicts ~25% oldest, keeping ~75% (no full-clear cliff!).
    cache.insert(MATCH_EVAL_CACHE_CAP as u64, (lp, -1.0));
    let expected_post = (MATCH_EVAL_CACHE_CAP * 3) / 4 + 1;
    assert_eq!(
        cache.len(),
        expected_post,
        "expected non-cliff 75% retention + new key ({expected_post}), got {}",
        cache.len()
    );
    assert!(
        cache.get(&0).is_some(),
        "hot key 0 touched via get(&self) must survive eviction"
    );
    assert!(
        cache.get(&(MATCH_EVAL_CACHE_CAP as u64)).is_some(),
        "newly inserted key must be present"
    );
    assert!(
        cache.get(&1).is_none(),
        "oldest untouched key 1 must be evicted"
    );
}

#[test]
fn stratified_roll_crn_preserves_uniform_marginal_and_cuts_variance() {
    use retaim_core::v2::types::DiceKind;

    let reg = &REGISTRY_V2;
    // Vanilla no-ModifyRoll decks so `rand_cnt == 8` and every lane marginal is strictly 1/8.
    let vanilla_cards = [332004u32; 30];
    let mut base = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &vanilla_cards,
        [1401, 1501, 1601],
        &vanilla_cards,
        GameConfigV2 {
            always_omni: false,
            ..GameConfigV2::default()
        },
        101,
    )
    .expect("new game");
    base.step_rl(reg, Action::SwitchHands(0));
    base.step_rl(reg, Action::SwitchHands(0));
    base.step_rl(reg, Action::ChooseActive(0));
    base.step_rl(reg, Action::ChooseActive(0));
    assert_eq!(base.state.phase, PhaseKind::Roll);
    let act_slot = base.state.players[0].active_slot().unwrap();
    let cdef = &reg.characters[base.state.players[0].characters[act_slot].def_idx as usize];
    let active_dk = tag_bit::element_from_tags(cdef.tags);

    let k = 32usize;
    let rounds = 400u16;
    let mut face_counts = [0u64; 8];
    let mut means_strat = Vec::with_capacity(usize::from(rounds));
    let mut means_iid = Vec::with_capacity(usize::from(rounds));

    for round in 1..=rounds {
        let root_salt = 12345u32 + u32::from(round);
        let mut useful_strat = [0.0f64; 32];
        let mut useful_iid = [0.0f64; 32];
        for pid in 0..k {
            let salt = root_salt.wrapping_mul(0x9E37_79B1)
                ^ (u32::from(pid as u8)
                    .wrapping_add(1)
                    .wrapping_mul(0x85EB_CA77));
            // Exercise real `RollPhase` transition cleanly via `DeclareEnd` -> `End` -> Round 2 `Roll`
            // (varying `root_salt` instead of `state.round` so `round >= max_rounds` never ends the game).
            let mut r_s = base;
            r_s.search_round_rng_salt = Some(salt.max(1));
            r_s.search_roll_stratify = Some((pid as u8, k as u8, root_salt));
            r_s.step_rl(reg, Action::RerollKeepMask(0x7F));
            r_s.step_rl(reg, Action::RerollKeepMask(0x7F));
            r_s.step_rl(reg, Action::DeclareEnd);
            r_s.step_rl(reg, Action::DeclareEnd);
            assert_eq!(r_s.state.phase, PhaseKind::Roll);
            assert_eq!(r_s.state.round, 2);

            let mut r_i = base;
            r_i.search_round_rng_salt = Some(salt.max(1));
            r_i.search_roll_stratify = None;
            r_i.step_rl(reg, Action::RerollKeepMask(0x7F));
            r_i.step_rl(reg, Action::RerollKeepMask(0x7F));
            r_i.step_rl(reg, Action::DeclareEnd);
            r_i.step_rl(reg, Action::DeclareEnd);
            assert_eq!(r_i.state.phase, PhaseKind::Roll);
            assert_eq!(r_i.state.round, 2);

            let ps = r_s.state.players[0].dice;
            let pi = r_i.state.players[0].dice;
            for (lane, cnt) in face_counts.iter_mut().enumerate() {
                *cnt += u64::from(ps.count_lane(lane));
            }
            useful_strat[pid] = f64::from(ps.count(DiceKind::OmniOrAligned) + ps.count(active_dk));
            useful_iid[pid] = f64::from(pi.count(DiceKind::OmniOrAligned) + pi.count(active_dk));
            if round == 1 && pid == 0 {
                // Verify exact CRN repeatability for same `(pid, K, root_salt)`.
                let mut r_s2 = base;
                r_s2.search_round_rng_salt = Some(salt.max(1));
                r_s2.search_roll_stratify = Some((pid as u8, k as u8, root_salt));
                r_s2.step_rl(reg, Action::RerollKeepMask(0x7F));
                r_s2.step_rl(reg, Action::RerollKeepMask(0x7F));
                r_s2.step_rl(reg, Action::DeclareEnd);
                r_s2.step_rl(reg, Action::DeclareEnd);
                assert_eq!(ps, r_s2.state.players[0].dice);
            }
        }
        means_strat.push(useful_strat.iter().sum::<f64>() / (k as f64));
        means_iid.push(useful_iid.iter().sum::<f64>() / (k as f64));
    }
    let total_dice: u64 = face_counts.iter().sum();
    for (lane, &cnt) in face_counts.iter().enumerate() {
        let freq = (cnt as f64) / (total_dice as f64);
        assert!(
            (freq - 0.125).abs() < 0.005,
            "stratified Roll lane {lane} marginal drifted: {freq:.4} (expected 0.125)"
        );
    }
    let avg_strat = means_strat.iter().sum::<f64>() / (means_strat.len() as f64);
    let avg_iid = means_iid.iter().sum::<f64>() / (means_iid.len() as f64);
    let var_mean_strat = means_strat
        .iter()
        .map(|x| (x - avg_strat).powi(2))
        .sum::<f64>()
        / ((means_strat.len() - 1) as f64);
    let var_mean_iid = means_iid.iter().map(|x| (x - avg_iid).powi(2)).sum::<f64>()
        / ((means_iid.len() - 1) as f64);
    assert!(
        var_mean_strat < var_mean_iid * 0.25,
        "stratified K-particle mean variance ({var_mean_strat:.6}) must be < 0.25x iid ({var_mean_iid:.6})"
    );

    // Sub-check on `decks/meta.toml[0]` (Lunar-Bloom Blessing fixes 4 dice): stratified Roll
    // preserves `fixed_dice` marginals identically to iid Roll across 64 rounds.
    let pool = retaim_core::deck_pool::DeckPool::from_file(
        reg,
        std::path::Path::new("../../decks/meta.toml"),
    )
    .expect("meta.toml");
    let d0 = &pool.decks[0];
    let d1 = &pool.decks[1 % pool.decks.len()];
    let mut blessed = GameV2::new_game(
        reg,
        d0.characters,
        &d0.cards,
        d1.characters,
        &d1.cards,
        GameConfigV2 {
            always_omni: false,
            ..GameConfigV2::default()
        },
        101,
    )
    .expect("new blessed game");
    blessed.step_rl(reg, Action::SwitchHands(0));
    blessed.step_rl(reg, Action::SwitchHands(0));
    blessed.step_rl(reg, Action::ChooseActive(0));
    blessed.step_rl(reg, Action::ChooseActive(0));
    let mut b_strat = [0u64; 8];
    let mut b_iid = [0u64; 8];
    for round in 1..=64u16 {
        let root_salt = 54321u32 + u32::from(round);
        for pid in 0..k {
            let salt = root_salt.wrapping_mul(0x9E37_79B1)
                ^ (u32::from(pid as u8)
                    .wrapping_add(1)
                    .wrapping_mul(0x85EB_CA77));
            let mut rs = blessed;
            rs.search_round_rng_salt = Some(salt.max(1));
            rs.search_roll_stratify = Some((pid as u8, k as u8, root_salt));
            rs.step_rl(reg, Action::RerollKeepMask(0x7F));
            rs.step_rl(reg, Action::RerollKeepMask(0x7F));
            rs.step_rl(reg, Action::DeclareEnd);
            rs.step_rl(reg, Action::DeclareEnd);
            assert_eq!(rs.state.phase, PhaseKind::Roll);

            let mut ri = blessed;
            ri.search_round_rng_salt = Some(salt.max(1));
            ri.search_roll_stratify = None;
            ri.step_rl(reg, Action::RerollKeepMask(0x7F));
            ri.step_rl(reg, Action::RerollKeepMask(0x7F));
            ri.step_rl(reg, Action::DeclareEnd);
            ri.step_rl(reg, Action::DeclareEnd);
            assert_eq!(ri.state.phase, PhaseKind::Roll);

            for (lane, (sc, ic)) in b_strat.iter_mut().zip(b_iid.iter_mut()).enumerate() {
                *sc += u64::from(rs.state.players[0].dice.count_lane(lane));
                *ic += u64::from(ri.state.players[0].dice.count_lane(lane));
            }
        }
    }
    let bs_tot = b_strat.iter().sum::<u64>() as f64;
    let bi_tot = b_iid.iter().sum::<u64>() as f64;
    for (lane, (&sc, &ic)) in b_strat.iter().zip(b_iid.iter()).enumerate() {
        let fs = sc as f64 / bs_tot;
        let fi = ic as f64 / bi_tot;
        assert!(
            (fs - fi).abs() < 0.015,
            "blessed lane {lane} stratified {fs:.4} diverged from iid {fi:.4}"
        );
    }
}

#[test]
fn obs_merge_key_zero_hidden_info_leak_and_merges_observer_nodes() {
    let reg = &REGISTRY_V2;
    let pool = retaim_core::deck_pool::DeckPool::from_file(
        reg,
        std::path::Path::new("../../decks/meta.toml"),
    )
    .expect("meta.toml");
    let d0 = &pool.decks[0];
    let d1 = &pool.decks[1 % pool.decks.len()];
    let mut g = GameV2::new_game(
        reg,
        d0.characters,
        &d0.cards,
        d1.characters,
        &d1.cards,
        GameConfigV2 {
            always_omni: false,
            ..GameConfigV2::default()
        },
        202,
    )
    .expect("new game");
    g.step_rl(reg, Action::SwitchHands(0));
    g.step_rl(reg, Action::SwitchHands(0));
    g.step_rl(reg, Action::ChooseActive(0));
    g.step_rl(reg, Action::ChooseActive(0));
    while matches!(g.state.waiting, WaitingV2::RerollDice { .. }) {
        let a = g.legal_action_bits(reg).trailing_zeros() as usize;
        if let Some(act) = Action::from_index(a, false) {
            g.step_rl(reg, act);
        } else {
            break;
        }
    }
    let bits = g.legal_action_bits(reg);
    let k0 = obs_merge_key(reg, &g, 0, bits);

    // Mutating opponent hidden hand, pile, dice faces (keeping total), and initial_pile_defs
    // MUST leave `obs_merge_key` bit-identical!
    let mut g_hid = g;
    let opp_hand_len = g_hid.state.players[1].hands.len();
    if opp_hand_len > 0 {
        g_hid.state.players[1].hands.as_mut_slice()[0].def_idx =
            g_hid.state.players[1].hands.as_slice()[0]
                .def_idx
                .wrapping_add(1)
                % (reg.entities.len() as u16);
    }
    if g_hid.state.players[1].pile.len() >= 2 {
        g_hid.state.players[1].pile.as_mut_slice().swap(0, 1);
    }
    let opp_tot = g_hid.state.players[1].dice.total();
    let mut alt_dice = DicePoolV2::EMPTY;
    alt_dice.add(retaim_core::v2::types::DiceKind::Dendro, opp_tot);
    g_hid.state.players[1].dice = alt_dice;
    assert_eq!(
        obs_merge_key(reg, &g_hid, 0, bits),
        k0,
        "obs_merge_key leaked hidden opponent state!"
    );

    // Mutating `public_played_buckets[opp]`, `cur_bits`, own `phase_damage_log`, or
    // `allow_tuning_any_dice[me]` MUST change `obs_merge_key`.
    let mut g_pub = g;
    g_pub.state.public_played_buckets[1][0] =
        g_pub.state.public_played_buckets[1][0].saturating_add(1);
    assert_ne!(obs_merge_key(reg, &g_pub, 0, bits), k0);
    assert_ne!(obs_merge_key(reg, &g, 0, bits ^ 1), k0);
    let mut g_tune = g;
    g_tune.allow_tuning_any_dice[0] = !g_tune.allow_tuning_any_dice[0];
    assert_ne!(obs_merge_key(reg, &g_tune, 0, bits), k0);
    let mut g_dmg = g;
    g_dmg.state.players[0]
        .phase_damage_log
        .push(retaim_core::v2::state::PhaseDamageRecord {
            total_value: 3,
            dmg_types_mask: 1,
            ..Default::default()
        });
    assert_ne!(obs_merge_key(reg, &g_dmg, 0, bits), k0);

    // Opponent `RerollDice.remaining` MUST NOT leak into `obs_merge_key`, while own MUST separate.
    let mut g_rr_opp1 = g;
    let mut g_rr_opp2 = g;
    g_rr_opp1.state.waiting = WaitingV2::RerollDice {
        who: 1,
        remaining: 1,
    };
    g_rr_opp2.state.waiting = WaitingV2::RerollDice {
        who: 1,
        remaining: 3,
    };
    assert_eq!(
        obs_merge_key(reg, &g_rr_opp1, 0, bits),
        obs_merge_key(reg, &g_rr_opp2, 0, bits),
        "obs_merge_key leaked opponent RerollDice.remaining!"
    );
    let mut g_rr_me1 = g;
    let mut g_rr_me2 = g;
    g_rr_me1.state.waiting = WaitingV2::RerollDice {
        who: 0,
        remaining: 1,
    };
    g_rr_me2.state.waiting = WaitingV2::RerollDice {
        who: 0,
        remaining: 3,
    };
    assert_ne!(
        obs_merge_key(reg, &g_rr_me1, 0, bits),
        obs_merge_key(reg, &g_rr_me2, 0, bits)
    );

    // Order-invariant pure-set extension hashing (`absorbed`, `damage_types`, `card_played`).
    let mut g_ord1 = g;
    let mut g_ord2 = g;
    g_ord1.state.extensions.card_played[0].push(11);
    g_ord1.state.extensions.card_played[0].push(22);
    g_ord2.state.extensions.card_played[0].push(22);
    g_ord2.state.extensions.card_played[0].push(11);
    assert_eq!(
        obs_merge_key(reg, &g_ord1, 0, bits),
        obs_merge_key(reg, &g_ord2, 0, bits),
        "order-equivalent pure-set extensions must share obs_merge_key"
    );

    // End-to-end search with `public_obs_merge: true` MUST keep `opp_unseen_appended == 0`.
    struct UniformEval;
    impl SearchEvaluator for UniformEval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            let legal_n = mask.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
            let lp = -(legal_n.ln());
            for a in 0..ACTION_SPACE_SIZE {
                out[a] = if mask[a] > 0.5 { lp } else { -1e9 };
            }
            out
        }
        fn eval_leaves(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                let row = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                let legal_n = row.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
                let lp = -(legal_n.ln());
                for a in 0..ACTION_SPACE_SIZE {
                    out[b * LEAVES_STRIDE + a] = if row[a] > 0.5 { lp } else { -1e9 };
                }
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_v: &[f32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            for b in 0..bsz {
                let row = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                let legal_n = row.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
                let lp = -(legal_n.ln());
                for a in 0..ACTION_SPACE_SIZE {
                    out[b * LEAVES_ORACLE_STRIDE + a] = if row[a] > 0.5 { lp } else { -1e9 };
                }
            }
            out
        }
    }
    let dec = belief_puct_search_blind_detailed_with_eval(
        reg,
        &g,
        &UniformEval,
        BeliefSearchConfig {
            num_worlds: 4,
            sims_per_world: 16,
            max_considered_actions: 6,
            public_obs_merge: true,
            disable_def_guard: true,
            max_lethal_depth: 0,
            ..BeliefSearchConfig::default()
        },
        42,
        None,
        None,
        None,
    );
    assert_eq!(
        dec.stats.opp_unseen_appended, 0,
        "public_obs_merge must keep opp nodes partitioned with 0 opp_unseen_appended"
    );
    assert!(dec.sims_used > 0);
}

#[test]
fn sym_oracle_leaf_evaluates_both_observer_and_opponent_leaves() {
    use std::cell::Cell;

    struct CountingOracleEval {
        oracle_calls: Cell<usize>,
        pub_calls: Cell<usize>,
    }
    impl SearchEvaluator for CountingOracleEval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            let legal_n = mask.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
            let lp = -(legal_n.ln());
            for a in 0..ACTION_SPACE_SIZE {
                out[a] = if mask[a] > 0.5 { lp } else { -1e9 };
            }
            out
        }
        fn eval_leaves(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            self.pub_calls.set(self.pub_calls.get() + bsz);
            vec![0.0f32; bsz * LEAVES_STRIDE]
        }
        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_v: &[f32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            self.oracle_calls.set(self.oracle_calls.get() + bsz);
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            for b in 0..bsz {
                let row = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                let legal_n = row.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
                let lp = -(legal_n.ln());
                for a in 0..ACTION_SPACE_SIZE {
                    out[b * LEAVES_ORACLE_STRIDE + a] = if row[a] > 0.5 { lp } else { -1e9 };
                }
                // Distinct oracle value (+0.75) vs pub value (-0.75) so we prove oracle head is consumed.
                out[b * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE] = -0.75;
                out[b * LEAVES_ORACLE_STRIDE + ACTION_SPACE_SIZE + 1] = 0.75;
            }
            out
        }
    }
    let reg = &REGISTRY_V2;
    let pool = retaim_core::deck_pool::DeckPool::from_file(
        reg,
        std::path::Path::new("../../decks/meta.toml"),
    )
    .expect("meta.toml");
    let d0 = &pool.decks[0];
    let d1 = &pool.decks[1 % pool.decks.len()];
    let mut g = GameV2::new_game(
        reg,
        d0.characters,
        &d0.cards,
        d1.characters,
        &d1.cards,
        GameConfigV2 {
            always_omni: false,
            ..GameConfigV2::default()
        },
        303,
    )
    .expect("new game");
    g.step_rl(reg, Action::SwitchHands(0));
    g.step_rl(reg, Action::SwitchHands(0));
    g.step_rl(reg, Action::ChooseActive(0));
    g.step_rl(reg, Action::ChooseActive(0));
    while matches!(g.state.waiting, WaitingV2::RerollDice { .. }) {
        let a = g.legal_action_bits(reg).trailing_zeros() as usize;
        if let Some(act) = Action::from_index(a, false) {
            g.step_rl(reg, act);
        } else {
            break;
        }
    }
    let eval = CountingOracleEval {
        oracle_calls: Cell::new(0),
        pub_calls: Cell::new(0),
    };
    let dec = belief_puct_search_blind_detailed_with_eval(
        reg,
        &g,
        &eval,
        BeliefSearchConfig {
            num_worlds: 2,
            sims_per_world: 8,
            max_considered_actions: 4,
            use_sym_oracle_leaf: true,
            disable_def_guard: true,
            max_lethal_depth: 0,
            ..BeliefSearchConfig::default()
        },
        19,
        None,
        None,
        None,
    );
    assert!(
        eval.oracle_calls.get() > 0,
        "sym_oracle_leaf must call eval_leaves_with_oracle"
    );
    assert_eq!(
        eval.pub_calls.get(),
        0,
        "sym_oracle_leaf must not route leaves to eval_leaves"
    );
    assert!(
        dec.stats.world_v_mean.abs() > 0.1,
        "expected oracle leaf value (±0.75) to be consumed, got mean={}",
        dec.stats.world_v_mean
    );
}

#[test]
fn d6_obs_dag_multi_path_opp_partition_zero_unseen_and_leak_free() {
    use retaim_core::v2::state::CombatStatusInst;

    let reg = &REGISTRY_V2;
    let pool = retaim_core::deck_pool::DeckPool::from_file(
        reg,
        std::path::Path::new("../../decks/meta.toml"),
    )
    .expect("meta.toml");
    let d0 = &pool.decks[0];
    let d1 = &pool.decks[1 % pool.decks.len()];
    let mut g = GameV2::new_game(
        reg,
        d0.characters,
        &d0.cards,
        d1.characters,
        &d1.cards,
        GameConfigV2 {
            always_omni: false,
            ..GameConfigV2::default()
        },
        404,
    )
    .expect("new game");
    g.step_rl(reg, Action::SwitchHands(0));
    g.step_rl(reg, Action::SwitchHands(0));
    g.step_rl(reg, Action::ChooseActive(0));
    g.step_rl(reg, Action::ChooseActive(0));
    while matches!(g.state.waiting, WaitingV2::RerollDice { .. }) {
        let a = g.legal_action_bits(reg).trailing_zeros() as usize;
        if let Some(act) = Action::from_index(a, false) {
            g.step_rl(reg, act);
        } else {
            break;
        }
    }
    let narwhal_def = reg.find_entity(122041).expect("122041 exists");
    let _ = g.state.players[1].combat_statuses.push(CombatStatusInst {
        uid: Uid(890),
        def_idx: narwhal_def,
        vars: [1, 0, 1, 0, 0, 0],
        ..CombatStatusInst::default()
    });
    g.state.players[1].invalidate_listen();
    g.state.players[0].dice = DicePoolV2::EMPTY;
    g.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
    let bits = g.legal_action_bits(reg);

    // 1. Direct check: `opp_private_route_hash` separates distinct hidden opp state & rng.
    let mut g_alt_opp = g;
    g_alt_opp.state.players[1].combat_statuses.as_mut_slice()[0].vars[0] = 4;
    assert_ne!(
        opp_private_route_hash(&g, 1, bits, true),
        opp_private_route_hash(&g_alt_opp, 1, bits, true),
        "opp_private_route_hash must partition distinct hidden opp vars"
    );
    let mut g_alt_rng = g;
    g_alt_rng.state.rng = RngV2::new_exact(g.state.rng.raw_state().wrapping_add(17).max(1));
    assert_ne!(
        opp_private_route_hash(&g, 1, bits, true),
        opp_private_route_hash(&g_alt_rng, 1, bits, true),
        "opp_private_route_hash must partition distinct state.rng when include_rng=true"
    );
    assert_eq!(
        opp_private_route_hash(&g, 1, bits, false),
        opp_private_route_hash(&g_alt_rng, 1, bits, false),
        "opp_private_route_hash must ignore state.rng when include_rng=false"
    );

    // 2. Multi-path observer DAG merge -> opponent child transition with SAME particle_id = 0
    //    but differing opponent hidden hand card & rng MUST produce `obs_dag_merges > 0`
    //    and `opp_unseen_appended == 0` with disjoint bit-63 route keys.
    let mut tree = SoTree::new(0, 16);
    let root_edge_a = tree.edges.len();
    tree.edges.push(SoEdge {
        key: SemanticMoveKey::pack(0, 0, 0, IDX_DECLARE_END as u16),
        action_idx: IDX_DECLARE_END as u8,
        sub_target: 0,
        prior: 0.5,
        prior_count: 1,
        visits: 0,
        in_flight: 0,
        avail_count: 0,
        value_sum: 0.0,
        first_child: -1,
        next_edge: -1,
    });
    let root_edge_b = tree.edges.len();
    tree.edges.push(SoEdge {
        key: SemanticMoveKey::pack(0, 1, 0, IDX_DECLARE_END as u16),
        action_idx: IDX_DECLARE_END as u8,
        sub_target: 0,
        prior: 0.5,
        prior_count: 1,
        visits: 0,
        in_flight: 0,
        avail_count: 0,
        value_sum: 0.0,
        first_child: -1,
        next_edge: root_edge_a as i32,
    });
    tree.nodes[0].first_edge = root_edge_b as i32;
    tree.nodes[0].expanded = true;

    let path = Vec::new();
    // Create a clean observer state with a DeclareEnd -> opp transition.
    let mut g_obs = g;
    g_obs.state.waiting = WaitingV2::Action { who: 0 };
    let obs_mkey = obs_merge_key(reg, &g_obs, 0, g_obs.legal_action_bits(reg));
    let (merged_node, created_1) =
        tree.get_or_merge_observer_child(root_edge_a, obs_mkey, 5, 0, 0, &path);
    assert!(created_1);
    tree.nodes[merged_node].expanded = true;
    // Second distinct path merges into the SAME observer DAG node.
    let (merged_node_2, created_2) =
        tree.get_or_merge_observer_child(root_edge_b, obs_mkey, 5, 0, 0, &path);
    assert!(!created_2);
    assert_eq!(merged_node, merged_node_2);

    // Seed an edge on `merged_node` corresponding to DeclareEnd transitioning to opp (actor = 1).
    let edge_end = tree.edges.len();
    tree.edges.push(SoEdge {
        key: SemanticMoveKey::pack(0, 0, 0, IDX_DECLARE_END as u16),
        action_idx: IDX_DECLARE_END as u8,
        sub_target: 0,
        prior: 1.0,
        prior_count: 1,
        visits: 0,
        in_flight: 0,
        avail_count: 0,
        value_sum: 0.0,
        first_child: -1,
        next_edge: -1,
    });
    tree.nodes[merged_node].first_edge = edge_end as i32;

    // Two distinct opponent states for the SAME particle_id = 0 arriving from `merged_node`
    // MUST receive distinct opponent child nodes (bit 63 == 0) with 0 unseen-edge appends.
    let mut g_p1 = g_obs;
    g_p1.step_rl(reg, Action::DeclareEnd);
    let mut g_p2 = g_obs;
    let alt_card = reg.find_entity(311303).expect("311303 exists");
    g_p2.state.players[1].hands.as_mut_slice()[0].def_idx = alt_card;
    g_p2.state.players[1].dice = DicePoolV2::EMPTY;
    g_p2.state.players[1].dice.add(DiceKind::Pyro, 4);
    g_p2.step_rl(reg, Action::DeclareEnd);
    assert_eq!(g_p1.state.current_actor(), Some(1));
    assert_eq!(g_p2.state.current_actor(), Some(1));
    let bits1 = g_p1.legal_action_bits(reg);
    let bits2 = g_p2.legal_action_bits(reg);
    let rk1 = fnv1a_u64_mix(
        u64::from(outcome_bucket_key(&g_p1.state)),
        opp_private_route_hash(&g_p1, 1, bits1, true),
    ) & !(1u64 << 63);
    let rk2 = fnv1a_u64_mix(
        u64::from(outcome_bucket_key(&g_p2.state)),
        opp_private_route_hash(&g_p2, 1, bits2, true),
    ) & !(1u64 << 63);
    assert_ne!(rk1, rk2);
    assert_eq!(rk1 & (1u64 << 63), 0);
    assert_eq!(rk2 & (1u64 << 63), 0);
    let (opp_n1, c1) = tree.get_or_insert_child(edge_end, rk1, 1, 0);
    let (opp_n2, c2) = tree.get_or_insert_child(edge_end, rk2, 1, 0);
    assert!(c1 && c2);
    assert_ne!(opp_n1, opp_n2);
    drop(path);

    // 2b. Verify `opp_private_route_hash` mixes `first_end_player`, `round_first_player`,
    //     `non_initial_played[opp]`, `removed_entities`, and public `opp ^ 1` board target sig.
    let base_oprh = opp_private_route_hash(&g, 1, bits, false);
    let mut g_fep = g;
    g_fep.state.first_end_player = g_fep.state.first_end_player.wrapping_add(1);
    assert_ne!(opp_private_route_hash(&g_fep, 1, bits, false), base_oprh);
    let mut g_rfp = g;
    g_rfp.state.round_first_player ^= 1;
    assert_ne!(opp_private_route_hash(&g_rfp, 1, bits, false), base_oprh);
    let mut g_nip = g;
    let _ = g_nip.state.extensions.non_initial_played[1].push(42);
    assert_ne!(opp_private_route_hash(&g_nip, 1, bits, false), base_oprh);
    let mut g_rm = g;
    let _ = g_rm.state.players[1]
        .removed_entities
        .push(retaim_core::v2::state::RemovedInst::default());
    assert_ne!(opp_private_route_hash(&g_rm, 1, bits, false), base_oprh);
    let mut g_tgt = g;
    g_tgt.state.players[0].characters[1].alive = !g_tgt.state.players[0].characters[1].alive;
    assert_ne!(opp_private_route_hash(&g_tgt, 1, bits, false), base_oprh);

    // 3. End-to-end search with `public_obs_merge: true` is invariant to hidden opp pile swap.
    struct UniformEval;
    impl SearchEvaluator for UniformEval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            let legal_n = mask.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
            let lp = -(legal_n.ln());
            for a in 0..ACTION_SPACE_SIZE {
                out[a] = if mask[a] > 0.5 { lp } else { -1e9 };
            }
            out
        }
        fn eval_leaves(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                let row = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                let legal_n = row.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
                let lp = -(legal_n.ln());
                for a in 0..ACTION_SPACE_SIZE {
                    out[b * LEAVES_STRIDE + a] = if row[a] > 0.5 { lp } else { -1e9 };
                }
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_v: &[f32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            for b in 0..bsz {
                let row = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                let legal_n = row.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
                let lp = -(legal_n.ln());
                for a in 0..ACTION_SPACE_SIZE {
                    out[b * LEAVES_ORACLE_STRIDE + a] = if row[a] > 0.5 { lp } else { -1e9 };
                }
            }
            out
        }
    }
    let mut g_search = g;
    let fast_a = reg.find_entity(332005).expect("332005 Changing Shifts");
    let fast_b = reg.find_entity(332012).expect("332012 Leave It to Me!");
    g_search.state.players[0].hands.clear();
    let _ = g_search.state.players[0].hands.push(CardInst {
        uid: Uid(950),
        def_idx: fast_a,
        ..CardInst::default()
    });
    let _ = g_search.state.players[0].hands.push(CardInst {
        uid: Uid(951),
        def_idx: fast_b,
        ..CardInst::default()
    });
    g_search.state.players[0].invalidate_listen();
    let mut g_pile_alt = g_search;
    if g_pile_alt.state.players[1].pile.len() >= 2 {
        g_pile_alt.state.players[1].pile.as_mut_slice().swap(0, 1);
    }
    let cfg = BeliefSearchConfig {
        num_worlds: 4,
        sims_per_world: 32,
        max_considered_actions: 6,
        public_obs_merge: true,
        disable_def_guard: true,
        max_lethal_depth: 0,
        ..BeliefSearchConfig::default()
    };
    let d1_res = belief_puct_search_blind_detailed_with_eval(
        reg,
        &g_search,
        &UniformEval,
        cfg.clone(),
        909,
        None,
        None,
        None,
    );
    let d2_res = belief_puct_search_blind_detailed_with_eval(
        reg,
        &g_pile_alt,
        &UniformEval,
        cfg,
        909,
        None,
        None,
        None,
    );
    assert!(
        d1_res.stats.obs_dag_merges > 0,
        "real search with commuting fast cards must trigger obs_dag_merges > 0"
    );
    assert!(
        d2_res.stats.obs_dag_merges > 0,
        "real search on pile-swapped state must trigger obs_dag_merges > 0"
    );
    assert_eq!(d1_res.stats.opp_unseen_appended, 0);
    assert_eq!(d2_res.stats.opp_unseen_appended, 0);
    assert_eq!(d1_res.action_idx, d2_res.action_idx);
    assert!((d1_res.root_v_pub - d2_res.root_v_pub).abs() < 1e-6);
}

#[test]
fn lethal_dfs_hash_tracks_special_energy_and_supports_non_action_roots() {
    use retaim_core::v2::events::{PlayTargetMode, SkillRef};
    use retaim_core::v2::resolver::{DeferredStep, PendingRequestCtx};
    use retaim_core::v2::state::SummonInst;
    use retaim_core::v2::types::{EntryStatusKind, INVALID_DEF};

    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let oz_def = reg.find_entity(114011).expect("114011 Oz");
    let non_dmg_def = reg.find_entity(332004).expect("332004 exists");

    // 1. SpecialEnergy (Skirk 1116 & Mavuika 1315) reflected via `char_disp_energy` in `hash_lethal_state`.
    let mut g_se = GameV2::new_game(
        reg,
        [1116, 1315, 1101],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        505,
    )
    .expect("new game");
    let c0_def = &reg.characters[g_se.state.players[0].characters[0].def_idx as usize];
    assert_ne!(c0_def.special_energy_var, u8::MAX);
    assert_eq!(g_se.state.players[0].characters[0].energy, 0);
    let h0 = hash_lethal_state(reg, &g_se.state, 0);
    let mut se_slot = 0usize;
    for vc in c0_def.var_configs {
        if vc.var_id == c0_def.special_energy_var {
            break;
        }
        // Skip core character vars (hp, max_hp, energy, max_energy, etc.) matching encoder.rs.
        if !matches!(vc.var_id, 4 | 7 | 50 | 65 | 79 | 80) {
            se_slot += 1;
        }
    }
    g_se.state.players[0].characters[0].extra_vars[se_slot] = 3;
    let (en, max_en) =
        retaim_core::encoder::char_disp_energy(reg, &g_se.state.players[0].characters[0]);
    assert_eq!((en, max_en), (3, c0_def.special_energy_max));
    assert_ne!(hash_lethal_state(reg, &g_se.state, 0), h0);
    // `pub_infoset_hash_inner` (and `hash_lethal_state`) must be invariant to raw `ch.energy`
    // when `special_energy_var != u8::MAX`.
    let pub_h_se = pub_infoset_hash_inner(reg, &g_se.state, 0, false);
    let lth_h_se = hash_lethal_state(reg, &g_se.state, 0);
    let mut g_se_raw = g_se;
    g_se_raw.state.players[0].characters[0].energy = 2;
    assert_eq!(
        pub_infoset_hash_inner(reg, &g_se_raw.state, 0, false),
        pub_h_se,
        "pub_infoset_hash_inner must use char_disp_energy and ignore raw ch.energy for SpecialEnergy chars"
    );
    assert_eq!(
        hash_lethal_state(reg, &g_se_raw.state, 0),
        lth_h_se,
        "hash_lethal_state must use char_disp_energy and ignore raw ch.energy for SpecialEnergy chars"
    );

    // 2. Death-switch root `WaitingV2::ChooseActive { who: 0, is_init: false }`.
    let mut g_ds = GameV2::new_game(
        reg,
        [1101, 1102, 1103],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        506,
    )
    .expect("new game");
    g_ds.state.phase = PhaseKind::Action;
    g_ds.state.current_turn = 0;
    g_ds.state.players[0].active_char_uid = g_ds.state.players[0].characters[0].uid;
    g_ds.state.players[0].characters[0].hp = 0;
    g_ds.state.players[0].characters[0].alive = false;
    g_ds.state.players[0].hands.clear();
    g_ds.state.players[0].dice = DicePoolV2::EMPTY;
    g_ds.state.players[0].summons.push(SummonInst {
        uid: Uid(810),
        def_idx: oz_def,
        entry_status: EntryStatusKind::Settled,
        vars: [4, 1, 0, 0],
    });
    g_ds.state.players[0].listen_dirty = true;
    g_ds.state.players[1].active_char_uid = g_ds.state.players[1].characters[0].uid;
    g_ds.state.players[1].characters[0].hp = 1;
    g_ds.state.players[1].characters[1].hp = 0;
    g_ds.state.players[1].characters[1].alive = false;
    g_ds.state.players[1].characters[2].hp = 0;
    g_ds.state.players[1].characters[2].alive = false;
    g_ds.state.players[1].declared_end = true;
    g_ds.state.first_end_player = 1;
    retaim_core::v2::primitives::ensure_listen_masks(reg, &mut g_ds.state);
    g_ds.stack.clear();
    g_ds.stack
        .push_deferred(DeferredStep::FinishActionTurn { fast: true });
    g_ds.stack
        .push_frame(retaim_core::v2::events::ContFrame::PostSkillDefeated {
            caused_defeat: true,
            saved_flags: 0,
            pending_mask: 1,
            chosen_slot: [255, 255],
        });
    g_ds.state.waiting = WaitingV2::ChooseActive {
        who: 0,
        is_init: false,
    };
    // Empty-stack or sentinel `saved_flags == 0xFF` death-switch must fail closed (return None).
    let mut g_ds_empty = g_ds;
    g_ds_empty.stack.clear();
    assert!(
        find_forced_lethal_line(reg, &g_ds_empty, 0, 3, 1024, 200).is_none(),
        "empty-stack ChooseActive death-switch must fail closed"
    );
    let mut g_ds_sentinel = g_ds;
    g_ds_sentinel.stack.clear();
    g_ds_sentinel
        .stack
        .push_frame(retaim_core::v2::events::ContFrame::PostSkillDefeated {
            caused_defeat: true,
            saved_flags: 0xFF,
            pending_mask: 1,
            chosen_slot: [255, 255],
        });
    assert!(
        find_forced_lethal_line(reg, &g_ds_sentinel, 0, 3, 1024, 200).is_none(),
        "saved_flags=0xFF sentinel PostSkillDefeated must fail closed"
    );
    let ds_line = find_forced_lethal_line(reg, &g_ds, 0, 3, 1024, 200);
    assert!(
        ds_line.is_some(),
        "find_forced_lethal_line must solve ChooseActive death-switch root"
    );
    let (_, ds_pv) = ds_line.unwrap();
    assert!(
        ds_pv.len() >= 2,
        "expected switch + DeclareEnd PV, got {ds_pv:?}"
    );
    assert_eq!(ds_pv.last().copied(), Some(IDX_DECLARE_END));

    // InitActives (`is_init: true`) must still return None.
    let mut g_init = g_ds;
    g_init.state.waiting = WaitingV2::ChooseActive {
        who: 0,
        is_init: true,
    };
    assert!(find_forced_lethal_line(reg, &g_init, 0, 3, 1024, 200).is_none());

    // 3. Deterministic `WaitingV2::SelectCard` root (kind=0 summon: candidate 0 = non-damage, candidate 1 = Oz).
    let mut g_sc = g_ds;
    g_sc.state.players[0].characters[0].hp = 10;
    g_sc.state.players[0].characters[0].alive = true;
    g_sc.state.players[0].active_char_uid = g_sc.state.players[0].characters[0].uid;
    g_sc.state.players[0].summons.clear();
    g_sc.state.players[0].listen_dirty = true;
    retaim_core::v2::primitives::ensure_listen_masks(reg, &mut g_sc.state);
    let cands = [non_dmg_def, oz_def, INVALID_DEF, INVALID_DEF, INVALID_DEF];
    g_sc.stack.clear();
    g_sc.stack
        .push_deferred(DeferredStep::FinishActionTurn { fast: true });
    g_sc.stack.pending_request = Some(PendingRequestCtx::SelectCard {
        who: 0,
        count: 2,
        candidates: cands,
        kind: 0,
        target_mode: PlayTargetMode::SkipIfRequired,
        via: SkillRef::default(),
    });
    g_sc.state.waiting = WaitingV2::SelectCard {
        who: 0,
        candidates: cands,
        count: 2,
        kind: 0,
    };
    // Missing pending_request must fail closed (return None).
    let mut g_sc_noreq = g_sc;
    g_sc_noreq.stack.pending_request = None;
    assert!(find_forced_lethal_line(reg, &g_sc_noreq, 0, 3, 1024, 200).is_none());

    let sc_line = find_forced_lethal_line(reg, &g_sc, 0, 3, 1024, 200);
    assert!(
        sc_line.is_some(),
        "find_forced_lethal_line must solve SelectCard root when pending_request is present"
    );
    let (_, sc_pv) = sc_line.unwrap();
    assert_eq!(sc_pv.first().copied(), Some(IDX_SELECT_BASE + 1));

    // 4. Deterministic `WaitingV2::SelectOption` root (with Oz already on board and opp declared_end).
    let mut g_so = g_sc;
    g_so.state.players[0].summons.push(SummonInst {
        uid: Uid(811),
        def_idx: oz_def,
        entry_status: EntryStatusKind::Settled,
        vars: [4, 1, 0, 0],
    });
    g_so.state.players[0].listen_dirty = true;
    retaim_core::v2::primitives::ensure_listen_masks(reg, &mut g_so.state);
    g_so.stack.clear();
    g_so.stack
        .push_deferred(DeferredStep::FinishActionTurn { fast: true });
    g_so.stack.pending_request = Some(PendingRequestCtx::SelectOption {
        who: 0,
        via: SkillRef::default(),
    });
    g_so.state.waiting = WaitingV2::SelectOption { who: 0, count: 2 };
    let mut g_so_noreq = g_so;
    g_so_noreq.stack.pending_request = None;
    assert!(find_forced_lethal_line(reg, &g_so_noreq, 0, 3, 1024, 200).is_none());

    let so_line = find_forced_lethal_line(reg, &g_so, 0, 3, 1024, 200);
    assert!(
        so_line.is_some(),
        "find_forced_lethal_line must solve SelectOption root when pending_request is present"
    );
}

#[test]
fn issue28_extract_pv_same_round_action_flags() {
    let mut tree = SoTree::new(0, 8);
    // Root edge 0 (action=3, non-DeclareEnd) -> n1 (r1 Action a=4) -> n2 (r1 ChooseActive a=0)
    // -> n3 (r1 Action a=DeclareEnd) -> n4 (r1 Action a=5)
    let make_edge = |tree: &mut SoTree, act: u8| -> usize {
        let ei = tree.edges.len();
        tree.edges.push(SoEdge {
            key: SemanticMoveKey(u64::from(act) + 1),
            action_idx: act,
            sub_target: 0,
            prior: 0.5,
            prior_count: 1,
            visits: 10,
            in_flight: 0,
            avail_count: 10,
            value_sum: 5.0,
            first_child: -1,
            next_edge: -1,
        });
        ei
    };
    let link = |tree: &mut SoTree, edge_i: usize, node_i: usize| {
        let ci = tree.children.len() as i32;
        tree.children.push(SoChild {
            route_key: node_i as u64,
            node_idx: node_i as i32,
            next_child: -1,
        });
        tree.edges[edge_i].first_child = ci;
    };
    let add_node =
        |tree: &mut SoTree, actor: u8, round: u16, is_action: bool, fe: usize| -> usize {
            let ni = tree.nodes.len();
            tree.nodes.push(SoNode {
                actor,
                particle_id: 0,
                expanded: true,
                in_flight_expand: false,
                is_action_prompt: is_action,
                round,
                eval_value: 0.0,
                first_edge: fe as i32,
                pub_infoset_hash: 0,
            });
            ni
        };

    let re0 = make_edge(&mut tree, 3);
    let e1 = make_edge(&mut tree, 4);
    let e2 = make_edge(&mut tree, 0);
    let e3 = make_edge(&mut tree, IDX_DECLARE_END as u8);
    let e4 = make_edge(&mut tree, 5);
    let n1 = add_node(&mut tree, 1, 1, true, e1);
    let n2 = add_node(&mut tree, 0, 1, false, e2);
    let n3 = add_node(&mut tree, 1, 1, true, e3);
    let n4 = add_node(&mut tree, 0, 1, true, e4);
    link(&mut tree, re0, n1);
    link(&mut tree, e1, n2);
    link(&mut tree, e2, n3);
    link(&mut tree, e3, n4);

    let (acts, actions, flags, len) = extract_pv(&tree, re0, 1, 3);
    assert_eq!(len, 4);
    assert_eq!(&acts[..4], &[1, 0, 1, 0]);
    assert_eq!(&actions[..4], &[4, 0, IDX_DECLARE_END as u8, 5]);
    assert_eq!(flags, [true, false, true, false, false]);

    // Root action == DeclareEnd stops same_round_action from step 0.
    let (_acts_de, _actions_de, flags_de, len_de) = extract_pv(&tree, re0, 1, IDX_DECLARE_END);
    assert_eq!(len_de, 4);
    assert_eq!(flags_de, [false; MAX_PV_LEN]);

    // Round advance stops PV walk cleanly at round boundary.
    let re1 = make_edge(&mut tree, 3);
    let r_e1 = make_edge(&mut tree, 4);
    let r_e2 = make_edge(&mut tree, 5);
    let rn1 = add_node(&mut tree, 1, 1, true, r_e1);
    let rn2 = add_node(&mut tree, 0, 2, true, r_e2);
    link(&mut tree, re1, rn1);
    link(&mut tree, r_e1, rn2);
    let (_, r_actions, r_flags, r_len) = extract_pv(&tree, re1, 1, 3);
    assert_eq!(r_len, 1);
    assert_eq!(r_actions[0], 4);
    assert_eq!(r_flags, [true, false, false, false, false]);
}

#[test]
fn issue28_stochastic_chance_slot_ring_zero_unseen_and_deterministic() {
    struct FlatEval;
    impl SearchEvaluator for FlatEval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            for i in 0..ACTION_SPACE_SIZE {
                out[i] = if mask[i] > 0.5 {
                    -1.0
                } else {
                    f32::NEG_INFINITY
                };
            }
            out
        }
        fn eval_leaves(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                let row_mask = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                for i in 0..ACTION_SPACE_SIZE {
                    row[i] = if row_mask[i] > 0.5 {
                        -1.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_vec: &[f32],
            _mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
        }
    }

    let reg = &REGISTRY_V2;
    let pool = retaim_core::deck_pool::DeckPool::from_toml_str(
        reg,
        "meta",
        retaim_core::deck_pool::EMBEDDED_META_TOML,
    )
    .expect("meta pool");
    let opp_deck = pool
        .decks
        .iter()
        .find(|d| d.characters != pool.decks[0].characters)
        .expect("distinct opp deck");
    let g_mulligan = GameV2::new_game(
        reg,
        pool.decks[0].characters,
        &pool.decks[0].cards,
        opp_deck.characters,
        &opp_deck.cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid mulligan game");
    let mut g_init = g_mulligan;
    g_init.state.waiting = WaitingV2::ChooseActive {
        who: 0,
        is_init: true,
    };
    g_init.stack.clear();
    let _ = g_init
        .stack
        .push_frame(retaim_core::v2::events::ContFrame::InitActives {
            chosen: [255, 255],
            next_who: 0,
        });
    let mut g_reroll = g_mulligan;
    g_reroll.state.phase = PhaseKind::Roll;
    g_reroll.state.players[0].dice = DicePoolV2::EMPTY;
    g_reroll.state.players[0].dice.add(DiceKind::Pyro, 4);
    g_reroll.state.players[0].dice.add(DiceKind::Hydro, 4);
    g_reroll.state.waiting = WaitingV2::RerollDice {
        who: 0,
        remaining: 1,
    };
    g_reroll.stack.clear();

    for (label, game) in [
        ("mulligan", &g_mulligan),
        ("init_actives", &g_init),
        ("reroll", &g_reroll),
    ] {
        for k_worlds in [8usize, 32usize] {
            for pub_merge in [false, true] {
                let cfg = BeliefSearchConfig {
                    num_worlds: k_worlds,
                    sims_per_world: 4,
                    max_considered_actions: 4,
                    public_obs_merge: pub_merge,
                    ..BeliefSearchConfig::default()
                };
                let d1 = belief_puct_search_blind_detailed_with_eval(
                    reg,
                    game,
                    &FlatEval,
                    cfg.clone(),
                    2027,
                    None,
                    None,
                    None,
                );
                let d2 = belief_puct_search_blind_detailed_with_eval(
                    reg, game, &FlatEval, cfg, 2027, None, None, None,
                );
                assert_eq!(
                    d1.stats.opp_unseen_appended, 0,
                    "{label} k={k_worlds} merge={pub_merge}: opp_unseen_appended != 0"
                );
                assert_eq!(
                    d1.stats.obs_unseen_appended, 0,
                    "{label} k={k_worlds} merge={pub_merge}: obs_unseen_appended != 0"
                );
                assert_eq!(
                    d1.action_idx, d2.action_idx,
                    "{label} must be deterministic"
                );
                assert_eq!(
                    d1.sims_used, d2.sims_used,
                    "{label} sims must be deterministic"
                );
            }
        }
    }
}

#[test]
fn issue28_revealed_initial_opp_hand_respects_caps_and_initial_pile_defs() {
    use retaim_core::v2::types::EntryStatusKind;
    let reg = &REGISTRY_V2;
    let pool = retaim_core::deck_pool::DeckPool::from_toml_str(
        reg,
        "meta",
        retaim_core::deck_pool::EMBEDDED_META_TOML,
    )
    .expect("meta pool");
    let opp_deck = pool
        .decks
        .iter()
        .find(|d| d.characters != pool.decks[0].characters)
        .expect("distinct opp deck");
    let mut game = GameV2::new_game(
        reg,
        pool.decks[0].characters,
        &pool.decks[0].cards,
        opp_deck.characters,
        &opp_deck.cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid game");
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;

    let leg_def = reg
        .entities
        .iter()
        .position(|ed| {
            retaim_core::deck_pool::is_obtainable_action_card(ed)
                && (ed.tags & tag_bit::LEGEND) != 0
        })
        .expect("obtainable legend") as DefIdx;
    let std_def = reg.find_entity(332004).expect("332004");
    game.state.players[1].hands.clear();
    game.state.players[1].hands.push(CardInst {
        uid: Uid(901),
        def_idx: leg_def,
        entry_status: EntryStatusKind::Settled,
        not_initial: false,
        is_revealed: true,
        uninit_vars: false,
        vars: [0; 4],
    });
    game.state.players[1].hands.push(CardInst {
        uid: Uid(902),
        def_idx: std_def,
        entry_status: EntryStatusKind::Settled,
        not_initial: false,
        is_revealed: true,
        uninit_vars: false,
        vars: [0; 4],
    });
    game.state.players[1].hands.push(CardInst {
        uid: Uid(903),
        def_idx: std_def,
        entry_status: EntryStatusKind::Settled,
        not_initial: false,
        is_revealed: false,
        uninit_vars: false,
        vars: [0; 4],
    });

    let leg_pool = OppLegalCardPool::build(reg, &game, 0, None, 0.0);
    assert!(
        leg_pool.legend_already_seen,
        "revealed initial legend in opp hand must mark legend_already_seen"
    );
    assert!(
        leg_pool
            .seen_defs
            .iter()
            .any(|&(d, c)| d == leg_def && c == 1)
    );
    assert!(
        leg_pool
            .seen_defs
            .iter()
            .any(|&(d, c)| d == std_def && c == 1)
    );
    assert!(
        leg_pool.candidates.iter().all(|c| !c.is_legend),
        "no unpinned legend candidates may remain after revealed initial legend"
    );

    let zero_bel = [0.0f32; PRIVILEGED_DIM];
    for s in 1..=32u32 {
        let mut rng = MinStdRng::new(s);
        let det = sample_belief_determinization_with_prepped(
            reg,
            &game,
            0,
            &zero_bel,
            Some(&leg_pool),
            None,
            true,
            None,
            &mut rng,
        );
        let init = det.state.players[1].initial_pile_defs.as_slice();
        assert_eq!(init.iter().filter(|&&d| d == leg_def).count(), 1);
        let mut counts = std::collections::HashMap::<DefIdx, usize>::new();
        let mut leg_cnt = 0usize;
        for &d in init {
            *counts.entry(d).or_insert(0) += 1;
            let ed = &reg.entities[usize::from(d)];
            assert!(
                counts[&d] <= retaim_core::deck_pool::card_max_copies(ed),
                "initial_pile_defs violated max_copies for def {d}"
            );
            if (ed.tags & tag_bit::LEGEND) != 0 {
                leg_cnt += 1;
            }
        }
        assert!(leg_cnt <= 1, "initial_pile_defs violated Z_2 legend cap");
    }

    // Evidence path: pinned initial hand card missing from `seen_initial_counts` must still
    // appear in `initial_pile_defs` without violating caps.
    let mut ev = OppDeckEvidence::default();
    ev.known_hand_slots.push((
        0,
        vec![reg.entities[usize::from(leg_def)].official_id],
        false,
    ));
    let ev_pool = OppLegalCardPool::build(reg, &game, 0, Some(&ev), 0.0);
    let mut rng = MinStdRng::new(99);
    let det_ev = sample_belief_determinization_with_prepped(
        reg,
        &game,
        0,
        &zero_bel,
        Some(&ev_pool),
        None,
        true,
        None,
        &mut rng,
    );
    let ev_init = det_ev.state.players[1].initial_pile_defs.as_slice();
    assert_eq!(ev_init.iter().filter(|&&d| d == leg_def).count(), 1);
}

#[test]
fn issue28_deadband_trim_fails_closed_for_k_ge_6_without_crn() {
    use retaim_core::encoder::{MY_CHARS_TOK_START, NUM_ENTITY_TOKENS};
    struct GapEval {
        root_v: f32,
        root_char_toks: [i32; 3],
    }
    impl SearchEvaluator for GapEval {
        fn eval_root_with_belief(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            let mut seen_first = false;
            for i in 0..ACTION_SPACE_SIZE {
                out[i] = if mask[i] > 0.5 {
                    if !seen_first {
                        seen_first = true;
                        0.0
                    } else {
                        -0.2
                    }
                } else {
                    f32::NEG_INFINITY
                };
            }
            out[ACTION_SPACE_SIZE] = self.root_v;
            out
        }
        fn eval_leaves(
            &self,
            _obs: &[f32],
            tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            for b in 0..bsz {
                let row = &mut out[b * LEAVES_STRIDE..(b + 1) * LEAVES_STRIDE];
                let row_mask = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                for i in 0..ACTION_SPACE_SIZE {
                    row[i] = if row_mask[i] > 0.5 {
                        -1.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                let base = b * NUM_ENTITY_TOKENS + MY_CHARS_TOK_START;
                let is_root_seat = tok[base..base + 3] == self.root_char_toks;
                row[ACTION_SPACE_SIZE] = if is_root_seat {
                    self.root_v
                } else {
                    -self.root_v
                };
            }
            out
        }
        fn eval_leaves_with_oracle(
            &self,
            _obs: &[f32],
            _tok: &[i32],
            _eq: &[i32],
            _priv_vec: &[f32],
            _mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE]
        }
    }

    let reg = &REGISTRY_V2;
    let pool = retaim_core::deck_pool::DeckPool::from_toml_str(
        reg,
        "meta",
        retaim_core::deck_pool::EMBEDDED_META_TOML,
    )
    .expect("meta");
    let opp_deck = pool
        .decks
        .iter()
        .find(|d| d.characters != pool.decks[0].characters)
        .expect("distinct opp deck");
    let mut game = GameV2::new_game(
        reg,
        pool.decks[0].characters,
        &pool.decks[0].cards,
        opp_deck.characters,
        &opp_deck.cards,
        GameConfigV2::default(),
        42,
    )
    .expect("valid game");
    game.state.phase = PhaseKind::Action;
    game.state.waiting = WaitingV2::Action { who: 0 };
    game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
    game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
    game.state.players[0].hands.clear();
    game.state.players[0].dice = DicePoolV2::EMPTY;
    game.state.players[0].dice.add(DiceKind::OmniOrAligned, 6);
    let mut obs0 = [0.0f32; retaim_core::encoder::ACTOR_OBS_DIM];
    let mut tok0 = [0i32; NUM_ENTITY_TOKENS];
    let mut eq0 = [0i32; retaim_core::encoder::CHAR_EQUIP_SLOTS];
    retaim_core::encoder::encode_actor_features(
        reg,
        &game.state,
        &[],
        0,
        &mut obs0,
        &mut tok0,
        &mut eq0,
    );
    let root_char_toks: [i32; 3] = tok0[MY_CHARS_TOK_START..MY_CHARS_TOK_START + 3]
        .try_into()
        .unwrap();
    // Phase 0 gets 18 sims across 4 candidates (~4 visits each -> n_shared < 6 -> paired == None).
    let cfg = BeliefSearchConfig {
        num_worlds: 6,
        sims_per_world: 6,
        max_considered_actions: 4,
        ..BeliefSearchConfig::default()
    };
    let dec = belief_puct_search_blind_detailed_with_eval(
        reg,
        &game,
        &GapEval {
            root_v: 0.98,
            root_char_toks,
        },
        cfg,
        11,
        None,
        None,
        None,
    );
    assert_ne!(
        dec.stats.stop_reason, "deadband_trim",
        "deadband_trim must fail closed when k_particles >= 6 and paired_crn_stats is None"
    );
}

#[test]
fn issue28_choose_raw_tactical_action_with_sub_ev_handles_zero_mask() {
    let reg = &REGISTRY_V2;
    let cards = [332004u32; 30];
    let game = GameV2::new_game(
        reg,
        [1101, 1201, 1301],
        &cards,
        [1401, 1501, 1601],
        &cards,
        GameConfigV2::default(),
        1,
    )
    .expect("valid game");
    assert_eq!(
        choose_raw_tactical_action_with_sub_ev(reg, &game, 0, 0, &[], None),
        (IDX_DECLARE_END, 0, false)
    );
}
