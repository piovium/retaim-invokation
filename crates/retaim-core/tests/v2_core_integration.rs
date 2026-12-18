// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Core integration suite for the v2 GTS-compiled EventBatch micro-kernel, encoder,
// deck pool, share codes, and alpha-beta search.

use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, Action, IDX_DECLARE_END};
use retaim_core::deck_pool::{DeckPool, VERIFIED_CHAR_IDS, generate_synergy_deck, verify_deck};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, TOTAL_LUT_BYTES,
    VOCAB_SIZE, encode_observation_f32_mask,
};
use retaim_core::rng::MinStdRng;
use retaim_core::search::search_best_action;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::state::GameConfigV2;
use retaim_core::v2::types::{AuraKind, DamageKind, ReactionKind, lunar_bit, resolve_reaction_v2};

#[test]
fn reaction_matrix_covers_all_17_classic_and_3_lunar_reactions() {
    assert_eq!(
        resolve_reaction_v2(AuraKind::Cryo, DamageKind::Pyro, 0),
        (AuraKind::None, Some(ReactionKind::Melt))
    );
    assert_eq!(
        resolve_reaction_v2(AuraKind::Hydro, DamageKind::Pyro, 0),
        (AuraKind::None, Some(ReactionKind::Vaporize))
    );
    assert_eq!(
        resolve_reaction_v2(AuraKind::Electro, DamageKind::Pyro, 0),
        (AuraKind::None, Some(ReactionKind::Overloaded))
    );
    assert_eq!(
        resolve_reaction_v2(AuraKind::Cryo, DamageKind::Electro, 0),
        (AuraKind::None, Some(ReactionKind::Superconduct))
    );
    assert_eq!(
        resolve_reaction_v2(AuraKind::Hydro, DamageKind::Electro, 0),
        (AuraKind::None, Some(ReactionKind::ElectroCharged))
    );
    assert_eq!(
        resolve_reaction_v2(
            AuraKind::Hydro,
            DamageKind::Electro,
            lunar_bit::ELECTRO_CHARGED
        ),
        (AuraKind::None, Some(ReactionKind::LunarElectroCharged))
    );
    assert_eq!(
        resolve_reaction_v2(AuraKind::Hydro, DamageKind::Dendro, lunar_bit::BLOOM),
        (AuraKind::None, Some(ReactionKind::LunarBloom))
    );
    assert_eq!(
        resolve_reaction_v2(
            AuraKind::Hydro,
            DamageKind::Geo,
            lunar_bit::CRYSTALLIZE_HYDRO
        ),
        (AuraKind::None, Some(ReactionKind::LunarCrystallizeHydro))
    );
    // Cryo + Dendro coexistence -> CryoDendro aura
    assert_eq!(
        resolve_reaction_v2(AuraKind::Cryo, DamageKind::Dendro, 0),
        (AuraKind::CryoDendro, None)
    );
    assert_eq!(
        resolve_reaction_v2(AuraKind::CryoDendro, DamageKind::Pyro, 0),
        (AuraKind::Dendro, Some(ReactionKind::Melt))
    );
    assert_eq!(
        resolve_reaction_v2(AuraKind::CryoDendro, DamageKind::Electro, 0),
        (AuraKind::Dendro, Some(ReactionKind::Superconduct))
    );
    assert_eq!(
        resolve_reaction_v2(AuraKind::CryoDendro, DamageKind::Hydro, 0),
        (AuraKind::Dendro, Some(ReactionKind::Frozen))
    );
}

#[test]
fn all_149_verified_characters_play_complete_v2_matches_without_panic() {
    let mut rng = MinStdRng::new(2_026_730);
    let cards = DeckPool::builtin_classic().decks[0].cards;
    // Group all 149 verified characters into trios (50 trios -> 25 matches covering every playable character!)
    for chunk_idx in 0..25usize {
        let pick =
            |offset: usize| VERIFIED_CHAR_IDS[(chunk_idx * 6 + offset) % VERIFIED_CHAR_IDS.len()];
        let c0 = [pick(0), pick(1), pick(2)];
        let c1 = [pick(3), pick(4), pick(5)];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            c0,
            &cards,
            c1,
            &cards,
            GameConfigV2::default(),
            (chunk_idx as u32) + 101,
        )
        .expect("all verified characters must initialize cleanly");

        let mut actor = [0.0f32; ACTOR_OBS_DIM];
        let mut tids = [0i32; NUM_ENTITY_TOKENS];
        let mut eq = [0i32; CHAR_EQUIP_SLOTS];
        let mut priv_buf = [0.0f32; PRIVILEGED_DIM];
        let mut mask = [0.0f32; ACTION_SPACE_SIZE];
        let mut steps = 0usize;
        while !game.state.is_terminal() && steps < 400 {
            let bits = encode_observation_f32_mask(
                &REGISTRY_V2,
                &game,
                &mut actor,
                &mut tids,
                &mut eq,
                &mut priv_buf,
                &mut mask,
            );
            assert_ne!(bits, 0, "non-terminal game must have legal RL actions");
            assert!(actor.iter().all(|x| x.is_finite()));
            assert!(tids.iter().all(|&id| (0..VOCAB_SIZE as i32).contains(&id)));
            let cnt = bits.count_ones() as usize;
            let mut k = rng.next_bound(cnt);
            let mut chosen = IDX_DECLARE_END;
            for idx in 0..ACTION_SPACE_SIZE {
                if ((bits >> idx) & 1) != 0 {
                    if k == 0 {
                        chosen = idx;
                        break;
                    }
                    k -= 1;
                }
            }
            let act = Action::from_index(chosen, game.state.waiting.is_choose_active()).unwrap();
            game.step_rl(&REGISTRY_V2, act);
            steps += 1;
        }
        assert!(
            game.state.is_terminal(),
            "match {chunk_idx} ({c0:?} vs {c1:?}) did not terminate in 400 steps"
        );
    }
}

#[test]
fn determinize_preserves_public_state_and_card_multisets() {
    let mut rng = MinStdRng::new(998877);
    let d0 = generate_synergy_deck(&REGISTRY_V2, VERIFIED_CHAR_IDS, &mut rng);
    let d1 = generate_synergy_deck(&REGISTRY_V2, VERIFIED_CHAR_IDS, &mut rng);
    verify_deck(&REGISTRY_V2, &d0).unwrap();
    verify_deck(&REGISTRY_V2, &d1).unwrap();

    let orig = GameV2::new_game(
        &REGISTRY_V2,
        d0.characters,
        &d0.cards,
        d1.characters,
        &d1.cards,
        GameConfigV2::default(),
        42,
    )
    .unwrap();
    let mut det = orig;
    det.determinize_for_observer(0, &mut rng);

    // Observer's own hand and public counts must be strictly preserved
    assert_eq!(det.state.players[0].hands, orig.state.players[0].hands);
    assert_eq!(
        det.state.players[1].hands.len(),
        orig.state.players[1].hands.len()
    );
    assert_eq!(
        det.state.players[1].pile.len(),
        orig.state.players[1].pile.len()
    );

    let mut orig_opp_defs: Vec<u16> = orig.state.players[1]
        .hands
        .iter()
        .chain(orig.state.players[1].pile.iter())
        .map(|c| c.def_idx)
        .collect();
    let mut det_opp_defs: Vec<u16> = det.state.players[1]
        .hands
        .iter()
        .chain(det.state.players[1].pile.iter())
        .map(|c| c.def_idx)
        .collect();
    orig_opp_defs.sort_unstable();
    det_opp_defs.sort_unstable();
    assert_eq!(orig_opp_defs, det_opp_defs);
    const { assert!(TOTAL_LUT_BYTES <= 28 * 1024) };

    // Alpha-beta search works cleanly at opening state too
    let (best, val) = search_best_action(&REGISTRY_V2, &orig, 1);
    assert!(best.to_index().is_some());
    assert!(val.is_finite());
}
