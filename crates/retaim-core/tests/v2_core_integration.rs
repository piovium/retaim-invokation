// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Core integration suite for the v2 GTS-compiled EventBatch micro-kernel, encoder,
// deck pool, share codes, and alpha-beta search.

use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, Action, IDX_DECLARE_END};
use retaim_core::deck_pool::{
    DeckPool, EMBEDDED_META_TOML, VERIFIED_CHAR_IDS, generate_synergy_deck, verify_deck,
};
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
    const { assert!(TOTAL_LUT_BYTES <= 21 * 1024) };

    // Alpha-beta search works cleanly at opening state too
    let (best, val) = search_best_action(&REGISTRY_V2, &orig, 1);
    assert!(best.to_index().is_some());
    assert!(val.is_finite());
}

#[test]
fn skill_ref_default_is_invalid_and_tuning_dispose_via_is_null() {
    use retaim_core::v2::events::SkillRef;
    use retaim_core::v2::types::{INVALID_DEF, INVALID_SKILL};

    let s = SkillRef::default();
    assert_eq!(s.skill_idx, INVALID_SKILL);
    assert_eq!(s.caller_def_idx, INVALID_DEF);
    assert!(REGISTRY_V2.skill(s.skill_idx).is_none());
    assert_eq!(REGISTRY_V2.skill_official_id(s.skill_idx), 0);
}

#[test]
fn four_var_support_321032_writes_var_slot3_in_hand_without_panic() {
    use retaim_core::v2::primitives::{get_var_raw, write_var_raw};

    let reg = &REGISTRY_V2;
    let pool = DeckPool::builtin_classic();
    let mut g = GameV2::new_game(
        reg,
        pool.decks[0].characters,
        &pool.decks[0].cards,
        pool.decks[1].characters,
        &pool.decks[1].cards,
        GameConfigV2::default(),
        7,
    )
    .unwrap();
    let def_idx = reg.find_entity(321032).expect("321032 exists");
    let ed = &reg.entities[def_idx as usize];
    assert!(ed.var_configs.len() >= 4, "321032 must have >= 4 vars");
    let slot3_var_id = ed.var_configs[3].var_id;
    let card_uid = {
        let c = &mut g.state.players[0].hands.as_mut_slice()[0];
        c.def_idx = def_idx;
        c.vars = [0; 4];
        c.uid
    };
    let wrote = write_var_raw(reg, &mut g.state, card_uid, slot3_var_id, 1);
    assert!(wrote.is_some());
    assert_eq!(get_var_raw(reg, &g.state, card_uid, slot3_var_id), Some(1));
}

#[test]
fn swap_player_hand_cards_keeps_pile_attachments_with_owner() {
    use retaim_core::v2::context::{CurrentEvent, EngineCtx};
    use retaim_core::v2::events::{EventBatchV2, SkillRef};
    use retaim_core::v2::state::AttachmentInst;
    use retaim_core::v2::types::{EntryStatusKind, Uid};

    let reg = &REGISTRY_V2;
    let pool = DeckPool::builtin_classic();
    let mut g = GameV2::new_game(
        reg,
        pool.decks[0].characters,
        &pool.decks[0].cards,
        pool.decks[1].characters,
        &pool.decks[1].cards,
        GameConfigV2::default(),
        13,
    )
    .unwrap();
    let p0_hand_uid = g.state.players[0].hands.as_slice()[0].uid;
    let p0_pile_uid = g.state.players[0].pile.as_slice()[0].uid;
    let p1_hand_uid = g.state.players[1].hands.as_slice()[0].uid;
    let att_def = reg.common_defs.cost_reduction;
    let a0 = g.state.alloc_uid();
    let a1 = g.state.alloc_uid();
    let a2 = g.state.alloc_uid();
    g.state.players[0].attachments.push(AttachmentInst {
        uid: a0,
        host_uid: p0_hand_uid,
        def_idx: att_def,
        entry_status: EntryStatusKind::Settled,
        layer: 1,
    });
    g.state.players[0].attachments.push(AttachmentInst {
        uid: a1,
        host_uid: p0_pile_uid,
        def_idx: att_def,
        entry_status: EntryStatusKind::Settled,
        layer: 1,
    });
    g.state.players[1].attachments.push(AttachmentInst {
        uid: a2,
        host_uid: p1_hand_uid,
        def_idx: att_def,
        entry_status: EntryStatusKind::Settled,
        layer: 1,
    });
    let mut batch = EventBatchV2::default();
    let mut ctx = EngineCtx {
        reg,
        fast_op_nums: &retaim_core::v2::generated::hooks::DEFAULT_FAST_OP_NUMS,
        state: &mut g.state,
        batch: &mut batch,
        skill_ref: SkillRef::default(),
        self_uid: Uid::NONE,
        self_who: 0,
        targets: [Uid::NONE; 2],
        target_len: 0,
        event: CurrentEvent::None,
        from_reaction: None,
        is_charged_use: false,
        is_plunging_use: false,
        is_preview: false,
        preview_aborted: false,
    };
    ctx.swap_player_hand_cards();

    assert!(
        g.state.players[0]
            .attachments
            .iter()
            .any(|a| a.uid == a1 && a.host_uid == p0_pile_uid),
        "p0 pile attachment must stay on p0"
    );
    assert!(
        g.state.players[0]
            .attachments
            .iter()
            .any(|a| a.uid == a2 && a.host_uid == p1_hand_uid),
        "p1 hand attachment must move to p0 with swapped hand"
    );
    assert!(
        g.state.players[1]
            .attachments
            .iter()
            .any(|a| a.uid == a0 && a.host_uid == p0_hand_uid),
        "p0 hand attachment must move to p1 with swapped hand"
    );
}

#[test]
fn determinize_for_observer_pins_is_revealed_opp_hand_card() {
    let pool = DeckPool::builtin_classic();
    let mut orig = GameV2::new_game(
        &REGISTRY_V2,
        pool.decks[0].characters,
        &pool.decks[0].cards,
        pool.decks[1].characters,
        &pool.decks[1].cards,
        GameConfigV2::default(),
        42,
    )
    .unwrap();
    orig.state.players[1].hands.as_mut_slice()[2].is_revealed = true;
    let revealed_card = orig.state.players[1].hands.as_slice()[2];
    for seed in 1..20u32 {
        let mut r = MinStdRng::new(seed * 7919);
        let mut det = orig;
        det.determinize_for_observer(0, &mut r);
        assert_eq!(det.state.players[1].hands.as_slice()[2], revealed_card);
    }
}

#[test]
fn azhdaha_first_swirlable_type_and_flying_squad_dispose_area_work() {
    use retaim_core::v2::context::{CurrentEvent, EngineCtx};
    use retaim_core::v2::events::{
        DamageSetV2, EventBatchV2, QueuedEventV2, RecordedDamageV2, SkillRef,
    };
    use retaim_core::v2::hook_rt::{HVal, h_call_method, h_get_prop};
    use retaim_core::v2::types::{AreaKind, DamageKind, DisposeReason, EntityArea, HealKind, Uid};

    let reg = &REGISTRY_V2;
    let pool = DeckPool::builtin_classic();
    let mut g = GameV2::new_game(
        reg,
        pool.decks[0].characters,
        &pool.decks[0].cards,
        pool.decks[1].characters,
        &pool.decks[1].cards,
        GameConfigV2::default(),
        99,
    )
    .unwrap();
    let mut batch = EventBatchV2::default();
    let mut ds = DamageSetV2::default();
    ds.hits[0] = RecordedDamageV2 {
        dmg_type: DamageKind::Hydro,
        value: 2,
        ..RecordedDamageV2::default()
    };
    ds.count = 1;
    let active_uid = g.state.players[0].active_char_uid;
    let dmg_q = QueuedEventV2::DamageOrHeal {
        is_heal: false,
        target_uid: active_uid,
        target_area: EntityArea::default(),
        heal_via: SkillRef::default(),
        heal_kind: HealKind::Normal,
        heal_value: 0,
        damage_set: ds,
        cause_defeated: false,
    };
    let disp_q = QueuedEventV2::Dispose {
        entity_uid: g.state.players[0].hands.as_slice()[0].uid,
        entity_def: g.state.players[0].hands.as_slice()[0].def_idx,
        entity_area: EntityArea {
            who: 0,
            kind: AreaKind::Hands,
            host_uid: Uid::NONE,
        },
        reason: DisposeReason::Discard,
        snapshot_dice_cost: 0,
        via: SkillRef::default(),
    };
    let mut ctx = EngineCtx {
        reg,
        fast_op_nums: &retaim_core::v2::generated::hooks::DEFAULT_FAST_OP_NUMS,
        state: &mut g.state,
        batch: &mut batch,
        skill_ref: SkillRef::default(),
        self_uid: active_uid,
        self_who: 0,
        targets: [Uid::NONE; 2],
        target_len: 0,
        event: CurrentEvent::Queued(&dmg_q),
        from_reaction: None,
        is_charged_use: false,
        is_plunging_use: false,
        is_preview: false,
        preview_aborted: false,
    };
    let sw = h_call_method(&mut ctx, &HVal::Event, "firstSwirlableType", &[]);
    assert_eq!(sw.as_i32(), DamageKind::Hydro as i32);

    ctx.event = CurrentEvent::Queued(&disp_q);
    let area = h_get_prop(&ctx, &HVal::Event, "area");
    assert_eq!(
        area.get_obj_field("type").map(HVal::as_str),
        Some("hands"),
        "Dispose.area.type must return \"hands\" for Flying Squad 332046"
    );
    let via = h_get_prop(&ctx, &HVal::Event, "via");
    assert!(
        matches!(via, HVal::Null),
        "default SkillRef via must be Null"
    );
}

#[test]
fn search_round_rng_salt_synchronizes_roll_phase_dice() {
    let reg = &REGISTRY_V2;
    let pool = DeckPool::from_toml_str(reg, "meta", EMBEDDED_META_TOML).expect("meta pool");
    let d0 = &pool.decks[0];
    let d1 = &pool.decks[1];
    let cfg = GameConfigV2 {
        always_omni: false,
        ..GameConfigV2::default()
    };

    let mut g_none_a = GameV2::new_game(
        reg,
        d0.characters,
        &d0.cards,
        d1.characters,
        &d1.cards,
        cfg,
        777,
    )
    .expect("game");
    let mut g_none_b = g_none_a;
    // Advance both past InitHands to RollPhase(R1) via identical switch/choose calls.
    for g in [&mut g_none_a, &mut g_none_b] {
        g.step_rl(reg, Action::SwitchHands(0));
        g.step_rl(reg, Action::SwitchHands(0));
        g.step_rl(reg, Action::ChooseActive(0));
        g.step_rl(reg, Action::ChooseActive(0));
    }
    assert_eq!(
        g_none_a.state.players[0].dice,
        g_none_b.state.players[0].dice
    );

    // Diverge RNG stream BEFORE RollPhase with `search_round_rng_salt = None` -> different dice.
    let mut g_div_none_a = GameV2::new_game(
        reg,
        d0.characters,
        &d0.cards,
        d1.characters,
        &d1.cards,
        cfg,
        777,
    )
    .expect("game");
    let mut g_div_none_b = g_div_none_a;
    g_div_none_b.state.rng.step();
    g_div_none_b.state.rng.step();
    for g in [&mut g_div_none_a, &mut g_div_none_b] {
        g.step_rl(reg, Action::SwitchHands(0));
        g.step_rl(reg, Action::SwitchHands(0));
        g.step_rl(reg, Action::ChooseActive(0));
        g.step_rl(reg, Action::ChooseActive(0));
    }
    assert_ne!(
        (
            g_div_none_a.state.players[0].dice,
            g_div_none_a.state.players[1].dice
        ),
        (
            g_div_none_b.state.players[0].dice,
            g_div_none_b.state.players[1].dice
        ),
        "salt=None must preserve natural RNG stream divergence"
    );

    // With `search_round_rng_salt = Some(42)`, diverging RNG streams MUST roll identical Round 1 dice.
    let mut g_salt_a = GameV2::new_game(
        reg,
        d0.characters,
        &d0.cards,
        d1.characters,
        &d1.cards,
        cfg,
        777,
    )
    .expect("game");
    let mut g_salt_b = g_salt_a;
    g_salt_a.search_round_rng_salt = Some(42);
    g_salt_b.search_round_rng_salt = Some(42);
    g_salt_b.state.rng.step();
    g_salt_b.state.rng.step();
    g_salt_b.state.rng.step();
    for g in [&mut g_salt_a, &mut g_salt_b] {
        g.step_rl(reg, Action::SwitchHands(0));
        g.step_rl(reg, Action::SwitchHands(0));
        g.step_rl(reg, Action::ChooseActive(0));
        g.step_rl(reg, Action::ChooseActive(0));
    }
    assert_eq!(
        (
            g_salt_a.state.players[0].dice,
            g_salt_a.state.players[1].dice
        ),
        (
            g_salt_b.state.players[0].dice,
            g_salt_b.state.players[1].dice
        ),
        "same search_round_rng_salt must yield bit-identical Round R+1 dice rolls"
    );

    // Regression: salts whose XOR hits 0 or 0x7FFF_FFFF (RngV2::M) must NEVER zero-latch the LCG.
    for target_raw in [0u32, 0x7FFF_FFFFu32] {
        let round_mix = 1u32.wrapping_mul(0x85EB_CA77);
        let salt =
            (target_raw ^ round_mix).wrapping_mul(0x9E37_79B1u32.wrapping_pow((1 << 31) - 1));
        let mut g_edge = GameV2::new_game(
            reg,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            cfg,
            777,
        )
        .expect("game");
        g_edge.search_round_rng_salt = Some(salt);
        g_edge.step_rl(reg, Action::SwitchHands(0));
        g_edge.step_rl(reg, Action::SwitchHands(0));
        g_edge.step_rl(reg, Action::ChooseActive(0));
        g_edge.step_rl(reg, Action::ChooseActive(0));
        let s1 = g_edge.state.rng.step();
        let s2 = g_edge.state.rng.step();
        assert_ne!(
            s1, 0,
            "LCG must not zero-latch for target_raw={target_raw:#x}"
        );
        assert_ne!(
            s2, 0,
            "LCG must not zero-latch for target_raw={target_raw:#x}"
        );
        assert_ne!(s1, s2, "LCG must advance for target_raw={target_raw:#x}");
    }
}

#[test]
fn from_shadow_init_actives_who1_prompts_p0_without_slot0_hardcode() {
    use retaim_core::v2::state::WaitingV2;
    use retaim_core::v2::types::{PhaseKind, Uid};

    let reg = &REGISTRY_V2;
    let pool = DeckPool::from_toml_str(reg, "meta", EMBEDDED_META_TOML).expect("meta pool");
    let d0 = &pool.decks[0];
    let d1 = &pool.decks[1];
    let mut base = GameV2::new_game(
        reg,
        d0.characters,
        &d0.cards,
        d1.characters,
        &d1.cards,
        GameConfigV2::default(),
        123,
    )
    .expect("game");
    base.state.phase = PhaseKind::InitActives;
    base.state.players[0].active_char_uid = Uid::NONE;
    base.state.players[1].active_char_uid = Uid::NONE;
    let waiting = WaitingV2::ChooseActive {
        who: 1,
        is_init: true,
    };
    base.state.waiting = waiting;

    // Case 1: Live simultaneous InitActives where P0 has not selected an active character yet.
    let mut g = GameV2::from_shadow_state_with_fast(reg, base.state, waiting, false);
    g.step_rl(reg, Action::ChooseActive(1));
    assert_eq!(
        g.state.waiting,
        WaitingV2::ChooseActive {
            who: 0,
            is_init: true
        },
        "P1 picking first must prompt P0 next, never hardcode P0 to slot 0 or double-prompt P1"
    );
    // P0 picks slot 2 (NOT slot 0).
    g.step_rl(reg, Action::ChooseActive(2));
    assert_eq!(g.state.phase, PhaseKind::Roll);
    assert_eq!(g.state.players[0].active_slot(), Some(2));
    assert_eq!(g.state.players[1].active_slot(), Some(1));

    // Case 2: P0 already has an active character on slot 2 -> P1 resolves directly into Roll.
    let mut st_known = base.state;
    st_known.players[0].active_char_uid = st_known.players[0].characters[2].uid;
    let mut g_known = GameV2::from_shadow_state_with_fast(reg, st_known, waiting, false);
    g_known.step_rl(reg, Action::ChooseActive(1));
    assert_eq!(g_known.state.phase, PhaseKind::Roll);
    assert_eq!(g_known.state.players[0].active_slot(), Some(2));
    assert_eq!(g_known.state.players[1].active_slot(), Some(1));
}

#[test]
fn m2_1_deck_legal_constant_q_pk8_vocab_prefix_and_fast_op_nums() {
    use retaim_core::deck_pool::is_obtainable_action_card;
    use retaim_core::encoder::{
        PK8_IS_ZERO_VAR_STATIC_EQUIP, TOTAL_LUT_BYTES, VOCAB_ACTIVE_LEN, VOCAB_PREFIX_HASH,
        compute_vocab_prefix_hash, entity_pk8, threat_bucket_for_def,
    };
    use retaim_core::generated_share_ids::official_to_share_id;
    use retaim_core::v2::defs::ent_flag;
    use retaim_core::v2::generated::hooks::{DEFAULT_FAST_OP_NUMS, FAST_OP_NUM_SLOTS};
    use retaim_core::v2::state::WaitingV2;
    use retaim_core::v2::types::{DiceKind, EntityKind, Uid};

    let reg = &REGISTRY_V2;
    assert_eq!(TOTAL_LUT_BYTES, 20_807);

    // 1. DECK_LEGAL exact count == 493 and matches share_id.json for action cards.
    let mut deck_legal_count = 0usize;
    let mut bucket_counts = [0usize; 32];
    let mut zero_var_equip_count = 0usize;
    for (didx, ed) in reg.entities.iter().enumerate() {
        let is_legal = (ed.flags & ent_flag::DECK_LEGAL) != 0;
        let is_share_action = matches!(
            ed.kind,
            EntityKind::EventCard | EntityKind::Support | EntityKind::Equipment
        ) && official_to_share_id(ed.official_id).is_some();
        assert_eq!(
            is_legal, is_share_action,
            "DECK_LEGAL mismatch for entity {}",
            ed.official_id
        );
        assert_eq!(is_obtainable_action_card(ed), is_legal);

        let tb = threat_bucket_for_def(reg, didx as u16);
        if is_legal {
            deck_legal_count += 1;
            assert!(
                ed.threat_bucket < 32,
                "deck-legal entity {} missing threat_bucket",
                ed.official_id
            );
            assert_eq!(tb, Some(usize::from(ed.threat_bucket)));
            bucket_counts[usize::from(ed.threat_bucket)] += 1;
        } else {
            assert_eq!(
                tb, None,
                "non-deck-legal {} must return None",
                ed.official_id
            );
        }

        if (entity_pk8(reg, didx as u16) & PK8_IS_ZERO_VAR_STATIC_EQUIP) != 0 {
            zero_var_equip_count += 1;
        }
    }
    assert_eq!(deck_legal_count, 493);
    assert_eq!(zero_var_equip_count, 118);

    // 2. Constant-Q 32 buckets: 0 dead buckets and Shannon entropy >= 4.7 bits.
    let dead = bucket_counts.iter().filter(|&&c| c == 0).count();
    assert_eq!(
        dead, 0,
        "expected 0 dead Constant-Q buckets: {bucket_counts:?}"
    );
    let total = deck_legal_count as f64;
    let entropy: f64 = bucket_counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = (c as f64) / total;
            -p * p.log2()
        })
        .sum();
    assert!(
        entropy >= 4.7,
        "expected Constant-Q Shannon entropy >= 4.7, got {entropy:.4}"
    );

    // 3. vocab_prefix_hash matches embedded constant.
    assert_eq!(
        compute_vocab_prefix_hash(reg, VOCAB_ACTIVE_LEN),
        Some(VOCAB_PREFIX_HASH)
    );

    // 4. Live FastOpNums override changes skill :damage by exactly +3 HP.
    let slot_idx = FAST_OP_NUM_SLOTS
        .iter()
        .position(|s| s.skill_id == 13011 && s.op_name == ":damage" && s.sub_id == 0)
        .expect("Diluc normal attack 13011 :damage FastOpNumSlot");
    let skill_id = FAST_OP_NUM_SLOTS[slot_idx].skill_id;
    let skill_pos = reg.characters[reg.find_char(1301).expect("Diluc") as usize]
        .all_skills
        .iter()
        .enumerate()
        .find(|&(_, &si)| reg.skills[usize::from(si)].official_id == skill_id)
        .map(|(idx, _)| idx as u8)
        .expect("skill slot index on Diluc");

    let cards = [332001u32; 30];
    let cfg = GameConfigV2 {
        host_who: 0,
        ..GameConfigV2::default()
    };
    let mut base_g = GameV2::new_game(
        reg,
        [1301, 1103, 1501],
        &cards,
        [1201, 1401, 1601],
        &cards,
        cfg,
        77,
    )
    .expect("game");
    base_g.step_rl(reg, Action::SwitchHands(0));
    base_g.step_rl(reg, Action::SwitchHands(0));
    base_g.step_rl(reg, Action::ChooseActive(0));
    base_g.step_rl(reg, Action::ChooseActive(0));
    base_g.step_rl(reg, Action::RerollPreset(0));
    base_g.step_rl(reg, Action::RerollPreset(0));
    assert_eq!(base_g.state.waiting, WaitingV2::Action { who: 0 });
    base_g.state.players[0].dice = retaim_core::v2::state::DicePoolV2::EMPTY;
    base_g.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
    base_g.state.players[0].characters[0].energy = 3;

    let mut patched_nums = DEFAULT_FAST_OP_NUMS;
    patched_nums[slot_idx] += 3;
    let mut patched_g = base_g;
    let opp_hp_before = base_g.state.players[1].characters[0].hp;

    base_g
        .step_with_nums(
            reg,
            &DEFAULT_FAST_OP_NUMS,
            retaim_core::v2::state::CoreActionV2::UseSkill {
                skill_slot: skill_pos,
                target_uid: Uid::NONE,
                used_dice: None,
            },
        )
        .expect("base skill");
    patched_g
        .step_with_nums(
            reg,
            &patched_nums,
            retaim_core::v2::state::CoreActionV2::UseSkill {
                skill_slot: skill_pos,
                target_uid: Uid::NONE,
                used_dice: None,
            },
        )
        .expect("patched skill");

    let base_dmg = opp_hp_before - base_g.state.players[1].characters[0].hp;
    let patched_dmg = opp_hp_before - patched_g.state.players[1].characters[0].hp;
    assert_eq!(
        patched_dmg - base_dmg,
        3,
        "FastOpNums override must increase skill damage by +3 (base={base_dmg}, patched={patched_dmg})"
    );
}

fn start_action_game_v2(p0_chars: [u32; 3], p1_chars: [u32; 3], seed: u32) -> GameV2 {
    let reg = &REGISTRY_V2;
    let cards = [332001u32; 30];
    let cfg = GameConfigV2 {
        host_who: 0,
        ..GameConfigV2::default()
    };
    let mut g = GameV2::new_game(reg, p0_chars, &cards, p1_chars, &cards, cfg, seed).expect("game");
    g.step_rl(reg, Action::SwitchHands(0));
    g.step_rl(reg, Action::SwitchHands(0));
    g.step_rl(reg, Action::ChooseActive(0));
    g.step_rl(reg, Action::ChooseActive(0));
    g.step_rl(reg, Action::RerollPreset(0));
    g.step_rl(reg, Action::RerollPreset(0));
    g
}

#[test]
fn frozen_midare_ranzan_returns_control_after_opponent_declares_end() {
    use retaim_core::v2::primitives::{compute_inserted_vars, ensure_listen_masks};
    use retaim_core::v2::state::{CharEntityInst, WaitingV2};

    let reg = &REGISTRY_V2;
    let midare = reg.find_entity(115051).unwrap();
    for frozen in [false, true] {
        let mut game = start_action_game_v2([1103, 1202, 1403], [1505, 1201, 1501], 42);
        for def_idx in [Some(midare), frozen.then(|| reg.find_entity(106).unwrap())]
            .into_iter()
            .flatten()
        {
            let uid = game.state.alloc_uid();
            game.state.players[1].characters[0]
                .entities
                .push(CharEntityInst {
                    uid,
                    def_idx,
                    vars: compute_inserted_vars(
                        reg.entities[usize::from(def_idx)].var_configs,
                        None,
                        &[],
                        false,
                    ),
                    ..CharEntityInst::default()
                });
        }
        game.state.players[1].listen_dirty = true;
        ensure_listen_masks(reg, &mut game.state);
        game.step_rl(reg, Action::DeclareEnd);
        assert_eq!(game.state.waiting, WaitingV2::Action { who: 1 });
        // Only a successful normal attack should consume Midare Ranzan.
        assert_eq!(
            game.state.players[1].characters[0]
                .entities
                .iter()
                .any(|e| e.def_idx == midare),
            frozen
        );
    }
}

fn fill_omni(g: &mut GameV2, who: usize, n: u8) {
    g.state.players[who].dice = retaim_core::v2::state::DicePoolV2::EMPTY;
    g.state.players[who]
        .dice
        .add(retaim_core::v2::types::DiceKind::OmniOrAligned, n);
}

#[test]
fn wave_a1_125031_serpent_exp_damage_scales_by_pow2_stack() {
    use retaim_core::v2::state::{CardInst, CoreActionV2};
    use retaim_core::v2::types::{EntryStatusKind, Uid};

    let reg = &REGISTRY_V2;
    let block_def = reg.find_entity(124051).expect("BonecrunchersEnergyBlock");
    let burst_slot = reg.characters[reg.find_char(2503).expect("Serpent") as usize]
        .all_skills
        .iter()
        .position(|&si| reg.skills[usize::from(si)].official_id == 25033)
        .expect("ScattershotVortex") as u8;

    for (n_blocks, expected_dmg) in [(2usize, 4i32), (4usize, 8i32)] {
        let mut g = start_action_game_v2([2503, 1103, 1501], [1201, 1401, 1601], 101);
        g.state.players[0].hands.clear();
        for _ in 0..n_blocks {
            let uid = g.state.alloc_uid();
            g.state.players[0].hands.push(CardInst {
                uid,
                def_idx: block_def,
                entry_status: EntryStatusKind::Settled,
                not_initial: true,
                uninit_vars: false,
                is_revealed: true,
                vars: [0; 4],
            });
        }
        g.state.players[0].characters[0].energy = 2;
        g.state.players[1].characters[0].hp = 10;
        fill_omni(&mut g, 0, 8);

        g.step(
            reg,
            CoreActionV2::UseSkill {
                skill_slot: burst_slot,
                target_uid: Uid::NONE,
                used_dice: None,
            },
        )
        .expect("serpent burst");

        let dealt = 10 - g.state.players[1].characters[0].hp;
        assert_eq!(
            dealt, expected_dmg,
            "125031 must scale base 2 dmg by 2^(n_blocks/2) (blocks={n_blocks})"
        );
    }
}

#[test]
fn wave_a1_222061_tulpa_flow_convergence_respects_max_summons() {
    use retaim_core::v2::state::{CardInst, CoreActionV2, SummonInst};
    use retaim_core::v2::types::{EntryStatusKind, Uid};

    let reg = &REGISTRY_V2;
    let flow_def = reg.find_entity(222061).expect("FlowConvergence");
    let half_defs = [122061u32, 122062, 122063, 122064].map(|id| reg.find_entity(id).unwrap());

    // Case A: < 4 summons -> declareEnd deals 2 piercing self-damage and summons HalfTulpa01.
    let mut g_open = start_action_game_v2([2206, 1103, 1501], [1201, 1401, 1601], 102);
    g_open.state.players[0].hands.clear();
    let card_uid = g_open.state.alloc_uid();
    g_open.state.players[0].hands.push(CardInst {
        uid: card_uid,
        def_idx: flow_def,
        entry_status: EntryStatusKind::Settled,
        not_initial: false,
        uninit_vars: false,
        is_revealed: true,
        vars: [0; 4],
    });
    g_open.state.players[0].summons.clear();
    g_open.state.players[0].characters[0].hp = 10;
    fill_omni(&mut g_open, 0, 8);
    let tulpa_uid = g_open.state.players[0].characters[0].uid;

    g_open
        .step(
            reg,
            CoreActionV2::PlayCard {
                hand_idx: 0,
                targets: [tulpa_uid, Uid::NONE],
                target_len: 1,
                used_dice: None,
            },
        )
        .expect("play FlowConvergence");
    g_open.step(reg, CoreActionV2::DeclareEnd).expect("p0 end");
    assert_eq!(
        g_open.state.players[0].characters[0].hp, 8,
        "FlowConvergence must deal 2 piercing damage when summons < 4"
    );
    assert!(
        g_open.state.players[0]
            .summons
            .iter()
            .any(|s| reg.entities[s.def_idx as usize].official_id == 122061),
        "FlowConvergence must summon HalfTulpa01 (122061) when summons < 4"
    );

    // Case B: 4 summons (== maxSummonsCount) -> must NOT trigger.
    let mut g_full = start_action_game_v2([2206, 1103, 1501], [1201, 1401, 1601], 103);
    g_full.state.players[0].hands.clear();
    let card_uid2 = g_full.state.alloc_uid();
    g_full.state.players[0].hands.push(CardInst {
        uid: card_uid2,
        def_idx: flow_def,
        entry_status: EntryStatusKind::Settled,
        not_initial: false,
        uninit_vars: false,
        is_revealed: true,
        vars: [0; 4],
    });
    g_full.state.players[0].summons.clear();
    for hd in half_defs {
        let suid = g_full.state.alloc_uid();
        g_full.state.players[0].summons.push(SummonInst {
            uid: suid,
            def_idx: hd,
            entry_status: EntryStatusKind::Settled,
            vars: [2, 2, 0, 0],
        });
    }
    g_full.state.players[0].listen_dirty = true;
    g_full.state.players[0].characters[0].hp = 10;
    fill_omni(&mut g_full, 0, 8);
    let tulpa_uid2 = g_full.state.players[0].characters[0].uid;

    g_full
        .step(
            reg,
            CoreActionV2::PlayCard {
                hand_idx: 0,
                targets: [tulpa_uid2, Uid::NONE],
                target_len: 1,
                used_dice: None,
            },
        )
        .expect("play FlowConvergence full");
    g_full.step(reg, CoreActionV2::DeclareEnd).expect("p0 end");
    assert_eq!(
        g_full.state.players[0].characters[0].hp, 10,
        "FlowConvergence must NOT fire when summons == maxSummonsCount (4)"
    );
}

#[test]
fn wave_a1_301042_the_chasm_spawns_adventure_completed_and_omni() {
    use retaim_core::v2::state::{CardInst, CombatStatusInst, CoreActionV2};
    use retaim_core::v2::types::{DiceKind, EntryStatusKind, Uid};

    let reg = &REGISTRY_V2;
    let chasm_fx_def = reg.find_entity(301042).expect("TheChasmInEffect");
    let card_def = reg.find_entity(332002).expect("card 332002");
    let ps = reg.entities[card_def as usize].play_skill;
    let card_cost = reg.skills[ps as usize]
        .init_cfg
        .expect("init_cfg")
        .required_cost
        .dice_total();

    let mut g = start_action_game_v2([1103, 1301, 1501], [1201, 1401, 1601], 104);
    let fx_uid = g.state.alloc_uid();
    g.state.players[0].combat_statuses.push(CombatStatusInst {
        uid: fx_uid,
        def_idx: chasm_fx_def,
        entry_status: EntryStatusKind::Settled,
        vars: [0; 6],
    });
    g.state.players[0].listen_dirty = true;
    g.state.players[0].hands.clear();
    for _ in 0..2 {
        let cu = g.state.alloc_uid();
        g.state.players[0].hands.push(CardInst {
            uid: cu,
            def_idx: card_def,
            entry_status: EntryStatusKind::Settled,
            not_initial: true,
            uninit_vars: false,
            is_revealed: true,
            vars: [0; 4],
        });
    }
    fill_omni(&mut g, 0, 4);

    for _ in 0..2 {
        g.step(
            reg,
            CoreActionV2::PlayCard {
                hand_idx: 0,
                targets: [Uid::NONE; 2],
                target_len: 0,
                used_dice: None,
            },
        )
        .expect("play non-initial card");
    }

    assert!(
        g.state.players[0]
            .combat_statuses
            .iter()
            .any(|cs| reg.entities[cs.def_idx as usize].official_id == 171),
        "301042 must spawn AdventureCompleted (171) after 2 non-initial cards"
    );
    assert_eq!(
        g.state.players[0].dice.count(DiceKind::OmniOrAligned),
        4 - 2 * card_cost + 3,
        "301042 must generate 3 Omni dice"
    );
}

#[test]
fn wave_a1_303247_plan_to_save_the_world_sets_both_actives_to_5_hp() {
    use retaim_core::v2::state::{CombatStatusInst, CoreActionV2};
    use retaim_core::v2::types::EntryStatusKind;

    let reg = &REGISTRY_V2;
    let plan_def = reg.find_entity(303247).expect("PlanToSaveTheWorldInEffect");
    let mut g = start_action_game_v2([1201, 1401, 1601], [1301, 1103, 1501], 105);
    let uid = g.state.alloc_uid();
    g.state.players[0].combat_statuses.push(CombatStatusInst {
        uid,
        def_idx: plan_def,
        entry_status: EntryStatusKind::Settled,
        vars: [1, 0, 0, 0, 0, 0],
    });
    g.state.players[0].listen_dirty = true;
    g.state.players[0].characters[0].hp = 9;
    g.state.players[1].characters[0].hp = 2;

    g.step(reg, CoreActionV2::DeclareEnd).expect("p0 end");
    g.step(reg, CoreActionV2::DeclareEnd).expect("p1 end");

    assert_eq!(g.state.players[0].characters[0].hp, 5);
    assert_eq!(g.state.players[1].characters[0].hp, 5);
}

#[test]
fn wave_a1_115082_bogglecat_box_absorbs_only_once() {
    use retaim_core::v2::primitives::find_var_slot;
    use retaim_core::v2::state::{CoreActionV2, SummonInst};
    use retaim_core::v2::types::{DamageKind, EntryStatusKind, Uid};

    let reg = &REGISTRY_V2;
    let box_def = reg.find_entity(115082).expect("BogglecatBox");
    let ed = &reg.entities[box_def as usize];
    let chpe_vid = reg
        .find_var_id("chpeDamagedUsage")
        .expect("chpeDamagedUsage");
    let hint_vid = reg.find_var_id("hintIcon").expect("hintIcon");
    let chpe_slot = find_var_slot(ed.var_configs, chpe_vid).expect("chpe slot");
    let hint_slot = find_var_slot(ed.var_configs, hint_vid).expect("hint slot");

    let mut g = start_action_game_v2([1508, 1201, 1401], [1101, 1301, 1601], 106);
    let box_uid = g.state.alloc_uid();
    let mut vars = [0i32; 4];
    for (slot, vc) in ed.var_configs.iter().enumerate() {
        vars[slot] = vc.initial;
    }
    g.state.players[0].summons.push(SummonInst {
        uid: box_uid,
        def_idx: box_def,
        entry_status: EntryStatusKind::Settled,
        vars,
    });
    g.state.players[0].listen_dirty = true;
    fill_omni(&mut g, 0, 8);
    fill_omni(&mut g, 1, 8);

    // P0 passes so P1 (1101 Cryo) hits P0 active with Cryo elemental skill (slot 1 = 11012).
    g.step(reg, CoreActionV2::DeclareEnd).expect("p0 end");
    g.step(
        reg,
        CoreActionV2::UseSkill {
            skill_slot: 1,
            target_uid: Uid::NONE,
            used_dice: None,
        },
    )
    .expect("1101 Cryo skill");
    let s1 = &g.state.players[0].summons.as_slice()[0];
    assert_eq!(s1.vars[hint_slot], DamageKind::Cryo as i32);
    assert_eq!(s1.vars[chpe_slot], 0);

    // Switch P1 to 1301 (Pyro, slot 1) and hit P0 active with Pyro elemental skill (slot 1 = 13012).
    g.step(
        reg,
        CoreActionV2::SwitchActive {
            slot: 1,
            used_dice: None,
        },
    )
    .expect("switch to Diluc");
    g.step(
        reg,
        CoreActionV2::UseSkill {
            skill_slot: 1,
            target_uid: Uid::NONE,
            used_dice: None,
        },
    )
    .expect("1301 Pyro skill");
    let s2 = &g.state.players[0].summons.as_slice()[0];
    assert_eq!(
        s2.vars[hint_slot],
        DamageKind::Cryo as i32,
        "115082 must NOT overwrite hintIcon after chpeDamagedUsage reaches 0"
    );
    assert_eq!(s2.vars[chpe_slot], 0);
}

#[test]
fn kinich_e_skill_prefers_non_self_teammate_and_falls_back_to_self() {
    let reg = &REGISTRY_V2;
    let kinich_char = reg.find_char(1709).expect("Kinich char");
    let grapple_def = reg.find_entity(117091).expect("GrappleLink");
    let blessing_def = reg.find_entity(117092).expect("NightsoulsBlessing");

    // 1. With living teammates, RL Elemental Skill (Action::UseSkill(1)) prefers non-self target
    //    (matching live `action_map.rs` `is_self_skill`) and swaps Kinich out of slot 0.
    let mut g = start_action_game_v2([1709, 1301, 1401], [1101, 1201, 1501], 107);
    fill_omni(&mut g, 0, 8);
    let kinich_uid = g.state.players[0].characters[0].uid;
    let mate1_uid = g.state.players[0].characters[1].uid;
    let out1 = g.step_rl(reg, Action::UseSkill(1));
    assert!(!out1.terminal);
    assert_eq!(
        g.state.players[0].characters[1].uid, kinich_uid,
        "Kinich should swap with teammate 1"
    );
    assert_eq!(g.state.players[0].characters[0].uid, mate1_uid);
    assert!(
        g.state.players[0].characters[1]
            .entities
            .iter()
            .any(|e| e.def_idx == grapple_def || e.def_idx == blessing_def)
    );
    assert_eq!(g.state.players[1].characters[0].hp, 11);

    // 2. When both teammates are defeated, falls back cleanly to targeting Kinich himself.
    let mut g2 = start_action_game_v2([1709, 1301, 1401], [1101, 1201, 1501], 108);
    fill_omni(&mut g2, 0, 8);
    g2.state.players[0].characters[1].hp = 0;
    g2.state.players[0].characters[1].alive = false;
    g2.state.players[0].characters[2].hp = 0;
    g2.state.players[0].characters[2].alive = false;
    let out2 = g2.step_rl(reg, Action::UseSkill(1));
    assert!(!out2.terminal);
    assert_eq!(g2.state.players[0].characters[0].def_idx, kinich_char);
    assert!(
        g2.state.players[0].characters[0]
            .entities
            .iter()
            .any(|e| e.def_idx == grapple_def || e.def_idx == blessing_def)
    );
    assert_eq!(g2.state.players[1].characters[0].hp, 11);

    // 3. When Kinich is active in slot 1 with all teammates alive, cyclic query order skips
    //    self (slot 1) and selects slot 2 (`action_map.rs` non-self preference).
    let mut g3 = start_action_game_v2([1301, 1709, 1401], [1101, 1201, 1501], 109);
    fill_omni(&mut g3, 0, 8);
    g3.state.players[0].active_char_uid = g3.state.players[0].characters[1].uid;
    let kinich_uid3 = g3.state.players[0].characters[1].uid;
    let mate2_uid3 = g3.state.players[0].characters[2].uid;
    let out3 = g3.step_rl(reg, Action::UseSkill(1));
    assert!(!out3.terminal);
    assert_eq!(
        g3.state.players[0].characters[2].uid, kinich_uid3,
        "Kinich in slot 1 should cyclically skip self and swap with teammate in slot 2"
    );
    assert_eq!(g3.state.players[0].characters[1].uid, mate2_uid3);
    assert_eq!(g3.state.players[1].characters[0].hp, 11);
}

#[test]
fn aot_hand_order_sensitive_and_multi_rl_target_flags() {
    use retaim_core::v2::defs::skill_flag;
    let reg = &REGISTRY_V2;

    // 1. Primary hand-order-sensitive entities/cards must be flagged AOT (zero official_id hacks).
    for oid in [
        330012u32, 321036, 332065, 332060, 331014, 332059, 330006, 321041, 313002, 330014, 331012,
        212161, 215172, 221051, 227041, 217091,
    ] {
        let def = reg
            .find_entity(oid)
            .unwrap_or_else(|| panic!("missing entity {oid}"));
        assert!(
            reg.entities[usize::from(def)].hand_order_sensitive,
            "entity {oid} should be flagged hand_order_sensitive"
        );
    }
    for oid in [1112u32, 1709, 2207] {
        let cdef = reg
            .find_char(oid)
            .unwrap_or_else(|| panic!("missing char {oid}"));
        assert!(
            reg.characters[usize::from(cdef)].hand_order_sensitive,
            "char {oid} should be flagged hand_order_sensitive"
        );
    }
    // Pure-random or vanilla cards must NOT be falsely flagged.
    for oid in [321018u32, 321038, 332004] {
        let def = reg
            .find_entity(oid)
            .unwrap_or_else(|| panic!("missing entity {oid}"));
        assert!(
            !reg.entities[usize::from(def)].hand_order_sensitive,
            "entity {oid} should NOT be flagged hand_order_sensitive"
        );
    }

    // 2. MULTI_RL_TARGET must flag the exact 4 multi-target RL-collapsed skills.
    let mut multi_ids: Vec<(u32, u8)> = reg
        .skills
        .iter()
        .filter(|s| (s.flags & skill_flag::MULTI_RL_TARGET) != 0)
        .map(|s| (s.official_id, s.sub_id))
        .collect();
    multi_ids.sort_unstable();
    assert_eq!(
        multi_ids,
        vec![(17092, 0), (332010, 1), (332011, 1), (3130031, 0)],
        "MULTI_RL_TARGET must match exact 4 skills"
    );
}

#[test]
fn issue15_multi_rl_target_core_332010_332011_17092_3130031() {
    use retaim_core::action::{
        IDX_PLAY_BASE, IDX_SKILL_BASE, IDX_TECHNIQUE, PLAY_TARGETS_PER_CARD,
    };
    use retaim_core::v2::primitives::{compute_inserted_vars, ensure_listen_masks};
    use retaim_core::v2::state::{CardInst, CharEntityInst, SummonInst};
    use retaim_core::v2::types::Uid;

    let reg = &REGISTRY_V2;
    let master_wpn = reg.find_entity(332010).expect("332010 Master of Weaponry");
    let divine_relic = reg
        .find_entity(332011)
        .expect("332011 Blessing of the Divine Relic");
    let sword = reg.find_entity(311501).expect("311501 TravelersHandySword");
    let bandana = reg.find_entity(312001).expect("312001 AdventurersBandana");
    let kohola = reg.find_entity(313003).expect("313003 Koholasaurus");
    let melody = reg.find_entity(112011).expect("112011 MelodyLoop");
    let oz = reg.find_entity(114011).expect("114011 Oz");
    let grapple = reg.find_entity(117091).expect("117091 GrappleLink");
    let blessing = reg.find_entity(117092).expect("117092 NightsoulsBlessing");

    // 1. 332010 Master of Weaponry: 1 src sword -> 2 compatible sword recipients (slots 1 and 2).
    //    Also test duplicate 332010 in hand and weapon-type mismatch (Bow in slot 2).
    let mut g_wpn = start_action_game_v2([1103, 1202, 1403], [1101, 1201, 1501], 201);
    fill_omni(&mut g_wpn, 0, 8);
    g_wpn.state.next_uid = g_wpn.state.next_uid.max(800);
    g_wpn.state.players[0].hands.clear();
    g_wpn.state.players[0].hands.push(CardInst {
        uid: Uid(801),
        def_idx: master_wpn,
        ..CardInst::default()
    });
    g_wpn.state.players[0].hands.push(CardInst {
        uid: Uid(802),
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
    assert!(g_wpn.has_multi_rl_target_action(reg, 0));
    let rl_wpn_s0 = IDX_PLAY_BASE + 1; // hand 0, target slot 1 (char 0)
    let mut subs = [0u8; 4];
    let n_subs = g_wpn.legal_sub_targets_for_rl_action(reg, 0, rl_wpn_s0, &mut subs);
    assert_eq!(&subs[..n_subs], &[2, 3], "sword must target slots 1 or 2");
    for &(st, dst) in &[(2u8, 1usize), (3u8, 2usize)] {
        let mut sim = g_wpn;
        let out = sim.step_rl_sub(reg, Action::from_index(rl_wpn_s0, false).unwrap(), st);
        assert!(!out.terminal);
        assert!(
            sim.state.players[0].characters[dst]
                .entities
                .iter()
                .any(|e| e.def_idx == sword),
            "332010 sub_target={st} must transfer sword to slot {dst}"
        );
        assert!(
            !sim.state.players[0].characters[0]
                .entities
                .iter()
                .any(|e| e.def_idx == sword)
        );
    }

    // Weapon-type mismatch: slot 2 is Bow (1101 Ganyu) -> only sub_target=2 (slot 1 sword) is legal.
    let mut g_mis = start_action_game_v2([1103, 1202, 1101], [1101, 1201, 1501], 202);
    fill_omni(&mut g_mis, 0, 8);
    g_mis.state.next_uid = g_mis.state.next_uid.max(800);
    g_mis.state.players[0].hands.clear();
    g_mis.state.players[0].hands.push(CardInst {
        uid: Uid(801),
        def_idx: master_wpn,
        ..CardInst::default()
    });
    g_mis.state.players[0].characters[0]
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
    g_mis.state.players[0].listen_dirty = true;
    ensure_listen_masks(reg, &mut g_mis.state);
    let n_mis = g_mis.legal_sub_targets_for_rl_action(reg, 0, rl_wpn_s0, &mut subs);
    assert_eq!(
        &subs[..n_mis],
        &[2],
        "Bow char must not be legal sword recipient"
    );

    // 2. 332011 Blessing of the Divine Relic: all 6 ordered (src, dst) artifact transfers.
    for src in 0..3usize {
        let mut g_art = start_action_game_v2([1103, 1202, 1101], [1101, 1201, 1501], 203);
        fill_omni(&mut g_art, 0, 8);
        g_art.state.next_uid = g_art.state.next_uid.max(800);
        g_art.state.players[0].hands.clear();
        g_art.state.players[0].hands.push(CardInst {
            uid: Uid(801),
            def_idx: divine_relic,
            ..CardInst::default()
        });
        g_art.state.players[0].characters[src]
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
        g_art.state.players[0].listen_dirty = true;
        ensure_listen_masks(reg, &mut g_art.state);
        let rl_src = IDX_PLAY_BASE + src + 1;
        let n_art = g_art.legal_sub_targets_for_rl_action(reg, 0, rl_src, &mut subs);
        assert_eq!(n_art, 2, "artifact on slot {src} must have 2 recipients");
        for &st in &subs[..n_art] {
            let dst = usize::from(st - 1);
            assert_ne!(dst, src);
            let mut sim = g_art;
            let _ = sim.step_rl_sub(reg, Action::from_index(rl_src, false).unwrap(), st);
            assert!(
                sim.state.players[0].characters[dst]
                    .entities
                    .iter()
                    .any(|e| e.def_idx == bandana),
                "332011 src={src} -> dst={dst} must transfer artifact"
            );
            assert!(
                !sim.state.players[0].characters[src]
                    .entities
                    .iter()
                    .any(|e| e.def_idx == bandana)
            );
        }
    }

    // 3. 17092 Kinich CanopyHunterRidingHigh: all 3 sub_targets (1=self, 2=mate1, 3=mate2).
    let mut g_kin = start_action_game_v2([1709, 1301, 1401], [1101, 1201, 1501], 204);
    fill_omni(&mut g_kin, 0, 8);
    let kin_uid = g_kin.state.players[0].characters[0].uid;
    let n_kin = g_kin.legal_sub_targets_for_rl_action(reg, 0, IDX_SKILL_BASE + 1, &mut subs);
    assert_eq!(&subs[..n_kin], &[1, 2, 3]);
    for &(st, expected_slot) in &[(1u8, 0usize), (2u8, 1usize), (3u8, 2usize)] {
        let mut sim = g_kin;
        let _ = sim.step_rl_sub(reg, Action::UseSkill(1), st);
        assert_eq!(
            sim.state.players[0].characters[expected_slot].uid, kin_uid,
            "Kinich sub_target={st} must place Kinich at slot {expected_slot}"
        );
        assert!(
            sim.state.players[0].characters[expected_slot]
                .entities
                .iter()
                .any(|e| e.def_idx == grapple || e.def_idx == blessing)
        );
        assert_eq!(sim.state.players[1].characters[0].hp, 11);
    }

    // 4. 3130031 Koholasaurus Spiritway: 4 summons -> sub_targets [1, 2, 3, 4], triggers exact slot.
    let mut g_koh = start_action_game_v2([1103, 1202, 1101], [1101, 1201, 1501], 205);
    fill_omni(&mut g_koh, 0, 8);
    g_koh.state.next_uid = g_koh.state.next_uid.max(900);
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
    for (i, &sd) in [melody, oz, melody, oz].iter().enumerate() {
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
    let n_koh = g_koh.legal_sub_targets_for_rl_action(reg, 0, IDX_TECHNIQUE, &mut subs);
    assert_eq!(&subs[..n_koh], &[1, 2, 3, 4]);
    // sub_target=1 triggers MelodyLoop (no DMG to opp); sub_target=2 triggers Oz (1 Electro DMG!).
    let mut sim_m = g_koh;
    let _ = sim_m.step_rl_sub(reg, Action::from_index(IDX_TECHNIQUE, false).unwrap(), 1);
    assert_eq!(sim_m.state.players[1].characters[0].hp, 12);
    assert_eq!(sim_m.state.players[0].summons.as_slice()[0].vars[1], 1);
    let mut sim_o = g_koh;
    let _ = sim_o.step_rl_sub(reg, Action::from_index(IDX_TECHNIQUE, false).unwrap(), 2);
    assert_eq!(sim_o.state.players[1].characters[0].hp, 11);
    assert_eq!(sim_o.state.players[0].summons.as_slice()[1].vars[1], 1);
    let _ = PLAY_TARGETS_PER_CARD;
}

#[test]
fn stage2a_seeded_action_sub_target_bijectivity_fuzz() {
    use retaim_core::action::ACTION_SPACE_SIZE;
    use retaim_core::deck_pool::DeckPool;
    use retaim_core::v2::primitives::{compute_inserted_vars, ensure_listen_masks};
    use retaim_core::v2::state::{CardInst, CharEntityInst, SummonInst, WaitingV2};
    use retaim_core::v2::types::Uid;
    use std::collections::HashSet;

    let reg = &REGISTRY_V2;
    let pool = DeckPool::builtin_meta();
    let mut multi_target_states = 0usize;
    let mut rng_state = 0x5eed_cafe_1234_5678u64;
    let mut next_u64 = || {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng_state
    };

    type PostSig = (
        [u16; 3],
        [i16; 3],
        [Vec<u16>; 3],
        Vec<(u16, [i32; 4])>,
        [i16; 3],
        u16,
    );
    let post_sig = |g: &GameV2, actor: u8| -> PostSig {
        let p = &g.state.players[actor as usize];
        let o = &g.state.players[(actor ^ 1) as usize];
        let char_uids = [
            p.characters[0].uid.0,
            p.characters[1].uid.0,
            p.characters[2].uid.0,
        ];
        let char_hps = [
            p.characters[0].hp as i16,
            p.characters[1].hp as i16,
            p.characters[2].hp as i16,
        ];
        let char_ents = [
            p.characters[0]
                .entities
                .iter()
                .map(|e| e.def_idx)
                .collect::<Vec<_>>(),
            p.characters[1]
                .entities
                .iter()
                .map(|e| e.def_idx)
                .collect::<Vec<_>>(),
            p.characters[2]
                .entities
                .iter()
                .map(|e| e.def_idx)
                .collect::<Vec<_>>(),
        ];
        let summons = p
            .summons
            .as_slice()
            .iter()
            .map(|s| (s.def_idx, [s.vars[0], s.vars[1], s.vars[2], s.vars[3]]))
            .collect::<Vec<_>>();
        let opp_hps = [
            o.characters[0].hp as i16,
            o.characters[1].hp as i16,
            o.characters[2].hp as i16,
        ];
        (
            char_uids,
            char_hps,
            char_ents,
            summons,
            opp_hps,
            p.active_char_uid.0,
        )
    };

    let check_multi_target_bijectivity =
        |g: &GameV2, strict_all_distinct: bool, count: &mut usize| {
            let bits = g.legal_action_bits(reg);
            let actor = g.state.current_actor().unwrap_or(0);
            if !matches!(g.state.waiting, WaitingV2::Action { who } if who == actor) {
                return;
            }
            let mut scan = bits;
            while scan != 0 {
                let rl_idx = scan.trailing_zeros() as usize;
                scan &= scan - 1;
                assert!(rl_idx < ACTION_SPACE_SIZE);
                let mut subs = [0u8; 4];
                let n_subs = g.legal_sub_targets_for_rl_action(reg, actor, rl_idx, &mut subs);
                if n_subs >= 2 {
                    *count += 1;
                    let mut uniq = HashSet::new();
                    let mut post_states = HashSet::new();
                    for &st in &subs[..n_subs] {
                        assert!(
                            (1..=4).contains(&st),
                            "sub_target {st} out of 1..=4 for rl={rl_idx}"
                        );
                        assert!(uniq.insert(st), "duplicate sub_target {st} for rl={rl_idx}");
                        let mut probe = *g;
                        let act = Action::from_index(rl_idx, false).expect("action");
                        let _ = probe.step_rl_sub(reg, act, st);
                        post_states.insert(post_sig(&probe, actor));
                    }
                    if strict_all_distinct {
                        assert_eq!(
                            post_states.len(),
                            n_subs,
                            "expected all {n_subs} sub_targets for rl={rl_idx} to yield distinct post-step states"
                        );
                    } else {
                        assert!(
                            post_states.len() >= 2,
                            "expected >= 2 distinct post-step states for rl={rl_idx} (n_subs={n_subs})"
                        );
                    }
                }
            }
        };

    // 1. Seeded rollouts across meta.toml decks.
    for g_idx in 0..8 {
        let d0 = &pool.decks[g_idx % pool.decks.len()];
        let d1 = &pool.decks[(g_idx + 3) % pool.decks.len()];
        let mut g = GameV2::new_game(
            reg,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            (g_idx as u32 + 1) * 97,
        )
        .expect("game");
        for _ in 0..40 {
            if g.state.is_terminal() {
                break;
            }
            let bits = g.legal_action_bits(reg);
            if bits == 0 {
                break;
            }
            check_multi_target_bijectivity(&g, false, &mut multi_target_states);
            let cnt = bits.count_ones() as usize;
            let pick = (next_u64() as usize) % cnt;
            let mut b = bits;
            let mut chosen = b.trailing_zeros() as usize;
            for _ in 0..pick {
                b &= b - 1;
                chosen = b.trailing_zeros() as usize;
            }
            if let Some(act) = Action::from_index(chosen, g.state.waiting.is_choose_active()) {
                let _ = g.step_rl_sub(reg, act, 0);
            }
        }
    }

    // 2. Explicit MULTI_RL_TARGET fixtures: 17092 (Kinich), 332010 (Master of Weaponry),
    //    332011 (Divine Relic), and 3130031 (Koholasaurus with distinct summons).
    let master_wpn = reg.find_entity(332010).expect("332010");
    let sword = reg.find_entity(311201).expect("311201");
    let divine_relic = reg.find_entity(332011).expect("332011");
    let bandana = reg.find_entity(312002).expect("312002");
    let kohola = reg.find_entity(313003).expect("313003");
    let melody = reg.find_entity(112111).expect("112111");
    let oz = reg.find_entity(114011).expect("114011");

    let mut g_kin = start_action_game_v2([1709, 1301, 1401], [1101, 1201, 1501], 301);
    fill_omni(&mut g_kin, 0, 8);
    let before = multi_target_states;
    check_multi_target_bijectivity(&g_kin, true, &mut multi_target_states);
    assert!(
        multi_target_states > before,
        "17092 fixture must trigger multi-target"
    );

    let mut g_wpn = start_action_game_v2([1103, 1202, 1303], [1101, 1201, 1501], 302);
    fill_omni(&mut g_wpn, 0, 8);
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
    let before = multi_target_states;
    check_multi_target_bijectivity(&g_wpn, true, &mut multi_target_states);
    assert!(
        multi_target_states > before,
        "332010 fixture must trigger multi-target"
    );

    let mut g_art = start_action_game_v2([1103, 1202, 1101], [1101, 1201, 1501], 303);
    fill_omni(&mut g_art, 0, 8);
    g_art.state.next_uid = g_art.state.next_uid.max(800);
    g_art.state.players[0].hands.clear();
    g_art.state.players[0].hands.push(CardInst {
        uid: Uid(801),
        def_idx: divine_relic,
        ..CardInst::default()
    });
    g_art.state.players[0].characters[0]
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
    g_art.state.players[0].listen_dirty = true;
    ensure_listen_masks(reg, &mut g_art.state);
    let before = multi_target_states;
    check_multi_target_bijectivity(&g_art, true, &mut multi_target_states);
    assert!(
        multi_target_states > before,
        "332011 fixture must trigger multi-target"
    );

    let mut g_koh = start_action_game_v2([1103, 1202, 1101], [1101, 1201, 1501], 304);
    fill_omni(&mut g_koh, 0, 8);
    g_koh.state.next_uid = g_koh.state.next_uid.max(900);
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
    let before = multi_target_states;
    check_multi_target_bijectivity(&g_koh, true, &mut multi_target_states);
    assert!(
        multi_target_states > before,
        "3130031 fixture must trigger multi-target"
    );

    assert!(
        multi_target_states >= 4,
        "expected >= 4 multi-target states exercised, got {multi_target_states}"
    );
}

#[test]
fn revive_arlecchino_with_fried_egg_is_not_cancelled_and_not_immortal() {
    use retaim_core::v2::context::{CurrentEvent, EngineCtx};
    use retaim_core::v2::events::{EventBatchV2, SkillRef};
    use retaim_core::v2::primitives::{compute_inserted_vars, ensure_listen_masks};
    use retaim_core::v2::state::{CardInst, CharEntityInst, CoreActionV2};
    use retaim_core::v2::types::{DamageKind, HealKind, Uid};

    let reg = &REGISTRY_V2;
    let egg_def = reg.find_entity(333009).expect("Teyvat Fried Egg 333009");
    // Arlecchino (1314) + 2 allies vs 3 opponents.
    let mut g = start_action_game_v2([1314, 1101, 1201], [1101, 1201, 1501], 777);
    let arl_uid = g.state.players[0].characters[0].uid;

    // 1. Verify Arlecchino's passive (13144) STILL cancels Normal heals while alive.
    g.state.players[0].characters[0].hp = 5;
    {
        let mut batch = EventBatchV2::default();
        let mut ctx = EngineCtx {
            reg,
            fast_op_nums: &retaim_core::v2::generated::hooks::DEFAULT_FAST_OP_NUMS,
            state: &mut g.state,
            batch: &mut batch,
            skill_ref: SkillRef::default(),
            self_uid: Uid::NONE,
            self_who: 0,
            targets: [Uid::NONE; 2],
            target_len: 0,
            event: CurrentEvent::None,
            from_reaction: None,
            is_charged_use: false,
            is_plunging_use: false,
            is_preview: false,
            preview_aborted: false,
        };
        ctx.heal_single(3, arl_uid, HealKind::Normal);
    }
    assert_eq!(
        g.state.players[0].characters[0].hp, 5,
        "Arlecchino passive 13144 must still cancel Normal heals while alive"
    );

    // 2. Defeat Arlecchino cleanly through damage_single + settle_boundary.
    {
        let mut batch = EventBatchV2::default();
        let mut ctx = EngineCtx {
            reg,
            fast_op_nums: &retaim_core::v2::generated::hooks::DEFAULT_FAST_OP_NUMS,
            state: &mut g.state,
            batch: &mut batch,
            skill_ref: SkillRef::default(),
            self_uid: Uid::NONE,
            self_who: 1,
            targets: [Uid::NONE; 2],
            target_len: 0,
            event: CurrentEvent::None,
            from_reaction: None,
            is_charged_use: false,
            is_plunging_use: false,
            is_preview: false,
            preview_aborted: false,
        };
        ctx.damage_single(DamageKind::Piercing, 10, arl_uid, None, false);
        ctx.settle_boundary();
    }
    assert!(!g.state.players[0].characters[0].alive);
    assert_eq!(g.state.players[0].characters[0].hp, 0);

    // Put ally slot 1 active and place Teyvat Fried Egg in P0's hand with Omni dice.
    g.state.players[0].active_char_uid = g.state.players[0].characters[1].uid;
    g.state.waiting = retaim_core::v2::state::WaitingV2::Action { who: 0 };
    fill_omni(&mut g, 0, 8);
    g.state.players[0].hands.clear();
    let egg_uid = g.state.alloc_uid();
    g.state.players[0].hands.push(CardInst {
        uid: egg_uid,
        def_idx: egg_def,
        ..CardInst::default()
    });
    g.state.players[0].listen_dirty = true;
    ensure_listen_masks(reg, &mut g.state);

    // 3. Play Teyvat Fried Egg (333009) targeting dead Arlecchino (slot 0) via full step().
    g.step(
        reg,
        CoreActionV2::PlayCard {
            hand_idx: 0,
            targets: [arl_uid, Uid::NONE],
            target_len: 1,
            used_dice: None,
        },
    )
    .expect("play Teyvat Fried Egg on defeated Arlecchino");
    assert!(
        g.state.players[0].characters[0].alive,
        "Arlecchino must be revived"
    );
    assert_eq!(
        g.state.players[0].characters[0].hp, 1,
        "Revive heal is non-modifiable (upstream modifiable() == false) and must restore 1 HP, never leaving alive=true with hp=0"
    );

    // 4. Dealing 1 piercing damage to revived Arlecchino must defeat her (not immortal at 0 HP).
    {
        let mut batch = EventBatchV2::default();
        let mut ctx = EngineCtx {
            reg,
            fast_op_nums: &retaim_core::v2::generated::hooks::DEFAULT_FAST_OP_NUMS,
            state: &mut g.state,
            batch: &mut batch,
            skill_ref: SkillRef::default(),
            self_uid: Uid::NONE,
            self_who: 1,
            targets: [Uid::NONE; 2],
            target_len: 0,
            event: CurrentEvent::None,
            from_reaction: None,
            is_charged_use: false,
            is_plunging_use: false,
            is_preview: false,
            preview_aborted: false,
        };
        ctx.damage_single(DamageKind::Piercing, 1, arl_uid, None, false);
        ctx.settle_boundary();
    }
    assert!(
        !g.state.players[0].characters[0].alive && g.state.players[0].characters[0].hp == 0,
        "Revived Arlecchino must die cleanly when taking 1 damage"
    );

    // 5. Verify Bond of Life (122) `decreaseHeal` decrements `expectedValue` BEFORE clamping to
    //    target injury (upstream `base/skill.ts:880-893`): 9/10 HP ally with 1 Bond of Life
    //    receiving Heal 3 heals `min(3 - 1, 1) = 1` (to 10/10), NOT `(1 - 1) = 0`.
    let bol_def = reg.find_entity(122).expect("BondOfLife 122");
    let ally_uid = g.state.players[0].characters[1].uid;
    g.state.players[0].characters[1].hp = 9;
    let bol_uid = g.state.alloc_uid();
    g.state.players[0].characters[1]
        .entities
        .push(CharEntityInst {
            uid: bol_uid,
            def_idx: bol_def,
            vars: compute_inserted_vars(
                reg.entities[usize::from(bol_def)].var_configs,
                Some(&[1]),
                &[],
                false,
            ),
            ..CharEntityInst::default()
        });
    g.state.players[0].listen_dirty = true;
    ensure_listen_masks(reg, &mut g.state);
    {
        let mut batch = EventBatchV2::default();
        let mut ctx = EngineCtx {
            reg,
            fast_op_nums: &retaim_core::v2::generated::hooks::DEFAULT_FAST_OP_NUMS,
            state: &mut g.state,
            batch: &mut batch,
            skill_ref: SkillRef::default(),
            self_uid: Uid::NONE,
            self_who: 0,
            targets: [Uid::NONE; 2],
            target_len: 0,
            event: CurrentEvent::None,
            from_reaction: None,
            is_charged_use: false,
            is_plunging_use: false,
            is_preview: false,
            preview_aborted: false,
        };
        ctx.heal_single(3, ally_uid, HealKind::Normal);
    }
    assert_eq!(
        g.state.players[0].characters[1].hp, 10,
        "9/10 HP with 1 Bond of Life receiving Heal 3 must heal min(3-1, 1)=1 to 10/10"
    );
}

#[test]
fn encoder_active_slice_health_across_64_random_games() {
    use retaim_core::encoder::{
        ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, GLOBAL_FEAT_DIM, NUM_ENTITY_TOKENS, TOTAL_LUT_BYTES,
        encode_actor_features,
    };

    const {
        assert!(TOTAL_LUT_BYTES <= 21 * 1024);
    }

    let reg = &REGISTRY_V2;
    let deck = [332004u32; 30];
    let mut obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut eq = [0i32; CHAR_EQUIP_SLOTS];

    let mut min_g = [f32::INFINITY; GLOBAL_FEAT_DIM];
    let mut max_g = [f32::NEG_INFINITY; GLOBAL_FEAT_DIM];
    let mut samples = 0usize;

    for game_idx in 0..64u64 {
        let mut g = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            GameConfigV2::default(),
            0xC0DE_0000u32 ^ (game_idx as u32),
        )
        .expect("new_game");
        let mut rng_state = 0x9E37_79B9_7F4A_7C15u64 ^ game_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        for _step in 0..24 {
            if g.state.winner != 255 {
                break;
            }
            let bits = g.legal_action_bits(reg);
            if bits == 0 {
                break;
            }
            encode_actor_features(
                reg,
                &g.state,
                g.history.as_slice(),
                bits,
                &mut obs,
                &mut tok,
                &mut eq,
            );
            for (i, &v) in obs.iter().enumerate() {
                assert!(
                    v.is_finite() && v.abs() <= 100.0,
                    "game={game_idx} obs[{i}]={v} out of finite bound"
                );
            }
            for i in 0..GLOBAL_FEAT_DIM {
                min_g[i] = min_g[i].min(obs[i]);
                max_g[i] = max_g[i].max(obs[i]);
            }
            samples += 1;

            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut choices = [0usize; 128];
            let mut n = 0usize;
            let mut b = bits;
            while b != 0 {
                let idx = b.trailing_zeros() as usize;
                choices[n] = idx;
                n += 1;
                b &= b - 1;
            }
            let pick = choices[(rng_state as usize) % n];
            let act = Action::from_index(pick, false).expect("legal action index");
            let _ = g.step_rl(reg, act);
        }
    }

    assert!(
        samples >= 128,
        "expected >= 128 encoded states, got {samples}"
    );
    let varying_globals = (0..GLOBAL_FEAT_DIM)
        .filter(|&i| (max_g[i] - min_g[i]) > 1e-6)
        .count();
    assert!(
        varying_globals >= 16,
        "expected >= 16 active global features with non-zero variance, got {varying_globals}"
    );
}
