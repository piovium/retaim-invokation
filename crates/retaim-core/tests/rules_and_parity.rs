// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Comprehensive core rules, elemental reactions, combat pipeline, action-mask parity,
// and official `genius-invokation` registry parity tests.

use retaim_core::action::{ACTION_SPACE_SIZE, Action, ActionBuf};
use retaim_core::card_def::{CardTargetKind, EffectOp, TriggerKind};
use retaim_core::cards::{
    CORE_REGISTRY, DECK_ELECTRO_CHARGED, DECK_PYRO_VAPE, DeckSpec, META_DECKS,
    STATUS_CATALYZE_FIELD, STATUS_CRYSTALLIZE_SHIELD, STATUS_DENDRO_CORE, STATUS_FROZEN,
    SUMMON_BURNING_FLAME,
};
use retaim_core::dice::{DiceCost, DicePool, MAX_DICE};
use retaim_core::engine::{legal_action_mask, legal_actions, new_game, step};
use retaim_core::reaction::{reaction_bonus_damage, resolve_reaction};
use retaim_core::rng::MinStdRng;
use retaim_core::state::{GameConfig, GameState, HandCard, MAX_HANDS, MAX_SUPPORTS, WaitingFor};
use retaim_core::types::{
    Aura, DamageType, DiceType, EquipmentSlot, LunarFlags, Reaction, SkillType,
};

/// Advance a newly created game past InitHands, InitActive, and Reroll into Round 1 Action phase.
fn setup_action_phase(d0: &DeckSpec, d1: &DeckSpec, seed: u32, always_omni: bool) -> GameState {
    let cfg = GameConfig {
        always_omni,
        ..GameConfig::default()
    };
    let mut state = new_game(CORE_REGISTRY, d0, d1, seed, cfg);
    while !matches!(state.waiting, WaitingFor::Action { .. }) {
        match state.waiting {
            WaitingFor::InitHands { .. } => {
                step(CORE_REGISTRY, &mut state, Action::SwitchHands(0));
            }
            WaitingFor::InitActive { .. } => {
                step(CORE_REGISTRY, &mut state, Action::ChooseActive(0));
            }
            WaitingFor::Reroll { .. } => {
                step(CORE_REGISTRY, &mut state, Action::RerollPreset(0));
            }
            other => panic!("unexpected waiting state during setup: {other:?}"),
        }
    }
    state
}

fn give_omni(state: &mut GameState, who: usize, count: u8) {
    state.players[who].dice = DicePool::empty();
    state.players[who].dice.add(DiceType::Omni, count);
}

fn set_hand_single(state: &mut GameState, who: usize, official_id: u32) {
    let idx = CORE_REGISTRY
        .find_card_idx(official_id)
        .unwrap_or_else(|| panic!("missing card {official_id}"));
    state.players[who].hands.clear();
    state.players[who].hands.push(HandCard {
        def_idx: idx,
        cost_delta: 0,
        conductive: 0,
    });
}

// ============================================================================
// 1. RNG & SWAR DicePool / Cost Parity
// ============================================================================

#[test]
fn rng_matches_official_minstd_exact_sequence() {
    let mut rng = MinStdRng::new(1);
    assert_eq!(rng.next_u32(), 48_271);
    assert_eq!(rng.next_u32(), 182_605_794);
    assert_eq!(rng.next_u32(), 1_291_394_886);
    assert_eq!(rng.next_u32(), 1_914_720_637);
}

#[test]
fn swar_dice_pool_add_remove_subtract_and_cap() {
    let mut pool = DicePool::empty();
    pool.add(DiceType::Pyro, 5);
    pool.add(DiceType::Hydro, 4);
    pool.add(DiceType::Omni, 3);
    assert_eq!(pool.total(), 12);
    assert_eq!(pool.count(DiceType::Pyro), 5);
    assert_eq!(pool.count(DiceType::Hydro), 4);
    assert_eq!(pool.omni(), 3);

    // Adding beyond MAX_DICE (16) clamps cleanly
    pool.add(DiceType::Cryo, 10);
    assert_eq!(pool.total(), MAX_DICE);
    assert_eq!(pool.count(DiceType::Cryo), 4);

    // Single-instruction SWAR subtract_pool
    let mut used = DicePool::empty();
    used.add(DiceType::Pyro, 2);
    used.add(DiceType::Omni, 1);
    used.add(DiceType::Cryo, 4);
    pool.subtract_pool(used);
    assert_eq!(pool.total(), 9);
    assert_eq!(pool.count(DiceType::Pyro), 3);
    assert_eq!(pool.count(DiceType::Hydro), 4);
    assert_eq!(pool.count(DiceType::Cryo), 0);
    assert_eq!(pool.omni(), 2);

    // Cannot remove more than owned
    assert!(!pool.remove(DiceType::Pyro, 4));
    assert_eq!(pool.count(DiceType::Pyro), 3);
    assert_eq!(pool.total(), 9);
}

#[test]
fn dice_cost_fast_and_aligned_paths_and_reroll_preserves_omni() {
    let mut pool = DicePool::empty();
    pool.add(DiceType::Pyro, 2);
    pool.add(DiceType::Cryo, 1);
    pool.add(DiceType::Omni, 1);

    // Fast path (aligned == 0): 3 Pyro satisfied by 2 Pyro + 1 Omni
    let cost_3_pyro = DiceCost {
        elem_type: DiceType::Pyro,
        elem_count: 3,
        ..DiceCost::default()
    };
    assert!(pool.can_pay(cost_3_pyro, 0, false));

    // Energy requirement enforced
    let cost_burst = DiceCost {
        elem_type: DiceType::Pyro,
        elem_count: 3,
        energy: 2,
        ..DiceCost::default()
    };
    assert!(!pool.can_pay(cost_burst, 1, false));
    assert!(pool.can_pay(cost_burst, 2, false));

    // Legend requirement enforced
    let cost_legend = DiceCost {
        legend: 1,
        ..DiceCost::default()
    };
    assert!(pool.can_pay(cost_legend, 0, false));
    assert!(!pool.can_pay(cost_legend, 0, true));

    // Aligned path (aligned > 0): 3 Aligned satisfied by 2 Pyro + 1 Omni
    let cost_3_aligned = DiceCost {
        aligned: 3,
        ..DiceCost::default()
    };
    assert!(pool.can_pay(cost_3_aligned, 0, false));
    let cost_4_aligned = DiceCost {
        aligned: 4,
        ..DiceCost::default()
    };
    assert!(!pool.can_pay(cost_4_aligned, 0, false));

    // Reroll preserves Omni and total count
    let mut reroll_pool = DicePool::empty();
    reroll_pool.add(DiceType::Omni, 3);
    reroll_pool.add(DiceType::Geo, 5);
    let mut rng = MinStdRng::new(42);
    reroll_pool.reroll_unkept(0, &mut rng, false);
    assert_eq!(reroll_pool.total(), 8);
    assert!(reroll_pool.omni() >= 3);
}

// ============================================================================
// 2. All 17 Elemental Reactions + 3 Lunar Overrides + CryoDendro Coexistence
// ============================================================================

#[test]
fn all_reactions_and_lunar_and_cryo_dendro_table_parity() {
    let none = LunarFlags::default();

    // Basic applications on Aura::None
    assert_eq!(
        resolve_reaction(Aura::None, DamageType::Pyro, none),
        (Aura::Pyro, None)
    );
    assert_eq!(
        resolve_reaction(Aura::None, DamageType::Anemo, none),
        (Aura::None, None)
    );
    assert_eq!(
        resolve_reaction(Aura::None, DamageType::Geo, none),
        (Aura::None, None)
    );
    assert_eq!(
        resolve_reaction(Aura::None, DamageType::Physical, none),
        (Aura::None, None)
    );
    assert_eq!(
        resolve_reaction(Aura::None, DamageType::Piercing, none),
        (Aura::None, None)
    );

    // Core 17 reactions + bonus damage values
    let cases = [
        (Aura::Cryo, DamageType::Pyro, Reaction::Melt, 2),
        (Aura::Pyro, DamageType::Cryo, Reaction::Melt, 2),
        (Aura::Hydro, DamageType::Pyro, Reaction::Vaporize, 2),
        (Aura::Pyro, DamageType::Hydro, Reaction::Vaporize, 2),
        (Aura::Electro, DamageType::Pyro, Reaction::Overloaded, 2),
        (Aura::Pyro, DamageType::Electro, Reaction::Overloaded, 2),
        (Aura::Cryo, DamageType::Electro, Reaction::Superconduct, 1),
        (Aura::Electro, DamageType::Cryo, Reaction::Superconduct, 1),
        (
            Aura::Hydro,
            DamageType::Electro,
            Reaction::ElectroCharged,
            1,
        ),
        (
            Aura::Electro,
            DamageType::Hydro,
            Reaction::ElectroCharged,
            1,
        ),
        (Aura::Cryo, DamageType::Hydro, Reaction::Frozen, 1),
        (Aura::Hydro, DamageType::Cryo, Reaction::Frozen, 1),
        (Aura::Cryo, DamageType::Anemo, Reaction::SwirlCryo, 0),
        (Aura::Hydro, DamageType::Anemo, Reaction::SwirlHydro, 0),
        (Aura::Pyro, DamageType::Anemo, Reaction::SwirlPyro, 0),
        (Aura::Electro, DamageType::Anemo, Reaction::SwirlElectro, 0),
        (Aura::Cryo, DamageType::Geo, Reaction::CrystallizeCryo, 1),
        (Aura::Hydro, DamageType::Geo, Reaction::CrystallizeHydro, 1),
        (Aura::Pyro, DamageType::Geo, Reaction::CrystallizePyro, 1),
        (
            Aura::Electro,
            DamageType::Geo,
            Reaction::CrystallizeElectro,
            1,
        ),
        (Aura::Pyro, DamageType::Dendro, Reaction::Burning, 1),
        (Aura::Dendro, DamageType::Pyro, Reaction::Burning, 1),
        (Aura::Hydro, DamageType::Dendro, Reaction::Bloom, 1),
        (Aura::Dendro, DamageType::Hydro, Reaction::Bloom, 1),
        (Aura::Electro, DamageType::Dendro, Reaction::Quicken, 1),
        (Aura::Dendro, DamageType::Electro, Reaction::Quicken, 1),
    ];
    for (aura, dmg, expected_r, expected_bonus) in cases {
        let (rem, got) = resolve_reaction(aura, dmg, none);
        assert_eq!(rem, Aura::None, "reaction {expected_r:?} should clear aura");
        assert_eq!(got, Some(expected_r));
        assert_eq!(reaction_bonus_damage(expected_r), expected_bonus);
    }

    // Coexisting CryoDendro (0x71): Cryo + Dendro coexists; Pyro consumes Cryo for Melt and keeps Dendro
    assert_eq!(
        resolve_reaction(Aura::Cryo, DamageType::Dendro, none),
        (Aura::CryoDendro, None)
    );
    assert_eq!(
        resolve_reaction(Aura::Dendro, DamageType::Cryo, none),
        (Aura::CryoDendro, None)
    );
    assert_eq!(
        resolve_reaction(Aura::CryoDendro, DamageType::Pyro, none),
        (Aura::Dendro, Some(Reaction::Melt))
    );
    assert_eq!(
        resolve_reaction(Aura::CryoDendro, DamageType::Hydro, none),
        (Aura::Dendro, Some(Reaction::Frozen))
    );

    // 3 Lunar reaction overrides
    assert_eq!(
        resolve_reaction(
            Aura::Hydro,
            DamageType::Electro,
            LunarFlags(LunarFlags::ELECTRO_CHARGED)
        ),
        (Aura::None, Some(Reaction::LunarElectroCharged))
    );
    assert_eq!(
        resolve_reaction(
            Aura::Dendro,
            DamageType::Hydro,
            LunarFlags(LunarFlags::BLOOM)
        ),
        (Aura::None, Some(Reaction::LunarBloom))
    );
    assert_eq!(
        resolve_reaction(
            Aura::Hydro,
            DamageType::Geo,
            LunarFlags(LunarFlags::CRYSTALLIZE_HYDRO)
        ),
        (Aura::None, Some(Reaction::LunarCrystallizeHydro))
    );
}

// ============================================================================
// 3. Live Engine Combat & Reaction Execution Tests
// ============================================================================

#[test]
fn engine_vaporize_overloaded_and_frozen_disable_skill() {
    // Deck 0: Diluc(Pyro), Xingqiu(Hydro), Bennett(Pyro)
    // Deck 1: Fischl(Electro), Keqing(Electro), Mona(Hydro)
    let mut state = setup_action_phase(&DECK_PYRO_VAPE, &DECK_ELECTRO_CHARGED, 7, true);
    give_omni(&mut state, 0, 12);
    give_omni(&mut state, 1, 12);

    // 1. Vaporize: apply Hydro aura to Fischl, then Diluc Elemental Skill (3 Pyro + 2 Vape = 5 dmg)
    state.players[1].characters[0].aura = Aura::Hydro;
    let hp_before = state.players[1].characters[0].hp;
    step(CORE_REGISTRY, &mut state, Action::UseSkill(1));
    assert_eq!(state.players[1].characters[0].hp, hp_before - 5);
    assert_eq!(state.players[1].characters[0].aura, Aura::None);
    assert_eq!(state.waiting, WaitingFor::Action { who: 1 });

    // 2. Overloaded: P1 uses Fischl Elemental Skill (1 Electro) on Diluc -> applies Electro aura
    step(CORE_REGISTRY, &mut state, Action::UseSkill(1));
    assert_eq!(state.players[0].characters[0].aura, Aura::Electro);

    // Put Electro aura on P1 active (Fischl, idx 0) and hit with Diluc Elemental Skill -> Overloaded (+2 dmg & forced switch!)
    state.players[1].characters[0].hp = 10;
    state.players[1].characters[0].aura = Aura::Electro;
    state.players[1].active_idx = 0;
    step(CORE_REGISTRY, &mut state, Action::UseSkill(1));
    assert_eq!(state.players[1].characters[0].hp, 5); // 3 base + 2 overloaded
    assert_eq!(
        state.players[1].active_idx, 1,
        "Overloaded must force-switch defender to next alive character"
    );

    // 3. Frozen: Cryo aura + Hydro damage freezes defender and disables all skills until round end
    let mut fstate = setup_action_phase(&DECK_PYRO_VAPE, &DECK_ELECTRO_CHARGED, 11, true);
    give_omni(&mut fstate, 0, 12);
    give_omni(&mut fstate, 1, 12);
    fstate.players[0].active_idx = 1; // Xingqiu (Hydro)
    fstate.players[1].characters[0].aura = Aura::Cryo;
    let fhp = fstate.players[1].characters[0].hp;
    step(CORE_REGISTRY, &mut fstate, Action::UseSkill(1));
    assert_eq!(fstate.players[1].characters[0].hp, fhp - 3);
    assert!(
        fstate.players[1].characters[0]
            .statuses
            .iter()
            .any(|s| CORE_REGISTRY.statuses[s.def_idx as usize].official_id == STATUS_FROZEN),
        "Frozen status must be applied to defender"
    );
    let mut mask = [false; ACTION_SPACE_SIZE];
    legal_action_mask(CORE_REGISTRY, &fstate, &mut mask);
    assert!(
        !mask[3] && !mask[4] && !mask[5] && !mask[6],
        "Frozen active character must have all skill slots masked illegal"
    );
}

#[test]
fn engine_superconduct_swirl_crystallize_burning_bloom_quicken() {
    // Electro-Charged piercing to standby
    let mut state = setup_action_phase(&DECK_ELECTRO_CHARGED, &DECK_PYRO_VAPE, 21, true);
    give_omni(&mut state, 0, 12);
    state.players[1].characters[0].aura = Aura::Hydro;
    let hp0 = state.players[1].characters[0].hp;
    let hp1 = state.players[1].characters[1].hp;
    let hp2 = state.players[1].characters[2].hp;
    step(CORE_REGISTRY, &mut state, Action::UseSkill(1));
    assert_eq!(state.players[1].characters[0].hp, hp0 - 2);
    assert_eq!(state.players[1].characters[1].hp, hp1 - 1);
    assert_eq!(state.players[1].characters[2].hp, hp2 - 1);

    // Swirl (Sucrose deck idx 5): Anemo on Pyro active -> 1 Pyro to standby + secondary Vaporize on Hydro standby!
    let mut sw = setup_action_phase(&META_DECKS[5], &DECK_PYRO_VAPE, 22, true);
    give_omni(&mut sw, 0, 12);
    sw.players[1].characters[0].aura = Aura::Pyro;
    sw.players[1].characters[1].aura = Aura::Hydro;
    let s0 = sw.players[1].characters[0].hp;
    let s1 = sw.players[1].characters[1].hp;
    let s2 = sw.players[1].characters[2].hp;
    step(CORE_REGISTRY, &mut sw, Action::UseSkill(0));
    assert_eq!(sw.players[1].characters[0].hp, s0 - 1);
    assert_eq!(sw.players[1].characters[1].hp, s1 - 3);
    assert_eq!(sw.players[1].characters[1].aura, Aura::None);
    assert_eq!(sw.players[1].characters[2].hp, s2 - 1);
    assert_eq!(sw.players[1].characters[2].aura, Aura::Pyro);

    // Crystallize (Zhongli deck idx 2): Geo on Hydro -> +1 dmg + CrystallizeShield combat status
    let mut cr = setup_action_phase(&META_DECKS[2], &DECK_PYRO_VAPE, 23, true);
    give_omni(&mut cr, 0, 12);
    cr.players[1].characters[0].aura = Aura::Hydro;
    step(CORE_REGISTRY, &mut cr, Action::UseSkill(1));
    assert!(
        cr.players[0].combat_statuses.iter().any(|s| {
            CORE_REGISTRY.statuses[s.def_idx as usize].official_id == STATUS_CRYSTALLIZE_SHIELD
        }),
        "Crystallize must grant CrystallizeShield combat status"
    );

    // Burning (Collei deck idx 4): Dendro on Pyro -> BurningFlame summon
    let mut dm = setup_action_phase(&META_DECKS[4], &DECK_PYRO_VAPE, 24, true);
    give_omni(&mut dm, 0, 12);
    dm.players[1].characters[0].aura = Aura::Pyro;
    step(CORE_REGISTRY, &mut dm, Action::UseSkill(1));
    assert!(
        dm.players[0]
            .summons
            .iter()
            .any(|s| CORE_REGISTRY.summons[s.def_idx as usize].official_id == SUMMON_BURNING_FLAME),
        "Burning must summon BurningFlame"
    );

    // Bloom -> DendroCore
    let mut bl = setup_action_phase(&META_DECKS[4], &DECK_PYRO_VAPE, 25, true);
    give_omni(&mut bl, 0, 12);
    bl.players[1].characters[0].aura = Aura::Hydro;
    step(CORE_REGISTRY, &mut bl, Action::UseSkill(1));
    assert!(
        bl.players[0]
            .combat_statuses
            .iter()
            .any(|s| CORE_REGISTRY.statuses[s.def_idx as usize].official_id == STATUS_DENDRO_CORE),
        "Bloom must grant DendroCore combat status"
    );

    // Quicken -> CatalyzingField
    let mut qk = setup_action_phase(&META_DECKS[4], &DECK_PYRO_VAPE, 26, true);
    give_omni(&mut qk, 0, 12);
    qk.players[1].characters[0].aura = Aura::Electro;
    step(CORE_REGISTRY, &mut qk, Action::UseSkill(1));
    assert!(
        qk.players[0].combat_statuses.iter().any(|s| {
            CORE_REGISTRY.statuses[s.def_idx as usize].official_id == STATUS_CATALYZE_FIELD
        }),
        "Quicken must grant CatalyzingField combat status"
    );
}

#[test]
fn food_satiated_limit_and_healing_and_lotus_flower_crisp() {
    let mut state = setup_action_phase(&DECK_PYRO_VAPE, &DECK_ELECTRO_CHARGED, 31, true);
    give_omni(&mut state, 0, 12);
    give_omni(&mut state, 1, 12);

    // GI v6.1.0+ (`foodOmitInjuredOnly = true`): Mondstadt Hash Brown (333006) can target any alive non-satiated ally
    set_hand_single(&mut state, 0, 333006);
    let mut mask = [false; ACTION_SPACE_SIZE];
    legal_action_mask(CORE_REGISTRY, &state, &mut mask);
    assert!(
        mask[8] && mask[9] && mask[10],
        "Healing food targets all alive non-satiated characters under v6.1.0+ rules"
    );

    // Injure Diluc (slot 0) to 7 HP and verify heal + satiated limit
    state.players[0].characters[0].hp = 7;

    step(
        CORE_REGISTRY,
        &mut state,
        Action::PlayCard {
            hand_idx: 0,
            target_slot: 1,
        },
    );
    assert_eq!(state.players[0].characters[0].hp, 9);
    assert!(state.players[0].characters[0].satiated);
    assert_eq!(state.waiting, WaitingFor::Action { who: 0 });

    // Satiated char 0 cannot eat Lotus Flower Crisp (333003) this round, but char 1 can
    set_hand_single(&mut state, 0, 333003);
    legal_action_mask(CORE_REGISTRY, &state, &mut mask);
    assert!(
        !mask[8],
        "Satiated char 0 cannot eat another food this round"
    );
    assert!(mask[9], "Non-satiated char 1 can eat LotusFlowerCrisp");

    step(
        CORE_REGISTRY,
        &mut state,
        Action::PlayCard {
            hand_idx: 0,
            target_slot: 2,
        },
    );
    step(CORE_REGISTRY, &mut state, Action::SwitchActive(1));
    assert_eq!(state.waiting, WaitingFor::Action { who: 1 });
    let xq_hp = state.players[0].characters[1].hp;
    // Fischl Normal Attack deals 2 Physical -> reduced by 3 to 0
    step(CORE_REGISTRY, &mut state, Action::UseSkill(0));
    assert_eq!(
        state.players[0].characters[1].hp, xq_hp,
        "LotusFlowerCrisp must reduce 2 dmg to 0"
    );
}

#[test]
fn mona_fast_switch_and_katheryne_and_changing_shifts() {
    // Mona passive: first switch from Mona is Fast Action; second switch in same round is Combat Action
    let mut state = setup_action_phase(&DECK_ELECTRO_CHARGED, &DECK_PYRO_VAPE, 41, true);
    give_omni(&mut state, 0, 12);
    state.players[0].active_idx = 2; // Mona is active
    step(CORE_REGISTRY, &mut state, Action::SwitchActive(0));
    assert_eq!(
        state.waiting,
        WaitingFor::Action { who: 0 },
        "Mona's first switch per round must be a Fast Action"
    );
    assert!(state.players[0].mona_passive_used);

    // Switch back to Mona -> Combat Action (passes turn to P1)
    step(CORE_REGISTRY, &mut state, Action::SwitchActive(2));
    assert_eq!(state.waiting, WaitingFor::Action { who: 1 });

    // Changing Shifts (332002) reduces next switch cost from 1 to 0
    let mut cs = setup_action_phase(&DECK_PYRO_VAPE, &DECK_ELECTRO_CHARGED, 42, true);
    give_omni(&mut cs, 0, 0);
    set_hand_single(&mut cs, 0, 332002);
    step(
        CORE_REGISTRY,
        &mut cs,
        Action::PlayCard {
            hand_idx: 0,
            target_slot: 0,
        },
    );
    assert_eq!(cs.players[0].dice.total(), 0);
    let mut mask = [false; ACTION_SPACE_SIZE];
    legal_action_mask(CORE_REGISTRY, &cs, &mut mask);
    assert!(
        mask[1] && mask[2],
        "Changing Shifts must allow 0-dice switch"
    );
    step(CORE_REGISTRY, &mut cs, Action::SwitchActive(1));
    assert_eq!(cs.players[0].active_idx, 1);

    // Katheryne (322002) makes first switch per round a Fast Action
    let mut kt = setup_action_phase(&DECK_PYRO_VAPE, &DECK_ELECTRO_CHARGED, 43, true);
    give_omni(&mut kt, 0, 5);
    set_hand_single(&mut kt, 0, 322002);
    step(
        CORE_REGISTRY,
        &mut kt,
        Action::PlayCard {
            hand_idx: 0,
            target_slot: 0,
        },
    );
    assert_eq!(kt.players[0].supports.len(), 1);
    step(CORE_REGISTRY, &mut kt, Action::SwitchActive(1));
    assert_eq!(
        kt.waiting,
        WaitingFor::Action { who: 0 },
        "Katheryne must convert first switch per round into a Fast Action"
    );
}

#[test]
fn equipment_weapon_tag_enforcement_and_combat_talent_execution() {
    let mut state = setup_action_phase(&DECK_PYRO_VAPE, &DECK_ELECTRO_CHARGED, 51, true);
    give_omni(&mut state, 0, 12);

    // Wolf's Gravestone (311303, Claymore): only Diluc (slot 0) can equip it, not Xingqiu or Bennett
    set_hand_single(&mut state, 0, 311303);
    let mut mask = [false; ACTION_SPACE_SIZE];
    legal_action_mask(CORE_REGISTRY, &state, &mut mask);
    assert!(
        mask[8],
        "Diluc (Claymore) must be able to equip Wolf's Gravestone"
    );
    assert!(
        !mask[9] && !mask[10],
        "Sword characters must NOT equip Claymore"
    );

    step(
        CORE_REGISTRY,
        &mut state,
        Action::PlayCard {
            hand_idx: 0,
            target_slot: 1,
        },
    );
    assert_ne!(state.players[0].characters[0].weapon_idx, u16::MAX);
    assert_eq!(state.waiting, WaitingFor::Action { who: 0 }); // weapon equip is fast

    // Flowing Flame (213011, Diluc Combat-Action Talent): equips on active Diluc, triggers Searing Onslaught, passes turn
    set_hand_single(&mut state, 0, 213011);
    let opp_hp = state.players[1].characters[0].hp;
    step(
        CORE_REGISTRY,
        &mut state,
        Action::PlayCard {
            hand_idx: 0,
            target_slot: 1,
        },
    );
    assert_ne!(state.players[0].characters[0].talent_idx, u16::MAX);
    assert!(
        state.players[1].characters[0].hp < opp_hp,
        "Combat-action talent FlowingFlame must immediately deal skill damage"
    );
    assert_eq!(
        state.waiting,
        WaitingFor::Action { who: 1 },
        "Combat-action talent must pass turn to opponent"
    );
}

#[test]
fn elemental_tuning_declare_end_priority_and_ko_win_condition() {
    let mut state = setup_action_phase(&DECK_PYRO_VAPE, &DECK_ELECTRO_CHARGED, 61, false);
    state.players[0].dice = DicePool::empty();
    state.players[0].dice.add(DiceType::Cryo, 1);
    set_hand_single(&mut state, 0, 332004);

    // Elemental tuning converts Cryo -> Pyro (Diluc's element) and discards card 0 (Fast Action)
    step(
        CORE_REGISTRY,
        &mut state,
        Action::ElementalTuning {
            hand_idx: 0,
            burn_die: DiceType::Unspecified,
        },
    );
    assert_eq!(state.players[0].hands.len(), 0);
    assert_eq!(state.players[0].dice.count(DiceType::Cryo), 0);
    assert_eq!(state.players[0].dice.count(DiceType::Pyro), 1);
    assert_eq!(state.waiting, WaitingFor::Action { who: 0 });

    // P0 declares end first -> P1 gets to act, then P1 declares end -> Round 2 starts with P0 first
    step(CORE_REGISTRY, &mut state, Action::DeclareEnd);
    assert!(state.players[0].declared_end);
    assert_eq!(state.first_end_player, 0);
    assert_eq!(state.waiting, WaitingFor::Action { who: 1 });
    step(CORE_REGISTRY, &mut state, Action::DeclareEnd);
    assert_eq!(state.round, 2);
    assert_eq!(
        state.waiting,
        WaitingFor::Reroll {
            who: 0,
            remaining: 1
        }
    );

    // KO victory test: leave P1 with only active char at 2 HP, Diluc kills -> GameOver winner = 0
    let mut ko = setup_action_phase(&DECK_PYRO_VAPE, &DECK_ELECTRO_CHARGED, 62, true);
    give_omni(&mut ko, 0, 10);
    ko.players[1].characters[0].hp = 2;
    ko.players[1].characters[1].hp = 0;
    ko.players[1].characters[1].alive = false;
    ko.players[1].characters[2].hp = 0;
    ko.players[1].characters[2].alive = false;
    step(CORE_REGISTRY, &mut ko, Action::UseSkill(1));
    assert!(ko.is_terminal());
    assert_eq!(ko.winner, 0);
}

#[test]
fn hand_cap_and_support_cap_enforced() {
    let mut state = setup_action_phase(&DECK_PYRO_VAPE, &DECK_ELECTRO_CHARGED, 71, true);
    give_omni(&mut state, 0, 16);

    // Fill hand to 9 cards, play Strategize (draws 2) -> hand size caps at MAX_HANDS (10)
    let strat_idx = CORE_REGISTRY.find_card_idx(332004).unwrap();
    state.players[0].hands.clear();
    for _ in 0..9 {
        state.players[0].hands.push(HandCard {
            def_idx: strat_idx,
            cost_delta: 0,
            conductive: 0,
        });
    }
    step(
        CORE_REGISTRY,
        &mut state,
        Action::PlayCard {
            hand_idx: 0,
            target_slot: 0,
        },
    );
    assert_eq!(state.players[0].hands.len(), MAX_HANDS);

    // Play 5 supports -> supports cap at MAX_SUPPORTS (4)
    let paimon_idx = CORE_REGISTRY.find_card_idx(322001).unwrap();
    state.players[0].supports.clear();
    for _ in 0..5 {
        give_omni(&mut state, 0, 10);
        state.players[0].hands.clear();
        state.players[0].hands.push(HandCard {
            def_idx: paimon_idx,
            cost_delta: 0,
            conductive: 0,
        });
        step(
            CORE_REGISTRY,
            &mut state,
            Action::PlayCard {
                hand_idx: 0,
                target_slot: 0,
            },
        );
    }
    assert_eq!(state.players[0].supports.len(), MAX_SUPPORTS);
}

// ============================================================================
// 4. Exhaustive Action Mask <-> legal_actions Exact Parity
// ============================================================================

#[test]
fn legal_action_mask_matches_legal_actions_across_200_full_games() {
    let mut buf = ActionBuf::new();
    let mut mask = [false; ACTION_SPACE_SIZE];
    let mut total_states = 0usize;

    for g in 0..200usize {
        let d0 = &META_DECKS[g % META_DECKS.len()];
        let d1 = &META_DECKS[(g + 3) % META_DECKS.len()];
        let mut state = new_game(
            CORE_REGISTRY,
            d0,
            d1,
            (g as u32) * 31 + 7,
            GameConfig::default(),
        );
        let mut rng = MinStdRng::new((g as u32) * 197 + 13);

        while !state.is_terminal() {
            legal_actions(CORE_REGISTRY, &state, &mut buf);
            legal_action_mask(CORE_REGISTRY, &state, &mut mask);

            let mut expected = [false; ACTION_SPACE_SIZE];
            for &act in buf.as_slice() {
                expected[act.to_index().expect("legal action must map to RL index")] = true;
            }
            assert_eq!(
                mask, expected,
                "mask mismatch in game {g} step {} waiting={:?}",
                state.step_count, state.waiting
            );
            assert!(
                !buf.is_empty(),
                "non-terminal state must always have >= 1 legal action"
            );

            let act = buf.as_slice()[rng.next_bound(buf.len())];
            step(CORE_REGISTRY, &mut state, act);
            total_states += 1;
        }
    }
    assert!(
        total_states > 10_000,
        "expected >10k verified states, got {total_states}"
    );
}

// ============================================================================
// 5. Full Registry Structural Invariants & Official Golden Card Parity
// ============================================================================

#[test]
fn full_registry_invariants_and_zero_dangling_indices() {
    let reg = CORE_REGISTRY;

    // 1. All 5 tables strictly sorted by official_id (guarantees binary_search_by_key correctness)
    assert!(
        reg.characters
            .windows(2)
            .all(|w| w[0].official_id < w[1].official_id)
    );
    assert!(
        reg.skills
            .windows(2)
            .all(|w| w[0].official_id < w[1].official_id)
    );
    assert!(
        reg.cards
            .windows(2)
            .all(|w| w[0].official_id < w[1].official_id)
    );
    assert!(
        reg.summons
            .windows(2)
            .all(|w| w[0].official_id < w[1].official_id)
    );
    assert!(
        reg.statuses
            .windows(2)
            .all(|w| w[0].official_id < w[1].official_id)
    );

    // 2. Pre-resolved system indices match their exact official IDs
    assert_eq!(
        reg.statuses[reg.frozen_status_idx as usize].official_id,
        STATUS_FROZEN
    );
    assert_eq!(
        reg.statuses[reg.crystallize_shield_idx as usize].official_id,
        STATUS_CRYSTALLIZE_SHIELD
    );
    assert_eq!(
        reg.summons[reg.burning_flame_summon_idx as usize].official_id,
        SUMMON_BURNING_FLAME
    );
    assert_eq!(
        reg.statuses[reg.dendro_core_idx as usize].official_id,
        STATUS_DENDRO_CORE
    );
    assert_eq!(
        reg.statuses[reg.catalyze_field_idx as usize].official_id,
        STATUS_CATALYZE_FIELD
    );
    assert_eq!(
        reg.summons[reg.reflection_summon_idx as usize].official_id,
        112031
    );
    assert_eq!(
        reg.statuses[reg.inspiration_field_idx as usize].official_id,
        113031
    );
    assert_eq!(
        reg.statuses[reg.ayaka_infusion_idx as usize].official_id,
        111052
    );
    assert_eq!(
        reg.statuses[reg.ayaka_senho_idx as usize].official_id,
        111054
    );
    assert_eq!(reg.summons[reg.oz_summon_idx as usize].official_id, 114011);
    assert_eq!(
        reg.summons[reg.oz01_summon_idx as usize].official_id,
        114012
    );
    assert_eq!(
        reg.statuses[reg.golden_chalice_idx as usize].official_id,
        112081
    );
    assert_eq!(
        reg.summons[reg.bountiful_core_idx as usize].official_id,
        112082
    );
    assert_eq!(
        reg.statuses[reg.lingering_aeon_idx as usize].official_id,
        112083
    );
    assert_eq!(
        reg.statuses[reg.electro_infusion_idx as usize].official_id,
        114032
    );
    assert_eq!(
        reg.cards[reg.lightning_stiletto_card_idx as usize].official_id,
        114031
    );

    // 3. Every character has valid HP/energy and >= 3 in-bounds skills
    for ch in reg.characters {
        assert!(ch.max_hp > 0, "char {} has invalid HP", ch.name);
        assert!(
            ch.max_energy <= 4,
            "char {} has invalid max_energy",
            ch.name
        );
        assert!(
            ch.skill_idxs.len() >= 3,
            "char {} ({}) only has {} skills",
            ch.name,
            ch.official_id,
            ch.skill_idxs.len()
        );
        for &sidx in ch.skill_idxs {
            assert!(
                (sidx as usize) < reg.skills.len(),
                "dangling skill_idx {sidx} on {}",
                ch.name
            );
        }
    }

    // 4. Every EffectOp DefIdx across skills, cards, summons, and statuses is strictly in-bounds
    let check_ops = |ops: &[EffectOp], owner: &str| {
        for op in ops {
            match *op {
                EffectOp::CreateSummon { summon_idx, .. }
                | EffectOp::DamageActiveIfSummon { summon_idx, .. }
                | EffectOp::GainEnergyIfNoSummon { summon_idx, .. } => {
                    assert!(
                        (summon_idx as usize) < reg.summons.len(),
                        "dangling summon_idx on {owner}"
                    );
                }
                EffectOp::AddCombatStatus { status_idx }
                | EffectOp::AddOppCombatStatus { status_idx }
                | EffectOp::AddCharStatus { status_idx, .. } => {
                    assert!(
                        (status_idx as usize) < reg.statuses.len(),
                        "dangling status_idx on {owner}"
                    );
                }
                EffectOp::TransformTargetChar { from_idx, to_idx } => {
                    assert!(
                        (from_idx as usize) < reg.characters.len()
                            && (to_idx as usize) < reg.characters.len(),
                        "dangling TransformTargetChar idx on {owner}"
                    );
                }
                EffectOp::CreateHandCard { card_idx }
                | EffectOp::CreateSupport { card_idx, .. }
                | EffectOp::CreatePileCards { card_idx, .. }
                | EffectOp::DrawByDef { card_idx, .. }
                | EffectOp::CreateRandomHandCards {
                    fallback_card_idx: card_idx,
                    ..
                } => {
                    assert!(
                        (card_idx as usize) < reg.cards.len(),
                        "dangling card_idx on {owner}"
                    );
                }
                EffectOp::TriggerSkill { skill_idx } => {
                    assert!(
                        (skill_idx as usize) < reg.skills.len(),
                        "dangling skill_idx on {owner}"
                    );
                }
                _ => {}
            }
        }
    };
    let check_trigger = |tr: &TriggerKind, owner: &str| match tr {
        TriggerKind::EndPhaseOps { ops }
        | TriggerKind::RoundStartOps { ops }
        | TriggerKind::BeforeActionOps { ops, .. }
        | TriggerKind::DeclareEndOps { ops, .. }
        | TriggerKind::OnSwitchActiveOps { ops, .. }
        | TriggerKind::OnDamagedOps { ops, .. }
        | TriggerKind::AfterNormalAttack { ops }
        | TriggerKind::AfterSkillOps { ops, .. } => check_ops(ops, owner),
        TriggerKind::OnReactionDisposeCreateCard { card_idx, .. } => {
            assert!(
                (*card_idx as usize) < reg.cards.len(),
                "dangling card_idx on {owner}"
            );
        }
        _ => {}
    };

    for ch in reg.characters {
        check_ops(ch.init_ops, ch.name);
    }
    for sk in reg.skills {
        if sk.forbid_status_idx != retaim_core::types::INVALID_DEF {
            assert!(
                (sk.forbid_status_idx as usize) < reg.statuses.len(),
                "dangling forbid_status_idx on {}",
                sk.name
            );
        }
        check_ops(sk.ops, sk.name);
    }
    for card in reg.cards {
        check_ops(card.play_ops, card.name);
        for tr in card.ongoing_triggers {
            check_trigger(tr, card.name);
        }
    }
    for sm in reg.summons {
        check_trigger(&sm.trigger, sm.name);
    }
    for st in reg.statuses {
        if st.prepare_skill_idx != retaim_core::types::INVALID_DEF {
            assert!(
                (st.prepare_skill_idx as usize) < reg.skills.len(),
                "dangling prepare_skill_idx on {}",
                st.name
            );
        }
        check_ops(st.enter_ops, st.name);
        for tr in st.triggers {
            check_trigger(tr, st.name);
        }
    }

    // 5. All 8 Meta Decks resolve 100% cleanly
    for deck in META_DECKS {
        for &cid in &deck.characters {
            assert!(
                reg.find_character_idx(cid).is_some(),
                "missing char {cid} in deck {}",
                deck.name
            );
        }
        for &card_id in &deck.cards {
            assert!(
                reg.find_card_idx(card_id).is_some(),
                "missing card {card_id} in deck {}",
                deck.name
            );
        }
    }
}

#[test]
fn golden_official_character_and_card_definitions_parity() {
    let reg = CORE_REGISTRY;

    // Golden characters (GI v7.3.0): (official_id, element, max_hp, max_energy, min_skills)
    let golden_chars = [
        (1101, DiceType::Cryo, 12, 3, 4),    // Ganyu
        (1105, DiceType::Cryo, 11, 3, 4),    // Kamisato Ayaka (v7.3.0: 11 HP)
        (1202, DiceType::Hydro, 11, 2, 3),   // Xingqiu (v7.3.0: 11 HP)
        (1203, DiceType::Hydro, 11, 3, 4),   // Mona (v7.3.0: 11 HP)
        (1208, DiceType::Hydro, 10, 2, 3),   // Nilou
        (1301, DiceType::Pyro, 10, 3, 3),    // Diluc
        (1303, DiceType::Pyro, 10, 2, 3),    // Bennett
        (1401, DiceType::Electro, 10, 3, 3), // Fischl
        (1403, DiceType::Electro, 10, 3, 3), // Keqing
        (1501, DiceType::Anemo, 10, 2, 3),   // Sucrose
        (1603, DiceType::Geo, 12, 3, 4),     // Zhongli
        (1614, DiceType::Geo, 11, 2, 4),     // Linnea (added in GI v7.3.0)
        (1701, DiceType::Dendro, 11, 2, 3),  // Collei
    ];
    for (id, elem, hp, energy, min_skills) in golden_chars {
        let idx = reg
            .find_character_idx(id)
            .unwrap_or_else(|| panic!("missing char {id}"));
        let ch = &reg.characters[idx as usize];
        assert_eq!(ch.element, elem, "element mismatch on {}", ch.name);
        assert_eq!(ch.max_hp, hp, "HP mismatch on {}", ch.name);
        assert_eq!(ch.max_energy, energy, "energy mismatch on {}", ch.name);
        assert!(
            ch.skill_idxs.len() >= min_skills,
            "skill count mismatch on {}: got {}",
            ch.name,
            ch.skill_idxs.len()
        );
        let types: Vec<SkillType> = ch
            .skill_idxs
            .iter()
            .map(|&s| reg.skills[s as usize].skill_type)
            .collect();
        assert!(
            types.contains(&SkillType::Normal),
            "{} missing Normal",
            ch.name
        );
        assert!(
            types.contains(&SkillType::Elemental),
            "{} missing Elemental",
            ch.name
        );
        assert!(
            types.contains(&SkillType::Burst),
            "{} missing Burst",
            ch.name
        );
    }

    // Golden cards
    let strat = &reg.cards[reg.find_card_idx(332004).unwrap() as usize];
    assert_eq!(
        strat.cost,
        DiceCost {
            aligned: 1,
            ..DiceCost::default()
        }
    );
    assert!(strat.is_fast && !strat.is_food);

    let hash_brown = &reg.cards[reg.find_card_idx(333006).unwrap() as usize];
    assert!(hash_brown.is_food);
    assert_eq!(hash_brown.target_kind, CardTargetKind::MyAliveChar);
    assert_eq!(
        hash_brown.cost,
        DiceCost {
            aligned: 1,
            ..DiceCost::default()
        }
    );

    let sweet_madame = &reg.cards[reg.find_card_idx(333005).unwrap() as usize];
    assert!(sweet_madame.is_food);
    assert_eq!(sweet_madame.target_kind, CardTargetKind::MyAliveChar);
    assert_eq!(sweet_madame.cost.total_dice(), 0);

    let lotus = &reg.cards[reg.find_card_idx(333003).unwrap() as usize];
    assert!(lotus.is_food);
    assert_eq!(lotus.target_kind, CardTargetKind::MyAliveChar);

    let wolf = &reg.cards[reg.find_card_idx(311303).unwrap() as usize];
    assert_eq!(wolf.equipment_slot, EquipmentSlot::Weapon);
    assert_eq!(wolf.weapon_tag, 1 << 1); // Claymore
    assert_eq!(
        wolf.cost,
        DiceCost {
            aligned: 3,
            ..DiceCost::default()
        }
    );

    let flowing = &reg.cards[reg.find_card_idx(213011).unwrap() as usize];
    assert_eq!(flowing.equipment_slot, EquipmentSlot::Talent);
    assert_eq!(flowing.talent_char_id, 1301);
    assert!(!flowing.is_fast, "FlowingFlame must be a Combat Action");
}

// ============================================================================
// 6. SOTA v2: Action History, Zero Hidden-Info Leak, Determinization & Semantics
// ============================================================================

#[test]
fn action_history_ring_buffer_and_zero_info_leak_in_encoder() {
    use retaim_core::encoder::{
        ACTOR_OBS_DIM, GLOBAL_FEAT_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, TOKEN_FEAT_DIM,
        encode_observation,
    };
    use retaim_core::state::{MAX_HISTORY, history_kind};

    let mut state = setup_action_phase(&DECK_PYRO_VAPE, &DECK_ELECTRO_CHARGED, 91, false);
    state.players[0].dice = DicePool::empty();
    state.players[0].dice.add(DiceType::Cryo, 1);
    state.players[0].dice.add(DiceType::Omni, 6);
    set_hand_single(&mut state, 0, 332004); // Strategize

    // P0 performs ElementalTuning (discards hidden card 332004) then UseSkill(1) (passes turn to P1)
    step(
        CORE_REGISTRY,
        &mut state,
        Action::ElementalTuning {
            hand_idx: 0,
            burn_die: DiceType::Unspecified,
        },
    );
    step(CORE_REGISTRY, &mut state, Action::UseSkill(1));

    // Now it is P1's turn! Newest entry (age=0) is P0 UseSkill, age=1 is P0 ElementalTuning
    assert_eq!(state.waiting, WaitingFor::Action { who: 1 });
    assert_eq!(state.history_len, 2);
    let newest = state.history_newest(0).unwrap();
    let prev = state.history_newest(1).unwrap();
    assert_eq!(newest.who, 0);
    assert_eq!(newest.kind, history_kind::USE_SKILL);
    assert_eq!(prev.who, 0);
    assert_eq!(prev.kind, history_kind::ELEMENTAL_TUNING);

    // Encode from P1's perspective:
    // - token 32 (age=0, P0 UseSkill) must expose skill token ID (>= 1500)
    // - token 33 (age=1, P0 ElementalTuning) MUST mask card ID to 0 (no hidden-info leak!)
    let mut obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut priv_buf = [0.0f32; PRIVILEGED_DIM];
    let mut mask = [false; ACTION_SPACE_SIZE];
    encode_observation(
        CORE_REGISTRY,
        &state,
        &mut obs,
        &mut tok,
        &mut priv_buf,
        &mut mask,
    );
    assert!(
        tok[32] >= 1500,
        "public UseSkill must encode skill token ID"
    );
    assert_eq!(
        tok[33], 0,
        "opponent ElementalTuning card ID MUST be masked to 0 (zero hidden-info leak)"
    );
    assert_eq!(obs[GLOBAL_FEAT_DIM + 32 * TOKEN_FEAT_DIM], 1.0);
    assert_eq!(obs[GLOBAL_FEAT_DIM + 33 * TOKEN_FEAT_DIM], 1.0);
    assert_eq!(obs[GLOBAL_FEAT_DIM + 34 * TOKEN_FEAT_DIM], 0.0);

    // Push > MAX_HISTORY entries and verify ring wraps cleanly
    for i in 0..12u8 {
        state.push_history(i & 1, history_kind::DECLARE_END, i, u16::MAX);
    }
    assert_eq!(state.history_len as usize, MAX_HISTORY);
    assert_eq!(state.history_newest(0).unwrap().meta, 11);
    assert_eq!(state.history_newest(MAX_HISTORY - 1).unwrap().meta, 4);
}

#[test]
fn determinize_for_observer_preserves_public_info_and_shuffles_hidden_cards() {
    use retaim_core::engine::determinize_for_observer;

    let state = setup_action_phase(&DECK_PYRO_VAPE, &DECK_ELECTRO_CHARGED, 105, false);
    let mut rng = MinStdRng::new(777);

    let mut orig_opp_cards: Vec<u16> = state.players[1]
        .hands
        .as_slice()
        .iter()
        .map(|h| h.def_idx)
        .chain(
            state.players[1]
                .pile
                .as_slice()
                .iter()
                .map(|pc| pc.def_idx()),
        )
        .collect();
    orig_opp_cards.sort_unstable();

    let mut saw_diff_opp_hand = false;
    for _ in 0..8 {
        let det = determinize_for_observer(&state, 0, &mut rng);
        // Observer's own hand and all board state must be 100% unchanged
        assert_eq!(
            det.players[0].hands.as_slice(),
            state.players[0].hands.as_slice()
        );
        assert_eq!(det.players[0].dice, state.players[0].dice);
        assert_eq!(det.players[1].dice, state.players[1].dice);
        assert_eq!(det.players[1].hands.len(), state.players[1].hands.len());
        assert_eq!(det.players[1].pile.len(), state.players[1].pile.len());

        // Multiset of opponent's (hands ∪ pile) must be strictly conserved
        let mut det_opp_cards: Vec<u16> = det.players[1]
            .hands
            .as_slice()
            .iter()
            .map(|h| h.def_idx)
            .chain(det.players[1].pile.as_slice().iter().map(|pc| pc.def_idx()))
            .collect();
        det_opp_cards.sort_unstable();
        assert_eq!(det_opp_cards, orig_opp_cards);

        if det.players[1].hands.as_slice() != state.players[1].hands.as_slice() {
            saw_diff_opp_hand = true;
        }
    }
    assert!(
        saw_diff_opp_hand,
        "determinize_for_observer should sample diverse opponent hands across worlds"
    );
}

#[test]
fn upstream_toml_commit_matches_generated_registry_and_share_ids() {
    let upstream = include_str!("../../../UPSTREAM.toml");
    let expected_sha = upstream
        .lines()
        .filter_map(|l| l.split_once('='))
        .find(|(k, _)| k.trim() == "commit")
        .map(|(_, v)| v.trim().trim_matches('"'))
        .expect("UPSTREAM.toml must define `commit`");
    assert_eq!(expected_sha.len(), 40, "commit SHA must be 40 hex chars");

    let reg_src = include_str!("../src/generated_registry.rs");
    let share_src = include_str!("../src/generated_share_ids.rs");
    let needle = format!("// Upstream commit: {expected_sha}");
    assert!(
        reg_src.contains(&needle),
        "generated_registry.rs commit header out of sync with UPSTREAM.toml ({expected_sha})"
    );
    assert!(
        share_src.contains(&needle),
        "generated_share_ids.rs commit header out of sync with UPSTREAM.toml ({expected_sha})"
    );

    // If the git submodule is initialized, verify its HEAD matches UPSTREAM.toml exactly
    let sub_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/genius-invokation");
    if sub_dir.join(".git").exists()
        && let Ok(out) = std::process::Command::new("git")
            .args(["-C", sub_dir.to_str().unwrap_or(""), "rev-parse", "HEAD"])
            .output()
        && out.status.success()
    {
        let sub_sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
        assert_eq!(
            sub_sha, expected_sha,
            "vendor/genius-invokation submodule HEAD ({sub_sha}) does not match UPSTREAM.toml ({expected_sha})"
        );
    }
}

#[test]
fn v73_meta_toml_decks_and_synergy_decks_play_cleanly() {
    use retaim_core::deck_pool::{DeckPool, VERIFIED_CHAR_IDS, generate_synergy_deck};
    use retaim_core::engine::new_game_from_ids;

    let pool = DeckPool::builtin_v73();
    assert!(pool.len() >= 16);

    let mut rng = MinStdRng::new(20260703);
    let mut buf = ActionBuf::new();

    // 1. Every v7.3 deck in decks/meta.toml plays to clean termination
    for i in 0..pool.len() {
        let d0 = &pool.decks[i];
        let d1 = &pool.decks[(i + 1) % pool.len()];
        let mut st = new_game_from_ids(
            CORE_REGISTRY,
            &d0.characters,
            &d0.cards,
            &d1.characters,
            &d1.cards,
            (i as u32) * 97 + 1,
            GameConfig::default(),
        );
        let mut steps = 0usize;
        while !st.is_terminal() && steps < 600 {
            legal_actions(CORE_REGISTRY, &st, &mut buf);
            assert!(!buf.is_empty(), "stalled game for {}", d0.name);
            let act = buf.as_slice()[rng.next_bound(buf.len())];
            step(CORE_REGISTRY, &mut st, act);
            steps += 1;
        }
        assert!(st.is_terminal(), "deck {} did not terminate", d0.name);
    }

    // 2. Synergy-Aware General Decks from all 149 verified playable characters play cleanly
    for g in 0..16u32 {
        let d0 = generate_synergy_deck(CORE_REGISTRY, VERIFIED_CHAR_IDS, &mut rng);
        let d1 = generate_synergy_deck(CORE_REGISTRY, VERIFIED_CHAR_IDS, &mut rng);
        let mut st = new_game_from_ids(
            CORE_REGISTRY,
            &d0.characters,
            &d0.cards,
            &d1.characters,
            &d1.cards,
            g * 131 + 11,
            GameConfig::default(),
        );
        let mut steps = 0usize;
        while !st.is_terminal() && steps < 600 {
            legal_actions(CORE_REGISTRY, &st, &mut buf);
            assert!(!buf.is_empty());
            let act = buf.as_slice()[rng.next_bound(buf.len())];
            step(CORE_REGISTRY, &mut st, act);
            steps += 1;
        }
        assert!(st.is_terminal());
    }
}
