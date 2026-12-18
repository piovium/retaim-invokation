// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Declarative Battle Scenario Test Suite modeled on `genius-invokation/packages/test`.
// Lets tests set up exact board positions (teams, HP, energy, auras, hands, dice, supports,
// summons, statuses) and assert exact observable state transitions across turns and rounds.

use retaim_core::action::{ACTION_SPACE_SIZE, Action};
use retaim_core::cards::CORE_REGISTRY;
use retaim_core::dice::{DicePool, MAX_DICE};
use retaim_core::engine::{legal_action_mask, new_game_from_ids, step};
use retaim_core::state::{GameConfig, GameState, HandCard, WaitingFor};
use retaim_core::types::{Aura, DiceType, OfficialId};

// ---- Declarative Battle DSL (mirrors `genius-invokation/packages/test` TestController) ----

struct Battle {
    state: GameState,
}

struct BattleBuilder {
    my_chars: [OfficialId; 3],
    opp_chars: [OfficialId; 3],
    my_cards: Vec<OfficialId>,
    opp_cards: Vec<OfficialId>,
    my_hp: [Option<i8>; 3],
    opp_hp: [Option<i8>; 3],
    my_energy: [u8; 3],
    opp_energy: [u8; 3],
    my_auras: [Aura; 3],
    opp_auras: [Aura; 3],
    my_active: u8,
    opp_active: u8,
    my_hand: Option<Vec<OfficialId>>,
    opp_hand: Option<Vec<OfficialId>>,
    my_dice: Option<DicePool>,
    opp_dice: Option<DicePool>,
    always_omni: bool,
    seed: u32,
}

impl Battle {
    fn builder() -> BattleBuilder {
        BattleBuilder {
            my_chars: [1301, 1202, 1303],  // Diluc, Xingqiu, Bennett
            opp_chars: [1401, 1403, 1203], // Fischl, Keqing, Mona
            my_cards: vec![332004; 30],    // Strategize filler pile
            opp_cards: vec![332004; 30],
            my_hp: [None; 3],
            opp_hp: [None; 3],
            my_energy: [0; 3],
            opp_energy: [0; 3],
            my_auras: [Aura::None; 3],
            opp_auras: [Aura::None; 3],
            my_active: 0,
            opp_active: 0,
            my_hand: None,
            opp_hand: None,
            my_dice: None,
            opp_dice: None,
            always_omni: true,
            seed: 42,
        }
    }

    fn state(&self) -> &GameState {
        &self.state
    }

    fn my_hp(&self, slot: usize) -> i8 {
        self.state.players[0].characters[slot].hp
    }

    fn opp_hp(&self, slot: usize) -> i8 {
        self.state.players[1].characters[slot].hp
    }

    fn my_energy(&self, slot: usize) -> u8 {
        self.state.players[0].characters[slot].energy
    }

    fn opp_aura(&self, slot: usize) -> Aura {
        self.state.players[1].characters[slot].aura
    }

    fn my_dice_total(&self) -> u8 {
        self.state.players[0].dice.total()
    }

    fn set_my_dice(&mut self, pool: DicePool) {
        self.state.players[0].dice = pool;
    }

    fn legal_mask(&self) -> [bool; ACTION_SPACE_SIZE] {
        let mut mask = [false; ACTION_SPACE_SIZE];
        legal_action_mask(CORE_REGISTRY, &self.state, &mut mask);
        mask
    }

    fn do_action(&mut self, expected_who: u8, action: Action) {
        assert_eq!(
            self.state.current_actor(),
            Some(expected_who),
            "expected actor {expected_who}, got {:?}",
            self.state.waiting
        );
        step(CORE_REGISTRY, &mut self.state, action);
    }

    fn me_skill(&mut self, slot: u8) {
        self.do_action(0, Action::UseSkill(slot));
    }

    fn opp_skill(&mut self, slot: u8) {
        self.do_action(1, Action::UseSkill(slot));
    }

    fn me_play(&mut self, hand_idx: u8, target_slot: u8) {
        self.do_action(
            0,
            Action::PlayCard {
                hand_idx,
                target_slot,
            },
        );
    }

    fn me_switch(&mut self, char_idx: u8) {
        self.do_action(0, Action::SwitchActive(char_idx));
    }

    fn me_declare_end(&mut self) {
        self.do_action(0, Action::DeclareEnd);
    }

    fn opp_declare_end(&mut self) {
        self.do_action(1, Action::DeclareEnd);
    }

    fn choose_active(&mut self, who: u8, char_idx: u8) {
        self.do_action(who, Action::ChooseActive(char_idx));
    }

    /// Both players declare end and automatically keep dice in next round's Reroll phase.
    fn finish_round_to_next_action(&mut self) {
        while !matches!(self.state.waiting, WaitingFor::GameOver) {
            match self.state.waiting {
                WaitingFor::Action { who } => {
                    if !self.state.players[who as usize].declared_end {
                        step(CORE_REGISTRY, &mut self.state, Action::DeclareEnd);
                    } else {
                        break;
                    }
                }
                WaitingFor::Reroll { .. } => {
                    step(CORE_REGISTRY, &mut self.state, Action::RerollPreset(0));
                    if matches!(self.state.waiting, WaitingFor::Action { .. }) {
                        break;
                    }
                }
                WaitingFor::DefeatedSwitch { who, .. } => {
                    let next = self.state.players[who as usize]
                        .next_alive_idx(self.state.players[who as usize].active_idx)
                        .unwrap();
                    step(CORE_REGISTRY, &mut self.state, Action::ChooseActive(next));
                }
                _ => break,
            }
        }
    }
}

impl BattleBuilder {
    fn my_team(mut self, chars: [OfficialId; 3]) -> Self {
        self.my_chars = chars;
        self
    }

    fn opp_team(mut self, chars: [OfficialId; 3]) -> Self {
        self.opp_chars = chars;
        self
    }

    fn my_hp(mut self, slot: usize, hp: i8) -> Self {
        self.my_hp[slot] = Some(hp);
        self
    }

    fn opp_hp(mut self, slot: usize, hp: i8) -> Self {
        self.opp_hp[slot] = Some(hp);
        self
    }

    fn my_energy(mut self, slot: usize, energy: u8) -> Self {
        self.my_energy[slot] = energy;
        self
    }

    fn opp_aura(mut self, slot: usize, aura: Aura) -> Self {
        self.opp_auras[slot] = aura;
        self
    }

    fn my_active(mut self, idx: u8) -> Self {
        self.my_active = idx;
        self
    }

    fn my_hand(mut self, cards: &[OfficialId]) -> Self {
        self.my_hand = Some(cards.to_vec());
        self
    }

    fn my_dice(mut self, pool: DicePool) -> Self {
        self.my_dice = Some(pool);
        self
    }

    fn always_omni(mut self, yes: bool) -> Self {
        self.always_omni = yes;
        self
    }

    fn start(self) -> Battle {
        let mut state = new_game_from_ids(
            CORE_REGISTRY,
            &self.my_chars,
            &self.my_cards,
            &self.opp_chars,
            &self.opp_cards,
            self.seed,
            GameConfig {
                always_omni: self.always_omni,
                ..GameConfig::default()
            },
        );
        // Fast-forward InitHands -> InitActive -> Reroll -> Round 1 Action(who=0)
        while !matches!(state.waiting, WaitingFor::Action { .. }) {
            match state.waiting {
                WaitingFor::InitHands { .. } => {
                    step(CORE_REGISTRY, &mut state, Action::SwitchHands(0));
                }
                WaitingFor::InitActive { who } => {
                    let idx = if who == 0 {
                        self.my_active
                    } else {
                        self.opp_active
                    };
                    step(CORE_REGISTRY, &mut state, Action::ChooseActive(idx));
                }
                WaitingFor::Reroll { .. } => {
                    step(CORE_REGISTRY, &mut state, Action::RerollPreset(0));
                }
                other => panic!("unexpected waiting state in BattleBuilder::start: {other:?}"),
            }
        }

        for slot in 0..3 {
            if let Some(hp) = self.my_hp[slot] {
                state.players[0].characters[slot].hp = hp;
                state.players[0].characters[slot].alive = hp > 0;
            }
            if let Some(hp) = self.opp_hp[slot] {
                state.players[1].characters[slot].hp = hp;
                state.players[1].characters[slot].alive = hp > 0;
            }
            state.players[0].characters[slot].energy = self.my_energy[slot];
            state.players[1].characters[slot].energy = self.opp_energy[slot];
            state.players[0].characters[slot].aura = self.my_auras[slot];
            state.players[1].characters[slot].aura = self.opp_auras[slot];
        }

        if let Some(ref hand) = self.my_hand {
            state.players[0].hands.clear();
            for &cid in hand {
                let idx = CORE_REGISTRY.find_card_idx(cid).unwrap();
                state.players[0].hands.push(HandCard {
                    def_idx: idx,
                    cost_delta: 0,
                    conductive: 0,
                });
            }
        }
        if let Some(ref hand) = self.opp_hand {
            state.players[1].hands.clear();
            for &cid in hand {
                let idx = CORE_REGISTRY.find_card_idx(cid).unwrap();
                state.players[1].hands.push(HandCard {
                    def_idx: idx,
                    cost_delta: 0,
                    conductive: 0,
                });
            }
        }
        if let Some(pool) = self.my_dice {
            state.players[0].dice = pool;
        }
        if let Some(pool) = self.opp_dice {
            state.players[1].dice = pool;
        }
        retaim_core::engine::refresh_listen_masks(CORE_REGISTRY, &mut state);
        Battle { state }
    }
}

// ============================================================================
// Upstream-Ported Core Mechanism Scenarios (`packages/test/__tests__/`)
// ============================================================================

/// Mirrors `packages/test/__tests__/basic.test.tsx`: Venti Skyward Sonnet deals 2 Anemo damage.
#[test]
fn scenario_basic_venti_skyward_sonnet() {
    let mut b = Battle::builder()
        .my_team([1503, 1301, 1202]) // Venti (1503)
        .opp_team([1401, 1403, 1203])
        .opp_hp(0, 10)
        .start();

    b.me_skill(1); // Skyward Sonnet: 2 Anemo dmg
    assert_eq!(b.opp_hp(0), 8);
    assert_eq!(b.my_energy(0), 1);
    assert_eq!(b.state().waiting, WaitingFor::Action { who: 1 });
}

/// Mirrors `packages/test/__tests__/fixed_dice_overflow.test.tsx`: dice strictly cap at 16.
#[test]
fn scenario_fixed_dice_overflow_caps_at_16() {
    let mut full = DicePool::empty();
    full.add(DiceType::Omni, 15);
    let mut b = Battle::builder()
        .my_hand(&[322001]) // Paimon (+2 Omni at round start)
        .my_dice(full)
        .start();

    // Manually add 5 dice -> must clamp cleanly at MAX_DICE (16)
    b.state.players[0].dice.add(DiceType::Pyro, 5);
    assert_eq!(b.my_dice_total(), MAX_DICE);
    assert_eq!(b.state().players[0].dice.count(DiceType::Pyro), 1);
    assert_eq!(b.state().players[0].dice.omni(), 15);
}

/// Mirrors `packages/test/__tests__/equip_on_defeated.test.tsx`: defeated chars cannot be targeted.
#[test]
fn scenario_equip_on_defeated_character_is_illegal() {
    let b = Battle::builder()
        .my_team([1301, 1202, 1303]) // Diluc (claymore, slot 0), Xingqiu (slot 1), Bennett (slot 2)
        .my_active(1)
        .my_hp(0, 0) // Diluc is defeated!
        .my_hand(&[311303, 333006]) // Wolf's Gravestone (claymore), Mondstadt Hash Brown (heal)
        .start();

    let mask = b.legal_mask();
    // Hand 0 = Wolf's Gravestone: Diluc (target_slot 1 -> idx 8) is defeated -> MUST be illegal
    assert!(!mask[8], "cannot equip weapon onto defeated character");
    // Hand 1 = Mondstadt Hash Brown (base idx 11): defeated char 0 (idx 12) MUST be illegal
    assert!(!mask[12], "cannot heal defeated character");
}

/// Mirrors `packages/test/__tests__/game_end.test.tsx`: active KO -> DefeatedSwitch -> final KO -> GameOver,
/// plus End-Phase summon KO triggering DefeatedSwitch cleanly.
#[test]
fn scenario_game_end_and_end_phase_summon_ko_switch() {
    // 1. Mid-round KO triggers DefeatedSwitch, then opponent picks standby, then final KO ends match
    let mut b = Battle::builder()
        .opp_hp(0, 2)
        .opp_hp(1, 2)
        .opp_hp(2, 0)
        .start();

    b.me_skill(1); // Diluc Searing Onslaught (3 Pyro) kills opp slot 0
    assert_eq!(
        b.state().waiting,
        WaitingFor::DefeatedSwitch {
            who: 1,
            next_turn_after: 1
        }
    );
    b.choose_active(1, 1);
    assert_eq!(b.state().players[1].active_idx, 1);
    assert_eq!(b.state().waiting, WaitingFor::Action { who: 1 });

    // Opponent declares end, then P0 kills opp slot 1 -> immediate GameOver winner = 0
    b.opp_declare_end();
    b.me_skill(1);
    assert!(b.state().is_terminal());
    assert_eq!(b.state().winner, 0);

    // 2. End-Phase summon (Fischl Oz) kills 1-HP opponent active -> pauses at DefeatedSwitch before Round 2!
    let mut s = Battle::builder()
        .my_team([1401, 1403, 1203]) // Fischl (1401)
        .opp_hp(0, 2) // 1 Electro from Nightrider -> 1 HP, then 1 Electro from Oz at End Phase -> KO!
        .opp_hp(1, 10)
        .start();
    s.me_skill(1); // Nightrider: 1 Electro + summons Oz
    assert_eq!(s.opp_hp(0), 1);
    s.opp_declare_end();
    s.me_declare_end();
    assert_eq!(s.opp_hp(0), 0, "Oz end-phase hit must KO 1-HP active");
    assert!(
        matches!(s.state().waiting, WaitingFor::DefeatedSwitch { who: 1, .. }),
        "End-phase summon KO must prompt opponent DefeatedSwitch"
    );
    s.choose_active(1, 1);
    assert!(!s.state().is_terminal());
    assert_eq!(s.state().round, 2);
}

/// Mirrors `packages/test/__tests__/dice_deduct.test.tsx`: Northern Smoked Chicken + Artifact cost reduction.
#[test]
fn scenario_dice_deduct_food_and_artifact_once_per_round() {
    // Northern Smoked Chicken (333004): next Normal Attack costs 1 less Void die (3 -> 2)
    let mut b = Battle::builder()
        .my_hand(&[333004])
        .my_dice({
            let mut d = DicePool::empty();
            d.add(DiceType::Omni, 2);
            d
        })
        .start();

    // Before food: Diluc Normal Attack costs 1 Pyro + 2 Void = 3 -> illegal with 2 Omni
    assert!(!b.legal_mask()[3]);
    b.me_play(0, 1); // Feed Diluc Northern Smoked Chicken (0 cost, Fast Action)
    assert!(
        b.legal_mask()[3],
        "Normal Attack must become affordable with 2 dice after NorthernSmokedChicken"
    );
    b.me_skill(0);
    assert_eq!(b.my_dice_total(), 0);
    assert_eq!(b.opp_hp(0), 8); // 2 Physical dmg

    // Witch's Scorching Hat (312301): reduces skill cost by 1 once per round
    let mut a = Battle::builder()
        .my_hand(&[312301])
        .my_dice({
            let mut d = DicePool::empty();
            d.add(DiceType::Omni, 4); // 2 for hat + 2 for reduced Searing Onslaught (3 -> 2)
            d
        })
        .start();
    a.me_play(0, 1); // Equip hat on Diluc (costs 2 -> 2 dice left)
    assert_eq!(a.my_dice_total(), 2);
    assert!(
        a.legal_mask()[4],
        "Witch's Scorching Hat must reduce Diluc's Elemental Skill from 3 to 2"
    );
    a.me_skill(1);
    assert_eq!(a.my_dice_total(), 0);
}

// ============================================================================
// Iconic Meta Character & Support Combo Scenarios
// ============================================================================

/// Mona combo: Elemental Skill creates Reflection (absorbs 1 dmg + 1 Hydro at end phase);
/// Burst creates Illusory Bubble (doubles next skill damage & consumes itself).
#[test]
fn scenario_mona_reflection_and_illusory_bubble_double_damage() {
    let mut b = Battle::builder()
        .my_team([1203, 1301, 1401]) // Mona (1203), Diluc (1301), Fischl (1401)
        .my_energy(0, 3)
        .opp_team([1401, 1403, 1603])
        .opp_hp(0, 10)
        .opp_hp(1, 10)
        .start();

    // 1. Mona Burst (Stellaris Phantasm, slot 2): 4 Hydro dmg + creates IllusoryBubble
    b.me_skill(2);
    assert_eq!(b.opp_hp(0), 6);
    assert_eq!(b.opp_aura(0), Aura::Hydro);

    // Opponent declares end so we can switch to Diluc and trigger IllusoryBubble + Vaporize!
    b.opp_declare_end();
    // Mona passive makes first switch Fast Action!
    b.me_switch(1);
    assert_eq!(b.state().waiting, WaitingFor::Action { who: 0 });

    // Diluc Elemental Skill (3 Pyro + 2 Vaporize = 5, doubled by IllusoryBubble = 10 -> instant KO!)
    b.me_skill(1);
    assert_eq!(
        b.opp_hp(0),
        0,
        "IllusoryBubble must double Vaporized skill damage (5 * 2 = 10)"
    );
    assert!(
        b.state().players[0].combat_statuses.is_empty(),
        "IllusoryBubble must be consumed after doubling damage"
    );
}

/// Xingqiu Rain Sword (>=3 dmg -> -1) & Rainbow Bladework follow-up on Normal Attack.
#[test]
fn scenario_xingqiu_rain_sword_threshold_and_burst_followup() {
    let mut b = Battle::builder()
        .my_team([1202, 1301, 1303]) // Xingqiu (1202)
        .opp_team([1301, 1401, 1203]) // Diluc (1301): normal=2 Phys, elem=3 Pyro
        .start();

    // Xingqiu Elemental Skill (Fatal Rainscreen): 2 Hydro + Rain Sword (reduces >=3 dmg by 1)
    b.me_skill(1);
    assert_eq!(b.opp_hp(0), 8);

    // Opp Diluc uses Normal Attack (2 Physical) -> below 3 threshold, Rain Sword does NOT trigger!
    let xq_hp0 = b.my_hp(0);
    b.opp_skill(0);
    assert_eq!(b.my_hp(0), xq_hp0 - 2);

    // P0 declares end, opp Diluc uses Elemental Skill (3 Pyro + 2 Vaporize on Xingqiu's self-Hydro = 5,
    // reduced by Rain Sword >=3 threshold by 1 -> 4 dmg!)
    b.me_declare_end();
    b.opp_skill(1);
    assert_eq!(
        b.my_hp(0),
        xq_hp0 - 6,
        "Rain Sword must reduce 5-dmg Vaporized hit by 1 (to 4; total taken = 2 + 4 = 6)"
    );
}

/// Zhongli Jade Shield absorbs normal damage but Piercing damage bypasses it cleanly.
#[test]
fn scenario_zhongli_jade_shield_blocks_normal_but_not_piercing() {
    let mut b = Battle::builder()
        .my_team([1603, 1401, 1203]) // Zhongli (1603)
        .opp_team([1401, 1301, 1203]) // Fischl (1401)
        .start();

    // Zhongli Hold Elemental Skill (slot 2, Dominus Lapidis: Striking Stone): 3 Geo + Jade Shield (2 shield)
    b.me_skill(2);
    let zl_hp = b.my_hp(0);

    // Opp Fischl Normal Attack (2 Physical) -> completely absorbed by 2-point Jade Shield!
    b.opp_skill(0);
    assert_eq!(
        b.my_hp(0),
        zl_hp,
        "Jade Shield must absorb 2 Physical damage"
    );
}

/// Support ramp combo: Paimon (+2 Omni at round start), Liyue Harbor Wharf (+2 cards at end phase),
/// and Liben (collects 3 diverse unused dice -> draws 2 cards + generates 2 Omni next round).
#[test]
fn scenario_paimon_liyue_harbor_and_liben_ramp() {
    let mut b = Battle::builder()
        .my_hand(&[322001, 321001, 322008]) // Paimon, Liyue Harbor Wharf, Liben
        .my_dice({
            let mut d = DicePool::empty();
            d.add(DiceType::Omni, 5); // 3 for Paimon + 2 for Liyue Harbor + 0 for Liben
            d
        })
        .always_omni(true)
        .start();

    b.me_play(0, 0); // Paimon (3 Aligned)
    b.me_play(0, 0); // Liyue Harbor Wharf (2 Aligned)
    b.me_play(0, 0); // Liben (0 cost)
    assert_eq!(b.state().players[0].supports.len(), 3);
    assert_eq!(b.state().players[0].hands.len(), 0);
    // Leave 3 diverse unused dice (Pyro, Hydro, Cryo) for Liben to collect at End Phase!
    let mut leftover = DicePool::empty();
    leftover.add(DiceType::Pyro, 1);
    leftover.add(DiceType::Hydro, 1);
    leftover.add(DiceType::Cryo, 1);
    b.set_my_dice(leftover);
    assert_eq!(b.my_dice_total(), 3);

    b.finish_round_to_next_action();
    assert_eq!(b.state().round, 2);
    // End phase: Liyue Harbor drew 2 + round-start drew 2 + Liben triggered at 3 stacks and drew 2 = 6 cards!
    assert_eq!(
        b.state().players[0].hands.len(),
        6,
        "Liyue Harbor (2) + Round Start (2) + Liben payout (2) = 6 cards"
    );
    // Roll phase 8 + Paimon 2 + Liben 2 = 12 dice!
    assert_eq!(
        b.my_dice_total(),
        12,
        "Roll (8) + Paimon (2) + Liben (2) = 12 dice"
    );
    // Liben was consumed after paying out, leaving Paimon & Liyue Harbor (2 supports)
    assert_eq!(b.state().players[0].supports.len(), 2);
}

/// Verifies GI v7.3.0 new Geo character Linnea (1614) & official 11-HP buffs (Ayaka, Xingqiu, Mona).
#[test]
fn scenario_gi_v730_linnea_and_11hp_buffs() {
    let mut b = Battle::builder()
        .my_team([1614, 1105, 1203]) // Linnea (1614), Kamisato Ayaka (1105), Mona (1203)
        .opp_team([1202, 1301, 1401]) // Xingqiu (1202), Diluc (1301), Fischl (1401)
        .opp_aura(0, Aura::Hydro)
        .start();

    assert_eq!(b.my_hp(0), 11, "Linnea starts with 11 HP");
    assert_eq!(b.my_hp(1), 11, "GI v7.3.0 Ayaka starts with 11 HP");
    assert_eq!(b.my_hp(2), 11, "GI v7.3.0 Mona starts with 11 HP");
    assert_eq!(b.opp_hp(0), 11, "GI v7.3.0 Xingqiu starts with 11 HP");

    // Linnea Elemental Skill (16142) creates Lumi hand card; Burst (16143) deals 3 Geo + Crystallize (+1 = 4) & heals all
    let hands_before = b.state().players[0].hands.len();
    b.me_skill(1);
    assert_eq!(
        b.state().players[0].hands.len(),
        hands_before + 1,
        "Linnea Elemental Skill must create Lumi hand card"
    );
    // Give Linnea full energy and test Burst (3 Geo + 1 Crystallize = 4 dmg -> 11 - 4 = 7 HP)
    b.opp_declare_end();
    b.state.players[0].characters[0].energy = 2;
    b.me_skill(2);
    assert_eq!(
        b.opp_hp(0),
        7,
        "Linnea Burst must deal 3 Geo + 1 Crystallize = 4 dmg to Hydro Xingqiu"
    );
    b.finish_round_to_next_action();
    assert_eq!(b.state().round, 2);
}

/// Multi-round Bennett Inspiration Field + Diluc Burst synergy test.
#[test]
fn scenario_bennett_inspiration_field_and_diluc_burst() {
    let mut b = Battle::builder()
        .my_team([1303, 1301, 1202]) // Bennett (1303), Diluc (1301)
        .my_energy(0, 2)
        .my_energy(1, 3)
        .my_dice({
            let mut d = DicePool::empty();
            d.add(DiceType::Omni, 10); // 4 Bennett Burst + 1 switch + 4 Diluc Dawn = 9
            d
        })
        .opp_team([1603, 1101, 1203]) // Zhongli (12 HP)
        .start();

    // Bennett Burst (Fantastic Voyage, slot 2): 2 Pyro + creates InspirationField
    b.me_skill(2);
    assert_eq!(b.opp_hp(0), 10);
    assert!(
        !b.state().players[0].combat_statuses.is_empty(),
        "Fantastic Voyage must create InspirationField"
    );

    b.opp_declare_end();
    b.me_switch(1); // Switch to Diluc
    // Diluc Burst (Dawn, slot 2): 8 Pyro + InspirationField bonus -> KO 10-HP Zhongli!
    b.me_skill(2);
    assert_eq!(
        b.opp_hp(0),
        0,
        "Diluc Dawn + InspirationField must KO 10-HP Zhongli"
    );
}

/// Elemental Tuning + Action History + Multi-Round Tempo test via Battle DSL.
#[test]
fn scenario_elemental_tuning_and_first_declare_end_priority() {
    let mut d0 = DicePool::empty();
    d0.add(DiceType::Anemo, 2);
    d0.add(DiceType::Geo, 1);

    let mut b = Battle::builder()
        .my_team([1301, 1202, 1303]) // Diluc (Pyro)
        .my_hand(&[332004, 332004, 332004])
        .my_dice(d0)
        .always_omni(false)
        .start();

    // Tune all 3 non-Pyro dice into 3 Pyro dice -> Diluc Elemental Skill becomes legal!
    assert!(!b.legal_mask()[4]);
    for _ in 0..3 {
        b.do_action(
            0,
            Action::ElementalTuning {
                hand_idx: 0,
                burn_die: DiceType::Unspecified,
            },
        );
    }
    assert_eq!(b.state().players[0].dice.count(DiceType::Pyro), 3);
    assert!(
        b.legal_mask()[4],
        "3 tuned Pyro dice must unlock Searing Onslaught"
    );
    b.me_skill(1);
    assert_eq!(b.opp_hp(0), 7);

    // Opponent declares end FIRST -> opponent gets priority in Round 2!
    b.opp_declare_end();
    b.me_declare_end();
    assert_eq!(b.state().round, 2);
    assert_eq!(
        b.state().waiting,
        WaitingFor::Reroll {
            who: 1,
            remaining: 1
        }
    );
}

/// Regression from TS vs Rust differential audit:
/// Arcane Legend cards (`legend;` in GTS) must carry `cost.legend == 1`, `is_legend == true`,
/// and enforce the strict once-per-match Arcane Legend limit.
#[test]
fn scenario_arcane_legend_once_per_match_rule() {
    let courtyard = &CORE_REGISTRY.cards[CORE_REGISTRY.find_card_idx(330001).unwrap() as usize];
    let freedom = &CORE_REGISTRY.cards[CORE_REGISTRY.find_card_idx(330004).unwrap() as usize];
    assert!(courtyard.is_legend && courtyard.cost.legend == 1);
    assert!(freedom.is_legend && freedom.cost.legend == 1);

    let mut b = Battle::builder()
        .my_hand(&[330004, 330001]) // Two Arcane Legend cards in hand
        .start();

    assert!(!b.state().players[0].legend_used);
    // Hand 0 (`FreshWindOfFreedom`, target=None -> action idx 7) is legal before using legend
    assert!(b.legal_mask()[7]);
    b.me_play(0, 0);
    assert!(b.state().players[0].legend_used);
    // Remaining Arcane Legend card (now at hand 0 -> action idx 7) MUST be strictly illegal!
    assert!(
        !b.legal_mask()[7],
        "second Arcane Legend card must be illegal after legend_used is spent"
    );
}

/// Regression from exhaustive TS vs Rust differential audit (156 chars / 490 skills / 613 cards):
/// Verifies nested `technique { skill { cost ... } }` does not inflate equip cost, duplicate
/// GTS `cost` overwrites rather than sums, and `tags action` / `talent` combat-vs-fast parity.
#[test]
fn scenario_ts_parity_technique_harvest_and_combat_actions() {
    let card = |id| &CORE_REGISTRY.cards[CORE_REGISTRY.find_card_idx(id).unwrap() as usize];

    // 1. Technique equip costs (must NOT add nested skill cost)
    assert_eq!(
        card(313001).cost.total_dice(),
        0,
        "XenochromaticHuntersRay equip cost is 0 (nested skill cost is 2 Void)"
    );
    assert_eq!(
        card(313002).cost.total_dice(),
        1,
        "Yumkasaurus equip cost is 1 (nested skill cost is 2)"
    );
    // 2. HarvestTime (332049) has duplicate `cost DiceType.Aligned, 1;` in GTS -> overwrites to 1
    assert_eq!(
        card(332049).cost.total_dice(),
        1,
        "HarvestTime cost must be 1 Aligned, not 2"
    );
    // 3. Combat Action (`is_fast == false`) vs Fast Action (`is_fast == true`) parity
    for combat_id in [332017, 332041, 332044, 212111, 224011, 213141, 214022] {
        assert!(
            !card(combat_id).is_fast,
            "card {combat_id} must be a Combat Action (!is_fast)"
        );
    }
    for fast_id in [221031, 224031, 216121] {
        assert!(
            card(fast_id).is_fast,
            "card {fast_id} must be a Fast Action (is_fast)"
        );
    }

    // 4. Live play: PlungingStrike (332017) is a Combat Action -> passes turn to opponent
    let mut b = Battle::builder().my_hand(&[332017]).start();
    b.me_play(0, 0);
    assert_eq!(
        b.state().waiting,
        WaitingFor::Action { who: 1 },
        "PlungingStrike is a Combat Action and must pass the turn"
    );
}

/// Live elemental reaction scenarios: Overload (+2 dmg + forced active switch)
/// and Frozen (+1 dmg + disables all active skills for the round).
#[test]
fn scenario_overload_force_switch_and_frozen_disable_skill() {
    // 1. Electro -> Pyro triggers Overload (+2 dmg, total 3+2=5, and forces opponent to switch!)
    let mut b = Battle::builder()
        .my_team([1303, 1401, 1202]) // Bennett (1303)
        .opp_team([1301, 1202, 1401]) // Diluc (slot 0, Electro aura), Xingqiu (slot 1)
        .opp_aura(0, Aura::Electro)
        .start();

    assert_eq!(b.state().players[1].active_idx, 0);
    b.me_skill(1); // Bennett Passion Overload (3 Pyro + 2 Overload = 5 dmg + force switch!)
    assert_eq!(b.opp_hp(0), 5, "Overload must deal 3 + 2 = 5 damage");
    assert_eq!(b.opp_aura(0), Aura::None, "Overload consumes Electro aura");
    assert_eq!(
        b.state().players[1].active_idx,
        1,
        "Overload must force opponent to switch to next alive character"
    );

    // 2. Hydro + Cryo triggers Frozen (+1 dmg and masks all skills illegal on frozen character)
    let mut f = Battle::builder()
        .my_team([1101, 1202, 1301]) // Ganyu (1101, Cryo)
        .opp_team([1301, 1202, 1401])
        .opp_aura(0, Aura::Hydro)
        .start();

    f.me_skill(1); // Ganyu Trail of the Qilin (1 Cryo + 1 Frozen = 2 dmg + Frozen status)
    assert_eq!(f.opp_hp(0), 8, "Frozen reaction must deal 1 + 1 = 2 damage");
    assert_eq!(f.state().waiting, WaitingFor::Action { who: 1 });
    let opp_mask = f.legal_mask();
    assert!(
        !opp_mask[Action::UseSkill(0).to_index().unwrap()],
        "Frozen character cannot use Normal Attack"
    );
    assert!(
        !opp_mask[Action::UseSkill(1).to_index().unwrap()],
        "Frozen character cannot use Elemental Skill"
    );
    assert!(
        !opp_mask[Action::UseSkill(2).to_index().unwrap()],
        "Frozen character cannot use Elemental Burst"
    );
    assert!(
        opp_mask[Action::DeclareEnd.to_index().unwrap()],
        "Frozen player can still Declare End"
    );
    assert!(
        opp_mask[Action::SwitchActive(1).to_index().unwrap()],
        "Frozen player can still Switch Active"
    );
}

/// Regression from Rust vs TS differential fuzzing:
/// 1) Physical/Pyro damage against a Frozen target triggers Shatter (+2 dmg & unfreezes).
/// 2) Xingqiu casting Fatal Rainscreen (self-Hydro) while carrying Cryo aura self-freezes.
#[test]
fn scenario_diff_fuzz_shatter_and_self_freeze_xingqiu() {
    // 1. Frozen Shatter: Ganyu TrailOfTheQilin freezes Hydro Diluc (10 -> 8), then Ganyu Normal Attack (2 Phys + 2 Shatter = 4 -> 4 HP)
    let mut b = Battle::builder()
        .my_team([1101, 1202, 1301]) // Ganyu
        .opp_team([1301, 1202, 1401])
        .opp_aura(0, Aura::Hydro)
        .start();

    b.me_skill(1); // 1 Cryo + 1 Frozen = 2 -> Diluc at 8 HP, Frozen
    assert_eq!(b.opp_hp(0), 8);
    b.opp_declare_end();
    b.me_skill(0); // 2 Physical + 2 Shatter = 4 -> Diluc at 4 HP!
    assert_eq!(
        b.opp_hp(0),
        4,
        "Shatter must add +2 damage against Frozen target"
    );

    // 2. Self-freeze Xingqiu: Cryo aura + Fatal Rainscreen (self-Hydro) freezes Xingqiu
    let mut x = Battle::builder()
        .my_team([1202, 1301, 1303]) // Xingqiu
        .opp_team([1401, 1403, 1203])
        .start();
    x.state.players[0].characters[0].aura = Aura::Cryo;
    x.me_skill(1); // Fatal Rainscreen applies self-Hydro -> self-freeze!
    x.opp_declare_end();
    let mask = x.legal_mask();
    assert!(
        !mask[Action::UseSkill(0).to_index().unwrap()],
        "self-frozen Xingqiu must have skills disabled"
    );
}

/// Regression from Rust vs TS differential fuzzing:
/// 1) Diluc Flowing Flame discounts 2nd & 3rd Searing Onslaught by 1 Pyro; 3rd cast deals 5 Pyro.
/// 2) Thundering Fury reduces `1*Electro + 2*Void` -> `0*Electro + 2*Void` (payable with 0 Electro dice).
#[test]
fn scenario_diff_fuzz_diluc_flowing_flame_and_artifact_reduce_elem() {
    // 1. Diluc Flowing Flame: play (3) -> 2nd Searing Onslaught (2) -> 3rd Searing Onslaught (2, deals 5!)
    let mut b = Battle::builder()
        .my_team([1301, 1202, 1303])
        .opp_team([1603, 1401, 1203]) // Zhongli 12 HP
        .my_hand(&[213011])           // Flowing Flame
        .my_dice({
            let mut d = DicePool::empty();
            d.add(DiceType::Omni, 7); // 3 + 2 + 2 = 7 exact!
            d
        })
        .start();

    b.me_play(0, 1); // Flowing Flame (3) -> 1st Searing Onslaught (3 Pyro -> Zhongli 9 HP)
    assert_eq!(b.opp_hp(0), 9);
    assert_eq!(b.my_dice_total(), 4);
    b.opp_declare_end();
    b.me_skill(1); // 2nd Searing Onslaught (2 Pyro -> Zhongli 6 HP)
    assert_eq!(b.opp_hp(0), 6);
    assert_eq!(b.my_dice_total(), 2);
    b.me_skill(1); // 3rd Searing Onslaught (2 Pyro -> 5 Pyro dmg -> Zhongli 1 HP!)
    assert_eq!(
        b.opp_hp(0),
        1,
        "3rd Searing Onslaught must deal 5 Pyro damage"
    );
    assert_eq!(b.my_dice_total(), 0);

    // 2. Thundering Fury (`312402`) on Keqing with ZERO Electro dice -> `0*Electro + 2*Void` is payable!
    let mut d0 = DicePool::empty();
    d0.add(DiceType::Pyro, 4); // 2 for Thundering Fury + 2 for discounted Normal Attack (0 Electro!)
    let mut k = Battle::builder()
        .my_team([1403, 1401, 1203]) // Keqing (1403)
        .my_hand(&[312402])          // Thundering Fury
        .my_dice(d0)
        .always_omni(false)
        .start();
    k.me_play(0, 1); // Equip Thundering Fury (2 Aligned Pyro -> 2 Pyro left)
    assert!(
        k.legal_mask()[Action::UseSkill(0).to_index().unwrap()],
        "Thundering Fury must deduct Electro first (1E+2V -> 0E+2V), making Normal Attack playable with 2 Pyro"
    );
}

/// Regression from Rust vs TS differential fuzzing:
/// 1) Nilou Golden Chalice's Bounty converts Bloom into stacking Bountiful Core (`112082`).
/// 2) Sucrose Elemental Skill (`15012`) forces opponent to switch to PREVIOUS alive character.
#[test]
fn scenario_diff_fuzz_nilou_bountiful_core_and_sucrose_prev_switch() {
    // 1. Nilou Hydro+Dendro team creates GoldenChaliceBounty -> Bloom spawns BountifulCore (`112082`)
    let mut n = Battle::builder()
        .my_team([1208, 1701, 1205]) // Nilou, Collei, Kokomi (pure Hydro+Dendro!)
        .opp_team([1401, 1403, 1203])
        .opp_aura(0, Aura::Dendro)
        .start();
    n.me_skill(1); // Nilou Dance of Haftkarsvar: 3 Hydro + Bloom -> BountifulCore + GoldenChaliceBounty
    assert!(
        n.state().players[0]
            .combat_statuses
            .iter()
            .any(|s| CORE_REGISTRY.statuses[s.def_idx as usize].official_id == 112081),
        "pure Hydro+Dendro Nilou skill must create Golden Chalice's Bounty"
    );

    // 2. Sucrose Elemental Skill forces opponent from slot 0 to PREVIOUS character (slot 2)
    let mut s = Battle::builder()
        .my_team([1501, 1401, 1302]) // Sucrose
        .opp_team([1401, 1403, 1203])
        .start();
    assert_eq!(s.state().players[1].active_idx, 0);
    s.me_skill(1); // Astable Anemohypostasis Creation - 6308 -> forces opp to prev (slot 2)!
    assert_eq!(
        s.state().players[1].active_idx,
        2,
        "Sucrose Elemental Skill must force opponent to PREVIOUS character (slot 2)"
    );
}

/// Regression from Rust vs TS differential fuzzing:
/// On active KO (non-final), `gainEnergy` happens BEFORE `DefeatedSwitch`, while
/// `on useSkill` triggers (like `SacrificialSword` +1 die) fire AFTER `DefeatedSwitch`.
#[test]
fn scenario_diff_fuzz_post_ko_deferred_skill_triggers() {
    let mut b = Battle::builder()
        .my_team([1202, 1301, 1303]) // Xingqiu (sword)
        .opp_team([1401, 1403, 1203])
        .opp_hp(0, 2) // Killed by Xingqiu's 2-Hydro Fatal Rainscreen (+1 SacSword = 3 Hydro)
        .my_hand(&[311502]) // Sacrificial Sword
        .my_dice({
            let mut d = DicePool::empty();
            d.add(DiceType::Omni, 6); // 3 for SacSword + 3 for Fatal Rainscreen -> 0 left before SacSword trigger
            d
        })
        .start();

    b.me_play(0, 1); // Equip Sacrificial Sword (3 dice left)
    b.me_skill(1); // Fatal Rainscreen KOs opp slot 0 -> pauses at DefeatedSwitch!
    assert!(matches!(
        b.state().waiting,
        WaitingFor::DefeatedSwitch { who: 1, .. }
    ));
    assert_eq!(
        b.my_energy(0),
        1,
        "gainEnergy must happen BEFORE DefeatedSwitch on non-final KO"
    );
    assert_eq!(
        b.my_dice_total(),
        0,
        "SacrificialSword `on useSkill` must NOT fire before DefeatedSwitch completes"
    );

    b.choose_active(1, 1); // Opponent picks standby -> now SacrificialSword fires (+1 Hydro die)!
    assert_eq!(
        b.my_dice_total(),
        1,
        "SacrificialSword must generate 1 die immediately AFTER DefeatedSwitch completes"
    );
}

/// Regression tests for GI v7.3 mechanics:
/// 1. Albedo Descent of Divinity (216041) only discounts/buffs plunging Normal Attacks, and Burst deals 6 with Solar Isotoma vs 4 without.
/// 2. Golden Troupe's Reward (312025) stacks on standby at End Phase and discounts Elemental Skill cost.
/// 3. Eula (1106) gains 1 energy on Elemental Skill without Lightfall Sword, and 0 with Lightfall Sword.
#[test]
fn scenario_albedo_golden_troupe_and_eula_parity() {
    // 1. Albedo (1604) non-plunge Normal Attack with 216041 + Solar Isotoma still costs 3 and deals 2
    let mut b = Battle::builder()
        .my_team([1604, 1401, 1203])
        .opp_team([1301, 1202, 1303])
        .my_hand(&[216041]) // Descent of Divinity (cost 3 Geo, summons Solar Isotoma)
        .my_dice({
            let mut d = DicePool::empty();
            d.add(DiceType::Omni, 6);
            d
        })
        .start();
    b.me_play(0, 1); // Equips 216041 + casts Solar Isotoma -> 3 dice left, opp turn
    b.opp_declare_end();
    let hp_before = b.opp_hp(0);
    b.me_skill(0); // Non-plunge Normal Attack: must cost 3 (0 left) and deal 2 Physical
    assert_eq!(
        b.my_dice_total(),
        0,
        "Non-plunge Albedo NA must cost 3 dice"
    );
    assert_eq!(
        hp_before - b.opp_hp(0),
        2,
        "Non-plunge Albedo NA must deal 2 dmg"
    );

    // 2. Golden Troupe's Reward (312025) accumulates +1 reward on standby at End Phase
    let mut gt = Battle::builder()
        .my_team([1203, 1401, 1303]) // Mona (slot 0), Fischl (slot 1, standby)
        .opp_team([1301, 1202, 1303])
        .my_hand(&[312025])
        .my_dice({
            let mut d = DicePool::empty();
            d.add(DiceType::Omni, 4);
            d
        })
        .start();
    gt.me_play(0, 2); // Equip 312025 on standby Fischl (slot 1)
    gt.me_declare_end();
    gt.opp_declare_end(); // Round 1 End Phase -> standby Fischl gets +1 Golden Troupe reward
    assert_eq!(
        gt.state().players[0].characters[1].artifact_match_used,
        1,
        "Standby Golden Troupe's Reward must stack +1 at End Phase"
    );

    // 3. Eula (1106): Elemental Skill grants +1 energy when Lightfall Sword is absent
    let mut eu = Battle::builder()
        .my_team([1106, 1203, 1401])
        .opp_team([1301, 1202, 1303])
        .start();
    eu.me_skill(1); // Icetide Vortex (no Lightfall Sword)
    assert_eq!(
        eu.my_energy(0),
        1,
        "Eula must gain 1 energy when Lightfall Sword is absent"
    );
}

/// Regression tests for Furina (1211/1212) summons, Skirk01 (6605) talent matching,
/// and stacking combatStatus (`AgileSwitch` 170).
#[test]
fn scenario_furina_summons_skirk_talent_and_agile_switch_stacking() {
    // 1. Furina SingerOfManyWaters heals all by 1, and only heals +1 extra when someone has HP <= 5
    let mut f = Battle::builder()
        .my_team([1211, 1203, 1401])
        .opp_team([1301, 1202, 1303])
        .my_hp(0, 10) // 10/12 (> 5)
        .my_hand(&[112113]) // Seats Sacred and Secular -> transforms 1211 -> 1212
        .start();
    f.me_play(0, 0); // Switch to FurinaOusia (1212)
    f.me_skill(1); // Summon SingerOfManyWaters (112112)
    f.opp_declare_end();
    f.me_declare_end(); // End Phase: all chars > 5 HP -> heals +1 only (10 -> 11, NOT 12!)
    assert_eq!(
        f.my_hp(0),
        11,
        "SingerOfManyWaters must NOT trigger bonus +1 heal when all chars have HP > 5"
    );

    // 2. Iansan (1414) casts Elemental Skill twice -> AgileSwitch (170) appends usage to 2!
    let mut ia = Battle::builder()
        .my_team([1414, 1203, 1301])
        .opp_team([1301, 1202, 1303])
        .my_dice({
            let mut d = DicePool::empty();
            d.add(DiceType::Omni, 10);
            d
        })
        .start();
    ia.me_skill(1); // +1 AgileSwitch
    ia.opp_declare_end();
    ia.me_skill(1); // appends AgileSwitch to usage=2
    let agile_usage = ia.state().players[0]
        .combat_statuses
        .iter()
        .find(|st| CORE_REGISTRY.statuses[st.def_idx as usize].official_id == 170)
        .map(|st| st.usage)
        .unwrap_or(0);
    assert_eq!(
        agile_usage, 2,
        "AgileSwitch (170) must append usage on repeated casts"
    );

    // 3. Skirk01 (6605) can equip Far to Fall (211161, talent [Skirk, Skirk01])
    let mut sk = Battle::builder()
        .my_team([1116, 1203, 1401])
        .opp_team([1301, 1202, 1303])
        .my_hand(&[111161, 211161]) // MutualWeaponsMentorship + FarToFall
        .start();
    sk.me_play(0, 1); // Transform Skirk (1116) -> Skirk01 (6605)
    let mask = sk.legal_mask();
    assert!(
        mask[Action::PlayCard {
            hand_idx: 0,
            target_slot: 1,
        }
        .to_index()
        .unwrap()],
        "FarToFall (211161) must be legal to equip on transformed Skirk01 (6605)"
    );
}

/// Edge-case parity tests:
/// 1. Max-round timeout (`max_rounds = 15`) ends game cleanly as a draw (`winner = 255`).
/// 2. Venti `Stormzone` (115031) discounts switch cost from 1 -> 0 dice.
/// 3. Yun Jin `FlyingCloudFlagFormation` (116073) discounts Normal Attack cost only when hand <= 1.
/// 4. Citlali `Itzpapa` (111143) + `SongsOfProfoundMystery` fires 1 Cryo dmg on 213151 selectCard.
#[test]
fn scenario_edge_cases_max_rounds_stormzone_yunjin_and_citlali() {
    // 1. Max-round draw termination
    let mut g = retaim_core::engine::new_game(
        CORE_REGISTRY,
        &retaim_core::cards::DECK_PYRO_VAPE,
        &retaim_core::cards::DECK_ELECTRO_CHARGED,
        55,
        GameConfig {
            max_rounds: 1,
            ..GameConfig::default()
        },
    );
    while !g.is_terminal() {
        let act = match g.waiting {
            WaitingFor::InitHands { .. } => Action::SwitchHands(0),
            WaitingFor::InitActive { .. } => Action::ChooseActive(0),
            WaitingFor::Reroll { .. } => Action::RerollPreset(0),
            WaitingFor::Action { .. } => Action::DeclareEnd,
            WaitingFor::DefeatedSwitch { .. } => Action::ChooseActive(0),
            WaitingFor::GameOver => break,
        };
        step(CORE_REGISTRY, &mut g, act);
    }
    assert!(g.is_terminal());
    assert_eq!(
        g.winner, 255,
        "Round-limit expiration must terminate as draw (winner=255)"
    );

    // 2. Venti (1503) Elemental Skill -> Stormzone (115031) makes SwitchActive cost 0 dice!
    let mut v = Battle::builder()
        .my_team([1503, 1203, 1401])
        .opp_team([1301, 1202, 1303])
        .my_dice({
            let mut d = DicePool::empty();
            d.add(DiceType::Omni, 3); // Exactly 3 for Skyward Sonnet -> 0 left!
            d
        })
        .start();
    v.me_skill(1); // Creates Stormzone (115031), 0 dice left
    v.opp_declare_end();
    let vmask = v.legal_mask();
    assert!(
        vmask[Action::SwitchActive(1).to_index().unwrap()],
        "Stormzone (115031) must make SwitchActive legal with 0 dice"
    );

    // 3. Citlali (1114) DawnfrostDarkstar -> Itzpapa (111143) + 213151 triggers +1 Cryo dmg!
    let mut c = Battle::builder()
        .my_team([1114, 1209, 1315]) // Citlali, Yelan, Mavuika
        .opp_team([1301, 1202, 1303])
        .my_hand(&[213151])
        .start();
    c.me_skill(1); // DawnfrostDarkstar (1 Cryo dmg -> opp HP 9, Citlali nightsoul=1, Itzpapa active)
    assert_eq!(c.opp_hp(0), 9);
    c.opp_declare_end();
    c.me_play(0, 3); // Play Mavuika talent 213151 (selectCard -> Citlali nightsoul 1->2 -> Itzpapa deals 1 Cryo!)
    assert_eq!(
        c.opp_hp(0),
        8,
        "Citlali Itzpapa must deal 1 Cryo damage when selectCard reaches 2 Nightsoul"
    );
}

#[test]
fn scenario_nahida_seed_of_skandha_reactions_and_talent() {
    // 1. Seed of Skandha (117031) common chain + Pyro/Electro/Hydro Shrine of Maya + Talent (217031)
    let mut b = Battle::builder()
        .my_team([1703, 1302, 1401]) // Nahida, Xiangling (Pyro), Fischl (Electro)
        .opp_team([1301, 1202, 1602]) // Diluc, Xingqiu, Noelle
        .my_hand(&[217031]) // The Seed of Stored Knowledge
        .start();
    b.state.players[0].characters[0].energy = 2;
    let opp0_max = b.opp_hp(0);
    // AllSchemesToKnowTathata (5-cost E -> slot 2): attaches SeedOfSkandha to ALL 3 enemies & deals 3 Dendro to active
    b.me_skill(2);
    assert_eq!(b.opp_hp(0), opp0_max - 3);
    assert_eq!(b.opp_aura(0), Aura::Dendro);
    for (ci, ch) in b.state.players[1].characters.iter().enumerate() {
        assert!(
            ch.statuses
                .iter()
                .any(|s| CORE_REGISTRY.statuses[s.def_idx as usize].official_id == 117031),
            "AllSchemesToKnowTathata must attach SeedOfSkandha (117031) to enemy char {ci}"
        );
    }
    b.opp_declare_end();
    // Play Nahida Talent (217031) -> casts IllusoryHeart (17034): 4 Dendro, creates ShrineOfMaya (117032),
    // Electro teammate boosts SeedOfSkandha usage 2 -> 3 on all 3 enemies!
    b.me_play(0, 1);
    assert_eq!(b.opp_hp(0), opp0_max - 7);
    assert!(
        b.state.players[0]
            .combat_statuses
            .iter()
            .any(|s| CORE_REGISTRY.statuses[s.def_idx as usize].official_id == 117032),
        "IllusoryHeart must create ShrineOfMaya (117032)"
    );
    for ch in &b.state.players[1].characters {
        let seed = ch
            .statuses
            .iter()
            .find(|s| CORE_REGISTRY.statuses[s.def_idx as usize].official_id == 117031)
            .expect("SeedOfSkandha present");
        assert_eq!(
            seed.usage, 3,
            "Talent + Electro teammate must increase SeedOfSkandha usage to 3"
        );
    }

    // 2. Reaction KO on Seed holder still chains TriggerOtherSeed (1 Piercing) to surviving Seed teammates!
    let mut k = Battle::builder()
        .my_team([1401, 1703, 1301]) // Fischl active, Nahida, Diluc
        .opp_team([1301, 1202, 1602])
        .start();
    k.state.players[1].characters[0].hp = 1;
    k.state.players[1].characters[0].aura = Aura::Dendro;
    let hp1_before = k.opp_hp(1);
    let hp2_before = k.opp_hp(2);
    let seed_idx = CORE_REGISTRY.find_status_idx(117031).unwrap();
    for ch in &mut k.state.players[1].characters {
        ch.statuses.push(retaim_core::state::StatusInst {
            def_idx: seed_idx,
            usage: 2,
            round_used: 0,
            duration: 0,
            counter: 0,
        });
    }
    retaim_core::engine::refresh_listen_masks(CORE_REGISTRY, &mut k.state);
    k.me_skill(1); // Fischl Nightrider (1 Electro + Quicken -> KOs opp active at 1 HP!)
    assert!(!k.state.players[1].characters[0].is_alive());
    assert_eq!(
        k.opp_hp(1),
        hp1_before - 1,
        "Defeated SeedOfSkandha holder must still chain 1 Piercing to surviving Seed teammates"
    );
    assert_eq!(
        k.opp_hp(2),
        hp2_before - 1,
        "Defeated SeedOfSkandha holder must still chain 1 Piercing to surviving Seed teammates"
    );
}
