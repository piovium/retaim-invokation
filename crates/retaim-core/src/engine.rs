// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation synchronous Genius Invokation TCG engine supporting the full 2,023-entry
// GTS-transpiled registry (157 characters, 612 skills, 640 action cards, 112 summons, 502 statuses).

use crate::action::{ACTION_SPACE_SIZE, Action, ActionBuf};
use crate::card_def::{
    CardPlayFilter, CardTargetKind, DrawFilter, EffectOp, Registry, TriggerKind, event_mask,
};
use crate::cards::{CARD_TIMMIE, CHAR_MONA, CORE_REGISTRY, DeckSpec};
use crate::dice::{DiceCost, DicePool};
use crate::fixed_vec::FixedVec;
use crate::reaction::{reaction_bonus_damage, resolve_reaction};
use crate::rng::MinStdRng;
use crate::state::{
    GameConfig, GameState, HandCard, HistoryEntry, MAX_CHARS, MAX_HANDS, MAX_HISTORY, MAX_PILE,
    MAX_SUMMONS, MAX_SUPPORTS, PendingPostSkill, PlayerState, StatusInst, SummonInst, SupportInst,
    WaitingFor, default_char, history_kind, special_flag,
};
use crate::types::{
    Aura, CardKind, DamageType, DefIdx, DiceType, EquipmentSlot, INVALID_DEF, OfficialId, Phase,
    PlungingStatus, Reaction, SkillType,
};

const INITIAL_HANDS: usize = 5;
const INITIAL_DICE: u8 = 8;

/// Result of a single synchronous `step()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepOutcome {
    pub terminal: bool,
    /// Winner: 0, 1, or 255 (ongoing or draw).
    pub winner: u8,
}

/// Create a new match from two `DeckSpec`s against any `Registry`.
pub fn new_game(
    reg: &Registry,
    deck0: &DeckSpec,
    deck1: &DeckSpec,
    seed: u32,
    config: GameConfig,
) -> GameState {
    new_game_from_ids(
        reg,
        &deck0.characters,
        &deck0.cards,
        &deck1.characters,
        &deck1.cards,
        seed,
        config,
    )
}

/// Create a new match from raw official character/card IDs (compatible with any official deck).
pub fn new_game_from_ids(
    reg: &Registry,
    chars0: &[OfficialId; 3],
    cards0: &[OfficialId],
    chars1: &[OfficialId; 3],
    cards1: &[OfficialId],
    seed: u32,
    config: GameConfig,
) -> GameState {
    let mut rng = MinStdRng::new(seed);
    let p0 = init_player(reg, chars0, cards0, &mut rng);
    let p1 = init_player(reg, chars1, cards1, &mut rng);

    let host = config.host_who & 1;
    let mut state = GameState {
        config,
        rng,
        phase: Phase::InitHands,
        round: 0,
        current_turn: host,
        first_end_player: 255,
        winner: 255,
        waiting: WaitingFor::InitHands { who: host },
        pending_post_skill: None,
        end_phase_order_idx: 0,
        end_phase_summon_idx: 0,
        end_phase_summon_limit: 0,
        players: [p0, p1],
        history: [HistoryEntry::default(); MAX_HISTORY],
        history_head: 0,
        history_len: 0,
        step_count: 0,
    };

    draw_cards(&mut state.players[0], INITIAL_HANDS);
    draw_cards(&mut state.players[1], INITIAL_HANDS);
    state
}

/// Information-set consistent determinization for Belief-PUCT / ISMCTS search.
///
/// Preserves every piece of public information and `observer`'s own hand, while randomly
/// re-dealing opponent's unobserved `hands ∪ pile`, shuffling `observer`'s own deck order,
/// and reseeding RNG so search never cheats by peeking at hidden cards or future rolls.
pub fn determinize_for_observer(state: &GameState, observer: u8, rng: &mut MinStdRng) -> GameState {
    let mut det = *state;
    let me = (observer & 1) as usize;
    let opp = me ^ 1;

    // 1. Shuffle opponent's hidden cards (hands ∪ pile) preserving exact hand_len and pile_len
    let opp_hand_len = det.players[opp].hands.len();
    let opp_pile_len = det.players[opp].pile.len();
    let total_opp = opp_hand_len + opp_pile_len;
    if total_opp > 1 {
        let mut pool = [INVALID_DEF; MAX_HANDS + MAX_PILE];
        for (i, hc) in det.players[opp].hands.as_slice().iter().enumerate() {
            pool[i] = hc.def_idx;
        }
        for (i, &cid) in det.players[opp].pile.as_slice().iter().enumerate() {
            pool[opp_hand_len + i] = cid;
        }
        rng.shuffle(&mut pool[..total_opp]);
        det.players[opp].hands.clear();
        for &cid in &pool[..opp_hand_len] {
            det.players[opp].hands.push(HandCard {
                def_idx: cid,
                cost_delta: 0,
                conductive: 0,
            });
        }
        det.players[opp].pile.clear();
        for &cid in &pool[opp_hand_len..total_opp] {
            det.players[opp].pile.push(cid);
        }
    }

    // 2. Shuffle observer's own draw pile so search cannot peek at topdecks
    rng.shuffle(det.players[me].pile.as_mut_slice());

    // 3. Reseed RNG for independent future dice rolls
    let new_seed = rng.next_u32().max(1);
    det.rng = MinStdRng::new(new_seed);
    det
}

fn init_player(
    reg: &Registry,
    chars: &[OfficialId; 3],
    cards: &[OfficialId],
    rng: &mut MinStdRng,
) -> PlayerState {
    let mut p = PlayerState::default();
    let mut listen_mask = 0u64;
    for (i, &char_id) in chars.iter().enumerate() {
        let def_idx = reg
            .find_character_idx(char_id)
            .expect("character ID must exist in registry");
        let cdef = &reg.characters[def_idx as usize];
        p.characters[i] = default_char(def_idx, cdef.max_hp, cdef.max_energy);
        listen_mask |= cdef.listen_mask;
        if cdef.official_id == CHAR_AYAKA {
            p.special_flags |= special_flag::HAS_AYAKA;
        } else if cdef.official_id == 1418 {
            p.special_flags |= special_flag::HAS_FLINS;
        }
    }
    p.listen_mask = listen_mask;

    let mut first_talent: DefIdx = INVALID_DEF;
    for &card_id in cards.iter().take(40) {
        if let Some(def_idx) = reg.find_card_idx(card_id) {
            let cd = &reg.cards[def_idx as usize];
            if cd.talent_char_id != 0 {
                if first_talent == INVALID_DEF {
                    first_talent = def_idx;
                } else if def_idx != first_talent {
                    p.has_two_talents_in_deck = true;
                }
            }
            p.pile.push(def_idx);
        }
    }
    rng.shuffle(p.pile.as_mut_slice());

    // Official rule (`game.ts`): Arcane Legend cards are moved to the top (pop-end) of the initial pile
    let len = p.pile.len();
    let mut placed = 0usize;
    for i in (0..len).rev() {
        if placed >= INITIAL_HANDS {
            break;
        }
        let d = p.pile.as_slice()[i];
        if reg.cards[d as usize].is_legend {
            let dst = len - 1 - placed;
            p.pile.as_mut_slice().swap(i, dst);
            placed += 1;
        }
    }

    p
}

#[inline]
fn draw_cards(p: &mut PlayerState, count: usize) {
    for _ in 0..count {
        if let Some(def_idx) = p.pile.pop() {
            if p.hands.len() < MAX_HANDS {
                p.hands.push(HandCard {
                    def_idx,
                    cost_delta: 0,
                    conductive: 0,
                });
            }
        } else {
            break;
        }
    }
}

/// Recompute a player's `listen_mask` and `special_flags` from all active board entities.
pub fn recompute_player_masks(reg: &Registry, p: &mut PlayerState) {
    recompute_listen_mask(reg, p);
}

/// Recompute a player's `listen_mask` and `special_flags` from all active board entities.
fn recompute_listen_mask(reg: &Registry, p: &mut PlayerState) {
    let mut mask = 0u64;
    let mut sflags =
        p.special_flags & (special_flag::HAS_HAND_CONDUCTIVE | special_flag::HAS_MUTUAL_MENTORSHIP);
    for ch in &p.characters {
        if ch.is_alive() {
            let cdef = &reg.characters[ch.def_idx as usize];
            mask |= cdef.listen_mask;
            if cdef.official_id == CHAR_AYAKA {
                sflags |= special_flag::HAS_AYAKA;
            } else if cdef.official_id == 1418 {
                sflags |= special_flag::HAS_FLINS;
            }
            if ch.weapon_idx != INVALID_DEF {
                let wc = &reg.cards[ch.weapon_idx as usize];
                mask |= wc.listen_mask;
                if wc.official_id == 311104 {
                    sflags |= special_flag::HAS_FLOATING_DREAMS;
                }
            }
            if ch.artifact_idx != INVALID_DEF {
                let ac = &reg.cards[ch.artifact_idx as usize];
                mask |= ac.listen_mask;
                match ac.official_id {
                    CARD_GAMBLERS_EARRINGS => sflags |= special_flag::HAS_GAMBLERS,
                    312023 => sflags |= special_flag::HAS_VETERANS_VISAGE,
                    312029 => sflags |= special_flag::HAS_GLADIATOR,
                    312025 | 312026 => {
                        sflags |= special_flag::HAS_GOLDEN_TROUPE;
                        mask |= event_mask::ON_END_PHASE;
                    }
                    _ => {}
                }
                if (ac.listen_mask & event_mask::ON_ROUND_START) != 0 {
                    sflags |= special_flag::HAS_ARTIFACT_ROUND_START;
                }
            }
            if ch.talent_idx != INVALID_DEF {
                let tc = &reg.cards[ch.talent_idx as usize];
                mask |= tc.listen_mask;
                match tc.official_id {
                    CARD_FLOWING_FLAME => sflags |= special_flag::HAS_DILUC_TALENT,
                    216041 => sflags |= special_flag::HAS_ALBEDO_TALENT,
                    212171 => sflags |= special_flag::HAS_COLUMBINA_TALENT,
                    _ => {}
                }
            }
            for st in ch.statuses.iter() {
                let sd = &reg.statuses[st.def_idx as usize];
                mask |= sd.listen_mask;
                match sd.official_id {
                    111162 => sflags |= special_flag::HAS_SEVENPHASE_FLASH,
                    113061 | 113062 => sflags |= special_flag::HAS_EXPLOSIVE_SPARK,
                    _ => {}
                }
                if sd
                    .triggers
                    .iter()
                    .any(|t| matches!(t, TriggerKind::DisableSkill))
                {
                    sflags |= special_flag::HAS_FROZEN_OR_DISABLE;
                }
                if sd.prepare_skill_idx != INVALID_DEF {
                    sflags |= special_flag::HAS_PREPARED_SKILL;
                }
            }
        }
    }
    for s in p.summons.iter() {
        let sd = &reg.summons[s.def_idx as usize];
        mask |= sd.listen_mask;
        if sd.official_id == 116041 {
            sflags |= special_flag::HAS_SOLAR_ISOTOMA;
        }
        if s.def_idx == reg.bountiful_core_idx {
            sflags |= special_flag::HAS_BOUNTIFUL_CORE;
        }
    }
    for sp in p.supports.iter() {
        let sc = &reg.cards[sp.def_idx as usize];
        mask |= sc.listen_mask;
        if sc.official_id == 321003 {
            sflags |= special_flag::HAS_JADE_CHAMBER;
        }
    }
    for st in p.combat_statuses.iter() {
        let sd = &reg.statuses[st.def_idx as usize];
        mask |= sd.listen_mask;
        match sd.official_id {
            300001 => sflags |= special_flag::HAS_ANCIENT_COURTYARD,
            111143 => sflags |= special_flag::HAS_CITLALI_ITZPAPA,
            _ => {}
        }
    }
    p.listen_mask = mask;
    p.special_flags = sflags;
}

#[inline]
fn team_elem_mask(reg: &Registry, p: &PlayerState) -> u8 {
    let mut m = 0u8;
    for ch in &p.characters {
        if ch.is_alive() {
            let elem = reg.characters[ch.def_idx as usize].element;
            if !matches!(elem, DiceType::Unspecified | DiceType::Omni) {
                m |= 1 << elem.idx();
            }
        }
    }
    m
}

#[inline]
fn is_skill_disabled(reg: &Registry, ch: &crate::state::CharacterState) -> bool {
    for st in ch.statuses.iter() {
        if reg.statuses[st.def_idx as usize]
            .triggers
            .iter()
            .any(|t| matches!(t, TriggerKind::DisableSkill))
        {
            return true;
        }
    }
    false
}

/// Check whether a character slot `c` is a legal target for a `CardTargetKind::MyMatchingChar` equipment card.
const SUMMON_LARGE_WIND_SPIRIT: OfficialId = 115011;
const CHAR_AYAKA: OfficialId = 1105;
const CHAR_FISCHL: OfficialId = 1401;
const SKILL_SEARING_ONSLAUGHT: OfficialId = 13012;
const SKILL_DANCE_OF_HAFTKARSVAR: OfficialId = 12082;
const SKILL_STELLAR_RESTORATION: OfficialId = 14032;
const SKILL_PYRONADO: OfficialId = 13023;
const STATUS_PYRONADO: OfficialId = 113022;
const SKILL_SUCROSE_BURST: OfficialId = 15013;
const CARD_FLOWING_FLAME: OfficialId = 213011;
const CARD_STELLAR_PREDATOR: OfficialId = 214011;
const CARD_DOMINANCE_OF_EARTH: OfficialId = 216031;
const CARD_WOLFS_GRAVESTONE: OfficialId = 311303;
const CARD_GAMBLERS_EARRINGS: OfficialId = 312004;
const CARD_LIGHTNING_STILETTO: OfficialId = 114031;

#[inline]
fn trigger_mutual_weapons_mentorship(reg: &Registry, p: &mut PlayerState) {
    if (p.special_flags & special_flag::HAS_MUTUAL_MENTORSHIP) == 0 {
        return;
    }
    let mut i = 0;
    while i < p.hands.len() {
        if reg.cards[p.hands.as_slice()[i].def_idx as usize].official_id == 111161 {
            p.hands.remove(i);
            for ch in &mut p.characters {
                let cid = reg.characters[ch.def_idx as usize].official_id;
                if ch.is_alive() && (cid == 1116 || cid == 6605) {
                    ch.special_energy = ch.special_energy.saturating_add(1).min(7);
                    break;
                }
            }
        } else {
            i += 1;
        }
    }
    p.special_flags &= !special_flag::HAS_MUTUAL_MENTORSHIP;
}

/// Trigger passive switch-in effects (e.g. Kamisato Ayaka Cryo Infusion + Senho +1 normal dmg).
#[inline]
fn on_char_become_active(reg: &Registry, p: &mut PlayerState, char_idx: usize) {
    if (p.special_flags & (special_flag::HAS_AYAKA | special_flag::HAS_MUTUAL_MENTORSHIP)) == 0 {
        return;
    }
    if (p.special_flags & special_flag::HAS_AYAKA) != 0
        && reg.characters[p.characters[char_idx].def_idx as usize].official_id == CHAR_AYAKA
        && p.characters[char_idx].is_alive()
    {
        add_char_status(reg, p, char_idx, reg.ayaka_infusion_idx);
        let already = p.characters[char_idx]
            .statuses
            .iter()
            .any(|s| s.def_idx == reg.ayaka_senho_idx);
        if !already {
            add_char_status(reg, p, char_idx, reg.ayaka_senho_idx);
        }
    }
    trigger_mutual_weapons_mentorship(reg, p);
}

fn card_passes_filter(
    reg: &Registry,
    state: &GameState,
    who: u8,
    cdef: &crate::card_def::CardDef,
) -> bool {
    let p = &state.players[who as usize];
    let opp = &state.players[(who ^ 1) as usize];
    match cdef.play_filter {
        CardPlayFilter::None => true,
        CardPlayFilter::NeedAlive2 => p.alive_count() >= 2,
        CardPlayFilter::NeedActiveEnergyNotFull => {
            let act = p.active();
            act.is_alive() && act.energy < act.max_energy
        }
        CardPlayFilter::NeedCalxsArts => {
            let act = p.active();
            act.is_alive()
                && act.energy < act.max_energy
                && p.characters
                    .iter()
                    .enumerate()
                    .any(|(i, c)| i != p.active_idx as usize && c.is_alive() && c.energy > 0)
        }
        CardPlayFilter::NeedWeaponOrArtifact => p.characters.iter().any(|c| {
            c.is_alive() && (c.weapon_idx != INVALID_DEF || c.artifact_idx != INVALID_DEF)
        }),
        CardPlayFilter::NeedZeroDice => p.dice.total() == 0,
        CardPlayFilter::NeedTwoTalentsR1 => state.round > 1 || p.has_two_talents_in_deck,
        CardPlayFilter::NeedThreeElements => team_elem_mask(reg, p).count_ones() >= 3,
        CardPlayFilter::NeedPyroElectroOnly => {
            let m = team_elem_mask(reg, p);
            let pe = (1u8 << DiceType::Pyro.idx()) | (1u8 << DiceType::Electro.idx());
            m == pe
        }
        CardPlayFilter::NeedDendroReaction => {
            p.combat_statuses
                .iter()
                .any(|s| s.def_idx == reg.dendro_core_idx || s.def_idx == reg.catalyze_field_idx)
                || p.summons.iter().any(|s| {
                    s.def_idx == reg.bountiful_core_idx || s.def_idx == reg.burning_flame_summon_idx
                })
        }
        CardPlayFilter::NeedAllyDefeated => p.has_defeated_this_round,
        CardPlayFilter::NeedEquippedWeapon => p
            .characters
            .iter()
            .any(|c| c.is_alive() && c.weapon_idx != INVALID_DEF),
        CardPlayFilter::NeedEquippedArtifact => p
            .characters
            .iter()
            .any(|c| c.is_alive() && c.artifact_idx != INVALID_DEF),
        CardPlayFilter::NeedEquippedTechnique => false,
        CardPlayFilter::NeedMySummon => !p.summons.is_empty(),
        CardPlayFilter::NeedOppSummon => !opp.summons.is_empty(),
        CardPlayFilter::NeedTwoTotalSummons => p.summons.len() + opp.summons.len() >= 2,
        CardPlayFilter::NeedMySupport => !p.supports.is_empty(),
        CardPlayFilter::NeedOppEntities4 => opp.summons.len() + opp.supports.len() >= 4,
        CardPlayFilter::NeedOppHandsGt5 => opp.hands.len() > 5,
        CardPlayFilter::NeedAnyEnergyNotFull => p
            .characters
            .iter()
            .any(|c| c.is_alive() && c.energy < c.max_energy),
        CardPlayFilter::NeedAnyInjured => {
            p.characters.iter().any(|c| c.is_alive() && c.hp < c.max_hp)
        }
        CardPlayFilter::NeedSameAttrPair => {
            let mut elems = [0u8; 8];
            let mut weapons = [0u8; 6];
            let mut nations = [0u8; 8];
            let mut ok = false;
            for ch in &p.characters {
                let cd = &reg.characters[ch.def_idx as usize];
                let ei = cd.element.idx();
                if ei < 8 {
                    elems[ei] += 1;
                    if elems[ei] >= 2 {
                        ok = true;
                    }
                }
                for (w, wc) in weapons.iter_mut().enumerate() {
                    if (cd.tags & (1 << w)) != 0 {
                        *wc += 1;
                        if *wc >= 2 {
                            ok = true;
                        }
                    }
                }
                for (n, nc) in nations.iter_mut().enumerate() {
                    if (cd.tags & (1 << (8 + n))) != 0 {
                        *nc += 1;
                        if *nc >= 2 {
                            ok = true;
                        }
                    }
                }
            }
            ok
        }
        CardPlayFilter::NeedTargetNoNightsoul => true,
    }
}

fn compute_card_cost_for_target(
    reg: &Registry,
    p: &PlayerState,
    hc: HandCard,
    target_slot: u8,
) -> DiceCost {
    let cdef = &reg.cards[hc.def_idx as usize];
    let mut cost = cdef.cost;
    if hc.cost_delta < 0 {
        cost = cost.reduce((-hc.cost_delta) as u8, false);
    }
    // Artifact talent cost reduction (e.g. Thundering Fury / Witch's Scorching Hat on Talent cards)
    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) != 0
        && (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && target_slot >= 1
        && (target_slot as usize) <= MAX_CHARS
    {
        let ch = &p.characters[(target_slot - 1) as usize];
        if ch.artifact_idx != INVALID_DEF {
            for tr in reg.cards[ch.artifact_idx as usize].ongoing_triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_talent: true,
                    elem_filter,
                    cost_reduction,
                    per_round_limit,
                    ..
                } = *tr
                    && (per_round_limit == 0 || ch.artifact_round_used < per_round_limit)
                    && (elem_filter == DiceType::Unspecified || cost.elem_type == elem_filter)
                    && cost.elem_count > 0
                {
                    cost = cost.reduce(cost_reduction, false);
                    break;
                }
            }
        }
    }
    // Ancient Courtyard (In Effect, 300001): next weapon or artifact costs 2 less Omni
    if (p.special_flags & special_flag::HAS_ANCIENT_COURTYARD) != 0
        && cdef.kind == CardKind::Equipment
        && matches!(
            cdef.equipment_slot,
            EquipmentSlot::Weapon | EquipmentSlot::Artifact
        )
    {
        cost = cost.reduce(2, false);
    }
    cost
}

fn consume_card_cost_modifiers(
    reg: &Registry,
    p: &mut PlayerState,
    cdef: &crate::card_def::CardDef,
    target_slot: u8,
) {
    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 {
        return;
    }
    if (p.special_flags & special_flag::HAS_ANCIENT_COURTYARD) != 0
        && cdef.kind == CardKind::Equipment
        && matches!(
            cdef.equipment_slot,
            EquipmentSlot::Weapon | EquipmentSlot::Artifact
        )
        && let Some(pos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 300001)
    {
        p.combat_statuses.remove(pos);
        recompute_listen_mask(reg, p);
    }
    if (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && target_slot >= 1
        && (target_slot as usize) <= MAX_CHARS
    {
        let ch = &mut p.characters[(target_slot - 1) as usize];
        if ch.artifact_idx != INVALID_DEF {
            for tr in reg.cards[ch.artifact_idx as usize].ongoing_triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_talent: true,
                    elem_filter,
                    per_round_limit,
                    ..
                } = *tr
                    && (per_round_limit == 0 || ch.artifact_round_used < per_round_limit)
                    && (elem_filter == DiceType::Unspecified || cdef.cost.elem_type == elem_filter)
                    && cdef.cost.elem_count > 0
                {
                    ch.artifact_round_used += 1;
                    break;
                }
            }
        }
    }
}

fn char_matches_equipment(
    reg: &Registry,
    p: &PlayerState,
    char_idx: usize,
    card_def: &crate::card_def::CardDef,
) -> bool {
    let ch = &p.characters[char_idx];
    if !ch.is_alive() {
        return false;
    }
    let ch_def = &reg.characters[ch.def_idx as usize];
    if card_def.weapon_tag != 0 && (ch_def.tags & card_def.weapon_tag) == 0 {
        return false;
    }
    if card_def.talent_char_id != 0 {
        let ch_id = ch_def.official_id;
        let matches_talent = ch_id == card_def.talent_char_id
            || (card_def.talent_char_id == 1116 && ch_id == 6605)
            || (card_def.talent_char_id == 1211 && ch_id == 1212);
        if !matches_talent {
            return false;
        }
        // Combat-action equipment talent requires active non-frozen character;
        // Lightning Stiletto (Event) can target any alive non-frozen Keqing.
        if !card_def.is_fast {
            if is_skill_disabled(reg, ch) {
                return false;
            }
            if card_def.kind == CardKind::Equipment && p.active_idx as usize != char_idx {
                return false;
            }
        }
    }
    !(card_def.play_filter == CardPlayFilter::NeedTargetNoNightsoul
        && ch
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].is_nightsoul))
}

fn compute_switch_modifiers(reg: &Registry, p: &PlayerState) -> (DiceCost, bool) {
    let mut cost = DiceCost::ONE_VOID;
    let mut fast = false;
    if (p.listen_mask & (event_mask::MODIFY_ACTION_COST | event_mask::MODIFY_ACTION_FAST)) == 0 {
        return (cost, fast);
    }

    let active_def = &reg.characters[p.active().def_idx as usize];
    if active_def.official_id == CHAR_MONA && !p.mona_passive_used {
        fast = true;
    }

    for st in p.combat_statuses.iter() {
        for tr in reg.statuses[st.def_idx as usize].triggers {
            if let TriggerKind::ModifySwitch {
                cost_reduction,
                make_fast,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || st.round_used < per_round_limit)
            {
                if cost_reduction > 0 {
                    cost = cost.reduce(cost_reduction, false);
                }
                if make_fast {
                    fast = true;
                }
            }
        }
    }

    for sp in p.supports.iter() {
        for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifySwitch {
                cost_reduction,
                make_fast,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || sp.round_used < per_round_limit)
            {
                if cost_reduction > 0 {
                    cost = cost.reduce(cost_reduction, false);
                }
                if make_fast {
                    fast = true;
                }
            }
        }
    }

    if (p.special_flags & special_flag::HAS_SOLAR_ISOTOMA) != 0 {
        for sm in p.summons.iter() {
            if reg.summons[sm.def_idx as usize].official_id == 116041 && sm.round_used == 0 {
                fast = true;
            }
        }
    }

    (cost, fast)
}

fn consume_switch_modifiers(reg: &Registry, p: &mut PlayerState) -> (DiceCost, bool) {
    let mut cost = DiceCost::ONE_VOID;
    let mut fast = false;
    if (p.listen_mask & (event_mask::MODIFY_ACTION_COST | event_mask::MODIFY_ACTION_FAST)) == 0 {
        return (cost, fast);
    }

    let active_def_id = reg.characters[p.active().def_idx as usize].official_id;
    if active_def_id == CHAR_MONA && !p.mona_passive_used {
        fast = true;
        p.mona_passive_used = true;
    }

    let mut removed_any = false;
    let mut i = 0;
    while i < p.combat_statuses.len() {
        let st = p.combat_statuses.as_slice()[i];
        let mut remove = false;
        for tr in reg.statuses[st.def_idx as usize].triggers {
            if let TriggerKind::ModifySwitch {
                cost_reduction,
                make_fast,
                per_round_limit,
                consume_usage,
            } = *tr
                && (per_round_limit == 0 || st.round_used < per_round_limit)
            {
                let mut triggered = false;
                if cost_reduction > 0 && cost.total_dice() > 0 {
                    cost = cost.reduce(cost_reduction, false);
                    triggered = true;
                }
                if make_fast && !fast {
                    fast = true;
                    triggered = true;
                }
                if triggered {
                    let st_mut = p.combat_statuses.get_mut(i).unwrap();
                    st_mut.round_used += 1;
                    if consume_usage {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    break;
                }
            }
        }
        if remove {
            p.combat_statuses.remove(i);
            removed_any = true;
        } else {
            i += 1;
        }
    }

    for sp in p.supports.iter_mut() {
        for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifySwitch {
                cost_reduction,
                make_fast,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || sp.round_used < per_round_limit)
            {
                let mut triggered = false;
                if cost_reduction > 0 && cost.total_dice() > 0 {
                    cost = cost.reduce(cost_reduction, false);
                    triggered = true;
                }
                if make_fast && !fast {
                    fast = true;
                    triggered = true;
                }
                if triggered {
                    sp.round_used += 1;
                }
            }
        }
    }

    if !fast && (p.special_flags & special_flag::HAS_SOLAR_ISOTOMA) != 0 {
        for sm in p.summons.iter_mut() {
            if reg.summons[sm.def_idx as usize].official_id == 116041 && sm.round_used == 0 {
                fast = true;
                sm.round_used += 1;
                break;
            }
        }
    }

    if removed_any {
        recompute_listen_mask(reg, p);
    }
    (cost, fast)
}

/// Compute effective skill cost (handles food buffs + equipped artifacts/talents).
#[inline]
fn compute_skill_cost(
    reg: &Registry,
    p: &PlayerState,
    sdef: &crate::card_def::SkillDef,
) -> DiceCost {
    const SKILL_COST_FLAGS: u32 = special_flag::HAS_DILUC_TALENT
        | special_flag::HAS_SEVENPHASE_FLASH
        | special_flag::HAS_ALBEDO_TALENT
        | special_flag::HAS_GLADIATOR
        | special_flag::HAS_EXPLOSIVE_SPARK
        | special_flag::HAS_GOLDEN_TROUPE;
    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0
        && (p.special_flags & SKILL_COST_FLAGS) == 0
    {
        return sdef.cost;
    }
    let mut cost = sdef.cost;
    let active = p.active();

    // Fast-path bitmask check skips all 6 special skill-cost hooks in 1 CPU cycle when absent
    if (p.special_flags & SKILL_COST_FLAGS) != 0 {
        // Diluc Flowing Flame (213011): 2nd & 3rd Searing Onslaught per round cost 1 less Pyro
        if (p.special_flags & special_flag::HAS_DILUC_TALENT) != 0
            && sdef.official_id == SKILL_SEARING_ONSLAUGHT
            && active.talent_idx != INVALID_DEF
            && reg.cards[active.talent_idx as usize].official_id == CARD_FLOWING_FLAME
            && matches!(active.elem_skill_used_round, 1 | 2)
            && cost.elem_type == DiceType::Pyro
            && cost.elem_count > 0
        {
            cost = cost.reduce(1, false);
        }

        // Golden Troupe's Reward (312025) / Golden Troupe (312026): Elemental skill deducts stored reward dice
        if (p.special_flags & special_flag::HAS_GOLDEN_TROUPE) != 0
            && sdef.skill_type == SkillType::Elemental
            && active.artifact_idx != INVALID_DEF
            && matches!(
                reg.cards[active.artifact_idx as usize].official_id,
                312025 | 312026
            )
            && active.artifact_match_used > 0
        {
            let deduct = active.artifact_match_used.min(cost.total_dice());
            cost = cost.reduce(deduct, false);
        }

        if sdef.skill_type == SkillType::Normal {
            // Skirk SevenphaseFlash (111162): normal attacks deduct min(2, special_energy) void dice
            if (p.special_flags & special_flag::HAS_SEVENPHASE_FLASH) != 0
                && active.special_energy > 0
                && active
                    .statuses
                    .iter()
                    .any(|st| reg.statuses[st.def_idx as usize].official_id == 111162)
            {
                let deduct = active.special_energy.min(2);
                cost = cost.reduce(deduct, true);
            }

            // Albedo Descent of Divinity (216041): plunging attack costs 1 less Void while Solar Isotoma is on field
            if (p.special_flags
                & (special_flag::HAS_ALBEDO_TALENT | special_flag::HAS_SOLAR_ISOTOMA))
                == (special_flag::HAS_ALBEDO_TALENT | special_flag::HAS_SOLAR_ISOTOMA)
                && p.plunging == PlungingStatus::Eligible
            {
                cost = cost.reduce(1, true);
            }

            // Gladiator's Triumphus (312029): normal attack costs 1 less Omni when hands <= 2 (once/round)
            if (p.special_flags & special_flag::HAS_GLADIATOR) != 0
                && p.hands.len() <= 2
                && active.artifact_idx != INVALID_DEF
                && reg.cards[active.artifact_idx as usize].official_id == 312029
                && active.artifact_round_used == 0
            {
                cost = cost.reduce(1, false);
            }

            // Klee Explosive Spark (113061/113062): Charged Attack (normal with even dice) costs 1 less Pyro
            if (p.special_flags & special_flag::HAS_EXPLOSIVE_SPARK) != 0
                && p.dice.total().is_multiple_of(2)
                && ((cost.elem_type == DiceType::Pyro && cost.elem_count > 0) || cost.void > 0)
                && active.statuses.iter().any(|st| {
                    matches!(
                        reg.statuses[st.def_idx as usize].official_id,
                        113061 | 113062
                    )
                })
            {
                cost = cost.reduce_elem(DiceType::Pyro, 1);
            }
        }
    }

    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 {
        return cost;
    }

    // Artifact skill cost reduction (e.g. Witch's Scorching Hat / Thundering Fury, once per round).
    // Official GI-TCG `canDeductCostOfType(E)`: matches `elem_type == E` OR `void > 0`!
    if active.artifact_idx != INVALID_DEF {
        for tr in reg.cards[active.artifact_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                elem_filter,
                cost_reduction,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || active.artifact_round_used < per_round_limit)
            {
                if elem_filter == DiceType::Unspecified {
                    cost = cost.reduce(cost_reduction, false);
                    break;
                } else if (cost.elem_type == elem_filter && cost.elem_count > 0) || cost.void > 0 {
                    cost = cost.reduce_elem(elem_filter, cost_reduction);
                    break;
                }
            }
        }
    }

    // Character & combat status cost reduction (Northern Smoked Chicken, FlyingCloudFlagFormation, WindsOfHarmony, etc.)
    if sdef.skill_type == SkillType::Normal {
        for st in active.statuses.iter() {
            for tr in reg.statuses[st.def_idx as usize].triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    cost_reduction,
                    ..
                } = *tr
                {
                    cost = cost.reduce(cost_reduction, true);
                }
            }
        }
        for st in p.combat_statuses.iter() {
            let sdef_st = &reg.statuses[st.def_idx as usize];
            if sdef_st.official_id == 116073 && p.hands.len() > 1 {
                continue;
            }
            for tr in sdef_st.triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    cost_reduction,
                    ..
                } = *tr
                {
                    cost = cost.reduce(cost_reduction, false);
                }
            }
        }
    }
    cost
}

fn consume_skill_cost_modifiers(
    reg: &Registry,
    p: &mut PlayerState,
    skill_type: SkillType,
    base_cost: DiceCost,
) {
    if skill_type == SkillType::Elemental
        && (p.special_flags & special_flag::HAS_GOLDEN_TROUPE) != 0
    {
        let act = p.active_mut();
        if act.artifact_idx != INVALID_DEF
            && matches!(
                reg.cards[act.artifact_idx as usize].official_id,
                312025 | 312026
            )
            && act.artifact_match_used > 0
        {
            let deduct = act.artifact_match_used.min(base_cost.total_dice());
            act.artifact_match_used -= deduct;
        }
    }
    // Skirk SevenphaseFlash (111162) & Gladiator's Triumphus (312029)
    if skill_type == SkillType::Normal
        && (p.special_flags & (special_flag::HAS_SEVENPHASE_FLASH | special_flag::HAS_GLADIATOR))
            != 0
    {
        let sf = p.special_flags;
        let hands_len = p.hands.len();
        let act = p.active_mut();
        if (sf & special_flag::HAS_SEVENPHASE_FLASH) != 0
            && act.special_energy > 0
            && act
                .statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 111162)
        {
            let deduct = act.special_energy.min(2);
            act.special_energy -= deduct;
        }
        if (sf & special_flag::HAS_GLADIATOR) != 0
            && hands_len <= 2
            && act.artifact_idx != INVALID_DEF
            && reg.cards[act.artifact_idx as usize].official_id == 312029
            && act.artifact_round_used == 0
        {
            act.artifact_round_used += 1;
        }
    }
    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 {
        return;
    }
    let active = p.active_mut();
    if active.artifact_idx != INVALID_DEF {
        for tr in reg.cards[active.artifact_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                elem_filter,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || active.artifact_round_used < per_round_limit)
                && (elem_filter == DiceType::Unspecified
                    || (base_cost.elem_type == elem_filter && base_cost.elem_count > 0)
                    || base_cost.void > 0)
            {
                active.artifact_round_used += 1;
                break;
            }
        }
    }

    let mut removed_any = false;
    if skill_type == SkillType::Normal {
        let mut i = 0;
        while i < active.statuses.len() {
            let st = active.statuses.as_slice()[i];
            let mut remove = false;
            for tr in reg.statuses[st.def_idx as usize].triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    consume_usage: true,
                    ..
                } = *tr
                {
                    let st_mut = active.statuses.get_mut(i).unwrap();
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                    break;
                }
            }
            if remove {
                active.statuses.remove(i);
                removed_any = true;
            } else {
                i += 1;
            }
        }
        let hands_len = p.hands.len();
        let mut ci = 0;
        while ci < p.combat_statuses.len() {
            let st = p.combat_statuses.as_slice()[ci];
            let sdef_st = &reg.statuses[st.def_idx as usize];
            if sdef_st.official_id == 116073 && hands_len > 1 {
                ci += 1;
                continue;
            }
            let mut remove = false;
            for tr in sdef_st.triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    consume_usage: true,
                    ..
                } = *tr
                {
                    let st_mut = p.combat_statuses.get_mut(ci).unwrap();
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                    break;
                }
            }
            if remove {
                p.combat_statuses.remove(ci);
                removed_any = true;
            } else {
                ci += 1;
            }
        }
    }
    if removed_any {
        recompute_listen_mask(reg, p);
    }
}

#[inline]
pub fn reroll_preset_to_keep_mask(reg: &Registry, p: &PlayerState, preset: u8) -> u8 {
    let active_elem = reg.characters[p.active().def_idx as usize].element;
    let active_bit = 1u8 << active_elem.idx();
    let team_mask = team_elem_mask(reg, p);
    match preset {
        0 => 0x7F,
        1 => active_bit,
        2 => team_mask,
        3 => {
            let mut m = team_mask;
            for idx in 0..7 {
                if p.dice.count_idx(idx) >= 2 {
                    m |= 1 << idx;
                }
            }
            m
        }
        4 => {
            active_bit
                | (1 << reg.characters[p.characters[0].def_idx as usize]
                    .element
                    .idx())
        }
        5 => {
            active_bit
                | (1 << reg.characters[p.characters[1].def_idx as usize]
                    .element
                    .idx())
        }
        6 => {
            active_bit
                | (1 << reg.characters[p.characters[2].def_idx as usize]
                    .element
                    .idx())
        }
        7..=13 => 1u8 << (preset - 7),
        _ => team_mask,
    }
}

/// Populate `out` with all legal actions for the current decision point (zero allocation).
pub fn legal_actions(reg: &Registry, state: &GameState, out: &mut ActionBuf) {
    out.clear();
    match state.waiting {
        WaitingFor::GameOver => {}
        WaitingFor::InitHands { .. } => {
            for mask in 0..32u8 {
                out.push(Action::SwitchHands(mask));
            }
        }
        WaitingFor::InitActive { .. } => {
            for idx in 0..MAX_CHARS as u8 {
                out.push(Action::ChooseActive(idx));
            }
        }
        WaitingFor::DefeatedSwitch { who, .. } => {
            let p = &state.players[who as usize];
            for idx in 0..MAX_CHARS as u8 {
                if p.characters[idx as usize].is_alive() {
                    out.push(Action::ChooseActive(idx));
                }
            }
        }
        WaitingFor::Reroll { who, .. } => {
            let p = &state.players[who as usize];
            let mut seen = 0u128;
            let mut present_mask = 0u8;
            for idx in 0..7 {
                if p.dice.count_idx(idx) > 0 {
                    present_mask |= 1 << idx;
                }
            }
            for preset in 0..14u8 {
                let bit = 1u128 << (reroll_preset_to_keep_mask(reg, p, preset) & present_mask);
                if (seen & bit) == 0 {
                    seen |= bit;
                    out.push(Action::RerollPreset(preset));
                }
            }
        }
        WaitingFor::Action { who } => {
            let p = &state.players[who as usize];
            let active = p.active();
            let active_def = &reg.characters[active.def_idx as usize];
            let active_elem = active_def.element;

            // 1. Active character skills (O(1) pre-resolved DefIdx lookup)
            if (p.special_flags & special_flag::HAS_FROZEN_OR_DISABLE) == 0
                || !is_skill_disabled(reg, active)
            {
                for (slot, &sidx) in active_def.skill_idxs.iter().take(4).enumerate() {
                    let sdef = &reg.skills[sidx as usize];
                    if sdef.skill_type == SkillType::Passive
                        || (sdef.only_char_id != 0 && sdef.only_char_id != active_def.official_id)
                        || (sdef.once_per_round && active.elem_skill_used_round > 0)
                        || (sdef.forbid_status_idx != INVALID_DEF
                            && active
                                .statuses
                                .iter()
                                .any(|st| st.def_idx == sdef.forbid_status_idx))
                    {
                        continue;
                    }
                    let eff_cost = compute_skill_cost(reg, p, sdef);
                    let avail_energy = if sdef.uses_special_energy {
                        active.special_energy
                    } else {
                        active.energy
                    };
                    if p.dice.can_pay(eff_cost, avail_energy, p.legend_used) {
                        out.push(Action::UseSkill(slot as u8));
                    }
                }
            }

            // 2. Hand cards & Elemental Tuning
            let has_tunable_die = p.dice.has_non_omni_other_than(active_elem);

            let has_cost_mod = (p.listen_mask & event_mask::MODIFY_ACTION_COST) != 0;
            let has_ancient = (p.special_flags & special_flag::HAS_ANCIENT_COURTYARD) != 0;
            for (hand_idx, hc) in p.hands.iter().enumerate() {
                let cdef = &reg.cards[hc.def_idx as usize];
                if card_passes_filter(reg, state, who, cdef) {
                    let target_dep_cost = has_cost_mod
                        && (cdef.talent_char_id != 0
                            || cdef.official_id == CARD_LIGHTNING_STILETTO);
                    let base_can_pay = if target_dep_cost {
                        true
                    } else {
                        let eff_cost = if hc.cost_delta == 0 && !has_ancient {
                            cdef.cost
                        } else {
                            compute_card_cost_for_target(reg, p, *hc, 0)
                        };
                        p.dice.can_pay(eff_cost, active.energy, p.legend_used)
                    };
                    if base_can_pay {
                        match cdef.target_kind {
                            CardTargetKind::None => {
                                out.push(Action::PlayCard {
                                    hand_idx: hand_idx as u8,
                                    target_slot: 0,
                                });
                            }
                            CardTargetKind::MyAliveChar => {
                                for (c, ch) in p.characters.iter().enumerate() {
                                    if ch.is_alive() && (!cdef.is_food || !ch.satiated) {
                                        let t = (c + 1) as u8;
                                        if !target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(reg, p, *hc, t),
                                                active.energy,
                                                p.legend_used,
                                            )
                                        {
                                            out.push(Action::PlayCard {
                                                hand_idx: hand_idx as u8,
                                                target_slot: t,
                                            });
                                        }
                                    }
                                }
                            }
                            CardTargetKind::MyInjuredChar => {
                                for (c, ch) in p.characters.iter().enumerate() {
                                    if ch.is_alive()
                                        && ch.hp < ch.max_hp
                                        && (!cdef.is_food || !ch.satiated)
                                    {
                                        let t = (c + 1) as u8;
                                        if !target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(reg, p, *hc, t),
                                                active.energy,
                                                p.legend_used,
                                            )
                                        {
                                            out.push(Action::PlayCard {
                                                hand_idx: hand_idx as u8,
                                                target_slot: t,
                                            });
                                        }
                                    }
                                }
                            }
                            CardTargetKind::MyMatchingChar => {
                                for c in 0..MAX_CHARS {
                                    if char_matches_equipment(reg, p, c, cdef) {
                                        let t = (c + 1) as u8;
                                        if !target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(reg, p, *hc, t),
                                                active.energy,
                                                p.legend_used,
                                            )
                                        {
                                            out.push(Action::PlayCard {
                                                hand_idx: hand_idx as u8,
                                                target_slot: t,
                                            });
                                        }
                                    }
                                }
                            }
                            CardTargetKind::MyStandbyChar => {
                                for (c, ch) in p.characters.iter().enumerate() {
                                    if c != p.active_idx as usize
                                        && ch.is_alive()
                                        && ((p.special_flags & special_flag::HAS_FROZEN_OR_DISABLE)
                                            == 0
                                            || !is_skill_disabled(reg, ch))
                                    {
                                        let t = (c + 1) as u8;
                                        if !target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(reg, p, *hc, t),
                                                active.energy,
                                                p.legend_used,
                                            )
                                        {
                                            out.push(Action::PlayCard {
                                                hand_idx: hand_idx as u8,
                                                target_slot: t,
                                            });
                                        }
                                    }
                                }
                            }
                            CardTargetKind::MyDefeatedChar => {
                                for (c, ch) in p.characters.iter().enumerate() {
                                    if !ch.is_alive() {
                                        let t = (c + 1) as u8;
                                        if !target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(reg, p, *hc, t),
                                                active.energy,
                                                p.legend_used,
                                            )
                                        {
                                            out.push(Action::PlayCard {
                                                hand_idx: hand_idx as u8,
                                                target_slot: t,
                                            });
                                        }
                                    }
                                }
                            }
                            CardTargetKind::MyMonsterChar => {
                                for (c, ch) in p.characters.iter().enumerate() {
                                    if ch.is_alive()
                                        && (reg.characters[ch.def_idx as usize].tags & (1 << 15))
                                            != 0
                                    {
                                        let t = (c + 1) as u8;
                                        if !target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(reg, p, *hc, t),
                                                active.energy,
                                                p.legend_used,
                                            )
                                        {
                                            out.push(Action::PlayCard {
                                                hand_idx: hand_idx as u8,
                                                target_slot: t,
                                            });
                                        }
                                    }
                                }
                            }
                            CardTargetKind::OppAliveChar => {
                                let opp = &state.players[(who ^ 1) as usize];
                                for (c, ch) in opp.characters.iter().enumerate() {
                                    if ch.is_alive() {
                                        let t = (c + 1) as u8;
                                        if !target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(reg, p, *hc, t),
                                                active.energy,
                                                p.legend_used,
                                            )
                                        {
                                            out.push(Action::PlayCard {
                                                hand_idx: hand_idx as u8,
                                                target_slot: t,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if has_tunable_die {
                    out.push(Action::ElementalTuning {
                        hand_idx: hand_idx as u8,
                        burn_die: DiceType::Unspecified,
                    });
                }
            }

            // 3. Switch Active
            let (sw_cost, _) = compute_switch_modifiers(reg, p);
            if p.dice.can_pay(sw_cost, active.energy, p.legend_used) {
                for c in 0..MAX_CHARS as u8 {
                    if c != p.active_idx && p.characters[c as usize].is_alive() {
                        out.push(Action::SwitchActive(c));
                    }
                }
            }

            // 4. Declare End
            out.push(Action::DeclareEnd);
        }
    }
}

/// Fill a flat `[bool; ACTION_SPACE_SIZE]` mask directly without allocating an intermediate `ActionBuf`.
#[inline]
pub fn legal_action_mask(reg: &Registry, state: &GameState, mask: &mut [bool; ACTION_SPACE_SIZE]) {
    mask.fill(false);
    match state.waiting {
        WaitingFor::GameOver => {}
        WaitingFor::InitHands { .. } => {
            mask[58..90].fill(true);
        }
        WaitingFor::InitActive { .. } => {
            mask[0..3].fill(true);
        }
        WaitingFor::DefeatedSwitch { who, .. } => {
            let p = &state.players[who as usize];
            for (ch, slot) in p.characters.iter().zip(mask.iter_mut()) {
                if ch.is_alive() {
                    *slot = true;
                }
            }
        }
        WaitingFor::Reroll { who, .. } => {
            let p = &state.players[who as usize];
            let mut seen = 0u128;
            let mut present = 0u8;
            for idx in 0..7 {
                if p.dice.count_idx(idx) > 0 {
                    present |= 1 << idx;
                }
            }
            for preset in 0..14u8 {
                let bit = 1u128 << (reroll_preset_to_keep_mask(reg, p, preset) & present);
                if (seen & bit) == 0 {
                    seen |= bit;
                    mask[90 + preset as usize] = true;
                }
            }
        }
        WaitingFor::Action { who } => {
            let p = &state.players[who as usize];
            let active = p.active();
            let active_def = &reg.characters[active.def_idx as usize];
            let active_elem = active_def.element;

            if (p.special_flags & special_flag::HAS_FROZEN_OR_DISABLE) == 0
                || !is_skill_disabled(reg, active)
            {
                for (slot, &sidx) in active_def.skill_idxs.iter().take(4).enumerate() {
                    let sdef = &reg.skills[sidx as usize];
                    if sdef.skill_type != SkillType::Passive
                        && (sdef.only_char_id == 0 || sdef.only_char_id == active_def.official_id)
                        && (!sdef.once_per_round || active.elem_skill_used_round == 0)
                        && (sdef.forbid_status_idx == INVALID_DEF
                            || !active
                                .statuses
                                .iter()
                                .any(|st| st.def_idx == sdef.forbid_status_idx))
                    {
                        let eff_cost = compute_skill_cost(reg, p, sdef);
                        let avail_energy = if sdef.uses_special_energy {
                            active.special_energy
                        } else {
                            active.energy
                        };
                        if p.dice.can_pay(eff_cost, avail_energy, p.legend_used) {
                            mask[3 + slot] = true;
                        }
                    }
                }
            }

            let has_tunable = p.dice.has_non_omni_other_than(active_elem);
            let opp = &state.players[(who ^ 1) as usize];

            let has_cost_mod = (p.listen_mask & event_mask::MODIFY_ACTION_COST) != 0;
            let has_ancient = (p.special_flags & special_flag::HAS_ANCIENT_COURTYARD) != 0;
            for (hand_idx, hc) in p.hands.iter().enumerate() {
                let cdef = &reg.cards[hc.def_idx as usize];
                if card_passes_filter(reg, state, who, cdef) {
                    let target_dep_cost = has_cost_mod
                        && (cdef.talent_char_id != 0
                            || cdef.official_id == CARD_LIGHTNING_STILETTO);
                    let base_can_pay = if target_dep_cost {
                        true
                    } else {
                        let eff_cost = if hc.cost_delta == 0 && !has_ancient {
                            cdef.cost
                        } else {
                            compute_card_cost_for_target(reg, p, *hc, 0)
                        };
                        p.dice.can_pay(eff_cost, active.energy, p.legend_used)
                    };
                    if base_can_pay {
                        let base = 7 + hand_idx * 4;
                        match cdef.target_kind {
                            CardTargetKind::None => {
                                mask[base] = true;
                            }
                            CardTargetKind::MyAliveChar => {
                                for (c, ch) in p.characters.iter().enumerate() {
                                    if ch.is_alive()
                                        && (!cdef.is_food || !ch.satiated)
                                        && (!target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(
                                                    reg,
                                                    p,
                                                    *hc,
                                                    (c + 1) as u8,
                                                ),
                                                active.energy,
                                                p.legend_used,
                                            ))
                                    {
                                        mask[base + c + 1] = true;
                                    }
                                }
                            }
                            CardTargetKind::MyInjuredChar => {
                                for (c, ch) in p.characters.iter().enumerate() {
                                    if ch.is_alive()
                                        && ch.hp < ch.max_hp
                                        && (!cdef.is_food || !ch.satiated)
                                        && (!target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(
                                                    reg,
                                                    p,
                                                    *hc,
                                                    (c + 1) as u8,
                                                ),
                                                active.energy,
                                                p.legend_used,
                                            ))
                                    {
                                        mask[base + c + 1] = true;
                                    }
                                }
                            }
                            CardTargetKind::MyMatchingChar => {
                                for c in 0..MAX_CHARS {
                                    if char_matches_equipment(reg, p, c, cdef)
                                        && (!target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(
                                                    reg,
                                                    p,
                                                    *hc,
                                                    (c + 1) as u8,
                                                ),
                                                active.energy,
                                                p.legend_used,
                                            ))
                                    {
                                        mask[base + c + 1] = true;
                                    }
                                }
                            }
                            CardTargetKind::MyStandbyChar => {
                                for (c, ch) in p.characters.iter().enumerate() {
                                    if c != p.active_idx as usize
                                        && ch.is_alive()
                                        && ((p.special_flags & special_flag::HAS_FROZEN_OR_DISABLE)
                                            == 0
                                            || !is_skill_disabled(reg, ch))
                                        && (!target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(
                                                    reg,
                                                    p,
                                                    *hc,
                                                    (c + 1) as u8,
                                                ),
                                                active.energy,
                                                p.legend_used,
                                            ))
                                    {
                                        mask[base + c + 1] = true;
                                    }
                                }
                            }
                            CardTargetKind::MyDefeatedChar => {
                                for (c, ch) in p.characters.iter().enumerate() {
                                    if !ch.is_alive()
                                        && (!target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(
                                                    reg,
                                                    p,
                                                    *hc,
                                                    (c + 1) as u8,
                                                ),
                                                active.energy,
                                                p.legend_used,
                                            ))
                                    {
                                        mask[base + c + 1] = true;
                                    }
                                }
                            }
                            CardTargetKind::MyMonsterChar => {
                                for (c, ch) in p.characters.iter().enumerate() {
                                    if ch.is_alive()
                                        && (reg.characters[ch.def_idx as usize].tags & (1 << 15))
                                            != 0
                                        && (!target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(
                                                    reg,
                                                    p,
                                                    *hc,
                                                    (c + 1) as u8,
                                                ),
                                                active.energy,
                                                p.legend_used,
                                            ))
                                    {
                                        mask[base + c + 1] = true;
                                    }
                                }
                            }
                            CardTargetKind::OppAliveChar => {
                                for (c, ch) in opp.characters.iter().enumerate() {
                                    if ch.is_alive()
                                        && (!target_dep_cost
                                            || p.dice.can_pay(
                                                compute_card_cost_for_target(
                                                    reg,
                                                    p,
                                                    *hc,
                                                    (c + 1) as u8,
                                                ),
                                                active.energy,
                                                p.legend_used,
                                            ))
                                    {
                                        mask[base + c + 1] = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if has_tunable {
                    mask[47 + hand_idx] = true;
                }
            }

            let (sw_cost, _) = compute_switch_modifiers(reg, p);
            if p.dice.can_pay(sw_cost, active.energy, p.legend_used) {
                for (c, (ch, slot)) in p.characters.iter().zip(mask.iter_mut()).enumerate() {
                    if c != p.active_idx as usize && ch.is_alive() {
                        *slot = true;
                    }
                }
            }
            mask[57] = true;
        }
    }
}

fn pick_canonical_tuning_die(reg: &Registry, p: &PlayerState) -> Option<DiceType> {
    let active_elem = reg.characters[p.active().def_idx as usize].element;
    let active_idx = active_elem.idx();
    let tmask = team_elem_mask(reg, p);

    for idx in 0..7 {
        if idx != active_idx && (tmask & (1 << idx)) == 0 && p.dice.count_idx(idx) > 0 {
            return Some(DiceType::from_idx(idx));
        }
    }
    let mut best: Option<(usize, u8)> = None;
    for idx in 0..7 {
        let c = p.dice.count_idx(idx);
        if idx != active_idx && c > 0 && (best.is_none() || c < best.unwrap().1) {
            best = Some((idx, c));
        }
    }
    best.map(|(idx, _)| DiceType::from_idx(idx))
}

pub fn step(reg: &Registry, state: &mut GameState, action: Action) -> StepOutcome {
    state.step_count = state.step_count.saturating_add(1);
    match state.waiting {
        WaitingFor::GameOver => {
            return StepOutcome {
                terminal: true,
                winner: state.winner,
            };
        }
        WaitingFor::InitHands { who } => {
            if let Action::SwitchHands(mask) = action {
                let p = &mut state.players[who as usize];
                let mut returned = FixedVec::<DefIdx, INITIAL_HANDS>::new();
                for i in (0..p.hands.len()).rev() {
                    if i < 5 && (mask & (1 << i)) != 0 {
                        let hc = p.hands.remove(i);
                        returned.push(hc.def_idx);
                    }
                }
                let need = returned.len();
                draw_cards(p, need);
                for &d in returned.iter() {
                    p.pile.push(d);
                }
                state.rng.shuffle(p.pile.as_mut_slice());
            }
            let host = state.config.host_who & 1;
            if who == host {
                state.waiting = WaitingFor::InitHands { who: host ^ 1 };
            } else {
                state.phase = Phase::InitActives;
                state.waiting = WaitingFor::InitActive { who: host };
            }
        }
        WaitingFor::InitActive { who } => {
            if let Action::ChooseActive(c) = action
                && (c as usize) < MAX_CHARS
            {
                state.players[who as usize].active_idx = c;
                state.players[who as usize].plunging = PlungingStatus::Eligible;
                on_char_become_active(reg, &mut state.players[who as usize], c as usize);
            }
            let host = state.config.host_who & 1;
            if who == host {
                state.waiting = WaitingFor::InitActive { who: host ^ 1 };
            } else {
                // `selfActivated` (`onEntrySettled`) fires for all 6 characters once initial actives settle.
                for w in [host, host ^ 1] {
                    for slot in 0..MAX_CHARS {
                        let cdef_idx = state.players[w as usize].characters[slot].def_idx as usize;
                        let init_ops = reg.characters[cdef_idx].init_ops;
                        if !init_ops.is_empty() {
                            execute_ops(
                                reg,
                                state,
                                w,
                                (slot + 1) as u8,
                                init_ops,
                                SkillType::Passive,
                            );
                        }
                    }
                }
                start_new_round(reg, state);
            }
        }
        WaitingFor::Reroll { who, remaining } => {
            let keep_mask = match action {
                Action::RerollKeepMask(m) => m,
                Action::RerollPreset(preset) => {
                    reroll_preset_to_keep_mask(reg, &state.players[who as usize], preset)
                }
                _ => 0x7F,
            };
            let always_omni = state.config.always_omni;
            state.players[who as usize]
                .dice
                .reroll_unkept(keep_mask, &mut state.rng, always_omni);
            if remaining > 1 {
                state.waiting = WaitingFor::Reroll {
                    who,
                    remaining: remaining - 1,
                };
            } else {
                let first = state.current_turn;
                if who == first {
                    state.waiting = WaitingFor::Reroll {
                        who: first ^ 1,
                        remaining: 1,
                    };
                } else {
                    // Auto-deploy `elementalBlessing` cards from hands/pile when team elements match exactly
                    for w in [first, first ^ 1] {
                        let tmask = team_elem_mask(reg, &state.players[w as usize]);
                        let p = &mut state.players[w as usize];
                        let blessing_idx = p
                            .hands
                            .iter()
                            .map(|h| h.def_idx)
                            .chain(p.pile.iter().copied())
                            .find(|&cidx| {
                                let bm = reg.cards[cidx as usize].blessing_elem_mask;
                                bm != 0
                                    && bm == tmask
                                    && !p.supports.iter().any(|sp| sp.def_idx == cidx)
                            });
                        if let Some(bidx) = blessing_idx {
                            let in_hand = p.hands.iter().any(|h| h.def_idx == bidx);
                            if in_hand || p.hands.len() < MAX_HANDS {
                                // Discard all copies from hands & pile and deploy into supports
                                let mut hi = 0;
                                while hi < p.hands.len() {
                                    if p.hands.as_slice()[hi].def_idx == bidx {
                                        p.hands.remove(hi);
                                    } else {
                                        hi += 1;
                                    }
                                }
                                let mut pi = 0;
                                while pi < p.pile.len() {
                                    if p.pile.as_slice()[pi] == bidx {
                                        p.pile.remove(pi);
                                    } else {
                                        pi += 1;
                                    }
                                }
                                if p.supports.len() < MAX_SUPPORTS {
                                    let cdef = &reg.cards[bidx as usize];
                                    p.supports.push(SupportInst {
                                        def_idx: bidx,
                                        usage: cdef.initial_usage,
                                        round_used: 0,
                                        counter: 0,
                                    });
                                    p.listen_mask |= cdef.listen_mask;
                                }
                            }
                        }
                        trigger_mutual_weapons_mentorship(reg, p);
                    }
                    // Trigger `on actionPhase` combat statuses (e.g. TheOtherSideOfTheFrostmoonInEffect 300010),
                    // equipped artifacts (e.g. Tenacity of the Millelith 312010 / General's Ancient Helm 312009),
                    // and Jade Chamber (321003) when hands <= 3
                    for w in [first, first ^ 1] {
                        if (state.players[w as usize].special_flags
                            & special_flag::HAS_ARTIFACT_ROUND_START)
                            != 0
                        {
                            for c_idx in 0..MAX_CHARS {
                                if !state.players[w as usize].characters[c_idx].is_alive() {
                                    continue;
                                }
                                let art = state.players[w as usize].characters[c_idx].artifact_idx;
                                if art != INVALID_DEF {
                                    for tr in reg.cards[art as usize].ongoing_triggers {
                                        if let TriggerKind::RoundStartOps { ops } = *tr {
                                            execute_ops(
                                                reg,
                                                state,
                                                w,
                                                (c_idx + 1) as u8,
                                                ops,
                                                SkillType::Passive,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        if (state.players[w as usize].special_flags
                            & special_flag::HAS_JADE_CHAMBER)
                            != 0
                            && state.players[w as usize].hands.len() <= 3
                        {
                            let mut si = 0;
                            while si < state.players[w as usize].supports.len() {
                                let sp = state.players[w as usize].supports.as_slice()[si];
                                if reg.cards[sp.def_idx as usize].official_id == 321003 {
                                    state.players[w as usize].supports.remove(si);
                                    state.players[w as usize].dice.add(DiceType::Omni, 1);
                                    recompute_listen_mask(reg, &mut state.players[w as usize]);
                                } else {
                                    si += 1;
                                }
                            }
                        }
                        if (state.players[w as usize].listen_mask & event_mask::ON_ROUND_START) != 0
                        {
                            let mut ci = 0;
                            while ci < state.players[w as usize].combat_statuses.len() {
                                let st = state.players[w as usize].combat_statuses.as_slice()[ci];
                                for tr in reg.statuses[st.def_idx as usize].triggers {
                                    if let TriggerKind::RoundStartOps { ops } = *tr {
                                        execute_ops(reg, state, w, 0, ops, SkillType::Passive);
                                    }
                                }
                                ci += 1;
                            }
                        }
                    }
                    state.phase = Phase::Action;
                    enter_action_turn(reg, state, first);
                }
            }
        }
        WaitingFor::DefeatedSwitch {
            who,
            next_turn_after,
        } => {
            if let Action::ChooseActive(c) = action
                && (c as usize) < MAX_CHARS
                && state.players[who as usize].characters[c as usize].is_alive()
            {
                state.players[who as usize].active_idx = c;
                on_char_become_active(reg, &mut state.players[who as usize], c as usize);
            }
            let other = who ^ 1;
            if !state.players[other as usize].active().is_alive()
                && state.players[other as usize].alive_count() > 0
            {
                state.waiting = WaitingFor::DefeatedSwitch {
                    who: other,
                    next_turn_after,
                };
            } else if state.phase == Phase::End {
                continue_end_phase(reg, state);
            } else {
                if let Some(pending) = state.pending_post_skill.take() {
                    finish_post_skill(reg, state, pending);
                    if check_winner(state) {
                        return StepOutcome {
                            terminal: true,
                            winner: state.winner,
                        };
                    }
                    let opp = pending.caster ^ 1;
                    if !state.players[opp as usize].active().is_alive()
                        && state.players[opp as usize].alive_count() > 0
                    {
                        state.waiting = WaitingFor::DefeatedSwitch {
                            who: opp,
                            next_turn_after,
                        };
                        return StepOutcome {
                            terminal: false,
                            winner: 255,
                        };
                    }
                }
                enter_action_turn(reg, state, next_turn_after);
            }
        }
        WaitingFor::Action { who } => {
            execute_action_phase_step(reg, state, who, action);
        }
    }

    StepOutcome {
        terminal: state.is_terminal(),
        winner: state.winner,
    }
}

fn start_new_round(reg: &Registry, state: &mut GameState) {
    state.round = state.round.saturating_add(1);
    if state.round > state.config.max_rounds {
        let hp0: i32 = state.players[0]
            .characters
            .iter()
            .map(|c| c.hp.max(0) as i32)
            .sum();
        let hp1: i32 = state.players[1]
            .characters
            .iter()
            .map(|c| c.hp.max(0) as i32)
            .sum();
        state.winner = if hp0 > hp1 {
            0
        } else if hp1 > hp0 {
            1
        } else {
            255
        };
        state.phase = Phase::GameEnd;
        state.waiting = WaitingFor::GameOver;
        return;
    }

    let first = if state.first_end_player <= 1 {
        state.first_end_player
    } else {
        state.config.host_who & 1
    };
    state.current_turn = first;
    state.first_end_player = 255;

    for p in &mut state.players {
        p.declared_end = false;
        p.has_defeated_this_round = false;
        if state.round > 1 {
            p.plunging = PlungingStatus::None;
        }
        p.skills_used_this_round = 0;
        p.mona_passive_used = false;
        for ch in &mut p.characters {
            ch.satiated = false;
            ch.weapon_round_used = 0;
            ch.artifact_round_used = 0;
            ch.talent_round_used = 0;
            ch.elem_skill_used_round = 0;
            for st in ch.statuses.iter_mut() {
                st.round_used = 0;
            }
        }
        for st in p.combat_statuses.iter_mut() {
            st.round_used = 0;
        }
        for sp in p.supports.iter_mut() {
            sp.round_used = 0;
        }
        for sm in p.summons.iter_mut() {
            if reg.summons[sm.def_idx as usize].official_id != SUMMON_LARGE_WIND_SPIRIT {
                sm.round_used = 0;
            }
        }
    }

    let always_omni = state.config.always_omni;
    state.players[0].dice = DicePool::roll_random(INITIAL_DICE, &mut state.rng, always_omni);
    state.players[1].dice = DicePool::roll_random(INITIAL_DICE, &mut state.rng, always_omni);

    let order = [first, first ^ 1];
    for who in order {
        trigger_round_start_supports(reg, state, who);
    }

    state.phase = Phase::Roll;
    state.waiting = WaitingFor::Reroll {
        who: first,
        remaining: 1,
    };
}

fn trigger_round_start_supports(reg: &Registry, state: &mut GameState, who: u8) {
    if (state.players[who as usize].listen_mask & event_mask::ON_ROUND_START) == 0 {
        return;
    }
    let mut i = 0;
    while i < state.players[who as usize].supports.len() {
        let sp = state.players[who as usize].supports.as_slice()[i];
        let mut remove = false;
        for trigger in reg.cards[sp.def_idx as usize].ongoing_triggers {
            match *trigger {
                TriggerKind::RoundStartOps { ops } => {
                    let cdef = &reg.cards[sp.def_idx as usize];
                    let sp_mut = state.players[who as usize].supports.get_mut(i).unwrap();
                    if cdef.official_id == CARD_TIMMIE {
                        sp_mut.counter += 1;
                        if sp_mut.counter >= 3 {
                            remove = true;
                            execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                        }
                    } else {
                        if sp_mut.usage != 255 {
                            sp_mut.usage = sp_mut.usage.saturating_sub(1);
                            if sp_mut.usage == 0 {
                                remove = true;
                            }
                        }
                        execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                    }
                }
                TriggerKind::LibenCollect if sp.counter >= 3 => {
                    draw_cards(&mut state.players[who as usize], 2);
                    state.players[who as usize].dice.add(DiceType::Omni, 2);
                    remove = true;
                }
                _ => {}
            }
        }
        if remove && i < state.players[who as usize].supports.len() {
            state.players[who as usize].supports.remove(i);
            recompute_listen_mask(reg, &mut state.players[who as usize]);
        } else {
            i += 1;
        }
    }
}

fn enter_action_turn(reg: &Registry, state: &mut GameState, who: u8) {
    if check_winner(state) {
        return;
    }
    if state.players[0].declared_end && state.players[1].declared_end {
        run_end_phase(reg, state);
        return;
    }
    let actor = if state.players[who as usize].declared_end {
        who ^ 1
    } else {
        who
    };
    state.current_turn = actor;
    // Auto-execute prepared skill if active character holds a `prepare <Skill>` status (Beidou, Candace, Flins, etc.)
    if (state.players[actor as usize].special_flags & special_flag::HAS_PREPARED_SKILL) != 0 {
        let act_idx = state.players[actor as usize].active_idx as usize;
        if state.players[actor as usize].characters[act_idx].is_alive()
            && !is_skill_disabled(reg, &state.players[actor as usize].characters[act_idx])
            && let Some(pos) = state.players[actor as usize].characters[act_idx]
                .statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].prepare_skill_idx != INVALID_DEF)
        {
            let st_def_idx = state.players[actor as usize].characters[act_idx]
                .statuses
                .as_slice()[pos]
                .def_idx;
            let sidx = reg.statuses[st_def_idx as usize].prepare_skill_idx;
            state.players[actor as usize].characters[act_idx]
                .statuses
                .remove(pos);
            recompute_listen_mask(reg, &mut state.players[actor as usize]);
            let sdef = &reg.skills[sidx as usize];
            let pre_combat_len = state.players[actor as usize].combat_statuses.len();
            execute_skill_body(reg, state, actor, 0, sdef);
            if check_winner(state) {
                return;
            }
            let opp = actor ^ 1;
            let next_after = if state.players[opp as usize].declared_end {
                actor
            } else {
                opp
            };
            if !state.players[opp as usize].active().is_alive()
                && state.players[opp as usize].alive_count() > 0
            {
                state.pending_post_skill = Some(PendingPostSkill {
                    caster: actor,
                    caster_char_idx: act_idx as u8,
                    skill_type: sdef.skill_type,
                    gain_energy: false,
                    pre_combat_len: pre_combat_len as u8,
                    skill_idx: sidx,
                });
                state.waiting = WaitingFor::DefeatedSwitch {
                    who: opp,
                    next_turn_after: next_after,
                };
                return;
            }
            finish_post_skill(
                reg,
                state,
                PendingPostSkill {
                    caster: actor,
                    caster_char_idx: act_idx as u8,
                    skill_type: sdef.skill_type,
                    gain_energy: false,
                    pre_combat_len: pre_combat_len as u8,
                    skill_idx: sidx,
                },
            );
            enter_action_turn(reg, state, next_after);
            return;
        }
    }
    // Trigger `on beforeAction` support effects (e.g. Opera Epiclese)
    if (state.players[actor as usize].listen_mask & event_mask::ON_BEFORE_ACTION) != 0 {
        let mut j = 0;
        while j < state.players[actor as usize].supports.len() {
            let sp = state.players[actor as usize].supports.as_slice()[j];
            let cdef = &reg.cards[sp.def_idx as usize];
            let mut remove = false;
            for tr in cdef.ongoing_triggers {
                if let TriggerKind::BeforeActionOps {
                    per_round_limit,
                    ops,
                } = *tr
                    && (per_round_limit == 0 || sp.round_used < per_round_limit)
                {
                    let cond_ok = if cdef.official_id == 321017 {
                        // Opera Epiclese: my equipped total original cost >= opp equipped total original cost
                        let equip_cost = |p: &PlayerState| -> u16 {
                            p.characters
                                .iter()
                                .map(|c| {
                                    let w = if c.weapon_idx != INVALID_DEF {
                                        u16::from(
                                            reg.cards[c.weapon_idx as usize].cost.total_dice(),
                                        )
                                    } else {
                                        0
                                    };
                                    let a = if c.artifact_idx != INVALID_DEF {
                                        u16::from(
                                            reg.cards[c.artifact_idx as usize].cost.total_dice(),
                                        )
                                    } else {
                                        0
                                    };
                                    let t = if c.talent_idx != INVALID_DEF {
                                        u16::from(
                                            reg.cards[c.talent_idx as usize].cost.total_dice(),
                                        )
                                    } else {
                                        0
                                    };
                                    w + a + t
                                })
                                .sum()
                        };
                        equip_cost(&state.players[actor as usize])
                            >= equip_cost(&state.players[(actor ^ 1) as usize])
                    } else if cdef.official_id == 321014 {
                        // Gandharva Ville: triggers only when dice.total() == 0
                        state.players[actor as usize].dice.total() == 0
                    } else {
                        true
                    };
                    if cond_ok {
                        if let Some(sp_mut) = state.players[actor as usize].supports.get_mut(j) {
                            sp_mut.round_used += 1;
                            if sp_mut.usage != 255 {
                                sp_mut.usage = sp_mut.usage.saturating_sub(1);
                                if sp_mut.usage == 0 {
                                    remove = true;
                                }
                            }
                        }
                        if remove {
                            state.players[actor as usize].supports.remove(j);
                            recompute_listen_mask(reg, &mut state.players[actor as usize]);
                        }
                        execute_ops(reg, state, actor, 0, ops, SkillType::Passive);
                        break;
                    }
                }
            }
            if !remove {
                j += 1;
            }
        }
    }
    let p = &mut state.players[actor as usize];
    p.can_charged = p.dice.total().is_multiple_of(2);
    state.waiting = WaitingFor::Action { who: actor };
}

fn execute_action_phase_step(reg: &Registry, state: &mut GameState, who: u8, action: Action) {
    let mut ends_turn = true;
    match action {
        Action::DeclareEnd => {
            state.players[who as usize].declared_end = true;
            if state.first_end_player > 1 {
                state.first_end_player = who;
            }
            state.push_history(who, history_kind::DECLARE_END, 0, INVALID_DEF);
            // Bountiful Core (`112082`): on declareEnd, if usage >= 2, deal 2 Dendro & consume 1 usage
            if (state.players[who as usize].special_flags & special_flag::HAS_BOUNTIFUL_CORE) != 0
                && let Some(pos) = state.players[who as usize]
                    .summons
                    .iter()
                    .position(|s| s.def_idx == reg.bountiful_core_idx && s.usage >= 2)
            {
                if let Some(sm) = state.players[who as usize].summons.get_mut(pos) {
                    sm.usage -= 1;
                }
                let opp = who ^ 1;
                let def_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    def_idx,
                    DamageType::Dendro,
                    2,
                    SkillType::Passive,
                );
            }
            // Character statuses with `on declareEnd` (e.g. Yumemizuki Mizuki Dreamdrifter 115141)
            if (state.players[who as usize].listen_mask & event_mask::ON_DECLARE_END) != 0 {
                for c_idx in 0..MAX_CHARS {
                    if !state.players[who as usize].characters[c_idx].is_alive() {
                        continue;
                    }
                    let mut si = 0;
                    while si < state.players[who as usize].characters[c_idx].statuses.len() {
                        let st = state.players[who as usize].characters[c_idx]
                            .statuses
                            .as_slice()[si];
                        let mut fired: Option<(bool, &'static [EffectOp])> = None;
                        let mut remove = false;
                        for tr in reg.statuses[st.def_idx as usize].triggers {
                            if let TriggerKind::DeclareEndOps {
                                switch_to_owner,
                                ops,
                            } = *tr
                            {
                                if let Some(st_mut) = state.players[who as usize].characters[c_idx]
                                    .statuses
                                    .get_mut(si)
                                {
                                    st_mut.usage = st_mut.usage.saturating_sub(1);
                                    if st_mut.usage == 0 {
                                        remove = true;
                                    }
                                }
                                fired = Some((switch_to_owner, ops));
                                break;
                            }
                        }
                        if remove {
                            state.players[who as usize].characters[c_idx]
                                .statuses
                                .remove(si);
                            recompute_listen_mask(reg, &mut state.players[who as usize]);
                        }
                        if let Some((switch_to_owner, ops)) = fired {
                            if switch_to_owner
                                && state.players[who as usize].active_idx as usize != c_idx
                                && state.players[who as usize].characters[c_idx].is_alive()
                            {
                                state.players[who as usize].active_idx = c_idx as u8;
                                on_char_become_active(reg, &mut state.players[who as usize], c_idx);
                            }
                            execute_ops(
                                reg,
                                state,
                                who,
                                (c_idx + 1) as u8,
                                ops,
                                SkillType::Passive,
                            );
                        }
                        if !remove {
                            si += 1;
                        }
                    }
                }
            }
        }
        Action::ElementalTuning { hand_idx, burn_die } => {
            ends_turn = false;
            let p = &mut state.players[who as usize];
            if (hand_idx as usize) < p.hands.len() {
                let die_to_burn = if matches!(burn_die, DiceType::Unspecified) {
                    pick_canonical_tuning_die(reg, p)
                } else {
                    Some(burn_die)
                };
                if let Some(d) = die_to_burn {
                    let active_elem = reg.characters[p.active().def_idx as usize].element;
                    if p.dice.remove(d, 1) {
                        let tuned_card = p.hands.remove(hand_idx as usize);
                        p.dice.add(active_elem, 1);
                        state.push_history(
                            who,
                            history_kind::ELEMENTAL_TUNING,
                            1,
                            tuned_card.def_idx,
                        );
                    }
                }
            }
        }
        Action::SwitchActive(target_idx) => {
            let p = &mut state.players[who as usize];
            if (target_idx as usize) < MAX_CHARS
                && target_idx != p.active_idx
                && p.characters[target_idx as usize].is_alive()
            {
                let (cost, fast) = consume_switch_modifiers(reg, p);
                let active_elem = reg.characters[p.active().def_idx as usize].element;
                let tmask = team_elem_mask(reg, p);
                if let Some(used) = p.dice.canonical_payment(cost, active_elem, tmask) {
                    p.dice.subtract_pool(used);
                    p.active_idx = target_idx;
                    p.plunging = PlungingStatus::Eligible;
                    on_char_become_active(reg, p, target_idx as usize);
                    let char_def_idx = p.characters[target_idx as usize].def_idx;
                    let spent = used.total();
                    let midare_pos =
                        p.characters[target_idx as usize]
                            .statuses
                            .iter()
                            .position(|st| {
                                matches!(
                                    reg.statuses[st.def_idx as usize].official_id,
                                    115051 | 115053 | 115054 | 115055 | 115056
                                )
                            });
                    ends_turn = if midare_pos.is_some() { true } else { !fast };
                    state.push_history(who, history_kind::SWITCH_ACTIVE, spent, char_def_idx);
                    // Fire combatStatus `on switchActive` triggers (e.g. Chasca IntentToCover 115118)
                    if (state.players[who as usize].listen_mask & event_mask::ON_SWITCH_ACTIVE) != 0
                    {
                        let mut ci = 0;
                        while ci < state.players[who as usize].combat_statuses.len() {
                            let st = state.players[who as usize].combat_statuses.as_slice()[ci];
                            let mut fired_ops: Option<&'static [EffectOp]> = None;
                            let mut remove = false;
                            for tr in reg.statuses[st.def_idx as usize].triggers {
                                if let TriggerKind::OnSwitchActiveOps { ops } = *tr {
                                    fired_ops = Some(ops);
                                    if let Some(st_mut) =
                                        state.players[who as usize].combat_statuses.get_mut(ci)
                                    {
                                        st_mut.usage = st_mut.usage.saturating_sub(1);
                                        if st_mut.usage == 0 {
                                            remove = true;
                                        }
                                    }
                                    break;
                                }
                            }
                            if remove {
                                state.players[who as usize].combat_statuses.remove(ci);
                                recompute_listen_mask(reg, &mut state.players[who as usize]);
                            }
                            if let Some(ops) = fired_ops {
                                execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                            }
                            if !remove {
                                ci += 1;
                            }
                        }
                    }
                    // Kazuha MidareRanzan (115051..115056) on replaceActionBySkill: immediately cast GaryuuBladework
                    if let Some(mpos) = midare_pos
                        && let Some(&normal_sidx) =
                            reg.characters[char_def_idx as usize].skill_idxs.first()
                    {
                        let sdef = &reg.skills[normal_sidx as usize];
                        let pre_combat_len = state.players[who as usize].combat_statuses.len();
                        state.players[who as usize].plunging = PlungingStatus::Consumed;
                        execute_skill_body(reg, state, who, 0, sdef);
                        if mpos
                            < state.players[who as usize].characters[target_idx as usize]
                                .statuses
                                .len()
                        {
                            state.players[who as usize].characters[target_idx as usize]
                                .statuses
                                .remove(mpos);
                            recompute_listen_mask(reg, &mut state.players[who as usize]);
                        }
                        state.pending_post_skill = Some(PendingPostSkill {
                            caster: who,
                            caster_char_idx: target_idx,
                            skill_type: sdef.skill_type,
                            gain_energy: sdef.gain_energy,
                            pre_combat_len: pre_combat_len as u8,
                            skill_idx: normal_sidx,
                        });
                    }
                }
            }
        }
        Action::PlayCard {
            hand_idx,
            target_slot,
        } => {
            let p = &mut state.players[who as usize];
            if (hand_idx as usize) >= p.hands.len() {
                ends_turn = false;
            } else {
                let hc = p.hands.as_slice()[hand_idx as usize];
                let cdef = &reg.cards[hc.def_idx as usize];
                let cost = compute_card_cost_for_target(reg, p, hc, target_slot);
                let active_elem = reg.characters[p.active().def_idx as usize].element;
                let tmask = team_elem_mask(reg, p);
                if let Some(used) = p.dice.canonical_payment(cost, active_elem, tmask) {
                    p.dice.subtract_pool(used);
                    if cost.energy > 0 {
                        let act = p.active_mut();
                        act.energy = act.energy.saturating_sub(cost.energy);
                    }
                    if cost.legend > 0 {
                        p.legend_used = true;
                    }
                    consume_card_cost_modifiers(reg, p, cdef, target_slot);
                    p.hands.remove(hand_idx as usize);
                    let spent = used.total();
                    ends_turn = !cdef.is_fast;

                    if cdef.is_food && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                        p.characters[(target_slot - 1) as usize].satiated = true;
                    }

                    match cdef.kind {
                        CardKind::Support => {
                            if p.supports.len() >= MAX_SUPPORTS {
                                p.supports.remove(0);
                            }
                            p.supports.push(SupportInst {
                                def_idx: hc.def_idx,
                                usage: cdef.initial_usage,
                                round_used: 0,
                                counter: 0,
                            });
                            recompute_listen_mask(reg, p);
                            if !cdef.play_ops.is_empty() {
                                execute_ops(
                                    reg,
                                    state,
                                    who,
                                    target_slot,
                                    cdef.play_ops,
                                    SkillType::Passive,
                                );
                            }
                        }
                        CardKind::Equipment => {
                            let c_idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                                (target_slot - 1) as usize
                            } else {
                                p.active_idx as usize
                            };
                            let ch = &mut p.characters[c_idx];
                            match cdef.equipment_slot {
                                EquipmentSlot::Weapon => {
                                    ch.weapon_idx = hc.def_idx;
                                    ch.weapon_round_used = 0;
                                }
                                EquipmentSlot::Artifact => {
                                    ch.artifact_idx = hc.def_idx;
                                    ch.artifact_round_used = 0;
                                    ch.artifact_match_used = 0;
                                }
                                EquipmentSlot::Talent | EquipmentSlot::Technique => {
                                    ch.talent_idx = hc.def_idx;
                                    ch.talent_round_used = 0;
                                }
                            }
                            recompute_listen_mask(reg, p);
                            if !cdef.play_ops.is_empty() {
                                execute_ops(
                                    reg,
                                    state,
                                    who,
                                    target_slot,
                                    cdef.play_ops,
                                    SkillType::Passive,
                                );
                            }
                        }
                        CardKind::Event => {
                            if cdef.official_id == CARD_LIGHTNING_STILETTO
                                && target_slot >= 1
                                && (target_slot as usize) <= MAX_CHARS
                            {
                                let t_idx = (target_slot - 1) as usize;
                                if p.active_idx as usize != t_idx && p.characters[t_idx].is_alive()
                                {
                                    p.active_idx = t_idx as u8;
                                    on_char_become_active(reg, p, t_idx);
                                }
                                // Lightning Stiletto triggers Stellar Restoration with Electro Infusion (no new Stiletto)
                                let pre_combat_len =
                                    state.players[who as usize].combat_statuses.len();
                                let opp = who ^ 1;
                                let def_idx = state.players[opp as usize].active_idx as usize;
                                apply_damage(
                                    reg,
                                    state,
                                    who,
                                    opp,
                                    def_idx,
                                    DamageType::Electro,
                                    3,
                                    SkillType::Elemental,
                                );
                                let act_idx = state.players[who as usize].active_idx as usize;
                                add_char_status(
                                    reg,
                                    &mut state.players[who as usize],
                                    act_idx,
                                    reg.electro_infusion_idx,
                                );
                                state.pending_post_skill = Some(PendingPostSkill {
                                    caster: who,
                                    caster_char_idx: act_idx as u8,
                                    skill_type: SkillType::Elemental,
                                    gain_energy: true,
                                    pre_combat_len: pre_combat_len as u8,
                                    skill_idx: INVALID_DEF,
                                });
                            } else {
                                execute_ops(
                                    reg,
                                    state,
                                    who,
                                    target_slot,
                                    cdef.play_ops,
                                    SkillType::Passive,
                                );
                            }
                        }
                    }
                    state.push_history(who, history_kind::PLAY_CARD, spent, hc.def_idx);
                    if cdef.official_id == 213151
                        && (state.players[who as usize].special_flags
                            & special_flag::HAS_CITLALI_ITZPAPA)
                            != 0
                    {
                        trigger_citlali_nightsoul_gain(reg, state, who);
                    }
                } else {
                    ends_turn = false;
                }
            }
        }
        Action::UseSkill(slot) => {
            let active_def_idx = state.players[who as usize].active().def_idx;
            let active_def = &reg.characters[active_def_idx as usize];
            if let Some(&sidx) = active_def.skill_idxs.get(slot as usize) {
                let sdef = &reg.skills[sidx as usize];
                let eff_cost = compute_skill_cost(reg, &state.players[who as usize], sdef);
                let active_elem = active_def.element;
                let tmask = team_elem_mask(reg, &state.players[who as usize]);
                let pay_opt = state.players[who as usize].dice.canonical_payment(
                    eff_cost,
                    active_elem,
                    tmask,
                );
                if let Some(used) = pay_opt {
                    let p = &mut state.players[who as usize];
                    p.dice.subtract_pool(used);
                    if eff_cost.energy > 0 {
                        let act = p.active_mut();
                        if sdef.uses_special_energy {
                            act.special_energy = act.special_energy.saturating_sub(eff_cost.energy);
                        } else {
                            act.energy = act.energy.saturating_sub(eff_cost.energy);
                        }
                    }
                    if sdef.once_per_round {
                        let act = p.active_mut();
                        act.elem_skill_used_round = act.elem_skill_used_round.saturating_add(1);
                    }
                    consume_skill_cost_modifiers(reg, p, sdef.skill_type, sdef.cost);
                    p.skills_used_this_round = p.skills_used_this_round.saturating_add(1);
                    if p.plunging == PlungingStatus::Eligible {
                        p.plunging = PlungingStatus::Consumed;
                    } else {
                        p.plunging = PlungingStatus::None;
                    }

                    let caster_char_idx = p.active_idx;
                    let pre_combat_len = p.combat_statuses.len();
                    execute_skill_body(reg, state, who, 0, sdef);
                    state.push_history(who, history_kind::USE_SKILL, used.total(), sidx);
                    state.pending_post_skill = Some(PendingPostSkill {
                        caster: who,
                        caster_char_idx,
                        skill_type: sdef.skill_type,
                        gain_energy: sdef.gain_energy,
                        pre_combat_len: pre_combat_len as u8,
                        skill_idx: sidx,
                    });
                }
            }
        }
        _ => {
            ends_turn = false;
        }
    }

    if check_winner(state) {
        state.pending_post_skill = None;
        return;
    }

    // Official GI-TCG ordering: `gainEnergy` happens after damage/gameEnd check, BEFORE `DefeatedSwitch`,
    // while `on useSkill` triggers (`SacrificialSword`, `RainbowBladework`, etc.) happen AFTER `DefeatedSwitch`.
    if let Some(ref mut pending) = state.pending_post_skill
        && pending.gain_energy
    {
        pending.gain_energy = false;
        let ch = &mut state.players[pending.caster as usize].characters
            [pending.caster_char_idx as usize];
        if ch.is_alive() && ch.energy < ch.max_energy {
            ch.energy += 1;
        }
    }

    let next_turn = if ends_turn { who ^ 1 } else { who };

    let opp = who ^ 1;
    if !state.players[opp as usize].active().is_alive()
        && state.players[opp as usize].alive_count() > 0
    {
        state.waiting = WaitingFor::DefeatedSwitch {
            who: opp,
            next_turn_after: next_turn,
        };
        return;
    }
    if !state.players[who as usize].active().is_alive()
        && state.players[who as usize].alive_count() > 0
    {
        state.waiting = WaitingFor::DefeatedSwitch {
            who,
            next_turn_after: next_turn,
        };
        return;
    }

    // No active KO -> finish post-skill immediately (gainEnergy + on useSkill triggers)
    if let Some(pending) = state.pending_post_skill.take() {
        finish_post_skill(reg, state, pending);
        if check_winner(state) {
            return;
        }
        if !state.players[opp as usize].active().is_alive()
            && state.players[opp as usize].alive_count() > 0
        {
            state.waiting = WaitingFor::DefeatedSwitch {
                who: opp,
                next_turn_after: next_turn,
            };
            return;
        }
        if !state.players[who as usize].active().is_alive()
            && state.players[who as usize].alive_count() > 0
        {
            state.waiting = WaitingFor::DefeatedSwitch {
                who,
                next_turn_after: next_turn,
            };
            return;
        }
    }

    enter_action_turn(reg, state, next_turn);
}

fn finish_post_skill(reg: &Registry, state: &mut GameState, pending: PendingPostSkill) {
    if pending.gain_energy {
        let ch = &mut state.players[pending.caster as usize].characters
            [pending.caster_char_idx as usize];
        if ch.is_alive() && ch.energy < ch.max_energy {
            ch.energy += 1;
        }
    }
    let skill_official_id = if pending.skill_idx != INVALID_DEF {
        reg.skills[pending.skill_idx as usize].official_id
    } else {
        0
    };
    trigger_after_skill(
        reg,
        state,
        pending.caster,
        pending.skill_type,
        pending.pre_combat_len as usize,
        skill_official_id,
    );
}

fn trigger_after_skill(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    skill_type: SkillType,
    pre_combat_len: usize,
    skill_official_id: OfficialId,
) {
    // 0. Fischl Oz01 (Stellar Predator) follow-up after Fischl's Normal Attack
    if skill_type == SkillType::Normal {
        let active_def_id =
            reg.characters[state.players[who as usize].active().def_idx as usize].official_id;
        if active_def_id == CHAR_FISCHL
            && let Some(oz_pos) = state.players[who as usize]
                .summons
                .iter()
                .position(|s| s.def_idx == reg.oz01_summon_idx)
        {
            let mut remove_oz = false;
            if let Some(sm) = state.players[who as usize].summons.get_mut(oz_pos) {
                sm.usage = sm.usage.saturating_sub(1);
                if sm.usage == 0 {
                    remove_oz = true;
                }
            }
            if remove_oz {
                state.players[who as usize].summons.remove(oz_pos);
                recompute_listen_mask(reg, &mut state.players[who as usize]);
            }
            let opp = who ^ 1;
            let def_idx = state.players[opp as usize].active_idx as usize;
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Electro,
                2,
                SkillType::Passive,
            );
        }
    }

    // 0b. Bennett Inspiration Field (`113031`) post-skill heal when active HP <= 6
    if state.players[who as usize]
        .combat_statuses
        .iter()
        .any(|s| s.def_idx == reg.inspiration_field_idx)
    {
        let act = state.players[who as usize].active_mut();
        if act.is_alive() && act.hp <= 6 {
            act.hp = (act.hp + 2).min(act.max_hp);
        }
    }

    // 0c. Chiori's `NothingToSeeHereTamoto` (116092): on useSkill (once per round) -> switch next
    if let Some(pos) = state.players[who as usize]
        .summons
        .iter()
        .position(|s| reg.summons[s.def_idx as usize].official_id == 116092 && s.round_used == 0)
    {
        state.players[who as usize]
            .summons
            .get_mut(pos)
            .unwrap()
            .round_used += 1;
        let p = &mut state.players[who as usize];
        if let Some(next) = p.next_alive_idx(p.active_idx) {
            p.active_idx = next;
            on_char_become_active(reg, p, next as usize);
        }
    }

    // 0d. Linnea Master Adventurer (216141) on CaptureProtocol (16142)
    {
        let active_idx = state.players[who as usize].active_idx as usize;
        let a_idx = state.players[who as usize].characters[active_idx].artifact_idx;
        if a_idx != INVALID_DEF {
            for tr in reg.cards[a_idx as usize].ongoing_triggers {
                if let TriggerKind::AfterSkillOps {
                    skill_filter,
                    per_round_limit,
                    ops,
                    ..
                } = *tr
                {
                    let used =
                        state.players[who as usize].characters[active_idx].artifact_round_used;
                    if skill_filter.is_none_or(|sf| sf == skill_type)
                        && (per_round_limit == 0 || used < per_round_limit)
                    {
                        state.players[who as usize].characters[active_idx].artifact_round_used += 1;
                        execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                    }
                }
            }
        }
        let t_idx = state.players[who as usize].characters[active_idx].talent_idx;
        if t_idx != INVALID_DEF
            && reg.cards[t_idx as usize].official_id == 216141
            && skill_official_id == 16141
        {
            let opp = who ^ 1;
            if !state.players[opp as usize].summons.is_empty() {
                let s_pos = state
                    .rng
                    .next_bound(state.players[opp as usize].summons.len());
                let sm = state.players[opp as usize].summons.as_slice()[s_pos];
                let sm_id = reg.summons[sm.def_idx as usize].official_id;
                let card_id = if sm_id == 116145 {
                    116149
                } else if sm.usage >= 2 {
                    116146
                } else {
                    116147
                };
                if let Some(sm_mut) = state.players[opp as usize].summons.get_mut(s_pos) {
                    sm_mut.usage = sm_mut.usage.saturating_sub(1);
                    if sm_mut.usage == 0 {
                        state.players[opp as usize].summons.remove(s_pos);
                    }
                }
                if let Some(cidx) = reg.find_card_idx(card_id) {
                    let p = &mut state.players[who as usize];
                    if p.hands.len() < MAX_HANDS {
                        p.hands.push(HandCard {
                            def_idx: cidx,
                            cost_delta: 0,
                            conductive: 0,
                        });
                    }
                }
            }
        }
    }

    if (state.players[who as usize].listen_mask & event_mask::ON_USE_SKILL) == 0 {
        return;
    }

    // 1. Equipped weapon & talent `AfterSkillOps` (e.g. Sacrificial Sword, Vortex Vanquisher,
    //    Kaeya Cold-Blooded Strike, Freminet, Rosaria, Gorou)
    let active_idx = state.players[who as usize].active_idx as usize;
    let w_idx = state.players[who as usize].characters[active_idx].weapon_idx;
    if w_idx != INVALID_DEF {
        for tr in reg.cards[w_idx as usize].ongoing_triggers {
            if let TriggerKind::AfterSkillOps {
                skill_filter,
                per_round_limit,
                ops,
                ..
            } = *tr
            {
                let used = state.players[who as usize].characters[active_idx].weapon_round_used;
                if skill_filter.is_none_or(|sf| sf == skill_type)
                    && (per_round_limit == 0 || used < per_round_limit)
                {
                    state.players[who as usize].characters[active_idx].weapon_round_used += 1;
                    execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                }
            }
        }
    }
    let a_idx = state.players[who as usize].characters[active_idx].artifact_idx;
    if a_idx != INVALID_DEF {
        for tr in reg.cards[a_idx as usize].ongoing_triggers {
            if let TriggerKind::AfterSkillOps {
                skill_filter,
                per_round_limit,
                ops,
                ..
            } = *tr
            {
                let used = state.players[who as usize].characters[active_idx].artifact_round_used;
                if skill_filter.is_none_or(|sf| sf == skill_type)
                    && (per_round_limit == 0 || used < per_round_limit)
                {
                    state.players[who as usize].characters[active_idx].artifact_round_used += 1;
                    execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                }
            }
        }
    }
    let t_idx = state.players[who as usize].characters[active_idx].talent_idx;
    if t_idx != INVALID_DEF {
        let t_card = &reg.cards[t_idx as usize];
        if t_card.official_id != 216141 {
            for tr in t_card.ongoing_triggers {
                if let TriggerKind::AfterSkillOps {
                    skill_filter,
                    per_round_limit,
                    ops,
                    ..
                } = *tr
                {
                    let used = state.players[who as usize].characters[active_idx].talent_round_used;
                    if skill_filter.is_none_or(|sf| sf == skill_type)
                        && (per_round_limit == 0 || used < per_round_limit)
                    {
                        state.players[who as usize].characters[active_idx].talent_round_used += 1;
                        execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                    }
                }
            }
        }
    }

    // 2. Combat statuses (`RainbowBladework`, `Pyronado`, `NorthwindAvatarInEffect`, etc.)
    let mut i = 0;
    let mut limit = state.players[who as usize].combat_statuses.len();
    let mut pre_limit = pre_combat_len.min(limit);
    while i < limit {
        let st = state.players[who as usize].combat_statuses.as_slice()[i];
        let mut remove = false;
        let mut fired_ops: Option<&'static [EffectOp]> = None;
        for tr in reg.statuses[st.def_idx as usize].triggers {
            match *tr {
                TriggerKind::AfterNormalAttack { ops }
                    if i < pre_limit && skill_type == SkillType::Normal =>
                {
                    if let Some(st_mut) = state.players[who as usize].combat_statuses.get_mut(i) {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    fired_ops = Some(ops);
                    break;
                }
                TriggerKind::AfterSkillOps {
                    skill_filter,
                    per_round_limit,
                    trigger_on_creating_skill,
                    ops,
                } if (i < pre_limit || trigger_on_creating_skill)
                    && !(reg.statuses[st.def_idx as usize].official_id == STATUS_PYRONADO
                        && skill_official_id == SKILL_PYRONADO)
                    && skill_filter.is_none_or(|sf| sf == skill_type)
                    && (per_round_limit == 0 || st.round_used < per_round_limit) =>
                {
                    if let Some(st_mut) = state.players[who as usize].combat_statuses.get_mut(i) {
                        st_mut.round_used += 1;
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    fired_ops = Some(ops);
                    break;
                }
                _ => {}
            }
        }
        if remove {
            state.players[who as usize].combat_statuses.remove(i);
            limit = limit.saturating_sub(1);
            if i < pre_limit {
                pre_limit = pre_limit.saturating_sub(1);
            }
            recompute_listen_mask(reg, &mut state.players[who as usize]);
        }
        if let Some(ops) = fired_ops {
            execute_ops(reg, state, who, 0, ops, SkillType::Passive);
        }
        if !remove {
            i += 1;
        }
    }
}

fn execute_skill_body(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    target_slot: u8,
    sdef: &crate::card_def::SkillDef,
) {
    let opp = who ^ 1;
    if sdef.official_id == SKILL_SEARING_ONSLAUGHT {
        let count = state.players[who as usize].active().elem_skill_used_round;
        let base_dmg = if count == 2 { 5 } else { 3 };
        state.players[who as usize]
            .active_mut()
            .elem_skill_used_round = count.saturating_add(1);
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Pyro,
            base_dmg,
            sdef.skill_type,
        );
        return;
    }
    if sdef.official_id == SKILL_STELLAR_RESTORATION {
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Electro,
            3,
            sdef.skill_type,
        );
        let stiletto_pos = state.players[who as usize]
            .hands
            .iter()
            .position(|h| h.def_idx == reg.lightning_stiletto_card_idx);
        if let Some(pos) = stiletto_pos {
            state.players[who as usize].hands.remove(pos);
            let act_idx = state.players[who as usize].active_idx as usize;
            add_char_status(
                reg,
                &mut state.players[who as usize],
                act_idx,
                reg.electro_infusion_idx,
            );
        } else if state.players[who as usize].hands.len() < MAX_HANDS {
            state.players[who as usize].hands.push(HandCard {
                def_idx: reg.lightning_stiletto_card_idx,
                cost_delta: 0,
                conductive: 0,
            });
        }
        return;
    }
    let pre_opp_aura = state.players[opp as usize].active().aura;
    if sdef.official_id == 13022 {
        // Xiangling Guoba Attack + Crossfire talent (213021): deal 1 Pyro first
        let has_crossfire = {
            let act = state.players[who as usize].active();
            act.talent_idx != INVALID_DEF
                && reg.cards[act.talent_idx as usize].official_id == 213021
        };
        if has_crossfire {
            let def_idx = state.players[opp as usize].active_idx as usize;
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Pyro,
                1,
                sdef.skill_type,
            );
        }
    }
    if sdef.official_id == 25012 {
        // Maguu Kenki Blustering Blade + Transcendent Automaton (225011): summon + switch next
        execute_ops(reg, state, who, target_slot, sdef.ops, sdef.skill_type);
        let has_ta = {
            let act = state.players[who as usize].active();
            act.talent_idx != INVALID_DEF
                && reg.cards[act.talent_idx as usize].official_id == 225011
        };
        if has_ta {
            let p = &mut state.players[who as usize];
            if let Some(next) = p.next_alive_idx(p.active_idx) {
                p.active_idx = next;
                on_char_become_active(reg, p, next as usize);
            }
        }
        return;
    }
    execute_ops(reg, state, who, target_slot, sdef.ops, sdef.skill_type);
    if sdef.official_id == 16062 {
        // Gorou Inuzaka All-Round Defense + Rushing Hound (216061): draw 1 on Geo skill damage with Banner
        let has_gorou_talent = {
            let act = state.players[who as usize].active();
            act.talent_idx != INVALID_DEF
                && reg.cards[act.talent_idx as usize].official_id == 216061
                && act.talent_round_used == 0
        };
        if has_gorou_talent {
            state.players[who as usize].active_mut().talent_round_used += 1;
            draw_cards(&mut state.players[who as usize], 1);
        }
    }
    if sdef.official_id == SKILL_SUCROSE_BURST {
        // Large Wind Spirit (`115011`) absorbs the element Swirled by Sucrose's Burst itself
        let absorbed = match pre_opp_aura {
            Aura::Cryo | Aura::CryoDendro => DamageType::Cryo as u8,
            Aura::Hydro => DamageType::Hydro as u8,
            Aura::Pyro => DamageType::Pyro as u8,
            Aura::Electro => DamageType::Electro as u8,
            _ => 0,
        };
        if absorbed != 0 {
            for sm in state.players[who as usize].summons.iter_mut() {
                if reg.summons[sm.def_idx as usize].official_id == SUMMON_LARGE_WIND_SPIRIT
                    && sm.round_used == 0
                {
                    sm.round_used = absorbed;
                }
            }
        }
    }
    if sdef.official_id == SKILL_DANCE_OF_HAFTKARSVAR {
        let p = &mut state.players[who as usize];
        let mut has_hydro = false;
        let mut has_dendro = false;
        let mut has_other = false;
        for ch in &p.characters {
            match reg.characters[ch.def_idx as usize].element {
                DiceType::Hydro => has_hydro = true,
                DiceType::Dendro => has_dendro = true,
                _ => has_other = true,
            }
        }
        if has_hydro && has_dendro && !has_other {
            add_combat_status(reg, p, reg.golden_chalice_idx);
        }
    } else if sdef.official_id == 12083 {
        // Nilou Burst (`12083`): also applies Lingering Aeon to `$.opp.next` (in addition to `$.opp.active`)
        let opp_p = &mut state.players[opp as usize];
        if let Some(next_idx) = opp_p.next_alive_idx(opp_p.active_idx)
            && next_idx != opp_p.active_idx
        {
            add_char_status(reg, opp_p, next_idx as usize, reg.lingering_aeon_idx);
        }
    }
}

fn execute_ops(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    target_slot: u8,
    ops: &[EffectOp],
    skill_type: SkillType,
) {
    let opp = who ^ 1;
    for &op in ops {
        if check_winner(state) {
            return;
        }
        match op {
            EffectOp::DamageActive {
                mut dmg_type,
                value,
            } => {
                if dmg_type == DamageType::Physical {
                    let act = state.players[who as usize].active();
                    if reg.characters[act.def_idx as usize].official_id == 1314
                        && act
                            .statuses
                            .iter()
                            .any(|st| reg.statuses[st.def_idx as usize].official_id == 123)
                    {
                        dmg_type = DamageType::Pyro;
                    } else {
                        'infuse: for st in act.statuses.iter() {
                            for tr in reg.statuses[st.def_idx as usize].triggers {
                                if let TriggerKind::InfuseNormal {
                                    dmg_type: infused,
                                    normal_only,
                                } = *tr
                                    && (!normal_only || skill_type == SkillType::Normal)
                                {
                                    dmg_type = infused;
                                    break 'infuse;
                                }
                            }
                        }
                    }
                }
                let target_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg, state, who, opp, target_idx, dmg_type, value, skill_type,
                );
            }
            EffectOp::DamageOppStandby { dmg_type, value } => {
                let opp_active = state.players[opp as usize].active_idx as usize;
                for c in 0..MAX_CHARS {
                    if c != opp_active && state.players[opp as usize].characters[c].is_alive() {
                        apply_damage(reg, state, who, opp, c, dmg_type, value, SkillType::Passive);
                    }
                }
            }
            EffectOp::DamageActiveIfOppEnergyLe {
                dmg_type,
                max_energy,
                then_val,
                else_val,
            } => {
                let def_idx = state.players[opp as usize].active_idx as usize;
                let val = if state.players[opp as usize].characters[def_idx].energy <= max_energy {
                    then_val
                } else {
                    else_val
                };
                apply_damage(reg, state, who, opp, def_idx, dmg_type, val, skill_type);
            }
            EffectOp::DamageActiveByTeamElement { value } => {
                let tmask = team_elem_mask(reg, &state.players[who as usize]);
                let dt = if (tmask & (1 << DiceType::Pyro.idx())) != 0 {
                    DamageType::Pyro
                } else if (tmask & (1 << DiceType::Hydro.idx())) != 0 {
                    DamageType::Hydro
                } else if (tmask & (1 << DiceType::Electro.idx())) != 0 {
                    DamageType::Electro
                } else if (tmask & (1 << DiceType::Cryo.idx())) != 0 {
                    DamageType::Cryo
                } else {
                    DamageType::Anemo
                };
                let def_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(reg, state, who, opp, def_idx, dt, value, skill_type);
            }
            EffectOp::DamageActiveIfPlunging {
                dmg_type,
                plunging_val,
                normal_val,
            } => {
                let is_plunge = state.players[who as usize].plunging == PlungingStatus::Consumed;
                let val = if is_plunge { plunging_val } else { normal_val };
                let def_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(reg, state, who, opp, def_idx, dmg_type, val, skill_type);
            }
            EffectOp::DamageActiveIfSummon {
                summon_idx,
                dmg_type,
                value_with,
                value_without,
            } => {
                let has_sm = state.players[who as usize]
                    .summons
                    .iter()
                    .any(|sm| sm.def_idx == summon_idx);
                let val = if has_sm { value_with } else { value_without };
                let def_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(reg, state, who, opp, def_idx, dmg_type, val, skill_type);
            }
            EffectOp::GainEnergyIfNoSummon { summon_idx, value } => {
                let p = &mut state.players[who as usize];
                if !p.summons.iter().any(|sm| sm.def_idx == summon_idx) {
                    let act = p.active_mut();
                    act.energy = (act.energy + value).min(act.max_energy);
                }
            }
            EffectOp::FurinaSalonTick => {
                let def_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    def_idx,
                    DamageType::Hydro,
                    1,
                    SkillType::Passive,
                );
                if check_winner(state) {
                    return;
                }
                let has_ge6 = state.players[who as usize]
                    .characters
                    .iter()
                    .any(|c| c.is_alive() && c.hp >= 6);
                if has_ge6 {
                    let mut best_c = None;
                    let mut best_missing = i8::MAX;
                    for (c, ch) in state.players[who as usize].characters.iter().enumerate() {
                        if ch.is_alive() {
                            let missing = ch.max_hp - ch.hp;
                            if missing < best_missing {
                                best_missing = missing;
                                best_c = Some(c);
                            }
                        }
                    }
                    if let Some(c) = best_c {
                        apply_damage(
                            reg,
                            state,
                            who,
                            who,
                            c,
                            DamageType::Piercing,
                            1,
                            SkillType::Passive,
                        );
                    }
                    if !check_winner(state) {
                        let def_idx2 = state.players[opp as usize].active_idx as usize;
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            def_idx2,
                            DamageType::Hydro,
                            1,
                            SkillType::Passive,
                        );
                    }
                }
            }
            EffectOp::FurinaSingerTick => {
                let p = &mut state.players[who as usize];
                for ch in &mut p.characters {
                    if ch.is_alive() {
                        ch.hp = (ch.hp + 1).min(ch.max_hp);
                    }
                }
                let has_le5 = p.characters.iter().any(|c| c.is_alive() && c.hp <= 5);
                if has_le5 {
                    let mut best_c = None;
                    let mut best_missing = i8::MIN;
                    for (c, ch) in p.characters.iter().enumerate() {
                        if ch.is_alive() {
                            let missing = ch.max_hp - ch.hp;
                            if missing > best_missing {
                                best_missing = missing;
                                best_c = Some(c);
                            }
                        }
                    }
                    if let Some(c) = best_c {
                        let ch = &mut p.characters[c];
                        ch.hp = (ch.hp + 1).min(ch.max_hp);
                    }
                }
            }
            EffectOp::SnappySilhouetteTick => {
                let is_last = (target_slot & 0x80) != 0;
                let slot = target_slot & 0x7F;
                if slot >= 1 && (slot as usize) <= MAX_CHARS {
                    let c = (slot - 1) as usize;
                    let ch = &state.players[who as usize].characters[c];
                    if ch.is_alive() {
                        let dmg = if is_last && ch.aura == Aura::Cryo {
                            2
                        } else {
                            1
                        };
                        apply_damage(
                            reg,
                            state,
                            opp,
                            who,
                            c,
                            DamageType::Cryo,
                            dmg,
                            SkillType::Passive,
                        );
                    }
                }
            }
            EffectOp::HealTarget { value } => {
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                let ch = &mut p.characters[idx];
                if ch.is_alive() {
                    ch.hp = (ch.hp + value).min(ch.max_hp);
                }
            }
            EffectOp::HealAllMy { value } => {
                for ch in &mut state.players[who as usize].characters {
                    if ch.is_alive() {
                        ch.hp = (ch.hp + value).min(ch.max_hp);
                    }
                }
            }
            EffectOp::HealStandby { value } => {
                let p = &mut state.players[who as usize];
                let act = p.active_idx as usize;
                for (i, ch) in p.characters.iter_mut().enumerate() {
                    if i != act && ch.is_alive() {
                        ch.hp = (ch.hp + value).min(ch.max_hp);
                    }
                }
            }
            EffectOp::HealSelfIfHpLe { value, max_hp } => {
                let ch = state.players[who as usize].active_mut();
                if ch.is_alive() && ch.hp <= max_hp {
                    ch.hp = (ch.hp + value).min(ch.max_hp);
                }
            }
            EffectOp::DrawCards { count } => {
                draw_cards(&mut state.players[who as usize], count as usize);
            }
            EffectOp::DrawOppCards { count } => {
                draw_cards(&mut state.players[opp as usize], count as usize);
            }
            EffectOp::DrawUpTo {
                target,
                both_players,
            } => {
                let cur = state.players[who as usize].hands.len();
                if cur < target as usize {
                    draw_cards(&mut state.players[who as usize], target as usize - cur);
                }
                if both_players {
                    let ocur = state.players[opp as usize].hands.len();
                    if ocur < target as usize {
                        draw_cards(&mut state.players[opp as usize], target as usize - ocur);
                    }
                }
            }
            EffectOp::DrawFiltered { count, filter } => {
                let p = &mut state.players[who as usize];
                for _ in 0..count {
                    if p.hands.len() >= MAX_HANDS {
                        break;
                    }
                    let pos = p.pile.iter().position(|&cidx| {
                        let cd = &reg.cards[cidx as usize];
                        match filter {
                            DrawFilter::Any => true,
                            DrawFilter::Food => cd.is_food,
                            DrawFilter::Weapon => {
                                cd.kind == CardKind::Equipment
                                    && cd.equipment_slot == EquipmentSlot::Weapon
                            }
                            DrawFilter::Artifact => {
                                cd.kind == CardKind::Equipment
                                    && cd.equipment_slot == EquipmentSlot::Artifact
                            }
                            DrawFilter::Talent => {
                                cd.kind == CardKind::Equipment
                                    && cd.equipment_slot == EquipmentSlot::Talent
                            }
                            DrawFilter::Technique => {
                                cd.kind == CardKind::Equipment
                                    && cd.equipment_slot == EquipmentSlot::Technique
                            }
                            DrawFilter::Place => cd.is_place,
                        }
                    });
                    if let Some(i) = pos {
                        let cidx = p.pile.remove(i);
                        p.hands.push(HandCard {
                            def_idx: cidx,
                            cost_delta: 0,
                            conductive: 0,
                        });
                    } else {
                        break;
                    }
                }
            }
            EffectOp::DrawByDef { count, card_idx } => {
                let p = &mut state.players[who as usize];
                for _ in 0..count {
                    if p.hands.len() >= MAX_HANDS {
                        break;
                    }
                    if let Some(i) = p.pile.iter().position(|&cidx| cidx == card_idx) {
                        let cidx = p.pile.remove(i);
                        p.hands.push(HandCard {
                            def_idx: cidx,
                            cost_delta: 0,
                            conductive: 0,
                        });
                    } else {
                        break;
                    }
                }
            }
            EffectOp::GenerateDice { dice_type, count } => {
                let p = &mut state.players[who as usize];
                let d = if matches!(dice_type, DiceType::Unspecified) {
                    reg.characters[p.active().def_idx as usize].element
                } else {
                    dice_type
                };
                p.dice.add(d, count);
            }
            EffectOp::GenerateDiceByTeamElements => {
                let tmask = team_elem_mask(reg, &state.players[who as usize]);
                let cnt = if tmask.count_ones() >= 3 { 2 } else { 1 };
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                let elem = reg.characters[p.characters[idx].def_idx as usize].element;
                p.dice.add(elem, cnt);
            }
            EffectOp::GenerateTeamElementDice => {
                let tmask = team_elem_mask(reg, &state.players[who as usize]);
                let p = &mut state.players[who as usize];
                for idx in 0..7 {
                    if (tmask & (1 << idx)) != 0 {
                        p.dice.add(DiceType::from_idx(idx), 1);
                    }
                }
            }
            EffectOp::GenerateSelfElementDice { count } => {
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                let elem = reg.characters[p.characters[idx].def_idx as usize].element;
                p.dice.add(elem, count);
            }
            EffectOp::AttachConductiveOppHand { count } => {
                let has_flins =
                    (state.players[who as usize].special_flags & special_flag::HAS_FLINS) != 0;
                for _ in 0..count {
                    let hlen = state.players[opp as usize].hands.len();
                    if hlen == 0 {
                        break;
                    }
                    let pick = state.rng.next_bound(hlen);
                    if let Some(hc) = state.players[opp as usize].hands.get_mut(pick) {
                        hc.conductive = hc.conductive.saturating_add(1);
                        state.players[opp as usize].special_flags |=
                            special_flag::HAS_HAND_CONDUCTIVE;
                    }
                    if has_flins {
                        // Flins passive (14184): deal 1 piercing to opp's highest-HP alive char
                        let mut best_c = None;
                        let mut best_hp = i8::MIN;
                        for (c, ch) in state.players[opp as usize].characters.iter().enumerate() {
                            if ch.is_alive() && ch.hp > best_hp {
                                best_hp = ch.hp;
                                best_c = Some(c);
                            }
                        }
                        if let Some(c) = best_c {
                            apply_damage(
                                reg,
                                state,
                                who,
                                opp,
                                c,
                                DamageType::Piercing,
                                1,
                                SkillType::Passive,
                            );
                        }
                    }
                }
            }
            EffectOp::FrostgroveSkill => {
                let target_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    target_idx,
                    DamageType::Dendro,
                    1,
                    skill_type,
                );
                let mut reduced = [0usize; MAX_HANDS];
                let mut n_red = 0usize;
                for (i, h) in state.players[who as usize].hands.iter().enumerate() {
                    if h.cost_delta < 0 {
                        reduced[n_red] = i;
                        n_red += 1;
                    }
                }
                let dmg_val = if n_red > 0 {
                    let pick = reduced[state.rng.next_bound(n_red)];
                    if let Some(hc) = state.players[who as usize].hands.get_mut(pick) {
                        hc.cost_delta = hc.cost_delta.saturating_add(1);
                    }
                    2i8
                } else {
                    1i8
                };
                if let Some(sidx) = reg.find_status_idx(117111) {
                    let p = &mut state.players[who as usize];
                    add_combat_status(reg, p, sidx);
                    for st in p.combat_statuses.iter_mut() {
                        if st.def_idx == sidx {
                            st.counter = dmg_val;
                        }
                    }
                }
            }
            EffectOp::SeatsSacredToggle => {
                let p = &mut state.players[who as usize];
                let mut new_ousia = None;
                for ch in &mut p.characters {
                    let cid = reg.characters[ch.def_idx as usize].official_id;
                    if cid == 1211 {
                        if let Some(idx) = reg.find_character_idx(1212) {
                            ch.def_idx = idx;
                            new_ousia = Some(true);
                        }
                        break;
                    } else if cid == 1212 {
                        if let Some(idx) = reg.find_character_idx(1211) {
                            ch.def_idx = idx;
                            new_ousia = Some(false);
                        }
                        break;
                    }
                }
                if let Some(to_ousia) = new_ousia {
                    let (from_sum, to_sum) = if to_ousia {
                        (112111, 112112)
                    } else {
                        (112112, 112111)
                    };
                    if let (Some(fidx), Some(tidx)) =
                        (reg.find_summon_idx(from_sum), reg.find_summon_idx(to_sum))
                    {
                        for sm in p.summons.iter_mut() {
                            if sm.def_idx == fidx {
                                sm.def_idx = tidx;
                                break;
                            }
                        }
                    }
                    recompute_listen_mask(reg, p);
                }
            }
            EffectOp::DamageActiveFromCounter { dmg_type } => {
                let val = if target_slot > 0 {
                    target_slot as i8
                } else {
                    1
                };
                let target_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    target_idx,
                    dmg_type,
                    val,
                    SkillType::Passive,
                );
            }
            EffectOp::TransformTargetChar { from_id, to_id } => {
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                if reg.characters[p.characters[idx].def_idx as usize].official_id == from_id
                    && let Some(new_idx) = reg.find_character_idx(to_id)
                {
                    p.characters[idx].def_idx = new_idx;
                    recompute_listen_mask(reg, p);
                }
            }
            EffectOp::AttachCostReductionRandomHand => {
                let mut candidates = [0usize; MAX_HANDS];
                let mut n_cand = 0usize;
                for (i, h) in state.players[who as usize].hands.iter().enumerate() {
                    let eff = i16::from(reg.cards[h.def_idx as usize].cost.total_dice())
                        + i16::from(h.cost_delta);
                    if eff > 0 {
                        candidates[n_cand] = i;
                        n_cand += 1;
                    }
                }
                if n_cand > 0 {
                    let pick = candidates[state.rng.next_bound(n_cand)];
                    if let Some(hc) = state.players[who as usize].hands.get_mut(pick) {
                        hc.cost_delta = hc.cost_delta.saturating_sub(1);
                    }
                }
            }
            EffectOp::GainSpecialEnergy { value, max_val } => {
                let ch = state.players[who as usize].active_mut();
                if ch.is_alive() {
                    ch.special_energy = ch.special_energy.saturating_add(value).min(max_val);
                }
            }
            EffectOp::GainEnergy { value } => {
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                let ch = &mut p.characters[idx];
                if ch.is_alive() {
                    ch.energy = (ch.energy + value).min(ch.max_energy);
                }
            }
            EffectOp::GainStandbyEnergy { value } => {
                let p = &mut state.players[who as usize];
                let act = p.active_idx as usize;
                for (i, ch) in p.characters.iter_mut().enumerate() {
                    if i != act && ch.is_alive() {
                        ch.energy = (ch.energy + value).min(ch.max_energy);
                    }
                }
            }
            EffectOp::GainOneStandbyEnergy { value } => {
                let p = &mut state.players[who as usize];
                let act = p.active_idx as usize;
                for (i, ch) in p.characters.iter_mut().enumerate() {
                    if i != act && ch.is_alive() && ch.energy < ch.max_energy {
                        ch.energy = (ch.energy + value).min(ch.max_energy);
                        break;
                    }
                }
            }
            EffectOp::GainEnergyIfZero { value } => {
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                let ch = &mut p.characters[idx];
                if ch.is_alive() && ch.energy == 0 {
                    ch.energy = value.min(ch.max_energy);
                }
            }
            EffectOp::SelfDamage { value, min_hp } => {
                let act = state.players[who as usize].active_idx as usize;
                let ch = state.players[who as usize].characters[act];
                if ch.is_alive() && ch.hp >= min_hp {
                    apply_damage(
                        reg,
                        state,
                        who,
                        who,
                        act,
                        DamageType::Piercing,
                        value,
                        SkillType::Passive,
                    );
                }
            }
            EffectOp::CreateSummon { summon_idx, on_opp } => {
                let owner = if on_opp { opp } else { who };
                let mut resolved_idx = summon_idx;
                if !on_opp && summon_idx == reg.oz_summon_idx {
                    let active = state.players[who as usize].active();
                    if active.talent_idx != INVALID_DEF
                        && reg.cards[active.talent_idx as usize].official_id
                            == CARD_STELLAR_PREDATOR
                    {
                        resolved_idx = reg.oz01_summon_idx;
                    }
                }
                if !on_opp && reg.summons[summon_idx as usize].official_id == 117041 {
                    let active = state.players[who as usize].active();
                    if active.talent_idx != INVALID_DEF
                        && reg.cards[active.talent_idx as usize].official_id == 217041
                        && let Some(alt) = reg.find_summon_idx(117042)
                    {
                        resolved_idx = alt;
                    }
                }
                add_summon(reg, &mut state.players[owner as usize], resolved_idx);
            }
            EffectOp::CreateSupport { card_idx, on_opp } => {
                let owner = if on_opp { opp } else { who };
                let p = &mut state.players[owner as usize];
                if p.supports.len() < MAX_SUPPORTS {
                    let cdef = &reg.cards[card_idx as usize];
                    p.supports.push(SupportInst {
                        def_idx: card_idx,
                        usage: cdef.initial_usage,
                        round_used: 0,
                        counter: 0,
                    });
                    p.listen_mask |= cdef.listen_mask;
                }
            }
            EffectOp::AddCombatStatus { status_idx } => {
                add_combat_status(reg, &mut state.players[who as usize], status_idx);
                let enter_ops = reg.statuses[status_idx as usize].enter_ops;
                if !enter_ops.is_empty() {
                    execute_ops(reg, state, who, target_slot, enter_ops, SkillType::Passive);
                }
            }
            EffectOp::AddCharStatus { status_idx, on_opp } => {
                let owner = if on_opp { opp } else { who };
                let char_idx = if !on_opp && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS
                {
                    (target_slot - 1) as usize
                } else {
                    state.players[owner as usize].active_idx as usize
                };
                add_char_status(
                    reg,
                    &mut state.players[owner as usize],
                    char_idx,
                    status_idx,
                );
                let enter_ops = reg.statuses[status_idx as usize].enter_ops;
                if !enter_ops.is_empty() {
                    execute_ops(
                        reg,
                        state,
                        owner,
                        (char_idx + 1) as u8,
                        enter_ops,
                        SkillType::Passive,
                    );
                }
            }
            EffectOp::ConvertToOmni { count } => {
                let p = &mut state.players[who as usize];
                let mut left = count;
                for idx in 0..7 {
                    if left == 0 {
                        break;
                    }
                    let take = p.dice.count_idx(idx).min(left);
                    if take > 0 {
                        p.dice.remove(DiceType::from_idx(idx), take);
                        p.dice.add(DiceType::Omni, take);
                        left -= take;
                    }
                }
            }
            EffectOp::SwitchNextMyChar => {
                let p = &mut state.players[who as usize];
                if let Some(next) = p.next_alive_idx(p.active_idx) {
                    p.active_idx = next;
                    on_char_become_active(reg, p, next as usize);
                }
            }
            EffectOp::ForceSwitchOpp { prev } => {
                let p = &mut state.players[opp as usize];
                let next_opt = if prev {
                    p.prev_alive_idx(p.active_idx)
                } else {
                    p.next_alive_idx(p.active_idx)
                };
                if let Some(next) = next_opt
                    && next != p.active_idx
                {
                    p.active_idx = next;
                    on_char_become_active(reg, p, next as usize);
                }
            }
            EffectOp::ApplyAura { dmg_type, on_opp } => {
                let target_owner = if on_opp { opp } else { who };
                let source_owner = target_owner ^ 1;
                let lunar = state.players[source_owner as usize].lunar_flags;
                let act_idx = state.players[target_owner as usize].active_idx as usize;
                if state.players[target_owner as usize].characters[act_idx].is_alive() {
                    let (new_aura, reaction) = resolve_reaction(
                        state.players[target_owner as usize].characters[act_idx].aura,
                        dmg_type,
                        lunar,
                    );
                    state.players[target_owner as usize].characters[act_idx].aura = new_aura;
                    match reaction {
                        Some(Reaction::Frozen) => {
                            add_char_status(
                                reg,
                                &mut state.players[target_owner as usize],
                                act_idx,
                                reg.frozen_status_idx,
                            );
                        }
                        Some(Reaction::Bloom | Reaction::LunarBloom) => {
                            let src_has_bounty = state.players[source_owner as usize]
                                .combat_statuses
                                .iter()
                                .any(|s| s.def_idx == reg.golden_chalice_idx);
                            if src_has_bounty {
                                add_summon(
                                    reg,
                                    &mut state.players[source_owner as usize],
                                    reg.bountiful_core_idx,
                                );
                            } else {
                                add_combat_status(
                                    reg,
                                    &mut state.players[source_owner as usize],
                                    reg.dendro_core_idx,
                                );
                            }
                        }
                        _ => {}
                    }
                    if let Some(r) = reaction {
                        fire_reaction_blessing_supports(reg, &mut state.players[who as usize], r);
                    }
                }
            }
            EffectOp::CreateHandCard { card_idx } => {
                let p = &mut state.players[who as usize];
                let skip_dup = card_idx == reg.lightning_stiletto_card_idx
                    && p.hands.iter().any(|h| h.def_idx == card_idx);
                if !skip_dup && p.hands.len() < MAX_HANDS {
                    if reg.cards[card_idx as usize].official_id == 111161 {
                        p.special_flags |= special_flag::HAS_MUTUAL_MENTORSHIP;
                    }
                    p.hands.push(HandCard {
                        def_idx: card_idx,
                        cost_delta: 0,
                        conductive: 0,
                    });
                }
            }
            EffectOp::CreatePileCards {
                card_idx,
                count,
                on_opp,
            } => {
                let owner = if on_opp { opp } else { who };
                let p = &mut state.players[owner as usize];
                for _ in 0..count {
                    if p.pile.len() < MAX_PILE {
                        p.pile.push(card_idx);
                    }
                }
            }
            EffectOp::CreateRandomHandCards {
                count,
                fallback_card_idx,
            } => {
                let p = &mut state.players[who as usize];
                for _ in 0..count {
                    if p.hands.len() < MAX_HANDS {
                        p.hands.push(HandCard {
                            def_idx: fallback_card_idx,
                            cost_delta: 0,
                            conductive: 0,
                        });
                    }
                }
            }
            EffectOp::TriggerSkill { skill_idx } => {
                let sdef = &reg.skills[skill_idx as usize];
                let p = &mut state.players[who as usize];
                if p.plunging == PlungingStatus::Eligible {
                    p.plunging = PlungingStatus::Consumed;
                } else {
                    p.plunging = PlungingStatus::None;
                }
                let caster_char_idx = p.active_idx;
                let pre_combat_len = p.combat_statuses.len();
                execute_skill_body(reg, state, who, target_slot, sdef);
                state.pending_post_skill = Some(PendingPostSkill {
                    caster: who,
                    caster_char_idx,
                    skill_type: sdef.skill_type,
                    gain_energy: sdef.gain_energy,
                    pre_combat_len: pre_combat_len as u8,
                    skill_idx,
                });
            }
            EffectOp::GainShield { value } => {
                let p = &mut state.players[who as usize];
                let sh_idx = reg
                    .find_status_idx(203)
                    .unwrap_or(reg.crystallize_shield_idx);
                let add = value.max(1) as u8;
                let mut found = false;
                for st in p.combat_statuses.iter_mut() {
                    if st.def_idx == sh_idx {
                        st.usage = st.usage.saturating_add(add).min(12);
                        found = true;
                        break;
                    }
                }
                if !found {
                    add_combat_status(reg, p, sh_idx);
                    if let Some(st) = p.combat_statuses.iter_mut().find(|s| s.def_idx == sh_idx) {
                        st.usage = add;
                    }
                }
            }
            EffectOp::AddShieldToCombatStatus { value } => {
                let p = &mut state.players[who as usize];
                for st in p.combat_statuses.iter_mut() {
                    if reg.statuses[st.def_idx as usize].triggers.iter().any(|t| {
                        matches!(
                            t,
                            TriggerKind::ReduceDamage {
                                is_shield: true,
                                ..
                            }
                        )
                    }) {
                        st.usage = st.usage.saturating_add(value.max(0) as u8);
                        break;
                    }
                }
            }
            EffectOp::TransferStandbyEnergy => {
                let p = &mut state.players[who as usize];
                let active_idx = p.active_idx as usize;
                let mut gained = 0u8;
                for (i, ch) in p.characters.iter_mut().enumerate() {
                    if i != active_idx && gained < 2 && ch.is_alive() && ch.energy > 0 {
                        ch.energy -= 1;
                        gained += 1;
                    }
                }
                if gained > 0 && p.characters[active_idx].is_alive() {
                    let max_e = p.characters[active_idx].max_energy;
                    p.characters[active_idx].energy =
                        (p.characters[active_idx].energy + gained).min(max_e);
                }
            }
            EffectOp::IncreaseMaxHp { value } => {
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                let ch = &mut p.characters[idx];
                if ch.is_alive() {
                    ch.max_hp = ch.max_hp.saturating_add(value).min(30);
                    ch.hp = ch.hp.saturating_add(value).min(ch.max_hp);
                }
            }
            EffectOp::DiscardLowestHand => {
                let p = &mut state.players[who as usize];
                if !p.hands.is_empty() {
                    let mut best_i = 0usize;
                    let mut min_cost = u8::MAX;
                    for (i, h) in p.hands.iter().enumerate() {
                        let c = reg.cards[h.def_idx as usize].cost.total_dice();
                        if c < min_cost {
                            min_cost = c;
                            best_i = i;
                        }
                    }
                    p.hands.remove(best_i);
                }
            }
            EffectOp::DiscardHighestHand { count } => {
                let p = &mut state.players[who as usize];
                if count == 255 {
                    p.hands.clear();
                } else {
                    for _ in 0..count {
                        if p.hands.is_empty() {
                            break;
                        }
                        let mut best_i = 0usize;
                        let mut max_cost = 0i16;
                        for (i, h) in p.hands.iter().enumerate() {
                            let c = i16::from(reg.cards[h.def_idx as usize].cost.total_dice())
                                + i16::from(h.cost_delta);
                            if i == 0 || c > max_cost {
                                max_cost = c;
                                best_i = i;
                            }
                        }
                        p.hands.remove(best_i);
                    }
                }
            }
            EffectOp::UndrawHighestHand { count } => {
                let p = &mut state.players[who as usize];
                for _ in 0..count {
                    if p.hands.is_empty() {
                        break;
                    }
                    let mut best_i = 0usize;
                    let mut max_cost = 0i16;
                    for (i, h) in p.hands.iter().enumerate() {
                        let c = i16::from(reg.cards[h.def_idx as usize].cost.total_dice())
                            + i16::from(h.cost_delta);
                        if i == 0 || c > max_cost {
                            max_cost = c;
                            best_i = i;
                        }
                    }
                    let removed = p.hands.remove(best_i);
                    if p.pile.len() < MAX_PILE {
                        p.pile.push(removed.def_idx);
                    }
                }
            }
            EffectOp::UndrawOppHighestHand { count } => {
                let p = &mut state.players[opp as usize];
                for _ in 0..count {
                    if p.hands.is_empty() {
                        break;
                    }
                    let mut best_i = 0usize;
                    let mut max_cost = 0i16;
                    for (i, h) in p.hands.iter().enumerate() {
                        let c = i16::from(reg.cards[h.def_idx as usize].cost.total_dice())
                            + i16::from(h.cost_delta);
                        if i == 0 || c > max_cost {
                            max_cost = c;
                            best_i = i;
                        }
                    }
                    let removed = p.hands.remove(best_i);
                    if p.pile.len() < MAX_PILE {
                        p.pile.push(removed.def_idx);
                    }
                }
            }
            EffectOp::StealOppHighestHand => {
                let removed = {
                    let op = &mut state.players[opp as usize];
                    if op.hands.is_empty() {
                        None
                    } else {
                        let mut best_i = 0usize;
                        let mut max_cost = 0i16;
                        for (i, h) in op.hands.iter().enumerate() {
                            let c = i16::from(reg.cards[h.def_idx as usize].cost.total_dice())
                                + i16::from(h.cost_delta);
                            if i == 0 || c > max_cost {
                                max_cost = c;
                                best_i = i;
                            }
                        }
                        Some(op.hands.remove(best_i))
                    }
                };
                if let Some(hc) = removed {
                    let mp = &mut state.players[who as usize];
                    if mp.hands.len() < MAX_HANDS {
                        mp.hands.push(hc);
                    }
                }
            }
            EffectOp::UndrawAndRedrawMin { count } => {
                let p = &mut state.players[who as usize];
                let mut moved = 0usize;
                for _ in 0..count {
                    if p.hands.is_empty() {
                        break;
                    }
                    let mut best_i = 0usize;
                    let mut min_cost = i16::MAX;
                    for (i, h) in p.hands.iter().enumerate() {
                        let c = i16::from(reg.cards[h.def_idx as usize].cost.total_dice())
                            + i16::from(h.cost_delta);
                        if c < min_cost {
                            min_cost = c;
                            best_i = i;
                        }
                    }
                    let removed = p.hands.remove(best_i);
                    if p.pile.len() < MAX_PILE {
                        p.pile.push(removed.def_idx);
                    }
                    moved += 1;
                }
                draw_cards(p, moved);
            }
            EffectOp::Adventure => {
                let p = &mut state.players[who as usize];
                let has_spot = p.supports.iter().any(|sp| {
                    matches!(reg.cards[sp.def_idx as usize].official_id, 321032..=321034)
                });
                if !has_spot
                    && p.supports.len() < MAX_SUPPORTS
                    && let Some(cidx) = reg.find_card_idx(321032)
                {
                    p.supports.push(SupportInst {
                        def_idx: cidx,
                        usage: 255,
                        round_used: 0,
                        counter: 1,
                    });
                }
            }
            EffectOp::WaterAndJustice => {
                let p = &mut state.players[who as usize];
                let mut total_hp: i32 = 0;
                let mut alive_cnt: i32 = 0;
                for ch in &p.characters {
                    if ch.is_alive() {
                        total_hp += i32::from(ch.hp);
                        alive_cnt += 1;
                    }
                }
                if alive_cnt > 0 {
                    let avg = total_hp / alive_cnt;
                    let rem = total_hp % alive_cnt;
                    let mut idx = 0i32;
                    for ch in &mut p.characters {
                        if ch.is_alive() {
                            let target_hp = (avg + if idx < rem { 1 } else { 0 }) as i8;
                            ch.hp = target_hp.clamp(1, ch.max_hp);
                            idx += 1;
                        }
                    }
                    for ch in &mut p.characters {
                        if ch.is_alive() {
                            ch.hp = (ch.hp + 1).min(ch.max_hp);
                        }
                    }
                }
            }
            EffectOp::InEveryHouseAStove => {
                if state.round <= 1 {
                    let p = &mut state.players[who as usize];
                    if p.hands.len() < MAX_HANDS
                        && let Some(pos) = p
                            .pile
                            .iter()
                            .position(|&cidx| reg.cards[cidx as usize].talent_char_id != 0)
                    {
                        let cidx = p.pile.remove(pos);
                        p.hands.push(HandCard {
                            def_idx: cidx,
                            cost_delta: 0,
                            conductive: 0,
                        });
                    }
                } else {
                    let cnt = usize::from(state.round.saturating_sub(1)).min(4);
                    draw_cards(&mut state.players[who as usize], cnt);
                }
            }
            EffectOp::AbyssalSummons => {
                const HILICHURLS: [OfficialId; 4] = [303211, 303212, 303213, 303214];
                let mut rest = [0u32; 4];
                let mut n_rest = 0usize;
                for &hid in &HILICHURLS {
                    let exists = reg.find_summon_idx(hid).is_some_and(|sidx| {
                        state.players[who as usize]
                            .summons
                            .iter()
                            .any(|s| s.def_idx == sidx)
                    });
                    if !exists {
                        rest[n_rest] = hid;
                        n_rest += 1;
                    }
                }
                let chosen = if n_rest > 0 {
                    rest[state.rng.next_bound(n_rest)]
                } else {
                    HILICHURLS[state.rng.next_bound(HILICHURLS.len())]
                };
                if let Some(sidx) = reg.find_summon_idx(chosen) {
                    add_summon(reg, &mut state.players[who as usize], sidx);
                }
            }
            EffectOp::EremiteTeatime => {
                let p = &mut state.players[who as usize];
                let mut elems = [0u8; 8];
                let mut weapons = [0u8; 6];
                let mut nations = [0u8; 8];
                let (mut dup_e, mut dup_w, mut dup_n) = (false, false, false);
                for ch in &p.characters {
                    let cd = &reg.characters[ch.def_idx as usize];
                    let ei = cd.element.idx();
                    if ei < 8 {
                        elems[ei] += 1;
                        if elems[ei] >= 2 {
                            dup_e = true;
                        }
                    }
                    for (w, wc) in weapons.iter_mut().enumerate() {
                        if (cd.tags & (1 << w)) != 0 {
                            *wc += 1;
                            if *wc >= 2 {
                                dup_w = true;
                            }
                        }
                    }
                    for (n, nc) in nations.iter_mut().enumerate() {
                        if (cd.tags & (1 << (8 + n))) != 0 {
                            *nc += 1;
                            if *nc >= 2 {
                                dup_n = true;
                            }
                        }
                    }
                }
                let fallback = reg.find_card_idx(321001).unwrap_or(0);
                let count = usize::from(dup_e) + usize::from(dup_w) + usize::from(dup_n);
                for _ in 0..count {
                    if p.hands.len() < MAX_HANDS {
                        p.hands.push(HandCard {
                            def_idx: fallback,
                            cost_delta: 0,
                            conductive: 0,
                        });
                    }
                }
            }
            EffectOp::NarzissenkreuzAdventure => {
                let (dup_e, dup_w, dup_n) = {
                    let p = &state.players[who as usize];
                    let mut elems = [0u8; 8];
                    let mut weapons = [0u8; 6];
                    let mut nations = [0u8; 8];
                    let (mut de, mut dw, mut dn) = (false, false, false);
                    for ch in &p.characters {
                        let cd = &reg.characters[ch.def_idx as usize];
                        let ei = cd.element.idx();
                        if ei < 8 {
                            elems[ei] += 1;
                            if elems[ei] >= 2 {
                                de = true;
                            }
                        }
                        for (w, wc) in weapons.iter_mut().enumerate() {
                            if (cd.tags & (1 << w)) != 0 {
                                *wc += 1;
                                if *wc >= 2 {
                                    dw = true;
                                }
                            }
                        }
                        for (n, nc) in nations.iter_mut().enumerate() {
                            if (cd.tags & (1 << (8 + n))) != 0 {
                                *nc += 1;
                                if *nc >= 2 {
                                    dn = true;
                                }
                            }
                        }
                    }
                    (de, dw, dn)
                };
                if dup_e {
                    let p = &mut state.players[who as usize];
                    let mut best_c = p.active_idx as usize;
                    let mut best_missing = -1i8;
                    for (c, ch) in p.characters.iter().enumerate() {
                        if ch.is_alive() {
                            let m = ch.max_hp - ch.hp;
                            if m > best_missing {
                                best_missing = m;
                                best_c = c;
                            }
                        }
                    }
                    if p.characters[best_c].is_alive() {
                        p.characters[best_c].hp =
                            (p.characters[best_c].hp + 1).min(p.characters[best_c].max_hp);
                    }
                }
                if dup_w {
                    draw_cards(&mut state.players[who as usize], 1);
                }
                if dup_n {
                    let p = &mut state.players[who as usize];
                    let has_spot = p.supports.iter().any(|sp| {
                        matches!(reg.cards[sp.def_idx as usize].official_id, 321032..=321034)
                    });
                    if !has_spot
                        && p.supports.len() < MAX_SUPPORTS
                        && let Some(cidx) = reg.find_card_idx(321032)
                    {
                        p.supports.push(SupportInst {
                            def_idx: cidx,
                            usage: 255,
                            round_used: 0,
                            counter: 1,
                        });
                    }
                }
            }
            EffectOp::RouletteSpecial => {
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    state.players[who as usize].active_idx as usize
                };
                for _ in 0..4 {
                    match state.rng.next_bound(4) {
                        0 => {
                            let ch = &mut state.players[who as usize].characters[idx];
                            if ch.is_alive() {
                                ch.hp = (ch.hp + 2).min(ch.max_hp);
                            }
                        }
                        1 => {
                            let ch = &mut state.players[who as usize].characters[idx];
                            if ch.is_alive() {
                                ch.max_hp = ch.max_hp.saturating_add(1).min(30);
                                ch.hp = ch.hp.saturating_add(1).min(ch.max_hp);
                            }
                        }
                        _ => {}
                    }
                }
            }
            EffectOp::FurinaTalentSkill => {
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    state.players[who as usize].active_idx as usize
                };
                let cid = reg.characters
                    [state.players[who as usize].characters[idx].def_idx as usize]
                    .official_id;
                let skill_id = if cid == 1211 { 12112 } else { 12122 };
                if let Some(sidx) = reg.find_skill_idx(skill_id) {
                    let sdef = &reg.skills[sidx as usize];
                    let caster_char_idx = state.players[who as usize].active_idx;
                    let pre_combat_len = state.players[who as usize].combat_statuses.len();
                    execute_skill_body(reg, state, who, target_slot, sdef);
                    state.pending_post_skill = Some(PendingPostSkill {
                        caster: who,
                        caster_char_idx,
                        skill_type: sdef.skill_type,
                        gain_energy: sdef.gain_energy,
                        pre_combat_len: pre_combat_len as u8,
                        skill_idx: sidx,
                    });
                }
            }
            EffectOp::PlungingStrike => {
                if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    let next = target_slot - 1;
                    let p = &mut state.players[who as usize];
                    if p.characters[next as usize].is_alive() {
                        p.active_idx = next;
                        p.plunging = PlungingStatus::Consumed;
                        on_char_become_active(reg, p, next as usize);
                        let cdef = &reg.characters[p.active().def_idx as usize];
                        if let Some(&sidx) = cdef.skill_idxs.first() {
                            let sdef = &reg.skills[sidx as usize];
                            let pre_combat_len = state.players[who as usize].combat_statuses.len();
                            execute_skill_body(reg, state, who, 0, sdef);
                            state.pending_post_skill = Some(PendingPostSkill {
                                caster: who,
                                caster_char_idx: next,
                                skill_type: sdef.skill_type,
                                gain_energy: sdef.gain_energy,
                                pre_combat_len: pre_combat_len as u8,
                                skill_idx: sidx,
                            });
                        }
                    }
                }
            }
            EffectOp::TartagliaBurst => {
                let has_ranged = reg.find_status_idx(112041).is_some_and(|ridx| {
                    state.players[who as usize]
                        .active()
                        .statuses
                        .iter()
                        .any(|s| s.def_idx == ridx)
                });
                let def_idx = state.players[opp as usize].active_idx as usize;
                if has_ranged {
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        def_idx,
                        DamageType::Hydro,
                        5,
                        skill_type,
                    );
                    let act = state.players[who as usize].active_mut();
                    if act.is_alive() {
                        act.energy = (act.energy + 2).min(act.max_energy);
                    }
                    if let Some(rip) = reg.find_status_idx(112043) {
                        add_char_status(reg, &mut state.players[opp as usize], def_idx, rip);
                    }
                } else {
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        def_idx,
                        DamageType::Hydro,
                        7,
                        skill_type,
                    );
                }
            }
            EffectOp::SethosNormalPassive => {
                let energy = state.players[who as usize].active().energy;
                if energy > 0 {
                    state.players[who as usize].active_mut().energy = 0;
                    // Target opponent character with lowest HP (first tie-breaker by slot index)
                    let mut best_c = state.players[opp as usize].active_idx as usize;
                    let mut best_hp = i8::MAX;
                    for (c, ch) in state.players[opp as usize].characters.iter().enumerate() {
                        if ch.is_alive() && ch.hp < best_hp {
                            best_hp = ch.hp;
                            best_c = c;
                        }
                    }
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        best_c,
                        DamageType::Piercing,
                        (energy + 1) as i8,
                        SkillType::Passive,
                    );
                }
            }
            EffectOp::XilonenBurst => {
                let def_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    def_idx,
                    DamageType::Geo,
                    2,
                    skill_type,
                );
                // Xilonen starts with 3 Source Samples: each distinct Pyro/Hydro/Electro/Cryo teammate
                // converts 1 Geo sample into an elemental sample (draw = 1 + geo_samples, heal = 1 + elem_samples).
                let tmask = team_elem_mask(reg, &state.players[who as usize]);
                let non_geo_phec = [
                    DiceType::Pyro,
                    DiceType::Hydro,
                    DiceType::Electro,
                    DiceType::Cryo,
                ]
                .iter()
                .filter(|d| (tmask & (1 << d.idx())) != 0)
                .count()
                .min(3);
                let geo_samples = 3 - non_geo_phec;
                let heal_amt = (1 + non_geo_phec) as i8;
                let draw_amt = 1 + geo_samples;
                // Heal most injured ally
                let p = &mut state.players[who as usize];
                let mut best_c = p.active_idx as usize;
                let mut best_missing = -1i8;
                for (c, ch) in p.characters.iter().enumerate() {
                    if ch.is_alive() {
                        let missing = ch.max_hp - ch.hp;
                        if missing > best_missing {
                            best_missing = missing;
                            best_c = c;
                        }
                    }
                }
                if p.characters[best_c].is_alive() {
                    p.characters[best_c].hp =
                        (p.characters[best_c].hp + heal_amt).min(p.characters[best_c].max_hp);
                }
                draw_cards(p, draw_amt);
            }
            EffectOp::SkirkBurst => {
                // Cost payment already deducted 2 special_energy; consume all remaining
                let rem = state.players[who as usize].active().special_energy;
                let sub = rem.saturating_add(2);
                state.players[who as usize].active_mut().special_energy = 0;
                let standby_dmg = if sub >= 7 { 3 } else { 2 };
                let opp_active = state.players[opp as usize].active_idx as usize;
                for c in 0..MAX_CHARS {
                    if c != opp_active && state.players[opp as usize].characters[c].is_alive() {
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            c,
                            DamageType::Piercing,
                            standby_dmg,
                            SkillType::Passive,
                        );
                    }
                }
                let def_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    def_idx,
                    DamageType::Cryo,
                    sub as i8,
                    skill_type,
                );
            }
            EffectOp::RhodeiaSummon { count } => {
                const MIMICS: [OfficialId; 3] = [122011, 122012, 122013];
                for _ in 0..count {
                    let mut rest = [0u32; 3];
                    let mut n_rest = 0usize;
                    for &mid in &MIMICS {
                        let exists = reg.find_summon_idx(mid).is_some_and(|sidx| {
                            state.players[who as usize]
                                .summons
                                .iter()
                                .any(|s| s.def_idx == sidx)
                        });
                        if !exists {
                            rest[n_rest] = mid;
                            n_rest += 1;
                        }
                    }
                    let chosen_id = if n_rest > 0 {
                        rest[state.rng.next_bound(n_rest)]
                    } else {
                        MIMICS[state.rng.next_bound(MIMICS.len())]
                    };
                    if let Some(sidx) = reg.find_summon_idx(chosen_id) {
                        add_summon(reg, &mut state.players[who as usize], sidx);
                    }
                }
            }
            EffectOp::ChioriSummon => {
                const USEFUL_DOLLS: [OfficialId; 5] = [116091, 116092, 116093, 116095, 116096];
                let has_talent = {
                    let act = state.players[who as usize].active();
                    act.talent_idx != INVALID_DEF
                        && reg.cards[act.talent_idx as usize].official_id == 216091
                };
                if has_talent && let Some(tidx) = reg.find_summon_idx(116094) {
                    add_summon(reg, &mut state.players[who as usize], tidx);
                }
                let count = if has_talent { 4 } else { 3 };
                let stop_idx = USEFUL_DOLLS.len() - count;
                // Exact match to TS `StateMutator.randomSubset(USEFUL_DOLLS, count)[0]` (`shuffleTail`)
                let mut pool = USEFUL_DOLLS;
                for i in (stop_idx..USEFUL_DOLLS.len()).rev() {
                    let j = state.rng.next_bound(i + 1);
                    pool.swap(i, j);
                }
                if let Some(sidx) = reg.find_summon_idx(pool[stop_idx]) {
                    add_summon(reg, &mut state.players[who as usize], sidx);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_damage(
    reg: &Registry,
    state: &mut GameState,
    attacker: u8,
    defender: u8,
    target_idx: usize,
    dmg_type: DamageType,
    base_value: i8,
    skill_type: SkillType,
) {
    if !state.players[defender as usize].characters[target_idx].is_alive() {
        return;
    }
    let mut dmg = base_value;

    let target_aura = state.players[defender as usize].characters[target_idx].aura;
    let lunar = state.players[attacker as usize].lunar_flags;
    let (new_aura, reaction) = resolve_reaction(target_aura, dmg_type, lunar);
    state.players[defender as usize].characters[target_idx].aura = new_aura;

    if let Some(r) = reaction {
        dmg += reaction_bonus_damage(r);
    }

    // Frozen Shatter: Physical or Pyro damage against a Frozen target deals +2 and removes Frozen
    if matches!(dmg_type, DamageType::Physical | DamageType::Pyro)
        && let Some(fpos) = state.players[defender as usize].characters[target_idx]
            .statuses
            .iter()
            .position(|s| s.def_idx == reg.frozen_status_idx)
    {
        state.players[defender as usize].characters[target_idx]
            .statuses
            .remove(fpos);
        dmg += 2;
    }

    let defender_hp = state.players[defender as usize].characters[target_idx].hp;
    if dmg_type != DamageType::Piercing
        && (state.players[attacker as usize].listen_mask & event_mask::ON_INCREASE_DAMAGE) != 0
    {
        dmg = apply_increase_damage_hooks(
            reg,
            &mut state.players[attacker as usize],
            dmg,
            dmg_type,
            skill_type,
            defender_hp,
        );
    }

    // A Thousand Floating Dreams (311104): +1 damage when any teammate triggers a reaction (2/round per holder)
    if reaction.is_some()
        && skill_type != SkillType::Passive
        && (state.players[attacker as usize].special_flags & special_flag::HAS_FLOATING_DREAMS) != 0
    {
        let att = &mut state.players[attacker as usize];
        for ch in &mut att.characters {
            if ch.is_alive()
                && ch.weapon_idx != INVALID_DEF
                && reg.cards[ch.weapon_idx as usize].official_id == 311104
                && ch.weapon_round_used < 2
            {
                ch.weapon_round_used += 1;
                dmg += 1;
            }
        }
    }

    let is_defender_active = state.players[defender as usize].active_idx as usize == target_idx;
    if dmg_type != DamageType::Piercing
        && dmg > 0
        && (state.players[defender as usize].listen_mask & event_mask::ON_REDUCE_DAMAGE) != 0
    {
        dmg = apply_reduce_damage_hooks(
            reg,
            &mut state.players[defender as usize],
            target_idx,
            is_defender_active,
            dmg,
        );
    }

    let mut defeated_now = false;
    if dmg > 0 {
        let ch = &mut state.players[defender as usize].characters[target_idx];
        let was_alive = ch.is_alive();
        ch.hp = (ch.hp - dmg).max(0);
        if was_alive && ch.hp == 0 {
            defeated_now = true;
            ch.alive = false;
            ch.aura = Aura::None;
            ch.energy = 0;
            ch.statuses.clear();
            state.players[defender as usize].has_defeated_this_round = true;
            recompute_listen_mask(reg, &mut state.players[defender as usize]);
        }
    }
    if defeated_now
        && (state.players[attacker as usize].special_flags & special_flag::HAS_GAMBLERS) != 0
    {
        // Gambler's Earrings (`312004`): active character gains +2 Omni on enemy KO (max 3/match)
        let att = &mut state.players[attacker as usize];
        let a_idx = att.active_idx as usize;
        let art = att.characters[a_idx].artifact_idx;
        if art != INVALID_DEF
            && reg.cards[art as usize].official_id == CARD_GAMBLERS_EARRINGS
            && att.characters[a_idx].is_alive()
            && att.characters[a_idx].artifact_match_used < 3
        {
            att.characters[a_idx].artifact_match_used += 1;
            att.dice.add(DiceType::Omni, 2);
        }
    }
    // Veteran's Visage (312023): on damaged (active or standby), 1st/round +1 self elem die, 2nd/round draw 1
    if dmg > 0
        && (state.players[defender as usize].special_flags & special_flag::HAS_VETERANS_VISAGE) != 0
        && state.players[defender as usize].characters[target_idx].is_alive()
    {
        let art = state.players[defender as usize].characters[target_idx].artifact_idx;
        if art != INVALID_DEF
            && reg.cards[art as usize].official_id == 312023
            && state.players[defender as usize].characters[target_idx].artifact_round_used < 2
        {
            let used = state.players[defender as usize].characters[target_idx].artifact_round_used;
            state.players[defender as usize].characters[target_idx].artifact_round_used = used + 1;
            if used == 0 {
                let elem = reg.characters
                    [state.players[defender as usize].characters[target_idx].def_idx as usize]
                    .element;
                state.players[defender as usize].dice.add(elem, 1);
            } else {
                draw_cards(&mut state.players[defender as usize], 1);
            }
        }
    }
    // Artifact `on damaged` hooks (e.g. Tenacity of the Millelith 312010)
    if dmg > 0
        && is_defender_active
        && state.players[defender as usize].characters[target_idx].is_alive()
        && (state.players[defender as usize].listen_mask & event_mask::ON_AFTER_DAMAGE) != 0
    {
        let art = state.players[defender as usize].characters[target_idx].artifact_idx;
        if art != INVALID_DEF {
            for tr in reg.cards[art as usize].ongoing_triggers {
                if let TriggerKind::OnDamagedOps {
                    per_round_limit,
                    ops,
                } = *tr
                {
                    let used =
                        state.players[defender as usize].characters[target_idx].artifact_round_used;
                    if per_round_limit == 0 || used < per_round_limit {
                        state.players[defender as usize].characters[target_idx]
                            .artifact_round_used += 1;
                        execute_ops(
                            reg,
                            state,
                            defender,
                            (target_idx + 1) as u8,
                            ops,
                            SkillType::Passive,
                        );
                        break;
                    }
                }
            }
        }
    }

    if let Some(r) = reaction {
        match r {
            Reaction::Overloaded => {
                if is_defender_active && state.players[defender as usize].alive_count() > 0 {
                    let p = &mut state.players[defender as usize];
                    if let Some(next) = p.next_alive_idx(p.active_idx)
                        && next != p.active_idx
                    {
                        p.active_idx = next;
                        on_char_become_active(reg, p, next as usize);
                    }
                }
            }
            Reaction::Superconduct | Reaction::ElectroCharged => {
                for c in 0..MAX_CHARS {
                    if c != target_idx && state.players[defender as usize].characters[c].is_alive()
                    {
                        apply_damage(
                            reg,
                            state,
                            attacker,
                            defender,
                            c,
                            DamageType::Piercing,
                            1,
                            SkillType::Passive,
                        );
                    }
                }
            }
            Reaction::LunarElectroCharged => {
                // Summon Thundercloud (205) and attach 1 Conductive to opp random hand card
                if let Some(tc_idx) = reg.find_summon_idx(205) {
                    add_summon(reg, &mut state.players[attacker as usize], tc_idx);
                }
                execute_ops(
                    reg,
                    state,
                    attacker,
                    0,
                    &[EffectOp::AttachConductiveOppHand { count: 1 }],
                    SkillType::Passive,
                );
                // Columbina talent (212171): +1 energy to first non-full ally (2/round)
                if (state.players[attacker as usize].special_flags
                    & special_flag::HAS_COLUMBINA_TALENT)
                    != 0
                {
                    for c in 0..MAX_CHARS {
                        let ch = state.players[attacker as usize].characters[c];
                        if ch.is_alive()
                            && ch.talent_idx != INVALID_DEF
                            && reg.cards[ch.talent_idx as usize].official_id == 212171
                            && ch.talent_round_used < 2
                        {
                            state.players[attacker as usize].characters[c].talent_round_used += 1;
                            let att = &mut state.players[attacker as usize];
                            for ally in &mut att.characters {
                                if ally.is_alive() && ally.energy < ally.max_energy {
                                    ally.energy += 1;
                                    break;
                                }
                            }
                            break;
                        }
                    }
                }
            }
            Reaction::Frozen => {
                if state.players[defender as usize].characters[target_idx].is_alive() {
                    add_char_status(
                        reg,
                        &mut state.players[defender as usize],
                        target_idx,
                        reg.frozen_status_idx,
                    );
                }
            }
            Reaction::SwirlCryo
            | Reaction::SwirlHydro
            | Reaction::SwirlPyro
            | Reaction::SwirlElectro => {
                if let Some(swirl_elem) = r.swirl_damage_type() {
                    // Large Wind Spirit (`115011`): absorbs first Swirled element (stored in `round_used`)
                    for sm in state.players[attacker as usize].summons.iter_mut() {
                        if reg.summons[sm.def_idx as usize].official_id == SUMMON_LARGE_WIND_SPIRIT
                            && sm.round_used == 0
                        {
                            sm.round_used = swirl_elem as u8;
                        }
                    }
                    for c in 0..MAX_CHARS {
                        if c != target_idx
                            && state.players[defender as usize].characters[c].is_alive()
                        {
                            apply_damage(
                                reg,
                                state,
                                attacker,
                                defender,
                                c,
                                swirl_elem,
                                1,
                                SkillType::Passive,
                            );
                        }
                    }
                }
            }
            Reaction::CrystallizeCryo
            | Reaction::CrystallizeHydro
            | Reaction::CrystallizePyro
            | Reaction::CrystallizeElectro => {
                add_combat_status(
                    reg,
                    &mut state.players[attacker as usize],
                    reg.crystallize_shield_idx,
                );
            }
            Reaction::LunarCrystallizeHydro => {
                if let Some(cidx) = reg.find_card_idx(211) {
                    let att = &mut state.players[attacker as usize];
                    if att.hands.len() < MAX_HANDS {
                        att.hands.push(HandCard {
                            def_idx: cidx,
                            cost_delta: 0,
                            conductive: 0,
                        });
                    }
                }
            }
            Reaction::Burning => {
                add_summon(
                    reg,
                    &mut state.players[attacker as usize],
                    reg.burning_flame_summon_idx,
                );
            }
            Reaction::Bloom => {
                let has_bounty = state.players[attacker as usize]
                    .combat_statuses
                    .iter()
                    .any(|s| s.def_idx == reg.golden_chalice_idx);
                if has_bounty {
                    add_summon(
                        reg,
                        &mut state.players[attacker as usize],
                        reg.bountiful_core_idx,
                    );
                } else {
                    add_combat_status(
                        reg,
                        &mut state.players[attacker as usize],
                        reg.dendro_core_idx,
                    );
                }
            }
            Reaction::LunarBloom => {
                execute_ops(
                    reg,
                    state,
                    attacker,
                    0,
                    &[EffectOp::AttachCostReductionRandomHand],
                    SkillType::Passive,
                );
            }
            Reaction::Quicken => {
                add_combat_status(
                    reg,
                    &mut state.players[attacker as usize],
                    reg.catalyze_field_idx,
                );
            }
            Reaction::Melt | Reaction::Vaporize => {}
        }
        // Elemental Blessing support `on dealReaction` (dispose & add first candidate blessing card)
        fire_reaction_blessing_supports(reg, &mut state.players[attacker as usize], r);
        if (state.players[attacker as usize].special_flags & special_flag::HAS_CITLALI_ITZPAPA) != 0
        {
            trigger_citlali_nightsoul_gain(reg, state, attacker);
        }
    }
}

#[inline]
fn fire_reaction_blessing_supports(reg: &Registry, p: &mut PlayerState, r: Reaction) {
    if (p.listen_mask & event_mask::ON_AFTER_DAMAGE) == 0 {
        return;
    }
    let rbit = r.bit();
    let mut si = 0;
    while si < p.supports.len() {
        let sp = p.supports.as_slice()[si];
        let mut matched_card: Option<DefIdx> = None;
        for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
            if let TriggerKind::OnReactionDisposeCreateCard {
                reaction_mask,
                card_idx,
            } = *tr
                && (reaction_mask & rbit) != 0
            {
                matched_card = Some(card_idx);
                break;
            }
        }
        if let Some(cidx) = matched_card {
            p.supports.remove(si);
            if p.hands.len() < MAX_HANDS {
                p.hands.push(HandCard {
                    def_idx: cidx,
                    cost_delta: 0,
                    conductive: 0,
                });
            }
            recompute_listen_mask(reg, p);
        } else {
            si += 1;
        }
    }
}

/// Citlali (1114) `SongsOfProfoundMystery` + `Itzpapa` (111143): once/round on selectCard or reaction,
/// Citlali gains +1 Nightsoul; reaching 2 Nightsoul fires 1 Cryo damage to opp active.
#[inline]
fn trigger_citlali_nightsoul_gain(reg: &Registry, state: &mut GameState, who: u8) {
    let mut hit_two = false;
    let p = &mut state.players[who as usize];
    'outer: for ch in &mut p.characters {
        if !ch.is_alive() || reg.characters[ch.def_idx as usize].official_id != 1114 {
            continue;
        }
        for st in ch.statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id == 111141 && st.round_used == 0 {
                st.round_used = 1;
                if st.counter < 2 {
                    st.counter += 1;
                    if st.counter == 2 {
                        hit_two = true;
                    }
                }
                break 'outer;
            }
        }
    }
    if hit_two {
        let opp = who ^ 1;
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Cryo,
            1,
            SkillType::Passive,
        );
    }
}

fn apply_increase_damage_hooks(
    reg: &Registry,
    p: &mut PlayerState,
    mut dmg: i8,
    dmg_type: DamageType,
    skill_type: SkillType,
    defender_hp: i8,
) -> i8 {
    let active_idx = p.active_idx as usize;
    let active_hp = p.characters[active_idx].hp.max(0) as u8;
    let has_shield = p.combat_statuses.iter().any(|st| {
        reg.statuses[st.def_idx as usize].triggers.iter().any(|t| {
            matches!(
                t,
                TriggerKind::ReduceDamage {
                    is_shield: true,
                    ..
                }
            )
        })
    }) || p.characters[active_idx].statuses.iter().any(|st| {
        reg.statuses[st.def_idx as usize].triggers.iter().any(|t| {
            matches!(
                t,
                TriggerKind::ReduceDamage {
                    is_shield: true,
                    ..
                }
            )
        })
    });

    // 0. Dominance of Earth (`216031`) boosts friendly Geo summon damage when Zhongli has HP >= 7
    if skill_type == SkillType::Passive && dmg_type == DamageType::Geo {
        for ch in &mut p.characters {
            if ch.is_alive()
                && ch.hp >= 7
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == CARD_DOMINANCE_OF_EARTH
                && ch.talent_round_used < 3
            {
                dmg += 1;
                ch.talent_round_used += 1;
                break;
            }
        }
    }

    // 1. Equipped Weapon / Talent damage bonus (e.g. Wolf's Gravestone / Skyward Harp / Vortex Vanquisher / Dominance of Earth)
    if skill_type != SkillType::Passive {
        let w_idx = p.characters[active_idx].weapon_idx;
        if w_idx != INVALID_DEF {
            if reg.cards[w_idx as usize].official_id == CARD_WOLFS_GRAVESTONE && defender_hp <= 6 {
                // Wolf's Gravestone deals +3 total (+1 base + 2 bonus) against targets with HP <= 6
                dmg += 2;
            }
            for tr in reg.cards[w_idx as usize].ongoing_triggers {
                if let TriggerKind::IncreaseDamage {
                    delta,
                    skill_filter,
                    elem_mask,
                    per_round_limit,
                    min_hp,
                    require_shield,
                    ..
                } = *tr
                {
                    let used = p.characters[active_idx].weapon_round_used;
                    if skill_filter.is_none_or(|sf| sf == skill_type)
                        && (elem_mask == 0 || (elem_mask & (1u16 << (dmg_type as u8))) != 0)
                        && (per_round_limit == 0 || used < per_round_limit)
                        && active_hp >= min_hp
                        && (!require_shield || has_shield)
                    {
                        dmg += delta;
                        if per_round_limit > 0 {
                            p.characters[active_idx].weapon_round_used += 1;
                        }
                    }
                }
            }
        }
        let t_idx = p.characters[active_idx].talent_idx;
        if t_idx != INVALID_DEF {
            for tr in reg.cards[t_idx as usize].ongoing_triggers {
                if let TriggerKind::IncreaseDamage {
                    delta,
                    skill_filter,
                    elem_mask,
                    per_round_limit,
                    min_hp,
                    require_shield,
                    ..
                } = *tr
                {
                    let used = p.characters[active_idx].talent_round_used;
                    if skill_filter.is_none_or(|sf| sf == skill_type)
                        && (elem_mask == 0 || (elem_mask & (1u16 << (dmg_type as u8))) != 0)
                        && (per_round_limit == 0 || used < per_round_limit)
                        && active_hp >= min_hp
                        && (!require_shield || has_shield)
                    {
                        dmg += delta;
                        if per_round_limit > 0 {
                            p.characters[active_idx].talent_round_used += 1;
                        }
                    }
                }
            }
        }
    }

    // 2. Active character statuses
    let mut removed_any = false;
    let mut i = 0;
    while i < p.characters[active_idx].statuses.len() {
        let st = p.characters[active_idx].statuses.as_slice()[i];
        let mut remove = false;
        for tr in reg.statuses[st.def_idx as usize].triggers {
            if let TriggerKind::IncreaseDamage {
                delta,
                skill_filter,
                elem_mask,
                consume_usage,
                per_round_limit,
                ..
            } = *tr
                && skill_filter.is_none_or(|sf| sf == skill_type)
                && (elem_mask == 0 || (elem_mask & (1u16 << (dmg_type as u8))) != 0)
                && (per_round_limit == 0 || st.round_used < per_round_limit)
            {
                dmg += delta;
                let st_mut = p.characters[active_idx].statuses.get_mut(i).unwrap();
                st_mut.round_used += 1;
                if consume_usage {
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
                break;
            }
        }
        if remove {
            p.characters[active_idx].statuses.remove(i);
            removed_any = true;
        } else {
            i += 1;
        }
    }

    // 3. Combat statuses
    let mut double_triggered = false;
    let mut j = 0;
    while j < p.combat_statuses.len() {
        let st = p.combat_statuses.as_slice()[j];
        let mut remove = false;
        for tr in reg.statuses[st.def_idx as usize].triggers {
            match *tr {
                TriggerKind::IncreaseDamage {
                    delta,
                    skill_filter,
                    elem_mask,
                    consume_usage,
                    min_hp,
                    require_shield,
                    ..
                } => {
                    let skill_ok = if st.def_idx == reg.inspiration_field_idx {
                        skill_type != SkillType::Passive
                    } else {
                        skill_filter.is_none_or(|sf| sf == skill_type)
                    };
                    if skill_ok
                        && (elem_mask == 0 || (elem_mask & (1u16 << (dmg_type as u8))) != 0)
                        && active_hp >= min_hp
                        && (!require_shield || has_shield)
                    {
                        dmg += delta;
                        if consume_usage {
                            let st_mut = p.combat_statuses.get_mut(j).unwrap();
                            st_mut.usage = st_mut.usage.saturating_sub(1);
                            if st_mut.usage == 0 {
                                remove = true;
                            }
                        }
                    }
                }
                TriggerKind::DoubleDamage { consume_usage } if skill_type != SkillType::Passive => {
                    double_triggered = true;
                    if consume_usage {
                        let st_mut = p.combat_statuses.get_mut(j).unwrap();
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            remove = true;
                        }
                    }
                }
                _ => {}
            }
        }
        if remove {
            p.combat_statuses.remove(j);
            removed_any = true;
        } else {
            j += 1;
        }
    }
    if double_triggered {
        dmg = dmg.saturating_mul(2);
    }
    if removed_any {
        recompute_listen_mask(reg, p);
    }
    dmg
}

fn apply_reduce_damage_hooks(
    reg: &Registry,
    p: &mut PlayerState,
    target_idx: usize,
    is_active: bool,
    mut dmg: i8,
) -> i8 {
    let mut removed_any = false;
    let mut i = 0;
    while i < p.characters[target_idx].statuses.len() && dmg > 0 {
        let st = p.characters[target_idx].statuses.as_slice()[i];
        let mut remove = false;
        for tr in reg.statuses[st.def_idx as usize].triggers {
            if let TriggerKind::ReduceDamage {
                delta,
                min_trigger_dmg,
                consume_usage,
                ..
            } = *tr
                && dmg >= min_trigger_dmg
            {
                dmg = (dmg - delta).max(0);
                if consume_usage {
                    let st_mut = p.characters[target_idx].statuses.get_mut(i).unwrap();
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
                break;
            }
        }
        if remove {
            p.characters[target_idx].statuses.remove(i);
            removed_any = true;
        } else {
            i += 1;
        }
    }

    if !is_active || dmg <= 0 {
        if removed_any {
            recompute_listen_mask(reg, p);
        }
        return dmg;
    }

    let mut s = 0;
    while s < p.summons.len() && dmg > 0 {
        let sm = p.summons.as_slice()[s];
        if sm.def_idx == reg.reflection_summon_idx && sm.round_used == 0 {
            dmg = (dmg - 1).max(0);
            p.summons.get_mut(s).unwrap().round_used = 1;
        }
        s += 1;
    }

    let mut j = 0;
    while j < p.combat_statuses.len() && dmg > 0 {
        let st = p.combat_statuses.as_slice()[j];
        let mut remove = false;
        for tr in reg.statuses[st.def_idx as usize].triggers {
            if let TriggerKind::ReduceDamage {
                delta,
                min_trigger_dmg,
                is_shield,
                consume_usage,
            } = *tr
                && dmg >= min_trigger_dmg
            {
                if is_shield {
                    let absorb = (st.usage as i8).min(dmg);
                    dmg -= absorb;
                    let st_mut = p.combat_statuses.get_mut(j).unwrap();
                    st_mut.usage -= absorb as u8;
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                } else {
                    dmg = (dmg - delta).max(0);
                    if consume_usage {
                        let st_mut = p.combat_statuses.get_mut(j).unwrap();
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            remove = true;
                        }
                    }
                }
                break;
            }
        }
        if remove {
            p.combat_statuses.remove(j);
            removed_any = true;
        } else {
            j += 1;
        }
    }

    if removed_any {
        recompute_listen_mask(reg, p);
    }
    dmg
}

#[inline]
fn add_summon(reg: &Registry, p: &mut PlayerState, def_idx: DefIdx) {
    let sdef = &reg.summons[def_idx as usize];
    if sdef.initial_usage == 0 {
        return;
    }
    // Oz01 (`114012`) conflicts with & replaces base Oz (`114011`)
    if def_idx == reg.oz01_summon_idx
        && let Some(pos) = p
            .summons
            .iter()
            .position(|s| s.def_idx == reg.oz_summon_idx)
    {
        p.summons.remove(pos);
    } else if def_idx == reg.oz_summon_idx
        && let Some(sm) = p
            .summons
            .iter_mut()
            .find(|s| s.def_idx == reg.oz01_summon_idx)
    {
        sm.usage = sm.usage.max(sdef.initial_usage).min(sdef.max_usage);
        return;
    }
    for sm in p.summons.iter_mut() {
        if sm.def_idx == def_idx {
            if sdef.append_usage {
                sm.usage = sm
                    .usage
                    .saturating_add(sdef.initial_usage)
                    .min(sdef.max_usage);
            } else {
                sm.usage = sm.usage.max(sdef.initial_usage).min(sdef.max_usage);
            }
            if def_idx == reg.reflection_summon_idx {
                sm.round_used = 0;
            }
            return;
        }
    }
    if p.summons.len() < MAX_SUMMONS {
        p.summons.push(SummonInst {
            def_idx,
            usage: sdef.initial_usage,
            round_used: 0,
        });
        p.listen_mask |= sdef.listen_mask;
        if sdef.official_id == 116041 {
            p.special_flags |= special_flag::HAS_SOLAR_ISOTOMA;
        }
        if def_idx == reg.bountiful_core_idx {
            p.special_flags |= special_flag::HAS_BOUNTIFUL_CORE;
        }
    }
}

#[inline]
fn add_combat_status(reg: &Registry, p: &mut PlayerState, def_idx: DefIdx) {
    let sdef = &reg.statuses[def_idx as usize];
    for st in p.combat_statuses.iter_mut() {
        if st.def_idx == def_idx {
            if sdef.append_usage {
                st.usage = st
                    .usage
                    .saturating_add(sdef.initial_usage)
                    .min(sdef.max_usage);
            } else {
                // Take max without clamping down shields boosted above initial_usage (e.g. Vortex Vanquisher)
                st.usage = st.usage.max(sdef.initial_usage);
            }
            return;
        }
    }
    p.combat_statuses.push(StatusInst {
        def_idx,
        usage: sdef.initial_usage,
        round_used: 0,
        duration: if sdef.one_duration { 1 } else { 0 },
        counter: 0,
    });
    p.listen_mask |= sdef.listen_mask;
    match sdef.official_id {
        300001 => p.special_flags |= special_flag::HAS_ANCIENT_COURTYARD,
        111143 => p.special_flags |= special_flag::HAS_CITLALI_ITZPAPA,
        _ => {}
    }
}

#[inline]
fn add_char_status(reg: &Registry, p: &mut PlayerState, char_idx: usize, def_idx: DefIdx) {
    let sdef = &reg.statuses[def_idx as usize];
    let ch = &mut p.characters[char_idx];
    for st in ch.statuses.iter_mut() {
        if st.def_idx == def_idx {
            if sdef.append_usage {
                st.usage = st
                    .usage
                    .saturating_add(sdef.initial_usage)
                    .min(sdef.max_usage);
            } else {
                st.usage = st.usage.max(sdef.initial_usage).min(sdef.max_usage);
            }
            return;
        }
    }
    ch.statuses.push(StatusInst {
        def_idx,
        usage: sdef.initial_usage,
        round_used: 0,
        duration: if sdef.one_duration { 1 } else { 0 },
        counter: if sdef.official_id == 111141 { 1 } else { 0 },
    });
    p.listen_mask |= sdef.listen_mask;
    match sdef.official_id {
        111162 => p.special_flags |= special_flag::HAS_SEVENPHASE_FLASH,
        113061 | 113062 => p.special_flags |= special_flag::HAS_EXPLOSIVE_SPARK,
        _ => {}
    }
    if sdef
        .triggers
        .iter()
        .any(|t| matches!(t, TriggerKind::DisableSkill))
    {
        p.special_flags |= special_flag::HAS_FROZEN_OR_DISABLE;
    }
    if sdef.prepare_skill_idx != INVALID_DEF {
        p.special_flags |= special_flag::HAS_PREPARED_SKILL;
    }
}

fn run_end_phase(reg: &Registry, state: &mut GameState) {
    state.phase = Phase::End;
    for p in &mut state.players {
        p.declared_end = false;
    }
    state.end_phase_order_idx = 0;
    state.end_phase_summon_idx = 0;
    state.end_phase_summon_limit = 0;
    continue_end_phase(reg, state);
}

fn continue_end_phase(reg: &Registry, state: &mut GameState) {
    let first = if state.first_end_player <= 1 {
        state.first_end_player
    } else {
        state.config.host_who & 1
    };
    let order = [first, first ^ 1];

    while (state.end_phase_order_idx as usize) < 2 {
        if check_winner(state) {
            return;
        }
        let o_idx = state.end_phase_order_idx;
        let who = order[o_idx as usize];
        let opp = who ^ 1;

        if (state.players[who as usize].listen_mask & event_mask::ON_END_PHASE) != 0 {
            // 0. Character end-phase debuffs/statuses on `who` (e.g. Nilou's Lingering Aeon)
            if state.end_phase_summon_idx == 0 {
                for c_idx in 0..MAX_CHARS {
                    if check_winner(state) {
                        return;
                    }
                    let mut k = 0;
                    while k < state.players[who as usize].characters[c_idx].statuses.len() {
                        let st = state.players[who as usize].characters[c_idx]
                            .statuses
                            .as_slice()[k];
                        let mut remove = false;
                        if st.def_idx == reg.lingering_aeon_idx {
                            if let Some(st_mut) = state.players[who as usize].characters[c_idx]
                                .statuses
                                .get_mut(k)
                            {
                                st_mut.usage = st_mut.usage.saturating_sub(1);
                                if st_mut.usage == 0 {
                                    remove = true;
                                }
                            }
                            if remove {
                                state.players[who as usize].characters[c_idx]
                                    .statuses
                                    .remove(k);
                            }
                            if state.players[who as usize].characters[c_idx].is_alive() {
                                apply_damage(
                                    reg,
                                    state,
                                    opp,
                                    who,
                                    c_idx,
                                    DamageType::Hydro,
                                    2,
                                    SkillType::Passive,
                                );
                            }
                        }
                        if !remove {
                            k += 1;
                        }
                    }
                }
                state.end_phase_summon_idx = 1;
                state.end_phase_summon_limit = state.players[who as usize].summons.len() as u8;
                if check_winner(state) {
                    return;
                }
                if !state.players[who as usize].active().is_alive()
                    && state.players[who as usize].alive_count() > 0
                {
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who,
                        next_turn_after: first,
                    };
                    return;
                }
            }

            // 1. Pre-existing summons belonging to `who` (summons spawned DURING End Phase wait until next round)
            let mut i = state.end_phase_summon_idx.saturating_sub(1) as usize;
            let mut limit = (state.end_phase_summon_limit as usize)
                .min(state.players[who as usize].summons.len());
            while i < limit {
                if check_winner(state) {
                    return;
                }
                let sm = state.players[who as usize].summons.as_slice()[i];
                let mut remove = false;
                if let TriggerKind::EndPhaseOps { ops } = reg.summons[sm.def_idx as usize].trigger {
                    if let Some(sm_mut) = state.players[who as usize].summons.get_mut(i) {
                        sm_mut.usage = sm_mut.usage.saturating_sub(1);
                        if sm_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    if remove {
                        state.players[who as usize].summons.remove(i);
                        limit = limit.saturating_sub(1);
                    }
                    if reg.summons[sm.def_idx as usize].official_id == SUMMON_LARGE_WIND_SPIRIT
                        && sm.round_used != 0
                    {
                        let absorbed = match sm.round_used {
                            1 => DamageType::Cryo,
                            2 => DamageType::Hydro,
                            3 => DamageType::Pyro,
                            4 => DamageType::Electro,
                            _ => DamageType::Anemo,
                        };
                        let def_idx = state.players[opp as usize].active_idx as usize;
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            def_idx,
                            absorbed,
                            2,
                            SkillType::Passive,
                        );
                    } else {
                        execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                    }
                }
                if !remove {
                    i += 1;
                }
                if check_winner(state) {
                    return;
                }
                if !state.players[opp as usize].active().is_alive()
                    && state.players[opp as usize].alive_count() > 0
                {
                    state.end_phase_summon_idx = (i + 1) as u8;
                    state.end_phase_summon_limit = limit as u8;
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who: opp,
                        next_turn_after: first,
                    };
                    return;
                }
            }

            // 2. Combat statuses belonging to `who` (e.g. Frostgrove Sanctuary 117111, Gravity Ripple 112172)
            let mut ci = 0;
            while ci < state.players[who as usize].combat_statuses.len() {
                if check_winner(state) {
                    return;
                }
                let st = state.players[who as usize].combat_statuses.as_slice()[ci];
                let mut remove = false;
                let mut fired_ops: Option<&'static [EffectOp]> = None;
                for tr in reg.statuses[st.def_idx as usize].triggers {
                    if let TriggerKind::EndPhaseOps { ops } = *tr {
                        if let Some(st_mut) =
                            state.players[who as usize].combat_statuses.get_mut(ci)
                        {
                            st_mut.usage = st_mut.usage.saturating_sub(1);
                            if st_mut.usage == 0 {
                                remove = true;
                            }
                        }
                        fired_ops = Some(ops);
                        break;
                    }
                }
                if remove {
                    state.players[who as usize].combat_statuses.remove(ci);
                }
                if let Some(ops) = fired_ops {
                    let counter_arg = st.counter.max(0) as u8;
                    execute_ops(reg, state, who, counter_arg, ops, SkillType::Passive);
                }
                if !remove {
                    ci += 1;
                }
            }

            // 2b. Character statuses belonging to `who` with EndPhaseOps (e.g. Charlotte SnappySilhouette 111101)
            for c_idx in 0..MAX_CHARS {
                if !state.players[who as usize].characters[c_idx].is_alive() {
                    continue;
                }
                let mut si = 0;
                while si < state.players[who as usize].characters[c_idx].statuses.len() {
                    if check_winner(state) {
                        return;
                    }
                    let st = state.players[who as usize].characters[c_idx]
                        .statuses
                        .as_slice()[si];
                    let mut remove = false;
                    let mut fired_ops: Option<&'static [EffectOp]> = None;
                    for tr in reg.statuses[st.def_idx as usize].triggers {
                        if let TriggerKind::EndPhaseOps { ops } = *tr {
                            if let Some(st_mut) = state.players[who as usize].characters[c_idx]
                                .statuses
                                .get_mut(si)
                            {
                                st_mut.usage = st_mut.usage.saturating_sub(1);
                                if st_mut.usage == 0 {
                                    remove = true;
                                }
                            }
                            fired_ops = Some(ops);
                            break;
                        }
                    }
                    if remove {
                        state.players[who as usize].characters[c_idx]
                            .statuses
                            .remove(si);
                    }
                    if let Some(ops) = fired_ops {
                        let slot_arg = ((c_idx + 1) as u8) | if st.usage == 1 { 0x80 } else { 0 };
                        execute_ops(reg, state, who, slot_arg, ops, SkillType::Passive);
                    }
                    if !remove {
                        si += 1;
                    }
                }
            }

            // Golden Troupe's Reward (312025) / Golden Troupe (312026): standby chars gain reward at end phase
            if (state.players[who as usize].special_flags & special_flag::HAS_GOLDEN_TROUPE) != 0 {
                let p = &mut state.players[who as usize];
                let act_i = p.active_idx as usize;
                for (c, ch) in p.characters.iter_mut().enumerate() {
                    if c != act_i && ch.is_alive() && ch.artifact_idx != INVALID_DEF {
                        match reg.cards[ch.artifact_idx as usize].official_id {
                            312025 => ch.artifact_match_used = (ch.artifact_match_used + 1).min(2),
                            312026 => ch.artifact_match_used = (ch.artifact_match_used + 2).min(4),
                            _ => {}
                        }
                    }
                }
            }

            // 3. Supports belonging to `who`
            let mut j = 0;
            while j < state.players[who as usize].supports.len() {
                let sp = state.players[who as usize].supports.as_slice()[j];
                let mut remove = false;
                for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
                    match *tr {
                        TriggerKind::EndPhaseOps { ops } => {
                            if let Some(sp_mut) = state.players[who as usize].supports.get_mut(j)
                                && sp_mut.usage != 255
                            {
                                sp_mut.usage = sp_mut.usage.saturating_sub(1);
                                if sp_mut.usage == 0 {
                                    remove = true;
                                }
                            }
                            if remove {
                                state.players[who as usize].supports.remove(j);
                            }
                            execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                        }
                        TriggerKind::LibenCollect => {
                            let p = &mut state.players[who as usize];
                            let mut collected = 0u8;
                            for idx in 0..8 {
                                if sp.counter + collected >= 3 {
                                    break;
                                }
                                if p.dice.count_idx(idx) > 0 {
                                    p.dice.remove(DiceType::from_idx(idx), 1);
                                    collected += 1;
                                }
                            }
                            if collected > 0
                                && let Some(sp_mut) = p.supports.get_mut(j)
                            {
                                sp_mut.counter += collected;
                            }
                        }
                        _ => {}
                    }
                }
                if !remove {
                    j += 1;
                }
            }
            recompute_listen_mask(reg, &mut state.players[who as usize]);
        }

        // Conductive attachments in `who`'s hand deal piercing damage to `who`'s highest-HP alive char
        if (state.players[who as usize].special_flags & special_flag::HAS_HAND_CONDUCTIVE) != 0 {
            let mut any_cond = false;
            for hi in 0..state.players[who as usize].hands.len() {
                if check_winner(state) {
                    return;
                }
                let layers = state.players[who as usize].hands.as_slice()[hi].conductive;
                if layers > 0 {
                    any_cond = true;
                    let mut best_c = None;
                    let mut best_hp = i8::MIN;
                    for (c, ch) in state.players[who as usize].characters.iter().enumerate() {
                        if ch.is_alive() && ch.hp > best_hp {
                            best_hp = ch.hp;
                            best_c = Some(c);
                        }
                    }
                    if let Some(c) = best_c {
                        apply_damage(
                            reg,
                            state,
                            opp,
                            who,
                            c,
                            DamageType::Piercing,
                            layers as i8,
                            SkillType::Passive,
                        );
                    }
                }
            }
            if !any_cond {
                state.players[who as usize].special_flags &= !special_flag::HAS_HAND_CONDUCTIVE;
            }
        }

        state.end_phase_order_idx += 1;
        state.end_phase_summon_idx = 0;
    }

    if check_winner(state) {
        return;
    }

    finish_end_phase_and_next_round(reg, state);
}

fn finish_end_phase_and_next_round(reg: &Registry, state: &mut GameState) {
    for p in &mut state.players {
        for ch in &mut p.characters {
            let mut i = 0;
            while i < ch.statuses.len() {
                let st = ch.statuses.as_slice()[i];
                let sdef = &reg.statuses[st.def_idx as usize];
                let mut remove = sdef.one_duration;
                if sdef.triggers.iter().any(|t| {
                    matches!(
                        t,
                        TriggerKind::InfuseNormal {
                            normal_only: true,
                            ..
                        }
                    )
                }) {
                    let st_mut = ch.statuses.get_mut(i).unwrap();
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
                if remove {
                    let removed_id = sdef.official_id;
                    ch.statuses.remove(i);
                    // SevenphaseFlash (111162) on selfDispose: transform Skirk01 (6605) back to Skirk (1116)
                    if removed_id == 111162
                        && reg.characters[ch.def_idx as usize].official_id == 6605
                        && let Some(skirk_idx) = reg.find_character_idx(1116)
                    {
                        ch.def_idx = skirk_idx;
                    }
                } else {
                    i += 1;
                }
            }
        }
        let mut j = 0;
        while j < p.combat_statuses.len() {
            let st = p.combat_statuses.as_slice()[j];
            let sdef = &reg.statuses[st.def_idx as usize];
            let mut remove = sdef.one_duration;
            if st.def_idx == reg.inspiration_field_idx {
                let st_mut = p.combat_statuses.get_mut(j).unwrap();
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    remove = true;
                }
            }
            if remove {
                p.combat_statuses.remove(j);
            } else {
                j += 1;
            }
        }
        recompute_listen_mask(reg, p);
        draw_cards(p, 2);
    }

    start_new_round(reg, state);
}

#[inline]
fn check_winner(state: &mut GameState) -> bool {
    let alive0 = state.players[0].alive_count();
    let alive1 = state.players[1].alive_count();
    if alive0 == 0 || alive1 == 0 {
        state.winner = if alive0 > 0 {
            0
        } else if alive1 > 0 {
            1
        } else {
            state.current_turn
        };
        state.phase = Phase::GameEnd;
        state.waiting = WaitingFor::GameOver;
        return true;
    }
    false
}

#[inline]
pub fn step_core(state: &mut GameState, action: Action) -> StepOutcome {
    step(CORE_REGISTRY, state, action)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::META_DECKS;

    #[test]
    fn all_eight_meta_decks_play_cleanly() {
        let mut buf = ActionBuf::new();
        for (i, d0) in META_DECKS.iter().enumerate() {
            for (j, d1) in META_DECKS.iter().enumerate() {
                let seed = ((i * 17 + j * 31 + 1) as u32) * 13;
                let mut state = new_game(CORE_REGISTRY, d0, d1, seed, GameConfig::default());
                let mut rng = MinStdRng::new(seed * 7 + 3);
                let mut steps = 0;
                while !state.is_terminal() && steps < 2500 {
                    legal_actions(CORE_REGISTRY, &state, &mut buf);
                    assert!(!buf.is_empty(), "deck {i} vs {j} had no legal actions");
                    let choice = buf.as_slice()[rng.next_bound(buf.len())];
                    step(CORE_REGISTRY, &mut state, choice);
                    steps += 1;
                }
                assert!(state.is_terminal(), "deck {i} vs {j} did not terminate");
            }
        }
    }

    #[test]
    fn random_teams_from_all_157_characters_play_cleanly() {
        let mut buf = ActionBuf::new();
        let all_chars = CORE_REGISTRY.characters;
        assert!(all_chars.len() >= 150);
        let default_cards = META_DECKS[0].cards;

        for t in 0..20usize {
            let c0 = [
                all_chars[(t * 3) % all_chars.len()].official_id,
                all_chars[(t * 3 + 1) % all_chars.len()].official_id,
                all_chars[(t * 3 + 2) % all_chars.len()].official_id,
            ];
            let c1 = [
                all_chars[(t * 5 + 7) % all_chars.len()].official_id,
                all_chars[(t * 5 + 8) % all_chars.len()].official_id,
                all_chars[(t * 5 + 9) % all_chars.len()].official_id,
            ];
            let mut state = new_game_from_ids(
                CORE_REGISTRY,
                &c0,
                &default_cards,
                &c1,
                &default_cards,
                (t as u32) + 501,
                GameConfig::default(),
            );
            let mut rng = MinStdRng::new((t as u32) * 991 + 11);
            let mut steps = 0;
            while !state.is_terminal() && steps < 2500 {
                legal_actions(CORE_REGISTRY, &state, &mut buf);
                assert!(!buf.is_empty());
                let choice = buf.as_slice()[rng.next_bound(buf.len())];
                step(CORE_REGISTRY, &mut state, choice);
                steps += 1;
            }
            assert!(
                state.is_terminal(),
                "random 157-char match {t} failed to terminate"
            );
        }
    }
}
