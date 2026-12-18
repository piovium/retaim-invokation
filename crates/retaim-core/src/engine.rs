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
    CONDUCTIVE_MASK, GameConfig, GameState, HandCard, HistoryEntry, MAX_CHARS, MAX_HANDS,
    MAX_HISTORY, MAX_PILE, MAX_SUMMONS, MAX_SUPPORTS, NO_TUNING_BIT, NOT_IN_INITIAL_PILE_BIT,
    PendingPostSkill, PlayerState, StatusInst, SummonInst, SupportInst, WaitingFor, default_char,
    history_kind, special_flag,
};
use crate::types::{
    Aura, CardKind, DamageType, DefIdx, DiceType, EquipmentSlot, INVALID_DEF, LunarFlags,
    OfficialId, Phase, PlungingStatus, Reaction, SkillType,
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
        end_phase_cond_mask: [0; 2],
        players: [p0, p1],
        history: [HistoryEntry::default(); MAX_HISTORY],
        history_head: 0,
        history_len: 0,
        phase_reaction_mask: 0,
        skip_next_turn_mask: 0,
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
        match cdef.official_id {
            1417 | 1418 => p.lunar_flags.0 |= LunarFlags::ELECTRO_CHARGED,
            1711 | 1712 => p.lunar_flags.0 |= LunarFlags::BLOOM,
            1614 => p.lunar_flags.0 |= LunarFlags::CRYSTALLIZE_HYDRO,
            1217 => {
                p.lunar_flags.0 |=
                    LunarFlags::ELECTRO_CHARGED | LunarFlags::BLOOM | LunarFlags::CRYSTALLIZE_HYDRO;
            }
            _ => {}
        }
    }
    p.listen_mask = listen_mask;

    let mut seen_talents = [INVALID_DEF; 8];
    let mut n_talents = 0usize;
    for &card_id in cards.iter().take(40) {
        if let Some(def_idx) = reg.find_card_idx(card_id) {
            let cd = &reg.cards[def_idx as usize];
            if cd.talent_char_id != 0
                && !seen_talents[..n_talents].contains(&def_idx)
                && n_talents < seen_talents.len()
            {
                seen_talents[n_talents] = def_idx;
                n_talents += 1;
            }
            p.pile.push(def_idx);
        }
    }
    p.set_initial_talent_kinds(n_talents as u8);
    recompute_listen_mask(reg, &mut p);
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
fn pop_pile_card(reg: &Registry, p: &mut PlayerState) -> Option<(DefIdx, i8, bool)> {
    let idx = p.pile.len().checked_sub(1)?;
    let def_idx = p.pile.pop()?;
    let cost_delta = p.pile_top_cost_delta();
    p.set_pile_top_cost_delta(0);
    let flag_not_init = if idx < 16 {
        let bit = 1u16 << idx;
        let was = (p.pile_not_initial_mask & bit) != 0;
        p.pile_not_initial_mask &= !bit;
        was
    } else {
        false
    };
    let not_initial = flag_not_init || reg.cards[def_idx as usize].is_token;
    Some((def_idx, cost_delta, not_initial))
}

#[inline]
fn draw_cards(p: &mut PlayerState, count: usize) {
    for _ in 0..count {
        let Some(idx) = p.pile.len().checked_sub(1) else {
            break;
        };
        if let Some(def_idx) = p.pile.pop() {
            let cost_delta = p.pile_top_cost_delta();
            p.set_pile_top_cost_delta(0);
            let not_init = if idx < 16 {
                let bit = 1u16 << idx;
                let was = (p.pile_not_initial_mask & bit) != 0;
                p.pile_not_initial_mask &= !bit;
                was
            } else {
                false
            };
            if p.hands.len() < MAX_HANDS {
                p.hands.push(HandCard {
                    def_idx,
                    cost_delta,
                    conductive: if not_init { NOT_IN_INITIAL_PILE_BIT } else { 0 },
                });
            }
        } else {
            break;
        }
    }
}

fn trigger_puff_pops_with_state(reg: &Registry, state: &mut GameState, who: u8) {
    for c in 0..MAX_CHARS {
        if !state.players[who as usize].characters[c].is_alive() {
            continue;
        }
        let ppos = state.players[who as usize].characters[c]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 303315);
        if let Some(ppos) = ppos {
            let prev_hands = state.players[who as usize].hands.len();
            {
                let p = &mut state.players[who as usize];
                let mut rem = false;
                if let Some(st_mut) = p.characters[c].statuses.get_mut(ppos) {
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        rem = true;
                    }
                }
                if rem {
                    p.characters[c].statuses.remove(ppos);
                    recompute_listen_mask(reg, p);
                }
                heal_char(reg, p, c, 1);
            }
            // If VeteransVisage (312023) drew a card inside heal_char, immediately run nested HCI!
            let new_hands = state.players[who as usize].hands.len();
            if new_hands > prev_hands {
                let mut nested = [(0u32, false, false); 4];
                let mut nlen = 0usize;
                for hi in prev_hands..new_hands {
                    if nlen < nested.len() {
                        let hc = state.players[who as usize].hands.as_slice()[hi];
                        let cid = reg.cards[hc.def_idx as usize].official_id;
                        let not_init = (hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0
                            || reg.cards[hc.def_idx as usize].is_token;
                        nested[nlen] = (cid, true, not_init);
                        nlen += 1;
                    }
                }
                let _ = run_hci_for_drawn_cards(reg, state, who, &nested[..nlen]);
            }
        }
    }
}

fn run_hci_for_drawn_cards(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    items: &[(u32, bool, bool)],
) -> usize {
    // Snapshot which Bubblebalm cards are STILL in hand when this HCI batch starts:
    // - If disposed BEFORE this HCI batch starts (e.g. SweepingFervor or SeamlessShield+Saw), skip Bubblebalm.
    // - If disposed INSIDE this HCI batch (e.g. nested PuffPops -> VeteransVisage -> MediumBubble -> Saw), STILL trigger!
    let mut still_in_hand = [false; 16];
    let n = items.len().min(16);
    for i in 0..n {
        let (drawn_id, entered_hand, _) = items[i];
        still_in_hand[i] = entered_hand
            && state.players[who as usize]
                .hands
                .iter()
                .any(|h| reg.cards[h.def_idx as usize].official_id == drawn_id);
    }
    let mut extra_draws = 0usize;
    for i in 0..n {
        let (drawn_id, entered_hand, not_init) = items[i];
        if entered_hand && not_init {
            trigger_puff_pops_with_state(reg, state, who);
        }
        if drawn_id == 115142 {
            if entered_hand
                && let Some(pos) = state.players[who as usize]
                    .hands
                    .iter()
                    .position(|h| reg.cards[h.def_idx as usize].official_id == drawn_id)
            {
                state.players[who as usize].hands.remove(pos);
            }
            let opp = who ^ 1;
            let act_hp = state.players[who as usize].active().hp;
            if act_hp > 5 {
                let def_c = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    def_c,
                    DamageType::Anemo,
                    1,
                    SkillType::Passive,
                );
            } else {
                let p = &mut state.players[who as usize];
                let a = p.active_idx as usize;
                heal_char(reg, p, a, 2);
            }
            extra_draws += 1;
        } else if matches!(drawn_id, 112131..=112133) && still_in_hand[i] {
            if let Some(pos) = state.players[who as usize]
                .hands
                .iter()
                .position(|h| reg.cards[h.def_idx as usize].official_id == drawn_id)
            {
                state.players[who as usize].hands.remove(pos);
            }
            if drawn_id == 112131 {
                {
                    let p = &mut state.players[who as usize];
                    let a = p.active_idx as usize;
                    heal_char(reg, p, a, 3);
                }
                if let Some(med_idx) = reg.find_card_idx(112132) {
                    let opp_p = &mut state.players[(who ^ 1) as usize];
                    if opp_p.pile.len() < MAX_PILE {
                        let pos = opp_p.pile.len().saturating_sub(1);
                        opp_p.pile.push(med_idx);
                        opp_p.pile.as_mut_slice()[pos..].rotate_right(1);
                    }
                }
            } else if drawn_id == 112132 {
                let act_c = state.players[who as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    who,
                    who,
                    act_c,
                    DamageType::Hydro,
                    2,
                    SkillType::Passive,
                );
                if let Some(sm_idx) = reg.find_card_idx(112133) {
                    let opp_p = &mut state.players[(who ^ 1) as usize];
                    if opp_p.pile.len() < MAX_PILE {
                        opp_p.pile.push(sm_idx);
                    }
                }
            } else if drawn_id == 112133 {
                let p = &mut state.players[who as usize];
                for c in 0..MAX_CHARS {
                    heal_char(reg, p, c, 1);
                }
                if let Some(sd_idx) = reg.find_status_idx(112101) {
                    add_combat_status(reg, p, sd_idx);
                }
            }
        }
    }
    extra_draws
}

/// Draw `count` cards while firing `selfHandCardInserted, only` & `PuffPops` triggers.
fn draw_cards_with_triggers(reg: &Registry, state: &mut GameState, who: u8, count: usize) {
    let mut remaining = count;
    let mut guard = 0u8;
    while remaining > 0 && guard < 16 {
        let batch = remaining.min(16);
        remaining = 0;
        let mut pending_hci = [(0u32, false, false); 16];
        let mut pending_len = 0usize;
        for _ in 0..batch {
            guard += 1;
            let Some((def_idx, cost_delta, not_init)) =
                pop_pile_card(reg, &mut state.players[who as usize])
            else {
                break;
            };
            let drawn_id = reg.cards[def_idx as usize].official_id;
            let p = &mut state.players[who as usize];
            let entered_hand = if p.hands.len() < MAX_HANDS {
                p.hands.push(HandCard {
                    def_idx,
                    cost_delta,
                    conductive: if not_init { NOT_IN_INITIAL_PILE_BIT } else { 0 },
                });
                true
            } else {
                false
            };
            if matches!(drawn_id, 115142 | 112131 | 112132 | 112133) || (entered_hand && not_init) {
                pending_hci[pending_len] = (drawn_id, entered_hand, not_init);
                pending_len += 1;
            }
            // The Eye of Ibnibelum (321043): on draw -> heal myMostInjured by 1 (always triggers heal event even at full HP)
            if drawn_id == 321043 && entered_hand {
                let act = p.active_idx as usize;
                let mut best_c = act;
                let mut best_missing = i8::MIN;
                for off in 0..MAX_CHARS {
                    let c = (act + off) % MAX_CHARS;
                    let ch = &p.characters[c];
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
                        (p.characters[best_c].hp + 1).min(p.characters[best_c].max_hp);
                    trigger_on_damaged_or_healed_equip(reg, p, best_c);
                }
            }
            // Freminet PersTimer (111121) & SubnauticalHunterMode (111122): on drawCard
            for c in 0..MAX_CHARS {
                if !p.characters[c].is_alive() {
                    continue;
                }
                let mut grant_sub_shield = false;
                for st in p.characters[c].statuses.iter_mut() {
                    let sid = reg.statuses[st.def_idx as usize].official_id;
                    if sid == 111121 {
                        st.counter = st.counter.saturating_add(1);
                    } else if sid == 111122 {
                        st.counter = st.counter.saturating_add(1);
                        if st.counter >= 3 {
                            st.counter = 0;
                            grant_sub_shield = true;
                        }
                    }
                }
                if grant_sub_shield && let Some(sidx) = reg.find_status_idx(111123) {
                    add_char_status(reg, p, c, sidx);
                }
            }
        }
        if pending_len > 0 {
            let defer_hci = DEFERRED_SEEDS.with(|c| {
                let mut b = c.get();
                if b.depth > 0 {
                    for &(did, ent, ni) in &pending_hci[..pending_len] {
                        if (b.hci_len as usize) < b.hci_entries.len() {
                            b.hci_entries[b.hci_len as usize] = (who, did, ent, ni);
                            b.hci_len += 1;
                        }
                    }
                    c.set(b);
                    true
                } else {
                    false
                }
            });
            if !defer_hci {
                remaining += run_hci_for_drawn_cards(reg, state, who, &pending_hci[..pending_len]);
            }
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
    let mut sflags = p.special_flags
        & (special_flag::HAS_HAND_CONDUCTIVE
            | special_flag::HAS_MUTUAL_MENTORSHIP
            | special_flag::HAS_SEIRAI_ISLAND);
    for ch in &p.characters {
        if ch.is_alive() {
            let cdef = &reg.characters[ch.def_idx as usize];
            mask |= cdef.listen_mask;
            match cdef.official_id {
                CHAR_AYAKA => sflags |= special_flag::HAS_AYAKA,
                1417 => sflags |= special_flag::HAS_INEFFA,
                1418 => sflags |= special_flag::HAS_FLINS,
                1712 => sflags |= special_flag::HAS_NEFER,
                1116 | 6605 => sflags |= special_flag::HAS_SKIRK,
                1315 => sflags |= special_flag::HAS_MAVUIKA,
                _ => {}
            }
            if ch.weapon_idx != INVALID_DEF {
                let wc = &reg.cards[ch.weapon_idx as usize];
                mask |= wc.listen_mask;
                if wc.official_id == 311104 {
                    sflags |= special_flag::HAS_FLOATING_DREAMS;
                } else if wc.official_id == 311109 {
                    sflags |= special_flag::HAS_VETERANS_VISAGE;
                } else if wc.official_id == 311110 {
                    mask |= event_mask::ON_END_PHASE | event_mask::ON_BEFORE_ACTION;
                } else if wc.official_id == 311508 {
                    mask |= event_mask::MODIFY_ACTION_COST;
                }
            }
            if ch.artifact_idx != INVALID_DEF {
                let ac = &reg.cards[ch.artifact_idx as usize];
                mask |= ac.listen_mask;
                match ac.official_id {
                    CARD_GAMBLERS_EARRINGS => sflags |= special_flag::HAS_GAMBLERS,
                    312023 | 312024 => sflags |= special_flag::HAS_VETERANS_VISAGE,
                    312029 => sflags |= special_flag::HAS_GLADIATOR,
                    312030 => sflags |= special_flag::HAS_CONDUCTORS_TOP_HAT,
                    312025 | 312026 => {
                        sflags |= special_flag::HAS_GOLDEN_TROUPE;
                        mask |= event_mask::ON_END_PHASE;
                    }
                    312017 | 312018 => sflags |= special_flag::HAS_GILDED_DREAMS,
                    312044 => mask |= event_mask::ON_INCREASE_DAMAGE,
                    312045 => {
                        mask |= event_mask::MODIFY_ACTION_COST | event_mask::ON_INCREASE_DAMAGE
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
                    212041 | 213091 => mask |= event_mask::ON_END_PHASE,
                    212011 => mask |= event_mask::MODIFY_ACTION_COST,
                    211111 => {
                        sflags |= special_flag::HAS_VETERANS_VISAGE;
                        mask |= event_mask::ON_INCREASE_DAMAGE;
                    }
                    213071 | 213121 | 214041 | 215012 | 216031 | 226051 => {
                        mask |= event_mask::ON_INCREASE_DAMAGE;
                    }
                    213141 => mask |= event_mask::ON_REDUCE_DAMAGE,
                    _ => {}
                }
            }
            if ch.technique_idx != INVALID_DEF {
                mask |= reg.cards[ch.technique_idx as usize].listen_mask;
            }
            for st in ch.statuses.iter() {
                let sd = &reg.statuses[st.def_idx as usize];
                mask |= sd.listen_mask;
                match sd.official_id {
                    111162 => sflags |= special_flag::HAS_SEVENPHASE_FLASH,
                    113061 | 113062 => sflags |= special_flag::HAS_EXPLOSIVE_SPARK,
                    112091 | 114091 | 121042 | 126031 | 127011 => {
                        mask |= event_mask::ON_END_PHASE;
                    }
                    114041 => {
                        mask |= event_mask::ON_END_PHASE | event_mask::ON_INCREASE_DAMAGE;
                    }
                    112042 | 112061 | 114063 | 115061 | 116054 | 123051 | 126041 | 127041
                    | 223052 | 301113 => {
                        mask |= event_mask::ON_INCREASE_DAMAGE;
                    }
                    212062 => mask |= event_mask::MODIFY_ACTION_COST,
                    222062 => mask |= event_mask::ON_REDUCE_DAMAGE,
                    _ => {}
                }
                if sd
                    .triggers
                    .iter()
                    .any(|t| matches!(t, TriggerKind::DisableSkill))
                {
                    sflags |= special_flag::HAS_FROZEN_OR_DISABLE;
                }
                if sd.prepare_skill_idx != INVALID_DEF
                    || matches!(sd.official_id, 122053 | 301303 | 301305)
                {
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
        } else if sd.official_id == 116096 {
            mask |= event_mask::MODIFY_ACTION_COST;
        }
        if s.def_idx == reg.bountiful_core_idx {
            sflags |= special_flag::HAS_BOUNTIFUL_CORE;
        }
    }
    for sp in p.supports.iter() {
        let sc = &reg.cards[sp.def_idx as usize];
        mask |= sc.listen_mask;
        match sc.official_id {
            321003 => sflags |= special_flag::HAS_JADE_CHAMBER,
            321011 => mask |= event_mask::ON_END_PHASE | event_mask::ON_ROUND_START,
            300006 => sflags |= special_flag::HAS_FLAMES_OF_WAR,
            322021 | 322016 | 303061 | 322005 => sflags |= special_flag::HAS_MAMERE,
            111159 => sflags |= special_flag::HAS_ESCOFFIER_MEK,
            323008 | 321010 => mask |= event_mask::MODIFY_ACTION_COST,
            321019 => mask |= event_mask::ON_END_PHASE,
            _ => {}
        }
    }
    for st in p.combat_statuses.iter() {
        let sd = &reg.statuses[st.def_idx as usize];
        mask |= sd.listen_mask;
        match sd.official_id {
            300001 => sflags |= special_flag::HAS_ANCIENT_COURTYARD,
            111143 => sflags |= special_flag::HAS_CITLALI_ITZPAPA,
            112114 => sflags |= special_flag::HAS_VETERANS_VISAGE,
            111072 | 111133 | 113174 | 117032 | 117033 => mask |= event_mask::ON_INCREASE_DAMAGE,
            111131 => mask |= event_mask::ON_USE_SKILL,
            117122 => mask |= event_mask::ON_BEFORE_ACTION,
            122033 | 303239 | 303224 | 303232 => mask |= event_mask::MODIFY_ACTION_COST,
            122041 => mask |= event_mask::ON_END_PHASE,
            _ => {}
        }
    }
    if p.hands
        .iter()
        .any(|h| (h.conductive & CONDUCTIVE_MASK) != 0)
    {
        sflags |= special_flag::HAS_HAND_CONDUCTIVE;
    }
    p.listen_mask = mask;
    p.special_flags = sflags;
}

/// Recompute cached `listen_mask` and `special_flags` for both players after external state hydration.
pub fn refresh_listen_masks(reg: &Registry, state: &mut GameState) {
    recompute_listen_mask(reg, &mut state.players[0]);
    recompute_listen_mask(reg, &mut state.players[1]);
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

/// Convert up to `count` non-Omni, non-`target` dice to `target`, matching official TS `computeConvertDice`.
fn convert_dice_to(reg: &Registry, p: &mut PlayerState, target: DiceType, count: u8) {
    let tmask = team_elem_mask(reg, p);
    let mut order = [
        DiceType::Cryo,
        DiceType::Hydro,
        DiceType::Pyro,
        DiceType::Electro,
        DiceType::Geo,
        DiceType::Dendro,
        DiceType::Anemo,
    ];
    order.sort_by_key(|&dt| {
        let useful = u8::from((tmask & (1 << dt.idx())) != 0);
        let cnt = p.dice.count(dt);
        (useful, cnt, dt.idx())
    });
    let mut rem = count;
    for dt in order {
        if rem == 0 {
            break;
        }
        if dt == target {
            continue;
        }
        let have = p.dice.count(dt);
        if have > 0 {
            let take = have.min(rem);
            p.dice.remove(dt, take);
            p.dice.add(target, take);
            rem -= take;
        }
    }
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
    // Varesa ApexDrive (114152): switching to Varesa prepares GuardianVentVolcanoKablam (114153)
    if !p.characters[char_idx].statuses.is_empty()
        && let Some(apos) = p.characters[char_idx]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 114152)
    {
        p.characters[char_idx].statuses.remove(apos);
        if let Some(prep_idx) = reg.find_status_idx(114153) {
            add_char_status(reg, p, char_idx, prep_idx);
        }
    }
    if (p.special_flags
        & (special_flag::HAS_AYAKA
            | special_flag::HAS_MUTUAL_MENTORSHIP
            | special_flag::HAS_CONDUCTORS_TOP_HAT))
        == 0
    {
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
    // Conductor's Top Hat (312030): on switchActive to holder with non-empty hand (1/round):
    // discard 1 max-cost hand card, convert 2 non-Omni dice to Omni, attach 301204
    if (p.special_flags & special_flag::HAS_CONDUCTORS_TOP_HAT) != 0
        && p.characters[char_idx].is_alive()
        && !p.hands.is_empty()
    {
        let art = p.characters[char_idx].artifact_idx;
        if art != INVALID_DEF
            && reg.cards[art as usize].official_id == 312030
            && p.characters[char_idx].artifact_round_used == 0
        {
            p.characters[char_idx].artifact_round_used = 1;
            let mut max_i = 0usize;
            let mut max_c = -1i32;
            for (hi, h) in p.hands.iter().enumerate() {
                let c = i32::from(reg.cards[h.def_idx as usize].cost.total_dice())
                    + i32::from(h.cost_delta);
                if c > max_c {
                    max_c = c;
                    max_i = hi;
                }
            }
            let removed = p.hands.remove(max_i);
            let rem_cost = (i16::from(reg.cards[removed.def_idx as usize].cost.total_dice())
                + i16::from(removed.cost_delta))
            .max(0) as u8;
            on_discard_or_tune_card(reg, p, rem_cost);
            let mut rem = 2u8;
            for dt_idx in 0..7usize {
                if rem == 0 {
                    break;
                }
                let dt = DiceType::from_idx(dt_idx);
                let have = p.dice.count(dt);
                let take = have.min(rem);
                if take > 0 {
                    p.dice.remove(dt, take);
                    p.dice.add(DiceType::Omni, take);
                    rem -= take;
                }
            }
            if let Some(sidx) = reg.find_status_idx(301204) {
                add_char_status(reg, p, char_idx, sidx);
            }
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
    if cdef.official_id == 124051
        && p.combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 124053)
    {
        return false;
    }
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
        CardPlayFilter::NeedTwoTalentsR1 => state.round > 1 || p.initial_talent_kinds() >= 2,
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
        CardPlayFilter::NeedAllyDefeated => p.has_defeated_this_round(),
        CardPlayFilter::NeedEquippedWeapon => p
            .characters
            .iter()
            .any(|c| c.is_alive() && c.weapon_idx != INVALID_DEF),
        CardPlayFilter::NeedEquippedArtifact => p
            .characters
            .iter()
            .any(|c| c.is_alive() && c.artifact_idx != INVALID_DEF),
        CardPlayFilter::NeedEquippedTechnique => p
            .characters
            .iter()
            .any(|c| c.is_alive() && c.technique_idx != INVALID_DEF),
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
        CardPlayFilter::NeedHandCost3 => p.hands.iter().any(|h| {
            let eff = (i32::from(reg.cards[h.def_idx as usize].cost.total_dice())
                + i32::from(h.cost_delta))
            .max(0);
            eff == 3
        }),
        CardPlayFilter::NeedAllNotSatiated => p
            .characters
            .iter()
            .filter(|c| c.is_alive())
            .all(|c| !c.satiated),
        CardPlayFilter::NeedActiveNeferNotDisabled => {
            let act = p.active();
            act.is_alive()
                && reg.characters[act.def_idx as usize].official_id == 1712
                && !act.statuses.iter().any(|st| {
                    reg.statuses[st.def_idx as usize]
                        .triggers
                        .iter()
                        .any(|t| matches!(t, TriggerKind::DisableSkill))
                })
        }
        CardPlayFilter::NeedNoLumiSummon => !p.summons.iter().any(|sm| {
            matches!(
                reg.summons[sm.def_idx as usize].official_id,
                116141 | 116142
            )
        }),
        CardPlayFilter::NeedActiveTarget => true,
        CardPlayFilter::NeedPankration => p.dice.total() >= 8 && !opp.declared_end,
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
    } else if hc.cost_delta > 0 {
        cost.void = cost.void.saturating_add(hc.cost_delta as u8);
    }
    // Artifact talent cost reduction (e.g. Thundering Fury / Witch's Scorching Hat / Golden Troupe on Talent cards)
    if (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && target_slot >= 1
        && (target_slot as usize) <= MAX_CHARS
    {
        let ch = &p.characters[(target_slot - 1) as usize];
        if ch.artifact_idx != INVALID_DEF {
            if (p.special_flags & special_flag::HAS_GOLDEN_TROUPE) != 0
                && matches!(
                    reg.cards[ch.artifact_idx as usize].official_id,
                    312025 | 312026
                )
                && ch.artifact_match_used > 0
            {
                let deduct = ch.artifact_match_used.min(cost.total_dice());
                cost = cost.reduce(deduct, false);
            }
            if (p.listen_mask & event_mask::MODIFY_ACTION_COST) != 0 {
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
    // LyresongInEffect2 (303224, -2 Omni) / LyresongInEffect1 (303232, -1 Omni) on next artifact
    if cdef.kind == CardKind::Equipment && cdef.equipment_slot == EquipmentSlot::Artifact {
        for st in p.combat_statuses.iter() {
            match reg.statuses[st.def_idx as usize].official_id {
                303224 => cost = cost.reduce(2, false),
                303232 => cost = cost.reduce(1, false),
                _ => {}
            }
        }
    }
    // Dunyarzad (322016): -1 Omni on ally support card (1/round)
    if (p.special_flags & special_flag::HAS_MAMERE) != 0
        && cdef.kind == CardKind::Support
        && cdef.official_id / 1000 == 322
        && p.supports
            .iter()
            .any(|sp| reg.cards[sp.def_idx as usize].official_id == 322016 && sp.round_used == 0)
    {
        cost = cost.reduce(1, false);
    }
    // Sumeru City (321010): -1 Omni on talent card if dice <= hands (1/round per support)
    if (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && (p.dice.total() as usize) <= p.hands.len()
    {
        for sp in p.supports.iter() {
            if reg.cards[sp.def_idx as usize].official_id == 321010 && sp.round_used == 0 {
                cost = cost.reduce(1, false);
            }
        }
    }
    // Stormterror's Lair (321015): -1 Omni on talent card (1/round)
    if (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && p.supports
            .iter()
            .any(|sp| reg.cards[sp.def_idx as usize].official_id == 321015 && sp.round_used == 0)
    {
        cost = cost.reduce(1, false);
    }
    // ConductorsTopHatInEffect (301204) on target char: -1 Omni on talent card
    if (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && target_slot >= 1
        && (target_slot as usize) <= MAX_CHARS
        && p.characters[(target_slot - 1) as usize]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 301204)
    {
        cost = cost.reduce(1, false);
    }
    // Starcaller's Watch (311112): -1 Omni on non-initial-pile (token) cards (1/round per equipped holder)
    if cdef.is_token {
        for ch in &p.characters {
            if ch.is_alive()
                && ch.weapon_idx != INVALID_DEF
                && reg.cards[ch.weapon_idx as usize].official_id == 311112
                && ch.weapon_round_used == 0
            {
                cost = cost.reduce(1, false);
            }
        }
    }
    // OasisNourishment (127026): -1 Omni for AwakenMyKindred (127021)
    if cdef.official_id == 127021
        && p.combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 127026)
    {
        cost = cost.reduce(1, false);
    }
    // ArtOfSleepyMeditationInEffect (303239): next card not in initial pile costs -2 Omni
    if ((hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0 || cdef.is_token)
        && p.combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 303239)
    {
        cost = cost.reduce(2, false);
    }
    cost
}

fn consume_card_cost_modifiers(
    reg: &Registry,
    p: &mut PlayerState,
    hc: HandCard,
    cdef: &crate::card_def::CardDef,
    target_slot: u8,
    pre_dice_total: u8,
) {
    // ArtOfSleepyMeditationInEffect (303239): consume once when playing a non-initial-pile card
    if ((hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0 || cdef.is_token)
        && let Some(pos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 303239)
    {
        p.combat_statuses.remove(pos);
        recompute_listen_mask(reg, p);
    }
    // OasisNourishment (127026): consume 1 usage when playing AwakenMyKindred (127021)
    if cdef.official_id == 127021
        && let Some(pos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 127026)
    {
        let mut rem = false;
        if let Some(st_mut) = p.combat_statuses.get_mut(pos) {
            st_mut.usage = st_mut.usage.saturating_sub(1);
            if st_mut.usage == 0 {
                rem = true;
            }
        }
        if rem {
            p.combat_statuses.remove(pos);
            recompute_listen_mask(reg, p);
        }
    }
    // Starcaller's Watch (311112): consume 1/round per equipped holder on token cards & grant StarcallersWatchInEffect (301113, max 2)
    if cdef.is_token {
        let mut to_buff = [false; MAX_CHARS];
        for (c, ch) in p.characters.iter_mut().enumerate() {
            if ch.is_alive()
                && ch.weapon_idx != INVALID_DEF
                && reg.cards[ch.weapon_idx as usize].official_id == 311112
                && ch.weapon_round_used == 0
            {
                ch.weapon_round_used += 1;
                to_buff[c] = true;
            }
        }
        if let Some(sw_idx) = reg.find_status_idx(301113) {
            for (c, &b) in to_buff.iter().enumerate() {
                if b {
                    add_char_status(reg, p, c, sw_idx);
                    for st in p.characters[c].statuses.iter_mut() {
                        if st.def_idx == sw_idx && st.usage > 2 {
                            st.usage = 2;
                        }
                    }
                    p.listen_mask |= event_mask::ON_INCREASE_DAMAGE;
                }
            }
        }
    }
    // Dunyarzad (322016): consume per-round ally discount
    if (p.special_flags & special_flag::HAS_MAMERE) != 0
        && cdef.kind == CardKind::Support
        && cdef.official_id / 1000 == 322
        && let Some(pos) = p.supports.iter().position(|sp| {
            reg.cards[sp.def_idx as usize].official_id == 322016 && sp.round_used == 0
        })
    {
        p.supports.get_mut(pos).unwrap().round_used += 1;
    }
    // Sumeru City (321010): consume 1/round per support on talent card if pre-payment dice <= hands
    if (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && (pre_dice_total as usize) <= p.hands.len()
    {
        for sp in p.supports.iter_mut() {
            if reg.cards[sp.def_idx as usize].official_id == 321010 && sp.round_used == 0 {
                sp.round_used = 1;
            }
        }
    }
    // Stormterror's Lair (321015): consume per-round + usage on talent card
    if (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && let Some(pos) = p.supports.iter().position(|sp| {
            reg.cards[sp.def_idx as usize].official_id == 321015 && sp.round_used == 0
        })
    {
        let mut rem = false;
        if let Some(sp_mut) = p.supports.get_mut(pos) {
            sp_mut.round_used += 1;
            if sp_mut.usage != 255 {
                sp_mut.usage = sp_mut.usage.saturating_sub(1);
                if sp_mut.usage == 0 {
                    rem = true;
                }
            }
        }
        if rem {
            p.supports.remove(pos);
            recompute_listen_mask(reg, p);
        }
    }
    // ConductorsTopHatInEffect (301204) on target char: consume on talent card
    if (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && target_slot >= 1
        && (target_slot as usize) <= MAX_CHARS
        && let Some(pos) = p.characters[(target_slot - 1) as usize]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 301204)
    {
        p.characters[(target_slot - 1) as usize]
            .statuses
            .remove(pos);
        recompute_listen_mask(reg, p);
    }
    // Golden Troupe (312025/312026) reward consumption on Talent card
    if (p.special_flags & special_flag::HAS_GOLDEN_TROUPE) != 0
        && (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && target_slot >= 1
        && (target_slot as usize) <= MAX_CHARS
    {
        let ch = &mut p.characters[(target_slot - 1) as usize];
        if ch.artifact_idx != INVALID_DEF
            && matches!(
                reg.cards[ch.artifact_idx as usize].official_id,
                312025 | 312026
            )
            && ch.artifact_match_used > 0
        {
            let deduct = ch.artifact_match_used.min(cdef.cost.total_dice());
            ch.artifact_match_used -= deduct;
        }
    }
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
    if cdef.kind == CardKind::Equipment && cdef.equipment_slot == EquipmentSlot::Artifact {
        let mut ci = 0;
        while ci < p.combat_statuses.len() {
            let sid = reg.statuses[p.combat_statuses.as_slice()[ci].def_idx as usize].official_id;
            if matches!(sid, 303224 | 303232) {
                p.combat_statuses.remove(ci);
                recompute_listen_mask(reg, p);
            } else {
                ci += 1;
            }
        }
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
            || (card_def.talent_char_id == 1211 && ch_id == 1212)
            || (card_def.talent_char_id == 2102 && ch_id == 6301)
            || (card_def.talent_char_id == 2602 && matches!(ch_id, 6601..=6604));
        if !matches_talent {
            return false;
        }
        if card_def.play_filter == CardPlayFilter::NeedActiveTarget
            && p.active_idx as usize != char_idx
        {
            return false;
        }
        // Combat-action talent requires active non-frozen character;
        // Lightning Stiletto (Event) can target any alive non-frozen Keqing.
        if !card_def.is_fast {
            if is_skill_disabled(reg, ch) {
                return false;
            }
            if card_def.official_id != CARD_LIGHTNING_STILETTO && p.active_idx as usize != char_idx
            {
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

fn compute_switch_modifiers(
    reg: &Registry,
    p: &PlayerState,
    opp: &PlayerState,
    target_idx: Option<u8>,
) -> (DiceCost, bool) {
    let mut cost = DiceCost::ONE_VOID;
    let mut fast = false;

    // Mirror Maiden Refraction (122021/122022): +1 Void switch cost when switching away from afflicted active
    if p.active().statuses.iter().any(|st| {
        matches!(
            reg.statuses[st.def_idx as usize].official_id,
            122021 | 122022
        )
    }) {
        cost.void = cost.void.saturating_add(1);
    }
    // Electro Hypostasis ChainsOfWardingThunder (124013): +1 Void switch cost (1/round) while opp has summon
    if opp
        .summons
        .iter()
        .any(|sm| reg.summons[sm.def_idx as usize].official_id == 124013 && sm.round_used == 0)
    {
        cost.void = cost.void.saturating_add(1);
    }
    // Wanderer Descent (115062): while active, -1 Omni switch cost (deals 1 Anemo on switch)
    if p.active()
        .statuses
        .iter()
        .any(|st| reg.statuses[st.def_idx as usize].official_id == 115062)
    {
        cost = cost.reduce(1, false);
    }
    // Xiao YakshasMask (115041): -1 Omni switch cost while active (1/round)
    if p.active()
        .statuses
        .iter()
        .any(|st| reg.statuses[st.def_idx as usize].official_id == 115041 && st.round_used == 0)
    {
        cost = cost.reduce(1, false);
    }
    // Barbara GloriousSeason (212011): while MelodyLoop (112011) is on field, -1 Omni switch cost (1/round)
    if p.summons
        .iter()
        .any(|sm| reg.summons[sm.def_idx as usize].official_id == 112011)
        && p.characters.iter().any(|ch| {
            ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 212011
                && ch.talent_round_used == 0
        })
    {
        cost = cost.reduce(1, false);
    }
    // Kirara CountlessSightsToSee (217071): -1 Omni switch cost while Kirara is active (1/round)
    if p.active().talent_idx != INVALID_DEF
        && reg.cards[p.active().talent_idx as usize].official_id == 217071
        && p.active().talent_round_used == 0
    {
        cost = cost.reduce(1, false);
    }
    // Kamisato Ayaka KantenSenmyouBlessing (211051): -1 Omni when switching to Ayaka (1/round)
    if let Some(ti) = target_idx
        && (ti as usize) < MAX_CHARS
        && p.characters[ti as usize].talent_idx != INVALID_DEF
        && reg.cards[p.characters[ti as usize].talent_idx as usize].official_id == 211051
        && p.characters[ti as usize].talent_round_used == 0
    {
        cost = cost.reduce(1, false);
    }
    // Kazuha MidareRanzan (115051/115053..115056): fast switch when switching INTO holder (usage > 0)
    if let Some(ti) = target_idx
        && (ti as usize) < MAX_CHARS
        && p.characters[ti as usize].statuses.iter().any(|st| {
            matches!(
                reg.statuses[st.def_idx as usize].official_id,
                115051 | 115053..=115056
            ) && st.usage > 0
        })
    {
        fast = true;
    }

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

fn consume_switch_modifiers(
    reg: &Registry,
    p: &mut PlayerState,
    opp: &mut PlayerState,
    target_idx: u8,
) -> (DiceCost, bool) {
    let mut cost = DiceCost::ONE_VOID;
    let mut fast = false;

    // Mirror Maiden Refraction (122021/122022): +1 Void switch cost when switching away from afflicted active
    if p.active().statuses.iter().any(|st| {
        matches!(
            reg.statuses[st.def_idx as usize].official_id,
            122021 | 122022
        )
    }) {
        cost.void = cost.void.saturating_add(1);
    }
    // Electro Hypostasis ChainsOfWardingThunder (124013): +1 Void switch cost (1/round) while opp has summon
    for sm in opp.summons.iter_mut() {
        if reg.summons[sm.def_idx as usize].official_id == 124013 && sm.round_used == 0 {
            sm.round_used = 1;
            cost.void = cost.void.saturating_add(1);
            break;
        }
    }
    // Wanderer Descent (115062): while active, -1 Omni switch cost & flag counter = 1 for switchActive 1 Anemo
    {
        let act_i = p.active_idx as usize;
        for st in p.characters[act_i].statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id == 115062 {
                st.counter = 1;
                cost = cost.reduce(1, false);
                break;
            }
        }
    }
    // Xiao YakshasMask (115041): -1 Omni switch cost while active (1/round)
    {
        let act_i = p.active_idx as usize;
        for st in p.characters[act_i].statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id == 115041 && st.round_used == 0 {
                st.round_used = 1;
                cost = cost.reduce(1, false);
                break;
            }
        }
    }
    // Barbara GloriousSeason (212011): while MelodyLoop (112011) is on field, -1 Omni switch cost (1/round)
    if cost.total_dice() > 0
        && p.summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 112011)
        && let Some(bc) = p.characters.iter().position(|ch| {
            ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 212011
                && ch.talent_round_used == 0
        })
    {
        p.characters[bc].talent_round_used = 1;
        cost = cost.reduce(1, false);
    }
    // Kirara CountlessSightsToSee (217071): -1 Omni switch cost while Kirara is active (1/round)
    if p.active().talent_idx != INVALID_DEF
        && reg.cards[p.active().talent_idx as usize].official_id == 217071
        && p.active().talent_round_used == 0
        && cost.total_dice() > 0
    {
        p.active_mut().talent_round_used += 1;
        cost = cost.reduce(1, false);
    }
    // Kamisato Ayaka KantenSenmyouBlessing (211051): -1 Omni when switching to Ayaka (1/round)
    if (target_idx as usize) < MAX_CHARS
        && p.characters[target_idx as usize].talent_idx != INVALID_DEF
        && reg.cards[p.characters[target_idx as usize].talent_idx as usize].official_id == 211051
        && p.characters[target_idx as usize].talent_round_used == 0
        && cost.total_dice() > 0
    {
        p.characters[target_idx as usize].talent_round_used += 1;
        cost = cost.reduce(1, false);
    }
    // Kazuha MidareRanzan (115051/115053..115056): fast switch when switching INTO holder (usage -= 1, autoDispose false)
    let mut midare_fast = false;
    if (target_idx as usize) < MAX_CHARS {
        for st in p.characters[target_idx as usize].statuses.iter_mut() {
            if matches!(
                reg.statuses[st.def_idx as usize].official_id,
                115051 | 115053..=115056
            ) && st.usage > 0
            {
                st.usage -= 1;
                midare_fast = true;
                break;
            }
        }
    }

    if (p.listen_mask & (event_mask::MODIFY_ACTION_COST | event_mask::MODIFY_ACTION_FAST)) == 0 {
        return (cost, fast || midare_fast);
    }

    let active_def_id = reg.characters[p.active().def_idx as usize].official_id;
    if active_def_id == CHAR_MONA && !p.mona_passive_used {
        fast = true;
        p.mona_passive_used = true;
    }

    let mut removed_any = false;
    let mut add_winds_of_harmony = false;
    let mut i = 0;
    while i < p.combat_statuses.len() {
        let st = p.combat_statuses.as_slice()[i];
        let mut remove = false;
        let is_stormzone01 = reg.statuses[st.def_idx as usize].official_id == 115032;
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
                if make_fast && (!fast || midare_fast) {
                    fast = true;
                    triggered = true;
                }
                if triggered {
                    if is_stormzone01 {
                        add_winds_of_harmony = true;
                    }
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
    if add_winds_of_harmony && let Some(wh_idx) = reg.find_status_idx(115033) {
        add_combat_status(reg, p, wh_idx);
    }
    fast |= midare_fast;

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
        && sdef.official_id != 11122
        && sdef.official_id != 16051
        && sdef.official_id != 16141
    {
        return sdef.cost;
    }
    let mut cost = sdef.cost;
    let active = p.active();

    // Linnea MasterAdventurer (216141): CaptureProtocol (16141) costs -2 Void (1/round)
    if sdef.official_id == 16141
        && active.talent_idx != INVALID_DEF
        && reg.cards[active.talent_idx as usize].official_id == 216141
        && active.talent_round_used == 0
    {
        cost = cost.reduce(2, true);
    }

    // Venti WindsweptFeathersInEffect (215033): Normal Attack costs -2 Void (usage 2)
    if sdef.skill_type == SkillType::Normal
        && active
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 215033)
    {
        cost = cost.reduce(2, true);
    }

    // Splendor of Tranquil Waters (311508): Normal Attack costs -2 Void when lake >= 12 (1/round)
    if sdef.skill_type == SkillType::Normal
        && active.weapon_idx != INVALID_DEF
        && reg.cards[active.weapon_idx as usize].official_id == 311508
        && (active.weapon_round_used >> 1) >= 12
        && (active.weapon_round_used & 1) == 0
    {
        cost = cost.reduce(2, true);
    }

    // Freminet PersTimer (111121): PressurizedFloe (11122) costs -1 Omni when level >= 2
    if sdef.official_id == 11122
        && active
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 111121 && st.counter >= 2)
    {
        cost = cost.reduce(1, false);
    }

    // Arataki Itto SuperlativeSuperstrength (116054): Charged Attack with usage >= 2 costs 1 less Void
    if sdef.skill_type == SkillType::Normal
        && p.dice.total().is_multiple_of(2)
        && active
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 116054 && st.usage >= 2)
    {
        cost = cost.reduce(1, true);
    }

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
        }
    }

    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 {
        return cost;
    }

    let is_charged = sdef.skill_type == SkillType::Normal && p.dice.total().is_multiple_of(2);

    // Weapon skill cost reduction (e.g. Tulaytullah's Remembrance 311107: Charged Attack -1 Void, 2/round)
    if active.weapon_idx != INVALID_DEF {
        for tr in reg.cards[active.weapon_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                charged_only,
                elem_filter,
                cost_reduction,
                per_round_limit,
                ..
            } = *tr
                && (!charged_only || is_charged)
                && (per_round_limit == 0 || active.weapon_round_used < per_round_limit)
            {
                if charged_only {
                    cost = cost.reduce(cost_reduction, true);
                    break;
                } else if elem_filter == DiceType::Unspecified {
                    cost = cost.reduce(cost_reduction, false);
                    break;
                } else if (cost.elem_type == elem_filter && cost.elem_count > 0) || cost.void > 0 {
                    cost = cost.reduce_elem(elem_filter, cost_reduction);
                    break;
                }
            }
        }
    }

    // Support skill cost reduction (e.g. Chinju Forest 321012: Charged Attack -1 Void)
    for sp in p.supports.iter() {
        for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                charged_only,
                cost_reduction,
                per_round_limit,
                ..
            } = *tr
                && charged_only
                && is_charged
                && (per_round_limit == 0 || sp.round_used < per_round_limit)
            {
                cost = cost.reduce(cost_reduction, true);
                break;
            }
        }
    }

    // Artifact skill cost reduction (e.g. Witch's Scorching Hat / Thundering Fury, once per round).
    // Official GI-TCG `canDeductCostOfType(E)`: matches `elem_type == E` OR `void > 0`!
    if active.artifact_idx != INVALID_DEF {
        let art_id = reg.cards[active.artifact_idx as usize].official_id;
        let art_skill_ok = match art_id {
            312012 => sdef.skill_type == SkillType::Normal,
            312013 => sdef.skill_type == SkillType::Elemental,
            _ => true,
        };
        if art_skill_ok {
            for tr in reg.cards[active.artifact_idx as usize].ongoing_triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    charged_only,
                    elem_filter,
                    cost_reduction,
                    per_round_limit,
                    ..
                } = *tr
                    && (!charged_only || is_charged)
                    && (per_round_limit == 0 || active.artifact_round_used < per_round_limit)
                {
                    if elem_filter == DiceType::Unspecified {
                        cost = cost.reduce(cost_reduction, false);
                        break;
                    } else if (cost.elem_type == elem_filter && cost.elem_count > 0)
                        || cost.void > 0
                    {
                        cost = cost.reduce_elem(elem_filter, cost_reduction);
                        break;
                    }
                }
            }
        }
    }

    // Talent skill cost reduction (e.g. Mona GenesisOfStarsigns 212032: Normal Attack -1 Void)
    if sdef.skill_type == SkillType::Normal
        && active.talent_idx != INVALID_DEF
        && reg.cards[active.talent_idx as usize].official_id == 212032
    {
        cost = cost.reduce(1, true);
    }

    // Character & combat status cost reduction (ConductorsTopHatInEffect 301204 applies to ANY skill;
    // Northern Smoked Chicken / CashflowSupervisionInEffect 301111 / ChillingPenalty 111111 apply to Normal)
    for st in active.statuses.iter() {
        let sdef_st = &reg.statuses[st.def_idx as usize];
        let is_any_skill_omni = matches!(sdef_st.official_id, 301204 | 111157 | 172);
        if !is_any_skill_omni && sdef.skill_type != SkillType::Normal {
            continue;
        }
        if sdef_st.official_id == 111111 && active.hp < 6 {
            continue;
        }
        if sdef_st.official_id == 215033 {
            continue;
        }
        for tr in sdef_st.triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                charged_only,
                elem_filter,
                cost_reduction,
                per_round_limit,
                ..
            } = *tr
                && (!charged_only || is_charged)
                && (per_round_limit == 0 || st.round_used < per_round_limit)
            {
                if elem_filter != DiceType::Unspecified {
                    if (cost.elem_type == elem_filter && cost.elem_count > 0) || cost.void > 0 {
                        cost = cost.reduce_elem(elem_filter, cost_reduction);
                    }
                } else {
                    cost = cost.reduce(cost_reduction, !is_any_skill_omni);
                }
            }
        }
    }
    // Chiori doll BombasticSideeyeTamoto (116096): Chiori (1609) Normal Attack costs 1 less Omni (1/round per doll)
    if sdef.skill_type == SkillType::Normal
        && reg.characters[active.def_idx as usize].official_id == 1609
        && p.summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 116096 && sm.round_used == 0)
    {
        cost = cost.reduce(1, false);
    }
    // Kusava (323008): -1 Omni on skill per copy if no card played this round and memory (counter) > 0
    for sp in p.supports.iter() {
        if reg.cards[sp.def_idx as usize].official_id == 323008
            && sp.round_used == 0
            && sp.counter > 0
        {
            cost = cost.reduce(1, false);
        }
    }
    // Gladiator's Finale (312045): when only 1 alive ally remains, Normal Attack -1 Void (2/round)
    if sdef.skill_type == SkillType::Normal
        && p.alive_count() == 1
        && active.artifact_idx != INVALID_DEF
        && reg.cards[active.artifact_idx as usize].official_id == 312045
        && active.artifact_round_used < 2
    {
        cost = cost.reduce(1, true);
    }
    // Ayato KyoukaFuushiInEffect (212062): Normal Attack -2 Void
    if sdef.skill_type == SkillType::Normal
        && active
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 212062)
    {
        cost = cost.reduce(2, true);
    }
    // Sumeru City (321010): -1 Omni on skill if dice <= hands (1/round per support)
    if (p.dice.total() as usize) <= p.hands.len() {
        for sp in p.supports.iter() {
            if reg.cards[sp.def_idx as usize].official_id == 321010 && sp.round_used == 0 {
                cost = cost.reduce(1, false);
            }
        }
    }
    // Stormterror's Lair (321015): -1 Omni on any skill with current cost >= 4 (1/round)
    if cost.total_dice() >= 4
        && p.supports
            .iter()
            .any(|sp| reg.cards[sp.def_idx as usize].official_id == 321015 && sp.round_used == 0)
    {
        cost = cost.reduce(1, false);
    }
    if sdef.skill_type == SkillType::Normal {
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
    // Abyss Herald CurseOfTheUndercurrent (122033): +1 Omni cost on Elemental or Burst
    if matches!(sdef.skill_type, SkillType::Elemental | SkillType::Burst)
        && p.combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 122033)
    {
        if cost.aligned > 0 {
            cost.aligned = cost.aligned.saturating_add(1);
        } else if cost.elem_count > 0 {
            cost.elem_count = cost.elem_count.saturating_add(1);
        } else {
            cost.void = cost.void.saturating_add(1);
        }
    }
    cost
}

fn consume_skill_cost_modifiers(
    reg: &Registry,
    p: &mut PlayerState,
    skill_type: SkillType,
    base_cost: DiceCost,
    pre_dice_total: u8,
) {
    // Gladiator's Finale (312045): consume 1 of 2/round on Normal Attack when alive_count == 1
    if skill_type == SkillType::Normal && p.alive_count() == 1 {
        let act = p.active_mut();
        if act.artifact_idx != INVALID_DEF
            && reg.cards[act.artifact_idx as usize].official_id == 312045
            && act.artifact_round_used < 2
        {
            act.artifact_round_used += 1;
        }
    }
    // Ayato KyoukaFuushiInEffect (212062): consume on Normal Attack
    if skill_type == SkillType::Normal {
        let act_i = p.active_idx as usize;
        if let Some(kf_pos) = p.characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 212062)
        {
            p.characters[act_i].statuses.remove(kf_pos);
            recompute_listen_mask(reg, p);
        }
    }
    // Sumeru City (321010): consume 1/round per support on skill if pre-payment dice <= hands
    if (pre_dice_total as usize) <= p.hands.len() {
        for sp in p.supports.iter_mut() {
            if reg.cards[sp.def_idx as usize].official_id == 321010 && sp.round_used == 0 {
                sp.round_used = 1;
            }
        }
    }
    // Kusava (323008): consume 1 memory per copy on skill if no card played this round
    for sp in p.supports.iter_mut() {
        if reg.cards[sp.def_idx as usize].official_id == 323008
            && sp.round_used == 0
            && sp.counter > 0
        {
            sp.counter -= 1;
        }
    }
    // Linnea MasterAdventurer (216141): consume 1/round -2 Void on CaptureProtocol (16141)
    if skill_type == SkillType::Normal {
        let act = p.active_mut();
        if reg.characters[act.def_idx as usize].official_id == 1614
            && act.talent_idx != INVALID_DEF
            && reg.cards[act.talent_idx as usize].official_id == 216141
            && act.talent_round_used == 0
        {
            act.talent_round_used += 1;
        }
    }
    // Abyss Herald CurseOfTheUndercurrent (122033): consume 1 usage on Elemental or Burst
    if matches!(skill_type, SkillType::Elemental | SkillType::Burst)
        && let Some(pos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 122033)
    {
        let mut rem = false;
        if let Some(st_mut) = p.combat_statuses.get_mut(pos) {
            st_mut.usage = st_mut.usage.saturating_sub(1);
            if st_mut.usage == 0 {
                rem = true;
            }
        }
        if rem {
            p.combat_statuses.remove(pos);
            recompute_listen_mask(reg, p);
        }
    }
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
    let pre_dice_even = skill_type == SkillType::Normal && p.can_charged;
    let active = p.active_mut();
    if active.weapon_idx != INVALID_DEF {
        for tr in reg.cards[active.weapon_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                charged_only,
                per_round_limit,
                ..
            } = *tr
                && (!charged_only || pre_dice_even)
                && (per_round_limit == 0 || active.weapon_round_used < per_round_limit)
                && (!charged_only || base_cost.void > 0)
            {
                active.weapon_round_used += 1;
                break;
            }
        }
    }
    if active.artifact_idx != INVALID_DEF {
        let art_id = reg.cards[active.artifact_idx as usize].official_id;
        let art_skill_ok = match art_id {
            312012 => skill_type == SkillType::Normal,
            312013 => skill_type == SkillType::Elemental,
            _ => true,
        };
        if art_skill_ok {
            for tr in reg.cards[active.artifact_idx as usize].ongoing_triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    charged_only,
                    elem_filter,
                    per_round_limit,
                    ..
                } = *tr
                    && (!charged_only || pre_dice_even)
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
    }

    let mut removed_any = false;
    {
        let mut i = 0;
        while i < active.statuses.len() {
            let st = active.statuses.as_slice()[i];
            let is_any_skill = matches!(
                reg.statuses[st.def_idx as usize].official_id,
                301204 | 111157 | 172
            );
            if !is_any_skill && skill_type != SkillType::Normal {
                i += 1;
                continue;
            }
            let mut remove = false;
            for tr in reg.statuses[st.def_idx as usize].triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_skill: true,
                    charged_only,
                    elem_filter,
                    per_round_limit,
                    consume_usage,
                    ..
                } = *tr
                    && (!charged_only || pre_dice_even)
                    && (per_round_limit == 0 || st.round_used < per_round_limit)
                    && (elem_filter == DiceType::Unspecified
                        || (base_cost.elem_type == elem_filter && base_cost.elem_count > 0))
                    && (consume_usage || per_round_limit > 0)
                {
                    let st_mut = active.statuses.get_mut(i).unwrap();
                    if per_round_limit > 0 {
                        st_mut.round_used += 1;
                    }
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
                active.statuses.remove(i);
                removed_any = true;
            } else {
                i += 1;
            }
        }
    }
    // Chiori doll BombasticSideeyeTamoto (116096): consume on Chiori Normal Attack (1/round)
    if skill_type == SkillType::Normal
        && reg.characters[p.active().def_idx as usize].official_id == 1609
        && let Some(sm_mut) = p
            .summons
            .iter_mut()
            .find(|sm| reg.summons[sm.def_idx as usize].official_id == 116096 && sm.round_used == 0)
    {
        sm_mut.round_used += 1;
    }
    // Stormterror's Lair (321015): consume on skill with base_cost >= 4
    if base_cost.total_dice() >= 4
        && let Some(pos) = p.supports.iter().position(|sp| {
            reg.cards[sp.def_idx as usize].official_id == 321015 && sp.round_used == 0
        })
    {
        let mut rem = false;
        if let Some(sp_mut) = p.supports.get_mut(pos) {
            sp_mut.round_used += 1;
            if sp_mut.usage != 255 {
                sp_mut.usage = sp_mut.usage.saturating_sub(1);
                if sp_mut.usage == 0 {
                    rem = true;
                }
            }
        }
        if rem {
            p.supports.remove(pos);
            removed_any = true;
        }
    }
    if skill_type == SkillType::Normal {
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
                        || sdef.is_prepared
                        || (sdef.only_char_id != 0 && sdef.only_char_id != active_def.official_id)
                        || (sdef.once_per_round && active.elem_skill_used_round > 0)
                        || (sdef.official_id == 14182
                            && active.elem_skill_used_round > 0
                            && active.energy == 0)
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
                    let target_dep_cost = (has_cost_mod
                        || (p.special_flags & special_flag::HAS_GOLDEN_TROUPE) != 0)
                        && (cdef.talent_char_id != 0
                            || cdef.official_id == CARD_LIGHTNING_STILETTO);
                    let base_can_pay = if target_dep_cost {
                        true
                    } else {
                        let eff_cost = if hc.cost_delta == 0
                            && !has_ancient
                            && !cdef.is_token
                            && (p.special_flags & special_flag::HAS_MAMERE) == 0
                            && !has_cost_mod
                        {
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

                if has_tunable_die && (hc.conductive & NO_TUNING_BIT) == 0 {
                    out.push(Action::ElementalTuning {
                        hand_idx: hand_idx as u8,
                        burn_die: DiceType::Unspecified,
                    });
                }
            }

            // 3. Switch Active (target-aware so Ayaka 211051 etc. reduce cost for specific target)
            let opp_p = &state.players[(who ^ 1) as usize];
            for c in 0..MAX_CHARS as u8 {
                if c != p.active_idx && p.characters[c as usize].is_alive() {
                    let (sw_cost, _) = compute_switch_modifiers(reg, p, opp_p, Some(c));
                    if p.dice.can_pay(sw_cost, active.energy, p.legend_used) {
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
                        && !sdef.is_prepared
                        && (sdef.only_char_id == 0 || sdef.only_char_id == active_def.official_id)
                        && (!sdef.once_per_round || active.elem_skill_used_round == 0)
                        && (sdef.official_id != 14182
                            || active.elem_skill_used_round == 0
                            || active.energy > 0)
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
                    let target_dep_cost = (has_cost_mod
                        || (p.special_flags & special_flag::HAS_GOLDEN_TROUPE) != 0)
                        && (cdef.talent_char_id != 0
                            || cdef.official_id == CARD_LIGHTNING_STILETTO);
                    let base_can_pay = if target_dep_cost {
                        true
                    } else {
                        let eff_cost = if hc.cost_delta == 0
                            && !has_ancient
                            && !cdef.is_token
                            && (p.special_flags & special_flag::HAS_MAMERE) == 0
                            && !has_cost_mod
                        {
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
                if has_tunable && (hc.conductive & NO_TUNING_BIT) == 0 {
                    mask[47 + hand_idx] = true;
                }
            }

            let opp_p = &state.players[(who ^ 1) as usize];
            for (c, (ch, slot)) in p.characters.iter().zip(mask.iter_mut()).enumerate() {
                if c != p.active_idx as usize && ch.is_alive() {
                    let (sw_cost, _) = compute_switch_modifiers(reg, p, opp_p, Some(c as u8));
                    if p.dice.can_pay(sw_cost, active.energy, p.legend_used) {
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
                    enter_action_phase_from_roll(reg, state, first, false);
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
                let prev_act = state.players[who as usize].active_idx as usize;
                state.players[who as usize].active_idx = c;
                state.players[who as usize].plunging = PlungingStatus::Eligible;
                on_char_become_active(reg, &mut state.players[who as usize], c as usize);
                IN_DEFEATED_SWITCH.with(|f| f.set(true));
                fire_on_switch_active_hooks(reg, state, who, prev_act, c as usize);
                IN_DEFEATED_SWITCH.with(|f| f.set(false));
            }
            if check_winner(state) {
                return StepOutcome {
                    terminal: true,
                    winner: state.winner,
                };
            }
            let other = who ^ 1;
            if !state.players[who as usize].active().is_alive()
                && state.players[who as usize].alive_count() > 0
            {
                state.waiting = WaitingFor::DefeatedSwitch {
                    who,
                    next_turn_after,
                };
            } else if !state.players[other as usize].active().is_alive()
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
        p.set_has_defeated_this_round(false);
        if state.round > 1 {
            p.plunging = PlungingStatus::None;
        }
        p.mona_passive_used = false;
        for ch in &mut p.characters {
            ch.satiated = false;
            if ch.weapon_idx != INVALID_DEF
                && reg.cards[ch.weapon_idx as usize].official_id == 311309
            {
                // PortablePowerSaw (311309): preserve stoic counter in high nibble, reset per-round bit in low nibble
                ch.weapon_round_used &= 0xF0;
            } else if ch.weapon_idx != INVALID_DEF
                && reg.cards[ch.weapon_idx as usize].official_id == 311508
            {
                // SplendorOfTranquilWaters (311508): preserve lake counter in bits 1..7, reset per-round bit 0
                ch.weapon_round_used &= !1;
            } else {
                ch.weapon_round_used = 0;
            }
            ch.artifact_round_used = 0;
            ch.talent_round_used = 0;
            ch.elem_skill_used_round = 0;
            for st in ch.statuses.iter_mut() {
                st.round_used = 0;
            }
        }
        for st in p.combat_statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id != 122041 {
                st.round_used = 0;
            }
        }
        for sp in p.supports.iter_mut() {
            let sid = reg.cards[sp.def_idx as usize].official_id;
            if sid != 321011 {
                sp.round_used = 0;
            }
            if sid == 303061 {
                sp.counter = 0;
            }
        }
        for sm in p.summons.iter_mut() {
            let sid = reg.summons[sm.def_idx as usize].official_id;
            if sid == 122043 {
                sm.round_used &= 0x7F;
            } else if !matches!(
                sid,
                SUMMON_LARGE_WIND_SPIRIT
                    | 115012
                    | 115034
                    | 115052
                    | 115082
                    | 205
                    | 212
                    | 114081
                    | 116140
                    | 121052
            ) {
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

fn enter_action_phase_from_roll(
    reg: &Registry,
    state: &mut GameState,
    first: u8,
    include_round_start_supports: bool,
) {
    if include_round_start_supports {
        for w in [first, first ^ 1] {
            trigger_round_start_supports(reg, state, w);
        }
    }
    // Flower of Paradise Lost (312028): `on actionPhase` when crystal == 5 (shares perRound 2 with `on reaction`) -> +1 Omni & draw 1
    for w in [first, first ^ 1] {
        let mut fires = 0u8;
        for ch in &mut state.players[w as usize].characters {
            if ch.is_alive()
                && ch.artifact_idx != INVALID_DEF
                && reg.cards[ch.artifact_idx as usize].official_id == 312028
                && (ch.artifact_match_used >> 4) >= 5
                && ch.artifact_round_used < 2
            {
                ch.artifact_round_used += 1;
                fires += 1;
            }
        }
        for _ in 0..fires {
            state.players[w as usize].dice.add(DiceType::Omni, 1);
            draw_cards_with_triggers(reg, state, w, 1);
        }
    }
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
                bm != 0 && bm == tmask && !p.supports.iter().any(|sp| sp.def_idx == cidx)
            });
        if let Some(bidx) = blessing_idx {
            let in_hand = p.hands.iter().any(|h| h.def_idx == bidx);
            if in_hand || p.hands.len() < MAX_HANDS {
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
    for w in [first, first ^ 1] {
        if (state.players[w as usize].special_flags & special_flag::HAS_ARTIFACT_ROUND_START) != 0 {
            for c_idx in 0..MAX_CHARS {
                if !state.players[w as usize].characters[c_idx].is_alive() {
                    continue;
                }
                let art = state.players[w as usize].characters[c_idx].artifact_idx;
                if art != INVALID_DEF && reg.cards[art as usize].official_id != 312028 {
                    for tr in reg.cards[art as usize].ongoing_triggers {
                        if let TriggerKind::RoundStartOps { ops } = *tr {
                            execute_ops(reg, state, w, (c_idx + 1) as u8, ops, SkillType::Passive);
                        }
                    }
                }
            }
        }
        if (state.players[w as usize].special_flags & special_flag::HAS_JADE_CHAMBER) != 0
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
        if (state.players[w as usize].special_flags & special_flag::HAS_FLAMES_OF_WAR) != 0 {
            let opp_w = w ^ 1;
            let my_pos = state.players[w as usize]
                .supports
                .iter()
                .position(|sp| reg.cards[sp.def_idx as usize].official_id == 300006);
            if let Some(mp) = my_pos
                && state.players[w as usize].supports.as_slice()[mp].round_used == 0
            {
                let my_sp = state.players[w as usize].supports.as_slice()[mp].counter;
                let opp_pos = state.players[opp_w as usize]
                    .supports
                    .iter()
                    .position(|sp| reg.cards[sp.def_idx as usize].official_id == 300006);
                let opp_sp = opp_pos.map_or(0, |op| {
                    state.players[opp_w as usize].supports.as_slice()[op].counter
                });
                if my_sp > opp_sp {
                    state.players[w as usize]
                        .supports
                        .get_mut(mp)
                        .unwrap()
                        .counter = 0;
                    state.players[w as usize]
                        .supports
                        .get_mut(mp)
                        .unwrap()
                        .round_used = 1;
                    if let Some(op) = opp_pos {
                        state.players[opp_w as usize]
                            .supports
                            .get_mut(op)
                            .unwrap()
                            .round_used = 1;
                    }
                    if let Some(sidx) = reg.find_status_idx(300007) {
                        let act_i = state.players[w as usize].active_idx as usize;
                        add_char_status(reg, &mut state.players[w as usize], act_i, sidx);
                    }
                }
            }
        }
        for sp in state.players[w as usize].supports.iter_mut() {
            if reg.cards[sp.def_idx as usize].official_id == 321011 && sp.counter > 0 {
                let d1 = DiceType::from_u8(sp.round_used & 0x0F);
                if d1 != DiceType::Unspecified {
                    state.players[w as usize].dice.add(d1, 1);
                }
                if sp.counter >= 2 {
                    let d2 = DiceType::from_u8((sp.round_used >> 4) & 0x0F);
                    if d2 != DiceType::Unspecified {
                        state.players[w as usize].dice.add(d2, 1);
                    }
                }
                sp.counter = 0;
                sp.round_used = 0;
            }
        }
        let mut xilonen_triggered = false;
        for ch in &mut state.players[w as usize].characters {
            if ch.is_alive()
                && reg.characters[ch.def_idx as usize].official_id == 1611
                && let Some(npos) = ch.statuses.iter().position(|st| {
                    reg.statuses[st.def_idx as usize].official_id == 116111 && st.counter >= 2
                })
            {
                ch.statuses.remove(npos);
                if ch.technique_idx != INVALID_DEF
                    && reg.cards[ch.technique_idx as usize].official_id == 116112
                {
                    ch.technique_idx = INVALID_DEF;
                }
                xilonen_triggered = true;
            }
        }
        if xilonen_triggered {
            let mut elem_ids = [0u32; MAX_CHARS];
            for (i, ch) in state.players[w as usize].characters.iter().enumerate() {
                elem_ids[i] = match reg.characters[ch.def_idx as usize].element {
                    DiceType::Geo => 216113,
                    DiceType::Hydro => 216114,
                    DiceType::Pyro => 216115,
                    DiceType::Cryo => 216116,
                    DiceType::Electro => 216117,
                    _ => 0,
                };
            }
            let opp_i = (w ^ 1) as usize;
            for eid in elem_ids {
                if eid != 0
                    && let Some(sidx) = reg.find_status_idx(eid)
                {
                    add_combat_status(reg, &mut state.players[opp_i], sidx);
                }
            }
        }
        if state.players[w as usize]
            .summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 115082)
            && let Some(t_idx) = reg.find_status_idx(115083)
        {
            add_combat_status(reg, &mut state.players[w as usize], t_idx);
        }
        if state.players[w as usize]
            .summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 113093)
            && let Some(p_idx) = reg.find_status_idx(113094)
        {
            add_combat_status(reg, &mut state.players[w as usize], p_idx);
        }
        if state.players[w as usize].characters.iter().any(|ch| {
            ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 225041
        }) && let Some(res_idx) = reg.find_status_idx(210)
        {
            let opp_i = (w ^ 1) as usize;
            if state.players[opp_i].hands.len() >= 7 {
                let oa = state.players[opp_i].active_idx as usize;
                add_char_status(reg, &mut state.players[opp_i], oa, res_idx);
            }
            if state.players[w as usize].hands.len() >= 7 {
                let ma = state.players[w as usize].active_idx as usize;
                add_char_status(reg, &mut state.players[w as usize], ma, res_idx);
                add_char_status(reg, &mut state.players[w as usize], ma, res_idx);
            }
        }
        for ch in &mut state.players[w as usize].characters {
            if ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 226041
            {
                let (new_aura, _) = resolve_reaction(ch.aura, DamageType::Geo, LunarFlags(0));
                ch.aura = new_aura;
            }
        }
        if state.round.is_multiple_of(2)
            && let Some(gf_idx) = reg.find_status_idx(123061)
        {
            for c in 0..MAX_CHARS {
                if state.players[w as usize].characters[c].is_alive()
                    && reg.characters[state.players[w as usize].characters[c].def_idx as usize]
                        .official_id
                        == 2306
                {
                    add_char_status(reg, &mut state.players[w as usize], c, gf_idx);
                }
            }
        }
        for c_idx in 0..MAX_CHARS {
            if !state.players[w as usize].characters[c_idx].is_alive() {
                continue;
            }
            if let Some(pos) = state.players[w as usize].characters[c_idx]
                .statuses
                .iter()
                .position(|st| {
                    matches!(
                        reg.statuses[st.def_idx as usize].official_id,
                        115175 | 115176
                    )
                })
            {
                let st = state.players[w as usize].characters[c_idx]
                    .statuses
                    .remove(pos);
                let sid = reg.statuses[st.def_idx as usize].official_id;
                {
                    let p = &mut state.players[w as usize];
                    let mut best_dt: Option<DiceType> = None;
                    let mut best_key = (2u8, 0i16, 99u8);
                    for idx in 0..8usize {
                        let cnt = p.dice.count_idx(idx);
                        if cnt > 0 {
                            let dt = DiceType::from_idx(idx);
                            let key = (u8::from(dt == DiceType::Omni), -(cnt as i16), idx as u8);
                            if key < best_key {
                                best_key = key;
                                best_dt = Some(dt);
                            }
                        }
                    }
                    if let Some(dt) = best_dt {
                        p.dice.remove(dt, 1);
                    }
                }
                let prev = state.players[w as usize].active_idx as usize;
                if prev != c_idx {
                    let p = &mut state.players[w as usize];
                    p.active_idx = c_idx as u8;
                    p.plunging = PlungingStatus::Eligible;
                    on_char_become_active(reg, p, c_idx);
                    fire_on_switch_active_hooks(reg, state, w, prev, c_idx);
                }
                let p = &mut state.players[w as usize];
                if sid == 115176 {
                    let mut elem_mask = 0u8;
                    for ch in &p.characters {
                        elem_mask |= 1u8 << reg.characters[ch.def_idx as usize].element.idx();
                    }
                    let inf_id = if (elem_mask & (1 << DiceType::Pyro.idx())) != 0 {
                        Some(175u32)
                    } else if (elem_mask & (1 << DiceType::Hydro.idx())) != 0 {
                        Some(174u32)
                    } else if (elem_mask & (1 << DiceType::Electro.idx())) != 0 {
                        Some(176u32)
                    } else if (elem_mask & (1 << DiceType::Cryo.idx())) != 0 {
                        Some(173u32)
                    } else {
                        None
                    };
                    if let Some(iid) = inf_id
                        && let Some(i_idx) = reg.find_status_idx(iid)
                    {
                        add_char_status(reg, p, c_idx, i_idx);
                    }
                }
                let prep_id = if sid == 115175 { 115177 } else { 115178 };
                if let Some(pidx) = reg.find_status_idx(prep_id) {
                    add_char_status(reg, p, c_idx, pidx);
                }
                recompute_listen_mask(reg, p);
            }
        }
        for sp_i in 0..state.players[w as usize].supports.len() {
            let sp = state.players[w as usize].supports.as_slice()[sp_i];
            if reg.cards[sp.def_idx as usize].official_id == 323008 {
                let need = 2u8.saturating_sub(sp.counter);
                let mut discarded = 0u8;
                for _ in 0..need {
                    let p = &mut state.players[w as usize];
                    if p.hands.is_empty() {
                        break;
                    }
                    let mut best_i = 0usize;
                    let mut best_c = i32::MIN;
                    for (hi, h) in p.hands.iter().enumerate() {
                        let c = i32::from(reg.cards[h.def_idx as usize].cost.total_dice())
                            + i32::from(h.cost_delta);
                        if c > best_c {
                            best_c = c;
                            best_i = hi;
                        }
                    }
                    let rem = p.hands.remove(best_i);
                    on_card_discarded(reg, state, w, rem);
                    discarded += 1;
                }
                if let Some(sp_mut) = state.players[w as usize].supports.get_mut(sp_i) {
                    sp_mut.counter = (sp_mut.counter + discarded).min(2);
                    sp_mut.round_used = 0;
                }
            }
        }
        let mut lp_i = 0;
        while lp_i < state.players[w as usize].supports.len() {
            let sp = state.players[w as usize].supports.as_slice()[lp_i];
            if reg.cards[sp.def_idx as usize].official_id == 322033 {
                let target = sp.usage.clamp(1, 3);
                let next_prog = sp.counter.saturating_add(1);
                if next_prog >= target {
                    state.players[w as usize].supports.remove(lp_i);
                    recompute_listen_mask(reg, &mut state.players[w as usize]);
                    execute_ops(
                        reg,
                        state,
                        w,
                        0,
                        &[EffectOp::HealMostInjured {
                            value: (target * 2) as i8,
                        }],
                        SkillType::Passive,
                    );
                    continue;
                } else if let Some(sp_mut) = state.players[w as usize].supports.get_mut(lp_i) {
                    sp_mut.counter = next_prog;
                }
            }
            lp_i += 1;
        }
        for sm in state.players[w as usize].summons.as_slice() {
            if reg.summons[sm.def_idx as usize].official_id == 115096 {
                state.players[w as usize].dice.add(DiceType::Anemo, 1);
            }
        }
        if let Some(tr_pos) = state.players[w as usize]
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 300012)
        {
            let mut trigger_return = false;
            if let Some(st_mut) = state.players[w as usize].combat_statuses.get_mut(tr_pos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    trigger_return = true;
                }
            }
            if trigger_return {
                state.players[w as usize].combat_statuses.remove(tr_pos);
                let saved = state.players[w as usize].the_return_cards;
                state.players[w as usize].the_return_cards = [0; 3];
                let p = &mut state.players[w as usize];
                for cid_plus1 in saved {
                    if cid_plus1 != 0 && p.hands.len() < MAX_HANDS {
                        p.hands.push(HandCard {
                            def_idx: cid_plus1 - 1,
                            cost_delta: -3,
                            conductive: NOT_IN_INITIAL_PILE_BIT,
                        });
                    }
                }
                recompute_listen_mask(reg, &mut state.players[w as usize]);
            }
        }
        if state.players[w as usize]
            .characters
            .iter()
            .any(|ch| ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1217)
            && let Some(gi_idx) = reg.find_status_idx(112174)
        {
            add_combat_status(reg, &mut state.players[w as usize], gi_idx);
        }
        if (state.players[w as usize].listen_mask & event_mask::ON_ROUND_START) != 0 {
            let mut ci = 0;
            while ci < state.players[w as usize].combat_statuses.len() {
                let st = state.players[w as usize].combat_statuses.as_slice()[ci];
                let mut fired_ops: Option<&'static [EffectOp]> = None;
                let mut remove = false;
                for tr in reg.statuses[st.def_idx as usize].triggers {
                    if let TriggerKind::RoundStartOps { ops } = *tr {
                        fired_ops = Some(ops);
                        if let Some(st_mut) = state.players[w as usize].combat_statuses.get_mut(ci)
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
                    state.players[w as usize].combat_statuses.remove(ci);
                    recompute_listen_mask(reg, &mut state.players[w as usize]);
                }
                if let Some(ops) = fired_ops {
                    execute_ops(reg, state, w, 0, ops, SkillType::Passive);
                }
                if !remove {
                    ci += 1;
                }
            }
        }
        if check_winner(state) {
            return;
        }
    }
    state.phase = Phase::Action;
    enter_action_turn(reg, state, first);
}

/// Trigger `onActionPhase` startup hooks + first turn entry (for hydrated test states).
pub fn run_action_phase_start(reg: &Registry, state: &mut GameState) {
    let first = state.current_turn;
    enter_action_phase_from_roll(reg, state, first, true);
}

/// Trigger `onBeforeAction` turn entry without `onActionPhase` (for hydrated `phase="action", prevPhase=null` tests).
pub fn enter_action_turn_pub(reg: &Registry, state: &mut GameState) {
    let first = state.current_turn;
    enter_action_turn(reg, state, first);
}

/// Advance a hydrated state starting in `Phase::End` through End Phase -> next round Action Phase.
pub fn advance_from_end_phase(reg: &Registry, state: &mut GameState) {
    run_end_phase(reg, state);
    while matches!(state.waiting, WaitingFor::Reroll { .. }) {
        step(reg, state, Action::RerollPreset(0));
    }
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
                    } else if cdef.official_id == 322014 {
                        // Kid Kujirai (322014): generate 1 Omni die (1/round), then move to opponent support area if room
                        // without counting as dispose (no usage consumed).
                        if sp.round_used == 0 {
                            execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                            let opp = who ^ 1;
                            if state.players[opp as usize].supports.len() < MAX_SUPPORTS
                                && i < state.players[who as usize].supports.len()
                            {
                                let mut moved = state.players[who as usize].supports.remove(i);
                                moved.round_used = 1;
                                recompute_listen_mask(reg, &mut state.players[who as usize]);
                                state.players[opp as usize].supports.push(moved);
                                recompute_listen_mask(reg, &mut state.players[opp as usize]);
                                continue;
                            } else if let Some(sp_mut) =
                                state.players[who as usize].supports.get_mut(i)
                            {
                                sp_mut.round_used = 1;
                            }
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
    // Summons with `on actionPhase` (e.g. Lynette BogglecatBox 115082 -> BogglecatBoxsTaunt 115083, Faruzan 115096 -> +1 Anemo)
    let has_bogglecat = state.players[who as usize]
        .summons
        .iter()
        .any(|sm| reg.summons[sm.def_idx as usize].official_id == 115082);
    if has_bogglecat && let Some(taunt_idx) = reg.find_status_idx(115083) {
        add_combat_status(reg, &mut state.players[who as usize], taunt_idx);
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
    } else if (state.skip_next_turn_mask & (1 << who)) != 0 {
        state.skip_next_turn_mask &= !(1 << who);
        who ^ 1
    } else {
        who
    };
    state.current_turn = actor;
    // Flowing Purity (311110): `on beforeAction` (`listenTo all`, 1/round) when holder has NO BondOfLife (122) ->
    // generate 1 random basic elemental die & attach FlowingPurityInEffect (301112)
    for side in [actor, actor ^ 1] {
        for c_idx in 0..MAX_CHARS {
            let fire_fp = {
                let ch = &state.players[side as usize].characters[c_idx];
                ch.is_alive()
                    && ch.weapon_idx != INVALID_DEF
                    && reg.cards[ch.weapon_idx as usize].official_id == 311110
                    && ch.weapon_round_used == 0
                    && !ch
                        .statuses
                        .iter()
                        .any(|st| reg.statuses[st.def_idx as usize].official_id == 122)
            };
            if fire_fp {
                state.players[side as usize].characters[c_idx].weapon_round_used = 1;
                let elem = DiceType::from_idx(state.rng.next_bound(7));
                let p = &mut state.players[side as usize];
                p.dice.add(elem, 1);
                if let Some(fpe_idx) = reg.find_status_idx(301112) {
                    add_char_status(reg, p, c_idx, fpe_idx);
                }
            }
        }
    }
    // Fatui Electro Cicin Mage ElectroCicinsGleam (224041): `on beforeAction` (`listenTo samePlayer`, 1/round)
    // if ElectroCicin (124041) has usage >= 3 -> trigger ElectroCicin End Phase effect
    if let Some(ec_pos) = state.players[actor as usize]
        .summons
        .iter()
        .position(|sm| reg.summons[sm.def_idx as usize].official_id == 124041 && sm.usage >= 3)
        && let Some(ch_pos) = state.players[actor as usize]
            .characters
            .iter()
            .position(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 224041
                    && ch.talent_round_used == 0
            })
    {
        state.players[actor as usize].characters[ch_pos].talent_round_used = 1;
        trigger_single_summon_end_phase(reg, state, actor, ec_pos);
    }
    // Kaveh BurstScan (117082): `on beforeAction` (`listenTo all`):
    // if DendroCore or BountifulCore exists and pile is non-empty, discard pile[0] (triggering on selfDiscard);
    // if that defeats opp active, pause for DefeatedSwitch before resolving BurstScan's `on discard` Dendro damage.
    for side in [actor, actor ^ 1] {
        let should_scan = state.players[side as usize]
            .combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 117082)
            && !state.players[side as usize].pile.is_empty()
            && (state.players[side as usize]
                .combat_statuses
                .iter()
                .any(|st| st.def_idx == reg.dendro_core_idx)
                || state.players[side as usize]
                    .summons
                    .iter()
                    .any(|sm| sm.def_idx == reg.bountiful_core_idx));
        if should_scan {
            let discarded_def = state.players[side as usize].pile.pop().unwrap();
            let disc_id = reg.cards[discarded_def as usize].official_id;
            let disc_cost = reg.cards[discarded_def as usize].cost.total_dice().min(15);
            let opp_s = side ^ 1;
            // `on selfDiscard` triggers for discarded pile card (e.g. FlamestriderSoaringAscent 113154)
            if matches!(disc_id, 113154 | 113131) {
                let def_idx = state.players[opp_s as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    side,
                    opp_s,
                    def_idx,
                    DamageType::Pyro,
                    1,
                    SkillType::Passive,
                );
            }
            if check_winner(state) {
                return;
            }
            if !state.players[opp_s as usize].active().is_alive()
                && state.players[opp_s as usize].alive_count() > 0
            {
                state.pending_post_skill = Some(PendingPostSkill {
                    caster: side,
                    caster_char_idx: 0,
                    skill_type: SkillType::Passive,
                    gain_energy: false,
                    was_charged: false,
                    was_plunging: false,
                    pre_combat_len: 0x80 | disc_cost,
                    skill_idx: INVALID_DEF,
                });
                state.waiting = WaitingFor::DefeatedSwitch {
                    who: opp_s,
                    next_turn_after: actor,
                };
                return;
            }
            finish_burst_scan(reg, state, side, disc_cost as i8);
            if check_winner(state) {
                return;
            }
            if !state.players[opp_s as usize].active().is_alive()
                && state.players[opp_s as usize].alive_count() > 0
            {
                state.waiting = WaitingFor::DefeatedSwitch {
                    who: opp_s,
                    next_turn_after: actor,
                };
                return;
            }
        }
    }
    // 1. Trigger `on beforeAction` support & character status effects (e.g. Opera Epiclese, Varesa `SuddenOnrush` 114154)
    //    BEFORE checking prepared skills so SuddenOnrush -> ApexDrive -> VolcanoKablam fires on the same turn!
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
                                .filter(|c| c.is_alive())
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
                                    let tech = if c.technique_idx != INVALID_DEF {
                                        u16::from(
                                            reg.cards[c.technique_idx as usize].cost.total_dice(),
                                        )
                                    } else {
                                        0
                                    };
                                    w + a + t + tech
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
        // Character statuses with `BeforeActionOps` (e.g. Varesa `SuddenOnrush` 114154)
        for c_idx in 0..MAX_CHARS {
            if !state.players[actor as usize].characters[c_idx].is_alive() {
                continue;
            }
            let mut si = 0;
            while si
                < state.players[actor as usize].characters[c_idx]
                    .statuses
                    .len()
            {
                let st = state.players[actor as usize].characters[c_idx]
                    .statuses
                    .as_slice()[si];
                let sdef = &reg.statuses[st.def_idx as usize];
                let mut remove = false;
                let mut fired: Option<&'static [EffectOp]> = None;
                for tr in sdef.triggers {
                    if let TriggerKind::BeforeActionOps {
                        per_round_limit,
                        ops,
                    } = *tr
                        && (per_round_limit == 0 || st.round_used < per_round_limit)
                    {
                        if let Some(st_mut) = state.players[actor as usize].characters[c_idx]
                            .statuses
                            .get_mut(si)
                        {
                            st_mut.round_used += 1;
                            st_mut.usage = st_mut.usage.saturating_sub(1);
                            if st_mut.usage == 0 {
                                remove = true;
                            }
                        }
                        fired = Some(ops);
                        break;
                    }
                }
                if remove {
                    state.players[actor as usize].characters[c_idx]
                        .statuses
                        .remove(si);
                    recompute_listen_mask(reg, &mut state.players[actor as usize]);
                }
                if let Some(ops) = fired {
                    if sdef.official_id == 114154 {
                        let prev_active = state.players[actor as usize].active_idx as usize;
                        if prev_active != c_idx
                            && state.players[actor as usize].characters[c_idx].is_alive()
                        {
                            let p = &mut state.players[actor as usize];
                            p.active_idx = c_idx as u8;
                            p.plunging = PlungingStatus::Eligible;
                            on_char_become_active(reg, p, c_idx);
                            fire_on_switch_active_hooks(reg, state, actor, prev_active, c_idx);
                        }
                    } else if !ops.is_empty() {
                        execute_ops(
                            reg,
                            state,
                            actor,
                            (c_idx + 1) as u8,
                            ops,
                            SkillType::Passive,
                        );
                    }
                }
                if !remove {
                    si += 1;
                }
            }
        }
        // Generic combat statuses with `BeforeActionOps` (e.g. Yae Miko `TenkoThunderbolts` 114083)
        let mut ci = 0;
        while ci < state.players[actor as usize].combat_statuses.len() {
            let st = state.players[actor as usize].combat_statuses.as_slice()[ci];
            let sdef = &reg.statuses[st.def_idx as usize];
            if sdef.official_id == 117122 {
                ci += 1;
                continue;
            }
            let mut remove = false;
            let mut fired: Option<&'static [EffectOp]> = None;
            for tr in sdef.triggers {
                if let TriggerKind::BeforeActionOps {
                    per_round_limit,
                    ops,
                } = *tr
                    && (per_round_limit == 0 || st.round_used < per_round_limit)
                {
                    if let Some(st_mut) = state.players[actor as usize].combat_statuses.get_mut(ci)
                    {
                        st_mut.round_used += 1;
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    fired = Some(ops);
                    break;
                }
            }
            if remove {
                state.players[actor as usize].combat_statuses.remove(ci);
                recompute_listen_mask(reg, &mut state.players[actor as usize]);
            }
            if let Some(ops) = fired
                && !ops.is_empty()
            {
                execute_ops(reg, state, actor, 0, ops, SkillType::Passive);
                if check_winner(state) {
                    return;
                }
                let opp = actor ^ 1;
                if !state.players[opp as usize].active().is_alive()
                    && state.players[opp as usize].alive_count() > 0
                {
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who: opp,
                        next_turn_after: actor,
                    };
                    return;
                }
            }
            if !remove {
                ci += 1;
            }
        }
        // Combat status `117122` (Nefer `SenetStrategyDanceOfAThousandNightsInEffect`):
        // once beforeAction -> attach -1 cost_delta to up to 3 highest-cost SeedsOfDeceit (117121) in hand.
        if let Some(cpos) = state.players[actor as usize]
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 117122)
        {
            state.players[actor as usize].combat_statuses.remove(cpos);
            recompute_listen_mask(reg, &mut state.players[actor as usize]);
            let p = &mut state.players[actor as usize];
            let mut cands = [(0usize, 0i16); MAX_HANDS];
            let mut n = 0usize;
            for (idx, h) in p.hands.iter().enumerate() {
                let cdef = &reg.cards[h.def_idx as usize];
                if cdef.official_id == 117121 {
                    let eff = (i16::from(cdef.cost.total_dice()) + i16::from(h.cost_delta)).max(0);
                    cands[n] = (idx, eff);
                    n += 1;
                }
            }
            cands[..n].sort_by_key(|a| std::cmp::Reverse(a.1));
            for &(hand_i, _) in cands[..n.min(3)].iter() {
                if let Some(hc) = p.hands.get_mut(hand_i) {
                    hc.cost_delta = hc.cost_delta.saturating_sub(1);
                }
            }
        }
    }
    // 2. Auto-execute prepared / `replaceActionBySkill` skill if active character holds one
    //    (Beidou, Candace, Flins, Varesa, Gaming `WushouArts`, Kazuha `MidareRanzan*`, etc.)
    if (state.players[actor as usize].special_flags & special_flag::HAS_PREPARED_SKILL) != 0 {
        let act_idx = state.players[actor as usize].active_idx as usize;
        if state.players[actor as usize].characters[act_idx].is_alive()
            && !is_skill_disabled(reg, &state.players[actor as usize].characters[act_idx])
            && let Some(pos) = state.players[actor as usize].characters[act_idx]
                .statuses
                .iter()
                .position(|st| {
                    let sd = &reg.statuses[st.def_idx as usize];
                    sd.prepare_skill_idx != INVALID_DEF
                        || matches!(sd.official_id, 122053 | 301303 | 301305)
                })
        {
            let st_snapshot = state.players[actor as usize].characters[act_idx]
                .statuses
                .as_slice()[pos];
            let st_def_idx = st_snapshot.def_idx;
            let st_official_id = reg.statuses[st_def_idx as usize].official_id;
            if st_official_id == 122053 {
                // MistBubbleLockdownPreparing (122053) -> MistBubbleLockdown (1220512):
                // deal 1 Hydro to opp active, attach MistBubblePrison (122052), dispose MistBubbleSlime (122051) if usage == 0.
                state.players[actor as usize].characters[act_idx]
                    .statuses
                    .remove(pos);
                recompute_listen_mask(reg, &mut state.players[actor as usize]);
                let opp_a = actor ^ 1;
                let def_idx = state.players[opp_a as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    actor,
                    opp_a,
                    def_idx,
                    DamageType::Hydro,
                    1,
                    SkillType::Passive,
                );
                if state.players[opp_a as usize].characters[def_idx].is_alive()
                    && let Some(mp_idx) = reg.find_status_idx(122052)
                {
                    add_char_status(reg, &mut state.players[opp_a as usize], def_idx, mp_idx);
                }
                {
                    let p = &mut state.players[actor as usize];
                    let ch = &mut p.characters[act_idx];
                    if ch.technique_idx != INVALID_DEF
                        && reg.cards[ch.technique_idx as usize].official_id == 122051
                        && ch.technique_usage == 0
                    {
                        ch.technique_idx = INVALID_DEF;
                        recompute_listen_mask(reg, p);
                    }
                }
                if check_winner(state) {
                    return;
                }
                let next_after = if state.players[opp_a as usize].declared_end {
                    actor
                } else {
                    opp_a
                };
                if !state.players[opp_a as usize].active().is_alive()
                    && state.players[opp_a as usize].alive_count() > 0
                {
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who: opp_a,
                        next_turn_after: next_after,
                    };
                    return;
                }
                enter_action_turn(reg, state, next_after);
                return;
            }
            if matches!(st_official_id, 301303 | 301305) {
                // TatankasaurusStatus01 (301303 -> 301305) / TatankasaurusStatus02 (301305):
                // Official order: replace 301303 with 301305 FIRST (triggering CollectiveOfPlenty -> Exercise 5!),
                // then execute active character's Normal Attack (slot 0, gain_energy = true).
                state.players[actor as usize].characters[act_idx]
                    .statuses
                    .remove(pos);
                if st_official_id == 301303
                    && let Some(t2_idx) = reg.find_status_idx(301305)
                {
                    add_char_status(reg, &mut state.players[actor as usize], act_idx, t2_idx);
                    if state.players[actor as usize]
                        .supports
                        .iter()
                        .any(|sp| reg.cards[sp.def_idx as usize].official_id == 321028)
                    {
                        add_exercise(reg, &mut state.players[actor as usize], act_idx, 3);
                    }
                    trigger_fruits_of_training(
                        reg,
                        &mut state.players[actor as usize],
                        Some(act_idx),
                    );
                }
                recompute_listen_mask(reg, &mut state.players[actor as usize]);
                let ch_def = &reg.characters
                    [state.players[actor as usize].characters[act_idx].def_idx as usize];
                let nsidx = ch_def.skill_idxs[0];
                let nsdef = &reg.skills[nsidx as usize];
                execute_skill_body(reg, state, actor, 0, nsdef);
                if check_winner(state) {
                    return;
                }
                if nsdef.gain_energy {
                    let ch = &mut state.players[actor as usize].characters[act_idx];
                    if ch.is_alive() && ch.energy < ch.max_energy {
                        ch.energy += 1;
                    }
                }
                let opp_a = actor ^ 1;
                let next_after = if state.players[opp_a as usize].declared_end {
                    actor
                } else {
                    opp_a
                };
                if !state.players[opp_a as usize].active().is_alive()
                    && state.players[opp_a as usize].alive_count() > 0
                {
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who: opp_a,
                        next_turn_after: next_after,
                    };
                    return;
                }
                enter_action_turn(reg, state, next_after);
                return;
            }
            let sidx = reg.statuses[st_def_idx as usize].prepare_skill_idx;
            let is_midare = matches!(st_official_id, 115051 | 115053 | 115054 | 115055 | 115056);
            if !is_midare {
                if st_official_id == 115178 {
                    let mut rem_v = false;
                    if let Some(st_mut) = state.players[actor as usize].characters[act_idx]
                        .statuses
                        .get_mut(pos)
                    {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            rem_v = true;
                        }
                    }
                    if rem_v {
                        state.players[actor as usize].characters[act_idx]
                            .statuses
                            .remove(pos);
                        recompute_listen_mask(reg, &mut state.players[actor as usize]);
                    }
                } else {
                    state.players[actor as usize].characters[act_idx]
                        .statuses
                        .remove(pos);
                    recompute_listen_mask(reg, &mut state.players[actor as usize]);
                }
            }
            let sdef = &reg.skills[sidx as usize];
            if sdef.official_id == 15135 {
                // Shikanoin Heizou HeartstopperStrikeCharge (15135): 4 + increaseDmg Anemo (stored in PreexistingGuilt.counter)
                let opp_a = actor ^ 1;
                let def_idx = state.players[opp_a as usize].active_idx as usize;
                let dmg_val = 4 + st_snapshot.counter;
                apply_damage(
                    reg,
                    state,
                    actor,
                    opp_a,
                    def_idx,
                    DamageType::Anemo,
                    dmg_val,
                    sdef.skill_type,
                );
                if check_winner(state) {
                    return;
                }
                if !state.players[opp_a as usize].active().is_alive()
                    && state.players[opp_a as usize].alive_count() > 0
                {
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who: opp_a,
                        next_turn_after: actor ^ 1,
                    };
                    return;
                }
                enter_action_turn(reg, state, actor ^ 1);
                return;
            }
            if matches!(sdef.official_id, 14155 | 13164) || is_midare {
                // Varesa `14155`, Gaming `13164`, Kazuha `MidareRanzan` count as plunging attacks
                state.players[actor as usize].plunging = PlungingStatus::Consumed;
            }
            let pre_combat_len = ((state.players[actor as usize].characters[act_idx]
                .statuses
                .len() as u8)
                << 4)
                | (state.players[actor as usize].combat_statuses.len() as u8 & 0x0F);
            execute_skill_body(reg, state, actor, 0, sdef);
            // Chain `nextStatus` for multi-step prepared skills (Rockbreaker Ax 126042 -> 126043, Electro Hypostasis 124011 -> 124012)
            let next_prep_id = match st_official_id {
                126042 => Some(126043u32),
                124011 => Some(124012u32),
                _ => None,
            };
            if let Some(nid) = next_prep_id
                && state.players[actor as usize].characters[act_idx].is_alive()
                && let Some(nidx) = reg.find_status_idx(nid)
            {
                add_char_status(reg, &mut state.players[actor as usize], act_idx, nidx);
            }
            if is_midare
                && let Some(mpos) = state.players[actor as usize].characters[act_idx]
                    .statuses
                    .iter()
                    .position(|st| st.def_idx == st_def_idx)
            {
                state.players[actor as usize].characters[act_idx]
                    .statuses
                    .remove(mpos);
                recompute_listen_mask(reg, &mut state.players[actor as usize]);
            }
            if matches!(sdef.official_id, 14155 | 13164) || is_midare {
                state.players[actor as usize].plunging = PlungingStatus::None;
            }
            if check_winner(state) {
                return;
            }
            if sdef.gain_energy {
                let ch = &mut state.players[actor as usize].characters[act_idx];
                if ch.is_alive() && ch.energy < ch.max_energy {
                    ch.energy += 1;
                }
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
                    was_charged: false,
                    was_plunging: state.players[actor as usize].plunging
                        == PlungingStatus::Consumed,
                    pre_combat_len,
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
                    was_charged: false,
                    was_plunging: state.players[actor as usize].plunging
                        == PlungingStatus::Consumed,
                    pre_combat_len,
                    skill_idx: sidx,
                },
            );
            enter_action_turn(reg, state, next_after);
            return;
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
            // Calligraphy Tavern (321029): on declareEnd, each copy (usage 3) triggers 1 random
            // Simulanka summon (301028..=301031) End Phase skill
            let mut ct_i = 0usize;
            while ct_i < state.players[who as usize].supports.len() {
                let is_ct = {
                    let sp = state.players[who as usize].supports.as_slice()[ct_i];
                    reg.cards[sp.def_idx as usize].official_id == 321029 && sp.usage > 0
                };
                if !is_ct {
                    ct_i += 1;
                    continue;
                }
                let mut sim_idxs = [0usize; MAX_SUMMONS];
                let mut sim_cnt = 0usize;
                for (si, sm) in state.players[who as usize].summons.iter().enumerate() {
                    if matches!(
                        reg.summons[sm.def_idx as usize].official_id,
                        301028..=301031
                    ) {
                        sim_idxs[sim_cnt] = si;
                        sim_cnt += 1;
                    }
                }
                if sim_cnt == 0 {
                    ct_i += 1;
                    continue;
                }
                let mut rem_ct = false;
                if let Some(sp_mut) = state.players[who as usize].supports.get_mut(ct_i) {
                    sp_mut.usage = sp_mut.usage.saturating_sub(1);
                    if sp_mut.usage == 0 {
                        rem_ct = true;
                    }
                }
                if rem_ct {
                    state.players[who as usize].supports.remove(ct_i);
                    recompute_listen_mask(reg, &mut state.players[who as usize]);
                } else {
                    ct_i += 1;
                }
                let pick = sim_idxs[state.rng.next_bound(sim_cnt)];
                trigger_single_summon_end_phase(reg, state, who, pick);
            }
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
            // Pankration! (303223): once declareEnd (listenTo all) -> non-declaring player draws 2 cards
            for owner in [who, who ^ 1] {
                if let Some(pk_pos) = state.players[owner as usize]
                    .combat_statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 303223)
                {
                    state.players[owner as usize].combat_statuses.remove(pk_pos);
                    recompute_listen_mask(reg, &mut state.players[owner as usize]);
                    let drawer = if state.players[owner as usize].declared_end {
                        owner ^ 1
                    } else {
                        owner
                    };
                    draw_cards_with_triggers(reg, state, drawer, 2);
                }
            }
            // Millennial Pearl Seahorse FontemerPearl (124032): on declareEnd when active -> draw 1 card
            {
                let act_i = state.players[who as usize].active_idx as usize;
                let has_pearl = state.players[who as usize].characters[act_i].is_alive()
                    && state.players[who as usize].characters[act_i]
                        .statuses
                        .iter()
                        .any(|st| reg.statuses[st.def_idx as usize].official_id == 124032);
                if has_pearl {
                    draw_cards_with_triggers(reg, state, who, 1);
                }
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
                        if reg.statuses[st.def_idx as usize].official_id == 124032 {
                            si += 1;
                            continue;
                        }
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
                // Combat statuses with `on declareEnd` (e.g. DurinBlack DenialOfDarkness 113172)
                let mut ci = 0;
                while ci < state.players[who as usize].combat_statuses.len() {
                    let st = state.players[who as usize].combat_statuses.as_slice()[ci];
                    if reg.statuses[st.def_idx as usize].official_id == 113123
                        && state.players[who as usize].hands.len() > 1
                    {
                        ci += 1;
                        continue;
                    }
                    let mut fired: Option<&'static [EffectOp]> = None;
                    let mut remove = false;
                    for tr in reg.statuses[st.def_idx as usize].triggers {
                        if let TriggerKind::DeclareEndOps { ops, .. } = *tr {
                            if let Some(st_mut) =
                                state.players[who as usize].combat_statuses.get_mut(ci)
                            {
                                st_mut.usage = st_mut.usage.saturating_sub(1);
                                if st_mut.usage == 0 {
                                    remove = true;
                                }
                            }
                            fired = Some(ops);
                            break;
                        }
                    }
                    if remove {
                        state.players[who as usize].combat_statuses.remove(ci);
                        recompute_listen_mask(reg, &mut state.players[who as usize]);
                    }
                    if let Some(ops) = fired {
                        execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                    }
                    if !remove {
                        ci += 1;
                    }
                }
            }
            // Hydro Tulpa FlowConvergence (222061) `on declareEnd`: if HP >= 3 and summons < 4 ->
            // take 2 Piercing dmg and summon first absent HalfTulpa01..04 (122061..=122064)
            for c_idx in 0..MAX_CHARS {
                let fire_fc = {
                    let p = &state.players[who as usize];
                    let ch = &p.characters[c_idx];
                    ch.is_alive()
                        && ch.hp >= 3
                        && ch.talent_idx != INVALID_DEF
                        && reg.cards[ch.talent_idx as usize].official_id == 222061
                        && p.summons.len() < MAX_SUMMONS
                };
                if fire_fc {
                    apply_damage(
                        reg,
                        state,
                        who,
                        who,
                        c_idx,
                        DamageType::Piercing,
                        2,
                        SkillType::Passive,
                    );
                    let chosen_id = [122061u32, 122062, 122063, 122064]
                        .into_iter()
                        .find(|&id| {
                            !state.players[who as usize]
                                .summons
                                .iter()
                                .any(|sm| reg.summons[sm.def_idx as usize].official_id == id)
                        })
                        .unwrap_or(122064);
                    if let Some(sidx) = reg.find_summon_idx(chosen_id) {
                        add_summon(reg, &mut state.players[who as usize], sidx);
                    }
                    break;
                }
            }
            // Experimental Field Generator GravityField (226051) `on declareEnd` (`listenTo all`):
            // switch the declaring player to their next alive character
            let has_gravity_field = [who, who ^ 1].into_iter().any(|side| {
                state.players[side as usize].characters.iter().any(|ch| {
                    ch.is_alive()
                        && ch.talent_idx != INVALID_DEF
                        && reg.cards[ch.talent_idx as usize].official_id == 226051
                })
            });
            if has_gravity_field {
                let prev = state.players[who as usize].active_idx as usize;
                if let Some(next) = state.players[who as usize].next_alive_idx(prev as u8) {
                    let p = &mut state.players[who as usize];
                    p.active_idx = next;
                    on_char_become_active(reg, p, next as usize);
                    fire_on_switch_active_hooks(reg, state, who, prev, next as usize);
                }
            }
            // Yae Miko SesshouSakura (114081) `on declareEnd`: if usage >= 4, deal atk Electro & consume 1 usage
            if let Some(spos) = state.players[who as usize].summons.iter().position(|sm| {
                reg.summons[sm.def_idx as usize].official_id == 114081 && sm.usage >= 4
            }) {
                let atk = if state.players[who as usize].summons.as_slice()[spos].round_used == 2 {
                    2
                } else {
                    1
                };
                if let Some(sm_mut) = state.players[who as usize].summons.get_mut(spos) {
                    sm_mut.usage = sm_mut.usage.saturating_sub(1);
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
                    atk,
                    SkillType::Passive,
                );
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
                        let tuned_cost =
                            (i16::from(reg.cards[tuned_card.def_idx as usize].cost.total_dice())
                                + i16::from(tuned_card.cost_delta))
                            .max(0) as u8;
                        on_discard_or_tune_card(reg, p, tuned_cost);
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
            let can_switch = (target_idx as usize) < MAX_CHARS
                && target_idx != state.players[who as usize].active_idx
                && state.players[who as usize].characters[target_idx as usize].is_alive();
            if can_switch {
                let (p, opp_p) = if who == 0 {
                    let (a, b) = state.players.split_at_mut(1);
                    (&mut a[0], &mut b[0])
                } else {
                    let (a, b) = state.players.split_at_mut(1);
                    (&mut b[0], &mut a[0])
                };
                let (cost, fast) = consume_switch_modifiers(reg, p, opp_p, target_idx);
                let active_elem = reg.characters[p.active().def_idx as usize].element;
                let tmask = team_elem_mask(reg, p);
                if let Some(used) = p.dice.canonical_payment(cost, active_elem, tmask) {
                    let prev_active = p.active_idx as usize;
                    p.dice.subtract_pool(used);
                    // Beidou TidecallerSurfEmbrace (114051) & Candace HeronShield (112071): dispose when switching away from holder
                    if let Some(bpos) = p.characters[prev_active].statuses.iter().position(|st| {
                        matches!(
                            reg.statuses[st.def_idx as usize].official_id,
                            114051 | 112071
                        )
                    }) {
                        p.characters[prev_active].statuses.remove(bpos);
                        recompute_listen_mask(reg, p);
                    }
                    p.active_idx = target_idx;
                    p.plunging = PlungingStatus::Eligible;
                    on_char_become_active(reg, p, target_idx as usize);
                    // Kachina TurboTwirly (116102): on switch away from holder with Nightsoul > 0 -> consume 1 Nightsoul & summon 116103
                    let prev_tech = p.characters[prev_active].technique_idx;
                    if prev_tech != INVALID_DEF
                        && reg.cards[prev_tech as usize].official_id == 116102
                    {
                        let mut consumed = false;
                        let mut depleted_pos: Option<usize> = None;
                        for (si, st) in p.characters[prev_active].statuses.iter_mut().enumerate() {
                            if reg.statuses[st.def_idx as usize].is_nightsoul && st.counter > 0 {
                                st.counter -= 1;
                                consumed = true;
                                if st.counter == 0 {
                                    depleted_pos = Some(si);
                                }
                                break;
                            }
                        }
                        if let Some(si) = depleted_pos {
                            p.characters[prev_active].statuses.remove(si);
                            p.characters[prev_active].technique_idx = INVALID_DEF;
                            recompute_listen_mask(reg, p);
                        }
                        if consumed && let Some(sm_idx) = reg.find_summon_idx(116103) {
                            add_summon(reg, p, sm_idx);
                        }
                    }
                    let char_def_idx = p.characters[target_idx as usize].def_idx;
                    let spent = used.total();
                    ends_turn = !fast;
                    state.push_history(who, history_kind::SWITCH_ACTIVE, spent, char_def_idx);
                    // Qucusaurus Target (301302): switching into a character with Target grants opponent EfficientSwitch + AgileSwitch
                    if let Some(tpos) = state.players[who as usize].characters[target_idx as usize]
                        .statuses
                        .iter()
                        .position(|st| reg.statuses[st.def_idx as usize].official_id == 301302)
                    {
                        state.players[who as usize].characters[target_idx as usize]
                            .statuses
                            .remove(tpos);
                        let opp_p = &mut state.players[(who ^ 1) as usize];
                        for sid in [169u32, 170u32] {
                            if let Some(sidx) = reg.find_status_idx(sid) {
                                add_combat_status(reg, opp_p, sidx);
                            }
                        }
                    }
                    // Xilonen talent (216111): on switchActive to char with NightsoulsBlessing (2/round) -> +1 Nightsoul
                    {
                        let p = &mut state.players[who as usize];
                        let has_xil_talent = p.characters.iter().position(|ch| {
                            ch.is_alive()
                                && ch.talent_idx != INVALID_DEF
                                && reg.cards[ch.talent_idx as usize].official_id == 216111
                                && ch.talent_round_used < 2
                        });
                        if let Some(x_idx) = has_xil_talent {
                            let mut citlali_hit_two = false;
                            let mut gained = false;
                            let is_citlali = reg.characters
                                [p.characters[target_idx as usize].def_idx as usize]
                                .official_id
                                == 1114;
                            for st in p.characters[target_idx as usize].statuses.iter_mut() {
                                if reg.statuses[st.def_idx as usize].is_nightsoul {
                                    st.counter = (st.counter + 1).min(2);
                                    if is_citlali && st.counter == 2 {
                                        citlali_hit_two = true;
                                    }
                                    gained = true;
                                    break;
                                }
                            }
                            if gained {
                                p.characters[x_idx].talent_round_used += 1;
                                if citlali_hit_two
                                    && (p.special_flags & special_flag::HAS_CITLALI_ITZPAPA) != 0
                                {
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
                        }
                    }
                    // Kinich talent NightRealmsGiftRepaidInFull (217091): on switchActive to Kinich
                    // when my.hands.len() <= opp.hands.len() && opp.hands.len() > 0 (1/round):
                    // steal opp max-cost hand card and opp draws 1
                    {
                        let opp = who ^ 1;
                        let t_ch = state.players[who as usize].characters[target_idx as usize];
                        if t_ch.talent_idx != INVALID_DEF
                            && reg.cards[t_ch.talent_idx as usize].official_id == 217091
                            && t_ch.talent_round_used == 0
                            && !state.players[opp as usize].hands.is_empty()
                            && state.players[who as usize].hands.len()
                                <= state.players[opp as usize].hands.len()
                        {
                            state.players[who as usize].characters[target_idx as usize]
                                .talent_round_used += 1;
                            execute_ops(
                                reg,
                                state,
                                who,
                                0,
                                &[EffectOp::StealOppHighestHand],
                                SkillType::Passive,
                            );
                            draw_cards_with_triggers(reg, state, opp, 1);
                        }
                    }
                    fire_on_switch_active_hooks(reg, state, who, prev_active, target_idx as usize);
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
                let mut cost = compute_card_cost_for_target(reg, p, hc, target_slot);
                // MementoLens (323006): -2 Omni (1/round, 2 total uses) when playing a weapon/artifact/place/ally
                // card whose definition was already played earlier by `who`.
                let memento_match = ((cdef.kind == CardKind::Equipment
                    && matches!(
                        cdef.equipment_slot,
                        EquipmentSlot::Weapon | EquipmentSlot::Artifact
                    ))
                    || (cdef.kind == CardKind::Support
                        && (cdef.is_place || cdef.official_id / 1000 == 322)))
                    && (0..state.history_len as usize).any(|i| {
                        state.history_newest(i).is_some_and(|e| {
                            e.who == who
                                && e.kind == history_kind::PLAY_CARD
                                && e.def_idx == hc.def_idx
                        })
                    });
                let memento_pos = if memento_match {
                    state.players[who as usize].supports.iter().position(|sp| {
                        reg.cards[sp.def_idx as usize].official_id == 323006 && sp.round_used == 0
                    })
                } else {
                    None
                };
                if memento_pos.is_some() {
                    cost = cost.reduce(2, false);
                }
                let p = &mut state.players[who as usize];
                let active_elem = reg.characters[p.active().def_idx as usize].element;
                let tmask = team_elem_mask(reg, p);
                if let Some(used) = p.dice.canonical_payment(cost, active_elem, tmask) {
                    let pre_dice_total = p.dice.total();
                    p.dice.subtract_pool(used);
                    if let Some(mpos) = memento_pos {
                        let mut rem_m = false;
                        if let Some(sp_mut) = p.supports.get_mut(mpos) {
                            sp_mut.round_used = 1;
                            sp_mut.usage = sp_mut.usage.saturating_sub(1);
                            if sp_mut.usage == 0 {
                                rem_m = true;
                            }
                        }
                        if rem_m {
                            p.supports.remove(mpos);
                            recompute_listen_mask(reg, p);
                        }
                    }
                    if cost.energy > 0 {
                        let act = p.active_mut();
                        act.energy = act.energy.saturating_sub(cost.energy);
                    }
                    if cost.legend > 0 {
                        p.legend_used = true;
                    }
                    consume_card_cost_modifiers(reg, p, hc, cdef, target_slot, pre_dice_total);
                    p.hands.remove(hand_idx as usize);
                    let spent = used.total();
                    ends_turn = !cdef.is_fast;

                    if cdef.is_food && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                        let t_i = (target_slot - 1) as usize;
                        // Gluttonous Yumkasaur Mountain King (2704) passive 27045: never becomes Satiated
                        if reg.characters[p.characters[t_i].def_idx as usize].official_id != 2704 {
                            p.characters[t_i].satiated = true;
                        }
                    }

                    match cdef.kind {
                        CardKind::Support => {
                            let mut disposed_support_id: Option<OfficialId> = None;
                            if p.supports.len() >= MAX_SUPPORTS {
                                let rem_i = if target_slot >= 1
                                    && (target_slot as usize) <= p.supports.len()
                                {
                                    (target_slot - 1) as usize
                                } else {
                                    0
                                };
                                let rem = p.supports.remove(rem_i);
                                disposed_support_id =
                                    Some(reg.cards[rem.def_idx as usize].official_id);
                            }
                            p.supports.push(SupportInst {
                                def_idx: hc.def_idx,
                                usage: cdef.initial_usage,
                                round_used: 0,
                                counter: if cdef.official_id == 321024 { 1 } else { 0 },
                            });
                            if cdef.official_id == 322033 {
                                // Lepine-Pauline (322033): roll 1 of 3 MedicalEquipmentInvestment plans (threshold 1/2/3)
                                let plan = (state.rng.next_bound(3) as u8) + 1;
                                let p = &mut state.players[who as usize];
                                if let Some(last) = p.supports.as_mut_slice().last_mut() {
                                    last.usage = plan;
                                    last.counter = 0;
                                }
                            } else if cdef.official_id == 321019 {
                                // Seirai Island (321019): duration 2, listens to BOTH players' heals
                                state.players[0].special_flags |= special_flag::HAS_SEIRAI_ISLAND;
                                state.players[1].special_flags |= special_flag::HAS_SEIRAI_ISLAND;
                            }
                            recompute_listen_mask(reg, &mut state.players[who as usize]);
                            // Trigger on-dispose of replaced support AFTER new support stages (e.g. Kuuvahki 321039 -> draw 2 + BattlePlan 172)
                            if disposed_support_id == Some(321039) {
                                draw_cards_with_triggers(reg, state, who, 2);
                                if let Some(bp_idx) = reg.find_status_idx(172) {
                                    let p = &mut state.players[who as usize];
                                    let act_i = p.active_idx as usize;
                                    add_char_status(reg, p, act_i, bp_idx);
                                }
                            }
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
                            let mut clc_steal_energy = false;
                            let ch = &mut p.characters[c_idx];
                            match cdef.equipment_slot {
                                EquipmentSlot::Weapon => {
                                    ch.weapon_idx = hc.def_idx;
                                    ch.weapon_round_used = 0;
                                }
                                EquipmentSlot::Artifact => {
                                    ch.artifact_idx = hc.def_idx;
                                    ch.artifact_round_used = 0;
                                    ch.artifact_match_used =
                                        if (hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0
                                            || cdef.is_token
                                        {
                                            0x80
                                        } else {
                                            0
                                        };
                                }
                                EquipmentSlot::Talent => {
                                    ch.talent_idx = hc.def_idx;
                                    ch.talent_round_used = 0;
                                    // Abyss Lector ChainLightningCascade (224061): on staged create 124065;
                                    // if ElectricRebirth (124061) already consumed, immediately -1 opp active energy.
                                    if cdef.official_id == 224061 {
                                        let has_er = ch.statuses.iter().any(|st| {
                                            reg.statuses[st.def_idx as usize].official_id == 124061
                                        });
                                        if let Some(cs_idx) = reg.find_status_idx(124065) {
                                            add_combat_status(reg, p, cs_idx);
                                        }
                                        if !has_er {
                                            clc_steal_energy = true;
                                        }
                                    }
                                }
                                EquipmentSlot::Technique => {
                                    let prev_tech = ch.technique_idx;
                                    ch.technique_idx = hc.def_idx;
                                    ch.technique_usage = cdef.initial_usage.max(2);
                                    if prev_tech != INVALID_DEF
                                        && matches!(
                                            reg.cards[prev_tech as usize].official_id,
                                            115112 | 116102 | 116112
                                        )
                                        && let Some(npos) = ch.statuses.iter().position(|st| {
                                            reg.statuses[st.def_idx as usize].is_nightsoul
                                        })
                                    {
                                        ch.statuses.remove(npos);
                                    }
                                }
                            }
                            recompute_listen_mask(reg, p);
                            if clc_steal_energy {
                                let opp_p = &mut state.players[(who ^ 1) as usize];
                                let oa = opp_p.active_idx as usize;
                                opp_p.characters[oa].energy =
                                    opp_p.characters[oa].energy.saturating_sub(1);
                            }
                            // Mavuika Flamestrider: Blazing Trail (113155): on play, trigger 1 random friendly summon's End Phase effect
                            if cdef.official_id == 113155
                                && !state.players[who as usize].summons.is_empty()
                            {
                                let slen = state.players[who as usize].summons.len();
                                let pick = state.rng.next_bound(slen);
                                let sm = state.players[who as usize].summons.as_slice()[pick];
                                if let TriggerKind::EndPhaseOps { ops } =
                                    reg.summons[sm.def_idx as usize].trigger
                                {
                                    let mut rem = false;
                                    if let Some(sm_mut) =
                                        state.players[who as usize].summons.get_mut(pick)
                                    {
                                        sm_mut.usage = sm_mut.usage.saturating_sub(1);
                                        if sm_mut.usage == 0 {
                                            rem = true;
                                        }
                                    }
                                    if rem {
                                        state.players[who as usize].summons.remove(pick);
                                        recompute_listen_mask(
                                            reg,
                                            &mut state.players[who as usize],
                                        );
                                    }
                                    execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                                }
                            }
                            // Klee SparkborneMagic (213062): attach ExplosiveSpark (113061 or 113062 if PoundingSurprise)
                            if cdef.official_id == 213062 {
                                let p = &mut state.players[who as usize];
                                if let Some(es_idx) = reg.find_status_idx(113061) {
                                    add_char_status(reg, p, c_idx, es_idx);
                                }
                            } else if cdef.official_id == 214022 {
                                // Razor SurgeOfLightning (214022): if no TheWolfWithin (114021), attach with duration 1
                                let p = &mut state.players[who as usize];
                                if !p.characters[c_idx].statuses.iter().any(|st| {
                                    reg.statuses[st.def_idx as usize].official_id == 114021
                                }) && let Some(ww_idx) = reg.find_status_idx(114021)
                                {
                                    add_char_status(reg, p, c_idx, ww_idx);
                                    for st in p.characters[c_idx].statuses.iter_mut() {
                                        if st.def_idx == ww_idx {
                                            st.duration = 1;
                                            break;
                                        }
                                    }
                                }
                            } else if cdef.official_id == 223021 {
                                // Abyss Lector EmbersRekindled (223021): ONLY attach AegisOfAbyssalFlame (123024) & dispose
                                // if FieryRebirth (123022) has already triggered (no longer present on character)
                                let p = &mut state.players[who as usize];
                                let rebirth_triggered =
                                    !p.characters[c_idx].statuses.iter().any(|st| {
                                        reg.statuses[st.def_idx as usize].official_id == 123022
                                    });
                                if rebirth_triggered {
                                    if let Some(af_idx) = reg.find_status_idx(123024) {
                                        add_char_status(reg, p, c_idx, af_idx);
                                    }
                                    p.characters[c_idx].talent_idx = INVALID_DEF;
                                    recompute_listen_mask(reg, p);
                                }
                            } else if cdef.official_id == 222031 {
                                // Abyss Herald SurgingUndercurrent (222031): if WateryRebirthStatus (122031) already
                                // triggered (absent), add CurseOfTheUndercurrent (122033) to opponent
                                let rebirth_triggered = !state.players[who as usize].characters
                                    [c_idx]
                                    .statuses
                                    .iter()
                                    .any(|st| {
                                        reg.statuses[st.def_idx as usize].official_id == 122031
                                    });
                                if rebirth_triggered
                                    && let Some(cu_idx) = reg.find_status_idx(122033)
                                {
                                    add_combat_status(
                                        reg,
                                        &mut state.players[(who ^ 1) as usize],
                                        cu_idx,
                                    );
                                }
                            } else if cdef.official_id == 217121 {
                                // Nefer VictoryFlowsFromTheTurningOfTides (217121): on staged reduce cost of all SeedsOfDeceit (117121) in hand
                                for h in state.players[who as usize].hands.iter_mut() {
                                    if reg.cards[h.def_idx as usize].official_id == 117121 {
                                        h.cost_delta = h.cost_delta.saturating_sub(1);
                                    }
                                }
                            } else if cdef.official_id == 213171 {
                                // Durin AdamahsRedemption (213171): use 13173 if DurinWhite (1317), else 13174 if DurinBlack (6606)
                                let ch_id = reg.characters[state.players[who as usize].characters
                                    [c_idx]
                                    .def_idx
                                    as usize]
                                    .official_id;
                                let sid = if ch_id == 6606 { 13174 } else { 13173 };
                                if let Some(sidx) = reg.find_skill_idx(sid) {
                                    execute_ops(
                                        reg,
                                        state,
                                        who,
                                        target_slot,
                                        &[EffectOp::TriggerSkill { skill_idx: sidx }],
                                        SkillType::Passive,
                                    );
                                }
                            }
                            if cdef.official_id == 227041 {
                                // Gluttonous Yumkasaur TheAlldevourer (227041):
                                // draw 1 for opp (WITHOUT triggering opp's HCI!), then steal opp's highest hand into my hand (triggering my PuffPops if notInitial!).
                                let opp_y = who ^ 1;
                                if let Some((def_idx, cost_delta, not_init)) =
                                    pop_pile_card(reg, &mut state.players[opp_y as usize])
                                    && state.players[opp_y as usize].hands.len() < MAX_HANDS
                                {
                                    state.players[opp_y as usize].hands.push(HandCard {
                                        def_idx,
                                        cost_delta,
                                        conductive: if not_init {
                                            NOT_IN_INITIAL_PILE_BIT
                                        } else {
                                            0
                                        },
                                    });
                                }
                                execute_ops(
                                    reg,
                                    state,
                                    who,
                                    0,
                                    &[EffectOp::StealOppHighestHand],
                                    SkillType::Passive,
                                );
                            } else if !cdef.play_ops.is_empty() {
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
                            if cdef.official_id == 330008 {
                                // Vicious Ancient Battle (330008): opp active loses 1 Energy
                                let opp = who ^ 1;
                                let oa = state.players[opp as usize].active_idx as usize;
                                state.players[opp as usize].characters[oa].energy =
                                    state.players[opp as usize].characters[oa]
                                        .energy
                                        .saturating_sub(1);
                            } else if cdef.official_id == 330014 {
                                // ReturnOfTheThreeMoons (330014): add MoonlitRadiance (300011) & TheReturn (300012, usage=2),
                                // discard up to 3 max-cost hands and save their def_idx in reverse original hand order
                                if let Some(mr_idx) = reg.find_status_idx(300011) {
                                    add_combat_status(
                                        reg,
                                        &mut state.players[who as usize],
                                        mr_idx,
                                    );
                                }
                                if let Some(tr_idx) = reg.find_status_idx(300012) {
                                    add_combat_status(
                                        reg,
                                        &mut state.players[who as usize],
                                        tr_idx,
                                    );
                                    for st in state.players[who as usize].combat_statuses.iter_mut()
                                    {
                                        if st.def_idx == tr_idx {
                                            st.usage = 2;
                                            break;
                                        }
                                    }
                                }
                                let mut orig_ids: [(usize, DefIdx); MAX_HANDS] =
                                    [(0, 0); MAX_HANDS];
                                let orig_len = state.players[who as usize].hands.len();
                                for (i, h) in state.players[who as usize].hands.iter().enumerate() {
                                    orig_ids[i] = (i, h.def_idx);
                                }
                                let mut active_map: [usize; MAX_HANDS] = [0; MAX_HANDS];
                                for (i, slot) in active_map.iter_mut().enumerate().take(orig_len) {
                                    *slot = i;
                                }
                                let mut map_len = orig_len;
                                let mut discarded: [(usize, DefIdx); 3] = [(0, 0); 3];
                                let mut disc_len = 0usize;
                                for _ in 0..3 {
                                    let p = &mut state.players[who as usize];
                                    if p.hands.is_empty() {
                                        break;
                                    }
                                    let mut best_i = 0usize;
                                    let mut best_c = i32::MIN;
                                    for (hi, h) in p.hands.iter().enumerate() {
                                        let c = i32::from(
                                            reg.cards[h.def_idx as usize].cost.total_dice(),
                                        ) + i32::from(h.cost_delta);
                                        if c > best_c {
                                            best_c = c;
                                            best_i = hi;
                                        }
                                    }
                                    let orig_pos = active_map[best_i];
                                    for k in best_i..map_len.saturating_sub(1) {
                                        active_map[k] = active_map[k + 1];
                                    }
                                    map_len = map_len.saturating_sub(1);
                                    let rem = p.hands.remove(best_i);
                                    discarded[disc_len] = (orig_pos, rem.def_idx);
                                    disc_len += 1;
                                    on_card_discarded(reg, state, who, rem);
                                }
                                discarded[..disc_len].sort_by_key(|a| std::cmp::Reverse(a.0));
                                let p = &mut state.players[who as usize];
                                p.the_return_cards = [0; 3];
                                for (slot, &(_, def_idx)) in
                                    discarded[..disc_len].iter().enumerate()
                                {
                                    p.the_return_cards[slot] = def_idx + 1;
                                }
                            } else if cdef.official_id == 333019 {
                                // Hot Spring O'Clock (333019): heal target by my.summons.len()
                                let t_idx =
                                    if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                                        (target_slot - 1) as usize
                                    } else {
                                        state.players[who as usize].active_idx as usize
                                    };
                                let p = &mut state.players[who as usize];
                                let amt = p.summons.len() as i8;
                                if amt > 0 {
                                    heal_char(reg, p, t_idx, amt);
                                }
                            } else if cdef.official_id == 333020 {
                                // Mystique Soup (333020): randomSubset(6 soups, 3), selectAndPlay candidates[0] on target
                                let mut pool = [333021u32, 333022, 333023, 333024, 333025, 333026];
                                for i in (3..6).rev() {
                                    let j = state.rng.next_bound(i + 1);
                                    pool.swap(i, j);
                                }
                                let t_idx =
                                    if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                                        (target_slot - 1) as usize
                                    } else {
                                        state.players[who as usize].active_idx as usize
                                    };
                                let p = &mut state.players[who as usize];
                                match pool[3] {
                                    333021 => heal_char(reg, p, t_idx, 2),
                                    333022 => {
                                        if let Some(sidx) = reg.find_status_idx(303317) {
                                            add_char_status(reg, p, t_idx, sidx);
                                        }
                                    }
                                    333023 => {
                                        if let Some(sidx) = reg.find_status_idx(303318) {
                                            add_char_status(reg, p, t_idx, sidx);
                                        }
                                    }
                                    333024 => {
                                        if let Some(sidx) = reg.find_status_idx(303319) {
                                            add_char_status(reg, p, t_idx, sidx);
                                        }
                                    }
                                    333025 => {
                                        if let Some(sidx) = reg.find_status_idx(303320) {
                                            add_char_status(reg, p, t_idx, sidx);
                                        }
                                    }
                                    333026 if p.characters[t_idx].is_alive() => {
                                        p.characters[t_idx].max_hp =
                                            p.characters[t_idx].max_hp.saturating_add(1).min(30);
                                        heal_char(reg, p, t_idx, 1);
                                    }
                                    _ => {}
                                }
                            } else if matches!(cdef.official_id, 332032..=332034) {
                                // CountdownToTheShow3/2/1 (332032..=332034): convert all dice to Omni & draw 4
                                // (next Countdown card is ONLY created `on selfDiscard`, NOT on play!).
                                let tot = state.players[who as usize].dice.total();
                                state.players[who as usize].dice = DicePool::empty();
                                state.players[who as usize].dice.add(DiceType::Omni, tot);
                                draw_cards_with_triggers(reg, state, who, 4);
                            } else if cdef.official_id == 332011 {
                                // BlessingOfTheDivineRelicsInstallation (332011): move equipped artifact from one ally
                                // to another; if destination already had an artifact, its disposal triggers TheBoarPrincess (303225).
                                let p = &mut state.players[who as usize];
                                let from_idx = if target_slot >= 1
                                    && (target_slot as usize) <= MAX_CHARS
                                    && p.characters[(target_slot - 1) as usize].artifact_idx
                                        != INVALID_DEF
                                {
                                    (target_slot - 1) as usize
                                } else {
                                    p.characters
                                        .iter()
                                        .position(|c| c.is_alive() && c.artifact_idx != INVALID_DEF)
                                        .unwrap_or(0)
                                };
                                let art_idx = p.characters[from_idx].artifact_idx;
                                if art_idx != INVALID_DEF {
                                    let act_i = p.active_idx as usize;
                                    let to_idx = if act_i != from_idx
                                        && p.characters[act_i].is_alive()
                                    {
                                        Some(act_i)
                                    } else {
                                        (0..MAX_CHARS)
                                            .find(|&c| c != from_idx && p.characters[c].is_alive())
                                    };
                                    if let Some(ti) = to_idx {
                                        let displaced =
                                            p.characters[ti].artifact_idx != INVALID_DEF;
                                        p.characters[from_idx].artifact_idx = INVALID_DEF;
                                        p.characters[from_idx].artifact_round_used = 0;
                                        p.characters[ti].artifact_idx = art_idx;
                                        p.characters[ti].artifact_round_used = 0;
                                        if displaced
                                            && let Some(bp_pos) =
                                                p.combat_statuses.iter().position(|st| {
                                                    reg.statuses[st.def_idx as usize].official_id
                                                        == 303225
                                                })
                                        {
                                            p.dice.add(DiceType::Omni, 1);
                                            let mut rem = false;
                                            if let Some(st_mut) = p.combat_statuses.get_mut(bp_pos)
                                            {
                                                st_mut.usage = st_mut.usage.saturating_sub(1);
                                                if st_mut.usage == 0 {
                                                    rem = true;
                                                }
                                            }
                                            if rem {
                                                p.combat_statuses.remove(bp_pos);
                                            }
                                        }
                                        recompute_listen_mask(reg, p);
                                    }
                                }
                            } else if cdef.official_id == 333009 {
                                // TeyvatFriedEgg (333009): revive defeated ally with 1 HP + ReviveOnCooldown (303307)
                                let t_idx =
                                    if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                                        (target_slot - 1) as usize
                                    } else {
                                        state.players[who as usize]
                                            .characters
                                            .iter()
                                            .position(|c| !c.is_alive())
                                            .unwrap_or(0)
                                    };
                                let p = &mut state.players[who as usize];
                                if !p.characters[t_idx].is_alive() {
                                    p.characters[t_idx].alive = true;
                                    p.characters[t_idx].hp = 1;
                                    p.characters[t_idx].satiated = true;
                                    // Tartaglia (1204): reviving restores RangedStance (112042)
                                    if reg.characters[p.characters[t_idx].def_idx as usize]
                                        .official_id
                                        == 1204
                                        && let Some(rs_idx) = reg.find_status_idx(112042)
                                    {
                                        add_char_status(reg, p, t_idx, rs_idx);
                                    }
                                    if let Some(cd_idx) = reg.find_status_idx(303307) {
                                        add_combat_status(reg, p, cd_idx);
                                    }
                                    recompute_listen_mask(reg, p);
                                }
                            } else if cdef.official_id == 332024 {
                                // Lyresong (332024): return target char's equipped artifact to hand (no attachments),
                                // then add LyresongInEffect2 (303224, -2 Omni) if first card played this round else 303232 (-1 Omni).
                                let t_idx = if target_slot >= 1
                                    && (target_slot as usize) <= MAX_CHARS
                                {
                                    (target_slot - 1) as usize
                                } else {
                                    state.players[who as usize]
                                        .characters
                                        .iter()
                                        .position(|c| c.is_alive() && c.artifact_idx != INVALID_DEF)
                                        .unwrap_or(0)
                                };
                                let first_card_this_round =
                                    !(0..state.history_len as usize).any(|i| {
                                        state.history_newest(i).is_some_and(|e| {
                                            e.who == who
                                                && e.round == state.round
                                                && e.kind == history_kind::PLAY_CARD
                                        })
                                    });
                                let p = &mut state.players[who as usize];
                                let art_idx = p.characters[t_idx].artifact_idx;
                                let was_not_initial =
                                    (p.characters[t_idx].artifact_match_used & 0x80) != 0;
                                if art_idx != INVALID_DEF {
                                    p.characters[t_idx].artifact_idx = INVALID_DEF;
                                    p.characters[t_idx].artifact_round_used = 0;
                                    p.characters[t_idx].artifact_match_used = 0;
                                    if p.hands.len() < MAX_HANDS {
                                        p.hands.push(HandCard {
                                            def_idx: art_idx,
                                            cost_delta: 0,
                                            conductive: if was_not_initial {
                                                NOT_IN_INITIAL_PILE_BIT
                                            } else {
                                                0
                                            },
                                        });
                                        if was_not_initial {
                                            trigger_puff_pops(reg, p);
                                        }
                                    }
                                    recompute_listen_mask(reg, p);
                                }
                                let eff_id = if first_card_this_round {
                                    303224
                                } else {
                                    303232
                                };
                                if let Some(sidx) = reg.find_status_idx(eff_id) {
                                    add_combat_status(reg, p, sidx);
                                }
                            } else if cdef.official_id == 332053 {
                                // BrokenSea (332053): dispose targeted friendly support (sets usage=0 -> NashaTown triggers 2 Physical!)
                                let sp_idx = if target_slot >= 1
                                    && (target_slot as usize)
                                        <= state.players[who as usize].supports.len()
                                {
                                    (target_slot - 1) as usize
                                } else {
                                    0
                                };
                                if sp_idx < state.players[who as usize].supports.len() {
                                    let disposed =
                                        state.players[who as usize].supports.remove(sp_idx);
                                    recompute_listen_mask(reg, &mut state.players[who as usize]);
                                    if reg.cards[disposed.def_idx as usize].official_id == 321038 {
                                        let opp = who ^ 1;
                                        let def_idx =
                                            state.players[opp as usize].active_idx as usize;
                                        apply_damage(
                                            reg,
                                            state,
                                            who,
                                            opp,
                                            def_idx,
                                            DamageType::Physical,
                                            2,
                                            SkillType::Passive,
                                        );
                                    }
                                }
                            } else if cdef.official_id == 332014 {
                                // Guardian's Oath (332014): dispose ALL summons on both sides
                                for side in [who, who ^ 1] {
                                    while let Some(sm) = state.players[side as usize].summons.pop()
                                    {
                                        let sm_id = reg.summons[sm.def_idx as usize].official_id;
                                        on_summon_disposed(reg, state, side, sm_id);
                                    }
                                    recompute_listen_mask(reg, &mut state.players[side as usize]);
                                }
                            } else if cdef.official_id == CARD_LIGHTNING_STILETTO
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
                                let has_tp = state.players[who as usize].characters[act_idx]
                                    .talent_idx
                                    != INVALID_DEF
                                    && reg.cards[state.players[who as usize].characters[act_idx]
                                        .talent_idx
                                        as usize]
                                        .official_id
                                        == 214031;
                                let inf_idx = if has_tp {
                                    reg.find_status_idx(114034)
                                        .unwrap_or(reg.electro_infusion_idx)
                                } else {
                                    reg.electro_infusion_idx
                                };
                                add_char_status(
                                    reg,
                                    &mut state.players[who as usize],
                                    act_idx,
                                    inf_idx,
                                );
                                state.pending_post_skill = Some(PendingPostSkill {
                                    caster: who,
                                    caster_char_idx: act_idx as u8,
                                    skill_type: SkillType::Elemental,
                                    gain_energy: true,
                                    was_charged: false,
                                    was_plunging: false,
                                    pre_combat_len: (((state.players[who as usize].characters
                                        [act_idx]
                                        .statuses
                                        .len()
                                        & 0x0F)
                                        << 4)
                                        | (pre_combat_len & 0x0F))
                                        as u8,
                                    skill_idx: INVALID_DEF,
                                });
                            } else if cdef.official_id == 333027 {
                                // Sing Your Heart Out (333027): team-wide food satiates all alive allies (except 2704)
                                let p = &mut state.players[who as usize];
                                for c in 0..MAX_CHARS {
                                    if p.characters[c].is_alive()
                                        && reg.characters[p.characters[c].def_idx as usize]
                                            .official_id
                                            != 2704
                                    {
                                        p.characters[c].satiated = true;
                                    }
                                }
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
                            } else if matches!(cdef.official_id, 111154 | 111155) {
                                // WaveKissedSands (111154) & VerdantGift (111155): team-wide combat food
                                let sid = if cdef.official_id == 111154 {
                                    111157
                                } else {
                                    111158
                                };
                                let p = &mut state.players[who as usize];
                                for c in 0..MAX_CHARS {
                                    if p.characters[c].is_alive() {
                                        p.characters[c].satiated = true;
                                        if let Some(sidx) = reg.find_status_idx(sid) {
                                            add_char_status(reg, p, c, sidx);
                                        }
                                    }
                                }
                            } else if cdef.official_id == 111163 {
                                // Skirk VoidRift (111163): discard 1 random cost-3 hand card, Skirk +2 serpentsSubtlety,
                                // trigger ShiningShadowhuntShell* selfDiscard & Skirk talent FarToFall (211161)
                                let mut cands = [0usize; MAX_HANDS];
                                let mut n_cands = 0usize;
                                for (i, h) in state.players[who as usize].hands.iter().enumerate() {
                                    let eff = (i32::from(
                                        reg.cards[h.def_idx as usize].cost.total_dice(),
                                    ) + i32::from(h.cost_delta))
                                    .max(0);
                                    if eff == 3 {
                                        cands[n_cands] = i;
                                        n_cands += 1;
                                    }
                                }
                                let mut discarded_shell_dt: Option<DamageType> = None;
                                if n_cands > 0 {
                                    let pick = cands[state.rng.next_bound(n_cands)];
                                    let p = &mut state.players[who as usize];
                                    let rem = p.hands.remove(pick);
                                    let rem_id = reg.cards[rem.def_idx as usize].official_id;
                                    let rem_cost = (i16::from(
                                        reg.cards[rem.def_idx as usize].cost.total_dice(),
                                    ) + i16::from(rem.cost_delta))
                                    .max(0)
                                        as u8;
                                    on_discard_or_tune_card(reg, p, rem_cost);
                                    discarded_shell_dt = match rem_id {
                                        115113 => Some(DamageType::Anemo),
                                        115114 => Some(DamageType::Pyro),
                                        115115 => Some(DamageType::Hydro),
                                        115116 => Some(DamageType::Electro),
                                        115117 => Some(DamageType::Cryo),
                                        _ => None,
                                    };
                                    if discarded_shell_dt.is_some()
                                        && p.pile.len() < MAX_PILE
                                        && let Some(sh_idx) = reg.find_card_idx(115113)
                                    {
                                        p.pile.push(sh_idx);
                                    }
                                    for ch in &mut p.characters {
                                        if ch.is_alive()
                                            && matches!(
                                                reg.characters[ch.def_idx as usize].official_id,
                                                1116 | 6605
                                            )
                                        {
                                            ch.special_energy = (ch.special_energy + 2).min(7);
                                            break;
                                        }
                                    }
                                }
                                let opp = who ^ 1;
                                if let Some(dt) = discarded_shell_dt {
                                    let def_idx = state.players[opp as usize].active_idx as usize;
                                    apply_damage(
                                        reg,
                                        state,
                                        who,
                                        opp,
                                        def_idx,
                                        dt,
                                        1,
                                        SkillType::Passive,
                                    );
                                }
                                // FarToFall (211161): on playCard(VoidRift), 1/round deal 1 Cryo dmg
                                let mut fire_ftf = false;
                                for ch in &mut state.players[who as usize].characters {
                                    if ch.is_alive()
                                        && ch.talent_idx != INVALID_DEF
                                        && reg.cards[ch.talent_idx as usize].official_id == 211161
                                        && ch.talent_round_used == 0
                                    {
                                        ch.talent_round_used += 1;
                                        fire_ftf = true;
                                        break;
                                    }
                                }
                                if fire_ftf {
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
                            } else if cdef.official_id == 121051 {
                                // Wayward Hermetic Spiritspeaker RadiantHues (121051): 2 Shield + conditional bonuses from 221052..=221057
                                let mut shield_val: u8 = 2;
                                let mut cryo_dmg: i8 = 0;
                                let mut echo_dmg: u8 = 0;
                                let mut draw_cnt: usize = 0;
                                let mut battle_plan_cnt: u8 = 0;
                                let mut cost_red_cnt: u8 = 0;
                                for st in state.players[who as usize].combat_statuses.iter() {
                                    match reg.statuses[st.def_idx as usize].official_id {
                                        221055 => shield_val = shield_val.saturating_add(st.usage),
                                        221052 => {
                                            cryo_dmg = cryo_dmg.saturating_add(st.usage as i8)
                                        }
                                        221053 => echo_dmg = st.usage,
                                        221054 => draw_cnt += st.usage as usize,
                                        221056 => battle_plan_cnt = st.usage,
                                        221057 => cost_red_cnt = st.usage,
                                        _ => {}
                                    }
                                }
                                execute_ops(
                                    reg,
                                    state,
                                    who,
                                    0,
                                    &[EffectOp::GainShield {
                                        value: shield_val as i8,
                                    }],
                                    SkillType::Passive,
                                );
                                if cryo_dmg > 0 {
                                    let opp = who ^ 1;
                                    let def_idx = state.players[opp as usize].active_idx as usize;
                                    apply_damage(
                                        reg,
                                        state,
                                        who,
                                        opp,
                                        def_idx,
                                        DamageType::Cryo,
                                        cryo_dmg,
                                        SkillType::Passive,
                                    );
                                }
                                if echo_dmg > 0
                                    && let Some(sm_idx) = reg.find_summon_idx(121052)
                                {
                                    add_summon(reg, &mut state.players[who as usize], sm_idx);
                                    for sm in state.players[who as usize].summons.iter_mut() {
                                        if sm.def_idx == sm_idx {
                                            sm.round_used = echo_dmg;
                                        }
                                    }
                                    on_summon_entered(reg, state, who);
                                }
                                if draw_cnt > 0 {
                                    draw_cards_with_triggers(reg, state, who, draw_cnt);
                                }
                                if battle_plan_cnt > 0
                                    && let Some(bp_idx) = reg.find_status_idx(172)
                                {
                                    let a = state.players[who as usize].active_idx as usize;
                                    for _ in 0..battle_plan_cnt {
                                        add_char_status(
                                            reg,
                                            &mut state.players[who as usize],
                                            a,
                                            bp_idx,
                                        );
                                    }
                                }
                                if cost_red_cnt > 0 && !state.players[who as usize].hands.is_empty()
                                {
                                    let p = &mut state.players[who as usize];
                                    let mut best_i = 0usize;
                                    let mut best_c = i32::MIN;
                                    for (hi, h) in p.hands.iter().enumerate() {
                                        let eff = (i32::from(
                                            reg.cards[h.def_idx as usize].cost.total_dice(),
                                        ) + i32::from(h.cost_delta))
                                        .max(0);
                                        if eff > best_c {
                                            best_c = eff;
                                            best_i = hi;
                                        }
                                    }
                                    if let Some(hc) = p.hands.get_mut(best_i) {
                                        hc.cost_delta =
                                            hc.cost_delta.saturating_sub(cost_red_cnt as i8);
                                    }
                                }
                            } else if matches!(cdef.official_id, 115161..=115165) {
                                // Jahoda PurrloinedTreasureFlask* (115161..=115165):
                                // deal 2 then 1 of element to oppActivePrioritized (active if alive, else next_alive_idx).
                                let flask_elem = match cdef.official_id {
                                    115162 => DamageType::Pyro,
                                    115163 => DamageType::Hydro,
                                    115164 => DamageType::Electro,
                                    115165 => DamageType::Cryo,
                                    _ => DamageType::Anemo,
                                };
                                let opp_f = who ^ 1;
                                for dmg_v in [2i8, 1i8] {
                                    if check_winner(state) {
                                        break;
                                    }
                                    let opp_p = &state.players[opp_f as usize];
                                    let tgt = if opp_p.active().is_alive() {
                                        opp_p.active_idx as usize
                                    } else if let Some(nx) = opp_p.next_alive_idx(opp_p.active_idx)
                                    {
                                        nx as usize
                                    } else {
                                        break;
                                    };
                                    apply_damage(
                                        reg,
                                        state,
                                        who,
                                        opp_f,
                                        tgt,
                                        flask_elem,
                                        dmg_v,
                                        SkillType::Passive,
                                    );
                                }
                            } else if cdef.official_id == 331804 {
                                // Nature and Wisdom (331804): draw 1 (deferring PuffPops until after switchCards!)
                                if let Some((def_idx, cost_delta, not_init)) =
                                    pop_pile_card(reg, &mut state.players[who as usize])
                                    && state.players[who as usize].hands.len() < MAX_HANDS
                                {
                                    state.players[who as usize].hands.push(HandCard {
                                        def_idx,
                                        cost_delta,
                                        conductive: if not_init {
                                            NOT_IN_INITIAL_PILE_BIT
                                        } else {
                                            0
                                        },
                                    });
                                    if not_init {
                                        state.skip_next_turn_mask |= 1u8 << (4 + who);
                                    }
                                }
                            } else if cdef.official_id == 116081 {
                                // Navia CrystalShrapnel (116081): deal 1 Physical & draw 1;
                                // in official EventBatch, drawn card enters hand BEFORE opp SeamlessShield's
                                // on-dispose Dendro counter-attack (which can make PortablePowerSaw discard it before HCI!).
                                let opp_c = who ^ 1;
                                let opp_has_seamless = state.players[opp_c as usize]
                                    .combat_statuses
                                    .iter()
                                    .any(|st| {
                                        reg.statuses[st.def_idx as usize].official_id == 117053
                                    });
                                if opp_has_seamless {
                                    let drawn =
                                        pop_pile_card(reg, &mut state.players[who as usize]).map(
                                            |(def_idx, cost_delta, not_init)| {
                                                let did = reg.cards[def_idx as usize].official_id;
                                                let p = &mut state.players[who as usize];
                                                let entered = if p.hands.len() < MAX_HANDS {
                                                    p.hands.push(HandCard {
                                                        def_idx,
                                                        cost_delta,
                                                        conductive: if not_init {
                                                            NOT_IN_INITIAL_PILE_BIT
                                                        } else {
                                                            0
                                                        },
                                                    });
                                                    true
                                                } else {
                                                    false
                                                };
                                                (did, entered, not_init)
                                            },
                                        );
                                    let def_idx = state.players[opp_c as usize].active_idx as usize;
                                    apply_damage(
                                        reg,
                                        state,
                                        who,
                                        opp_c,
                                        def_idx,
                                        DamageType::Physical,
                                        1,
                                        SkillType::Passive,
                                    );
                                    if let Some(item) = drawn {
                                        let _ = run_hci_for_drawn_cards(reg, state, who, &[item]);
                                    }
                                } else {
                                    let def_idx = state.players[opp_c as usize].active_idx as usize;
                                    apply_damage(
                                        reg,
                                        state,
                                        who,
                                        opp_c,
                                        def_idx,
                                        DamageType::Physical,
                                        1,
                                        SkillType::Passive,
                                    );
                                    draw_cards_with_triggers(reg, state, who, 1);
                                }
                            } else if cdef.official_id == 127021 {
                                // Guardian of Apep's Oasis AwakenMyKindred (127021): summon first missing of 127022..=127025
                                let target_sm = [127022u32, 127023, 127024, 127025]
                                    .into_iter()
                                    .find(|&sid| {
                                        !state.players[who as usize].summons.iter().any(|sm| {
                                            reg.summons[sm.def_idx as usize].official_id == sid
                                        })
                                    })
                                    .unwrap_or(127025);
                                if let Some(sm_idx) = reg.find_summon_idx(target_sm) {
                                    add_summon(reg, &mut state.players[who as usize], sm_idx);
                                    on_summon_entered(reg, state, who);
                                }
                            } else {
                                let eff_slot = if cdef.target_kind == CardTargetKind::OppAliveChar {
                                    target_slot | 0x40
                                } else {
                                    target_slot
                                };
                                execute_ops(
                                    reg,
                                    state,
                                    who,
                                    eff_slot,
                                    cdef.play_ops,
                                    SkillType::Passive,
                                );
                            }
                        }
                    }
                    state.push_history(who, history_kind::PLAY_CARD, spent, hc.def_idx);
                    // Kusava (323008): on playCard -> mark cardPlayed = 1 so skill discount doesn't apply this round
                    for sp in state.players[who as usize].supports.iter_mut() {
                        if reg.cards[sp.def_idx as usize].official_id == 323008 {
                            sp.round_used = 1;
                        }
                    }
                    // Nefer VictoryFlowsFromTheTurningOfTides (217121): on staged reduce cost of SeedsOfDeceit (117121) in hand
                    if cdef.official_id == 217121 {
                        for h in state.players[who as usize].hands.iter_mut() {
                            if reg.cards[h.def_idx as usize].official_id == 117121 {
                                h.cost_delta = h.cost_delta.saturating_sub(1);
                            }
                        }
                    }
                    // Consecrated Horned Crocodile passive 22074 & talents 222071 (DeathlyOverflow) / 224051 (FatalFulmination):
                    // on playing BonecrunchersEnergyBlock (124051)
                    if cdef.official_id == 124051 {
                        if state.players[who as usize].characters.iter().any(|ch| {
                            ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 2207
                        }) {
                            execute_ops(
                                reg,
                                state,
                                who,
                                0,
                                &[EffectOp::HealMostInjured { value: 1 }],
                                SkillType::Passive,
                            );
                        }
                        if state.players[who as usize].characters.iter().any(|ch| {
                            ch.is_alive()
                                && ch.talent_idx != INVALID_DEF
                                && reg.cards[ch.talent_idx as usize].official_id == 222071
                        }) {
                            execute_ops(
                                reg,
                                state,
                                who,
                                0,
                                &[EffectOp::HealMostInjured { value: 1 }],
                                SkillType::Passive,
                            );
                        }
                        if state.players[who as usize].characters.iter().any(|ch| {
                            ch.is_alive()
                                && ch.talent_idx != INVALID_DEF
                                && reg.cards[ch.talent_idx as usize].official_id == 225031
                        }) && let Some(dc_idx) = reg.find_status_idx(125032)
                        {
                            add_combat_status(reg, &mut state.players[who as usize], dc_idx);
                        }
                        if state.players[who as usize].characters.iter().any(|ch| {
                            ch.is_alive()
                                && ch.talent_idx != INVALID_DEF
                                && reg.cards[ch.talent_idx as usize].official_id == 224051
                        }) {
                            draw_cards_with_triggers(reg, state, who, 1);
                            if let Some(beb_idx) = reg.find_card_idx(124051) {
                                let p = &mut state.players[who as usize];
                                if p.pile.len() < MAX_PILE {
                                    p.pile.push(beb_idx);
                                }
                            }
                        }
                        // Consecrated Fanged Beast WitheredReedsEclipseTheSun (227051): on playCard(124051) (1/round shared with discard) -> draw 1
                        if let Some(fb_c) =
                            state.players[who as usize]
                                .characters
                                .iter()
                                .position(|ch| {
                                    ch.is_alive()
                                        && ch.talent_idx != INVALID_DEF
                                        && reg.cards[ch.talent_idx as usize].official_id == 227051
                                        && ch.talent_round_used == 0
                                })
                        {
                            state.players[who as usize].characters[fb_c].talent_round_used = 1;
                            draw_cards_with_triggers(reg, state, who, 1);
                        }
                    }
                    // Wayward Hermetic Spiritspeaker FlowOfForms (221051): on playCard(RadiantHues 121051) (1/round) -> Shield 2
                    if cdef.official_id == 121051 {
                        let fire_ff = {
                            let p = &mut state.players[who as usize];
                            if let Some(c_pos) = p.characters.iter().position(|ch| {
                                ch.is_alive()
                                    && ch.talent_idx != INVALID_DEF
                                    && reg.cards[ch.talent_idx as usize].official_id == 221051
                                    && ch.talent_round_used == 0
                            }) {
                                p.characters[c_pos].talent_round_used = 1;
                                true
                            } else {
                                false
                            }
                        };
                        if fire_ff {
                            execute_ops(
                                reg,
                                state,
                                who,
                                0,
                                &[EffectOp::GainShield { value: 2 }],
                                SkillType::Passive,
                            );
                        }
                    }
                    // ScionsOfTheCanopy (321024): on playCard not in initial pile with originalPlayCost >= point -> +1 random elem die, point += 1
                    let orig_play_cost =
                        (i16::from(cdef.cost.total_dice()) + i16::from(hc.cost_delta)).max(0) as u8;
                    if (hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0 || cdef.is_token {
                        let mut scion_fires = 0usize;
                        for sp in state.players[who as usize].supports.iter_mut() {
                            if reg.cards[sp.def_idx as usize].official_id == 321024 {
                                let pt = sp.counter.max(1);
                                if orig_play_cost >= pt {
                                    sp.counter = pt.saturating_add(1);
                                    scion_fires += 1;
                                }
                            }
                        }
                        for _ in 0..scion_fires {
                            let elem = DiceType::ALL_ELEMENTS[state.rng.next_bound(7)];
                            state.players[who as usize].dice.add(elem, 1);
                        }
                    }
                    // ThePowerOfResearchInEffect (303248): on playCard with originalPlayCost >= 3 (incl. attachments) -> +1 random elem die
                    if orig_play_cost >= 3 && cdef.official_id != 332064 {
                        let mut por_fires = 0usize;
                        let mut ci = 0;
                        while ci < state.players[who as usize].combat_statuses.len() {
                            let st = state.players[who as usize].combat_statuses.as_slice()[ci];
                            if reg.statuses[st.def_idx as usize].official_id == 303248 {
                                por_fires += 1;
                                let mut rem = false;
                                if let Some(st_mut) =
                                    state.players[who as usize].combat_statuses.get_mut(ci)
                                {
                                    st_mut.usage = st_mut.usage.saturating_sub(1);
                                    if st_mut.usage == 0 {
                                        rem = true;
                                    }
                                }
                                if rem {
                                    state.players[who as usize].combat_statuses.remove(ci);
                                    recompute_listen_mask(reg, &mut state.players[who as usize]);
                                    continue;
                                }
                            }
                            ci += 1;
                        }
                        for _ in 0..por_fires {
                            let elem = DiceType::ALL_ELEMENTS[state.rng.next_bound(7)];
                            state.players[who as usize].dice.add(elem, 1);
                        }
                    }
                    // Lord of Eroded Primal Fire UndyingFury (223051): when opp plays card not in initial pile (1/round),
                    // gain 1 energy & attach UndyingFuryInEffect (223052)
                    if (hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0 || cdef.is_token {
                        let opp = who ^ 1;
                        let opp_p = &mut state.players[opp as usize];
                        if let Some(uf_c) = opp_p.characters.iter().position(|ch| {
                            ch.is_alive()
                                && ch.talent_idx != INVALID_DEF
                                && reg.cards[ch.talent_idx as usize].official_id == 223051
                                && ch.talent_round_used == 0
                        }) {
                            opp_p.characters[uf_c].talent_round_used += 1;
                            let max_e = opp_p.characters[uf_c].max_energy;
                            opp_p.characters[uf_c].energy =
                                (opp_p.characters[uf_c].energy + 1).min(max_e);
                            if let Some(uf_st) = reg.find_status_idx(223052) {
                                add_char_status(reg, opp_p, uf_c, uf_st);
                            }
                        }
                    }
                    // Gluttonous Yumkasaur Mountain King passive 27044: on playCard(food) (2/round) ->
                    // random([WellFedAndStrong(127041), WellFedAndSturdy(127042), +1 max HP])
                    // AND talent TheAlldevourer (227041): on playCard(!isInInitialPile) (1/round) -> same snippet!
                    let not_in_initial =
                        (hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0 || cdef.is_token;
                    if cdef.is_food {
                        let ymk_c = state.players[who as usize]
                            .characters
                            .iter()
                            .position(|ch| {
                                ch.is_alive()
                                    && reg.characters[ch.def_idx as usize].official_id == 2704
                                    && ch.elem_skill_used_round < 2
                            });
                        if let Some(yc) = ymk_c {
                            state.players[who as usize].characters[yc].elem_skill_used_round += 1;
                            let roll = state.rng.next_bound(3);
                            let p = &mut state.players[who as usize];
                            match roll {
                                0 => {
                                    if let Some(sidx) = reg.find_status_idx(127041) {
                                        add_char_status(reg, p, yc, sidx);
                                    }
                                }
                                1 => {
                                    if let Some(sidx) = reg.find_status_idx(127042) {
                                        add_char_status(reg, p, yc, sidx);
                                    }
                                }
                                _ => {
                                    p.characters[yc].max_hp =
                                        p.characters[yc].max_hp.saturating_add(1);
                                    p.characters[yc].hp = p.characters[yc].hp.saturating_add(1);
                                    trigger_on_damaged_or_healed_equip(reg, p, yc);
                                }
                            }
                        }
                    }
                    if not_in_initial {
                        let ymk_t = state.players[who as usize]
                            .characters
                            .iter()
                            .position(|ch| {
                                ch.is_alive()
                                    && ch.talent_idx != INVALID_DEF
                                    && reg.cards[ch.talent_idx as usize].official_id == 227041
                                    && ch.talent_round_used == 0
                            });
                        if let Some(yc) = ymk_t {
                            state.players[who as usize].characters[yc].talent_round_used = 1;
                            let roll = state.rng.next_bound(3);
                            let p = &mut state.players[who as usize];
                            match roll {
                                0 => {
                                    if let Some(sidx) = reg.find_status_idx(127041) {
                                        add_char_status(reg, p, yc, sidx);
                                    }
                                }
                                1 => {
                                    if let Some(sidx) = reg.find_status_idx(127042) {
                                        add_char_status(reg, p, yc, sidx);
                                    }
                                }
                                _ => {
                                    p.characters[yc].max_hp =
                                        p.characters[yc].max_hp.saturating_add(1);
                                    p.characters[yc].hp = p.characters[yc].hp.saturating_add(1);
                                    trigger_on_damaged_or_healed_equip(reg, p, yc);
                                }
                            }
                        }
                    }
                    // Kirara CatGrassCardamom (117073): after playing 2 action cards -> 1 Dendro to active (usage 2)
                    if let Some(cpos) = state.players[who as usize]
                        .combat_statuses
                        .iter()
                        .position(|st| reg.statuses[st.def_idx as usize].official_id == 117073)
                    {
                        let mut fire_cardamom = false;
                        let mut rem_cardamom = false;
                        if let Some(st_mut) =
                            state.players[who as usize].combat_statuses.get_mut(cpos)
                        {
                            st_mut.counter = st_mut.counter.saturating_add(1);
                            if st_mut.counter >= 2 {
                                st_mut.counter = 0;
                                fire_cardamom = true;
                                st_mut.usage = st_mut.usage.saturating_sub(1);
                                if st_mut.usage == 0 {
                                    rem_cardamom = true;
                                }
                            }
                        }
                        if rem_cardamom {
                            state.players[who as usize].combat_statuses.remove(cpos);
                            recompute_listen_mask(reg, &mut state.players[who as usize]);
                        }
                        if fire_cardamom {
                            let def_idx = state.players[who as usize].active_idx as usize;
                            apply_damage(
                                reg,
                                state,
                                who ^ 1,
                                who,
                                def_idx,
                                DamageType::Dendro,
                                1,
                                SkillType::Passive,
                            );
                        }
                    }
                    // Support `on playCard` hooks (Mamere 322021, Dunyarzad 322016, BloomBlessingAmrita 303061, ChefMao 322005)
                    if (state.players[who as usize].special_flags & special_flag::HAS_MAMERE) != 0 {
                        // Chef Mao (322005): on playCard(food): +1 random die (1/round) & draw 1 food (1/match)
                        if cdef.is_food {
                            let p = &mut state.players[who as usize];
                            for sp in p.supports.iter_mut() {
                                if reg.cards[sp.def_idx as usize].official_id == 322005 {
                                    if sp.round_used == 0 {
                                        sp.round_used += 1;
                                        let dt =
                                            DiceType::from_u8((state.rng.next_bound(7) as u8) + 1);
                                        p.dice.add(dt, 1);
                                    }
                                    if sp.counter == 0 {
                                        sp.counter = 1;
                                        if p.hands.len() < MAX_HANDS
                                            && let Some(pos) = p
                                                .pile
                                                .iter()
                                                .rposition(|&idx| reg.cards[idx as usize].is_food)
                                        {
                                            let fidx = p.pile.remove(pos);
                                            p.hands.push(HandCard {
                                                def_idx: fidx,
                                                cost_delta: 0,
                                                conductive: 0,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        // Mamere (322021): on playCard != 322021 with tag food/place/ally/item (1/round, usage 3) -> create random hand card
                        if cdef.official_id != 322021
                            && (cdef.is_food
                                || cdef.is_place
                                || (cdef.kind == CardKind::Support
                                    && matches!(cdef.official_id / 1000, 321..=323)))
                        {
                            let p = &mut state.players[who as usize];
                            while let Some(mpos) = p.supports.iter().position(|sp| {
                                reg.cards[sp.def_idx as usize].official_id == 322021
                                    && sp.round_used == 0
                            }) {
                                let mut remove = false;
                                if let Some(sp_mut) = p.supports.get_mut(mpos) {
                                    sp_mut.round_used += 1;
                                    if sp_mut.usage != 255 {
                                        sp_mut.usage = sp_mut.usage.saturating_sub(1);
                                        if sp_mut.usage == 0 {
                                            remove = true;
                                        }
                                    }
                                }
                                if remove {
                                    p.supports.remove(mpos);
                                    recompute_listen_mask(reg, p);
                                }
                                if p.hands.len() < MAX_HANDS
                                    && let Some(cidx) = reg.find_card_idx(333001)
                                {
                                    p.hands.push(HandCard {
                                        def_idx: cidx,
                                        cost_delta: 0,
                                        conductive: 0,
                                    });
                                }
                            }
                        }
                        // Dunyarzad (322016): on playing another ally card (1/match) -> draw 1 ally card
                        if cdef.official_id != 322016
                            && cdef.kind == CardKind::Support
                            && cdef.official_id / 1000 == 322
                        {
                            let p = &mut state.players[who as usize];
                            if let Some(dpos) = p.supports.iter().position(|sp| {
                                reg.cards[sp.def_idx as usize].official_id == 322016
                                    && sp.counter == 0
                            }) {
                                p.supports.get_mut(dpos).unwrap().counter = 1;
                                if p.hands.len() < MAX_HANDS
                                    && let Some(pos) = p.pile.iter().rposition(|&idx| {
                                        let cd = &reg.cards[idx as usize];
                                        cd.kind == CardKind::Support && cd.official_id / 1000 == 322
                                    })
                                {
                                    let cidx = p.pile.remove(pos);
                                    p.hands.push(HandCard {
                                        def_idx: cidx,
                                        cost_delta: 0,
                                        conductive: 0,
                                    });
                                }
                            }
                        }
                        // BloomBlessingAmrita (303061): after 2nd card played in round -> +2 maxHP & +2 HP to most injured ally
                        if cdef.official_id != 303061 {
                            let mut trigger_bloom_heal = false;
                            for sp in state.players[who as usize].supports.iter_mut() {
                                if reg.cards[sp.def_idx as usize].official_id == 303061 {
                                    sp.counter = sp.counter.saturating_add(1);
                                    if sp.counter == 2 {
                                        trigger_bloom_heal = true;
                                    }
                                }
                            }
                            if trigger_bloom_heal {
                                let p = &mut state.players[who as usize];
                                let act_i = p.active_idx as usize;
                                let mut best_c = None;
                                let mut best_missing = -1i8;
                                for off in 0..MAX_CHARS {
                                    let c = (act_i + off) % MAX_CHARS;
                                    let ch = &p.characters[c];
                                    if ch.is_alive() {
                                        let missing = ch.max_hp - ch.hp;
                                        if missing > best_missing {
                                            best_missing = missing;
                                            best_c = Some(c);
                                        }
                                    }
                                }
                                if let Some(c) = best_c {
                                    p.characters[c].max_hp =
                                        p.characters[c].max_hp.saturating_add(2);
                                    p.characters[c].hp = p.characters[c].hp.saturating_add(2);
                                    trigger_on_damaged_or_healed_equip(reg, p, c);
                                }
                            }
                        }
                    }
                    if cdef.official_id == 213151
                        && (state.players[who as usize].special_flags
                            & special_flag::HAS_CITLALI_ITZPAPA)
                            != 0
                    {
                        trigger_citlali_nightsoul_gain(reg, state, who);
                    }
                    // Fatui Electro Cicin Mage CrushingThunder (124044): on playing a card, playedCard += 1;
                    // at >= 3 and opp ElectroCicin (124041) usage < 3 -> ElectroCicin.usage += 1, playedCard = 0.
                    if let Some(ct_pos) = state.players[who as usize]
                        .combat_statuses
                        .iter()
                        .position(|st| reg.statuses[st.def_idx as usize].official_id == 124044)
                    {
                        let next_cnt = state.players[who as usize]
                            .combat_statuses
                            .get_mut(ct_pos)
                            .map(|st| {
                                st.counter = st.counter.saturating_add(1);
                                st.counter
                            })
                            .unwrap_or(0);
                        if next_cnt >= 3
                            && let Some(c_sm) = state.players[(who ^ 1) as usize]
                                .summons
                                .iter_mut()
                                .find(|sm| {
                                    reg.summons[sm.def_idx as usize].official_id == 124041
                                        && sm.usage < 3
                                })
                        {
                            c_sm.usage += 1;
                            if let Some(st) =
                                state.players[who as usize].combat_statuses.get_mut(ct_pos)
                            {
                                st.counter = 0;
                            }
                        }
                    }
                    // Scions of the Canopy (321024): handled above at line ~6184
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
                    let pre_dice_total = p.dice.total();
                    p.can_charged = pre_dice_total.is_multiple_of(2);
                    p.dice.subtract_pool(used);
                    if eff_cost.energy > 0 {
                        let act = p.active_mut();
                        if sdef.uses_special_energy {
                            act.special_energy = act.special_energy.saturating_sub(eff_cost.energy);
                        } else {
                            act.energy = act.energy.saturating_sub(eff_cost.energy);
                        }
                    }
                    if sdef.once_per_round || sdef.official_id == 14182 {
                        let act = p.active_mut();
                        act.elem_skill_used_round = act.elem_skill_used_round.saturating_add(1);
                    }
                    consume_skill_cost_modifiers(
                        reg,
                        p,
                        sdef.skill_type,
                        sdef.cost,
                        pre_dice_total,
                    );
                    if p.plunging == PlungingStatus::Eligible
                        && sdef.skill_type == SkillType::Normal
                    {
                        p.plunging = PlungingStatus::Consumed;
                    } else {
                        p.plunging = PlungingStatus::None;
                    }

                    let caster_char_idx = p.active_idx;
                    let was_charged = p.can_charged && sdef.skill_type == SkillType::Normal;
                    let pre_combat_len =
                        ((p.characters[caster_char_idx as usize].statuses.len() as u8) << 4)
                            | (p.combat_statuses.len() as u8 & 0x0F);
                    // Durin (13172): if already has EssentialTransmutation (113175), gain EfficientSwitch (169)
                    if sdef.official_id == 13172
                        && let Some(et_idx) = reg.find_status_idx(113175)
                        && let Some(et_pos) = p.characters[caster_char_idx as usize]
                            .statuses
                            .iter()
                            .position(|s| s.def_idx == et_idx)
                    {
                        p.characters[caster_char_idx as usize]
                            .statuses
                            .remove(et_pos);
                        if let Some(es_idx) = reg.find_status_idx(169) {
                            add_combat_status(reg, p, es_idx);
                        }
                    }
                    let opp_had_shield_before_skill =
                        has_any_shield_or_barrier(reg, &state.players[(who ^ 1) as usize]);
                    execute_skill_body(reg, state, who, 0, sdef);
                    // Black Serpent Knight: Rockbreaker Ax passive (26044): if opp had shield/barrier before skill -> attach MightOfStone (126041)
                    if opp_had_shield_before_skill
                        && let Some(mos_idx) = reg.find_status_idx(126041)
                    {
                        for c in 0..MAX_CHARS {
                            if state.players[who as usize].characters[c].is_alive()
                                && reg.characters
                                    [state.players[who as usize].characters[c].def_idx as usize]
                                    .official_id
                                    == 2604
                            {
                                add_char_status(reg, &mut state.players[who as usize], c, mos_idx);
                            }
                        }
                    }
                    let was_plunging =
                        state.players[who as usize].plunging == PlungingStatus::Consumed;
                    state.players[who as usize].plunging = PlungingStatus::None;
                    state.push_history(who, history_kind::USE_SKILL, used.total(), sidx);
                    state.pending_post_skill = Some(PendingPostSkill {
                        caster: who,
                        caster_char_idx,
                        skill_type: sdef.skill_type,
                        gain_energy: sdef.gain_energy,
                        was_charged,
                        was_plunging,
                        pre_combat_len,
                        skill_idx: sidx,
                    });
                }
            } else if state.players[who as usize].active().technique_idx != INVALID_DEF {
                execute_technique_skill(reg, state, who, &mut ends_turn);
            }
        }
        Action::SwitchHands(mask) => {
            // Mid-action switchCards (e.g. Nature and Wisdom 331804):
            // return selected cards to pile (preserving notInitial), redraw same count,
            // and fire PuffPops for both the deferred NatureAndWisdom draw and newly drawn cards.
            let nw_bit = 1u8 << (4 + who);
            let deferred_nw = (state.skip_next_turn_mask & nw_bit) != 0;
            state.skip_next_turn_mask &= !nw_bit;
            if deferred_nw {
                trigger_puff_pops_with_state(reg, state, who);
            }
            let mut returned = [(INVALID_DEF, false); MAX_HANDS];
            let mut rlen = 0usize;
            {
                let p = &mut state.players[who as usize];
                for i in (0..p.hands.len()).rev() {
                    if i < 8 && (mask & (1 << i)) != 0 {
                        let hc = p.hands.remove(i);
                        let ni = (hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0
                            || reg.cards[hc.def_idx as usize].is_token;
                        returned[rlen] = (hc.def_idx, ni);
                        rlen += 1;
                    }
                }
                for &(def_idx, ni) in &returned[..rlen] {
                    if p.pile.len() < MAX_PILE {
                        let idx = p.pile.len();
                        p.pile.push(def_idx);
                        if ni && idx < 16 {
                            p.pile_not_initial_mask |= 1u16 << idx;
                        }
                    }
                }
            }
            if rlen > 0 {
                draw_cards_with_triggers(reg, state, who, rlen);
            }
            ends_turn = false;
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
    // Emperor of Fire and Iron passive ImperialPanoply (23044): `on action` converts all friendly
    // shields other than ArmoredCrabCarapace (123041) into +2 ArmoredCrabCarapace each (plus +2 once/round
    // with MoltenMail 223041), triggering AegisOfAbyssalFlame (123024) `on selfDispose` if removed!
    run_emperor_imperial_panoply(reg, state, who);
    if check_winner(state) {
        return;
    }

    enter_action_turn(reg, state, next_turn);
}

fn finish_post_skill(reg: &Registry, state: &mut GameState, pending: PendingPostSkill) {
    // Pending Kaveh BurstScan (117082) continuation after `on selfDiscard` DefeatedSwitch
    if pending.skill_idx == INVALID_DEF && (pending.pre_combat_len & 0x80) != 0 {
        finish_burst_scan(
            reg,
            state,
            pending.caster,
            (pending.pre_combat_len & 0x7F) as i8,
        );
        return;
    }
    // Flush deferred Chevreuse VerticalForceCoordinationPassive (13134) OverchargedBall creation
    // so it happens after any DefeatedSwitch interruption caused during the skill's EventBatch.
    if (state.skip_next_turn_mask & 0x0C) != 0 {
        if let Some(ob_idx) = reg.find_card_idx(113131) {
            for side in 0..2u8 {
                let bit = 1u8 << (2 + side);
                if (state.skip_next_turn_mask & bit) != 0 {
                    state.skip_next_turn_mask &= !bit;
                    let att = &mut state.players[side as usize];
                    if att.hands.len() < MAX_HANDS {
                        att.hands.push(HandCard {
                            def_idx: ob_idx,
                            cost_delta: 0,
                            conductive: NOT_IN_INITIAL_PILE_BIT,
                        });
                        trigger_puff_pops(reg, att);
                    }
                }
            }
        } else {
            state.skip_next_turn_mask &= !0x0C;
        }
    }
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
    // Flins passive (14184): on 2nd+ AncientRiteArcaneLight (14182) this round with energy >= 2,
    // lose 2 energy and prepare ThunderousSymphonyStatus (114182)
    if skill_official_id == 14182 {
        let c_idx = pending.caster_char_idx as usize;
        let should_prep = {
            let ch = &mut state.players[pending.caster as usize].characters[c_idx];
            if ch.is_alive() && ch.elem_skill_used_round >= 2 && ch.energy >= 2 {
                ch.energy -= 2;
                true
            } else {
                false
            }
        };
        if should_prep && let Some(sidx) = reg.find_status_idx(114182) {
            add_char_status(
                reg,
                &mut state.players[pending.caster as usize],
                c_idx,
                sidx,
            );
        }
    }
    // Hydro Tulpa passive (22064) `on useSkill`:
    // - StormSurge (22062): gain +1 energy (after DefeatedSwitch), then trigger 1 random friendly summon's End Phase
    // - ThunderingTide (22063): trigger all friendly summons' End Phase
    if skill_official_id == 22062 {
        let c_idx = pending.caster_char_idx as usize;
        let ch = &mut state.players[pending.caster as usize].characters[c_idx];
        if ch.is_alive() && ch.energy < ch.max_energy {
            ch.energy += 1;
        }
        let slen = state.players[pending.caster as usize].summons.len();
        if slen > 0 {
            let pick = state.rng.next_bound(slen);
            trigger_single_summon_end_phase(reg, state, pending.caster, pick);
        }
    } else if skill_official_id == 22063 {
        let mut s_i = 0usize;
        let mut limit = state.players[pending.caster as usize].summons.len();
        while s_i < state.players[pending.caster as usize].summons.len() && s_i < limit {
            let before = state.players[pending.caster as usize].summons.len();
            trigger_single_summon_end_phase(reg, state, pending.caster, s_i);
            let after = state.players[pending.caster as usize].summons.len();
            if after < before {
                limit = limit.saturating_sub(1);
            } else {
                s_i += 1;
            }
        }
    }
    trigger_after_skill(
        reg,
        state,
        pending.caster,
        pending.caster_char_idx as usize,
        pending.skill_type,
        pending.was_charged,
        pending.was_plunging,
        pending.pre_combat_len as usize,
        skill_official_id,
    );
}

#[allow(clippy::too_many_arguments)]
fn trigger_after_skill(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    caster_char_idx: usize,
    skill_type: SkillType,
    was_charged: bool,
    was_plunging: bool,
    pre_combat_len: usize,
    skill_official_id: OfficialId,
) {
    // Razor Awakening (214021): after ClawAndThunder (14022), 1/round -> 1 Electro ally (active first) with energy < max gains +1 Energy
    if skill_official_id == 14022 {
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        if p.characters[caster_char_idx].is_alive()
            && p.characters[caster_char_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[caster_char_idx].talent_idx as usize].official_id == 214021
            && p.characters[caster_char_idx].talent_round_used == 0
        {
            p.characters[caster_char_idx].talent_round_used = 1;
            for off in 0..MAX_CHARS {
                let c = (act_i + off) % MAX_CHARS;
                let ch = &mut p.characters[c];
                if ch.is_alive()
                    && reg.characters[ch.def_idx as usize].element == DiceType::Electro
                    && ch.energy < ch.max_energy
                {
                    ch.energy += 1;
                    break;
                }
            }
        }
    }
    // Ornate Kabuto (312007) & Emblem of Severed Fate (312008): when another ally uses a Burst, holder gains +1 Energy
    if skill_type == SkillType::Burst {
        let p = &mut state.players[who as usize];
        for (c, ch) in p.characters.iter_mut().enumerate() {
            if c != caster_char_idx
                && ch.is_alive()
                && ch.artifact_idx != INVALID_DEF
                && matches!(
                    reg.cards[ch.artifact_idx as usize].official_id,
                    312007 | 312008
                )
            {
                ch.energy = (ch.energy + 1).min(ch.max_energy);
            }
        }
    }
    // Millennial Pearl Seahorse passive (24037): on SwirlingSchoolOfFish (24032) while holding
    // FontemerPearl (124032), usage += 1 (1/round).
    if skill_official_id == 24032 {
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        if p.characters[act_i].is_alive()
            && p.characters[act_i].elem_skill_used_round == 0
            && let Some(st) = p.characters[act_i]
                .statuses
                .iter_mut()
                .find(|s| reg.statuses[s.def_idx as usize].official_id == 124032)
        {
            p.characters[act_i].elem_skill_used_round = 1;
            st.usage = st.usage.saturating_add(1);
        }
    }
    // Fatui Cryo Cicin Mage CryoCicins (121011): on CicinIcicle (21011), usage += 1 (max 3),
    // or if already at 3 and CicinsColdGlare (221011) equipped, deal 2 Cryo dmg.
    if skill_official_id == 21011 {
        let mut deal_cold_glare = false;
        if let Some(sm) = state.players[who as usize]
            .summons
            .iter_mut()
            .find(|s| reg.summons[s.def_idx as usize].official_id == 121011)
        {
            if sm.usage < 3 {
                sm.usage += 1;
            } else if state.players[who as usize].characters.iter().any(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 221011
            }) {
                deal_cold_glare = true;
            }
        }
        if deal_cold_glare {
            let opp = who ^ 1;
            let def_idx = state.players[opp as usize].active_idx as usize;
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Cryo,
                2,
                SkillType::Passive,
            );
        }
    }
    // Experimental Field Generator LowGravityBackground (126051): on any skill != 26053 by either player,
    // attach Evasion (126053) to caster and switch caster to next alive character.
    if skill_official_id != 26053
        && (state.players[0]
            .combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 126051)
            || state.players[1]
                .combat_statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 126051))
    {
        let act_i = state.players[who as usize].active_idx as usize;
        if state.players[who as usize].characters[act_i].is_alive()
            && let Some(ev_idx) = reg.find_status_idx(126053)
        {
            add_char_status(reg, &mut state.players[who as usize], act_i, ev_idx);
        }
        if let Some(next_c) = state.players[who as usize].next_alive_idx(act_i as u8) {
            let p = &mut state.players[who as usize];
            p.active_idx = next_c;
            p.plunging = PlungingStatus::Eligible;
            on_char_become_active(reg, p, next_c as usize);
            fire_on_switch_active_hooks(reg, state, who, act_i, next_c as usize);
        }
    }
    // Layla ShootingStar (111092): on any skill (including creating skill), star += 1;
    // at >= 4 stars, consume 4 stars, deal 1 Cryo, and if LightsRemit (211091) equipped, draw 1.
    if let Some(spos) = state.players[who as usize]
        .combat_statuses
        .iter()
        .position(|st| reg.statuses[st.def_idx as usize].official_id == 111092)
    {
        let mut fired = false;
        if let Some(st_mut) = state.players[who as usize].combat_statuses.get_mut(spos) {
            st_mut.counter = st_mut.counter.saturating_add(1);
            if st_mut.counter >= 4 {
                st_mut.counter -= 4;
                fired = true;
            }
        }
        if fired {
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
            let has_lights_remit = state.players[who as usize].characters.iter().any(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 211091
            });
            if has_lights_remit {
                draw_cards_with_triggers(reg, state, who, 1);
            }
        }
    }
    // Eula LightfallSword (111062): on Eula Normal (11061) or Elemental (11062), +2 usage (+3 on 11062 w/ 211061)
    if matches!(skill_official_id, 11061 | 11062)
        && let Some(lpos) = state.players[who as usize]
            .summons
            .iter()
            .position(|sm| reg.summons[sm.def_idx as usize].official_id == 111062)
    {
        let act_i = state.players[who as usize].active_idx as usize;
        let has_tal = skill_official_id == 11062
            && state.players[who as usize].characters[act_i].talent_idx != INVALID_DEF
            && reg.cards[state.players[who as usize].characters[act_i].talent_idx as usize]
                .official_id
                == 211061;
        if let Some(sm_mut) = state.players[who as usize].summons.get_mut(lpos) {
            sm_mut.usage = sm_mut.usage.saturating_add(if has_tal { 3 } else { 2 });
        }
    }

    // Treasure-Seeking Seelie (323004): after any skill, clue += 1; at 3, draw 3 & dispose
    let mut seelie_draws = 0usize;
    let mut si = 0;
    while si < state.players[who as usize].supports.len() {
        let sp = state.players[who as usize].supports.as_slice()[si];
        if reg.cards[sp.def_idx as usize].official_id == 323004 {
            let mut rem = false;
            if let Some(sp_mut) = state.players[who as usize].supports.get_mut(si) {
                sp_mut.counter = sp_mut.counter.saturating_add(1);
                if sp_mut.counter >= 3 {
                    rem = true;
                    seelie_draws += 3;
                }
            }
            if rem {
                state.players[who as usize].supports.remove(si);
                recompute_listen_mask(reg, &mut state.players[who as usize]);
                continue;
            }
        }
        si += 1;
    }
    if seelie_draws > 0 {
        draw_cards_with_triggers(reg, state, who, seelie_draws);
    }

    // Furina passive 12114: after Normal Attack (1/round), if SeatsSacredAndSecular (112113) not in hand, create it
    if skill_type == SkillType::Normal {
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        if matches!(
            reg.characters[p.characters[act_i].def_idx as usize].official_id,
            1211 | 1212
        ) && p.characters[act_i].elem_skill_used_round == 0
            && let Some(seat_idx) = reg.find_card_idx(112113)
            && !p.hands.iter().any(|h| h.def_idx == seat_idx)
        {
            p.characters[act_i].elem_skill_used_round = 1;
            if p.hands.len() < MAX_HANDS {
                p.hands.push(HandCard {
                    def_idx: seat_idx,
                    cost_delta: 0,
                    conductive: 0,
                });
            }
        }
    }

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

    // 0b. Bennett Inspiration Field (`113031` HP <= 6, `113032` unconditional):
    // post-skill heal ONLY on non-prepared skills (and does NOT consume duration usage!).
    let is_prepared_skill = reg
        .find_skill_idx(skill_official_id)
        .is_some_and(|si| reg.skills[si as usize].is_prepared);
    if !is_prepared_skill {
        let has_if01 = state.players[who as usize]
            .combat_statuses
            .iter()
            .any(|s| reg.statuses[s.def_idx as usize].official_id == 113032);
        let has_if00 = state.players[who as usize]
            .combat_statuses
            .iter()
            .any(|s| s.def_idx == reg.inspiration_field_idx);
        if has_if01 || has_if00 {
            let act = state.players[who as usize].active_mut();
            if act.is_alive() && (has_if01 || act.hp <= 6) {
                act.hp = (act.hp + 2).min(act.max_hp);
            }
        }
    }
    // 0b2. Sethos ThunderConvergence (`114132`): `on useSkill` (`listenTo samePlayer`)
    // when my phase reactions include any Electro reaction -> +1 Energy to owner & consume usage.
    if (state.phase_reaction_mask & (1 << (DamageType::Electro as u8))) != 0 {
        let p = &mut state.players[who as usize];
        for ch in &mut p.characters {
            if ch.is_alive()
                && let Some(tc_pos) = ch
                    .statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 114132)
            {
                ch.statuses.remove(tc_pos);
                ch.energy = (ch.energy + 1).min(ch.max_energy);
            }
        }
        recompute_listen_mask(reg, p);
    }

    // 0b3. Shikanoin Heizou Declension (`115132`): on useSkill(HeartstopperStrike 15132) with henkaku >= 2:
    // consume 2 henkaku, continueNextTurn (if !opp.declared_end), store +1/+2 increaseDmg in PreexistingGuilt (115131).
    if skill_official_id == 15132 {
        let opp_h = who ^ 1;
        let opp_declared = state.players[opp_h as usize].declared_end;
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        if let Some(dpos) = p.characters[act_i].statuses.iter().position(|st| {
            reg.statuses[st.def_idx as usize].official_id == 115132 && st.counter >= 2
        }) {
            let mut rem_d = false;
            if let Some(st_mut) = p.characters[act_i].statuses.get_mut(dpos) {
                st_mut.counter -= 2;
                if st_mut.counter <= 0 {
                    rem_d = true;
                }
            }
            if rem_d {
                p.characters[act_i].statuses.remove(dpos);
            }
            let has_tal = p.characters[act_i].talent_idx != INVALID_DEF
                && reg.cards[p.characters[act_i].talent_idx as usize].official_id == 215131;
            let inc = if has_tal { 2i8 } else { 1i8 };
            for st in p.characters[act_i].statuses.iter_mut() {
                if reg.statuses[st.def_idx as usize].official_id == 115131 {
                    st.counter = inc;
                }
            }
            recompute_listen_mask(reg, p);
            if !opp_declared {
                state.skip_next_turn_mask |= 1 << opp_h;
            }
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
        let prev_a = state.players[who as usize].active_idx as usize;
        if let Some(next) = state.players[who as usize].next_alive_idx(prev_a as u8) {
            let p = &mut state.players[who as usize];
            p.active_idx = next;
            on_char_become_active(reg, p, next as usize);
            fire_on_switch_active_hooks(reg, state, who, prev_a, next as usize);
        }
    }

    // 0d. Mavuika (1315) FightingSpirit (13154) & AllfireArmamentsRingOfSearingRadiance (113153)
    if (state.players[who as usize].special_flags & special_flag::HAS_MAVUIKA) != 0 {
        let active_def_id =
            reg.characters[state.players[who as usize].active().def_idx as usize].official_id;
        if skill_type == SkillType::Normal {
            for ch in &mut state.players[who as usize].characters {
                if ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1315 {
                    ch.special_energy = (ch.special_energy + 1).min(6);
                    break;
                }
            }
        }
        if active_def_id == 1315
            && matches!(skill_type, SkillType::Elemental | SkillType::Burst)
            && let Some(ring_idx) = reg.find_status_idx(113153)
        {
            add_combat_status(reg, &mut state.players[who as usize], ring_idx);
        }
        if active_def_id != 1315
            && skill_type == SkillType::Normal
            && let Some(ring_idx) = reg.find_status_idx(113153)
            && state.players[who as usize]
                .combat_statuses
                .iter()
                .any(|s| s.def_idx == ring_idx)
        {
            let mut fired = false;
            let mut dispose_ring = false;
            for ch in &mut state.players[who as usize].characters {
                if ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1315 {
                    let mut st_pos = None;
                    for (si, st) in ch.statuses.iter_mut().enumerate() {
                        if reg.statuses[st.def_idx as usize].official_id == 113151 && st.counter > 0
                        {
                            st.counter -= 1;
                            fired = true;
                            if st.counter == 0 {
                                st_pos = Some(si);
                            }
                            break;
                        }
                    }
                    if fired {
                        ch.special_energy = (ch.special_energy + 1).min(6);
                    }
                    if let Some(si) = st_pos {
                        ch.statuses.remove(si);
                        dispose_ring = true;
                    }
                    break;
                }
            }
            if dispose_ring
                && let Some(rpos) = state.players[who as usize]
                    .combat_statuses
                    .iter()
                    .position(|s| s.def_idx == ring_idx)
            {
                state.players[who as usize].combat_statuses.remove(rpos);
                recompute_listen_mask(reg, &mut state.players[who as usize]);
            }
            if fired {
                let opp = who ^ 1;
                let def_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    def_idx,
                    DamageType::Pyro,
                    1,
                    SkillType::Passive,
                );
            }
        }
    }

    // 0e. Varesa (1415) TagteamTripleJump (14154): after Varesa uses a skill with Nightsoul == 2 ->
    // consume 2 Nightsoul (remove 114151), gain ApexDrive (114152), and +1 energy if talent 214151 equipped
    {
        for c_idx in 0..MAX_CHARS {
            if state.players[who as usize].characters[c_idx].is_alive()
                && reg.characters[state.players[who as usize].characters[c_idx].def_idx as usize]
                    .official_id
                    == 1415
                && let Some(npos) = state.players[who as usize].characters[c_idx]
                    .statuses
                    .iter()
                    .position(|st| {
                        reg.statuses[st.def_idx as usize].official_id == 114151 && st.counter >= 2
                    })
            {
                let p = &mut state.players[who as usize];
                p.characters[c_idx].statuses.remove(npos);
                if let Some(ad_idx) = reg.find_status_idx(114152) {
                    add_char_status(reg, p, c_idx, ad_idx);
                }
                let ch = &mut p.characters[c_idx];
                if ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 214151
                    && ch.energy < ch.max_energy
                {
                    ch.energy += 1;
                }
                break;
            }
        }
    }

    // 0f. Linnea Master Adventurer (216141) on CaptureProtocol (16141)
    {
        let active_idx = state.players[who as usize].active_idx as usize;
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

    // Thunder Manifestation LightningStrikeProbe (124021): on useSkill (1/round) -> attach LightningRod (124022) to caster
    {
        let mut fire_lr = false;
        for st in state.players[who as usize].combat_statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id == 124021 && st.round_used == 0 {
                st.round_used = 1;
                fire_lr = true;
                break;
            }
        }
        if fire_lr && let Some(lr_idx) = reg.find_status_idx(124022) {
            let p = &mut state.players[who as usize];
            for ch in &mut p.characters {
                if let Some(pos) = ch.statuses.iter().position(|st| st.def_idx == lr_idx) {
                    ch.statuses.remove(pos);
                }
            }
            if caster_char_idx < MAX_CHARS && p.characters[caster_char_idx].is_alive() {
                add_char_status(reg, p, caster_char_idx, lr_idx);
            }
        }
    }

    // Alhaitham ChisellightMirror (117061): on Charged Attack, duration += 1 (max 3)
    if was_charged {
        let act_i = state.players[who as usize].active_idx as usize;
        for st in state.players[who as usize].characters[act_i]
            .statuses
            .iter_mut()
        {
            if reg.statuses[st.def_idx as usize].official_id == 117061 {
                st.duration = (st.duration + 1).min(3);
                break;
            }
        }
    }

    // Neuvillette passive (12105): on Normal attack with SourcewaterDroplet (112101) ->
    // consume 1 droplet, heal 2, and if active prepare EquitableJudgment (112102)
    if skill_type == SkillType::Normal {
        let act_i = state.players[who as usize].active_idx as usize;
        if state.players[who as usize].characters[act_i].is_alive()
            && reg.characters[state.players[who as usize].characters[act_i].def_idx as usize]
                .official_id
                == 1210
            && let Some(dpos) = state.players[who as usize]
                .combat_statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 112101)
        {
            let p = &mut state.players[who as usize];
            let mut rem = false;
            if let Some(st_mut) = p.combat_statuses.get_mut(dpos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                p.combat_statuses.remove(dpos);
                recompute_listen_mask(reg, p);
            }
            p.characters[act_i].hp = (p.characters[act_i].hp + 2).min(p.characters[act_i].max_hp);
            trigger_on_damaged_or_healed_equip(reg, p, act_i);
            if let Some(ej_idx) = reg.find_status_idx(112102) {
                add_char_status(reg, p, act_i, ej_idx);
            }
        }
    }

    // Frost Operative BloodbondedShadow (21044): after skill 21042 (3 dmg -> 1 BoL) or 21043 (5 dmg -> 3 BoL)
    if matches!(skill_official_id, 21042 | 21043) {
        let base_bol = if skill_official_id == 21043 { 3u8 } else { 1u8 };
        let opp = who ^ 1;
        let opp_a = state.players[opp as usize].active_idx as usize;
        if state.players[opp as usize].characters[opp_a].is_alive()
            && let Some(bol_idx) = reg.find_status_idx(122)
        {
            for _ in 0..base_bol {
                add_char_status(reg, &mut state.players[opp as usize], opp_a, bol_idx);
            }
            let act_i = state.players[who as usize].active_idx as usize;
            let has_rr = state.players[who as usize].characters[act_i].talent_idx != INVALID_DEF
                && reg.cards[state.players[who as usize].characters[act_i].talent_idx as usize]
                    .official_id
                    == 221041;
            if has_rr {
                for st in state.players[opp as usize].characters[opp_a]
                    .statuses
                    .iter_mut()
                {
                    if st.def_idx == bol_idx {
                        st.usage = st.usage.saturating_mul(2);
                        break;
                    }
                }
            }
        }
    }

    // Freminet SubnauticalHunterMode (111122): on normal/elemental skill, move up to 2 max-cost hand cards to bottom of pile & draw same count
    if matches!(skill_type, SkillType::Normal | SkillType::Elemental) {
        let act_i = state.players[who as usize].active_idx as usize;
        let has_shm = state.players[who as usize].characters[act_i].is_alive()
            && state.players[who as usize].characters[act_i]
                .statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 111122);
        if has_shm {
            let mut moved = 0usize;
            for _ in 0..2 {
                let p = &mut state.players[who as usize];
                if p.hands.is_empty() {
                    break;
                }
                let mut best_idx = 0usize;
                let mut best_cost = i32::MIN;
                for (hi, h) in p.hands.iter().enumerate() {
                    let eff = (i32::from(reg.cards[h.def_idx as usize].cost.total_dice())
                        + i32::from(h.cost_delta))
                    .max(0);
                    if eff > best_cost {
                        best_cost = eff;
                        best_idx = hi;
                    }
                }
                let hc = p.hands.remove(best_idx);
                if p.pile.len() < MAX_PILE {
                    // Bottom of pile is index 0 since pop() draws from the back
                    p.pile.push(hc.def_idx);
                    p.pile.as_mut_slice().rotate_right(1);
                }
                moved += 1;
            }
            if moved > 0 {
                draw_cards_with_triggers(reg, state, who, moved);
            }
        }
    }

    let active_idx = state.players[who as usize].active_idx as usize;
    // Skill-ID & talent upgrade hooks MUST run BEFORE the `ON_USE_SKILL` listen_mask early return!
    // Qiqi HeraldOfFrost (111081): on Qiqi Normal Attack (11081), heal 1 myMostInjured
    // AND (1/round if any friendly char injured) heal 1 my.active
    if skill_official_id == 11081
        && state.players[who as usize]
            .summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 111081)
    {
        execute_ops(
            reg,
            state,
            who,
            0,
            &[EffectOp::HealMostInjured { value: 1 }],
            SkillType::Passive,
        );
        let p = &mut state.players[who as usize];
        let any_injured = p
            .characters
            .iter()
            .any(|ch| ch.is_alive() && ch.hp < ch.max_hp);
        if any_injured
            && let Some(hof) = p.summons.iter_mut().find(|sm| {
                reg.summons[sm.def_idx as usize].official_id == 111081 && sm.round_used == 0
            })
        {
            hof.round_used = 1;
            let a = p.active_idx as usize;
            heal_char(reg, p, a, 1);
        }
    }
    // Yoimiya NiwabiFiredance (13052) with NaganoharaMeteorSwarm (213051): upgrade NiwabiEnshou (113051) -> NiwabiEnshou01 (113053)
    if skill_official_id == 13052 {
        let p = &mut state.players[who as usize];
        let has_yoimiya_t = p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 213051;
        if has_yoimiya_t && let Some(n01_idx) = reg.find_status_idx(113053) {
            if let Some(old_pos) = p.characters[active_idx]
                .statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 113051)
            {
                p.characters[active_idx].statuses.remove(old_pos);
            }
            add_char_status(reg, p, active_idx, n01_idx);
        }
    }
    // Chongyun ChonghuasLayeredFrost (11042) with SteadyBreathing (211041): upgrade 111041 -> 111042 (duration 2)
    if skill_official_id == 11042 {
        let p = &mut state.players[who as usize];
        let has_sb = p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 211041;
        if has_sb && let Some(cf01_idx) = reg.find_status_idx(111042) {
            if let Some(old_pos) = p
                .combat_statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 111041)
            {
                p.combat_statuses.remove(old_pos);
            }
            add_combat_status(reg, p, cf01_idx);
        }
    }
    // Xingqiu FatalRainscreen (12022) with TheScentRemained (212021): upgrade RainSword (112021) -> RainSword01 (112023)
    if skill_official_id == 12022 {
        let p = &mut state.players[who as usize];
        let has_sr = p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 212021;
        if has_sr && let Some(rs01_idx) = reg.find_status_idx(112023) {
            if let Some(old_pos) = p
                .combat_statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 112021)
            {
                p.combat_statuses.remove(old_pos);
            }
            add_combat_status(reg, p, rs01_idx);
        }
    }
    // Shenhe SpringSpiritSummoning (11072) with MysticalAbandon (211071): upgrade IcyQuill (111071) -> IcyQuill01 (111072)
    if skill_official_id == 11072 {
        let p = &mut state.players[who as usize];
        let has_ma = p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 211071;
        if has_ma && let Some(iq01_idx) = reg.find_status_idx(111072) {
            if let Some(old_pos) = p
                .combat_statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 111071)
            {
                p.combat_statuses.remove(old_pos);
            }
            add_combat_status(reg, p, iq01_idx);
        }
    }
    // Keqing StellarRestoration (14032) with ThunderingPenance (214031): upgrade ElectroElementalInfusion (114032) -> 114034
    if skill_official_id == 14032 {
        let p = &mut state.players[who as usize];
        let has_tp = p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 214031;
        if has_tp
            && let Some(old_pos) = p.characters[active_idx]
                .statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 114032)
            && let Some(ei01_idx) = reg.find_status_idx(114034)
        {
            p.characters[active_idx].statuses.remove(old_pos);
            add_char_status(reg, p, active_idx, ei01_idx);
        }
    }
    // Faruzan TheWindsSecretWays (15093) with TheWondrousPathOfTruth (215091): replace 115093 -> 115096 & +1 Anemo die
    if skill_official_id == 15093 {
        let p = &mut state.players[who as usize];
        let has_wp = p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 215091;
        if has_wp && let Some(dp01_idx) = reg.find_summon_idx(115096) {
            if let Some(old_pos) = p
                .summons
                .iter()
                .position(|sm| reg.summons[sm.def_idx as usize].official_id == 115093)
            {
                p.summons.remove(old_pos);
            }
            add_summon(reg, p, dp01_idx);
            p.dice.add(DiceType::Anemo, 1);
        }
    }
    // Durin AdamahsRedemption (213171): on 13173 -> DragonOfWhiteFlameInEffect (113173); on 13174 -> DragonOfDarkDecayInEffect (113174)
    if matches!(skill_official_id, 13173 | 13174) {
        let p = &mut state.players[who as usize];
        if p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 213171
        {
            let st_id = if skill_official_id == 13173 {
                113173
            } else {
                113174
            };
            if let Some(sidx) = reg.find_status_idx(st_id) {
                add_combat_status(reg, p, sidx);
            }
        }
    }
    // Fatui Cryo Cicin Mage MistySummons (21012) with CicinsColdGlare (221011): if CryoCicins (121011) overflowed (round_used == 1) -> deal 2 Cryo dmg
    if skill_official_id == 21012 {
        let mut fire_cg = false;
        if let Some(sm) = state.players[who as usize]
            .summons
            .iter_mut()
            .find(|s| reg.summons[s.def_idx as usize].official_id == 121011 && s.round_used == 1)
        {
            sm.round_used = 0;
            fire_cg = true;
        }
        if fire_cg {
            let opp = who ^ 1;
            let def_idx = state.players[opp as usize].active_idx as usize;
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Cryo,
                2,
                SkillType::Passive,
            );
        }
    }
    // Emilie MarcotteSillage (217101): on Normal Attack (1/round) -> trigger highest LumidouceCase (117103/117102/117101)
    if skill_type == SkillType::Normal {
        let fire_ms = {
            let ch = &mut state.players[who as usize].characters[active_idx];
            if ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 217101
                && ch.talent_round_used == 0
            {
                ch.talent_round_used = 1;
                true
            } else {
                false
            }
        };
        if fire_ms {
            for target_sid in [117103u32, 117102, 117101] {
                if let Some(spos) = state.players[who as usize]
                    .summons
                    .iter()
                    .position(|sm| reg.summons[sm.def_idx as usize].official_id == target_sid)
                {
                    trigger_single_summon_end_phase(reg, state, who, spos);
                    break;
                }
            }
        }
    }
    // Varka DawnsReturn (215172): on Normal Attack, attach -1 cost to WindboundExecution (115172) in hand
    if skill_type == SkillType::Normal {
        let p = &mut state.players[who as usize];
        if p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 215172
        {
            for h in p.hands.iter_mut() {
                if reg.cards[h.def_idx as usize].official_id == 115172 {
                    h.cost_delta = h.cost_delta.saturating_sub(1);
                    break;
                }
            }
        }
    }
    // Venti WindsweptFeathersInEffect (215033): consume 1 of 2 usages on Normal Attack
    if skill_type == SkillType::Normal {
        let p = &mut state.players[who as usize];
        if let Some(pos) = p.characters[active_idx]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 215033)
        {
            let mut rem = false;
            if let Some(st_mut) = p.characters[active_idx].statuses.get_mut(pos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                p.characters[active_idx].statuses.remove(pos);
                recompute_listen_mask(reg, p);
            }
        }
    }
    // Charlotte ASummationOfInterest (211101): on any ally Normal Attack when opp has SnappySilhouette (111101) (1/round) -> heal my.active 2
    if skill_type == SkillType::Normal {
        let opp = who ^ 1;
        let opp_has_ss = state.players[opp as usize].characters.iter().any(|ch| {
            ch.is_alive()
                && ch
                    .statuses
                    .iter()
                    .any(|st| reg.statuses[st.def_idx as usize].official_id == 111101)
        });
        if opp_has_ss {
            let p = &mut state.players[who as usize];
            if let Some(ch_c) = p.characters.iter().position(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 211101
                    && ch.talent_round_used == 0
            }) {
                p.characters[ch_c].talent_round_used += 1;
                let a = p.active_idx as usize;
                heal_char(reg, p, a, 2);
            }
        }
    }
    // Cyno PactswornPathclearer (114041): SecretRiteChasmicSoulfarer (14042) +1 reliance, SacredRite (14043) +2 reliance
    if matches!(skill_official_id, 14042 | 14043) {
        let delta = if skill_official_id == 14043 { 2 } else { 1 };
        let p = &mut state.players[who as usize];
        for st in p.characters[active_idx].statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id == 114041 {
                st.counter = st.counter.saturating_add(delta);
                break;
            }
        }
    }
    // Rosaria DivineRetribution (211131): on useSkill(RavagingConfession 11132) (1/round shared with StrikeWhereItHurts) -> create ChangingShifts (332002)
    if skill_official_id == 11132 {
        let p = &mut state.players[who as usize];
        let t_i = p.characters[active_idx].talent_idx;
        if t_i != INVALID_DEF
            && reg.cards[t_i as usize].official_id == 211131
            && p.characters[active_idx].talent_round_used == 0
        {
            p.characters[active_idx].talent_round_used = 1;
            if let Some(cs_idx) = reg.find_card_idx(332002)
                && p.hands.len() < MAX_HANDS
            {
                p.hands.push(HandCard {
                    def_idx: cs_idx,
                    cost_delta: 0,
                    conductive: NOT_IN_INITIAL_PILE_BIT,
                });
            }
        }
    }
    // Rosaria ScopeOutSoftSpots (111131): 10% * layer chance to create StrikeWhereItHurts (111133) & halve layers
    {
        let pre_cs_limit =
            (pre_combat_len & 0x0F).min(state.players[who as usize].combat_statuses.len());
        if let Some(ss_pos) = state.players[who as usize].combat_statuses.as_slice()[..pre_cs_limit]
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 111131)
        {
            let layer =
                state.players[who as usize].combat_statuses.as_slice()[ss_pos].usage as usize;
            let roll = state.rng.next_bound(10);
            if roll < layer {
                let new_layer = (layer / 2) as u8;
                let p = &mut state.players[who as usize];
                if new_layer > 0 {
                    if let Some(st_mut) = p.combat_statuses.get_mut(ss_pos) {
                        st_mut.usage = new_layer;
                    }
                } else {
                    p.combat_statuses.remove(ss_pos);
                }
                if let Some(sw_idx) = reg.find_status_idx(111133) {
                    add_combat_status(reg, p, sw_idx);
                }
                recompute_listen_mask(reg, p);
            }
        }
    }
    // Kokomi NereidsAscension (12053) with TamakushiCasket (212051): BakeKurage (112051) usage += 1, or summon with usage 1
    if skill_official_id == 12053 {
        let p = &mut state.players[who as usize];
        let has_tc = p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 212051;
        if has_tc && let Some(bk_idx) = reg.find_summon_idx(112051) {
            if let Some(sm) = p.summons.iter_mut().find(|s| s.def_idx == bk_idx) {
                sm.usage = sm.usage.saturating_add(1);
            } else {
                add_summon(reg, p, bk_idx);
                if let Some(sm) = p.summons.iter_mut().find(|s| s.def_idx == bk_idx) {
                    sm.usage = 1;
                }
            }
        }
    }
    // Ayato KyoukaFuushi (212061): after Normal Attack with TakimeguriKanka (talent_round_used == 1) -> attach 212062
    if skill_type == SkillType::Normal {
        let p = &mut state.players[who as usize];
        if p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 212061
            && p.characters[active_idx].talent_round_used == 1
        {
            p.characters[active_idx].talent_round_used = 2;
            if let Some(kf_idx) = reg.find_status_idx(212062) {
                add_char_status(reg, p, active_idx, kf_idx);
            }
        }
    }
    // Kinich CanopyHunterRidingHigh (17092) with NightRealmsGiftRepaidInFull (217091):
    // if hands <= opp.hands (1/round), steal opp max-cost hand card & opp draws 1
    if skill_official_id == 17092 {
        let opp = who ^ 1;
        let opp_hands_len = state.players[opp as usize].hands.len();
        let fire_kn = {
            let p = &mut state.players[who as usize];
            if let Some(kc) = p.characters.iter().position(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 217091
                    && ch.talent_round_used == 0
            }) && p.hands.len() <= opp_hands_len
            {
                p.characters[kc].talent_round_used = 1;
                true
            } else {
                false
            }
        };
        if fire_kn {
            if !state.players[opp as usize].hands.is_empty() {
                execute_ops(
                    reg,
                    state,
                    who,
                    0,
                    &[EffectOp::StealOppHighestHand],
                    SkillType::Passive,
                );
            }
            draw_cards_with_triggers(reg, state, opp, 1);
        }
    }
    // Nefer VictoryFlowsFromTheTurningOfTides (217121): on PhantasmPerformance (17126) (2/round) -> draw 1 & reduce cost of SeedsOfDeceit (117121)
    if skill_official_id == 17126 {
        let fire_vf = {
            let ch = &mut state.players[who as usize].characters[active_idx];
            if ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 217121
                && ch.talent_round_used < 2
            {
                ch.talent_round_used += 1;
                true
            } else {
                false
            }
        };
        if fire_vf {
            draw_cards_with_triggers(reg, state, who, 1);
            for h in state.players[who as usize].hands.iter_mut() {
                if reg.cards[h.def_idx as usize].official_id == 117121 {
                    h.cost_delta = h.cost_delta.saturating_sub(1);
                }
            }
        }
    }
    // Varesa RidingTheNightrainbowPassive (14156): `on useSkill(14152)` switches to next ally AFTER DefeatedSwitch
    if skill_official_id == 14152 {
        let prev = state.players[who as usize].active_idx as usize;
        if let Some(next) = state.players[who as usize].next_alive_idx(prev as u8) {
            let p = &mut state.players[who as usize];
            p.active_idx = next;
            on_char_become_active(reg, p, next as usize);
            fire_on_switch_active_hooks(reg, state, who, prev, next as usize);
        }
    }
    // Collei FloralBrush (17012) with FloralSidewinder (217011): create Sprout (117012) + SproutCreated (117013) once/round
    if skill_official_id == 17012 {
        let p = &mut state.players[who as usize];
        let has_fs = p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 217011;
        let already = p
            .combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 117013);
        if has_fs && !already {
            if let Some(sp_idx) = reg.find_status_idx(117012) {
                add_combat_status(reg, p, sp_idx);
            }
            if let Some(sc_idx) = reg.find_status_idx(117013) {
                add_combat_status(reg, p, sc_idx);
            }
        }
    }
    // Collei Sprout (117012): if current skill triggered a Dendro reaction (1/round), deal 1 Dendro dmg
    if (state.phase_reaction_mask & (1u8 << (DamageType::Dendro as u8))) != 0 {
        let fire_sp = {
            let p = &mut state.players[who as usize];
            if let Some(st) = p.combat_statuses.iter_mut().find(|st| {
                reg.statuses[st.def_idx as usize].official_id == 117012 && st.round_used == 0
            }) {
                st.round_used = 1;
                true
            } else {
                false
            }
        };
        if fire_sp {
            let opp = who ^ 1;
            let def_idx = state.players[opp as usize].active_idx as usize;
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Dendro,
                1,
                SkillType::Passive,
            );
        }
    }
    // Clorinde DarkshatteringFlame (214121): if current skill triggered an Electro reaction -> attach 114122 to Clorinde
    if (state.phase_reaction_mask & (1u8 << (DamageType::Electro as u8))) != 0 {
        let p = &mut state.players[who as usize];
        if let Some(c_pos) = p.characters.iter().position(|ch| {
            ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 214121
        }) && let Some(df_idx) = reg.find_status_idx(114122)
        {
            add_char_status(reg, p, c_pos, df_idx);
        }
    }
    // Lan Yan DanceVestmentsBillowLikeRainbowJade (215121): `listenTo samePlayer` on any ally Normal Attack (1/round) -> SwallowwispShield (115121)
    if skill_type == SkillType::Normal {
        let p = &mut state.players[who as usize];
        if let Some(c_pos) = p.characters.iter().position(|ch| {
            ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 215121
                && ch.talent_round_used == 0
        }) {
            p.characters[c_pos].talent_round_used = 1;
            if let Some(sw_idx) = reg.find_status_idx(115121) {
                add_combat_status(reg, p, sw_idx);
            }
        }
    }
    // Noelle IGotYourBack (216021): on Noelle Normal Attack while FullPlate (116021) is active (1/round) -> heal all allies 1
    if skill_type == SkillType::Normal {
        let p = &mut state.players[who as usize];
        if p.characters[active_idx].talent_idx != INVALID_DEF
            && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 216021
            && p.characters[active_idx].talent_round_used == 0
            && p.combat_statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 116021)
        {
            p.characters[active_idx].talent_round_used = 1;
            for c in 0..MAX_CHARS {
                if p.characters[c].is_alive() {
                    heal_char(reg, p, c, 1);
                }
            }
        }
    }
    // Dyed Tassel (312044): on Plunging Attack (Normal Attack only! 1/round, bit 1 of artifact_round_used) -> add EfficientSwitch (169)
    if was_plunging && skill_type == SkillType::Normal {
        let p = &mut state.players[who as usize];
        let a_i = p.characters[active_idx].artifact_idx;
        if a_i != INVALID_DEF
            && reg.cards[a_i as usize].official_id == 312044
            && (p.characters[active_idx].artifact_round_used & 2) == 0
        {
            p.characters[active_idx].artifact_round_used |= 2;
            if let Some(es_idx) = reg.find_status_idx(169) {
                add_combat_status(reg, p, es_idx);
            }
        }
    }

    let amber_caster_idx = active_idx;
    if (state.players[who as usize].listen_mask & event_mask::ON_USE_SKILL) != 0 {
        // 1. Equipped weapon & talent `AfterSkillOps` (e.g. Sacrificial Sword, Vortex Vanquisher,
        //    Kaeya Cold-Blooded Strike, Freminet, Rosaria, Gorou)
        let active_idx = state.players[who as usize].active_idx as usize;
        let w_idx = state.players[who as usize].characters[active_idx].weapon_idx;
        if w_idx != INVALID_DEF {
            for tr in reg.cards[w_idx as usize].ongoing_triggers {
                if let TriggerKind::AfterSkillOps {
                    skill_filter,
                    per_round_limit,
                    charged_only,
                    ops,
                    ..
                } = *tr
                {
                    let used = state.players[who as usize].characters[active_idx].weapon_round_used;
                    let needs_shield = ops
                        .iter()
                        .any(|op| matches!(op, EffectOp::AddShieldToCombatStatus { .. }));
                    let has_shield = !needs_shield
                        || state.players[who as usize]
                            .combat_statuses
                            .iter()
                            .any(|st| {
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
                    if has_shield
                        && skill_filter.is_none_or(|sf| sf == skill_type)
                        && (!charged_only || was_charged)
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
            // Instructor's Cap (312005): triggers ONLY when the skill itself caused an elemental reaction,
            // NOT on follow-up `on useSkill` statuses like Yoimiya's AurousBlaze.
            let ok_art =
                reg.cards[a_idx as usize].official_id != 312005 || state.phase_reaction_mask != 0;
            if ok_art {
                for tr in reg.cards[a_idx as usize].ongoing_triggers {
                    if let TriggerKind::AfterSkillOps {
                        skill_filter,
                        per_round_limit,
                        charged_only,
                        ops,
                        ..
                    } = *tr
                    {
                        let used =
                            state.players[who as usize].characters[active_idx].artifact_round_used;
                        if skill_filter.is_none_or(|sf| sf == skill_type)
                            && (!charged_only || was_charged)
                            && (per_round_limit == 0 || used < per_round_limit)
                        {
                            state.players[who as usize].characters[active_idx]
                                .artifact_round_used += 1;
                            execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                        }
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
                        charged_only,
                        ops,
                        ..
                    } = *tr
                    {
                        let used =
                            state.players[who as usize].characters[active_idx].talent_round_used;
                        if skill_filter.is_none_or(|sf| sf == skill_type)
                            && (!charged_only || was_charged)
                            && (per_round_limit == 0 || used < per_round_limit)
                        {
                            state.players[who as usize].characters[active_idx].talent_round_used +=
                                1;
                            execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                        }
                    }
                }
            }
        }

        // 1b. Active character statuses with `AfterSkillOps` (e.g. Tighnari VijnanaSuffusion, Durin EssentialTransmutation)
        //     Statuses added by the current skill only trigger if `trigger_on_creating_skill` is true.
        {
            let mut si = 0;
            let mut pre_char_limit = ((pre_combat_len >> 4) & 0x0F).min(
                state.players[who as usize].characters[active_idx]
                    .statuses
                    .len(),
            );
            while si
                < state.players[who as usize].characters[active_idx]
                    .statuses
                    .len()
            {
                let st = state.players[who as usize].characters[active_idx]
                    .statuses
                    .as_slice()[si];
                let mut remove = false;
                let mut fired_ops: Option<&'static [EffectOp]> = None;
                for tr in reg.statuses[st.def_idx as usize].triggers {
                    match *tr {
                        TriggerKind::AfterNormalAttack { ops }
                            if si < pre_char_limit
                                && (skill_type == SkillType::Normal
                                    || (reg.statuses[st.def_idx as usize].official_id
                                        == 114021
                                        && skill_type == SkillType::Elemental)) =>
                        {
                            let st_oid = reg.statuses[st.def_idx as usize].official_id;
                            if st_oid == 115171 {
                                // Varka SturmUndDrang (115171): duration 2 (no usage decrement);
                                // deal 1 Anemo after Normal Attack, and every 2 Normal Attacks create WindboundExecution (115172)
                                let mut create_we = false;
                                if let Some(st_mut) = state.players[who as usize].characters
                                    [active_idx]
                                    .statuses
                                    .get_mut(si)
                                {
                                    st_mut.counter = st_mut.counter.saturating_add(1);
                                    if st_mut.counter >= 2 {
                                        st_mut.counter = 0;
                                        create_we = true;
                                    }
                                }
                                if create_we
                                    && let Some(we_idx) = reg.find_card_idx(115172)
                                    && state.players[who as usize].hands.len() < MAX_HANDS
                                {
                                    state.players[who as usize].hands.push(HandCard {
                                        def_idx: we_idx,
                                        cost_delta: 0,
                                        conductive: NOT_IN_INITIAL_PILE_BIT,
                                    });
                                }
                            } else if !matches!(st_oid, 114021 | 117061)
                                && let Some(st_mut) = state.players[who as usize].characters
                                    [active_idx]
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
                        TriggerKind::AfterSkillOps {
                            skill_filter,
                            per_round_limit,
                            trigger_on_creating_skill,
                            charged_only,
                            ops,
                        } if (si < pre_char_limit || trigger_on_creating_skill)
                            && skill_filter.is_none_or(|sf| sf == skill_type)
                            && (!charged_only || was_charged)
                            && (per_round_limit == 0 || st.round_used < per_round_limit) =>
                        {
                            if let Some(st_mut) = state.players[who as usize].characters[active_idx]
                                .statuses
                                .get_mut(si)
                            {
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
                    state.players[who as usize].characters[active_idx]
                        .statuses
                        .remove(si);
                    if si < pre_char_limit {
                        pre_char_limit -= 1;
                    }
                    recompute_listen_mask(reg, &mut state.players[who as usize]);
                }
                if let Some(ops) = fired_ops {
                    if reg.statuses[st.def_idx as usize].official_id == 114021 {
                        // Razor TheWolfWithin (114021): 2 Electro (+1 if SurgeOfLightning 214022 equipped)
                        let has_sol = state.players[who as usize].characters[active_idx].talent_idx
                            != INVALID_DEF
                            && reg.cards[state.players[who as usize].characters[active_idx]
                                .talent_idx as usize]
                                .official_id
                                == 214022;
                        let opp = who ^ 1;
                        let def_idx = state.players[opp as usize].active_idx as usize;
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            def_idx,
                            DamageType::Electro,
                            if has_sol { 3 } else { 2 },
                            SkillType::Passive,
                        );
                    } else {
                        execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                    }
                }
                if !remove {
                    si += 1;
                }
            }
        }

        // 2. Combat statuses (`RainbowBladework`, `Pyronado`, `NorthwindAvatarInEffect`, etc.)
        let mut i = 0;
        let mut limit = state.players[who as usize].combat_statuses.len();
        let mut pre_limit = (pre_combat_len & 0x0F).min(limit);
        while i < limit {
            let st = state.players[who as usize].combat_statuses.as_slice()[i];
            let mut remove = false;
            let mut fired_ops: Option<&'static [EffectOp]> = None;
            for tr in reg.statuses[st.def_idx as usize].triggers {
                match *tr {
                    TriggerKind::AfterNormalAttack { ops }
                        if i < pre_limit && skill_type == SkillType::Normal =>
                    {
                        let is_wind_of_blessing =
                            reg.statuses[st.def_idx as usize].official_id == 111171;
                        if let Some(st_mut) = state.players[who as usize].combat_statuses.get_mut(i)
                        {
                            st_mut.usage = st_mut.usage.saturating_sub(1);
                            if st_mut.usage == 0 {
                                remove = true;
                            }
                        }
                        if is_wind_of_blessing {
                            // Mika WindOfBlessing (111171): always add NAttackCostReduction (111174);
                            // only add PhysicalDmgIncrease01 (111175) when CompanionsCounsel (211171) is equipped!
                            let p = &mut state.players[who as usize];
                            let act_i = p.active_idx as usize;
                            if let Some(nr_idx) = reg.find_status_idx(111174) {
                                add_char_status(reg, p, act_i, nr_idx);
                            }
                            if p.characters.iter().any(|ch| {
                                ch.is_alive()
                                    && ch.talent_idx != INVALID_DEF
                                    && reg.cards[ch.talent_idx as usize].official_id == 211171
                            }) && let Some(pd_idx) = reg.find_status_idx(111175)
                            {
                                add_char_status(reg, p, act_i, pd_idx);
                            }
                        } else {
                            fired_ops = Some(ops);
                        }
                        break;
                    }
                    TriggerKind::AfterSkillOps {
                        skill_filter,
                        per_round_limit,
                        trigger_on_creating_skill,
                        charged_only,
                        ops,
                    } if (i < pre_limit || trigger_on_creating_skill)
                        && reg.statuses[st.def_idx as usize].official_id != 113032
                        && reg.statuses[st.def_idx as usize].official_id != 126051
                        && !(reg.statuses[st.def_idx as usize].official_id == STATUS_PYRONADO
                            && skill_official_id == SKILL_PYRONADO)
                        && !(reg.statuses[st.def_idx as usize].official_id == 116042
                            && !(was_plunging
                                && skill_type == SkillType::Normal
                                && state.players[who as usize].plunging
                                    == PlungingStatus::None
                                && state.players[who as usize].active_idx as usize
                                    == active_idx))
                        && skill_filter.is_none_or(|sf| sf == skill_type)
                        && (!charged_only || was_charged)
                        && (per_round_limit == 0 || st.round_used < per_round_limit) =>
                    {
                        if let Some(st_mut) = state.players[who as usize].combat_statuses.get_mut(i)
                        {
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
    } // end if (listen_mask & ON_USE_SKILL) != 0
    // Amber BunnyTriggered (213041): BaronBunny (113041) `on useSkill` triggers AFTER combat_statuses
    // (e.g. WindAndFreedom) and even when `ON_USE_SKILL` listen_mask is 0.
    if skill_official_id == 13041
        && state.players[who as usize].characters[amber_caster_idx].talent_idx != INVALID_DEF
        && reg.cards[state.players[who as usize].characters[amber_caster_idx].talent_idx as usize]
            .official_id
            == 213041
        && let Some(bb_pos) = state.players[who as usize]
            .summons
            .iter()
            .position(|sm| reg.summons[sm.def_idx as usize].official_id == 113041)
    {
        state.players[who as usize].summons.remove(bb_pos);
        recompute_listen_mask(reg, &mut state.players[who as usize]);
        let opp = who ^ 1;
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Pyro,
            4,
            SkillType::Passive,
        );
    }
}

struct DeferredSeedBuf {
    depth: u8,
    len: u8,
    entries: [(u8, u8); 6],
    hci_len: u8,
    hci_entries: [(u8, u32, bool, bool); 8],
}

std::thread_local! {
    static IN_DEFEATED_SWITCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DEFERRED_SEEDS: std::cell::Cell<DeferredSeedBuf> = const {
        std::cell::Cell::new(DeferredSeedBuf {
            depth: 0,
            len: 0,
            entries: [(0, 0); 6],
            hci_len: 0,
            hci_entries: [(0, 0, false, false); 8],
        })
    };
}

fn trigger_puff_pops(reg: &Registry, p: &mut PlayerState) {
    for c in 0..MAX_CHARS {
        if !p.characters[c].is_alive() {
            continue;
        }
        if let Some(ppos) = p.characters[c]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 303315)
        {
            heal_char(reg, p, c, 1);
            let mut rem = false;
            if let Some(st_mut) = p.characters[c].statuses.get_mut(ppos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                p.characters[c].statuses.remove(ppos);
                recompute_listen_mask(reg, p);
            }
        }
    }
}

impl Copy for DeferredSeedBuf {}
impl Clone for DeferredSeedBuf {
    fn clone(&self) -> Self {
        *self
    }
}

fn fire_seed_of_skandha_other_only(
    reg: &Registry,
    state: &mut GameState,
    defender: u8,
    target_idx: usize,
) {
    for c in 0..MAX_CHARS {
        if c == target_idx {
            continue;
        }
        let has_other_seed = state.players[defender as usize].characters[c].is_alive()
            && state.players[defender as usize].characters[c]
                .statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 117031);
        if has_other_seed {
            apply_damage(
                reg,
                state,
                defender,
                defender,
                c,
                DamageType::Piercing,
                1,
                SkillType::Passive,
            );
            let def_p = &mut state.players[defender as usize];
            if def_p.characters[c].is_alive()
                && let Some(spos) = def_p.characters[c]
                    .statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 117031)
            {
                let mut rem = false;
                if let Some(st_mut) = def_p.characters[c].statuses.get_mut(spos) {
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        rem = true;
                    }
                }
                if rem {
                    def_p.characters[c].statuses.remove(spos);
                    recompute_listen_mask(reg, def_p);
                }
            }
        }
    }
}

fn fire_seed_of_skandha_alive(
    reg: &Registry,
    state: &mut GameState,
    defender: u8,
    target_idx: usize,
) {
    // Only triggers if target is still alive AND still carries SeedOfSkandha (not disposed by early death).
    let still_has_seed = state.players[defender as usize].characters[target_idx].is_alive()
        && state.players[defender as usize].characters[target_idx]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 117031);
    if !still_has_seed {
        return;
    }
    let nahida_side = (defender ^ 1) as usize;
    let use_dendro = {
        let np = &state.players[nahida_side];
        let has_talent = np.characters.iter().any(|ch| {
            ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 217031
        });
        let has_shrine = np.combat_statuses.iter().any(|st| {
            matches!(
                reg.statuses[st.def_idx as usize].official_id,
                117032 | 117033
            )
        });
        let has_pyro = np
            .characters
            .iter()
            .any(|ch| reg.characters[ch.def_idx as usize].element == DiceType::Pyro);
        has_talent && has_shrine && has_pyro
    };
    let seed_dt = if use_dendro {
        DamageType::Dendro
    } else {
        DamageType::Piercing
    };
    apply_damage(
        reg,
        state,
        defender,
        defender,
        target_idx,
        seed_dt,
        1,
        SkillType::Passive,
    );
    let def_p = &mut state.players[defender as usize];
    if def_p.characters[target_idx].is_alive()
        && let Some(spos) = def_p.characters[target_idx]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 117031)
    {
        let mut rem = false;
        if let Some(st_mut) = def_p.characters[target_idx].statuses.get_mut(spos) {
            st_mut.usage = st_mut.usage.saturating_sub(1);
            if st_mut.usage == 0 {
                rem = true;
            }
        }
        if rem {
            def_p.characters[target_idx].statuses.remove(spos);
            recompute_listen_mask(reg, def_p);
        }
    }
    fire_seed_of_skandha_other_only(reg, state, defender, target_idx);
}

fn execute_skill_body(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    target_slot: u8,
    sdef: &crate::card_def::SkillDef,
) {
    DEFERRED_SEEDS.with(|c| {
        let mut b = c.get();
        b.depth = b.depth.saturating_add(1);
        c.set(b);
    });
    execute_skill_body_inner(reg, state, who, target_slot, sdef);
    let (flushed_seeds, flushed_hci) = DEFERRED_SEEDS.with(|c| {
        let mut b = c.get();
        b.depth = b.depth.saturating_sub(1);
        if b.depth == 0 {
            let s_out = if b.len > 0 {
                let o = (b.len, b.entries);
                b.len = 0;
                Some(o)
            } else {
                None
            };
            let h_out = if b.hci_len > 0 {
                let o = (b.hci_len, b.hci_entries);
                b.hci_len = 0;
                Some(o)
            } else {
                None
            };
            c.set(b);
            (s_out, h_out)
        } else {
            c.set(b);
            (None, None)
        }
    });
    if let Some((len, entries)) = flushed_seeds {
        for &(defender, tidx) in &entries[..len as usize] {
            fire_seed_of_skandha_alive(reg, state, defender, tidx as usize);
        }
    }
    if let Some((hlen, hentries)) = flushed_hci {
        for &(h_who, did, ent, ni) in &hentries[..hlen as usize] {
            let _ = run_hci_for_drawn_cards(reg, state, h_who, &[(did, ent, ni)]);
        }
    }
    if DEFERRED_SEEDS.with(|c| c.get().depth == 0) {
        settle_dark_shadow_barrier(reg, state, 0);
        settle_dark_shadow_barrier(reg, state, 1);
    }
}

fn execute_skill_body_inner(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    target_slot: u8,
    sdef: &crate::card_def::SkillDef,
) {
    state.phase_reaction_mask = 0;
    let opp = who ^ 1;
    if matches!(sdef.official_id, 17032 | 17033) {
        // Nahida AllSchemesToKnow (17032, 2 Dendro) & AllSchemesToKnowTathata (17033, 3 Dendro):
        // Attach SeedOfSkandha (117031) BEFORE dealing Dendro damage so reactions trigger it immediately.
        // 17032 attaches to all alive enemies if opp.active already has 117031, else opp.active only;
        // 17033 always attaches to all alive enemies.
        if let Some(seed_idx) = reg.find_status_idx(117031) {
            let opp_p = &mut state.players[opp as usize];
            let oa = opp_p.active_idx as usize;
            let attach_all = sdef.official_id == 17033
                || (opp_p.characters[oa].is_alive()
                    && opp_p.characters[oa]
                        .statuses
                        .iter()
                        .any(|st| st.def_idx == seed_idx));
            if attach_all {
                for c in 0..MAX_CHARS {
                    if opp_p.characters[c].is_alive() {
                        add_char_status(reg, opp_p, c, seed_idx);
                    }
                }
            } else if opp_p.characters[oa].is_alive() {
                add_char_status(reg, opp_p, oa, seed_idx);
            }
        }
        let def_idx = state.players[opp as usize].active_idx as usize;
        let dmg_val = if sdef.official_id == 17033 { 3 } else { 2 };
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Dendro,
            dmg_val,
            sdef.skill_type,
        );
        return;
    }
    if sdef.official_id == 17034 {
        // Nahida IllusoryHeart (17034): 4 Dendro + ShrineOfMaya (117032, dur 2) or ShrineOfMaya01 (117033, dur 3
        // when TheSeedOfStoredKnowledge 217031 equipped + Hydro teammate incl. defeated).
        // On selfEnter: if 217031 equipped + Electro teammate (incl. defeated), all opp SeedOfSkandha usage += 1.
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Dendro,
            4,
            sdef.skill_type,
        );
        let (has_talent, has_hydro, has_electro) = {
            let p = &state.players[who as usize];
            let act_i = p.active_idx as usize;
            let has_t = p.characters[act_i].is_alive()
                && p.characters[act_i].talent_idx != INVALID_DEF
                && reg.cards[p.characters[act_i].talent_idx as usize].official_id == 217031;
            let has_h = p
                .characters
                .iter()
                .any(|ch| reg.characters[ch.def_idx as usize].element == DiceType::Hydro);
            let has_e = p
                .characters
                .iter()
                .any(|ch| reg.characters[ch.def_idx as usize].element == DiceType::Electro);
            (has_t, has_h, has_e)
        };
        let (add_id, conflict_id) = if has_talent && has_hydro {
            (117033, 117032)
        } else {
            (117032, 117033)
        };
        {
            let p = &mut state.players[who as usize];
            if let Some(cpos) = p
                .combat_statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == conflict_id)
            {
                p.combat_statuses.remove(cpos);
                recompute_listen_mask(reg, p);
            }
            if let Some(sidx) = reg.find_status_idx(add_id) {
                add_combat_status(reg, p, sidx);
            }
        }
        if has_talent && has_electro {
            let opp_p = &mut state.players[opp as usize];
            for ch in &mut opp_p.characters {
                if ch.is_alive() {
                    for st in ch.statuses.iter_mut() {
                        if reg.statuses[st.def_idx as usize].official_id == 117031 {
                            st.usage = st.usage.saturating_add(1);
                        }
                    }
                }
            }
        }
        return;
    }
    if sdef.official_id == 16142 {
        // Linnea CountermeasureLumisBattleCry (16142): if hand has 116143, transform random 116143 -> 116144; else create 116143
        let mut matches = [0usize; MAX_HANDS];
        let mut cnt = 0usize;
        for (hi, hc) in state.players[who as usize].hands.iter().enumerate() {
            if reg.cards[hc.def_idx as usize].official_id == 116143 {
                matches[cnt] = hi;
                cnt += 1;
            }
        }
        if cnt > 0
            && let Some(upgraded_idx) = reg.find_card_idx(116144)
        {
            let pick = matches[state.rng.next_bound(cnt)];
            if let Some(hc) = state.players[who as usize].hands.get_mut(pick) {
                hc.def_idx = upgraded_idx;
            }
        } else if let Some(base_idx) = reg.find_card_idx(116143)
            && state.players[who as usize].hands.len() < MAX_HANDS
        {
            state.players[who as usize].hands.push(HandCard {
                def_idx: base_idx,
                cost_delta: 0,
                conductive: NOT_IN_INITIAL_PILE_BIT,
            });
        }
        return;
    }
    if sdef.official_id == 22022 {
        // Mirror Maiden InfluxBlast (22022): 3 Hydro dmg + attach Refraction01 (122022) if MirrorCage (222021) equipped, else Refraction (122021)
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Hydro,
            3,
            sdef.skill_type,
        );
        let has_mc = {
            let act = state.players[who as usize].active();
            act.talent_idx != INVALID_DEF
                && reg.cards[act.talent_idx as usize].official_id == 222021
        };
        let add_id = if has_mc { 122022 } else { 122021 };
        let opp_p = &mut state.players[opp as usize];
        // crossCharacter conflictWith: remove existing 122021/122022 from any enemy char
        for ch in &mut opp_p.characters {
            let mut si = 0;
            while si < ch.statuses.len() {
                if matches!(
                    reg.statuses[ch.statuses.as_slice()[si].def_idx as usize].official_id,
                    122021 | 122022
                ) {
                    ch.statuses.remove(si);
                } else {
                    si += 1;
                }
            }
        }
        recompute_listen_mask(reg, opp_p);
        let oa = opp_p.active_idx as usize;
        if opp_p.characters[oa].is_alive()
            && let Some(r_idx) = reg.find_status_idx(add_id)
        {
            add_char_status(reg, opp_p, oa, r_idx);
        }
        return;
    }
    if sdef.official_id == 23012 {
        // Fatui Pyro Agent Prowl (23012): 1 Pyro dmg + Stealth01 (123012) if PaidInFull (223011) equipped, else Stealth (123011)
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
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        let has_pif = p.characters[act_i].talent_idx != INVALID_DEF
            && reg.cards[p.characters[act_i].talent_idx as usize].official_id == 223011;
        let (add_id, conflict_id) = if has_pif {
            (123012, 123011)
        } else {
            (123011, 123012)
        };
        if let Some(cpos) = p.characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == conflict_id)
        {
            p.characters[act_i].statuses.remove(cpos);
            recompute_listen_mask(reg, p);
        }
        if let Some(sidx) = reg.find_status_idx(add_id) {
            add_char_status(reg, p, act_i, sidx);
        }
        return;
    }
    if sdef.official_id == 22073 {
        // Consecrated Horned Crocodile ReptilianRage (22073): 4 Hydro dmg, discard up to 3 BonecrunchersEnergyBlock (124051);
        // each discard triggers passive 22074 (heal myMostInjured 1), then heal & +max_hp myMostInjured by blocks.len()
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Hydro,
            4,
            sdef.skill_type,
        );
        let mut discarded = 0usize;
        let mut hi = 0usize;
        while hi < state.players[who as usize].hands.len() && discarded < 3 {
            let hc = state.players[who as usize].hands.as_slice()[hi];
            if reg.cards[hc.def_idx as usize].official_id == 124051 {
                let rem_cost = reg.cards[hc.def_idx as usize].cost.total_dice();
                state.players[who as usize].hands.remove(hi);
                on_discard_or_tune_card(reg, &mut state.players[who as usize], rem_cost);
                discarded += 1;
            } else {
                hi += 1;
            }
        }
        if discarded > 0 {
            let has_2207 = state.players[who as usize]
                .characters
                .iter()
                .any(|ch| ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 2207);
            if has_2207 {
                for _ in 0..discarded {
                    execute_ops(
                        reg,
                        state,
                        who,
                        0,
                        &[EffectOp::HealMostInjured { value: 1 }],
                        SkillType::Passive,
                    );
                }
            }
            // Pick myMostInjured (tiebreak from active_idx), then heal & increaseMaxHealth by discarded
            let p = &mut state.players[who as usize];
            let act = p.active_idx as usize;
            let mut best_c = None;
            let mut best_missing = i8::MIN;
            for off in 0..MAX_CHARS {
                let c = (act + off) % MAX_CHARS;
                let ch = &p.characters[c];
                if ch.is_alive() {
                    let missing = ch.max_hp - ch.hp;
                    if missing > best_missing {
                        best_missing = missing;
                        best_c = Some(c);
                    }
                }
            }
            if let Some(c) = best_c {
                heal_char(reg, p, c, discarded as i8);
                p.characters[c].max_hp = p.characters[c].max_hp.saturating_add(discarded as i8);
                p.characters[c].hp = p.characters[c].hp.saturating_add(discarded as i8);
                trigger_on_damaged_or_healed_equip(reg, p, c);
            }
        }
        return;
    }
    if sdef.official_id == 15032 {
        // Venti SkywardSonnet (15032): 2 Anemo dmg + Stormzone01 (115032) if EmbraceOfWinds (215031) equipped, else Stormzone (115031)
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Anemo,
            2,
            sdef.skill_type,
        );
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        let has_eow = p.characters[act_i].talent_idx != INVALID_DEF
            && reg.cards[p.characters[act_i].talent_idx as usize].official_id == 215031;
        let (add_id, conflict_id) = if has_eow {
            (115032, 115031)
        } else {
            (115031, 115032)
        };
        if let Some(cpos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == conflict_id)
        {
            p.combat_statuses.remove(cpos);
            recompute_listen_mask(reg, p);
        }
        if let Some(sidx) = reg.find_status_idx(add_id) {
            add_combat_status(reg, p, sidx);
        }
        return;
    }
    if sdef.official_id == 21012 {
        // Fatui Cryo Cicin Mage MistySummons (21012): if CicinsColdGlare (221011) equipped and
        // CryoCicins (121011) already has usage >= 2, flag overflow (round_used = 1) for +2 Cryo after skill.
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        let has_cg = p.characters[act_i].talent_idx != INVALID_DEF
            && reg.cards[p.characters[act_i].talent_idx as usize].official_id == 221011;
        if has_cg
            && let Some(sm) = p
                .summons
                .iter_mut()
                .find(|s| reg.summons[s.def_idx as usize].official_id == 121011 && s.usage >= 2)
        {
            sm.round_used = 1;
        }
    }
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
    if sdef.official_id == 16074 {
        // Yun Jin SpearFlourish (16074): dispose ShieldOfSwirlingClouds (116071), deal 2 Geo (Elemental skill)
        let act_i = state.players[who as usize].active_idx as usize;
        if let Some(pos) = state.players[who as usize].characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 116071)
        {
            state.players[who as usize].characters[act_i]
                .statuses
                .remove(pos);
            recompute_listen_mask(reg, &mut state.players[who as usize]);
        }
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Geo,
            2,
            SkillType::Elemental,
        );
        return;
    }
    if sdef.official_id == 26045 || sdef.official_id == 26047 {
        // Black Serpent Knight: Rockbreaker Ax GreataxeStrike (26045) & MastersStrike (26047): 3 Geo Burst skill
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Geo,
            3,
            SkillType::Burst,
        );
        return;
    }
    if sdef.official_id == 21052 {
        // Wayward Hermetic Spiritspeaker RadianceInFlux (21052): 1 Cryo, insert RadiantHues (121051) into pile,
        // and selectAndPlay(randomSubset([221052..=221057], 3)) matching exact TS shuffleTail RNG sequence.
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Cryo,
            1,
            sdef.skill_type,
        );
        if let Some(rh_idx) = reg.find_card_idx(121051)
            && state.players[who as usize].pile.len() < MAX_PILE
        {
            state.players[who as usize].pile.push(rh_idx);
        }
        let mut pool: [u32; 6] = [221052, 221053, 221054, 221055, 221056, 221057];
        for i in (3..6).rev() {
            let j = state.rng.next_bound(i + 1);
            pool.swap(i, j);
        }
        if let Some(sidx) = reg.find_status_idx(pool[3]) {
            add_combat_status(reg, &mut state.players[who as usize], sidx);
        }
        return;
    }
    if sdef.official_id == 12142 {
        // Mualani SurfsharkWavebreaker (12142): equip BiteyShark (112142) + gain 2 Nightsoul (112141)
        let act_i = state.players[who as usize].active_idx as usize;
        if let Some(bs_idx) = reg.find_card_idx(112142) {
            state.players[who as usize].characters[act_i].technique_idx = bs_idx;
        }
        if let Some(ns_idx) = reg.find_status_idx(112141) {
            add_char_status(reg, &mut state.players[who as usize], act_i, ns_idx);
            add_char_status(reg, &mut state.players[who as usize], act_i, ns_idx);
        }
        recompute_listen_mask(reg, &mut state.players[who as usize]);
        return;
    }
    if sdef.official_id == 16082 {
        // Navia CeremonialCrystalshot (16082): GeoInfusion (116084), deal 3 + shrapnels (max 5) Geo, discard them & draw same count
        let act_i = state.players[who as usize].active_idx as usize;
        if let Some(gi_idx) = reg.find_status_idx(116084) {
            add_char_status(reg, &mut state.players[who as usize], act_i, gi_idx);
        }
        let mut shrapnel_cnt = 0usize;
        for h in state.players[who as usize].hands.iter() {
            if reg.cards[h.def_idx as usize].official_id == 116081 && shrapnel_cnt < 5 {
                shrapnel_cnt += 1;
            }
        }
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Geo,
            3 + shrapnel_cnt as i8,
            sdef.skill_type,
        );
        let mut discarded = 0usize;
        let mut hi = 0usize;
        while hi < state.players[who as usize].hands.len() && discarded < shrapnel_cnt {
            if reg.cards[state.players[who as usize].hands.as_slice()[hi].def_idx as usize]
                .official_id
                == 116081
            {
                let rem = state.players[who as usize].hands.remove(hi);
                on_card_discarded(reg, state, who, rem);
                discarded += 1;
            } else {
                hi += 1;
            }
        }
        if discarded > 0 {
            draw_cards_with_triggers(reg, state, who, discarded);
        }
        return;
    }
    if sdef.official_id == 17063 {
        // Alhaitham ParticularFieldFettersOfPhenomena (17063): consume ChisellightMirror (117061) duration d ->
        // deal 4 + d Dendro; if d >= 1 && talent 217061 -> duration 3 & draw 1; else if d < 3 -> duration 3 - d
        let act_i = state.players[who as usize].active_idx as usize;
        let d = if let Some(mpos) = state.players[who as usize].characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 117061)
        {
            let dur = state.players[who as usize].characters[act_i]
                .statuses
                .remove(mpos)
                .duration;
            recompute_listen_mask(reg, &mut state.players[who as usize]);
            dur
        } else {
            0
        };
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Dendro,
            4 + d as i8,
            sdef.skill_type,
        );
        let has_t = state.players[who as usize].characters[act_i].talent_idx != INVALID_DEF
            && reg.cards[state.players[who as usize].characters[act_i].talent_idx as usize]
                .official_id
                == 217061;
        if d >= 1 && has_t {
            if let Some(m_idx) = reg.find_status_idx(117061) {
                add_char_status(reg, &mut state.players[who as usize], act_i, m_idx);
                for st in state.players[who as usize].characters[act_i]
                    .statuses
                    .iter_mut()
                {
                    if st.def_idx == m_idx {
                        st.duration = 3;
                    }
                }
            }
            draw_cards_with_triggers(reg, state, who, 1);
        } else if d < 3
            && let Some(m_idx) = reg.find_status_idx(117061)
        {
            add_char_status(reg, &mut state.players[who as usize], act_i, m_idx);
            for st in state.players[who as usize].characters[act_i]
                .statuses
                .iter_mut()
            {
                if st.def_idx == m_idx {
                    st.duration = 3 - d;
                }
            }
        }
        return;
    }
    if sdef.official_id == 22012 || sdef.official_id == 22013 {
        // Rhodeia OceanidMimicSummoning (22012) & TheMyriadWilds (22013): summon 1 or 2 random missing mimics
        let times = if sdef.official_id == 22013 { 2 } else { 1 };
        const MIMICS: [u32; 3] = [122011, 122012, 122013];
        for _ in 0..times {
            let mut rest = [0u32; 3];
            let mut n = 0usize;
            for &mid in &MIMICS {
                if !state.players[who as usize]
                    .summons
                    .iter()
                    .any(|sm| reg.summons[sm.def_idx as usize].official_id == mid)
                {
                    rest[n] = mid;
                    n += 1;
                }
            }
            let picked = if n > 0 {
                rest[state.rng.next_bound(n)]
            } else {
                MIMICS[state.rng.next_bound(3)]
            };
            if let Some(sidx) = reg.find_summon_idx(picked) {
                add_summon(reg, &mut state.players[who as usize], sidx);
                on_summon_entered(reg, state, who);
            }
        }
        return;
    }
    if sdef.official_id == 22014 {
        // Rhodeia TideAndTorrent (22014): 4 + my summons Hydro; with talent 222011 -> +1 usage to all summons
        let scnt = state.players[who as usize].summons.len() as i8;
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Hydro,
            4 + scnt,
            sdef.skill_type,
        );
        let has_t = {
            let act = state.players[who as usize].active();
            act.talent_idx != INVALID_DEF
                && reg.cards[act.talent_idx as usize].official_id == 222011
        };
        if has_t {
            for sm in state.players[who as usize].summons.iter_mut() {
                sm.usage = sm.usage.saturating_add(1);
            }
        }
        return;
    }
    if sdef.official_id == 24022 {
        // Thunder Manifestation StrifefulLightning (24022): target enemy with LightningRod (124022) if any, else opp active
        let opp_p = &state.players[opp as usize];
        let def_idx = opp_p
            .characters
            .iter()
            .position(|ch| {
                ch.is_alive()
                    && ch
                        .statuses
                        .iter()
                        .any(|st| reg.statuses[st.def_idx as usize].official_id == 124022)
            })
            .unwrap_or(opp_p.active_idx as usize);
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
        return;
    }
    if sdef.official_id == 12104 {
        // Neuvillette EquitableJudgment (12104): if hp >= 6 deal 3 Hydro + 1 Piercing self, else 2 Hydro
        let act_i = state.players[who as usize].active_idx as usize;
        let def_idx = state.players[opp as usize].active_idx as usize;
        if state.players[who as usize].characters[act_i].hp >= 6 {
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Hydro,
                3,
                sdef.skill_type,
            );
            apply_damage(
                reg,
                state,
                who,
                who,
                act_i,
                DamageType::Piercing,
                1,
                SkillType::Passive,
            );
        } else {
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Hydro,
                2,
                sdef.skill_type,
            );
        }
        return;
    }
    if sdef.official_id == 15061 {
        // Wanderer YuubanMeigen (15061): if Windfavored (115061) and opp.next exists, target opp.next
        let has_wf = state.players[who as usize]
            .active()
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 115061);
        let opp_p = &state.players[opp as usize];
        let def_idx = if has_wf {
            opp_p
                .next_alive_idx(opp_p.active_idx)
                .unwrap_or(opp_p.active_idx) as usize
        } else {
            opp_p.active_idx as usize
        };
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Anemo,
            1,
            sdef.skill_type,
        );
        return;
    }
    if sdef.official_id == 15063 {
        // Wanderer KyougenFiveCeremonialPlays (15063): if Windfavored (115061) -> dispose & deal 8 Anemo, else 7 Anemo
        let act_i = state.players[who as usize].active_idx as usize;
        let dmg_val = if let Some(wpos) = state.players[who as usize].characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 115061)
        {
            state.players[who as usize].characters[act_i]
                .statuses
                .remove(wpos);
            recompute_listen_mask(reg, &mut state.players[who as usize]);
            8
        } else {
            7
        };
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Anemo,
            dmg_val,
            sdef.skill_type,
        );
        return;
    }
    if sdef.official_id == 23052 || sdef.official_id == 23053 {
        // Lord of Eroded Primal Fire ErodedFlamingFeathers (23052) & SeveringPrimalFire (23053)
        let act_i = state.players[who as usize].active_idx as usize;
        if sdef.official_id == 23052 {
            let def_idx = state.players[opp as usize].active_idx as usize;
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Pyro,
                3,
                sdef.skill_type,
            );
            if let Some(cidx) = state.players[who as usize].pile.pop() {
                on_pile_card_discarded(reg, state, who, cidx);
            }
        } else {
            let layer = state.players[who as usize].characters[act_i]
                .statuses
                .iter()
                .find(|st| reg.statuses[st.def_idx as usize].official_id == 123051)
                .map_or(0i8, |st| st.usage as i8);
            let opp_a = state.players[opp as usize].active_idx as usize;
            for c in 0..MAX_CHARS {
                if c != opp_a && state.players[opp as usize].characters[c].is_alive() {
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        c,
                        DamageType::Piercing,
                        layer + 1,
                        SkillType::Passive,
                    );
                }
            }
            apply_damage(
                reg,
                state,
                who,
                opp,
                opp_a,
                DamageType::Pyro,
                1,
                sdef.skill_type,
            );
            for pl in [who, opp] {
                for _ in 0..3 {
                    if let Some(cidx) = state.players[pl as usize].pile.pop() {
                        on_pile_card_discarded(reg, state, pl, cidx);
                    }
                }
            }
            if let Some(res_idx) = reg.find_status_idx(123051) {
                add_char_status(reg, &mut state.players[who as usize], act_i, res_idx);
            }
        }
        return;
    }
    if sdef.official_id == 14054 {
        // Beidou Wavestrider (14054): dispose TidecallerSurfEmbrace (114051), deal 3 Electro
        let act_i = state.players[who as usize].active_idx as usize;
        if let Some(pos) = state.players[who as usize].characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 114051)
        {
            state.players[who as usize].characters[act_i]
                .statuses
                .remove(pos);
            recompute_listen_mask(reg, &mut state.players[who as usize]);
        }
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
        let has_ls = {
            let act = state.players[who as usize].active();
            act.talent_idx != INVALID_DEF
                && reg.cards[act.talent_idx as usize].official_id == 214051
        };
        if has_ls && let Some(sidx) = reg.find_status_idx(114052) {
            add_char_status(reg, &mut state.players[who as usize], act_i, sidx);
        }
        return;
    }
    if sdef.official_id == 13102 || sdef.official_id == 13104 {
        // Lyney PropArrow (13102) & WondrousTrickMiracleParade (13104): dmg + GrinmalkinHat + PropSurplus (113102)
        let dmg_val = if sdef.official_id == 13102 { 2 } else { 3 };
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Pyro,
            dmg_val,
            sdef.skill_type,
        );
        if let Some(hat_idx) = reg.find_summon_idx(113101) {
            add_summon(reg, &mut state.players[who as usize], hat_idx);
        }
        let act_i = state.players[who as usize].active_idx as usize;
        if let Some(ps_idx) = reg.find_status_idx(113102) {
            add_char_status(reg, &mut state.players[who as usize], act_i, ps_idx);
        }
        if sdef.official_id == 13102 && state.players[who as usize].characters[act_i].hp >= 6 {
            apply_damage(
                reg,
                state,
                who,
                who,
                act_i,
                DamageType::Piercing,
                1,
                SkillType::Passive,
            );
        }
        return;
    }
    if sdef.official_id == 13103 {
        // Lyney BewilderingLights (13103): 3 + PropSurplus Pyro dmg, then heal PropSurplus & dispose
        let act_i = state.players[who as usize].active_idx as usize;
        let surplus = state.players[who as usize].characters[act_i]
            .statuses
            .iter()
            .find(|st| reg.statuses[st.def_idx as usize].official_id == 113102)
            .map_or(0, |st| st.counter);
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Pyro,
            3 + surplus,
            sdef.skill_type,
        );
        if surplus > 0 {
            let p = &mut state.players[who as usize];
            if let Some(pos) = p.characters[act_i]
                .statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 113102)
            {
                p.characters[act_i].statuses.remove(pos);
                recompute_listen_mask(reg, p);
            }
            heal_char(reg, p, act_i, surplus);
        }
        return;
    }
    if sdef.official_id == 15082 {
        // Lynette EnigmaticFeint (15082): on 1st use/round if hp <= 8 -> heal 2 & OverawingAssault (115081);
        // on 2nd use/round with talent 215081 -> 5 Anemo + switch opp prev; else 3 Anemo.
        let act_i = state.players[who as usize].active_idx as usize;
        let count = state.players[who as usize].characters[act_i].elem_skill_used_round;
        state.players[who as usize].characters[act_i].elem_skill_used_round =
            count.saturating_add(1);
        if count == 0 && state.players[who as usize].characters[act_i].hp <= 8 {
            let p = &mut state.players[who as usize];
            p.characters[act_i].hp = (p.characters[act_i].hp + 2).min(p.characters[act_i].max_hp);
            trigger_on_damaged_or_healed_equip(reg, p, act_i);
            if let Some(oa_idx) = reg.find_status_idx(115081) {
                add_char_status(reg, p, act_i, oa_idx);
            }
        }
        let has_talent = {
            let act = state.players[who as usize].active();
            act.talent_idx != INVALID_DEF
                && reg.cards[act.talent_idx as usize].official_id == 215081
        };
        let def_idx = state.players[opp as usize].active_idx as usize;
        if count == 1 && has_talent {
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Anemo,
                5,
                sdef.skill_type,
            );
            let prev_opp = state.players[opp as usize].active_idx as usize;
            if let Some(prev) = state.players[opp as usize].prev_alive_idx(prev_opp as u8)
                && prev as usize != prev_opp
            {
                let op = &mut state.players[opp as usize];
                op.active_idx = prev;
                on_char_become_active(reg, op, prev as usize);
                fire_on_switch_active_hooks(reg, state, opp, prev_opp, prev as usize);
            }
        } else {
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Anemo,
                3,
                sdef.skill_type,
            );
        }
        return;
    }
    if sdef.official_id == 24062 {
        // Abyss Lector: Violet Lightning ShockOfTheEnigmaticAbyss (24062):
        // if opp.active has Electro aura -> lose 1 energy, first ally with energy < max gains 1; then 3 Electro
        let opp_act = state.players[opp as usize].active_idx as usize;
        let stolen = if state.players[opp as usize].characters[opp_act].aura == Aura::Electro
            && state.players[opp as usize].characters[opp_act].energy > 0
        {
            state.players[opp as usize].characters[opp_act].energy -= 1;
            true
        } else {
            false
        };
        if stolen {
            let p = &mut state.players[who as usize];
            let a = p.active_idx as usize;
            for off in 0..MAX_CHARS {
                let ch = &mut p.characters[(a + off) % MAX_CHARS];
                if ch.is_alive() && ch.energy < ch.max_energy {
                    ch.energy += 1;
                    break;
                }
            }
        }
        apply_damage(
            reg,
            state,
            who,
            opp,
            opp_act,
            DamageType::Electro,
            3,
            sdef.skill_type,
        );
        return;
    }
    if sdef.official_id == 26033 {
        // Golden Wolflord GoldenCankerbind (26033): 3 Geo + 1 Piercing standby + GoldenCorrosion (126031) on ALL opp chars
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Geo,
            3,
            sdef.skill_type,
        );
        for c in 0..MAX_CHARS {
            if c != def_idx && state.players[opp as usize].characters[c].is_alive() {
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
        if let Some(gc_idx) = reg.find_status_idx(126031) {
            let has_bc = state.players[who as usize].characters.iter().any(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 226031
            });
            let max_gc = if has_bc { 5 } else { 3 };
            for c in 0..MAX_CHARS {
                if state.players[opp as usize].characters[c].is_alive() {
                    add_char_status(reg, &mut state.players[opp as usize], c, gc_idx);
                    for st in state.players[opp as usize].characters[c]
                        .statuses
                        .iter_mut()
                    {
                        if st.def_idx == gc_idx && st.usage > max_gc {
                            st.usage = max_gc;
                        }
                    }
                }
            }
        }
        return;
    }
    if sdef.official_id == 27013 {
        // Jadeplume Terrorshroom FeatherSpreading (27013): 4 + vitality Dendro, reset vitality = 0
        let act_i = state.players[who as usize].active_idx as usize;
        let val = state.players[who as usize].characters[act_i]
            .statuses
            .iter()
            .find(|st| reg.statuses[st.def_idx as usize].official_id == 127011)
            .map_or(0, |st| st.counter);
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Dendro,
            4 + val,
            sdef.skill_type,
        );
        for st in state.players[who as usize].characters[act_i]
            .statuses
            .iter_mut()
        {
            if reg.statuses[st.def_idx as usize].official_id == 127011 {
                st.counter = 0;
                break;
            }
        }
        return;
    }
    if sdef.official_id == 11122 {
        // Freminet PressurizedFloe (11122): 2 Cryo; if PersTimer (111121) already present:
        // post-skill if level >= 3 deal 3 Physical; if level >= 2 dispose PersTimer. Else attach PersTimer.
        let act_i = state.players[who as usize].active_idx as usize;
        let existing_pos = state.players[who as usize].characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 111121);
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Cryo,
            2,
            sdef.skill_type,
        );
        if let Some(pos) = existing_pos {
            let level = state.players[who as usize].characters[act_i]
                .statuses
                .as_slice()
                .get(pos)
                .map_or(0, |st| st.counter);
            if level >= 3 {
                let def_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    def_idx,
                    DamageType::Physical,
                    3,
                    SkillType::Passive,
                );
            }
            if level >= 2
                && let Some(rpos) = state.players[who as usize].characters[act_i]
                    .statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 111121)
            {
                state.players[who as usize].characters[act_i]
                    .statuses
                    .remove(rpos);
                recompute_listen_mask(reg, &mut state.players[who as usize]);
            }
        } else if let Some(sidx) = reg.find_status_idx(111121) {
            add_char_status(reg, &mut state.players[who as usize], act_i, sidx);
        }
        return;
    }
    if sdef.official_id == 12091 {
        // Yelan StealthyBowshot (12091): if BreakthroughStatus (112091) usage >= 2, -2 usage, Hydro dmg, draw 1
        let mut is_break = false;
        let act_i = state.players[who as usize].active_idx as usize;
        for st in state.players[who as usize].characters[act_i]
            .statuses
            .iter_mut()
        {
            if reg.statuses[st.def_idx as usize].official_id == 112091 && st.usage >= 2 {
                st.usage -= 2;
                is_break = true;
                break;
            }
        }
        let def_idx = state.players[opp as usize].active_idx as usize;
        let dt = if is_break {
            DamageType::Hydro
        } else {
            DamageType::Physical
        };
        apply_damage(reg, state, who, opp, def_idx, dt, 2, sdef.skill_type);
        if is_break {
            draw_cards(&mut state.players[who as usize], 1);
        }
        return;
    }
    if sdef.official_id == 25025 {
        // Dvalin PerpetualCleansing (25025): 1 Anemo to opp.next (or opp.active if no standby), then prepare DvalinsSigh01 (125023)
        let target_c = state.players[opp as usize]
            .next_alive_idx(state.players[opp as usize].active_idx)
            .unwrap_or(state.players[opp as usize].active_idx) as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            target_c,
            DamageType::Anemo,
            1,
            sdef.skill_type,
        );
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        if let Some(ds_idx) = reg.find_status_idx(125023) {
            add_char_status(reg, p, act_i, ds_idx);
        }
        return;
    }
    if sdef.official_id == 25026 {
        // Dvalin UltimateCleansing (25026): 2 Anemo to opp.prev (or opp.active if no standby)
        let target_c = state.players[opp as usize]
            .prev_alive_idx(state.players[opp as usize].active_idx)
            .unwrap_or(state.players[opp as usize].active_idx) as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            target_c,
            DamageType::Anemo,
            2,
            sdef.skill_type,
        );
        return;
    }
    if sdef.official_id == 22042 {
        // All-Devouring Narwhal StarfallShower (22042): 1 + min((max_hp - 6)/3, 3) Hydro dmg, discard highest hand;
        // with LightlessFeeding (222041) (1/round), heal Narwhal by discarded card's current dice cost.
        let extra = ((state.players[who as usize].active().max_hp - 6).max(0) / 3).min(3);
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Hydro,
            1 + extra,
            sdef.skill_type,
        );
        let discarded_cost = if !state.players[who as usize].hands.is_empty() {
            let p = &mut state.players[who as usize];
            let mut best_i = 0usize;
            let mut best_c = i32::MIN;
            for (hi, h) in p.hands.iter().enumerate() {
                let eff = (i32::from(reg.cards[h.def_idx as usize].cost.total_dice())
                    + i32::from(h.cost_delta))
                .max(0);
                if eff > best_c {
                    best_c = eff;
                    best_i = hi;
                }
            }
            let hc = p.hands.remove(best_i);
            let rem_cost = (i32::from(reg.cards[hc.def_idx as usize].cost.total_dice())
                + i32::from(hc.cost_delta))
            .max(0) as u8;
            on_discard_or_tune_card(reg, p, rem_cost);
            Some(rem_cost)
        } else {
            None
        };
        if let Some(cost) = discarded_cost {
            let p = &mut state.players[who as usize];
            let act_i = p.active_idx as usize;
            if p.characters[act_i].is_alive()
                && p.characters[act_i].talent_idx != INVALID_DEF
                && reg.cards[p.characters[act_i].talent_idx as usize].official_id == 222041
                && p.characters[act_i].talent_round_used == 0
            {
                p.characters[act_i].talent_round_used = 1;
                if cost > 0 {
                    heal_char(reg, p, act_i, cost as i8);
                }
            }
        }
        return;
    }
    if sdef.official_id == 22052 {
        // Hydro Hilichurl Rogue SlashOfSurgingTides (22052): 3 Hydro; if any opp char has Frozen or
        // MistBubblePrison (122052) OR Frozen reaction occurred (even on critical KO), gain +1 energy (1/round).
        let def_idx = state.players[opp as usize].active_idx as usize;
        let pre_had_cryo = matches!(
            state.players[opp as usize].characters[def_idx].aura,
            Aura::Cryo | Aura::CryoDendro
        );
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Hydro,
            3,
            sdef.skill_type,
        );
        let opp_has_frozen_or_bubble = pre_had_cryo
            || state.players[opp as usize].characters.iter().any(|ch| {
                ch.is_alive()
                    && ch.statuses.iter().any(|st| {
                        let sid = reg.statuses[st.def_idx as usize].official_id;
                        sid == 106 || sid == 122052
                    })
            });
        if opp_has_frozen_or_bubble {
            let p = &mut state.players[who as usize];
            let act_i = p.active_idx as usize;
            if p.characters[act_i].is_alive() && p.characters[act_i].elem_skill_used_round == 0 {
                p.characters[act_i].elem_skill_used_round = 1;
                p.characters[act_i].energy =
                    (p.characters[act_i].energy + 1).min(p.characters[act_i].max_energy);
            }
        }
        return;
    }
    if sdef.official_id == 26022 {
        // Azhdaha AuraOfMajesty (26022): 3 Geo; if Crystallize triggered, transform to corresponding
        // elemental form & generate 1 die of that absorbed element; else attach StoneFacetsElementalCrystallization (126022).
        let def_idx = state.players[opp as usize].active_idx as usize;
        let pre_aura = state.players[opp as usize].characters[def_idx].aura;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Geo,
            3,
            sdef.skill_type,
        );
        let absorbed = match pre_aura {
            Aura::Cryo | Aura::CryoDendro => Some((6601u32, DiceType::Cryo)),
            Aura::Hydro => Some((6602u32, DiceType::Hydro)),
            Aura::Pyro => Some((6603u32, DiceType::Pyro)),
            Aura::Electro => Some((6604u32, DiceType::Electro)),
            _ => None,
        };
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        if let Some((form_id, die_t)) = absorbed {
            if let Some(fidx) = reg.find_character_idx(form_id) {
                p.characters[act_i].def_idx = fidx;
            }
            p.dice.add(die_t, 1);
            recompute_listen_mask(reg, p);
        } else if let Some(sf_idx) = reg.find_status_idx(126022) {
            add_char_status(reg, p, act_i, sf_idx);
        }
        return;
    }
    if sdef.official_id == 13132 {
        // Chevreuse ShortrangeRapidInterdictionFire (13132): 2 Pyro; if OverchargedBall (113131)
        // is in hand, discard 1 (triggers 1 Pyro to opp active) and heal myMostInjured by 1.
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Pyro,
            2,
            sdef.skill_type,
        );
        if let Some(hpos) = state.players[who as usize]
            .hands
            .iter()
            .position(|h| reg.cards[h.def_idx as usize].official_id == 113131)
        {
            let rem = state.players[who as usize].hands.remove(hpos);
            on_card_discarded(reg, state, who, rem);
            execute_ops(
                reg,
                state,
                who,
                0,
                &[EffectOp::HealMostInjured { value: 1 }],
                SkillType::Passive,
            );
        }
        return;
    }
    if sdef.official_id == 14092 {
        // Lisa Violet Arc (14092): if opp active has ConductiveLisa (114091), remove it & deal 2 + stacks Electro;
        // otherwise deal 2 Electro and apply ConductiveLisa (114091).
        let def_idx = state.players[opp as usize].active_idx as usize;
        let cond_stacks = if let Some(cpos) = state.players[opp as usize].characters[def_idx]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 114091)
        {
            let stacks = state.players[opp as usize].characters[def_idx]
                .statuses
                .remove(cpos)
                .counter;
            recompute_listen_mask(reg, &mut state.players[opp as usize]);
            Some(stacks)
        } else {
            None
        };
        let total_dmg = 2 + cond_stacks.unwrap_or(0);
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Electro,
            total_dmg,
            sdef.skill_type,
        );
        if cond_stacks.is_none()
            && state.players[opp as usize].characters[def_idx].is_alive()
            && let Some(c_idx) = reg.find_status_idx(114091)
        {
            add_char_status(reg, &mut state.players[opp as usize], def_idx, c_idx);
        }
        return;
    }
    if sdef.official_id == 11061 {
        // Eula FavoniusBladeworkEdel (11061): 2 Physical; gain 1 energy only if no LightfallSword (111062)
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Physical,
            2,
            sdef.skill_type,
        );
        let has_sword = state.players[who as usize]
            .summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 111062);
        if !has_sword {
            let act = state.players[who as usize].active_mut();
            if act.is_alive() && act.energy < act.max_energy {
                act.energy += 1;
            }
        }
        return;
    }
    if sdef.official_id == 11062 {
        // Eula IcetideVortex (11062): check Grimheart BEFORE damage; only add Grimheart if !hasHeart; +1 energy if no LightfallSword
        let act_i = state.players[who as usize].active_idx as usize;
        let has_heart = state.players[who as usize].characters[act_i]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 111061);
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Cryo,
            3,
            sdef.skill_type,
        );
        if !has_heart && let Some(gidx) = reg.find_status_idx(111061) {
            add_char_status(reg, &mut state.players[who as usize], act_i, gidx);
        }
        let has_sword = state.players[who as usize]
            .summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 111062);
        if !has_sword {
            let act = state.players[who as usize].active_mut();
            if act.is_alive() && act.energy < act.max_energy {
                act.energy += 1;
            }
        }
        return;
    }
    if sdef.official_id == 13073 {
        // Hu Tao SpiritSoother (13073): if hp <= 6 deal 5 Pyro & heal 3, else deal 4 Pyro & heal 2
        let low_hp = state.players[who as usize].active().hp <= 6;
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Pyro,
            if low_hp { 5 } else { 4 },
            sdef.skill_type,
        );
        let act_i = state.players[who as usize].active_idx as usize;
        let p = &mut state.players[who as usize];
        if p.characters[act_i].is_alive() {
            let heal = if low_hp { 3 } else { 2 };
            p.characters[act_i].hp =
                (p.characters[act_i].hp + heal).min(p.characters[act_i].max_hp);
            trigger_on_damaged_or_healed_equip(reg, p, act_i);
        }
        return;
    }
    if sdef.official_id == 13092 {
        // Dehya MoltenInferno (13092): if FierySanctumField (113093) already exists, deal 1 Pyro first
        let has_field = state.players[who as usize]
            .summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 113093);
        if has_field {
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
        if let Some(fidx) = reg.find_summon_idx(113093) {
            add_summon(reg, &mut state.players[who as usize], fidx);
        }
        return;
    }
    if sdef.official_id == 14082 {
        // Yae Miko YakanEvocationSesshouSakura (14082): if SesshouSakura (114081) already exists, atk -> 2
        if let Some(sidx) = reg.find_summon_idx(114081) {
            let existed = state.players[who as usize]
                .summons
                .iter()
                .any(|sm| sm.def_idx == sidx);
            add_summon(reg, &mut state.players[who as usize], sidx);
            if existed {
                for sm in state.players[who as usize].summons.iter_mut() {
                    if sm.def_idx == sidx {
                        sm.round_used = 2;
                    }
                }
            }
        }
        return;
    }
    if sdef.official_id == 15052 {
        // Kaedehara Kazuha Chihayaburu (15052): 1 Anemo, attach MidareRanzan* to caster based on pre_opp_aura, switch next
        let caster_i = state.players[who as usize].active_idx as usize;
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Anemo,
            1,
            sdef.skill_type,
        );
        let mr_id = match pre_opp_aura {
            Aura::Cryo | Aura::CryoDendro => 115053,
            Aura::Hydro => 115054,
            Aura::Pyro => 115055,
            Aura::Electro => 115056,
            _ => 115051,
        };
        if let Some(sidx) = reg.find_status_idx(mr_id) {
            add_char_status(reg, &mut state.players[who as usize], caster_i, sidx);
        }
        let prev_a = state.players[who as usize].active_idx as usize;
        if let Some(next) = state.players[who as usize].next_alive_idx(prev_a as u8) {
            let p = &mut state.players[who as usize];
            p.active_idx = next;
            on_char_become_active(reg, p, next as usize);
            fire_on_switch_active_hooks(reg, state, who, prev_a, next as usize);
        }
        return;
    }
    if sdef.official_id == 15122 {
        // Lan Yan SwallowwispPinionDance (15122): +2 SwallowwispShield, EfficientSwitch, 1 Anemo, +1 shield if Swirled
        if let Some(sidx) = reg.find_status_idx(115121) {
            add_combat_status(reg, &mut state.players[who as usize], sidx);
            add_combat_status(reg, &mut state.players[who as usize], sidx);
        }
        if let Some(es_idx) = reg.find_status_idx(169) {
            add_combat_status(reg, &mut state.players[who as usize], es_idx);
        }
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Anemo,
            1,
            sdef.skill_type,
        );
        if matches!(
            pre_opp_aura,
            Aura::Cryo | Aura::CryoDendro | Aura::Hydro | Aura::Pyro | Aura::Electro
        ) && let Some(sidx) = reg.find_status_idx(115121)
        {
            add_combat_status(reg, &mut state.players[who as usize], sidx);
        }
        return;
    }
    if sdef.official_id == 15123 {
        // Lan Yan LustrousMoonrise (15123): 3 Anemo + 2 SwallowwispShield
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Anemo,
            3,
            sdef.skill_type,
        );
        if let Some(sidx) = reg.find_status_idx(115121) {
            add_combat_status(reg, &mut state.players[who as usize], sidx);
            add_combat_status(reg, &mut state.players[who as usize], sidx);
        }
        return;
    }
    if sdef.official_id == 15162 {
        // Jahoda SavvyStrategySplittingTheSpoils (15162): 2 Anemo, AgileSwitch, switch next,
        // if any PurrloinedTreasureFlask* (115161..=115165) in hand -> -1 cost_delta on all; else create 115161.
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Anemo,
            2,
            sdef.skill_type,
        );
        if let Some(as_idx) = reg.find_status_idx(170) {
            add_combat_status(reg, &mut state.players[who as usize], as_idx);
        }
        let prev_a = state.players[who as usize].active_idx as usize;
        if let Some(next) = state.players[who as usize].next_alive_idx(prev_a as u8) {
            let p = &mut state.players[who as usize];
            p.active_idx = next;
            on_char_become_active(reg, p, next as usize);
            fire_on_switch_active_hooks(reg, state, who, prev_a, next as usize);
        }
        let p = &mut state.players[who as usize];
        let mut had_flask = false;
        for hc in p.hands.iter_mut() {
            if matches!(reg.cards[hc.def_idx as usize].official_id, 115161..=115165) {
                hc.cost_delta = hc.cost_delta.saturating_sub(1);
                had_flask = true;
            }
        }
        if !had_flask
            && p.hands.len() < MAX_HANDS
            && let Some(fidx) = reg.find_card_idx(115161)
        {
            p.hands.push(HandCard {
                def_idx: fidx,
                cost_delta: 0,
                conductive: 0,
            });
        }
        return;
    }
    if sdef.official_id == 14132 {
        // Sethos AncientRiteTheThunderingSands (14132): apply Electro to opp active, switch to next ally,
        // attach ThunderConvergence (114132) to caster (`:self`), NOT the newly switched-in ally.
        let caster_i = state.players[who as usize].active_idx as usize;
        execute_ops(
            reg,
            state,
            who,
            target_slot,
            &[
                EffectOp::ApplyAura {
                    dmg_type: DamageType::Electro,
                    on_opp: true,
                },
                EffectOp::SwitchNextMyChar,
            ],
            sdef.skill_type,
        );
        if let Some(tc_idx) = reg.find_status_idx(114132) {
            add_char_status(reg, &mut state.players[who as usize], caster_i, tc_idx);
        }
        return;
    }
    if sdef.official_id == 15133 {
        // Shikanoin Heizou WindmusterKick (15133): deal 4 Anemo, then attach only the WindmusterIris* matching pre_opp_aura.
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Anemo,
            4,
            sdef.skill_type,
        );
        let iris_id = match pre_opp_aura {
            Aura::Cryo | Aura::CryoDendro => Some(115133),
            Aura::Hydro => Some(115134),
            Aura::Pyro => Some(115135),
            Aura::Electro => Some(115136),
            _ => None,
        };
        if let Some(iid) = iris_id
            && state.players[opp as usize].characters[def_idx].is_alive()
            && let Some(sidx) = reg.find_status_idx(iid)
        {
            add_char_status(reg, &mut state.players[opp as usize], def_idx, sidx);
        }
        return;
    }
    if sdef.official_id == 12121 {
        // Furina Ousia SoloistsSolicitationOusia (12121): check CenterOfAttention (112116) BEFORE damage,
        // deal 2 Physical (CenterOfAttention +2 & Hydro infusion, Splendor heals BEFORE self-dmg),
        // then if had CenterOfAttention deal 1 Piercing to myLeastInjured.
        let act_i = state.players[who as usize].active_idx as usize;
        let has_ca = state.players[who as usize].characters[act_i]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 112116);
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            if has_ca {
                DamageType::Hydro
            } else {
                DamageType::Physical
            },
            2,
            sdef.skill_type,
        );
        if has_ca && !check_winner(state) {
            let p = &state.players[who as usize];
            let a = p.active_idx as usize;
            let mut best_c = None;
            let mut best_missing = i8::MAX;
            for off in 0..MAX_CHARS {
                let c = (a + off) % MAX_CHARS;
                let ch = &p.characters[c];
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
        }
        return;
    }
    if sdef.official_id == 24043 {
        // Fatui Electro Cicin Mage ThunderingShield (24043):
        // damage(Electro, 1), apply(Electro, self) [may trigger self-Overloaded switch!],
        // combatStatus(ElectroCicinShield 124042), characterStatus(SurgingThunderStatus 124043 on caster).
        let caster_i = state.players[who as usize].active_idx as usize;
        execute_ops(
            reg,
            state,
            who,
            target_slot,
            &[
                EffectOp::DamageActive {
                    dmg_type: DamageType::Electro,
                    value: 1,
                },
                EffectOp::ApplyAura {
                    dmg_type: DamageType::Electro,
                    on_opp: false,
                },
            ],
            sdef.skill_type,
        );
        if let Some(cs_idx) = reg.find_status_idx(124042) {
            add_combat_status(reg, &mut state.players[who as usize], cs_idx);
        }
        let still_active = state.players[who as usize].active_idx as usize == caster_i
            && state.players[who as usize].characters[caster_i].is_alive();
        if still_active {
            if let Some(st_idx) = reg.find_status_idx(124043) {
                add_char_status(reg, &mut state.players[who as usize], caster_i, st_idx);
            }
            // CollectiveOfPlenty (321028): on preparingSkill enter while on character -> +3 Exercise
            if state.players[who as usize]
                .supports
                .iter()
                .any(|sp| reg.cards[sp.def_idx as usize].official_id == 321028)
            {
                add_exercise(reg, &mut state.players[who as usize], caster_i, 3);
            }
        }
        // FruitsOfTrainingInEffect01 (303241): triggers on preparingSkill enter;
        // if preparation was interrupted (not still_active), ALL characters count as "other".
        trigger_fruits_of_training(
            reg,
            &mut state.players[who as usize],
            if still_active { Some(caster_i) } else { None },
        );
        return;
    }
    // Candace HeronStrike (12074) & Beidou Wavestrider (14054): dispose their guard shield before dealing damage
    if matches!(sdef.official_id, 12074 | 14054) {
        let shield_id = if sdef.official_id == 12074 {
            112071
        } else {
            114051
        };
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        if let Some(spos) = p.characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == shield_id)
        {
            p.characters[act_i].statuses.remove(spos);
            recompute_listen_mask(reg, p);
        }
    }
    if sdef.official_id == 15053 || sdef.official_id == 15033 {
        // Kazuha KazuhaSlash (15053 -> AutumnWhirlwind 115052) & Venti Wind'sGrandOde (15033 -> Stormeye 115034):
        // in official EventBatch, `on dealReaction` fires after `:summon(...)`, so a Swirl caused by the burst
        // immediately infuses the newly created summon.
        let pre_opp_aura = state.players[opp as usize].active().aura;
        let absorbed = match pre_opp_aura {
            Aura::Cryo | Aura::CryoDendro => 1u8,
            Aura::Hydro => 2,
            Aura::Pyro => 3,
            Aura::Electro => 4,
            _ => 0,
        };
        let (dmg_val, sm_id) = if sdef.official_id == 15053 {
            (1, 115052u32)
        } else {
            (2, 115034u32)
        };
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Anemo,
            dmg_val,
            sdef.skill_type,
        );
        if let Some(sm_idx) = reg.find_summon_idx(sm_id) {
            add_summon(reg, &mut state.players[who as usize], sm_idx);
            if absorbed != 0 {
                for sm in state.players[who as usize].summons.iter_mut() {
                    if sm.def_idx == sm_idx && sm.round_used == 0 {
                        sm.round_used = absorbed;
                        break;
                    }
                }
            }
            on_summon_entered(reg, state, who);
        }
        return;
    }
    if sdef.official_id == 21023 {
        // La Signora CarmineChrysalis (21023): 4 Cryo dmg, heal 2, dispose 121021 & transform 2102 -> 6301
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Cryo,
            4,
            sdef.skill_type,
        );
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        heal_char(reg, p, act_i, 2);
        if let Some(pos) = p.characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 121021)
        {
            p.characters[act_i].statuses.remove(pos);
            if let Some(cw_idx) = reg.find_character_idx(6301) {
                p.characters[act_i].def_idx = cw_idx;
            }
            recompute_listen_mask(reg, p);
        }
        return;
    }
    if sdef.official_id == 26053 {
        // Experimental Field Generator GravityApplicationFieldReduction (26053): 3 Geo dmg,
        // add LowGravityBackground (126051) & ShockBlast (126052), and ForceFieldManipulation (126054) to standby chars.
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Geo,
            3,
            sdef.skill_type,
        );
        for sid in [126051u32, 126052u32] {
            if let Some(sidx) = reg.find_status_idx(sid) {
                add_combat_status(reg, &mut state.players[who as usize], sidx);
            }
        }
        if let Some(ff_idx) = reg.find_status_idx(126054) {
            let act_i = state.players[who as usize].active_idx as usize;
            for c in 0..MAX_CHARS {
                if c != act_i && state.players[who as usize].characters[c].is_alive() {
                    add_char_status(reg, &mut state.players[who as usize], c, ff_idx);
                }
            }
        }
        return;
    }
    if sdef.official_id == 14083 {
        // Yae Miko GreatSecretArtTenkoKenshin (14083): 4 Electro dmg; if SesshouSakura (114081) on field,
        // dispose it, add TenkoThunderbolts (114083), and if talent 214081 equipped add RiteOfDispatch (114082).
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Electro,
            4,
            sdef.skill_type,
        );
        if let Some(spos) = state.players[who as usize]
            .summons
            .iter()
            .position(|sm| reg.summons[sm.def_idx as usize].official_id == 114081)
        {
            state.players[who as usize].summons.remove(spos);
            recompute_listen_mask(reg, &mut state.players[who as usize]);
            on_summon_disposed(reg, state, who, 114081);
            if let Some(tt_idx) = reg.find_status_idx(114083) {
                add_combat_status(reg, &mut state.players[who as usize], tt_idx);
            }
            let act_i = state.players[who as usize].active_idx as usize;
            let has_sss = state.players[who as usize].characters[act_i].talent_idx != INVALID_DEF
                && reg.cards[state.players[who as usize].characters[act_i].talent_idx as usize]
                    .official_id
                    == 214081;
            if has_sss && let Some(rd_idx) = reg.find_status_idx(114082) {
                add_char_status(reg, &mut state.players[who as usize], act_i, rd_idx);
            }
        }
        return;
    }
    if sdef.official_id == 13141 {
        // Arlecchino InvitationToABeheading (13141): 2 + opp_active BondOfLife (max 3), Pyro-infused if self has BondOfLife
        let act = state.players[who as usize].active();
        let self_has_bol = act
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 122);
        let def_idx = state.players[opp as usize].active_idx as usize;
        let opp_bol = state.players[opp as usize].characters[def_idx]
            .statuses
            .iter()
            .find(|st| reg.statuses[st.def_idx as usize].official_id == 122)
            .map_or(0, |st| st.usage.min(3) as i8);
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            if self_has_bol {
                DamageType::Pyro
            } else {
                DamageType::Physical
            },
            2 + opp_bol,
            sdef.skill_type,
        );
        return;
    }
    if sdef.official_id == 14033 {
        // Keqing StarwardSword (14033): 3 Piercing to opp standby, then 4 Electro to opp active.
        // Official EventBatch settles standby defeat AFTER Overloaded force-switch, so a standby
        // character hitting 0 HP from the piercing damage can still be force-switched in by Overloaded!
        let opp_active = state.players[opp as usize].active_idx as usize;
        let mut standby_zero = [false; MAX_CHARS];
        for c in 0..MAX_CHARS {
            if c != opp_active && state.players[opp as usize].characters[c].is_alive() {
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    c,
                    DamageType::Piercing,
                    3,
                    SkillType::Passive,
                );
                if state.players[opp as usize].characters[c].hp == 0
                    && !state.players[opp as usize].characters[c].alive
                {
                    state.players[opp as usize].characters[c].hp = 1;
                    state.players[opp as usize].characters[c].alive = true;
                    standby_zero[c] = true;
                }
            }
        }
        apply_damage(
            reg,
            state,
            who,
            opp,
            opp_active,
            DamageType::Electro,
            4,
            sdef.skill_type,
        );
        for (c, &was_zero) in standby_zero.iter().enumerate() {
            if was_zero {
                state.players[opp as usize].characters[c].hp = 0;
                state.players[opp as usize].characters[c].alive = false;
                state.players[opp as usize].characters[c].aura = Aura::None;
                state.players[opp as usize].characters[c].statuses.clear();
            }
        }
        recompute_listen_mask(reg, &mut state.players[opp as usize]);
        return;
    }
    if sdef.official_id == 13143 {
        // Arlecchino BalemoonRising (13143): 4 Pyro dmg, remove own BondOfLife (122) & heal by its usage
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Pyro,
            4,
            sdef.skill_type,
        );
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        if let Some(bol_pos) = p.characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 122)
        {
            let amt = p.characters[act_i].statuses.remove(bol_pos).usage as i8;
            recompute_listen_mask(reg, p);
            if amt > 0 && p.characters[act_i].is_alive() {
                let before = p.characters[act_i].hp;
                p.characters[act_i].hp =
                    (p.characters[act_i].hp + amt).min(p.characters[act_i].max_hp);
                if p.characters[act_i].hp > before {
                    trigger_on_damaged_or_healed_equip(reg, p, act_i);
                }
            }
        }
        return;
    }
    if sdef.official_id == 27053 {
        // Consecrated Fanged Beast SprawlingBlightedVines (27053): 4 Dendro dmg; if hand has
        // BonecrunchersEnergyBlock (124051), discard 1 and prepare SproutsOfTheBlightedRot (127051).
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Dendro,
            4,
            sdef.skill_type,
        );
        if let Some(hi) = state.players[who as usize]
            .hands
            .iter()
            .position(|h| reg.cards[h.def_idx as usize].official_id == 124051)
        {
            let rem = state.players[who as usize].hands.remove(hi);
            on_card_discarded(reg, state, who, rem);
            let act_i = state.players[who as usize].active_idx as usize;
            if state.players[who as usize].characters[act_i].is_alive()
                && let Some(st_idx) = reg.find_status_idx(127051)
            {
                add_char_status(reg, &mut state.players[who as usize], act_i, st_idx);
            }
        }
        return;
    }
    if sdef.official_id == 24053 {
        // Consecrated Scorpion ThunderboreBlast (24053): 3 Electro dmg, discard up to 3
        // BonecrunchersEnergyBlock (124051), and ONLY if > 0 discarded create ThunderboreTrap (124052)
        // on opponent with usage = discarded count (append max 3).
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
        let mut discarded = 0u8;
        let mut hi = 0usize;
        while hi < state.players[who as usize].hands.len() && discarded < 3 {
            if reg.cards[state.players[who as usize].hands.as_slice()[hi].def_idx as usize]
                .official_id
                == 124051
            {
                let rem = state.players[who as usize].hands.remove(hi);
                on_card_discarded(reg, state, who, rem);
                discarded += 1;
            } else {
                hi += 1;
            }
        }
        if discarded > 0
            && let Some(trap_idx) = reg.find_status_idx(124052)
        {
            for _ in 0..discarded {
                add_combat_status(reg, &mut state.players[opp as usize], trap_idx);
            }
        }
        return;
    }
    if sdef.official_id == 25033 {
        // Consecrated Flying Serpent ScattershotVortex (25033): count BonecrunchersEnergyBlock (124051),
        // stack = count / 2, deal 2 Anemo * 2^stack, then discard all 124051 from hand.
        let mut eb_count = 0u8;
        for h in state.players[who as usize].hands.iter() {
            if reg.cards[h.def_idx as usize].official_id == 124051 {
                eb_count += 1;
            }
        }
        let stack = eb_count / 2;
        if stack > 0
            && let Some(st_idx) = reg.find_status_idx(125031)
        {
            let act_i = state.players[who as usize].active_idx as usize;
            add_char_status(reg, &mut state.players[who as usize], act_i, st_idx);
            for st in state.players[who as usize].characters[act_i]
                .statuses
                .iter_mut()
            {
                if st.def_idx == st_idx {
                    st.counter = stack as i8;
                    break;
                }
            }
        }
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Anemo,
            2,
            sdef.skill_type,
        );
        let mut hi = 0usize;
        while hi < state.players[who as usize].hands.len() {
            if reg.cards[state.players[who as usize].hands.as_slice()[hi].def_idx as usize]
                .official_id
                == 124051
            {
                let rem = state.players[who as usize].hands.remove(hi);
                on_card_discarded(reg, state, who, rem);
            } else {
                hi += 1;
            }
        }
        return;
    }
    if sdef.official_id == 11165 {
        // Skirk01 HavocExtinction (11165): convert 2 non-Omni non-Cryo dice to Cryo,
        // then up to 2 times discard a random 0-cost hand card and gain +1 special_energy (max 7).
        convert_dice_to(reg, &mut state.players[who as usize], DiceType::Cryo, 2);
        for _ in 0..2 {
            let mut cands = [0usize; MAX_HANDS];
            let mut n = 0usize;
            for (idx, h) in state.players[who as usize].hands.iter().enumerate() {
                let eff = (i16::from(reg.cards[h.def_idx as usize].cost.total_dice())
                    + i16::from(h.cost_delta))
                .max(0);
                if eff == 0 {
                    cands[n] = idx;
                    n += 1;
                }
            }
            if n == 0 {
                break;
            }
            let pick = cands[state.rng.next_bound(n)];
            let rem = state.players[who as usize].hands.remove(pick);
            on_card_discarded(reg, state, who, rem);
            let act = state.players[who as usize].active_mut();
            act.special_energy = act.special_energy.saturating_add(1).min(7);
        }
        return;
    }
    if sdef.official_id == 17123 {
        // Nefer SacredVowTrueEyesPhantasm (17123): 4 + min(SeedsOfDeceit in hand, 2) Dendro dmg
        let deceit_count = state.players[who as usize]
            .hands
            .iter()
            .filter(|h| reg.cards[h.def_idx as usize].official_id == 117121)
            .count()
            .min(2) as i8;
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Dendro,
            4 + deceit_count,
            sdef.skill_type,
        );
        return;
    }
    if sdef.official_id == 17113 {
        // Lauma RunoAllHeartsBecomeTheBeatingMoon (17113): attach -1 cost_delta to randomSubset(myHandsNotFree, 3) + PaleHymn
        let mut cands = [0usize; MAX_HANDS];
        let mut n = 0usize;
        for (idx, h) in state.players[who as usize].hands.iter().enumerate() {
            let eff = i16::from(reg.cards[h.def_idx as usize].cost.total_dice())
                + i16::from(h.cost_delta);
            if eff > 0 {
                cands[n] = idx;
                n += 1;
            }
        }
        let take = n.min(3);
        let stop = n.saturating_sub(take);
        for i in (stop..n).rev() {
            let j = state.rng.next_bound(i + 1);
            cands.swap(i, j);
        }
        for &hand_i in &cands[stop..n] {
            if let Some(hc) = state.players[who as usize].hands.get_mut(hand_i) {
                hc.cost_delta = hc.cost_delta.saturating_sub(1);
            }
        }
        if let Some(ph_idx) = reg.find_status_idx(117112) {
            add_combat_status(reg, &mut state.players[who as usize], ph_idx);
        }
        return;
    }
    if sdef.official_id == 14182 && state.players[who as usize].active().elem_skill_used_round >= 2
    {
        // Flins AncientRiteArcaneLight (14182) 2nd+ cast per round: skip 1 Electro dmg & ManifestFlame
        return;
    }
    let citlali_e_will_react = sdef.official_id == 11142
        && !matches!(
            state.players[opp as usize].active().aura,
            Aura::None | Aura::Cryo | Aura::Dendro
        );
    let varesa_had_ns = sdef.official_id == 14152
        && reg.find_status_idx(114151).is_some_and(|ns_idx| {
            state.players[who as usize]
                .active()
                .statuses
                .iter()
                .any(|s| s.def_idx == ns_idx)
        });
    let eff_skill_type = if sdef.official_id == 14155 {
        SkillType::Burst
    } else {
        sdef.skill_type
    };
    execute_ops(reg, state, who, target_slot, sdef.ops, eff_skill_type);
    if citlali_e_will_react
        && (state.players[who as usize].special_flags & special_flag::HAS_CITLALI_ITZPAPA) != 0
    {
        trigger_citlali_nightsoul_gain(reg, state, who);
    }
    if sdef.official_id == 13152
        && (state.players[who as usize].special_flags & special_flag::HAS_CITLALI_ITZPAPA) != 0
    {
        // Mavuika TheNamedMoment (13152) performs selectAndCreateHandCard -> triggers Citlali 11144 on selectCard
        trigger_citlali_nightsoul_gain(reg, state, who);
    }
    if sdef.official_id == 12092 {
        // Yelan LingeringLifeline (12092): BreakthroughStatus (112091) +2 (max 3)
        let act_i = state.players[who as usize].active_idx as usize;
        for st in state.players[who as usize].characters[act_i]
            .statuses
            .iter_mut()
        {
            if reg.statuses[st.def_idx as usize].official_id == 112091 {
                st.usage = (st.usage + 2).min(3);
                break;
            }
        }
    } else if sdef.official_id == 14151
        && state.players[who as usize].plunging == PlungingStatus::Consumed
        && let Some(ns_idx) = reg.find_status_idx(114151)
    {
        // Varesa ByTheHorns plunging: gain 1 Nightsoul (max 2)
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        let existed = p.characters[act_i]
            .statuses
            .iter()
            .any(|s| s.def_idx == ns_idx);
        add_char_status(reg, p, act_i, ns_idx);
        if existed {
            for st in p.characters[act_i].statuses.iter_mut() {
                if st.def_idx == ns_idx {
                    st.counter = (st.counter + 1).min(2);
                }
            }
        }
    } else if sdef.official_id == 14152
        && varesa_had_ns
        && let Some(ns_idx) = reg.find_status_idx(114151)
    {
        for ch in &mut state.players[who as usize].characters {
            if ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1415 {
                for st in ch.statuses.iter_mut() {
                    if st.def_idx == ns_idx {
                        st.counter = (st.counter + 1).min(2);
                    }
                }
                break;
            }
        }
    }
    if sdef.official_id == 15112
        && let Some(cidx) = reg.find_card_idx(115112)
    {
        state.players[who as usize].active_mut().technique_idx = cidx;
    } else if sdef.official_id == 16102
        && let Some(cidx) = reg.find_card_idx(116102)
    {
        state.players[who as usize].active_mut().technique_idx = cidx;
    } else if sdef.official_id == 16111 {
        // Xilonen Ehecatl's Roar (16111): if in NightsoulsBlessing (116111), gain +1 Nightsoul (max 2)
        for st in state.players[who as usize].active_mut().statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id == 116111 {
                st.counter = (st.counter + 1).min(2);
                break;
            }
        }
    } else if sdef.official_id == 16112
        && let Some(cidx) = reg.find_card_idx(116112)
    {
        state.players[who as usize].active_mut().technique_idx = cidx;
    } else if sdef.official_id == 11143 {
        // Citlali Edict of Entwined Splendor (11143): if in NightsoulsBlessing (111141), gain +2 Nightsoul -> Itzpapa fires
        let mut hit_two = false;
        for st in state.players[who as usize].active_mut().statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id == 111141 {
                st.counter = (st.counter + 2).min(2);
                if st.counter == 2 {
                    hit_two = true;
                }
                break;
            }
        }
        if hit_two
            && (state.players[who as usize].special_flags & special_flag::HAS_CITLALI_ITZPAPA) != 0
        {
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
    if matches!(sdef.official_id, 16062 | 16063) {
        // Gorou RushingHoundSwiftAsTheWind (216061): draw 1 on Geo skill damage when GeneralsWarBanner (116061) is present (1/round)
        let fire_gorou = {
            let p = &mut state.players[who as usize];
            let has_banner = p
                .combat_statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 116061);
            if has_banner
                && let Some(gc) = p.characters.iter().position(|ch| {
                    ch.is_alive()
                        && ch.talent_idx != INVALID_DEF
                        && reg.cards[ch.talent_idx as usize].official_id == 216061
                        && ch.talent_round_used == 0
                })
            {
                p.characters[gc].talent_round_used = 1;
                true
            } else {
                false
            }
        };
        if fire_gorou {
            draw_cards_with_triggers(reg, state, who, 1);
        }
    }
    if sdef.official_id == SKILL_SUCROSE_BURST {
        // Chaotic Entropy (215011): Sucrose's Burst summons LargeWindSpirit01 (115012) instead of 115011
        let has_ce = state.players[who as usize].active().talent_idx != INVALID_DEF
            && reg.cards[state.players[who as usize].active().talent_idx as usize].official_id
                == 215011;
        if has_ce && let Some(lws01_idx) = reg.find_summon_idx(115012) {
            let p = &mut state.players[who as usize];
            if let Some(pos) = p.summons.iter().position(|sm| {
                reg.summons[sm.def_idx as usize].official_id == SUMMON_LARGE_WIND_SPIRIT
            }) {
                p.summons.remove(pos);
            }
            add_summon(reg, p, lws01_idx);
            recompute_listen_mask(reg, p);
        }
        // Large Wind Spirit (`115011` / `115012`) absorbs the element Swirled by Sucrose's Burst itself
        let absorbed = match pre_opp_aura {
            Aura::Cryo | Aura::CryoDendro => DamageType::Cryo as u8,
            Aura::Hydro => DamageType::Hydro as u8,
            Aura::Pyro => DamageType::Pyro as u8,
            Aura::Electro => DamageType::Electro as u8,
            _ => 0,
        };
        if absorbed != 0 {
            for sm in state.players[who as usize].summons.iter_mut() {
                if matches!(
                    reg.summons[sm.def_idx as usize].official_id,
                    SUMMON_LARGE_WIND_SPIRIT | 115012
                ) && sm.round_used == 0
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
                if dmg_type == DamageType::Physical && skill_type != SkillType::Passive {
                    let act = state.players[who as usize].active();
                    if reg.characters[act.def_idx as usize].official_id == 1314
                        && act
                            .statuses
                            .iter()
                            .any(|st| reg.statuses[st.def_idx as usize].official_id == 122)
                    {
                        dmg_type = DamageType::Pyro;
                    } else if act.talent_idx != INVALID_DEF
                        && reg.cards[act.talent_idx as usize].official_id == 217101
                    {
                        // Emilie MarcotteSillage (217101): Physical -> Dendro
                        dmg_type = DamageType::Dendro;
                    } else if act.statuses.iter().any(|st| {
                        reg.statuses[st.def_idx as usize].official_id == 114041 && st.counter >= 2
                    }) {
                        // Cyno PactswornPathclearer (114041): reliance >= 2 converts Physical to Electro
                        dmg_type = DamageType::Electro;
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
                        if dmg_type == DamageType::Physical {
                            let is_melee = (reg.characters[act.def_idx as usize].tags
                                & (crate::types::char_tag::SWORD
                                    | crate::types::char_tag::CLAYMORE
                                    | crate::types::char_tag::POLE))
                                != 0;
                            'cinfuse: for st in state.players[who as usize].combat_statuses.iter() {
                                let sid = reg.statuses[st.def_idx as usize].official_id;
                                if matches!(sid, 111041 | 111042 | 112072 | 112073) && !is_melee {
                                    continue;
                                }
                                for tr in reg.statuses[st.def_idx as usize].triggers {
                                    if let TriggerKind::InfuseNormal {
                                        dmg_type: infused,
                                        normal_only,
                                    } = *tr
                                        && (!normal_only || skill_type == SkillType::Normal)
                                    {
                                        dmg_type = infused;
                                        break 'cinfuse;
                                    }
                                }
                            }
                        }
                    }
                }
                let from_summon = (target_slot & 0x20) != 0;
                let target_idx = if (target_slot & 0x40) != 0 {
                    let s = (target_slot & 0x1F) as usize;
                    if (1..=MAX_CHARS).contains(&s) {
                        s - 1
                    } else {
                        state.players[opp as usize].active_idx as usize
                    }
                } else {
                    state.players[opp as usize].active_idx as usize
                };
                let mut bmask = if from_summon { 0x80u8 } else { 0u8 };
                apply_damage_batched(
                    reg, state, who, opp, target_idx, dmg_type, value, skill_type, &mut bmask,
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
            EffectOp::DamageOppNext { dmg_type, value } => {
                let opp_p = &state.players[opp as usize];
                let target_c = opp_p
                    .next_alive_idx(opp_p.active_idx)
                    .unwrap_or(opp_p.active_idx) as usize;
                apply_damage(reg, state, who, opp, target_c, dmg_type, value, skill_type);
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
                for c in 0..MAX_CHARS {
                    heal_char(reg, p, c, 1);
                }
                let has_le5 = p.characters.iter().any(|c| c.is_alive() && c.hp <= 5);
                if has_le5 {
                    let act = p.active_idx as usize;
                    let mut best_c = None;
                    let mut best_missing = i8::MIN;
                    for off in 0..MAX_CHARS {
                        let c = (act + off) % MAX_CHARS;
                        let ch = &p.characters[c];
                        if ch.is_alive() {
                            let missing = ch.max_hp - ch.hp;
                            if missing > best_missing {
                                best_missing = missing;
                                best_c = Some(c);
                            }
                        }
                    }
                    if let Some(c) = best_c {
                        heal_char(reg, p, c, 1);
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
            EffectOp::HealMostInjured { value } => {
                let p = &mut state.players[who as usize];
                let act = p.active_idx as usize;
                let mut best_c = None;
                let mut best_missing = i8::MIN;
                for off in 0..MAX_CHARS {
                    let c = (act + off) % MAX_CHARS;
                    let ch = &p.characters[c];
                    if ch.is_alive() {
                        let missing = ch.max_hp - ch.hp;
                        if missing > best_missing {
                            best_missing = missing;
                            best_c = Some(c);
                        }
                    }
                }
                if let Some(c) = best_c {
                    heal_char(reg, p, c, value);
                }
            }
            EffectOp::HealTarget { value } => {
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                heal_char(reg, p, idx, value);
            }
            EffectOp::HealAllMy { value } => {
                let p = &mut state.players[who as usize];
                for c in 0..MAX_CHARS {
                    heal_char(reg, p, c, value);
                }
            }
            EffectOp::HealStandby { value } => {
                let p = &mut state.players[who as usize];
                let act = p.active_idx as usize;
                for c in 0..MAX_CHARS {
                    if c != act {
                        heal_char(reg, p, c, value);
                    }
                }
            }
            EffectOp::HealSelfIfHpLe { value, max_hp } => {
                let p = &mut state.players[who as usize];
                let a = p.active_idx as usize;
                if p.characters[a].is_alive() && p.characters[a].hp <= max_hp {
                    heal_char(reg, p, a, value);
                }
            }
            EffectOp::DrawCards { count } => {
                draw_cards_with_triggers(reg, state, who, count as usize);
            }
            EffectOp::DrawOppCards { count } => {
                draw_cards_with_triggers(reg, state, opp, count as usize);
            }
            EffectOp::DrawUpTo {
                target,
                both_players,
            } => {
                let cur = state.players[who as usize].hands.len();
                if cur < target as usize {
                    draw_cards_with_triggers(reg, state, who, target as usize - cur);
                }
                if both_players {
                    let ocur = state.players[opp as usize].hands.len();
                    if ocur < target as usize {
                        draw_cards_with_triggers(reg, state, opp, target as usize - ocur);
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
                                cd.talent_char_id != 0 || cd.official_id == CARD_LIGHTNING_STILETTO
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
                notify_opp_generate_dice(reg, state, who, count);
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
                let has_ineffa =
                    (state.players[who as usize].special_flags & special_flag::HAS_INEFFA) != 0;
                for _ in 0..count {
                    let hlen = state.players[opp as usize].hands.len();
                    if hlen == 0 {
                        break;
                    }
                    let pick = state.rng.next_bound(hlen);
                    if let Some(hc) = state.players[opp as usize].hands.get_mut(pick) {
                        let layers = (hc.conductive & CONDUCTIVE_MASK)
                            .saturating_add(1)
                            .min(CONDUCTIVE_MASK);
                        let nt = (hc.conductive & NO_TUNING_BIT)
                            | if has_ineffa { NO_TUNING_BIT } else { 0 };
                        hc.conductive = layers | nt;
                        state.players[opp as usize].special_flags |=
                            special_flag::HAS_HAND_CONDUCTIVE;
                    }
                    if has_flins {
                        // Flins passive (14184): deal 1 piercing to opp's highest-HP alive char (active-first tie-break)
                        let opp_act = state.players[opp as usize].active_idx as usize;
                        let mut best_c = None;
                        let mut best_hp = i8::MIN;
                        for off in 0..MAX_CHARS {
                            let c = (opp_act + off) % MAX_CHARS;
                            let ch = &state.players[opp as usize].characters[c];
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
                    let existed = p.combat_statuses.iter().any(|s| s.def_idx == sidx);
                    add_combat_status(reg, p, sidx);
                    for st in p.combat_statuses.iter_mut() {
                        if st.def_idx == sidx {
                            st.counter = if existed {
                                st.counter.max(dmg_val)
                            } else {
                                dmg_val
                            };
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
                for off in 1..MAX_CHARS {
                    let i = (act + off) % MAX_CHARS;
                    let ch = &mut p.characters[i];
                    if ch.is_alive() && ch.energy < ch.max_energy {
                        ch.energy = (ch.energy + value).min(ch.max_energy);
                        break;
                    }
                }
            }
            EffectOp::GainFirstNotFullEnergy { value } => {
                let p = &mut state.players[who as usize];
                let act = p.active_idx as usize;
                for off in 0..MAX_CHARS {
                    let i = (act + off) % MAX_CHARS;
                    let ch = &mut p.characters[i];
                    if ch.is_alive() && ch.energy < ch.max_energy {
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
                let slot = target_slot & 0x7F;
                let tgt = if slot >= 1 && (slot as usize) <= MAX_CHARS {
                    (slot - 1) as usize
                } else {
                    state.players[who as usize].active_idx as usize
                };
                let ch = state.players[who as usize].characters[tgt];
                if ch.is_alive() && ch.hp >= min_hp {
                    apply_damage(
                        reg,
                        state,
                        who,
                        who,
                        tgt,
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
                if reg.summons[resolved_idx as usize].official_id == 212 {
                    // Moondrift (212): if already present, effect (stored in round_used) += 1;
                    // at effect >= 3, deal 3 Geo to opp active & reset effect to 1.
                    let mut burst = false;
                    let existing = state.players[owner as usize]
                        .summons
                        .iter_mut()
                        .find(|sm| sm.def_idx == resolved_idx);
                    if let Some(sm) = existing {
                        let next_eff = sm.round_used.max(1).saturating_add(1);
                        if next_eff >= 3 {
                            sm.round_used = 1;
                            burst = true;
                        } else {
                            sm.round_used = next_eff;
                        }
                    } else {
                        add_summon(reg, &mut state.players[owner as usize], resolved_idx);
                        if let Some(sm) = state.players[owner as usize]
                            .summons
                            .iter_mut()
                            .find(|sm| sm.def_idx == resolved_idx)
                        {
                            sm.round_used = 1;
                        }
                        on_summon_entered(reg, state, owner);
                    }
                    if burst && !check_winner(state) {
                        let def_owner = owner ^ 1;
                        let def_idx = state.players[def_owner as usize].active_idx as usize;
                        apply_damage(
                            reg,
                            state,
                            owner,
                            def_owner,
                            def_idx,
                            DamageType::Geo,
                            3,
                            SkillType::Passive,
                        );
                    }
                    continue;
                }
                add_summon(reg, &mut state.players[owner as usize], resolved_idx);
                // Albedo BookOfBlindingLight (216042): on entityEnter(SolarIsotoma 116041), add SilverIsotoma (116042) & generate 1 random element die
                if reg.summons[resolved_idx as usize].official_id == 116041
                    && state.players[owner as usize].characters.iter().any(|ch| {
                        ch.is_alive()
                            && ch.talent_idx != INVALID_DEF
                            && reg.cards[ch.talent_idx as usize].official_id == 216042
                    })
                {
                    if let Some(si_idx) = reg.find_status_idx(116042) {
                        add_combat_status(reg, &mut state.players[owner as usize], si_idx);
                    }
                    let rand_dt = DiceType::from_idx(state.rng.next_bound(7) + 1);
                    state.players[owner as usize].dice.add(rand_dt, 1);
                }
                // Fatui Electro Cicin Mage ElectroCicin (124041) on selfEnter: add CrushingThunder (124044) to opp
                if reg.summons[resolved_idx as usize].official_id == 124041
                    && let Some(ct_idx) = reg.find_status_idx(124044)
                {
                    add_combat_status(reg, &mut state.players[(owner ^ 1) as usize], ct_idx);
                }
                on_summon_entered(reg, state, owner);
            }
            EffectOp::CreateSupport { card_idx, on_opp } => {
                let owner = if on_opp { opp } else { who };
                let p = &mut state.players[owner as usize];
                let cdef = &reg.cards[card_idx as usize];
                if cdef.official_id == 300006 {
                    // FlamesOfWar: at most 1 per side; caster's copy gains +1 spirit
                    let pos = p.supports.iter().position(|sp| sp.def_idx == card_idx);
                    if let Some(sp_idx) = pos {
                        if !on_opp && let Some(sp_mut) = p.supports.get_mut(sp_idx) {
                            sp_mut.counter = sp_mut.counter.saturating_add(1);
                        }
                    } else if p.supports.len() < MAX_SUPPORTS {
                        p.supports.push(SupportInst {
                            def_idx: card_idx,
                            usage: cdef.initial_usage,
                            round_used: 0,
                            counter: if on_opp { 0 } else { 1 },
                        });
                        recompute_listen_mask(reg, p);
                    }
                } else if p.supports.len() < MAX_SUPPORTS {
                    p.supports.push(SupportInst {
                        def_idx: card_idx,
                        usage: cdef.initial_usage,
                        round_used: 0,
                        counter: 0,
                    });
                    recompute_listen_mask(reg, p);
                }
            }
            EffectOp::DamageSelfActive { dmg_type, value } => {
                let slot = target_slot & 0x7F;
                let tgt = if slot >= 1 && (slot as usize) <= MAX_CHARS {
                    (slot - 1) as usize
                } else {
                    state.players[who as usize].active_idx as usize
                };
                if state.players[who as usize].characters[tgt].is_alive() {
                    apply_damage(
                        reg,
                        state,
                        who,
                        who,
                        tgt,
                        dmg_type,
                        value,
                        SkillType::Passive,
                    );
                }
            }
            EffectOp::AddCombatStatus { status_idx } => {
                let is_seamless_override = reg.statuses[status_idx as usize].official_id == 117053
                    && state.players[who as usize]
                        .combat_statuses
                        .iter()
                        .any(|st| st.def_idx == status_idx);
                add_combat_status(reg, &mut state.players[who as usize], status_idx);
                if is_seamless_override {
                    trigger_seamless_shield_proc(reg, state, who);
                }
                let enter_ops = reg.statuses[status_idx as usize].enter_ops;
                if !enter_ops.is_empty() {
                    execute_ops(reg, state, who, target_slot, enter_ops, SkillType::Passive);
                }
            }
            EffectOp::AddOppCombatStatus { status_idx } => {
                add_combat_status(reg, &mut state.players[opp as usize], status_idx);
                let enter_ops = reg.statuses[status_idx as usize].enter_ops;
                if !enter_ops.is_empty() {
                    execute_ops(reg, state, opp, 0, enter_ops, SkillType::Passive);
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
                let prev = state.players[who as usize].active_idx as usize;
                let next_opt = state.players[who as usize].next_alive_idx(prev as u8);
                if let Some(next) = next_opt
                    && next as usize != prev
                {
                    let p = &mut state.players[who as usize];
                    p.active_idx = next;
                    p.plunging = PlungingStatus::Eligible;
                    on_char_become_active(reg, p, next as usize);
                    fire_on_switch_active_hooks(reg, state, who, prev, next as usize);
                }
            }
            EffectOp::ForceSwitchOpp { prev } => {
                let p = &mut state.players[opp as usize];
                let prev_a = p.active_idx as usize;
                let next_opt = if prev {
                    p.prev_alive_idx(p.active_idx)
                } else {
                    p.next_alive_idx(p.active_idx)
                };
                if let Some(next) = next_opt
                    && next as usize != prev_a
                {
                    p.active_idx = next;
                    p.plunging = PlungingStatus::Eligible;
                    on_char_become_active(reg, p, next as usize);
                    fire_on_switch_active_hooks(reg, state, opp, prev_a, next as usize);
                }
            }
            EffectOp::ApplyAura { dmg_type, on_opp } => {
                let target_owner = if on_opp { opp } else { who };
                let source_owner = target_owner ^ 1;
                let lunar = state.players[source_owner as usize].lunar_flags;
                let act_idx = if !on_opp && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS
                {
                    (target_slot - 1) as usize
                } else {
                    state.players[target_owner as usize].active_idx as usize
                };
                if state.players[target_owner as usize].characters[act_idx].is_alive() {
                    let (new_aura, reaction) = resolve_reaction(
                        state.players[target_owner as usize].characters[act_idx].aura,
                        dmg_type,
                        lunar,
                    );
                    state.players[target_owner as usize].characters[act_idx].aura = new_aura;
                    match reaction {
                        Some(Reaction::Overloaded) => {
                            let is_active =
                                state.players[target_owner as usize].active_idx as usize == act_idx;
                            if is_active {
                                let prev_a = act_idx;
                                let next_opt = state.players[target_owner as usize]
                                    .next_alive_idx(prev_a as u8);
                                if let Some(next) = next_opt
                                    && next as usize != prev_a
                                {
                                    let p = &mut state.players[target_owner as usize];
                                    // Dispose any preparingSkill status on switched-out character
                                    let mut si = 0;
                                    while si < p.characters[prev_a].statuses.len() {
                                        let sdef_idx =
                                            p.characters[prev_a].statuses.as_slice()[si].def_idx;
                                        if reg.statuses[sdef_idx as usize].prepare_skill_idx
                                            != INVALID_DEF
                                        {
                                            p.characters[prev_a].statuses.remove(si);
                                        } else {
                                            si += 1;
                                        }
                                    }
                                    p.active_idx = next;
                                    p.plunging = PlungingStatus::Eligible;
                                    on_char_become_active(reg, p, next as usize);
                                    recompute_listen_mask(reg, p);
                                    fire_on_switch_active_hooks(
                                        reg,
                                        state,
                                        target_owner,
                                        prev_a,
                                        next as usize,
                                    );
                                }
                            }
                        }
                        Some(Reaction::Frozen) => {
                            add_char_status(
                                reg,
                                &mut state.players[target_owner as usize],
                                act_idx,
                                reg.frozen_status_idx,
                            );
                        }
                        Some(Reaction::Bloom) => {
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
                        Some(Reaction::LunarElectroCharged) => {
                            if let Some(tc_idx) = reg.find_summon_idx(205) {
                                add_summon(reg, &mut state.players[source_owner as usize], tc_idx);
                            }
                            execute_ops(
                                reg,
                                state,
                                source_owner,
                                0,
                                &[EffectOp::AttachConductiveOppHand { count: 1 }],
                                SkillType::Passive,
                            );
                            if (state.players[source_owner as usize].special_flags
                                & special_flag::HAS_INEFFA)
                                != 0
                                && state.players[source_owner as usize].characters.iter().any(
                                    |ch| {
                                        ch.is_alive()
                                            && ch.talent_idx != INVALID_DEF
                                            && reg.cards[ch.talent_idx as usize].official_id
                                                == 214171
                                    },
                                )
                            {
                                let hlen = state.players[target_owner as usize].hands.len();
                                if hlen > 0 {
                                    let pick = state.rng.next_bound(hlen);
                                    if let Some(hc) =
                                        state.players[target_owner as usize].hands.get_mut(pick)
                                    {
                                        hc.cost_delta = hc.cost_delta.saturating_add(1);
                                    }
                                }
                            }
                            if (state.players[source_owner as usize].special_flags
                                & special_flag::HAS_COLUMBINA_TALENT)
                                != 0
                            {
                                let att = &mut state.players[source_owner as usize];
                                let mut grant = false;
                                for ch in &mut att.characters {
                                    if ch.is_alive()
                                        && ch.talent_idx != INVALID_DEF
                                        && reg.cards[ch.talent_idx as usize].official_id == 212171
                                        && ch.talent_round_used < 2
                                    {
                                        ch.talent_round_used += 1;
                                        grant = true;
                                        break;
                                    }
                                }
                                if grant {
                                    let a = att.active_idx as usize;
                                    for off in 0..MAX_CHARS {
                                        let ch = &mut att.characters[(a + off) % MAX_CHARS];
                                        if ch.is_alive() && ch.energy < ch.max_energy {
                                            ch.energy += 1;
                                            break;
                                        }
                                    }
                                }
                            }
                            trigger_gravity_interference(
                                reg,
                                state,
                                source_owner,
                                target_owner,
                                Reaction::LunarElectroCharged,
                            );
                        }
                        Some(Reaction::LunarBloom) => {
                            execute_ops(
                                reg,
                                state,
                                source_owner,
                                0,
                                &[EffectOp::AttachCostReductionRandomHand],
                                SkillType::Passive,
                            );
                            trigger_nefer_lunar_bloom(
                                reg,
                                &mut state.players[source_owner as usize],
                            );
                            trigger_gravity_interference(
                                reg,
                                state,
                                source_owner,
                                target_owner,
                                Reaction::LunarBloom,
                            );
                        }
                        _ => {}
                    }
                    if let Some(r) = reaction {
                        fire_reaction_blessing_supports(reg, &mut state.players[who as usize], r);
                        fire_post_reaction_passives(reg, state, who, target_owner, r);
                    }
                }
            }
            EffectOp::CreateHandCard { card_idx } => {
                let p = &mut state.players[who as usize];
                let cdef = &reg.cards[card_idx as usize];
                // Varka FourWindsAscensionStatus (115173) / AzureDevourStatus (115174): `on selfHandCardInserted, only`
                // disposes immediately and attaches 115175 / 115176 to Varka without staying in hand.
                if matches!(cdef.official_id, 115173 | 115174) {
                    let target_st_id = if cdef.official_id == 115173 {
                        115175
                    } else {
                        115176
                    };
                    if let Some(st_idx) = reg.find_status_idx(target_st_id)
                        && let Some(vc) = p.characters.iter().position(|ch| {
                            ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1517
                        })
                    {
                        add_char_status(reg, p, vc, st_idx);
                    }
                    continue;
                }
                let skip_dup = card_idx == reg.lightning_stiletto_card_idx
                    && p.hands.iter().any(|h| h.def_idx == card_idx);
                if !skip_dup && p.hands.len() < MAX_HANDS {
                    if cdef.official_id == 111161 {
                        p.special_flags |= special_flag::HAS_MUTUAL_MENTORSHIP;
                    }
                    // Illuga passive (16124): 1/round when a non-initial-pile card with cost > 0 enters hand -> -1 cost
                    let mut delta = 0i8;
                    if cdef.cost.total_dice() > 0 {
                        for ch in &mut p.characters {
                            if ch.is_alive()
                                && reg.characters[ch.def_idx as usize].official_id == 1612
                                && ch.elem_skill_used_round == 0
                            {
                                ch.elem_skill_used_round = 1;
                                delta = -1;
                                break;
                            }
                        }
                    }
                    p.hands.push(HandCard {
                        def_idx: card_idx,
                        cost_delta: delta,
                        conductive: NOT_IN_INITIAL_PILE_BIT,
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
                let cid = reg.cards[card_idx as usize].official_id;
                for _ in 0..count {
                    if p.pile.len() < MAX_PILE {
                        if cid == 112131 {
                            // Sigewinne LargeBolsteringBubblebalm: topIndex2
                            let pos = p.pile.len().saturating_sub(2);
                            p.pile.push(card_idx);
                            p.pile.as_mut_slice()[pos..].rotate_right(1);
                        } else {
                            p.pile.push(card_idx);
                        }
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
                            conductive: NOT_IN_INITIAL_PILE_BIT,
                        });
                    }
                }
            }
            EffectOp::TriggerSkill { skill_idx } => {
                let sdef = &reg.skills[skill_idx as usize];
                let p = &mut state.players[who as usize];
                let was_plunging = if p.plunging == PlungingStatus::Eligible {
                    p.plunging = PlungingStatus::Consumed;
                    true
                } else {
                    p.plunging = PlungingStatus::None;
                    false
                };
                let caster_char_idx = p.active_idx;
                let pre_combat_len =
                    ((p.characters[caster_char_idx as usize].statuses.len() & 0x0F) << 4)
                        | (p.combat_statuses.len() & 0x0F);
                execute_skill_body(reg, state, who, target_slot, sdef);
                state.players[who as usize].plunging = PlungingStatus::None;
                state.pending_post_skill = Some(PendingPostSkill {
                    caster: who,
                    caster_char_idx,
                    skill_type: sdef.skill_type,
                    gain_energy: sdef.gain_energy,
                    was_charged: false,
                    was_plunging,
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
                if p.characters[idx].is_alive() {
                    p.characters[idx].max_hp =
                        p.characters[idx].max_hp.saturating_add(value).min(30);
                    heal_char(reg, p, idx, value);
                }
            }
            EffectOp::DiscardLowestHand => {
                let rem_opt = {
                    let p = &mut state.players[who as usize];
                    if p.hands.is_empty() {
                        None
                    } else {
                        let mut best_i = 0usize;
                        let mut min_cost = u8::MAX;
                        for (i, h) in p.hands.iter().enumerate() {
                            let c = reg.cards[h.def_idx as usize].cost.total_dice();
                            if c < min_cost {
                                min_cost = c;
                                best_i = i;
                            }
                        }
                        Some(p.hands.remove(best_i))
                    }
                };
                if let Some(rem) = rem_opt {
                    on_card_discarded(reg, state, who, rem);
                }
            }
            EffectOp::DiscardHighestHand { count } => {
                if count == 255 {
                    let mut all = [HandCard::default(); MAX_HANDS];
                    let n = state.players[who as usize].hands.len();
                    for (i, &h) in state.players[who as usize].hands.iter().enumerate() {
                        all[i] = h;
                    }
                    state.players[who as usize].hands.clear();
                    for &rem in &all[..n] {
                        on_card_discarded(reg, state, who, rem);
                    }
                } else {
                    for _ in 0..count {
                        let rem_opt = {
                            let p = &mut state.players[who as usize];
                            if p.hands.is_empty() {
                                None
                            } else {
                                let mut best_i = 0usize;
                                let mut max_cost = 0i16;
                                for (i, h) in p.hands.iter().enumerate() {
                                    let c =
                                        i16::from(reg.cards[h.def_idx as usize].cost.total_dice())
                                            + i16::from(h.cost_delta);
                                    if i == 0 || c > max_cost {
                                        max_cost = c;
                                        best_i = i;
                                    }
                                }
                                Some(p.hands.remove(best_i))
                            }
                        };
                        if let Some(rem) = rem_opt {
                            on_card_discarded(reg, state, who, rem);
                        } else {
                            break;
                        }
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
                    let not_init = (hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0
                        || reg.cards[hc.def_idx as usize].is_token;
                    let entered = {
                        let mp = &mut state.players[who as usize];
                        if mp.hands.len() < MAX_HANDS {
                            mp.hands.push(hc);
                            true
                        } else {
                            false
                        }
                    };
                    if entered && not_init {
                        trigger_puff_pops_with_state(reg, state, who);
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
                let spot_pos = state.players[who as usize].supports.iter().position(|sp| {
                    matches!(
                        reg.cards[sp.def_idx as usize].official_id,
                        321032..=321034 | 321040 | 321042
                    )
                });
                if let Some(pos) = spot_pos {
                    let spot_id = reg.cards
                        [state.players[who as usize].supports.as_slice()[pos].def_idx as usize]
                        .official_id;
                    let new_exp = {
                        let sp = state.players[who as usize].supports.get_mut(pos).unwrap();
                        sp.counter = sp.counter.saturating_add(1);
                        sp.counter
                    };
                    // When exp >= 2, status `on adventure` (e.g. ChenyuBrewInEffect 303323) fires BEFORE the spot!
                    if new_exp >= 2 {
                        let p = &mut state.players[who as usize];
                        for c_idx in 0..MAX_CHARS {
                            if !p.characters[c_idx].is_alive() {
                                continue;
                            }
                            if let Some(bpos) = p.characters[c_idx].statuses.iter().position(|st| {
                                reg.statuses[st.def_idx as usize].official_id == 303323
                            }) {
                                let mut rem = false;
                                if let Some(st_mut) = p.characters[c_idx].statuses.get_mut(bpos) {
                                    st_mut.usage = st_mut.usage.saturating_sub(1);
                                    if st_mut.usage == 0 {
                                        rem = true;
                                    }
                                }
                                if rem {
                                    p.characters[c_idx].statuses.remove(bpos);
                                }
                                heal_char(reg, p, c_idx, 1);
                            }
                        }
                    }
                    if spot_id == 321032 {
                        // ChenyuVale: exp 2 -> 2x ChenyuBrew (333029), exp 4 -> 3x EfficientSwitch & AgileSwitch, exp 8 -> finish
                        if new_exp == 2
                            && let Some(cidx) = reg.find_card_idx(333029)
                        {
                            let p = &mut state.players[who as usize];
                            for _ in 0..2 {
                                if p.hands.len() < MAX_HANDS {
                                    p.hands.push(HandCard {
                                        def_idx: cidx,
                                        cost_delta: 0,
                                        conductive: 0,
                                    });
                                }
                            }
                        } else if new_exp == 4 {
                            let p = &mut state.players[who as usize];
                            for sid in [169u32, 170u32] {
                                if let Some(sidx) = reg.find_status_idx(sid) {
                                    for _ in 0..3 {
                                        add_combat_status(reg, p, sidx);
                                    }
                                }
                            }
                        } else if new_exp == 8 {
                            let p = &mut state.players[who as usize];
                            for ch in &mut p.characters {
                                if ch.is_alive() {
                                    ch.aura = Aura::Hydro;
                                }
                            }
                            p.supports.remove(pos);
                            if let Some(ac_idx) = reg.find_status_idx(171) {
                                add_combat_status(reg, p, ac_idx);
                            }
                            recompute_listen_mask(reg, p);
                        }
                    }
                    // ChenyuBrewInEffect (303323): on adventure -> heal 1 HP & consume usage (when exp < 2, runs after spot)
                    if new_exp < 2 {
                        let p = &mut state.players[who as usize];
                        for c_idx in 0..MAX_CHARS {
                            if !p.characters[c_idx].is_alive() {
                                continue;
                            }
                            if let Some(bpos) = p.characters[c_idx].statuses.iter().position(|st| {
                                reg.statuses[st.def_idx as usize].official_id == 303323
                            }) {
                                let mut rem = false;
                                if let Some(st_mut) = p.characters[c_idx].statuses.get_mut(bpos) {
                                    st_mut.usage = st_mut.usage.saturating_sub(1);
                                    if st_mut.usage == 0 {
                                        rem = true;
                                    }
                                }
                                if rem {
                                    p.characters[c_idx].statuses.remove(bpos);
                                }
                                heal_char(reg, p, c_idx, 1);
                            }
                        }
                    }
                } else if state.players[who as usize].supports.len() < MAX_SUPPORTS
                    && let Some(cidx) = reg.find_card_idx(321032)
                {
                    state.players[who as usize].supports.push(SupportInst {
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
                    let draw_n = if p.initial_talent_kinds() >= 4 {
                        2
                    } else if p.initial_talent_kinds() >= 2 {
                        1
                    } else {
                        0
                    };
                    for _ in 0..draw_n {
                        if p.hands.len() >= MAX_HANDS {
                            break;
                        }
                        if let Some(pos) = p
                            .pile
                            .iter()
                            .rposition(|&cidx| reg.cards[cidx as usize].talent_char_id != 0)
                        {
                            let cidx = p.pile.remove(pos);
                            p.hands.push(HandCard {
                                def_idx: cidx,
                                cost_delta: 0,
                                conductive: 0,
                            });
                        } else {
                            break;
                        }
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
                    let act = p.active_idx as usize;
                    let mut best_c = act;
                    let mut best_missing = -1i8;
                    for off in 0..MAX_CHARS {
                        let c = (act + off) % MAX_CHARS;
                        let ch = &p.characters[c];
                        if ch.is_alive() {
                            let m = ch.max_hp - ch.hp;
                            if m > best_missing {
                                best_missing = m;
                                best_c = c;
                            }
                        }
                    }
                    if p.characters[best_c].is_alive() {
                        heal_char(reg, p, best_c, 1);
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
                    let pre_combat_len = ((state.players[who as usize].characters
                        [caster_char_idx as usize]
                        .statuses
                        .len()
                        & 0x0F)
                        << 4)
                        | (state.players[who as usize].combat_statuses.len() & 0x0F);
                    execute_skill_body(reg, state, who, target_slot, sdef);
                    state.pending_post_skill = Some(PendingPostSkill {
                        caster: who,
                        caster_char_idx,
                        skill_type: sdef.skill_type,
                        gain_energy: sdef.gain_energy,
                        was_charged: false,
                        was_plunging: false,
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
                            let opp_had_shield_before_skill =
                                has_any_shield_or_barrier(reg, &state.players[(who ^ 1) as usize]);
                            execute_skill_body(reg, state, who, 0, sdef);
                            // Black Serpent Knight: Rockbreaker Ax passive (26044): if opp had shield/barrier before skill -> attach MightOfStone (126041)
                            if opp_had_shield_before_skill
                                && let Some(mos_idx) = reg.find_status_idx(126041)
                            {
                                for c in 0..MAX_CHARS {
                                    if state.players[who as usize].characters[c].is_alive()
                                        && reg.characters[state.players[who as usize].characters[c]
                                            .def_idx
                                            as usize]
                                            .official_id
                                            == 2604
                                    {
                                        add_char_status(
                                            reg,
                                            &mut state.players[who as usize],
                                            c,
                                            mos_idx,
                                        );
                                    }
                                }
                            }
                            state.pending_post_skill = Some(PendingPostSkill {
                                caster: who,
                                caster_char_idx: next,
                                skill_type: sdef.skill_type,
                                gain_energy: sdef.gain_energy,
                                was_charged: false,
                                was_plunging: true,
                                pre_combat_len: (((state.players[who as usize].characters
                                    [next as usize]
                                    .statuses
                                    .len()
                                    & 0x0F)
                                    << 4)
                                    | (pre_combat_len & 0x0F))
                                    as u8,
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
                    // Sethos PylonOfTheSojourningSunTemple (214131): on EnergyLost (1/round) -> +1 Energy
                    {
                        let act = state.players[who as usize].active_mut();
                        if act.talent_idx != INVALID_DEF
                            && reg.cards[act.talent_idx as usize].official_id == 214131
                            && act.talent_round_used == 0
                        {
                            act.talent_round_used += 1;
                            act.energy = (act.energy + 1).min(act.max_energy);
                        }
                    }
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
                // Heal most injured ally (starting from active_idx to match official $.macros.myMostInjured)
                let p = &mut state.players[who as usize];
                let act = p.active_idx as usize;
                let mut best_c = act;
                let mut best_missing = -1i8;
                for off in 0..MAX_CHARS {
                    let c = (act + off) % MAX_CHARS;
                    let ch = &p.characters[c];
                    if ch.is_alive() {
                        let missing = ch.max_hp - ch.hp;
                        if missing > best_missing {
                            best_missing = missing;
                            best_c = c;
                        }
                    }
                }
                if p.characters[best_c].is_alive() {
                    heal_char(reg, p, best_c, heal_amt);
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
                if (state.players[who as usize].special_flags & special_flag::HAS_CITLALI_ITZPAPA)
                    != 0
                {
                    trigger_citlali_nightsoul_gain(reg, state, who);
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
    let mut batch_damaged_mask = 0u8;
    apply_damage_batched(
        reg,
        state,
        attacker,
        defender,
        target_idx,
        dmg_type,
        base_value,
        skill_type,
        &mut batch_damaged_mask,
    );
}

#[allow(clippy::too_many_arguments)]
fn apply_damage_batched(
    reg: &Registry,
    state: &mut GameState,
    attacker: u8,
    defender: u8,
    target_idx: usize,
    mut dmg_type: DamageType,
    base_value: i8,
    skill_type: SkillType,
    batch_damaged_mask: &mut u8,
) {
    if !state.players[defender as usize].characters[target_idx].is_alive() {
        return;
    }
    let mut dmg = base_value;

    let target_aura = state.players[defender as usize].characters[target_idx].aura;
    let lunar = state.players[attacker as usize].lunar_flags;
    let (new_aura, reaction) = resolve_reaction(target_aura, dmg_type, lunar);
    let keep_hydro_lifeform = target_aura == Aura::Hydro
        && state.players[defender as usize].characters[target_idx]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 222062);
    state.players[defender as usize].characters[target_idx].aura = if keep_hydro_lifeform {
        Aura::Hydro
    } else {
        new_aura
    };

    if let Some(r) = reaction {
        dmg += reaction_bonus_damage(r);
        // Nahida ShrineOfMaya (117032) / ShrineOfMaya01 (117033): +1 dmg on any elemental reaction
        if state.players[attacker as usize]
            .combat_statuses
            .iter()
            .any(|st| {
                matches!(
                    reg.statuses[st.def_idx as usize].official_id,
                    117032 | 117033
                )
            })
        {
            dmg += 1;
        }
        if r == Reaction::Vaporize
            && let Some(mk_pos) = state.players[attacker as usize]
                .combat_statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 212033)
        {
            dmg += 2;
            let mut rem = false;
            if let Some(st_mut) = state.players[attacker as usize]
                .combat_statuses
                .get_mut(mk_pos)
            {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                state.players[attacker as usize]
                    .combat_statuses
                    .remove(mk_pos);
                recompute_listen_mask(reg, &mut state.players[attacker as usize]);
            }
        }
        // Fischl PhantasmalNocturne (214012): Electro-related reaction while Oz/Oz01 on field (3/round) -> +1 dmg
        if matches!(
            r,
            Reaction::Overloaded
                | Reaction::Superconduct
                | Reaction::ElectroCharged
                | Reaction::LunarElectroCharged
                | Reaction::Quicken
                | Reaction::SwirlElectro
                | Reaction::CrystallizeElectro
        ) && state.players[attacker as usize].summons.iter().any(|sm| {
            matches!(
                reg.summons[sm.def_idx as usize].official_id,
                114011 | 114012
            )
        }) {
            for ch in &mut state.players[attacker as usize].characters {
                if ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 214012
                    && ch.talent_round_used < 3
                {
                    ch.talent_round_used += 1;
                    dmg += 1;
                    break;
                }
            }
        }
        if r == Reaction::LunarElectroCharged
            && state.players[attacker as usize]
                .combat_statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 112171)
        {
            dmg += 2;
        }
        if r == Reaction::LunarBloom
            && let Some(ph_pos) = state.players[attacker as usize]
                .combat_statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 117112)
        {
            dmg += 1;
            let mut rem = false;
            if let Some(st_mut) = state.players[attacker as usize]
                .combat_statuses
                .get_mut(ph_pos)
            {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                state.players[attacker as usize]
                    .combat_statuses
                    .remove(ph_pos);
                recompute_listen_mask(reg, &mut state.players[attacker as usize]);
            }
        }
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

    let from_summon = (*batch_damaged_mask & 0x80) != 0;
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
            from_summon,
        );
    }

    // Tartaglia MeleeStance (112042): when hitting a target with Riptide (112043), +1 dmg & 1 Piercing to opp.next (2/round)
    let mut tartaglia_riptide_splash = false;
    if skill_type != SkillType::Passive
        && dmg_type != DamageType::Piercing
        && state.players[defender as usize].characters[target_idx]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 112043)
    {
        let att = &mut state.players[attacker as usize];
        let act_i = att.active_idx as usize;
        for st in att.characters[act_i].statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id == 112042 {
                dmg += 1;
                if st.round_used < 2 {
                    st.round_used += 1;
                    tartaglia_riptide_splash = true;
                }
                break;
            }
        }
    }
    if tartaglia_riptide_splash
        && let Some(next_c) = state.players[defender as usize].next_alive_idx(target_idx as u8)
    {
        apply_damage(
            reg,
            state,
            attacker,
            defender,
            next_c as usize,
            DamageType::Piercing,
            1,
            SkillType::Passive,
        );
    }

    // Hu Tao ParamitaPapilio (113071) Charged Attack: attach BloodBlossom (113072) to target
    if skill_type == SkillType::Normal
        && dmg_type == DamageType::Pyro
        && state.players[attacker as usize].can_charged
        && state.players[attacker as usize]
            .active()
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 113071)
        && let Some(bb_idx) = reg.find_status_idx(113072)
    {
        add_char_status(
            reg,
            &mut state.players[defender as usize],
            target_idx,
            bb_idx,
        );
    }

    // Faruzan ManifestGale (115091) Charged Attack: Physical -> Anemo, attach PressurizedCollapse (115092) to target, dispose
    if skill_type == SkillType::Normal && state.players[attacker as usize].can_charged {
        let att = &mut state.players[attacker as usize];
        let act_i = att.active_idx as usize;
        if let Some(mpos) = att.characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 115091)
        {
            att.characters[act_i].statuses.remove(mpos);
            recompute_listen_mask(reg, att);
            if dmg_type == DamageType::Physical {
                dmg_type = DamageType::Anemo;
            }
            if let Some(pc_idx) = reg.find_status_idx(115092) {
                let def_p = &mut state.players[defender as usize];
                for ch in &mut def_p.characters {
                    if let Some(old) = ch.statuses.iter().position(|st| st.def_idx == pc_idx) {
                        ch.statuses.remove(old);
                    }
                }
                add_char_status(reg, def_p, target_idx, pc_idx);
            }
        }
    }

    // Yanfei ScarletSeal (113081) Charged Attack: +2 dmg & consume 1 usage
    if skill_type == SkillType::Normal && state.players[attacker as usize].can_charged {
        let att = &mut state.players[attacker as usize];
        let act_i = att.active_idx as usize;
        if let Some(pos) = att.characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 113081)
        {
            dmg += 2;
            let mut rem = false;
            if let Some(st_mut) = att.characters[act_i].statuses.get_mut(pos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                att.characters[act_i].statuses.remove(pos);
                recompute_listen_mask(reg, att);
            }
            if att.characters[act_i].talent_idx != INVALID_DEF
                && reg.cards[att.characters[act_i].talent_idx as usize].official_id == 213081
            {
                draw_cards(att, 1);
            }
        }
    }

    // Klee Explosive Spark (113061/113062): +1 damage on Charged Attack (Normal with even pre-skill dice) & consume 1 usage
    if skill_type == SkillType::Normal
        && (state.players[attacker as usize].special_flags & special_flag::HAS_EXPLOSIVE_SPARK) != 0
        && state.players[attacker as usize].can_charged
    {
        let att = &mut state.players[attacker as usize];
        let act_i = att.active_idx as usize;
        if let Some(pos) = att.characters[act_i].statuses.iter().position(|st| {
            matches!(
                reg.statuses[st.def_idx as usize].official_id,
                113061 | 113062
            )
        }) {
            dmg += 1;
            let mut rem = false;
            if let Some(st_mut) = att.characters[act_i].statuses.get_mut(pos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                att.characters[act_i].statuses.remove(pos);
                recompute_listen_mask(reg, att);
            }
        }
    }

    // Xiao YakshasMask (115041): +2 damage on Plunging Attacks
    if state.players[attacker as usize].plunging == PlungingStatus::Consumed
        && skill_type == SkillType::Normal
        && state.players[attacker as usize]
            .active()
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 115041)
    {
        dmg += 2;
    }

    // Experimental Field Generator GravityField (226051): +1 damage on Plunging Attacks (Normal Attack only, 2/round)
    if state.players[attacker as usize].plunging == PlungingStatus::Consumed
        && skill_type == SkillType::Normal
    {
        let att = &mut state.players[attacker as usize];
        for ch in &mut att.characters {
            if ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 226051
                && ch.talent_round_used < 2
            {
                ch.talent_round_used += 1;
                dmg += 1;
                break;
            }
        }
    }

    // Lyney ConclusiveOvation (213101): Lyney (1310) skill damage +2 vs target with Pyro aura (1/round)
    if skill_type != SkillType::Passive && !from_summon && target_aura == Aura::Pyro {
        let att = &mut state.players[attacker as usize];
        let act_i = att.active_idx as usize;
        if reg.characters[att.characters[act_i].def_idx as usize].official_id == 1310
            && att.characters[act_i].talent_idx != INVALID_DEF
            && reg.cards[att.characters[act_i].talent_idx as usize].official_id == 213101
            && att.characters[act_i].talent_round_used == 0
        {
            att.characters[act_i].talent_round_used = 1;
            dmg += 2;
        }
    }

    // ElementalResonanceFerventFlamesInEffect (303132): +3 dmg once on Pyro-related skill reaction
    if skill_type != SkillType::Passive
        && let Some(r) = reaction
        && matches!(
            r,
            Reaction::Melt
                | Reaction::Vaporize
                | Reaction::Overloaded
                | Reaction::Burning
                | Reaction::SwirlPyro
                | Reaction::CrystallizePyro
        )
    {
        let att = &mut state.players[attacker as usize];
        let act_i = att.active_idx as usize;
        if let Some(fpos) = att.characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 303132)
        {
            dmg += 3;
            att.characters[act_i].statuses.remove(fpos);
            recompute_listen_mask(reg, att);
        }
    }

    // Furina CenterOfAttention (112116): Normal Attack -> Ousia (1212) +2 dmg & 1 Piercing to myLeastInjured; Pneuma (1211) heal standby 1
    if skill_type == SkillType::Normal {
        let act_i = state.players[attacker as usize].active_idx as usize;
        if let Some(ca_pos) = state.players[attacker as usize].characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 112116)
        {
            state.players[attacker as usize].characters[act_i]
                .statuses
                .remove(ca_pos);
            recompute_listen_mask(reg, &mut state.players[attacker as usize]);
            let cid = reg.characters
                [state.players[attacker as usize].characters[act_i].def_idx as usize]
                .official_id;
            if cid == 1212 {
                dmg += 2;
            } else if cid == 1211 {
                let p = &mut state.players[attacker as usize];
                for c in 0..MAX_CHARS {
                    if c != act_i && p.characters[c].is_alive() {
                        heal_char(reg, p, c, 1);
                    }
                }
            }
        }
    }

    // Albedo Descent of Divinity (216041) + Solar Isotoma (116041): +1 damage on Plunging Attacks
    // (includes Varesa forcePlunging prepared burst 14155 whose generated skill_type is Passive)
    if state.players[attacker as usize].plunging == PlungingStatus::Consumed
        && (state.players[attacker as usize].special_flags
            & (special_flag::HAS_ALBEDO_TALENT | special_flag::HAS_SOLAR_ISOTOMA))
            == (special_flag::HAS_ALBEDO_TALENT | special_flag::HAS_SOLAR_ISOTOMA)
    {
        dmg += 1;
    }

    // Mizuki talent YourEchoIMeetInDreams (215141): +1 Cryo/Hydro/Pyro/Electro damage while active (2/round, incl. Swirl)
    if matches!(
        dmg_type,
        DamageType::Cryo | DamageType::Hydro | DamageType::Pyro | DamageType::Electro
    ) {
        let att = &mut state.players[attacker as usize];
        let act_i = att.active_idx as usize;
        let t_idx = att.characters[act_i].talent_idx;
        if t_idx != INVALID_DEF
            && reg.cards[t_idx as usize].official_id == 215141
            && att.characters[act_i].is_alive()
            && att.characters[act_i].talent_round_used < 2
        {
            att.characters[act_i].talent_round_used += 1;
            dmg += 1;
        }
    }

    // Chiori doll FightingWithHerEyesShutTamoto (116095): +1 Geo dmg for Chiori & dolls (2/round)
    if dmg_type == DamageType::Geo {
        let att = &mut state.players[attacker as usize];
        let is_chiori_or_doll = skill_type == SkillType::Passive
            || reg.characters[att.active().def_idx as usize].official_id == 1609;
        if is_chiori_or_doll {
            for sm in att.summons.iter_mut() {
                if reg.summons[sm.def_idx as usize].official_id == 116095 && sm.round_used < 2 {
                    sm.round_used += 1;
                    dmg += 1;
                    break;
                }
            }
        }
    }

    // PortablePowerSaw (311309) `on increaseSkillDamage`: if stoic > 0, +1 dmg & draw stoic cards & clear stoic
    if skill_type != SkillType::Passive && dmg_type != DamageType::Piercing {
        let act_i = state.players[attacker as usize].active_idx as usize;
        let ch = &mut state.players[attacker as usize].characters[act_i];
        if ch.is_alive()
            && ch.weapon_idx != INVALID_DEF
            && reg.cards[ch.weapon_idx as usize].official_id == 311309
        {
            let stoic = (ch.weapon_round_used >> 4) as usize;
            if stoic > 0 {
                ch.weapon_round_used &= 0x0F;
                dmg += 1;
                draw_cards_with_triggers(reg, state, attacker, stoic);
            }
        }
    }

    // Splendor of Tranquil Waters (311508) `on increaseSkillDamage`: Normal Attack, lake >= 12 (1/round) ->
    // lake -= 12, +1 dmg, heal self 1 (BEFORE Furina Ousia's post-attack self-damage!)
    if skill_type == SkillType::Normal && dmg_type != DamageType::Piercing {
        let act_i = state.players[attacker as usize].active_idx as usize;
        let fire_splendor = {
            let ch = &mut state.players[attacker as usize].characters[act_i];
            if ch.is_alive()
                && ch.weapon_idx != INVALID_DEF
                && reg.cards[ch.weapon_idx as usize].official_id == 311508
                && (ch.weapon_round_used >> 1) >= 12
                && (ch.weapon_round_used & 1) == 0
            {
                let rem = (ch.weapon_round_used >> 1) - 12;
                ch.weapon_round_used = (rem << 1) | 1;
                true
            } else {
                false
            }
        };
        if fire_splendor {
            dmg += 1;
            heal_char(reg, &mut state.players[attacker as usize], act_i, 1);
        }
    }

    // Exercise (301025) `on increaseSkillDamage`: when layer == 5 -> +1 dmg
    if skill_type != SkillType::Passive && dmg_type != DamageType::Piercing {
        let act_i = state.players[attacker as usize].active_idx as usize;
        if state.players[attacker as usize].characters[act_i]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 301025 && st.counter >= 5)
        {
            dmg += 1;
        }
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

    // Ningguang JadeScreenStatus (116011) + StrategicReserve talent (216011): +1 Geo dmg
    if dmg_type == DamageType::Geo
        && state.players[attacker as usize]
            .combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 116011)
        && state.players[attacker as usize]
            .characters
            .iter()
            .any(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 216011
            })
    {
        dmg += 1;
    }

    // Black Serpent Knight MightOfStone (126041): +3 if target/opp has shield or barrier, else +1 (consume 1 usage)
    if skill_type != SkillType::Passive {
        let act_i = state.players[attacker as usize].active_idx as usize;
        if let Some(mpos) = state.players[attacker as usize].characters[act_i]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 126041)
        {
            let under_shield =
                has_target_shield_or_barrier(reg, &state.players[defender as usize], target_idx);
            dmg += if under_shield { 3 } else { 1 };
            let mut rem = false;
            if let Some(st_mut) = state.players[attacker as usize].characters[act_i]
                .statuses
                .get_mut(mpos)
            {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                state.players[attacker as usize].characters[act_i]
                    .statuses
                    .remove(mpos);
                recompute_listen_mask(reg, &mut state.players[attacker as usize]);
            }
        }
    }

    // Thunder Manifestation LightningRod (124022): +1 dmg & dispose when hit by ThunderManifestation (2402) or ThunderingShacklesSummon (124023)
    let mut lightning_rod_non_tm = false;
    if dmg_type != DamageType::Piercing
        && let Some(lr_pos) = state.players[defender as usize].characters[target_idx]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 124022)
    {
        let from_tm = (skill_type != SkillType::Passive
            && reg.characters[state.players[attacker as usize].active().def_idx as usize]
                .official_id
                == 2402)
            || (skill_type == SkillType::Passive && dmg_type == DamageType::Electro && dmg == 3);
        if from_tm {
            dmg += 1;
            state.players[defender as usize].characters[target_idx]
                .statuses
                .remove(lr_pos);
            recompute_listen_mask(reg, &mut state.players[defender as usize]);
            // on selfDispose (disposeDrawCard=1): GrievingEcho (224021) draws 1 even if target dies
            let fire_ge = state.players[attacker as usize]
                .characters
                .iter()
                .position(|ch| {
                    ch.is_alive()
                        && ch.talent_idx != INVALID_DEF
                        && reg.cards[ch.talent_idx as usize].official_id == 224021
                        && ch.talent_round_used == 0
                });
            if let Some(gc) = fire_ge {
                state.players[attacker as usize].characters[gc].talent_round_used += 1;
                draw_cards_with_triggers(reg, state, attacker, 1);
            }
        } else {
            lightning_rod_non_tm = true;
        }
    }

    // Mualani BiteTarget (112143): +2 * usage dmg & dispose when hit by Mualani (1214) or SharkMissile (112144)
    if dmg_type != DamageType::Piercing
        && let Some(bt_pos) = state.players[defender as usize].characters[target_idx]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 112143)
    {
        let from_mualani = (skill_type != SkillType::Passive
            && reg.characters[state.players[attacker as usize].active().def_idx as usize]
                .official_id
                == 1214)
            || (skill_type == SkillType::Passive && dmg_type == DamageType::Hydro && dmg == 2);
        if from_mualani {
            let cnt = state.players[defender as usize].characters[target_idx]
                .statuses
                .remove(bt_pos)
                .usage as i8;
            dmg += 2 * cnt;
            recompute_listen_mask(reg, &mut state.players[defender as usize]);
        }
    }

    // Faruzan DazzlingPolyhedron (115093/115096): while on opponent's field, Anemo damage taken +1
    if dmg_type == DamageType::Anemo {
        let opp_def = defender ^ 1;
        for sm in state.players[opp_def as usize].summons.iter() {
            if matches!(
                reg.summons[sm.def_idx as usize].official_id,
                115093 | 115096
            ) {
                dmg += 1;
            }
        }
    }

    let mut seamless_broke = false;
    let is_defender_active = state.players[defender as usize].active_idx as usize == target_idx;
    // PortablePowerSaw (311309) `on decreaseDamaged`: discard 1 max-cost hand card -> -1 dmg & stoic += 1 (1/round)
    if dmg_type != DamageType::Piercing && dmg > 0 {
        let can_saw = {
            let dp = &state.players[defender as usize];
            let ch = &dp.characters[target_idx];
            ch.is_alive()
                && ch.weapon_idx != INVALID_DEF
                && reg.cards[ch.weapon_idx as usize].official_id == 311309
                && (ch.weapon_round_used & 0x0F) == 0
                && !dp.hands.is_empty()
        };
        if can_saw {
            let dp = &mut state.players[defender as usize];
            let mut best_i = 0usize;
            let mut best_c = i32::MIN;
            for (hi, h) in dp.hands.iter().enumerate() {
                let c = i32::from(reg.cards[h.def_idx as usize].cost.total_dice())
                    + i32::from(h.cost_delta);
                if c > best_c {
                    best_c = c;
                    best_i = hi;
                }
            }
            let rem = dp.hands.remove(best_i);
            let ch = &mut dp.characters[target_idx];
            let stoic = ((ch.weapon_round_used >> 4) + 1).min(15);
            ch.weapon_round_used = (stoic << 4) | 1;
            dmg = (dmg - 1).max(0);
            on_card_discarded(reg, state, defender, rem);
        }
    }
    if dmg_type != DamageType::Piercing
        && dmg > 0
        && (state.players[defender as usize].listen_mask & event_mask::ON_REDUCE_DAMAGE) != 0
    {
        let dmg_bit = 1u16 << (dmg_type as u8);
        let mut inc_removed = false;
        // Defender `on increaseDamaged` char statuses (e.g. Dvalin TotalCollapse 125021)
        let mut ci = 0;
        while ci
            < state.players[defender as usize].characters[target_idx]
                .statuses
                .len()
        {
            let st = state.players[defender as usize].characters[target_idx]
                .statuses
                .as_slice()[ci];
            let mut rem = false;
            for tr in reg.statuses[st.def_idx as usize].triggers {
                if let TriggerKind::IncreaseDamaged {
                    delta,
                    elem_mask,
                    consume_usage,
                } = *tr
                    && (elem_mask == 0 || (elem_mask & dmg_bit) != 0)
                {
                    dmg += delta;
                    if consume_usage
                        && let Some(st_mut) = state.players[defender as usize].characters
                            [target_idx]
                            .statuses
                            .get_mut(ci)
                    {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            rem = true;
                        }
                    }
                    break;
                }
            }
            if rem {
                let rem_id = reg.statuses[st.def_idx as usize].official_id;
                state.players[defender as usize].characters[target_idx]
                    .statuses
                    .remove(ci);
                inc_removed = true;
                // Dvalin RendingVortex (225021): when opp TotalCollapse (125021) is disposed (1/round),
                // attach TotalCollapse to opp.next (defender's next alive char)
                if rem_id == 125021 {
                    let opp_of_def = defender ^ 1;
                    let fire_rv = {
                        let op = &mut state.players[opp_of_def as usize];
                        if let Some(dv) = op.characters.iter().position(|ch| {
                            ch.is_alive()
                                && ch.talent_idx != INVALID_DEF
                                && reg.cards[ch.talent_idx as usize].official_id == 225021
                                && ch.talent_round_used == 0
                        }) {
                            op.characters[dv].talent_round_used = 1;
                            true
                        } else {
                            false
                        }
                    };
                    if fire_rv
                        && let Some(tc_idx) = reg.find_status_idx(125021)
                        && let Some(next_c) = state.players[defender as usize]
                            .next_alive_idx(state.players[defender as usize].active_idx)
                    {
                        add_char_status(
                            reg,
                            &mut state.players[defender as usize],
                            next_c as usize,
                            tc_idx,
                        );
                    }
                }
            } else {
                ci += 1;
            }
        }
        // Defender `on increaseDamaged` combat statuses (e.g. Xilonen SourceSample 216113..216117)
        let mut cs_i = 0;
        while cs_i < state.players[defender as usize].combat_statuses.len() {
            let st = state.players[defender as usize].combat_statuses.as_slice()[cs_i];
            let mut rem = false;
            for tr in reg.statuses[st.def_idx as usize].triggers {
                if let TriggerKind::IncreaseDamaged {
                    delta,
                    elem_mask,
                    consume_usage,
                } = *tr
                    && (elem_mask == 0 || (elem_mask & dmg_bit) != 0)
                {
                    dmg += delta;
                    if consume_usage
                        && let Some(st_mut) = state.players[defender as usize]
                            .combat_statuses
                            .get_mut(cs_i)
                    {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            rem = true;
                        }
                    }
                    break;
                }
            }
            if rem {
                state.players[defender as usize]
                    .combat_statuses
                    .remove(cs_i);
                inc_removed = true;
            } else {
                cs_i += 1;
            }
        }
        if inc_removed {
            recompute_listen_mask(reg, &mut state.players[defender as usize]);
        }
        // Noelle FullPlate (116021): halve Physical damage (rounded up) before shields/reduction
        if dmg_type == DamageType::Physical
            && dmg > 0
            && state.players[defender as usize]
                .combat_statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 116021)
        {
            dmg = (dmg + 1) / 2;
        }
        let had_seamless = state.players[defender as usize]
            .combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 117053);
        let had_aegis = state.players[defender as usize].characters[target_idx]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 123024);
        let had_dark_shadow = state.players[defender as usize]
            .summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 122043);
        let arlecchino_had_bol_reduce = dmg > 0
            && state.players[defender as usize].characters[target_idx].talent_idx != INVALID_DEF
            && reg.cards
                [state.players[defender as usize].characters[target_idx].talent_idx as usize]
                .official_id
                == 213141
            && state.players[defender as usize].characters[target_idx]
                .statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 122 && st.usage > 0);
        let (reduced_dmg, sb_disposed) = apply_reduce_damage_hooks(
            reg,
            &mut state.players[defender as usize],
            target_idx,
            is_defender_active,
            dmg,
            dmg_type,
            from_summon,
        );
        dmg = reduced_dmg;
        if arlecchino_had_bol_reduce {
            // Mark bit 6 of `batch_damaged_mask` so BondOfLife is consumed AFTER reaction-triggered
            // follow-up damage (e.g. BloomBlessingOvergrow 303062), BEFORE subsequent skill statements.
            *batch_damaged_mask |= 0x40;
        }
        if sb_disposed {
            trigger_windcutter_vanguard(reg, state, defender ^ 1);
        }
        if had_dark_shadow
            && !state.players[defender as usize]
                .summons
                .iter()
                .any(|sm| reg.summons[sm.def_idx as usize].official_id == 122043)
        {
            on_summon_disposed(reg, state, defender, 122043);
        }
        if had_aegis
            && !state.players[defender as usize].characters[target_idx]
                .statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 123024)
        {
            let opp_of_def = defender ^ 1;
            for c in 0..MAX_CHARS {
                if state.players[opp_of_def as usize].characters[c].is_alive() {
                    apply_damage(
                        reg,
                        state,
                        defender,
                        opp_of_def,
                        c,
                        DamageType::Piercing,
                        1,
                        SkillType::Passive,
                    );
                }
            }
        }
        if had_seamless
            && !state.players[defender as usize]
                .combat_statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 117053)
        {
            seamless_broke = true;
        }
    }

    // Dehya passive FierySanctumRedmanesBlood (13096): on damaged when target != Dehya,
    // if FierySanctumsProtection (113094) has usage == 0, dispose it and if Dehya HP >= 7 deal 1 Piercing to Dehya.
    let mut dehya_transfer_idx: Option<usize> = None;
    let mut dehya_prot_disposed = false;
    {
        let def_p = &mut state.players[defender as usize];
        if let Some(dehya_c) = def_p.characters.iter().enumerate().find_map(|(c, ch)| {
            (c != target_idx
                && ch.is_alive()
                && reg.characters[ch.def_idx as usize].official_id == 1309)
                .then_some(c)
        }) && let Some(ppos) = def_p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 113094 && st.usage == 0)
        {
            def_p.combat_statuses.remove(ppos);
            recompute_listen_mask(reg, def_p);
            dehya_prot_disposed = true;
            if def_p.characters[dehya_c].hp >= 7 {
                dehya_transfer_idx = Some(dehya_c);
            }
        }
    }
    if dehya_prot_disposed {
        trigger_windcutter_vanguard(reg, state, defender ^ 1);
    }

    // Arataki Itto Ushi (116051) `on damaged`: once per summon lifetime, when any friendly char is
    // damaged (even if reduced to 0 by shields), grant SuperlativeSuperstrength (116054) to Itto.
    if base_value > 0
        && let Some(ushi) = state.players[defender as usize]
            .summons
            .iter_mut()
            .find(|sm| reg.summons[sm.def_idx as usize].official_id == 116051 && sm.round_used == 0)
    {
        ushi.round_used = 1;
        if let Some(ss_idx) = reg.find_status_idx(116054)
            && let Some(itto_c) =
                state.players[defender as usize]
                    .characters
                    .iter()
                    .position(|ch| {
                        ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1605
                    })
        {
            add_char_status(reg, &mut state.players[defender as usize], itto_c, ss_idx);
        }
    }

    let had_seed_of_skandha = reaction.is_some()
        && state.players[defender as usize].characters[target_idx]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 117031);

    let mut defeated_now = false;
    let mut immuned_restore_after_swirl: Option<i8> = None;
    if dmg > 0 {
        let ch = &mut state.players[defender as usize].characters[target_idx];
        let was_alive = ch.is_alive();
        ch.hp = (ch.hp - dmg).max(0);
        if was_alive && ch.hp == 0 {
            let mut immuned = false;
            // Check `on beforeDefeated` immune-from-defeat statuses & talents
            let def_p = &mut state.players[defender as usize];
            if let Some(pos) = def_p.characters[target_idx].statuses.iter().position(|st| {
                matches!(
                    reg.statuses[st.def_idx as usize].official_id,
                    124014 | 121034 | 122081 | 121021 | 123022 | 122031 | 124061 | 303240
                )
            }) {
                let sid = reg.statuses
                    [def_p.characters[target_idx].statuses.as_slice()[pos].def_idx as usize]
                    .official_id;
                match sid {
                    124014 | 122081 => {
                        def_p.characters[target_idx].statuses.remove(pos);
                        def_p.characters[target_idx].hp = 1;
                        recompute_listen_mask(reg, def_p);
                        immuned = true;
                    }
                    121021 => {
                        def_p.characters[target_idx].statuses.remove(pos);
                        def_p.characters[target_idx].hp = 1;
                        if let Some(cw_idx) = reg.find_character_idx(6301) {
                            def_p.characters[target_idx].def_idx = cw_idx;
                        }
                        recompute_listen_mask(reg, def_p);
                        immuned = true;
                    }
                    121034 => {
                        def_p.characters[target_idx].statuses.remove(pos);
                        def_p.characters[target_idx].hp = 1;
                        let has_sp = def_p.characters[target_idx].talent_idx != INVALID_DEF
                            && reg.cards[def_p.characters[target_idx].talent_idx as usize]
                                .official_id
                                == 221031;
                        recompute_listen_mask(reg, def_p);
                        if has_sp && let Some(sc_idx) = reg.find_status_idx(121022) {
                            let opp_p = &mut state.players[(defender ^ 1) as usize];
                            let oa = opp_p.active_idx as usize;
                            add_char_status(reg, opp_p, oa, sc_idx);
                        }
                        immuned = true;
                    }
                    123022 => {
                        def_p.characters[target_idx].statuses.remove(pos);
                        def_p.characters[target_idx].hp = 4;
                        let has_er = def_p.characters[target_idx].talent_idx != INVALID_DEF
                            && reg.cards[def_p.characters[target_idx].talent_idx as usize]
                                .official_id
                                == 223021;
                        if has_er {
                            def_p.characters[target_idx].talent_idx = INVALID_DEF;
                            if let Some(aegis) = reg.find_status_idx(123024) {
                                add_char_status(reg, def_p, target_idx, aegis);
                            }
                        }
                        if let Some(honed) = reg.find_status_idx(123026) {
                            add_char_status(reg, def_p, target_idx, honed);
                        }
                        recompute_listen_mask(reg, def_p);
                        immuned = true;
                    }
                    122031 => {
                        def_p.characters[target_idx].statuses.remove(pos);
                        def_p.characters[target_idx].hp = 4;
                        let has_su = def_p.characters[target_idx].talent_idx != INVALID_DEF
                            && reg.cards[def_p.characters[target_idx].talent_idx as usize]
                                .official_id
                                == 222031;
                        if let Some(honed) = reg.find_status_idx(122037) {
                            add_char_status(reg, def_p, target_idx, honed);
                        }
                        recompute_listen_mask(reg, def_p);
                        if has_su && let Some(cu_idx) = reg.find_status_idx(122033) {
                            add_combat_status(
                                reg,
                                &mut state.players[(defender ^ 1) as usize],
                                cu_idx,
                            );
                        }
                        immuned = true;
                    }
                    124061 => {
                        def_p.characters[target_idx].statuses.remove(pos);
                        def_p.characters[target_idx].hp = 4;
                        let has_clc = def_p.characters[target_idx].talent_idx != INVALID_DEF
                            && reg.cards[def_p.characters[target_idx].talent_idx as usize]
                                .official_id
                                == 224061;
                        if has_clc {
                            def_p.characters[target_idx].talent_idx = INVALID_DEF;
                        }
                        if let Some(honed) = reg.find_status_idx(124062) {
                            add_char_status(reg, def_p, target_idx, honed);
                        }
                        recompute_listen_mask(reg, def_p);
                        if has_clc {
                            let opp_p = &mut state.players[(defender ^ 1) as usize];
                            let oa = opp_p.active_idx as usize;
                            opp_p.characters[oa].energy =
                                opp_p.characters[oa].energy.saturating_sub(1);
                        }
                        immuned = true;
                    }
                    303240 => {
                        let req = def_p.characters[target_idx].statuses.as_slice()[pos]
                            .counter
                            .max(1) as u8;
                        if def_p.dice.total() >= req {
                            let mut rem_dice = req;
                            for dt in [
                                DiceType::Omni,
                                DiceType::Cryo,
                                DiceType::Hydro,
                                DiceType::Pyro,
                                DiceType::Electro,
                                DiceType::Geo,
                                DiceType::Dendro,
                                DiceType::Anemo,
                            ] {
                                let take = def_p.dice.count(dt).min(rem_dice);
                                if take > 0 {
                                    def_p.dice.remove(dt, take);
                                    rem_dice -= take;
                                }
                                if rem_dice == 0 {
                                    break;
                                }
                            }
                            def_p.characters[target_idx].hp = 1;
                            if let Some(st_mut) = def_p.characters[target_idx].statuses.get_mut(pos)
                            {
                                st_mut.counter = (req.saturating_add(1)) as i8;
                            }
                            immuned = true;
                        }
                    }
                    _ => {}
                }
            }
            if !immuned {
                let def_p = &mut state.players[defender as usize];
                if def_p.characters[target_idx].talent_idx != INVALID_DEF
                    && reg.cards[def_p.characters[target_idx].talent_idx as usize].official_id
                        == 214111
                    && def_p.characters[target_idx].talent_round_used == 0
                {
                    def_p.characters[target_idx].talent_round_used = 1;
                    def_p.characters[target_idx].hp = 1;
                    immuned = true;
                } else if def_p.characters.iter().any(|c| {
                    c.is_alive()
                        && c.talent_idx != INVALID_DEF
                        && reg.cards[c.talent_idx as usize].official_id == 212151
                }) && let Some(fpos) = def_p
                    .combat_statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 112151)
                {
                    def_p.combat_statuses.remove(fpos);
                    def_p.characters[target_idx].hp = 2;
                    recompute_listen_mask(reg, def_p);
                    immuned = true;
                }
            }
            if immuned
                && matches!(
                    reaction,
                    Some(
                        Reaction::SwirlCryo
                            | Reaction::SwirlHydro
                            | Reaction::SwirlPyro
                            | Reaction::SwirlElectro
                    )
                )
            {
                // Official EventBatch runs Swirl -> Superconduct/EC secondary damage BEFORE
                // modifyZeroHealth restores HP, so bounce-back piercing cannot kill the saved char.
                let ch_mut = &mut state.players[defender as usize].characters[target_idx];
                immuned_restore_after_swirl = Some(ch_mut.hp);
                ch_mut.hp = 0;
            }
            if !immuned {
                defeated_now = true;
                let ch = &mut state.players[defender as usize].characters[target_idx];
                ch.alive = false;
                ch.aura = Aura::None;
                ch.energy = 0;
                ch.statuses.clear();
                ch.weapon_idx = INVALID_DEF;
                ch.artifact_idx = INVALID_DEF;
                ch.talent_idx = INVALID_DEF;
                ch.technique_idx = INVALID_DEF;
                state.players[defender as usize].set_has_defeated_this_round(true);
                // Abyss Herald SurgingUndercurrentCombatStatus (122034): when 2203 is defeated, add CurseOfTheUndercurrent (122033) to opponent & dispose
                if reg.characters
                    [state.players[defender as usize].characters[target_idx].def_idx as usize]
                    .official_id
                    == 2203
                    && let Some(su_pos) = state.players[defender as usize]
                        .combat_statuses
                        .iter()
                        .position(|st| reg.statuses[st.def_idx as usize].official_id == 122034)
                {
                    state.players[defender as usize]
                        .combat_statuses
                        .remove(su_pos);
                    if let Some(cu_idx) = reg.find_status_idx(122033) {
                        add_combat_status(reg, &mut state.players[(defender ^ 1) as usize], cu_idx);
                    }
                }
                // Abyss Lector ChainLightningCascadeCombatStatus (124065): on 2406 defeated -> -1 opp active energy & dispose
                if reg.characters
                    [state.players[defender as usize].characters[target_idx].def_idx as usize]
                    .official_id
                    == 2406
                    && let Some(clc_pos) = state.players[defender as usize]
                        .combat_statuses
                        .iter()
                        .position(|st| reg.statuses[st.def_idx as usize].official_id == 124065)
                {
                    state.players[defender as usize]
                        .combat_statuses
                        .remove(clc_pos);
                    let opp_p = &mut state.players[(defender ^ 1) as usize];
                    let oa = opp_p.active_idx as usize;
                    opp_p.characters[oa].energy = opp_p.characters[oa].energy.saturating_sub(1);
                }
                recompute_listen_mask(reg, &mut state.players[defender as usize]);
                // FreshWindOfFreedomInEffect (300002): on opp character defeated during my turn
                // while phase == Action or in DefeatedSwitch (and !opp.declared_end) -> continueNextTurn!
                let enemy = defender ^ 1;
                let in_def_sw = IN_DEFEATED_SWITCH.with(|f| f.get());
                if state.current_turn == enemy
                    && !state.players[defender as usize].declared_end
                    && (state.phase == Phase::Action || in_def_sw)
                    && let Some(fw_pos) = state.players[enemy as usize]
                        .combat_statuses
                        .iter()
                        .position(|st| reg.statuses[st.def_idx as usize].official_id == 300002)
                {
                    state.players[enemy as usize].combat_statuses.remove(fw_pos);
                    recompute_listen_mask(reg, &mut state.players[enemy as usize]);
                    state.skip_next_turn_mask |= 1 << defender;
                }
            }
        }
        // Jadeplume Terrorshroom RadicalVitalityStatus (127011): +1 vitality on dealing or taking elemental damage
        if dmg_type.is_elemental() {
            if skill_type != SkillType::Passive {
                let att = &mut state.players[attacker as usize];
                let a = att.active_idx as usize;
                let max_v = if att.characters[a].talent_idx != INVALID_DEF
                    && reg.cards[att.characters[a].talent_idx as usize].official_id == 227011
                {
                    4
                } else {
                    3
                };
                for st in att.characters[a].statuses.iter_mut() {
                    if reg.statuses[st.def_idx as usize].official_id == 127011 && st.counter < max_v
                    {
                        st.counter += 1;
                        break;
                    }
                }
            }
            if state.players[defender as usize].characters[target_idx].is_alive() {
                let def_p = &mut state.players[defender as usize];
                let max_v = if def_p.characters[target_idx].talent_idx != INVALID_DEF
                    && reg.cards[def_p.characters[target_idx].talent_idx as usize].official_id
                        == 227011
                {
                    4
                } else {
                    3
                };
                for st in def_p.characters[target_idx].statuses.iter_mut() {
                    if reg.statuses[st.def_idx as usize].official_id == 127011 && st.counter < max_v
                    {
                        st.counter += 1;
                        break;
                    }
                }
            }
        }
        // Flames of War (300006): accumulate spirit = total damage dealt to enemies
        if attacker != defender
            && (state.players[attacker as usize].special_flags & special_flag::HAS_FLAMES_OF_WAR)
                != 0
        {
            for sp in state.players[attacker as usize].supports.iter_mut() {
                if reg.cards[sp.def_idx as usize].official_id == 300006 {
                    sp.counter = sp.counter.saturating_add(dmg as u8);
                }
            }
        }
    }
    if let Some(dehya_c) = dehya_transfer_idx {
        apply_damage(
            reg,
            state,
            defender,
            defender,
            dehya_c,
            DamageType::Piercing,
            1,
            SkillType::Passive,
        );
    }
    if seamless_broke {
        trigger_seamless_shield_proc(reg, state, defender);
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
            notify_opp_generate_dice(reg, state, attacker, 2);
        }
    }
    // Fatui Electro Cicin Mage (2404) ElectroCicin (124041) & Cryo Cicin Mage (2101) CryoCicins (121011):
    // on damaged with elemental reaction -> consume 1 usage of cicin summon
    // Thunder Manifestation GrievingEcho (224021): non-TM hit triggers LightningRod `on damaged`
    // only if target is still alive (not defeated, since defeat disposes target statuses before `on damaged`)
    if lightning_rod_non_tm && !defeated_now && dmg > 0 {
        let fire_ge = state.players[attacker as usize]
            .characters
            .iter()
            .position(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 224021
                    && ch.talent_round_used == 0
            });
        if let Some(gc) = fire_ge {
            state.players[attacker as usize].characters[gc].talent_round_used += 1;
            draw_cards_with_triggers(reg, state, attacker, 1);
        }
    }
    // Gorou RushingHoundSwiftAsTheWind (216061): when ally character deals Geo skill damage while
    // GeneralsWarBanner (116061) is on field (1/round) -> draw 1 card
    if skill_type != SkillType::Passive && !from_summon && dmg_type == DamageType::Geo {
        let fire_gorou = {
            let att = &mut state.players[attacker as usize];
            let has_banner = att
                .combat_statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 116061);
            if has_banner
                && let Some(gc) = att.characters.iter().position(|ch| {
                    ch.is_alive()
                        && ch.talent_idx != INVALID_DEF
                        && reg.cards[ch.talent_idx as usize].official_id == 216061
                        && ch.talent_round_used == 0
                })
            {
                att.characters[gc].talent_round_used = 1;
                true
            } else {
                false
            }
        };
        if fire_gorou {
            draw_cards_with_triggers(reg, state, attacker, 1);
        }
    }
    // SilverCapybaraSummon (116140): when another friendly summon deals damage, ferocity (round_used) += 1
    if from_summon && dmg > 0 {
        for sm in state.players[attacker as usize].summons.iter_mut() {
            if reg.summons[sm.def_idx as usize].official_id == 116140 {
                sm.round_used = sm.round_used.saturating_add(1);
            }
        }
    }
    // Hydro Hypostasis TreacherousTorrent (222081): when HydroHypostasis (2208) or WaterDroplet (122082)
    // deals damage (3/round) -> heal lowest-HP monster ally by 1
    {
        let att = &mut state.players[attacker as usize];
        let act_i = att.active_idx as usize;
        let is_hh_source = (skill_type != SkillType::Passive
            && reg.characters[att.characters[act_i].def_idx as usize].official_id == 2208)
            || (from_summon
                && att
                    .summons
                    .iter()
                    .any(|sm| reg.summons[sm.def_idx as usize].official_id == 122082));
        if is_hh_source
            && let Some(hh_c) = att.characters.iter().position(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 222081
                    && ch.talent_round_used < 3
            })
        {
            att.characters[hh_c].talent_round_used += 1;
            let mut best_c = None;
            let mut best_hp = i8::MAX;
            for off in 0..MAX_CHARS {
                let c = (act_i + off) % MAX_CHARS;
                let ch = &att.characters[c];
                if ch.is_alive()
                    && (reg.characters[ch.def_idx as usize].tags & crate::types::char_tag::MONSTER)
                        != 0
                    && ch.hp < best_hp
                {
                    best_hp = ch.hp;
                    best_c = Some(c);
                }
            }
            if let Some(c) = best_c {
                heal_char(reg, att, c, 1);
            }
        }
    }
    if reaction.is_some() {
        let def_char_id = reg.characters
            [state.players[defender as usize].characters[target_idx].def_idx as usize]
            .official_id;
        let cicin_id = match def_char_id {
            2404 => Some(124041u32),
            2101 => Some(121011u32),
            _ => None,
        };
        if let Some(cid) = cicin_id
            && let Some(cpos) = state.players[defender as usize]
                .summons
                .iter()
                .position(|sm| reg.summons[sm.def_idx as usize].official_id == cid)
        {
            let mut rem = false;
            if let Some(sm_mut) = state.players[defender as usize].summons.get_mut(cpos) {
                sm_mut.usage = sm_mut.usage.saturating_sub(1);
                if sm_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                state.players[defender as usize].summons.remove(cpos);
                recompute_listen_mask(reg, &mut state.players[defender as usize]);
            }
        }
    }
    // Lynette BogglecatBox (115082) dynamicPreset chpeDamaged: absorb Cryo/Hydro/Pyro/Electro once
    let chpe_code = match dmg_type {
        DamageType::Cryo => 1u8,
        DamageType::Hydro => 2,
        DamageType::Pyro => 3,
        DamageType::Electro => 4,
        _ => 0,
    };
    if chpe_code != 0 {
        for sm in state.players[defender as usize].summons.iter_mut() {
            if reg.summons[sm.def_idx as usize].official_id == 115082 && sm.round_used == 0 {
                sm.round_used = chpe_code;
                break;
            }
        }
    }
    // Arlecchino BlooddebtDirective (113141) `on damaged`: usage 3; attach 2 BondOfLife (122) to
    // damaged character (if alive) AND 2 BondOfLife (122) to opponent's Arlecchino (1314).
    if let Some(bd_pos) = state.players[defender as usize]
        .combat_statuses
        .iter()
        .position(|st| reg.statuses[st.def_idx as usize].official_id == 113141)
    {
        let mut bd_rem = false;
        if let Some(st_mut) = state.players[defender as usize]
            .combat_statuses
            .get_mut(bd_pos)
        {
            st_mut.usage = st_mut.usage.saturating_sub(1);
            if st_mut.usage == 0 {
                bd_rem = true;
            }
        }
        if bd_rem {
            state.players[defender as usize]
                .combat_statuses
                .remove(bd_pos);
            recompute_listen_mask(reg, &mut state.players[defender as usize]);
        }
        if let Some(bol_idx) = reg.find_status_idx(122) {
            if state.players[defender as usize].characters[target_idx].is_alive() {
                add_char_status(
                    reg,
                    &mut state.players[defender as usize],
                    target_idx,
                    bol_idx,
                );
                add_char_status(
                    reg,
                    &mut state.players[defender as usize],
                    target_idx,
                    bol_idx,
                );
            }
            let opp_side = &mut state.players[(defender ^ 1) as usize];
            if let Some(arl_c) = opp_side.characters.iter().position(|ch| {
                ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1314
            }) {
                add_char_status(reg, opp_side, arl_c, bol_idx);
                add_char_status(reg, opp_side, arl_c, bol_idx);
            }
        }
    }
    // Eremite Scorching Loremaster (23034) & Eremite Floral Ring-Dancer (27034): on damaged while hp <= 7 (1/round) -> +1 energy
    if state.players[defender as usize].characters[target_idx].is_alive() {
        let ch = &mut state.players[defender as usize].characters[target_idx];
        if matches!(reg.characters[ch.def_idx as usize].official_id, 2303 | 2703)
            && ch.hp <= 7
            && ch.energy < ch.max_energy
            && (ch.elem_skill_used_round & 0x0F) == 0
        {
            ch.elem_skill_used_round |= 1;
            ch.energy += 1;
        }
    }
    // Veteran's Visage (312023), Marechaussee Hunter (312024), Cashflow Supervision (311109):
    // on damagedOrHealed (even when shield reduces dmg to 0; deduplicated per target within a reaction batch)
    if (state.players[defender as usize].special_flags & special_flag::HAS_VETERANS_VISAGE) != 0
        && state.players[defender as usize].characters[target_idx].is_alive()
        && (*batch_damaged_mask & (1u8 << target_idx)) == 0
    {
        *batch_damaged_mask |= 1u8 << target_idx;
        trigger_on_damaged_or_healed_equip(reg, &mut state.players[defender as usize], target_idx);
    }
    // Artifact `on damaged` hooks (e.g. Tenacity of the Millelith 312010, Heart of Khvarena 312021)
    // Official TS emits `onDamageOrHeal` for every recorded damage even if shields reduced final dmg to 0.
    if is_defender_active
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
        // Defender combat-status `on damaged` triggers (e.g. Dahlia FavonianFavor 112151)
        let mut cs_i = 0;
        while cs_i < state.players[defender as usize].combat_statuses.len() {
            let st = state.players[defender as usize].combat_statuses.as_slice()[cs_i];
            let mut fired_ops: Option<&'static [EffectOp]> = None;
            let mut remove = false;
            for tr in reg.statuses[st.def_idx as usize].triggers {
                if let TriggerKind::OnDamagedOps {
                    per_round_limit,
                    ops,
                } = *tr
                    && (per_round_limit == 0 || st.round_used < per_round_limit)
                {
                    fired_ops = Some(ops);
                    if let Some(st_mut) = state.players[defender as usize]
                        .combat_statuses
                        .get_mut(cs_i)
                    {
                        st_mut.round_used += 1;
                        if st_mut.usage > 0 {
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
                state.players[defender as usize]
                    .combat_statuses
                    .remove(cs_i);
                recompute_listen_mask(reg, &mut state.players[defender as usize]);
            }
            if let Some(ops) = fired_ops {
                execute_ops(reg, state, defender, 0, ops, SkillType::Passive);
            }
            if !remove {
                cs_i += 1;
            }
        }
    }
    // RainbowMacaronsInEffect (303313) `on damaged`: heal attached character 1 (usage 3)
    if state.players[defender as usize].characters[target_idx].is_alive() {
        let mut heal_macaron = false;
        let p = &mut state.players[defender as usize];
        if let Some(mpos) = p.characters[target_idx]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 303313)
        {
            let mut rem = false;
            if let Some(st_mut) = p.characters[target_idx].statuses.get_mut(mpos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                p.characters[target_idx].statuses.remove(mpos);
                recompute_listen_mask(reg, p);
            }
            heal_macaron = true;
        }
        if heal_macaron {
            heal_char(reg, &mut state.players[defender as usize], target_idx, 1);
        }
    }
    // Nahida SeedOfSkandha (117031):
    // - `on damaged` (safe reaction damage): deferred until the skill's EventBatch settles so that
    //   early death from a later statement in the same skill (e.g. Xinyan SweepingFervor discarding
    //   ShiningShadowhuntShellPyro) disposes SeedOfSkandha before `on damaged` executes.
    // - `on selfDispose` (target defeated by this elemental reaction): emit `TriggerOtherSeed`.
    if had_seed_of_skandha {
        if !defeated_now && state.players[defender as usize].characters[target_idx].is_alive() {
            let deferred = DEFERRED_SEEDS.with(|c| {
                let mut b = c.get();
                if b.depth > 0 && (b.len as usize) < b.entries.len() {
                    b.entries[b.len as usize] = (defender, target_idx as u8);
                    b.len += 1;
                    c.set(b);
                    true
                } else {
                    false
                }
            });
            if !deferred {
                fire_seed_of_skandha_alive(reg, state, defender, target_idx);
            }
        } else {
            fire_seed_of_skandha_other_only(reg, state, defender, target_idx);
        }
    }
    // Stonehide Lawachurl `Stonehide` (126011) `on damaged`: taking Geo damage consumes 1 extra usage;
    // when Stonehide is disposed, `StoneForce` (126012) is also disposed (`on entityDispose`).
    if dmg_type == DamageType::Geo {
        let p = &mut state.players[defender as usize];
        if let Some(sh_pos) = p.characters[target_idx]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 126011)
        {
            let mut sh_removed = false;
            if let Some(st_mut) = p.characters[target_idx].statuses.get_mut(sh_pos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    sh_removed = true;
                }
            }
            if sh_removed {
                p.characters[target_idx].statuses.remove(sh_pos);
                if let Some(sf_pos) = p.characters[target_idx]
                    .statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 126012)
                {
                    p.characters[target_idx].statuses.remove(sf_pos);
                }
                recompute_listen_mask(reg, p);
            }
        }
    }
    // Citlali `Itzpapa` (111143) `on damaged`: consume 1 Nightsoul from Citlali & create OpalShield (111142)
    if (state.players[defender as usize].special_flags & special_flag::HAS_CITLALI_ITZPAPA) != 0 {
        let mut consumed = false;
        'citlali_dmg: for ch in &mut state.players[defender as usize].characters {
            if ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1114 {
                for st in ch.statuses.iter_mut() {
                    if reg.statuses[st.def_idx as usize].official_id == 111141 && st.counter > 0 {
                        st.counter -= 1;
                        consumed = true;
                        break 'citlali_dmg;
                    }
                }
            }
        }
        if consumed && let Some(opal_idx) = reg.find_status_idx(111142) {
            add_combat_status(reg, &mut state.players[defender as usize], opal_idx);
        }
    }
    // Superconduct Blessing: Deep Freeze (303041): when enemy takes Physical or Cryo damage (2/round),
    // attach +1 cost_delta and NoTuningAllowed to a random enemy hand card.
    if attacker != defender && matches!(dmg_type, DamageType::Physical | DamageType::Cryo) {
        let mut fires = 0u8;
        for sp in state.players[attacker as usize].supports.iter_mut() {
            if reg.cards[sp.def_idx as usize].official_id == 303041 && sp.round_used < 2 {
                sp.round_used += 1;
                fires += 1;
            }
        }
        for _ in 0..fires {
            let hlen = state.players[defender as usize].hands.len();
            if hlen == 0 {
                break;
            }
            let pick = state.rng.next_bound(hlen);
            if let Some(hc) = state.players[defender as usize].hands.get_mut(pick) {
                hc.cost_delta = hc.cost_delta.saturating_add(1);
                hc.conductive |= NO_TUNING_BIT;
            }
        }
    }
    // Gilded Dreams (312018, 2/round) & Shadow of the Sand King (312017, 1/round):
    // on enemy damaged with reaction while holder is active -> draw 1 card
    if reaction.is_some()
        && (state.players[attacker as usize].special_flags & special_flag::HAS_GILDED_DREAMS) != 0
    {
        let att = &mut state.players[attacker as usize];
        let a_idx = att.active_idx as usize;
        let art = att.characters[a_idx].artifact_idx;
        if art != INVALID_DEF && att.characters[a_idx].is_alive() {
            let aid = reg.cards[art as usize].official_id;
            let limit = if aid == 312018 {
                2
            } else if aid == 312017 {
                1
            } else {
                0
            };
            if limit > 0 && att.characters[a_idx].artifact_round_used < limit {
                att.characters[a_idx].artifact_round_used += 1;
                draw_cards(att, 1);
            }
        }
    }

    if let Some(r) = reaction {
        match r {
            Reaction::Overloaded => {
                if is_defender_active && state.players[defender as usize].alive_count() > 0 {
                    let prev_a = state.players[defender as usize].active_idx as usize;
                    if let Some(next) =
                        state.players[defender as usize].next_alive_idx(prev_a as u8)
                        && next as usize != prev_a
                    {
                        let p = &mut state.players[defender as usize];
                        p.active_idx = next;
                        p.plunging = PlungingStatus::Eligible;
                        on_char_become_active(reg, p, next as usize);
                        fire_on_switch_active_hooks(reg, state, defender, prev_a, next as usize);
                    }
                }
            }
            Reaction::Superconduct | Reaction::ElectroCharged => {
                // Ororon talent TrailsAmidstTheForestFog (214161): first Electro-Charged reaction
                // each round deals 2 Piercing instead of 1 (applies to all simultaneous EC reactions
                // in the same Swirl batch before consuming its once/round usage).
                let ororon_ec_boost = r == Reaction::ElectroCharged
                    && state.players[attacker as usize]
                        .characters
                        .iter()
                        .any(|ch| {
                            ch.is_alive()
                                && ch.talent_idx != INVALID_DEF
                                && reg.cards[ch.talent_idx as usize].official_id == 214161
                                && ch.talent_round_used == 0
                        });
                let pierce_val = if ororon_ec_boost { 2 } else { 1 };
                for c in 0..MAX_CHARS {
                    if c != target_idx && state.players[defender as usize].characters[c].is_alive()
                    {
                        apply_damage_batched(
                            reg,
                            state,
                            attacker,
                            defender,
                            c,
                            DamageType::Piercing,
                            pierce_val,
                            SkillType::Passive,
                            batch_damaged_mask,
                        );
                    }
                }
            }
            Reaction::LunarElectroCharged => {
                let lunar_domain_pos = state.players[attacker as usize]
                    .combat_statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 112171);
                let has_ld = lunar_domain_pos.is_some();
                // Summon Thundercloud (205); under LunarDomain (112171) damageValue = 3 (else 2, forceOverwrite)
                if let Some(tc_idx) = reg.find_summon_idx(205) {
                    add_summon(reg, &mut state.players[attacker as usize], tc_idx);
                    for sm in state.players[attacker as usize].summons.iter_mut() {
                        if sm.def_idx == tc_idx {
                            sm.round_used = if has_ld { 3 } else { 2 };
                        }
                    }
                }
                // Official FIFO event order (`primitive_operations.ts:352-373`): `onReaction` listeners
                // (Ineffa `214171`, `LunarDomain` `112171`, `GravityInterference` `112174`, Columbina `212171`)
                // fire BEFORE Thundercloud `onEnter`/`onGainUsage` (`AttachConductiveOppHand` -> Flins `14184`).
                if (state.players[attacker as usize].special_flags & special_flag::HAS_INEFFA) != 0
                    && state.players[attacker as usize]
                        .characters
                        .iter()
                        .any(|ch| {
                            ch.is_alive()
                                && ch.talent_idx != INVALID_DEF
                                && reg.cards[ch.talent_idx as usize].official_id == 214171
                        })
                {
                    let hlen = state.players[defender as usize].hands.len();
                    if hlen > 0 {
                        let pick = state.rng.next_bound(hlen);
                        if let Some(hc) = state.players[defender as usize].hands.get_mut(pick) {
                            hc.cost_delta = hc.cost_delta.saturating_add(1);
                        }
                    }
                }
                trigger_gravity_interference(reg, state, attacker, defender, r);
                // LunarDomain (112171) on reaction (usage 3): attach Conductive to randomSubset(oppHands, 3)
                if let Some(ld_pos) = state.players[attacker as usize]
                    .combat_statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 112171)
                {
                    let mut rem = false;
                    if let Some(st_mut) = state.players[attacker as usize]
                        .combat_statuses
                        .get_mut(ld_pos)
                    {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            rem = true;
                        }
                    }
                    if rem {
                        state.players[attacker as usize]
                            .combat_statuses
                            .remove(ld_pos);
                        recompute_listen_mask(reg, &mut state.players[attacker as usize]);
                    }
                    let hlen = state.players[defender as usize].hands.len();
                    if hlen > 0 {
                        let mut idxs = [0usize; MAX_HANDS];
                        for (k, slot) in idxs.iter_mut().enumerate().take(hlen) {
                            *slot = k;
                        }
                        let take = hlen.min(3);
                        let stop = hlen.saturating_sub(take);
                        for i in (stop..hlen).rev() {
                            let j = state.rng.next_bound(i + 1);
                            idxs.swap(i, j);
                        }
                        for &hi in &idxs[stop..hlen] {
                            if let Some(hc) = state.players[defender as usize].hands.get_mut(hi) {
                                let stacks = (hc.conductive & CONDUCTIVE_MASK)
                                    .saturating_add(1)
                                    .min(CONDUCTIVE_MASK);
                                hc.conductive = (hc.conductive & NO_TUNING_BIT) | stacks;
                            }
                        }
                    }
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
                            let act_i = att.active_idx as usize;
                            for off in 0..MAX_CHARS {
                                let ally = &mut att.characters[(act_i + off) % MAX_CHARS];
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
                // Set Anemo bit BEFORE standby Swirl loop so simultaneous Swirl -> Electro-Charged
                // reactions (e.g. Ororon talent 214161) know they are inside a Swirl batch.
                state.phase_reaction_mask |= 1 << (DamageType::Anemo as u8);
                trigger_windcutter_vanguard(reg, state, attacker);
                if let Some(swirl_elem) = r.swirl_damage_type() {
                    // Large Wind Spirit (`115011` / `115012`), Stormeye (`115034`), AutumnWhirlwind (`115052`):
                    // absorb first Swirled element (stored in `round_used`)
                    for sm in state.players[attacker as usize].summons.iter_mut() {
                        if matches!(
                            reg.summons[sm.def_idx as usize].official_id,
                            SUMMON_LARGE_WIND_SPIRIT | 115012 | 115034 | 115052
                        ) && sm.round_used == 0
                        {
                            sm.round_used = swirl_elem as u8;
                        }
                    }
                    // ElementalResonanceImpetuousWindsInEffect02 (303134): +1 Swirl AoE damage to enemy standby chars, then dispose
                    let iw_pos = state.players[attacker as usize]
                        .combat_statuses
                        .iter()
                        .position(|st| reg.statuses[st.def_idx as usize].official_id == 303134);
                    let swirl_dmg = if iw_pos.is_some() && defender != attacker {
                        2
                    } else {
                        1
                    };
                    if let Some(pos) = iw_pos {
                        state.players[attacker as usize].combat_statuses.remove(pos);
                        recompute_listen_mask(reg, &mut state.players[attacker as usize]);
                    }
                    // Varka ForNoneMayTakeFromUsOurFreedomOfSong (215171): on Swirl while Varka active (1/round) -> AnemoDMGBonus + swirled elem DMGBonus
                    {
                        let att = &mut state.players[attacker as usize];
                        let act_i = att.active_idx as usize;
                        if att.characters[act_i].is_alive()
                            && att.characters[act_i].talent_idx != INVALID_DEF
                            && reg.cards[att.characters[act_i].talent_idx as usize].official_id
                                == 215171
                            && att.characters[act_i].talent_round_used == 0
                        {
                            att.characters[act_i].talent_round_used = 1;
                            if let Some(a_idx) = reg.find_status_idx(217) {
                                add_combat_status(reg, att, a_idx);
                            }
                            let elem_bonus_id = match swirl_elem {
                                DamageType::Cryo => Some(213u32),
                                DamageType::Hydro => Some(214u32),
                                DamageType::Pyro => Some(215u32),
                                DamageType::Electro => Some(216u32),
                                _ => None,
                            };
                            if let Some(eb_id) = elem_bonus_id
                                && let Some(eb_idx) = reg.find_status_idx(eb_id)
                            {
                                add_combat_status(reg, att, eb_idx);
                            }
                        }
                    }
                    for c in 0..MAX_CHARS {
                        if c != target_idx
                            && state.players[defender as usize].characters[c].is_alive()
                        {
                            apply_damage_batched(
                                reg,
                                state,
                                attacker,
                                defender,
                                c,
                                swirl_elem,
                                swirl_dmg,
                                SkillType::Passive,
                                batch_damaged_mask,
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
                let ld_pos = state.players[attacker as usize]
                    .combat_statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 112171);
                let count = if ld_pos.is_some() { 3 } else { 1 };
                if let Some(cidx) = reg.find_card_idx(211) {
                    let att = &mut state.players[attacker as usize];
                    for _ in 0..count {
                        if att.hands.len() < MAX_HANDS {
                            att.hands.push(HandCard {
                                def_idx: cidx,
                                cost_delta: 0,
                                conductive: 0,
                            });
                        }
                    }
                }
                if let Some(pos) = ld_pos {
                    let mut rem = false;
                    if let Some(st_mut) = state.players[attacker as usize]
                        .combat_statuses
                        .get_mut(pos)
                    {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            rem = true;
                        }
                    }
                    if rem {
                        state.players[attacker as usize].combat_statuses.remove(pos);
                        recompute_listen_mask(reg, &mut state.players[attacker as usize]);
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
                let ld_pos = state.players[attacker as usize]
                    .combat_statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 112171);
                if let Some(pos) = ld_pos {
                    let mut cands = [0usize; MAX_HANDS];
                    let mut n = 0usize;
                    for (idx, h) in state.players[attacker as usize].hands.iter().enumerate() {
                        let eff = i16::from(reg.cards[h.def_idx as usize].cost.total_dice())
                            + i16::from(h.cost_delta);
                        if eff > 0 {
                            cands[n] = idx;
                            n += 1;
                        }
                    }
                    if n > 0 {
                        for _ in 0..3 {
                            let pick = cands[state.rng.next_bound(n)];
                            if let Some(hc) = state.players[attacker as usize].hands.get_mut(pick) {
                                hc.cost_delta = hc.cost_delta.saturating_sub(1);
                            }
                        }
                    }
                    let mut rem = false;
                    if let Some(st_mut) = state.players[attacker as usize]
                        .combat_statuses
                        .get_mut(pos)
                    {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            rem = true;
                        }
                    }
                    if rem {
                        state.players[attacker as usize].combat_statuses.remove(pos);
                        recompute_listen_mask(reg, &mut state.players[attacker as usize]);
                    }
                } else {
                    execute_ops(
                        reg,
                        state,
                        attacker,
                        0,
                        &[EffectOp::AttachCostReductionRandomHand],
                        SkillType::Passive,
                    );
                }
                trigger_nefer_lunar_bloom(reg, &mut state.players[attacker as usize]);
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
        // Columbina GravityInterference (112174, once/round): on Lunar reaction -> 1 matching elem dmg
        // (LunarElectroCharged already fired GravityInterference above in FIFO order before Thundercloud onGainUsage.)
        if matches!(r, Reaction::LunarBloom | Reaction::LunarCrystallizeHydro) {
            trigger_gravity_interference(reg, state, attacker, defender, r);
        }
        // Elemental Blessing support `on dealReaction` (dispose & add first candidate blessing card)
        fire_reaction_blessing_supports(reg, &mut state.players[attacker as usize], r);
        // Vaporize Blessing: Raging Waves (303051): on Vaporize (2/round) -> heal myMinHealth 1 + add 303053
        if r == Reaction::Vaporize {
            let att = &mut state.players[attacker as usize];
            let mut fires = 0u8;
            for sp in att.supports.iter_mut() {
                if reg.cards[sp.def_idx as usize].official_id == 303051 && sp.round_used < 2 {
                    sp.round_used += 1;
                    fires += 1;
                }
            }
            for _ in 0..fires {
                let act = att.active_idx as usize;
                let mut best_c = None;
                let mut best_hp = i8::MAX;
                for off in 0..MAX_CHARS {
                    let c = (act + off) % MAX_CHARS;
                    let ch = &att.characters[c];
                    if ch.is_alive() && ch.hp < best_hp {
                        best_hp = ch.hp;
                        best_c = Some(c);
                    }
                }
                if let Some(c) = best_c {
                    att.characters[c].hp = (att.characters[c].hp + 1).min(att.characters[c].max_hp);
                    trigger_on_damaged_or_healed_equip(reg, att, c);
                    if let Some(sidx) = reg.find_status_idx(303053) {
                        add_char_status(reg, att, c, sidx);
                    }
                }
            }
        }
        // Lauma talent O Lips, Weave Me Songs and Psalms (217111): on Bloom/LunarBloom (1/round, if any injured) -> heal myMostInjured 2
        if matches!(r, Reaction::Bloom | Reaction::LunarBloom) {
            let att = &mut state.players[attacker as usize];
            let has_injured = att
                .characters
                .iter()
                .any(|c| c.is_alive() && c.hp < c.max_hp);
            if has_injured {
                let mut fired = false;
                for ch in &mut att.characters {
                    if ch.is_alive()
                        && ch.talent_idx != INVALID_DEF
                        && reg.cards[ch.talent_idx as usize].official_id == 217111
                        && ch.talent_round_used == 0
                    {
                        ch.talent_round_used = 1;
                        fired = true;
                        break;
                    }
                }
                if fired {
                    let act = att.active_idx as usize;
                    let mut best_c = None;
                    let mut best_missing = i8::MIN;
                    for off in 0..MAX_CHARS {
                        let c = (act + off) % MAX_CHARS;
                        let ch = &att.characters[c];
                        if ch.is_alive() {
                            let missing = ch.max_hp - ch.hp;
                            if missing > best_missing {
                                best_missing = missing;
                                best_c = Some(c);
                            }
                        }
                    }
                    if let Some(c) = best_c {
                        att.characters[c].hp =
                            (att.characters[c].hp + 2).min(att.characters[c].max_hp);
                        trigger_on_damaged_or_healed_equip(reg, att, c);
                    }
                }
            }
        }
        fire_post_reaction_passives(reg, state, attacker, defender, r);
    }
    // Ororon passive NightshadeSynesthesia (14164) `on dealDamage` (1/round, Hydro/Electro, not self):
    // gain 1 Nightsoul (max 2) AFTER dealReaction has had a chance to consume 2 Nightsoul.
    if matches!(dmg_type, DamageType::Hydro | DamageType::Electro)
        && attacker != defender
        && let Some(ns_idx) = reg.find_status_idx(114163)
    {
        let att = &mut state.players[attacker as usize];
        if let Some(oc) = att.characters.iter().position(|ch| {
            ch.is_alive()
                && reg.characters[ch.def_idx as usize].official_id == 1416
                && ch.elem_skill_used_round == 0
        }) {
            att.characters[oc].elem_skill_used_round = 1;
            if let Some(st) = att.characters[oc]
                .statuses
                .iter_mut()
                .find(|s| s.def_idx == ns_idx)
            {
                st.counter = (st.counter + 1).min(2);
                st.usage = st.counter as u8;
            } else {
                add_char_status(reg, att, oc, ns_idx);
                if let Some(st) = att.characters[oc]
                    .statuses
                    .iter_mut()
                    .find(|s| s.def_idx == ns_idx)
                {
                    st.counter = 1;
                    st.usage = 1;
                }
            }
        }
    }
    if let Some(restored_hp) = immuned_restore_after_swirl {
        state.players[defender as usize].characters[target_idx].hp = restored_hp;
    }
    // Arlecchino AllReprisalsAndArrearsMineToBear (213141): consume 1 BondOfLife (122) AFTER
    // reaction-triggered follow-up damage (e.g. BloomBlessingOvergrow 303062) has settled!
    if (*batch_damaged_mask & 0x40) != 0 {
        *batch_damaged_mask &= !0x40;
        let p = &mut state.players[defender as usize];
        if let Some(bpos) = p.characters[target_idx]
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 122 && st.usage > 0)
        {
            let mut rem = false;
            if let Some(st_mut) = p.characters[target_idx].statuses.get_mut(bpos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                p.characters[target_idx].statuses.remove(bpos);
                recompute_listen_mask(reg, p);
            }
        }
    }
    // Settle DarkShadow (122043) `on damaged` if not inside a nested damage batch
    if DEFERRED_SEEDS.with(|c| c.get().depth == 0) {
        settle_dark_shadow_barrier(reg, state, defender);
    }
}

fn fire_post_reaction_passives(
    reg: &Registry,
    state: &mut GameState,
    attacker: u8,
    defender: u8,
    r: Reaction,
) {
    // Record reaction elements in `state.phase_reaction_mask` for `hasPhaseReaction` (Collei Sprout 117012, Clorinde 214121)
    let elem_bits: u8 = match r {
        Reaction::Melt => (1 << (DamageType::Cryo as u8)) | (1 << (DamageType::Pyro as u8)),
        Reaction::Vaporize => (1 << (DamageType::Hydro as u8)) | (1 << (DamageType::Pyro as u8)),
        Reaction::Overloaded => {
            (1 << (DamageType::Pyro as u8)) | (1 << (DamageType::Electro as u8))
        }
        Reaction::Superconduct => {
            (1 << (DamageType::Cryo as u8)) | (1 << (DamageType::Electro as u8))
        }
        Reaction::ElectroCharged | Reaction::LunarElectroCharged => {
            (1 << (DamageType::Hydro as u8)) | (1 << (DamageType::Electro as u8))
        }
        Reaction::Frozen => (1 << (DamageType::Cryo as u8)) | (1 << (DamageType::Hydro as u8)),
        Reaction::SwirlCryo => (1 << (DamageType::Anemo as u8)) | (1 << (DamageType::Cryo as u8)),
        Reaction::SwirlHydro => (1 << (DamageType::Anemo as u8)) | (1 << (DamageType::Hydro as u8)),
        Reaction::SwirlPyro => (1 << (DamageType::Anemo as u8)) | (1 << (DamageType::Pyro as u8)),
        Reaction::SwirlElectro => {
            (1 << (DamageType::Anemo as u8)) | (1 << (DamageType::Electro as u8))
        }
        Reaction::CrystallizeCryo => {
            (1 << (DamageType::Geo as u8)) | (1 << (DamageType::Cryo as u8))
        }
        Reaction::CrystallizeHydro | Reaction::LunarCrystallizeHydro => {
            (1 << (DamageType::Geo as u8)) | (1 << (DamageType::Hydro as u8))
        }
        Reaction::CrystallizePyro => {
            (1 << (DamageType::Geo as u8)) | (1 << (DamageType::Pyro as u8))
        }
        Reaction::CrystallizeElectro => {
            (1 << (DamageType::Geo as u8)) | (1 << (DamageType::Electro as u8))
        }
        Reaction::Burning => (1 << (DamageType::Dendro as u8)) | (1 << (DamageType::Pyro as u8)),
        Reaction::Bloom | Reaction::LunarBloom => {
            (1 << (DamageType::Dendro as u8)) | (1 << (DamageType::Hydro as u8))
        }
        Reaction::Quicken => (1 << (DamageType::Dendro as u8)) | (1 << (DamageType::Electro as u8)),
    };
    if attacker == state.current_turn {
        state.phase_reaction_mask |= elem_bits;
    }
    // Flower of Paradise Lost (312028):
    // - `on damaged` (Dendro or Dendro-related reaction on enemy): crystal += 1 (max 5)
    // - `on reaction` (`caller.isMine()`, crystal == 5, shares perRound 2 with actionPhase): +1 Omni & draw 1
    if attacker != defender {
        let is_dendro_rel = matches!(
            r,
            Reaction::Burning | Reaction::Bloom | Reaction::LunarBloom | Reaction::Quicken
        );
        let mut fpl_fires = 0u8;
        for ch in &mut state.players[attacker as usize].characters {
            if ch.is_alive()
                && ch.artifact_idx != INVALID_DEF
                && reg.cards[ch.artifact_idx as usize].official_id == 312028
            {
                let mut crys = ch.artifact_match_used >> 4;
                if is_dendro_rel && crys < 5 {
                    crys += 1;
                    ch.artifact_match_used = (crys << 4) | (ch.artifact_match_used & 0x0F);
                }
                if crys >= 5 && ch.artifact_round_used < 2 {
                    ch.artifact_round_used += 1;
                    fpl_fires += 1;
                }
            }
        }
        for _ in 0..fpl_fires {
            state.players[attacker as usize].dice.add(DiceType::Omni, 1);
            draw_cards_with_triggers(reg, state, attacker, 1);
        }
    }
    // BloomBlessingOvergrow (303062): `on dealReaction` (1/round) -> deal 1 Hydro to oppActivePrioritized
    if attacker != defender {
        let mut overgrow_fires = 0u8;
        for sp in state.players[attacker as usize].supports.iter_mut() {
            if reg.cards[sp.def_idx as usize].official_id == 303062 && sp.round_used == 0 {
                sp.round_used = 1;
                overgrow_fires += 1;
            }
        }
        for _ in 0..overgrow_fires {
            if check_winner(state) {
                break;
            }
            let def_p = &state.players[defender as usize];
            let tgt = if def_p.active().is_alive() {
                def_p.active_idx as usize
            } else if let Some(nx) = def_p.next_alive_idx(def_p.active_idx) {
                nx as usize
            } else {
                break;
            };
            apply_damage(
                reg,
                state,
                attacker,
                defender,
                tgt,
                DamageType::Hydro,
                1,
                SkillType::Passive,
            );
        }
    }
    // Citlali MamaloacosFrigidRain (211141): on Frozen or Melt dealt to opp (1/round) -> add 211142
    if defender != attacker && matches!(r, Reaction::Frozen | Reaction::Melt) {
        let att = &mut state.players[attacker as usize];
        let mut fire_mfr = false;
        for ch in &mut att.characters {
            if ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 211141
                && ch.talent_round_used == 0
            {
                ch.talent_round_used = 1;
                fire_mfr = true;
                break;
            }
        }
        if fire_mfr && let Some(m_idx) = reg.find_status_idx(211142) {
            add_combat_status(reg, att, m_idx);
        }
    }

    // Skirk (1116/6605) passive 11164: on Frozen/SwirlCryo/Superconduct/CrystallizeCryo (3/round) -> create VoidRift (111163)
    if matches!(
        r,
        Reaction::Frozen | Reaction::SwirlCryo | Reaction::Superconduct | Reaction::CrystallizeCryo
    ) && (state.players[attacker as usize].special_flags & special_flag::HAS_SKIRK) != 0
        && let Some(vr_idx) = reg.find_card_idx(111163)
    {
        let att = &mut state.players[attacker as usize];
        for ch in &mut att.characters {
            if ch.is_alive()
                && matches!(reg.characters[ch.def_idx as usize].official_id, 1116 | 6605)
                && ch.elem_skill_used_round < 3
            {
                ch.elem_skill_used_round += 1;
                if att.hands.len() < MAX_HANDS {
                    att.hands.push(HandCard {
                        def_idx: vr_idx,
                        cost_delta: 0,
                        conductive: 0,
                    });
                }
                break;
            }
        }
    }
    // Ifa talent TacticalWarmCompressBandaging (215151): on Swirl/EC/LEC reaction (2/round), heal 1 myMostInjured
    if matches!(
        r,
        Reaction::SwirlCryo
            | Reaction::SwirlHydro
            | Reaction::SwirlPyro
            | Reaction::SwirlElectro
            | Reaction::ElectroCharged
            | Reaction::LunarElectroCharged
    ) {
        let fire_ifa = state.players[attacker as usize]
            .characters
            .iter()
            .position(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 215151
                    && ch.talent_round_used < 2
            });
        if let Some(ic) = fire_ifa {
            state.players[attacker as usize].characters[ic].talent_round_used += 1;
            execute_ops(
                reg,
                state,
                attacker,
                0,
                &[EffectOp::HealMostInjured { value: 1 }],
                SkillType::Passive,
            );
        }
    }
    // Escoffier AllspectrumMultiuseCookingMek (111159): on ANY Cryo-related reaction (listenTo all, usage 2) -> create food card
    if matches!(
        r,
        Reaction::Melt
            | Reaction::Superconduct
            | Reaction::Frozen
            | Reaction::SwirlCryo
            | Reaction::CrystallizeCryo
    ) {
        let p_order = if attacker == defender {
            [attacker as usize, (attacker ^ 1) as usize]
        } else {
            [attacker as usize, defender as usize]
        };
        for p_idx in p_order {
            if (state.players[p_idx].special_flags & special_flag::HAS_ESCOFFIER_MEK) != 0
                && let Some(pos) = state.players[p_idx]
                    .supports
                    .iter()
                    .position(|sp| reg.cards[sp.def_idx as usize].official_id == 111159)
            {
                let mut remove = false;
                if let Some(sp_mut) = state.players[p_idx].supports.get_mut(pos) {
                    sp_mut.usage = sp_mut.usage.saturating_sub(1);
                    if sp_mut.usage == 0 {
                        remove = true;
                    }
                }
                if remove {
                    state.players[p_idx].supports.remove(pos);
                    recompute_listen_mask(reg, &mut state.players[p_idx]);
                }
                if state.players[p_idx].hands.len() < MAX_HANDS
                    && let Some(fidx) = reg.find_card_idx(111152)
                {
                    state.players[p_idx].hands.push(HandCard {
                        def_idx: fidx,
                        cost_delta: 0,
                        conductive: 0,
                    });
                }
            }
        }
    }
    // Navia MutualAssistanceNetwork (16084): on Geo-related reaction on enemy -> create 3 CrystalShrapnel (116081) in pile
    if matches!(
        r,
        Reaction::CrystallizeCryo
            | Reaction::CrystallizeHydro
            | Reaction::CrystallizePyro
            | Reaction::CrystallizeElectro
            | Reaction::LunarCrystallizeHydro
    ) && attacker != defender
        && let Some(cs_idx) = reg.find_card_idx(116081)
    {
        let att = &mut state.players[attacker as usize];
        if att
            .characters
            .iter()
            .any(|ch| ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1608)
        {
            for _ in 0..3 {
                if att.pile.len() < MAX_PILE {
                    att.pile.push(cs_idx);
                }
            }
        }
    }
    if (state.players[attacker as usize].special_flags & special_flag::HAS_CITLALI_ITZPAPA) != 0 {
        trigger_citlali_nightsoul_gain(reg, state, attacker);
    }
    // Emilie LumidouceCaseLevel1 (117101) `on dealDamage` when Burning reaction occurs:
    // transform in-place into LumidouceCaseLevel2 (117102).
    if r == Reaction::Burning
        && let Some(l2_idx) = reg.find_summon_idx(117102)
    {
        let att = &mut state.players[attacker as usize];
        for sm in att.summons.iter_mut() {
            if reg.summons[sm.def_idx as usize].official_id == 117101 {
                sm.def_idx = l2_idx;
            }
        }
    }
    // Ororon passive NightshadeSynesthesia (14164) `on dealReaction` (ElectroCharged / LunarElectroCharged):
    // if Ororon has >= 2 Nightsoul (114163), consume 2 (autoDispose) and deal 1 Electro to oppActivePrioritized.
    if matches!(r, Reaction::ElectroCharged | Reaction::LunarElectroCharged) && attacker != defender
    {
        let trigger_ororon = {
            let att = &mut state.players[attacker as usize];
            let mut fired = false;
            for ch in &mut att.characters {
                if ch.is_alive()
                    && reg.characters[ch.def_idx as usize].official_id == 1416
                    && let Some(npos) = ch.statuses.iter().position(|st| {
                        reg.statuses[st.def_idx as usize].official_id == 114163 && st.counter >= 2
                    })
                {
                    ch.statuses.remove(npos);
                    fired = true;
                    break;
                }
            }
            if fired {
                recompute_listen_mask(reg, att);
            }
            fired
        };
        if trigger_ororon {
            let def_p = &state.players[defender as usize];
            let act = def_p.active_idx as usize;
            let tgt = if def_p.characters[act].is_alive() {
                Some(act)
            } else {
                def_p.next_alive_idx(act as u8).map(usize::from)
            };
            if let Some(t) = tgt {
                // Temporarily suppress Ororon's own `on dealDamage` (14164 does not self-trigger)
                let saved = state.players[attacker as usize]
                    .characters
                    .iter()
                    .find(|ch| {
                        ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1416
                    })
                    .map(|ch| ch.elem_skill_used_round);
                for ch in &mut state.players[attacker as usize].characters {
                    if ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1416 {
                        ch.elem_skill_used_round = 1;
                    }
                }
                apply_damage(
                    reg,
                    state,
                    attacker,
                    defender,
                    t,
                    DamageType::Electro,
                    1,
                    SkillType::Passive,
                );
                if let Some(prev) = saved {
                    for ch in &mut state.players[attacker as usize].characters {
                        if ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1416
                        {
                            ch.elem_skill_used_round = prev;
                        }
                    }
                }
            }
        }
    }
    // Chevreuse VerticalForceCoordination (113135): on opp taking Overloaded (1/round) -> create OverchargedBall (113131) in hand
    if r == Reaction::Overloaded
        && attacker != defender
        && let Some(ob_idx) = reg.find_card_idx(113131)
    {
        let att = &mut state.players[attacker as usize];
        let mut create_ball = false;
        'vfc: for ch in &mut att.characters {
            if !ch.is_alive() {
                continue;
            }
            if reg.characters[ch.def_idx as usize].official_id == 1313
                && (ch.elem_skill_used_round & 0x80) == 0
            {
                ch.elem_skill_used_round |= 0x80;
                create_ball = true;
                break 'vfc;
            }
            for st in ch.statuses.iter_mut() {
                if reg.statuses[st.def_idx as usize].official_id == 113135 && st.round_used == 0 {
                    st.round_used = 1;
                    create_ball = true;
                    break 'vfc;
                }
            }
        }
        if create_ball {
            let in_skill = DEFERRED_SEEDS.with(|c| c.get().depth > 0);
            if in_skill {
                state.skip_next_turn_mask |= 1u8 << (2 + attacker);
            } else if att.hands.len() < MAX_HANDS {
                att.hands.push(HandCard {
                    def_idx: ob_idx,
                    cost_delta: 0,
                    conductive: NOT_IN_INITIAL_PILE_BIT,
                });
                trigger_puff_pops(reg, att);
            }
        }
    }
    // Ororon talent TrailsAmidstTheForestFog (214161): mark once/round consumed AFTER Swirl/EC batch settles.
    if r == Reaction::ElectroCharged {
        let mut defer_consume = false;
        // If inside Swirl, wait until Swirl completes; otherwise mark immediately.
        // Note: `fire_post_reaction_passives` is called per reaction; for Swirl, the outer Swirl
        // reaction calls `fire_post_reaction_passives` AFTER all standby EC reactions finish!
        if state.players[attacker as usize]
            .characters
            .iter()
            .any(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 214161
                    && ch.talent_round_used == 0
            })
        {
            // Only defer when Swirl is still in flight (`phase_reaction_mask` has Anemo bit set)
            defer_consume = (state.phase_reaction_mask & (1 << (DamageType::Anemo as u8))) != 0;
        }
        if !defer_consume {
            for ch in &mut state.players[attacker as usize].characters {
                if ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 214161
                {
                    ch.talent_round_used = 1;
                }
            }
        }
    } else if matches!(
        r,
        Reaction::SwirlCryo | Reaction::SwirlHydro | Reaction::SwirlPyro | Reaction::SwirlElectro
    ) && (state.phase_reaction_mask
        & ((1 << (DamageType::Hydro as u8)) | (1 << (DamageType::Electro as u8))))
        == ((1 << (DamageType::Hydro as u8)) | (1 << (DamageType::Electro as u8)))
    {
        for ch in &mut state.players[attacker as usize].characters {
            if ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 214161
            {
                ch.talent_round_used = 1;
            }
        }
    }
}

fn on_summon_entered(reg: &Registry, state: &mut GameState, _owner: u8) {
    // Linnea passive (16144): when ANY summon enters either side's field (1/round) -> add SummonDMGBonus (218)
    if let Some(sdb_idx) = reg.find_status_idx(218) {
        for player in &mut state.players {
            let mut fire = false;
            for ch in &mut player.characters {
                if ch.is_alive()
                    && reg.characters[ch.def_idx as usize].official_id == 1614
                    && ch.elem_skill_used_round == 0
                {
                    ch.elem_skill_used_round = 1;
                    fire = true;
                    break;
                }
            }
            if fire {
                add_combat_status(reg, player, sdb_idx);
            }
        }
    }
}

fn has_any_shield_or_barrier(reg: &Registry, p: &PlayerState) -> bool {
    let is_sb = |sdef: &crate::card_def::StatusDef| {
        sdef.triggers
            .iter()
            .any(|t| matches!(t, TriggerKind::ReduceDamage { .. }))
    };
    if p.combat_statuses
        .iter()
        .any(|st| is_sb(&reg.statuses[st.def_idx as usize]))
    {
        return true;
    }
    p.characters.iter().any(|ch| {
        ch.is_alive()
            && ch
                .statuses
                .iter()
                .any(|st| is_sb(&reg.statuses[st.def_idx as usize]))
    })
}

fn has_target_shield_or_barrier(reg: &Registry, p: &PlayerState, target_idx: usize) -> bool {
    let is_sb = |sdef: &crate::card_def::StatusDef| {
        sdef.triggers
            .iter()
            .any(|t| matches!(t, TriggerKind::ReduceDamage { .. }))
    };
    p.combat_statuses
        .iter()
        .any(|st| is_sb(&reg.statuses[st.def_idx as usize]))
        || p.characters[target_idx]
            .statuses
            .iter()
            .any(|st| is_sb(&reg.statuses[st.def_idx as usize]))
}

fn trigger_seamless_shield_proc(reg: &Registry, state: &mut GameState, who: u8) {
    let opp = who ^ 1;
    let def_idx = state.players[opp as usize].active_idx as usize;
    apply_damage(
        reg,
        state,
        who,
        opp,
        def_idx,
        DamageType::Dendro,
        1,
        SkillType::Passive,
    );
    let p = &mut state.players[who as usize];
    let a = p.active_idx as usize;
    if p.characters[a].is_alive() {
        p.characters[a].hp = (p.characters[a].hp + 1).min(p.characters[a].max_hp);
        trigger_on_damaged_or_healed_equip(reg, p, a);
        let has_baizhu_t = p.characters.iter().any(|ch| {
            ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 217051
        });
        if has_baizhu_t {
            let elem = reg.characters[p.characters[a].def_idx as usize].element;
            p.dice.add(elem, 1);
        }
    }
}

fn on_pile_card_discarded(reg: &Registry, state: &mut GameState, who: u8, _cidx: DefIdx) {
    let p = &mut state.players[who as usize];
    let mut grant_res = [false; MAX_CHARS];
    for (c, ch) in p.characters.iter_mut().enumerate() {
        if !ch.is_alive() {
            continue;
        }
        for st in ch.statuses.iter_mut() {
            if reg.statuses[st.def_idx as usize].official_id == 123052 {
                st.counter = st.counter.saturating_add(1);
                if st.counter % 6 == 0 {
                    grant_res[c] = true;
                }
                break;
            }
        }
    }
    if let Some(res_idx) = reg.find_status_idx(123051) {
        for (c, &g) in grant_res.iter().enumerate() {
            if g {
                add_char_status(reg, p, c, res_idx);
            }
        }
    }
}

fn fire_on_switch_active_hooks(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    prev_active: usize,
    target_idx: usize,
) {
    // Switching out interrupts any preparingSkill status on `prev_active` (including MistBubbleLockdownPreparing 122053,
    // which also disposes MistBubbleSlime 122051 if its usage reached 0).
    {
        let p = &mut state.players[who as usize];
        let mut had_mist_prep = false;
        let mut removed_any = false;
        let mut si = 0;
        while si < p.characters[prev_active].statuses.len() {
            let sd =
                &reg.statuses[p.characters[prev_active].statuses.as_slice()[si].def_idx as usize];
            if sd.official_id == 122053 {
                had_mist_prep = true;
                p.characters[prev_active].statuses.remove(si);
                removed_any = true;
            } else if (sd.prepare_skill_idx != INVALID_DEF
                && !matches!(
                    sd.official_id,
                    115051 | 115053 | 115054 | 115055 | 115056 | 113161 | 115178
                ))
                || matches!(sd.official_id, 301303 | 301305)
            {
                p.characters[prev_active].statuses.remove(si);
                removed_any = true;
            } else {
                si += 1;
            }
        }
        if had_mist_prep {
            let ch = &mut p.characters[prev_active];
            if ch.technique_idx != INVALID_DEF
                && reg.cards[ch.technique_idx as usize].official_id == 122051
                && ch.technique_usage == 0
            {
                ch.technique_idx = INVALID_DEF;
                removed_any = true;
            }
        }
        if removed_any {
            recompute_listen_mask(reg, p);
        }
    }
    // Eremite Floral Ring-Dancer SpiritSerpentsSwirl (227031) + SpiritOfOmenDendroSpiritserpent (127032):
    // on switchActive into a character equipped with 127032 while Eremite (2703) has talent 227031 (1/round per equipped card) -> deal 1 Dendro
    {
        let has_eremite_talent = state.players[who as usize].characters.iter().any(|ch| {
            ch.is_alive()
                && reg.characters[ch.def_idx as usize].official_id == 2703
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 227031
        });
        let fire_serpent = has_eremite_talent && {
            let ch = &mut state.players[who as usize].characters[target_idx];
            if ch.is_alive()
                && ch.technique_idx != INVALID_DEF
                && reg.cards[ch.technique_idx as usize].official_id == 127032
                && (ch.elem_skill_used_round & 0x40) == 0
            {
                ch.elem_skill_used_round |= 0x40;
                true
            } else {
                false
            }
        };
        if fire_serpent && !check_winner(state) {
            let opp = who ^ 1;
            let def_idx = state.players[opp as usize].active_idx as usize;
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Dendro,
                1,
                SkillType::Passive,
            );
        }
    }
    // Mualani talent NightRealmsGiftCrestsAndTroughs (212141): on switchActive to Mualani with summons (1/round),
    // trigger 1 random friendly summon's End Phase effect
    {
        let t_ch = state.players[who as usize].characters[target_idx];
        if t_ch.is_alive()
            && t_ch.talent_idx != INVALID_DEF
            && reg.cards[t_ch.talent_idx as usize].official_id == 212141
            && t_ch.talent_round_used == 0
            && !state.players[who as usize].summons.is_empty()
        {
            state.players[who as usize].characters[target_idx].talent_round_used += 1;
            let pick = state
                .rng
                .next_bound(state.players[who as usize].summons.len());
            trigger_single_summon_end_phase(reg, state, who, pick);
        }
    }
    // Lisa PulsatingWitch (214091): on switchActive to Lisa (1/round) -> attach ConductiveLisa (114091) to opp active
    {
        let fire_pw = {
            let ch = &mut state.players[who as usize].characters[target_idx];
            if ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 214091
                && ch.talent_round_used == 0
            {
                ch.talent_round_used = 1;
                true
            } else {
                false
            }
        };
        if fire_pw && let Some(cl_idx) = reg.find_status_idx(114091) {
            let opp_p = &mut state.players[(who ^ 1) as usize];
            let oa = opp_p.active_idx as usize;
            add_char_status(reg, opp_p, oa, cl_idx);
        }
    }
    // Jahoda BackstreetGuile (215161): on switchActive to Jahoda (1/round) when opp.hands >= my.hands ->
    // copy randomSubset(opp.hands, 2) into my.hands
    {
        let opp_idx = (who ^ 1) as usize;
        let my_len = state.players[who as usize].hands.len();
        let opp_len = state.players[opp_idx].hands.len();
        let fire_bg = opp_len >= my_len && {
            let ch = &mut state.players[who as usize].characters[target_idx];
            if ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 215161
                && ch.talent_round_used == 0
            {
                ch.talent_round_used = 1;
                true
            } else {
                false
            }
        };
        if fire_bg && opp_len > 0 {
            let k = opp_len.min(2);
            let mut idxs = [0usize; MAX_HANDS];
            for (i, slot) in idxs.iter_mut().take(opp_len).enumerate() {
                *slot = i;
            }
            for i in ((opp_len - k)..opp_len).rev() {
                let j = state.rng.next_bound(i + 1);
                idxs.swap(i, j);
            }
            let mut copied = [INVALID_DEF; 2];
            for (ci, &hi) in idxs[(opp_len - k)..opp_len].iter().enumerate() {
                copied[ci] = state.players[opp_idx].hands.as_slice()[hi].def_idx;
            }
            let my_p = &mut state.players[who as usize];
            for &def_idx in copied.iter().take(k) {
                if my_p.hands.len() < MAX_HANDS {
                    my_p.hands.push(HandCard {
                        def_idx,
                        cost_delta: 0,
                        conductive: NOT_IN_INITIAL_PILE_BIT,
                    });
                }
            }
        }
    }
    // Mualani BiteyShark (112142): on ANY switchActive while Mualani is active -> consume 1 Nightsoul & attach BiteTarget (112143) to opp active
    for mp in [who, who ^ 1] {
        let act_i = state.players[mp as usize].active_idx as usize;
        let has_bs = state.players[mp as usize].characters[act_i].is_alive()
            && state.players[mp as usize].characters[act_i].technique_idx != INVALID_DEF
            && reg.cards[state.players[mp as usize].characters[act_i].technique_idx as usize]
                .official_id
                == 112142;
        if has_bs {
            let mut consumed = false;
            let mut depleted_pos: Option<usize> = None;
            for (si, st) in state.players[mp as usize].characters[act_i]
                .statuses
                .iter_mut()
                .enumerate()
            {
                if reg.statuses[st.def_idx as usize].is_nightsoul && st.counter > 0 {
                    st.counter -= 1;
                    consumed = true;
                    if st.counter == 0 {
                        depleted_pos = Some(si);
                    }
                    break;
                }
            }
            if let Some(si) = depleted_pos {
                state.players[mp as usize].characters[act_i]
                    .statuses
                    .remove(si);
                state.players[mp as usize].characters[act_i].technique_idx = INVALID_DEF;
                recompute_listen_mask(reg, &mut state.players[mp as usize]);
            }
            if consumed && let Some(bt_idx) = reg.find_status_idx(112143) {
                let opp_m = mp ^ 1;
                let oa = state.players[opp_m as usize].active_idx as usize;
                if state.players[opp_m as usize].characters[oa].is_alive() {
                    add_char_status(reg, &mut state.players[opp_m as usize], oa, bt_idx);
                }
            }
        }
    }
    // Liu Su (322012): on switchActive (including Overloaded forced switches) when target has 0 energy (usage 2, 1/round) -> +1 energy
    {
        let p = &mut state.players[who as usize];
        if p.characters[target_idx].is_alive()
            && p.characters[target_idx].energy == 0
            && let Some(ls_pos) = p.supports.iter().position(|sp| {
                reg.cards[sp.def_idx as usize].official_id == 322012 && sp.round_used == 0
            })
        {
            let max_e = p.characters[target_idx].max_energy;
            p.characters[target_idx].energy = (p.characters[target_idx].energy + 1).min(max_e);
            let mut rem = false;
            if let Some(sp_mut) = p.supports.get_mut(ls_pos) {
                sp_mut.round_used = 1;
                sp_mut.usage = sp_mut.usage.saturating_sub(1);
                if sp_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                p.supports.remove(ls_pos);
                recompute_listen_mask(reg, p);
            }
        }
    }
    // Wanderer Descent (115062): when switching away from holder after cost discount triggered (counter == 1) -> remove & deal 1 Anemo
    if prev_active < MAX_CHARS
        && let Some(d_pos) = state.players[who as usize].characters[prev_active]
            .statuses
            .iter()
            .position(|st| {
                reg.statuses[st.def_idx as usize].official_id == 115062 && st.counter != 0
            })
    {
        state.players[who as usize].characters[prev_active]
            .statuses
            .remove(d_pos);
        recompute_listen_mask(reg, &mut state.players[who as usize]);
        let opp = who ^ 1;
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Anemo,
            1,
            SkillType::Passive,
        );
    }
    // Consecrated Flying Serpent DeathlyCycloneInEffect (125032): on switchActive -> generate 1 die of active char's element & dispose
    if let Some(dc_pos) = state.players[who as usize]
        .combat_statuses
        .iter()
        .position(|st| reg.statuses[st.def_idx as usize].official_id == 125032)
    {
        let p = &mut state.players[who as usize];
        p.combat_statuses.remove(dc_pos);
        let elem = reg.characters[p.characters[target_idx].def_idx as usize].element;
        p.dice.add(elem, 1);
        recompute_listen_mask(reg, p);
    }
    // CollectiveOfPlenty (321028): on switchActive -> attach Exercise (301025, +2 layers) to switched-in character
    if state.players[who as usize]
        .supports
        .iter()
        .any(|sp| reg.cards[sp.def_idx as usize].official_id == 321028)
    {
        add_exercise(reg, &mut state.players[who as usize], target_idx, 2);
    }
    // Xianyun DriftcloudWave (115104): on switchActive into holder -> consume 1 usage, deal 1 Anemo
    if let Some(dw_pos) = state.players[who as usize].characters[target_idx]
        .statuses
        .iter()
        .position(|st| reg.statuses[st.def_idx as usize].official_id == 115104)
    {
        let mut rem = false;
        if let Some(st_mut) = state.players[who as usize].characters[target_idx]
            .statuses
            .get_mut(dw_pos)
        {
            st_mut.usage = st_mut.usage.saturating_sub(1);
            if st_mut.usage == 0 {
                rem = true;
            }
        }
        if rem {
            state.players[who as usize].characters[target_idx]
                .statuses
                .remove(dw_pos);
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
            DamageType::Anemo,
            1,
            SkillType::Passive,
        );
    }
    // Dahlia SacramentalShower (112152): on my switch -> +1 random basic die; on opp switch -> 1 Hydro to opp active
    if let Some(spos) = state.players[who as usize]
        .combat_statuses
        .iter()
        .position(|st| reg.statuses[st.def_idx as usize].official_id == 112152)
    {
        state.players[who as usize].combat_statuses.remove(spos);
        recompute_listen_mask(reg, &mut state.players[who as usize]);
        let dt = DiceType::ALL_ELEMENTS[state.rng.next_bound(7)];
        state.players[who as usize].dice.add(dt, 1);
    }
    let opp_s = who ^ 1;
    if let Some(spos) = state.players[opp_s as usize]
        .combat_statuses
        .iter()
        .position(|st| reg.statuses[st.def_idx as usize].official_id == 112152)
    {
        state.players[opp_s as usize].combat_statuses.remove(spos);
        recompute_listen_mask(reg, &mut state.players[opp_s as usize]);
        let def_idx = state.players[who as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            opp_s,
            who,
            def_idx,
            DamageType::Hydro,
            1,
            SkillType::Passive,
        );
    }
    // Iansan CaloricBalancingPlan01 (14144): while in NightsoulsBlessing (114141),
    // every 2nd switchActive (up to 3/round): if nightsoul == 2 heal myMostInjured 1, else +1 nightsoul
    {
        let mut iansan_heal = false;
        let p = &mut state.players[who as usize];
        for ch in &mut p.characters {
            if ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1414 {
                for st in ch.statuses.iter_mut() {
                    if reg.statuses[st.def_idx as usize].official_id == 114141 {
                        st.duration = st.duration.wrapping_add(1);
                        if st.duration.is_multiple_of(2) && st.round_used < 3 {
                            st.round_used += 1;
                            if st.counter >= 2 {
                                iansan_heal = true;
                            } else {
                                st.counter = (st.counter + 1).min(2);
                            }
                        }
                        break;
                    }
                }
                break;
            }
        }
        if iansan_heal {
            execute_ops(
                reg,
                state,
                who,
                0,
                &[EffectOp::HealMostInjured { value: 1 }],
                SkillType::Passive,
            );
        }
    }
    // Fire combatStatus `on switchActive` triggers (e.g. Chasca IntentToCover 115118, Kuki GrassRingOfSanctification 114111, Kirara UrgentNekoParcel 117071)
    if (state.players[who as usize].listen_mask & event_mask::ON_SWITCH_ACTIVE) != 0 {
        let prev_char_id = reg.characters
            [state.players[who as usize].characters[prev_active].def_idx as usize]
            .official_id;
        let mut ci = 0;
        while ci < state.players[who as usize].combat_statuses.len() {
            let st = state.players[who as usize].combat_statuses.as_slice()[ci];
            if reg.statuses[st.def_idx as usize].official_id == 117071 && prev_char_id != 1707 {
                ci += 1;
                continue;
            }
            let mut fired_ops: Option<&'static [EffectOp]> = None;
            let mut remove = false;
            for tr in reg.statuses[st.def_idx as usize].triggers {
                if let TriggerKind::OnSwitchActiveOps {
                    per_round_limit,
                    ops,
                } = *tr
                    && (per_round_limit == 0 || st.round_used < per_round_limit)
                {
                    fired_ops = Some(ops);
                    if let Some(st_mut) = state.players[who as usize].combat_statuses.get_mut(ci) {
                        st_mut.round_used += 1;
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
                if reg.statuses[st.def_idx as usize].official_id == 113132 {
                    // Chevreuse SecondaryExplosiveShells (113132): damages owner's switched-in char by 1 Pyro
                    let tgt = state.players[who as usize].active_idx as usize;
                    apply_damage(
                        reg,
                        state,
                        who ^ 1,
                        who,
                        tgt,
                        DamageType::Pyro,
                        1,
                        SkillType::Passive,
                    );
                } else {
                    execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                }
            }
            if !remove {
                ci += 1;
            }
        }
    }
}

#[inline]
fn trigger_nefer_lunar_bloom(reg: &Registry, p: &mut PlayerState) {
    if (p.special_flags & special_flag::HAS_NEFER) == 0 {
        return;
    }
    if let Some(seed_idx) = reg.find_card_idx(117121) {
        let seed_cnt = p.hands.iter().filter(|h| h.def_idx == seed_idx).count();
        if seed_cnt < 3 {
            for ch in &mut p.characters {
                if ch.is_alive()
                    && reg.characters[ch.def_idx as usize].official_id == 1712
                    && ch.elem_skill_used_round < 2
                {
                    ch.elem_skill_used_round += 1;
                    if p.hands.len() < MAX_HANDS {
                        p.hands.push(HandCard {
                            def_idx: seed_idx,
                            cost_delta: 0,
                            conductive: 0,
                        });
                    }
                    break;
                }
            }
        }
    }
}

#[inline]
fn trigger_gravity_interference(
    reg: &Registry,
    state: &mut GameState,
    attacker: u8,
    defender: u8,
    r: Reaction,
) {
    if let Some(gpos) = state.players[attacker as usize]
        .combat_statuses
        .iter()
        .position(|st| reg.statuses[st.def_idx as usize].official_id == 112174)
    {
        state.players[attacker as usize]
            .combat_statuses
            .remove(gpos);
        recompute_listen_mask(reg, &mut state.players[attacker as usize]);
        let follow_dt = match r {
            Reaction::LunarElectroCharged => DamageType::Electro,
            Reaction::LunarBloom => DamageType::Dendro,
            _ => DamageType::Geo,
        };
        let def_idx = state.players[defender as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            attacker,
            defender,
            def_idx,
            follow_dt,
            1,
            SkillType::Passive,
        );
    }
}

/// Handle discarding a hand card: `on_discard_or_tune_card` plus card-specific `on selfDiscard`
/// triggers (Chasca `ShadowhuntShell*` `115113..=115117`, Mavuika `FlamestriderSoaringAscent` `113154`,
/// Skirk talent `FarToFall` `211161` on `VoidRift` `111163`).
fn on_card_discarded(reg: &Registry, state: &mut GameState, who: u8, rem: HandCard) {
    let rem_def = &reg.cards[rem.def_idx as usize];
    let rem_id = rem_def.official_id;
    let rem_cost = (i16::from(rem_def.cost.total_dice()) + i16::from(rem.cost_delta)).max(0) as u8;
    let p = &mut state.players[who as usize];
    on_discard_or_tune_card(reg, p, rem_cost);
    let shell_dt = match rem_id {
        115113 => Some(DamageType::Anemo),
        115114 => Some(DamageType::Pyro),
        115115 => Some(DamageType::Hydro),
        115116 => Some(DamageType::Electro),
        115117 => Some(DamageType::Cryo),
        _ => None,
    };
    if shell_dt.is_some()
        && p.pile.len() < MAX_PILE
        && let Some(sh_idx) = reg.find_card_idx(115113)
    {
        p.pile.push(sh_idx);
    }
    let opp = who ^ 1;
    // Consecrated Fanged Beast WitheredReedsEclipseTheSun (227051): on discard(124051) (1/round shared with playCard) -> draw 1
    if rem_id == 124051
        && let Some(fb_c) = state.players[who as usize]
            .characters
            .iter()
            .position(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 227051
                    && ch.talent_round_used == 0
            })
    {
        state.players[who as usize].characters[fb_c].talent_round_used = 1;
        draw_cards_with_triggers(reg, state, who, 1);
    }
    if let Some(dt) = shell_dt {
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(reg, state, who, opp, def_idx, dt, 1, SkillType::Passive);
    } else if rem_id == 113131 {
        // Chevreuse OverchargedBall (113131): on selfDiscard -> 1 Pyro to opp active
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Pyro,
            1,
            SkillType::Passive,
        );
    } else if rem_id == 127021 {
        // Guardian of Apep's Oasis AwakenMyKindred (127021): on selfDiscard -> summon ProliferatedOrganism01 (127022)
        if let Some(po_idx) = reg.find_summon_idx(127022) {
            add_summon(reg, &mut state.players[who as usize], po_idx);
            on_summon_entered(reg, state, who);
        }
    } else if rem_id == 113154 {
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Pyro,
            1,
            SkillType::Passive,
        );
    } else if rem_id == 111163
        && (state.players[who as usize].special_flags & special_flag::HAS_SKIRK) != 0
    {
        let mut fire_far_to_fall = false;
        for ch in &mut state.players[who as usize].characters {
            if ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 211161
                && ch.talent_round_used == 0
            {
                ch.talent_round_used = 1;
                fire_far_to_fall = true;
                break;
            }
        }
        if fire_far_to_fall {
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
}

#[inline]
fn on_discard_or_tune_card(reg: &Registry, p: &mut PlayerState, card_cost: u8) {
    // Central Laboratory Ruins (321021): +1 progress on discard/tune; every 3 -> +1 Omni; at 9 -> dispose
    let mut si = 0;
    while si < p.supports.len() {
        if reg.cards[p.supports.as_slice()[si].def_idx as usize].official_id == 321021 {
            let prog = {
                let sp = p.supports.get_mut(si).unwrap();
                sp.counter = sp.counter.saturating_add(1);
                sp.counter
            };
            if prog.is_multiple_of(3) {
                p.dice.add(DiceType::Omni, 1);
            }
            if prog >= 9 {
                p.supports.remove(si);
                recompute_listen_mask(reg, p);
                continue;
            }
        }
        si += 1;
    }
    // DeepDevourersDomain (122041, All-Devouring Narwhal): every 3 discarded/tuned cards -> extraMaxHealth
    // Packed into StatusInst fields: `usage` = cardCount (0..2) | (cost0 << 4), `round_used` = cost1, `counter` = pending extraMaxHealth
    if let Some(dpos) = p
        .combat_statuses
        .iter()
        .position(|st| reg.statuses[st.def_idx as usize].official_id == 122041)
    {
        let st = p.combat_statuses.get_mut(dpos).unwrap();
        let cnt = st.usage & 0x0F;
        let c = card_cost.min(15);
        match cnt {
            0 => {
                st.usage = 1 | (c << 4);
            }
            1 => {
                st.usage = (st.usage & 0xF0) | 2;
                st.round_used = c;
            }
            _ => {
                let c0 = st.usage >> 4;
                let c1 = st.round_used;
                let c2 = c;
                let distinct = if c0 == c1 && c1 == c2 {
                    1i8
                } else if c0 == c1 || c1 == c2 || c0 == c2 {
                    2i8
                } else {
                    3i8
                };
                st.counter = st.counter.saturating_add(4 - distinct);
                st.usage = 0;
                st.round_used = 0;
            }
        }
        // Pack `(total_max_cost << 4) | total_max_cost_count.min(15)` into `st.duration` (duration is 0 for 122041)
        let prev_max = st.duration >> 4;
        let prev_cnt = st.duration & 0x0F;
        if c == prev_max {
            st.duration = (prev_max << 4) | (prev_cnt + 1).min(15);
        } else if c > prev_max {
            st.duration = (c << 4) | 1;
        }
    }
}

#[inline]
fn trigger_on_damaged_or_healed_equip(reg: &Registry, p: &mut PlayerState, target_idx: usize) {
    // Splendor of Tranquil Waters (311508): listenTo samePlayer -> any ally damaged or healed increments lake by 1
    for ch in &mut p.characters {
        if ch.is_alive()
            && ch.weapon_idx != INVALID_DEF
            && reg.cards[ch.weapon_idx as usize].official_id == 311508
        {
            let lake = (ch.weapon_round_used >> 1).saturating_add(1).min(127);
            ch.weapon_round_used = (lake << 1) | (ch.weapon_round_used & 1);
        }
    }
    if (p.special_flags & special_flag::HAS_VETERANS_VISAGE) == 0
        || !p.characters[target_idx].is_alive()
    {
        return;
    }
    let art = p.characters[target_idx].artifact_idx;
    if art != INVALID_DEF {
        let aid = reg.cards[art as usize].official_id;
        let used = p.characters[target_idx].artifact_round_used;
        if aid == 312023 && used < 2 {
            p.characters[target_idx].artifact_round_used = used + 1;
            if used == 0 {
                let elem = reg.characters[p.characters[target_idx].def_idx as usize].element;
                p.dice.add(elem, 1);
            } else {
                draw_cards(p, 1);
            }
        } else if aid == 312024 && used < 4 {
            let v = used + 1;
            p.characters[target_idx].artifact_round_used = v;
            if v == 1 || v == 4 {
                let elem = reg.characters[p.characters[target_idx].def_idx as usize].element;
                p.dice.add(elem, 1);
            } else if v == 2 {
                draw_cards(p, 1);
            }
        }
    }
    // Wriothesley TerrorForTheEvildoers (211111): on damaged or healed -> count (special_energy) += 1
    let tal = p.characters[target_idx].talent_idx;
    if tal != INVALID_DEF && reg.cards[tal as usize].official_id == 211111 {
        p.characters[target_idx].special_energy =
            p.characters[target_idx].special_energy.saturating_add(1);
    }
    let wep = p.characters[target_idx].weapon_idx;
    if wep != INVALID_DEF
        && reg.cards[wep as usize].official_id == 311109
        && p.characters[target_idx].weapon_round_used < 2
        && let Some(sidx) = reg.find_status_idx(301111)
        && !p.characters[target_idx]
            .statuses
            .iter()
            .any(|st| st.def_idx == sidx)
    {
        p.characters[target_idx].weapon_round_used += 1;
        add_char_status(reg, p, target_idx, sidx);
    }
    // Furina UniversalRevelry (112114): when active char is damaged or healed -> add 1 Revelry (112115)
    if target_idx == p.active_idx as usize
        && p.combat_statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 112114)
        && let Some(rev_idx) = reg.find_status_idx(112115)
    {
        add_combat_status(reg, p, rev_idx);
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
                st.counter = (st.counter + 1).min(2);
                if st.counter == 2 {
                    hit_two = true;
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
    from_summon: bool,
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
            let t_id = reg.cards[t_idx as usize].official_id;
            if t_id == CARD_DOMINANCE_OF_EARTH
                && active_hp >= 7
                && p.characters[active_idx].talent_round_used < 3
            {
                // Zhongli DominanceOfEarth (216031): Zhongli's own skills deal +1 dmg when HP >= 7 (3/round shared with Geo summons)
                dmg += 1;
                p.characters[active_idx].talent_round_used += 1;
            } else if t_id == 213071 && active_hp <= 6 && dmg_type == DamageType::Pyro {
                // Hu Tao SanguineRouge (213071): Pyro skill damage +1 when HP <= 6
                dmg += 1;
            } else if t_id == 211111 && p.characters[active_idx].special_energy >= 3 {
                // Wriothesley TerrorForTheEvildoers (211111): consume 3 count -> +1 skill damage
                p.characters[active_idx].special_energy -= 3;
                dmg += 1;
            } else if t_id == 214041
                && skill_type == SkillType::Elemental
                && p.characters[active_idx].talent_round_used < 2
                && p.characters[active_idx].statuses.iter().any(|st| {
                    reg.statuses[st.def_idx as usize].official_id == 114041 && st.counter >= 2
                })
            {
                // Cyno FeatherfallJudgment (214041): SecretRiteChasmicSoulfarer +1 dmg (2/round) when reliance >= 2
                dmg += 1;
                p.characters[active_idx].talent_round_used += 1;
            }
            if reg.cards[t_idx as usize].official_id == 213121
                && p.hands.len() <= 1
                && p.characters[active_idx].talent_round_used == 0
            {
                // Xinyan RockinInAFlamingWorld (213121): when hands.len() <= 1 (1/round) -> +2 dmg
                dmg += 2;
                p.characters[active_idx].talent_round_used = 1;
            }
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
        // Dyed Tassel (312044): Charged Attack +1 dmg (1/round, bit 0 of artifact_round_used)
        let a_idx = p.characters[active_idx].artifact_idx;
        if a_idx != INVALID_DEF
            && reg.cards[a_idx as usize].official_id == 312044
            && skill_type == SkillType::Normal
            && p.can_charged
            && (p.characters[active_idx].artifact_round_used & 1) == 0
        {
            p.characters[active_idx].artifact_round_used |= 1;
            dmg += 1;
        }
        // Sucrose SevenfoldTransmutation (215012): while LargeWindSpirit (115011/115012) is on field,
        // allies equipped with a Talent deal +1 skill damage
        if p.characters[active_idx].talent_idx != INVALID_DEF
            && p.summons.iter().any(|sm| {
                matches!(
                    reg.summons[sm.def_idx as usize].official_id,
                    115011 | 115012
                )
            })
            && p.characters.iter().any(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 215012
            })
        {
            dmg += 1;
        }
    }

    // Sucrose ChaoticEntropy LargeWindSpirit01 (115012): +1 dmg for absorbed element
    for sm in p.summons.iter() {
        if reg.summons[sm.def_idx as usize].official_id == 115012
            && sm.round_used != 0
            && sm.round_used == dmg_type as u8
        {
            dmg += 1;
        }
    }

    // 2. Active character statuses (`on increaseSkillDamage` applies only to character skills, not summons/passives)
    let mut removed_any = false;
    if skill_type != SkillType::Passive {
        let mut i = 0;
        while i < p.characters[active_idx].statuses.len() {
            let st = p.characters[active_idx].statuses.as_slice()[i];
            let mut remove = false;
            if reg.statuses[st.def_idx as usize].official_id == 112061
                && skill_type == SkillType::Normal
            {
                // Ayato TakimeguriKanka (112061): Normal Attack +1 dmg, usage -= 1; with KyoukaFuushi (212061) mark talent_round_used = 1
                dmg += 1;
                if p.characters[active_idx].talent_idx != INVALID_DEF
                    && reg.cards[p.characters[active_idx].talent_idx as usize].official_id == 212061
                    && p.characters[active_idx].talent_round_used == 0
                {
                    p.characters[active_idx].talent_round_used = 1;
                }
                let st_mut = p.characters[active_idx].statuses.get_mut(i).unwrap();
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    p.characters[active_idx].statuses.remove(i);
                    removed_any = true;
                } else {
                    i += 1;
                }
                continue;
            }
            if reg.statuses[st.def_idx as usize].official_id == 114063
                && matches!(skill_type, SkillType::Elemental | SkillType::Burst)
            {
                // Kujou Sara CrowfeatherCover (114063): Elemental/Burst +1 dmg (+2 if SinOfPride 214061 equipped)
                let has_sop = p.characters.iter().any(|ch| {
                    ch.is_alive()
                        && ch.talent_idx != INVALID_DEF
                        && reg.cards[ch.talent_idx as usize].official_id == 214061
                });
                dmg += if has_sop { 2 } else { 1 };
                let st_mut = p.characters[active_idx].statuses.get_mut(i).unwrap();
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    p.characters[active_idx].statuses.remove(i);
                    removed_any = true;
                } else {
                    i += 1;
                }
                continue;
            }
            if reg.statuses[st.def_idx as usize].official_id == 114041 {
                // Cyno PactswornPathclearer (114041): reliance >= 4 -> +2 dmg
                if st.counter >= 4 {
                    dmg += 2;
                }
                i += 1;
                continue;
            }
            if reg.statuses[st.def_idx as usize].official_id == 115061
                && skill_type == SkillType::Normal
            {
                // Wanderer Windfavored (115061): Normal Attack +2 dmg (usage 2); if Charged Attack with GalesOfReverie (215061), add Descent (115062)
                dmg += 2;
                let grant_descent = p.can_charged
                    && p.characters[active_idx].talent_idx != INVALID_DEF
                    && reg.cards[p.characters[active_idx].talent_idx as usize].official_id
                        == 215061;
                let st_mut = p.characters[active_idx].statuses.get_mut(i).unwrap();
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    p.characters[active_idx].statuses.remove(i);
                    removed_any = true;
                } else {
                    i += 1;
                }
                if grant_descent && let Some(d_idx) = reg.find_status_idx(115062) {
                    add_char_status(reg, p, active_idx, d_idx);
                }
                continue;
            }
            if reg.statuses[st.def_idx as usize].official_id == 223052 {
                // Lord of Eroded Primal Fire UndyingFuryInEffect (223052): next damage +1
                dmg += 1;
                p.characters[active_idx].statuses.remove(i);
                removed_any = true;
                continue;
            }
            if reg.statuses[st.def_idx as usize].official_id == 301113 {
                dmg += st.usage as i8;
                p.characters[active_idx].statuses.remove(i);
                removed_any = true;
                continue;
            }
            if reg.statuses[st.def_idx as usize].official_id == 123051 {
                dmg += st.usage as i8;
                i += 1;
                continue;
            }
            if reg.statuses[st.def_idx as usize].official_id == 125031 {
                // Consecrated Flying Serpent BonecrunchersEnergyBlockAccumulated (125031): * 2^stack
                let mult = 1i8.checked_shl(st.counter.max(0) as u32).unwrap_or(1);
                dmg = dmg.saturating_mul(mult);
                p.characters[active_idx].statuses.remove(i);
                removed_any = true;
                continue;
            }
            if reg.statuses[st.def_idx as usize].official_id == 116054
                && skill_type == SkillType::Normal
                && p.can_charged
            {
                // Arataki Itto SuperlativeSuperstrength (116054): Charged Attack +1 dmg (+2 if talent 216051 & 2nd+ normal this round)
                let has_ai = p.characters[active_idx].talent_idx != INVALID_DEF
                    && reg.cards[p.characters[active_idx].talent_idx as usize].official_id
                        == 216051;
                dmg += if has_ai && p.characters[active_idx].talent_round_used > 0 {
                    2
                } else {
                    1
                };
                let st_mut = p.characters[active_idx].statuses.get_mut(i).unwrap();
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    p.characters[active_idx].statuses.remove(i);
                    removed_any = true;
                } else {
                    i += 1;
                }
                continue;
            }
            if reg.statuses[st.def_idx as usize].official_id == 127041 {
                // Gluttonous Yumkasaur WellFedAndStrong (127041): +min(usage, 2) dmg, consume min(usage, 2)
                let take = st.usage.min(2);
                dmg += take as i8;
                let st_mut = p.characters[active_idx].statuses.get_mut(i).unwrap();
                st_mut.usage = st_mut.usage.saturating_sub(take);
                if st_mut.usage == 0 {
                    p.characters[active_idx].statuses.remove(i);
                    removed_any = true;
                } else {
                    i += 1;
                }
                continue;
            }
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
    }

    // 3. Combat statuses
    let mut double_triggered = false;
    let mut j = 0;
    while j < p.combat_statuses.len() {
        let st = p.combat_statuses.as_slice()[j];
        let mut remove = false;
        let st_oid = reg.statuses[st.def_idx as usize].official_id;
        if st_oid == 111072 {
            // Shenhe IcyQuill01 (111072): +1 Cryo dmg from character skills; Normal Attack doesn't consume usage (1/round)
            if skill_type != SkillType::Passive && dmg_type == DamageType::Cryo {
                dmg += 1;
                let st_mut = p.combat_statuses.get_mut(j).unwrap();
                if skill_type == SkillType::Normal && st_mut.round_used == 0 {
                    st_mut.round_used = 1;
                } else {
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
            }
            if remove {
                p.combat_statuses.remove(j);
                removed_any = true;
            } else {
                j += 1;
            }
            continue;
        }
        if st_oid == 111133 {
            // Rosaria StrikeWhereItHurts (111133): double next character skill damage & dispose
            if skill_type != SkillType::Passive && !from_summon {
                double_triggered = true;
                p.combat_statuses.remove(j);
                removed_any = true;
            } else {
                j += 1;
            }
            continue;
        }
        if st_oid == 113174 {
            // Durin DragonOfDarkDecayInEffect (113174): Durin (1317/6606) skill dmg +2
            if skill_type != SkillType::Passive
                && matches!(
                    reg.characters[p.characters[active_idx].def_idx as usize].official_id,
                    1317 | 6606
                )
            {
                dmg += 2;
            }
            j += 1;
            continue;
        }
        for tr in reg.statuses[st.def_idx as usize].triggers {
            match *tr {
                TriggerKind::IncreaseDamage {
                    delta,
                    skill_filter,
                    elem_mask,
                    consume_usage,
                    min_hp,
                    require_shield,
                    skill_only,
                    ..
                } => {
                    let skill_ok = if reg.statuses[st.def_idx as usize].official_id == 218 {
                        from_summon
                    } else if st.def_idx == reg.inspiration_field_idx || skill_only {
                        skill_type != SkillType::Passive
                            && skill_filter.is_none_or(|sf| sf == skill_type)
                    } else {
                        skill_filter.is_none_or(|sf| sf == skill_type)
                    };
                    if skill_ok
                        && (elem_mask == 0 || (elem_mask & (1u16 << (dmg_type as u8))) != 0)
                        && active_hp >= min_hp
                        && (!require_shield || has_shield)
                    {
                        if reg.statuses[st.def_idx as usize].official_id == 116073 {
                            // Yun Jin FlyingCloudFlagFormation (116073): only triggers when hands <= 1;
                            // consumes 1 usage, and ONLY adds +2 dmg when DecorousHarmony (216071) is equipped AND hands == 0.
                            if p.hands.len() > 1 {
                                continue;
                            }
                            let has_dh = p.characters.iter().any(|ch| {
                                ch.is_alive()
                                    && ch.talent_idx != INVALID_DEF
                                    && reg.cards[ch.talent_idx as usize].official_id == 216071
                            });
                            if has_dh && p.hands.is_empty() {
                                dmg += 2;
                            }
                            let st_mut = p.combat_statuses.get_mut(j).unwrap();
                            st_mut.usage = st_mut.usage.saturating_sub(1);
                            if st_mut.usage == 0 {
                                remove = true;
                            }
                            continue;
                        }
                        dmg += delta;
                        if reg.statuses[st.def_idx as usize].official_id == 114142 {
                            // Iansan KineticEnergyScale (114142): if Iansan has NightsoulsBlessing, consume 1 Nightsoul instead of usage
                            let mut used_ns = false;
                            for ch in &mut p.characters {
                                if ch.is_alive()
                                    && reg.characters[ch.def_idx as usize].official_id == 1414
                                    && let Some(npos) = ch.statuses.iter().position(|nst| {
                                        reg.statuses[nst.def_idx as usize].official_id == 114141
                                            && nst.counter > 0
                                    })
                                {
                                    let ns = ch.statuses.get_mut(npos).unwrap();
                                    ns.counter -= 1;
                                    if ns.counter == 0 {
                                        ch.statuses.remove(npos);
                                        removed_any = true;
                                    }
                                    used_ns = true;
                                    break;
                                }
                            }
                            if !used_ns {
                                let st_mut = p.combat_statuses.get_mut(j).unwrap();
                                st_mut.usage = st_mut.usage.saturating_sub(1);
                                if st_mut.usage == 0 {
                                    remove = true;
                                }
                            }
                        } else if consume_usage {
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
    dmg_type: DamageType,
    from_summon: bool,
) -> (i8, bool) {
    let mut removed_any = false;
    let mut sb_disposed = false;
    // Hydro Tulpa ElementalLifeformHydro (222062): immune to Hydro damage
    if dmg > 0
        && dmg_type == DamageType::Hydro
        && p.characters[target_idx]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 222062)
    {
        return (0, false);
    }
    // Arlecchino AllReprisalsAndArrearsMineToBear (213141) via passive 13147:
    // if target has BondOfLife (122), reduce damage by 1 (BondOfLife consumption is deferred until
    // after reaction-triggered damage in apply_damage_batched so BloomBlessingOvergrow is also reduced).
    if dmg > 0
        && p.characters[target_idx].talent_idx != INVALID_DEF
        && reg.cards[p.characters[target_idx].talent_idx as usize].official_id == 213141
        && p.characters[target_idx]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 122 && st.usage > 0)
    {
        dmg = (dmg - 1).max(0);
    }
    let mut i = 0;
    while i < p.characters[target_idx].statuses.len() && dmg > 0 {
        let st = p.characters[target_idx].statuses.as_slice()[i];
        let mut remove = false;
        if reg.statuses[st.def_idx as usize].official_id == 124032 {
            // Millennial Pearl Seahorse FontemerPearl (124032): -1 dmg; summon damage does not
            // consume usage up to 1/round (2/round with talent 224031).
            dmg = (dmg - 1).max(0);
            let max_free = if p.characters[target_idx].talent_idx != INVALID_DEF
                && reg.cards[p.characters[target_idx].talent_idx as usize].official_id == 224031
            {
                2
            } else {
                1
            };
            let st_mut = p.characters[target_idx].statuses.get_mut(i).unwrap();
            if from_summon && st_mut.round_used < max_free {
                st_mut.round_used += 1;
            } else {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    remove = true;
                }
            }
            if remove {
                p.characters[target_idx].statuses.remove(i);
                removed_any = true;
            } else {
                i += 1;
            }
            continue;
        }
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
                    let st_mut = p.characters[target_idx].statuses.get_mut(i).unwrap();
                    st_mut.usage -= absorb as u8;
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                } else {
                    dmg = (dmg - delta).max(0);
                    if consume_usage {
                        let st_mut = p.characters[target_idx].statuses.get_mut(i).unwrap();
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
            let rem_id = reg.statuses[st.def_idx as usize].official_id;
            p.characters[target_idx].statuses.remove(i);
            removed_any = true;
            sb_disposed = true;
            // StoneForce (126012) `on entityDispose`: dispose when Stonehide (126011) is removed
            if rem_id == 126011
                && let Some(sf_pos) = p.characters[target_idx]
                    .statuses
                    .iter()
                    .position(|s| reg.statuses[s.def_idx as usize].official_id == 126012)
            {
                p.characters[target_idx].statuses.remove(sf_pos);
                if sf_pos < i {
                    i -= 1;
                }
            }
        } else {
            i += 1;
        }
    }

    // Eremite Scorching Loremaster SpiritOfOmenPyroScorpion (123031) technique:
    // on decreaseDamaged (2/round) while energy > 0 -> lose 1 energy, -1 dmg, add ScorpionBlessing (123032).
    if dmg > 0
        && p.characters[target_idx].technique_idx != INVALID_DEF
        && reg.cards[p.characters[target_idx].technique_idx as usize].official_id == 123031
        && p.characters[target_idx].energy > 0
        && (p.characters[target_idx].elem_skill_used_round >> 4) < 2
    {
        p.characters[target_idx].energy -= 1;
        p.characters[target_idx].elem_skill_used_round = p.characters[target_idx]
            .elem_skill_used_round
            .wrapping_add(0x10);
        dmg = (dmg - 1).max(0);
        if let Some(sb_idx) = reg.find_status_idx(123032) {
            add_combat_status(reg, p, sb_idx);
        }
    }

    if !is_active || dmg <= 0 {
        if removed_any {
            recompute_listen_mask(reg, p);
        }
        return (dmg, sb_disposed);
    }

    // Official GI-TCG entity order (`utils.ts:getAllEntities`): combatStatuses run BEFORE summons.
    let mut j = 0;
    while j < p.combat_statuses.len() && dmg > 0 {
        let st = p.combat_statuses.as_slice()[j];
        let st_oid = reg.statuses[st.def_idx as usize].official_id;
        if st_oid == 113094 {
            // Dehya FierySanctumsProtection (113094): when Dehya (1309) alive on standby, reduce active dmg by 1;
            // autoDispose=false so FierySanctumRedmanesBlood (13096) disposes & transfers 1 Piercing on damaged.
            let has_standby_dehya = p.characters.iter().enumerate().any(|(c, ch)| {
                c != target_idx
                    && ch.is_alive()
                    && reg.characters[ch.def_idx as usize].official_id == 1309
            });
            if has_standby_dehya && st.usage > 0 {
                dmg = (dmg - 1).max(0);
                p.combat_statuses.get_mut(j).unwrap().usage = 0;
            }
            j += 1;
            continue;
        }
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
            sb_disposed = true;
        } else {
            j += 1;
        }
    }

    let mut s = 0;
    while s < p.summons.len() && dmg > 0 {
        let sm = p.summons.as_slice()[s];
        let sm_id = reg.summons[sm.def_idx as usize].official_id;
        if sm.def_idx == reg.reflection_summon_idx && sm.round_used == 0 {
            dmg = (dmg - 1).max(0);
            p.summons.get_mut(s).unwrap().round_used = 1;
            s += 1;
        } else if sm_id == 116051 && sm.usage > 0 {
            // Arataki Itto Ushi (116051): -1 dmg, usage -= 1 (autoDispose false); `on damaged` handled in apply_damage_batched
            dmg = (dmg - 1).max(0);
            p.summons.get_mut(s).unwrap().usage -= 1;
            s += 1;
        } else if sm_id == 114161 && sm.round_used == 0 {
            // Ororon SupersonicOculus (114161): -1 dmg (1/round), consume 1 usage
            dmg = (dmg - 1).max(0);
            let sm_mut = p.summons.get_mut(s).unwrap();
            sm_mut.round_used = 1;
            sm_mut.usage = sm_mut.usage.saturating_sub(1);
            if sm_mut.usage == 0 {
                p.summons.remove(s);
                removed_any = true;
            } else {
                s += 1;
            }
        } else if sm_id == 122013 && sm.usage > 0 {
            // Rhodeia OceanicMimicFrog (122013): -1 dmg, usage -= 1, keep on board at usage 0
            dmg = (dmg - 1).max(0);
            p.summons.get_mut(s).unwrap().usage -= 1;
            s += 1;
        } else if sm_id == 113041 && sm.usage > 0 {
            // Amber BaronBunny (113041): -2 dmg, usage -= 1, keep on board at usage 0
            dmg = (dmg - 2).max(0);
            p.summons.get_mut(s).unwrap().usage -= 1;
            s += 1;
        } else if sm_id == 122043 {
            // All-Devouring Narwhal DarkShadow (122043): barrier -1 dmg once per batch (bit 0x80 of round_used);
            // nested damage during the same batch is NOT barriered, and usage -= 2 happens on batch settle!
            if (sm.round_used & 0x80) == 0 {
                dmg = (dmg - 1).max(0);
                p.summons.get_mut(s).unwrap().round_used |= 0x80;
            }
            s += 1;
        } else {
            s += 1;
        }
    }

    if removed_any {
        recompute_listen_mask(reg, p);
    }
    (dmg, sb_disposed)
}

fn trigger_windcutter_vanguard(reg: &Registry, state: &mut GameState, who: u8) {
    let fire = {
        let p = &mut state.players[who as usize];
        if let Some(ch) = p.characters.iter_mut().find(|ch| {
            ch.is_alive()
                && reg.characters[ch.def_idx as usize].official_id == 2504
                && (ch.elem_skill_used_round >> 4) == 0
        }) {
            ch.elem_skill_used_round |= 0x10;
            true
        } else {
            false
        }
    };
    if fire {
        draw_cards_with_triggers(reg, state, who, 1);
    }
}

#[inline]
fn add_summon(reg: &Registry, p: &mut PlayerState, def_idx: DefIdx) {
    let sdef = &reg.summons[def_idx as usize];
    if sdef.official_id == 122043 {
        // All-Devouring Narwhal DarkShadow (122043): atk = max_cost, usage = count from DeepDevourersDomain (122041)
        let (max_cost, count) = p
            .combat_statuses
            .iter()
            .find(|st| reg.statuses[st.def_idx as usize].official_id == 122041)
            .map_or((0, 0), |st| (st.duration >> 4, st.duration & 0x0F));
        if count == 0 {
            return;
        }
        for sm in p.summons.iter_mut() {
            if sm.def_idx == def_idx {
                sm.usage = count;
                sm.round_used = max_cost & 0x7F;
                return;
            }
        }
        if p.summons.len() < MAX_SUMMONS {
            p.summons.push(SummonInst {
                def_idx,
                usage: count,
                round_used: max_cost & 0x7F,
            });
            p.listen_mask |= sdef.listen_mask | event_mask::ON_REDUCE_DAMAGE;
        }
        return;
    }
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
    // LargeWindSpirit01 (`115012`) conflicts with LargeWindSpirit (`115011`) and vice-versa
    if matches!(sdef.official_id, SUMMON_LARGE_WIND_SPIRIT | 115012) {
        let conflict_id = if sdef.official_id == 115012 {
            SUMMON_LARGE_WIND_SPIRIT
        } else {
            115012
        };
        if let Some(pos) = p
            .summons
            .iter()
            .position(|s| reg.summons[s.def_idx as usize].official_id == conflict_id)
        {
            p.summons.remove(pos);
        }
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
            if !matches!(
                sdef.official_id,
                SUMMON_LARGE_WIND_SPIRIT | 115012 | 121011 | 116140 | 212
            ) {
                sm.round_used = 0;
            }
            // Venti TemporalWindsEulogy (215032): on entityEnter(Stormeye 115034), even when refreshing existing Stormeye!
            if sdef.official_id == 115034
                && let Some(wf_idx) = reg.find_status_idx(215033)
                && let Some(vc) = p.characters.iter().position(|ch| {
                    ch.is_alive()
                        && ch.talent_idx != INVALID_DEF
                        && reg.cards[ch.talent_idx as usize].official_id == 215032
                })
            {
                add_char_status(reg, p, vc, wf_idx);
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
        } else if sdef.official_id == 116096 {
            p.listen_mask |= event_mask::MODIFY_ACTION_COST;
        } else if sdef.official_id == 115012 {
            p.listen_mask |= event_mask::ON_INCREASE_DAMAGE;
        }
        // Venti TemporalWindsEulogy (215032): on entityEnter(Stormeye 115034), attach WindsweptFeathersInEffect (215033) to Venti
        if sdef.official_id == 115034
            && let Some(wf_idx) = reg.find_status_idx(215033)
            && let Some(vc) = p.characters.iter().position(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 215032
            })
        {
            add_char_status(reg, p, vc, wf_idx);
        }
        if sdef.official_id == 115082
            && let Some(taunt_idx) = reg.find_status_idx(115083)
        {
            // Lynette BogglecatBox (115082): on selfEnter create BogglecatBoxsTaunt (115083)
            add_combat_status(reg, p, taunt_idx);
        }
        if sdef.official_id == 113093
            && let Some(prot_idx) = reg.find_status_idx(113094)
        {
            // Dehya FierySanctumField (113093): on selfEnter create FierySanctumsProtection (113094)
            add_combat_status(reg, p, prot_idx);
        }
        if def_idx == reg.bountiful_core_idx {
            p.special_flags |= special_flag::HAS_BOUNTIFUL_CORE;
        }
    }
}

#[inline]
fn add_combat_status(reg: &Registry, p: &mut PlayerState, def_idx: DefIdx) {
    let sdef = &reg.statuses[def_idx as usize];
    // Consecrated Fanged Beast passive 27054 (HungerFromTheRemains): once per round when
    // BonecrunchersEnergyBlockCombatStatus (124053) enters, dispose it immediately.
    if sdef.official_id == 124053
        && let Some(fb) = p.characters.iter_mut().find(|ch| {
            ch.is_alive()
                && reg.characters[ch.def_idx as usize].official_id == 2705
                && ch.elem_skill_used_round == 0
        })
    {
        fb.elem_skill_used_round = 1;
        return;
    }
    for st in p.combat_statuses.iter_mut() {
        if st.def_idx == def_idx {
            if sdef.official_id == 114091 {
                st.counter = (st.counter + 1).min(4);
                return;
            }
            if sdef.official_id == 111092 {
                // Layla ShootingStar (111092): duplicate adds +2 stars
                st.counter = st.counter.saturating_add(2);
                return;
            }
            if sdef.official_id == 113102 {
                // Lyney PropSurplus (113102): duplicate adds +1 surplus (max 3)
                st.counter = (st.counter + 1).min(3);
                return;
            }
            if sdef.is_nightsoul {
                st.counter = (st.counter + 1).min(sdef.max_usage as i8);
                return;
            }
            if sdef.append_usage {
                let cap = if sdef.official_id == 126031 {
                    // GoldenCorrosion (126031) caps at 3 unless opponent has BeastlyCorrosion (226031)
                    // (the `on endPhase` branch also clamps when BeastlyCorrosion is absent).
                    sdef.max_usage
                } else {
                    sdef.max_usage
                };
                st.usage = st.usage.saturating_add(sdef.initial_usage).min(cap);
            } else {
                // Take max without clamping down shields boosted above initial_usage (e.g. Vortex Vanquisher)
                st.usage = st.usage.max(sdef.initial_usage);
            }
            if sdef.duration > 0 {
                if sdef.append_usage {
                    st.duration = st
                        .duration
                        .saturating_add(sdef.duration)
                        .min(sdef.max_usage);
                } else {
                    st.duration = st.duration.max(sdef.duration);
                }
            }
            return;
        }
    }
    let init_usage = if sdef.official_id == 122041 {
        0
    } else if sdef.official_id == 124042 {
        // Fatui Electro Cicin Mage ElectroCicinShield (124042): 1 + min(ElectroCicin.usage, 3)
        let extra = p
            .summons
            .iter()
            .find(|sm| reg.summons[sm.def_idx as usize].official_id == 124041)
            .map_or(0, |sm| sm.usage.min(3));
        1 + extra
    } else if sdef.official_id == 121012 {
        // Fatui Cryo Cicin Mage FlowingCicinShield (121012): 1 + min(CryoCicins.usage, 3)
        let extra = p
            .summons
            .iter()
            .find(|sm| reg.summons[sm.def_idx as usize].official_id == 121011)
            .map_or(0, |sm| sm.usage.min(3));
        1 + extra
    } else {
        sdef.initial_usage
    };
    p.combat_statuses.push(StatusInst {
        def_idx,
        usage: init_usage,
        round_used: 0,
        duration: sdef.duration,
        counter: 0,
    });
    p.listen_mask |= sdef.listen_mask;
    match sdef.official_id {
        300001 => p.special_flags |= special_flag::HAS_ANCIENT_COURTYARD,
        111143 => p.special_flags |= special_flag::HAS_CITLALI_ITZPAPA,
        112114 => p.special_flags |= special_flag::HAS_VETERANS_VISAGE,
        111072 | 111133 | 113174 | 117032 | 117033 => {
            p.listen_mask |= event_mask::ON_INCREASE_DAMAGE
        }
        111131 => p.listen_mask |= event_mask::ON_USE_SKILL,
        122033 | 303239 | 303224 | 303232 => p.listen_mask |= event_mask::MODIFY_ACTION_COST,
        122041 => p.listen_mask |= event_mask::ON_END_PHASE,
        _ => {}
    }
    // Rosaria DivineRetribution (211131): on entityEnter(StrikeWhereItHurts 111133) (1/round) -> create ChangingShifts (332002)
    if sdef.official_id == 111133 {
        let mut fire_dr = false;
        for ch in &mut p.characters {
            if ch.is_alive()
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == 211131
                && ch.talent_round_used == 0
            {
                ch.talent_round_used = 1;
                fire_dr = true;
                break;
            }
        }
        if fire_dr
            && let Some(cs_idx) = reg.find_card_idx(332002)
            && p.hands.len() < MAX_HANDS
        {
            p.hands.push(HandCard {
                def_idx: cs_idx,
                cost_delta: 0,
                conductive: NOT_IN_INITIAL_PILE_BIT,
            });
        }
    }
}

#[inline]
fn add_char_status(reg: &Registry, p: &mut PlayerState, char_idx: usize, def_idx: DefIdx) {
    let sdef = &reg.statuses[def_idx as usize];
    let ch = &mut p.characters[char_idx];
    for st in ch.statuses.iter_mut() {
        if st.def_idx == def_idx {
            if sdef.official_id == 114091 {
                st.counter = (st.counter + 1).min(4);
                return;
            }
            if sdef.official_id == 111092 {
                // Layla ShootingStar (111092): duplicate adds +2 stars
                st.counter = st.counter.saturating_add(2);
                return;
            }
            if sdef.official_id == 113102 {
                // Lyney PropSurplus (113102): duplicate adds +1 surplus (max 3)
                st.counter = (st.counter + 1).min(3);
                return;
            }
            if sdef.is_nightsoul {
                st.counter = (st.counter + 1).min(sdef.max_usage as i8);
                return;
            }
            if sdef.append_usage {
                let cap = if sdef.official_id == 126031 {
                    // GoldenCorrosion (126031) caps at 3 unless opponent has BeastlyCorrosion (226031)
                    // (the `on endPhase` branch also clamps when BeastlyCorrosion is absent).
                    sdef.max_usage
                } else {
                    sdef.max_usage
                };
                st.usage = st.usage.saturating_add(sdef.initial_usage).min(cap);
            } else if sdef.official_id == 117031 {
                // SeedOfSkandha (117031): preserve usage > 2 (e.g. boosted to 3 by Electro + ShrineOfMaya)
                st.usage = st.usage.max(sdef.initial_usage);
            } else {
                st.usage = st.usage.max(sdef.initial_usage).min(sdef.max_usage);
            }
            if sdef.duration > 0 {
                if sdef.append_usage {
                    st.duration = st
                        .duration
                        .saturating_add(sdef.duration)
                        .min(sdef.max_usage);
                } else {
                    st.duration = st.duration.max(sdef.duration);
                }
            }
            return;
        }
    }
    ch.statuses.push(StatusInst {
        def_idx,
        usage: sdef.initial_usage,
        round_used: 0,
        duration: sdef.duration,
        counter: match sdef.official_id {
            111141 | 114151 | 116111 | 113102 => 1,
            113151 | 116104 | 114091 => 2,
            _ if sdef.is_nightsoul => 1,
            _ => 0,
        },
    });
    p.listen_mask |= sdef.listen_mask;
    match sdef.official_id {
        111162 => p.special_flags |= special_flag::HAS_SEVENPHASE_FLASH,
        113061 | 113062 => p.special_flags |= special_flag::HAS_EXPLOSIVE_SPARK,
        112091 | 114091 | 121042 | 126031 | 127011 => p.listen_mask |= event_mask::ON_END_PHASE,
        112042 | 115061 | 116054 | 123051 | 126041 | 127041 | 223052 | 301113 => {
            p.listen_mask |= event_mask::ON_INCREASE_DAMAGE;
        }
        212062 => p.listen_mask |= event_mask::MODIFY_ACTION_COST,
        222062 => p.listen_mask |= event_mask::ON_REDUCE_DAMAGE,
        _ => {}
    }
    if sdef.prepare_skill_idx != INVALID_DEF {
        // Iansan CaloricBalancingPlan01 (14144): when ally prepares a skill while Iansan is in NightsoulsBlessing (3/round)
        let mut heal_most = false;
        for ch in &mut p.characters {
            if ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1414 {
                for st in ch.statuses.iter_mut() {
                    if reg.statuses[st.def_idx as usize].official_id == 114141 && st.round_used < 3
                    {
                        st.round_used += 1;
                        if st.counter >= 2 {
                            heal_most = true;
                        } else {
                            st.counter = (st.counter + 1).min(2);
                        }
                        break;
                    }
                }
                break;
            }
        }
        if heal_most {
            let act = p.active_idx as usize;
            let mut best_c = None;
            let mut best_missing = i8::MIN;
            for off in 0..MAX_CHARS {
                let c = (act + off) % MAX_CHARS;
                let ch = &p.characters[c];
                if ch.is_alive() {
                    let missing = ch.max_hp - ch.hp;
                    if missing > best_missing {
                        best_missing = missing;
                        best_c = Some(c);
                    }
                }
            }
            if let Some(c) = best_c {
                p.characters[c].hp = (p.characters[c].hp + 1).min(p.characters[c].max_hp);
                trigger_on_damaged_or_healed_equip(reg, p, c);
            }
        }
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
    let first = if state.first_end_player <= 1 {
        state.first_end_player
    } else {
        state.config.host_who & 1
    };
    state.current_turn = first;
    for p in &mut state.players {
        p.declared_end = false;
    }
    state.end_phase_order_idx = 0;
    state.end_phase_summon_idx = 0;
    state.end_phase_summon_limit = 0;
    for p_idx in 0..2 {
        let mut mask = 0u16;
        for (hi, h) in state.players[p_idx].hands.iter().enumerate() {
            if (h.conductive & CONDUCTIVE_MASK) > 0 {
                mask |= 1u16 << hi;
            }
        }
        state.end_phase_cond_mask[p_idx] = mask;
    }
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
            // Official `getAllEntities` order: active char statuses -> combat statuses -> standby char statuses -> summons -> supports.
            // Snapshot pre-existing summon count BEFORE char/combat statuses run so summons spawned
            // during End Phase (e.g. Lunar Electro-Charged Thundercloud) wait until the next round.
            if state.end_phase_summon_idx == 0 {
                state.end_phase_summon_limit = state.players[who as usize].summons.len() as u8;
                let act_c = state.players[who as usize].active_idx as usize;
                // 0. Active character statuses belonging to `who`
                run_char_end_phase_statuses(reg, state, who, opp, act_c);
                if check_winner(state) {
                    return;
                }
                if !state.players[who as usize].active().is_alive()
                    && state.players[who as usize].alive_count() > 0
                {
                    state.end_phase_summon_idx = 1;
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who,
                        next_turn_after: first,
                    };
                    return;
                }
                if !state.players[opp as usize].active().is_alive()
                    && state.players[opp as usize].alive_count() > 0
                {
                    state.end_phase_summon_idx = 1;
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who: opp,
                        next_turn_after: first,
                    };
                    return;
                }

                // 1. Combat statuses belonging to `who`
                let mut ci = 0;
                while ci < state.players[who as usize].combat_statuses.len() {
                    if check_winner(state) {
                        return;
                    }
                    let st = state.players[who as usize].combat_statuses.as_slice()[ci];
                    if reg.statuses[st.def_idx as usize].official_id == 122041 && st.counter > 0 {
                        let extra = st.counter;
                        state.players[who as usize]
                            .combat_statuses
                            .get_mut(ci)
                            .unwrap()
                            .counter = 0;
                        for ch in &mut state.players[who as usize].characters {
                            if ch.is_alive()
                                && reg.characters[ch.def_idx as usize].official_id == 2204
                            {
                                ch.max_hp = ch.max_hp.saturating_add(extra);
                                ch.hp = ch.hp.saturating_add(extra);
                                break;
                            }
                        }
                        ci += 1;
                        continue;
                    }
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
                    if check_winner(state) {
                        return;
                    }
                    if !state.players[opp as usize].active().is_alive()
                        && state.players[opp as usize].alive_count() > 0
                    {
                        state.end_phase_summon_idx = 1;
                        state.waiting = WaitingFor::DefeatedSwitch {
                            who: opp,
                            next_turn_after: first,
                        };
                        return;
                    }
                }

                // 1b. Standby character statuses belonging to `who` (cyclic order after active)
                for off in 1..MAX_CHARS {
                    let c_idx = (act_c + off) % MAX_CHARS;
                    run_char_end_phase_statuses(reg, state, who, opp, c_idx);
                    if check_winner(state) {
                        return;
                    }
                }
                state.end_phase_summon_idx = 1;
                if !state.players[who as usize].active().is_alive()
                    && state.players[who as usize].alive_count() > 0
                {
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who,
                        next_turn_after: first,
                    };
                    return;
                }
                if !state.players[opp as usize].active().is_alive()
                    && state.players[opp as usize].alive_count() > 0
                {
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who: opp,
                        next_turn_after: first,
                    };
                    return;
                }
            }

            // 2. Pre-existing summons belonging to `who` (summons spawned DURING End Phase wait until next round)
            let mut i = state.end_phase_summon_idx.saturating_sub(1) as usize;
            let mut limit = (state.end_phase_summon_limit as usize)
                .min(state.players[who as usize].summons.len());
            while i < limit {
                if check_winner(state) {
                    return;
                }
                let sm = state.players[who as usize].summons.as_slice()[i];
                let sm_id = reg.summons[sm.def_idx as usize].official_id;
                let mut remove = false;
                if sm_id == 114081 {
                    // Yae Miko SesshouSakura (114081): deals 2 Electro if upgraded, else 1 Electro
                    let val = if sm.round_used == 2 { 2 } else { 1 };
                    if let Some(sm_mut) = state.players[who as usize].summons.get_mut(i) {
                        sm_mut.usage = sm_mut.usage.saturating_sub(1);
                        if sm_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    if remove {
                        state.players[who as usize].summons.remove(i);
                        limit = limit.saturating_sub(1);
                        // Lynette BogglecatBox (115082): on selfDispose remove BogglecatBoxsTaunt (115083)
                        if sm_id == 115082
                            && let Some(tpos) = state.players[who as usize]
                                .combat_statuses
                                .iter()
                                .position(|st| {
                                    reg.statuses[st.def_idx as usize].official_id == 115083
                                })
                        {
                            state.players[who as usize].combat_statuses.remove(tpos);
                            recompute_listen_mask(reg, &mut state.players[who as usize]);
                        }
                    }
                    let def_idx = state.players[opp as usize].active_idx as usize;
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        def_idx,
                        DamageType::Electro,
                        val,
                        SkillType::Passive,
                    );
                } else if sm_id == 116051 {
                    // Arataki Itto Ushi (116051): deal 1 Geo, dispose, grant SuperlativeSuperstrength (116054) to Itto
                    state.players[who as usize].summons.remove(i);
                    limit = limit.saturating_sub(1);
                    remove = true;
                    let def_idx = state.players[opp as usize].active_idx as usize;
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        def_idx,
                        DamageType::Geo,
                        1,
                        SkillType::Passive,
                    );
                    if let Some(ss_idx) = reg.find_status_idx(116054)
                        && let Some(itto_c) = state.players[who as usize]
                            .characters
                            .iter()
                            .position(|ch| {
                                ch.is_alive()
                                    && reg.characters[ch.def_idx as usize].official_id == 1605
                            })
                    {
                        add_char_status(reg, &mut state.players[who as usize], itto_c, ss_idx);
                    }
                } else if sm_id == 121052 {
                    // Wayward Hermetic Spiritspeaker RadiantReflection (121052): deal round_used.max(1) Cryo & dispose
                    let val = sm.round_used.max(1) as i8;
                    state.players[who as usize].summons.remove(i);
                    limit = limit.saturating_sub(1);
                    remove = true;
                    let def_idx = state.players[opp as usize].active_idx as usize;
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        def_idx,
                        DamageType::Cryo,
                        val,
                        SkillType::Passive,
                    );
                } else if sm_id == 124023 {
                    // Thunder Manifestation ThunderingShacklesSummon (124023): target enemy with LightningRod (124022) if any
                    state.players[who as usize].summons.remove(i);
                    limit = limit.saturating_sub(1);
                    remove = true;
                    let opp_p = &state.players[opp as usize];
                    let def_idx = opp_p
                        .characters
                        .iter()
                        .position(|ch| {
                            ch.is_alive()
                                && ch.statuses.iter().any(|st| {
                                    reg.statuses[st.def_idx as usize].official_id == 124022
                                })
                        })
                        .unwrap_or(opp_p.active_idx as usize);
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        def_idx,
                        DamageType::Electro,
                        3,
                        SkillType::Passive,
                    );
                } else if sm_id == 122013 {
                    // Rhodeia OceanicMimicFrog (122013): explode for 2 Hydro only when usage == 0
                    if sm.usage == 0 {
                        state.players[who as usize].summons.remove(i);
                        limit = limit.saturating_sub(1);
                        remove = true;
                        let def_idx = state.players[opp as usize].active_idx as usize;
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            def_idx,
                            DamageType::Hydro,
                            2,
                            SkillType::Passive,
                        );
                    }
                } else if sm_id == 113041 {
                    // Amber BaronBunny (113041): explode for 2 Pyro only when usage == 0
                    if sm.usage == 0 {
                        state.players[who as usize].summons.remove(i);
                        limit = limit.saturating_sub(1);
                        remove = true;
                        let def_idx = state.players[opp as usize].active_idx as usize;
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            def_idx,
                            DamageType::Pyro,
                            2,
                            SkillType::Passive,
                        );
                    }
                } else if sm_id == 122043 {
                    // All-Devouring Narwhal DarkShadow (122043): deal atk Electro dmg, consume 1 usage
                    let atk = (sm.round_used & 0x7F) as i8;
                    if let Some(sm_mut) = state.players[who as usize].summons.get_mut(i) {
                        sm_mut.usage = sm_mut.usage.saturating_sub(1);
                        if sm_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    if remove {
                        state.players[who as usize].summons.remove(i);
                        limit = limit.saturating_sub(1);
                        // Lynette BogglecatBox (115082): on selfDispose remove BogglecatBoxsTaunt (115083)
                        if sm_id == 115082
                            && let Some(tpos) = state.players[who as usize]
                                .combat_statuses
                                .iter()
                                .position(|st| {
                                    reg.statuses[st.def_idx as usize].official_id == 115083
                                })
                        {
                            state.players[who as usize].combat_statuses.remove(tpos);
                            recompute_listen_mask(reg, &mut state.players[who as usize]);
                        }
                    }
                    let def_idx = state.players[opp as usize].active_idx as usize;
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        def_idx,
                        DamageType::Electro,
                        atk,
                        SkillType::Passive,
                    );
                } else if sm_id == 115034 || sm_id == 115052 || sm_id == 115082 {
                    // Venti Stormeye (115034: 2 dmg + pull opp closest to my.active),
                    // Kazuha AutumnWhirlwind (115052: 1 dmg), Lynette BogglecatBox (115082: 1 dmg)
                    if let Some(sm_mut) = state.players[who as usize].summons.get_mut(i) {
                        sm_mut.usage = sm_mut.usage.saturating_sub(1);
                        if sm_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    if remove {
                        state.players[who as usize].summons.remove(i);
                        limit = limit.saturating_sub(1);
                        // Lynette BogglecatBox (115082): on selfDispose remove BogglecatBoxsTaunt (115083)
                        if sm_id == 115082
                            && let Some(tpos) = state.players[who as usize]
                                .combat_statuses
                                .iter()
                                .position(|st| {
                                    reg.statuses[st.def_idx as usize].official_id == 115083
                                })
                        {
                            state.players[who as usize].combat_statuses.remove(tpos);
                            recompute_listen_mask(reg, &mut state.players[who as usize]);
                        }
                    }
                    let absorbed = match sm.round_used {
                        1 => DamageType::Cryo,
                        2 => DamageType::Hydro,
                        3 => DamageType::Pyro,
                        4 => DamageType::Electro,
                        _ => DamageType::Anemo,
                    };
                    let val = if sm_id == 115034 { 2 } else { 1 };
                    let def_idx = state.players[opp as usize].active_idx as usize;
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        def_idx,
                        absorbed,
                        val,
                        SkillType::Passive,
                    );
                    if sm_id == 115034 && state.players[opp as usize].alive_count() > 0 {
                        let base = state.players[who as usize].active_idx as i32;
                        let opp_p = &mut state.players[opp as usize];
                        let mut best_c = opp_p.active_idx as usize;
                        let mut best_d = i32::MAX;
                        for (c, pos) in [(0usize, 3i32), (0, 0), (1, 1), (2, 2)] {
                            if opp_p.characters[c].is_alive() {
                                let d = (pos - base).abs();
                                if d < best_d {
                                    best_d = d;
                                    best_c = c;
                                }
                            }
                        }
                        if best_c != opp_p.active_idx as usize {
                            opp_p.active_idx = best_c as u8;
                            on_char_become_active(reg, opp_p, best_c);
                        }
                    }
                } else if sm_id == 116148 {
                    // Linnea FierceCompanionSummon (116148): deal 2 Physical (from_summon), trigger all OTHER friendly
                    // summons' End Phase effects, then consume 1 usage & dispose!
                    execute_ops(
                        reg,
                        state,
                        who,
                        0x20,
                        &[EffectOp::DamageActive {
                            dmg_type: DamageType::Physical,
                            value: 2,
                        }],
                        SkillType::Passive,
                    );
                    let mut oi = 0;
                    while oi < state.players[who as usize].summons.len() {
                        let o_sm = state.players[who as usize].summons.as_slice()[oi];
                        if reg.summons[o_sm.def_idx as usize].official_id == 116148 {
                            oi += 1;
                            continue;
                        }
                        let before_len = state.players[who as usize].summons.len();
                        trigger_single_summon_end_phase(reg, state, who, oi);
                        if state.players[who as usize].summons.len() < before_len {
                            limit = limit.saturating_sub(1);
                            if oi < i {
                                i = i.saturating_sub(1);
                            }
                        } else {
                            oi += 1;
                        }
                    }
                    if let Some(fc_pos) = state.players[who as usize]
                        .summons
                        .iter()
                        .position(|s| reg.summons[s.def_idx as usize].official_id == 116148)
                    {
                        let mut fc_rem = false;
                        if let Some(sm_mut) = state.players[who as usize].summons.get_mut(fc_pos) {
                            sm_mut.usage = sm_mut.usage.saturating_sub(1);
                            if sm_mut.usage == 0 {
                                fc_rem = true;
                            }
                        }
                        if fc_rem {
                            state.players[who as usize].summons.remove(fc_pos);
                            limit = limit.saturating_sub(1);
                            recompute_listen_mask(reg, &mut state.players[who as usize]);
                            on_summon_disposed(reg, state, who, 116148);
                            remove = true;
                        }
                    }
                } else if let TriggerKind::EndPhaseOps { ops } =
                    reg.summons[sm.def_idx as usize].trigger
                {
                    let silver_ferocity = if sm_id == 116140 { sm.round_used } else { 0 };
                    if let Some(sm_mut) = state.players[who as usize].summons.get_mut(i) {
                        sm_mut.usage = sm_mut.usage.saturating_sub(1);
                        if sm_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    if remove {
                        state.players[who as usize].summons.remove(i);
                        limit = limit.saturating_sub(1);
                        // Lynette BogglecatBox (115082): on selfDispose remove BogglecatBoxsTaunt (115083)
                        if sm_id == 115082
                            && let Some(tpos) = state.players[who as usize]
                                .combat_statuses
                                .iter()
                                .position(|st| {
                                    reg.statuses[st.def_idx as usize].official_id == 115083
                                })
                        {
                            state.players[who as usize].combat_statuses.remove(tpos);
                            recompute_listen_mask(reg, &mut state.players[who as usize]);
                        }
                        on_summon_disposed(reg, state, who, sm_id);
                    }
                    if sm_id == 116140 && remove {
                        // SilverCapybaraSummon (116140) on selfDispose at usage 0: deal ferocity Physical dmg (even 0, so SummonDMGBonus boosts it)
                        execute_ops(
                            reg,
                            state,
                            who,
                            0x20,
                            &[EffectOp::DamageActive {
                                dmg_type: DamageType::Physical,
                                value: silver_ferocity as i8,
                            }],
                            SkillType::Passive,
                        );
                    }
                    if sm_id == 121033 {
                        // Cryo Hypostasis PiercingIceridge (121033): 1 Cryo to `recentOppFrom($.my.active)`
                        let base = state.players[who as usize].active_idx as i32;
                        let opp_p = &state.players[opp as usize];
                        let mut best_c = opp_p.active_idx as usize;
                        let mut best_d = i32::MAX;
                        for (c, pos) in [(0usize, 3i32), (0, 0), (1, 1), (2, 2)] {
                            if opp_p.characters[c].is_alive() {
                                let d = (pos - base).abs();
                                if d < best_d {
                                    best_d = d;
                                    best_c = c;
                                }
                            }
                        }
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            best_c,
                            DamageType::Cryo,
                            1,
                            SkillType::Passive,
                        );
                    } else if sm_id == 116103 {
                        // Kachina TurboTwirlyLetItRip (116103): 1 Geo + 1 Piercing to opp.next (+1/+1 if TurboDrillField 116101)
                        // AND emit TurboTwirlyTriggered -> NightRealmsGiftHeartOfUnity (216101) draws 1 (1/round)
                        let has_field = state.players[who as usize]
                            .combat_statuses
                            .iter()
                            .position(|st| reg.statuses[st.def_idx as usize].official_id == 116101);
                        let (geo_v, pierce_v) = if let Some(fpos) = has_field {
                            let mut rem_f = false;
                            if let Some(st_mut) =
                                state.players[who as usize].combat_statuses.get_mut(fpos)
                            {
                                st_mut.usage = st_mut.usage.saturating_sub(1);
                                if st_mut.usage == 0 {
                                    rem_f = true;
                                }
                            }
                            if rem_f {
                                state.players[who as usize].combat_statuses.remove(fpos);
                                recompute_listen_mask(reg, &mut state.players[who as usize]);
                            }
                            (2i8, 2i8)
                        } else {
                            (1i8, 1i8)
                        };
                        execute_ops(
                            reg,
                            state,
                            who,
                            0x20,
                            &[EffectOp::DamageActive {
                                dmg_type: DamageType::Geo,
                                value: geo_v,
                            }],
                            SkillType::Passive,
                        );
                        if let Some(next_opp) = state.players[opp as usize]
                            .next_alive_idx(state.players[opp as usize].active_idx)
                        {
                            apply_damage(
                                reg,
                                state,
                                who,
                                opp,
                                next_opp as usize,
                                DamageType::Piercing,
                                pierce_v,
                                SkillType::Passive,
                            );
                        }
                        let fire_kachina = {
                            let p = &mut state.players[who as usize];
                            if let Some(kc) = p.characters.iter().position(|ch| {
                                ch.is_alive()
                                    && ch.talent_idx != INVALID_DEF
                                    && reg.cards[ch.talent_idx as usize].official_id == 216101
                                    && ch.talent_round_used == 0
                            }) {
                                p.characters[kc].talent_round_used = 1;
                                true
                            } else {
                                false
                            }
                        };
                        if fire_kachina {
                            draw_cards_with_triggers(reg, state, who, 1);
                        }
                    } else if sm_id == 117042 && remove {
                        // Yaoyao YueguiThrowingMode01 (117042): final usage deals 2 Dendro & heals myMostInjured 2
                        execute_ops(
                            reg,
                            state,
                            who,
                            0x20,
                            &[
                                EffectOp::DamageActive {
                                    dmg_type: DamageType::Dendro,
                                    value: 2,
                                },
                                EffectOp::HealMostInjured { value: 2 },
                            ],
                            SkillType::Passive,
                        );
                    } else if matches!(sm_id, 127022..=127025)
                        && state.players[who as usize].characters.iter().any(|ch| {
                            ch.is_alive()
                                && ch.talent_idx != INVALID_DEF
                                && reg.cards[ch.talent_idx as usize].official_id == 227021
                        })
                    {
                        // Apep AThousandYoung (227021): ProliferatedOrganism (127022..=127025) deals +1 Dendro dmg
                        execute_ops(
                            reg,
                            state,
                            who,
                            0x20,
                            &[EffectOp::DamageActive {
                                dmg_type: DamageType::Dendro,
                                value: 2,
                            }],
                            SkillType::Passive,
                        );
                    } else if sm_id == 113101 {
                        // Lyney GrinmalkinHat (113101): +2 Pyro dmg if ConclusiveOvation (213101) equipped & target has Pyro aura (1/round)
                        let opp_p = &state.players[opp as usize];
                        let target_pyro =
                            opp_p.characters[opp_p.active_idx as usize].aura == Aura::Pyro;
                        let mut val = 1i8;
                        if target_pyro {
                            for ch in &mut state.players[who as usize].characters {
                                if ch.is_alive()
                                    && ch.talent_idx != INVALID_DEF
                                    && reg.cards[ch.talent_idx as usize].official_id == 213101
                                    && ch.talent_round_used == 0
                                {
                                    ch.talent_round_used = 1;
                                    val += 2;
                                    break;
                                }
                            }
                        }
                        execute_ops(
                            reg,
                            state,
                            who,
                            0x20,
                            &[EffectOp::DamageActive {
                                dmg_type: DamageType::Pyro,
                                value: val,
                            }],
                            SkillType::Passive,
                        );
                    } else if reg.summons[sm.def_idx as usize].official_id == 114081 {
                        // Yae Miko SesshouSakura (114081): deals 2 Electro if upgraded, else 1 Electro
                        let val = if sm.round_used == 2 { 2 } else { 1 };
                        let def_idx = state.players[opp as usize].active_idx as usize;
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            def_idx,
                            DamageType::Electro,
                            val,
                            SkillType::Passive,
                        );
                    } else if reg.summons[sm.def_idx as usize].official_id == 111093 {
                        // Layla CelestialDreamsphere (111093): 1 Cryo + if ShootingStar (111092) present, star += 1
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
                        for st in state.players[who as usize].combat_statuses.iter_mut() {
                            if reg.statuses[st.def_idx as usize].official_id == 111092 {
                                st.counter = st.counter.saturating_add(1);
                                break;
                            }
                        }
                    } else if reg.summons[sm.def_idx as usize].official_id == 205 {
                        // Thundercloud (205): damageValue is 3 under LunarDomain, 2 otherwise
                        let val = if sm.round_used == 3 { 3 } else { 2 };
                        let def_idx = state.players[opp as usize].active_idx as usize;
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            def_idx,
                            DamageType::Electro,
                            val,
                            SkillType::Passive,
                        );
                    } else if reg.summons[sm.def_idx as usize].official_id == 114092 {
                        // Lisa LightningRoseSummon (114092): consumes ConductiveLisa (114091) for +stacks Electro dmg
                        let def_idx = state.players[opp as usize].active_idx as usize;
                        let bonus = if let Some(cpos) = state.players[opp as usize].characters
                            [def_idx]
                            .statuses
                            .iter()
                            .position(|st| reg.statuses[st.def_idx as usize].official_id == 114091)
                        {
                            let stacks = state.players[opp as usize].characters[def_idx]
                                .statuses
                                .remove(cpos)
                                .counter;
                            recompute_listen_mask(reg, &mut state.players[opp as usize]);
                            stacks
                        } else {
                            0
                        };
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            def_idx,
                            DamageType::Electro,
                            2 + bonus,
                            SkillType::Passive,
                        );
                    } else if matches!(
                        reg.summons[sm.def_idx as usize].official_id,
                        SUMMON_LARGE_WIND_SPIRIT | 115012
                    ) {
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
                        execute_ops(reg, state, who, 0x20, ops, SkillType::Passive);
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
                if !state.players[who as usize].active().is_alive()
                    && state.players[who as usize].alive_count() > 0
                {
                    state.end_phase_summon_idx = (i + 1) as u8;
                    state.end_phase_summon_limit = limit as u8;
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who,
                        next_turn_after: first,
                    };
                    return;
                }
            }

            // Experimental Field Generator ShockBlast (126052): 1 Piercing to all chars without Evasion (126053)
            if state.players[who as usize]
                .combat_statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 126052)
            {
                for target_side in [who, opp] {
                    for c in 0..MAX_CHARS {
                        if state.players[target_side as usize].characters[c].is_alive()
                            && !state.players[target_side as usize].characters[c]
                                .statuses
                                .iter()
                                .any(|st| reg.statuses[st.def_idx as usize].official_id == 126053)
                        {
                            apply_damage(
                                reg,
                                state,
                                who,
                                target_side,
                                c,
                                DamageType::Piercing,
                                1,
                                SkillType::Passive,
                            );
                        }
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
                if reg.cards[sp.def_idx as usize].official_id == 321011 {
                    // Vanarana (321011): absorb up to 2 unused dice using official absorbDice("seq", 2)
                    // Priority: non-Omni first, then highest count, then lowest diceIndex
                    let p = &mut state.players[who as usize];
                    let mut absorbed = [0u8; 2];
                    let mut n_abs = 0u8;
                    for _ in 0..2 {
                        let mut best_dt: Option<DiceType> = None;
                        let mut best_key = (2u8, 0i16, 99u8);
                        for idx in 0..8usize {
                            let cnt = p.dice.count_idx(idx);
                            if cnt > 0 {
                                let dt = DiceType::from_idx(idx);
                                let is_omni = u8::from(dt == DiceType::Omni);
                                let key = (is_omni, -(cnt as i16), idx as u8);
                                if key < best_key {
                                    best_key = key;
                                    best_dt = Some(dt);
                                }
                            }
                        }
                        if let Some(dt) = best_dt {
                            p.dice.remove(dt, 1);
                            absorbed[n_abs as usize] = dt as u8;
                            n_abs += 1;
                        } else {
                            break;
                        }
                    }
                    if let Some(sp_mut) = p.supports.get_mut(j) {
                        sp_mut.counter = n_abs;
                        sp_mut.round_used = (absorbed[0] & 0x0F) | ((absorbed[1] & 0x0F) << 4);
                    }
                    j += 1;
                    continue;
                }
                // Seirai Island (321019): duration 2 countdown at End Phase
                if reg.cards[sp.def_idx as usize].official_id == 321019 {
                    let mut rem = false;
                    if let Some(sp_mut) = state.players[who as usize].supports.get_mut(j) {
                        sp_mut.usage = sp_mut.usage.saturating_sub(1);
                        if sp_mut.usage == 0 {
                            rem = true;
                        }
                    }
                    if rem {
                        state.players[who as usize].supports.remove(j);
                        let any_seirai = [0usize, 1].into_iter().any(|side| {
                            state.players[side]
                                .supports
                                .iter()
                                .any(|s| reg.cards[s.def_idx as usize].official_id == 321019)
                        });
                        if !any_seirai {
                            state.players[0].special_flags &= !special_flag::HAS_SEIRAI_ISLAND;
                            state.players[1].special_flags &= !special_flag::HAS_SEIRAI_ISLAND;
                        }
                        recompute_listen_mask(reg, &mut state.players[who as usize]);
                    } else {
                        j += 1;
                    }
                    continue;
                }
                let mut remove = false;
                for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
                    match *tr {
                        TriggerKind::EndPhaseOps { ops } => {
                            if reg.cards[sp.def_idx as usize].official_id == 321016
                                && state.players[who as usize].hands.len() > 2
                            {
                                continue;
                            }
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

        // Conductive attachments in `who`'s hand (snapshotted before End Phase) deal piercing damage
        // to `who`'s highest-HP alive char. Attachments created DURING End Phase wait until next round.
        if (state.players[who as usize].special_flags & special_flag::HAS_HAND_CONDUCTIVE) != 0 {
            let cond_mask = state.end_phase_cond_mask[who as usize];
            let mut any_cond = false;
            for hi in 0..state.players[who as usize].hands.len() {
                if check_winner(state) {
                    return;
                }
                let layers =
                    state.players[who as usize].hands.as_slice()[hi].conductive & CONDUCTIVE_MASK;
                if layers > 0 {
                    any_cond = true;
                    if (cond_mask & (1u16 << hi)) == 0 {
                        continue;
                    }
                    let my_act = state.players[who as usize].active_idx as usize;
                    let mut best_c = None;
                    let mut best_hp = i8::MIN;
                    for off in 0..MAX_CHARS {
                        let c = (my_act + off) % MAX_CHARS;
                        let ch = &state.players[who as usize].characters[c];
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

fn run_char_end_phase_statuses(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    opp: u8,
    c_idx: usize,
) {
    if !state.players[who as usize].characters[c_idx].is_alive() {
        return;
    }
    // Flowing Purity (311110) End Phase: attach 1 BondOfLife (122) to holder
    let w_idx = state.players[who as usize].characters[c_idx].weapon_idx;
    if w_idx != INVALID_DEF
        && reg.cards[w_idx as usize].official_id == 311110
        && let Some(bol_idx) = reg.find_status_idx(122)
    {
        add_char_status(reg, &mut state.players[who as usize], c_idx, bol_idx);
    }
    // Equipped talent End Phase triggers (Tartaglia 212041, Dehya 213091) run on character's entities
    let t_idx = state.players[who as usize].characters[c_idx].talent_idx;
    if t_idx != INVALID_DEF {
        match reg.cards[t_idx as usize].official_id {
            212041 => {
                // Tartaglia AbyssalMayhemHydrospout (212041): if opp.active has Riptide (112043), deal 1 Piercing to opp.active
                let opp_a = state.players[opp as usize].active_idx as usize;
                if state.players[opp as usize].characters[opp_a].is_alive()
                    && state.players[opp as usize].characters[opp_a]
                        .statuses
                        .iter()
                        .any(|st| reg.statuses[st.def_idx as usize].official_id == 112043)
                {
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        opp_a,
                        DamageType::Piercing,
                        1,
                        SkillType::Passive,
                    );
                }
            }
            213091 => {
                // Dehya StalwartAndTrue (213091): on endPhase if HP <= 6, heal 2
                let p = &mut state.players[who as usize];
                if p.characters[c_idx].hp <= 6 {
                    heal_char(reg, p, c_idx, 2);
                }
            }
            _ => {}
        }
    }
    let mut si = 0;
    while si < state.players[who as usize].characters[c_idx].statuses.len() {
        if check_winner(state) {
            return;
        }
        let st = state.players[who as usize].characters[c_idx]
            .statuses
            .as_slice()[si];
        if st.def_idx == reg.lingering_aeon_idx {
            let mut remove = false;
            if let Some(st_mut) = state.players[who as usize].characters[c_idx]
                .statuses
                .get_mut(si)
            {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    remove = true;
                }
            }
            if remove {
                state.players[who as usize].characters[c_idx]
                    .statuses
                    .remove(si);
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
            if !remove {
                si += 1;
            }
            continue;
        }
        let st_id = reg.statuses[st.def_idx as usize].official_id;
        if st_id == 114041 {
            // Cyno PactswornPathclearer (114041): End Phase reliance +1 (if >= 8, -6)
            if let Some(st_mut) = state.players[who as usize].characters[c_idx]
                .statuses
                .get_mut(si)
            {
                let nv = st_mut.counter + 1;
                st_mut.counter = if nv >= 8 { nv - 6 } else { nv };
            }
            si += 1;
            continue;
        }
        if st_id == 114091 {
            if let Some(st_mut) = state.players[who as usize].characters[c_idx]
                .statuses
                .get_mut(si)
            {
                st_mut.counter = (st_mut.counter + 1).min(4);
            }
            si += 1;
            continue;
        }
        if st_id == 112091 {
            if let Some(st_mut) = state.players[who as usize].characters[c_idx]
                .statuses
                .get_mut(si)
            {
                st_mut.usage = (st_mut.usage + 1).min(3);
            }
            si += 1;
            continue;
        }
        if st_id == 115092 {
            // Faruzan PressurizedCollapse (115092): switch holder to active & dispose
            state.players[who as usize].characters[c_idx]
                .statuses
                .remove(si);
            let prev = state.players[who as usize].active_idx as usize;
            if prev != c_idx && state.players[who as usize].characters[c_idx].is_alive() {
                let p = &mut state.players[who as usize];
                p.active_idx = c_idx as u8;
                on_char_become_active(reg, p, c_idx);
                fire_on_switch_active_hooks(reg, state, who, prev, c_idx);
            }
            continue;
        }
        if st_id == 123061 {
            // Goldflame Qucusaur Tyrant GoldflameState (123061): only triggers when holder is active
            if state.players[who as usize].active_idx as usize == c_idx {
                let mut rem = false;
                if let Some(st_mut) = state.players[who as usize].characters[c_idx]
                    .statuses
                    .get_mut(si)
                {
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        rem = true;
                    }
                }
                if rem {
                    state.players[who as usize].characters[c_idx]
                        .statuses
                        .remove(si);
                    recompute_listen_mask(reg, &mut state.players[who as usize]);
                }
                let has_fb = state.players[who as usize].characters[c_idx].talent_idx
                    != INVALID_DEF
                    && reg.cards[state.players[who as usize].characters[c_idx].talent_idx as usize]
                        .official_id
                        == 223061;
                let chosen_idx = if has_fb && !state.players[who as usize].hands.is_empty() {
                    Some(
                        state
                            .rng
                            .next_bound(state.players[who as usize].hands.len()),
                    )
                } else {
                    None
                };
                let extra_dmg = chosen_idx.map_or(0i8, |hi| {
                    let hc = state.players[who as usize].hands.as_slice()[hi];
                    (i16::from(reg.cards[hc.def_idx as usize].cost.total_dice())
                        + i16::from(hc.cost_delta))
                    .max(0) as i8
                });
                let opp_active = state.players[opp as usize].active_idx as usize;
                for oc in 0..MAX_CHARS {
                    if oc != opp_active && state.players[opp as usize].characters[oc].is_alive() {
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            oc,
                            DamageType::Piercing,
                            1,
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
                    DamageType::Pyro,
                    1 + extra_dmg,
                    SkillType::Passive,
                );
                if let Some(hi) = chosen_idx
                    && hi < state.players[who as usize].hands.len()
                {
                    let rem_card = state.players[who as usize].hands.remove(hi);
                    on_card_discarded(reg, state, who, rem_card);
                }
                if !rem {
                    si += 1;
                }
            } else {
                si += 1;
            }
            continue;
        }
        if st_id == 121042 {
            // Frost Operative OnslaughtStance (121042): deal 1 Piercing to every enemy with BondOfLife (122)
            for oc in 0..MAX_CHARS {
                if state.players[opp as usize].characters[oc].is_alive()
                    && state.players[opp as usize].characters[oc]
                        .statuses
                        .iter()
                        .any(|ost| reg.statuses[ost.def_idx as usize].official_id == 122)
                {
                    apply_damage(
                        reg,
                        state,
                        who,
                        opp,
                        oc,
                        DamageType::Piercing,
                        1,
                        SkillType::Passive,
                    );
                }
            }
            si += 1;
            continue;
        }
        if st_id == 126031 {
            // Golden Wolflord GoldenCorrosion (126031): on endPhase when standby (or opp has BeastlyCorrosion 226031)
            let has_bc = state.players[opp as usize].characters.iter().any(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 226031
            });
            let is_standby = state.players[who as usize].active_idx as usize != c_idx;
            if has_bc || is_standby {
                let cur_usage = if has_bc { st.usage } else { st.usage.min(3) };
                let val = cur_usage as i8;
                let mut rem = false;
                if let Some(st_mut) = state.players[who as usize].characters[c_idx]
                    .statuses
                    .get_mut(si)
                {
                    st_mut.usage = cur_usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        rem = true;
                    }
                }
                if rem {
                    state.players[who as usize].characters[c_idx]
                        .statuses
                        .remove(si);
                }
                apply_damage(
                    reg,
                    state,
                    opp,
                    who,
                    c_idx,
                    DamageType::Piercing,
                    val,
                    SkillType::Passive,
                );
                if !rem {
                    si += 1;
                }
            } else {
                si += 1;
            }
            continue;
        }
        if st_id == 127011 {
            // Jadeplume Terrorshroom RadicalVitalityStatus (127011): if vitality >= max -> reset & lose all energy
            let max_v = if state.players[who as usize].characters[c_idx].talent_idx != INVALID_DEF
                && reg.cards[state.players[who as usize].characters[c_idx].talent_idx as usize]
                    .official_id
                    == 227011
            {
                4
            } else {
                3
            };
            if st.counter >= max_v {
                if let Some(st_mut) = state.players[who as usize].characters[c_idx]
                    .statuses
                    .get_mut(si)
                {
                    st_mut.counter = 0;
                }
                state.players[who as usize].characters[c_idx].energy = 0;
            }
            si += 1;
            continue;
        }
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

fn finish_end_phase_and_next_round(reg: &Registry, state: &mut GameState) {
    // Official order (`game.ts:972-975`): draw 2 cards BEFORE `onRoundEnd` duration expiry.
    let first = if state.first_end_player <= 1 {
        state.first_end_player
    } else {
        state.config.host_who & 1
    };
    for who in [first, first ^ 1] {
        draw_cards_with_triggers(reg, state, who, 2);
        if check_winner(state) {
            return;
        }
    }

    for p in &mut state.players {
        for ch in &mut p.characters {
            let mut i = 0;
            while i < ch.statuses.len() {
                let st = ch.statuses.as_slice()[i];
                let sdef = &reg.statuses[st.def_idx as usize];
                let mut remove = false;
                if sdef.duration > 0 {
                    let st_mut = ch.statuses.get_mut(i).unwrap();
                    st_mut.duration = st_mut.duration.saturating_sub(1);
                    if st_mut.duration == 0 {
                        remove = true;
                    }
                }
                if !remove
                    && sdef.prepare_skill_idx == INVALID_DEF
                    && sdef.triggers.iter().any(|t| {
                        matches!(
                            t,
                            TriggerKind::InfuseNormal {
                                normal_only: true,
                                ..
                            }
                        )
                    })
                {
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
            let mut remove = false;
            if sdef.duration > 0 {
                let st_mut = p.combat_statuses.get_mut(j).unwrap();
                st_mut.duration = st_mut.duration.saturating_sub(1);
                if st_mut.duration == 0 {
                    remove = true;
                }
            }
            if !remove && st.def_idx == reg.inspiration_field_idx {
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
    }

    start_new_round(reg, state);
}

fn heal_char(reg: &Registry, p: &mut PlayerState, char_idx: usize, value: i8) {
    if value <= 0 || !p.characters[char_idx].is_alive() {
        return;
    }
    // Arlecchino (1314) passive 13144: cancels all healing except BalemoonRising (13143)
    if reg.characters[p.characters[char_idx].def_idx as usize].official_id == 1314 {
        return;
    }
    let mut amt = value;
    // Bond of Life (122): absorbs healing before HP is restored; disposing it triggers Sigewinne's
    // `DetailedDiagnosisThoroughTreatmentStatus` (112136) for +1 max HP (and +1 HP).
    if let Some(bol_pos) = p.characters[char_idx]
        .statuses
        .iter()
        .position(|st| reg.statuses[st.def_idx as usize].official_id == 122)
    {
        let mut bol_cleared = false;
        if let Some(st_mut) = p.characters[char_idx].statuses.get_mut(bol_pos) {
            let deducted = (st_mut.usage as i8).min(amt);
            amt -= deducted;
            st_mut.usage = st_mut.usage.saturating_sub(deducted as u8);
            if st_mut.usage == 0 {
                bol_cleared = true;
            }
        }
        if bol_cleared {
            p.characters[char_idx].statuses.remove(bol_pos);
            if let Some(dd_pos) = p.characters[char_idx]
                .statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 112136)
            {
                let mut dd_rem = false;
                if let Some(st_mut) = p.characters[char_idx].statuses.get_mut(dd_pos) {
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        dd_rem = true;
                    }
                }
                if dd_rem {
                    p.characters[char_idx].statuses.remove(dd_pos);
                }
                p.characters[char_idx].max_hp = p.characters[char_idx].max_hp.saturating_add(1);
                p.characters[char_idx].hp = p.characters[char_idx].hp.saturating_add(1);
            }
            recompute_listen_mask(reg, p);
        }
    }
    if amt > 0 {
        let before = p.characters[char_idx].hp;
        p.characters[char_idx].hp =
            (p.characters[char_idx].hp + amt).min(p.characters[char_idx].max_hp);
        if p.characters[char_idx].hp > before {
            trigger_on_damaged_or_healed_equip(reg, p, char_idx);
            // Seirai Island (321019): on healed (`listenTo all`) -> attach DistantStorm (301019)
            if (p.special_flags & special_flag::HAS_SEIRAI_ISLAND) != 0
                && let Some(ds_idx) = reg.find_status_idx(301019)
            {
                add_char_status(reg, p, char_idx, ds_idx);
            }
        }
    }
}

fn consume_nightsoul_with_hooks(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    char_idx: usize,
    amount: i8,
) -> bool {
    if amount <= 0 {
        return false;
    }
    // 1. CrucibleOfDeathAndLife (113152): `on cancelConsumeNightsoul` (samePlayer) -> cancel & consume usage by `amount`
    {
        let p = &mut state.players[who as usize];
        for c in 0..MAX_CHARS {
            if !p.characters[c].is_alive() {
                continue;
            }
            if let Some(pos) = p.characters[c]
                .statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 113152)
            {
                let mut rem = false;
                if let Some(st_mut) = p.characters[c].statuses.get_mut(pos) {
                    st_mut.usage = st_mut.usage.saturating_sub(amount as u8);
                    if st_mut.usage == 0 {
                        rem = true;
                    }
                }
                if rem {
                    p.characters[c].statuses.remove(pos);
                    recompute_listen_mask(reg, p);
                }
                return false;
            }
        }
    }
    // 2. Consume Nightsoul on `char_idx`
    let mut consumed = false;
    let mut reached_zero = false;
    let mut ns_pos_opt = None;
    {
        let p = &mut state.players[who as usize];
        for (si, st) in p.characters[char_idx].statuses.iter_mut().enumerate() {
            if reg.statuses[st.def_idx as usize].is_nightsoul && st.counter > 0 {
                st.counter = (st.counter - amount).max(0);
                consumed = true;
                if st.counter == 0 {
                    reached_zero = true;
                    ns_pos_opt = Some(si);
                }
                break;
            }
        }
    }
    if !consumed {
        return false;
    }
    // 3. AbundantPhlogistonInEffect (303238): `on consumeNightsoul` -> gain 1 Nightsoul & dispose
    let mut gained_from_phlogiston = false;
    {
        let p = &mut state.players[who as usize];
        if let Some(ap_pos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 303238)
        {
            p.combat_statuses.remove(ap_pos);
            for st in p.characters[char_idx].statuses.iter_mut() {
                let sd = &reg.statuses[st.def_idx as usize];
                if sd.is_nightsoul {
                    st.counter = (st.counter + 1).min(sd.max_usage.max(2) as i8);
                    gained_from_phlogiston = true;
                    break;
                }
            }
            recompute_listen_mask(reg, p);
        }
    }
    // 4. Mavuika FightingSpirit (13154): on consumeNightsoul (samePlayer) -> Mavuika gains +1 special_energy (max 6)
    for ch in &mut state.players[who as usize].characters {
        if ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1315 {
            ch.special_energy = (ch.special_energy + 1).min(6);
        }
    }
    // 5. Auto-dispose Nightsoul/Technique if still 0
    if reached_zero && !gained_from_phlogiston {
        let p = &mut state.players[who as usize];
        let ch = &mut p.characters[char_idx];
        let is_ns_tech = ch.technique_idx != INVALID_DEF
            && matches!(
                reg.cards[ch.technique_idx as usize].official_id,
                112142 | 115112 | 116102 | 116112
            );
        if is_ns_tech {
            ch.technique_idx = INVALID_DEF;
            if let Some(pos) = ns_pos_opt
                && pos < ch.statuses.len()
            {
                ch.statuses.remove(pos);
            }
            recompute_listen_mask(reg, p);
        } else if let Some(pos) = ns_pos_opt
            && pos < ch.statuses.len()
            && reg.statuses[ch.statuses.as_slice()[pos].def_idx as usize].official_id == 113151
        {
            ch.statuses.remove(pos);
            if let Some(ar_pos) = p
                .combat_statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 113153)
            {
                p.combat_statuses.remove(ar_pos);
            }
            recompute_listen_mask(reg, p);
        }
    }
    true
}

fn fire_before_technique_hooks(reg: &Registry, state: &mut GameState, who: u8, caller_idx: usize) {
    // Kinich GrappleLink (117091): `on beforeTechnique` (samePlayer, caller != self.master) ->
    // gain 1 Nightsoul; if Nightsoul == 2 and !GrapplePrepare (117094), attach GrapplePrepare & consume 2 Nightsoul.
    for c in 0..MAX_CHARS {
        if c == caller_idx || !state.players[who as usize].characters[c].is_alive() {
            continue;
        }
        let has_link = state.players[who as usize].characters[c]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 117091);
        if !has_link {
            continue;
        }
        let mut ns_val = 0i8;
        {
            let p = &mut state.players[who as usize];
            if let Some(st) = p.characters[c]
                .statuses
                .iter_mut()
                .find(|st| reg.statuses[st.def_idx as usize].is_nightsoul)
            {
                st.counter = (st.counter + 1).min(2);
                ns_val = st.counter;
            } else if let Some(ns_idx) = reg.find_status_idx(117092) {
                add_char_status(reg, p, c, ns_idx);
                ns_val = 1;
            }
        }
        let has_prep = state.players[who as usize].characters[c]
            .statuses
            .iter()
            .any(|st| reg.statuses[st.def_idx as usize].official_id == 117094);
        if ns_val == 2 && !has_prep {
            if let Some(gp_idx) = reg.find_status_idx(117094) {
                add_char_status(reg, &mut state.players[who as usize], c, gp_idx);
            }
            consume_nightsoul_with_hooks(reg, state, who, c, 2);
        }
    }
}

fn execute_technique_skill(reg: &Registry, state: &mut GameState, who: u8, ends_turn: &mut bool) {
    let act_i = state.players[who as usize].active_idx as usize;
    let tech_idx = state.players[who as usize].characters[act_i].technique_idx;
    if tech_idx == INVALID_DEF {
        *ends_turn = false;
        return;
    }
    let tech_id = reg.cards[tech_idx as usize].official_id;
    let active_elem =
        reg.characters[state.players[who as usize].characters[act_i].def_idx as usize].element;
    let tmask = team_elem_mask(reg, &state.players[who as usize]);
    let cost = match tech_id {
        112142 => DiceCost {
            elem_type: DiceType::Hydro,
            elem_count: 1,
            aligned: 0,
            void: 0,
            energy: 0,
            legend: 0,
        },
        113154 => DiceCost {
            elem_type: DiceType::Unspecified,
            elem_count: 0,
            aligned: 0,
            void: 1,
            energy: 0,
            legend: 0,
        },
        113155 => DiceCost::default(),
        127032 => DiceCost {
            elem_type: DiceType::Unspecified,
            elem_count: 0,
            aligned: 1,
            void: 0,
            energy: 1,
            legend: 0,
        },
        122051 => DiceCost {
            elem_type: DiceType::Unspecified,
            elem_count: 0,
            aligned: 1,
            void: 0,
            energy: 0,
            legend: 0,
        },
        313008 => DiceCost {
            elem_type: DiceType::Unspecified,
            elem_count: 0,
            aligned: 0,
            void: 3,
            energy: 0,
            legend: 0,
        },
        115112 => DiceCost {
            elem_type: DiceType::Anemo,
            elem_count: 2,
            aligned: 0,
            void: 0,
            energy: 0,
            legend: 0,
        },
        116102 => DiceCost {
            elem_type: DiceType::Geo,
            elem_count: 1,
            aligned: 0,
            void: 0,
            energy: 0,
            legend: 0,
        },
        _ => {
            *ends_turn = false;
            return;
        }
    };
    let Some(used) = state.players[who as usize]
        .dice
        .canonical_payment(cost, active_elem, tmask)
    else {
        *ends_turn = false;
        return;
    };
    if cost.energy > 0 && state.players[who as usize].characters[act_i].energy < cost.energy {
        *ends_turn = false;
        return;
    }
    {
        let p = &mut state.players[who as usize];
        p.dice.subtract_pool(used);
        if cost.energy > 0 {
            p.characters[act_i].energy = p.characters[act_i].energy.saturating_sub(cost.energy);
        }
        p.plunging = PlungingStatus::None;
    }
    fire_before_technique_hooks(reg, state, who, act_i);
    let opp = who ^ 1;
    match tech_id {
        112142 => {
            // Mualani BiteyShark -> SharkySurfboard (1121422):
            // switchActive(my.prev), attach BiteTarget (112143) to opp.active; if no standby consume 1 Nightsoul
            let prev_opt = state.players[who as usize].prev_alive_idx(act_i as u8);
            if let Some(prev) = prev_opt
                && prev as usize != act_i
            {
                let p = &mut state.players[who as usize];
                p.active_idx = prev;
                p.plunging = PlungingStatus::Eligible;
                on_char_become_active(reg, p, prev as usize);
                fire_on_switch_active_hooks(reg, state, who, act_i, prev as usize);
            }
            let opp_a = state.players[opp as usize].active_idx as usize;
            if state.players[opp as usize].characters[opp_a].is_alive()
                && let Some(bt_idx) = reg.find_status_idx(112143)
            {
                add_char_status(reg, &mut state.players[opp as usize], opp_a, bt_idx);
            }
            if state.players[who as usize].alive_count() <= 1 {
                consume_nightsoul_with_hooks(reg, state, who, act_i, 1);
            }
        }
        113154 => {
            // Mavuika FlamestriderSoaringAscent -> SoaringAscent (1131541):
            // consume 1 Nightsoul, deal 4 Pyro, usage -= 1 (dispose if 0)
            consume_nightsoul_with_hooks(reg, state, who, act_i, 1);
            let def_idx = state.players[opp as usize].active_idx as usize;
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Pyro,
                4,
                SkillType::Passive,
            );
            let p = &mut state.players[who as usize];
            p.characters[act_i].technique_usage =
                p.characters[act_i].technique_usage.saturating_sub(1);
            if p.characters[act_i].technique_usage == 0 {
                p.characters[act_i].technique_idx = INVALID_DEF;
                recompute_listen_mask(reg, p);
            }
        }
        113155 => {
            // Mavuika FlamestriderBlazingTrail -> BlazingTrail (1131551):
            // switchActive(my.next), convert 2 dice to Omni, continueNextTurn if !opp.declared_end
            if let Some(next) = state.players[who as usize].next_alive_idx(act_i as u8)
                && next as usize != act_i
            {
                let p = &mut state.players[who as usize];
                p.active_idx = next;
                p.plunging = PlungingStatus::Eligible;
                on_char_become_active(reg, p, next as usize);
                fire_on_switch_active_hooks(reg, state, who, act_i, next as usize);
            }
            let mut conv = 0u8;
            for dt_i in 1..=7usize {
                while conv < 2 && state.players[who as usize].dice.count_idx(dt_i) > 0 {
                    state.players[who as usize]
                        .dice
                        .remove(DiceType::from_idx(dt_i), 1);
                    state.players[who as usize].dice.add(DiceType::Omni, 1);
                    conv += 1;
                }
            }
            if !state.players[opp as usize].declared_end {
                state.skip_next_turn_mask |= 1u8 << opp;
            }
            let p = &mut state.players[who as usize];
            p.characters[act_i].technique_usage =
                p.characters[act_i].technique_usage.saturating_sub(1);
            if p.characters[act_i].technique_usage == 0 {
                p.characters[act_i].technique_idx = INVALID_DEF;
                recompute_listen_mask(reg, p);
            }
        }
        127032 => {
            // Eremite SpiritOfOmenDendroSpiritserpent -> VinyRazorscale (1270321):
            // 1 Dendro (+1 from SpiritserpentsBlessing 127033 without consuming technique usage), else usage -= 1
            let mut had_blessing = false;
            {
                let p = &mut state.players[who as usize];
                if let Some(bpos) = p
                    .combat_statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 127033)
                {
                    had_blessing = true;
                    let mut rem = false;
                    if let Some(st_mut) = p.combat_statuses.get_mut(bpos) {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            rem = true;
                        }
                    }
                    if rem {
                        p.combat_statuses.remove(bpos);
                        recompute_listen_mask(reg, p);
                    }
                }
            }
            let def_idx = state.players[opp as usize].active_idx as usize;
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Dendro,
                if had_blessing { 2 } else { 1 },
                SkillType::Passive,
            );
            if !had_blessing {
                let p = &mut state.players[who as usize];
                p.characters[act_i].technique_usage =
                    p.characters[act_i].technique_usage.saturating_sub(1);
                if p.characters[act_i].technique_usage == 0 {
                    p.characters[act_i].technique_idx = INVALID_DEF;
                    recompute_listen_mask(reg, p);
                }
            }
        }
        122051 => {
            // Hydro Hilichurl Rogue MistBubbleSlime -> BubbleBattleTactics (1220511):
            // usage -= 1 (autoDispose false!), attach MistBubbleLockdownPreparing (122053)
            let p = &mut state.players[who as usize];
            p.characters[act_i].technique_usage =
                p.characters[act_i].technique_usage.saturating_sub(1);
            if let Some(prep_idx) = reg.find_status_idx(122053) {
                add_char_status(reg, p, act_i, prep_idx);
            }
            if p.supports
                .iter()
                .any(|sp| reg.cards[sp.def_idx as usize].official_id == 321028)
            {
                add_exercise(reg, p, act_i, 3);
            }
            trigger_fruits_of_training(reg, p, Some(act_i));
            recompute_listen_mask(reg, p);
        }
        115112 => {
            // Chasca SoulsniperRitualStaff -> MultitargetFire (1151121):
            // consume 1 Nightsoul, deal 1 Anemo, discard 3 max-cost hand cards (inside one EventBatch so
            // DarkShadow only barriers the outer Anemo hit and does NOT barrier nested ShadowhuntShell damage!).
            consume_nightsoul_with_hooks(reg, state, who, act_i, 1);
            DEFERRED_SEEDS.with(|c| {
                let mut b = c.get();
                b.depth = b.depth.saturating_add(1);
                c.set(b);
            });
            let def_idx = state.players[opp as usize].active_idx as usize;
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Anemo,
                1,
                SkillType::Passive,
            );
            execute_ops(
                reg,
                state,
                who,
                0,
                &[EffectOp::DiscardHighestHand { count: 3 }],
                SkillType::Passive,
            );
            let outer_done = DEFERRED_SEEDS.with(|c| {
                let mut b = c.get();
                b.depth = b.depth.saturating_sub(1);
                c.set(b);
                b.depth == 0
            });
            if outer_done {
                settle_dark_shadow_barrier(reg, state, opp);
            }
        }
        313008 => {
            // Tatankasaurus -> SpiritedState (3130081):
            // usage -= 1 (dispose if 0), attach TatankasaurusStatus01 (301303) -> CollectiveOfPlenty +3 Exercise
            let p = &mut state.players[who as usize];
            p.characters[act_i].technique_usage =
                p.characters[act_i].technique_usage.saturating_sub(1);
            if p.characters[act_i].technique_usage == 0 {
                p.characters[act_i].technique_idx = INVALID_DEF;
            }
            if let Some(t1_idx) = reg.find_status_idx(301303) {
                add_char_status(reg, p, act_i, t1_idx);
            }
            if p.supports
                .iter()
                .any(|sp| reg.cards[sp.def_idx as usize].official_id == 321028)
            {
                add_exercise(reg, p, act_i, 3);
            }
            trigger_fruits_of_training(reg, p, Some(act_i));
            recompute_listen_mask(reg, p);
        }
        116102 => {
            // Kachina TurboTwirly -> TwirlyTwirlyBamBam (1161021):
            // consume 1 Nightsoul; if TurboDrillField (116101) deal 3 Geo + 2 Piercing to opp.next, else 2 Geo + 1 Piercing
            consume_nightsoul_with_hooks(reg, state, who, act_i, 1);
            let mut has_field = false;
            {
                let p = &mut state.players[who as usize];
                if let Some(fpos) = p
                    .combat_statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 116101)
                {
                    has_field = true;
                    let mut rem = false;
                    if let Some(st_mut) = p.combat_statuses.get_mut(fpos) {
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            rem = true;
                        }
                    }
                    if rem {
                        p.combat_statuses.remove(fpos);
                        recompute_listen_mask(reg, p);
                    }
                }
            }
            let opp_a = state.players[opp as usize].active_idx as usize;
            let opp_next = state.players[opp as usize].next_alive_idx(opp_a as u8);
            apply_damage(
                reg,
                state,
                who,
                opp,
                opp_a,
                DamageType::Geo,
                if has_field { 3 } else { 2 },
                SkillType::Passive,
            );
            if !check_winner(state)
                && let Some(nx) = opp_next
                && nx as usize != opp_a
            {
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    nx as usize,
                    DamageType::Piercing,
                    if has_field { 2 } else { 1 },
                    SkillType::Passive,
                );
            }
        }
        _ => {}
    }
}

fn settle_dark_shadow_barrier(reg: &Registry, state: &mut GameState, defender: u8) {
    let mut disposed = false;
    {
        let p = &mut state.players[defender as usize];
        let mut s = 0;
        while s < p.summons.len() {
            let sm = p.summons.as_slice()[s];
            if reg.summons[sm.def_idx as usize].official_id == 122043 && (sm.round_used & 0x80) != 0
            {
                let sm_mut = p.summons.get_mut(s).unwrap();
                sm_mut.round_used &= !0x80;
                sm_mut.usage = sm_mut.usage.saturating_sub(2);
                if sm_mut.usage == 0 {
                    p.summons.remove(s);
                    disposed = true;
                    continue;
                }
            }
            s += 1;
        }
        if disposed {
            recompute_listen_mask(reg, p);
        }
    }
    if disposed {
        on_summon_disposed(reg, state, defender, 122043);
    }
}

fn finish_burst_scan(reg: &Registry, state: &mut GameState, side: u8, disc_cost: i8) {
    {
        let p = &mut state.players[side as usize];
        if let Some(bs_pos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 117082)
        {
            let mut rem = false;
            if let Some(st_mut) = p.combat_statuses.get_mut(bs_pos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                p.combat_statuses.remove(bs_pos);
            }
        }
        if let Some(dc_pos) = p
            .combat_statuses
            .iter()
            .position(|st| st.def_idx == reg.dendro_core_idx)
        {
            let mut rem = false;
            if let Some(st_mut) = p.combat_statuses.get_mut(dc_pos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                p.combat_statuses.remove(dc_pos);
            }
        } else if let Some(bc_pos) = p
            .summons
            .iter()
            .position(|sm| sm.def_idx == reg.bountiful_core_idx)
        {
            let mut rem = false;
            if let Some(sm_mut) = p.summons.get_mut(bc_pos) {
                sm_mut.usage = sm_mut.usage.saturating_sub(1);
                if sm_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                p.summons.remove(bc_pos);
            }
        }
        recompute_listen_mask(reg, p);
    }
    let opp = side ^ 1;
    let def_idx = state.players[opp as usize].active_idx as usize;
    if state.players[opp as usize].characters[def_idx].is_alive() && disc_cost > 0 {
        apply_damage(
            reg,
            state,
            side,
            opp,
            def_idx,
            DamageType::Dendro,
            disc_cost,
            SkillType::Passive,
        );
    }
}

fn add_exercise(reg: &Registry, p: &mut PlayerState, char_idx: usize, delta: i8) {
    if !p.characters[char_idx].is_alive() {
        return;
    }
    let Some(ex_idx) = reg.find_status_idx(301025) else {
        return;
    };
    let (old_layer, new_layer) = if let Some(pos) = p.characters[char_idx]
        .statuses
        .iter()
        .position(|st| st.def_idx == ex_idx)
    {
        let st = p.characters[char_idx].statuses.get_mut(pos).unwrap();
        let old = st.counter;
        let next = (old + delta).min(5);
        st.counter = next;
        (old, next)
    } else {
        let next = delta.min(5);
        if p.characters[char_idx].statuses.len() < crate::state::MAX_CHAR_STATUSES {
            p.characters[char_idx].statuses.push(StatusInst {
                def_idx: ex_idx,
                usage: 1,
                round_used: 0,
                duration: 0,
                counter: next,
            });
            recompute_listen_mask(reg, p);
        }
        (0, next)
    };
    if old_layer < 3 && new_layer >= 3 {
        heal_char(reg, p, char_idx, 1);
    }
}

fn trigger_fruits_of_training(reg: &Registry, p: &mut PlayerState, exclude_char: Option<usize>) {
    let Some(f2_idx) = reg.find_status_idx(303242) else {
        return;
    };
    let mut fired = [false; MAX_CHARS];
    for (c_idx, ch) in p.characters.iter_mut().enumerate() {
        if !ch.is_alive() || exclude_char == Some(c_idx) {
            continue;
        }
        if let Some(pos) = ch
            .statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 303241)
        {
            let mut rem = false;
            if let Some(st_mut) = ch.statuses.get_mut(pos) {
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    rem = true;
                }
            }
            if rem {
                ch.statuses.remove(pos);
            }
            fired[c_idx] = true;
        }
    }
    for (c_idx, &did) in fired.iter().enumerate() {
        if did {
            add_char_status(reg, p, c_idx, f2_idx);
        }
    }
}

fn notify_opp_generate_dice(reg: &Registry, state: &mut GameState, gen_who: u8, count: u8) {
    if count == 0 {
        return;
    }
    let opp = (gen_who ^ 1) as usize;
    if !state.players[opp]
        .combat_statuses
        .iter()
        .any(|st| reg.statuses[st.def_idx as usize].official_id == 303236)
    {
        return;
    }
    for _ in 0..count {
        let Some(pos) = state.players[opp]
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 303236)
        else {
            break;
        };
        let mut rem = false;
        if let Some(st_mut) = state.players[opp].combat_statuses.get_mut(pos) {
            st_mut.usage = st_mut.usage.saturating_sub(1);
            if st_mut.usage == 0 {
                rem = true;
            }
        }
        if rem {
            state.players[opp].combat_statuses.remove(pos);
            recompute_listen_mask(reg, &mut state.players[opp]);
        }
        if !state.players[opp].declared_end {
            state.players[opp].dice.add(DiceType::Omni, 1);
        } else if let Some(sh_idx) = reg.find_status_idx(203) {
            add_combat_status(reg, &mut state.players[opp], sh_idx);
        }
    }
}

fn run_emperor_imperial_panoply(reg: &Registry, state: &mut GameState, who: u8) {
    let emp_c = match state.players[who as usize]
        .characters
        .iter()
        .position(|ch| ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 2304)
    {
        Some(c) => c,
        None => return,
    };
    let mut removed_other = 0u8;
    let mut aegis_disposed = false;
    {
        let p = &mut state.players[who as usize];
        // Check & remove non-ArmoredCrabCarapace char status shields
        for ch in &mut p.characters {
            let mut si = 0;
            while si < ch.statuses.len() {
                let st = ch.statuses.as_slice()[si];
                let sdef = &reg.statuses[st.def_idx as usize];
                let is_shield = sdef.official_id != 123041
                    && sdef.triggers.iter().any(|t| {
                        matches!(
                            t,
                            TriggerKind::ReduceDamage {
                                is_shield: true,
                                ..
                            }
                        )
                    });
                if is_shield {
                    if sdef.official_id == 123024 {
                        aegis_disposed = true;
                    }
                    ch.statuses.remove(si);
                    removed_other += 1;
                } else {
                    si += 1;
                }
            }
        }
        // Check & remove combat status shields
        let mut ci = 0;
        while ci < p.combat_statuses.len() {
            let st = p.combat_statuses.as_slice()[ci];
            let sdef = &reg.statuses[st.def_idx as usize];
            let is_shield = sdef.triggers.iter().any(|t| {
                matches!(
                    t,
                    TriggerKind::ReduceDamage {
                        is_shield: true,
                        ..
                    }
                )
            });
            if is_shield {
                p.combat_statuses.remove(ci);
                removed_other += 1;
            } else {
                ci += 1;
            }
        }
        if removed_other > 0 {
            let mut add_shield = removed_other.saturating_mul(2);
            if p.characters[emp_c].talent_idx != INVALID_DEF
                && reg.cards[p.characters[emp_c].talent_idx as usize].official_id == 223041
                && p.characters[emp_c].talent_round_used == 0
            {
                p.characters[emp_c].talent_round_used = 1;
                add_shield = add_shield.saturating_add(2);
            }
            if let Some(acc_idx) = reg.find_status_idx(123041) {
                if let Some(acc) = p.characters[emp_c]
                    .statuses
                    .iter_mut()
                    .find(|st| st.def_idx == acc_idx)
                {
                    acc.usage = acc.usage.saturating_add(add_shield).min(20);
                } else {
                    add_char_status(reg, p, emp_c, acc_idx);
                    if let Some(acc) = p.characters[emp_c]
                        .statuses
                        .iter_mut()
                        .find(|st| st.def_idx == acc_idx)
                    {
                        acc.usage = add_shield.min(20);
                    }
                }
            }
            recompute_listen_mask(reg, p);
        }
    }
    if aegis_disposed {
        let opp = who ^ 1;
        for c in 0..MAX_CHARS {
            if state.players[opp as usize].characters[c].is_alive() {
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

fn on_summon_disposed(reg: &Registry, state: &mut GameState, who: u8, sm_id: OfficialId) {
    // Dehya FierySanctumField (113093) on selfDispose: remove FierySanctumsProtection (113094)
    if sm_id == 113093 {
        let mut rem_prot = false;
        let p = &mut state.players[who as usize];
        if let Some(pos) = p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 113094)
        {
            p.combat_statuses.remove(pos);
            recompute_listen_mask(reg, p);
            rem_prot = true;
        }
        if rem_prot {
            trigger_windcutter_vanguard(reg, state, who ^ 1);
        }
    }
    // Fatui Electro Cicin Mage ElectroCicin (124041) on selfDispose: remove CrushingThunder (124044) from opp
    if sm_id == 124041 {
        let opp_p = &mut state.players[(who ^ 1) as usize];
        if let Some(pos) = opp_p
            .combat_statuses
            .iter()
            .position(|st| reg.statuses[st.def_idx as usize].official_id == 124044)
        {
            opp_p.combat_statuses.remove(pos);
            recompute_listen_mask(reg, opp_p);
        }
    }
    // HalfTulpa01..04 (122061..=122064): on selfDispose -> heal Hydro Tulpa (2206) by 2
    if matches!(sm_id, 122061..=122064) {
        let p = &mut state.players[who as usize];
        for c in 0..MAX_CHARS {
            if p.characters[c].is_alive()
                && reg.characters[p.characters[c].def_idx as usize].official_id == 2206
            {
                heal_char(reg, p, c, 2);
                break;
            }
        }
        return;
    }
    // Hydro Tulpa BranchingFlow (22064): on non-HalfTulpa summon dispose while Tulpa HP >= 3 (1/round),
    // deal 2 Piercing to Tulpa and summon first missing HalfTulpa01..04.
    let tulpa_c = state.players[who as usize]
        .characters
        .iter()
        .position(|ch| {
            ch.is_alive()
                && reg.characters[ch.def_idx as usize].official_id == 2206
                && ch.hp >= 3
                && ch.elem_skill_used_round == 0
        });
    if let Some(tc) = tulpa_c {
        state.players[who as usize].characters[tc].elem_skill_used_round = 1;
        apply_damage(
            reg,
            state,
            who,
            who,
            tc,
            DamageType::Piercing,
            2,
            SkillType::Passive,
        );
        let p = &mut state.players[who as usize];
        let next_half = [122061u32, 122062, 122063, 122064]
            .into_iter()
            .find(|&hid| {
                !p.summons
                    .iter()
                    .any(|s| reg.summons[s.def_idx as usize].official_id == hid)
            })
            .unwrap_or(122064);
        if let Some(hidx) = reg.find_summon_idx(next_half) {
            add_summon(reg, p, hidx);
        }
    }
}

fn trigger_single_summon_end_phase(reg: &Registry, state: &mut GameState, who: u8, idx: usize) {
    if idx >= state.players[who as usize].summons.len() {
        return;
    }
    let sm = state.players[who as usize].summons.as_slice()[idx];
    let sm_id = reg.summons[sm.def_idx as usize].official_id;
    let silver_ferocity = if sm_id == 116140 { sm.round_used } else { 0 };
    if let TriggerKind::EndPhaseOps { ops } = reg.summons[sm.def_idx as usize].trigger {
        let mut rem = false;
        if let Some(sm_mut) = state.players[who as usize].summons.get_mut(idx) {
            sm_mut.usage = sm_mut.usage.saturating_sub(1);
            if sm_mut.usage == 0 {
                rem = true;
            }
        }
        if rem {
            state.players[who as usize].summons.remove(idx);
            recompute_listen_mask(reg, &mut state.players[who as usize]);
            on_summon_disposed(reg, state, who, sm_id);
        }
        if sm_id == 116103 {
            execute_ops(reg, state, who, 0x20, ops, SkillType::Passive);
            let fire_kachina = {
                let p = &mut state.players[who as usize];
                if let Some(kc) = p.characters.iter().position(|ch| {
                    ch.is_alive()
                        && ch.talent_idx != INVALID_DEF
                        && reg.cards[ch.talent_idx as usize].official_id == 216101
                        && ch.talent_round_used == 0
                }) {
                    p.characters[kc].talent_round_used = 1;
                    true
                } else {
                    false
                }
            };
            if fire_kachina {
                draw_cards_with_triggers(reg, state, who, 1);
            }
        } else if sm_id == 117042 && rem {
            execute_ops(
                reg,
                state,
                who,
                0x20,
                &[
                    EffectOp::DamageActive {
                        dmg_type: DamageType::Dendro,
                        value: 2,
                    },
                    EffectOp::HealMostInjured { value: 2 },
                ],
                SkillType::Passive,
            );
        } else if matches!(sm_id, 127022..=127025)
            && state.players[who as usize].characters.iter().any(|ch| {
                ch.is_alive()
                    && ch.talent_idx != INVALID_DEF
                    && reg.cards[ch.talent_idx as usize].official_id == 227021
            })
        {
            execute_ops(
                reg,
                state,
                who,
                0x20,
                &[EffectOp::DamageActive {
                    dmg_type: DamageType::Dendro,
                    value: 2,
                }],
                SkillType::Passive,
            );
        } else {
            execute_ops(reg, state, who, 0x20, ops, SkillType::Passive);
        }
        if sm_id == 116140 && rem {
            execute_ops(
                reg,
                state,
                who,
                0x20,
                &[EffectOp::DamageActive {
                    dmg_type: DamageType::Physical,
                    value: silver_ferocity as i8,
                }],
                SkillType::Passive,
            );
        }
    }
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
