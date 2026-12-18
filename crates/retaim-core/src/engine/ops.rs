// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Declarative `EffectOp` interpreter, card draw, HCI triggers, and healing.

use super::*;

#[inline]
pub(super) fn pop_pile_card(reg: &Registry, p: &mut PlayerState) -> Option<(DefIdx, i8, bool)> {
    let pc = p.pile.pop()?;
    let def_idx = pc.def_idx();
    let cost_delta = p.pile_top_cost_delta();
    p.set_pile_top_cost_delta(0);
    let not_initial = pc.not_initial() || reg.cards[def_idx as usize].is_token;
    Some((def_idx, cost_delta, not_initial))
}

#[inline]
pub(super) fn draw_cards(p: &mut PlayerState, count: usize) {
    for _ in 0..count {
        if let Some(pc) = p.pile.pop() {
            let cost_delta = p.pile_top_cost_delta();
            p.set_pile_top_cost_delta(0);
            if p.hands.len() < MAX_HANDS {
                p.hands.push(HandCard {
                    def_idx: pc.def_idx(),
                    cost_delta,
                    conductive: if pc.not_initial() {
                        NOT_IN_INITIAL_PILE_BIT
                    } else {
                        0
                    },
                });
            }
        } else {
            break;
        }
    }
}

pub(super) fn trigger_puff_pops_with_state(reg: &Registry, state: &mut GameState, who: u8) {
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

pub(super) fn run_hci_for_drawn_cards(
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
                        opp_p.pile.push(PileCard::generated(med_idx));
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
                        opp_p.pile.push(PileCard::generated(sm_idx));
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
pub(super) fn draw_cards_with_triggers(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    count: usize,
) {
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

pub(super) fn execute_ops(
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
                    let act = state.players[who as usize].active_idx as usize;
                    let mut best_c = None;
                    let mut best_missing = i8::MAX;
                    for off in 0..MAX_CHARS {
                        let c = (act + off) % MAX_CHARS;
                        let ch = &state.players[who as usize].characters[c];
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
                    let pos = p.pile.iter().position(|pc| {
                        let cd = &reg.cards[pc.def_idx() as usize];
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
                        let pc = p.pile.remove(i);
                        p.hands.push(HandCard {
                            def_idx: pc.def_idx(),
                            cost_delta: 0,
                            conductive: if pc.not_initial() {
                                NOT_IN_INITIAL_PILE_BIT
                            } else {
                                0
                            },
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
                    if let Some(i) = p.pile.iter().position(|pc| pc.def_idx() == card_idx) {
                        let pc = p.pile.remove(i);
                        p.hands.push(HandCard {
                            def_idx: pc.def_idx(),
                            cost_delta: 0,
                            conductive: if pc.not_initial() {
                                NOT_IN_INITIAL_PILE_BIT
                            } else {
                                0
                            },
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
            EffectOp::TransformTargetChar { from_idx, to_idx } => {
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                if p.characters[idx].def_idx == from_idx {
                    p.characters[idx].def_idx = to_idx;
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
                        Some(
                            Reaction::CrystallizeCryo
                            | Reaction::CrystallizeHydro
                            | Reaction::CrystallizePyro
                            | Reaction::CrystallizeElectro,
                        ) => {
                            add_combat_status(
                                reg,
                                &mut state.players[source_owner as usize],
                                reg.crystallize_shield_idx,
                            );
                        }
                        Some(Reaction::LunarCrystallizeHydro) => {
                            let ld_pos = state.players[source_owner as usize]
                                .combat_statuses
                                .iter()
                                .position(|st| {
                                    reg.statuses[st.def_idx as usize].official_id == 112171
                                });
                            let count = if ld_pos.is_some() { 3 } else { 1 };
                            if let Some(cidx) = reg.find_card_idx(211) {
                                let att = &mut state.players[source_owner as usize];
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
                            trigger_gravity_interference(
                                reg,
                                state,
                                source_owner,
                                target_owner,
                                Reaction::LunarCrystallizeHydro,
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
                            p.pile.push(PileCard::generated(card_idx));
                            p.pile.as_mut_slice()[pos..].rotate_right(1);
                        } else {
                            p.pile.push(PileCard::generated(card_idx));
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
                        p.pile.push(PileCard::new(
                            removed.def_idx,
                            (removed.conductive & NOT_IN_INITIAL_PILE_BIT) != 0,
                        ));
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
                        p.pile.push(PileCard::new(
                            removed.def_idx,
                            (removed.conductive & NOT_IN_INITIAL_PILE_BIT) != 0,
                        ));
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
                        p.pile.push(PileCard::new(
                            removed.def_idx,
                            (removed.conductive & NOT_IN_INITIAL_PILE_BIT) != 0,
                        ));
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
                            .rposition(|pc| reg.cards[pc.def_idx() as usize].talent_char_id != 0)
                        {
                            let pc = p.pile.remove(pos);
                            p.hands.push(HandCard {
                                def_idx: pc.def_idx(),
                                cost_delta: 0,
                                conductive: if pc.not_initial() {
                                    NOT_IN_INITIAL_PILE_BIT
                                } else {
                                    0
                                },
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
                    // Target opponent character with lowest HP (tie-break active-first, matching `$.opp.character.orderBy("health")`)
                    let opp_act = state.players[opp as usize].active_idx as usize;
                    let mut best_c = opp_act;
                    let mut best_hp = i8::MAX;
                    for off in 0..MAX_CHARS {
                        let c = (opp_act + off) % MAX_CHARS;
                        let ch = &state.players[opp as usize].characters[c];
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

pub(super) fn heal_char(reg: &Registry, p: &mut PlayerState, char_idx: usize, value: i8) {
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
        p.characters[char_idx].hp =
            (p.characters[char_idx].hp + amt).min(p.characters[char_idx].max_hp);
        // Official `primitive_operations.ts:469`: `onDamageOrHeal("HEAL")` fires unconditionally
        // whenever `value > 0` and not cancelled, even if `finalValue === 0` (already at full HP).
        trigger_on_damaged_or_healed_equip(reg, p, char_idx);
        // Seirai Island (321019): on healed (`listenTo all`) -> attach DistantStorm (301019)
        if (p.special_flags & special_flag::HAS_SEIRAI_ISLAND) != 0
            && let Some(ds_idx) = reg.find_status_idx(301019)
        {
            add_char_status(reg, p, char_idx, ds_idx);
        }
    }
}
