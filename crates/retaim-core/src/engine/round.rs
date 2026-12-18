// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Round start, roll phase transition, action turn entry, and prepared skills.

use super::*;

#[inline(never)]
pub(super) fn start_new_round(reg: &Registry, state: &mut GameState) {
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
            if ch.talent_idx == INVALID_DEF
                || reg.cards[ch.talent_idx as usize].official_id != 216121
            {
                ch.talent_round_used = 0;
            }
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

#[inline(never)]
pub(super) fn enter_action_phase_from_roll(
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
            .chain(p.pile.iter().map(|pc| pc.def_idx()))
            .find(|&cidx| {
                let bm = reg.cards[cidx as usize].blessing_elem_mask;
                bm != 0 && bm == tmask && !p.supports.iter().any(|sp| sp.def_idx == cidx)
            });
        if let Some(bidx) = blessing_idx {
            let in_hand = p.hands.iter().any(|h| h.def_idx == bidx);
            if in_hand || p.hands.len() < MAX_HANDS {
                p.hands.retain(|h| h.def_idx != bidx);
                p.pile.retain(|pc| pc.def_idx() != bidx);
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
        if state.round.is_multiple_of(2) {
            let has_2306 = state.players[w as usize]
                .characters
                .iter()
                .any(|ch| ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 2306);
            if has_2306 && let Some(gf_idx) = reg.find_status_idx(123061) {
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
        // Serene (322027) `on actionPhase` (usage 2): create 1 random Melusine Support card (302206..=302215)
        {
            const SERENE_SUPPORTS: [OfficialId; 10] = [
                302206, 302207, 302208, 302209, 302210, 302211, 302212, 302213, 302214, 302215,
            ];
            let mut si = 0usize;
            let mut serene_removed = false;
            while si < state.players[w as usize].supports.len() {
                if reg.cards[state.players[w as usize].supports.as_slice()[si].def_idx as usize]
                    .official_id
                    == 322027
                {
                    let mut rem = false;
                    if let Some(sp_mut) = state.players[w as usize].supports.get_mut(si) {
                        sp_mut.usage = sp_mut.usage.saturating_sub(1);
                        if sp_mut.usage == 0 {
                            rem = true;
                        }
                    }
                    let pick_id = SERENE_SUPPORTS[state.rng.next_bound(SERENE_SUPPORTS.len())];
                    if let Some(cidx) = reg.find_card_idx(pick_id) {
                        let p = &mut state.players[w as usize];
                        if p.hands.len() < MAX_HANDS {
                            p.hands.push(HandCard {
                                def_idx: cidx,
                                cost_delta: 0,
                                conductive: NOT_IN_INITIAL_PILE_BIT,
                            });
                            trigger_puff_pops(reg, p);
                        }
                    }
                    if rem {
                        state.players[w as usize].supports.remove(si);
                        serene_removed = true;
                        continue;
                    }
                }
                si += 1;
            }
            if serene_removed {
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

pub(super) fn trigger_round_start_supports(reg: &Registry, state: &mut GameState, who: u8) {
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

pub(super) fn enter_action_turn(reg: &Registry, state: &mut GameState, who: u8) {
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
    let combined_mask = state.players[0].listen_mask | state.players[1].listen_mask;
    if (combined_mask & event_mask::HAS_CUSTOM_BEFORE_ACTION) != 0
        && run_custom_before_action(reg, state, actor)
    {
        return;
    }
    if (combined_mask & event_mask::ON_BEFORE_ACTION) != 0
        && run_on_before_action_triggers(reg, state, actor)
    {
        return;
    }
    if (state.players[actor as usize].special_flags & special_flag::HAS_PREPARED_SKILL) != 0
        && run_prepared_skill_turn(reg, state, actor)
    {
        return;
    }
    let p = &mut state.players[actor as usize];
    p.can_charged = p.dice.total().is_multiple_of(2);
    state.waiting = WaitingFor::Action { who: actor };
}

#[cold]
#[inline(never)]
fn run_custom_before_action(reg: &Registry, state: &mut GameState, actor: u8) -> bool {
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
            let discarded_def = state.players[side as usize].pile.pop().unwrap().def_idx();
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
                return true;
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
                return true;
            }
            finish_burst_scan(reg, state, side, disc_cost as i8);
            if check_winner(state) {
                return true;
            }
            if !state.players[opp_s as usize].active().is_alive()
                && state.players[opp_s as usize].alive_count() > 0
            {
                state.waiting = WaitingFor::DefeatedSwitch {
                    who: opp_s,
                    next_turn_after: actor,
                };
                return true;
            }
        }
    }
    false
}

#[cold]
#[inline(never)]
fn run_on_before_action_triggers(reg: &Registry, state: &mut GameState, actor: u8) -> bool {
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
                if sdef.official_id == 117094
                    && c_idx != state.players[actor as usize].active_idx as usize
                {
                    si += 1;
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
                    if sdef.official_id == 117094 {
                        // Kinich GrapplePrepare (117094): `once beforeAction` (when master is active)
                        // -> 3 Dendro to `$.recentOppFrom(:self.master)`.
                        let opp = actor ^ 1;
                        let base = c_idx as i32;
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
                            actor,
                            opp,
                            best_c,
                            DamageType::Dendro,
                            3,
                            SkillType::Passive,
                        );
                        if check_winner(state) {
                            return true;
                        }
                        if !state.players[opp as usize].active().is_alive()
                            && state.players[opp as usize].alive_count() > 0
                        {
                            state.waiting = WaitingFor::DefeatedSwitch {
                                who: opp,
                                next_turn_after: actor,
                            };
                            return true;
                        }
                    } else if sdef.official_id == 114154 {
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
                    return true;
                }
                let opp = actor ^ 1;
                if !state.players[opp as usize].active().is_alive()
                    && state.players[opp as usize].alive_count() > 0
                {
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who: opp,
                        next_turn_after: actor,
                    };
                    return true;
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
    // Kinich GrappleLink (117091): `on beforeAction { listenTo all }` -> if Nightsoul == 2
    // and `!GrapplePrepare` (117094), attach GrapplePrepare & consume 2 Nightsoul.
    // Runs after `actor`'s existing `GrapplePrepare` so freshly attached 117094 waits until next beforeAction.
    for w in [actor, actor ^ 1] {
        if (state.players[w as usize].listen_mask & event_mask::ON_BEFORE_ACTION) == 0 {
            continue;
        }
        for c in 0..MAX_CHARS {
            if !state.players[w as usize].characters[c].is_alive() {
                continue;
            }
            let has_link = state.players[w as usize].characters[c]
                .statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 117091);
            if !has_link {
                continue;
            }
            let ns_val = state.players[w as usize].characters[c]
                .statuses
                .iter()
                .find(|st| reg.statuses[st.def_idx as usize].is_nightsoul)
                .map_or(0, |st| st.counter);
            let has_prep = state.players[w as usize].characters[c]
                .statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 117094);
            if ns_val == 2 && !has_prep {
                if let Some(gp_idx) = reg.find_status_idx(117094) {
                    add_char_status(reg, &mut state.players[w as usize], c, gp_idx);
                }
                consume_nightsoul_with_hooks(reg, state, w, c, 2);
            }
        }
    }
    false
}

#[cold]
#[inline(never)]
fn run_prepared_skill_turn(reg: &Registry, state: &mut GameState, actor: u8) -> bool {
    // 2. Auto-execute prepared / `replaceActionBySkill` skill if active character holds one
    //    (Beidou, Candace, Flins, Varesa, Gaming `WushouArts`, Kazuha `MidareRanzan*`, etc.)
    {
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
                    return true;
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
                    return true;
                }
                enter_action_turn(reg, state, next_after);
                return true;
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
                    return true;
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
                    return true;
                }
                enter_action_turn(reg, state, next_after);
                return true;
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
                    return true;
                }
                if !state.players[opp_a as usize].active().is_alive()
                    && state.players[opp_a as usize].alive_count() > 0
                {
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who: opp_a,
                        next_turn_after: actor ^ 1,
                    };
                    return true;
                }
                enter_action_turn(reg, state, actor ^ 1);
                return true;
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
                return true;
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
                return true;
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
            return true;
        }
    }
    false
}
