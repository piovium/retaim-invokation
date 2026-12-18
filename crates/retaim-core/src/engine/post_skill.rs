// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Post-skill triggers, deferred KO continuation, Seed of Skandha, and PuffPops.

use super::*;

#[inline(never)]
pub(super) fn finish_post_skill(reg: &Registry, state: &mut GameState, pending: PendingPostSkill) {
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
    // Arataki Itto FightClubLegend (16051): track normal attack count this round for AratakiIchiban (216051)
    if skill_official_id == 16051 {
        let ch = &mut state.players[pending.caster as usize].characters
            [pending.caster_char_idx as usize];
        if ch.is_alive() {
            ch.talent_round_used = ch.talent_round_used.saturating_add(1);
        }
    }
    // Raiden Shogun ChakraDesiderataStatus (114072): when another ally uses Elemental Burst, +1 chakra (max 3)
    if pending.skill_type == SkillType::Burst {
        let p = &mut state.players[pending.caster as usize];
        for (c, ch) in p.characters.iter_mut().enumerate() {
            if c != pending.caster_char_idx as usize && ch.is_alive() {
                for st in ch.statuses.iter_mut() {
                    if reg.statuses[st.def_idx as usize].official_id == 114072 {
                        st.counter = (st.counter + 1).min(3);
                    }
                }
            }
        }
    }
    // Guardian of Apep's Oasis ReignitedHeartOfOasis (127027): after skill, remove OasisNourishment (127026) and heal holder by usage
    {
        let p = &mut state.players[pending.caster as usize];
        let c_idx = pending.caster_char_idx as usize;
        if p.characters[c_idx].is_alive()
            && p.characters[c_idx]
                .statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 127027)
            && let Some(npos) = p
                .combat_statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 127026)
        {
            let heal_amt = p.combat_statuses.as_slice()[npos].usage as i8;
            p.combat_statuses.remove(npos);
            recompute_listen_mask(reg, p);
            if heal_amt > 0 {
                heal_char(reg, p, c_idx, heal_amt);
            }
        }
    }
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
    let is_prepared_skill =
        pending.skill_idx != INVALID_DEF && reg.skills[pending.skill_idx as usize].is_prepared;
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
        is_prepared_skill,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn trigger_after_skill(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    caster_char_idx: usize,
    skill_type: SkillType,
    was_charged: bool,
    was_plunging: bool,
    pre_combat_len: usize,
    skill_official_id: OfficialId,
    is_prepared_skill: bool,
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
    if !is_prepared_skill && !state.players[who as usize].combat_statuses.is_empty() {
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
        let mut removed_tc = false;
        for ch in &mut p.characters {
            if ch.is_alive()
                && let Some(tc_pos) = ch
                    .statuses
                    .iter()
                    .position(|st| reg.statuses[st.def_idx as usize].official_id == 114132)
            {
                ch.statuses.remove(tc_pos);
                ch.energy = (ch.energy + 1).min(ch.max_energy);
                removed_tc = true;
            }
        }
        if removed_tc {
            recompute_listen_mask(reg, p);
        }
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

    // 0c2. Chiori's `EffortlesslyOutclassingOpponentsTamoto` (116093): on useSkill (caller != Chiori, 1/round) -> 1 Geo damage
    if reg.characters[state.players[who as usize].characters[caster_char_idx].def_idx as usize]
        .official_id
        != 1609
    {
        let mut fires = 0u8;
        for sm in state.players[who as usize].summons.iter_mut() {
            if reg.summons[sm.def_idx as usize].official_id == 116093 && sm.round_used == 0 {
                sm.round_used += 1;
                fires += 1;
            }
        }
        let opp = who ^ 1;
        for _ in 0..fires {
            if check_winner(state) {
                break;
            }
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
                    p.pile.push(PileCard::new(
                        hc.def_idx,
                        (hc.conductive & NOT_IN_INITIAL_PILE_BIT) != 0,
                    ));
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

pub(super) struct DeferredSeedBuf {
    pub(super) len: u8,
    pub(super) entries: [(u8, u8); 6],
    pub(super) hci_len: u8,
    pub(super) hci_entries: [(u8, u32, bool, bool); 8],
}

std::thread_local! {
    pub(super) static IN_DEFEATED_SWITCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// 1-byte nesting counter kept separate from `DeferredSeedBuf` so hot skill/damage paths
    /// never copy the 80-byte buffer out of TLS when empty (99.9% of steps).
    pub(super) static DEFERRED_DEPTH: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    pub(super) static DEFERRED_NONEMPTY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static DEFERRED_SEEDS: std::cell::Cell<DeferredSeedBuf> = const {
        std::cell::Cell::new(DeferredSeedBuf {
            len: 0,
            entries: [(0, 0); 6],
            hci_len: 0,
            hci_entries: [(0, 0, false, false); 8],
        })
    };
}

pub(super) fn trigger_puff_pops(reg: &Registry, p: &mut PlayerState) {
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

pub(super) fn fire_seed_of_skandha_other_only(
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

pub(super) fn fire_seed_of_skandha_alive(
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
