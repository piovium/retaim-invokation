// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// End-phase summon & character status resolution and round advancement.

use super::*;

#[inline(never)]
pub(super) fn run_end_phase(reg: &Registry, state: &mut GameState) {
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

#[inline(never)]
pub(super) fn continue_end_phase(reg: &Registry, state: &mut GameState) {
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
                    let defer_dispose = matches!(sm_id, 205 | 115 | 116095);
                    if let Some(sm_mut) = state.players[who as usize].summons.get_mut(i) {
                        sm_mut.usage = sm_mut.usage.saturating_sub(1);
                        if sm_mut.usage == 0 && !defer_dispose {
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
                    if defer_dispose
                        && i < state.players[who as usize].summons.len()
                        && state.players[who as usize].summons.as_slice()[i].def_idx == sm.def_idx
                        && state.players[who as usize].summons.as_slice()[i].usage == 0
                    {
                        state.players[who as usize].summons.remove(i);
                        limit = limit.saturating_sub(1);
                        recompute_listen_mask(reg, &mut state.players[who as usize]);
                        on_summon_disposed(reg, state, who, sm_id);
                        remove = true;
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

pub(super) fn run_char_end_phase_statuses(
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

pub(super) fn finish_end_phase_and_next_round(reg: &Registry, state: &mut GameState) {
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
                    // Kinich GrappleLink (117091) on selfDispose: dispose NightsoulsBlessing (117092)
                    if removed_id == 117091
                        && let Some(npos) = ch
                            .statuses
                            .iter()
                            .position(|st| reg.statuses[st.def_idx as usize].official_id == 117092)
                    {
                        ch.statuses.remove(npos);
                        if npos < i {
                            i -= 1;
                        }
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

pub(super) fn trigger_single_summon_end_phase(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    idx: usize,
) {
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
