// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Board entity insertion (summons/statuses) and switch/discard/Nightsoul/support hooks.

use super::*;

#[inline]
pub(super) fn trigger_mutual_weapons_mentorship(reg: &Registry, p: &mut PlayerState) {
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
pub(super) fn on_char_become_active(reg: &Registry, p: &mut PlayerState, char_idx: usize) {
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

pub(super) fn on_summon_entered(reg: &Registry, state: &mut GameState, _owner: u8) {
    // Linnea passive (16144): when ANY summon enters either side's field (1/round) -> add SummonDMGBonus (218)
    let mut sdb_idx_cache: Option<DefIdx> = None;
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
            let sdb_idx = match sdb_idx_cache {
                Some(idx) => Some(idx),
                None => {
                    sdb_idx_cache = reg.find_status_idx(218);
                    sdb_idx_cache
                }
            };
            if let Some(idx) = sdb_idx {
                add_combat_status(reg, player, idx);
            }
        }
    }
}

pub(super) fn has_any_shield_or_barrier(reg: &Registry, p: &PlayerState) -> bool {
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

pub(super) fn has_target_shield_or_barrier(
    reg: &Registry,
    p: &PlayerState,
    target_idx: usize,
) -> bool {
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

pub(super) fn trigger_seamless_shield_proc(reg: &Registry, state: &mut GameState, who: u8) {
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

pub(super) fn on_pile_card_discarded(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    _cidx: DefIdx,
) {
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

pub(super) fn fire_on_switch_active_hooks(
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
pub(super) fn trigger_nefer_lunar_bloom(reg: &Registry, p: &mut PlayerState) {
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
pub(super) fn trigger_gravity_interference(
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
        let def_p = &state.players[defender as usize];
        let def_idx = if def_p.active().is_alive() {
            def_p.active_idx as usize
        } else if let Some(next) = def_p.next_alive_idx(def_p.active_idx) {
            next as usize
        } else {
            return;
        };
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
pub(super) fn on_card_discarded(reg: &Registry, state: &mut GameState, who: u8, rem: HandCard) {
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
        p.pile.push(PileCard::generated(sh_idx));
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
pub(super) fn on_discard_or_tune_card(reg: &Registry, p: &mut PlayerState, card_cost: u8) {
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

/// Citlali (1114) `SongsOfProfoundMystery` + `Itzpapa` (111143): once/round on selectCard or reaction,
/// Citlali gains +1 Nightsoul; reaching 2 Nightsoul fires 1 Cryo damage to opp active.
#[inline]
pub(super) fn trigger_citlali_nightsoul_gain(reg: &Registry, state: &mut GameState, who: u8) {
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

pub(super) fn add_summon(reg: &Registry, p: &mut PlayerState, def_idx: DefIdx) {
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
            // Guardian of Apep's Oasis HeartOfOasis (127029): on entityEnter(ProliferatedOrganism01..04)
            if matches!(sdef.official_id, 127022..=127025) {
                on_proliferated_organism_enter(reg, p);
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
        p.special_flags |= sdef.special_flags;
        // Guardian of Apep's Oasis HeartOfOasis (127029): on entityEnter(ProliferatedOrganism01..04)
        if matches!(sdef.official_id, 127022..=127025) {
            on_proliferated_organism_enter(reg, p);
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
        if sdef.official_id == 116091
            && let Some(gi_idx) = reg.find_status_idx(116098)
            && let Some(ch_c) = p.characters.iter().position(|ch| {
                ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1609
            })
        {
            // Chiori GrouchyKnifewieldingTamoto (116091): on selfEnter attach GeoInfusion (116098) to Chiori
            add_char_status(reg, p, ch_c, gi_idx);
        }
        if def_idx == reg.bountiful_core_idx {
            p.special_flags |= special_flag::HAS_BOUNTIFUL_CORE;
        }
    }
}

fn on_proliferated_organism_enter(reg: &Registry, p: &mut PlayerState) {
    let Some(hpos) = p
        .combat_statuses
        .iter()
        .position(|st| reg.statuses[st.def_idx as usize].official_id == 127029)
    else {
        return;
    };
    let count = {
        let st = p.combat_statuses.get_mut(hpos).unwrap();
        st.counter = st.counter.saturating_add(1);
        st.counter
    };
    if count == 4 {
        p.combat_statuses.remove(hpos);
        if let Some(apep_c) = p
            .characters
            .iter()
            .position(|ch| ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 2702)
        {
            if let Some(r_idx) = reg.find_status_idx(127027) {
                add_char_status(reg, p, apep_c, r_idx);
            }
            if let Some(a_idx) = reg.find_status_idx(127028) {
                add_char_status(reg, p, apep_c, a_idx);
            }
        }
        recompute_listen_mask(reg, p);
    }
}

pub(super) fn add_combat_status(reg: &Registry, p: &mut PlayerState, def_idx: DefIdx) {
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
    p.special_flags |= sdef.special_flags;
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

pub(super) fn add_char_status(
    reg: &Registry,
    p: &mut PlayerState,
    char_idx: usize,
    def_idx: DefIdx,
) {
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
            117092 => 0,
            _ if sdef.is_nightsoul => 1,
            _ => 0,
        },
    });
    p.listen_mask |= sdef.listen_mask;
    p.special_flags |= sdef.special_flags;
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

pub(super) fn consume_nightsoul_with_hooks(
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

pub(super) fn finish_burst_scan(reg: &Registry, state: &mut GameState, side: u8, disc_cost: i8) {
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

pub(super) fn add_exercise(reg: &Registry, p: &mut PlayerState, char_idx: usize, delta: i8) {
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

pub(super) fn trigger_fruits_of_training(
    reg: &Registry,
    p: &mut PlayerState,
    exclude_char: Option<usize>,
) {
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

pub(super) fn notify_opp_generate_dice(
    reg: &Registry,
    state: &mut GameState,
    gen_who: u8,
    count: u8,
) {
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

#[cold]
#[inline(never)]
pub(super) fn run_emperor_imperial_panoply(reg: &Registry, state: &mut GameState, who: u8) {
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

pub(super) fn on_summon_disposed(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    sm_id: OfficialId,
) {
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
    // Chiori GrouchyKnifewieldingTamoto (116091) on selfDispose: remove GeoInfusion (116098) from Chiori
    if sm_id == 116091 {
        let p = &mut state.players[who as usize];
        let mut removed = false;
        for ch in &mut p.characters {
            if let Some(pos) = ch
                .statuses
                .iter()
                .position(|st| reg.statuses[st.def_idx as usize].official_id == 116098)
            {
                ch.statuses.remove(pos);
                removed = true;
            }
        }
        if removed {
            recompute_listen_mask(reg, p);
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
