// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Skill execution body and equipped Technique skill execution.

use super::*;

pub(super) fn execute_skill_body(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    target_slot: u8,
    sdef: &crate::card_def::SkillDef,
) {
    DEFERRED_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
    execute_skill_body_inner(reg, state, who, target_slot, sdef);
    let new_depth = DEFERRED_DEPTH.with(|d| {
        let nd = d.get().saturating_sub(1);
        d.set(nd);
        nd
    });
    if new_depth == 0 {
        if DEFERRED_NONEMPTY.with(|f| f.replace(false)) {
            let (flushed_seeds, flushed_hci) = DEFERRED_SEEDS.with(|c| {
                let mut b = c.get();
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
        }
        if (state.players[0].listen_mask & event_mask::HAS_DARK_SHADOW) != 0 {
            settle_dark_shadow_barrier(reg, state, 0);
        }
        if (state.players[1].listen_mask & event_mask::HAS_DARK_SHADOW) != 0 {
            settle_dark_shadow_barrier(reg, state, 1);
        }
    }
}

#[inline(always)]
const fn is_custom_skill(id: OfficialId) -> bool {
    matches!(
        id,
        17032
            | 17033
            | 17034
            | 16142
            | 22022
            | 23012
            | 22073
            | 15032
            | 21012
            | SKILL_SEARING_ONSLAUGHT
            | SKILL_STELLAR_RESTORATION
            | 13022
            | 25012
            | 16074
            | 14185
            | 26045
            | 26047
            | 21052
            | 12142
            | 16082
            | 17063
            | 22012
            | 22013
            | 22014
            | 24022
            | 12104
            | 15061
            | 15063
            | 23052
            | 23053
            | 14054
            | 13102
            | 13104
            | 13103
            | 15082
            | 24062
            | 26033
            | 27013
            | 11122
            | 12091
            | 25025
            | 25026
            | 22042
            | 22052
            | 26022
            | 13132
            | 14092
            | 11061
            | 11062
            | 13062
            | 13073
            | 13092
            | 14082
            | 15052
            | 15122
            | 15123
            | 15162
            | 14132
            | 15133
            | 12121
            | 24043
            | 12074
            | 15053
            | 15033
            | 21023
            | 26053
            | 14083
            | 13141
            | 14033
            | 13143
            | 27053
            | 24053
            | 25033
            | 11165
            | 17123
            | 17113
            | 14182
            | 11142
            | 14152
            | 14155
            | 13152
            | 12092
            | 14151
            | 15112
            | 16102
            | 16111
            | 16112
            | 11143
            | 16062
            | 16063
            | SKILL_SUCROSE_BURST
            | SKILL_DANCE_OF_HAFTKARSVAR
            | 12083
    )
}

#[inline]
pub(super) fn execute_skill_body_inner(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    target_slot: u8,
    sdef: &crate::card_def::SkillDef,
) {
    state.phase_reaction_mask = 0;
    if !is_custom_skill(sdef.official_id) {
        execute_ops(reg, state, who, target_slot, sdef.ops, sdef.skill_type);
        return;
    }
    execute_skill_body_custom(reg, state, who, target_slot, sdef);
}

#[cold]
#[inline(never)]
fn execute_skill_body_custom(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    target_slot: u8,
    sdef: &crate::card_def::SkillDef,
) {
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
    if sdef.official_id == 14185 {
        // Flins ThunderousSymphony (14185): 4 Electro if friendly Thundercloud (205) summon present, else 2 Electro
        let has_tc = state.players[who as usize]
            .summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 205);
        let val = if has_tc { 4 } else { 2 };
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Electro,
            val,
            sdef.skill_type,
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
            state.players[who as usize]
                .pile
                .push(PileCard::generated(rh_idx));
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
            if let Some(pc) = state.players[who as usize].pile.pop() {
                on_pile_card_discarded(reg, state, who, pc.def_idx());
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
                    if let Some(pc) = state.players[pl as usize].pile.pop() {
                        on_pile_card_discarded(reg, state, pl, pc.def_idx());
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
        // Official `event_batch.ts:222-226`: `#pendingEvents` (discard triggers like ShadowhuntShell)
        // resolve BEFORE `safeDamageEvents` (Citlali `Itzpapa` `on damaged`), so defer `Itzpapa` via 0x80.
        let mut batch_mask = 0x80u8;
        apply_damage_batched(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Hydro,
            1 + extra,
            sdef.skill_type,
            &mut batch_mask,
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
            on_card_discarded(reg, state, who, hc);
            Some(rem_cost)
        } else {
            None
        };
        if (batch_mask & 0x20) != 0 {
            trigger_citlali_itzpapa_on_damaged(reg, state, opp);
        }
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
    if sdef.official_id == 13062 {
        // Klee JumpyDumpty (13062): 3 Pyro, attach ExplosiveSpark01 (113062, usage 2) if PoundingSurprise else ExplosiveSpark (113061, usage 1)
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
        let p = &mut state.players[who as usize];
        let act_i = p.active_idx as usize;
        if p.characters[act_i].is_alive() {
            let has_ps = (p.characters[act_i].special_energy & 1) != 0;
            let want_id = if has_ps { 113062 } else { 113061 };
            let conflict_id = if has_ps { 113061 } else { 113062 };
            p.characters[act_i]
                .statuses
                .retain(|st| reg.statuses[st.def_idx as usize].official_id != conflict_id);
            if let Some(es_idx) = reg.find_status_idx(want_id) {
                add_char_status(reg, p, act_i, es_idx);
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

pub(super) fn fire_before_technique_hooks(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    caller_idx: usize,
) {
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

pub(super) fn execute_technique_skill(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    ends_turn: &mut bool,
) {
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
            DEFERRED_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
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
            let outer_done = DEFERRED_DEPTH.with(|d| {
                let nd = d.get().saturating_sub(1);
                d.set(nd);
                nd == 0
            });
            if outer_done
                && (state.players[opp as usize].listen_mask & event_mask::HAS_DARK_SHADOW) != 0
            {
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
