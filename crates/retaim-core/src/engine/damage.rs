// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Batched damage pipeline, elemental reactions, increase/reduce damage hooks, and barriers.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_damage(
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
pub(super) fn apply_damage_batched(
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
        recompute_listen_mask(reg, &mut state.players[defender as usize]);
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
            let deferred = if DEFERRED_DEPTH.with(|d| d.get() > 0) {
                DEFERRED_SEEDS.with(|c| {
                    let mut b = c.get();
                    if (b.len as usize) < b.entries.len() {
                        b.entries[b.len as usize] = (defender, target_idx as u8);
                        b.len += 1;
                        c.set(b);
                        DEFERRED_NONEMPTY.with(|f| f.set(true));
                        true
                    } else {
                        false
                    }
                })
            } else {
                false
            };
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
    // (Citlali `Itzpapa` 111143 `on damaged` runs after `onReaction` below, matching TS EventBatch order.)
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
                            // Official `skill_resolver.ts:161-182`: initiative skill `gainEnergy` runs
                            // BEFORE `resolveEvents` (`onReaction`), so if the active caster is about to
                            // hit `max_energy` from this skill, `myFirstEnergyNotFull` skips them.
                            let skill_grants_energy =
                                matches!(skill_type, SkillType::Normal | SkillType::Elemental)
                                    && reg.characters[att.characters[act_i].def_idx as usize]
                                        .official_id
                                        != 1106;
                            for off in 0..MAX_CHARS {
                                let ci = (act_i + off) % MAX_CHARS;
                                let ally = &mut att.characters[ci];
                                let pending_e = u8::from(ci == act_i && skill_grants_energy);
                                if ally.is_alive()
                                    && ally.energy.saturating_add(pending_e) < ally.max_energy
                                {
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
    if matches!(dmg_type, DamageType::Hydro | DamageType::Electro) && attacker != defender {
        let att = &mut state.players[attacker as usize];
        if let Some(oc) = att.characters.iter().position(|ch| {
            ch.is_alive()
                && reg.characters[ch.def_idx as usize].official_id == 1416
                && ch.elem_skill_used_round == 0
        }) && let Some(ns_idx) = reg.find_status_idx(114163)
        {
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
    // Citlali `Itzpapa` (111143) `on damaged` (runs after `onReaction`, matching TS EventBatch order):
    // consume 1 Nightsoul from Citlali & create OpalShield (111142).
    // If caller set bit `0x80` (same-batch `#pendingEvents` such as StarfallShower's discard must
    // resolve before `safeDamageEvents` per `event_batch.ts:222-226`), defer via bit `0x20`.
    if (state.players[defender as usize].special_flags & special_flag::HAS_CITLALI_ITZPAPA) != 0 {
        if (*batch_damaged_mask & 0x80) != 0 {
            *batch_damaged_mask |= 0x20;
        } else {
            trigger_citlali_itzpapa_on_damaged(reg, state, defender);
        }
    }
    // Settle DarkShadow (122043) `on damaged` if not inside a nested damage batch
    if (state.players[defender as usize].listen_mask & event_mask::HAS_DARK_SHADOW) != 0
        && DEFERRED_DEPTH.with(|d| d.get() == 0)
    {
        settle_dark_shadow_barrier(reg, state, defender);
    }
}

pub(super) fn trigger_citlali_itzpapa_on_damaged(
    reg: &Registry,
    state: &mut GameState,
    defender: u8,
) {
    if (state.players[defender as usize].special_flags & special_flag::HAS_CITLALI_ITZPAPA) == 0 {
        return;
    }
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

pub(super) fn fire_post_reaction_passives(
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
    // Kinich GrappleLink (117091): `on damaged { when: hasReaction(Burning) && !target.isMine(); listenTo all }`
    // -> gain 1 Nightsoul; if Nightsoul == 2 && !GrapplePrepare (117094), attach GrapplePrepare & consume 2 Nightsoul.
    if r == Reaction::Burning {
        let kinich_p = defender ^ 1;
        for c in 0..MAX_CHARS {
            if !state.players[kinich_p as usize].characters[c].is_alive() {
                continue;
            }
            let has_link = state.players[kinich_p as usize].characters[c]
                .statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 117091);
            if !has_link {
                continue;
            }
            let mut ns_val = 0i8;
            if let Some(st) = state.players[kinich_p as usize].characters[c]
                .statuses
                .iter_mut()
                .find(|st| reg.statuses[st.def_idx as usize].is_nightsoul)
            {
                st.counter = (st.counter + 1).min(2);
                ns_val = st.counter;
            }
            let has_prep = state.players[kinich_p as usize].characters[c]
                .statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 117094);
            if ns_val == 2 && !has_prep {
                if let Some(gp_idx) = reg.find_status_idx(117094) {
                    add_char_status(reg, &mut state.players[kinich_p as usize], c, gp_idx);
                }
                consume_nightsoul_with_hooks(reg, state, kinich_p, c, 2);
            }
        }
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
                && (ch.elem_skill_used_round >> 4) < 3
            {
                ch.elem_skill_used_round = ch.elem_skill_used_round.wrapping_add(0x10);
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
    {
        let att = &mut state.players[attacker as usize];
        if att
            .characters
            .iter()
            .any(|ch| ch.is_alive() && reg.characters[ch.def_idx as usize].official_id == 1608)
            && let Some(cs_idx) = reg.find_card_idx(116081)
        {
            for _ in 0..3 {
                if att.pile.len() < MAX_PILE {
                    att.pile.push(PileCard::generated(cs_idx));
                }
            }
        }
    }
    if (state.players[attacker as usize].special_flags & special_flag::HAS_CITLALI_ITZPAPA) != 0 {
        trigger_citlali_nightsoul_gain(reg, state, attacker);
    }
    // Emilie LumidouceCaseLevel1 (117101) `on dealDamage` when Burning reaction occurs:
    // transform in-place into LumidouceCaseLevel2 (117102).
    if r == Reaction::Burning && !state.players[attacker as usize].summons.is_empty() {
        let att = &mut state.players[attacker as usize];
        if att
            .summons
            .iter()
            .any(|sm| reg.summons[sm.def_idx as usize].official_id == 117101)
            && let Some(l2_idx) = reg.find_summon_idx(117102)
        {
            for sm in att.summons.iter_mut() {
                if reg.summons[sm.def_idx as usize].official_id == 117101 {
                    sm.def_idx = l2_idx;
                }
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
    if r == Reaction::Overloaded && attacker != defender {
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
            let in_skill = DEFERRED_DEPTH.with(|d| d.get() > 0);
            if in_skill {
                state.skip_next_turn_mask |= 1u8 << (2 + attacker);
            } else if att.hands.len() < MAX_HANDS
                && let Some(ob_idx) = reg.find_card_idx(113131)
            {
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

#[inline]
pub(super) fn trigger_on_damaged_or_healed_equip(
    reg: &Registry,
    p: &mut PlayerState,
    target_idx: usize,
) {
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
pub(super) fn fire_reaction_blessing_supports(reg: &Registry, p: &mut PlayerState, r: Reaction) {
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

pub(super) fn apply_increase_damage_hooks(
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
        // Nymph's Dream (312043): +1 skill dmg while AdventureCompleted (171) is in combat_statuses
        if a_idx != INVALID_DEF
            && reg.cards[a_idx as usize].official_id == 312043
            && p.combat_statuses
                .iter()
                .any(|st| reg.statuses[st.def_idx as usize].official_id == 171)
        {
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
            if reg.statuses[st.def_idx as usize].official_id == 114072
                && skill_type == SkillType::Burst
                && reg.characters[p.characters[active_idx].def_idx as usize].official_id == 1407
            {
                // Raiden Shogun ChakraDesiderataStatus (114072): SecretArtMusouShinsetsu consumes all chakra (+1/stack, +2/stack with 214071)
                let stacks = st.counter.max(0);
                if stacks > 0 {
                    let has_wu = p.characters[active_idx].talent_idx != INVALID_DEF
                        && reg.cards[p.characters[active_idx].talent_idx as usize].official_id
                            == 214071;
                    dmg += stacks * if has_wu { 2 } else { 1 };
                    p.characters[active_idx]
                        .statuses
                        .get_mut(i)
                        .unwrap()
                        .counter = 0;
                }
                i += 1;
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
                            // Illuga ElkWithFangedAntlers (216121): every 2 NightingalesSong (116122) usages consumed -> create Aedon (116121)
                            if st_oid == 116122 {
                                let mut create_aedon = false;
                                for ch in &mut p.characters {
                                    if ch.is_alive()
                                        && ch.talent_idx != INVALID_DEF
                                        && reg.cards[ch.talent_idx as usize].official_id == 216121
                                    {
                                        ch.talent_round_used =
                                            ch.talent_round_used.saturating_add(1);
                                        if ch.talent_round_used >= 2 {
                                            ch.talent_round_used -= 2;
                                            create_aedon = true;
                                        }
                                        break;
                                    }
                                }
                                if create_aedon
                                    && p.hands.len() < MAX_HANDS
                                    && let Some(aedon_idx) = reg.find_card_idx(116121)
                                {
                                    // Illuga passive (16124): 1/round non-initial-pile card with cost > 0 gets -1 cost
                                    let mut delta = 0i8;
                                    for ch in &mut p.characters {
                                        if ch.is_alive()
                                            && reg.characters[ch.def_idx as usize].official_id
                                                == 1612
                                            && (ch.elem_skill_used_round & 0x0F) == 0
                                        {
                                            ch.elem_skill_used_round |= 1;
                                            delta = -1;
                                            break;
                                        }
                                    }
                                    p.hands.push(HandCard {
                                        def_idx: aedon_idx,
                                        cost_delta: delta,
                                        conductive: NOT_IN_INITIAL_PILE_BIT,
                                    });
                                }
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

pub(super) fn apply_reduce_damage_hooks(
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

pub(super) fn trigger_windcutter_vanguard(reg: &Registry, state: &mut GameState, who: u8) {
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

#[cold]
#[inline(never)]
pub(super) fn settle_dark_shadow_barrier(reg: &Registry, state: &mut GameState, defender: u8) {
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
