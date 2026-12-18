// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Action-phase step dispatcher (DeclareEnd, Tuning, Switch, PlayCard, UseSkill, SwitchHands).

use super::*;

pub(super) fn execute_action_phase_step(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    action: Action,
) {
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
                                    if cdef.official_id == 213061 {
                                        // Klee PoundingSurprise (213061) coexists with Hexenzirkel SparkborneMagic (213062);
                                        // track PoundingSurprise in `special_energy` bit 0 (unused by Klee) without overwriting 213062.
                                        ch.special_energy |= 1;
                                        let has_sparkborne = ch.talent_idx != INVALID_DEF
                                            && reg.cards[ch.talent_idx as usize].official_id
                                                == 213062;
                                        if !has_sparkborne {
                                            ch.talent_idx = hc.def_idx;
                                            ch.talent_round_used = 0;
                                        }
                                    } else {
                                        ch.talent_idx = hc.def_idx;
                                        ch.talent_round_used = 0;
                                    }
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
                            // Klee SparkborneMagic (213062): attach ExplosiveSpark (113061, or 113062 if PoundingSurprise)
                            if cdef.official_id == 213062 {
                                let p = &mut state.players[who as usize];
                                let has_ps = (p.characters[c_idx].special_energy & 1) != 0;
                                let want_id = if has_ps { 113062 } else { 113061 };
                                let conflict_id = if has_ps { 113061 } else { 113062 };
                                p.characters[c_idx].statuses.retain(|st| {
                                    reg.statuses[st.def_idx as usize].official_id != conflict_id
                                });
                                if let Some(es_idx) = reg.find_status_idx(want_id) {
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
                                        p.pile.push(PileCard::generated(sh_idx));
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
                            } else if cdef.official_id == 333013 {
                                // Fish and Chips (333013): combat food — attach FishAndChipsActive (303311) to & satiate all alive non-satiated allies
                                if let Some(fc_idx) = reg.find_status_idx(303311) {
                                    let p = &mut state.players[who as usize];
                                    for c in 0..MAX_CHARS {
                                        if p.characters[c].is_alive() && !p.characters[c].satiated {
                                            if reg.characters[p.characters[c].def_idx as usize]
                                                .official_id
                                                != 2704
                                            {
                                                p.characters[c].satiated = true;
                                            }
                                            add_char_status(reg, p, c, fc_idx);
                                        }
                                    }
                                }
                            } else if cdef.official_id == 111154 {
                                // Escoffier WaveKissedSands (111154): combat food — attach WavekissedSandsInEffect (111157) to & satiate all alive allies
                                if let Some(ws_idx) = reg.find_status_idx(111157) {
                                    let p = &mut state.players[who as usize];
                                    for c in 0..MAX_CHARS {
                                        if p.characters[c].is_alive() {
                                            if reg.characters[p.characters[c].def_idx as usize]
                                                .official_id
                                                != 2704
                                            {
                                                p.characters[c].satiated = true;
                                            }
                                            add_char_status(reg, p, c, ws_idx);
                                        }
                                    }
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
                                    p.pile.push(PileCard::generated(beb_idx));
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
                                            && let Some(pos) = p.pile.iter().rposition(|pc| {
                                                reg.cards[pc.def_idx() as usize].is_food
                                            })
                                        {
                                            let fpc = p.pile.remove(pos);
                                            p.hands.push(HandCard {
                                                def_idx: fpc.def_idx(),
                                                cost_delta: 0,
                                                conductive: if fpc.not_initial() {
                                                    NOT_IN_INITIAL_PILE_BIT
                                                } else {
                                                    0
                                                },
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
                                    && let Some(pos) = p.pile.iter().rposition(|pc| {
                                        let cd = &reg.cards[pc.def_idx() as usize];
                                        cd.kind == CardKind::Support && cd.official_id / 1000 == 322
                                    })
                                {
                                    let cpc = p.pile.remove(pos);
                                    p.hands.push(HandCard {
                                        def_idx: cpc.def_idx(),
                                        cost_delta: 0,
                                        conductive: if cpc.not_initial() {
                                            NOT_IN_INITIAL_PILE_BIT
                                        } else {
                                            0
                                        },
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
                        let low = (act.elem_skill_used_round & 0x0F).saturating_add(1).min(15);
                        act.elem_skill_used_round = (act.elem_skill_used_round & 0xF0) | low;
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
                        p.pile.push(PileCard::new(def_idx, ni));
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
