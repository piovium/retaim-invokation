// SPDX-License-Identifier: AGPL-3.0-or-later
//! Public evidence for variables omitted from EntityState. Protocol adaptation
//! only: no changes to the rules registry, policy inputs or determinization.
use crate::pb::{self, exposed_mutation::Mutation as M};
use retaim_core::{
    REGISTRY_V2 as REG,
    v2::{
        game::GameV2,
        generated::meta::*,
        primitives::is_core_char_var_id,
        types::{DamageKind as D, PlungingKind, ReactionKind, tag_bit},
    },
};
use std::collections::{HashMap, HashSet, VecDeque};

mod metadata;
use metadata::*;

#[derive(Default, Clone, Debug)]
pub(crate) struct Counters {
    values: HashMap<(i32, u8), i32>,
    explicit: HashSet<(i32, u8)>,
    costs: HashMap<i32, CostHistory>,
    frames: Vec<Frame>,
    plays: VecDeque<(i32, i32)>,
    discards: VecDeque<(usize, Option<i32>)>,
    cast: Option<Cast>,
}

#[derive(Default, Clone, Debug)]
struct Frame {
    name: String,
    played: Option<(i32, i32)>,
    cost: Option<(usize, Option<i32>)>,
    normal: HashSet<i32>,
}

#[derive(Clone, Copy, Debug)]
struct Cast {
    id: i32,
    skill: i32,
    normal: bool,
    charged: bool,
    plunging: bool,
}

#[derive(Default, Clone, Debug)]
struct CostHistory {
    index: usize,
    maximum: i32,
    count: i32,
    incomplete: bool,
}

fn absorbed(before: &[i32], after: &[i32]) -> Option<Vec<i32>> {
    if before.len() <= after.len()
        || before.len() - after.len() > 2
        || before.iter().any(|d| !(1..=8).contains(d))
    {
        return None;
    }
    let mut old = before.to_vec();
    for d in after {
        let i = old.iter().position(|v| v == d)?;
        old.remove(i);
    }
    Some(old)
}

impl Counters {
    fn forget(&mut self, id: i32) {
        self.values.retain(|&(uid, _), _| uid != id);
        self.explicit.retain(|&(uid, _)| uid != id);
        self.costs.remove(&id);
    }

    fn consume(&mut self, e: &pb::EntityState, vid: u8) {
        let Some(idx) = REG.find_entity(e.definition_id as u32) else {
            return;
        };
        let def = &REG.entities[idx as usize];
        if def.visible_var == vid {
            return;
        }
        if let Some(vc) = def.var_configs.iter().find(|v| v.var_id == vid) {
            let n = self.values.entry((e.id, vid)).or_insert(vc.initial);
            *n = n.saturating_sub(1).max(0);
        }
    }

    fn discard(&mut self, id: i32, cost: Option<i32>) {
        let history = self.costs.entry(id).or_default();
        let position = history.index % 3;
        history.index += 1;
        if position < 2 {
            let key = (id, [VAR_CARD0COST, VAR_CARD1COST][position]);
            if let Some(v) = cost {
                self.values.insert(key, v);
            } else {
                self.values.remove(&key);
            }
        }
        if let Some(v) = cost {
            if v > history.maximum {
                history.maximum = v;
                history.count = 1;
            } else if v == history.maximum {
                history.count += 1;
            }
        } else {
            history.incomplete = true;
        }
        for (vid, v) in [
            (VAR_TOTALMAXCOST, history.maximum),
            (VAR_TOTALMAXCOSTCOUNT, history.count),
        ] {
            if history.incomplete {
                self.values.remove(&(id, vid));
            } else {
                self.values.insert((id, vid), v);
            }
        }
    }

    pub(crate) fn observe(
        &mut self,
        previous: Option<&pb::State>,
        n: &pb::Notification,
        me: usize,
        plunging: [PlungingKind; 2],
    ) {
        let Some(st) = previous.or(n.state.as_ref()) else {
            return;
        };
        let mut dice = st
            .player
            .get(me)
            .map(|p| p.dice.as_slice())
            .unwrap_or_default();
        let mut absorbed_dice = None;
        let mut discarded = [Vec::new(), Vec::new()];
        let mut draws = [false; 2];
        let mut generated = [false; 2];
        let mut swirl = None;
        let mut paid = [None; 2];
        for m in n.mutation.iter().filter_map(|m| m.mutation.as_ref()) {
            match m {
                M::ModifyEntityVar(v) => {
                    if let Some(k) = REG.find_var_id(&v.variable_name)
                        && per_round(k)
                    {
                        self.explicit.insert((v.entity_id, k));
                    }
                }
                M::ResetVariables(r) => {
                    self.explicit.retain(|&(id, _)| id != r.entity_id);
                    self.values
                        .retain(|&(id, var), _| id != r.entity_id || !per_round(var));
                }
                M::ResetDice(d) => {
                    let who = d.who as usize;
                    if who < 2 && d.reason == pb::ResetDiceReason::Generate as i32 {
                        generated[who] = true;
                    }
                    if d.reason == pb::ResetDiceReason::Consume as i32
                        && let Some(p) = st.player.get(who)
                        && who < 2
                    {
                        paid[who] = Some(p.dice.len().is_multiple_of(2));
                    }
                    if who == me {
                        if d.reason == pb::ResetDiceReason::Absorb as i32 {
                            absorbed_dice = absorbed(dice, &d.dice);
                        }
                        dice = &d.dice;
                    }
                }
                M::HandleEvent(h) if !h.is_close => {
                    let mut frame = Frame {
                        name: h.event_name.clone(),
                        ..Default::default()
                    };
                    match h.event_name.as_str() {
                        "onPlayCard" => frame.played = self.plays.pop_front(),
                        "onBeforePlayCard" => self.plays.clear(),
                        "onBeforeAction" => {
                            self.cast = None;
                            self.discards.clear();
                        }
                        "onDispose" => {
                            frame.cost = self.discards.pop_front();
                        }
                        _ => {}
                    }
                    self.frames.push(frame);
                }
                M::HandleEvent(h) => {
                    if self.frames.pop().is_none_or(|f| f.name != h.event_name) {
                        self.frames.clear();
                    }
                    if h.event_name == "onRoundEnd" {
                        self.round_end(st);
                    }
                }
                M::StepRound(_) => {
                    self.plays.clear();
                    self.cast = None;
                    self.discards.clear();
                    self.values.retain(|&(_, var), _| !per_round(var));
                    self.explicit.clear();
                }
                M::RemoveEntity(r) => {
                    if let Some(e) = &r.entity {
                        self.forget(e.id);
                        if r.r#where != pb::EntityArea::Hand as i32 {
                            continue;
                        }
                        if matches!(
                            r.reason(),
                            pb::RemoveEntityReason::EventCardPlayed
                                | pb::RemoveEntityReason::EventCardPlayNoEffect
                        ) {
                            self.plays.push_back((r.who, e.definition_id));
                        }
                        if matches!(
                            r.reason(),
                            pb::RemoveEntityReason::ElementalTuning
                                | pb::RemoveEntityReason::Discarded
                        ) && let Some(cards) = discarded.get_mut(r.who as usize)
                        {
                            if r.reason() == pb::RemoveEntityReason::Discarded {
                                cards.push(e.definition_id);
                            }
                            // Never infer an opponent's tuned card from a stale ID.
                            let hidden = r.reason == pb::RemoveEntityReason::ElementalTuning as i32
                                && r.who as usize != me;
                            let cost = (!hidden && e.definition_id > 0)
                                .then(|| REG.find_entity(e.definition_id as u32))
                                .flatten()
                                .and_then(|idx| REG.skill(REG.entities[idx as usize].play_skill))
                                .and_then(|s| s.init_cfg)
                                .map(|ic| i32::from(ic.required_cost.dice_total()));
                            self.discards.push_back((r.who as usize, cost));
                            if let Some(p) = st.player.get(r.who as usize) {
                                for ch in &p.character {
                                    if ch.definition_id == 1607 && !ch.defeated {
                                        *self
                                            .values
                                            .entry((ch.id, VAR_DISCARDORTUNECARDCOUNT))
                                            .or_default() += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                M::MoveEntity(m) => {
                    if let Some(e) = &m.entity {
                        if m.reason() == pb::MoveEntityReason::Draw
                            && let Some(draw) = draws.get_mut(m.to_who as usize)
                        {
                            *draw = true;
                        }
                        if m.from_where == pb::EntityArea::Hand as i32
                            && matches!(
                                m.reason(),
                                pb::MoveEntityReason::Equip | pb::MoveEntityReason::CreateSupport
                            )
                        {
                            self.plays.push_back((m.from_who, e.definition_id));
                        }
                        if matches!(
                            m.reason(),
                            pb::MoveEntityReason::Unequip | pb::MoveEntityReason::Unsupport
                        ) {
                            self.forget(e.id);
                        }
                    }
                }
                M::CreateEntity(c) => {
                    if let Some(e) = &c.entity {
                        if e.definition_id == SWIRL_STATUS {
                            swirl = Some((c.master_character_id, e.id));
                        }
                        if e.definition_id == PLAYED_REFERENCE
                            && let Some((owner, card)) =
                                self.frames.iter().rev().find_map(|f| f.played)
                            && owner == c.who
                            && card > 0
                        {
                            self.values.insert((e.id, VAR_CARDDEFID), card);
                        }
                        if e.definition_id == HIDDEN_DURATION {
                            self.values.remove(&(e.id, VAR_DURATION));
                        }
                    }
                }
                M::TransformDefinition(t) => self.forget(t.entity_id),
                M::SwitchActive(sw) => {
                    if let Some(p) = st.player.get(sw.who as usize) {
                        for ch in &p.character {
                            if ch.definition_id == 1414
                                && !ch.defeated
                                && ch.entity.iter().any(|e| e.definition_id == 114141)
                            {
                                *self.values.entry((ch.id, VAR_SWITCHCOUNT)).or_default() += 1;
                            }
                        }
                    }
                }
                M::SkillUsed(s) => {
                    let who = s.who as usize;
                    if who >= 2
                        || s.caller_id == 0
                        || s.skill_type == pb::SkillType::TriggeredFromItsAttachment as i32
                    {
                        continue;
                    }
                    let trigger = s.triggered_on.as_deref().unwrap_or("initiative");
                    match (s.caller_definition_id, s.skill_definition_id, trigger) {
                        (1111, 11116, "onDamageOrHeal") => {
                            *self
                                .values
                                .entry((s.caller_id, VAR_DAMAGEORHEALCOUNT))
                                .or_default() += 1
                        }
                        (1111, 11116, "onRoundEnd") => {
                            self.values.remove(&(s.caller_id, VAR_DAMAGEORHEALCOUNT));
                        }
                        (1116 | 6605, 11162, _) => {
                            self.values.insert((s.caller_id, VAR_CANE), 0);
                        }
                        (1116 | 6605, 11164, "onRoundEnd") => {
                            self.values.remove(&(s.caller_id, VAR_CANE));
                        }
                        (1607, 16075, "onRoundEnd") => {
                            self.values
                                .remove(&(s.caller_id, VAR_DISCARDORTUNECARDCOUNT));
                        }
                        _ => {}
                    }
                    if trigger == "initiative" && (2..=5).contains(&s.skill_type) {
                        let normal = s.skill_type == pb::SkillType::Normal as i32;
                        self.cast = Some(Cast {
                            id: s.caller_id,
                            skill: s.skill_definition_id,
                            normal,
                            charged: normal
                                && paid[who].unwrap_or_else(|| {
                                    st.player
                                        .get(who)
                                        .is_some_and(|p| p.dice.len().is_multiple_of(2))
                                }),
                            plunging: normal && plunging[who] == PlungingKind::Eligible,
                        });
                    }
                    if s.caller_definition_id == DOMAIN && trigger == "onDispose" {
                        let cost = self
                            .frames
                            .last_mut()
                            .and_then(|f| f.cost.take())
                            .filter(|(w, _)| *w == who)
                            .and_then(|(_, v)| v);
                        self.discard(s.caller_id, cost);
                    }
                    if s.caller_definition_id == STORED_DICE && trigger == "onEndPhase" && who == me
                    {
                        // A later empty or single-die absorption overwrites both slots.
                        for (index, key) in [VAR_D1, VAR_D2].into_iter().enumerate() {
                            self.values.remove(&(s.caller_id, key));
                            if let Some(&value) =
                                absorbed_dice.as_ref().and_then(|ds| ds.get(index))
                            {
                                self.values.insert((s.caller_id, key), value);
                            }
                        }
                    }
                    if s.caller_definition_id == DISCARD_SLOTS && trigger == "onEnter" {
                        for (key, &card) in [VAR_CARD0ID, VAR_CARD1ID, VAR_CARD2ID]
                            .into_iter()
                            .zip(&discarded[who])
                        {
                            if card > 0 {
                                self.values.insert((s.caller_id, key), card);
                            }
                        }
                    }
                    if s.caller_definition_id == DUAL_OUTPUT && trigger == "onUseSkill" {
                        for (key, seen) in [
                            (VAR_USAGEPERROUND, draws[who]),
                            (VAR_USAGEPERROUND1, generated[who]),
                        ] {
                            if seen {
                                self.values.insert((s.caller_id, key), 0);
                            }
                        }
                    }
                    if let Some((key, amount)) = skill_update(s, trigger) {
                        let value = self.values.entry((s.caller_id, key)).or_default();
                        *value = if key == VAR_CARDPLAYED {
                            amount.unwrap_or(0)
                        } else if let Some(delta) = amount {
                            value.saturating_add(delta)
                        } else {
                            0
                        };
                    }
                    if s.caller_definition_id == NORMAL_PAIR && trigger == "onUseSkill" {
                        // Both subskills share a wire ID. Toggle once per frame.
                        if let Some(frame) = self.frames.last_mut()
                            && frame.name == "onUseSkill"
                            && frame.normal.insert(s.caller_id)
                        {
                            let count = self
                                .values
                                .entry((s.caller_id, VAR_NORMALATTACKCOUNT))
                                .or_default();
                            *count = 1 - *count;
                        }
                    }
                    absorbed_dice = None;
                    draws = [false; 2];
                    generated = [false; 2];
                    discarded.iter_mut().for_each(Vec::clear);
                }
                M::Damage(d) if d.damage_type != pb::DamageType::Heal as i32 => {
                    if let Some((Some(host), id)) = swirl
                        && host == d.source_id
                        && d.damage_type == D::Anemo as i32
                    {
                        let elem = ReactionKind::from_u16(d.reaction_type as u16)
                            .and_then(ReactionKind::swirled_element)
                            .unwrap_or(D::Anemo);
                        self.values.insert((id, VAR_SWIRLED), elem as i32);
                        swirl = None;
                    }
                    self.damage(st, d);
                }
                _ => {}
            }
        }
    }

    fn round_end(&mut self, st: &pb::State) {
        self.explicit.clear();
        self.values.retain(|&(_, k), _| {
            !matches!(
                k,
                VAR_USAGEPERROUND
                    | VAR_USAGEPERROUND1
                    | VAR_USAGEPERROUND2
                    | VAR_DECREASEDAMAGEFROMSUMMON
            )
        });
        for e in st
            .player
            .iter()
            .flat_map(|p| &p.character)
            .filter(|c| !c.defeated)
            .flat_map(|c| &c.entity)
        {
            if e.definition_id == HIDDEN_DURATION {
                self.consume(e, VAR_DURATION);
            }
        }
    }

    fn damage(&mut self, st: &pb::State, d: &pb::DamageEm) {
        let source = st.player.iter().position(|p| {
            p.character.iter().any(|c| c.id == d.source_id)
                || p.summon
                    .iter()
                    .chain(&p.combat_status)
                    .chain(&p.support)
                    .chain(p.character.iter().flat_map(|c| &c.entity))
                    .any(|e| e.id == d.source_id)
        });
        let cast = self.cast.filter(|s| s.id == d.source_id);
        let target = st
            .player
            .iter()
            .flat_map(|p| &p.character)
            .find(|c| c.id == d.target_id);
        for (who, p) in st.player.iter().enumerate() {
            let own = source == Some(who);
            for (master, e) in p
                .character
                .iter()
                .flat_map(|c| c.entity.iter().map(move |e| (Some(c), e)))
                .chain(
                    p.summon
                        .iter()
                        .chain(&p.combat_status)
                        .chain(&p.support)
                        .map(|e| (None, e)),
                )
            {
                if e.definition_id == PEARL
                    && master.is_some_and(|c| c.id == d.target_id)
                    && summon(d.source_definition_id)
                {
                    let cap = if master
                        .unwrap()
                        .entity
                        .iter()
                        .any(|v| v.definition_id == PEARL_TALENT)
                    {
                        2
                    } else {
                        1
                    };
                    let cnt = self
                        .values
                        .entry((e.id, VAR_DECREASEDAMAGEFROMSUMMON))
                        .or_default();
                    *cnt = (*cnt + 1).min(cap);
                }
                if let Some(key) = inline_counter(e, p, master, target, d, own, cast) {
                    self.consume(e, key);
                }
            }
        }
    }

    pub(crate) fn project(
        &self,
        game: &mut GameV2,
        state: &pb::State,
        tracked: impl Fn(i32, u8) -> bool,
    ) -> bool {
        let mut changed = false;
        for (p, wire) in game.state.players.iter_mut().zip(&state.player) {
            macro_rules! zone {
                ($objects:expr,$public:expr) => {{
                    if $objects.len() != $public.len() {
                        return false;
                    }
                    for (entity, e) in $objects.as_mut_slice().iter_mut().zip(&$public) {
                        let def = &REG.entities[entity.def_idx as usize];
                        if def.official_id != e.definition_id as u32 {
                            return false;
                        }
                        for (vc, value) in def.var_configs.iter().zip(&mut entity.vars) {
                            if vc.var_id == def.visible_var
                                || self.explicit.contains(&(e.id, vc.var_id))
                                || (!per_round(vc.var_id) && tracked(e.id, vc.var_id))
                                || (vc.var_id == VAR_FEROCITY
                                    && e.description_dictionary
                                        .contains_key("[GCG_TOKEN_HINT_TEXT]"))
                                || e.variable_name.as_deref()
                                    == Some(REG.var_names[vc.var_id as usize])
                            {
                                continue;
                            }
                            if let Some(&v) = self.values.get(&(e.id, vc.var_id)) {
                                if per_round(vc.var_id)
                                    && (!e.has_usage_per_round
                                        || (v == 0
                                            && def
                                                .var_configs
                                                .iter()
                                                .filter(|v| per_round(v.var_id))
                                                .count()
                                                == 1))
                                {
                                    continue;
                                }
                                let next = v.clamp(vc.lower, vc.upper);
                                changed |= *value != next;
                                *value = next;
                            }
                        }
                    }
                }};
            }
            for (c, w) in p.characters.iter_mut().zip(&wire.character) {
                let Some(def) = REG.characters.get(c.def_idx as usize) else {
                    return false;
                };
                if def.official_id != w.definition_id as u32 {
                    return false;
                }
                for (vc, value) in def
                    .var_configs
                    .iter()
                    .filter(|v| !is_core_char_var_id(v.var_id))
                    .zip(&mut c.extra_vars)
                {
                    if tracked(w.id, vc.var_id) {
                        continue;
                    }
                    if let Some(v) = self.values.get(&(w.id, vc.var_id)) {
                        let next = (*v).clamp(vc.lower, vc.upper);
                        changed |= *value != next;
                        *value = next;
                    }
                    if let Some(armor) = revival_armor(def.official_id, vc.var_id)
                        && !w.defeated
                    {
                        let next = i32::from(!w.entity.iter().any(|e| e.definition_id == armor));
                        changed |= *value != next;
                        *value = next;
                    }
                }
                zone!(c.entities, w.entity);
            }
            zone!(p.combat_statuses, wire.combat_status);
            zone!(p.summons, wire.summon);
            zone!(p.supports, wire.support);
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn send(counters: &mut Counters, st: &pb::State, events: Vec<M>) {
        let n = pb::Notification {
            state: None,
            mutation: events
                .into_iter()
                .map(|m| pb::ExposedMutation { mutation: Some(m) })
                .collect(),
        };
        counters.observe(Some(st), &n, 0, [PlungingKind::None; 2]);
    }

    fn skill(id: i32, definition: i32, who: i32, trigger: &str) -> M {
        M::SkillUsed(pb::SkillUsedEm {
            caller_id: id,
            caller_definition_id: definition,
            skill_definition_id: definition,
            who,
            triggered_on: Some(trigger.into()),
            ..Default::default()
        })
    }

    #[test]
    fn absorption_is_local_and_replaces_both_slots() {
        let mut counters = Counters::default();
        let st = pb::State {
            player: vec![
                pb::PlayerState {
                    dice: vec![2, 2, 4],
                    ..Default::default()
                };
                2
            ],
            ..Default::default()
        };
        let absorb = |who, dice| {
            M::ResetDice(pb::ResetDiceEm {
                who,
                dice,
                reason: pb::ResetDiceReason::Absorb as i32,
                ..Default::default()
            })
        };
        send(
            &mut counters,
            &st,
            vec![absorb(0, vec![2]), skill(42, STORED_DICE, 0, "onEndPhase")],
        );
        assert_eq!(counters.values[&(42, VAR_D1)], 2);
        assert_eq!(counters.values[&(42, VAR_D2)], 4);
        send(
            &mut counters,
            &st,
            vec![
                absorb(0, vec![2, 2]),
                skill(42, STORED_DICE, 0, "onEndPhase"),
                absorb(1, vec![2]),
                skill(43, STORED_DICE, 1, "onEndPhase"),
            ],
        );
        assert_eq!(counters.values[&(42, VAR_D1)], 4);
        assert!(!counters.values.contains_key(&(42, VAR_D2)));
        assert!(!counters.values.contains_key(&(43, VAR_D1)));
    }

    #[test]
    fn unknown_cost_invalidates_maxima_but_not_future_slot_evidence() {
        let mut c = Counters::default();
        c.discard(100, Some(3));
        c.discard(100, Some(3));
        assert_eq!(c.values[&(100, VAR_TOTALMAXCOSTCOUNT)], 2);
        c.discard(100, None);
        c.discard(100, Some(2));
        assert_eq!(c.values[&(100, VAR_CARD0COST)], 2);
        assert_eq!(c.values[&(100, VAR_CARD1COST)], 3);
        assert!(!c.values.contains_key(&(100, VAR_TOTALMAXCOST)));
        assert!(!c.values.contains_key(&(100, VAR_TOTALMAXCOSTCOUNT)));
    }

    #[test]
    fn competing_shield_can_absorb_damage_before_a_summon() {
        let mut st = pb::State::default();
        st.player.push(pb::PlayerState {
            active_character_id: Some(7),
            character: vec![pb::CharacterState {
                id: 7,
                ..Default::default()
            }],
            combat_status: vec![pb::EntityState {
                id: 8,
                definition_id: 111,
                ..Default::default()
            }],
            summon: vec![pb::EntityState {
                id: 9,
                definition_id: 116051,
                ..Default::default()
            }],
            ..Default::default()
        });
        let mut c = Counters::default();
        let hit = pb::DamageEm {
            target_id: 7,
            damage_type: D::Anemo as i32,
            ..Default::default()
        };
        c.damage(&st, &hit);
        assert!(!c.values.contains_key(&(9, VAR_USAGE)));
        st.player[0].combat_status.clear();
        c.damage(&st, &hit);
        assert_eq!(c.values[&(9, VAR_USAGE)], 0);
    }

    #[test]
    fn reaction_damage_is_scoped_to_source_and_round() {
        let mut c = Counters::default();
        let mut st = pb::State::default();
        for id in [1, 2] {
            st.player.push(pb::PlayerState {
                character: vec![pb::CharacterState {
                    id,
                    ..Default::default()
                }],
                combat_status: vec![pb::EntityState {
                    id: 100 + id,
                    definition_id: 330016,
                    has_usage_per_round: true,
                    ..Default::default()
                }],
                ..Default::default()
            });
        }
        let hit = |reaction_type| {
            M::Damage(pb::DamageEm {
                source_id: 1,
                target_id: 2,
                damage_type: D::Pyro as i32,
                reaction_type,
                ..Default::default()
            })
        };
        send(&mut c, &st, vec![hit(0), hit(ReactionKind::Melt as i32)]);
        assert_eq!(c.values[&(101, VAR_USAGEPERROUND)], 2);
        assert!(!c.values.contains_key(&(102, VAR_USAGEPERROUND)));
        send(&mut c, &st, vec![M::StepRound(Default::default())]);
        assert!(!c.values.contains_key(&(101, VAR_USAGEPERROUND)));
    }

    #[test]
    fn evidence_catalog_matches_registry_and_stage_routes() {
        let catalog: serde_json::Value =
            serde_json::from_str(include_str!("../recovery-7.3.json")).unwrap();
        let mut ids = HashSet::new();
        for row in catalog["definitions"].as_array().unwrap() {
            let id = row["id"].as_u64().unwrap() as u32;
            assert!(ids.insert(id));
            if row["kind"] == "extension" {
                continue;
            }
            let configs = if let Some(i) = REG.find_char(id) {
                REG.characters[i as usize].var_configs
            } else {
                REG.entities[REG.find_entity(id).unwrap() as usize].var_configs
            };
            for vc in configs {
                let name = REG.var_names[vc.var_id as usize];
                let channel = row["variables"][name]
                    .as_str()
                    .unwrap_or_else(|| panic!("missing {id}.{name}"));
                if let Some(value) = channel.strip_prefix("exp_below:") {
                    let threshold = value.parse::<i32>().unwrap();
                    let def = &REG.entities[REG.find_entity(id).unwrap() as usize];
                    let slot = configs.iter().position(|v| v.var_id == vc.var_id).unwrap();
                    let mut vars = [1; 4];
                    let wire = pb::EntityState {
                        variable_name: Some("exp".into()),
                        variable_value: Some(threshold),
                        ..Default::default()
                    };
                    crate::entity_vars::reconcile_adventure_stages(
                        def,
                        &wire,
                        &[(vc.var_id, 1)],
                        &mut vars,
                    );
                    assert_eq!(vars[slot], 1);
                    crate::entity_vars::reconcile_adventure_stages(def, &wire, &[], &mut vars);
                    assert_eq!(vars[slot], 0);
                }
            }
        }
        for id in REG
            .entities
            .iter()
            .map(|e| e.official_id)
            .chain(REG.characters.iter().map(|c| c.official_id))
        {
            assert!(ids.contains(&id), "missing {id}");
        }
    }
}
