// SPDX-License-Identifier: AGPL-3.0-or-later
//! Estimates from seat-visible notifications, separate from the explicit ledger.
use crate::pb::{self, exposed_mutation::Mutation as M};
use retaim_core::{
    REGISTRY_V2 as REG,
    v2::{
        defs::EntityDefV2,
        game::GameV2,
        generated::meta::{VAR_USAGE, VAR_USAGEPERROUND, VAR_USAGEPERROUND1, VAR_USAGEPERROUND2},
        types::{DamageKind as D, PlungingKind, ReactionKind, tag_bit},
    },
};
use std::collections::{HashMap, HashSet};

mod metadata;
use metadata::*;

#[cfg(test)]
mod tests;

#[derive(Default, Clone, Debug)]
pub(crate) struct Counters {
    values: HashMap<(i32, u8), i32>,
    // The ledger also contains synthetic round-reset defaults. Distinguish
    // those from actual per-round wire updates, which always take precedence.
    explicit: HashSet<(i32, u8)>,
}

#[derive(Clone, Copy)]
struct Cast {
    id: i32,
    skill: i32,
    normal: bool,
    charged: bool,
    plunging: bool,
}

impl Cast {
    fn new(
        s: &pb::SkillUsedEm,
        p: &pb::PlayerState,
        charged: bool,
        plunging: PlungingKind,
    ) -> Option<Self> {
        if !matches!(
            s.skill_type(),
            pb::SkillType::Normal | pb::SkillType::Elemental | pb::SkillType::Burst
        ) || !matches!(s.triggered_on.as_deref(), None | Some("initiative"))
        {
            return None;
        }
        let ch = p.character.iter().find(|c| c.id == s.caller_id)?;
        let cfg = REG
            .skill(REG.find_skill(s.skill_definition_id as u32, 0)?)?
            .init_cfg?;
        let normal = s.skill_type() == pb::SkillType::Normal;
        let as_plunging = ch.entity.iter().any(|e| {
            REG.find_entity(e.definition_id as u32)
                .is_some_and(|i| REG.entities[i as usize].tags & tag_bit::NORMAL_AS_PLUNGING != 0)
        });
        Some(Self {
            id: s.caller_id,
            skill: s.skill_definition_id,
            normal,
            charged: cfg.always_charged || (normal && charged),
            plunging: cfg.always_plunging
                || (normal && (as_plunging || plunging == PlungingKind::Eligible)),
        })
    }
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
    pub(crate) fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn forget(&mut self, id: i32) {
        self.values.retain(|&(uid, _), _| uid != id);
        self.explicit.retain(|&(uid, _)| uid != id);
    }

    fn set(&mut self, id: i32, name: &str, value: Option<i32>) {
        if let Some(var) = REG.find_var_id(name) {
            if let Some(v) = value {
                self.values.insert((id, var), v);
            } else {
                self.values.remove(&(id, var));
            }
        }
    }

    pub(crate) fn played_card(&mut self, id: i32, card: Option<i32>) {
        self.set(id, "cardDefId", card);
    }

    pub(crate) fn normal_pair(&mut self, id: i32) {
        if let Some(var) = REG.find_var_id("normalAttackCount") {
            let v = self.values.entry((id, var)).or_default();
            *v = 1 - *v;
        }
    }

    fn consume(&mut self, e: &pb::EntityState, var: u8) {
        let Some(idx) = REG.find_entity(e.definition_id as u32) else {
            return;
        };
        let def = &REG.entities[idx as usize];
        if def.visible_var != var
            && let Some(vc) = def.var_configs.iter().find(|v| v.var_id == var)
        {
            let n = self.values.entry((e.id, var)).or_insert(vc.initial);
            *n = n.saturating_sub(1).max(0);
        }
    }

    fn reset_round(&mut self) {
        let quill = REG.find_var_id("noUsageEffect");
        let pearl = REG.find_var_id("decreaseDamageFromSummon");
        self.explicit.clear();
        self.values
            .retain(|&(_, k), _| !per_round(k) && Some(k) != quill && Some(k) != pearl);
    }

    pub(crate) fn observe(
        &mut self,
        previous: Option<&pb::State>,
        n: &pb::Notification,
        me: usize,
        plunging: [PlungingKind; 2],
        charged: [bool; 2],
    ) {
        let Some(st) = previous.or(n.state.as_ref()) else {
            return;
        };
        let mut dice = previous
            .and_then(|s| s.player.get(me))
            .map_or(&[][..], |p| p.dice.as_slice());
        let mut stored = None;
        let mut discarded: [Vec<(usize, i32)>; 2] = Default::default();
        // SkillUsed and its damage are flushed together. A later triggered
        // hit (even by the same character) must not inherit this cast.
        let mut cast = None;
        for m in n.mutation.iter().filter_map(|em| em.mutation.as_ref()) {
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
                        .retain(|&(id, k), _| id != r.entity_id || !per_round(k));
                }
                M::ResetDice(d) if d.who as usize == me => {
                    if d.reason() == pb::ResetDiceReason::Absorb {
                        stored = absorbed(dice, &d.dice);
                    }
                    dice = &d.dice;
                }
                M::StepRound(_) => {
                    cast = None;
                    self.reset_round();
                }
                M::HandleEvent(h) => {
                    cast = None;
                    if h.is_close && h.event_name == "onRoundEnd" {
                        self.reset_round();
                    }
                }
                M::TransformDefinition(t) => self.forget(t.entity_id),
                M::CreateEntity(c) => {
                    if let Some(e) = &c.entity {
                        self.forget(e.id);
                    }
                }
                M::MoveEntity(m)
                    if matches!(
                        m.reason(),
                        pb::MoveEntityReason::Unequip | pb::MoveEntityReason::Unsupport
                    ) =>
                {
                    if let Some(e) = &m.entity {
                        self.forget(e.id);
                    }
                }
                M::RemoveEntity(r) => {
                    if let Some(e) = &r.entity {
                        self.forget(e.id);
                        if r.reason() == pb::RemoveEntityReason::Discarded
                            && r.r#where == pb::EntityArea::Hand as i32
                            && let Some(cards) = discarded.get_mut(r.who as usize)
                        {
                            let position = previous
                                .and_then(|s| s.player.get(r.who as usize))
                                .and_then(|p| p.hand_card.iter().position(|c| c.id == e.id));
                            cards.push((position.unwrap_or(usize::MAX), e.definition_id));
                        }
                    }
                }
                M::SkillUsed(s) => {
                    let who = s.who as usize;
                    cast = None;
                    if who >= 2 || s.caller_id == 0 {
                        continue;
                    }
                    let Some(p) = st.player.get(who) else {
                        continue;
                    };
                    cast = Cast::new(s, p, charged[who], plunging[who]);
                    match (s.caller_definition_id, s.triggered_on.as_deref()) {
                        (STORED_DICE, Some("onEndPhase")) if who == me => {
                            for (i, key) in ["d1", "d2"].into_iter().enumerate() {
                                self.set(
                                    s.caller_id,
                                    key,
                                    stored.as_ref().and_then(|ds| ds.get(i)).copied(),
                                );
                            }
                        }
                        (DISCARD_SLOTS, Some("onEnter")) => {
                            let cards = &mut discarded[who];
                            cards.sort_unstable_by_key(|&(i, _)| std::cmp::Reverse(i));
                            if cards.iter().all(|&(i, _)| i != usize::MAX) {
                                for (key, &(_, card)) in ["card0Id", "card1Id", "card2Id"]
                                    .into_iter()
                                    .zip(cards.iter())
                                {
                                    self.set(s.caller_id, key, (card > 0).then_some(card));
                                }
                            }
                        }
                        // Citlali's duration listener fires once per round. Use
                        // the caller, not every status in the previous snapshot.
                        (HIDDEN_DURATION, Some("onRoundEnd")) => {
                            if let Some(e) = p
                                .character
                                .iter()
                                .filter(|c| !c.defeated)
                                .flat_map(|c| &c.entity)
                                .find(|e| e.id == s.caller_id && e.definition_id == HIDDEN_DURATION)
                                && let Some(var) = REG.find_var_id("duration")
                            {
                                self.consume(e, var);
                            }
                        }
                        _ => {}
                    }
                    // Re-applying the same definition may refresh it in place.
                    if s.skill_definition_id == 16052 {
                        for e in p.summon.iter().filter(|e| e.definition_id == 116051) {
                            self.values.remove(&(e.id, VAR_USAGE));
                        }
                    }
                    if s.skill_definition_id == 11142 {
                        for e in p
                            .character
                            .iter()
                            .filter(|c| c.id == s.caller_id)
                            .flat_map(|c| &c.entity)
                            .filter(|e| e.definition_id == HIDDEN_DURATION)
                        {
                            self.set(e.id, "duration", None);
                        }
                    }
                    stored = None;
                    discarded.iter_mut().for_each(Vec::clear);
                }
                M::Damage(d)
                    if !matches!(
                        d.damage_type(),
                        pb::DamageType::Heal | pb::DamageType::Piercing
                    ) =>
                {
                    self.damage(st, d, cast.filter(|s| s.id == d.source_id));
                }
                _ => {}
            }
        }
    }

    fn damage(&mut self, st: &pb::State, d: &pb::DamageEm, cast: Option<Cast>) {
        let target = st
            .player
            .iter()
            .flat_map(|p| &p.character)
            .find(|c| c.id == d.target_id);
        for p in &st.player {
            let zone = || p.summon.iter().chain(&p.combat_status).chain(&p.support);
            let own = p.character.iter().any(|c| c.id == d.source_id)
                || zone()
                    .chain(p.character.iter().flat_map(|c| &c.entity))
                    .any(|e| e.id == d.source_id);
            for (master, e) in p
                .character
                .iter()
                .flat_map(|c| c.entity.iter().map(move |e| (Some(c), e)))
                .chain(zone().map(|e| (None, e)))
            {
                if e.definition_id == PEARL
                    && let Some(c) = master
                    && c.id == d.target_id
                    && summon(d.source_definition_id)
                    && let Some(var) = REG.find_var_id("decreaseDamageFromSummon")
                {
                    let cap = if c.entity.iter().any(|v| v.definition_id == PEARL_TALENT) {
                        2
                    } else {
                        1
                    };
                    let count = self.values.entry((e.id, var)).or_default();
                    *count = (*count + 1).min(cap);
                }
                if let Some(key) = inline_counter(e, p, master, target, d, own, cast) {
                    self.consume(e, key);
                }
            }
        }
    }

    fn project_entity<const N: usize>(
        &self,
        def: &EntityDefV2,
        e: &pb::EntityState,
        vars: &mut [i32; N],
        tracked: &impl Fn(i32, u8) -> bool,
    ) -> bool {
        let before = *vars;
        for (vc, v) in def.var_configs.iter().zip(vars.iter_mut()) {
            let k = vc.var_id;
            if k == def.visible_var
                || e.variable_name.as_deref() == Some(REG.var_names[k as usize])
                || self.explicit.contains(&(e.id, k))
                || (tracked(e.id, k) && (!per_round(k) || *v != vc.initial))
            {
                continue;
            }
            if let Some(&value) = self.values.get(&(e.id, k)) {
                *v = value.clamp(vc.lower, vc.upper);
            }
        }
        // has_usage_per_round is an OR over *all* slots. Reject the entire
        // estimate rather than guessing which slot is still available.
        if before != *vars
            && def
                .var_configs
                .iter()
                .zip(vars.iter())
                .any(|(vc, v)| per_round(vc.var_id) && *v > 0)
                != e.has_usage_per_round
        {
            *vars = before;
        }
        before != *vars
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
                        changed |= self.project_entity(def, e, &mut entity.vars, &tracked);
                    }
                }};
            }
            for (c, w) in p.characters.iter_mut().zip(&wire.character) {
                if REG
                    .characters
                    .get(c.def_idx as usize)
                    .map(|d| d.official_id)
                    != Some(w.definition_id as u32)
                {
                    return false;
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
