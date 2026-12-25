// SPDX-License-Identifier: AGPL-3.0-or-later
//! Live shadow recovery estimates from seat-visible notifications.
//!
//! Use one `ShadowSession` per seat and match. The explicit ledger handles wire
//! updates; hidden non-round usage requires agreement across matching subskills.
//! Chef Mao and Dunyarzad instead latch at `onPlayCard` close, per instance.
//! Returning a support clears tracked variables. Adventure stages use public
//! `exp` only at Action boundaries. Card-specific variables are resolved by name.
//!
//! `shadow_counters` uses the viewer's dice, public events and the pre-notification
//! board. It does not infer tuned card identities, hidden costs or character extra
//! variables. Estimates may be incomplete, especially for simultaneous effects,
//! missing history or secondary hits. For skill-only damage the main hit is the
//! wire evidence that excludes reaction splash. Other damage hooks may count
//! reactions. On rules updates, review `src/shadow_counters/metadata.rs` as well
//! as card/skill ID sites in `src/entity_vars.rs`, `src/session.rs` and
//! `src/shadow_counters.rs`.
//!
//! `prepare_decision` projects estimates onto a copy across RPC requests
//! (preserving mask agreement, or pre-project shadow mask for `SelectCard`/`SelectOption`).
//! Search re-encodes the shadow at the root and leaves, independently of the
//! already encoded `DecisionView` observation. Preserve public per-round availability
//! across all slots and discard the candidate on zone or action-mask mismatch.
//! Mask agreement alone does not establish the correctness of hidden counters.
use crate::pb::{self, exposed_mutation::Mutation as M};
use retaim_core::{
    REGISTRY_V2 as REG,
    v2::{
        defs::EntityDefV2,
        game::GameV2,
        generated::meta::{VAR_USAGE, VAR_USAGEPERROUND, VAR_USAGEPERROUND1, VAR_USAGEPERROUND2},
        types::{DamageKind as D, PlungingKind, ReactionKind, TriggerOn, tag_bit},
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
    let mut freq = [0i32; 9];
    for &d in before {
        freq[d as usize] += 1;
    }
    let mut old = before.to_vec();
    for d in after {
        let i = old.iter().position(|v| v == d)?;
        old.remove(i);
    }
    // Upstream `absorbDice("seq", count)` (`skill_context.ts:1262-1269`, `dice.ts:30-32`):
    // non-Omni before Omni, higher frequency in `before` first, then `diceIndex` (Anemo = Omni + 1).
    let omni = pb::DiceType::Omni as i32;
    let anemo = pb::DiceType::Anemo as i32;
    old.sort_by_key(|&d| {
        (
            i32::from(d == omni),
            -freq[d as usize],
            if d == anemo { omni + 1 } else { d },
        )
    });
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

    fn remaining(&self, e: &pb::EntityState, var: u8) -> i32 {
        if let Some(&v) = self.values.get(&(e.id, var)) {
            return v;
        }
        REG.find_entity(e.definition_id as u32)
            .and_then(|idx| {
                REG.entities[idx as usize]
                    .var_configs
                    .iter()
                    .find(|v| v.var_id == var)
            })
            .map_or(0, |vc| vc.initial)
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
        let mut gen_dice: [bool; 2] = [false; 2];
        let mut energy_losses: HashMap<i32, usize> = HashMap::new();
        let mut created_scorpion: HashMap<i32, usize> = HashMap::new();
        let mut scorpion_gains: [usize; 2] = [0; 2];
        let mut damaged_targets: HashMap<i32, usize> = HashMap::new();
        let mut created_fuufuu: Vec<(usize, i32, Option<i32>)> = Vec::new();
        let mut sayu_dash_casts: Vec<(usize, i32)> = Vec::new();
        let mut sayu_main_old_aura: HashMap<i32, i32> = HashMap::new();
        let mut echoes_triggers: HashMap<(usize, i32), usize> = HashMap::new();
        let mut stored = None;
        let mut discarded: [Vec<(usize, i32)>; 2] = Default::default();
        let mut narwhal_cards: [Vec<i32>; 2] = Default::default();
        let mut narwhal_end_phase_cleared: Vec<i32> = Vec::new();
        let mut tamoto_usage_inc: Vec<i32> = Vec::new();
        let mut has_summon_usage_card = false;
        let mut removed = Vec::new();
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
                    if v.variable_name == "energy"
                        && v.direction == pb::ModifyDirection::Decrease as i32
                        && v.variable_value < v.old_value
                    {
                        *energy_losses.entry(v.entity_id).or_default() += 1;
                    }
                    if v.entity_definition_id == SCORPION_BLESSING
                        && v.variable_name == "blessing"
                        && v.direction == pb::ModifyDirection::Increase as i32
                        && let Some(w) = created_scorpion.get(&v.entity_id).copied().or_else(|| {
                            st.player
                                .iter()
                                .enumerate()
                                .find(|(_, p)| {
                                    p.combat_status.iter().any(|cs| cs.id == v.entity_id)
                                })
                                .or_else(|| {
                                    n.state.as_ref().and_then(|ns| {
                                        ns.player.iter().enumerate().find(|(_, p)| {
                                            p.combat_status.iter().any(|cs| cs.id == v.entity_id)
                                        })
                                    })
                                })
                                .map(|(w, _)| w)
                        })
                        && w < 2
                    {
                        scorpion_gains[w] += 1;
                    }
                    // Chiori re-summoning Tamoto refreshes usagePerRound in place
                    // and emits a visible `usage` Increase (vs Decrease on endPhase).
                    // Defer until post-batch so Quick Knit (332012) / Friendly Companion (116146)
                    // do not falsely reset it.
                    if v.entity_definition_id == 116095
                        && v.variable_name == "usage"
                        && v.direction == pb::ModifyDirection::Increase as i32
                    {
                        tamoto_usage_inc.push(v.entity_id);
                    }
                    // Splendor of Tranquil Waters (311508): consuming 12 lake marks
                    // the per-round damage/heal bonus spent (`VAR_USAGEPERROUND1`).
                    if v.entity_definition_id == 311508
                        && v.variable_name == "lake"
                        && v.direction == pb::ModifyDirection::Decrease as i32
                    {
                        self.values.insert((v.entity_id, VAR_USAGEPERROUND1), 0);
                    }
                }
                M::ResetVariables(r) => {
                    self.explicit.retain(|&(id, _)| id != r.entity_id);
                    self.values
                        .retain(|&(id, k), _| id != r.entity_id || !per_round(k));
                }
                M::ResetDice(d) => {
                    let w = d.who as usize;
                    if w < 2 {
                        if d.reason() == pb::ResetDiceReason::Generate {
                            gen_dice[w] = true;
                        }
                        if w == me {
                            if d.reason() == pb::ResetDiceReason::Absorb {
                                stored = absorbed(dice, &d.dice);
                            }
                            dice = &d.dice;
                        }
                    }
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
                        let w = c.who as usize;
                        if w < 2 {
                            if e.definition_id == SCORPION_BLESSING {
                                created_scorpion.insert(e.id, w);
                                scorpion_gains[w] += 1;
                            } else if e.definition_id == FUUFUU_WINDWHEEL {
                                created_fuufuu.push((w, e.id, c.master_character_id));
                            }
                        }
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
                        if r.reason() == pb::RemoveEntityReason::EventCardPlayed
                            && matches!(e.definition_id, QUICK_KNIT | FRIENDLY_COMPANION)
                        {
                            has_summon_usage_card = true;
                        }
                        if r.r#where == pb::EntityArea::Hand as i32
                            && matches!(
                                r.reason(),
                                pb::RemoveEntityReason::Discarded
                                    | pb::RemoveEntityReason::ElementalTuning
                            )
                            && e.definition_id != 0
                            && let Some(cards) = narwhal_cards.get_mut(r.who as usize)
                        {
                            // Base printed dice cost; RemoveEntity does not carry hand attachments
                            // like CostIncrease (201) on wire.
                            let cost = REG
                                .find_entity(e.definition_id as u32)
                                .and_then(|di| REG.skill(REG.entities[di as usize].play_skill))
                                .and_then(|sk| sk.init_cfg)
                                .map_or(0, |ic| i32::from(ic.required_cost.dice_total()));
                            cards.push(cost);
                        }
                        self.forget(e.id);
                        removed.push(e.id);
                        // Talent/equipment overrides emit RemoveEntity(EquipOverridden) with the
                        // hand card's ID (no target character ID). Only clear when unambiguous (exactly 1 match).
                        if r.reason() == pb::RemoveEntityReason::EquipOverridden
                            && let Some(p) = st.player.get(r.who as usize)
                        {
                            let mut matches = p
                                .character
                                .iter()
                                .flat_map(|c| &c.entity)
                                .filter(|eq| eq.definition_id == e.definition_id);
                            if let Some(eq) = matches.next()
                                && matches.next().is_none()
                            {
                                self.forget(eq.id);
                                removed.push(eq.id);
                            }
                        }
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
                    if s.caller_definition_id == ECHOES_OF_AN_OFFERING
                        && s.triggered_on.as_deref() == Some("onUseSkill")
                    {
                        *echoes_triggers.entry((who, s.caller_id)).or_default() += 1;
                    }
                    if s.skill_definition_id == SAYU_DASH {
                        sayu_dash_casts.push((who, s.caller_id));
                    }
                    cast = Cast::new(s, p, charged[who], plunging[who]);
                    if matches!(s.caller_definition_id, QUICK_KNIT | FRIENDLY_COMPANION)
                        || matches!(s.skill_definition_id, QUICK_KNIT | FRIENDLY_COMPANION)
                    {
                        has_summon_usage_card = true;
                    }
                    match (s.caller_definition_id, s.triggered_on.as_deref()) {
                        (DEEP_DEVOURERS_DOMAIN, Some("onEndPhase")) => {
                            // Defer clear until post-batch because upstream emits stateMutations
                            // (RemoveEntity Discarded) BEFORE exposedMutations (SkillUsed onEndPhase).
                            narwhal_end_phase_cleared.push(s.caller_id);
                        }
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
                    if s.skill_definition_id == 11072 {
                        for e in p.combat_status.iter().filter(|e| e.definition_id == 111072) {
                            self.set(e.id, "noUsageEffect", None);
                        }
                    }
                    if s.skill_definition_id == 12073 {
                        for e in p.combat_status.iter().filter(|e| e.definition_id == 112073) {
                            self.values.remove(&(e.id, VAR_USAGEPERROUND));
                            self.explicit.remove(&(e.id, VAR_USAGEPERROUND));
                            self.values.remove(&(e.id, VAR_USAGEPERROUND1));
                            self.explicit.remove(&(e.id, VAR_USAGEPERROUND1));
                        }
                    }
                    if s.skill_definition_id == 12042 {
                        for e in p
                            .character
                            .iter()
                            .filter(|c| c.id == s.caller_id)
                            .flat_map(|c| &c.entity)
                            .filter(|e| e.definition_id == 112042)
                        {
                            self.values.remove(&(e.id, VAR_USAGEPERROUND));
                            self.explicit.remove(&(e.id, VAR_USAGEPERROUND));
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
                    *damaged_targets.entry(d.target_id).or_default() += 1;
                    if d.is_skill_main_damage && d.damage_type() == pb::DamageType::Anemo {
                        sayu_main_old_aura.entry(d.source_id).or_insert(d.old_aura);
                    }
                    self.damage(st, d, cast.filter(|s| s.id == d.source_id));
                }
                _ => {}
            }
        }
        // Post-batch reconciliations (run before final `removed` cleanup so removed IDs
        // are still forgotten cleanly).
        if !has_summon_usage_card {
            for tid in tamoto_usage_inc {
                self.values.remove(&(tid, VAR_USAGEPERROUND));
                self.explicit.remove(&(tid, VAR_USAGEPERROUND));
            }
        }
        for (w, cards_w) in narwhal_cards.iter().enumerate() {
            if cards_w.is_empty() {
                continue;
            }
            // Only process against pre-state `st`: if `122041` was created mid-batch and only
            // exists in `n.state`, `n.state`'s `cardCount` is already post-discard.
            let Some(domain) = st.player.get(w).and_then(|p| {
                p.combat_status
                    .iter()
                    .find(|e| e.definition_id == DEEP_DEVOURERS_DOMAIN)
            }) else {
                continue;
            };
            let Some(v_count) = REG.find_var_id("cardCount") else {
                continue;
            };
            let Some(v_c0) = REG.find_var_id("card0Cost") else {
                continue;
            };
            let Some(v_c1) = REG.find_var_id("card1Cost") else {
                continue;
            };
            let Some(v_max) = REG.find_var_id("totalMaxCost") else {
                continue;
            };
            let Some(v_max_cnt) = REG.find_var_id("totalMaxCostCount") else {
                continue;
            };
            let Some(v_extra) = REG.find_var_id("extraMaxHealth") else {
                continue;
            };
            // Prefer authoritative wire-visible `cardCount` from pre-state `st` so hidden
            // opponent tunes (`definition_id == 0`) never permanently desync `cardCount mod 3`.
            let mut card_count = if domain.variable_name.as_deref() == Some("cardCount") {
                domain.variable_value.unwrap_or(0)
            } else {
                self.values.get(&(domain.id, v_count)).copied().unwrap_or(0)
            };
            let mut c0 = self.values.get(&(domain.id, v_c0)).copied().unwrap_or(0);
            let mut c1 = self.values.get(&(domain.id, v_c1)).copied().unwrap_or(0);
            let mut max_cost = self.values.get(&(domain.id, v_max)).copied().unwrap_or(0);
            let mut max_cnt = self
                .values
                .get(&(domain.id, v_max_cnt))
                .copied()
                .unwrap_or(0);
            let mut extra_hp = self.values.get(&(domain.id, v_extra)).copied().unwrap_or(0);
            for &cost in cards_w {
                card_count += 1;
                match card_count {
                    1 => c0 = cost,
                    2 => c1 = cost,
                    3 => {
                        let mut distinct = 1;
                        if c1 != c0 {
                            distinct += 1;
                        }
                        if cost != c0 && cost != c1 {
                            distinct += 1;
                        }
                        extra_hp += 4 - distinct;
                        card_count = 0;
                    }
                    _ => {}
                }
                if cost == max_cost {
                    max_cnt += 1;
                } else if cost > max_cost {
                    max_cost = cost;
                    max_cnt = 1;
                }
            }
            self.values.insert((domain.id, v_count), card_count);
            self.values.insert((domain.id, v_c0), c0);
            self.values.insert((domain.id, v_c1), c1);
            self.values.insert((domain.id, v_max), max_cost);
            self.values.insert((domain.id, v_max_cnt), max_cnt);
            self.values.insert((domain.id, v_extra), extra_hp);
        }
        // Apply deferred `122041` `onEndPhase` clears AFTER same-batch `narwhal_cards`.
        for domain_id in narwhal_end_phase_cleared {
            self.set(domain_id, "extraMaxHealth", Some(0));
        }
        for (w, p) in st.player.iter().enumerate().take(2) {
            if scorpion_gains[w] > 0 {
                let mut rem_gains = scorpion_gains[w];
                for c in &p.character {
                    if rem_gains == 0 {
                        break;
                    }
                    if let Some(e) = c
                        .entity
                        .iter()
                        .find(|e| e.definition_id == PYRO_SCORPION && e.has_usage_per_round)
                    {
                        let hits = damaged_targets.get(&c.id).copied().unwrap_or(0);
                        let eloss = energy_losses.get(&c.id).copied().unwrap_or(0);
                        let rem_upr = self.remaining(e, VAR_USAGEPERROUND).max(0) as usize;
                        let fires = hits.min(eloss).min(rem_gains).min(rem_upr);
                        for _ in 0..fires {
                            self.consume(e, VAR_USAGEPERROUND);
                        }
                        rem_gains -= fires;
                    }
                }
            }
        }
        for (w, caller_id) in sayu_dash_casts {
            let aura = sayu_main_old_aura
                .get(&caller_id)
                .copied()
                .or_else(|| {
                    st.player.get(w ^ 1).and_then(|opp| {
                        opp.active_character_id.and_then(|aid| {
                            opp.character.iter().find(|c| c.id == aid).map(|c| c.aura)
                        })
                    })
                })
                .unwrap_or(0);
            let swirled = aura_to_sayu_swirled(aura);
            let target_id = created_fuufuu
                .iter()
                .find(|&&(cw, _, master)| cw == w && master == Some(caller_id))
                .or_else(|| created_fuufuu.iter().find(|&&(cw, _, _)| cw == w))
                .map(|&(_, id, _)| id)
                .or_else(|| {
                    n.state
                        .as_ref()
                        .or(Some(st))
                        .and_then(|s| s.player.get(w))
                        .and_then(|p| p.character.iter().find(|c| c.id == caller_id))
                        .and_then(|c| {
                            c.entity
                                .iter()
                                .find(|e| e.definition_id == FUUFUU_WINDWHEEL)
                                .map(|e| e.id)
                        })
                });
            if let Some(fid) = target_id {
                self.set(fid, "swirled", Some(swirled));
            }
        }
        for ((w, eid), count) in echoes_triggers {
            let Some(p) = st.player.get(w) else {
                continue;
            };
            let Some(e) = p
                .character
                .iter()
                .flat_map(|c| &c.entity)
                .find(|e| e.id == eid && e.definition_id == ECHOES_OF_AN_OFFERING)
            else {
                continue;
            };
            if !e.has_usage_per_round {
                continue;
            }
            if count >= 2 {
                self.consume(e, VAR_USAGEPERROUND);
                self.consume(e, VAR_USAGEPERROUND1);
            } else if gen_dice[w] {
                self.consume(e, VAR_USAGEPERROUND1);
            } else {
                self.consume(e, VAR_USAGEPERROUND);
            }
        }
        // State mutations (RemoveEntity) precede exposed mutations (SkillUsed/Damage)
        // in the same notification; forget removed IDs again so pre-notification scans
        // cannot re-insert zombie entries.
        for id in removed {
            self.forget(id);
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
                    && (d.value > 0
                        || !c
                            .entity
                            .iter()
                            .take_while(|other| other.id != e.id)
                            .any(|other| {
                                REG.find_entity(other.definition_id as u32)
                                    .is_some_and(|i| {
                                        REG.entities[i as usize].tags
                                            & (tag_bit::BARRIER | tag_bit::SHIELD)
                                            != 0
                                    })
                            }))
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
