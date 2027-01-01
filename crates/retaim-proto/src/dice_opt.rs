// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Exact wire-protocol payment optimizer matching upstream `genius-invokation`
// `checkDice` (`packages/utils/src/dice.ts`) and `ElementalTuning` constraints
// (`packages/core/src/game/game.ts`).

use retaim_core::REGISTRY_V2;
use retaim_core::action::{
    IDX_DECLARE_END, IDX_PLAY_BASE, IDX_SKILL_BASE, IDX_TECHNIQUE, IDX_TUNE_BASE,
    PLAY_TARGETS_PER_CARD,
};
use retaim_core::v2::types::{DiceKind, ExactCost, INVALID_SKILL, TriggerOn, tag_bit};

use crate::pb;

/// Basic elements (`Cryo=1..=Dendro=7`) plus `Omni=8`.
const NUM_DICE_COLORS: usize = 8;
const OMNI_DICE: i32 = pb::DiceType::Omni as i32;
const OMNI_IDX: usize = (OMNI_DICE - 1) as usize;
const MAX_PAYMENT_CANDIDATES: usize = 64;

/// Primary utility weights for distinct remaining affordable non-tuning actions.
const WEIGHT_USE_SKILL: i64 = 100;
const WEIGHT_PLAY_CARD: i64 = 60;
const WEIGHT_SWITCH_ACTIVE: i64 = 20;
/// Secondary PV follow-up bonus when SO-ISMCTS's principal variation predicts our next action.
const WEIGHT_PV_FOLLOWUP: i64 = 40;

/// Secondary tie-breaker utility weights on remaining dice counts.
const BONUS_OMNI_DIE: i64 = 10;
const BONUS_ACTIVE_ELEM_DIE: i64 = 4;
const BONUS_STANDBY_ELEM_DIE: i64 = 2;
const BONUS_COLOR_PAIR: i64 = 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ParsedCost {
    has_aligned: bool,
    aligned_count: i32,
    exact: [u16; 7],
    void_count: u16,
    invalid: bool,
}

impl ParsedCost {
    fn total_dice(self) -> u32 {
        let exact_sum: u32 = self.exact.iter().map(|&c| u32::from(c)).sum();
        let aligned = if self.has_aligned {
            self.aligned_count.max(0) as u32
        } else {
            0
        };
        exact_sum
            .saturating_add(aligned)
            .saturating_add(u32::from(self.void_count))
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct PlayerElemInfo {
    /// Active character basic element index `0..7` (for `DiceType 1..=7`), if known.
    active_idx: Option<usize>,
    /// Bitmask of distinct alive standby character basic elements (`1 << idx`, excluding `active_idx`).
    standby_mask: u8,
}

#[inline]
fn dice_to_color_idx(dice: i32) -> Option<usize> {
    if (1..=8).contains(&dice) {
        Some((dice - 1) as usize)
    } else {
        None
    }
}

fn parse_cost(required_cost: &[pb::DiceRequirement]) -> ParsedCost {
    let mut parsed = ParsedCost::default();
    for req in required_cost {
        if req.count < 0 {
            parsed.invalid = true;
            return parsed;
        }
        match req.r#type {
            0 => parsed.void_count = parsed.void_count.saturating_add(req.count as u16),
            1..=7 => {
                let idx = (req.r#type - 1) as usize;
                parsed.exact[idx] = parsed.exact[idx].saturating_add(req.count as u16);
            }
            8 if req.count > 0 => {
                parsed.has_aligned = true;
                parsed.aligned_count = parsed.aligned_count.saturating_add(req.count);
            }
            _ => {}
        }
    }
    parsed
}

fn dice_to_counts_usize(dice: &[i32]) -> Option<[usize; NUM_DICE_COLORS]> {
    let mut counts = [0usize; NUM_DICE_COLORS];
    for &d in dice {
        let idx = dice_to_color_idx(d)?;
        counts[idx] += 1;
    }
    Some(counts)
}

fn dice_to_counts_avail_usize(dice: &[i32]) -> [usize; NUM_DICE_COLORS] {
    let mut counts = [0usize; NUM_DICE_COLORS];
    for &d in dice {
        if let Some(idx) = dice_to_color_idx(d) {
            counts[idx] += 1;
        }
    }
    counts
}

fn dice_to_counts_u8(dice: &[i32]) -> Option<[u8; NUM_DICE_COLORS]> {
    let mut counts = [0u8; NUM_DICE_COLORS];
    for &d in dice {
        let idx = dice_to_color_idx(d)?;
        counts[idx] = counts[idx].checked_add(1)?;
    }
    Some(counts)
}

fn counts_to_dice_vec(counts: &[u8; NUM_DICE_COLORS]) -> Vec<i32> {
    let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
    let mut out = Vec::with_capacity(total);
    for (idx, &cnt) in counts.iter().enumerate() {
        let die = (idx + 1) as i32;
        out.resize(out.len() + usize::from(cnt), die);
    }
    out
}

fn check_dice_counts_usize(used: &[usize; NUM_DICE_COLORS], cost: &ParsedCost) -> bool {
    if cost.invalid {
        return false;
    }
    let total_used: usize = used.iter().sum();
    if cost.has_aligned {
        if cost.aligned_count < 0 {
            return false;
        }
        let req_count = cost.aligned_count as usize;
        if req_count != total_used {
            return false;
        }
        let distinct = used.iter().filter(|&&c| c > 0).count();
        let has_omni = used[OMNI_IDX] > 0;
        return (distinct == 0 && req_count == 0) || distinct == 1 || (distinct == 2 && has_omni);
    }

    let mut omni_left = used[OMNI_IDX];
    let mut remaining_total = 0usize;
    for (&u, &req_u16) in used[..7].iter().zip(cost.exact.iter()) {
        let req = usize::from(req_u16);
        if u >= req {
            remaining_total += u - req;
        } else {
            let need_omni = req - u;
            if omni_left < need_omni {
                return false;
            }
            omni_left -= need_omni;
        }
    }
    remaining_total += omni_left;
    remaining_total == usize::from(cost.void_count)
}

fn check_dice_counts_u8(
    used: &[u8; NUM_DICE_COLORS],
    cost: &ParsedCost,
    tuning_constraint: Option<(bool, i32)>,
) -> bool {
    if let Some((false, target_dice)) = tuning_constraint {
        if used[OMNI_IDX] > 0 {
            return false;
        }
        if let Some(target_idx) = dice_to_color_idx(target_dice)
            && used[target_idx] > 0
        {
            return false;
        }
    }
    let used_usize = used.map(usize::from);
    check_dice_counts_usize(&used_usize, cost)
}

/// Exact 1:1 replication of upstream `checkDice` (`packages/utils/src/dice.ts:158-200`)
/// plus `ElementalTuning` restrictions (`packages/core/src/game/game.ts:772-781`)
/// and strict sub-multiset validation against `available_dice`.
pub fn check_dice_wire(
    used_dice: &[i32],
    required_cost: &[pb::DiceRequirement],
    tuning_constraint: Option<(bool, i32)>,
    available_dice: &[i32],
) -> bool {
    let Some(used_counts) = dice_to_counts_usize(used_dice) else {
        return false;
    };
    let avail_counts = dice_to_counts_avail_usize(available_dice);
    for (u, a) in used_counts.iter().zip(avail_counts.iter()) {
        if u > a {
            return false;
        }
    }

    if let Some((false, target_dice)) = tuning_constraint
        && let Some(&first_die) = used_dice.first()
        && (first_die == OMNI_DICE || first_die == target_dice)
    {
        return false;
    }

    let cost = parse_cost(required_cost);
    check_dice_counts_usize(&used_counts, &cost)
}

fn can_afford_cost_counts(avail: &[u8; NUM_DICE_COLORS], cost: &ParsedCost) -> bool {
    if cost.invalid {
        return false;
    }
    let omni = usize::from(avail[OMNI_IDX]);
    if cost.has_aligned {
        if cost.aligned_count <= 0 {
            return true;
        }
        let need = cost.aligned_count as usize;
        if omni >= need {
            return true;
        }
        return avail[..7].iter().any(|&c| usize::from(c) + omni >= need);
    }

    let mut omni_left = omni;
    let mut total_avail = omni;
    let mut total_required = usize::from(cost.void_count);
    for (&c_u8, &req_u16) in avail[..7].iter().zip(cost.exact.iter()) {
        let c = usize::from(c_u8);
        let req = usize::from(req_u16);
        total_avail += c;
        total_required += req;
        if c < req {
            let short = req - c;
            if omni_left < short {
                return false;
            }
            omni_left -= short;
        }
    }
    total_avail >= total_required
}

fn player_elem_info_with_active(
    p_me: &pb::PlayerState,
    active_override: Option<i32>,
) -> PlayerElemInfo {
    let mut info = PlayerElemInfo::default();
    let mut alive_team_mask = 0u8;
    let effective_active_id = active_override
        .filter(|&cid| {
            p_me.character
                .iter()
                .take(3)
                .any(|c| c.id == cid && !c.defeated && c.health > 0)
        })
        .or(p_me.active_character_id);
    for ch in p_me.character.iter().take(3) {
        let Some(cidx) = REGISTRY_V2.find_char(ch.definition_id as u32) else {
            continue;
        };
        let elem = tag_bit::element_from_tags(REGISTRY_V2.characters[cidx as usize].tags);
        if elem.is_basic_elem() {
            let idx = (elem as u8 - 1) as usize;
            let bit = 1u8 << idx;
            if effective_active_id == Some(ch.id) {
                info.active_idx = Some(idx);
            }
            if !ch.defeated && ch.health > 0 {
                alive_team_mask |= bit;
            }
        }
    }
    let active_bit = info.active_idx.map_or(0u8, |idx| 1u8 << idx);
    info.standby_mask = alive_team_mask & !active_bit;
    info
}

/// Preferred consumption order: off-element first, alive standby next, active next, Omni last.
fn build_consumption_order(elem_info: PlayerElemInfo) -> [usize; NUM_DICE_COLORS] {
    let mut order = [0usize; NUM_DICE_COLORS];
    let mut len = 0usize;

    // 1. Off-element colors
    for idx in 0..7 {
        let is_active = elem_info.active_idx == Some(idx);
        let is_standby = (elem_info.standby_mask & (1u8 << idx)) != 0;
        if !is_active && !is_standby {
            order[len] = idx;
            len += 1;
        }
    }
    // 2. Alive standby character elements
    for idx in 0..7 {
        if (elem_info.standby_mask & (1u8 << idx)) != 0 {
            order[len] = idx;
            len += 1;
        }
    }
    // 3. Active character element
    if let Some(active_idx) = elem_info.active_idx {
        order[len] = active_idx;
        len += 1;
    }
    // 4. Omni last
    order[len] = OMNI_IDX;
    order
}

struct VoidBacktrackCtx<'a> {
    rem_avail: &'a [u8; NUM_DICE_COLORS],
    order: &'a [usize; NUM_DICE_COLORS],
    suffix_avail: [u16; NUM_DICE_COLORS + 1],
    cap: usize,
}

fn backtrack_void(
    ctx: &VoidBacktrackCtx<'_>,
    depth: usize,
    need_left: u16,
    cur: &mut [u8; NUM_DICE_COLORS],
    out: &mut Vec<[u8; NUM_DICE_COLORS]>,
) {
    if out.len() >= ctx.cap {
        return;
    }
    if need_left == 0 {
        if !out.contains(cur) {
            out.push(*cur);
        }
        return;
    }
    if depth >= NUM_DICE_COLORS || ctx.suffix_avail[depth] < need_left {
        return;
    }

    let c = ctx.order[depth];
    let max_take = u16::from(ctx.rem_avail[c]).min(need_left);
    let rem_after = ctx.suffix_avail[depth + 1];
    let min_take = need_left.saturating_sub(rem_after);

    let mut take = max_take;
    loop {
        let take_u8 = take as u8;
        cur[c] = cur[c].saturating_add(take_u8);
        backtrack_void(ctx, depth + 1, need_left - take, cur, out);
        cur[c] = cur[c].saturating_sub(take_u8);
        if out.len() >= ctx.cap || take == min_take {
            break;
        }
        take -= 1;
    }
}

fn enumerate_payment_candidates(
    avail: &[u8; NUM_DICE_COLORS],
    cost: &ParsedCost,
    tuning_constraint: Option<(bool, i32)>,
    auto_counts: [u8; NUM_DICE_COLORS],
    target_len: usize,
    order: &[usize; NUM_DICE_COLORS],
) -> Vec<[u8; NUM_DICE_COLORS]> {
    let mut out = Vec::with_capacity(MAX_PAYMENT_CANDIDATES);
    out.push(auto_counts);

    if let Some((allow_any, target_dice)) = tuning_constraint {
        if target_len != 1 {
            return out;
        }
        let forbid_idx = if allow_any {
            None
        } else {
            dice_to_color_idx(target_dice)
        };
        for &c in order {
            if out.len() >= MAX_PAYMENT_CANDIDATES {
                break;
            }
            if avail[c] == 0 {
                continue;
            }
            if !allow_any && (c == OMNI_IDX || forbid_idx == Some(c)) {
                continue;
            }
            let mut cand = [0u8; NUM_DICE_COLORS];
            cand[c] = 1;
            if check_dice_counts_u8(&cand, cost, tuning_constraint) && !out.contains(&cand) {
                out.push(cand);
            }
        }
        return out;
    }

    if cost.has_aligned {
        if cost.aligned_count <= 0 || cost.aligned_count as usize != target_len {
            return out;
        }
        let Ok(need) = u8::try_from(target_len) else {
            return out;
        };
        let omni_avail = avail[OMNI_IDX];

        // Try single-element + minimal-Omni mixtures in off-element-first order.
        for &c in order {
            if out.len() >= MAX_PAYMENT_CANDIDATES {
                break;
            }
            if c == OMNI_IDX {
                continue;
            }
            let max_e = avail[c].min(need);
            let min_e = need.saturating_sub(omni_avail);
            if min_e > max_e {
                continue;
            }
            let mut take_e = max_e;
            loop {
                let mut cand = [0u8; NUM_DICE_COLORS];
                cand[c] = take_e;
                cand[OMNI_IDX] = need - take_e;
                if !out.contains(&cand) {
                    out.push(cand);
                }
                if out.len() >= MAX_PAYMENT_CANDIDATES || take_e == min_e {
                    break;
                }
                take_e -= 1;
            }
        }

        // All-Omni payment as final option.
        if out.len() < MAX_PAYMENT_CANDIDATES && omni_avail >= need {
            let mut cand = [0u8; NUM_DICE_COLORS];
            cand[OMNI_IDX] = need;
            if !out.contains(&cand) {
                out.push(cand);
            }
        }
        return out;
    }

    // Exact elemental + void requirements.
    // Spend exact color before substituting Omni (Omni strictly dominates any single element).
    let mut base = [0u8; NUM_DICE_COLORS];
    let mut omni_needed = 0u16;
    let mut exact_total = 0u16;
    for (idx, &req) in cost.exact.iter().enumerate() {
        exact_total = exact_total.saturating_add(req);
        let take = u16::from(avail[idx]).min(req);
        base[idx] = take as u8;
        omni_needed = omni_needed.saturating_add(req - take);
    }
    if omni_needed > u16::from(avail[OMNI_IDX]) {
        return out;
    }
    base[OMNI_IDX] = omni_needed as u8;

    let expected_len = usize::from(exact_total) + usize::from(cost.void_count);
    if expected_len != target_len {
        return out;
    }

    if cost.void_count == 0 {
        if !out.contains(&base) {
            out.push(base);
        }
        return out;
    }

    let mut rem_avail = [0u8; NUM_DICE_COLORS];
    for (r, (&a, &b)) in rem_avail.iter_mut().zip(avail.iter().zip(base.iter())) {
        *r = a.saturating_sub(b);
    }
    let mut suffix_avail = [0u16; NUM_DICE_COLORS + 1];
    for depth in (0..NUM_DICE_COLORS).rev() {
        suffix_avail[depth] = suffix_avail[depth + 1] + u16::from(rem_avail[order[depth]]);
    }
    if suffix_avail[0] < cost.void_count {
        return out;
    }

    let ctx = VoidBacktrackCtx {
        rem_avail: &rem_avail,
        order,
        suffix_avail,
        cap: MAX_PAYMENT_CANDIDATES,
    };
    let mut cur = base;
    backtrack_void(&ctx, 0, cost.void_count, &mut cur, &mut out);
    out
}

fn action_dedup_key_and_weight(action: &pb::Action) -> Option<((u8, i32), i64)> {
    match action.action.as_ref()? {
        pb::action::Action::UseSkill(sk) => Some(((0, sk.skill_definition_id), WEIGHT_USE_SKILL)),
        pb::action::Action::PlayCard(pc) => Some(((1, pc.card_id), WEIGHT_PLAY_CARD)),
        pb::action::Action::SwitchActive(sw) => Some(((2, sw.character_id), WEIGHT_SWITCH_ACTIVE)),
        pb::action::Action::ElementalTuning(_) | pb::action::Action::DeclareEnd(_) => None,
    }
}

fn parsed_cost_from_exact(exact_cost: &ExactCost) -> ParsedCost {
    let mut parsed = ParsedCost {
        void_count: u16::from(exact_cost.counts[DiceKind::Void as usize]),
        ..ParsedCost::default()
    };
    for idx in 0..7 {
        parsed.exact[idx] = u16::from(exact_cost.counts[idx + 1]);
    }
    let aligned = exact_cost.counts[DiceKind::OmniOrAligned as usize];
    if aligned > 0 {
        parsed.has_aligned = true;
        parsed.aligned_count = i32::from(aligned);
    }
    parsed
}

#[cfg_attr(not(test), allow(dead_code))]
fn synthesize_target_char_skills(
    p_me: &pb::PlayerState,
    target_char_id: i32,
    seen_keys: &mut Vec<(u8, i32)>,
    others: &mut Vec<(ParsedCost, i64)>,
) {
    let _ = synthesize_target_char_skills_with_pv(p_me, target_char_id, None, seen_keys, others);
}

fn has_required_energy_and_legend(
    p_me: &pb::PlayerState,
    ch: &pb::CharacterState,
    special_energy_var: u8,
    required_cost: &ExactCost,
) -> bool {
    let req_energy = required_cost.counts[DiceKind::Energy as usize];
    if req_energy > 0 && special_energy_var == u8::MAX && ch.energy < i32::from(req_energy) {
        return false;
    }
    let req_special = required_cost.counts[DiceKind::SpecialEnergy as usize];
    // Upstream io.ts populates `pb::CharacterState.energy = ch.variables[specialEnergyName]`
    // and `max_energy = slotSize` (e.g. Skirk 1116: req_special=2, max_energy=7).
    if req_special > 0 && ch.energy < i32::from(req_special) {
        return false;
    }
    let req_legend = required_cost.counts[DiceKind::Legend as usize];
    req_legend == 0 || !p_me.legend_used
}

fn char_is_skill_disabled(ch: &pb::CharacterState) -> bool {
    ch.entity.iter().any(|ent| {
        REGISTRY_V2
            .find_entity(ent.definition_id as u32)
            .is_some_and(|ei| {
                (REGISTRY_V2.entities[ei as usize].tags & tag_bit::DISABLE_SKILL) != 0
            })
    })
}

fn synthesize_target_char_skills_with_pv(
    p_me: &pb::PlayerState,
    target_char_id: i32,
    pv_followup_rl_idx: Option<usize>,
    seen_keys: &mut Vec<(u8, i32)>,
    others: &mut Vec<(ParsedCost, i64)>,
) -> bool {
    let Some(ch) = p_me
        .character
        .iter()
        .take(3)
        .find(|c| c.id == target_char_id && !c.defeated && c.health > 0)
    else {
        return false;
    };
    if ch.defeated || ch.health <= 0 || char_is_skill_disabled(ch) {
        return false;
    }
    let Some(cidx) = REGISTRY_V2.find_char(ch.definition_id as u32) else {
        return false;
    };
    let cdef = &REGISTRY_V2.characters[cidx as usize];
    let mut pv_applied = false;
    let mut visible_slot = 0usize;
    for &sk_idx in cdef.declared_skills {
        let Some(sdef) = REGISTRY_V2.skills.get(sk_idx as usize) else {
            continue;
        };
        let Some(cfg) = sdef.init_cfg else {
            continue;
        };
        if sdef.trigger_on != TriggerOn::Initiative || cfg.hidden {
            continue;
        }
        let slot_idx = visible_slot;
        visible_slot += 1;
        if !has_required_energy_and_legend(p_me, ch, cdef.special_energy_var, &cfg.required_cost) {
            continue;
        }
        let key = (0u8, sdef.official_id as i32);
        if seen_keys.contains(&key) {
            continue;
        }
        let cost = parsed_cost_from_exact(&cfg.required_cost);
        let mut weight = WEIGHT_USE_SKILL;
        if !pv_applied && slot_idx < 4 && pv_followup_rl_idx == Some(IDX_SKILL_BASE + slot_idx) {
            weight += WEIGHT_PV_FOLLOWUP;
            pv_applied = true;
        }
        seen_keys.push(key);
        others.push((cost, weight));
    }
    // Synthesize legal Techniques even when PV did not predict IDX_TECHNIQUE.
    // Note: `pb::PlayerState` does not carry GameV2 `ModifyAction` listeners, so base
    // `cfg.required_cost` is used for post-switch synthesis; non-switch actions already
    // come from `act_req.action` with server-computed modified costs.
    for ent in &ch.entity {
        let Some(ei) = REGISTRY_V2.find_entity(ent.definition_id as u32) else {
            continue;
        };
        let edef = &REGISTRY_V2.entities[ei as usize];
        let ts = edef.technique_skill;
        if ts == INVALID_SKILL {
            continue;
        }
        let Some(sdef) = REGISTRY_V2.skills.get(ts as usize) else {
            continue;
        };
        let Some(cfg) = sdef.init_cfg else {
            continue;
        };
        if sdef.trigger_on != TriggerOn::Initiative || cfg.hidden {
            continue;
        }
        if sdef.usage_var != u8::MAX
            && edef.visible_var == sdef.usage_var
            && ent.variable_value.is_some_and(|v| v <= 0)
        {
            continue;
        }
        if sdef.usage_per_round_var != u8::MAX && !ent.has_usage_per_round {
            continue;
        }
        if !has_required_energy_and_legend(p_me, ch, cdef.special_energy_var, &cfg.required_cost) {
            continue;
        }
        let key = (0u8, sdef.official_id as i32);
        if seen_keys.contains(&key) {
            continue;
        }
        let mut weight = WEIGHT_USE_SKILL;
        if !pv_applied && pv_followup_rl_idx == Some(IDX_TECHNIQUE) {
            weight += WEIGHT_PV_FOLLOWUP;
            pv_applied = true;
        }
        seen_keys.push(key);
        others.push((parsed_cost_from_exact(&cfg.required_cost), weight));
    }
    pv_applied
}

/// Translate a post-action RL index back to pre-action hand indices when `chosen` removes
/// card slot `removed_hand_idx` from hand (shifting subsequent cards left by 1).
fn remap_post_removal_pv_idx(pv_idx: usize, removed_hand_idx: Option<usize>) -> Option<usize> {
    let Some(h) = removed_hand_idx else {
        return Some(pv_idx);
    };
    if (IDX_PLAY_BASE..IDX_TUNE_BASE).contains(&pv_idx) {
        let rel = pv_idx - IDX_PLAY_BASE;
        let pv_h = rel / PLAY_TARGETS_PER_CARD;
        let bank = rel % PLAY_TARGETS_PER_CARD;
        let pre_h = if pv_h >= h { pv_h + 1 } else { pv_h };
        (pre_h < 10).then_some(IDX_PLAY_BASE + pre_h * PLAY_TARGETS_PER_CARD + bank)
    } else if (IDX_TUNE_BASE..IDX_DECLARE_END).contains(&pv_idx) {
        let pv_h = pv_idx - IDX_TUNE_BASE;
        let pre_h = if pv_h >= h { pv_h + 1 } else { pv_h };
        (pre_h < 10).then_some(IDX_TUNE_BASE + pre_h)
    } else {
        Some(pv_idx)
    }
}

fn collect_other_valid_actions(
    p_me: &pb::PlayerState,
    p_opp: Option<&pb::PlayerState>,
    act_req: &pb::ActionRequest,
    chosen: &pb::Action,
    pv_followup_rl_idx: Option<usize>,
) -> Vec<(ParsedCost, i64)> {
    let is_tuning = matches!(
        chosen.action.as_ref(),
        Some(pb::action::Action::ElementalTuning(_))
    );
    let removed_hand_idx = match chosen.action.as_ref() {
        Some(pb::action::Action::PlayCard(pc)) => {
            p_me.hand_card.iter().position(|c| c.id == pc.card_id)
        }
        Some(pb::action::Action::ElementalTuning(et)) => p_me
            .hand_card
            .iter()
            .position(|c| c.id == et.removed_card_id),
        _ => None,
    };
    let mapped_pv_idx =
        pv_followup_rl_idx.and_then(|idx| remap_post_removal_pv_idx(idx, removed_hand_idx));
    let switch_target_id = match chosen.action.as_ref() {
        Some(pb::action::Action::SwitchActive(sw)) => Some(sw.character_id),
        _ => None,
    };
    let is_switch = switch_target_id.is_some();
    let chosen_key = match chosen.action.as_ref() {
        // When tuning a card away, do NOT reserve dice for playing the card being discarded.
        Some(pb::action::Action::ElementalTuning(et)) => Some((1u8, et.removed_card_id)),
        _ => action_dedup_key_and_weight(chosen).map(|(k, _)| k),
    };
    let mut seen_keys: Vec<(u8, i32)> = Vec::new();
    let mut others: Vec<(ParsedCost, i64)> = Vec::new();
    let mut pv_applied = false;
    let mut pv_pos: Option<usize> = None;

    if let Some(target_id) = switch_target_id {
        pv_applied = synthesize_target_char_skills_with_pv(
            p_me,
            target_id,
            pv_followup_rl_idx,
            &mut seen_keys,
            &mut others,
        );
    }

    for other in &act_req.action {
        if std::ptr::eq(other, chosen) {
            continue;
        }
        // After SwitchActive, the pre-switch active character's UseSkill entries (and other
        // SwitchActive options) are invalidated; target char skills were synthesized above.
        if is_switch
            && matches!(
                other.action.as_ref(),
                Some(pb::action::Action::UseSkill(_) | pb::action::Action::SwitchActive(_))
            )
        {
            continue;
        }
        let ok_validity = other.validity == pb::ActionValidity::Valid as i32
            || (is_tuning && other.validity == pb::ActionValidity::NoDice as i32);
        if !ok_validity {
            continue;
        }
        let Some((key, base_weight)) = action_dedup_key_and_weight(other) else {
            continue;
        };
        if chosen_key == Some(key) {
            continue;
        }
        let cost = parse_cost(&other.required_cost);
        if cost.invalid {
            continue;
        }
        let pv_hit = if !pv_applied && let (Some(po), Some(pv_idx)) = (p_opp, mapped_pv_idx) {
            crate::action_map::pb_action_to_rl_index(p_me, po, other) == Some(pv_idx)
        } else {
            false
        };
        if let Some(pos) = seen_keys.iter().position(|&k| k == key) {
            if pv_hit {
                pv_applied = true;
                if cost == others[pos].0 || cost.total_dice() < others[pos].0.total_dice() {
                    others[pos] = (cost, others[pos].1 + WEIGHT_PV_FOLLOWUP);
                    pv_pos = Some(pos);
                } else {
                    others.push((cost, WEIGHT_PV_FOLLOWUP));
                    pv_pos = Some(others.len() - 1);
                }
            } else if cost.total_dice() < others[pos].0.total_dice() {
                if pv_pos == Some(pos) {
                    let prev_cost = others[pos].0;
                    others[pos].0 = cost;
                    others[pos].1 = others[pos].1.saturating_sub(WEIGHT_PV_FOLLOWUP);
                    others.push((prev_cost, WEIGHT_PV_FOLLOWUP));
                    pv_pos = Some(others.len() - 1);
                } else {
                    others[pos].0 = cost;
                }
            }
            continue;
        }
        let mut weight = base_weight;
        if pv_hit {
            weight += WEIGHT_PV_FOLLOWUP;
            pv_applied = true;
            pv_pos = Some(others.len());
        }
        seen_keys.push(key);
        others.push((cost, weight));
    }
    others
}

#[derive(Clone, Copy, Debug, Default)]
struct SupportCarryoverBonus {
    /// Number of additional distinct non-zero die colors (plus Omni wildcards) needed by Liben (`322008`, `val < 3`).
    liben_needed: u8,
}

fn support_carryover_bonus(p_me: &pb::PlayerState) -> SupportCarryoverBonus {
    let mut out = SupportCarryoverBonus::default();
    for sup in &p_me.support {
        if sup.definition_id == 322008 {
            let cur = sup.variable_value.unwrap_or(0).clamp(0, 3) as u8;
            out.liben_needed = out.liben_needed.max(3u8.saturating_sub(cur));
        }
    }
    out
}

fn score_remaining_dice(
    avail: &[u8; NUM_DICE_COLORS],
    used: &[u8; NUM_DICE_COLORS],
    tuning_target_idx: Option<usize>,
    other_actions: &[(ParsedCost, i64)],
    elem_info: PlayerElemInfo,
    support_bonus: SupportCarryoverBonus,
) -> i64 {
    let mut rem = [0u8; NUM_DICE_COLORS];
    for (r, (&a, &u)) in rem.iter_mut().zip(avail.iter().zip(used.iter())) {
        *r = a.saturating_sub(u);
    }
    if let Some(tidx) = tuning_target_idx {
        rem[tidx] = rem[tidx].saturating_add(1);
    }

    let mut score = 0i64;
    for (cost, weight) in other_actions {
        if can_afford_cost_counts(&rem, cost) {
            score += *weight;
        }
    }

    score += i64::from(rem[OMNI_IDX]) * BONUS_OMNI_DIE;
    if let Some(active_idx) = elem_info.active_idx {
        score += i64::from(rem[active_idx]) * BONUS_ACTIVE_ELEM_DIE;
    }
    // Each Omni die acts as a wildcard for a distinct Liben slot.
    let mut distinct_colors = rem[OMNI_IDX];
    for (idx, &cnt) in rem[..7].iter().enumerate() {
        if cnt > 0 {
            distinct_colors = distinct_colors.saturating_add(1);
        }
        if (elem_info.standby_mask & (1u8 << idx)) != 0 {
            score += i64::from(cnt) * BONUS_STANDBY_ELEM_DIE;
        }
        score += i64::from(cnt / 2) * BONUS_COLOR_PAIR;
    }
    // Tiebreak strictly below WEIGHT_SWITCH_ACTIVE (20): max 3 * 6 = 18 < 20.
    if support_bonus.liben_needed > 0 {
        score += i64::from(distinct_colors.min(support_bonus.liben_needed)) * 6;
    }
    score
}

/// Choose the highest-utility legal `used_dice` payment multiset for `chosen`.
///
/// Strictly validates candidates against `chosen.required_cost`, `p_me.dice`, and
/// `ElementalTuning` restrictions, failing closed to `chosen.auto_selected_dice.clone()`
/// on empty/0-cost actions, malformed inputs, or any verification mismatch.
pub fn choose_optimal_used_dice(
    p_me: &pb::PlayerState,
    act_req: &pb::ActionRequest,
    chosen: &pb::Action,
) -> Vec<i32> {
    choose_optimal_used_dice_inner(p_me, None, act_req, chosen, None)
}

/// PV-aware variant of [`choose_optimal_used_dice`], boosting payment multisets that keep
/// dice affordable for SO-ISMCTS's predicted next action `pv_followup_rl_idx`.
pub fn choose_optimal_used_dice_with_pv(
    p_me: &pb::PlayerState,
    p_opp: &pb::PlayerState,
    act_req: &pb::ActionRequest,
    chosen: &pb::Action,
    pv_followup_rl_idx: Option<usize>,
) -> Vec<i32> {
    choose_optimal_used_dice_inner(p_me, Some(p_opp), act_req, chosen, pv_followup_rl_idx)
}

fn choose_optimal_used_dice_inner(
    p_me: &pb::PlayerState,
    p_opp: Option<&pb::PlayerState>,
    act_req: &pb::ActionRequest,
    chosen: &pb::Action,
    pv_followup_rl_idx: Option<usize>,
) -> Vec<i32> {
    if chosen.auto_selected_dice.is_empty() || chosen.required_cost.is_empty() {
        return chosen.auto_selected_dice.clone();
    }

    let tuning_constraint = match chosen.action.as_ref() {
        Some(pb::action::Action::ElementalTuning(et)) => {
            Some((et.allow_tuning_any_dice, et.target_dice))
        }
        _ => None,
    };

    let cost = parse_cost(&chosen.required_cost);
    if cost.invalid {
        return chosen.auto_selected_dice.clone();
    }

    let Some(avail_counts) = dice_to_counts_u8(&p_me.dice) else {
        return chosen.auto_selected_dice.clone();
    };
    let Some(auto_counts) = dice_to_counts_u8(&chosen.auto_selected_dice) else {
        return chosen.auto_selected_dice.clone();
    };
    if !check_dice_wire(
        &chosen.auto_selected_dice,
        &chosen.required_cost,
        tuning_constraint,
        &p_me.dice,
    ) {
        return chosen.auto_selected_dice.clone();
    }

    let target_len = chosen.auto_selected_dice.len();
    let active_override = match chosen.action.as_ref() {
        Some(pb::action::Action::SwitchActive(sw)) => Some(sw.character_id),
        _ => None,
    };
    let elem_info = player_elem_info_with_active(p_me, active_override);
    let order = build_consumption_order(elem_info);
    let candidates = enumerate_payment_candidates(
        &avail_counts,
        &cost,
        tuning_constraint,
        auto_counts,
        target_len,
        &order,
    );
    if candidates.len() <= 1 {
        return chosen.auto_selected_dice.clone();
    }

    let tuning_target_idx = tuning_constraint.and_then(|(_, td)| dice_to_color_idx(td));
    let other_actions =
        collect_other_valid_actions(p_me, p_opp, act_req, chosen, pv_followup_rl_idx);

    let support_bonus = support_carryover_bonus(p_me);
    // Candidate 0 is always `auto_counts`; strictly-greater replacement keeps auto on ties.
    let mut best_counts = candidates[0];
    let mut best_score = score_remaining_dice(
        &avail_counts,
        &best_counts,
        tuning_target_idx,
        &other_actions,
        elem_info,
        support_bonus,
    );

    for &cand in &candidates[1..] {
        let s = score_remaining_dice(
            &avail_counts,
            &cand,
            tuning_target_idx,
            &other_actions,
            elem_info,
            support_bonus,
        );
        if s > best_score {
            best_score = s;
            best_counts = cand;
        }
    }

    if best_counts == auto_counts {
        return chosen.auto_selected_dice.clone();
    }

    let best_vec = counts_to_dice_vec(&best_counts);
    if best_vec.len() == target_len
        && check_dice_wire(
            &best_vec,
            &chosen.required_cost,
            tuning_constraint,
            &p_me.dice,
        )
    {
        best_vec
    } else {
        chosen.auto_selected_dice.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(r#type: pb::DiceRequirementType, count: i32) -> pb::DiceRequirement {
        pb::DiceRequirement {
            r#type: r#type as i32,
            count,
        }
    }

    fn player_with_dice(dice: Vec<i32>) -> pb::PlayerState {
        pb::PlayerState {
            active_character_id: Some(101),
            character: vec![
                pb::CharacterState {
                    id: 101,
                    definition_id: 1301, // Diluc (Pyro)
                    health: 10,
                    max_health: 10,
                    defeated: false,
                    ..Default::default()
                },
                pb::CharacterState {
                    id: 102,
                    definition_id: 1202, // Xingqiu (Hydro)
                    health: 10,
                    max_health: 10,
                    defeated: false,
                    ..Default::default()
                },
                pb::CharacterState {
                    id: 103,
                    definition_id: 1303, // Bennett (Pyro, defeated)
                    health: 0,
                    max_health: 10,
                    defeated: true,
                    ..Default::default()
                },
            ],
            dice,
            ..Default::default()
        }
    }

    fn skill_action(
        skill_id: i32,
        cost: Vec<pb::DiceRequirement>,
        auto_dice: Vec<i32>,
    ) -> pb::Action {
        pb::Action {
            action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                skill_definition_id: skill_id,
                ..Default::default()
            })),
            required_cost: cost,
            auto_selected_dice: auto_dice,
            validity: pb::ActionValidity::Valid as i32,
            ..Default::default()
        }
    }

    fn card_action(
        card_id: i32,
        target_id: Option<i32>,
        cost: Vec<pb::DiceRequirement>,
        auto_dice: Vec<i32>,
    ) -> pb::Action {
        pb::Action {
            action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                card_id,
                target_ids: target_id.into_iter().collect(),
                ..Default::default()
            })),
            required_cost: cost,
            auto_selected_dice: auto_dice,
            validity: pb::ActionValidity::Valid as i32,
            ..Default::default()
        }
    }

    fn switch_action(
        char_id: i32,
        cost: Vec<pb::DiceRequirement>,
        auto_dice: Vec<i32>,
    ) -> pb::Action {
        pb::Action {
            action: Some(pb::action::Action::SwitchActive(pb::SwitchActiveAction {
                character_id: char_id,
                ..Default::default()
            })),
            required_cost: cost,
            auto_selected_dice: auto_dice,
            validity: pb::ActionValidity::Valid as i32,
            ..Default::default()
        }
    }

    fn tuning_action(
        card_id: i32,
        target_dice: i32,
        allow_any: bool,
        auto_dice: Vec<i32>,
    ) -> pb::Action {
        pb::Action {
            action: Some(pb::action::Action::ElementalTuning(
                pb::ElementalTuningAction {
                    removed_card_id: card_id,
                    target_dice,
                    allow_tuning_any_dice: allow_any,
                },
            )),
            required_cost: vec![req(pb::DiceRequirementType::Void, 1)],
            auto_selected_dice: auto_dice,
            validity: pb::ActionValidity::Valid as i32,
            ..Default::default()
        }
    }

    #[test]
    fn check_dice_exact_and_void_and_omni() {
        let pyro = pb::DiceType::Pyro as i32;
        let hydro = pb::DiceType::Hydro as i32;
        let cryo = pb::DiceType::Cryo as i32;
        let omni = pb::DiceType::Omni as i32;
        let avail = [pyro, pyro, hydro, cryo, omni];

        // Exact + Void + ignored Energy
        let cost = vec![
            req(pb::DiceRequirementType::Pyro, 1),
            req(pb::DiceRequirementType::Void, 2),
            req(pb::DiceRequirementType::Energy, 2),
        ];
        assert!(check_dice_wire(&[pyro, hydro, cryo], &cost, None, &avail));
        assert!(check_dice_wire(&[omni, hydro, cryo], &cost, None, &avail));
        assert!(!check_dice_wire(&[hydro, cryo], &cost, None, &avail));
        assert!(!check_dice_wire(
            &[pyro, hydro, cryo, omni],
            &cost,
            None,
            &avail
        ));

        // Exact satisfied with Omni substitution
        let exact_cost = vec![
            req(pb::DiceRequirementType::Pyro, 2),
            req(pb::DiceRequirementType::Hydro, 1),
        ];
        assert!(check_dice_wire(
            &[pyro, pyro, omni],
            &exact_cost,
            None,
            &avail
        ));
        assert!(!check_dice_wire(
            &[pyro, pyro, cryo],
            &exact_cost,
            None,
            &avail
        ));

        // Sub-multiset rejection & invalid dice rejection
        assert!(!check_dice_wire(
            &[omni, omni],
            &[req(pb::DiceRequirementType::Void, 2)],
            None,
            &avail
        ));
        assert!(!check_dice_wire(
            &[pb::DiceType::Unspecified as i32],
            &[req(pb::DiceRequirementType::Void, 1)],
            None,
            &[pb::DiceType::Unspecified as i32]
        ));
    }

    #[test]
    fn check_dice_aligned_branch() {
        let pyro = pb::DiceType::Pyro as i32;
        let hydro = pb::DiceType::Hydro as i32;
        let omni = pb::DiceType::Omni as i32;
        let avail = [pyro, pyro, pyro, hydro, omni, omni, omni];
        let cost = vec![req(pb::DiceRequirementType::Aligned, 3)];

        assert!(check_dice_wire(&[pyro, pyro, pyro], &cost, None, &avail));
        assert!(check_dice_wire(&[pyro, pyro, omni], &cost, None, &avail));
        assert!(check_dice_wire(&[omni, omni, omni], &cost, None, &avail));
        assert!(!check_dice_wire(&[pyro, pyro, hydro], &cost, None, &avail));
        assert!(!check_dice_wire(&[pyro, hydro, omni], &cost, None, &avail));
        assert!(!check_dice_wire(&[pyro, pyro], &cost, None, &avail));

        let zero_aligned = vec![req(pb::DiceRequirementType::Aligned, 0)];
        assert!(check_dice_wire(&[], &zero_aligned, None, &avail));
        assert!(!check_dice_wire(&[pyro], &zero_aligned, None, &avail));
    }

    #[test]
    fn check_dice_tuning_constraints() {
        let pyro = pb::DiceType::Pyro as i32;
        let cryo = pb::DiceType::Cryo as i32;
        let omni = pb::DiceType::Omni as i32;
        let avail = [pyro, cryo, omni];
        let cost = vec![req(pb::DiceRequirementType::Void, 1)];

        assert!(!check_dice_wire(
            &[omni],
            &cost,
            Some((false, pyro)),
            &avail
        ));
        assert!(!check_dice_wire(
            &[pyro],
            &cost,
            Some((false, pyro)),
            &avail
        ));
        assert!(check_dice_wire(&[cryo], &cost, Some((false, pyro)), &avail));
        assert!(check_dice_wire(&[omni], &cost, Some((true, pyro)), &avail));
        assert!(check_dice_wire(&[pyro], &cost, Some((true, pyro)), &avail));
    }

    #[test]
    fn optimizer_preserves_omni_and_active_element() {
        let pyro = pb::DiceType::Pyro as i32;
        let cryo = pb::DiceType::Cryo as i32;
        let geo = pb::DiceType::Geo as i32;
        let omni = pb::DiceType::Omni as i32;
        let p_me = player_with_dice(vec![omni, pyro, pyro, geo, cryo]);

        // Card costs 1 Void; naive auto selected Omni. Should pick Geo or Cryo instead,
        // keeping Omni + Pyro for the 3-Pyro skill!
        let play_card = card_action(
            201,
            None,
            vec![req(pb::DiceRequirementType::Void, 1)],
            vec![omni],
        );
        let pyro_skill = skill_action(
            13012,
            vec![req(pb::DiceRequirementType::Pyro, 3)],
            vec![pyro, pyro, omni],
        );
        let act_req = pb::ActionRequest {
            action: vec![play_card.clone(), pyro_skill],
        };

        let chosen = choose_optimal_used_dice(&p_me, &act_req, &play_card);
        assert_eq!(chosen.len(), 1);
        assert!(
            chosen[0] == geo || chosen[0] == cryo,
            "unexpected choice: {chosen:?}"
        );
        assert!(check_dice_wire(
            &chosen,
            &play_card.required_cost,
            None,
            &p_me.dice
        ));
    }

    #[test]
    fn optimizer_aligned_preserves_needed_skill_dice() {
        let pyro = pb::DiceType::Pyro as i32;
        let hydro = pb::DiceType::Hydro as i32;
        let geo = pb::DiceType::Geo as i32;
        let omni = pb::DiceType::Omni as i32;
        let p_me = player_with_dice(vec![pyro, pyro, pyro, geo, geo, hydro, omni]);

        // 2-Aligned card; auto selected Pyro+Pyro, which breaks the 3-Pyro skill!
        // Spending Geo+Geo preserves Pyro+Pyro+Pyro (and Omni + Hydro).
        let play_card = card_action(
            202,
            None,
            vec![req(pb::DiceRequirementType::Aligned, 2)],
            vec![pyro, pyro],
        );
        let pyro_skill = skill_action(
            13012,
            vec![req(pb::DiceRequirementType::Pyro, 3)],
            vec![pyro, pyro, pyro],
        );
        let act_req = pb::ActionRequest {
            action: vec![play_card.clone(), pyro_skill],
        };

        let chosen = choose_optimal_used_dice(&p_me, &act_req, &play_card);
        assert_eq!(chosen, vec![geo, geo]);
    }

    #[test]
    fn optimizer_tuning_picks_least_useful_die() {
        let pyro = pb::DiceType::Pyro as i32;
        let hydro = pb::DiceType::Hydro as i32;
        let geo = pb::DiceType::Geo as i32;
        let omni = pb::DiceType::Omni as i32;
        let p_me = player_with_dice(vec![omni, pyro, hydro, geo]);

        // Tuning to Pyro with allow_any = false; auto picked standby Hydro even though Geo is off-element.
        let tune = tuning_action(203, pyro, false, vec![hydro]);
        let act_req = pb::ActionRequest {
            action: vec![tune.clone()],
        };

        let chosen = choose_optimal_used_dice(&p_me, &act_req, &tune);
        assert_eq!(chosen, vec![geo]);
    }

    #[test]
    fn optimizer_deduplicates_duplicate_target_cards_and_keeps_auto_on_tie() {
        let pyro = pb::DiceType::Pyro as i32;
        let cryo = pb::DiceType::Cryo as i32;
        let geo = pb::DiceType::Geo as i32;
        let p_me = player_with_dice(vec![pyro, cryo, geo]);

        // Duplicate targets for the same card_id=301 should not skew scoring vs tie.
        let sw = switch_action(102, vec![req(pb::DiceRequirementType::Void, 1)], vec![cryo]);
        let card_t1 = card_action(
            301,
            Some(101),
            vec![req(pb::DiceRequirementType::Cryo, 1)],
            vec![cryo],
        );
        let card_t2 = card_action(
            301,
            Some(102),
            vec![req(pb::DiceRequirementType::Cryo, 1)],
            vec![cryo],
        );
        let act_req = pb::ActionRequest {
            action: vec![sw.clone(), card_t1, card_t2],
        };
        assert_eq!(choose_optimal_used_dice(&p_me, &act_req, &sw), vec![geo]);

        // Pure tie between two off-element dice preserves auto_selected_dice.
        let p_tie = player_with_dice(vec![cryo, geo]);
        let sw_tie = switch_action(102, vec![req(pb::DiceRequirementType::Void, 1)], vec![geo]);
        let req_tie = pb::ActionRequest {
            action: vec![sw_tie.clone()],
        };
        assert_eq!(
            choose_optimal_used_dice(&p_tie, &req_tie, &sw_tie),
            vec![geo]
        );
    }

    #[test]
    fn optimizer_fails_closed_on_zero_cost_and_malformed_actions() {
        let pyro = pb::DiceType::Pyro as i32;
        let p_me = player_with_dice(vec![pyro]);

        // 0-cost / empty auto_selected_dice
        let free_card = card_action(401, None, vec![], vec![]);
        let req_free = pb::ActionRequest {
            action: vec![free_card.clone()],
        };
        assert!(choose_optimal_used_dice(&p_me, &req_free, &free_card).is_empty());

        // Malformed auto_selected_dice (not matching required_cost) returns auto unchanged.
        let bad_auto = card_action(
            402,
            None,
            vec![req(pb::DiceRequirementType::Hydro, 1)],
            vec![pyro],
        );
        let req_bad = pb::ActionRequest {
            action: vec![bad_auto.clone()],
        };
        assert_eq!(
            choose_optimal_used_dice(&p_me, &req_bad, &bad_auto),
            vec![pyro]
        );
    }

    #[test]
    fn tuning_excludes_discarded_card_and_scores_unlocked_no_dice_action() {
        let cryo = pb::DiceType::Cryo as i32;
        let pyro = pb::DiceType::Pyro as i32;
        let geo = pb::DiceType::Geo as i32;
        let p_me = player_with_dice(vec![cryo, geo]);
        // Put Cryo first as auto_selected so the optimizer MUST actually enumerate & switch to Geo!
        let tune = pb::Action {
            validity: pb::ActionValidity::Valid as i32,
            required_cost: vec![req(pb::DiceRequirementType::Void, 1)],
            auto_selected_dice: vec![cryo],
            action: Some(pb::action::Action::ElementalTuning(
                pb::ElementalTuningAction {
                    removed_card_id: 9001,
                    target_dice: pyro,
                    allow_tuning_any_dice: true,
                },
            )),
            ..Default::default()
        };
        // Card 9001 is being discarded; should NOT protect Cryo to pay for 9001.
        let discarded_card = card_action(
            9001,
            None,
            vec![req(pb::DiceRequirementType::Cryo, 1)],
            vec![],
        );
        // Skill 777 is currently NoDice (needs 1 Cryo + 1 Pyro), unlocked after tuning Geo->Pyro!
        let mut unlocked_skill = skill_action(
            777,
            vec![
                req(pb::DiceRequirementType::Cryo, 1),
                req(pb::DiceRequirementType::Pyro, 1),
            ],
            vec![],
        );
        unlocked_skill.validity = pb::ActionValidity::NoDice as i32;
        let act_req = pb::ActionRequest {
            action: vec![tune.clone(), discarded_card, unlocked_skill],
        };
        // Tuning Geo (instead of Cryo) keeps Cryo + new Pyro -> unlocks skill 777!
        assert_eq!(choose_optimal_used_dice(&p_me, &act_req, &tune), vec![geo]);
    }

    #[test]
    fn switch_active_preserves_target_element_over_old_active_element() {
        let hydro = pb::DiceType::Hydro as i32;
        let dendro = pb::DiceType::Dendro as i32;
        let omni = pb::DiceType::Omni as i32;
        // Old active = Collei (1701, Dendro, id=1); target = Furina (1211, Hydro, id=2).
        let p_me = pb::PlayerState {
            active_character_id: Some(1),
            character: vec![
                pb::CharacterState {
                    id: 1,
                    definition_id: 1701,
                    health: 10,
                    max_health: 10,
                    defeated: false,
                    ..Default::default()
                },
                pb::CharacterState {
                    id: 2,
                    definition_id: 1211,
                    health: 10,
                    max_health: 10,
                    defeated: false,
                    ..Default::default()
                },
            ],
            dice: vec![hydro, hydro, dendro, dendro, omni],
            ..Default::default()
        };
        let switch_to_hydro =
            switch_action(2, vec![req(pb::DiceRequirementType::Void, 1)], vec![hydro]);
        // Pre-switch Dendro active skill requires 2 Dendro — must NOT cause SwitchActive to burn Hydro!
        let old_dendro_skill = skill_action(
            17012,
            vec![
                req(pb::DiceRequirementType::Dendro, 2),
                req(pb::DiceRequirementType::Void, 1),
            ],
            vec![dendro, dendro, hydro],
        );
        let act_req = pb::ActionRequest {
            action: vec![switch_to_hydro.clone(), old_dendro_skill],
        };
        // Must burn Dendro (old active) and preserve both Hydro dice + Omni for the incoming Hydro char!
        assert_eq!(
            choose_optimal_used_dice(&p_me, &act_req, &switch_to_hydro),
            vec![dendro]
        );
    }

    #[test]
    fn switch_active_preserves_target_skill_element_over_aligned_card_pair() {
        let hydro = pb::DiceType::Hydro as i32;
        let dendro = pb::DiceType::Dendro as i32;
        let omni = pb::DiceType::Omni as i32;
        // Old active = Furina (1211, Hydro, id=1); target = Collei (1701, Dendro, id=2).
        // With [Hydro, Hydro, Dendro, Dendro, Omni]:
        //   - pay Hydro -> rem [Hydro, Dendro, Dendro, Omni] (affords Collei E: 3 Dendro = +100)
        //   - pay Dendro -> rem [Hydro, Hydro, Dendro, Omni] (loses Collei E, keeps 3-aligned card = +60)
        let p_me = pb::PlayerState {
            active_character_id: Some(1),
            character: vec![
                pb::CharacterState {
                    id: 1,
                    definition_id: 1211,
                    health: 10,
                    max_health: 10,
                    energy: 0,
                    max_energy: 2,
                    defeated: false,
                    ..Default::default()
                },
                pb::CharacterState {
                    id: 2,
                    definition_id: 1701,
                    health: 10,
                    max_health: 10,
                    energy: 0,
                    max_energy: 2,
                    defeated: false,
                    ..Default::default()
                },
            ],
            dice: vec![hydro, hydro, dendro, dendro, omni],
            ..Default::default()
        };
        let switch_to_dendro =
            switch_action(2, vec![req(pb::DiceRequirementType::Void, 1)], vec![dendro]);
        let aligned3_card = card_action(
            311105,
            None,
            vec![req(pb::DiceRequirementType::Aligned, 3)],
            vec![],
        );
        let act_req = pb::ActionRequest {
            action: vec![switch_to_dendro.clone(), aligned3_card],
        };
        assert_eq!(
            choose_optimal_used_dice(&p_me, &act_req, &switch_to_dendro),
            vec![hydro]
        );
    }

    #[test]
    fn switch_active_ignores_energy_gated_burst_and_unaffordable_skills() {
        let hydro = pb::DiceType::Hydro as i32;
        let dendro = pb::DiceType::Dendro as i32;
        // Target = Collei (1701, Dendro), energy=0 (Burst 17013 costs 3 Dendro + 2 Energy).
        // With only [Hydro, Hydro, Dendro] (2 dice remain after switching), Collei's 3-cost skills
        // are all unaffordable regardless of payment, so preserving the 2-aligned Hydro pair wins.
        let p_me = pb::PlayerState {
            active_character_id: Some(1),
            character: vec![
                pb::CharacterState {
                    id: 1,
                    definition_id: 1211,
                    health: 10,
                    max_health: 10,
                    energy: 0,
                    max_energy: 2,
                    defeated: false,
                    ..Default::default()
                },
                pb::CharacterState {
                    id: 2,
                    definition_id: 1701,
                    health: 10,
                    max_health: 10,
                    energy: 0,
                    max_energy: 2,
                    defeated: false,
                    ..Default::default()
                },
            ],
            dice: vec![hydro, hydro, dendro],
            ..Default::default()
        };
        let switch_to_dendro =
            switch_action(2, vec![req(pb::DiceRequirementType::Void, 1)], vec![dendro]);
        let aligned2_card = card_action(
            312010,
            None,
            vec![req(pb::DiceRequirementType::Aligned, 2)],
            vec![],
        );
        let act_req = pb::ActionRequest {
            action: vec![switch_to_dendro.clone(), aligned2_card],
        };
        // Spending Dendro keeps [Hydro, Hydro] which pays the 2-aligned card (+60).
        assert_eq!(
            choose_optimal_used_dice(&p_me, &act_req, &switch_to_dendro),
            vec![dendro]
        );

        // Verify Energy guard directly on synthesize_target_char_skills: Burst 17013 excluded at energy=0,
        // included at energy=2.
        let mut keys_low = Vec::new();
        let mut out_low = Vec::new();
        synthesize_target_char_skills(&p_me, 2, &mut keys_low, &mut out_low);
        assert!(
            !keys_low.contains(&(0, 17013)),
            "Burst must not be synthesized at energy=0"
        );
        let mut p_full = p_me.clone();
        p_full.character[1].energy = 2;
        let mut keys_full = Vec::new();
        let mut out_full = Vec::new();
        synthesize_target_char_skills(&p_full, 2, &mut keys_full, &mut out_full);
        assert!(
            keys_full.contains(&(0, 17013)),
            "Burst must be synthesized when energy meets requirement"
        );
    }

    #[test]
    fn pv_aware_dice_opt_breaks_ties_for_predicted_followup_and_stays_legal() {
        let cryo = pb::DiceType::Cryo as i32;
        let pyro = pb::DiceType::Pyro as i32;
        let hydro = pb::DiceType::Hydro as i32;
        let p_me2 = pb::PlayerState {
            active_character_id: Some(101),
            character: vec![pb::CharacterState {
                id: 101,
                definition_id: 1301,
                health: 10,
                max_health: 10,
                ..Default::default()
            }],
            hand_card: vec![
                pb::EntityState {
                    id: 1,
                    definition_id: 332004,
                    ..Default::default()
                },
                pb::EntityState {
                    id: 2,
                    definition_id: 332005,
                    ..Default::default()
                },
                pb::EntityState {
                    id: 3,
                    definition_id: 332006,
                    ..Default::default()
                },
            ],
            dice: vec![pyro, hydro, cryo],
            ..Default::default()
        };
        let p_opp = pb::PlayerState::default();
        let chosen = card_action(
            1,
            None,
            vec![req(pb::DiceRequirementType::Void, 1)],
            vec![cryo],
        );
        let card_hydro = card_action(
            2,
            None,
            vec![req(pb::DiceRequirementType::Hydro, 1)],
            vec![],
        );
        let card_cryo = card_action(3, None, vec![req(pb::DiceRequirementType::Cryo, 1)], vec![]);
        let act_req = pb::ActionRequest {
            action: vec![chosen.clone(), card_hydro.clone(), card_cryo.clone()],
        };
        let pv_cryo = crate::action_map::pb_action_to_rl_index(&p_me2, &p_opp, &card_cryo);
        assert!(pv_cryo.is_some());
        let paid_for_cryo =
            choose_optimal_used_dice_with_pv(&p_me2, &p_opp, &act_req, &chosen, pv_cryo);
        assert_ne!(paid_for_cryo, vec![cryo]);
        assert!(check_dice_wire(
            &paid_for_cryo,
            &chosen.required_cost,
            None,
            &p_me2.dice
        ));
        let pv_hydro = crate::action_map::pb_action_to_rl_index(&p_me2, &p_opp, &card_hydro);
        assert!(pv_hydro.is_some());
        let paid_for_hydro =
            choose_optimal_used_dice_with_pv(&p_me2, &p_opp, &act_req, &chosen, pv_hydro);
        assert_ne!(paid_for_hydro, vec![hydro]);
        assert!(check_dice_wire(
            &paid_for_hydro,
            &chosen.required_cost,
            None,
            &p_me2.dice
        ));

        let p_sw = pb::PlayerState {
            active_character_id: Some(1),
            character: vec![
                pb::CharacterState {
                    id: 1,
                    definition_id: 1211,
                    health: 10,
                    max_health: 10,
                    ..Default::default()
                },
                pb::CharacterState {
                    id: 2,
                    definition_id: 1701,
                    health: 10,
                    max_health: 10,
                    ..Default::default()
                },
            ],
            dice: vec![hydro, hydro, cryo],
            ..Default::default()
        };
        let sw = switch_action(2, vec![req(pb::DiceRequirementType::Void, 1)], vec![hydro]);
        let mut keys = Vec::new();
        let mut out = Vec::new();
        let applied = synthesize_target_char_skills_with_pv(
            &p_sw,
            2,
            Some(IDX_SKILL_BASE + 1),
            &mut keys,
            &mut out,
        );
        assert!(applied);
        assert!(
            out.iter()
                .any(|&(_, w)| w == WEIGHT_USE_SKILL + WEIGHT_PV_FOLLOWUP)
        );
        let sw_paid = choose_optimal_used_dice_with_pv(
            &p_sw,
            &p_opp,
            &pb::ActionRequest {
                action: vec![sw.clone()],
            },
            &sw,
            Some(IDX_SKILL_BASE + 1),
        );
        assert!(check_dice_wire(
            &sw_paid,
            &sw.required_cost,
            None,
            &p_sw.dice
        ));
    }

    #[test]
    fn pv_aware_dice_opt_remaps_hand_index_after_play_card_removal() {
        let cryo = pb::DiceType::Cryo as i32;
        let hydro = pb::DiceType::Hydro as i32;
        let pyro = pb::DiceType::Pyro as i32;
        // Hand slots: 0 -> card 1 (chosen), 1 -> card 2 (Hydro, 1), 2 -> card 3 (Cryo, 1).
        // After removing slot 0, post-action hand slot 1 is card 3 (Cryo)!
        let p_me = pb::PlayerState {
            active_character_id: Some(101),
            character: vec![pb::CharacterState {
                id: 101,
                definition_id: 1301,
                health: 10,
                max_health: 10,
                ..Default::default()
            }],
            hand_card: vec![
                pb::EntityState {
                    id: 1,
                    definition_id: 332004,
                    ..Default::default()
                },
                pb::EntityState {
                    id: 2,
                    definition_id: 332005,
                    ..Default::default()
                },
                pb::EntityState {
                    id: 3,
                    definition_id: 332006,
                    ..Default::default()
                },
            ],
            dice: vec![pyro, hydro, cryo],
            ..Default::default()
        };
        let p_opp = pb::PlayerState::default();
        let chosen = card_action(
            1,
            None,
            vec![req(pb::DiceRequirementType::Void, 1)],
            vec![pyro],
        );
        let card_hydro = card_action(
            2,
            None,
            vec![req(pb::DiceRequirementType::Hydro, 1)],
            vec![],
        );
        let card_cryo = card_action(3, None, vec![req(pb::DiceRequirementType::Cryo, 1)], vec![]);
        let act_req = pb::ActionRequest {
            action: vec![chosen.clone(), card_hydro, card_cryo],
        };
        let post_pv_card3 = IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD;
        let paid =
            choose_optimal_used_dice_with_pv(&p_me, &p_opp, &act_req, &chosen, Some(post_pv_card3));
        assert_ne!(
            paid,
            vec![cryo],
            "post-removal PV hand slot 1 must remap to pre-action slot 2 (Cryo card 3)"
        );
        assert!(check_dice_wire(
            &paid,
            &chosen.required_cost,
            None,
            &p_me.dice
        ));
        let others = collect_other_valid_actions(
            &p_me,
            Some(&p_opp),
            &act_req,
            &chosen,
            Some(post_pv_card3),
        );
        let cryo_weight = others
            .iter()
            .find(|(c, _)| c.exact[(cryo - 1) as usize] == 1)
            .map(|&(_, w)| w);
        let hydro_weight = others
            .iter()
            .find(|(c, _)| c.exact[(hydro - 1) as usize] == 1)
            .map(|&(_, w)| w);
        assert_eq!(cryo_weight, Some(WEIGHT_PLAY_CARD + WEIGHT_PV_FOLLOWUP));
        assert_eq!(hydro_weight, Some(WEIGHT_PLAY_CARD));
    }

    #[test]
    fn special_energy_skirk_and_mavuika_synthesis_checks_req_special_not_max_energy() {
        // Skirk (1116): max_energy=7 on wire, Burst 11163 needs req_special=2 (< 7).
        let skirk_me = pb::PlayerState {
            character: vec![pb::CharacterState {
                id: 10,
                definition_id: 1116,
                health: 10,
                max_health: 10,
                energy: 2,
                max_energy: 7,
                special_energy_name: Some("serpentsSubtlety".to_string()),
                ..Default::default()
            }],
            ..Default::default()
        };
        let (mut keys, mut others) = (Vec::new(), Vec::new());
        synthesize_target_char_skills_with_pv(&skirk_me, 10, None, &mut keys, &mut others);
        assert!(
            keys.contains(&(0, 11163)),
            "Skirk Burst 11163 must synthesize at 2/7 special energy, got {keys:?}"
        );

        // Mavuika (1315): Burst 13153 needs req_special=3 (must reject 2/3, accept 3/3).
        let mut mavuika_me = pb::PlayerState {
            character: vec![pb::CharacterState {
                id: 11,
                definition_id: 1315,
                health: 10,
                max_health: 10,
                energy: 2,
                max_energy: 3,
                special_energy_name: Some("fightingSpirit".to_string()),
                ..Default::default()
            }],
            ..Default::default()
        };
        let (mut k2, mut o2) = (Vec::new(), Vec::new());
        synthesize_target_char_skills_with_pv(&mavuika_me, 11, None, &mut k2, &mut o2);
        assert!(!k2.contains(&(0, 13153)), "Mavuika Burst must reject 2/3");
        mavuika_me.character[0].energy = 3;
        let (mut k3, mut o3) = (Vec::new(), Vec::new());
        synthesize_target_char_skills_with_pv(&mavuika_me, 11, None, &mut k3, &mut o3);
        assert!(k3.contains(&(0, 13153)), "Mavuika Burst must accept 3/3");
    }

    #[test]
    fn special_energy_helper_ignores_normal_energy_when_special_var_set() {
        let ch = pb::CharacterState {
            id: 10,
            definition_id: 1116,
            health: 10,
            max_health: 10,
            energy: 0,
            max_energy: 7,
            special_energy_name: Some("serpentsSubtlety".to_string()),
            ..Default::default()
        };
        let p_me = pb::PlayerState {
            character: vec![ch.clone()],
            ..Default::default()
        };
        let energy_cost = ExactCost::from_pairs(&[(DiceKind::Energy as u8, 2)]);
        assert!(
            has_required_energy_and_legend(&p_me, &ch, 96, &energy_cost),
            "special-energy char must not be rejected on normal Energy cost via wire energy field"
        );
        assert!(
            !has_required_energy_and_legend(&p_me, &ch, u8::MAX, &energy_cost),
            "normal-energy char must be rejected when wire energy < req_energy"
        );
    }

    #[test]
    fn switch_active_preserves_technique_without_pv_and_checks_frozen_and_usage() {
        // Technique 313003 -> skill 3130031 (cost: 1 Aligned, usage_var=128, usage_per_round_var=129).
        let tech_ready = pb::EntityState {
            id: 500,
            definition_id: 313003,
            variable_value: Some(2),
            has_usage_per_round: true,
            ..Default::default()
        };
        let make_player = |entities: Vec<pb::EntityState>| pb::PlayerState {
            active_character_id: Some(1),
            character: vec![
                pb::CharacterState {
                    id: 1,
                    definition_id: 1211, // Furina (Hydro)
                    health: 10,
                    max_health: 10,
                    ..Default::default()
                },
                pb::CharacterState {
                    id: 2,
                    definition_id: 1701, // Collei (Dendro)
                    health: 10,
                    max_health: 10,
                    entity: entities,
                    ..Default::default()
                },
            ],
            dice: vec![pb::DiceType::Hydro as i32, pb::DiceType::Dendro as i32],
            ..Default::default()
        };

        // 1. Non-PV synthesis still includes ready Technique with base WEIGHT_USE_SKILL.
        let p_ready = make_player(vec![tech_ready.clone()]);
        let (mut keys, mut others) = (Vec::new(), Vec::new());
        let pv_applied =
            synthesize_target_char_skills_with_pv(&p_ready, 2, None, &mut keys, &mut others);
        assert!(!pv_applied);
        let tech_pos = keys
            .iter()
            .position(|&k| k == (0, 3130031))
            .expect("ready Technique 3130031 must be synthesized without PV");
        assert_eq!(others[tech_pos].1, WEIGHT_USE_SKILL);

        // 2. PV predicting IDX_TECHNIQUE boosts weight cleanly.
        let (mut k_pv, mut o_pv) = (Vec::new(), Vec::new());
        let pv_hit = synthesize_target_char_skills_with_pv(
            &p_ready,
            2,
            Some(IDX_TECHNIQUE),
            &mut k_pv,
            &mut o_pv,
        );
        assert!(pv_hit);
        let tech_pv_pos = k_pv.iter().position(|&k| k == (0, 3130031)).unwrap();
        assert_eq!(o_pv[tech_pv_pos].1, WEIGHT_USE_SKILL + WEIGHT_PV_FOLLOWUP);

        // 3. `has_usage_per_round = false` excludes Technique 3130031.
        let mut tech_used_round = tech_ready.clone();
        tech_used_round.has_usage_per_round = false;
        let p_used_round = make_player(vec![tech_used_round]);
        let (mut k_ur, mut o_ur) = (Vec::new(), Vec::new());
        synthesize_target_char_skills_with_pv(&p_used_round, 2, None, &mut k_ur, &mut o_ur);
        assert!(
            !k_ur.contains(&(0, 3130031)),
            "Technique with has_usage_per_round=false must not be synthesized"
        );

        // 4. Exhausted usage (`variable_value = 0`) excludes Technique 3130031.
        let mut tech_empty = tech_ready.clone();
        tech_empty.variable_value = Some(0);
        let p_empty = make_player(vec![tech_empty]);
        let (mut k_ev, mut o_ev) = (Vec::new(), Vec::new());
        synthesize_target_char_skills_with_pv(&p_empty, 2, None, &mut k_ev, &mut o_ev);
        assert!(
            !k_ev.contains(&(0, 3130031)),
            "Technique with variable_value=0 must not be synthesized"
        );

        // 5. Frozen (106, DISABLE_SKILL) disables BOTH innate skills and Technique.
        let frozen = pb::EntityState {
            id: 501,
            definition_id: 106,
            ..Default::default()
        };
        let p_frozen = make_player(vec![tech_ready, frozen]);
        let (mut k_frz, mut o_frz) = (Vec::new(), Vec::new());
        let pv_frz = synthesize_target_char_skills_with_pv(
            &p_frozen,
            2,
            Some(IDX_TECHNIQUE),
            &mut k_frz,
            &mut o_frz,
        );
        assert!(!pv_frz);
        assert!(
            k_frz.is_empty(),
            "Frozen target must not synthesize innate skills or Techniques, got {k_frz:?}"
        );

        // 6. Non-PV dice-opt end-to-end: switching into a char with ready Technique 313002 (2 Aligned)
        // preserves the 2-Pyro aligned pair by spending Hydro (+100), whereas when usage is 0,
        // keeping standby Hydro beats Pyro so auto-selected Pyro is kept.
        let pyro = pb::DiceType::Pyro as i32;
        let hydro = pb::DiceType::Hydro as i32;
        let mut p_opt = make_player(vec![pb::EntityState {
            id: 502,
            definition_id: 313002, // skill 3130021 costs 2 Aligned
            variable_value: Some(2),
            has_usage_per_round: true,
            ..Default::default()
        }]);
        p_opt.dice = vec![pyro, pyro, hydro];
        let sw = switch_action(2, vec![req(pb::DiceRequirementType::Void, 1)], vec![pyro]);
        let req_sw = pb::ActionRequest {
            action: vec![sw.clone()],
        };
        assert_eq!(choose_optimal_used_dice(&p_opt, &req_sw, &sw), vec![hydro]);

        p_opt.character[1].entity[0].variable_value = Some(0);
        assert_eq!(choose_optimal_used_dice(&p_opt, &req_sw, &sw), vec![pyro]);
    }

    #[test]
    fn aligned_zero_does_not_clobber_void_or_exact_cost() {
        let parsed = parse_cost(&[
            req(pb::DiceRequirementType::Aligned, 0),
            req(pb::DiceRequirementType::Void, 2),
        ]);
        assert!(!parsed.has_aligned);
        assert_eq!(parsed.void_count, 2);
    }

    #[test]
    fn liben_support_prefers_preserving_distinct_colors() {
        let cryo = pb::DiceType::Cryo as i32;
        let pyro = pb::DiceType::Pyro as i32;
        let hydro = pb::DiceType::Hydro as i32;
        let p_me = pb::PlayerState {
            dice: vec![cryo, pyro, hydro, hydro],
            support: vec![pb::EntityState {
                definition_id: 322008,
                variable_value: Some(0),
                ..Default::default()
            }],
            ..Default::default()
        };
        // Paying 1 Hydro keeps 3 distinct colors (Cryo, Pyro, Hydro) vs paying Cryo keeps 2.
        let chosen = card_action(
            1,
            None,
            vec![req(pb::DiceRequirementType::Void, 1)],
            vec![cryo],
        );
        let act_req = pb::ActionRequest {
            action: vec![chosen.clone()],
        };
        assert_eq!(
            choose_optimal_used_dice(&p_me, &act_req, &chosen),
            vec![hydro]
        );
    }
}
