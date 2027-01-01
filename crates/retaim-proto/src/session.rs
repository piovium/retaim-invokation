// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Event-sourced + snapshot-reconciled `ShadowSession` for `genius-invokation` Protobuf live play.
// Maintains persistent `EntityLedger`, `OwnDeckTracker`, all 12 `ExtensionsState` fields,
// `phase_damage_log`, `phase_reaction_log`, `round_skill_log`, `skip_next_turn`, `plunging`,
// `has_defeated`, and observable `ActionHistory` — projecting a single canonical `GameV2` per RPC
// directly into `retaim_core::encoder::encode_actor_features` (0.0 ULP train-serve parity).

use std::collections::{HashMap, HashSet, VecDeque};

use retaim_core::REGISTRY_V2;
use retaim_core::action::{
    ACTION_SPACE_SIZE, Action, IDX_PLAY_BASE, IDX_SKILL_BASE, IDX_TECHNIQUE, IDX_TUNE_BASE,
};
use retaim_core::deck_pool::is_obtainable_action_card;
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, encode_actor_features,
    threat_bucket_for_def,
};
use retaim_core::fixed_vec::FixedVec;
use retaim_core::v2::defs::{BuiltinSkill, RegistryV2, skill_flag};
use retaim_core::v2::events::ContFrame;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::generated::meta::{
    VAR_USAGE, VAR_USAGEPERROUND, VAR_USAGEPERROUND1, VAR_USAGEPERROUND2,
};
use retaim_core::v2::primitives::ensure_listen_masks;
use retaim_core::v2::resolver::PendingRequestCtx;
use retaim_core::v2::rl::{HistoryEntry, MAX_HISTORY, history_kind};
use retaim_core::v2::state::{
    AttachmentInst, CardInst, CharEntityInst, CharInst, CombatStatusInst, DicePoolV2,
    ExtensionsState, GameConfigV2, GameStateV2, MAX_ATTACHMENTS_PER_PLAYER, MAX_CHAR_ENTITIES,
    MAX_COMBAT_STATUSES, MAX_DICE, MAX_HANDS, MAX_INITIAL_PILE, MAX_PHASE_DAMAGE_LOG,
    MAX_PHASE_REACTION_LOG, MAX_PILE, MAX_ROUND_SKILL_LOG, MAX_SUMMONS, MAX_SUPPORTS,
    PhaseDamageHit, PhaseDamageRecord, PhaseReactionRecord, PlayerStateV2, RngV2, RoundSkillEntry,
    SummonInst, SupportInst, WaitingV2,
};
use retaim_core::v2::types::{
    AuraKind, DefIdx, DiceKind, EntityKind, EntryStatusKind, INVALID_DEF, INVALID_SKILL, PhaseKind,
    PlungingKind, SkillIdx, SkillKind, TriggerOn, Uid, common_id, tag_bit,
};

use crate::action_map::{fill_mask_from_pb_request, pb_target_slot};
use crate::client::DeckPayload;
use crate::entity_vars::{
    reconcile_adventure_stages, reconcile_adventure_stages_capped, reconcile_char_extra_vars,
    reconcile_entity_vars,
};
use crate::pb;

pub use retaim_core::v2::types::OppLegendHint;

#[inline]
fn pb_dice_to_pool_lane(d: i32) -> Option<usize> {
    if (1..=7).contains(&d) {
        Some(d as usize)
    } else if d == pb::DiceType::Omni as i32 {
        Some(0)
    } else {
        None
    }
}

#[inline]
fn pb_phase_to_kind(phase: i32) -> PhaseKind {
    match phase {
        0 => PhaseKind::InitHands,
        1 => PhaseKind::InitActives,
        2 => PhaseKind::Roll,
        3 => PhaseKind::Action,
        4 => PhaseKind::End,
        _ => PhaseKind::GameEnd,
    }
}

#[inline]
fn pb_triggered_on_matches(triggered_on: Option<&str>, trigger: TriggerOn) -> bool {
    match triggered_on {
        None | Some("initiative") => trigger == TriggerOn::Initiative,
        Some("onCustomEventInline") => trigger == TriggerOn::OnCustomEventInline,
        Some("modifyDamage0") => trigger == TriggerOn::ModifyDamage0,
        Some("modifyDamage1") => trigger == TriggerOn::ModifyDamage1,
        Some("modifyDamage2") => trigger == TriggerOn::ModifyDamage2,
        Some("modifyDamage3") => trigger == TriggerOn::ModifyDamage3,
        Some("modifyHeal0") => trigger == TriggerOn::ModifyHeal0,
        Some("modifyHeal1") => trigger == TriggerOn::ModifyHeal1,
        Some("modifyChangeVariable") => trigger == TriggerOn::ModifyChangeVariable,
        Some("modifyReaction") => trigger == TriggerOn::ModifyReaction,
        Some("modifyZeroHealth") => trigger == TriggerOn::ModifyZeroHealth,
        Some("onRoundBegin") => trigger == TriggerOn::OnRoundBegin,
        Some("onRoundEnd") => trigger == TriggerOn::OnRoundEnd,
        Some("modifyRoll") => trigger == TriggerOn::ModifyRoll,
        Some("onActionPhase") => trigger == TriggerOn::OnActionPhase,
        Some("onEndPhase") => trigger == TriggerOn::OnEndPhase,
        Some("replaceAction") => trigger == TriggerOn::ReplaceAction,
        Some("onBeforeAction") => trigger == TriggerOn::OnBeforeAction,
        Some("modifyAction0") => trigger == TriggerOn::ModifyAction0,
        Some("modifyAction1") => trigger == TriggerOn::ModifyAction1,
        Some("modifyAction2") => trigger == TriggerOn::ModifyAction2,
        Some("modifyAction3") => trigger == TriggerOn::ModifyAction3,
        Some("modifyAction4") => trigger == TriggerOn::ModifyAction4,
        Some("onAction") => trigger == TriggerOn::OnAction,
        Some("onBeforeUseSkill") => trigger == TriggerOn::OnBeforeUseSkill,
        Some("onUseSkill") => trigger == TriggerOn::OnUseSkill,
        Some("onBeforePlayCard") => trigger == TriggerOn::OnBeforePlayCard,
        Some("onPlayCard") => trigger == TriggerOn::OnPlayCard,
        Some("onDeclareEnd") => trigger == TriggerOn::OnDeclareEnd,
        Some("onSwitchActive") => trigger == TriggerOn::OnSwitchActive,
        Some("onReaction") => trigger == TriggerOn::OnReaction,
        Some("onGenerateDice") => trigger == TriggerOn::OnGenerateDice,
        Some("onChangeVariable") => trigger == TriggerOn::OnChangeVariable,
        Some("onSelectCard") => trigger == TriggerOn::OnSelectCard,
        Some("onSelectOption") => trigger == TriggerOn::OnSelectOption,
        Some("onAdventure") => trigger == TriggerOn::OnAdventure,
        Some("onDamageOrHeal") => trigger == TriggerOn::OnDamageOrHeal,
        Some("onEnter") => trigger == TriggerOn::OnEnter,
        Some("onDispose") => trigger == TriggerOn::OnDispose,
        Some("onEntrySettled") => trigger == TriggerOn::OnEntrySettled,
        Some("onCustomEvent") => trigger == TriggerOn::OnCustomEvent,
        Some(_) => false,
    }
}

fn decode_pb_dice_pool(pb_p: &pb::PlayerState) -> DicePoolV2 {
    let mut pool = DicePoolV2::EMPTY;
    let mut hidden_dice = 0u8;
    for &d in &pb_p.dice {
        let dk = DiceKind::from_u8(d as u8);
        if dk.is_basic_elem() || dk == DiceKind::OmniOrAligned {
            pool.add(dk, 1);
        } else if d == pb::DiceType::Unspecified as i32 {
            hidden_dice = hidden_dice.saturating_add(1);
        }
    }
    if hidden_dice > 0 {
        pool.add(DiceKind::OmniOrAligned, hidden_dice);
    }
    pool
}

/// Extract exact paid `used_dice` from an outgoing `pb::Response::Action` into a `DicePoolV2`.
/// Returns `None` for non-Action responses or empty `used_dice`.
pub fn pb_response_used_dice(resp: &pb::Response) -> Option<DicePoolV2> {
    let Some(pb::response::Response::Action(act)) = resp.response.as_ref() else {
        return None;
    };
    if act.used_dice.is_empty() {
        return None;
    }
    let mut pool = DicePoolV2::EMPTY;
    for &d in &act.used_dice {
        if let Some(lane) = pb_dice_to_pool_lane(d) {
            let dk = if lane == 0 {
                DiceKind::OmniOrAligned
            } else {
                DiceKind::from_u8(lane as u8)
            };
            pool.add(dk, 1);
        }
    }
    (pool.total() > 0).then_some(pool)
}

/// Total Roll-phase reroll budget for a player (`1` base + `1` per `321002` Knights of Favonius Library).
fn roll_reroll_budget(pb_p: &pb::PlayerState) -> u8 {
    1u8.saturating_add(
        pb_p.support
            .iter()
            .filter(|s| s.definition_id == 321002)
            .count()
            .min(4) as u8,
    )
}

/// Patch own hand card definitions in a replayed mid-action `SwitchHands` shadow from `pb_me`,
/// swapping matching unattached cards from `pile` to preserve card-conservation multisets and UIDs.
fn patch_own_hand_from_pb(
    game: &mut GameV2,
    reg: &RegistryV2,
    me: usize,
    pb_me: &pb::PlayerState,
) -> Option<()> {
    let hand_len = pb_me.hand_card.len().min(MAX_HANDS);
    if game.state.players[me].hands.len() != hand_len {
        return None;
    }
    let mut changed = false;
    for (i, pb_hc) in pb_me.hand_card.iter().take(hand_len).enumerate() {
        let pb_def = reg.find_entity(pb_hc.definition_id as u32)?;
        let cur = game.state.players[me].hands.as_slice()[i];
        if cur.def_idx == pb_def {
            continue;
        }
        if !pb_hc.attachment.is_empty()
            || game.state.players[me]
                .attachments
                .iter()
                .any(|a| a.host_uid == cur.uid)
        {
            return None;
        }
        let swap_idx = {
            let p_me = &game.state.players[me];
            p_me.pile.as_slice().iter().position(|pc| {
                pc.def_idx == pb_def && !p_me.attachments.iter().any(|a| a.host_uid == pc.uid)
            })
        }?;
        let p_me = &mut game.state.players[me];
        let pc = p_me.pile.as_slice()[swap_idx];
        let hc_mut = &mut p_me.hands.as_mut_slice()[i];
        let old = (
            hc_mut.def_idx,
            hc_mut.not_initial,
            hc_mut.uninit_vars,
            hc_mut.is_revealed,
            hc_mut.vars,
        );
        hc_mut.def_idx = pc.def_idx;
        hc_mut.not_initial = pc.not_initial;
        hc_mut.uninit_vars = pc.uninit_vars;
        hc_mut.is_revealed = pc.is_revealed;
        hc_mut.vars = pc.vars;
        let pc_mut = &mut p_me.pile.as_mut_slice()[swap_idx];
        pc_mut.def_idx = old.0;
        pc_mut.not_initial = old.1;
        pc_mut.uninit_vars = old.2;
        pc_mut.is_revealed = old.3;
        pc_mut.vars = old.4;
        changed = true;
    }
    if changed {
        game.state.players[me].listen_dirty = true;
        ensure_listen_masks(reg, &mut game.state);
    }
    Some(())
}

fn patch_select_card_candidates(
    game: &mut GameV2,
    reg: &RegistryV2,
    cand_ids: &[i32],
) -> Option<()> {
    if cand_ids.is_empty() {
        return None;
    }
    let mut patched_cands = [INVALID_DEF; 5];
    let cnt = cand_ids.len().clamp(1, 5);
    for (i, &did) in cand_ids.iter().take(5).enumerate() {
        patched_cands[i] = reg.find_entity(did as u32)?;
    }
    if let WaitingV2::SelectCard {
        count, candidates, ..
    } = &mut game.state.waiting
    {
        *count = cnt as u8;
        *candidates = patched_cands;
    }
    if let Some(PendingRequestCtx::SelectCard {
        count, candidates, ..
    }) = &mut game.stack.pending_request
    {
        *count = cnt as u8;
        *candidates = patched_cands;
    }
    Some(())
}

fn combat_statuses_match(a: &[CombatStatusInst], b: &[CombatStatusInst]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut sa: [(u16, [i32; 6]); MAX_COMBAT_STATUSES] =
        [(INVALID_DEF, [0; 6]); MAX_COMBAT_STATUSES];
    let mut sb: [(u16, [i32; 6]); MAX_COMBAT_STATUSES] =
        [(INVALID_DEF, [0; 6]); MAX_COMBAT_STATUSES];
    for (i, st) in a.iter().enumerate() {
        sa[i] = (st.def_idx, st.vars);
    }
    for (i, st) in b.iter().enumerate() {
        sb[i] = (st.def_idx, st.vars);
    }
    sa[..a.len()].sort_unstable();
    sb[..b.len()].sort_unstable();
    sa[..a.len()] == sb[..b.len()]
}

fn verify_replay_matches_canonical(
    replayed: &GameStateV2,
    canonical: &GameStateV2,
    me: usize,
) -> bool {
    let opp = me ^ 1;
    let rp = &replayed.players[me];
    let cp = &canonical.players[me];
    let ro = &replayed.players[opp];
    let co = &canonical.players[opp];
    if rp.dice != cp.dice
        || ro.dice.total() != co.dice.total()
        || rp.can_charged != cp.can_charged
        || rp.hands.len() != cp.hands.len()
        || rp.supports.len() != cp.supports.len()
        || ro.supports.len() != co.supports.len()
        || rp.summons.len() != cp.summons.len()
        || ro.summons.len() != co.summons.len()
        || replayed.extensions != canonical.extensions
        || replayed.round_first_player != canonical.round_first_player
        || replayed.public_played_buckets != canonical.public_played_buckets
    {
        return false;
    }
    // Exact hand slot order (no sorting) so slot-index mismatches fail closed.
    for (a, b) in rp.hands.iter().zip(cp.hands.iter()) {
        if a.def_idx != b.def_idx {
            return false;
        }
    }
    for side in [me, opp] {
        let r_side = &replayed.players[side];
        let c_side = &canonical.players[side];
        if r_side.active_slot() != c_side.active_slot() {
            return false;
        }
        for (a, b) in r_side.characters.iter().zip(c_side.characters.iter()) {
            if a.def_idx != b.def_idx
                || a.alive != b.alive
                || a.hp != b.hp
                || a.energy != b.energy
                || a.aura != b.aura
                || a.extra_vars != b.extra_vars
                || a.entities.len() != b.entities.len()
            {
                return false;
            }
            for (ea, eb) in a.entities.iter().zip(b.entities.iter()) {
                if ea.def_idx != eb.def_idx || ea.vars != eb.vars {
                    return false;
                }
            }
        }
        for (a, b) in r_side.supports.iter().zip(c_side.supports.iter()) {
            if a.def_idx != b.def_idx || a.vars != b.vars {
                return false;
            }
        }
        for (a, b) in r_side.summons.iter().zip(c_side.summons.iter()) {
            if a.def_idx != b.def_idx || a.vars != b.vars {
                return false;
            }
        }
        if !combat_statuses_match(
            r_side.combat_statuses.as_slice(),
            c_side.combat_statuses.as_slice(),
        ) {
            return false;
        }
    }
    true
}

fn verify_replay_chars_match(
    replayed: &GameStateV2,
    me: usize,
    pb_me: &pb::PlayerState,
    pb_opp: &pb::PlayerState,
) -> bool {
    let opp = me ^ 1;
    for (side, pb_side) in [(me, pb_me), (opp, pb_opp)] {
        for (ci, pb_ch) in pb_side.character.iter().take(3).enumerate() {
            let ch = &replayed.players[side].characters[ci];
            let pb_alive = !pb_ch.defeated && pb_ch.health > 0;
            let pb_hp = pb_ch.health.max(0);
            let pb_aura = AuraKind::from_u8(pb_ch.aura as u8);
            if ch.alive != pb_alive || ch.hp != pb_hp || ch.aura != pb_aura {
                return false;
            }
            let (disp_energy, _) = retaim_core::encoder::char_disp_energy(&REGISTRY_V2, ch);
            let pb_energy = pb_ch.energy.clamp(0, pb_ch.max_energy.max(0));
            if disp_energy != pb_energy {
                return false;
            }
        }
    }
    true
}

fn verify_choose_active_candidates(
    replayed: &GameStateV2,
    me: usize,
    pb_me: &pb::PlayerState,
    candidate_ids: &[i32],
) -> bool {
    let mut expected_mask = 0u8;
    for &cid in candidate_ids {
        let Some(slot) = pb_me.character.iter().take(3).position(|c| c.id == cid) else {
            return false;
        };
        expected_mask |= 1u8 << slot;
    }
    let mut actual_mask = 0u8;
    for (slot, ch) in replayed.players[me].characters.iter().enumerate() {
        if ch.alive {
            actual_mask |= 1u8 << slot;
        }
    }
    expected_mask != 0 && expected_mask == actual_mask
}

fn map_active_skill_def_to_rl_idx(
    reg: &RegistryV2,
    state: &GameStateV2,
    who: usize,
    skill_def_id: u32,
) -> Option<(usize, SkillIdx)> {
    let p = state.players.get(who & 1)?;
    let act_slot = p.active_slot()?;
    let active_ch = &p.characters[act_slot];
    // 1. Equipped Technique / entity initiative skills map to dedicated `IDX_TECHNIQUE` (121).
    for ce in active_ch.entities.iter() {
        let ed = &reg.entities[ce.def_idx as usize];
        for &si in ed.skills {
            let sk = &reg.skills[si as usize];
            if sk.trigger_on == TriggerOn::Initiative
                && sk.skill_kind != SkillKind::PlayCard
                && !sk.init_cfg.is_some_and(|c| c.hidden)
                && sk.official_id == skill_def_id
            {
                return Some((IDX_TECHNIQUE, si));
            }
        }
    }
    // 2. Active character's visible innate initiative skills map to `3..7`.
    let cd = &reg.characters[active_ch.def_idx as usize];
    let mut visible_slot = 0usize;
    for &si in cd.declared_skills {
        let sk = &reg.skills[si as usize];
        if sk.trigger_on == TriggerOn::Initiative && !sk.init_cfg.is_some_and(|c| c.hidden) {
            if sk.official_id == skill_def_id {
                return (visible_slot < 4).then_some((IDX_SKILL_BASE + visible_slot, si));
            }
            visible_slot += 1;
        }
    }
    None
}

/// Origin of a card entity tracked in `EntityLedger`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CardOrigin {
    #[default]
    Unknown,
    InitialDeck,
    Generated {
        uninit_vars: bool,
    },
    /// Generated card returned to hand/pile whose `def_id` belongs to `own_deck.initial_deck`:
    /// displays as `not_initial = false`, but excluded from `OwnDeckTracker` pile subtraction.
    ReturnedGeneratedToInitial,
    /// Moved across players (`:stealHandCard` sites: `techniques.gts:67`,
    /// `gluttonous_yumkasaur_mountain_king.gts:203`, `kinich.gts:161,237`).
    /// Excluded from both `OwnDeckTracker` and opponent initial-deck evidence.
    StolenFromOther,
}

/// Persistent per-server-entity metadata keyed by authoritative `pb_id`.
#[derive(Clone, Debug, Default)]
pub struct EntityRecord {
    pub def_id: u32,
    pub origin: CardOrigin,
    pub vars: Vec<(u8, i32)>,
    pub entry_status: EntryStatusKind,
    /// True strictly when this card's identity in hand has been publicly revealed
    /// (board-to-hand return, cross-player steal/swap, or wire `definition_id != 0`).
    /// Never set by `CreateEntity(Pile)` or `TransformDefinition` of hidden cards.
    pub is_revealed: bool,
    /// Round (`self.last_round`) when this card last entered a hand (`None` if not in hand).
    pub entered_round: Option<u8>,
}

impl EntityRecord {
    #[inline]
    fn set_var(&mut self, vid: u8, val: i32) {
        if let Some(entry) = self.vars.iter_mut().find(|(k, _)| *k == vid) {
            entry.1 = val;
        } else {
            self.vars.push((vid, val));
        }
    }

    #[inline]
    fn clear_usage_per_round(&mut self, def_id: u32) {
        let reg = &REGISTRY_V2;
        if let Some(cidx) = reg.find_char(def_id) {
            let cdef = &reg.characters[cidx as usize];
            for vc in cdef.var_configs {
                if vc.var_id == VAR_USAGEPERROUND
                    || vc.var_id == VAR_USAGEPERROUND1
                    || vc.var_id == VAR_USAGEPERROUND2
                {
                    self.set_var(vc.var_id, vc.initial.clamp(vc.lower, vc.upper));
                }
            }
        } else if let Some(eidx) = reg.find_entity(def_id) {
            let ed = &reg.entities[eidx as usize];
            for vc in ed.var_configs {
                if vc.var_id == VAR_USAGEPERROUND
                    || vc.var_id == VAR_USAGEPERROUND1
                    || vc.var_id == VAR_USAGEPERROUND2
                {
                    self.set_var(vc.var_id, vc.initial.clamp(vc.lower, vc.upper));
                }
            }
        }
    }
}

/// Tracks our own deck's initial cards vs seen/returned `pb_id`s so pile projection never
/// double-counts stolen, replaced, discarded, or generated cards.
#[derive(Clone, Debug, Default)]
struct OwnDeckTracker {
    initial_deck: Vec<u32>,
    initial_seen_by_pb_id: HashMap<i32, u32>,
}

impl OwnDeckTracker {
    fn new(deck: Option<DeckPayload>) -> Self {
        Self {
            initial_deck: deck.map_or_else(Vec::new, |d| d.cards),
            initial_seen_by_pb_id: HashMap::new(),
        }
    }

    fn set_deck(&mut self, deck: DeckPayload) {
        self.initial_deck = deck.cards;
    }

    #[inline]
    fn is_configured(&self) -> bool {
        !self.initial_deck.is_empty()
    }

    fn record_initial_seen(&mut self, pb_id: i32, def_id: u32, origin: CardOrigin) {
        if pb_id != 0
            && def_id != 0
            && matches!(origin, CardOrigin::Unknown | CardOrigin::InitialDeck)
        {
            self.initial_seen_by_pb_id.entry(pb_id).or_insert(def_id);
        }
    }
}

#[derive(Clone, Debug)]
struct TrackedDamageRecord {
    target_pb_id: i32,
    target_def_id: u32,
    target_who: u8,
    flags: u8,
    dmg_types_mask: u16,
    total_value: i16,
    hits: FixedVec<PhaseDamageHit, 4>,
}

#[derive(Clone, Copy, Debug)]
struct DisposeInfo {
    entity_id: i32,
    who: usize,
    kind: EntityKind,
    is_discard_or_tuning: bool,
}

#[derive(Clone, Copy, Debug)]
struct ActiveDispose {
    entity_id: i32,
    who: usize,
    kind: EntityKind,
    is_discard_or_tuning: bool,
    ext_applied: bool,
}

impl ActiveDispose {
    #[inline]
    fn apply_ext(&mut self, exts: &mut ExtensionsState) {
        if self.ext_applied || self.is_discard_or_tuning {
            self.ext_applied = true;
            return;
        }
        match self.kind {
            EntityKind::Support => {
                exts.disposed_support_count[self.who] =
                    exts.disposed_support_count[self.who].saturating_add(1);
                exts.disposed_support_and_summons[self.who].0 = exts.disposed_support_and_summons
                    [self.who]
                    .0
                    .saturating_add(1);
            }
            EntityKind::Summon => {
                exts.disposed_support_and_summons[self.who].1 = exts.disposed_support_and_summons
                    [self.who]
                    .1
                    .saturating_add(1);
            }
            _ => {}
        }
        self.ext_applied = true;
    }
}

#[derive(Clone, Copy, Debug)]
struct DamageHealInfo {
    target_owner: usize,
    /// Elemental damage types (`1..=7`) in hit order, deduplicated. Empty for Physical/Piercing/Heal.
    elem_types: FixedVec<u8, 4>,
}

#[derive(Clone, Copy, Debug)]
struct PlayCardInfo {
    who: usize,
    ent_id: i32,
    def_id: u32,
}

#[derive(Clone, Debug, Default)]
struct EventFrame {
    event_name: String,
    queued_disposes: VecDeque<DisposeInfo>,
    queued_dmg_heal: VecDeque<DamageHealInfo>,
    extra_same_target_dmg: VecDeque<(usize, i32)>,
    queued_play_cards: VecDeque<PlayCardInfo>,
    queued_use_skills: VecDeque<(usize, u32)>,
    queued_reactions: VecDeque<(usize, i32)>,
    queued_switch_actives: VecDeque<usize>,
    active_dispose: Option<ActiveDispose>,
    active_switch_who: Option<usize>,
    // Chef Mao and Dunyarzad: once per support instance, not once per round.
    pending_support_usage: Vec<(i32, u32)>,
    played: Option<PlayCardInfo>,
    counted_normals: Vec<i32>,
}

#[derive(Default)]
struct SegmentBatches {
    heals: Vec<DamageHealInfo>,
    damages: Vec<(i32, usize, FixedVec<u8, 4>)>,
}

impl SegmentBatches {
    fn record_heal(&mut self, target_owner: usize) {
        self.heals.push(DamageHealInfo {
            target_owner,
            elem_types: FixedVec::new(),
        });
    }

    fn record_damage(&mut self, target_id: i32, target_owner: usize, dt: u8) {
        let is_elem = (1..=7).contains(&dt);
        if let Some(entry) = self.damages.iter_mut().find(|(id, _, _)| *id == target_id) {
            if is_elem && !entry.2.as_slice().contains(&dt) && entry.2.len() < 4 {
                entry.2.push(dt);
            }
            return;
        }
        let mut elem_types = FixedVec::<u8, 4>::new();
        if is_elem {
            elem_types.push(dt);
        }
        self.damages.push((target_id, target_owner, elem_types));
    }

    fn flush_into(&mut self, defeated_in_notif: &HashSet<i32>, frame: &mut EventFrame) {
        for h in self.heals.drain(..) {
            frame.queued_dmg_heal.push_back(h);
        }
        if self.damages.is_empty() {
            return;
        }
        let mut defeated: Vec<DamageHealInfo> = Vec::new();
        for (tid, target_owner, elem_types) in self.damages.drain(..) {
            let info = DamageHealInfo {
                target_owner,
                elem_types,
            };
            if defeated_in_notif.contains(&tid) {
                defeated.push(info);
            } else {
                frame.queued_dmg_heal.push_back(info);
            }
        }
        for d in defeated {
            frame.queued_dmg_heal.push_back(d);
        }
    }
}

#[derive(Clone, Debug)]
struct TrackedReactionRecord {
    via_who: u8,
    target_who: u8,
    target_slot: u8,
    from_damage: bool,
    reaction: u16,
    caller_def_id: u32,
}

/// Single-pass decision artifact built once per RPC by `ShadowSession::prepare_decision`.
pub struct DecisionView {
    pub shadow_game: Option<GameV2>,
    pub actor_obs: [f32; ACTOR_OBS_DIM],
    pub token_ids: [i32; NUM_ENTITY_TOKENS],
    pub char_equip_ids: [i32; CHAR_EQUIP_SLOTS],
    pub mask_bool: [bool; ACTION_SPACE_SIZE],
    pub mask_bits: u128,
    pub shadow_mask_bits: u128,
}

impl DecisionView {
    pub fn empty() -> Self {
        Self {
            shadow_game: None,
            actor_obs: [0.0; ACTOR_OBS_DIM],
            token_ids: [0; NUM_ENTITY_TOKENS],
            char_equip_ids: [0; CHAR_EQUIP_SLOTS],
            mask_bool: [false; ACTION_SPACE_SIZE],
            mask_bits: 0,
            shadow_mask_bits: 0,
        }
    }
}

/// Event-sourced + snapshot-reconciled live session mirroring a single match from `my_who`'s perspective.
#[derive(Clone, Debug)]
pub struct ShadowSession {
    counters: crate::shadow_counters::Counters,
    my_who: usize,
    prev_state: Option<pb::State>,
    prev_dice: [Vec<i32>; 2],
    entries: Vec<HistoryEntry>, // newest at front (capped at MAX_HISTORY)
    first_end_player: u8,
    plunging: [PlungingKind; 2],
    has_defeated_this_round: [bool; 2],
    skip_next_turn: [bool; 2],
    can_charged: [bool; 2],
    declared_end: [bool; 2],
    tracked_turn: u8,
    round_first_player: u8,
    public_played_buckets: [[u8; 32]; 2],
    last_round: i32,
    last_phase: i32,
    event_stack: Vec<EventFrame>,
    pending_dice_spent: [u8; 2],
    /// Post-`Consume` dice count captured before post-effect dice generation/absorption in the same notification.
    post_consume_dice_len: [Option<usize>; 2],
    tracked_dice_len: [Option<usize>; 2],
    last_skill_caller_def: [u32; 2],
    active_gen_skill: [(u32, u32); 2],
    pending_play_for_on_action: Option<PlayCardInfo>,
    pending_action_is_fast: bool,
    own_pending_action_is_fast: Option<bool>,
    pending_own_play_target: VecDeque<(i32, u8)>,
    entities: HashMap<i32, EntityRecord>,
    own_deck: OwnDeckTracker,
    opp_seen_initial_by_pb_id: HashMap<i32, u32>,
    opp_hidden_initial_removed: u8,
    opp_hidden_removed_pb_ids: HashSet<i32>,
    opp_hand_candidates: HashMap<i32, Vec<u32>>,
    /// Conservative per-lane lower bound on opponent's remaining dice (`0=Omni, 1..=7=Cryo..=Dendro`).
    opp_min_known_dice: [u8; 8],
    /// Earliest pre-mulligan `pb_id` observed at opponent's `hand_card[0]`.
    opp_init_slot0_pb_id: Option<i32>,
    opp_switch_hands_done: bool,
    roll_rerolls_used: [u8; 2],
    /// Earliest pre-mulligan `pb_id` observed at `hand_card[0]` for both players (separate from `opp_init_slot0_pb_id`).
    init_slot0_pb_id: [Option<i32>; 2],
    switch_hands_done: [bool; 2],
    init_mulligan_count: [u8; 2],
    tuned_count: [u8; 2],
    in_action_window: bool,
    in_before_or_action_phase: bool,
    /// Cached pre-action shadow game, chosen RL index, sub-target, and exact paid `used_dice`
    /// for our most recent `Action` (or chained mid-action) RPC.
    prev_own_action_shadow: Option<(Box<GameV2>, usize, u8, Option<DicePoolV2>)>,
    /// Cached continuation shadow paused inside `OnActionPhase` or `OnBeforeAction`.
    phase_trigger_shadow: Option<Box<GameV2>>,
    /// Cached pre-skill shadow game captured immediately before opponent's `SkillUsed` in `Action` phase.
    prev_opp_turn_shadow: Option<Box<GameV2>>,
    /// Pending opponent initiative skill `official_id` recorded on `SkillUsed` in `Action` phase.
    pending_opp_skill_def_id: Option<u32>,
    /// Pre-EndPhase continuation shadow advanced across `EndPhase` `ChooseActive`/`SelectOption` prompts.
    end_phase_shadow: Option<Box<GameV2>>,
    /// Per-support Adventure `exp` snapshot from the most recent quiescent `Action`/`Roll` state.
    last_action_adventure_exp: HashMap<i32, i32>,
    /// Immutable starting character official IDs latched once on earliest observed state (`0` = unset).
    initial_char_ids: [[u32; 3]; 2],
    extensions: ExtensionsState,
    round_skill_log: [FixedVec<RoundSkillEntry, MAX_ROUND_SKILL_LOG>; 2],
    phase_damage_log: [Vec<TrackedDamageRecord>; 2],
    phase_reaction_log: [Vec<TrackedReactionRecord>; 2],
    att_id_to_card_id: HashMap<i32, i32>,
    opp_card_conductive: HashMap<i32, i32>,
    seen_mutations: bool,
    /// Fallback spent initial cards list used only when `own_deck` was passed to legacy free functions
    /// rather than configured on the session.
    legacy_my_spent_cards: Vec<u32>,
    config: GameConfigV2,
}

impl Default for ShadowSession {
    fn default() -> Self {
        Self::new(0, None)
    }
}

impl ShadowSession {
    pub fn new(my_who: usize, own_deck: Option<DeckPayload>) -> Self {
        Self {
            my_who: my_who & 1,
            prev_state: None,
            prev_dice: [Vec::new(), Vec::new()],
            entries: Vec::new(),
            first_end_player: 255,
            plunging: [PlungingKind::None; 2],
            has_defeated_this_round: [false; 2],
            skip_next_turn: [false; 2],
            can_charged: [false; 2],
            declared_end: [false; 2],
            tracked_turn: 0,
            round_first_player: 0,
            public_played_buckets: [[0; 32]; 2],
            last_round: 0,
            last_phase: pb::PhaseType::InitHands as i32,
            event_stack: vec![EventFrame::default()],
            counters: Default::default(),
            pending_dice_spent: [0; 2],
            post_consume_dice_len: [None; 2],
            tracked_dice_len: [None; 2],
            last_skill_caller_def: [0; 2],
            active_gen_skill: [(0, 0); 2],
            pending_play_for_on_action: None,
            pending_action_is_fast: false,
            own_pending_action_is_fast: None,
            pending_own_play_target: VecDeque::new(),
            entities: HashMap::new(),
            own_deck: OwnDeckTracker::new(own_deck),
            opp_seen_initial_by_pb_id: HashMap::new(),
            opp_hidden_initial_removed: 0,
            opp_hidden_removed_pb_ids: HashSet::new(),
            opp_hand_candidates: HashMap::new(),
            opp_min_known_dice: [0; 8],
            opp_init_slot0_pb_id: None,
            opp_switch_hands_done: false,
            roll_rerolls_used: [0; 2],
            init_slot0_pb_id: [None; 2],
            switch_hands_done: [false; 2],
            init_mulligan_count: [u8::MAX; 2],
            tuned_count: [0; 2],
            in_action_window: false,
            in_before_or_action_phase: false,
            prev_own_action_shadow: None,
            phase_trigger_shadow: None,
            prev_opp_turn_shadow: None,
            pending_opp_skill_def_id: None,
            end_phase_shadow: None,
            last_action_adventure_exp: HashMap::new(),
            initial_char_ids: [[0; 3]; 2],
            extensions: ExtensionsState::default(),
            round_skill_log: [FixedVec::new(), FixedVec::new()],
            phase_damage_log: [Vec::new(), Vec::new()],
            phase_reaction_log: [Vec::new(), Vec::new()],
            att_id_to_card_id: HashMap::new(),
            opp_card_conductive: HashMap::new(),
            seen_mutations: false,
            legacy_my_spent_cards: Vec::new(),
            config: GameConfigV2::default(),
        }
    }

    pub fn with_config(mut self, config: GameConfigV2) -> Self {
        self.config = config;
        self
    }

    pub fn set_my_who(&mut self, my_who: usize) {
        self.my_who = my_who & 1;
    }

    pub fn set_own_deck(&mut self, deck: DeckPayload) {
        self.own_deck.set_deck(deck);
    }

    pub fn my_who(&self) -> usize {
        self.my_who
    }

    pub fn newest_first(&self) -> &[HistoryEntry] {
        &self.entries
    }

    pub fn set_entries(&mut self, entries: Vec<HistoryEntry>) {
        self.entries = entries;
        self.entries.truncate(MAX_HISTORY);
    }

    pub fn first_end_player(&self) -> u8 {
        self.first_end_player
    }

    pub fn plunging(&self, who: usize) -> PlungingKind {
        self.plunging[who & 1]
    }

    pub fn has_defeated_this_round(&self, who: usize) -> bool {
        self.has_defeated_this_round[who & 1]
    }

    pub fn skip_next_turn(&self, who: usize) -> bool {
        self.skip_next_turn[who & 1]
    }

    pub fn extensions(&self) -> &ExtensionsState {
        &self.extensions
    }

    /// Aggregated `(def_id, count)` pairs for revealed opponent initial-deck cards
    /// (deduplicated by `pb_id`, sorted ascending by `def_id`), plus the count of
    /// hidden opponent initial-deck cards removed without revealing their `def_id`.
    pub fn opp_seen_initial_counts(&self) -> (Vec<(u32, u8)>, u8) {
        let mut counts: HashMap<u32, u8> = HashMap::new();
        for &def_id in self.opp_seen_initial_by_pb_id.values() {
            if def_id != 0 {
                let c = counts.entry(def_id).or_insert(0);
                *c = c.saturating_add(1);
            }
        }
        let mut pairs: Vec<(u32, u8)> = counts.into_iter().collect();
        pairs.sort_unstable_by_key(|&(def_id, _)| def_id);
        (pairs, self.opp_hidden_initial_removed)
    }

    /// Publicly known or AOT-inferred candidate `official_id`s for opponent's current hand slots:
    /// `(hand_slot_idx, candidate_official_ids, is_non_initial)`.
    /// Strictly uses public wire notifications; never peeks at hidden deck cards.
    pub fn opp_known_hand_slots(&self, state: &pb::State) -> Vec<(usize, Vec<u32>, bool)> {
        let opp = self.my_who ^ 1;
        let Some(pb_opp) = state.player.get(opp) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (slot, hc) in pb_opp.hand_card.iter().take(MAX_HANDS).enumerate() {
            if let Some(rec) = self.entities.get(&hc.id)
                && rec.def_id != 0
            {
                let is_non_initial = matches!(
                    rec.origin,
                    CardOrigin::Generated { .. }
                        | CardOrigin::StolenFromOther
                        | CardOrigin::ReturnedGeneratedToInitial
                );
                out.push((slot, vec![rec.def_id], is_non_initial));
            } else if let Some(cands) = self.opp_hand_candidates.get(&hc.id)
                && !cands.is_empty()
            {
                out.push((slot, cands.clone(), true));
            }
        }
        out
    }

    /// Conservative lower bound on opponent's remaining dice indexed identically to `DicePoolV2`
    /// (`0 = Omni`, `1..=7 = Cryo..=Dendro`). Guaranteed to sum to `<= opp.dice.len()`.
    pub fn opp_min_known_dice(&self, state: &pb::State) -> [u8; 8] {
        let opp = self.my_who ^ 1;
        let Some(pb_opp) = state.player.get(opp) else {
            return [0; 8];
        };
        let dice_len = pb_opp.dice.len().min(u8::MAX as usize) as u8;
        if dice_len == 0 {
            return [0; 8];
        }
        let mut out = self.opp_min_known_dice;
        let mut sum = 0u16;
        for c in &mut out {
            *c = (*c).min(dice_len);
            sum += u16::from(*c);
        }
        if sum > u16::from(dice_len) {
            return [0; 8];
        }
        out
    }

    #[inline]
    fn is_legend_def(def_id: u32) -> bool {
        let reg = &REGISTRY_V2;
        reg.find_entity(def_id)
            .is_some_and(|di| (reg.entities[di as usize].tags & tag_bit::LEGEND) != 0)
    }

    /// Wire-derived Arcane Legend location constraint for opponent's hand.
    /// Relies on upstream `initPlayerState` (`game.ts:156-167`) placing any Arcane Legend at
    /// `hand_card[0]` before mulligan, plus public `legend_used` and revealed entity identities.
    pub fn opp_legend_hint(&self, state: &pb::State) -> OppLegendHint {
        let opp = self.my_who ^ 1;
        let Some(pb_opp) = state.player.get(opp) else {
            return OppLegendHint::Unconstrained;
        };
        if pb_opp.legend_used
            || self
                .opp_seen_initial_by_pb_id
                .values()
                .any(|&def_id| Self::is_legend_def(def_id))
        {
            return OppLegendHint::Impossible;
        }
        if let Some(slot0_id) = self.opp_init_slot0_pb_id {
            if let Some(idx) = pb_opp.hand_card.iter().position(|c| c.id == slot0_id) {
                return OppLegendHint::OnlyHandSlot(idx);
            }
            let known_def = self
                .opp_seen_initial_by_pb_id
                .get(&slot0_id)
                .copied()
                .filter(|&d| d != 0)
                .or_else(|| {
                    self.entities
                        .get(&slot0_id)
                        .map(|r| r.def_id)
                        .filter(|&d| d != 0)
                });
            if let Some(def_id) = known_def
                && !Self::is_legend_def(def_id)
            {
                return OppLegendHint::Impossible;
            }
            if pb_opp.pile_card.iter().all(|c| c.id != 0)
                && !pb_opp.pile_card.iter().any(|c| c.id == slot0_id)
            {
                return OppLegendHint::Impossible;
            }
            return OppLegendHint::Unconstrained;
        }
        OppLegendHint::Unconstrained
    }

    fn maybe_latch_opp_init_slot0(&mut self, st: &pb::State) {
        let in_init_window = st.phase == pb::PhaseType::InitHands as i32
            || (st.round_number <= 1 && st.phase < pb::PhaseType::InitActives as i32);
        if !in_init_window {
            return;
        }
        for p_idx in 0..2usize {
            if self.init_slot0_pb_id[p_idx].is_none()
                && !self.switch_hands_done[p_idx]
                && let Some(slot0_id) = st
                    .player
                    .get(p_idx)
                    .and_then(|p| p.hand_card.first())
                    .map(|c| c.id)
                && slot0_id != 0
            {
                self.init_slot0_pb_id[p_idx] = Some(slot0_id);
            }
        }
        if self.opp_init_slot0_pb_id.is_some() || self.opp_switch_hands_done {
            return;
        }
        let opp = self.my_who ^ 1;
        if let Some(slot0_id) = st
            .player
            .get(opp)
            .and_then(|p| p.hand_card.first())
            .map(|c| c.id)
            && slot0_id != 0
        {
            self.opp_init_slot0_pb_id = Some(slot0_id);
        }
    }

    #[inline]
    fn is_non_initial_origin(&self, pb_id: i32) -> bool {
        pb_id != 0
            && self.entities.get(&pb_id).is_some_and(|r| {
                matches!(
                    r.origin,
                    CardOrigin::Generated { .. } | CardOrigin::StolenFromOther
                )
            })
    }

    #[inline]
    fn record_opp_initial_seen(&mut self, pb_id: i32, def_id: u32) {
        if pb_id != 0
            && def_id != 0
            && !self.is_non_initial_origin(pb_id)
            && REGISTRY_V2
                .find_entity(def_id)
                .is_some_and(|di| is_obtainable_action_card(&REGISTRY_V2.entities[di as usize]))
        {
            if self.opp_hidden_removed_pb_ids.remove(&pb_id) {
                self.opp_hidden_initial_removed = self.opp_hidden_initial_removed.saturating_sub(1);
            }
            self.opp_seen_initial_by_pb_id
                .entry(pb_id)
                .or_insert(def_id);
        }
    }

    #[inline]
    fn record_opp_hidden_removed(&mut self, pb_id: i32, prev_origin: CardOrigin) {
        let non_initial = matches!(
            prev_origin,
            CardOrigin::Generated { .. } | CardOrigin::StolenFromOther
        );
        if non_initial {
            return;
        }
        if pb_id == 0
            || (!self.opp_seen_initial_by_pb_id.contains_key(&pb_id)
                && self.opp_hidden_removed_pb_ids.insert(pb_id))
        {
            self.opp_hidden_initial_removed = self.opp_hidden_initial_removed.saturating_add(1);
        }
    }

    #[inline]
    fn upgrade_opp_hidden_removed(&mut self, pb_id: i32, def_id: u32) {
        if pb_id != 0 && def_id != 0 && self.opp_hidden_removed_pb_ids.remove(&pb_id) {
            self.opp_hidden_initial_removed = self.opp_hidden_initial_removed.saturating_sub(1);
            if REGISTRY_V2
                .find_entity(def_id)
                .is_some_and(|di| is_obtainable_action_card(&REGISTRY_V2.entities[di as usize]))
            {
                self.opp_seen_initial_by_pb_id
                    .entry(pb_id)
                    .or_insert(def_id);
            }
        }
    }

    #[inline]
    fn take_pending_own_play_target(&mut self, card_id: i32) -> Option<u8> {
        let pos = self
            .pending_own_play_target
            .iter()
            .position(|&(cid, _)| cid == card_id)?;
        let (_, slot) = self.pending_own_play_target.remove(pos)?;
        Some(slot)
    }

    #[inline]
    fn push_entry(&mut self, entry: HistoryEntry) {
        self.entries.insert(0, entry);
        if self.entries.len() > MAX_HISTORY {
            self.entries.truncate(MAX_HISTORY);
        }
    }

    fn find_char_owner(st: Option<&pb::State>, char_id: i32) -> Option<(usize, u32)> {
        let st = st?;
        for (pi, p) in st.player.iter().take(2).enumerate() {
            if let Some(ch) = p.character.iter().find(|c| c.id == char_id) {
                return Some((pi, ch.definition_id as u32));
            }
        }
        None
    }

    fn find_char_slot(st: Option<&pb::State>, who: usize, char_id: i32) -> u8 {
        st.and_then(|s| s.player.get(who))
            .and_then(|p| p.character.iter().position(|c| c.id == char_id))
            .map_or(0, |i| (i + 1).min(3) as u8)
    }

    fn clear_phase_logs(&mut self) {
        self.phase_damage_log[0].clear();
        self.phase_damage_log[1].clear();
        self.phase_reaction_log[0].clear();
        self.phase_reaction_log[1].clear();
    }

    fn record_lunar_reaction(&mut self, reaction_type: i32, who: usize) {
        if matches!(
            reaction_type,
            x if x == pb::ReactionType::LunarElectroCharged as i32
                || x == pb::ReactionType::LunarBloom as i32
                || x == pb::ReactionType::LunarCrystallizeHydro as i32
        ) {
            self.extensions.lunar_reaction_count[who & 1] =
                self.extensions.lunar_reaction_count[who & 1].saturating_add(1);
        }
    }

    fn set_support_hidden_var(
        &mut self,
        st_ref: Option<&pb::State>,
        who_filter: Option<usize>,
        def_id: u32,
        var_name: &str,
        value: i32,
    ) {
        let Some(vid) = REGISTRY_V2.find_var_id(var_name) else {
            return;
        };
        let Some(st) = st_ref else {
            return;
        };
        let mut ids: Vec<i32> = Vec::new();
        for (pi, p) in st.player.iter().take(2).enumerate() {
            if who_filter.is_some_and(|w| w != (pi & 1)) {
                continue;
            }
            for sp in &p.support {
                if sp.id != 0 && sp.definition_id as u32 == def_id {
                    ids.push(sp.id);
                }
            }
        }
        for id in ids {
            let rec = self.entities.entry(id).or_default();
            rec.def_id = def_id;
            rec.set_var(vid, value);
        }
    }

    fn record_on_play_card_exts(&mut self, who: usize, pb_id: i32, def_id: u32) {
        let reg = &REGISTRY_V2;
        let w = who & 1;
        self.extensions.lyresong_is_first[w] = false;
        self.extensions.cold_water_play_card_count[w] =
            self.extensions.cold_water_play_card_count[w].saturating_add(1);
        let Some(def_idx) = reg.find_entity(def_id) else {
            return;
        };
        if (reg.entities[def_idx as usize].tags & tag_bit::TECHNIQUE) != 0 {
            self.extensions.techniques_played_count[w] =
                self.extensions.techniques_played_count[w].saturating_add(1);
        }
        let is_non_initial = if w == (self.my_who & 1) && self.own_deck.is_configured() {
            !self.own_deck.initial_deck.contains(&def_id)
        } else if w != (self.my_who & 1)
            && self
                .opp_seen_initial_by_pb_id
                .values()
                .any(|&d| d == def_id)
        {
            false
        } else {
            self.entities.get(&pb_id).is_some_and(|r| {
                matches!(
                    r.origin,
                    CardOrigin::Generated { .. } | CardOrigin::StolenFromOther
                )
            })
        };
        if is_non_initial
            && !self.extensions.non_initial_played[w]
                .as_slice()
                .contains(&def_idx)
            && self.extensions.non_initial_played[w].len() < 32
        {
            self.extensions.non_initial_played[w].push(def_idx);
        }
    }

    fn record_on_action_play_card_ext(&mut self, who: usize, def_id: u32) {
        let reg = &REGISTRY_V2;
        let Some(def_idx) = reg.find_entity(def_id) else {
            return;
        };
        let w = who & 1;
        if !self.extensions.card_played[w].as_slice().contains(&def_idx)
            && self.extensions.card_played[w].len() < 32
        {
            self.extensions.card_played[w].push(def_idx);
        }
    }

    #[inline]
    fn record_public_played_bucket(&mut self, who: usize, def_idx: u16) {
        if def_idx != INVALID_DEF
            && let Some(bucket) = threat_bucket_for_def(&REGISTRY_V2, def_idx)
        {
            let cnt = &mut self.public_played_buckets[who & 1][bucket];
            *cnt = cnt.saturating_add(1);
        }
    }

    #[inline]
    fn event_depth(&self) -> usize {
        self.event_stack.len().saturating_sub(1)
    }

    #[inline]
    fn top_frame_mut(&mut self) -> &mut EventFrame {
        if self.event_stack.is_empty() {
            self.event_stack.push(EventFrame::default());
        }
        self.event_stack.last_mut().expect("root frame exists")
    }

    #[inline]
    fn reset_event_stack(&mut self) {
        self.event_stack.clear();
        self.event_stack.push(EventFrame::default());
    }

    fn record_damage_log(
        &mut self,
        target_who: usize,
        dmg: &pb::DamageEm,
        merge_in_batch: bool,
        actually_defeated: bool,
    ) -> bool {
        let dt = dmg.damage_type as u8;
        if dmg.damage_type == pb::DamageType::Heal as i32 || dmg.damage_type < 0 || dt > 8 {
            return false;
        }
        let rx_u16 = if dmg.reaction_type > 0 {
            dmg.reaction_type as u16
        } else {
            0
        };
        let hit = PhaseDamageHit {
            source_def_id: dmg.source_definition_id.max(0) as u32,
            dmg_type: dt,
            value: dmg.value.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            reaction: rx_u16,
        };
        let log = &mut self.phase_damage_log[target_who & 1];
        if merge_in_batch
            && let Some(last) = log
                .iter_mut()
                .rev()
                .find(|r| r.target_pb_id == dmg.target_id)
        {
            last.flags |= u8::from(actually_defeated) | (u8::from(rx_u16 != 0) << 1);
            last.dmg_types_mask |= 1u16 << dt;
            last.total_value = last.total_value.saturating_add(hit.value);
            if last.hits.len() < 4 {
                last.hits.push(hit);
            }
            return true;
        }
        let mut hits = FixedVec::<PhaseDamageHit, 4>::new();
        hits.push(hit);
        if log.len() < MAX_PHASE_DAMAGE_LOG {
            log.push(TrackedDamageRecord {
                target_pb_id: dmg.target_id,
                target_def_id: dmg.target_definition_id.max(0) as u32,
                target_who: (target_who & 1) as u8,
                flags: u8::from(actually_defeated) | (u8::from(rx_u16 != 0) << 1),
                dmg_types_mask: 1u16 << dt,
                total_value: hit.value,
                hits,
            });
        }
        false
    }

    fn record_reaction_log(
        &mut self,
        via_who: usize,
        target_who: usize,
        target_slot: u8,
        reaction_type: i32,
        from_damage: bool,
        caller_def_id: u32,
    ) {
        if reaction_type <= 0 {
            return;
        }
        let log = &mut self.phase_reaction_log[via_who & 1];
        if log.len() < MAX_PHASE_REACTION_LOG {
            log.push(TrackedReactionRecord {
                via_who: (via_who & 1) as u8,
                target_who: (target_who & 1) as u8,
                target_slot,
                from_damage,
                reaction: reaction_type as u16,
                caller_def_id,
            });
        }
    }

    fn index_visible_state(&mut self, st: &pb::State) {
        let me = self.my_who & 1;
        let cur_round = self.last_round.clamp(0, 255) as u8;
        let reg = &REGISTRY_V2;
        for (pi, p) in st.player.iter().take(2).enumerate() {
            for (ci, ch) in p.character.iter().enumerate() {
                if ci < 3 && self.initial_char_ids[pi][ci] == 0 && ch.definition_id != 0 {
                    self.initial_char_ids[pi][ci] = ch.definition_id as u32;
                }
                if ch.id != 0 {
                    let rec = self.entities.entry(ch.id).or_default();
                    if ch.definition_id != 0 {
                        rec.def_id = ch.definition_id as u32;
                    }
                }
                for ent in &ch.entity {
                    if ent.id != 0 && ent.definition_id != 0 {
                        let did = ent.definition_id as u32;
                        let rec = self.entities.entry(ent.id).or_default();
                        rec.def_id = did;
                        let origin = rec.origin;
                        self.upgrade_opp_hidden_removed(ent.id, did);
                        if pi == me {
                            self.own_deck.record_initial_seen(ent.id, did, origin);
                        } else if reg
                            .find_entity(did)
                            .is_some_and(|di| is_obtainable_action_card(&reg.entities[di as usize]))
                        {
                            self.record_opp_initial_seen(ent.id, did);
                        }
                    }
                }
            }
            for hc in &p.hand_card {
                if hc.id != 0 {
                    let rec = self.entities.entry(hc.id).or_default();
                    rec.entered_round.get_or_insert(cur_round);
                    if hc.definition_id != 0 {
                        let did = hc.definition_id as u32;
                        rec.def_id = did;
                        let origin = rec.origin;
                        self.upgrade_opp_hidden_removed(hc.id, did);
                        if pi == me {
                            self.own_deck.record_initial_seen(hc.id, did, origin);
                        } else if reg
                            .find_entity(did)
                            .is_some_and(|di| is_obtainable_action_card(&reg.entities[di as usize]))
                        {
                            self.record_opp_initial_seen(hc.id, did);
                        }
                    }
                }
            }
            for sp in &p.support {
                if sp.id != 0 && sp.definition_id != 0 {
                    let did = sp.definition_id as u32;
                    let rec = self.entities.entry(sp.id).or_default();
                    rec.def_id = did;
                    let origin = rec.origin;
                    self.upgrade_opp_hidden_removed(sp.id, did);
                    if pi == me {
                        self.own_deck.record_initial_seen(sp.id, did, origin);
                    } else if reg
                        .find_entity(did)
                        .is_some_and(|di| is_obtainable_action_card(&reg.entities[di as usize]))
                    {
                        self.record_opp_initial_seen(sp.id, did);
                    }
                }
            }
            for sm in &p.summon {
                if sm.id != 0 && sm.definition_id != 0 {
                    let did = sm.definition_id as u32;
                    let rec = self.entities.entry(sm.id).or_default();
                    rec.def_id = did;
                    self.upgrade_opp_hidden_removed(sm.id, did);
                }
            }
            for cs in &p.combat_status {
                if cs.id != 0 && cs.definition_id != 0 {
                    let did = cs.definition_id as u32;
                    let rec = self.entities.entry(cs.id).or_default();
                    rec.def_id = did;
                    self.upgrade_opp_hidden_removed(cs.id, did);
                }
            }
        }
    }

    fn sync_state_tail(&mut self, st: &pb::State) {
        // Only latch `round_first_player` during Roll phase (or via `StepRound`).
        // Joining/syncing mid-round in Action phase has `current_turn` = active player, not first player.
        if st.phase == pb::PhaseType::Roll as i32 && st.round_number >= 1 {
            self.round_first_player = st.current_turn.clamp(0, 1) as u8;
        }
        if st.round_number > self.last_round {
            self.last_round = st.round_number;
            self.roll_rerolls_used = [0; 2];
        }
        self.last_phase = st.phase;
        self.tracked_turn = st.current_turn.clamp(0, 1) as u8;
        if st.player.len() >= 2 {
            for (pi, p) in st.player.iter().take(2).enumerate() {
                self.tracked_dice_len[pi] = Some(p.dice.len());
                self.prev_dice[pi].clone_from(&p.dice);
                self.declared_end[pi] = p.declared_end;
                for ch in &p.character {
                    if ch.defeated {
                        let prev_alive = self
                            .prev_state
                            .as_ref()
                            .and_then(|ps| ps.player.get(pi))
                            .and_then(|pp| pp.character.iter().find(|c| c.id == ch.id))
                            .is_some_and(|c| !c.defeated);
                        if prev_alive {
                            self.has_defeated_this_round[pi] = true;
                        }
                    }
                }
            }
        }
        self.index_visible_state(st);
        self.maybe_latch_opp_init_slot0(st);
        self.prev_state = Some(st.clone());
    }

    /// Consume a full `pb::Notification` (state + `repeated ExposedMutation`).
    pub fn observe_notification(&mut self, notif: &pb::Notification, my_who: usize) {
        self.my_who = my_who & 1;
        let me = self.my_who;
        let reg = &REGISTRY_V2;
        if notif.mutation.is_empty() {
            if let Some(st) = notif.state.as_ref() {
                if self.seen_mutations {
                    if st.phase == pb::PhaseType::Roll as i32
                        || st.phase == pb::PhaseType::End as i32
                    {
                        self.opp_min_known_dice = [0; 8];
                    }
                    self.sync_state_tail(st);
                } else {
                    self.observe_state_only(st);
                    self.index_visible_state(st);
                }
            }
            return;
        }
        self.seen_mutations = true;

        self.counters.observe(
            self.prev_state.as_ref(),
            notif,
            me,
            self.plunging,
            self.can_charged,
        );

        let mut damaged_in_notif: HashSet<i32> = HashSet::new();

        // Pass 1: Pre-scan batch-wide facts because upstream emits ALL `stateMutations`
        // (`CreateEntity`, `ModifyEntityVar`, `RemoveEntity`, ...) BEFORE ALL `exposedMutations`
        // (`SkillUsed`, `Damage`, `ApplyAura`, `SwitchActive`) inside the same `Notification`
        // (`game.ts:374-379`).
        let mut defeated_in_notif: HashSet<i32> = HashSet::new();
        let mut modified_vars_in_notif: HashSet<(i32, u8)> = HashSet::new();
        let mut inserted_to_hand_in_notif: HashSet<i32> = HashSet::new();
        let mut has_new_action_in_notif = false;
        let mut notif_is_pre_action = false;
        let mut batch_gen_skill: [Option<(u32, u32)>; 2] = [None; 2];
        let mut batch_event_card_fallback: [Option<(u32, u32)>; 2] = [None; 2];
        let mut batch_skill_who_and_caller: Option<(usize, u32)> = None;
        let mut batch_event_card_who_and_caller: Option<(usize, u32)> = None;
        let mut opp_active_skill_in_notif: Option<u32> = None;
        let mut open_phase_triggers: Vec<TriggerOn> = Vec::new();
        let mut first_end_in_notif: Option<u8> = None;
        for em in &notif.mutation {
            let Some(m) = em.mutation.as_ref() else {
                continue;
            };
            match m {
                pb::exposed_mutation::Mutation::HandleEvent(he) => {
                    if !he.is_close {
                        if he.event_name == "onActionPhase" {
                            open_phase_triggers.push(TriggerOn::OnActionPhase);
                        } else if he.event_name == "onBeforeAction" {
                            open_phase_triggers.push(TriggerOn::OnBeforeAction);
                        }
                    } else {
                        let target = if he.event_name == "onActionPhase" {
                            Some(TriggerOn::OnActionPhase)
                        } else if he.event_name == "onBeforeAction" {
                            Some(TriggerOn::OnBeforeAction)
                        } else {
                            None
                        };
                        if let Some(trig) = target
                            && let Some(pos) = open_phase_triggers.iter().rposition(|&t| t == trig)
                        {
                            open_phase_triggers.remove(pos);
                        }
                    }
                }
                pb::exposed_mutation::Mutation::ModifyEntityVar(mv) => {
                    if mv.variable_name == "alive" && mv.variable_value == 0 {
                        defeated_in_notif.insert(mv.entity_id);
                    }
                    if let Some(vid) = reg.find_var_id(&mv.variable_name) {
                        modified_vars_in_notif.insert((mv.entity_id, vid));
                    }
                }
                pb::exposed_mutation::Mutation::SkillUsed(sk) => {
                    let w = (sk.who as usize) & 1;
                    let sid = sk.skill_definition_id as u32;
                    let cid = sk.caller_definition_id as u32;
                    if sid != 0 || cid != 0 {
                        let src = (sid, cid);
                        match batch_gen_skill[w] {
                            None => batch_gen_skill[w] = Some(src),
                            Some(prev) if prev == src => {}
                            Some((0, 0)) => {}
                            Some(_) => batch_gen_skill[w] = Some((0, 0)),
                        }
                    }
                    if cid != 0 || batch_skill_who_and_caller.is_none() {
                        batch_skill_who_and_caller = Some((w, cid));
                    }
                    let is_init_trigger =
                        matches!(sk.triggered_on.as_deref(), None | Some("initiative"));
                    if matches!(
                        sk.triggered_on.as_deref(),
                        Some("onBeforeAction" | "onActionPhase" | "replaceAction")
                    ) {
                        notif_is_pre_action = true;
                    }
                    let is_active_cast = is_init_trigger
                        && matches!(
                            sk.skill_type,
                            x if x == pb::SkillType::Normal as i32
                                || x == pb::SkillType::Elemental as i32
                                || x == pb::SkillType::Burst as i32
                                || x == pb::SkillType::Technique as i32
                        );
                    if is_active_cast {
                        has_new_action_in_notif = true;
                    }
                    if w != me && is_active_cast && sid != 0 {
                        opp_active_skill_in_notif = Some(sid);
                    }
                }
                pb::exposed_mutation::Mutation::SwitchActive(sw) => {
                    if sw.from_action != pb::SwitchActiveFromAction::None as i32 {
                        has_new_action_in_notif = true;
                    }
                }
                pb::exposed_mutation::Mutation::SetPlayerFlag(pf) => {
                    if pf.flag_name == pb::PlayerFlag::DeclaredEnd as i32 && pf.flag_value {
                        has_new_action_in_notif = true;
                        if self.first_end_player > 1 && first_end_in_notif.is_none() {
                            first_end_in_notif = Some((pf.who as u8) & 1);
                        }
                    }
                }
                pb::exposed_mutation::Mutation::RemoveEntity(rem) => {
                    if rem.reason == pb::RemoveEntityReason::ElementalTuning as i32
                        || rem.reason == pb::RemoveEntityReason::EventCardPlayed as i32
                        || rem.reason == pb::RemoveEntityReason::EventCardPlayNoEffect as i32
                        || (rem.reason == pb::RemoveEntityReason::EquipOverridden as i32
                            && rem.r#where == pb::EntityArea::Hand as i32)
                    {
                        has_new_action_in_notif = true;
                    }
                    if rem.reason == pb::RemoveEntityReason::EventCardPlayed as i32
                        && let Some(ref e) = rem.entity
                        && e.definition_id != 0
                    {
                        let w = (rem.who as usize) & 1;
                        let did = e.definition_id as u32;
                        let ev_src = (0, did);
                        match batch_event_card_fallback[w] {
                            None => batch_event_card_fallback[w] = Some(ev_src),
                            Some(prev) if prev == ev_src => {}
                            Some((0, 0)) => {}
                            Some(_) => batch_event_card_fallback[w] = Some((0, 0)),
                        }
                        if batch_event_card_who_and_caller.is_none() {
                            batch_event_card_who_and_caller = Some((w, did));
                        }
                    }
                }
                pb::exposed_mutation::Mutation::CreateEntity(ce) => {
                    if ce.r#where == pb::EntityArea::Hand as i32
                        && let Some(ref e) = ce.entity
                    {
                        inserted_to_hand_in_notif.insert(e.id);
                    }
                }
                pb::exposed_mutation::Mutation::MoveEntity(mv) => {
                    if mv.from_where == pb::EntityArea::Hand as i32
                        && matches!(
                            mv.reason,
                            x if x == pb::MoveEntityReason::Equip as i32
                                || x == pb::MoveEntityReason::CreateSupport as i32
                        )
                    {
                        has_new_action_in_notif = true;
                    }
                    if mv.to_where == pb::EntityArea::Hand as i32
                        && let Some(ref e) = mv.entity
                    {
                        inserted_to_hand_in_notif.insert(e.id);
                    }
                }
                _ => {}
            }
        }
        if !defeated_in_notif.is_empty()
            && !has_new_action_in_notif
            && !notif_is_pre_action
            && self.in_action_window
            && self.last_phase == pb::PhaseType::Action as i32
            && !self.in_before_or_action_phase
            && let Some(top) = self.entries.first_mut()
        {
            top.meta |= HistoryEntry::META_CAUSED_KO;
        }
        let notif_action_ko =
            !defeated_in_notif.is_empty() && self.last_phase == pb::PhaseType::Action as i32;
        for w in 0..2 {
            match (batch_gen_skill[w], batch_event_card_fallback[w]) {
                (None, Some(ev)) => batch_gen_skill[w] = Some(ev),
                (Some((_sid, cid)), Some((0, did))) if cid != did => {
                    // Event card + a distinct SkillUsed source disagree: fail closed to ambiguous.
                    batch_gen_skill[w] = Some((0, 0));
                }
                _ => {}
            }
        }
        if batch_skill_who_and_caller.is_none() {
            batch_skill_who_and_caller = batch_event_card_who_and_caller;
        }

        // Snapshot quiescent pre-phase-trigger Adventure `exp` and continuation shadow before Pass 2
        // mutates `self` (covers `331008` / `onActionPhase` / `onBeforeAction` Select prompts).
        let mut pre_phase_trigger_shadow: Option<Box<GameV2>> = None;
        if let Some(&trigger) = open_phase_triggers.last()
            && let Some(prev_st) = self.prev_state.clone()
        {
            self.snapshot_adventure_exp(&prev_st);
            if !has_new_action_in_notif
                && notif
                    .state
                    .as_ref()
                    .is_some_and(|st| st.phase == pb::PhaseType::Action as i32)
            {
                let turn_who = notif
                    .state
                    .as_ref()
                    .map_or(self.tracked_turn, |st| st.current_turn.clamp(0, 1) as u8);
                if let Some(mut g) = self.build_shadow_game_inner(&prev_st, me, None, None, true) {
                    self.reconcile_shadow_adventure_stages(&mut g, &prev_st);
                    self.project_counters_into(&mut g, &prev_st);
                    let cand = GameV2::from_phase_trigger_shadow(reg, g.state, trigger, turn_who);
                    if matches!(
                        cand.state.waiting,
                        WaitingV2::SelectCard { who, .. } | WaitingV2::SelectOption { who, .. }
                            if who as usize == me
                    ) {
                        pre_phase_trigger_shadow = Some(Box::new(cand));
                    }
                }
            }
        }

        // Capture pre-skill shadow state for opponent's initiative skill in Action phase BEFORE
        // the mutation loop updates `self` (`extensions`, `has_defeated`, `round_skill_log`, ...).
        if let Some(opp_sid) = opp_active_skill_in_notif
            && self.last_phase == pb::PhaseType::Action as i32
            && let Some(ps) = self.prev_state.as_ref()
            && ps.phase == pb::PhaseType::Action as i32
        {
            let opp = me ^ 1;
            if let Some(mut g) = self.build_shadow_game_inner(ps, self.my_who, None, None, true) {
                self.reconcile_shadow_adventure_stages(&mut g, ps);
                self.project_counters_into(&mut g, ps);
                g.state.current_turn = opp as u8;
                g.state.waiting = WaitingV2::Action { who: opp as u8 };
                self.prev_opp_turn_shadow = Some(Box::new(g));
                self.pending_opp_skill_def_id = Some(opp_sid);
                self.prev_own_action_shadow = None;
                self.phase_trigger_shadow = None;
            }
        }

        let mut seg_batches = SegmentBatches::default();
        let mut cleared_stale_splits = false;

        for em in &notif.mutation {
            let Some(m) = em.mutation.as_ref() else {
                continue;
            };
            match m {
                pb::exposed_mutation::Mutation::HandleEvent(he) => {
                    // Flush any buffered heals/damages from the preceding segment onto the
                    // current top frame BEFORE opening/closing this event frame.
                    seg_batches.flush_into(&defeated_in_notif, self.top_frame_mut());
                    damaged_in_notif.clear();
                    cleared_stale_splits = false;
                    if he.is_close {
                        let mut popped = if self.event_stack.len() > 1 {
                            self.event_stack.pop()
                        } else {
                            None
                        };
                        if he.event_name == "onPlayCard"
                            && let Some(frame) = popped.as_ref()
                            && frame.event_name == "onPlayCard"
                        {
                            for &(id, def_id) in &frame.pending_support_usage {
                                if let Some(rec) = self.entities.get_mut(&id)
                                    && rec.def_id == def_id
                                    && !rec.vars.iter().any(|&(vid, _)| vid == VAR_USAGE)
                                {
                                    rec.set_var(VAR_USAGE, 0);
                                }
                            }
                        }
                        if he.event_name == "onBeforeAction" {
                            // Clear on close so a later `replaceAction` or `DeclareEnd` defeat
                            // never inherits a stale `true` from `onBeforeAction`.
                            self.pending_action_is_fast = false;
                            self.own_pending_action_is_fast = None;
                            if self.event_depth() == 0 {
                                // Upstream `game.ts:713` calls `clearPhaseLogs()` right after
                                // `onBeforeAction` completes (even before `replaceAction` RPCs).
                                self.clear_phase_logs();
                            }
                            let cur =
                                notif.state.as_ref().map_or(self.tracked_turn, |st| {
                                    st.current_turn.clamp(0, 1) as u8
                                }) as usize;
                            if !self.declared_end[cur] {
                                self.can_charged[cur] =
                                    self.tracked_dice_len[cur].unwrap_or(0).is_multiple_of(2);
                            }
                        } else if he.event_name == "onSwitchActive"
                            && let Some(ref mut frame) = popped
                            && let Some(who) = frame.active_switch_who.take()
                        {
                            // Exact upstream `skill_resolver.ts:583-589` & `resolver.rs:1113-1116`:
                            // plunging becomes `Eligible` only when `onSwitchActive` closes.
                            self.plunging[who & 1] = PlungingKind::Eligible;
                        } else if he.event_name == "onRoundEnd" {
                            self.plunging = [PlungingKind::None; 2];
                            self.reset_all_usage_per_round();
                        } else if matches!(he.event_name.as_str(), "onActionPhase" | "onAction") {
                            self.pending_action_is_fast = false;
                            self.own_pending_action_is_fast = None;
                            self.pending_dice_spent = [0; 2];
                            self.post_consume_dice_len = [None; 2];
                        } else if he.event_name == "onDispose"
                            && let Some(ref mut frame) = popped
                            && let Some(mut act) = frame.active_dispose.take()
                        {
                            act.apply_ext(&mut self.extensions);
                        }
                        if self.event_depth() == 0 {
                            self.active_gen_skill = [(0, 0); 2];
                        }
                    } else {
                        let mut active_dispose: Option<ActiveDispose> = None;
                        let mut played = None;
                        let mut active_switch_who: Option<usize> = None;
                        match he.event_name.as_str() {
                            "onActionPhase" => {
                                self.pending_action_is_fast = true;
                                self.own_pending_action_is_fast = None;
                                // Kusava (`323008`, `item.gts:267`): hidden `cardPlayed` resets to 0 on `onActionPhase`.
                                let st_snap =
                                    notif.state.clone().or_else(|| self.prev_state.clone());
                                self.set_support_hidden_var(
                                    st_snap.as_ref(),
                                    None,
                                    323008,
                                    "cardPlayed",
                                    0,
                                );
                            }
                            "onBeforeAction" => {
                                self.pending_action_is_fast = true;
                                self.own_pending_action_is_fast = None;
                            }
                            "onUseSkill" => {
                                if let Some((w, sid)) =
                                    self.top_frame_mut().queued_use_skills.pop_front()
                                    && sid == 21052
                                {
                                    self.extensions.radiance_in_flux_count[w] =
                                        self.extensions.radiance_in_flux_count[w].saturating_add(1);
                                }
                            }
                            "onPlayCard" => {
                                let st_snap =
                                    notif.state.clone().or_else(|| self.prev_state.clone());
                                if let Some(pc) = self.top_frame_mut().queued_play_cards.pop_front()
                                {
                                    self.record_on_play_card_exts(pc.who, pc.ent_id, pc.def_id);
                                    played = Some(pc);
                                    // Kusava (`323008`, `item.gts:270`): hidden `cardPlayed` becomes 1 on `onPlayCard`.
                                    self.set_support_hidden_var(
                                        st_snap.as_ref(),
                                        Some(pc.who & 1),
                                        323008,
                                        "cardPlayed",
                                        1,
                                    );
                                } else {
                                    // Equip-override or non-hand playCard still triggers `onPlayCard`
                                    // (e.g. Countdown/via-select when `queued_play_cards` is empty).
                                    let turn_w = (self.tracked_turn as usize) & 1;
                                    self.extensions.lyresong_is_first[turn_w] = false;
                                    self.extensions.cold_water_play_card_count[turn_w] =
                                        self.extensions.cold_water_play_card_count[turn_w]
                                            .saturating_add(1);
                                    self.set_support_hidden_var(
                                        st_snap.as_ref(),
                                        Some(turn_w),
                                        323008,
                                        "cardPlayed",
                                        1,
                                    );
                                }
                            }
                            "onAction" => {
                                if let Some(pc) = self.pending_play_for_on_action.take() {
                                    self.record_on_action_play_card_ext(pc.who, pc.def_id);
                                }
                            }
                            "onSwitchActive" => {
                                active_switch_who =
                                    self.top_frame_mut().queued_switch_actives.pop_front();
                            }
                            "onDispose" => {
                                active_dispose =
                                    self.top_frame_mut().queued_disposes.pop_front().map(|d| {
                                        ActiveDispose {
                                            entity_id: d.entity_id,
                                            who: d.who,
                                            kind: d.kind,
                                            is_discard_or_tuning: d.is_discard_or_tuning,
                                            ext_applied: false,
                                        }
                                    });
                            }
                            "onDamageOrHeal" => {
                                // Exact `EventBatch` FIFO order (safe targets first, then defeated targets)
                                // within the current event frame — nested events push child frames so
                                // inner `onDamageOrHeal` resolves before outer without LIFO inversion.
                                if let Some(info) = self.top_frame_mut().queued_dmg_heal.pop_front()
                                {
                                    for &dt in info.elem_types.as_slice() {
                                        if !self.extensions.damage_types[info.target_owner]
                                            .as_slice()
                                            .contains(&dt)
                                        {
                                            self.extensions.damage_types[info.target_owner]
                                                .push(dt);
                                        }
                                    }
                                } else if let Some((target_who, target_pb_id)) =
                                    self.top_frame_mut().extra_same_target_dmg.pop_front()
                                    && let Some(pos) = self.phase_damage_log[target_who]
                                        .iter()
                                        .rposition(|r| r.target_pb_id == target_pb_id)
                                    && self.phase_damage_log[target_who].len()
                                        < MAX_PHASE_DAMAGE_LOG
                                {
                                    // Upstream `EventBatch` (`event_batch.ts:173-231`,
                                    // `retaim-core/src/v2/context.rs:2151-2166`) shares a single
                                    // mutable `DamageRecordDraft` across `:eventBoundary()`, so
                                    // both entries carry the merged `total_value`/`hits`/
                                    // `dmg_types_mask`/`has_reaction`, differing only in
                                    // boundary-scoped `cause_defeated` (bit 0).
                                    let mut pre = self.phase_damage_log[target_who][pos].clone();
                                    pre.flags &= !1;
                                    self.phase_damage_log[target_who].insert(pos, pre);
                                }
                            }
                            "onReaction" => {
                                // Extension 50012176 (`columbina.gts:246-258`) mutates on `onReaction`:
                                // `st.reactionCount[e.who]++` where `e.who` is victim (`target_owner`).
                                if let Some((target_owner, rx_type)) =
                                    self.top_frame_mut().queued_reactions.pop_front()
                                {
                                    self.record_lunar_reaction(rx_type, target_owner);
                                }
                            }
                            "onRoundEnd" => {
                                self.extensions.lyresong_is_first = [true, true];
                                self.extensions.cold_water_play_card_count = [0, 0];
                            }
                            _ => {}
                        }
                        self.event_stack.push(EventFrame {
                            event_name: he.event_name.clone(),
                            played,
                            active_dispose,
                            active_switch_who,
                            ..EventFrame::default()
                        });
                    }
                }
                pb::exposed_mutation::Mutation::ChangePhase(cp) => {
                    // Snapshot pre-EndPhase continuation BEFORE clearing phase logs / resetting
                    // `last_phase`, so mid-EndPhase `ChooseActive`/`SelectOption` prompts preserve
                    // all unfired `OnEndPhase` summons/effects (`ContFrame::EndPhase { step: 0 }`).
                    if cp.new_phase == pb::PhaseType::End as i32
                        && self.last_phase != pb::PhaseType::End as i32
                    {
                        self.end_phase_shadow = self.prev_state.as_ref().and_then(|prev_st| {
                            let mut g =
                                self.build_shadow_game_inner(prev_st, me, None, None, true)?;
                            self.reconcile_shadow_adventure_stages(&mut g, prev_st);
                            self.project_counters_into(&mut g, prev_st);
                            g.state.phase = PhaseKind::End;
                            g.state.players[0].declared_end = false;
                            g.state.players[1].declared_end = false;
                            g.state.players[0].can_charged = self.can_charged[0];
                            g.state.players[1].can_charged = self.can_charged[1];
                            g.state.players[0].phase_damage_log.clear();
                            g.state.players[1].phase_damage_log.clear();
                            g.state.players[0].phase_reaction_log.clear();
                            g.state.players[1].phase_reaction_log.clear();
                            if self.first_end_player <= 1 {
                                g.state.current_turn = self.first_end_player;
                            } else if let Some(fe) = first_end_in_notif {
                                g.state.current_turn = fe;
                            } else if let Some(st) = notif.state.as_ref() {
                                g.state.current_turn = st.current_turn.clamp(0, 1) as u8;
                            }
                            let end_game = GameV2::from_raw_state(reg, g.state);
                            matches!(
                                end_game.state.waiting,
                                WaitingV2::ChooseActive { is_init: false, .. }
                                    | WaitingV2::SelectOption { .. }
                                    | WaitingV2::SelectCard { .. }
                            )
                            .then(|| Box::new(end_game))
                        });
                    } else if cp.new_phase != pb::PhaseType::End as i32 {
                        self.end_phase_shadow = None;
                    }
                    // Upstream `game.ts:465` clears phase logs on EVERY `changePhase` (even `hasChange: false`).
                    self.clear_phase_logs();
                    self.reset_event_stack();
                    self.pending_play_for_on_action = None;
                    self.pending_action_is_fast = false;
                    self.own_pending_action_is_fast = None;
                    self.pending_own_play_target.clear();
                    self.active_gen_skill = [(0, 0); 2];
                    // Note: `skip_next_turn` MUST survive `End -> StepRound -> Roll -> Action`
                    // (upstream `game.ts:951`, `fresh_wind_of_freedom.test.tsx:142`).
                    if cp.new_phase == pb::PhaseType::Roll as i32
                        || cp.new_phase == pb::PhaseType::End as i32
                    {
                        self.opp_min_known_dice = [0; 8];
                    }
                    if cp.new_phase == pb::PhaseType::Roll as i32 {
                        self.roll_rerolls_used = [0; 2];
                    }
                    if matches!(
                        cp.new_phase,
                        x if x == pb::PhaseType::Roll as i32
                            || x == pb::PhaseType::End as i32
                            || x == pb::PhaseType::GameEnd as i32
                    ) {
                        self.prev_own_action_shadow = None;
                        self.phase_trigger_shadow = None;
                        self.prev_opp_turn_shadow = None;
                        self.pending_opp_skill_def_id = None;
                    }
                    self.in_action_window = false;
                    self.in_before_or_action_phase = false;
                    self.pending_dice_spent = [0; 2];
                    self.post_consume_dice_len = [None; 2];
                    self.last_phase = cp.new_phase;
                }
                pb::exposed_mutation::Mutation::SwitchTurn(_) => {
                    self.in_action_window = false;
                    self.in_before_or_action_phase = false;
                    self.pending_dice_spent = [0; 2];
                    self.post_consume_dice_len = [None; 2];
                    let prev_turn = (self.tracked_turn as usize) & 1;
                    self.reset_event_stack();
                    self.pending_action_is_fast = false;
                    self.own_pending_action_is_fast = None;
                    self.active_gen_skill = [(0, 0); 2];
                    // Upstream `game.ts:682-695` clears `skipNextTurn` when that player's turn
                    // is skipped in `actionPhase` (only when `!declaredEnd`).
                    if self.last_phase == pb::PhaseType::Action as i32
                        && !self.declared_end[prev_turn]
                        && self.skip_next_turn[prev_turn]
                    {
                        self.skip_next_turn[prev_turn] = false;
                    }
                    self.tracked_turn ^= 1;
                    if (self.tracked_turn as usize) == me {
                        self.prev_own_action_shadow = None;
                        self.phase_trigger_shadow = None;
                        self.prev_opp_turn_shadow = None;
                        self.pending_opp_skill_def_id = None;
                    }
                }
                pb::exposed_mutation::Mutation::StepRound(_) => {
                    self.in_action_window = false;
                    self.in_before_or_action_phase = false;
                    self.pending_dice_spent = [0; 2];
                    self.post_consume_dice_len = [None; 2];
                    self.opp_min_known_dice = [0; 8];
                    self.prev_own_action_shadow = None;
                    self.phase_trigger_shadow = None;
                    self.prev_opp_turn_shadow = None;
                    self.pending_opp_skill_def_id = None;
                    self.end_phase_shadow = None;
                    self.last_action_adventure_exp.clear();
                    self.pending_action_is_fast = false;
                    self.own_pending_action_is_fast = None;
                    self.active_gen_skill = [(0, 0); 2];
                    self.clear_phase_logs();
                    if self.last_round >= 1 {
                        if self.first_end_player <= 1 {
                            self.tracked_turn = self.first_end_player;
                        }
                        self.first_end_player = 255;
                        self.plunging = [PlungingKind::None; 2];
                        self.has_defeated_this_round = [false; 2];
                        self.round_skill_log = [FixedVec::new(), FixedVec::new()];
                        self.extensions.lyresong_is_first = [true, true];
                        self.extensions.cold_water_play_card_count = [0, 0];
                        self.reset_all_usage_per_round();
                    }
                    self.round_first_player = self.tracked_turn & 1;
                    self.last_round += 1;
                }
                pb::exposed_mutation::Mutation::ResetDice(rd) => {
                    let w = (rd.who as usize) & 1;
                    let prev_len = self.tracked_dice_len[w].unwrap_or_else(|| {
                        self.prev_state
                            .as_ref()
                            .and_then(|st| st.player.get(w))
                            .map_or(0, |p| p.dice.len())
                    });
                    if w != me {
                        let (sid, cid) = batch_gen_skill[w].unwrap_or(self.active_gen_skill[w]);
                        match rd.reason {
                            x if x == pb::ResetDiceReason::Roll as i32 => {
                                self.opp_min_known_dice = [0; 8];
                            }
                            x if x == pb::ResetDiceReason::ElementalTuning as i32 => {
                                if let Some(hint) = rd.conversion_target_hint
                                    && let Some(lane) = pb_dice_to_pool_lane(hint)
                                {
                                    for (l, c) in self.opp_min_known_dice.iter_mut().enumerate() {
                                        if l != lane {
                                            *c = c.saturating_sub(1);
                                        }
                                    }
                                    let cap = rd.dice.len().min(16) as u8;
                                    self.opp_min_known_dice[lane] =
                                        self.opp_min_known_dice[lane].saturating_add(1).min(cap);
                                }
                            }
                            x if x == pb::ResetDiceReason::Generate as i32 => {
                                let added = rd.dice.len().saturating_sub(prev_len).min(16) as u8;
                                if added > 0
                                    && let Some(kind) = reg.generated_dice_kind_for(sid, cid)
                                {
                                    let lane_opt = if kind
                                        == retaim_core::v2::defs::DICE_GEN_ACTIVE_ELEMENT
                                    {
                                        let st_ref =
                                            notif.state.as_ref().or(self.prev_state.as_ref());
                                        st_ref
                                            .and_then(|st| st.player.get(w))
                                            .and_then(|p| {
                                                let aid = p.active_character_id?;
                                                p.character.iter().find(|c| c.id == aid)
                                            })
                                            .and_then(|ch| reg.find_char(ch.definition_id as u32))
                                            .and_then(|ci| {
                                                let elem = retaim_core::v2::types::tag_bit::element_from_tags(
                                                    reg.characters[ci as usize].tags,
                                                ) as i32;
                                                pb_dice_to_pool_lane(elem)
                                            })
                                    } else {
                                        pb_dice_to_pool_lane(i32::from(kind))
                                    };
                                    if let Some(lane) = lane_opt {
                                        let cap = rd.dice.len().min(16) as u8;
                                        self.opp_min_known_dice[lane] = self.opp_min_known_dice
                                            [lane]
                                            .saturating_add(added)
                                            .min(cap);
                                    }
                                }
                            }
                            x if x == pb::ResetDiceReason::Convert as i32 => {
                                // Clear all previously pinned lanes so a converted die is never
                                // double-pinned alongside its old element.
                                self.opp_min_known_dice = [0; 8];
                                if !rd.dice.is_empty()
                                    && let Some(hint) = rd.conversion_target_hint
                                    && let Some(lane) = pb_dice_to_pool_lane(hint)
                                    && lane == 0
                                {
                                    let cnt = if reg.converts_all_dice_for(sid, cid) {
                                        rd.dice.len().min(16) as u8
                                    } else {
                                        1
                                    };
                                    self.opp_min_known_dice[lane] =
                                        cnt.min(rd.dice.len().min(16) as u8);
                                }
                            }
                            x if x == pb::ResetDiceReason::Consume as i32
                                || x == pb::ResetDiceReason::Absorb as i32 =>
                            {
                                let spent = prev_len.saturating_sub(rd.dice.len()).min(16) as u8;
                                for c in &mut self.opp_min_known_dice {
                                    *c = c.saturating_sub(spent);
                                }
                            }
                            _ => {
                                self.opp_min_known_dice = [0; 8];
                            }
                        }
                    }
                    if rd.reason == pb::ResetDiceReason::Consume as i32 && self.event_depth() == 0 {
                        let spent = prev_len.saturating_sub(rd.dice.len()).min(16) as u8;
                        self.pending_dice_spent[w] =
                            self.pending_dice_spent[w].saturating_add(spent).min(16);
                        self.post_consume_dice_len[w] = Some(rd.dice.len());
                    } else if rd.reason == pb::ResetDiceReason::ElementalTuning as i32
                        && let Some(hint) = rd.conversion_target_hint
                        && let Some(top) = self.entries.first_mut()
                        && top.kind == history_kind::ELEMENTAL_TUNING
                        && top.actor == w as u8
                    {
                        // Upstream emits `RemoveEntity(ElementalTuning)` BEFORE `ResetDice(hint)`,
                        // so patch the just-pushed `ELEMENTAL_TUNING` entry directly in place.
                        top.param = hint.clamp(0, 8) as u8;
                    }
                    self.tracked_dice_len[w] = Some(rd.dice.len());
                    self.prev_dice[w].clone_from(&rd.dice);
                }
                pb::exposed_mutation::Mutation::CreateCharacter(ce) => {
                    if let Some(ref ch) = ce.character {
                        let rec = self.entities.entry(ch.id).or_default();
                        rec.def_id = ch.definition_id as u32;
                    }
                }
                pb::exposed_mutation::Mutation::CreateEntity(ce) => {
                    if let Some(ref ent) = ce.entity {
                        // Upstream `eaf24efe` / `context.rs:2640`: pile-created cards initialize vars.
                        let uninit_vars = false;
                        let rec = self.entities.entry(ent.id).or_default();
                        if ent.definition_id != 0 {
                            rec.def_id = ent.definition_id as u32;
                        }
                        rec.origin = CardOrigin::Generated { uninit_vars };
                        if ce.r#where == pb::EntityArea::Hand as i32 {
                            rec.entered_round = Some(self.last_round.clamp(0, 255) as u8);
                        }
                        let w = (ce.who as usize) & 1;
                        if w != self.my_who && ce.r#where == pb::EntityArea::Hand as i32 {
                            if ent.definition_id == 0 {
                                let (sid, cid) = match batch_gen_skill[w] {
                                    Some(b) => b,
                                    None if batch_gen_skill[me].is_some() => (0, 0),
                                    None => self.active_gen_skill[w],
                                };
                                let cands = reg.generated_hand_cards_for(sid, cid);
                                if !cands.is_empty() {
                                    self.opp_hand_candidates.insert(
                                        ent.id,
                                        cands
                                            .iter()
                                            .map(|&di| reg.entities[di as usize].official_id)
                                            .collect(),
                                    );
                                }
                            } else {
                                self.opp_hand_candidates.remove(&ent.id);
                            }
                        }
                    }
                }
                pb::exposed_mutation::Mutation::TransformDefinition(td) => {
                    let old_def_id = self.entities.get(&td.entity_id).map_or(0, |r| r.def_id);
                    let new_def_id = td.new_entity_definition_id as u32;
                    if new_def_id != 0 {
                        self.opp_hand_candidates.remove(&td.entity_id);
                    }
                    let rec = self.entities.entry(td.entity_id).or_default();
                    rec.def_id = new_def_id;
                    let absorbed_elem = match new_def_id {
                        6601 => Some(1u8),
                        6602 => Some(2u8),
                        6603 => Some(3u8),
                        6604 => Some(4u8),
                        _ => None,
                    };
                    if let Some(elem) = absorbed_elem {
                        let st_ref = notif.state.as_ref().or(self.prev_state.as_ref());
                        if let Some((pi, _)) = Self::find_char_owner(st_ref, td.entity_id)
                            && !self.extensions.absorbed[pi].as_slice().contains(&elem)
                        {
                            self.extensions.absorbed[pi].push(elem);
                        }
                    }
                    // Upstream `mutation.ts:505-525` preserves `entity.variables` across
                    // `transformDefinition` and re-keys `roundSkillLog` from old -> new def id.
                    if let (Some(old_cidx), Some(new_cidx)) =
                        (reg.find_char(old_def_id), reg.find_char(new_def_id))
                    {
                        let st_ref = notif.state.as_ref().or(self.prev_state.as_ref());
                        if let Some((pi, _)) = Self::find_char_owner(st_ref, td.entity_id) {
                            let mut moved = false;
                            for entry in self.round_skill_log[pi].as_mut_slice() {
                                if entry.char_def_idx == old_cidx {
                                    entry.char_def_idx = new_cidx;
                                    moved = true;
                                }
                            }
                            if !moved && self.round_skill_log[pi].len() < MAX_ROUND_SKILL_LOG {
                                self.round_skill_log[pi].push(RoundSkillEntry {
                                    char_def_idx: new_cidx,
                                    skill_idx: INVALID_SKILL,
                                });
                            }
                        }
                    }
                }
                pb::exposed_mutation::Mutation::CreateAttachment(ca) => {
                    if let Some(ref att) = ca.attachment
                        && att.definition_id as u32 == common_id::CONDUCTIVE
                    {
                        self.att_id_to_card_id.insert(att.id, ca.master_card_id);
                        let layer = att.variable_value.unwrap_or(1).max(1);
                        self.opp_card_conductive.insert(ca.master_card_id, layer);
                    }
                }
                pb::exposed_mutation::Mutation::ModifyEntityVar(mv) => {
                    if let Some(cidx) = reg.find_char(mv.entity_definition_id as u32) {
                        let rec = self.entities.entry(mv.entity_id).or_default();
                        rec.def_id = mv.entity_definition_id as u32;
                        if let Some(vid) = reg.find_var_id(&mv.variable_name) {
                            rec.set_var(vid, mv.variable_value);
                        }
                        if mv.variable_name == "alive" && mv.variable_value == 0 {
                            let st_ref = notif.state.as_ref().or(self.prev_state.as_ref());
                            if let Some((pi, _)) = Self::find_char_owner(st_ref, mv.entity_id) {
                                self.has_defeated_this_round[pi] = true;
                                let cdef_idx = cidx;
                                let mut kept =
                                    FixedVec::<RoundSkillEntry, MAX_ROUND_SKILL_LOG>::new();
                                for &entry in self.round_skill_log[pi].as_slice() {
                                    if entry.char_def_idx != cdef_idx {
                                        kept.push(entry);
                                    }
                                }
                                self.round_skill_log[pi] = kept;
                            }
                        }
                    } else if mv.variable_name == "layer"
                        && let Some(&card_id) = self.att_id_to_card_id.get(&mv.entity_id)
                    {
                        self.opp_card_conductive
                            .insert(card_id, mv.variable_value.max(1));
                    } else if let Some(vid) = reg.find_var_id(&mv.variable_name) {
                        let rec = self.entities.entry(mv.entity_id).or_default();
                        if mv.entity_definition_id != 0 {
                            rec.def_id = mv.entity_definition_id as u32;
                        }
                        rec.set_var(vid, mv.variable_value);
                    }
                }
                pb::exposed_mutation::Mutation::ResetVariables(rv) => {
                    let rec = self.entities.entry(rv.entity_id).or_default();
                    let def_id = if rv.entity_definition_id != 0 {
                        rv.entity_definition_id as u32
                    } else {
                        rec.def_id
                    };
                    rec.def_id = def_id;
                    rec.clear_usage_per_round(def_id);
                }
                pb::exposed_mutation::Mutation::SkillUsed(sk) => {
                    let w = (sk.who as usize) & 1;
                    let sid = sk.skill_definition_id as u32;
                    let cid = sk.caller_definition_id as u32;
                    // Exact `onDispose` extension timing (`skill_resolver.ts:255-271`):
                    // (a) disposed entity's own `selfDispose` skills -> (b) Extensions -> (c) other
                    // board entities' `on entityDispose`. Apply extension as soon as another entity
                    // begins its `on entityDispose` skill at this exact `onDispose` frame depth.
                    if let Some(top) = self.event_stack.last_mut()
                        && top.event_name == "onDispose"
                        && let Some(ref mut act) = top.active_dispose
                        && !act.ext_applied
                        && sk.caller_id != act.entity_id
                    {
                        act.apply_ext(&mut self.extensions);
                    }
                    if cid != 0 {
                        self.last_skill_caller_def[w] = cid;
                    }
                    self.active_gen_skill[w] = (sid, cid);
                    // Candace Burst (12073) refreshes 112073 in place without emitting ResetVariables.
                    if sid == 12073
                        && let Some(p_st) = notif
                            .state
                            .as_ref()
                            .or(self.prev_state.as_ref())
                            .and_then(|s| s.player.get(w))
                    {
                        for cs in p_st
                            .combat_status
                            .iter()
                            .filter(|cs| cs.definition_id == 112073)
                        {
                            if let Some(rec) = self.entities.get_mut(&cs.id) {
                                rec.clear_usage_per_round(112073);
                            }
                        }
                    }

                    if cid == 303183 && sk.triggered_on.as_deref() == Some("onPlayCard") {
                        // The follow-up can be refreshed without CreateEntity. An
                        // unknown inner play must never inherit the outer card.
                        let card = self
                            .event_stack
                            .iter()
                            .rev()
                            .find(|f| f.event_name == "onPlayCard")
                            .and_then(|f| f.played)
                            .filter(|p| p.who == w && p.def_id != 0);
                        if let Some(e) = notif
                            .state
                            .as_ref()
                            .or(self.prev_state.as_ref())
                            .and_then(|s| s.player.get(w))
                            .and_then(|p| {
                                p.combat_status.iter().find(|e| e.definition_id == 303184)
                            })
                        {
                            self.counters
                                .played_card(e.id, card.map(|p| p.def_id as i32));
                        }
                    }
                    if cid == 115171
                        && sk.triggered_on.as_deref() == Some("onUseSkill")
                        && let Some(frame) = self.event_stack.last_mut()
                        && frame.event_name == "onUseSkill"
                        && !frame.counted_normals.contains(&sk.caller_id)
                    {
                        frame.counted_normals.push(sk.caller_id);
                        self.counters.normal_pair(sk.caller_id);
                    }

                    // `cards/support/ally.gts`: Chef Mao's two onPlayCard skills
                    // share a wire ID and food predicate. Once the chain closes,
                    // its once-per-game draw has been spent even if no card was
                    // found. Dunyarzad's discount (modifyAction2) is unrelated.
                    if matches!(cid, 322005 | 322016)
                        && sid == cid
                        && sk.caller_id != 0
                        && sk.triggered_on.as_deref() == Some("onPlayCard")
                        && !modified_vars_in_notif.contains(&(sk.caller_id, VAR_USAGE))
                        && let Some(frame) = self.event_stack.last_mut()
                        && frame.event_name == "onPlayCard"
                    {
                        frame.pending_support_usage.push((sk.caller_id, cid));
                    }

                    // Track hidden `AUTO_DEC_USAGE_PER_ROUND` decrements for non-character entities
                    // (upstream `io.ts:408-414` suppresses `ModifyEntityVar` for non-visible vars).
                    if sk.caller_id != 0
                        && cid != 0
                        && let Some(eidx) = reg.find_entity(cid)
                    {
                        let ed = &reg.entities[eidx as usize];
                        let mut matched = 0usize;
                        let mut all_agree = true;
                        let mut agreed: Option<(bool, u8)> = None;
                        let mut hidden_usage = true;
                        for &sidx in ed.skills {
                            let sdef = &reg.skills[sidx as usize];
                            if sdef.official_id == sid
                                && sdef.builtin != BuiltinSkill::DisposeOnMasterDefeated
                                && pb_triggered_on_matches(
                                    sk.triggered_on.as_deref(),
                                    sdef.trigger_on,
                                )
                            {
                                matched += 1;
                                hidden_usage &= sdef.flags & skill_flag::AUTO_DEC_USAGE != 0
                                    && sdef.usage_var == VAR_USAGE;
                                let sig = (
                                    (sdef.flags & skill_flag::AUTO_DEC_USAGE_PER_ROUND) != 0,
                                    sdef.usage_per_round_var,
                                );
                                match agreed {
                                    None => agreed = Some(sig),
                                    Some(prev) if prev != sig => all_agree = false,
                                    Some(_) => {}
                                }
                            }
                        }
                        // For non-round usage, require every matching subskill to
                        // agree. Ambiguous support latches resolve at frame close.
                        if matched > 0
                            && hidden_usage
                            && ed.visible_var != VAR_USAGE
                            && !matches!(cid, 322005 | 322016)
                            && sk.skill_type != pb::SkillType::TriggeredFromItsAttachment as i32
                            && !modified_vars_in_notif.contains(&(sk.caller_id, VAR_USAGE))
                            && let Some(vc) = ed.var_configs.iter().find(|v| v.var_id == VAR_USAGE)
                            && let Some(rec) = self.entities.get_mut(&sk.caller_id)
                            && rec.def_id == cid
                        {
                            let current = rec
                                .vars
                                .iter()
                                .find(|v| v.0 == VAR_USAGE)
                                .map_or(vc.initial, |v| v.1);
                            rec.set_var(
                                VAR_USAGE,
                                current.saturating_sub(1).max(0).clamp(vc.lower, vc.upper),
                            );
                        }
                        if matched > 0
                            && all_agree
                            && let Some((true, uv)) = agreed
                            && uv != u8::MAX
                            && uv != ed.visible_var
                            && !modified_vars_in_notif.contains(&(sk.caller_id, uv))
                            && let Some(vc) = ed.var_configs.iter().find(|vc| vc.var_id == uv)
                        {
                            let rec = self.entities.entry(sk.caller_id).or_default();
                            rec.def_id = cid;
                            let cur = rec
                                .vars
                                .iter()
                                .find(|(k, _)| *k == uv)
                                .map_or(vc.initial, |&(_, v)| v);
                            rec.set_var(uv, (cur - 1).clamp(vc.lower, vc.upper));
                        }
                    }

                    // Exact extension updates triggered by SkillUsedEM
                    if sid == 11013 {
                        self.extensions.frostflake_used[w] = true;
                    } else if sid == 11083 {
                        let st_ref = notif.state.as_ref().or(self.prev_state.as_ref());
                        let has_talent = st_ref
                            .and_then(|st| st.player.get(w))
                            .and_then(|p| p.character.iter().find(|c| c.id == sk.caller_id))
                            .is_some_and(|ch| ch.entity.iter().any(|e| e.definition_id == 211081));
                        if has_talent && self.extensions.rite_of_resurrection_count[w] < 2 {
                            self.extensions.rite_of_resurrection_count[w] += 1;
                        }
                    }

                    // Exact `continue_next_turn` (`skip_next_turn[w ^ 1] = true`) skill triggers
                    if (cid == 300002 && sk.triggered_on.as_deref() == Some("onDamageOrHeal"))
                        || ((sid == 1131551
                            || (cid == 115132 && sk.triggered_on.as_deref() == Some("onUseSkill")))
                            && !self.declared_end[w ^ 1])
                    {
                        self.skip_next_turn[w ^ 1] = true;
                    }

                    if matches!(
                        sk.triggered_on.as_deref(),
                        Some("onBeforeAction" | "onActionPhase" | "replaceAction")
                    ) {
                        self.in_before_or_action_phase = true;
                        self.in_action_window = false;
                    }
                    let is_init_trigger =
                        matches!(sk.triggered_on.as_deref(), None | Some("initiative"));
                    let is_active_cast = is_init_trigger
                        && matches!(
                            sk.skill_type,
                            x if x == pb::SkillType::Normal as i32
                                || x == pb::SkillType::Elemental as i32
                                || x == pb::SkillType::Burst as i32
                                || x == pb::SkillType::Technique as i32
                        );
                    if is_active_cast || sid == 21052 {
                        self.top_frame_mut().queued_use_skills.push_back((w, sid));
                    }
                    if is_active_cast {
                        let sidx_opt = reg.find_skill(sid, 0);
                        let def_idx = sidx_opt.unwrap_or(INVALID_DEF);
                        let is_tech = sk.skill_type == pb::SkillType::Technique as i32;
                        if self.event_depth() == 0 {
                            let own_fast = if w == me {
                                self.own_pending_action_is_fast.take()
                            } else {
                                None
                            };
                            self.pending_action_is_fast = own_fast.unwrap_or_else(|| {
                                sidx_opt
                                    .and_then(|si| reg.skills[si as usize].init_cfg)
                                    .is_some_and(|ic| ic.should_fast)
                            });
                        }
                        if !is_tech {
                            // Upstream `skill_resolver.ts:115-124` updates `plungingStatus`
                            // immediately after committing `skillUsedMutation` (BEFORE `onUseSkill`
                            // and `onSwitchActive` listeners run, so Sethos `14132`'s internal
                            // `SwitchActive` still leaves `plungingStatus = Eligible`).
                            self.plunging[w] = if self.plunging[w] == PlungingKind::Eligible {
                                PlungingKind::Consumed
                            } else {
                                PlungingKind::None
                            };
                        }
                        let st_ref = notif.state.as_ref().or(self.prev_state.as_ref());
                        let active_cidx = st_ref
                            .and_then(|st| st.player.get(w))
                            .and_then(|p| {
                                p.active_character_id
                                    .and_then(|aid| p.character.iter().find(|c| c.id == aid))
                            })
                            .and_then(|ch| reg.find_char(ch.definition_id as u32));
                        let log_cidx = reg.find_char(cid).or(active_cidx);
                        if !is_tech
                            && let Some(cidx) = log_cidx
                            && let Some(sidx) = sidx_opt
                        {
                            self.round_skill_log[w].push(RoundSkillEntry {
                                char_def_idx: cidx,
                                skill_idx: sidx,
                            });
                        }
                        let is_visible = sidx_opt.is_none_or(|si| {
                            reg.skills[si as usize].init_cfg.is_none_or(|ic| !ic.hidden)
                        });
                        if self.event_depth() == 0 && is_visible {
                            let param = if is_tech {
                                4u8
                            } else {
                                log_cidx
                                    .and_then(|cidx| {
                                        let mut vs = 0u8;
                                        for &sidx in reg.characters[cidx as usize].declared_skills {
                                            let sdef = &reg.skills[sidx as usize];
                                            if sdef.trigger_on == TriggerOn::Initiative
                                                && sdef.init_cfg.is_some_and(|ic| !ic.hidden)
                                            {
                                                if sdef.official_id == sid {
                                                    return Some(vs);
                                                }
                                                vs += 1;
                                            }
                                        }
                                        None
                                    })
                                    .unwrap_or(0)
                            };
                            let post_pay_dice = self.post_consume_dice_len[w]
                                .take()
                                .unwrap_or(self.tracked_dice_len[w].unwrap_or(0));
                            let meta = (post_pay_dice.min(16) as u8)
                                | if self.declared_end[w ^ 1] {
                                    HistoryEntry::META_OPP_DECLARED_END
                                } else {
                                    0
                                }
                                | if notif_action_ko {
                                    HistoryEntry::META_CAUSED_KO
                                } else {
                                    0
                                };
                            self.in_action_window = true;
                            self.in_before_or_action_phase = false;
                            self.push_entry(HistoryEntry {
                                kind: history_kind::USE_SKILL,
                                actor: w as u8,
                                def_idx,
                                param,
                                dice_spent: self.pending_dice_spent[w],
                                round: self.last_round.clamp(0, 255) as u8,
                                meta,
                            });
                            self.pending_dice_spent[w] = 0;
                        }
                    }
                }
                pb::exposed_mutation::Mutation::SwitchActive(sw) => {
                    let w = (sw.who as usize) & 1;
                    // Advance End-Phase continuation shadow when a defeated character is replaced.
                    if self.last_phase == pb::PhaseType::End as i32
                        && self.end_phase_shadow.as_ref().is_some_and(|eg| {
                            matches!(
                                eg.state.waiting,
                                WaitingV2::ChooseActive { who, is_init: false } if who as usize == w
                            )
                        })
                        && let Some(mut end_game) = self.end_phase_shadow.take()
                    {
                        let slot_opt = notif
                            .state
                            .as_ref()
                            .or(self.prev_state.as_ref())
                            .and_then(|st| st.player.get(w))
                            .and_then(|p| {
                                p.character
                                    .iter()
                                    .position(|c| sw.character_id != 0 && c.id == sw.character_id)
                                    .or_else(|| {
                                        p.character.iter().position(|c| {
                                            c.definition_id == sw.character_definition_id
                                        })
                                    })
                            })
                            .filter(|&s| s < 3);
                        if let Some(slot) = slot_opt
                            && (end_game.legal_action_bits(reg) & (1u128 << slot)) != 0
                        {
                            let _ = end_game.step_rl(reg, Action::ChooseActive(slot as u8));
                            if end_game.state.phase == PhaseKind::End
                                && matches!(
                                    end_game.state.waiting,
                                    WaitingV2::ChooseActive { is_init: false, .. }
                                        | WaitingV2::SelectOption { .. }
                                        | WaitingV2::SelectCard { .. }
                                )
                            {
                                self.end_phase_shadow = Some(end_game);
                            }
                        }
                    }
                    // Deferred to closing `onSwitchActive` frame (`skill_resolver.ts:583-589`).
                    self.top_frame_mut().queued_switch_actives.push_back(w);
                    if sw.from_action != pb::SwitchActiveFromAction::None as i32 {
                        if self.event_depth() == 0 {
                            let own_fast = if w == me {
                                self.own_pending_action_is_fast.take()
                            } else {
                                None
                            };
                            self.pending_action_is_fast = own_fast.unwrap_or(
                                sw.from_action == pb::SwitchActiveFromAction::Fast as i32,
                            );
                        }
                        let def_idx = reg
                            .find_char(sw.character_definition_id as u32)
                            .unwrap_or(INVALID_DEF);
                        let param = notif
                            .state
                            .as_ref()
                            .or(self.prev_state.as_ref())
                            .and_then(|st| st.player.get(w))
                            .and_then(|p| {
                                p.character
                                    .iter()
                                    .position(|c| sw.character_id != 0 && c.id == sw.character_id)
                                    .or_else(|| {
                                        p.character.iter().position(|c| {
                                            c.definition_id == sw.character_definition_id
                                        })
                                    })
                            })
                            .unwrap_or(0) as u8;
                        let post_pay_dice = self.post_consume_dice_len[w]
                            .take()
                            .unwrap_or(self.tracked_dice_len[w].unwrap_or(0));
                        let meta = (post_pay_dice.min(16) as u8)
                            | if self.declared_end[w ^ 1] {
                                HistoryEntry::META_OPP_DECLARED_END
                            } else {
                                0
                            }
                            | if notif_action_ko {
                                HistoryEntry::META_CAUSED_KO
                            } else {
                                0
                            };
                        self.in_action_window = true;
                        self.in_before_or_action_phase = false;
                        self.push_entry(HistoryEntry {
                            kind: history_kind::SWITCH_ACTIVE,
                            actor: w as u8,
                            def_idx,
                            param,
                            dice_spent: self.pending_dice_spent[w],
                            round: self.last_round.clamp(0, 255) as u8,
                            meta,
                        });
                        self.pending_dice_spent[w] = 0;
                    }
                }
                pb::exposed_mutation::Mutation::RerollDone(rd) => {
                    if self.last_phase == pb::PhaseType::Roll as i32 {
                        let w = (rd.who as usize) & 1;
                        // Upstream always masks `count = 0` for the opponent, so only treat
                        // `count == 0` as "kept all / done rerolling" for our own seat.
                        if w == me && rd.count == 0 {
                            self.roll_rerolls_used[w] = u8::MAX;
                        } else {
                            self.roll_rerolls_used[w] = self.roll_rerolls_used[w].saturating_add(1);
                        }
                    }
                }
                pb::exposed_mutation::Mutation::SwitchHandsDone(sh) => {
                    let w = (sh.who as usize) & 1;
                    self.switch_hands_done[w] = true;
                    if self.last_phase == pb::PhaseType::InitHands as i32 {
                        self.init_mulligan_count[w] = sh.count.min(5) as u8;
                    }
                    if w != me {
                        self.opp_switch_hands_done = true;
                    }
                }
                pb::exposed_mutation::Mutation::ChooseActiveDone(_) => {
                    // Upstream `primitive_operations.ts:1129` only sets `PlungingStatus.ELIGIBLE`
                    // inside `switchActive` (`SwitchActiveEM`), never on `ChooseActiveDone`
                    // (e.g., `InitActives`).
                }
                pb::exposed_mutation::Mutation::SelectCardDone(sc) => {
                    let w = (sc.who as usize) & 1;
                    if w != me
                        && self.last_phase == pb::PhaseType::End as i32
                        && self.end_phase_shadow.as_ref().is_some_and(|eg| {
                            matches!(
                                eg.state.waiting,
                                WaitingV2::SelectCard { who, .. } if who as usize == w
                            )
                        })
                        && let Some(mut end_game) = self.end_phase_shadow.take()
                        && let WaitingV2::SelectCard {
                            candidates, count, ..
                        } = end_game.state.waiting
                        && let Some(sel_def) = reg.find_entity(sc.selected_definition_id as u32)
                        && let Some(pick_idx) = candidates[..(count as usize).min(candidates.len())]
                            .iter()
                            .position(|&c| c == sel_def)
                    {
                        let _ = end_game.step_rl(reg, Action::SelectChoice(pick_idx as u8));
                        if end_game.state.phase == PhaseKind::End
                            && matches!(
                                end_game.state.waiting,
                                WaitingV2::ChooseActive { is_init: false, .. }
                                    | WaitingV2::SelectOption { .. }
                                    | WaitingV2::SelectCard { .. }
                            )
                        {
                            self.end_phase_shadow = Some(end_game);
                        }
                    }
                }
                pb::exposed_mutation::Mutation::SelectOptionDone(so) => {
                    let w = (so.who as usize) & 1;
                    if w != me
                        && self.last_phase == pb::PhaseType::End as i32
                        && let Some(sel_idx) = so.selected_index
                        && sel_idx >= 0
                        && self.end_phase_shadow.as_ref().is_some_and(|eg| {
                            matches!(
                                eg.state.waiting,
                                WaitingV2::SelectOption { who, count }
                                    if who as usize == w && (sel_idx as u8) < count
                            )
                        })
                        && let Some(mut end_game) = self.end_phase_shadow.take()
                    {
                        let _ = end_game.step_rl(reg, Action::SelectChoice(sel_idx as u8));
                        if end_game.state.phase == PhaseKind::End
                            && matches!(
                                end_game.state.waiting,
                                WaitingV2::ChooseActive { is_init: false, .. }
                                    | WaitingV2::SelectOption { .. }
                                    | WaitingV2::SelectCard { .. }
                            )
                        {
                            self.end_phase_shadow = Some(end_game);
                        }
                    }
                }
                pb::exposed_mutation::Mutation::RemoveEntity(rem) => {
                    let w = (rem.who as usize) & 1;
                    let ent_id = rem.entity.as_ref().map_or(0, |e| e.id);
                    let did = rem.entity.as_ref().map_or(0, |e| e.definition_id as u32);
                    if ent_id != 0 {
                        self.opp_hand_candidates.remove(&ent_id);
                        if rem.r#where == pb::EntityArea::Hand as i32
                            && self.init_slot0_pb_id[w] == Some(ent_id)
                        {
                            self.init_slot0_pb_id[w] = None;
                        }
                    }
                    let prev_origin = if ent_id != 0 {
                        self.entities
                            .get(&ent_id)
                            .map_or(CardOrigin::Unknown, |r| r.origin)
                    } else {
                        CardOrigin::Unknown
                    };
                    let is_non_initial = matches!(
                        prev_origin,
                        CardOrigin::Generated { .. }
                            | CardOrigin::StolenFromOther
                            | CardOrigin::ReturnedGeneratedToInitial
                    );
                    let eff_def_id = if did != 0 {
                        did
                    } else {
                        self.entities.get(&ent_id).map_or(0, |r| r.def_id)
                    };
                    let ent_kind_opt = reg
                        .find_entity(eff_def_id)
                        .map(|di| reg.entities[di as usize].kind);
                    let is_support_play_overflow = rem.reason
                        == pb::RemoveEntityReason::Overflow as i32
                        && rem.r#where == pb::EntityArea::Hand as i32
                        && !inserted_to_hand_in_notif.contains(&ent_id)
                        && (ent_kind_opt.is_none() || ent_kind_opt == Some(EntityKind::Support));
                    if is_support_play_overflow {
                        if w == me && did != 0 && !is_non_initial {
                            self.legacy_my_spent_cards.push(did);
                            self.own_deck.record_initial_seen(ent_id, did, prev_origin);
                        } else if w != me && !is_non_initial {
                            if did != 0 {
                                self.record_opp_initial_seen(ent_id, did);
                            } else {
                                self.record_opp_hidden_removed(ent_id, prev_origin);
                            }
                        }
                        let def_idx = reg.find_entity(eff_def_id).unwrap_or(INVALID_DEF);
                        self.record_public_played_bucket(w, def_idx);
                        let pc_info = PlayCardInfo {
                            who: w,
                            ent_id,
                            def_id: eff_def_id,
                        };
                        self.top_frame_mut().queued_play_cards.push_back(pc_info);
                        if self.event_depth() == 0 {
                            let own_fast = if w == me {
                                self.own_pending_action_is_fast.take()
                            } else {
                                None
                            };
                            self.pending_action_is_fast = own_fast.unwrap_or_else(|| {
                                reg.find_entity(eff_def_id)
                                    .map(|di| reg.entities[di as usize].play_skill)
                                    .filter(|&si| si != INVALID_SKILL)
                                    .and_then(|si| reg.skills[si as usize].init_cfg)
                                    .is_some_and(|ic| ic.should_fast)
                            });
                            self.pending_play_for_on_action = Some(pc_info);
                            let param = if w == me {
                                self.take_pending_own_play_target(ent_id).unwrap_or(0)
                            } else {
                                0
                            };
                            let post_pay_dice = self.post_consume_dice_len[w]
                                .take()
                                .unwrap_or(self.tracked_dice_len[w].unwrap_or(0));
                            let meta = (post_pay_dice.min(16) as u8)
                                | if self.declared_end[w ^ 1] {
                                    HistoryEntry::META_OPP_DECLARED_END
                                } else {
                                    0
                                }
                                | if notif_action_ko {
                                    HistoryEntry::META_CAUSED_KO
                                } else {
                                    0
                                };
                            self.in_action_window = true;
                            self.in_before_or_action_phase = false;
                            self.push_entry(HistoryEntry {
                                kind: history_kind::PLAY_CARD,
                                actor: w as u8,
                                def_idx,
                                param,
                                dice_spent: self.pending_dice_spent[w],
                                round: self.last_round.clamp(0, 255) as u8,
                                meta,
                            });
                            self.pending_dice_spent[w] = 0;
                        }
                    }
                    let enqueues_on_dispose = matches!(
                        rem.reason,
                        x if x == pb::RemoveEntityReason::Unspecified as i32
                            || x == pb::RemoveEntityReason::TargetOfSupportPlayed as i32
                            || x == pb::RemoveEntityReason::Discarded as i32
                            || x == pb::RemoveEntityReason::ElementalTuning as i32
                            || x == pb::RemoveEntityReason::EquipmentReplaced as i32
                            || x == pb::RemoveEntityReason::EventCardPlayed as i32
                            || x == pb::RemoveEntityReason::EventCardDrawn as i32
                    ) || is_support_play_overflow;
                    if enqueues_on_dispose {
                        let kind = ent_kind_opt.unwrap_or(
                            if is_support_play_overflow
                                || rem.r#where == pb::EntityArea::Support as i32
                            {
                                EntityKind::Support
                            } else if rem.r#where == pb::EntityArea::Summon as i32 {
                                EntityKind::Summon
                            } else {
                                EntityKind::EventCard
                            },
                        );
                        let is_discard_or_tuning = rem.reason
                            == pb::RemoveEntityReason::Discarded as i32
                            || rem.reason == pb::RemoveEntityReason::ElementalTuning as i32;
                        self.top_frame_mut().queued_disposes.push_back(DisposeInfo {
                            entity_id: ent_id,
                            who: w,
                            kind,
                            is_discard_or_tuning,
                        });
                    }
                    if rem.reason == pb::RemoveEntityReason::ElementalTuning as i32 {
                        self.tuned_count[w] = self.tuned_count[w].saturating_add(1);
                        if self.event_depth() == 0 {
                            let own_fast = if w == me {
                                self.own_pending_action_is_fast.take()
                            } else {
                                None
                            };
                            self.pending_action_is_fast = own_fast.unwrap_or(true);
                        }
                        let def_idx = if w == me {
                            if did != 0 && !is_non_initial {
                                self.legacy_my_spent_cards.push(did);
                                self.own_deck.record_initial_seen(ent_id, did, prev_origin);
                            }
                            reg.find_entity(did).unwrap_or(INVALID_DEF)
                        } else {
                            // Never leak opponent tuned card IDs into history or seen counts.
                            self.record_opp_hidden_removed(ent_id, prev_origin);
                            INVALID_DEF
                        };
                        let meta = (self.tracked_dice_len[w].unwrap_or(0).min(16) as u8)
                            | if self.declared_end[w ^ 1] {
                                HistoryEntry::META_OPP_DECLARED_END
                            } else {
                                0
                            }
                            | if notif_action_ko {
                                HistoryEntry::META_CAUSED_KO
                            } else {
                                0
                            };
                        self.in_action_window = true;
                        self.in_before_or_action_phase = false;
                        self.push_entry(HistoryEntry {
                            kind: history_kind::ELEMENTAL_TUNING,
                            actor: w as u8,
                            def_idx,
                            param: 0,
                            dice_spent: 1,
                            round: self.last_round.clamp(0, 255) as u8,
                            meta,
                        });
                        self.pending_dice_spent[w] = 0;
                        self.post_consume_dice_len[w] = None;
                    } else if matches!(
                        rem.reason,
                        x if x == pb::RemoveEntityReason::EventCardPlayed as i32
                            || x == pb::RemoveEntityReason::EventCardPlayNoEffect as i32
                    ) {
                        if w == me && did != 0 && !is_non_initial {
                            self.legacy_my_spent_cards.push(did);
                            self.own_deck.record_initial_seen(ent_id, did, prev_origin);
                        } else if w != me && !is_non_initial {
                            if did != 0 {
                                self.record_opp_initial_seen(ent_id, did);
                            } else {
                                self.record_opp_hidden_removed(ent_id, prev_origin);
                            }
                        }
                        let def_idx = reg.find_entity(did).unwrap_or(INVALID_DEF);
                        self.record_public_played_bucket(w, def_idx);
                        if self.event_depth() == 0 {
                            let st_snap = if notif.state.is_some() {
                                None
                            } else {
                                self.prev_state.clone()
                            };
                            self.set_support_hidden_var(
                                notif.state.as_ref().or(st_snap.as_ref()),
                                Some(w & 1),
                                323008,
                                "cardPlayed",
                                1,
                            );
                        }
                        let pc_info = PlayCardInfo {
                            who: w,
                            ent_id,
                            def_id: did,
                        };
                        self.top_frame_mut().queued_play_cards.push_back(pc_info);
                        if self.event_depth() == 0 {
                            let own_fast = if w == me {
                                self.own_pending_action_is_fast.take()
                            } else {
                                None
                            };
                            self.pending_action_is_fast = own_fast.unwrap_or_else(|| {
                                reg.find_entity(did)
                                    .map(|di| reg.entities[di as usize].play_skill)
                                    .filter(|&si| si != INVALID_SKILL)
                                    .and_then(|si| reg.skills[si as usize].init_cfg)
                                    .is_some_and(|ic| ic.should_fast)
                            });
                            self.pending_play_for_on_action = Some(pc_info);
                            let param = if w == me {
                                self.take_pending_own_play_target(ent_id).unwrap_or(0)
                            } else {
                                0
                            };
                            let post_pay_dice = self.post_consume_dice_len[w]
                                .take()
                                .unwrap_or(self.tracked_dice_len[w].unwrap_or(0));
                            let meta = (post_pay_dice.min(16) as u8)
                                | if self.declared_end[w ^ 1] {
                                    HistoryEntry::META_OPP_DECLARED_END
                                } else {
                                    0
                                }
                                | if notif_action_ko {
                                    HistoryEntry::META_CAUSED_KO
                                } else {
                                    0
                                };
                            self.in_action_window = true;
                            self.in_before_or_action_phase = false;
                            self.push_entry(HistoryEntry {
                                kind: history_kind::PLAY_CARD,
                                actor: w as u8,
                                def_idx,
                                param,
                                dice_spent: self.pending_dice_spent[w],
                                round: self.last_round.clamp(0, 255) as u8,
                                meta,
                            });
                            self.pending_dice_spent[w] = 0;
                        }
                    } else if rem.reason == pb::RemoveEntityReason::EquipOverridden as i32
                        && rem.r#where == pb::EntityArea::Hand as i32
                    {
                        // Upstream `primitive_operations.ts:814-819`: same-def equipment override
                        // discards the NEW card from Hand via `EquipOverridden` (committed PlayCard).
                        // `EquipmentReplaced` on Character is the OLD equipment and MUST NOT count.
                        // Talent/equipment overrides emit RemoveEntity(EquipOverridden) with the
                        // hand card's ID (no target character ID). Only clear when unambiguous (exactly 1 match).
                        if did != 0
                            && let Some(p_st) = notif
                                .state
                                .as_ref()
                                .or(self.prev_state.as_ref())
                                .and_then(|s| s.player.get(w))
                        {
                            let mut matches = p_st
                                .character
                                .iter()
                                .flat_map(|c| &c.entity)
                                .filter(|eq| eq.definition_id == did as i32);
                            if let Some(eq) = matches.next()
                                && matches.next().is_none()
                                && let Some(rec) = self.entities.get_mut(&eq.id)
                            {
                                rec.clear_usage_per_round(did);
                            }
                        }
                        if w == me && did != 0 && !is_non_initial {
                            self.legacy_my_spent_cards.push(did);
                            self.own_deck.record_initial_seen(ent_id, did, prev_origin);
                        } else if w != me && !is_non_initial {
                            if did != 0 {
                                self.record_opp_initial_seen(ent_id, did);
                            } else {
                                self.record_opp_hidden_removed(ent_id, prev_origin);
                            }
                        }
                        let def_idx = reg.find_entity(did).unwrap_or(INVALID_DEF);
                        self.record_public_played_bucket(w, def_idx);
                        let pc_info = PlayCardInfo {
                            who: w,
                            ent_id,
                            def_id: did,
                        };
                        self.top_frame_mut().queued_play_cards.push_back(pc_info);
                        if self.event_depth() == 0 {
                            let own_fast = if w == me {
                                self.own_pending_action_is_fast.take()
                            } else {
                                None
                            };
                            self.pending_action_is_fast = own_fast.unwrap_or_else(|| {
                                reg.find_entity(did)
                                    .map(|di| reg.entities[di as usize].play_skill)
                                    .filter(|&si| si != INVALID_SKILL)
                                    .and_then(|si| reg.skills[si as usize].init_cfg)
                                    .is_some_and(|ic| ic.should_fast)
                            });
                            self.pending_play_for_on_action = Some(pc_info);
                            let param = if w == me {
                                self.take_pending_own_play_target(ent_id).unwrap_or(0)
                            } else {
                                0
                            };
                            let post_pay_dice = self.post_consume_dice_len[w]
                                .take()
                                .unwrap_or(self.tracked_dice_len[w].unwrap_or(0));
                            let meta = (post_pay_dice.min(16) as u8)
                                | if self.declared_end[w ^ 1] {
                                    HistoryEntry::META_OPP_DECLARED_END
                                } else {
                                    0
                                }
                                | if notif_action_ko {
                                    HistoryEntry::META_CAUSED_KO
                                } else {
                                    0
                                };
                            self.in_action_window = true;
                            self.in_before_or_action_phase = false;
                            self.push_entry(HistoryEntry {
                                kind: history_kind::PLAY_CARD,
                                actor: w as u8,
                                def_idx,
                                param,
                                dice_spent: self.pending_dice_spent[w],
                                round: self.last_round.clamp(0, 255) as u8,
                                meta,
                            });
                            self.pending_dice_spent[w] = 0;
                        }
                    } else if !is_support_play_overflow
                        && w == me
                        && did != 0
                        && !is_non_initial
                        && matches!(
                            rem.r#where,
                            x if x == pb::EntityArea::Hand as i32
                                || x == pb::EntityArea::Support as i32
                                || x == pb::EntityArea::Character as i32
                                || x == pb::EntityArea::Pile as i32
                        )
                        && (rem.r#where != pb::EntityArea::Hand as i32
                            || matches!(
                                rem.reason,
                                x if x == pb::RemoveEntityReason::Discarded as i32
                                    || x == pb::RemoveEntityReason::Overflow as i32
                                    || x == pb::RemoveEntityReason::EventCardDrawn as i32
                            ))
                    {
                        self.legacy_my_spent_cards.push(did);
                        self.own_deck.record_initial_seen(ent_id, did, prev_origin);
                    } else if !is_support_play_overflow && w != me && !is_non_initial {
                        if matches!(
                            rem.r#where,
                            x if x == pb::EntityArea::Hand as i32
                                || x == pb::EntityArea::Pile as i32
                        ) && matches!(
                            rem.reason,
                            x if x == pb::RemoveEntityReason::Discarded as i32
                                || x == pb::RemoveEntityReason::Overflow as i32
                                || x == pb::RemoveEntityReason::EventCardDrawn as i32
                                || x == pb::RemoveEntityReason::SelectedCardNotPlayed as i32
                                || x == pb::RemoveEntityReason::Unspecified as i32
                        ) {
                            if did != 0 {
                                self.record_opp_initial_seen(ent_id, did);
                            } else {
                                self.record_opp_hidden_removed(ent_id, prev_origin);
                            }
                        } else if did != 0
                            && matches!(
                                rem.r#where,
                                x if x == pb::EntityArea::Support as i32
                                    || x == pb::EntityArea::Character as i32
                            )
                            && reg.find_entity(did).is_some_and(|di| {
                                is_obtainable_action_card(&reg.entities[di as usize])
                            })
                        {
                            self.record_opp_initial_seen(ent_id, did);
                        }
                    }
                }
                pb::exposed_mutation::Mutation::MoveEntity(mv) => {
                    let from_w = (mv.from_who as usize) & 1;
                    let to_w = (mv.to_who as usize) & 1;
                    let did = mv.entity.as_ref().map_or(0, |e| e.definition_id as u32);
                    let ent_id = mv.entity.as_ref().map_or(0, |e| e.id);
                    let prev_origin = if ent_id != 0 {
                        self.entities
                            .get(&ent_id)
                            .map_or(CardOrigin::Unknown, |r| r.origin)
                    } else {
                        CardOrigin::Unknown
                    };
                    let is_non_initial = matches!(
                        prev_origin,
                        CardOrigin::Generated { .. }
                            | CardOrigin::StolenFromOther
                            | CardOrigin::ReturnedGeneratedToInitial
                    );
                    if ent_id != 0 {
                        let rec = self.entities.entry(ent_id).or_default();
                        if did != 0 {
                            rec.def_id = did;
                        }
                        if mv.from_where == pb::EntityArea::Hand as i32
                            && (mv.to_where != pb::EntityArea::Hand as i32 || from_w != to_w)
                            && self.init_slot0_pb_id[from_w] == Some(ent_id)
                        {
                            self.init_slot0_pb_id[from_w] = None;
                        }
                        if mv.to_where != pb::EntityArea::Hand as i32 {
                            rec.is_revealed = false;
                            if to_w != me && mv.to_where == pb::EntityArea::Pile as i32 {
                                rec.def_id = 0;
                            }
                            if mv.from_where == pb::EntityArea::Hand as i32 {
                                rec.entered_round = None;
                            }
                        } else if mv.from_where != pb::EntityArea::Hand as i32 || from_w != to_w {
                            rec.entered_round = Some(self.last_round.clamp(0, 255) as u8);
                        }
                    }
                    if ent_id != 0
                        && matches!(
                            mv.reason(),
                            pb::MoveEntityReason::Unequip | pb::MoveEntityReason::Unsupport
                        )
                    {
                        self.entities.entry(ent_id).or_default().vars.clear();
                    }
                    if ent_id != 0 && mv.reason == pb::MoveEntityReason::Unsupport as i32 {
                        for frame in &mut self.event_stack {
                            frame.pending_support_usage.retain(|&(id, _)| id != ent_id);
                        }
                    }
                    if ent_id != 0
                        && (to_w != (self.my_who ^ 1) || mv.to_where != pb::EntityArea::Hand as i32)
                    {
                        self.opp_hand_candidates.remove(&ent_id);
                    }
                    if from_w != to_w {
                        // Record exit from original owner BEFORE tagging as `StolenFromOther`.
                        if from_w == me && did != 0 && !is_non_initial {
                            self.own_deck.record_initial_seen(ent_id, did, prev_origin);
                            if mv.reason == pb::MoveEntityReason::Steal as i32 {
                                self.legacy_my_spent_cards.push(did);
                            }
                        } else if from_w != me && !is_non_initial {
                            if did != 0 {
                                self.record_opp_initial_seen(ent_id, did);
                            } else if matches!(
                                mv.from_where,
                                x if x == pb::EntityArea::Hand as i32
                                    || x == pb::EntityArea::Pile as i32
                            ) {
                                self.record_opp_hidden_removed(ent_id, prev_origin);
                            }
                        }
                        if ent_id != 0 {
                            let rec = self.entities.entry(ent_id).or_default();
                            rec.origin = CardOrigin::StolenFromOther;
                            if mv.to_where == pb::EntityArea::Hand as i32 {
                                rec.is_revealed = true;
                            }
                        }
                    } else {
                        if from_w == me && ent_id != 0 && did != 0 {
                            self.own_deck.record_initial_seen(ent_id, did, prev_origin);
                        } else if from_w != me
                            && ent_id != 0
                            && did != 0
                            && matches!(
                                mv.to_where,
                                x if x == pb::EntityArea::Character as i32
                                    || x == pb::EntityArea::Support as i32
                            )
                            && reg.find_entity(did).is_some_and(|di| {
                                is_obtainable_action_card(&reg.entities[di as usize])
                            })
                        {
                            self.record_opp_initial_seen(ent_id, did);
                        }
                        if ent_id != 0
                            && mv.to_where == pb::EntityArea::Hand as i32
                            && matches!(
                                mv.from_where,
                                x if x == pb::EntityArea::Character as i32
                                    || x == pb::EntityArea::Support as i32
                                    || x == pb::EntityArea::Summon as i32
                                    || x == pb::EntityArea::CombatStatus as i32
                            )
                        {
                            self.entities.entry(ent_id).or_default().is_revealed = true;
                        }
                        // Match `GameV2::unequip` / `move_entity_to_area(Hands)` (`context.rs:3321,3461`):
                        // `CharEntityInst` / `SupportInst` carry no `not_initial` flag, so returning
                        // an entity whose `def_id` is in `own_deck.initial_deck` clears `Generated`
                        // back to `InitialDeck` while keeping non-deck generated tokens `Generated`.
                        // Applied AFTER `record_initial_seen` so pile subtraction is not skewed.
                        if from_w == me
                            && ent_id != 0
                            && self.own_deck.is_configured()
                            && matches!(
                                mv.reason,
                                x if x == pb::MoveEntityReason::Unequip as i32
                                    || x == pb::MoveEntityReason::Unsupport as i32
                            )
                            && matches!(
                                mv.from_where,
                                x if x == pb::EntityArea::Character as i32
                                    || x == pb::EntityArea::Support as i32
                            )
                            && matches!(
                                mv.to_where,
                                x if x == pb::EntityArea::Hand as i32
                                    || x == pb::EntityArea::Pile as i32
                            )
                            && matches!(prev_origin, CardOrigin::Generated { .. })
                        {
                            let eff_did = if did != 0 {
                                did
                            } else {
                                self.entities.get(&ent_id).map_or(0, |r| r.def_id)
                            };
                            if eff_did != 0
                                && self.own_deck.initial_deck.contains(&eff_did)
                                && let Some(rec) = self.entities.get_mut(&ent_id)
                            {
                                rec.origin = CardOrigin::ReturnedGeneratedToInitial;
                            }
                        }
                    }
                    if mv.from_where == pb::EntityArea::Hand as i32
                        && matches!(
                            mv.reason,
                            x if x == pb::MoveEntityReason::Equip as i32
                                || x == pb::MoveEntityReason::CreateSupport as i32
                        )
                    {
                        if from_w != me && did != 0 && !is_non_initial {
                            self.record_opp_initial_seen(ent_id, did);
                        }
                        let def_idx = reg.find_entity(did).unwrap_or(INVALID_DEF);
                        self.record_public_played_bucket(from_w, def_idx);
                        if self.event_depth() == 0 {
                            let st_snap = notif.state.clone().or_else(|| self.prev_state.clone());
                            self.set_support_hidden_var(
                                st_snap.as_ref(),
                                Some(from_w & 1),
                                323008,
                                "cardPlayed",
                                1,
                            );
                        }
                        let pc_info = PlayCardInfo {
                            who: from_w,
                            ent_id,
                            def_id: did,
                        };
                        self.top_frame_mut().queued_play_cards.push_back(pc_info);
                        if self.event_depth() == 0 {
                            let own_fast = if from_w == me {
                                self.own_pending_action_is_fast.take()
                            } else {
                                None
                            };
                            self.pending_action_is_fast = own_fast.unwrap_or_else(|| {
                                reg.find_entity(did)
                                    .map(|di| reg.entities[di as usize].play_skill)
                                    .filter(|&si| si != INVALID_SKILL)
                                    .and_then(|si| reg.skills[si as usize].init_cfg)
                                    .is_some_and(|ic| ic.should_fast)
                            });
                            self.pending_play_for_on_action = Some(pc_info);
                            let queued = if from_w == me {
                                self.take_pending_own_play_target(ent_id)
                            } else {
                                None
                            };
                            let param = queued.unwrap_or_else(|| {
                                mv.to_master_character_id.map_or(0, |cid| {
                                    let st_ref = notif.state.as_ref().or(self.prev_state.as_ref());
                                    Self::find_char_slot(st_ref, from_w, cid)
                                })
                            });
                            let post_pay_dice = self.post_consume_dice_len[from_w]
                                .take()
                                .unwrap_or(self.tracked_dice_len[from_w].unwrap_or(0));
                            let meta = (post_pay_dice.min(16) as u8)
                                | if self.declared_end[from_w ^ 1] {
                                    HistoryEntry::META_OPP_DECLARED_END
                                } else {
                                    0
                                }
                                | if notif_action_ko {
                                    HistoryEntry::META_CAUSED_KO
                                } else {
                                    0
                                };
                            self.in_action_window = true;
                            self.in_before_or_action_phase = false;
                            self.push_entry(HistoryEntry {
                                kind: history_kind::PLAY_CARD,
                                actor: from_w as u8,
                                def_idx,
                                param,
                                dice_spent: self.pending_dice_spent[from_w],
                                round: self.last_round.clamp(0, 255) as u8,
                                meta,
                            });
                            self.pending_dice_spent[from_w] = 0;
                        }
                    }
                }
                pb::exposed_mutation::Mutation::SetPlayerFlag(pf) => {
                    let w = (pf.who as usize) & 1;
                    if pf.flag_name == pb::PlayerFlag::DeclaredEnd as i32 {
                        self.declared_end[w] = pf.flag_value;
                        if pf.flag_value {
                            self.pending_action_is_fast = false;
                            self.own_pending_action_is_fast = None;
                            if self.first_end_player > 1 {
                                self.first_end_player = w as u8;
                            }
                            self.pending_dice_spent[w] = 0;
                            self.post_consume_dice_len[w] = None;
                            let meta = (self.tracked_dice_len[w].unwrap_or(0).min(16) as u8)
                                | if self.declared_end[w ^ 1] {
                                    HistoryEntry::META_OPP_DECLARED_END
                                } else {
                                    0
                                };
                            self.in_action_window = false;
                            self.in_before_or_action_phase = false;
                            self.push_entry(HistoryEntry {
                                kind: history_kind::DECLARE_END,
                                actor: w as u8,
                                def_idx: INVALID_DEF,
                                param: 0,
                                dice_spent: 0,
                                round: self.last_round.clamp(0, 255) as u8,
                                meta,
                            });
                        }
                    }
                }
                pb::exposed_mutation::Mutation::Damage(dmg) => {
                    let actually_defeated = defeated_in_notif.contains(&dmg.target_id);
                    if actually_defeated {
                        let st_ref = notif.state.as_ref().or(self.prev_state.as_ref());
                        if let Some((to_w, _)) = Self::find_char_owner(st_ref, dmg.target_id) {
                            if dmg.target_definition_id == 1101 {
                                self.extensions.frostflake_used[to_w] = false;
                            } else if dmg.target_definition_id == 1108 {
                                self.extensions.rite_of_resurrection_count[to_w] = 0;
                            }
                        }
                    }
                    let st_ref = notif.state.as_ref().or(self.prev_state.as_ref());
                    if let Some((target_owner, _)) = Self::find_char_owner(st_ref, dmg.target_id) {
                        let tslot = Self::find_char_slot(st_ref, target_owner, dmg.target_id)
                            .saturating_sub(1);
                        let src_owner =
                            Self::find_char_owner(st_ref, dmg.source_id).map(|(w, _)| w);
                        let dt = dmg.damage_type as u8;
                        if dmg.damage_type == pb::DamageType::Heal as i32 {
                            seg_batches.record_heal(target_owner);
                        } else {
                            if !cleared_stale_splits {
                                self.top_frame_mut().extra_same_target_dmg.clear();
                                cleared_stale_splits = true;
                            }
                            seg_batches.record_damage(dmg.target_id, target_owner, dt);
                            let merge = !damaged_in_notif.insert(dmg.target_id);
                            if self.record_damage_log(target_owner, dmg, merge, actually_defeated) {
                                self.top_frame_mut()
                                    .extra_same_target_dmg
                                    .push_back((target_owner & 1, dmg.target_id));
                            }
                        }
                        if dmg.reaction_type != 0 {
                            let via_who = src_owner
                                .or_else(|| batch_skill_who_and_caller.map(|(w, _)| w))
                                .unwrap_or(target_owner ^ 1);
                            let caller_def = dmg.source_definition_id.max(0) as u32;
                            self.record_reaction_log(
                                via_who,
                                target_owner,
                                tslot,
                                dmg.reaction_type,
                                true,
                                caller_def,
                            );
                            self.top_frame_mut()
                                .queued_reactions
                                .push_back((target_owner, dmg.reaction_type));
                        }
                    }
                }
                pb::exposed_mutation::Mutation::ApplyAura(aa) => {
                    let st_ref = notif.state.as_ref().or(self.prev_state.as_ref());
                    if let Some((target_owner, _)) = Self::find_char_owner(st_ref, aa.target_id)
                        && aa.reaction_type != 0
                    {
                        // Self-applied auras (e.g., Xingqiu `1202` Hydro onto Pyro-aura self,
                        // Kokomi `1205` Hydro onto Dendro-aura self) have `via_who == target_owner`!
                        // `ApplyAuraEM` omits `source_id`, so read the executing skill from Pass 1.
                        let (via_who, caller_def) =
                            batch_skill_who_and_caller.unwrap_or_else(|| {
                                let vw = target_owner ^ 1;
                                (vw, self.last_skill_caller_def[vw])
                            });
                        let tslot = Self::find_char_slot(st_ref, target_owner, aa.target_id)
                            .saturating_sub(1);
                        self.record_reaction_log(
                            via_who,
                            target_owner,
                            tslot,
                            aa.reaction_type,
                            false,
                            caller_def,
                        );
                        self.top_frame_mut()
                            .queued_reactions
                            .push_back((target_owner, aa.reaction_type));
                    }
                }
                _ => {}
            }
        }

        // Flush any remaining heals/damages from the final segment onto the current top frame.
        seg_batches.flush_into(&defeated_in_notif, self.top_frame_mut());

        // Latch `phase_trigger_shadow` ONLY from the pre-notification snapshot so we never
        // double-apply already-committed phase-entry mutations onto post-notification `st`.
        if !open_phase_triggers.is_empty()
            && let Some(st) = notif.state.as_ref()
            && st.phase == pb::PhaseType::Action as i32
            && let Some(pre) = pre_phase_trigger_shadow
        {
            self.phase_trigger_shadow = Some(pre);
        }

        if let Some(st) = notif.state.as_ref() {
            self.sync_state_tail(st);
        }
    }

    fn reset_all_usage_per_round(&mut self) {
        let reg = &REGISTRY_V2;
        for rec in self.entities.values_mut() {
            let d = rec.def_id;
            if d != 0 && reg.find_entity(d).is_some() {
                rec.clear_usage_per_round(d);
            }
        }
    }

    /// Return persisted tracked `(var_id, value)` entries for `entity_id`, if present.
    pub fn tracked_entity_vars(&self, entity_id: i32) -> Option<&[(u8, i32)]> {
        self.entities.get(&entity_id).map(|r| r.vars.as_slice())
    }

    /// Record exact `pb::Action.is_fast` for our own outgoing action and (for `PlayCard`)
    /// queue its target slot so the subsequent server mutation records the exact `HistoryEntry.param`
    /// without prematurely mutating history.
    pub fn observe_own_response(&mut self, state: &pb::State, req: &pb::Request, rl_idx: usize) {
        self.observe_own_response_with_sub_and_dice(state, req, rl_idx, 0, None);
    }

    /// Sub-target-aware variant of [`Self::observe_own_response`] preserving concrete `sub_target`
    /// (`1..=4` for `MULTI_RL_TARGET` actions; `0` = canonical default).
    pub fn observe_own_response_with_sub(
        &mut self,
        state: &pb::State,
        req: &pb::Request,
        rl_idx: usize,
        sub_target: u8,
    ) {
        self.observe_own_response_with_sub_and_dice(state, req, rl_idx, sub_target, None);
    }

    /// Full variant of [`Self::observe_own_response`] preserving both `sub_target` and exact
    /// paid `used_dice` chosen by `dice_opt`.
    pub fn observe_own_response_with_sub_and_dice(
        &mut self,
        state: &pb::State,
        req: &pb::Request,
        rl_idx: usize,
        sub_target: u8,
        used_dice: Option<DicePoolV2>,
    ) {
        if state.phase == pb::PhaseType::End as i32
            && matches!(
                req.request.as_ref(),
                Some(pb::request::Request::SelectOption(_) | pb::request::Request::SelectCard(_))
            )
            && let Some(mut end_game) = self.end_phase_shadow.take()
        {
            let me = self.my_who & 1;
            let reg = &REGISTRY_V2;
            let is_expected = matches!(
                end_game.state.waiting,
                WaitingV2::SelectOption { who, .. } | WaitingV2::SelectCard { who, .. }
                    if who as usize == me
            );
            let hand_ok = if let Some(pb_me) = state.player.get(me)
                && end_game.state.players[me].hands.len() == pb_me.hand_card.len().min(MAX_HANDS)
            {
                patch_own_hand_from_pb(&mut end_game, reg, me, pb_me).is_some()
            } else {
                true
            };
            let candidates_ok =
                if let Some(pb::request::Request::SelectCard(sc)) = req.request.as_ref() {
                    patch_select_card_candidates(&mut end_game, reg, &sc.candidate_definition_ids)
                        .is_some()
                } else {
                    true
                };
            if is_expected
                && hand_ok
                && candidates_ok
                && rl_idx < ACTION_SPACE_SIZE
                && (end_game.legal_action_bits(reg) & (1u128 << rl_idx)) != 0
                && let Some(act) = Action::from_index(rl_idx, false)
            {
                let _ = end_game.step_rl(reg, act);
                if end_game.state.phase == PhaseKind::End
                    && matches!(
                        end_game.state.waiting,
                        WaitingV2::ChooseActive { is_init: false, .. }
                            | WaitingV2::SelectOption { .. }
                            | WaitingV2::SelectCard { .. }
                    )
                {
                    self.end_phase_shadow = Some(end_game);
                }
            }
            return;
        }
        if state.phase != pb::PhaseType::End as i32
            && match req.request.as_ref() {
                Some(
                    pb::request::Request::SelectCard(_) | pb::request::Request::SelectOption(_),
                ) => true,
                Some(pb::request::Request::RerollDice(_)) => {
                    state.phase != pb::PhaseType::Roll as i32
                }
                Some(pb::request::Request::SwitchHands(_)) => {
                    state.phase != pb::PhaseType::InitHands as i32
                }
                _ => false,
            }
        {
            let reg = &REGISTRY_V2;
            let next_shadow = self.try_replay_continuation_shadow(state, req).filter(|g| {
                rl_idx < ACTION_SPACE_SIZE
                    && (g.legal_action_bits(reg) & (1u128 << rl_idx)) != 0
                    && self
                        .build_shadow_game_inner(state, self.my_who, Some(req), None, false)
                        .is_some_and(|mut verify_canon| {
                            self.project_counters_into(&mut verify_canon, state);
                            verify_replay_matches_canonical(
                                &g.state,
                                &verify_canon.state,
                                self.my_who,
                            )
                        })
            });
            self.prev_own_action_shadow =
                next_shadow.map(|g| (Box::new(g), rl_idx, sub_target, None));
            self.phase_trigger_shadow = None;
            self.prev_opp_turn_shadow = None;
            self.pending_opp_skill_def_id = None;
            return;
        }
        let Some(pb::request::Request::Action(act_req)) = req.request.as_ref() else {
            return;
        };
        if state.player.len() < 2 {
            return;
        }
        self.snapshot_adventure_exp(state);
        self.phase_trigger_shadow = None;
        let p_me = &state.player[self.my_who & 1];
        let p_opp = &state.player[(self.my_who ^ 1) & 1];
        let Some(a) = (if sub_target != 0 {
            act_req.action.iter().find(|a| {
                a.validity == pb::ActionValidity::Valid as i32
                    && crate::action_map::pb_action_to_rl_index(p_me, p_opp, a) == Some(rl_idx)
                    && crate::action_map::pb_action_sub_target(p_me, p_opp, a) == sub_target
            })
        } else {
            None
        })
        .or_else(|| {
            let mut first_self = None;
            for a in &act_req.action {
                if a.validity == pb::ActionValidity::Valid as i32
                    && crate::action_map::pb_action_to_rl_index(p_me, p_opp, a) == Some(rl_idx)
                {
                    let is_self_skill = matches!(
                        a.action.as_ref(),
                        Some(pb::action::Action::UseSkill(sk))
                            if !sk.target_ids.is_empty()
                                && sk.target_ids.first().copied() == p_me.active_character_id
                    );
                    if !is_self_skill {
                        return Some(a);
                    }
                    if first_self.is_none() {
                        first_self = Some(a);
                    }
                }
            }
            first_self
        }) else {
            return;
        };
        self.pending_action_is_fast = a.is_fast;
        self.own_pending_action_is_fast = Some(a.is_fast);
        if (IDX_PLAY_BASE..IDX_TUNE_BASE).contains(&rl_idx)
            && let Some(pb::action::Action::PlayCard(pc)) = a.action.as_ref()
        {
            // Untargeted cards encode `param = 0`; targeted cards (own or opponent zones)
            // share the exact `pb_target_slot` bijection with `GameV2::target_uid_to_rl_slot`.
            let target_slot = pc
                .target_ids
                .first()
                .map_or(0, |&tid| pb_target_slot(p_me, p_opp, tid) as u8);
            self.pending_own_play_target
                .push_back((pc.card_id, target_slot));
        }
        let mut saved = self.build_shadow_game_inner(state, self.my_who, Some(req), None, false);
        if !self.counters.is_empty()
            && let Some(ref mut g) = saved
        {
            let pre_mask = g.legal_action_bits(&REGISTRY_V2);
            let mut candidate = *g;
            if self.counters.project(&mut candidate, state, |id, var| {
                self.tracked_entity_vars(id)
                    .is_some_and(|vars| vars.iter().any(|&(k, _)| k == var))
            }) && candidate.legal_action_bits(&REGISTRY_V2) == pre_mask
            {
                *g = candidate;
            }
        }
        self.prev_own_action_shadow = saved.map(|g| (Box::new(g), rl_idx, sub_target, used_dice));
        self.prev_opp_turn_shadow = None;
        self.pending_opp_skill_def_id = None;
    }

    /// Fallback state-diff observer when only `pb::State` snapshots (without `mutation`) are available.
    pub fn observe_state_only(&mut self, next: &pb::State) {
        if next.player.len() < 2 {
            return;
        }
        for (pi, p) in next.player.iter().take(2).enumerate() {
            for (ci, ch) in p.character.iter().take(3).enumerate() {
                if self.initial_char_ids[pi][ci] == 0 && ch.definition_id != 0 {
                    self.initial_char_ids[pi][ci] = ch.definition_id as u32;
                }
            }
        }
        // Only latch `round_first_player` during Roll phase (or via `StepRound`).
        if next.phase == pb::PhaseType::Roll as i32 && next.round_number >= 1 {
            self.round_first_player = next.current_turn.clamp(0, 1) as u8;
        }
        if next.round_number > self.last_round {
            self.first_end_player = 255;
            self.plunging = [PlungingKind::None; 2];
            self.has_defeated_this_round = [false; 2];
            self.opp_min_known_dice = [0; 8];
            self.prev_own_action_shadow = None;
            self.phase_trigger_shadow = None;
            self.prev_opp_turn_shadow = None;
            self.pending_opp_skill_def_id = None;
            self.last_action_adventure_exp.clear();
            self.reset_all_usage_per_round();
            self.last_round = next.round_number;
        } else if next.phase == pb::PhaseType::Roll as i32
            || next.phase == pb::PhaseType::End as i32
        {
            self.opp_min_known_dice = [0; 8];
        }
        self.last_phase = next.phase;
        self.maybe_latch_opp_init_slot0(next);
        if let Some(prev) = self.prev_state.as_ref().cloned()
            && prev.player.len() >= 2
        {
            for who in 0..2usize {
                let p0 = &prev.player[who];
                let p1 = &next.player[who];
                let opp0 = &prev.player[who ^ 1];
                let opp1 = &next.player[who ^ 1];
                let dice_spent = p0.dice.len().saturating_sub(p1.dice.len()).min(16) as u8;

                let defeated0 = p0.character.iter().filter(|c| c.defeated).count();
                let defeated1 = p1.character.iter().filter(|c| c.defeated).count();
                if defeated1 > defeated0 {
                    self.has_defeated_this_round[who] = true;
                }

                if !p0.declared_end && p1.declared_end {
                    if self.first_end_player > 1 {
                        self.first_end_player = who as u8;
                    }
                    self.push_entry(HistoryEntry {
                        kind: history_kind::DECLARE_END,
                        actor: who as u8,
                        def_idx: INVALID_DEF,
                        param: 0,
                        dice_spent: 0,
                        round: next.round_number.clamp(0, 255) as u8,
                        meta: (p1.dice.len().min(16) as u8)
                            | if opp0.declared_end {
                                HistoryEntry::META_OPP_DECLARED_END
                            } else {
                                0
                            },
                    });
                } else if p0.active_character_id != p1.active_character_id
                    && let Some(aid) = p1.active_character_id
                {
                    self.plunging[who] = PlungingKind::Eligible;
                    let def_idx = p1
                        .character
                        .iter()
                        .find(|c| c.id == aid)
                        .and_then(|c| REGISTRY_V2.find_char(c.definition_id as u32))
                        .unwrap_or(INVALID_DEF);
                    self.push_entry(HistoryEntry {
                        kind: history_kind::SWITCH_ACTIVE,
                        actor: who as u8,
                        def_idx,
                        param: 0,
                        dice_spent,
                        round: next.round_number.clamp(0, 255) as u8,
                        meta: (p1.dice.len().min(16) as u8)
                            | if opp0.declared_end {
                                HistoryEntry::META_OPP_DECLARED_END
                            } else {
                                0
                            },
                    });
                } else if p1.support.len() > p0.support.len() {
                    let def_idx = p1
                        .support
                        .last()
                        .and_then(|sp| REGISTRY_V2.find_entity(sp.definition_id as u32))
                        .unwrap_or(INVALID_DEF);
                    self.push_entry(HistoryEntry {
                        kind: history_kind::PLAY_CARD,
                        actor: who as u8,
                        def_idx,
                        param: 0,
                        dice_spent,
                        round: next.round_number.clamp(0, 255) as u8,
                        meta: (p1.dice.len().min(16) as u8)
                            | if opp0.declared_end {
                                HistoryEntry::META_OPP_DECLARED_END
                            } else {
                                0
                            },
                    });
                } else if p0.hand_card.len() > p1.hand_card.len() {
                    let kind = if dice_spent == 0
                        && p0.dice.len() == p1.dice.len()
                        && p0.dice != p1.dice
                    {
                        history_kind::ELEMENTAL_TUNING
                    } else {
                        history_kind::PLAY_CARD
                    };
                    self.push_entry(HistoryEntry {
                        kind,
                        actor: who as u8,
                        def_idx: INVALID_DEF,
                        param: 0,
                        dice_spent,
                        round: next.round_number.clamp(0, 255) as u8,
                        meta: (p1.dice.len().min(16) as u8)
                            | if opp0.declared_end {
                                HistoryEntry::META_OPP_DECLARED_END
                            } else {
                                0
                            },
                    });
                } else {
                    let opp_hp0: i32 = opp0.character.iter().map(|c| c.health).sum();
                    let opp_hp1: i32 = opp1.character.iter().map(|c| c.health).sum();
                    let energy_changed = p0
                        .character
                        .iter()
                        .zip(p1.character.iter())
                        .any(|(a, b)| a.energy != b.energy);
                    let summon_or_status_added = p1.summon.len() > p0.summon.len()
                        || p1.combat_status.len() > p0.combat_status.len();
                    if dice_spent > 0
                        && (opp_hp1 < opp_hp0 || energy_changed || summon_or_status_added)
                    {
                        self.plunging[who] = if self.plunging[who] == PlungingKind::Eligible {
                            PlungingKind::Consumed
                        } else {
                            PlungingKind::None
                        };
                        self.push_entry(HistoryEntry {
                            kind: history_kind::USE_SKILL,
                            actor: who as u8,
                            def_idx: INVALID_DEF,
                            param: 0,
                            dice_spent,
                            round: next.round_number.clamp(0, 255) as u8,
                            meta: (p1.dice.len().min(16) as u8)
                                | if opp0.declared_end {
                                    HistoryEntry::META_OPP_DECLARED_END
                                } else {
                                    0
                                },
                        });
                    }
                }
            }
        }
        self.prev_state = Some(next.clone());
    }

    fn snapshot_adventure_exp(&mut self, state: &pb::State) {
        self.last_action_adventure_exp.clear();
        for p in state.player.iter().take(2) {
            for sp in &p.support {
                if sp.variable_name.as_deref() == Some("exp")
                    && let Some(exp) = sp.variable_value
                {
                    self.last_action_adventure_exp.insert(sp.id, exp);
                }
            }
        }
    }

    fn reconcile_shadow_adventure_stages(&self, g: &mut GameV2, state: &pb::State) {
        let reg = &REGISTRY_V2;
        for (pi, pb_p) in state.player.iter().take(2).enumerate() {
            for (si, pb_sp) in pb_p.support.iter().take(MAX_SUPPORTS).enumerate() {
                if let Some(sp) = g.state.players[pi].supports.as_mut_slice().get_mut(si)
                    && let Some(sidx) = reg.find_entity(pb_sp.definition_id as u32)
                    && sp.def_idx == sidx
                {
                    let tracked_vars = self
                        .entities
                        .get(&pb_sp.id)
                        .map_or(&[][..], |r| r.vars.as_slice());
                    reconcile_adventure_stages(
                        &reg.entities[sidx as usize],
                        pb_sp,
                        tracked_vars,
                        &mut sp.vars,
                    );
                }
            }
        }
    }

    fn project_counters_into(&self, g: &mut GameV2, state: &pb::State) {
        if self.counters.is_empty() {
            return;
        }
        let mut candidate: Box<GameV2> = Box::new(*g);
        if self.counters.project(&mut candidate, state, |id, var| {
            self.tracked_entity_vars(id)
                .is_some_and(|vars| vars.iter().any(|&(k, _)| k == var))
        }) {
            GameV2::clone_into(&candidate, g);
        }
    }

    fn replay_opp_turn_shadow_with<F>(
        &self,
        reg: &RegistryV2,
        opp: usize,
        mut check: F,
    ) -> Option<GameV2>
    where
        F: FnMut(&mut GameV2) -> bool,
    {
        let (prev_game, opp_sid) = (
            self.prev_opp_turn_shadow.as_ref()?,
            self.pending_opp_skill_def_id?,
        );
        let mut base: Box<GameV2> = prev_game.clone();
        let (rl_idx, skill_idx) = map_active_skill_def_to_rl_idx(reg, &base.state, opp, opp_sid)?;
        let cost_needed = reg.skills[skill_idx as usize]
            .init_cfg
            .map_or(0, |ic| ic.required_cost.dice_total());
        let orig_total = base.state.players[opp].dice.total();
        let target_omni = orig_total.max(cost_needed).min(MAX_DICE);
        let mut omni_pool = DicePoolV2::EMPTY;
        omni_pool.add(DiceKind::OmniOrAligned, target_omni);
        base.state.players[opp].dice = omni_pool;
        base.state.current_turn = opp as u8;
        base.state.waiting = WaitingV2::Action { who: opp as u8 };
        if (base.legal_action_bits(reg) & (1u128 << rl_idx)) == 0 {
            return None;
        }
        let action = Action::from_index(rl_idx, false)?;
        let mut subs = [0u8; 4];
        let n_subs = if base.has_multi_rl_target_action(reg, opp as u8) {
            base.legal_sub_targets_for_rl_action(reg, opp as u8, rl_idx, &mut subs)
        } else {
            0
        };
        let sub_slice: &[u8] = if n_subs >= 1 { &subs[..n_subs] } else { &[0u8] };
        let mut cand: Box<GameV2> = base.clone();
        for &sub in sub_slice {
            GameV2::clone_into(&base, &mut cand);
            let _ = cand.step_rl_sub(reg, action, sub);
            if check(&mut cand) {
                return Some(*cand);
            }
        }
        None
    }

    /// Fail-closed continuation replay for `SelectCard` and mid-skill `ChooseActive` (`!is_init`).
    /// Preserves the exact `ContStack` / `PendingRequestCtx` when every verified board invariant
    /// matches the authoritative `pb::State` + `pb::Request`; otherwise returns `None`.
    pub fn try_replay_continuation_shadow(
        &self,
        state: &pb::State,
        req: &pb::Request,
    ) -> Option<GameV2> {
        if state.player.len() < 2 {
            return None;
        }
        let me = self.my_who & 1;
        let opp = me ^ 1;
        let pb_me = &state.player[me];
        let pb_opp = &state.player[opp];
        if pb_me.character.len() < 3 || pb_opp.character.len() < 3 {
            return None;
        }
        let expected_phase = pb_phase_to_kind(state.phase);
        let expected_round = state.round_number.max(0) as u16;
        let pb_me_dice = decode_pb_dice_pool(pb_me);
        let reg = &REGISTRY_V2;
        let sync_dice_if_total_matches = |g: &mut GameV2| {
            if g.state.players[me].dice.total() == pb_me_dice.total() {
                g.state.players[me].dice = pb_me_dice;
            }
        };

        match req.request.as_ref()? {
            pb::request::Request::SelectCard(sc) => {
                if sc.candidate_definition_ids.is_empty() {
                    return None;
                }
                let check_select_card = |g: &GameV2| -> bool {
                    matches!(
                        g.state.waiting,
                        WaitingV2::SelectCard { who, .. } if who as usize == me
                    ) && matches!(
                        g.stack.pending_request,
                        Some(PendingRequestCtx::SelectCard { who, .. }) if who as usize == me
                    ) && g.state.round == expected_round
                        && g.state.phase == expected_phase
                        && verify_replay_chars_match(&g.state, me, pb_me, pb_opp)
                        && g.state.players[me].hands.len() == pb_me.hand_card.len().min(MAX_HANDS)
                        && g.state.players[me].summons.len() == pb_me.summon.len().min(MAX_SUMMONS)
                        && g.state.players[me].supports.len()
                            == pb_me.support.len().min(MAX_SUPPORTS)
                };
                let finalize_select_card = |g: &mut GameV2| -> bool {
                    if !check_select_card(g) {
                        return false;
                    }
                    if patch_own_hand_from_pb(g, reg, me, pb_me).is_none() {
                        return false;
                    }
                    if patch_select_card_candidates(g, reg, &sc.candidate_definition_ids).is_none()
                    {
                        return false;
                    }
                    sync_dice_if_total_matches(g);
                    true
                };
                if expected_phase == PhaseKind::End
                    && let Some(end_game) = self.end_phase_shadow.as_ref()
                {
                    let mut g = end_game.clone();
                    if finalize_select_card(&mut g) {
                        return Some(*g);
                    }
                }
                if expected_phase == PhaseKind::Action
                    && let Some(pt_game) = self.phase_trigger_shadow.as_ref()
                {
                    let mut g = pt_game.clone();
                    if finalize_select_card(&mut g) {
                        return Some(*g);
                    }
                }
                if let Some((prev_game, chosen_rl_idx, chosen_sub, chosen_dice)) =
                    self.prev_own_action_shadow.as_ref()
                {
                    let mut replayed = prev_game.clone();
                    if *chosen_rl_idx < ACTION_SPACE_SIZE
                        && (replayed.legal_action_bits(reg) & (1u128 << *chosen_rl_idx)) != 0
                        && let Some(action) = Action::from_index(
                            *chosen_rl_idx,
                            replayed.state.waiting.is_choose_active(),
                        )
                    {
                        let _ =
                            replayed.step_rl_sub_with_dice(reg, action, *chosen_sub, *chosen_dice);
                        if finalize_select_card(&mut replayed) {
                            return Some(*replayed);
                        }
                    }
                }
                self.replay_opp_turn_shadow_with(reg, opp, finalize_select_card)
            }
            pb::request::Request::RerollDice(_) => {
                if expected_phase == PhaseKind::Roll {
                    return None;
                }
                let (prev_game, chosen_rl_idx, chosen_sub, chosen_dice) =
                    self.prev_own_action_shadow.as_ref()?;
                let mut replayed = prev_game.clone();
                if *chosen_rl_idx >= ACTION_SPACE_SIZE
                    || (replayed.legal_action_bits(reg) & (1u128 << *chosen_rl_idx)) == 0
                {
                    return None;
                }
                let action =
                    Action::from_index(*chosen_rl_idx, replayed.state.waiting.is_choose_active())?;
                let _ = replayed.step_rl_sub_with_dice(reg, action, *chosen_sub, *chosen_dice);
                if !(matches!(
                    replayed.state.waiting,
                    WaitingV2::RerollDice { who, .. } if who as usize == me
                ) && matches!(
                    replayed.stack.pending_request,
                    Some(PendingRequestCtx::Reroll { who, .. }) if who as usize == me
                ) && replayed.state.round == expected_round
                    && replayed.state.phase == expected_phase
                    && verify_replay_chars_match(&replayed.state, me, pb_me, pb_opp)
                    && replayed.state.players[me].hands.len()
                        == pb_me.hand_card.len().min(MAX_HANDS)
                    && replayed.state.players[me].summons.len()
                        == pb_me.summon.len().min(MAX_SUMMONS)
                    && replayed.state.players[me].supports.len()
                        == pb_me.support.len().min(MAX_SUPPORTS))
                {
                    return None;
                }
                if replayed.state.players[me].dice.total() != pb_me_dice.total() {
                    return None;
                }
                replayed.state.players[me].dice = pb_me_dice;
                Some(*replayed)
            }
            pb::request::Request::SwitchHands(_) => {
                if expected_phase == PhaseKind::InitHands {
                    return None;
                }
                let (prev_game, chosen_rl_idx, chosen_sub, chosen_dice) =
                    self.prev_own_action_shadow.as_ref()?;
                let mut replayed = prev_game.clone();
                if *chosen_rl_idx >= ACTION_SPACE_SIZE
                    || (replayed.legal_action_bits(reg) & (1u128 << *chosen_rl_idx)) == 0
                {
                    return None;
                }
                let action =
                    Action::from_index(*chosen_rl_idx, replayed.state.waiting.is_choose_active())?;
                let _ = replayed.step_rl_sub_with_dice(reg, action, *chosen_sub, *chosen_dice);
                if !(matches!(
                    replayed.state.waiting,
                    WaitingV2::SwitchHands { who } if who as usize == me
                ) && matches!(
                    replayed.stack.pending_request,
                    Some(PendingRequestCtx::SwitchHands { who }) if who as usize == me
                ) && replayed.state.round == expected_round
                    && replayed.state.phase == expected_phase
                    && verify_replay_chars_match(&replayed.state, me, pb_me, pb_opp)
                    && replayed.state.players[me].hands.len()
                        == pb_me.hand_card.len().min(MAX_HANDS)
                    && replayed.state.players[me].summons.len()
                        == pb_me.summon.len().min(MAX_SUMMONS)
                    && replayed.state.players[me].supports.len()
                        == pb_me.support.len().min(MAX_SUPPORTS))
                {
                    return None;
                }
                patch_own_hand_from_pb(&mut replayed, reg, me, pb_me)?;
                Some(*replayed)
            }
            pb::request::Request::SelectOption(so) => {
                if so.options.is_empty() {
                    return None;
                }
                let expected_cnt = so.options.len().clamp(1, 5) as u8;
                let check_select_option = |g: &GameV2| -> bool {
                    matches!(
                        g.state.waiting,
                        WaitingV2::SelectOption { who, count }
                            if who as usize == me && count == expected_cnt
                    ) && matches!(
                        g.stack.pending_request,
                        Some(PendingRequestCtx::SelectOption { who, .. })
                            if who as usize == me
                    ) && g.state.round == expected_round
                        && g.state.phase == expected_phase
                        && verify_replay_chars_match(&g.state, me, pb_me, pb_opp)
                        && g.state.players[me].hands.len() == pb_me.hand_card.len().min(MAX_HANDS)
                        && g.state.players[me].summons.len() == pb_me.summon.len().min(MAX_SUMMONS)
                        && g.state.players[me].supports.len()
                            == pb_me.support.len().min(MAX_SUPPORTS)
                };
                let finalize_select_option = |g: &mut GameV2| -> bool {
                    if !check_select_option(g) {
                        return false;
                    }
                    if patch_own_hand_from_pb(g, reg, me, pb_me).is_none() {
                        return false;
                    }
                    sync_dice_if_total_matches(g);
                    true
                };
                if expected_phase == PhaseKind::End
                    && let Some(end_game) = self.end_phase_shadow.as_ref()
                {
                    let mut g = end_game.clone();
                    if finalize_select_option(&mut g) {
                        return Some(*g);
                    }
                }
                if expected_phase == PhaseKind::Action
                    && let Some(pt_game) = self.phase_trigger_shadow.as_ref()
                {
                    let mut g = pt_game.clone();
                    if finalize_select_option(&mut g) {
                        return Some(*g);
                    }
                }
                if let Some((prev_game, chosen_rl_idx, chosen_sub, chosen_dice)) =
                    self.prev_own_action_shadow.as_ref()
                {
                    let mut replayed = prev_game.clone();
                    if *chosen_rl_idx < ACTION_SPACE_SIZE
                        && (replayed.legal_action_bits(reg) & (1u128 << *chosen_rl_idx)) != 0
                        && let Some(action) = Action::from_index(
                            *chosen_rl_idx,
                            replayed.state.waiting.is_choose_active(),
                        )
                    {
                        let _ =
                            replayed.step_rl_sub_with_dice(reg, action, *chosen_sub, *chosen_dice);
                        if finalize_select_option(&mut replayed) {
                            return Some(*replayed);
                        }
                    }
                }
                self.replay_opp_turn_shadow_with(reg, opp, finalize_select_option)
            }
            pb::request::Request::ChooseActive(ca) => {
                if state.phase == pb::PhaseType::InitActives as i32 {
                    return None;
                }
                // Sub-branch 20: End-Phase continuation shadow preserving unfired `OnEndPhase` triggers.
                if expected_phase == PhaseKind::End
                    && let Some(end_game) = self.end_phase_shadow.as_ref()
                    && matches!(
                        end_game.state.waiting,
                        WaitingV2::ChooseActive { who, is_init: false } if who as usize == me
                    )
                    && end_game.state.round == expected_round
                    && end_game.state.phase == PhaseKind::End
                    && verify_replay_chars_match(&end_game.state, me, pb_me, pb_opp)
                    && verify_choose_active_candidates(
                        &end_game.state,
                        me,
                        pb_me,
                        &ca.candidate_ids,
                    )
                {
                    let mut g = end_game.clone();
                    sync_dice_if_total_matches(&mut g);
                    return Some(*g);
                }
                // Sub-branch 2a: own action triggered mid-skill ChooseActive.
                if let Some((prev_game, chosen_rl_idx, chosen_sub, chosen_dice)) =
                    self.prev_own_action_shadow.as_ref()
                {
                    let mut replayed = prev_game.clone();
                    if *chosen_rl_idx < ACTION_SPACE_SIZE
                        && (replayed.legal_action_bits(reg) & (1u128 << *chosen_rl_idx)) != 0
                        && let Some(action) = Action::from_index(
                            *chosen_rl_idx,
                            replayed.state.waiting.is_choose_active(),
                        )
                    {
                        let _ =
                            replayed.step_rl_sub_with_dice(reg, action, *chosen_sub, *chosen_dice);
                        if matches!(
                            replayed.state.waiting,
                            WaitingV2::ChooseActive { who, is_init: false } if who as usize == me
                        ) && replayed.state.round == expected_round
                            && replayed.state.phase == expected_phase
                            && verify_replay_chars_match(&replayed.state, me, pb_me, pb_opp)
                            && verify_choose_active_candidates(
                                &replayed.state,
                                me,
                                pb_me,
                                &ca.candidate_ids,
                            )
                        {
                            sync_dice_if_total_matches(&mut replayed);
                            return Some(*replayed);
                        }
                    }
                }
                // Sub-branch 2b: opponent's initiative skill triggered mid-skill ChooseActive.
                self.replay_opp_turn_shadow_with(reg, opp, |cand| {
                    if matches!(
                        cand.state.waiting,
                        WaitingV2::ChooseActive { who, is_init: false } if who as usize == me
                    ) && cand.state.round == expected_round
                        && cand.state.phase == expected_phase
                        && verify_replay_chars_match(&cand.state, me, pb_me, pb_opp)
                        && verify_choose_active_candidates(
                            &cand.state,
                            me,
                            pb_me,
                            &ca.candidate_ids,
                        )
                    {
                        sync_dice_if_total_matches(cand);
                        true
                    } else {
                        false
                    }
                })
            }
            _ => None,
        }
    }

    /// Single-pass RPC preparation: builds `shadow_game` ONCE, encodes actor observation features
    /// directly from it, fills authoritative `mask_bool`/`mask_bits`, and records `shadow_mask_bits`.
    /// When `try_replay_continuation_shadow` succeeds with exact mask parity, replaces only
    /// `view.shadow_game` (for search) while keeping `view.actor_obs` encoded from the canonical
    /// shadow state (0.0 ULP train-serve parity).
    pub fn prepare_decision(&self, state: &pb::State, req: &pb::Request) -> DecisionView {
        self.prepare_decision_with_schema(state, req, 9)
    }

    /// Schema-aware variant of [`Self::prepare_decision`] supporting both `v9` (`9`) and
    /// `v10` (`10`) actor feature encoding with zero duplicated shadow reconstruction.
    pub fn prepare_decision_with_schema(
        &self,
        state: &pb::State,
        req: &pb::Request,
        schema_version: u32,
    ) -> DecisionView {
        let mut view = DecisionView::empty();
        view.mask_bits =
            fill_mask_from_pb_request(state, self.my_who, Some(req), &mut view.mask_bool);
        let Some(shadow) = self.build_shadow_game_inner(state, self.my_who, Some(req), None, true)
        else {
            return view;
        };
        if schema_version == 10 {
            retaim_core::encoder_v10::encode_actor_features_v10(
                &REGISTRY_V2,
                &shadow.state,
                self.newest_first(),
                view.mask_bits,
                &mut view.actor_obs,
                &mut view.token_ids,
                &mut view.char_equip_ids,
            );
        } else {
            encode_actor_features(
                &REGISTRY_V2,
                &shadow.state,
                self.newest_first(),
                view.mask_bits,
                &mut view.actor_obs,
                &mut view.token_ids,
                &mut view.char_equip_ids,
            );
        }
        let canonical_mask = shadow.legal_action_bits(&REGISTRY_V2);
        let mut verify_canon = shadow;
        self.project_counters_into(&mut verify_canon, state);
        let mut chosen_shadow = match self.try_replay_continuation_shadow(state, req) {
            Some(replayed)
                if replayed.legal_action_bits(&REGISTRY_V2) == view.mask_bits
                    && verify_replay_matches_canonical(
                        &replayed.state,
                        &verify_canon.state,
                        self.my_who,
                    ) =>
            {
                view.shadow_mask_bits = view.mask_bits;
                replayed
            }
            _ => {
                view.shadow_mask_bits = canonical_mask;
                shadow
            }
        };
        // Search re-encodes the shadow at the root and leaves. Preserve public
        // usage flags as well as the request mask across RPC types.
        if !self.counters.is_empty() {
            let is_select = matches!(
                req.request.as_ref(),
                Some(pb::request::Request::SelectCard(_) | pb::request::Request::SelectOption(_))
            );
            let pre_mask = view.shadow_mask_bits;
            let mut candidate = chosen_shadow;
            if self.counters.project(&mut candidate, state, |id, var| {
                self.tracked_entity_vars(id)
                    .is_some_and(|vars| vars.iter().any(|&(k, _)| k == var))
            }) {
                let post_mask = candidate.legal_action_bits(&REGISTRY_V2);
                if post_mask == view.mask_bits || (is_select && post_mask == pre_mask) {
                    chosen_shadow = candidate;
                    view.shadow_mask_bits = post_mask;
                }
            }
        }
        view.shadow_game = Some(chosen_shadow);
        view
    }

    /// Build a shadow `GameV2` using the session's tracked state and optional deck override.
    pub fn build_shadow_game(
        &self,
        state: &pb::State,
        my_who: usize,
        req: Option<&pb::Request>,
        deck_override: Option<&DeckPayload>,
        allow_missing_req: bool,
    ) -> Option<GameV2> {
        self.build_shadow_game_inner(state, my_who, req, deck_override, allow_missing_req)
    }

    fn build_shadow_game_inner(
        &self,
        state: &pb::State,
        my_who: usize,
        req: Option<&pb::Request>,
        deck_override: Option<&DeckPayload>,
        allow_missing_req: bool,
    ) -> Option<GameV2> {
        if state.player.len() < 2 {
            return None;
        }
        let me = my_who & 1;
        let reg = &REGISTRY_V2;
        let fallback_card = reg.find_entity(332004).unwrap_or(0);
        let mut next_uid = 1u16;
        let mut alloc_uid = || -> Uid {
            let u = Uid(next_uid);
            next_uid = next_uid.wrapping_add(1).max(1);
            u
        };

        let phase = pb_phase_to_kind(state.phase);

        let waiting = match req.and_then(|r| r.request.as_ref()) {
            Some(pb::request::Request::SwitchHands(_)) => WaitingV2::SwitchHands { who: me as u8 },
            Some(pb::request::Request::ChooseActive(_)) => WaitingV2::ChooseActive {
                who: me as u8,
                is_init: state.phase == pb::PhaseType::InitActives as i32,
            },
            Some(pb::request::Request::RerollDice(_)) => {
                let rem = if phase == PhaseKind::Roll {
                    roll_reroll_budget(&state.player[me])
                        .saturating_sub(self.roll_rerolls_used[me])
                        .max(1)
                } else {
                    1
                };
                WaitingV2::RerollDice {
                    who: me as u8,
                    remaining: rem,
                }
            }
            Some(pb::request::Request::Action(_)) => WaitingV2::Action { who: me as u8 },
            Some(pb::request::Request::SelectCard(sc)) => {
                let mut cands = [INVALID_DEF; 5];
                let cnt = sc.candidate_definition_ids.len().min(5);
                for (i, &did) in sc.candidate_definition_ids.iter().take(5).enumerate() {
                    cands[i] = reg.find_entity(did as u32).unwrap_or(fallback_card);
                }
                WaitingV2::SelectCard {
                    who: me as u8,
                    count: cnt.max(1) as u8,
                    candidates: cands,
                    kind: 0,
                }
            }
            Some(pb::request::Request::SelectOption(so)) => WaitingV2::SelectOption {
                who: me as u8,
                count: so.options.len().clamp(1, 5) as u8,
            },
            None => {
                if !allow_missing_req {
                    return None;
                }
                match phase {
                    PhaseKind::InitHands => WaitingV2::SwitchHands { who: me as u8 },
                    PhaseKind::InitActives => WaitingV2::ChooseActive {
                        who: me as u8,
                        is_init: true,
                    },
                    PhaseKind::Roll => WaitingV2::RerollDice {
                        who: me as u8,
                        remaining: roll_reroll_budget(&state.player[me])
                            .saturating_sub(self.roll_rerolls_used[me])
                            .max(1),
                    },
                    PhaseKind::GameEnd => WaitingV2::GameOver,
                    _ => WaitingV2::Action { who: me as u8 },
                }
            }
        };
        let should_recover_active = !matches!(phase, PhaseKind::InitHands | PhaseKind::InitActives)
            && !matches!(waiting, WaitingV2::ChooseActive { .. });

        let init_entry_status = if matches!(phase, PhaseKind::InitHands | PhaseKind::InitActives)
            || (phase == PhaseKind::Roll && state.round_number <= 1)
        {
            EntryStatusKind::Pending
        } else {
            EntryStatusKind::Settled
        };

        let deck_cards: Option<&[u32]> = deck_override.map(|d| d.cards.as_slice()).or_else(|| {
            self.own_deck
                .is_configured()
                .then_some(self.own_deck.initial_deck.as_slice())
        });

        let mut pb_char_to_uid: HashMap<i32, Uid> = HashMap::with_capacity(6);
        let mut players = [PlayerStateV2::default(), PlayerStateV2::default()];

        for (p_idx, pb_p) in state.player.iter().take(2).enumerate() {
            let mut ps = PlayerStateV2 {
                who: p_idx as u8,
                ..PlayerStateV2::default()
            };
            if p_idx == me
                && let Some(cards) = deck_cards
            {
                for &cid in cards {
                    if ps.initial_pile_defs.len() >= MAX_INITIAL_PILE {
                        break;
                    }
                    if let Some(didx) = reg.find_entity(cid) {
                        ps.initial_pile_defs.push(didx);
                    }
                }
            }
            if pb_p.character.len() < 3 {
                return None;
            }
            let mut seen_own_board_cards: Vec<u32> = Vec::new();
            for (c_idx, pb_ch) in pb_p.character.iter().take(3).enumerate() {
                let def_idx = reg.find_char(pb_ch.definition_id as u32)?;
                ps.initial_char_ids[c_idx] = if self.initial_char_ids[p_idx][c_idx] != 0 {
                    self.initial_char_ids[p_idx][c_idx]
                } else {
                    pb_ch.definition_id as u32
                };
                let cdef = &reg.characters[def_idx as usize];
                let ch_uid = alloc_uid();
                pb_char_to_uid.insert(pb_ch.id, ch_uid);
                let tracked_ch_vars = self
                    .entities
                    .get(&pb_ch.id)
                    .map_or(&[][..], |r| r.vars.as_slice());
                let extra_vars = reconcile_char_extra_vars(reg, cdef, pb_ch, tracked_ch_vars);
                let mut ch = CharInst {
                    uid: ch_uid,
                    def_idx,
                    entry_status: init_entry_status,
                    hp: pb_ch.health.max(0),
                    max_hp: pb_ch.max_health.max(1),
                    energy: if pb_ch.special_energy_name.is_some() {
                        0
                    } else {
                        pb_ch.energy.clamp(0, pb_ch.max_energy.max(0))
                    },
                    max_energy: if pb_ch.special_energy_name.is_some() {
                        cdef.max_energy
                    } else {
                        pb_ch.max_energy.max(0)
                    },
                    alive: !pb_ch.defeated && pb_ch.health > 0,
                    aura: AuraKind::from_u8(pb_ch.aura as u8),
                    extra_vars,
                    entities: Default::default(),
                };
                for ent in pb_ch.entity.iter().take(MAX_CHAR_ENTITIES) {
                    let did = ent.definition_id as u32;
                    if let Some(edef_idx) = reg.find_entity(did) {
                        let rec_opt = self.entities.get(&ent.id);
                        let is_non_initial = rec_opt.is_some_and(|r| {
                            matches!(
                                r.origin,
                                CardOrigin::Generated { .. }
                                    | CardOrigin::StolenFromOther
                                    | CardOrigin::ReturnedGeneratedToInitial
                            )
                        });
                        if p_idx == me && !is_non_initial {
                            seen_own_board_cards.push(did);
                        }
                        let tracked_vars = rec_opt.map_or(&[][..], |r| r.vars.as_slice());
                        let vars = reconcile_entity_vars::<3>(reg, edef_idx, ent, tracked_vars);
                        ch.entities.push(CharEntityInst {
                            uid: alloc_uid(),
                            def_idx: edef_idx,
                            entry_status: EntryStatusKind::Settled,
                            vars,
                        });
                    }
                }
                if pb_p.active_character_id == Some(pb_ch.id) {
                    ps.active_char_uid = ch_uid;
                }
                ps.characters[c_idx] = ch;
            }

            let mut pool = decode_pb_dice_pool(pb_p);
            if p_idx != me
                && phase == PhaseKind::Roll
                && matches!(waiting, WaitingV2::RerollDice { .. })
            {
                // Live server leaves opponent's stale previous-round dice (`0..=16`) in `pb::PlayerState`
                // when seat 0 rerolls before seat 1's `resetDice(1, N)`. Use the configured roll dice count
                // clamped to `1..=16`; extra-dice cards (Vanarana/Paimon/Liben) only fire in Action.
                pool = DicePoolV2::EMPTY;
                pool.add(
                    DiceKind::OmniOrAligned,
                    self.config.roll_dice_count.clamp(1, 16),
                );
            }
            ps.dice = pool;
            ps.declared_end = pb_p.declared_end;
            ps.legend_used = pb_p.legend_used;
            ps.can_charged = if matches!(waiting, WaitingV2::Action { who } if who as usize == p_idx)
            {
                ps.dice.total().is_multiple_of(2)
            } else {
                self.can_charged[p_idx]
            };
            ps.plunging = self.plunging(p_idx);
            ps.has_defeated = self.has_defeated_this_round(p_idx);
            ps.skip_next_turn = self.skip_next_turn(p_idx);
            ps.round_skill_log = self.round_skill_log[p_idx];

            // Hands + attachments
            for hc in pb_p.hand_card.iter().take(MAX_HANDS) {
                let (cid, vars, not_initial, is_revealed) = if p_idx == me {
                    let did = hc.definition_id as u32;
                    let rec_opt = self.entities.get(&hc.id);
                    let is_gen =
                        rec_opt.is_some_and(|r| matches!(r.origin, CardOrigin::Generated { .. }));
                    let is_stolen =
                        rec_opt.is_some_and(|r| matches!(r.origin, CardOrigin::StolenFromOther));
                    let is_returned_gen = rec_opt.is_some_and(|r| {
                        matches!(r.origin, CardOrigin::ReturnedGeneratedToInitial)
                    });
                    if did != 0 && !is_gen && !is_stolen && !is_returned_gen {
                        seen_own_board_cards.push(did);
                    }
                    let def_idx = reg.find_entity(did).unwrap_or(fallback_card);
                    let tracked_vars = rec_opt.map_or(&[][..], |r| r.vars.as_slice());
                    let v = reconcile_entity_vars::<4>(reg, def_idx, hc, tracked_vars);
                    let ni = is_gen
                        || (!ps.initial_pile_defs.is_empty()
                            && !ps.initial_pile_defs.as_slice().contains(&def_idx));
                    let is_rev = rec_opt.is_some_and(|r| r.is_revealed);
                    (def_idx, v, ni, is_rev)
                } else {
                    let wire_did = hc.definition_id as u32;
                    let rec_opt = self.entities.get(&hc.id);
                    let revealed_did = if wire_did != 0 {
                        wire_did
                    } else if rec_opt.is_some_and(|r| r.is_revealed) {
                        rec_opt.map_or(0, |r| r.def_id)
                    } else {
                        0
                    };
                    if revealed_did != 0
                        && let Some(def_idx) = reg.find_entity(revealed_did)
                    {
                        let is_non_initial = self.entities.get(&hc.id).is_some_and(|r| {
                            matches!(
                                r.origin,
                                CardOrigin::Generated { .. }
                                    | CardOrigin::StolenFromOther
                                    | CardOrigin::ReturnedGeneratedToInitial
                            )
                        });
                        (def_idx, [0; 4], is_non_initial, true)
                    } else {
                        (fallback_card, [0; 4], false, false)
                    }
                };
                let card_uid = alloc_uid();
                ps.hands.push(CardInst {
                    uid: card_uid,
                    def_idx: cid,
                    entry_status: init_entry_status,
                    not_initial,
                    uninit_vars: false,
                    is_revealed,
                    vars,
                });
                let mut has_conductive = false;
                for att in &hc.attachment {
                    if ps.attachments.len() >= MAX_ATTACHMENTS_PER_PLAYER {
                        break;
                    }
                    let adid = att.definition_id as u32;
                    if adid == common_id::CONDUCTIVE {
                        has_conductive = true;
                    }
                    if let Some(aidx) = reg.find_entity(adid) {
                        let layer =
                            att.variable_value
                                .unwrap_or(if adid == common_id::NO_TUNING_ALLOWED {
                                    0
                                } else {
                                    1
                                });
                        ps.attachments.push(AttachmentInst {
                            uid: alloc_uid(),
                            host_uid: card_uid,
                            def_idx: aidx,
                            entry_status: EntryStatusKind::Settled,
                            layer,
                        });
                    }
                }
                // Only synthesize hidden `CONDUCTIVE` from `hc.tags` when upstream stripped
                // `hc.attachment` (`hide == true`, i.e. `hc.definition_id == 0` per `io.ts:524-579`).
                // Visible cards with native `"conductive"` definition tag already send full `attachment`.
                if !has_conductive
                    && hc.definition_id == 0
                    && (hc.tags & 2) != 0
                    && ps.attachments.len() < MAX_ATTACHMENTS_PER_PLAYER
                    && let Some(cidx) = reg.find_entity(common_id::CONDUCTIVE)
                {
                    let layer = self
                        .opp_card_conductive
                        .get(&hc.id)
                        .copied()
                        .unwrap_or(1)
                        .max(1);
                    ps.attachments.push(AttachmentInst {
                        uid: alloc_uid(),
                        host_uid: card_uid,
                        def_idx: cidx,
                        entry_status: EntryStatusKind::Settled,
                        layer,
                    });
                }
            }

            for sm in pb_p.summon.iter().take(MAX_SUMMONS) {
                if let Some(sidx) = reg.find_entity(sm.definition_id as u32) {
                    let tracked_vars = self
                        .entities
                        .get(&sm.id)
                        .map_or(&[][..], |r| r.vars.as_slice());
                    let vars = reconcile_entity_vars::<4>(reg, sidx, sm, tracked_vars);
                    ps.summons.push(SummonInst {
                        uid: alloc_uid(),
                        def_idx: sidx,
                        entry_status: EntryStatusKind::Settled,
                        vars,
                    });
                }
            }
            for sp in pb_p.support.iter().take(MAX_SUPPORTS) {
                let sid = sp.definition_id as u32;
                if let Some(sidx) = reg.find_entity(sid) {
                    let rec_opt = self.entities.get(&sp.id);
                    let is_non_initial = rec_opt.is_some_and(|r| {
                        matches!(
                            r.origin,
                            CardOrigin::Generated { .. }
                                | CardOrigin::StolenFromOther
                                | CardOrigin::ReturnedGeneratedToInitial
                        )
                    });
                    if p_idx == me && !is_non_initial {
                        seen_own_board_cards.push(sid);
                    }
                    let tracked_vars = rec_opt.map_or(&[][..], |r| r.vars.as_slice());
                    let mut vars = reconcile_entity_vars::<4>(reg, sidx, sp, tracked_vars);
                    if matches!(
                        req.and_then(|r| r.request.as_ref()),
                        Some(pb::request::Request::Action(_))
                    ) || (phase == PhaseKind::Roll
                        && matches!(
                            req.and_then(|r| r.request.as_ref()),
                            Some(pb::request::Request::RerollDice(_))
                        ))
                    {
                        reconcile_adventure_stages(
                            &reg.entities[sidx as usize],
                            sp,
                            tracked_vars,
                            &mut vars,
                        );
                    } else if matches!(
                        req.and_then(|r| r.request.as_ref()),
                        Some(
                            pb::request::Request::SelectCard(_)
                                | pb::request::Request::SelectOption(_)
                        )
                    ) {
                        let cap_exp = self
                            .last_action_adventure_exp
                            .get(&sp.id)
                            .copied()
                            .unwrap_or(0);
                        reconcile_adventure_stages_capped(
                            &reg.entities[sidx as usize],
                            sp,
                            tracked_vars,
                            &mut vars,
                            Some(cap_exp),
                        );
                    }
                    ps.supports.push(SupportInst {
                        uid: alloc_uid(),
                        def_idx: sidx,
                        entry_status: EntryStatusKind::Settled,
                        vars,
                    });
                }
            }
            for cs in pb_p.combat_status.iter().take(MAX_COMBAT_STATUSES) {
                if let Some(cidx) = reg.find_entity(cs.definition_id as u32) {
                    let tracked_vars = self
                        .entities
                        .get(&cs.id)
                        .map_or(&[][..], |r| r.vars.as_slice());
                    let vars = reconcile_entity_vars::<6>(reg, cidx, cs, tracked_vars);
                    ps.combat_statuses.push(CombatStatusInst {
                        uid: alloc_uid(),
                        def_idx: cidx,
                        entry_status: EntryStatusKind::Settled,
                        vars,
                    });
                }
            }

            let target_pile_len = pb_p.pile_card.len().min(MAX_PILE);
            if p_idx == me
                && let Some(cards) = deck_cards
            {
                // First resolve every pile card whose `pb_id` is already known in `EntityLedger`
                // (e.g., generated cards created in pile, or undrawn/switched-back initial cards).
                let mut resolved_slots: Vec<Option<CardInst>> = Vec::with_capacity(target_pile_len);
                let mut unknown_count = 0usize;
                for pb_c in pb_p.pile_card.iter().take(target_pile_len) {
                    if let Some(rec) = self.entities.get(&pb_c.id)
                        && rec.def_id != 0
                        && let Some(def_idx) = reg.find_entity(rec.def_id)
                    {
                        let (not_initial, uninit_vars) = match rec.origin {
                            CardOrigin::Generated { uninit_vars } => (true, uninit_vars),
                            CardOrigin::StolenFromOther => (
                                !ps.initial_pile_defs.is_empty()
                                    && !ps.initial_pile_defs.as_slice().contains(&def_idx),
                                false,
                            ),
                            _ => (false, false),
                        };
                        let vars = if uninit_vars {
                            [0; 4]
                        } else {
                            reconcile_entity_vars::<4>(reg, def_idx, pb_c, rec.vars.as_slice())
                        };
                        resolved_slots.push(Some(CardInst {
                            uid: alloc_uid(),
                            def_idx,
                            entry_status: EntryStatusKind::Settled,
                            not_initial,
                            uninit_vars,
                            is_revealed: false,
                            vars,
                        }));
                    } else {
                        unknown_count += 1;
                        resolved_slots.push(None);
                    }
                }

                // Subtract every initial-deck card known to have left the pile (or already placed in known_in_pile_ids).
                let mut rem_counts: HashMap<u32, usize> = HashMap::with_capacity(30);
                for &cid in cards {
                    *rem_counts.entry(cid).or_insert(0) += 1;
                }
                if self.own_deck.initial_seen_by_pb_id.is_empty() {
                    for &cid in seen_own_board_cards
                        .iter()
                        .chain(self.legacy_my_spent_cards.iter())
                    {
                        if let Some(cnt) = rem_counts.get_mut(&cid)
                            && *cnt > 0
                        {
                            *cnt -= 1;
                        }
                    }
                } else {
                    for (&_pb_id, &cid) in &self.own_deck.initial_seen_by_pb_id {
                        if let Some(cnt) = rem_counts.get_mut(&cid)
                            && *cnt > 0
                        {
                            *cnt -= 1;
                        }
                    }
                }

                let mut remaining: Vec<DefIdx> = Vec::with_capacity(unknown_count);
                for &cid in cards {
                    if remaining.len() >= unknown_count {
                        break;
                    }
                    if let Some(cnt) = rem_counts.get_mut(&cid)
                        && *cnt > 0
                    {
                        *cnt -= 1;
                        remaining.push(reg.find_entity(cid).unwrap_or(fallback_card));
                    }
                }
                while remaining.len() < unknown_count {
                    remaining.push(fallback_card);
                }
                let mut rem_iter = remaining.into_iter();
                for slot in resolved_slots {
                    if let Some(inst) = slot {
                        ps.pile.push(inst);
                    } else {
                        let def_idx = rem_iter.next().unwrap_or(fallback_card);
                        ps.pile.push(CardInst {
                            uid: alloc_uid(),
                            def_idx,
                            entry_status: EntryStatusKind::Settled,
                            not_initial: false,
                            uninit_vars: false,
                            is_revealed: false,
                            vars: [0; 4],
                        });
                    }
                }
            } else {
                for _ in 0..target_pile_len {
                    ps.pile.push(CardInst {
                        uid: alloc_uid(),
                        def_idx: fallback_card,
                        entry_status: EntryStatusKind::Settled,
                        not_initial: false,
                        uninit_vars: false,
                        is_revealed: false,
                        vars: [0; 4],
                    });
                }
            }

            let need_active_recovery = ps.active_char_uid.is_none()
                || (p_idx == me
                    && matches!(waiting, WaitingV2::Action { .. })
                    && !ps
                        .characters
                        .iter()
                        .any(|c| c.uid == ps.active_char_uid && c.alive));
            if should_recover_active
                && need_active_recovery
                && let Some(ch) = ps.characters.iter().find(|c| c.alive)
            {
                ps.active_char_uid = ch.uid;
            }
            ps.listen_dirty = true;
            players[p_idx] = ps;
        }

        // Remap `phase_damage_log` and `phase_reaction_log` onto projected shadow UIDs.
        // Upstream `game.ts:713` calls `clearPhaseLogs()` immediately before every `action` RPC.
        if !matches!(waiting, WaitingV2::Action { .. }) {
            for p_idx in 0..2usize {
                for rec in &self.phase_damage_log[p_idx] {
                    if let Some(&uid) = pb_char_to_uid.get(&rec.target_pb_id)
                        && players[p_idx].phase_damage_log.len() < MAX_PHASE_DAMAGE_LOG
                    {
                        let target_def_idx = reg
                            .find_char(rec.target_def_id)
                            .or_else(|| {
                                players[(rec.target_who & 1) as usize]
                                    .characters
                                    .iter()
                                    .find(|c| c.uid == uid)
                                    .map(|c| c.def_idx)
                            })
                            .unwrap_or(0);
                        players[p_idx].phase_damage_log.push(PhaseDamageRecord {
                            target_uid: uid,
                            target_def_idx,
                            target_who: rec.target_who,
                            flags: rec.flags,
                            dmg_types_mask: rec.dmg_types_mask,
                            total_value: rec.total_value,
                            hits: rec.hits,
                        });
                    }
                }
                for rec in &self.phase_reaction_log[p_idx] {
                    if players[p_idx].phase_reaction_log.len() < MAX_PHASE_REACTION_LOG {
                        players[p_idx].phase_reaction_log.push(PhaseReactionRecord {
                            via_who: rec.via_who,
                            target_who: rec.target_who,
                            target_slot: rec.target_slot,
                            from_damage: rec.from_damage,
                            reaction: rec.reaction,
                            caller_def_id: rec.caller_def_id,
                        });
                    }
                }
            }
        }

        let first_end_player = if self.first_end_player() <= 1 {
            self.first_end_player()
        } else if players[0].declared_end && !players[1].declared_end {
            0
        } else if players[1].declared_end && !players[0].declared_end {
            1
        } else {
            255
        };

        let mut opp_pub = retaim_core::v2::state::OppPublicTracker {
            hand_entered_round: [[0; MAX_HANDS]; 2],
            init_slot0_slot: [u8::MAX; 2],
            init_mulligan_count: self.init_mulligan_count,
            tuned_count: self.tuned_count,
            action_caused_ko: false,
            _pad: [0; 1],
        };
        for (p_idx, pb_p) in state.player.iter().take(2).enumerate() {
            for (hi, hc) in pb_p.hand_card.iter().take(MAX_HANDS).enumerate() {
                opp_pub.hand_entered_round[p_idx][hi] = self
                    .entities
                    .get(&hc.id)
                    .and_then(|r| r.entered_round)
                    .unwrap_or(0);
            }
            if let Some(s0_id) = self.init_slot0_pb_id[p_idx]
                && let Some(pos) = pb_p
                    .hand_card
                    .iter()
                    .take(MAX_HANDS)
                    .position(|c| c.id == s0_id)
            {
                opp_pub.init_slot0_slot[p_idx] = pos as u8;
            }
        }

        let mut gs = GameStateV2 {
            players,
            extensions: ExtensionsState {
                active_mask: if reg.extensions.len() >= 16 {
                    u16::MAX
                } else {
                    (1u16 << reg.extensions.len()) - 1
                },
                ..self.extensions
            },
            config: self.config,
            rng: RngV2::new_exact(1337),
            next_uid,
            phase,
            prev_phase: None,
            round: state.round_number.max(0) as u16,
            current_turn: state.current_turn.clamp(0, 1) as u8,
            round_first_player: self.round_first_player,
            first_end_player,
            public_played_buckets: self.public_played_buckets,
            opp_pub,
            winner: if let Some(w) = state.winner {
                w.clamp(0, 1) as u8
            } else {
                255
            },
            waiting,
            step_count: 0,
        };
        ensure_listen_masks(reg, &mut gs);

        let mut game =
            GameV2::from_shadow_state_with_fast(reg, gs, waiting, self.pending_action_is_fast);
        if phase == PhaseKind::Roll
            && let WaitingV2::RerollDice { who: w, .. } = waiting
            && let Some(ContFrame::RollPhase { rerolls_left, .. }) = game.stack.top_frame_mut()
        {
            // Patch the non-prompted seat symmetrically (`321002` allows P0 `reroll_count >= 2`,
            // alternating P0 -> P1 -> P0). Note: upstream masks opp `RerollDone.count = 0`, so if
            // opp keeps all on reroll #1, `budget - used[opp]` can conservatively overestimate by 1.
            let opp = (w ^ 1) as usize;
            rerolls_left[opp] =
                roll_reroll_budget(&state.player[opp]).saturating_sub(self.roll_rerolls_used[opp]);
        }
        for entry in self.newest_first().iter().rev() {
            game.history.push_front(*entry);
        }
        Some(game)
    }
}
