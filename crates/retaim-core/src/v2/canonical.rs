// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Exact 1:1 `CanonicalState` serializer matching `ts/src/canonical.ts` field-for-field
// (zero ignored fields, zero external crate dependencies).
// `retaim-diff` can compare `CanonicalState` directly or parse `serialize_canonical_json(reg, game)`
// into `serde_json::Value` against all upstream Vitest traces and live `ts/src/oracle/worker.ts`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::defs::RegistryV2;
use super::game::{GameV2, LegalActionV2};
use super::primitives::is_core_char_var_name;
use super::state::{
    CardInst, CharEntityInst, CharInst, CombatStatusInst, DicePoolV2, ExtensionsState, GameStateV2,
    PlayerStateV2, SummonInst, SupportInst, WaitingV2,
};
use super::types::{ExactCost, INVALID_DEF, OfficialId, PhaseKind, Uid, VarConfig};

pub type CanonicalVars = BTreeMap<&'static str, i32>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalAttachment {
    pub def_id: OfficialId,
    pub vars: CanonicalVars,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalEntity {
    pub def_id: OfficialId,
    pub vars: CanonicalVars,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalCard {
    pub def_id: OfficialId,
    pub vars: CanonicalVars,
    pub attachments: Vec<CanonicalAttachment>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalCharacter {
    pub def_id: OfficialId,
    pub hp: i32,
    pub max_hp: i32,
    pub alive: bool,
    pub energy: i32,
    pub max_energy: i32,
    pub aura: u8,
    pub extra_vars: CanonicalVars,
    pub entities: Vec<CanonicalEntity>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalRoundSkillEntry {
    pub char_def_id: OfficialId,
    pub skill_ids: Vec<OfficialId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalDamageEntry {
    pub dmg_type: u8,
    pub value: i32,
    pub reaction: Option<u16>,
    pub source_def_id: OfficialId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalPhaseDamageLogEntry {
    pub target_who: u8,
    pub target_slot: i32,
    pub target_def_id: OfficialId,
    pub total_value: i32,
    pub cause_defeated: bool,
    pub damages: Vec<CanonicalDamageEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalPhaseReactionLogEntry {
    pub reaction_type: u16,
    pub via_who: u8,
    pub target_who: u8,
    pub target_slot: i32,
    pub target_def_id: OfficialId,
    pub caller_def_id: OfficialId,
    pub from_damage: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalPlayer {
    pub active_slot: Option<usize>,
    pub dice: Vec<u8>,
    pub declared_end: bool,
    pub legend_used: bool,
    pub has_defeated: bool,
    pub can_charged: bool,
    pub plunging_status: u8,
    pub skip_next_turn: bool,
    pub defeated_switching: bool,
    pub initial_pile_def_ids: Vec<OfficialId>,
    pub round_skill_log: Vec<CanonicalRoundSkillEntry>,
    pub phase_damage_log: Vec<CanonicalPhaseDamageLogEntry>,
    pub phase_reaction_log: Vec<CanonicalPhaseReactionLogEntry>,
    pub hands: Vec<CanonicalCard>,
    pub pile: Vec<CanonicalCard>,
    pub summons: Vec<CanonicalEntity>,
    pub supports: Vec<CanonicalEntity>,
    pub combat_statuses: Vec<CanonicalEntity>,
    pub characters: Vec<CanonicalCharacter>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CanonicalExtState {
    Absorbed([Vec<u8>; 2]),
    BoolPair {
        field: &'static str,
        values: [bool; 2],
    },
    IntPair {
        field: &'static str,
        values: [u16; 2],
    },
    DefListPair {
        field: &'static str,
        values: [Vec<OfficialId>; 2],
    },
    DamageTypeListPair([Vec<u8>; 2]),
    SupportAndSummonsCount {
        summons: [u16; 2],
        supports: [u16; 2],
    },
    Empty,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalExtension {
    pub id: OfficialId,
    pub state: CanonicalExtState,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalTarget {
    pub area: &'static str,
    pub slot: i32,
    pub entity_slot: Option<usize>,
    pub def_id: OfficialId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalCostEntry {
    pub cost_type: u8,
    pub count: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CanonicalAction {
    UseSkill {
        source: &'static str,
        skill_slot: usize,
        skill_def_id: OfficialId,
        caller_def_id: OfficialId,
        targets: Vec<CanonicalTarget>,
        required_cost: Vec<CanonicalCostEntry>,
        is_fast: bool,
    },
    PlayCard {
        hand_idx: usize,
        card_def_id: OfficialId,
        targets: Vec<CanonicalTarget>,
        will_be_effectless: bool,
        required_cost: Vec<CanonicalCostEntry>,
        is_fast: bool,
    },
    ElementalTuning {
        hand_idx: usize,
        card_def_id: OfficialId,
        target_dice: u8,
        allow_tuning_any_dice: bool,
        required_cost: Vec<CanonicalCostEntry>,
        is_fast: bool,
    },
    SwitchActive {
        target_slot: usize,
        char_def_id: OfficialId,
        required_cost: Vec<CanonicalCostEntry>,
        is_fast: bool,
    },
    DeclareEnd {
        required_cost: Vec<CanonicalCostEntry>,
        is_fast: bool,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalSelectOption {
    pub key: String,
    pub text: String,
    pub title: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CanonicalWaiting {
    GameOver,
    SwitchHands {
        actor: u8,
        hand_count: usize,
    },
    ChooseActive {
        actor: u8,
        candidate_slots: Vec<usize>,
    },
    RerollDice {
        actor: u8,
    },
    Action {
        actor: u8,
    },
    SelectCard {
        actor: u8,
        candidate_def_ids: Vec<OfficialId>,
    },
    SelectOption {
        actor: u8,
        prompt: String,
        options: Vec<CanonicalSelectOption>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalState {
    pub phase: &'static str,
    pub prev_phase: Option<&'static str>,
    pub round: u16,
    pub current_turn: u8,
    pub winner: Option<u8>,
    pub rng_state: u32,
    pub waiting: Option<CanonicalWaiting>,
    pub extensions: Vec<CanonicalExtension>,
    pub players: [CanonicalPlayer; 2],
    pub legal_actions: Option<Vec<CanonicalAction>>,
}

/// Build a strongly-typed `CanonicalState` matching `ts/src/canonical.ts` 1:1.
pub fn serialize_canonical_state(reg: &RegistryV2, game: &GameV2) -> CanonicalState {
    let state = &game.state;
    let waiting = serialize_waiting(reg, state);
    let legal_actions = match state.waiting {
        WaitingV2::Action { who } => Some(
            game.legal_actions(reg)
                .into_iter()
                .map(|act| canonicalize_legal_action(reg, state, who, act))
                .collect(),
        ),
        _ => None,
    };

    CanonicalState {
        phase: phase_to_str(state.phase),
        prev_phase: state.prev_phase.map(phase_to_str),
        round: state.round,
        current_turn: state.current_turn,
        winner: if state.winner < 2 {
            Some(state.winner)
        } else {
            None
        },
        rng_state: state.rng.raw_state(),
        waiting,
        extensions: serialize_extensions(reg, &state.extensions),
        players: [
            serialize_player(reg, state, &state.players[0]),
            serialize_player(reg, state, &state.players[1]),
        ],
        legal_actions,
    }
}

/// Serialize `GameV2` directly to an exact canonical JSON string matching `ts/src/canonical.ts`.
pub fn serialize_canonical_json(reg: &RegistryV2, game: &GameV2) -> String {
    serialize_canonical_state(reg, game).to_json_string()
}

/// Serialize `ExactCost` to sorted non-zero `CanonicalCostEntry` entries (`canonical.ts:334-344`).
pub fn serialize_required_cost(cost: ExactCost) -> Vec<CanonicalCostEntry> {
    let mut out = Vec::new();
    for (ty, &cnt) in cost.counts.iter().enumerate() {
        if cnt != 0 {
            out.push(CanonicalCostEntry {
                cost_type: ty as u8,
                count: cnt,
            });
        }
    }
    out
}

/// Exact port of `resolveTargetRef(state, actorWho, entityId)` (`ts/src/canonical.ts:346-463`).
pub fn resolve_target_ref(
    reg: &RegistryV2,
    state: &GameStateV2,
    actor_who: u8,
    uid: Uid,
) -> CanonicalTarget {
    let me = &state.players[(actor_who & 1) as usize];
    let opp = &state.players[((actor_who & 1) ^ 1) as usize];

    if let Some(i) = me.characters.iter().position(|c| c.uid == uid) {
        return CanonicalTarget {
            area: "my_char",
            slot: i as i32,
            entity_slot: None,
            def_id: reg.characters[me.characters[i].def_idx as usize].official_id,
        };
    }
    if let Some(i) = opp.characters.iter().position(|c| c.uid == uid) {
        return CanonicalTarget {
            area: "opp_char",
            slot: i as i32,
            entity_slot: None,
            def_id: reg.characters[opp.characters[i].def_idx as usize].official_id,
        };
    }
    if let Some(i) = me.supports.iter().position(|s| s.uid == uid) {
        return CanonicalTarget {
            area: "my_support",
            slot: i as i32,
            entity_slot: None,
            def_id: reg.entities[me.supports.as_slice()[i].def_idx as usize].official_id,
        };
    }
    if let Some(i) = opp.supports.iter().position(|s| s.uid == uid) {
        return CanonicalTarget {
            area: "opp_support",
            slot: i as i32,
            entity_slot: None,
            def_id: reg.entities[opp.supports.as_slice()[i].def_idx as usize].official_id,
        };
    }
    if let Some(i) = me.summons.iter().position(|s| s.uid == uid) {
        return CanonicalTarget {
            area: "my_summon",
            slot: i as i32,
            entity_slot: None,
            def_id: reg.entities[me.summons.as_slice()[i].def_idx as usize].official_id,
        };
    }
    if let Some(i) = opp.summons.iter().position(|s| s.uid == uid) {
        return CanonicalTarget {
            area: "opp_summon",
            slot: i as i32,
            entity_slot: None,
            def_id: reg.entities[opp.summons.as_slice()[i].def_idx as usize].official_id,
        };
    }
    if let Some(i) = me.combat_statuses.iter().position(|s| s.uid == uid) {
        return CanonicalTarget {
            area: "my_combat_status",
            slot: i as i32,
            entity_slot: None,
            def_id: reg.entities[me.combat_statuses.as_slice()[i].def_idx as usize].official_id,
        };
    }
    if let Some(i) = opp.combat_statuses.iter().position(|s| s.uid == uid) {
        return CanonicalTarget {
            area: "opp_combat_status",
            slot: i as i32,
            entity_slot: None,
            def_id: reg.entities[opp.combat_statuses.as_slice()[i].def_idx as usize].official_id,
        };
    }
    if let Some(i) = me.hands.iter().position(|h| h.uid == uid) {
        return CanonicalTarget {
            area: "my_hand",
            slot: i as i32,
            entity_slot: None,
            def_id: reg.entities[me.hands.as_slice()[i].def_idx as usize].official_id,
        };
    }
    if let Some(i) = opp.hands.iter().position(|h| h.uid == uid) {
        return CanonicalTarget {
            area: "opp_hand",
            slot: i as i32,
            entity_slot: None,
            def_id: reg.entities[opp.hands.as_slice()[i].def_idx as usize].official_id,
        };
    }
    for (ci, ch) in me.characters.iter().enumerate() {
        if let Some(ei) = ch.entities.iter().position(|e| e.uid == uid) {
            return CanonicalTarget {
                area: "my_char_entity",
                slot: ci as i32,
                entity_slot: Some(ei),
                def_id: reg.entities[ch.entities.as_slice()[ei].def_idx as usize].official_id,
            };
        }
    }
    for (ci, ch) in opp.characters.iter().enumerate() {
        if let Some(ei) = ch.entities.iter().position(|e| e.uid == uid) {
            return CanonicalTarget {
                area: "opp_char_entity",
                slot: ci as i32,
                entity_slot: Some(ei),
                def_id: reg.entities[ch.entities.as_slice()[ei].def_idx as usize].official_id,
            };
        }
    }
    CanonicalTarget {
        area: "unknown",
        slot: -1,
        entity_slot: None,
        def_id: 0,
    }
}

fn phase_to_str(phase: PhaseKind) -> &'static str {
    match phase {
        PhaseKind::InitHands => "initHands",
        PhaseKind::InitActives => "initActives",
        PhaseKind::Roll => "roll",
        PhaseKind::Action => "action",
        PhaseKind::End => "end",
        PhaseKind::GameEnd => "gameEnd",
    }
}

fn serialize_waiting(reg: &RegistryV2, state: &GameStateV2) -> Option<CanonicalWaiting> {
    match state.waiting {
        WaitingV2::GameOver => Some(CanonicalWaiting::GameOver),
        WaitingV2::SwitchHands { who } => Some(CanonicalWaiting::SwitchHands {
            actor: who,
            hand_count: state.players[who as usize].hands.len(),
        }),
        WaitingV2::ChooseActive { who, is_init } => {
            let p = &state.players[who as usize];
            let candidate_slots = p
                .characters
                .iter()
                .enumerate()
                .filter(|(_, ch)| ch.alive && (is_init || ch.uid != p.active_char_uid))
                .map(|(slot, _)| slot)
                .collect();
            Some(CanonicalWaiting::ChooseActive {
                actor: who,
                candidate_slots,
            })
        }
        WaitingV2::RerollDice { who, .. } => Some(CanonicalWaiting::RerollDice { actor: who }),
        WaitingV2::Action { who } => Some(CanonicalWaiting::Action { actor: who }),
        WaitingV2::SelectCard {
            who,
            count,
            candidates,
            ..
        } => {
            let mut defs = Vec::with_capacity(count as usize);
            for &didx in candidates.iter().take(count as usize) {
                if didx != INVALID_DEF {
                    defs.push(reg.entities[didx as usize].official_id);
                }
            }
            Some(CanonicalWaiting::SelectCard {
                actor: who,
                candidate_def_ids: defs,
            })
        }
        WaitingV2::SelectOption { who, count } => {
            let options = (0..count)
                .map(|i| CanonicalSelectOption {
                    key: i.to_string(),
                    text: String::new(),
                    title: None,
                })
                .collect();
            Some(CanonicalWaiting::SelectOption {
                actor: who,
                prompt: String::new(),
                options,
            })
        }
    }
}

fn canonicalize_legal_action(
    reg: &RegistryV2,
    state: &GameStateV2,
    who: u8,
    act: LegalActionV2,
) -> CanonicalAction {
    match act {
        LegalActionV2::UseSkill {
            is_technique,
            skill_slot,
            skill_idx,
            caller_def_idx,
            targets,
            target_len,
            cost,
            is_fast,
            ..
        } => {
            let caller_def_id = if is_technique {
                reg.entities[caller_def_idx as usize].official_id
            } else {
                reg.characters[caller_def_idx as usize].official_id
            };
            let canon_targets = (0..target_len as usize)
                .map(|i| resolve_target_ref(reg, state, who, targets[i]))
                .collect();
            CanonicalAction::UseSkill {
                source: if is_technique { "technique" } else { "innate" },
                skill_slot: skill_slot as usize,
                skill_def_id: reg.skills[skill_idx as usize].official_id,
                caller_def_id,
                targets: canon_targets,
                required_cost: serialize_required_cost(cost),
                is_fast,
            }
        }
        LegalActionV2::PlayCard {
            hand_idx,
            card_def_idx,
            targets,
            target_len,
            will_be_effectless,
            cost,
            is_fast,
            ..
        } => {
            let canon_targets = (0..target_len as usize)
                .map(|i| resolve_target_ref(reg, state, who, targets[i]))
                .collect();
            CanonicalAction::PlayCard {
                hand_idx: hand_idx as usize,
                card_def_id: reg.entities[card_def_idx as usize].official_id,
                targets: canon_targets,
                will_be_effectless,
                required_cost: serialize_required_cost(cost),
                is_fast,
            }
        }
        LegalActionV2::ElementalTuning {
            hand_idx,
            card_def_idx,
            target_dice,
            allow_tuning_any_dice,
            cost,
            is_fast,
            ..
        } => CanonicalAction::ElementalTuning {
            hand_idx: hand_idx as usize,
            card_def_id: reg.entities[card_def_idx as usize].official_id,
            target_dice: target_dice as u8,
            allow_tuning_any_dice,
            required_cost: serialize_required_cost(cost),
            is_fast,
        },
        LegalActionV2::SwitchActive {
            target_slot,
            char_def_idx,
            cost,
            is_fast,
            ..
        } => CanonicalAction::SwitchActive {
            target_slot: target_slot as usize,
            char_def_id: reg.characters[char_def_idx as usize].official_id,
            required_cost: serialize_required_cost(cost),
            is_fast,
        },
        LegalActionV2::DeclareEnd { cost, is_fast } => CanonicalAction::DeclareEnd {
            required_cost: serialize_required_cost(cost),
            is_fast,
        },
    }
}

fn serialize_dice_numeric(dice: DicePoolV2) -> Vec<u8> {
    let mut out = Vec::with_capacity(dice.total() as usize);
    // Cryo(1)..=Dendro(7), then Omni(8) matches `canonical.ts:973` numeric sort!
    for elem in 1..=7usize {
        for _ in 0..dice.count_lane(elem) {
            out.push(elem as u8);
        }
    }
    out.extend(std::iter::repeat_n(8u8, usize::from(dice.count_lane(0))));
    out
}

fn serialize_vars(reg: &RegistryV2, configs: &[VarConfig], values: &[i32]) -> CanonicalVars {
    let mut map = BTreeMap::new();
    for (slot, vc) in configs.iter().enumerate() {
        if let Some(&v) = values.get(slot) {
            map.insert(reg.var_names[vc.var_id as usize], v);
        }
    }
    map
}

fn serialize_char_extra_vars(reg: &RegistryV2, ch: &CharInst) -> CanonicalVars {
    let mut map = BTreeMap::new();
    let cdef = &reg.characters[ch.def_idx as usize];
    let mut extra_idx = 0usize;
    for vc in cdef.var_configs {
        let name = reg.var_names[vc.var_id as usize];
        if !is_core_char_var_name(name) {
            if let Some(&v) = ch.extra_vars.get(extra_idx) {
                map.insert(name, v);
            }
            extra_idx += 1;
        }
    }
    map
}

fn serialize_char_entity(reg: &RegistryV2, ce: &CharEntityInst) -> CanonicalEntity {
    let ed = &reg.entities[ce.def_idx as usize];
    CanonicalEntity {
        def_id: ed.official_id,
        vars: serialize_vars(reg, ed.var_configs, &ce.vars),
    }
}

fn serialize_combat_status(reg: &RegistryV2, cs: &CombatStatusInst) -> CanonicalEntity {
    let ed = &reg.entities[cs.def_idx as usize];
    CanonicalEntity {
        def_id: ed.official_id,
        vars: serialize_vars(reg, ed.var_configs, &cs.vars),
    }
}

fn serialize_summon(reg: &RegistryV2, sm: &SummonInst) -> CanonicalEntity {
    let ed = &reg.entities[sm.def_idx as usize];
    CanonicalEntity {
        def_id: ed.official_id,
        vars: serialize_vars(reg, ed.var_configs, &sm.vars),
    }
}

fn serialize_support(reg: &RegistryV2, sp: &SupportInst) -> CanonicalEntity {
    let ed = &reg.entities[sp.def_idx as usize];
    CanonicalEntity {
        def_id: ed.official_id,
        vars: serialize_vars(reg, ed.var_configs, &sp.vars),
    }
}

fn serialize_card(reg: &RegistryV2, p: &PlayerStateV2, card: &CardInst) -> CanonicalCard {
    let ed = &reg.entities[card.def_idx as usize];
    let attachments = p
        .attachments
        .iter()
        .filter(|a| a.host_uid == card.uid)
        .map(|a| {
            let aed = &reg.entities[a.def_idx as usize];
            CanonicalAttachment {
                def_id: aed.official_id,
                vars: serialize_vars(reg, aed.var_configs, &[a.layer]),
            }
        })
        .collect();
    CanonicalCard {
        def_id: ed.official_id,
        vars: if card.uninit_vars {
            BTreeMap::new()
        } else {
            serialize_vars(reg, ed.var_configs, &card.vars)
        },
        attachments,
    }
}

fn serialize_character(reg: &RegistryV2, ch: &CharInst) -> CanonicalCharacter {
    CanonicalCharacter {
        def_id: reg.characters[ch.def_idx as usize].official_id,
        hp: ch.hp,
        max_hp: ch.max_hp,
        alive: ch.alive,
        energy: ch.energy,
        max_energy: ch.max_energy,
        aura: ch.aura as u8,
        extra_vars: serialize_char_extra_vars(reg, ch),
        entities: ch
            .entities
            .iter()
            .map(|ce| serialize_char_entity(reg, ce))
            .collect(),
    }
}

fn serialize_player(reg: &RegistryV2, state: &GameStateV2, p: &PlayerStateV2) -> CanonicalPlayer {
    let mut initial_pile_def_ids: Vec<OfficialId> = p
        .initial_pile_defs
        .iter()
        .map(|&d| reg.entities[d as usize].official_id)
        .collect();
    initial_pile_def_ids.sort_unstable();

    // Group `round_skill_log` by character official ID, sorted ascending by `char_def_id`.
    let mut skill_map: BTreeMap<OfficialId, Vec<OfficialId>> = BTreeMap::new();
    for entry in p.round_skill_log.iter() {
        let char_off = reg.characters[entry.char_def_idx as usize].official_id;
        let vec = skill_map.entry(char_off).or_default();
        if entry.skill_idx != super::types::INVALID_SKILL {
            vec.push(reg.skills[entry.skill_idx as usize].official_id);
        }
    }
    let round_skill_log = skill_map
        .into_iter()
        .map(|(char_def_id, skill_ids)| CanonicalRoundSkillEntry {
            char_def_id,
            skill_ids,
        })
        .collect();

    let phase_damage_log = p
        .phase_damage_log
        .iter()
        .map(|rec| {
            let target_p = &state.players[(rec.target_who & 1) as usize];
            let slot_opt = target_p
                .characters
                .iter()
                .position(|c| c.uid == rec.target_uid);
            let target_def_id = reg
                .characters
                .get(rec.target_def_idx as usize)
                .map_or(0, |c| c.official_id);
            CanonicalPhaseDamageLogEntry {
                target_who: rec.target_who,
                target_slot: slot_opt.map_or(-1, |s| s as i32),
                target_def_id,
                total_value: i32::from(rec.total_value),
                cause_defeated: (rec.flags & 1) != 0,
                damages: rec
                    .hits
                    .iter()
                    .map(|h| CanonicalDamageEntry {
                        source_def_id: h.source_def_id,
                        dmg_type: h.dmg_type,
                        value: i32::from(h.value),
                        reaction: if h.reaction == 0 {
                            None
                        } else {
                            Some(h.reaction)
                        },
                    })
                    .collect(),
            }
        })
        .collect();

    let phase_reaction_log = p
        .phase_reaction_log
        .iter()
        .map(|rec| {
            let target_p = &state.players[(rec.target_who & 1) as usize];
            let target_def_id = target_p
                .characters
                .get(rec.target_slot as usize)
                .map_or(0, |c| reg.characters[c.def_idx as usize].official_id);
            CanonicalPhaseReactionLogEntry {
                reaction_type: rec.reaction,
                via_who: rec.via_who,
                target_who: rec.target_who,
                target_slot: i32::from(rec.target_slot),
                target_def_id,
                caller_def_id: rec.caller_def_id,
                from_damage: rec.from_damage,
            }
        })
        .collect();

    CanonicalPlayer {
        active_slot: p.active_slot(),
        dice: serialize_dice_numeric(p.dice),
        declared_end: p.declared_end,
        legend_used: p.legend_used,
        has_defeated: p.has_defeated,
        can_charged: p.can_charged,
        plunging_status: p.plunging as u8,
        skip_next_turn: p.skip_next_turn,
        defeated_switching: p.defeated_switching,
        initial_pile_def_ids,
        round_skill_log,
        phase_damage_log,
        phase_reaction_log,
        hands: p.hands.iter().map(|c| serialize_card(reg, p, c)).collect(),
        pile: p.pile.iter().map(|c| serialize_card(reg, p, c)).collect(),
        summons: p.summons.iter().map(|s| serialize_summon(reg, s)).collect(),
        supports: p
            .supports
            .iter()
            .map(|s| serialize_support(reg, s))
            .collect(),
        combat_statuses: p
            .combat_statuses
            .iter()
            .map(|cs| serialize_combat_status(reg, cs))
            .collect(),
        characters: p
            .characters
            .iter()
            .map(|ch| serialize_character(reg, ch))
            .collect(),
    }
}

fn serialize_extensions(reg: &RegistryV2, ex: &ExtensionsState) -> Vec<CanonicalExtension> {
    let defs_to_ids = |defs: &[super::types::DefIdx]| -> Vec<OfficialId> {
        defs.iter()
            .map(|&d| reg.entities[d as usize].official_id)
            .collect()
    };

    let mut out = Vec::with_capacity(reg.extensions.len());
    for (idx, ext) in reg.extensions.iter().enumerate() {
        if idx < 16 && (ex.active_mask & (1u16 << idx)) == 0 {
            continue;
        }
        let state = match ext.official_id {
            50002602 => CanonicalExtState::Absorbed([
                ex.absorbed[0].as_slice().to_vec(),
                ex.absorbed[1].as_slice().to_vec(),
            ]),
            50011013 => CanonicalExtState::BoolPair {
                field: "used",
                values: ex.frostflake_used,
            },
            50012176 => CanonicalExtState::IntPair {
                field: "reactionCount",
                values: ex.lunar_reaction_count,
            },
            50021052 => CanonicalExtState::IntPair {
                field: "usedCount",
                values: ex.radiance_in_flux_count,
            },
            50211081 => CanonicalExtState::IntPair {
                field: "count",
                values: ex.rite_of_resurrection_count,
            },
            50301306 => CanonicalExtState::IntPair {
                field: "techniquesPlayedCount",
                values: ex.techniques_played_count,
            },
            50303141 => CanonicalExtState::IntPair {
                field: "count",
                values: ex.cold_water_play_card_count,
            },
            50311308 => CanonicalExtState::DefListPair {
                field: "defIds",
                values: [
                    defs_to_ids(ex.non_initial_played[0].as_slice()),
                    defs_to_ids(ex.non_initial_played[1].as_slice()),
                ],
            },
            50322022 => CanonicalExtState::IntPair {
                field: "disposedSupportCount",
                values: ex.disposed_support_count,
            },
            50322023 => CanonicalExtState::DamageTypeListPair([
                ex.damage_types[0].as_slice().to_vec(),
                ex.damage_types[1].as_slice().to_vec(),
            ]),
            50323006 => CanonicalExtState::DefListPair {
                field: "played",
                values: [
                    defs_to_ids(ex.card_played[0].as_slice()),
                    defs_to_ids(ex.card_played[1].as_slice()),
                ],
            },
            50332024 => CanonicalExtState::BoolPair {
                field: "first",
                values: ex.lyresong_is_first,
            },
            50332051 => CanonicalExtState::SupportAndSummonsCount {
                summons: [
                    ex.disposed_support_and_summons[0].1,
                    ex.disposed_support_and_summons[1].1,
                ],
                supports: [
                    ex.disposed_support_and_summons[0].0,
                    ex.disposed_support_and_summons[1].0,
                ],
            },
            _ => CanonicalExtState::Empty,
        };
        out.push(CanonicalExtension {
            id: ext.official_id,
            state,
        });
    }
    out.sort_unstable_by_key(|e| e.id);
    out
}

// -----------------------------------------------------------------------------
// Zero-Dependency Canonical JSON Writer
// -----------------------------------------------------------------------------

impl CanonicalState {
    pub fn to_json_string(&self) -> String {
        let mut s = String::with_capacity(4096);
        s.push_str("{\"phase\":");
        write_json_str(&mut s, self.phase);
        s.push_str(",\"prev_phase\":");
        match self.prev_phase {
            Some(p) => write_json_str(&mut s, p),
            None => s.push_str("null"),
        }
        let _ = write!(
            s,
            ",\"round\":{},\"current_turn\":{},\"winner\":",
            self.round, self.current_turn
        );
        match self.winner {
            Some(w) => {
                let _ = write!(s, "{w}");
            }
            None => s.push_str("null"),
        }
        let _ = write!(s, ",\"rng_state\":{},\"waiting\":", self.rng_state);
        match &self.waiting {
            Some(w) => write_waiting(&mut s, w),
            None => s.push_str("null"),
        }
        s.push_str(",\"extensions\":[");
        for (i, ext) in self.extensions.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_extension(&mut s, ext);
        }
        s.push_str("],\"players\":[");
        write_player(&mut s, &self.players[0]);
        s.push(',');
        write_player(&mut s, &self.players[1]);
        s.push_str("],\"legal_actions\":");
        match &self.legal_actions {
            None => s.push_str("null"),
            Some(acts) => {
                s.push('[');
                for (i, act) in acts.iter().enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    write_action(&mut s, act);
                }
                s.push(']');
            }
        }
        s.push('}');
        s
    }
}

fn write_json_str(out: &mut String, val: &str) {
    out.push('"');
    for ch in val.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_u8_array(out: &mut String, vals: &[u8]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

fn write_u32_array(out: &mut String, vals: &[u32]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

fn write_usize_array(out: &mut String, vals: &[usize]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

fn write_vars(out: &mut String, vars: &CanonicalVars) {
    out.push('{');
    for (i, (&k, &v)) in vars.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_str(out, k);
        let _ = write!(out, ":{v}");
    }
    out.push('}');
}

fn write_waiting(out: &mut String, w: &CanonicalWaiting) {
    match w {
        CanonicalWaiting::GameOver => {
            out.push_str("{\"kind\":\"game_over\",\"actor\":null}");
        }
        CanonicalWaiting::SwitchHands { actor, hand_count } => {
            let _ = write!(
                out,
                "{{\"kind\":\"switch_hands\",\"actor\":{actor},\"hand_count\":{hand_count}}}"
            );
        }
        CanonicalWaiting::ChooseActive {
            actor,
            candidate_slots,
        } => {
            let _ = write!(
                out,
                "{{\"kind\":\"choose_active\",\"actor\":{actor},\"candidate_slots\":"
            );
            write_usize_array(out, candidate_slots);
            out.push('}');
        }
        CanonicalWaiting::RerollDice { actor } => {
            let _ = write!(out, "{{\"kind\":\"reroll_dice\",\"actor\":{actor}}}");
        }
        CanonicalWaiting::Action { actor } => {
            let _ = write!(out, "{{\"kind\":\"action\",\"actor\":{actor}}}");
        }
        CanonicalWaiting::SelectCard {
            actor,
            candidate_def_ids,
        } => {
            let _ = write!(
                out,
                "{{\"kind\":\"select_card\",\"actor\":{actor},\"candidate_def_ids\":"
            );
            write_u32_array(out, candidate_def_ids);
            out.push('}');
        }
        CanonicalWaiting::SelectOption {
            actor,
            prompt,
            options,
        } => {
            let _ = write!(
                out,
                "{{\"kind\":\"select_option\",\"actor\":{actor},\"prompt\":"
            );
            write_json_str(out, prompt);
            out.push_str(",\"options\":[");
            for (i, opt) in options.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"key\":");
                write_json_str(out, &opt.key);
                out.push_str(",\"text\":");
                write_json_str(out, &opt.text);
                out.push_str(",\"title\":");
                match &opt.title {
                    Some(t) => write_json_str(out, t),
                    None => out.push_str("null"),
                }
                out.push('}');
            }
            out.push_str("]}");
        }
    }
}

fn write_extension(out: &mut String, ext: &CanonicalExtension) {
    let _ = write!(out, "{{\"id\":{},\"state\":", ext.id);
    match &ext.state {
        CanonicalExtState::Absorbed([a0, a1]) => {
            out.push_str("{\"absorbed\":[");
            write_u8_array(out, a0);
            out.push(',');
            write_u8_array(out, a1);
            out.push_str("]}");
        }
        CanonicalExtState::BoolPair { field, values } => {
            out.push('{');
            write_json_str(out, field);
            let _ = write!(out, ":[{},{}]}}", values[0], values[1]);
        }
        CanonicalExtState::IntPair { field, values } => {
            out.push('{');
            write_json_str(out, field);
            let _ = write!(out, ":[{},{}]}}", values[0], values[1]);
        }
        CanonicalExtState::DefListPair { field, values } => {
            out.push('{');
            write_json_str(out, field);
            out.push_str(":[");
            write_u32_array(out, &values[0]);
            out.push(',');
            write_u32_array(out, &values[1]);
            out.push_str("]}");
        }
        CanonicalExtState::DamageTypeListPair([d0, d1]) => {
            out.push_str("{\"damages\":[");
            write_u8_array(out, d0);
            out.push(',');
            write_u8_array(out, d1);
            out.push_str("]}");
        }
        CanonicalExtState::SupportAndSummonsCount { summons, supports } => {
            let _ = write!(
                out,
                "{{\"disposedSummonsCount\":[{},{}],\"disposedSupportCount\":[{},{}]}}",
                summons[0], summons[1], supports[0], supports[1]
            );
        }
        CanonicalExtState::Empty => out.push_str("{}"),
    }
    out.push('}');
}

fn write_entity(out: &mut String, ent: &CanonicalEntity) {
    let _ = write!(out, "{{\"def_id\":{},\"vars\":", ent.def_id);
    write_vars(out, &ent.vars);
    out.push('}');
}

fn write_card(out: &mut String, card: &CanonicalCard) {
    let _ = write!(out, "{{\"def_id\":{},\"vars\":", card.def_id);
    write_vars(out, &card.vars);
    out.push_str(",\"attachments\":[");
    for (i, att) in card.attachments.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"def_id\":{},\"vars\":", att.def_id);
        write_vars(out, &att.vars);
        out.push('}');
    }
    out.push_str("]}");
}

fn write_character(out: &mut String, ch: &CanonicalCharacter) {
    let _ = write!(
        out,
        "{{\"def_id\":{},\"hp\":{},\"max_hp\":{},\"alive\":{},\"energy\":{},\"max_energy\":{},\"aura\":{},\"extra_vars\":",
        ch.def_id, ch.hp, ch.max_hp, ch.alive, ch.energy, ch.max_energy, ch.aura
    );
    write_vars(out, &ch.extra_vars);
    out.push_str(",\"entities\":[");
    for (i, ent) in ch.entities.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_entity(out, ent);
    }
    out.push_str("]}");
}

fn write_player(out: &mut String, p: &CanonicalPlayer) {
    out.push_str("{\"active_slot\":");
    match p.active_slot {
        Some(s) => {
            let _ = write!(out, "{s}");
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"dice\":");
    write_u8_array(out, &p.dice);
    let _ = write!(
        out,
        ",\"declared_end\":{},\"legend_used\":{},\"has_defeated\":{},\"can_charged\":{},\"plunging_status\":{},\"skip_next_turn\":{},\"defeated_switching\":{},\"initial_pile_def_ids\":",
        p.declared_end,
        p.legend_used,
        p.has_defeated,
        p.can_charged,
        p.plunging_status,
        p.skip_next_turn,
        p.defeated_switching
    );
    write_u32_array(out, &p.initial_pile_def_ids);

    out.push_str(",\"round_skill_log\":[");
    for (i, r) in p.round_skill_log.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"char_def_id\":{},\"skill_ids\":", r.char_def_id);
        write_u32_array(out, &r.skill_ids);
        out.push('}');
    }

    out.push_str("],\"phase_damage_log\":[");
    for (i, d) in p.phase_damage_log.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"target_who\":{},\"target_slot\":{},\"target_def_id\":{},\"total_value\":{},\"cause_defeated\":{},\"damages\":[",
            d.target_who, d.target_slot, d.target_def_id, d.total_value, d.cause_defeated
        );
        for (j, hit) in d.damages.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"type\":{},\"value\":{},\"reaction\":",
                hit.dmg_type, hit.value
            );
            match hit.reaction {
                Some(r) => {
                    let _ = write!(out, "{r}");
                }
                None => out.push_str("null"),
            }
            let _ = write!(out, ",\"source_def_id\":{}}}", hit.source_def_id);
        }
        out.push_str("]}");
    }

    out.push_str("],\"phase_reaction_log\":[");
    for (i, r) in p.phase_reaction_log.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"type\":{},\"via_who\":{},\"target_who\":{},\"target_slot\":{},\"target_def_id\":{},\"caller_def_id\":{},\"from_damage\":{}}}",
            r.reaction_type,
            r.via_who,
            r.target_who,
            r.target_slot,
            r.target_def_id,
            r.caller_def_id,
            r.from_damage
        );
    }

    out.push_str("],\"hands\":[");
    for (i, c) in p.hands.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_card(out, c);
    }
    out.push_str("],\"pile\":[");
    for (i, c) in p.pile.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_card(out, c);
    }
    out.push_str("],\"summons\":[");
    for (i, e) in p.summons.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_entity(out, e);
    }
    out.push_str("],\"supports\":[");
    for (i, e) in p.supports.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_entity(out, e);
    }
    out.push_str("],\"combat_statuses\":[");
    for (i, e) in p.combat_statuses.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_entity(out, e);
    }
    out.push_str("],\"characters\":[");
    for (i, ch) in p.characters.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_character(out, ch);
    }
    out.push_str("]}");
}

fn write_target(out: &mut String, t: &CanonicalTarget) {
    out.push_str("{\"area\":");
    write_json_str(out, t.area);
    let _ = write!(out, ",\"slot\":{}", t.slot);
    if let Some(es) = t.entity_slot {
        let _ = write!(out, ",\"entity_slot\":{es}");
    }
    let _ = write!(out, ",\"def_id\":{}}}", t.def_id);
}

fn write_cost(out: &mut String, costs: &[CanonicalCostEntry]) {
    out.push('[');
    for (i, c) in costs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"type\":{},\"count\":{}}}", c.cost_type, c.count);
    }
    out.push(']');
}

fn write_action(out: &mut String, act: &CanonicalAction) {
    match act {
        CanonicalAction::UseSkill {
            source,
            skill_slot,
            skill_def_id,
            caller_def_id,
            targets,
            required_cost,
            is_fast,
        } => {
            out.push_str("{\"kind\":\"use_skill\",\"source\":");
            write_json_str(out, source);
            let _ = write!(
                out,
                ",\"skill_slot\":{skill_slot},\"skill_def_id\":{skill_def_id},\"caller_def_id\":{caller_def_id},\"targets\":["
            );
            for (i, t) in targets.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_target(out, t);
            }
            out.push_str("],\"required_cost\":");
            write_cost(out, required_cost);
            let _ = write!(out, ",\"is_fast\":{is_fast}}}");
        }
        CanonicalAction::PlayCard {
            hand_idx,
            card_def_id,
            targets,
            will_be_effectless,
            required_cost,
            is_fast,
        } => {
            let _ = write!(
                out,
                "{{\"kind\":\"play_card\",\"hand_idx\":{hand_idx},\"card_def_id\":{card_def_id},\"targets\":["
            );
            for (i, t) in targets.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_target(out, t);
            }
            let _ = write!(
                out,
                "],\"will_be_effectless\":{will_be_effectless},\"required_cost\":"
            );
            write_cost(out, required_cost);
            let _ = write!(out, ",\"is_fast\":{is_fast}}}");
        }
        CanonicalAction::ElementalTuning {
            hand_idx,
            card_def_id,
            target_dice,
            allow_tuning_any_dice,
            required_cost,
            is_fast,
        } => {
            let _ = write!(
                out,
                "{{\"kind\":\"elemental_tuning\",\"hand_idx\":{hand_idx},\"card_def_id\":{card_def_id},\"target_dice\":{target_dice},\"allow_tuning_any_dice\":{allow_tuning_any_dice},\"required_cost\":"
            );
            write_cost(out, required_cost);
            let _ = write!(out, ",\"is_fast\":{is_fast}}}");
        }
        CanonicalAction::SwitchActive {
            target_slot,
            char_def_id,
            required_cost,
            is_fast,
        } => {
            let _ = write!(
                out,
                "{{\"kind\":\"switch_active\",\"target_slot\":{target_slot},\"char_def_id\":{char_def_id},\"required_cost\":"
            );
            write_cost(out, required_cost);
            let _ = write!(out, ",\"is_fast\":{is_fast}}}");
        }
        CanonicalAction::DeclareEnd {
            required_cost,
            is_fast,
        } => {
            out.push_str("{\"kind\":\"declare_end\",\"required_cost\":");
            write_cost(out, required_cost);
            let _ = write!(out, ",\"is_fast\":{is_fast}}}");
        }
    }
}
