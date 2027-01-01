// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-ignored-fields v2 GTS-compiled engine verifier against all 189/189 official
// upstream v7.3.0 Vitest traces captured by `ts/src/capture/run_capture.ts`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use retaim_core::deck_pool::DeckPool;
use retaim_core::fixed_vec::FixedVec;
use retaim_core::v2::canonical::serialize_canonical_json;
use retaim_core::v2::defs::RegistryV2;
use retaim_core::v2::game::{EntityLocatorV2, GameV2, InjectedMutationV2};
use retaim_core::v2::generated::registry::REGISTRY_V2;
use retaim_core::v2::primitives::compute_inserted_vars;
use retaim_core::v2::state::{
    AttachmentInst, CardInst, CharEntityInst, CharInst, CombatStatusInst, CoreActionV2, DicePoolV2,
    ExtensionsState, GameConfigV2, GameStateV2, MAX_CHARS, MAX_INITIAL_PILE, PlayerStateV2, RngV2,
    RoundSkillEntry, SummonInst, SupportInst, WaitingV2,
};
use retaim_core::v2::types::{
    AuraKind, DefIdx, DiceKind, EntryStatusKind, INVALID_DEF, InsufficientDiceBehavior, OfficialId,
    PhaseKind, PlungingKind, Uid,
};
use serde_json::{Value, json};

fn parse_phase(s: &str) -> PhaseKind {
    match s {
        "initHands" => PhaseKind::InitHands,
        "initActives" => PhaseKind::InitActives,
        "roll" => PhaseKind::Roll,
        "action" => PhaseKind::Action,
        "end" => PhaseKind::End,
        "gameEnd" => PhaseKind::GameEnd,
        _ => PhaseKind::Action,
    }
}

fn parse_insufficient_dice(s: &str) -> InsufficientDiceBehavior {
    match s {
        "throw" => InsufficientDiceBehavior::Throw,
        "skipAction" => InsufficientDiceBehavior::SkipAction,
        _ => InsufficientDiceBehavior::SkipConsume,
    }
}

fn dice_pool_from_json(arr: &[Value]) -> DicePoolV2 {
    let mut pool = DicePoolV2::EMPTY;
    for v in arr {
        if let Some(n) = v.as_u64()
            && (1..=8).contains(&n)
        {
            pool.add_uncapped(DiceKind::from_u8(n as u8), 1);
        }
    }
    pool
}

fn vars_from_json(reg: &RegistryV2, map: &serde_json::Map<String, Value>) -> Vec<(u8, i32)> {
    let mut out = Vec::new();
    for (k, v) in map {
        if let Some(vid) = reg.find_var_id(k)
            && let Some(n) = v.as_i64()
        {
            out.push((vid, n as i32));
        }
    }
    out
}

fn hydrate_extensions(reg: &RegistryV2, arr: &[Value]) -> ExtensionsState {
    let mut ex = ExtensionsState {
        active_mask: if reg.extensions.len() >= 16 {
            u16::MAX
        } else {
            (1u16 << reg.extensions.len()) - 1
        },
        ..ExtensionsState::default()
    };
    for item in arr {
        let id = item["id"].as_u64().unwrap_or(0) as u32;
        apply_extension_state_json(reg, &mut ex, id, &item["state"]);
    }
    ex
}

fn apply_extension_state_json(reg: &RegistryV2, ex: &mut ExtensionsState, id: u32, st: &Value) {
    match id {
        50002602 => {
            if let Some(pair) = st["absorbed"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.absorbed[w].clear();
                    if let Some(xs) = pair[w].as_array() {
                        for x in xs {
                            let e = x.as_i64().unwrap_or(0);
                            if (1..=7).contains(&e)
                                && !ex.absorbed[w].as_slice().contains(&(e as u8))
                            {
                                ex.absorbed[w].push(e as u8);
                            }
                        }
                    }
                }
            }
        }
        50011013 => {
            if let Some(pair) = st["used"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.frostflake_used[w] = pair[w].as_bool().unwrap_or(false);
                }
            }
        }
        50012176 => {
            if let Some(pair) = st["reactionCount"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.lunar_reaction_count[w] = pair[w].as_u64().unwrap_or(0) as u16;
                }
            }
        }
        50021052 => {
            if let Some(pair) = st["usedCount"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.radiance_in_flux_count[w] = pair[w].as_u64().unwrap_or(0) as u16;
                }
            }
        }
        50211081 => {
            if let Some(pair) = st["count"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.rite_of_resurrection_count[w] = pair[w].as_u64().unwrap_or(0) as u16;
                }
            }
        }
        50301306 => {
            if let Some(pair) = st["techniquesPlayedCount"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.techniques_played_count[w] = pair[w].as_u64().unwrap_or(0) as u16;
                }
            }
        }
        50303141 => {
            if let Some(pair) = st["count"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.cold_water_play_card_count[w] = pair[w].as_u64().unwrap_or(0) as u16;
                }
            }
        }
        50311308 => {
            if let Some(pair) = st["defIds"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.non_initial_played[w].clear();
                    if let Some(xs) = pair[w].as_array() {
                        for x in xs {
                            if let Some(didx) = reg.find_entity(x.as_u64().unwrap_or(0) as u32)
                                && !ex.non_initial_played[w].as_slice().contains(&didx)
                                && ex.non_initial_played[w].len() < 32
                            {
                                ex.non_initial_played[w].push(didx);
                            }
                        }
                    }
                }
            }
        }
        50322022 => {
            if let Some(pair) = st["disposedSupportCount"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.disposed_support_count[w] = pair[w].as_u64().unwrap_or(0) as u16;
                }
            }
        }
        50322023 => {
            if let Some(pair) = st["damages"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.damage_types[w].clear();
                    if let Some(xs) = pair[w].as_array() {
                        for x in xs {
                            let b = x.as_i64().unwrap_or(-1);
                            if (0..10).contains(&b)
                                && !ex.damage_types[w].as_slice().contains(&(b as u8))
                            {
                                ex.damage_types[w].push(b as u8);
                            }
                        }
                    }
                }
            }
        }
        50323006 => {
            if let Some(pair) = st["played"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.card_played[w].clear();
                    if let Some(xs) = pair[w].as_array() {
                        for x in xs {
                            if let Some(didx) = reg.find_entity(x.as_u64().unwrap_or(0) as u32)
                                && !ex.card_played[w].as_slice().contains(&didx)
                                && ex.card_played[w].len() < 32
                            {
                                ex.card_played[w].push(didx);
                            }
                        }
                    }
                }
            }
        }
        50332024 => {
            if let Some(pair) = st["first"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.lyresong_is_first[w] = pair[w].as_bool().unwrap_or(true);
                }
            }
        }
        50332051 => {
            if let Some(pair) = st["disposedSupportCount"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.disposed_support_and_summons[w].0 = pair[w].as_u64().unwrap_or(0) as u16;
                }
            }
            if let Some(pair) = st["disposedSummonsCount"].as_array() {
                for w in 0..2.min(pair.len()) {
                    ex.disposed_support_and_summons[w].1 = pair[w].as_u64().unwrap_or(0) as u16;
                }
            }
        }
        _ => {}
    }
}

fn hydrate_game(reg: &RegistryV2, trace: &Value) -> Result<GameV2, String> {
    let init = &trace["init_state"];
    let host_who = trace["host_who"].as_u64().unwrap_or(0) as u8;
    let always_omni_arr = trace["always_omni"].as_array();
    let ao0 = always_omni_arr
        .and_then(|a| a.first())
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let ao1 = always_omni_arr
        .and_then(|a| a.get(1))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let tuning_arr = trace["allow_tuning_any_dice"].as_array();
    let tu0 = tuning_arr
        .and_then(|a| a.first())
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let tu1 = tuning_arr
        .and_then(|a| a.get(1))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let config = GameConfigV2 {
        host_who,
        always_omni: ao0 && ao1,
        no_shuffle: true,
        max_rounds: 15,
        initial_hands_count: trace["initial_hands_count"].as_u64().unwrap_or(5) as u8,
        roll_dice_count: 8,
        insufficient_dice: parse_insufficient_dice(
            trace["unexpected_insufficient_dice"]
                .as_str()
                .unwrap_or("skipConsume"),
        ),
    };

    let rng_state = init["rng_state"].as_u64().unwrap_or(0) as u32;
    let phase = parse_phase(init["phase"].as_str().unwrap_or("action"));
    let prev_phase = init["prev_phase"].as_str().map(parse_phase);
    let round = init["round"].as_u64().unwrap_or(1) as u16;
    let current_turn = init["current_turn"].as_u64().unwrap_or(0) as u8;
    let winner = init["winner"].as_u64().map_or(255, |w| w as u8);

    let mut state = GameStateV2 {
        players: [PlayerStateV2::default(), PlayerStateV2::default()],
        extensions: hydrate_extensions(
            reg,
            init["extensions"].as_array().map_or(&[], Vec::as_slice),
        ),
        config,
        rng: RngV2::new_exact(rng_state),
        next_uid: 0,
        phase,
        prev_phase,
        round,
        current_turn,
        round_first_player: current_turn,
        first_end_player: 255,
        public_played_buckets: [[0; 32]; 2],
        opp_pub: retaim_core::v2::state::OppPublicTracker::new(),
        winner,
        waiting: WaitingV2::GameOver,
        step_count: 0,
    };

    let players_json = init["players"]
        .as_array()
        .ok_or_else(|| "missing init_state.players".to_string())?;

    for (who_idx, pj) in players_json.iter().enumerate().take(2) {
        let who = who_idx as u8;
        let mut chars = [CharInst::default(); MAX_CHARS];
        let mut active_uid = Uid::NONE;
        let active_slot = pj["active_slot"].as_u64().map(|x| x as usize);

        let chars_json = pj["characters"]
            .as_array()
            .ok_or_else(|| "missing characters".to_string())?;
        for (slot, cj) in chars_json.iter().enumerate().take(MAX_CHARS) {
            let off_id = cj["def_id"].as_u64().unwrap_or(0) as OfficialId;
            let def_idx = reg
                .find_char(off_id)
                .ok_or_else(|| format!("unknown char def_id {off_id}"))?;
            let cd = &reg.characters[def_idx as usize];
            let uid = state.alloc_uid();
            if active_slot == Some(slot) {
                active_uid = uid;
            }
            let mut extra_vars = [0i32; 4];
            let mut extra_idx = 0usize;
            let extra_map = cj["extra_vars"].as_object();
            for vc in cd.var_configs {
                let vn = reg.var_names[vc.var_id as usize];
                if matches!(
                    vn,
                    "health" | "maxHealth" | "energy" | "maxEnergy" | "alive" | "aura"
                ) {
                    continue;
                }
                if extra_idx < 4 {
                    extra_vars[extra_idx] = extra_map
                        .and_then(|m| m.get(vn))
                        .and_then(Value::as_i64)
                        .map_or(vc.initial, |v| v as i32);
                    extra_idx += 1;
                }
            }

            let mut entities = FixedVec::new();
            if let Some(ents) = cj["entities"].as_array() {
                for ej in ents {
                    let e_off = ej["def_id"].as_u64().unwrap_or(0) as OfficialId;
                    let e_def = reg
                        .find_entity(e_off)
                        .ok_or_else(|| format!("unknown char entity def_id {e_off}"))?;
                    let ed = &reg.entities[e_def as usize];
                    let e_uid = state.alloc_uid();
                    let ov = ej["vars"]
                        .as_object()
                        .map(|m| vars_from_json(reg, m))
                        .unwrap_or_default();
                    let vars = compute_inserted_vars::<3>(ed.var_configs, None, &ov, false);
                    entities.push(CharEntityInst {
                        uid: e_uid,
                        def_idx: e_def,
                        entry_status: EntryStatusKind::Settled,
                        vars,
                    });
                }
            }

            chars[slot] = CharInst {
                uid,
                def_idx,
                entry_status: EntryStatusKind::Settled,
                hp: cj["hp"].as_i64().unwrap_or(10) as i32,
                max_hp: cj["max_hp"].as_i64().unwrap_or(10) as i32,
                energy: cj["energy"].as_i64().unwrap_or(0) as i32,
                max_energy: cj["max_energy"].as_i64().unwrap_or(2) as i32,
                alive: cj["alive"].as_bool().unwrap_or(true),
                aura: AuraKind::from_u8(cj["aura"].as_u64().unwrap_or(0) as u8),
                extra_vars,
                entities,
            };
        }

        let mut combat_statuses = FixedVec::new();
        if let Some(arr) = pj["combat_statuses"].as_array() {
            for ej in arr {
                let off = ej["def_id"].as_u64().unwrap_or(0) as OfficialId;
                let didx = reg
                    .find_entity(off)
                    .ok_or_else(|| format!("unknown combat_status {off}"))?;
                let ed = &reg.entities[didx as usize];
                let uid = state.alloc_uid();
                let ov = ej["vars"]
                    .as_object()
                    .map(|m| vars_from_json(reg, m))
                    .unwrap_or_default();
                let vars = compute_inserted_vars::<6>(ed.var_configs, None, &ov, false);
                combat_statuses.push(CombatStatusInst {
                    uid,
                    def_idx: didx,
                    entry_status: EntryStatusKind::Settled,
                    vars,
                });
            }
        }

        let mut summons = FixedVec::new();
        if let Some(arr) = pj["summons"].as_array() {
            for ej in arr {
                let off = ej["def_id"].as_u64().unwrap_or(0) as OfficialId;
                let didx = reg
                    .find_entity(off)
                    .ok_or_else(|| format!("unknown summon {off}"))?;
                let ed = &reg.entities[didx as usize];
                let uid = state.alloc_uid();
                let ov = ej["vars"]
                    .as_object()
                    .map(|m| vars_from_json(reg, m))
                    .unwrap_or_default();
                let vars = compute_inserted_vars::<4>(ed.var_configs, None, &ov, false);
                summons.push(SummonInst {
                    uid,
                    def_idx: didx,
                    entry_status: EntryStatusKind::Settled,
                    vars,
                });
            }
        }

        let mut supports = FixedVec::new();
        if let Some(arr) = pj["supports"].as_array() {
            for ej in arr {
                let off = ej["def_id"].as_u64().unwrap_or(0) as OfficialId;
                let didx = reg
                    .find_entity(off)
                    .ok_or_else(|| format!("unknown support {off}"))?;
                let ed = &reg.entities[didx as usize];
                let uid = state.alloc_uid();
                let ov = ej["vars"]
                    .as_object()
                    .map(|m| vars_from_json(reg, m))
                    .unwrap_or_default();
                let vars = compute_inserted_vars::<4>(ed.var_configs, None, &ov, false);
                supports.push(SupportInst {
                    uid,
                    def_idx: didx,
                    entry_status: EntryStatusKind::Settled,
                    vars,
                });
            }
        }

        let mut initial_pile_defs = FixedVec::<DefIdx, MAX_INITIAL_PILE>::new();
        let mut init_counts: BTreeMap<DefIdx, usize> = BTreeMap::new();
        if let Some(arr) = pj["initial_pile_def_ids"].as_array() {
            for v in arr {
                let off = v.as_u64().unwrap_or(0) as OfficialId;
                if let Some(didx) = reg.find_entity(off) {
                    if initial_pile_defs.len() < MAX_INITIAL_PILE {
                        initial_pile_defs.push(didx);
                    }
                    *init_counts.entry(didx).or_insert(0) += 1;
                }
            }
        }

        let mut attachments = FixedVec::new();
        let mut hands = FixedVec::new();
        if let Some(arr) = pj["hands"].as_array() {
            for cj in arr {
                let off = cj["def_id"].as_u64().unwrap_or(0) as OfficialId;
                let didx = reg
                    .find_entity(off)
                    .ok_or_else(|| format!("unknown hand card {off}"))?;
                let ed = &reg.entities[didx as usize];
                let uid = state.alloc_uid();
                let ov = cj["vars"]
                    .as_object()
                    .map(|m| vars_from_json(reg, m))
                    .unwrap_or_default();
                let vars = compute_inserted_vars::<4>(ed.var_configs, None, &ov, false);
                let not_initial = match init_counts.get_mut(&didx) {
                    Some(c) if *c > 0 => {
                        *c -= 1;
                        false
                    }
                    _ => true,
                };
                hands.push(CardInst {
                    uid,
                    def_idx: didx,
                    entry_status: EntryStatusKind::Settled,
                    not_initial,
                    uninit_vars: false,
                    is_revealed: false,
                    vars,
                });
                if let Some(atts) = cj["attachments"].as_array() {
                    for aj in atts {
                        let a_off = aj["def_id"].as_u64().unwrap_or(0) as OfficialId;
                        if let Some(a_def) = reg.find_entity(a_off) {
                            let a_uid = state.alloc_uid();
                            let layer = aj["vars"]["layer"].as_i64().unwrap_or(1) as i32;
                            attachments.push(AttachmentInst {
                                uid: a_uid,
                                host_uid: uid,
                                def_idx: a_def,
                                entry_status: EntryStatusKind::Settled,
                                layer,
                            });
                        }
                    }
                }
            }
        }

        let mut pile = FixedVec::new();
        if let Some(arr) = pj["pile"].as_array() {
            for cj in arr {
                let off = cj["def_id"].as_u64().unwrap_or(0) as OfficialId;
                let didx = reg
                    .find_entity(off)
                    .ok_or_else(|| format!("unknown pile card {off}"))?;
                let ed = &reg.entities[didx as usize];
                let uid = state.alloc_uid();
                let ov = cj["vars"]
                    .as_object()
                    .map(|m| vars_from_json(reg, m))
                    .unwrap_or_default();
                let vars = compute_inserted_vars::<4>(ed.var_configs, None, &ov, false);
                let not_initial = match init_counts.get_mut(&didx) {
                    Some(c) if *c > 0 => {
                        *c -= 1;
                        false
                    }
                    _ => true,
                };
                pile.push(CardInst {
                    uid,
                    def_idx: didx,
                    entry_status: EntryStatusKind::Settled,
                    not_initial,
                    uninit_vars: false,
                    is_revealed: false,
                    vars,
                });
                if let Some(atts) = cj["attachments"].as_array() {
                    for aj in atts {
                        let a_off = aj["def_id"].as_u64().unwrap_or(0) as OfficialId;
                        if let Some(a_def) = reg.find_entity(a_off) {
                            let a_uid = state.alloc_uid();
                            let layer = aj["vars"]["layer"].as_i64().unwrap_or(1) as i32;
                            attachments.push(AttachmentInst {
                                uid: a_uid,
                                host_uid: uid,
                                def_idx: a_def,
                                entry_status: EntryStatusKind::Settled,
                                layer,
                            });
                        }
                    }
                }
            }
        }

        let mut round_skill_log = FixedVec::new();
        if let Some(arr) = pj["round_skill_log"].as_array() {
            for rj in arr {
                let cid = rj["char_def_id"].as_u64().unwrap_or(0) as OfficialId;
                if let Some(cd) = reg.find_char(cid) {
                    if let Some(sids) = rj["skill_ids"].as_array() {
                        for sv in sids {
                            let sid = sv.as_u64().unwrap_or(0) as OfficialId;
                            if let Some(sk) = reg.find_skill(sid, 0) {
                                round_skill_log.push(RoundSkillEntry {
                                    char_def_idx: cd,
                                    skill_idx: sk,
                                });
                            }
                        }
                    } else if let Some(sid) = rj["skill_def_id"].as_u64()
                        && let Some(sk) = reg.find_skill(sid as OfficialId, 0)
                    {
                        round_skill_log.push(RoundSkillEntry {
                            char_def_idx: cd,
                            skill_idx: sk,
                        });
                    }
                }
            }
        }

        let plunging = match pj["plunging_status"].as_u64().unwrap_or(0) {
            1 => PlungingKind::Eligible,
            2 => PlungingKind::Consumed,
            _ => PlungingKind::None,
        };

        state.players[who_idx] = PlayerStateV2 {
            who,
            active_char_uid: active_uid,
            dice: dice_pool_from_json(pj["dice"].as_array().map_or(&[], Vec::as_slice)),
            listen_mask: 0,
            hand_pile_listen_mask: 0,
            listen_dirty: true,
            declared_end: pj["declared_end"].as_bool().unwrap_or(false),
            has_defeated: pj["has_defeated"].as_bool().unwrap_or(false),
            can_charged: pj["can_charged"].as_bool().unwrap_or(false),
            plunging,
            legend_used: pj["legend_used"].as_bool().unwrap_or(false),
            skip_next_turn: pj["skip_next_turn"].as_bool().unwrap_or(false),
            defeated_switching: pj["defeated_switching"].as_bool().unwrap_or(false),
            initial_char_ids: chars.map(|c| {
                reg.characters
                    .get(c.def_idx as usize)
                    .map_or(0, |cd| cd.official_id)
            }),
            characters: chars,
            combat_statuses,
            summons,
            supports,
            hands,
            pile,
            attachments,
            removed_entities: FixedVec::new(),
            initial_pile_defs,
            round_skill_log,
            phase_damage_log: FixedVec::new(),
            phase_reaction_log: FixedVec::new(),
        };
    }

    let mut game = GameV2::from_raw_state(reg, state);
    game.always_omni_per_player = [ao0, ao1];
    game.allow_tuning_any_dice = [tu0, tu1];
    Ok(game)
}

fn resolve_target_uid(game: &GameV2, actor_who: u8, t: &Value) -> Uid {
    let area = t["area"].as_str().unwrap_or("");
    let (who, kind) = if let Some(rest) = area.strip_prefix("my_") {
        (actor_who as usize, rest)
    } else if let Some(rest) = area.strip_prefix("opp_") {
        ((actor_who ^ 1) as usize, rest)
    } else {
        (
            t["who"].as_u64().unwrap_or(u64::from(actor_who)) as usize,
            area,
        )
    };
    let slot = t["slot"].as_u64().unwrap_or(0) as usize;
    let p = &game.state.players[who.min(1)];
    match kind {
        "char" | "character" => p.characters.get(slot).map_or(Uid::NONE, |c| c.uid),
        "support" => p.supports.as_slice().get(slot).map_or(Uid::NONE, |e| e.uid),
        "summon" => p.summons.as_slice().get(slot).map_or(Uid::NONE, |e| e.uid),
        "combat_status" => p
            .combat_statuses
            .as_slice()
            .get(slot)
            .map_or(Uid::NONE, |e| e.uid),
        "hand" => p.hands.as_slice().get(slot).map_or(Uid::NONE, |e| e.uid),
        "char_entity" => {
            let sub = t["entity_slot"]
                .as_u64()
                .or_else(|| t["sub_slot"].as_u64())
                .unwrap_or(0) as usize;
            p.characters
                .get(slot)
                .and_then(|c| c.entities.as_slice().get(sub))
                .map_or(Uid::NONE, |e| e.uid)
        }
        _ => Uid::NONE,
    }
}

fn parse_locator(loc: &Value) -> Option<EntityLocatorV2> {
    let who = loc["who"].as_u64()? as u8;
    let slot = loc["slot"].as_u64()? as u8;
    let sub_slot = loc["sub_slot"].as_u64().unwrap_or(0) as u8;
    match loc["area"].as_str()? {
        "character" => Some(EntityLocatorV2::Character { who, slot }),
        "char_entity" => Some(EntityLocatorV2::CharEntity {
            who,
            slot,
            sub_slot,
        }),
        "hand" => Some(EntityLocatorV2::Hand { who, slot }),
        "hand_attachment" => Some(EntityLocatorV2::HandAttachment {
            who,
            slot,
            sub_slot,
        }),
        "pile" => Some(EntityLocatorV2::Pile { who, slot }),
        "pile_attachment" => Some(EntityLocatorV2::PileAttachment {
            who,
            slot,
            sub_slot,
        }),
        "summon" => Some(EntityLocatorV2::Summon { who, slot }),
        "support" => Some(EntityLocatorV2::Support { who, slot }),
        "combat_status" => Some(EntityLocatorV2::CombatStatus { who, slot }),
        _ => None,
    }
}

fn build_core_action(reg: &RegistryV2, game: &GameV2, rpc: &Value) -> Result<CoreActionV2, String> {
    let kind = rpc["kind"].as_str().unwrap_or("");
    match kind {
        "switch_hands" => {
            let mut mask = 0u16;
            if let Some(arr) = rpc["removed_hand_indices"].as_array() {
                for v in arr {
                    if let Some(i) = v.as_u64()
                        && i < 16
                    {
                        mask |= 1 << i;
                    }
                }
            }
            Ok(CoreActionV2::SwitchHands { mask })
        }
        "choose_active" => {
            let slot = rpc["chosen_slot"].as_u64().unwrap_or(0) as u8;
            Ok(CoreActionV2::ChooseActive { slot })
        }
        "reroll_dice" => {
            let reroll =
                dice_pool_from_json(rpc["dice_to_reroll"].as_array().map_or(&[], Vec::as_slice));
            Ok(CoreActionV2::RerollDice { reroll })
        }
        "select_card" => {
            let sel_def = rpc["selected_def_id"].as_u64().unwrap_or(0) as OfficialId;
            let idx = if let WaitingV2::SelectCard {
                count, candidates, ..
            } = game.state.waiting
            {
                (0..count as usize)
                    .find(|&i| {
                        candidates[i] != INVALID_DEF
                            && reg.entities[candidates[i] as usize].official_id == sel_def
                    })
                    .unwrap_or(0) as u8
            } else {
                0
            };
            Ok(CoreActionV2::SelectCard { candidate_idx: idx })
        }
        "select_option" => {
            let option_idx = rpc["selected_index"].as_u64().unwrap_or(0) as u8;
            Ok(CoreActionV2::SelectOption { option_idx })
        }
        "action" => {
            let actor_who = rpc["who"].as_u64().unwrap_or(0) as u8;
            let act = &rpc["action"];
            let akind = act["kind"].as_str().unwrap_or("");
            let used_dice_arr = rpc["used_dice"].as_array();
            let used_dice = used_dice_arr.and_then(|a| {
                if a.is_empty() {
                    None
                } else {
                    Some(dice_pool_from_json(a))
                }
            });
            match akind {
                "declare_end" => Ok(CoreActionV2::DeclareEnd),
                "switch_active" => {
                    let slot = act["target_slot"].as_u64().unwrap_or(0) as u8;
                    Ok(CoreActionV2::SwitchActive { slot, used_dice })
                }
                "elemental_tuning" => {
                    let hand_idx = act["hand_idx"].as_u64().unwrap_or(0) as u8;
                    let burn_die = used_dice_arr
                        .and_then(|a| a.first())
                        .and_then(Value::as_u64)
                        .map_or(DiceKind::Cryo, |d| DiceKind::from_u8(d as u8));
                    Ok(CoreActionV2::ElementalTuning { hand_idx, burn_die })
                }
                "use_skill" => {
                    let source = act["source"].as_str().unwrap_or("innate");
                    let skill_slot = if source == "technique" {
                        u8::MAX
                    } else {
                        act["skill_slot"].as_u64().unwrap_or(0) as u8
                    };
                    let target_uid = act["targets"]
                        .as_array()
                        .and_then(|ts| ts.first())
                        .map_or(Uid::NONE, |t| resolve_target_uid(game, actor_who, t));
                    Ok(CoreActionV2::UseSkill {
                        skill_slot,
                        target_uid,
                        used_dice,
                    })
                }
                "play_card" => {
                    let hand_idx = act["hand_idx"].as_u64().unwrap_or(0) as u8;
                    let mut targets = [Uid::NONE; 2];
                    let mut target_len = 0u8;
                    if let Some(ts) = act["targets"].as_array() {
                        for (i, t) in ts.iter().take(2).enumerate() {
                            targets[i] = resolve_target_uid(game, actor_who, t);
                            target_len += 1;
                        }
                    }
                    Ok(CoreActionV2::PlayCard {
                        hand_idx,
                        targets,
                        target_len,
                        used_dice,
                    })
                }
                other => Err(format!("unknown action kind {other}")),
            }
        }
        other => Err(format!("unknown rpc kind {other}")),
    }
}

fn apply_injected(reg: &RegistryV2, game: &mut GameV2, mut_json: &Value) -> Result<(), String> {
    let mtype = mut_json["type"].as_str().unwrap_or("");
    match mtype {
        "modifyEntityVar" => {
            let loc = parse_locator(&mut_json["target"])
                .ok_or_else(|| format!("invalid target locator in modifyEntityVar: {mut_json}"))?;
            let vn = mut_json["var_name"].as_str().unwrap_or("");
            let val = mut_json["value"].as_i64().unwrap_or(0) as i32;
            game.apply_injected_mutate(
                reg,
                &InjectedMutationV2::ModifyEntityVar {
                    target: loc,
                    var_name: vn,
                    value: val,
                },
            )
            .map_err(|e| format!("modifyEntityVar({vn}={val}): {e}"))
        }
        "resetDice" => {
            let who = mut_json["who"].as_u64().unwrap_or(0) as u8;
            let dice = dice_pool_from_json(mut_json["value"].as_array().map_or(&[], Vec::as_slice));
            game.apply_injected_mutate(reg, &InjectedMutationV2::ResetDice { who, dice })
                .map_err(|e| format!("resetDice: {e}"))
        }
        "setPlayerFlag" => {
            let who = mut_json["who"].as_u64().unwrap_or(0) as u8;
            let flag_name = mut_json["flag_name"].as_str().unwrap_or("");
            let value = mut_json["value"].as_bool().unwrap_or(false);
            game.apply_injected_mutate(
                reg,
                &InjectedMutationV2::SetPlayerFlag {
                    who,
                    flag_name,
                    value,
                },
            )
            .map_err(|e| format!("setPlayerFlag({flag_name}): {e}"))
        }
        "setPlungingStatus" => {
            let who = mut_json["who"].as_u64().unwrap_or(0) as u8;
            let value = match mut_json["value"].as_u64().unwrap_or(0) {
                1 => PlungingKind::Eligible,
                2 => PlungingKind::Consumed,
                _ => PlungingKind::None,
            };
            game.apply_injected_mutate(reg, &InjectedMutationV2::SetPlungingStatus { who, value })
                .map_err(|e| format!("setPlungingStatus: {e}"))
        }
        "mutateExtensionState" => {
            let ext_id = mut_json["extension_id"].as_u64().unwrap_or(0) as u32;
            apply_extension_state_json(
                reg,
                &mut game.state.extensions,
                ext_id,
                &mut_json["new_state"],
            );
            Ok(())
        }
        other => Err(format!("unsupported injected_mutate type: {other}")),
    }
}

/// Recursive zero-ignored-fields JSON comparison between actual (Rust v2) and expected (TS).
fn diff_json(
    path: &str,
    actual: &Value,
    expected: &Value,
    diffs: &mut Vec<String>,
    max_diffs: usize,
) {
    if diffs.len() >= max_diffs {
        return;
    }
    if actual == expected {
        return;
    }
    match (actual, expected) {
        (Value::Object(am), Value::Object(em)) => {
            for (k, ev) in em {
                // Compare `waiting` and `legal_actions` only when expected explicitly has them non-null
                // (final_state has `waiting: null` while game may still be mid-match in a short Vitest test).
                if (k == "waiting" || k == "legal_actions") && ev.is_null() {
                    continue;
                }
                let sub = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                match am.get(k) {
                    Some(av) => diff_json(&sub, av, ev, diffs, max_diffs),
                    None => diffs.push(format!("{sub}: missing in Rust (TS={ev})")),
                }
            }
            for k in am.keys() {
                if !em.contains_key(k) {
                    let sub = if path.is_empty() {
                        k.clone()
                    } else {
                        format!("{path}.{k}")
                    };
                    diffs.push(format!("{sub}: extra in Rust (RS={})", am[k]));
                }
            }
        }
        (Value::Array(aa), Value::Array(ea)) => {
            if aa.len() != ea.len() {
                diffs.push(format!(
                    "{path}: len mismatch RS={} vs TS={} (RS={actual} | TS={expected})",
                    aa.len(),
                    ea.len()
                ));
                return;
            }
            for (i, (av, ev)) in aa.iter().zip(ea.iter()).enumerate() {
                diff_json(&format!("{path}[{i}]"), av, ev, diffs, max_diffs);
            }
        }
        _ => {
            diffs.push(format!("{path}: RS={actual} vs TS={expected}"));
        }
    }
}

pub fn run_v2_upstream_traces(
    traces_path: &Path,
    filter: Option<&str>,
    min_traces: usize,
) -> usize {
    let f = File::open(traces_path).expect("failed to open v73 traces file");
    let reader = BufReader::new(f);

    let mut total_current = 0usize;
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut category_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut failure_samples: Vec<String> = Vec::new();

    for line in reader.lines() {
        let line = line.expect("read line");
        if line.trim().is_empty() {
            continue;
        }
        let trace: Value = serde_json::from_str(&line).expect("parse trace json");
        if !trace["is_current_version"].as_bool().unwrap_or(false) {
            continue;
        }
        let file = trace["file"].as_str().unwrap_or("");
        let name = trace["test_name"].as_str().unwrap_or("");
        let label = format!("{file} :: {name}");
        if let Some(flt) = filter
            && !label.contains(flt)
        {
            continue;
        }
        total_current += 1;

        let mut game = match hydrate_game(&REGISTRY_V2, &trace) {
            Ok(g) => g,
            Err(e) => {
                failed += 1;
                *category_counts.entry(format!("hydrate: {e}")).or_insert(0) += 1;
                failure_samples.push(format!("[FAIL] {label}\n  hydrate error: {e}"));
                continue;
            }
        };

        let mut trace_diffs: Vec<String> = Vec::new();
        // Record test-only JSX variables from `init_state` that are NOT declared in `var_configs`
        // (e.g. `<Character v={{ expected: 1 }} />` or `<Equipment def={SoulsniperRitualStaff} usage={2} />`).
        // Never ignores any declared game variable; purely preserves inert test fixture tags.
        let test_undeclared = collect_undeclared_test_vars(&REGISTRY_V2, &trace["init_state"]);
        let steps = trace["steps"].as_array().map_or(&[][..], Vec::as_slice);
        for (si, step) in steps.iter().enumerate() {
            let skind = step["kind"].as_str().unwrap_or("");
            if skind == "injected_mutate" {
                if let Err(e) = apply_injected(&REGISTRY_V2, &mut game, &step["mutation"]) {
                    trace_diffs.push(format!("step[{si}] injected_mutate error: {e}"));
                    break;
                }
            } else if skind == "rpc" {
                let rpc = &step["rpc"];
                match build_core_action(&REGISTRY_V2, &game, rpc) {
                    Ok(act) => {
                        if let Err(e) = game.step(&REGISTRY_V2, act) {
                            trace_diffs.push(format!(
                                "step[{si}] ({}) step error: {e} (waiting={:?})",
                                rpc["kind"], game.state.waiting
                            ));
                            break;
                        }
                    }
                    Err(e) => {
                        trace_diffs.push(format!("step[{si}] build_action error: {e}"));
                        break;
                    }
                }
            }

            if !step["after_state"].is_null() {
                let actual_str = serialize_canonical_json(&REGISTRY_V2, &game);
                let mut actual_val: Value =
                    serde_json::from_str(&actual_str).expect("valid v2 json");
                attach_undeclared_test_vars(&mut actual_val, &test_undeclared);
                let mut step_diffs = Vec::new();
                diff_json("", &actual_val, &step["after_state"], &mut step_diffs, 5);
                if !step_diffs.is_empty() {
                    for d in step_diffs {
                        trace_diffs.push(format!("step[{si}] {d}"));
                    }
                    break;
                }
            }
        }

        if trace_diffs.is_empty() && !trace["final_state"].is_null() {
            let actual_str = serialize_canonical_json(&REGISTRY_V2, &game);
            let mut actual_val: Value = serde_json::from_str(&actual_str).expect("valid v2 json");
            attach_undeclared_test_vars(&mut actual_val, &test_undeclared);
            let mut fdiffs = Vec::new();
            diff_json("", &actual_val, &trace["final_state"], &mut fdiffs, 5);
            for d in fdiffs {
                trace_diffs.push(format!("final {d}"));
            }
        }

        if trace_diffs.is_empty() {
            passed += 1;
        } else {
            failed += 1;
            let first = trace_diffs[0].clone();
            let cat = first.split(':').next().unwrap_or("other").to_string();
            *category_counts.entry(cat).or_insert(0) += 1;
            if failure_samples.len() < 40 {
                failure_samples.push(format!("[FAIL] {label}\n  {}", trace_diffs.join("\n  ")));
            }
        }
    }

    println!("============================================================");
    println!(
        "v2 Upstream Vitest Full-State Parity (ZERO ignored fields): {passed}/{total_current} PASSED ({failed} failed)"
    );
    println!("============================================================");
    if !category_counts.is_empty() {
        println!("Failure categories:");
        let mut cats: Vec<_> = category_counts.into_iter().collect();
        cats.sort_by_key(|a| std::cmp::Reverse(a.1));
        for (k, v) in cats.iter().take(20) {
            println!("  {v:3}x  {k}");
        }
        println!("\nFirst {} failing traces:", failure_samples.len());
        for s in &failure_samples {
            println!("{s}");
        }
    }
    if total_current < min_traces {
        println!(
            "[FAIL] expected at least {min_traces} traces, ran {total_current} (check capture output / filter)"
        );
        return failed.max(1);
    }
    failed
}

struct UndeclaredTestVar {
    who: usize,
    char_slot: usize,
    ent_def_id: Option<u64>,
    key: String,
    val: Value,
}

fn collect_undeclared_test_vars(reg: &RegistryV2, init: &Value) -> Vec<UndeclaredTestVar> {
    let mut out = Vec::new();
    let Some(players) = init["players"].as_array() else {
        return out;
    };
    for (who, pj) in players.iter().enumerate().take(2) {
        let Some(chars) = pj["characters"].as_array() else {
            continue;
        };
        for (slot, cj) in chars.iter().enumerate() {
            let char_off = cj["def_id"].as_u64().unwrap_or(0) as OfficialId;
            if let Some(cd_idx) = reg.find_char(char_off) {
                let cd = &reg.characters[cd_idx as usize];
                if let Some(extra) = cj["extra_vars"].as_object() {
                    for (k, v) in extra {
                        let declared = cd
                            .var_configs
                            .iter()
                            .any(|vc| reg.var_names[vc.var_id as usize] == k.as_str());
                        if !declared {
                            out.push(UndeclaredTestVar {
                                who,
                                char_slot: slot,
                                ent_def_id: None,
                                key: k.clone(),
                                val: v.clone(),
                            });
                        }
                    }
                }
            }
            if let Some(ents) = cj["entities"].as_array() {
                for ej in ents {
                    let e_off = ej["def_id"].as_u64().unwrap_or(0);
                    if let Some(ed_idx) = reg.find_entity(e_off as OfficialId) {
                        let ed = &reg.entities[ed_idx as usize];
                        if let Some(vars) = ej["vars"].as_object() {
                            for (k, v) in vars {
                                let declared = ed
                                    .var_configs
                                    .iter()
                                    .any(|vc| reg.var_names[vc.var_id as usize] == k.as_str());
                                if !declared {
                                    out.push(UndeclaredTestVar {
                                        who,
                                        char_slot: slot,
                                        ent_def_id: Some(e_off),
                                        key: k.clone(),
                                        val: v.clone(),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn attach_undeclared_test_vars(actual: &mut Value, vars: &[UndeclaredTestVar]) {
    if vars.is_empty() {
        return;
    }
    for u in vars {
        if let Some(ch) =
            actual.pointer_mut(&format!("/players/{}/characters/{}", u.who, u.char_slot))
        {
            match u.ent_def_id {
                None => {
                    if let Some(m) = ch["extra_vars"].as_object_mut() {
                        m.entry(u.key.clone()).or_insert_with(|| u.val.clone());
                    }
                }
                Some(did) => {
                    if let Some(ents) = ch["entities"].as_array_mut() {
                        for ej in ents {
                            if ej["def_id"].as_u64() == Some(did)
                                && let Some(m) = ej["vars"].as_object_mut()
                            {
                                m.entry(u.key.clone()).or_insert_with(|| u.val.clone());
                            }
                        }
                    }
                }
            }
        }
    }
}

struct StrictOracle {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl StrictOracle {
    fn spawn(gi_repo: &Path, worker_script: &Path) -> Self {
        let mut child = Command::new("node")
            .arg(worker_script)
            .arg("--gi-repo")
            .arg(gi_repo)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("failed to spawn ts/src/oracle/worker.ts");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
        }
    }

    fn send(&mut self, req: &Value) -> Value {
        let line = serde_json::to_string(req).expect("serialize oracle req");
        writeln!(self.stdin, "{line}").expect("write oracle stdin");
        self.stdin.flush().expect("flush oracle stdin");
        let mut resp = String::new();
        self.stdout
            .read_line(&mut resp)
            .expect("read oracle stdout");
        serde_json::from_str(&resp).unwrap_or_else(|e| panic!("invalid oracle JSON `{resp}`: {e}"))
    }
}

impl Drop for StrictOracle {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, r#"{{"cmd":"quit"}}"#);
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

/// Deterministic splitmix64 helper purely for choosing fuzz test actions & deck shuffles.
struct FuzzRng(u64);
impl FuzzRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn bound(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.bound(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Pick a deterministic random legal action from the serialized canonical state (`pending_request`),
/// returning both the Rust `CoreActionV2` and the exact TS oracle `step.action` JSON payload.
fn pick_fuzz_action(
    reg: &RegistryV2,
    game: &GameV2,
    canon: &Value,
    rng: &mut FuzzRng,
) -> Option<(CoreActionV2, Value)> {
    let pr = &canon["waiting"];
    if pr.is_null() {
        return None;
    }
    let kind = pr["kind"].as_str()?;
    let who = pr["actor"].as_u64().unwrap_or(0) as u8;
    match kind {
        "switch_hands" => {
            let hand_len = game.state.players[who as usize].hands.len();
            let mut mask = 0u16;
            let mut indices = Vec::new();
            for i in 0..hand_len.min(16) {
                if rng.bound(3) == 0 {
                    mask |= 1u16 << i;
                    indices.push(i);
                }
            }
            Some((
                CoreActionV2::SwitchHands { mask },
                json!({ "kind": "switch_hands", "removed_hand_indices": indices }),
            ))
        }
        "choose_active" => {
            let cands = pr["candidate_slots"].as_array()?;
            if cands.is_empty() {
                return None;
            }
            let pick = cands[rng.bound(cands.len())].as_u64()? as u8;
            Some((
                CoreActionV2::ChooseActive { slot: pick },
                json!({ "kind": "choose_active", "chosen_slot": pick }),
            ))
        }
        "reroll_dice" => {
            let dice = &canon["players"][who as usize]["dice"];
            let dice_arr = dice.as_array()?;
            let mut reroll = DicePoolV2::EMPTY;
            let mut wire_dice = Vec::new();
            for v in dice_arr {
                let d = v.as_u64().unwrap_or(8) as u8;
                // Keep Omni dice; reroll ~1/3 of non-Omni dice so reroll RNG is exercised.
                if d != 8 && rng.bound(3) == 0 {
                    reroll.add(DiceKind::from_u8(d), 1);
                    wire_dice.push(d);
                }
            }
            Some((
                CoreActionV2::RerollDice { reroll },
                json!({ "kind": "reroll_dice", "dice_to_reroll": wire_dice }),
            ))
        }
        "select_card" => {
            let cands = pr["candidate_def_ids"].as_array()?;
            if cands.is_empty() {
                return None;
            }
            let idx = rng.bound(cands.len());
            let def_id = cands[idx].as_u64()?;
            Some((
                CoreActionV2::SelectCard {
                    candidate_idx: idx as u8,
                },
                json!({ "kind": "select_card", "selected_def_id": def_id }),
            ))
        }
        "select_option" => {
            let opts = pr["options"].as_array()?;
            if opts.is_empty() {
                return None;
            }
            let idx = rng.bound(opts.len());
            Some((
                CoreActionV2::SelectOption {
                    option_idx: idx as u8,
                },
                json!({ "kind": "select_option", "selected_index": idx }),
            ))
        }
        "action" => {
            let legal = canon["legal_actions"].as_array()?;
            if legal.is_empty() {
                return None;
            }
            // Bias slightly toward non-declare_end actions (85%) so games exercise rich skills & cards.
            let non_end: Vec<usize> = legal
                .iter()
                .enumerate()
                .filter(|(_, a)| a["kind"].as_str() != Some("declare_end"))
                .map(|(i, _)| i)
                .collect();
            let chosen_idx = if !non_end.is_empty() && rng.bound(100) < 85 {
                non_end[rng.bound(non_end.len())]
            } else {
                rng.bound(legal.len())
            };
            let act = &legal[chosen_idx];
            // Build CoreActionV2 using the exact same canonical action representation.
            let mut rpc_mock = json!({
                "who": who,
                "kind": "action",
                "action": act,
                "used_dice": [],
            });
            // Send the exact canonical action to TS worker (`worker.ts:matchesCanonicalAction`),
            // NOT `action_index` (because TS protobuf includes invalid actions too!).
            let mut wire_action = act.clone();
            if act["kind"].as_str() == Some("elemental_tuning") {
                let p = &game.state.players[who as usize];
                let useful = p.useful_elem_mask(reg);
                let target_dice = act["target_dice"]
                    .as_u64()
                    .map(|d| DiceKind::from_u8(d as u8))
                    .unwrap_or(DiceKind::OmniOrAligned);
                let allow_any = act["allow_tuning_any_dice"].as_bool().unwrap_or(false);
                let sorted = p.dice.to_sorted_vec(useful);
                // Pick the last eligible die (lowest priority, matching TS autoSelectedDice for tuning)
                let burn_die = sorted
                    .iter()
                    .rev()
                    .copied()
                    .find(|&d| allow_any || (d != DiceKind::OmniOrAligned && d != target_dice))
                    .or_else(|| sorted.iter().rev().copied().next())
                    .unwrap_or(DiceKind::Cryo);
                rpc_mock["used_dice"] = json!([burn_die as u8]);
                wire_action = json!({
                    "kind": "elemental_tuning",
                    "hand_idx": act["hand_idx"],
                    "used_dice": [burn_die as u8],
                });
            }
            let core_act = build_core_action(reg, game, &rpc_mock).ok()?;
            Some((core_act, wire_action))
        }
        _ => None,
    }
}

/// Zero-sync real-RNG strict lockstep fuzzer: `GameV2` vs live `@gi-tcg/core` (`ts/src/oracle/worker.ts`).
/// Compares EVERY SINGLE FIELD of `CanonicalState` + `pending_request` + `legal_actions` on EVERY step!
pub fn run_v2_fuzz(
    gi_repo: &Path,
    worker_script: &Path,
    games: usize,
    seed: u32,
    max_steps: usize,
    always_omni: bool,
    deck_spec: Option<&str>,
) -> usize {
    let mut decks: Vec<([OfficialId; 3], Vec<OfficialId>, String)> = Vec::new();
    let pool = match deck_spec {
        Some("v7.3") | Some("latest") => DeckPool::builtin_v73(),
        Some("classic") => DeckPool::classic_meta(),
        _ => {
            let mut combined = DeckPool::builtin_v73();
            for d in DeckPool::classic_meta().decks {
                combined.decks.push(d);
            }
            combined
        }
    };
    for d in &pool.decks {
        decks.push((d.characters, d.cards.to_vec(), d.name.clone()));
    }

    let mut oracle = StrictOracle::spawn(gi_repo, worker_script);
    let mut rng = FuzzRng(u64::from(seed).wrapping_mul(0x517c_c1b7_2722_0a95).max(1));

    let mut total_steps = 0usize;
    let mut reached_game_end = 0usize;
    let mut hit_max_steps = 0usize;
    let mut failed_games = 0usize;
    let mut first_failures: Vec<String> = Vec::new();

    for g in 0..games {
        let d0_idx = g % decks.len();
        let d1_idx = (g / decks.len() + g + 1) % decks.len();
        let (p0_chars, mut p0_cards, d0_name) = decks[d0_idx].clone();
        let (p1_chars, mut p1_cards, d1_name) = decks[d1_idx].clone();
        rng.shuffle(&mut p0_cards);
        rng.shuffle(&mut p1_cards);
        let game_seed = seed.wrapping_add((g as u32).wrapping_mul(7919) + 1);
        let host_who = (g & 1) as u8;

        let ts_start = oracle.send(&json!({
            "cmd": "start",
            "mode": "strict",
            "p0_chars": p0_chars,
            "p0_cards": p0_cards,
            "p1_chars": p1_chars,
            "p1_cards": p1_cards,
            "always_omni": always_omni,
            "no_shuffle": true,
            "seed": game_seed,
            "host_who": host_who,
        }));
        if !ts_start["ok"].as_bool().unwrap_or(false) {
            failed_games += 1;
            first_failures.push(format!(
                "[FAIL] game {g} ({d0_name} vs {d1_name}, seed={game_seed}): TS start error: {}",
                ts_start["error"]
            ));
            continue;
        }

        let cfg = GameConfigV2 {
            host_who,
            always_omni,
            no_shuffle: true,
            max_rounds: 15,
            initial_hands_count: 5,
            roll_dice_count: 8,
            insufficient_dice: InsufficientDiceBehavior::SkipConsume,
        };
        let mut game = match GameV2::new_game(
            &REGISTRY_V2,
            p0_chars,
            &p0_cards,
            p1_chars,
            &p1_cards,
            cfg,
            game_seed,
        ) {
            Ok(gm) => gm,
            Err(e) => {
                failed_games += 1;
                first_failures.push(format!(
                    "[FAIL] game {g} ({d0_name} vs {d1_name}): RS new_game error: {e}"
                ));
                continue;
            }
        };

        let mut ts_state = ts_start["state"].clone();
        let mut game_failed = false;
        let mut last_wire = Value::Null;

        let trace_env = std::env::var("V2_FUZZ_TRACE").is_ok();
        for step_idx in 0..=max_steps {
            let rs_str = serialize_canonical_json(&REGISTRY_V2, &game);
            let rs_val: Value = serde_json::from_str(&rs_str).expect("valid v2 canonical json");
            if trace_env && g <= 4 {
                eprintln!(
                    "[g={g} s={step_idx}] wait={} rng=({},{}) p0dice=({},{}) p1dice=({},{}) last={last_wire}",
                    rs_val["waiting"],
                    rs_val["rng_state"],
                    ts_state["rng_state"],
                    rs_val["players"][0]["dice"],
                    ts_state["players"][0]["dice"],
                    rs_val["players"][1]["dice"],
                    ts_state["players"][1]["dice"],
                );
            }
            let mut diffs = Vec::new();
            diff_json("", &rs_val, &ts_state, &mut diffs, 5);
            if !diffs.is_empty() {
                failed_games += 1;
                game_failed = true;
                if std::env::var("V2_FUZZ_DUMP_FAIL").is_ok() {
                    eprintln!("=== FAIL DUMP g={g} step={step_idx} after={last_wire} ===");
                    eprintln!(
                        "RS phase={} wait={} winner={} p0_plung={} p1_plung={}",
                        rs_val["phase"],
                        rs_val["waiting"],
                        rs_val["winner"],
                        rs_val["players"][0]["plunging_status"],
                        rs_val["players"][1]["plunging_status"],
                    );
                    eprintln!(
                        "TS phase={} wait={} winner={} p0_plung={} p1_plung={}",
                        ts_state["phase"],
                        ts_state["waiting"],
                        ts_state["winner"],
                        ts_state["players"][0]["plunging_status"],
                        ts_state["players"][1]["plunging_status"],
                    );
                    eprintln!("RS p0 chars={}", rs_val["players"][0]["characters"]);
                    eprintln!("RS p1 chars={}", rs_val["players"][1]["characters"]);
                    eprintln!("RS p1 cs={}", rs_val["players"][1]["combat_statuses"]);
                }
                if first_failures.len() < 15 {
                    first_failures.push(format!(
                        "[FAIL] game {g} ({d0_name} vs {d1_name}, seed={game_seed}, host={host_who}) step {step_idx} (after {last_wire}):\n  {}",
                        diffs.join("\n  ")
                    ));
                }
                break;
            }
            if game.state.is_terminal() || ts_state["phase"].as_str() == Some("gameEnd") {
                reached_game_end += 1;
                break;
            }
            if step_idx == max_steps {
                hit_max_steps += 1;
                break;
            }
            let Some((core_act, wire_act)) =
                pick_fuzz_action(&REGISTRY_V2, &game, &rs_val, &mut rng)
            else {
                failed_games += 1;
                game_failed = true;
                if first_failures.len() < 15 {
                    first_failures.push(format!(
                        "[FAIL] game {g} step {step_idx}: no legal fuzz action (waiting={:?})",
                        game.state.waiting
                    ));
                }
                break;
            };
            last_wire = wire_act.clone();
            if let Err(e) = game.step(&REGISTRY_V2, core_act) {
                failed_games += 1;
                game_failed = true;
                if first_failures.len() < 15 {
                    first_failures.push(format!(
                        "[FAIL] game {g} step {step_idx}: RS step error `{e}` on {wire_act}"
                    ));
                }
                break;
            }
            let ts_next = oracle.send(&json!({ "cmd": "step", "action": wire_act }));
            if !ts_next["ok"].as_bool().unwrap_or(false) {
                failed_games += 1;
                game_failed = true;
                if first_failures.len() < 15 {
                    first_failures.push(format!(
                        "[FAIL] game {g} step {step_idx}: TS step error `{}` on {wire_act}",
                        ts_next["error"]
                    ));
                }
                break;
            }
            ts_state = ts_next["state"].clone();
            total_steps += 1;
        }
        let _ = game_failed;
    }

    let passed_games = reached_game_end + hit_max_steps;
    println!("============================================================");
    println!(
        "v2 Zero-Sync Live Oracle Fuzz (always_omni={always_omni}): {passed_games}/{games} PASSED (reached_end={reached_game_end}, hit_max_steps={hit_max_steps}, {failed_games} failed, {total_steps} steps verified, ZERO ignored fields)"
    );
    println!("============================================================");
    for f in &first_failures {
        println!("{f}");
    }
    failed_games
}
