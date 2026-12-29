// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Layer 4 & Layer 4.5 End-to-End Protobuf Wire Bot (`ts/src/e2e_proto/run_e2e.ts` partner):
// Speaks line-delimited JSON `{ op: "reset" | "notify" | "rpc" | "quit" }` over stdio,
// decoding real `@gi-tcg/core` protobuf `Notification` and `RpcRequest` frames,
// maintaining `ShadowSession`, running single-encoder observation encoding, replying with
// base64-encoded `RpcResponse`, and (when `truth_canonical` is supplied) comparing every
// wire-observable canonical field + legal action mask bit-for-bit against real `@gi-tcg/core`.

use std::io::{self, BufRead, Write};

use retaim_core::REGISTRY_V2;
use retaim_core::action::{
    ACTION_SPACE_SIZE, IDX_DECLARE_END, IDX_MULLIGAN_BASE, IDX_PLAY_BASE, IDX_REROLL_BASE,
    IDX_SELECT_BASE, IDX_SKILL_BASE, IDX_SWITCH_BASE, IDX_TECHNIQUE, IDX_TUNE_BASE,
    NUM_REROLL_PRESETS,
};
use retaim_core::encoder::{ACTIVE_SKILLS_TOK_START, GLOBAL_FEAT_DIM, TOKEN_FEAT_DIM};
use retaim_core::v2::canonical::serialize_canonical_json;
use retaim_core::v2::game::LegalActionV2;
use retaim_proto::action_map::rl_index_to_pb_response_with_pv_and_sub;
use retaim_proto::bridge::{
    ShadowSession, decode_notification_b64, decode_request_b64, encode_response_b64,
};
use retaim_proto::client::DeckPayload;
use retaim_proto::pb;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BotPolicy {
    Greedy,
    Random,
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn pick_legal_rl_index(
    mask: &[bool; ACTION_SPACE_SIZE],
    policy: BotPolicy,
    rng: &mut u64,
) -> Option<usize> {
    if policy == BotPolicy::Random {
        let mut legal = [0usize; ACTION_SPACE_SIZE];
        let mut n = 0usize;
        for (idx, &ok) in mask.iter().enumerate() {
            if ok {
                legal[n] = idx;
                n += 1;
            }
        }
        if n == 0 {
            return None;
        }
        let pick = (next_u64(rng) as usize) % n;
        return Some(legal[pick]);
    }
    // Prefer skills (incl. Technique) -> play cards -> select choices -> switch -> tuning -> reroll -> mulligan -> declare end
    (IDX_SKILL_BASE..IDX_PLAY_BASE)
        .chain(std::iter::once(IDX_TECHNIQUE))
        .chain(IDX_PLAY_BASE..IDX_TUNE_BASE)
        .chain(IDX_SELECT_BASE..IDX_TECHNIQUE)
        .chain(IDX_SWITCH_BASE..IDX_SKILL_BASE)
        .chain(IDX_TUNE_BASE..IDX_DECLARE_END)
        .chain(IDX_REROLL_BASE..IDX_REROLL_BASE + NUM_REROLL_PRESETS)
        .chain(IDX_MULLIGAN_BASE..IDX_REROLL_BASE)
        .chain(std::iter::once(IDX_DECLARE_END))
        .find(|&idx| mask[idx])
}

fn sorted_def_ids(arr: Option<&Value>) -> Vec<u64> {
    let mut ids: Vec<u64> = arr
        .and_then(Value::as_array)
        .map(|xs| {
            xs.iter()
                .filter_map(|x| x.get("def_id").and_then(Value::as_u64))
                .collect()
        })
        .unwrap_or_default();
    ids.sort_unstable();
    ids
}

fn def_ids_in_order(arr: Option<&Value>) -> Vec<u64> {
    arr.and_then(Value::as_array)
        .map(|xs| {
            xs.iter()
                .filter_map(|x| x.get("def_id").and_then(Value::as_u64))
                .collect()
        })
        .unwrap_or_default()
}

fn conductive_counts(arr: Option<&Value>) -> Vec<i64> {
    arr.and_then(Value::as_array)
        .map(|xs| {
            xs.iter()
                .map(|card| {
                    card.get("attachments")
                        .and_then(Value::as_array)
                        .map(|atts| {
                            atts.iter()
                                .filter(|a| a.get("def_id").and_then(Value::as_u64) == Some(300001))
                                .filter_map(|a| {
                                    a.get("vars")
                                        .and_then(|v| v.get("layer"))
                                        .and_then(Value::as_i64)
                                })
                                .sum::<i64>()
                        })
                        .unwrap_or(0)
                })
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VarCheckMode {
    VisibleOnly,
    HiddenScoped { is_me: bool },
}

/// Minimal info-theoretic allowlist of opponent entity variables whose true value
/// depends on hidden opponent state never transmitted on the protobuf wire.
fn is_info_theoretically_hidden_opp_var(def_id: u32, var_name: &str) -> bool {
    match def_id {
        // Vanarana: stored opponent dice faces are hidden on the wire.
        321011 => matches!(var_name, "d1" | "d2"),
        // DeepDevourersDomain: depends on hidden opponent tuned card costs when `definition_id == 0`.
        122041 => matches!(
            var_name,
            "card0Cost" | "card1Cost" | "totalMaxCost" | "totalMaxCostCount" | "extraMaxHealth"
        ),
        // TheReturn (300012): depends on hidden opponent discarded card IDs when `definition_id == 0`.
        300012 => matches!(var_name, "card0Id" | "card1Id" | "card2Id"),
        _ => false,
    }
}

fn compare_entity_list_vars(
    errs: &mut Vec<String>,
    label: &str,
    shadow_arr: Option<&Value>,
    truth_arr: Option<&Value>,
    mode: VarCheckMode,
) {
    let Some(s_xs) = shadow_arr.and_then(Value::as_array) else {
        return;
    };
    let Some(t_xs) = truth_arr.and_then(Value::as_array) else {
        return;
    };
    if s_xs.len() != t_xs.len() {
        errs.push(format!(
            "{label}.len: shadow={} truth={}",
            s_xs.len(),
            t_xs.len()
        ));
        return;
    }
    for (i, (se, te)) in s_xs.iter().zip(t_xs.iter()).enumerate() {
        let sd = se.get("def_id").and_then(Value::as_u64).unwrap_or(0);
        let td = te.get("def_id").and_then(Value::as_u64).unwrap_or(0);
        if sd != td {
            errs.push(format!("{label}[{i}].def_id: shadow={sd} truth={td}"));
            continue;
        }
        let s_vars = se.get("vars").and_then(Value::as_object);
        let t_vars = te.get("vars").and_then(Value::as_object);
        match mode {
            VarCheckMode::VisibleOnly => {
                // Check wire-observable visible_var only.
                let Some(eidx) = REGISTRY_V2.find_entity(sd as u32) else {
                    continue;
                };
                let ed = &REGISTRY_V2.entities[eidx as usize];
                if ed.visible_var != u8::MAX
                    && let Some(&vname) = REGISTRY_V2.var_names.get(ed.visible_var as usize)
                {
                    let sv = s_vars.and_then(|m| m.get(vname));
                    let tv = t_vars.and_then(|m| m.get(vname));
                    if sv != tv {
                        errs.push(format!(
                            "{label}[{i}](def={sd}).vars.{vname}: shadow={sv:?} truth={tv:?}"
                        ));
                    }
                }
            }
            VarCheckMode::HiddenScoped { is_me } => {
                if is_me {
                    if s_vars != t_vars {
                        errs.push(format!(
                            "hidden_var[me]: {label}[{i}](def={sd}).vars shadow={s_vars:?} truth={t_vars:?}"
                        ));
                    }
                } else {
                    // Check every opponent var EXCEPT the minimal info-theoretically hidden allowlist.
                    let mut keys: Vec<&str> = Vec::new();
                    if let Some(m) = s_vars {
                        for k in m.keys() {
                            if !keys.contains(&k.as_str()) {
                                keys.push(k.as_str());
                            }
                        }
                    }
                    if let Some(m) = t_vars {
                        for k in m.keys() {
                            if !keys.contains(&k.as_str()) {
                                keys.push(k.as_str());
                            }
                        }
                    }
                    keys.sort_unstable();
                    for vname in keys {
                        if is_info_theoretically_hidden_opp_var(sd as u32, vname) {
                            continue;
                        }
                        let sv = s_vars.and_then(|m| m.get(vname));
                        let tv = t_vars.and_then(|m| m.get(vname));
                        if sv != tv {
                            errs.push(format!(
                                "hidden_var[opp]: {label}[{i}](def={sd}).vars.{vname} shadow={sv:?} truth={tv:?}"
                            ));
                        }
                    }
                }
            }
        }
    }
}

fn compare_observable_canonical(
    shadow: &Value,
    truth: &Value,
    my_who: usize,
    req: &pb::Request,
    shadow_mask: u128,
    pb_mask: u128,
    verify_hidden_vars: bool,
) -> Vec<String> {
    let mut errs = Vec::new();
    for key in ["phase", "round", "current_turn", "winner"] {
        if shadow.get(key) != truth.get(key) {
            errs.push(format!(
                "{key}: shadow={} truth={}",
                shadow.get(key).unwrap_or(&Value::Null),
                truth.get(key).unwrap_or(&Value::Null)
            ));
        }
    }

    // Waiting prompt kind/actor parity.
    if let (Some(sw), Some(tw)) = (shadow.get("waiting"), truth.get("waiting")) {
        if sw.get("kind") != tw.get("kind") || sw.get("actor") != tw.get("actor") {
            errs.push(format!(
                "waiting: shadow={{kind:{},actor:{}}} truth={{kind:{},actor:{}}}",
                sw.get("kind").unwrap_or(&Value::Null),
                sw.get("actor").unwrap_or(&Value::Null),
                tw.get("kind").unwrap_or(&Value::Null),
                tw.get("actor").unwrap_or(&Value::Null),
            ));
        }
    } else if shadow.get("waiting").is_some() != truth.get("waiting").is_some() {
        errs.push(format!(
            "waiting: shadow={} truth={}",
            shadow.get("waiting").unwrap_or(&Value::Null),
            truth.get("waiting").unwrap_or(&Value::Null),
        ));
    }

    // Legal action mask parity (excluding SelectCard / SelectOption which carry server prompt details)
    let is_select = matches!(
        req.request.as_ref(),
        Some(pb::request::Request::SelectCard(_) | pb::request::Request::SelectOption(_))
    );
    if !is_select && shadow_mask != pb_mask {
        let only_shadow = shadow_mask & !pb_mask;
        let only_pb = pb_mask & !shadow_mask;
        errs.push(format!(
            "mask: shadow={shadow_mask:#x} pb={pb_mask:#x} only_shadow={only_shadow:#x} only_pb={only_pb:#x}"
        ));
    }

    // Compare players
    if let (Some(sp_arr), Some(tp_arr)) = (
        shadow.get("players").and_then(Value::as_array),
        truth.get("players").and_then(Value::as_array),
    ) && sp_arr.len() == 2
        && tp_arr.len() == 2
    {
        for p in 0..2usize {
            let sp = &sp_arr[p];
            let tp = &tp_arr[p];
            let is_me = p == (my_who & 1);
            let tag = if is_me {
                format!("p{p}(me)")
            } else {
                format!("p{p}(opp)")
            };
            for key in [
                "active_slot",
                "declared_end",
                "legend_used",
                "has_defeated",
                "can_charged",
                "plunging_status",
                "skip_next_turn",
                "defeated_switching",
            ] {
                if sp.get(key) != tp.get(key) {
                    errs.push(format!(
                        "{tag}.{key}: shadow={} truth={}",
                        sp.get(key).unwrap_or(&Value::Null),
                        tp.get(key).unwrap_or(&Value::Null)
                    ));
                }
            }

            if is_me {
                if sp.get("dice") != tp.get("dice") {
                    errs.push(format!(
                        "{tag}.dice: shadow={} truth={}",
                        sp.get("dice").unwrap_or(&Value::Null),
                        tp.get("dice").unwrap_or(&Value::Null)
                    ));
                }
                if sp.get("initial_pile_def_ids") != tp.get("initial_pile_def_ids") {
                    errs.push(format!(
                        "{tag}.initial_pile_def_ids mismatch: shadow={} truth={}",
                        sp.get("initial_pile_def_ids").unwrap_or(&Value::Null),
                        tp.get("initial_pile_def_ids").unwrap_or(&Value::Null)
                    ));
                }
                let s_hand = def_ids_in_order(sp.get("hands"));
                let t_hand = def_ids_in_order(tp.get("hands"));
                if s_hand != t_hand {
                    errs.push(format!("{tag}.hands: shadow={s_hand:?} truth={t_hand:?}"));
                } else if !is_select
                    && let (Some(sh_arr), Some(th_arr)) = (
                        sp.get("hands").and_then(Value::as_array),
                        tp.get("hands").and_then(Value::as_array),
                    )
                {
                    // Skip during `SelectCard`/`SelectOption` prompts: upstream `io.ts:375` drops
                    // `removeEntity` for `type === "attachment"` mid-effect before flushing state.
                    for (hi, (sh, th)) in sh_arr.iter().zip(th_arr.iter()).enumerate() {
                        let s_att = sorted_def_ids(sh.get("attachments"));
                        let t_att = sorted_def_ids(th.get("attachments"));
                        if s_att != t_att {
                            errs.push(format!(
                                "{tag}.hands[{hi}].attachments: shadow={s_att:?} truth={t_att:?}"
                            ));
                        }
                    }
                }
                let s_pile = sorted_def_ids(sp.get("pile"));
                let t_pile = sorted_def_ids(tp.get("pile"));
                if s_pile != t_pile {
                    errs.push(format!(
                        "{tag}.pile_multiset: shadow_len={} truth_len={} shadow={s_pile:?} truth={t_pile:?}",
                        s_pile.len(),
                        t_pile.len()
                    ));
                }
            } else {
                let s_dlen = sp.get("dice").and_then(Value::as_array).map_or(0, Vec::len);
                let t_dlen = tp.get("dice").and_then(Value::as_array).map_or(0, Vec::len);
                let is_roll_phase = truth.get("phase").and_then(Value::as_str) == Some("roll");
                let is_roll_reroll = is_roll_phase
                    && matches!(
                        req.request.as_ref(),
                        Some(pb::request::Request::RerollDice(_))
                    );
                if s_dlen != t_dlen && !(is_roll_reroll && s_dlen == 8) {
                    errs.push(format!("{tag}.dice.len: shadow={s_dlen} truth={t_dlen}"));
                }
                let s_hlen = sp
                    .get("hands")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                let t_hlen = tp
                    .get("hands")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                if s_hlen != t_hlen {
                    errs.push(format!("{tag}.hands.len: shadow={s_hlen} truth={t_hlen}"));
                } else {
                    let s_cond = conductive_counts(sp.get("hands"));
                    let t_cond = conductive_counts(tp.get("hands"));
                    if s_cond != t_cond {
                        errs.push(format!(
                            "{tag}.hands.conductive: shadow={s_cond:?} truth={t_cond:?}"
                        ));
                    }
                }
                let s_plen = sp.get("pile").and_then(Value::as_array).map_or(0, Vec::len);
                let t_plen = tp.get("pile").and_then(Value::as_array).map_or(0, Vec::len);
                if s_plen != t_plen {
                    errs.push(format!("{tag}.pile.len: shadow={s_plen} truth={t_plen}"));
                }
            }

            // Characters (exact including extra_vars!)
            if let (Some(sc_arr), Some(tc_arr)) = (
                sp.get("characters").and_then(Value::as_array),
                tp.get("characters").and_then(Value::as_array),
            ) {
                for (ci, (sc, tc)) in sc_arr.iter().zip(tc_arr.iter()).enumerate() {
                    for key in [
                        "def_id",
                        "hp",
                        "max_hp",
                        "alive",
                        "energy",
                        "max_energy",
                        "aura",
                        "extra_vars",
                    ] {
                        if sc.get(key) != tc.get(key) {
                            errs.push(format!(
                                "{tag}.chars[{ci}].{key}: shadow={} truth={}",
                                sc.get(key).unwrap_or(&Value::Null),
                                tc.get(key).unwrap_or(&Value::Null)
                            ));
                        }
                    }
                    let var_mode = if verify_hidden_vars {
                        VarCheckMode::HiddenScoped { is_me }
                    } else {
                        VarCheckMode::VisibleOnly
                    };
                    compare_entity_list_vars(
                        &mut errs,
                        &format!("{tag}.chars[{ci}].entities"),
                        sc.get("entities"),
                        tc.get("entities"),
                        var_mode,
                    );
                }
            }

            let var_mode = if verify_hidden_vars {
                VarCheckMode::HiddenScoped { is_me }
            } else {
                VarCheckMode::VisibleOnly
            };
            for area in ["summons", "supports", "combat_statuses"] {
                compare_entity_list_vars(
                    &mut errs,
                    &format!("{tag}.{area}"),
                    sp.get(area),
                    tp.get(area),
                    var_mode,
                );
            }

            for log_key in ["round_skill_log", "phase_damage_log", "phase_reaction_log"] {
                if sp.get(log_key) != tp.get(log_key) {
                    errs.push(format!(
                        "{tag}.{log_key}: shadow={} truth={}",
                        sp.get(log_key).unwrap_or(&Value::Null),
                        tp.get(log_key).unwrap_or(&Value::Null)
                    ));
                }
            }
        }
    }

    // All 12 Extensions (for 50002602 `absorbed`, check only `me` slot since opp dice are hidden)
    if let (Some(se_arr), Some(te_arr)) = (
        shadow.get("extensions").and_then(Value::as_array),
        truth.get("extensions").and_then(Value::as_array),
    ) {
        for te in te_arr {
            let eid = te.get("id").and_then(Value::as_u64).unwrap_or(0);
            let Some(se) = se_arr
                .iter()
                .find(|x| x.get("id").and_then(Value::as_u64) == Some(eid))
            else {
                errs.push(format!("ext[{eid}]: missing in shadow"));
                continue;
            };
            if eid == 50002602 {
                for p in 0..2usize {
                    let s_p = se
                        .get("state")
                        .and_then(|s| s.get("absorbed"))
                        .and_then(|a| a.get(p));
                    let t_p = te
                        .get("state")
                        .and_then(|s| s.get("absorbed"))
                        .and_then(|a| a.get(p));
                    if s_p != t_p {
                        errs.push(format!(
                            "ext[50002602].absorbed[p{p}]: shadow={s_p:?} truth={t_p:?}"
                        ));
                    }
                }
            } else if eid == 50311308 {
                // `NonInitialPlayedCardExtension` (`claymore.gts:243`) checks against the player's
                // secret 30-card `initialPile`, which is genuinely hidden on the wire for `opp`.
                let s_me = se
                    .get("state")
                    .and_then(|s| s.get("defIds"))
                    .and_then(|a| a.get(my_who & 1));
                let t_me = te
                    .get("state")
                    .and_then(|s| s.get("defIds"))
                    .and_then(|a| a.get(my_who & 1));
                if s_me != t_me {
                    errs.push(format!(
                        "ext[50311308].defIds[me]: shadow={s_me:?} truth={t_me:?}"
                    ));
                }
            } else if se.get("state") != te.get("state") {
                errs.push(format!(
                    "ext[{eid}]: shadow={} truth={}",
                    se.get("state").unwrap_or(&Value::Null),
                    te.get("state").unwrap_or(&Value::Null)
                ));
            }
        }
    }

    errs
}

fn main() {
    let mut cli_policy = BotPolicy::Greedy;
    let mut cli_seed: u64 = 0x5EED_CAFE_1234_5678;
    let mut cli_verify_hidden_vars = false;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--policy" if i + 1 < args.len() => {
                cli_policy = match args[i + 1].as_str() {
                    "random" => BotPolicy::Random,
                    _ => BotPolicy::Greedy,
                };
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                if let Ok(s) = args[i + 1].parse::<u64>() {
                    cli_seed = s;
                }
                i += 2;
            }
            "--verify-hidden-vars" => {
                cli_verify_hidden_vars = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    let mut my_who: usize = 0;
    let mut policy = cli_policy;
    let mut verify_hidden_vars = cli_verify_hidden_vars;
    let mut rng_state = cli_seed;
    let mut session = ShadowSession::new(0, None);
    let mut last_state: Option<pb::State> = None;

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else {
            break;
        };
        if line.trim().is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[proto_stdio_bot] invalid json: {e}");
                break;
            }
        };
        let op = msg.get("op").and_then(Value::as_str).unwrap_or("");
        match op {
            "reset" => {
                my_who = msg.get("who").and_then(Value::as_u64).unwrap_or(0) as usize;
                policy = match msg.get("policy").and_then(Value::as_str) {
                    Some("random") => BotPolicy::Random,
                    Some("greedy") => BotPolicy::Greedy,
                    _ => cli_policy,
                };
                verify_hidden_vars = msg
                    .get("verify_hidden_vars")
                    .and_then(Value::as_bool)
                    .unwrap_or(cli_verify_hidden_vars);
                if let Some(s) = msg.get("seed").and_then(Value::as_u64) {
                    rng_state = s ^ ((my_who as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                }
                let own_deck = msg.get("deck").and_then(|d| {
                    let characters: Vec<u32> = d
                        .get("characters")?
                        .as_array()?
                        .iter()
                        .filter_map(|v| v.as_u64().map(|x| x as u32))
                        .collect();
                    let cards: Vec<u32> = d
                        .get("cards")?
                        .as_array()?
                        .iter()
                        .filter_map(|v| v.as_u64().map(|x| x as u32))
                        .collect();
                    Some(DeckPayload { characters, cards })
                });
                session = ShadowSession::new(my_who, own_deck);
                last_state = None;
                let _ = writeln!(out, "{}", json!({ "ok": true }));
                let _ = out.flush();
            }
            "notify" => {
                if let Some(b64) = msg.get("payload_b64").and_then(Value::as_str)
                    && let Ok(notif) = decode_notification_b64(b64)
                {
                    session.observe_notification(&notif, my_who);
                    if let Some(st) = notif.state {
                        last_state = Some(st);
                    }
                }
            }
            "rpc" => {
                let b64 = msg.get("payload_b64").and_then(Value::as_str).unwrap_or("");
                let req = decode_request_b64(b64).expect("decode RpcRequest");
                let st = last_state.as_ref().expect("state must precede rpc");

                let view = session.prepare_decision(st, &req);

                let mut parity_errors: Vec<String> = Vec::new();
                if !view.actor_obs.iter().all(|x| x.is_finite()) {
                    parity_errors.push("actor_obs contains non-finite value".to_string());
                }
                if let Some(truth_canon) = msg.get("truth_canonical") {
                    if let Some(ref shadow) = view.shadow_game {
                        let shadow_json = serialize_canonical_json(&REGISTRY_V2, shadow);
                        let shadow_val: Value =
                            serde_json::from_str(&shadow_json).expect("parse shadow canonical");
                        parity_errors.extend(compare_observable_canonical(
                            &shadow_val,
                            truth_canon,
                            my_who,
                            &req,
                            view.shadow_mask_bits,
                            view.mask_bits,
                            verify_hidden_vars,
                        ));
                        // Verify effective_skill_cost_delta (`ACTIVE_SKILLS::row[20]`) parity vs wire `pb::ActionRequest`.
                        if let Some(pb::request::Request::Action(act_req)) = req.request.as_ref()
                            && st.player.len() >= 2
                        {
                            let p_me = &st.player[my_who & 1];
                            let p_opp = &st.player[(my_who ^ 1) & 1];
                            let shadow_legal = shadow.legal_actions(&REGISTRY_V2);
                            for a in &act_req.action {
                                if a.validity != pb::ActionValidity::Valid as i32
                                    || !matches!(a.action, Some(pb::action::Action::UseSkill(_)))
                                {
                                    continue;
                                }
                                let Some(rl_idx) =
                                    retaim_proto::action_map::pb_action_to_rl_index(p_me, p_opp, a)
                                else {
                                    continue;
                                };
                                let pb_dice_total: u8 = a
                                    .required_cost
                                    .iter()
                                    .filter(|r| {
                                        (0..=pb::DiceRequirementType::Aligned as i32)
                                            .contains(&r.r#type)
                                    })
                                    .map(|r| r.count.max(0) as u8)
                                    .sum();
                                let want_tech = rl_idx == IDX_TECHNIQUE;
                                let want_slot = if want_tech {
                                    0u8
                                } else {
                                    (rl_idx - IDX_SKILL_BASE) as u8
                                };
                                if let Some(LegalActionV2::UseSkill {
                                    cost, skill_idx, ..
                                }) = shadow_legal.iter().find(|la| {
                                    matches!(
                                        la,
                                        LegalActionV2::UseSkill {
                                            is_technique,
                                            skill_slot,
                                            ..
                                        } if *is_technique == want_tech
                                            && (want_tech || *skill_slot == want_slot)
                                    )
                                }) {
                                    let sh_dice_total = cost.dice_total();
                                    if sh_dice_total != pb_dice_total {
                                        parity_errors.push(format!(
                                            "skill_cost_dice_total[rl={rl_idx}]: shadow={sh_dice_total} pb={pb_dice_total}"
                                        ));
                                    }
                                    let tok_slot = if want_tech { 4 } else { want_slot as usize };
                                    let base_dice = REGISTRY_V2.skills[*skill_idx as usize]
                                        .init_cfg
                                        .map_or(0u8, |ic| ic.required_cost.dice_total());
                                    let expected_delta = (i32::from(pb_dice_total)
                                        - i32::from(base_dice))
                                    .clamp(-6, 6)
                                        as f32
                                        / 3.0;
                                    let got_delta = view.actor_obs[GLOBAL_FEAT_DIM
                                        + (ACTIVE_SKILLS_TOK_START + tok_slot) * TOKEN_FEAT_DIM
                                        + 20];
                                    if (got_delta - expected_delta).abs() > 1e-6 {
                                        parity_errors.push(format!(
                                            "active_skill_cost_delta[slot={tok_slot}]: got={got_delta} expected={expected_delta}"
                                        ));
                                    }
                                }
                            }
                        }
                    } else {
                        parity_errors.push("shadow_game is None".to_string());
                    }
                }

                let chosen_idx = pick_legal_rl_index(&view.mask_bool, policy, &mut rng_state)
                    .unwrap_or(IDX_DECLARE_END);
                let chosen_sub = if let Some(sg) = view.shadow_game.as_ref()
                    && sg.has_multi_rl_target_action(&REGISTRY_V2, my_who as u8)
                {
                    let mut subs = [0u8; 4];
                    let n_subs = sg.legal_sub_targets_for_rl_action(
                        &REGISTRY_V2,
                        my_who as u8,
                        chosen_idx,
                        &mut subs,
                    );
                    if n_subs >= 1 { subs[0] } else { 0 }
                } else {
                    0
                };
                let resp = rl_index_to_pb_response_with_pv_and_sub(
                    st, my_who, &req, chosen_idx, chosen_sub, None,
                );
                let used_dice = retaim_proto::session::pb_response_used_dice(&resp);
                session.observe_own_response_with_sub_and_dice(
                    st, &req, chosen_idx, chosen_sub, used_dice,
                );
                let resp_b64 = encode_response_b64(&resp);
                let _ = writeln!(
                    out,
                    "{}",
                    json!({
                        "response_b64": resp_b64,
                        "parity_errors": parity_errors,
                    })
                );
                let _ = out.flush();
            }
            "quit" => break,
            _ => {}
        }
    }
}
