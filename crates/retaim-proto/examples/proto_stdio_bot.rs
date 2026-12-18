// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Layer 4 End-to-End Protobuf Wire Bot (`ts/src/e2e_proto/run_e2e.ts` partner):
// Speaks line-delimited JSON `{ op: "reset" | "notify" | "rpc" | "quit" }` over stdio,
// decoding real `@gi-tcg/core` protobuf `Notification` and `RpcRequest` frames,
// tracking shadow `GameStateV2` + single-encoder observation encoding, and replying
// with base64-encoded `RpcResponse` verified by `@gi-tcg/core`'s strict `verifyRpcResponse`.

use std::io::{self, BufRead, Write};

use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS};
use retaim_proto::bridge::{
    LiveHistoryTracker, decode_notification_b64, decode_request_b64, encode_pb_state_with_tracker,
    encode_response_b64, rl_index_to_pb_response,
};
use retaim_proto::client::DeckPayload;
use retaim_proto::pb;
use serde_json::{Value, json};

fn pick_legal_rl_index(mask: &[bool; ACTION_SPACE_SIZE]) -> Option<usize> {
    // Prefer skills -> play cards -> select choices -> switch -> tuning -> reroll -> mulligan -> declare end
    (3..7)
        .chain(7..47)
        .chain(104..109)
        .chain(0..3)
        .chain(47..57)
        .chain(90..104)
        .chain(58..90)
        .chain(std::iter::once(57))
        .find(|&idx| mask[idx])
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    let mut my_who: usize = 0;
    let mut own_deck: Option<DeckPayload> = None;
    let mut tracker = LiveHistoryTracker::new();
    let mut last_state: Option<pb::State> = None;

    let mut actor_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut token_ids = [0i32; NUM_ENTITY_TOKENS];
    let mut char_equip_ids = [0i32; CHAR_EQUIP_SLOTS];
    let mut mask = [false; ACTION_SPACE_SIZE];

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
                own_deck = msg.get("deck").and_then(|d| {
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
                tracker = LiveHistoryTracker::new();
                last_state = None;
                let _ = writeln!(out, "{}", json!({ "ok": true }));
                let _ = out.flush();
            }
            "notify" => {
                if let Some(b64) = msg.get("payload_b64").and_then(Value::as_str)
                    && let Ok(notif) = decode_notification_b64(b64)
                {
                    tracker.observe_notification(&notif, my_who);
                    if let Some(st) = notif.state {
                        last_state = Some(st);
                    }
                }
            }
            "rpc" => {
                let b64 = msg.get("payload_b64").and_then(Value::as_str).unwrap_or("");
                let req = decode_request_b64(b64).expect("decode RpcRequest");
                let st = last_state.as_ref().expect("state must precede rpc");

                // Exercise the full single-encoder zero-skew pipeline on every live RPC!
                encode_pb_state_with_tracker(
                    st,
                    my_who,
                    Some(&req),
                    &tracker,
                    own_deck.as_ref(),
                    &mut actor_obs,
                    &mut token_ids,
                    &mut char_equip_ids,
                    &mut mask,
                );
                debug_assert!(actor_obs.iter().all(|x| x.is_finite()));

                let chosen_idx = pick_legal_rl_index(&mask).unwrap_or(57);
                let resp = rl_index_to_pb_response(st, my_who, &req, chosen_idx);
                let resp_b64 = encode_response_b64(&resp);
                let _ = writeln!(out, "{}", json!({ "response_b64": resp_b64 }));
                let _ = out.flush();
            }
            "quit" => break,
            _ => {}
        }
    }
}
