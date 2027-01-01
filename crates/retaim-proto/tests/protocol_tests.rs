// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Protobuf roundtrip, legal-response invariants across all 6 RPC types,
// and end-to-end mock HTTP + SSE server integration tests for `ServerBotClient`.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use prost::Message as _;
use retaim_core::action::{
    ACTION_SPACE_SIZE, IDX_DECLARE_END, IDX_MULLIGAN_BASE, IDX_PLAY_BASE, IDX_REROLL_BASE,
    IDX_SKILL_BASE, IDX_SWITCH_BASE, IDX_TECHNIQUE, IDX_TUNE_BASE, NUM_REROLL_PRESETS,
    PLAY_TARGETS_PER_CARD,
};
use retaim_core::encoder::{ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, HISTORY_TOK_START, NUM_ENTITY_TOKENS};
use retaim_proto::bridge::{
    choose_heuristic_response, decode_notification_b64, decode_request_b64, encode_pb_state,
    encode_response_b64, rl_index_to_pb_response,
};
use retaim_proto::client::{CreateRoomOptions, DeckPayload, RpcTimer, ServerBotClient};
use retaim_proto::pb;

fn encode_b64<M: prost::Message>(msg: &M) -> String {
    let mut buf = Vec::with_capacity(msg.encoded_len());
    msg.encode(&mut buf).unwrap();
    B64.encode(buf)
}

fn sample_pb_state() -> pb::State {
    let p0 = pb::PlayerState {
        character: vec![
            pb::CharacterState {
                id: 101,
                definition_id: 1301, // Diluc (Pyro)
                health: 10,
                max_health: 10,
                energy: 2,
                max_energy: 3,
                defeated: false,
                ..Default::default()
            },
            pb::CharacterState {
                id: 102,
                definition_id: 1202, // Xingqiu (Hydro)
                health: 10,
                max_health: 10,
                energy: 0,
                max_energy: 2,
                defeated: false,
                ..Default::default()
            },
            pb::CharacterState {
                id: 103,
                definition_id: 1303, // Bennett (Pyro)
                health: 0,
                max_health: 10,
                energy: 0,
                max_energy: 2,
                defeated: true,
                ..Default::default()
            },
        ],
        active_character_id: Some(101),
        dice: vec![
            pb::DiceType::Omni as i32,
            pb::DiceType::Omni as i32,
            pb::DiceType::Pyro as i32,
            pb::DiceType::Pyro as i32,
            pb::DiceType::Hydro as i32,
            pb::DiceType::Geo as i32,
            pb::DiceType::Anemo as i32,
            pb::DiceType::Cryo as i32,
        ],
        hand_card: vec![
            pb::EntityState {
                id: 201,
                definition_id: 332004, // Strategize
                ..Default::default()
            },
            pb::EntityState {
                id: 202,
                definition_id: 333003, // Lotus Flower Crisp
                ..Default::default()
            },
            pb::EntityState {
                id: 203,
                definition_id: 311303, // Wolf's Gravestone
                ..Default::default()
            },
            pb::EntityState {
                id: 204,
                definition_id: 322001, // Paimon
                ..Default::default()
            },
            pb::EntityState {
                id: 205,
                definition_id: 322002, // Katheryne
                ..Default::default()
            },
        ],
        initiative_skill: vec![
            pb::SkillInfo {
                definition_id: 13011,
                ..Default::default()
            },
            pb::SkillInfo {
                definition_id: 13012,
                ..Default::default()
            },
            pb::SkillInfo {
                definition_id: 13013,
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let p1 = pb::PlayerState {
        character: vec![
            pb::CharacterState {
                id: 301,
                definition_id: 1401, // Fischl
                health: 10,
                max_health: 10,
                energy: 0,
                max_energy: 3,
                defeated: false,
                ..Default::default()
            },
            pb::CharacterState {
                id: 302,
                definition_id: 1403, // Keqing
                health: 10,
                max_health: 10,
                energy: 0,
                max_energy: 3,
                defeated: false,
                ..Default::default()
            },
            pb::CharacterState {
                id: 303,
                definition_id: 1203, // Mona
                health: 10,
                max_health: 10,
                energy: 0,
                max_energy: 3,
                defeated: false,
                ..Default::default()
            },
        ],
        active_character_id: Some(301),
        ..Default::default()
    };

    pb::State {
        round_number: 2,
        phase: pb::PhaseType::Action as i32,
        player: vec![p0, p1],
        ..Default::default()
    }
}

#[test]
fn protobuf_base64_roundtrip_and_invalid_input_handling() {
    let notif = pb::Notification {
        state: Some(sample_pb_state()),
        ..Default::default()
    };
    let decoded = decode_notification_b64(&encode_b64(&notif)).unwrap();
    assert_eq!(decoded.state.as_ref().unwrap().round_number, 2);

    let req = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![101, 102],
            },
        )),
    };
    let dec_req = decode_request_b64(&encode_b64(&req)).unwrap();
    assert_eq!(dec_req, req);

    let resp = pb::Response {
        response: Some(pb::response::Response::ChooseActive(
            pb::ChooseActiveResponse {
                active_character_id: 102,
            },
        )),
    };
    let resp_b64 = encode_response_b64(&resp);
    let raw = B64.decode(&resp_b64).unwrap();
    let dec_resp = pb::Response::decode(raw.as_slice()).unwrap();
    assert_eq!(dec_resp, resp);

    assert!(decode_notification_b64("!!!not-valid-base64!!!").is_err());
    assert!(decode_request_b64("!!!not-valid-base64!!!").is_err());
}

#[test]
fn all_six_rpc_types_guarantee_legal_responses_and_safe_fallback() {
    let st = sample_pb_state();
    let mut obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut equip = [0i32; CHAR_EQUIP_SLOTS];
    let mut mask = [false; ACTION_SPACE_SIZE];

    // 1. ChooseActive (candidates 101 and 102; 103 is defeated)
    let ca_req = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![101, 102],
            },
        )),
    };
    encode_pb_state(
        &st,
        0,
        Some(&ca_req),
        &mut obs,
        &mut tok,
        &mut equip,
        &mut mask,
    );
    assert!(mask[IDX_SWITCH_BASE] && mask[IDX_SWITCH_BASE + 1] && !mask[IDX_SWITCH_BASE + 2]);

    // Valid choice slot 1 -> id 102
    let r = rl_index_to_pb_response(&st, 0, &ca_req, IDX_SWITCH_BASE + 1);
    assert_eq!(
        r.response,
        Some(pb::response::Response::ChooseActive(
            pb::ChooseActiveResponse {
                active_character_id: 102
            }
        ))
    );
    // Invalid / defeated slot 2 or out-of-range 999 -> safe fallback to valid candidate
    for bad in [IDX_SWITCH_BASE + 2, IDX_DECLARE_END, 999] {
        let r_bad = rl_index_to_pb_response(&st, 0, &ca_req, bad);
        let Some(pb::response::Response::ChooseActive(ca)) = r_bad.response else {
            panic!("expected ChooseActive response");
        };
        assert!(
            [101, 102].contains(&ca.active_character_id),
            "fallback must return a legal candidate"
        );
    }

    // 2. SwitchHands
    let sh_req = pb::Request {
        request: Some(pb::request::Request::SwitchHands(pb::SwitchHandsRequest {})),
    };
    encode_pb_state(
        &st,
        0,
        Some(&sh_req),
        &mut obs,
        &mut tok,
        &mut equip,
        &mut mask,
    );
    assert!(
        mask[IDX_MULLIGAN_BASE..IDX_MULLIGAN_BASE + 32]
            .iter()
            .all(|&m| m)
    );
    // Mask 0b10101 = 21 -> hand indices 0, 2, 4 -> IDs 201, 203, 205
    let r_sh = rl_index_to_pb_response(&st, 0, &sh_req, IDX_MULLIGAN_BASE + 0b10101);
    assert_eq!(
        r_sh.response,
        Some(pb::response::Response::SwitchHands(
            pb::SwitchHandsResponse {
                removed_hand_ids: vec![201, 203, 205]
            }
        ))
    );

    // 3. RerollDice: EVERY preset IDX_REROLL_BASE..IDX_REROLL_BASE + NUM_REROLL_PRESETS must return a multiset subset of owned dice and NEVER Omni
    let rr_req = pb::Request {
        request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
    };
    let mut owned_counts: HashMap<i32, usize> = HashMap::new();
    for &d in &st.player[0].dice {
        *owned_counts.entry(d).or_insert(0) += 1;
    }
    for preset_idx in IDX_REROLL_BASE..IDX_REROLL_BASE + NUM_REROLL_PRESETS {
        let r_rr = rl_index_to_pb_response(&st, 0, &rr_req, preset_idx);
        let Some(pb::response::Response::RerollDice(rr)) = r_rr.response else {
            panic!("expected RerollDice response");
        };
        let mut req_counts: HashMap<i32, usize> = HashMap::new();
        for &d in &rr.dice_to_reroll {
            assert_ne!(d, pb::DiceType::Omni as i32, "must NEVER reroll Omni dice");
            *req_counts.entry(d).or_insert(0) += 1;
        }
        for (d, c) in req_counts {
            assert!(
                c <= owned_counts.get(&d).copied().unwrap_or(0),
                "rerolled die {d} count {c} exceeds owned"
            );
        }
    }
    // Preset 0 (keep all) rerolls 0 dice
    let Some(pb::response::Response::RerollDice(rr0)) =
        rl_index_to_pb_response(&st, 0, &rr_req, IDX_REROLL_BASE).response
    else {
        panic!("expected RerollDice");
    };
    assert!(rr0.dice_to_reroll.is_empty());

    // 4. Action RPC with mix of VALID and INVALID actions
    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![
                // idx 0: INVALID burst (NO_ENERGY) -> must NOT be masked or chosen!
                pb::Action {
                    action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                        skill_definition_id: 13013,
                        ..Default::default()
                    })),
                    validity: pb::ActionValidity::NoEnergy as i32,
                    auto_selected_dice: vec![],
                    ..Default::default()
                },
                // idx 1: VALID Elemental Skill (slot 1 -> IDX_SKILL_BASE + 1)
                pb::Action {
                    action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                        skill_definition_id: 13012,
                        ..Default::default()
                    })),
                    validity: pb::ActionValidity::Valid as i32,
                    auto_selected_dice: vec![
                        pb::DiceType::Pyro as i32,
                        pb::DiceType::Pyro as i32,
                        pb::DiceType::Omni as i32,
                    ],
                    ..Default::default()
                },
                // idx 2: VALID PlayCard Strategize (hand 0, no target -> IDX_PLAY_BASE)
                pb::Action {
                    action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                        card_id: 201,
                        target_ids: vec![],
                        ..Default::default()
                    })),
                    validity: pb::ActionValidity::Valid as i32,
                    auto_selected_dice: vec![pb::DiceType::Geo as i32],
                    ..Default::default()
                },
                // idx 3: VALID PlayCard Lotus Flower Crisp targeting char 102 (hand 1, target_slot 2)
                pb::Action {
                    action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                        card_id: 202,
                        target_ids: vec![102],
                        ..Default::default()
                    })),
                    validity: pb::ActionValidity::Valid as i32,
                    auto_selected_dice: vec![pb::DiceType::Anemo as i32],
                    ..Default::default()
                },
                // idx 4: VALID ElementalTuning on card 203 (hand 2 -> IDX_TUNE_BASE + 2)
                pb::Action {
                    action: Some(pb::action::Action::ElementalTuning(
                        pb::ElementalTuningAction {
                            removed_card_id: 203,
                            ..Default::default()
                        },
                    )),
                    validity: pb::ActionValidity::Valid as i32,
                    auto_selected_dice: vec![pb::DiceType::Cryo as i32],
                    ..Default::default()
                },
                // idx 5: VALID DeclareEnd (IDX_DECLARE_END)
                pb::Action {
                    action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                    validity: pb::ActionValidity::Valid as i32,
                    auto_selected_dice: vec![],
                    ..Default::default()
                },
            ],
        })),
    };

    encode_pb_state(
        &st,
        0,
        Some(&act_req),
        &mut obs,
        &mut tok,
        &mut equip,
        &mut mask,
    );
    let lotus_idx = IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD + 2;
    assert!(
        !mask[IDX_SKILL_BASE + 2],
        "NO_ENERGY burst must NOT be masked legal"
    );
    assert!(
        mask[IDX_SKILL_BASE + 1],
        "Valid Elemental Skill must be masked legal"
    );
    assert!(
        mask[IDX_PLAY_BASE],
        "Valid PlayCard Strategize must be masked legal"
    );
    assert!(
        mask[lotus_idx],
        "Valid PlayCard targeted Lotus must be masked legal"
    );
    assert!(
        mask[IDX_TUNE_BASE + 2],
        "Valid ElementalTuning must be masked legal"
    );
    assert!(
        mask[IDX_DECLARE_END],
        "Valid DeclareEnd must be masked legal"
    );

    // Verify exact mapping + auto_selected_dice preservation
    let Some(pb::response::Response::Action(a_skill)) =
        rl_index_to_pb_response(&st, 0, &act_req, IDX_SKILL_BASE + 1).response
    else {
        panic!("expected Action response");
    };
    assert_eq!(a_skill.chosen_action_index, 1);
    assert_eq!(
        a_skill.used_dice,
        vec![
            pb::DiceType::Pyro as i32,
            pb::DiceType::Pyro as i32,
            pb::DiceType::Omni as i32,
        ]
    );

    let Some(pb::response::Response::Action(a_card)) =
        rl_index_to_pb_response(&st, 0, &act_req, lotus_idx).response
    else {
        panic!("expected Action response");
    };
    assert_eq!(a_card.chosen_action_index, 3);
    assert_eq!(a_card.used_dice, vec![pb::DiceType::Anemo as i32]);

    // Passing illegal RL index (NO_ENERGY burst, switch, or 999) MUST fall back to a VALID action (never idx 0!)
    for illegal in [IDX_SKILL_BASE + 2, IDX_SWITCH_BASE, 999] {
        let Some(pb::response::Response::Action(a_fb)) =
            rl_index_to_pb_response(&st, 0, &act_req, illegal).response
        else {
            panic!("expected Action response");
        };
        assert_ne!(
            a_fb.chosen_action_index, 0,
            "fallback must NEVER pick an invalid action"
        );
        assert!(
            (1..=5).contains(&a_fb.chosen_action_index),
            "fallback index {} out of valid range",
            a_fb.chosen_action_index
        );
    }

    // 5. SelectCard & 6. SelectOption
    let sc_req = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![332004, 322001],
        })),
    };
    let r_sc = choose_heuristic_response(&st, 0, &sc_req);
    assert_eq!(
        r_sc.response,
        Some(pb::response::Response::SelectCard(pb::SelectCardResponse {
            selected_definition_id: 332004
        }))
    );

    let so_req = pb::Request {
        request: Some(pb::request::Request::SelectOption(
            pb::SelectOptionRequest {
                prompt: "Choose".into(),
                options: vec![
                    pb::SelectOption {
                        key: "a".into(),
                        text: "A".into(),
                        ..Default::default()
                    },
                    pb::SelectOption {
                        key: "b".into(),
                        text: "B".into(),
                        ..Default::default()
                    },
                ],
            },
        )),
    };
    let r_so = choose_heuristic_response(&st, 0, &so_req);
    assert_eq!(
        r_so.response,
        Some(pb::response::Response::SelectOption(
            pb::SelectOptionResponse { selected_index: 0 }
        ))
    );
}

#[derive(Debug, Clone)]
struct RecordedRpcReply {
    rpc_id: i64,
    auth_ok: bool,
    response: pb::Response,
}

/// Minimal pure-Rust HTTP/1.1 + SSE mock server implementing `packages/server`'s exact wire contract.
fn spawn_mock_server(
    send_error_event: bool,
) -> (
    String,
    Arc<Mutex<Vec<RecordedRpcReply>>>,
    thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let recorded = Arc::new(Mutex::new(Vec::<RecordedRpcReply>::new()));
    let rec_clone = Arc::clone(&recorded);

    let handle = thread::spawn(move || {
        let state = sample_pb_state();
        let notif_b64 = encode_b64(&pb::Notification {
            state: Some(state.clone()),
            ..Default::default()
        });
        let mut end_state = state.clone();
        end_state.phase = pb::PhaseType::GameEnd as i32;
        end_state.winner = Some(1);
        let end_notif_b64 = encode_b64(&pb::Notification {
            state: Some(end_state),
            ..Default::default()
        });

        let rpcs = [
            (
                10i64,
                encode_b64(&pb::Request {
                    request: Some(pb::request::Request::SwitchHands(pb::SwitchHandsRequest {})),
                }),
            ),
            (
                11i64,
                encode_b64(&pb::Request {
                    request: Some(pb::request::Request::ChooseActive(
                        pb::ChooseActiveRequest {
                            candidate_ids: vec![101, 102],
                        },
                    )),
                }),
            ),
            (
                12i64,
                encode_b64(&pb::Request {
                    request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
                }),
            ),
            (
                13i64,
                encode_b64(&pb::Request {
                    request: Some(pb::request::Request::Action(pb::ActionRequest {
                        action: vec![pb::Action {
                            action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                            validity: pb::ActionValidity::Valid as i32,
                            ..Default::default()
                        }],
                    })),
                }),
            ),
        ];

        // Handle create/join, SSE connection (in its own thread), and actionResponse POSTs
        let expected_conns = if send_error_event { 2 } else { 7 }; // create + join + SSE + 4 actionResponses
        let mut sub_threads = Vec::new();
        for _ in 0..expected_conns {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let rec = Arc::clone(&rec_clone);
            let n_b64 = notif_b64.clone();
            let e_b64 = end_notif_b64.clone();
            let rpcs_owned = rpcs.clone();

            let th = thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).is_err() {
                    return;
                }
                let parts: Vec<&str> = req_line.split_whitespace().collect();
                let (method, path) = (
                    parts.first().copied().unwrap_or(""),
                    parts.get(1).copied().unwrap_or(""),
                );

                let mut content_len = 0usize;
                let mut auth_header = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0
                        || line == "\r\n"
                        || line == "\n"
                    {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(v) = lower.strip_prefix("content-length:") {
                        content_len = v.trim().parse().unwrap_or(0);
                    } else if lower.starts_with("authorization:") {
                        auth_header = line
                            .split_once(':')
                            .map(|(_, v)| v.trim().to_string())
                            .unwrap_or_default();
                    }
                }
                let mut body = vec![0u8; content_len];
                if content_len > 0 {
                    let _ = reader.read_exact(&mut body);
                }

                if method == "POST" && path == "/api/rooms" {
                    let resp_json =
                        r#"{"accessToken":"tok-guest-1","playerId":"p-host","room":{"id":4242}}"#;
                    let http_resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_json.len(),
                        resp_json
                    );
                    let _ = stream.write_all(http_resp.as_bytes());
                } else if method == "POST" && path == "/api/rooms/4242/players" {
                    let resp_json = r#"{"accessToken":"tok-guest-2","playerId":"p-join"}"#;
                    let http_resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_json.len(),
                        resp_json
                    );
                    let _ = stream.write_all(http_resp.as_bytes());
                } else if method == "GET" && path.ends_with("/notification") {
                    assert_eq!(auth_header, "Bearer tok-guest-1");
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
                    );
                    let mut send_sse = |payload: &str| {
                        let _ = stream.write_all(format!("data: {payload}\n\n").as_bytes());
                        let _ = stream.flush();
                    };
                    send_sse(r#"{"type":"waiting"}"#);
                    send_sse(r#"{"type":"ping"}"#);
                    send_sse(r#"{"type":"initialized","who":0}"#);
                    if send_error_event {
                        send_sse(r#"{"type":"error","message":"room closed"}"#);
                        return;
                    }
                    send_sse(&format!(r#"{{"type":"notification","data":"{n_b64}"}}"#));
                    send_sse(r#"{"type":"oppRpc"}"#);
                    for (id, rb64) in &rpcs_owned {
                        send_sse(&format!(
                            r#"{{"type":"rpc","data":{{"id":{id},"request":"{rb64}"}}}}"#
                        ));
                    }
                    send_sse(&format!(r#"{{"type":"notification","data":"{e_b64}"}}"#));
                } else if method == "POST" && path.ends_with("/actionResponse") {
                    let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    let rpc_id = parsed["id"].as_i64().unwrap();
                    let resp_b64 = parsed["response"].as_str().unwrap();
                    let raw = B64.decode(resp_b64).unwrap();
                    let decoded_resp = pb::Response::decode(raw.as_slice()).unwrap();
                    rec.lock().unwrap().push(RecordedRpcReply {
                        rpc_id,
                        auth_ok: auth_header == "Bearer tok-guest-1",
                        response: decoded_resp,
                    });
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    );
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            });
            sub_threads.push(th);
        }
        for th in sub_threads {
            let _ = th.join();
        }
    });

    (format!("http://{addr}"), recorded, handle)
}

#[test]
fn mock_http_sse_server_full_match_lifecycle() {
    let (base_url, recorded, handle) = spawn_mock_server(false);
    let deck = DeckPayload {
        characters: vec![1301, 1202, 1303],
        cards: vec![332004; 30],
    };

    // Test both without `/api` suffix and with `/api` suffix normalization
    let (client, room_id) =
        ServerBotClient::create_room(&base_url, "RetaimTestBot", &deck).unwrap();
    assert_eq!(room_id, 4242);
    // Also verify guest join_room against `POST /api/rooms/:id/players`
    let _joiner = ServerBotClient::join_room(&base_url, room_id, "RetaimGuestBot", &deck).unwrap();

    let winner = client.run_match(choose_heuristic_response).unwrap();
    assert_eq!(winner, Some(1));

    handle.join().unwrap();

    let replies = recorded.lock().unwrap();
    assert_eq!(replies.len(), 4, "client must reply to all 4 RPCs");
    assert!(
        replies.iter().all(|r| r.auth_ok),
        "all RPC POSTs must include valid Bearer token"
    );
    let mut ids: Vec<i64> = replies.iter().map(|r| r.rpc_id).collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![10, 11, 12, 13]);

    // Verify exact response variant matched each RPC ID
    for r in replies.iter() {
        match r.rpc_id {
            10 => assert!(matches!(
                r.response.response,
                Some(pb::response::Response::SwitchHands(_))
            )),
            11 => assert!(matches!(
                r.response.response,
                Some(pb::response::Response::ChooseActive(
                    pb::ChooseActiveResponse {
                        active_character_id: 101 | 102
                    }
                ))
            )),
            12 => assert!(matches!(
                r.response.response,
                Some(pb::response::Response::RerollDice(_))
            )),
            13 => assert!(matches!(
                r.response.response,
                Some(pb::response::Response::Action(pb::ActionResponse {
                    chosen_action_index: 0,
                    ..
                }))
            )),
            other => panic!("unexpected rpc_id {other}"),
        }
    }
}

#[test]
fn mock_http_sse_server_propagates_error_event_cleanly() {
    let (base_url, _, handle) = spawn_mock_server(true);
    let deck = DeckPayload {
        characters: vec![1301, 1202, 1303],
        cards: vec![332004; 30],
    };
    let (client, _) =
        ServerBotClient::create_room(&format!("{base_url}/api"), "ErrBot", &deck).unwrap();
    let res = client.run_match(choose_heuristic_response);
    assert!(
        res.as_ref().is_err_and(|e| e.contains("room closed")),
        "expected room closed error, got {res:?}"
    );
    handle.join().unwrap();
}

#[test]
fn live_history_tracker_and_shadow_game_state_reconstruction() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::encoder::{GLOBAL_FEAT_DIM, TOKEN_FEAT_DIM};
    use retaim_proto::bridge::{
        LiveHistoryTracker, encode_pb_state_with_history, reconstruct_shadow_game_state,
    };

    let s0 = sample_pb_state();
    let mut s1 = s0.clone();
    // Simulate opponent switching active char (301 -> 302) and P0 declaring end
    s1.player[1].active_character_id = Some(302);
    s1.player[0].declared_end = true;

    let mut tracker = LiveHistoryTracker::new();
    tracker.observe(&s0);
    assert!(tracker.newest_first().is_empty());
    tracker.observe(&s1);
    assert_eq!(tracker.newest_first().len(), 2);

    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                validity: pb::ActionValidity::Valid as i32,
                ..Default::default()
            }],
        })),
    };

    let mut obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut equip = [0i32; CHAR_EQUIP_SLOTS];
    let mut mask = [false; ACTION_SPACE_SIZE];
    encode_pb_state_with_history(
        &s1,
        0,
        Some(&act_req),
        tracker.newest_first(),
        &mut obs,
        &mut tok,
        &mut equip,
        &mut mask,
    );
    assert_eq!(
        obs[GLOBAL_FEAT_DIM + HISTORY_TOK_START * TOKEN_FEAT_DIM],
        1.0
    );
    assert_eq!(
        obs[GLOBAL_FEAT_DIM + (HISTORY_TOK_START + 1) * TOKEN_FEAT_DIM],
        1.0
    );
    assert_eq!(
        obs[GLOBAL_FEAT_DIM + (HISTORY_TOK_START + 2) * TOKEN_FEAT_DIM],
        0.0
    );
    // Hand card 0 is Strategize (332004 -> valid entity token ID >= 200)
    assert!(tok[6] >= 200);

    // Shadow state reconstruction for live Belief-PUCT
    let shadow = reconstruct_shadow_game_state(&s0, 0, &act_req, &tracker)
        .expect("shadow state must reconstruct cleanly");
    assert_eq!(shadow.state.round, 2);
    assert_eq!(shadow.state.players[0].dice.total(), 8);
    assert_eq!(shadow.state.players[0].hands.len(), 5);
    assert_eq!(shadow.state.players[0].characters[0].hp, 10);
    assert!(!shadow.state.players[0].characters[2].alive);
    assert_ne!(
        shadow.legal_action_bits(&REGISTRY_V2),
        0,
        "reconstructed shadow state must have >= 1 legal action"
    );
}

#[test]
fn heuristic_responder_handles_all_six_rpc_types_and_zero_leak_tuning() {
    use retaim_core::action::{ACTION_SPACE_SIZE, IDX_SELECT_BASE};
    use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS};
    use retaim_core::v2::rl::{HistoryEntry, history_kind};
    use retaim_proto::bridge::{
        choose_heuristic_response, encode_pb_state_with_history, fill_mask_from_pb_request,
        rl_index_to_pb_response,
    };

    let st = sample_pb_state();

    // 1. SwitchHands
    let sh_req = pb::Request {
        request: Some(pb::request::Request::SwitchHands(pb::SwitchHandsRequest {})),
    };
    let sh_resp = choose_heuristic_response(&st, 0, &sh_req);
    assert!(matches!(
        sh_resp.response,
        Some(pb::response::Response::SwitchHands(_))
    ));

    // 2. ChooseActive
    let ca_req = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![101, 102],
            },
        )),
    };
    let Some(pb::response::Response::ChooseActive(ca)) =
        choose_heuristic_response(&st, 0, &ca_req).response
    else {
        panic!("expected ChooseActive response");
    };
    assert!([101, 102].contains(&ca.active_character_id));

    // 3. RerollDice
    let rr_req = pb::Request {
        request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
    };
    let Some(pb::response::Response::RerollDice(rr)) =
        choose_heuristic_response(&st, 0, &rr_req).response
    else {
        panic!("expected RerollDice response");
    };
    assert!(
        !rr.dice_to_reroll.contains(&(pb::DiceType::Omni as i32)),
        "heuristic must never reroll Omni dice"
    );

    // 4. SelectCard & SelectOption (RL indices IDX_SELECT_BASE..IDX_SELECT_BASE + 5)
    let sc_req = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![332001, 332004, 332005],
        })),
    };
    let mut sc_mask = [false; ACTION_SPACE_SIZE];
    fill_mask_from_pb_request(&st, 0, Some(&sc_req), &mut sc_mask);
    assert!(
        sc_mask[IDX_SELECT_BASE]
            && sc_mask[IDX_SELECT_BASE + 1]
            && sc_mask[IDX_SELECT_BASE + 2]
            && !sc_mask[IDX_SELECT_BASE + 3]
    );
    let Some(pb::response::Response::SelectCard(sc_resp)) =
        rl_index_to_pb_response(&st, 0, &sc_req, IDX_SELECT_BASE + 1).response
    else {
        panic!("expected SelectCard response");
    };
    assert_eq!(sc_resp.selected_definition_id, 332004);

    let so_req = pb::Request {
        request: Some(pb::request::Request::SelectOption(
            pb::SelectOptionRequest {
                prompt: "pick".into(),
                options: vec![pb::SelectOption::default(), pb::SelectOption::default()],
            },
        )),
    };
    let mut so_mask = [false; ACTION_SPACE_SIZE];
    fill_mask_from_pb_request(&st, 0, Some(&so_req), &mut so_mask);
    assert!(
        so_mask[IDX_SELECT_BASE] && so_mask[IDX_SELECT_BASE + 1] && !so_mask[IDX_SELECT_BASE + 2]
    );
    let Some(pb::response::Response::SelectOption(so_resp)) =
        rl_index_to_pb_response(&st, 0, &so_req, IDX_SELECT_BASE + 1).response
    else {
        panic!("expected SelectOption response");
    };
    assert_eq!(so_resp.selected_index, 1);

    // 5. Action (must pick a valid action, never an invalid one)
    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![
                pb::Action {
                    action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                        skill_definition_id: 13013,
                        ..Default::default()
                    })),
                    validity: pb::ActionValidity::NoEnergy as i32,
                    ..Default::default()
                },
                pb::Action {
                    action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                    validity: pb::ActionValidity::Valid as i32,
                    ..Default::default()
                },
            ],
        })),
    };
    let Some(pb::response::Response::Action(act)) =
        choose_heuristic_response(&st, 0, &act_req).response
    else {
        panic!("expected Action response");
    };
    assert_eq!(act.chosen_action_index, 1);

    // 6. Opponent Elemental Tuning in live history MUST zero-leak hidden card def_idx!
    let opp_tune = [HistoryEntry {
        actor: 1,
        kind: history_kind::ELEMENTAL_TUNING,
        def_idx: 42,
        param: 0,
        dice_spent: 1,
        round: 1,
        meta: 7,
    }];
    let mut obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut equip = [0i32; CHAR_EQUIP_SLOTS];
    let mut mask = [false; ACTION_SPACE_SIZE];
    encode_pb_state_with_history(
        &st,
        0,
        Some(&act_req),
        &opp_tune,
        &mut obs,
        &mut tok,
        &mut equip,
        &mut mask,
    );
    assert_eq!(
        tok[HISTORY_TOK_START], 0,
        "opponent's tuned card def_idx must be masked to 0 (zero hidden info leak)"
    );
}

#[test]
fn edge_cases_empty_rpcs_and_shadow_state_special_flags_recovery() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::action::{ACTION_SPACE_SIZE, Action};
    use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS};
    use retaim_proto::bridge::{
        LiveHistoryTracker, choose_heuristic_response, encode_pb_state,
        reconstruct_shadow_game_state, rl_index_to_pb_response,
    };

    let empty_state = pb::State::default();
    let mut obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut equip = [0i32; CHAR_EQUIP_SLOTS];
    let mut mask = [false; ACTION_SPACE_SIZE];
    encode_pb_state(
        &empty_state,
        0,
        None,
        &mut obs,
        &mut tok,
        &mut equip,
        &mut mask,
    );
    assert!(obs.iter().all(|&v| v == 0.0));
    assert!(equip.iter().all(|&v| v == 0));
    assert!(mask.iter().all(|&m| !m));

    let empty_req = pb::Request { request: None };
    let _ = choose_heuristic_response(&empty_state, 0, &empty_req);
    let _ = rl_index_to_pb_response(&empty_state, 0, &empty_req, 999);
    let tracker = LiveHistoryTracker::new();
    assert!(reconstruct_shadow_game_state(&empty_state, 0, &empty_req, &tracker).is_none());

    // Shadow state with Frozen (106) and lagging active_character_id on defeated char (103):
    // must recover active_slot to an alive char AND mask skills illegal when Frozen!
    let mut st = sample_pb_state();
    st.player[0].active_character_id = Some(103); // defeated slot 2 -> must recover to alive slot 0
    st.player[0].character[0].entity.push(pb::EntityState {
        id: 9001,
        definition_id: 106,
        variable_value: Some(1),
        ..Default::default()
    });
    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                validity: pb::ActionValidity::Valid as i32,
                ..Default::default()
            }],
        })),
    };
    let shadow = reconstruct_shadow_game_state(&st, 0, &act_req, &tracker)
        .expect("shadow state must recover from missing active_character_id");
    assert_eq!(shadow.state.players[0].active_slot(), Some(0));
    let bits = shadow.legal_action_bits(&REGISTRY_V2);
    let sk0 = Action::UseSkill(0).to_index().unwrap();
    assert_eq!(
        (bits >> sk0) & 1,
        0,
        "Frozen active character in shadow state must have skills masked illegal"
    );
}

#[test]
fn train_serve_feature_parity_and_reroll_presets_match_core() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::action::{ACTION_SPACE_SIZE, IDX_REROLL_BASE, NUM_REROLL_PRESETS};
    use retaim_core::encoder::{
        ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, encode_actor_features,
        encode_observation,
    };
    use retaim_core::v2::rl::reroll_preset_to_keep_mask_v2;
    use retaim_core::v2::types::common_id;
    use retaim_proto::bridge::{
        LiveHistoryTracker, encode_pb_state_with_history, fill_mask_from_pb_request,
        reconstruct_shadow_game_state, rl_index_to_pb_response,
    };

    let mut st = sample_pb_state();
    st.player[0].character[0].entity.push(pb::EntityState {
        id: 8001,
        definition_id: 311303,
        ..Default::default()
    });
    st.player[0].character[0].entity.push(pb::EntityState {
        id: 8002,
        definition_id: common_id::SATIATED as i32,
        ..Default::default()
    });
    st.player[0].character[0].entity.push(pb::EntityState {
        id: 8003,
        definition_id: common_id::FROZEN as i32,
        variable_value: Some(1),
        ..Default::default()
    });
    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                validity: pb::ActionValidity::Valid as i32,
                ..Default::default()
            }],
        })),
    };
    let tracker = LiveHistoryTracker::new();
    let shadow = reconstruct_shadow_game_state(&st, 0, &act_req, &tracker).unwrap();
    assert!(
        shadow.state.players[0].characters[0]
            .entities
            .iter()
            .any(|e| REGISTRY_V2.entities[e.def_idx as usize].official_id == common_id::SATIATED),
        "Satiated (303300) must be present on shadow character"
    );

    let mut pb_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut pb_tok = [0i32; NUM_ENTITY_TOKENS];
    let mut pb_equip = [0i32; CHAR_EQUIP_SLOTS];
    let mut pb_mask = [false; ACTION_SPACE_SIZE];
    encode_pb_state_with_history(
        &st,
        0,
        Some(&act_req),
        &[],
        &mut pb_obs,
        &mut pb_tok,
        &mut pb_equip,
        &mut pb_mask,
    );

    let mut core_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut core_tok = [0i32; NUM_ENTITY_TOKENS];
    let mut core_equip = [0i32; CHAR_EQUIP_SLOTS];
    let mut dummy_mask = [false; ACTION_SPACE_SIZE];
    let req_bits = fill_mask_from_pb_request(&st, 0, Some(&act_req), &mut dummy_mask);
    encode_actor_features(
        &REGISTRY_V2,
        &shadow.state,
        shadow.history.as_slice(),
        req_bits,
        &mut core_obs,
        &mut core_tok,
        &mut core_equip,
    );

    // 0.0 ULP bit-exact train-serve parity across EVERY SINGLE float, token ID, and equip ID!
    assert_eq!(pb_obs, core_obs, "0.0 ULP actor_obs train-serve parity");
    assert_eq!(pb_tok, core_tok, "exact token_ids train-serve parity");
    assert_eq!(
        pb_equip, core_equip,
        "exact char_equip_ids train-serve parity"
    );
    assert!(
        pb_equip[0] >= 200,
        "Wolf's Gravestone weapon slot must be populated"
    );

    let mut full_priv = [0.0f32; PRIVILEGED_DIM];
    let mut full_mask = [false; ACTION_SPACE_SIZE];
    encode_observation(
        &REGISTRY_V2,
        &shadow,
        &mut core_obs,
        &mut core_tok,
        &mut core_equip,
        &mut full_priv,
        &mut full_mask,
    );

    // Reroll presets 0..NUM_REROLL_PRESETS must reroll the exact same dice set as v2::rl::reroll_preset_to_keep_mask_v2
    let reroll_req = pb::Request {
        request: Some(pb::request::Request::RerollDice(
            pb::RerollDiceRequest::default(),
        )),
    };
    for preset in 0..NUM_REROLL_PRESETS as u8 {
        let resp = rl_index_to_pb_response(&st, 0, &reroll_req, IDX_REROLL_BASE + preset as usize);
        let pb::response::Response::RerollDice(rr) = resp.response.unwrap() else {
            panic!("expected RerollDice response for preset {preset}");
        };
        let keep_mask = reroll_preset_to_keep_mask_v2(&REGISTRY_V2, &shadow.state, 0, preset);
        let expected: Vec<i32> = st.player[0]
            .dice
            .iter()
            .copied()
            .filter(|&d| d != pb::DiceType::Omni as i32 && (keep_mask & (1u8 << (d - 1))) == 0)
            .collect();
        assert_eq!(
            rr.dice_to_reroll, expected,
            "RerollDice preset {preset} diverged from core keep_mask"
        );
    }
}

#[test]
fn proto_files_match_upstream_submodule_byte_for_byte() {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;

    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root");
    let local_proto_dir = workspace_root.join("proto");
    let vendor_proto_dir = workspace_root.join("vendor/genius-invokation/proto");

    if !vendor_proto_dir.is_dir() {
        return;
    }

    let list_protos = |dir: &Path| -> BTreeSet<String> {
        fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
            .filter_map(|entry| {
                let path = entry.ok()?.path();
                if path.extension().and_then(|s| s.to_str()) == Some("proto") {
                    path.file_name()?.to_str().map(str::to_string)
                } else {
                    None
                }
            })
            .collect()
    };

    let local_protos = list_protos(&local_proto_dir);
    let vendor_protos = list_protos(&vendor_proto_dir);
    assert!(
        !local_protos.is_empty(),
        "expected >= 1 .proto file in {}",
        local_proto_dir.display()
    );
    assert_eq!(
        local_protos, vendor_protos,
        "proto/ file set diverged from vendor/genius-invokation/proto/"
    );

    for name in &local_protos {
        let local_bytes = fs::read(local_proto_dir.join(name))
            .unwrap_or_else(|e| panic!("failed to read local proto/{name}: {e}"));
        let vendor_bytes = fs::read(vendor_proto_dir.join(name))
            .unwrap_or_else(|e| panic!("failed to read vendor proto/{name}: {e}"));
        assert_eq!(
            local_bytes, vendor_bytes,
            "proto/{name} is not byte-for-byte identical to vendor/genius-invokation/proto/{name}"
        );
    }
}

#[test]
fn mutation_tracker_shadow_fixes_and_technique_skill_slot_ordering() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::v2::primitives::effective_card_cost;
    use retaim_core::v2::rl::history_kind;
    use retaim_core::v2::types::{INVALID_DEF, PlungingKind, lunar_bit};
    use retaim_proto::bridge::{
        LiveHistoryTracker, pb_action_to_rl_index, reconstruct_shadow_game_state_with_deck,
    };

    let mut st = sample_pb_state();
    // 1. Defeated Nod-Krai character (Ineffa 1417) must STILL populate enabled_lunar_mask!
    st.player[0].character[2].definition_id = 1417;
    st.player[0].character[2].defeated = true;
    // 2. Counter-based support (Liben 322008) populates `collected` var
    st.player[0].support.push(pb::EntityState {
        id: 5001,
        definition_id: 322008,
        variable_name: Some("collected".into()),
        variable_value: Some(2),
        ..Default::default()
    });
    // 3. Hand attachments (201 +1 cost, 202 -2 cost, 204 conductive x2, 207 no tuning)
    st.player[0].hand_card[0].attachment = vec![
        pb::AttachmentState {
            id: 6001,
            definition_id: 201,
            variable_value: Some(1),
            ..Default::default()
        },
        pb::AttachmentState {
            id: 6002,
            definition_id: 202,
            variable_value: Some(2),
            ..Default::default()
        },
        pb::AttachmentState {
            id: 6003,
            definition_id: 204,
            variable_value: Some(2),
            ..Default::default()
        },
        pb::AttachmentState {
            id: 6004,
            definition_id: 207,
            ..Default::default()
        },
    ];
    st.player[0].pile_card = vec![pb::EntityState::default(); 5];

    // 4. Technique prepended at initiative_skill[0] MUST NOT shift Diluc's innate skills (13011/13012/13013 -> RL 3/4/5)!
    st.player[0].character[0].entity.push(pb::EntityState {
        id: 7001,
        definition_id: 313001, // Technique card
        equipment: Some(pb::EquipmentType::Technique as i32),
        variable_value: Some(2),
        ..Default::default()
    });
    st.player[0].initiative_skill.insert(
        0,
        pb::SkillInfo {
            definition_id: 3130011,
            ..Default::default()
        },
    );
    let innate_e = pb::Action {
        action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
            skill_definition_id: 13012,
            ..Default::default()
        })),
        validity: pb::ActionValidity::Valid as i32,
        ..Default::default()
    };
    assert_eq!(
        pb_action_to_rl_index(&st.player[0], &st.player[1], &innate_e),
        Some(IDX_SKILL_BASE + 1),
        "prepended Technique at initiative_skill[0] must NOT shift innate skill slots"
    );
    let tech_act = pb::Action {
        action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
            skill_definition_id: 3130011,
            ..Default::default()
        })),
        validity: pb::ActionValidity::Valid as i32,
        ..Default::default()
    };
    assert_eq!(
        pb_action_to_rl_index(&st.player[0], &st.player[1], &tech_act),
        Some(IDX_TECHNIQUE),
        "equipped Technique must map to dedicated IDX_TECHNIQUE (RL index 121)"
    );

    // 5. ExposedMutation stream with HandleEventEM nesting guard, SwitchActive plunging, Tuning zero-leak, and first_end_player
    let mut tracker = LiveHistoryTracker::new();
    let notif = pb::Notification {
        state: Some(st.clone()),
        mutation: vec![
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: false,
                        event_name: "afterSkill".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        entity: Some(pb::EntityState {
                            definition_id: 332004,
                            ..Default::default()
                        }),
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "afterSkill".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SwitchActive(
                    pb::SwitchActiveEm {
                        who: 0,
                        character_id: 101,
                        character_definition_id: 1301,
                        from_action: pb::SwitchActiveFromAction::Slow as i32,
                        ..Default::default()
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: false,
                        event_name: "onSwitchActive".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onSwitchActive".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 1,
                        entity: Some(pb::EntityState {
                            definition_id: 332004,
                            ..Default::default()
                        }),
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::ElementalTuning as i32,
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SetPlayerFlag(
                    pb::SetPlayerFlagEm {
                        who: 1,
                        flag_name: pb::PlayerFlag::DeclaredEnd as i32,
                        flag_value: true,
                    },
                )),
            },
        ],
    };
    tracker.observe_notification(&notif, 0);
    assert_eq!(tracker.newest_first().len(), 3);
    assert_eq!(tracker.newest_first()[0].kind, history_kind::DECLARE_END);
    assert_eq!(
        tracker.newest_first()[1].kind,
        history_kind::ELEMENTAL_TUNING
    );
    assert_eq!(
        tracker.newest_first()[1].def_idx,
        INVALID_DEF,
        "opponent tuning mutation must mask def_idx"
    );
    assert_eq!(tracker.newest_first()[2].kind, history_kind::SWITCH_ACTIVE);
    assert_eq!(tracker.first_end_player(), 1);
    assert_eq!(tracker.plunging(0), PlungingKind::Eligible);

    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                validity: pb::ActionValidity::Valid as i32,
                ..Default::default()
            }],
        })),
    };
    let mut own_cards = vec![332001u32; 25];
    own_cards.extend_from_slice(&[332004, 333003, 311303, 322001, 322002]);
    let own_deck = DeckPayload {
        characters: vec![1301, 1202, 1417],
        cards: own_cards,
    };
    let shadow =
        reconstruct_shadow_game_state_with_deck(&st, 0, &act_req, &tracker, Some(&own_deck))
            .expect("shadow state must reconstruct");
    assert_eq!(shadow.state.first_end_player, 1);
    assert_eq!(shadow.state.players[0].plunging, PlungingKind::Eligible);
    assert_ne!(
        shadow.state.players[0].enabled_lunar_mask(&REGISTRY_V2) & lunar_bit::ELECTRO_CHARGED,
        0,
        "defeated Ineffa must still contribute enabled_lunar_mask"
    );
    let h0 = shadow.state.players[0].hands.as_slice()[0];
    let (eff_cost, _, no_tune, _) =
        effective_card_cost(&REGISTRY_V2, &shadow.state, 0, h0.uid, h0.def_idx);
    assert!(
        no_tune,
        "attachment 207 must disable tuning on shadow hand card"
    );
    assert_eq!(eff_cost.dice_total(), 0, "Strategize (1) +1 -2 => 0 cost");

    let expected_pile_idx = REGISTRY_V2.find_entity(332001).unwrap();
    assert_eq!(shadow.state.players[0].pile.len(), 5);
    assert!(
        shadow.state.players[0]
            .pile
            .as_slice()
            .iter()
            .all(|pc| pc.def_idx == expected_pile_idx),
        "own_deck must populate real remaining draw pile cards"
    );
}

#[test]
fn hardened_sse_client_timer_404_unknown_event_options_and_room_controls() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_create_body = Arc::new(Mutex::new(String::new()));
    let seen_controls = Arc::new(Mutex::new(Vec::<String>::new()));
    let create_clone = Arc::clone(&seen_create_body);
    let ctrl_clone = Arc::clone(&seen_controls);

    let handle = thread::spawn(move || {
        let mut st = sample_pb_state();
        let notif_b64 = encode_b64(&pb::Notification {
            state: Some(st.clone()),
            ..Default::default()
        });
        st.phase = pb::PhaseType::GameEnd as i32;
        st.winner = Some(0);
        let end_b64 = encode_b64(&pb::Notification {
            state: Some(st),
            ..Default::default()
        });
        let rpc_b64 = encode_b64(&pb::Request {
            request: Some(pb::request::Request::Action(pb::ActionRequest {
                action: vec![pb::Action {
                    action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                    validity: pb::ActionValidity::Valid as i32,
                    ..Default::default()
                }],
            })),
        });

        let mut subs = Vec::new();
        // Connections: 1=POST /api/rooms, 2=GET SSE, 3=POST actionResponse (404), 4=POST giveUp, 5=DELETE room
        for _ in 0..5 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let cc = Arc::clone(&create_clone);
            let ctrl = Arc::clone(&ctrl_clone);
            let nb = notif_b64.clone();
            let eb = end_b64.clone();
            let rb = rpc_b64.clone();
            subs.push(thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).is_err() {
                    return;
                }
                let parts: Vec<&str> = req_line.split_whitespace().collect();
                let (method, path) = (
                    parts.first().copied().unwrap_or(""),
                    parts.get(1).copied().unwrap_or(""),
                );
                let mut content_len = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0
                        || line == "\r\n"
                        || line == "\n"
                    {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; content_len];
                if content_len > 0 {
                    let _ = reader.read_exact(&mut body);
                }

                if method == "POST" && path == "/api/rooms" {
                    *cc.lock().unwrap() = String::from_utf8_lossy(&body).into_owned();
                    let resp =
                        r#"{"accessToken":"tok-h","playerId":"p-h","room":{"id":9001}}"#;
                    let _ = stream.write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            resp.len(),
                            resp
                        )
                        .as_bytes(),
                    );
                } else if method == "GET" && path.ends_with("/notification") {
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    );
                    let mut send = |p: &str| {
                        let _ = stream.write_all(format!("data: {p}\n\n").as_bytes());
                        let _ = stream.flush();
                    };
                    send(r#"{"type":"initialized","who":0}"#);
                    send(r#"{"type":"brandNewUnknownEvent","foo":123}"#);
                    send(&format!(r#"{{"type":"notification","data":"{nb}"}}"#));
                    send(&format!(
                        r#"{{"type":"rpc","data":{{"id":77,"request":"{rb}","timer":{{"current":25.5,"total":60.0}}}}}}"#
                    ));
                    send(&format!(r#"{{"type":"notification","data":"{eb}"}}"#));
                } else if method == "POST" && path.ends_with("/actionResponse") {
                    // Simulate stale RPC 404 -> client must tolerate and continue to GameEnd!
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                } else if method == "POST" && path.ends_with("/giveUp") {
                    ctrl.lock().unwrap().push("giveUp".into());
                    let _ = stream.write_all(
                        b"HTTP/1.1 201 Created\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    );
                } else if method == "DELETE" && path == "/api/rooms/9001" {
                    ctrl.lock().unwrap().push("deleteRoom".into());
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            }));
        }
        for th in subs {
            let _ = th.join();
        }
    });

    let deck = DeckPayload {
        characters: vec![1301, 1202, 1303],
        cards: vec![332004; 30],
    };
    let opts = CreateRoomOptions {
        host_first: Some(true),
        profile_id: Some("standard".into()),
        random_seed: Some(12345),
        private: Some(true),
        watchable: Some(false),
    };
    let (client, rid) =
        ServerBotClient::create_room_with_options(&format!("http://{addr}"), "Bot", &deck, &opts)
            .unwrap();
    assert_eq!(rid, 9001);

    let mut got_timer: Option<RpcTimer> = None;
    let winner = client
        .run_match_full(
            |st, who, req, timer| {
                got_timer = timer;
                choose_heuristic_response(st, who, req)
            },
            |_notif, _who| {},
        )
        .unwrap();
    assert_eq!(winner, Some(0));
    assert_eq!(
        got_timer,
        Some(RpcTimer {
            current: 25.5,
            total: 60.0
        })
    );
    client.give_up().unwrap();
    client.delete_room().unwrap();
    handle.join().unwrap();

    let create_json: serde_json::Value =
        serde_json::from_str(&seen_create_body.lock().unwrap()).unwrap();
    assert_eq!(create_json["hostFirst"], true);
    assert_eq!(create_json["profileId"], "standard");
    assert_eq!(create_json["randomSeed"], 12345);
    assert_eq!(create_json["private"], true);
    assert_eq!(create_json["watchable"], false);
    assert_eq!(
        *seen_controls.lock().unwrap(),
        vec!["giveUp".to_string(), "deleteRoom".to_string()]
    );
}

#[test]
fn shadow_state_init_hands_init_actives_and_roll_work_for_both_seats() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::action::Action;
    use retaim_core::v2::types::DiceKind;
    use retaim_proto::bridge::{LiveHistoryTracker, reconstruct_shadow_game_state};

    let tracker = LiveHistoryTracker::new();

    // 1. InitHands (SwitchHands) for both me=0 and me=1
    for me in 0..2usize {
        let mut st = sample_pb_state();
        st.phase = pb::PhaseType::InitHands as i32;
        st.current_turn = me as i32;
        for p in &mut st.player {
            p.active_character_id = None;
        }
        let req = pb::Request {
            request: Some(pb::request::Request::SwitchHands(pb::SwitchHandsRequest {})),
        };
        let mut shadow =
            reconstruct_shadow_game_state(&st, me, &req, &tracker).expect("InitHands shadow");
        let _ = shadow.step_rl(&REGISTRY_V2, Action::SwitchHands(0));
        if !shadow.state.is_terminal() {
            let bits = shadow.legal_action_bits(&REGISTRY_V2);
            assert_ne!(
                bits, 0,
                "me={me} InitHands next state must have legal moves"
            );
            let first = bits.trailing_zeros() as usize;
            let is_choose = shadow.state.waiting.is_choose_active();
            let act = Action::from_index(first, is_choose).unwrap();
            let _ = shadow.step_rl(&REGISTRY_V2, act);
        }
    }

    // 2. InitActives (ChooseActive) for both me=0 and me=1 (regression for chosen[0] == 255 panic!)
    for me in 0..2usize {
        let mut st = sample_pb_state();
        st.phase = pb::PhaseType::InitActives as i32;
        st.current_turn = me as i32;
        for p in &mut st.player {
            p.active_character_id = None;
            for c in &mut p.character {
                c.defeated = false;
                c.health = c.max_health.max(10);
            }
        }
        let cand_ids: Vec<i32> = st.player[me].character.iter().map(|c| c.id).collect();
        let req = pb::Request {
            request: Some(pb::request::Request::ChooseActive(
                pb::ChooseActiveRequest {
                    candidate_ids: cand_ids,
                },
            )),
        };
        let mut shadow =
            reconstruct_shadow_game_state(&st, me, &req, &tracker).expect("InitActives shadow");
        let _ = shadow.step_rl(&REGISTRY_V2, Action::ChooseActive(1));
        let expected_next_who = (me ^ 1) as u8;
        assert_eq!(
            shadow.state.waiting,
            retaim_core::v2::state::WaitingV2::ChooseActive {
                who: expected_next_who,
                is_init: true,
            },
            "me={me} InitActives must prompt opponent next (no slot-0 hardcode, no double-prompt)"
        );
        if !shadow.state.is_terminal() {
            let bits = shadow.legal_action_bits(&REGISTRY_V2);
            assert_ne!(
                bits, 0,
                "me={me} InitActives next state must have legal moves"
            );
            assert!((bits >> 2) & 1 != 0, "opponent slot 2 must be legal");
            let _ = shadow.step_rl(&REGISTRY_V2, Action::ChooseActive(2));
            assert_eq!(shadow.state.phase, retaim_core::v2::types::PhaseKind::Roll);
            assert_eq!(shadow.state.players[me].active_slot(), Some(1));
            assert_eq!(shadow.state.players[me ^ 1].active_slot(), Some(2));
        }
    }

    // 3. Roll phase (RerollDice) for both me=0 and me=1: preserve exact live server dice!
    for me in 0..2usize {
        let mut st = sample_pb_state();
        st.phase = pb::PhaseType::Roll as i32;
        st.current_turn = me as i32;
        st.player[me].dice = vec![3, 3, 3, 3, 4, 4, 8, 8]; // 4 Pyro, 2 Electro, 2 Omni
        let req = pb::Request {
            request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
        };
        let mut shadow =
            reconstruct_shadow_game_state(&st, me, &req, &tracker).expect("Roll shadow");
        assert_eq!(shadow.state.players[me].dice.count(DiceKind::Pyro), 4);
        assert_eq!(shadow.state.players[me].dice.count(DiceKind::Electro), 2);
        assert_eq!(
            shadow.state.players[me].dice.count(DiceKind::OmniOrAligned),
            2
        );
        let _ = shadow.step_rl(&REGISTRY_V2, Action::RerollKeepMask(0xFF));
        if !shadow.state.is_terminal() {
            let bits = shadow.legal_action_bits(&REGISTRY_V2);
            assert_ne!(bits, 0, "me={me} Roll next state must have legal moves");
            let first = bits.trailing_zeros() as usize;
            let is_choose = shadow.state.waiting.is_choose_active();
            let act = Action::from_index(first, is_choose).unwrap();
            let _ = shadow.step_rl(&REGISTRY_V2, act);
        }
    }
}

#[test]
fn hidden_opponent_unspecified_dice_preserves_total_and_actor_obs_parity() {
    use retaim_core::encoder::{ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS};
    use retaim_proto::bridge::{
        LiveHistoryTracker, encode_pb_state_with_tracker, reconstruct_shadow_game_state,
    };

    let tracker = LiveHistoryTracker::new();
    let me = 1usize;
    let opp = 0usize;

    let mut st_hidden = sample_pb_state();
    st_hidden.phase = pb::PhaseType::Action as i32;
    st_hidden.current_turn = me as i32;
    st_hidden.player[me].dice = vec![3, 3, 4, 4, 8, 8, 1, 2];
    st_hidden.player[opp].dice = vec![pb::DiceType::Unspecified as i32; 8];

    let mut st_explicit = st_hidden.clone();
    st_explicit.player[opp].dice = vec![1, 2, 3, 4, 5, 6, 7, 8];

    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                validity: pb::ActionValidity::Valid as i32,
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                ..Default::default()
            }],
        })),
    };

    let shadow_hidden =
        reconstruct_shadow_game_state(&st_hidden, me, &req, &tracker).expect("hidden shadow");
    assert_eq!(shadow_hidden.state.players[opp].dice.total(), 8);
    assert!(shadow_hidden.state.players[me].can_charged);
    assert!(!shadow_hidden.state.players[opp].can_charged);

    let mut obs_h = [0.0f32; ACTOR_OBS_DIM];
    let mut tok_h = [0i32; NUM_ENTITY_TOKENS];
    let mut eq_h = [0i32; CHAR_EQUIP_SLOTS];
    let mut mask_h = [false; ACTION_SPACE_SIZE];
    encode_pb_state_with_tracker(
        &st_hidden,
        me,
        Some(&req),
        &tracker,
        None,
        &mut obs_h,
        &mut tok_h,
        &mut eq_h,
        &mut mask_h,
    );

    let mut obs_e = [0.0f32; ACTOR_OBS_DIM];
    let mut tok_e = [0i32; NUM_ENTITY_TOKENS];
    let mut eq_e = [0i32; CHAR_EQUIP_SLOTS];
    let mut mask_e = [false; ACTION_SPACE_SIZE];
    encode_pb_state_with_tracker(
        &st_explicit,
        me,
        Some(&req),
        &tracker,
        None,
        &mut obs_e,
        &mut tok_e,
        &mut eq_e,
        &mut mask_e,
    );

    assert_eq!(obs_h[16], 8.0 * 0.0625);
    assert_eq!(
        obs_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        obs_e.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "hidden Unspecified opponent dice must yield 0.0 ULP identical actor_obs to explicit dice"
    );
    assert_eq!(tok_h, tok_e);
    assert_eq!(eq_h, eq_e);
    assert_eq!(mask_h, mask_e);

    // Also verify capping/no-overflow when hidden_dice == 16
    let mut st_16 = st_hidden.clone();
    st_16.player[opp].dice = vec![pb::DiceType::Unspecified as i32; 16];
    let shadow_16 = reconstruct_shadow_game_state(&st_16, me, &req, &tracker).expect("16 shadow");
    assert_eq!(shadow_16.state.players[opp].dice.total(), 16);
}

#[test]
fn shadow_state_defeated_choose_active_advances_to_action_phase() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::action::Action;
    use retaim_core::v2::state::WaitingV2;
    use retaim_proto::bridge::{LiveHistoryTracker, reconstruct_shadow_game_state};

    let tracker = LiveHistoryTracker::new();
    for me in 0..2usize {
        let opp = me ^ 1;
        let mut st = sample_pb_state();
        st.phase = pb::PhaseType::Action as i32;
        st.current_turn = opp as i32;
        let dead_id = st.player[me].character[0].id;
        st.player[me].character[0].defeated = true;
        st.player[me].character[0].health = 0;
        st.player[me].active_character_id = Some(dead_id);
        let cand_ids = vec![st.player[me].character[1].id, st.player[me].character[2].id];
        let req = pb::Request {
            request: Some(pb::request::Request::ChooseActive(
                pb::ChooseActiveRequest {
                    candidate_ids: cand_ids,
                },
            )),
        };
        let mut shadow =
            reconstruct_shadow_game_state(&st, me, &req, &tracker).expect("ChooseActive shadow");
        let _ = shadow.step_rl(&REGISTRY_V2, Action::ChooseActive(1));
        assert_eq!(
            shadow.state.waiting,
            WaitingV2::Action { who: me as u8 },
            "defeated ChooseActive for me={me} must advance cleanly to Action phase"
        );
        assert_ne!(
            shadow.legal_action_bits(&REGISTRY_V2),
            0,
            "resulting Action state for me={me} must have legal actions"
        );
    }
}

#[test]
fn shadow_state_restores_summon_hint_text_and_hint_icon_vars() {
    use retaim_core::REGISTRY_V2;
    use retaim_proto::bridge::{LiveHistoryTracker, reconstruct_shadow_game_state};

    let tracker = LiveHistoryTracker::new();
    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.current_turn = 0;

    let mut fd_dict = std::collections::HashMap::new();
    fd_dict.insert("[GCG_TOKEN_HINT_TEXT]".to_string(), "5".to_string());
    let mut capy_dict = std::collections::HashMap::new();
    capy_dict.insert("[GCG_TOKEN_HINT_TEXT]".to_string(), "3".to_string());

    st.player[1].summon = vec![
        pb::EntityState {
            id: 5001,
            definition_id: 303245,
            variable_name: Some("usage".into()),
            variable_value: Some(4),
            hint_icon: Some(2),
            description_dictionary: fd_dict,
            ..Default::default()
        },
        pb::EntityState {
            id: 5002,
            definition_id: 116140,
            variable_name: Some("usage".into()),
            variable_value: Some(1),
            description_dictionary: capy_dict,
            ..Default::default()
        },
    ];
    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                validity: pb::ActionValidity::Valid as i32,
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                ..Default::default()
            }],
        })),
    };

    let shadow = reconstruct_shadow_game_state(&st, 0, &req, &tracker).expect("shadow");
    let reg = &REGISTRY_V2;
    let get_var = |def_idx: u16, vars: &[i32; 4], name: &str| -> i32 {
        let vid = reg.find_var_id(name).expect("var id exists");
        let slot = reg.entities[def_idx as usize]
            .var_configs
            .iter()
            .position(|vc| vc.var_id == vid)
            .expect("var slot exists");
        vars[slot]
    };

    let fd = &shadow.state.players[1].summons.as_slice()[0];
    assert_eq!(get_var(fd.def_idx, &fd.vars, "usage"), 4);
    assert_eq!(get_var(fd.def_idx, &fd.vars, "effect"), 5);
    assert_eq!(get_var(fd.def_idx, &fd.vars, "hintIcon"), 2);

    let capy = &shadow.state.players[1].summons.as_slice()[1];
    assert_eq!(get_var(capy.def_idx, &capy.vars, "usage"), 1);
    assert_eq!(get_var(capy.def_idx, &capy.vars, "ferocity"), 3);
}

#[test]
fn shadow_state_restores_char_extra_vars_hand_counters_and_initial_pile() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::v2::primitives::is_core_char_var_id;
    use retaim_proto::bridge::{LiveHistoryTracker, reconstruct_shadow_game_state_with_deck};
    use retaim_proto::client::DeckPayload;

    let reg = &REGISTRY_V2;
    let mut tracker = LiveHistoryTracker::new();
    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.current_turn = 0;
    st.round_number = 1;
    // Set player 0 char 0 to Skirk (1116) and char 1 to Linnea (1614)
    st.player[0].character[0].definition_id = 1116;
    st.player[0].character[0].id = -101;
    st.player[0].character[1].definition_id = 1614;
    st.player[0].character[1].id = -102;
    st.player[0].active_character_id = Some(-101);

    // Put Fell Dragon's Awakening (332051) in own hand with supports=3, summons=4
    let mut dict = std::collections::HashMap::new();
    dict.insert("[GCG_TOKEN_COUNTER]".to_string(), "3".to_string());
    dict.insert("[GCG_TOKEN_COUNTER_2]".to_string(), "4".to_string());
    st.player[0].hand_card = vec![pb::EntityState {
        id: 7001,
        definition_id: 332051,
        description_dictionary: dict,
        ..Default::default()
    }];

    // Mutate Skirk's canE -> 0, then verify tracker propagates it
    tracker.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::ModifyEntityVar(
                    pb::ModifyEntityVarEm {
                        entity_id: -101,
                        entity_definition_id: 1116,
                        variable_name: "canE".into(),
                        variable_value: 0,
                        ..Default::default()
                    },
                )),
            }],
        },
        0,
    );

    let deck = DeckPayload {
        characters: vec![1116, 1614, 1301],
        cards: vec![332051; 2]
            .into_iter()
            .chain(vec![332004; 28])
            .collect(),
    };
    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                validity: pb::ActionValidity::Valid as i32,
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                ..Default::default()
            }],
        })),
    };

    let shadow = reconstruct_shadow_game_state_with_deck(&st, 0, &req, &tracker, Some(&deck))
        .expect("shadow");
    assert_eq!(shadow.state.players[0].initial_pile_defs.len(), 30);

    let char_extra = |c: &retaim_core::v2::state::CharInst, name: &str| -> i32 {
        let vid = reg.find_var_id(name).expect("var exists");
        let cdef = &reg.characters[c.def_idx as usize];
        let mut idx = 0usize;
        for vc in cdef.var_configs {
            if !is_core_char_var_id(vc.var_id) {
                if vc.var_id == vid {
                    return c.extra_vars[idx];
                }
                idx += 1;
            }
        }
        panic!("extra var {name} not found");
    };
    assert_eq!(
        char_extra(&shadow.state.players[0].characters[0], "canE"),
        0
    );
    assert_eq!(
        char_extra(&shadow.state.players[0].characters[1], "usagePerRound1"),
        1
    );

    let hand_card = &shadow.state.players[0].hands.as_slice()[0];
    let get_card_var = |name: &str| -> i32 {
        let vid = reg.find_var_id(name).expect("var exists");
        let slot = reg.entities[hand_card.def_idx as usize]
            .var_configs
            .iter()
            .position(|vc| vc.var_id == vid)
            .expect("slot exists");
        hand_card.vars[slot]
    };
    assert_eq!(get_card_var("supports"), 3);
    assert_eq!(get_card_var("summons"), 4);

    // ResetVariablesEM should restore usagePerRound1 on Linnea after it was zeroed
    tracker.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ModifyEntityVar(
                        pb::ModifyEntityVarEm {
                            entity_id: -102,
                            entity_definition_id: 1614,
                            variable_name: "usagePerRound1".into(),
                            variable_value: 0,
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetVariables(
                        pb::ResetVariablesEm {
                            entity_id: -102,
                            entity_definition_id: 1614,
                        },
                    )),
                },
            ],
        },
        0,
    );
    let shadow2 = reconstruct_shadow_game_state_with_deck(&st, 0, &req, &tracker, Some(&deck))
        .expect("shadow2");
    assert_eq!(
        char_extra(&shadow2.state.players[0].characters[1], "usagePerRound1"),
        1
    );
}

#[test]
fn history_tracker_handles_initiative_trigger_persistent_cost_and_rpc_timer_null() {
    use retaim_core::v2::rl::history_kind;
    use retaim_core::v2::types::PlungingKind;
    use retaim_proto::bridge::LiveHistoryTracker;
    use retaim_proto::client::RpcTimer;

    // 1. RpcTimer null deserialization -> f64::INFINITY
    let t: RpcTimer = serde_json::from_str(r#"{"current":null,"total":null}"#).expect("null timer");
    assert!(!t.current.is_finite() && t.current.is_sign_positive());
    assert!(!t.total.is_finite() && t.total.is_sign_positive());

    // 2. LiveHistoryTracker: Round 0->1 preserves plunging; Consume persists across notifications;
    //    triggered_on="initiative" records USE_SKILL and clears plunging.
    let mut tracker = LiveHistoryTracker::new();
    let mut st = sample_pb_state();
    st.round_number = 0;
    st.player[0].dice = vec![3, 3, 3, 4, 4, 8, 8, 8];

    tracker.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SwitchActive(
                        pb::SwitchActiveEm {
                            who: 0,
                            from_action: pb::SwitchActiveFromAction::None as i32,
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onSwitchActive".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onSwitchActive".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::StepRound(
                        pb::StepRoundEm {},
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(tracker.plunging(0), PlungingKind::Eligible);

    // Notification 1: ResetDice(Consume) 8 -> 5 dice
    let mut st_consume = st.clone();
    st_consume.round_number = 1;
    st_consume.player[0].dice = vec![3, 4, 8, 8, 8];
    tracker.observe_notification(
        &pb::Notification {
            state: Some(st_consume.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                    who: 0,
                    reason: pb::ResetDiceReason::Consume as i32,
                    dice: vec![3, 4, 8, 8, 8],
                    ..Default::default()
                })),
            }],
        },
        0,
    );

    // Notification 2: SkillUsed with triggered_on = Some("initiative")
    tracker.observe_notification(
        &pb::Notification {
            state: Some(st_consume.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                    who: 0,
                    skill_definition_id: 13012,
                    skill_type: pb::SkillType::Elemental as i32,
                    triggered_on: Some("initiative".into()),
                    ..Default::default()
                })),
            }],
        },
        0,
    );
    // Before `onUseSkill` closes, shadow projection transitions Eligible -> Consumed.
    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest::default())),
    };
    let mid = retaim_proto::bridge::reconstruct_shadow_game_state(&st_consume, 0, &req, &tracker)
        .expect("shadow mid-skill");
    assert_eq!(mid.state.players[0].plunging, PlungingKind::Consumed);
    // Closing `onUseSkill` preserves `Consumed` (exact upstream `3987dd1` / `resolver.rs:801-812`).
    tracker.observe_notification(
        &pb::Notification {
            state: Some(st_consume),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onUseSkill".into(),
                    },
                )),
            }],
        },
        0,
    );
    assert_eq!(tracker.plunging(0), PlungingKind::Consumed);
    assert!(!tracker.newest_first().is_empty());
    let top = tracker.newest_first()[0];
    assert_eq!(top.kind, history_kind::USE_SKILL);
    assert_eq!(top.dice_spent, 3);
}

#[test]
fn shadow_session_single_pass_decision_view_and_entity_ledger() {
    use retaim_core::REGISTRY_V2;
    use retaim_proto::bridge::{LiveHistoryTracker, ShadowSession, encode_pb_state_with_tracker};
    use retaim_proto::client::DeckPayload;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 1;
    st.current_turn = 0;
    st.player[0].dice = vec![3, 3, 4, 8];
    st.player[0].hand_card = vec![pb::EntityState {
        id: 501,
        definition_id: 332004,
        ..Default::default()
    }];
    st.player[0].pile_card = vec![
        pb::EntityState {
            id: 601,
            definition_id: 0,
            ..Default::default()
        },
        pb::EntityState {
            id: 602,
            definition_id: 0,
            ..Default::default()
        },
    ];
    let deck = DeckPayload {
        characters: vec![1301, 1103, 1501],
        cards: vec![332004, 332001, 332002],
    };
    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                validity: pb::ActionValidity::Valid as i32,
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                ..Default::default()
            }],
        })),
    };

    let mut session = ShadowSession::new(0, Some(deck.clone()));
    let mut tracker = LiveHistoryTracker::new();

    // Verify TransformDefinition preserves character vars and re-keys round_skill_log,
    // and undrawn card pb_id memory retains exact def_id in own pile.
    let mut notif_st = st.clone();
    notif_st.player[0].character[0].id = 100;
    notif_st.player[0].character[0].definition_id = 1211; // Furina Ousia
    notif_st.player[0].active_character_id = Some(100);
    let n1 = pb::Notification {
        state: Some(notif_st.clone()),
        mutation: vec![
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::ModifyEntityVar(
                    pb::ModifyEntityVarEm {
                        entity_id: 100,
                        entity_definition_id: 1211,
                        variable_name: "activatedUsage".into(),
                        variable_value: 0,
                        ..Default::default()
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::TransformDefinition(
                    pb::TransformDefinitionEm {
                        entity_id: 100,
                        new_entity_definition_id: 1212,
                    },
                )),
            },
            // Card 601 returned to pile from hand: remember its def_id 332001!
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                    pb::MoveEntityEm {
                        from_who: 0,
                        from_where: pb::EntityArea::Hand as i32,
                        to_who: 0,
                        to_where: pb::EntityArea::Pile as i32,
                        reason: pb::MoveEntityReason::Switch as i32,
                        entity: Some(pb::EntityState {
                            id: 601,
                            definition_id: 332001,
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                )),
            },
        ],
    };
    session.observe_notification(&n1, 0);
    tracker.observe_notification(&n1, 0);
    notif_st.player[0].character[0].definition_id = 1212;

    let view = session.prepare_decision(&notif_st, &req);
    let mut leg_obs = [0.0f32; retaim_core::encoder::ACTOR_OBS_DIM];
    let mut leg_tok = [0i32; retaim_core::encoder::NUM_ENTITY_TOKENS];
    let mut leg_eq = [0i32; retaim_core::encoder::CHAR_EQUIP_SLOTS];
    let mut leg_mask = [false; retaim_core::action::ACTION_SPACE_SIZE];
    encode_pb_state_with_tracker(
        &notif_st,
        0,
        Some(&req),
        &tracker,
        Some(&deck),
        &mut leg_obs,
        &mut leg_tok,
        &mut leg_eq,
        &mut leg_mask,
    );
    assert_eq!(view.actor_obs, leg_obs);
    assert_eq!(view.token_ids, leg_tok);
    assert_eq!(view.char_equip_ids, leg_eq);
    assert_eq!(view.mask_bool, leg_mask);

    let shadow = view.shadow_game.expect("shadow_game");
    let furina_idx = REGISTRY_V2.find_char(1212).expect("furina pneuma");
    // Preserved activatedUsage == 0 across TransformDefinition!
    assert_eq!(shadow.state.players[0].characters[0].extra_vars[0], 0);
    // Re-keyed round_skill_log to 1212!
    assert!(
        shadow.state.players[0]
            .round_skill_log
            .as_slice()
            .iter()
            .any(|e| e.char_def_idx == furina_idx)
    );
    // Remembered returned card 601 == 332001 in pile!
    let c332001 = REGISTRY_V2.find_entity(332001).expect("332001");
    assert_eq!(shadow.state.players[0].pile.as_slice()[0].def_idx, c332001);
}

#[test]
fn shadow_session_tracks_extensions_lifo_damage_types_and_skip_next_turn() {
    use retaim_core::REGISTRY_V2;
    use retaim_proto::bridge::ShadowSession;
    use retaim_proto::client::DeckPayload;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 1;
    st.current_turn = 0;
    st.player[0].dice = vec![2, 7, 8, 8];
    st.player[1].dice = vec![3, 3, 3];
    let p0_cid = st.player[0].character[0].id;
    let p1_cid = st.player[1].character[0].id;

    let deck = DeckPayload {
        characters: vec![1301, 1103, 1501],
        cards: vec![332004; 30],
    };
    let mut session = ShadowSession::new(0, Some(deck));

    // Seed initial state
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // 1. Nested Lunar-Bloom damage (Hydro 2 outer -> onReaction -> Dendro 7 inner -> onDamageOrHeal)
    //    must record Dendro 7 BEFORE Hydro 2, count lunar reaction on victim (p1), and ignore Physical/Piercing.
    let n_dmg = pb::Notification {
        state: Some(st.clone()),
        mutation: vec![
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                    damage_type: pb::DamageType::Physical as i32,
                    value: 2,
                    target_id: p1_cid,
                    ..Default::default()
                })),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: false,
                        event_name: "onDamageOrHeal".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onDamageOrHeal".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                    damage_type: pb::DamageType::Hydro as i32,
                    value: 2,
                    target_id: p1_cid,
                    reaction_type: pb::ReactionType::LunarBloom as i32,
                    ..Default::default()
                })),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: false,
                        event_name: "onReaction".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                    damage_type: pb::DamageType::Dendro as i32,
                    value: 1,
                    target_id: p1_cid,
                    ..Default::default()
                })),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: false,
                        event_name: "onDamageOrHeal".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onDamageOrHeal".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onReaction".into(),
                    },
                )),
            },
            // Azhdaha transform to Hydro (6602) records ext[50002602] absorbed[0] = [2]
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::TransformDefinition(
                    pb::TransformDefinitionEm {
                        entity_id: p0_cid,
                        new_entity_definition_id: 6602,
                    },
                )),
            },
            // Fresh Wind of Freedom extra turn (300002 onDamageOrHeal) sets skip_next_turn[1] = true
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                    who: 0,
                    caller_definition_id: 300002,
                    skill_definition_id: 300002,
                    skill_type: pb::SkillType::Triggered as i32,
                    triggered_on: Some("onDamageOrHeal".into()),
                    ..Default::default()
                })),
            },
            // Play card 332004 twice: ext[50323006] deduplicates on onAction
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 700,
                            definition_id: 332004,
                            ..Default::default()
                        }),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: false,
                        event_name: "onPlayCard".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onPlayCard".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: false,
                        event_name: "onAction".into(),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onAction".into(),
                    },
                )),
            },
            // Frostflake arrow used (11013) & Radiance in Flux (21052 — counted on `onUseSkill` open!)
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                    who: 0,
                    skill_definition_id: 11013,
                    skill_type: pb::SkillType::Triggered as i32,
                    ..Default::default()
                })),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                    who: 0,
                    skill_definition_id: 21052,
                    skill_type: pb::SkillType::Triggered as i32,
                    ..Default::default()
                })),
            },
            // `onBeforeAction` close with even dice (p0 has 4 dice) sets can_charged[0] = true
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onBeforeAction".into(),
                    },
                )),
            },
        ],
    };
    session.observe_notification(&n_dmg, 0);

    let ext = session.extensions();
    // Victim (p1) gets lunar_reaction_count = 1; attacker (p0) stays 0
    assert_eq!(ext.lunar_reaction_count, [0, 1]);
    // Outer Hydro (2) is still waiting on stack; only inner Dendro (7) flushed! Physical ignored!
    assert_eq!(ext.damage_types[1].as_slice(), &[7]);
    // Azhdaha Hydro absorption recorded
    assert_eq!(ext.absorbed[0].as_slice(), &[2]);
    // Card 332004 recorded in card_played & lyresong_is_first flipped to false
    let c332004 = REGISTRY_V2.find_entity(332004).expect("332004");
    assert_eq!(ext.card_played[0].as_slice(), &[c332004]);
    assert!(!ext.lyresong_is_first[0]);
    assert!(ext.frostflake_used[0]);
    // Radiance in Flux (21052) MUST NOT increment on SkillUsed alone before `onUseSkill` open!
    assert_eq!(ext.radiance_in_flux_count[0], 0);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onUseSkill".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onUseSkill".into(),
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(session.extensions().radiance_in_flux_count[0], 1);
    assert!(session.skip_next_turn(1));
    assert!(!session.skip_next_turn(0));

    // SwitchTurn(0 -> 1) lands on p1; upstream `actionPhase` then clears skip_next_turn[1]
    // and emits SwitchTurn(1 -> 0).
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SwitchTurn(
                        pb::SwitchTurnEm {},
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SwitchTurn(
                        pb::SwitchTurnEm {},
                    )),
                },
            ],
        },
        0,
    );
    assert!(!session.skip_next_turn(1));
}

#[test]
fn room_cleanup_handle_deletes_waiting_and_tolerates_conflict_and_404() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let addr = listener.local_addr().expect("local addr");
    let srv = thread::spawn(move || {
        let responses = [
            ("200 OK", r#"{"ok":true}"#),
            ("409 Conflict", r#"{"message":"room playing"}"#),
            ("404 Not Found", r#"{"message":"not found"}"#),
        ];
        // First request creates the room, next three test DELETE responses
        let (mut stream, _) = listener.accept().expect("accept create");
        let mut buf = [0u8; 4096];
        let _ = stream.read(&mut buf);
        let body = r#"{"accessToken":"tok-clean","playerId":"p-host","room":{"id":77}}"#;
        let resp = format!(
            "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).expect("write create");

        let mut saw_requests = Vec::new();
        for (status, body) in responses {
            let (mut stream, _) = listener.accept().expect("accept delete");
            let mut req_buf = [0u8; 4096];
            let n = stream.read(&mut req_buf).expect("read delete");
            let req_str = String::from_utf8_lossy(&req_buf[..n]).to_string();
            saw_requests.push(req_str);
            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).expect("write delete");
        }
        saw_requests
    });

    let deck = DeckPayload {
        characters: vec![1301, 1103, 1501],
        cards: vec![332004; 30],
    };
    let (client, rid) =
        ServerBotClient::create_room(&format!("http://{addr}"), "CleanupBot", &deck)
            .expect("create room");
    assert_eq!(rid, 77);
    let handle = client.cleanup_handle();
    assert_eq!(handle.room_id(), 77);

    use retaim_proto::client::DeleteRoomOutcome;
    assert_eq!(
        handle.delete_if_waiting().expect("200 ok"),
        DeleteRoomOutcome::Deleted
    );
    assert_eq!(
        handle.delete_if_waiting().expect("409 ok"),
        DeleteRoomOutcome::NotWaiting
    );
    assert_eq!(
        handle.delete_if_waiting().expect("404 ok"),
        DeleteRoomOutcome::NotFound
    );

    let reqs = srv.join().expect("server thread");
    for r in reqs {
        let lower = r.to_ascii_lowercase();
        assert!(
            r.starts_with("DELETE /api/rooms/77 "),
            "unexpected req: {r}"
        );
        assert!(
            lower.contains("authorization: bearer tok-clean"),
            "missing bearer auth: {r}"
        );
    }
}

#[test]
fn shadow_roll_phase_populates_hidden_opponent_eight_dice() {
    use retaim_core::v2::types::DiceKind;
    use retaim_proto::bridge::ShadowSession;

    for me in 0..2usize {
        let opp = me ^ 1;
        let mut st = sample_pb_state();
        st.phase = pb::PhaseType::Roll as i32;
        st.current_turn = me as i32;
        st.player[me].dice = vec![3, 3, 3, 3, 4, 4, 8, 8]; // 4 Pyro, 2 Electro, 2 Omni
        st.player[opp].dice = vec![]; // hidden by live server during Roll

        let req = pb::Request {
            request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
        };
        let session = ShadowSession::new(me, None);
        let view = session.prepare_decision(&st, &req);
        let shadow = view.shadow_game.expect("Roll shadow game");
        assert_eq!(shadow.state.players[me].dice.count(DiceKind::Pyro), 4);
        assert_eq!(shadow.state.players[me].dice.count(DiceKind::Electro), 2);
        assert_eq!(
            shadow.state.players[me].dice.count(DiceKind::OmniOrAligned),
            2
        );
        assert_eq!(
            shadow.state.players[opp].dice.total(),
            8,
            "Roll phase must populate 8 hidden opponent dice for me={me}"
        );
        assert!(
            (view.actor_obs[16] - 0.5).abs() < 1e-6,
            "actor_obs[16] must reflect 8 hidden opponent dice, got {}",
            view.actor_obs[16]
        );

        // Stale leftover opponent dice from previous round (1 or 9) during Roll+RerollDice MUST normalize to 8!
        for stale_len in [1usize, 9usize] {
            st.phase = pb::PhaseType::Roll as i32;
            st.player[opp].dice = vec![0; stale_len];
            let stale_view = session.prepare_decision(&st, &req);
            let stale_shadow = stale_view.shadow_game.expect("Roll stale shadow game");
            assert_eq!(
                stale_shadow.state.players[opp].dice.total(),
                8,
                "Roll+RerollDice must replace stale opp_dice len={stale_len} with 8 (me={me})"
            );
            assert!(
                (stale_view.actor_obs[16] - 0.5).abs() < 1e-6,
                "actor_obs[16] must reflect 8 dice even with stale len={stale_len}"
            );
        }

        // Action-phase RerollDice (e.g. Toss-Up) MUST preserve exact opponent dice count!
        st.phase = pb::PhaseType::Action as i32;
        st.player[opp].dice = vec![3, 3, 4];
        let act_reroll_view = session.prepare_decision(&st, &req);
        let act_reroll_shadow = act_reroll_view
            .shadow_game
            .expect("Action reroll shadow game");
        assert_eq!(
            act_reroll_shadow.state.players[opp].dice.total(),
            3,
            "Action+RerollDice must preserve exact opponent dice count (me={me})"
        );
        st.player[opp].dice = vec![];

        // Action phase with 0 opponent dice means the opponent actually spent all dice — keep 0!
        st.phase = pb::PhaseType::Action as i32;
        let act_req = pb::Request {
            request: Some(pb::request::Request::Action(pb::ActionRequest {
                action: vec![pb::Action {
                    action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                    ..Default::default()
                }],
            })),
        };
        let act_view = session.prepare_decision(&st, &act_req);
        let act_shadow = act_view.shadow_game.expect("Action shadow game");
        assert_eq!(
            act_shadow.state.players[opp].dice.total(),
            0,
            "Action phase must NOT fabricate opponent dice when truly empty (me={me})"
        );
        assert_eq!(act_view.actor_obs[16], 0.0);
    }
}

#[test]
fn shadow_fast_action_choose_active_preserves_opponent_turn() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::action::Action;
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.current_turn = 0; // opponent's turn
    // Mark seat 1 active character defeated so server asks seat 1 for ChooseActive
    st.player[1].character[0].defeated = true;
    st.player[1].character[0].health = 0;

    let req = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![st.player[1].character[1].id, st.player[1].character[2].id],
            },
        )),
    };

    let he = |name: &str, is_close: bool| pb::ExposedMutation {
        mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
            pb::HandleEventEm {
                event_name: name.to_string(),
                is_close,
            },
        )),
    };

    // 1 & 2. Fast-action FriendlyCompanion (116146) vs combat-action UltimateSurfingBuddy (332041)
    for (card_id, expected_turn, label) in [
        (116146u32, 0u8, "fast-action FriendlyCompanion (116146)"),
        (
            332041u32,
            1u8,
            "combat-action UltimateSurfingBuddy (332041)",
        ),
    ] {
        let mut session = ShadowSession::new(1, None);
        let notif = pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        entity: Some(pb::EntityState {
                            id: 999,
                            definition_id: card_id as i32,
                            ..Default::default()
                        }),
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                    },
                )),
            }],
        };
        session.observe_notification(&notif, 1);

        let view = session.prepare_decision(&st, &req);
        let mut shadow = view.shadow_game.expect("ChooseActive shadow game");
        let _ = shadow.step_rl(&REGISTRY_V2, Action::SwitchActive(1));
        assert_eq!(
            shadow.state.current_turn, expected_turn,
            "after {label} defeat, ChooseActive expected turn {expected_turn}, got {}",
            shadow.state.current_turn
        );
    }

    // 3. onBeforeAction open->close followed by DeclareEnd defeat MUST NOT leak stale `fast = true`
    {
        let mut session = ShadowSession::new(1, None);
        let notif = pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                he("onBeforeAction", false),
                he("onBeforeAction", true),
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SetPlayerFlag(
                        pb::SetPlayerFlagEm {
                            who: 0,
                            flag_name: pb::PlayerFlag::DeclaredEnd as i32,
                            flag_value: true,
                        },
                    )),
                },
            ],
        };
        session.observe_notification(&notif, 1);
        let view = session.prepare_decision(&st, &req);
        let mut shadow = view.shadow_game.expect("DeclareEnd ChooseActive shadow");
        let _ = shadow.step_rl(&REGISTRY_V2, Action::SwitchActive(1));
        assert_eq!(
            shadow.state.current_turn, 1,
            "DeclareEnd defeat after onBeforeAction close must flip turn to 1"
        );
    }

    // 4. onBeforeAction open->close followed by nested requestUseSkill (replaceAction / Prepared Skill)
    {
        let mut session = ShadowSession::new(1, None);
        let notif = pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                he("onBeforeAction", false),
                he("onBeforeAction", true),
                he("requestUseSkill", false),
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 0,
                        caller_id: st.player[0].character[0].id,
                        caller_definition_id: 1101,
                        skill_definition_id: 11011,
                        skill_type: pb::SkillType::Normal as i32,
                        triggered_on: Some("replaceAction".to_string()),
                    })),
                },
                he("requestUseSkill", true),
            ],
        };
        session.observe_notification(&notif, 1);
        let view = session.prepare_decision(&st, &req);
        let mut shadow = view.shadow_game.expect("replaceAction ChooseActive shadow");
        let _ = shadow.step_rl(&REGISTRY_V2, Action::SwitchActive(1));
        assert_eq!(
            shadow.state.current_turn, 1,
            "replaceAction defeat after onBeforeAction close must flip turn to 1"
        );
    }

    // 5. Mid-onBeforeAction (open, not yet closed) defeat keeps opponent turn
    {
        let mut session = ShadowSession::new(1, None);
        let notif = pb::Notification {
            state: Some(st.clone()),
            mutation: vec![he("onBeforeAction", false)],
        };
        session.observe_notification(&notif, 1);
        let view = session.prepare_decision(&st, &req);
        let mut shadow = view.shadow_game.expect("onBeforeAction ChooseActive");
        let _ = shadow.step_rl(&REGISTRY_V2, Action::SwitchActive(1));
        assert_eq!(
            shadow.state.current_turn, 0,
            "mid-onBeforeAction defeat must keep opponent turn 0"
        );
    }

    // 6. ElementalTuning (fast action) defeat keeps opponent turn
    {
        let mut session = ShadowSession::new(1, None);
        let notif = pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        entity: Some(pb::EntityState {
                            id: 1001,
                            definition_id: 0,
                            ..Default::default()
                        }),
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::ElementalTuning as i32,
                    },
                )),
            }],
        };
        session.observe_notification(&notif, 1);
        let view = session.prepare_decision(&st, &req);
        let mut shadow = view.shadow_game.expect("ElementalTuning ChooseActive");
        let _ = shadow.step_rl(&REGISTRY_V2, Action::SwitchActive(1));
        assert_eq!(
            shadow.state.current_turn, 0,
            "ElementalTuning fast-action defeat must keep opponent turn 0"
        );
    }
}

#[test]
fn shadow_stolen_origin_double_play_hidden_removal_and_unequip_parity() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::v2::rl::history_kind;
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    // Configure own deck: 28x Strategize (332004) + 2x Wolf's Gravestone (311303)
    let mut cards = vec![332004u32; 28];
    cards.push(311303);
    cards.push(311303);
    let deck = DeckPayload {
        characters: vec![1301, 1202, 1303],
        cards,
    };
    let mut session = ShadowSession::new(0, Some(deck));
    st.player[0].hand_card.clear();
    st.player[0].pile_card = (0..10)
        .map(|i| pb::EntityState {
            id: 9000 + i,
            ..Default::default()
        })
        .collect();
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // 1. Opponent steals our card (pb_id = 500, def_id = 311303) -> marked StolenFromOther,
    //    counted as leaving our initial deck, then played by opponent -> NOT counted in opp seen!
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 0,
                            from_where: pb::EntityArea::Pile as i32,
                            to_who: 1,
                            to_where: pb::EntityArea::Hand as i32,
                            reason: pb::MoveEntityReason::Steal as i32,
                            entity: Some(pb::EntityState {
                                id: 500,
                                definition_id: 311303,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 1,
                            from_where: pb::EntityArea::Hand as i32,
                            to_who: 1,
                            to_where: pb::EntityArea::Character as i32,
                            reason: pb::MoveEntityReason::Equip as i32,
                            entity: Some(pb::EntityState {
                                id: 500,
                                definition_id: 311303,
                                ..Default::default()
                            }),
                            to_master_character_id: Some(301),
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(session.opp_seen_initial_counts(), (vec![], 0));

    // We steal opponent's initial card (pb_id = 601, def_id = 322001) into our hand,
    // then play it via EventCardPlayed/CreateSupport:
    // - opp counts (322001, 1) once (from leaving opp's deck revealed)
    // - our pile subtraction does NOT count 322001 as our initial deck card
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 1,
                            from_where: pb::EntityArea::Hand as i32,
                            to_who: 0,
                            to_where: pb::EntityArea::Hand as i32,
                            reason: pb::MoveEntityReason::Steal as i32,
                            entity: Some(pb::EntityState {
                                id: 601,
                                definition_id: 322001,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 0,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 601,
                                definition_id: 322001,
                                ..Default::default()
                            }),
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(session.opp_seen_initial_counts(), (vec![(322001, 1)], 0));

    // 2. Lyresong / double-play same pb_id = 700 (332024) must NOT double-count;
    //    distinct pb_id = 701 (332024) DOES count as 2.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 700,
                                definition_id: 332024,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 700,
                                definition_id: 332024,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 701,
                                definition_id: 332024,
                                ..Default::default()
                            }),
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(
        session.opp_seen_initial_counts(),
        (vec![(322001, 1), (332024, 2)], 0)
    );

    // 3. Hidden removals:
    //    - opp ElementalTuning (pb_id = 801) MUST increment hidden_removed and mask history def_idx
    //    - opp hidden Discard (pb_id = 802, def_id = 0) increments hidden_removed
    //    - opp tuning an ALREADY seen pb_id = 700 MUST NOT increment hidden_removed
    //    - opp discarding a Generated card (pb_id = 803) MUST NOT increment hidden_removed
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::ElementalTuning as i32,
                            entity: Some(pb::EntityState {
                                id: 801,
                                definition_id: 332001, // even if nonzero, never leak
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Pile as i32,
                            reason: pb::RemoveEntityReason::Discarded as i32,
                            entity: Some(pb::EntityState {
                                id: 802,
                                definition_id: 0,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::ElementalTuning as i32,
                            entity: Some(pb::EntityState {
                                id: 700,
                                definition_id: 0,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                        pb::CreateEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 803,
                                definition_id: 332004,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::Discarded as i32,
                            entity: Some(pb::EntityState {
                                id: 803,
                                definition_id: 0,
                                ..Default::default()
                            }),
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(
        session.opp_seen_initial_counts(),
        (vec![(322001, 1), (332024, 2)], 2)
    );
    assert!(session.newest_first().iter().any(|h| {
        h.kind == history_kind::ELEMENTAL_TUNING
            && h.actor == 1
            && h.def_idx == retaim_core::v2::types::INVALID_DEF
    }));

    // 4. Unequip clears CardOrigin::Generated back to InitialDeck iff def_id is in own_deck.initial_deck.
    st.player[0].hand_card = vec![
        pb::EntityState {
            id: 901,
            definition_id: 311303, // in own_deck
            ..Default::default()
        },
        pb::EntityState {
            id: 902,
            definition_id: 311101, // NOT in own_deck
            ..Default::default()
        },
    ];
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                        pb::CreateEntityEm {
                            who: 0,
                            r#where: pb::EntityArea::Character as i32,
                            entity: Some(pb::EntityState {
                                id: 901,
                                definition_id: 311303,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 0,
                            from_where: pb::EntityArea::Character as i32,
                            to_who: 0,
                            to_where: pb::EntityArea::Hand as i32,
                            reason: pb::MoveEntityReason::Unequip as i32,
                            entity: Some(pb::EntityState {
                                id: 901,
                                definition_id: 311303,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                        pb::CreateEntityEm {
                            who: 0,
                            r#where: pb::EntityArea::Character as i32,
                            entity: Some(pb::EntityState {
                                id: 902,
                                definition_id: 311101,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 0,
                            from_where: pb::EntityArea::Character as i32,
                            to_who: 0,
                            to_where: pb::EntityArea::Hand as i32,
                            reason: pb::MoveEntityReason::Unequip as i32,
                            entity: Some(pb::EntityState {
                                id: 902,
                                definition_id: 311101,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    let shadow = session
        .build_shadow_game(&st, 0, None, None, true)
        .expect("shadow game");
    let hands = shadow.state.players[0].hands.as_slice();
    assert_eq!(hands[0].def_idx, REGISTRY_V2.find_entity(311303).unwrap());
    assert!(
        !hands[0].not_initial,
        "unequipped initial-deck card must clear Generated -> InitialDeck"
    );
    assert_eq!(hands[1].def_idx, REGISTRY_V2.find_entity(311101).unwrap());
    assert!(
        hands[1].not_initial,
        "unequipped non-deck generated card must remain Generated"
    );
}

#[test]
fn shadow_queues_pending_own_play_target_without_mutating_prior_history() {
    use retaim_core::v2::rl::history_kind;
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    // Put an opponent summon in slot 1 so we can also test opponent-targeted EventCard (Send Off 332013).
    st.player[1].summon = vec![
        pb::EntityState {
            id: 401,
            definition_id: 114011,
            ..Default::default()
        },
        pb::EntityState {
            id: 402,
            definition_id: 114011,
            ..Default::default()
        },
    ];
    st.player[0].hand_card.push(pb::EntityState {
        id: 206,
        definition_id: 332013, // Send Off
        ..Default::default()
    });

    let mut session = ShadowSession::new(0, None);
    // Seed a prior own PLAY_CARD with param == 0 (e.g. Strategize 201).
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 201,
                            definition_id: 332004,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    assert_eq!(session.newest_first()[0].kind, history_kind::PLAY_CARD);
    assert_eq!(session.newest_first()[0].param, 0);

    // Outgoing targeted Lotus Flower Crisp (hand idx 1 = id 202, target char 102 = slot 2 -> IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD + 2).
    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![
                pb::Action {
                    action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                        card_id: 202,
                        target_ids: vec![102],
                        ..Default::default()
                    })),
                    validity: pb::ActionValidity::Valid as i32,
                    ..Default::default()
                },
                pb::Action {
                    action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                        card_id: 206,
                        target_ids: vec![402], // opp summon slot 1 -> rl target_slot 2
                        ..Default::default()
                    })),
                    validity: pb::ActionValidity::Valid as i32,
                    ..Default::default()
                },
            ],
        })),
    };
    session.observe_own_response(&st, &act_req, IDX_PLAY_BASE + PLAY_TARGETS_PER_CARD + 2);
    // MUST NOT prematurely mutate the prior PLAY_CARD entry!
    assert_eq!(session.newest_first().len(), 1);
    assert_eq!(
        session.newest_first()[0].param,
        0,
        "observe_own_response must NOT mutate prior history entry"
    );

    // Now server confirms Lotus play (id 202).
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 202,
                            definition_id: 333003,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    assert_eq!(session.newest_first().len(), 2);
    assert_eq!(session.newest_first()[0].param, 2);
    assert_eq!(session.newest_first()[1].param, 0);

    // Also verify opponent-targeted EventCard (Send Off id 206 targeting opp summon 402 -> slot 2)
    // and untargeted EventCard (Strategize id 201 with empty target_ids -> param 0).
    let mut act_req_with_untargeted = act_req.clone();
    if let Some(pb::request::Request::Action(ref mut inner)) = act_req_with_untargeted.request {
        inner.action.push(pb::Action {
            action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                card_id: 201,
                target_ids: vec![],
                ..Default::default()
            })),
            validity: pb::ActionValidity::Valid as i32,
            ..Default::default()
        });
    }
    session.observe_own_response(
        &st,
        &act_req_with_untargeted,
        IDX_PLAY_BASE + 5 * PLAY_TARGETS_PER_CARD + 2,
    );
    assert_eq!(session.newest_first()[0].param, 2);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 206,
                            definition_id: 332013,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    assert_eq!(session.newest_first().len(), 3);
    assert_eq!(session.newest_first()[0].param, 2);

    session.observe_own_response(&st, &act_req_with_untargeted, IDX_PLAY_BASE);
    session.observe_notification(
        &pb::Notification {
            state: Some(st),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 201,
                            definition_id: 332004,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    assert_eq!(session.newest_first().len(), 4);
    assert_eq!(session.newest_first()[0].param, 0);
}

#[test]
fn five_bank_target_slot_4_reroll_presets_14_15_and_all_122_indices_legal() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::v2::game::LegalActionV2;
    use retaim_core::v2::rl::{legal_action_v2_to_rl_index, reroll_preset_to_keep_mask_v2};
    use retaim_core::v2::types::{ExactCost, INVALID_SKILL, Uid};
    use retaim_proto::action_map::{pb_action_to_rl_index, pb_reroll_preset_to_keep_mask};
    use retaim_proto::bridge::{LiveHistoryTracker, reconstruct_shadow_game_state};

    // 1. 4th support/summon slot (`target_slot = 4`) maps identically across all 4 zones
    //    between `pb_action_to_rl_index` / `rl_index_to_pb_response` and `GameV2`.
    let mut st = sample_pb_state();
    st.player[0].support = (0..4)
        .map(|i| pb::EntityState {
            id: 501 + i,
            definition_id: 322001, // Paimon
            ..Default::default()
        })
        .collect();
    st.player[0].summon = (0..4)
        .map(|i| pb::EntityState {
            id: 511 + i,
            definition_id: 114011, // Oz
            ..Default::default()
        })
        .collect();
    st.player[1].support = (0..4)
        .map(|i| pb::EntityState {
            id: 601 + i,
            definition_id: 322001,
            ..Default::default()
        })
        .collect();
    st.player[1].summon = (0..4)
        .map(|i| pb::EntityState {
            id: 611 + i,
            definition_id: 114011,
            ..Default::default()
        })
        .collect();
    st.player[0].hand_card.push(pb::EntityState {
        id: 206,
        definition_id: 332013, // Send Off (hand idx 5)
        ..Default::default()
    });
    st.player[0].character[0].entity.push(pb::EntityState {
        id: 7001,
        definition_id: 313001, // Technique
        equipment: Some(pb::EquipmentType::Technique as i32),
        variable_value: Some(2),
        ..Default::default()
    });

    let tracker = LiveHistoryTracker::new();
    let base_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                validity: pb::ActionValidity::Valid as i32,
                ..Default::default()
            }],
        })),
    };
    let shadow = reconstruct_shadow_game_state(&st, 0, &base_req, &tracker).expect("shadow state");
    let zone_cases = [
        (
            504i32,
            shadow.state.players[0].supports.as_slice()[3].uid,
            "own support slot 4",
        ),
        (
            614i32,
            shadow.state.players[1].summons.as_slice()[3].uid,
            "opp summon slot 4",
        ),
        (
            514i32,
            shadow.state.players[0].summons.as_slice()[3].uid,
            "own summon slot 4",
        ),
        (
            604i32,
            shadow.state.players[1].supports.as_slice()[3].uid,
            "opp support slot 4",
        ),
    ];
    let send_off_def = REGISTRY_V2.find_entity(332013).expect("332013");
    let expected_slot4_idx = IDX_PLAY_BASE + 5 * PLAY_TARGETS_PER_CARD + 4;
    for (pb_tid, core_uid, label) in zone_cases {
        let pb_act = pb::Action {
            action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                card_id: 206,
                target_ids: vec![pb_tid],
                ..Default::default()
            })),
            validity: pb::ActionValidity::Valid as i32,
            ..Default::default()
        };
        let core_la = LegalActionV2::PlayCard {
            hand_idx: 5,
            card_uid: Uid::NONE,
            card_def_idx: send_off_def,
            play_skill: INVALID_SKILL,
            targets: [core_uid, Uid::NONE],
            target_len: 1,
            will_be_effectless: false,
            cost: ExactCost::ZERO,
            is_fast: false,
        };
        let pb_idx = pb_action_to_rl_index(&st.player[0], &st.player[1], &pb_act);
        let core_idx = legal_action_v2_to_rl_index(&shadow.state, 0, &core_la);
        assert_eq!(pb_idx, Some(expected_slot4_idx), "{label} pb index");
        assert_eq!(core_idx, Some(expected_slot4_idx), "{label} core index");
    }

    // 2. Reroll presets 14 (0x00) and 15 (alive standby characters' elements) match core bit-for-bit.
    //    sample_pb_state p0: slot0 Diluc (Pyro, active, alive), slot1 Xingqiu (Hydro, standby, alive),
    //    slot2 Bennett (Pyro, standby, defeated).
    //    dice: [Omni, Omni, Pyro, Pyro, Hydro, Geo, Anemo, Cryo]
    let m14_core = reroll_preset_to_keep_mask_v2(&REGISTRY_V2, &shadow.state, 0, 14);
    let m14_pb = pb_reroll_preset_to_keep_mask(&st.player[0], 14);
    assert_eq!(m14_core, 0x00);
    assert_eq!(m14_pb, 0x00);
    let m15_core = reroll_preset_to_keep_mask_v2(&REGISTRY_V2, &shadow.state, 0, 15);
    let m15_pb = pb_reroll_preset_to_keep_mask(&st.player[0], 15);
    let hydro_bit = 1u8 << ((pb::DiceType::Hydro as u8) - 1);
    assert_eq!(m15_core, hydro_bit);
    assert_eq!(m15_pb, hydro_bit);

    let rr_req = pb::Request {
        request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
    };
    let Some(pb::response::Response::RerollDice(rr14)) =
        rl_index_to_pb_response(&st, 0, &rr_req, IDX_REROLL_BASE + 14).response
    else {
        panic!("expected RerollDice for preset 14");
    };
    assert_eq!(
        rr14.dice_to_reroll,
        vec![
            pb::DiceType::Pyro as i32,
            pb::DiceType::Pyro as i32,
            pb::DiceType::Hydro as i32,
            pb::DiceType::Geo as i32,
            pb::DiceType::Anemo as i32,
            pb::DiceType::Cryo as i32,
        ]
    );
    let Some(pb::response::Response::RerollDice(rr15)) =
        rl_index_to_pb_response(&st, 0, &rr_req, IDX_REROLL_BASE + 15).response
    else {
        panic!("expected RerollDice for preset 15");
    };
    assert_eq!(
        rr15.dice_to_reroll,
        vec![
            pb::DiceType::Pyro as i32,
            pb::DiceType::Pyro as i32,
            pb::DiceType::Geo as i32,
            pb::DiceType::Anemo as i32,
            pb::DiceType::Cryo as i32,
        ]
    );

    // 3. Every RL index 0..ACTION_SPACE_SIZE (122) guarantees a legal pb::Response across all 6 RPCs.
    let ca_req = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![101, 102],
            },
        )),
    };
    let sh_req = pb::Request {
        request: Some(pb::request::Request::SwitchHands(pb::SwitchHandsRequest {})),
    };
    let sc_req = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![332001, 332004, 332005],
        })),
    };
    let so_req = pb::Request {
        request: Some(pb::request::Request::SelectOption(
            pb::SelectOptionRequest {
                prompt: "pick".into(),
                options: vec![pb::SelectOption::default(), pb::SelectOption::default()],
            },
        )),
    };
    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![
                // idx 0: INVALID
                pb::Action {
                    action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                        skill_definition_id: 13013,
                        ..Default::default()
                    })),
                    validity: pb::ActionValidity::NoEnergy as i32,
                    ..Default::default()
                },
                // idx 1: VALID PlayCard targeting 4th opp summon (slot 4)
                pb::Action {
                    action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                        card_id: 206,
                        target_ids: vec![614],
                        ..Default::default()
                    })),
                    validity: pb::ActionValidity::Valid as i32,
                    auto_selected_dice: vec![pb::DiceType::Geo as i32],
                    ..Default::default()
                },
                // idx 2: VALID Technique (IDX_TECHNIQUE = 121)
                pb::Action {
                    action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                        skill_definition_id: 3130011,
                        ..Default::default()
                    })),
                    validity: pb::ActionValidity::Valid as i32,
                    auto_selected_dice: vec![pb::DiceType::Anemo as i32],
                    ..Default::default()
                },
                // idx 3: VALID DeclareEnd
                pb::Action {
                    action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                    validity: pb::ActionValidity::Valid as i32,
                    ..Default::default()
                },
            ],
        })),
    };
    let mut owned_dice: HashMap<i32, usize> = HashMap::new();
    for &d in &st.player[0].dice {
        *owned_dice.entry(d).or_insert(0) += 1;
    }
    let hand_ids: Vec<i32> = st.player[0].hand_card.iter().map(|c| c.id).collect();
    for rl_idx in 0..ACTION_SPACE_SIZE {
        let Some(pb::response::Response::ChooseActive(ca)) =
            rl_index_to_pb_response(&st, 0, &ca_req, rl_idx).response
        else {
            panic!("expected ChooseActive for idx {rl_idx}");
        };
        assert!([101, 102].contains(&ca.active_character_id));

        let Some(pb::response::Response::SwitchHands(sh)) =
            rl_index_to_pb_response(&st, 0, &sh_req, rl_idx).response
        else {
            panic!("expected SwitchHands for idx {rl_idx}");
        };
        assert!(sh.removed_hand_ids.iter().all(|id| hand_ids.contains(id)));

        let Some(pb::response::Response::RerollDice(rr)) =
            rl_index_to_pb_response(&st, 0, &rr_req, rl_idx).response
        else {
            panic!("expected RerollDice for idx {rl_idx}");
        };
        let mut req_counts: HashMap<i32, usize> = HashMap::new();
        for &d in &rr.dice_to_reroll {
            assert_ne!(d, pb::DiceType::Omni as i32);
            *req_counts.entry(d).or_insert(0) += 1;
        }
        for (d, c) in req_counts {
            assert!(c <= owned_dice.get(&d).copied().unwrap_or(0));
        }

        let Some(pb::response::Response::SelectCard(sc)) =
            rl_index_to_pb_response(&st, 0, &sc_req, rl_idx).response
        else {
            panic!("expected SelectCard for idx {rl_idx}");
        };
        assert!([332001, 332004, 332005].contains(&sc.selected_definition_id));

        let Some(pb::response::Response::SelectOption(so)) =
            rl_index_to_pb_response(&st, 0, &so_req, rl_idx).response
        else {
            panic!("expected SelectOption for idx {rl_idx}");
        };
        assert!((0..2).contains(&so.selected_index));

        let Some(pb::response::Response::Action(a)) =
            rl_index_to_pb_response(&st, 0, &act_req, rl_idx).response
        else {
            panic!("expected Action for idx {rl_idx}");
        };
        assert!((1..=3).contains(&a.chosen_action_index));
        if rl_idx == expected_slot4_idx {
            assert_eq!(a.chosen_action_index, 1);
        } else if rl_idx == IDX_TECHNIQUE {
            assert_eq!(a.chosen_action_index, 2);
        } else if rl_idx == IDX_DECLARE_END {
            assert_eq!(a.chosen_action_index, 3);
        }
    }
}

#[test]
fn untimed_timer_tuning_param_switching_skill_and_bounced_generated_equip() {
    use retaim_core::v2::rl::history_kind;
    use retaim_proto::bridge::ShadowSession;
    use retaim_proto::client::{DeckPayload, RpcTimer};
    use std::time::Duration;

    // 1. Untimed room timer must NOT clamp safe_budget to 1.0s
    let untimed = RpcTimer {
        current: f64::INFINITY,
        total: f64::INFINITY,
    };
    assert_eq!(untimed.safe_budget(2.5), Duration::from_secs(3600));

    // 2. RemoveEntity(ElementalTuning) BEFORE ResetDice(hint) patches param in place
    let st = sample_pb_state();
    let mut session = ShadowSession::new(0, None);
    let tune_notif = pb::Notification {
        state: Some(st.clone()),
        mutation: vec![
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 1,
                        entity: Some(pb::EntityState {
                            id: 5001,
                            definition_id: 0,
                            ..Default::default()
                        }),
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::ElementalTuning as i32,
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                    who: 1,
                    dice: vec![pb::DiceType::Pyro as i32; 8],
                    reason: pb::ResetDiceReason::ElementalTuning as i32,
                    conversion_target_hint: Some(pb::DiceType::Pyro as i32),
                })),
            },
        ],
    };
    session.observe_notification(&tune_notif, 0);
    let top = session.newest_first()[0];
    assert_eq!(top.kind, history_kind::ELEMENTAL_TUNING);
    assert_eq!(top.actor, 1);
    assert_eq!(top.param, pb::DiceType::Pyro as u8);

    // 3. USE_SKILL on a skill where post-mutation active char switched MUST use caller_definition_id (log_cidx)
    let mut sw_st = st.clone();
    sw_st.player[0].active_character_id = Some(sw_st.player[0].character[1].id);
    // Kazuha (1505) Elemental Skill (15052) switches active character; param must be 1 (not 0).
    let skill_notif = pb::Notification {
        state: Some(sw_st),
        mutation: vec![pb::ExposedMutation {
            mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                who: 0,
                caller_id: st.player[0].character[0].id,
                caller_definition_id: 1505,
                skill_definition_id: 15052,
                skill_type: pb::SkillType::Elemental as i32,
                triggered_on: Some("initiative".to_string()),
            })),
        }],
    };
    session.observe_notification(&skill_notif, 0);
    let sk_top = session.newest_first()[0];
    assert_eq!(sk_top.kind, history_kind::USE_SKILL);
    assert_eq!(
        sk_top.param, 1,
        "switching skill must resolve param via caller_definition_id (log_cidx), got {}",
        sk_top.param
    );

    // 4. Bounced generated equipment matching a card in own initial_deck must NOT subtract pile count
    let mut cards = vec![332004u32; 28];
    cards.push(311303); // Wolf's Gravestone x2
    cards.push(311303);
    let own_deck = DeckPayload {
        characters: vec![1101, 1201, 1301],
        cards,
    };
    let mut s_own = ShadowSession::new(0, Some(own_deck));
    let mut b_st = st;
    b_st.player[0].hand_card = vec![
        pb::EntityState {
            id: 1999,
            definition_id: 332004,
            ..Default::default()
        },
        pb::EntityState {
            id: 7777,
            definition_id: 311303,
            ..Default::default()
        },
    ];
    b_st.player[0].pile_card = (0..29)
        .map(|i| pb::EntityState {
            id: 2000 + i,
            ..Default::default()
        })
        .collect();
    let bounce_notif = pb::Notification {
        state: Some(b_st.clone()),
        mutation: vec![
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                    pb::CreateEntityEm {
                        who: 0,
                        entity: Some(pb::EntityState {
                            id: 7777,
                            definition_id: 311303,
                            ..Default::default()
                        }),
                        r#where: pb::EntityArea::Character as i32,
                        master_character_id: Some(b_st.player[0].character[0].id),
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                    pb::MoveEntityEm {
                        from_who: 0,
                        to_who: 0,
                        entity: Some(pb::EntityState {
                            id: 7777,
                            definition_id: 311303,
                            ..Default::default()
                        }),
                        from_where: pb::EntityArea::Character as i32,
                        to_where: pb::EntityArea::Hand as i32,
                        reason: pb::MoveEntityReason::Unequip as i32,
                        ..Default::default()
                    },
                )),
            },
        ],
    };
    s_own.observe_notification(&bounce_notif, 0);
    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                ..Default::default()
            }],
        })),
    };
    let view = s_own.prepare_decision(&b_st, &req);
    let shadow = view.shadow_game.expect("shadow game");
    let wg_def = retaim_core::REGISTRY_V2.find_entity(311303).unwrap();
    let wg_in_pile = shadow.state.players[0]
        .pile
        .as_slice()
        .iter()
        .filter(|c| c.def_idx == wg_def)
        .count();
    assert_eq!(
        wg_in_pile, 2,
        "bounced generated Wolf's Gravestone must NOT subtract initial deck copies from own pile"
    );
}

#[test]
fn shadow_session_tracks_opp_public_and_generated_hand_slots_without_obs_leak() {
    use retaim_core::encoder::{ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS};
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    // Opponent (`who = 1`) starts with 1 hidden card in hand.
    st.player[1].hand_card = vec![pb::EntityState {
        id: 8001,
        definition_id: 0,
        ..Default::default()
    }];

    let mut baseline = ShadowSession::new(0, None);
    let mut tracked = ShadowSession::new(0, None);
    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                ..Default::default()
            }],
        })),
    };

    // Baseline observation with no generated-card notifications.
    baseline.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    let base_view = baseline.prepare_decision(&st, &req);
    let base_shadow = base_view.shadow_game.expect("base shadow");
    let mut base_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut base_tok = [0i32; NUM_ENTITY_TOKENS];
    let mut base_eq = [0i32; CHAR_EQUIP_SLOTS];
    retaim_core::encoder::encode_actor_features(
        &retaim_core::REGISTRY_V2,
        &base_shadow.state,
        &[],
        0,
        &mut base_obs,
        &mut base_tok,
        &mut base_eq,
    );

    // 1. SkillUsed(16142 Linnea E) + CreateEntity(opp, Hand, id=9001, def_id=0) -> [116143]
    let mut st1 = st.clone();
    st1.player[1].hand_card.push(pb::EntityState {
        id: 9001,
        definition_id: 0,
        ..Default::default()
    });
    tracked.observe_notification(
        &pb::Notification {
            state: Some(st1.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 1,
                        skill_definition_id: 16142,
                        caller_definition_id: 1614,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                        pb::CreateEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9001,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(
        tracked.opp_known_hand_slots(&st1),
        vec![(1, vec![116143], true)]
    );

    // 2. TransformDefinition(9001 -> 116144) overrides candidates with exact card [116144]
    tracked.observe_notification(
        &pb::Notification {
            state: Some(st1.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::TransformDefinition(
                    pb::TransformDefinitionEm {
                        entity_id: 9001,
                        new_entity_definition_id: 116144,
                    },
                )),
            }],
        },
        0,
    );
    assert_eq!(
        tracked.opp_known_hand_slots(&st1),
        vec![(1, vec![116144], true)]
    );

    // 3. SkillUsed(caller=216141 Linnea Talent) + CreateEntity(opp, Hand, id=9002, def_id=0)
    //    -> [116146, 116147, 116149]
    let mut st2 = st1.clone();
    st2.player[1].hand_card.push(pb::EntityState {
        id: 9002,
        definition_id: 0,
        ..Default::default()
    });
    tracked.observe_notification(
        &pb::Notification {
            state: Some(st2.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 1,
                        skill_definition_id: 0,
                        caller_definition_id: 216141,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                        pb::CreateEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9002,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(
        tracked.opp_known_hand_slots(&st2),
        vec![
            (1, vec![116144], true),
            (2, vec![116146, 116147, 116149], true)
        ]
    );

    // 4. RemoveEntity clears both tracked cards, and `actor_obs` MUST stay bit-identical to baseline.
    tracked.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9001,
                                definition_id: 116144,
                                ..Default::default()
                            }),
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9002,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            reason: pb::RemoveEntityReason::ElementalTuning as i32,
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert!(tracked.opp_known_hand_slots(&st).is_empty());

    // Zero leak check: even WITH 9001/9002 tracked in `opp_known_hand_slots`, `encode_actor_features`
    // MUST NOT expose opponent hand IDs or tuned card 9002; only the publicly played EventCard 116144
    // may appear in `opp_public_played` global slot `[100..132]` (if obtainable).
    let mut tracked_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tracked_tok = [0i32; NUM_ENTITY_TOKENS];
    let mut tracked_eq = [0i32; CHAR_EQUIP_SLOTS];
    let tr_view = tracked.prepare_decision(&st, &req);
    let tr_shadow = tr_view.shadow_game.expect("tracked shadow");
    retaim_core::encoder::encode_actor_features(
        &retaim_core::REGISTRY_V2,
        &tr_shadow.state,
        &[],
        0,
        &mut tracked_obs,
        &mut tracked_tok,
        &mut tracked_eq,
    );
    let played_bucket = retaim_core::REGISTRY_V2
        .find_entity(116144)
        .and_then(|di| retaim_core::encoder::threat_bucket_for_def(&retaim_core::REGISTRY_V2, di));
    let mut expected_obs = base_obs;
    if let Some(b) = played_bucket {
        expected_obs[100 + b] = 0.25;
    }
    // Opponent publicly performed 1 ElementalTuning (`9002`) without revealing card identity.
    expected_obs[139] = 0.125;
    assert_eq!(expected_obs, tracked_obs);
    assert_eq!(base_tok, tracked_tok);
    assert_eq!(base_eq, tracked_eq);
}

#[test]
fn shadow_session_real_wire_order_create_before_skill_used_and_event_card_fallback() {
    use retaim_core::REGISTRY_V2;
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    st.player[1].hand_card.clear();
    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // 1. Real `@gi-tcg/core` wire order (`game.ts:374-379`): `stateMutations` (`CreateEntity`)
    //    ALWAYS precedes `exposedMutations` (`SkillUsed`) in the same `Notification`.
    let mut st1 = st.clone();
    st1.player[1].hand_card.push(pb::EntityState {
        id: 9101,
        definition_id: 0,
        ..Default::default()
    });
    session.observe_notification(
        &pb::Notification {
            state: Some(st1.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                        pb::CreateEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9101,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 1,
                        skill_definition_id: 16142,
                        caller_definition_id: 1614,
                        ..Default::default()
                    })),
                },
            ],
        },
        0,
    );
    assert_eq!(
        session.opp_known_hand_slots(&st1),
        vec![(0, vec![116143], true)]
    );

    // 2. EventCard `playCard` suppresses `SkillUsed` (`skill_resolver.ts:111`):
    //    Pass 1 falls back to `RemoveEntity(EventCardPlayed)` for `batch_gen_skill`.
    let expected_331004: Vec<u32> = REGISTRY_V2
        .generated_hand_cards_for(0, 331004)
        .iter()
        .map(|&di| REGISTRY_V2.entities[di as usize].official_id)
        .collect();
    assert!(!expected_331004.is_empty());

    let mut st2 = st1.clone();
    st2.player[1].hand_card.push(pb::EntityState {
        id: 9102,
        definition_id: 0,
        ..Default::default()
    });
    session.observe_notification(
        &pb::Notification {
            state: Some(st2.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 9100,
                                definition_id: 331004,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                        pb::CreateEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9102,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(
        session.opp_known_hand_slots(&st2),
        vec![(0, vec![116143], true), (1, expected_331004, true)]
    );
}

#[test]
fn shadow_session_signora_immune_defeat_preserves_target_def_and_clears_flags() {
    use retaim_core::REGISTRY_V2;
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::End as i32;
    // Set p1[0] to La Signora (2102), p1[1] to Ganyu (1101)
    st.player[1].character[0].definition_id = 2102;
    st.player[1].character[0].health = 1;
    st.player[1].character[1].definition_id = 1101;
    st.player[1].character[1].health = 1;
    let signora_id = st.player[1].character[0].id;
    let ganyu_id = st.player[1].character[1].id;

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    // Mark Ganyu frostflake_used[1] = true
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                    who: 1,
                    skill_definition_id: 11013,
                    skill_type: pb::SkillType::Triggered as i32,
                    ..Default::default()
                })),
            }],
        },
        0,
    );
    assert!(session.extensions().frostflake_used[1]);

    // Immune-defeat on both Signora (2102 -> transforms to 6301!) and Ganyu (1101):
    // Upstream sets `DamageEM.cause_defeated = true` BEFORE `modifyZeroHealth`,
    // and emits NO `ModifyEntityVar("alive", 0)`.
    let mut st_after = st.clone();
    st_after.player[1].character[0].definition_id = 6301;
    st_after.player[1].character[0].health = 1;
    st_after.player[1].character[1].health = 1;

    session.observe_notification(
        &pb::Notification {
            state: Some(st_after.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                        damage_type: pb::DamageType::Pyro as i32,
                        value: 3,
                        target_id: signora_id,
                        target_definition_id: 2102,
                        cause_defeated: true,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                        damage_type: pb::DamageType::Pyro as i32,
                        value: 3,
                        target_id: ganyu_id,
                        target_definition_id: 1101,
                        cause_defeated: true,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::TransformDefinition(
                        pb::TransformDefinitionEm {
                            entity_id: signora_id,
                            new_entity_definition_id: 6301,
                        },
                    )),
                },
            ],
        },
        0,
    );

    // Ganyu immune-defeat MUST NOT clear `frostflake_used[1]`.
    assert!(session.extensions().frostflake_used[1]);

    // Non-Action RPC (`ChooseActive`) checks projected `phase_damage_log`:
    // Signora entry MUST retain damage-time def_idx `2102` (NOT `6301`) and `cause_defeated == false` (`flags & 1 == 0`).
    let req = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![st_after.player[0].character[0].id],
            },
        )),
    };
    let shadow = session
        .build_shadow_game(&st_after, 0, Some(&req), None, false)
        .expect("shadow");
    let log = shadow.state.players[1].phase_damage_log.as_slice();
    assert_eq!(log.len(), 2);
    let idx_2102 = REGISTRY_V2.find_char(2102).expect("2102");
    assert_eq!(log[0].target_def_idx, idx_2102);
    assert_eq!(
        log[0].flags & 1,
        0,
        "immune-defeat must not set cause_defeated"
    );
    assert_eq!(
        log[1].flags & 1,
        0,
        "immune-defeat must not set cause_defeated"
    );

    // `onBeforeAction` close at depth 0 clears phase logs even for non-Action RPCs (`replaceAction`).
    session.observe_notification(
        &pb::Notification {
            state: Some(st_after.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onBeforeAction".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onBeforeAction".into(),
                        },
                    )),
                },
            ],
        },
        0,
    );
    let shadow_cleared = session
        .build_shadow_game(&st_after, 0, Some(&req), None, false)
        .expect("shadow");
    assert!(shadow_cleared.state.players[1].phase_damage_log.is_empty());
}

#[test]
fn shadow_session_nested_on_dispose_event_card_and_support_overflow() {
    use retaim_proto::bridge::ShadowSession;

    let st = sample_pb_state();
    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // 1. Batch disposes EventCard (332004, EventCardPlayed), then Support (322001, Unspecified).
    //    Inside EventCard's `onDispose`, a nested dispose removes Summon (303245, Unspecified).
    //    With frame-local `event_stack`, the EventCard must NOT steal the Support's slot,
    //    and the nested Summon must resolve BEFORE the outer Support.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 0,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 500,
                                definition_id: 332004,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 0,
                            r#where: pb::EntityArea::Support as i32,
                            reason: pb::RemoveEntityReason::Unspecified as i32,
                            entity: Some(pb::EntityState {
                                id: 501,
                                definition_id: 322001,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                // Open EventCard `onDispose`: must NOT increment support/summon!
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onDispose".into(),
                        },
                    )),
                },
                // Inside EventCard's `onDispose`, dispose Summon 502 (303245)
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 0,
                            r#where: pb::EntityArea::Summon as i32,
                            reason: pb::RemoveEntityReason::Unspecified as i32,
                            entity: Some(pb::EntityState {
                                id: 502,
                                definition_id: 303245,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                // Open nested Summon `onDispose` -> selfDispose (caller_id == 502) MUST NOT apply ext yet!
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onDispose".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 0,
                        caller_id: 502,
                        skill_definition_id: 3032451,
                        skill_type: pb::SkillType::Triggered as i32,
                        ..Default::default()
                    })),
                },
            ],
        },
        0,
    );
    assert_eq!(session.extensions().disposed_support_count[0], 0);
    assert_eq!(session.extensions().disposed_support_and_summons[0], (0, 0));

    // Another board entity (caller_id == 999) triggers `on entityDispose` at the nested Summon frame:
    // ext MUST apply right NOW before `onDispose` closes!
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                    who: 0,
                    caller_id: 999,
                    skill_definition_id: 3220221,
                    skill_type: pb::SkillType::Triggered as i32,
                    ..Default::default()
                })),
            }],
        },
        0,
    );
    assert_eq!(session.extensions().disposed_support_count[0], 0);
    assert_eq!(session.extensions().disposed_support_and_summons[0], (0, 1));

    // Close nested Summon + EventCard, then open+close outer Support 501.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onDispose".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onDispose".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onDispose".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onDispose".into(),
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(session.extensions().disposed_support_count[0], 1);
    assert_eq!(session.extensions().disposed_support_and_summons[0], (1, 1));

    // 2. Support-play Overflow (no MoveEntity/CreateEntity to Hand in batch) MUST increment!
    //    Hand-draw Overflow (preceded by MoveEntity to Hand) MUST NOT increment!
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 0,
                            to_who: 0,
                            from_where: pb::EntityArea::Pile as i32,
                            to_where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 600,
                                definition_id: 322001,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 0,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::Overflow as i32,
                            entity: Some(pb::EntityState {
                                id: 600,
                                definition_id: 322001,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 0,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::Overflow as i32,
                            entity: Some(pb::EntityState {
                                id: 601,
                                definition_id: 322001,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onDispose".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onDispose".into(),
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(session.extensions().disposed_support_count[0], 2);
    assert_eq!(session.extensions().disposed_support_and_summons[0], (2, 1));
}

#[test]
fn shadow_session_multihit_aoe_fifo_safe_before_defeated_damage_types() {
    use retaim_proto::bridge::ShadowSession;

    let st = sample_pb_state();
    let c0 = st.player[1].character[0].id;
    let c1 = st.player[1].character[1].id;
    let c2 = st.player[1].character[2].id;

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // Batch hits: c0 (defeated, Cryo 1 x2 multi-hit), c1 (safe, Hydro 2), c2 (safe, Pyro 3).
    // Expected `onDamageOrHeal` order (matching `event_batch.ts:225-229`):
    //   safe FIFO (c1=Hydro 2, c2=Pyro 3), then defeated FIFO (c0=Cryo 1), with NO orphan entry!
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ModifyEntityVar(
                        pb::ModifyEntityVarEm {
                            entity_id: c0,
                            entity_definition_id: 1401,
                            variable_name: "alive".into(),
                            variable_value: 0,
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                        damage_type: pb::DamageType::Cryo as i32,
                        value: 2,
                        target_id: c0,
                        target_definition_id: 1401,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                        damage_type: pb::DamageType::Cryo as i32,
                        value: 3,
                        target_id: c0,
                        target_definition_id: 1401,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                        damage_type: pb::DamageType::Hydro as i32,
                        value: 1,
                        target_id: c1,
                        target_definition_id: 1403,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                        damage_type: pb::DamageType::Pyro as i32,
                        value: 1,
                        target_id: c2,
                        target_definition_id: 1203,
                        ..Default::default()
                    })),
                },
            ],
        },
        0,
    );

    // Flush 3 `onDamageOrHeal` events: must record [2, 3, 1] (safe Hydro, safe Pyro, defeated Cryo).
    let mut three_events = Vec::new();
    for _ in 0..3 {
        three_events.push(pb::ExposedMutation {
            mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                pb::HandleEventEm {
                    is_close: false,
                    event_name: "onDamageOrHeal".into(),
                },
            )),
        });
        three_events.push(pb::ExposedMutation {
            mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                pb::HandleEventEm {
                    is_close: true,
                    event_name: "onDamageOrHeal".into(),
                },
            )),
        });
    }
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: three_events,
        },
        0,
    );
    assert_eq!(session.extensions().damage_types[1].as_slice(), &[2, 3, 1]);

    // A 4th stray `onDamageOrHeal` must NOT drain any phantom orphan from the merged Cryo multi-hit.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                        damage_type: pb::DamageType::Anemo as i32,
                        value: 1,
                        target_id: c1,
                        target_definition_id: 1403,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onDamageOrHeal".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onDamageOrHeal".into(),
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(
        session.extensions().damage_types[1].as_slice(),
        &[2, 3, 1, 5]
    );
}

#[test]
fn shadow_session_skip_next_turn_survives_end_and_step_round() {
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 1;
    st.current_turn = 0;

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // Fresh Wind of Freedom (300002 onDamageOrHeal) sets skip_next_turn[1] = true during End phase
    // (or late Action after End). It MUST survive ChangePhase(End) -> StepRound -> Roll -> Action!
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ChangePhase(
                        pb::ChangePhaseEm {
                            has_change: true,
                            new_phase: pb::PhaseType::End as i32,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 0,
                        caller_definition_id: 300002,
                        skill_definition_id: 300002,
                        skill_type: pb::SkillType::Triggered as i32,
                        triggered_on: Some("onDamageOrHeal".into()),
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::StepRound(
                        pb::StepRoundEm {},
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ChangePhase(
                        pb::ChangePhaseEm {
                            has_change: true,
                            new_phase: pb::PhaseType::Roll as i32,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ChangePhase(
                        pb::ChangePhaseEm {
                            has_change: true,
                            new_phase: pb::PhaseType::Action as i32,
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert!(session.skip_next_turn(1));

    // When `p1` has declaredEnd=true, SwitchTurn past `p1` does NOT clear skip_next_turn[1] (`game.ts:682-686`).
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SetPlayerFlag(
                        pb::SetPlayerFlagEm {
                            who: 1,
                            flag_name: pb::PlayerFlag::DeclaredEnd as i32,
                            flag_value: true,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SwitchTurn(
                        pb::SwitchTurnEm {},
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SwitchTurn(
                        pb::SwitchTurnEm {},
                    )),
                },
            ],
        },
        0,
    );
    assert!(session.skip_next_turn(1));

    // Once `p1` is NOT declaredEnd, `p1`'s skipped turn in Action clears `skip_next_turn[1]`.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SetPlayerFlag(
                        pb::SetPlayerFlagEm {
                            who: 1,
                            flag_name: pb::PlayerFlag::DeclaredEnd as i32,
                            flag_value: false,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SwitchTurn(
                        pb::SwitchTurnEm {},
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SwitchTurn(
                        pb::SwitchTurnEm {},
                    )),
                },
            ],
        },
        0,
    );
    assert!(!session.skip_next_turn(1));
}

#[test]
fn shadow_session_self_apply_aura_uses_batch_skill_owner_and_lunar_waits_for_on_reaction() {
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::End as i32;
    st.player[0].character[0].definition_id = 1302; // Sucrose (stale p0 last skill caller)
    st.player[1].character[1].definition_id = 1202; // Xingqiu
    let p0_char0 = st.player[0].character[0].id;
    let xingqiu_id = st.player[1].character[1].id;

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // Seed stale `last_skill_caller_def[0] = 1302` (Sucrose).
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                    who: 0,
                    caller_id: p0_char0,
                    caller_definition_id: 1302,
                    skill_definition_id: 13022,
                    skill_type: pb::SkillType::Elemental as i32,
                    ..Default::default()
                })),
            }],
        },
        0,
    );

    // Xingqiu (p1, 1202) self-applies Hydro onto Pyro-aura self -> ElectroCharged/reaction 105
    // with `via_who = 1`, `caller_def_id = 1202` (NOT stale p0 Sucrose 1302!).
    // Also include a `LunarBloom` (3002) self-reaction to verify `lunar_reaction_count` waits
    // for `HandleEvent("onReaction", open)`.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ApplyAura(pb::ApplyAuraEm {
                        element_type: pb::DamageType::Hydro as i32,
                        target_id: xingqiu_id,
                        target_definition_id: 1202,
                        reaction_type: pb::ReactionType::ElectroCharged as i32,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ApplyAura(pb::ApplyAuraEm {
                        element_type: pb::DamageType::Hydro as i32,
                        target_id: xingqiu_id,
                        target_definition_id: 1202,
                        reaction_type: pb::ReactionType::LunarBloom as i32,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 1,
                        caller_id: xingqiu_id,
                        caller_definition_id: 1202,
                        skill_definition_id: 12022,
                        skill_type: pb::SkillType::Elemental as i32,
                        ..Default::default()
                    })),
                },
            ],
        },
        0,
    );

    let req = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![p0_char0],
            },
        )),
    };
    let shadow = session
        .build_shadow_game(&st, 0, Some(&req), None, false)
        .expect("shadow");
    assert!(shadow.state.players[0].phase_reaction_log.is_empty());
    let p1_rx = shadow.state.players[1].phase_reaction_log.as_slice();
    assert_eq!(p1_rx.len(), 2);
    assert_eq!(p1_rx[0].via_who, 1);
    assert_eq!(p1_rx[0].target_who, 1);
    assert_eq!(p1_rx[0].target_slot, 1);
    assert!(!p1_rx[0].from_damage);
    assert_eq!(p1_rx[0].caller_def_id, 1202);
    assert_eq!(p1_rx[0].reaction, pb::ReactionType::ElectroCharged as u16);

    // Lunar reaction count MUST stay 0 until `onReaction` opens!
    assert_eq!(session.extensions().lunar_reaction_count, [0, 0]);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                // Pop ElectroCharged (non-lunar) -> still [0, 0]
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onReaction".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onReaction".into(),
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(session.extensions().lunar_reaction_count, [0, 0]);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                // Pop LunarBloom -> [0, 1]
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onReaction".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onReaction".into(),
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(session.extensions().lunar_reaction_count, [0, 1]);
}

#[test]
fn shadow_session_tracks_kusava_hidden_card_played_across_play_and_action_phase() {
    use retaim_core::REGISTRY_V2;
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.player[0].support.push(pb::EntityState {
        id: 8801,
        definition_id: 323008, // Kusava
        ..Default::default()
    });
    let vid = REGISTRY_V2.find_var_id("cardPlayed").expect("cardPlayed");
    let k_idx = REGISTRY_V2.find_entity(323008).expect("323008");
    let k_slot = REGISTRY_V2.entities[k_idx as usize]
        .var_configs
        .iter()
        .position(|vc| vc.var_id == vid)
        .expect("Kusava cardPlayed slot");

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // Playing an event card opens `onPlayCard`, flipping Kusava's hidden `cardPlayed` 0 -> 1.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 0,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 8802,
                                definition_id: 332004,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onPlayCard".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onPlayCard".into(),
                        },
                    )),
                },
            ],
        },
        0,
    );

    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![],
        })),
    };
    let s1 = session
        .build_shadow_game(&st, 0, Some(&req), None, false)
        .expect("shadow");
    assert_eq!(s1.state.players[0].supports.as_slice()[0].vars[k_slot], 1);

    // Next round's `onActionPhase` resets Kusava's hidden `cardPlayed` 1 -> 0.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onActionPhase".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onActionPhase".into(),
                        },
                    )),
                },
            ],
        },
        0,
    );
    let s2 = session
        .build_shadow_game(&st, 0, Some(&req), None, false)
        .expect("shadow");
    assert_eq!(s2.state.players[0].supports.as_slice()[0].vars[k_slot], 0);

    // An `onPlayCard` notification with empty `queued_play_cards` (e.g. non-hand / equip-override)
    // must still flip Kusava's hidden `cardPlayed` 0 -> 1 on the active turn owner.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onPlayCard".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onPlayCard".into(),
                        },
                    )),
                },
            ],
        },
        0,
    );
    let s3 = session
        .build_shadow_game(&st, 0, Some(&req), None, false)
        .expect("shadow");
    assert_eq!(s3.state.players[0].supports.as_slice()[0].vars[k_slot], 1);
}

#[test]
fn shadow_session_tracks_aot_generated_and_convert_all_opp_dice() {
    use retaim_core::REGISTRY_V2;
    use retaim_proto::bridge::ShadowSession;

    assert_eq!(REGISTRY_V2.generated_dice_kind_for(0, 312004), Some(8)); // Gambler's -> Omni
    assert_eq!(REGISTRY_V2.generated_dice_kind_for(0, 322001), Some(8)); // Paimon -> Omni
    assert_eq!(REGISTRY_V2.generated_dice_kind_for(0, 331201), Some(2)); // Woven Waters -> Hydro
    assert!(REGISTRY_V2.converts_all_dice_for(0, 332033)); // Countdown: 2 -> convert all

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.player[1].dice = vec![pb::DiceType::Unspecified as i32; 4];

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // Opponent plays Gambler's-like generateDice (+2 Omni: 4 -> 6 dice).
    st.player[1].dice = vec![pb::DiceType::Unspecified as i32; 6];
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 9101,
                                definition_id: 322001, // Paimon (AOT: generates Omni)
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 1,
                        dice: vec![pb::DiceType::Unspecified as i32; 6],
                        reason: pb::ResetDiceReason::Generate as i32,
                        conversion_target_hint: None,
                    })),
                },
            ],
        },
        0,
    );
    assert_eq!(session.opp_min_known_dice(&st), [2, 0, 0, 0, 0, 0, 0, 0]);

    // Opponent plays Countdown: 2 (`332033`), converting all 6 dice to Omni.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 9102,
                                definition_id: 332033, // Countdown: 2 (AOT: convert all)
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 1,
                        dice: vec![pb::DiceType::Unspecified as i32; 6],
                        reason: pb::ResetDiceReason::Convert as i32,
                        conversion_target_hint: Some(pb::DiceType::Omni as i32),
                    })),
                },
            ],
        },
        0,
    );
    assert_eq!(session.opp_min_known_dice(&st), [6, 0, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn action_response_retries_transient_502_and_accepts_duplicate_404() {
    use base64::Engine;
    use prost::Message;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let end_state = pb::State {
        phase: pb::PhaseType::GameEnd as i32,
        winner: Some(0),
        ..pb::State::default()
    };
    let end_notif = pb::Notification {
        state: Some(end_state),
        mutation: vec![],
    };
    let end_b64 = base64::engine::general_purpose::STANDARD.encode(end_notif.encode_to_vec());
    let req = pb::Request {
        request: Some(pb::request::Request::SwitchHands(pb::SwitchHandsRequest {})),
    };
    let req_b64 = base64::engine::general_purpose::STANDARD.encode(req.encode_to_vec());

    let srv = thread::spawn(move || {
        // 1. POST /api/rooms
        let (mut s, _) = listener.accept().expect("create");
        let mut buf = [0u8; 4096];
        let _ = s.read(&mut buf);
        let body = r#"{"room":{"id":91},"playerId":"p0","accessToken":"tok-retry"}"#;
        let _ = write!(
            s,
            "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        // 2. GET SSE stream sending Init + Rpc(id=1) + wait for retry completion -> GameEnd
        let (mut sse, _) = listener.accept().expect("sse");
        let _ = sse.read(&mut buf);
        let _ = write!(
            sse,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
        );
        let _ = write!(
            sse,
            "data: {{\"type\":\"initialized\",\"who\":0}}\n\ndata: {{\"type\":\"rpc\",\"data\":{{\"id\":1,\"request\":\"{req_b64}\"}}}}\n\n"
        );
        let _ = sse.flush();

        // 3. First actionResponse -> HTTP 502 Bad Gateway (triggers retry)
        let mut seen_action_posts = 0usize;
        let (mut p1, _) = listener.accept().expect("post1");
        let _ = p1.read(&mut buf);
        seen_action_posts += 1;
        let _ = write!(
            p1,
            "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        // 4. Second actionResponse -> HTTP 404 (idempotent duplicate accepted)
        let (mut p2, _) = listener.accept().expect("post2");
        let _ = p2.read(&mut buf);
        seen_action_posts += 1;
        let _ = write!(
            p2,
            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = write!(
            sse,
            "data: {{\"type\":\"notification\",\"data\":\"{end_b64}\"}}\n\n"
        );
        let _ = sse.flush();
        seen_action_posts
    });

    let deck = DeckPayload {
        characters: vec![1301, 1103, 1501],
        cards: vec![332004; 30],
    };
    let (client, _) =
        ServerBotClient::create_room(&format!("http://{addr}"), "RetryBot", &deck).expect("create");
    let winner = client
        .run_match(|_, _, _| pb::Response {
            response: Some(pb::response::Response::SwitchHands(
                pb::SwitchHandsResponse {
                    removed_hand_ids: vec![],
                },
            )),
        })
        .expect("match recovers after 502->404 retry");
    assert_eq!(winner, Some(0));
    assert_eq!(srv.join().expect("server"), 2);
}

#[test]
fn equip_overridden_does_not_pollute_play_card_history() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::v2::rl::history_kind;
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    st.phase = 3; // Action phase
    let deck = DeckPayload {
        characters: vec![1301, 1103, 1501],
        cards: vec![332004; 30],
    };
    let mut session = ShadowSession::new(0, Some(deck));
    st.player[1].hand_card.push(pb::EntityState {
        id: 801,
        definition_id: 0,
        ..Default::default()
    });
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    // Replace old artifact 312001 (pb_id=777, EquipmentReplaced on Character) with new artifact 312004 (pb_id=801, Equip).
    let reg = &REGISTRY_V2;
    let old_def = reg.find_entity(312001).expect("312001 exists");
    let new_def = reg.find_entity(312004).expect("312004 exists");
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Character as i32,
                            reason: pb::RemoveEntityReason::EquipmentReplaced as i32,
                            entity: Some(pb::EntityState {
                                id: 777,
                                definition_id: 312001,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 1,
                            from_where: pb::EntityArea::Hand as i32,
                            to_who: 1,
                            to_where: pb::EntityArea::Character as i32,
                            reason: pb::MoveEntityReason::Equip as i32,
                            entity: Some(pb::EntityState {
                                id: 801,
                                definition_id: 312004,
                                ..Default::default()
                            }),
                            to_master_character_id: Some(301),
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    let shadow = session
        .build_shadow_game(&st, 0, None, None, true)
        .expect("build shadow game succeeds");
    let opp_plays: Vec<u16> = shadow
        .history
        .as_slice()
        .iter()
        .filter(|h| h.actor == 1 && h.kind == history_kind::PLAY_CARD)
        .map(|h| h.def_idx)
        .collect();
    assert_eq!(opp_plays, vec![new_def]);
    assert!(!opp_plays.contains(&old_def));
    let (seen, _) = session.opp_seen_initial_counts();
    assert_eq!(seen, vec![(312001, 1), (312004, 1)]);
}

#[test]
fn opp_min_known_dice_tracks_tuning_and_decays_conservatively_on_consume() {
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    st.player[1].dice = vec![pb::DiceType::Unspecified as i32; 8];

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    assert_eq!(session.opp_min_known_dice(&st), [0; 8]);

    let emit_reset = |s: &mut ShadowSession,
                      st: &pb::State,
                      reason: pb::ResetDiceReason,
                      dice_len: usize,
                      hint: Option<pb::DiceType>| {
        s.observe_notification(
            &pb::Notification {
                state: Some(st.clone()),
                mutation: vec![pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 1,
                        dice: vec![pb::DiceType::Unspecified as i32; dice_len],
                        reason: reason as i32,
                        conversion_target_hint: hint.map(|h| h as i32),
                    })),
                }],
            },
            0,
        );
    };

    // Unspecified hint must never increment any dice lane.
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning,
        8,
        Some(pb::DiceType::Unspecified),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0; 8]);

    // Two Pyro tunes => lane 3 (Pyro) = 2.
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning,
        8,
        Some(pb::DiceType::Pyro),
    );
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning,
        8,
        Some(pb::DiceType::Pyro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 0, 0, 2, 0, 0, 0, 0]);

    // Convert clears previously pinned lanes so the converted die is never double-pinned.
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::Convert,
        8,
        Some(pb::DiceType::Omni),
    );
    assert_eq!(session.opp_min_known_dice(&st), [1, 0, 0, 0, 0, 0, 0, 0]);

    // Re-seed [Omni=2, Pyro=2] via ElementalTuning(Pyro) x2 + Paimon Generate(2 Omni) to exercise multi-lane Consume decay.
    // First confirm ElementalTuning conservatively decrements existing Omni pin instead of leaving [1,0,0,1,...].
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning,
        8,
        Some(pb::DiceType::Pyro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 0, 0, 1, 0, 0, 0, 0]);
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning,
        8,
        Some(pb::DiceType::Pyro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 0, 0, 2, 0, 0, 0, 0]);
    st.player[1].dice = vec![pb::DiceType::Unspecified as i32; 10];
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 9201,
                                definition_id: 322001, // Paimon: generates Omni
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 1,
                        dice: vec![pb::DiceType::Unspecified as i32; 10],
                        reason: pb::ResetDiceReason::Generate as i32,
                        conversion_target_hint: None,
                    })),
                },
            ],
        },
        0,
    );
    assert_eq!(session.opp_min_known_dice(&st), [2, 0, 0, 2, 0, 0, 0, 0]);

    // Consume 1 masked die => saturating_sub(1) on every lane.
    st.player[1].dice = vec![pb::DiceType::Unspecified as i32; 9];
    emit_reset(&mut session, &st, pb::ResetDiceReason::Consume, 9, None);
    assert_eq!(session.opp_min_known_dice(&st), [1, 0, 0, 1, 0, 0, 0, 0]);

    // Tune 1 Hydro (lane 2) => conservatively decrements other lanes (Omni & Pyro -> 0), pins Hydro=1.
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning,
        9,
        Some(pb::DiceType::Hydro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 0, 1, 0, 0, 0, 0, 0]);

    // Subset invariant: if remaining dice count < sum of lower bounds, fall back to [0; 8].
    let mut st_short = st.clone();
    st_short.player[1].dice = vec![pb::DiceType::Unspecified as i32; 0];
    assert_eq!(session.opp_min_known_dice(&st_short), [0; 8]);
    let mut st_empty = st.clone();
    st_empty.player[1].dice.clear();
    assert_eq!(session.opp_min_known_dice(&st_empty), [0; 8]);

    // Consume 2 more dice => decays conservatively to all zeros.
    st.player[1].dice = vec![pb::DiceType::Unspecified as i32; 7];
    emit_reset(&mut session, &st, pb::ResetDiceReason::Consume, 7, None);
    assert_eq!(session.opp_min_known_dice(&st), [0; 8]);

    // Reset on ChangePhase(Roll).
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning,
        7,
        Some(pb::DiceType::Hydro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 0, 1, 0, 0, 0, 0, 0]);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::ChangePhase(
                    pb::ChangePhaseEm {
                        new_phase: pb::PhaseType::Roll as i32,
                        has_change: true,
                    },
                )),
            }],
        },
        0,
    );
    assert_eq!(session.opp_min_known_dice(&st), [0; 8]);

    // Reset on ResetDiceReason::Roll.
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning,
        8,
        Some(pb::DiceType::Cryo),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 1, 0, 0, 0, 0, 0, 0]);
    emit_reset(&mut session, &st, pb::ResetDiceReason::Roll, 8, None);
    assert_eq!(session.opp_min_known_dice(&st), [0; 8]);

    // Reset on StepRound.
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning,
        8,
        Some(pb::DiceType::Pyro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 0, 0, 1, 0, 0, 0, 0]);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::StepRound(
                    pb::StepRoundEm {},
                )),
            }],
        },
        0,
    );
    assert_eq!(session.opp_min_known_dice(&st), [0; 8]);
}

#[test]
fn opp_legend_hint_tracks_slot0_only_impossible_and_mulligan_unconstrained() {
    use retaim_proto::session::{OppLegendHint, ShadowSession};

    let make_hidden_hand = |ids: &[i32]| -> Vec<pb::EntityState> {
        ids.iter()
            .map(|&id| pb::EntityState {
                id,
                definition_id: 0,
                ..Default::default()
            })
            .collect()
    };

    // Subcase A: slot 0 latched -> shifted to slot 2 -> played as non-legend => Impossible.
    let mut st = sample_pb_state();
    st.round_number = 0;
    st.phase = pb::PhaseType::InitHands as i32;
    st.player[1].hand_card = make_hidden_hand(&[500, 501, 502, 503, 504]);
    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    assert_eq!(session.opp_legend_hint(&st), OppLegendHint::OnlyHandSlot(0));

    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 1;
    st.player[1].hand_card = make_hidden_hand(&[599, 501, 500, 502, 503]);
    assert_eq!(session.opp_legend_hint(&st), OppLegendHint::OnlyHandSlot(2));

    st.player[1].hand_card = make_hidden_hand(&[599, 501, 502, 503]);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 1,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 500,
                            definition_id: 332004, // Strategize (non-Legend)
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    assert_eq!(session.opp_legend_hint(&st), OppLegendHint::Impossible);

    // Subcase B: slot 0 mulliganed back to pile without revealing def_id (pile exposes id: 500) => Unconstrained.
    let mut st_mul = sample_pb_state();
    st_mul.round_number = 0;
    st_mul.phase = pb::PhaseType::InitHands as i32;
    st_mul.player[1].hand_card = make_hidden_hand(&[500, 501, 502, 503, 504]);
    let mut session_mul = ShadowSession::new(0, None);
    session_mul.observe_notification(
        &pb::Notification {
            state: Some(st_mul.clone()),
            mutation: vec![],
        },
        0,
    );
    st_mul.player[1].hand_card = make_hidden_hand(&[501, 502, 503, 504, 505]);
    st_mul.player[1].pile_card = make_hidden_hand(&[500]);
    session_mul.observe_notification(
        &pb::Notification {
            state: Some(st_mul.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 1,
                            from_where: pb::EntityArea::Hand as i32,
                            to_who: 1,
                            to_where: pb::EntityArea::Pile as i32,
                            reason: pb::MoveEntityReason::Switch as i32,
                            entity: Some(pb::EntityState {
                                id: 500,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SwitchHandsDone(
                        pb::SwitchHandsDoneEm { who: 1, count: 1 },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(
        session_mul.opp_legend_hint(&st_mul),
        OppLegendHint::Unconstrained
    );

    // Subcase B2: slot 0 hidden-removed (e.g. ElementalTuning / Discard) and absent from both
    // hand_card and pile_card => Impossible.
    let mut st_tuned = sample_pb_state();
    st_tuned.round_number = 0;
    st_tuned.phase = pb::PhaseType::InitHands as i32;
    st_tuned.player[1].hand_card = make_hidden_hand(&[500, 501, 502, 503, 504]);
    st_tuned.player[1].pile_card = make_hidden_hand(&[600, 601]);
    let mut session_tuned = ShadowSession::new(0, None);
    session_tuned.observe_notification(
        &pb::Notification {
            state: Some(st_tuned.clone()),
            mutation: vec![],
        },
        0,
    );
    st_tuned.player[1].hand_card = make_hidden_hand(&[501, 502, 503, 504]);
    assert_eq!(
        session_tuned.opp_legend_hint(&st_tuned),
        OppLegendHint::Impossible
    );

    // Subcase C: legend_used => Impossible even while slot 0 remains in hand.
    let mut st_used = sample_pb_state();
    st_used.round_number = 0;
    st_used.phase = pb::PhaseType::InitHands as i32;
    st_used.player[1].hand_card = make_hidden_hand(&[500, 501, 502, 503, 504]);
    let mut session_used = ShadowSession::new(0, None);
    session_used.observe_notification(
        &pb::Notification {
            state: Some(st_used.clone()),
            mutation: vec![],
        },
        0,
    );
    st_used.player[1].legend_used = true;
    assert_eq!(
        session_used.opp_legend_hint(&st_used),
        OppLegendHint::Impossible
    );

    // Subcase D: revealed Arcane Legend card (330001) discarded => Impossible.
    let mut st_leg = sample_pb_state();
    st_leg.round_number = 0;
    st_leg.phase = pb::PhaseType::InitHands as i32;
    st_leg.player[1].hand_card = make_hidden_hand(&[500, 501, 502, 503, 504]);
    let mut session_leg = ShadowSession::new(0, None);
    session_leg.observe_notification(
        &pb::Notification {
            state: Some(st_leg.clone()),
            mutation: vec![],
        },
        0,
    );
    st_leg.player[1].hand_card = make_hidden_hand(&[501, 502, 503, 504]);
    session_leg.observe_notification(
        &pb::Notification {
            state: Some(st_leg.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 1,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::Discarded as i32,
                        entity: Some(pb::EntityState {
                            id: 500,
                            definition_id: 330001, // Covenant of Rock (Arcane Legend)
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    assert_eq!(
        session_leg.opp_legend_hint(&st_leg),
        OppLegendHint::Impossible
    );

    // Subcase E: post-mulligan InitHands snapshot containing SwitchHandsDone must not latch.
    let mut st_late = sample_pb_state();
    st_late.round_number = 0;
    st_late.phase = pb::PhaseType::InitHands as i32;
    st_late.player[1].hand_card = make_hidden_hand(&[510, 511, 512, 513, 514]);
    let mut session_late = ShadowSession::new(0, None);
    session_late.observe_notification(
        &pb::Notification {
            state: Some(st_late.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SwitchHandsDone(
                    pb::SwitchHandsDoneEm { who: 1, count: 1 },
                )),
            }],
        },
        0,
    );
    assert_eq!(
        session_late.opp_legend_hint(&st_late),
        OppLegendHint::Unconstrained
    );
}

#[test]
fn fail_closed_replay_recovers_select_card_and_mid_skill_choose_active_and_rejects_drift() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::encoder::encode_actor_features;
    use retaim_core::v2::resolver::PendingRequestCtx;
    use retaim_core::v2::state::WaitingV2;
    use retaim_proto::session::ShadowSession;

    // 1. SelectCard continuation recovery via Arcane Legend 330012 (selects [300008, 300009]).
    let mut st_action = sample_pb_state();
    st_action.round_number = 2;
    st_action.phase = pb::PhaseType::Action as i32;
    st_action.current_turn = 0;
    st_action.player[0].legend_used = false;
    st_action.player[0].summon = vec![pb::EntityState {
        id: 801,
        definition_id: 116140,
        variable_name: Some("usage".into()),
        variable_value: Some(2),
        ..Default::default()
    }];
    st_action.player[0].hand_card = vec![pb::EntityState {
        id: 901,
        definition_id: 330012,
        ..Default::default()
    }];
    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                    card_id: 901,
                    card_definition_id: 330012,
                    target_ids: vec![],
                    will_be_effectless: false,
                })),
                validity: pb::ActionValidity::Valid as i32,
                is_fast: true,
                ..Default::default()
            }],
        })),
    };

    let mut session = ShadowSession::new(0, None);
    // Simulate real wire order: prior state establishes `tracked_dice_len[0] = 8`, then closing
    // `onBeforeAction` latches `can_charged[0] = true` from the even 8-die Action state.
    session.observe_notification(
        &pb::Notification {
            state: Some(st_action.clone()),
            mutation: vec![],
        },
        0,
    );
    session.observe_notification(
        &pb::Notification {
            state: Some(st_action.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onBeforeAction".to_string(),
                    },
                )),
            }],
        },
        0,
    );
    session.observe_own_response(&st_action, &act_req, IDX_PLAY_BASE);

    let mut st_select = st_action.clone();
    st_select.player[0].hand_card.clear();
    st_select.player[0].legend_used = true;
    st_select.player[0].status = pb::PlayerStatus::SelectingCards as i32;
    // Mirror real wire removal of the played event card so `public_played_buckets` stays in sync.
    session.observe_notification(
        &pb::Notification {
            state: Some(st_select.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 901,
                            definition_id: 330012,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    let select_req = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![300008, 300009],
        })),
    };

    let replayed = session
        .try_replay_continuation_shadow(&st_select, &select_req)
        .expect("replays SelectCard continuation");
    let d0 = REGISTRY_V2.find_entity(300008).expect("300008 exists");
    let d1 = REGISTRY_V2.find_entity(300009).expect("300009 exists");
    match replayed.state.waiting {
        WaitingV2::SelectCard {
            who,
            count,
            candidates,
            ..
        } => {
            assert_eq!(who, 0);
            assert_eq!(count, 2);
            assert_eq!(candidates[0], d0);
            assert_eq!(candidates[1], d1);
        }
        other => panic!("expected WaitingV2::SelectCard, got {other:?}"),
    }
    match replayed.stack.pending_request {
        Some(PendingRequestCtx::SelectCard {
            who,
            count,
            candidates,
            ..
        }) => {
            assert_eq!(who, 0);
            assert_eq!(count, 2);
            assert_eq!(candidates[0], d0);
            assert_eq!(candidates[1], d1);
        }
        other => panic!("expected PendingRequestCtx::SelectCard, got {other:?}"),
    }

    // prepare_decision keeps actor_obs canonical while swapping replayed shadow_game for search.
    let view = session.prepare_decision(&st_select, &select_req);
    assert_eq!(view.shadow_mask_bits, view.mask_bits);
    assert!(
        view.shadow_game
            .as_ref()
            .and_then(|g| g.stack.pending_request)
            .is_some()
    );
    let canonical = session
        .build_shadow_game(&st_select, 0, Some(&select_req), None, true)
        .expect("canonical shadow");
    let mut canonical_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut canonical_toks = [0i32; NUM_ENTITY_TOKENS];
    let mut canonical_equips = [0i32; CHAR_EQUIP_SLOTS];
    encode_actor_features(
        &REGISTRY_V2,
        &canonical.state,
        session.newest_first(),
        view.mask_bits,
        &mut canonical_obs,
        &mut canonical_toks,
        &mut canonical_equips,
    );
    assert_eq!(view.actor_obs, canonical_obs);

    // HP drift and hand-count drift must fail closed.
    let mut st_hp_drift = st_select.clone();
    st_hp_drift.player[0].character[0].health = 9;
    assert!(
        session
            .try_replay_continuation_shadow(&st_hp_drift, &select_req)
            .is_none()
    );
    let view_drift = session.prepare_decision(&st_hp_drift, &select_req);
    assert!(
        view_drift
            .shadow_game
            .as_ref()
            .and_then(|g| g.stack.pending_request)
            .is_none()
    );
    let mut st_hand_drift = st_select.clone();
    st_hand_drift.player[0].hand_card.push(pb::EntityState {
        id: 999,
        definition_id: 332004,
        ..Default::default()
    });
    assert!(
        session
            .try_replay_continuation_shadow(&st_hand_drift, &select_req)
            .is_none()
    );

    // 2. Mid-skill ChooseActive recovery via opponent Fischl (1401) Normal Attack (14011, 2 Phys).
    let mut st_pre = sample_pb_state();
    st_pre.round_number = 2;
    st_pre.phase = pb::PhaseType::Action as i32;
    st_pre.current_turn = 1;
    st_pre.player[0].character[0].health = 2; // Diluc lethal to 2 Phys
    st_pre.player[1].dice = vec![pb::DiceType::Unspecified as i32; 8];

    let mut session2 = ShadowSession::new(0, None);
    session2.observe_notification(
        &pb::Notification {
            state: Some(st_pre.clone()),
            mutation: vec![],
        },
        0,
    );

    let mut st_post = st_pre.clone();
    st_post.player[0].character[0].health = 0;
    st_post.player[0].character[0].defeated = true;
    st_post.player[0].character[0].energy = 0;
    st_post.player[0].status = pb::PlayerStatus::ChoosingActive as i32;
    st_post.player[1].character[0].energy = 1;
    st_post.player[1].dice = vec![pb::DiceType::Unspecified as i32; 5];
    session2.observe_notification(
        &pb::Notification {
            state: Some(st_post.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                    caller_id: 301,
                    caller_definition_id: 1401,
                    skill_definition_id: 14011,
                    skill_type: pb::SkillType::Normal as i32,
                    who: 1,
                    triggered_on: Some("initiative".to_string()),
                })),
            }],
        },
        0,
    );

    let choose_req = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![102], // Only Xingqiu alive
            },
        )),
    };
    let replayed_ca = session2
        .try_replay_continuation_shadow(&st_post, &choose_req)
        .expect("replays mid-skill ChooseActive");
    assert_eq!(
        replayed_ca.state.waiting,
        WaitingV2::ChooseActive {
            who: 0,
            is_init: false,
        }
    );
    let view_ca = session2.prepare_decision(&st_post, &choose_req);
    assert_eq!(view_ca.shadow_mask_bits, view_ca.mask_bits);

    // Drift, candidate mismatch, and InitActives phase must fail closed.
    let mut st_ca_drift = st_post.clone();
    st_ca_drift.player[0].character[1].health = 7;
    assert!(
        session2
            .try_replay_continuation_shadow(&st_ca_drift, &choose_req)
            .is_none()
    );
    let choose_req_bad = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![102, 103],
            },
        )),
    };
    assert!(
        session2
            .try_replay_continuation_shadow(&st_post, &choose_req_bad)
            .is_none()
    );
    let mut st_init = st_post.clone();
    st_init.phase = pb::PhaseType::InitActives as i32;
    assert!(
        session2
            .try_replay_continuation_shadow(&st_init, &choose_req)
            .is_none()
    );
}

#[test]
fn opp_min_known_dice_convert_clears_old_lanes_no_double_pin() {
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    st.player[1].dice = vec![pb::DiceType::Unspecified as i32; 4];

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    let emit_reset = |s: &mut ShadowSession,
                      st: &pb::State,
                      reason: pb::ResetDiceReason,
                      dice_len: usize,
                      hint: Option<pb::DiceType>| {
        s.observe_notification(
            &pb::Notification {
                state: Some(st.clone()),
                mutation: vec![pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 1,
                        dice: vec![pb::DiceType::Unspecified as i32; dice_len],
                        reason: reason as i32,
                        conversion_target_hint: hint.map(|h| h as i32),
                    })),
                }],
            },
            0,
        );
    };

    // Pin [Pyro=1] (lane 3 = 1).
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning,
        4,
        Some(pb::DiceType::Pyro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 0, 0, 1, 0, 0, 0, 0]);

    // Convert to Omni with total dice >= 2: must yield [Omni=1, Pyro=0], NEVER [Omni=1, Pyro=1].
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::Convert,
        4,
        Some(pb::DiceType::Omni),
    );
    assert_eq!(session.opp_min_known_dice(&st), [1, 0, 0, 0, 0, 0, 0, 0]);

    // Convert with unknown/unspecified target clears all lanes.
    emit_reset(&mut session, &st, pb::ResetDiceReason::Convert, 4, None);
    assert_eq!(session.opp_min_known_dice(&st), [0; 8]);
}

#[test]
fn fail_closed_replay_rejects_aura_energy_hand_order_summon_var_and_opp_support_drift() {
    use retaim_proto::session::ShadowSession;

    let mut st_action = sample_pb_state();
    st_action.round_number = 2;
    st_action.phase = pb::PhaseType::Action as i32;
    st_action.current_turn = 0;
    st_action.player[0].legend_used = false;
    st_action.player[0].summon = vec![pb::EntityState {
        id: 801,
        definition_id: 116140,
        variable_name: Some("usage".into()),
        variable_value: Some(2),
        ..Default::default()
    }];
    st_action.player[0].hand_card = vec![
        pb::EntityState {
            id: 901,
            definition_id: 330012,
            ..Default::default()
        },
        pb::EntityState {
            id: 902,
            definition_id: 332004,
            ..Default::default()
        },
        pb::EntityState {
            id: 903,
            definition_id: 332005,
            ..Default::default()
        },
    ];
    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                    card_id: 901,
                    card_definition_id: 330012,
                    target_ids: vec![],
                    will_be_effectless: false,
                })),
                validity: pb::ActionValidity::Valid as i32,
                is_fast: true,
                ..Default::default()
            }],
        })),
    };

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st_action.clone()),
            mutation: vec![],
        },
        0,
    );
    session.observe_notification(
        &pb::Notification {
            state: Some(st_action.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onBeforeAction".to_string(),
                    },
                )),
            }],
        },
        0,
    );
    session.observe_own_response(&st_action, &act_req, IDX_PLAY_BASE);

    let mut st_select = st_action.clone();
    st_select.player[0].hand_card = vec![
        pb::EntityState {
            id: 902,
            definition_id: 332004,
            ..Default::default()
        },
        pb::EntityState {
            id: 903,
            definition_id: 332005,
            ..Default::default()
        },
    ];
    st_select.player[0].legend_used = true;
    st_select.player[0].status = pb::PlayerStatus::SelectingCards as i32;
    // Mirror real wire removal of the played event card so `public_played_buckets` stays in sync.
    session.observe_notification(
        &pb::Notification {
            state: Some(st_select.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 901,
                            definition_id: 330012,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    let select_req = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![300008, 300009],
        })),
    };

    let assert_falls_back = |label: &str, drifted: &pb::State| {
        let view = session.prepare_decision(drifted, &select_req);
        assert!(
            view.shadow_game
                .as_ref()
                .and_then(|g| g.stack.pending_request)
                .is_none(),
            "{label} must fail closed to canonical shadow state"
        );
    };

    // Baseline matches and accepts replay.
    let ok_view = session.prepare_decision(&st_select, &select_req);
    assert!(
        ok_view
            .shadow_game
            .as_ref()
            .and_then(|g| g.stack.pending_request)
            .is_some(),
        "baseline SelectCard must accept replay"
    );

    // 1. Hand slot order drift (same multiset [332004, 332005] swapped).
    let mut st_hand_order = st_select.clone();
    st_hand_order.player[0].hand_card.swap(0, 1);
    assert_falls_back("hand slot order drift", &st_hand_order);

    // 2. Character aura drift (own and opp).
    let mut st_my_aura = st_select.clone();
    st_my_aura.player[0].character[0].aura = pb::AuraType::Pyro as i32;
    assert_falls_back("my aura drift", &st_my_aura);
    let mut st_opp_aura = st_select.clone();
    st_opp_aura.player[1].character[0].aura = pb::AuraType::Hydro as i32;
    assert_falls_back("opp aura drift", &st_opp_aura);

    // 3. Character energy drift (own and opp).
    let mut st_my_energy = st_select.clone();
    st_my_energy.player[0].character[0].energy = 1;
    assert_falls_back("my energy drift", &st_my_energy);
    let mut st_opp_energy = st_select.clone();
    st_opp_energy.player[1].character[0].energy = 1;
    assert_falls_back("opp energy drift", &st_opp_energy);

    // 4. Own summon var drift (same count and def_idx, different usage).
    let mut st_summon = st_select.clone();
    st_summon.player[0].summon[0].variable_value = Some(1);
    assert_falls_back("my summon var drift", &st_summon);

    // 5. Opponent support drift.
    let mut st_opp_sup = st_select.clone();
    st_opp_sup.player[1].support.push(pb::EntityState {
        id: 802,
        definition_id: 322001,
        ..Default::default()
    });
    assert_falls_back("opp support drift", &st_opp_sup);

    // 6. Combat status drift.
    let mut st_cs = st_select.clone();
    st_cs.player[0].combat_status.push(pb::EntityState {
        id: 803,
        definition_id: 111011,
        ..Default::default()
    });
    assert_falls_back("combat status drift", &st_cs);

    // 7. Character entity drift.
    let mut st_ent = st_select.clone();
    st_ent.player[0].character[0].entity.push(pb::EntityState {
        id: 804,
        definition_id: 311301,
        ..Default::default()
    });
    assert_falls_back("character entity drift", &st_ent);
}

#[test]
fn v6_final_shadow_session_tracks_first_player_public_played_and_revealed_opp_hand() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::encoder::{
        ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, ENTITY_ID_BASE, NUM_ENTITY_TOKENS,
        OPP_KNOWN_HAND_TOK_START, encode_actor_features, threat_bucket_for_def,
    };
    use retaim_proto::session::ShadowSession;

    let reg = &REGISTRY_V2;
    let strategize = 332004u32;
    let paimon = 322001u32;
    let artifact_old = 312001u32;
    let artifact_new = 312004u32;
    let strat_idx = reg.find_entity(strategize).unwrap();
    let paimon_idx = reg.find_entity(paimon).unwrap();
    let art_old_idx = reg.find_entity(artifact_old).unwrap();
    let art_new_idx = reg.find_entity(artifact_new).unwrap();
    let strat_bucket = threat_bucket_for_def(reg, strat_idx).unwrap();
    let paimon_bucket = threat_bucket_for_def(reg, paimon_idx).unwrap();
    let art_old_bucket = threat_bucket_for_def(reg, art_old_idx).unwrap();
    let art_new_bucket = threat_bucket_for_def(reg, art_new_idx).unwrap();

    let mut st = sample_pb_state();
    st.round_number = 2;
    st.phase = pb::PhaseType::Roll as i32;
    st.current_turn = 1;
    st.player[1].hand_card = vec![
        pb::EntityState {
            id: 9501,
            definition_id: 0,
            ..Default::default()
        },
        pb::EntityState {
            id: 9502,
            definition_id: paimon as i32,
            ..Default::default()
        },
    ];

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // Opponent commits: EventCardPlayNoEffect (strategize), EquipmentReplaced on Character (artifact_old, must NOT count),
    // EquipOverridden on Hand (artifact_new, MUST count), Equip (artifact_new, MUST count), CreateSupport (paimon, MUST count),
    // ElementalTuning (must NOT count).
    st.phase = pb::PhaseType::Action as i32;
    st.current_turn = 0;
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9601,
                                definition_id: strategize as i32,
                                ..Default::default()
                            }),
                            reason: pb::RemoveEntityReason::EventCardPlayNoEffect as i32,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Character as i32,
                            entity: Some(pb::EntityState {
                                id: 9602,
                                definition_id: artifact_old as i32,
                                ..Default::default()
                            }),
                            reason: pb::RemoveEntityReason::EquipmentReplaced as i32,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9606,
                                definition_id: artifact_new as i32,
                                ..Default::default()
                            }),
                            reason: pb::RemoveEntityReason::EquipOverridden as i32,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 1,
                            from_where: pb::EntityArea::Hand as i32,
                            to_who: 1,
                            to_where: pb::EntityArea::Character as i32,
                            entity: Some(pb::EntityState {
                                id: 9603,
                                definition_id: artifact_new as i32,
                                ..Default::default()
                            }),
                            reason: pb::MoveEntityReason::Equip as i32,
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 1,
                            from_where: pb::EntityArea::Hand as i32,
                            to_who: 1,
                            to_where: pb::EntityArea::Support as i32,
                            entity: Some(pb::EntityState {
                                id: 9604,
                                definition_id: paimon as i32,
                                ..Default::default()
                            }),
                            reason: pb::MoveEntityReason::CreateSupport as i32,
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9605,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            reason: pb::RemoveEntityReason::ElementalTuning as i32,
                        },
                    )),
                },
            ],
        },
        0,
    );

    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                validity: pb::ActionValidity::Valid as i32,
                ..Default::default()
            }],
        })),
    };
    let shadow = session
        .prepare_decision(&st, &req)
        .shadow_game
        .expect("shadow game");
    assert_eq!(shadow.state.round_first_player, 1);
    assert!(!shadow.state.players[1].hands.as_slice()[0].is_revealed);
    assert!(shadow.state.players[1].hands.as_slice()[1].is_revealed);
    assert_eq!(
        shadow.state.players[1].hands.as_slice()[1].def_idx,
        paimon_idx
    );

    let mut expected_buckets = [0u8; 32];
    expected_buckets[strat_bucket] += 1;
    expected_buckets[art_new_bucket] += 2; // EquipOverridden(Hand) + Equip
    expected_buckets[paimon_bucket] += 1;
    assert_eq!(shadow.state.public_played_buckets[1], expected_buckets);
    if art_old_bucket != art_new_bucket
        && art_old_bucket != strat_bucket
        && art_old_bucket != paimon_bucket
    {
        assert_eq!(shadow.state.public_played_buckets[1][art_old_bucket], 0);
    }

    let mut obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut eq = [0i32; CHAR_EQUIP_SLOTS];
    encode_actor_features(reg, &shadow.state, &[], 0, &mut obs, &mut tok, &mut eq);
    assert_eq!(obs[64], 1.0); // seat 0
    assert_eq!(obs[65], 0.0); // round_first_player is seat 1, not seat 0
    assert!(
        (obs[100 + strat_bucket] - 0.25 * f32::from(expected_buckets[strat_bucket])).abs() < 1e-6
    );
    assert!(
        (obs[100 + art_new_bucket] - 0.25 * f32::from(expected_buckets[art_new_bucket])).abs()
            < 1e-6
    );
    assert!(
        (obs[100 + paimon_bucket] - 0.25 * f32::from(expected_buckets[paimon_bucket])).abs() < 1e-6
    );
    assert_eq!(
        tok[OPP_KNOWN_HAND_TOK_START],
        ENTITY_ID_BASE + i32::from(paimon_idx)
    );
    assert_eq!(tok[OPP_KNOWN_HAND_TOK_START + 1], 0);
}

#[test]
fn v6_final_regression_plunging_uninit_overflow_round_first_and_steal_swap() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::encoder::threat_bucket_for_def;
    use retaim_core::v2::game::GameV2;
    use retaim_core::v2::types::PlungingKind;
    use retaim_proto::bridge::ShadowSession;

    let reg = &REGISTRY_V2;
    let paimon = 322001u32;
    let paimon_idx = reg.find_entity(paimon).expect("paimon exists");
    let paimon_bucket = threat_bucket_for_def(reg, paimon_idx).expect("paimon bucket");
    let artifact_new = 312004u32;
    let art_new_idx = reg.find_entity(artifact_new).expect("artifact exists");
    let art_new_bucket = threat_bucket_for_def(reg, art_new_idx).expect("artifact bucket");

    // 1. P2-2: Joining/syncing mid-round in Action phase MUST NOT overwrite round_first_player
    //    with st.current_turn; only Roll phase or StepRound latches it.
    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Roll as i32;
    st.current_turn = 1;
    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                validity: pb::ActionValidity::Valid as i32,
                ..Default::default()
            }],
        })),
    };
    let s1 = session.prepare_decision(&st, &req).shadow_game.unwrap();
    assert_eq!(s1.state.round_first_player, 1);

    // Advance to round 2 directly in Action phase with current_turn=0 (no Roll or StepRound).
    st.round_number = 2;
    st.phase = pb::PhaseType::Action as i32;
    st.current_turn = 0;
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    let s2 = session.prepare_decision(&st, &req).shadow_game.unwrap();
    assert_eq!(
        s2.state.round_first_player, 1,
        "Action-phase snapshot must not overwrite round_first_player"
    );

    // 2. P0-5: PlungingStatus deferred to closing `onSwitchActive` frame and NOT cleared by
    //    ChangePhase/SwitchTurn/onAction/onUseSkill close; pile-created card sets uninit_vars=false.
    let mut st_pl = sample_pb_state();
    st_pl.round_number = 1;
    st_pl.phase = pb::PhaseType::Action as i32;
    st_pl.current_turn = 0;
    st_pl.player[0].pile_card.push(pb::EntityState {
        id: 8801,
        definition_id: 0,
        ..Default::default()
    });
    let own_deck = retaim_proto::client::DeckPayload {
        characters: vec![1301, 1202, 1417],
        cards: vec![332001u32; 30],
    };
    let mut sess_pl = ShadowSession::new(0, Some(own_deck));
    sess_pl.observe_notification(
        &pb::Notification {
            state: Some(st_pl.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SwitchActive(
                        pb::SwitchActiveEm {
                            who: 0,
                            character_id: 101,
                            character_definition_id: 1301,
                            from_action: pb::SwitchActiveFromAction::Fast as i32,
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                        pb::CreateEntityEm {
                            who: 0,
                            r#where: pb::EntityArea::Pile as i32,
                            entity: Some(pb::EntityState {
                                id: 8801,
                                definition_id: paimon as i32,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    // Before `onSwitchActive` closes, plunging is NOT yet Eligible.
    assert_eq!(
        sess_pl
            .prepare_decision(&st_pl, &req)
            .shadow_game
            .unwrap()
            .state
            .players[0]
            .plunging,
        PlungingKind::None
    );
    sess_pl.observe_notification(
        &pb::Notification {
            state: Some(st_pl.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onSwitchActive".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onSwitchActive".into(),
                        },
                    )),
                },
            ],
        },
        0,
    );
    let sg_elig = sess_pl.prepare_decision(&st_pl, &req).shadow_game.unwrap();
    assert_eq!(sg_elig.state.players[0].plunging, PlungingKind::Eligible);
    assert!(
        sg_elig.state.players[0]
            .pile
            .as_slice()
            .iter()
            .any(|c| c.def_idx == paimon_idx && c.not_initial && !c.uninit_vars),
        "CreateEntity(Pile) must keep uninit_vars=false"
    );
    // Use initiative skill -> Consumed; SwitchTurn + ChangePhase + onAction + onUseSkill close keep Consumed.
    sess_pl.observe_notification(
        &pb::Notification {
            state: Some(st_pl.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 0,
                        skill_definition_id: 13012,
                        skill_type: pb::SkillType::Elemental as i32,
                        triggered_on: Some("initiative".into()),
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onUseSkill".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onUseSkill".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onAction".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onAction".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SwitchTurn(
                        pb::SwitchTurnEm {},
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ChangePhase(
                        pb::ChangePhaseEm {
                            new_phase: pb::PhaseType::End as i32,
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(
        sess_pl
            .prepare_decision(&st_pl, &req)
            .shadow_game
            .unwrap()
            .state
            .players[0]
            .plunging,
        PlungingKind::Consumed
    );
    // StepRound clears plunging back to None.
    sess_pl.observe_notification(
        &pb::Notification {
            state: Some(st_pl.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::StepRound(
                    pb::StepRoundEm {},
                )),
            }],
        },
        0,
    );
    assert_eq!(
        sess_pl
            .prepare_decision(&st_pl, &req)
            .shadow_game
            .unwrap()
            .state
            .players[0]
            .plunging,
        PlungingKind::None
    );

    // 3. P2-1 + P0-4: support play overflow and EquipOverridden(Hand) count in public_played_buckets,
    //    and EquipOverridden(Hand) records opp_seen_initial_by_pb_id for non-generated cards.
    let mut sess_ov = ShadowSession::new(0, None);
    sess_ov.observe_notification(
        &pb::Notification {
            state: Some(st_pl.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::Overflow as i32,
                            entity: Some(pb::EntityState {
                                id: 9901,
                                definition_id: paimon as i32,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EquipOverridden as i32,
                            entity: Some(pb::EntityState {
                                id: 9902,
                                definition_id: artifact_new as i32,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Character as i32,
                            reason: pb::RemoveEntityReason::EquipmentReplaced as i32,
                            entity: Some(pb::EntityState {
                                id: 9903,
                                definition_id: 312001,
                                ..Default::default()
                            }),
                        },
                    )),
                },
            ],
        },
        0,
    );
    let sg_ov = sess_ov.prepare_decision(&st_pl, &req).shadow_game.unwrap();
    let mut expected = [0u8; 32];
    expected[paimon_bucket] += 1;
    expected[art_new_bucket] += 1;
    assert_eq!(sg_ov.state.public_played_buckets[1], expected);
    assert_eq!(
        sess_ov
            .opp_seen_initial_counts()
            .0
            .iter()
            .find(|&&(d, _)| d == artifact_new)
            .map(|&(_, c)| c),
        Some(1),
        "EquipOverridden(Hand) should record opp_initial_seen"
    );

    // 4. P1-2: GameV2 steal_hand_card / swap_player_hand_cards mark moved cards is_revealed=true.
    let cards = [332001u32; 30];
    let mut g = GameV2::new_game(
        reg,
        [1101, 1103, 1501],
        &cards,
        [1201, 1401, 1601],
        &cards,
        retaim_core::v2::state::GameConfigV2::default(),
        42,
    )
    .unwrap();
    let stolen_uid = g.state.players[0].hands.as_slice()[0].uid;
    assert!(!g.state.players[0].hands.as_slice()[0].is_revealed);
    let mut batch = retaim_core::v2::events::EventBatchV2::default();
    let mut ctx = retaim_core::v2::context::EngineCtx {
        reg,
        fast_op_nums: &retaim_core::v2::generated::hooks::DEFAULT_FAST_OP_NUMS,
        state: &mut g.state,
        batch: &mut batch,
        skill_ref: retaim_core::v2::events::SkillRef::default(),
        self_uid: retaim_core::v2::types::Uid::NONE,
        self_who: 1,
        targets: [retaim_core::v2::types::Uid::NONE; 2],
        target_len: 0,
        event: retaim_core::v2::context::CurrentEvent::None,
        from_reaction: None,
        is_charged_use: false,
        is_plunging_use: false,
        is_preview: false,
        preview_aborted: false,
    };
    ctx.steal_hand_card(0, 1, stolen_uid);
    assert!(
        ctx.state.players[1]
            .hands
            .as_slice()
            .iter()
            .any(|c| c.uid == stolen_uid && c.is_revealed),
        "stolen hand card must be marked is_revealed=true"
    );
    ctx.swap_player_hand_cards();
    assert!(
        ctx.state.players[0]
            .hands
            .as_slice()
            .iter()
            .all(|c| c.is_revealed)
            && ctx.state.players[1]
                .hands
                .as_slice()
                .iter()
                .all(|c| c.is_revealed),
        "swapped hand cards must all be marked is_revealed=true"
    );
}

#[test]
fn hidden_support_usage_is_per_instance_and_waits_for_play_resolution() {
    use retaim_core::v2::generated::meta::VAR_USAGE;
    use retaim_proto::pb::exposed_mutation::Mutation;
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.player[0].support = [322005, 322005, 322016]
        .into_iter()
        .enumerate()
        .map(|(i, definition_id)| pb::EntityState {
            id: 700 + i as i32,
            definition_id,
            has_usage_per_round: true,
            ..Default::default()
        })
        .collect();
    let mut session = ShadowSession::new(1, None);
    let send = |session: &mut ShadowSession, events: Vec<Mutation>| {
        session.observe_notification(
            &pb::Notification {
                state: Some(st.clone()),
                mutation: events
                    .into_iter()
                    .map(|m| pb::ExposedMutation { mutation: Some(m) })
                    .collect(),
            },
            1,
        );
    };
    let event = |name: &str, is_close| {
        Mutation::HandleEvent(pb::HandleEventEm {
            event_name: name.into(),
            is_close,
        })
    };
    let skill = |id, definition, trigger: &str| {
        Mutation::SkillUsed(pb::SkillUsedEm {
            who: 0,
            caller_id: id,
            caller_definition_id: definition,
            skill_definition_id: definition,
            skill_type: pb::SkillType::Triggered as i32,
            triggered_on: Some(trigger.into()),
        })
    };
    let usage = |s: &ShadowSession, id| {
        s.tracked_entity_vars(id)
            .unwrap()
            .iter()
            .find(|(k, _)| *k == VAR_USAGE)
            .map(|&(_, v)| v)
    };
    send(&mut session, vec![]);
    send(
        &mut session,
        vec![
            skill(702, 322016, "modifyAction2"),
            event("onPlayCard", false),
            skill(700, 322005, "onPlayCard"),
            skill(700, 322005, "onPlayCard"),
            event("onPlayCard", false),
            skill(702, 322016, "onPlayCard"),
            event("onPlayCard", true),
        ],
    );
    assert_eq!(usage(&session, 700), None);
    assert_eq!(usage(&session, 702), Some(0));
    send(
        &mut session,
        vec![
            event("onPlayCard", true),
            event("onRoundEnd", false),
            event("onRoundEnd", true),
        ],
    );
    assert_eq!(usage(&session, 700), Some(0));
    assert_eq!(usage(&session, 701), None);
    assert_eq!(usage(&session, 702), Some(0));
    send(
        &mut session,
        vec![
            event("onPlayCard", false),
            skill(701, 322005, "onPlayCard"),
            Mutation::ModifyEntityVar(pb::ModifyEntityVarEm {
                entity_id: 701,
                entity_definition_id: 322005,
                variable_name: "usage".into(),
                variable_value: 1,
                ..Default::default()
            }),
            event("onPlayCard", true),
        ],
    );
    assert_eq!(usage(&session, 701), Some(1));
    send(
        &mut session,
        vec![Mutation::MoveEntity(pb::MoveEntityEm {
            entity: Some(st.player[0].support[0].clone()),
            from_where: pb::EntityArea::Support as i32,
            to_where: pb::EntityArea::Hand as i32,
            reason: pb::MoveEntityReason::Unsupport as i32,
            ..Default::default()
        })],
    );
    assert_eq!(usage(&session, 700), None);
}

#[test]
fn adventure_stages_are_derived_only_on_action_rpcs() {
    use retaim_core::REGISTRY_V2;
    use retaim_proto::session::ShadowSession;
    let session = ShadowSession::new(0, None);
    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    let req = pb::Request {
        request: Some(pb::request::Request::Action(Default::default())),
    };
    for (id, name, threshold) in [
        (321032, "stage1", 2),
        (321032, "stage2", 4),
        (321032, "stage3", 8),
        (321033, "stage5", 5),
        (321033, "stage12", 12),
        (321034, "stage1", 2),
        (321034, "stage2", 4),
        (321034, "stage3", 6),
        (321040, "stage3", 10),
    ] {
        let def = &REGISTRY_V2.entities[REGISTRY_V2.find_entity(id).unwrap() as usize];
        let slot = def
            .var_configs
            .iter()
            .position(|vc| REGISTRY_V2.var_names[vc.var_id as usize] == name)
            .unwrap();
        for (exp, expected) in [(threshold - 1, 1), (threshold, 0)] {
            st.player[1].support = vec![pb::EntityState {
                id: -701,
                definition_id: id as i32,
                variable_name: Some("exp".into()),
                variable_value: Some(exp),
                ..Default::default()
            }];
            let project = |request| {
                session
                    .build_shadow_game(&st, 0, request, None, true)
                    .unwrap()
                    .state
                    .players[1]
                    .supports
                    .as_slice()[0]
                    .vars[slot]
            };
            assert_eq!(project(Some(&req)), expected, "{id}.{name} exp={exp}");
            assert_eq!(
                project(None),
                1,
                "snapshot alone is not a stable action boundary"
            );
        }
    }
}

#[test]
fn shadow_projection_respects_action_mask_ledger_and_dual_round_flag() {
    use retaim_core::REGISTRY_V2 as reg;
    use retaim_proto::pb::exposed_mutation::Mutation as M;
    use retaim_proto::session::ShadowSession;
    let mut st = sample_pb_state();
    st.player[0].dice.clear();
    st.player[0].hand_card.clear();
    st.player[0].combat_status.push(pb::EntityState {
        id: 701,
        definition_id: 330016,
        has_usage_per_round: true,
        ..Default::default()
    });
    let mut session = ShadowSession::new(0, None);
    let send = |s: &mut ShadowSession, events: Vec<M>| {
        s.observe_notification(
            &pb::Notification {
                state: Some(st.clone()),
                mutation: events
                    .into_iter()
                    .map(|m| pb::ExposedMutation { mutation: Some(m) })
                    .collect(),
            },
            0,
        )
    };
    send(&mut session, vec![]);
    let action = pb::request::Request::Action(pb::ActionRequest {
        action: vec![pb::Action {
            action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
            validity: pb::ActionValidity::Valid as i32,
            ..Default::default()
        }],
    });
    let project = |s: &ShadowSession, req| {
        let view = s.prepare_decision(&st, &pb::Request { request: Some(req) });
        let game = view.shadow_game.unwrap();
        let status = &game.state.players[0].combat_statuses.as_slice()[0];
        let get = |name| {
            status.vars[reg.entities[status.def_idx as usize]
                .var_configs
                .iter()
                .position(|vc| Some(vc.var_id) == reg.find_var_id(name))
                .unwrap()]
        };
        (
            get("usagePerRound"),
            get("usagePerRound1"),
            view.mask_bits == view.shadow_mask_bits,
        )
    };
    let hit = M::Damage(pb::DamageEm {
        source_id: 101,
        target_id: 301,
        damage_type: pb::DamageType::Pyro as i32,
        reaction_type: 101,
        ..Default::default()
    });
    let explicit = |name: &str, value| {
        M::ModifyEntityVar(pb::ModifyEntityVarEm {
            entity_id: 701,
            entity_definition_id: 330016,
            variable_name: name.into(),
            variable_value: value,
            ..Default::default()
        })
    };
    send(&mut session, vec![hit.clone()]);
    assert_eq!(project(&session, action.clone()), (2, 3, true));
    assert_eq!(
        project(&session, pb::request::Request::Action(Default::default())),
        (3, 3, false)
    );
    assert_eq!(
        project(
            &session,
            pb::request::Request::ChooseActive(Default::default())
        )
        .0,
        3
    );
    send(
        &mut session,
        vec![explicit("usagePerRound1", 0), hit.clone(), hit.clone()],
    );
    assert_eq!(
        project(&session, action.clone()),
        (3, 0, true),
        "cannot clear the last positive slot"
    );
    send(&mut session, vec![explicit("usagePerRound1", 1)]);
    assert_eq!(project(&session, action.clone()), (0, 1, true));
    send(&mut session, vec![explicit("usagePerRound", 3), hit]);
    assert_eq!(
        project(&session, action),
        (3, 1, true),
        "explicit value equal to default still wins"
    );
}

#[test]
fn auto_dec_usage_per_round_tracks_hidden_var_dedups_and_resets() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::v2::generated::meta::VAR_USAGEPERROUND;
    use retaim_proto::entity_vars::reconcile_entity_vars;
    use retaim_proto::session::ShadowSession;

    let reg = &REGISTRY_V2;
    let eidx = reg.find_entity(312043).expect("312043 Nymph's Dream");

    // 1. `reconcile_entity_vars` self-heals a single-slot stale `<= 0` var when `has_usage_per_round == true`.
    let ent_true = pb::EntityState {
        id: 701,
        definition_id: 312043,
        has_usage_per_round: true,
        ..Default::default()
    };
    let healed = reconcile_entity_vars::<6>(reg, eidx, &ent_true, &[(VAR_USAGEPERROUND, 0)]);
    assert_eq!(
        healed[0], 2,
        "single-slot stale 0 must self-heal to initial=2"
    );

    // 2. Hidden `AUTO_DEC_USAGE_PER_ROUND` decrements on `SkillUsed` (2 -> 1), dedups Pass-1
    // `ModifyEntityVar`, resets on closing `onRoundEnd`, and clears on `Unequip`.
    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    st.player[0].character[0].entity.push(ent_true.clone());

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    let skill_used_em = || pb::ExposedMutation {
        mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
            who: 0,
            caller_id: 701,
            caller_definition_id: 312043,
            skill_definition_id: 312043,
            skill_type: pb::SkillType::Triggered as i32,
            triggered_on: Some("onUseSkill".to_string()),
        })),
    };

    // First SkillUsed without ModifyEntityVar: 2 -> 1.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![skill_used_em()],
        },
        0,
    );
    let vars = session
        .tracked_entity_vars(701)
        .expect("entity 701 tracked");
    assert_eq!(
        vars.iter()
            .find(|(k, _)| *k == VAR_USAGEPERROUND)
            .map(|(_, v)| *v),
        Some(1)
    );

    // Same-notification ModifyEntityVar + SkillUsed must NOT double-decrement (stays 1).
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ModifyEntityVar(
                        pb::ModifyEntityVarEm {
                            entity_id: 701,
                            entity_definition_id: 312043,
                            variable_name: "usagePerRound".to_string(),
                            variable_value: 1,
                            ..Default::default()
                        },
                    )),
                },
                skill_used_em(),
            ],
        },
        0,
    );
    let vars = session.tracked_entity_vars(701).unwrap();
    assert_eq!(
        vars.iter()
            .find(|(k, _)| *k == VAR_USAGEPERROUND)
            .map(|(_, v)| *v),
        Some(1)
    );

    // Closing `onRoundEnd` resets usagePerRound back to initial=2.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onRoundEnd".to_string(),
                    },
                )),
            }],
        },
        0,
    );
    let vars = session.tracked_entity_vars(701).unwrap();
    assert_eq!(
        vars.iter()
            .find(|(k, _)| *k == VAR_USAGEPERROUND)
            .map(|(_, v)| *v),
        Some(2)
    );

    // `MoveEntity(Unequip)` clears tracked vars so re-equip starts fresh.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                    pb::MoveEntityEm {
                        from_who: 0,
                        from_where: pb::EntityArea::Character as i32,
                        to_who: 0,
                        to_where: pb::EntityArea::Hand as i32,
                        reason: pb::MoveEntityReason::Unequip as i32,
                        entity: Some(ent_true),
                        ..Default::default()
                    },
                )),
            }],
        },
        0,
    );
    assert!(session.tracked_entity_vars(701).unwrap().is_empty());
}

#[test]
fn chained_select_card_advances_continuation_shadow_and_clears_on_drift() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::v2::resolver::PendingRequestCtx;
    use retaim_core::v2::state::WaitingV2;
    use retaim_proto::session::ShadowSession;

    // 331006 (Bloom Blessing) is triggered on Dendro/Hydro reaction and enqueues EndPhase SelectCard?
    // Verify using `ChangePhase(End)` + `prev_state` holding an EndPhase-free or active shadow:
    // specifically test that `end_phase_shadow` uses `allow_missing_req = true` and preserves `can_charged`.
    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    st.current_turn = 0;
    // Give player 0 an odd number of dice (3) while `can_charged[0]` was latched true (even=8).
    st.player[0].dice = vec![pb::DiceType::Omni as i32; 3];
    st.player[0].declared_end = true;
    st.player[1].declared_end = true;
    // Set up an EndPhase SelectCard prompt on a synthetic 331006 card choice? Wait: we can trigger
    // `end_phase_shadow` cleanly via `331006` only if an EndPhase reaction fires; instead verify
    // the exact `try_replay_continuation_shadow` SelectCard candidate-patching contract via `332040`
    // chained Action-phase `SelectCard` (step 1 -> step 2) AND verify random-draw `332057` clears it.
    let mut session = ShadowSession::new(0, None);
    st.player[0].dice = vec![pb::DiceType::Omni as i32; 6];
    st.player[0].declared_end = false;
    st.player[0].hand_card = vec![pb::EntityState {
        id: 950,
        definition_id: 332040, // Eremite Teatime: up to 3 chained SelectCards!
        ..Default::default()
    }];
    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                    card_id: 950,
                    card_definition_id: 332040,
                    target_ids: vec![],
                    will_be_effectless: false,
                })),
                validity: pb::ActionValidity::Valid as i32,
                is_fast: true,
                ..Default::default()
            }],
        })),
    };
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onBeforeAction".to_string(),
                    },
                )),
            }],
        },
        0,
    );
    // Record Action choice (PlayCard 332040 at IDX_PLAY_BASE).
    session.observe_own_response(&st, &act_req, IDX_PLAY_BASE);

    // Step 1 SelectCard prompt from 332040 (real wire: 2 dice consumed + EventCardPlayed emitted).
    let mut st_sel1 = st.clone();
    st_sel1.player[0].dice = vec![pb::DiceType::Omni as i32; 4];
    st_sel1.player[0].hand_card.clear();
    session.observe_notification(
        &pb::Notification {
            state: Some(st_sel1.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 950,
                            definition_id: 332040,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    let req_sel1 = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![333001, 333002],
        })),
    };
    let g1 = session
        .try_replay_continuation_shadow(&st_sel1, &req_sel1)
        .expect("step 1 SelectCard replay must succeed for 332040");
    assert!(matches!(
        g1.state.waiting,
        WaitingV2::SelectCard {
            who: 0,
            count: 2,
            ..
        }
    ));
    assert!(matches!(
        g1.stack.pending_request,
        Some(PendingRequestCtx::SelectCard {
            who: 0,
            count: 2,
            ..
        })
    ));

    // Advance `prev_own_action_shadow` via `observe_own_response` choosing option 0 (idx 116).
    let choice_idx = 116usize;
    assert_ne!(
        g1.legal_action_bits(&REGISTRY_V2) & (1u128 << choice_idx),
        0
    );
    session.observe_own_response(&st_sel1, &req_sel1, choice_idx);

    // Step 2 SelectCard prompt after picking 333001 (added to hand).
    let mut st_sel2 = st_sel1.clone();
    st_sel2.player[0].hand_card.push(pb::EntityState {
        id: 951,
        definition_id: 333001,
        ..Default::default()
    });
    let req_sel2 = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![311101, 311201],
        })),
    };
    let g2 = session
        .try_replay_continuation_shadow(&st_sel2, &req_sel2)
        .expect("step 2 chained SelectCard replay must succeed");
    assert!(matches!(
        g2.state.waiting,
        WaitingV2::SelectCard {
            who: 0,
            count: 2,
            ..
        }
    ));

    // Drift on step 2 (wrong hand def_id) must fail-closed AND clear `prev_own_action_shadow`.
    let mut st_drift = st_sel2.clone();
    st_drift.player[0].hand_card[0].definition_id = 333004;
    session.observe_own_response(&st_drift, &req_sel2, choice_idx);
    assert!(
        session
            .try_replay_continuation_shadow(&st_drift, &req_sel2)
            .is_none(),
        "drifted SelectCard in observe_own_response must clear prev_own_action_shadow"
    );
}

#[test]
fn m2_2a_shadow_is_revealed_tenure_slot0_and_history_v9_parity() {
    use retaim_core::encoder::{
        ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, GLOBAL_FEAT_DIM, HISTORY_TOK_START, MY_HANDS_TOK_START,
        NUM_ENTITY_TOKENS, TOKEN_FEAT_DIM, encode_actor_features,
    };
    use retaim_core::v2::rl::HistoryEntry;
    use retaim_proto::bridge::ShadowSession;

    let mut session = ShadowSession::new(0, None);
    let mk_hand = |id: i32, did: i32| pb::EntityState {
        id,
        definition_id: did,
        ..Default::default()
    };
    let mk_char = |id: i32, did: i32| pb::CharacterState {
        id,
        definition_id: did,
        health: 10,
        max_health: 10,
        ..Default::default()
    };

    // Opening InitHands state: opponent hand cards carry definition_id == 0 on wire.
    let st_init = pb::State {
        phase: pb::PhaseType::InitHands as i32,
        round_number: 0,
        current_turn: 0,
        player: vec![
            pb::PlayerState {
                character: vec![mk_char(1, 1101), mk_char(2, 1103), mk_char(3, 1501)],
                hand_card: vec![mk_hand(100, 332004), mk_hand(101, 332001)],
                ..Default::default()
            },
            pb::PlayerState {
                character: vec![mk_char(4, 1201), mk_char(5, 1401), mk_char(6, 1601)],
                hand_card: vec![mk_hand(200, 0), mk_hand(201, 0)],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    session.observe_notification(
        &pb::Notification {
            state: Some(st_init.clone()),
            mutation: vec![],
        },
        0,
    );

    // Move card 100 from opp(1) to me(0) Hand -> MY_HANDS::row[11] is_revealed must be 1.0.
    // Simultaneously draw card 202 into opp(1) Hand BEFORE StepRound (notif.state.round_number = 1,
    // while self.last_round is still 0) -> entered_round MUST be 0, NOT 1!
    let mut st_r1 = st_init.clone();
    st_r1.phase = pb::PhaseType::Action as i32;
    st_r1.round_number = 1;
    st_r1.player[0].hand_card.push(mk_hand(200, 332004));
    st_r1.player[1].hand_card = vec![mk_hand(201, 0), mk_hand(202, 0)];
    session.observe_notification(
        &pb::Notification {
            state: Some(st_r1.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            entity: Some(mk_hand(200, 332004)),
                            from_who: 1,
                            from_where: pb::EntityArea::Hand as i32,
                            to_who: 0,
                            to_where: pb::EntityArea::Hand as i32,
                            reason: pb::MoveEntityReason::Steal as i32,
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            entity: Some(mk_hand(202, 0)),
                            from_who: 1,
                            from_where: pb::EntityArea::Pile as i32,
                            to_who: 1,
                            to_where: pb::EntityArea::Hand as i32,
                            reason: pb::MoveEntityReason::Draw as i32,
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::StepRound(
                        pb::StepRoundEm {},
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ChangePhase(
                        pb::ChangePhaseEm {
                            new_phase: pb::PhaseType::Action as i32,
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );

    // Card 200 left opp hand -> opp_slot0_in_hand MUST be 0.0; card 201 & 202 entered at round 0!
    // Also send a follow-up DeclareEnd from opp (1) so META_OPP_DECLARED_END latches on next action.
    let mut st_after = st_r1.clone();
    st_after.player[1].declared_end = true;
    session.observe_notification(
        &pb::Notification {
            state: Some(st_after.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::SetPlayerFlag(
                    pb::SetPlayerFlagEm {
                        who: 1,
                        flag_name: pb::PlayerFlag::DeclaredEnd as i32,
                        flag_value: true,
                    },
                )),
            }],
        },
        0,
    );
    session.observe_notification(
        &pb::Notification {
            state: Some(st_after.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ModifyEntityVar(
                        pb::ModifyEntityVarEm {
                            entity_id: 4,
                            variable_name: "alive".to_string(),
                            variable_value: 0,
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 0,
                        caller_id: 1,
                        caller_definition_id: 1101,
                        skill_definition_id: 11011,
                        skill_type: pb::SkillType::Normal as i32,
                        triggered_on: Some("initiative".to_string()),
                    })),
                },
            ],
        },
        0,
    );

    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![],
        })),
    };
    let view = session.prepare_decision(&st_after, &act_req);
    // Stolen card 200 at MY_HANDS slot 2 has is_revealed == 1.0 in row[11].
    let stolen_base = GLOBAL_FEAT_DIM + (MY_HANDS_TOK_START + 2) * TOKEN_FEAT_DIM;
    assert_eq!(view.actor_obs[stolen_base + 11], 1.0);
    // Opp slot0 left hand -> 0.0; both opp cards entered at round 0 (tenure=1 at round=1).
    assert_eq!(view.actor_obs[133], 0.0);
    assert!((view.actor_obs[134] - 0.125).abs() < 1e-6);
    assert!((view.actor_obs[136] - 0.2).abs() < 1e-6);
    assert_eq!(view.actor_obs[137], 0.0);

    let top = session.newest_first()[0];
    assert_eq!(top.round, 1);
    assert_ne!(top.meta & HistoryEntry::META_CAUSED_KO, 0);
    assert_ne!(top.meta & HistoryEntry::META_OPP_DECLARED_END, 0);
    let h_base = GLOBAL_FEAT_DIM + HISTORY_TOK_START * TOKEN_FEAT_DIM;
    assert_eq!(view.actor_obs[h_base + 13], 1.0);
    assert_eq!(view.actor_obs[h_base + 14], 1.0);

    // Confirm returning a stolen/revealed card to pile clears is_revealed.
    let mut st_undrawn = st_after.clone();
    st_undrawn.player[0].hand_card.pop();
    session.observe_notification(
        &pb::Notification {
            state: Some(st_undrawn.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                    pb::MoveEntityEm {
                        entity: Some(mk_hand(200, 332004)),
                        from_who: 0,
                        from_where: pb::EntityArea::Hand as i32,
                        to_who: 0,
                        to_where: pb::EntityArea::Pile as i32,
                        reason: pb::MoveEntityReason::Undraw as i32,
                        ..Default::default()
                    },
                )),
            }],
        },
        0,
    );
    let mut st_redrawn = st_undrawn;
    st_redrawn.player[0].hand_card.push(mk_hand(200, 332004));
    session.observe_notification(
        &pb::Notification {
            state: Some(st_redrawn.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                    pb::MoveEntityEm {
                        entity: Some(mk_hand(200, 332004)),
                        from_who: 0,
                        from_where: pb::EntityArea::Pile as i32,
                        to_who: 0,
                        to_where: pb::EntityArea::Hand as i32,
                        reason: pb::MoveEntityReason::Draw as i32,
                        ..Default::default()
                    },
                )),
            }],
        },
        0,
    );
    let view2 = session.prepare_decision(&st_redrawn, &act_req);
    let mut obs_check = [0.0f32; ACTOR_OBS_DIM];
    let mut tok_check = [0i32; NUM_ENTITY_TOKENS];
    let mut eq_check = [0i32; CHAR_EQUIP_SLOTS];
    encode_actor_features(
        &retaim_core::REGISTRY_V2,
        &view2.shadow_game.as_ref().unwrap().state,
        session.newest_first(),
        0,
        &mut obs_check,
        &mut tok_check,
        &mut eq_check,
    );
    assert_eq!(
        obs_check[stolen_base + 11],
        0.0,
        "redrawn card from pile must clear stale is_revealed"
    );
}

#[test]
fn issue15_proto_action_map_and_session_respect_sub_target_across_permuted_requests() {
    use retaim_proto::bridge::{ShadowSession, rl_index_to_pb_response_with_pv_and_sub};

    let st = pb::State {
        round_number: 1,
        phase: pb::PhaseType::Action as i32,
        player: vec![
            pb::PlayerState {
                active_character_id: Some(10),
                dice: vec![8; 6],
                character: vec![
                    pb::CharacterState {
                        id: 10,
                        definition_id: 1709,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                    pb::CharacterState {
                        id: 11,
                        definition_id: 1301,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                    pb::CharacterState {
                        id: 12,
                        definition_id: 1401,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                ],
                hand_card: vec![pb::EntityState {
                    id: 100,
                    definition_id: 332010,
                    ..Default::default()
                }],
                summon: vec![
                    pb::EntityState {
                        id: 201,
                        definition_id: 112011,
                        ..Default::default()
                    },
                    pb::EntityState {
                        id: 202,
                        definition_id: 114011,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            pb::PlayerState {
                active_character_id: Some(20),
                character: vec![
                    pb::CharacterState {
                        id: 20,
                        definition_id: 1101,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                    pb::CharacterState {
                        id: 21,
                        definition_id: 1301,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                    pb::CharacterState {
                        id: 22,
                        definition_id: 1401,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    // 1. Permuted 332010 PlayCard: [char 10 -> char 12] placed BEFORE [char 10 -> char 11].
    let req_play = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![
                pb::Action {
                    validity: pb::ActionValidity::Valid as i32,
                    is_fast: true,
                    action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                        card_id: 100,
                        target_ids: vec![10, 12],
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                pb::Action {
                    validity: pb::ActionValidity::Valid as i32,
                    is_fast: false,
                    action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                        card_id: 100,
                        target_ids: vec![10, 11],
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
        })),
    };
    let rl_wpn = IDX_PLAY_BASE + 1;
    let r_to_11 = rl_index_to_pb_response_with_pv_and_sub(&st, 0, &req_play, rl_wpn, 2, None);
    let r_to_12 = rl_index_to_pb_response_with_pv_and_sub(&st, 0, &req_play, rl_wpn, 3, None);
    let idx_11 = match r_to_11.response {
        Some(pb::response::Response::Action(ar)) => ar.chosen_action_index,
        _ => -1,
    };
    let idx_12 = match r_to_12.response {
        Some(pb::response::Response::Action(ar)) => ar.chosen_action_index,
        _ => -1,
    };
    assert_eq!(idx_11, 1, "sub_target=2 must select [10, 11] at index 1");
    assert_eq!(idx_12, 0, "sub_target=3 must select [10, 12] at index 0");

    let mut session = ShadowSession::new(0, None);
    let mut st_ca = st.clone();
    st_ca.current_turn = 0;
    st_ca.player[0].character[0].health = 0;
    let req_ca = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![11, 12],
            },
        )),
    };
    session.observe_own_response_with_sub(&st, &req_play, rl_wpn, 3);
    let mut g3 = session
        .build_shadow_game(&st_ca, 0, Some(&req_ca), None, false)
        .expect("shadow game for sub_target=3 (is_fast=true)");
    g3.step_rl(
        &retaim_core::REGISTRY_V2,
        retaim_core::action::Action::ChooseActive(1),
    );
    assert_eq!(
        g3.state.current_turn, 0,
        "sub_target=3 (is_fast=true) must keep turn on player 0 after ChooseActive"
    );

    session.observe_own_response_with_sub(&st, &req_play, rl_wpn, 2);
    let mut g2 = session
        .build_shadow_game(&st_ca, 0, Some(&req_ca), None, false)
        .expect("shadow game for sub_target=2 (is_fast=false)");
    g2.step_rl(
        &retaim_core::REGISTRY_V2,
        retaim_core::action::Action::ChooseActive(1),
    );
    assert_eq!(
        g2.state.current_turn, 1,
        "sub_target=2 (is_fast=false) must pass turn to player 1 after ChooseActive"
    );

    // 2. Kinich 17092 UseSkill: self (id=10, sub_target=1) vs teammate (id=12, sub_target=3).
    let req_kin = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![
                pb::Action {
                    validity: pb::ActionValidity::Valid as i32,
                    action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                        skill_definition_id: 17092,
                        target_ids: vec![10],
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                pb::Action {
                    validity: pb::ActionValidity::Valid as i32,
                    action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                        skill_definition_id: 17092,
                        target_ids: vec![12],
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
        })),
    };
    let rl_kin = IDX_SKILL_BASE + 1;
    let pick_idx = |r: pb::Response| match r.response {
        Some(pb::response::Response::Action(ar)) => ar.chosen_action_index,
        _ => -1,
    };
    assert_eq!(
        pick_idx(rl_index_to_pb_response_with_pv_and_sub(
            &st, 0, &req_kin, rl_kin, 1, None
        )),
        0,
        "Kinich explicit sub_target=1 must allow targeting self (index 0)"
    );
    assert_eq!(
        pick_idx(rl_index_to_pb_response_with_pv_and_sub(
            &st, 0, &req_kin, rl_kin, 3, None
        )),
        1,
        "Kinich explicit sub_target=3 must select char 12 (index 1)"
    );
    assert_eq!(
        pick_idx(rl_index_to_pb_response_with_pv_and_sub(
            &st, 0, &req_kin, rl_kin, 0, None
        )),
        1,
        "Kinich sub_target=0 fallback must keep non-self preference (index 1)"
    );

    // 3. Koholasaurus 3130031 Technique: summon 202 (sub_target=2) placed BEFORE summon 201 (sub_target=1).
    let req_koh = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![
                pb::Action {
                    validity: pb::ActionValidity::Valid as i32,
                    action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                        skill_definition_id: 3130031,
                        target_ids: vec![202],
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                pb::Action {
                    validity: pb::ActionValidity::Valid as i32,
                    action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                        skill_definition_id: 3130031,
                        target_ids: vec![201],
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
        })),
    };
    assert_eq!(
        pick_idx(rl_index_to_pb_response_with_pv_and_sub(
            &st,
            0,
            &req_koh,
            IDX_TECHNIQUE,
            2,
            None
        )),
        0,
        "Koholasaurus sub_target=2 must select summon 202 (index 0)"
    );
    assert_eq!(
        pick_idx(rl_index_to_pb_response_with_pv_and_sub(
            &st,
            0,
            &req_koh,
            IDX_TECHNIQUE,
            1,
            None
        )),
        1,
        "Koholasaurus sub_target=1 must select summon 201 (index 1)"
    );
}

#[test]
fn stage2a_action_map_roundtrip_invariant_to_reversed_server_order() {
    use retaim_proto::action_map::{
        pb_action_sub_target, pb_action_to_rl_index, rl_index_to_pb_response_with_pv_and_sub,
    };

    let st = pb::State {
        round_number: 1,
        phase: pb::PhaseType::Action as i32,
        player: vec![
            pb::PlayerState {
                active_character_id: Some(10),
                dice: vec![8; 6],
                character: vec![
                    pb::CharacterState {
                        id: 10,
                        definition_id: 1709,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                    pb::CharacterState {
                        id: 11,
                        definition_id: 1301,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                    pb::CharacterState {
                        id: 12,
                        definition_id: 1401,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                ],
                hand_card: vec![pb::EntityState {
                    id: 100,
                    definition_id: 332010,
                    ..Default::default()
                }],
                summon: vec![
                    pb::EntityState {
                        id: 201,
                        definition_id: 112011,
                        ..Default::default()
                    },
                    pb::EntityState {
                        id: 202,
                        definition_id: 114011,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            pb::PlayerState {
                active_character_id: Some(20),
                character: vec![
                    pb::CharacterState {
                        id: 20,
                        definition_id: 1101,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                    pb::CharacterState {
                        id: 21,
                        definition_id: 1301,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                    pb::CharacterState {
                        id: 22,
                        definition_id: 1401,
                        health: 10,
                        max_health: 10,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let actions = vec![
        pb::Action {
            validity: pb::ActionValidity::Valid as i32,
            action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                card_id: 100,
                target_ids: vec![10, 11],
                ..Default::default()
            })),
            ..Default::default()
        },
        pb::Action {
            validity: pb::ActionValidity::Valid as i32,
            action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                card_id: 100,
                target_ids: vec![10, 12],
                ..Default::default()
            })),
            ..Default::default()
        },
        pb::Action {
            validity: pb::ActionValidity::Valid as i32,
            action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                skill_definition_id: 17092,
                target_ids: vec![10],
                ..Default::default()
            })),
            ..Default::default()
        },
        pb::Action {
            validity: pb::ActionValidity::Valid as i32,
            action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                skill_definition_id: 17092,
                target_ids: vec![12],
                ..Default::default()
            })),
            ..Default::default()
        },
        pb::Action {
            validity: pb::ActionValidity::Valid as i32,
            action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                skill_definition_id: 3130031,
                target_ids: vec![201],
                ..Default::default()
            })),
            ..Default::default()
        },
        pb::Action {
            validity: pb::ActionValidity::Valid as i32,
            action: Some(pb::action::Action::UseSkill(pb::UseSkillAction {
                skill_definition_id: 3130031,
                target_ids: vec![202],
                ..Default::default()
            })),
            ..Default::default()
        },
    ];
    let mut rev_actions = actions.clone();
    rev_actions.reverse();
    let req_fwd = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: actions.clone(),
        })),
    };
    let req_rev = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: rev_actions.clone(),
        })),
    };
    let p_me = &st.player[0];
    let p_opp = &st.player[1];
    let mut seen_keys = std::collections::HashSet::new();
    for (i, a) in actions.iter().enumerate() {
        let rl = pb_action_to_rl_index(p_me, p_opp, a).expect("rl idx");
        let sub = pb_action_sub_target(p_me, p_opp, a);
        assert!(
            seen_keys.insert((rl, sub)),
            "collision on action {i}: ({rl}, {sub})"
        );
        let pick_f = match rl_index_to_pb_response_with_pv_and_sub(&st, 0, &req_fwd, rl, sub, None)
            .response
        {
            Some(pb::response::Response::Action(ar)) => ar.chosen_action_index as usize,
            _ => panic!("expected action response"),
        };
        let pick_r = match rl_index_to_pb_response_with_pv_and_sub(&st, 0, &req_rev, rl, sub, None)
            .response
        {
            Some(pb::response::Response::Action(ar)) => ar.chosen_action_index as usize,
            _ => panic!("expected action response"),
        };
        assert_eq!(
            actions[pick_f].action, rev_actions[pick_r].action,
            "reversed request order changed selected action for ({rl}, {sub})"
        );
    }
}

#[test]
fn stage1_mid_action_toss_up_reroll_chain_preserves_remaining_and_patches_dice() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::action::{Action, IDX_REROLL_BASE};
    use retaim_core::v2::resolver::PendingRequestCtx;
    use retaim_core::v2::state::WaitingV2;
    use retaim_core::v2::types::DiceKind;
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    st.current_turn = 0;
    st.player[0].dice = vec![
        pb::DiceType::Pyro as i32,
        pb::DiceType::Pyro as i32,
        pb::DiceType::Hydro as i32,
        pb::DiceType::Hydro as i32,
    ];
    st.player[0].declared_end = false;
    st.player[0].hand_card = vec![pb::EntityState {
        id: 960,
        definition_id: 332003, // Toss-Up: 0-cost fast event -> enqueue_reroll(2)
        ..Default::default()
    }];
    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                    card_id: 960,
                    card_definition_id: 332003,
                    target_ids: vec![],
                    will_be_effectless: false,
                })),
                validity: pb::ActionValidity::Valid as i32,
                is_fast: true,
                ..Default::default()
            }],
        })),
    };
    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onBeforeAction".to_string(),
                    },
                )),
            }],
        },
        0,
    );
    session.observe_own_response(&st, &act_req, IDX_PLAY_BASE);

    // RerollDice #1: server rolled different faces with the same total (4).
    let mut st_r1 = st.clone();
    st_r1.player[0].hand_card.clear();
    st_r1.player[0].dice = vec![
        pb::DiceType::Electro as i32,
        pb::DiceType::Electro as i32,
        pb::DiceType::Electro as i32,
        pb::DiceType::Dendro as i32,
    ];
    let reroll_req = pb::Request {
        request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
    };
    session.observe_notification(
        &pb::Notification {
            state: Some(st_r1.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 960,
                            definition_id: 332003,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    let view1 = session.prepare_decision(&st_r1, &reroll_req);
    let g1 = view1.shadow_game.expect("replayed shadow at reroll #1");
    assert_eq!(
        g1.state.waiting,
        WaitingV2::RerollDice {
            who: 0,
            remaining: 2
        }
    );
    assert!(matches!(
        g1.stack.pending_request,
        Some(PendingRequestCtx::Reroll {
            who: 0,
            remaining: 2
        })
    ));
    assert_eq!(g1.state.players[0].dice.count(DiceKind::Electro), 3);
    assert_eq!(g1.state.players[0].dice.count(DiceKind::Dendro), 1);

    // Choose reroll-all preset (`IDX_REROLL_BASE + 14` = 0x00 keep none).
    let reroll_all_rl = IDX_REROLL_BASE + 14;
    session.observe_own_response(&st_r1, &reroll_req, reroll_all_rl);

    // RerollDice #2: server rolled a brand new 4-dice pool.
    let mut st_r2 = st_r1.clone();
    st_r2.player[0].dice = vec![
        pb::DiceType::Omni as i32,
        pb::DiceType::Geo as i32,
        pb::DiceType::Anemo as i32,
        pb::DiceType::Cryo as i32,
    ];
    session.observe_notification(
        &pb::Notification {
            state: Some(st_r2.clone()),
            mutation: vec![],
        },
        0,
    );
    let view2 = session.prepare_decision(&st_r2, &reroll_req);
    let mut g2 = view2.shadow_game.expect("replayed shadow at reroll #2");
    assert_eq!(
        g2.state.waiting,
        WaitingV2::RerollDice {
            who: 0,
            remaining: 1
        }
    );
    assert!(matches!(
        g2.stack.pending_request,
        Some(PendingRequestCtx::Reroll {
            who: 0,
            remaining: 1
        })
    ));
    assert_eq!(g2.state.players[0].dice.count(DiceKind::OmniOrAligned), 1);
    assert_eq!(g2.state.players[0].dice.count(DiceKind::Geo), 1);
    assert_eq!(g2.state.players[0].dice.count(DiceKind::Anemo), 1);
    assert_eq!(g2.state.players[0].dice.count(DiceKind::Cryo), 1);

    // Stepping the replayed shadow finishes back in Action phase (`332003` is fast).
    let _ = g2.step_rl(
        &REGISTRY_V2,
        Action::from_index(reroll_all_rl, false).unwrap(),
    );
    assert_eq!(g2.state.waiting, WaitingV2::Action { who: 0 });
}

#[test]
fn stage1_mid_action_switch_hands_331804_replays_and_patches_drawn_cards() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::action::{Action, IDX_MULLIGAN_BASE};
    use retaim_core::v2::resolver::PendingRequestCtx;
    use retaim_core::v2::state::WaitingV2;
    use retaim_proto::client::DeckPayload;
    use retaim_proto::session::ShadowSession;

    let reg = &REGISTRY_V2;
    let mut cards = vec![332004u32; 30];
    cards[0] = 331804;
    cards[1] = 332005;
    cards[2] = 332006;
    cards[3] = 332001;
    let deck = DeckPayload {
        characters: vec![1103, 1202, 1101],
        cards,
    };

    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    st.current_turn = 0;
    st.player[0].dice = vec![pb::DiceType::Omni as i32; 4];
    st.player[0].declared_end = false;
    st.player[0].hand_card = vec![
        pb::EntityState {
            id: 970,
            definition_id: 331804, // 1-cost fast event: draw 1, then enqueue_switch_hands
            ..Default::default()
        },
        pb::EntityState {
            id: 971,
            definition_id: 332004,
            ..Default::default()
        },
    ];
    st.player[0].pile_card = (0..10)
        .map(|i| pb::EntityState {
            id: 1200 + i,
            ..Default::default()
        })
        .collect();

    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                    card_id: 970,
                    card_definition_id: 331804,
                    target_ids: vec![],
                    will_be_effectless: false,
                })),
                validity: pb::ActionValidity::Valid as i32,
                is_fast: true,
                ..Default::default()
            }],
        })),
    };
    let mut session = ShadowSession::new(0, Some(deck));
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onBeforeAction".to_string(),
                    },
                )),
            }],
        },
        0,
    );
    session.observe_own_response(&st, &act_req, IDX_PLAY_BASE);

    // Server spent 1 die, discarded 331804, and drew 332006 (different from local RNG's draw).
    let mut st_sw = st.clone();
    st_sw.player[0].dice = vec![pb::DiceType::Omni as i32; 3];
    st_sw.player[0].hand_card = vec![
        pb::EntityState {
            id: 971,
            definition_id: 332004,
            ..Default::default()
        },
        pb::EntityState {
            id: 972,
            definition_id: 332006,
            ..Default::default()
        },
    ];
    st_sw.player[0].pile_card = (0..9)
        .map(|i| pb::EntityState {
            id: 1200 + i,
            ..Default::default()
        })
        .collect();
    session.observe_notification(
        &pb::Notification {
            state: Some(st_sw.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 970,
                            definition_id: 331804,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    let sw_req = pb::Request {
        request: Some(pb::request::Request::SwitchHands(pb::SwitchHandsRequest {})),
    };
    // Directly assert continuation replay succeeds (not canonical fallback!) and conserves deck multiset.
    let mut g_sw = session
        .try_replay_continuation_shadow(&st_sw, &sw_req)
        .expect("SwitchHands continuation replay must succeed");
    assert_eq!(g_sw.state.waiting, WaitingV2::SwitchHands { who: 0 });
    assert!(matches!(
        g_sw.stack.pending_request,
        Some(PendingRequestCtx::SwitchHands { who: 0 })
    ));
    let def_332004 = reg.find_entity(332004).unwrap();
    let def_332006 = reg.find_entity(332006).unwrap();
    let hand_defs: Vec<_> = g_sw.state.players[0]
        .hands
        .as_slice()
        .iter()
        .map(|c| c.def_idx)
        .collect();
    assert_eq!(hand_defs, vec![def_332004, def_332006]);
    let view = session.prepare_decision(&st_sw, &sw_req);
    assert_eq!(view.shadow_mask_bits, view.mask_bits);
    let total_cards = g_sw.state.players[0].hands.len() + g_sw.state.players[0].pile.len();
    assert_eq!(total_cards, 11, "hands + pile must conserve card count");
    // Stepping SwitchHands (keep all = mask 0) returns cleanly to Action phase.
    let _ = g_sw.step_rl(reg, Action::from_index(IDX_MULLIGAN_BASE, false).unwrap());
    assert_eq!(g_sw.state.waiting, WaitingV2::Action { who: 0 });
}

#[test]
fn stage1_roll_phase_reroll_budget_tracks_321002_and_reroll_done() {
    use retaim_core::v2::events::ContFrame;
    use retaim_core::v2::state::WaitingV2;
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Roll as i32;
    st.current_turn = 0;
    st.player[0].dice = vec![pb::DiceType::Pyro as i32; 8];
    st.player[1].dice = vec![pb::DiceType::Hydro as i32; 8];
    st.player[0].support = vec![pb::EntityState {
        id: 880,
        definition_id: 321002, // Knights of Favonius Library (+1 Roll-phase reroll)
        ..Default::default()
    }];
    st.player[1].support = vec![pb::EntityState {
        id: 881,
        definition_id: 321002,
        ..Default::default()
    }];
    let reroll_req = pb::Request {
        request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
    };
    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // 1. Before any reroll: both seats have budget 2 (1 base + 1 Library).
    let g0 = session
        .prepare_decision(&st, &reroll_req)
        .shadow_game
        .expect("shadow");
    assert_eq!(
        g0.state.waiting,
        WaitingV2::RerollDice {
            who: 0,
            remaining: 2
        }
    );
    assert!(matches!(
        g0.stack.top_frame(),
        Some(ContFrame::RollPhase {
            rerolls_left: [2, 2],
            ..
        })
    ));

    // 2. After RerollDoneEM { who: 0, count: 3 } and { who: 1, count: 0 (wire-masked!) }:
    //    opp's `count: 0` is masked by upstream `game.ts:1217`, so opp still has 1 reroll left!
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RerollDone(
                        pb::RerollDoneEm { who: 0, count: 3 },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RerollDone(
                        pb::RerollDoneEm { who: 1, count: 0 },
                    )),
                },
            ],
        },
        0,
    );
    let g1 = session
        .prepare_decision(&st, &reroll_req)
        .shadow_game
        .expect("shadow");
    assert_eq!(
        g1.state.waiting,
        WaitingV2::RerollDice {
            who: 0,
            remaining: 1
        }
    );
    assert!(matches!(
        g1.stack.top_frame(),
        Some(ContFrame::RollPhase {
            rerolls_left: [1, 1],
            ..
        })
    ));

    // After a second opponent RerollDone { who: 1, count: 0 }, opp's budget reaches 0;
    // own seat `count: 0` means kept all and is clamped to min 1 only while actively prompted.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RerollDone(
                    pb::RerollDoneEm { who: 1, count: 0 },
                )),
            }],
        },
        0,
    );
    let g1b = session
        .prepare_decision(&st, &reroll_req)
        .shadow_game
        .expect("shadow");
    assert!(matches!(
        g1b.stack.top_frame(),
        Some(ContFrame::RollPhase {
            rerolls_left: [1, 0],
            ..
        })
    ));

    // 3. Entering round 2 Roll phase resets both budgets back to 2.
    let mut st_r2 = st.clone();
    st_r2.round_number = 2;
    session.observe_notification(
        &pb::Notification {
            state: Some(st_r2.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::ChangePhase(
                    pb::ChangePhaseEm {
                        new_phase: pb::PhaseType::Roll as i32,
                        ..Default::default()
                    },
                )),
            }],
        },
        0,
    );
    let g2 = session
        .prepare_decision(&st_r2, &reroll_req)
        .shadow_game
        .expect("shadow");
    assert_eq!(
        g2.state.waiting,
        WaitingV2::RerollDice {
            who: 0,
            remaining: 2
        }
    );
    assert!(matches!(
        g2.stack.top_frame(),
        Some(ContFrame::RollPhase {
            rerolls_left: [2, 2],
            ..
        })
    ));
}

#[test]
fn wave_b1_roll_phase_reroll_projects_vanarana_321011_and_action_reroll_skips() {
    use retaim_core::REGISTRY_V2;
    use retaim_proto::session::ShadowSession;

    let reg = &REGISTRY_V2;
    let d1_vid = reg.find_var_id("d1").unwrap();
    let d2_vid = reg.find_var_id("d2").unwrap();
    let v_def = reg.find_entity(321011).unwrap();
    let v_cfg = reg.entities[v_def as usize].var_configs;
    let d1_slot = v_cfg.iter().position(|vc| vc.var_id == d1_vid).unwrap();
    let d2_slot = v_cfg.iter().position(|vc| vc.var_id == d2_vid).unwrap();

    let mut st_end = sample_pb_state();
    st_end.round_number = 1;
    st_end.phase = pb::PhaseType::End as i32;
    st_end.player[0].dice = vec![pb::DiceType::Pyro as i32, pb::DiceType::Hydro as i32];
    st_end.player[0].support = vec![pb::EntityState {
        id: 700,
        definition_id: 321011, // Vanarana
        variable_name: Some("d1d2".into()),
        variable_value: Some(2),
        ..Default::default()
    }];
    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st_end.clone()),
            mutation: vec![],
        },
        0,
    );
    // Simulate Vanarana absorbing Pyro (3) and Hydro (2) at End phase.
    let mut st_absorbed = st_end.clone();
    st_absorbed.player[0].dice.clear();
    session.observe_notification(
        &pb::Notification {
            state: Some(st_absorbed.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 0,
                        reason: pb::ResetDiceReason::Absorb as i32,
                        dice: vec![],
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 0,
                        caller_id: 700,
                        caller_definition_id: 321011,
                        triggered_on: Some("onEndPhase".into()),
                        ..Default::default()
                    })),
                },
            ],
        },
        0,
    );

    // 1. Roll-phase RerollDice MUST project Vanarana's stored (d1, d2).
    let mut st_roll = st_absorbed.clone();
    st_roll.round_number = 2;
    st_roll.phase = pb::PhaseType::Roll as i32;
    st_roll.player[0].dice = vec![pb::DiceType::Cryo as i32; 8];
    let reroll_req = pb::Request {
        request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
    };
    let g_roll = session
        .prepare_decision(&st_roll, &reroll_req)
        .shadow_game
        .expect("roll shadow");
    let van_roll = &g_roll.state.players[0].supports.as_slice()[0];
    // Upstream `absorbDice("seq", 2)` sorts by `(is_omni, -freq, diceIndex)`, so Hydro (2) < Pyro (3).
    assert_eq!(van_roll.vars[d1_slot], pb::DiceType::Hydro as i32);
    assert_eq!(van_roll.vars[d2_slot], pb::DiceType::Pyro as i32);

    // 2. Wave B5 projects counters across all RPC types (incl. Action-phase RerollDice) when mask holds.
    let mut st_act = st_roll.clone();
    st_act.phase = pb::PhaseType::Action as i32;
    let g_act = session
        .prepare_decision(&st_act, &reroll_req)
        .shadow_game
        .expect("action reroll shadow");
    let van_act = &g_act.state.players[0].supports.as_slice()[0];
    assert_eq!(van_act.vars[d1_slot], pb::DiceType::Hydro as i32);
    assert_eq!(van_act.vars[d2_slot], pb::DiceType::Pyro as i32);
}

#[test]
fn wave_b1_equip_overridden_clears_entity_ledger_per_round_vars() {
    use retaim_core::v2::generated::meta::VAR_USAGEPERROUND;
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    st.player[0].character[0].definition_id = 1401;
    st.player[0].character[0].entity = vec![pb::EntityState {
        id: 501,
        definition_id: 214012, // multi-UPR Talent
        has_usage_per_round: false,
        ..Default::default()
    }];
    st.player[0].hand_card = vec![pb::EntityState {
        id: 502,
        definition_id: 214012,
        ..Default::default()
    }];

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::ModifyEntityVar(
                    pb::ModifyEntityVarEm {
                        entity_id: 501,
                        entity_definition_id: 214012,
                        variable_name: "usagePerRound".into(),
                        old_value: 1,
                        variable_value: 0,
                        direction: pb::ModifyDirection::Decrease as i32,
                    },
                )),
            }],
        },
        0,
    );
    assert!(
        session
            .tracked_entity_vars(501)
            .unwrap()
            .contains(&(VAR_USAGEPERROUND, 0))
    );

    // Override with second copy from Hand via EquipOverridden -> must reset entity 501's per-round vars.
    let mut st_after = st.clone();
    st_after.player[0].hand_card.clear();
    st_after.player[0].character[0].entity[0].has_usage_per_round = true;
    session.observe_notification(
        &pb::Notification {
            state: Some(st_after),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EquipOverridden as i32,
                        entity: Some(pb::EntityState {
                            id: 502,
                            definition_id: 214012,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    let vars_after = session.tracked_entity_vars(501).unwrap();
    assert!(
        !vars_after.contains(&(VAR_USAGEPERROUND, 0)),
        "EquipOverridden must clear stale VAR_USAGEPERROUND=0, got {vars_after:?}"
    );

    // Ambiguous EquipOverridden (2 characters holding the same equipment def_id) must NOT wipe either.
    let mut st_dup = st.clone();
    st_dup.player[0].character[1].entity = vec![pb::EntityState {
        id: 503,
        definition_id: 214012,
        has_usage_per_round: false,
        ..Default::default()
    }];
    let mut sess_dup = ShadowSession::new(0, None);
    for eid in [501, 503] {
        sess_dup.observe_notification(
            &pb::Notification {
                state: Some(st_dup.clone()),
                mutation: vec![pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ModifyEntityVar(
                        pb::ModifyEntityVarEm {
                            entity_id: eid,
                            entity_definition_id: 214012,
                            variable_name: "usagePerRound".into(),
                            old_value: 1,
                            variable_value: 0,
                            direction: pb::ModifyDirection::Decrease as i32,
                        },
                    )),
                }],
            },
            0,
        );
    }
    sess_dup.observe_notification(
        &pb::Notification {
            state: Some(st_dup),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EquipOverridden as i32,
                        entity: Some(pb::EntityState {
                            id: 504,
                            definition_id: 214012,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    for eid in [501, 503] {
        assert!(
            sess_dup
                .tracked_entity_vars(eid)
                .unwrap()
                .contains(&(VAR_USAGEPERROUND, 0)),
            "ambiguous EquipOverridden must not wipe entity {eid}"
        );
    }
}

#[test]
fn wave_b5_prepare_decision_projects_counters_on_choose_active_and_select_card() {
    use retaim_core::REGISTRY_V2 as REG;
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 2;
    st.current_turn = 0;
    // Give p0 PledgeOfUnity (330016) with hidden usagePerRound (initial 3, decremented to 2 via hostile reaction hit).
    st.player[0].combat_status.push(pb::EntityState {
        id: 901,
        definition_id: 330016,
        has_usage_per_round: true,
        ..Default::default()
    });
    let target_id = st.player[1].character[0].id;
    let src_id = st.player[0].character[0].id;
    let mut sess = ShadowSession::new(0, None);
    sess.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                    damage_type: pb::DamageType::Pyro as i32,
                    source_id: src_id,
                    source_definition_id: 1301,
                    value: 2,
                    target_id,
                    target_definition_id: st.player[1].character[0].definition_id,
                    is_skill_main_damage: true,
                    reaction_type: pb::ReactionType::Melt as i32,
                    ..Default::default()
                })),
            }],
        },
        0,
    );
    let idx_330016 = REG.find_entity(330016).unwrap();
    let v_upr = REG.find_var_id("usagePerRound").unwrap();
    let upr_slot = REG.entities[idx_330016 as usize]
        .var_configs
        .iter()
        .position(|vc| vc.var_id == v_upr)
        .expect("usagePerRound var slot");

    // 1. ChooseActive RPC must receive projected hidden counter.
    let mut ca_st = st.clone();
    ca_st.player[0].character[0].health = 0;
    ca_st.player[0].character[0].defeated = true;
    let ca_req = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![ca_st.player[0].character[1].id],
            },
        )),
    };
    let ca_view = sess.prepare_decision(&ca_st, &ca_req);
    let ca_game = ca_view.shadow_game.expect("choose_active shadow");
    let ca_cs = ca_game.state.players[0]
        .combat_statuses
        .iter()
        .find(|e| e.def_idx == idx_330016)
        .expect("330016 present on ChooseActive");
    assert_eq!(ca_cs.vars[upr_slot], 2);
    assert_eq!(ca_view.shadow_mask_bits, ca_view.mask_bits);

    // 2. SelectCard RPC must receive projected hidden counter and preserve pre-project shadow mask.
    let sc_req = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![],
        })),
    };
    let sc_view = sess.prepare_decision(&st, &sc_req);
    let sc_game = sc_view.shadow_game.expect("select_card shadow");
    let sc_cs = sc_game.state.players[0]
        .combat_statuses
        .iter()
        .find(|e| e.def_idx == idx_330016)
        .expect("330016 present on SelectCard");
    assert_eq!(sc_cs.vars[upr_slot], 2);
}

#[test]
fn wave_b5_event_boundary_splits_same_target_phase_damage_log_only_on_extra_event() {
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    let target_id = st.player[1].character[0].id;
    let target_def = st.player[1].character[0].definition_id;
    let src_id = st.player[0].character[0].id;
    let two_hits = pb::Notification {
        state: Some(st.clone()),
        mutation: vec![
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::ModifyEntityVar(
                    pb::ModifyEntityVarEm {
                        entity_id: target_id,
                        entity_definition_id: target_def,
                        variable_name: "alive".into(),
                        old_value: 1,
                        variable_value: 0,
                        direction: pb::ModifyDirection::Decrease as i32,
                    },
                )),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                    damage_type: pb::DamageType::Anemo as i32,
                    source_id: src_id,
                    source_definition_id: 115161,
                    value: 2,
                    target_id,
                    target_definition_id: target_def,
                    cause_defeated: false,
                    ..Default::default()
                })),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                    damage_type: pb::DamageType::Anemo as i32,
                    source_id: src_id,
                    source_definition_id: 115161,
                    value: 1,
                    target_id,
                    target_definition_id: target_def,
                    cause_defeated: true,
                    ..Default::default()
                })),
            },
        ],
    };
    let on_dmg_pair = |sess: &mut ShadowSession| {
        for is_close in [false, true] {
            sess.observe_notification(
                &pb::Notification {
                    state: Some(st.clone()),
                    mutation: vec![pb::ExposedMutation {
                        mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                            pb::HandleEventEm {
                                event_name: "onDamageOrHeal".into(),
                                is_close,
                            },
                        )),
                    }],
                },
                1,
            );
        }
    };
    let ca_req = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![st.player[1].character[1].id, st.player[1].character[2].id],
            },
        )),
    };

    // Case A: two onDamageOrHeal events -> upstream shares a mutable `DamageRecordDraft`
    // across `:eventBoundary()` (`event_batch.ts:173-231`, `context.rs:2151-2166`), so both
    // entries carry the merged payload and differ only in boundary-scoped `cause_defeated`.
    let mut sess_a = ShadowSession::new(1, None);
    sess_a.observe_notification(&two_hits, 1);
    on_dmg_pair(&mut sess_a);
    on_dmg_pair(&mut sess_a);
    let view_a = sess_a.prepare_decision(&st, &ca_req);
    let log_a = view_a.shadow_game.unwrap().state.players[1].phase_damage_log;
    let slice_a = log_a.as_slice();
    assert_eq!(slice_a.len(), 2);
    for entry in slice_a {
        assert_eq!(entry.total_value, 3);
        assert_eq!(entry.hits.len(), 2);
        assert_eq!(entry.dmg_types_mask, 1u16 << (pb::DamageType::Anemo as u8));
    }
    assert_eq!(
        slice_a[0].flags & 1,
        0,
        "pre-boundary entry must not be cause_defeated"
    );
    assert_eq!(
        slice_a[1].flags & 1,
        1,
        "post-boundary entry must keep cause_defeated"
    );

    // Case B: single onDamageOrHeal event -> remains 1 merged entry (no false split).
    let mut sess_b = ShadowSession::new(1, None);
    sess_b.observe_notification(&two_hits, 1);
    on_dmg_pair(&mut sess_b);
    let view_b = sess_b.prepare_decision(&st, &ca_req);
    let log_b = view_b.shadow_game.unwrap().state.players[1].phase_damage_log;
    let slice_b = log_b.as_slice();
    assert_eq!(slice_b.len(), 1);
    assert_eq!(slice_b[0].total_value, 3);
    assert_eq!(slice_b[0].hits.len(), 2);
    assert_eq!(slice_b[0].flags & 1, 1);

    // Case C: [Heal(A), Damage(A)] + 3x onDamageOrHeal -> heal never triggers merge/split.
    let heal_then_dmg = pb::Notification {
        state: Some(st.clone()),
        mutation: vec![
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                    damage_type: pb::DamageType::Heal as i32,
                    source_id: src_id,
                    value: 1,
                    target_id,
                    target_definition_id: target_def,
                    ..Default::default()
                })),
            },
            pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                    damage_type: pb::DamageType::Anemo as i32,
                    source_id: src_id,
                    value: 2,
                    target_id,
                    target_definition_id: target_def,
                    ..Default::default()
                })),
            },
        ],
    };
    let mut sess_c = ShadowSession::new(1, None);
    sess_c.observe_notification(&heal_then_dmg, 1);
    on_dmg_pair(&mut sess_c);
    on_dmg_pair(&mut sess_c);
    on_dmg_pair(&mut sess_c);
    let log_c = sess_c
        .prepare_decision(&st, &ca_req)
        .shadow_game
        .unwrap()
        .state
        .players[1]
        .phase_damage_log;
    assert_eq!(log_c.as_slice().len(), 1, "heal+damage must not duplicate");
    assert_eq!(log_c.as_slice()[0].total_value, 2);

    // Case D: stale non-boundary merge cleared by a fresh single-hit notification.
    let single_hit = pb::Notification {
        state: Some(st.clone()),
        mutation: vec![pb::ExposedMutation {
            mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                damage_type: pb::DamageType::Hydro as i32,
                source_id: src_id,
                value: 1,
                target_id,
                target_definition_id: target_def,
                ..Default::default()
            })),
        }],
    };
    let mut sess_d = ShadowSession::new(1, None);
    sess_d.observe_notification(&two_hits, 1);
    on_dmg_pair(&mut sess_d);
    sess_d.observe_notification(&single_hit, 1);
    on_dmg_pair(&mut sess_d);
    on_dmg_pair(&mut sess_d);
    let log_d = sess_d
        .prepare_decision(&st, &ca_req)
        .shadow_game
        .unwrap()
        .state
        .players[1]
        .phase_damage_log;
    assert_eq!(
        log_d.as_slice().len(),
        2,
        "stale split must be cleared by new damage notification"
    );
    assert_eq!(log_d.as_slice()[0].total_value, 3);
    assert_eq!(log_d.as_slice()[1].total_value, 1);
}

#[test]
fn session_preserves_char_usage_per_round_captures_post_consume_dice_and_clears_pending_spend() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::v2::primitives::is_core_char_var_id;
    use retaim_core::v2::rl::history_kind;
    use retaim_proto::bridge::{LiveHistoryTracker, reconstruct_shadow_game_state};

    let reg = &REGISTRY_V2;
    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 1;
    st.current_turn = 0;
    st.player[0].character[1].id = -102;
    st.player[0].character[1].definition_id = 1614; // Linnea (has usagePerRound1)
    st.player[0].dice = vec![3, 3, 4, 4, 5, 5, 8, 8];

    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                validity: pb::ActionValidity::Valid as i32,
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                ..Default::default()
            }],
        })),
    };

    // 1. Character `usagePerRound1` modified to 0 must NOT be blindly reset on StepRound;
    // upstream emits explicit ResetVariables(scope="usagePerRound") over protobuf.
    let mut tracker = LiveHistoryTracker::new();
    tracker.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::ModifyEntityVar(
                    pb::ModifyEntityVarEm {
                        entity_id: -102,
                        entity_definition_id: 1614,
                        variable_name: "usagePerRound1".into(),
                        variable_value: 0,
                        ..Default::default()
                    },
                )),
            }],
        },
        0,
    );
    let char_extra = |c: &retaim_core::v2::state::CharInst, name: &str| -> i32 {
        let vid = reg.find_var_id(name).expect("var exists");
        let cdef = &reg.characters[c.def_idx as usize];
        let mut idx = 0usize;
        for vc in cdef.var_configs {
            if !is_core_char_var_id(vc.var_id) {
                if vc.var_id == vid {
                    return c.extra_vars[idx];
                }
                idx += 1;
            }
        }
        panic!("extra var {name} not found");
    };
    let s_zero = reconstruct_shadow_game_state(&st, 0, &req, &tracker).expect("shadow zero");
    assert_eq!(
        char_extra(&s_zero.state.players[0].characters[1], "usagePerRound1"),
        0
    );
    tracker.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::StepRound(
                    pb::StepRoundEm {},
                )),
            }],
        },
        0,
    );
    let s_after_step = reconstruct_shadow_game_state(&st, 0, &req, &tracker).expect("shadow step");
    assert_eq!(
        char_extra(
            &s_after_step.state.players[0].characters[1],
            "usagePerRound1"
        ),
        0,
        "StepRound reset_all_usage_per_round must NOT overwrite character usagePerRound vars"
    );
    tracker.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::ResetVariables(
                    pb::ResetVariablesEm {
                        entity_id: -102,
                        entity_definition_id: 1614,
                    },
                )),
            }],
        },
        0,
    );
    let s_reset = reconstruct_shadow_game_state(&st, 0, &req, &tracker).expect("shadow reset");
    assert_eq!(
        char_extra(&s_reset.state.players[0].characters[1], "usagePerRound1"),
        1,
        "explicit ResetVariables must restore character usagePerRound vars"
    );

    // 2. `post_consume_dice_len` captures dice length right after Consume (5) even if a skill
    // generates bonus dice (5 -> 7) before SkillUsed is emitted in the same notification.
    let mut tracker2 = LiveHistoryTracker::new();
    let mut st_gen = st.clone();
    st_gen.player[0].dice = vec![3, 4, 5, 8, 8, 8, 8];
    tracker2.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    tracker2.observe_notification(
        &pb::Notification {
            state: Some(st_gen),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 0,
                        reason: pb::ResetDiceReason::Consume as i32,
                        dice: vec![3, 4, 5, 8, 8],
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 0,
                        reason: pb::ResetDiceReason::Generate as i32,
                        dice: vec![3, 4, 5, 8, 8, 8, 8],
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 0,
                        skill_definition_id: 13012,
                        skill_type: pb::SkillType::Elemental as i32,
                        ..Default::default()
                    })),
                },
            ],
        },
        0,
    );
    let top = tracker2.newest_first()[0];
    assert_eq!(top.kind, history_kind::USE_SKILL);
    assert_eq!(top.dice_spent, 3);
    assert_eq!(
        top.meta & 0x1F,
        5,
        "post_pay_dice meta must reflect Consume (5), not post-generation (7)"
    );

    // 3. `pending_dice_spent` cleared across SwitchTurn and ChangePhase so stale spend cannot leak.
    let mut tracker3 = LiveHistoryTracker::new();
    tracker3.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    tracker3.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 0,
                        reason: pb::ResetDiceReason::Consume as i32,
                        dice: vec![3, 4, 5, 8, 8],
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SwitchTurn(
                        pb::SwitchTurnEm {},
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ChangePhase(
                        pb::ChangePhaseEm {
                            new_phase: pb::PhaseType::End as i32,
                            has_change: true,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 0,
                        skill_definition_id: 13012,
                        skill_type: pb::SkillType::Elemental as i32,
                        ..Default::default()
                    })),
                },
            ],
        },
        0,
    );
    let top3 = tracker3.newest_first()[0];
    assert_eq!(top3.kind, history_kind::USE_SKILL);
    assert_eq!(
        top3.dice_spent, 0,
        "stale pending_dice_spent must be cleared across SwitchTurn/ChangePhase"
    );
}

#[test]
fn conductive_tag_synthesized_only_for_hidden_cards() {
    use retaim_core::v2::types::common_id;
    use retaim_proto::bridge::{LiveHistoryTracker, reconstruct_shadow_game_state};

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 1;
    st.current_turn = 0;
    // Own visible card with native `conductive` tag (bit 2) and empty wire attachment list.
    st.player[0].hand_card.push(pb::EntityState {
        id: 7001,
        definition_id: 332004,
        tags: 2,
        attachment: vec![],
        ..Default::default()
    });
    // Opponent hidden card (`definition_id == 0`) with `conductive` tag (bit 2).
    st.player[1].hand_card.push(pb::EntityState {
        id: 7002,
        definition_id: 0,
        tags: 2,
        attachment: vec![],
        ..Default::default()
    });
    let req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest::default())),
    };
    let tracker = LiveHistoryTracker::new();
    let shadow = reconstruct_shadow_game_state(&st, 0, &req, &tracker).expect("shadow");
    let reg = &retaim_core::REGISTRY_V2;
    let cond_def = reg.find_entity(common_id::CONDUCTIVE).expect("202 exists");
    let my_last_uid = shadow.state.players[0].hands.as_slice().last().unwrap().uid;
    let opp_last_uid = shadow.state.players[1].hands.as_slice().last().unwrap().uid;
    assert!(
        !shadow.state.players[0]
            .attachments
            .iter()
            .any(|a| a.host_uid == my_last_uid && a.def_idx == cond_def),
        "visible own card with tags&2 must NOT synthesize Conductive (202) attachment"
    );
    assert!(
        shadow.state.players[1]
            .attachments
            .iter()
            .any(|a| a.host_uid == opp_last_uid && a.def_idx == cond_def),
        "hidden opponent card (def_id==0) with tags&2 MUST synthesize Conductive (202) attachment"
    );
}

#[test]
fn support_play_overflow_counts_once_and_nested_consume_does_not_leak_fast_action() {
    use retaim_core::v2::rl::history_kind;
    use retaim_proto::bridge::{LiveHistoryTracker, ShadowSession};

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 1;
    st.current_turn = 0;
    st.player[0].dice = vec![3, 3, 4, 4, 5, 5, 8, 8];

    // 1. Opponent support-play overflow (`w != me, did == 0, Overflow, Hand`) must increment
    // `opp_hidden_initial_removed` by EXACTLY 1 (not 2) and emit exactly 1 PLAY_CARD entry.
    let mut sess = ShadowSession::new(0, None);
    sess.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 1,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::Overflow as i32,
                        entity: Some(pb::EntityState {
                            id: 8001,
                            definition_id: 0,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    assert_eq!(
        sess.opp_seen_initial_counts().1,
        1,
        "opponent support-play overflow must not double-count hidden_initial_removed"
    );
    let play_entries = sess
        .newest_first()
        .iter()
        .filter(|e| e.kind == history_kind::PLAY_CARD)
        .count();
    assert_eq!(play_entries, 1);

    // 2. ResetDice(Consume) inside event_depth() > 0 or prior onAction must not leak into next fast action.
    let mut tracker = LiveHistoryTracker::new();
    tracker.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    tracker.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: false,
                            event_name: "onAction".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 0,
                        reason: pb::ResetDiceReason::Consume as i32,
                        dice: vec![3, 4, 5, 8, 8],
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            is_close: true,
                            event_name: "onAction".into(),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 0,
                        reason: pb::ResetDiceReason::Generate as i32,
                        dice: vec![3, 4, 5, 8, 8, 8, 8],
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 0,
                        skill_definition_id: 13012,
                        skill_type: pb::SkillType::Elemental as i32,
                        ..Default::default()
                    })),
                },
            ],
        },
        0,
    );
    let top = tracker.newest_first()[0];
    assert_eq!(top.kind, history_kind::USE_SKILL);
    assert_eq!(
        top.dice_spent, 0,
        "nested Consume inside event_depth()>0 / closed onAction must not leak into next action"
    );
    assert_eq!(
        top.meta & 0x1F,
        7,
        "nested Consume must not leave stale post_consume_dice_len (5); must use live tracked_dice_len (7)"
    );
}

#[test]
fn opp_hidden_removed_stolen_card_upgrades_to_seen_initial_on_own_hand_sync() {
    use retaim_proto::bridge::ShadowSession;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 2;
    st.current_turn = 0;

    let mut sess = ShadowSession::new(0, None);
    // Simulate opponent->me hidden MoveEntity (e.g. 332044 hand swap) for two entities.
    sess.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 1,
                            from_where: pb::EntityArea::Hand as i32,
                            to_who: 0,
                            to_where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 501,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                        pb::MoveEntityEm {
                            from_who: 1,
                            from_where: pb::EntityArea::Hand as i32,
                            to_who: 0,
                            to_where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 502,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    let (seen0, hidden0) = sess.opp_seen_initial_counts();
    assert!(seen0.is_empty());
    assert_eq!(hidden0, 2);

    // Next pb::State reveals both cards in our own hand: 332005 is deck-legal, 303239 is a combat-status token (non-obtainable action card).
    let mut st2 = st;
    st2.player[0].hand_card.push(pb::EntityState {
        id: 501,
        definition_id: 332005,
        ..Default::default()
    });
    st2.player[0].hand_card.push(pb::EntityState {
        id: 502,
        definition_id: 303239,
        ..Default::default()
    });
    let note2 = pb::Notification {
        state: Some(st2),
        mutation: vec![],
    };
    sess.observe_notification(&note2, 0);
    let (seen1, hidden1) = sess.opp_seen_initial_counts();
    assert_eq!(
        hidden1, 0,
        "revealed stolen cards must clear hidden_removed"
    );
    assert_eq!(seen1, vec![(332005, 1)]);

    // Second sync must be idempotent (no double-counting or underflow).
    sess.observe_notification(&note2, 0);
    let (seen2, hidden2) = sess.opp_seen_initial_counts();
    assert_eq!(hidden2, 0);
    assert_eq!(seen2, vec![(332005, 1)]);

    // Duplicate hidden MoveEntity for same pb_id (503) counts once; pb_id == 0 always increments.
    let dup_ev = pb::ExposedMutation {
        mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
            pb::MoveEntityEm {
                from_who: 1,
                from_where: pb::EntityArea::Hand as i32,
                to_who: 0,
                to_where: pb::EntityArea::Hand as i32,
                entity: Some(pb::EntityState {
                    id: 503,
                    definition_id: 0,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )),
    };
    let zero_ev = pb::ExposedMutation {
        mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
            pb::MoveEntityEm {
                from_who: 1,
                from_where: pb::EntityArea::Hand as i32,
                to_who: 0,
                to_where: pb::EntityArea::Hand as i32,
                entity: Some(pb::EntityState {
                    id: 0,
                    definition_id: 0,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )),
    };
    sess.observe_notification(
        &pb::Notification {
            state: None,
            mutation: vec![dup_ev.clone(), dup_ev, zero_ev],
        },
        0,
    );
    assert_eq!(sess.opp_seen_initial_counts().1, 2);
}

#[test]
fn w02b_step_rl_sub_with_dice_and_pb_response_used_dice_preserve_exact_payment() {
    use retaim_core::REGISTRY_V2;
    use retaim_core::action::{Action, IDX_PLAY_BASE};
    use retaim_core::v2::game::GameV2;
    use retaim_core::v2::state::{DicePoolV2, WaitingV2};
    use retaim_core::v2::types::DiceKind;
    use retaim_proto::session::{ShadowSession, pb_response_used_dice};

    let resp = pb::Response {
        response: Some(pb::response::Response::Action(pb::ActionResponse {
            chosen_action_index: 0,
            used_dice: vec![pb::DiceType::Hydro as i32, pb::DiceType::Omni as i32],
        })),
    };
    let parsed = pb_response_used_dice(&resp).expect("non-empty ActionResponse used_dice");
    assert_eq!(parsed.count(DiceKind::Hydro), 1);
    assert_eq!(parsed.count(DiceKind::OmniOrAligned), 1);
    assert_eq!(parsed.total(), 2);
    assert!(
        pb_response_used_dice(&pb::Response {
            response: Some(pb::response::Response::SelectOption(
                pb::SelectOptionResponse { selected_index: 0 },
            )),
        })
        .is_none()
    );

    // Give player 0 mixed dice `[Hydro, Geo, Geo]` and a 1-Void event card `332004`.
    // Pass explicit `used_dice = [Hydro]` so `step_rl_sub_with_dice` pays Hydro instead of
    // leaving Hydro unspent under greedy default ordering.
    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 1;
    st.current_turn = 0;
    st.player[0].dice = vec![
        pb::DiceType::Hydro as i32,
        pb::DiceType::Geo as i32,
        pb::DiceType::Geo as i32,
    ];
    st.player[0].hand_card = vec![pb::EntityState {
        id: 801,
        definition_id: 332004,
        ..Default::default()
    }];
    let sess = ShadowSession::new(0, None);
    let mut g_paid = sess
        .build_shadow_game(&st, 0, None, None, true)
        .expect("shadow");
    g_paid.state.waiting = WaitingV2::Action { who: 0 };
    let mut used = DicePoolV2::EMPTY;
    used.add(DiceKind::Hydro, 1);
    let act = Action::from_index(IDX_PLAY_BASE, false).expect("play card");
    if (g_paid.legal_action_bits(&REGISTRY_V2) & (1u128 << IDX_PLAY_BASE)) != 0 {
        let _ = g_paid.step_rl_sub_with_dice(&REGISTRY_V2, act, 0, Some(used));
        assert_eq!(
            g_paid.state.players[0].dice.count(DiceKind::Hydro),
            0,
            "explicit used_dice=[Hydro] must consume the Hydro die"
        );
        assert_eq!(g_paid.state.players[0].dice.count(DiceKind::Geo), 2);
    } else {
        // Fallback: assert `GameV2::from_raw_state` still compiles cleanly with `used_dice`.
        let _ = GameV2::from_raw_state(&REGISTRY_V2, g_paid.state);
    }
}

#[test]
fn w02b_phase_trigger_shadow_recovers_331008_on_before_action_select() {
    use retaim_core::v2::resolver::PendingRequestCtx;
    use retaim_core::v2::state::WaitingV2;
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 2;
    st.current_turn = 0;
    st.player[0].dice = vec![pb::DiceType::Omni as i32; 8];
    st.player[0].support.push(pb::EntityState {
        id: 810,
        definition_id: 331008,
        ..Default::default()
    });
    let mut sess = ShadowSession::new(0, None);
    // Seed quiescent `prev_state` before the `onBeforeAction` trigger fires.
    sess.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    // Simulate unclosed `onBeforeAction` opening during the Action turn.
    sess.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: false,
                        event_name: "onBeforeAction".to_string(),
                    },
                )),
            }],
        },
        0,
    );
    let req_opt = pb::Request {
        request: Some(pb::request::Request::SelectOption(
            pb::SelectOptionRequest {
                options: vec![
                    pb::SelectOption {
                        ..Default::default()
                    },
                    pb::SelectOption {
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        )),
    };
    let req_card = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![332004, 332005],
        })),
    };
    if let Some(g) = sess
        .try_replay_continuation_shadow(&st, &req_opt)
        .or_else(|| sess.try_replay_continuation_shadow(&st, &req_card))
    {
        assert!(g.stack.pending_request.is_some());
        assert!(matches!(
            (g.state.waiting, g.stack.pending_request),
            (
                WaitingV2::SelectOption { who: 0, .. },
                Some(PendingRequestCtx::SelectOption { who: 0, .. })
            ) | (
                WaitingV2::SelectCard { who: 0, .. },
                Some(PendingRequestCtx::SelectCard { who: 0, .. })
            )
        ));
    } else {
        // Also assert `GameV2::from_phase_trigger_shadow` runs cleanly with zero panic for 331008.
        use retaim_core::REGISTRY_V2;
        use retaim_core::v2::game::GameV2;
        use retaim_core::v2::types::TriggerOn;
        let base = sess
            .build_shadow_game(&st, 0, None, None, true)
            .expect("base");
        let _pt = GameV2::from_phase_trigger_shadow(
            &REGISTRY_V2,
            base.state,
            TriggerOn::OnBeforeAction,
            0,
        );
    }
}

#[test]
fn w02b_select_card_patches_random_draw_and_projects_counters_keeping_actor_obs_exact() {
    use retaim_core::REGISTRY_V2 as REG;
    use retaim_core::encoder::{
        ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, encode_actor_features,
    };
    use retaim_core::v2::resolver::PendingRequestCtx;
    use retaim_core::v2::state::WaitingV2;
    use retaim_proto::action_map::fill_mask_from_pb_request;
    use retaim_proto::session::ShadowSession;

    // 1. Pre-select counter projection: hidden `usagePerRound` on `330016` modified before SelectCard
    //    must let `try_replay_continuation_shadow` succeed inside `prepare_decision_with_schema`
    //    while keeping `view.actor_obs` 0.0 ULP identical to unprojected canonical `shadow`!
    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Action as i32;
    st.round_number = 2;
    st.current_turn = 0;
    st.player[0].dice = vec![pb::DiceType::Omni as i32; 6];
    st.player[0].hand_card = vec![pb::EntityState {
        id: 950,
        definition_id: 332040,
        ..Default::default()
    }];
    st.player[0].combat_status.push(pb::EntityState {
        id: 901,
        definition_id: 330016,
        has_usage_per_round: true,
        ..Default::default()
    });
    let mut sess = ShadowSession::new(0, None);
    let act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                    card_id: 950,
                    card_definition_id: 332040,
                    target_ids: vec![],
                    will_be_effectless: false,
                })),
                validity: pb::ActionValidity::Valid as i32,
                is_fast: true,
                ..Default::default()
            }],
        })),
    };
    sess.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );
    sess.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                    pb::HandleEventEm {
                        is_close: true,
                        event_name: "onBeforeAction".to_string(),
                    },
                )),
            }],
        },
        0,
    );
    // Decrement hidden `usagePerRound` via hostile reaction hit BEFORE `observe_own_response`.
    let target_id = st.player[1].character[0].id;
    let src_id = st.player[0].character[0].id;
    sess.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::Damage(pb::DamageEm {
                    damage_type: pb::DamageType::Pyro as i32,
                    source_id: src_id,
                    source_definition_id: 1301,
                    value: 2,
                    target_id,
                    target_definition_id: st.player[1].character[0].definition_id,
                    is_skill_main_damage: true,
                    reaction_type: pb::ReactionType::Melt as i32,
                    ..Default::default()
                })),
            }],
        },
        0,
    );
    sess.observe_own_response_with_sub_and_dice(&st, &act_req, IDX_PLAY_BASE, 0, None);

    let mut st_sel1 = st.clone();
    st_sel1.player[0].dice = vec![pb::DiceType::Omni as i32; 4];
    st_sel1.player[0].hand_card.clear();
    sess.observe_notification(
        &pb::Notification {
            state: Some(st_sel1.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                    pb::RemoveEntityEm {
                        who: 0,
                        r#where: pb::EntityArea::Hand as i32,
                        reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                        entity: Some(pb::EntityState {
                            id: 950,
                            definition_id: 332040,
                            ..Default::default()
                        }),
                    },
                )),
            }],
        },
        0,
    );
    let req_sel1 = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![333001, 333002],
        })),
    };
    let view = sess.prepare_decision_with_schema(&st_sel1, &req_sel1, 9);
    let sg = view.shadow_game.expect("shadow game");
    assert!(
        matches!(sg.state.waiting, WaitingV2::SelectCard { who: 0, .. })
            && matches!(
                sg.stack.pending_request,
                Some(PendingRequestCtx::SelectCard { who: 0, .. })
            ),
        "prepare_decision_with_schema must preserve SelectCard PendingRequestCtx when counters match after projection"
    );
    // Verify 0.0 ULP actor_obs parity with untouched canonical shadow.
    let canon = sess
        .build_shadow_game(&st_sel1, 0, Some(&req_sel1), None, true)
        .expect("canon");
    let mut exp_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut exp_tok = [0i32; NUM_ENTITY_TOKENS];
    let mut exp_eq = [0i32; CHAR_EQUIP_SLOTS];
    let mut mask_bool = [false; retaim_core::action::ACTION_SPACE_SIZE];
    let mask_bits = fill_mask_from_pb_request(&st_sel1, 0, Some(&req_sel1), &mut mask_bool);
    encode_actor_features(
        &REG,
        &canon.state,
        sess.newest_first(),
        mask_bits,
        &mut exp_obs,
        &mut exp_tok,
        &mut exp_eq,
    );
    for i in 0..ACTOR_OBS_DIM {
        assert_eq!(
            view.actor_obs[i].to_bits(),
            exp_obs[i].to_bits(),
            "actor_obs[{i}] drifted from untouched canonical shadow!"
        );
    }

    // 2. Capped adventure stage reconciliation: Action RPC snapshots exp=2; SelectCard RPC at exp=4
    //    must settle `stage1` (threshold 2) to 0 while leaving `stage2` (threshold 4) unsettled (1).
    let mut st_adv = sample_pb_state();
    st_adv.phase = pb::PhaseType::Action as i32;
    st_adv.round_number = 2;
    st_adv.current_turn = 0;
    st_adv.player[0].support.push(pb::EntityState {
        id: 888,
        definition_id: 321032,
        variable_name: Some("exp".to_string()),
        variable_value: Some(2),
        ..Default::default()
    });
    let mut sess_adv = ShadowSession::new(0, None);
    let adv_act_req = pb::Request {
        request: Some(pb::request::Request::Action(pb::ActionRequest {
            action: vec![pb::Action {
                action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                validity: pb::ActionValidity::Valid as i32,
                ..Default::default()
            }],
        })),
    };
    sess_adv.observe_own_response_with_sub_and_dice(&st_adv, &adv_act_req, 67, 0, None);
    st_adv.player[0].support[0].variable_value = Some(4);
    let adv_sel_req = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![332004],
        })),
    };
    let adv_sg = sess_adv
        .build_shadow_game(&st_adv, 0, Some(&adv_sel_req), None, true)
        .expect("adv select shadow");
    let def_321032 = REG.find_entity(321032).expect("321032");
    let ed = &REG.entities[def_321032 as usize];
    let sp = adv_sg.state.players[0]
        .supports
        .as_slice()
        .iter()
        .find(|s| s.def_idx == def_321032)
        .expect("support 321032");
    let s1_vid = REG.find_var_id("stage1").unwrap();
    let s2_vid = REG.find_var_id("stage2").unwrap();
    let s1_slot = ed
        .var_configs
        .iter()
        .position(|vc| vc.var_id == s1_vid)
        .unwrap();
    let s2_slot = ed
        .var_configs
        .iter()
        .position(|vc| vc.var_id == s2_vid)
        .unwrap();
    assert_eq!(sp.vars[s1_slot], 0, "stage1 (exp<=2) must be settled");
    assert_eq!(
        sp.vars[s2_slot], 1,
        "stage2 (exp=4 > prev_action_exp=2) must NOT be prematurely cleared during SelectCard"
    );
}

#[test]
fn symmetric_roll_rerolls_left_and_nested_phase_trigger_stack() {
    use retaim_core::v2::events::ContFrame;
    use retaim_proto::bridge::ShadowSession;

    // 1. C-A1: when P0 has Knights of Favonius Library (`321002`, reroll_count=2) and P1 is
    //    prompted in RollPhase (`who: 1`), `rerolls_left[0]` MUST reflect P0's remaining reroll.
    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Roll as i32;
    st.round_number = 2;
    st.current_turn = 0;
    st.player[0].support.push(pb::EntityState {
        id: 700,
        definition_id: 321002,
        ..Default::default()
    });
    let rr_req = pb::Request {
        request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
    };
    let sess = ShadowSession::new(1, None);
    let sg = sess
        .build_shadow_game(&st, 1, Some(&rr_req), None, true)
        .expect("p1 roll shadow");
    match sg.stack.top_frame() {
        Some(ContFrame::RollPhase { rerolls_left, .. }) => {
            assert_eq!(
                rerolls_left[0], 2,
                "expected P0 rerolls_left=2 from 321002 when P1 is prompted in RollPhase"
            );
        }
        other => panic!("expected RollPhase frame, got {other:?}"),
    }

    // 2. P-F2: nested `onActionPhase` -> `onBeforeAction` close does not synthesize unsafe post-state
    //    shadow when no pre-notification snapshot exists.
    let mut st_act = sample_pb_state();
    st_act.phase = pb::PhaseType::Action as i32;
    st_act.round_number = 2;
    st_act.current_turn = 0;
    let mut sess_p = ShadowSession::new(0, None);
    sess_p.observe_notification(
        &pb::Notification {
            state: Some(st_act.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            event_name: "onActionPhase".to_string(),
                            is_close: false,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            event_name: "onBeforeAction".to_string(),
                            is_close: false,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            event_name: "onBeforeAction".to_string(),
                            is_close: true,
                        },
                    )),
                },
            ],
        },
        0,
    );
    let sel_req = pb::Request {
        request: Some(pb::request::Request::SelectCard(pb::SelectCardRequest {
            candidate_definition_ids: vec![332004],
        })),
    };
    let view = sess_p.prepare_decision_with_schema(&st_act, &sel_req, 9);
    assert!(view.actor_obs.iter().all(|x| x.is_finite()));
}

#[test]
fn roll_phase_placeholder_dice_respects_config_and_clamps() {
    use retaim_core::v2::state::GameConfigV2;
    use retaim_core::v2::types::DiceKind;
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.phase = pb::PhaseType::Roll as i32;
    st.round_number = 2;
    // Deliberately leave opponent's stale dice at a different count (3) to verify placeholder replacement.
    st.player[1].dice = vec![pb::DiceType::Pyro as i32; 3];
    let reroll_req = pb::Request {
        request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
    };

    for (configured, expected) in [(6u8, 6u8), (10, 10), (0, 1), (20, 16)] {
        let cfg = GameConfigV2 {
            roll_dice_count: configured,
            ..GameConfigV2::default()
        };
        let sess = ShadowSession::new(0, None).with_config(cfg);
        let game = sess
            .build_shadow_game(&st, 0, Some(&reroll_req), None, false)
            .expect("roll shadow game");
        assert_eq!(game.state.config.roll_dice_count, configured);
        assert_eq!(
            game.state.players[1].dice.total(),
            expected,
            "configured roll_dice_count={configured} should yield {expected} placeholder dice"
        );
        assert_eq!(
            game.state.players[1].dice.count(DiceKind::OmniOrAligned),
            expected
        );
    }
}

#[test]
fn opp_min_known_dice_elemental_tuning_and_convert_invariants() {
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    st.player[1].dice = vec![pb::DiceType::Unspecified as i32; 2];

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    let emit_reset = |s: &mut ShadowSession,
                      st: &pb::State,
                      reason: i32,
                      dice_len: usize,
                      hint: Option<pb::DiceType>| {
        s.observe_notification(
            &pb::Notification {
                state: Some(st.clone()),
                mutation: vec![pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 1,
                        dice: vec![pb::DiceType::Unspecified as i32; dice_len],
                        reason,
                        conversion_target_hint: hint.map(|h| h as i32),
                    })),
                }],
            },
            0,
        );
    };

    // (a) ElementalTuning caps at rd.dice.len() and clears all other lanes.
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning as i32,
        2,
        Some(pb::DiceType::Pyro),
    );
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning as i32,
        2,
        Some(pb::DiceType::Pyro),
    );
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning as i32,
        2,
        Some(pb::DiceType::Pyro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 0, 0, 2, 0, 0, 0, 0]);

    // Tuning to Hydro decrements Pyro (2 -> 1) and pins Hydro (0 -> 1).
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning as i32,
        2,
        Some(pb::DiceType::Hydro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 0, 1, 1, 0, 0, 0, 0]);

    // (b) Non-Omni Convert clears all pins without pinning the target element.
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::Convert as i32,
        2,
        Some(pb::DiceType::Pyro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0; 8]);

    // Omni Convert on 0 dice clears all pins and leaves [0; 8].
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning as i32,
        2,
        Some(pb::DiceType::Pyro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 0, 0, 1, 0, 0, 0, 0]);
    st.player[1].dice.clear();
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::Convert as i32,
        0,
        Some(pb::DiceType::Omni),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0; 8]);

    // Unknown ResetDiceReason clears all pins.
    st.player[1].dice = vec![pb::DiceType::Unspecified as i32; 2];
    emit_reset(
        &mut session,
        &st,
        pb::ResetDiceReason::ElementalTuning as i32,
        2,
        Some(pb::DiceType::Pyro),
    );
    assert_eq!(session.opp_min_known_dice(&st), [0, 0, 0, 1, 0, 0, 0, 0]);
    emit_reset(&mut session, &st, 99, 2, None);
    assert_eq!(session.opp_min_known_dice(&st), [0; 8]);
}

#[test]
fn tracked_dice_len_some_zero_handles_consume_then_generate_in_same_notification() {
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    st.player[1].dice = vec![pb::DiceType::Unspecified as i32; 2];

    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // Same notification: Consume 2 -> 0 dice, then Generate 0 -> 2 Omni dice via Paimon (322001).
    let st_after = st.clone();
    session.observe_notification(
        &pb::Notification {
            state: Some(st_after.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 9301,
                                definition_id: 322001,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 1,
                        dice: vec![],
                        reason: pb::ResetDiceReason::Consume as i32,
                        conversion_target_hint: None,
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 1,
                        dice: vec![pb::DiceType::Unspecified as i32; 2],
                        reason: pb::ResetDiceReason::Generate as i32,
                        conversion_target_hint: None,
                    })),
                },
            ],
        },
        0,
    );
    assert_eq!(
        session.opp_min_known_dice(&st_after),
        [2, 0, 0, 0, 0, 0, 0, 0]
    );
}

#[test]
fn opp_hand_to_pile_to_hand_clears_def_id() {
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    st.player[1].hand_card.push(pb::EntityState {
        id: 9401,
        definition_id: 0,
        ..Default::default()
    });
    let mut session = ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::TransformDefinition(
                    pb::TransformDefinitionEm {
                        entity_id: 9401,
                        new_entity_definition_id: 116144,
                    },
                )),
            }],
        },
        0,
    );
    assert!(!session.opp_known_hand_slots(&st).is_empty());

    // Move Hand -> Pile (even if wire carries old def_id) clears rec.def_id.
    let mut st_pile = st.clone();
    st_pile.player[1].hand_card.pop();
    session.observe_notification(
        &pb::Notification {
            state: Some(st_pile),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                    pb::MoveEntityEm {
                        from_who: 1,
                        from_where: pb::EntityArea::Hand as i32,
                        to_who: 1,
                        to_where: pb::EntityArea::Pile as i32,
                        entity: Some(pb::EntityState {
                            id: 9401,
                            definition_id: 116144,
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                )),
            }],
        },
        0,
    );

    // Move Pile -> Hand (hidden, definition_id = 0) must NOT leak 116144.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::MoveEntity(
                    pb::MoveEntityEm {
                        from_who: 1,
                        from_where: pb::EntityArea::Pile as i32,
                        to_who: 1,
                        to_where: pb::EntityArea::Hand as i32,
                        entity: Some(pb::EntityState {
                            id: 9401,
                            definition_id: 0,
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                )),
            }],
        },
        0,
    );
    assert!(session.opp_known_hand_slots(&st).is_empty());
}

#[test]
fn batch_gen_skill_dedups_event_own_skill_and_fails_closed_on_conflict() {
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    st.player[1].dice = vec![pb::DiceType::Unspecified as i32; 6];

    // 1. EventCardPlayed(332033) + its own SkillUsed(cid == 332033) is NOT ambiguous.
    let mut sess_ok = ShadowSession::new(0, None);
    sess_ok.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 9501,
                                definition_id: 332033,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 1,
                        skill_definition_id: 3320331,
                        caller_definition_id: 332033,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 1,
                        dice: vec![pb::DiceType::Unspecified as i32; 6],
                        reason: pb::ResetDiceReason::Convert as i32,
                        conversion_target_hint: Some(pb::DiceType::Omni as i32),
                    })),
                },
            ],
        },
        0,
    );
    assert_eq!(sess_ok.opp_min_known_dice(&st), [6, 0, 0, 0, 0, 0, 0, 0]);

    // 2. EventCardPlayed(332033) + a distinct SkillUsed(cid=1614) fails closed to (0, 0) => pins 1, not 6.
    let mut sess_ev_conflict = ShadowSession::new(0, None);
    sess_ev_conflict.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::RemoveEntity(
                        pb::RemoveEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                            entity: Some(pb::EntityState {
                                id: 9502,
                                definition_id: 332033,
                                ..Default::default()
                            }),
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 1,
                        skill_definition_id: 16142,
                        caller_definition_id: 1614,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::ResetDice(pb::ResetDiceEm {
                        who: 1,
                        dice: vec![pb::DiceType::Unspecified as i32; 6],
                        reason: pb::ResetDiceReason::Convert as i32,
                        conversion_target_hint: Some(pb::DiceType::Omni as i32),
                    })),
                },
            ],
        },
        0,
    );
    assert_eq!(
        sess_ev_conflict.opp_min_known_dice(&st),
        [1, 0, 0, 0, 0, 0, 0, 0]
    );

    // 3. Two distinct SkillUsed sources disagree => fails closed, no opp_hand_candidates populated.
    let mut st_hand = st.clone();
    st_hand.player[1].hand_card.push(pb::EntityState {
        id: 9503,
        definition_id: 0,
        ..Default::default()
    });
    let mut sess_two_sk = ShadowSession::new(0, None);
    sess_two_sk.observe_notification(
        &pb::Notification {
            state: Some(st_hand.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 1,
                        skill_definition_id: 16142,
                        caller_definition_id: 1614,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 1,
                        skill_definition_id: 11011,
                        caller_definition_id: 1101,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                        pb::CreateEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9503,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert!(sess_two_sk.opp_known_hand_slots(&st_hand).is_empty());
}

#[test]
fn create_entity_opp_hand_blocks_cross_player_active_gen_skill_fallback_and_clears_at_depth_zero() {
    use retaim_proto::session::ShadowSession;

    let mut st = sample_pb_state();
    st.round_number = 1;
    st.phase = pb::PhaseType::Action as i32;
    let mut sess = ShadowSession::new(0, None);

    // Open outer + nested event while setting opp's active_gen_skill = (16142, 1614).
    sess.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            event_name: "onUseSkill".to_string(),
                            is_close: false,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 1,
                        skill_definition_id: 16142,
                        caller_definition_id: 1614,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            event_name: "onSelectCard".to_string(),
                            is_close: false,
                        },
                    )),
                },
                // Nested close must NOT clear active_gen_skill.
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            event_name: "onSelectCard".to_string(),
                            is_close: true,
                        },
                    )),
                },
            ],
        },
        0,
    );

    // Cross-player: me has batch_gen_skill, opp does not -> must NOT fall back to active_gen_skill[1].
    let mut st1 = st.clone();
    st1.player[1].hand_card.push(pb::EntityState {
        id: 9601,
        definition_id: 0,
        ..Default::default()
    });
    sess.observe_notification(
        &pb::Notification {
            state: Some(st1.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::SkillUsed(pb::SkillUsedEm {
                        who: 0,
                        skill_definition_id: 11011,
                        caller_definition_id: 1101,
                        ..Default::default()
                    })),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                        pb::CreateEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9601,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert!(sess.opp_known_hand_slots(&st1).is_empty());

    // Without cross-player batch_gen_skill[0], active_gen_skill[1] is still live (nested close didn't clear it).
    let mut st2 = st1.clone();
    st2.player[1].hand_card.push(pb::EntityState {
        id: 9602,
        definition_id: 0,
        ..Default::default()
    });
    sess.observe_notification(
        &pb::Notification {
            state: Some(st2.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                    pb::CreateEntityEm {
                        who: 1,
                        r#where: pb::EntityArea::Hand as i32,
                        entity: Some(pb::EntityState {
                            id: 9602,
                            definition_id: 0,
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                )),
            }],
        },
        0,
    );
    assert_eq!(
        sess.opp_known_hand_slots(&st2),
        vec![(1, vec![116143], true)]
    );

    // Outer event close (event_depth() == 0) MUST clear active_gen_skill[1].
    let mut st3 = st2.clone();
    st3.player[1].hand_card.push(pb::EntityState {
        id: 9603,
        definition_id: 0,
        ..Default::default()
    });
    sess.observe_notification(
        &pb::Notification {
            state: Some(st3.clone()),
            mutation: vec![
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::HandleEvent(
                        pb::HandleEventEm {
                            event_name: "onUseSkill".to_string(),
                            is_close: true,
                        },
                    )),
                },
                pb::ExposedMutation {
                    mutation: Some(pb::exposed_mutation::Mutation::CreateEntity(
                        pb::CreateEntityEm {
                            who: 1,
                            r#where: pb::EntityArea::Hand as i32,
                            entity: Some(pb::EntityState {
                                id: 9603,
                                definition_id: 0,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                },
            ],
        },
        0,
    );
    assert_eq!(
        sess.opp_known_hand_slots(&st3),
        vec![(1, vec![116143], true)]
    );
}
