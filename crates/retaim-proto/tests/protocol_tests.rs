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
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS};
use retaim_proto::bridge::{
    choose_heuristic_response, decode_notification_b64, decode_request_b64, encode_pb_state,
    encode_response_b64, rl_index_to_pb_response,
};
use retaim_proto::client::{DeckPayload, ServerBotClient};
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
    let mut mask = [false; ACTION_SPACE_SIZE];

    // 1. ChooseActive (candidates 101 and 102; 103 is defeated)
    let ca_req = pb::Request {
        request: Some(pb::request::Request::ChooseActive(
            pb::ChooseActiveRequest {
                candidate_ids: vec![101, 102],
            },
        )),
    };
    encode_pb_state(&st, 0, Some(&ca_req), &mut obs, &mut tok, &mut mask);
    assert!(mask[0] && mask[1] && !mask[2]);

    // Valid choice slot 1 -> id 102
    let r = rl_index_to_pb_response(&st, 0, &ca_req, 1);
    assert_eq!(
        r.response,
        Some(pb::response::Response::ChooseActive(
            pb::ChooseActiveResponse {
                active_character_id: 102
            }
        ))
    );
    // Invalid / defeated slot 2 or out-of-range 999 -> safe fallback to valid candidate
    for bad in [2usize, 57, 999] {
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
    encode_pb_state(&st, 0, Some(&sh_req), &mut obs, &mut tok, &mut mask);
    assert!(mask[58..90].iter().all(|&m| m));
    // Mask 0b10101 = 21 -> hand indices 0, 2, 4 -> IDs 201, 203, 205
    let r_sh = rl_index_to_pb_response(&st, 0, &sh_req, 58 + 0b10101);
    assert_eq!(
        r_sh.response,
        Some(pb::response::Response::SwitchHands(
            pb::SwitchHandsResponse {
                removed_hand_ids: vec![201, 203, 205]
            }
        ))
    );

    // 3. RerollDice: EVERY preset 90..104 must return a multiset subset of owned dice and NEVER Omni
    let rr_req = pb::Request {
        request: Some(pb::request::Request::RerollDice(pb::RerollDiceRequest {})),
    };
    let mut owned_counts: HashMap<i32, usize> = HashMap::new();
    for &d in &st.player[0].dice {
        *owned_counts.entry(d).or_insert(0) += 1;
    }
    for preset_idx in 90..104usize {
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
    // Preset 90 (keep all) rerolls 0 dice
    let Some(pb::response::Response::RerollDice(rr0)) =
        rl_index_to_pb_response(&st, 0, &rr_req, 90).response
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
                // idx 1: VALID Elemental Skill (slot 1 -> RL index 4)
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
                // idx 2: VALID PlayCard Strategize (hand 0, no target -> RL index 7)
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
                // idx 3: VALID PlayCard Lotus Flower Crisp targeting char 102 (hand 1, target_slot 2 -> RL index 7 + 4 + 2 = 13)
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
                // idx 4: VALID ElementalTuning on card 203 (hand 2 -> RL index 49)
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
                // idx 5: VALID DeclareEnd (RL index 57)
                pb::Action {
                    action: Some(pb::action::Action::DeclareEnd(pb::DeclareEndAction {})),
                    validity: pb::ActionValidity::Valid as i32,
                    auto_selected_dice: vec![],
                    ..Default::default()
                },
            ],
        })),
    };

    encode_pb_state(&st, 0, Some(&act_req), &mut obs, &mut tok, &mut mask);
    assert!(!mask[5], "NO_ENERGY burst must NOT be masked legal");
    assert!(mask[4], "Valid Elemental Skill must be masked legal");
    assert!(mask[7], "Valid PlayCard Strategize must be masked legal");
    assert!(
        mask[13],
        "Valid PlayCard targeted Lotus must be masked legal"
    );
    assert!(mask[49], "Valid ElementalTuning must be masked legal");
    assert!(mask[57], "Valid DeclareEnd must be masked legal");

    // Verify exact mapping + auto_selected_dice preservation
    let Some(pb::response::Response::Action(a_skill)) =
        rl_index_to_pb_response(&st, 0, &act_req, 4).response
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
        rl_index_to_pb_response(&st, 0, &act_req, 13).response
    else {
        panic!("expected Action response");
    };
    assert_eq!(a_card.chosen_action_index, 3);
    assert_eq!(a_card.used_dice, vec![pb::DiceType::Anemo as i32]);

    // Passing illegal RL index (5 = NO_ENERGY burst, or 999) MUST fall back to a VALID action (never idx 0!)
    for illegal in [5usize, 0, 999] {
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
    use retaim_core::encoder::{GLOBAL_FEAT_DIM, TOKEN_FEAT_DIM};
    use retaim_core::engine::legal_action_mask;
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
    let mut mask = [false; ACTION_SPACE_SIZE];
    encode_pb_state_with_history(
        &s1,
        0,
        Some(&act_req),
        tracker.newest_first(),
        &mut obs,
        &mut tok,
        &mut mask,
    );
    // History tokens 32 & 33 must be marked present
    assert_eq!(obs[GLOBAL_FEAT_DIM + 32 * TOKEN_FEAT_DIM], 1.0);
    assert_eq!(obs[GLOBAL_FEAT_DIM + 33 * TOKEN_FEAT_DIM], 1.0);
    assert_eq!(obs[GLOBAL_FEAT_DIM + 34 * TOKEN_FEAT_DIM], 0.0);
    // Hand card 0 is Strategize (332004 -> draw 2 -> semantic draw feature > 0)
    assert!(
        obs[GLOBAL_FEAT_DIM + 6 * TOKEN_FEAT_DIM + 11] > 0.0,
        "Strategize must encode Cardsformer draw semantic feature"
    );

    // Shadow state reconstruction for live Belief-PUCT
    let shadow = reconstruct_shadow_game_state(&s0, 0, &act_req, &tracker)
        .expect("shadow state must reconstruct cleanly");
    assert_eq!(shadow.round, 2);
    assert_eq!(shadow.players[0].dice.total(), 8);
    assert_eq!(shadow.players[0].hands.len(), 5);
    assert_eq!(shadow.players[0].characters[0].hp, 10);
    assert!(!shadow.players[0].characters[2].is_alive());
    let mut shadow_mask = [false; ACTION_SPACE_SIZE];
    legal_action_mask(retaim_core::cards::CORE_REGISTRY, &shadow, &mut shadow_mask);
    assert!(
        shadow_mask.iter().any(|&m| m),
        "reconstructed shadow state must have >= 1 legal action"
    );
}

#[test]
fn heuristic_responder_handles_all_six_rpc_types_and_zero_leak_tuning() {
    use retaim_core::action::ACTION_SPACE_SIZE;
    use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS};
    use retaim_core::state::{HistoryEntry, history_kind};
    use retaim_proto::bridge::{choose_heuristic_response, encode_pb_state_with_history};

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

    // 4. Action (must pick a valid action, never an invalid one)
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

    // 5. Opponent Elemental Tuning in live history MUST zero-leak hidden card def_idx!
    let opp_tune = [HistoryEntry {
        who: 1,
        kind: history_kind::ELEMENTAL_TUNING,
        round: 2,
        meta: 1,
        def_idx: 42,
    }];
    let mut obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut mask = [false; ACTION_SPACE_SIZE];
    encode_pb_state_with_history(
        &st,
        0,
        Some(&act_req),
        &opp_tune,
        &mut obs,
        &mut tok,
        &mut mask,
    );
    assert_eq!(
        tok[32], 0,
        "opponent's tuned card def_idx must be masked to 0 (zero hidden info leak)"
    );
}

#[test]
fn edge_cases_empty_rpcs_and_shadow_state_special_flags_recovery() {
    use retaim_core::action::{ACTION_SPACE_SIZE, Action};
    use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS};
    use retaim_core::engine::legal_action_mask;
    use retaim_proto::bridge::{
        LiveHistoryTracker, choose_heuristic_response, encode_pb_state,
        reconstruct_shadow_game_state, rl_index_to_pb_response,
    };

    // 1. Empty state (player.len() < 2) and empty/None requests never panic
    let empty_state = pb::State::default();
    let mut obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut mask = [false; ACTION_SPACE_SIZE];
    encode_pb_state(&empty_state, 0, None, &mut obs, &mut tok, &mut mask);
    assert!(obs.iter().all(|&v| v == 0.0));
    assert!(mask.iter().all(|&m| !m));

    let empty_req = pb::Request { request: None };
    let _ = choose_heuristic_response(&empty_state, 0, &empty_req);
    let _ = rl_index_to_pb_response(&empty_state, 0, &empty_req, 999);
    let tracker = LiveHistoryTracker::new();
    assert!(reconstruct_shadow_game_state(&empty_state, 0, &empty_req, &tracker).is_none());

    // 2. Shadow state with Frozen (106) and lagging active_character_id on defeated char:
    //    must recover active_idx to an alive char AND populate special_flags (HAS_FROZEN_OR_DISABLE)
    let mut st = sample_pb_state();
    // Point P0 active_character_id to defeated slot 2 (id 103) -> must recover to alive slot 0
    st.player[0].active_character_id = Some(103);
    // Attach Frozen (106) to slot 0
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
        .expect("shadow state must recover from defeated active_character_id");
    assert_eq!(shadow.players[0].active_idx, 0);
    assert_ne!(
        shadow.players[0].special_flags & retaim_core::state::special_flag::HAS_FROZEN_OR_DISABLE,
        0,
        "reconstruct_shadow_game_state must populate HAS_FROZEN_OR_DISABLE"
    );
    let mut smask = [false; ACTION_SPACE_SIZE];
    legal_action_mask(retaim_core::cards::CORE_REGISTRY, &shadow, &mut smask);
    assert!(
        !smask[Action::UseSkill(0).to_index().unwrap()],
        "Frozen active character in shadow state must have skills masked illegal"
    );
}

#[test]
fn train_serve_feature_parity_and_reroll_presets_match_core() {
    use retaim_core::action::ACTION_SPACE_SIZE;
    use retaim_core::cards::CORE_REGISTRY;
    use retaim_core::encoder::{
        ACTOR_OBS_DIM, GLOBAL_FEAT_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, TOKEN_FEAT_DIM,
        encode_observation,
    };
    use retaim_core::engine::reroll_preset_to_keep_mask;
    use retaim_proto::bridge::{
        LiveHistoryTracker, encode_pb_state_with_history, reconstruct_shadow_game_state,
        rl_index_to_pb_response,
    };

    let mut st = sample_pb_state();
    // Equip weapon (Wolf's Gravestone 311303) + Satiated (101) + status (106) on P0 char 0
    st.player[0].character[0].entity.push(pb::EntityState {
        id: 8001,
        definition_id: 311303,
        ..Default::default()
    });
    st.player[0].character[0].entity.push(pb::EntityState {
        id: 8002,
        definition_id: 101,
        ..Default::default()
    });
    st.player[0].character[0].entity.push(pb::EntityState {
        id: 8003,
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
    let tracker = LiveHistoryTracker::new();
    let shadow = reconstruct_shadow_game_state(&st, 0, &act_req, &tracker).unwrap();

    let mut pb_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut pb_tok = [0i32; NUM_ENTITY_TOKENS];
    let mut pb_mask = [false; ACTION_SPACE_SIZE];
    encode_pb_state_with_history(
        &st,
        0,
        Some(&act_req),
        &[],
        &mut pb_obs,
        &mut pb_tok,
        &mut pb_mask,
    );

    let mut core_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut core_tok = [0i32; NUM_ENTITY_TOKENS];
    let mut core_priv = [0.0f32; PRIVILEGED_DIM];
    let mut core_mask = [false; ACTION_SPACE_SIZE];
    encode_observation(
        CORE_REGISTRY,
        &shadow,
        &mut core_obs,
        &mut core_tok,
        &mut core_priv,
        &mut core_mask,
    );

    // Character 0 features (element, satiated, non-equip status count, weapon/artifact/talent) must match core exactly!
    let c0 = GLOBAL_FEAT_DIM;
    for f in 0..TOKEN_FEAT_DIM {
        assert!(
            (pb_obs[c0 + f] - core_obs[c0 + f]).abs() < 1e-5,
            "char0 train-serve feature skew at offset {f}: pb={} core={}",
            pb_obs[c0 + f],
            core_obs[c0 + f]
        );
    }

    // Reroll presets 0..14 must reroll the exact same dice set as core::reroll_preset_to_keep_mask
    let reroll_req = pb::Request {
        request: Some(pb::request::Request::RerollDice(
            pb::RerollDiceRequest::default(),
        )),
    };
    for preset in 0..14u8 {
        let resp = rl_index_to_pb_response(&st, 0, &reroll_req, 90 + preset as usize);
        let pb::response::Response::RerollDice(rr) = resp.response.unwrap() else {
            panic!("expected RerollDice response for preset {preset}");
        };
        let keep_mask = reroll_preset_to_keep_mask(CORE_REGISTRY, &shadow.players[0], preset);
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
