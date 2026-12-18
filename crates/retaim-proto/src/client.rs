// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Live HTTP + SSE + Base64 Protobuf client compatible with `piovium/genius-invokation/packages/server`.
// Connects as a Guest player (zero changes required on the existing server!).

use std::io::{BufRead, BufReader};

use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};

use crate::bridge::{decode_notification_b64, decode_request_b64, encode_response_b64};
use crate::pb;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeckPayload {
    pub characters: Vec<u32>,
    pub cards: Vec<u32>,
}

#[derive(Debug, Serialize)]
struct GuestJoinBody<'a> {
    name: &'a str,
    deck: &'a DeckPayload,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GuestJoinResp {
    pub access_token: String,
    pub player_id: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GuestCreateResp {
    pub access_token: String,
    pub player_id: String,
    pub room: RoomInfo,
}

#[derive(Debug, Deserialize)]
pub struct RoomInfo {
    pub id: i64,
}

#[derive(Debug, Serialize)]
struct ActionResponseBody {
    id: i64,
    response: String,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
enum SseEvent {
    Waiting,
    Ping,
    Initialized { who: usize },
    Notification { data: String },
    Rpc { data: Option<SseRpcData> },
    OppRpc,
    Error { message: String },
}

#[derive(Debug, Deserialize)]
struct SseRpcData {
    id: i64,
    request: String,
}

pub struct ServerBotClient {
    http: Client,
    /// Separate timeout-free client for the long-lived SSE notification stream (avoids reqwest's 30s default timeout).
    sse_http: Client,
    base_url: String,
    access_token: String,
    room_id: i64,
    player_id: String,
}

fn build_sse_client() -> Result<Client, String> {
    Client::builder()
        .timeout(None)
        .build()
        .map_err(|e| format!("failed to build SSE HTTP client: {e}"))
}

fn normalize_api_base(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/api") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/api")
    }
}

impl ServerBotClient {
    /// Create a new room as a guest player on `packages/server` (`POST /api/rooms`).
    pub fn create_room(
        base_url: &str,
        name: &str,
        deck: &DeckPayload,
    ) -> Result<(Self, i64), String> {
        let http = Client::new();
        let sse_http = build_sse_client()?;
        let api_base = normalize_api_base(base_url);
        let url = format!("{api_base}/rooms");
        let resp: GuestCreateResp = http
            .post(&url)
            .json(&GuestJoinBody { name, deck })
            .send()
            .map_err(|e| e.to_string())?
            .error_for_status()
            .map_err(|e| e.to_string())?
            .json()
            .map_err(|e| e.to_string())?;
        let room_id = resp.room.id;
        Ok((
            Self {
                http,
                sse_http,
                base_url: api_base,
                access_token: resp.access_token,
                room_id,
                player_id: resp.player_id,
            },
            room_id,
        ))
    }

    /// Join an existing room as a guest player on `packages/server` (`POST /api/rooms/:id/players`).
    pub fn join_room(
        base_url: &str,
        room_id: i64,
        name: &str,
        deck: &DeckPayload,
    ) -> Result<Self, String> {
        let http = Client::new();
        let sse_http = build_sse_client()?;
        let api_base = normalize_api_base(base_url);
        let url = format!("{api_base}/rooms/{room_id}/players");
        let resp: GuestJoinResp = http
            .post(&url)
            .json(&GuestJoinBody { name, deck })
            .send()
            .map_err(|e| e.to_string())?
            .error_for_status()
            .map_err(|e| e.to_string())?
            .json()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            http,
            sse_http,
            base_url: api_base,
            access_token: resp.access_token,
            room_id,
            player_id: resp.player_id,
        })
    }

    /// Subscribe to the room's SSE stream and respond to every RPC using `decide`.
    pub fn run_match<F>(&self, decide: F) -> Result<Option<i32>, String>
    where
        F: FnMut(&pb::State, usize, &pb::Request) -> pb::Response,
    {
        self.run_match_with_observer(decide, |_, _| {})
    }

    /// Subscribe to the room's SSE stream, invoking `on_state` on every notification (for live history
    /// tracking across opponent actions) and `decide` on every RPC request.
    pub fn run_match_with_observer<F, O>(
        &self,
        mut decide: F,
        mut on_state: O,
    ) -> Result<Option<i32>, String>
    where
        F: FnMut(&pb::State, usize, &pb::Request) -> pb::Response,
        O: FnMut(&pb::State, usize),
    {
        let sse_url = format!(
            "{}/rooms/{}/players/{}/notification",
            self.base_url, self.room_id, self.player_id
        );
        let response = self
            .sse_http
            .get(&sse_url)
            .bearer_auth(&self.access_token)
            .send()
            .map_err(|e| e.to_string())?
            .error_for_status()
            .map_err(|e| e.to_string())?;

        let reader = BufReader::new(response);
        let mut my_who = 0usize;
        let mut latest_state = pb::State::default();

        for line_res in reader.lines() {
            let line = line_res.map_err(|e| e.to_string())?;
            let Some(json_str) = line.strip_prefix("data:") else {
                continue;
            };
            let json_str = json_str.trim();
            if json_str.is_empty() {
                continue;
            }
            let ev: SseEvent = serde_json::from_str(json_str)
                .map_err(|e| format!("SSE JSON decode error: {e} (payload: {json_str})"))?;
            match ev {
                SseEvent::Initialized { who } => {
                    my_who = who;
                }
                SseEvent::Notification { data } => {
                    let notif = decode_notification_b64(&data)?;
                    if let Some(st) = notif.state {
                        on_state(&st, my_who);
                        latest_state = st;
                        if latest_state.phase == pb::PhaseType::GameEnd as i32 {
                            return Ok(latest_state.winner);
                        }
                    }
                }
                SseEvent::Rpc { data: Some(rpc) } => {
                    let req = decode_request_b64(&rpc.request)?;
                    let pb_resp = decide(&latest_state, my_who, &req);
                    self.post_action_response(rpc.id, &pb_resp)?;
                }
                SseEvent::Error { message } => {
                    return Err(format!("Server error: {message}"));
                }
                SseEvent::Waiting
                | SseEvent::Ping
                | SseEvent::OppRpc
                | SseEvent::Rpc { data: None } => {}
            }
        }
        Err("SSE stream closed before GameEnd".to_string())
    }

    fn post_action_response(&self, rpc_id: i64, resp: &pb::Response) -> Result<(), String> {
        let url = format!(
            "{}/rooms/{}/players/{}/actionResponse",
            self.base_url, self.room_id, self.player_id
        );
        let body = ActionResponseBody {
            id: rpc_id,
            response: encode_response_b64(resp),
        };
        self.http
            .post(&url)
            .bearer_auth(&self.access_token)
            .json(&body)
            .send()
            .map_err(|e| e.to_string())?
            .error_for_status()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}
