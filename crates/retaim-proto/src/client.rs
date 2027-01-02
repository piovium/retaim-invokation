// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Live HTTP + SSE + Base64 Protobuf client compatible with `piovium/genius-invokation/packages/server`.
// Connects as a Guest player (zero changes required on the existing server!).
// Hardened with `RpcTimer` deadline forwarding, unknown SSE event tolerance, HTTP 404 stale-RPC
// recovery, automatic SSE reconnect on transient drops, `CreateRoomOptions`, `give_up`, and `delete_room`.

use std::io::{BufRead, BufReader};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use reqwest::StatusCode;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};

use crate::bridge::{decode_notification_b64, decode_request_b64, encode_response_b64};
use crate::pb;

const SSE_RETRY_DELAYS_MS: [u64; 6] = [250, 500, 1000, 2000, 4000, 5000];
// Upstream emits `SSEPing` every 10s (`rooms.service.ts:199`), so 35s catches silent TUN/proxy
// half-open drops promptly without false-firing on healthy streams.
const SSE_IDLE_READ_TIMEOUT: Duration = Duration::from_secs(35);
const ACTION_RESPONSE_RETRY_DELAYS_MS: [u64; 3] = [150, 400, 800];
const ACTION_RESPONSE_MAX_ELAPSED: Duration = Duration::from_secs(15);

/// Result of attempting to delete a waiting room via `DELETE /api/rooms/:id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeleteRoomOutcome {
    /// HTTP 2xx: empty waiting room was deleted.
    Deleted,
    /// HTTP 404: room no longer exists on the server.
    NotFound,
    /// HTTP 409: room is no longer waiting (already playing or finished).
    NotWaiting,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeckPayload {
    pub characters: Vec<u32>,
    pub cards: Vec<u32>,
}

/// Optional room creation flags matching `CreateRoomDto` in `packages/server/src/rooms/rooms.controller.ts`.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CreateRoomOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_first: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub random_seed: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub private: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub watchable: Option<bool>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GuestCreateBody<'a> {
    name: &'a str,
    deck: &'a DeckPayload,
    #[serde(flatten)]
    options: &'a CreateRoomOptions,
}

#[derive(Debug, Serialize)]
struct GuestJoinBody<'a> {
    name: &'a str,
    deck: &'a DeckPayload,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GuestJoinResp {
    pub access_token: String,
    pub player_id: String,
}

impl std::fmt::Debug for GuestJoinResp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuestJoinResp")
            .field("access_token", &"[REDACTED]")
            .field("player_id", &self.player_id)
            .finish()
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GuestCreateResp {
    pub access_token: String,
    pub player_id: String,
    pub room: RoomInfo,
}

impl std::fmt::Debug for GuestCreateResp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuestCreateResp")
            .field("access_token", &"[REDACTED]")
            .field("player_id", &self.player_id)
            .field("room", &self.room)
            .finish()
    }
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

/// Server-sent RPC countdown timer (`{ current, total }` in seconds).
/// Server JS `Infinity` serializes as JSON `null`; deserialize `null` as `f64::INFINITY`.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
pub struct RpcTimer {
    #[serde(deserialize_with = "deserialize_opt_inf")]
    pub current: f64,
    #[serde(deserialize_with = "deserialize_opt_inf")]
    pub total: f64,
}

fn deserialize_opt_inf<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or(f64::INFINITY))
}

impl RpcTimer {
    /// Conservative search time budget derived from remaining server RPC timer,
    /// leaving a safety buffer for network RTT and serialization.
    #[inline]
    pub fn safe_budget(&self, reserve_secs: f64) -> Duration {
        let avail = self.current.min(self.total);
        if avail.is_finite() {
            Duration::from_secs_f64((avail - reserve_secs).max(0.05))
        } else if avail.is_infinite() && avail.is_sign_positive() {
            Duration::from_secs(3600)
        } else {
            Duration::from_secs_f64(0.05)
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
enum SseEvent {
    Waiting,
    Ping,
    Initialized {
        who: usize,
    },
    Notification {
        data: String,
    },
    Rpc {
        data: Option<SseRpcData>,
    },
    OppRpc,
    Error {
        message: String,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Deserialize)]
struct SseRpcData {
    id: i64,
    request: String,
    #[serde(default)]
    timer: Option<RpcTimer>,
}

/// Cloneable handle used to safely reclaim an empty waiting room (`DELETE /api/rooms/:roomId`)
/// from signal handlers, duration watchdogs, or reconnect loops.
#[derive(Clone)]
pub struct RoomCleanupHandle {
    base_url: String,
    access_token: String,
    room_id: i64,
}

impl std::fmt::Debug for RoomCleanupHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RoomCleanupHandle")
            .field("base_url", &self.base_url)
            .field("access_token", &"[REDACTED]")
            .field("room_id", &self.room_id)
            .finish()
    }
}

impl RoomCleanupHandle {
    pub fn room_id(&self) -> i64 {
        self.room_id
    }

    /// Delete the room only if it is still in `waiting` state and owned by our guest host.
    /// Distinguishes `Deleted` (2xx), `NotFound` (404), and `NotWaiting` (409: playing/finished).
    pub fn delete_if_waiting(&self) -> Result<DeleteRoomOutcome, String> {
        let http = shared_http_client()?;
        let url = format!("{}/rooms/{}", self.base_url, self.room_id);
        let resp = http
            .delete(&url)
            .bearer_auth(&self.access_token)
            .send()
            .map_err(|e| e.to_string())?;
        let status = resp.status();
        if status.is_success() {
            Ok(DeleteRoomOutcome::Deleted)
        } else if status == StatusCode::NOT_FOUND {
            Ok(DeleteRoomOutcome::NotFound)
        } else if status == StatusCode::CONFLICT {
            Ok(DeleteRoomOutcome::NotWaiting)
        } else {
            Err(format!("DELETE {url} returned HTTP {status}"))
        }
    }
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

fn shared_http_client() -> Result<Client, String> {
    static CLIENT: std::sync::OnceLock<Client> = std::sync::OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c.clone());
    }
    let c = build_http_client()?;
    Ok(CLIENT.get_or_init(|| c).clone())
}

fn build_http_client() -> Result<Client, String> {
    // Server `keepAliveTimeout` is 65s; keep idle pool well below that so POSTs avoid stale sockets.
    Client::builder()
        .connect_timeout(Duration::from_secs(4))
        .timeout(Duration::from_secs(6))
        .pool_idle_timeout(Duration::from_secs(20))
        .tcp_keepalive(Some(Duration::from_secs(15)))
        .build()
        .map_err(|e| format!("failed to build HTTP client: {e}"))
}

fn shared_sse_client() -> Result<Client, String> {
    static CLIENT: std::sync::OnceLock<Client> = std::sync::OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c.clone());
    }
    let c = build_sse_client()?;
    Ok(CLIENT.get_or_init(|| c).clone())
}

fn build_sse_client() -> Result<Client, String> {
    // Keep SSE timeout-free (`timeout(None)`); idle-read timeout is enforced per-line in
    // `run_match_full_with_idle_timeout` via `mpsc::Receiver::recv_timeout` because
    // `reqwest::blocking::ClientBuilder` has no `.read_timeout()` and local TUN proxies
    // can ACK TCP keepalives while upstream is dead.
    // Disable idle pooling so completed SSE sockets are never reused past the server's
    // 65s `keepAliveTimeout`.
    Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .pool_max_idle_per_host(0)
        .tcp_keepalive(Some(Duration::from_secs(15)))
        .timeout(None)
        .build()
        .map_err(|e| format!("failed to build SSE HTTP client: {e}"))
}

pub(crate) fn normalize_api_base(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/api") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/api")
    }
}

impl ServerBotClient {
    /// Lightweight reachability check (`GET /api/rooms`) used before creating live rooms
    /// so server outages do not churn GPU initialization or room-creation backoff.
    pub fn probe_server(base_url: &str) -> Result<(), String> {
        let http = shared_http_client()?;
        let url = format!("{}/rooms", normalize_api_base(base_url));
        let resp = http.get(&url).send().map_err(|e| e.to_string())?;
        let status = resp.status();
        if status.is_server_error() {
            return Err(format!("GET {url} returned HTTP {status}"));
        }
        Ok(())
    }

    /// Create a new room as a guest player on `packages/server` (`POST /api/rooms`).
    pub fn create_room(
        base_url: &str,
        name: &str,
        deck: &DeckPayload,
    ) -> Result<(Self, i64), String> {
        Self::create_room_with_options(base_url, name, deck, &CreateRoomOptions::default())
    }

    /// Create a new room as a guest player with optional `CreateRoomOptions` (`hostFirst`, `profileId`,
    /// `randomSeed`, `private`, `watchable`).
    pub fn create_room_with_options(
        base_url: &str,
        name: &str,
        deck: &DeckPayload,
        options: &CreateRoomOptions,
    ) -> Result<(Self, i64), String> {
        let http = shared_http_client()?;
        let sse_http = shared_sse_client()?;
        let api_base = normalize_api_base(base_url);
        let url = format!("{api_base}/rooms");
        let resp: GuestCreateResp = http
            .post(&url)
            .json(&GuestCreateBody {
                name,
                deck,
                options,
            })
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
        let http = shared_http_client()?;
        let sse_http = shared_sse_client()?;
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

    /// Attach directly to a room using credentials returned by
    /// `POST /api/bots/:id/invitations/:invitationId/accept`.
    pub fn from_bot_session(
        base_url: &str,
        room_id: i64,
        player_id: String,
        access_token: String,
    ) -> Result<Self, String> {
        if player_id.trim().is_empty() {
            return Err("bot session player_id cannot be empty".to_string());
        }
        if access_token.trim().is_empty() {
            return Err("bot session access_token cannot be empty".to_string());
        }
        let http = shared_http_client()?;
        let sse_http = shared_sse_client()?;
        Ok(Self {
            http,
            sse_http,
            base_url: normalize_api_base(base_url),
            access_token,
            room_id,
            player_id,
        })
    }

    /// Return the server room ID.
    pub fn room_id(&self) -> i64 {
        self.room_id
    }

    pub fn player_id(&self) -> &str {
        &self.player_id
    }

    /// Return a cloneable handle capable of reclaiming this room while it is still `waiting`.
    pub fn cleanup_handle(&self) -> RoomCleanupHandle {
        RoomCleanupHandle {
            base_url: self.base_url.clone(),
            access_token: self.access_token.clone(),
            room_id: self.room_id,
        }
    }

    /// Concede the current match (`POST /api/rooms/:roomId/players/:playerId/giveUp`).
    pub fn give_up(&self) -> Result<(), String> {
        let url = format!(
            "{}/rooms/{}/players/{}/giveUp",
            self.base_url, self.room_id, self.player_id
        );
        self.http
            .post(&url)
            .bearer_auth(&self.access_token)
            .send()
            .map_err(|e| e.to_string())?
            .error_for_status()
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Delete the room (`DELETE /api/rooms/:roomId`).
    pub fn delete_room(&self) -> Result<(), String> {
        let url = format!("{}/rooms/{}", self.base_url, self.room_id);
        self.http
            .delete(&url)
            .bearer_auth(&self.access_token)
            .send()
            .map_err(|e| e.to_string())?
            .error_for_status()
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Fetch the official full-fidelity match log JSON (`GET /api/rooms/:roomId/gameLog`)
    /// right after the match transitions to `Finished`. Retries briefly on HTTP 409 Conflict
    /// or transient network/5xx errors; fails immediately on non-retryable 4xx (401/403/404).
    pub fn fetch_game_log(&self) -> Result<String, String> {
        const RETRY_DELAYS_MS: [u64; 6] = [150, 250, 400, 600, 800, 1000];
        let url = format!("{}/rooms/{}/gameLog", self.base_url, self.room_id);
        let mut last_err = String::new();
        for attempt in 0..=RETRY_DELAYS_MS.len() {
            if attempt > 0 {
                std::thread::sleep(Duration::from_millis(RETRY_DELAYS_MS[attempt - 1]));
            }
            match self.http.get(&url).bearer_auth(&self.access_token).send() {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        return resp.text().map_err(|e| e.to_string());
                    }
                    if status == StatusCode::CONFLICT || status.is_server_error() {
                        last_err = format!("GET gameLog failed with HTTP {status}");
                        continue;
                    }
                    return Err(format!("GET gameLog failed with HTTP {status}"));
                }
                Err(e) => {
                    last_err = e.to_string();
                    continue;
                }
            }
        }
        Err(last_err)
    }

    /// Subscribe to the room's SSE stream and respond to every RPC using `decide`.
    pub fn run_match<F>(&self, mut decide: F) -> Result<Option<i32>, String>
    where
        F: FnMut(&pb::State, usize, &pb::Request) -> pb::Response,
    {
        self.run_match_full(|st, who, req, _timer| decide(st, who, req), |_, _| {})
    }

    /// Full-fidelity SSE runner forwarding complete `pb::Notification` (with `mutation` list)
    /// to `on_notification` and `Option<RpcTimer>` deadline to `decide`, with automatic SSE
    /// reconnect on transient drops and HTTP 404 stale-RPC tolerance.
    pub fn run_match_full<F, O>(&self, decide: F, on_notification: O) -> Result<Option<i32>, String>
    where
        F: FnMut(&pb::State, usize, &pb::Request, Option<RpcTimer>) -> pb::Response,
        O: FnMut(&pb::Notification, usize),
    {
        self.run_match_full_with_idle_timeout(
            || false,
            decide,
            on_notification,
            SSE_IDLE_READ_TIMEOUT,
        )
    }

    /// Like [`Self::run_match_full`], but stops promptly when `should_stop_idle()` returns `true`
    /// (checked during idle SSE polling and before reconnect attempts, never aborting active play).
    pub fn run_match_full_stoppable<F, O, S>(
        &self,
        should_stop_idle: S,
        decide: F,
        on_notification: O,
    ) -> Result<Option<i32>, String>
    where
        F: FnMut(&pb::State, usize, &pb::Request, Option<RpcTimer>) -> pb::Response,
        O: FnMut(&pb::Notification, usize),
        S: Fn() -> bool,
    {
        self.run_match_full_with_idle_timeout(
            should_stop_idle,
            decide,
            on_notification,
            SSE_IDLE_READ_TIMEOUT,
        )
    }

    fn run_match_full_with_idle_timeout<F, O, S>(
        &self,
        should_stop_idle: S,
        mut decide: F,
        mut on_notification: O,
        idle_timeout: Duration,
    ) -> Result<Option<i32>, String>
    where
        F: FnMut(&pb::State, usize, &pb::Request, Option<RpcTimer>) -> pb::Response,
        O: FnMut(&pb::Notification, usize),
        S: Fn() -> bool,
    {
        let sse_url = format!(
            "{}/rooms/{}/players/{}/notification",
            self.base_url, self.room_id, self.player_id
        );
        let mut my_who = 0usize;
        let mut latest_state = pb::State::default();
        let mut last_notif_b64: Option<String> = None;
        let mut dedup_once_after_reconnect = false;
        let mut last_answered_rpc_id: i64 = -1;
        let mut last_err = "SSE stream closed before GameEnd".to_string();
        let mut consecutive_failures = 0usize;

        while consecutive_failures <= SSE_RETRY_DELAYS_MS.len() {
            if should_stop_idle() {
                return Err("Stopped while waiting for opponent".to_string());
            }
            if consecutive_failures > 0 {
                std::thread::sleep(Duration::from_millis(
                    SSE_RETRY_DELAYS_MS[consecutive_failures - 1],
                ));
                if should_stop_idle() {
                    return Err("Stopped while waiting for opponent".to_string());
                }
            }
            let response = match self
                .sse_http
                .get(&sse_url)
                .bearer_auth(&self.access_token)
                .send()
            {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_client_error() {
                        return Err(format!("SSE connect failed with HTTP {status}"));
                    }
                    match resp.error_for_status() {
                        Ok(ok) => ok,
                        Err(e) => {
                            last_err = e.to_string();
                            consecutive_failures += 1;
                            continue;
                        }
                    }
                }
                Err(e) => {
                    last_err = e.to_string();
                    consecutive_failures += 1;
                    continue;
                }
            };

            let stream_opened = Instant::now();
            if consecutive_failures > 0 {
                dedup_once_after_reconnect = true;
            }
            let (tx, rx) = mpsc::sync_channel::<Result<String, String>>(64);
            let reader_handle = std::thread::spawn(move || {
                let reader = BufReader::new(response);
                for line_res in reader.lines() {
                    if tx.send(line_res.map_err(|e| e.to_string())).is_err() {
                        break;
                    }
                }
            });
            let mut stream_had_io_err = false;
            let mut stopped_idle = false;
            let mut idle_wait = Duration::ZERO;
            loop {
                let slice = Duration::from_secs(1).min(idle_timeout.saturating_sub(idle_wait));
                let line = match rx.recv_timeout(slice) {
                    Ok(Ok(l)) => {
                        idle_wait = Duration::ZERO;
                        l
                    }
                    Ok(Err(e)) => {
                        last_err = format!("SSE read error: {e}");
                        stream_had_io_err = true;
                        break;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if should_stop_idle() {
                            stopped_idle = true;
                            break;
                        }
                        idle_wait = idle_wait.saturating_add(slice);
                        if idle_wait >= idle_timeout {
                            last_err = format!(
                                "SSE read idle timeout ({}s without ping/event)",
                                idle_timeout.as_secs()
                            );
                            stream_had_io_err = true;
                            break;
                        }
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        break;
                    }
                };
                let Some(json_str) = line.strip_prefix("data:") else {
                    continue;
                };
                let json_str = json_str.trim();
                if json_str.is_empty() {
                    continue;
                }
                let ev: SseEvent = match serde_json::from_str(json_str) {
                    Ok(ev) => ev,
                    Err(e) => {
                        eprintln!(
                            "[retaim-proto] ignoring unrecognized SSE payload ({e}): {json_str}"
                        );
                        continue;
                    }
                };
                if stream_opened.elapsed() >= Duration::from_secs(5) {
                    consecutive_failures = 0;
                }
                match ev {
                    SseEvent::Initialized { who } => {
                        my_who = who;
                    }
                    SseEvent::Notification { data } => {
                        if dedup_once_after_reconnect {
                            dedup_once_after_reconnect = false;
                            if last_notif_b64.as_deref() == Some(data.as_str()) {
                                continue;
                            }
                        }
                        consecutive_failures = 0;
                        last_notif_b64 = Some(data.clone());
                        let notif = decode_notification_b64(&data)?;
                        on_notification(&notif, my_who);
                        if let Some(st) = notif.state {
                            latest_state = st;
                            if latest_state.phase == pb::PhaseType::GameEnd as i32 {
                                drop(rx);
                                drop(reader_handle);
                                return Ok(latest_state.winner);
                            }
                        }
                    }
                    SseEvent::Rpc { data: Some(rpc) } => {
                        if rpc.id <= last_answered_rpc_id {
                            continue;
                        }
                        consecutive_failures = 0;
                        let req = decode_request_b64(&rpc.request)?;
                        let pb_resp = decide(&latest_state, my_who, &req, rpc.timer);
                        self.post_action_response(rpc.id, &pb_resp)?;
                        last_answered_rpc_id = rpc.id;
                    }
                    SseEvent::Error { message } => {
                        return Err(format!("Server error: {message}"));
                    }
                    SseEvent::Waiting
                    | SseEvent::Ping
                    | SseEvent::OppRpc
                    | SseEvent::Rpc { data: None }
                    | SseEvent::Unknown => {}
                }
            }
            drop(rx);
            drop(reader_handle);
            if stopped_idle || should_stop_idle() {
                return Err("Stopped while waiting for opponent".to_string());
            }
            if !stream_had_io_err {
                last_err = "SSE stream closed before GameEnd".to_string();
            }
            consecutive_failures += 1;
        }
        Err(last_err)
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
        let started = Instant::now();
        let mut last_err = String::new();
        for attempt in 0..=ACTION_RESPONSE_RETRY_DELAYS_MS.len() {
            if attempt > 0 {
                if started.elapsed() >= ACTION_RESPONSE_MAX_ELAPSED {
                    break;
                }
                std::thread::sleep(Duration::from_millis(
                    ACTION_RESPONSE_RETRY_DELAYS_MS[attempt - 1],
                ));
            }
            match self
                .http
                .post(&url)
                .bearer_auth(&self.access_token)
                .json(&body)
                .send()
            {
                Ok(http_resp) => {
                    let status = http_resp.status();
                    // Stale/expired/already-answered RPCs return HTTP 404 on packages/server.
                    if status == StatusCode::NOT_FOUND {
                        eprintln!(
                            "[retaim-proto] stale RPC {rpc_id} returned HTTP 404; resuming SSE stream"
                        );
                        return Ok(());
                    }
                    if status.is_success() {
                        return Ok(());
                    }
                    if status.is_server_error()
                        || status == StatusCode::REQUEST_TIMEOUT
                        || status == StatusCode::TOO_MANY_REQUESTS
                    {
                        last_err =
                            format!("POST actionResponse (rpc {rpc_id}) returned HTTP {status}");
                        eprintln!(
                            "[retaim-proto] transient {last_err} (attempt {}/{}); retrying",
                            attempt + 1,
                            ACTION_RESPONSE_RETRY_DELAYS_MS.len() + 1
                        );
                        continue;
                    }
                    return Err(format!(
                        "POST actionResponse (rpc {rpc_id}) returned HTTP {status}"
                    ));
                }
                Err(e) => {
                    last_err = e.to_string();
                    eprintln!(
                        "[retaim-proto] transient POST actionResponse error for rpc {rpc_id} (attempt {}/{}): {last_err}",
                        attempt + 1,
                        ACTION_RESPONSE_RETRY_DELAYS_MS.len() + 1
                    );
                }
            }
        }
        Err(last_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    use prost::Message;
    use std::io::Write;
    use std::net::TcpListener;

    #[test]
    fn sse_idle_read_timeout_reconnects_after_stalled_stream() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock sse");
        let addr = listener.local_addr().expect("local addr");

        let end_notif = pb::Notification {
            state: Some(pb::State {
                phase: pb::PhaseType::GameEnd as i32,
                winner: Some(1),
                ..Default::default()
            }),
            mutation: vec![],
        };
        let b64 = base64::engine::general_purpose::STANDARD.encode(end_notif.encode_to_vec());
        let sse_body = format!("data: {{\"type\":\"notification\",\"data\":\"{b64}\"}}\n\n");

        let srv = std::thread::spawn(move || {
            // Connection 1: send headers and stall silently well past the 120ms idle timeout.
            let (mut s1, _) = listener.accept().expect("accept 1");
            let mut buf = [0u8; 1024];
            let _ = std::io::Read::read(&mut s1, &mut buf);
            let _ = s1.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            );
            let _ = s1.flush();

            // Connection 2: immediately deliver GameEnd notification.
            let (mut s2, _) = listener.accept().expect("accept 2");
            let _ = std::io::Read::read(&mut s2, &mut buf);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse_body}",
                sse_body.len()
            );
            let _ = s2.write_all(resp.as_bytes());
            let _ = s2.flush();
            drop(s1);
        });

        let client = ServerBotClient {
            http: build_http_client().expect("http"),
            sse_http: build_sse_client().expect("sse"),
            base_url: format!("http://{addr}/api"),
            access_token: "tok".to_string(),
            room_id: 1,
            player_id: "guest-1".to_string(),
        };
        let t0 = Instant::now();
        let res = client.run_match_full_with_idle_timeout(
            || false,
            |_, _, _, _| pb::Response::default(),
            |_, _| {},
            Duration::from_millis(120),
        );
        assert_eq!(res, Ok(Some(1)));
        assert!(t0.elapsed() >= Duration::from_millis(120));
        srv.join().expect("server thread");
    }

    #[test]
    fn debug_redacts_access_tokens() {
        let secret = "super-secret-jwt-token-xyz";
        let join = GuestJoinResp {
            access_token: secret.to_string(),
            player_id: "p1".to_string(),
        };
        let create = GuestCreateResp {
            access_token: secret.to_string(),
            player_id: "p2".to_string(),
            room: RoomInfo { id: 42 },
        };
        let handle = RoomCleanupHandle {
            base_url: "https://example.com/api".to_string(),
            access_token: secret.to_string(),
            room_id: 42,
        };
        for dbg in [
            format!("{join:?}"),
            format!("{create:?}"),
            format!("{handle:?}"),
        ] {
            assert!(!dbg.contains(secret), "token leaked in Debug: {dbg}");
            assert!(dbg.contains("[REDACTED]"), "missing REDACTED marker: {dbg}");
        }
    }
}
