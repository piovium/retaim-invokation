// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// HTTP client and strict wire DTOs for the official `piovium/genius-invokation` Bot API
// (`packages/server/src/{dto,routes/bots,services/bots}.ts`).
//
// Notes:
// - Upstream uses ArkType `"+": "reject"` on all bot endpoints, so wire request structs
//   MUST never emit unexpected keys.
// - Long-poll timeout (`35s`) exceeds the server's `20s` hold window.
// - `kick_poll_state` uses a short `2s` timeout client to immediately flip `assignable`
//   on the server and wake any in-flight `20s` long-poll via `previous?.finishPoll?.()`.
// - `Debug` redacts `api_key` and `access_token` so credentials never leak into logs.

use std::fmt;
use std::time::Duration;

use reqwest::StatusCode;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};

use crate::client::normalize_api_base;

const LONG_POLL_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const LONG_POLL_TIMEOUT: Duration = Duration::from_secs(35);
const CONTROL_CONNECT_TIMEOUT: Duration = Duration::from_secs(4);
const CONTROL_TIMEOUT: Duration = Duration::from_secs(10);
const KICK_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const KICK_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_REJECT_REASON_UTF16_UNITS: usize = 1024;
const MAX_INVITATION_ID_LEN: usize = 128;
const MAX_ERR_BODY_BYTES: usize = 512;

/// A selectable bot strength/behavior variant exposed in the upstream room creation UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BotVariantConfig {
    pub id: String,
    pub name: String,
}

/// A preset 68-character share-code deck offered by the bot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BotPresetDeckConfig {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub code: String,
}

/// Full bot capability configuration submitted to `POST /api/bots/:id/poll`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BotConfig {
    pub profile_ids: Vec<String>,
    pub variants: Vec<BotVariantConfig>,
    pub preset_decks: Vec<BotPresetDeckConfig>,
    pub accept_custom_deck: bool,
}

/// Deck selection inside an incoming room invitation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum BotDeckRequest {
    Preset {
        #[serde(rename = "presetId")]
        preset_id: String,
    },
    Custom {
        code: String,
    },
}

/// Pending room invitation delivered by `POST /api/bots/:id/poll`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BotInvitation {
    pub id: String,
    pub config_hash: String,
    pub room_id: i64,
    pub profile_id: String,
    pub variant_id: String,
    pub deck: BotDeckRequest,
    pub expires_at: String,
}

/// Response body of `POST /api/bots/:id/poll`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PollResponse {
    pub config_hash: String,
    pub invitations: Vec<BotInvitation>,
}

/// Credentials returned by `POST /api/bots/:id/invitations/:invitationId/accept`.
#[derive(Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcceptInvitationResponse {
    pub player_id: String,
    pub access_token: String,
}

impl fmt::Debug for AcceptInvitationResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AcceptInvitationResponse")
            .field("player_id", &self.player_id)
            .field("access_token", &"<redacted>")
            .finish()
    }
}

/// Structured outcome of a bot long-poll request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PollOutcome {
    Ok(PollResponse),
    /// HTTP 409: server lost or rotated cached config hash; resubmit full `BotConfig`.
    ResubmitConfig,
    /// HTTP 401: invalid, revoked, or rotated bot API key.
    Unauthorized,
    /// HTTP 400: server rejected bot config (e.g. unsupported profile or invalid deck code).
    BadRequest(String),
}

/// Structured outcome of accepting or rejecting an invitation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvitationActionOutcome<T> {
    Ok(T),
    /// HTTP 404: invitation expired, settled, or room no longer exists.
    NotFound,
    /// HTTP 409: conflicting room/bot state.
    Conflict(String),
    /// HTTP 401: invalid or revoked bot API key.
    Unauthorized,
}

#[derive(Serialize)]
struct PollWithConfigBody<'a> {
    assignable: bool,
    config: &'a BotConfig,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PollWithHashBody<'a> {
    assignable: bool,
    config_hash: &'a str,
}

#[derive(Serialize)]
struct RejectInvitationBody<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'a str>,
}

#[derive(Deserialize)]
struct ProfilesListResponse {
    profiles: Vec<ProfileSummary>,
}

#[derive(Deserialize)]
struct ProfileSummary {
    id: String,
}

/// Fail-closed validation preventing URL path traversal or smuggling via untrusted invitation IDs.
pub fn validate_invitation_id(id: &str) -> Result<(), String> {
    if id.is_empty()
        || id.len() > MAX_INVITATION_ID_LEN
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(format!(
            "invalid invitation_id (must be 1..={MAX_INVITATION_ID_LEN} ASCII [A-Za-z0-9_-])"
        ));
    }
    Ok(())
}

/// Truncate to at most `max_units` UTF-16 code units (matching JS `str.length` / ArkType `atMostLength`).
fn truncate_utf16_units(s: &str, max_units: usize) -> &str {
    let mut used = 0usize;
    for (byte_idx, ch) in s.char_indices() {
        let next = used + ch.len_utf16();
        if next > max_units {
            return &s[..byte_idx];
        }
        used = next;
    }
    s
}

/// Truncate an untrusted HTTP error body safely on a UTF-8 char boundary.
fn truncate_err_body(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...(truncated)", &s[..end])
}

/// Blocking HTTP client for the official `piovium/genius-invokation` Bot API.
pub struct OfficialBotApiClient {
    poll_http: Client,
    control_http: Client,
    kick_http: Client,
    api_base: String,
    bot_id: u64,
    api_key: String,
}

impl fmt::Debug for OfficialBotApiClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OfficialBotApiClient")
            .field("api_base", &self.api_base)
            .field("bot_id", &self.bot_id)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

impl OfficialBotApiClient {
    /// Construct a new Bot API client. Rejects empty API keys fail-closed.
    pub fn new(base_url: &str, bot_id: u64, api_key: String) -> Result<Self, String> {
        let trimmed = api_key.trim();
        if trimmed.is_empty() {
            return Err("bot API key cannot be empty".to_string());
        }
        let poll_http = Client::builder()
            .connect_timeout(LONG_POLL_CONNECT_TIMEOUT)
            .timeout(LONG_POLL_TIMEOUT)
            .pool_max_idle_per_host(0)
            .tcp_keepalive(Some(Duration::from_secs(15)))
            .build()
            .map_err(|e| format!("failed to build bot long-poll HTTP client: {e}"))?;
        let control_http = Client::builder()
            .connect_timeout(CONTROL_CONNECT_TIMEOUT)
            .timeout(CONTROL_TIMEOUT)
            .pool_idle_timeout(Duration::from_secs(20))
            .tcp_keepalive(Some(Duration::from_secs(15)))
            .build()
            .map_err(|e| format!("failed to build bot control HTTP client: {e}"))?;
        let kick_http = Client::builder()
            .connect_timeout(KICK_CONNECT_TIMEOUT)
            .timeout(KICK_TIMEOUT)
            .pool_max_idle_per_host(0)
            .build()
            .map_err(|e| format!("failed to build bot kick HTTP client: {e}"))?;
        Ok(Self {
            poll_http,
            control_http,
            kick_http,
            api_base: normalize_api_base(base_url),
            bot_id,
            api_key: trimmed.to_string(),
        })
    }

    pub fn bot_id(&self) -> u64 {
        self.bot_id
    }

    pub fn base_url(&self) -> &str {
        &self.api_base
    }

    /// Query `GET /api/profiles` and return the server's supported profile IDs.
    pub fn fetch_supported_profiles(&self) -> Result<Vec<String>, String> {
        let url = format!("{}/profiles", self.api_base);
        let resp = self
            .control_http
            .get(&url)
            .send()
            .map_err(|e| format!("GET {url} failed: {e}"))?
            .error_for_status()
            .map_err(|e| format!("GET {url} failed: {e}"))?;
        let body: ProfilesListResponse = resp
            .json()
            .map_err(|e| format!("invalid JSON from GET {url}: {e}"))?;
        Ok(body.profiles.into_iter().map(|p| p.id).collect())
    }

    /// Submit full `BotConfig` to `POST /api/bots/:id/poll`.
    pub fn poll_with_config(
        &self,
        assignable: bool,
        config: &BotConfig,
    ) -> Result<PollOutcome, String> {
        self.send_poll(&self.poll_http, &PollWithConfigBody { assignable, config })
    }

    /// Submit cached `configHash` to `POST /api/bots/:id/poll`.
    pub fn poll_with_hash(
        &self,
        assignable: bool,
        config_hash: &str,
    ) -> Result<PollOutcome, String> {
        self.send_poll(
            &self.poll_http,
            &PollWithHashBody {
                assignable,
                config_hash,
            },
        )
    }

    /// Fire a short-timeout poll to immediately update `assignable` on the server and wake
    /// any in-flight 20s long-poll (`previous?.finishPoll?.()`). Safe to ignore timeout errors
    /// since the server updates `#active` synchronously before holding the response.
    pub fn kick_poll_state(&self, assignable: bool, config_hash: Option<&str>, config: &BotConfig) {
        let _ = match config_hash {
            Some(hash) => self.send_poll(
                &self.kick_http,
                &PollWithHashBody {
                    assignable,
                    config_hash: hash,
                },
            ),
            None => self.send_poll(&self.kick_http, &PollWithConfigBody { assignable, config }),
        };
    }

    fn send_poll<B: Serialize>(&self, http: &Client, payload: &B) -> Result<PollOutcome, String> {
        let url = format!("{}/bots/{}/poll", self.api_base, self.bot_id);
        let resp = http
            .post(&url)
            .bearer_auth(&self.api_key)
            .json(payload)
            .send()
            .map_err(|e| format!("POST {url} failed: {e}"))?;
        let status = resp.status();
        if status.is_success() {
            let parsed: PollResponse = resp
                .json()
                .map_err(|e| format!("invalid JSON from POST {url}: {e}"))?;
            return Ok(PollOutcome::Ok(parsed));
        }
        match status {
            StatusCode::CONFLICT => Ok(PollOutcome::ResubmitConfig),
            StatusCode::UNAUTHORIZED => Ok(PollOutcome::Unauthorized),
            StatusCode::BAD_REQUEST => {
                let text = truncate_err_body(&resp.text().unwrap_or_default(), MAX_ERR_BODY_BYTES);
                Ok(PollOutcome::BadRequest(text))
            }
            // Treat 403 (e.g. WAF/Cloudflare transient) as retryable rather than revoking the bot.
            other => {
                let text = truncate_err_body(&resp.text().unwrap_or_default(), MAX_ERR_BODY_BYTES);
                Err(format!("POST {url} returned HTTP {other}: {text}"))
            }
        }
    }

    /// Accept a pending room invitation and receive bot player JWT credentials.
    pub fn accept_invitation(
        &self,
        invitation_id: &str,
    ) -> Result<InvitationActionOutcome<AcceptInvitationResponse>, String> {
        validate_invitation_id(invitation_id)?;
        let url = format!(
            "{}/bots/{}/invitations/{invitation_id}/accept",
            self.api_base, self.bot_id
        );
        let resp = self
            .control_http
            .post(&url)
            .bearer_auth(&self.api_key)
            .send()
            .map_err(|e| format!("POST {url} failed: {e}"))?;
        let status = resp.status();
        if status.is_success() {
            let parsed: AcceptInvitationResponse = resp
                .json()
                .map_err(|e| format!("invalid JSON from POST {url}: {e}"))?;
            return Ok(InvitationActionOutcome::Ok(parsed));
        }
        match status {
            StatusCode::NOT_FOUND => Ok(InvitationActionOutcome::NotFound),
            StatusCode::CONFLICT => {
                let text = truncate_err_body(&resp.text().unwrap_or_default(), MAX_ERR_BODY_BYTES);
                Ok(InvitationActionOutcome::Conflict(text))
            }
            StatusCode::UNAUTHORIZED => Ok(InvitationActionOutcome::Unauthorized),
            other => {
                let text = truncate_err_body(&resp.text().unwrap_or_default(), MAX_ERR_BODY_BYTES);
                Err(format!("POST {url} returned HTTP {other}: {text}"))
            }
        }
    }

    /// Reject a pending room invitation, safely truncating `reason` to `<= 1024` UTF-16 code units.
    pub fn reject_invitation(
        &self,
        invitation_id: &str,
        reason: Option<&str>,
    ) -> Result<InvitationActionOutcome<()>, String> {
        validate_invitation_id(invitation_id)?;
        let url = format!(
            "{}/bots/{}/invitations/{invitation_id}/reject",
            self.api_base, self.bot_id
        );
        let truncated = reason.map(|r| truncate_utf16_units(r, MAX_REJECT_REASON_UTF16_UNITS));
        let resp = self
            .control_http
            .post(&url)
            .bearer_auth(&self.api_key)
            .json(&RejectInvitationBody { reason: truncated })
            .send()
            .map_err(|e| format!("POST {url} failed: {e}"))?;
        let status = resp.status();
        if status.is_success() {
            return Ok(InvitationActionOutcome::Ok(()));
        }
        match status {
            StatusCode::NOT_FOUND => Ok(InvitationActionOutcome::NotFound),
            StatusCode::CONFLICT => {
                let text = truncate_err_body(&resp.text().unwrap_or_default(), MAX_ERR_BODY_BYTES);
                Ok(InvitationActionOutcome::Conflict(text))
            }
            StatusCode::UNAUTHORIZED => Ok(InvitationActionOutcome::Unauthorized),
            other => {
                let text = truncate_err_body(&resp.text().unwrap_or_default(), MAX_ERR_BODY_BYTES);
                Err(format!("POST {url} returned HTTP {other}: {text}"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    use serde_json::Value;

    use super::*;
    use crate::client::ServerBotClient;

    #[derive(Clone, Debug)]
    struct CapturedReq {
        method_path: String,
        auth: Option<String>,
        body: String,
    }

    fn spawn_mock_server(
        responses: Vec<(u16, &'static str, String)>,
    ) -> (String, Arc<Mutex<Vec<CapturedReq>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let port = listener.local_addr().expect("local addr").port();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let cap_clone = Arc::clone(&captured);

        thread::spawn(move || {
            for (code, reason, resp_body) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none()
                        && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let end = pos + 4;
                        header_end = Some(end);
                        let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr_str.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && buf.len() >= end + content_len
                    {
                        break;
                    }
                }
                let end = header_end.unwrap_or(buf.len());
                let hdr_str = String::from_utf8_lossy(&buf[..end]).to_string();
                let body = String::from_utf8_lossy(&buf[end..]).to_string();
                let method_path = hdr_str
                    .lines()
                    .next()
                    .unwrap_or("")
                    .split_whitespace()
                    .take(2)
                    .collect::<Vec<_>>()
                    .join(" ");
                let auth = hdr_str.lines().find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    k.trim()
                        .eq_ignore_ascii_case("authorization")
                        .then(|| v.trim().to_string())
                });
                cap_clone.lock().unwrap().push(CapturedReq {
                    method_path,
                    auth,
                    body,
                });
                let ct = if resp_body.is_empty() {
                    ""
                } else {
                    "Content-Type: application/json\r\n"
                };
                let http_resp = format!(
                    "HTTP/1.1 {code} {reason}\r\n{ct}Content-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = stream.write_all(http_resp.as_bytes());
                let _ = stream.flush();
            }
        });

        (format!("http://127.0.0.1:{port}"), captured)
    }

    fn sample_config() -> BotConfig {
        BotConfig {
            profile_ids: vec!["official/v7.3.0".to_string()],
            variants: vec![BotVariantConfig {
                id: "standard".to_string(),
                name: "标准".to_string(),
            }],
            preset_decks: vec![BotPresetDeckConfig {
                id: "preset-0".to_string(),
                name: Some("Melt".to_string()),
                code: "A".repeat(68),
            }],
            accept_custom_deck: true,
        }
    }

    #[test]
    fn debug_redacts_api_key_and_rejects_empty() {
        assert!(OfficialBotApiClient::new("http://127.0.0.1:9999", 1, "  ".to_string()).is_err());
        let secret = "sk-pio-supersecretvalue1234567890abcdef";
        let client = OfficialBotApiClient::new("http://127.0.0.1:9999", 7, secret.to_string())
            .expect("valid client");
        let dbg = format!("{client:?}");
        assert!(!dbg.contains(secret));
        assert!(dbg.contains("<redacted>"));

        let sess = AcceptInvitationResponse {
            player_id: "bot-abc".to_string(),
            access_token: "jwt-secret-token".to_string(),
        };
        let sess_dbg = format!("{sess:?}");
        assert!(!sess_dbg.contains("jwt-secret-token"));
        assert!(sess_dbg.contains("<redacted>"));

        assert!(
            ServerBotClient::from_bot_session(
                "http://127.0.0.1:9999",
                1,
                "".to_string(),
                "tok".to_string()
            )
            .is_err()
        );
        assert!(
            ServerBotClient::from_bot_session(
                "http://127.0.0.1:9999",
                1,
                "bot-1".to_string(),
                "   ".to_string()
            )
            .is_err()
        );
    }

    #[test]
    fn invitation_id_and_utf16_truncation_guards() {
        assert!(validate_invitation_id("clx9abc123_-XYZ").is_ok());
        assert!(validate_invitation_id("").is_err());
        assert!(validate_invitation_id("../other").is_err());
        assert!(validate_invitation_id("a/b").is_err());
        assert!(validate_invitation_id("a?x=1").is_err());
        assert!(validate_invitation_id(&"a".repeat(129)).is_err());

        // Each emoji is 2 UTF-16 code units; 600 emojis = 1200 units -> clamped to 512 emojis (1024 units).
        let emojis = "🔥".repeat(600);
        let cut = truncate_utf16_units(&emojis, MAX_REJECT_REASON_UTF16_UNITS);
        assert_eq!(cut.encode_utf16().count(), 1024);
        assert_eq!(cut.chars().count(), 512);
    }

    #[test]
    fn poll_accept_reject_wire_shapes_match_upstream_strict_dtos() {
        let poll_ok_preset = r#"{"configHash":"h1","invitations":[{"id":"inv1","configHash":"h1","roomId":42,"profileId":"official/v7.3.0","variantId":"standard","deck":{"kind":"preset","presetId":"preset-0"},"expiresAt":"2027-01-01T00:00:00Z"},{"id":"inv2","configHash":"h1","roomId":43,"profileId":"official/v7.3.0","variantId":"standard","deck":{"kind":"custom","code":"BBBB"},"expiresAt":"2027-01-01T00:00:00Z"}]}"#;
        let (base_url, captured) = spawn_mock_server(vec![
            (200, "OK", poll_ok_preset.to_string()),
            (
                200,
                "OK",
                r#"{"configHash":"h1","invitations":[]}"#.to_string(),
            ),
            (409, "Conflict", r#"{"message":"resubmit"}"#.to_string()),
            (401, "Unauthorized", r#"{"message":"bad key"}"#.to_string()),
            (403, "Forbidden", r#"{"message":"waf block"}"#.to_string()),
            (400, "Bad Request", r#"{"message":"bad cfg"}"#.to_string()),
            (
                200,
                "OK",
                r#"{"playerId":"bot-xyz","accessToken":"tok-1"}"#.to_string(),
            ),
            (404, "Not Found", String::new()),
            (409, "Conflict", r#"{"message":"expired"}"#.to_string()),
            (401, "Unauthorized", String::new()),
            (204, "No Content", String::new()),
            (404, "Not Found", String::new()),
            (
                200,
                "OK",
                r#"{"defaultProfileId":"official/v7.3.0","profiles":[{"id":"official/v7.3.0"}]}"#
                    .to_string(),
            ),
        ]);

        let key = "sk-pio-testkey_0123456789abcdefghijklmnopqrstuvwxyz";
        let client = OfficialBotApiClient::new(&base_url, 12, key.to_string()).unwrap();

        // 1. poll_with_config
        match client.poll_with_config(true, &sample_config()).unwrap() {
            PollOutcome::Ok(r) => {
                assert_eq!(r.config_hash, "h1");
                assert_eq!(r.invitations.len(), 2);
                assert_eq!(
                    r.invitations[0].deck,
                    BotDeckRequest::Preset {
                        preset_id: "preset-0".to_string()
                    }
                );
                assert_eq!(
                    r.invitations[1].deck,
                    BotDeckRequest::Custom {
                        code: "BBBB".to_string()
                    }
                );
            }
            other => panic!("expected Ok, got {other:?}"),
        }

        // 2. poll_with_hash -> 200, 409, 401, 403 (retryable Err!), 400
        assert!(matches!(
            client.poll_with_hash(false, "h1").unwrap(),
            PollOutcome::Ok(_)
        ));
        assert_eq!(
            client.poll_with_hash(true, "old").unwrap(),
            PollOutcome::ResubmitConfig
        );
        assert_eq!(
            client.poll_with_hash(true, "h1").unwrap(),
            PollOutcome::Unauthorized
        );
        assert!(client.poll_with_hash(true, "h1").is_err());
        assert!(matches!(
            client.poll_with_config(true, &sample_config()).unwrap(),
            PollOutcome::BadRequest(_)
        ));

        // 3. accept_invitation -> 200, 404, 409, 401
        match client.accept_invitation("inv1").unwrap() {
            InvitationActionOutcome::Ok(acc) => {
                assert_eq!(acc.player_id, "bot-xyz");
                assert_eq!(acc.access_token, "tok-1");
            }
            other => panic!("expected Ok, got {other:?}"),
        }
        assert_eq!(
            client.accept_invitation("inv1").unwrap(),
            InvitationActionOutcome::NotFound
        );
        assert!(matches!(
            client.accept_invitation("inv1").unwrap(),
            InvitationActionOutcome::Conflict(_)
        ));
        assert_eq!(
            client.accept_invitation("inv1").unwrap(),
            InvitationActionOutcome::Unauthorized
        );

        // 4. reject_invitation -> 204 (with >1024 UTF-16 units truncated safely), 404
        let long_reason = "🔥".repeat(700);
        assert_eq!(
            client
                .reject_invitation("inv2", Some(&long_reason))
                .unwrap(),
            InvitationActionOutcome::Ok(())
        );
        assert_eq!(
            client.reject_invitation("inv2", None).unwrap(),
            InvitationActionOutcome::NotFound
        );

        // 5. fetch_supported_profiles
        assert_eq!(
            client.fetch_supported_profiles().unwrap(),
            vec!["official/v7.3.0".to_string()]
        );

        // Verify strict wire keys on captured requests
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs[0].method_path, "POST /api/bots/12/poll");
        assert_eq!(
            reqs[0].auth.as_deref(),
            Some(&format!("Bearer {key}") as &str)
        );
        let v0: Value = serde_json::from_str(&reqs[0].body).unwrap();
        let obj0 = v0.as_object().unwrap();
        assert_eq!(obj0.len(), 2);
        assert_eq!(obj0["assignable"], true);
        let cfg_obj = obj0["config"].as_object().unwrap();
        assert_eq!(cfg_obj.len(), 4);
        assert!(cfg_obj.contains_key("profileIds"));
        assert!(cfg_obj.contains_key("variants"));
        assert!(cfg_obj.contains_key("presetDecks"));
        assert!(cfg_obj.contains_key("acceptCustomDeck"));

        let v1: Value = serde_json::from_str(&reqs[1].body).unwrap();
        let obj1 = v1.as_object().unwrap();
        assert_eq!(obj1.len(), 2);
        assert_eq!(obj1["assignable"], false);
        assert_eq!(obj1["configHash"], "h1");

        let v10: Value = serde_json::from_str(&reqs[10].body).unwrap();
        let obj10 = v10.as_object().unwrap();
        assert_eq!(obj10.len(), 1);
        assert_eq!(
            obj10["reason"].as_str().unwrap().encode_utf16().count(),
            1024
        );

        let v11: Value = serde_json::from_str(&reqs[11].body).unwrap();
        assert_eq!(v11.as_object().unwrap().len(), 0);
    }
}
