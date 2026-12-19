// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Base64 Protobuf wire codecs for `genius-invokation` `Notification`, `Request`, and `Response`.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use prost::Message as _;

use crate::pb;

/// Decode a base64-encoded `Notification` payload from SSE.
pub fn decode_notification_b64(b64: &str) -> Result<pb::Notification, String> {
    let bytes = B64.decode(b64.trim()).map_err(|e| e.to_string())?;
    pb::Notification::decode(bytes.as_slice()).map_err(|e| e.to_string())
}

/// Decode a base64-encoded RPC `Request` payload from SSE.
pub fn decode_request_b64(b64: &str) -> Result<pb::Request, String> {
    let bytes = B64.decode(b64.trim()).map_err(|e| e.to_string())?;
    pb::Request::decode(bytes.as_slice()).map_err(|e| e.to_string())
}

/// Encode an RPC `Response` to base64 for `POST /rooms/:roomId/players/:playerId/actionResponse`.
pub fn encode_response_b64(resp: &pb::Response) -> String {
    let mut buf = Vec::with_capacity(resp.encoded_len());
    resp.encode(&mut buf).expect("protobuf encode");
    B64.encode(&buf)
}
