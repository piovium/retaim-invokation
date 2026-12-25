// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Backwards-compatible façade over `codec`, `action_map`, `entity_vars`, and `session`.
// Keeps zero-skew single-encoder Parity directly via `retaim_core::encoder::encode_actor_features`.

use retaim_core::REGISTRY_V2;
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, encode_actor_features,
};
use retaim_core::v2::game::GameV2;
use retaim_core::v2::rl::HistoryEntry;
use retaim_core::v2::types::PlungingKind;

use crate::client::DeckPayload;
use crate::pb;

pub use crate::action_map::{
    choose_heuristic_response, fill_mask_from_pb_request, pb_action_to_rl_index,
    rl_index_to_pb_response, rl_index_to_pb_response_with_pv,
    rl_index_to_pb_response_with_pv_and_sub,
};
pub use crate::codec::{decode_notification_b64, decode_request_b64, encode_response_b64};
pub use crate::session::{CardOrigin, DecisionView, EntityRecord, ShadowSession};

/// Backwards-compatible wrapper around `ShadowSession` for existing callers and tests.
#[derive(Clone, Debug, Default)]
pub struct LiveHistoryTracker {
    inner: ShadowSession,
}

impl LiveHistoryTracker {
    pub fn new() -> Self {
        Self {
            inner: ShadowSession::new(0, None),
        }
    }

    pub fn session(&self) -> &ShadowSession {
        &self.inner
    }

    pub fn session_mut(&mut self) -> &mut ShadowSession {
        &mut self.inner
    }

    pub fn newest_first(&self) -> &[HistoryEntry] {
        self.inner.newest_first()
    }

    pub fn first_end_player(&self) -> u8 {
        self.inner.first_end_player()
    }

    pub fn plunging(&self, who: usize) -> PlungingKind {
        self.inner.plunging(who)
    }

    pub fn has_defeated_this_round(&self, who: usize) -> bool {
        self.inner.has_defeated_this_round(who)
    }

    pub fn observe_notification(&mut self, notif: &pb::Notification, my_who: usize) {
        self.inner.observe_notification(notif, my_who);
    }

    pub fn observe(&mut self, next: &pb::State) {
        self.inner.observe_state_only(next);
    }
}

/// Encode live `pb::State` without external tracker (convenience wrapper over `encode_pb_state_with_tracker`).
pub fn encode_pb_state(
    state: &pb::State,
    my_who: usize,
    req: Option<&pb::Request>,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) {
    let tracker = LiveHistoryTracker::new();
    encode_pb_state_with_tracker(
        state,
        my_who,
        req,
        &tracker,
        None,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        mask_out,
    );
}

/// Encode live `pb::State` plus explicit newest-first `HistoryEntry` slice directly via
/// `retaim_core::encoder::encode_actor_features` (0.0 ULP bit-exact train-serve parity).
#[allow(clippy::too_many_arguments)]
pub fn encode_pb_state_with_history(
    state: &pb::State,
    my_who: usize,
    req: Option<&pb::Request>,
    history_newest_first: &[HistoryEntry],
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) {
    let mut tracker = LiveHistoryTracker::new();
    tracker.inner.set_entries(history_newest_first.to_vec());
    encode_pb_state_with_tracker(
        state,
        my_who,
        req,
        &tracker,
        None,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        mask_out,
    );
}

/// Single-encoder zero-skew observation builder: reconstructs the tracked shadow `GameV2` and
/// delegates directly to `retaim_core::encoder::encode_actor_features` (zero duplicated float math!).
#[allow(clippy::too_many_arguments)]
pub fn encode_pb_state_with_tracker(
    state: &pb::State,
    my_who: usize,
    req: Option<&pb::Request>,
    tracker: &LiveHistoryTracker,
    own_deck: Option<&DeckPayload>,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) {
    let bits = fill_mask_from_pb_request(state, my_who, req, mask_out);
    let Some(shadow) = tracker
        .inner
        .build_shadow_game(state, my_who, req, own_deck, true)
    else {
        actor_out.fill(0.0);
        token_ids_out.fill(0);
        char_equip_ids_out.fill(0);
        return;
    };
    encode_actor_features(
        &REGISTRY_V2,
        &shadow.state,
        tracker.newest_first(),
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
    );
}

/// Reconstruct a `retaim_core::v2::game::GameV2` shadow copy from a live `pb::State` + `pb::Request`
/// so test-time SO-ISMCTS search and single-encoder inference run directly on `packages/server` matches.
pub fn reconstruct_shadow_game_state(
    state: &pb::State,
    my_who: usize,
    req: &pb::Request,
    tracker: &LiveHistoryTracker,
) -> Option<GameV2> {
    tracker
        .inner
        .build_shadow_game(state, my_who, Some(req), None, false)
}

/// Reconstruct shadow `GameV2` with optional `own_deck` so live SO-ISMCTS uses our real
/// remaining draw pile instead of generic placeholders.
pub fn reconstruct_shadow_game_state_with_deck(
    state: &pb::State,
    my_who: usize,
    req: &pb::Request,
    tracker: &LiveHistoryTracker,
    own_deck: Option<&DeckPayload>,
) -> Option<GameV2> {
    tracker
        .inner
        .build_shadow_game(state, my_who, Some(req), own_deck, false)
}
