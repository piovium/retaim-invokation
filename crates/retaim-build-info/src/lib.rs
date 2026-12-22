// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Non-const provenance accessors so downstream callers avoid MIR/metadata
// invalidation when the git HEAD commit or UTC build timestamp changes.

#[inline(never)]
pub fn git_sha() -> &'static str {
    env!("RETAIM_GIT_SHA")
}

#[inline(never)]
pub fn build_utc() -> &'static str {
    env!("RETAIM_BUILD_UTC")
}
