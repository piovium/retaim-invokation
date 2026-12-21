// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Build-time provenance metadata (`RETAIM_GIT_SHA`, `RETAIM_BUILD_UTC`) for
// unambiguous live-match telemetry in `MatchThoughtLogger`.

use std::path::Path;
use std::process::Command;

fn git_short_sha() -> String {
    let Ok(out) = Command::new("git")
        .args(["rev-parse", "--short=7", "HEAD"])
        .output()
    else {
        return "unknown".to_string();
    };
    if !out.status.success() {
        return "unknown".to_string();
    }
    let mut sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if sha.is_empty() {
        return "unknown".to_string();
    }
    if let Ok(st) = Command::new("git").args(["status", "--porcelain"]).output()
        && st.status.success()
        && !String::from_utf8_lossy(&st.stdout).trim().is_empty()
    {
        sha.push_str("-dirty");
    }
    sha
}

fn utc_build_stamp() -> String {
    let Ok(out) = Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%SZ"])
        .output()
    else {
        return "unknown".to_string();
    };
    if !out.status.success() {
        return "unknown".to_string();
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        "unknown".to_string()
    } else {
        s
    }
}

fn main() {
    if Path::new("../../.git/HEAD").exists() {
        println!("cargo:rerun-if-changed=../../.git/HEAD");
    }
    println!("cargo:rustc-env=RETAIM_GIT_SHA={}", git_short_sha());
    println!("cargo:rustc-env=RETAIM_BUILD_UTC={}", utc_build_stamp());
}
