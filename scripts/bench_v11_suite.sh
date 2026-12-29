#!/usr/bin/env bash
# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reproducible runner for the 8-track Retaim v11 benchmark suite.
# Defaults to --dry-run when no --execute flag is provided.

set -euo pipefail

TRACK="all"
DRY_RUN=1
BACKEND="flex"
NATIVE_METAL=0
PRECISION="f32"
CKPT_A=""
CKPT_B=""
REPLAY_DIR=""
SDK_DIR="../retaim-sdk"
GAMES=256
SEED=42

usage() {
  cat <<'EOF'
Usage: bench_v11_suite.sh [OPTIONS]
  --track <all|gi-meta|gi-live-meta|gi-cold-96|gi-live-6d|gi-dual-arena|gi-replays|sdk-poke-liars|sdk-sts>
  --execute                Run commands instead of printing them (default: --dry-run)
  --dry-run                Print commands only without executing
  --backend <flex|metal|cuda|wgpu|amx>
  --native-metal           Enable native Apple Silicon Metal FP16 runtime (never use while live KOTH runs)
  --precision <f16|bf16|f32>
  --ckpt-a <path>          Candidate checkpoint for GI tracks
  --ckpt-b <path>          Baseline checkpoint for GI arena/dual-arena tracks
  --replay-dir <path>      Local replay directory for gi-replays
  --sdk-dir <path>         Path to piovium/retaim-sdk checkout (default: ../retaim-sdk)
  --games <N>              Paired game count for GI arena tracks (default: 256)
  --seed <S>               Base RNG seed (default: 42)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --track) TRACK="$2"; shift 2 ;;
    --execute) DRY_RUN=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --native-metal) NATIVE_METAL=1; shift ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --ckpt-a) CKPT_A="$2"; shift 2 ;;
    --ckpt-b) CKPT_B="$2"; shift 2 ;;
    --replay-dir) REPLAY_DIR="$2"; shift 2 ;;
    --sdk-dir) SDK_DIR="$2"; shift 2 ;;
    --games) GAMES="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

run_cmd() {
  echo "[bench] $*"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$@"
  fi
}

gi_feat_flags=(--no-default-features --features "$BACKEND")
gi_rt_flags=(--precision "$PRECISION")
if [[ "$NATIVE_METAL" -eq 1 ]]; then
  gi_rt_flags+=(--native-metal)
fi

A_PATH="${CKPT_A:-<CKPT_A>}"
B_PATH="${CKPT_B:-<CKPT_B>}"
R_DIR="${REPLAY_DIR:-<REPLAY_DIR>}"

abs_path() {
  python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$1"
}

if [[ "$DRY_RUN" -eq 0 ]]; then
  if [[ "$NATIVE_METAL" -eq 1 || "$BACKEND" == "metal" ]] && [[ "$(uname -s)" == "Darwin" ]]; then
    active_koth="$(launchctl list 2>/dev/null | awk '$1 ~ /^[0-9]+$/ && $3 ~ /^org\.piovium\.retaim\.koth-/ {print $3 " (PID " $1 ")"}')"
    if [[ -n "$active_koth" ]]; then
      echo "[bench] ERROR: live KOTH Metal agent is running: $active_koth — stop it or use --backend flex" >&2
      exit 1
    fi
  fi
  [[ -n "$CKPT_A" ]] && A_PATH="$(abs_path "$CKPT_A")"
  [[ -n "$CKPT_B" ]] && B_PATH="$(abs_path "$CKPT_B")"
  [[ -n "$REPLAY_DIR" ]] && R_DIR="$(abs_path "$REPLAY_DIR")"
  [[ -n "$SDK_DIR" ]] && SDK_DIR="$(abs_path "$SDK_DIR")"
fi

should_run() {
  [[ "$TRACK" == "all" || "$TRACK" == "$1" ]]
}

if [[ "$DRY_RUN" -eq 0 ]]; then
  if should_run "gi-meta" || should_run "gi-live-meta" || should_run "gi-cold-96" || should_run "gi-live-6d" || should_run "gi-dual-arena"; then
    if [[ -z "$CKPT_A" || -z "$CKPT_B" ]]; then
      echo "Error: --ckpt-a and --ckpt-b are required with --execute for track '$TRACK'" >&2
      exit 2
    fi
  fi
  if should_run "gi-replays" && [[ -z "$REPLAY_DIR" || -z "$CKPT_A" ]]; then
    echo "Error: --replay-dir and --ckpt-a are required with --execute for track 'gi-replays'" >&2
    exit 2
  fi
fi

if should_run "gi-meta"; then
  run_cmd cargo run --release -p retaim-ai "${gi_feat_flags[@]}" -- arena \
    --ckpt-a "$A_PATH" --ckpt-b "$B_PATH" --decks decks/meta.toml \
    --games "$GAMES" --seed "$SEED" "${gi_rt_flags[@]}" --out runs/bench_gi_meta.json
fi

if should_run "gi-live-meta"; then
  run_cmd cargo run --release -p retaim-ai "${gi_feat_flags[@]}" -- arena \
    --ckpt-a "$A_PATH" --ckpt-b "$B_PATH" --decks decks/live_meta.toml \
    --games "$GAMES" --seed "$SEED" "${gi_rt_flags[@]}" --out runs/bench_gi_live_meta.json
fi

if should_run "gi-cold-96"; then
  run_cmd cargo run --release -p retaim-ai "${gi_feat_flags[@]}" -- arena \
    --ckpt-a "$A_PATH" --ckpt-b "$B_PATH" --decks decks/cold_96.toml \
    --games "$GAMES" --seed "$SEED" "${gi_rt_flags[@]}" --out runs/bench_gi_cold_96.json
fi

if should_run "gi-live-6d"; then
  run_cmd env -C train uv run python scripts/exp111_search_scaling.py \
    --ckpt-a "$A_PATH" --ckpt-b "$B_PATH" \
    --pools live_meta:6d --grid 0,4x2,8x4,16x8 --pairs 64 --seed "$SEED" \
    --self-recovery --out ../runs/bench_gi_live_6d.json
fi

if should_run "gi-dual-arena"; then
  run_cmd node ts/src/e2e_proto/dual_arena.ts \
    --decks decks/meta.toml --matchup-mode mirror --games 128 --seed "$SEED" \
    --out runs/bench_gi_dual_arena.json \
    --bot-a target/release/retaim-ai stdio-bot --checkpoint "$A_PATH" "${gi_rt_flags[@]}" \
    --bot-b target/release/retaim-ai stdio-bot --checkpoint "$B_PATH" "${gi_rt_flags[@]}"
fi

if should_run "gi-replays"; then
  run_cmd cargo run --release -p retaim-ai "${gi_feat_flags[@]}" -- eval-replays \
    "$R_DIR" --checkpoint "$A_PATH" --max-files 200 --min-round 1 \
    "${gi_rt_flags[@]}" --out runs/bench_gi_replays.json
fi

if should_run "sdk-poke-liars"; then
  run_cmd cargo test --manifest-path "$SDK_DIR/Cargo.toml" -p retaim-poke-adapter -p retaim-liars-dice-adapter -p retaim-sdk-infer
fi

if should_run "sdk-sts"; then
  run_cmd cargo test --manifest-path "$SDK_DIR/Cargo.toml" -p retaim-sts-adapter -- --nocapture
fi
