#!/bin/zsh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Scheduled non-destructive `cargo xtask ingest-live` refresh job for `launchd`.
# Updates `runs/live_meta_overlay.toml` and `runs/v8_hotlist.toml` (hot-reloaded by `bot-service`
# every 60s without restarting any match). NEVER deletes `runs/matches/` or `checkpoints/`.

set -euo pipefail
umask 022

readonly REPO_ROOT="${0:A:h:h}"
cd "$REPO_ROOT"

readonly LOG_FILE="$REPO_ROOT/runs/ingest_live.log"
readonly LOCK_DIR="$REPO_ROOT/runs/ingest_live.lock"
mkdir -p "$REPO_ROOT/runs"

# Rotate log > 10 MiB before opening FD 1/2.
if [[ -f "$LOG_FILE" ]]; then
  LOG_SIZE="$(/usr/bin/stat -f %z "$LOG_FILE" 2>/dev/null || print -- 0)"
  if [[ "$LOG_SIZE" =~ ^[0-9]+$ ]] && (( LOG_SIZE > 10485760 )); then
    /bin/mv -f "$LOG_FILE" "${LOG_FILE}.1"
  fi
fi
exec >> "$LOG_FILE" 2>&1

ts() {
  /bin/date -u +"%Y-%m-%dT%H:%M:%SZ"
}

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  print -- "[$(ts)] [ingest_live_job] already running (lock held); skipping"
  exit 0
fi
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT

# Prefer mise-managed cargo when launched from minimal launchd PATH.
export PATH="$HOME/.local/share/mise/shims:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

print -- "[$(ts)] [ingest_live_job] starting ingest-live refresh"
if [[ -x "$REPO_ROOT/target/release/xtask" ]]; then
  "$REPO_ROOT/target/release/xtask" ingest-live
else
  cargo xtask ingest-live
fi
print -- "[$(ts)] [ingest_live_job] completed"
