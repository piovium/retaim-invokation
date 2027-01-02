#!/bin/zsh
# SPDX-License-Identifier: AGPL-3.0-or-later
# macOS launchd wrapper for the official Bot API service (`retaim-ai bot-service`).
# Supports `--validate-only [blue|green]`, legacy single-instance mode (no arg),
# and zero-downtime Blue-Green (`blue|green`).

set -euo pipefail
umask 022

readonly REPO_ROOT="${0:A:h:h}"
cd "$REPO_ROOT"

VALIDATE_ONLY=0
if (( $# >= 1 )) && [[ "$1" == "--validate-only" ]]; then
  VALIDATE_ONLY=1
  shift
fi

# Soft-only FD bump avoids macOS 256-FD EMFILE across concurrent SSE matches.
if (( ! VALIDATE_ONLY )); then
  ulimit -Sn 4096 || true
fi

COLOR=""
if (( $# == 0 )); then
  LOG_FILE="$REPO_ROOT/runs/bot_service.log"
  ENV_FILE="$REPO_ROOT/runs/bot_service.env"
  STARTS_FILE="$REPO_ROOT/runs/bot_service.starts"
  LABEL_TAG="bot_service_launch"
elif (( $# == 1 )) && [[ "$1" == "blue" || "$1" == "green" ]]; then
  COLOR="$1"
  LOG_FILE="$REPO_ROOT/runs/bot_service_${COLOR}.log"
  ENV_FILE="$REPO_ROOT/runs/bot_service.${COLOR}.env"
  STARTS_FILE="$REPO_ROOT/runs/bot_service_${COLOR}.starts"
  LABEL_TAG="bot_service_launch:${COLOR}"
  if (( ! VALIDATE_ONLY )); then
    ACTIVE_FILE="$REPO_ROOT/runs/bot_service_active"
    ACTIVE_COLOR=""
    if [[ -f "$ACTIVE_FILE" ]]; then
      ACTIVE_COLOR="$(/usr/bin/tr -d '[:space:]' < "$ACTIVE_FILE" 2>/dev/null || true)"
    fi
    if [[ "$ACTIVE_COLOR" != "$COLOR" ]]; then
      exit 0
    fi
  fi
else
  print -u2 -- "[bot_service_launch] [CONFIG ERROR] usage: $0 [--validate-only] [blue|green]"
  exit $(( VALIDATE_ONLY ? 1 : 0 ))
fi

# Rotate log BEFORE opening FD 1/2 so exec writes to the fresh inode.
if (( ! VALIDATE_ONLY )); then
  mkdir -p "$REPO_ROOT/runs"
  if [[ -f "$LOG_FILE" ]]; then
    LOG_SIZE="$(/usr/bin/stat -f %z "$LOG_FILE" 2>/dev/null || print -- 0)"
    if [[ "$LOG_SIZE" =~ ^[0-9]+$ ]] && (( LOG_SIZE > 20971520 )); then
      /bin/mv -f "$LOG_FILE" "${LOG_FILE}.1"
    fi
  fi
  exec >> "$LOG_FILE" 2>&1
fi

ts() {
  /bin/date -u +"%Y-%m-%dT%H:%M:%SZ"
}

config_err() {
  if (( VALIDATE_ONLY )); then
    print -u2 -- "[$(ts)] [${LABEL_TAG}] [CONFIG ERROR] $*"
    exit 1
  fi
  print -- "[$(ts)] [${LABEL_TAG}] [CONFIG ERROR] $*"
  exit 0
}

if [[ ! -f "$ENV_FILE" ]]; then
  config_err "missing env file: $ENV_FILE"
fi
if ! /bin/zsh -n "$ENV_FILE" >/dev/null 2>&1; then
  config_err "syntax error in env file: $ENV_FILE"
fi

BIN=""
CKPT=""
TAG=""
BOT_ID=""
API_KEY_FILE=""
RETAIM_BOT_API_KEY=""
RETAIM_LIVE_META_OVERLAY=""
typeset -a EXTRA_ARGS
EXTRA_ARGS=()

if ! ( set -euo pipefail; source "$ENV_FILE" ) >/dev/null 2>&1; then
  config_err "failed to source env file (check unbound vars or readonly overrides): $ENV_FILE"
fi
source "$ENV_FILE"

[[ "${(t)EXTRA_ARGS}" == *array* ]] || config_err "EXTRA_ARGS must be a zsh array in $ENV_FILE"
for arg in "${EXTRA_ARGS[@]}"; do
  case "$arg" in
    --bot-id|--bot-id=*|--api-key|--api-key=*|--api-key-file|--api-key-file=*|--checkpoint|--checkpoint=*|--tag|--tag=*|--search-worlds|--search-worlds=*|--search-sims|--search-sims=*|--search-max-actions|--search-max-actions=*|--swap-forfeit|--keep-forfeit)
      config_err "wrapper-managed or disallowed flag in EXTRA_ARGS: $arg"
      ;;
  esac
done

[[ -n "$BIN" ]] || config_err "BIN is empty in $ENV_FILE"
[[ -x "$BIN" ]] || config_err "BIN is not executable: $BIN"
[[ -n "$BOT_ID" && "$BOT_ID" =~ ^[0-9]+$ ]] || config_err "BOT_ID must be a positive integer in $ENV_FILE"
[[ -n "$TAG" ]] || config_err "TAG is empty in $ENV_FILE"
[[ -n "$CKPT" ]] || config_err "CKPT is empty in $ENV_FILE"
[[ -f "$CKPT" ]] || config_err "CKPT file not found: $CKPT"

typeset -a AUTH_ARGS
AUTH_ARGS=()
if [[ -n "$API_KEY_FILE" ]]; then
  [[ -f "$API_KEY_FILE" ]] || config_err "API_KEY_FILE not found: $API_KEY_FILE"
  AUTH_ARGS=(--api-key-file "$API_KEY_FILE")
  unset RETAIM_BOT_API_KEY || true
elif [[ -n "${RETAIM_BOT_API_KEY:-}" ]]; then
  export RETAIM_BOT_API_KEY
else
  config_err "set either API_KEY_FILE (preferred, chmod 600) or RETAIM_BOT_API_KEY in $ENV_FILE"
fi

if [[ -n "${RETAIM_LIVE_META_OVERLAY:-}" ]]; then
  [[ -f "$RETAIM_LIVE_META_OVERLAY" ]] || config_err "RETAIM_LIVE_META_OVERLAY not found: $RETAIM_LIVE_META_OVERLAY"
  OVERLAY_MTIME="$(/usr/bin/stat -f %m "$RETAIM_LIVE_META_OVERLAY" 2>/dev/null || print -- 0)"
  OVERLAY_NOW="$(/bin/date +%s)"
  if [[ "$OVERLAY_MTIME" =~ ^[0-9]+$ ]] && (( OVERLAY_NOW - OVERLAY_MTIME > 172800 )); then
    OVERLAY_AGE_H=$(( (OVERLAY_NOW - OVERLAY_MTIME) / 3600 ))
    print -u2 -- "[$(ts)] [${LABEL_TAG}] [WARN] RETAIM_LIVE_META_OVERLAY is stale (${OVERLAY_AGE_H}h > 48h): $RETAIM_LIVE_META_OVERLAY"
  fi
  export RETAIM_LIVE_META_OVERLAY
else
  unset RETAIM_LIVE_META_OVERLAY || true
fi

# Sliding-window circuit breaker (>= 5 launches within 300s halts respawn).
NOW="$(/bin/date +%s)"
CUTOFF=$(( NOW - 300 ))
typeset -a RECENT_STARTS
RECENT_STARTS=()

if [[ -f "$STARTS_FILE" ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ "$line" =~ ^[0-9]+$ ]] && (( line >= CUTOFF )); then
      RECENT_STARTS+=("$line")
    fi
  done < "$STARTS_FILE"
fi

if (( ${#RECENT_STARTS[@]} >= 5 )); then
  if (( VALIDATE_ONLY )); then
    print -u2 -- "[$(ts)] [${LABEL_TAG}] [CIRCUIT OPEN] >= 5 launches in 300s in $STARTS_FILE"
    exit 1
  fi
  print -- "[$(ts)] [${LABEL_TAG}] [CIRCUIT OPEN] >= 5 launches in 300s; exiting 0 to halt respawn"
  exit 0
fi

if (( VALIDATE_ONLY )); then
  print -- "[$(ts)] [${LABEL_TAG}] validate-only OK (bot_id=${BOT_ID} tag=${TAG})"
  exit 0
fi

RECENT_STARTS+=("$NOW")
STARTS_TMP="${STARTS_FILE}.tmp.$$"
print -l -- "${RECENT_STARTS[@]}" > "$STARTS_TMP"
/bin/mv -f "$STARTS_TMP" "$STARTS_FILE"

print -- "[$(ts)] [${LABEL_TAG}] launching bot_id=${BOT_ID} bin=${BIN} ckpt=${CKPT} tag=${TAG} fd_soft=$(ulimit -Sn)"

exec /usr/bin/caffeinate -ims -- "$BIN" bot-service \
  "${EXTRA_ARGS[@]}" \
  --bot-id "$BOT_ID" \
  "${AUTH_ARGS[@]}" \
  --checkpoint "$CKPT" \
  --tag "$TAG"
