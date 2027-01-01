#!/bin/zsh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Blue-green macOS launchd wrapper for immutable single-weight KOTH server.

set -euo pipefail
umask 022

if (( $# != 1 )) || [[ "$1" != "blue" && "$1" != "green" ]]; then
  print -u2 -- "[koth_launch] [CONFIG ERROR] usage: $0 <blue|green>"
  exit 0
fi

readonly COLOR="$1"
readonly REPO_ROOT="${0:A:h:h}"
cd "$REPO_ROOT"

# Soft-only FD bump preserves macOS hard limit (unlimited) while avoiding 256-FD EMFILE.
ulimit -Sn 4096 || true

readonly CAPS_FILE="$REPO_ROOT/runs/koth_caps.json"
readonly LOG_FILE="$REPO_ROOT/runs/koth_${COLOR}.log"
readonly ENV_FILE="$REPO_ROOT/runs/koth.${COLOR}.env"
readonly STARTS_FILE="$REPO_ROOT/runs/koth_${COLOR}.starts"

# 1. Pre-Metal fail-closed cap==0 guard (zero external deps; /usr/bin only).
# Valid CAP == 0 exits silently (zero launchd spam); missing/malformed caps log [CONFIG ERROR].
log_caps_err() {
  mkdir -p "$REPO_ROOT/runs"
  print -- "[$(/bin/date -u +"%Y-%m-%dT%H:%M:%SZ")] [koth_launch:${COLOR}] [CONFIG ERROR] $*" >> "$LOG_FILE"
  exit 0
}

if [[ ! -f "$CAPS_FILE" ]]; then
  log_caps_err "missing caps file: $CAPS_FILE"
fi

CAP_TYPE="$(/usr/bin/plutil -type "$COLOR" "$CAPS_FILE" 2>/dev/null || true)"
if [[ "$CAP_TYPE" != "integer" ]]; then
  log_caps_err "caps key '$COLOR' missing or not an integer in $CAPS_FILE (type=${CAP_TYPE:-parse-error})"
fi

CAP="$(/usr/bin/plutil -extract "$COLOR" raw -o - "$CAPS_FILE" 2>/dev/null || true)"
if [[ ! "$CAP" =~ ^[0-9]+$ ]]; then
  log_caps_err "invalid non-negative integer cap '$CAP' for '$COLOR' in $CAPS_FILE"
fi
if (( CAP == 0 )); then
  exit 0
fi

# 2. Rotate log BEFORE opening FD 1/2 so exec writes to the fresh inode.
mkdir -p "$REPO_ROOT/runs"
if [[ -f "$LOG_FILE" ]]; then
  LOG_SIZE="$(/usr/bin/stat -f %z "$LOG_FILE" 2>/dev/null || print -- 0)"
  if [[ "$LOG_SIZE" =~ ^[0-9]+$ ]] && (( LOG_SIZE > 20971520 )); then
    /bin/mv -f "$LOG_FILE" "${LOG_FILE}.1"
  fi
fi
exec >> "$LOG_FILE" 2>&1

ts() {
  /bin/date -u +"%Y-%m-%dT%H:%M:%SZ"
}

config_err() {
  print -- "[$(ts)] [koth_launch:${COLOR}] [CONFIG ERROR] $*"
  exit 0
}

# 3. Load and validate per-color environment file (never allow wrapper flag overrides).
if [[ ! -f "$ENV_FILE" ]]; then
  config_err "missing env file: $ENV_FILE"
fi

if ! /bin/zsh -n "$ENV_FILE" >/dev/null 2>&1; then
  config_err "syntax error in env file: $ENV_FILE"
fi

BIN=""
CKPT=""
TAG=""
RETAIM_LIVE_META_OVERLAY=""
typeset -a EXTRA_ARGS
EXTRA_ARGS=()

# Pre-validate sourcing in a subshell so unbound-var or runtime errors exit 0 via config_err
# rather than crashing launchd into a 15s respawn loop.
if ! ( set -euo pipefail; source "$ENV_FILE" ) >/dev/null 2>&1; then
  config_err "failed to source env file (check unbound vars or readonly overrides): $ENV_FILE"
fi
source "$ENV_FILE"

[[ "${(t)EXTRA_ARGS}" == *array* ]] || config_err "EXTRA_ARGS must be a zsh array in $ENV_FILE"
for arg in "${EXTRA_ARGS[@]}"; do
  case "$arg" in
    --instance|--instance=*|--caps-file|--caps-file=*|--checkpoint|--checkpoint=*|--tag|--tag=*)
      config_err "wrapper-managed flag forbidden in EXTRA_ARGS: $arg"
      ;;
  esac
done

[[ -n "$BIN" ]] || config_err "BIN is empty in $ENV_FILE"
[[ -n "$CKPT" ]] || config_err "CKPT is empty in $ENV_FILE"
[[ -n "$TAG" ]] || config_err "TAG is empty in $ENV_FILE"
[[ -x "$BIN" ]] || config_err "BIN is not executable: $BIN"
[[ -f "$CKPT" ]] || config_err "CKPT file not found: $CKPT"

if [[ -n "${RETAIM_LIVE_META_OVERLAY:-}" ]]; then
  [[ -f "$RETAIM_LIVE_META_OVERLAY" ]] || config_err "RETAIM_LIVE_META_OVERLAY not found: $RETAIM_LIVE_META_OVERLAY"
  OVERLAY_SIZE="$(/usr/bin/stat -f %z "$RETAIM_LIVE_META_OVERLAY" 2>/dev/null || print -- 0)"
  OVERLAY_MTIME="$(/usr/bin/stat -f %m "$RETAIM_LIVE_META_OVERLAY" 2>/dev/null || print -- 0)"
  OVERLAY_NOW="$(/bin/date +%s)"
  if [[ "$OVERLAY_SIZE" =~ ^[0-9]+$ ]] && (( OVERLAY_SIZE == 0 )); then
    print -- "[$(ts)] [koth_launch:${COLOR}] [WARN] RETAIM_LIVE_META_OVERLAY is empty: $RETAIM_LIVE_META_OVERLAY"
  elif [[ "$OVERLAY_MTIME" =~ ^[0-9]+$ ]] && (( OVERLAY_NOW - OVERLAY_MTIME > 172800 )); then
    OVERLAY_AGE_H=$(( (OVERLAY_NOW - OVERLAY_MTIME) / 3600 ))
    print -- "[$(ts)] [koth_launch:${COLOR}] [WARN] RETAIM_LIVE_META_OVERLAY is stale (${OVERLAY_AGE_H}h > 48h): $RETAIM_LIVE_META_OVERLAY"
  fi
  export RETAIM_LIVE_META_OVERLAY
else
  unset RETAIM_LIVE_META_OVERLAY || true
fi

# 4. Sliding-window circuit breaker (>= 5 launches within 300s halts respawn).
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
  print -- "[$(ts)] [koth_launch:${COLOR}] [CIRCUIT OPEN] >= 5 launches in 300s; exiting 0 to halt respawn"
  exit 0
fi

RECENT_STARTS+=("$NOW")
STARTS_TMP="${STARTS_FILE}.tmp.$$"
print -l -- "${RECENT_STARTS[@]}" > "$STARTS_TMP"
/bin/mv -f "$STARTS_TMP" "$STARTS_FILE"

print -- "[$(ts)] [koth_launch:${COLOR}] launching bin=${BIN} ckpt=${CKPT} tag=${TAG} cap=${CAP} fd_soft=$(ulimit -Sn)"

# 5. Direct exec with macOS caffeinate (forks assertion child on NOTE_EXIT, execvp's BIN into main PID).
exec /usr/bin/caffeinate -ims -- "$BIN" koth \
  "${EXTRA_ARGS[@]}" \
  --instance "$COLOR" \
  --caps-file "$CAPS_FILE" \
  --checkpoint "$CKPT" \
  --tag "$TAG"
