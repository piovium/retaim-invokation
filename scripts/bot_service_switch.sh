#!/bin/zsh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Zero-downtime Blue-Green switcher for macOS launchd `org.piovium.retaim.bot-{blue,green}`.
# Runs `bot_service_launch.sh --validate-only <target>` BEFORE flipping `runs/bot_service_active`
# or signaling the outgoing color, and avoids auto-rollback to prevent drain-window split-brain.

set -euo pipefail
umask 022

if (( $# != 1 )) || [[ "$1" != "blue" && "$1" != "green" ]]; then
  print -u2 -- "usage: $0 <blue|green>"
  exit 1
fi

readonly TARGET="$1"
readonly OTHER=$([[ "$TARGET" == "blue" ]] && print -- "green" || print -- "blue")
readonly REPO_ROOT="${0:A:h:h}"
readonly ACTIVE_FILE="$REPO_ROOT/runs/bot_service_active"
readonly UID_NUM="$(id -u)"

# 1. Single-source pre-flight validation (env syntax, flags, overlay, binary, circuit breaker).
"$REPO_ROOT/scripts/bot_service_launch.sh" --validate-only "$TARGET"

# 1b. Refuse switching if target color is still running/draining (prevents rapid double-switch blackout).
TARGET_EXISTING_PID="$(/bin/launchctl list 2>/dev/null | /usr/bin/awk -v lbl="org.piovium.retaim.bot-${TARGET}" '$3 == lbl && $1 ~ /^[0-9]+$/ { print $1 }' || true)"
if [[ -n "$TARGET_EXISTING_PID" ]]; then
  print -u2 -- "[switch] ERROR: org.piovium.retaim.bot-${TARGET} is still running/draining (pid=$TARGET_EXISTING_PID); wait for it to finish draining before switching to $TARGET"
  exit 1
fi

# 2. Atomically flip active color marker.
mkdir -p "$REPO_ROOT/runs"
ACTIVE_TMP="${ACTIVE_FILE}.tmp.$$"
print -- "$TARGET" > "$ACTIVE_TMP"
/bin/mv -f "$ACTIVE_TMP" "$ACTIVE_FILE"
print -- "[switch] active color set to: $TARGET"

# 3. Signal outgoing color to release poll/slot locks and gracefully drain active matches.
OTHER_PID="$(/bin/launchctl list 2>/dev/null | /usr/bin/awk -v lbl="org.piovium.retaim.bot-${OTHER}" '$3 == lbl && $1 ~ /^[0-9]+$/ { print $1 }' || true)"
if [[ -n "$OTHER_PID" ]]; then
  print -- "[switch] sending SIGTERM to outgoing $OTHER (pid=$OTHER_PID) for graceful drain..."
  /bin/kill -TERM "$OTHER_PID" 2>/dev/null || true
fi

# 4. Kickstart target launchd agent immediately (it will wait cleanly for handover locks).
/bin/launchctl kickstart "gui/${UID_NUM}/org.piovium.retaim.bot-${TARGET}"

# 5. Wait up to 15s for target PID to appear. Do NOT auto-rollback while outgoing may still be draining.
TARGET_PID=""
for _ in {1..30}; do
  TARGET_PID="$(/bin/launchctl list 2>/dev/null | /usr/bin/awk -v lbl="org.piovium.retaim.bot-${TARGET}" '$3 == lbl && $1 ~ /^[0-9]+$/ { print $1 }' || true)"
  if [[ -n "$TARGET_PID" ]]; then
    break
  fi
  sleep 0.5
done

if [[ -z "$TARGET_PID" ]]; then
  print -u2 -- "[switch] ERROR: org.piovium.retaim.bot-${TARGET} did not report a PID within 15s."
  print -u2 -- "[switch] Inspect runs/bot_service_${TARGET}.log and runs/bot_service_${TARGET}.launchd.err."
  print -u2 -- "[switch] Once outgoing ${OTHER} finishes draining, recover manually with: ./scripts/bot_service_switch.sh ${OTHER}"
  exit 1
fi

print -- "[switch] OK: org.piovium.retaim.bot-${TARGET} running (pid=$TARGET_PID); outgoing=$OTHER (${OTHER_PID:-stopped})"
