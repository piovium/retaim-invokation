#!/bin/zsh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Status dashboard & `--check` health gate for Official Bot API Blue-Green KOTH.

set -euo pipefail

CHECK_MODE=0
if (( $# >= 1 )) && [[ "$1" == "--check" ]]; then
  CHECK_MODE=1
  shift
fi

readonly REPO_ROOT="${0:A:h:h}"
readonly BOT_ID="${1:-4}"
readonly ACTIVE_FILE="$REPO_ROOT/runs/bot_service_active"
readonly OVERLAY_FILE="$REPO_ROOT/runs/live_meta_overlay.toml"
readonly STOLEN_FILE="$REPO_ROOT/runs/stolen_decks.jsonl"
readonly SERVER_URL="${RETAIM_SERVER_URL:-https://play.piovium.org}"

FAILURES=()

ACTIVE_COLOR=""
print -- "=== Blue-Green Launchd Status ==="
if [[ -f "$ACTIVE_FILE" ]]; then
  ACTIVE_COLOR="$(/usr/bin/tr -d '[:space:]' < "$ACTIVE_FILE")"
  print -- "active_color: $ACTIVE_COLOR"
else
  print -- "active_color: (unset)"
  FAILURES+=("missing runs/bot_service_active")
fi
/bin/launchctl list 2>/dev/null | /usr/bin/grep -E 'org\.piovium\.retaim\.(bot-|ingest-live)' || print -- "(no bot launchd agents loaded)"

if [[ "$ACTIVE_COLOR" == "blue" || "$ACTIVE_COLOR" == "green" ]]; then
  ACTIVE_PID="$(/bin/launchctl list 2>/dev/null | /usr/bin/awk -v lbl="org.piovium.retaim.bot-${ACTIVE_COLOR}" '$3 == lbl && $1 ~ /^[0-9]+$/ { print $1 }' || true)"
  if [[ -z "$ACTIVE_PID" ]]; then
    FAILURES+=("active color '${ACTIVE_COLOR}' has no running PID")
  fi
  ERR_FILE="$REPO_ROOT/runs/bot_service_${ACTIVE_COLOR}.launchd.err"
  if [[ -s "$ERR_FILE" ]]; then
    FAILURES+=("non-empty stderr: $ERR_FILE")
  fi
  STARTS_FILE="$REPO_ROOT/runs/bot_service_${ACTIVE_COLOR}.starts"
  if [[ -f "$STARTS_FILE" ]]; then
    NOW="$(/bin/date +%s)"
    CUTOFF=$(( NOW - 300 ))
    CNT=0
    while IFS= read -r line || [[ -n "$line" ]]; do
      if [[ "$line" =~ ^[0-9]+$ ]] && (( line >= CUTOFF )); then
        CNT=$(( CNT + 1 ))
      fi
    done < "$STARTS_FILE"
    if (( CNT >= 5 )); then
      FAILURES+=("circuit breaker open for '${ACTIVE_COLOR}' (${CNT} launches in 300s)")
    fi
  fi
fi

print -- ""
print -- "=== Live API (Bot ID ${BOT_ID}) ==="
API_JSON="$(/usr/bin/curl -fsS --max-time 8 "${SERVER_URL}/api/bots?scope=active" || true)"
if [[ -z "$API_JSON" ]]; then
  print -- "(API query failed)"
  FAILURES+=("failed to query ${SERVER_URL}/api/bots?scope=active")
else
  if ! print -- "$API_JSON" | /usr/bin/python3 -c '
import json, sys
target = int(sys.argv[1])
data = json.load(sys.stdin)
bots = data if isinstance(data, list) else data.get("bots", [])
for b in bots:
    if b.get("id") == target:
        cfg = b.get("config", {})
        bid = b.get("id")
        bname = b.get("name")
        assign = b.get("assignable")
        cd = cfg.get("acceptCustomDeck")
        print(f"id={bid} name={bname} assignable={assign} custom_deck={cd}")
        print("description:", b.get("description"))
        print("variants:")
        for v in cfg.get("variants", []):
            print("  -", v.get("id"), ":", v.get("name"))
        presets = cfg.get("presetDecks", [])
        print(f"presets ({len(presets)}):", "  ".join(p.get("name", p.get("id", "?")) for p in presets))
        sys.exit(0 if assign is True else 2)
else:
    print(f"Bot ID {target} not found in active list")
    sys.exit(3)
' "$BOT_ID"; then
    FAILURES+=("Bot ID ${BOT_ID} missing or not assignable")
  fi
fi

print -- ""
print -- "=== Meta Overlay Freshness ==="
if [[ -f "$OVERLAY_FILE" ]]; then
  OVERLAY_AGE_H="$(/usr/bin/python3 -c '
import os, sys, time
p = sys.argv[1]
age_h = (time.time() - os.path.getmtime(p)) / 3600.0
size_kb = os.path.getsize(p) / 1024.0
print(f"{p} | size={size_kb:.1f} KiB | age={age_h:.1f}h", file=sys.stderr)
print(f"{age_h:.2f}")
' "$OVERLAY_FILE")"
  if /usr/bin/python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= 48.0 else 1)' "$OVERLAY_AGE_H"; then
    :
  else
    FAILURES+=("live_meta_overlay.toml stale (${OVERLAY_AGE_H}h > 48h)")
  fi
else
  print -- "missing: $OVERLAY_FILE"
  FAILURES+=("missing runs/live_meta_overlay.toml")
fi

print -- ""
print -- "=== Recent 5 KOTH Transitions ==="
if [[ -f "$STOLEN_FILE" ]]; then
  /usr/bin/tail -n 5 "$STOLEN_FILE" | /usr/bin/python3 -c '
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        r = json.loads(line)
    except Exception:
        continue
    ts = str(r.get("ts", ""))[:19]
    slot = r.get("slot")
    dec = r.get("decision")
    stk = r.get("win_streak")
    var = r.get("variant_id", "legacy")
    out = r.get("outcome")
    ckpt = r.get("checkpoint")
    lbl = r.get("persisted_label", r.get("label"))
    print(f"{ts} | slot=#{slot} | {dec} | streak={stk} | var={var} | outcome={out} | ckpt={ckpt} | {lbl}")
'
else
  print -- "(no stolen_decks.jsonl)"
fi

if (( CHECK_MODE )) && (( ${#FAILURES[@]} > 0 )); then
  print -u2 -- ""
  print -u2 -- "=== HEALTH CHECK FAILED ==="
  for msg in "${FAILURES[@]}"; do
    print -u2 -- "  - $msg"
  done
  exit 1
fi
