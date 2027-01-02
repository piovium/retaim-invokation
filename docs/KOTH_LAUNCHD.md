# [DEPRECATED] Legacy Guest-Room macOS Blue-Green `launchd` KOTH Guide

> [!WARNING]
> **Deprecated.** Live serving has migrated to the official Bot API (`retaim-ai bot-service` + `org.piovium.retaim.bot-{blue,green}`). See **[BOT_SERVICE_OPS.md](./BOT_SERVICE_OPS.md)**. This file is retained for historical reference only.

Production supervision playbook for running the multi-room Native Metal King-of-the-Hill (`retaim-ai koth`) server on Apple Silicon macOS with **`PPID=1` process isolation**, **zero-downtime blue-green rollouts**, and **built-in sleep prevention**.

---

## 1. Architecture Overview

Two static user LaunchAgents (`org.piovium.retaim.koth-blue` and `org.piovium.retaim.koth-green`) invoke the tracked wrapper [`scripts/koth_launch.sh`](../scripts/koth_launch.sh) with `blue` or `green`:

```text
launchd (PID 1, Aqua GUI session)
 ├── org.piovium.retaim.koth-blue  ──► scripts/koth_launch.sh blue  ──► exec caffeinate -ims -- <BIN> koth --instance blue ...
 └── org.piovium.retaim.koth-green ──► scripts/koth_launch.sh green ──► exec caffeinate -ims -- <BIN> koth --instance green ...
                                                                           └── reads runs/koth_caps.json ({"blue": 10, "green": 0})
```

### Design Guarantees

| Mechanism | Implementation | Why It Matters |
| --- | --- | --- |
| **Session & GPU QoS** | `LimitLoadToSessionType=Aqua`, `ProcessType=Interactive` | Guarantees full Metal GPU access and prevents macOS background/App Nap throttling; survives IDE/terminal restarts cleanly. |
| **Crash Recovery vs Clean Drain** | `KeepAlive={SuccessfulExit=false}`, `ThrottleInterval=15`, `ExitTimeOut=600` | Auto-restarts on unexpected crashes (`exit != 0`), stays stopped when cleanly drained to cap `0` (`exit 0`), and gives active matches up to 10 minutes on `SIGTERM` or reboot. |
| **FD Limit Safety** | `SoftResourceLimits=4096`, `HardResourceLimits=16384`, plus `ulimit -Sn 4096` | Avoids macOS's `256` soft file-descriptor default (`EMFILE`) across 10 concurrent SSE rooms + per-slot locks. |
| **Sleep Prevention** | `exec /usr/bin/caffeinate -ims -- "$BIN" koth ...` | `caffeinate` forks a child assertion watcher (`NOTE_EXIT`) and `execvp`s `retaim-ai` directly into the main PID so `launchd` signals and exit codes pass straight through. Holds `PreventUserIdleSystemSleep`, `PreventSystemSleep`, and `PreventDiskIdle` while allowing the display to sleep (`-d` omitted). |
| **Pre-Metal Fail-Closed Guard** | `/usr/bin/plutil -type <color>` == `integer` and `cap > 0` | A dormant color (`cap == 0`, missing file, or invalid JSON) exits `0` immediately before loading weights or initializing Metal. |
| **Inode-Safe Log Rotation** | `StandardOutPath=/dev/null`; wrapper rotates `> 20 MiB` -> `.1` before `exec >> "$LOG" 2>&1` | Prevents `launchd` from keeping an open FD pinned to a renamed log inode; `StandardErrorPath` (`runs/koth_<color>.launchd.err`) stays `0 B` during normal operation and only captures pre-`exec` wrapper errors. |
| **Crash-Loop Circuit Breaker** | Config errors exit `0`; `>= 5` launches within `300s` (`runs/koth_<color>.starts`) exits `0` | Prevents 15-second infinite crash loops and stale slot-lock churn when a binary or checkpoint is misconfigured. |
| **Fail-Closed Cap Keying** | Wrapper marks internal vars `readonly`, rejects `--instance`/`--caps-file`/`--checkpoint`/`--tag` in `EXTRA_ARGS`, and appends them last | `runs/koth.<color>.env` cannot override wrapper-managed identity or cap flags. Always keep **both** `"blue"` and `"green"` keys in `runs/koth_caps.json`. |

---

## 2. Initial Setup

Replace `<REPO_ROOT>` below with your absolute repository path (for example, `$(pwd)`).

### 2.1 Stage Immutable Binaries & Per-Color `.env` Files

Always copy release binaries into `runs/bin/` (gitignored) instead of pointing directly at `target/release/retaim-ai`, so subsequent local `cargo build` commands never overwrite a running binary.

```bash
mkdir -p runs/bin
RUSTFLAGS="-C target-cpu=native" cargo build --release -p retaim-ai --no-default-features --features metal
cp target/release/retaim-ai runs/bin/retaim-ai-v9
```

Create `runs/koth.blue.env` (and an analogous `runs/koth.green.env` for the standby color):

```zsh
# runs/koth.blue.env — sourced by scripts/koth_launch.sh (gitignored)
BIN="<REPO_ROOT>/runs/bin/retaim-ai-v9"
CKPT="<REPO_ROOT>/checkpoints/v9_final.ema.safetensors"
TAG="v9-final"
# Optional: uncomment if you maintain a hot-reloaded live meta overlay (60s mtime)
# RETAIM_LIVE_META_OVERLAY="<REPO_ROOT>/runs/live_meta_overlay.toml"
EXTRA_ARGS=(
  --native-metal
  --slots 1..10
  --max-rooms 10
  # Required on a fresh checkout before runs/slot{1..10}_deck.json exist:
  # --deck-code "<68-CHAR-SHARE-CODE>"
  --streak-blind-threshold 6
  --max-blind-box-rooms 4
  --search-worlds 32
  --search-sims 128
  --search-max-actions 16   # explicit override (koth default: 24)
  # Optional: uncomment to override auto-default `runs/mps_prior_chi8.bin` (v2.bin is local/gitignored)
  # --mps-prior-weight 0.5
  # --mps-prior-path "<REPO_ROOT>/runs/mps_prior_v2.bin"
  # Optional: substitute AI-forged decks when live slots exceed the duplicate-trio limit (default: 1; 0 disables)
  # --forge-decks "<REPO_ROOT>/runs/forge_koth_pool.toml"
  # --max-dup-trios 1
)
```

> [!NOTE]
> - `scripts/koth_launch.sh` automatically appends `--instance <color>`, `--caps-file <REPO_ROOT>/runs/koth_caps.json`, `--checkpoint "$CKPT"`, and `--tag "$TAG"` and rejects duplicates in `EXTRA_ARGS`.
> - On a clean checkout where `runs/slot{1..10}_deck.json` do not exist yet, uncomment `--deck-code "<68-CHAR-SHARE-CODE>"` (or seed `runs/slot{1..10}_deck.json` first); otherwise `koth` skips unseeded slots and opens `0` rooms.

### 2.2 Initialize `runs/koth_caps.json`

Always write **both** keys atomically (via temp file + `mv`) so neither color can fall back to an omitted-key default:

```bash
printf '{"blue": 10, "green": 0}\n' > runs/koth_caps.json.tmp && mv runs/koth_caps.json.tmp runs/koth_caps.json
```

### 2.3 Install LaunchAgent Plists

Create `~/Library/LaunchAgents/org.piovium.retaim.koth-blue.plist` (and a mirror `org.piovium.retaim.koth-green.plist` with `blue` replaced by `green` in `Label`, `StandardErrorPath`, and the final `ProgramArguments` string):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>org.piovium.retaim.koth-blue</string>
	<key>LimitLoadToSessionType</key>
	<string>Aqua</string>
	<key>ProcessType</key>
	<string>Interactive</string>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<dict>
		<key>SuccessfulExit</key>
		<false/>
	</dict>
	<key>ThrottleInterval</key>
	<integer>15</integer>
	<key>ExitTimeOut</key>
	<integer>600</integer>
	<key>SoftResourceLimits</key>
	<dict>
		<key>NumberOfFiles</key>
		<integer>4096</integer>
	</dict>
	<key>HardResourceLimits</key>
	<dict>
		<key>NumberOfFiles</key>
		<integer>16384</integer>
	</dict>
	<key>WorkingDirectory</key>
	<string><REPO_ROOT></string>
	<key>StandardOutPath</key>
	<string>/dev/null</string>
	<key>StandardErrorPath</key>
	<string><REPO_ROOT>/runs/koth_blue.launchd.err</string>
	<key>ProgramArguments</key>
	<array>
		<string>/bin/zsh</string>
		<string><REPO_ROOT>/scripts/koth_launch.sh</string>
		<string>blue</string>
	</array>
</dict>
</plist>
```

Validate both plists and bootstrap them into the logged-in Aqua GUI domain:

```bash
plutil -lint ~/Library/LaunchAgents/org.piovium.retaim.koth-blue.plist
plutil -lint ~/Library/LaunchAgents/org.piovium.retaim.koth-green.plist

launchctl bootstrap "gui/$(id -u)" ~/Library/LaunchAgents/org.piovium.retaim.koth-blue.plist
launchctl bootstrap "gui/$(id -u)" ~/Library/LaunchAgents/org.piovium.retaim.koth-green.plist
```

### 2.4 Verify Live Health & Sleep Assertions

```bash
# Inspect launchd state (blue running with PPID=1; green dormant with last exit code 0)
launchctl print "gui/$(id -u)/org.piovium.retaim.koth-blue" | grep -E 'state =|pid =|last exit'
launchctl print "gui/$(id -u)/org.piovium.retaim.koth-green" | grep -E 'state =|pid =|last exit'

# Confirm caffeinate -ims holds system/disk assertions without blocking display sleep
pmset -g assertions | grep -E 'caffeinate|PreventUserIdleSystemSleep|PreventSystemSleep|PreventDiskIdle|PreventUserIdleDisplaySleep'

# Tail live server logs
tail -f runs/koth_blue.log
```

---

## 3. Zero-Downtime Blue-Green Rollout & Rollback

Assume `blue` is currently serving `10/10` rooms (`{"blue": 10, "green": 0}`) and you want to deploy a new binary or checkpoint onto `green`:

1. **Stage `green`**: Copy the new immutable binary to `runs/bin/` and update `runs/koth.green.env` (`BIN`, `CKPT`, `TAG`, `EXTRA_ARGS`).
2. **Canary (`8/2`)**: Atomically shift 2 rooms to `green` and wake `koth-green`:
   ```bash
   printf '{"blue": 8, "green": 2}\n' > runs/koth_caps.json.tmp && mv runs/koth_caps.json.tmp runs/koth_caps.json
   launchctl kickstart -p "gui/$(id -u)/org.piovium.retaim.koth-green"
   ```
   `blue` stops opening replacements for 2 vacated slots after in-progress games finish (zero interrupted matches), while `green` claims those 2 slots.
3. **Verify Canary**: Inspect `runs/koth_green.log` and `runs/koth_green.launchd.err` (`0 B`) for clean room creation, Metal init, and completed games.
4. **Full Cutover (`0/10`)**:
   ```bash
   printf '{"blue": 0, "green": 10}\n' > runs/koth_caps.json.tmp && mv runs/koth_caps.json.tmp runs/koth_caps.json
   ```
   `blue` drains its remaining rooms gracefully and exits `0` (because `KeepAlive.SuccessfulExit=false`, `launchd` does not respawn it).
5. **Instant Rollback**: Reverse the JSON back to `{"blue": 10, "green": 0}` and run `launchctl kickstart -p "gui/$(id -u)/org.piovium.retaim.koth-blue"`.

> [!WARNING]
> **GPU Contention**: Never run `cargo test -p retaim-infer-metal -- --ignored` or heavy local Metal benchmarks while live KOTH rooms are serving on the same Mac. During blue-green overlap, dual Metal processes (`v7` + `v9-Deep`) coexist cleanly within `< 1 GiB` unified memory.

### Resetting the Circuit Breaker or Stopping Both Agents

- **Clear tripped breaker** (after fixing a config/binary issue): `rm -f runs/koth_<color>.starts && launchctl kickstart -p "gui/$(id -u)/org.piovium.retaim.koth-<color>"`.
- **Graceful full stop** (lets active games finish): set `{"blue": 0, "green": 0}` in `runs/koth_caps.json`.
- **Unregister agents**:
  ```bash
  launchctl bootout "gui/$(id -u)/org.piovium.retaim.koth-blue"
  launchctl bootout "gui/$(id -u)/org.piovium.retaim.koth-green"
  ```

---

## 4. Runtime Files & Logs

All runtime artifacts remain in the standard gitignored `runs/` directory:

| Path | Purpose |
| --- | --- |
| `runs/koth_{blue,green}.log` (and `.log.1`) | Live KOTH stdout/stderr (rotated at `> 20 MiB` on launch) |
| `runs/koth_{blue,green}.launchd.err` | Pre-`exec` `launchd` / wrapper stderr (`0 B` when healthy) |
| `runs/koth.{blue,green}.env` | Per-color binary, checkpoint, tag, overlay, and CLI flags |
| `runs/koth_caps.json` | Atomic two-key room cap controller (`{"blue": N, "green": M}`) |
| `runs/koth_{blue,green}.starts` | 300-second sliding-window launch timestamps for circuit breaker |
| `runs/slot{1..10}_deck.json` & `runs/slot{1..10}.lock` | Persisted defending deck/streak state and cross-process slot locks |
| `runs/koth_pid_<pid>.{lock,json}` | Live fleet slot/room status & kernel-verified PID liveness |
| `runs/forge_dedup.lock` | Cross-process lock coordinating duplicate-trio Forge deck substitution |
| `runs/blind_box_seats.{lock,json}` & `runs/stolen_decks.jsonl` | Cross-process cap-4 blind-box seat registry and stolen-deck log |
| `runs/matches/` | Completed match replay JSONs |
