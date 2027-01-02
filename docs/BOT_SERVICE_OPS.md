# Official Bot API Service Operations Guide (`bot-service`)

Production playbook for running **Retaim v12** on `https://play.piovium.org` via the official `piovium/genius-invokation` Bot API with **zero-downtime Blue-Green `launchd` handover**, **1-second JSON config hot-reload**, **emoji-only KOTH slots**, and **scheduled `ingest-live` prior refresh**.

---

## 1. Architecture

```text
launchd (PID 1, Aqua GUI session)
 ├── org.piovium.retaim.bot-blue   ──► scripts/bot_service_launch.sh blue   ──► caffeinate -ims -- <BIN> bot-service ...
 ├── org.piovium.retaim.bot-green  ──► scripts/bot_service_launch.sh green  ──► caffeinate -ims -- <BIN> bot-service ...
 └── org.piovium.retaim.ingest-live (StartInterval=21600) ──► scripts/ingest_live_job.sh
```

- **Active selector**: `runs/bot_service_active` (`blue` or `green`).
- **Secrets**: `runs/bot_service.key` (`chmod 600`, gitignored — never commit, print, or log).
- **Zero-downtime handover**:
  - `runs/bot_service_poll.lock` serializes who holds the `/api/bots/:id/poll` lease.
  - On `SIGTERM`, the outgoing instance runs `kick_poll_state(false)`, immediately releases `bot_service_poll.lock` + `slot<N>.lock`s, and keeps draining active matches while settling KOTH through `koth_state.lock`.
  - The incoming instance acquires the locks immediately, serves live traffic with 0s downtime, and hot-syncs any `slot<N>_deck.json` updated by the draining predecessor via `mtime` polling.
- **KOTH invariants**:
  - Emoji-only `presetDecks[].name`: `#N ⚔️` (`0`), `#N 🔥S` (`1–2`), `#N 🏆S` (`3–5`), `#N 👑S` (`6–9`), `#N 🔥👑S` (`10+`), plus ` ⚡` for AI-forged decks.
  - Deterministic content-hash `presetId`: `koth-<slot>@<hash8>` (changes only when `share_code` changes).
  - Instant-forfeit swaps are permanently disabled (`keep_forfeit = true`).

## 2. Day-to-Day Commands

```bash
# Status dashboard
./scripts/bot_service_status.sh

# Strict health check (exits non-zero on missing PID, assignable!=true, stderr, circuit open, stale overlay > 48h)
./scripts/bot_service_status.sh --check

# Pre-flight validate an env file without starting or rotating logs
./scripts/bot_service_launch.sh --validate-only blue

# Zero-downtime Blue-Green switch (validates target BEFORE touching active state or signaling outgoing)
./scripts/bot_service_switch.sh green   # or blue
```

## 3. Zero-Restart Hot-Reload (`runs/bot_service_live.json`)

Edit `runs/bot_service_live.json` to update `variants`, `koth_sort` (`"slot"` | `"streak"`), `koth_variants`, `accept_custom_deck`, `max_rooms`, or `max_dup_trios` within `1s` (fail-closed strict schema; typos reject cleanly and preserve prior settings).

```json
{
  "variants": [
    { "id": "master", "name": "🏆 超大杯 Venti · 打擂 KOTH", "worlds": 32, "sims": 192, "max_actions": 24 },
    { "id": "standard", "name": "☕ 大杯 Grande · 休闲 Casual", "worlds": 16, "sims": 64, "max_actions": 16 },
    { "id": "fast", "name": "⚡ 中杯 Tall · 极速 Fast", "worlds": 8, "sims": 16, "max_actions": 12 }
  ],
  "koth_sort": "slot",
  "koth_variants": ["master"],
  "accept_custom_deck": true,
  "max_rooms": 10,
  "max_dup_trios": 2
}
```

## 4. Building & Deploying a New Binary

```bash
# Zero-Burn Apple Silicon native Metal binary (~20s incremental rebuilds once Burn is feature-gated)
cargo build --release -p retaim-ai --no-default-features --features native-metal
cp -f target/release/retaim-ai runs/bin/retaim-ai-v12-bot.tmp
chmod +x runs/bin/retaim-ai-v12-bot.tmp
mv -f runs/bin/retaim-ai-v12-bot.tmp runs/bin/retaim-ai-v12-bot

# Switch to the idle color (check with ./scripts/bot_service_status.sh)
./scripts/bot_service_switch.sh <blue|green>
```

Note: Do NOT double-switch while the target color is still draining active matches (`bot_service_switch.sh` refuses to switch until the target PID exits).
