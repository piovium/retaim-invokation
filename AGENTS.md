# AGENTS.md — Retaim Invokation Agent Handbook

Authoritative operational guide for AI agents and engineers working on **Retaim Invokation**. Keep this file `< 20,000 B` so `<user_rules>` never truncates it. Detailed CLI flags live in [docs/CLI_REFERENCE.md](./docs/CLI_REFERENCE.md); live Bot API ops live in [docs/BOT_SERVICE_OPS.md](./docs/BOT_SERVICE_OPS.md).

## 1. Repository Overview

- **Stack**: Pure Rust (`edition = 2024`, Rust `1.100.1`), TypeScript AOT compiler & oracle harness (`ts/`, Node `26.15.1` native TS + `node --test`, pnpm `12.30.1` for upstream build) pinned in [mise.toml](./mise.toml), plus an **isolated optional PyTorch >=2.7 (2.9+ Blackwell) trainer** (`train/` + `crates/retaim-py/`, `python 3.12` + `uv 0.11` in [train/mise.toml](./train/mise.toml), excluded from root Cargo workspace).
- **Training vs Serving**: Training runs exclusively in `train/` (PyTorch `cu128` + `torch.compile` + GIL-free `PyO3`, exporting FP32 `.safetensors` with fail-closed `__metadata__`). Serving runs via **zero-Burn native Apple Silicon Metal** (`--no-default-features --features native-metal`) or **Burn 0.22.1 + CubeCL** (`flex`/`amx`/`metal`/`cuda`/`wgpu`; no `burn/autodiff`, no `burn/optim`, no `retaim-ai train`).
- **License**: **AGPL-3.0-or-later**. Every `.rs`, `.ts`, `.py`, and `.sh` file MUST start with the SPDX header.
- **Server Compatibility**: Official Bot API client (`POST /api/bots/:id/poll`) & guest client to [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) with zero server changes. Never modify tracked files in `vendor/genius-invokation`.

### Workspace Layout

| Crate / Dir | Responsibility | Key Entry Points |
| --- | --- | --- |
| `ts/src/compiler/` | Real-AST `.gts` → Rust AOT compiler (157 chars, 1,220 entities, 3,521 skills, 13 ext, 391 `$` queries, 806 filters, 2,267 hooks) | `export_gts_ir.ts`, `emit_registry.ts`, `analyze_semantics.ts`, `emit_gts_ir_tokens.ts` |
| `crates/retaim-build-info` | Pure-Rust build provenance (`git_sha`, `build_utc`) | `src/lib.rs`, `build.rs` |
| `crates/retaim-core` | Pure-Rust `v2` EventBatch micro-kernel (`GameV2`, `ContStack`, zero-alloc `legal_actions_into` / `clone_into`), 122-action bijection (`MAX_LEGAL_ACTIONS = 80`), 96-token encoder (`ACTOR_OBS_DIM = 2448`, `GLOBAL_FEAT_DIM = 144`, `VOCAB_SIZE = 8192`), share-code codec, 9 TOML pools (`23,788` decks) | `src/v2/`, `src/action.rs`, `src/encoder.rs`, `src/deck_pool.rs`, `src/share_code.rs` |
| `crates/retaim-proto` | Compiled `proto/*.proto`, HTTP+SSE `ServerBotClient`, `RoomCleanupHandle`, official Bot API (`bot_api.rs`), `dice_opt.rs`, two-pass `ShadowSession` (`0.0 ULP` parity) | `src/bot_api.rs`, `src/bridge.rs`, `src/client.rs`, `src/session.rs` |
| `crates/retaim-search` | Zero-Burn/Proto search: `SearchEvaluator`, `generated_cli` (SSOT `schema/model_spec.toml`), `opp_card_prior.rs` (60s `RETAIM_LIVE_META_OVERLAY` hot-reload), `mps_prior.rs`, Gumbel SO-ISMCTS + blind Bayesian det + `9-ply` lethal DFS | `src/evaluator.rs`, `src/generated_cli.rs`, `src/opp_card_prior.rs`, `src/mps_prior.rs`, `src/search_nn.rs` |
| `crates/retaim-infer-metal` | Native Apple Silicon Metal FP16 inference (zero Burn dispatch, auto-dispatches `v6`/`v7`/`v9`/`v10`/`v11 Arm B`) | `src/engine.rs`, `src/weights.rs`, `src/model_v9.rs` |
| `crates/retaim-env` | Zero-`burn` shared RL env (`RustBatchEnv`), `piovium/retaim-sdk` adapter, `try_resolve_deck_pool`, `mg_gae` / HL-Gauss targets | `src/vec_env.rs`, `src/rl_targets.rs`, `src/sdk_adapter.rs`, `src/decks.rs` |
| `crates/retaim-py` | Excluded PyO3 (`abi3-py311`) extension (`PyBatchEnv`, `PyBatchBlindSearch`, `PyMpsPrior`, share-code helpers) | `src/lib.rs`, `src/blind_search.rs`, `src/mps_py.rs` |
| `crates/retaim-ai` | Inference CLI: official `bot-service` (Blue-Green + live JSON hot-reload + emoji KOTH), `koth_core` shared rules, deprecated `koth`, `eval`/`bot`/`arena`/`stdio-bot`/`verify-parity`/`analyze`/`puzzle-mine`/`eval-replays`/`diag-v12` | `src/main.rs`, `src/bot_service.rs`, `src/koth_core.rs`, `src/live_match.rs`, `src/cli_util.rs`, `src/replay.rs` |
| `crates/retaim-bench` / `diff` | Rollout benchmark; zero-ignored-fields parity harness (`v2-upstream`, `v2-fuzz`) | `src/main.rs`, `src/v2_diff.rs` |
| `crates/xtask` | Automation (`verify`, `check-spdx`, `check-agents`, `codegen`, `ladder`, `ingest-live`, `check-upstream`, `check-decks`, `regen-share-ids`, `update-sdk`, `sync [--apply]`) | `src/main.rs`, `src/codegen.rs`, `src/ingest_live.rs` |
| `train/` | `uv`+`maturin` PyTorch >=2.7 trainer, `verify_parity.py`, `forge_{v9,ultimate,v12}.py`, `conquest.py`, `deck_forge.py`, `tests/` | `train/pyproject.toml`, `train/mise.toml`, `train/retaim_train/` |
| `scripts/` | macOS `launchd` Blue-Green Bot API ops (`bot_service_{launch,switch,status}.sh`, `ingest_live_job.sh`), legacy `koth_launch.sh` | `docs/BOT_SERVICE_OPS.md` |
| `ts/` | Canonical JSON serializer, Vitest capture, strict TS oracle worker, Layer 4/4.5 E2E & `dual_arena.ts` | `ts/src/oracle/worker.ts`, `ts/src/e2e_proto/` |

---

## 2. Selecting the Compute Backend

`crates/retaim-ai/Cargo.toml` defaults to `flex` (CPU). Always build/run inference & benchmarks with `--release` (or `--profile release-fast`).

| Target Hardware | Cargo Flags | Notes |
| --- | --- | --- |
| CPU (debug / smoke) | *(default)* or `--features flex` | Burn Flex SIMD CPU |
| Apple Silicon Metal (Prod) | `--no-default-features --features native-metal` | Zero-Burn FP16 (`retaim-infer-metal`); ~20s rebuilds |
| Apple Silicon Metal (Burn) | `--no-default-features --features metal` | Burn Metal + CubeCL Fusion (plus `--native-metal` runtime flag) |
| Apple Silicon AMX | `--no-default-features --features amx` | Low-latency single-room CPU bot/search |
| NVIDIA CUDA | `--no-default-features --features cuda` | Inference Split-K, default BF16 |
| Vulkan / WebGPU | `--no-default-features --features wgpu` | Cross-platform GPU |

---

## 3. CLI Summary (Full Flags in [docs/CLI_REFERENCE.md](./docs/CLI_REFERENCE.md))

```bash
cargo run --release -p retaim-ai [BACKEND_FLAGS] -- <subcommand> [OPTIONS]
```

All subcommands support `-h`/`--help`. Shared search flags are SSOT in [schema/model_spec.toml](./schema/model_spec.toml) → `crates/retaim-search/src/generated_cli.rs`.

| Subcommand | Purpose |
| --- | --- |
| `bot-service` | **Production** official Bot API service (emoji KOTH, `--live-config-file` hot-reload, Blue-Green handover; see [docs/BOT_SERVICE_OPS.md](./docs/BOT_SERVICE_OPS.md)) |
| `eval` / `arena` | Single-pool evaluation & paired-seat A/B arena (`paired_elo_ci_95`) |
| `bot` / `stdio-bot` | Legacy single-room guest bot; JSON-RPC stdio player for `dual_arena.ts` |
| `koth` | **Deprecated** legacy guest-room KOTH (`docs/KOTH_LAUNCHD.md`) |
| `verify-parity` | Golden `.safetensors` parity check (`--tol 1e-4` FP32, `--native-metal` FP16) |
| `analyze` / `puzzle-mine` / `eval-replays` | `SerializedLog -> GameV2` replay analysis, 9-ply lethal puzzle miner, calibration metrics |
| `diag-v12` | 250-state `D1–D8` behavioral diagnostic suite |

Trainer parity & launch: `cd train && uv sync && uv run python -m retaim_train.verify_parity --retaim-ai ../target/release/retaim-ai --arch v9 --v11-arm-b --layers 8`.

---

## 4. Verification & Upstream Sync Workflows

```bash
# Pure-Rust workspace verify (fmt, clippy -D warnings, tests, check-spdx, check-agents, codegen --check, UPSTREAM.toml, decks/*.toml)
mise run verify          # wraps: cargo xtask verify

# TypeScript typecheck/tests & Python checks (cargo test skips Metal GPU tests via #[ignore])
mise run typecheck && mise run test-ts && mise run verify-py

# Multi-layer TS oracle parity + Layer 4/4.5 Live Protobuf Wire E2E
mise run parity && mise run e2e && mise run bridge-parity

# Upstream sync (dry-run vs apply)
cargo xtask sync && mise run sync
```

Run ignored Metal GPU tests in `crates/retaim-infer-metal` **only when live bots are stopped**: `cargo test -p retaim-infer-metal -- --ignored`.

---

## 5. Non-Negotiable Core Invariants

1. **Zero per-card special-case hacks in `v2/`**: Never add per-card `official_id == ...` branches in `crates/retaim-core/src/v2/`. Only the 17 universal `commons.gts` mechanic IDs (`common_id`) and the 13 official `Extension` IDs belong in runtime code; all card semantics MUST be compiled from `.gts` via `ts/src/compiler/`.
2. **100.000% zero-ignored-fields parity**: `v2-upstream` (`189/189` official Vitest traces) and `v2-fuzz` (`--real-dice` and `--always-omni`) must pass with `0 failed` and **zero ignored canonical fields**.
3. **Zero heap allocations in RL hot paths & L1d LUT budget**: `legal_actions_into` / `legal_action_bits` / `step_rl` never allocate on the heap; `GameV2::clone_into` copies only active `ContStack` prefixes; `encoder::TOTAL_LUT_BYTES` is compile-time guarded `<= 21 KiB`.
4. **Action-space & encoder train-serve parity**: `ACTION_SPACE_SIZE = 122` (`0..3` switch/choose, `3..7` innate skills 0..3, `7..57` play card × 5 target banks, `57..67` tuning, `67` declare end, `68..100` mulligan, `100..116` reroll presets, `116..121` select card/option, `121` Technique; `MAX_LEGAL_ACTIONS = 80`). `retaim-proto` MUST delegate observation encoding directly to `retaim_core::encoder::encode_actor_features`. NEVER encode `non_initial_played[opp]`, raw non-visible `vars[1..2]` on non-chars, hand `vars`, `SelectCard.kind`, `RerollDice.remaining`, `HISTORY.caused_turn_switch`, or opp `is_fast`.
5. **Zero hidden-info leak**: Opponent `ElementalTuning` discarded card ID is always masked to `0`; `determinize_for_observer` preserves attached cards and shuffles only unattached opp hand/pile + own draw pile; live/blind search (`blind_opp_deck: true`) uses Bayesian determinization driven strictly by `OppDeckEvidence`.
6. **100% legal live Protobuf responses**: `mise run e2e` (`12` games) and `mise run bridge-parity` (all `28` v7.3.0 meta & classic decks) must complete with `0 GiTcgIoError` and `0 parity_errors`.
7. **Strict lints, secrets & AGPL headers**: `unused_imports = "deny"`, `clippy::all + perf` `-D warnings`, AGPL-3.0-or-later SPDX header on every `.rs`/`.ts`/`.py`/`.sh`, and NEVER read/echo `runs/bot_service.key` or `access_token` in logs/`Debug`.

---

## 6. Research Chronicle & Multi-Agent Handoff

- **SSOT Split**: `AGENTS.md` = static invariants & commands; `ROADMAP.md` = current baseline, checklists, rejected traps; **[GitHub Issue #4](https://github.com/piovium/retaim-invokation/issues/4)** = immutable milestone chronicle (`1–3/week`), Master Ledger, Maintainer Baton, TOC; native sub-issues (`#27` unified `v12`, `#20` replay/spectator RFC).
- **Cold-Start Precedence**: **`git HEAD` > live infra (`launchctl` / `gcloud`) > active Wave Issue (`#27`) > `#4` Baton > `ROADMAP.md`**.
- **Public Privacy Gate (MANDATORY before posting)**: strip `/Users/`, `/home/`, credentials, internal IPs, player UIDs/`guest-*`, room IDs, local PIDs, and non-consenting handles. Save offline drafts to gitignored `runs/chronicle_drafts/`.

## 7. Autonomous Execution & Cost-Gate Contract

1. Reconcile [docs/EMPIRICAL_LEDGER.md](./docs/EMPIRICAL_LEDGER.md) before any `> $10` GPU spend.
2. Require a `< $15` Python-only 1-factor control probe before porting new neural modules to Burn/Metal.
3. Use recurring `CronExpression` watchdogs for remote GPU or `> 15m` subagent runs; kill superseded crons before adding new ones.
4. Before launching paid cloud GPUs or major schema/search pivots, consult `.agents/skills/` (`gpu-experiment-gate`, `red-team-audit`).
