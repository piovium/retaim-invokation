# AGENTS.md — Retaim Invokation Agent Handbook

This file is the authoritative operational guide for AI agents (and engineers) training, evaluating, debugging, syncing, or extending **Retaim Invokation**.

## 1. Repository Overview

- **Stack**: Pure Rust (`edition = 2024`, Rust `1.100.1`) runtime & RL engine, plus TypeScript AOT compiler & TS-oracle verification harness (`ts/`, Node `26.12.1`, pnpm `12.13.0`), all pinned in [mise.toml](./mise.toml). Zero Python runtime.
- **RL & Deep Learning**: **Burn 0.22.1** + **CubeCL** (`flex` CPU / `metal` Apple Silicon / `amx` Apple AMX / `cuda` NVIDIA / `wgpu`).
- **License**: **AGPL-3.0-or-later**. Every `.rs` and `.ts` file MUST start with:
  ```rust
  // Copyright (C) 2026 Piovium Labs
  // SPDX-License-Identifier: AGPL-3.0-or-later
  ```
- **Server Compatibility**: Connects directly as a Guest client to [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) `packages/server` (`/api/rooms`, SSE, Base64 Protobuf) with **zero server modifications**. Never modify tracked files in `vendor/genius-invokation` or a sibling `genius-invokation` checkout.

### Workspace Layout

| Crate / Dir | Responsibility | Key Entry Points |
| --- | --- | --- |
| `ts/src/compiler/` | Real-AST GamingTS (`.gts`) → Rust AOT compiler (`export_gts_ir.ts` → `emit_registry.ts` + `emit_hooks.ts`) generating `crates/retaim-core/src/v2/generated/` (157 chars, 1,220 entities, 3,520 skills, 12 extensions, 391 `$` queries, 807 filters, 2,266 sharded hooks) | `ts/src/compiler/export_gts_ir.ts`, `ts/src/compiler/emit_registry.ts`, `ts/src/compiler/emit_hooks.ts` |
| `crates/retaim-core` | Pure-Rust `v2` EventBatch micro-kernel (`GameV2`, `GameStateV2`, `ContStack`, `EventBatchV2`, zero per-card `official_id ==` hacks, O(N) `for_each_live_entity_info`, zero-alloc `legal_actions_into` & `clone_into`), 122-action 5-bank bijection (`IDX_DECLARE_END = 67`, `IDX_TECHNIQUE = 121`, `MAX_LEGAL_ACTIONS = 80`), L1d-resident LUT (≤ 21 KiB) 96-token Core-32+Context-64 encoder (`ACTOR_OBS_DIM = 2368`, `GLOBAL_FEAT_DIM = 64`, `CORE_TOKENS = 32`, `CONTEXT_TOKENS = 64`, `CHAR_EQUIP_SLOTS = 24`, `DENSE_VOCAB_SIZE = 5400`, GPU-only append-only `VOCAB_SIZE = 8192` + `STATIC_SEM [8192, 32]`), 32 universal functional threat buckets (`threat_bucket_for_def`), 68-char share-code codec, `decks/{meta,classic,community,focus_linnea}.toml` (339 decks) + Synergy-Aware Deck Generator, Alpha-Beta search | `src/v2/`, `src/action.rs`, `src/encoder.rs`, `src/deck_pool.rs`, `src/share_code.rs`, `src/search.rs`, `tests/v2_core_integration.rs` |
| `crates/retaim-proto` | Compiled `proto/*.proto` (`prost` + vendored `protoc`), HTTP+SSE `ServerBotClient`, `RoomCleanupHandle`, `fetch_game_log`, stateful `ShadowSession` delta `GameV2` reconstructor (`src/session.rs`, 0.0 ULP train-serve parity), and `proto_stdio_bot` for Layer 4 / 4.5 E2E | `src/bridge.rs`, `src/client.rs`, `src/session.rs`, `examples/proto_stdio_bot.rs`, `tests/protocol_tests.rs` |
| `crates/retaim-ai` | Burn 0.22 **SOTA v5.0 `RetaimNet`** (Compact Core 32 + Context 64 Hybrid Transformer + GPU-remapped `VOCAB_SIZE=8192` + `STATIC_SEM [8192, 32]` + pre-swap QK-Norm + SwiGLU / `--relu-sq` ungated `ReLU²` + 5-bank Card × Target Pointer routed by `target_bank` + HL-Gauss 31-bin `V_oracle` + `oracle_win_logit` + `p_win_logit` + 32-bucket Belief Head + 3 KataGo EOR aux heads + 2-stage CUDA Split-K `64 MiB` L2 cap + CPU IEEE RNE BF16 H2D packing + `--grad-checkpoint`), GPU-resident **exact R-NaD (`ema_adv_std` scaling + `lm_denom` KL) + PPO + unified single-opponent EMA Stratified PFSP + 1vN Exploiter (`--exploiter-ratio`) + FP32 EMA (`.ema.bpk`)** (`MAX_ACTIVE_PFSP_OPPS = 1`, `anchors` + `recent` + `reservoir`, `.pfsp/` `--resume` persistence), asymmetric **1vN focus-deck training** + `mutate_deck` curriculum, `.metrics.jsonl` observability, **Gumbel Sequential Halving + `SemanticMoveKey` SO-ISMCTS + universal blind Bayesian determinization (`OppDeckEvidence`) + 6-ply iterative-deepening lethal DFS (`∀` `ChooseActive`)**, and `runs/matches/*.{json,think.jsonl}` (5-ply PV, full board state, `match_end` summary) | `src/main.rs`, `src/model.rs`, `src/ppo.rs`, `src/search_nn.rs`, `src/vec_env.rs` |
| `crates/retaim-bench` | Single- & multi-threaded raw + encoded rollout benchmark & `Search(d=2)` sanity check | `src/main.rs` |
| `crates/retaim-diff` | Zero-ignored-fields parity harness: `v2-upstream` (189/189 official Vitest traces) & `v2-fuzz` (zero-sync live `@gi-tcg/core` oracle fuzzer in `--real-dice` and `--always-omni` modes), integrated in `tests/diff_parity.rs` | `src/main.rs`, `src/v2_diff.rs`, `tests/diff_parity.rs` |
| `crates/xtask` | Workspace automation (`verify`, `check-upstream`, `check-decks`, `sync [--apply]`) | `src/main.rs` |
| `ts/` | Canonical JSON snapshot serializer, Vitest trace capture, strict TS oracle worker, and Layer 4 Live Protobuf Wire E2E runner | `ts/src/canonical.ts`, `ts/src/capture/`, `ts/src/oracle/worker.ts`, `ts/src/e2e_proto/run_e2e.ts` |

---

## 2. Selecting the Compute Backend (CRITICAL)

`crates/retaim-ai/Cargo.toml` enables `flex` (CPU) by default. **Always pass `--no-default-features --features <backend>`** when targeting GPU or AMX:

| Target Hardware | Cargo Flags | Notes |
| --- | --- | --- |
| Linux/macOS CPU (debug / smoke) | *(default)* or `--features flex` | Burn Flex pure-Rust SIMD CPU |
| **Apple Silicon (M4 Mac — Train)** | `--no-default-features --features metal` | Native Metal + CubeCL fusion + persistent autotune cache + default FP16 rollout/R-NaD |
| **Apple Silicon (M4 Mac — Low-Latency Bot/Search)** | `--no-default-features --features amx` | Apple Silicon AMX/SME matrix coprocessor (`burn/flex,burn/apple-amx`), zero Metal dispatch overhead |
| **GCP NVIDIA RTX PRO 6000 Blackwell / L4 / A100 / H100** | `--no-default-features --features cuda` | CUDA + CubeCL kernel fusion + 2-stage Split-K (`sm_120` default BF16 rollout/R-NaD + CPU BF16 H2D packing; requires CUDA toolkit installed) |
| Vulkan / WebGPU | `--no-default-features --features wgpu` | Cross-platform GPU + CubeCL fusion |

- Always build and run training/benchmarks with **`--release`** (`lto = "fat"`, `codegen-units = 1`, `opt-level = 3`).
- Device auto-selection picks the enabled GPU before CPU; override explicitly with `BURN_DEVICE` if multiple GPUs exist.

---

## 3. Exact `retaim-ai` CLI Reference

```bash
cargo run --release -p retaim-ai [BACKEND_FLAGS] -- <train|eval|bot> [OPTIONS]
```

### Shared Architecture & Preset Flags (MUST match across `train`, `eval`, and `bot`!)

| Preset | `envs × T` | `minibatch` | Model (`d / h / L`) | Default Save Stem |
| --- | --- | --- | --- | --- |
| `m4` | `128 × 64` | `1024` | `128 / 4 / 3` | `checkpoints/m4_sota_v35` |
| `m4-pro` | `256 × 64` | `2048` | `192 / 6 / 4` | `checkpoints/m4_pro_sota_v35` |
| `l4` | `2048 × 128` | `8192` | `256 / 8 / 4` | `checkpoints/gcp_l4_sota_v50` (`mutate_ratio=0.15, gamma=0.999, rnad_sync=50`) |
| `cpu` | `32 × 32` | `256` | `64 / 4 / 2` | `checkpoints/cpu_smoke` |

- `train`: `--preset`, `--precision <f16|bf16|f32>`, `--decks <v7.3|classic|path.toml>`, `--focus-decks <v7.3|classic|path.toml|codes>`, `--focus-ratio 0.85`, `--mix-random 0.30`, `--mutate-ratio 0.0`, `--relu-sq`, `--grad-checkpoint`, `--ema-decay 0.995`, `--exploiter-ratio 0.20`, `--num-envs 64`, `--rollout-steps 64`, `--updates 100`, `--minibatch 512`, `--epochs 2`, `--lr 3e-4`, `--seed 42`, `--d-model 128`, `--heads 4`, `--layers 3`, `--rnad-eta 0.02`, `--rnad-sync 50`, `--log-every 5`, `--eval-every 20`, `--save-every 20`, `--save checkpoints/burn_latest`, `--resume <path>`
- `eval`: `--preset`, `--decks`, `--checkpoint`, `--d-model`, `--heads`, `--layers`, `--relu-sq` (auto-loaded from `.state.json`/`.meta.json`; CLI overrides), `--games 32`, `--search-worlds 8`, `--search-sims 0`, `--search-max-actions`
- `bot`: `--preset`, `--deck-code <68-char-code>`, `--decks`, `--server http://127.0.0.1:3000`, `--room <id>`, `--name RetaimBurnAI`, `--heuristic`, `--checkpoint`, `--d-model`, `--heads`, `--layers`, `--relu-sq` (auto-loaded from `.state.json`/`.meta.json`; CLI overrides), `--search-worlds 8`, `--search-sims 0`, `--search-max-actions 12`, `--private`, `--loop`, `--duration-mins <N>`, `--log-dir runs/matches`, `--no-match-logs`

---

## 4. Verification & Upstream Sync Workflows

Install the pinned toolchain once via `mise install`. Run before every commit:
```bash
# 1. Pure-Rust workspace verification (fmt, clippy -D warnings, 85 tests, UPSTREAM.toml, 339 decks)
mise run verify      # wraps: cargo xtask verify

# 2. TypeScript compiler/oracle/E2E typecheck
mise run typecheck   # wraps: npm --prefix ts run typecheck

# 3. Full multi-layer TS oracle parity + Layer 4 / 4.5 Live Protobuf Wire E2E (requires built vendor/genius-invokation)
mise run parity
mise run e2e
mise run bridge-parity
```

### Syncing `vendor/genius-invokation` (`UPSTREAM.toml`)
```bash
# Dry-run diff check
cargo xtask sync

# Apply sync: copies/prunes proto/*.proto, updates UPSTREAM.toml, runs export_gts_ir.ts -> emit_registry.ts,
# and verifies UPSTREAM.toml + all 339 TOML decks
mise run sync        # wraps: cargo xtask sync --apply
```

---

## 5. Non-Negotiable Core Invariants

1. **Zero per-card special-case hacks in `v2/`**: Never add per-card `official_id == ...` branches in `crates/retaim-core/src/v2/`. Only the 17 universal `commons.gts` mechanic IDs (`common_id`) and the 12 official `Extension` IDs belong in runtime code; all card semantics MUST be compiled from `.gts` via `ts/src/compiler/`.
2. **100.000% zero-ignored-fields parity**: `v2-upstream` (`189/189` official Vitest traces) and `v2-fuzz` (`--real-dice` and `--always-omni`) must pass with `0 failed` and **zero ignored canonical fields**.
3. **Zero heap allocations in RL hot paths & L1d LUT budget**: `legal_actions_into` / `legal_action_bits` / `step_rl` never allocate on the heap; `GameV2::clone_into` copies only active `ContStack` prefixes; `encoder::TOTAL_LUT_BYTES` is compile-time guarded `<= 28 KiB`.
4. **Action-space & encoder train-serve parity**: `ACTION_SPACE_SIZE = 122` (`0..3` switch/choose, `3..7` visible innate skills 0..3, `7..57` play card × 5 target banks, `57..67` tuning, `67` declare end, `68..100` mulligan, `100..116` reroll presets incl. `14=0x00` & `15=alive standby`, `116..121` select card/option, `121` dedicated Technique; `MAX_LEGAL_ACTIONS = 80`). Hand features `[14..19]` carry the compiled 5-bank `target_bank` one-hot for `model.rs`'s 5-bank pointer. `retaim-proto` MUST delegate observation encoding directly to `retaim_core::encoder::encode_actor_features`. NEVER encode `non_initial_played[opp]`, raw non-visible `vars[1..2]` on non-chars, hand `vars`, `SelectCard.kind`, or `RerollDice.remaining`.
5. **Zero hidden-info leak**: Opponent `ElementalTuning` discarded card ID is always masked to `0`; `determinize_for_observer` preserves attached cards in their zone and shuffles only unattached opponent hand/pile cards plus own draw pile; live/blind search (`blind_opp_deck: true`) uses rules-legal universal Bayesian determinization driven strictly by `OppDeckEvidence` (`ShadowSession::opp_seen_initial_counts()`) without peeking at hidden opponent hand/pile cards.
6. **100% legal live Protobuf responses**: `mise run e2e` and `mise run bridge-parity` must complete across all 28 v7.3.0 meta & classic decks with `0 GiTcgIoError` and `0 parity_errors`.
7. **Strict lints & AGPL headers**: `unused_imports = "deny"`, `clippy::all + perf` `-D warnings`, and AGPL-3.0-or-later SPDX header on every `.rs` and `.ts` file.
