# AGENTS.md — Retaim Invokation Agent Handbook

This file is the authoritative operational guide for AI agents (and engineers) training, evaluating, debugging, syncing, or extending **Retaim Invokation**.

## 1. Repository Overview

- **Stack**: Pure Rust (`edition = 2024`, Rust 1.100+) runtime & RL engine, plus TypeScript AOT compiler & TS-oracle verification harness (`ts/`, `tools/`). Zero Python runtime.
- **RL & Deep Learning**: **Burn 0.22.1** + **CubeCL** (`flex` CPU / `metal` Apple Silicon / `amx` Apple AMX / `cuda` NVIDIA / `wgpu`).
- **License**: **AGPL-3.0-or-later**. Every `.rs`, `.ts`, and `.mjs` file MUST start with:
  ```rust
  // Copyright (C) 2026 Piovium Labs
  // SPDX-License-Identifier: AGPL-3.0-or-later
  ```
- **Server Compatibility**: Connects directly as a Guest client to [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) `packages/server` (`/api/rooms`, SSE, Base64 Protobuf) with **zero server modifications**. Never modify tracked files in `vendor/genius-invokation` or a sibling `genius-invokation` checkout.

### Workspace Layout

| Crate / Dir | Responsibility | Key Entry Points |
| --- | --- | --- |
| `tools/` & `ts/src/compiler/` | Real-AST GamingTS (`.gts`) → Rust AOT compiler (`export_gts_ir.mjs` → `emit_registry.mjs` + `emit_hooks.mjs`) generating `crates/retaim-core/src/v2/generated/` (157 chars, 1,220 entities, 3,520 skills, 12 extensions, 391 `$` queries, 807 filters, 2,266 sharded hooks) | `tools/export_gts_ir.mjs`, `ts/src/compiler/emit_registry.mjs`, `ts/src/compiler/emit_hooks.mjs` |
| `crates/retaim-core` | Pure-Rust `v2` EventBatch micro-kernel (`GameV2`, `GameStateV2`, `ContStack`, `EventBatchV2`, zero per-card `official_id ==` hacks, O(N) `for_each_live_entity_info`, zero-alloc `legal_actions_into` & `clone_into`), 110-action bijection (`IDX_TECHNIQUE = 109`), L1d-resident 27.2 KiB LUT 64-token / 24-equip-slot encoder (`VOCAB_SIZE = 5400`), 68-char share-code codec, `decks/{meta,classic}.toml` + Synergy-Aware Deck Generator, Alpha-Beta search | `src/v2/`, `src/action.rs`, `src/encoder.rs`, `src/deck_pool.rs`, `src/share_code.rs`, `src/search.rs`, `tests/v2_core_integration.rs` |
| `crates/retaim-proto` | Compiled `proto/*.proto` (`prost` + vendored `protoc`), HTTP+SSE `ServerBotClient`, `LiveHistoryTracker`, single-encoder shadow `GameV2` reconstructor (0.0 ULP train-serve parity), and `proto_stdio_bot` for Layer 4 E2E | `src/bridge.rs`, `src/client.rs`, `examples/proto_stdio_bot.rs`, `tests/protocol_tests.rs` |
| `crates/retaim-ai` | Burn 0.22 **SOTA v3.5 `RetaimNet`** (PerceiverIO Cross-Encode/Decode + QK-Norm + SwiGLU + Dual-Bank Card × Target Pointer routed by hand feature `[14]` `EF2_OPP_TARGET` + Decoupled `V_pub` + Asymmetric Oracle Critic + 64-dim Belief Head), GPU-resident **R-NaD + PPO + Stratified PFSP** (`anchors` + `recent` + `reservoir`), and **Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS** | `src/main.rs`, `src/model.rs`, `src/ppo.rs`, `src/search_nn.rs`, `src/vec_env.rs` |
| `crates/retaim-bench` | Single- & multi-threaded raw + encoded rollout benchmark & `Search(d=2)` sanity check | `src/main.rs` |
| `crates/retaim-diff` | Zero-ignored-fields parity harness: `v2-upstream` (188/188 official Vitest traces) & `v2-fuzz` (zero-sync live `@gi-tcg/core` oracle fuzzer in `--real-dice` and `--always-omni` modes), integrated in `tests/diff_parity.rs` | `src/main.rs`, `src/v2_diff.rs`, `tests/diff_parity.rs` |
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
| **GCP NVIDIA L4 / A100 / H100** | `--no-default-features --features cuda` | CUDA + CubeCL kernel fusion (requires CUDA toolkit installed) |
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
| `m4` | `128 × 64` | `1024` | `128 / 4 / 3` | `checkpoints/m4_sota_v2` |
| `m4-pro` | `256 × 64` | `2048` | `192 / 6 / 4` | `checkpoints/m4_pro_sota_v2` |
| `l4` | `1024 × 128` | `4096` | `256 / 8 / 5` | `checkpoints/gcp_l4_sota_v2` |
| `cpu` | `32 × 32` | `256` | `64 / 4 / 2` | `checkpoints/cpu_smoke` |

- `train`: `--preset`, `--precision <f16|bf16|f32>`, `--decks <v7.3|classic|path.toml>`, `--mix-random 0.30`, `--num-envs 64`, `--rollout-steps 64`, `--updates 100`, `--minibatch 512`, `--epochs 3`, `--lr 3e-4`, `--seed 42`, `--d-model 128`, `--heads 4`, `--layers 3`, `--rnad-eta 0.02`, `--rnad-sync 25`, `--log-every 5`, `--eval-every 20`, `--save-every 20`, `--save checkpoints/burn_latest`, `--resume <path>`
- `eval`: `--preset`, `--decks`, `--checkpoint`, `--d-model`, `--heads`, `--layers`, `--games 32`, `--search-worlds 8`, `--search-sims 0`
- `bot`: `--preset`, `--deck-code <68-char-code>`, `--decks`, `--server http://127.0.0.1:3000`, `--room <id>`, `--name RetaimBurnAI`, `--heuristic`, `--checkpoint`, `--d-model`, `--heads`, `--layers`, `--search-worlds 8`, `--search-sims 0`

---

## 4. Verification & Upstream Sync Workflows

Run before every commit:
```bash
# 1. Pure-Rust workspace verification (fmt, clippy -D warnings, 43 tests, UPSTREAM.toml, 24 decks)
cargo xtask verify

# 2. TypeScript compiler/oracle/E2E typecheck
npm --prefix ts run typecheck

# 3. Full 4-layer TS oracle parity + Layer 4 Live Protobuf Wire E2E (requires built vendor/genius-invokation)
cargo test --release -p retaim-diff -- --ignored --nocapture --test-threads=1
cargo build --release -p retaim-proto --example proto_stdio_bot
node ts/src/e2e_proto/run_e2e.ts --games 12 --bot target/release/examples/proto_stdio_bot
```

### Syncing `vendor/genius-invokation` (`UPSTREAM.toml`)
```bash
# Dry-run diff check
cargo xtask sync

# Apply sync: copies/prunes proto/*.proto, updates UPSTREAM.toml, runs export_gts_ir.mjs -> emit_registry.mjs,
# and verifies UPSTREAM.toml + all 24 TOML decks
cargo xtask sync --apply
```

---

## 5. Non-Negotiable Core Invariants

1. **Zero per-card special-case hacks in `v2/`**: Never add per-card `official_id == ...` branches in `crates/retaim-core/src/v2/`. Only the 17 universal `commons.gts` mechanic IDs (`common_id`) and the 12 official `Extension` IDs belong in runtime code; all card semantics MUST be compiled from `.gts` via `tools/export_gts_ir.mjs` + `ts/src/compiler/`.
2. **100.000% zero-ignored-fields parity**: `v2-upstream` (`188/188` official Vitest traces) and `v2-fuzz` (`--real-dice` and `--always-omni`) must pass with `0 failed` and **zero ignored canonical fields**.
3. **Zero heap allocations in RL hot paths & L1d LUT budget**: `legal_actions_into` / `legal_action_bits` / `step_rl` never allocate on the heap; `GameV2::clone_into` copies only active `ContStack` prefixes; `encoder::TOTAL_LUT_BYTES` is compile-time guarded `<= 28 KiB`.
4. **Action-space & encoder train-serve parity**: `ACTION_SPACE_SIZE = 110` (`0..3` switch/choose, `3..7` visible innate skills 0..3, `7..47` play card × target, `47..57` tuning, `57` declare end, `58..90` mulligan, `90..104` reroll presets, `104..109` select card/option, `109` dedicated Technique). Hand feature `[14]` MUST carry `EF2_OPP_TARGET` (`ent_flag::OPP_TARGET`) for `model.rs`'s dual-bank card pointer. `retaim-proto` MUST delegate observation encoding directly to `retaim_core::encoder::encode_actor_features`.
5. **Zero hidden-info leak**: Opponent `ElementalTuning` discarded card ID is always masked to `0`; `determinize_for_observer` preserves attached cards in their zone and shuffles only unattached opponent hand/pile cards plus own draw pile.
6. **100% legal live Protobuf responses**: `ts/src/e2e_proto/run_e2e.ts` must complete across all 24 v7.3.0 meta & classic decks with `0 GiTcgIoError`.
7. **Strict lints & AGPL headers**: `unused_imports = "deny"`, `clippy::all + perf` `-D warnings`, and AGPL-3.0-or-later SPDX header on every `.rs`, `.ts`, and `.mjs` file.
