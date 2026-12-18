# AGENTS.md — Retaim Invokation Agent Handbook

This file is the authoritative operational guide for AI agents (and engineers) training, evaluating, debugging, or extending **Retaim Invokation**.

## 1. Repository Overview

- **Stack**: 100% Pure Rust (`edition = 2024`, Rust 1.100+), zero Python runtime.
- **RL & Deep Learning**: **Burn 0.22.1** + **CubeCL** (`flex` CPU / `metal` Apple Silicon / `cuda` NVIDIA / `wgpu`).
- **License**: **AGPL-3.0-or-later**. Every `.rs` file MUST start with:
  ```rust
  // Copyright (C) 2026 Piovium Labs
  // SPDX-License-Identifier: AGPL-3.0-or-later
  ```
- **Server Compatibility**: Connects directly as a Guest client to [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) `packages/server` (`/api/rooms`, SSE, Base64 Protobuf) with **zero server modifications**. Never modify the sibling `genius-invokation` repo when working here.

### Workspace Layout

| Crate | Responsibility | Key Entry Points |
| --- | --- | --- |
| `crates/retaim-core` | Zero-dep, zero-alloc `Copy` `GameState` (1,016B, incl. 8-step action history ring & type-safe `PileCard`), 11-module `engine/` with unified `emit_legal_actions` & TigerStyle `debug_assert_invariants()`, SWAR `u64` dice, O(1) reactions & pre-resolved 8-byte `EffectOp` registry (157 chars / 612 skills / 640 cards / 112 summons / 502 statuses with baked `listen_mask` + `special_flags`), native 68-char share-code codec, versioned `decks/meta.toml` + Synergy-Aware General Deck Generator (149/149 chars), 40-token Entity+History+Cardsformer LUT encoder, info-set determinization, move-ordered Alpha-Beta search | `src/engine/`, `src/encoder.rs`, `src/share_code.rs`, `src/deck_pool.rs`, `src/generated_registry.rs`, `tests/rules_and_parity.rs`, `tests/battle_scenarios.rs` |
| `crates/retaim-data-gen` | Parses official `.gts` files + `share_id.json` (`vendor/genius-invokation/packages/data/src` submodule) and regenerates `generated_registry.rs` + `generated_share_ids.rs` | `src/main.rs` |
| `crates/retaim-proto` | Compiles `proto/*.proto` (`prost` + vendored `protoc`), HTTP+SSE `ServerBotClient`, `LiveHistoryTracker`, and live shadow `GameState` reconstructor | `src/bridge.rs`, `src/client.rs`, `tests/protocol_tests.rs` |
| `crates/retaim-ai` | Burn 0.22 SOTA v3 `RetaimNetV3` (`M=8` Perceiver Cross-Attention + Fused QKV/SwiGLU + RmsNorm + Entity-Pointer Policy Head + Oracle Critic + Belief Head + FP16/BF16 rollout), GPU-resident rollout buffers & contiguous per-epoch permutation minibatches, exact DeepNash R-NaD + Clipped-Value PPO + KL early-stop + learner-masked PFSP trainer, Belief-PUCT v2 (1-ply lethal, virtual loss, public-state eval cache, KataGo FPU), evaluator, live server bot | `src/main.rs`, `src/model.rs`, `src/ppo.rs`, `src/search_nn.rs`, `src/vec_env.rs` |
| `crates/retaim-bench` | Single- & multi-threaded raw + encoded rollout benchmark & `Search(d=2)` sanity check | `src/main.rs` |
| `crates/retaim-diff` | Differential Oracle, Lockstep Fuzzer, 149-char & 493-card Certifiers, Adversarial Stress Fuzzer (9 scenarios incl. Nahida Seed of Skandha), and Official v7.3.0 Upstream Edge-Case Suite (`upstream-traces`, 173/173 Vitest traces via `tools/capture_upstream_tests.mjs`), integrated as **13 `--fail-on-diff` tests** in `tests/diff_parity.rs` | `src/main.rs`, `src/upstream.rs`, `tests/diff_parity.rs`, `tools/ts_oracle_worker.mjs`, `tools/capture_upstream_tests.mjs` |

---

## 2. Selecting the Compute Backend (CRITICAL)

`crates/retaim-ai/Cargo.toml` enables `flex` (CPU) by default. **Always pass `--no-default-features --features <backend>`** when targeting GPU:

| Target Hardware | Cargo Flags | Notes |
| --- | --- | --- |
| Linux/macOS CPU (debug / smoke) | *(default)* or `--features flex` | Burn Flex pure-Rust SIMD CPU |
| **Apple Silicon (M4 Mac — Train)** | `--no-default-features --features metal` | Native Metal + CubeCL fusion + persistent autotune cache + default FP16 rollout/R-NaD |
| **Apple Silicon (M4 Mac — Low-Latency Bot/Search)** | `--no-default-features --features amx` | Apple Silicon AMX/SME matrix coprocessor (`burn/flex,burn/apple-amx`), zero Metal dispatch overhead |
| **GCP NVIDIA L4 / A100 / H100** | `--no-default-features --features cuda` | CUDA + CubeCL kernel fusion (requires CUDA toolkit installed) |
| Vulkan / WebGPU | `--no-default-features --features wgpu` | Cross-platform GPU + CubeCL fusion |

- Always build and run training/benchmarks with **`--release`** (`lto = "fat"`, `codegen-units = 1`, `opt-level = 3`). Debug builds are ~20–50x slower.
- Device auto-selection picks the enabled GPU before CPU; override explicitly with `BURN_DEVICE` if multiple GPUs exist.

---

## 3. Exact `retaim-ai` CLI Reference

Binary invocation pattern:
```bash
cargo run --release -p retaim-ai [BACKEND_FLAGS] -- <train|eval|bot> [OPTIONS]
```

### Shared Architecture & Preset Flags (MUST match across `train`, `eval`, and `bot`!)

| Flag | Default | Description |
| --- | --- | --- |
| `--preset` | *(none)* | Hardware preset applied before individual flag overrides: `m4`, `m4-pro`, `l4`, `cpu` |
| `--d-model` | `128` | Transformer hidden dimension (`d_model`) |
| `--heads` | `4` | Attention heads (`d_model` must be divisible by `heads`) |
| `--layers` | `3` | Pre-LN Transformer encoder layers |

| Preset | `envs × T` | `minibatch` | Model (`d / h / L`) | Default Save Stem |
| --- | --- | --- | --- | --- |
| `m4` | `128 × 64` | `1024` | `128 / 4 / 3` | `checkpoints/m4_sota_v2` |
| `m4-pro` | `256 × 64` | `2048` | `192 / 6 / 4` | `checkpoints/m4_pro_sota_v2` |
| `l4` | `1024 × 128` | `4096` | `256 / 8 / 5` | `checkpoints/gcp_l4_sota_v2` |
| `cpu` | `32 × 32` | `256` | `64 / 4 / 2` | `checkpoints/cpu_smoke` |

> **IMPORTANT**: Checkpoints store weights only. Passing the same `--preset` (or matching `--d-model`, `--heads`, `--layers`) to `train`, `eval`, and `bot` guarantees shape compatibility. Pass the same path stem to `--save`, `--resume`, and `--checkpoint` (Burn handles `.mpk` automatically).

### Subcommand 1: `train` (Self-Play R-NaD + PPO + Weighted PFSP)

| Flag | Default | Description |
| --- | --- | --- |
| `--preset` | *(none)* | Hardware preset (`m4`, `m4-pro`, `l4`, `cpu`); any flag below overrides preset defaults |
| `--num-envs` | `64` | Parallel Rayon environments (`1/4` play against the win-rate-weighted PFSP pool) |
| `--rollout-steps` | `64` | Steps per env per update (`steps/update = num_envs * rollout_steps`) |
| `--updates` | `100` | Total training updates (`total_steps = num_envs * rollout_steps * updates`) |
| `--minibatch` | `512` | PPO/R-NaD minibatch size (sliced on-GPU via `select()`) |
| `--epochs` | `3` | Optimization epochs per rollout |
| `--lr` | `3e-4` | Peak AdamW learning rate (cosine-annealed to `0.1 * lr`) |
| `--seed` | `42` | Deterministic environment & RNG seed |
| `--rnad-eta` | `0.02` | DeepNash R-NaD masked KL penalty against GPU-resident $\pi_{\text{reg}}$ (`0.0` disables) |
| `--rnad-sync` | `25` | Sync $\pi_{\text{reg}} \leftarrow \pi_\theta$ every N updates |
| `--log-every` | `5` | Print `sps`, `roll=..ms`, `opt=..ms`, games, pool, LR, and loss every N updates (`0` disables) |
| `--eval-every` | `20` | Evaluate vs Random (32g) and `Search(d=2)` (16g) every N updates (`0` disables) |
| `--save-every` | `20` | Save checkpoint every N updates (`0` saves only at the end) |
| `--save` | `checkpoints/burn_latest` | Checkpoint output path stem (also writes `<stem>.meta.json` with `upstream_commit`, `gi_version`, deck pool & model dims) |
| `--resume` | *(none)* | Resume training weights from an existing checkpoint path stem |
| `--decks` | `v7.3` | Deck pool: `v7.3` (embedded `decks/meta.toml`, 16 current GI v7.3.0 decks), `classic` (8 classic Meta decks), or custom `.toml` path |
| `--mix-random` | `0.30` | Fraction `[0.0, 1.0]` of episodes using Synergy-Aware General Decks generated from all 149/149 zero-diff verified playable characters |
| `--precision` | `f16` *(Metal/WGPU)* / `bf16` *(CUDA)* / `f32` *(CPU)* | Rollout & frozen R-NaD inference dtype (`f16`, `bf16`, `f32`); optimizer weights always remain FP32 |

Built-in defaults in `PpoConfig` (`crates/retaim-ai/src/ppo.rs`): `lr = 3e-4` (cosine annealed to `0.1 * lr`), `gamma = 0.995`, `gae_lambda = 0.95`, `clip_coef = 0.2`, `ent_coef = 0.015`, `vf_coef = 0.5`, `belief_coef = 0.25`, `hp_shaping = 0.015`, `pfsp_pool_size = 8`, `pfsp_snapshot_every = 15`.

### Subcommand 2: `eval` (Arena & Belief-PUCT Benchmark)

| Flag | Default | Description |
| --- | --- | --- |
| `--checkpoint` | `checkpoints/burn_latest` | Checkpoint path stem to evaluate |
| `--decks` | `v7.3` | Deck pool to evaluate on (`v7.3`, `classic`, or custom `.toml` path) |
| `--games` | `32` | Number of games vs Random (and up to `min(games, 24)` vs `Search(d=2)`) |
| `--search-sims` | `0` | Simulations per determinized world for Belief-PUCT (`0` = policy argmax only) |
| `--search-worlds` | `8` | Lockstep determinized worlds `K` for Belief-PUCT (`total_sims = K * sims`) |

### Subcommand 3: `bot` (Live Server Match on `packages/server`)

| Flag | Default | Description |
| --- | --- | --- |
| `--server` | `http://127.0.0.1:3000` | Base URL of `genius-invokation/packages/server` (with or without `/api`) |
| `--room` | *(create new)* | Room ID to join; omit to create a new room and print its ID |
| `--name` | `RetaimBurnAI` | Guest display name |
| `--deck-code` | *(first deck in `--decks`)* | Official 68-character Genshin Impact TCG deck share code to play on the server |
| `--decks` | `v7.3` | Deck pool fallback when `--deck-code` is omitted (`v7.3`, `classic`, or custom `.toml`) |
| `--heuristic` | `false` | Use built-in zero-ML heuristic responder instead of `RetaimNet` |
| `--checkpoint` | *(random init)* | Trained checkpoint path stem |
| `--search-sims` | `0` | Enable live test-time Belief-PUCT lookahead on reconstructed shadow state (`> 0`) |
| `--search-worlds` | `8` | Determinized worlds for live Belief-PUCT |

---

## 4. Turnkey Playbooks (Copy-Paste Recipes)

### A. Quick CPU Smoke Test (< 20s)
```bash
cargo run --release -p retaim-ai -- train \
  --num-envs 16 --rollout-steps 32 --updates 10 \
  --minibatch 128 --epochs 2 --d-model 64 --heads 4 --layers 2 \
  --eval-every 10 --save checkpoints/smoke
```

### B. Apple M4 Mac — Native MSL Metal + Ping-Pong FP16 Pipeline (Primary Local Target)

M4-specific optimizations built into `retaim-ai` when built with `--no-default-features --features metal`:
- **Native Apple MSL + Persistent Autotune + Adaptive Sub-Slice Pool**: initializes Metal explicitly with `WgpuBackend::Metal`, `MemoryConfiguration::Adaptive`, `tasks_max(128)`, and `burn/persistence` (caches optimal M4 kernel tiles on disk across restarts).
- **Double-Buffered Async CPU↔GPU Ping-Pong Rollouts**: splits environments into two halves so M4's 10 CPU cores step & encode half B in Rayon while M4's 10 Metal GPU cores run Transformer inference on half A, overlapping CPU and GPU execution.
- **FP16 Rollout & Precomputed 3× Faster R-NaD**: casts `infer_net`, PFSP snapshots, and frozen `reg_net` to `DType::F16` (2× M4 `simdgroup_matrix` throughput + 2× unified memory bandwidth, keeping optimizer weights FP32); precomputes `all_reg_lp` once per update instead of once per PPO epoch; skips unused belief head during rollout (`forward_rollout`) and runs PFSP opponent sparsely only on `actor == 1`.
- **Apple AMX/SME Low-Latency Feature (`--features amx`)**: for `B=1` live server `bot` or small-batch Belief-PUCT where Metal command-buffer dispatch dominates.
- **ARMv9 NEON + P-Core Tuning**: prefix with `RUSTFLAGS="-C target-cpu=native"` (and test `RAYON_NUM_THREADS=4` vs `8` on M4 P-cores vs E-cores).

```bash
# 1. Verify native ARMv9 M4 engine speed first
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-bench -- 16000

# 2. Fast M4 iteration (~10–20 min, 16.4M steps; watch roll=..ms vs opt=..ms)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- train --preset m4

# 3. Resume & scale overnight on M4 (~4–8h, +82M steps)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- train --preset m4 \
  --updates 10000 --resume checkpoints/m4_sota_v2 --lr 1.5e-4 --save checkpoints/m4_strong

# 4. Evaluate both raw policy and Belief-PUCT (8 worlds x 16 sims = 128 sims)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- eval --preset m4 \
  --checkpoint checkpoints/m4_strong --games 32 --search-worlds 8 --search-sims 16
```

### C. GCP Spot L4 (`g2-standard-8` / `g2-standard-16`) — Production Scale (CUDA + Fusion)
```bash
# 2500 * 1024 * 128 = 327M steps (~1.5–3h on Spot L4, < $2)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features cuda -- train --preset l4
```

### D. Live Match Against `genius-invokation/packages/server`
1. Start the official server (`../genius-invokation/packages/server`, default port `3000`).
2. Launch a neural + Belief-PUCT bot creating a room (prints `Created room <ID>`):
   ```bash
   cargo run --release -p retaim-ai --no-default-features --features metal -- bot \
     --server http://127.0.0.1:3000 --name RetaimSotaV2 \
     --checkpoint checkpoints/m4_strong --d-model 128 --heads 4 --layers 3 \
     --search-worlds 8 --search-sims 16
   ```
3. Join from the web UI using `<ID>`, or join with a second bot (`--room <ID>` or `--heuristic`).

### E. Syncing Upstream `vendor/genius-invokation` Submodule (`UPSTREAM.toml`)
The upstream repository is pinned as a git submodule at `vendor/genius-invokation` (and mirrored in `UPSTREAM.toml` + generated headers). Whenever upstream updates:
```bash
# 1. Inspect upstream diff since the pinned submodule commit
git submodule update --init
OLD=$(grep '^commit = ' UPSTREAM.toml | cut -d'"' -f2)
git -C vendor/genius-invokation fetch origin main
git -C vendor/genius-invokation checkout origin/main
git -C vendor/genius-invokation log --oneline "$OLD"..HEAD -- proto packages/data/src packages/core/src

# 2. Sync proto definitions & regenerate FULL_REGISTRY from .gts
cp vendor/genius-invokation/proto/*.proto proto/
cargo run --release -p retaim-data-gen

# 3. Update UPSTREAM.toml to new HEAD, rebuild submodule TS packages (incl. transitive @gi-tcg/typings), and run all 13 integrated parity tests
pnpm --dir vendor/genius-invokation install --frozen-lockfile
pnpm --dir vendor/genius-invokation --filter @gi-tcg/core... --filter @gi-tcg/data... build
cargo test --workspace
cargo test --release -p retaim-diff -- --ignored --nocapture --test-threads=1
```

---

## 5. Verification, Lints, and Core Invariants

Run before every commit:
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
# Optional full TS-oracle parity suite (requires built vendor/genius-invokation submodule):
cargo test --release -p retaim-diff -- --ignored --nocapture
```

Critical invariants enforced across **all 6 crates** (**83 pure-Rust tests + 13 `--fail-on-diff` TS-oracle tests = 96 total**, 0 untested crates):
1. **`GameState` stays `Copy` and compact** (≤ 1 KB; currently 1,016 bytes including `HistoryEntry` ring & 0-byte-overhead `listen_mask`/`special_flags`).
2. **Zero dangling `DefIdx` & sorted tables**: all 5 tables in `FULL_REGISTRY` are strictly sorted by `official_id`; every character has ≥ 3 valid skills; all `EffectOp` indices are pre-resolved and bounds-checked.
3. **100.0% zero-diff TS oracle parity & exact `legal_action_bits` ↔ `legal_actions` parity** across all game phases (verified over 200 full games / >30k states and 0 legal / 0 state mismatches across all **13** `--fail-on-diff` suites covering 603/603 skills, 492/492 cards, 149/149 playable chars, 493/493 playable cards, classic meta, v7.3 `decks/meta.toml`, adversarial stress — both omni and `--real-dice` — and all **173/173** official v7.3.0 upstream Vitest edge cases), plus bit-exact `encode_observation` ↔ `encode_observation_f32_mask` equivalence even from dirty buffers.
4. **Zero hidden-info leak**: opponent's `ElementalTuning` discarded card ID is always masked to `0` in `encoder.rs` and `bridge.rs`; `determinize_for_observer` never leaks opponent hand order or own topdeck order.
5. **100% legal server RPC responses & panic-safe shadow reconstruction**: `rl_index_to_pb_response` and `choose_heuristic_response` handle empty/malformed RPCs safely, never reroll Omni or unowned dice, and never return `validity != VALID`; `reconstruct_shadow_game_state` populates exact `listen_mask` + `special_flags` via `recompute_player_masks` and recovers from defeated/missing `active_character_id`.
6. **Zero per-step heap allocations & edge-case resilience**: `step_range_into` produces bit-exact observations and rewards compared to `step_batch_into`; `RolloutScratch` reuses host buffers; `DeckPool` sanitizes non-finite weights; `PpoConfig` safely clamps `num_envs`/`rollout_steps`/`minibatch_size`; `WorldTree` guards empty edges and non-finite priors.
7. **Workspace lints**: `unused_imports = "deny"`, `clippy::correctness = "deny"`, `clippy::all + perf` treated as errors in CI, and AGPL-3.0-or-later SPDX header on every `.rs` file.
