# Retaim Invokation

High-performance **100% Rust** game engine and reinforcement learning stack for **Genius Invokation TCG** (七圣召唤), wire-compatible with [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) `packages/server`.

- **License**: **AGPL-3.0-or-later** ([LICENSE](./LICENSE))
- **Agent / Automation Guide**: see [AGENTS.md](./AGENTS.md) for a concise agent-first handbook covering all CLI flags, backend features, recipes, and invariants.

---

## Architecture (SOTA v2)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  crates/retaim-data-gen  (.gts parser -> static pre-resolved DefIdx tables)  │
└─────────────────────────────────────┬────────────────────────────────────────┘
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  crates/retaim-core   (1016B Copy GameState · SWAR u64 Dice · 100% TS Parity)│
│  · 2,023 official defs (157 chars / 612 skills / 640 cards / 112 / 502)      │
│  · 17+3 O(1) reactions · 8-step Action History ring · Info-Set Determinizer  │
│  · 40-token Entity + History + Cardsformer LUT Encoder · Alpha-Beta Search   │
└──────────────────────────┬─────────────────────────────┬─────────────────────┘
                           ▼                             ▼
┌────────────────────────────────────┐   ┌─────────────────────────────────────┐
│  crates/retaim-ai  (Burn 0.22)     │   │  crates/retaim-proto (prost + SSE)  │
│  · Masked-Pool History Transformer │◄─►│  · /api/rooms Guest HTTP + SSE      │
│  · Oracle Critic + Belief Head     │   │  · LiveHistoryTracker               │
│  · DeepNash R-NaD + PPO + PFSP     │   │  · Shadow GameState Reconstructor   │
│  · Batched Belief-PUCT (ISMCTS)    │   │  · Guaranteed-Legal 6-RPC Bridge    │
└────────────────────────────────────┘   └──────────────────┬──────────────────┘
                                                            ▼
                                           piovium/genius-invokation server
```

| Crate | Role |
| --- | --- |
| `crates/retaim-core` | Zero-alloc `Copy` `GameState` (1,016 bytes, incl. 8-step action history ring), SWAR `u64` dice, O(1) reactions & pre-resolved `DefIdx` tables (2,023 GI v7.3.0 defs), native 68-char Deck Share Code codec (`share_code`), versioned `decks/meta.toml` loader + Synergy-Aware General Deck Generator (all 149/149 verified zero-diff playable chars), 40-token Entity+History+Cardsformer LUT encoder, info-set determinization, Alpha-Beta search |
| `crates/retaim-data-gen` | GamingTS (`.gts`) + `share_id.json` → Rust static `FULL_REGISTRY` & `generated_share_ids.rs` transpiler |
| `crates/retaim-proto` | Compiled `proto/*.proto` (`prost` + vendored `protoc`), live `/api/rooms` HTTP/SSE/Base64-Protobuf client, `LiveHistoryTracker`, and shadow `GameState` reconstructor |
| `crates/retaim-ai` | Burn 0.22 + CubeCL History-Aware Entity Transformer, Asymmetric Oracle Critic + Belief Head, **DeepNash R-NaD + Clipped-Value PPO + Win-Rate-Weighted PFSP**, and **Lockstep Batched Multi-World Belief-PUCT (ISMCTS)** |
| `crates/retaim-bench` | Core engine & search throughput benchmark |
| `crates/retaim-diff` | Rust ↔ official TS (`@gi-tcg/core` + `@gi-tcg/data`) Micro-Oracle & Lockstep Differential Fuzzer (`tools/ts_oracle_worker.mjs`) |

---

## Verified Benchmarks & 100% Category Test Coverage

Measured on a **2-thread x86_64** CPU (`cargo run --release -p retaim-bench -- 8000`):

- `GameState` size: **1,016 bytes** (`Copy`, incl. 8-step action history ring, type-safe `PileCard`, & 0-byte-overhead `special_flags`)
- Core rollout (1 thread): **11,199 games/s** · **1.82M steps/s**
- Core rollout (2 threads, Rayon): **20,751 games/s** · **3.38M steps/s**
- Core + 40-token Entity/History/Semantic encoding (2 threads, `black_box`-verified): **13,675 games/s** · **2.23M steps/s** (11-module `engine/`, data-gen-baked `listen_mask`/`special_flags`, 8-byte `EffectOp`, fast-path/cold-outlined cost modifiers, compile-time `.rodata` Cardsformer LUT, partial-zero SIMD encoder & branchless `f32` mask conversion)
- Alpha-Beta `Search(d=2)` vs Random: **100.0% (40/40)** in **0.01s**

### Full-Workspace Test Matrix (**96 tests across all 6 crates · 0 untested crates**)

| Crate | Pure-Rust (`cargo test --workspace`) | Integrated TS Oracle (`--ignored`) | What It Covers |
| --- | :---: | :---: | --- |
| `retaim-core` | **58** (17 unit + 23 scenario + 18 rules/parity) | — | Zero-dep core, SWAR `u64` dice + invariants, `FixedVec`, exhaustive 104-action bijection, Alpha-Beta lethal search + move ordering, compile-time LUT + namespace bounds asserts, all 17+3 reactions, unified `legal_actions`≡`legal_action_mask` across 200 games, TigerStyle `debug_assert_invariants()` across 84 games, exhaustive registry & `EffectOp` invariant audit, `UPSTREAM.toml` ↔ submodule ↔ registry SHA pinning, 68-char share codes, `decks/meta.toml` + 149-char Synergy decks, zero hidden-info leak, determinization, 23 declarative `Battle` scenarios (incl. GI v7.3 Nahida Seed of Skandha/Albedo/Golden Troupe/Eula/Furina/Skirk/AgileSwitch/Stormzone/Citlali) |
| `retaim-proto` | **8** | — | Base64 Protobuf codec, all 6 RPC types (`rl_index_to_pb_response` & `choose_heuristic_response`), **bit-exact train-serve feature parity & RerollDice presets 0–13 parity**, timeout-free SSE client + notification observer, `LiveHistoryTracker`, shadow `GameState` reconstruction, mock HTTP+SSE match lifecycle & error handling |
| `retaim-ai` | **7** | — | Zero-alloc `RustBatchEnv` + legal-action enforcement, `RetaimNet` dynamic `vocab_size` clamp & FP16 rollout + `forward_value`, Burn autodiff backward + checkpoint roundtrip, all 4 hardware presets (`m4`/`m4-pro`/`l4`/`cpu`), `--precision`, `DeckPool` resolver, fast masked evaluator, flat-arena Belief-PUCT lethal search & NaN/terminal guards, on-policy PFSP learner masking + R-NaD+PPO smoke & resume |
| `retaim-data-gen` | **4** | — | UTF-8-safe `.gts` comment stripper & block extractor, cost/usage/hook/skill-filter/weapon-tag/default-branch/missing-id/nested-scope parsers, single-source-of-truth `listen_mask` + `special_flags` codegen |
| `retaim-bench` | **2** | — | Mask-based action sampler legality across full matches & deterministic rollout reproducibility |
| `retaim-diff` | **4** | **13** | TS/upstream proto enum/dice/aura/action wire converters + **13 `--fail-on-diff` Node.js TS oracle & upstream Vitest conformance suites** against pinned `vendor/genius-invokation` submodule |

### Differential Oracle Parity vs Official TS (`@gi-tcg/core` + `@gi-tcg/data` v7.3.0) — **13/13 Suites 100.0% Zero-Diff**

Run with `cargo test --release -p retaim-diff -- --ignored --nocapture` (and automatically in [.github/workflows/diff-parity.yml](./.github/workflows/diff-parity.yml); **every test enforces `--fail-on-diff`**):

- **Full-Catalog Skills (`micro-skills --scope all --fail-on-diff`)**: **603/603 exact (100.0%) · 157/157 perfect characters (100.0%)**
- **Full-Catalog Action Cards (`micro-cards --scope all --fail-on-diff`)**: **492/492 exact (100.0%)**
- **Classic Meta Lockstep Fuzz (`fuzz --mode meta --fail-on-diff`)**: **30/30 omni + 30/30 `--real-dice` (2,160/2,160 exact steps · 0 legal / 0 state diffs)**
- **Latest v7.3.0 Tournament Meta (`fuzz --decks decks/meta.toml --fail-on-diff`)**: **20/20 omni + 20/20 `--real-dice` (100.0% · 0 legal / 0 state diffs)** across all 16 embedded GI v7.3.0 decks
- **All-149 Character Certification (`certify-chars --fail-on-diff`)**: **25/25 omni + 25/25 `--real-dice` (149/149 playable chars · 2,000/2,000 exact steps · 0 legal / 0 state diffs)**
- **All-493 Action Card Certification (`certify-cards --fail-on-diff`)**: **31/31 omni + 31/31 `--real-dice` (493/493 playable cards packed · 0 legal / 0 state diffs)**
- **Adversarial Stress Fuzzer (`adversarial --fail-on-diff`)**: **18/18 omni + 18/18 `--real-dice` (9 targeted edge-case scenarios: multi-status stacks, reaction chains, Nahida Seed of Skandha chains, prepared skills, Nightsoul/Lunar/Bond of Life, forced switches, KO revives · 0 legal / 0 state diffs)**
- **Upstream Official Edge-Case Suite (`upstream-traces --fail-on-diff`)**: **173/173 (100.0%)** exact step-by-step parity across every official GI v7.3.0 Vitest edge-case test from `vendor/genius-invokation/packages/test/__tests__/` (captured via `tools/capture_upstream_tests.mjs` + `tools/capture_vitest.config.mjs`)
- **Upstream tracking**: pinned as git submodule at `vendor/genius-invokation` (matching [UPSTREAM.toml](./UPSTREAM.toml)).

---

## Prerequisites & Backend Selection

- **Rust**: 1.100+ (`edition = 2024`). No Python, no system `protoc` required (`protoc-bin-vendored` is bundled).
- **Burn 0.22 Backend Feature** (pass `--no-default-features --features <backend>` for GPU / AMX):
  - `flex` *(default)* — Pure-Rust SIMD CPU
  - `metal` — Apple Silicon (M1–M4 Mac) Metal GPU + CubeCL Fusion + persistent autotune disk cache (default FP16 rollout/R-NaD)
  - `amx` — Apple Silicon AMX/SME matrix coprocessor (`burn/flex,burn/apple-amx`) for ultra-low-latency `bot` & small-batch Belief-PUCT
  - `cuda` — NVIDIA GPU (GCP L4 / A100 / H100) CUDA + CubeCL Fusion + persistent autotune disk cache
  - `wgpu` — Cross-platform WebGPU / Vulkan + CubeCL Fusion + persistent autotune disk cache

---

## Quick Start & Training Playbooks

### 1. Benchmark Engine Locally
```bash
cargo run --release -p retaim-bench -- 16000
```

### 2. Apple Silicon (M4 Mac — Native MSL Metal + Ping-Pong FP16 Pipeline)

Built-in M4 optimizations (`--features metal`): native Apple MSL (`tasks_max(128)` + `MemoryConfiguration::Adaptive` + CubeCL autotune disk persistence), **Double-Buffered Async CPU↔GPU Ping-Pong Rollouts** overlapping M4's 10 CPU cores with 10 Metal GPU cores, **FP16 rollout & frozen R-NaD inference** (configurable via `--precision f16|bf16|f32`, optimizer weights kept FP32), **3× faster precomputed R-NaD**, `forward_rollout` (skipping unused belief head), sparse PFSP opponent execution, and GPU Gumbel-Max sampling (`[N, 3]` readback). For ultra-low-latency `B=1` live server play, use `--features amx`.

```bash
# One-command M4 training (128 envs x 64 steps, d=128 L=3, R-NaD + weighted PFSP)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- train --preset m4

# Resume training seamlessly from a saved checkpoint (or use --preset m4-pro for M4 Pro/Max)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- train --preset m4 \
  --updates 5000 --resume checkpoints/m4_sota_v2 --lr 1.5e-4 --save checkpoints/m4_strong

# Evaluate raw policy + Belief-PUCT (8 determinized worlds x 16 sims = 128 sims)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- eval --preset m4 \
  --checkpoint checkpoints/m4_strong --games 32 --search-worlds 8 --search-sims 16

# Play live on genius-invokation/packages/server with Belief-PUCT
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- bot --preset m4 \
  --server http://127.0.0.1:3000 --checkpoint checkpoints/m4_strong \
  --search-worlds 8 --search-sims 16
```

### 3. GCP Spot L4 (`g2-standard-8` / `g2-standard-16` — CUDA + CubeCL Fusion)
```bash
# 2500 * 1024 * 128 = 327M steps (~1.5–3 hours on Spot L4, < $2)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features cuda -- train --preset l4
```

### 4. CPU Smoke Test & Heuristic Server Bot
```bash
# Fast CPU smoke test (< 20s)
cargo run --release -p retaim-ai -- train --preset cpu --updates 10

# Zero-ML heuristic bot (omit --room to create a room; pass --room <ID> to join)
cargo run --release -p retaim-ai -- bot \
  --server http://127.0.0.1:3000 --heuristic --name RetaimHeuristic
```

---

## `retaim-ai` CLI Reference

> **Note**: Use the same `--preset` (or matching `--d-model`, `--heads`, `--layers`) across `train`, `eval`, and `bot`. Pass the same path stem to `--save`, `--resume`, and `--checkpoint` (Burn manages `.mpk` files automatically).

| Command | Key Flags (with defaults) |
| --- | --- |
| `train` | `--preset <m4\|m4-pro\|l4\|cpu>`, `--precision <f16\|bf16\|f32>` *(default: `f16` on Metal/CUDA, `f32` on CPU)*, `--decks <v7.3\|classic\|path.toml>` *(default: latest v7.3.0 `decks/meta.toml`)*, `--mix-random 0.30` *(Synergy-Aware general decks from all 149 verified chars)*, `--num-envs 64`, `--rollout-steps 64`, `--updates 100`, `--minibatch 512`, `--epochs 3`, `--lr 3e-4`, `--seed 42`, `--d-model 128`, `--heads 4`, `--layers 3`, `--rnad-eta 0.02`, `--rnad-sync 25`, `--log-every 5`, `--eval-every 20`, `--save-every 20`, `--save checkpoints/burn_latest` *(writes `.meta.json`)*, `--resume <path>` |
| `eval` | `--preset <m4\|m4-pro\|l4\|cpu>`, `--decks <v7.3\|classic\|path.toml>`, `--checkpoint checkpoints/burn_latest`, `--d-model 128`, `--heads 4`, `--layers 3`, `--games 32`, `--search-worlds 8`, `--search-sims 0` (`> 0` enables Belief-PUCT) |
| `bot` | `--preset <m4\|m4-pro\|l4\|cpu>`, `--deck-code <68-char-code>` *(any live Genshin TCG share code)*, `--decks <v7.3\|classic\|path.toml>`, `--server http://127.0.0.1:3000`, `--room <id>` *(optional)*, `--name RetaimBurnAI`, `--heuristic`, `--checkpoint <path>`, `--d-model 128`, `--heads 4`, `--layers 3`, `--search-worlds 8`, `--search-sims 0` |

---

## Development, Submodule Sync & Verification

```bash
# Clone with pinned upstream genius-invokation submodule
git clone --recursive https://github.com/piovium/retaim-invokation.git

# Format, lint & run all 83 pure-Rust workspace tests (no Node.js required)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Regenerate FULL_REGISTRY & generated_share_ids.rs from vendor/genius-invokation submodule
cargo run --release -p retaim-data-gen

# Run all 13 `--fail-on-diff` TS-oracle + upstream Vitest edge-case parity tests (requires built submodule)
pnpm --dir vendor/genius-invokation install --frozen-lockfile
pnpm --dir vendor/genius-invokation --filter @gi-tcg/core... --filter @gi-tcg/data... build
cargo test --release -p retaim-diff -- --ignored --nocapture --test-threads=1
```
