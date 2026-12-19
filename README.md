# Retaim Invokation

High-performance **Rust + AOT-Compiled GTS** game engine and reinforcement learning stack for **Genius Invokation TCG** (七圣召唤), wire-compatible with [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) `packages/server` and verified to **100.000% zero-diff parity** against official GI v7.3.0 (`@gi-tcg/core` + `@gi-tcg/data`) with **zero ignored fields** and **zero per-card special-case hacks**.

- **License**: **AGPL-3.0-or-later** ([LICENSE](./LICENSE))
- **Agent / Automation Guide**: see [AGENTS.md](./AGENTS.md) for the complete operational handbook covering CLI flags, backends, `xtask` sync/verify workflows, and invariants.

---

## Architecture (v2 GTS-Compiled Micro-Kernel + SOTA v3.5 RL)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  ts/src/compiler/{export_gts_ir,emit_registry,emit_hooks}.ts                 │
│  Real-AST GamingTS (.gts) -> Rust AOT compiler (0 regex hacks, 0 hand rules) │
│  157 chars · 1,220 entities · 3,520 skills · 12 extensions · 391 $ queries   │
└─────────────────────────────────────┬────────────────────────────────────────┘
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  crates/retaim-core (v2 EventBatch Micro-Kernel · Zero-Alloc Copy GameV2)    │
│  · Exact stackless DFS ContStack + EventBatch (0 async, 0 per-card hacks)    │
│  · SWAR u64 Dice · O(N) single-pass entity queries · u128 110-action bitmask │
│  · L1d-resident 27 KiB LUT 64-token Entity Encoder · Alpha-Beta Search       │
└──────────────────────────┬─────────────────────────────┬─────────────────────┘
                           ▼                             ▼
┌────────────────────────────────────┐   ┌─────────────────────────────────────┐
│  crates/retaim-ai  (Burn 0.22)     │   │  crates/retaim-proto (prost + SSE)  │
│  · RetaimNetV3_5 (PerceiverIO +    │◄─►│  · /api/rooms Guest HTTP + SSE      │
│    QK-Norm + Dual-Bank Card Ptr +  │   │  · Single-Encoder Shadow GameV2     │
│    Decoupled V_pub + Oracle Critic)│   │  · LiveHistoryTracker               │
│  · R-NaD + PPO + Stratified PFSP   │   │  · Guaranteed-Legal 6-RPC Bridge    │
│  · Gumbel Halving + SO-ISMCTS      │   │  · Layer 4 Live Protobuf Wire E2E   │
└────────────────────────────────────┘   └──────────────────┬──────────────────┘
                                                            ▼
                                           piovium/genius-invokation server
```

| Crate / Dir | Role |
| --- | --- |
| `ts/src/compiler/` | Real-AST GamingTS (`.gts`) → Rust AOT compiler (`export_gts_ir.ts` → `emit_registry.ts` + `emit_hooks.ts`) emitting `crates/retaim-core/src/v2/generated/` (static tables, 391 compiled `$` queries, 807 filters, 2,266 sharded hooks) directly from the pinned `vendor/genius-invokation` submodule |
| `crates/retaim-core` | Pure-Rust `v2` EventBatch micro-kernel (`Copy` `GameV2` / `GameStateV2`, zero heap allocations in RL step/legal loops, `clone_into` active-prefix search cloning), `REGISTRY_V2` (157 chars / 1,220 entities / 3,520 skills / 12 extensions), native 68-char share-code codec (`share_code`), verified TOML deck pools (`decks/meta.toml` + `decks/classic.toml`) + Synergy-Aware General Deck Generator, L1d-resident 64-token / 110-action encoder (`VOCAB_SIZE = 5400`, dedicated Technique slot `109`), Alpha-Beta search |
| `crates/retaim-proto` | Compiled `proto/*.proto` (`prost` + vendored `protoc`), HTTP/SSE/Base64-Protobuf live server client, `LiveHistoryTracker`, single-encoder shadow `GameV2` reconstructor (0.0 ULP train-serve parity), and `proto_stdio_bot` for Layer 4 E2E |
| `crates/retaim-ai` | Burn 0.22 + CubeCL **SOTA v3.5 `RetaimNet`** (PerceiverIO Cross-Encode/Decode + QK-Norm + SwiGLU + Dual-Bank Bilinear Card × Target Entity Pointer + Decoupled `V_pub` + Asymmetric Oracle Critic + 64-dim Belief Head), **GPU-Resident R-NaD + PPO + Stratified PFSP** (`anchors` + `recent` + Algorithm-R `reservoir`), and **Gumbel Sequential Halving + Belief-Sampled SO-ISMCTS** |
| `crates/retaim-bench` | Core engine rollout (1T / Rayon, raw / encoded) & `Search(d=2)` throughput benchmark |
| `crates/retaim-diff` | 3-Layer Zero-Diff Parity Harness against live `@gi-tcg/core` + `@gi-tcg/data` (`v2-upstream` 188 Vitest trace replayer & `v2-fuzz` zero-sync live oracle fuzzer) |
| `crates/xtask` | Automated repo workflow (`cargo xtask verify`, `check-upstream`, `check-decks`, `sync`) |
| `ts/` | TypeScript compiler, canonical snapshot serializer, strict TS oracle worker, Vitest trace capture, and Layer 4 Live Protobuf Wire E2E runner (`ts/src/e2e_proto/run_e2e.ts`) |

---

## Verified 4-Layer 100.000% Upstream Parity (GI v7.3.0)

Pinned to `vendor/genius-invokation` (`UPSTREAM.toml`, GI v7.3.0, commit `b21dfa2978c1ee0d706b3ae8d3afbcd7aef33ec1`):

1. **Layer 1 — Pure-Rust Workspace & Invariant Suite (`cargo xtask verify`)**:
   - `cargo fmt --all -- --check` + `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings)
   - **43/43 workspace tests** across all 6 crates (`retaim-core`, `retaim-proto`, `retaim-ai`, `retaim-bench`, `retaim-diff`, `xtask`), including all 149 playable character rollouts, all 17 classic + 3 Lunar reactions, 110-action bijection, dual-bank opponent-target pointer routing, 4-skill + Technique separation (Ganyu), and train-serve feature parity
   - `check-upstream` (7 `.proto` files byte-identical + submodule SHA match) & `check-decks` (24/24 TOML decks verified against `REGISTRY_V2`)
2. **Layer 2 — Official Upstream Vitest Trace Parity (`v2-upstream --fail-on-diff`)**:
   - **`188/188 PASSED (0 failed)`** across every official GI v7.3.0 Vitest test case in `vendor/genius-invokation/packages/test/__tests__/` with **ZERO ignored fields**
3. **Layer 3 — Strict Zero-Sync Live `@gi-tcg/core` Oracle Fuzzing (`v2-fuzz --fail-on-diff`)**:
   - **`100/100 PASSED (0 failed, 14,623 steps verified)`** in `--real-dice` mode (**ZERO ignored fields**)
   - **`50/50 PASSED (0 failed, 6,730 steps verified)`** in `--always-omni` mode (**ZERO ignored fields**)
4. **Layer 4 — Live `@gi-tcg/core` Protobuf Wire E2E (`ts/src/e2e_proto/run_e2e.ts`)**:
   - **`12/12 games PASSED`** across all **24/24 unique v7.3.0 meta & classic decks** over real Protobuf `Notification` / `RpcRequest` / `RpcResponse` wire frames (**1,682 live RPCs · 96,977 notifications · `0 GiTcgIoError`**)

---

## Verified Benchmarks

Measured on a **2-vCPU x86_64** Linux machine (3-run median, `cargo run --release -p retaim-bench -- 400`, full zero-diff GI v7.3.0 v2 micro-kernel with all 157 chars / 1,220 entities / 3,520 skills / 12 extensions):

- Struct footprint: `GameStateV2 = 12,312 B`, `GameV2 = 34,496 B` (`Copy`, zero heap allocations in RL step/legal hot path; `clone_into` copies ~12 KiB active state on search branches), L1d encoder LUTs = **27.2 KiB** (compile-time guarded ≤ 28 KiB)
- Core rollout (1 thread, raw): **663 games/s · 103,309 steps/s** (peak **694 games/s · 108,145 steps/s**)
- Core rollout (2 threads Rayon, raw): **1,037 games/s · 165,242 steps/s** (peak **1,233 games/s · 196,529 steps/s**)
- Core + 64-token Entity/Equipment/History encoding (2 threads Rayon): **1,087 games/s · 173,301 steps/s** (peak **1,154 games/s · 183,993 steps/s**)
- Alpha-Beta `Search(d=2)` vs Random: **95.0% (19/20)** in **0.27s**

---

## Prerequisites & Backend Selection

- **Toolchain (`mise`)**: All required tools are pinned in [mise.toml](./mise.toml) (`rust 1.100.1` with `rustfmt` & `clippy`, `node 26.12.1`, `pnpm 12.13.0`). Run `mise install` once to provision everything automatically. No Python and no system `protoc` are required (`protoc-bin-vendored` is bundled).
- **Burn 0.22 Backend Feature** (pass `--no-default-features --features <backend>` for GPU / AMX):
  - `flex` *(default)* — Pure-Rust SIMD CPU
  - `metal` — Apple Silicon (M1–M4 Mac) Metal GPU + CubeCL Fusion + persistent autotune disk cache (default FP16 rollout/R-NaD)
  - `amx` — Apple Silicon AMX/SME matrix coprocessor (`burn/flex,burn/apple-amx`) for ultra-low-latency `bot` & small-batch SO-ISMCTS
  - `cuda` — NVIDIA GPU (GCP L4 / A100 / H100) CUDA + CubeCL Fusion + persistent autotune disk cache
  - `wgpu` — Cross-platform WebGPU / Vulkan + CubeCL Fusion + persistent autotune disk cache

---

## Quick Start & Training Playbooks

### 1. Benchmark Engine Locally
```bash
cargo run --release -p retaim-bench -- 400
```

### 2. Apple Silicon (M4 Mac — Native MSL Metal + Ping-Pong FP16 Pipeline)
```bash
# One-command M4 training (128 envs x 64 steps, d=128 L=3, R-NaD + Stratified PFSP)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- train --preset m4

# Resume training seamlessly from a saved checkpoint (or --preset m4-pro for M4 Pro/Max)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- train --preset m4 \
  --updates 5000 --resume checkpoints/m4_sota_v2 --lr 1.5e-4 --save checkpoints/m4_strong

# Evaluate raw policy + Gumbel SO-ISMCTS (8 determinized worlds x 16 sims = 128 sims)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- eval --preset m4 \
  --checkpoint checkpoints/m4_strong --games 32 --search-worlds 8 --search-sims 16

# Play live on genius-invokation/packages/server with Gumbel SO-ISMCTS
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- bot --preset m4 \
  --server http://127.0.0.1:3000 --checkpoint checkpoints/m4_strong \
  --search-worlds 8 --search-sims 16
```

### 3. GCP Spot L4 (`g2-standard-8` / `g2-standard-16` — CUDA + CubeCL Fusion)
```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features cuda -- train --preset l4
```

### 4. CPU Smoke Test & Heuristic Server Bot
```bash
# Fast CPU smoke test
cargo run --release -p retaim-ai -- train --preset cpu --updates 10

# Zero-ML heuristic bot (omit --room to create a room; pass --room <ID> to join)
cargo run --release -p retaim-ai -- bot \
  --server http://127.0.0.1:3000 --heuristic --name RetaimHeuristic
```

---

## Development, Submodule Sync & Verification

```bash
# Clone with pinned upstream genius-invokation submodule & install pinned toolchain
git clone --recursive https://github.com/piovium/retaim-invokation.git
mise install

# Run all pure-Rust checks (fmt, clippy -D warnings, 43 tests, UPSTREAM.toml & 24 decks)
mise run verify   # or: cargo xtask verify

# Typecheck TypeScript compiler/oracle/E2E harness
mise run typecheck

# Sync to a newer vendor/genius-invokation commit (copies protos, regenerates v2 tables, checks decks)
mise run sync

# Run full 4-layer TS oracle parity + Layer 4 Protobuf Wire E2E (requires built submodule)
pnpm --dir vendor/genius-invokation install --frozen-lockfile
pnpm --dir vendor/genius-invokation --filter @gi-tcg/core... --filter @gi-tcg/data... build
mise run parity
mise run e2e
```

---

## Acknowledgements

Retaim Invokation would not be possible without the help, work, and feedback of the Genius Invokation TCG community:

- **Core Simulator (`piovium/genius-invokation`)**: Special thanks to **谷雨同学** ([@guyutongxue](https://github.com/guyutongxue)) and **橘远是真的** ([@CherryC9H13N](https://github.com/CherryC9H13N)) of Piovium for building the TypeScript Genius Invokation TCG simulator [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) that powers our AOT `.gts` compilation, 4-layer parity verification, and live server protocol.
- **RL Architecture & Training Advice**: Thanks to **Can Chang** ([@cititude](https://github.com/cititude)) for insightful RL architecture review and suggestions (including 1vN focus-deck training, entity-slot truncation analysis, and unified character-entity ordering).
- **Curated Deck Pools**:
  - **严傀** ([Bilibili](https://space.bilibili.com/287866398)) for curating top GI v7.3 competitive meta decks (莉邪, 月绽放, 卡维, 冰草, 冻结).
  - **就是艺术派大星** ([米游社](https://www.miyoushe.com/ys/accountCenter/postList?id=359009211)) for sharing his multi-version pre-built deck collection and strategy guides (v5.2–v7.3).
- **Live Playtesting & Feedback**: Thanks to **飞翔的蒲公英** ([@nana-nahida](https://github.com/nana-nahida)), **橘远是真的** ([@CherryC9H13N](https://github.com/CherryC9H13N)), **严傀**, **就是艺术派大星**, and all fellow community players who battled the AI live and provided invaluable replays and feedback.
- **Project Name**: Thanks to **taim** ([@Taimevraiment](https://github.com/Taimevraiment)) for inspiring the name "Retaim".
