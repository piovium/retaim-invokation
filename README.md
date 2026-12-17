# Retaim Invokation

Ultra-high-performance **100% Rust** engine and reinforcement learning stack for **Genius Invokation TCG**, built from the ground up for maximum AI self-play throughput and live compatibility with [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) `packages/server`.

Licensed under **AGPL-3.0-or-later** (see [LICENSE](./LICENSE)).

---

## Verified Highlights

- **Compact Zero-Alloc `GameState`**: **920 bytes** (`#[derive(Clone, Copy)]`), ~50ns L1-cache state cloning, `u64` bitpacked dice pool, O(1) reaction table, `u64` event-subscription bitmask short-circuiting.
- **Full Official GTS Coverage**: `retaim-data-gen` transpiles 165 `.gts` files from `piovium/genius-invokation` into a sorted static `FULL_REGISTRY` covering **156 characters, 607 skills (539 executable), 628 action cards (events, supports, weapons, artifacts, talents), 107 summons, and 500 statuses**.
- **Measured Throughput (2-thread x86_64)**:
  - Rust core (1 thread): **26,147 games/s** | **4,505,174 steps/s**
  - Rust core (Rayon 2 threads): **42,473 games/s** | **7,305,937 steps/s**
  - Rust core + full Entity-Centric Transformer encoding (2 threads): **20,607 games/s** | **3,544,593 steps/s**
  - Python via PyO3 `BatchEnv(128)`: **2,473,896 steps/s**
  - Built-in Alpha-Beta `Search(depth=2)` vs Random: **100.0% win rate (40/40)** in **0.01s**
- **Verified Live Server Integration**: Tested end-to-end against live `genius-invokation/packages/server` (`/api/rooms` HTTP + SSE + Base64 Protobuf) — bots create/join rooms, pass official deck validation, and play complete matches to `GameEnd` with zero server modifications.
- **Pure-Rust GPU AI (`crates/retaim-ai`, Burn 0.22 + CubeCL)**: Zero-Python single-binary Entity-Centric Transformer + Asymmetric Actor-Critic + Auxiliary Belief Head + PFSP Self-Play PPO supporting:
  - `flex` (default): Burn Flex pure-Rust SIMD CPU backend
  - `--features metal`: Apple Silicon **M4 Mac native Metal GPU + CubeCL kernel fusion**
  - `--features cuda`: GCP **NVIDIA L4 / A100 CUDA + CubeCL kernel fusion**

---

## Workspace Layout

| Crate / Dir | Purpose |
| --- | --- |
| `crates/retaim-core` | Zero-alloc `Copy` engine, full 156-char / 2,004-def static registry, 8-archetype Meta Deck Pool, Entity-Centric feature encoder, Alpha-Beta search |
| `crates/retaim-data-gen` | GamingTS (`.gts`) -> Rust executable registry & catalog transpiler |
| `crates/retaim-proto` | Compiled `genius-invokation/proto/*.proto` (`prost` + vendored `protoc`) + live `/api/rooms` HTTP/SSE bot client |
| `crates/retaim-ai` | **Pure-Rust Burn 0.22 + CubeCL** trainer, arena evaluator, and live neural server bot (single binary, zero Python) |
| `crates/retaim-py` | Optional PyO3 + Rayon `BatchEnv` for Python workflows (`uv`) |
| `crates/retaim-bench` | Throughput benchmark & fast Rust heuristic server bot CLI |
| `python/` | Optional PyTorch (`MPS` / `CUDA`) Asymmetric PPO + PFSP trainer & server bot managed by `uv` |

---

## Pure-Rust AI Quick Start (Recommended — Maximum Performance)

### On Apple Silicon (M4 Mac — Native Metal GPU)
```bash
git clone https://github.com/piovium/retaim-invokation.git
cd retaim-invokation

# 1. Benchmark engine throughput on M4
cargo run --release -p retaim-bench -- 16000

# 2. Train pure-Rust Burn Entity Transformer on M4 Metal GPU (zero Python!)
cargo run --release -p retaim-ai --no-default-features --features metal -- \
  train --num-envs 128 --rollout-steps 64 --updates 200 --d-model 128 --layers 3 \
  --save checkpoints/m4_burn

# 3. Evaluate trained checkpoint vs Random & Rust Alpha-Beta Search
cargo run --release -p retaim-ai --no-default-features --features metal -- \
  eval --checkpoint checkpoints/m4_burn --games 64

# 4. Connect live neural bot directly to genius-invokation server
cargo run --release -p retaim-ai --no-default-features --features metal -- \
  bot --server http://localhost:3000 --checkpoint checkpoints/m4_burn
```

### On GCP Spot L4 ($300 Budget — Native CUDA + CubeCL Fusion)
Recommended VM: **Spot `g2-standard-8` or `g2-standard-16`** (1× NVIDIA L4 24GB, ~$0.25–$0.35/hr → **~850–1,100 GPU-hours** for $300):

```bash
cargo run --release -p retaim-ai --no-default-features --features cuda -- \
  train --num-envs 1024 --rollout-steps 128 --updates 10000 \
  --minibatch 4096 --d-model 256 --heads 8 --layers 5 \
  --save checkpoints/gcp_l4_burn
```

### Pure-Rust CPU Fallback (No GPU Required)
```bash
cargo run --release -p retaim-ai -- \
  train --num-envs 32 --rollout-steps 64 --updates 50 --d-model 64 --layers 2
```

---

## Optional Python (`uv`) Workflow

```bash
cd python
uv sync
uv run retaim-train --config configs/m4_debug.json
uv run retaim-eval --checkpoint checkpoints/m4_debug/ckpt_latest.pt
uv run retaim-bot --server http://localhost:3000 --checkpoint checkpoints/m4_debug/ckpt_latest.pt
```

---

## Modern Rust Tooling & Quality Checks

Configured with `rustfmt.toml`, `deny.toml` (AGPL-3.0 license + RustSec advisory checks), and `.github/workflows/ci.yml`:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check          # optional: cargo install cargo-deny
cargo nextest run         # optional: cargo install cargo-nextest
```

---

## Syncing New Genshin Card Versions from `piovium/genius-invokation`

```bash
cargo run -p retaim-data-gen -- ../genius-invokation/packages/data/src
```
