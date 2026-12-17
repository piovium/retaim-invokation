# Retaim Invokation

High-performance **100% Rust** engine and reinforcement learning stack for **Genius Invokation TCG**, compatible with [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) `packages/server`.

License: **AGPL-3.0-or-later** ([LICENSE](./LICENSE)).

## Architecture

| Crate | Role |
| --- | --- |
| `crates/retaim-core` | Zero-alloc `Copy` `GameState` (968 bytes, incl. 8-step action history ring), SWAR `u64` dice, O(1) reactions & pre-resolved `DefIdx` tables, `u64` event-mask short-circuiting, 1,999-definition GTS registry (156 chars / 607 skills / 629 cards / 107 summons / 500 statuses), 8-archetype Meta Pool, 40-token Entity+History+Cardsformer LUT encoder, info-set determinization, Alpha-Beta search |
| `crates/retaim-data-gen` | GamingTS (`.gts`) → Rust static `FULL_REGISTRY` transpiler |
| `crates/retaim-proto` | Compiled `proto/*.proto` (`prost` + vendored `protoc`), live `/api/rooms` HTTP/SSE/Base64-Protobuf client, `LiveHistoryTracker`, and live shadow `GameState` reconstructor for test-time search |
| `crates/retaim-ai` | Burn 0.22 + CubeCL History-Aware Entity Transformer (masked entity/history pooling), Asymmetric Oracle Critic + Belief Head, **DeepNash R-NaD + Clipped-Value PPO + Win-Rate-Weighted PFSP**, and **Lockstep Batched Multi-World Belief-PUCT (ISMCTS)** |
| `crates/retaim-bench` | Core engine & search throughput benchmark |

## Benchmarks (2-Thread x86_64)

- `GameState` size: **968 bytes** (`Copy`, incl. 8-step action history ring)
- Core rollout (1 thread): **28,550 games/s** · **4.81M steps/s**
- Core rollout (2 threads, Rayon): **56,045 games/s** · **9.45M steps/s**
- Core + 40-token Entity/History/Semantic encoding (2 threads): **21,715 games/s** · **3.65M steps/s**
- Alpha-Beta `Search(d=2)` vs Random: **100.0% (40/40)** in **0.01s**

## Usage

### Apple Silicon (M4 Mac — Metal + CubeCL Fusion)
```bash
cargo run --release -p retaim-bench -- 16000

cargo run --release -p retaim-ai --no-default-features --features metal -- \
  train --num-envs 128 --rollout-steps 64 --updates 200 --d-model 128 --layers 3 \
  --rnad-eta 0.02 --rnad-sync 25 --save checkpoints/m4_burn

cargo run --release -p retaim-ai --no-default-features --features metal -- \
  eval --checkpoint checkpoints/m4_burn --games 64 --search-worlds 8 --search-sims 16

cargo run --release -p retaim-ai --no-default-features --features metal -- \
  bot --server http://localhost:3000 --checkpoint checkpoints/m4_burn \
  --search-worlds 8 --search-sims 16
```

### GCP Spot L4 (CUDA + CubeCL Fusion)
```bash
cargo run --release -p retaim-ai --no-default-features --features cuda -- \
  train --num-envs 1024 --rollout-steps 128 --updates 10000 \
  --minibatch 4096 --d-model 256 --heads 8 --layers 5 \
  --save checkpoints/gcp_l4_burn
```

### CPU (`flex`) & Heuristic Server Bot
```bash
cargo run --release -p retaim-ai -- \
  train --num-envs 32 --rollout-steps 64 --updates 50 --d-model 64 --layers 2

cargo run --release -p retaim-ai -- bot --server http://localhost:3000 --heuristic
```

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p retaim-data-gen -- ../genius-invokation/packages/data/src
```
