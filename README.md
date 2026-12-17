# Retaim Invokation

High-performance Rust engine and RL training stack for **Genius Invokation TCG**, built from the ground up for AI self-play and live compatibility with [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) `packages/server`.

Licensed under **AGPL-3.0-or-later** (see [LICENSE](./LICENSE)).

---

## Performance Highlights (Measured)

On a 2-thread x86_64 machine (`cargo run --release -p retaim-bench -- 8000`):

- **`size_of::<GameState>()`**: **920 bytes** (`#[derive(Clone, Copy)]`, zero heap allocation on hot path — branching is a ~50ns L1-cache `memcpy`)
- **Single-threaded rollout**: **26,147 games/s** | **4,505,174 steps/s**
- **Multi-threaded Rayon (2 threads)**: **42,473 games/s** | **7,305,937 steps/s**
- **With full Entity-Centric Transformer feature encoding + action masking (2 threads)**: **20,607 games/s** | **3,544,593 steps/s**
- **Built-in Alpha-Beta `Search(depth=2)` vs Random**: **40/40 (100.0% win rate)** in **0.01s**
- **Full GTS catalog coverage**: **2,004 definitions** auto-generated from 165 `.gts` files in `piovium/genius-invokation`

---

## Workspace Layout

| Path | Description |
| --- | --- |
| `crates/retaim-core` | Zero-alloc `Copy` game state, `u64` bitpacked dice pool, O(1) reaction table, `u64` event-mask short-circuiting, pull-based explicit state machine, Entity-Centric observation encoder, and Alpha-Beta tactical search |
| `crates/retaim-data-gen` | GamingTS (`.gts`) parser & codegen scanning `genius-invokation/packages/data/src` into sorted O(log N) Rust tables |
| `crates/retaim-proto` | Compiled `genius-invokation/proto/*.proto` (`prost` + vendored `protoc`) + HTTP/SSE/Base64-Protobuf `ServerBotClient` |
| `crates/retaim-py` | PyO3 + Rayon `BatchEnv` (GIL-released parallel stepping & feature encoding) + live server Protobuf bridge |
| `crates/retaim-bench` | Throughput benchmark + live heuristic server bot CLI |
| `python/` | Entity-Centric Transformer + Asymmetric Actor-Critic PPO + Auxiliary Opponent Belief Loss (`MPS` / `CUDA` / `CPU`) + live neural server bot |

---

## Quick Start on M4 Mac (Local Debugging)

```bash
git clone https://github.com/piovium/retaim-invokation.git
cd retaim-invokation

# 1. Verify Rust engine & run benchmark
cargo test --workspace
cargo run --release -p retaim-bench -- 8000

# 2. Setup Python env (uv) and build PyO3 extension for Apple Silicon
cd python
uv venv
source .venv/bin/activate
uv pip install -e .
maturin develop --release -m ../crates/retaim-py/Cargo.toml

# 3. Start local M4 MPS training & debugging
python -m retaim_ai.train_ppo --config configs/m4_debug.json
```

---

## Connecting Directly to Existing `genius-invokation` Server

Zero changes are required on `piovium/genius-invokation/packages/server`. Both the Rust heuristic bot and trained PyTorch AI connect as Guest players over HTTP + SSE + Base64 Protobuf:

```bash
# Option A: Pure Rust heuristic bot (creates a room; pass <room_id> to join existing room)
cargo run --release -p retaim-bench -- bot http://localhost:3000 [room_id]

# Option B: Trained PyTorch neural AI bot
cd python
python -m retaim_ai.server_bot \
  --server http://localhost:3000 \
  --checkpoint checkpoints/m4_debug/ckpt_latest.pt
```

---

## $300 GCP Training Budget Guide (Spot L4)

Because `retaim-core` saturates CPU sampling at millions of steps/s and `RetaimNet` (`d_model=256, n_layers=5`) is ~4M params, **GCP Spot `g2-standard-8` (1x NVIDIA L4 24GB + 8 vCPU)** or **`g2-standard-16` (1x L4 + 16 vCPU)** gives the best perf-per-dollar:

- **Estimated Spot cost**: ~$0.25–$0.35 / hr -> **$300 buys ~850–1,100 GPU-hours**
- **Phase 1 (Core Meta Pool, ~$10–$20)**: 30–50 hours on `configs/gcp_300usd.json` (~1B+ self-play steps)
- **Phase 2 (Expanded GTS Card Pool + PFSP League, ~$80–$120)**: Multi-seed training + opponent pool diversity + belief head tuning
- **Phase 3 (Distillation + Search-Guided Evaluation, ~$30–$50)**: Reserve remaining credit for large-scale Elo tournaments and hyperparameter sweeps

```bash
# On GCP Spot L4 VM (Ubuntu 22.04/24.04 + CUDA):
python -m retaim_ai.train_ppo \
  --config configs/gcp_300usd.json \
  --resume checkpoints/gcp_l4/ckpt_latest.pt \
  --gcs-bucket gs://YOUR_BUCKET/retaim-ckpts
```

---

## Syncing Card Data from `piovium/genius-invokation`

Whenever `genius-invokation` updates to a new Genshin version:

```bash
cargo run -p retaim-data-gen -- ../genius-invokation/packages/data/src
```
