# Retaim `v11` Reproducible Benchmark Suite

This document specifies the 8 standardized, reproducible benchmark tracks spanning **Genius Invokation TCG** (`piovium/retaim-invokation`) and **cross-game universal SDK validation** (`piovium/retaim-sdk`). Use [`scripts/bench_v11_suite.sh`](../scripts/bench_v11_suite.sh) (`--dry-run` by default-safe mode or `--track <name>`) to execute any track deterministically.

## Track Matrix

| # | Track ID | Repo / Engine | Turn Mode & Info Structure | Default Budget | Primary Metrics | Hardware Tier |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | `gi-meta` | GI (`retaim-ai`) | 2P alternating, 8-dice, hidden deck/hand | `256g` paired (`raw`; optional `16w×64s`) | `paired_elo_ci_95`, Brier, 10-bin ECE | M4 Metal / CUDA |
| 2 | `gi-live-meta` | GI (`retaim-ai`) | 2P alternating, 8-dice, live meta pool | `256g` paired (`raw`; optional `16w×64s`) | `paired_elo_ci_95`, Brier, ECE, S0/S1 split | M4 Metal / CUDA |
| 3 | `gi-cold-96` | GI (`retaim-ai`) | 2P alternating, 8-dice, unseen OOD trios | `256g` paired (`raw`) | `paired_elo_ci_95`, Brier, ECE | M4 Metal / CUDA |
| 4 | `gi-live-6d` | GI (`train/` CUDA) | 2P alternating, **6-dice OOD rule shift** | `64` pairs/pt (`0, 4×2, 8×4, 16×8`) | Self-recovery ΔElo, WLS slope, ECE | CUDA GPU |
| 5 | `gi-dual-arena` | GI (`ts/` + `retaim-ai`) | Official `@gi-tcg/core` cross-version wire (fixed `128g`, requires prebuilt `target/release/retaim-ai`) | `128g` paired mirror | `paired_elo_ci_95`, `drift_count == 0` | CPU / M4 Metal |
| 6 | `gi-replays` | GI (`retaim-ai`) | Human replay calibration & top-k accuracy | `200` latest games (`--min-round 1`) | Brier/BSS, log-loss, ECE, top-1/top-3, `r1_2_behind` | CPU / M4 Metal |
| 7 | `sdk-poke-liars` | `retaim-sdk` | 2P Simultaneous (`poke-engine`) + Alternating (`liars-dice`) | Smoke tests (paired `256g–512g` via `python -m retaim_sdk_train.eval_slice3`) | `exact_nash_conv`, `0` blind leaks, ΔElo vs 1-ply & `blind_mcts` | CPU (smoke) / CUDA (eval) |
| 8 | `sdk-sts` | `retaim-sdk` | 1P Stochastic POMDP (`sts_lightspeed` C++17 FFI) | `100` blind views + `24g` Act-1 | `0` draw-pile leaks, `SmSoIsmcts` vs random Δscore | CPU (`< 5s`) |

## Quick Usage

```bash
# Inspect exact commands for every track without running them
bash scripts/bench_v11_suite.sh --dry-run

# Run CPU-only zero-cost tracks (gi-replays or sdk-sts) — pass --execute to run
bash scripts/bench_v11_suite.sh --execute --track sdk-sts --sdk-dir ../retaim-sdk

# Metal GPU (ONLY when live KOTH is stopped — script enforces launchctl check on Darwin)
bash scripts/bench_v11_suite.sh --execute --track gi-meta --ckpt-a checkpoints/a.safetensors --ckpt-b checkpoints/b.safetensors --backend metal --native-metal --precision f16
```

## Fairness & Reproducibility Guardrails

1. **Paired seat-mirroring** with fixed `--seed 42` for every head-to-head track; always report `paired_score_ci_95` and `paired_elo_ci_95` (never un-mirrored win rates).
2. **Hard-frozen pools**: `decks/meta.toml` and `decks/cold_96.toml` remain immutable until the next major upstream rules release (`GI v7.4.0+`).
3. **Zero hidden-information leakage**: tracks 7 and 8 run `assert_blind_invariance` before reporting any Elo or win-rate number.
4. **Live KOTH isolation**: never pass `--native-metal` or run Metal GPU tests on the host serving live KOTH.
5. **Privacy hygiene**: `eval-replays` outputs and published benchmark JSONs must remain PII-stripped (zero player handles, UIDs, room IDs, or local absolute paths).
