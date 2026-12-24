# AGENTS.md — Retaim Invokation Agent Handbook

This file is the authoritative operational guide for AI agents (and engineers) training, evaluating, debugging, syncing, or extending **Retaim Invokation**.

## 1. Repository Overview

- **Stack**: Pure Rust (`edition = 2024`, Rust `1.100.1`) runtime, inference & RL engine, TypeScript AOT compiler & TS-oracle verification harness (`ts/`, Node `26.15.1`, pnpm `12.30.1`) pinned in [mise.toml](./mise.toml), plus an **isolated optional PyTorch 2.9+ Blackwell trainer** (`train/` + `crates/retaim-py/`, with `python 3.12` + `uv 0.11` pinned in [train/mise.toml](./train/mise.toml), excluded from root Cargo workspace so core CI and 6-target releases stay 100% pure Rust / zero Python).
- **RL & Deep Learning**:
  - **Training (Blackwell `sm_120` / Cloud)**: `train/` (**PyTorch 2.9+ `cu128` + `torch.compile` + CUDA Graphs + SDPA/`FlexAttention` + `SlicedMuon` + optional `torchao` FP8**) backed by zero-copy GIL-free `PyO3` (`crates/retaim-py` → `crates/retaim-env`), exporting FP32 `.safetensors` with fail-closed `__metadata__`.
  - **Serving & Parity**: **Burn 0.22.1** + **CubeCL** (`flex` CPU / `metal` Apple Silicon / `amx` Apple AMX / `cuda` NVIDIA / `wgpu`) — pure inference/search/eval/arena/koth/verify-parity engine (no `burn/autodiff`, no `burn/optim`, no `retaim-ai train`), loading PyTorch `.safetensors` directly via `burn::store::SafetensorsStore` + `PyTorchToBurnAdapter` (gated by `retaim-ai verify-parity`, `< 1e-4`).
- **License**: **AGPL-3.0-or-later**. Every `.rs`, `.ts`, and `.py` file MUST start with the SPDX header (`//` or `#`).
- **Server Compatibility**: Connects directly as a Guest client to [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) `packages/server` (`/api/rooms`, SSE, Base64 Protobuf) with **zero server modifications**. Never modify tracked files in `vendor/genius-invokation` or a sibling `genius-invokation` checkout.

### Workspace Layout

| Crate / Dir | Responsibility | Key Entry Points |
| --- | --- | --- |
| `ts/src/compiler/` | Real-AST GamingTS (`.gts`) → Rust AOT compiler (`export_gts_ir.ts` → `emit_registry.ts` + `emit_hooks.ts` + `analyze_semantics.ts`) generating `crates/retaim-core/src/v2/generated/` (157 chars, 1,220 entities, 3,520 skills, 12 extensions, 391 `$` queries, 807 filters, 2,266 sharded hooks, `static_sem.bin`, `gts_bus.bin`) | `ts/src/compiler/export_gts_ir.ts`, `ts/src/compiler/emit_registry.ts`, `ts/src/compiler/emit_hooks.ts`, `ts/src/compiler/analyze_semantics.ts`, `ts/src/compiler/generated_schema.ts` |
| `crates/retaim-build-info` | Pure-Rust non-const build provenance crate (`git_sha`, `build_utc`) | `src/lib.rs`, `build.rs` |
| `crates/retaim-core` | Pure-Rust `v2` EventBatch micro-kernel (`GameV2`, `GameStateV2`, `ContStack`, `EventBatchV2`, zero per-card `official_id ==` hacks, O(N) `for_each_live_entity_info`, zero-alloc `legal_actions_into` & `clone_into`), AOT `generated_hand_cards_by_{skill,caller}` + `gts_bus.rs` + `generated_schema.rs`, 122-action 5-bank bijection (`IDX_DECLARE_END = 67`, `IDX_TECHNIQUE = 121`, `MAX_LEGAL_ACTIONS = 80`), L1d-resident LUT (≤ 21 KiB) 96-token Core-32+Context-64 encoder (`ACTOR_OBS_DIM = 2436`, `GLOBAL_FEAT_DIM = 132`, `CORE_TOKENS = 32`, `CONTEXT_TOKENS = 64`, `CHAR_EQUIP_SLOTS = 24`, `DENSE_VOCAB_SIZE = 5400`, GPU-only append-only `VOCAB_SIZE = 8192` + `STATIC_SEM [8192, 64]`), 32 universal functional threat buckets (`threat_bucket_for_def`), 68-char share-code codec, 8 TOML deck pools (`decks/{meta,classic,community,focus_linnea,live_meta,universal,universal_v6,v6_curriculum}.toml`, 23,692 decks) + Synergy-Aware Deck Generator, Alpha-Beta search | `src/v2/`, `src/action.rs`, `src/encoder.rs`, `src/deck_pool.rs`, `src/share_code.rs`, `src/search.rs`, `tests/v2_core_integration.rs` |
| `crates/retaim-proto` | Compiled `proto/*.proto` (`prost` + vendored `protoc`), HTTP+SSE `ServerBotClient` (bounded retries, hardened SSE backoff, `run_match_full_stoppable`), `DeleteRoomOutcome` + `RoomCleanupHandle`, `fetch_game_log`, `dice_opt.rs`, two-pass `EventFrame`-stack `ShadowSession` delta `GameV2` reconstructor (`src/session.rs`, `opp_known_hand_slots`, exact `onDispose` tracking, 0.0 ULP train-serve parity), and `proto_stdio_bot` (`--policy greedy|random`) for Layer 4 / 4.5 E2E | `src/bridge.rs`, `src/client.rs`, `src/session.rs`, `src/dice_opt.rs`, `examples/proto_stdio_bot.rs`, `tests/protocol_tests.rs` |
| `crates/retaim-search` | Zero-Burn, zero-Proto pure-Rust search crate: `SearchEvaluator`, `generated_cli` (SSOT from `schema/model_spec.toml`), empirical `opp_card_prior.rs` (`OT Tech-Swap` + EB shrinkage + `RETAIM_LIVE_META_OVERLAY` 60s mtime hot-reload), `U(1)×Z_2` `mps_prior.rs` (weapon-type legality filter), `MatchEvalCache`, `SearchExitTarget`, `find_forced_lethal_line`, `BeliefSearchConfig::{disable_def_guard, max_lethal_depth}`, Gumbel Sequential Halving + `SemanticMoveKey` SO-ISMCTS + blind Bayesian determinization + `depth=3` opp-lethal guard + **`9-ply` (`depth 1..=9`) Dynamic POR+CDCL lethal DFS** | `src/evaluator.rs`, `src/generated_cli.rs`, `src/opp_card_prior.rs`, `src/mps_prior.rs`, `src/search_nn.rs` |
| `crates/retaim-infer-metal` | Native Apple Silicon Metal inference engine (zero Burn dispatch overhead, FP16 weights/arena, auto-dispatches `v6` and `v7` `MetalRetaimV7` with universal `r0_cache`) | `src/engine.rs`, `src/weights.rs`, `src/model_v6.rs`, `src/model_v7.rs`, `src/lib.rs` |
| `crates/retaim-env` | Zero-`burn` shared pure-Rust RL environment (`RustBatchEnv`, stack-local L1d BF16 packing into caller-owned pinned slices), deck pool resolver (`decks.rs`), and exact alternating-turn / `mg_gae` / `z_targets` / KataGo EOR / HL-Gauss 31-bin target math (`rl_targets.rs`) reused verbatim by both `retaim-ai` and `retaim-py` | `src/vec_env.rs`, `src/rl_targets.rs`, `src/decks.rs` |
| `crates/retaim-py` | Standalone PyO3 (`abi3-py311`) extension (excluded from root Cargo workspace, depends on `retaim-search` + `retaim-env`, zero Burn/Proto) exposing zero-copy `py.detach()` GIL-free `PyBatchEnv`, `PyBatchBlindSearch`, `SearchIoPtrs`/`SearchStepOutPtrs`/`StepBufPtrs`, `compute_gae_eor_hl_targets_ptrs`, share-code/legality helpers (`decode_share_code_chars`, `decode_share_code_full`, `encode_share_code_strict`, `legal_cards_for_team`), static LUTs (`dense_to_vocab`, `static_sem`, `gts_bus_tables`, `hl_bin_centers`, `upstream_info`), and `Search(d=2)` evals to `train/` | `src/lib.rs`, `src/blind_search.rs`, `Cargo.toml` |
| `train/` | `uv` + `maturin` PyTorch 2.9+ (`cu128` on Linux) Blackwell trainer: bit-exact `RetaimNet` v6.0 (`model.py`, optional IAAC `--critic-opp-hand`) & `v7_locked` (`model_v7.py`: `GTS-Sheaf-Bus` + `R0-HyperNet` + `ADT` + `Structured Heads`), static-shape single-opp Stratified PFSP (`pfsp.py`), `DeferredMcBuffer` (`deferred_mc.py`), `health_gate.py`, `cuda_arena.py`, double-buffered ping-pong `torch.compile` loop (FP32+`autocast` shadow nets) + `AdamW` / `Muon` / `SlicedMuon` / `SlicedSOAP` (`sliced_muon.py`, `sliced_soap.py`, `saddle_solver.py`, `train.py`), `spot_ops.py`, paired-seat evals (`eval.py`), automated golden-vector parity verifier (`verify_parity.py`), `scripts/{blind_exit_v8,conquest,deck_forge,dr_exit_v7,distill_v7_mini,tier_c_bakeoff,probe_conquest_nash,probe_mps_prior}.py`, and CPU unit suite (`tests/`) | `train/pyproject.toml`, `train/mise.toml`, `train/retaim_train/{model,model_v7,train,pfsp,eval,deferred_mc,health_gate,cuda_arena,sliced_muon,sliced_soap,verify_parity}.py` |
| `crates/retaim-ai` | Pure-inference Burn 0.22 + native Metal **`RetaimNet` v6.0 & v7.0** (`model.rs`, `model_v7.rs`, auto-dispatch `--native-metal` via `retaim-infer-metal`), **`SafetensorsStore` + `PyTorchToBurnAdapter` loader with fail-closed `vocab_hash`/`arch`/`dims` check + `verify-parity` CLI + `--precision` override + startup warmup**, pure-Rust `SerializedLog -> GameV2` hydrator powering **`analyze`, `puzzle-mine`, and `eval-replays`** (`replay.rs`), `arena` & **immutable single-weight dynamic-slot `koth`** (Option B-Lite: `--max-rooms`, `--caps-file`, kernel-`flock` cross-process cap-4 blind-box `blind_box_seats.{lock,json}`, `koth_pid_<pid>.{lock,json}`, load-time `arch` logging, `flock`-serialized `stolen_decks.jsonl`) | `src/main.rs`, `src/model.rs`, `src/model_v7.rs`, `src/checkpoint.rs`, `src/inference.rs`, `src/arena.rs`, `src/koth.rs`, `src/replay.rs` |
| `crates/retaim-bench` | Single- & multi-threaded raw + encoded rollout benchmark & `Search(d=2)` sanity check | `src/main.rs` |
| `crates/retaim-diff` | Zero-ignored-fields parity harness: `v2-upstream` (190/190 official Vitest traces) & `v2-fuzz` (zero-sync live `@gi-tcg/core` oracle fuzzer in `--real-dice` and `--always-omni` modes), integrated in `tests/diff_parity.rs` | `src/main.rs`, `src/v2_diff.rs`, `tests/diff_parity.rs` |
| `crates/xtask` | Workspace automation (`verify` incl. `check-spdx` + `codegen --check`, `codegen`, `ladder` Bradley-Terry, `ingest-live`, `check-upstream`, `check-decks`, `import-manifest`, `regen-share-ids`, `sync [--apply]`) driven by SSOT `schema/model_spec.toml` | `src/main.rs`, `src/ladder.rs`, `src/ingest_live.rs`, `schema/model_spec.toml` |
| `ts/` | Canonical JSON snapshot serializer, Vitest trace capture, strict TS oracle worker, and Layer 4 Live Protobuf Wire E2E runner | `ts/src/canonical.ts`, `ts/src/capture/`, `ts/src/oracle/worker.ts`, `ts/src/e2e_proto/run_e2e.ts` |

---

## 2. Selecting the Compute Backend (CRITICAL)

`crates/retaim-ai/Cargo.toml` enables `flex` (CPU) by default. **Always pass `--no-default-features --features <backend>`** when targeting GPU or AMX:

| Target Hardware | Cargo Flags | Notes |
| --- | --- | --- |
| Linux/macOS CPU (debug / smoke) | *(default)* or `--features flex` | Burn Flex pure-Rust SIMD CPU (`burn/simd`, `burn/rayon`) |
| **Apple Silicon (M4 Mac — Metal Inference/Eval)** | `--no-default-features --features metal` | Native Metal + CubeCL fusion + persistent autotune cache + default FP16 inference |
| **Apple Silicon (M4 Mac — Low-Latency Bot/Search)** | `--no-default-features --features amx` | Apple Silicon AMX/SME matrix coprocessor (`burn/flex,burn/simd,burn/rayon,burn/apple-amx`), zero Metal dispatch overhead |
| **GCP NVIDIA RTX PRO 6000 Blackwell / L4 / A100 / H100** | `--no-default-features --features cuda` | CUDA + CubeCL kernel fusion + inference Split-K (default BF16 inference; requires CUDA toolkit installed). Training runs in `train/` (PyTorch CUDA). |
| Vulkan / WebGPU | `--no-default-features --features wgpu` | Cross-platform GPU + CubeCL fusion |

- **Always build and run inference/benchmarks with `--release`** (`lto = "fat"`, `codegen-units = 1`, `opt-level = 3`, `panic = "unwind"`). For fast local iteration use `--profile release-fast` (`lto = "thin"`, `cgu = 16`, `incremental = true`). Pass `--features metal,native-metal` + runtime `--native-metal` on Apple Silicon for zero-Burn-dispatch inference (`retaim-infer-metal`).
- Device auto-selection picks the enabled GPU before CPU; override explicitly with `BURN_DEVICE` if multiple GPUs exist.

---

## 3. Exact `retaim-ai` CLI Reference

Training is 100% PyTorch CUDA in `train/` (`retaim-ai train` was removed). `retaim-ai` is an inference, evaluation, arena, KOTH serving, and parity-verification binary:

```bash
cargo run --release -p retaim-ai [BACKEND_FLAGS] -- <eval|bot|koth|arena|verify-parity|analyze|puzzle-mine|eval-replays> [OPTIONS]
```

> Training is 100% PyTorch (`train/` on CUDA). Invoking `retaim-ai train` exits non-zero with a pointer to `train/`.

### Shared Architecture & Preset Flags (`eval`, `bot`, `arena`)

| Preset | Model (`d / h / L`) | Default Save Stem |
| --- | --- | --- |
| `m4` | `128 / 4 / 3` | `checkpoints/m4_sota_v35` |
| `m4-pro` | `192 / 6 / 4` | `checkpoints/m4_pro_sota_v35` |
| `l4` | `256 / 8 / 4` | `checkpoints/gcp_l4_sota_v50` |
| `cpu` | `64 / 4 / 2` | `checkpoints/cpu_smoke` |

- Shared search flags (SSOT generated in `crates/retaim-search/src/generated_cli.rs` from `schema/model_spec.toml`): `--search-worlds`, `--search-sims`, `--search-max-actions`, `--ood-tail-thresh`, `--root-min-keep`, `--opp-burst-tilt`, `--adaptive-budget`, `--opp-oracle-leaf`, `--belief-hand-order`, `--weight-opp-templates`, `--meucci-ep`, `--rpo-mcts`, `--dro-beta`, `--mg-round-cutoff` (guarded `root_round >= 1`, default OFF), `--na-st-mpc-rho`, `--quantal-eps-pool`, `--mps-prior-weight`, `--mps-prior-path`. Runtime env `RETAIM_LIVE_META_OVERLAY=<path.toml>` optionally merges a privacy-sanitized canonical deck overlay into `opp_card_prior.rs` without mutating tracked `decks/live_meta.toml`.
- `eval`: `--preset`, `--decks`, `--checkpoint`, `--precision <f16|bf16|f32>`, `--native-metal`, `--d-model`, `--heads`, `--layers`, `--ffn-mult`, `--actor-h3-blocks`, `--critic-h3-blocks`, `--relu-sq` (auto-loaded from `.safetensors`/`.state.json`/`.meta.json`; CLI overrides fail fast on mismatch), `--games 32`, plus shared search flags
- `bot`: `--preset`, `--server`, `--room`, `--name`, `--deck-code`, `--decks`, `--checkpoint`, `--precision <f16|bf16|f32>`, `--native-metal`, arch flags, `--heuristic`, `--private` (also sets `watchable: false`), `--loop`, `--duration-mins`, `--log-dir`, `--no-match-logs`, plus shared search flags (`--search-sims 0`, `--search-max-actions 12`)
- `arena`: `--ckpt-a`, `--ckpt-b`, `--decks`, `--decks-a`, `--decks-b`, `--games 64`, `--workers`, `--seed 42`, `--precision`, `--native-metal`, `--no-ledger`, `--raw-tactical-{a,b}`, `--c-puct`, `--deadline-ms`, `--out`, per-side shared search flags (`-{a,b}`), arch flags (`-{a,b}`, incl. `--relu-sq-{a,b}`) — reports `paired_score_ci_95` / `paired_elo_ci_95`
- `koth` (**immutable single-weight dynamic-slot server** — hot-reload removed; `--checkpoint-template` + `current_deployed_upd.txt` read once at startup; auto-loads arch from checkpoint): `--slots`, `--slot`, `--max-rooms`, `--caps-file`, `--instance`, `--keep-alive-at-zero`, `--checkpoint`, `--checkpoint-template`, `--tag`, `--deck-code`, `--deck-label`, `--server`, `--runs-dir`, `--search-worlds` (`default: 32`, `1..=32`), `--search-sims` (`128`), `--search-max-actions` (`16`), `--preset`, `--precision`, `--native-metal`, `--hide-deck`, `--hide-deck-slots`, `--reveal-deck`, `--streak-blind-threshold` (`default: 6`, `0` disables), `--max-blind-box-rooms` (`default: 4`, `0` unlimited), `--keep-forfeit`, `--names-json`, `--share-id-json`, plus shared search flags
- `verify-parity`: `--checkpoint <model.safetensors> --golden <golden.safetensors> [--precision <f16|bf16|f32>] [--tol 1e-4]` (auto-loads arch, verifies fail-closed metadata, asserts `< tol` on all heads including oracle search values & 100% argmax match)
- `analyze`: `<replay.json> [--checkpoint <path>] [--native-metal] [--precision <f16|bf16|f32>] [--blunder-thresh 0.15] [--max-lethal-depth 9] [--out <json>]` (pure-Rust `SerializedLog -> GameV2` Action-phase hydrator reporting PII-sanitized per-seat blunders, `mean_pwin_loss`, and missed forced lethals)
- `puzzle-mine`: `<file_or_dir> [--min-plies 2] [--max-plies 9] [--max-files 200] [--missed-only] [--out <jsonl>]` (pure-CPU multi-ply forced-lethal puzzle miner over `SerializedLog` JSONs, deduplicated and PII-stripped)
- `eval-replays`: `<file_or_dir> --checkpoint <path> [--native-metal] [--precision <f16|bf16|f32>] [--max-files 200] [--min-round 1] [--out <json>]` (PII-sanitized Brier/BSS/log-loss/10-bin ECE & unique-match top-1/top-3 human agreement over decisive `SerializedLog` replays)

### PyTorch Blackwell Trainer (`train/`, isolated via `train/mise.toml` + `uv` + `maturin`)
```bash
cd train && mise install && uv sync
uv run python -m retaim_train.verify_parity --retaim-ai ../target/release/retaim-ai
uv run python -m retaim_train.train --preset blackwell-v6 --optimizer adamw --attn efficient --compile default --lr-schedule wsd --decks decks/universal_v6.toml --mutate-ratio 0.15 --ent-coef-end 0.004 --rnad-eta-end 0.008 --save ../checkpoints/pt_bw_d384_l6_v6_s1
```
Presets: `cpu` (`32×32 d=64 L=2`), `l4` (`2048×128 d=256 L=4`), `blackwell` (`4096×64 d=256 L=4`), `blackwell-384` (`4096×64 d=384 h=6 L=4`), `blackwell-384-l6` (`4096×64 d=384 h=6 L=6`, `decks/universal.toml`), `blackwell-512` (`4096×64 d=512 h=8 L=6`), `blackwell-v6-prep` (`2048×128 d=384 h=6 L=6`, `sliced-muon`, `pwin_z_weight=0.75`, `reg_ema_tau=0.02`), `blackwell-v6` (`2048×128 d=384 h=6 L=6`, `ffn_mult=2`, `actor_h3_blocks=0`, `critic_h3_blocks=1`, `adamw`, `wd=1e-2`, `gamma=1.0`, `wsd`, `sp_only_value_loss=True`, `pwin_z_weight=0.50`, `decks/universal_v6.toml`), `blackwell-v7` (`arch=v7`, `2048×128 d=384 h=6 L=6`, `ppo_epochs=1`, `ppg_every=4`, `ppg_beta_kl=1.0`, `sliced-soap`, `soap_freq=10`, `attn=hybrid`, `id_dropout=0.12`, `wsd`, `ent_coef_end=0.004`, `rnad_eta_end=0.008`, `decks/universal_v6.toml`), `blackwell-v8` (`arch=v6`, `2048×128 d=384 h=6 L=6`, `ppo_epochs=2`, `ppg_every=0`, `ffn_mult=3`, `actor_h3_blocks=0`, `critic_h3_blocks=1`, `id_dropout=0.0`, `adamw`, `wd=1e-2`, `gamma=1.0`, `gae_lambda=0.95`, `wsd`, `attn=hybrid`, `sp_only_value_loss=True`, `pwin_z_weight=0.50`, `use_critic_opp_hand=True`, `deferred_mc_value=True`, `ent_coef_end=0.004`, `rnad_eta_end=0.008`, `decks/universal_v6.toml`). Default `--relu-sq` ON (`--swiglu` to disable). Key flags: `--arch`, `--num-envs`, `--rollout-steps`, `--updates`, `--minibatch`, `--epochs`, `--ppg-every`, `--ppg-beta-kl`, `--mg-gae`, `--mg-lambda-coarse`, `--mg-lambda-fine`, `--critic-opp-hand` / `--no-critic-opp-hand`, `--deferred-mc-value` / `--no-deferred-mc-value`, `--frozen-opp`, `--frozen-opp-ratio`, `--lr`, `--lr-schedule <cosine|wsd>`, `--weight-decay`, `--warmup-updates`, `--ent-coef`, `--ent-coef-end`, `--sp-only-value-loss` / `--no-sp-only-value-loss`, `--pwin-z-weight`, `--hp-shaping`, `--gamma`, `--d-model`, `--heads`, `--layers`, `--ffn-mult`, `--actor-h3-blocks`, `--critic-h3-blocks`, `--id-dropout`, `--attn <efficient|sdpa|flex|math|hybrid>`, `--compile <none|default|reduce-overhead|max-autotune-no-cudagraphs>`, `--precision <bf16|f16|f32>`, `--fp8`, `--fp8-recipe`, `--optimizer <adamw|muon|sliced-muon|sliced-soap>`, `--muon-momentum`, `--muon-include-qkv`, `--soap-freq`, `--imex-rnad`, `--imex-h-eff`, `--peg-beta`, `--aa-window`, `--simba-proj`, `--ema-decay`, `--exploiter-ratio`, `--pfsp-pool-size`, `--pfsp-snapshot-every`, `--pfsp-switch-every`, `--rnad-eta`, `--rnad-eta-end`, `--rnad-sync`, `--reg-ema-tau`, `--decks`, `--blend-decks`, `--blend-ratio`, `--focus-decks`, `--focus-ratio`, `--mix-random`, `--mutate-ratio`, `--log-every`, `--eval-every`, `--eval-games`, `--save-every`, `--save`, `--resume`, `--init-from`, `--keep-pfsp-from`, `--allow-resume-override`, `--seed`, `--profile`.

---

## 4. Verification & Upstream Sync Workflows

Install the pinned toolchain once via `mise install`. Run before every commit:
```bash
# 1. Pure-Rust workspace verification (fmt, clippy -D warnings, SPDX, codegen --check, all workspace tests, UPSTREAM.toml, all decks/*.toml)
mise run verify      # wraps: cargo xtask verify

# 2. TypeScript compiler/oracle/E2E typecheck & Python trainer unit suite
mise run typecheck   # wraps: npm --prefix ts run typecheck
mise run verify-py   # wraps: train/mise.toml ruff + unittest suite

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
# and verifies UPSTREAM.toml + all decks/*.toml pools
mise run sync        # wraps: cargo xtask sync --apply
```

---

## 5. Non-Negotiable Core Invariants

1. **Zero per-card special-case hacks in `v2/`**: Never add per-card `official_id == ...` branches in `crates/retaim-core/src/v2/`. Only the 17 universal `commons.gts` mechanic IDs (`common_id`) and the 12 official `Extension` IDs belong in runtime code; all card semantics MUST be compiled from `.gts` via `ts/src/compiler/`.
2. **100.000% zero-ignored-fields parity**: `v2-upstream` (`190/190` official Vitest traces) and `v2-fuzz` (`--real-dice` and `--always-omni`) must pass with `0 failed` and **zero ignored canonical fields**.
3. **Zero heap allocations in RL hot paths & L1d LUT budget**: `legal_actions_into` / `legal_action_bits` / `step_rl` never allocate on the heap; `GameV2::clone_into` copies only active `ContStack` prefixes; `encoder::TOTAL_LUT_BYTES` is compile-time guarded `<= 21 KiB`.
4. **Action-space & encoder train-serve parity**: `ACTION_SPACE_SIZE = 122` (`0..3` switch/choose, `3..7` visible innate skills 0..3, `7..57` play card × 5 target banks, `57..67` tuning, `67` declare end, `68..100` mulligan, `100..116` reroll presets incl. `14=0x00` & `15=alive standby`, `116..121` select card/option, `121` dedicated Technique; `MAX_LEGAL_ACTIONS = 80`). Hand features `[14..19]` carry the compiled 5-bank `target_bank` one-hot for `model.rs`'s 5-bank pointer. `retaim-proto` MUST delegate observation encoding directly to `retaim_core::encoder::encode_actor_features`. NEVER encode `non_initial_played[opp]`, raw non-visible `vars[1..2]` on non-chars, hand `vars`, `SelectCard.kind`, or `RerollDice.remaining`.
5. **Zero hidden-info leak**: Opponent `ElementalTuning` discarded card ID is always masked to `0`; `determinize_for_observer` preserves attached cards in their zone and shuffles only unattached opponent hand/pile cards plus own draw pile; live/blind search (`blind_opp_deck: true`) uses rules-legal universal Bayesian determinization driven strictly by `OppDeckEvidence` (`ShadowSession::opp_seen_initial_counts()` + `ShadowSession::opp_known_hand_slots()`) without peeking at hidden opponent hand/pile cards.
6. **100% legal live Protobuf responses**: `mise run e2e` and `mise run bridge-parity` must complete across all 28 v7.3.0 meta & classic decks with `0 GiTcgIoError` and `0 parity_errors`.
7. **Strict lints & AGPL headers**: `unused_imports = "deny"`, `clippy::all + perf` `-D warnings`, and AGPL-3.0-or-later SPDX header on every `.rs`, `.ts`, and `.py` file.

---

## 6. Research Chronicle & Multi-Agent Handoff

- **SSOT Split**: `AGENTS.md` = static invariants & commands; `ROADMAP.md` = current baseline, active checklists, rejected traps, and 1-line Revision Log pointers; **[GitHub Issue #4](https://github.com/piovium/retaim-invokation/issues/4)** = immutable milestone chronicle (`1–3/week`, append-only comments), Master Paper Ledger, Maintainer Baton, and TOC; GitHub Native Sub-Issues (`#1, #2, #3, #5...`) = high-frequency audits/logs/RFCs. Never duplicate full narrative prose across `ROADMAP.md` and Issue #4.
- **Cold-Start / Takeover Protocol** (taking over primary maintenance):
  1. Read `ROADMAP.md` plus Issue #4 **body and last 2 comments only** (`gh issue view 4 --json updatedAt,body` + tail 2 comments; inspect older TOC entries on demand to avoid context bloat) and check native sub-issues (`gh api repos/piovium/retaim-invokation/issues/4/sub_issues`).
  2. Reconcile `git log <baton_sha>..origin/main` and open sub-issues — **git `HEAD` always overrides a stale Baton**. Absorb unlogged commits or `runs/chronicle_drafts/` before starting new work.
  3. Claim primary maintenance by editing **only** `<!-- BATON:START -->..<!-- BATON:END -->` in Issue #4 body (confirm `updatedAt` unchanged immediately before `gh issue edit 4`, retry once if raced). Never post an empty comment just to claim ownership.
- **Publishing a Milestone Entry** (major phase, pivot, or multi-day run — not routine PRs):
  1. Post an immutable comment on Issue #4 using the 4-section fenced-`yaml` template below (`E<N>-C*` claims, `E<N>-H*` dead ends; **omit** unmeasured fields like `compute_cost` — never fabricate; tag unverified external papers `[UNVERIFIED-AGENT]`). Corrections use `> **Amendment (YYYY-MM-DD, <sha>):**`.
  2. Update `<!-- BATON:START -->`, `<!-- TOC:START -->`, and any changed Master Ledger rows in Issue #4 body via **one atomic soft-OCC `gh issue edit 4`** (keeping body `<= 12 KB`; roll over to Vol. 2 after 25 entries), and add a 1-line pointer (`See #4 Entry #N`) to `ROADMAP.md` Revision Log.
  3. **Public sanitization & privacy gate**: strip local home paths (`/Users/`, `/home/`), credentials, internal IPs, player UIDs/`guest-*` IDs, and non-consenting opponent display handles before posting.
- **Offline / Preempted / Spot-VM Fallback**: Before launching multi-hour/Spot runs, record the active run in the Baton (or `ROADMAP.md`) so preemption cannot trigger duplicate GPU jobs. If `gh` is unavailable or unauthenticated (never store long-lived GitHub PATs on Spot VMs), treat `origin/main` + `ROADMAP.md` as authoritative, save entry drafts to gitignored `runs/chronicle_drafts/YYYYMMDD_<sha>.md` (or checkpoint storage), and let the next `gh`-authenticated maintainer publish them.

### Entry #N Comment Template (Issue #4 Chronicle)

````markdown
## Entry #N — <Milestone Title>

```yaml
entry: N
date_utc: YYYY-MM-DD  # or YYYY-MM-DD..YYYY-MM-DD
commits: <start_sha>..<end_sha>
machine: gcp-blackwell-spot | m4-mac | linux-cpu-dev | mixed
related: ["#3", "#5"]  # or []
# Optional — OMIT if unobserved/N/A; NEVER estimate or fabricate:
# repro_cmd: "<single reproducible CLI command>"
# compute_cost: "<measured GPU/CPU-hrs or $ from logs/billing incl. failed runs>"
# ai_roles:
#   roles: [ideation, design, codegen, analysis, writing]
#   human_gates: "<decisions/pivots/verifications owned by human>"
# citations: "verified:0 unverified:0"
```

### 1. Summary, Human Steering & Design Reasoning
- 2–4 sentence milestone outcome.
- Key human questions, pivots, or constraints and the agent reasoning / rejected alternatives behind the chosen design.

### 2. Verified Results & Claims (`E<N>-C1`, ...)
- `E<N>-C1`: Exact claim with metric, `n`, CI/IQR/seed, commit SHA, and command/artifact pointer.

### 3. Dead Ends, Falsified Hypotheses (`E<N>-H1`, ...) & Threats to Validity
- `E<N>-H1`: What failed or was refuted, exact evidence, and why it was dropped.
- Concrete threats to validity, measurement caveats, or blind spots (no generic boilerplate).

### 4. Handoff & Next Falsifiable Step
- Current `HEAD` SHA, active runs/blockers, and the single next highest-leverage falsifiable experiment.
````
