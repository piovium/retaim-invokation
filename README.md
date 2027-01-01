# Retaim Invokation

High-performance **Rust + AOT-Compiled GTS** game engine and reinforcement learning stack for **Genius Invokation TCG** (七圣召唤), wire-compatible with [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) `packages/server` and verified to **100.000% zero-diff parity** against official GI v7.3.0 (`@gi-tcg/core` + `@gi-tcg/data`) with **zero ignored fields** and **zero per-card special-case hacks**.

- **License**: **AGPL-3.0-or-later** ([LICENSE](./LICENSE))
- **Agent / Automation Guide**: see [AGENTS.md](./AGENTS.md) for the complete operational handbook covering CLI flags, backends, `xtask` sync/verify workflows, and invariants.
- **Engineering Roadmap**: see [ROADMAP.md](./ROADMAP.md) for current baselines, active training milestones, search/inference upgrades, and explicitly rejected traps.
- **`v11` Research & Benchmarks**: see [docs/V11_TECHNICAL_REPORT.md](./docs/V11_TECHNICAL_REPORT.md), [docs/BENCHMARK_SUITE.md](./docs/BENCHMARK_SUITE.md), and the companion MIT-licensed [`piovium/retaim-sdk`](https://github.com/piovium/retaim-sdk) (integrated via native Cargo git dep + `cargo xtask update-sdk`).

---

## Architecture (v2 GTS-Compiled Micro-Kernel + RetaimNet v6 / v7 / v9 / v11 Arm B / v12 RL)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  ts/src/compiler/{export_gts_ir,emit_registry,emit_hooks}.ts                 │
│  Real-AST GamingTS (.gts) -> Rust AOT compiler (0 regex hacks, 0 hand rules) │
│  157 chars · 1,220 entities · 3,521 skills · 13 extensions · 391 $ queries   │
└─────────────────────────────────────┬────────────────────────────────────────┘
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  crates/retaim-core (v2 EventBatch Micro-Kernel · Zero-Alloc Copy GameV2)    │
│  · Exact stackless DFS ContStack + EventBatch (0 async, 0 per-card hacks)    │
│  · SWAR u64 Dice · O(N) single-pass entity queries · u128 122-action bitmask │
│  · L1d-resident LUT (≤21 KiB) Core-32 + Context-64 Encoder · Alpha-Beta      │
└──────────────────────────┬─────────────────────────────┬─────────────────────┘
                           ▼                             ▼
┌────────────────────────────────────┐   ┌─────────────────────────────────────┐
│  crates/retaim-ai + retaim-search  │   │  crates/retaim-proto (prost + SSE)  │
│  + retaim-infer-metal (Burn 0.22)  │◄─►│  · /api/rooms Guest HTTP + SSE      │
│  · RetaimNet v6.0 / v7.0 / v9.0    │   │  · ShadowSession Delta GameV2       │
│    (native Metal / AMX / CUDA)     │   │  · RoomCleanupHandle + gameLog      │
│  · Gumbel SO-ISMCTS + 9-ply Lethal │   │  · Guaranteed-Legal 6-RPC Bridge    │
│  · Dynamic-Slot KOTH & Arena       │   │  · Layer 4 & 4.5 Live Wire E2E      │
└────────────────────────────────────┘   └──────────────────┬──────────────────┘
                                                            ▼
                                           piovium/genius-invokation server
```

| Crate / Dir | Role |
| --- | --- |
| `ts/src/compiler/` | Real-AST GamingTS (`.gts`) → Rust AOT compiler (`export_gts_ir.ts` → `op_semantics.ts` + `emit_registry.ts` + `emit_hooks.ts` + `analyze_semantics.ts` + `emit_gts_ir_tokens.ts`) emitting `crates/retaim-core/src/v2/generated/` (static tables, 391 compiled `$` queries, 806 filters, 2,267 sharded hooks, `static_sem{_v9,_v10}.bin`, `gts_bus{_v9,_v10}.bin`, `gts_ir_tokens.bin`) directly from the pinned `vendor/genius-invokation` submodule |
| `crates/retaim-core` | Pure-Rust `v2` EventBatch micro-kernel (`Copy` `GameV2` / `GameStateV2`, zero heap allocations in RL step/legal loops, `clone_into` active-prefix search cloning), `REGISTRY_V2` (157 chars / 1,220 entities / 3,521 skills / 13 extensions), native 68-char share-code codec (`share_code`), 9 verified TOML deck pools (`decks/*.toml`, **23,788 decks total** incl. frozen strict `cold_96.toml`) + Synergy-Aware General Deck Generator, L1d-resident (≤ 21 KiB) 96-token Core-32+Context-64 encoder (`ACTOR_OBS_DIM = 2448`, `GLOBAL_FEAT_DIM = 144`, `ACTION_SPACE_SIZE = 122`, `MAX_LEGAL_ACTIONS = 80`, `CHAR_EQUIP_SLOTS = 24`, `DENSE_VOCAB_SIZE = 5400`, GPU-only append-only `VOCAB_SIZE = 8192` + `STATIC_SEM_V3 [8192, 64]`, dedicated Technique slot `121`), Alpha-Beta search |
| `crates/retaim-proto` | Compiled `proto/*.proto` (`prost` + vendored `protoc`), HTTP/SSE/Base64-Protobuf live server client, `RoomCleanupHandle` auto-cleanup on idle disconnect, `fetch_game_log`, stateful `ShadowSession` delta reconstructor (`src/session.rs`, 0.0 ULP train-serve parity), and `proto_stdio_bot` for Layer 4 / 4.5 E2E |
| `crates/retaim-env` | Zero-`burn` shared pure-Rust RL environment (`RustBatchEnv` with L1d-stack BF16 packing into caller-owned pinned slices), `piovium/retaim-sdk` git-dep `GameV2` adapter (`src/sdk_adapter.rs`), deck pool resolver, and exact alternating-turn GAE / `z_targets` / KataGo EOR / HL-Gauss 31-bin target math reused verbatim by both `retaim-ai` and `retaim-py` |
| `crates/retaim-py` | Optional standalone PyO3 (`abi3-py311`) zero-copy bridge (excluded from root Cargo workspace so core CI and 6-target releases stay 100% pure Rust / zero Python; depends on `retaim-search` + `retaim-env`, zero Burn/Proto) exposing GIL-free `PyBatchEnv`, `PyBatchBlindSearch`, `PyMpsPrior` (`src/mps_py.rs`), `SearchIoPtrs`/`SearchStepOutPtrs`/`StepBufPtrs`, `compute_gae_eor_hl_targets_ptrs`, share-code/legality helpers (`decode_share_code_chars`, `decode_share_code_full`, `encode_share_code_strict`, `singleton_card_ids`, `legal_cards_for_team`), and static LUTs (`dense_to_vocab`, `static_sem`, `gts_bus_tables`, `hl_bin_centers`, `upstream_info`) to `train/` |
| `train/` | Optional `uv` + `maturin` **PyTorch >=2.7 (2.9+ Blackwell `sm_120`) RL trainer** (`cu128`, `torch.compile`, CUDA Graphs, SDPA/`FlexAttention`, `RetaimNet` v6.0 + `model_v7.py` + `model_v9.py` `v9-Base`/`v9-Deep`/`v11` `Arm B`, `AdamW` / `Muon` / `SlicedMuon` / `SlicedSOAP`, `pfsp.py`, `eval.py`, `deferred_mc.py`, `health_gate.py`, `cuda_arena.py`, `scripts/{forge_v9,forge_ultimate,forge_v12,card_grounding,fast_val_v9,rebake_gts_ir,exp111_search_scaling,distill_v9_fastleaf,blind_exit_v8,conquest,deck_forge,dr_exit_v7,distill_v7_mini,tier_c_bakeoff,probe_conquest_nash,probe_mps_prior}.py`), exporting FP32 `.safetensors` with fail-closed `__metadata__` verified by `retaim-ai verify-parity` (`< 1e-4`) |
| `crates/retaim-build-info` | Pure-Rust non-const build provenance crate (`git_sha`, `build_utc`) |
| `crates/retaim-search` | Zero-Burn, zero-Proto search crate: `SearchEvaluator`, `generated_cli` (SSOT from `schema/model_spec.toml`), empirical `opp_card_prior.rs` (`OT Tech-Swap` + EB shrinkage + `RETAIM_LIVE_META_OVERLAY` 60s mtime hot-reload), `U(1)×Z_2` `mps_prior.rs` (weapon-type legality filter), `MatchEvalCache`, `SearchExitTarget`, `find_forced_lethal_line`, Gumbel Sequential Halving + `SemanticMoveKey` SO-ISMCTS + blind Bayesian determinization + variance-gated early stops & `high_var_prior_penalty` + `na_st_mpc_fired` telemetry + `depth=3` opp-lethal guard + **9-ply (`depth 1..=9`) Dynamic POR+CDCL lethal DFS** |
| `crates/retaim-infer-metal` | Native Apple Silicon Metal inference engine (zero Burn dispatch overhead, FP16 weights/arena, auto-dispatching `v6`, `v7` `MetalRetaimV7`, `v9`/`v10` dual-schema, and `v11 Arm B` `MetalRetaimV9` with universal `r0_cache`) |
| `crates/retaim-ai` | Pure-inference Burn 0.22 + CubeCL + native Metal **`RetaimNet` v6.0, v7.0, v9.0/v10 dual-schema & v11 Arm B** (`model.rs`, `model_v7.rs`, `model_v9.rs`, `SafetensorsStore` + `PyTorchToBurnAdapter`, `verify-parity` CLI, `--precision`, `--native-metal`, `--fast-leaf-ckpt{,-a,-b}`, startup warmup), pure-Rust `SerializedLog -> GameV2` hydrator powering **`analyze`, `puzzle-mine`, and `eval-replays`** (`replay.rs`), **`diag-v12`** (`D1–D8`), paired-mirror `arena`, cross-version **`stdio-bot`** (`src/stdio_bot.rs`), **immutable single-weight dynamic-slot `koth`** (Option B-Lite: `--max-rooms`, `--caps-file`, `--forge-decks`/`--max-dup-trios`, `forge_dedup.lock`, cap-4 blind-box `blind_box_seats.{lock,json}`, `koth_pid_<pid>.{lock,json}`), and automatic live-match logging (`runs/matches/*.json` + `*.think.jsonl`) |
| `crates/retaim-bench` | Core engine rollout (1T / Rayon, raw / encoded) & `Search(d=2)` throughput benchmark |
| `crates/retaim-diff` | Multi-layer Zero-Diff Parity Harness against live `@gi-tcg/core` + `@gi-tcg/data` (`v2-upstream` 189 Vitest trace replayer & `v2-fuzz` zero-sync live oracle fuzzer) |
| `crates/xtask` | Automated repo workflow (`verify` incl. `check-spdx`, `check-agents`, `codegen --check`, `codegen`, `ladder` Bradley-Terry, `ingest-live`, `check-upstream`, `check-decks`, `import-manifest`, `regen-share-ids`, `update-sdk`, `sync`) driven by `schema/model_spec.toml` |
| `ts/` | TypeScript compiler, canonical snapshot serializer, strict TS oracle worker, Vitest trace capture, Layer 4 / 4.5 Live Protobuf Wire E2E (`ts/src/e2e_proto/{run_e2e,set_cover}.ts`), and cross-version paired-mirror `@gi-tcg/core` arena (`ts/src/e2e_proto/dual_arena.ts`) |

---

## Verified Multi-Layer 100.000% Upstream Parity (GI v7.3.0)

Pinned to `vendor/genius-invokation` (`UPSTREAM.toml`, GI v7.3.0, commit `5ae707932189144b923144b3d94e1f7890c1e881`):

1. **Layer 1 — Pure-Rust Workspace & Invariant Suite (`cargo xtask verify`) + Python Suite (`mise run verify-py`)**:
   - `cargo fmt --all -- --check` + `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings)
   - Full workspace test suite (covering all 149 playable character rollouts, all 17 classic + 3 Lunar reactions, 122-action 5-bank bijection, Core-32+Context-64 hybrid fwd/bwd, HL-Gauss targets, EMA blend, 4-skill + Technique separation, 2-stage Split-K parity, PFSP EMA + `.pfsp/` persistence, `ShadowSession` parity, `InitActives` prior floor, team-marginal empirical card prior, `SemanticMoveKey` + blind Bayesian determinization, 9-ply lethal DFS, and train-serve feature parity) plus `train/tests/` CPU unit tests via `mise run verify-py`
   - `check-upstream` (7 `.proto` files byte-identical + submodule SHA match) & `check-decks` (all **23,788** TOML decks across `decks/{meta,classic,community,focus_linnea,live_meta,cold_96,universal,universal_v6,v6_curriculum}.toml`)
2. **Layer 2 — Official Upstream Vitest Trace Parity (`v2-upstream --fail-on-diff`)**:
   - **`189/189 PASSED (0 failed)`** across every official GI v7.3.0 Vitest test case in `vendor/genius-invokation/packages/test/__tests__/` with **ZERO ignored fields**
3. **Layer 3 — Strict Zero-Sync Live `@gi-tcg/core` Oracle Fuzzing (`v2-fuzz --fail-on-diff`)**:
   - **`50/50 PASSED (0 failed)`** in `--real-dice` mode (7,284 steps verified, **ZERO ignored fields**)
   - **`30/30 PASSED (0 failed)`** in `--always-omni` mode (4,015 steps verified, **ZERO ignored fields**)
4. **Layer 4 & 4.5 — Live `@gi-tcg/core` Protobuf Wire E2E & ShadowSession Parity (`mise run e2e` / `mise run bridge-parity`)**:
   - **`28/28 games PASSED`** across all **28 v7.3.0 `meta.toml` + `classic.toml` decks** over real Protobuf `Notification` / `RpcRequest` / `RpcResponse` wire frames (**3,840 live RPCs · 222,272 notifications · `0 GiTcgIoError` · `0 parity_errors`**)

---

## Verified Benchmarks

- **v12-final (`Exp 11.2 Arm B` Plain Core-32/Ctx-64, `d=384 h=6 L=8 ffn_mult=2`, `10.8M` params, `W1-A` + `SOAP(768)` + `NoAux`, `3.21B` total steps = `3.00B` S1 `u11444` + `209.7M` S2 `800u` on `sharp_s2_v12.toml`)**:
  - **5-pool PyTorch CUDA Arena vs `v9_final` (`5,120g`/matchup; `20,480g` across 4 S2 evals)**: **`+23.3 Elo` mean EMA** (`4/5 LCB>0`; `meta +25.2`, `live_meta +10.9 [-5.2,+27.0]`, `community +33.7`, `cold_96 +22.1`, **`live_meta_overlay +24.8`** [unseen file, `94.7%` non-overlap wt], ECE `0.0098` vs `0.0239`) and **`+22.0` mean (`+21.9` pooled) RAW (`5/5 LCB>0`, `5/5` Brier & ECE wins)**; **`S2` vs `S1`**: `live_meta +34.7`, overlay `+21.4` (no significant forgetting, `meta -4.8`); `EMA` vs `RAW` tied (`-0.07`).
  - **Official `@gi-tcg/core` paired seat-swap `dual_arena` (`live_meta.toml`, `4w×16s` + MPS, `64g`)**: **`+21.7 Elo [-59.4,+105.4]`** (`34W-30L-0D`, `p=0.7905`, Brier `0.1499` vs `0.1525`, **`ECE 0.0455` vs `0.0573`**, **`27.77` vs `30.60 ms/move` `1.10×` faster**, `0` drifts); **`Forge v12` top-4 vs `live_meta` (`32g`)**: **`22W-10L-0D` (`68.75%`, `+137.0 [-7.0,+354.5]`, Wilson `[+10.0,+264.0]`, `p=0.1460`, `S0=68.8%/S1=68.8%`, `0` drifts)**.
  - **Human replay calibration (`375` concede-only decisive games, `15,449` turns)**: LogLoss `0.4021/0.4008` vs `0.4041`, Brier `0.1324/0.1319` vs `0.1318`, ECE `0.0122/0.0117` vs `0.0187` (`r1_2 0.0096/0.0079` vs `0.0236`, `r5p` ECE `0.0708/0.0898` vs `0.1668`, `r5p` Brier `0.1573/0.1602` vs `0.2073`, `n=14g` low-sample), `top1 54.47%/54.51%` vs `60.40%` (expected self-imitation bias for `v9_final`); **Parity & Diag**: Burn CPU FP32 `< 6.1e-5` (`argmax=100%`), Native Metal FP16 `< 7.63e-2` (tighter than Burn FP16 on every head, `argmax=12/12`, `10.51 ms`), `diag-v12 250/250 PASS`.
- **v9.0-final (`v9.0-gts-core`, `v9-Deep L=8 d=384 h=6 ffn_mult=2`, Arm B locked, `13.02M` params, `GLOBAL_FEAT_DIM=144`, `STATIC_SEM_V3 [8192, 64]`, `2.16B` total steps = `2.00B` S1 + `157.3M` S2 Slice-0 `live_meta+Forge` WSD)**:
  - **Official `@gi-tcg/core` paired-mirror `dual_arena` vs `v7_final` (`576g`, `seed=2026`, `0` mask drifts vs `19` on `v7_final`)**: **`meta.toml` mirror `+149.8 Elo [+99.0, +207.5]`** (`90W-38L, p=0.0000`, Brier `0.1548` vs `0.1683`), **`live_meta.toml` `4w×16s` + `mps_prior_v2` `+49.2 Elo [+6.3, +93.6]`** (`73W-55L, p=0.0490`, Brier `0.1259` vs `0.1483`), **`live_meta.toml` raw `+38.2 Elo [+1.6, +75.6]`** (`106W-85L-1D`, Brier `0.1076` vs `0.1202`), **`community.toml` raw `+16.3 Elo`** (`66W-60L-2D`).
  - **Serving parity & latency**: Burn FP32 `verify-parity` PASS (`log_probs=1.91e-5, value=9.54e-7, belief=3.62e-5, argmax=100%`), Native Apple Silicon M4 Metal FP16 (`MetalRetaimV9`) PASS (**`10.48 ms @ B=16`** = `0.65 ms/state`, `7 ms` warmup, `argmax=16/16`), Patch-Day-0 `rebake_gts_ir.py --static-sem-only` **`0.016 ms`** CPU.
  - **Weights release**: [`weights/v9.0-gi7.3-bw-d384-l8-final-2157m`](https://github.com/piovium/retaim-invokation/releases/tag/weights/v9.0-gi7.3-bw-d384-l8-final-2157m) (pairs with [`v9.0.0`](https://github.com/piovium/retaim-invokation/releases/tag/v9.0.0) 6-platform binaries).
- **Core engine baseline (2-vCPU x86_64 Linux, v3.5 64-token baseline, 3-run median, `cargo run --release -p retaim-bench -- 400`)**:
  - Core rollout (1 thread, raw): **663 games/s · 103,309 steps/s** (peak **694 games/s · 108,145 steps/s**)
  - Core rollout (2 threads Rayon, raw): **1,037 games/s · 165,242 steps/s** (peak **1,233 games/s · 196,529 steps/s**)
  - Core + 64-token Entity/Equipment/History encoding (2 threads Rayon): **1,087 games/s · 173,301 steps/s** (peak **1,154 games/s · 183,993 steps/s**)
  - Alpha-Beta `Search(d=2)` vs Random: **95.0% (19/20)** in **0.27s**
- **v6.0-final (`Alt-A1-Fixed + H3 + Qwen Gate`, `7.73M` params, `GLOBAL_FEAT_DIM=132`, `STATIC_SEM_V2`)**:
  - **Blackwell Stage 2 (`525u`, `40% v6_curriculum / 60% universal_v6`, `1.50B` total steps incl. Stage 1 `5,200u`)**: **`30,595 sps`** (`41.2 GiB` VRAM), beats `u4000` **`+43.7 Elo` (`p=0.0001`)**, `16×64` vs `raw+tactical` **`+100.4 Elo` (`p=0.0039`, `64g`)**, `raw+tactical` vs `raw` `+0.0 Elo` (`p=1.0`, `128g`), `ECE=0.0159` (`universal_v6 1024g`).
  - **M4 Metal FP16 Burn fused FlashAttention (`7085370`)**: **`1.56×–1.81×` speedup** under live 10-room KOTH (`B=1: 3.37→1.86ms`, `B=8: 4.85→3.12ms`, `B=16: 8.51→5.14ms`, `B=32: 16.69→9.23ms`, `p90 20.85→10.00ms 2.08×`); `f32` `verify-parity` **`3.84e-5`** (`argmax=100%`).
- **v4.0 / v5.0 End-to-End RL Training (GCP Spot NVIDIA RTX PRO 6000 Blackwell `g4-standard-48`, `4096×64, mb=16384, BF16`)**:
  - **PyTorch `2.11+cu128` + zero-copy PyO3 (`f34860d`, `EFFICIENT_ATTENTION`, `ReLU²`)**:
    - `d=256 h=8 L=4`: **`49,340 steps/s`** (`25.5 GiB` VRAM, **`2.18×` Burn `v5.0`**, **`10.97×` Spot L4**) · `10⁻⁷` `verify-parity`
    - `d=384 h=6 L=4` (`Muon`, `2.2×` FLOPs): **`33,999 steps/s`** (`35.4 GiB` VRAM — **`1.50×` faster than Burn `d=256`**)
    - `d=384 h=6 L=6` (`blackwell-384-l6`, `Muon`, `decks/universal.toml`, `9.32M` params): **`25,862 steps/s`** (`46.5 GiB` VRAM, `upd=5100` eval: `100%/100%/100% | vsSearch d=2: meta=95.3% pool=98.4% unseen=98.4%`)
    - `d=512 h=8 L=6` (`Muon`, `5.4×` FLOPs): **`18,526 steps/s`** (`61.1 GiB` VRAM; `--fp8` `16,903 sps` / `48.9 GiB`)
  - Burn `v5.0` (`7a3410a`, `d=256 h=8 L=4 --relu-sq`, 2-hop cross-attn): `22,620 steps/s` steady (`44.5 GiB` VRAM); won Wave 3B 50-update A/B vs SwiGLU (`87.5%/93.8%/100.0% | 25.0% vsSearch d=2`, `598s` vs `652s`).
  - Burn `v4.0` (`57365c6`, `d=256 h=8 L=5`, `lto="fat"`): `30,236 steps/s` (`6.72×` Spot L4 baseline `4,497 steps/s`).
- **v4.0 End-to-End RL Training (Apple M4 10-core GPU, Metal + FP16 AMP, `d=128 h=4 L=3`, 80-token unified encoder, `128 envs × 64`, `mb=1024`)**:
  - Steady-state throughput (with 20-slot Stratified PFSP active): **~3,640–4,170 steps/s** (`cpu_env ≈ 16–22 ms`, `opt ≈ 1,395 ms`)
  - L1d encoder LUTs: compile-time guarded **≤ 21 KiB** (`TOTAL_LUT_BYTES`)

---

## Prerequisites & Backend Selection

- **Toolchain (`mise`)**: All required core tools are pinned in [mise.toml](./mise.toml) (`rust 1.100.1` with `rustfmt` & `clippy`, `node 26.15.1`, `pnpm 12.30.1`), and the optional PyTorch trainer pins `python 3.12` + `uv 0.11` in [train/mise.toml](./train/mise.toml). Run `mise install` once to provision everything automatically. No Python and no system `protoc` are required for pure-Rust builds (`protoc-bin-vendored` is bundled).
- **Burn 0.22 Backend Feature** (pass `--no-default-features --features <backend>` for GPU / AMX):
  - `flex` *(default)* — Pure-Rust SIMD CPU
  - `metal` — Apple Silicon (M1–M4 Mac) Metal GPU + CubeCL Fusion + persistent autotune disk cache (default FP16 rollout/R-NaD)
  - `amx` — Apple Silicon AMX/SME matrix coprocessor (`burn/flex,burn/apple-amx`) for ultra-low-latency `bot` & small-batch SO-ISMCTS
  - `cuda` — NVIDIA GPU (GCP RTX PRO 6000 Blackwell / L4 / A100 / H100) CUDA + CubeCL Fusion + 2-stage Split-K + persistent autotune disk cache
  - `wgpu` — Cross-platform WebGPU / Vulkan + CubeCL Fusion + persistent autotune disk cache

---

## Quick Start & Training Playbooks

### 1. Benchmark Engine Locally
```bash
cargo run --release -p retaim-bench -- 400
```

### 2. Apple Silicon (M4 Mac — Metal/AMX Inference, Eval, Bot & Multi-Room KOTH)
> [!IMPORTANT]
> **Schema Compatibility (`v9.0`/`v11 Arm B` vs `v7.0`/`v6.0`)**: **`v9.0.0`** / current `main` uses the **`v9.0` schema (`dims=2448`, `GLOBAL_FEAT_DIM=144`)** (supporting `v9`, `v10` dual-schema, and `v11 Arm B` `Plain Core-32/Ctx-64` checkpoints; matching [`weights/v9.0-gi7.3-bw-d384-l8-final-2157m`](https://github.com/piovium/retaim-invokation/releases/tag/weights/v9.0-gi7.3-bw-d384-l8-final-2157m)) and fails closed on `2436`-dim checkpoints. To serve **`weights/v7.0-gi7.3-bw-d384-l6-final-1317m`** or `v6.0`, use the prebuilt [`v8.9-koth-live`](https://github.com/piovium/retaim-invokation/releases/tag/v8.9-koth-live) (`832ccd1`) binaries or `git checkout v8.9-koth-live`.

Training runs exclusively in `train/` (PyTorch CUDA). `retaim-ai` handles inference, search, evaluation, arena benchmarking, and live KOTH serving:
```bash
# Evaluate raw policy + Gumbel SO-ISMCTS (8 determinized worlds x 32 sims = 256 sims)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- eval \
  --checkpoint checkpoints/pt_bw_v9_deep_l8_final.ema.safetensors \
  --games 32 --search-worlds 8 --search-sims 32

# Play live on genius-invokation/packages/server with low-latency AMX + Gumbel SO-ISMCTS (`--search-worlds` 1..=32)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features amx -- bot \
  --server https://play.piovium.org --name "Retaim v9" \
  --checkpoint checkpoints/pt_bw_v9_deep_l8_final.ema.safetensors --loop \
  --search-worlds 32 --search-sims 128 --search-max-actions 16

# Immutable single-weight dynamic-slot King-of-the-Hill ("擂台") server: defends title on WIN (🔥N), auto-blinds & keeps on forfeit at streak >= 6 (global cap 4 across processes), supports --max-rooms / --caps-file / --forge-decks
RUSTFLAGS="-C target-cpu=native" cargo run --release -p retaim-ai \
  --no-default-features --features metal -- koth --native-metal --slots 1..10 \
  --checkpoint checkpoints/pt_bw_v9_deep_l8_final.ema.safetensors \
  --tag v9-final --streak-blind-threshold 6 --max-blind-box-rooms 4 \
  --mps-prior-weight 0.5 --mps-prior-path runs/mps_prior_v2.bin \
  --search-worlds 32 --search-sims 128 --search-max-actions 16   # overrides default 24; mps_prior_v2.bin is local/gitignored (auto-default: runs/mps_prior_chi8.bin)
```

For unattended macOS production hosting with `PPID=1` isolation, `caffeinate -ims` sleep prevention, and zero-downtime blue-green cutovers (`org.piovium.retaim.koth-{blue,green}` + [`scripts/koth_launch.sh`](./scripts/koth_launch.sh)), see [docs/KOTH_LAUNCHD.md](./docs/KOTH_LAUNCHD.md).

### 3. GCP Spot Blackwell (`g4-standard-48` — PyTorch >=2.7 / 2.9+ `cu128` + Zero-Copy PyO3 Rust Env)
```bash
# Provision isolated Python 3.12 + uv (via train/mise.toml) + compile `crates/retaim-py` + verify <1e-4 parity with Rust (v6, v7 & v9)
cd train && mise install && RUSTFLAGS="-C target-cpu=native" uv sync
uv run python -m retaim_train.verify_parity --retaim-ai ../target/release/retaim-ai --arch v9 --layers 8

# Train v9-Deep (blackwell-v9-deep, Arm B locked, WSD LR schedule)
uv run python -m retaim_train.train --preset blackwell-v9-deep \
  --target-updates 7630 --save ../checkpoints/pt_bw_v9_deep_l8

# Or train a quick d=256 community run and export .safetensors
uv run python -m retaim_train.train --preset blackwell --decks decks/community.toml \
  --optimizer muon --updates 2000 --save ../checkpoints/pt_bw_d256_muon
```

### 4. CPU Smoke Test, Heuristic Server Bot & Pre-Built Releases
```bash
# Fast CPU smoke test (PyTorch trainer)
cd train && uv run python -m retaim_train.train --preset cpu --updates 10

# Zero-ML heuristic bot (omit --room to create a room; pass --room <ID> to join)
cargo run --release -p retaim-ai -- bot \
  --server http://127.0.0.1:3000 --heuristic --name RetaimHeuristic
```

Pre-built release binaries for 6 targets (`macos-arm64-{amx,metal}`, `linux-x86_64-{flex,wgpu}`, `windows-x86_64-{flex,wgpu}`) are built automatically by [`.github/workflows/release.yml`](./.github/workflows/release.yml) on `v*` / `model/*` tags or manual `workflow_dispatch`.

---

## Development, Submodule Sync & Verification

```bash
# Clone with pinned upstream genius-invokation submodule & install pinned toolchain
git clone --recursive https://github.com/piovium/retaim-invokation.git
mise install

# Run all pure-Rust checks (fmt, clippy -D warnings, all workspace tests, check-spdx, check-agents, codegen --check, UPSTREAM.toml & all decks/*.toml)
mise run verify      # or: cargo xtask verify

# Run Python trainer checks (retaim-py fmt/clippy + ruff + CPU unit tests)
mise run verify-py

# Typecheck & run TypeScript compiler, set-cover, and dual-arena unit tests
mise run typecheck
mise run test-ts

# Sync to a newer vendor/genius-invokation commit (copies protos, regenerates v2 tables, checks decks)
mise run sync

# Run full multi-layer TS oracle parity + Layer 4 / 4.5 Protobuf Wire E2E (requires built submodule)
pnpm --dir vendor/genius-invokation install --frozen-lockfile
pnpm --dir vendor/genius-invokation --filter @gi-tcg/core... --filter @gi-tcg/data... build
mise run parity
mise run e2e
mise run bridge-parity
mise run bridge-hidden
mise run bridge-set-cover
```

---

## Acknowledgements

Retaim Invokation would not be possible without the help, work, and feedback of the Genius Invokation TCG community:

- **Core Simulator (`piovium/genius-invokation`)**: Special thanks to **谷雨同学** ([@guyutongxue](https://github.com/guyutongxue)) and **橘远是真的** ([@CherryC9H13N](https://github.com/CherryC9H13N)) of Piovium for building the TypeScript Genius Invokation TCG simulator [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) that powers our AOT `.gts` compilation, 4-layer parity verification, and live server protocol.
- **RL Architecture & Training Advice**: Thanks to **Can Chang** ([@cititude](https://github.com/cititude)) for insightful RL architecture review and suggestions (including 1vN focus-deck training, entity-slot truncation analysis, and unified character-entity ordering).
- **Curated Deck Pools**:
  - **橘远是真的** ([@CherryC9H13N](https://github.com/CherryC9H13N), Piovium) for curating and sharing the multi-source tiered S/A/D deck dataset powering `decks/universal.toml` (11,260 verified decks covering 149/149 starting characters and 493/493 action cards).
  - **严傀** ([Bilibili](https://space.bilibili.com/287866398)) for curating top GI v7.3 competitive meta decks (莉邪, 月绽放, 卡维, 冰草, 冻结).
  - **就是艺术派大星** ([米游社](https://www.miyoushe.com/ys/accountCenter/postList?id=359009211)) for sharing his multi-version pre-built deck collection and strategy guides (v5.2–v7.3).
- **Community Theory & Strategy Guides (MiYoShe)**: Thanks to **祝每个看到我的人幸福** ([米游社](https://www.miyoushe.com/ys/accountCenter/postList?id=390220590), [resource & card taxonomy](https://www.miyoushe.com/ys/article/80467531)), **黑塔女士全肯定BOT4** ([米游社](https://www.miyoushe.com/ys/accountCenter/postList?id=336551432), [double-Hydro deckbuilding](https://www.miyoushe.com/ys/article/80453624)), **红茶咖啡管够** ([米游社](https://www.miyoushe.com/ys/accountCenter/postList?id=233680190), [Lunar-Bloom](https://www.miyoushe.com/ys/article/78910050) / [Lunar-Charged](https://www.miyoushe.com/ys/article/78439751)), **Rosales** ([米游社](https://www.miyoushe.com/ys/accountCenter/postList?id=229724891), [Skirk-Chasca-Dahlia](https://www.miyoushe.com/ys/article/78237353)), **moemura** ([米游社](https://www.miyoushe.com/ys/accountCenter/postList?id=160289161), advanced mindset series: [cost](https://www.miyoushe.com/ys/article/32921866) / [action](https://www.miyoushe.com/ys/article/32934723) / [investment](https://www.miyoushe.com/ys/article/32952239)), and **用心印象1** ([米游社](https://www.miyoushe.com/ys/accountCenter/postList?id=301295872), [high-level mindgames review](https://www.miyoushe.com/ys/article/34735184)) for public strategy and theory articles consulted during our live-match divergence audits.
- **Global Tournament Archives & Strategy Essays**: Thanks to [**summoners.top**](https://summoners.top) (public archive of 127 cross-region tournaments, v3.7–v6.3, providing the longitudinal `51.46%` first-player baseline across 4,926 games), [**Keqing Mains TCG**](https://cards.keqingmains.com) & **Ponta** (HoYoLAB *Meta Circle* framework), and Japanese `note.com` contributors **でぃお** ([スリッパ構築論](https://note.com/dio_gen5hin_5ky/n/ncdb1c2e7e212)), **トンビ** ([deckbuilding principles](https://note.com/kokokokotonbi12/n/n7d11453f57f6) / [common mistakes](https://note.com/kokokokotonbi12/n/n5b83ddef32d2)), and **fizzy** ([7.0 meta notes](https://note.com/llfizzy/n/n61cbe21bda1b) / [CTG2024 analysis](https://note.com/llfizzy/n/nf776dfa715c1)) for public essays and benchmarks informing our DeckForge seat/horizon diagnostics and `v8` calibration checks.
- **King-of-the-Hill (KOTH) Live Arena Mode**: Thanks to **枫番手** for proposing the defend-the-title ("擂台") + opponent-deck-swap live gameplay mode (now built directly into `retaim-ai koth`), curating the 56-character single-glyph room-title alias table, and extensive live playtesting.
- **Live Playtesting & Feedback**: Thanks to **飞翔的蒲公英** ([@nana-nahida](https://github.com/nana-nahida)), **橘远是真的** ([@CherryC9H13N](https://github.com/CherryC9H13N)), **[@Meowrium](https://github.com/Meowrium)**, **自古二楼君** ([Bilibili](https://space.bilibili.com/8322668)), **严傀**, **就是艺术派大星**, and all fellow community players who battled the AI live and provided invaluable replays and feedback.
- **Project Name**: Thanks to **taim** ([@Taimevraiment](https://github.com/Taimevraiment)) for inspiring the name "Retaim".
- **AI Engineering Collaborator**: **Antigravity (Google DeepMind)** for collaborating on the v2 GTS AOT compiler, v4.0/v5.0 Compact Core-32 + Context-64 Hybrid Transformer + PyTorch Blackwell RL stack, 4-layer zero-diff parity harness, live server integration, and engineering roadmap.
