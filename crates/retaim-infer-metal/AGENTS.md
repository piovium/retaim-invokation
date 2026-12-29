# `retaim-infer-metal` Agent Rules (Scoped)

Read this file before modifying `crates/retaim-infer-metal/`. Keep `< 4,000 B` (enforced by `cargo xtask check-agents`).

## Hard Invariants & Red-Team Traps

1. **Live KOTH GPU lock (MANDATORY)**: NEVER run `cargo test -p retaim-infer-metal -- --ignored`, `--native-metal` benchmarks, or `scripts/bench_v11_suite.sh` while any `org.piovium.retaim.koth-*` LaunchAgent has a **numeric PID** in column 1 of `launchctl list` (idle agents show `-`). Use CPU `flex` backend during live service.
2. **16 GiB M4 10-room serving envelope**:
   - `Arm B d=384, h=6, L=8, ffn_mult=2` (`11.35M`, `U_10 ~ 27%` @ `48w×128s`) and `L=10 (3C+5S+10F) ffn_mult=2` (`13.12M`, `U_10 ~ 33%`) fit comfortably under `55%` queueing knee.
   - Defer `L=12` (`U_10 ~ 38–46%` eats live search depth). **REJECT** `d=512/L=8` (`33.7 MiB` FP16 spills SLC, `U_10 ~ 48–58%` hits queueing cliff).
   - Keep `MATCH_EVAL_CACHE_CAP = 57_344` (`160.6 MiB`/10 rooms) and `timer.safe_budget(2.5)` intact (`SSE_IDLE_READ_TIMEOUT = 35 s` on `40 s` Reroll).
3. **Aliased scratch hazard — do NOT hand-wire concurrent encoder blindly**: `MetalRetaimV9` uses `HazardTrackingModeUntracked` over heavily aliased scratch slices (`h_norm`, `head_tmp1/2`, `ctx_b`, `qkv_buf`, `ff_buf1`). `Arm B` has `63` irreducible sequential barriers (only `21/84` removable) — hand-converting to concurrent mode yields only `6–15%` gain with high silent FP16 corruption risk. Prefer zero-race `MAX_METAL_BATCH = 128` batching + cache optimizations first.
4. **Fail-fast CLI parity**: `--native-metal` callers (`eval`, `bot`, `arena`, `koth`, `stdio-bot`) MUST validate `--precision` and all 7 architecture flags identically to Burn.
5. **Cross-crate batch coupling**: Changing `MAX_METAL_BATCH` (`model_v6.rs:35`) requires matching updates in `search_nn.rs` (`MAX_WAVE_LEAVES`), `evaluator.rs`, and `inference.rs`.
6. **Hardcoded `Context` literals**: Parameterizing `Context-64 → 96` touches the 6 `96u`/`64u` literals in `src/shaders/retaim_kernels.metal` (`:1344, 1362, 1541, 1562, 2224, 2256`). Keep `v9` shader behavior backward-compatible.
7. **Zero `layer_schedule_v9` drift**: Adding `L=10` or any non-`8` depth requires updating `layer_schedule_v9` in lockstep across `train/retaim_train/model_v9.py`, `crates/retaim-ai/src/model_v9.rs`, and `src/model_v9.rs`.
