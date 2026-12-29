# AGENTS.md — Retaim Invokation Agent Handbook

Authoritative operational guide for AI agents and engineers working on **Retaim Invokation**. Keep this file `< 20,000 B` so `<user_rules>` never truncates it.

## 1. Repository Overview

- **Stack**: Pure Rust (`edition = 2024`, Rust `1.100.1`), TypeScript AOT compiler & oracle harness (`ts/`, Node `26.15.1`, pnpm `12.30.1`) pinned in [mise.toml](./mise.toml), plus an **isolated optional PyTorch >=2.7 (2.9+ Blackwell) trainer** (`train/` + `crates/retaim-py/`, `python 3.12` + `uv 0.11` in [train/mise.toml](./train/mise.toml), excluded from root Cargo workspace so core CI and 6-target releases stay 100% pure Rust).
- **Training vs Serving**: Training runs exclusively in `train/` (PyTorch `cu128` + `torch.compile` + zero-copy GIL-free `PyO3`, exporting FP32 `.safetensors` with fail-closed `__metadata__`). Serving/search/eval/arena/koth/verify-parity runs in **Burn 0.22.1 + CubeCL** (no `burn/autodiff`, no `burn/optim`, no `retaim-ai train`), loading `.safetensors` via `SafetensorsStore` + `PyTorchToBurnAdapter` (`verify-parity < 1e-4`).
- **License**: **AGPL-3.0-or-later**. Every `.rs`, `.ts`, and `.py` file MUST start with the SPDX header (`//` or `#`).
- **Server Compatibility**: Guest client to [`piovium/genius-invokation`](https://github.com/piovium/genius-invokation) `packages/server` (`/api/rooms`, SSE, Base64 Protobuf) with zero server changes. Never modify tracked files in `vendor/genius-invokation`.

### Workspace Layout

| Crate / Dir | Responsibility | Key Entry Points |
| --- | --- | --- |
| `ts/src/compiler/` | Real-AST `.gts` → Rust AOT compiler (157 chars, 1,220 entities, 3,521 skills, 13 ext, 391 `$` queries, 806 filters, 2,267 hooks, `static_sem{_v9,_v10}.bin`, `gts_bus{_v9,_v10}.bin`, `gts_ir_tokens.bin`) | `export_gts_ir.ts`, `op_semantics.ts`, `emit_registry.ts`, `emit_hooks.ts`, `analyze_semantics.ts`, `emit_gts_ir_tokens.ts` |
| `crates/retaim-build-info` | Pure-Rust build provenance (`git_sha`, `build_utc`) | `src/lib.rs`, `build.rs` |
| `crates/retaim-core` | Pure-Rust `v2` EventBatch micro-kernel (`GameV2`, `ContStack`, zero per-card `official_id ==` hacks, zero-alloc `legal_actions_into` & `clone_into`), 122-action 5-bank bijection (`MAX_LEGAL_ACTIONS = 80`), L1d LUT (`<= 21 KiB`) 96-token Core-32+Context-64 encoder (`ACTOR_OBS_DIM = 2448`, `GLOBAL_FEAT_DIM = 144`, `DENSE_VOCAB_SIZE = 5400`, `VOCAB_SIZE = 8192`), 32 frozen threat buckets, share-code codec, 9 TOML pools (`23,788` decks incl. `cold_96.toml`) + `mutate_deck` | `src/v2/`, `src/action.rs`, `src/encoder.rs`, `src/deck_pool.rs`, `src/share_code.rs`, `src/search.rs` |
| `crates/retaim-proto` | Compiled `proto/*.proto` (`prost` + vendored `protoc`), HTTP+SSE `ServerBotClient`, `RoomCleanupHandle`, `fetch_game_log`, `dice_opt.rs`, two-pass `ShadowSession` delta reconstructor (`0.0 ULP` parity), `proto_stdio_bot` | `src/bridge.rs`, `src/client.rs`, `src/session.rs`, `src/dice_opt.rs`, `examples/proto_stdio_bot.rs` |
| `crates/retaim-search` | Zero-Burn/Proto search: `SearchEvaluator`, `generated_cli` (SSOT `schema/model_spec.toml`), `opp_card_prior.rs` (`OT Tech-Swap` + EB + `RETAIM_LIVE_META_OVERLAY` 60s hot-reload), `mps_prior.rs`, `MatchEvalCache`, `SearchExitTarget`, `find_forced_lethal_line`, Gumbel SO-ISMCTS + blind Bayesian det + `depth=3` opp-lethal guard + `9-ply` POR+CDCL lethal DFS | `src/evaluator.rs`, `src/generated_cli.rs`, `src/opp_card_prior.rs`, `src/mps_prior.rs`, `src/search_nn.rs` |
| `crates/retaim-infer-metal` | Native Apple Silicon Metal inference (FP16 weights/arena, zero Burn dispatch, auto-dispatches `v6`/`v7`/`v9`/`v10`/`v11 Arm B` `MetalRetaimV9`) | `src/engine.rs`, `src/weights.rs`, `src/model_v6.rs`, `src/model_v7.rs`, `src/model_v9.rs` |
| `crates/retaim-env` | Zero-`burn` shared RL env (`RustBatchEnv`, L1d BF16 packing), `piovium/retaim-sdk` git-dep `GameV2` adapter (`sdk_adapter.rs`, `cargo xtask update-sdk`), deck resolver, exact alternating-turn `mg_gae` / `z_targets` / KataGo EOR / HL-Gauss 31-bin targets | `src/vec_env.rs`, `src/rl_targets.rs`, `src/sdk_adapter.rs`, `src/decks.rs` |
| `crates/retaim-py` | Excluded PyO3 (`abi3-py311`) extension exposing GIL-free `PyBatchEnv`, `PyBatchBlindSearch`, `PyMpsPrior`, `compute_gae_eor_hl_targets_ptrs`, share-code/legality helpers (`singleton_card_ids`, `encode_share_code_strict`), static LUTs | `src/lib.rs`, `src/blind_search.rs`, `src/mps_py.rs`, `Cargo.toml` |
| `train/` | `uv`+`maturin` PyTorch >=2.7 (2.9+ Blackwell) trainer (`model.py` v6, `model_v7.py`, `model_v9.py` v9-Base/Deep, `pfsp.py`, `deferred_mc.py`, `health_gate.py`, `cuda_arena.py`, `sliced_muon.py`, `sliced_soap.py`, `verify_parity.py`), `scripts/{forge_v9,forge_ultimate,card_grounding,fast_val_v9,rebake_gts_ir,blind_exit_v8,conquest,deck_forge}.py`, `tests/` | `train/pyproject.toml`, `train/mise.toml`, `train/retaim_train/`, `train/scripts/` |
| `crates/retaim-ai` | Pure-inference Burn 0.22 + native Metal `v6`/`v7`/`v9`/`v10`/`v11 Arm B` (`--native-metal`), fail-closed `SafetensorsStore` + `verify-parity`, `SerializedLog -> GameV2` hydrator (`analyze`, `puzzle-mine`, `eval-replays`), `diag-v12`, `arena`, `stdio-bot`, immutable single-weight dynamic-slot `koth` (Option B-Lite, cap-4 blind-box `flock`) | `src/main.rs`, `src/model.rs`, `src/model_v7.rs`, `src/model_v9.rs`, `src/checkpoint.rs`, `src/inference.rs`, `src/arena.rs`, `src/stdio_bot.rs`, `src/koth.rs`, `src/replay.rs`, `src/diag_v12.rs` |
| `crates/retaim-bench` | Raw + encoded rollout benchmark & `Search(d=2)` sanity check | `src/main.rs` |
| `crates/retaim-diff` | Zero-ignored-fields parity harness: `v2-upstream` (`189/189` Vitest traces) & `v2-fuzz` (`--real-dice`, `--always-omni`) | `src/main.rs`, `src/v2_diff.rs`, `tests/diff_parity.rs` |
| `crates/xtask` | Automation (`verify` incl. `check-spdx`, `check-agents`, `codegen --check`, `codegen`, `ladder`, `ingest-live`, `check-upstream`, `check-decks`, `import-manifest`, `regen-share-ids`, `update-sdk`, `sync [--apply]`) | `src/main.rs`, `src/ladder.rs`, `src/ingest_live.rs`, `schema/model_spec.toml` |
| `ts/` | Canonical JSON serializer, Vitest capture, strict TS oracle worker, Layer 4/4.5 E2E & cross-version `dual_arena.ts` | `ts/src/canonical.ts`, `ts/src/capture/`, `ts/src/oracle/worker.ts`, `ts/src/e2e_proto/{run_e2e,dual_arena}.ts` |

---

## 2. Selecting the Compute Backend

`crates/retaim-ai/Cargo.toml` defaults to `flex` (CPU). Always pass `--no-default-features --features <backend>` for GPU/AMX:

| Target Hardware | Cargo Flags | Notes |
| --- | --- | --- |
| CPU (debug / smoke) | *(default)* or `--features flex` | Burn Flex SIMD CPU |
| Apple Silicon Metal | `--no-default-features --features metal` | Add runtime `--native-metal` for zero-Burn-dispatch FP16 (`retaim-infer-metal`) |
| Apple Silicon AMX | `--no-default-features --features amx` | Low-latency single-room bot/search |
| NVIDIA CUDA | `--no-default-features --features cuda` | Inference Split-K, default BF16 (training runs in `train/`) |
| Vulkan / WebGPU | `--no-default-features --features wgpu` | Cross-platform GPU |

Always build/run inference & benchmarks with `--release` (or `--profile release-fast` for quick iteration).

---

## 3. Exact CLI Reference

Training is 100% PyTorch CUDA in `train/`; invoking `retaim-ai train` exits non-zero.

```bash
cargo run --release -p retaim-ai [BACKEND_FLAGS] -- <eval|bot|koth|arena|stdio-bot|verify-parity|analyze|puzzle-mine|eval-replays|diag-v12> [OPTIONS]
```

- **Presets**: `m4` (`128/4/3`), `m4-pro` (`192/6/4`), `l4` (`256/8/4`), `cpu` (`64/4/2`). Arch flags (`--d-model`, `--heads`, `--layers`, `--ffn-mult`, `--actor-h3-blocks`, `--critic-h3-blocks`, `--relu-sq`) auto-load from `.safetensors` and fail fast on mismatch.
- **Shared search flags**: SSOT in [schema/model_spec.toml](./schema/model_spec.toml) → `crates/retaim-search/src/generated_cli.rs` (see `schema/model_spec.toml` or `retaim-ai koth --help`; only `koth` supports `--help`). Optional env `RETAIM_LIVE_META_OVERLAY=<path.toml>` hot-reloads sanitized deck priors (60s mtime) without mutating tracked `decks/live_meta.toml`.
- `eval`: `--preset`, `--decks`, `--checkpoint`, `--fast-leaf-ckpt`, `--precision <f16|bf16|f32>`, `--native-metal`, `--games 32`, search/arch flags (`8/0/8`).
- `bot`: `--preset`, `--server`, `--room`, `--name`, `--deck-code`, `--decks`, `--checkpoint`, `--fast-leaf-ckpt`, `--precision`, `--native-metal`, `--heuristic`, `--private` (also sets `watchable: false`), `--loop`, `--duration-mins`, `--log-dir`, `--no-match-logs`, search/arch flags (`8/0/12`).
- `arena`: `--preset`, `--ckpt-{a,b}`, `--fast-leaf-ckpt-{a,b}`, `--decks{,-a,-b}` (`v7.3`), `--games 64`, `--workers 1`, `--seed 42`, `--precision`, `--native-metal`, `--no-ledger`, `--raw-tactical-{a,b}`, `--legacy-search-{a,b}`, `--c-puct`, `--deadline-ms`, `--roll-dice-count 8`, `--out`, per-side search/arch flags (`-{a,b}`, `16/0/16`). Reports `paired_score_ci_95` / `paired_elo_ci_95`.
- `stdio-bot`: JSON-RPC stdio player for cross-version `ts/src/e2e_proto/dual_arena.ts` (`--checkpoint`, `--preset`, `--precision`, `--native-metal`, `--heuristic`, `--raw-tactical`, `--legacy-search`, `--c-puct`, `--deadline-ms`, `--threads`, `--seed 42`, search/arch flags `16/0/16`).
- `koth` (immutable single-weight dynamic-slot server; hot-reload removed; macOS blue-green `launchd` ops in `scripts/koth_launch.sh` & [docs/KOTH_LAUNCHD.md](./docs/KOTH_LAUNCHD.md)): `--preset`, `--slots`, `--slot`, `--max-rooms`, `--caps-file`, `--instance`, `--keep-alive-at-zero`, `--checkpoint`, `--checkpoint-template`, `--fast-leaf-ckpt`, `--tag`, `--deck-code`, `--deck-label`, `--server`, `--runs-dir`, `--search-worlds 32`, `--search-sims 128`, `--search-max-actions 24`, `--precision`, `--native-metal`, `--hide-deck`, `--hide-deck-slots`, `--reveal-deck`, `--streak-blind-threshold 6`, `--max-blind-box-rooms 4`, `--keep-forfeit`, `--forge-decks`, `--max-dup-trios 1`, `--names-json`, `--share-id-json`, search flags.
- `verify-parity`: `--checkpoint <model.safetensors> --golden <golden.safetensors> [--precision <f16|bf16|f32>] [--native-metal] [--tol 1e-4]` (`--native-metal` requires `--precision f16`, default `--tol 2e-2`).
- `analyze`: `<replay.json> [--checkpoint <path>] [--native-metal] [--precision] [--blunder-thresh 0.15] [--max-lethal-depth 9] [--out <json>]`.
- `puzzle-mine`: `<file_or_dir> [--min-plies 2] [--max-plies 9] [--max-files 200] [--missed-only] [--out <jsonl>] [--md-out <md>] [--names-json <CHS/names.json>]` (pure-CPU multi-ply forced-lethal miner, PII-stripped).
- `eval-replays`: `<file_or_dir> --checkpoint <path> [--native-metal] [--precision] [--max-files 200] [--min-round 1] [--date-from <YYYYMMDD>] [--oldest-first] [--out <json>]` (reports Brier/BSS/log-loss/10-bin ECE, unique-match top-1/top-3, round-ending `DeclareEnd`, `phase_counts`/`phases` breakdown, plus `r1_2_behind` & `r5p` calibration slices).
- `diag-v12`: `[--checkpoint <path>] [--precision <f16|bf16|f32>] [--worlds 8] [--sims 16] [--out <json>]` (250-state `D1–D8` behavioral suite; also `mise run diag-v12`).

### PyTorch Trainer & Strategy Scripts (`train/`)
```bash
cd train && mise install && uv sync
uv run python -m retaim_train.verify_parity --retaim-ai ../target/release/retaim-ai --arch v9 --layers 8
uv run python -m retaim_train.train --preset blackwell-v9-deep --save ../checkpoints/pt_bw_v9_deep_l8
```
- **Key Presets**: `cpu`, `l4`, `blackwell{,-384,-384-l6,-512,-v6,-v7,-v8,-v8-unified}`, `blackwell-v9-{fast,base,deep}` (`M3.2 Arm B`: `use_gts_ir_net=False`, `use_block_attnres=False`), `blackwell-v10-*`, **`blackwell-v11-deep`** (`Exp 11.2 Arm B`: Plain Core-32/Ctx-64, `use_peri_ln=False`, `10,300u` `2.7B`, zero-sync `sliced-soap`, `wsd`, 4 orthogonal Batch-B hygiene flags). Use `--help` for full flag list.
- **`train/scripts/{forge_v9,forge_ultimate,card_grounding}.py`**: CRN-batched `SQRE` + `PyMpsPrior` deck evolution & restart-safe Blackwell orchestrator (Stages 1A→2B) with v7.3 card grounding.
- **`train/scripts/conquest.py`**: Bo3/Bo5 Ban-1 Conquest DP & Double-Oracle Nash (`--games-per-pair 64`, `--eb-shrink-k`, `--field-regret`, Pareto counter-preserving truncation).
- **`train/scripts/deck_forge.py`**: Mode 1 `refine` (Day-0 `+3.0 pp` gate) & Mode 2 `build` (from-scratch builder using `native.singleton_card_ids()`, reporting `seat_0_wr`/`seat_1_wr`/`mean_round`).
- **`train/scripts/blind_exit_v8.py`**: Phase B3 blind `SoTree` ExIt via `PyBatchBlindSearch`.

---

## 4. Verification & Upstream Sync Workflows

```bash
# Pure-Rust workspace verify (fmt, clippy -D warnings, tests, check-spdx, check-agents, codegen --check, UPSTREAM.toml, decks/*.toml)
mise run verify          # wraps: cargo xtask verify

# TypeScript typecheck/tests & Python checks (note: cargo test skips Metal GPU tests by default via #[ignore])
mise run typecheck       # wraps: npm --prefix ts run typecheck
mise run test-ts         # wraps: npm --prefix ts test (CI exports target/gts_ir.json + RETAIM_REQUIRE_GTS_IR=1)
mise run verify-py       # wraps: train/mise.toml (retaim-py fmt/clippy + ruff + unittest)

# Multi-layer TS oracle parity + Layer 4/4.5 Live Protobuf Wire E2E (also: bridge-hidden, bridge-set-cover, diag-v12)
mise run parity && mise run e2e && mise run bridge-parity

# Upstream sync (dry-run vs apply)
cargo xtask sync
mise run sync            # wraps: cargo xtask sync --apply
```

Run ignored Metal GPU parity/bench tests in `crates/retaim-infer-metal` **only when live KOTH is stopped**: `cargo test -p retaim-infer-metal -- --ignored`.

---

## 5. Non-Negotiable Core Invariants

1. **Zero per-card special-case hacks in `v2/`**: Never add per-card `official_id == ...` branches in `crates/retaim-core/src/v2/`. Only the 17 universal `commons.gts` mechanic IDs (`common_id`) and the 13 official `Extension` IDs belong in runtime code; all card semantics MUST be compiled from `.gts` via `ts/src/compiler/`.
2. **100.000% zero-ignored-fields parity**: `v2-upstream` (`189/189` official Vitest traces) and `v2-fuzz` (`--real-dice` and `--always-omni`) must pass with `0 failed` and **zero ignored canonical fields**.
3. **Zero heap allocations in RL hot paths & L1d LUT budget**: `legal_actions_into` / `legal_action_bits` / `step_rl` never allocate on the heap; `GameV2::clone_into` copies only active `ContStack` prefixes; `encoder::TOTAL_LUT_BYTES` is compile-time guarded `<= 21 KiB`.
4. **Action-space & encoder train-serve parity**: `ACTION_SPACE_SIZE = 122` (`0..3` switch/choose, `3..7` visible innate skills 0..3, `7..57` play card × 5 target banks, `57..67` tuning, `67` declare end, `68..100` mulligan, `100..116` reroll presets incl. `14=0x00` & `15=alive standby`, `116..121` select card/option, `121` dedicated Technique; `MAX_LEGAL_ACTIONS = 80`). Hand features `[14..19]` carry the compiled 5-bank `target_bank` one-hot for `model.rs`'s 5-bank pointer. `retaim-proto` MUST delegate observation encoding directly to `retaim_core::encoder::encode_actor_features`. NEVER encode `non_initial_played[opp]`, raw non-visible `vars[1..2]` on non-chars, hand `vars`, `SelectCard.kind`, `RerollDice.remaining`, `HISTORY.caused_turn_switch`, or opp `is_fast`.
5. **Zero hidden-info leak**: Opponent `ElementalTuning` discarded card ID is always masked to `0`; `determinize_for_observer` preserves attached cards in their zone and shuffles only unattached opponent hand/pile cards plus own draw pile; live/blind search (`blind_opp_deck: true`) uses rules-legal universal Bayesian determinization driven strictly by `OppDeckEvidence` (`ShadowSession::opp_seen_initial_counts()` + `ShadowSession::opp_known_hand_slots()`) without peeking at hidden opponent hand/pile cards.
6. **100% legal live Protobuf responses**: `mise run e2e` (`12` games) and `mise run bridge-parity` (all `28` v7.3.0 meta & classic decks) must complete with `0 GiTcgIoError` and `0 parity_errors`.
7. **Strict lints & AGPL headers**: `unused_imports = "deny"`, `clippy::all + perf` `-D warnings`, and AGPL-3.0-or-later SPDX header on every `.rs`, `.ts`, and `.py` file.

---

## 6. Research Chronicle & Multi-Agent Handoff

- **SSOT Split**: `AGENTS.md` = static invariants & commands; `ROADMAP.md` = current baseline, active checklists, rejected traps, 1-line Revision Log pointers; **[GitHub Issue #4](https://github.com/piovium/retaim-invokation/issues/4)** = immutable milestone chronicle (`1–3/week`), Master Ledger, Maintainer Baton, TOC; native sub-issues (`#27` unified `v12`, `#20` replay/spectator RFC; `#1–#3, #5–#9, #13–#18, #21–#26` closed) = audits/logs/RFCs. Never duplicate narrative prose across `ROADMAP.md` and `#4`.
- **Cold-Start / Takeover**:
  1. Conflict precedence: **`git HEAD` > live infra (`launchctl` / `gcloud`) > active Wave Issue (`#27`) > `#4` Baton > `ROADMAP.md`**.
  2. Read `ROADMAP.md` and active Issue `#27` (or `#4` body/tail on milestone work). Update `#4` Baton only on **milestone publishing and Spot-VM launch/teardown** — skip per-session claim edits.
- **Publishing a Milestone Entry** (major phase/pivot only):
  1. Post an immutable comment on `#4` using the compact `yaml` template below (`E<N>-C*` claims, `E<N>-H*` dead ends; omit unmeasured fields, never fabricate; tag unverified papers `[UNVERIFIED-AGENT]`). Corrections use `> **Amendment (YYYY-MM-DD, <sha>):**`.
  2. Update Baton, TOC, and Master Ledger via `gh issue edit 4` (`<= 12 KB`; roll over after 25 entries), and add a 1-line pointer (`See #4 Entry #N`) to `ROADMAP.md`.
  3. **Public privacy gate (MANDATORY)**: strip `/Users/`, `/home/`, credentials, internal IPs, player UIDs/`guest-*` IDs, room IDs, local PIDs, and non-consenting opponent handles before posting.
- **Offline / Spot-VM Fallback**: Note any active Spot VM in the active tracking Issue (`#27`) before launch and verify teardown via `gcloud compute instances list`. Never store long-lived GitHub PATs on Spot VMs; if `gh` is unavailable, save drafts to gitignored `runs/chronicle_drafts/YYYYMMDD_<sha>.md`.

### Entry #N Template (`#4` Chronicle)
````markdown
## Entry #N — <Title>
```yaml
entry: N
date_utc: YYYY-MM-DD
commits: <start>..<end>
machine: gcp-blackwell-spot | m4-mac | linux-cpu-dev | mixed
related: []
```
### 1. Summary, Human Steering & Design Reasoning
### 2. Verified Results & Claims (`E<N>-C1`, ...)
### 3. Dead Ends, Falsified Hypotheses (`E<N>-H1`, ...) & Threats to Validity
### 4. Handoff & Next Falsifiable Step
````

## 7. Autonomous Execution & Cost-Gate Contract

1. Reconcile [docs/EMPIRICAL_LEDGER.md](./docs/EMPIRICAL_LEDGER.md) before any `> $10` GPU spend.
2. Require a `< $15` Python-only 1-factor control probe before porting new neural modules to Burn/Metal.
3. Use recurring `CronExpression` watchdogs for remote GPU or `> 15m` subagent runs; kill superseded crons before adding new ones.
4. Before launching paid cloud GPUs or major schema/search pivots, consult the slim skills under `.agents/skills/` (`gpu-experiment-gate`, `red-team-audit`).
