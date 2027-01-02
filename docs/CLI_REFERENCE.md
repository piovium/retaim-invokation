# Retaim Invokation CLI Reference

Detailed flag catalog moved from `AGENTS.md §3` to keep the root agent handbook well below the `20,000 B` gate.

## `retaim-ai` Subcommands

Training is 100% PyTorch CUDA in `train/`; invoking `retaim-ai train` exits non-zero.

```bash
cargo run --release -p retaim-ai [BACKEND_FLAGS] -- <eval|bot|bot-service|koth|arena|stdio-bot|verify-parity|analyze|puzzle-mine|eval-replays|diag-v12> [OPTIONS]
```

- **Presets**: `m4` (`128/4/3`), `m4-pro` (`192/6/4`), `l4` (`256/8/4`), `cpu` (`64/4/2`). Arch flags (`--d-model`, `--heads`, `--layers`, `--ffn-mult`, `--actor-h3-blocks`, `--critic-h3-blocks`, `--relu-sq`) auto-load from `.safetensors` and fail fast on mismatch.
- **Shared search flags**: SSOT in [../schema/model_spec.toml](../schema/model_spec.toml) → `crates/retaim-search/src/generated_cli.rs`. Optional env `RETAIM_LIVE_META_OVERLAY=<path.toml>` hot-reloads sanitized deck priors (60s mtime) without mutating tracked `decks/live_meta.toml`.
- **`bot-service`** (Official Bot API + KOTH + Blue-Green; see [BOT_SERVICE_OPS.md](./BOT_SERVICE_OPS.md)):
  - `--bot-id <u64>`, `--api-key-file <path>` (or `--api-key` / `RETAIM_BOT_API_KEY`), `--checkpoint <path>` (or `--heuristic`), `--server <url>`, `--profile-id <id>`, `--decks <pool>`, `--deck-code <68-char>`, `--no-custom-deck`, `--variants <id:name:worlds:sims:max_actions,...>`, `--max-rooms <n>`, `--fast-leaf-ckpt`, `--preset`, `--precision`, `--native-metal`, `--tag`, `--runs-dir` (default `runs`), `--no-match-logs`.
  - KOTH mode (`--koth-slots <spec>`): `--koth-dir`, `--koth-variants <id,...>`, `--koth-sort <streak|slot>`, `--koth-seed-deck`, `--forge-decks <toml>`, `--max-dup-trios <n>`, `--refresh-stale-forge`, `--names-json`, `--share-id-json`, `--live-config-file <path.json>`. Instant-forfeit swaps are permanently disabled (`keep_forfeit = true`).
- **`eval`**: `--preset`, `--decks`, `--checkpoint`, `--fast-leaf-ckpt`, `--precision <f16|bf16|f32>`, `--native-metal`, `--games 32`, search/arch flags (`8/0/8`).
- **`bot`**: `--preset`, `--server`, `--room`, `--name`, `--deck-code`, `--decks`, `--checkpoint`, `--fast-leaf-ckpt`, `--precision`, `--native-metal`, `--heuristic`, `--private` (also sets `watchable: false`), `--loop`, `--duration-mins`, `--log-dir`, `--no-match-logs`, search/arch flags (`8/0/12`).
- **`arena`**: `--preset`, `--ckpt-{a,b}`, `--fast-leaf-ckpt-{a,b}`, `--decks{,-a,-b}` (`v7.3`), `--games 64`, `--workers 1`, `--seed 42`, `--precision`, `--native-metal`, `--no-ledger`, `--raw-tactical-{a,b}`, `--legacy-search-{a,b}`, `--c-puct`, `--deadline-ms`, `--roll-dice-count 8`, `--out`, per-side search/arch flags (`-{a,b}`, `16/0/16`). Reports `paired_score_ci_95` / `paired_elo_ci_95`.
- **`stdio-bot`**: JSON-RPC stdio player for cross-version `ts/src/e2e_proto/dual_arena.ts` (`--checkpoint`, `--preset`, `--precision`, `--native-metal`, `--heuristic`, `--raw-tactical`, `--legacy-search`, `--c-puct`, `--deadline-ms`, `--threads`, `--seed 42`, search/arch flags `16/0/16`).
- **`koth`** *(DEPRECATED legacy guest-room server; use `bot-service`)*: see `retaim-ai koth --help` and [KOTH_LAUNCHD.md](./KOTH_LAUNCHD.md).
- **`verify-parity`**: `--checkpoint <model.safetensors> --golden <golden.safetensors> [--precision <f16|bf16|f32>] [--native-metal] [--tol 1e-4]` (`--native-metal` requires `--precision f16`, default `--tol 2e-2`).
- **`analyze`**: `<replay.json> [--checkpoint <path>] [--native-metal] [--precision] [--blunder-thresh 0.15] [--max-lethal-depth 9] [--out <json>]`.
- **`puzzle-mine`**: `<file_or_dir> [--min-plies 2] [--max-plies 9] [--max-files 200] [--missed-only] [--out <jsonl>] [--md-out <md>] [--names-json <CHS/names.json>]` (pure-CPU multi-ply forced-lethal miner, PII-stripped).
- **`eval-replays`**: `<file_or_dir> --checkpoint <path> [--native-metal] [--precision] [--max-files 200] [--min-round 1] [--date-from <YYYYMMDD>] [--oldest-first] [--out <json>]` (reports Brier/BSS/log-loss/10-bin ECE, unique-match top-1/top-3, round-ending `DeclareEnd`, `phase_counts`/`phases` breakdown, plus `r1_2_behind` & `r5p` calibration slices).
- **`diag-v12`**: `[--checkpoint <path>] [--precision <f16|bf16|f32>] [--worlds 8] [--sims 16] [--out <json>]` (250-state `D1–D8` behavioral suite; also `mise run diag-v12`).

## PyTorch Trainer & Strategy Scripts (`train/`)

```bash
cd train && mise install && uv sync
uv run python -m retaim_train.verify_parity --retaim-ai ../target/release/retaim-ai --arch v9 --v11-arm-b --layers 8
uv run python -m retaim_train.train --preset blackwell-v11-deep --save ../checkpoints/pt_bw_v11_deep_l8
```

- **Key Presets**: `cpu`, `l4`, `blackwell{,-384,-384-l6,-512,-v6,-v7,-v8,-v8-unified}`, `blackwell-v9-{fast,base,deep}`, **`blackwell-v11-deep`** (`Exp 11.2 Arm B`: Plain Core-32/Ctx-64, `use_peri_ln=False`, `10,300u` `2.7B`, zero-sync `sliced-soap`, `wsd`, 4 orthogonal Batch-B hygiene flags).
- **`train/scripts/{forge_v9,forge_ultimate,forge_v12,card_grounding}.py`**: CRN-batched `SQRE` + `PyMpsPrior` deck evolution & restart-safe Blackwell orchestrator with v7.3 card grounding.
- **`train/scripts/conquest.py`**: Bo3/Bo5 Ban-1 Conquest DP & Double-Oracle Nash (`--games-per-pair 64`, `--eb-shrink-k`, `--field-regret`, Pareto counter-preserving truncation).
- **`train/scripts/deck_forge.py`**: Mode 1 `refine` (Day-0 `+3.0 pp` gate) & Mode 2 `build` (from-scratch builder using `native.singleton_card_ids()`).
- **`train/scripts/blind_exit_v8.py`**: Phase B3 blind `SoTree` ExIt via `PyBatchBlindSearch`.
