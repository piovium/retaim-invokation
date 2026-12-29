# `train/` Agent Rules (Scoped)

Read this file before modifying `train/`. Keep `< 4,000 B` (enforced by `cargo xtask check-agents`).

## Hard Invariants & Red-Team Traps

1. **Cost-gate & ledger check**: Reconcile `docs/EMPIRICAL_LEDGER.md` BEFORE any `> $10` GPU spend. Require a `< $15` Python-only 1-factor 2-seed common-prefix probe before porting new modules/schemas to Burn/Metal. Never exceed approved budget caps; keep `runs/active_vm.json` locked while any Spot VM runs.
2. **Locked trunk**: `Exp 11.2 Arm B` Plain Core-32 / Ctx-64 (`--relu-sq`, `use_peri_ln=False`, no `GTS-IR-Net`, no `BlockAttnRes`, no `R0-DeckCompiler`, no `SwiGLU`).
3. **DO NOT re-enable empirically DROPPED changes**:
   - `v10 P1` (`sp_only_value_loss=False`, `iaac_pwin`, `stratify_adv` → `live_meta -20.7` ECE spike);
   - `v10 P3-clean` (`schema=10 + v10_bus` → `-7.9 Elo p=0.0201`);
   - Dense `Isotropic-96` (`-27.6/-51.3 Elo`) or `Packed-Varlen nested_tensor` (`torch.compile` bwd breaks + `1.41×` more FFN tokens than `Arm B`);
   - `--mg-gae` (`-115.3 Elo`) or unvalidated intra-turn `lambda=1.0`;
   - `4–8` upd stale PPG Mini-Reanalyze (loses iso-wall-clock when Rust sim is `1M sps` and GPU bwd is bottleneck);
   - In-loop `Draw-Delta` deck pruning (biased-critic echo chamber), hand-crafted probe-board trunk features, or online PSRO (`-48.5 Elo`).
4. **96 GiB Blackwell VRAM hard wall**: GPU-resident `DeferredMcBuffer` (`_pending` + `_ready`) costs `~4.15 GiB` at `num_envs=2048` (`v9`) and `~5.5–7.6 GiB` in `Context-96`. **NEVER** stack `num_envs=4096` + `mb=32768` + GPU `DeferredMcBuffer` (`~88–93 GiB` OOM cliff).
5. **`SlicedSOAP` `max_precond_dim` & `layer_schedule_v9` traps**:
   - Widening `max_precond_dim` to `2d=768` covers `ffn_mult=2` (`d_ff=768`), but silently drops `ffn_mult=3` (`d_ff=1152`) back to 1-sided SOAP (`1152` QR is `3.375×` slower / `2.25×` VRAM). Pair `SOAP-2d` with `L=10 (3C+5S+10F) ffn_mult=2` instead.
   - `layer_schedule_v9` ONLY special-cases `n_layers == 8`; any `L != 8` silently falls back to `2C` unless an explicit schedule arm is added in PyTorch, Burn, and Metal.
6. **CLI, CRN & Optimizer hygiene**:
   - `--id-dropout` is **PPG-only** (`0.0` in PPO; never let an unused flag weaken `health_gate` KL checks).
   - Keep `champ_arena` on fixed CRN `seed=cfg.seed` (never `seed + done_upd`).
   - Keep `test_cli_flag_wiring.py` green; parameterize `DeferredMcBuffer.max_ready_cap` with `num_envs`.
   - Future Sync-DDP MUST shard `SlicedSOAP` QR by rank + `all_gather` to prevent cross-rank `eigh` sign flips.
