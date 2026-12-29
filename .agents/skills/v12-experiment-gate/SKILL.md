---
name: v12-experiment-gate
description: Enforces the cost-gate ladder, pre-flight verification, active-VM lock, watchdog cron, and clean teardown procedure before launching any v12 probe, benchmark, or paid GCP GPU run.
---

# `v12` Experiment & GPU Cost-Gate Procedure

Activate before designing, launching, or porting any `v12` probe or cloud GPU job.

## 1. Cost-Gate Ladder

1. **`$0` Local Gate first**: Unit tests, `D1–D8` 30-second suite, offline CV (`R² >= 0.15` for card embeddings), paired local Arena (`256g+`).
2. **`< $15` Python-Only 1-Factor Probe**: 2-seed common-prefix forking (`u0 -> u400` shared + forked tails), fixed CRN `seed=cfg.seed`, tested in PyTorch + `retaim-py` **before** porting any new schema/head to Burn/Metal.
3. **Autonomous Reserve Guardrails (SGD 2,000 ≈ USD `$1,480`)**:
   - Single-GPU Spot `g4-standard-48` (`~$2.30/hr`) only; NO multi-GPU or on-demand GPU without explicit user override.
   - Core Wave 0–4 target `~$105–$135` (extension gates capped `~$210`; `force_ask` hook fires if cumulative spend `>= $740`).

## 2. Pre-Flight Checklist (Mandatory Before `gcloud compute instances create`)

1. Reconcile `docs/EMPIRICAL_LEDGER.md` (all `KEEP`/`DROP` rows) and read `train/AGENTS.md`.
2. Verify `mise run verify && mise run verify-py` (incl. `test_cli_flag_wiring.py`) green.
3. Confirm `runs/active_vm.json` is absent or `"status": "deleted"` (no duplicate VM).
4. Check `v12` VRAM budget (`num_envs=2048` if GPU `DeferredMcBuffer` is ON; `u1..u5` smoke check).
5. Always pass explicit `--stop-at-update` AND `--target-updates` (WSD cooldown parity).
6. Record `{vm, zone, budget_cap, stop_at_update}` in `runs/active_vm.json`, Issue `#26` `V12_STATE`, and Issue `#4` Baton (soft-OCC `updatedAt` check).
7. Schedule a recurring `CronExpression` watchdog (`*/30 * * * *`) for any run expected `> 15 min`; kill superseded crons first.

## 3. Clean Teardown & Accounting

1. Pull artifacts, verify checksums, and run Burn CPU FP32 `verify-parity` (`< 1e-4`).
2. Delete Spot VM, confirm boot disk deleted, and verify `0` instances / `0` orphan disks / `0` idle NAT routers (`$0.00/hr`).
3. Update `runs/active_vm.json` (`"status": "deleted"`), increment `runs/v12_spend_usd.json`, clear active VM from `#4` Baton & `#26` `V12_STATE`, and record verdict (`KEEP`/`DROP`/`SPLIT`) in `docs/EMPIRICAL_LEDGER.md`.
4. Kill watchdog cron.
