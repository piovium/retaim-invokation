---
name: gpu-experiment-gate
description: Lightweight cost-gate, WSD/VRAM pre-flight, watchdog, and clean teardown checklist before launching any paid cloud GPU training or probe run.
---

# GPU Experiment Gate

1. **Cost ladder**: Run `$0` local gates first (unit tests, `diag-v12`, paired Arena) and a `< $15` Python-only 1-factor probe before porting new modules/schemas to Burn/Metal.
2. **Pre-flight**:
   - Check `docs/EMPIRICAL_LEDGER.md` and pass `mise run verify && mise run verify-py`.
   - Confirm no duplicate VM is running via live `gcloud compute instances list`.
   - Use single-GPU Spot unless explicitly overridden; always pass **both** `--stop-at-update` and `--target-updates` (WSD cooldown parity), and run a `u1..u5` VRAM smoke check.
   - Note the active Spot VM in the active tracking GitHub Issue and schedule a recurring `CronExpression` watchdog (`*/30 * * * *`) for runs expected `> 15m` (kill superseded crons first).
3. **Teardown**:
   - Pull artifacts, verify checksums, and run Burn CPU FP32 `verify-parity` (`< 1e-4`).
   - Delete VM and verify `0` instances / `0` orphan boot disks / `0` idle NAT routers (`$0.00/hr`).
   - Kill the watchdog cron and record the verdict (`KEEP`/`DROP`/`SPLIT`) in `docs/EMPIRICAL_LEDGER.md`.
