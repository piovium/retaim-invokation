---
name: cold-start-handoff
description: Recovers exact repository, live-serving, cloud-VM, and Wave state on session start, context compaction, or Wave transition, and runs the 5-minute Wave-Boundary Meta-Loop into docs/META_LOG.md.
---

# Cold-Start Handoff & Wave-Boundary Meta-Loop

Activate on cold start/takeover, `>= 2` context compactions in a turn, Wave transitions, or `#4` milestone publishing.

## 1. 1-Turn Batched Recovery Read

Read in parallel:
- `ROADMAP.md`, `docs/EMPIRICAL_LEDGER.md`, `docs/META_LOG.md`
- `git log -n 10 --oneline` and `git status -sb`
- Issue `#26` body (`V12_STATE`) and Issue `#4` body (`BATON`) via `gh issue view`
- Check live infra only if relevant (`launchctl list | grep koth`, `runs/active_vm.json`).

**Conflict precedence**: `git HEAD` > live infra (`launchctl` / `gcloud`) > `#26 V12_STATE` > `#4 Baton` > `ROADMAP.md`.

## 2. Subsystem Rules Check

Before editing any file under `crates/retaim-search/`, `train/`, `crates/retaim-infer-metal/`, or `ts/src/compiler/`, read that directory's local `AGENTS.md`.

## 3. Compaction & Public Privacy Flush

- On `>= 2` context compactions in one turn, post a 10-line checkpoint (`wave, head_sha, files_touched, open_tests, next_exact_cmd`) to Issue `#26`.
- Before ANY `gh issue`/`gh pr`/`gh release` write, verify zero PII (no home paths with username, tokens, private IPs, `guest-*` IDs, concrete room IDs, local PIDs, or non-consenting handles).

## 4. 5-Minute Wave-Boundary Meta-Loop (End of Every Wave)

1. **Harvest**: List every Red-Team catch, CI failure, false alarm, revert, or `>15m`/`>$2` waste in the Wave (or `Clean Wave`).
2. **Classify & Ratchet**: Assign class (`C1-Cite`, `C2-Math/Sizing`, `C3-SiblingMissed`, `C4-SilentDrop/Unwired`, `C5-ExpConfound`, `C6-OpsGuard`, `C7-WastedCycles`) and promote to the highest feasible layer: **`L1 (Compiler/CI)` > `L4 (Hook)` > `L2 (Subdir AGENTS.md)` > `L3 (Skill)`** (`L0` chat memory banned). A 2nd occurrence at `L2`/`L3` MUST promote to `L4`/`L1`.
3. **Prune**: Once promoted to `L1`, delete redundant prose in `L2`/`L3`.
4. **Log**: Append rows + update 4 Wave KPIs in `docs/META_LOG.md` (`<= 100` lines).
5. **Feed forward**: Record **one** concrete process tweak for Wave `k+1` in `#26`'s Wave transition comment.
