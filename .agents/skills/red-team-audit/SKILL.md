---
name: red-team-audit
description: Runs an independent, evidence-first Red-Team audit before >$10 GPU spend, major schema/search/kernel pivots, or milestone reports. Enforces direct source verification, live paper citation checks, empirical ledger reconciliation, and sibling-class sweeps.
---

# Red-Team Audit

Use an independent read-only subagent outside the author's context.

## 4 Core Checks

1. **Direct source & live callsite proof**: Open every cited `file:line`. Confirm the path is reachable and not `#[cfg(test)]`-only, dead, shadowed, or already guarded.
2. **External citation check**: Verify every cited arXiv ID, title, author, year, and actual mechanism via `search_web`. Tag anything unverified `[UNVERIFIED-AGENT]` and drop it from RFCs/Chronicle.
3. **Empirical ledger check**: Read `docs/EMPIRICAL_LEDGER.md` first. Flag any proposal that revives a `DROP` row without new falsifying evidence.
4. **Arithmetic, confounds & sibling sweep**: Double-check byte/FLOP/VRAM math (incl. CPU vs GPU memory domain), experimental confounds (WSD cooldown parity, paired CRN `seed=cfg.seed`, `ALL` vs `ex-Top1Player`), and grep for twin enums/callers of every confirmed bug.

## Output

Return a compact Verdict Table (`CONFIRMED-P0/P1/P2 | CONDITIONAL | DOWNGRADED | FALSE-POSITIVE`) with `file:line` evidence and minimal surgical fixes.
