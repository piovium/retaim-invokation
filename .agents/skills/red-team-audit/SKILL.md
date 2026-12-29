---
name: red-team-audit
description: Runs an orthogonal, evidence-first Red-Team audit before >$10 GPU spend, schema/search/kernel pivots, or Chronicle milestones. Enforces direct source/callsite checks, live arXiv/paper verification, empirical ledger reconciliation, and first-principles arithmetic audits.
---

# Red-Team Audit Protocol

Use independent read-only judge(s) separated by domain (**Code/Systems/Resource** vs. **Theory/Literature/ROI**). Never grade a proposal inside the author's own context.

## Mandatory 6-Point Verification Checklist

1. **Direct source & non-dead callsite proof**: Open every cited `file:line` directly. Verify the code is NOT `#[cfg(test)]`-only, dead, shadowed, or guarded one line earlier before filing a bug.
2. **External citation verification (Zero fabrication)**: Verify **every** cited arXiv ID, title, author, venue, year, and *actual mechanism* via `search_web`. Tag anything unverified `[UNVERIFIED-AGENT]` and reject it from RFCs / `#4` Chronicle. Never stretch LLM GRPO papers to TCG PPO+GAE claims.
3. **Empirical Ledger reconciliation**: Read `docs/EMPIRICAL_LEDGER.md` first. Explicitly flag any proposal that revives a `DROP` row (`P1`, `P3-clean`, `Isotropic-96`, `--mg-gae`, stale PPG replay, online PSRO, `blind_exit_v8`).
4. **First-principles arithmetic & sizing audit**:
   - **Data structures**: Verify `hashbrown` `7/8` load-factor bucket doubling (`65_536 -> 131_072` buckets!).
   - **GPU VRAM stack**: Sum base model + rollout + **both** `DeferredMcBuffer` rings (`_pending` + `_ready`) + activations against `95.6 GiB`.
   - **Speedup claims (`> 1.25×`)**: Check Amdahl / FLOPs / GPU busy-fraction / Metal barrier lower bounds (never assume 100% overlap or free `nested_tensor` compilation).
   - **Optimizer math**: Check `SlicedSOAP` `max_precond_dim` vs `d_ff` (`O(dim^3)` QR cost!).
   - **Fixed-slot vs zero-padding**: Never equate runtime zero-padding (`71.2%`) with free positional slots in `Context-64` (`0` static slots free!).
5. **Statistical & confounding rigor**: Check WSD cooldown parity, paired CRN seeds (`seed=cfg.seed`, never `seed+done_upd`), sample power (`n=32` pairs cannot prove nulls), and `ALL` vs `ex-Top1Player` live splits.
6. **Sibling-class sweep**: Whenever a bug is confirmed (e.g. `CancelHealed`, `sub_target=0`, `RootKind` leak, `SpecialEnergy`), grep the full repo for all twin enums/callers.

## Investigator Exclusion Checks

When briefing investigators, require:
- Confirm non-test, reachable callsite before reporting a bug.
- Check `primitives.rs`, `session.rs`, and `encoder_v10.rs` invariants before claiming a missing reset/field.
- Show exact byte/FLOP/bucket arithmetic, never hand-waved estimates.

## Output Contract

- Compact Verdict Table: `PASS | CONDITIONAL | DOWNGRADED | BLOCK | FALSE-POSITIVE` with `file:line`.
- Explicit list of stripped false alarms and revised low–high envelopes.
- New recurring failure classes ready to promote into `docs/META_LOG.md` (Wave-Boundary Meta-Loop).
