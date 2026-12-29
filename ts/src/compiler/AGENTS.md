# `ts/src/compiler/` Agent Rules (Scoped)

Read this file before modifying `ts/src/compiler/`. Keep `< 4,000 B` (enforced by `cargo xtask check-agents`).

## Hard Invariants & Red-Team Traps

1. **Fail-closed op coverage**: Every `hook.ops[*].op` in `target/gts_ir.json` MUST be explicitly classified in `op_semantics.ts` (`HANDLED_OPS` or `EXPLICITLY_IGNORED_OPS` with a 1-line rationale). Any new upstream `.gts` op must fail `mise run test-ts` until classified — zero silent semantic skipping.
2. **`v9` `SKILL_PACKED_LUT` parity freeze**: `crates/retaim-core/src/encoder.rs` (`v9` schema) MUST stay **bit-identical** for live `v9_final.ema.safetensors` `verify-parity`. Gate `SKF_GAIN_ENERGY` SpecialEnergy suppression (`11161, 11162, 13151, 13152`, `PlayCard`, `Technique`) strictly on `schema_version >= 10` (`encoder_v10` / `v12` inline mask on `cdef.special_energy_var == u8::MAX`, `0 B` extra LUT).
3. **`TOTAL_LUT_BYTES <= 21 KiB` (`21,504 B`) & `0.0 ULP` wire parity**:
   - NEVER encode `non_initial_played[opp]`, `WaitingV2::SelectCard.kind`, `RerollDice.remaining`, hand `vars`, non-visible `vars[1..2]` on non-chars, `HISTORY.caused_turn_switch`, or opp `is_fast`.
   - `select_will_fizzle` MUST use wire-exact state (`supports.len() == 4 && all_candidates_are_adventure_spot`), NEVER `SelectCard.kind`.
   - `public_played_defs` (`opp_played_bag`) tracks ALL wire-visible `PlayCard` commits unconditionally (distinct from banned `non_initial_played[opp]`).
4. **Deprecated IR token path**: `GTS-IR-Net` is **DROPPED** (`M3.2`). Do not invest fixes in `emit_gts_ir_tokens.ts` (`DICE_CODE_TO_TAG_V10`) unless an offline `$0` `R² >= 0.15` gate reopens it.
5. **Re-run checks on `.gts` changes**: After any compiler edit, verify `mise run typecheck && mise run test-ts && mise run parity` (`189/189` Vitest + `v2-fuzz` `--real-dice` & `--always-omni` with zero ignored fields). When changing `op_semantics.ts` for lint/CI only, confirm `git diff` on `static_sem_v9.bin` / `gts_bus_v9.bin` is empty unless an intentional schema rebake is scheduled.
