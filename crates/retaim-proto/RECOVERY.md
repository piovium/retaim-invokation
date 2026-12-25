# Live shadow recovery (rules 7.3.0)

`ShadowSession` consumes notifications from **one seat**. Each match needs a fresh
session. The server request determines the action mask. `prepare_decision`
encodes the canonical observation before applying history estimates to a copy
of the selected game. Only an Action request may use that copy; zone lengths,
definition order and the recomputed legal mask must agree. Other RPCs can
pause a chain before a reward is spent.

## Evidence

* The existing entity ledger handles explicit variable changes and registry
  `AUTO_DEC_USAGE_PER_ROUND` signatures. Non-round auto-decrements require
  agreement across matching subskills. Chef Mao and Dunyarzad use a per-instance
  `onPlayCard` latch instead: the draw can fail and multiple subskills may
  share a protocol ID. Returning the support clears its latch.
* Adventure stage variables are named, not positional. Project a consumed
  stage only from public `exp` at an Action boundary. Keep explicit evidence.
* `shadow_counters` tracks normal-attack pairs, character counters, duration,
  card references, discard slots, absorption and output events. Hidden costs
  invalidate running maxima but need not invalidate later known slots.
  Never use an opponent's tuned definition or interpret masked dice as colors.
* `shadow_counters/metadata.rs` matches inline damage effects against the
  pre-notification board, including source/host, element, reaction, skill,
  equipment and health conditions. Inline effects do not necessarily emit a
  dedicated mutation. These are **estimates**: nested resolution, interrupted
  history, simultaneous board changes, or ambiguous ordering can leave errors.
  A matching legal mask is a consistency check, not proof of the hidden values.

## `recovery-7.3.json` (schema 1)

This offline audit index is not loaded by a running bot. It summarizes the
7.3.0 GTS definitions, exposed protocol and static skill records for
`@gi-tcg/core` / `@gi-tcg/data` 0.23.0. Runtime variable IDs, bounds, initial
values, costs and trigger signatures come from `REGISTRY_V2`.

* `definitions` is keyed by official `id` and includes 1,389 definitions,
  2,141 character/entity/attachment variable entries and 13 extension fields.
  `variables` lists the primary evidence channel, not a guarantee that it is
  present. Apply it only to identified visible instances at resolved boundaries.
  Protobuf field names reference the current snapshot (`defeated` inverts
  `alive`; `energy` may name a special resource). `entity_presence` represents
  a surviving singleton with value 1. `description:` identifies a numeric token.
  `constant:`, `absent:`, `exp_below:` and `hint_icon_equals:` encode constants
  or integer predicates. `history_or_unknown` cannot be read from the snapshot
  alone; a missing observation is not evidence of zero.
* Optional `randomness` and per-definition `skills` triples (internal skill
  number, trigger, impact) distinguish direct, conditional and whole-sequence
  effects. Missing annotations mean unclassified, not deterministic. Fractional
  IDs denote subskills; do not use them as wire IDs.
* Top-level `skills` holds 656 static skill descriptors: public ID, type,
  printed costs, visibility, reservation and implementation coverage. These
  records are not the list of all compiled trigger hooks.

On rules updates, compare the catalog with the new registry, `io.ts` exposure
rules and the corresponding `cards/` and `characters/` GTS triggers. Recheck
the thresholds, signature collisions and inline predicates. `cargo test
--release --locked -p retaim-proto` includes registry coverage and event fixtures.
