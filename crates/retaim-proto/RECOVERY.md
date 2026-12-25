# Live shadow recovery

Use one `ShadowSession` per seat and match. The explicit ledger handles wire
updates; hidden non-round usage requires agreement across matching subskills.
Chef Mao and Dunyarzad instead latch at `onPlayCard` close, per instance.
Returning a support clears tracked variables. Adventure stages use public
`exp` only at Action boundaries. Card-specific variables are resolved by name.

`shadow_counters` uses the viewer's dice, public events and the pre-notification
board. It does not infer tuned card identities, hidden costs or character extra
variables. Estimates may be incomplete, especially for simultaneous effects,
missing history or secondary hits. For skill-only damage the main hit is the
wire evidence that excludes reaction splash. Other damage hooks may count
reactions. See `src/shadow_counters/metadata.rs` for the predicates to review
on rules updates.

`prepare_decision` projects estimates onto a copy only for Action requests.
Search re-encodes the shadow at the root and leaves, independently of the
already encoded `DecisionView` observation. Preserve public per-round availability
across all slots and discard the candidate on zone or action-mask mismatch.
Mask agreement alone does not establish the correctness of hidden counters.
