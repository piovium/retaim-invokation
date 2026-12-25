# Semantic identity priors for V9 (optional experiment)

**Question for the owner:** can explicit, human-reviewed gameplay concepts
improve transfer to rare forms and low-exposure teams? Please consider testing
the module or reusing the annotations independently in your own design. This is
a representation experiment, not a change to game mechanics or a strength claim.

## What is shared, and why?

* The simulator needs `(official_id, sub_id)` to dispatch the exact effect.
  `proto/mutation.proto::SkillUsedEM` supplies a caller, integer skill ID, type
  and optional trigger, but no sub-ID. Even the trigger can collide. Do not
  make an unobservable implementation ordinal a required model identity.
  `ShadowSession` and `rl.rs` currently encode ordinary actions, not a stream
  of passive activations. This experiment does **not** claim a current history
  parity failure or change that 14-entry history. A future passive history
  should use observable caller/trigger context, never a guessed sub-ID.
* Default: one learned **character passive** row globally. The family, integer
  and unshared controls use 70, 82 and 138 rows respectively. Classify using
  character ownership and the absence of `init_cfg`, not `skill_kind`: e.g.
  12176, 14184 and 22064 have response hooks with attack-like kinds. Pool
  canonical skills **once per owner**. Splitting a hook into duplicates should
  not change its weight. Keep active and hidden/called skills separate. Entity
  listeners, techniques, extensions and card identities are not passive aliases.
  The new mechanism matters through pooling even if the passive never occurs
  as a standalone actor token. It is a prior, not a claim that all passives do
  the same thing. A global tie can underfit distinct abilities.
* Share the learned **base** of Furina, Signora, Azhdaha, Skirk and Durin with
  their alternate definitions (157 forms → 149 bases). A rare transformation
  then benefits from training the base identity. Keep the current form's tags,
  skill set and semantic features. Azhdaha's four infusions share tags but
  differ in skill identity. All 157 `(family, tags, active/called skill set)`
  signatures are distinct on this pin, even without passive IDs. This does not
  prove that a trained network will use the distinction.

## Difference from GTS-IR-Net

GTS-IR-Net learns from compiler operations, numeric arguments and typed graph
neighbors, producing a semantic table. It can represent richer compositions;
the earlier M3.2 result is not evidence for or against this different prior.
Here we leave `gts_sem`, `STATIC_SEM_V3`, the bus, all token indices and rule
dispatch untouched. A small **linear** projection of an unordered set of
named facts and a mean of unique learned skill identities modify `id_emb`
only. This path deliberately omits AST shape, source order, raw hook/filter
indices, subskill ordinals, implicit cleanup listeners and render placeholders.
It does not remove information already in other V9 paths. No graph traversal,
learned IR encoder or new runtime token is required. After materialization the
ordinary exporter still applies radial soft-cap once.

## Transfer audit

`reviewed.py` holds the manual identity, feature-selection and semantic
policies. `semantic_facts.rs` mechanically extracts definition facts from
`REGISTRY_V2`; these are not individually hand-authored annotations. Source:
`piovium/genius-invokation@4f9cf0ba124eccfa03829e774c9eba7ceefd9d3e`, rules 7.3.
The optional experiment fails closed on a different rules pin. No generated
catalog or lockstep assertion is added to the ordinary workspace tests.

| Signal | Upstream and transfer decision |
|---|---|
| Character, entity, skill and attachment identity | Preserve the original append-only registry. Tie learned bases only. No collapsing hand instances or legal actions. |
| Tags | All 52 tag bits are named independent channels; include weapon, region, faction, Pneuma/Ousia and Calamity. Existing static scalars and bus are complementary. |
| Active/called skills | Pool all six characters' skill sets, including standby characters. 465 distinct visible and 28 hidden initiative IDs. Use executable definitions, not reserved static placeholders. Distinguish skill kind, active vs called, fast, forced charged/plunging. |
| Cost | Named role/kind plus categorical amounts for nonzero native `ExactCost` lanes: void, seven elements, aligned, energy, legend, special energy. Do not treat called skills as paid actions. Actual discounts, payments and legal masks stay dynamic. |
| Response timing | 35 non-initiative trigger categories, 66 detailed events, 99 detail/scope pairs on this registry. Hand/pile flags distinct from play and board responses. Ignore generic custom-event ordinals. A listener is not evidence of a trigger firing. |
| Trigger conditions | 16 selected owner/detail/scope rules, not all 807 filters. Example: `311104` has two `IncreaseSkillDamage` effects; only the `SamePlayer` one requires a reaction. See `cards/equipment/weapon/catalyst.gts`. For `322016` self-exclusion applies to the draw, not the discount (`cards/support/ally.gts`). Unknown predicates are unannotated, not false. |
| Variable types | 2,141 definition-variable pairs, 135 names. Ten names require owner-specific review. `count` is a stored-dice count on 321011, accumulated events on 311108 and derived from an extension on 322023. Use names only as join keys. Do not regress on dice types, damage types, enum ordinals or card IDs as numbers. |
| Variable lifecycle | Project semantic class, primary slot class and refresh mode. Initial values, bounds and append arguments are exported for alternative encoders, not raw features. `i32` extrema can be sentinels. Skip `hintIcon`, `hintCount` and five dummy `barrierUsage` fields. 122043 uses a latch (`characters/hydro/alldevouring_narwhal.gts`); 311309/409/509 instead spend `usagePerRound`. |
| Disposal and card roles | Separate zero-usage disposal, master defeat, obtainable vs deck-legal, entity kind and target bank. Conflicts, precise ownership/placement and target legality belong to the simulator or a separately reviewed relational feature. |
| Resources | Special energy distinct from ordinary energy, plus Nightsoul association and lunar reaction mask. Current resource values, caps, HP, aura, status and attachment layers remain dynamic. |
| Fixed dice | 43 reviewed ordered capabilities. Keep active-element and team-dependent effects symbolic. Not a prediction of rolled dice. A Roll listener alone need not fix dice. |
| Visibility and confidence | `HISTORY` lists 189 fields needing history or completion in the 7.3 snapshot audit. The remaining 1,952 are snapshot or resolved-boundary derivations under visibility assumptions. Audit only; never expose unobserved non-character slots or assume the aggregate per-round flag identifies one slot. |
| Randomness | `RANDOM_IMPACT` is a partial historical annotation (47 direct, 161 conditional-chain, 19 whole-chain). Not an entropy estimate. Unclassified is unknown. Re-review chain evidence before using it as a feature or training target. |
| Attachments, extensions, history, belief | The registry includes six attachment definitions. Attachment layer values, 12 extensions/13 history fields, action origin and completeness, opponent evidence, generated cards and dice history require public runtime reconstruction. Do not bake instance data or privileged labels. A static row only helps if the model actually reads it. |

## Reproduce

From the repository root, with PyTorch and the **current** `retaim-py` extension
built in the isolated training environment for the V9 smoke test:

```bash
set -o pipefail
exp=experiments/semantic-priors
cargo run --locked --release -q -p xtask --example semantic_facts | python "$exp/check.py"
cargo run --locked --release -q -p xtask --example semantic_facts | PYTHONPATH=train python "$exp/check.py" --v9
```

The first command needs only PyTorch. The second takes a real native batch,
updates a small CPU V9 model, rebuilds an eval copy, materializes the table,
exports and reloads a serving checkpoint and compares policy/value/belief.
This tests the interface, not Burn/Metal parity, throughput or playing strength.

For a controlled run, start with a fresh model and `use_gts_ir_net=False`.
Call `attach(model, facts, ...)` before building the optimizer. Use
`with torch.nn.utils.parametrize.cached():` around a **single** forward, never
across parameter updates. For export rebuild a separate copy, attach identical
options, verify `prior.signature`, load the training state, call
`materialize(copy.eval())`, then `export_safetensors_v9(..., bake_serving=True)`.
Never pass the parametrized state dict directly to the stock serving exporter.
This is not a drop-in trainer flag: `id_emb.weight` is renamed to
`id_emb.parametrizations.weight.original` while training. Before PPO integration,
audit optimizer grouping, EMA, resume metadata, `torch.compile`, dropout, cache
invalidation, Day-0 rebakes and train/serve parity. Do not reinterpret an existing
trained checkpoint by tying its independently learned rows at inference.

## Suggested owner experiments

1. Stock Arm B vs `tie_forms=False, passive='off', pool_skills=False, channels={'tag'}`.
2. Hold tags and skill pooling fixed and toggle `tie_forms`. Compare `passive`
   modes `off`, `integer`, `family`, `global` with `pool_skills=True`.
3. Add response/condition and variable/lifecycle channels separately; compare
   with full priors and a parameter-matched control. `channels` accepts the
   prefixes printed by `check.py`; `use_features=False` disables the projection.
4. Match seeds and training budgets. Report paired score/Elo, Brier/calibration,
   rare-form gradient coverage, before/after transform bias, held-out team and
   low-exposure results, throughput and export parity. Retain only useful parts.
