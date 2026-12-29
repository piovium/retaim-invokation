# `retaim-search` Agent Rules (Scoped)

Read this file before modifying `crates/retaim-search/`. Keep `< 4,000 B` (enforced by `cargo xtask check-agents`).

## Hard Invariants & Red-Team Traps

1. **Exhaustive `RootKind` isolation**: Never collapse `DeathSwitch`, `SelectCard`, `SelectOption`, `InitActives`, `Mulligan`, and `Reroll` into `!is_stochastic_root` booleans. Action-root nucleus pruning, `ood_tail_penalty`, and `high_var_prior_penalty` MUST NOT leak onto non-Action roots (protects Mavuika `113155`, Varka, death-switch, `InitActives`).
2. **Early-stop safety (`adaptive_early_stop_reason`)**: MUST gate on `!def_penalized_edges[best_ei]` and compute `q_gap` on true raw-Q order with Paired-CRN LCB (`second_v >= 128`, `avg_depth >= 4`, `max_depth >= 6`). **NEVER** enable 1-sim/world `voi_probe_commit (p >= 0.90)` — correlated 1-ply value bias locks in `#24` `332044` / Mavuika blunders.
3. **No unclamped `piKL`/QRE root replacement on GI-TCG**: Collapsed-prior veto (`Δlp = -9.21` nats on Mavuika `113155`) crushes `+0.20 Q` tactical wins even at `λ=0.05` (`0.54%` pick rate), and root sampling leaks EV vs non-Nash humans. Keep `piKL-Hedge` strictly for simultaneous-turn `retaim-sdk` games (`poke-engine`, `liars-dice`).
4. **Hashbrown load-factor cliff (`MATCH_EVAL_CACHE_CAP`)**: `HashMap<u64, ([f16; 122], f32)>` is `256 B/entry`. Keep cap at `57_344` (`<= 7/8 * 65_536` buckets = `160.6 MiB`/10 rooms). Setting `65_536` jumps to `131_072` buckets, wasting `160 MiB`.
5. **4-file `MAX_WAVE_LEAVES = 128` coupling**: Update `search_nn.rs` (`MAX_WAVE_LEAVES`), `evaluator.rs` (batch buckets `96, 128`), `crates/retaim-ai/src/inference.rs` (`WARMUP_BUCKETS`, `MAX_COALESCE_BATCH`), and `crates/retaim-infer-metal/src/model_v6.rs` (`MAX_METAL_BATCH`) together.
6. **`SoTree` Public-Obs Observer Merge**: Opponent nodes (`next_actor != root_actor`) MUST stay particle-partitioned (`stats.opp_unseen_appended == 0`). Observer nodes merge in `obs_dag_table` via `u64` `obs_merge_key` (including `public_played_buckets[opp]`, `cur_bits`, own `hc.vars`, `WaitingV2` payload, stack signature) with `u64` `SoChild::route_key` and DAG cycle guard.
7. **`V_world` odd-even asymmetry**: `opp`-only `use_opp_oracle_leaf` injects *real own hand* (`0` synthetic noise). Replacing `me` leaves with `V_world` on synthetic opp particles risks OOD hallucination and breaks cross-particle cache sharing — gate empirically first.
8. **No naive `K=32` online SMC on GI-TCG**: Collapses `ESS -> 1` in 2–4 moves; `mask == 0` kills `31/32` particles on unseen cards/dice; amplifies human off-meta policy error. Gate adaptive-`tau <= 0.25` / `ESS >= K/2` SMC on `poke-engine` first.
9. **Honest `high_var_prior_penalty` attribution**: Use challenger-attributed `σ_attr(ei | anchor)` so a high-variance anchor (`332044`) never penalizes a deterministic lower-variance challenger. Do not delete the `#21` guard outright.
