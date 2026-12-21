# Retaim Invokation Roadmap

> **Living Document — v2.6 (2026-12-21)**
> Updated after **`14621c2` (`v5.1` belief/dice/history fixes & Observability v2, `112/112` tests)**, **`pt_bw_d384_l6_univ` progress** (`upd=5150/5725`, `u5100` `vsSearch(d=2)`: `meta=95.3% pool=98.4% unseen=98.4%`, PFSP anchors `u385=82.5% / u1155=73.1% / u2695=61.1%`), and the **7-subagent MLP vs. Transformer study** ([Issue #3](https://github.com/piovium/retaim-invokation/issues/3), prompted by Can Chang) adopting **`Alt-A1` (`3S+2C+6F, d_ff=3d`) + `H3` + `SlicedMuon`** for `v6.0` (replacing `6C all-cross`) and a **distilled `DeepSets + SharedHand W=512 L=4` MLP Fast Leaf** for Phase 4A.
>
> Revisit and update checkboxes, Elo gates, and priorities after every major milestone or 6-week Genius Invokation TCG balance patch.

**North Star**: Build the strongest open-source, patch-resilient Genius Invokation TCG AI ecosystem — defeating top human tournament players **short-term in 1vN** (e.g., `莉邪-5` vs meta/off-meta) and **long-term as a universal generalist** across 157+ characters / 11,599 decks — while keeping **0.0 ULP train-serve parity** with `genius-invokation` `packages/server` and strict single-GPU cost discipline (**3-layer hard cost cutoff**: `--updates` + `timeout --signal=SIGTERM` + post-run `sudo poweroff` & OS `shutdown -P` failsafe).

**Status Legend**: `[x]` Done · `[~]` In Progress · `[ ]` Planned · `[-]` Explicitly Rejected

> [!IMPORTANT]
> **Working Hypotheses — Verify Against Reality, Not Authority**
> - Every milestone, diagnosis, numeric gate, and rejected trap in this document (including Section 6) is a **falsifiable working hypothesis**, not a fixed prescription.
> - **Empirical results always override this roadmap**: live human match logs (`runs/matches/`), paired Arena Elo / BayesElo deltas, `RETAIM_PROFILE=1` measurements, and new GI patch behavior take precedence over any written assumption.
> - **Challenge before executing**: future agents and contributors should re-verify the current code, hardware/framework capabilities (e.g., Burn/CubeCL updates), and actual failure modes before building a phase — and should freely drop planned items, change ordering, or revive ideas from Section 6 whenever new evidence supports it.
> - **Close the loop**: update checkboxes and append a short note to the [Revision Log](#revision-log) whenever experiments confirm, falsify, or reprioritize a hypothesis.

---

## 1. Current Baseline & Hardware Snapshot (`v5.0` Universal Foundation — 2026-12-21)

### Verified Infrastructure & Compute Throughput
- **Primary Cloud Training GPU**: GCP Spot **`g4-standard-48`** (`asia-southeast1-c`, 1× **NVIDIA RTX PRO 6000 Blackwell Server Edition** 96 GB GDDR7 `sm_120` 600W + 48 AMD EPYC 9B45 Zen 5 vCPUs + 176 GiB RAM + 60 GB `hyperdisk-balanced`). Additional approved Spot quotas in `us-central1`: `H100`, `A100-80GB`, `A100-40GB`; `asia-southeast1`: `A100-40GB`.
- **Empirical BF16 Throughput Progression**:
  | Milestone | Config | Measured Throughput | Speedup vs L4 |
  | --- | --- | --- | --- |
  | L4 baseline | `1024×128, mb=4096` | `4,497 sps` | `1.00×` |
  | L4 Pass 2 (Split-K) | `1024×128, mb=4096` | `6,414 sps` | `1.43×` |
  | A100-40GB tuned | tuned Split-K | `16,441 sps` | `3.66×` |
  | Blackwell `bc80b1f` | `K=512` | `16,893 sps` | `3.76×` |
  | **Blackwell `57365c6` (`lto="fat"`, v4.0)** | `4096×64, mb=16384, K=512, INFER_K=2048, TARGET_M=128` | **`30,236 sps`** (`roll=1,477ms + opt=7,193ms`) | **`6.72×`** |
  | Blackwell `d2ab75b` (v5.0 raw) | `4096×64, mb=16384, 64 MiB Split-K cap` | `6,015 sps` | `1.34×` |
  | Blackwell `7a3410a` (Burn v5.0 `--relu-sq`, 2-hop) | `4096×64, mb=16384, 256 MiB Split-K, BF16` | `22,620 sps` (`6.7% MFU`, `44.5 GiB`) | `5.03×` |
  | **Blackwell `f34860d` (PyTorch `d=256 h=8 L=4 ReLU²`)** | `4096×64, mb=16384, EFFICIENT_ATTENTION, BF16` | **`49,340 sps`** (`25.5 GiB`, `97.2%` GPU eff.) | **`10.97×`** |
  | **Blackwell `f34860d` (PyTorch `d=384 h=6 L=4 ReLU²`)** | `4096×64, mb=16384, EFFICIENT_ATTENTION, Muon` | **`33,999 sps`** (`35.4 GiB`, `2.2×` FLOPs) | **`7.56×`** |
  | **Blackwell `b3642ba` (PyTorch `d=384 h=6 L=6 ReLU²`, `universal.toml`)** | `4096×64, mb=16384, SDPA, Muon, 9.32M params` | **`25,862 sps`** (`46.5 GiB`, `87.2%` util) | **`5.75×`** |
  | **Blackwell `f34860d` (PyTorch `d=512 h=8 L=6 ReLU²`)** | `4096×64, mb=16384, EFFICIENT_ATTENTION, Muon` | **`18,526 sps`** (`61.1 GiB`, `5.4×` FLOPs) | **`4.12×`** |
- **Local Apple Silicon**: M4 Mac (`metal` for local training, `amx` for low-latency bot/search). M4 Mac mini `d=128` 1vN run (`m4_v4_linnea_1vn`) serves as the Phase 1/2 baseline.

### Verified Strengths
- `[x]` **100.000% zero-diff GI v7.3.0 parity** (`UPSTREAM.toml` @ `6f792049`): 190/190 official Vitest traces, zero-sync live oracle fuzzing (`--real-dice` & `--always-omni`), zero ignored fields, zero per-card runtime hacks.
- `[x]` **Zero-alloc `Copy` micro-kernel (`GameV2`)**: 157 chars, 1,220 entities, 3,520 skills, 12 extensions, 391 `$` queries, 807 filters, 2,266 sharded hooks, **11,599 verified TOML decks**; Layer 4.5 deterministic live Protobuf `ShadowSession` parity (`28/28` decks across `greedy` `3,562` RPCs, `random` `4,671` RPCs, `reverse-concurrent` `4,594` RPCs, `0 parity_errors`), **`112/112`** workspace tests.
- `[x]` **Atomic sync & compile-time headroom**: `SKILL_PACKED_LUT` shrunk to `u16` (`<= 21 KiB` CPU L1d guard on `v5.0`, `0 B` CPU L1d for `STATIC_SEM`), atomic `xtask sync --apply` + `vocab_registry.json` / `vocab.rs` / `generated_share_ids.rs` regen & CI check, `wgpu` + TS `typecheck` in CI.
- `[x]` **Spot-safe atomic checkpoints & CUDA Split-K foundation (`bc80b1f`, `57365c6`)**: `SIGTERM` graceful checkpoint handler, `ckpt_stem` strips both `.bpk` and `.mpk`, zero-cat 2-phase Ping-Pong, CUDA inference Split-K (`RETAIM_CUDA_INFER_SPLIT_K`), `RETAIM_CUDA_TARGET_M`, 2-stage parallel `bias` + `latent_queries` backward.
- `[x]` **Phase 1A live-play search fixes**: bounded-prior Gumbel halving + finalist empirical Q-pick, inner-wave deadline checks, `all_placeholder` attachment preservation, `RerollDice` deduplication, adaptive time budget (`[0.4s, 9.0s]`) + early stopping, `rayon` parallel wave descent, GPU-only `F16` inference cast.

### Live Human Audit & Red-Team Empirical Reality Check (`122` Non-Forfeit Games, `u400..u4700`, `4,395` RPCs)
Audited by 4 independent Wave-1 researchers and challenged by 4 adversarial Red-Team subagents:
1. **Verified Real Ceilings & Code Bugs**:
   - **#1 Search optimism (`best_q - v_pub`)**: `u>=2900` R0 `InitActives` averages **`+0.4705`** (**`+0.538`** on Seat 1; still `+0.502` med post-`474921e` `n=5`), accounting for **`74%–95%`** of surprise drops (`prevQ - V_pub > 0.35`). Root causes: `opp_card_prior.rs:514` `0.15 * MEAN` floor inflating `0.0012` rare cards **39–45×**, unimodal dice sampling missing `31.2%` R1 / `40.7%` rainbow standby-keep modes, `search_nn.rs:462-468, 643-689` **World-0 opponent-node lock** (`<= 0.015` forever), and **`3.5%` p50 `eval_cache` hit rate** (fresh `wave_seeds`).
   - **#2 Seat-1 WR gap (`u>=2900`: `74.2%` vs `37.0%`, `-37.2 pp`, Fisher `p=0.0075`, survives all MH/logistic checks)** + **missing seat/initiative bits**: `encoder.rs:963,1124` `actor_out[48]` (and `GLOBAL_CLS[29]`) is **constant `1.0`** during Action phase, with no `is_seat_0` or `round_first_player` on `GameStateV2`. Must measure self-play Seat-0/1 baseline first to separate game-inherent edge vs bot weakness.
   - **#3 `STATIC_SEM` semantic collapse**: `vocab.rs` has only **`1,155 / 4,897` unique vectors (`76.4%` collided)** — **skills `87.9%` collided (`1,044` skills share 1 vector!)**, entities `52.5%` collided — and `char_equip_ids` completely omit `static_sem` (`model.py:380-390`, `model.rs:1486-1506`).
   - **#4 Pointer-key depth-0 bug, `EquipOverridden` history bug & R5+ truncation**: `my_summons` / `select_cands` pointer keys slice raw depth-0 `ctx_tok` (`model.py:432-433`, `model.rs:1659-1668`); `session.rs:1607-1612` lumps **`EquipOverridden` (replaced old equipment)** into `PLAY_CARD` history; `char_entities > 11` overflows in `28.6%` of R5+ matches (`57.4%` of slots consumed by equipment already in `char_equip_ids[24]`).
   - **#5 RL pipeline blind spots**: `rl_targets.rs:206-222` self-bootstraps `z_targets` onto `next_pwins` (fake **`brier=0.035` at `upd=1`**, `55%–70%` bootstrap rate at `T=64`); `pfsp.py:223` `exploiter_ratio=0.20` is **dead code** (`focus_games=0.0` for all entries); `decks/universal.toml` carries **`55%–63%` non-meta matchup noise** (`0%` mass for `1417-1611-1612` & `1503-1516-1712`); `lambda_kl / ent_coef = 29.7×` at `u4900` (`0.0858 / 0.00289`).
2. **Debunked Confounds (Do NOT Chase)**:
   - *"Flat R5+ 17.9% architectural ceiling"*: `u>=2900` R5+ is only `n=10` (Fisher **`p=1.000`**, 95% CI `[5.7%, 51.0%]`); **10/10 involve `希夏心`** symmetrically (`50.0%` all-round WR both piloted and faced), and `0/8` losses entered R5 ahead.
   - *"`V_pub [90–100%]` 63.6% overconfidence"*: Simpson's paradox from pooling `u<1500` (`47.8%`). At `u>=2900`, **`V_pub` `ECE=0.055`** (`u4000+` `82/82 = 100.0%`, excl. `希夏心` `168/168 = 100.0%`). True miscalibration lives in **`best_q` (`ECE=0.095`)**.
   - *"R1 First-End (`抢先手`) failure"* (`S0=51.7% vs S1=46.8%`, `p=0.717`; predicting WR `p=0.858`) and *"copycat counter-pick / `slot5` farming"* (deck-switch `p=1.000`, `slot5` `绮妮莫` went `8W-3L = 72.7%` at `u>=2900`).

---

## 2. Phase 1 — `v4.1` (Wave 1, Completed): Kernel, RL Calculus, `ShadowSession` & Search Hardening

> **Status**: `1A`–`1D` completed; only `1E` offline Elo/replay tooling remains open.

### 1A. GPU Throughput & Zero-Sync Data Pipeline
- `[x]` **2-stage hierarchical Split-K (`g_outer × g_inner`, `64 MiB` L2 cap)** + pure low-precision inference `float_select` embedding + pre-swap `fast_rms_norm_swap12` QK-Norm (`crates/retaim-ai/src/model.rs`).
- `[x]` **CPU-side IEEE RNE `f32 → bf16` H2D packing** (`StepBatchOut::new_with_bf16`, direct `(device, DType::BF16)` upload, halving PCIe H2D traffic and skipping GPU cast kernels) + `mutate_deck` wired via `--mutate-ratio` (`0.15` default in `l4` preset) (`vec_env.rs`, `ppo.rs`, `main.rs`).
- `[x]` **Single-opponent static-shape PFSP fast path** (`MAX_ACTIVE_PFSP_OPPS = 1`, rotating every update to eliminate the `upd 30+` `-40%` SPS drop).

### 1B. Exact R-NaD Calculus, Schedules & PFSP Persistence
- `[x]` **Exact R-NaD + `ema_adv_std` scaling + `lm_denom` KL fix** (`ppo.rs`): track `ema_adv_std` (`β=0.95`, init `0.5`, persisted in `.state.json`), `adv_scale = clamp(0.10, 1.0)`, normalize both `adv_norm` and `lambda_kl = rnad_eta / adv_scale` with `adv_scale`, divide `kl_loss` by **`lm_denom`** (NOT `sp_denom`!), unconditionally mask illegal logits in `old_lp_t` even in `F32`.
- `[x]` **Stable long-horizon training defaults**: `l4` preset **`2048×128, mb=8192, epochs=2, gamma=0.999, gae_lambda=0.95, PPO_TARGET_KL=0.025, rnad_sync_every=50`**; 25-upd linear LR warmup (fresh runs `>= 50` updates only); absolute-step `hp_shaping` decay over first `25M` steps (`0.0` on `--resume`); cosine `ent_coef` (`1.0 → 0.15`); FP32 shift-invariant legal-logit variance z-loss (`1e-4 * var_legal(log_probs)`); zero-slice `lm_t`-masked belief loss.
- `[x]` **EMA PFSP + milestone anchors + full `--resume` persistence**: `ema_wr` (separate focus/general tracking), `global_steps`-based anchors (`100M, 300M, 700M, 1.5B`), snapshot persistence under `<stem>.pfsp/<id>.bpk` with eviction pruning.

### 1C. `ShadowSession` Upstream `0.0 ULP` Parity Fixes
- `[x]` **`CardOrigin::StolenFromOther`** on cross-player `MoveEntity` (`from_w != to_w`, e.g., `332024`/`332030`/`332049`) so neither `OwnDeckTracker` nor opponent evidence miscounts stolen cards.
- `[x]` **Clear `CardOrigin::Generated` on `Unequip`/`Unsupport`** when returning an initial-deck card (keeps `hands[*].not_initial` bit-exact with `GameV2`).
- `[x]` **Queue `pending_own_play_target`** in `observe_own_response` instead of prematurely mutating `entries.first_mut()`, and guard `PLAY_CARD` `param` in `encode_history`.
- `[x]` **`pb_id`-keyed opponent card counting**: replace `opp_seen_initial_defs: HashSet<u32>` with `opp_seen_initial_by_pb_id: HashMap<i32, u32>` + `opp_hidden_initial_removed: u8`, fixing Lyresong/double-play double-counting and exposing `opp_seen_initial_counts()`.

### 1D. SO-ISMCTS, Blind Bayesian Determinization & 6-Ply Lethal DFS
- `[x]` **`SemanticMoveKey(u32)` + duplicate-card prior summing + 4-bucket inline outcome routing** in `SoTree` (`search_nn.rs`): eliminates fragile shifting hand-slot keys without `90%+` exact-chance tree fragmentation.
- `[x]` **Universal rules-legal blind Bayesian determinization** (`blind_opp_deck: true`, `OppDeckEvidence` + AOT `generated_hand_cards_by_{skill,caller}` / `opp_known_hand_slots` pinning + `InitActives` `0.010` prior floor): zero peeking at opp hidden hand/pile; infers legal card pool dynamically from `REGISTRY_V2` (Resonances, Weapons, Talents, regional/faction `>= 2` chars); enforces max 2 copies, `<= 1` Arcane Legend (`0` if `opp.legend_used` or seen), unseen budget `30 - seen - hidden`, calibrated `0.02` floor (removing flat `0.25` noise).
- `[x]` **Iterative-deepening lethal DFS (`depth 1..=6`)**: FNV-1a TT, `512` nodes, `10 ms` hard cap, `Tune`/`Switch` reachability, `DeclareEnd` end-phase summon kills when `opp.declared_end`, and `∀` universal quantification over alive opponent standbys on `ChooseActive`.

### 1E. Honest Evaluation & Post-Mortem Tooling
- `[ ]` **`retaim-ai arena` (offline Elo ladder)**: 5–6 immutable anchor checkpoints per patch + frozen 20-deck stratified pool (top 5 archetypes), **400 paired mirror games** per pairing (95% Wilson CI `≈ ±34 Elo`), **Bradley-Terry / BayesElo**, mandatory **Search-Delta Gate (`Search vs Raw > +50 Elo`)**.
- `[ ]` **`retaim-ai analyze` blunder CLI + PII sanitizer** & **`retaim-ai eval-replays`** (Brier skill score, 10-bin ECE @ `n ≥ 100` matches, top-1 human agreement).
- `[ ]` **CI & hygiene leftovers**: widen `tag_bit` `u64 → u128`; add Linux `cuda` release archive & `amx` compile check.

### Phase 1 Exit Criteria
- `mise run verify` passes 100% (including new 2-stage Split-K fwd/bwd, BF16 RNE, PFSP persistence, `ShadowSession`, `SemanticMoveKey`, blind determinization, and 6-ply lethal DFS tests).
- `mise run bridge-parity` passes `0 GiTcgIoError` and `0 parity_errors`.
- `Search(16w×64s)` beats `Raw` by **`> +50 Elo`** on `retaim-ai arena`.

---

## 3. Phase 2 — `v5.1`: Zero-Retrain Search, Belief, Protocol & Observability

> **Target**: Immediately post-`u5725` · **Zero retraining** (pure Rust + training/audit telemetry)

- `[x]` **Commit `474921e` live serving/search/protocol hardening**: curbed `is_opp_node` 675× PUCT blowup, added initial `opp_card_prior.rs`, smooth `final_prior_w`, Wave CRN, `m=2` batching (**`-38%` avg / `-42%` max Metal latency** across 6 concurrent rooms: `5.28s→3.25s`, `8.42s→4.88s`), bounded HTTP retries + hardened SSE backoff, `DeleteRoomOutcome` fixing SIGINT/duration `409` TOCTOU, and in-process idle room recreation.
- `[x]` **`v5.1` Search, Belief & Protocol Fixes (`14621c2`)**:
  - Removed `opp_card_prior.rs` `0.15 * MEAN` 45× rare-card floor; upgraded to smoothed unweighted `TeamDeckPrior` (`0.85 * team_U + 0.15 * global_raw`, fallback `card_empirical_prior`).
  - Added multimodal post-reroll opponent dice sampler (`total_dice >= 4`).
  - Relaxed `search_nn.rs` World-0 opponent-node unseen prior cap (`<= 0.04`, tuning `<= 0.005`, total `<= 0.08`) and updated `opp_node_unseen_prior_clamps_to_band_and_prevents_world1_suppression` + `descend_lazily_appends_unseen_edges_instead_of_aborting_depth1`.
  - Fixed `session.rs` `EquipOverridden` (replaced old equipment) polluting `PLAY_CARD` history (`equip_overridden_does_not_pollute_play_card_history`).
- `[x]` **Observability v2 (`14621c2`)**:
  - **Build & Serving (`retaim-ai/build.rs`, `SearchStats`, `MatchThoughtLogger`)**: `RETAIM_GIT_SHA` / `RETAIM_BUILD_UTC` provenance, `match_start` metadata, `match_end` exact `end_reason`/`alive_chars`/`r1_first_end_who`/`max_true_v_drop`/`v_pub_r4_end`/`v_pub_r5_start`/rollups, per-RPC timing/`gpu_ms`/`stop_reason`/`cache_hits`/`batch_dedup_hits`/`gpu_evals`/`padded_evals`/`max_depth`/`leaf_depth_sum`/`opp_unseen_*`/`root_top1_p`/`root_entropy`/`chosen_prior_rank`/`chosen_rel_lp`/`def_vetoed_cnt`/`ood_penalized_cnt`/`world_v_mean`/`world_q_std`/`bel_*`/`opp_newly_revealed_oids`, plus `[Eval Split] vsSearch(d=...) Seat0/Seat1` in `ppo.rs`.
  - **Training/Eval (`rl_targets.rs`, `retaim-py`, `train.py`, `pfsp.py`, `eval.py`)**: 16-field `GaeTargetsSummary` `PyDict` (`mc_grounded_frac`, `pwin_brier_mc`/`boot`/`r0_2`/`r3p`, `pwin_log_loss_mc`, `adv_mean_s0/s1`, `pwin_bias_s0/s1`, `mc_brier_s0/s1`), PFSP pick/entropy/`focus_games` telemetry + dead `exploiter_ratio` warning, structured `EvalMetrics`, `kl_to_ent_ratio` alert, `hp_shaping_eff`/`rnad_eta_eff`, `round_bins`/`r5p_frac`/`draw_frac`, `sp_s0_wr`.
  - **Audit Pipeline (`publish_audit_batch.ts`)**: mandatory Wilson 95% CIs + Fisher `p`, era/SHA split (`u<2900`, `u2900–3999`, `u4000+`, post-SHA), game-level deduplicated `V_pub >= 0.8`, Top-5 opponent Pareto, seat table, and `INSUFFICIENT_N < 20` gate.
- `[ ]` **Remaining `v5.1` Search / Serving Items**:
  - Strictly gated same-turn deterministic fast-action subtree reuse (`47.2%` of consecutive Action RPCs; strict no-draw / no-opp-change gate) + A/B test `W=32` persistent worlds (vs current `3.5%` p50 `eval_cache` hit rate).
  - Optional public-board deterministic `find_defensive_opp_lethal_candidates` bump (`depth=3, 96 nodes, 4ms`; no imaginary hand cards).
- `[ ]` **Live-only Post-Search Dice-Payment Optimizer**: score legal non-default `used_dice` subsets via 1-step lookahead of remaining playable lines while keeping the RL action space compact.
- `[ ]` **Multi-Deck Bot Router & Reproducible Model Cards**: manifest mapping deck triple/archetype → specialist or generalist `.safetensors`/`.bpk` + search budget; versioned lobby names; git-tracked `arena` Elo tables per `model/*` release.

---

## 4. Phase 3 — `v5.0` (Wave 2): Breaking Schema, Hybrid Backbone & Cloud Foundation

> **Target**: Single clean breaking schema & model upgrade — bundle ALL breaking changes once!

### 3A. Upstream `0.0 ULP` Feature Parity Guardrails (Red-Team Verified)
- **SAFE TO ENCODE (`0.0 ULP` wire parity)**:
  - `state.current_turn == me` (Round 1 first/second!), `SelectCard.candidates[0..5]`, attachment `effective_card_cost`, hand `legal_bits`, `will_be_effectless` (both `att_effectless` and `combat_event_effectless` on `EntityKind::EventCard`), `Empowerment`, one-hot/multi-hot Aura (`CryoDendro=0x71`) & Elem, 10 `ExtensionsState` + `50002602` + `50311308[me]`, all 49 chars' `extra_vars`, `MAX_COMBAT_STATUSES: 5 → 8`, `opp_active_skills[4]` (from `REGISTRY_V2` only, NO opp-dice check!), `my_active_skills[4] = Technique`.
  - Wire-observable non-char entity fields only: `visible_var`, boolean `has_usage_per_round`, `hint_icon`, and verified `description_dictionary` counters.
- **HARD REJECT (NEVER encode in `actor_obs`)**:
  - `ExtensionsState::non_initial_played[opp]` (`50311308[opp]`) — leaks secret `opp.initialPile`.
  - Raw non-visible `vars[1..2]` on char statuses / summons / supports / combat statuses — upstream `io.ts:405-410` drops `ModifyEntityVarEM` for non-visible vars on non-character entities.
  - Hand `vars` (active skew bug on `332051`), `WaitingV2::SelectCard.kind` (hardcoded `0` on wire), and `RerollDice.remaining` (proto `RerollDiceRequest {}` is empty).

### 3B. Bundled `v5.0` Architecture & Schema
- `[x]` **Append-only GPU-remapped `vocab_registry.json` (`VOCAB_SIZE = 8192`, `VOCAB_HASH = 0x78f5556c2678aa70`) + GPU-only `STATIC_SEM [8192, 32]`** (`512 KiB` deterministic `defs.rs` metadata + AST call-name presence flags + literal numeric args). **0 B CPU L1d** — strictly preserves `TOTAL_LUT_BYTES <= 21 KiB`! Stores `vocab_hash` + `arch_cfg` (incl. `use_relu_sq`) in `.state.json`/`.meta.json` with auto-loading in `eval`/`bot`.
- `[x]` **`110 → 122` 5-Bank Action Space**:
  - Exact bijection: `0..3` Switch/ChooseActive (3), `3..7` Innate Skills (4), `7..57` PlayCard (`10 × 5 = 50`, `target_slot 0..5` covering 5 pointer banks: `my_chars`, `opp_chars`, `my_supports`, **`my_summons`** for `332012` Quick Knit / `332054` Blessing from "M", `opp_summons`), `57..67` ElementalTuning (10), `67` DeclareEnd (1), `68..100` SwitchHands (32), `100..116` RerollPreset (`16`: `0..14` existing + `14` `keep_mask = 0x00` reroll all non-Omni + `15` **alive standby characters' elements**), `116..121` SelectChoice (5), `121` Technique (1) → total **`122`**.
  - Routed by compiled 3-bit `target_bank` (`emit_registry.ts`). Bumped **`MAX_LEGAL_ACTIONS: 64 → 80`** and `game.rs:1079` `< 128`. Updated all `* 4` / `% 4` / literal ranges across `action.rs`, `rl.rs`, `action_map.rs`, `session.rs`, `proto_stdio_bot.rs`, `protocol_tests.rs`, `search_nn.rs`, `ppo.rs`, `main.rs`.
- `[x]` **`Compact Core 32 + Context 64 (L=4, d=256, h=8)` Hybrid Transformer** (replaces `PerceiverIO` & rejects `48+64 L=5`; `ACTOR_OBS_DIM = 2368`):
  - **Core `32` (`2×16` MMA-aligned)**: `my_chars[3] (0..3) + opp_chars[3] (3..6) + my_hands[10] (6..16) + my_skills[5] (16..21, incl. Technique) + my_supports[4] (21..25) + opp_summons[4] (25..29) + global_cls[1] (29) + my_deck[1] (30) + register_scratch[1] (31)`.
  - **Context `64` (`4×16` MMA-aligned)**: `select_cands[5] (0..5)` (scored via `global_cls @ ctx_tok[0..5]^T`) + `my_summons[4] (5..9)` (5th pointer key bank `q_h @ k_my_summon^T`) + `opp_supports[4] (9..13) + opp_active_skills[4] (13..17) + my_combat_statuses[8] (17..25) + opp_combat_statuses[8] (25..33) + my_char_entities[11] (33..44) + opp_char_entities[11] (44..55) + history[8] (55..63) + opp_deck_summary[1] (63)`.
  - **Measured Blackwell throughput**: `22,620 sps` (Burn `v5.0` `d=256 L=4`), **`49,340 sps`** (PyTorch `d=256 L=4`), **`33,999 sps`** (`d=384 L=4`), **`25,862 sps`** (`d=384 L=6`, `universal.toml`), **`18,526 sps`** (`d=512 L=6`).
- `[x]` **2 Value Heads Only (dropped dead `V_pub`) + 32 Threat-Bucket Belief Head**:
  1. **FP32 HL-Gauss 31-bin `V_oracle`** (`[-1.5, 1.5]`, `σ=0.75·Δ`, **`vf_coef = 0.18`** to prevent CE gradient domination) + 1-logit `oracle_win_logit` off `critic_fc1`.
  2. **FP32 `p_win(ctx)` BCE** (wired to `forward_search` as `2·p_win - 1`), trained 50/50 against `γ=1.0` exact backward-propagated `z_target` + `sg(σ(oracle_win_logit))` (zero ring buffer, zero survivorship bias).
  3. **32 universal functional threat-bucket belief head** (`threat_bucket_for_def`, replacing removed `TOP_32_STAPLE_IDS`).
- `[x]` **Moonshot Wave 2 Additions** *(verified in Waves 3–4: `--relu-sq` won Wave 3B, `Muon` vs `AdamW` ran in Wave 4D)*:
  - **Zero-inference-cost KataGo-style auxiliary heads** (`forward_all` only, `Σw = 0.20`): (a) EOR HP delta Huber (`w=0.10`), (b) 6-char EOR survival/ownership BCE on decoded char tokens (`w=0.05`), (c) 2-bit EOR KO flags BCE (`w=0.05`).
  - **Ungated `ReLU²` FFN (`d_ff=2d`) toggle (`--relu-sq`)** vs SwiGLU — **WON Wave 3B 50-update A/B** (`598s` vs `652s`, `-4.64 GiB` VRAM, `meta/mut/unseen | vsSearch d=2`: **`87.5%/93.8%/100.0% | 25.0%`** vs `81.2%/93.8%/68.8% | 6.2%`); now default ON in `train/`.
  - **Burn 0.22.1 `BalancedCheckpointing` toggle (`--grad-checkpoint`)** (`Device::autodiff(...).gradient_checkpointing()`, never recomputes `float_matmul`/`linear`/`embedding`) — OFF by default for `d=256, L=4`.
  - **FP32 EMA / SWA policy weights (`--ema-decay 0.995`)** saved to `<stem>.ema.bpk` and used for periodic eval.
  - **Lightweight 1vN Exploiter slot (`--exploiter-ratio 0.20`)** targeting the lowest `ema_focus_wr` PFSP snapshot in 1vN mode.

### 3C. 3-Stage Blackwell Cloud Training Pipeline (3-Layer Hard Cost Cutoff)
1. **Stage 1 — Generalist Foundation** (`[~]` **RUNNING** on `retaim-g4-sg`: `blackwell-384-l6` `d=384 h=6 L=6`, `decks/universal.toml` 11,260 decks, **`upd=5150/5725`** (`1.35B / 1.50B` steps, ~90.0%) @ **`25,790–25,862 sps`**; `u5100` `vsSearch(d=2, n=64)`: **`meta=95.3% pool=98.4% unseen=98.4%`**, PFSP anchors `u385=82.5% / u1155=73.1% / u2695=61.1%`, `Muon`, `SDPA`, `compile=default`).
   - **Hard Branching Gate**: `≥ +150 Elo` (95% CI lower `> +100`, 400 paired games) over `m4_v4_linnea_1vn`, Linnea H2H parity/win, `≥ 50%` WR both seats on top 5 archetypes, positive Brier skill score & `ECE ≤ 0.06` (`n ≥ 100` matches).
2. **Stage 2 — 3-Lane 1vN Spoke + Exploiter League**: warm-start focus-deck specialists (`莉邪-5`, etc.) from Foundation with R-NaD KL anchor + cross-specialist PFSP + lightweight Exploiter slot + 25% mirror self-play.
3. **Stage 3 — Offline Batched Reanalyze-ExIt**: generate batched `64`-sim Gumbel SO-ISMCTS targets on high-entropy/tactical states (`V_pub`/`p_win` calibrated) + short KL+BCE distillation cycle.
- **6-Week GI Patch Refresh**: `mise run sync` → append-only `vocab_registry.json` preserves existing `id_emb` rows → incremental Foundation `--resume` → specialist refresh → `arena` gate → `model/*` release.

---

## 5. Phase 4 — `v6.0` (Red-Team Verified Minimal Architecture & Training Upgrade)

> **Estimated Blackwell Spot Cost**: **`~$53–$71`** for `1.5B` steps (`1.5×–2.0×` slower than v5.0 baseline `$32.39` @ `$2/hr` Spot).

### 4A. Minimal Encoder & `Alt-A1 + H3` Backbone Upgrade ([Issue #3](https://github.com/piovium/retaim-invokation/issues/3))
- `[ ]` **`.gts` IR `STATIC_SEM_V2` + `static_sem` on `char_equip_ids`**: eliminate the `87.9%` skill / `52.5%` entity collision (`1,155/4,897` unique; `1,044` skills sharing 1 bucket) purely from `.gts` IR (`emit_registry.ts`), and wire `static_sem` into `char_equip_ids` (`model.py`, `model.rs`).
- `[ ]` **`Alt-A1` (`3S + 2C + 6F, d_ff=3d` + reused-KV `[9]×32` ptr cross-attn)**: replaces `6C all-cross` (which added `+36` Metal dispatches / `+25%` latency). Layout `L0[S+C+F] → L1[F] → L2[S+F] → L3[F] → L4[F] → L5[S+C+F]` + reused-KV `[9]×32` pointer cross-attn (`5.75 MFLOPs`, fixing depth-0 `my_summons`/`select_cands`). Before `Context 96`: **`9.61M` (`19.2 MB` FP16)**, **`2.25:1` FFN:Attn** (fixing `v5.0`'s accidental `0.86:1` starvation), iso-FLOP `553.9 MF`, **`121` Metal dispatches (`-22` vs `v5.0`, `-11.4%` est. latency)**, **`~29k sps` Blackwell (`+12%`)**.
- `[ ]` **`H3` Deep Post-Pooling Residual Heads**: shared 3-block `ResReLU²` (`384→768→384`) on `ctx` feeding widened `p_win(384)`, `head_meta` (upgraded from 0-hidden-layer linear), and `belief`, plus 2-block `ResReLU²(512)` on train-only `critic(ctx ∥ priv)`. Costs only `+0.64%` infer / `+1.40%` train FLOPs; combined **`Alt-A1 + H3` = `133` Metal dispatches (`< v5.0`'s `143`)**.
- `[ ]` **Status-first `encode_char_statuses` + `GLOBAL_FEAT_DIM: 64 → 112`**: prioritize non-Equipment statuses (fixing `28.6%` R5+ overflow; update `encoder.rs:2638-2655` test); add `is_seat_0`, `round_first_player`, round tempo, and public opp played threat-bucket summary (`SAFETENSORS_DIMS_STR` lockstep bump).
- `[ ]` **`Context 64 → 96` (`128` tokens, `2C` cross-attn)**: drop-free 32-bucket remaining `my_pile` vector (`threat_bucket_for_def`), dedicated `PlayCard`-commit `opp_public_played` (incl. `EventCardPlayNoEffect`, **excl.** `EquipOverridden`), and singleton-gated `opp_known_hand` (`CardInst.is_revealed` + `generated_hand_cards_for`), parity-verified by `v2-fuzz` + `bridge-parity`.
- `[ ]` **Distilled `DeepSets + SharedHand W=512 L=4 (2×FF)` MLP Fast Leaf (benchmark first!)**: replaces `d=192 L=4` Transformer (`104` Metal dispatches, `~7.95 ms` Metal / `2.24 ms` AMX `B=16`) with **`32` Metal dispatches** (`5.09M`, `10.2 MB` FP16, est. **`~2.31 ms` Metal / `~0.38 ms` M4 AMX `B=16`** — `3.4× / 5.9×` faster). Run a 2-hour zero-training Metal/AMX micro-benchmark first; if `> 2.5×`, distill via KL+BCE post-`v6.0` (`< $3` Spot, Root & Belief remain on full Transformer). Also note: fix/avoid `train.py`'s `--simba-proj` + Muon + BF16 `ReLU²` hazard (see Section 6) before testing hyperspherical norm or `sigma_v`.

### 4B. RL Training Upgrade (Zero Staleness, Calibrated Horizon)
- `[ ]` **`SlicedMuon` optimizer wrapper (`58.6% → 90.2%` total / `94.4%` w/ hidden heads)**: keep fused `qkv`/`cross_kv` weights (0 extra Metal dispatches, 100% checkpoint compatible) and slice gradients along `dim=0` into independent `[d, d]` blocks inside Muon before Newton-Schulz (`ns_steps=5`).
- `[ ]` **`N=2048, T=128, gamma=1.0, lambda_critic=0.98–0.99`**: same `262,144` batch, cuts self-bootstrap from `55.0% → 27.7%` (mean `L=70`) and `70.3% → 41.8%` (p90 `L=106`) with zero queue complexity or asymmetric staleness.
- `[ ]` **`0.75 z_t + 0.25 sg(oracle)`** (paired with `T=128`, cutting `p_win -> oracle -> p_win` loop in half) + terminal-only MC Brier logging.
- `[ ]` **Activate `focus_decks` + `exploiter_ratio` from R0** (fix dead `pfsp.py:223` gate; include stall/anti-aggro + missing trios `1417-1611-1612`, `1503-1516-1712`), rebalance `universal.toml` down from `55%–63%` non-meta matchup noise, and gently decay `rnad_eta` late-run (`lambda_kl / ent_coef` currently `29.7×` at `u4900`).

### 4C. Long-Term Horizons
- `[~]` **Native `Muon` + AdamW hybrid**: already implemented & running in PyTorch `train/` (`torch.optim.Muon` + `AdamW`); **`SlicedMuon`** queued in 4B to cover the remaining `31.65%` `qkv`/`cross_kv` params; legacy Burn `burn_optim::Muon` remains optional/unimplemented.
- `[ ]` **Opponent next-action-type auxiliary CE head** (7-class, `w=0.05`) for hidden-hand reads & generalist transfer.
- `[ ]` **Offline lethal-solver BC buffer**: async CPU `search.rs` on `1–2%` of states caching missed forced 1-turn lethals (`p < 0.5`) with small BC loss (`w=0.05–0.1`).
- `[ ]` **Full payoff-matrix LP-PSRO** for generalist `universal` (11,599-deck) / 3-deck competitive ban/pick tournament equilibrium.
- `[ ]` **Burn 0.23+ / CubeCL hardware rides**: Metal 4 NAX (`matmul2d` on M5/M6), working CUDA Graph capture, and profile-gated custom `#[cube]` FlashAttention if scaling `S >= 64–128`.

---

## 6. Explicit Non-Goals & Rejected Traps

| Rejected Idea | Status | Why Rejected |
| --- | --- | --- |
| Burn 0.22.1 CUDA Graph capture | `[-]` | `Graph<T,F>` captures input clones (`can_mut()==false` → silent CoW/stale inputs); `infer_net` mutates every update; `PageGuard` pins pool pages. Revisit in Burn 0.23+. |
| `Core 48+64 (L=5)` in Burn 0.22.1 | `[-]` | `NoCheckpointing` saves 3× `[B,8,S,S]` + 5× `[B,S,512]` → **`78.5 GiB` VRAM @ `B=16384`** / `~12.8k sps`. Use **`Compact Core 32 + Context 64 (L=4)`** (`-44%` FLOPs/VRAM). |
| `ppo_epochs = 3` | `[-]` | `+52%` GPU wall-clock cost for minimal gain over `epochs = 2` with `2048×128, mb=8192`. |
| Cross-rollout deferred `p_win` ring buffer | `[-]` | Adds survivorship/short-game bias and complexity; use `γ=1.0` bootstrapped `z_target` 50/50 with `sg(σ(oracle_win_logit))`. |
| Exact `(hand_multiset, dice_pool)` `SoTree` chance bucketing | `[-]` | `90%+` 1-visit tree fragmentation at 64–128 sims. Use `SemanticMoveKey(u32)` + 4-bucket inline `(next_actor, waiting_kind)` routing. |
| `[B, 8192]` bilinear belief matmul & `HashMap<u32, u8>` card counting | `[-]` | Unnecessary VRAM/FLOPs (use 24–32 threat buckets) and double-counts returned/Lyresong cards (use `pb_id`-keyed `opp_seen_initial_by_pb_id`). |
| Non-wire-observable `actor_obs` features | `[-]` | `non_initial_played[opp]`, raw non-visible `vars[1..2]` on non-chars, hand `vars`, `SelectCard.kind`, and `RerollDice.remaining` leak secrets or break `0.0 ULP` wire parity. |
| Custom `#[cube]` RMSNorm / SwiGLU / `ReLU²` in Burn 0.22.1 | `[-]` | `#[backend_extension]` lowers to opaque Fusion ops, breaking Burn's automatic CubeCL fusion + adding manual bwd maintenance. |
| Gated `ReLU²-GLU` & remaining-rounds regression | `[-]` | `ReLU²-GLU` keeps 3 matrices + `split2`; remaining-rounds is redundant with HL-Gauss `V_oracle` + EOR HP delta near `max_rounds=15`. |
| Playout-Cap Randomization, GSPO, ReBeL-lite, full MPO | `[-]` | Playout-Cap crushes `~30k → <1k sps`; GSPO targets variable-length LLM sequences; ReBeL/MPO are impractical or redundant vs exact R-NaD + `ema_adv_std` + `lm_denom`. |
| Google Cloud TPU | `[-]` | No Burn/CubeCL XLA backend. |
| Online SO-ISMCTS ExIt on every PPO step | `[-]` | ~100× NN eval blowup. Use **Offline Batched Reanalyze-ExIt** after value calibration. |
| Exploding action space for exact dice subsets / 256 reroll bitmasks | `[-]` | Destroys PPO sample efficiency. Solve dice payment as a live post-search optimizer. |
| FP16 on `flex`/`apple-amx`, MuZero latent world model, GPU port of `GameV2`, multi-GPU DDP | `[-]` | Scalar `f16` loops on CPU/AMX; compounding error vs exact `GameV2`; GTS hook warp divergence; staleness breaks exact R-NaD KL. |
| Custom standalone Web replay frontend or hosted leaderboard server | `[-]` | Maintenance sink; reuse `retaim-ai analyze` + `genius-invokation` viewer + git-tracked Elo tables. |
| `2-Full (128×128) + 6-Core` combined backbone | `[-]` | `2.23×` FLOPs (`1,229 MFLOPs`) + `16×` larger attn matrix (`3.0 GiB/layer` @ `B=16384`, `6.0 MiB/layer` Metal FP16). Use **`Alt-A1` (`3S+2C+6F`) + `[9]×32` ptr cross-attn**. |
| `CVaR_0.25` finalist scoring in `SoTree` | `[-]` | MC noise biases `CVaR̂_0.25` downward `-0.06..-0.22` across `2/6/14/30` sims/world and forfeits EV vs normal humans. |
| Full-Episode Completion Buffer (`λ_critic=1.0`) | `[-]` | Asymmetric off-policy staleness on slow stall games + high MC variance. Use `N=2048, T=128, λ_critic=0.98–0.99`. |
| Playout-Cap Gumbel SO-ISMCTS ExIt in main loop | `[-]` | True Blackwell Spot cost is **`$349–$616`** for `1.5B` policy-supervised moves (only 25% full-cap turns get policy targets). |
| Offline BC fine-tuning on 129 human replays | `[-]` | `337,000×` smaller than `1.5B` RL steps; 61% from 5 players → severe overfitting. Keep strictly for offline eval. |
| 25% R3–R6 midgame state resets | `[-]` | Distorts `d(s)`, corrupts R0–R3 `V_pub` calibration, over-indexes 2–3 stall decks. Use R0 `focus_decks` instead. |
| `Label Smoothing ε=0.02` on `p_win` | `[-]` | Shifts Bayes optimum to `0.98p+0.01`, degrading lethal/endgame tail calibration. |
| `Looped Transformer (k∈{1..4})` & external LLM embeddings | `[-]` | Dynamic `k` breaks static CUDA Graphs / Metal dispatch; external LLM embeddings break pure-Rust self-contained AOT builds before fixing `.gts` IR `STATIC_SEM_V2`. |
| Always-on 6-room M1 Pro Pondering | `[-]` | Jumps concurrent Metal load `~0.6 → 6.0` bots (10× tonight's avg), hurting active-turn depth; only viable with cross-process `<=2` GPU semaphore. |
| `SelectCard` search before `PendingRequestCtx` | `[-]` | Hard blocker: `session.rs` lacks `pending_request` (hardcodes `kind: 0`), causing `step_rl` `debug_assert` panic / 48-iter release spin. |
| `MY_PILE_CARDS` top-10 sorted truncation | `[-]` | Drops arbitrary high-ID cards or introduces ID bias; use drop-free 32-bucket remaining-pile vector. |
| Pure Flat / `DeepSets + FiLM` MLP universal backbone (`Design A2`, `D=768, L=12`) | `[-]` | Breaks binding on `my_char_statuses[11]` (only source of live equip `has_upr`/shields/statuses) & `my_hands[10]`; `13.7×` FiLM pointer bottleneck; `10×` Muon NS-5 (`17.6%` fwd+bwd); `~7.5–10.5 ms` 6-room Metal & `3.7×` slower M4 AMX `B=1` FP32 ([Issue #3](https://github.com/piovium/retaim-invokation/issues/3)). Use distilled MLP **only** for Phase 4A Fast Leaf. |
| `gMLP-Mixer` (`Design B1`, `d=384, L=12`) | `[-]` | Static position-indexed mixing breaks on hand shifts & active-char status rotations, lacks `-1e9` padding norm, and gives `~0%` speedup (`0.98×` Blackwell, `~11.0–14.5 ms` Metal). |
| `2×Ent + 12×SimBaV2` hybrid (`Design C2`, `34.4M`) | `[-]` | 2-hop truncation + broadcast FiLM bottleneck, `~265` Metal dispatches + `68.8 MB` FP16 (`12.0–15.5 ms` = `0%` speedup), `4.0×` slower M4 AMX `B=1` FP32, `3.3 GB` PFSP disk. |
| `6C all-cross` Transformer (`v6.0` draft) | `[-]` | Adds `+36` Metal dispatches (`143 → 179`, `+25%` worse live latency). Replaced by **`Alt-A1` (`3S+2C+6F, d_ff=3d`) + `H3`** (`133` dispatches). |
| 30-min / `u175` / `200`-game architecture bake-offs | `[-]` | Confounded by `25M`-step `hp_shaping` (`55%` of `u175`), empty PFSP reservoir (fills `u900`), and `±48.5 Elo` CI. Minimum credible screen: `≥300M` steps + `≥600` paired H2H games. |
| `--simba-proj` + Muon + BF16 `ReLU²` (as implemented in `train.py`) | `[-]` | Row unit-norm projection cancels 100% of Muon radial `weight_decay`, leaves Nesterov momentum off-manifold, breaks linear EMA unit sphere, and `L2Norm + ReLU²` underflows BF16 (`0.0013 < 0.0078`) without an explicit scaler. |

---

## Revision Log

| Version | Date | Summary |
| --- | --- | --- |
| v1.0–v1.3 | 2026-12-20 | Initial 3-pass audit roadmap (`v4.0`), Helium fact-check, `inherit` source audit, and working-hypothesis disclaimer. |
| v1.4 | 2026-12-20 | Landed Phase 1A search fixes, `SKILL_PACKED_LUT` `u16`, atomic checkpoints, atomic `xtask sync`, `ci.yml` hardening, and `bc80b1f` (`SIGTERM`, `ckpt_stem` `.bpk`, zero-cat Ping-Pong). |
| v2.0 | 2026-12-20 | Full rewrite grounded in Blackwell `sm_120` empirical profiling (`4,497 → 30,236 sps`, `6.72×`), 3 ruthless red-team audits, and Burn 0.22.1 Moonshot memo: Wave 1 landed, `v5.0` design finalized. |
| **v2.1** | **2026-12-20** | **Wave 2 (`v5.0`) implemented & verified locally**: `vocab_registry.json` (`8192`, `VOCAB_HASH=0x78f5556c2678aa70`) + GPU-only `STATIC_SEM`, `122`-action 5-bank pointer (`MAX_LEGAL_ACTIONS=80`), `Compact Core 32 + Context 64 (L=4)` (`ACTOR_OBS_DIM=2368`), HL-Gauss 31-bin `V_oracle` + `oracle_win_logit` + `p_win_logit` (`vf_coef=0.18`), 3 KataGo EOR aux heads, `--relu-sq`, `--grad-checkpoint`, FP32 EMA (`.ema.bpk`), 1vN Exploiter slot (`--exploiter-ratio`), and `load_meta_arch_cfg`. Verified: `85/85` tests, `typecheck`, `bridge-parity` `28/28` (`3,614` RPCs, `210,122` notifs, `0` errors). |
| **v2.2** | **2026-12-20** | **Wave 3A/3B + Split PyTorch Blackwell Stack**: `f715cfc`+`7a3410a` jumped Burn `v5.0` from `6,015 → 22,620 sps`; `--relu-sq` swept SwiGLU in 50-upd A/B. Extracted zero-`burn` `crates/retaim-env`, added excluded `crates/retaim-py` (PyO3 zero-copy pinned buffers + GIL-free Rayon + Rust GAE/EOR/HL-Gauss), built `train/` (PyTorch 2.9+ `cu128`, `torch.compile`, SDPA/`FlexAttention`, native `Muon`, optional `SimBaV2`/`torchao` FP8), and added `burn::store::SafetensorsStore` + fail-closed `vocab_hash` + `verify-parity` in `retaim-ai`. |
| **v2.3** | **2026-12-20** | **Wave 4 PyTorch Blackwell Validation (`aa5a0dd`→`f34860d`)**: `verify-parity` passed at **`10⁻⁷`** (`argmax=100%`, both `ReLU²` & `SwiGLU`). Empirical SDPA showdown showed CUTLASS `EFFICIENT_ATTENTION` beats `FLASH` (`2.18×`) & `CUDNN` (`1.17–1.52×`) at `S=32/64`. Steady throughput: **`49,340 sps`** (`d=256`, `25.5 GiB`), **`33,999 sps`** (`d=384`, `35.4 GiB`), **`18,526 sps`** (`d=512 L=6`, `61.1 GiB`; FP8 `16,903 sps` / `48.9 GiB`). 50-upd A/B (`wave4_pytorch_blackwell.log`): `AdamW` `300s` (`87.5%/93.8%/81.2% \| 25.0%`), `Muon` `283s` (`93.8%/93.8%/81.2% \| 18.8%`, lower `bel=0.298` vs `0.307` / Burn `0.308`), pure-Rust `retaim-ai eval` loaded `w4d_muon.ema.safetensors` cleanly (`100%/100%/75% \| 25.0%`). |
| **v2.4** | **2026-12-21** | **Universal Foundation Launch, Upstream Sync & Systematic Hardening (`f9bdef7`→`0f059c6`+)**: Landed 10 pre-training audit fixes (`f9bdef7`), `decks/universal.toml` (`11,260` decks, total `11,599`) & `blackwell-384-l6` (`40c6469`, **`25,862 sps`**), synced upstream `6f792049` (`b3642ba`, `190/190` Vitest), added `InitActives` `0.010` prior floor + AOT opp generated-hand pinning (`0f059c6`), fixed GPU/CI `Device::flex()` break, aligned root `mise.toml` (`node 26.15.1`, `pnpm 12.30.1`) + `train/mise.toml` (`python 3.12`, `uv 0.11`), overhauled `ShadowSession` (two-pass + `EventFrame` stack + self-apply aura + `onReaction` timing + Kusava `323008` hidden `cardPlayed` fix) & deterministic Layer 4.5 harness (`100%` bit-identical across runs; `greedy`/`random`/`reverse-concurrent` all `0` errors), and shipped quick inference/SO-ISMCTS wins (`burn/simd`+`burn/rayon`, fused infer, warmup, A3/A4/A6/A7). Launched `pt_bw_d384_l6_univ` (`upd=200`: `meta=85.9% pool=89.8% unseen=89.1%` vs `Search(d=2)`). |
| **v2.5** | **2026-12-21** | **`474921e` Hardening, `u4900` Milestone, 8-Subagent Red-Team Audit & Observability v2**: Shipped `474921e` (`-38%` avg / `-42%` max Metal latency on 6 rooms, `108/108` tests). Cloud `pt_bw_d384_l6_univ` reached `upd=4970/5725` (`u4900` `vsSearch(d=2)`: `meta=95.3% pool=96.9% unseen=100.0%`). Completed 4 Wave-1 + 4 Red-Team audits over `122` non-forfeit human games (`4,395` RPCs): debunked R5+ flat-ceiling (`p=1.0`, 10/10 `希夏心`), `V_pub` Simpson's-paradox overconfidence (`u>=2900` `ECE=0.055`), R1 First-End (`p=0.858`), and copycat counter-picking (`p=1.0`); isolated real bugs (`opp_card_prior.rs:514` 45× floor, World-0 opp-node lock, `EquipOverridden` history bug, `STATIC_SEM` 87.9% skill collision, depth-0 `my_summons`/`select_cands`, missing Action-phase seat bit, fake self-bootstrapped `brier=0.035`, dead `exploiter_ratio`, `55–63%` `universal.toml` noise, `29.7×` `lambda_kl/ent_coef`); added **Observability v2** + minimal **`v6.0` (`~$53–$71` Spot)** plan and updated Section 6 rejected traps. |
| **v2.6** | **2026-12-21** | **`v5.1` + Observability v2 Shipped (`14621c2`), `u5100` Milestone & 7-Subagent MLP vs. Transformer Study ([Issue #3](https://github.com/piovium/retaim-invokation/issues/3))**: Shipped `14621c2` (`112/112` tests, team-marginal prior, multimodal opp dice sampler, World-0 prior fix, `EquipOverridden` history fix, full Observability v2 telemetry). Cloud `pt_bw_d384_l6_univ` reached `upd=5150/5725` (`u5100` `vsSearch(d=2)`: `meta=95.3% pool=98.4% unseen=98.4%`). Evaluated Can Chang's MLP suggestion across 4 Wave-1 + 3 Red-Team subagents: rejected pure flat/`DeepSets+FiLM`, `gMLP-Mixer`, `2×Ent+12×SimBaV2`, `6C all-cross`, 30-min `u175` bake-offs, and `--simba-proj + Muon + BF16 ReLU²`; adopted **`Alt-A1` (`3S+2C+6F, d_ff=3d` + `[9]×32` ptr) + `H3` + `SlicedMuon`** for `v6.0` (`133` Metal dispatches < `143`, `58.6%→90.2%` Muon) and **Distilled `DeepSets + SharedHand W=512 L=4 (2×FF)` MLP Fast Leaf** (`32` dispatches) for Phase 4A. |
| v2.7 | 2026-12-21 | Backfilled Research Chronicle Entries #2–#4 (`fe87a69..26773c0`) and logged `u5725` (`1.5008B`) completion; see #4 Entry #2, Entry #3, Entry #4. |
