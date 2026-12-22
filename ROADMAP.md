# Retaim Invokation Roadmap

> **Living Document — v2.15 (2026-12-23)**
> Updated after **`v6.0-final` zero-retrain hardening (`db97b35` → `9b52282` → `7085370`), Probes A/B1/B2/C, Wave 3–5 Cross-Disciplinary research, and Full-Stack Engineering Overhaul planning ([Issue #6](https://github.com/piovium/retaim-invokation/issues/6))**: (1) Live 10-room M4 Metal KOTH runs `7085370` (Burn fused FlashAttention **`1.56×–1.81×`**, sanitized `decks/live_meta.toml` `175` decks cutting exact-trio miss **`20.19% → 0.27%`**, sparse 1-to-1 `OT Tech-Swap` + EB shrinkage **`-0.0655 nats/card` NLL**, `hash_lethal_state` TT fix, opt-in `--meucci-ep`/`--rpo-mcts`/`--dro-beta` gated OFF), (2) Probes B1/B2 empirically resolved search vs tactical DFS (`16×64` beats `raw+tactical` **`+100.4 Elo`, `p=0.0039`**) and `RerollPreset` expressibility (`0.00043/reroll`, do NOT expand), and (3) **Phase 5 (`v7.0`)** unified with Wave-5 Scientific Blueprint (Stacks A–D) + Waves E0–E3 Engineering Overhaul (`SGD <= 300` cap, `g4-standard-48` Spot primary). Cloud Spot VM `TERMINATED`.
>
> Revisit and update checkboxes, Elo gates, and priorities after every major milestone or 6-week Genius Invokation TCG balance patch.

**North Star**: Build the strongest open-source, patch-resilient Genius Invokation TCG AI ecosystem — defeating top human tournament players **short-term in 1vN** (e.g., `莉邪-5` vs meta/off-meta) and **long-term as a universal generalist** across 157+ characters / 23,517 decks — while keeping **0.0 ULP train-serve parity** with `genius-invokation` `packages/server` and strict single-GPU cost discipline (**3-layer hard cost cutoff**: `--updates` + `timeout --signal=SIGTERM` + post-run `sudo poweroff` & OS `shutdown -P` failsafe).

**Status Legend**: `[x]` Done · `[~]` In Progress · `[ ]` Planned · `[-]` Explicitly Rejected

> [!IMPORTANT]
> **Working Hypotheses — Verify Against Reality, Not Authority**
> - Every milestone, diagnosis, numeric gate, and rejected trap in this document (including Section 6) is a **falsifiable working hypothesis**, not a fixed prescription.
> - **Empirical results always override this roadmap**: live human match logs (`runs/matches/`), paired Arena Elo / BayesElo deltas, `RETAIM_PROFILE=1` measurements, and new GI patch behavior take precedence over any written assumption.
> - **Challenge before executing**: future agents and contributors should re-verify the current code, hardware/framework capabilities (e.g., Burn/CubeCL updates), and actual failure modes before building a phase — and should freely drop planned items, change ordering, or revive ideas from Section 6 whenever new evidence supports it.
> - **Close the loop**: update checkboxes and append a short note to the [Revision Log](#revision-log) whenever experiments confirm, falsify, or reprioritize a hypothesis.

---

## 1. Current Baseline & Hardware Snapshot (`v6.0` — 2026-12-22)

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
- **Local Apple Silicon**: M4 Mac (`metal` for local inference/eval/koth, `amx` for low-latency single-room bot/search). M4 Mac mini `d=128` 1vN run (`m4_v4_linnea_1vn`) serves as the Phase 1/2 baseline.

### Verified Strengths
- `[x]` **100.000% zero-diff GI v7.3.0 parity** (`UPSTREAM.toml` pinned at `4f9cf0ba`; `6f792049` full-parity baseline): 190/190 official Vitest traces, zero-sync live oracle fuzzing (`--real-dice` & `--always-omni`), zero ignored fields, zero per-card runtime hacks.
- `[x]` **Zero-alloc `Copy` micro-kernel (`GameV2`)**: 157 chars, 1,220 entities, 3,520 skills, 12 extensions, 391 `$` queries, 807 filters, 2,266 sharded hooks, **23,517 verified TOML decks**; Layer 4.5 deterministic live Protobuf `ShadowSession` parity (`28/28` decks across `greedy` `3,562` RPCs, `random` `4,671` RPCs, `reverse-concurrent` `4,594` RPCs, `0 parity_errors`), **`173` Rust + `25` Python tests**.
- `[x]` **Atomic sync & compile-time headroom**: `SKILL_PACKED_LUT` shrunk to `u16` (`<= 21 KiB` CPU L1d guard on `v5.0`, `0 B` CPU L1d for `STATIC_SEM`), atomic `xtask sync --apply` + `vocab_registry.json` / `vocab.rs` / `generated_share_ids.rs` regen & CI check, `wgpu` + TS `typecheck` in CI.
- `[x]` **Spot-safe atomic checkpoints & CUDA Split-K foundation (`bc80b1f`, `57365c6`)**: `SIGTERM` graceful checkpoint handler, `ckpt_stem` strips both `.bpk` and `.mpk`, zero-cat 2-phase Ping-Pong, CUDA inference Split-K (`RETAIM_CUDA_INFER_SPLIT_K`), `RETAIM_CUDA_TARGET_M`, 2-stage parallel `bias` + `latent_queries` backward.
- `[x]` **Phase 1A live-play search fixes**: bounded-prior Gumbel halving + finalist empirical Q-pick, inner-wave deadline checks, `all_placeholder` attachment preservation, `RerollDice` deduplication, adaptive time budget (`[0.4s, 9.0s]`) + early stopping, `rayon` parallel wave descent, GPU-only `F16` inference cast.

### 9-Subagent Frontier Audit (`118` Live `v5.1` Matches + `u5725` Reconciliation + Code/SVD Diagnostics)
1. **`u5100` vs `u5725` Reconciliation (NO real contradiction)**: `pfsp.py:64` (`w=0.8715`) made the `-1.24..-1.54%` anchor dip 1-batch EMA noise (`0.85–1.0σ`); MH OR = `1.415` (`p=0.4705`) and OOD-controlled Brier (`p=0.525`) confirm `u5100` and `u5725` are statistically indistinguishable. The `u4500..u5725` plateau stemmed from a **`kl/ent = 38.4×` freeze**.
2. **Live `v5.1` Serving/Search Audit (`118` matches)**:
   - **Opponent-node lobotomy (`search_nn.rs`)**: `opp_unseen_appended` mean **`16,426`**, `opp_unseen_visits / sims` mean **`0.876`** (p50 `0.937`), `eval_cache` hit rate mean **`1.55%`** (p50 `0.49%`), driving **`+0.13..+0.81` Q–V hallucination**.
   - **Telemetry bugs (`main.rs`)**: `end_reason` was **`100%` `"concede"` (`197/197`)** and `r1_first_end_who == my_who` was **`0/198`** because state was not observed inside `on_notification`.
   - **KOTH ops bugs (`ts/src/koth/koth_room.ts`)**: `swap_forfeit` poisoned decks on R0/R1 forfeits; room titles leaked all 3 character names (inviting counter-queuing); `409 Conflict` lacked backoff.
   - **Metal small-batch waste**: 5 separate pointer BMMs in `model.rs` (fusable to 1 BMM, `0.0 ULP`); coarse `{16, 32, 64}` GPU buckets in `search_nn.rs` wasted **`11.3%`** of GPU evals (p90 **`28.8%`**) → `{8, 16, 24, 32, 48, 64}`.
3. **Code / SVD Root Causes (feeding `v6.0`)**:
   - **`emit_registry.ts:2650` `0/631` char-skill lookup miss**: `charById.get(s.mainId)` passed a 5-digit skill ID into a 4-digit char ID map (`Math.floor(s.mainId / 10)` fixes all 631 char skills; `STATIC_SEM` accounts for **`37.4%`** of `token_fc` weight energy).
   - **`belief_fc1` missing `rms_norm` (`model.py:521-522`, `model.rs:1854`)**: exploded to `s_max = 23.48`, `stable_rank = 8.8/384` (`critic_hl` `s_max = 20.9`).
   - **Default `N(0, 1)` embedding init (`model.py:276-284`, `wd = 0.0`)**: `core_pos_emb` `row_L2 = 19.36` (`2.8×` token content energy), `id_emb` `5.59`; fix to `N(0, 0.02)` / `N(0, 0.05)`.
   - **`Context-64` sparsity**: **`71.2%` empty** (`p99 = 32, max = 35` across `8,533` RPCs) — dropping `Context 64 → 96` frees 4 slots for `opp_known_hand[4]` and moves public summaries into `GLOBAL_FEAT_DIM = 144` *(landed as `132` in `v6.0`)*.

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
- `[x]` **`retaim-ai arena` (offline paired-mirror Elo CLI)**: supports independent checkpoint/search/arch configs per side, Seat 0/1 splits, `2-0/1-1/0-2` pairs, Wilson 95% CI, Elo delta + CI, exact two-sided McNemar `p`, mean rounds, mean ms/move, terminal MC `V_pub` Brier/10-bin ECE, and JSON export. Remaining: frozen multi-anchor Bradley-Terry / BayesElo ladder automation (`400` paired games per pairing).
- `[ ]` **`retaim-ai analyze` blunder CLI + PII sanitizer** & **`retaim-ai eval-replays`** (Brier skill score, 10-bin ECE @ `n ≥ 100` matches, top-1 human agreement).
- `[ ]` **CI & hygiene leftovers**: widen `tag_bit` `u64 → u128`; add Linux `cuda` release archive & `amx` compile check.

### Phase 1 Exit Criteria
- `[x]` `mise run verify` passes 100% (`129/129` workspace tests, `0` warnings, `UPSTREAM.toml` `6f792049`, `11,599` decks).
- `[x]` `mise run bridge-parity` passes `0 GiTcgIoError` and `0 parity_errors`.
- `[x]` `Search(16w×64s)` beats `Raw` by **`> +50 Elo`** on `retaim-ai arena` (**`+190.8 Elo`**, 95% CI `[+55.3, +326.4]`, `24W-8L-0D`, `2-0=8 / 1-1=8 / 0-2=0`, McNemar `p=0.0078` on `32` paired mirror games).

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
  - Strictly gated same-turn deterministic fast-action subtree reuse (`47.2%` of consecutive Action RPCs; strict no-draw / no-opp-change gate) + A/B test `W=32` persistent worlds (vs current `1.55%` mean / `0.49%` p50 `eval_cache` hit rate in `v5.1` live audit).
  - Optional public-board deterministic `find_defensive_opp_lethal_candidates` bump (`depth=3, 96 nodes, 4ms`; no imaginary hand cards).
- `[ ]` **Live-only Post-Search Dice-Payment Optimizer**: score legal non-default `used_dice` subsets via 1-step lookahead of remaining playable lines while keeping the RL action space compact.
- `[ ]` **Multi-Deck Bot Router & Reproducible Model Cards**: manifest mapping deck triple/archetype → specialist or generalist `.safetensors`/`.bpk` + search budget; versioned lobby names; git-tracked `arena` Elo tables per `model/*` release.

### `v5.2` Zero-Retrain Hardening & Search Rescue
- **Part 1 (`[x]` verified: `129/129` tests, `typecheck`, Metal release + `arena` benchmarks)**:
  - `[x]` **`OppDeckPosterior`**: exact 30-card templates from `universal.toml` with 2-char fallback (offline Recall **`30.2% → 57.8%`**).
  - `[x]` **Persistent `K=16` coherent particles + `particle_id`-partitioned opp nodes + 1-edge opp-tuning collapse + flat `Vec<SoChild>` arena** (fixes `opp_unseen_visits/sims = 0.876` lobotomy & `eval_cache` thrash).
  - `[x]` **`retaim-ai arena`** paired mirror Elo CLI (empirical M4 Metal sanity: `u5725` vs `u5100` raw `64`g = **`32W-32L-0D`, `+0.0 Elo`, Seat0 `59.4%` / Seat1 `40.6%`, `2-0=2 / 1-1=28 / 0-2=2`, McNemar `p=1.0000`**, `u5725` Brier `0.1011` / ECE `0.0439`; `u5725` `v5.2` `16w×64s` vs raw `32`g = **`24W-8L-0D = 75.0%`, `+190.8 Elo` `[+55.3, +326.4]`, Seat0 `62.5%` / Seat1 `87.5%`, `2-0=8 / 1-1=8 / 0-2=0`, McNemar `p=0.0078`**, `540.78 ms/move`).
  - `[x]` **Telemetry fixes (`main.rs`)**: observe state in `on_notification` to fix `end_reason` (`100%` `"concede"`) & `r1_first_end_who` (`0/198`).
  - `[x]` **Metal small-batch wins**: fuse 5-bank pointer BMMs into 1 BMM (`model.rs`, `0.0 ULP`) + finer **`{8, 16, 24, 32, 48, 64}`** GPU buckets (`search_nn.rs`, recovering `11.3%` mean / `28.8%` p90 wasted evals).
  - `[x]` **KOTH supervisor hardening (`ts/src/koth/koth_room.ts`)**: jittered `409 Conflict` / no-room exponential backoff (`15s→30s→60s + 0..3s`) with `SIGTERM`-interruptible sleep; **by-design default `swap_forfeit` and default deck-name room title restored** per maintainer request (optional `--keep-forfeit` and `--hide-deck` opt-in flags kept).
- **Part 2 (`[x]` verified: `146/146` tests, `bridge-parity` `28/28` `0 io_errors / 0 parity_errors`, Metal release rebuilt)**:
  - `[x]` **`ST-IBI`**: `opp_min_known_dice` (conservative per-lane lower bound via `ResetDiceEM`) + Arcane Legend slot-0 pinning (`OppLegendHint::OnlyHandSlot`/`Impossible`/`Unconstrained`, verified in `game.ts:156-167`).
  - `[x]` **`DiceFlow` + `generate_reroll_shortlist`** (`crates/retaim-proto/src/dice_opt.rs`): 1:1 upstream `checkDice` against `pb::Action.required_cost` + `allow_tuning_any_dice` with fail-closed fallback to `auto_selected_dice`; verified **`0 GiTcgIoError`** across `3,562` live wire RPCs.
  - `[x]` **Fail-closed continuation replay (`session.rs`)**: recovers `SelectCard` (`PendingRequestCtx::SelectCard`) AND mid-skill `ChooseActive` (`213062` *Sparkborne Magic* `onUseSkill` continuations), guarded by `verify_replay_matches_canonical` (canonical `actor_obs` parity preserved `0.0 ULP`); also fixed `ext[50332024]` *Lyresong* empty-queue `onPlayCard` miss and `observe_state_only` `last_phase` sync.
  - `[x]` **Opt-in `forward_search_with_oracle` + `--ood-tail-thresh` (`model.rs`, `search_nn.rs`, `arena.rs`, `main.rs`) + `depth=3 / 160 nodes / 4ms` defensive lethal guard** (uses strictly public/known opponent hand & `min_known_dice`). `arena` A/B gates queued before changing defaults.
- **v6.0 Non-Breaking Prep & M4 Hardware Micro-Benchmark (`[x]` verified)**:
  - `[x]` **Clean RL Core & `SlicedMuon`** (`train/retaim_train/{sliced_muon,pfsp,train}.py` + `25/25` Python tests passing in `train/tests/`): `SlicedMuon` lifts `d=384 L=6` coverage to **`96.50%`** (`8.99M / 9.32M`); fixed `pfsp.py` batch EMA cap (`<= 0.15`) and generalist `exploiter_ratio` fallback; added `--sp-only-value-loss`, `--pwin-z-weight`, `--lr-schedule wsd`, `--reg-ema-tau`, `--rnad-eta-end`, and `blackwell-v6-prep` preset.
  - `[x]` **M4 Metal (FP16) & AMX (FP32) `bench_fast_leaf` (`iters=40`, Metal shared with 8 live KOTH bots)**:
    - `v6.0 Alt-A1-Fixed + H3 + Qwen Gate` (`11.07M`, `+23.5%` params vs `v5.0` `8.96M`): Metal `B=1: 1.827ms (1.40×)`, `B=8: 3.170ms (1.67×)`, `B=16: 6.858ms (1.28×)`, `B=32: 21.514ms (0.84×)`; AMX `B=1: 5.493ms (1.06×)`, `B=8: 19.965ms (1.04×)`, `B=16: 33.856ms (1.04×)`, `B=32: 71.392ms (0.98×)`.
    - `v6.0 Distilled Fast Leaf` (`5.39M`, `10.28 MiB` FP16): Metal `B=1: 0.559ms (4.56×)`, `B=8: 0.694ms (7.62×)`, **`B=16: 0.982ms (8.94×)`**, **`B=32: 1.123ms (16.19×, 28,495 sps)`**; AMX `B=1: 0.691ms (8.46×)`, `B=8: 2.926ms (7.11×)`, **`B=16: 4.528ms (7.76×)`**, **`B=32: 8.203ms (8.53×)`** — **PASSES `> 2.5×` gate on both backends!**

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
1. **Stage 1 — Generalist Foundation** (`[x]` **COMPLETE at `u5725` (`1.5008B` steps)**: `blackwell-384-l6` `d=384 h=6 L=6`, `decks/universal.toml` 11,260 decks, `pt_bw_d384_l6_univ_u5725.ema.safetensors` published under `weights/v5.0-gi7.3-bw-d384-l6-univ-1500m`, `Muon`, `SDPA`, `compile=default` @ **`25,790–25,862 sps`**; `u5100` vs `u5725` statistically indistinguishable under MH OR = `1.415, p=0.4705` and OOD-controlled Brier `p=0.525`; `u4500..u5725` stalled due to `kl/ent = 38.4×` freeze — see #4 Entry #4).
   - **Hard Branching Gate**: `≥ +150 Elo` (95% CI lower `> +100`, 400 paired games) over `m4_v4_linnea_1vn`, Linnea H2H parity/win, `≥ 50%` WR both seats on top 5 archetypes, positive Brier skill score & `ECE ≤ 0.06` (`n ≥ 100` matches).
2. **Stage 2 — 3-Lane 1vN Spoke + Exploiter League**: warm-start focus-deck specialists (`莉邪-5`, etc.) from Foundation with R-NaD KL anchor + cross-specialist PFSP + lightweight Exploiter slot + 25% mirror self-play.
3. **Stage 3 — Offline Batched Reanalyze-ExIt**: generate batched `64`-sim Gumbel SO-ISMCTS targets on high-entropy/tactical states (`V_pub`/`p_win` calibrated) + short KL+BCE distillation cycle.
- **6-Week GI Patch Refresh**: `mise run sync` → append-only `vocab_registry.json` preserves existing `id_emb` rows → incremental Foundation `--resume` → specialist refresh → `arena` gate → `model/*` release.

---

## 5. Phase 4 — `v6.0` (9-Subagent Verified Minimal Architecture & Clean RL Upgrade)

> **Estimated Blackwell Spot Cost**: **`$33–$45`** for `1.5B–2.0B` steps (at `~28.5k sps` keeping `NUM_ENTITY_TOKENS = 96`).

### 4A. Minimal Encoder & `Alt-A1-Fixed + H3` Backbone Upgrade ([Issue #3](https://github.com/piovium/retaim-invokation/issues/3))
- `[x]` **Landed `v6.0` (`Alt-A1-Fixed + H3 + Qwen Gate`, `GLOBAL_FEAT_DIM = 132`, `STATIC_SEM_V2`, upstream `4f9cf0ba`, `23,517` decks, single-process Rust KOTH)**: `emit_registry.ts:2650` `0/631` char-skill fix, `belief_fc1` `rms_norm`, `N(0,0.02)` init, reused-KV `[9]×32` ptr cross-attn, Qwen per-head sigmoid gate `[UNVERIFIED-AGENT]`, `H3` residual heads, `Context-64` retained (reclaimed slots + `GLOBAL_FEAT_DIM = 132`).
- `[x]` **Live KOTH & real-match hardening (`43f988e`, `c7ed0ce`, `dc45650`, `e20bc95`)**: Kusava `323008` `cardPlayed` drift fix, AOT `GENERATED_DICE_KIND`/`CONVERT_ALL_DICE` `opp_min_known_dice`, `paired_crn_diff_std` replacing pooled `w_v_m2`, `def_guard` fast-action soft penalty, Lethal DFS `is_term`-before-`nrng`, `35s` SSE idle read timeout, **compact uniform 3-single-char `#<slot>🔥<streak><3chars><ver>` room titles with 56 community aliases (`e20bc95`, live 10/10 rooms)**, and **P0 `MinStdRng::new` high-bit clamp fix (`dc45650`)** (`sp_s0_wr: 27.1% → 49.9%`, `kl/ent: 7.93 → 5.93`).
- `[x]` **Stage-1 → Stage-2 `v6.0-final` Blackwell training (COMPLETE; VM `TERMINATED`)**: Stage 1 `5,200u` (`u5200` `pool_vs_search_d2 = 100.0%`) + Stage 2 `525u` (`40% v6_curriculum / 60% universal_v6`, `--seed 2026`, `0` NaN). CUDA Arenas: `v6_final` vs `v6_s1` **`+21.7 Elo`** (`meta 512g`, ECE `0.0350→0.0230`) & **`+8.8 Elo`** (`universal_v6 1024g`, ECE `0.0159`); `v6_final` vs `u4000` **`+43.7 Elo` (`p=0.0001`, `288W-224L`)**; `16×64` vs raw **`+88.7 Elo` (`p=0.0078`, `8-24-0`)**; M4 Metal IEEE F32 parity **`5.77e-5`** (`argmax=100%`, max `|act|=336.54`). Promoted live to 10/10 KOTH rooms (**`63.2%`** clean R2+ `36W-21L`, `+25.9 pp` on Top-5 repeat humans). See #4 Entry #6.
- `[ ]` **Distilled `DeepSets + SharedHand W=512 L=4 (2×FF)` MLP Fast Leaf**: benchmark cleared (`8.94×` Metal / `7.76×` AMX `B=16`); post-`v6.0` distillation deferred to [Issue #5](https://github.com/piovium/retaim-invokation/issues/5) until accuracy cliff on slot-sensitive tactical states is gated (see Section 6).

### 4B. Clean RL Core (Zero Staleness, Unfrozen Exploration)
- `[~]` **`SlicedMuon` optimizer wrapper (`96.50%` coverage on `d=384 L=6`)**: implemented in `train/retaim_train/sliced_muon.py` (`dim=0` slicing into `[d, d]` blocks before Newton-Schulz, 100% checkpoint compatible). Active `blackwell-v6` run uses **`optimizer=adamw`**, `ffn_mult=2`, `actor_h3_blocks=0`, `critic_h3_blocks=1`; revisit `SlicedMuon` + higher WD for `v6.1/v7`.
- `[~]` **`gamma=1.0, lambda_critic=0.98–0.99` + `sp`-only value loss masking**: implemented (`--sp-only-value-loss`, `--pwin-z-weight`; active `blackwell-v6` runs `pwin_z_weight=0.50`) + terminal-only MC Brier logging.
- `[~]` **Unfreeze policy plasticity (fixes `kl/ent = 38.4×` stall)**: **WSD LR schedule** + **co-decayed `rnad_eta` / `ent_coef`** + `pfsp.py` true EMA `alpha <= 0.15` (`P1-1`) landed (`kl/ent` stays **`5.93`** at `u4335`); active `blackwell-v6` runs `reg_ema_tau=0.0` (EMA `reg_net` opt-in for future runs).
- `[~]` **Activate `focus_decks` + `exploiter_ratio` + two-phase meta curriculum**: `pfsp.py` dead gate fixed & Stage-2 `40% v6_curriculum / 60% universal_v6` auto-queued post-`u5200`.

### 4C. Long-Term Horizons
- `[~]` **Native `Muon` + `SlicedMuon` / AdamW hybrid**: implemented in PyTorch `train/` (`torch.optim.Muon`, `SlicedMuon`, `AdamW`).
- `[ ]` **Opponent next-action-type auxiliary CE head** (7-class, `w=0.05`) for hidden-hand reads & generalist transfer.
- `[ ]` **Offline lethal-solver BC buffer**: async CPU `search.rs` on `1–2%` of states caching missed forced 1-turn lethals (`p < 0.5`) with small BC loss (`w=0.05–0.1`).
- `[ ]` **Full payoff-matrix LP-PSRO** for generalist `universal` (23,517-deck) / 3-deck competitive ban/pick tournament equilibrium.
- `[ ]` **Burn 0.23+ / CubeCL hardware rides**: Metal 4 NAX (`matmul2d` on M5/M6), working CUDA Graph capture, and profile-gated custom `#[cube]` FlashAttention if scaling `S >= 64–128`.

### 4D. Post-`v6.0-final` Audited Backlog (Closed [#5](https://github.com/piovium/retaim-invokation/issues/5) → Carried to [#6](https://github.com/piovium/retaim-invokation/issues/6))
1. **Top 3 High-ROI Zero-Retrain Inference Upgrades** (gate each via `retaim-ai arena --games 128` kill-switch):
   - `[ ]` **Strictly gated Fast-Action Subtree Reuse (`SearchCarryover`, ~150 LOC)**: reuse `SoTree` + `particles` + `eval_cache` only on same-turn, observer-acting, zero-draw, zero-RNG-advance, zero-opp-change transitions (no double-buffering / no 4.5s critical-turn expansion under 10-room single-GPU KOTH). Pass: equal `--deadline-ms 1500` CI lower `> 0` (or `>= +10 Elo`), `0` stale-tree assertions.
   - `[ ]` **A/B-gated Split-Head Coalesced `--opp-oracle-leaf` (0-LOC Phase-0 first, then ~100 LOC)**: run `128g arena` on `v6_final` first (`ROADMAP` never gated `--opp-oracle-leaf`); only if `> +10 Elo` (CI lower `> -15`, no Brier/ECE regression), remove the FIFO barrier on `EvalMsg::LeavesWithOracle` (`inference.rs:729`) and skip `oracle_win_logit_only` on own leaves (`search_nn.rs:4176`).
   - `[ ]` **Fix `search_nn.rs:2902` hallucinated dice in defensive guard + PV-aware `dice_opt` tie-break (~60 LOC, `0` GPU calls)**: replace `expected_dice_from_belief` with conservative `min_known_dice` inside `find_defensive_opp_lethal_candidates_tracked`, and add a narrow tie-break preserving `pv_actions[0]` dice in `dice_opt.rs`.
   - `[ ]` *Runner-up*: add a 10-line intra-particle `(pid, state_hash)` duplicate hit-rate counter before building within-particle TT (build only if hit rate `> 10%`).
2. **Day-0 Deck-Building Kill-Switch Experiment**:
   - `[x]` Completed (`3b1972d`, `1,785.7s`, `total_legends <= 1`): Stage A `Spearman ρ(v6_final, v6_s1) = 0.9624`; **Conditional GO** for `retaim-deck-refine` ONLY with `>= +3 pp` Stage-A significance gate + held-out search check (`Furina-Columbina-Lauma` `-2×321029 -> +2×331202`: `+8.01 pp` → **`+15.63 pp` / `+65.9 Elo` H2H** under held-out `8×32`; noise-floor `+0.20 pp` swap regressed `-7.81 pp`). See #4 Entry #6.
3. **Deferred `v6.1 / v7` Training & Minimal High-Signal QA Pack**:
   - `[ ]` `u4000` Red-Team findings: prune/fix `10` dead threat buckets (`2,3,11,12,13,14,16,23,24,31`) driving `belief_fc2.bias` (`6.84 → 9.26`), monitor FP16 `|x| = 1024` `fast_rms_inv` cliff (headroom `12.1×` at `u4000`, projected `6.6×` at `u5200`), and revisit `SlicedMuon` + higher WD for `v6.1/v7`.
   - `[ ]` `P1-2` SP-only `adv_mean` centering (`rl_targets.rs:345`, currently `+0.010σ` noise in `v6_s1`).
   - `[ ]` `P1-4` decide whether to tighten `total_legends <= 1` / `total_blessings <= 1` stricter than upstream `utils.ts:62,113-117` (and guard `mutate_deck` resonance fallback).
   - `[ ]` `P2-1` non-zero mod-`M` clamp before `RngV2::new_exact(seed)` (`vec_env.rs:314,542`).
   - `[ ]` Single-source shared search CLI flag table (`main.rs` + `koth.rs`) + roundtrip test, causal search invariants (Belief Head sensitivity on template-matched opp, `paired_crn_diff_std` non-inversion + `early_low_var` reachability, `def_guard` fast-action safety), and GitHub CI `python-cpu` job (`train/tests/`).
4. **Live Hardening, Probes A/B1/B2/C & Zero-Retrain `v6` Upgrades (`db97b35` → `9b52282` → `7085370`)**:
   - `[x]` **`db97b35` (7 live-match Red-Team fixes)**: revived `EndPhase` & chained `SelectCard` shadows, non-char hidden `usagePerRound` tracking + self-heal, `shared_sse_client()`, tightened `opp_legend_hint`, subtracted `pinned_counts` in belief dice sampler, quiet routine 404 logs (`28/28` `bridge-parity`, clean R2+ `13W-8L = 61.9%`, `0` drifts / `0` deadline hits).
   - `[x]` **`9b52282` (Probes A, C, B1, B2)**:
     - **Probe A — Burn fused FlashAttention (`model.rs`)**: **`1.56×–1.81×` Metal FP16 speedup** under 10-room KOTH (`B=1: 3.366→1.861ms`, `B=8: 4.853→3.118ms`, `B=16: 8.505→5.136ms`, `B=32: 16.689→9.230ms`, `p90 20.85→10.00ms 2.08×`); `f32` parity improved **`5.77e-5 → 3.84e-5`** (`argmax=100%`).
     - **Probe C — Sanitized `decks/live_meta.toml`**: `175` anonymized unique decks (`+41` exact 3-char teams), exact-trio miss rate on `753` clean human rows **`20.19% (152/753) → 0.27% (2/753)`**.
     - **Probe B1 — Can Chang `+88.7 Elo` split (`decks/meta.toml`)**: `raw+tactical` vs `raw` (`128g`): **`64W-64L-0D`, `+0.0 Elo` `[-59.9, +59.9]`, `p=1.0000`** (`0-64-0`); `raw+tactical` vs `16×64` (`64g`): **`23W-41L-0D` (`35.94%`), `-100.4 Elo` `[-188.2, -12.7]`, `0-23-9`, McNemar `p=0.0039`** → search gain comes almost entirely from multi-step horizon/belief search.
     - **Probe B2 — Reroll & Tuning Oracle Regret (`64g`, CRN `K=8`)**: `RerollPreset(0..16)` (`556` decisions) mean preset gap **`0.00043/reroll`** (`0.00372/game`, `0/556 > 0.05`, 3× smaller than policy error `0.00129/reroll` → keep 16 presets); `ElementalTuning` `burn_die` (`527` all / `330` multi) mean regret **`0.00120/tune`** (`14/527 > 0.01`, max `0.1136`).
   - `[x]` **`7085370` (Zero-retrain belief/search upgrades + TT fix)**:
     - Always-on sparse 1-to-1 **`OT Tech-Swap` + conjugate EB shrinkage** (`w_team = min(0.90, n/(n+4))`, pair fallback `< 8`, `opp_card_prior.rs`): offline LOO `live_meta.toml` (`278` cases, `4,575` unseen card queries) **`unseen NLL 1.3445 → 1.2791 (-0.0655 nats/card)`**, top-1 recall `0.7413 → 0.7357`.
     - **`hash_lethal_state` fix (`search_nn.rs`)**: stopped hashing `ext.non_initial_played[opp]` (hidden-info TT invariant).
     - Opt-in flags implemented & **kept OFF** after `64g` `8×32` `decks/meta.toml` Metal Arena gates: **`--rpo-mcts`** (`33W-31L`, **`+10.9 Elo` `[-73.5, +95.2]`, `p=1.0000`**, `108.31 vs 110.48ms`, Brier `0.0722 vs 0.0676`); **`--meucci-ep`** w/ hypergeometric multiplicity (`30W-34L`, **`-21.7 Elo` `[-106.2, +62.7]`, `p=0.5000`**, Brier `0.1098 vs 0.1169`); **`--dro-beta`** (`m=2`, `K>=8`, `min_cnt>=8`, default `0.0`).
   - `[ ]` **Queued Wave-4 Red-Team-A Zero-Retrain Items**:
     - **`Origami-Dice` (`dice_opt.rs:550-583`)**: fix provably inverted marginal `score_remaining_dice` (`{1 Omni, 1 Anemo}` scores `190` for 1 action vs `{1 Pyro, 1 Cryo}` `120` for 2 actions) via exact `aligned`-aware branch-and-bound/DP.
     - **Background-Normalized Forensic LR (`+ln q(x)` on swap branch) + `C_llr` calibration** upgrading `OT Tech-Swap` (`opp_card_prior.rs`).
     - **`Blue-Noise ΔΣ` 1D Golden-Ratio template sampling + particle shuffle** (`search_nn.rs`, `opp_card_prior.rs`; `|count_i - K p_i| < 1`).
     - **Opportunity-Gated Negative Evidence** (strictly unconditional ops, capped log penalty) + optional `Solera` `v6_s1`+`v6_final` WiSE-FT soup A/B + wire-safe `pb_id` draw-round age tracking (`io.ts:568`).

---

## 6. Phase 5 — `v7.0` Research & Training Roadmap (Wave 1–4 Red-Team Survivors — [Issue #6](https://github.com/piovium/retaim-invokation/issues/6))

- `[ ]` **Fix `model.py:485-540` `id_dropout` double-bug (~10 LOC, #1 priority)**: mask ONLY `id_vec`/`eq_vec`, keeping `STATIC_SEM_V2` (`sem_vec`/`eq_sem`) intact (enable `0.10–0.15` cards/skills/equip, `0.05` chars).
- `[ ]` **Turn-Clock Mori-Zwanzig GAE (`rl_targets.rs:217-220`, ~5 LOC, zero FFI)**: `Δτ = 0.0` iff `next_round == cur_round && same_actor`, else `1.0` (exact telescoping cancels intermediate critic errors, lifts R1→R4 credit `2.94×`: `0.085 → 0.250`).
- `[ ]` **`Constant-Q` equal-entropy 32 threat buckets (`encoder.rs:214-306`)**: replace `10/32` dead buckets across `my_pile[32]`, `opp_public_played[32]`, and `critic_priv[32..64]` at `0` extra FLOPs/VRAM/shapes (keep `GLOBAL_FEAT_DIM=132`, `PRIVILEGED_DIM=64`).
- `[ ]` **Pure-TS AOT 1–2 hop GTS-AST `STATIC_SEM_V3` (`emit_registry.ts`) + `vocab_prefix_hash`**: deterministic `spawnedEntIds` graph folding fixes `76.4%` collision (zero Python/LLM, `0.00ms` serving); `vocab_prefix_hash` for patch-day Day-0 cold-start.
- `[ ]` **Reclaim `Context-64` empty slots (`71.2%` empty) → expand `MAX_HISTORY: 8 → 16..24` (`0` extra tokens)** + pack wire-legal post-mulligan `opp_hand_tenure` (`io.ts:568` `pb_id` verified) into `GLOBAL_FEAT_DIM`.
- `[ ]` **`Platoon-Split` `(is_sp, seat)` advantage centering (`rl_targets.rs:345-457`, supersedes `P1-2`)**: shared global `adv_scale`, `< 256`-step fallback.
- `[ ]` **`lm > 0.5` minibatch compaction (`-12.5%` opt time, zero bias) + `Lean-PPG` (`E_pi=1, N_pi=4 E_aux=1`)** + **dual-head `z_target` self-bootstrap fix** + **`Opp-Intent` aux + `M=1 --reg-ema-tau 0.02` A/B** (before any fancier `reg_net` cascade).
- `[ ]` **`Geometric Criadera PFSP` 4 age-band rack (`pfsp.py:185-232`)**: protect `anchors[4]`, drop hard `ema_wr > 0.90` eviction (use priority floor `0.015 → 0.005` or `games>=60 && ema_wr>0.95`).
- `[ ]` **`Platoon-Boundary` NRS spillover aux heads (`aux_nrs_energy_diff`, `aux_nrs_summon_diff`, `w=0.04`)**: `forward_all` only, mask `is_done==1`, clamped `i8` (`+2 B/env/step`).
- `[ ]` **Bounded backbone A/B (at most 2 runs, `>= 300M` steps / `>= 600g`)**: `Block AttnRes (G=3)` + `ffn_mult=3` (`~14–15M`) vs `d=384 L=8` (`~15M`); optional LERP-only residual stabilization (no weight-norm) / `HL-Gauss p_win`.
- `[ ]` **Mirror-Locked `100u` BR Exploiter probe (`<$1` Blackwell) + `<= 10%` char-coverage floor**: trigger coarse LP-PSRO only if BR WR `>= 58%`.
- `[ ]` **Fixed-Team `2×`-playset/package crossover + Replicator-Mutator/LP-Nash deck evolution + R0-only hard-archetype priority** (builds on Day-0 `+65.9 Elo` kill-switch).
- `[ ]` **Multi-event scripted `GameV2` flux probe columns (`+16..24` dims appended to AST `STATIC_SEM_V2`)** — bundle with breaking `v7` schema only.
- `[ ]` **Stage-3 Bounded Selective Reanalyze-ExIt (`50k–100k × 16w×64s`)** using pre-treatment randomized AIPW (`DR-ExIt`, superseding post-treatment `WPA` weighting; see #6) + optional Stage-2.5 parallel 5-bank `Q(s,a)` + Prior-Directed RL + `~$3` R0 Opening Specialist (`SwitchHands`/`ChooseActive`).
- `[~]` **Wave-5 Unified Scientific Blueprint + Waves E0–E3 Engineering Overhaul** (see [Issue #6](https://github.com/piovium/retaim-invokation/issues/6) for full spec & gates):
  - `[~]` **Wave E0 (`SGD 0`)**: `release-fast` (`lto="thin" cgu=16`) + `retaim-build-info` + `static_sem.bin`; `model.py:485-540` `id_dropout` fix + CI `python-parity` + `arena` provenance/`runs/ledger.jsonl`; SSOT `schema/model_spec.toml` + `xtask codegen`; `GameV2` `3→1` `legal_actions_into` + `copy_active_into`.
  - `[ ]` **Wave E1–E3 + Tiers A–C**: `Tier A` zero-retrain probes → `Wave E1` Blackwell zero-sync BF16 + atomic Spot ops + `retaim-data`/`retaim-search` split + `.gts` `analyze_semantics.ts` → `Tier B` RL screens (`SlicedSOAP+Critic-GGN`, `Twin-CRN`/`DR-CFPG`/`MG-TurnClock-LuckRB-GAE`, `IMEX-Strang+PEG-AA`, `Bilinear IDS`) → `Wave E2` FP8/CUDA Graphs + `B=2048–4096` ping-pong GPU search + `Async-PEG` → `Tier C` `500k` ExIt arch bake-off (`GTS-Sheaf-Bus`, `R0-HyperNet`, `Sheaf-SDPA`, `2×Mini-Evoformer`, `ADT`, `IBP/SBI-NRE`, `HJI-CBF`, `PMP`, `V_jump`) → `v7.0` run + `Wave E3` `retaim-infer-metal` & 30-room KOTH.

---

## 7. Explicit Non-Goals & Rejected Traps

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
| `303181` (*Wind & Freedom*) in `skip_next_turn` | `[-]` | False Wave-1 hypothesis from deprecated `v4.0.0.gts`; v7.3.0 does NOT skip turn. Actual root cause of the `213062` mid-skill bug was dropped pending `onUseSkill` on mid-skill `ChooseActive`. |
| `RerollDoneEM.count` & `SelectOption` encoding | `[-]` | Server always sends `count = 0` to opponent at `game.ts:1227-1231`; `0` v7.3.0 cards use `selectOption`. |
| `SymCombat` | `[-]` | Breaks `0.0 ULP` parity on non-visible vars (`123031`/`124032`) and slows encoding `10×`. |
| `Context-96` & `Core-48` | `[-]` | `Context-64` is `71.2%` empty (`p99 = 32, max = 35` across `8,533` RPCs); move summaries to `GLOBAL_FEAT_DIM = 144` *(landed as `132` in `v6.0`)* and tuck `opp_known_hand[4]` into 4 reclaimed Context slots (`96` tokens unchanged). |
| `Smolgen`, `Split-QKV`, `d=192 L=3` Fast Leaf Transformer | `[-]` | `Smolgen` adds overhead without clear payoff here; `Split-QKV` is dominated by `SlicedMuon`; `d=192 L=3` loses `2.5–3×` to distilled `DeepSets+SharedHand W=512 L=4` MLP. |
| `ASC-ARP` static POR, pure-CPU `ASO` depth-14 beam, `TM-ASS` `MacroKey` | `[-]` | Static POR is unsound vs `94` `OnPlayCard` listeners; depth-14 CPU beam / `MacroKey` add complexity or latency without soundness under hidden info. |
| `CRB-GAE`, `p_win` HL-Gauss, `aux_init_price`, Shrink-and-Perturb, human-replay BC/seeding | `[-]` | Redundant or harmful vs `N=2048, T=128, γ=1.0`, `sp`-only value masking, clean `N(0,0.02)` init, and WSD LR + EMA `reg_net`; small human replay sets overfit compared to `1.5B–2.0B` RL steps. |
| Cross-particle observer re-merging in `SoTree` (`search_nn.rs:323`) | `[-]` | Mixes hidden-hand `Q` across coherent particles (e.g., opp holding lethal vs dead cards), breaking Bayesian conditioning, `SoTree::backup`, and `paired_crn_diff_std`. Only *within-particle* `(pid, state_hash)` TT is sound. |
| Unsound `∀` hidden-hand endgame solver, non-root Gumbel `v_mix`, tail value-only split | `[-]` | `∀` ignores unknown 0-cost Fast Actions; `v_mix` at 5–30 visit opp nodes mismatches SO-ISMCTS; splitting waves halves cross-room Metal coalescing while `apply_actor_h3` is still needed for `p_win`. |
| SMC policy-likelihood belief filtering on 1-GPU 10-room KOTH | `[-]` | `B=32..64` per opp move competes on the same Metal GPU while sharp `π_θ` risks ESS collapse on human bluffs/combo-holds. |
| `--weight-opp-templates` (128g M4 Metal Arena A/B) | `[-]` | Scored `61W-67L-0D (47.66%, -16.3 Elo, McNemar p=0.5811)` on `u2000`; keep OFF. (`--belief-hand-order` deferred until post-P0-fix `v6_final`: `67-61`, Brier `0.1134 vs 0.1062`.) |
| Uncalibrated hard-abort `sp_s0_wr > 0.18` / fixed `top1_share > 0.25` watchdogs | `[-]` | False-fires on healthy runs with seat edge or small/weighted deck pools; log/warn only for `sp_s0_wr` and scale diversity checks relative to `num_decks`. |
| Expanding `RerollPreset(0..16)` action space | `[-]` | Probe B2 (`556` rerolls, `64g`, CRN `K=8`): mean preset gap `0.00043/reroll` (`0/556 > 0.05`), **3× smaller** than policy error (`0.00129/reroll`). |
| Wave-3 Cross-Domain kills (`OpAL-Expectile`, `O(7)` Hall-Cone, `Obs-Merge`, `Split-Half/Jarzynski`, `SpecSearch-MTP`, `Tsallis/Entmax`, `LeJEPA/SIGReg`, `SWR-PPO`, `RMA-IB`, `Immuno-PFSP` mid-game, `TOC-Slack`) | `[-]` | Binary `y∈{-1,+1}` makes `OpAL-Expectile` a tautology; `O(7)` Hall-Cone fails on Charged even-parity, `321008`, `321014`/`330002` `dice==0`, `321010`, Omni tuning ban, `auto_select`; `Obs-Merge` breaks Bayes/CRN; `n=1..6` breaks Split-Half/Jarzynski; hand-slot shift kills `SpecSearch-MTP`; `Tsallis` kills support/`-inf`; `SiLU >= -0.2785` breaks `SIGReg`; `SWR-PPO` biases `p_win`; `RMA-IB` hits oracle-actor trap (`arena_ab_opp_oracle32.json` `p=1.0`); mid-game `Immuno-PFSP` hits IIG paradox; `TOC-Slack` leaks non-visible vars. |
| Wave-3 Heavy/2nd-model kills (`DeckMDLM`, `SDV-BlunderNet`, `χ-Tensor B=8`, `DCA/Keystone-CI`, `Empower-GITCG`) | `[-]` | 2nd-model/dual-backend tax or `B=8` OOD perturbation; `DCA` loses 30-card template coherence; `Empower` distorts calibrated `p_win` (already handled in `dice_opt.rs`). |
| Wave-4 Wild kills (`Solera Erlang-3`, `SH-PCA/w_boot`, `Sidechain` KL ducking, `LZ-PFSP/LZ78`, `ECOC-Belief`, `Flavor-Network`/`TS-FEK` `mutate_deck`, `pH`-gated `hp_shaping`, `RE24` 75-cell) | `[-]` | `M=1 reg_ema_tau=0.02` not even tested yet; `SH-PCA` dominated by Turn-Clock Mori-Zwanzig (`Δτ=0⇒λ=1.0`); `w_boot` creates short-game survivorship bias; `Sidechain` ducks belief right after policy shifts; `LZ-PFSP` pins glitch checkpoints; `ECOC-Belief` is a category error on multi-label ternary indicators; `RE24` starves cells at `n=118–198`. |
| Wave-4 Zero-Retrain kills (`fast_rms_inv` `0.0625`, `BP-Coalesce`, `CTW-Habit`, `ZigZag-TMA`, `Maillard`, `Wallenius` elem deconvolution, `MIoC`/`CognateInit` v6) | `[-]` | `0.0625` raises FP16 subnormal/FTZ cliff 4× (`15.8×` gain blowup at `rms=0.05`); `9b52282` FlashAttention already erased `B=32` cliff (`3,467 vs 2,566 evals/s`); KOTH has no opp identity (`CTW-Habit` poisons challengers); `ZigZag-TMA` confuses outcome variance with VOI; `Maillard` duplicates `adaptive_early_stop_reason`; `resetDice.conversionTargetHint` is active char elem, not tuned card; `MIoC` starves at `n_seen=3..6` / `|Σ|=300–600`. |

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
| **v2.8** | **2026-12-21** | **9-Subagent Frontier Audit, `v5.2` Plan & Revised `v6.0` Spec ([Issue #3](https://github.com/piovium/retaim-invokation/issues/3))**: Reconciled `u5100` vs `u5725` (`pfsp.py:64` 1-batch EMA noise; MH OR=`1.415, p=0.4705`; `kl/ent = 38.4×` freeze). Audited `118` live `v5.1` matches (`opp_unseen_visits/sims = 0.876`, `1.55%` `eval_cache`, `100%` `"concede"` telemetry bug, KOTH `swap_forfeit`/title leak, `11.3%` GPU bucket waste). Added **`v5.2`** Part 1 (`84ba490`) & Part 2 plan, revised **`v6.0`** (`$33–$45` Spot: `emit_registry.ts:2650` `0/631` char-skill fix, `belief_fc1` `rms_norm`, `N(0,0.02)` init, **`Alt-A1-Fixed`**, **DROP `Context 64→96`** → **`GLOBAL_FEAT_DIM=144`**, Qwen gate `[UNVERIFIED-AGENT]`, `STATIC_SEM_V2`, Clean RL Core), plus 7 rejected-trap rows. |
| **v2.9** | **2026-12-21** | **`v5.2` Part 2 Complete, `v6.0` Clean RL Core & M4 Metal/AMX `bench_fast_leaf`**: Shipped `ST-IBI` (`opp_min_known_dice` + `OppLegendHint`), `DiceFlow` (`dice_opt.rs`, 1:1 `checkDice`), fail-closed `SelectCard`/mid-skill `ChooseActive` replay (`verify_replay_matches_canonical`), `ext[50332024]` empty-queue `onPlayCard` fix, opt-in `forward_search_with_oracle` + `--ood-tail-thresh`, and `depth=3` defensive lethal guard (`146/146` tests, `bridge-parity` `28/28` `3,562` RPCs `205,185` notifs `0 io_errors` `0 parity_errors`). Restored KOTH default `swap_forfeit` & deck title (keeping `--keep-forfeit`/`--hide-deck` & `409` backoff; scaled live KOTH `6 → 8` rooms). Added `SlicedMuon` (`96.50%` coverage), `pfsp.py` `<=0.15` alpha & exploiter fallback, `blackwell-v6-prep`. M4 `bench_fast_leaf`: `Alt-A1-Fixed+H3+QwenGate` (`11.07M`) `1.28–1.67×` Metal / `1.04–1.06×` AMX at `B=1..16`; `Fast Leaf` (`5.39M`) **`8.94×` Metal / `7.76×` AMX at `B=16`** (`16.19×` Metal at `B=32`) — clears `> 2.5×` gate. |
| v2.10 | 2026-12-22 | Fixed `dc45650` P0 `MinStdRng::new` high-bit clamp, landed Stage-2 `P1-1`/`P1-3`/`P1-5` fixes + high-bit `with_decks` diversity test, recorded 5-subagent audit & Red-Team-verified post-`v6.0` backlog/traps; see #4 Entry #5. |
| v2.11 | 2026-12-22 | Safe Cleanup Batch 1 (removed `ts/src/koth/`, legacy oracle `compat`, dead v1 `types.rs`, unused aliases/helpers, fixed 4 flaky `opp_card_prior` tests, synced `README`/`AGENTS`/`ROADMAP` & Issues `#3`/`#4`/`#5`); recorded `u4000 vs u2000` Arena (`+71.6 Elo`, promoted live with `e20bc95` 56-alias uniform 3-char titles) & `u4200`/`u4300` `32-0`. |
| v2.12 | 2026-12-22 | Completed `v6.0-final` Blackwell training & CUDA Arenas (`+43.7 Elo` vs `u4000`, `16×64` `+88.7 Elo` vs raw), Day-0 deck-building kill-switch (`ρ=0.9624`, Conditional GO), VM `TERMINATED`, live 10-room rollout (`63.2%` clean WR), and 11 Red-Team zero-retrain fixes (`a541d6d..c772995`); see #4 Entry #6. |
| **v2.13** | **2026-12-23** | **Live hardening + Probes A/B1/B2/C + Zero-retrain `v6` (`db97b35..7085370`) + Wave 3–4 Cross-Disciplinary Red-Team synthesis**: Shipped `db97b35` (7 live-audit fixes, `13W-8L=61.9%`), `9b52282` (Burn FlashAttention `1.56×–1.81×` Metal FP16, `decks/live_meta.toml` `175` decks cutting exact-trio miss `20.19%→0.27%`, Probes B1 `16×64` `+100.4 Elo` vs `raw+tactical` `p=0.0039` & B2 `RerollPreset` gap `0.00043/reroll`), and `7085370` (always-on `OT Tech-Swap`+EB `-0.0655 nats/card` NLL, `hash_lethal_state` TT fix, opt-in `--rpo-mcts` `+10.9 Elo p=1.0`, `--meucci-ep` `-21.7 Elo p=0.5`, `--dro-beta`). Added Phase 5 (`v7.0`) survivors (incl. `id_dropout` bug, Mori-Zwanzig GAE, `Constant-Q` 32 buckets, `Platoon-Split`, `Criadera` PFSP, `Platoon-Boundary` aux) + Wave-4 zero-retrain queue (`Origami-Dice`, Forensic LR, `Blue-Noise` 1D sampling) + grouped Wave 3–4 kills. |
| **v2.14** | **2026-12-23** | **Opened `[v7.0 RFC & Backlog]` ([Issue #6](https://github.com/piovium/retaim-invokation/issues/6), sub-issue of #4), closed [#5](https://github.com/piovium/retaim-invokation/issues/5)** carrying all remaining open items to #6, updated #4 Baton (`78b5cc5`), and expanded Phase 5 with remaining Wave 1–2 `v7` survivors (`STATIC_SEM_V3` + `vocab_prefix_hash`, `MAX_HISTORY 8→16..24`, `opp_hand_tenure`, `Block AttnRes`/`d=384 L=8` A/B, BR Exploiter probe, `<=10%` char floor, Stage-2.5 `Q(s,a)` + Prior-Directed RL, R0 specialist). |
| **v2.15** | **2026-12-23** | Archived unified Wave-5 Scientific + Waves E0–E3 Engineering Overhaul dual blueprint on [Issue #6](https://github.com/piovium/retaim-invokation/issues/6) (`SGD <= 300` cap, `g4-standard-48` Spot primary) and kicked off Wave E0. |
