# Retaim Invokation Roadmap

> **Living Document — v2.4 (2026-12-21)**
> Updated after **Universal Foundation launch (`blackwell-384-l6`, `decks/universal.toml` 11,260 decks, `b3642ba` / `0f059c6`)**: synced upstream `6f792049` (`190/190` Vitest traces), hardened `ShadowSession` (`EventFrame` stack + two-pass parser + AOT opp generated-hand pinning + `InitActives` `0.010` prior floor), fixed GPU/CI `Device::flex()` build break, aligned `mise.toml` + `train/mise.toml`, and launched **`pt_bw_d384_l6_univ`** (`9.32M` params, **`25,862 sps`** steady, `upd=200` `vsSearch(d=2)`: `meta=85.9% pool=89.8% unseen=89.1%`).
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
- `[x]` **Zero-alloc `Copy` micro-kernel (`GameV2`)**: 157 chars, 1,220 entities, 3,520 skills, 12 extensions, 391 `$` queries, 807 filters, 2,266 sharded hooks, **11,599 verified TOML decks**; Layer 4.5 deterministic live Protobuf `ShadowSession` parity (`28/28` decks across `greedy` `3,562` RPCs, `random` `4,671` RPCs, `reverse-concurrent` `4,594` RPCs, `0 parity_errors`), `105/105` workspace tests.
- `[x]` **Atomic sync & compile-time headroom**: `SKILL_PACKED_LUT` shrunk to `u16` (`<= 21 KiB` CPU L1d guard on `v5.0`, `0 B` CPU L1d for `STATIC_SEM`), atomic `xtask sync --apply` + `vocab_registry.json` / `vocab.rs` / `generated_share_ids.rs` regen & CI check, `wgpu` + TS `typecheck` in CI.
- `[x]` **Spot-safe atomic checkpoints & CUDA Split-K foundation (`bc80b1f`, `57365c6`)**: `SIGTERM` graceful checkpoint handler, `ckpt_stem` strips both `.bpk` and `.mpk`, zero-cat 2-phase Ping-Pong, CUDA inference Split-K (`RETAIM_CUDA_INFER_SPLIT_K`), `RETAIM_CUDA_TARGET_M`, 2-stage parallel `bias` + `latent_queries` backward.
- `[x]` **Phase 1A live-play search fixes**: bounded-prior Gumbel halving + finalist empirical Q-pick, inner-wave deadline checks, `all_placeholder` attachment preservation, `RerollDice` deduplication, adaptive time budget (`[0.4s, 9.0s]`) + early stopping, `rayon` parallel wave descent, GPU-only `F16` inference cast.

### Remaining Evaluation Gap (Historical Wave 1 Root Causes Resolved)
1. **Live human gap masked by saturated evals**: `focus_vs_search_d2_wr` saturates quickly (16-game noise) while early live human games stood at **14W–10L** (**11W–10L / 52.4%** excluding instant forfeits). Needs offline `retaim-ai arena` Elo ladder & replay calibration tooling.
2. *(Resolved in Waves 1–4)*: `V_pub` dropped + `lm_denom` KL fix + `SelectCard`/5-bank/`MAX_LEGAL_ACTIONS=80`/`MAX_COMBAT_STATUSES=8`/`vocab_registry.json` landed + PyTorch Blackwell `49.3k sps` (`d=256`) / `25.9k sps` (`d=384 L=6`) landed.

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

## 3. Phase 2 — `v4.5`: Non-Breaking Serving & Search Efficiency

> **Target**: Interleaved before/with Wave 3 live serving · **Zero retraining**

- `[ ]` **Same-turn deterministic fast-action subtree reuse**: re-root `SoTree` across consecutive own deterministic fast actions (fast `Switch`, `Food`, `Weapon`/`Artifact`, `Tuning`, non-draw events — zero opponent move, dice roll, or draw).
- `[ ]` **Live-only Post-Search Dice-Payment Optimizer**: score legal non-default `used_dice` subsets via 1-step lookahead of remaining playable lines while keeping the RL action space compact.
- `[ ]` **Multi-Deck Bot Router & Reproducible Model Cards**: manifest mapping deck triple/archetype → specialist or generalist `.bpk` + search budget; versioned lobby names; git-tracked `arena` Elo tables per `model/*` release.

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
1. **Stage 1 — Generalist Foundation** (`[~]` **RUNNING** on `retaim-g4-sg`: `blackwell-384-l6` `d=384 h=6 L=6`, `decks/universal.toml` 11,260 decks, `5725` upd ≈ **`1.5B` steps** @ **`25,862 sps`** ≈ `~16h`, `Muon`, `SDPA`, `compile=default`).
   - **Hard Branching Gate**: `≥ +150 Elo` (95% CI lower `> +100`, 400 paired games) over `m4_v4_linnea_1vn`, Linnea H2H parity/win, `≥ 50%` WR both seats on top 5 archetypes, positive Brier skill score & `ECE ≤ 0.06` (`n ≥ 100` matches).
2. **Stage 2 — 3-Lane 1vN Spoke + Exploiter League**: warm-start focus-deck specialists (`莉邪-5`, etc.) from Foundation with R-NaD KL anchor + cross-specialist PFSP + lightweight Exploiter slot + 25% mirror self-play.
3. **Stage 3 — Offline Batched Reanalyze-ExIt**: generate batched `64`-sim Gumbel SO-ISMCTS targets on high-entropy/tactical states (`V_pub`/`p_win` calibrated) + short KL+BCE distillation cycle.
- **6-Week GI Patch Refresh**: `mise run sync` → append-only `vocab_registry.json` preserves existing `id_emb` rows → incremental Foundation `--resume` → specialist refresh → `arena` gate → `model/*` release.

---

## 5. Phase 4 — `v5.5 / v6.0` (Wave 3): Long-Term Horizons

- `[~]` **Native `Muon` + AdamW hybrid**: already implemented & running in PyTorch `train/` (`torch.optim.Muon` + `AdamW`); only legacy Burn `burn_optim::Muon` remains optional/unimplemented.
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
