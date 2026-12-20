# Retaim Invokation Roadmap

> **Living Document — v1.4 (2026-12-20)**
> Synthesized from a 3-pass multi-model audit: (1) 4-specialist codebase/log cross-challenge, (2) independent `Gemini Helium (XHigh)` fact-check & red-team review, and (3) fresh-context `inherit`-model source verification grounded directly in the v4.0 codebase and 24 live human matches on `play.piovium.org`.
>
> Revisit and update checkboxes, Elo gates, and priorities after every major milestone or 6-week Genius Invokation TCG balance patch.

**North Star**: Build an open-source, patch-resilient Genius Invokation TCG AI ecosystem that consistently defeats strong tournament players across top meta archetypes *and* plays arbitrary community decks at low latency—on single-GPU cloud budgets (GCP Spot L4 / RTX 4090–5090) and Apple Silicon desktops.

**Status Legend**: `[x]` Done · `[~]` In Progress · `[ ]` Planned · `[-]` Explicitly Rejected

> [!IMPORTANT]
> **Working Hypotheses — Verify Against Reality, Not Authority**
> - Every milestone, diagnosis, numeric gate, and rejected trap in this document (including Section 6) is a **falsifiable working hypothesis**, not a fixed prescription.
> - **Empirical results always override this roadmap**: live human match logs (`runs/matches/`), paired Arena Elo / BayesElo deltas, `RETAIM_PROFILE=1` measurements, and new GI patch behavior take precedence over any written assumption.
> - **Challenge before executing**: future agents and contributors should re-verify the current code, hardware/framework capabilities (e.g., Burn/CubeCL updates), and actual failure modes before building a phase—and should freely drop planned items, change ordering, or revive ideas from Section 6 whenever new evidence supports it.
> - **Close the loop**: update checkboxes and append a short note to the [Revision Log](#revision-log) whenever experiments confirm, falsify, or reprioritize a hypothesis.

---

## 1. Current Baseline Snapshot (`v4.0` — 2026-12-20)

### Verified Strengths
- `[x]` **100.000% zero-diff GI v7.3.0 parity** (`UPSTREAM.toml` @ `bdaeec63`): 189/189 official Vitest traces, zero-sync live oracle fuzzing (`--real-dice` & `--always-omni`), zero ignored fields, zero per-card runtime hacks.
- `[x]` **Zero-alloc `Copy` micro-kernel (`GameV2`)**: 157 chars, 1,220 entities, 3,520 skills, 12 extensions, 391 `$` queries, 807 filters, 2,266 sharded hooks; Layer 4.5 live Protobuf `ShadowSession` parity (`28/28` meta & classic decks, `3,655` RPCs, `0 parity_errors`).
- `[x]` **SOTA v4.0 `RetaimNet` & 1vN training**: 80-token unified chronological entity encoder (`ACTOR_OBS_DIM = 1328`, `VOCAB_SIZE = 5400`), PerceiverIO + QK-Norm + SwiGLU + Dual-Bank Card × Target Pointer + Decoupled `V_pub` + Asymmetric Oracle Critic + 64-dim Belief Head, Rao-Blackwellized R-NaD + Stratified PFSP (static-shape single-opponent Metal fast path), 339 verified TOML decks (`meta`, `classic`, `community`, `focus_linnea`).
- `[x]` **Observability & multi-platform CI/CD**: 6-target GitHub Actions Release workflow, granular `.metrics.jsonl` (`grad_norm`, `v_pub_ev`/`v_oracle_ev`, focus seat WRs, PFSP tier WRs, per-archetype 1vN eval), automatic `runs/matches/*.json` + `*.think.jsonl` (5-ply PV, full board snapshot, `match_end`).
- `[~]` **M4 Metal `d=128` 1vN overnight run (`m4_v4_linnea_1vn`)**: ~163M+ steps (`upd ~19,900 / 30,000`), `v_pub_ev ≈ 0.94`, `100%` vs `Search(d=2)` across all 5 top archetypes.

### Honest Audit Gaps (Why We Need This Roadmap)
1. **Live human gap masked by saturated evals**: `focus_vs_search_d2_wr` has been pegged at `100%` for 16 consecutive evals (`16000..19900`), while general `vs_search_d2_wr` still swings `0.75–1.0` and `focus_archetype_wr` dips to `0.75` (`linnea` / `kaveh`) due to 16-game / 8-game noise. Meanwhile across 24 completed live human games on `play.piovium.org`, the bot stands at **14W–10L** (**11W–10L / 52.4%** excluding 3 instant forfeits with `≤ 5` RPCs).
2. **Gumbel prior-collapse veto & coarse deadline overshoot (urgent live-play bugs)**:
   - Action logits collapse to `0.9999996 vs 1e-7` (`Δroot_lp ≈ 15–20`, 221/772 live `so_ismcts` RPCs have top prior `> 0.99`), overpowering `gumbel_sigma(Q)` even after 4,000+ sims (`room162` rpc 88 chose `q=-0.543` over `-0.527`; `room8858` rpc 28 chose `q=-0.625` over `-0.563`) at `search_nn.rs:1130–1131`.
   - Deadline checking is only wave-granular (no check inside `search_nn.rs:1012`), allowing up to 1 full wave overshoot on tight clocks (note: breaking the inner `while` at `L999–1001` does still fall through to the `L1112–1135` re-sort).
3. **`V_pub` OOD overconfidence**: 32 live RPCs show `|best_q - v_pub| > 0.6` (e.g., `room4889` rpc 32–33: `v_pub = +0.97 / +0.95` while search crashed to `best_q = -0.94 / -0.98`). Root cause: `huber_elementwise(diff, 1.0)` is exact MSE for `|diff| ≤ 1.0`, so overconfidence stems from 1vN training's **~91.2% focus win-rate base rate** plus `V_pub` distilling mixed discounted `ret_t` (outcomes + `hp_shaping` + `-eta·k_t`).
4. **Search & serving blind spots**:
   - `all_placeholder` skips opponent hand synthesis whenever the opponent has *any* hand attachment (`crates/retaim-ai/src/search_nn.rs:494`), leaving `Strategize` (`332004`) placeholders.
   - `root_belief[32..64]` is trained only on `opp.hands` (`encoder.rs:982–1025`), not `opp.pile`, and live synthesis ignores already-played copies (resampling exhausted staples).
   - `RerollDice` does not deduplicate presets producing identical `dice_to_reroll` (`crates/retaim-ai/src/search_nn.rs:939–962`), burning `10,676` sims on duplicate Geo-keep moves in `room3206` RPC #3.
   - `SelectCard`/`SelectOption` candidates are never encoded (`crates/retaim-core/src/encoder.rs:708`: only `actor_out[6] = -1.0`), forcing blind guesses.
   - Static per-move cap (`main.rs:688`) wastes 3–4s on trivial `prior > 0.98` moves while letting critical turns run right up to the `6.0s` cap (`room8678`: 10 RPCs `≥ 5.5s`, 1 hit the `6.0s` cap at `rpc 16`: `6001ms`, while `t.current = 92–186s`).
   - `ShadowSession.opp_seen_initial_defs` (`session.rs:203`) is a `HashSet<u32>` (cannot count `2 - seen` copies) and is unused during determinization, along with `root_belief[8..32]`.
5. **GPU live-inference precision gap (verified `.bpk` vs `.rnad.mpk`)**: `save_full_training_checkpoint` saves **F32 master weights** into `.bpk` (`ppo.rs:2484–2485`, 3.6 MB; only `.rnad.mpk` is 1.8 MB F16). Thus `flex`/`amx` already runs F32; the real gap is that `bot`/`eval` on `metal`/`cuda`/`wgpu` currently runs **F32** unless explicitly cast to `F16` (while keeping a defensive `F32` load guard on `flex`/`amx` if an `F16`/`.rnad.mpk` file is ever passed).
6. **Imminent 6-week GI patch cliffs (v7.3 → v7.4+)**:
   - `emit_registry.ts` sorts `chars/entities/skills` numerically by `official_id`, so adding one card mid-range shifts `def_idx` and **silently scrambles `id_emb` rows on `--resume`**.
   - Headroom is tight: `TOTAL_LUT_BYTES` is `27,461 / 28,672 B` (includes `HISTORY_ROW_LUT` + `NIBBLE_F32_LUT`, ~2–3 patches left), `ENTITIES` `1220/1400`, `SKILLS` `3520/3800`, `TAG_MAP` `52/64` bits.
   - `crates/retaim-core/src/generated_share_ids.rs` (`b21dfa29`) is already stale relative to `UPSTREAM.toml` (`bdaeec63`) because `xtask sync` does not regenerate it.
   - `ckpt_stem` (`ppo.rs:899–901`) only strips `.mpk`, NOT `.bpk`, so `--resume checkpoints/foo.bpk` silently fails to locate `.state.json`, `.optim.mpk`, and `.rnad.mpk`.
   - `--resume` drops the 20-slot `StratifiedPfspPool`, Spot preemption lacks a `SIGTERM` atomic save handler, and Metal FP16 static `amp_loss_scale = 128.0` lacks a finite-grad guard.

---

## 2. Phase 1 — `v4.1`: Search Fixes, Honest Elo, Spot & Patch Hygiene

> **Target**: Weeks 1–2 · **Zero retraining & zero checkpoint format break**

### 1A. Search & Live-Play Correctness
- [x] **Fix Gumbel prior-collapse veto & inner-wave deadline check** (`crates/retaim-ai/src/search_nn.rs`): bounded-prior `halving_score` caps relative log-prob penalty to `[-4, 0]` with visit-decayed prior weight, finalist re-ranking among visited edges (`visits >= 64 && visits >= max_visits / 2`) uses empirical `Q + 1e-4 * clamp(rel_lp, -4, 0)`, and Stage-2 wave descent checks `deadline` before each simulation.
- [x] **Fix `all_placeholder` attachment bug** (`crates/retaim-ai/src/search_nn.rs`): synthesizes unattached opponent hand/pile placeholders individually while preserving attached UIDs (e.g., Conductive).
- [x] **Collapse duplicate `RerollDice` presets** (`crates/retaim-ai/src/search_nn.rs`): deduplicates root candidates via `reroll_preset_to_keep_mask_v2` / `reroll_keep_mask_to_pool` **before** `candidates.truncate(m_init)`, aggregates log-probs (LSE) and edge priors, and short-circuits when only 1 unique pool remains.
- [x] **Adaptive time budgeting & early stopping** (`crates/retaim-ai/src/main.rs`, `search_nn.rs`): `compute_adaptive_move_cap` scales per-move cap by `t.current` bank time, phase, round, and legal branching (`[0.4s, 9.0s]`), plus live-deadline early stopping when top-1 decisively leads top-2.
- [x] **Deterministic multi-ply Fast-Action Lethal DFS** (`crates/retaim-ai/src/search_nn.rs`): bounded DFS (depth `≤ 4`, `≤ 128` nodes, `< 4ms`) over zero-RNG, zero-draw, observer-only fast actions ending in a guaranteed combat kill.
- [x] **`rayon` parallel wave descent + GPU-only `F16`/bucketing**: parallelizes CPU determinization and leaf encoding across waves (`>= 16` leaves); `load_checkpoint_for_inference` casts `.bpk` to `F16` on `metal`/`cuda`/`wgpu` with fixed batch buckets (`16/32/64`) and keeps `F32` defensively on `flex`/`amx`. *(AMX vs Flex latency benchmark remains to be recorded.)*

### 1B. Honest Evaluation & Post-Mortem Tooling
- [ ] **`retaim-ai arena` (offline Elo ladder)**: maintain 5–6 immutable anchor checkpoints per patch + a frozen 20-deck stratified benchmark pool (top 5 archetypes). Run **400 paired mirror games** per pairing (95% Wilson CI `≈ ±34 Elo`), compute **Bradley-Terry / BayesElo**, and enforce a mandatory **Search-Delta Gate (`Search vs Raw > +50 Elo`)**.
- [ ] **Decouple in-loop eval** (`crates/retaim-ai/src/ppo.rs`): drop saturated 16-game `Search(d=2)` from the GPU hot loop; run 32 paired GPU-batched games vs 1 frozen anchor every 1,000 updates + **windowed (last-500-game)** PFSP win-rates.
- [ ] **`retaim-ai analyze` blunder CLI + PII sanitizer**: resolve `official_id → EN/ZH` names via `REGISTRY_V2`, flag top Q-cliffs (`|Δbest_q| > 0.35`) and critic hallucinations (`|best_q - v_pub| > 0.5`) with PV, and strip room/player identifiers before sharing logs publicly.
- [ ] **`retaim-ai eval-replays`**: score win-probability calibration against held-out matches (`runs/matches/*.json` or frozen bot-vs-anchor games) — report **Brier skill score, 10-bin ECE (gated at `n ≥ 100` matches), and top-1 human action agreement**.

### 1C. Cloud Spot Resilience, Patch-Cliff Buffer & CI
- [~] **Spot-safe atomic checkpoints + `ckpt_stem` `.bpk` fix + PFSP resume + FP16 guard**: `SIGTERM` graceful save & `ckpt_stem` `.bpk` fix landed in `bc80b1f`; atomic `<stem>.tmp` → `rename` checkpoint/optim/json saves added. *Remaining: persist 20-slot `StratifiedPfspPool` + RNG state on `--resume`, and add finite-grad guard on Metal FP16.*
- [x] **Atomic `cargo xtask sync --apply`**: stages `v2/generated/` in `target/v2_generated_staging` before swapping atomically, regenerates `generated_share_ids.rs` atomically from `vendor/genius-invokation/packages/assets-manager/src/data/share_id.json` (`cargo xtask regen-share-ids`), and `check-upstream` now fails CI on commit-header drift.
- [~] **Extend compile-time headroom**: `SKILL_PACKED_LUT` shrunk from `[u8; 4]` to `u16` (`TOTAL_LUT_BYTES <= 21 KiB` compile-time guard, `27,461 → 20,421 B`) with `const` overflow assertions. *Remaining: widen `tag_bit` from `u64 → u128`.*
- [~] **CI & Release hardening**: added `wgpu` compile check and parallel TS `typecheck` job to `.github/workflows/ci.yml`. *Remaining: add Linux `cuda` archive to `.github/workflows/release.yml` and `amx` compile check.*

### Phase 1 Exit Criteria
- Zero lower-Q picks from collapsed priors on regression replays (`room162` rpc 88, `room8858` rpc 28).
- `Search(16w×64s)` beats `Raw` by **`> +50 Elo`** on `retaim-ai arena`.
- Verified `SIGTERM` → atomic checkpoint → `--resume` roundtrip preserving `StratifiedPfspPool`.
- `generated_share_ids.rs` matches `UPSTREAM.toml` in CI (`cargo xtask check-upstream`).

---

## 3. Phase 2 — `v4.5`: Hidden-Info Mastery & Multi-Deck Serving

> **Target**: Weeks 3–5 · **Zero or minimal retraining**

- [ ] **Bayesian opponent card-counting & archetype deck posterior**: upgrade `ShadowSession.opp_seen_initial_defs` from `HashSet<u32>` to `HashMap<u32, u8>` to track exact remaining copy counts (`2 - seen`), exclude exhausted copies from synthesis, infer deck posterior from `(3 opp chars, seen cards)` over `decks/*.toml` + meta archetypes, and consume `root_belief[8..64]` (including hand/pile bag `[8..32]`) inside `sample_belief_determinization`.
- [ ] **Same-turn deterministic fast-action subtree reuse**: re-root `SoTree` across consecutive own deterministic fast actions (fast `Switch`, `Food`, `Weapon`/`Artifact`, `Tuning`, non-draw events—zero opponent move, dice roll, or draw) to cut live latency with 100% subtree validity.
- [ ] **Live-only Post-Search Dice-Payment Optimizer**: after choosing an action, score legal non-default `used_dice` subsets (from `pb::Action` cost) via 1-step lookahead of remaining playable hand/skill/charged-attack lines—keeps the RL action space compact at 110.
- [ ] **Multi-Deck Bot Router & Reproducible Model Cards**: manifest mapping deck character-triple / archetype → specialist or generalist `.bpk` + search budget; rotate curated decks with versioned lobby names (e.g., `Retaim v4.5-1vN (莉邪)`) and adaptive `≤ 2.5s` avg RPC latency; commit reproducible `arena` Elo tables with every `model/*` release.

### Phase 2 Exit Criteria
- Statistically significant `arena` Elo lift from Bayesian determinization + dice-payment optimizer.
- Multi-deck routing live on `play.piovium.org` with `0` illegal responses and `0` mid-halving timeout storms.

---

## 4. Phase 3 — `v5.0`: Patch-Proof Schema + `d=256` Foundation → Specialists

> **Target**: Weeks 5–10 · **Single clean breaking schema & model upgrade** (bundle all breaking changes once!)

### 3A. Bundled Breaking Schema & Architecture Upgrade (`v5.0`)
- [ ] **Append-only `vocab_registry.json` (`VOCAB_SIZE = 8192`)**: decouple dense engine `def_idx` from `id_emb` rows via emitted `*_VOCAB_LUT`; store `vocab_hash` and `arch_cfg` in `.meta.json` and auto-load architecture dimensions in `eval`/`bot` so new cards in GI v7.4/v7.5+ append cleanly without corrupting embeddings.
- [ ] **Encoder & Pointer upgrades** (keeping compact `ACTION_SPACE_SIZE = 110`):
  - Tokenize up to 5 `SelectCard`/`SelectOption` candidates + pointer (eliminating blind `policy_select`).
  - Factorize Mulligan `[58..90]` as additive per-card keep/swap scores from `my_hands[0..5]`.
  - Add dedicated Technique pointer (`109`).
  - Add zero-alloc **card-counting Markov summaries**: own remaining pile + both-sides played/discarded staples (`MAX_HISTORY` expanded to 16).
  - Refresh `PRIVILEGED_DIM` staple list from legacy 32 to data-driven **top-64 current-meta cards**.
  - Scale `RetaimNet` to **`d=256, h=8, L=5, M=16`** latents + cross-FFN.
- [ ] **Calibration & League upgrades**:
  - Add a **separate undiscounted win-outcome BCE head (`z ∈ {0, 1}`)** using **cross-rollout deferred episode outcome labeling** (avoiding truncation bias since `T = 64 < avg_ep_len ≈ 72`), keeping discounted `ret_t` on `V_oracle`/`V_pub` for GAE/RL consistency — and wire **`2·σ(win_logit) - 1`** into `forward_search` so MCTS leaf evaluation actually consumes the calibrated win probability.
  - Add legal-action **logit z-loss** (`1e-4 * mean(logits^2)`) to prevent unbounded Action-phase logit ratcheting under `rnad_sync`.
  - Switch `PfspEntry` win-rates to **EMA (`α=0.05`)** so opponent priorities stay fresh.
- [~] **Full 2-phase Ping-Pong + Async Eval**: zero-cat 2-phase Ping-Pong landed in `bc80b1f` (with `RETAIM_PINGPONG` toggle); *remaining: unlock Ping-Pong default for `n >= 256` on Apple Silicon and move periodic anchor eval off the GPU critical path.*

### 3B. `d=256` Generalist Foundation (GCP Spot L4 / RTX 4090–5090)
- [ ] Train `d=256, h=8, L=5` Foundation with stratified curriculum (**70% top-25 meta / 20% community tail (310 decks) / 10% synergy-random**) for ~500M–800M steps (~15–24h on Spot L4 ≈ `$7–11`, or ~2–4h on RTX 4090/5090).

#### Hard Foundation Branching Gate (MUST pass before spawning specialists)
1. **`≥ +150 Elo`** (95% CI lower bound `> +100` on **400 paired games**) over `m4_v4_linnea_1vn` on the frozen 20-deck `arena` benchmark.
2. **Dedicated Linnea-only head-to-head parity/win gate** vs `m4_v4_linnea_1vn` (prevents earning a free `+150 Elo` solely from the 4 non-Linnea decks).
3. **`≥ 50%` win-rate on both seats** across all 5 top archetypes (`莉邪` / `月绽放` / `卡维` / `冰草` / `冻结`).
4. Win-probability head calibration on **`n ≥ 100` held-out matches**: positive **Brier skill score** and **ECE `≤ 0.06`**.

### 3C. KL-Anchored Meta Specialists & 6-Week Patch Playbook
- [ ] Warm-start Top-5 meta specialists from Foundation via `--resume` + R-NaD KL anchor + **cross-specialist PFSP + 25% mirror self-play** (~50M–100M steps ≈ 2–3h / `~$1` per deck on Spot L4).
- [ ] Standardize the 6-week GI patch refresh workflow: `mise run sync` → incremental Foundation `--resume` (adapting to nerfs/new cards via append-only vocab) → 2h specialist refresh → `arena` regression gate → `model/*` release.

---

## 5. Phase 4 — `v5.5 / v6.0`: Tactical Breakthrough & Long-Term Horizons

- [ ] **Offline Batched Reanalyze-ExIt** (strictly after `d=256` Foundation `V_pub` is calibrated): run 64 concurrent games (`B=512–1024` waves) to generate 100K 64-sim Gumbel SO-ISMCTS targets on tactical/high-entropy states (~1h on Spot L4 ≈ `<$1/cycle`, or free overnight on M5 Pro/Max) + 10 min KL+BCE distillation.
- [ ] **Burn 0.23+ / CubeCL hardware rides**: adopt upstream **Metal 4 NAX** (`matmul2d` on Apple M5 Pro/Max & M6) and **CUDA Graph capture** for lower rollout dispatch jitter.
- [ ] **Long-term research**:
  - **PSRO Tournament Meta-Solver**: Nash equilibrium lineup selection & ban/pick drafting across 3-deck competitive formats.
  - **Selective ReBeL-style subgame belief refinement** on high-stakes round-2/3 hidden-staple nodes (e.g., Lotus Crisp, Send Off, Leave It to Me).

---

## 6. Explicit Non-Goals & Rejected Traps

Decisions reached in the 4-specialist cross-challenge to keep engineering focused on high-ROI work:

| Rejected Idea | Status | Why Rejected |
| --- | --- | --- |
| Online SO-ISMCTS ExIt on every PPO step | `[-]` | ~100× NN eval blowup turns a `$20` run into `$2,000`. Use **Offline Batched Reanalyze-ExIt** after `V_pub` calibration instead. |
| Exploding 110-action RL space for exact dice subsets / 256 reroll bitmasks | `[-]` | Destroys PPO sample efficiency and policy calibration. Solve dice payment as a **live post-search optimizer**. |
| Shadow `ContStack` reconstruction for `SelectCard` search | `[-]` | Fragile and useless while `encoder.rs` hides candidate IDs. Tokenize candidates in `v5.0` encoder instead. |
| FP16 or padded wave buckets on `flex` / `apple-amx` | `[-]` | `burn-flex` falls back to scalar `f16` loops for non-GEMM ops and padding wastes BLAS FLOPs. GPU backends only. |
| Episodic recurrence (GRU / Transformer-XL over 80 steps) | `[-]` | Breaks shuffled-minibatch throughput; card-counting Markov features + 16-step history capture ~95% of the signal. |
| Dense `80×80` Transformer or `d ≥ 512` today | `[-]` | ~20× attention cost wrecks MCTS leaf latency; current ceiling is features & value calibration, not width. |
| MuZero / learned latent world model | `[-]` | We have a bit-exact, zero-alloc, microsecond Rust simulator (`GameV2`); latent rollouts only add compounding error. |
| Multi-GPU DDP / IMPALA distributed RL or GPU port of `GameV2` | `[-]` | Staleness breaks exact R-NaD KL and 2,266 GTS hooks catastrophically warp-diverge; scale horizontally across independent seeds/specialists on single GPUs. |
| Cross-turn / stochastic subtree reuse & opponent-turn pondering | `[-]` | Opponent actions, dice rolls, and draws invalidate `>90%` of subtrees; **same-turn deterministic fast-action reuse** is kept in Phase 2 instead. |
| Custom standalone Web replay frontend or hosted leaderboard server | `[-]` | Maintenance/ops sink. Use `retaim-ai analyze` CLI + existing `genius-invokation` viewer + git-tracked Arena Elo tables. |

---

## Revision Log

| Version | Date | Summary |
| --- | --- | --- |
| v1.0 | 2026-12-20 | Initial living roadmap from 4-specialist codebase, metrics, and 24-match live log cross-challenge audit. |
| v1.1 | 2026-12-20 | Upgraded after independent `Gemini Helium (XHigh)` fact-check: fixed 8 code/log inaccuracies (`focus_vs_search_d2_wr`, `room8678`, `332004 = Strategize`, `TOTAL_LUT_BYTES = 27,461 → 20,421 B`, `tag_bit = 52/64`, Huber/1vN diagnosis, `search_nn.rs` RerollDice target, `HashSet` `opp_seen_initial_defs`), added 3 missed blind spots (deadline-abort stale pick, CPU/AMX `F16` load trap, `opp.pile` belief mismatch), tightened Foundation gates (400 games + Linnea H2H + `n ≥ 100` Brier skill score), and moved same-turn deterministic fast-action reuse into Phase 2. |
| v1.2 | 2026-12-20 | Verified by 3rd-pass `inherit`-model source audit: corrected two false Helium claims (`.bpk` saves F32 master weights, only `.rnad.mpk` is F16; `search_nn.rs:999` break falls through to `L1112` re-sort), added silent `ckpt_stem` `.bpk` `--resume` bug (`ppo.rs:899`), specified cross-rollout deferred `z ∈ {0,1}` labeling + wiring `2·σ(win_logit)-1` into `forward_search`, and refreshed `m4_v4_linnea_1vn` baseline to `upd ~19,900` (`16` consecutive `100%` evals). |
| v1.3 | 2026-12-20 | Added explicit working-hypothesis disclaimer so future agents and engineers continuously revise (or overturn) planned items, gates, and rejected traps based on real empirical tests. |
| v1.4 | 2026-12-20 | Landed Phase 1A search fixes (bounded-prior halving + finalist Q-pick, inner-wave deadline, `all_placeholder` attachment fix, `RerollDice` dedup, adaptive time budget + early stop, deterministic fast-action lethal DFS, `rayon` wave prep + GPU-only `F16`/bucketing), Phase 1C items (`SKILL_PACKED_LUT` `u16`, atomic checkpoints, atomic `xtask sync` + `generated_share_ids.rs` regen/check, `ci.yml` `wgpu` + TS `typecheck`), and synced `bc80b1f` (`SIGTERM`, `ckpt_stem` `.bpk`, zero-cat Ping-Pong). |
