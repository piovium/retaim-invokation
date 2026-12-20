# Retaim Invokation Roadmap

> **Living Document — v1.0 (2026-12-20)**
> Synthesized from a 4-specialist audit and cross-challenge review (RL & Architecture, Search & Live Play, Systems & Compute Economics, and Adversarial Red-Team / Evaluation & Patch Lifecycle) grounded directly in the v4.0 codebase and 24 live human matches on `play.piovium.org`.
>
> Revisit and update checkboxes, Elo gates, and priorities after every major milestone or 6-week Genius Invokation TCG balance patch.

**North Star**: Build an open-source, patch-resilient Genius Invokation TCG AI ecosystem that consistently defeats strong tournament players across top meta archetypes *and* plays arbitrary community decks at low latency—on single-GPU cloud budgets (GCP Spot L4 / RTX 4090–5090) and Apple Silicon desktops.

**Status Legend**: `[x]` Done · `[~]` In Progress · `[ ]` Planned · `[-]` Explicitly Rejected

---

## 1. Current Baseline Snapshot (`v4.0` — 2026-12-20)

### Verified Strengths
- `[x]` **100.000% zero-diff GI v7.3.0 parity** (`UPSTREAM.toml` @ `bdaeec63`): 189/189 official Vitest traces, zero-sync live oracle fuzzing (`--real-dice` & `--always-omni`), zero ignored fields, zero per-card runtime hacks.
- `[x]` **Zero-alloc `Copy` micro-kernel (`GameV2`)**: 157 chars, 1,220 entities, 3,520 skills, 12 extensions, 391 `$` queries, 807 filters, 2,266 sharded hooks; Layer 4.5 live Protobuf `ShadowSession` parity (`28/28` meta & classic decks, `3,655` RPCs, `0 parity_errors`).
- `[x]` **SOTA v4.0 `RetaimNet` & 1vN training**: 80-token unified chronological entity encoder (`ACTOR_OBS_DIM = 1328`, `VOCAB_SIZE = 5400`), PerceiverIO + QK-Norm + SwiGLU + Dual-Bank Card × Target Pointer + Decoupled `V_pub` + Asymmetric Oracle Critic + 64-dim Belief Head, Rao-Blackwellized R-NaD + Stratified PFSP (static-shape single-opponent Metal fast path), 339 verified TOML decks (`meta`, `classic`, `community`, `focus_linnea`).
- `[x]` **Observability & multi-platform CI/CD**: 6-target GitHub Actions Release workflow, granular `.metrics.jsonl` (`grad_norm`, `v_pub_ev`/`v_oracle_ev`, focus seat WRs, PFSP tier WRs, per-archetype 1vN eval), automatic `runs/matches/*.json` + `*.think.jsonl` (5-ply PV, full board snapshot, `match_end`).
- `[~]` **M4 Metal `d=128` 1vN overnight run (`m4_v4_linnea_1vn`)**: ~160M+ steps (`upd ~19,500 / 30,000`), `v_pub_ev ≈ 0.94`, `100%` vs `Search(d=2)` across all 5 top archetypes.

### Honest Audit Gaps (Why We Need This Roadmap)
1. **Live human gap masked by saturated evals**: `Search(d=2)` has been pegged at `100%` for 14+ consecutive evals (`16` games / `8` per archetype, fixed seeds), while across 24 completed live human games on `play.piovium.org`, the bot stands at **14W–10L** (**11W–10L / 52.4%** excluding 3 instant forfeits with `≤ 5` RPCs).
2. **Gumbel prior-collapse veto (urgent live-play bug)**: Action logits collapse to `0.9999996 vs 1e-7` (`Δroot_lp ≈ 15–20`), overpowering `gumbel_sigma(Q)` even after 4,000+ sims (`room162` rpc 88 chose `q=-0.543` over `-0.527`; `room8858` rpc 28 chose `q=-0.625` over `-0.563`).
3. **`V_pub` OOD overconfidence**: 32 live RPCs show `|best_q - v_pub| > 0.6` (e.g., `room4889` rpc 32–33: `v_pub = +0.97 / +0.95` while search crashed to `best_q = -0.94 / -0.98`), driven by Huber slope saturation near `±1` and 1vN training's ~90% win-rate bias.
4. **Search & serving blind spots**:
   - `all_placeholder` skips opponent hand synthesis whenever the opponent has *any* hand attachment (`crates/retaim-ai/src/search_nn.rs:494`), leaving `Changing Shifts` (`332004`) placeholders.
   - `RerollDice` does not deduplicate presets producing identical `dice_to_reroll` (`crates/retaim-proto/src/action_map.rs:83`), burning `10,676` sims on duplicate moves in `room3206` RPC #3.
   - `SelectCard`/`SelectOption` candidates are never encoded (`crates/retaim-core/src/encoder.rs:708`: only `actor_out[6] = -1.0`), forcing blind guesses.
   - Static per-move cap (`main.rs:688`) wastes 3–4s on trivial `prior > 0.98` moves while slamming the `6.0s` cap mid-halving on critical turns (`room8678`: 10 timeouts).
   - `ShadowSession` card-counting (`opp_seen_initial_defs`) and `root_belief[8..32]` hand/pile bag features are unused during determinization.
5. **Imminent 6-week GI patch cliffs (v7.3 → v7.4+)**:
   - `emit_registry.ts` sorts `chars/entities/skills` numerically by `official_id`, so adding one card mid-range shifts `def_idx` and **silently scrambles `id_emb` rows on `--resume`**.
   - Headroom is tight: `TOTAL_LUT_BYTES` is `26,437 / 28,672 B` (~2–3 patches), `ENTITIES` `1220/1400`, `SKILLS` `3520/3800`, `TAG_MAP` `53/64` bits.
   - `crates/retaim-core/src/generated_share_ids.rs` (`b21dfa29`) is already stale relative to `UPSTREAM.toml` (`bdaeec63`) because `xtask sync` does not regenerate it.
   - `--resume` drops the 20-slot `StratifiedPfspPool`, Spot preemption lacks a `SIGTERM` atomic save handler, and Metal FP16 static `amp_loss_scale = 128.0` lacks a finite-grad guard.

---

## 2. Phase 1 — `v4.1`: Search Fixes, Honest Elo, Spot & Patch Hygiene

> **Target**: Weeks 1–2 · **Zero retraining & zero checkpoint format break**

### 1A. Search & Live-Play Correctness
- [ ] **Fix Gumbel prior-collapse veto** (`crates/retaim-ai/src/search_nn.rs`): smooth & floor root prior logits during halving (`lp_eff[a] = (root_lp[a] / 2.5).max(-4.0)`), and select finalists with `visits >= 128` by pure empirical `Q` (or mild LCB `Q - 0.1 / sqrt(N)`).
- [ ] **Fix `all_placeholder` attachment bug** (`crates/retaim-ai/src/search_nn.rs:494`): synthesize unattached opponent hand/pile placeholders individually while preserving attached UIDs (e.g., Conductive).
- [ ] **Collapse duplicate `RerollDice` presets** (`crates/retaim-proto/src/action_map.rs:83`): deduplicate root candidates yielding identical `dice_to_reroll` masks and sum their priors (reclaims ~50–70% Phase 2 search budget).
- [ ] **Adaptive time budgeting & early stopping** (`crates/retaim-ai/src/main.rs:688`): scale per-move cap by `t.current` bank time, phase, legal branching, policy entropy, and Q-margin (`<200ms` on trivial `prior > 0.98` moves; `8–12s` on critical round-2/3 turns).
- [ ] **Deterministic multi-ply Fast-Action Lethal DFS** (`crates/retaim-ai/src/search_nn.rs:808`): bounded DFS (depth `≤ 5`, `<5ms`) over zero-opponent-response fast actions + final combat kill (`observer == current_actor`).
- [ ] **`rayon` parallel wave descent + GPU-only FP16/bucketing**: parallelize CPU tree descent/encoding across the wave on all backends; enable `F16` live inference and fixed batch buckets (`16/32/64`) strictly on `metal`/`cuda`/`wgpu`—keep **`F32`** on `flex`/`amx` (verified in `burn-flex-0.22.1`: non-GEMM ops fall back to scalar `f16 -> f32 -> f16` loops). Benchmark `amx` vs `flex` wave latency before locking bot defaults.

### 1B. Honest Evaluation & Post-Mortem Tooling
- [ ] **`retaim-ai arena` (offline Elo ladder)**: maintain 5–6 immutable anchor checkpoints per patch + a frozen 20-deck stratified benchmark pool (top 5 archetypes). Run **200 paired mirror games** per pairing (95% Wilson CI `≈ ±6.8%` / `±45 Elo`), compute **Bradley-Terry / BayesElo**, and enforce a mandatory **Search-Delta Gate (`Search vs Raw > +50 Elo`)**.
- [ ] **Decouple in-loop eval** (`crates/retaim-ai/src/ppo.rs`): drop saturated 16-game `Search(d=2)` from the GPU hot loop; run 32 paired GPU-batched games vs 1 frozen anchor every 1,000 updates + **windowed (last-500-game)** PFSP win-rates.
- [ ] **`retaim-ai analyze` blunder CLI + PII sanitizer**: resolve `official_id → EN/ZH` names via `REGISTRY_V2`, flag top Q-cliffs (`|Δbest_q| > 0.35`) and critic hallucinations (`|best_q - v_pub| > 0.5`) with PV, and strip room/player identifiers before sharing logs publicly.
- [ ] **`retaim-ai eval-replays`**: score `v_pub` and policy against human matches (`runs/matches/*.json`) — report **Brier score, 10-bin ECE, and top-1 human action agreement**.

### 1C. Cloud Spot Resilience, Patch-Cliff Buffer & CI
- [ ] **Spot-safe atomic checkpoints + PFSP resume + FP16 guard**: handle `SIGTERM`, write `<stem>.tmp` → atomic `rename`, persist the 20-slot `StratifiedPfspPool` weights/stats and RNG state on `--resume`, and skip `optim.step` if gradients contain `Inf`/`NaN` on Metal FP16.
- [ ] **Atomic `cargo xtask sync --apply`**: stage `v2/generated/`, `generated_share_ids.rs`, and `game_version` in a temp dir before swapping; make `check-upstream` fail CI if `generated_share_ids.rs` commit header drifts from `UPSTREAM.toml`.
- [ ] **Extend compile-time headroom**: shrink `SKILL_PACKED_LUT` from `[u8; 4]` to `u16` (15 used bits → `TOTAL_LUT_BYTES` drops from `26.4 → 19.4 KiB`, ~15+ patches headroom) and widen `tag_bit` from `u64 → u128`.
- [ ] **CI & Release hardening**: add Linux `cuda` archive to `.github/workflows/release.yml`; add `wgpu`/`amx` compile checks and TS `typecheck` to `.github/workflows/ci.yml`.

### Phase 1 Exit Criteria
- Zero lower-Q picks from collapsed priors on regression replays (`room162` rpc 88, `room8858` rpc 28).
- `Search(16w×64s)` beats `Raw` by **`> +50 Elo`** on `retaim-ai arena`.
- Verified `SIGTERM` → atomic checkpoint → `--resume` roundtrip preserving `StratifiedPfspPool`.
- `generated_share_ids.rs` matches `UPSTREAM.toml` in CI (`cargo xtask check-upstream`).

---

## 3. Phase 2 — `v4.5`: Hidden-Info Mastery & Multi-Deck Serving

> **Target**: Weeks 3–5 · **Zero or minimal retraining**

- [ ] **Bayesian opponent card-counting & archetype deck posterior**: track exact remaining copy counts (`2 - seen`) in `ShadowSession` (`opp_seen_initial_defs`), infer deck posterior from `(3 opp chars, seen cards)` over `decks/*.toml` + meta archetypes, and consume `root_belief[8..64]` (including hand/pile bag `[8..32]`) inside `sample_belief_determinization`.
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
  - Switch `V_pub` head from Huber to **BCE / WDL win-probability** (proper scoring rule eliminating `+0.97` hallucinated confidence).
  - Add legal-action **logit z-loss** (`1e-4 * mean(logits^2)`) to prevent unbounded Action-phase logit ratcheting under `rnad_sync`.
  - Switch `PfspEntry` win-rates to **EMA (`α=0.05`)** so opponent priorities stay fresh.
- [ ] **Full 2-phase Ping-Pong + Async Eval**: overlap Half-B CPU step with `t+1` Half-A GPU inference; unlock Ping-Pong for `n >= 256` on M4/M5 Pro/Max; move periodic anchor eval off the GPU critical path.

### 3B. `d=256` Generalist Foundation (GCP Spot L4 / RTX 4090–5090)
- [ ] Train `d=256, h=8, L=5` Foundation with stratified curriculum (**70% top-25 meta / 20% community tail (310 decks) / 10% synergy-random**) for ~500M–800M steps (~15–24h on Spot L4 ≈ `$7–11`, or ~2–4h on RTX 4090/5090).

#### Hard Foundation Branching Gate (MUST pass before spawning specialists)
1. **`≥ +150 Elo`** (95% CI lower bound `> +100`) over `m4_v4_linnea_1vn` on the frozen 20-deck `arena` benchmark.
2. **`≥ 50%` win-rate on both seats** across all 5 top archetypes (`莉邪` / `月绽放` / `卡维` / `冰草` / `冻结`).
3. Human-replay `v_pub` calibration: **Brier `≤ 0.22`** and **ECE `≤ 0.08`**.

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
| Cross-turn subtree reuse / opponent-turn pondering | `[-]` | Opponent actions and dice rolls invalidate `>90%` of subtrees; defer to `v6.0+`. |
| Custom standalone Web replay frontend or hosted leaderboard server | `[-]` | Maintenance/ops sink. Use `retaim-ai analyze` CLI + existing `genius-invokation` viewer + git-tracked Arena Elo tables. |

---

## Revision Log

| Version | Date | Summary |
| --- | --- | --- |
| v1.0 | 2026-12-20 | Initial living roadmap from 4-specialist codebase, metrics, and 24-match live log cross-challenge audit. |
