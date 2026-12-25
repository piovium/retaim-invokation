# Retaim Invokation Roadmap

> **Living Document — v3.3 (2026-12-26)**
> Full historical chronicle (`v1.0–v2.27`, Waves 1–5, `v5/v6/v7` details, and full rejected-trap archive) is preserved in [docs/ROADMAP_ARCHIVE.md](./docs/ROADMAP_ARCHIVE.md). Empirical factor verdicts live in [docs/EMPIRICAL_LEDGER.md](./docs/EMPIRICAL_LEDGER.md). Active `v9.0 GTS-Core` campaign tracker: **[Issue #9](https://github.com/piovium/retaim-invokation/issues/9)** (parent: [Issue #4](https://github.com/piovium/retaim-invokation/issues/4); 8-day retrospective & defense tracker: [Issue #18](https://github.com/piovium/retaim-invokation/issues/18)).

**North Star**: Build the strongest open-source, patch-resilient **superhuman** Genius Invokation TCG AI ecosystem — powered directly by our exact executable **`.gts` AST compiler** (`STATIC_SEM_V3` + `--static-sem-only` Day-0 rebake + `v9-Deep` Arm B + deep-horizon search + `Retaim Forge v9` autonomous deck-building) — maintaining **`0.0 ULP` train-serve parity** with `genius-invokation` `packages/server` and disciplined single-GPU Spot cost gates (`<= USD $100 / 1–2 days` for patch retrains).

**Status Legend**: `[x]` Done · `[~]` In Progress · `[ ]` Planned · `[-]` Rejected

---

## 1. Current Baseline & Live Production State (2026-12-25)

- **Live Serving**: 10/10 rooms Native Apple Silicon Metal KOTH (`v7-p1`, tag `v8.9-koth-live` / `832ccd1`, `pt_bw_d384_l6_v7_final.ema.safetensors` + M1 search/belief upgrades, Hardened Option B-Lite, `streak >= 6` cap-4 blind-box, `RETAIM_LIVE_META_OVERLAY=runs/live_meta_overlay.toml`).
  - **Published `v7.0` Weights Release**: `weights/v7.0-gi7.3-bw-d384-l6-final-1317m` (`+35.4 Elo` vs `v6_final` on `256g 8w×32s` `decks/meta.toml`; Burn `flex` `verify-parity` PASS `2.67e-5`).
  - **Live `v7_final` Performance (`538` clean games)**: `70.3%` overall (`S0 72.1% / S1 68.3%`), **`53.3%` vs Strong Repeat Humans** (`R4: 42.3%`, `R5+: 50.0%`), **`35W-1L`** peak streak (`莉奈娅/叶洛亚/林尼`, broken in exact `30/30` mirror).
- **Cloud Compute**: GCP Spot `g4-standard-48` (`retaim-g4-sg`, `asia-southeast1-c`, 1× RTX PRO 6000 Blackwell 96 GB + 48 Zen-5 vCPUs) is **`TERMINATED`** (`$0/hr`) post-`M3.3` while pre-`M4` Wave A / `#15`–`#18` hardening lands.
- **Pinned Upstream**: `piovium/genius-invokation` at `4f9cf0ba` (`v0.23.0+gi-7-3-0`). Upstream `+8` commits (`→ 05be17ee`) are **HELD** while `play.piovium.org` serves `v0.23.0`.
- **Empirical Factor Ledger**: See [docs/EMPIRICAL_LEDGER.md](./docs/EMPIRICAL_LEDGER.md) — every `v9+` training RFC must reconcile against every `KEEP`/`DROP` row.

### Verified Core Ceilings Driving `v9.0 GTS-Core`
1. **Sub-half-round search horizon + `28%` M4 CPU Amdahl wall**: live `32w×128s` reaches `10.63` plies (`0.43` rounds vs `24.4` plies/round); `41.2%` of Action RPCs are strict zero-opp-change, zero-own-draw fast-action chains.
2. **`67.1%` hidden-card surprise crashes + `.gts` compiler blindspots**: `170/494` deck-legal cards (`158` Talents, `330015`, `11` Blessings `331004..=331014`) are invisible via `ent_flag::OBTAINABLE`; `182` `stagedHooks`, `807` filters, and `391` `$` queries are dropped by `STATIC_SEM_V2` (`38.1%` total / `46.9%` skill collision).
3. **`47.0%` blown `>=70%` leads & opposite-sign OOD value hallucination**: own rare chars (`<1.5%`) drop `-13.9 pp` (`-29.5 pp` R0 pessimism, `ECE=0.206`); unseen competitive opp trios crash to `45.5%` (`+17.8 pp` overconfidence, `opp_pair_fallback=94.6%`); `v7_final` exact-30 mirror `S1` gap `-16.4 pp`.
4. **`2.56%` clean Sharp-vs-Sharp matchup rate** & `universal_v6` starvation (`ESS=498`, `61.7%` chars `<0.5%` mass).

---

## 2. Active Campaign — `v9.0 GTS-Core` ([Issue #9](https://github.com/piovium/retaim-invokation/issues/9))

- `[x]` **M0 — Pre-`v9` Infra (`BATCH 0`) + `v8` R&D OS (`$0`, local)**: `search_nn_tests.rs` split, `pyo3 0.30.1` (`gil_used=true`) + `cargo-deny`/`retaim-py` CI, `xtask` dedup, `P2-1` seed clamp, `docs/EMPIRICAL_LEDGER.md`, `ROADMAP.md` archival, `simba_proj` inner-loop reap, `--target-updates`, WSD EMA taper `0.995→0.80`, Gate 2b + `preflight_ratio_probe`, inline `--champ-ckpt` `cuda_arena`, compiled PPG anchor (`240d4a7..9f8d9ae`, `RT-M0` PASS).
- `[x]` **M1 — Phase-1 `$0` Deep-Horizon Search + Zero-Shot Belief → Live KOTH (`v7_final`)**: `P0-4/1b/3/6b`, PV-aware `dice_opt.rs`, CPU micro-opts, Particle-Only `SearchCarryover`, Probe-Then-Commit VOI, win-only `deadband_trim` cutover, `Semantic-MPS v2` (`chi=8, filter_weapon=True`), OT-residual `w_mps`, `Blue-Noise ΔΣ`, Forensic LR. Pinned `v8.9-koth-live` (`832ccd1`) deployed live on 10/10 rooms (`RT-M1A/B/Final` PASS).
- `[x]` **M2 — GTS-Core Compiler + Breaking `v9` Schema + `GTS-IR-Net` + `v9-Deep` + `Forge v9`** (`f508902..695e37d`, `RT-M2A/B` PASS): `schema/gts_ir_vocab.toml`, `emit_gts_ir_tokens.ts` (`V_act=5440, K_ops=16, K_nbr=16`, cycle-safe 2-hop RMSNorm GNN, `W_skip=I_64`), `STATIC_SEM_V3 [64]`, `FAST_OP_NUMS: &[i32]` (`1,158` slots), `ent_flag::DECK_LEGAL`, `Constant-Q` 32 buckets, `TOTAL_LUT_BYTES=20,805 B <= 21 KiB`, `v9` schema (`ACTOR_OBS_DIM=2448, GLOBAL_FEAT_DIM=144`, `0.0 ULP` `28/28` `bridge-parity`), `v9-Base`/`v9-Deep`, `GTS-IR-Net`, Batched 3D `SlicedSOAP`, 4-slice `SynthDeckV2`, `NRS`/`R0` aux, `Idle-CPU 9-Ply Lethal-Mine`, `paired_deck_eval`, `forge_v9.py`, `rebake_gts_ir.py`, Burn & Metal `MetalRetaimV9` (`verify-parity < 1.5e-6`, `140/140` Python tests, Dynamo `0` graph breaks).
- `[x]` **M3 — Blackwell Gatekeeping (`~$25–$35 USD`)**:
  - `[x]` **M3.1**: `v9-Deep` (`mb=8192`) `u1..100` preflight verified (`52 GiB`, real-ckpt Burn serving `100%`).
  - `[x]` **M3.2**: 3-Arm `GTS-IR-Net v1` Fast Validation (`u800`, `1,024g`/matchup, `runs/m3_2_report.{md,json}`). **`G1/G2/G3` FAIL, `G4` PASS** → unanimous `M3.2-Forensics` + `RT-M3.2` Path 2: **`GTS-IR-Net v1` DROPPED**, **`Arm B` locked** (`--no-gts-ir-net`, `id_wd=0.08`, `cap=1.5`, `ppg_id_drop=0.30/0.15`, `--static-sem-only` Day-0 rebake).
  - `[x]` **M3.3**: `300M`-step `v9-Base L=6` vs `v9-Deep L=8` Showdown (`4,096g` in `runs/m3_3_deep_vs_base.json`): `BlockAttnRes` dropped (`3ebab29`, `1.70×` faster plain `L=8`); plain **`v9-Deep L=8`** won (`+5.5 Elo` 4-pool avg: `meta -3.4`, `universal_v6 +13.6`, `community +2.7`, `live_meta +9.2`).
- `[ ]` **M4 — Flagship `v9` (`2.0B`, fresh `u0`) + `Forge v9` Co-Evolution (`~$80–$97 USD`)**: Stage-1 (**fresh `u0 → u7630`** on post-`0840ca2` tables; omit `v7_final` from inline `--champ-ckpt` across `2436→2448` schema cutover) → `Forge v9` Pass 1 (`200k` CRN `R0-DuelOracle` + `DSA-ME` + `8×32 → 16×64` + anti-cheese filter) → `600u` Stage-2 → Track-B-gated Fixed Blind ExIt (`<$2` 2,000-root pre-audit) → `Forge v9` Pass 2 + Conquest Nash + CHS Dossier → pull artifacts & **STOP VM (`TERMINATED`)**.
- `[ ]` **M5 — Burn/Metal Port + Optional `v9-micro` Fast Leaf + Live 10-Room KOTH + Chronicle**: `verify-parity < 1e-4`, `493`-card `log_bf` MPS tilt, Patch-Day-0 `rebake_gts_ir.py` rehearsal (`< 20 ms` CPU!), live 10-room rollout, Chronicle Entry on `#4`, close `#9`.

### Fast Patch-Retrain Targets (`<= 1–2 Days`, `<= USD $100`)
- **Protocol A (6-week patch, same `v9` schema)**: `mise run sync` → `< 20 ms` `rebake_gts_ir.py` (Day-0 playable!) → variance-preserving one-shot S&P + zero-shock `ReDo` + selective `id_emb` reset (`0.0 / 0.25× / 0.90×`) + fresh PFSP + `2.0–2.5ku` = **`9–13h / USD $21–$32`**.
- **Protocol B (Major kernel/rules overhaul, full scratch)**: `v9` `2.0B` S1 + S2 + ExIt (`SPS >= 18.5k` gate) = **`~36h / USD $83–$85`**.

---

## 3. Non-Negotiable Guardrails & Key Rejected Traps

1. **Zero per-card `official_id ==` hacks in `v2/`**, **100% zero-ignored-fields parity**, **zero hidden-info leaks**, **`TOTAL_LUT_BYTES <= 21 KiB`**, **`0.0 ULP` wire parity** (NEVER encode `non_initial_played[opp]`, raw non-visible `vars[1..2]` on non-chars, hand `vars`, `SelectCard.kind`, `RerollDice.remaining`, `HISTORY.caused_turn_switch`, or opp `is_fast`).
2. **Hard-frozen `decks/meta.toml`** until GI `v7.4.0`.
3. **Key Rejected Traps** (full table in [docs/ROADMAP_ARCHIVE.md](./docs/ROADMAP_ARCHIVE.md) §7 & Issue `#9` §2): `Axis Solver / 0-World distill`, `All-Action Q(s,a)+ACH`, `Beatdown ±β·σ`, `Gravel/MMD mixing`, Negative Evidence Gates A/B/C, raw Brier `PLR`, online `ACCEL-DeckForge`/PSRO, `PPG-Folded DeferredMcBuffer`, `1/(1-p)` `id_dropout` scaling, `tanh(E_id)` BF16 saturation, `char_equip_feats[24×4]` (erases 9 Hexenzirkel dual-Talents), `COMBAT_STATUS 8→6`, `PTR_DIM=64`, full `2L [30×30]` `R0-DeckCompiler`, `STATIC_SEM` SimHash, `Disjoint-Particle Overlap`, `SoTree` re-rooting, `MG-GAE`, `IMEX-RNaD`, `--simba-proj`, Burn `0.22` CUDA Graphs, `reqwest 0.13`, `Python 3.13/3.14`.

### Recurring 4-Gate Bot-vs-Human Divergence Rubric
1. **Hygiene**: `final_round >= 2 && rpc_count >= 6`, single era (`v6+`), `N_event >= 20`, `uniq_games >= 15`, `unique_players >= 5`; always print `ALL` vs `ex-Top1Player` when `top1 > 40%`.
2. **Legality & Confound Control**: verify legal alt action, compare actual WR vs pre-decision `E[WR]`, CMH-stratified by `(seat × 0.2-V_pub bin × alive / trio)` (`p < 0.05 && |WR - E[WR]| >= 5 pp`; low-power watchlist `p < 0.20 && |Δ| >= 10 pp`).
3. **2×2 Triage**: High Pilot + calibrated → Superhuman; Low Pilot (`<45%` ex-T1) + High Vs-Opp (`>=55%`) → Pilot Blindspot; High Pilot + Low Vs-Opp + neg markout → Belief/Def Blindspot; `ex-T1 >= 55%` → Specialist Variance.
4. **Causal Tie-Breaker**: `analyze` + `32w×128s` deep search + `顶尖群友` review on surviving states.

---

## 4. Revision Log (Recent; Older Entries in `docs/ROADMAP_ARCHIVE.md`)

| Version | Date | Summary |
| --- | --- | --- |
| v1.0–v2.26 | 2026-12-20..24 | Archived verbatim in [docs/ROADMAP_ARCHIVE.md](./docs/ROADMAP_ARCHIVE.md) (through `SAFE-NOW` `51f5669`, `v7_final`, `v8` Phase A–C). |
| v2.27 | 2026-12-24 | `SAFE-NOW` CI/release/dep hardening (`51f5669`), `v7.0` weights-only Release published, `v8-Clean` (`4200u`) & `blind_exit_v8` Canaries #1/#2 audited (`Issue #8`), `v8.0-Unified` (`532682a`) launched & stopped at `u100` Gate 4 (`retaim-g4-sg` `TERMINATED`). |
| **v3.0** | **2026-12-25** | **Archived `ROADMAP.md` (`95.7 KB → <15 KB`) + created [docs/EMPIRICAL_LEDGER.md](./docs/EMPIRICAL_LEDGER.md); finalized `v9.0 GTS-Core` Master Blueprint ([Issue #9](https://github.com/piovium/retaim-invokation/issues/9)) after 11 experts + 4 bold Red-Teams; started Milestone `M0` (`BATCH 0` infra + `v8` R&D OS).** |
| **v3.1** | **2026-12-25** | **M0 (`240d4a7..9f8d9ae`), M1 live cutover (`v8.9-koth-live` / `832ccd1`), and M2 `v9.0 GTS-Core` (`f508902..695e37d`, `RT-M2A/B` PASS, `28/28` `bridge-parity` `0` errors, `verify-parity < 1.5e-6`, `140/140` Python tests, Dynamo `0` graph breaks) completed and pushed. Starting M3 (`fast_val_v9.py` prep → Blackwell Spot VM).** |
| **v3.2** | **2026-12-25** | **`M3.2` complete (`G1/G2/G3` FAIL, `G4` PASS) → `GTS-IR-Net v1` dropped per unanimous `M3.2-Forensics` + `RT-M3.2`; locked `Arm B` default (`--no-gts-ir-net`, `id_wd=0.08`, `cap=1.5`, `ppg_id_drop=0.30/0.15`, `--stop-at-update`, `--static-sem-only` rebake); merged PR `#10` (`a8b4e71`). Starting `M3.3` (`v9-Base` vs `v9-Deep`, `target=7630, stop=1150`).** |
| **v3.3** | **2026-12-26** | **`M3.3` complete (`v9-Deep L=8` `+5.5 Elo` 4-pool avg, `BlockAttnRes` dropped `3ebab29`); landed `#17` Wave A (`6ca9383..07c5f52`), `B2` CI (`1288de0`), `#16` (`a8cca4c`), `#15` Option C2 (`a276fc3`), and Batch B M4/serving hardening (`6beaa0f`). Opened [Issue #18](https://github.com/piovium/retaim-invokation/issues/18) retrospective & defense tracker. Launching fresh `u0` M4 next.** |
