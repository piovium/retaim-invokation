# Retaim Invokation Roadmap

> **Living Document — v3.5 (2026-12-27)**
> Full historical chronicle (`v1.0–v2.27`, Waves 1–5, `v5/v6/v7` details, and full rejected-trap archive) is preserved in [docs/ROADMAP_ARCHIVE.md](./docs/ROADMAP_ARCHIVE.md). Empirical factor verdicts live in [docs/EMPIRICAL_LEDGER.md](./docs/EMPIRICAL_LEDGER.md). Completed `v9.0 GTS-Core` campaign: **[Issue #9](https://github.com/piovium/retaim-invokation/issues/9)** (closed; parent: [Issue #4](https://github.com/piovium/retaim-invokation/issues/4)); post-`v9.1` backlog: **[Issue #13](https://github.com/piovium/retaim-invokation/issues/13)**; closed defense tracker: **[Issue #18](https://github.com/piovium/retaim-invokation/issues/18)**.

**North Star**: Build the strongest open-source, patch-resilient **superhuman** Genius Invokation TCG AI ecosystem — powered directly by our exact executable **`.gts` AST compiler** (`STATIC_SEM_V3` + `--static-sem-only` Day-0 rebake + `v9-Deep` Arm B + deep-horizon search + `Retaim Forge v9` autonomous deck-building) — maintaining **`0.0 ULP` train-serve parity** with `genius-invokation` `packages/server` and disciplined single-GPU Spot cost gates (`<= USD $100 / 1–2 days` for patch retrains).

**Status Legend**: `[x]` Done · `[~]` In Progress · `[ ]` Planned · `[-]` Rejected

---

## 1. Current Baseline & Live Production State (2026-12-27)

- **Live Serving**: 10/10 rooms Native Apple Silicon Metal KOTH (**`v9-final`**, `v9_final.ema.safetensors` / `m4_s2_u0600.ema`, `arch=v9.0-gts-core`, `d=384, h=6, L=8, ffn_mult=2`, Arm B locked, `MetalRetaimV9` `10.48 ms @ B=16`, Burn FP32 `verify-parity < 3.7e-5`, Native Metal FP16 `argmax 16/16`), supervised by dual static macOS `launchd` LaunchAgents (`org.piovium.retaim.koth-{blue,green}` + [`scripts/koth_launch.sh`](./scripts/koth_launch.sh), [docs/KOTH_LAUNCHD.md](./docs/KOTH_LAUNCHD.md)), `streak >= 6` cap-4 blind-box, `32w×128s`, `mps_prior_v2.bin` (`w=0.5`), `RETAIM_LIVE_META_OVERLAY=runs/live_meta_overlay.toml`.
  - **Headline `v9_final` vs `v7_final` (`576g` official `@gi-tcg/core` paired-mirror `dual_arena`, `0` drifts vs `19`)**: **`meta` mirror `+149.8 Elo [+99.0, +207.5]` (`90W-38L, p=0.0000`)**, **`live_meta 4w×16s + MPS` `+49.2 Elo [+6.3, +93.6]` (`73W-55L, p=0.0490`, Brier `0.1259` vs `0.1483`)**, **`live_meta` raw `+38.2 Elo [+1.6, +75.6]` (`106W-85L-1D`)**, **`community` raw `+16.3 Elo` (`66W-60L-2D`)**.
  - **Published `v9.0` Releases**: `v9.0.0` (6-platform binaries) + `weights/v9.0-gi7.3-bw-d384-l8-final-2157m` (`pt_bw_v9_deep_l8_final.ema.safetensors` + `golden_v9_final.safetensors` + `mps_prior_v2.bin`).
  - **Published `v7.0` Weights Release**: `weights/v7.0-gi7.3-bw-d384-l6-final-1317m` (`+35.4 Elo` vs `v6_final` on `256g 8w×32s` `decks/meta.toml`; `538` clean live games `70.3%` overall, `53.3%` vs Strong Repeat Humans, `35W-1L` peak streak).
- **Cloud Compute**: GCP Spot `g4-standard-48` (`retaim-g4-sg`, `asia-southeast1-c`, 1× RTX PRO 6000 Blackwell 96 GB + 48 Zen-5 vCPUs) — **ACTIVE** running `train/scripts/forge_ultimate.py` (Stages 1A→2B pure-strength Forge pipeline; auto-terminates to `$0/hr` upon artifact pull).
- **Pinned Upstream**: `piovium/genius-invokation` at `4f9cf0ba` (`v0.23.0+gi-7-3-0`). Upstream `+8` commits (`→ 05be17ee`) are **HELD** while `play.piovium.org` serves `v0.23.0`.
- **Empirical Factor Ledger**: See [docs/EMPIRICAL_LEDGER.md](./docs/EMPIRICAL_LEDGER.md) — every `v9+` training RFC must reconcile against every `KEEP`/`DROP` row.

### Historical `v7` Ceilings Addressed by `v9.0 GTS-Core`
1. **Sub-half-round search horizon + `28%` M4 CPU Amdahl wall**: live `32w×128s` reached `10.63` plies (`0.43` rounds vs `24.4` plies/round); `41.2%` of Action RPCs were strict zero-opp-change, zero-own-draw fast-action chains (addressed in M1 via `SearchCarryover`, `deadband_trim`, and CPU micro-opts).
2. **`67.1%` hidden-card surprise crashes + `.gts` compiler blindspots (FIXED in M2)**: `170/494` deck-legal cards (`158` Talents, `330015`, `11` Blessings `331004..=331014`) were invisible via `ent_flag::OBTAINABLE` (fixed by `ent_flag::DECK_LEGAL`); `182` `stagedHooks`, `807` filters, and `391` `$` queries were dropped by `STATIC_SEM_V2` (fixed by `STATIC_SEM_V3` + `gts_bus_v9.bin`).
3. **`47.0%` blown `>=70%` leads & opposite-sign OOD value hallucination**: own rare chars (`<1.5%`) dropped `-13.9 pp` (`-29.5 pp` R0 pessimism, `ECE=0.206`); unseen competitive opp trios crashed to `45.5%` (`+17.8 pp` overconfidence, `opp_pair_fallback=94.6%`); `v7_final` exact-30 mirror `S1` gap `-16.4 pp` (addressed via M2–M4 `Arm B` + `4-slice SynthDeckV2` + `#21` search variance guards).
4. **`2.56%` clean Sharp-vs-Sharp matchup rate** & `universal_v6` starvation (`ESS=498`, `61.7%` chars `<0.5%` mass).

---

## 2. Completed Campaign — `v9.0 GTS-Core` ([Issue #9](https://github.com/piovium/retaim-invokation/issues/9), Closed)

- `[x]` **M0 — Pre-`v9` Infra (`BATCH 0`) + `v8` R&D OS (`$0`, local)**: `search_nn_tests.rs` split, `pyo3 0.30.1` (`gil_used=true`) + `cargo-deny`/`retaim-py` CI, `xtask` dedup, `P2-1` seed clamp, `docs/EMPIRICAL_LEDGER.md`, `ROADMAP.md` archival, `simba_proj` inner-loop reap, `--target-updates`, WSD EMA taper `0.995→0.80`, Gate 2b + `preflight_ratio_probe`, inline `--champ-ckpt` `cuda_arena`, compiled PPG anchor (`240d4a7..9f8d9ae`, `RT-M0` PASS).
- `[x]` **M1 — Phase-1 `$0` Deep-Horizon Search + Zero-Shot Belief → Live KOTH (`v7_final`)**: `P0-4/1b/3/6b`, PV-aware `dice_opt.rs`, CPU micro-opts, Particle-Only `SearchCarryover`, Probe-Then-Commit VOI, win-only `deadband_trim` cutover, `Semantic-MPS v2` (`chi=8, filter_weapon=True`), OT-residual `w_mps`, `Blue-Noise ΔΣ`, Forensic LR. Pinned `v8.9-koth-live` (`832ccd1`) deployed live on 10/10 rooms (`RT-M1A/B/Final` PASS).
- `[x]` **M2 — GTS-Core Compiler + Breaking `v9` Schema + `GTS-IR-Net` + `v9-Deep` + `Forge v9`** (`f508902..695e37d`, `RT-M2A/B` PASS): `schema/gts_ir_vocab.toml`, `emit_gts_ir_tokens.ts` (`V_act=5440, K_ops=16, K_nbr=16`, cycle-safe 2-hop RMSNorm GNN, `W_skip=I_64`), `STATIC_SEM_V3 [64]`, `FAST_OP_NUMS: &[i32]` (`1,158` slots), `ent_flag::DECK_LEGAL`, `Constant-Q` 32 buckets, `TOTAL_LUT_BYTES=20,805 B <= 21 KiB`, `v9` schema (`ACTOR_OBS_DIM=2448, GLOBAL_FEAT_DIM=144`, `0.0 ULP` `28/28` `bridge-parity`), `v9-Base`/`v9-Deep`, `GTS-IR-Net`, Batched 3D `SlicedSOAP`, 4-slice `SynthDeckV2`, `NRS`/`R0` aux, `Idle-CPU 9-Ply Lethal-Mine`, `paired_deck_eval`, `forge_v9.py`, `rebake_gts_ir.py`, Burn & Metal `MetalRetaimV9` (`verify-parity < 1.5e-6`, `140/140` Python tests, Dynamo `0` graph breaks).
- `[x]` **M3 — Blackwell Gatekeeping (`~$25–$35 USD`)**:
  - `[x]` **M3.1**: `v9-Deep` (`mb=8192`) `u1..100` preflight verified (`52 GiB`, real-ckpt Burn serving `100%`).
  - `[x]` **M3.2**: 3-Arm `GTS-IR-Net v1` Fast Validation (`u800`, `1,024g`/matchup, `runs/m3_2_report.{md,json}`). **`G1/G2/G3` FAIL, `G4` PASS** → unanimous `M3.2-Forensics` + `RT-M3.2` Path 2: **`GTS-IR-Net v1` DROPPED**, **`Arm B` locked** (`--no-gts-ir-net`, `id_wd=0.08`, `cap=1.5`, `ppg_id_drop=0.30/0.15`, `--static-sem-only` Day-0 rebake).
  - `[x]` **M3.3**: `300M`-step `v9-Base L=6` vs `v9-Deep L=8` Showdown (`4,096g` in `runs/m3_3_deep_vs_base.json`): `BlockAttnRes` dropped (`3ebab29`, `1.70×` faster plain `L=8`); plain **`v9-Deep L=8`** won (`+5.5 Elo` 4-pool avg: `meta -3.4`, `universal_v6 +13.6`, `community +2.7`, `live_meta +9.2`).
- `[x]` **M4 — Flagship `v9` (`2.0B` S1 + `600u` S2) + `Forge v9` Co-Evolution + Conquest Nash**: Stage-1 fresh `u0 → u7630` (`v_oracle_ev=0.864, v_pub_ev=0.839, brier=0.0909`, WSD lifted 4/4 pools) → `Forge v9` Pass 1 (`24` cands, `#1` `1115-1614-2206_m2_16` `87.5% WR`) → `600u` Stage-2 (`m4_s2` Slice-0 `live_meta+meta+Forge`, **`+32.7 Elo [+11.0,+54.6]`** over `u7630.ema` on `live_meta`, **`+38.2` raw / `+49.2` `4w×16s` / `+149.8` `meta` mirror** vs `v7_final`) → 2-gen Track-B Blind ExIt pre-audit (`~$0.35`, Gen 2 `-13.6` raw → **DROP**, lock `m4_s2.ema`) → `Forge v9` Pass 2 (`20` cands, top `75.0%` / `70.8%` / `66.7%` / `62.5%` `m2`) + Conquest Bo3 Ban-1 Double-Oracle Nash (`+6.86 pp` over naive top-3) → artifacts pulled & **`retaim-g4-sg` `TERMINATED` (`$0/hr`)**.
- `[x]` **M5 — Burn/Metal Real-Ckpt Parity + Patch-Day-0 Rehearsal + Live 10-Room Blue-Green Rollout + Chronicle**: Burn FP32 `verify-parity` PASS (`log_probs=1.91e-5, val=9.54e-7, bel=3.62e-5, argmax=100%`), Native M4 Metal FP16 PASS (`10.48 ms @ B=16, argmax=16/16`), Patch-Day-0 `--static-sem-only` rebake (`0.016 ms`), macOS dual `launchd` blue-green rollout (`docs/KOTH_LAUNCHD.md`, `koth-green` live on `play.piovium.org`), Chronicle Entry #8 on `#4`.

### Post-`v9.0` Maintenance & Active Work
- `[x]` **Live Parity & Search Hardening**: Fixed P0 `Revive`/`CancelHealed` immortal-char parity bug + 3 live-replay search variance/trim bugs ([Issue #21](https://github.com/piovium/retaim-invokation/issues/21), `eee6e6c`), merged frozen-char `ReplaceAction` guard ([PR #19](https://github.com/piovium/retaim-invokation/pull/19), `136fd24`), closed defense tracker [Issue #18](https://github.com/piovium/retaim-invokation/issues/18) (`check-agents` + fail-closed CI TS tests), and landed `#13` quick wins (`na_st_mpc_fired` telemetry + frozen strict `decks/cold_96.toml`).
- `[~]` **Pure-Strength `Forge Ultimate` (`2002244`, `5fe04f8`)**: `PyMpsPrior` + CRN-batched `SQRE` + `card_grounding.py` + `forge_ultimate.py` running Stages 1A→2B on Blackwell Spot, followed by local `@gi-tcg/core` `dual_arena` gate vs `v7_final` and KOTH pool cutover.
- `[ ]` **Open Trackers**: `v9.1` backlog ([Issue #13](https://github.com/piovium/retaim-invokation/issues/13)), `SwitchHands > 5` deferral ([Issue #14](https://github.com/piovium/retaim-invokation/issues/14)), replay/spectator platform RFC ([Issue #20](https://github.com/piovium/retaim-invokation/issues/20)).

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
| **v3.4** | **2026-12-27** | **`M4`/`M5` complete & `v9_final` live on 10/10 macOS `launchd` Blue-Green KOTH (`docs/KOTH_LAUNCHD.md`, `c88e6db`): `m4_s1` (`2.0B`) + `m4_s2` (`600u` Slice-0 `live_meta+Forge`) beat `v7_final` 4/4 (`+149.8` `meta` mirror, `+49.2` `live_meta 4w×16s`, `+38.2` `live_meta` raw, `+16.3` `community`, `0` drifts); 2-gen Blind ExIt dropped; Forge Pass 2 + Conquest Bo3 Nash (`+6.86 pp`) pulled & Spot VM `TERMINATED`. See `#4` Entry #8.** |
| **v3.5** | **2026-12-27** | **Published `v9.0.0` + `weights/v9.0-gi7.3-bw-d384-l8-final-2157m` (`c9cd688`); added `koth --forge-decks/--max-dup-trios` (`1979c39`); fixed `#21` P0 `Revive`/`CancelHealed` parity & 3 search guards (`eee6e6c`); merged PR `#19` frozen `ReplaceAction` fix (`136fd24`); shipped Phase-0 Pure-Strength Forge + `forge_ultimate.py` (`2002244`, `5fe04f8`); closed `#18` (`check-agents` + fail-closed CI TS tests) and added `na_st_mpc_fired` + frozen strict `decks/cold_96.toml` (`#13`).** |
