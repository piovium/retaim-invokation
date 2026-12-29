# Retaim `v11` Technical Report: Stripping Domain Inductive Biases in Imperfect-Information Games

> **Status**: Phase 1–2.5 & `$0` Phase 3 Complete (2026-12-29) · **Parent RFC**: [Issue #23](https://github.com/piovium/retaim-invokation/issues/23) · **Empirical SSOT**: [EMPIRICAL_LEDGER.md](./EMPIRICAL_LEDGER.md) · **Universal SDK**: [`piovium/retaim-sdk`](https://github.com/piovium/retaim-sdk) (`MIT`, `v0.1.0+`)

---

## 1. Executive Summary & Core Thesis

The `v11` research campaign tested a **Bitter Lesson** hypothesis for complex imperfect-information games: *can a simpler, game-agnostic Transformer trunk paired with exact rules-grounded search and calibrated value heads match or outperform heavily engineered, game-specific neural inductive biases — and generalize unmodified across fundamentally different game paradigms?*

Across a controlled `< $25` Blackwell crucible on **Genius Invokation TCG** (`piovium/retaim-invokation`, 2P alternating, hidden decks/hand, stochastic dice), a clean-room MIT extraction (`piovium/retaim-sdk`, `~$8.60`) tested across **Gen 9 Random Battle** (`poke-engine`, 2P simultaneous), **Liar's Dice** (2P alternating exact `NashConv`), and **Slay the Spire** (`sts_lightspeed` C++17 FFI, 1P stochastic deckbuilder POMDP), we conclude:

1. **Simpler beats bespoke under fixed wall-clock and search budgets**: Removing GI's `SheafEquip`, `FullBus96`, `R0DeckCompiler`, and `ADT` modules (`Exp 11.2 Arm B: Plain Core-32/Ctx-64`) ran **`1.47×` faster in training**, **`1.74×` faster at `B=16` inference** (`2.190` vs `3.813 ms`), used **`-26.6%` fewer parameters**, and beat `v9-Full` by **`+10.48 Elo [+4.66, +16.31]` (`p=0.00042`) iso-wall-clock** (`+13.2 EMA`, `4/4` pools; `+13.6` at `16w×64s`).
2. **Calibration and search scaling survive strip-down**: Pure `SoTree` scaling slopes (`Exp 11.1`) were statistically indistinguishable between `Arm B` and `Arm A` (`p >= 0.48` across all 4 pools), with Value-Swap neutral (`4/4`, `p >= 0.13`). On `6-dice` OOD rule shift, converged `8-dice`-specialized weights capped search recovery at `S <= 128`, confirming value calibration — not missing domain layers — as the binding ceiling.
3. **One clean-room architecture works across all three turn modes with zero hidden-info leaks**: `PlainCoreCtxNet` + `Peri-LN` + `SM-SO-ISMCTS` + pure-Rust zero-Python inference delivered `+176.7 Elo` vs 1-ply and `+80.1 Elo` (`p=0.000394`) vs `blind_mcts(4×1000)` on `poke-engine`, exact-NashConv verification on `liars-dice`, and `+0.407` mean-value lift over random (`+0.886` vs `+0.479`) on `sts-lightspeed` — with **`0` blind-invariance leaks** across every adapter.
4. **Negative findings are first-class savings**: Falsifying `GTS-IR-Net v1`, `BlockAttnRes`, `v10 P3-clean` (`-7.9 Elo, p=0.0201`), `Isotropic-96` dense-bias (`-27.58/-51.26 Elo`), `Exp 11.3-A` Card-RMA (`R² <= 0.0061` at `$0`), and `Exp 11.3-B u100` RL adaptation gap avoided `> $150` in dead-end flagship training.

---

## 2. Phase 1 Crucible Results (Genius Invokation TCG)

All Phase 1 controlled runs used paired seat-mirroring, fixed seeds, and verified local artifacts under `runs/`.

### 2.1 Architecture Strip-Down (`Exp 11.2`, 90m Iso-Wall-Clock)
- **Arms**: `Arm A` (`v9-Full`, `u720`), `Arm B` (`Plain Core-32/Ctx-64`: strips `SheafEquip + FullBus96 + R0DeckCompiler + ADT`, keeps masked-mean `char_equip_fc` + mean-pool `deck_simple_fc`, `u1060`), `Arm C` (`Isotropic-96` dense `[B,1,1,96]` `all_bias`, `u500`).
- **Results (`8,192g` iso-WC)**:
  - `Arm B` vs `Arm A`: **`+10.48 Elo [+4.66, +16.31]` (`p=0.00042`)** pooled (`4217W-3970L-5D`); EMA **`+13.2 [+5.0, +21.5]` (`p=0.0016`, `4/4` pools)** (`meta +25.2`, `live_meta +7.5`, `cold_96 +9.8`, `live_6d +10.2`; EMA Brier & ECE lower on `4/4` pools, e.g., `meta ECE 0.0159 vs 0.0286`).
  - `Arm B` vs `Arm A` iso-step (`u500`): `-12.8 [-18.6, -7.0]` (`p=0.0000`) — GI modules add modest sample efficiency, but their **`+47%` step cost** and **`+74%` inference latency** lose strictly on wall-clock and search throughput.
  - `Arm B` vs `Arm A` search gate (`16w×64s`, `512g`): pooled **`+13.6 Elo` (`265W-245L-2D`)** (`live_meta +65.9 p=0.077`, `meta 0.0`, `cold_96 -5.4`, `live_6d -5.4`) → **`Arm B` LOCKED**.
  - `Arm C` (`Isotropic-96`): fastest `B=16` inference (`2.021 ms` BF16 / `1.924 ms` FP32), but dense-bias CUTLASS backward ran at `17.3k sps` (`54.9 GB` VRAM), scoring **`-27.58` vs `A`** and **`-51.26` vs `B`** (`0/8` pools) → **DROP** (revisit only with fused sparse/FlashAttention kernel).

### 2.2 Pure `SoTree` Scaling & `6-Dice` OOD Rule-Shift (`Exp 11.1`)
- Evaluated pure `SoTree` (`max_lethal=0, disable_def_guard=true, probe_voi=false`, `64` pairs/pt across `0, 4×2, 8×4, 16×8`) on `meta`, `live_meta`, `cold_96`, and `live_meta:6d`.
- **`B-A` WLS slopes**: `-2.37 / -2.70 / -4.59 / -0.43` (all `p >= 0.48`) — stripping GI modules preserves search scaling cleanly.
- **Value-Swap (`8×4`)**: neutral `4/4` (`+27.2 / -10.9 / +49.2 / 0.0`, all `p >= 0.13`).
- **Young vs Converged Search Recovery**: young `Arm B` gained `+143.3` (`live_meta`, `p=0.0001`), `+106.3` (`cold_96`, `p=0.003`), and `+85.9..+100.4` (`live_6d`); converged `v9_final` (`8d`-specialized) capped `6d` recovery at `+27..+44` (`S <= 128`).

### 2.3 Zero-Shot Card Generalization & Breadth Transfer (`Exp 11.3-A / 11.3-B`)
- **`Exp 11.3-A` (Card-RMA, `$0` offline 5-fold entity CV)**: Predicting frozen `v9_final` `id_emb[32]` from `STATIC_SEM_V3` and `.gts` IR tokens failed across every model family — `chars (n=157)`: Ridge `R² = -0.0002`, GtsIrNet `-0.0282..-0.9275`, MLP `-0.5043`; `all_grouped (n=1839)`: Ridge **`R² = +0.0061`** (`α=1e3`), GtsIrNet `-0.0747..-0.5416`, MLP `-0.0339`. Trained entity embeddings encode residual synergy/frequency information orthogonal to static text semantics → **`KILL_AT_0_DOLLARS`**.
- **`Exp 11.3-B` (Breadth Transfer, `Arm B` `3.88M`, `600u` base + `200u` `adapt_mix`, `1,024g`/pool)**:
  - **`u0` zero-shot (PASS)**: `Base-Broad (119c)` beat `Base-Narrow (40c)` by **`+35.8 [+18.2, +53.5]` EMA / `+46.8 [+29.3, +64.4]` RAW** on `unseen_30`, `+126.8 / +117.6` on `patch_day0_2s1u`, and `+221.1 / +229.2` on `seen_meta_119`.
  - **Zero forgetting (PASS)**: `seen_meta_119` vs `u0` never dropped (min **`+26.5`** EMA / **`+25.8`** RAW across `u50/u100/u200`).
  - **`u100` adaptation gap (FAIL at `3.88M`)**: `unseen_30` converged to `-7.5 [-23.5, +8.6]` EMA / `-11.2 [-27.7, +5.3]` RAW by `u100` (`Brier/ECE` fell `0.1711/0.0718 → 0.1185/0.0108` Broad and `0.1702/0.0700 → 0.1245/0.0170` Narrow by `u50`). At `d=256/L=4`, `50–100u` of `Arm B + SlicedSOAP` RL erases the zero-shot lead. Re-test at larger capacity (`d=384+`) and finer `u5–u20` checkpoints when compute allows.

---

## 3. Phase 2 Universalization (`piovium/retaim-sdk`, MIT)

Extracted a clean-room MIT framework proving the `v11` design transfers unchanged across **three distinct turn structures and FFI boundaries**:

| Paradigm | Engine / Adapter | Turn Mode | Key Verification Result |
| --- | --- | --- | --- |
| TCG (Flagship) | `piovium/retaim-invokation` (`GameV2`, Burn + Metal) | `Alternating` (8-dice, hidden deck) | `Arm B` `+10.4` iso-WC; Burn CPU FP32 parity `3.34e-6` logits / `8.94e-7` value (`100%` argmax) |
| Hidden-Die Bluffing | `examples/liars-dice` (pure Rust) | `Alternating` (exact `NashConv`) | `0` leaks across `500` states; `SmSoIsmcts` beats uniform baseline |
| Competitive Battler | `examples/poke-engine` (`gen9randombattle`, MIT data) | `Simultaneous` (hidden team/role) | `+176.7 Elo` vs 1-ply (`73.44%`), **`+80.1 Elo` (`p=0.000394`)** vs `blind_mcts(4×1000)` at `16w×128s`, `0` leaks across `200` views |
| Deckbuilder POMDP | `examples/sts-lightspeed` (C++17 FFI, MIT) | `SinglePlayer` (hidden draw order) | **`0`** draw-pile/RNG leaks across `100` states; `SmSoIsmcts(4w×16s)` **`+0.886` vs random `+0.479` (`Δ=+0.407`)** across `24g` Act-1 |

### 3.1 Residual Norm Stability: `Peri-LN` vs Qwen-Gated GI Trunk
- On `poke-engine` (`PlainCoreCtxNet`, `d=256, L=6, 5.61M`), enabling **`Peri-LN`** (`x + RMSNorm(Sublayer(RMSNorm(x)))`) held final `trunk_rms` growth at **`1.09×` (`1.516`)**, preventing the **`10.14×`** explosion seen with unnormalized Pre-LN.
- Forensics on GI's Qwen-gated `Arm B` / `v9` trunk showed **no explosion** (`exp112_arm_b = 1.34×`, `v9_final = 2.76×`), so both architectures remain numerically healthy.

### 3.2 Zero-Python Pure-Rust Serving Parity
- **`retaim-sdk-infer`** (`safetensors` + `matrixmultiply` + `rayon`, zero Python/Burn): `<= 3.35e-8` logits / `<= 4.30e-8` value across synthetic configs (`peri_ln`, `qk_norm`, `ctx_tokens=0`, actor/critic) and **`1.10e-5` logits / `1.06e-6` value (`100%` argmax)** on the real 6-layer `d=256` `poke-engine` checkpoint.
- **GI Burn CPU FP32 (`Arm B` & `v9_final`)**: `exp112_arm_b.ema.safetensors` (`lp=3.34e-6, val=8.94e-7, bel=1.91e-5, v_oracle=1.14e-5, argmax=100%`); `v9_final_2c37634b.ema.safetensors` real `GameV2 B=8` (`lp=1.00e-5, val=3.46e-6, bel=4.58e-5, v_oracle=4.01e-5, argmax=100%`).

---

## 4. Complete Positive & Negative Verdict Summary

| Factor / Hypothesis | Key Measurement | Verdict |
| --- | --- | --- |
| `SlicedSOAP + Lean-PPG` (`ep=1, ppg=4`) | `+75.8 Elo [+32.4, +119.3]`, Brier `0.0891 vs 0.1027` | **KEEP** |
| `v9-Deep L=8` Arm B (`m4_s2`) vs `v7_final` | `+149.8` `meta` mirror, `+49.2` `live_meta 4w×16s`, `0` drifts vs `19` | **KEEP** (live) |
| `v11 Exp 11.2 Arm B` (`Plain Core-32/Ctx-64`) | `+10.48` iso-WC, `+13.6` `16w×64s`, `1.47×` train, `1.74×` `B=16` | **KEEP** (`v11` trunk) |
| `Peri-LN` in universal `PlainCoreCtxNet` | `trunk_rms 1.09×` vs `10.14×` Pre-LN | **KEEP** (SDK default) |
| `retaim-sdk` `PokeEngine` + `sts-lightspeed` | `+176.7` vs 1-ply / `+80.1` vs `blind_mcts`; `+0.407` vs random STS; `0` leaks | **KEEP** |
| `Exp 11.3-B` `u0` breadth + retention | `+35.8/+46.8` `unseen_30`, min `+25.8` `seen_meta_119` retention | **KEEP** (null at `u100`) |
| `GTS-IR-Net v1` (`M3.2`) | `-21.7` vs `Arm B`, `-17.7` vs `Arm A` (`G1–G3` FAIL) | **DROP** |
| `BlockAttnRes` (`G=4, L=8`) | `1.70×–2.1×` slower, `16384×1` OOM | **DROP** |
| `v9` Track-B Blind ExIt (`8w×32s`) | Gen 2 `-13.6` raw, `akl` drift `0.0077 → 0.0265` | **DROP** |
| `v10 P0b FastLeaf-v9.1` (`965K`) | `-77.2` `live_meta` deadline, `-192.7..-258.7` raw | **DROP** |
| `v10 P1` (`sp_val=False + iaac_pwin + stratify_adv`) | `-1.6 [-8.2, +5.0]` (`p=0.637`, `live_meta -20.7` EMA) | **DROP** |
| `v10 P3-clean` (`sp_val=True`, no `iaac_pwin`/`stratify_adv`) | **`-7.9` (`p=0.0201`, `0/6` pools)** | **DROP** (saved `$75`) |
| `v11 Exp 11.2 Arm C` (`Isotropic-96` dense-bias) | `-27.58` vs `A`, `-51.26` vs `B` (`0/8` pools) | **DROP** (revisit kernel) |
| `v11 Exp 11.3-A` Card-RMA | Ridge `R² <= +0.0061`, GtsIrNet/MLP negative (`$0`) | **DROP** |

---

## 5. Open Questions & External-Compute Wishlist (`> $50`, Parked)

Under the frugal reserve policy (no `> $50` GCP runs; idle GCP burn verified `$0.00/mo`), the following experiments remain intentionally parked for **external compute or the next major upstream rules patch (`GI v7.4.0+`)**:

1. **`v11.0` Flagship GI Weights (`Arm B`, `d=384, L=8`)**: Full `2.0B+` training on `v7.4.0+` paired with 6-platform release (`~$60–$90`).
2. **`Exp 11.3-B-Large` Capacity × Breadth**: Re-test `u5–u20` adaptation slope and `unseen_30` retention at `d=384/L=8` (`~20M+` params) vs `3.88M`.
3. **`poke-engine` Scale-Up (`100M–500M` env steps)**: Push `PlainCoreCtxNet` from `5.61M / 52.4M` steps to `d=384 / 200M+` steps + `32w×256s` to clear `+100 Elo` vs `blind_mcts(4×1000)` and surpass `oracle_expectiminimax_d2`.
4. **Cross-Game Multi-Task Trunk (`S4`)**: Shared `PlainCoreCtxNet` pretraining across `GI` + `poke-engine` + `sts-lightspeed` + `liars-dice` testing positive transfer across turn modes.
5. **Fast Kernel `Isotropic-96`**: Re-evaluate `Arm C` using FlashAttention / sparse bias backward to test whether removing `Core-32/Ctx-64` asymmetry beats `Arm B` once CUTLASS dense-bias backward overhead vanishes.
