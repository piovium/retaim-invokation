# Meta-Thinking & Anti-Amnesia Log (`docs/META_LOG.md`)

> Rolling error/surprise ledger for the **Wave-Boundary Meta-Loop** (hard cap: `<= 100` lines, enforced by `cargo xtask check-agents`).

## Upward Migration Ratchet

Durability order: **`L1 (Compiler / CI / Test)` > `L4 (PreToolUse Hook)` > `L2 (Scoped AGENTS.md)` > `L3 (Skill Checklist)`** (`L0` chat memory is **banned** as final home).
- **1st occurrence**: Land at the highest feasible mechanical layer (prefer `L1` over prose).
- **2nd occurrence** at `L2`/`L3`: Mandatory promotion to `L4`/`L1` before next Wave.
- **Prune rule**: Delete superseded prose once enforced by `L1`.

Failure classes: `C1-Cite`, `C2-Math/Sizing`, `C3-SiblingMissed`, `C4-SilentDrop/Unwired`, `C5-ExpConfound`, `C6-OpsGuard`, `C7-WastedCycles`.

## Wave KPI Scoreboard

| Wave | Catches (RT/CI/Live) | Repeat-Failure Rate | 1st-Pass CI Green % | Avoidable Waste | Upward Migrations |
| --- | --- | ---: | ---: | --- | ---: |
| `Pre-v12 Audit` | `4` classes (dual RT) | `N/A` (baseline) | `N/A` | `0` GPU `$` | `4` (`W0.0`) |

## Rolling Error & Surprise Table (`<= 25` rows)

| ID | Wave | Class | Caught By | Waste | Root Cognitive Failure | Promoted To | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `M-01` | `Pre-v12` | `C1-Cite` | `RT-Theory` | `0$` | Unverified arXiv ID `2609.55469`, LLM GRPO papers stretched to TCG PPO, `Ataraxos` mechanism conflated | `L3` `.agents/skills/red-team-audit/SKILL.md` | ACTIVE |
| `M-02` | `Pre-v12` | `C2-Math/Sizing` | `RT-Code` + `RT-Final` | `0$` | `hashbrown` `7/8` bucket doubling (`65_536->131_072`), `Context-64` runtime zero-pad mistaken for free slots, `ffn_mult=3` vs `SlicedSOAP(768)` mismatch, `L!=8` `2C` fallback | `L2` 4 subdir `AGENTS.md` + `L3` checklist | ACTIVE |
| `M-03` | `Pre-v12` | `C3-SiblingMissed` | `RT-Code` + `Hunt` | `0$` | `!is_stochastic_root` leaked onto `SelectCard`/`DeathSwitch`/`InitActives`; `adaptive_early_stop` missed `def_penalized_edges`; `SkillDamage` reaction twin of `#21` | `L1` `enum RootKind` + `D1–D8` + `op_semantics` CI (`W0.1–W0.3`) | PENDING (`W0.1–W0.3`) |
| `M-04` | `Pre-v12` | `C6-OpsGuard` | `Decide-AntiAmnesia` + `RT-Final` | `0$` | Hook spec traps (`toolCall.args`, `.agents/` cwd, `launchctl` `-` PID, `force_ask` blocking autonomous Spot runs) | `L4` `.agents/hooks/pre_tool_guard.py` + `L1` `test_pre_tool_guard.py` | ACTIVE (`W0.0`) |
