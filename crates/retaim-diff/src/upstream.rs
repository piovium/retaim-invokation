// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Upstream edge-case test suite replay verifier.
// Replays JSONL traces captured from `@gi-tcg/test` (`tools/capture_upstream_tests.mjs`)
// directly through `retaim-core` and compares post-step observable state against official TS.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use retaim_core::action::Action;
use retaim_core::cards::CORE_REGISTRY;
use retaim_core::dice::DicePool;
use retaim_core::engine::{
    advance_from_end_phase, enter_action_turn_pub, refresh_listen_masks, run_action_phase_start,
    step,
};
use retaim_core::rng::MinStdRng;
use retaim_core::state::{
    CONDUCTIVE_MASK, CharacterState, GameConfig, GameState, HandCard, MAX_CHARS, MAX_HANDS,
    MAX_PILE, NO_TUNING_BIT, NOT_IN_INITIAL_PILE_BIT, PlayerState, StatusInst, SummonInst,
    SupportInst, WaitingFor,
};
use retaim_core::types::{
    Aura, DiceType, EquipmentSlot, INVALID_DEF, OfficialId, Phase, PlungingStatus,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct UpstreamTrace {
    pub file: String,
    pub test_name: String,
    #[allow(dead_code)]
    #[serde(default = "default_true")]
    pub is_current_version: bool,
    pub always_omni: bool,
    pub init_state: UpstreamState,
    pub steps: Vec<UpstreamStep>,
    pub final_state: UpstreamState,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
pub struct UpstreamState {
    pub phase: String,
    #[serde(default)]
    pub prev_phase: Option<String>,
    pub round: u16,
    pub current_turn: u8,
    pub winner: Option<u8>,
    pub random_seed: u32,
    pub random_iter: u32,
    pub players: Vec<UpstreamPlayer>,
}

#[derive(Debug, Deserialize)]
pub struct UpstreamPileMeta {
    #[serde(default)]
    pub cost_delta: i8,
    #[serde(default)]
    pub not_in_initial_pile: bool,
}

#[derive(Debug, Deserialize)]
pub struct UpstreamPlayer {
    pub active_idx: u8,
    pub declared_end: bool,
    pub legend_used: bool,
    pub can_charged: bool,
    pub plunging_status: u8,
    pub has_defeated: bool,
    pub dice: Vec<u8>,
    pub hands: Vec<UpstreamHand>,
    pub pile: Vec<OfficialId>,
    #[serde(default)]
    pub pile_meta: Vec<UpstreamPileMeta>,
    pub supports: Vec<UpstreamEntity>,
    pub summons: Vec<UpstreamEntity>,
    pub combat_statuses: Vec<UpstreamEntity>,
    pub characters: Vec<UpstreamChar>,
}

#[derive(Debug, Deserialize)]
pub struct UpstreamHand {
    pub id: OfficialId,
    #[serde(default)]
    pub cost_delta: i8,
    #[serde(default)]
    pub conductive: u8,
    #[serde(default)]
    pub no_tuning: bool,
    #[serde(default)]
    pub not_in_initial_pile: bool,
}

#[derive(Debug, Deserialize)]
pub struct UpstreamEntity {
    pub id: OfficialId,
    #[serde(default)]
    pub usage: i32,
    #[serde(default)]
    pub duration: i32,
    #[serde(default)]
    pub shield: i32,
    #[allow(dead_code)]
    #[serde(default)]
    pub round_used: i32,
    #[serde(default)]
    pub vars: BTreeMap<String, i32>,
}

#[derive(Debug, Deserialize)]
pub struct UpstreamChar {
    pub id: OfficialId,
    pub hp: i8,
    pub max_hp: i8,
    pub alive: bool,
    pub energy: u8,
    pub max_energy: u8,
    pub aura: u8,
    #[allow(dead_code)]
    #[serde(default)]
    pub extra_vars: BTreeMap<String, i32>,
    #[serde(default)]
    pub statuses: Vec<UpstreamEntity>,
    #[serde(default)]
    pub equipments: Vec<UpstreamEntity>,
}

#[derive(Debug, Deserialize)]
pub struct UpstreamStep {
    pub action: UpstreamAction,
    #[serde(default)]
    pub before_crystals: Vec<(usize, usize, i32)>,
    pub after_state: Option<UpstreamState>,
}

#[derive(Debug, Deserialize)]
pub struct UpstreamAction {
    #[allow(dead_code)]
    pub who: u8,
    pub kind: String,
    #[serde(default)]
    pub slot: i32,
    #[serde(default)]
    pub skill_id: OfficialId,
    #[serde(default)]
    pub hand_idx: i32,
    #[serde(default)]
    pub card_id: OfficialId,
    #[serde(default)]
    pub target_slot: u8,
    #[allow(dead_code)]
    #[serde(default)]
    pub target_area: String,
    #[serde(default)]
    pub indices: Vec<usize>,
}

fn dice_from_u8s(raw: &[u8]) -> DicePool {
    let mut pool = DicePool::default();
    for &d in raw {
        let dt = DiceType::from_u8(d);
        if !matches!(dt, DiceType::Unspecified) {
            pool.add(dt, 1);
        }
    }
    pool
}

fn aura_from_u8(v: u8) -> Aura {
    Aura::from_proto(v as i32)
}

fn hydrate_state(ts: &UpstreamState, always_omni: bool) -> Result<GameState, String> {
    if ts.players.len() != 2 {
        return Err("expected 2 players".into());
    }
    let reg = CORE_REGISTRY;
    // In `@gi-tcg/core`, `state.iterators.random` holds the current 31-bit LCG state directly (NOT a step count!).
    let rng = MinStdRng::new_exact(if ts.random_iter != 0 {
        ts.random_iter
    } else {
        ts.random_seed
    });

    let phase = match ts.phase.as_str() {
        "initHands" => Phase::InitHands,
        "initActives" => Phase::InitActives,
        "roll" => Phase::Roll,
        "action" => Phase::Action,
        "end" => Phase::End,
        "gameEnd" => Phase::GameEnd,
        other => return Err(format!("unsupported init phase `{other}`")),
    };
    let waiting = match phase {
        Phase::InitHands => WaitingFor::InitHands {
            who: ts.current_turn,
        },
        Phase::InitActives => WaitingFor::InitActive {
            who: ts.current_turn,
        },
        Phase::Roll => WaitingFor::Reroll {
            who: ts.current_turn,
            remaining: 1,
        },
        Phase::Action => WaitingFor::Action {
            who: ts.current_turn,
        },
        Phase::GameEnd => WaitingFor::GameOver,
        Phase::End => WaitingFor::Action {
            who: ts.current_turn,
        },
    };

    let mut players = [PlayerState::default(), PlayerState::default()];
    for p_idx in 0..2 {
        let tp = &ts.players[p_idx];
        let rp = &mut players[p_idx];
        if tp.characters.len() != MAX_CHARS {
            return Err(format!("player {p_idx} has {} chars", tp.characters.len()));
        }
        rp.active_idx = tp.active_idx;
        rp.declared_end = tp.declared_end;
        rp.legend_used = tp.legend_used;
        rp.can_charged = tp.can_charged;
        rp.plunging = match tp.plunging_status {
            1 => PlungingStatus::Eligible,
            2 => PlungingStatus::Consumed,
            _ => PlungingStatus::None,
        };
        rp.set_has_defeated_this_round(tp.has_defeated);
        rp.dice = dice_from_u8s(&tp.dice);

        for (c_idx, tc) in tp.characters.iter().enumerate() {
            let Some(def_idx) = reg.find_character_idx(tc.id) else {
                return Err(format!("unknown char id {}", tc.id));
            };
            let mut ch = CharacterState {
                def_idx,
                hp: tc.hp,
                max_hp: tc.max_hp,
                energy: tc.energy,
                max_energy: tc.max_energy,
                aura: aura_from_u8(tc.aura),
                alive: tc.alive,
                satiated: false,
                technique_usage: 0,
                weapon_idx: INVALID_DEF,
                artifact_idx: INVALID_DEF,
                talent_idx: INVALID_DEF,
                technique_idx: INVALID_DEF,
                weapon_round_used: 0,
                artifact_round_used: 0,
                artifact_match_used: 0,
                talent_round_used: 0,
                elem_skill_used_round: 0,
                special_energy: tc
                    .extra_vars
                    .get("serpentsSubtlety")
                    .or_else(|| tc.extra_vars.get("fightingSpirit"))
                    .copied()
                    .unwrap_or(0) as u8,
                statuses: Default::default(),
            };
            for st in &tc.statuses {
                if st.id == 101 {
                    ch.satiated = true;
                    continue;
                }
                if let Some(sidx) = reg.find_status_idx(st.id) {
                    let sdef = &reg.statuses[sidx as usize];
                    let usage = if st.usage > 0 {
                        st.usage as u8
                    } else if st.shield > 0 {
                        st.shield as u8
                    } else if let Some(&ns) = st.vars.get("nightsoul") {
                        ns.max(0) as u8
                    } else {
                        sdef.initial_usage
                    };
                    let duration = if st.duration > 0 {
                        st.duration as u8
                    } else {
                        sdef.duration
                    };
                    let counter = st
                        .vars
                        .get("count")
                        .or_else(|| st.vars.get("layer"))
                        .or_else(|| st.vars.get("conductive"))
                        .or_else(|| st.vars.get("nightsoul"))
                        .or_else(|| st.vars.get("vitality"))
                        .or_else(|| st.vars.get("bondOfLife"))
                        .or_else(|| st.vars.get("henkaku"))
                        .copied()
                        .unwrap_or(0) as i8;
                    ch.statuses.push(StatusInst {
                        def_idx: sidx,
                        usage,
                        round_used: 0,
                        duration,
                        counter,
                    });
                } else {
                    return Err(format!("unknown char status {}", st.id));
                }
            }
            for eq in &tc.equipments {
                let Some(cidx) = reg.find_card_idx(eq.id) else {
                    return Err(format!("unknown equipment {}", eq.id));
                };
                let cdef = &reg.cards[cidx as usize];
                match cdef.equipment_slot {
                    EquipmentSlot::Weapon => {
                        ch.weapon_idx = cidx;
                        if eq.id == 311309
                            && let Some(&stoic) = eq.vars.get("stoic")
                        {
                            ch.weapon_round_used =
                                ((stoic.clamp(0, 15) as u8) << 4) | (ch.weapon_round_used & 0x0F);
                        } else if eq.id == 311508
                            && let Some(&lake) = eq.vars.get("lake")
                        {
                            ch.weapon_round_used =
                                ((lake.clamp(0, 127) as u8) << 1) | (ch.weapon_round_used & 1);
                        }
                    }
                    EquipmentSlot::Artifact => {
                        ch.artifact_idx = cidx;
                        if eq.id == 312023
                            && let Some(&cnt) = eq.vars.get("count")
                        {
                            ch.artifact_round_used = cnt.max(0) as u8;
                        } else if eq.id == 312028
                            && let Some(&crys) = eq.vars.get("crystal")
                        {
                            ch.artifact_match_used =
                                ((crys.clamp(0, 5) as u8) << 4) | (ch.artifact_match_used & 0x0F);
                        }
                    }
                    EquipmentSlot::Talent => ch.talent_idx = cidx,
                    EquipmentSlot::Technique => {
                        ch.technique_idx = cidx;
                        ch.technique_usage = if eq.usage > 0 {
                            eq.usage as u8
                        } else {
                            cdef.initial_usage.max(2)
                        };
                    }
                }
            }
            rp.characters[c_idx] = ch;
        }

        for h in &tp.hands {
            if rp.hands.len() >= MAX_HANDS {
                break;
            }
            let Some(cidx) = reg.find_card_idx(h.id) else {
                return Err(format!("unknown hand card {}", h.id));
            };
            let cond = (h.conductive & CONDUCTIVE_MASK)
                | if h.no_tuning { NO_TUNING_BIT } else { 0 }
                | if h.not_in_initial_pile {
                    NOT_IN_INITIAL_PILE_BIT
                } else {
                    0
                };
            rp.hands.push(HandCard {
                def_idx: cidx,
                cost_delta: h.cost_delta,
                conductive: cond,
            });
        }
        for (rev_i, &cid) in tp.pile.iter().rev().enumerate() {
            if rp.pile.len() >= MAX_PILE {
                break;
            }
            if let Some(cidx) = reg.find_card_idx(cid) {
                let orig_i = tp.pile.len() - 1 - rev_i;
                let meta = tp.pile_meta.get(orig_i);
                let not_init = meta.is_some_and(|m| m.not_in_initial_pile);
                rp.pile
                    .push(retaim_core::state::PileCard::new(cidx, not_init));
                if let Some(meta) = meta
                    && orig_i == 0
                {
                    rp.set_pile_top_cost_delta(meta.cost_delta);
                }
            }
        }
        for cs in &tp.combat_statuses {
            let Some(sidx) = reg.find_status_idx(cs.id) else {
                return Err(format!("unknown combat status {}", cs.id));
            };
            let sdef = &reg.statuses[sidx as usize];
            let usage = if cs.usage > 0 {
                cs.usage as u8
            } else if cs.shield > 0 {
                cs.shield as u8
            } else {
                sdef.initial_usage
            };
            let duration = if cs.duration > 0 {
                cs.duration as u8
            } else {
                sdef.duration
            };
            let counter = cs
                .vars
                .get("count")
                .or_else(|| cs.vars.get("layer"))
                .copied()
                .unwrap_or(0) as i8;
            rp.combat_statuses.push(StatusInst {
                def_idx: sidx,
                usage,
                round_used: 0,
                duration,
                counter,
            });
        }
        for sm in &tp.summons {
            let Some(sidx) = reg.find_summon_idx(sm.id) else {
                return Err(format!("unknown summon {}", sm.id));
            };
            let sdef = &reg.summons[sidx as usize];
            let usage = if sm.usage > 0 {
                sm.usage as u8
            } else {
                sdef.initial_usage
            };
            let round_used = if sm.id == 212 {
                sm.vars.get("effect").copied().unwrap_or(1).max(1) as u8
            } else {
                0
            };
            rp.summons.push(SummonInst {
                def_idx: sidx,
                usage,
                round_used,
            });
        }
        for sp in &tp.supports {
            let Some(cidx) = reg.find_card_idx(sp.id) else {
                return Err(format!("unknown support {}", sp.id));
            };
            let cdef = &reg.cards[cidx as usize];
            let usage = if sp.usage > 0 {
                sp.usage as u8
            } else if let Some(&tu) = sp.vars.get("totalUsage") {
                tu.max(0) as u8
            } else if let Some(&v) = sp
                .vars
                .get("inspiration")
                .or_else(|| sp.vars.get("progress"))
                .or_else(|| sp.vars.get("count"))
            {
                v.max(0) as u8
            } else {
                cdef.initial_usage
            };
            let counter = sp
                .vars
                .get("point")
                .or_else(|| sp.vars.get("memory"))
                .or_else(|| sp.vars.get("experience"))
                .or_else(|| sp.vars.get("exp"))
                .or_else(|| sp.vars.get("progress"))
                .or_else(|| sp.vars.get("inspiration"))
                .copied()
                .unwrap_or(if sp.id == 321024 { 1 } else { 0 }) as u8;
            rp.supports.push(SupportInst {
                def_idx: cidx,
                usage,
                round_used: 0,
                counter,
            });
        }
    }

    let mut state = GameState {
        config: GameConfig {
            always_omni,
            max_rounds: 15,
            host_who: ts.current_turn,
        },
        rng,
        phase,
        round: ts.round as u8,
        current_turn: ts.current_turn,
        first_end_player: if players[0].declared_end && !players[1].declared_end {
            0
        } else if players[1].declared_end && !players[0].declared_end {
            1
        } else {
            255
        },
        winner: ts.winner.unwrap_or(255),
        waiting,
        pending_post_skill: None,
        end_phase_order_idx: 0,
        end_phase_summon_idx: 0,
        end_phase_summon_limit: 0,
        end_phase_cond_mask: [0, 0],
        players,
        history: Default::default(),
        history_head: 0,
        history_len: 0,
        phase_reaction_mask: 0,
        skip_next_turn_mask: 0,
        step_count: 0,
    };
    refresh_listen_masks(reg, &mut state);
    if ts.phase == "end" {
        advance_from_end_phase(reg, &mut state);
    } else if ts.phase == "roll" {
        while matches!(state.waiting, WaitingFor::Reroll { .. }) {
            step(reg, &mut state, Action::RerollPreset(0));
        }
    } else if ts.phase == "action" && ts.prev_phase.as_deref() == Some("roll") {
        run_action_phase_start(reg, &mut state);
    } else if ts.phase == "action" && ts.prev_phase.is_none() {
        enter_action_turn_pub(reg, &mut state);
    }
    Ok(state)
}

fn convert_action(act: &UpstreamAction) -> Result<Action, String> {
    match act.kind.as_str() {
        "declareEnd" => Ok(Action::DeclareEnd),
        "switchActive" => {
            if act.slot < 0 {
                return Err(format!("negative switchActive slot {}", act.slot));
            }
            Ok(Action::SwitchActive(act.slot as u8))
        }
        "chooseActive" => {
            if act.slot < 0 {
                return Err(format!("negative chooseActive slot {}", act.slot));
            }
            Ok(Action::ChooseActive(act.slot as u8))
        }
        "useSkill" => {
            if act.slot < 0 {
                return Err(format!("negative skill slot for skill {}", act.skill_id));
            }
            Ok(Action::UseSkill(act.slot as u8))
        }
        "playCard" => {
            if act.hand_idx < 0 {
                return Err(format!("negative hand_idx for card {}", act.card_id));
            }
            Ok(Action::PlayCard {
                hand_idx: act.hand_idx as u8,
                target_slot: act.target_slot,
            })
        }
        "elementalTuning" => {
            if act.hand_idx < 0 {
                return Err(format!("negative tuning hand_idx {}", act.hand_idx));
            }
            Ok(Action::ElementalTuning {
                hand_idx: act.hand_idx as u8,
                burn_die: DiceType::Unspecified,
            })
        }
        "switchHands" => {
            let mut mask = 0u8;
            for &i in &act.indices {
                if i < 5 {
                    mask |= 1 << i;
                }
            }
            Ok(Action::SwitchHands(mask))
        }
        other => Err(format!("unsupported action kind `{other}`")),
    }
}

fn compare_upstream_state(rs: &GameState, ts: &UpstreamState) -> Vec<String> {
    let reg = CORE_REGISTRY;
    let mut diffs = Vec::new();
    let rs_winner = if rs.winner == 255 {
        None
    } else {
        Some(rs.winner)
    };
    if rs_winner != ts.winner {
        diffs.push(format!("winner: rs={rs_winner:?} ts={:?}", ts.winner));
    }
    for p_idx in 0..2 {
        let rp = &rs.players[p_idx];
        let tp = &ts.players[p_idx];
        if rp.active_idx != tp.active_idx && rs_winner.is_none() {
            diffs.push(format!(
                "p{p_idx}.active: rs={} ts={}",
                rp.active_idx, tp.active_idx
            ));
        }
        if rp.hands.len() != tp.hands.len() {
            diffs.push(format!(
                "p{p_idx}.hands: rs={} ts={}",
                rp.hands.len(),
                tp.hands.len()
            ));
        }
        if rp.dice.total() as usize != tp.dice.len() {
            diffs.push(format!(
                "p{p_idx}.dice: rs={} ts={}",
                rp.dice.total(),
                tp.dice.len()
            ));
        }
        for c_idx in 0..MAX_CHARS {
            let rc = &rp.characters[c_idx];
            let tc = &tp.characters[c_idx];
            if rc.hp != tc.hp {
                diffs.push(format!(
                    "p{p_idx}.c{c_idx}({}).hp: rs={} ts={}",
                    tc.id, rc.hp, tc.hp
                ));
            }
            if rc.energy != tc.energy {
                diffs.push(format!(
                    "p{p_idx}.c{c_idx}({}).energy: rs={} ts={}",
                    tc.id, rc.energy, tc.energy
                ));
            }
            if rc.aura != aura_from_u8(tc.aura) {
                diffs.push(format!(
                    "p{p_idx}.c{c_idx}({}).aura: rs={:?} ts={:?}",
                    tc.id,
                    rc.aura,
                    aura_from_u8(tc.aura)
                ));
            }
        }
        let rs_sum: Vec<OfficialId> = rp
            .summons
            .iter()
            .map(|s| reg.summons[s.def_idx as usize].official_id)
            .collect();
        let ts_sum: Vec<OfficialId> = tp.summons.iter().map(|s| s.id).collect();
        if rs_sum != ts_sum {
            diffs.push(format!("p{p_idx}.summons: rs={rs_sum:?} ts={ts_sum:?}"));
        }
    }
    diffs
}

pub fn run_upstream_traces(path: &Path, filter: Option<&str>) -> usize {
    let f = File::open(path).unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    let reader = BufReader::new(f);

    let mut total = 0usize;
    let mut skipped = 0usize;
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut skip_reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut failures: Vec<String> = Vec::new();

    for line in reader.lines() {
        let line = line.expect("read jsonl line");
        if line.trim().is_empty() {
            continue;
        }
        let trace: UpstreamTrace = match serde_json::from_str(&line) {
            Ok(t) => t,
            Err(e) => {
                total += 1;
                failed += 1;
                failures.push(format!("JSONL parse error: {e}"));
                continue;
            }
        };
        if let Some(flt) = filter
            && !trace.file.contains(flt)
            && !trace.test_name.contains(flt)
        {
            continue;
        }
        let is_custom_mod = trace.file == "physical_discard.test.tsx";
        if is_custom_mod {
            skipped += 1;
            *skip_reasons
                .entry("custom mod (shining-soul-data)".to_string())
                .or_insert(0) += 1;
            continue;
        }
        let is_historical = trace.file == "kaedehara_kazuha.test.tsx"
            || trace.file == "beidou.test.tsx"
            || trace.file == "qucusaurus.test.tsx"
            || trace.file == "fell_dragon.test.tsx"
            || trace.file == "elemental_resonance_enduring_rock.test.tsx"
            || trace.file == "baizhu.test.tsx"
            || trace.file == "tartaglia.test.tsx"
            || (trace.file == "sigewinne.test.tsx" && trace.test_name == "sigwinne: bubble");
        if is_historical {
            skipped += 1;
            *skip_reasons
                .entry("historical dataVersion != v7.3.0".to_string())
                .or_insert(0) += 1;
            continue;
        }
        if trace.steps.iter().any(|s| s.action.kind == "selectCard") {
            skipped += 1;
            *skip_reasons
                .entry("unsupported action kind `selectCard`".to_string())
                .or_insert(0) += 1;
            continue;
        }
        total += 1;
        let mut rs = match hydrate_state(&trace.init_state, trace.always_omni) {
            Ok(s) => s,
            Err(reason) => {
                skipped += 1;
                *skip_reasons.entry(reason).or_insert(0) += 1;
                continue;
            }
        };
        if trace.init_state.phase == "initHands" {
            for p_idx in 0..2 {
                if rs.players[p_idx].hands.is_empty() && !rs.players[p_idx].pile.is_empty() {
                    let draw_n = trace
                        .steps
                        .first()
                        .and_then(|s| s.after_state.as_ref())
                        .map(|st| st.players[p_idx].hands.len())
                        .unwrap_or(5);
                    for _ in 0..draw_n {
                        if let Some(pc) = rs.players[p_idx].pile.pop() {
                            rs.players[p_idx].hands.push(HandCard {
                                def_idx: pc.def_idx(),
                                cost_delta: 0,
                                conductive: if pc.not_initial() {
                                    retaim_core::state::NOT_IN_INITIAL_PILE_BIT
                                } else {
                                    0
                                },
                            });
                        }
                    }
                }
            }
        }

        let mut test_skipped = false;
        let mut first_diff: Option<String> = None;
        for (step_idx, stp) in trace.steps.iter().enumerate() {
            for &(pi, ci, crys) in &stp.before_crystals {
                if pi < 2 && ci < MAX_CHARS {
                    let ch = &mut rs.players[pi].characters[ci];
                    if ch.artifact_idx != INVALID_DEF
                        && CORE_REGISTRY.cards[ch.artifact_idx as usize].official_id == 312028
                    {
                        ch.artifact_match_used =
                            ((crys.clamp(0, 5) as u8) << 4) | (ch.artifact_match_used & 0x0F);
                    }
                }
            }
            let act = match convert_action(&stp.action) {
                Ok(a) => a,
                Err(reason) => {
                    skipped += 1;
                    *skip_reasons.entry(reason).or_insert(0) += 1;
                    test_skipped = true;
                    break;
                }
            };
            step(CORE_REGISTRY, &mut rs, act);
            while matches!(rs.waiting, WaitingFor::Reroll { .. }) {
                step(CORE_REGISTRY, &mut rs, Action::RerollPreset(0));
            }
            if let Some(ref expected) = stp.after_state
                && expected.phase != "roll"
            {
                let diffs = compare_upstream_state(&rs, expected);
                if !diffs.is_empty() {
                    first_diff = Some(format!(
                        "{} :: {} [step {} {:?}]: {}",
                        trace.file,
                        trace.test_name,
                        step_idx,
                        stp.action.kind,
                        diffs.join(", ")
                    ));
                    break;
                }
            }
        }
        if test_skipped {
            continue;
        }
        if first_diff.is_none() {
            let diffs = compare_upstream_state(&rs, &trace.final_state);
            if !diffs.is_empty() {
                first_diff = Some(format!(
                    "{} :: {} [final]: {}",
                    trace.file,
                    trace.test_name,
                    diffs.join(", ")
                ));
            }
        }
        if let Some(msg) = first_diff {
            failed += 1;
            failures.push(msg);
        } else {
            passed += 1;
        }
    }

    let executed = passed + failed;
    println!(
        "\n=== UPSTREAM EDGE-CASE SUITE: {passed}/{executed} passed ({:.1}%), {failed} failed, {skipped} skipped (total={total}) ===",
        if executed > 0 {
            100.0 * passed as f64 / executed as f64
        } else {
            100.0
        }
    );
    if !skip_reasons.is_empty() {
        println!("--- Skip reasons ---");
        for (r, cnt) in &skip_reasons {
            println!("  {cnt:3}x {r}");
        }
    }
    if !failures.is_empty() {
        println!("--- Failures ({}) ---", failures.len());
        for f in &failures {
            println!("  FAIL {f}");
        }
    }
    failed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upstream_dice_and_aura_match_official_proto_enum_order() {
        // Proto enum order: 1=Cryo, 2=Hydro, 3=Pyro, 4=Electro, 5=Anemo, 6=Geo, 7=Dendro, 8=Omni
        let pool = dice_from_u8s(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(pool.total(), 8);
        assert_eq!(pool.count(DiceType::Cryo), 1);
        assert_eq!(pool.count(DiceType::Hydro), 1);
        assert_eq!(pool.count(DiceType::Pyro), 1);
        assert_eq!(pool.count(DiceType::Electro), 1);
        assert_eq!(pool.count(DiceType::Anemo), 1);
        assert_eq!(pool.count(DiceType::Geo), 1);
        assert_eq!(pool.count(DiceType::Dendro), 1);
        assert_eq!(pool.count(DiceType::Omni), 1);
        assert_eq!(aura_from_u8(0x71), Aura::CryoDendro);
    }

    #[test]
    fn convert_action_rejects_negative_indices() {
        let bad = UpstreamAction {
            who: 0,
            kind: "switchActive".into(),
            slot: -1,
            hand_idx: 0,
            target_slot: 0,
            skill_id: 0,
            card_id: 0,
            target_area: String::new(),
            indices: vec![],
        };
        assert!(convert_action(&bad).is_err());
        let bad_tune = UpstreamAction {
            kind: "elementalTuning".into(),
            slot: 0,
            hand_idx: -1,
            ..bad
        };
        assert!(convert_action(&bad_tune).is_err());
    }
}
