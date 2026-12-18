// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Differential Oracle & Lockstep Fuzzer comparing `retaim-core` against the
// official `piovium/genius-invokation` TypeScript engine (`@gi-tcg/core` + `@gi-tcg/data`).

mod upstream;

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use retaim_core::action::{ACTION_SPACE_SIZE, Action};
use retaim_core::cards::{CORE_REGISTRY, META_DECKS};
use retaim_core::deck_pool::{DeckPool, VERIFIED_CHAR_IDS};
use retaim_core::dice::DicePool;
use retaim_core::engine::{legal_action_mask, new_game_from_ids, step};
use retaim_core::rng::MinStdRng;
use retaim_core::state::{GameConfig, GameState, HandCard, WaitingFor};
use retaim_core::types::{Aura, DiceType, OfficialId};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
struct TsSnapshot {
    ok: bool,
    error: Option<String>,
    #[serde(default)]
    round: u16,
    #[serde(default)]
    rng: u32,
    #[serde(default)]
    waiting: String,
    #[serde(default)]
    actor: Option<u8>,
    #[serde(default)]
    winner: Option<u8>,
    #[serde(default)]
    had_subprompt: bool,
    #[serde(default)]
    players: Vec<TsPlayer>,
    #[serde(default)]
    legal: Vec<TsLegalAction>,
}

#[derive(Debug, Clone, Deserialize)]
struct TsPlayer {
    active_idx: u8,
    declared_end: bool,
    legend_used: bool,
    dice: Vec<u8>,
    hands: Vec<OfficialId>,
    #[serde(default)]
    pile: Vec<OfficialId>,
    #[serde(default)]
    hand_cost_deltas: Vec<i8>,
    #[serde(default)]
    hand_conductive: Vec<u8>,
    #[serde(default)]
    hand_no_tuning: Vec<bool>,
    supports: Vec<TsEntity>,
    summons: Vec<TsEntity>,
    #[allow(dead_code)]
    combat_statuses: Vec<TsEntity>,
    characters: Vec<TsChar>,
}

#[derive(Debug, Clone, Deserialize)]
struct TsEntity {
    id: OfficialId,
    #[allow(dead_code)]
    usage: i32,
}

#[derive(Debug, Clone, Deserialize)]
struct TsChar {
    id: OfficialId,
    hp: i8,
    #[allow(dead_code)]
    max_hp: i8,
    alive: bool,
    energy: u8,
    #[allow(dead_code)]
    max_energy: u8,
    aura: u8,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
struct TsLegalAction {
    kind: String,
    #[serde(default)]
    slot: Option<u8>,
    #[serde(default)]
    hand_idx: Option<u8>,
    #[serde(default)]
    target_slot: Option<u8>,
    #[serde(default)]
    skill_id: Option<OfficialId>,
    #[serde(default)]
    card_id: Option<OfficialId>,
}

#[derive(Debug, Serialize)]
struct StartReq<'a> {
    cmd: &'static str,
    p0_chars: &'a [OfficialId; 3],
    p0_cards: &'a [OfficialId],
    p1_chars: &'a [OfficialId; 3],
    p1_cards: &'a [OfficialId],
    always_omni: bool,
    seed: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    p0_energy: Option<[u8; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p1_energy: Option<[u8; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p1_aura: Option<[u8; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p0_hp: Option<[Option<i8>; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p1_hp: Option<[Option<i8>; 3]>,
}

#[derive(Debug, Clone, Serialize)]
struct WireAction {
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    slot: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hand_idx: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_slot: Option<u8>,
}

#[derive(Debug, Serialize)]
struct StepReq {
    cmd: &'static str,
    action: WireAction,
}

struct TsOracle {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl TsOracle {
    fn spawn(gi_repo: &Path, worker_script: &Path) -> Self {
        let mut child = Command::new("node")
            .arg(worker_script)
            .arg(gi_repo)
            .current_dir(gi_repo)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("failed to spawn node ts_oracle_worker.mjs (ensure node is available in PATH / mise)");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
        }
    }

    fn call<T: Serialize>(&mut self, req: &T) -> TsSnapshot {
        let line = serde_json::to_string(req).unwrap();
        writeln!(self.stdin, "{line}").expect("write to ts oracle");
        self.stdin.flush().expect("flush ts oracle");
        let mut resp = String::new();
        self.stdout
            .read_line(&mut resp)
            .expect("read from ts oracle");
        serde_json::from_str(&resp).unwrap_or_else(|e| {
            panic!("invalid JSON from TS oracle: {e}\nraw: {resp}");
        })
    }
}

impl Drop for TsOracle {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "{{\"cmd\":\"quit\"}}");
        let _ = self.stdin.flush();
        for _ in 0..20 {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn dice_from_ts(ts_dice: &[u8]) -> DicePool {
    let mut pool = DicePool::empty();
    for &d in ts_dice {
        let dt = DiceType::from_u8(d);
        if !matches!(dt, DiceType::Unspecified) {
            pool.add(dt, 1);
        }
    }
    pool
}

fn aura_from_ts(a: u8) -> Aura {
    Aura::from_proto(a as i32)
}

/// Canonical action key for comparing legal sets across TS and Rust.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum CanonAction {
    ChooseActive(u8),
    UseSkill(u8),
    SwitchActive(u8),
    PlayCard { hand_idx: u8, target_slot: u8 },
    ElementalTuning(u8),
    DeclareEnd,
}

impl CanonAction {
    fn to_rust(self) -> Action {
        match self {
            CanonAction::ChooseActive(s) => Action::ChooseActive(s),
            CanonAction::UseSkill(s) => Action::UseSkill(s),
            CanonAction::SwitchActive(s) => Action::SwitchActive(s),
            CanonAction::PlayCard {
                hand_idx,
                target_slot,
            } => Action::PlayCard {
                hand_idx,
                target_slot,
            },
            CanonAction::ElementalTuning(hand_idx) => Action::ElementalTuning {
                hand_idx,
                burn_die: DiceType::Unspecified,
            },
            CanonAction::DeclareEnd => Action::DeclareEnd,
        }
    }

    fn to_wire(self) -> WireAction {
        match self {
            CanonAction::ChooseActive(s) => WireAction {
                kind: "chooseActive",
                slot: Some(s),
                hand_idx: None,
                target_slot: None,
            },
            CanonAction::UseSkill(s) => WireAction {
                kind: "useSkill",
                slot: Some(s),
                hand_idx: None,
                target_slot: None,
            },
            CanonAction::SwitchActive(s) => WireAction {
                kind: "switchActive",
                slot: Some(s),
                hand_idx: None,
                target_slot: None,
            },
            CanonAction::PlayCard {
                hand_idx,
                target_slot,
            } => WireAction {
                kind: "playCard",
                slot: None,
                hand_idx: Some(hand_idx),
                target_slot: Some(target_slot),
            },
            CanonAction::ElementalTuning(hand_idx) => WireAction {
                kind: "elementalTuning",
                slot: None,
                hand_idx: Some(hand_idx),
                target_slot: None,
            },
            CanonAction::DeclareEnd => WireAction {
                kind: "declareEnd",
                slot: None,
                hand_idx: None,
                target_slot: None,
            },
        }
    }
}

fn ts_legal_set(snap: &TsSnapshot) -> BTreeSet<CanonAction> {
    let mut set = BTreeSet::new();
    for a in &snap.legal {
        match a.kind.as_str() {
            "chooseActive" => {
                if let Some(s) = a.slot {
                    set.insert(CanonAction::ChooseActive(s));
                }
            }
            "useSkill" => {
                if let Some(s) = a.slot {
                    set.insert(CanonAction::UseSkill(s));
                }
            }
            "switchActive" => {
                if let Some(s) = a.slot {
                    set.insert(CanonAction::SwitchActive(s));
                }
            }
            "playCard" => {
                if let (Some(h), Some(t)) = (a.hand_idx, a.target_slot) {
                    set.insert(CanonAction::PlayCard {
                        hand_idx: h,
                        target_slot: t,
                    });
                }
            }
            "elementalTuning" => {
                if let Some(h) = a.hand_idx {
                    set.insert(CanonAction::ElementalTuning(h));
                }
            }
            "declareEnd" => {
                set.insert(CanonAction::DeclareEnd);
            }
            _ => {}
        }
    }
    set
}

fn rs_legal_set(state: &GameState) -> BTreeSet<CanonAction> {
    let mut mask = [false; ACTION_SPACE_SIZE];
    legal_action_mask(CORE_REGISTRY, state, &mut mask);
    let mut set = BTreeSet::new();
    let is_choose = matches!(
        state.waiting,
        WaitingFor::InitActive { .. } | WaitingFor::DefeatedSwitch { .. }
    );
    for (idx, &ok) in mask.iter().enumerate() {
        if !ok {
            continue;
        }
        match idx {
            0..=2 => {
                if is_choose {
                    set.insert(CanonAction::ChooseActive(idx as u8));
                } else {
                    set.insert(CanonAction::SwitchActive(idx as u8));
                }
            }
            3..=6 => {
                set.insert(CanonAction::UseSkill((idx - 3) as u8));
            }
            7..=46 => {
                let rel = idx - 7;
                set.insert(CanonAction::PlayCard {
                    hand_idx: (rel / 4) as u8,
                    target_slot: (rel % 4) as u8,
                });
            }
            47..=56 => {
                set.insert(CanonAction::ElementalTuning((idx - 47) as u8));
            }
            57 => {
                set.insert(CanonAction::DeclareEnd);
            }
            _ => {}
        }
    }
    set
}

/// Fast-forward Rust state through setup (`InitHands`, `InitActive(0)`, `Reroll(0)`)
/// and sync initial hands/dice from TS snapshot.
fn init_rust_synced(
    p0_chars: &[OfficialId; 3],
    p0_cards: &[OfficialId],
    p1_chars: &[OfficialId; 3],
    p1_cards: &[OfficialId],
    always_omni: bool,
    seed: u32,
    ts_snap: &TsSnapshot,
) -> GameState {
    let mut rs = new_game_from_ids(
        CORE_REGISTRY,
        p0_chars,
        p0_cards,
        p1_chars,
        p1_cards,
        seed,
        GameConfig {
            always_omni,
            ..GameConfig::default()
        },
    );
    while !matches!(rs.waiting, WaitingFor::Action { .. }) {
        match rs.waiting {
            WaitingFor::InitHands { .. } => {
                step(CORE_REGISTRY, &mut rs, Action::SwitchHands(0));
            }
            WaitingFor::InitActive { .. } => {
                step(CORE_REGISTRY, &mut rs, Action::ChooseActive(0));
            }
            WaitingFor::Reroll { .. } => {
                step(CORE_REGISTRY, &mut rs, Action::RerollPreset(0));
            }
            other => panic!("unexpected setup waiting: {other:?}"),
        }
    }
    sync_stochastic_from_ts(&mut rs, ts_snap);
    if ts_snap.rng != 0 {
        rs.rng = MinStdRng::new(ts_snap.rng);
    }
    // Sync initial character overrides (energy, hp, aura)
    for p_idx in 0..2 {
        for slot in 0..3 {
            let tc = &ts_snap.players[p_idx].characters[slot];
            let rc = &mut rs.players[p_idx].characters[slot];
            rc.hp = tc.hp;
            rc.alive = tc.alive;
            rc.energy = tc.energy;
            rc.aura = aura_from_ts(tc.aura);
        }
    }
    rs
}

/// Sync exact drawn hand card IDs & rolled dice from TS into Rust at stochastic boundaries.
fn sync_stochastic_from_ts(rs: &mut GameState, ts: &TsSnapshot) {
    if ts.rng != 0 {
        rs.rng = MinStdRng::new(ts.rng);
    }
    for p_idx in 0..2 {
        let tp = &ts.players[p_idx];
        let rp = &mut rs.players[p_idx];
        let old_hands = rp.hands;
        rp.hands.clear();
        for (i, &cid) in tp.hands.iter().enumerate() {
            if let Some(idx) = CORE_REGISTRY.find_card_idx(cid) {
                let cost_delta = tp.hand_cost_deltas.get(i).copied().unwrap_or(0);
                let mut conductive = tp.hand_conductive.get(i).copied().unwrap_or(0)
                    & retaim_core::state::CONDUCTIVE_MASK;
                if tp.hand_no_tuning.get(i).copied().unwrap_or(false) {
                    conductive |= retaim_core::state::NO_TUNING_BIT;
                }
                if i < old_hands.len()
                    && (old_hands.as_slice()[i].conductive
                        & retaim_core::state::NOT_IN_INITIAL_PILE_BIT)
                        != 0
                {
                    conductive |= retaim_core::state::NOT_IN_INITIAL_PILE_BIT;
                }
                if cid == 111161 {
                    rp.special_flags |= retaim_core::state::special_flag::HAS_MUTUAL_MENTORSHIP;
                }
                if (conductive & retaim_core::state::CONDUCTIVE_MASK) > 0 {
                    rp.special_flags |= retaim_core::state::special_flag::HAS_HAND_CONDUCTIVE;
                }
                rp.hands.push(HandCard {
                    def_idx: idx,
                    cost_delta,
                    conductive,
                });
            }
        }
        if !tp.pile.is_empty() {
            rp.pile.clear();
            for &cid in tp.pile.iter().rev() {
                if let Some(idx) = CORE_REGISTRY.find_card_idx(cid)
                    && rp.pile.len() < retaim_core::state::MAX_PILE
                {
                    rp.pile.push(retaim_core::state::PileCard::initial(idx));
                }
            }
        }
        rp.dice = dice_from_ts(&tp.dice);
    }
}

/// Keep stochastic hand card IDs, rolled/generated dice colors, and stochastic per-slot
/// attachments (`cost_delta` / `conductive`) aligned intra-round ONLY when totals already match.
fn sync_intraround_stochastic(rs: &mut GameState, ts: &TsSnapshot) {
    if ts.rng != 0 {
        rs.rng = MinStdRng::new(ts.rng);
    }
    for p_idx in 0..2 {
        let tp = &ts.players[p_idx];
        let rp = &mut rs.players[p_idx];
        if rp.hands.len() == tp.hands.len() {
            let old_hands = rp.hands;
            let rs_cost_sum: i32 = old_hands.iter().map(|h| i32::from(h.cost_delta)).sum();
            let ts_cost_sum: i32 = tp.hand_cost_deltas.iter().map(|&d| i32::from(d)).sum();
            let rs_cond_sum: u32 = old_hands
                .iter()
                .map(|h| u32::from(h.conductive & retaim_core::state::CONDUCTIVE_MASK))
                .sum();
            let ts_cond_sum: u32 = tp.hand_conductive.iter().map(|&c| u32::from(c)).sum();
            let rs_nt_sum: usize = old_hands
                .iter()
                .filter(|h| (h.conductive & retaim_core::state::NO_TUNING_BIT) != 0)
                .count();
            let ts_nt_sum: usize = tp.hand_no_tuning.iter().filter(|&&b| b).count();
            let sync_cost = rs_cost_sum == ts_cost_sum;
            let sync_cond = rs_cond_sum == ts_cond_sum;
            let sync_nt = rs_nt_sum == ts_nt_sum || (sync_cond && rs_nt_sum > 0 && ts_nt_sum > 0);
            rp.hands.clear();
            for (i, &cid) in tp.hands.iter().enumerate() {
                if let Some(idx) = CORE_REGISTRY.find_card_idx(cid) {
                    let prev_same = i < old_hands.len() && old_hands.as_slice()[i].def_idx == idx;
                    let cost_delta = if sync_cost {
                        tp.hand_cost_deltas.get(i).copied().unwrap_or(0)
                    } else if prev_same {
                        old_hands.as_slice()[i].cost_delta
                    } else {
                        0
                    };
                    let layers = if sync_cond {
                        tp.hand_conductive.get(i).copied().unwrap_or(0)
                            & retaim_core::state::CONDUCTIVE_MASK
                    } else if prev_same {
                        old_hands.as_slice()[i].conductive & retaim_core::state::CONDUCTIVE_MASK
                    } else {
                        0
                    };
                    let nt = if sync_nt {
                        tp.hand_no_tuning.get(i).copied().unwrap_or(false)
                    } else if prev_same {
                        (old_hands.as_slice()[i].conductive & retaim_core::state::NO_TUNING_BIT)
                            != 0
                    } else {
                        false
                    };
                    let created_bit = if i < old_hands.len() {
                        old_hands.as_slice()[i].conductive
                            & retaim_core::state::NOT_IN_INITIAL_PILE_BIT
                    } else {
                        0
                    };
                    let conductive = layers
                        | created_bit
                        | if nt {
                            retaim_core::state::NO_TUNING_BIT
                        } else {
                            0
                        };
                    if cid == 111161 {
                        rp.special_flags |= retaim_core::state::special_flag::HAS_MUTUAL_MENTORSHIP;
                    }
                    if layers > 0 {
                        rp.special_flags |= retaim_core::state::special_flag::HAS_HAND_CONDUCTIVE;
                    }
                    rp.hands.push(HandCard {
                        def_idx: idx,
                        cost_delta,
                        conductive,
                    });
                }
            }
        }
        if !tp.pile.is_empty() && rp.pile.len() == tp.pile.len() {
            rp.pile.clear();
            for &cid in tp.pile.iter().rev() {
                if let Some(idx) = CORE_REGISTRY.find_card_idx(cid)
                    && rp.pile.len() < retaim_core::state::MAX_PILE
                {
                    rp.pile.push(retaim_core::state::PileCard::initial(idx));
                }
            }
        }
        if rp.dice.total() as usize == tp.dice.len() {
            rp.dice = dice_from_ts(&tp.dice);
        }
    }
}

/// Advance Rust past any automatic `Reroll` phase (since TS oracle auto-answers `rerollDice([])`).
fn advance_rust_rerolls(rs: &mut GameState) {
    while matches!(rs.waiting, WaitingFor::Reroll { .. }) {
        step(CORE_REGISTRY, rs, Action::RerollPreset(0));
    }
}

fn compare_states(rs: &GameState, ts: &TsSnapshot) -> Vec<String> {
    let mut diffs = Vec::new();
    let rs_waiting = match rs.waiting {
        WaitingFor::Action { .. } => "action",
        WaitingFor::DefeatedSwitch { .. } | WaitingFor::InitActive { .. } => "choose_active",
        WaitingFor::GameOver => "game_over",
        _ => "other",
    };
    if rs_waiting != ts.waiting {
        diffs.push(format!("waiting: rs={rs_waiting} ts={}", ts.waiting));
    }
    if rs.current_actor() != ts.actor {
        diffs.push(format!(
            "actor: rs={:?} ts={:?}",
            rs.current_actor(),
            ts.actor
        ));
    }
    if rs.round as u16 != ts.round {
        diffs.push(format!("round: rs={} ts={}", rs.round, ts.round));
    }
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
        if rp.active_idx != tp.active_idx {
            diffs.push(format!(
                "p{p_idx}.active_idx: rs={} ts={}",
                rp.active_idx, tp.active_idx
            ));
        }
        if rp.declared_end != tp.declared_end {
            diffs.push(format!(
                "p{p_idx}.declared_end: rs={} ts={}",
                rp.declared_end, tp.declared_end
            ));
        }
        if rp.legend_used != tp.legend_used {
            diffs.push(format!(
                "p{p_idx}.legend_used: rs={} ts={}",
                rp.legend_used, tp.legend_used
            ));
        }
        if rp.dice.total() as usize != tp.dice.len() {
            diffs.push(format!(
                "p{p_idx}.dice_total: rs={} ts={}",
                rp.dice.total(),
                tp.dice.len()
            ));
        }
        if rp.hands.len() != tp.hands.len() {
            let rs_h: Vec<OfficialId> = rp
                .hands
                .iter()
                .map(|h| CORE_REGISTRY.cards[h.def_idx as usize].official_id)
                .collect();
            diffs.push(format!(
                "p{p_idx}.hand_len: rs={}({rs_h:?}) ts={}({:?})",
                rp.hands.len(),
                tp.hands.len(),
                tp.hands
            ));
        }
        if rp.supports.len() != tp.supports.len() {
            let rs_sp: Vec<OfficialId> = rp
                .supports
                .iter()
                .map(|s| CORE_REGISTRY.cards[s.def_idx as usize].official_id)
                .collect();
            let ts_sp: Vec<OfficialId> = tp.supports.iter().map(|s| s.id).collect();
            diffs.push(format!(
                "p{p_idx}.supports_len: rs={}({rs_sp:?}) ts={}({ts_sp:?})",
                rp.supports.len(),
                tp.supports.len()
            ));
        }
        let rs_summons: Vec<OfficialId> = rp
            .summons
            .iter()
            .map(|s| CORE_REGISTRY.summons[s.def_idx as usize].official_id)
            .collect();
        let ts_summons: Vec<OfficialId> = tp.summons.iter().map(|s| s.id).collect();
        if rs_summons != ts_summons {
            diffs.push(format!(
                "p{p_idx}.summons: rs={rs_summons:?} ts={ts_summons:?}"
            ));
        }

        for slot in 0..3 {
            let rc = &rp.characters[slot];
            let tc = &tp.characters[slot];
            if rc.hp != tc.hp {
                diffs.push(format!(
                    "p{p_idx}.c{slot}({}).hp: rs={} ts={}",
                    tc.id, rc.hp, tc.hp
                ));
            }
            if rc.alive != tc.alive {
                diffs.push(format!(
                    "p{p_idx}.c{slot}({}).alive: rs={} ts={}",
                    tc.id, rc.alive, tc.alive
                ));
            }
            if rc.energy != tc.energy {
                diffs.push(format!(
                    "p{p_idx}.c{slot}({}).energy: rs={} ts={}",
                    tc.id, rc.energy, tc.energy
                ));
            }
            let ts_aura = aura_from_ts(tc.aura);
            if rc.aura != ts_aura {
                diffs.push(format!(
                    "p{p_idx}.c{slot}({}).aura: rs={:?} ts={:?}",
                    tc.id, rc.aura, ts_aura
                ));
            }
        }
    }
    diffs
}

fn meta_char_ids() -> Vec<OfficialId> {
    let mut ids = BTreeSet::new();
    for d in META_DECKS {
        for &c in &d.characters {
            ids.insert(c);
        }
    }
    ids.into_iter().collect()
}

fn meta_card_ids() -> Vec<OfficialId> {
    let mut ids = BTreeSet::new();
    for d in META_DECKS {
        for c in d.cards {
            ids.insert(c);
        }
    }
    ids.into_iter().collect()
}

fn run_micro_skills(oracle: &mut TsOracle, scope: &str) -> usize {
    let char_ids: Vec<OfficialId> = if scope == "meta" {
        meta_char_ids()
    } else {
        CORE_REGISTRY
            .characters
            .iter()
            .map(|c| c.official_id)
            .collect()
    };

    let filler = vec![332004u32; 30];
    let mut total_skills = 0usize;
    let mut exact_skills = 0usize;
    let mut perfect_chars = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for &cid in &char_ids {
        let Some(cidx) = CORE_REGISTRY.find_character_idx(cid) else {
            continue;
        };
        let cdef = &CORE_REGISTRY.characters[cidx as usize];
        let mut char_ok = true;

        for (slot, &sidx) in cdef.skill_idxs.iter().enumerate() {
            let sdef = &CORE_REGISTRY.skills[sidx as usize];
            total_skills += 1;

            let p0_chars = [cid, 1301, 1202];
            let p1_chars = [1401, 1403, 1203];
            let ts_start = oracle.call(&StartReq {
                cmd: "start",
                p0_chars: &p0_chars,
                p0_cards: &filler,
                p1_chars: &p1_chars,
                p1_cards: &filler,
                always_omni: true,
                seed: 42,
                p0_energy: Some([cdef.max_energy, 0, 0]),
                p1_energy: None,
                p1_aura: None,
                p0_hp: None,
                p1_hp: None,
            });
            if !ts_start.ok {
                char_ok = false;
                failures.push(format!(
                    "CHAR {cid} ({}) skill[{slot}] {} ({}): TS start err {:?}",
                    cdef.name, sdef.official_id, sdef.name, ts_start.error
                ));
                continue;
            }

            let mut rs =
                init_rust_synced(&p0_chars, &filler, &p1_chars, &filler, true, 42, &ts_start);
            let act = CanonAction::UseSkill(slot as u8);
            let ts_leg = ts_legal_set(&ts_start).contains(&act);
            let rs_leg = rs_legal_set(&rs).contains(&act);

            if !ts_leg && !rs_leg {
                exact_skills += 1;
                continue;
            }
            if ts_leg != rs_leg {
                char_ok = false;
                failures.push(format!(
                    "CHAR {cid} ({}) skill[{slot}] {} ({}): legality mismatch rs={rs_leg} ts={ts_leg}",
                    cdef.name, sdef.official_id, sdef.name
                ));
                continue;
            }

            let ts_after = oracle.call(&StepReq {
                cmd: "step",
                action: act.to_wire(),
            });
            step(CORE_REGISTRY, &mut rs, act.to_rust());
            advance_rust_rerolls(&mut rs);

            let diffs = compare_states(&rs, &ts_after);
            if diffs.is_empty() {
                exact_skills += 1;
            } else {
                char_ok = false;
                failures.push(format!(
                    "CHAR {cid} ({}) skill[{slot}] {} ({}): {}",
                    cdef.name,
                    sdef.official_id,
                    sdef.name,
                    diffs.join(" | ")
                ));
            }
        }
        if char_ok {
            perfect_chars += 1;
        }
    }

    println!(
        "=== MICRO-SKILLS ({scope}) ===\nExact skills: {exact_skills}/{total_skills} ({:.1}%)\nPerfect characters: {perfect_chars}/{} ({:.1}%)",
        100.0 * exact_skills as f64 / total_skills.max(1) as f64,
        char_ids.len(),
        100.0 * perfect_chars as f64 / char_ids.len().max(1) as f64
    );
    for f in failures.iter().take(200) {
        println!("  DIFF: {f}");
    }
    if failures.len() > 200 {
        println!("  ... and {} more diffs", failures.len() - 200);
    }
    failures.len()
}

fn run_micro_cards(oracle: &mut TsOracle, scope: &str) -> usize {
    let card_ids: Vec<OfficialId> = if scope == "meta" {
        meta_card_ids()
    } else {
        CORE_REGISTRY
            .cards
            .iter()
            .map(|c| c.official_id)
            .filter(|&id| retaim_core::generated_share_ids::official_to_share_id(id).is_some())
            .collect()
    };

    let filler = vec![332004u32; 30];
    let mut total_cards = 0usize;
    let mut exact_cards = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for &card_id in &card_ids {
        let Some(cidx) = CORE_REGISTRY.find_card_idx(card_id) else {
            continue;
        };
        let cdef = &CORE_REGISTRY.cards[cidx as usize];

        // Choose a 3-distinct-character team that matches weapon/talent requirements when applicable
        let p0_chars = if cdef.talent_char_id != 0
            && CORE_REGISTRY
                .find_character_idx(cdef.talent_char_id)
                .is_some()
        {
            let fillers = [1301u32, 1202, 1303, 1401];
            let mut others = fillers.into_iter().filter(|&id| id != cdef.talent_char_id);
            [
                cdef.talent_char_id,
                others.next().unwrap(),
                others.next().unwrap(),
            ]
        } else {
            match cdef.weapon_tag {
                1 => [1202, 1301, 1401],  // sword (Xingqiu)
                2 => [1301, 1202, 1401],  // claymore (Diluc)
                4 => [1603, 1301, 1202],  // pole (Zhongli)
                8 => [1401, 1301, 1202],  // bow (Fischl)
                16 => [1203, 1301, 1202], // catalyst (Mona)
                _ => [1301, 1202, 1303],  // Diluc, Xingqiu, Bennett
            }
        };
        let p1_chars = [1401, 1403, 1203];
        let mut p0_cards = vec![card_id];
        p0_cards.extend(std::iter::repeat_n(332004u32, 29));

        let ts_start = oracle.call(&StartReq {
            cmd: "start",
            p0_chars: &p0_chars,
            p0_cards: &p0_cards,
            p1_chars: &p1_chars,
            p1_cards: &filler,
            always_omni: true,
            seed: 42,
            p0_energy: Some([1, 1, 1]),
            p1_energy: None,
            p1_aura: None,
            p0_hp: Some([Some(6), Some(7), Some(8)]), // injured so healing/food cards work cleanly
            p1_hp: None,
        });
        if !ts_start.ok {
            failures.push(format!(
                "CARD {card_id} ({}): TS start err {:?}",
                cdef.name, ts_start.error
            ));
            continue;
        }
        let mut rs = init_rust_synced(
            &p0_chars, &p0_cards, &p1_chars, &filler, true, 42, &ts_start,
        );
        // Find hand index of card_id in TS hand (legend cards get moved to index 0)
        let Some(hand_idx) = ts_start.players[0].hands.iter().position(|&h| h == card_id) else {
            continue;
        };
        total_cards += 1;
        let hand_idx = hand_idx as u8;

        let ts_set = ts_legal_set(&ts_start);
        let rs_set = rs_legal_set(&rs);

        let ts_play_targets: Vec<u8> = (0..=3)
            .filter(|&t| {
                ts_set.contains(&CanonAction::PlayCard {
                    hand_idx,
                    target_slot: t,
                })
            })
            .collect();
        let rs_play_targets: Vec<u8> = (0..=3)
            .filter(|&t| {
                rs_set.contains(&CanonAction::PlayCard {
                    hand_idx,
                    target_slot: t,
                })
            })
            .collect();

        if ts_play_targets != rs_play_targets {
            failures.push(format!(
                "CARD {card_id} ({}): target legality mismatch rs={rs_play_targets:?} ts={ts_play_targets:?}",
                cdef.name
            ));
            continue;
        }
        if ts_play_targets.is_empty() {
            exact_cards += 1;
            continue;
        }
        let act = CanonAction::PlayCard {
            hand_idx,
            target_slot: ts_play_targets[0],
        };
        let ts_after = oracle.call(&StepReq {
            cmd: "step",
            action: act.to_wire(),
        });
        step(CORE_REGISTRY, &mut rs, act.to_rust());
        advance_rust_rerolls(&mut rs);

        let diffs = compare_states(&rs, &ts_after);
        if diffs.is_empty() {
            exact_cards += 1;
        } else {
            failures.push(format!(
                "CARD {card_id} ({}): {}",
                cdef.name,
                diffs.join(" | ")
            ));
        }
    }

    println!(
        "=== MICRO-CARDS ({scope}) ===\nExact cards: {exact_cards}/{total_cards} ({:.1}%)",
        100.0 * exact_cards as f64 / total_cards.max(1) as f64
    );
    for f in failures.iter().take(200) {
        println!("  DIFF: {f}");
    }
    if failures.len() > 200 {
        println!("  ... and {} more diffs", failures.len() - 200);
    }
    failures.len()
}

fn pick_biased_action(actions: &[CanonAction], rng: &mut MinStdRng) -> CanonAction {
    let mut weights: Vec<u32> = Vec::with_capacity(actions.len());
    let mut sum = 0u32;
    for a in actions {
        let w = match a {
            CanonAction::ChooseActive(_) => 10,
            CanonAction::PlayCard { .. } => 35,
            CanonAction::UseSkill(0) => 8,
            CanonAction::UseSkill(_) => 40,
            CanonAction::SwitchActive(_) => 15,
            CanonAction::ElementalTuning(_) => 6,
            CanonAction::DeclareEnd => 3,
        };
        weights.push(w);
        sum += w;
    }
    let mut pick = (rng.next_u32() % sum.max(1)) as i64;
    for (i, &w) in weights.iter().enumerate() {
        pick -= w as i64;
        if pick < 0 {
            return actions[i];
        }
    }
    actions[0]
}

fn run_lockstep_fuzz(
    oracle: &mut TsOracle,
    mode: &str,
    games: usize,
    seed: u32,
    max_steps: usize,
    always_omni: bool,
    custom_pool: Option<&DeckPool>,
) -> usize {
    let mut rng = MinStdRng::new(seed.max(1));
    let all_chars: Vec<OfficialId> = CORE_REGISTRY
        .characters
        .iter()
        .map(|c| c.official_id)
        .collect();
    let meta_cards = meta_card_ids();

    let mut total_steps = 0usize;
    let mut exact_steps = 0usize;
    let mut legal_mismatches = 0usize;
    let mut state_mismatches = 0usize;
    let mut clean_games = 0usize;
    let mut leaderboard: BTreeMap<String, usize> = BTreeMap::new();
    let mut sample_repros: Vec<String> = Vec::new();

    for g in 0..games {
        let (p0_chars, p0_cards, p1_chars, p1_cards) = if let Some(pool) = custom_pool {
            let d0 = pool.sample(&mut rng);
            let d1 = pool.sample(&mut rng);
            (
                d0.characters,
                d0.cards.to_vec(),
                d1.characters,
                d1.cards.to_vec(),
            )
        } else if mode == "meta" {
            let d0 = &META_DECKS[(rng.next_u32() as usize) % META_DECKS.len()];
            let d1 = &META_DECKS[(rng.next_u32() as usize) % META_DECKS.len()];
            (
                d0.characters,
                d0.cards.to_vec(),
                d1.characters,
                d1.cards.to_vec(),
            )
        } else {
            let pick3 = |r: &mut MinStdRng| -> [OfficialId; 3] {
                let mut out = [0u32; 3];
                let mut used = BTreeSet::new();
                for slot in &mut out {
                    loop {
                        let c = all_chars[(r.next_u32() as usize) % all_chars.len()];
                        if used.insert(c) {
                            *slot = c;
                            break;
                        }
                    }
                }
                out
            };
            let c0 = pick3(&mut rng);
            let c1 = pick3(&mut rng);
            let mut k0 = Vec::with_capacity(30);
            let mut k1 = Vec::with_capacity(30);
            for _ in 0..30 {
                k0.push(meta_cards[(rng.next_u32() as usize) % meta_cards.len()]);
                k1.push(meta_cards[(rng.next_u32() as usize) % meta_cards.len()]);
            }
            (c0, k0, c1, k1)
        };

        let game_seed = seed.wrapping_add((g as u32 + 1).wrapping_mul(7919));
        let mut ts_snap = oracle.call(&StartReq {
            cmd: "start",
            p0_chars: &p0_chars,
            p0_cards: &p0_cards,
            p1_chars: &p1_chars,
            p1_cards: &p1_cards,
            always_omni,
            seed: game_seed,
            p0_energy: None,
            p1_energy: None,
            p1_aura: None,
            p0_hp: None,
            p1_hp: None,
        });
        if !ts_snap.ok {
            state_mismatches += 1;
            if sample_repros.len() < 15 {
                sample_repros.push(format!("Game #{g} START ORACLE ERROR: {:?}", ts_snap.error));
            }
            continue;
        }
        let mut rs = init_rust_synced(
            &p0_chars,
            &p0_cards,
            &p1_chars,
            &p1_cards,
            always_omni,
            game_seed,
            &ts_snap,
        );

        let mut game_clean = true;
        let mut trace: Vec<String> = Vec::new();

        for step_idx in 0..max_steps {
            if ts_snap.waiting == "game_over" || rs.is_terminal() {
                break;
            }
            total_steps += 1;

            let ts_set = ts_legal_set(&ts_snap);
            let rs_set = rs_legal_set(&rs);

            if ts_set != rs_set {
                legal_mismatches += 1;
                game_clean = false;
                let only_rs: Vec<_> = rs_set.difference(&ts_set).collect();
                let only_ts: Vec<_> = ts_set.difference(&rs_set).collect();
                let actor = ts_snap.actor.unwrap_or(0) as usize;
                let key = describe_legal_diff(&only_rs, &only_ts, &ts_snap.players[actor]);
                *leaderboard.entry(key.clone()).or_insert(0) += 1;
                if sample_repros.len() < 15 {
                    let rs_hc: Vec<u8> = rs.players[actor]
                        .hands
                        .iter()
                        .map(|h| h.conductive)
                        .collect();
                    sample_repros.push(format!(
                        "Game #{g} step {step_idx} ({p0_chars:?} vs {p1_chars:?}) LEGAL DIFF [{key}]: only_rs={only_rs:?} only_ts={only_ts:?} rs_hc={rs_hc:?} ts_cond={:?} ts_nt={:?} rs_dice={:?} ts_dice={:?} trace={trace:?}",
                        ts_snap.players[actor].hand_conductive,
                        ts_snap.players[actor].hand_no_tuning,
                        rs.players[actor].dice,
                        ts_snap.players[actor].dice
                    ));
                }
                break;
            }

            let common: Vec<CanonAction> = ts_set.into_iter().collect();
            if common.is_empty() {
                break;
            }
            let act = pick_biased_action(&common, &mut rng);
            let actor = ts_snap.actor.unwrap_or(0) as usize;
            let action_label = describe_action(&act, &ts_snap.players[actor]);
            trace.push(format!("p{actor}:{action_label}"));

            let prev_round = ts_snap.round;
            let pre_rs_dice = rs.players[actor].dice.total();
            let pre_ts_dice = ts_snap.players[actor].dice.len();
            let next_ts = oracle.call(&StepReq {
                cmd: "step",
                action: act.to_wire(),
            });
            step(CORE_REGISTRY, &mut rs, act.to_rust());
            advance_rust_rerolls(&mut rs);

            if !next_ts.ok {
                state_mismatches += 1;
                game_clean = false;
                if sample_repros.len() < 15 {
                    sample_repros.push(format!(
                        "Game #{g} step {step_idx} TS ORACLE ERROR after p{actor}:{action_label}: {:?} trace={trace:?}",
                        next_ts.error
                    ));
                }
                break;
            }

            let diffs = compare_states(&rs, &next_ts);
            if !diffs.is_empty() {
                if std::env::var("RETAIM_DEBUG_STATE").is_ok() {
                    eprintln!(
                        "=== DEBUG Game #{g} step {step_idx} PRE ===\n  RS p0={:?}\n  RS p1={:?}\n  TS_PRE={:?}",
                        rs.players[0].characters, rs.players[1].characters, ts_snap.players
                    );
                    eprintln!(
                        "=== DEBUG Game #{g} step {step_idx} POST ===\n  TS_POST={:?}",
                        next_ts.players
                    );
                }
                state_mismatches += 1;
                game_clean = false;
                let key = format!(
                    "state@{} -> {}",
                    action_label,
                    diffs[0].split(':').next().unwrap_or("diff")
                );
                *leaderboard.entry(key).or_insert(0) += 1;
                if std::env::var_os("RETAIM_DIFF_DEBUG").is_some() {
                    let rs_cs0: Vec<(u32, u8, i8)> = rs.players[0]
                        .combat_statuses
                        .iter()
                        .map(|s| {
                            (
                                CORE_REGISTRY.statuses[s.def_idx as usize].official_id,
                                s.usage,
                                s.counter,
                            )
                        })
                        .collect();
                    let rs_cs1: Vec<(u32, u8, i8)> = rs.players[1]
                        .combat_statuses
                        .iter()
                        .map(|s| {
                            (
                                CORE_REGISTRY.statuses[s.def_idx as usize].official_id,
                                s.usage,
                                s.counter,
                            )
                        })
                        .collect();
                    let rs_h0: Vec<(u32, i8)> = rs.players[0]
                        .hands
                        .iter()
                        .map(|h| {
                            (
                                CORE_REGISTRY.cards[h.def_idx as usize].official_id,
                                h.cost_delta,
                            )
                        })
                        .collect();
                    eprintln!(
                        "DEBUG Game #{g} step {step_idx}:\n  pre_ts.p0.hands={:?} pre_ts.p1.hp={:?}\n  post_ts.p0.hands={:?} post_ts.p1.hp={:?}\n  rs.p0.chars={:?} rs.p0.hands={rs_h0:?}\n  rs.p0.cs={rs_cs0:?} rs.p1.cs={rs_cs1:?}\n  ts.p0.cs={:?} ts.p1.cs={:?}",
                        ts_snap.players[0].hands,
                        ts_snap.players[1]
                            .characters
                            .iter()
                            .map(|c| (c.id, c.hp, c.aura))
                            .collect::<Vec<_>>(),
                        next_ts.players[0].hands,
                        next_ts.players[1]
                            .characters
                            .iter()
                            .map(|c| (c.id, c.hp, c.aura))
                            .collect::<Vec<_>>(),
                        rs.players[0]
                            .characters
                            .iter()
                            .map(|c| (
                                CORE_REGISTRY.characters[c.def_idx as usize].official_id,
                                c.hp,
                                c.max_hp
                            ))
                            .collect::<Vec<_>>(),
                        next_ts.players[0].combat_statuses,
                        next_ts.players[1].combat_statuses,
                    );
                }
                if sample_repros.len() < 15 {
                    sample_repros.push(format!(
                        "Game #{g} step {step_idx} ({p0_chars:?} vs {p1_chars:?}) STATE DIFF after p{actor}:{action_label} (pre_dice rs={pre_rs_dice} ts={pre_ts_dice}): {} | trace={trace:?}",
                        diffs.join(" | ")
                    ));
                }
                break;
            }

            // On round transition or card draw, keep hand/dice exact card IDs synced for subsequent turns
            if next_ts.round != prev_round || next_ts.had_subprompt {
                sync_stochastic_from_ts(&mut rs, &next_ts);
            } else {
                sync_intraround_stochastic(&mut rs, &next_ts);
            }

            exact_steps += 1;
            ts_snap = next_ts;
        }
        if game_clean {
            clean_games += 1;
        }
    }

    println!(
        "=== LOCKSTEP FUZZ ({mode}, always_omni={always_omni}) ===\nClean games: {clean_games}/{games} ({:.1}%)\nExact steps: {exact_steps}/{total_steps} ({:.1}%)\nLegal mismatches: {legal_mismatches} | State mismatches: {state_mismatches}",
        100.0 * clean_games as f64 / games.max(1) as f64,
        100.0 * exact_steps as f64 / total_steps.max(1) as f64,
    );

    if !leaderboard.is_empty() {
        let mut ranked: Vec<_> = leaderboard.into_iter().collect();
        ranked.sort_by_key(|b| std::cmp::Reverse(b.1));
        println!("\n--- Divergence Leaderboard (Top 20) ---");
        for (k, count) in ranked.iter().take(20) {
            println!("  {count:4}x  {k}");
        }
        println!("\n--- Sample Minimal Reproducers ---");
        for r in &sample_repros {
            println!("  {r}");
        }
    }

    legal_mismatches + state_mismatches
}

fn describe_action(act: &CanonAction, p: &TsPlayer) -> String {
    match *act {
        CanonAction::ChooseActive(s) => format!("choose({s})"),
        CanonAction::SwitchActive(s) => format!("switch({s})"),
        CanonAction::DeclareEnd => "declareEnd".into(),
        CanonAction::ElementalTuning(h) => {
            let cid = p.hands.get(h as usize).copied().unwrap_or(0);
            format!("tune(card={cid})")
        }
        CanonAction::UseSkill(s) => {
            let ch = p.characters[p.active_idx as usize].id;
            format!("skill(char={ch},slot={s})")
        }
        CanonAction::PlayCard {
            hand_idx,
            target_slot,
        } => {
            let cid = p.hands.get(hand_idx as usize).copied().unwrap_or(0);
            format!("card({cid},t={target_slot})")
        }
    }
}

fn describe_legal_diff(only_rs: &[&CanonAction], only_ts: &[&CanonAction], p: &TsPlayer) -> String {
    if let Some(a) = only_rs.first() {
        return format!("legal:only_rs:{}", describe_action(a, p));
    }
    if let Some(a) = only_ts.first() {
        return format!("legal:only_ts:{}", describe_action(a, p));
    }
    "legal:unknown".into()
}

/// Certify all 149 playable characters in multi-round lockstep matches (25 squads vs 25 squads = 149 chars covered).
fn run_certify_chars(
    oracle: &mut TsOracle,
    rounds_per_squad: usize,
    seed: u32,
    max_steps: usize,
    always_omni: bool,
) -> usize {
    const STAPLE_DECK: [OfficialId; 30] = [
        332001, 332001, 332002, 332002, 332004, 332004, 332006, 332006, 332008, 332008, 332009,
        332009, 322001, 322001, 322002, 322002, 322007, 322007, 322008, 322008, 321001, 321001,
        321004, 321004, 321006, 321006, 333002, 333002, 333003, 333003,
    ];
    let n_chars = VERIFIED_CHAR_IDS.len();
    let mut squads: Vec<[OfficialId; 3]> = Vec::new();
    let mut idx = 0usize;
    while idx < n_chars {
        let c0 = VERIFIED_CHAR_IDS[idx % n_chars];
        let c1 = VERIFIED_CHAR_IDS[(idx + 1) % n_chars];
        let c2 = VERIFIED_CHAR_IDS[(idx + 2) % n_chars];
        squads.push([c0, c1, c2]);
        idx += 3;
    }
    if squads.len() % 2 == 1 {
        squads.push([
            VERIFIED_CHAR_IDS[0],
            VERIFIED_CHAR_IDS[1],
            VERIFIED_CHAR_IDS[2],
        ]);
    }

    let mut rng = MinStdRng::new(seed.max(1));
    let mut total_games = 0usize;
    let mut clean_games = 0usize;
    let mut total_steps = 0usize;
    let mut legal_mismatches = 0usize;
    let mut state_mismatches = 0usize;
    let mut char_stats: BTreeMap<OfficialId, (usize, usize)> = BTreeMap::new(); // (clean_games, total_games)
    let mut leaderboard: BTreeMap<String, usize> = BTreeMap::new();
    let mut sample_repros: Vec<String> = Vec::new();

    for rep in 0..rounds_per_squad.max(1) {
        for pair in squads.as_chunks::<2>().0 {
            let p0_chars = pair[0];
            let p1_chars = pair[1];
            let game_seed = seed
                .wrapping_add((total_games as u32) * 1009)
                .wrapping_add((rep as u32) * 7919)
                .max(1);
            total_games += 1;

            let mut ts_snap = oracle.call(&StartReq {
                cmd: "start",
                p0_chars: &p0_chars,
                p0_cards: &STAPLE_DECK,
                p1_chars: &p1_chars,
                p1_cards: &STAPLE_DECK,
                always_omni,
                seed: game_seed,
                p0_energy: None,
                p1_energy: None,
                p1_aura: None,
                p0_hp: None,
                p1_hp: None,
            });
            if !ts_snap.ok {
                state_mismatches += 1;
                if sample_repros.len() < 12 {
                    sample_repros.push(format!(
                        "Certify #{total_games} START ORACLE ERROR: {:?}",
                        ts_snap.error
                    ));
                }
                continue;
            }
            let mut rs = init_rust_synced(
                &p0_chars,
                &STAPLE_DECK,
                &p1_chars,
                &STAPLE_DECK,
                always_omni,
                game_seed,
                &ts_snap,
            );
            let mut game_clean = true;
            let mut trace: Vec<String> = Vec::new();

            for step_idx in 0..max_steps {
                if ts_snap.waiting == "game_over" || rs.is_terminal() {
                    break;
                }
                total_steps += 1;
                let ts_set = ts_legal_set(&ts_snap);
                let rs_set = rs_legal_set(&rs);
                if ts_set != rs_set {
                    legal_mismatches += 1;
                    game_clean = false;
                    let only_rs: Vec<_> = rs_set.difference(&ts_set).collect();
                    let only_ts: Vec<_> = ts_set.difference(&rs_set).collect();
                    let actor = ts_snap.actor.unwrap_or(0) as usize;
                    let key = describe_legal_diff(&only_rs, &only_ts, &ts_snap.players[actor]);
                    *leaderboard.entry(key.clone()).or_insert(0) += 1;
                    if sample_repros.len() < 12 {
                        sample_repros.push(format!(
                            "Certify #{total_games} step {step_idx} ({p0_chars:?} vs {p1_chars:?}) LEGAL [{key}] trace={trace:?}"
                        ));
                    }
                    break;
                }
                let common: Vec<CanonAction> = ts_set.into_iter().collect();
                if common.is_empty() {
                    break;
                }
                let act = pick_biased_action(&common, &mut rng);
                let actor = ts_snap.actor.unwrap_or(0) as usize;
                let action_label = describe_action(&act, &ts_snap.players[actor]);
                trace.push(format!("p{actor}:{action_label}"));
                let prev_round = ts_snap.round;
                let next_ts = oracle.call(&StepReq {
                    cmd: "step",
                    action: act.to_wire(),
                });
                step(CORE_REGISTRY, &mut rs, act.to_rust());
                advance_rust_rerolls(&mut rs);
                if !next_ts.ok {
                    state_mismatches += 1;
                    game_clean = false;
                    if sample_repros.len() < 15 {
                        sample_repros.push(format!(
                            "Game #{total_games} step {step_idx} TS ORACLE ERROR after p{actor}:{action_label}: {:?} trace={trace:?}",
                            next_ts.error
                        ));
                    }
                    break;
                }
                let diffs = compare_states(&rs, &next_ts);
                if !diffs.is_empty() {
                    state_mismatches += 1;
                    game_clean = false;
                    let key = format!(
                        "state@{} -> {}",
                        action_label,
                        diffs[0].split(':').next().unwrap_or("diff")
                    );
                    *leaderboard.entry(key).or_insert(0) += 1;
                    if sample_repros.len() < 12 {
                        sample_repros.push(format!(
                            "Certify #{total_games} step {step_idx} ({p0_chars:?} vs {p1_chars:?}) STATE after p{actor}:{action_label}: {} | trace={trace:?}",
                            diffs.join(" | ")
                        ));
                    }
                    break;
                }
                if next_ts.round != prev_round || next_ts.had_subprompt {
                    sync_stochastic_from_ts(&mut rs, &next_ts);
                } else {
                    sync_intraround_stochastic(&mut rs, &next_ts);
                }
                ts_snap = next_ts;
            }
            if game_clean {
                clean_games += 1;
            }
            for &cid in p0_chars.iter().chain(p1_chars.iter()) {
                let e = char_stats.entry(cid).or_insert((0, 0));
                e.1 += 1;
                if game_clean {
                    e.0 += 1;
                }
            }
        }
    }

    let exact_steps = total_steps.saturating_sub(legal_mismatches + state_mismatches);
    let clean_chars = char_stats
        .values()
        .filter(|&&(c, t)| c == t && t > 0)
        .count();
    println!(
        "=== CERTIFY-CHARS ({n_chars} playable chars, {total_games} games, always_omni={always_omni}) ==="
    );
    println!(
        "Clean games: {clean_games}/{total_games} ({:.1}%) | 100%-clean chars: {clean_chars}/{n_chars}",
        100.0 * (clean_games as f64) / (total_games.max(1) as f64)
    );
    println!(
        "Exact steps: {exact_steps}/{total_steps} ({:.1}%) | Legal mismatches: {legal_mismatches} ({:.2}%) | State mismatches: {state_mismatches}",
        100.0 * (exact_steps as f64) / (total_steps.max(1) as f64),
        100.0 * (legal_mismatches as f64) / (total_steps.max(1) as f64),
    );
    if !leaderboard.is_empty() {
        let mut ranked: Vec<(String, usize)> = leaderboard.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        println!("\n--- Top Multi-Turn Divergences Across All 149 Characters ---");
        for (k, v) in ranked.iter().take(15) {
            println!("  {:4}x  {k}", v);
        }
        println!("\n--- Sample Minimal Reproducers ---");
        for r in &sample_repros {
            println!("  {r}");
        }
    }
    legal_mismatches + state_mismatches
}

fn pick_card_stress_action(
    actions: &[CanonAction],
    hands: &[OfficialId],
    rng: &mut MinStdRng,
) -> CanonAction {
    let mut target_cards = Vec::new();
    let mut staple_cards = Vec::new();
    let mut skills = Vec::new();
    let mut switches = Vec::new();
    let mut tunes = Vec::new();
    let mut other = Vec::new();
    for &a in actions {
        match a {
            CanonAction::PlayCard { hand_idx, .. } => {
                let cid = hands.get(hand_idx as usize).copied().unwrap_or(0);
                if matches!(cid, 332004 | 332001) {
                    staple_cards.push(a);
                } else {
                    target_cards.push(a);
                }
            }
            CanonAction::UseSkill(_) => skills.push(a),
            CanonAction::SwitchActive(_) => switches.push(a),
            CanonAction::ElementalTuning(_) => tunes.push(a),
            _ => other.push(a),
        }
    }
    if !target_cards.is_empty() && rng.next_bound(100) < 75 {
        return target_cards[rng.next_bound(target_cards.len())];
    }
    if !staple_cards.is_empty() && rng.next_bound(100) < 55 {
        return staple_cards[rng.next_bound(staple_cards.len())];
    }
    if !skills.is_empty() && rng.next_bound(100) < 65 {
        return skills[rng.next_bound(skills.len())];
    }
    if !switches.is_empty() && rng.next_bound(100) < 40 {
        return switches[rng.next_bound(switches.len())];
    }
    if !tunes.is_empty() && rng.next_bound(100) < 30 {
        return tunes[rng.next_bound(tunes.len())];
    }
    actions[rng.next_bound(actions.len())]
}

type CardCertDeck = ([OfficialId; 3], Vec<OfficialId>);

fn build_certify_card_decks() -> (Vec<CardCertDeck>, usize) {
    let all_playable: Vec<OfficialId> = CORE_REGISTRY
        .cards
        .iter()
        .map(|c| c.official_id)
        .filter(|&id| retaim_core::generated_share_ids::official_to_share_id(id).is_some())
        .collect();
    let total_unique = all_playable.len();

    let mut talents: Vec<(OfficialId, OfficialId)> = Vec::new();
    let mut weapons: Vec<(OfficialId, u32)> = Vec::new();
    let mut legends: Vec<OfficialId> = Vec::new();
    let mut elem_res: BTreeMap<u32, Vec<OfficialId>> = BTreeMap::new();
    let mut general: Vec<OfficialId> = Vec::new();

    for &cid in &all_playable {
        let Some(cidx) = CORE_REGISTRY.find_card_idx(cid) else {
            continue;
        };
        let cdef = &CORE_REGISTRY.cards[cidx as usize];
        if cdef.talent_char_id != 0
            && CORE_REGISTRY
                .find_character_idx(cdef.talent_char_id)
                .is_some()
        {
            talents.push((cid, cdef.talent_char_id));
        } else if cdef.is_legend {
            legends.push(cid);
        } else if cdef.weapon_tag != 0 {
            weapons.push((cid, cdef.weapon_tag));
        } else if (331101..=331702).contains(&cid) {
            elem_res.entry((cid - 331000) / 100).or_default().push(cid);
        } else {
            general.push(cid);
        }
    }

    let mut decks: Vec<([OfficialId; 3], Vec<OfficialId>)> = Vec::new();

    // 1. Talent-backed decks: group 3 distinct talent owner chars per deck so every talent is legal & playable
    let mut t_idx = 0usize;
    while t_idx < talents.len() {
        let mut chars: Vec<OfficialId> = Vec::new();
        let mut cards: Vec<OfficialId> = Vec::new();
        while t_idx < talents.len() && chars.len() < 3 {
            let (tid, owner) = talents[t_idx];
            if !chars.contains(&owner) {
                chars.push(owner);
                cards.push(tid);
                cards.push(tid);
                t_idx += 1;
            } else {
                break;
            }
        }
        // Handle duplicate-owner talents (e.g., char with 2 talent cards)
        if chars.is_empty() && t_idx < talents.len() {
            let (tid, owner) = talents[t_idx];
            chars.push(owner);
            cards.push(tid);
            cards.push(tid);
            t_idx += 1;
        }
        for fallback in [1301u32, 1202, 1401, 1603, 1203] {
            if chars.len() >= 3 {
                break;
            }
            if !chars.contains(&fallback) {
                chars.push(fallback);
            }
        }
        decks.push(([chars[0], chars[1], chars[2]], cards));
    }

    // 2. Elemental resonance decks (2 matching element chars each)
    let elem_squads: [(u32, [OfficialId; 3]); 7] = [
        (1, [1101, 1104, 1202]), // Cryo
        (2, [1202, 1203, 1301]), // Hydro
        (3, [1301, 1303, 1202]), // Pyro
        (4, [1401, 1403, 1203]), // Electro
        (5, [1501, 1503, 1303]), // Anemo
        (6, [1602, 1603, 1303]), // Geo
        (7, [1701, 1703, 1401]), // Dendro
    ];
    for (elem_code, squad) in elem_squads {
        if let Some(rcards) = elem_res.remove(&elem_code) {
            let mut cards = Vec::new();
            for rc in rcards {
                cards.push(rc);
                cards.push(rc);
            }
            decks.push((squad, cards));
        }
    }

    // 3. Distribute weapons into decks whose squad contains a matching weapon_tag character
    let mut leftover_weapons: Vec<(OfficialId, u32)> = Vec::new();
    for (wid, wtag) in weapons {
        let mut placed = false;
        for (squad, cards) in &mut decks {
            if cards.len() + 2 <= 24 {
                let has_tag = squad.iter().any(|&cid| {
                    CORE_REGISTRY
                        .find_character_idx(cid)
                        .is_some_and(|ci| (CORE_REGISTRY.characters[ci as usize].tags & wtag) != 0)
                });
                if has_tag {
                    cards.push(wid);
                    cards.push(wid);
                    placed = true;
                    break;
                }
            }
        }
        if !placed {
            leftover_weapons.push((wid, wtag));
        }
    }
    if !leftover_weapons.is_empty() {
        let weapon_squads: [(u32, [OfficialId; 3]); 5] = [
            (1, [1202, 1303, 1505]),  // sword
            (2, [1301, 1602, 1405]),  // claymore
            (4, [1603, 1302, 1407]),  // pole
            (8, [1401, 1101, 1503]),  // bow
            (16, [1203, 1409, 1703]), // catalyst
        ];
        for (wtag, squad) in weapon_squads {
            let matching: Vec<OfficialId> = leftover_weapons
                .iter()
                .filter(|&&(_, t)| t == wtag)
                .map(|&(id, _)| id)
                .collect();
            for chunk in matching.chunks(10) {
                let mut cards = Vec::new();
                for &wid in chunk {
                    cards.push(wid);
                    cards.push(wid);
                }
                decks.push((squad, cards));
            }
        }
    }

    // 4. Place at most 1 Arcane Legend card per deck (1 copy -> top of pile in official rules)
    let mut l_idx = 0usize;
    for (_, cards) in &mut decks {
        if l_idx < legends.len() && cards.len() < 26 {
            cards.push(legends[l_idx]);
            l_idx += 1;
        }
    }
    while l_idx < legends.len() {
        decks.push(([1301, 1202, 1401], vec![legends[l_idx]]));
        l_idx += 1;
    }

    // 5. Distribute all general cards (supports, artifacts, events, foods) 2 copies each across decks
    let mut g_idx = 0usize;
    for (_, cards) in &mut decks {
        while g_idx < general.len() && cards.len() + 2 <= 26 {
            cards.push(general[g_idx]);
            cards.push(general[g_idx]);
            g_idx += 1;
        }
    }
    while g_idx < general.len() {
        let mut cards = Vec::new();
        while g_idx < general.len() && cards.len() + 2 <= 26 {
            cards.push(general[g_idx]);
            cards.push(general[g_idx]);
            g_idx += 1;
        }
        decks.push(([1202, 1301, 1401], cards));
    }

    // 6. Pad every deck to exactly 30 cards with draw/ramp staples (`332004`, `332001`)
    for (_, cards) in &mut decks {
        let mut toggle = false;
        while cards.len() < 30 {
            cards.push(if toggle { 332001 } else { 332004 });
            toggle = !toggle;
        }
        cards.truncate(30);
    }
    if decks.len() % 2 == 1 {
        decks.push(decks[0].clone());
    }

    (decks, total_unique)
}

fn run_certify_cards(
    oracle: &mut TsOracle,
    rounds: usize,
    seed: u32,
    max_steps: usize,
    always_omni: bool,
) -> usize {
    let (decks, total_unique) = build_certify_card_decks();
    let mut covered_cards: BTreeSet<OfficialId> = BTreeSet::new();
    for (_, cards) in &decks {
        for &cid in cards {
            if retaim_core::generated_share_ids::official_to_share_id(cid).is_some() {
                covered_cards.insert(cid);
            }
        }
    }

    let mut rng = MinStdRng::new(seed.wrapping_mul(31337).max(1));
    let mut total_games = 0usize;
    let mut clean_games = 0usize;
    let mut total_steps = 0usize;
    let mut exact_steps = 0usize;
    let mut legal_mismatches = 0usize;
    let mut state_mismatches = 0usize;
    let mut played_cards: BTreeSet<OfficialId> = BTreeSet::new();
    let mut leaderboard: BTreeMap<String, usize> = BTreeMap::new();
    let mut sample_repros: Vec<String> = Vec::new();

    for rep in 0..rounds.max(1) {
        for pair in decks.as_chunks::<2>().0 {
            let (p0_chars, p0_cards) = &pair[0];
            let (p1_chars, p1_cards) = &pair[1];
            let game_seed = seed
                .wrapping_add((total_games as u32) * 1013)
                .wrapping_add((rep as u32) * 7927)
                .max(1);
            total_games += 1;

            let mut ts_snap = oracle.call(&StartReq {
                cmd: "start",
                p0_chars,
                p0_cards,
                p1_chars,
                p1_cards,
                always_omni,
                seed: game_seed,
                p0_energy: None,
                p1_energy: None,
                p1_aura: None,
                p0_hp: None,
                p1_hp: None,
            });
            if !ts_snap.ok {
                state_mismatches += 1;
                if sample_repros.len() < 15 {
                    sample_repros.push(format!(
                        "CardCert #{total_games} TS start error: {:?}",
                        ts_snap.error
                    ));
                }
                continue;
            }
            let mut rs = init_rust_synced(
                p0_chars,
                p0_cards,
                p1_chars,
                p1_cards,
                always_omni,
                game_seed,
                &ts_snap,
            );
            let mut game_clean = true;
            let mut trace: Vec<String> = Vec::new();

            for step_idx in 0..max_steps {
                if ts_snap.waiting == "game_over" || rs.is_terminal() {
                    break;
                }
                total_steps += 1;
                let ts_set = ts_legal_set(&ts_snap);
                let rs_set = rs_legal_set(&rs);
                if ts_set != rs_set {
                    legal_mismatches += 1;
                    game_clean = false;
                    let only_rs: Vec<_> = rs_set.difference(&ts_set).collect();
                    let only_ts: Vec<_> = ts_set.difference(&rs_set).collect();
                    let actor = ts_snap.actor.unwrap_or(0) as usize;
                    let key = describe_legal_diff(&only_rs, &only_ts, &ts_snap.players[actor]);
                    *leaderboard.entry(key.clone()).or_insert(0) += 1;
                    if sample_repros.len() < 15 {
                        sample_repros.push(format!(
                            "CardCert #{total_games} step {step_idx} ({p0_chars:?} vs {p1_chars:?}) LEGAL [{key}] trace={trace:?}"
                        ));
                    }
                    break;
                }
                let common: Vec<CanonAction> = ts_set.into_iter().collect();
                if common.is_empty() {
                    break;
                }
                let actor = ts_snap.actor.unwrap_or(0) as usize;
                let act = pick_card_stress_action(&common, &ts_snap.players[actor].hands, &mut rng);
                if let CanonAction::PlayCard { hand_idx, .. } = act
                    && let Some(&cid) = ts_snap.players[actor].hands.get(hand_idx as usize)
                {
                    played_cards.insert(cid);
                }
                let action_label = describe_action(&act, &ts_snap.players[actor]);
                trace.push(format!("p{actor}:{action_label}"));
                let prev_round = ts_snap.round;
                let next_ts = oracle.call(&StepReq {
                    cmd: "step",
                    action: act.to_wire(),
                });
                step(CORE_REGISTRY, &mut rs, act.to_rust());
                advance_rust_rerolls(&mut rs);
                if !next_ts.ok {
                    state_mismatches += 1;
                    game_clean = false;
                    if sample_repros.len() < 15 {
                        sample_repros.push(format!(
                            "Game #{total_games} step {step_idx} TS ORACLE ERROR after p{actor}:{action_label}: {:?} trace={trace:?}",
                            next_ts.error
                        ));
                    }
                    break;
                }
                let diffs = compare_states(&rs, &next_ts);
                if !diffs.is_empty() {
                    state_mismatches += 1;
                    game_clean = false;
                    let key = format!(
                        "state@{} -> {}",
                        action_label,
                        diffs[0].split(':').next().unwrap_or("diff")
                    );
                    *leaderboard.entry(key).or_insert(0) += 1;
                    if sample_repros.len() < 15 {
                        sample_repros.push(format!(
                            "CardCert #{total_games} step {step_idx} ({p0_chars:?} vs {p1_chars:?}) STATE after p{actor}:{action_label}: {} | trace={trace:?}",
                            diffs.join(" | ")
                        ));
                    }
                    break;
                }
                exact_steps += 1;
                if next_ts.round != prev_round || next_ts.had_subprompt {
                    sync_stochastic_from_ts(&mut rs, &next_ts);
                } else {
                    sync_intraround_stochastic(&mut rs, &next_ts);
                }
                ts_snap = next_ts;
            }
            if game_clean {
                clean_games += 1;
            }
        }
    }

    println!(
        "=== CERTIFY-CARDS ({}/{} playable cards packed, {} played, {} games, always_omni={always_omni}) ===",
        covered_cards.len(),
        total_unique,
        played_cards.len(),
        total_games,
    );
    println!(
        "Clean games: {clean_games}/{total_games} ({:.1}%)",
        100.0 * (clean_games as f64) / (total_games.max(1) as f64),
    );
    println!(
        "Exact steps: {exact_steps}/{total_steps} ({:.1}%) | Legal mismatches: {legal_mismatches} ({:.2}%) | State mismatches: {state_mismatches}",
        100.0 * (exact_steps as f64) / (total_steps.max(1) as f64),
        100.0 * (legal_mismatches as f64) / (total_steps.max(1) as f64),
    );
    if !leaderboard.is_empty() {
        let mut ranked: Vec<(String, usize)> = leaderboard.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        println!("\n--- Top Multi-Turn Divergences Across All 492 Action Cards ---");
        for (k, v) in ranked.iter().take(20) {
            println!("  {:4}x  {k}", v);
        }
        println!("\n--- Sample Minimal Reproducers ---");
        for r in &sample_repros {
            println!("  {r}");
        }
    }
    legal_mismatches + state_mismatches
}

fn pick_adversarial_action(
    actions: &[CanonAction],
    scenario_idx: usize,
    rng: &mut MinStdRng,
) -> CanonAction {
    let mut skills = Vec::new();
    let mut cards = Vec::new();
    let mut switches = Vec::new();
    let mut tunes = Vec::new();
    for &a in actions {
        match a {
            CanonAction::UseSkill(_) => skills.push(a),
            CanonAction::PlayCard { .. } => cards.push(a),
            CanonAction::SwitchActive(_) => switches.push(a),
            CanonAction::ElementalTuning(_) => tunes.push(a),
            _ => {}
        }
    }
    match scenario_idx % 4 {
        // 0: Rapid switch / fast-switch pressure
        0 => {
            if !cards.is_empty() && rng.next_bound(100) < 45 {
                return cards[rng.next_bound(cards.len())];
            }
            if !switches.is_empty() && rng.next_bound(100) < 55 {
                return switches[rng.next_bound(switches.len())];
            }
            if !skills.is_empty() && rng.next_bound(100) < 70 {
                return skills[rng.next_bound(skills.len())];
            }
        }
        // 1: Skill & reaction storm
        1 => {
            if !skills.is_empty() && rng.next_bound(100) < 75 {
                return skills[rng.next_bound(skills.len())];
            }
            if !cards.is_empty() && rng.next_bound(100) < 60 {
                return cards[rng.next_bound(cards.len())];
            }
        }
        // 2: Card / support / hand overflow stress
        2 => {
            if !cards.is_empty() && rng.next_bound(100) < 75 {
                return cards[rng.next_bound(cards.len())];
            }
            if !skills.is_empty() && rng.next_bound(100) < 65 {
                return skills[rng.next_bound(skills.len())];
            }
        }
        // 3: Tuning + mixed stress
        _ => {
            if !tunes.is_empty() && rng.next_bound(100) < 35 {
                return tunes[rng.next_bound(tunes.len())];
            }
            if !skills.is_empty() && rng.next_bound(100) < 60 {
                return skills[rng.next_bound(skills.len())];
            }
            if !cards.is_empty() && rng.next_bound(100) < 50 {
                return cards[rng.next_bound(cards.len())];
            }
        }
    }
    actions[rng.next_bound(actions.len())]
}

fn run_adversarial(
    oracle: &mut TsOracle,
    rounds: usize,
    seed: u32,
    max_steps: usize,
    always_omni: bool,
) -> usize {
    struct AdvScenario {
        name: &'static str,
        p0_chars: [OfficialId; 3],
        p0_cards: [OfficialId; 30],
        p1_chars: [OfficialId; 3],
        p1_cards: [OfficialId; 30],
    }

    const SWITCH_DECK: [OfficialId; 30] = [
        332002, 332002, 332006, 332006, 322002, 322002, 321004, 321004, 332001, 332001, 332004,
        332004, 332008, 332008, 332009, 332009, 322001, 322001, 322008, 322008, 332005, 332005,
        332007, 332007, 333002, 333002, 333003, 333003, 321001, 321001,
    ];
    const REACTION_DECK: [OfficialId; 30] = [
        332004, 332004, 332001, 332001, 332002, 332002, 332006, 332006, 332008, 332008, 332009,
        332009, 321001, 321001, 321006, 321006, 322001, 322001, 322007, 322007, 322008, 322008,
        333001, 333001, 333002, 333002, 333003, 333003, 333004, 333004,
    ];
    const OVERFLOW_DECK: [OfficialId; 30] = [
        332004, 332004, 321014, 321014, 323004, 323004, 322001, 322001, 322008, 322008, 321001,
        321001, 321004, 321004, 321006, 321006, 332001, 332001, 332002, 332002, 332006, 332006,
        332008, 332008, 332009, 332009, 333002, 333002, 333003, 333003,
    ];
    const SUMMON_DECK: [OfficialId; 30] = [
        332012, 332012, 332013, 332013, 332014, 332014, 332004, 332004, 332001, 332001, 332002,
        332002, 332006, 332006, 332008, 332008, 332009, 332009, 322001, 322001, 322002, 322002,
        322008, 322008, 321001, 321001, 333002, 333002, 333003, 333003,
    ];
    const FOOD_HEAL_DECK: [OfficialId; 30] = [
        333001, 333001, 333002, 333002, 333003, 333003, 333004, 333004, 333005, 333005, 333006,
        333006, 333007, 333007, 333008, 333008, 332004, 332004, 332001, 332001, 332002, 332002,
        332006, 332006, 332008, 332008, 332009, 332009, 330001, 322001,
    ];
    const GEO_EQUIP_DECK: [OfficialId; 30] = [
        331601, 331601, 331602, 331602, 311303, 311303, 311403, 311403, 312010, 312010, 312029,
        312029, 332004, 332004, 332001, 332001, 332002, 332002, 332006, 332006, 332008, 332008,
        332009, 332009, 322001, 322001, 322008, 322008, 330002, 333003,
    ];

    const NAHIDA_SEED_DECK: [OfficialId; 30] = [
        217031, 217031, 332004, 332004, 332001, 332001, 332002, 332002, 332006, 332006, 332008,
        332008, 332009, 332009, 321001, 321001, 321006, 321006, 322001, 322001, 322007, 322007,
        322008, 322008, 333001, 333001, 333002, 333002, 333003, 333003,
    ];

    let scenarios = [
        AdvScenario {
            name: "fast-switch-chains",
            p0_chars: [1203, 1505, 1510], // Mona, Kazuha, Xianyun
            p0_cards: SWITCH_DECK,
            p1_chars: [1411, 1707, 1414], // Kuki, Kirara, Iansan
            p1_cards: SWITCH_DECK,
        },
        AdvScenario {
            name: "lunar-reaction-storm",
            p0_chars: [1217, 1417, 1418], // Columbina, Ineffa, Flins
            p0_cards: REACTION_DECK,
            p1_chars: [1711, 1712, 1614], // Lauma, Nefer, Linnea
            p1_cards: REACTION_DECK,
        },
        AdvScenario {
            name: "freeze-transform-immune-ko",
            p0_chars: [1115, 1116, 1114], // Escoffier, Skirk, Citlali
            p0_cards: REACTION_DECK,
            p1_chars: [2103, 2102, 2203], // CryoHypostasis, LaSignora, AbyssHerald
            p1_cards: REACTION_DECK,
        },
        AdvScenario {
            name: "summon-endphase-ko-chains",
            p0_chars: [1401, 2201, 1408], // Fischl, Rhodeia, Yae Miko
            p0_cards: SUMMON_DECK,
            p1_chars: [1503, 1211, 2206], // Venti, Furina, Hydro Tulpa
            p1_cards: SUMMON_DECK,
        },
        AdvScenario {
            name: "overflow-discard-bol-stress",
            p0_chars: [2204, 1314, 1213], // Narwhal, Arlecchino, Sigewinne
            p0_cards: OVERFLOW_DECK,
            p1_chars: [2305, 2405, 2503], // PrimalFire, ConsecratedScorpion, FlyingSerpent
            p1_cards: OVERFLOW_DECK,
        },
        AdvScenario {
            name: "prepared-shield-nextstatus",
            p0_chars: [1405, 1207, 2401], // Beidou, Candace, ElectroHypostasis
            p0_cards: SWITCH_DECK,
            p1_chars: [2604, 2605, 2601], // RockbreakerAx, ExpFieldGen, StonehideLawachurl
            p1_cards: SWITCH_DECK,
        },
        AdvScenario {
            name: "heal-food-corrosion-satiated",
            p0_chars: [1705, 1205, 1303], // Baizhu, Kokomi, Bennett
            p0_cards: FOOD_HEAL_DECK,
            p1_chars: [2603, 2104, 2704], // GoldenWolflord, FrostOperative, Yumkasaur
            p1_cards: FOOD_HEAL_DECK,
        },
        AdvScenario {
            name: "geo-construct-charged-equip",
            p0_chars: [1605, 1608, 1609], // Itto, Navia, Chiori
            p0_cards: GEO_EQUIP_DECK,
            p1_chars: [1602, 1606, 1603], // Noelle, Gorou, Zhongli
            p1_cards: GEO_EQUIP_DECK,
        },
        AdvScenario {
            name: "nahida-seed-of-skandha-chains",
            p0_chars: [1703, 1302, 1401], // Nahida, Xiangling, Fischl (Pyro+Electro+Talent 217031)
            p0_cards: NAHIDA_SEED_DECK,
            p1_chars: [1602, 1202, 1703], // Noelle (shield), Xingqiu (Hydro), Nahida
            p1_cards: NAHIDA_SEED_DECK,
        },
    ];

    let mut rng = MinStdRng::new(seed.wrapping_mul(54321).max(1));
    let mut total_games = 0usize;
    let mut clean_games = 0usize;
    let mut total_steps = 0usize;
    let mut exact_steps = 0usize;
    let mut legal_mismatches = 0usize;
    let mut state_mismatches = 0usize;
    let mut leaderboard: BTreeMap<String, usize> = BTreeMap::new();
    let mut sample_repros: Vec<String> = Vec::new();

    for rep in 0..rounds.max(1) {
        for (s_idx, sc) in scenarios.iter().enumerate() {
            let game_seed = seed
                .wrapping_add((total_games as u32) * 1021)
                .wrapping_add((rep as u32) * 7933)
                .max(1);
            total_games += 1;

            let mut ts_snap = oracle.call(&StartReq {
                cmd: "start",
                p0_chars: &sc.p0_chars,
                p0_cards: &sc.p0_cards,
                p1_chars: &sc.p1_chars,
                p1_cards: &sc.p1_cards,
                always_omni,
                seed: game_seed,
                p0_energy: None,
                p1_energy: None,
                p1_aura: None,
                p0_hp: None,
                p1_hp: None,
            });
            if !ts_snap.ok {
                state_mismatches += 1;
                continue;
            }
            let mut rs = init_rust_synced(
                &sc.p0_chars,
                &sc.p0_cards,
                &sc.p1_chars,
                &sc.p1_cards,
                always_omni,
                game_seed,
                &ts_snap,
            );
            let mut game_clean = true;
            let mut trace: Vec<String> = Vec::new();

            for step_idx in 0..max_steps {
                if ts_snap.waiting == "game_over" || rs.is_terminal() {
                    break;
                }
                total_steps += 1;
                let ts_set = ts_legal_set(&ts_snap);
                let rs_set = rs_legal_set(&rs);
                if ts_set != rs_set {
                    legal_mismatches += 1;
                    game_clean = false;
                    let only_rs: Vec<_> = rs_set.difference(&ts_set).collect();
                    let only_ts: Vec<_> = ts_set.difference(&rs_set).collect();
                    let actor = ts_snap.actor.unwrap_or(0) as usize;
                    let key = describe_legal_diff(&only_rs, &only_ts, &ts_snap.players[actor]);
                    *leaderboard.entry(key.clone()).or_insert(0) += 1;
                    if sample_repros.len() < 15 {
                        sample_repros.push(format!(
                            "Adv[{}]#{} step {step_idx} LEGAL [{key}] trace={trace:?}",
                            sc.name, total_games
                        ));
                    }
                    break;
                }
                let common: Vec<CanonAction> = ts_set.into_iter().collect();
                if common.is_empty() {
                    break;
                }
                let act = pick_adversarial_action(&common, s_idx + rep, &mut rng);
                let actor = ts_snap.actor.unwrap_or(0) as usize;
                let action_label = describe_action(&act, &ts_snap.players[actor]);
                trace.push(format!("p{actor}:{action_label}"));
                let prev_round = ts_snap.round;
                let next_ts = oracle.call(&StepReq {
                    cmd: "step",
                    action: act.to_wire(),
                });
                step(CORE_REGISTRY, &mut rs, act.to_rust());
                advance_rust_rerolls(&mut rs);
                if !next_ts.ok {
                    state_mismatches += 1;
                    game_clean = false;
                    if sample_repros.len() < 15 {
                        sample_repros.push(format!(
                            "Game #{total_games} step {step_idx} TS ORACLE ERROR after p{actor}:{action_label}: {:?} trace={trace:?}",
                            next_ts.error
                        ));
                    }
                    break;
                }
                let diffs = compare_states(&rs, &next_ts);
                if !diffs.is_empty() {
                    state_mismatches += 1;
                    game_clean = false;
                    let key = format!(
                        "state@{} -> {}",
                        action_label,
                        diffs[0].split(':').next().unwrap_or("diff")
                    );
                    *leaderboard.entry(key).or_insert(0) += 1;
                    if sample_repros.len() < 15 {
                        sample_repros.push(format!(
                            "Adv[{}]#{} step {step_idx} STATE after p{actor}:{action_label}: {} | trace={trace:?}",
                            sc.name,
                            total_games,
                            diffs.join(" | ")
                        ));
                    }
                    break;
                }
                exact_steps += 1;
                if next_ts.round != prev_round || next_ts.had_subprompt {
                    sync_stochastic_from_ts(&mut rs, &next_ts);
                } else {
                    sync_intraround_stochastic(&mut rs, &next_ts);
                }
                ts_snap = next_ts;
            }
            if game_clean {
                clean_games += 1;
            }
        }
    }

    println!(
        "=== ADVERSARIAL STRESS FUZZ ({} scenarios x {} rounds = {} games, always_omni={always_omni}) ===",
        scenarios.len(),
        rounds.max(1),
        total_games,
    );
    println!(
        "Clean games: {clean_games}/{total_games} ({:.1}%)",
        100.0 * (clean_games as f64) / (total_games.max(1) as f64),
    );
    println!(
        "Exact steps: {exact_steps}/{total_steps} ({:.1}%) | Legal mismatches: {legal_mismatches} ({:.2}%) | State mismatches: {state_mismatches}",
        100.0 * (exact_steps as f64) / (total_steps.max(1) as f64),
        100.0 * (legal_mismatches as f64) / (total_steps.max(1) as f64),
    );
    if !leaderboard.is_empty() {
        let mut ranked: Vec<(String, usize)> = leaderboard.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        println!("\n--- Top Adversarial Divergences ---");
        for (k, v) in ranked.iter().take(20) {
            println!("  {:4}x  {k}", v);
        }
        println!("\n--- Sample Minimal Reproducers ---");
        for r in &sample_repros {
            println!("  {r}");
        }
    }
    legal_mismatches + state_mismatches
}

fn default_gi_repo_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let vendor = manifest_dir.join("../../vendor/genius-invokation");
    if vendor.join("packages/core/dist").exists() {
        return vendor;
    }
    PathBuf::from("../genius-invokation")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let subcmd = args.get(1).map(String::as_str).unwrap_or("fuzz");

    let mut gi_repo = default_gi_repo_path();
    let mut scope = "meta".to_string();
    let mut games = 30usize;
    let mut seed = 1u32;
    let mut max_steps = 60usize;
    let mut always_omni = true;
    let mut fail_on_diff = false;
    let mut decks_arg: Option<String> = None;
    let mut traces_path: Option<PathBuf> = None;
    let mut filter_str: Option<String> = None;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--traces" if i + 1 < args.len() => {
                traces_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--filter" if i + 1 < args.len() => {
                filter_str = Some(args[i + 1].clone());
                i += 2;
            }
            "--gi-repo" if i + 1 < args.len() => {
                gi_repo = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--scope" | "--mode" if i + 1 < args.len() => {
                scope = args[i + 1].clone();
                i += 2;
            }
            "--decks" if i + 1 < args.len() => {
                decks_arg = Some(args[i + 1].clone());
                i += 2;
            }
            "--games" if i + 1 < args.len() => {
                games = args[i + 1].parse().unwrap_or(30);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(1);
                i += 2;
            }
            "--max-steps" if i + 1 < args.len() => {
                max_steps = args[i + 1].parse().unwrap_or(60);
                i += 2;
            }
            "--real-dice" => {
                always_omni = false;
                i += 1;
            }
            "--fail-on-diff" => {
                fail_on_diff = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    if subcmd == "upstream-traces" {
        let p = traces_path.expect("pass --traces <path.jsonl>");
        let diffs = upstream::run_upstream_traces(&p, filter_str.as_deref());
        if fail_on_diff && diffs > 0 {
            std::process::exit(1);
        }
        return;
    }

    let worker_script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/ts_oracle_worker.mjs")
        .canonicalize()
        .expect("tools/ts_oracle_worker.mjs not found");
    let gi_repo_abs = gi_repo
        .canonicalize()
        .expect("genius-invokation repo not found; pass --gi-repo <path>");

    let custom_pool = decks_arg.as_deref().map(|spec| match spec {
        "v7.3" | "latest" => DeckPool::builtin_v73(),
        "classic" => DeckPool::classic_meta(),
        path => DeckPool::from_file(CORE_REGISTRY, Path::new(path))
            .unwrap_or_else(|e| panic!("failed to load --decks {path}: {e}")),
    });

    let mut oracle = TsOracle::spawn(&gi_repo_abs, &worker_script);
    let diffs = match subcmd {
        "micro-skills" => run_micro_skills(&mut oracle, &scope),
        "micro-cards" => run_micro_cards(&mut oracle, &scope),
        "fuzz" => run_lockstep_fuzz(
            &mut oracle,
            &scope,
            games,
            seed,
            max_steps,
            always_omni,
            custom_pool.as_ref(),
        ),
        "certify-chars" => {
            run_certify_chars(&mut oracle, games.min(5), seed, max_steps, always_omni)
        }
        "certify-cards" => {
            run_certify_cards(&mut oracle, games.min(5), seed, max_steps, always_omni)
        }
        "adversarial" => run_adversarial(&mut oracle, games.min(10), seed, max_steps, always_omni),
        other => {
            eprintln!(
                "Unknown subcommand `{other}`. Use: micro-skills | micro-cards | fuzz | certify-chars | certify-cards | adversarial | upstream-traces"
            );
            std::process::exit(2);
        }
    };

    if fail_on_diff && diffs > 0 {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use retaim_core::cards::{DECK_ELECTRO_CHARGED, DECK_PYRO_VAPE};
    use retaim_core::engine::new_game;
    use retaim_core::state::GameConfig;

    #[test]
    fn dice_and_aura_from_ts_map_every_official_enum_value() {
        let pool = dice_from_ts(&[1, 2, 3, 4, 5, 6, 7, 8, 8, 99]);
        assert_eq!(pool.total(), 9);
        assert_eq!(pool.count(DiceType::Cryo), 1);
        assert_eq!(pool.count(DiceType::Hydro), 1);
        assert_eq!(pool.count(DiceType::Pyro), 1);
        assert_eq!(pool.count(DiceType::Electro), 1);
        assert_eq!(pool.count(DiceType::Anemo), 1);
        assert_eq!(pool.count(DiceType::Geo), 1);
        assert_eq!(pool.count(DiceType::Dendro), 1);
        assert_eq!(pool.omni(), 2);

        assert_eq!(aura_from_ts(0), Aura::None);
        assert_eq!(aura_from_ts(1), Aura::Cryo);
        assert_eq!(aura_from_ts(2), Aura::Hydro);
        assert_eq!(aura_from_ts(3), Aura::Pyro);
        assert_eq!(aura_from_ts(4), Aura::Electro);
        assert_eq!(aura_from_ts(7), Aura::Dendro);
        assert_eq!(aura_from_ts(0x71), Aura::CryoDendro);
        assert_eq!(aura_from_ts(255), Aura::None);
    }

    #[test]
    fn canon_action_wire_and_rust_conversions_and_legal_sets() {
        let actions = [
            CanonAction::ChooseActive(1),
            CanonAction::UseSkill(2),
            CanonAction::SwitchActive(0),
            CanonAction::PlayCard {
                hand_idx: 3,
                target_slot: 2,
            },
            CanonAction::ElementalTuning(4),
            CanonAction::DeclareEnd,
        ];
        for a in &actions {
            let wire = a.to_wire();
            let rust = a.to_rust();
            assert!(wire.kind.len() > 3);
            assert!(rust.to_index().is_some());
        }

        let snap = TsSnapshot {
            ok: true,
            error: None,
            round: 1,
            waiting: "action".into(),
            actor: Some(0),
            winner: None,
            rng: 1,
            had_subprompt: false,
            players: vec![],
            legal: vec![
                TsLegalAction {
                    kind: "useSkill".into(),
                    slot: Some(1),
                    skill_id: Some(13012),
                    hand_idx: None,
                    card_id: None,
                    target_slot: None,
                },
                TsLegalAction {
                    kind: "playCard".into(),
                    slot: None,
                    skill_id: None,
                    hand_idx: Some(0),
                    card_id: Some(332004),
                    target_slot: Some(1),
                },
                TsLegalAction {
                    kind: "elementalTuning".into(),
                    slot: None,
                    skill_id: None,
                    hand_idx: Some(2),
                    card_id: Some(332001),
                    target_slot: None,
                },
                TsLegalAction {
                    kind: "declareEnd".into(),
                    slot: None,
                    skill_id: None,
                    hand_idx: None,
                    card_id: None,
                    target_slot: None,
                },
            ],
        };
        let ts_set = ts_legal_set(&snap);
        assert_eq!(ts_set.len(), 4);
        assert!(ts_set.contains(&CanonAction::UseSkill(1)));
        assert!(ts_set.contains(&CanonAction::PlayCard {
            hand_idx: 0,
            target_slot: 1,
        }));
        assert!(ts_set.contains(&CanonAction::ElementalTuning(2)));
        assert!(ts_set.contains(&CanonAction::DeclareEnd));

        let mut rs = new_game(
            CORE_REGISTRY,
            &DECK_PYRO_VAPE,
            &DECK_ELECTRO_CHARGED,
            1,
            GameConfig {
                always_omni: true,
                ..GameConfig::default()
            },
        );
        rs.waiting = WaitingFor::InitActive { who: 0 };
        let init_set = rs_legal_set(&rs);
        assert_eq!(init_set.len(), 3);
        assert!(init_set.contains(&CanonAction::ChooseActive(0)));
        assert!(init_set.contains(&CanonAction::ChooseActive(2)));
    }
}
