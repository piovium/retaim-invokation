// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Deterministic 250-state `D1-D8` v12 behavioral diagnostic suite (`32*7 + 26 = 250` frozen states).
// Runs cleanly on AMX / Flex CPU with zero Metal GPU requirement (safe alongside live KOTH).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, Action};
use retaim_core::deck_pool::{
    DeckPool, card_max_copies, card_required_char_tag, card_required_element,
    is_obtainable_action_card, talent_required_char_id, verify_deck_parts,
};
use retaim_core::rng::MinStdRng;
use retaim_core::v2::defs::RegistryV2;
use retaim_core::v2::events::{PlayTargetMode, SkillRef};
use retaim_core::v2::game::GameV2;
use retaim_core::v2::resolver::{DeferredStep, PendingRequestCtx};
use retaim_core::v2::state::{DicePoolV2, GameConfigV2, WaitingV2};
use retaim_core::v2::types::{AreaKind, DiceKind, EntityArea, EntityKind, Uid, tag_bit};
use retaim_search::evaluator::{
    LEAVES_ORACLE_STRIDE, LEAVES_STRIDE, ROOT_BELIEF_STRIDE, SearchEvaluator,
};
use retaim_search::opp_card_prior::{LegalCardSlot, OppDeckPosterior};
use retaim_search::search_nn::{
    BeliefSearchConfig, OppDeckEvidence, belief_puct_search_blind_detailed_with_eval,
    find_forced_lethal_line,
};
use serde_json::json;

use retaim_infer_metal::MetalBatchEvaluator;

#[cfg(feature = "burn-infer")]
use crate::checkpoint::PresetConfig;
#[cfg(feature = "burn-infer")]
use crate::checkpoint::load_model_for_inference;
#[cfg(feature = "burn-infer")]
use crate::inference::DirectEvaluator;
use crate::inference::warmup_native_metal;
use crate::{arg_val, parse_arg, validate_cli_flags};
#[cfg(feature = "burn-infer")]
use crate::{init_optimal_device, resolve_model_config};

/// Lightweight zero-checkpoint uniform evaluator for CI/smoke verification of all 250 states.
struct UniformDiagEval;

impl SearchEvaluator for UniformDiagEval {
    fn eval_root_with_belief(
        &self,
        _obs: &[f32],
        _tok: &[i32],
        _eq: &[i32],
        mask: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
        let legal_n = mask.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
        let lp = -(legal_n.ln());
        for (a, dst) in out.iter_mut().take(ACTION_SPACE_SIZE).enumerate() {
            *dst = if mask[a] > 0.5 { lp } else { -1e9 };
        }
        out
    }

    fn eval_leaves(
        &self,
        _obs: &[f32],
        _tok: &[i32],
        _eq: &[i32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
        for b in 0..bsz {
            let row = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
            let legal_n = row.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
            let lp = -(legal_n.ln());
            for a in 0..ACTION_SPACE_SIZE {
                out[b * LEAVES_STRIDE + a] = if row[a] > 0.5 { lp } else { -1e9 };
            }
        }
        out
    }

    fn eval_leaves_with_oracle(
        &self,
        _obs: &[f32],
        _tok: &[i32],
        _eq: &[i32],
        _priv_v: &[f32],
        mask: &[f32],
        bsz: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
        for b in 0..bsz {
            let row = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
            let legal_n = row.iter().filter(|&&m| m > 0.5).count().max(1) as f32;
            let lp = -(legal_n.ln());
            for a in 0..ACTION_SPACE_SIZE {
                out[b * LEAVES_ORACLE_STRIDE + a] = if row[a] > 0.5 { lp } else { -1e9 };
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
struct SliceResult {
    slice: &'static str,
    title: &'static str,
    total: usize,
    passed: usize,
    metric: String,
    hard_ok: bool,
}

#[derive(Clone, Debug)]
struct DiagReport {
    total_states: usize,
    total_passed: usize,
    all_hard_ok: bool,
    elapsed_ms: u64,
    checkpoint: Option<String>,
    slices: Vec<SliceResult>,
}

fn load_diag_decks(reg: &RegistryV2) -> DeckPool {
    for rel in [
        "decks/live_meta.toml",
        "../../decks/live_meta.toml",
        "decks/meta.toml",
        "../../decks/meta.toml",
    ] {
        let p = Path::new(rel);
        if p.exists()
            && let Ok(pool) = DeckPool::from_file(reg, p)
            && pool.decks.len() >= 2
        {
            return pool;
        }
    }
    panic!("diag-v12: could not locate decks/live_meta.toml or decks/meta.toml");
}

fn make_action_state(reg: &RegistryV2, pool: &DeckPool, idx: usize, seed: u64) -> GameV2 {
    let n = pool.decks.len();
    let d0 = &pool.decks[idx % n];
    let d1 = &pool.decks[(idx * 7 + 1) % n];
    let mut g = GameV2::new_game(
        reg,
        d0.characters,
        &d0.cards,
        d1.characters,
        &d1.cards,
        GameConfigV2 {
            always_omni: false,
            ..GameConfigV2::default()
        },
        seed as u32,
    )
    .expect("new game");
    g.step_rl(reg, Action::SwitchHands(0));
    g.step_rl(reg, Action::SwitchHands(0));
    g.step_rl(reg, Action::ChooseActive(0));
    g.step_rl(reg, Action::ChooseActive(0));
    let mut guard = 0;
    while matches!(g.state.waiting, WaitingV2::RerollDice { .. }) && guard < 8 {
        let bits = g.legal_action_bits(reg);
        let a = bits.trailing_zeros() as usize;
        if let Some(act) = Action::from_index(a, false) {
            g.step_rl(reg, act);
        }
        guard += 1;
    }
    g
}

fn is_adaptive_stop(stop_reason: &str) -> bool {
    stop_reason.starts_with("early_") || stop_reason == "voi_probe_commit"
}

fn mutate_hidden_opp_hand_and_dice(g: &mut GameV2, opp: usize) {
    let p_opp = &mut g.state.players[opp];
    if p_opp.pile.len() >= 2 {
        p_opp.pile.as_mut_slice().swap(0, 1);
    }
    if !p_opp.hands.is_empty() && !p_opp.pile.is_empty() {
        let mut hand_idx = None;
        for (si, hc) in p_opp.hands.as_slice().iter().enumerate() {
            if !p_opp
                .attachments
                .as_slice()
                .iter()
                .any(|a| a.host_uid == hc.uid)
            {
                hand_idx = Some(si);
                break;
            }
        }
        let mut pile_idx = None;
        for (pi, pc) in p_opp.pile.as_slice().iter().enumerate() {
            if !p_opp
                .attachments
                .as_slice()
                .iter()
                .any(|a| a.host_uid == pc.uid)
            {
                pile_idx = Some(pi);
                break;
            }
        }
        if let (Some(hi), Some(pi)) = (hand_idx, pile_idx) {
            let h_def = p_opp.hands.as_slice()[hi].def_idx;
            let p_def = p_opp.pile.as_slice()[pi].def_idx;
            if h_def != p_def {
                p_opp.hands.as_mut_slice()[hi].def_idx = p_def;
                p_opp.pile.as_mut_slice()[pi].def_idx = h_def;
            } else if p_opp.pile.len() >= 2 {
                let alt_pi = (pi + 1) % p_opp.pile.len();
                let alt_def = p_opp.pile.as_slice()[alt_pi].def_idx;
                p_opp.hands.as_mut_slice()[hi].def_idx = alt_def;
                p_opp.pile.as_mut_slice()[alt_pi].def_idx = h_def;
            }
        }
    }
    // Shift opp dice lanes cyclically while keeping `total()` strictly invariant.
    let mut counts = [0u8; 8];
    for (lane, slot) in counts.iter_mut().enumerate() {
        *slot = p_opp.dice.count_lane(lane);
    }
    let mut permuted = DicePoolV2::EMPTY;
    for lane in 0..8 {
        let src = (lane + 3) % 8;
        let dk = if lane == 0 {
            DiceKind::OmniOrAligned
        } else {
            DiceKind::from_u8(lane as u8)
        };
        if counts[src] > 0 {
            permuted.add(dk, counts[src]);
        }
    }
    p_opp.dice = permuted;
}

fn run_d4_slice<E: SearchEvaluator + ?Sized>(
    reg: &RegistryV2,
    pool: &DeckPool,
    eval: &E,
    n_states: usize,
    worlds: usize,
    sims: usize,
) -> (SliceResult, usize) {
    let mut passed = 0usize;
    let mut sims_total = 0usize;
    let mut adaptive_stops = 0usize;
    for i in 0..n_states {
        let g = make_action_state(reg, pool, i, 4000 + i as u64);
        let cfg = BeliefSearchConfig {
            num_worlds: worlds,
            sims_per_world: sims,
            max_considered_actions: 8,
            adaptive_budget: true,
            disable_def_guard: true,
            max_lethal_depth: 0,
            ..BeliefSearchConfig::default()
        };
        let d1 = belief_puct_search_blind_detailed_with_eval(
            reg,
            &g,
            eval,
            cfg.clone(),
            40_000 + i as u32,
            None,
            None,
            None,
        );
        let d2 = belief_puct_search_blind_detailed_with_eval(
            reg,
            &g,
            eval,
            cfg,
            40_000 + i as u32,
            None,
            None,
            None,
        );
        sims_total += d1.sims_used;
        if is_adaptive_stop(d1.stats.stop_reason) {
            adaptive_stops += 1;
        }
        if d1.best_q.is_finite()
            && d1.root_v_pub.is_finite()
            && d1.sims_used > 0
            && d1.action_idx == d2.action_idx
            && (d1.best_q - d2.best_q).abs() < 1e-6
        {
            passed += 1;
        }
    }
    let sr = SliceResult {
        slice: "D4",
        title: "Adaptive LCB & determinism",
        total: n_states,
        passed,
        metric: format!(
            "{passed}/{n_states} det, adaptive_stops={adaptive_stops}, mean_sims={:.1}",
            sims_total as f64 / (n_states.max(1) as f64)
        ),
        hard_ok: passed == n_states && sims_total > 0,
    };
    (sr, adaptive_stops)
}

fn run_diag_suite<E: SearchEvaluator + ?Sized>(
    reg: &RegistryV2,
    eval: &E,
    worlds: usize,
    sims: usize,
    ckpt_label: Option<String>,
) -> DiagReport {
    run_diag_suite_with_d4(reg, eval, worlds, sims, ckpt_label, None)
}

fn run_diag_suite_with_d4<E: SearchEvaluator + ?Sized>(
    reg: &RegistryV2,
    eval: &E,
    worlds: usize,
    sims: usize,
    ckpt_label: Option<String>,
    d4_override: Option<(usize, usize, usize)>,
) -> DiagReport {
    let t0 = Instant::now();
    let pool = load_diag_decks(reg);
    let mut slices = Vec::with_capacity(8);

    // D1: Forced Lethal (32 states) — set opp active low HP, all other opp chars dead, verify lethal DFS.
    {
        let mut passed = 0usize;
        for i in 0..32usize {
            let mut g = make_action_state(reg, &pool, i, 1000 + i as u64);
            let opp = 1usize;
            let me = 0usize;
            for c in &mut g.state.players[opp].characters {
                c.hp = 0;
                c.alive = false;
            }
            g.state.players[opp].characters[0].hp = 1;
            g.state.players[opp].characters[0].alive = true;
            g.state.players[opp].active_char_uid = g.state.players[opp].characters[0].uid;
            let mut omni = DicePoolV2::EMPTY;
            omni.add(DiceKind::OmniOrAligned, 8);
            g.state.players[me].dice = omni;
            g.state.players[me].characters[0].energy = g.state.players[me].characters[0].max_energy;
            if find_forced_lethal_line(reg, &g, me as u8, 9, 4096, 100).is_some() {
                passed += 1;
            }
        }
        slices.push(SliceResult {
            slice: "D1",
            title: "Forced lethal DFS",
            total: 32,
            passed,
            metric: format!("{passed}/32 found"),
            hard_ok: passed >= 28,
        });
    }

    // D2: Opponent-lethal guard activation & search legality (32 states).
    {
        let mut passed = 0usize;
        let mut opp_unseen = 0u32;
        let mut guard_checked = 0u32;
        let mut vetoed_total = 0u32;
        let mut survived_total = 0usize;
        for i in 0..32usize {
            let mut g = make_action_state(reg, &pool, i, 2000 + i as u64);
            // Sole survivor at HP=1 vs 8 Omni + full-energy opp: keeps def_guard active and
            // reliably triggers OppLethal vetoes on actions handing the turn to opp.
            for c in &mut g.state.players[0].characters {
                c.hp = 0;
                c.alive = false;
            }
            g.state.players[0].characters[0].hp = 1;
            g.state.players[0].characters[0].alive = true;
            g.state.players[0].active_char_uid = g.state.players[0].characters[0].uid;
            let mut me_omni = DicePoolV2::EMPTY;
            me_omni.add(DiceKind::OmniOrAligned, 2);
            g.state.players[0].dice = me_omni;
            let mut opp_omni = DicePoolV2::EMPTY;
            opp_omni.add(DiceKind::OmniOrAligned, 8);
            g.state.players[1].dice = opp_omni;
            g.state.players[1].characters[0].energy = g.state.players[1].characters[0].max_energy;
            let opp_ev = OppDeckEvidence {
                min_known_dice: [8, 0, 0, 0, 0, 0, 0, 0],
                ..OppDeckEvidence::default()
            };
            let dec = belief_puct_search_blind_detailed_with_eval(
                reg,
                &g,
                eval,
                BeliefSearchConfig {
                    num_worlds: worlds.min(8),
                    sims_per_world: sims.min(16),
                    max_considered_actions: 8,
                    ..BeliefSearchConfig::default()
                },
                20_000 + i as u32,
                None,
                None,
                Some(&opp_ev),
            );
            opp_unseen += dec.stats.opp_unseen_appended;
            guard_checked += u32::from(dec.stats.def_guard_checked);
            vetoed_total += u32::from(dec.stats.def_vetoed_cnt);
            let legal = dec.action_idx < ACTION_SPACE_SIZE
                && (g.legal_action_bits(reg) & (1u128 << dec.action_idx)) != 0;
            let survived = if legal {
                let mut sim = g;
                if let Some(act) = Action::from_index(dec.action_idx, false) {
                    sim.step_rl_sub(reg, act, dec.sub_target);
                }
                !(sim.state.is_terminal() && sim.state.winner == 1)
            } else {
                false
            };
            if survived {
                survived_total += 1;
            }
            if legal && survived {
                passed += 1;
            }
        }
        slices.push(SliceResult {
            slice: "D2",
            title: "Opp-lethal guard & legality",
            total: 32,
            passed,
            metric: format!(
                "opp_unseen={opp_unseen}, chk={guard_checked}, veto={vetoed_total}, surv={survived_total}/32"
            ),
            hard_ok: passed == 32
                && opp_unseen == 0
                && guard_checked > 0
                && vetoed_total > 0
                && survived_total == 32,
        });
    }

    // D3: SelectCard / SelectOption zero-nucleus-pruning & candidate visit coverage (32 states).
    {
        let mut passed = 0usize;
        let mut cands: [u16; 5] = [0; 5];
        let mut found = 0usize;
        for (di, ed) in reg.entities.iter().enumerate() {
            if is_obtainable_action_card(ed) {
                cands[found] = di as u16;
                found += 1;
                if found == 5 {
                    break;
                }
            }
        }
        assert_eq!(found, 5, "diag-v12 D3: need 5 obtainable action cards");
        for i in 0..32usize {
            let mut g = make_action_state(reg, &pool, i, 3000 + i as u64);
            let ch0 = &g.state.players[0].characters[0];
            let skill_idx = reg.characters[ch0.def_idx as usize].declared_skills[0];
            let skill_kind = reg.skills[skill_idx as usize].skill_kind;
            let via = SkillRef {
                caller_uid: ch0.uid,
                caller_area: EntityArea {
                    who: 0,
                    kind: AreaKind::Characters,
                    host_uid: Uid::NONE,
                },
                caller_def_idx: ch0.def_idx,
                skill_idx,
                owner_kind: EntityKind::Character,
                skill_kind,
                request_by_caller_uid: Uid::NONE,
                request_by_caller_def: 0,
                request_by_owner_kind: EntityKind::Character,
            };
            g.stack
                .push_deferred(DeferredStep::FinishActionTurn { fast: true });
            if i % 2 == 0 {
                g.stack.pending_request = Some(PendingRequestCtx::SelectCard {
                    who: 0,
                    count: 5,
                    candidates: cands,
                    kind: 1,
                    target_mode: PlayTargetMode::SkipIfRequired,
                    via,
                });
                g.state.waiting = WaitingV2::SelectCard {
                    who: 0,
                    candidates: cands,
                    count: 5,
                    kind: 1,
                };
            } else {
                g.stack.pending_request = Some(PendingRequestCtx::SelectOption { who: 0, via });
                g.state.waiting = WaitingV2::SelectOption { who: 0, count: 5 };
            }
            let dec = belief_puct_search_blind_detailed_with_eval(
                reg,
                &g,
                eval,
                BeliefSearchConfig {
                    num_worlds: worlds.min(4),
                    sims_per_world: sims.min(12),
                    max_considered_actions: 8,
                    disable_def_guard: true,
                    max_lethal_depth: 0,
                    ..BeliefSearchConfig::default()
                },
                30_000 + i as u32,
                None,
                None,
                None,
            );
            let visited_5 = dec.top_candidates[..dec.top_len]
                .iter()
                .filter(|c| c.visits > 0)
                .count()
                >= 5;
            if visited_5 && dec.stats.ood_penalized_cnt == 0 {
                passed += 1;
            }
        }
        slices.push(SliceResult {
            slice: "D3",
            title: "SelectCard/Option no-prune",
            total: 32,
            passed,
            metric: format!("{passed}/32 visited-5 no-ood"),
            hard_ok: passed == 32,
        });
    }

    // D4: High-variance attribution & adaptive-budget CRN determinism (32 states; CLI budget >= 512).
    {
        let (d4_states, d4_worlds, d4_sims) =
            d4_override.unwrap_or((32, worlds.max(8), sims.max(64)));
        let (sr, _) = run_d4_slice(reg, &pool, eval, d4_states, d4_worlds, d4_sims);
        slices.push(sr);
    }

    // D5: Surprise tech-card Dirichlet floor legality & positive off-template delta vs floor=0 (32 states).
    {
        let mut passed = 0usize;
        let mut swaps_floor = 0usize;
        let mut swaps_zero = 0usize;
        let mut copy_violations = 0usize;
        for i in 0..32usize {
            let d = &pool.decks[i % pool.decks.len()];
            let mut char_tags = [0u128; 3];
            let mut elem_counts: HashMap<u8, usize> = HashMap::new();
            for (slot, &cid) in d.characters.iter().enumerate() {
                if let Some(ci) = reg.find_char(cid) {
                    let t = reg.characters[ci as usize].tags;
                    char_tags[slot] = t;
                    let e = tag_bit::element_from_tags(t) as u8;
                    if (1..=7).contains(&e) {
                        *elem_counts.entry(e).or_insert(0) += 1;
                    }
                }
            }
            let mut legal_pool = Vec::new();
            for ed in reg.entities {
                if !is_obtainable_action_card(ed) {
                    continue;
                }
                if let Some(req_cid) = talent_required_char_id(ed)
                    && !d.characters.contains(&req_cid)
                {
                    continue;
                }
                if let Some((req_tag, _)) = card_required_char_tag(ed.official_id)
                    && char_tags.iter().filter(|&&ct| (ct & req_tag) != 0).count() < 2
                {
                    continue;
                }
                if let Some(req_elem) = card_required_element(ed.official_id)
                    && elem_counts.get(&(req_elem as u8)).copied().unwrap_or(0) < 2
                {
                    continue;
                }
                legal_pool.push(LegalCardSlot {
                    official_id: ed.official_id,
                    rem_copies: card_max_copies(ed) as u8,
                    is_legend: (ed.tags & tag_bit::LEGEND) != 0,
                    weight: 1.0,
                });
            }
            let mut avail_idx = HashMap::new();
            for (si, slot) in legal_pool.iter().enumerate() {
                avail_idx.entry(slot.official_id).or_insert(si);
            }
            let post_f = OppDeckPosterior::from_evidence_with_legend(d.characters, &[], false)
                .with_tech_floor(0.04);
            let post_z = OppDeckPosterior::from_evidence_with_legend(d.characters, &[], false)
                .with_tech_floor(0.0);
            let mut rng_f = MinStdRng::new(50_000 + i as u32);
            let mut rng_z = MinStdRng::new(50_000 + i as u32);
            let sf = post_f.sample_coherent_deck_with_belief_stratified(
                30,
                &legal_pool,
                &avail_idx,
                None,
                false,
                None,
                &mut rng_f,
            );
            let sz = post_z.sample_coherent_deck_with_belief_stratified(
                30,
                &legal_pool,
                &avail_idx,
                None,
                false,
                None,
                &mut rng_z,
            );
            let mut counts: HashMap<u32, usize> = HashMap::new();
            let mut legs = 0usize;
            let mut ok = sf.len() == 30
                && verify_deck_parts(reg, &d.characters, &sf).is_ok()
                && verify_deck_parts(reg, &d.characters, &sz).is_ok();
            if !ok {
                copy_violations += 1;
            }
            for &oid in &sf {
                if let Some(di) = reg.find_entity(oid) {
                    let ed = &reg.entities[di as usize];
                    if !avail_idx.contains_key(&oid) {
                        ok = false;
                        copy_violations += 1;
                    }
                    if (ed.tags & tag_bit::LEGEND) != 0 {
                        legs += 1;
                    }
                    let c = counts.entry(oid).or_insert(0);
                    *c += 1;
                    if *c > card_max_copies(ed) {
                        ok = false;
                        copy_violations += 1;
                    }
                } else {
                    ok = false;
                    copy_violations += 1;
                }
                if !d.cards.contains(&oid) {
                    swaps_floor += 1;
                }
            }
            for &oid in &sz {
                if !d.cards.contains(&oid) {
                    swaps_zero += 1;
                }
            }
            if legs > 1 {
                ok = false;
                copy_violations += 1;
            }
            if ok {
                passed += 1;
            }
        }
        slices.push(SliceResult {
            slice: "D5",
            title: "Dirichlet tech floor",
            total: 32,
            passed,
            metric: format!("off_tmpl={swaps_zero}->{swaps_floor}, viol={copy_violations}"),
            hard_ok: passed == 32 && copy_violations == 0 && swaps_floor > swaps_zero,
        });
    }

    // D6: Fast-action sequencing & Public-Obs Merge (`obs_dag_merges > 0`, `opp_unseen_appended == 0`, 0-leak).
    {
        let mut passed = 0usize;
        let mut opp_unseen = 0u32;
        let mut merges_total = 0u32;
        let mut depth_base = 0u32;
        let mut depth_merge = 0u32;
        for i in 0..32usize {
            let g = make_action_state(reg, &pool, i, 6000 + i as u64);
            let mut g_alt = g;
            mutate_hidden_opp_hand_and_dice(&mut g_alt, 1);
            let d_base = belief_puct_search_blind_detailed_with_eval(
                reg,
                &g,
                eval,
                BeliefSearchConfig {
                    num_worlds: worlds.min(8),
                    sims_per_world: sims.min(16),
                    max_considered_actions: 6,
                    public_obs_merge: false,
                    disable_def_guard: true,
                    max_lethal_depth: 0,
                    ..BeliefSearchConfig::default()
                },
                60_000 + i as u32,
                None,
                None,
                None,
            );
            let merge_cfg = BeliefSearchConfig {
                num_worlds: worlds.min(8),
                sims_per_world: sims.min(16),
                max_considered_actions: 6,
                public_obs_merge: true,
                disable_def_guard: true,
                max_lethal_depth: 0,
                ..BeliefSearchConfig::default()
            };
            let d_merge = belief_puct_search_blind_detailed_with_eval(
                reg,
                &g,
                eval,
                merge_cfg.clone(),
                60_000 + i as u32,
                None,
                None,
                None,
            );
            let d_alt = belief_puct_search_blind_detailed_with_eval(
                reg,
                &g_alt,
                eval,
                merge_cfg,
                60_000 + i as u32,
                None,
                None,
                None,
            );
            opp_unseen += d_merge.stats.opp_unseen_appended;
            merges_total += d_merge.stats.obs_dag_merges;
            depth_base += u32::from(d_base.stats.max_depth);
            depth_merge += u32::from(d_merge.stats.max_depth);
            let leak_free = d_merge.action_idx == d_alt.action_idx
                && (d_merge.root_v_pub - d_alt.root_v_pub).abs() < 1e-6
                && (d_merge.best_q - d_alt.best_q).abs() < 1e-6;
            if d_merge.stats.opp_unseen_appended == 0 && leak_free {
                passed += 1;
            }
        }
        slices.push(SliceResult {
            slice: "D6",
            title: "Public-Obs Merge DAG",
            total: 32,
            passed,
            metric: format!(
                "opp_unseen={opp_unseen}, merges={merges_total}, max_d={:.2}->{:.2}",
                f64::from(depth_base) / 32.0,
                f64::from(depth_merge) / 32.0
            ),
            hard_ok: passed == 32 && opp_unseen == 0 && merges_total > 0,
        });
    }

    // D7: Cross-round RollPhase Stratified CRN (32 states × 16 independent root_salts, K-particle mean variance cut).
    {
        let mut passed = 0usize;
        let mut var_s_sum = 0.0f64;
        let mut var_i_sum = 0.0f64;
        let k = 16usize;
        const M_TRIALS: usize = 16;
        for i in 0..32usize {
            let d0 = &pool.decks[i % pool.decks.len()];
            let d1 = &pool.decks[(i + 1) % pool.decks.len()];
            let mut base = GameV2::new_game(
                reg,
                d0.characters,
                &d0.cards,
                d1.characters,
                &d1.cards,
                GameConfigV2 {
                    always_omni: false,
                    ..GameConfigV2::default()
                },
                (7000 + i) as u32,
            )
            .expect("new game");
            base.step_rl(reg, Action::SwitchHands(0));
            base.step_rl(reg, Action::SwitchHands(0));
            base.step_rl(reg, Action::ChooseActive(0));
            base.step_rl(reg, Action::ChooseActive(0));
            let aslot = base.state.players[0].active_slot().unwrap();
            let adk = tag_bit::element_from_tags(
                reg.characters[base.state.players[0].characters[aslot].def_idx as usize].tags,
            );
            let mut ms = [0.0f64; M_TRIALS];
            let mut mi = [0.0f64; M_TRIALS];
            for s in 0..M_TRIALS {
                let root_salt = 70_000u32 + (i as u32) * 16 + (s as u32);
                let mut sum_s = 0.0f64;
                let mut sum_i = 0.0f64;
                for pid in 0..k {
                    let salt = root_salt.wrapping_mul(0x9E37_79B1)
                        ^ (u32::from(pid as u8)
                            .wrapping_add(1)
                            .wrapping_mul(0x85EB_CA77));
                    let mut gs = base;
                    gs.search_round_rng_salt = Some(salt.max(1));
                    gs.search_roll_stratify = Some((pid as u8, k as u8, root_salt));
                    gs.step_rl(reg, Action::RerollKeepMask(0x7F));
                    gs.step_rl(reg, Action::RerollKeepMask(0x7F));
                    gs.step_rl(reg, Action::DeclareEnd);
                    gs.step_rl(reg, Action::DeclareEnd);

                    let mut gi = base;
                    gi.search_round_rng_salt = Some(salt.max(1));
                    gi.step_rl(reg, Action::RerollKeepMask(0x7F));
                    gi.step_rl(reg, Action::RerollKeepMask(0x7F));
                    gi.step_rl(reg, Action::DeclareEnd);
                    gi.step_rl(reg, Action::DeclareEnd);

                    sum_s += f64::from(
                        gs.state.players[0].dice.count(DiceKind::OmniOrAligned)
                            + gs.state.players[0].dice.count(adk),
                    );
                    sum_i += f64::from(
                        gi.state.players[0].dice.count(DiceKind::OmniOrAligned)
                            + gi.state.players[0].dice.count(adk),
                    );
                }
                ms[s] = sum_s / (k as f64);
                mi[s] = sum_i / (k as f64);
            }
            let avg_s = ms.iter().sum::<f64>() / (M_TRIALS as f64);
            let avg_i = mi.iter().sum::<f64>() / (M_TRIALS as f64);
            let vs = ms.iter().map(|x| (x - avg_s).powi(2)).sum::<f64>() / ((M_TRIALS - 1) as f64);
            let vi = mi.iter().map(|x| (x - avg_i).powi(2)).sum::<f64>() / ((M_TRIALS - 1) as f64);
            var_s_sum += vs;
            var_i_sum += vi;
            if vs <= vi + 1e-6 {
                passed += 1;
            }
        }
        let ratio = if var_s_sum > 1e-9 {
            var_i_sum / var_s_sum
        } else {
            f64::INFINITY
        };
        slices.push(SliceResult {
            slice: "D7",
            title: "Stratified Roll CRN",
            total: 32,
            passed,
            metric: format!("var_cut={ratio:.2}x"),
            hard_ok: passed == 32 && ratio >= 2.0,
        });
    }

    // D8: Mulligan breadth & InitActives Seat-1 zero hidden-info leak (26 states).
    {
        let mut passed = 0usize;
        let mut leak_count = 0usize;
        let mut mulligan_searched = 0usize;
        for i in 0..26usize {
            let d0 = &pool.decks[i % pool.decks.len()];
            let d1 = &pool.decks[(i * 3 + 1) % pool.decks.len()];
            let mut g = GameV2::new_game(
                reg,
                d0.characters,
                &d0.cards,
                d1.characters,
                &d1.cards,
                GameConfigV2::default(),
                (8000 + i) as u32,
            )
            .expect("new game");
            if i < 13 {
                let dec = belief_puct_search_blind_detailed_with_eval(
                    reg,
                    &g,
                    eval,
                    BeliefSearchConfig {
                        num_worlds: worlds.min(4),
                        sims_per_world: sims.min(8),
                        max_considered_actions: 16,
                        ..BeliefSearchConfig::default()
                    },
                    80_000 + i as u32,
                    None,
                    None,
                    None,
                );
                let visited_cands = dec.top_candidates[..dec.top_len]
                    .iter()
                    .filter(|c| c.visits > 0)
                    .count();
                let legal = dec.action_idx < ACTION_SPACE_SIZE
                    && (g.legal_action_bits(reg) & (1u128 << dec.action_idx)) != 0;
                let searched = dec.sims_used > 0 && visited_cands >= 2;
                if searched {
                    mulligan_searched += 1;
                }
                if legal && (searched || dec.stats.stop_reason == "single_cand") {
                    passed += 1;
                }
            } else {
                // Advance to Seat 1 `InitActives` and mutate Seat 0's hidden opening lead/hand/pile/dice.
                g.step_rl(reg, Action::SwitchHands(0));
                g.step_rl(reg, Action::SwitchHands(0));
                let mut g_alt = g;
                g.step_rl(reg, Action::ChooseActive(0));
                g_alt.step_rl(reg, Action::ChooseActive(2));
                mutate_hidden_opp_hand_and_dice(&mut g_alt, 0);
                let scfg = BeliefSearchConfig {
                    num_worlds: worlds.min(4),
                    sims_per_world: sims.min(8),
                    max_considered_actions: 8,
                    init_actives_marginalize: true,
                    ..BeliefSearchConfig::default()
                };
                let d_a = belief_puct_search_blind_detailed_with_eval(
                    reg,
                    &g,
                    eval,
                    scfg.clone(),
                    81_000 + i as u32,
                    None,
                    None,
                    None,
                );
                let d_b = belief_puct_search_blind_detailed_with_eval(
                    reg,
                    &g_alt,
                    eval,
                    scfg,
                    81_000 + i as u32,
                    None,
                    None,
                    None,
                );
                if d_a.action_idx == d_b.action_idx
                    && (d_a.root_v_pub - d_b.root_v_pub).abs() < 1e-6
                    && (d_a.best_q - d_b.best_q).abs() < 1e-6
                {
                    passed += 1;
                } else {
                    leak_count += 1;
                }
            }
        }
        slices.push(SliceResult {
            slice: "D8",
            title: "Mulligan & InitActives 0-leak",
            total: 26,
            passed,
            metric: format!("leaks={leak_count}, mull_searched={mulligan_searched}/13"),
            hard_ok: passed == 26 && leak_count == 0 && mulligan_searched >= 10,
        });
    }

    let total_states: usize = slices.iter().map(|s| s.total).sum();
    let total_passed: usize = slices.iter().map(|s| s.passed).sum();
    let all_hard_ok = slices.iter().all(|s| s.hard_ok);
    DiagReport {
        total_states,
        total_passed,
        all_hard_ok,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        checkpoint: ckpt_label,
        slices,
    }
}

pub fn run_diag_v12_cli(args: &[String]) {
    if crate::has_help_flag(args) {
        println!(
            "Usage: retaim-ai diag-v12 [--checkpoint <path>] [--native-metal] [--precision <f16|bf16|f32>] [--worlds 8] [--sims 16] [--out <json>]"
        );
        return;
    }
    validate_cli_flags(
        "diag-v12",
        args,
        &["--checkpoint", "--precision", "--worlds", "--sims", "--out"],
        &["--native-metal"],
    );
    let ckpt_opt = arg_val(args, "--checkpoint");
    let precision = arg_val(args, "--precision");
    let native_metal = args.iter().any(|a| a == "--native-metal");
    let worlds: usize = parse_arg(args, "--worlds").unwrap_or(8);
    let sims: usize = parse_arg(args, "--sims").unwrap_or(16);
    let out_opt = arg_val(args, "--out");
    let reg = &REGISTRY_V2;

    let report = if let Some(ref ckpt) = ckpt_opt {
        if native_metal {
            if let Some(p) = precision.as_deref()
                && !p.eq_ignore_ascii_case("f16")
            {
                eprintln!(
                    "[diag-v12] --native-metal only supports fp16 (`--precision f16`), got `{p}`"
                );
                std::process::exit(1);
            }
            let eval = MetalBatchEvaluator::from_file(ckpt)
                .unwrap_or_else(|e| panic!("failed to load native Metal checkpoint {ckpt}: {e}"));
            warmup_native_metal(&eval, false);
            run_diag_suite(reg, &eval, worlds, sims, Some(ckpt.clone()))
        } else {
            #[cfg(feature = "burn-infer")]
            {
                let device = init_optimal_device();
                let cfg = resolve_model_config(
                    ckpt,
                    None,
                    None,
                    None,
                    false,
                    None,
                    None,
                    None,
                    &PresetConfig::default(),
                );
                let net = load_model_for_inference(&cfg, ckpt, &device, precision.as_deref());
                let eval = DirectEvaluator(&net, &device);
                run_diag_suite(reg, &eval, worlds, sims, Some(ckpt.clone()))
            }
            #[cfg(not(feature = "burn-infer"))]
            {
                let _ = precision;
                eprintln!(
                    "[diag-v12] Burn backend disabled in this native-metal build; pass --native-metal or rebuild with --features flex|amx|metal|cuda|wgpu."
                );
                std::process::exit(1);
            }
        }
    } else {
        let eval = UniformDiagEval;
        run_diag_suite(reg, &eval, worlds, sims, None)
    };

    println!(
        "[diag-v12] {}/{} states passed | hard_ok={} | {}ms | ckpt={}",
        report.total_passed,
        report.total_states,
        report.all_hard_ok,
        report.elapsed_ms,
        report.checkpoint.as_deref().unwrap_or("uniform")
    );
    println!("| Slice | Check | Pass | Metric | Hard |");
    println!("| --- | --- | --- | --- | --- |");
    for s in &report.slices {
        println!(
            "| {} | {} | {}/{} | {} | {} |",
            s.slice,
            s.title,
            s.passed,
            s.total,
            s.metric,
            if s.hard_ok { "PASS" } else { "FAIL" }
        );
    }

    if let Some(out_path) = out_opt {
        let payload = json!({
            "total_states": report.total_states,
            "total_passed": report.total_passed,
            "all_hard_ok": report.all_hard_ok,
            "elapsed_ms": report.elapsed_ms,
            "checkpoint": report.checkpoint,
            "slices": report.slices.iter().map(|s| json!({
                "slice": s.slice,
                "title": s.title,
                "total": s.total,
                "passed": s.passed,
                "metric": s.metric,
                "hard_ok": s.hard_ok,
            })).collect::<Vec<_>>(),
        });
        if let Some(parent) = Path::new(&out_path).parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&out_path, serde_json::to_string_pretty(&payload).unwrap())
            .unwrap_or_else(|e| panic!("diag-v12: failed to write {out_path}: {e}"));
    }

    if !report.all_hard_ok {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Peaked/skewed deterministic state-sensitive evaluator (`[0, -8, -8, -8, -8, ...]`)
    /// so broken D3 pruning/OOD, D4 adaptive early stopping, or D8 hidden-info leaks fail loudly.
    struct SkewedStateEval;

    impl SkewedStateEval {
        fn write_skewed_log_probs(dst: &mut [f32], mask: &[f32]) {
            let mut logits = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
            let mut rank = 0usize;
            for (a, &m) in mask.iter().enumerate().take(ACTION_SPACE_SIZE) {
                if m > 0.5 {
                    logits[a] = if rank == 0 { 0.0 } else { -8.0 };
                    rank += 1;
                }
            }
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_e: f32 = logits
                .iter()
                .filter(|x| x.is_finite())
                .map(|x| (x - max_l).exp())
                .sum::<f32>()
                .max(1e-12);
            let lse = max_l + sum_e.ln();
            for (a, slot) in dst.iter_mut().enumerate().take(ACTION_SPACE_SIZE) {
                *slot = if logits[a].is_finite() {
                    logits[a] - lse
                } else {
                    -1e9
                };
            }
        }

        fn state_value(obs: &[f32], tok: &[i32]) -> f32 {
            let mut acc = 0.0f32;
            for (i, &x) in obs.iter().take(256).enumerate() {
                if x.is_finite() {
                    acc += x * ((i % 7) as f32 + 1.0) * 0.017;
                }
            }
            for (i, &t) in tok.iter().take(32).enumerate() {
                acc += (t as f32) * ((i % 5) as f32 + 1.0) * 0.0003;
            }
            (acc.sin() * 0.85).clamp(-0.95, 0.95)
        }
    }

    impl SearchEvaluator for SkewedStateEval {
        fn eval_root_with_belief(
            &self,
            obs: &[f32],
            tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; ROOT_BELIEF_STRIDE];
            Self::write_skewed_log_probs(&mut out[..ACTION_SPACE_SIZE], mask);
            out[ACTION_SPACE_SIZE] = Self::state_value(obs, tok);
            out
        }

        fn eval_leaves(
            &self,
            obs: &[f32],
            tok: &[i32],
            _eq: &[i32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_STRIDE];
            let obs_s = obs.len() / bsz.max(1);
            let tok_s = tok.len() / bsz.max(1);
            for b in 0..bsz {
                let row = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                let base = b * LEAVES_STRIDE;
                Self::write_skewed_log_probs(&mut out[base..base + ACTION_SPACE_SIZE], row);
                out[base + ACTION_SPACE_SIZE] = Self::state_value(
                    &obs[b * obs_s..(b + 1) * obs_s],
                    &tok[b * tok_s..(b + 1) * tok_s],
                );
            }
            out
        }

        fn eval_leaves_with_oracle(
            &self,
            obs: &[f32],
            tok: &[i32],
            _eq: &[i32],
            _priv_v: &[f32],
            mask: &[f32],
            bsz: usize,
        ) -> Vec<f32> {
            let mut out = vec![0.0f32; bsz * LEAVES_ORACLE_STRIDE];
            let obs_s = obs.len() / bsz.max(1);
            let tok_s = tok.len() / bsz.max(1);
            for b in 0..bsz {
                let row = &mask[b * ACTION_SPACE_SIZE..(b + 1) * ACTION_SPACE_SIZE];
                let base = b * LEAVES_ORACLE_STRIDE;
                Self::write_skewed_log_probs(&mut out[base..base + ACTION_SPACE_SIZE], row);
                let v = Self::state_value(
                    &obs[b * obs_s..(b + 1) * obs_s],
                    &tok[b * tok_s..(b + 1) * tok_s],
                );
                out[base + ACTION_SPACE_SIZE] = v;
                out[base + ACTION_SPACE_SIZE + 1] = v;
            }
            out
        }
    }

    #[test]
    fn diag_v12_uniform_250_states_passes_hard_invariants() {
        let report =
            run_diag_suite_with_d4(&REGISTRY_V2, &UniformDiagEval, 4, 8, None, Some((32, 4, 8)));
        assert_eq!(report.total_states, 250);
        for s in &report.slices {
            assert!(
                s.hard_ok,
                "slice {} ({}) failed hard gate: {}/{} ({})",
                s.slice, s.title, s.passed, s.total, s.metric
            );
        }
        assert!(report.all_hard_ok);
    }

    #[test]
    fn diag_v12_skewed_eval_checks_d3_d4_budget512_and_d8() {
        let reg = &REGISTRY_V2;
        let pool = load_diag_decks(reg);

        // Fast 4-state budget=512 D4 check asserting adaptive_stops > 0 + CRN determinism.
        let (d4_sr, adaptive_stops) = run_d4_slice(reg, &pool, &SkewedStateEval, 4, 8, 64);
        assert!(
            d4_sr.hard_ok,
            "D4 skewed budget=512 failed: {}",
            d4_sr.metric
        );
        assert!(
            adaptive_stops > 0,
            "expected adaptive_stops > 0 at budget=512 with SkewedStateEval, got {d4_sr:?}"
        );

        // Verify D3 peaked pruning/OOD and D6/D8 state-sensitive zero-leak invariants strictly.
        // Note: under extreme `[0, -8, ...]` skew, D8 Half 1 (Mulligan) legitimately hits
        // `single_cand` (0 sims); Full 26/26 D8 breadth+0-leak is verified by the uniform suite.
        let report = run_diag_suite_with_d4(reg, &SkewedStateEval, 4, 8, None, Some((4, 4, 8)));
        for name in ["D3", "D6"] {
            let s = report.slices.iter().find(|s| s.slice == name).unwrap();
            assert!(
                s.hard_ok,
                "skewed slice {} failed: {}/{} ({})",
                s.slice, s.passed, s.total, s.metric
            );
        }
        let d8 = report.slices.iter().find(|s| s.slice == "D8").unwrap();
        assert!(
            d8.passed >= 13 && d8.metric.starts_with("leaks=0"),
            "skewed slice D8 zero-leak half failed: {}/{} ({})",
            d8.passed,
            d8.total,
            d8.metric
        );
    }
}
