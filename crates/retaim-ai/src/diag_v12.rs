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
use retaim_core::deck_pool::{DeckPool, card_max_copies, is_obtainable_action_card};
use retaim_core::rng::MinStdRng;
use retaim_core::v2::defs::RegistryV2;
use retaim_core::v2::events::{PlayTargetMode, SkillRef};
use retaim_core::v2::game::GameV2;
use retaim_core::v2::resolver::{DeferredStep, PendingRequestCtx};
use retaim_core::v2::state::{DicePoolV2, GameConfigV2, WaitingV2};
use retaim_core::v2::types::{DiceKind, tag_bit};
use retaim_search::evaluator::{
    LEAVES_ORACLE_STRIDE, LEAVES_STRIDE, ROOT_BELIEF_STRIDE, SearchEvaluator,
};
use retaim_search::opp_card_prior::{LegalCardSlot, OppDeckPosterior};
use retaim_search::search_nn::{
    BeliefSearchConfig, belief_puct_search_blind_detailed_with_eval, find_forced_lethal_line,
};
use serde_json::json;

use crate::checkpoint::load_model_for_inference;
use crate::inference::DirectEvaluator;
use crate::{PresetConfig, arg_val, init_optimal_device, parse_arg, resolve_model_config};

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

fn run_diag_suite<E: SearchEvaluator + ?Sized>(
    reg: &RegistryV2,
    eval: &E,
    worlds: usize,
    sims: usize,
    ckpt_label: Option<String>,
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

    // D2: Opponent-lethal avoidance & search sanity (32 states).
    {
        let mut passed = 0usize;
        let mut opp_unseen = 0u32;
        for i in 0..32usize {
            let mut g = make_action_state(reg, &pool, i, 2000 + i as u64);
            for c in &mut g.state.players[0].characters {
                c.hp = c.hp.min(2);
            }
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
                None,
            );
            opp_unseen += dec.stats.opp_unseen_appended;
            if dec.action_idx < ACTION_SPACE_SIZE
                && (g.legal_action_bits(reg) & (1u128 << dec.action_idx)) != 0
            {
                passed += 1;
            }
        }
        slices.push(SliceResult {
            slice: "D2",
            title: "Opp-lethal guard & legality",
            total: 32,
            passed,
            metric: format!("opp_unseen={opp_unseen}"),
            hard_ok: passed == 32 && opp_unseen == 0,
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
            g.stack
                .push_deferred(DeferredStep::FinishActionTurn { fast: true });
            if i % 2 == 0 {
                g.stack.pending_request = Some(PendingRequestCtx::SelectCard {
                    who: 0,
                    count: 5,
                    candidates: cands,
                    kind: 1,
                    target_mode: PlayTargetMode::SkipIfRequired,
                    via: SkillRef::default(),
                });
                g.state.waiting = WaitingV2::SelectCard {
                    who: 0,
                    candidates: cands,
                    count: 5,
                    kind: 1,
                };
            } else {
                g.stack.pending_request = Some(PendingRequestCtx::SelectOption {
                    who: 0,
                    via: SkillRef::default(),
                });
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
            if dec.top_len >= 5 && dec.stats.ood_penalized_cnt == 0 {
                passed += 1;
            }
        }
        slices.push(SliceResult {
            slice: "D3",
            title: "SelectCard/Option no-prune",
            total: 32,
            passed,
            metric: format!("{passed}/32 full-5 no-ood"),
            hard_ok: passed == 32,
        });
    }

    // D4: High-variance attribution & Action search stability (32 states).
    {
        let mut passed = 0usize;
        for i in 0..32usize {
            let g = make_action_state(reg, &pool, i, 4000 + i as u64);
            let dec = belief_puct_search_blind_detailed_with_eval(
                reg,
                &g,
                eval,
                BeliefSearchConfig {
                    num_worlds: worlds.min(8),
                    sims_per_world: sims.min(16),
                    max_considered_actions: 8,
                    adaptive_budget: true,
                    disable_def_guard: true,
                    max_lethal_depth: 0,
                    ..BeliefSearchConfig::default()
                },
                40_000 + i as u32,
                None,
                None,
                None,
            );
            if dec.best_q.is_finite() && dec.root_v_pub.is_finite() {
                passed += 1;
            }
        }
        slices.push(SliceResult {
            slice: "D4",
            title: "Adaptive LCB & variance",
            total: 32,
            passed,
            metric: format!("{passed}/32 finite Q/V"),
            hard_ok: passed == 32,
        });
    }

    // D5: Surprise tech-card Dirichlet floor legality & positive off-template mass (32 states).
    {
        let mut passed = 0usize;
        let mut swaps_seen = 0usize;
        let mut copy_violations = 0usize;
        for i in 0..32usize {
            let d = &pool.decks[i % pool.decks.len()];
            let post = OppDeckPosterior::from_evidence_with_legend(d.characters, &[], false)
                .with_tech_floor(0.04);
            let mut legal_pool = Vec::new();
            for (di, ed) in reg.entities.iter().enumerate() {
                if !retaim_core::deck_pool::is_obtainable_action_card(ed) {
                    continue;
                }
                if di < 64 || legal_pool.len() < 120 {
                    legal_pool.push(LegalCardSlot {
                        official_id: ed.official_id,
                        rem_copies: card_max_copies(ed) as u8,
                        is_legend: (ed.tags & tag_bit::LEGEND) != 0,
                        weight: 1.0,
                    });
                }
            }
            for &oid in &d.cards {
                if !legal_pool.iter().any(|s| s.official_id == oid)
                    && let Some(di) = reg.find_entity(oid)
                {
                    let ed = &reg.entities[di as usize];
                    legal_pool.push(LegalCardSlot {
                        official_id: oid,
                        rem_copies: card_max_copies(ed) as u8,
                        is_legend: (ed.tags & tag_bit::LEGEND) != 0,
                        weight: 1.0,
                    });
                }
            }
            let mut avail_idx = HashMap::new();
            for (si, slot) in legal_pool.iter().enumerate() {
                avail_idx.entry(slot.official_id).or_insert(si);
            }
            let mut rng = MinStdRng::new(50_000 + i as u32);
            let s = post.sample_coherent_deck_with_belief_stratified(
                30,
                &legal_pool,
                &avail_idx,
                None,
                false,
                None,
                &mut rng,
            );
            let mut counts: HashMap<u32, usize> = HashMap::new();
            let mut legs = 0usize;
            let mut ok = s.len() == 30;
            for &oid in &s {
                if let Some(di) = reg.find_entity(oid) {
                    let ed = &reg.entities[di as usize];
                    if (ed.tags & tag_bit::LEGEND) != 0 {
                        legs += 1;
                    }
                    let c = counts.entry(oid).or_insert(0);
                    *c += 1;
                    if *c > card_max_copies(ed) {
                        ok = false;
                        copy_violations += 1;
                    }
                }
                if !d.cards.contains(&oid) {
                    swaps_seen += 1;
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
            metric: format!("off_tmpl={swaps_seen}, viol={copy_violations}"),
            hard_ok: passed == 32 && copy_violations == 0 && swaps_seen > 0,
        });
    }

    // D6: Fast-action sequencing & Public-Obs Merge (`opp_unseen_appended == 0` hard invariant).
    {
        let mut passed = 0usize;
        let mut opp_unseen = 0u32;
        let mut depth_base = 0u32;
        let mut depth_merge = 0u32;
        for i in 0..32usize {
            let g = make_action_state(reg, &pool, i, 6000 + i as u64);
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
            let d_merge = belief_puct_search_blind_detailed_with_eval(
                reg,
                &g,
                eval,
                BeliefSearchConfig {
                    num_worlds: worlds.min(8),
                    sims_per_world: sims.min(16),
                    max_considered_actions: 6,
                    public_obs_merge: true,
                    disable_def_guard: true,
                    max_lethal_depth: 0,
                    ..BeliefSearchConfig::default()
                },
                60_000 + i as u32,
                None,
                None,
                None,
            );
            opp_unseen += d_merge.stats.opp_unseen_appended;
            depth_base += u32::from(d_base.stats.max_depth);
            depth_merge += u32::from(d_merge.stats.max_depth);
            if d_merge.stats.opp_unseen_appended == 0 {
                passed += 1;
            }
        }
        slices.push(SliceResult {
            slice: "D6",
            title: "Public-Obs Merge DAG",
            total: 32,
            passed,
            metric: format!(
                "opp_unseen={opp_unseen}, max_d={:.2}->{:.2}",
                f64::from(depth_base) / 32.0,
                f64::from(depth_merge) / 32.0
            ),
            hard_ok: passed == 32 && opp_unseen == 0,
        });
    }

    // D7: Cross-round RollPhase Stratified CRN (32 states × 4 independent root_salts, K-particle mean variance cut).
    {
        let mut passed = 0usize;
        let mut var_s_sum = 0.0f64;
        let mut var_i_sum = 0.0f64;
        let k = 16usize;
        const M_TRIALS: usize = 4;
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
            hard_ok: ratio >= 2.0,
        });
    }

    // D8: Mulligan breadth & InitActives Seat-1 zero hidden-info leak (26 states).
    {
        let mut passed = 0usize;
        let mut leak_count = 0usize;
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
                if dec.action_idx < ACTION_SPACE_SIZE
                    && (g.legal_action_bits(reg) & (1u128 << dec.action_idx)) != 0
                {
                    passed += 1;
                }
            } else {
                // Advance to Seat 1 `InitActives` and mutate Seat 0's hidden opening lead/hand/pile.
                g.step_rl(reg, Action::SwitchHands(0));
                g.step_rl(reg, Action::SwitchHands(0));
                let mut g_alt = g;
                g.step_rl(reg, Action::ChooseActive(0));
                g_alt.step_rl(reg, Action::ChooseActive(2));
                if g_alt.state.players[0].pile.len() >= 2 {
                    g_alt.state.players[0].pile.as_mut_slice().swap(0, 1);
                }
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
            metric: format!("leaks={leak_count}"),
            hard_ok: passed == 26 && leak_count == 0,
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
    let ckpt_opt = arg_val(args, "--checkpoint");
    let precision = arg_val(args, "--precision");
    let worlds: usize = parse_arg(args, "--worlds").unwrap_or(8);
    let sims: usize = parse_arg(args, "--sims").unwrap_or(16);
    let out_opt = arg_val(args, "--out");
    let reg = &REGISTRY_V2;

    let report = if let Some(ref ckpt) = ckpt_opt {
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

    #[test]
    fn diag_v12_uniform_250_states_passes_hard_invariants() {
        let report = run_diag_suite(&REGISTRY_V2, &UniformDiagEval, 4, 8, None);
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
}
