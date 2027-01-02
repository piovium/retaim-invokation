// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Persistent line-delimited JSON-RPC stdio bot player for out-of-process cross-version
// paired-mirror Arena evaluation (e.g. v9 2448-dim vs v7_final 2436-dim).
//
// Protocol (superset of `crates/retaim-proto/examples/proto_stdio_bot.rs`):
//   -> {"op":"reset","who":0|1,"deck":{"characters":[u32;3],"cards":[u32;30]},"seed":u64?}
//   <- {"ok":true,"meta":{...}}
//   -> {"op":"notify","payload_b64":"..."}           (one-way, no reply)
//   -> {"op":"rpc","payload_b64":"..."}
//   <- {"response_b64":"...","chosen_idx":usize,"sub_target":u8,"mode":"...","v_pub":f32|null,...}
//   -> {"op":"quit"}                                  (clean exit 0; EOF also exits 0)
//
// CRITICAL: Never write logs or warmup banners to stdout; stdout carries JSON-RPC frames only.

use std::io::{self, BufRead, BufWriter, Write};
use std::time::{Duration, Instant};

use retaim_core::REGISTRY_V2;
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::encoder::{ACTOR_OBS_DIM, ENTITY_ID_BASE, MY_DECK_SLOTS, encode_my_deck_ids};
use retaim_core::v2::state::WaitingV2;
use retaim_proto::bridge::{
    ShadowSession, choose_heuristic_response, decode_notification_b64, decode_request_b64,
    encode_response_b64,
};
use retaim_proto::client::DeckPayload;
use retaim_proto::pb;
use retaim_search::generated_cli;
use retaim_search::search_nn::{
    BeliefSearchConfig, MatchEvalCache, OppDeckEvidence, SearchCarryover, SearchDecision,
    belief_puct_search_blind_detailed_with_eval_cache_and_carryover,
    choose_raw_tactical_action_with_sub_ev,
};
use serde_json::{Value, json};

#[cfg(feature = "burn-infer")]
use crate::checkpoint::load_model_for_inference;
use crate::checkpoint::{self, PresetConfig};
#[cfg(feature = "burn-infer")]
use crate::inference::DirectEvaluator;
use crate::inference::SearchEvaluator;
use crate::{arg_val, parse_arg, parse_search_cfg_with_defaults, validate_cli_flags};
#[cfg(feature = "burn-infer")]
use crate::{init_optimal_device, resolve_model_config};

const DEFAULT_MATCH_EVAL_CACHE_CAP: usize = 2048;

#[derive(Clone, Debug)]
struct StdioBotMeta {
    arch: String,
    checkpoint: Option<String>,
    obs_dim: usize,
    git_sha: String,
    search_sims: usize,
    search_worlds: usize,
    raw_tactical: bool,
    heuristic: bool,
    backend: String,
}

impl StdioBotMeta {
    fn to_json(&self) -> Value {
        json!({
            "arch": self.arch,
            "checkpoint": self.checkpoint,
            "obs_dim": self.obs_dim,
            "git_sha": self.git_sha,
            "search_sims": self.search_sims,
            "search_worlds": self.search_worlds,
            "raw_tactical": self.raw_tactical,
            "heuristic": self.heuristic,
            "backend": self.backend,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct StdioBotOpts {
    cli_seed: u64,
    raw_tactical: bool,
    heuristic: bool,
}

#[inline]
fn compile_time_backend() -> &'static str {
    if cfg!(all(feature = "native-metal", not(feature = "burn-infer"))) {
        "native-metal"
    } else if cfg!(feature = "metal") {
        "metal"
    } else if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(feature = "amx") {
        "amx"
    } else if cfg!(feature = "wgpu") {
        "wgpu"
    } else {
        "flex"
    }
}

#[inline]
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn derive_move_seed(cli_seed: u64, game_seed: u64, my_who: usize, rpc_count: usize) -> u32 {
    let mut h = splitmix64(cli_seed);
    h = splitmix64(h ^ game_seed);
    h = splitmix64(h ^ ((my_who as u64) << 32) ^ (rpc_count as u64));
    (h as u32).max(1)
}

#[inline]
fn value_to_p_win(v_pub: f32) -> f32 {
    (0.5 * (v_pub + 1.0)).clamp(0.0, 1.0)
}

/// Precompute sorted ascending `ENTITY_ID_BASE + def_idx` starting deck IDs from the unshuffled
/// `reset.deck.cards` list so `RetaimNetV9`'s R0 deck compiler stays populated even if
/// `view.shadow_game` is `None`.
pub(crate) fn build_fallback_my_deck_ids(deck: Option<&DeckPayload>) -> [i32; MY_DECK_SLOTS] {
    let mut out = [0i32; MY_DECK_SLOTS];
    let Some(d) = deck else {
        return out;
    };
    let mut n = 0usize;
    for &oid in &d.cards {
        if n >= MY_DECK_SLOTS {
            break;
        }
        if let Some(def_idx) = REGISTRY_V2.find_entity(oid) {
            out[n] = ENTITY_ID_BASE + i32::from(def_idx);
            n += 1;
        }
    }
    out[..n].sort_unstable();
    out
}

fn parse_deck_payload(v: &Value) -> Result<DeckPayload, String> {
    let chars_v = v
        .get("characters")
        .and_then(Value::as_array)
        .ok_or_else(|| "deck.characters must be an array".to_string())?;
    let cards_v = v
        .get("cards")
        .and_then(Value::as_array)
        .ok_or_else(|| "deck.cards must be an array".to_string())?;
    let mut characters = Vec::with_capacity(chars_v.len());
    for c in chars_v {
        let id = c
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .ok_or_else(|| format!("invalid character id in deck: {c}"))?;
        characters.push(id);
    }
    let mut cards = Vec::with_capacity(cards_v.len());
    for c in cards_v {
        let id = c
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .ok_or_else(|| format!("invalid card id in deck: {c}"))?;
        cards.push(id);
    }
    if characters.len() != 3 || cards.len() != 30 {
        return Err(format!(
            "expected 3 characters and 30 cards, got {} and {}",
            characters.len(),
            cards.len()
        ));
    }
    Ok(DeckPayload { characters, cards })
}

struct HeuristicEvaluator;

impl SearchEvaluator for HeuristicEvaluator {
    fn eval_root_with_belief(
        &self,
        _obs: &[f32],
        _tok: &[i32],
        _eq: &[i32],
        _mask: &[f32],
    ) -> Vec<f32> {
        unreachable!("heuristic stdio-bot never invokes SearchEvaluator")
    }

    fn eval_leaves(
        &self,
        _obs: &[f32],
        _tok: &[i32],
        _eq: &[i32],
        _mask: &[f32],
        _bsz: usize,
    ) -> Vec<f32> {
        unreachable!("heuristic stdio-bot never invokes SearchEvaluator")
    }

    fn eval_leaves_with_oracle(
        &self,
        _obs: &[f32],
        _tok: &[i32],
        _eq: &[i32],
        _priv_v: &[f32],
        _mask: &[f32],
        _bsz: usize,
    ) -> Vec<f32> {
        unreachable!("heuristic stdio-bot never invokes SearchEvaluator")
    }
}

struct GameState {
    my_who: usize,
    game_seed: u64,
    rpc_count: usize,
    session: ShadowSession,
    last_state: Option<pb::State>,
    match_eval_cache: MatchEvalCache,
    search_carryover: SearchCarryover,
    fallback_my_deck_ids: [i32; MY_DECK_SLOTS],
}

impl GameState {
    fn new(my_who: usize, own_deck: Option<DeckPayload>, game_seed: u64) -> Self {
        let fallback_my_deck_ids = build_fallback_my_deck_ids(own_deck.as_ref());
        Self {
            my_who,
            game_seed,
            rpc_count: 0,
            session: ShadowSession::new(my_who, own_deck),
            last_state: None,
            match_eval_cache: MatchEvalCache::with_capacity(DEFAULT_MATCH_EVAL_CACHE_CAP),
            search_carryover: SearchCarryover::default(),
            fallback_my_deck_ids,
        }
    }
}

#[inline]
fn write_reply(out: &mut impl Write, v: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *out, v).map_err(io::Error::other)?;
    out.write_all(b"\n")?;
    out.flush()
}

fn handle_rpc<E: SearchEvaluator + ?Sized>(
    gs: &mut GameState,
    eval: &E,
    search_cfg: Option<&BeliefSearchConfig>,
    opts: StdioBotOpts,
    req: &pb::Request,
) -> Value {
    let t0 = Instant::now();
    gs.rpc_count += 1;
    let my_who = gs.my_who;
    let Some(state) = gs.last_state.as_ref() else {
        panic!("stdio-bot received rpc before any notification carrying state");
    };

    gs.session.set_my_who(my_who);
    let view = gs
        .session
        .prepare_decision_with_schema(state, req, eval.schema_version());
    let is_select_card_prompt = matches!(
        req.request.as_ref(),
        Some(pb::request::Request::SelectCard(_))
    );
    let is_select_option_prompt = matches!(
        req.request.as_ref(),
        Some(pb::request::Request::SelectOption(_))
    );
    let is_select_prompt = is_select_card_prompt || is_select_option_prompt;
    let shadow_missing = view.shadow_game.is_none();
    let mask_drift =
        !is_select_prompt && view.shadow_game.is_some() && view.shadow_mask_bits != view.mask_bits;
    if mask_drift {
        eprintln!(
            "[stdio-bot mask-drift] who={my_who} rpc={} shadow={:#x} pb={:#x}",
            gs.rpc_count, view.shadow_mask_bits, view.mask_bits
        );
    }

    // Heuristic or empty-mask fail-safe (never call 0u128.trailing_zeros()).
    if opts.heuristic || view.mask_bits == 0 {
        let mode = if opts.heuristic {
            "heuristic"
        } else {
            "heuristic_empty"
        };
        let resp = choose_heuristic_response(state, my_who, req);
        let response_b64 = encode_response_b64(&resp);
        return json!({
            "response_b64": response_b64,
            "chosen_idx": Value::Null,
            "sub_target": 0,
            "mode": mode,
            "v_pub": Value::Null,
            "p_win": Value::Null,
            "best_q": Value::Null,
            "forced": view.mask_bits.count_ones() <= 1,
            "sims_used": 0,
            "unique_evals": 0,
            "carryover_hit": false,
            "tt_probes": 0,
            "tt_hits": 0,
            "na_st_mpc_fired": 0,
            "mask_drift": mask_drift,
            "shadow_missing": shadow_missing,
            "elapsed_ms": t0.elapsed().as_millis() as u64,
        });
    }

    let move_seed = derive_move_seed(opts.cli_seed, gs.game_seed, my_who, gs.rpc_count);
    let bool_mask = view.mask_bool;
    let mut search_dec: Option<SearchDecision> = None;

    let build_opp_evidence = |session: &ShadowSession| -> OppDeckEvidence {
        let (seen_initial_counts, hidden_initial_removed) = session.opp_seen_initial_counts();
        let known_hand_slots = session.opp_known_hand_slots(state);
        let min_known_dice = session.opp_min_known_dice(state);
        let legend_hint = session.opp_legend_hint(state);
        OppDeckEvidence {
            seen_initial_counts,
            hidden_initial_removed,
            known_hand_slots,
            min_known_dice,
            legend_hint,
        }
    };

    let search_choice = search_cfg.and_then(|scfg| {
        let shadow = view.shadow_game.as_ref()?;
        if is_select_prompt && view.shadow_mask_bits != view.mask_bits {
            return None;
        }
        if is_select_card_prompt {
            if !matches!(shadow.state.waiting, WaitingV2::SelectCard { .. })
                || shadow.stack.pending_request.is_none()
            {
                return None;
            }
        } else if is_select_option_prompt {
            if !matches!(shadow.state.waiting, WaitingV2::SelectOption { .. })
                || shadow.stack.pending_request.is_none()
            {
                return None;
            }
        } else if matches!(
            shadow.state.waiting,
            WaitingV2::SelectCard { .. } | WaitingV2::SelectOption { .. }
        ) {
            return None;
        }
        let deadline = scfg
            .deadline_ms
            .map(|ms| Instant::now() + Duration::from_millis(ms));
        let opp_evidence = build_opp_evidence(&gs.session);
        let dec = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
            &REGISTRY_V2,
            shadow,
            eval,
            scfg.clone(),
            move_seed,
            deadline,
            Some(view.mask_bits),
            Some(&opp_evidence),
            Some(&mut gs.match_eval_cache),
            Some(&mut gs.search_carryover),
        );
        if dec.top_len > 0 && dec.action_idx < ACTION_SPACE_SIZE && bool_mask[dec.action_idx] {
            search_dec = Some(dec);
            Some((dec.action_idx, dec.sub_target))
        } else {
            None
        }
    });

    let chosen_idx: usize;
    let chosen_sub_target: u8;
    let mode: &str;
    let mut v_pub_out: Option<f32> = None;
    let mut p_win_out: Option<f32> = None;
    let mut best_q_out: Option<f32> = None;
    let mut forced_out = false;
    let mut sims_used = 0usize;
    let mut unique_evals = 0usize;
    let mut carryover_hit = false;
    let mut tt_probes = 0u32;
    let mut tt_hits = 0u32;
    let mut na_st_mpc_fired = 0u32;

    if let Some((idx, sub)) = search_choice {
        let dec = search_dec.as_ref().expect("search_dec populated");
        chosen_idx = idx;
        chosen_sub_target = sub;
        sims_used = dec.sims_used;
        unique_evals = dec.unique_evals;
        carryover_hit = dec.stats.carryover_hit;
        tt_probes = dec.stats.intra_pid_tt_probes;
        tt_hits = dec.stats.intra_pid_tt_hits;
        na_st_mpc_fired = dec.stats.na_st_mpc_fired;
        if dec.best_q.is_finite() {
            best_q_out = Some(dec.best_q);
        }
        // Exclude synthetic lethal (1.0) and forced (0.0) values from calibration streams.
        if dec.unique_evals > 0 && dec.root_v_pub.is_finite() {
            v_pub_out = Some(dec.root_v_pub);
            p_win_out = Some(value_to_p_win(dec.root_v_pub));
        }
        mode = if dec.used_lethal {
            "lethal"
        } else if dec.unique_evals == 0 && !dec.used_lethal {
            forced_out = true;
            "forced"
        } else {
            "so_ismcts"
        };
    } else {
        // Option C2-safe 1-action fast path (never collapse multi-sub-target Action prompts).
        let is_action_req = matches!(req.request.as_ref(), Some(pb::request::Request::Action(_)));
        let safe_forced = view.mask_bits.count_ones() == 1
            && (is_select_prompt
                || !is_action_req
                || view
                    .shadow_game
                    .as_ref()
                    .is_some_and(|s| !s.has_multi_rl_target_action(&REGISTRY_V2, my_who as u8)));
        if safe_forced {
            chosen_idx = view.mask_bits.trailing_zeros() as usize;
            chosen_sub_target = 0;
            forced_out = true;
            mode = "forced";
        } else {
            let mut mask_f32 = [0.0f32; ACTION_SPACE_SIZE];
            for (dst, &ok) in mask_f32.iter_mut().zip(bool_mask.iter()) {
                *dst = if ok { 1.0 } else { 0.0 };
            }
            let md_buf = if let Some(shadow) = view.shadow_game.as_ref() {
                let mut buf = [0i32; MY_DECK_SLOTS];
                encode_my_deck_ids(shadow, &mut buf);
                buf
            } else {
                gs.fallback_my_deck_ids
            };
            let (lp_vec, val) = eval.eval_policy_and_value_deck(
                view.actor_obs.as_slice(),
                view.token_ids.as_slice(),
                view.char_equip_ids.as_slice(),
                Some(md_buf.as_slice()),
                mask_f32.as_slice(),
            );
            if opts.raw_tactical
                && !is_select_prompt
                && view.shadow_mask_bits == view.mask_bits
                && let Some(shadow) = view.shadow_game.as_ref()
            {
                let opp_ev = Some(build_opp_evidence(&gs.session));
                let (idx, sub, used) = choose_raw_tactical_action_with_sub_ev(
                    &REGISTRY_V2,
                    shadow,
                    my_who as u8,
                    view.mask_bits,
                    &lp_vec,
                    opp_ev.as_ref(),
                );
                if idx < ACTION_SPACE_SIZE && bool_mask[idx] {
                    chosen_idx = idx;
                    chosen_sub_target = sub;
                    mode = if used {
                        "raw_tactical"
                    } else if search_cfg.is_some() {
                        "policy_fallback"
                    } else {
                        "policy"
                    };
                } else {
                    chosen_idx = checkpoint::argmax_masked(&lp_vec, &mask_f32);
                    chosen_sub_target = 0;
                    mode = if search_cfg.is_some() {
                        "policy_fallback"
                    } else {
                        "policy"
                    };
                }
            } else {
                chosen_idx = checkpoint::argmax_masked(&lp_vec, &mask_f32);
                chosen_sub_target = 0;
                mode = if is_select_prompt {
                    "policy_select"
                } else if search_cfg.is_some() {
                    "policy_fallback"
                } else {
                    "policy"
                };
            }
            if !shadow_missing && view.mask_bits.count_ones() > 1 && val.is_finite() {
                v_pub_out = Some(val);
                p_win_out = Some(value_to_p_win(val));
            }
        }
    }

    // Build response first so exact paid `used_dice` from `dice_opt` is threaded into
    // `ShadowSession::prev_own_action_shadow` for chained mid-action continuations.
    let used_lethal = search_dec
        .as_ref()
        .is_some_and(|dec| dec.action_idx == chosen_idx && dec.used_lethal);
    let pv_followup =
        crate::extract_same_round_pv_followup(search_dec.as_ref(), chosen_idx, my_who);
    let resp = crate::build_live_pb_response_with_pv_sub_and_lethal(
        state,
        my_who,
        req,
        chosen_idx,
        chosen_sub_target,
        pv_followup,
        used_lethal,
    );
    let used_dice = retaim_proto::session::pb_response_used_dice(&resp);
    gs.session.observe_own_response_with_sub_and_dice(
        state,
        req,
        chosen_idx,
        chosen_sub_target,
        used_dice,
    );
    let response_b64 = encode_response_b64(&resp);

    json!({
        "response_b64": response_b64,
        "chosen_idx": chosen_idx,
        "sub_target": chosen_sub_target,
        "mode": mode,
        "v_pub": v_pub_out,
        "p_win": p_win_out,
        "best_q": best_q_out,
        "forced": forced_out,
        "sims_used": sims_used,
        "unique_evals": unique_evals,
        "carryover_hit": carryover_hit,
        "tt_probes": tt_probes,
        "tt_hits": tt_hits,
        "na_st_mpc_fired": na_st_mpc_fired,
        "mask_drift": mask_drift,
        "shadow_missing": shadow_missing,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
    })
}

fn run_stdio_loop<E: SearchEvaluator + ?Sized>(
    eval: &E,
    search_cfg: Option<&BeliefSearchConfig>,
    opts: StdioBotOpts,
    meta: &StdioBotMeta,
) {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut game_state: Option<GameState> = None;

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[stdio-bot] stdin read error: {e}");
                std::process::exit(1);
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = serde_json::from_str(trimmed)
            .unwrap_or_else(|e| panic!("stdio-bot invalid JSON message: {e}"));
        let op = msg
            .get("op")
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("stdio-bot message missing string field `op`"));

        match op {
            "reset" => {
                let who = msg
                    .get("who")
                    .and_then(Value::as_u64)
                    .map(|w| usize::from(w != 0))
                    .unwrap_or(0);
                let seed = msg
                    .get("seed")
                    .and_then(Value::as_u64)
                    .unwrap_or(opts.cli_seed);
                let deck_opt = match msg.get("deck") {
                    Some(dv) if !dv.is_null() => {
                        Some(parse_deck_payload(dv).unwrap_or_else(|e| panic!("bad deck: {e}")))
                    }
                    _ => None,
                };
                game_state = Some(GameState::new(who, deck_opt, seed));
                let reply = json!({
                    "ok": true,
                    "meta": meta.to_json(),
                });
                write_reply(&mut out, &reply).expect("stdio-bot write reset reply failed");
            }
            "notify" => {
                let gs = game_state
                    .as_mut()
                    .expect("stdio-bot received notify before reset");
                let b64 = msg
                    .get("payload_b64")
                    .and_then(Value::as_str)
                    .expect("notify missing payload_b64");
                let notif = decode_notification_b64(b64).expect("decode_notification_b64 failed");
                gs.session.observe_notification(&notif, gs.my_who);
                if let Some(st) = notif.state {
                    gs.last_state = Some(st);
                }
            }
            "rpc" => {
                let gs = game_state
                    .as_mut()
                    .expect("stdio-bot received rpc before reset");
                let b64 = msg
                    .get("payload_b64")
                    .and_then(Value::as_str)
                    .expect("rpc missing payload_b64");
                let req = decode_request_b64(b64).expect("decode_request_b64 failed");
                let reply = handle_rpc(gs, eval, search_cfg, opts, &req);
                write_reply(&mut out, &reply).expect("stdio-bot write rpc reply failed");
            }
            "quit" => {
                break;
            }
            other => {
                panic!("stdio-bot unknown op: `{other}`");
            }
        }
    }
}

pub fn run_stdio_bot_cli(sub_args: &[String]) {
    if crate::has_help_flag(sub_args) {
        println!(
            "Usage: retaim-ai stdio-bot [--checkpoint <path>] [--native-metal] [--heuristic] [--precision <f16|bf16|f32>] [--seed N] [--raw-tactical] [search flags...]"
        );
        return;
    }
    let mut val_flags = vec![
        "--preset",
        "--d-model",
        "--heads",
        "--layers",
        "--ffn-mult",
        "--actor-h3-blocks",
        "--critic-h3-blocks",
        "--checkpoint",
        "--precision",
        "--threads",
        "--c-puct",
        "--deadline-ms",
        "--seed",
    ];
    val_flags.extend_from_slice(generated_cli::SEARCH_VALUE_FLAGS);
    let mut bool_flags = vec![
        "--relu-sq",
        "--native-metal",
        "--heuristic",
        "--raw-tactical",
        "--legacy-search",
    ];
    bool_flags.extend_from_slice(generated_cli::SEARCH_BOOL_FLAGS);
    validate_cli_flags("stdio-bot", sub_args, &val_flags, &bool_flags);

    if let Some(threads) = parse_arg::<usize>(sub_args, "--threads") {
        if threads == 0 {
            panic!("stdio-bot --threads must be >= 1");
        }
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    }

    let heuristic = sub_args.iter().any(|a| a == "--heuristic");
    let raw_tactical = sub_args.iter().any(|a| a == "--raw-tactical");
    let legacy_search = sub_args.iter().any(|a| a == "--legacy-search");
    let native_metal = sub_args.iter().any(|a| a == "--native-metal");
    let cli_seed: u64 = parse_arg(sub_args, "--seed").unwrap_or(42);
    let c_puct: f32 =
        parse_arg(sub_args, "--c-puct").unwrap_or(BeliefSearchConfig::default().c_puct);
    let deadline_ms: Option<u64> = parse_arg::<u64>(sub_args, "--deadline-ms").filter(|&m| m > 0);
    let search_defaults = BeliefSearchConfig {
        num_worlds: 16,
        sims_per_world: 0,
        max_considered_actions: 16,
        c_puct,
        deadline_ms,
        blind_opp_deck: true,
        ..BeliefSearchConfig::default()
    };
    let mut parsed_search = parse_search_cfg_with_defaults(sub_args, search_defaults);
    if let Some(ref p) = parsed_search.mps_prior_path {
        retaim_search::mps_prior::validate_mps_prior_path(p).unwrap_or_else(|e| {
            eprintln!("[RetaimAI stdio-bot] {e}");
            std::process::exit(1);
        });
    } else if parsed_search.mps_prior_weight > 0.0 {
        retaim_search::mps_prior::validate_default_mps_prior().unwrap_or_else(|e| {
            eprintln!("[RetaimAI stdio-bot] {e}");
            std::process::exit(1);
        });
    }
    parsed_search.blind_opp_deck = true;
    if legacy_search {
        parsed_search.disable_m1_features();
    }
    let search_cfg = (parsed_search.sims_per_world > 0 && !heuristic).then_some(parsed_search);
    let opts = StdioBotOpts {
        cli_seed,
        raw_tactical,
        heuristic,
    };

    if heuristic {
        let meta = StdioBotMeta {
            arch: "heuristic".to_string(),
            checkpoint: None,
            obs_dim: ACTOR_OBS_DIM,
            git_sha: retaim_build_info::git_sha().to_string(),
            search_sims: 0,
            search_worlds: 0,
            raw_tactical: false,
            heuristic: true,
            backend: compile_time_backend().to_string(),
        };
        run_stdio_loop(&HeuristicEvaluator, None, opts, &meta);
        return;
    }

    let ckpt = arg_val(sub_args, "--checkpoint")
        .expect("stdio-bot requires --checkpoint <path> (or --heuristic)");
    let preset_cfg = match arg_val(sub_args, "--preset").as_deref() {
        Some(p) => PresetConfig::from_preset(p),
        None => PresetConfig::default(),
    };
    let precision_arg = arg_val(sub_args, "--precision");
    let search_sims = search_cfg.as_ref().map_or(0, |c| c.sims_per_world);
    let search_worlds = search_cfg.as_ref().map_or(0, |c| c.num_worlds);

    if native_metal {
        if let Some(p) = precision_arg.as_deref()
            && p != "f16"
        {
            panic!("stdio-bot --native-metal only supports fp16 (`--precision f16`), got `{p}`");
        }
        #[cfg(feature = "burn-infer")]
        let _ = resolve_model_config(
            &ckpt,
            parse_arg(sub_args, "--d-model"),
            parse_arg(sub_args, "--heads"),
            parse_arg(sub_args, "--layers"),
            sub_args.iter().any(|a| a == "--relu-sq"),
            parse_arg(sub_args, "--ffn-mult"),
            parse_arg(sub_args, "--actor-h3-blocks"),
            parse_arg(sub_args, "--critic-h3-blocks"),
            &preset_cfg,
        );
        #[cfg(not(any(feature = "metal", feature = "native-metal")))]
        {
            panic!(
                "stdio-bot --native-metal requires building retaim-ai with --no-default-features --features native-metal (or --features metal)"
            );
        }
        #[cfg(any(feature = "metal", feature = "native-metal"))]
        {
            let eval = retaim_infer_metal::MetalBatchEvaluator::from_file(&ckpt)
                .unwrap_or_else(|e| panic!("failed to load native Metal {ckpt}: {e}"));
            let meta = StdioBotMeta {
                arch: eval.metadata().arch,
                checkpoint: Some(ckpt),
                obs_dim: ACTOR_OBS_DIM,
                git_sha: retaim_build_info::git_sha().to_string(),
                search_sims,
                search_worlds,
                raw_tactical,
                heuristic: false,
                backend: "native-metal".to_string(),
            };
            // NEVER call warmup_native_metal here: it prints to stdout.
            run_stdio_loop(&eval, search_cfg.as_ref(), opts, &meta);
            return;
        }
    }

    #[cfg(feature = "burn-infer")]
    {
        let device = init_optimal_device();
        let net_cfg = resolve_model_config(
            &ckpt,
            parse_arg(sub_args, "--d-model"),
            parse_arg(sub_args, "--heads"),
            parse_arg(sub_args, "--layers"),
            sub_args.iter().any(|a| a == "--relu-sq"),
            parse_arg(sub_args, "--ffn-mult"),
            parse_arg(sub_args, "--actor-h3-blocks"),
            parse_arg(sub_args, "--critic-h3-blocks"),
            &preset_cfg,
        );
        let net = load_model_for_inference(&net_cfg, &ckpt, &device, precision_arg.as_deref());
        let eval = DirectEvaluator(&net, &device);
        let meta = StdioBotMeta {
            arch: net.arch_name().to_string(),
            checkpoint: Some(ckpt),
            obs_dim: ACTOR_OBS_DIM,
            git_sha: retaim_build_info::git_sha().to_string(),
            search_sims,
            search_worlds,
            raw_tactical,
            heuristic: false,
            backend: compile_time_backend().to_string(),
        };
        // NEVER call warmup_net_opts here: it prints to stdout.
        run_stdio_loop(&eval, search_cfg.as_ref(), opts, &meta);
    }
    #[cfg(not(feature = "burn-infer"))]
    {
        let _ = (&preset_cfg, &precision_arg, &search_cfg, opts);
        eprintln!(
            "[RetaimAI stdio-bot] Burn backend disabled in this native-metal build; pass --native-metal (or --heuristic) or rebuild with --features flex|amx|metal|cuda|wgpu."
        );
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MY_DECK_SLOTS, build_fallback_my_deck_ids, derive_move_seed, parse_deck_payload,
        value_to_p_win,
    };
    use retaim_core::REGISTRY_V2;
    use retaim_core::encoder::{ENTITY_ID_BASE, encode_my_deck_ids};
    use retaim_core::v2::game::GameV2;
    use retaim_core::v2::state::GameConfigV2;
    use retaim_proto::client::DeckPayload;
    use serde_json::json;

    #[test]
    fn fallback_my_deck_ids_matches_encode_my_deck_ids_order() {
        let mut chars = Vec::new();
        for c in REGISTRY_V2.characters {
            chars.push(c.official_id);
            if chars.len() == 3 {
                break;
            }
        }
        let mut cards = Vec::new();
        for e in REGISTRY_V2.entities {
            if e.kind == retaim_core::v2::types::EntityKind::EventCard {
                cards.push(e.official_id);
                if cards.len() == 30 {
                    break;
                }
            }
        }
        assert_eq!(chars.len(), 3);
        assert_eq!(cards.len(), 30);
        let mut rev_cards = cards.clone();
        rev_cards.reverse();
        let d0 = DeckPayload {
            characters: chars.clone(),
            cards: cards.clone(),
        };
        let d1 = DeckPayload {
            characters: chars.clone(),
            cards: rev_cards,
        };
        let a = build_fallback_my_deck_ids(Some(&d0));
        let b = build_fallback_my_deck_ids(Some(&d1));
        assert_eq!(a, b);
        assert!(a.iter().all(|&id| id >= ENTITY_ID_BASE));
        assert!(a.windows(2).all(|w| w[0] <= w[1]));

        let c_ids = [chars[0], chars[1], chars[2]];
        let g = GameV2::new_game(
            &REGISTRY_V2,
            c_ids,
            &cards,
            c_ids,
            &cards,
            GameConfigV2::default(),
            42,
        )
        .unwrap();
        let mut enc = [0i32; MY_DECK_SLOTS];
        encode_my_deck_ids(&g, &mut enc);
        assert_eq!(a, enc);
    }

    #[test]
    fn move_seed_and_p_win_helpers_behave_cleanly() {
        let s0 = derive_move_seed(42, 100, 0, 1);
        let s1 = derive_move_seed(42, 100, 1, 1);
        let s2 = derive_move_seed(42, 101, 0, 1);
        let s3 = derive_move_seed(42, 100, 0, 2);
        assert_ne!(s0, 0);
        assert_ne!(s0, s1);
        assert_ne!(s0, s2);
        assert_ne!(s0, s3);
        assert_eq!(s0, derive_move_seed(42, 100, 0, 1));

        assert!((value_to_p_win(-1.0) - 0.0).abs() < 1e-6);
        assert!((value_to_p_win(0.0) - 0.5).abs() < 1e-6);
        assert!((value_to_p_win(1.0) - 1.0).abs() < 1e-6);
        assert!((value_to_p_win(2.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn parse_deck_payload_validates_lengths() {
        let bad = json!({ "characters": [1, 2], "cards": [] });
        assert!(parse_deck_payload(&bad).is_err());
        let ok = json!({ "characters": [1101, 1201, 1301], "cards": vec![311101u32; 30] });
        let d = parse_deck_payload(&ok).unwrap();
        assert_eq!(d.characters.len(), 3);
        assert_eq!(d.cards.len(), 30);
    }
}
