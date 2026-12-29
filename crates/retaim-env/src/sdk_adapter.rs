// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Thin downstream adapter binding `retaim_core::GameV2` to `piovium/retaim-sdk`'s
// clean-room MIT traits (`GameKernel`, `ObserverEncoder`, `MatchSpawner`, `Determinizer`).
// Keeps GI's hot `RustBatchEnv`, `encoder.rs`, `rl_targets.rs`, and Burn/Metal serving untouched
// while giving `retaim-invokation` continuous cross-repo blind-invariance and SDK integration checks.

use std::sync::Arc;

use retaim_core::action::Action;
use retaim_core::deck_pool::DeckPool;
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, CONTEXT_TOKENS, CORE_TOKENS, GLOBAL_FEAT_DIM,
    NUM_ENTITY_TOKENS, PRIVILEGED_DIM, TOKEN_FEAT_DIM, VOCAB_SIZE, encode_actor_f32_mask_with_bits,
    encode_critic_priv, expand_bits_to_f32,
};
use retaim_core::generated_schema::ACTION_SPACE_SIZE;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::generated::registry::REGISTRY_V2;
use retaim_core::v2::state::{CardInst, GameConfigV2, MAX_HANDS, MAX_PILE, RngV2, WaitingV2};
use retaim_sdk_core::{
    Determinizer, GameKernel, MatchSpawner, ObsLayout, ObserverEncoder, SplitMix64, StepInfo,
    TurnMode,
};

const _: () = assert!(
    GLOBAL_FEAT_DIM + (CORE_TOKENS + CONTEXT_TOKENS) * TOKEN_FEAT_DIM == ACTOR_OBS_DIM,
    "GameV2 ObsLayout must match ACTOR_OBS_DIM exactly"
);

#[inline]
fn fnv_mix(h: &mut u64, v: u64) {
    *h ^= v;
    *h = h.wrapping_mul(0x0100_0000_01b3);
}

#[inline]
fn safe_minstd_seed(raw: u64) -> u32 {
    // Avoid `0`, `M = 2_147_483_647`, and `2*M` which absorb `minstd_rand` at zero.
    ((raw % 2_147_483_646) + 1) as u32
}

#[inline]
fn is_choose_active_wait(game: &GameV2) -> bool {
    matches!(game.state.waiting, WaitingV2::ChooseActive { .. })
}

/// Thin `retaim_sdk_core::GameKernel` wrapper around `GameV2` + `REGISTRY_V2`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GiSdkKernel;

impl GameKernel for GiSdkKernel {
    type State = GameV2;

    fn num_players(&self) -> u8 {
        2
    }

    fn turn_mode(&self) -> TurnMode {
        TurnMode::Alternating
    }

    fn action_space_size(&self) -> usize {
        ACTION_SPACE_SIZE
    }

    fn active_actors(&self, state: &Self::State) -> u8 {
        if self.is_terminal(state) {
            return 0;
        }
        match state.state.current_actor() {
            Some(who) => 1u8 << (who & 1),
            None => 0,
        }
    }

    fn is_terminal(&self, state: &Self::State) -> bool {
        state.state.is_terminal() || state.state.winner < 2
    }

    fn terminal_value(&self, state: &Self::State, perspective_player: u8) -> f32 {
        let p = perspective_player & 1;
        if state.state.winner == p {
            1.0
        } else if state.state.winner == (p ^ 1) {
            -1.0
        } else {
            0.0
        }
    }

    fn legal_mask_into(&self, state: &Self::State, player: u8, out_mask: &mut [f32]) -> usize {
        assert!(out_mask.len() >= ACTION_SPACE_SIZE);
        let dst: &mut [f32; ACTION_SPACE_SIZE] = (&mut out_mask[..ACTION_SPACE_SIZE])
            .try_into()
            .expect("action mask slice length");
        if self.is_terminal(state) || state.state.current_actor() != Some(player & 1) {
            dst.fill(0.0);
            return 0;
        }
        let bits = state.legal_action_bits(&REGISTRY_V2);
        expand_bits_to_f32(bits, dst);
        bits.count_ones() as usize
    }

    fn step_joint(&self, state: &mut Self::State, actions: [usize; 2], rng: &mut u64) -> StepInfo {
        if self.is_terminal(state) {
            return StepInfo::default();
        }
        let Some(actor) = state.state.current_actor() else {
            return StepInfo::default();
        };
        let bits = state.legal_action_bits(&REGISTRY_V2);
        if bits == 0 {
            return StepInfo {
                stochastic: false,
                truncated: true,
                reward: [0.0, 0.0],
            };
        }
        let mut s = SplitMix64::new(*rng);
        state.state.rng = RngV2::new_exact(safe_minstd_seed(s.next_u64()));
        *rng = s.next_u64();

        let requested = actions[(actor & 1) as usize];
        let chosen_idx = if requested < ACTION_SPACE_SIZE && ((bits >> requested) & 1) != 0 {
            requested
        } else {
            bits.trailing_zeros() as usize
        };
        let act = Action::from_index(chosen_idx, is_choose_active_wait(state))
            .unwrap_or(Action::DeclareEnd);
        let sub_target = if state.has_multi_rl_target_action(&REGISTRY_V2, actor) {
            let mut subs = [0u8; 4];
            let n_subs =
                state.legal_sub_targets_for_rl_action(&REGISTRY_V2, actor, chosen_idx, &mut subs);
            if n_subs > 1 {
                subs[(s.next_u64() as usize) % n_subs]
            } else if n_subs == 1 {
                subs[0]
            } else {
                0
            }
        } else {
            0
        };
        let _ = state.step_rl_sub(&REGISTRY_V2, act, sub_target);
        StepInfo {
            stochastic: true,
            truncated: false,
            reward: [0.0, 0.0],
        }
    }

    #[inline]
    fn clone_into(&self, src: &Self::State, dst: &mut Self::State) {
        src.clone_into(dst);
    }

    fn public_infoset_hash(&self, state: &Self::State, observer: u8) -> Option<u64> {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let obs = observer & 1;
        fnv_mix(&mut h, obs as u64);
        fnv_mix(&mut h, state.state.phase as u64);
        fnv_mix(&mut h, state.state.round as u64);
        fnv_mix(&mut h, state.state.winner as u64);
        fnv_mix(&mut h, state.state.current_actor().unwrap_or(255) as u64);
        if state.state.current_actor() == Some(obs) && !self.is_terminal(state) {
            let mut obs_f32 = [0.0f32; ACTOR_OBS_DIM];
            let mut tok_ids = [0i32; NUM_ENTITY_TOKENS];
            let mut equip_ids = [0i32; CHAR_EQUIP_SLOTS];
            let mut mask = [0.0f32; ACTION_SPACE_SIZE];
            let bits = state.legal_action_bits(&REGISTRY_V2);
            encode_actor_f32_mask_with_bits(
                &REGISTRY_V2,
                state,
                bits,
                &mut obs_f32,
                &mut tok_ids,
                &mut equip_ids,
                &mut mask,
            );
            for &v in &obs_f32 {
                fnv_mix(&mut h, v.to_bits() as u64);
            }
            for &t in &tok_ids {
                fnv_mix(&mut h, t as u64);
            }
            for &eq in &equip_ids {
                fnv_mix(&mut h, eq as u64);
            }
            fnv_mix(&mut h, bits as u64);
            fnv_mix(&mut h, (bits >> 64) as u64);
        }
        Some(h)
    }
}

/// Thin `retaim_sdk_core::ObserverEncoder` delegating directly to `retaim_core::encoder`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GiSdkEncoder;

impl GiSdkEncoder {
    pub const fn obs_layout() -> ObsLayout {
        ObsLayout {
            global_dim: GLOBAL_FEAT_DIM,
            core_tokens: CORE_TOKENS,
            ctx_tokens: CONTEXT_TOKENS,
            token_feat_dim: TOKEN_FEAT_DIM,
            vocab_size: VOCAB_SIZE,
            priv_dim: PRIVILEGED_DIM,
            action_dim: ACTION_SPACE_SIZE,
            belief_dim: 0,
        }
    }
}

impl ObserverEncoder<GiSdkKernel> for GiSdkEncoder {
    fn layout(&self) -> ObsLayout {
        Self::obs_layout()
    }

    fn encode_public(
        &self,
        game: &GiSdkKernel,
        state: &GameV2,
        observer: u8,
        obs_f32: &mut [f32],
        token_ids: &mut [i32],
        action_mask: &mut [f32],
    ) -> usize {
        assert!(obs_f32.len() >= ACTOR_OBS_DIM);
        assert!(token_ids.len() >= NUM_ENTITY_TOKENS);
        assert!(action_mask.len() >= ACTION_SPACE_SIZE);
        let obs = observer & 1;
        if game.is_terminal(state) || state.state.current_actor() != Some(obs) {
            obs_f32[..ACTOR_OBS_DIM].fill(0.0);
            token_ids[..NUM_ENTITY_TOKENS].fill(0);
            action_mask[..ACTION_SPACE_SIZE].fill(0.0);
            return 0;
        }
        let bits = state.legal_action_bits(&REGISTRY_V2);
        let actor_arr: &mut [f32; ACTOR_OBS_DIM] = (&mut obs_f32[..ACTOR_OBS_DIM])
            .try_into()
            .expect("actor obs slice length");
        let tok_arr: &mut [i32; NUM_ENTITY_TOKENS] = (&mut token_ids[..NUM_ENTITY_TOKENS])
            .try_into()
            .expect("token ids slice length");
        let mask_arr: &mut [f32; ACTION_SPACE_SIZE] = (&mut action_mask[..ACTION_SPACE_SIZE])
            .try_into()
            .expect("action mask slice length");
        let mut equip_ids = [0i32; CHAR_EQUIP_SLOTS];
        encode_actor_f32_mask_with_bits(
            &REGISTRY_V2,
            state,
            bits,
            actor_arr,
            tok_arr,
            &mut equip_ids,
            mask_arr,
        );
        bits.count_ones() as usize
    }

    fn encode_privileged(
        &self,
        game: &GiSdkKernel,
        state: &GameV2,
        observer: u8,
        priv_f32: &mut [f32],
    ) {
        assert!(priv_f32.len() >= PRIVILEGED_DIM);
        let dst: &mut [f32; PRIVILEGED_DIM] = (&mut priv_f32[..PRIVILEGED_DIM])
            .try_into()
            .expect("priv slice length");
        if game.is_terminal(state) || state.state.current_actor() != Some(observer & 1) {
            dst.fill(0.0);
            return;
        }
        encode_critic_priv(&REGISTRY_V2, &state.state, dst);
    }
}

/// Spawns deterministic `GameV2` matches from a shared `DeckPool`.
#[derive(Clone)]
pub struct GiSdkSpawner {
    pool: Arc<DeckPool>,
}

impl GiSdkSpawner {
    pub fn new(pool: Arc<DeckPool>) -> Self {
        Self { pool }
    }

    pub fn builtin_v73() -> Self {
        Self {
            pool: Arc::new(DeckPool::builtin_v73()),
        }
    }
}

impl MatchSpawner<GiSdkKernel> for GiSdkSpawner {
    fn spawn(&self, _game: &GiSdkKernel, seed: u64, slot_idx: usize, episode_idx: usize) -> GameV2 {
        let mut s = SplitMix64::new(
            seed ^ (slot_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (episode_idx as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9),
        );
        let deal_seed = safe_minstd_seed(s.next_u64());
        let decks = &self.pool.decks;
        assert!(!decks.is_empty(), "DeckPool must be non-empty");
        let i0 = (s.next_u64() as usize) % decks.len();
        let i1 = (s.next_u64() as usize) % decks.len();
        let d0 = &decks[i0];
        let d1 = &decks[i1];
        GameV2::new_game(
            &REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            deal_seed,
        )
        .expect("DeckPool entries must produce valid GameV2 states")
    }
}

#[inline]
fn canonical_card_key(c: &CardInst) -> (u16, u8, u8, u8, u8, [i32; 4]) {
    (
        c.def_idx,
        c.is_revealed as u8,
        c.entry_status as u8,
        c.not_initial as u8,
        c.uninit_vars as u8,
        c.vars,
    )
}

/// Canonicalized hidden-hand/pile determinizer matching `GameV2::determinize_for_observer`'s
/// pinning rules while sorting unpinned pools first so sampled particles are strictly invariant
/// to hidden opponent hand/pile permutation order (required by `assert_blind_invariance`).
///
/// NOTE: Intended for semi-blind SDK parity/regression tests (does not resample `p_opp.dice` or
/// unknown decks). Production live KOTH continues to use `retaim-search`'s Bayesian determinizer.
#[derive(Clone, Copy, Debug, Default)]
pub struct GiSdkDeterminizer;

impl Determinizer<GiSdkKernel> for GiSdkDeterminizer {
    type Evidence = ();

    fn sample_particles(
        &self,
        _game: &GiSdkKernel,
        public_state: &GameV2,
        observer: u8,
        _evidence: Option<&Self::Evidence>,
        k: usize,
        rng: &mut u64,
        out: &mut Vec<GameV2>,
    ) {
        out.clear();
        let mut s = SplitMix64::new(*rng);
        let opp = ((observer & 1) ^ 1) as usize;
        let me = (observer & 1) as usize;

        for _ in 0..k {
            let mut w = *public_state;
            let p_opp = &mut w.state.players[opp];
            let mut pool = [CardInst::default(); MAX_HANDS + MAX_PILE];
            let mut pool_n = 0usize;
            let mut hand_pinned = [false; MAX_HANDS];
            let mut pile_pinned = [false; MAX_PILE];
            for (i, &c) in p_opp.hands.as_slice().iter().enumerate() {
                let has_att = p_opp.attachments.iter().any(|a| a.host_uid == c.uid);
                let pinned = has_att || c.is_revealed;
                hand_pinned[i] = pinned;
                if !pinned {
                    pool[pool_n] = c;
                    pool_n += 1;
                }
            }
            for (i, &c) in p_opp.pile.as_slice().iter().enumerate() {
                let has_att = p_opp.attachments.iter().any(|a| a.host_uid == c.uid);
                pile_pinned[i] = has_att;
                if !has_att {
                    pool[pool_n] = c;
                    pool_n += 1;
                }
            }
            pool[..pool_n].sort_by_key(canonical_card_key);
            for i in (1..pool_n).rev() {
                let j = (s.next_u64() as usize) % (i + 1);
                pool.swap(i, j);
            }
            let mut cursor = 0usize;
            for (i, slot) in p_opp.hands.as_mut_slice().iter_mut().enumerate() {
                if !hand_pinned[i] {
                    *slot = pool[cursor];
                    cursor += 1;
                }
            }
            for (i, slot) in p_opp.pile.as_mut_slice().iter_mut().enumerate() {
                if !pile_pinned[i] {
                    *slot = pool[cursor];
                    cursor += 1;
                }
            }
            p_opp.listen_dirty = true;

            let my_pile = w.state.players[me].pile.as_mut_slice();
            my_pile.sort_by_key(canonical_card_key);
            for i in (1..my_pile.len()).rev() {
                let j = (s.next_u64() as usize) % (i + 1);
                my_pile.swap(i, j);
            }
            w.state.rng = RngV2::new_exact(safe_minstd_seed(s.next_u64()));
            out.push(w);
        }
        *rng = s.next_u64();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use retaim_core::rng::MinStdRng;
    use retaim_sdk_core::{BatchEnv, StepBuffers, assert_blind_invariance};
    use retaim_sdk_search::{EvalOutput, SearchEvaluator, SmMctsConfig, SmSoIsmcts};

    struct SimpleGiEvaluator;

    impl SearchEvaluator<GiSdkKernel> for SimpleGiEvaluator {
        fn evaluate(&self, game: &GiSdkKernel, state: &GameV2) -> EvalOutput {
            let mut p0_mask = [0.0f32; ACTION_SPACE_SIZE];
            let mut p1_mask = [0.0f32; ACTION_SPACE_SIZE];
            game.legal_mask_into(state, 0, &mut p0_mask);
            game.legal_mask_into(state, 1, &mut p1_mask);
            let hp = |seat: usize| -> f32 {
                state.state.players[seat]
                    .characters
                    .iter()
                    .map(|c| c.hp.max(0) as f32)
                    .sum()
            };
            let v0 = ((hp(0) - hp(1)) / 30.0).clamp(-0.95, 0.95);
            EvalOutput {
                p0_logits: p0_mask
                    .iter()
                    .map(|&m| if m > 0.5 { 0.0 } else { -1e9 })
                    .collect(),
                p1_logits: p1_mask
                    .iter()
                    .map(|&m| if m > 0.5 { 0.0 } else { -1e9 })
                    .collect(),
                v0,
            }
        }
    }

    #[test]
    fn gi_v2_sdk_blind_invariance() {
        let game = GiSdkKernel;
        let enc = GiSdkEncoder;
        let det = GiSdkDeterminizer;
        let spawner = GiSdkSpawner::builtin_v73();
        let mut rng = 0x2026_1229_cafe_babeu64;

        for i in 0..40 {
            let mut st = spawner.spawn(&game, 100 + i as u64, i, i / 5);
            let target_steps = (i % 18) + 1;
            for _ in 0..target_steps {
                if game.is_terminal(&st) {
                    break;
                }
                let actor = st.state.current_actor().unwrap_or(0);
                let mut mask = [0.0f32; ACTION_SPACE_SIZE];
                let n_legal = game.legal_mask_into(&st, actor, &mut mask);
                if n_legal == 0 {
                    break;
                }
                let pick = (rng as usize) % n_legal;
                let a = mask
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v > 0.5)
                    .nth(pick)
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                let mut pair = [0usize; 2];
                pair[actor as usize] = a;
                game.step_joint(&mut st, pair, &mut rng);
            }
            if game.is_terminal(&st) {
                continue;
            }
            let observer = st.state.current_actor().unwrap_or(0);
            assert_blind_invariance(
                &game,
                &enc,
                &det,
                &st,
                observer,
                None,
                |_g, s, seed| {
                    let mut p = *s;
                    let mut m_rng = MinStdRng::new(safe_minstd_seed(seed));
                    p.determinize_for_observer(observer, &mut m_rng);
                    p
                },
                rng ^ (i as u64),
            );
        }
    }

    #[test]
    fn gi_v2_sdk_batch_env_rollout() {
        let game = GiSdkKernel;
        let enc = GiSdkEncoder;
        let spawner = GiSdkSpawner::builtin_v73();
        let n_envs = 4;
        let mut env = BatchEnv::new(game, spawner, enc, n_envs, 2026);
        let mut bufs = StepBuffers::allocate(n_envs, &enc);
        env.observe_into(&mut bufs);
        let mut rng = SplitMix64::new(42);
        let mut actions = vec![0usize; n_envs * 2];

        for _ in 0..32 {
            assert!(bufs.obs_f32.iter().all(|v| v.is_finite()));
            for e in 0..n_envs {
                for seat in 0..2usize {
                    let active = bufs.active_mask[e * 2 + seat] > 0.5;
                    if !active {
                        actions[e * 2 + seat] = 0;
                        continue;
                    }
                    let base = (e * 2 + seat) * ACTION_SPACE_SIZE;
                    let row = &bufs.action_mask[base..base + ACTION_SPACE_SIZE];
                    let legal: Vec<usize> = row
                        .iter()
                        .enumerate()
                        .filter_map(|(a, &v)| (v > 0.5).then_some(a))
                        .collect();
                    assert!(
                        !legal.is_empty(),
                        "active env {e} seat {seat} has 0 legal actions"
                    );
                    actions[e * 2 + seat] = legal[(rng.next_u64() as usize) % legal.len()];
                }
            }
            env.step_into(&actions, &mut bufs);
        }
    }

    #[test]
    fn gi_v2_sdk_sm_so_ismcts_smoke() {
        let game = GiSdkKernel;
        let det = GiSdkDeterminizer;
        let spawner = GiSdkSpawner::builtin_v73();
        let eval = SimpleGiEvaluator;
        let cfg = SmMctsConfig {
            max_depth: 12,
            max_auto_steps: 4,
            ..SmMctsConfig::default()
        };
        let mut rng = 98765u64;
        let mut st = spawner.spawn(&game, 7, 0, 0);
        // Advance past SwitchHands into an active gameplay decision.
        for _ in 0..6 {
            if game.is_terminal(&st) {
                break;
            }
            let actor = st.state.current_actor().unwrap_or(0);
            let mut mask = [0.0f32; ACTION_SPACE_SIZE];
            game.legal_mask_into(&st, actor, &mut mask);
            let a = mask.iter().position(|&v| v > 0.5).unwrap_or(0);
            let mut pair = [0usize; 2];
            pair[actor as usize] = a;
            game.step_joint(&mut st, pair, &mut rng);
        }
        let observer = st.state.current_actor().unwrap_or(0);
        let (best_a, _probs, root_val) = SmSoIsmcts::search(
            &game, &det, &eval, &st, observer, None, 2, 8, &cfg, &mut rng,
        );
        let mut mask = [0.0f32; ACTION_SPACE_SIZE];
        game.legal_mask_into(&st, observer, &mut mask);
        assert!(
            mask[best_a] > 0.5,
            "search returned illegal action {best_a}"
        );
        assert!(
            root_val.is_finite(),
            "search returned non-finite value {root_val}"
        );
    }
}
