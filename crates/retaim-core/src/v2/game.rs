// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Exact 1:1 port of upstream `packages/core/src/game/game.ts` for the v2 GTS-compiled micro-kernel.
// Manages `GameStateV2` + stackless `ContStack`, phase transitions (`initHands`/`initActives`/
// `roll`/`action`/`end`/`gameEnd`), `legal_actions()`, listener-gated `modifyAction0..4` &
// `modifyRoll`, and `apply_injected_mutate` for Vitest trace replay.

use crate::fixed_vec::FixedVec;

use super::context::{
    CurrentEvent, CurrentEventRo, EngineCtx, FilterCtx, collect_all_skills_v2,
    eval_detailed_event_modify_action,
};
use super::defs::{BuiltinSkill, FoodMode, RegistryV2, skill_flag};
use super::events::{
    ContFrame, EventBatchV2, ModifyActionArg, ModifyRollArg, QueuedEventV2, SkillRef,
};
use super::generated::filters::run_compiled_filter;
use super::generated::hooks::{DEFAULT_FAST_OP_NUMS, FastOpNums, run_pure_modify_action};
use super::primitives::{
    compute_inserted_vars, effective_card_cost, ensure_listen_masks, get_var_raw,
    is_core_char_var_id, remove_entity_to_graveyard, strip_card_attachments, write_var_raw,
};
use super::query_rt::find_entity_info;
use super::resolver::{
    ContStack, DeferredStep, PendingRequestCtx, ResolverStep, apply_select_card_choice,
    build_listener_skill_ref, execute_play_card_body, find_replacement_skill,
    get_play_card_target_candidates, get_skill_target_candidates, initiative_skills_of_player,
    is_charged_plunging, is_skill_disabled, perform_reroll_dice, perform_switch_hands,
    resolve_skill_into_stack, run_switch_active_immediate, step_resolver_frame,
};
use super::state::{
    CardInst, CharInst, CoreActionV2, DicePoolV2, ExtensionsState, GameConfigV2, GameStateV2,
    MAX_CHARS, MAX_INITIAL_PILE, MAX_PILE, PlayerStateV2, RngV2, WaitingV2,
};
use super::types::{
    AreaKind, AuraKind, DefIdx, DetailedEvent, DiceKind, DisposeReason, EntityArea, EntityKind,
    EntryStatusKind, ExactCost, INVALID_DEF, INVALID_FILTER, INVALID_SKILL,
    InsufficientDiceBehavior, ListenTo, MODIFY_ACTION_BITS, OfficialId, PhaseKind, PlungingKind,
    SkillIdx, TriggerOn, Uid, tag_bit,
};

/// Legal action entry produced by `GameV2::legal_actions`, matching `ts/src/canonical.ts` 1:1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegalActionV2 {
    UseSkill {
        is_technique: bool,
        skill_slot: u8,
        skill_idx: SkillIdx,
        caller_uid: Uid,
        caller_def_idx: DefIdx,
        targets: [Uid; 2],
        target_len: u8,
        cost: ExactCost,
        is_fast: bool,
    },
    PlayCard {
        hand_idx: u8,
        card_uid: Uid,
        card_def_idx: DefIdx,
        play_skill: SkillIdx,
        targets: [Uid; 2],
        target_len: u8,
        will_be_effectless: bool,
        cost: ExactCost,
        is_fast: bool,
    },
    ElementalTuning {
        hand_idx: u8,
        card_uid: Uid,
        card_def_idx: DefIdx,
        target_dice: DiceKind,
        allow_tuning_any_dice: bool,
        cost: ExactCost,
        is_fast: bool,
    },
    SwitchActive {
        target_slot: u8,
        char_uid: Uid,
        char_def_idx: DefIdx,
        cost: ExactCost,
        is_fast: bool,
    },
    DeclareEnd {
        cost: ExactCost,
        is_fast: bool,
    },
}

impl Default for LegalActionV2 {
    #[inline(always)]
    fn default() -> Self {
        Self::DeclareEnd {
            cost: ExactCost::ZERO,
            is_fast: false,
        }
    }
}

/// Entity locator matching `CanonicalEntityLocator` in `ts/src/canonical.ts` for injected mutations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntityLocatorV2 {
    Character { who: u8, slot: u8 },
    CharEntity { who: u8, slot: u8, sub_slot: u8 },
    Hand { who: u8, slot: u8 },
    HandAttachment { who: u8, slot: u8, sub_slot: u8 },
    Pile { who: u8, slot: u8 },
    PileAttachment { who: u8, slot: u8, sub_slot: u8 },
    Summon { who: u8, slot: u8 },
    Support { who: u8, slot: u8 },
    CombatStatus { who: u8, slot: u8 },
}

/// External mutation injected directly by Vitest tests (`game.mutate(...)` in `capture_upstream.ts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InjectedMutationV2<'a> {
    ModifyEntityVar {
        target: EntityLocatorV2,
        var_name: &'a str,
        value: i32,
    },
    ResetDice {
        who: u8,
        dice: DicePoolV2,
    },
    SetPlayerFlag {
        who: u8,
        flag_name: &'a str,
        value: bool,
    },
    SetPlungingStatus {
        who: u8,
        value: PlungingKind,
    },
    SwitchActive {
        who: u8,
        slot: u8,
    },
    ChangePhase {
        phase: PhaseKind,
    },
    StepRound,
    SwitchTurn,
    SetWinner {
        winner: u8,
    },
    MutateExtensionIntPair {
        extension_id: OfficialId,
        field: &'a str,
        values: [u16; 2],
    },
    MutateExtensionBoolPair {
        extension_id: OfficialId,
        field: &'a str,
        values: [bool; 2],
    },
    MutateExtensionIdListPair {
        extension_id: OfficialId,
        field: &'a str,
        values: [&'a [u32]; 2],
    },
}

/// Complete v2 GTS-compiled game driver (zero heap allocations in the hot loop).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameV2 {
    pub state: GameStateV2,
    pub stack: ContStack,
    /// Per-player `alwaysOmni` override (defaults to `[config.always_omni; 2]`).
    pub always_omni_per_player: [bool; 2],
    /// Per-player `allowTuningAnyDice` flag matching upstream `PlayerConfig`.
    pub allow_tuning_any_dice: [bool; 2],
    /// Compact newest-first ring buffer of recent observable RL actions (not part of canonical state).
    pub history: super::rl::HistoryBuf,
    /// Search-only round-keyed roll RNG salt (always `None` in real simulation/parity/RL env).
    /// When `Some(salt)`, `enter_roll_phase` reseeds `state.rng` from `(salt, state.round)`
    /// after `modifyRoll` (preserving `fixed_dice`) and before rolling the 16 random dice.
    pub search_round_rng_salt: Option<u32>,
    /// Search-only stratified Binomial RollPhase CRN specification `(rank_in_k, k_particles, root_salt)`.
    /// Always `None` outside search (zero impact on RL/parity RNG).
    pub search_roll_stratify: Option<(u8, u8, u32)>,
    /// Transient latch tracking whether `self.history.entries[0]` is still resolving an Action.
    pub in_action_window: bool,
}

/// Draw `rand_cnt` dice with exact 1/8 uniform face marginals and Binomial-stratified useful-die
/// count (`{Omni, active_elem}` or `{Omni}`) across `k_particles` persistent search worlds.
#[allow(clippy::too_many_arguments)]
fn stratified_roll_dice(
    rng: &mut RngV2,
    active_elem: Option<DiceKind>,
    rand_cnt: usize,
    rank: u8,
    k_particles: u8,
    round: u16,
    who: u8,
    root_salt: u32,
) -> DicePoolV2 {
    let k = usize::from(k_particles.clamp(2, 64));
    let n = rand_cnt.min(16);
    // All `k` particles share the exact same `(root_salt, round, who)` permutation and jitter `u_0`.
    let seed = root_salt.wrapping_mul(0x9E37_79B1)
        ^ u32::from(round).wrapping_mul(0x85EB_CA77)
        ^ u32::from(who & 1).wrapping_mul(0xC2B2_AE35);
    let mut strata_rng = crate::rng::MinStdRng::new(seed.max(1));
    let mut perm = [0u8; 64];
    for (i, slot) in perm[..k].iter_mut().enumerate() {
        *slot = i as u8;
    }
    for i in (1..k).rev() {
        let j = strata_rng.next_bound(i + 1);
        perm.swap(i, j);
    }
    let r_who = usize::from(perm[usize::from(rank) % k]);
    let u0 = ((strata_rng.next_u32() as f64) / 2_147_483_647.0).clamp(0.0, 1.0 - 1e-12);
    let u = ((r_who as f64) + u0) / (k as f64);

    let p = if active_elem.is_some() {
        2.0f64 / 8.0
    } else {
        1.0f64 / 8.0
    };
    let q = 1.0f64 - p;
    let ratio = p / q;
    let mut pmf = q.powi(n as i32);
    let mut cdf = pmf;
    let mut k_useful = 0usize;
    while k_useful < n && u > cdf {
        k_useful += 1;
        pmf *= ((n - k_useful + 1) as f64 / (k_useful as f64)) * ratio;
        cdf += pmf;
    }

    let mut non_useful = [DiceKind::Cryo; 7];
    let mut n_non = 0usize;
    for e in 1..=7u8 {
        let dk = DiceKind::from_u8(e);
        if Some(dk) != active_elem {
            non_useful[n_non] = dk;
            n_non += 1;
        }
    }

    let mut out = DicePoolV2::EMPTY;
    for _ in 0..k_useful {
        let dk = if let Some(ae) = active_elem {
            if (rng.step() & 1) == 0 {
                DiceKind::OmniOrAligned
            } else {
                ae
            }
        } else {
            DiceKind::OmniOrAligned
        };
        out.add(dk, 1);
    }
    for _ in 0..(n - k_useful) {
        let idx = (rng.step() as usize) % n_non;
        out.add(non_useful[idx], 1);
    }
    out
}

impl GameV2 {
    /// Construct and initialize a new v2 match, dealing 5 cards per player and pausing
    /// at `WaitingV2::SwitchHands { who: 0 }`.
    pub fn new_game(
        reg: &RegistryV2,
        p0_chars: [OfficialId; MAX_CHARS],
        p0_cards: &[OfficialId],
        p1_chars: [OfficialId; MAX_CHARS],
        p1_cards: &[OfficialId],
        config: GameConfigV2,
        seed: u32,
    ) -> Result<Self, &'static str> {
        let mut state = GameStateV2 {
            players: [PlayerStateV2::default(), PlayerStateV2::default()],
            extensions: ExtensionsState {
                active_mask: if reg.extensions.len() >= 16 {
                    u16::MAX
                } else {
                    (1u16 << reg.extensions.len()) - 1
                },
                ..ExtensionsState::default()
            },
            config,
            rng: RngV2::new_exact(seed),
            next_uid: 0,
            phase: PhaseKind::InitHands,
            prev_phase: None,
            round: 0,
            current_turn: 0,
            round_first_player: 0,
            first_end_player: 255,
            public_played_buckets: [[0; 32]; 2],
            opp_pub: super::state::OppPublicTracker::new(),
            winner: 255,
            waiting: WaitingV2::SwitchHands { who: 0 },
            step_count: 0,
        };

        let decks = [(&p0_chars, p0_cards), (&p1_chars, p1_cards)];
        for (who_idx, &(char_ids, card_ids)) in decks.iter().enumerate() {
            let who = who_idx as u8;
            let mut deck_defs = FixedVec::<DefIdx, MAX_PILE>::new();
            for &cid in card_ids {
                let def_idx = reg.find_entity(cid).ok_or("unknown card official id")?;
                deck_defs.push(def_idx);
            }
            if !config.no_shuffle {
                state.rng.shuffle(deck_defs.as_mut_slice());
            }
            // Exact upstream `initPlayerState` (`game.ts:156-167`): move Legend cards to front (up to 5).
            let mut j = 0usize;
            for i in 0..deck_defs.len() {
                if j >= 5 {
                    break;
                }
                let def_idx = deck_defs.as_slice()[i];
                if (reg.entities[def_idx as usize].tags & tag_bit::LEGEND) != 0 {
                    deck_defs.as_mut_slice().swap(i, j);
                    j += 1;
                }
            }

            let mut chars = [CharInst::default(); MAX_CHARS];
            for (slot, &cid) in char_ids.iter().enumerate() {
                let def_idx = reg.find_char(cid).ok_or("unknown character official id")?;
                let cdef = &reg.characters[def_idx as usize];
                let uid = state.alloc_uid();
                let mut extra_vars = [0i32; 4];
                let mut extra_idx = 0usize;
                for vc in cdef.var_configs {
                    if !is_core_char_var_id(vc.var_id) && extra_idx < extra_vars.len() {
                        extra_vars[extra_idx] = vc.initial.clamp(vc.lower, vc.upper);
                        extra_idx += 1;
                    }
                }
                chars[slot] = CharInst {
                    uid,
                    def_idx,
                    entry_status: EntryStatusKind::Pending,
                    hp: cdef.max_health,
                    max_hp: cdef.max_health,
                    energy: 0,
                    max_energy: cdef.max_energy,
                    alive: true,
                    aura: AuraKind::None,
                    extra_vars,
                    entities: FixedVec::new(),
                };
            }

            let mut pile = FixedVec::<CardInst, MAX_PILE>::new();
            let mut initial_pile_defs = FixedVec::<DefIdx, MAX_INITIAL_PILE>::new();
            for &def_idx in deck_defs.iter() {
                let ed = &reg.entities[def_idx as usize];
                let uid = state.alloc_uid();
                let vars = compute_inserted_vars::<4>(ed.var_configs, None, &[], false);
                pile.push(CardInst {
                    uid,
                    def_idx,
                    entry_status: EntryStatusKind::Pending,
                    not_initial: false,
                    uninit_vars: false,
                    is_revealed: false,
                    vars,
                });
                if initial_pile_defs.len() < MAX_INITIAL_PILE {
                    initial_pile_defs.push(def_idx);
                }
            }

            state.players[who_idx] = PlayerStateV2 {
                who,
                active_char_uid: Uid::NONE,
                dice: DicePoolV2::EMPTY,
                listen_mask: 0,
                hand_pile_listen_mask: 0,
                listen_dirty: true,
                declared_end: false,
                has_defeated: false,
                can_charged: false,
                plunging: PlungingKind::None,
                legend_used: false,
                skip_next_turn: false,
                defeated_switching: false,
                initial_char_ids: *char_ids,
                characters: chars,
                combat_statuses: FixedVec::new(),
                summons: FixedVec::new(),
                supports: FixedVec::new(),
                hands: FixedVec::new(),
                pile,
                attachments: FixedVec::new(),
                removed_entities: FixedVec::new(),
                initial_pile_defs,
                round_skill_log: FixedVec::new(),
                phase_damage_log: FixedVec::new(),
                phase_reaction_log: FixedVec::new(),
            };
        }

        // Initial deal: draw `config.initial_hands_count` cards per player (`game.ts:610-612`).
        // Opening draw uses `imOps.drawCards` with `Settled` entry status (no `onSelfHandCardInserted`).
        let init_draw = usize::from(config.initial_hands_count);
        for who in 0..2u8 {
            let p = &mut state.players[who as usize];
            for _ in 0..init_draw {
                if p.pile.is_empty() || p.hands.len() >= super::state::MAX_HANDS {
                    break;
                }
                let mut card = p.pile.remove(0);
                card.entry_status = EntryStatusKind::Settled;
                let slot = p.hands.len();
                p.hands.push(card);
                state.opp_pub.on_hand_push(who, slot, 0);
            }
            if !state.players[who as usize].hands.is_empty() {
                state.opp_pub.init_slot0_slot[who as usize] = 0;
            }
            for c in state.players[who as usize].pile.iter_mut() {
                c.entry_status = EntryStatusKind::Settled;
            }
            state.players[who as usize].listen_dirty = true;
        }

        ensure_listen_masks(reg, &mut state);

        let mut stack = ContStack::new();
        stack.push_frame(ContFrame::InitHands { next_who: 1 });
        state.waiting = WaitingV2::SwitchHands { who: 0 };

        Ok(Self {
            state,
            stack,
            always_omni_per_player: [config.always_omni; 2],
            allow_tuning_any_dice: [false; 2],
            history: super::rl::HistoryBuf::new(),
            search_round_rng_salt: None,
            search_roll_stratify: None,
            in_action_window: false,
        })
    }

    /// Wrap an already-hydrated `GameStateV2` (e.g., for Vitest traces starting mid-game).
    pub fn from_raw_state(reg: &RegistryV2, mut state: GameStateV2) -> Self {
        state.players[0].listen_dirty = true;
        state.players[1].listen_dirty = true;
        ensure_listen_masks(reg, &mut state);
        let always_omni = state.config.always_omni;
        let mut game = Self {
            state,
            stack: ContStack::new(),
            always_omni_per_player: [always_omni; 2],
            allow_tuning_any_dice: [false; 2],
            history: super::rl::HistoryBuf::new(),
            search_round_rng_salt: None,
            search_roll_stratify: None,
            in_action_window: false,
        };
        match game.state.phase {
            PhaseKind::InitHands => {
                // Exact upstream `Game::initHands` (`game.ts:610-614`):
                // silently draw `initial_hands_count` cards per player (no `onEntrySettled` / `onDrawCard`)
                // before pausing for `switchHands`.
                let init_draw = usize::from(game.state.config.initial_hands_count);
                if init_draw > 0
                    && game.state.players[0].hands.is_empty()
                    && game.state.players[1].hands.is_empty()
                {
                    for who in 0..2u8 {
                        for _ in 0..init_draw {
                            let p = &mut game.state.players[who as usize];
                            if p.pile.is_empty() || p.hands.len() >= super::state::MAX_HANDS {
                                break;
                            }
                            let mut card = p.pile.remove(0);
                            card.entry_status = EntryStatusKind::Settled;
                            let slot = p.hands.len();
                            p.hands.push(card);
                            game.state.opp_pub.on_hand_push(who, slot, game.state.round);
                        }
                        if !game.state.players[who as usize].hands.is_empty() {
                            game.state.opp_pub.init_slot0_slot[who as usize] = 0;
                        }
                    }
                    game.state.players[0].listen_dirty = true;
                    game.state.players[1].listen_dirty = true;
                    ensure_listen_masks(reg, &mut game.state);
                }
                game.stack.push_frame(ContFrame::InitHands { next_who: 1 });
                game.state.waiting = WaitingV2::SwitchHands { who: 0 };
            }
            PhaseKind::InitActives => {
                game.stack.push_frame(ContFrame::InitActives {
                    chosen: [255, 255],
                    next_who: 1,
                });
                game.state.waiting = WaitingV2::ChooseActive {
                    who: 0,
                    is_init: true,
                };
            }
            PhaseKind::Roll => {
                game.enter_roll_phase(reg);
                game.drive_with_nums(reg, &DEFAULT_FAST_OP_NUMS);
            }
            PhaseKind::Action => {
                game.enter_action_phase_with_nums(reg, &DEFAULT_FAST_OP_NUMS);
                game.drive_with_nums(reg, &DEFAULT_FAST_OP_NUMS);
            }
            PhaseKind::End => {
                game.stack.push_frame(ContFrame::EndPhase { step: 0 });
                game.drive_with_nums(reg, &DEFAULT_FAST_OP_NUMS);
            }
            PhaseKind::GameEnd => {
                game.state.waiting = WaitingV2::GameOver;
            }
        }
        game
    }

    /// Construct a continuation shadow paused inside an `OnActionPhase` or `OnBeforeAction`
    /// phase-entry trigger (preserving the real `ContStack` and `PendingRequestCtx`).
    pub fn from_phase_trigger_shadow(
        reg: &RegistryV2,
        mut state: GameStateV2,
        trigger: TriggerOn,
        who: u8,
    ) -> Self {
        let who = who & 1;
        state.phase = PhaseKind::Action;
        state.current_turn = who;
        state.players[0].listen_dirty = true;
        state.players[1].listen_dirty = true;
        ensure_listen_masks(reg, &mut state);
        let always_omni = state.config.always_omni;
        let mut game = Self {
            state,
            stack: ContStack::new(),
            always_omni_per_player: [always_omni; 2],
            allow_tuning_any_dice: [false; 2],
            history: super::rl::HistoryBuf::new(),
            search_round_rng_salt: None,
            search_roll_stratify: None,
            in_action_window: false,
        };
        match trigger {
            TriggerOn::OnActionPhase => {
                game.state.prev_phase = Some(PhaseKind::Roll);
                game.stack.push_deferred(DeferredStep::EnterActionTurn);
                game.stack.push_single_event(QueuedEventV2::SimplePhase {
                    trigger: TriggerOn::OnActionPhase,
                    who,
                });
            }
            TriggerOn::OnBeforeAction => {
                game.stack
                    .push_deferred(DeferredStep::AfterBeforeAction { who });
                game.stack.push_single_event(QueuedEventV2::SimplePhase {
                    trigger: TriggerOn::OnBeforeAction,
                    who,
                });
            }
            other => {
                game.stack.push_single_event(QueuedEventV2::SimplePhase {
                    trigger: other,
                    who,
                });
            }
        }
        game.drive_with_nums(reg, &DEFAULT_FAST_OP_NUMS);
        game
    }

    /// Wrap a reconstructed live-server shadow `GameStateV2` aligned strictly to `waiting`
    /// WITHOUT re-running phase-entry hooks (`enter_roll_phase` / `enter_action_phase`) that
    /// would overwrite actual server-rolled dice or emit duplicate round-begin triggers.
    pub fn from_shadow_state(reg: &RegistryV2, state: GameStateV2, waiting: WaitingV2) -> Self {
        Self::from_shadow_state_with_fast(reg, state, waiting, false)
    }

    /// Variant of [`Self::from_shadow_state`] preserving whether the initiating action that
    /// triggered a mid-Action `ChooseActive` defeat was a fast action (`FinishActionTurn { fast }`).
    pub fn from_shadow_state_with_fast(
        reg: &RegistryV2,
        mut state: GameStateV2,
        waiting: WaitingV2,
        choose_active_fast: bool,
    ) -> Self {
        state.players[0].listen_dirty = true;
        state.players[1].listen_dirty = true;
        ensure_listen_masks(reg, &mut state);
        let always_omni = state.config.always_omni;
        let mut game = Self {
            state,
            stack: ContStack::new(),
            always_omni_per_player: [always_omni; 2],
            allow_tuning_any_dice: [false; 2],
            history: super::rl::HistoryBuf::new(),
            search_round_rng_salt: None,
            search_roll_stratify: None,
            in_action_window: false,
        };
        game.state.waiting = waiting;
        match waiting {
            WaitingV2::SwitchHands { who } => {
                if game.state.phase == PhaseKind::InitHands {
                    game.stack.push_frame(ContFrame::InitHands {
                        next_who: who.saturating_add(1),
                    });
                } else {
                    game.stack
                        .push_deferred(DeferredStep::FinishActionTurn { fast: true });
                    game.stack.pending_request = Some(PendingRequestCtx::SwitchHands { who });
                }
            }
            WaitingV2::ChooseActive { who, is_init: true } => {
                if who == 0 {
                    game.stack.push_frame(ContFrame::InitActives {
                        chosen: [255, 255],
                        next_who: 1,
                    });
                } else if let Some(p0_slot) = game.state.players[0].active_slot() {
                    game.stack.push_frame(ContFrame::InitActives {
                        chosen: [p0_slot as u8, 255],
                        next_who: 2,
                    });
                } else {
                    game.stack.push_frame(ContFrame::InitActives {
                        chosen: [255, 255],
                        next_who: 0,
                    });
                }
            }
            WaitingV2::ChooseActive {
                who,
                is_init: false,
            } => {
                let mut pending_mask = 1u8 << who;
                game.state.players[who as usize].defeated_switching = true;
                let opp = (who ^ 1) as usize;
                let opp_active_dead = game.state.players[opp]
                    .active_slot()
                    .is_some_and(|s| !game.state.players[opp].characters[s].alive);
                if opp_active_dead && game.state.players[opp].alive_count() > 0 {
                    game.state.players[opp].defeated_switching = true;
                    pending_mask |= 1u8 << opp;
                }
                match game.state.phase {
                    PhaseKind::End => {
                        game.stack.push_frame(ContFrame::EndPhase { step: 1 });
                    }
                    PhaseKind::Roll => {
                        game.stack.push_deferred(DeferredStep::AfterRoundBegin);
                    }
                    _ => {
                        game.stack.push_deferred(DeferredStep::FinishActionTurn {
                            fast: choose_active_fast,
                        });
                    }
                }
                game.stack.push_frame(ContFrame::PostSkillDefeated {
                    caused_defeat: true,
                    saved_flags: 0,
                    pending_mask,
                    chosen_slot: [255, 255],
                });
            }
            WaitingV2::RerollDice { who, remaining } => {
                if game.state.phase == PhaseKind::Roll {
                    game.stack.push_frame(ContFrame::RollPhase {
                        next_who: who.saturating_add(1),
                        rerolls_left: if who == 0 {
                            [remaining, 1]
                        } else {
                            [0, remaining]
                        },
                    });
                } else {
                    game.stack
                        .push_deferred(DeferredStep::FinishActionTurn { fast: true });
                    game.stack.pending_request = Some(PendingRequestCtx::Reroll { who, remaining });
                }
            }
            WaitingV2::Action { .. }
            | WaitingV2::SelectCard { .. }
            | WaitingV2::SelectOption { .. }
            | WaitingV2::GameOver => {}
        }
        game
    }

    /// Advance the game by applying one player action corresponding to `self.state.waiting`.
    pub fn step(&mut self, reg: &RegistryV2, action: CoreActionV2) -> Result<(), &'static str> {
        self.step_with_nums(reg, &DEFAULT_FAST_OP_NUMS, action)
    }

    /// Advance the game by applying one player action under a caller-supplied `FastOpNums` override table.
    pub fn step_with_nums(
        &mut self,
        reg: &RegistryV2,
        nums: &FastOpNums,
        action: CoreActionV2,
    ) -> Result<(), &'static str> {
        if self.state.is_terminal() {
            return Err("game has ended");
        }

        match (self.state.waiting, action) {
            (WaitingV2::GameOver, _) => Err("game has ended"),

            (WaitingV2::SwitchHands { who }, CoreActionV2::SwitchHands { mask }) => {
                if let Some(PendingRequestCtx::SwitchHands { who: req_who }) =
                    self.stack.pending_request
                {
                    if req_who != who {
                        return Err("switchHands actor mismatch");
                    }
                    self.stack.pending_request = None;
                    perform_switch_hands(&mut self.state, who, mask, true);
                    self.drive_with_nums(reg, nums);
                    return Ok(());
                }
                perform_switch_hands(&mut self.state, who, mask, false);
                if self.state.phase == PhaseKind::InitHands {
                    self.state.opp_pub.init_mulligan_count[who as usize] =
                        (mask & 0x1F).count_ones() as u8;
                }
                if let Some(ContFrame::InitHands { next_who }) = self.stack.pop_frame() {
                    if next_who < 2 {
                        self.stack.push_frame(ContFrame::InitHands {
                            next_who: next_who + 1,
                        });
                        self.state.waiting = WaitingV2::SwitchHands { who: next_who };
                    } else {
                        self.change_phase(PhaseKind::InitActives);
                        self.stack.push_frame(ContFrame::InitActives {
                            chosen: [255, 255],
                            next_who: 1,
                        });
                        self.state.waiting = WaitingV2::ChooseActive {
                            who: 0,
                            is_init: true,
                        };
                    }
                }
                Ok(())
            }

            (WaitingV2::ChooseActive { who, is_init }, CoreActionV2::ChooseActive { slot }) => {
                if (slot as usize) >= MAX_CHARS {
                    return Err("character slot out of range");
                }
                let p = &self.state.players[who as usize];
                let ch = &p.characters[slot as usize];
                if !ch.alive || (!is_init && ch.uid == p.active_char_uid) {
                    return Err("invalid chooseActive target");
                }
                if is_init {
                    if let Some(ContFrame::InitActives { mut chosen, .. }) = self.stack.pop_frame()
                    {
                        chosen[who as usize] = slot;
                        let next_pending = if chosen[0] == 255 {
                            0
                        } else if chosen[1] == 255 {
                            1
                        } else {
                            2
                        };
                        if next_pending < 2 {
                            self.stack.push_frame(ContFrame::InitActives {
                                chosen,
                                next_who: next_pending,
                            });
                            self.state.waiting = WaitingV2::ChooseActive {
                                who: next_pending,
                                is_init: true,
                            };
                        } else {
                            let c0_slot = if (chosen[0] as usize) < MAX_CHARS {
                                chosen[0] as usize
                            } else {
                                self.state.players[0]
                                    .characters
                                    .iter()
                                    .position(|c| c.alive)
                                    .unwrap_or(0)
                            };
                            let c0_uid = self.state.players[0].characters[c0_slot].uid;
                            let c1_slot = if (chosen[1] as usize) < MAX_CHARS {
                                chosen[1]
                            } else {
                                self.state.players[1]
                                    .characters
                                    .iter()
                                    .position(|c| c.alive)
                                    .unwrap_or(0) as u8
                            };
                            self.stack
                                .push_deferred(DeferredStep::AfterInitActivesSwitch);
                            self.stack
                                .push_deferred(DeferredStep::SwitchActiveImmediate {
                                    who: 1,
                                    slot: c1_slot,
                                    fast: None,
                                });
                            let mut batch: Option<EventBatchV2> = None;
                            run_switch_active_immediate(
                                reg,
                                nums,
                                &mut self.state,
                                &mut self.stack,
                                &mut batch,
                                0,
                                c0_uid,
                                None,
                            );
                            self.drive_with_nums(reg, nums);
                        }
                    }
                } else {
                    if let Some(ContFrame::PostSkillDefeated {
                        pending_mask,
                        chosen_slot,
                        ..
                    }) = self.stack.top_frame_mut()
                    {
                        chosen_slot[who as usize] = slot;
                        *pending_mask &= !(1u8 << who);
                    }
                    self.drive_with_nums(reg, nums);
                }
                Ok(())
            }

            (WaitingV2::RerollDice { who, remaining }, CoreActionV2::RerollDice { reroll }) => {
                if let Some(PendingRequestCtx::Reroll {
                    who: req_who,
                    remaining: req_rem,
                }) = self.stack.pending_request
                {
                    if req_who != who {
                        return Err("reroll actor mismatch");
                    }
                    let did_reroll = perform_reroll_dice(&mut self.state, who, reroll);
                    let next_rem = req_rem.saturating_sub(1);
                    if did_reroll && next_rem > 0 {
                        self.stack.pending_request = Some(PendingRequestCtx::Reroll {
                            who,
                            remaining: next_rem,
                        });
                        self.state.waiting = WaitingV2::RerollDice {
                            who,
                            remaining: next_rem,
                        };
                    } else {
                        self.stack.pending_request = None;
                        self.drive_with_nums(reg, nums);
                    }
                    return Ok(());
                }

                let did_reroll = perform_reroll_dice(&mut self.state, who, reroll);
                let next_rem = if did_reroll {
                    remaining.saturating_sub(1)
                } else {
                    0
                };
                if let Some(ContFrame::RollPhase {
                    mut rerolls_left, ..
                }) = self.stack.pop_frame()
                {
                    rerolls_left[who as usize] = next_rem;
                    let opp = who ^ 1;
                    let next_actor = if rerolls_left[opp as usize] > 0 {
                        Some(opp)
                    } else if rerolls_left[who as usize] > 0 {
                        Some(who)
                    } else {
                        None
                    };
                    if let Some(na) = next_actor {
                        self.stack.push_frame(ContFrame::RollPhase {
                            next_who: na + 1,
                            rerolls_left,
                        });
                        self.state.waiting = WaitingV2::RerollDice {
                            who: na,
                            remaining: rerolls_left[na as usize],
                        };
                    } else {
                        self.change_phase(PhaseKind::Action);
                        self.enter_action_phase_with_nums(reg, nums);
                        self.drive_with_nums(reg, nums);
                    }
                }
                Ok(())
            }

            (
                WaitingV2::SelectCard { who, count, .. },
                CoreActionV2::SelectCard { candidate_idx },
            ) => {
                let Some(PendingRequestCtx::SelectCard {
                    who: req_who,
                    count: req_count,
                    candidates,
                    kind,
                    target_mode,
                    via,
                }) = self.stack.pending_request
                else {
                    return Err("no pending selectCard request");
                };
                if req_who != who || candidate_idx >= count || candidate_idx >= req_count {
                    return Err("invalid selectCard choice");
                }
                self.stack.pending_request = None;
                let chosen_def = candidates[candidate_idx as usize];
                apply_select_card_choice(
                    reg,
                    nums,
                    &mut self.state,
                    &mut self.stack,
                    who,
                    chosen_def,
                    kind,
                    target_mode,
                    via,
                );
                self.drive_with_nums(reg, nums);
                Ok(())
            }

            (WaitingV2::SelectOption { who, count }, CoreActionV2::SelectOption { option_idx }) => {
                let Some(PendingRequestCtx::SelectOption { who: req_who, via }) =
                    self.stack.pending_request
                else {
                    return Err("no pending selectOption request");
                };
                if req_who != who || option_idx >= count {
                    return Err("invalid selectOption choice");
                }
                self.stack.pending_request = None;
                self.stack
                    .push_single_event(QueuedEventV2::SelectOptionDone {
                        who,
                        chosen_idx: option_idx,
                        via,
                    });
                self.drive_with_nums(reg, nums);
                Ok(())
            }

            (WaitingV2::Action { who }, act) => {
                self.state.step_count = self.state.step_count.saturating_add(1);
                self.execute_player_action_with_nums(reg, nums, who, act)?;
                self.drive_with_nums(reg, nums);
                Ok(())
            }

            _ => Err("action does not match current waiting prompt"),
        }
    }

    /// Fast search-branch copy into a pre-allocated `dst`: copies `GameStateV2` + active prefix
    /// of `ContStack` only (~9.5 KiB instead of 31.6 KiB at `WaitingV2::Action`, zero `unsafe`).
    #[inline]
    pub fn clone_into(&self, dst: &mut Self) {
        self.state.copy_active_into(&mut dst.state);
        self.stack.copy_active_into(&mut dst.stack);
        dst.always_omni_per_player = self.always_omni_per_player;
        dst.allow_tuning_any_dice = self.allow_tuning_any_dice;
        dst.history = self.history;
        dst.search_round_rng_salt = self.search_round_rng_salt;
        dst.search_roll_stratify = self.search_roll_stratify;
        dst.in_action_window = self.in_action_window;
    }

    /// Compute all legal actions for the active player when `self.state.waiting == WaitingV2::Action`,
    /// in exact upstream `Game::availableActions` order (`game.ts:1002-1203`).
    pub fn legal_actions(&self, reg: &RegistryV2) -> Vec<LegalActionV2> {
        let mut buf = FixedVec::<LegalActionV2, 128>::new();
        self.legal_actions_into(reg, &mut buf);
        buf.as_slice().to_vec()
    }

    /// Zero-allocation stack version of `legal_actions`, writing directly into `out`.
    pub fn legal_actions_into(&self, reg: &RegistryV2, out: &mut FixedVec<LegalActionV2, 128>) {
        self.legal_actions_into_with_nums(reg, &DEFAULT_FAST_OP_NUMS, out);
    }

    /// Zero-allocation stack version of `legal_actions` evaluated under a caller-supplied `FastOpNums` table.
    pub fn legal_actions_into_with_nums(
        &self,
        reg: &RegistryV2,
        nums: &FastOpNums,
        out: &mut FixedVec<LegalActionV2, 128>,
    ) {
        out.clear();
        let WaitingV2::Action { who } = self.state.waiting else {
            return;
        };
        let p = &self.state.players[who as usize];
        let Some(act_slot) = p.active_slot() else {
            return;
        };
        let active_ch = &p.characters[act_slot];
        let useful_mask = p.useful_elem_mask(reg);
        let mod_cache = ModifyActionCache::build(reg, &self.state);
        let mut mod_scratch: Option<GameStateV2> = None;

        // 1. Initiative Skills (Techniques BEFORE innate skills, matching `initiativeSkillsOfPlayer`).
        let skill_disabled = is_skill_disabled(reg, active_ch);
        if !skill_disabled {
            let mut tech_slot = 0u8;
            let mut innate_slot = 0u8;
            let skills = initiative_skills_of_player(reg, &self.state, who, false);
            for &(caller_uid, caller_def_idx, skill_idx, is_technique) in skills.iter() {
                let slot = if is_technique {
                    let s = tech_slot;
                    tech_slot += 1;
                    s
                } else {
                    let s = innate_slot;
                    innate_slot += 1;
                    s
                };
                let sk = &reg.skills[skill_idx as usize];
                let Some(ic) = sk.init_cfg else {
                    continue;
                };
                let caller_area = EntityArea {
                    who,
                    kind: AreaKind::Characters,
                    host_uid: if is_technique {
                        active_ch.uid
                    } else {
                        Uid::NONE
                    },
                };
                let skill_ref = SkillRef {
                    caller_uid,
                    caller_area,
                    caller_def_idx,
                    skill_idx,
                    owner_kind: sk.owner_kind,
                    skill_kind: sk.skill_kind,
                    ..SkillRef::default()
                };
                let (is_charged, is_plunging) =
                    is_charged_plunging(reg, &self.state, who, skill_idx, PlungingKind::Eligible);
                let candidates = get_skill_target_candidates(reg, &self.state, who, skill_idx);
                for &(targets, target_len) in candidates.iter() {
                    if !eval_filter_readonly(
                        reg,
                        &self.state,
                        skill_ref,
                        who,
                        targets,
                        target_len,
                        is_charged,
                        is_plunging,
                    ) {
                        continue;
                    }
                    let action_kind = if is_technique { 3 } else { 2 };
                    let (cost, is_fast) = if let Some(ref cache) = mod_cache
                        && cache.may_match(who, action_kind)
                    {
                        let target_uid = if target_len > 0 {
                            targets[0]
                        } else {
                            Uid::NONE
                        };
                        let target_area = find_entity_info(reg, &self.state, target_uid)
                            .map_or(EntityArea::NONE, |i| i.area);
                        let mod_arg = ModifyActionArg {
                            who,
                            action_kind,
                            card_or_skill_uid: caller_uid,
                            card_or_skill_def: caller_def_idx,
                            skill_idx,
                            caller_uid,
                            caller_area,
                            target_uid,
                            target_area,
                            cost: ic.required_cost,
                            is_fast: ic.should_fast,
                            is_charged,
                            is_plunging,
                            snapshot_dice_cost: ic.required_cost.dice_total(),
                        };
                        cache.precalculate(reg, nums, &self.state, mod_arg, &mut mod_scratch)
                    } else {
                        (ic.required_cost, ic.should_fast)
                    };
                    if !can_afford_action(reg, &self.state, who, active_ch, cost, useful_mask) {
                        continue;
                    }
                    out.push(LegalActionV2::UseSkill {
                        is_technique,
                        skill_slot: slot,
                        skill_idx,
                        caller_uid,
                        caller_def_idx,
                        targets,
                        target_len,
                        cost,
                        is_fast,
                    });
                }
            }
        }

        // 2. Hand Cards: PlayCard + ElementalTuning interleaved per hand card (`game.ts:1073-1157`).
        let default_tuned =
            tag_bit::element_from_tags(reg.characters[active_ch.def_idx as usize].tags);
        let combat_event_effectless = p
            .combat_statuses
            .iter()
            .any(|cs| (reg.entities[cs.def_idx as usize].tags & tag_bit::EVENT_EFFECTLESS) != 0);
        let allow_any_tuning = self.allow_tuning_any_dice[who as usize];

        for (hand_idx, card) in p.hands.iter().enumerate() {
            let ed = &reg.entities[card.def_idx as usize];
            let (base_cost, tuning_override, disable_tuning, att_effectless) =
                effective_card_cost(reg, &self.state, who, card.uid, card.def_idx);
            let will_be_effectless =
                att_effectless || (combat_event_effectless && ed.kind == EntityKind::EventCard);

            if ed.play_skill != INVALID_SKILL {
                let sk = &reg.skills[ed.play_skill as usize];
                let should_fast = sk.init_cfg.is_some_and(|c| c.should_fast);
                let skill_ref = SkillRef {
                    caller_uid: card.uid,
                    caller_area: EntityArea {
                        who,
                        kind: AreaKind::Hands,
                        host_uid: Uid::NONE,
                    },
                    caller_def_idx: card.def_idx,
                    skill_idx: ed.play_skill,
                    owner_kind: sk.owner_kind,
                    skill_kind: sk.skill_kind,
                    ..SkillRef::default()
                };
                let candidates = get_play_card_target_candidates(
                    reg,
                    &self.state,
                    who,
                    card.def_idx,
                    ed.play_skill,
                );
                for &(targets, target_len) in candidates.iter() {
                    if !eval_filter_readonly(
                        reg,
                        &self.state,
                        skill_ref,
                        who,
                        targets,
                        target_len,
                        false,
                        false,
                    ) {
                        continue;
                    }
                    let (cost, is_fast) = if let Some(ref cache) = mod_cache
                        && cache.may_match(who, 1)
                    {
                        let target_uid = if target_len > 0 {
                            targets[0]
                        } else {
                            Uid::NONE
                        };
                        let target_area = find_entity_info(reg, &self.state, target_uid)
                            .map_or(EntityArea::NONE, |i| i.area);
                        let mod_arg = ModifyActionArg {
                            who,
                            action_kind: 1,
                            card_or_skill_uid: card.uid,
                            card_or_skill_def: card.def_idx,
                            skill_idx: ed.play_skill,
                            caller_uid: card.uid,
                            caller_area: skill_ref.caller_area,
                            target_uid,
                            target_area,
                            cost: base_cost,
                            is_fast: should_fast,
                            is_charged: false,
                            is_plunging: false,
                            snapshot_dice_cost: base_cost.dice_total(),
                        };
                        cache.precalculate(reg, nums, &self.state, mod_arg, &mut mod_scratch)
                    } else {
                        (base_cost, should_fast)
                    };
                    if !can_afford_action(reg, &self.state, who, active_ch, cost, useful_mask) {
                        continue;
                    }
                    out.push(LegalActionV2::PlayCard {
                        hand_idx: hand_idx as u8,
                        card_uid: card.uid,
                        card_def_idx: card.def_idx,
                        play_skill: ed.play_skill,
                        targets,
                        target_len,
                        will_be_effectless,
                        cost,
                        is_fast,
                    });
                }
            }

            if !disable_tuning {
                let target_dice = if tuning_override != DiceKind::Void {
                    tuning_override
                } else {
                    default_tuned
                };
                let mut tune_cost = ExactCost::ZERO;
                tune_cost.add(DiceKind::Void, 1);
                let (cost, is_fast) = if let Some(ref cache) = mod_cache
                    && cache.may_match(who, 4)
                {
                    let mod_arg = ModifyActionArg {
                        who,
                        action_kind: 4,
                        card_or_skill_uid: card.uid,
                        card_or_skill_def: card.def_idx,
                        skill_idx: INVALID_SKILL,
                        caller_uid: card.uid,
                        caller_area: EntityArea {
                            who,
                            kind: AreaKind::Hands,
                            host_uid: Uid::NONE,
                        },
                        target_uid: Uid::NONE,
                        target_area: EntityArea::NONE,
                        cost: tune_cost,
                        is_fast: true,
                        is_charged: false,
                        is_plunging: false,
                        snapshot_dice_cost: 1,
                    };
                    cache.precalculate(reg, nums, &self.state, mod_arg, &mut mod_scratch)
                } else {
                    (tune_cost, true)
                };
                if can_afford_tuning(p.dice, cost, target_dice, allow_any_tuning, useful_mask) {
                    out.push(LegalActionV2::ElementalTuning {
                        hand_idx: hand_idx as u8,
                        card_uid: card.uid,
                        card_def_idx: card.def_idx,
                        target_dice,
                        allow_tuning_any_dice: allow_any_tuning,
                        cost,
                        is_fast,
                    });
                }
            }
        }

        // 3. SwitchActive for each alive non-active character (`game.ts:1160-1176`).
        let mut switch_base_cost = ExactCost::ZERO;
        switch_base_cost.add(DiceKind::Void, 1);
        for (slot, ch) in p.characters.iter().enumerate() {
            if !ch.alive || ch.uid == active_ch.uid {
                continue;
            }
            let (cost, is_fast) = if let Some(ref cache) = mod_cache
                && cache.may_match(who, 0)
            {
                let mod_arg = ModifyActionArg {
                    who,
                    action_kind: 0,
                    card_or_skill_uid: ch.uid,
                    card_or_skill_def: ch.def_idx,
                    skill_idx: INVALID_SKILL,
                    caller_uid: active_ch.uid,
                    caller_area: EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: Uid::NONE,
                    },
                    target_uid: ch.uid,
                    target_area: EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: Uid::NONE,
                    },
                    cost: switch_base_cost,
                    is_fast: false,
                    is_charged: false,
                    is_plunging: false,
                    snapshot_dice_cost: 1,
                };
                cache.precalculate(reg, nums, &self.state, mod_arg, &mut mod_scratch)
            } else {
                (switch_base_cost, false)
            };
            if !can_afford_action(reg, &self.state, who, active_ch, cost, useful_mask) {
                continue;
            }
            out.push(LegalActionV2::SwitchActive {
                target_slot: slot as u8,
                char_uid: ch.uid,
                char_def_idx: ch.def_idx,
                cost,
                is_fast,
            });
        }

        // 4. DeclareEnd (`game.ts:1179-1188`).
        if out.len() < 128 {
            out.push(LegalActionV2::DeclareEnd {
                cost: ExactCost::ZERO,
                is_fast: false,
            });
        }
    }

    /// Listener-gated precalculation of `modifyAction0..4` on a copy of `self.state`.
    /// O(1) zero-copy fast path when neither player listens to `MODIFY_ACTION_BITS`, or when no
    /// active `ModifyAction` listener matches `mod_arg`'s detailed event / usage gates.
    pub fn precalculate_action_cost(
        &self,
        reg: &RegistryV2,
        mod_arg: ModifyActionArg,
    ) -> (ExactCost, bool) {
        let mut scratch: Option<GameStateV2> = None;
        self.precalculate_action_cost_with_scratch(reg, mod_arg, &mut scratch)
    }

    pub(crate) fn precalculate_action_cost_with_scratch(
        &self,
        reg: &RegistryV2,
        mod_arg: ModifyActionArg,
        scratch_slot: &mut Option<GameStateV2>,
    ) -> (ExactCost, bool) {
        self.precalculate_action_cost_with_scratch_and_nums(
            reg,
            &DEFAULT_FAST_OP_NUMS,
            mod_arg,
            scratch_slot,
        )
    }

    pub(crate) fn precalculate_action_cost_with_scratch_and_nums(
        &self,
        reg: &RegistryV2,
        nums: &FastOpNums,
        mod_arg: ModifyActionArg,
        scratch_slot: &mut Option<GameStateV2>,
    ) -> (ExactCost, bool) {
        match ModifyActionCache::build(reg, &self.state) {
            Some(mod_cache) => {
                mod_cache.precalculate(reg, nums, &self.state, mod_arg, scratch_slot)
            }
            None => (mod_arg.cost, mod_arg.is_fast),
        }
    }

    /// Zero-alloc fast check (~3ns) whether `who` currently has any skill/technique/hand card
    /// carrying `skill_flag::MULTI_RL_TARGET`.
    #[inline]
    pub fn has_multi_rl_target_action(&self, reg: &RegistryV2, who: u8) -> bool {
        let p = &self.state.players[(who & 1) as usize];
        if let Some(act_slot) = p.active_slot() {
            let active_ch = &p.characters[act_slot];
            let cdef = &reg.characters[usize::from(active_ch.def_idx)];
            for &sidx in cdef.declared_skills {
                if (reg.skills[usize::from(sidx)].flags & skill_flag::MULTI_RL_TARGET) != 0 {
                    return true;
                }
            }
            for ce in active_ch.entities.as_slice() {
                let ts = reg.entities[usize::from(ce.def_idx)].technique_skill;
                if ts != INVALID_SKILL
                    && (reg.skills[usize::from(ts)].flags & skill_flag::MULTI_RL_TARGET) != 0
                {
                    return true;
                }
            }
        }
        for hc in p.hands.as_slice() {
            let ps = reg.entities[usize::from(hc.def_idx)].play_skill;
            if ps != INVALID_SKILL
                && (reg.skills[usize::from(ps)].flags & skill_flag::MULTI_RL_TARGET) != 0
            {
                return true;
            }
        }
        false
    }

    /// Populate `out` with sorted distinct legal non-zero `sub_target` slots (`1..=4`)
    /// for a `MULTI_RL_TARGET` action matching `rl_idx` (zero heap allocs).
    /// Returns `0` for all non-multi-target actions.
    pub fn legal_sub_targets_for_rl_action(
        &self,
        reg: &RegistryV2,
        who: u8,
        rl_idx: usize,
        out: &mut [u8; 4],
    ) -> usize {
        self.legal_sub_targets_for_rl_action_with_nums(reg, &DEFAULT_FAST_OP_NUMS, who, rl_idx, out)
    }

    pub(crate) fn legal_sub_targets_for_rl_action_with_nums(
        &self,
        reg: &RegistryV2,
        nums: &FastOpNums,
        who: u8,
        rl_idx: usize,
        out: &mut [u8; 4],
    ) -> usize {
        use crate::action::{
            IDX_PLAY_BASE, IDX_SKILL_BASE, IDX_TECHNIQUE, IDX_TUNE_BASE, PLAY_TARGETS_PER_CARD,
        };
        if !matches!(self.state.waiting, WaitingV2::Action { who: w } if w == who)
            || !self.has_multi_rl_target_action(reg, who)
        {
            return 0;
        }
        let p = &self.state.players[(who & 1) as usize];
        let Some(act_slot) = p.active_slot() else {
            return 0;
        };
        let active_ch = &p.characters[act_slot];
        let useful_mask = p.useful_elem_mask(reg);
        let mut mod_scratch: Option<GameStateV2> = None;
        let mut n = 0usize;

        if (IDX_SKILL_BASE..IDX_PLAY_BASE).contains(&rl_idx) || rl_idx == IDX_TECHNIQUE {
            if is_skill_disabled(reg, active_ch) {
                return 0;
            }
            let want_tech = rl_idx == IDX_TECHNIQUE;
            let want_slot = if want_tech {
                0u8
            } else {
                (rl_idx - IDX_SKILL_BASE) as u8
            };
            let mut tech_slot = 0u8;
            let mut innate_slot = 0u8;
            let skills = initiative_skills_of_player(reg, &self.state, who, false);
            for &(caller_uid, caller_def_idx, skill_idx, is_technique) in skills.iter() {
                let slot = if is_technique {
                    let s = tech_slot;
                    tech_slot += 1;
                    s
                } else {
                    let s = innate_slot;
                    innate_slot += 1;
                    s
                };
                if is_technique != want_tech || (!want_tech && slot != want_slot) {
                    continue;
                }
                let sk = &reg.skills[skill_idx as usize];
                if (sk.flags & skill_flag::MULTI_RL_TARGET) == 0 {
                    if want_tech {
                        continue;
                    }
                    return 0;
                }
                let Some(ic) = sk.init_cfg else {
                    continue;
                };
                let caller_area = EntityArea {
                    who,
                    kind: AreaKind::Characters,
                    host_uid: if is_technique {
                        active_ch.uid
                    } else {
                        Uid::NONE
                    },
                };
                let skill_ref = SkillRef {
                    caller_uid,
                    caller_area,
                    caller_def_idx,
                    skill_idx,
                    owner_kind: sk.owner_kind,
                    skill_kind: sk.skill_kind,
                    ..SkillRef::default()
                };
                let (is_charged, is_plunging) =
                    is_charged_plunging(reg, &self.state, who, skill_idx, PlungingKind::Eligible);
                let candidates = get_skill_target_candidates(reg, &self.state, who, skill_idx);
                for &(targets, target_len) in candidates.iter() {
                    if target_len == 0 {
                        continue;
                    }
                    let st = super::rl::target_uid_to_rl_slot(&self.state, who, targets, 1);
                    if st == 0 || out[..n].contains(&st) {
                        continue;
                    }
                    if !eval_filter_readonly(
                        reg,
                        &self.state,
                        skill_ref,
                        who,
                        targets,
                        target_len,
                        is_charged,
                        is_plunging,
                    ) {
                        continue;
                    }
                    let target_uid = targets[0];
                    let target_area = find_entity_info(reg, &self.state, target_uid)
                        .map_or(EntityArea::NONE, |i| i.area);
                    let mod_arg = ModifyActionArg {
                        who,
                        action_kind: if is_technique { 3 } else { 2 },
                        card_or_skill_uid: caller_uid,
                        card_or_skill_def: caller_def_idx,
                        skill_idx,
                        caller_uid,
                        caller_area,
                        target_uid,
                        target_area,
                        cost: ic.required_cost,
                        is_fast: ic.should_fast,
                        is_charged,
                        is_plunging,
                        snapshot_dice_cost: ic.required_cost.dice_total(),
                    };
                    let (cost, _is_fast) = self.precalculate_action_cost_with_scratch_and_nums(
                        reg,
                        nums,
                        mod_arg,
                        &mut mod_scratch,
                    );
                    if can_afford_action(reg, &self.state, who, active_ch, cost, useful_mask)
                        && n < 4
                    {
                        out[n] = st;
                        n += 1;
                    }
                }
            }
            out[..n].sort_unstable();
            return n;
        }

        if (IDX_PLAY_BASE..IDX_TUNE_BASE).contains(&rl_idx) {
            let rel = rl_idx - IDX_PLAY_BASE;
            let hand_idx = rel / PLAY_TARGETS_PER_CARD;
            let want_tslot = (rel % PLAY_TARGETS_PER_CARD) as u8;
            let Some(card) = p.hands.get(hand_idx) else {
                return 0;
            };
            let ed = &reg.entities[card.def_idx as usize];
            if ed.play_skill == INVALID_SKILL {
                return 0;
            }
            let sk = &reg.skills[ed.play_skill as usize];
            if (sk.flags & skill_flag::MULTI_RL_TARGET) == 0 {
                return 0;
            }
            let (base_cost, _tuning_override, _disable_tuning, _att_effectless) =
                effective_card_cost(reg, &self.state, who, card.uid, card.def_idx);
            let should_fast = sk.init_cfg.is_some_and(|c| c.should_fast);
            let skill_ref = SkillRef {
                caller_uid: card.uid,
                caller_area: EntityArea {
                    who,
                    kind: AreaKind::Hands,
                    host_uid: Uid::NONE,
                },
                caller_def_idx: card.def_idx,
                skill_idx: ed.play_skill,
                owner_kind: sk.owner_kind,
                skill_kind: sk.skill_kind,
                ..SkillRef::default()
            };
            let candidates =
                get_play_card_target_candidates(reg, &self.state, who, card.def_idx, ed.play_skill);
            for &(targets, target_len) in candidates.iter() {
                if target_len < 2 {
                    continue;
                }
                if super::rl::target_uid_to_rl_slot(&self.state, who, targets, target_len)
                    != want_tslot
                {
                    continue;
                }
                let st =
                    super::rl::target_uid_to_rl_slot(&self.state, who, [targets[1], Uid::NONE], 1);
                if st == 0 || out[..n].contains(&st) {
                    continue;
                }
                if !eval_filter_readonly(
                    reg,
                    &self.state,
                    skill_ref,
                    who,
                    targets,
                    target_len,
                    false,
                    false,
                ) {
                    continue;
                }
                let target_uid = targets[0];
                let target_area = find_entity_info(reg, &self.state, target_uid)
                    .map_or(EntityArea::NONE, |i| i.area);
                let mod_arg = ModifyActionArg {
                    who,
                    action_kind: 1,
                    card_or_skill_uid: card.uid,
                    card_or_skill_def: card.def_idx,
                    skill_idx: ed.play_skill,
                    caller_uid: card.uid,
                    caller_area: skill_ref.caller_area,
                    target_uid,
                    target_area,
                    cost: base_cost,
                    is_fast: should_fast,
                    is_charged: false,
                    is_plunging: false,
                    snapshot_dice_cost: base_cost.dice_total(),
                };
                let (cost, _is_fast) = self.precalculate_action_cost_with_scratch_and_nums(
                    reg,
                    nums,
                    mod_arg,
                    &mut mod_scratch,
                );
                if can_afford_action(reg, &self.state, who, active_ch, cost, useful_mask) && n < 4 {
                    out[n] = st;
                    n += 1;
                }
            }
            out[..n].sort_unstable();
            return n;
        }
        0
    }

    /// Resolve a single RL action index (`Action::to_index()`) directly without materializing all
    /// legal actions. Returns `None` if the requested index is not directly legal (caller falls
    /// back to `legal_actions_into` for out-of-mask safety).
    #[allow(dead_code)]
    pub(crate) fn resolve_single_rl_action(
        &self,
        reg: &RegistryV2,
        who: u8,
        target_idx: usize,
    ) -> Option<LegalActionV2> {
        self.resolve_single_rl_action_with_nums_sub(reg, &DEFAULT_FAST_OP_NUMS, who, target_idx, 0)
    }

    pub(crate) fn resolve_single_rl_action_with_nums_sub(
        &self,
        reg: &RegistryV2,
        nums: &FastOpNums,
        who: u8,
        target_idx: usize,
        sub_target: u8,
    ) -> Option<LegalActionV2> {
        use crate::action::{
            IDX_DECLARE_END, IDX_PLAY_BASE, IDX_SKILL_BASE, IDX_SWITCH_BASE, IDX_TECHNIQUE,
            IDX_TUNE_BASE, PLAY_TARGETS_PER_CARD,
        };
        let p = &self.state.players[who as usize];
        let act_slot = p.active_slot()?;
        let active_ch = &p.characters[act_slot];
        let useful_mask = p.useful_elem_mask(reg);
        let mut mod_scratch: Option<GameStateV2> = None;

        if target_idx == IDX_DECLARE_END {
            return Some(LegalActionV2::DeclareEnd {
                cost: ExactCost::ZERO,
                is_fast: false,
            });
        }

        // 0..3: SwitchActive
        if (IDX_SWITCH_BASE..IDX_SKILL_BASE).contains(&target_idx) {
            let slot = target_idx - IDX_SWITCH_BASE;
            let ch = p.characters.get(slot)?;
            if !ch.alive || ch.uid == active_ch.uid {
                return None;
            }
            let mut switch_base_cost = ExactCost::ZERO;
            switch_base_cost.add(DiceKind::Void, 1);
            let mod_arg = ModifyActionArg {
                who,
                action_kind: 0,
                card_or_skill_uid: ch.uid,
                card_or_skill_def: ch.def_idx,
                skill_idx: INVALID_SKILL,
                caller_uid: active_ch.uid,
                caller_area: EntityArea {
                    who,
                    kind: AreaKind::Characters,
                    host_uid: Uid::NONE,
                },
                target_uid: ch.uid,
                target_area: EntityArea {
                    who,
                    kind: AreaKind::Characters,
                    host_uid: Uid::NONE,
                },
                cost: switch_base_cost,
                is_fast: false,
                is_charged: false,
                is_plunging: false,
                snapshot_dice_cost: 1,
            };
            let (cost, is_fast) = self.precalculate_action_cost_with_scratch_and_nums(
                reg,
                nums,
                mod_arg,
                &mut mod_scratch,
            );
            if !can_afford_action(reg, &self.state, who, active_ch, cost, useful_mask) {
                return None;
            }
            return Some(LegalActionV2::SwitchActive {
                target_slot: slot as u8,
                char_uid: ch.uid,
                char_def_idx: ch.def_idx,
                cost,
                is_fast,
            });
        }

        // 3..7 (innate skill) or 121 (Technique)
        if (IDX_SKILL_BASE..IDX_PLAY_BASE).contains(&target_idx) || target_idx == IDX_TECHNIQUE {
            if is_skill_disabled(reg, active_ch) {
                return None;
            }
            let want_tech = target_idx == IDX_TECHNIQUE;
            let want_slot = if want_tech {
                0u8
            } else {
                (target_idx - IDX_SKILL_BASE) as u8
            };
            let mut tech_slot = 0u8;
            let mut innate_slot = 0u8;
            let skills = initiative_skills_of_player(reg, &self.state, who, false);
            for &(caller_uid, caller_def_idx, skill_idx, is_technique) in skills.iter() {
                let slot = if is_technique {
                    let s = tech_slot;
                    tech_slot += 1;
                    s
                } else {
                    let s = innate_slot;
                    innate_slot += 1;
                    s
                };
                if is_technique != want_tech || (!want_tech && slot != want_slot) {
                    continue;
                }
                let sk = &reg.skills[skill_idx as usize];
                let Some(ic) = sk.init_cfg else {
                    continue;
                };
                let caller_area = EntityArea {
                    who,
                    kind: AreaKind::Characters,
                    host_uid: if is_technique {
                        active_ch.uid
                    } else {
                        Uid::NONE
                    },
                };
                let skill_ref = SkillRef {
                    caller_uid,
                    caller_area,
                    caller_def_idx,
                    skill_idx,
                    owner_kind: sk.owner_kind,
                    skill_kind: sk.skill_kind,
                    ..SkillRef::default()
                };
                let (is_charged, is_plunging) =
                    is_charged_plunging(reg, &self.state, who, skill_idx, PlungingKind::Eligible);
                let candidates = get_skill_target_candidates(reg, &self.state, who, skill_idx);
                let is_multi = (sk.flags & skill_flag::MULTI_RL_TARGET) != 0;
                let mut self_fallback: Option<LegalActionV2> = None;
                for &(targets, target_len) in candidates.iter() {
                    if sub_target != 0
                        && is_multi
                        && (target_len == 0
                            || super::rl::target_uid_to_rl_slot(&self.state, who, targets, 1)
                                != sub_target)
                    {
                        continue;
                    }
                    if !eval_filter_readonly(
                        reg,
                        &self.state,
                        skill_ref,
                        who,
                        targets,
                        target_len,
                        is_charged,
                        is_plunging,
                    ) {
                        continue;
                    }
                    let target_uid = if target_len > 0 {
                        targets[0]
                    } else {
                        Uid::NONE
                    };
                    let target_area = find_entity_info(reg, &self.state, target_uid)
                        .map_or(EntityArea::NONE, |i| i.area);
                    let mod_arg = ModifyActionArg {
                        who,
                        action_kind: if is_technique { 3 } else { 2 },
                        card_or_skill_uid: caller_uid,
                        card_or_skill_def: caller_def_idx,
                        skill_idx,
                        caller_uid,
                        caller_area,
                        target_uid,
                        target_area,
                        cost: ic.required_cost,
                        is_fast: ic.should_fast,
                        is_charged,
                        is_plunging,
                        snapshot_dice_cost: ic.required_cost.dice_total(),
                    };
                    let (cost, is_fast) = self.precalculate_action_cost_with_scratch_and_nums(
                        reg,
                        nums,
                        mod_arg,
                        &mut mod_scratch,
                    );
                    if !can_afford_action(reg, &self.state, who, active_ch, cost, useful_mask) {
                        continue;
                    }
                    let act = LegalActionV2::UseSkill {
                        is_technique,
                        skill_slot: slot,
                        skill_idx,
                        caller_uid,
                        caller_def_idx,
                        targets,
                        target_len,
                        cost,
                        is_fast,
                    };
                    if sub_target != 0 && is_multi {
                        return Some(act);
                    }
                    // Match live `action_map.rs` `is_self_skill`: prefer non-self target when available.
                    if !is_technique && target_len == 1 && targets[0] == active_ch.uid {
                        if self_fallback.is_none() {
                            self_fallback = Some(act);
                        }
                        continue;
                    }
                    return Some(act);
                }
                if let Some(fb) = self_fallback {
                    return Some(fb);
                }
            }
            if sub_target != 0 {
                return self.resolve_single_rl_action_with_nums_sub(reg, nums, who, target_idx, 0);
            }
            return None;
        }

        // 7..57: PlayCard
        if (IDX_PLAY_BASE..IDX_TUNE_BASE).contains(&target_idx) {
            let rel = target_idx - IDX_PLAY_BASE;
            let hand_idx = rel / PLAY_TARGETS_PER_CARD;
            let want_tslot = (rel % PLAY_TARGETS_PER_CARD) as u8;
            let card = p.hands.get(hand_idx)?;
            let ed = &reg.entities[card.def_idx as usize];
            if ed.play_skill == INVALID_SKILL {
                return None;
            }
            let (base_cost, _tuning_override, _disable_tuning, att_effectless) =
                effective_card_cost(reg, &self.state, who, card.uid, card.def_idx);
            let combat_event_effectless = p.combat_statuses.iter().any(|cs| {
                (reg.entities[cs.def_idx as usize].tags & tag_bit::EVENT_EFFECTLESS) != 0
            });
            let will_be_effectless =
                att_effectless || (combat_event_effectless && ed.kind == EntityKind::EventCard);
            let sk = &reg.skills[ed.play_skill as usize];
            let should_fast = sk.init_cfg.is_some_and(|c| c.should_fast);
            let skill_ref = SkillRef {
                caller_uid: card.uid,
                caller_area: EntityArea {
                    who,
                    kind: AreaKind::Hands,
                    host_uid: Uid::NONE,
                },
                caller_def_idx: card.def_idx,
                skill_idx: ed.play_skill,
                owner_kind: sk.owner_kind,
                skill_kind: sk.skill_kind,
                ..SkillRef::default()
            };
            let is_multi = (sk.flags & skill_flag::MULTI_RL_TARGET) != 0;
            let candidates =
                get_play_card_target_candidates(reg, &self.state, who, card.def_idx, ed.play_skill);
            for &(targets, target_len) in candidates.iter() {
                if super::rl::target_uid_to_rl_slot(&self.state, who, targets, target_len)
                    != want_tslot
                {
                    continue;
                }
                if sub_target != 0
                    && is_multi
                    && (target_len < 2
                        || super::rl::target_uid_to_rl_slot(
                            &self.state,
                            who,
                            [targets[1], Uid::NONE],
                            1,
                        ) != sub_target)
                {
                    continue;
                }
                if !eval_filter_readonly(
                    reg,
                    &self.state,
                    skill_ref,
                    who,
                    targets,
                    target_len,
                    false,
                    false,
                ) {
                    continue;
                }
                let target_uid = if target_len > 0 {
                    targets[0]
                } else {
                    Uid::NONE
                };
                let target_area = find_entity_info(reg, &self.state, target_uid)
                    .map_or(EntityArea::NONE, |i| i.area);
                let mod_arg = ModifyActionArg {
                    who,
                    action_kind: 1,
                    card_or_skill_uid: card.uid,
                    card_or_skill_def: card.def_idx,
                    skill_idx: ed.play_skill,
                    caller_uid: card.uid,
                    caller_area: skill_ref.caller_area,
                    target_uid,
                    target_area,
                    cost: base_cost,
                    is_fast: should_fast,
                    is_charged: false,
                    is_plunging: false,
                    snapshot_dice_cost: base_cost.dice_total(),
                };
                let (cost, is_fast) = self.precalculate_action_cost_with_scratch_and_nums(
                    reg,
                    nums,
                    mod_arg,
                    &mut mod_scratch,
                );
                if !can_afford_action(reg, &self.state, who, active_ch, cost, useful_mask) {
                    continue;
                }
                return Some(LegalActionV2::PlayCard {
                    hand_idx: hand_idx as u8,
                    card_uid: card.uid,
                    card_def_idx: card.def_idx,
                    play_skill: ed.play_skill,
                    targets,
                    target_len,
                    will_be_effectless,
                    cost,
                    is_fast,
                });
            }
            if sub_target != 0 {
                return self.resolve_single_rl_action_with_nums_sub(reg, nums, who, target_idx, 0);
            }
            return None;
        }

        // 57..67: ElementalTuning
        if (IDX_TUNE_BASE..IDX_DECLARE_END).contains(&target_idx) {
            let hand_idx = target_idx - IDX_TUNE_BASE;
            let card = p.hands.get(hand_idx)?;
            let (_base_cost, tuning_override, disable_tuning, _att_effectless) =
                effective_card_cost(reg, &self.state, who, card.uid, card.def_idx);
            if disable_tuning {
                return None;
            }
            let default_tuned =
                tag_bit::element_from_tags(reg.characters[active_ch.def_idx as usize].tags);
            let target_dice = if tuning_override != DiceKind::Void {
                tuning_override
            } else {
                default_tuned
            };
            let allow_any_tuning = self.allow_tuning_any_dice[who as usize];
            let mut tune_cost = ExactCost::ZERO;
            tune_cost.add(DiceKind::Void, 1);
            let mod_arg = ModifyActionArg {
                who,
                action_kind: 4,
                card_or_skill_uid: card.uid,
                card_or_skill_def: card.def_idx,
                skill_idx: INVALID_SKILL,
                caller_uid: card.uid,
                caller_area: EntityArea {
                    who,
                    kind: AreaKind::Hands,
                    host_uid: Uid::NONE,
                },
                target_uid: Uid::NONE,
                target_area: EntityArea::NONE,
                cost: tune_cost,
                is_fast: true,
                is_charged: false,
                is_plunging: false,
                snapshot_dice_cost: 1,
            };
            let (cost, is_fast) = self.precalculate_action_cost_with_scratch_and_nums(
                reg,
                nums,
                mod_arg,
                &mut mod_scratch,
            );
            if !can_afford_tuning(p.dice, cost, target_dice, allow_any_tuning, useful_mask) {
                return None;
            }
            return Some(LegalActionV2::ElementalTuning {
                hand_idx: hand_idx as u8,
                card_uid: card.uid,
                card_def_idx: card.def_idx,
                target_dice,
                allow_tuning_any_dice: allow_any_tuning,
                cost,
                is_fast,
            });
        }

        None
    }

    /// Apply an external `game.mutate(...)` captured from Vitest test suites.
    pub fn apply_injected_mutate(
        &mut self,
        reg: &RegistryV2,
        mutation: &InjectedMutationV2<'_>,
    ) -> Result<(), &'static str> {
        match *mutation {
            InjectedMutationV2::ModifyEntityVar {
                target,
                var_name,
                value,
            } => {
                let uid = locate_uid(&self.state, target).ok_or("target entity not found")?;
                let var_id = reg.find_var_id(var_name).ok_or("unknown variable name")?;
                write_var_raw(reg, &mut self.state, uid, var_id, value)
                    .ok_or("entity does not have variable")?;
            }
            InjectedMutationV2::ResetDice { who, dice } => {
                if who >= 2 {
                    return Err("invalid player index");
                }
                self.state.players[who as usize].dice = dice;
            }
            InjectedMutationV2::SetPlayerFlag {
                who,
                flag_name,
                value,
            } => {
                if who >= 2 {
                    return Err("invalid player index");
                }
                let p = &mut self.state.players[who as usize];
                match flag_name {
                    "declaredEnd" => p.declared_end = value,
                    "legendUsed" => p.legend_used = value,
                    "hasDefeated" => p.has_defeated = value,
                    "canCharged" => p.can_charged = value,
                    "skipNextTurn" => p.skip_next_turn = value,
                    "defeatedSwitching" => p.defeated_switching = value,
                    _ => return Err("unknown player flag"),
                }
            }
            InjectedMutationV2::SetPlungingStatus { who, value } => {
                if who >= 2 {
                    return Err("invalid player index");
                }
                self.state.players[who as usize].plunging = value;
            }
            InjectedMutationV2::SwitchActive { who, slot } => {
                if who >= 2 || (slot as usize) >= MAX_CHARS {
                    return Err("invalid switchActive target");
                }
                let uid = self.state.players[who as usize].characters[slot as usize].uid;
                self.state.players[who as usize].active_char_uid = uid;
            }
            InjectedMutationV2::ChangePhase { phase } => {
                self.state.prev_phase = Some(self.state.phase);
                self.state.phase = phase;
            }
            InjectedMutationV2::StepRound => {
                self.state.round = self.state.round.saturating_add(1);
            }
            InjectedMutationV2::SwitchTurn => {
                self.state.current_turn ^= 1;
            }
            InjectedMutationV2::SetWinner { winner } => {
                self.state.winner = winner;
            }
            InjectedMutationV2::MutateExtensionIntPair {
                extension_id,
                field,
                values,
            } => {
                let ex = &mut self.state.extensions;
                match (extension_id, field) {
                    (50012176, "reactionCount") => ex.lunar_reaction_count = values,
                    (50021052, "usedCount") => ex.radiance_in_flux_count = values,
                    (50211081, "count") => ex.rite_of_resurrection_count = values,
                    (50301306, "techniquesPlayedCount") => ex.techniques_played_count = values,
                    (50303141, "count") => ex.cold_water_play_card_count = values,
                    (50322022, "disposedSupportCount") => ex.disposed_support_count = values,
                    (50332051, "disposedSupportCount") => {
                        ex.disposed_support_and_summons[0].0 = values[0];
                        ex.disposed_support_and_summons[1].0 = values[1];
                    }
                    (50332051, "disposedSummonsCount") => {
                        ex.disposed_support_and_summons[0].1 = values[0];
                        ex.disposed_support_and_summons[1].1 = values[1];
                    }
                    _ => return Err("unknown int-pair extension field"),
                }
            }
            InjectedMutationV2::MutateExtensionBoolPair {
                extension_id,
                field,
                values,
            } => {
                let ex = &mut self.state.extensions;
                match (extension_id, field) {
                    (50011013, "used") => ex.frostflake_used = values,
                    (50332024, "first") => ex.lyresong_is_first = values,
                    _ => return Err("unknown bool-pair extension field"),
                }
            }
            InjectedMutationV2::MutateExtensionIdListPair {
                extension_id,
                field,
                values,
            } => {
                let ex = &mut self.state.extensions;
                match (extension_id, field) {
                    (50002602, "absorbed") => {
                        for who in 0..2 {
                            ex.absorbed[who].clear();
                            for &e in values[who] {
                                if (1..=7).contains(&e)
                                    && !ex.absorbed[who].as_slice().contains(&(e as u8))
                                {
                                    ex.absorbed[who].push(e as u8);
                                }
                            }
                        }
                    }
                    (50322023, "damages") => {
                        for who in 0..2 {
                            ex.damage_types[who].clear();
                            for &d in values[who] {
                                if d < 10 && !ex.damage_types[who].as_slice().contains(&(d as u8)) {
                                    ex.damage_types[who].push(d as u8);
                                }
                            }
                        }
                    }
                    (50311308, "defIds") => {
                        for who in 0..2 {
                            ex.non_initial_played[who].clear();
                            for &off in values[who] {
                                if let Some(didx) = reg.find_entity(off)
                                    && !ex.non_initial_played[who].as_slice().contains(&didx)
                                    && ex.non_initial_played[who].len() < 32
                                {
                                    ex.non_initial_played[who].push(didx);
                                }
                            }
                        }
                    }
                    (50323006, "played") => {
                        for who in 0..2 {
                            ex.card_played[who].clear();
                            for &off in values[who] {
                                if let Some(didx) = reg.find_entity(off)
                                    && !ex.card_played[who].as_slice().contains(&didx)
                                    && ex.card_played[who].len() < 32
                                {
                                    ex.card_played[who].push(didx);
                                }
                            }
                        }
                    }
                    _ => return Err("unknown list-pair extension field"),
                }
            }
        }
        Ok(())
    }

    /// Compute effective dice-cost deltas (`eff - base`, clamped to `-6..=6`) for each legal
    /// visible innate skill (`0..4`) and Technique (`4`) under `WaitingV2::Action { who }`.
    /// O(1) fast path when neither player has any `ModifyAction` listeners or `ext` mutations.
    pub(crate) fn compute_legal_skill_cost_deltas(
        reg: &RegistryV2,
        state: &GameStateV2,
        who: u8,
        legal_bits: u128,
    ) -> [i8; 5] {
        use crate::action::{IDX_SKILL_BASE, IDX_TECHNIQUE};
        const SKILL_AND_TECH_BITS: u128 = (0xFu128 << IDX_SKILL_BASE) | (1u128 << IDX_TECHNIQUE);
        let mut out = [0i8; 5];
        if !matches!(state.waiting, WaitingV2::Action { who: w } if w == who)
            || (legal_bits & SKILL_AND_TECH_BITS) == 0
        {
            return out;
        }
        let p0 = &state.players[0];
        let p1 = &state.players[1];
        if !p0.listen_dirty
            && !p1.listen_dirty
            && state.extensions.active_mask == 0
            && ((p0.listen_mask | p1.listen_mask) & MODIFY_ACTION_BITS) == 0
        {
            return out;
        }
        let p = &state.players[who as usize];
        let Some(act_slot) = p.active_slot() else {
            return out;
        };
        let active_ch = &p.characters[act_slot];
        if is_skill_disabled(reg, active_ch) {
            return out;
        }
        let mut scratch_state: Option<GameStateV2> = None;
        let mod_cache = {
            if p0.listen_dirty || p1.listen_dirty {
                let st = scratch_state.insert(*state);
                ensure_listen_masks(reg, st);
                if ((st.players[0].listen_mask | st.players[1].listen_mask) & MODIFY_ACTION_BITS)
                    == 0
                {
                    return out;
                }
                ModifyActionCache::build(reg, st)
            } else {
                ModifyActionCache::build(reg, state)
            }
        };
        let Some(cache) = mod_cache else {
            return out;
        };
        let eval_state = scratch_state.as_ref().unwrap_or(state);
        if !cache.may_match(who, 2) && !cache.may_match(who, 3) {
            return out;
        }
        let useful_mask = p.useful_elem_mask(reg);
        let mut mod_scratch: Option<GameStateV2> = None;
        let mut tech_slot = 0u8;
        let mut innate_slot = 0u8;
        let skills = initiative_skills_of_player(reg, eval_state, who, false);
        for &(caller_uid, caller_def_idx, skill_idx, is_technique) in skills.iter() {
            let slot = if is_technique {
                let s = tech_slot;
                tech_slot += 1;
                s
            } else {
                let s = innate_slot;
                innate_slot += 1;
                s
            };
            if is_technique && slot > 0 {
                continue;
            }
            if !is_technique && slot >= 4 {
                continue;
            }
            let out_slot = if is_technique { 4usize } else { slot as usize };
            let bit_idx = if is_technique {
                IDX_TECHNIQUE
            } else {
                IDX_SKILL_BASE + out_slot
            };
            if ((legal_bits >> bit_idx) & 1) == 0 {
                continue;
            }
            let sk = &reg.skills[skill_idx as usize];
            let Some(ic) = sk.init_cfg else {
                continue;
            };
            let action_kind = if is_technique { 3 } else { 2 };
            if !cache.may_match(who, action_kind) {
                continue;
            }
            let caller_area = EntityArea {
                who,
                kind: AreaKind::Characters,
                host_uid: if is_technique {
                    active_ch.uid
                } else {
                    Uid::NONE
                },
            };
            let skill_ref = SkillRef {
                caller_uid,
                caller_area,
                caller_def_idx,
                skill_idx,
                owner_kind: sk.owner_kind,
                skill_kind: sk.skill_kind,
                ..SkillRef::default()
            };
            let (is_charged, is_plunging) =
                is_charged_plunging(reg, eval_state, who, skill_idx, PlungingKind::Eligible);
            let candidates = get_skill_target_candidates(reg, eval_state, who, skill_idx);
            for &(targets, target_len) in candidates.iter() {
                if !eval_filter_readonly(
                    reg,
                    eval_state,
                    skill_ref,
                    who,
                    targets,
                    target_len,
                    is_charged,
                    is_plunging,
                ) {
                    continue;
                }
                let target_uid = if target_len > 0 {
                    targets[0]
                } else {
                    Uid::NONE
                };
                let target_area = find_entity_info(reg, eval_state, target_uid)
                    .map_or(EntityArea::NONE, |i| i.area);
                let mod_arg = ModifyActionArg {
                    who,
                    action_kind,
                    card_or_skill_uid: caller_uid,
                    card_or_skill_def: caller_def_idx,
                    skill_idx,
                    caller_uid,
                    caller_area,
                    target_uid,
                    target_area,
                    cost: ic.required_cost,
                    is_fast: ic.should_fast,
                    is_charged,
                    is_plunging,
                    snapshot_dice_cost: ic.required_cost.dice_total(),
                };
                let (eff_cost, _is_fast) = cache.precalculate(
                    reg,
                    &DEFAULT_FAST_OP_NUMS,
                    eval_state,
                    mod_arg,
                    &mut mod_scratch,
                );
                if can_afford_action(reg, eval_state, who, active_ch, eff_cost, useful_mask) {
                    let delta =
                        i32::from(eff_cost.dice_total()) - i32::from(ic.required_cost.dice_total());
                    out[out_slot] = delta.clamp(-6, 6) as i8;
                    break;
                }
            }
        }
        out
    }

    #[inline(always)]
    pub(crate) fn flush_action_caused_ko(&mut self) {
        if self.in_action_window && self.state.opp_pub.action_caused_ko {
            if self.history.len > 0 {
                self.history.entries[0].meta |= super::rl::HistoryEntry::META_CAUSED_KO;
            }
            self.state.opp_pub.action_caused_ko = false;
        }
    }

    // -------------------------------------------------------------------------
    // Internal Phase & Action Driver
    // -------------------------------------------------------------------------

    fn change_phase(&mut self, new_phase: PhaseKind) {
        self.flush_action_caused_ko();
        self.in_action_window = false;
        self.state.prev_phase = Some(self.state.phase);
        self.state.phase = new_phase;
        self.clear_removed_entities_and_phase_logs();
    }

    fn clear_removed_entities_and_phase_logs(&mut self) {
        for p in &mut self.state.players {
            p.removed_entities.clear();
            p.phase_damage_log.clear();
            p.phase_reaction_log.clear();
        }
    }

    fn clear_phase_logs(&mut self) {
        for p in &mut self.state.players {
            p.phase_damage_log.clear();
            p.phase_reaction_log.clear();
        }
    }

    fn enter_roll_phase(&mut self, _reg: &RegistryV2) {
        self.stack.push_deferred(DeferredStep::AfterRoundBegin);
        self.stack.push_single_event(QueuedEventV2::SimplePhase {
            trigger: TriggerOn::OnRoundBegin,
            who: self.state.current_turn,
        });
    }

    fn run_roll_phase_after_round_begin_with_nums(&mut self, reg: &RegistryV2, nums: &FastOpNums) {
        if self.state.is_terminal() {
            return;
        }
        // Exact upstream `game.ts:638-667`:
        // 1. Resolve `modifyRoll` for who=0, then who=1.
        // 2. Inside `Promise.all([0, 1])`, BOTH players roll their initial 8 dice synchronously
        //    BEFORE either player answers `rerollDice` (critical for real-dice RNG order!).
        ensure_listen_masks(reg, &mut self.state);
        let has_modify_roll = ((self.state.players[0].listen_mask
            | self.state.players[1].listen_mask)
            & TriggerOn::ModifyRoll.bit())
            != 0;
        let mut roll_args = [
            ModifyRollArg {
                who: 0,
                fixed_dice: FixedVec::new(),
                reroll_count: 1,
            },
            ModifyRollArg {
                who: 1,
                fixed_dice: FixedVec::new(),
                reroll_count: 1,
            },
        ];
        if has_modify_roll {
            for arg in &mut roll_args {
                run_modify_roll(reg, nums, &mut self.state, arg);
            }
        }
        if let Some(salt) = self.search_round_rng_salt {
            let raw = salt.wrapping_mul(0x9E37_79B1)
                ^ (u32::from(self.state.round).wrapping_mul(0x85EB_CA77));
            let mixed = (raw % 2_147_483_646) + 1;
            self.state.rng = RngV2::new_exact(mixed);
        }
        for who in 0..2u8 {
            let arg = &roll_args[who as usize];
            let mut pool = DicePoolV2::EMPTY;
            for &dk in arg.fixed_dice.iter() {
                pool.add(dk, 1);
            }
            let roll_total = usize::from(self.state.config.roll_dice_count.clamp(1, 16));
            let rand_cnt = roll_total.saturating_sub(arg.fixed_dice.len());
            if self.always_omni_per_player[who as usize] {
                pool.add(DiceKind::OmniOrAligned, rand_cnt as u8);
            } else if rand_cnt > 0
                && let Some((rank, k_particles, root_salt)) = self.search_roll_stratify
                && k_particles >= 2
            {
                let active_elem = self.state.players[who as usize]
                    .active_slot()
                    .and_then(|s| {
                        let cdef = &reg.characters
                            [self.state.players[who as usize].characters[s].def_idx as usize];
                        let e = tag_bit::element_from_tags(cdef.tags);
                        e.is_basic_elem().then_some(e)
                    });
                let rolled = stratified_roll_dice(
                    &mut self.state.rng,
                    active_elem,
                    rand_cnt,
                    rank,
                    k_particles,
                    self.state.round,
                    who,
                    root_salt,
                );
                for lane in 0..8 {
                    let c = rolled.count_lane(lane);
                    if c > 0 {
                        let dk = if lane == 0 {
                            DiceKind::OmniOrAligned
                        } else {
                            DiceKind::from_u8(lane as u8)
                        };
                        pool.add(dk, c);
                    }
                }
            } else {
                for _ in 0..rand_cnt {
                    let dk = DiceKind::from_u8(((self.state.rng.step() % 8) + 1) as u8);
                    pool.add(dk, 1);
                }
            }
            self.state.players[who as usize].dice = pool;
        }
        let r0 = roll_args[0].reroll_count;
        let r1 = roll_args[1].reroll_count;
        if r0 > 0 {
            self.stack.push_frame(ContFrame::RollPhase {
                next_who: 1,
                rerolls_left: [r0, r1],
            });
            self.state.waiting = WaitingV2::RerollDice {
                who: 0,
                remaining: r0,
            };
            return;
        }
        if r1 > 0 {
            self.stack.push_frame(ContFrame::RollPhase {
                next_who: 2,
                rerolls_left: [0, r1],
            });
            self.state.waiting = WaitingV2::RerollDice {
                who: 1,
                remaining: r1,
            };
            return;
        }
        self.change_phase(PhaseKind::Action);
        self.enter_action_phase_with_nums(reg, nums);
    }

    fn enter_action_phase_with_nums(&mut self, reg: &RegistryV2, nums: &FastOpNums) {
        if self.state.is_terminal() {
            return;
        }
        if self.state.prev_phase == Some(PhaseKind::Roll) {
            self.stack.push_deferred(DeferredStep::EnterActionTurn);
            self.stack
                .push_deferred(DeferredStep::EmitSingleEvent(QueuedEventV2::SimplePhase {
                    trigger: TriggerOn::OnActionPhase,
                    who: self.state.current_turn,
                }));
            // Exact upstream `game.ts:672-674`: round 1 `settleEntry(true)` fires BEFORE `onActionPhase`.
            if self.state.round == 1 {
                let mut batch = EventBatchV2::default();
                {
                    let host_who = self.state.config.host_who;
                    let mut ctx = EngineCtx {
                        reg,
                        fast_op_nums: nums,
                        state: &mut self.state,
                        batch: &mut batch,
                        skill_ref: SkillRef::default(),
                        self_uid: Uid::NONE,
                        self_who: host_who,
                        targets: [Uid::NONE; 2],
                        target_len: 0,
                        event: CurrentEvent::None,
                        from_reaction: None,
                        is_charged_use: false,
                        is_plunging_use: false,
                        is_preview: false,
                        preview_aborted: false,
                    };
                    ctx.settle_entry(true);
                    ctx.settle_boundary();
                }
                if !batch.events_to_resolve.is_empty() {
                    self.stack
                        .push_events_slice(batch.events_to_resolve.as_slice());
                }
            }
        } else {
            self.enter_action_turn(reg, nums);
        }
    }

    fn enter_action_turn(&mut self, _reg: &RegistryV2, _nums: &FastOpNums) {
        self.flush_action_caused_ko();
        self.in_action_window = false;
        loop {
            if self.state.is_terminal() {
                return;
            }
            let who = self.state.current_turn & 1;
            if self.state.players[who as usize].declared_end {
                self.state.current_turn ^= 1;
                if self.check_both_declared_end_transition() {
                    return;
                }
                self.change_phase(PhaseKind::Action);
                continue;
            }
            if self.state.players[who as usize].skip_next_turn {
                self.state.players[who as usize].skip_next_turn = false;
                self.state.current_turn ^= 1;
                if self.check_both_declared_end_transition() {
                    return;
                }
                self.change_phase(PhaseKind::Action);
                continue;
            }
            self.stack
                .push_deferred(DeferredStep::AfterBeforeAction { who });
            self.stack.push_single_event(QueuedEventV2::SimplePhase {
                trigger: TriggerOn::OnBeforeAction,
                who,
            });
            return;
        }
    }

    fn after_before_action(&mut self, reg: &RegistryV2, nums: &FastOpNums, who: u8) {
        if self.state.is_terminal() {
            return;
        }
        let even_dice = self.state.players[who as usize]
            .dice
            .total()
            .is_multiple_of(2);
        self.state.players[who as usize].can_charged = even_dice;
        // Exact upstream `game.ts:713`: clear phase logs between `onBeforeAction` and action.
        self.clear_phase_logs();

        if let Some(rep_ref) = find_replacement_skill(reg, &mut self.state, who) {
            let rep_ev = QueuedEventV2::SimplePhase {
                trigger: TriggerOn::ReplaceAction,
                who,
            };
            self.stack.push_deferred(DeferredStep::FinishReplacedAction);
            let mut batch: Option<EventBatchV2> = None;
            resolve_skill_into_stack(
                reg,
                nums,
                &mut self.state,
                &mut self.stack,
                &mut batch,
                rep_ref,
                [Uid::NONE; 2],
                0,
                Some(&rep_ev),
                false,
                false,
            );
        } else {
            self.state.waiting = WaitingV2::Action { who };
        }
    }

    fn check_both_declared_end_transition(&mut self) -> bool {
        if self.state.players[0].declared_end && self.state.players[1].declared_end {
            // Exact upstream `game.ts:953-961`: reset both `declared_end` flags before entering EndPhase.
            self.state.players[0].declared_end = false;
            self.state.players[1].declared_end = false;
            self.change_phase(PhaseKind::End);
            self.stack.push_frame(ContFrame::EndPhase { step: 0 });
            return true;
        }
        false
    }

    fn finish_action_phase_iteration(&mut self, reg: &RegistryV2, nums: &FastOpNums) {
        if self.state.is_terminal() {
            return;
        }
        if self.check_both_declared_end_transition() {
            return;
        }
        self.change_phase(PhaseKind::Action);
        self.enter_action_turn(reg, nums);
    }

    fn execute_player_action_with_nums(
        &mut self,
        reg: &RegistryV2,
        nums: &FastOpNums,
        who: u8,
        act: CoreActionV2,
    ) -> Result<(), &'static str> {
        let p = &self.state.players[who as usize];
        let act_slot = p.active_slot().ok_or("no active character")?;
        let active_ch = p.characters[act_slot];
        let useful_mask = p.useful_elem_mask(reg);

        match act {
            CoreActionV2::UseSkill {
                skill_slot,
                target_uid,
                used_dice,
            } => {
                if is_skill_disabled(reg, &active_ch) {
                    return Err("active character skills are disabled");
                }
                let skills = initiative_skills_of_player(reg, &self.state, who, false);
                let picked = if skill_slot == u8::MAX {
                    skills.iter().copied().find(|&(_, _, _, is_tech)| is_tech)
                } else {
                    skills
                        .iter()
                        .copied()
                        .filter(|&(_, _, _, is_tech)| !is_tech)
                        .nth(skill_slot as usize)
                };
                let (caller_uid, caller_def_idx, skill_idx, is_tech) =
                    picked.ok_or("skill slot not found")?;
                let sk = &reg.skills[skill_idx as usize];
                let ic = sk.init_cfg.ok_or("skill missing init_cfg")?;
                let caller_area = EntityArea {
                    who,
                    kind: AreaKind::Characters,
                    host_uid: if is_tech { active_ch.uid } else { Uid::NONE },
                };
                let skill_ref = SkillRef {
                    caller_uid,
                    caller_area,
                    caller_def_idx,
                    skill_idx,
                    owner_kind: sk.owner_kind,
                    skill_kind: sk.skill_kind,
                    ..SkillRef::default()
                };
                let (is_charged, is_plunging) =
                    is_charged_plunging(reg, &self.state, who, skill_idx, PlungingKind::Eligible);
                let (targets, target_len) = if target_uid.is_some() {
                    ([target_uid, Uid::NONE], 1)
                } else {
                    ([Uid::NONE; 2], 0)
                };
                let target_area = find_entity_info(reg, &self.state, target_uid)
                    .map_or(EntityArea::NONE, |i| i.area);
                let mut mod_arg = ModifyActionArg {
                    who,
                    action_kind: if is_tech { 3 } else { 2 },
                    card_or_skill_uid: caller_uid,
                    card_or_skill_def: caller_def_idx,
                    skill_idx,
                    caller_uid,
                    caller_area,
                    target_uid,
                    target_area,
                    cost: ic.required_cost,
                    is_fast: ic.should_fast,
                    is_charged,
                    is_plunging,
                    snapshot_dice_cost: ic.required_cost.dice_total(),
                };
                let active_elem =
                    tag_bit::element_from_tags(reg.characters[active_ch.def_idx as usize].tags);
                let active_elem_mask = if (active_elem as u8) >= 1 && (active_elem as u8) <= 7 {
                    1u8 << (active_elem as u8)
                } else {
                    0
                };
                run_modify_action_phases(reg, nums, &mut self.state, &mut mod_arg, false);
                let skip = self.consume_action_cost(
                    reg,
                    who,
                    mod_arg.cost,
                    used_dice,
                    useful_mask,
                    active_elem_mask,
                )?;
                if !skip {
                    let action_ev = QueuedEventV2::Action {
                        who,
                        action_kind: mod_arg.action_kind,
                        card_or_skill_uid: caller_uid,
                        card_or_skill_def: caller_def_idx,
                        skill_idx,
                        is_fast: mod_arg.is_fast,
                        snapshot_dice_cost: mod_arg.snapshot_dice_cost,
                    };
                    self.stack.push_frame(ContFrame::AfterAction {
                        who,
                        fast: mod_arg.is_fast,
                        action_event: action_ev,
                    });
                    self.stack
                        .push_deferred(DeferredStep::AfterActionBeforeUseSkill {
                            who,
                            skill_ref,
                            targets,
                            target_len,
                            is_charged,
                            is_plunging,
                        });
                    self.stack.push_single_event(QueuedEventV2::UseSkill {
                        trigger: TriggerOn::OnBeforeUseSkill,
                        who,
                        via: skill_ref,
                        target_uid,
                        is_charged,
                        is_plunging,
                    });
                } else if !mod_arg.is_fast {
                    self.state.current_turn ^= 1;
                    self.finish_action_phase_iteration(reg, nums);
                } else {
                    self.finish_action_phase_iteration(reg, nums);
                }
                Ok(())
            }

            CoreActionV2::PlayCard {
                hand_idx,
                targets,
                target_len,
                used_dice,
            } => {
                let Some(&card) = p.hands.get(hand_idx as usize) else {
                    return Err("hand index out of range");
                };
                let ed = &reg.entities[card.def_idx as usize];
                let play_skill = ed.play_skill;
                if play_skill == INVALID_SKILL {
                    return Err("card has no play skill");
                }
                let sk = &reg.skills[play_skill as usize];
                let should_fast = sk.init_cfg.is_some_and(|c| c.should_fast);
                let (base_cost, _, _, att_effectless) =
                    effective_card_cost(reg, &self.state, who, card.uid, card.def_idx);
                let combat_effectless = ed.kind == EntityKind::EventCard
                    && p.combat_statuses.iter().any(|cs| {
                        (reg.entities[cs.def_idx as usize].tags & tag_bit::EVENT_EFFECTLESS) != 0
                    });
                let will_be_effectless = att_effectless || combat_effectless;
                let target_uid = if target_len > 0 {
                    targets[0]
                } else {
                    Uid::NONE
                };
                let target_area = find_entity_info(reg, &self.state, target_uid)
                    .map_or(EntityArea::NONE, |i| i.area);
                let mut mod_arg = ModifyActionArg {
                    who,
                    action_kind: 1,
                    card_or_skill_uid: card.uid,
                    card_or_skill_def: card.def_idx,
                    skill_idx: play_skill,
                    caller_uid: card.uid,
                    caller_area: EntityArea {
                        who,
                        kind: AreaKind::Hands,
                        host_uid: Uid::NONE,
                    },
                    target_uid,
                    target_area,
                    cost: base_cost,
                    is_fast: should_fast,
                    is_charged: false,
                    is_plunging: false,
                    snapshot_dice_cost: base_cost.dice_total(),
                };
                let active_elem =
                    tag_bit::element_from_tags(reg.characters[active_ch.def_idx as usize].tags);
                let active_elem_mask = if (active_elem as u8) >= 1 && (active_elem as u8) <= 7 {
                    1u8 << (active_elem as u8)
                } else {
                    0
                };
                run_modify_action_phases(reg, nums, &mut self.state, &mut mod_arg, false);
                let skip = self.consume_action_cost(
                    reg,
                    who,
                    mod_arg.cost,
                    used_dice,
                    useful_mask,
                    active_elem_mask,
                )?;
                if !skip {
                    let action_ev = QueuedEventV2::Action {
                        who,
                        action_kind: 1,
                        card_or_skill_uid: card.uid,
                        card_or_skill_def: card.def_idx,
                        skill_idx: play_skill,
                        is_fast: mod_arg.is_fast,
                        snapshot_dice_cost: mod_arg.snapshot_dice_cost,
                    };
                    self.stack.push_frame(ContFrame::AfterAction {
                        who,
                        fast: mod_arg.is_fast,
                        action_event: action_ev,
                    });
                    self.stack
                        .push_deferred(DeferredStep::AfterActionBeforePlayCard {
                            who,
                            card_uid: card.uid,
                            card_def: card.def_idx,
                            play_skill,
                            targets,
                            target_len,
                            will_be_effectless,
                            snapshot_dice_cost: mod_arg.snapshot_dice_cost,
                        });
                    self.stack.push_single_event(QueuedEventV2::PlayCard {
                        trigger: TriggerOn::OnBeforePlayCard,
                        who,
                        card_uid: card.uid,
                        card_def: card.def_idx,
                        target_uid,
                        target_area,
                        snapshot_dice_cost: mod_arg.snapshot_dice_cost,
                    });
                } else {
                    if !mod_arg.is_fast {
                        self.state.current_turn ^= 1;
                    }
                    self.finish_action_phase_iteration(reg, nums);
                }
                Ok(())
            }

            CoreActionV2::ElementalTuning { hand_idx, burn_die } => {
                let Some(&card) = p.hands.get(hand_idx as usize) else {
                    return Err("hand index out of range");
                };
                let (_, tuning_override, disable_tuning, _) =
                    effective_card_cost(reg, &self.state, who, card.uid, card.def_idx);
                if disable_tuning {
                    return Err("elemental tuning disabled on card");
                }
                let default_tuned =
                    tag_bit::element_from_tags(reg.characters[active_ch.def_idx as usize].tags);
                let target_dice = if tuning_override != DiceKind::Void {
                    tuning_override
                } else {
                    default_tuned
                };
                let allow_any = self.allow_tuning_any_dice[who as usize];

                // Determine exact die to burn.
                let actual_burn = if burn_die != DiceKind::Void && p.dice.count(burn_die) > 0 {
                    if !allow_any
                        && (burn_die == DiceKind::OmniOrAligned || burn_die == target_dice)
                    {
                        return Err("cannot tune omni or target element die");
                    }
                    burn_die
                } else {
                    let active_elem =
                        tag_bit::element_from_tags(reg.characters[active_ch.def_idx as usize].tags);
                    let active_elem_mask = if (active_elem as u8) >= 1 && (active_elem as u8) <= 7 {
                        1u8 << (active_elem as u8)
                    } else {
                        0
                    };
                    pick_auto_tuning_die(
                        p.dice,
                        target_dice,
                        allow_any,
                        useful_mask,
                        active_elem_mask,
                    )
                    .ok_or("no tunable die available")?
                };

                let mut tune_cost = ExactCost::ZERO;
                tune_cost.add(DiceKind::Void, 1);
                let mut mod_arg = ModifyActionArg {
                    who,
                    action_kind: 4,
                    card_or_skill_uid: card.uid,
                    card_or_skill_def: card.def_idx,
                    skill_idx: INVALID_SKILL,
                    caller_uid: card.uid,
                    caller_area: EntityArea {
                        who,
                        kind: AreaKind::Hands,
                        host_uid: Uid::NONE,
                    },
                    target_uid: Uid::NONE,
                    target_area: EntityArea::NONE,
                    cost: tune_cost,
                    is_fast: true,
                    is_charged: false,
                    is_plunging: false,
                    snapshot_dice_cost: 1,
                };
                run_modify_action_phases(reg, nums, &mut self.state, &mut mod_arg, false);
                let mut burn_pool = DicePoolV2::EMPTY;
                burn_pool.add_uncapped(actual_burn, 1);
                let skip = self.consume_action_cost(
                    reg,
                    who,
                    mod_arg.cost,
                    if mod_arg.cost.dice_total() > 0 {
                        Some(burn_pool)
                    } else {
                        Some(DicePoolV2::EMPTY)
                    },
                    useful_mask,
                    0,
                )?;
                if !skip {
                    self.state.opp_pub.tuned_count[who as usize] =
                        self.state.opp_pub.tuned_count[who as usize].saturating_add(1);
                    let (area, def_idx, snap_cost) = remove_entity_to_graveyard(
                        reg,
                        &mut self.state,
                        card.uid,
                    )
                    .unwrap_or((mod_arg.caller_area, card.def_idx, 0));
                    strip_card_attachments(&mut self.state, who, card.uid);
                    self.state.players[who as usize].dice.add(target_dice, 1);

                    let action_ev = QueuedEventV2::Action {
                        who,
                        action_kind: 4,
                        card_or_skill_uid: card.uid,
                        card_or_skill_def: card.def_idx,
                        skill_idx: INVALID_SKILL,
                        is_fast: mod_arg.is_fast,
                        snapshot_dice_cost: snap_cost,
                    };
                    self.stack.push_frame(ContFrame::AfterAction {
                        who,
                        fast: mod_arg.is_fast,
                        action_event: action_ev,
                    });
                    self.stack.push_single_event(QueuedEventV2::Dispose {
                        entity_uid: card.uid,
                        entity_area: area,
                        entity_def: def_idx,
                        reason: DisposeReason::ElementalTuning,
                        snapshot_dice_cost: snap_cost,
                        via: SkillRef::default(),
                    });
                } else {
                    if !mod_arg.is_fast {
                        self.state.current_turn ^= 1;
                    }
                    self.finish_action_phase_iteration(reg, nums);
                }
                Ok(())
            }

            CoreActionV2::SwitchActive { slot, used_dice } => {
                if (slot as usize) >= MAX_CHARS {
                    return Err("switchActive slot out of range");
                }
                let target_ch = p.characters[slot as usize];
                if !target_ch.alive || target_ch.uid == active_ch.uid {
                    return Err("invalid switchActive target");
                }
                let mut switch_cost = ExactCost::ZERO;
                switch_cost.add(DiceKind::Void, 1);
                let mut mod_arg = ModifyActionArg {
                    who,
                    action_kind: 0,
                    card_or_skill_uid: target_ch.uid,
                    card_or_skill_def: target_ch.def_idx,
                    skill_idx: INVALID_SKILL,
                    caller_uid: active_ch.uid,
                    caller_area: EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: Uid::NONE,
                    },
                    target_uid: target_ch.uid,
                    target_area: EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: Uid::NONE,
                    },
                    cost: switch_cost,
                    is_fast: false,
                    is_charged: false,
                    is_plunging: false,
                    snapshot_dice_cost: 1,
                };
                let target_elem =
                    tag_bit::element_from_tags(reg.characters[target_ch.def_idx as usize].tags);
                let target_elem_mask = if (target_elem as u8) >= 1 && (target_elem as u8) <= 7 {
                    1u8 << (target_elem as u8)
                } else {
                    0
                };
                run_modify_action_phases(reg, nums, &mut self.state, &mut mod_arg, false);
                let skip = self.consume_action_cost(
                    reg,
                    who,
                    mod_arg.cost,
                    used_dice,
                    useful_mask,
                    target_elem_mask,
                )?;
                if !skip {
                    let action_ev = QueuedEventV2::Action {
                        who,
                        action_kind: 0,
                        card_or_skill_uid: target_ch.uid,
                        card_or_skill_def: target_ch.def_idx,
                        skill_idx: INVALID_SKILL,
                        is_fast: mod_arg.is_fast,
                        snapshot_dice_cost: mod_arg.snapshot_dice_cost,
                    };
                    self.stack.push_frame(ContFrame::AfterAction {
                        who,
                        fast: mod_arg.is_fast,
                        action_event: action_ev,
                    });
                    let mut batch: Option<EventBatchV2> = None;
                    run_switch_active_immediate(
                        reg,
                        nums,
                        &mut self.state,
                        &mut self.stack,
                        &mut batch,
                        who,
                        target_ch.uid,
                        Some(mod_arg.is_fast),
                    );
                } else {
                    if !mod_arg.is_fast {
                        self.state.current_turn ^= 1;
                    }
                    self.finish_action_phase_iteration(reg, nums);
                }
                Ok(())
            }

            CoreActionV2::DeclareEnd => {
                self.state.players[who as usize].declared_end = true;
                if self.state.first_end_player == 255 {
                    self.state.first_end_player = who;
                }
                let action_ev = QueuedEventV2::Action {
                    who,
                    action_kind: 5,
                    card_or_skill_uid: Uid::NONE,
                    card_or_skill_def: INVALID_DEF,
                    skill_idx: INVALID_SKILL,
                    is_fast: false,
                    snapshot_dice_cost: 0,
                };
                self.stack.push_frame(ContFrame::AfterAction {
                    who,
                    fast: false,
                    action_event: action_ev,
                });
                self.stack.push_single_event(QueuedEventV2::SimplePhase {
                    trigger: TriggerOn::OnDeclareEnd,
                    who,
                });
                Ok(())
            }

            _ => Err("non-action variant submitted during Action phase"),
        }
    }

    /// Deduct dice, energy/specialEnergy, and legend cost (`game.ts:784-847`).
    /// Returns `Ok(true)` if `skip_action` triggered under `InsufficientDiceBehavior::SkipAction`.
    fn consume_action_cost(
        &mut self,
        reg: &RegistryV2,
        who: u8,
        cost: ExactCost,
        used_dice: Option<DicePoolV2>,
        useful_mask: u8,
        target_elem_mask: u8,
    ) -> Result<bool, &'static str> {
        let p_dice = self.state.players[who as usize].dice;
        let selected = match used_dice {
            Some(d) => d,
            None => p_dice
                .auto_select_with_target(cost, useful_mask, target_elem_mask)
                .unwrap_or(DicePoolV2::EMPTY),
        };

        // Check whether all selected dice still exist after `modifyAction0..4`.
        let mut enough = true;
        if cost.dice_total() > 0 {
            if selected.total() < cost.dice_total() {
                enough = false;
            } else {
                for lane in 0..8usize {
                    if p_dice.count_lane(lane) < selected.count_lane(lane) {
                        enough = false;
                        break;
                    }
                }
            }
        }

        let mut should_consume = true;
        let mut skip_action = false;
        if !enough {
            match self.state.config.insufficient_dice {
                InsufficientDiceBehavior::Throw => {
                    return Err("insufficient dice after action modification");
                }
                InsufficientDiceBehavior::SkipConsume => {
                    should_consume = false;
                }
                InsufficientDiceBehavior::SkipAction => {
                    should_consume = false;
                    skip_action = true;
                }
            }
        }

        if should_consume {
            if cost.dice_total() > 0 {
                self.state.players[who as usize]
                    .dice
                    .subtract_pool(selected);
            }

            // Deduct energy / specialEnergy.
            if let Some(act_slot) = self.state.players[who as usize].active_slot() {
                let ch = self.state.players[who as usize].characters[act_slot];
                let (req_e, cur_e, spec_var) = get_energy_status(reg, &self.state, &ch, cost);
                if req_e > 0 {
                    let next_e = (cur_e - i32::from(req_e)).max(0);
                    if spec_var != u8::MAX {
                        let _ = write_var_raw(reg, &mut self.state, ch.uid, spec_var, next_e);
                    } else {
                        self.state.players[who as usize].characters[act_slot].energy = next_e;
                    }
                }
            }

            // Deduct Legend.
            if cost.counts[DiceKind::Legend as usize] > 0 {
                self.state.players[who as usize].legend_used = true;
            }
        }

        Ok(skip_action)
    }

    /// Main zero-alloc continuation driver loop. Runs until game over or next player RPC prompt.
    fn drive_with_nums(&mut self, reg: &RegistryV2, nums: &FastOpNums) {
        let mut batch: Option<EventBatchV2> = None;
        for _ in 0..8192 {
            match step_resolver_frame(reg, nums, &mut self.state, &mut self.stack, &mut batch) {
                ResolverStep::Continue => continue,
                ResolverStep::Paused => {
                    self.flush_action_caused_ko();
                    ensure_listen_masks(reg, &mut self.state);
                    return;
                }
                ResolverStep::Deferred(step) => match step {
                    DeferredStep::AfterActionBeforeUseSkill {
                        who,
                        skill_ref,
                        targets,
                        target_len,
                        is_charged,
                        is_plunging,
                    } => {
                        let target_uid = if target_len > 0 {
                            targets[0]
                        } else {
                            Uid::NONE
                        };
                        self.stack.push_deferred(DeferredStep::EmitSingleEvent(
                            QueuedEventV2::UseSkill {
                                trigger: TriggerOn::OnUseSkill,
                                who,
                                via: skill_ref,
                                target_uid,
                                is_charged,
                                is_plunging,
                            },
                        ));
                        resolve_skill_into_stack(
                            reg,
                            nums,
                            &mut self.state,
                            &mut self.stack,
                            &mut batch,
                            skill_ref,
                            targets,
                            target_len,
                            None,
                            is_charged,
                            is_plunging,
                        );
                    }
                    DeferredStep::AfterActionBeforePlayCard {
                        who,
                        card_uid,
                        card_def,
                        play_skill,
                        targets,
                        target_len,
                        will_be_effectless,
                        snapshot_dice_cost,
                    } => {
                        let target_uid = if target_len > 0 {
                            targets[0]
                        } else {
                            Uid::NONE
                        };
                        let target_area = find_entity_info(reg, &self.state, target_uid)
                            .map_or(EntityArea::NONE, |i| i.area);
                        if let Some(bucket) = crate::encoder::threat_bucket_for_def(reg, card_def) {
                            let cnt = &mut self.state.public_played_buckets[who as usize][bucket];
                            *cnt = cnt.saturating_add(1);
                        }
                        self.stack.push_deferred(DeferredStep::EmitSingleEvent(
                            QueuedEventV2::PlayCard {
                                trigger: TriggerOn::OnPlayCard,
                                who,
                                card_uid,
                                card_def,
                                target_uid,
                                target_area,
                                snapshot_dice_cost,
                            },
                        ));
                        execute_play_card_body(
                            reg,
                            nums,
                            &mut self.state,
                            &mut self.stack,
                            &mut batch,
                            who,
                            card_uid,
                            card_def,
                            play_skill,
                            targets,
                            target_len,
                            will_be_effectless,
                        );
                    }
                    DeferredStep::FinishActionTurn { fast } => {
                        self.flush_action_caused_ko();
                        self.in_action_window = false;
                        if !fast {
                            self.state.current_turn ^= 1;
                        }
                        self.finish_action_phase_iteration(reg, nums);
                    }
                    DeferredStep::FinishReplacedAction => {
                        self.flush_action_caused_ko();
                        self.in_action_window = false;
                        self.state.current_turn ^= 1;
                        self.finish_action_phase_iteration(reg, nums);
                    }
                    DeferredStep::AfterRoundBegin => {
                        self.run_roll_phase_after_round_begin_with_nums(reg, nums);
                    }
                    DeferredStep::EnterActionTurn => {
                        self.enter_action_turn(reg, nums);
                    }
                    DeferredStep::AfterBeforeAction { who } => {
                        self.after_before_action(reg, nums, who);
                    }
                    DeferredStep::AfterInitActivesSwitch => {
                        self.state.round = self.state.round.saturating_add(1);
                        self.state.round_first_player = self.state.current_turn & 1;
                        self.change_phase(PhaseKind::Roll);
                        self.enter_roll_phase(reg);
                    }
                    _ => {}
                },
                ResolverStep::YieldToGame => {
                    let Some(top) = self.stack.top_frame().copied() else {
                        return;
                    };
                    match top {
                        ContFrame::InitHands { .. }
                        | ContFrame::InitActives { .. }
                        | ContFrame::RollPhase { .. } => {
                            return;
                        }
                        ContFrame::AfterAction {
                            fast, action_event, ..
                        } => {
                            self.stack.pop_frame();
                            self.stack
                                .push_deferred(DeferredStep::FinishActionTurn { fast });
                            self.stack.push_single_event(action_event);
                        }
                        ContFrame::EndPhase { step } => {
                            self.advance_end_phase_with_nums(reg, nums, step);
                        }
                        _ => return,
                    }
                }
            }
        }
    }

    /// Exact upstream `Game::endPhase` (`game.ts:966-1000`):
    /// step 0: `onEndPhase`
    /// step 1: draw 2 cards for `current_turn`
    /// step 2: draw 2 cards for `current_turn ^ 1`
    /// step 3: `onRoundEnd`
    /// step 4: reset `plunging` & `has_defeated`, clear `round_skill_log`, `round += 1`,
    ///         check `round >= max_rounds` -> `GameEnd`, else `Roll`.
    fn advance_end_phase_with_nums(&mut self, reg: &RegistryV2, nums: &FastOpNums, step: u8) {
        match step {
            0 => {
                if let Some(ContFrame::EndPhase { step: s }) = self.stack.top_frame_mut() {
                    *s = 1;
                }
                self.stack.push_single_event(QueuedEventV2::SimplePhase {
                    trigger: TriggerOn::OnEndPhase,
                    who: self.state.current_turn,
                });
            }
            1 | 2 => {
                if let Some(ContFrame::EndPhase { step: s }) = self.stack.top_frame_mut() {
                    *s = step + 1;
                }
                let who = if step == 1 {
                    self.state.current_turn & 1
                } else {
                    (self.state.current_turn & 1) ^ 1
                };
                let mut batch = EventBatchV2::default();
                {
                    let mut ctx = EngineCtx {
                        reg,
                        fast_op_nums: nums,
                        state: &mut self.state,
                        batch: &mut batch,
                        skill_ref: SkillRef::default(),
                        self_uid: Uid::NONE,
                        self_who: who,
                        targets: [Uid::NONE; 2],
                        target_len: 0,
                        event: CurrentEvent::None,
                        from_reaction: None,
                        is_charged_use: false,
                        is_plunging_use: false,
                        is_preview: false,
                        preview_aborted: false,
                    };
                    ctx.draw_cards(who, 2);
                    ctx.settle_boundary();
                }
                if !batch.events_to_resolve.is_empty() {
                    self.stack
                        .push_events_slice(batch.events_to_resolve.as_slice());
                }
            }
            3 => {
                if let Some(ContFrame::EndPhase { step: s }) = self.stack.top_frame_mut() {
                    *s = 4;
                }
                self.stack.push_single_event(QueuedEventV2::SimplePhase {
                    trigger: TriggerOn::OnRoundEnd,
                    who: self.state.current_turn,
                });
            }
            _ => {
                self.stack.pop_frame();
                for p in &mut self.state.players {
                    p.plunging = PlungingKind::None;
                    p.has_defeated = false;
                    p.round_skill_log.clear();
                }
                self.state.first_end_player = 255;
                self.state.round = self.state.round.saturating_add(1);
                if self.state.round >= u16::from(self.state.config.max_rounds) {
                    self.state.prev_phase = Some(self.state.phase);
                    self.state.phase = PhaseKind::GameEnd;
                    self.state.waiting = WaitingV2::GameOver;
                } else {
                    self.state.round_first_player = self.state.current_turn & 1;
                    self.change_phase(PhaseKind::Roll);
                    self.enter_roll_phase(reg);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Supporting Helpers
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CachedModListener {
    caller_uid: Uid,
    caller_area: EntityArea,
    caller_def_idx: DefIdx,
    skill_idx: SkillIdx,
    phase: u8,
    kind_mask: u8,
    who_mask: u8,
}

impl Default for CachedModListener {
    #[inline(always)]
    fn default() -> Self {
        Self {
            caller_uid: Uid::NONE,
            caller_area: EntityArea::NONE,
            caller_def_idx: INVALID_DEF,
            skill_idx: INVALID_SKILL,
            phase: 0,
            kind_mask: 0,
            who_mask: 0,
        }
    }
}

/// Hoisted per-state cache of active `ModifyAction0..4` listeners for zero-copy preview evaluation.
/// Collected once per `legal_actions_into` call in exact `collect_all_skills_v2` + phase order.
struct ModifyActionCache {
    entries: FixedVec<CachedModListener, 16>,
    action_kind_mask: [u8; 2],
    overflowed: bool,
}

impl ModifyActionCache {
    #[inline(always)]
    fn may_match(&self, who: u8, action_kind: u8) -> bool {
        self.overflowed || (self.action_kind_mask[who as usize] & (1u8 << action_kind)) != 0
    }

    #[inline]
    fn phase_of(trigger: TriggerOn) -> Option<u8> {
        match trigger {
            TriggerOn::ModifyAction0 => Some(0),
            TriggerOn::ModifyAction1 => Some(1),
            TriggerOn::ModifyAction2 => Some(2),
            TriggerOn::ModifyAction3 => Some(3),
            TriggerOn::ModifyAction4 => Some(4),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_skills(
        &mut self,
        reg: &RegistryV2,
        state: &GameStateV2,
        uid: Uid,
        area: EntityArea,
        def_idx: DefIdx,
        skills: &[SkillIdx],
        req_flag: u16,
        entity_alive: bool,
    ) {
        for &si in skills {
            let sk = &reg.skills[si as usize];
            let Some(phase) = Self::phase_of(sk.trigger_on) else {
                continue;
            };
            if req_flag != 0 && (sk.flags & req_flag) == 0 {
                continue;
            }
            let is_ext_mut = (sk.flags & skill_flag::IS_EXTENSION_MUTATE) != 0;
            if !is_ext_mut {
                if !entity_alive && (sk.flags & skill_flag::BYPASS_DEFEATED) == 0 {
                    continue;
                }
                if sk.usage_var != u8::MAX
                    && get_var_raw(reg, state, uid, sk.usage_var).unwrap_or(0) <= 0
                {
                    continue;
                }
                if sk.usage_per_round_var != u8::MAX
                    && get_var_raw(reg, state, uid, sk.usage_per_round_var).unwrap_or(0) <= 0
                {
                    continue;
                }
            }
            let kind_mask = if is_ext_mut {
                0b1_1111
            } else {
                match sk.detailed_event {
                    DetailedEvent::DeductOmniDiceSwitch | DetailedEvent::BeforeFastSwitch => 1 << 0,
                    DetailedEvent::DeductOmniDiceCard | DetailedEvent::DeductAllDiceCard => 1 << 1,
                    DetailedEvent::DeductVoidDiceSkill
                    | DetailedEvent::DeductElementDiceSkill
                    | DetailedEvent::DeductOmniDiceSkill => 1 << 2,
                    DetailedEvent::DeductOmniDiceTechnique => 1 << 3,
                    DetailedEvent::AddDice
                    | DetailedEvent::DeductElementDice
                    | DetailedEvent::DeductOmniDice
                    | DetailedEvent::Raw => 0b1_1111,
                    _ => 0,
                }
            };
            if kind_mask == 0 {
                continue;
            }
            let who_mask = if is_ext_mut || sk.listen_to == ListenTo::All {
                0b11
            } else {
                1u8 << area.who
            };
            let entry = CachedModListener {
                caller_uid: uid,
                caller_area: area,
                caller_def_idx: def_idx,
                skill_idx: si,
                phase,
                kind_mask,
                who_mask,
            };
            if !self.entries.push(entry) {
                self.overflowed = true;
            }
            if (who_mask & 1) != 0 {
                self.action_kind_mask[0] |= kind_mask;
            }
            if (who_mask & 2) != 0 {
                self.action_kind_mask[1] |= kind_mask;
            }
        }
    }

    fn push_char(&mut self, reg: &RegistryV2, state: &GameStateV2, who: u8, ch: &CharInst) {
        let cd = &reg.characters[ch.def_idx as usize];
        if (cd.listen_mask & MODIFY_ACTION_BITS) != 0 {
            let area = EntityArea {
                who,
                kind: AreaKind::Characters,
                host_uid: Uid::NONE,
            };
            self.push_skills(
                reg,
                state,
                ch.uid,
                area,
                ch.def_idx,
                cd.all_skills,
                0,
                ch.alive,
            );
        }
        for ce in ch.entities.iter() {
            let ed = &reg.entities[ce.def_idx as usize];
            if (ed.listen_mask & MODIFY_ACTION_BITS) != 0 {
                let area = EntityArea {
                    who,
                    kind: AreaKind::Characters,
                    host_uid: ch.uid,
                };
                self.push_skills(reg, state, ce.uid, area, ce.def_idx, ed.skills, 0, ch.alive);
            }
        }
    }

    #[inline]
    fn build(reg: &RegistryV2, state: &GameStateV2) -> Option<Self> {
        let dirty = state.players[0].listen_dirty || state.players[1].listen_dirty;
        let ext_mask = state.extensions.active_mask;
        if !dirty
            && ext_mask == 0
            && ((state.players[0].listen_mask | state.players[1].listen_mask) & MODIFY_ACTION_BITS)
                == 0
        {
            return None;
        }
        let mut cache = Self {
            entries: FixedVec::new(),
            action_kind_mask: [0; 2],
            overflowed: false,
        };

        let cur = state.current_turn;

        // 1. Active global extensions FIRST (matching `collect_all_skills_v2`).
        if ext_mask != 0 && state.players[cur as usize].active_char_uid.is_some() {
            for (ei, ext) in reg.extensions.iter().enumerate() {
                if (ext_mask & (1 << ei)) != 0 && (ext.listen_mask & MODIFY_ACTION_BITS) != 0 {
                    let area = EntityArea {
                        who: cur,
                        kind: AreaKind::Extensions,
                        host_uid: Uid::NONE,
                    };
                    cache.push_skills(
                        reg,
                        state,
                        Uid::NONE,
                        area,
                        INVALID_DEF,
                        ext.skills,
                        0,
                        true,
                    );
                }
            }
        }

        let rotated_slots = |p: &PlayerStateV2| -> [usize; MAX_CHARS] {
            let act = p.active_slot().unwrap_or(0);
            [act, (act + 1) % MAX_CHARS, (act + 2) % MAX_CHARS]
        };

        // 2. Defeated characters (both players `[cur, cur^1]`, rotated from active).
        for who in [cur, cur ^ 1] {
            let p = &state.players[who as usize];
            if !dirty && (p.listen_mask & MODIFY_ACTION_BITS) == 0 {
                continue;
            }
            for s in rotated_slots(p) {
                let ch = &p.characters[s];
                if !ch.alive {
                    cache.push_char(reg, state, who, ch);
                }
            }
        }

        // 3. Per-player live zones in exact `collect_all_skills_v2` order.
        for who in [cur, cur ^ 1] {
            let p = &state.players[who as usize];
            if !dirty && (p.listen_mask & MODIFY_ACTION_BITS) == 0 {
                continue;
            }
            let slots = rotated_slots(p);
            if p.characters[slots[0]].alive {
                cache.push_char(reg, state, who, &p.characters[slots[0]]);
            }
            for cs in p.combat_statuses.iter() {
                let ed = &reg.entities[cs.def_idx as usize];
                if (ed.listen_mask & MODIFY_ACTION_BITS) != 0 {
                    let area = EntityArea {
                        who,
                        kind: AreaKind::CombatStatuses,
                        host_uid: Uid::NONE,
                    };
                    cache.push_skills(reg, state, cs.uid, area, cs.def_idx, ed.skills, 0, true);
                }
            }
            for &s in &slots[1..] {
                if p.characters[s].alive {
                    cache.push_char(reg, state, who, &p.characters[s]);
                }
            }
            for sm in p.summons.iter() {
                let ed = &reg.entities[sm.def_idx as usize];
                if (ed.listen_mask & MODIFY_ACTION_BITS) != 0 {
                    let area = EntityArea {
                        who,
                        kind: AreaKind::Summons,
                        host_uid: Uid::NONE,
                    };
                    cache.push_skills(reg, state, sm.uid, area, sm.def_idx, ed.skills, 0, true);
                }
            }
            for sp in p.supports.iter() {
                let ed = &reg.entities[sp.def_idx as usize];
                if (ed.listen_mask & MODIFY_ACTION_BITS) != 0 {
                    let area = EntityArea {
                        who,
                        kind: AreaKind::Supports,
                        host_uid: Uid::NONE,
                    };
                    cache.push_skills(reg, state, sp.uid, area, sp.def_idx, ed.skills, 0, true);
                }
            }
            if dirty || (p.hand_pile_listen_mask & MODIFY_ACTION_BITS) != 0 {
                let has_atts = !p.attachments.is_empty();
                for c in p.hands.iter() {
                    let ed = &reg.entities[c.def_idx as usize];
                    if (ed.hand_listen_mask & MODIFY_ACTION_BITS) != 0 {
                        let area = EntityArea {
                            who,
                            kind: AreaKind::Hands,
                            host_uid: Uid::NONE,
                        };
                        cache.push_skills(
                            reg,
                            state,
                            c.uid,
                            area,
                            c.def_idx,
                            ed.skills,
                            skill_flag::ENABLE_HAND,
                            true,
                        );
                    }
                    if has_atts {
                        for a in p.attachments.iter() {
                            if a.host_uid == c.uid {
                                let aed = &reg.entities[a.def_idx as usize];
                                if (aed.listen_mask & MODIFY_ACTION_BITS) != 0 {
                                    let area = EntityArea {
                                        who,
                                        kind: AreaKind::Hands,
                                        host_uid: c.uid,
                                    };
                                    cache.push_skills(
                                        reg, state, a.uid, area, a.def_idx, aed.skills, 0, true,
                                    );
                                }
                            }
                        }
                    }
                }
                for c in p.pile.as_slice().iter().rev() {
                    let ed = &reg.entities[c.def_idx as usize];
                    if (ed.pile_listen_mask & MODIFY_ACTION_BITS) != 0 {
                        let area = EntityArea {
                            who,
                            kind: AreaKind::Pile,
                            host_uid: Uid::NONE,
                        };
                        cache.push_skills(
                            reg,
                            state,
                            c.uid,
                            area,
                            c.def_idx,
                            ed.skills,
                            skill_flag::ENABLE_PILE,
                            true,
                        );
                    }
                    if has_atts {
                        for a in p.attachments.iter() {
                            if a.host_uid == c.uid {
                                let aed = &reg.entities[a.def_idx as usize];
                                if (aed.listen_mask & MODIFY_ACTION_BITS) != 0 {
                                    let area = EntityArea {
                                        who,
                                        kind: AreaKind::Pile,
                                        host_uid: c.uid,
                                    };
                                    cache.push_skills(
                                        reg, state, a.uid, area, a.def_idx, aed.skills, 0, true,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        if cache.entries.is_empty() && !cache.overflowed {
            return None;
        }

        // Stable insertion sort by `phase` (0..5), preserving exact `collect_all_skills_v2` order within each phase.
        let n = cache.entries.len();
        if n > 1 {
            let slice = cache.entries.as_mut_slice();
            for i in 1..n {
                let mut j = i;
                while j > 0 && slice[j].phase < slice[j - 1].phase {
                    slice.swap(j - 1, j);
                    j -= 1;
                }
            }
        }
        Some(cache)
    }

    #[inline(never)]
    fn fallback_with_scratch(
        reg: &RegistryV2,
        nums: &FastOpNums,
        state: &GameStateV2,
        mut mod_arg: ModifyActionArg,
        scratch_slot: &mut Option<GameStateV2>,
    ) -> (ExactCost, bool) {
        let scratch = match scratch_slot {
            Some(s) => {
                state.copy_active_into(s);
                s
            }
            None => scratch_slot.insert(*state),
        };
        ensure_listen_masks(reg, scratch);
        if ((scratch.players[0].listen_mask | scratch.players[1].listen_mask) & MODIFY_ACTION_BITS)
            == 0
        {
            return (mod_arg.cost, mod_arg.is_fast);
        }
        run_modify_action_phases(reg, nums, scratch, &mut mod_arg, true);
        (mod_arg.cost, mod_arg.is_fast)
    }

    /// Zero-copy pure-RO `ModifyAction0..4` evaluator with conservative scratch fallback
    /// whenever a non-pure hook fires or a multi-listener usage/disposal hazard exists.
    #[inline]
    fn precalculate(
        &self,
        reg: &RegistryV2,
        nums: &FastOpNums,
        state: &GameStateV2,
        mut mod_arg: ModifyActionArg,
        scratch_slot: &mut Option<GameStateV2>,
    ) -> (ExactCost, bool) {
        let kind_bit = 1u8 << mod_arg.action_kind;
        if !self.overflowed && (self.action_kind_mask[mod_arg.who as usize] & kind_bit) == 0 {
            return (mod_arg.cost, mod_arg.is_fast);
        }
        if self.overflowed {
            return Self::fallback_with_scratch(reg, nums, state, mod_arg, scratch_slot);
        }

        let orig_cost = mod_arg.cost;
        let orig_fast = mod_arg.is_fast;
        let who_bit = 1u8 << mod_arg.who;
        let mut mutated_uids = [Uid::NONE; 4];
        let mut mutated_len = 0usize;

        for entry in self.entries.iter() {
            if (entry.kind_mask & kind_bit) == 0 || (entry.who_mask & who_bit) == 0 {
                continue;
            }
            let sk = &reg.skills[entry.skill_idx as usize];
            if (sk.flags & skill_flag::IS_EXTENSION_MUTATE) != 0 {
                mod_arg.cost = orig_cost;
                mod_arg.is_fast = orig_fast;
                return Self::fallback_with_scratch(reg, nums, state, mod_arg, scratch_slot);
            }
            if !eval_detailed_event_modify_action(sk, entry.caller_uid, entry.caller_area, &mod_arg)
            {
                continue;
            }
            let is_pure = (sk.flags & skill_flag::PURE_RO_MODIFY_ACTION) != 0;
            let has_filter = sk.filter_idx != INVALID_FILTER;
            if mutated_len > 0
                && (!is_pure
                    || has_filter
                    || mutated_uids[..mutated_len].contains(&entry.caller_uid))
            {
                mod_arg.cost = orig_cost;
                mod_arg.is_fast = orig_fast;
                return Self::fallback_with_scratch(reg, nums, state, mod_arg, scratch_slot);
            }
            if has_filter {
                let skill_ref = SkillRef {
                    caller_uid: entry.caller_uid,
                    caller_area: entry.caller_area,
                    caller_def_idx: entry.caller_def_idx,
                    skill_idx: entry.skill_idx,
                    owner_kind: sk.owner_kind,
                    skill_kind: sk.skill_kind,
                    ..SkillRef::default()
                };
                let fctx = FilterCtx {
                    reg,
                    state,
                    skill_ref,
                    self_uid: entry.caller_uid,
                    self_who: entry.caller_area.who,
                    targets: [Uid::NONE; 2],
                    target_len: 0,
                    event: CurrentEventRo::ModifyAction(&mod_arg),
                    from_reaction: None,
                    is_charged_use: mod_arg.is_charged,
                    is_plunging_use: mod_arg.is_plunging,
                    is_preview: true,
                };
                if !run_compiled_filter(&fctx, sk.filter_idx) {
                    continue;
                }
            }
            if !is_pure {
                mod_arg.cost = orig_cost;
                mod_arg.is_fast = orig_fast;
                return Self::fallback_with_scratch(reg, nums, state, mod_arg, scratch_slot);
            }
            let ran = run_pure_modify_action(sk.hook_idx, nums, &mut mod_arg);
            debug_assert!(
                ran,
                "PURE_RO_MODIFY_ACTION hook {} missing from run_pure_modify_action",
                sk.hook_idx
            );
            if (sk.flags & (skill_flag::AUTO_DEC_USAGE | skill_flag::AUTO_DEC_USAGE_PER_ROUND)) != 0
            {
                if mutated_len >= mutated_uids.len() {
                    mod_arg.cost = orig_cost;
                    mod_arg.is_fast = orig_fast;
                    return Self::fallback_with_scratch(reg, nums, state, mod_arg, scratch_slot);
                }
                mutated_uids[mutated_len] = entry.caller_uid;
                mutated_len += 1;
            }
        }
        (mod_arg.cost, mod_arg.is_fast)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_filter_readonly(
    reg: &RegistryV2,
    state: &GameStateV2,
    skill_ref: SkillRef,
    who: u8,
    targets: [Uid; 2],
    target_len: u8,
    is_charged: bool,
    is_plunging: bool,
) -> bool {
    let sk = &reg.skills[skill_ref.skill_idx as usize];
    if sk.trigger_on == TriggerOn::Initiative {
        if sk.usage_var != u8::MAX
            && get_var_raw(reg, state, skill_ref.caller_uid, sk.usage_var).unwrap_or(0) <= 0
        {
            return false;
        }
        if sk.usage_per_round_var != u8::MAX
            && get_var_raw(reg, state, skill_ref.caller_uid, sk.usage_per_round_var).unwrap_or(0)
                <= 0
        {
            return false;
        }
        let simple_init = sk.init_cfg.is_none_or(|ic| {
            ic.talent_active_chars.is_empty() && matches!(ic.food_mode, FoodMode::None)
        });
        if simple_init
            && sk.filter_idx == INVALID_FILTER
            && matches!(
                sk.builtin,
                BuiltinSkill::None
                    | BuiltinSkill::PlayCardEquipment { .. }
                    | BuiltinSkill::PlayCardSupport { .. }
            )
        {
            return true;
        }
    }
    let ctx = FilterCtx {
        reg,
        state,
        skill_ref,
        self_uid: skill_ref.caller_uid,
        self_who: who,
        targets,
        target_len,
        event: CurrentEventRo::None,
        from_reaction: None,
        is_charged_use: is_charged,
        is_plunging_use: is_plunging,
        is_preview: true,
    };
    ctx.eval_skill_filter(skill_ref.skill_idx)
}

/// Exact upstream `getEnergyStatus(cost, character)` (`utils.ts:776-793`).
fn get_energy_status(
    reg: &RegistryV2,
    state: &GameStateV2,
    ch: &CharInst,
    cost: ExactCost,
) -> (u8, i32, u8) {
    let spec_req = cost.counts[DiceKind::SpecialEnergy as usize];
    let spec_var = reg.characters[ch.def_idx as usize].special_energy_var;
    if spec_req > 0 {
        let cur = if spec_var != u8::MAX {
            get_var_raw(reg, state, ch.uid, spec_var).unwrap_or(0)
        } else {
            ch.energy
        };
        (spec_req, cur, spec_var)
    } else {
        let req = cost.counts[DiceKind::Energy as usize];
        (req, ch.energy, u8::MAX)
    }
}

fn can_afford_action(
    reg: &RegistryV2,
    state: &GameStateV2,
    who: u8,
    active_ch: &CharInst,
    cost: ExactCost,
    useful_mask: u8,
) -> bool {
    let p = &state.players[who as usize];
    if cost.dice_total() > 0 && p.dice.auto_select(cost, useful_mask).is_none() {
        return false;
    }
    let (req_e, cur_e, _) = get_energy_status(reg, state, active_ch, cost);
    if cur_e < i32::from(req_e) {
        return false;
    }
    if cost.counts[DiceKind::Legend as usize] > 0 && p.legend_used {
        return false;
    }
    true
}

fn can_afford_tuning(
    mut pool: DicePoolV2,
    cost: ExactCost,
    target_dice: DiceKind,
    allow_any: bool,
    useful_mask: u8,
) -> bool {
    if cost.dice_total() == 0 {
        return true;
    }
    if !allow_any {
        let omni_c = pool.count(DiceKind::OmniOrAligned);
        pool.remove(DiceKind::OmniOrAligned, omni_c);
        if target_dice != DiceKind::Void && target_dice != DiceKind::OmniOrAligned {
            let tgt_c = pool.count(target_dice);
            pool.remove(target_dice, tgt_c);
        }
    }
    pool.auto_select(cost, useful_mask).is_some()
}

pub(crate) fn pick_auto_tuning_die(
    pool: DicePoolV2,
    target_dice: DiceKind,
    allow_any: bool,
    useful_mask: u8,
    active_elem_mask: u8,
) -> Option<DiceKind> {
    let mut allowed = pool;
    if !allow_any {
        let omni_c = allowed.count(DiceKind::OmniOrAligned);
        allowed.remove(DiceKind::OmniOrAligned, omni_c);
        if target_dice != DiceKind::Void && target_dice != DiceKind::OmniOrAligned {
            let tgt_c = allowed.count(target_dice);
            allowed.remove(target_dice, tgt_c);
        }
    }
    let mut one_void = ExactCost::ZERO;
    one_void.add(DiceKind::Void, 1);
    let used = allowed.auto_select_with_target(one_void, useful_mask, active_elem_mask)?;
    for e in 1..=7u8 {
        let dk = DiceKind::from_u8(e);
        if used.count(dk) > 0 {
            return Some(dk);
        }
    }
    if used.count(DiceKind::OmniOrAligned) > 0 {
        Some(DiceKind::OmniOrAligned)
    } else {
        None
    }
}

/// Run `modifyAction0..4` phases synchronously, listener-gated per phase.
fn run_modify_action_phases(
    reg: &RegistryV2,
    nums: &FastOpNums,
    state: &mut GameStateV2,
    mod_arg: &mut ModifyActionArg,
    is_preview: bool,
) {
    ensure_listen_masks(reg, state);
    if ((state.players[0].listen_mask | state.players[1].listen_mask) & MODIFY_ACTION_BITS) == 0 {
        return;
    }
    const PHASES: [TriggerOn; 5] = [
        TriggerOn::ModifyAction0,
        TriggerOn::ModifyAction1,
        TriggerOn::ModifyAction2,
        TriggerOn::ModifyAction3,
        TriggerOn::ModifyAction4,
    ];
    let mut batch_slot: Option<EventBatchV2> = None;
    for trigger in PHASES {
        ensure_listen_masks(reg, state);
        if ((state.players[0].listen_mask | state.players[1].listen_mask) & trigger.bit()) == 0 {
            continue;
        }
        let listeners = collect_all_skills_v2(reg, state, trigger);
        for &entry in listeners.iter() {
            let skill_ref = build_listener_skill_ref(reg, state, entry, None);
            let is_charged_use = mod_arg.is_charged;
            let is_plunging_use = mod_arg.is_plunging;
            let passes = FilterCtx {
                reg,
                state,
                skill_ref,
                self_uid: skill_ref.caller_uid,
                self_who: skill_ref.caller_area.who,
                targets: [Uid::NONE; 2],
                target_len: 0,
                event: CurrentEventRo::ModifyAction(mod_arg),
                from_reaction: None,
                is_charged_use,
                is_plunging_use,
                is_preview,
            }
            .eval_skill_filter(entry.skill_idx);
            if !passes {
                continue;
            }
            let batch = batch_slot.get_or_insert_with(EventBatchV2::default);
            batch.reset();
            {
                let mut ctx = EngineCtx {
                    reg,
                    fast_op_nums: nums,
                    state,
                    batch,
                    skill_ref,
                    self_uid: skill_ref.caller_uid,
                    self_who: skill_ref.caller_area.who,
                    targets: [Uid::NONE; 2],
                    target_len: 0,
                    event: CurrentEvent::ModifyAction(mod_arg),
                    from_reaction: None,
                    is_charged_use,
                    is_plunging_use,
                    is_preview,
                    preview_aborted: false,
                };
                ctx.run_skill_with_lifecycle(entry.skill_idx);
                ctx.settle_boundary();
            }
            if !is_preview && !batch.events_to_resolve.is_empty() {
                drain_sync_events(reg, nums, state, batch.events_to_resolve.as_slice());
            }
        }
    }
}

/// Run `modifyRoll` listeners synchronously for one player.
fn run_modify_roll(
    reg: &RegistryV2,
    nums: &FastOpNums,
    state: &mut GameStateV2,
    roll_arg: &mut ModifyRollArg,
) {
    let listeners = collect_all_skills_v2(reg, state, TriggerOn::ModifyRoll);
    let mut batch_slot: Option<EventBatchV2> = None;
    for &entry in listeners.iter() {
        let skill_ref = build_listener_skill_ref(reg, state, entry, None);
        let passes = FilterCtx {
            reg,
            state,
            skill_ref,
            self_uid: skill_ref.caller_uid,
            self_who: skill_ref.caller_area.who,
            targets: [Uid::NONE; 2],
            target_len: 0,
            event: CurrentEventRo::ModifyRoll(roll_arg),
            from_reaction: None,
            is_charged_use: false,
            is_plunging_use: false,
            is_preview: false,
        }
        .eval_skill_filter(entry.skill_idx);
        if !passes {
            continue;
        }
        let batch = batch_slot.get_or_insert_with(EventBatchV2::default);
        batch.reset();
        {
            let mut ctx = EngineCtx {
                reg,
                fast_op_nums: nums,
                state,
                batch,
                skill_ref,
                self_uid: skill_ref.caller_uid,
                self_who: skill_ref.caller_area.who,
                targets: [Uid::NONE; 2],
                target_len: 0,
                event: CurrentEvent::ModifyRoll(roll_arg),
                from_reaction: None,
                is_charged_use: false,
                is_plunging_use: false,
                is_preview: false,
                preview_aborted: false,
            };
            ctx.run_skill_with_lifecycle(entry.skill_idx);
            ctx.settle_boundary();
        }
        if !batch.events_to_resolve.is_empty() {
            drain_sync_events(reg, nums, state, batch.events_to_resolve.as_slice());
        }
    }
}

/// Synchronously drain non-RPC sub-events produced inside `modifyAction0..4` / `modifyRoll`.
fn drain_sync_events(
    reg: &RegistryV2,
    nums: &FastOpNums,
    state: &mut GameStateV2,
    events: &[QueuedEventV2],
) {
    let mut sub_stack = ContStack::new();
    let mut batch: Option<EventBatchV2> = None;
    sub_stack.push_events_slice(events);
    for _ in 0..512 {
        match step_resolver_frame(reg, nums, state, &mut sub_stack, &mut batch) {
            ResolverStep::Continue => continue,
            _ => break,
        }
    }
}

fn locate_uid(state: &GameStateV2, loc: EntityLocatorV2) -> Option<Uid> {
    match loc {
        EntityLocatorV2::Character { who, slot } => state
            .players
            .get(who as usize)?
            .characters
            .get(slot as usize)
            .map(|c| c.uid),
        EntityLocatorV2::CharEntity {
            who,
            slot,
            sub_slot,
        } => state
            .players
            .get(who as usize)?
            .characters
            .get(slot as usize)?
            .entities
            .get(sub_slot as usize)
            .map(|e| e.uid),
        EntityLocatorV2::Hand { who, slot } => state
            .players
            .get(who as usize)?
            .hands
            .get(slot as usize)
            .map(|c| c.uid),
        EntityLocatorV2::HandAttachment {
            who,
            slot,
            sub_slot,
        } => {
            let p = state.players.get(who as usize)?;
            let host = p.hands.get(slot as usize)?.uid;
            p.attachments
                .iter()
                .filter(|a| a.host_uid == host)
                .nth(sub_slot as usize)
                .map(|a| a.uid)
        }
        EntityLocatorV2::Pile { who, slot } => state
            .players
            .get(who as usize)?
            .pile
            .get(slot as usize)
            .map(|c| c.uid),
        EntityLocatorV2::PileAttachment {
            who,
            slot,
            sub_slot,
        } => {
            let p = state.players.get(who as usize)?;
            let host = p.pile.get(slot as usize)?.uid;
            p.attachments
                .iter()
                .filter(|a| a.host_uid == host)
                .nth(sub_slot as usize)
                .map(|a| a.uid)
        }
        EntityLocatorV2::Summon { who, slot } => state
            .players
            .get(who as usize)?
            .summons
            .get(slot as usize)
            .map(|s| s.uid),
        EntityLocatorV2::Support { who, slot } => state
            .players
            .get(who as usize)?
            .supports
            .get(slot as usize)
            .map(|s| s.uid),
        EntityLocatorV2::CombatStatus { who, slot } => state
            .players
            .get(who as usize)?
            .combat_statuses
            .get(slot as usize)
            .map(|s| s.uid),
    }
}
