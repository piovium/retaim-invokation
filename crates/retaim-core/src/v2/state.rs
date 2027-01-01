// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation `Copy` GameState for the v2 GTS-compiled EventBatch micro-kernel.
// Exact capacities verified against all 166 active GI v7.3.0 `.gts` files.

use super::defs::*;
use super::types::*;
use crate::fixed_vec::FixedVec;

pub const MAX_CHARS: usize = 3;
pub const MAX_CHAR_ENTITIES: usize = 12;
pub const MAX_COMBAT_STATUSES: usize = 12;
pub const MAX_SUMMONS: usize = 4;
pub const MAX_SUPPORTS: usize = 4;
pub const MAX_HANDS: usize = 12; // 10 cap + temporary 11th before overflow + forImmediatePlay
pub const MAX_PILE: usize = 64;
pub const MAX_ATTACHMENTS_PER_PLAYER: usize = 24;
pub const MAX_REMOVED_PER_PLAYER: usize = 24;
pub const MAX_ROUND_SKILL_LOG: usize = 24;
pub const MAX_PHASE_DAMAGE_LOG: usize = 24;
pub const MAX_PHASE_REACTION_LOG: usize = 24;
pub const MAX_INITIAL_PILE: usize = 30;
pub const MAX_DICE: u8 = 16;

/// Exact upstream `minstd_rand` LCG (`packages/core/src/base/random.ts`), preserving `seed == 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RngV2 {
    state: u32,
}

impl RngV2 {
    const A: u64 = 48_271;
    const M: u64 = 2_147_483_647;

    #[inline(always)]
    pub const fn new_exact(seed: u32) -> Self {
        Self { state: seed }
    }

    #[inline(always)]
    pub const fn raw_state(self) -> u32 {
        self.state
    }

    #[inline(always)]
    pub fn step(&mut self) -> u32 {
        self.state = ((Self::A * u64::from(self.state)) % Self::M) as u32;
        self.state
    }

    /// Upstream `StateMutator::random(n)` -> `step() % n`.
    #[inline(always)]
    pub fn next_bound(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            self.step();
            return 0;
        }
        (self.step() as usize) % bound
    }

    /// Upstream `StateMutator::shuffle` (Fisher-Yates from `len-1` down to `1`).
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_bound(i + 1);
            slice.swap(i, j);
        }
    }

    /// Upstream `StateMutator::randomSubset` (partial Fisher-Yates tail).
    pub fn shuffle_tail<T>(&mut self, slice: &mut [T], count: usize) -> usize {
        let take = count.min(slice.len());
        let stop = slice.len() - take;
        for i in (stop..slice.len()).rev() {
            let j = self.next_bound(i + 1);
            slice.swap(i, j);
        }
        stop
    }
}

/// Compact 8-byte SWAR dice pool matching upstream `DiceType` counts (`1..=8`: Cryo..Dendro + Omni).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct DicePoolV2 {
    /// Byte lane 0 = Omni (DiceKind::OmniOrAligned = 8); lanes 1..=7 = Cryo..=Dendro.
    lanes: u64,
}

impl DicePoolV2 {
    pub const EMPTY: Self = Self { lanes: 0 };

    #[inline(always)]
    const fn try_lane(kind: DiceKind) -> Option<usize> {
        match kind {
            DiceKind::OmniOrAligned => Some(0),
            DiceKind::Cryo => Some(1),
            DiceKind::Hydro => Some(2),
            DiceKind::Pyro => Some(3),
            DiceKind::Electro => Some(4),
            DiceKind::Anemo => Some(5),
            DiceKind::Geo => Some(6),
            DiceKind::Dendro => Some(7),
            DiceKind::Void | DiceKind::Energy | DiceKind::Legend | DiceKind::SpecialEnergy => None,
        }
    }

    #[inline(always)]
    pub const fn count(self, kind: DiceKind) -> u8 {
        match Self::try_lane(kind) {
            Some(lane) => ((self.lanes >> (lane * 8)) & 0xFF) as u8,
            None => 0,
        }
    }

    #[inline(always)]
    pub const fn count_lane(self, lane: usize) -> u8 {
        ((self.lanes >> (lane * 8)) & 0xFF) as u8
    }

    #[inline(always)]
    pub const fn total(self) -> u8 {
        let mut s = 0u8;
        let mut i = 0;
        while i < 8 {
            s = s.saturating_add(self.count_lane(i));
            i += 1;
        }
        s
    }

    #[inline(always)]
    pub fn add(&mut self, kind: DiceKind, n: u8) {
        let Some(lane) = Self::try_lane(kind) else {
            debug_assert!(
                false,
                "DicePoolV2::add called with non-pool dice kind {kind:?}"
            );
            return;
        };
        let avail = MAX_DICE.saturating_sub(self.total());
        let add = n.min(avail);
        if add > 0 {
            self.lanes += u64::from(add) << (lane * 8);
        }
    }

    #[inline(always)]
    pub fn add_uncapped(&mut self, kind: DiceKind, n: u8) {
        let Some(lane) = Self::try_lane(kind) else {
            debug_assert!(
                false,
                "DicePoolV2::add_uncapped called with non-pool dice kind {kind:?}"
            );
            return;
        };
        self.lanes += u64::from(n) << (lane * 8);
    }

    #[inline(always)]
    pub fn remove(&mut self, kind: DiceKind, n: u8) -> u8 {
        let Some(lane) = Self::try_lane(kind) else {
            debug_assert!(
                false,
                "DicePoolV2::remove called with non-pool dice kind {kind:?}"
            );
            return 0;
        };
        let cur = self.count_lane(lane);
        let sub = cur.min(n);
        if sub > 0 {
            self.lanes -= u64::from(sub) << (lane * 8);
        }
        sub
    }

    #[inline(always)]
    pub fn subtract_pool(&mut self, other: Self) {
        self.lanes = self.lanes.wrapping_sub(other.lanes);
    }

    /// Emit sorted dice matching exact upstream `sortDice(player, dice)` (`utils.ts:1077`):
    /// Omni first -> useful team elements -> higher count -> Cryo(1)..Dendro(7).
    pub fn to_sorted_vec(self, useful_elem_mask: u8) -> FixedVec<DiceKind, 16> {
        let mut out = FixedVec::<DiceKind, 16>::new();
        for _ in 0..self.count_lane(0) {
            out.push(DiceKind::OmniOrAligned);
        }
        let mut elems = [1u8, 2, 3, 4, 5, 6, 7];
        // Insertion sort 7 elements by exact upstream key
        for i in 1..7 {
            let mut j = i;
            while j > 0 {
                let a = elems[j - 1];
                let b = elems[j];
                let key = |e: u8| {
                    let useful = if (useful_elem_mask & (1 << e)) != 0 {
                        0u8
                    } else {
                        1u8
                    };
                    let neg_cnt = 255u8 - self.count_lane(e as usize);
                    (useful, neg_cnt, DiceKind::from_u8(e).dice_index())
                };
                if key(b) < key(a) {
                    elems.swap(j - 1, j);
                    j -= 1;
                } else {
                    break;
                }
            }
        }
        for e in elems {
            let dk = DiceKind::from_u8(e);
            for _ in 0..self.count_lane(e as usize) {
                out.push(dk);
            }
        }
        out
    }

    /// Exact upstream `chooseDiceValue` (`packages/utils/src/dice.ts:43-150`).
    /// `target_elem_mask` is the single-bit mask for the active character's element (or switch target's element).
    pub fn auto_select(self, cost: ExactCost, useful_elem_mask: u8) -> Option<Self> {
        self.auto_select_with_target(cost, useful_elem_mask, 0)
    }

    pub fn auto_select_with_target(
        self,
        cost: ExactCost,
        useful_elem_mask: u8,
        target_elem_mask: u8,
    ) -> Option<Self> {
        let mut rem = self;
        let mut used = Self::EMPTY;
        // 1. Specific elemental requirements (Cryo..=Dendro)
        for e in 1..=7u8 {
            let mut need = cost.counts[e as usize];
            if need == 0 {
                continue;
            }
            let dk = DiceKind::from_u8(e);
            let take = rem.remove(dk, need);
            used.add_uncapped(dk, take);
            need -= take;
            if need > 0 {
                let take_omni = rem.remove(DiceKind::OmniOrAligned, need);
                used.add_uncapped(DiceKind::OmniOrAligned, take_omni);
                need -= take_omni;
            }
            if need > 0 {
                return None;
            }
        }
        // 2. Aligned requirement (`packages/utils/src/dice.ts:90-123`):
        // Sort remaining non-Omni dice by:
        //   [+useful, count >= req ? -1 : 0, +target, |count - req|, diceIndex]
        let aligned = cost.counts[DiceKind::OmniOrAligned as usize];
        if aligned > 0 {
            let omni_avail = rem.count_lane(0);
            let min_same = aligned.saturating_sub(omni_avail);
            let mut best: Option<(u8, u8, u8, u8, u8, u8, u8)> = None;
            for e in 1..=7u8 {
                let c = rem.count_lane(e as usize);
                let orig_had = self.count_lane(e as usize) > 0;
                if !orig_had || c < min_same {
                    continue;
                }
                let is_useful = u8::from((useful_elem_mask & (1 << e)) != 0);
                let enough_alone = u8::from(c < aligned); // 0 if >= aligned, 1 if < aligned
                let is_target = u8::from((target_elem_mask & (1 << e)) != 0);
                let diff = c.abs_diff(aligned);
                let d_idx = DiceKind::from_u8(e).dice_index();
                let cand = (is_useful, enough_alone, is_target, diff, d_idx, e, c);
                if best.is_none_or(|b| cand < b) {
                    best = Some(cand);
                }
            }
            if let Some((_, _, _, _, _, chosen_e, c)) = best {
                let dk = DiceKind::from_u8(chosen_e);
                let take_e = c.min(aligned);
                let omni_need = aligned - take_e;
                rem.remove(dk, take_e);
                used.add_uncapped(dk, take_e);
                if omni_need > 0 {
                    rem.remove(DiceKind::OmniOrAligned, omni_need);
                    used.add_uncapped(DiceKind::OmniOrAligned, omni_need);
                }
            } else if omni_avail >= aligned {
                rem.remove(DiceKind::OmniOrAligned, aligned);
                used.add_uncapped(DiceKind::OmniOrAligned, aligned);
            } else {
                return None;
            }
        }
        // 3. Void requirement (`packages/utils/src/dice.ts:126-148`):
        // Sort remaining non-Omni dice by: [+useful, +target, count, diceIndex], Omni last!
        let mut void_need = cost.counts[DiceKind::Void as usize];
        if void_need > 0 {
            let mut order: [(u8, u8, u8, u8, u8); 7] = [(0, 0, 0, 0, 0); 7];
            let mut n_elems = 0usize;
            for e in 1..=7u8 {
                let c = rem.count_lane(e as usize);
                if c > 0 {
                    let is_useful = u8::from((useful_elem_mask & (1 << e)) != 0);
                    let is_target = u8::from((target_elem_mask & (1 << e)) != 0);
                    let d_idx = DiceKind::from_u8(e).dice_index();
                    order[n_elems] = (is_useful, is_target, c, d_idx, e);
                    n_elems += 1;
                }
            }
            order[..n_elems].sort_unstable();
            for &(_, _, c, _, e) in &order[..n_elems] {
                if void_need == 0 {
                    break;
                }
                let take = c.min(void_need);
                let dk = DiceKind::from_u8(e);
                rem.remove(dk, take);
                used.add_uncapped(dk, take);
                void_need -= take;
            }
            if void_need > 0 {
                let take_omni = rem.remove(DiceKind::OmniOrAligned, void_need);
                used.add_uncapped(DiceKind::OmniOrAligned, take_omni);
                void_need -= take_omni;
            }
            if void_need > 0 {
                return None;
            }
        }
        Some(used)
    }
}

/// Character status or equipment instance inside `CharacterInst::entities` (preserves exact insertion order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CharEntityInst {
    pub uid: Uid,
    pub def_idx: DefIdx,
    pub entry_status: EntryStatusKind,
    pub vars: [i32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CombatStatusInst {
    pub uid: Uid,
    pub def_idx: DefIdx,
    pub entry_status: EntryStatusKind,
    pub vars: [i32; 6],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SummonInst {
    pub uid: Uid,
    pub def_idx: DefIdx,
    pub entry_status: EntryStatusKind,
    pub vars: [i32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SupportInst {
    pub uid: Uid,
    pub def_idx: DefIdx,
    pub entry_status: EntryStatusKind,
    pub vars: [i32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CardInst {
    pub uid: Uid,
    pub def_idx: DefIdx,
    pub entry_status: EntryStatusKind,
    pub not_initial: bool,
    /// True when created via `:createPileCards` (`skill_context.ts:1530`: `variables: {}`).
    pub uninit_vars: bool,
    /// True strictly when the card's identity in hand is publicly revealed to both players
    /// (e.g. returned from board via `unequip`/`unsupport`, stolen, or explicit wire `def_id != 0`).
    /// Never serialized into canonical JSON; matches `ShadowSession` 1:1 for zero-leak train-serve parity.
    pub is_revealed: bool,
    pub vars: [i32; 4],
}

/// Pooled attachment instance (all 6 attachment types have at most 1 var: `layer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct AttachmentInst {
    pub uid: Uid,
    pub host_uid: Uid,
    pub def_idx: DefIdx,
    pub entry_status: EntryStatusKind,
    pub layer: i32,
}

/// Same-turn disposed entity retained until `clearRemovedEntities` (phase boundary).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RemovedInst {
    pub uid: Uid,
    pub def_idx: DefIdx,
    pub entry_status: EntryStatusKind,
    pub not_initial: bool,
    pub snapshot_dice_cost: u8,
    pub vars: [i32; 6],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CharInst {
    pub uid: Uid,
    pub def_idx: DefIdx,
    pub entry_status: EntryStatusKind,
    pub hp: i32,
    pub max_hp: i32,
    pub energy: i32,
    pub max_energy: i32,
    pub alive: bool,
    pub aura: AuraKind,
    /// Up to 4 non-core custom character variables (Skirk has max 3: `canE`, `serpentsSubtlety`, `usagePerRound1`).
    pub extra_vars: [i32; 4],
    /// Unified equipments + statuses in exact insertion order (matches upstream `CharacterState.entities`).
    pub entities: FixedVec<CharEntityInst, MAX_CHAR_ENTITIES>,
}

impl CharInst {
    /// Copy `self` into `dst`, copying only the active prefix of `entities`.
    #[inline(always)]
    pub fn copy_active_into(&self, dst: &mut Self) {
        let Self {
            uid,
            def_idx,
            entry_status,
            hp,
            max_hp,
            energy,
            max_energy,
            alive,
            aura,
            extra_vars,
            entities,
        } = self;
        dst.uid = *uid;
        dst.def_idx = *def_idx;
        dst.entry_status = *entry_status;
        dst.hp = *hp;
        dst.max_hp = *max_hp;
        dst.energy = *energy;
        dst.max_energy = *max_energy;
        dst.alive = *alive;
        dst.aura = *aura;
        dst.extra_vars = *extra_vars;
        entities.copy_active_into(&mut dst.entities);
    }
}

/// Compact per-hit entry stored in `PhaseDamageRecord` (matches `ts/src/canonical.ts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PhaseDamageHit {
    pub source_def_id: OfficialId,
    pub dmg_type: u8,
    pub value: i16,
    /// `0` = no reaction, otherwise `ReactionKind as u16`.
    pub reaction: u16,
}

/// Phase damage log record (covers `hasPhaseDamage`, Nahida heuristic, and exact canonical JSON).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PhaseDamageRecord {
    pub target_uid: Uid,
    pub target_def_idx: DefIdx,
    pub target_who: u8,
    /// bit0 = cause_defeated, bit1 = has_reaction
    pub flags: u8,
    pub dmg_types_mask: u16,
    pub total_value: i16,
    pub hits: FixedVec<PhaseDamageHit, 4>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PhaseReactionRecord {
    pub via_who: u8,
    pub target_who: u8,
    pub target_slot: u8,
    pub from_damage: bool,
    pub reaction: u16,
    pub caller_def_id: OfficialId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RoundSkillEntry {
    pub char_def_idx: DefIdx,
    pub skill_idx: SkillIdx,
}

/// Fixed `Copy` state for ALL 12 official GI v7.3.0 Extensions (0 heap allocations, exact insertion order!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtensionsState {
    /// `50002602` AbsorbedCountExtension: absorbed basic elements per player in insertion order.
    pub absorbed: [FixedVec<u8, 8>; 2],
    /// `50011013` FrostflakeArrowUsedExtension
    pub frostflake_used: [bool; 2],
    /// `50012176` LunarReactionExtension
    pub lunar_reaction_count: [u16; 2],
    /// `50021052` RadianceInFluxExtension
    pub radiance_in_flux_count: [u16; 2],
    /// `50211081` RiteOfResurrectionUsedExtension
    pub rite_of_resurrection_count: [u16; 2],
    /// `50301306` TechniquesPlayedCountExtension
    pub techniques_played_count: [u16; 2],
    /// `50303141` FrozenBlessingColdWaterPlayCardCountExtension
    pub cold_water_play_card_count: [u16; 2],
    /// `50322022` DisposedSupportCountExtension
    pub disposed_support_count: [u16; 2],
    /// `50322023` DamageTypeCountExtension: DamageKind taken per player in exact insertion order.
    pub damage_types: [FixedVec<u8, 10>; 2],
    /// `50332024` LyresongIsFirstExtension (initialized to `[true, true]`, reset on RoundEnd)
    pub lyresong_is_first: [bool; 2],
    /// `50332051` DisposedSupportAndSummonsCountExtension
    pub disposed_support_and_summons: [(u16, u16); 2],
    /// `50311308` NonInitialPlayedCardExtension: played non-initial card defs in exact insertion order.
    pub non_initial_played: [FixedVec<DefIdx, 32>; 2],
    /// `50323006` CardPlayedExtension: played card defs in exact insertion order.
    pub card_played: [FixedVec<DefIdx, 32>; 2],
    /// Active extension bitmask (bit `i` = extension `i` is registered in this match).
    pub active_mask: u16,
}

impl Default for ExtensionsState {
    fn default() -> Self {
        Self {
            absorbed: [FixedVec::new(), FixedVec::new()],
            frostflake_used: [false; 2],
            lunar_reaction_count: [0; 2],
            radiance_in_flux_count: [0; 2],
            rite_of_resurrection_count: [0; 2],
            techniques_played_count: [0; 2],
            cold_water_play_card_count: [0; 2],
            disposed_support_count: [0; 2],
            damage_types: [FixedVec::new(), FixedVec::new()],
            lyresong_is_first: [true, true],
            disposed_support_and_summons: [(0, 0); 2],
            non_initial_played: [FixedVec::new(), FixedVec::new()],
            card_played: [FixedVec::new(), FixedVec::new()],
            active_mask: 0,
        }
    }
}

impl ExtensionsState {
    /// Copy `self` into `dst`, copying only active prefixes of extension `FixedVec`s.
    #[inline(always)]
    pub fn copy_active_into(&self, dst: &mut Self) {
        let Self {
            absorbed,
            frostflake_used,
            lunar_reaction_count,
            radiance_in_flux_count,
            rite_of_resurrection_count,
            techniques_played_count,
            cold_water_play_card_count,
            disposed_support_count,
            damage_types,
            lyresong_is_first,
            disposed_support_and_summons,
            non_initial_played,
            card_played,
            active_mask,
        } = self;
        absorbed[0].copy_active_into(&mut dst.absorbed[0]);
        absorbed[1].copy_active_into(&mut dst.absorbed[1]);
        dst.frostflake_used = *frostflake_used;
        dst.lunar_reaction_count = *lunar_reaction_count;
        dst.radiance_in_flux_count = *radiance_in_flux_count;
        dst.rite_of_resurrection_count = *rite_of_resurrection_count;
        dst.techniques_played_count = *techniques_played_count;
        dst.cold_water_play_card_count = *cold_water_play_card_count;
        dst.disposed_support_count = *disposed_support_count;
        damage_types[0].copy_active_into(&mut dst.damage_types[0]);
        damage_types[1].copy_active_into(&mut dst.damage_types[1]);
        dst.lyresong_is_first = *lyresong_is_first;
        dst.disposed_support_and_summons = *disposed_support_and_summons;
        non_initial_played[0].copy_active_into(&mut dst.non_initial_played[0]);
        non_initial_played[1].copy_active_into(&mut dst.non_initial_played[1]);
        card_played[0].copy_active_into(&mut dst.card_played[0]);
        card_played[1].copy_active_into(&mut dst.card_played[1]);
        dst.active_mask = *active_mask;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PlayerStateV2 {
    pub who: u8,
    pub active_char_uid: Uid,
    pub dice: DicePoolV2,
    pub listen_mask: u64,
    pub hand_pile_listen_mask: u64,
    pub listen_dirty: bool,
    pub declared_end: bool,
    pub has_defeated: bool,
    pub can_charged: bool,
    pub plunging: PlungingKind,
    pub legend_used: bool,
    pub skip_next_turn: bool,
    pub defeated_switching: bool,
    /// Immutable starting character official IDs (`0` = unset) preserved across mid-game form
    /// changes (`transform_definition`), used for opponent deck legality/template inference.
    pub initial_char_ids: [OfficialId; MAX_CHARS],
    pub characters: [CharInst; MAX_CHARS],
    pub combat_statuses: FixedVec<CombatStatusInst, MAX_COMBAT_STATUSES>,
    pub summons: FixedVec<SummonInst, MAX_SUMMONS>,
    pub supports: FixedVec<SupportInst, MAX_SUPPORTS>,
    pub hands: FixedVec<CardInst, MAX_HANDS>,
    pub pile: FixedVec<CardInst, MAX_PILE>,
    pub attachments: FixedVec<AttachmentInst, MAX_ATTACHMENTS_PER_PLAYER>,
    pub removed_entities: FixedVec<RemovedInst, MAX_REMOVED_PER_PLAYER>,
    pub initial_pile_defs: FixedVec<DefIdx, MAX_INITIAL_PILE>,
    pub round_skill_log: FixedVec<RoundSkillEntry, MAX_ROUND_SKILL_LOG>,
    pub phase_damage_log: FixedVec<PhaseDamageRecord, MAX_PHASE_DAMAGE_LOG>,
    pub phase_reaction_log: FixedVec<PhaseReactionRecord, MAX_PHASE_REACTION_LOG>,
}

impl PlayerStateV2 {
    /// Copy `self` into `dst`, copying only active prefixes of all `FixedVec` zones.
    #[inline]
    pub fn copy_active_into(&self, dst: &mut Self) {
        let Self {
            who,
            active_char_uid,
            dice,
            listen_mask,
            hand_pile_listen_mask,
            listen_dirty,
            declared_end,
            has_defeated,
            can_charged,
            plunging,
            legend_used,
            skip_next_turn,
            defeated_switching,
            initial_char_ids,
            characters,
            combat_statuses,
            summons,
            supports,
            hands,
            pile,
            attachments,
            removed_entities,
            initial_pile_defs,
            round_skill_log,
            phase_damage_log,
            phase_reaction_log,
        } = self;
        dst.who = *who;
        dst.active_char_uid = *active_char_uid;
        dst.dice = *dice;
        dst.listen_mask = *listen_mask;
        dst.hand_pile_listen_mask = *hand_pile_listen_mask;
        dst.listen_dirty = *listen_dirty;
        dst.declared_end = *declared_end;
        dst.has_defeated = *has_defeated;
        dst.can_charged = *can_charged;
        dst.plunging = *plunging;
        dst.legend_used = *legend_used;
        dst.skip_next_turn = *skip_next_turn;
        dst.defeated_switching = *defeated_switching;
        dst.initial_char_ids = *initial_char_ids;
        for i in 0..MAX_CHARS {
            characters[i].copy_active_into(&mut dst.characters[i]);
        }
        combat_statuses.copy_active_into(&mut dst.combat_statuses);
        summons.copy_active_into(&mut dst.summons);
        supports.copy_active_into(&mut dst.supports);
        hands.copy_active_into(&mut dst.hands);
        pile.copy_active_into(&mut dst.pile);
        attachments.copy_active_into(&mut dst.attachments);
        removed_entities.copy_active_into(&mut dst.removed_entities);
        initial_pile_defs.copy_active_into(&mut dst.initial_pile_defs);
        round_skill_log.copy_active_into(&mut dst.round_skill_log);
        phase_damage_log.copy_active_into(&mut dst.phase_damage_log);
        phase_reaction_log.copy_active_into(&mut dst.phase_reaction_log);
    }

    #[inline]
    pub fn active_slot(&self) -> Option<usize> {
        if self.active_char_uid.is_none() {
            return None;
        }
        self.characters
            .iter()
            .position(|c| c.uid == self.active_char_uid)
    }

    #[inline]
    pub fn alive_count(&self) -> u8 {
        self.characters.iter().filter(|c| c.alive).count() as u8
    }

    #[inline]
    pub fn useful_elem_mask(&self, reg: &RegistryV2) -> u8 {
        let mut mask = 0u8;
        for ch in &self.characters {
            if ch.alive {
                let elem = tag_bit::element_from_tags(reg.characters[ch.def_idx as usize].tags);
                if elem.is_basic_elem() {
                    mask |= 1u8 << (elem as u8);
                }
            }
        }
        mask
    }

    #[inline]
    pub fn enabled_lunar_mask(&self, reg: &RegistryV2) -> u8 {
        let mut mask = 0u8;
        // Upstream checks ALL characters (including defeated!) for enabledLunarReactions
        for ch in &self.characters {
            mask |= reg.characters[ch.def_idx as usize].enabled_lunar_mask;
        }
        mask
    }

    #[inline(always)]
    pub fn invalidate_listen(&mut self) {
        self.listen_dirty = true;
    }

    #[inline(always)]
    pub fn add_on_stage_listen(&mut self, mask: u64) {
        self.listen_mask |= mask;
    }

    #[inline(always)]
    pub fn add_hand_pile_listen(&mut self, mask: u64) {
        self.listen_mask |= mask;
        self.hand_pile_listen_mask |= mask;
    }
}

// Compile-time capacity proofs over `REGISTRY_V2`: fail `cargo build` immediately if any
// future upstream patch introduces an entity whose variable count overflows its inline array.
const _: () = {
    let reg = &crate::REGISTRY_V2;
    let mut i = 0;
    while i < reg.entities.len() {
        let ed = &reg.entities[i];
        let vlen = ed.var_configs.len();
        let cap = match ed.kind {
            EntityKind::EventCard => 4,
            EntityKind::Equipment => 3,
            EntityKind::Support => 4,
            EntityKind::Summon => 4,
            EntityKind::Status => 3,
            EntityKind::CombatStatus => 6,
            EntityKind::Attachment => 1,
            _ => 6,
        };
        assert!(
            vlen <= cap,
            "entity var_configs exceeds inline vars capacity"
        );
        i += 1;
    }
};

/// Runtime config matching upstream `GameConfig` (`packages/core/src/base/state.ts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameConfigV2 {
    pub host_who: u8,
    pub always_omni: bool,
    pub no_shuffle: bool,
    pub max_rounds: u8,
    pub initial_hands_count: u8,
    pub roll_dice_count: u8,
    pub insufficient_dice: InsufficientDiceBehavior,
}

impl Default for GameConfigV2 {
    fn default() -> Self {
        Self {
            host_who: 0,
            always_omni: false,
            no_shuffle: false,
            max_rounds: 15,
            initial_hands_count: 5,
            roll_dice_count: 8,
            insufficient_dice: InsufficientDiceBehavior::SkipConsume,
        }
    }
}

/// Active player RPC prompt (exact 1:1 with upstream 6 RPCs + GameOver).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WaitingV2 {
    #[default]
    GameOver,
    SwitchHands {
        who: u8,
    },
    ChooseActive {
        who: u8,
        is_init: bool,
    },
    RerollDice {
        who: u8,
        remaining: u8,
    },
    Action {
        who: u8,
    },
    SelectCard {
        who: u8,
        count: u8,
        candidates: [DefIdx; 5],
        /// 0 = summon, 1 = createHandCard, 2 = playCard, 3 = adventureSpot
        kind: u8,
    },
    SelectOption {
        who: u8,
        count: u8,
    },
}

impl WaitingV2 {
    #[inline(always)]
    pub const fn current_actor(self) -> Option<u8> {
        match self {
            Self::GameOver => None,
            Self::SwitchHands { who }
            | Self::ChooseActive { who, .. }
            | Self::RerollDice { who, .. }
            | Self::Action { who }
            | Self::SelectCard { who, .. }
            | Self::SelectOption { who, .. } => Some(who),
        }
    }

    #[inline(always)]
    pub const fn is_choose_active(self) -> bool {
        matches!(self, Self::ChooseActive { .. })
    }
}

/// Exact `CoreAction` isomorphic to upstream `pb::Response` (supports Vitest replay & RL).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreActionV2 {
    SwitchHands {
        /// Bitmask over `player.hands` indices `0..12` to return to pile and redraw.
        mask: u16,
    },
    ChooseActive {
        slot: u8,
    },
    RerollDice {
        /// Exact dice to reroll (matching upstream `RerollDiceResponse.rerollDice`).
        reroll: DicePoolV2,
    },
    UseSkill {
        /// Innate skill slot `0..4`, or `u8::MAX` for equipped Technique skill!
        skill_slot: u8,
        target_uid: Uid,
        used_dice: Option<DicePoolV2>,
    },
    PlayCard {
        hand_idx: u8,
        targets: [Uid; 2],
        target_len: u8,
        used_dice: Option<DicePoolV2>,
    },
    ElementalTuning {
        hand_idx: u8,
        burn_die: DiceKind,
    },
    SwitchActive {
        slot: u8,
        used_dice: Option<DicePoolV2>,
    },
    DeclareEnd,
    SelectCard {
        candidate_idx: u8,
    },
    SelectOption {
        option_idx: u8,
    },
}

/// Compact 32-byte wire-safe tracker for publicly observable opponent hand tenure,
/// opening-hand slot-0 retention, mulligan count, tuning count, and transient KO latch.
/// Slot-indexed parallel to `players[w].hands` so `determinize_for_observer` shuffles never drift it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OppPublicTracker {
    pub hand_entered_round: [[u8; MAX_HANDS]; 2],
    pub init_slot0_slot: [u8; 2],
    pub init_mulligan_count: [u8; 2],
    pub tuned_count: [u8; 2],
    pub action_caused_ko: bool,
    pub _pad: [u8; 1],
}

const _: () = assert!(core::mem::size_of::<OppPublicTracker>() == 32);

impl Default for OppPublicTracker {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl OppPublicTracker {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            hand_entered_round: [[0; MAX_HANDS]; 2],
            init_slot0_slot: [u8::MAX; 2],
            init_mulligan_count: [u8::MAX; 2],
            tuned_count: [0; 2],
            action_caused_ko: false,
            _pad: [0; 1],
        }
    }

    #[inline(always)]
    pub fn on_hand_push(&mut self, who: u8, slot: usize, round: u16) {
        if slot < MAX_HANDS {
            self.hand_entered_round[(who & 1) as usize][slot] = round.min(255) as u8;
        }
    }

    #[inline]
    pub fn on_hand_remove(&mut self, who: u8, pos: usize, new_len: usize) {
        let w = (who & 1) as usize;
        let row = &mut self.hand_entered_round[w];
        if pos < MAX_HANDS {
            let end = new_len.min(MAX_HANDS - 1);
            if pos < end {
                row.copy_within((pos + 1)..=end, pos);
            }
            if end < MAX_HANDS {
                row[end] = 0;
            }
        }
        let s0 = &mut self.init_slot0_slot[w];
        if usize::from(*s0) == pos {
            *s0 = u8::MAX;
        } else if *s0 != u8::MAX && usize::from(*s0) > pos {
            *s0 = s0.saturating_sub(1);
        }
    }

    #[inline]
    pub fn on_hand_swap(&mut self, n0: usize, n1: usize, round: u16) {
        let r = round.min(255) as u8;
        for (w, n) in [(0usize, n0.min(MAX_HANDS)), (1usize, n1.min(MAX_HANDS))] {
            self.hand_entered_round[w][..n].fill(r);
            self.hand_entered_round[w][n..].fill(0);
        }
        self.init_slot0_slot = [u8::MAX; 2];
    }

    #[inline]
    pub fn on_switch_hands_keep(&mut self, who: u8, mask: u16, old_len: usize) {
        let w = (who & 1) as usize;
        let lim = old_len.min(MAX_HANDS);
        let old_row = self.hand_entered_round[w];
        let old_s0 = usize::from(self.init_slot0_slot[w]);
        let mut new_row = [0u8; MAX_HANDS];
        let mut new_s0 = u8::MAX;
        let mut write = 0usize;
        for (i, &val) in old_row.iter().enumerate().take(lim) {
            if i < 16 && (mask & (1u16 << i)) != 0 {
                continue;
            }
            new_row[write] = val;
            if i == old_s0 {
                new_s0 = write as u8;
            }
            write += 1;
        }
        self.hand_entered_round[w] = new_row;
        self.init_slot0_slot[w] = new_s0;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct GameStateV2 {
    pub players: [PlayerStateV2; 2],
    pub extensions: ExtensionsState,
    pub config: GameConfigV2,
    pub rng: RngV2,
    pub next_uid: u16,
    pub phase: PhaseKind,
    pub prev_phase: Option<PhaseKind>,
    pub round: u16,
    pub current_turn: u8,
    pub round_first_player: u8,
    pub first_end_player: u8,
    /// Publicly committed PlayCard counts per player across the 32 universal threat buckets
    /// (incl. `EventCardPlayNoEffect` and `EquipOverridden` from hand, excl. `EquipmentReplaced`). Wire-safe and zero-alloc.
    pub public_played_buckets: [[u8; 32]; 2],
    pub opp_pub: OppPublicTracker,
    pub winner: u8, // 0, 1, or 255 (none/draw)
    pub waiting: WaitingV2,
    pub step_count: u16,
}

impl GameStateV2 {
    /// Copy `self` into `dst`, copying only active prefixes of all inline `FixedVec`s.
    #[inline]
    pub fn copy_active_into(&self, dst: &mut Self) {
        let Self {
            players,
            extensions,
            config,
            rng,
            next_uid,
            phase,
            prev_phase,
            round,
            current_turn,
            round_first_player,
            first_end_player,
            public_played_buckets,
            opp_pub,
            winner,
            waiting,
            step_count,
        } = self;
        players[0].copy_active_into(&mut dst.players[0]);
        players[1].copy_active_into(&mut dst.players[1]);
        extensions.copy_active_into(&mut dst.extensions);
        dst.config = *config;
        dst.rng = *rng;
        dst.next_uid = *next_uid;
        dst.phase = *phase;
        dst.prev_phase = *prev_phase;
        dst.round = *round;
        dst.current_turn = *current_turn;
        dst.round_first_player = *round_first_player;
        dst.first_end_player = *first_end_player;
        dst.public_played_buckets = *public_played_buckets;
        dst.opp_pub = *opp_pub;
        dst.winner = *winner;
        dst.waiting = *waiting;
        dst.step_count = *step_count;
    }

    #[inline(always)]
    pub fn alloc_uid(&mut self) -> Uid {
        self.next_uid = self.next_uid.wrapping_add(1);
        if self.next_uid == 0 {
            self.next_uid = 1;
        }
        Uid(self.next_uid)
    }

    #[inline(always)]
    pub fn is_terminal(&self) -> bool {
        self.phase == PhaseKind::GameEnd
    }

    #[inline(always)]
    pub const fn current_actor(&self) -> Option<u8> {
        self.waiting.current_actor()
    }
}
