// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Bit-packed `u64` dice pool and O(1) cost checking / canonical dice payment.
//!
//! Layout of `DicePool(u64)`:
//! - 8 slots of 5 bits each (bits 0..40): counts for Cryo(0), Hydro(1), Pyro(2), Electro(3),
//!   Anemo(4), Geo(5), Dendro(6), Omni(7). Max per slot = 31 (game max total dice = 16).
//! - Bits 40..48: cached total dice count (u8), making `total()` O(1).

use crate::rng::MinStdRng;
use crate::types::DiceType;

pub const MAX_DICE: u8 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct DicePool(pub u64);

impl DicePool {
    const SLOT_BITS: u32 = 5;
    const SLOT_MASK: u64 = (1 << Self::SLOT_BITS) - 1;
    const TOTAL_SHIFT: u32 = 40;
    const TOTAL_MASK: u64 = 0xFF;

    #[inline(always)]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline(always)]
    pub const fn total(self) -> u8 {
        ((self.0 >> Self::TOTAL_SHIFT) & Self::TOTAL_MASK) as u8
    }

    #[inline(always)]
    pub const fn count_idx(self, idx: usize) -> u8 {
        debug_assert!(idx < 8);
        ((self.0 >> (idx as u32 * Self::SLOT_BITS)) & Self::SLOT_MASK) as u8
    }

    #[inline]
    pub fn debug_assert_invariants(self) {
        let mut sum = 0u8;
        for i in 0..8 {
            sum = sum.saturating_add(self.count_idx(i));
        }
        debug_assert_eq!(sum, self.total(), "DicePool SWAR total mismatch");
        debug_assert!(self.total() <= MAX_DICE, "DicePool overflow > MAX_DICE");
    }

    #[inline(always)]
    pub const fn count(self, dice: DiceType) -> u8 {
        if matches!(dice, DiceType::Unspecified) {
            return 0;
        }
        self.count_idx(dice.idx())
    }

    #[inline(always)]
    pub const fn omni(self) -> u8 {
        self.count_idx(7)
    }

    /// O(1) bitmask check: true if `self` holds at least one non-Omni die whose element differs from `elem`.
    #[inline(always)]
    pub const fn has_non_omni_other_than(self, elem: DiceType) -> bool {
        const ALL_ELEMS_MASK: u64 = (1u64 << (7 * DicePool::SLOT_BITS)) - 1;
        let exclude = if matches!(elem, DiceType::Unspecified | DiceType::Omni) {
            0
        } else {
            Self::SLOT_MASK << (elem.idx() as u32 * Self::SLOT_BITS)
        };
        (self.0 & (ALL_ELEMS_MASK & !exclude)) != 0
    }

    #[inline(always)]
    pub fn add(&mut self, dice: DiceType, amount: u8) {
        if amount == 0 || matches!(dice, DiceType::Unspecified) {
            return;
        }
        let cur_total = self.total();
        let allowed = MAX_DICE.saturating_sub(cur_total);
        let add_n = if amount < allowed { amount } else { allowed };
        if add_n == 0 {
            return;
        }
        let shift = dice.idx() as u32 * Self::SLOT_BITS;
        // SWAR add: cur + add_n <= MAX_DICE (16) < 32, so neither the 5-bit lane nor total overflows.
        self.0 += ((add_n as u64) << shift) | ((add_n as u64) << Self::TOTAL_SHIFT);
    }

    #[inline(always)]
    pub fn remove(&mut self, dice: DiceType, amount: u8) -> bool {
        if amount == 0 {
            return true;
        }
        if matches!(dice, DiceType::Unspecified) {
            return false;
        }
        let idx = dice.idx();
        let cur = self.count_idx(idx);
        if cur < amount {
            return false;
        }
        let shift = idx as u32 * Self::SLOT_BITS;
        // SWAR sub: cur >= amount and total >= amount, so zero cross-lane borrow.
        self.0 -= ((amount as u64) << shift) | ((amount as u64) << Self::TOTAL_SHIFT);
        true
    }

    #[inline(always)]
    pub fn subtract_pool(&mut self, used: DicePool) {
        #[cfg(debug_assertions)]
        for idx in 0..8 {
            debug_assert!(self.count_idx(idx) >= used.count_idx(idx));
        }
        debug_assert!(self.total() >= used.total());
        // Single-instruction SWAR subtraction across all 8 5-bit lanes + cached total byte.
        self.0 -= used.0;
    }

    #[inline]
    pub fn roll_random(count: u8, rng: &mut MinStdRng, always_omni: bool) -> Self {
        let mut pool = Self::empty();
        if always_omni {
            pool.add(DiceType::Omni, count);
            return pool;
        }
        for _ in 0..count {
            let d = DiceType::from_u8((rng.next_bound(8) as u8) + 1);
            pool.add(d, 1);
        }
        pool
    }

    /// Reroll all dice whose element bit is NOT set in `keep_elem_mask` (bits 0..7 = Cryo..Dendro; Omni is always kept).
    pub fn reroll_unkept(&mut self, keep_elem_mask: u8, rng: &mut MinStdRng, always_omni: bool) {
        let mut to_reroll = 0u8;
        for idx in 0..7 {
            if (keep_elem_mask & (1 << idx)) == 0 {
                let c = self.count_idx(idx);
                if c > 0 {
                    self.remove(DiceType::from_idx(idx), c);
                    to_reroll += c;
                }
            }
        }
        for _ in 0..to_reroll {
            let d = if always_omni {
                DiceType::Omni
            } else {
                DiceType::from_u8((rng.next_bound(8) as u8) + 1)
            };
            self.add(d, 1);
        }
    }

    #[inline]
    pub fn to_array(self) -> [u8; 8] {
        [
            self.count_idx(0),
            self.count_idx(1),
            self.count_idx(2),
            self.count_idx(3),
            self.count_idx(4),
            self.count_idx(5),
            self.count_idx(6),
            self.count_idx(7),
        ]
    }

    /// Expand pool into a sorted list of `DiceType` (Omni first, matching client/server convention).
    pub fn expand_into(self, out: &mut [DiceType; 16]) -> usize {
        let mut n = 0;
        let omni = self.omni();
        for _ in 0..omni {
            out[n] = DiceType::Omni;
            n += 1;
        }
        for idx in 0..7 {
            let c = self.count_idx(idx);
            let d = DiceType::from_idx(idx);
            for _ in 0..c {
                out[n] = d;
                n += 1;
            }
        }
        n
    }

    /// Fast exact check whether `self` can pay `cost` (with active character energy and legend status).
    /// Fast path for `cost.aligned == 0` (most skills and event cards) runs in ~3 register instructions.
    #[inline(always)]
    pub fn can_pay(self, cost: DiceCost, energy: u8, legend_used: bool) -> bool {
        if cost.energy > energy || (cost.legend > 0 && legend_used) {
            return false;
        }
        let total_needed = cost.total_dice();
        if self.total() < total_needed {
            return false;
        }

        // Ultra-fast path when no Aligned requirement (covers all skills, switches, and most cards)
        if cost.aligned == 0 {
            if cost.elem_count == 0 || matches!(cost.elem_type, DiceType::Unspecified) {
                return true;
            }
            return self.count_idx(cost.elem_type.idx()) + self.omni() >= cost.elem_count;
        }

        let mut remaining_omni = self.omni();
        let mut counts = self.to_array();

        // 1. Specific elemental requirement
        if cost.elem_count > 0 && !matches!(cost.elem_type, DiceType::Unspecified) {
            let e_idx = cost.elem_type.idx();
            let have = counts[e_idx];
            if have >= cost.elem_count {
                counts[e_idx] -= cost.elem_count;
            } else {
                let deficit = cost.elem_count - have;
                if remaining_omni < deficit {
                    return false;
                }
                counts[e_idx] = 0;
                remaining_omni -= deficit;
            }
        }

        // 2. Aligned (same-element) requirement
        let mut max_elem = 0u8;
        for &c in &counts[0..7] {
            if c > max_elem {
                max_elem = c;
            }
        }
        max_elem + remaining_omni >= cost.aligned
    }

    /// Compute canonical (dominated-pruned) dice payment for AI & server execution.
    ///
    /// Priority for spending flexible (Void / Aligned) dice:
    /// 1. Elements NOT matching any alive character on team ("trash dice")
    /// 2. Elements matching standby characters (lowest count first to keep aligned pairs)
    /// 3. Active character's element
    /// 4. Omni dice last
    pub fn canonical_payment(
        self,
        cost: DiceCost,
        active_elem: DiceType,
        team_elem_mask: u8,
    ) -> Option<DicePool> {
        if self.total() < cost.total_dice() {
            return None;
        }
        let mut rem = self;
        let mut used = DicePool::empty();

        // 1. Pay specific elemental dice first (use matching color, fallback to Omni)
        if cost.elem_count > 0 && !matches!(cost.elem_type, DiceType::Unspecified) {
            let have = rem.count(cost.elem_type);
            let take_elem = have.min(cost.elem_count);
            rem.remove(cost.elem_type, take_elem);
            used.add(cost.elem_type, take_elem);
            let deficit = cost.elem_count - take_elem;
            if deficit > 0 {
                if rem.omni() < deficit {
                    return None;
                }
                rem.remove(DiceType::Omni, deficit);
                used.add(DiceType::Omni, deficit);
            }
        }

        // 2. Pay aligned dice: pick best element that can satisfy `cost.aligned` with minimal Omni & minimal team value
        if cost.aligned > 0 {
            let mut best_idx: Option<usize> = None;
            let mut best_score: i32 = i32::MAX;
            let omni = rem.omni();
            for idx in 0..7 {
                let c = rem.count_idx(idx);
                if c + omni < cost.aligned {
                    continue;
                }
                let omni_needed = cost.aligned.saturating_sub(c) as i32;
                let elem_penalty = if DiceType::from_idx(idx) == active_elem {
                    20
                } else if (team_elem_mask & (1 << idx)) != 0 {
                    10
                } else {
                    0
                };
                // Lower score is better: minimize omni spent, prefer non-team elements
                let score = omni_needed * 100 + elem_penalty;
                if score < best_score {
                    best_score = score;
                    best_idx = Some(idx);
                }
            }
            if let Some(idx) = best_idx {
                let d = DiceType::from_idx(idx);
                let take = rem.count_idx(idx).min(cost.aligned);
                rem.remove(d, take);
                used.add(d, take);
                let deficit = cost.aligned - take;
                if deficit > 0 {
                    rem.remove(DiceType::Omni, deficit);
                    used.add(DiceType::Omni, deficit);
                }
            } else if omni >= cost.aligned {
                rem.remove(DiceType::Omni, cost.aligned);
                used.add(DiceType::Omni, cost.aligned);
            } else {
                return None;
            }
        }

        // 3. Pay void dice by priority: non-team -> standby -> active -> omni
        let mut void_left = cost.void;
        if void_left > 0 {
            let active_idx = if matches!(active_elem, DiceType::Unspecified | DiceType::Omni) {
                usize::MAX
            } else {
                active_elem.idx()
            };

            // Pass A: non-team elements
            for idx in 0..7 {
                if void_left == 0 {
                    break;
                }
                if (team_elem_mask & (1 << idx)) == 0 {
                    let take = rem.count_idx(idx).min(void_left);
                    if take > 0 {
                        let d = DiceType::from_idx(idx);
                        rem.remove(d, take);
                        used.add(d, take);
                        void_left -= take;
                    }
                }
            }
            // Pass B: standby team elements
            for idx in 0..7 {
                if void_left == 0 {
                    break;
                }
                if (team_elem_mask & (1 << idx)) != 0 && idx != active_idx {
                    let take = rem.count_idx(idx).min(void_left);
                    if take > 0 {
                        let d = DiceType::from_idx(idx);
                        rem.remove(d, take);
                        used.add(d, take);
                        void_left -= take;
                    }
                }
            }
            // Pass C: active element
            if void_left > 0 && active_idx < 7 {
                let take = rem.count_idx(active_idx).min(void_left);
                if take > 0 {
                    rem.remove(active_elem, take);
                    used.add(active_elem, take);
                    void_left -= take;
                }
            }
            // Pass D: Omni
            if void_left > 0 {
                if rem.omni() < void_left {
                    return None;
                }
                rem.remove(DiceType::Omni, void_left);
                used.add(DiceType::Omni, void_left);
            }
        }

        Some(used)
    }
}

/// Compact cost descriptor (8 bytes, `Copy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct DiceCost {
    pub elem_type: DiceType,
    pub elem_count: u8,
    pub aligned: u8,
    pub void: u8,
    pub energy: u8,
    pub legend: u8,
}

impl DiceCost {
    pub const FREE: Self = Self {
        elem_type: DiceType::Unspecified,
        elem_count: 0,
        aligned: 0,
        void: 0,
        energy: 0,
        legend: 0,
    };

    pub const ONE_VOID: Self = Self {
        elem_type: DiceType::Unspecified,
        elem_count: 0,
        aligned: 0,
        void: 1,
        energy: 0,
        legend: 0,
    };

    #[inline(always)]
    pub const fn elem(elem_type: DiceType, elem_count: u8) -> Self {
        Self {
            elem_type,
            elem_count,
            aligned: 0,
            void: 0,
            energy: 0,
            legend: 0,
        }
    }

    #[inline(always)]
    pub const fn elem_void(elem_type: DiceType, elem_count: u8, void: u8) -> Self {
        Self {
            elem_type,
            elem_count,
            aligned: 0,
            void,
            energy: 0,
            legend: 0,
        }
    }

    #[inline(always)]
    pub const fn burst(elem_type: DiceType, elem_count: u8, energy: u8) -> Self {
        Self {
            elem_type,
            elem_count,
            aligned: 0,
            void: 0,
            energy,
            legend: 0,
        }
    }

    #[inline(always)]
    pub const fn aligned(aligned: u8) -> Self {
        Self {
            elem_type: DiceType::Unspecified,
            elem_count: 0,
            aligned,
            void: 0,
            energy: 0,
            legend: 0,
        }
    }

    #[inline(always)]
    pub const fn void(void: u8) -> Self {
        Self {
            elem_type: DiceType::Unspecified,
            elem_count: 0,
            aligned: 0,
            void,
            energy: 0,
            legend: 0,
        }
    }

    #[inline(always)]
    pub const fn total_dice(self) -> u8 {
        self.elem_count + self.aligned + self.void
    }

    /// Deduct `amount` of a specific elemental die type (`deductCost(DiceType.X, n)`):
    /// prefers deducting matching `elem_count` first, falling back to `void` (unaligned).
    #[inline]
    pub const fn reduce_elem(mut self, elem: DiceType, amount: u8) -> Self {
        let mut left = amount;
        if self.elem_type as u8 == elem as u8 && self.elem_count > 0 {
            let d = if self.elem_count < left {
                self.elem_count
            } else {
                left
            };
            self.elem_count -= d;
            left -= d;
        }
        if left > 0 && self.void > 0 {
            let d = if self.void < left { self.void } else { left };
            self.void -= d;
        }
        self
    }

    /// Reduce dice cost by `amount`:
    /// - `reduce_void_only == true` (`deductVoidCost`): deducts `void` only.
    /// - `reduce_void_only == false` (`deductOmniCost`): deducts `aligned` -> `elem_count` -> `void`
    ///   matching official GI-TCG priority.
    #[inline]
    pub const fn reduce(mut self, amount: u8, reduce_void_only: bool) -> Self {
        let mut left = amount;
        if !reduce_void_only {
            if self.aligned > 0 {
                let d = if self.aligned < left {
                    self.aligned
                } else {
                    left
                };
                self.aligned -= d;
                left -= d;
            }
            if left > 0 && self.elem_count > 0 {
                let d = if self.elem_count < left {
                    self.elem_count
                } else {
                    left
                };
                self.elem_count -= d;
                left -= d;
            }
        }
        if left > 0 && self.void > 0 {
            let d = if self.void < left { self.void } else { left };
            self.void -= d;
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_payment_prefers_trash_dice() {
        let mut pool = DicePool::empty();
        pool.add(DiceType::Pyro, 2);
        pool.add(DiceType::Geo, 2);
        pool.add(DiceType::Omni, 1);

        let cost = DiceCost::elem_void(DiceType::Pyro, 1, 2);
        let team_mask = 1 << DiceType::Pyro.idx();
        let used = pool
            .canonical_payment(cost, DiceType::Pyro, team_mask)
            .expect("payable");

        assert_eq!(used.count(DiceType::Pyro), 1);
        assert_eq!(used.count(DiceType::Geo), 2);
        assert_eq!(used.omni(), 0);
    }

    #[test]
    fn has_non_omni_other_than_matches_exact_bitmask_across_all_elements() {
        let elems = [
            DiceType::Cryo,
            DiceType::Hydro,
            DiceType::Pyro,
            DiceType::Electro,
            DiceType::Anemo,
            DiceType::Geo,
            DiceType::Dendro,
        ];
        let mut omni_only = DicePool::empty();
        omni_only.add(DiceType::Omni, 8);
        for e in elems {
            assert!(!omni_only.has_non_omni_other_than(e));
        }

        for (i, &held) in elems.iter().enumerate() {
            let mut pool = DicePool::empty();
            pool.add(DiceType::Omni, 3);
            pool.add(held, 2);
            for (j, &active) in elems.iter().enumerate() {
                assert_eq!(
                    pool.has_non_omni_other_than(active),
                    i != j,
                    "held={held:?} active={active:?}"
                );
            }
            assert!(pool.has_non_omni_other_than(DiceType::Omni));
            assert!(pool.has_non_omni_other_than(DiceType::Unspecified));
        }
    }
}
