// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Deterministic minstd LCG matching `genius-invokation/packages/core/src/base/random.ts`.

const A: u64 = 48_271;
const M: u64 = 2_147_483_647; // 2^31 - 1

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinStdRng {
    state: u32,
}

impl MinStdRng {
    #[inline(always)]
    pub const fn new(seed: u32) -> Self {
        let s = seed % (M as u32);
        Self {
            state: if s == 0 { 1 } else { s },
        }
    }

    /// Construct an RNG preserving `seed == 0` verbatim, matching TS `nextRandom(0) == 0`.
    #[inline(always)]
    pub const fn new_exact(seed: u32) -> Self {
        Self {
            state: seed % (M as u32),
        }
    }

    #[inline(always)]
    pub const fn state(self) -> u32 {
        self.state
    }

    #[inline(always)]
    pub fn next_u32(&mut self) -> u32 {
        let next = ((A * (self.state as u64)) % M) as u32;
        self.state = next;
        next
    }

    #[inline(always)]
    pub fn next_bound(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u32() as usize) % bound
    }

    /// Fisher-Yates shuffle matching `StateMutator.shuffle`.
    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let len = slice.len();
        if len <= 1 {
            return;
        }
        for i in (1..len).rev() {
            let j = self.next_bound(i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_minstd_sequence() {
        let mut rng = MinStdRng::new(1);
        assert_eq!(rng.next_u32(), 48_271);
        assert_eq!(rng.next_u32(), 182_605_794);
    }

    #[test]
    fn high_bit_seeds_reduce_modulo_m_instead_of_clamping_to_one() {
        assert_eq!(MinStdRng::new(0).state(), 1);
        assert_eq!(MinStdRng::new(M as u32).state(), 1);
        let s1 = MinStdRng::new(0x8000_0042).state();
        let s2 = MinStdRng::new(0xABCD_EF01).state();
        let s3 = MinStdRng::new(u32::MAX - 7).state();
        assert_ne!(s1, 1);
        assert_ne!(s2, 1);
        assert_ne!(s3, 1);
        assert_ne!(s1, s2);
        assert_ne!(s2, s3);
        assert!(s1 < (M as u32) && s2 < (M as u32) && s3 < (M as u32));
    }
}
