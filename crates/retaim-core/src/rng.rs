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
        let s = if seed == 0 || seed >= (M as u32) {
            1
        } else {
            seed
        };
        Self { state: s }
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
}
