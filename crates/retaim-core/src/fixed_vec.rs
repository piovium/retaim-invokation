// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation `Copy` fixed-capacity vector stored inline in `GameState`.

#[derive(Clone, Copy, Debug)]
pub struct FixedVec<T: Copy, const N: usize> {
    data: [T; N],
    len: u8,
}

impl<T: Copy + Default, const N: usize> Default for FixedVec<T, N> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default, const N: usize> FixedVec<T, N> {
    #[inline(always)]
    pub fn new() -> Self {
        debug_assert!(N <= u8::MAX as usize);
        Self {
            data: [T::default(); N],
            len: 0,
        }
    }
}

impl<T: Copy, const N: usize> FixedVec<T, N> {
    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub const fn is_full(&self) -> bool {
        (self.len as usize) >= N
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    pub fn push(&mut self, value: T) -> bool {
        if (self.len as usize) >= N {
            return false;
        }
        self.data[self.len as usize] = value;
        self.len += 1;
        true
    }

    #[inline(always)]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.data[self.len as usize])
    }

    #[inline(always)]
    pub fn remove(&mut self, idx: usize) -> T {
        let len = self.len as usize;
        debug_assert!(idx < len);
        let item = self.data[idx];
        for i in idx..(len - 1) {
            self.data[i] = self.data[i + 1];
        }
        self.len -= 1;
        item
    }

    #[inline(always)]
    pub fn swap_remove(&mut self, idx: usize) -> T {
        let len = self.len as usize;
        debug_assert!(idx < len);
        let item = self.data[idx];
        self.len -= 1;
        if idx < self.len as usize {
            self.data[idx] = self.data[self.len as usize];
        }
        item
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        &self.data[..self.len as usize]
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data[..self.len as usize]
    }

    #[inline(always)]
    pub fn get(&self, idx: usize) -> Option<&T> {
        if idx < self.len as usize {
            Some(&self.data[idx])
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut T> {
        if idx < self.len as usize {
            Some(&mut self.data[idx])
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.as_slice().iter()
    }

    #[inline(always)]
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.as_mut_slice().iter_mut()
    }
}

impl<T: Copy + PartialEq, const N: usize> PartialEq for FixedVec<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Eq, const N: usize> Eq for FixedVec<T, N> {}
