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

    /// Copy only the active `..self.len` prefix into `dst` (zero `unsafe`).
    #[inline(always)]
    pub fn copy_active_into(&self, dst: &mut Self) {
        let len = self.len as usize;
        dst.data[..len].copy_from_slice(&self.data[..len]);
        dst.len = self.len;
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

    /// Push element, asserting non-overflow in debug/test builds while degrading cleanly in release.
    #[inline(always)]
    pub fn push_checked(&mut self, value: T) -> bool {
        debug_assert!(
            (self.len as usize) < N,
            "FixedVec<_, {N}> overflow (len={})",
            self.len
        );
        self.push(value)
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
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len as usize {
            self.len = new_len as u8;
        }
    }

    #[inline(always)]
    pub fn remove(&mut self, idx: usize) -> T {
        let len = self.len as usize;
        debug_assert!(idx < len);
        let item = self.data[idx];
        self.data.copy_within((idx + 1)..len, idx);
        self.len -= 1;
        item
    }

    #[inline]
    pub fn retain<F: FnMut(&T) -> bool>(&mut self, mut keep: F) {
        let len = self.len as usize;
        let mut write = 0usize;
        for read in 0..len {
            if keep(&self.data[read]) {
                if write != read {
                    self.data[write] = self.data[read];
                }
                write += 1;
            }
        }
        self.len = write as u8;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_vec_push_pop_remove_swap_and_capacity() {
        let mut v = FixedVec::<u16, 4>::new();
        assert!(v.is_empty());
        assert!(!v.is_full());
        assert_eq!(v.pop(), None);

        assert!(v.push(10));
        assert!(v.push(20));
        assert!(v.push(30));
        assert!(v.push(40));
        assert!(v.is_full());
        assert!(!v.push(50)); // capacity overflow safely rejected
        assert_eq!(v.as_slice(), &[10, 20, 30, 40]);

        assert_eq!(v.get(2), Some(&30));
        assert_eq!(v.get(4), None);
        *v.get_mut(1).unwrap() = 25;
        assert_eq!(v.remove(1), 25);
        assert_eq!(v.as_slice(), &[10, 30, 40]);

        assert_eq!(v.swap_remove(0), 10);
        assert_eq!(v.as_slice(), &[40, 30]);
        assert_eq!(v.pop(), Some(30));
        assert_eq!(v.len(), 1);

        let v2 = v; // Copy semantics
        assert_eq!(v, v2);
        v.clear();
        assert!(v.is_empty());
        assert_eq!(v2.as_slice(), &[40]);
    }
}
