// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-copy `memmap2` + `safetensors` checkpoint reader with fail-closed `__metadata__`
// validation and direct upload to Unified Memory (`MTLResourceStorageModeShared`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::hash::Hash;
use std::path::Path;

use half::{bf16, f16};
use memmap2::Mmap;
pub use retaim_env::checkpoint_meta::{
    ARCH_V7_NAME, ARCH_V9_NAME, CheckpointMetadata, V7Metadata, V9Metadata,
};
use safetensors::{Dtype, SafeTensors};

use crate::engine::{MetalEngine, SharedBuffer};
use crate::error::MetalError;

/// Target floating-point representation for uploaded Metal weight buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightDType {
    F16,
    F32,
}

/// Memory-mapped `.safetensors` archive with validated fail-closed metadata.
pub struct MappedCheckpoint {
    mmap: Mmap,
    metadata: CheckpointMetadata,
}

impl MappedCheckpoint {
    /// Open and memory-map a `.safetensors` file, failing closed on any metadata mismatch.
    #[allow(unsafe_code)]
    pub fn open(path: impl AsRef<Path>) -> Result<Self, MetalError> {
        let file = File::open(path.as_ref())?;
        // SAFETY: The checkpoint file is opened read-only and treated as immutable while mapped.
        let mmap = unsafe { Mmap::map(&file)? };
        let (_, header) = SafeTensors::read_metadata(&mmap)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        let meta_map = header.metadata().as_ref().ok_or_else(|| {
            MetalError::MetadataValidation("safetensors file has no `__metadata__` header".into())
        })?;
        let metadata = CheckpointMetadata::validate_from_map(meta_map)
            .map_err(MetalError::MetadataValidation)?;
        // Validate full buffer structure eagerly.
        SafeTensors::deserialize(&mmap).map_err(|e| MetalError::Safetensors(e.to_string()))?;
        Ok(Self { mmap, metadata })
    }

    #[inline]
    pub fn metadata(&self) -> &CheckpointMetadata {
        &self.metadata
    }

    /// Return a zero-copy `SafeTensors` view backed directly by the memory-mapped file.
    pub fn tensors(&self) -> Result<SafeTensors<'_>, MetalError> {
        SafeTensors::deserialize(&self.mmap).map_err(|e| MetalError::Safetensors(e.to_string()))
    }

    /// Read a floating-point tensor (`F32`, `F16`, or `BF16`) from the mmap into `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), MetalError> {
        let st = self.tensors()?;
        let view = st
            .tensor(name)
            .map_err(|_| MetalError::Safetensors(format!("missing weight tensor `{name}`")))?;
        let shape = view.shape().to_vec();
        let raw = view.data();
        let out = match view.dtype() {
            Dtype::F32 => {
                if !raw.len().is_multiple_of(4) {
                    return Err(MetalError::Safetensors(format!(
                        "unaligned F32 byte length {} for `{name}`",
                        raw.len()
                    )));
                }
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            }
            Dtype::F16 => {
                if !raw.len().is_multiple_of(2) {
                    return Err(MetalError::Safetensors(format!(
                        "unaligned F16 byte length {} for `{name}`",
                        raw.len()
                    )));
                }
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_le_bytes(*c).to_f32())
                    .collect()
            }
            Dtype::BF16 => {
                if !raw.len().is_multiple_of(2) {
                    return Err(MetalError::Safetensors(format!(
                        "unaligned BF16 byte length {} for `{name}`",
                        raw.len()
                    )));
                }
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| bf16::from_le_bytes(*c).to_f32())
                    .collect()
            }
            other => {
                return Err(MetalError::UnsupportedDtype {
                    tensor: name.to_string(),
                    dtype: format!("{other:?}"),
                });
            }
        };
        Ok((shape, out))
    }

    /// Upload all floating-point tensors directly from the mmap into Unified Memory `SharedBuffer`s
    /// (converting FP32/FP16/BF16 -> `target_dtype` in a single pass with zero intermediate copies).
    pub fn upload_all_to_metal(
        &self,
        engine: &MetalEngine,
        target_dtype: WeightDType,
    ) -> Result<MetalWeightStore, MetalError> {
        let st = self.tensors()?;
        let mut weights = HashMap::with_capacity(st.len());
        for (name, view) in st.iter() {
            let shape = view.shape().to_vec();
            let src_dtype = view.dtype();
            let raw = view.data();
            let buffer = upload_tensor_bytes(engine, name, src_dtype, raw, target_dtype)?;
            weights.insert(
                name.to_string(),
                MetalWeightTensor {
                    shape,
                    dtype: target_dtype,
                    buffer,
                },
            );
        }
        Ok(MetalWeightStore {
            metadata: self.metadata.clone(),
            tensors: weights,
        })
    }
}

/// Single uploaded weight tensor resident in Unified Memory (`StorageModeShared`).
pub struct MetalWeightTensor {
    pub shape: Vec<usize>,
    pub dtype: WeightDType,
    pub buffer: SharedBuffer,
}

/// Collection of validated `RetaimNet` weight tensors resident in Metal Unified Memory.
pub struct MetalWeightStore {
    pub metadata: CheckpointMetadata,
    pub tensors: HashMap<String, MetalWeightTensor>,
}

impl MetalWeightStore {
    #[inline]
    pub fn get(&self, name: &str) -> Result<&MetalWeightTensor, MetalError> {
        self.tensors
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing weight tensor `{name}`")))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

fn upload_tensor_bytes(
    engine: &MetalEngine,
    name: &str,
    src_dtype: Dtype,
    raw: &[u8],
    target_dtype: WeightDType,
) -> Result<SharedBuffer, MetalError> {
    match (src_dtype, target_dtype) {
        // Fast zero-intermediate-allocation copy when source and target dtypes match.
        (Dtype::F16, WeightDType::F16) | (Dtype::F32, WeightDType::F32) => engine.upload_bytes(raw),
        // FP32 -> FP16 direct conversion straight into SharedBuffer contents.
        (Dtype::F32, WeightDType::F16) => {
            if !raw.len().is_multiple_of(4) {
                return Err(MetalError::Safetensors(format!(
                    "unaligned F32 byte length {} for `{name}`",
                    raw.len()
                )));
            }
            let elems = raw.len() / 4;
            let mut buf = engine.alloc_shared(elems * 2)?;
            let dst = buf.as_bytes_mut();
            for (i, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
                let val = f32::from_le_bytes(*chunk);
                let bits = f16::from_f32(val).to_le_bytes();
                dst[i * 2] = bits[0];
                dst[i * 2 + 1] = bits[1];
            }
            Ok(buf)
        }
        // BF16 -> FP16 direct conversion straight into SharedBuffer contents.
        (Dtype::BF16, WeightDType::F16) => {
            if !raw.len().is_multiple_of(2) {
                return Err(MetalError::Safetensors(format!(
                    "unaligned BF16 byte length {} for `{name}`",
                    raw.len()
                )));
            }
            let elems = raw.len() / 2;
            let mut buf = engine.alloc_shared(elems * 2)?;
            let dst = buf.as_bytes_mut();
            for (i, chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
                let val = bf16::from_le_bytes(*chunk).to_f32();
                let bits = f16::from_f32(val).to_le_bytes();
                dst[i * 2] = bits[0];
                dst[i * 2 + 1] = bits[1];
            }
            Ok(buf)
        }
        // FP16 -> FP32 direct conversion straight into SharedBuffer contents.
        (Dtype::F16, WeightDType::F32) => {
            if !raw.len().is_multiple_of(2) {
                return Err(MetalError::Safetensors(format!(
                    "unaligned F16 byte length {} for `{name}`",
                    raw.len()
                )));
            }
            let elems = raw.len() / 2;
            let mut buf = engine.alloc_shared(elems * 4)?;
            let dst = buf.as_bytes_mut();
            for (i, chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
                let val = f16::from_le_bytes(*chunk).to_f32();
                let bits = val.to_le_bytes();
                dst[i * 4..i * 4 + 4].copy_from_slice(&bits);
            }
            Ok(buf)
        }
        // BF16 -> FP32 direct conversion straight into SharedBuffer contents.
        (Dtype::BF16, WeightDType::F32) => {
            if !raw.len().is_multiple_of(2) {
                return Err(MetalError::Safetensors(format!(
                    "unaligned BF16 byte length {} for `{name}`",
                    raw.len()
                )));
            }
            let elems = raw.len() / 2;
            let mut buf = engine.alloc_shared(elems * 4)?;
            let dst = buf.as_bytes_mut();
            for (i, chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
                let val = bf16::from_le_bytes(*chunk).to_f32();
                let bits = val.to_le_bytes();
                dst[i * 4..i * 4 + 4].copy_from_slice(&bits);
            }
            Ok(buf)
        }
        (other, _) => Err(MetalError::UnsupportedDtype {
            tensor: name.to_string(),
            dtype: format!("{other:?}"),
        }),
    }
}

/// Insert `(key, value)` into a bounded FIFO cache while refusing to evict any key in `pinned`.
///
/// Used by both `MetalRetaimV7` and `MetalRetaimV9` so compiling missing keys for a heterogeneous
/// batch can never evict already-cached keys needed by rows in that same batch.
pub(crate) fn insert_r0_fifo_pinned<K: Copy + Eq + Hash, V>(
    map: &mut HashMap<K, V>,
    order: &mut VecDeque<K>,
    cap: usize,
    key: K,
    value: V,
    pinned: Option<&HashSet<K>>,
) {
    if let std::collections::hash_map::Entry::Occupied(mut occupied) = map.entry(key) {
        occupied.insert(value);
        return;
    }
    let mut rotations = 0usize;
    while map.len() >= cap {
        if let Some(old_key) = order.pop_front() {
            if pinned.is_some_and(|p| p.contains(&old_key)) {
                order.push_back(old_key);
                rotations += 1;
                if rotations >= order.len() {
                    break;
                }
                continue;
            }
            map.remove(&old_key);
        } else {
            break;
        }
    }
    map.insert(key, value);
    order.push_back(key);
}
