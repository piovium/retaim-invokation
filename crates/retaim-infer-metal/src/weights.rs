// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-copy `memmap2` + `safetensors` checkpoint reader with fail-closed `__metadata__`
// validation and direct upload to Unified Memory (`MTLResourceStorageModeShared`).

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use half::{bf16, f16};
use memmap2::Mmap;
use retaim_core::v2::generated::vocab::VOCAB_HASH;
use retaim_env::{ARCH_NAME, SAFETENSORS_DIMS_STR};
use safetensors::{Dtype, SafeTensors};

use crate::engine::{MetalEngine, SharedBuffer};
use crate::error::MetalError;

/// Architecture identifier string written by `train/retaim_train/model_v7.py` (`ARCH_V7_NAME`).
pub const ARCH_V7_NAME: &str = "v7.0-sheaf-evoformer-hypernet-adt";

/// Target floating-point representation for uploaded Metal weight buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightDType {
    F16,
    F32,
}

/// Validated `RetaimNet-v7` modular architecture toggles & sub-module dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V7Metadata {
    pub use_sheaf_bus: bool,
    pub use_r0_hypernet: bool,
    pub use_sheaf_sdpa: bool,
    pub use_mini_evoformer: bool,
    pub use_adt_modes: bool,
    pub use_structured_heads: bool,
    pub bus_channels: usize,
    pub r0_d_model: usize,
    pub r0_n_heads: usize,
    pub r0_n_layers: usize,
    pub pair_dim: usize,
    pub adt_num_modes: usize,
}

/// Validated `RetaimNet` checkpoint architecture metadata parsed from `.safetensors` `__metadata__`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointMetadata {
    pub arch: String,
    pub vocab_hash: String,
    pub dims: Option<String>,
    pub d_model: usize,
    pub heads: usize,
    pub layers: usize,
    pub ffn_mult: usize,
    pub relu_sq: bool,
    pub actor_h3_blocks: usize,
    pub critic_h3_blocks: usize,
    pub v7: Option<V7Metadata>,
}

impl CheckpointMetadata {
    /// Returns `true` if this checkpoint uses the `RetaimNet-v7` architecture (`ARCH_V7_NAME`).
    #[inline]
    pub fn is_v7(&self) -> bool {
        self.v7.is_some()
    }

    /// Expected hex-formatted `VOCAB_HASH` matching the compiled `retaim-core` registry.
    pub fn expected_vocab_hash() -> String {
        format!("{VOCAB_HASH:#018x}")
    }

    /// Fail-closed validation of `__metadata__` against current `ARCH_NAME` (v6) or `ARCH_V7_NAME` (v7),
    /// `VOCAB_HASH`, optional `dims` (`SAFETENSORS_DIMS_STR`), and required architecture dimensions.
    pub fn validate_from_map(meta: &HashMap<String, String>) -> Result<Self, MetalError> {
        let req = |key: &str| -> Result<&str, MetalError> {
            meta.get(key).map(String::as_str).ok_or_else(|| {
                MetalError::MetadataValidation(format!("missing required `{key}` metadata key"))
            })
        };
        let req_alias = |primary: &str, alias: &str| -> Result<&str, MetalError> {
            meta.get(primary)
                .or_else(|| meta.get(alias))
                .map(String::as_str)
                .ok_or_else(|| {
                    MetalError::MetadataValidation(format!(
                        "missing required `{primary}` (or `{alias}`) metadata key"
                    ))
                })
        };

        let arch = req("arch")?;
        let is_v7 = if arch == ARCH_NAME {
            false
        } else if arch == ARCH_V7_NAME {
            true
        } else {
            return Err(MetalError::MetadataValidation(format!(
                "`arch` mismatch: saved=`{arch}` expected=`{ARCH_NAME}` or `{ARCH_V7_NAME}`"
            )));
        };

        let vocab_hash = req("vocab_hash")?;
        let expected_hash = Self::expected_vocab_hash();
        if vocab_hash != expected_hash {
            return Err(MetalError::MetadataValidation(format!(
                "`vocab_hash` mismatch: saved=`{vocab_hash}` expected=`{expected_hash}`"
            )));
        }

        let dims = meta.get("dims").cloned();
        if let Some(ref d) = dims
            && d != SAFETENSORS_DIMS_STR
        {
            return Err(MetalError::MetadataValidation(format!(
                "`dims` mismatch: saved=`{d}` expected=`{SAFETENSORS_DIMS_STR}`"
            )));
        }

        let parse_usize = |name: &str, raw: &str| -> Result<usize, MetalError> {
            raw.parse::<usize>().map_err(|_| {
                MetalError::MetadataValidation(format!("invalid integer `{name}`=`{raw}`"))
            })
        };
        let parse_bool = |name: &str, raw: &str| -> Result<bool, MetalError> {
            match raw {
                "true" | "True" | "1" => Ok(true),
                "false" | "False" | "0" => Ok(false),
                _ => Err(MetalError::MetadataValidation(format!(
                    "invalid boolean `{name}`=`{raw}`"
                ))),
            }
        };

        let d_model = parse_usize("d_model", req("d_model")?)?;
        let heads = parse_usize("heads", req_alias("n_heads", "heads")?)?;
        let layers = parse_usize("layers", req_alias("n_layers", "layers")?)?;
        let ffn_mult = parse_usize("ffn_mult", req("ffn_mult")?)?;
        let relu_sq = parse_bool("relu_sq", req_alias("use_relu_sq", "relu_sq")?)?;

        if d_model == 0 || heads == 0 || !d_model.is_multiple_of(heads) {
            return Err(MetalError::MetadataValidation(format!(
                "invalid transformer dims: d_model={d_model}, heads={heads}"
            )));
        }
        if layers == 0 {
            return Err(MetalError::MetadataValidation(
                "invalid `layers`=0 (must be >= 1)".into(),
            ));
        }
        if ffn_mult == 0 {
            return Err(MetalError::MetadataValidation(
                "invalid `ffn_mult`=0 (must be >= 1)".into(),
            ));
        }

        let actor_h3_blocks = match meta.get("actor_h3_blocks") {
            Some(raw) => parse_usize("actor_h3_blocks", raw)?,
            None => 0,
        };
        let critic_h3_blocks = match meta.get("critic_h3_blocks") {
            Some(raw) => parse_usize("critic_h3_blocks", raw)?,
            None => 1,
        };

        let v7 = if is_v7 {
            let use_sheaf_bus = parse_bool("use_sheaf_bus", req("use_sheaf_bus")?)?;
            let use_r0_hypernet = parse_bool("use_r0_hypernet", req("use_r0_hypernet")?)?;
            let use_sheaf_sdpa = parse_bool("use_sheaf_sdpa", req("use_sheaf_sdpa")?)?;
            let use_mini_evoformer = parse_bool("use_mini_evoformer", req("use_mini_evoformer")?)?;
            let use_adt_modes = parse_bool("use_adt_modes", req("use_adt_modes")?)?;
            let use_structured_heads =
                parse_bool("use_structured_heads", req("use_structured_heads")?)?;
            let bus_channels = parse_usize("bus_channels", req("bus_channels")?)?;
            let r0_d_model = parse_usize("r0_d_model", req("r0_d_model")?)?;
            let r0_n_heads = parse_usize("r0_n_heads", req("r0_n_heads")?)?;
            let r0_n_layers = parse_usize("r0_n_layers", req("r0_n_layers")?)?;
            let pair_dim = parse_usize("pair_dim", req("pair_dim")?)?;
            let adt_num_modes = parse_usize("adt_num_modes", req("adt_num_modes")?)?;

            if use_sheaf_bus && bus_channels == 0 {
                return Err(MetalError::MetadataValidation(
                    "invalid `bus_channels`=0 when `use_sheaf_bus=true`".into(),
                ));
            }
            if use_r0_hypernet
                && (r0_d_model == 0
                    || r0_n_heads == 0
                    || !r0_d_model.is_multiple_of(r0_n_heads)
                    || r0_n_layers == 0)
            {
                return Err(MetalError::MetadataValidation(format!(
                    "invalid R0-HyperNet dims: r0_d_model={r0_d_model}, r0_n_heads={r0_n_heads}, r0_n_layers={r0_n_layers}"
                )));
            }
            if use_adt_modes && adt_num_modes == 0 {
                return Err(MetalError::MetadataValidation(
                    "invalid `adt_num_modes`=0 when `use_adt_modes=true`".into(),
                ));
            }

            Some(V7Metadata {
                use_sheaf_bus,
                use_r0_hypernet,
                use_sheaf_sdpa,
                use_mini_evoformer,
                use_adt_modes,
                use_structured_heads,
                bus_channels,
                r0_d_model,
                r0_n_heads,
                r0_n_layers,
                pair_dim,
                adt_num_modes,
            })
        } else {
            None
        };

        Ok(Self {
            arch: arch.to_string(),
            vocab_hash: vocab_hash.to_string(),
            dims,
            d_model,
            heads,
            layers,
            ffn_mult,
            relu_sq,
            actor_h3_blocks,
            critic_h3_blocks,
            v7,
        })
    }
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
        let metadata = CheckpointMetadata::validate_from_map(meta_map)?;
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
