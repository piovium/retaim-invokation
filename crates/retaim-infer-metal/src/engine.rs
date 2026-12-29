// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Safe Apple Silicon Metal compute engine, zero-allocation Unified Memory SharedArena,
// and single-command-buffer chained kernel dispatch.

/// Default scratch arena size (32 MiB) in Unified Memory (`StorageModeShared`).
pub const DEFAULT_ARENA_BYTES: usize = 32 * 1024 * 1024;

/// Metal buffer offset alignment requirement for Apple Silicon compute buffers (256 bytes).
pub const ARENA_ALIGN_BYTES: usize = 256;

/// Embedded Metal Shading Language (MSL) source compiled once per `MetalEngine`.
pub const METAL_KERNEL_SOURCE: &str = include_str!("shaders/retaim_kernels.metal");

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

/// Configuration for fused `rmsnorm_f16` / `rmsnorm_f32` dispatch.
#[derive(Clone, Copy, Debug)]
pub struct RmsNormConfig {
    pub rows: u32,
    pub d: u32,
    pub eps: f32,
    pub has_residual: bool,
    pub has_weight: bool,
    pub write_residual: bool,
    pub apply_silu: bool,
}

impl RmsNormConfig {
    #[inline]
    pub const fn new(rows: u32, d: u32) -> Self {
        Self {
            rows,
            d,
            eps: 1e-5,
            has_residual: false,
            has_weight: false,
            write_residual: false,
            apply_silu: false,
        }
    }
}

/// Configuration for tiled `gemm_f16_simdgroup` (`C = [relu^2](A @ B^T + bias + residual)`).
#[derive(Clone, Copy, Debug)]
pub struct GemmConfig {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub has_bias: bool,
    pub has_residual: bool,
    pub apply_relu_sq: bool,
}

impl GemmConfig {
    #[inline]
    pub const fn new(m: u32, n: u32, k: u32) -> Self {
        Self {
            m,
            n,
            k,
            has_bias: false,
            has_residual: false,
            apply_relu_sq: false,
        }
    }
}

/// Optional additive attention mask mode for `sdpa_qknorm_f16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdpaMaskMode {
    /// No additive attention mask.
    None,
    /// Broadcast key mask `[B, S_k]` (e.g. Context 64 padding mask).
    Mask1D,
    /// Full pairwise mask `[B, S_q, S_k]`.
    Mask2D,
}

/// Configuration for fused single-pass online-softmax `sdpa_qknorm_f16`.
#[derive(Clone, Copy, Debug)]
pub struct SdpaConfig {
    pub batch: u32,
    pub seq_q: u32,
    pub seq_k: u32,
    pub n_heads: u32,
    pub d_head: u32,
    pub q_row_stride: u32,
    pub k_row_stride: u32,
    pub v_row_stride: u32,
    pub o_row_stride: u32,
    pub scale: f32,
    pub eps: f32,
    pub apply_qk_norm: bool,
    pub mask_mode: SdpaMaskMode,
    pub apply_qwen_gate: bool,
}

impl SdpaConfig {
    /// Build a standard contiguous `[B, S, H, Dh]` SDPA configuration with QK-Norm enabled.
    #[inline]
    pub fn contiguous(batch: u32, seq_q: u32, seq_k: u32, n_heads: u32, d_head: u32) -> Self {
        let d_model = n_heads * d_head;
        Self {
            batch,
            seq_q,
            seq_k,
            n_heads,
            d_head,
            q_row_stride: d_model,
            k_row_stride: d_model,
            v_row_stride: d_model,
            o_row_stride: d_model,
            scale: (d_head as f32).sqrt().recip(),
            eps: 1e-5,
            apply_qk_norm: true,
            mask_mode: SdpaMaskMode::None,
            apply_qwen_gate: false,
        }
    }
}

/// Configuration for fused 5-bank hand-card pointer scoring `pointer_5bank_f16`.
#[derive(Clone, Copy, Debug)]
pub struct Pointer5BankConfig {
    pub batch: u32,
    pub n_cards: u32,
    pub ptr_dim: u32,
    pub ptr_scale: f32,
    pub has_notarget: bool,
    pub zero_char_slot3: bool,
}

impl Pointer5BankConfig {
    #[inline]
    pub fn new(batch: u32) -> Self {
        let ptr_dim = 32u32;
        Self {
            batch,
            n_cards: 10,
            ptr_dim,
            ptr_scale: (ptr_dim as f32).sqrt().recip(),
            has_notarget: true,
            zero_char_slot3: true,
        }
    }
}

/// Hardware & wall-clock timing for a single committed Metal command buffer.
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchTiming {
    /// On-GPU execution duration `(GPUEndTime - GPUStartTime)` in milliseconds.
    pub gpu_ms: f64,
    /// Host wall-clock submit-to-completion duration in milliseconds.
    pub wall_ms: f64,
    /// Total compute dispatches encoded in the command buffer.
    pub dispatches: usize,
}

/// Lightweight offset handle allocated from a [`SharedArena`] with zero heap/Metal allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaSlice {
    pub offset_bytes: usize,
    pub len_bytes: usize,
}

/// Borrowed view into a [`SharedBuffer`] at a byte offset.
#[derive(Clone, Copy)]
pub struct BufferView<'a> {
    pub buffer: &'a SharedBuffer,
    pub offset_bytes: usize,
    pub len_bytes: usize,
}

// ============================================================================
// macOS Metal Implementation (`objc2-metal` 0.3.2)
// ============================================================================

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::c_void;
    use std::ptr::NonNull;

    use half::f16;
    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
        MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLibrary, MTLResourceOptions,
        MTLSize,
    };

    use super::{
        ARENA_ALIGN_BYTES, ArenaSlice, BatchTiming, BufferView, DEFAULT_ARENA_BYTES, GemmConfig,
        METAL_KERNEL_SOURCE, Pointer5BankConfig, RmsNormConfig, SdpaConfig, SdpaMaskMode, align_up,
    };
    use crate::error::MetalError;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsNormParamsRaw {
        rows: u32,
        d: u32,
        eps: f32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemmParamsRaw {
        m: u32,
        n: u32,
        k: u32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FfnGateParamsRaw {
        rows: u32,
        d_ff: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SdpaParamsRaw {
        batch: u32,
        seq_q: u32,
        seq_k: u32,
        n_heads: u32,
        d_head: u32,
        q_row_stride: u32,
        k_row_stride: u32,
        v_row_stride: u32,
        o_row_stride: u32,
        scale: f32,
        eps: f32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Pointer5BankParamsRaw {
        batch: u32,
        n_cards: u32,
        ptr_dim: u32,
        ptr_scale: f32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PackTokensParamsRaw {
        batch: u32,
        dense_vocab_size: u32,
        vocab_size: u32,
        t_in_stride: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PackGlobalEquipParamsRaw {
        batch: u32,
        dense_vocab_size: u32,
        vocab_size: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SplitFuseParamsRaw {
        batch: u32,
        d: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PoolCtxParamsRaw {
        batch: u32,
        d: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PolicyPtrProjParamsRaw {
        batch: u32,
        d: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PolicyAssembleParamsRaw {
        batch: u32,
        d: u32,
        ptr_scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LinearHeadF32ParamsRaw {
        m: u32,
        n: u32,
        k: u32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ConcatCtxPrivParamsRaw {
        batch: u32,
        d: u32,
        priv_dim: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GatherCharsParamsRaw {
        batch: u32,
        d: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SheafEquipReduceParamsRaw {
        batch: u32,
        d: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PackR0CharsParamsRaw {
        batch: u32,
        dense_vocab_size: u32,
        vocab_size: u32,
        tok_row_stride: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AddPosEmbParamsRaw {
        batch: u32,
        seq: u32,
        d: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct R0PoolMeanParamsRaw {
        batch: u32,
        d_m: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SplitFuseV7ParamsRaw {
        batch: u32,
        d: u32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BusIncidenceParamsRaw {
        batch: u32,
        d_bus: u32,
        dense_vocab_size: u32,
        vocab_size: u32,
        inv_scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AdtComputeModsParamsRaw {
        batch: u32,
        d: u32,
        n_modes: u32,
        n_layers: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AdtModResidualParamsRaw {
        batch: u32,
        seq: u32,
        d: u32,
        layer_idx: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PackR0DeckParamsRaw {
        batch: u32,
        dense_vocab_size: u32,
        vocab_size: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MulRowMaskParamsRaw {
        rows: u32,
        d: u32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct R0DeckBusParamsRaw {
        batch: u32,
        d_bus: u32,
        vocab_size: u32,
        inv_scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct R0SpeedFuseParamsRaw {
        batch: u32,
        d: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AdtComputeModsV9ParamsRaw {
        batch: u32,
        d: u32,
        n_modes: u32,
        n_layers: u32,
        eps: f32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BlockAttnResParamsRaw {
        rows: u32,
        d: u32,
        num_sources: u32,
        query_row: u32,
        eps: f32,
    }

    /// Unified Memory (`MTLResourceStorageModeShared`) Metal buffer.
    pub struct SharedBuffer {
        raw: Retained<ProtocolObject<dyn MTLBuffer>>,
        len_bytes: usize,
    }

    impl SharedBuffer {
        #[inline]
        pub fn len_bytes(&self) -> usize {
            self.len_bytes
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len_bytes == 0
        }

        #[inline]
        pub fn view(&self) -> BufferView<'_> {
            BufferView {
                buffer: self,
                offset_bytes: 0,
                len_bytes: self.len_bytes,
            }
        }

        #[inline]
        pub fn subview(
            &self,
            offset_bytes: usize,
            len_bytes: usize,
        ) -> Result<BufferView<'_>, MetalError> {
            let end = offset_bytes.checked_add(len_bytes).ok_or_else(|| {
                MetalError::InvalidDimensions("buffer subview offset overflow".into())
            })?;
            if end > self.len_bytes {
                return Err(MetalError::InvalidDimensions(format!(
                    "buffer subview [{offset_bytes}..{end}) exceeds buffer len {}",
                    self.len_bytes
                )));
            }
            Ok(BufferView {
                buffer: self,
                offset_bytes,
                len_bytes,
            })
        }

        #[inline]
        pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
            &self.raw
        }

        /// Direct zero-copy CPU read-only byte view of Unified Memory contents.
        ///
        /// Caller must ensure no GPU command buffer is concurrently writing to this buffer.
        #[allow(unsafe_code)]
        #[inline]
        pub fn as_bytes(&self) -> &[u8] {
            if self.len_bytes == 0 {
                return &[];
            }
            let ptr = self.raw.contents().as_ptr().cast::<u8>();
            // SAFETY: `MTLBuffer` was allocated with `StorageModeShared` and `len_bytes` bytes.
            unsafe { std::slice::from_raw_parts(ptr, self.len_bytes) }
        }

        /// Direct zero-copy CPU mutable byte view of Unified Memory contents.
        #[allow(unsafe_code)]
        #[inline]
        pub fn as_bytes_mut(&mut self) -> &mut [u8] {
            if self.len_bytes == 0 {
                return &mut [];
            }
            let ptr = self.raw.contents().as_ptr().cast::<u8>();
            // SAFETY: `&mut self` guarantees exclusive CPU access; buffer has `len_bytes` shared bytes.
            unsafe { std::slice::from_raw_parts_mut(ptr, self.len_bytes) }
        }

        /// Copy `f16` elements directly into this shared buffer starting at `offset_bytes`.
        #[allow(unsafe_code)]
        pub fn write_f16_at(
            &mut self,
            offset_bytes: usize,
            data: &[f16],
        ) -> Result<(), MetalError> {
            let byte_len = std::mem::size_of_val(data);
            let dst = self.as_bytes_mut();
            let end = offset_bytes.checked_add(byte_len).ok_or_else(|| {
                MetalError::InvalidDimensions("write_f16_at offset overflow".into())
            })?;
            if end > dst.len() {
                return Err(MetalError::InvalidDimensions(format!(
                    "write_f16_at [{offset_bytes}..{end}) exceeds buffer len {}",
                    dst.len()
                )));
            }
            // SAFETY: `f16` is a plain 2-byte POD value (`repr(transparent)` over `u16`).
            let src = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
            dst[offset_bytes..end].copy_from_slice(src);
            Ok(())
        }

        /// Read `elems` `f16` values from Unified Memory starting at `offset_bytes`.
        #[allow(unsafe_code)]
        pub fn read_f16_at(
            &self,
            offset_bytes: usize,
            elems: usize,
        ) -> Result<Vec<f16>, MetalError> {
            let byte_len = elems
                .checked_mul(std::mem::size_of::<f16>())
                .ok_or_else(|| MetalError::InvalidDimensions("read_f16_at size overflow".into()))?;
            let src = self.as_bytes();
            let end = offset_bytes.checked_add(byte_len).ok_or_else(|| {
                MetalError::InvalidDimensions("read_f16_at offset overflow".into())
            })?;
            if end > src.len() {
                return Err(MetalError::InvalidDimensions(format!(
                    "read_f16_at [{offset_bytes}..{end}) exceeds buffer len {}",
                    src.len()
                )));
            }
            let mut out = vec![f16::ZERO; elems];
            // SAFETY: `f16` is 2-byte POD; `out` has `byte_len` bytes.
            let dst =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), byte_len) };
            dst.copy_from_slice(&src[offset_bytes..end]);
            Ok(out)
        }

        /// Copy `f32` elements directly into this shared buffer starting at `offset_bytes`.
        #[allow(unsafe_code)]
        pub fn write_f32_at(
            &mut self,
            offset_bytes: usize,
            data: &[f32],
        ) -> Result<(), MetalError> {
            let byte_len = std::mem::size_of_val(data);
            let dst = self.as_bytes_mut();
            let end = offset_bytes.checked_add(byte_len).ok_or_else(|| {
                MetalError::InvalidDimensions("write_f32_at offset overflow".into())
            })?;
            if end > dst.len() {
                return Err(MetalError::InvalidDimensions(format!(
                    "write_f32_at [{offset_bytes}..{end}) exceeds buffer len {}",
                    dst.len()
                )));
            }
            // SAFETY: `f32` is 4-byte POD.
            let src = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
            dst[offset_bytes..end].copy_from_slice(src);
            Ok(())
        }

        /// Read `elems` `f32` values from Unified Memory starting at `offset_bytes`.
        #[allow(unsafe_code)]
        pub fn read_f32_at(
            &self,
            offset_bytes: usize,
            elems: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let byte_len = elems
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| MetalError::InvalidDimensions("read_f32_at size overflow".into()))?;
            let src = self.as_bytes();
            let end = offset_bytes.checked_add(byte_len).ok_or_else(|| {
                MetalError::InvalidDimensions("read_f32_at offset overflow".into())
            })?;
            if end > src.len() {
                return Err(MetalError::InvalidDimensions(format!(
                    "read_f32_at [{offset_bytes}..{end}) exceeds buffer len {}",
                    src.len()
                )));
            }
            let mut out = vec![0.0f32; elems];
            // SAFETY: `f32` is 4-byte POD; `out` has `byte_len` bytes.
            let dst =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), byte_len) };
            dst.copy_from_slice(&src[offset_bytes..end]);
            Ok(out)
        }

        /// Copy `i32` elements directly into this shared buffer starting at `offset_bytes`.
        #[allow(unsafe_code)]
        pub fn write_i32_at(
            &mut self,
            offset_bytes: usize,
            data: &[i32],
        ) -> Result<(), MetalError> {
            let byte_len = std::mem::size_of_val(data);
            let dst = self.as_bytes_mut();
            let end = offset_bytes.checked_add(byte_len).ok_or_else(|| {
                MetalError::InvalidDimensions("write_i32_at offset overflow".into())
            })?;
            if end > dst.len() {
                return Err(MetalError::InvalidDimensions(format!(
                    "write_i32_at [{offset_bytes}..{end}) exceeds buffer len {}",
                    dst.len()
                )));
            }
            // SAFETY: `i32` is 4-byte POD.
            let src = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
            dst[offset_bytes..end].copy_from_slice(src);
            Ok(())
        }
    }

    /// Persistent bump-allocated Unified Memory scratch buffer pool.
    ///
    /// Eliminates all per-inference `newBufferWithLength` allocations by handing out
    /// 256-byte-aligned [`ArenaSlice`] offsets within a single `StorageModeShared` buffer.
    pub struct SharedArena {
        buffer: SharedBuffer,
        cursor: usize,
    }

    impl SharedArena {
        pub fn new(buffer: SharedBuffer) -> Self {
            Self { buffer, cursor: 0 }
        }

        #[inline]
        pub fn capacity_bytes(&self) -> usize {
            self.buffer.len_bytes()
        }

        #[inline]
        pub fn used_bytes(&self) -> usize {
            self.cursor
        }

        #[inline]
        pub fn reset(&mut self) {
            self.cursor = 0;
        }

        /// Allocate `bytes` rounded up to 256-byte alignment from the persistent scratch buffer.
        #[inline]
        pub fn alloc_bytes(&mut self, bytes: usize) -> Result<ArenaSlice, MetalError> {
            let aligned_len = align_up(bytes.max(1), ARENA_ALIGN_BYTES);
            let next = self
                .cursor
                .checked_add(aligned_len)
                .ok_or(MetalError::ArenaOverflow {
                    requested: usize::MAX,
                    capacity: self.buffer.len_bytes(),
                })?;
            if next > self.buffer.len_bytes() {
                return Err(MetalError::ArenaOverflow {
                    requested: next,
                    capacity: self.buffer.len_bytes(),
                });
            }
            let slice = ArenaSlice {
                offset_bytes: self.cursor,
                len_bytes: bytes,
            };
            self.cursor = next;
            Ok(slice)
        }

        #[inline]
        pub fn alloc_f16(&mut self, elems: usize) -> Result<ArenaSlice, MetalError> {
            let bytes = elems
                .checked_mul(std::mem::size_of::<f16>())
                .ok_or_else(|| MetalError::InvalidDimensions("alloc_f16 size overflow".into()))?;
            self.alloc_bytes(bytes)
        }

        #[inline]
        pub fn alloc_f32(&mut self, elems: usize) -> Result<ArenaSlice, MetalError> {
            let bytes = elems
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| MetalError::InvalidDimensions("alloc_f32 size overflow".into()))?;
            self.alloc_bytes(bytes)
        }

        #[inline]
        pub fn alloc_i32(&mut self, elems: usize) -> Result<ArenaSlice, MetalError> {
            let bytes = elems
                .checked_mul(std::mem::size_of::<i32>())
                .ok_or_else(|| MetalError::InvalidDimensions("alloc_i32 size overflow".into()))?;
            self.alloc_bytes(bytes)
        }

        #[inline]
        pub fn view(&self, slice: ArenaSlice) -> BufferView<'_> {
            BufferView {
                buffer: &self.buffer,
                offset_bytes: slice.offset_bytes,
                len_bytes: slice.len_bytes,
            }
        }

        #[inline]
        pub fn subview(&self, slice: ArenaSlice, extra_offset_bytes: usize) -> BufferView<'_> {
            debug_assert!(extra_offset_bytes <= slice.len_bytes);
            BufferView {
                buffer: &self.buffer,
                offset_bytes: slice.offset_bytes + extra_offset_bytes,
                len_bytes: slice.len_bytes.saturating_sub(extra_offset_bytes),
            }
        }

        #[inline]
        pub fn buffer(&self) -> &SharedBuffer {
            &self.buffer
        }

        #[inline]
        pub fn buffer_mut(&mut self) -> &mut SharedBuffer {
            &mut self.buffer
        }

        pub fn write_f16(&mut self, slice: ArenaSlice, data: &[f16]) -> Result<(), MetalError> {
            self.buffer.write_f16_at(slice.offset_bytes, data)
        }

        pub fn read_f16(&self, slice: ArenaSlice, elems: usize) -> Result<Vec<f16>, MetalError> {
            self.buffer.read_f16_at(slice.offset_bytes, elems)
        }

        pub fn write_f32(&mut self, slice: ArenaSlice, data: &[f32]) -> Result<(), MetalError> {
            self.buffer.write_f32_at(slice.offset_bytes, data)
        }

        pub fn read_f32(&self, slice: ArenaSlice, elems: usize) -> Result<Vec<f32>, MetalError> {
            self.buffer.read_f32_at(slice.offset_bytes, elems)
        }

        pub fn write_i32(&mut self, slice: ArenaSlice, data: &[i32]) -> Result<(), MetalError> {
            self.buffer.write_i32_at(slice.offset_bytes, data)
        }
    }

    struct Pipelines {
        rmsnorm_f16_fast: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rmsnorm_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rmsnorm_f32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gemm_f16_32x32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gemm_f16_64x64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gemm_f16_64x64_fast: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gemm_f16_skinny: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        relu_sq_gate_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        relu_sq_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        relu_sq_f16_vec4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        swiglu_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        sdpa_qknorm_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        sdpa_qknorm_f16_mma: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pointer_5bank_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pack_tokens_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pack_global_and_equip_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pack_global_and_equip_mean_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pack_simple_deck_mean_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        split_fuse_core_ctx_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pool_ctx_cat_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        policy_ptr_proj32_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        policy_assemble_log_softmax_f32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        linear_f16_to_f32_head: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        concat_ctx_priv_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pack_global_and_equip_v7_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gather_chars_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        sheaf_equip_reduce_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pack_r0_chars_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        add_pos_emb_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        r0_pool_mean_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        split_fuse_core_ctx_v7_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        bus_incidence_pass_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        adt_compute_mods_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        adt_mod_residual_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pack_r0_deck_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        mul_row_mask_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        r0_deck_bus_pass_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        r0_speed_fuse_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        split_fuse_core_ctx_v9_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        full_bus96_incidence_pass_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        adt_compute_mods_v9_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        block_attnres_aggregate_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    }

    /// Native Apple Silicon Metal inference engine with cached compute pipelines and a
    /// persistent zero-allocation Unified Memory [`SharedArena`].
    pub struct MetalEngine {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pipelines: Pipelines,
        arena: SharedArena,
    }

    impl MetalEngine {
        /// Create a new Metal engine on the system default Apple Silicon GPU with a 32 MiB arena.
        pub fn new() -> Result<Self, MetalError> {
            Self::with_arena_bytes(DEFAULT_ARENA_BYTES)
        }

        /// Create a new Metal engine with a custom scratch arena capacity in bytes.
        pub fn with_arena_bytes(arena_bytes: usize) -> Result<Self, MetalError> {
            let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::DeviceUnavailable)?;
            let queue = device
                .newCommandQueue()
                .ok_or(MetalError::QueueCreationFailed)?;

            let source = NSString::from_str(METAL_KERNEL_SOURCE);
            let library = device
                .newLibraryWithSource_options_error(&source, None)
                .map_err(|err| MetalError::ShaderCompile(err.localizedDescription().to_string()))?;

            let make_pso = |name: &str| -> Result<
                Retained<ProtocolObject<dyn MTLComputePipelineState>>,
                MetalError,
            > {
                let fn_name = NSString::from_str(name);
                let func = library
                    .newFunctionWithName(&fn_name)
                    .ok_or_else(|| MetalError::FunctionNotFound(name.to_string()))?;
                device
                    .newComputePipelineStateWithFunction_error(&func)
                    .map_err(|err| {
                        MetalError::PipelineCreation(format!(
                            "{name}: {}",
                            err.localizedDescription()
                        ))
                    })
            };

            let pipelines = Pipelines {
                rmsnorm_f16_fast: make_pso("rmsnorm_f16_fast")?,
                rmsnorm_f16: make_pso("rmsnorm_f16")?,
                rmsnorm_f32: make_pso("rmsnorm_f32")?,
                gemm_f16_32x32: make_pso("gemm_f16_simdgroup_32x32")?,
                gemm_f16_64x64: make_pso("gemm_f16_simdgroup_64x64")?,
                gemm_f16_64x64_fast: make_pso("gemm_f16_simdgroup_64x64_fast")?,
                gemm_f16_skinny: make_pso("gemm_f16_skinny")?,
                relu_sq_gate_f16: make_pso("relu_sq_gate_f16")?,
                relu_sq_f16: make_pso("relu_sq_f16")?,
                relu_sq_f16_vec4: make_pso("relu_sq_f16_vec4")?,
                swiglu_f16: make_pso("swiglu_f16")?,
                sdpa_qknorm_f16: make_pso("sdpa_qknorm_f16")?,
                sdpa_qknorm_f16_mma: make_pso("sdpa_qknorm_f16_mma")?,
                pointer_5bank_f16: make_pso("pointer_5bank_f16")?,
                pack_tokens_f16: make_pso("pack_tokens_f16")?,
                pack_global_and_equip_f16: make_pso("pack_global_and_equip_f16")?,
                pack_global_and_equip_mean_f16: make_pso("pack_global_and_equip_mean_f16")?,
                pack_simple_deck_mean_f16: make_pso("pack_simple_deck_mean_f16")?,
                split_fuse_core_ctx_f16: make_pso("split_fuse_core_ctx_f16")?,
                pool_ctx_cat_f16: make_pso("pool_ctx_cat_f16")?,
                policy_ptr_proj32_f16: make_pso("policy_ptr_proj32_f16")?,
                policy_assemble_log_softmax_f32: make_pso("policy_assemble_log_softmax_f32")?,
                linear_f16_to_f32_head: make_pso("linear_f16_to_f32_head")?,
                concat_ctx_priv_f16: make_pso("concat_ctx_priv_f16")?,
                pack_global_and_equip_v7_f16: make_pso("pack_global_and_equip_v7_f16")?,
                gather_chars_f16: make_pso("gather_chars_f16")?,
                sheaf_equip_reduce_f16: make_pso("sheaf_equip_reduce_f16")?,
                pack_r0_chars_f16: make_pso("pack_r0_chars_f16")?,
                add_pos_emb_f16: make_pso("add_pos_emb_f16")?,
                r0_pool_mean_f16: make_pso("r0_pool_mean_f16")?,
                split_fuse_core_ctx_v7_f16: make_pso("split_fuse_core_ctx_v7_f16")?,
                bus_incidence_pass_f16: make_pso("bus_incidence_pass_f16")?,
                adt_compute_mods_f16: make_pso("adt_compute_mods_f16")?,
                adt_mod_residual_f16: make_pso("adt_mod_residual_f16")?,
                pack_r0_deck_f16: make_pso("pack_r0_deck_f16")?,
                mul_row_mask_f16: make_pso("mul_row_mask_f16")?,
                r0_deck_bus_pass_f16: make_pso("r0_deck_bus_pass_f16")?,
                r0_speed_fuse_f16: make_pso("r0_speed_fuse_f16")?,
                split_fuse_core_ctx_v9_f16: make_pso("split_fuse_core_ctx_v9_f16")?,
                full_bus96_incidence_pass_f16: make_pso("full_bus96_incidence_pass_f16")?,
                adt_compute_mods_v9_f16: make_pso("adt_compute_mods_v9_f16")?,
                block_attnres_aggregate_f16: make_pso("block_attnres_aggregate_f16")?,
            };

            let arena_buf = Self::alloc_shared_on(&device, arena_bytes.max(ARENA_ALIGN_BYTES))?;
            Ok(Self {
                device,
                queue,
                pipelines,
                arena: SharedArena::new(arena_buf),
            })
        }

        fn alloc_shared_on(
            device: &ProtocolObject<dyn MTLDevice>,
            bytes: usize,
        ) -> Result<SharedBuffer, MetalError> {
            let alloc_len = bytes.max(1);
            let opts = MTLResourceOptions::StorageModeShared
                | MTLResourceOptions::HazardTrackingModeUntracked;
            let raw = device
                .newBufferWithLength_options(alloc_len, opts)
                .ok_or(MetalError::BufferAllocation { bytes: alloc_len })?;
            Ok(SharedBuffer {
                raw,
                len_bytes: bytes,
            })
        }

        /// Human-readable Metal GPU name (e.g. `"Apple M4"`).
        pub fn device_name(&self) -> String {
            self.device.name().to_string()
        }

        #[inline]
        pub fn arena(&self) -> &SharedArena {
            &self.arena
        }

        #[inline]
        pub fn arena_mut(&mut self) -> &mut SharedArena {
            &mut self.arena
        }

        /// Allocate a new Unified Memory (`StorageModeShared`) buffer on this device.
        pub fn alloc_shared(&self, bytes: usize) -> Result<SharedBuffer, MetalError> {
            Self::alloc_shared_on(&self.device, bytes)
        }

        /// Upload raw bytes into a new `StorageModeShared` buffer.
        pub fn upload_bytes(&self, data: &[u8]) -> Result<SharedBuffer, MetalError> {
            let mut buf = self.alloc_shared(data.len())?;
            buf.as_bytes_mut().copy_from_slice(data);
            Ok(buf)
        }

        /// Upload an `f16` slice into a new `StorageModeShared` buffer.
        pub fn upload_f16(&self, data: &[f16]) -> Result<SharedBuffer, MetalError> {
            let mut buf = self.alloc_shared(std::mem::size_of_val(data))?;
            buf.write_f16_at(0, data)?;
            Ok(buf)
        }

        /// Upload an `f32` slice into a new `StorageModeShared` buffer.
        pub fn upload_f32(&self, data: &[f32]) -> Result<SharedBuffer, MetalError> {
            let mut buf = self.alloc_shared(std::mem::size_of_val(data))?;
            buf.write_f32_at(0, data)?;
            Ok(buf)
        }

        /// Upload an `i32` slice into a new `StorageModeShared` buffer.
        pub fn upload_i32(&self, data: &[i32]) -> Result<SharedBuffer, MetalError> {
            let mut buf = self.alloc_shared(std::mem::size_of_val(data))?;
            buf.write_i32_at(0, data)?;
            Ok(buf)
        }

        /// Encode an arbitrary chain of compute kernels into a SINGLE `MTLCommandBuffer` and
        /// serial `MTLComputeCommandEncoder`, then commit and wait until completion.
        pub fn encode_batch<F>(&self, f: F) -> Result<(), MetalError>
        where
            F: FnOnce(&mut ComputeBatch<'_>) -> Result<(), MetalError>,
        {
            self.encode_batch_timed(f).map(|_| ())
        }

        /// Same as [`Self::encode_batch`], returning exact Metal hardware GPU and wall-clock timings.
        pub fn encode_batch_timed<F>(&self, f: F) -> Result<BatchTiming, MetalError>
        where
            F: FnOnce(&mut ComputeBatch<'_>) -> Result<(), MetalError>,
        {
            self.encode_batch_with_type(MTLDispatchType::Serial, f)
        }

        /// Encode compute kernels into a SINGLE `MTLCommandBuffer` using a **concurrent**
        /// `MTLComputeCommandEncoder` (`MTLDispatchType::Concurrent`). Call [`ComputeBatch::barrier`]
        /// between producer and consumer dispatches; independent dispatches execute in parallel!
        pub fn encode_concurrent_batch<F>(&self, f: F) -> Result<(), MetalError>
        where
            F: FnOnce(&mut ComputeBatch<'_>) -> Result<(), MetalError>,
        {
            self.encode_concurrent_batch_timed(f).map(|_| ())
        }

        /// Same as [`Self::encode_concurrent_batch`], returning hardware GPU and wall-clock timings.
        pub fn encode_concurrent_batch_timed<F>(&self, f: F) -> Result<BatchTiming, MetalError>
        where
            F: FnOnce(&mut ComputeBatch<'_>) -> Result<(), MetalError>,
        {
            self.encode_batch_with_type(MTLDispatchType::Concurrent, f)
        }

        fn encode_batch_with_type<F>(
            &self,
            dispatch_type: MTLDispatchType,
            f: F,
        ) -> Result<BatchTiming, MetalError>
        where
            F: FnOnce(&mut ComputeBatch<'_>) -> Result<(), MetalError>,
        {
            autoreleasepool(|_| {
                let t0 = std::time::Instant::now();
                let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                    MetalError::CommandBufferError("failed to create command buffer".into())
                })?;
                let encoder = cmd_buf
                    .computeCommandEncoderWithDispatchType(dispatch_type)
                    .ok_or_else(|| {
                        MetalError::CommandBufferError("failed to create compute encoder".into())
                    })?;

                let mut batch = ComputeBatch {
                    pipelines: &self.pipelines,
                    encoder: &encoder,
                    dispatches: 0,
                    is_concurrent: dispatch_type == MTLDispatchType::Concurrent,
                };
                let res = f(&mut batch);
                let dispatches = batch.dispatches;
                encoder.endEncoding();
                res?;

                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

                if cmd_buf.status() != MTLCommandBufferStatus::Completed {
                    let detail = cmd_buf
                        .error()
                        .map(|e| e.localizedDescription().to_string())
                        .unwrap_or_else(|| format!("status={:?}", cmd_buf.status()));
                    return Err(MetalError::CommandBufferError(detail));
                }
                let gpu_start = cmd_buf.GPUStartTime();
                let gpu_end = cmd_buf.GPUEndTime();
                let gpu_ms = if gpu_end > gpu_start && gpu_start > 0.0 {
                    (gpu_end - gpu_start) * 1000.0
                } else {
                    wall_ms
                };
                Ok(BatchTiming {
                    gpu_ms,
                    wall_ms,
                    dispatches,
                })
            })
        }
    }

    /// Active single-command-buffer compute encoder handle.
    pub struct ComputeBatch<'a> {
        pipelines: &'a Pipelines,
        encoder: &'a ProtocolObject<dyn MTLComputeCommandEncoder>,
        dispatches: usize,
        is_concurrent: bool,
    }

    impl<'a> ComputeBatch<'a> {
        #[inline]
        pub fn dispatch_count(&self) -> usize {
            self.dispatches
        }

        /// Insert a Metal buffer memory barrier (`MTLBarrierScope::Buffers`).
        ///
        /// Required between dependent dispatches inside [`MetalEngine::encode_concurrent_batch`]
        /// (and automatically emitted by serial dispatch when using `Untracked` buffers).
        #[inline]
        pub fn barrier(&mut self) {
            self.encoder
                .memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }

        #[inline]
        fn maybe_serial_barrier(&self) {
            // Because `SharedBuffer` uses `HazardTrackingModeUntracked` to avoid unnecessary
            // driver-side L2 stalls across independent concurrent dispatches, emit an explicit
            // lightweight buffer barrier before each subsequent dispatch in Serial mode.
            if !self.is_concurrent && self.dispatches > 0 {
                self.encoder
                    .memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
        }

        #[allow(unsafe_code)]
        #[inline]
        fn bind_buffer(&self, view: BufferView<'_>, index: usize) {
            // SAFETY: Caller retains the underlying `SharedBuffer` for the lifetime of `encode_batch`
            // (which commits & waits synchronously before returning).
            unsafe {
                self.encoder.setBuffer_offset_atIndex(
                    Some(view.buffer.raw()),
                    view.offset_bytes,
                    index,
                );
            }
        }

        #[allow(unsafe_code)]
        #[inline]
        fn bind_bytes<T: Copy>(&self, value: &T, index: usize) {
            let ptr = NonNull::from(value).cast::<c_void>();
            // SAFETY: `setBytes` copies `size_of::<T>()` bytes immediately into the command stream.
            unsafe {
                self.encoder
                    .setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
            }
        }

        /// Encode fused `rmsnorm_f16` (`out = rmsnorm(x [+ residual]) [* weight]`).
        pub fn rmsnorm_f16(
            &mut self,
            x: BufferView<'_>,
            residual: Option<BufferView<'_>>,
            weight: Option<BufferView<'_>>,
            out: BufferView<'_>,
            resid_out: Option<BufferView<'_>>,
            cfg: RmsNormConfig,
        ) -> Result<(), MetalError> {
            if cfg.rows == 0 || cfg.d == 0 {
                return Err(MetalError::InvalidDimensions(format!(
                    "rmsnorm requires rows > 0 and d > 0 (got rows={}, d={})",
                    cfg.rows, cfg.d
                )));
            }
            if cfg.d.is_multiple_of(4) && cfg.d <= 512 {
                let has_res = cfg.has_residual && residual.is_some();
                let has_w = cfg.has_weight && weight.is_some();
                let write_res = has_res && cfg.write_residual && resid_out.is_some();
                let flags = u32::from(has_res)
                    | (u32::from(has_w) << 1)
                    | (u32::from(write_res) << 2)
                    | (u32::from(cfg.apply_silu) << 3);
                let params = RmsNormParamsRaw {
                    rows: cfg.rows,
                    d: cfg.d,
                    eps: cfg.eps,
                    flags,
                };
                self.encoder
                    .setComputePipelineState(&self.pipelines.rmsnorm_f16_fast);
                self.bind_buffer(x, 0);
                self.bind_buffer(residual.unwrap_or(x), 1);
                self.bind_buffer(weight.unwrap_or(x), 2);
                self.bind_buffer(out, 3);
                self.bind_buffer(resid_out.unwrap_or(out), 4);
                self.bind_bytes(&params, 5);

                let grid = MTLSize {
                    width: (cfg.rows as usize).div_ceil(4),
                    height: 1,
                    depth: 1,
                };
                let tpg = MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                };
                self.maybe_serial_barrier();
                self.encoder
                    .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
                self.dispatches += 1;
                return Ok(());
            }
            self.rmsnorm_common(
                &self.pipelines.rmsnorm_f16,
                x,
                residual,
                weight,
                out,
                resid_out,
                cfg,
            )
        }

        /// Encode fused `rmsnorm_f32` (`out = rmsnorm(x [+ residual]) [* weight]`).
        pub fn rmsnorm_f32(
            &mut self,
            x: BufferView<'_>,
            residual: Option<BufferView<'_>>,
            weight: Option<BufferView<'_>>,
            out: BufferView<'_>,
            resid_out: Option<BufferView<'_>>,
            cfg: RmsNormConfig,
        ) -> Result<(), MetalError> {
            self.rmsnorm_common(
                &self.pipelines.rmsnorm_f32,
                x,
                residual,
                weight,
                out,
                resid_out,
                cfg,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn rmsnorm_common(
            &mut self,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            x: BufferView<'_>,
            residual: Option<BufferView<'_>>,
            weight: Option<BufferView<'_>>,
            out: BufferView<'_>,
            resid_out: Option<BufferView<'_>>,
            cfg: RmsNormConfig,
        ) -> Result<(), MetalError> {
            if cfg.rows == 0 || cfg.d == 0 {
                return Err(MetalError::InvalidDimensions(format!(
                    "rmsnorm requires rows > 0 and d > 0 (got rows={}, d={})",
                    cfg.rows, cfg.d
                )));
            }
            let has_res = cfg.has_residual && residual.is_some();
            let has_w = cfg.has_weight && weight.is_some();
            let write_res = has_res && cfg.write_residual && resid_out.is_some();
            let flags = u32::from(has_res)
                | (u32::from(has_w) << 1)
                | (u32::from(write_res) << 2)
                | (u32::from(cfg.apply_silu) << 3);
            let params = RmsNormParamsRaw {
                rows: cfg.rows,
                d: cfg.d,
                eps: cfg.eps,
                flags,
            };

            self.encoder.setComputePipelineState(pso);
            self.bind_buffer(x, 0);
            self.bind_buffer(residual.unwrap_or(x), 1);
            self.bind_buffer(weight.unwrap_or(x), 2);
            self.bind_buffer(out, 3);
            self.bind_buffer(resid_out.unwrap_or(out), 4);
            self.bind_bytes(&params, 5);

            let tg_threads = 128usize;
            let grid = MTLSize {
                width: cfg.rows as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: tg_threads,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode tiled `simdgroup_half8x8` -> `simdgroup_float8x8` GEMM:
        /// `C [M, N] = [relu^2](A [M, K] @ B [N, K]^T [+ bias [N]] [+ residual [M, N]])`.
        ///
        /// Automatically selects:
        /// - `gemm_f16_skinny` for narrow `N <= 16 && K % 4 == 0` (e.g. Qwen per-head gates),
        /// - `gemm_f16_simdgroup_64x64_fast` (direct-L1 zero-barrier) for aligned `M >= 64, N >= 64, M%8==0, N%8==0, K%32==0`,
        /// - `gemm_f16_simdgroup_64x64` for large unaligned shapes,
        /// - `gemm_f16_simdgroup_32x32` for small-M or narrow shapes.
        pub fn gemm_f16(
            &mut self,
            a: BufferView<'_>,
            b: BufferView<'_>,
            bias: Option<BufferView<'_>>,
            residual: Option<BufferView<'_>>,
            c: BufferView<'_>,
            cfg: GemmConfig,
        ) -> Result<(), MetalError> {
            if cfg.m == 0 || cfg.n == 0 || cfg.k == 0 {
                return Err(MetalError::InvalidDimensions(format!(
                    "gemm requires non-zero dims (got M={}, N={}, K={})",
                    cfg.m, cfg.n, cfg.k
                )));
            }
            if cfg.n <= 16 && cfg.k.is_multiple_of(4) {
                let has_bias = cfg.has_bias && bias.is_some();
                let has_res = cfg.has_residual && residual.is_some();
                let flags = u32::from(has_bias)
                    | (u32::from(has_res) << 1)
                    | (u32::from(cfg.apply_relu_sq) << 2);
                let params = GemmParamsRaw {
                    m: cfg.m,
                    n: cfg.n,
                    k: cfg.k,
                    flags,
                };
                self.encoder
                    .setComputePipelineState(&self.pipelines.gemm_f16_skinny);
                self.bind_buffer(a, 0);
                self.bind_buffer(b, 1);
                self.bind_buffer(bias.unwrap_or(a), 2);
                self.bind_buffer(residual.unwrap_or(c), 3);
                self.bind_buffer(c, 4);
                self.bind_bytes(&params, 5);
                let grid = MTLSize {
                    width: cfg.n as usize,
                    height: (cfg.m as usize).div_ceil(4),
                    depth: 1,
                };
                let tpg = MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                };
                self.maybe_serial_barrier();
                self.encoder
                    .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
                self.dispatches += 1;
                return Ok(());
            }
            if cfg.m >= 32
                && cfg.n >= 32
                && cfg.m.is_multiple_of(8)
                && cfg.n.is_multiple_of(8)
                && cfg.k.is_multiple_of(16)
            {
                let has_bias = cfg.has_bias && bias.is_some();
                let has_res = cfg.has_residual && residual.is_some();
                let flags = u32::from(has_bias)
                    | (u32::from(has_res) << 1)
                    | (u32::from(cfg.apply_relu_sq) << 2);
                let params = GemmParamsRaw {
                    m: cfg.m,
                    n: cfg.n,
                    k: cfg.k,
                    flags,
                };
                self.encoder
                    .setComputePipelineState(&self.pipelines.gemm_f16_64x64_fast);
                self.bind_buffer(a, 0);
                self.bind_buffer(b, 1);
                self.bind_buffer(bias.unwrap_or(a), 2);
                self.bind_buffer(residual.unwrap_or(c), 3);
                self.bind_buffer(c, 4);
                self.bind_bytes(&params, 5);
                let grid = MTLSize {
                    width: (cfg.n as usize).div_ceil(64),
                    height: (cfg.m as usize).div_ceil(64),
                    depth: 1,
                };
                let tpg = MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                };
                self.maybe_serial_barrier();
                self.encoder
                    .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
                self.dispatches += 1;
                return Ok(());
            }
            let use_64 = cfg.m >= 64 && cfg.n >= 64;
            self.gemm_f16_tiled(a, b, bias, residual, c, cfg, use_64)
        }

        /// Explicitly choose `64x64x32` (`use_64 = true`) or `32x32x32` (`use_64 = false`) GEMM tile.
        #[allow(clippy::too_many_arguments)]
        pub fn gemm_f16_tiled(
            &mut self,
            a: BufferView<'_>,
            b: BufferView<'_>,
            bias: Option<BufferView<'_>>,
            residual: Option<BufferView<'_>>,
            c: BufferView<'_>,
            cfg: GemmConfig,
            use_64: bool,
        ) -> Result<(), MetalError> {
            if cfg.m == 0 || cfg.n == 0 || cfg.k == 0 {
                return Err(MetalError::InvalidDimensions(format!(
                    "gemm requires non-zero dims (got M={}, N={}, K={})",
                    cfg.m, cfg.n, cfg.k
                )));
            }
            let has_bias = cfg.has_bias && bias.is_some();
            let has_res = cfg.has_residual && residual.is_some();
            let flags = u32::from(has_bias)
                | (u32::from(has_res) << 1)
                | (u32::from(cfg.apply_relu_sq) << 2);
            let params = GemmParamsRaw {
                m: cfg.m,
                n: cfg.n,
                k: cfg.k,
                flags,
            };

            let (pso, tile) = if use_64 {
                (&self.pipelines.gemm_f16_64x64, 64usize)
            } else {
                (&self.pipelines.gemm_f16_32x32, 32usize)
            };

            self.encoder.setComputePipelineState(pso);
            self.bind_buffer(a, 0);
            self.bind_buffer(b, 1);
            self.bind_buffer(bias.unwrap_or(a), 2);
            self.bind_buffer(residual.unwrap_or(c), 3);
            self.bind_buffer(c, 4);
            self.bind_bytes(&params, 5);

            let grid = MTLSize {
                width: (cfg.n as usize).div_ceil(tile),
                height: (cfg.m as usize).div_ceil(tile),
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode fused `relu_sq_gate_f16`: input `[rows, 2 * d_ff]` (`[u | v]`) -> `relu(u)^2 * v`.
        pub fn relu_sq_gate_f16(
            &mut self,
            input: BufferView<'_>,
            out: BufferView<'_>,
            rows: u32,
            d_ff: u32,
        ) -> Result<(), MetalError> {
            self.ffn_gate_common(&self.pipelines.relu_sq_gate_f16, input, out, rows, d_ff)
        }

        /// Encode fused `swiglu_f16`: input `[rows, 2 * d_ff]` (`[u | v]`) -> `silu(u) * v`.
        pub fn swiglu_f16(
            &mut self,
            input: BufferView<'_>,
            out: BufferView<'_>,
            rows: u32,
            d_ff: u32,
        ) -> Result<(), MetalError> {
            self.ffn_gate_common(&self.pipelines.swiglu_f16, input, out, rows, d_ff)
        }

        fn ffn_gate_common(
            &mut self,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            input: BufferView<'_>,
            out: BufferView<'_>,
            rows: u32,
            d_ff: u32,
        ) -> Result<(), MetalError> {
            if rows == 0 || d_ff == 0 {
                return Err(MetalError::InvalidDimensions(format!(
                    "ffn gate requires rows > 0 and d_ff > 0 (got rows={rows}, d_ff={d_ff})"
                )));
            }
            let params = FfnGateParamsRaw { rows, d_ff };
            self.encoder.setComputePipelineState(pso);
            self.bind_buffer(input, 0);
            self.bind_buffer(out, 1);
            self.bind_bytes(&params, 2);

            let grid = MTLSize {
                width: d_ff as usize,
                height: rows as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: (d_ff as usize).min(64),
                height: (rows as usize).min(4),
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreads_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode ungated `relu_sq_f16`: `out[i] = max(0, input[i])^2` over `n_elems` elements.
        pub fn relu_sq_f16(
            &mut self,
            input: BufferView<'_>,
            out: BufferView<'_>,
            n_elems: u32,
        ) -> Result<(), MetalError> {
            if n_elems == 0 {
                return Err(MetalError::InvalidDimensions(
                    "relu_sq_f16 requires n_elems > 0".into(),
                ));
            }
            if n_elems.is_multiple_of(4) {
                let n_vec4 = n_elems / 4;
                self.encoder
                    .setComputePipelineState(&self.pipelines.relu_sq_f16_vec4);
                self.bind_buffer(input, 0);
                self.bind_buffer(out, 1);
                self.bind_bytes(&n_vec4, 2);
                let grid = MTLSize {
                    width: n_vec4 as usize,
                    height: 1,
                    depth: 1,
                };
                let tpg = MTLSize {
                    width: (n_vec4 as usize).min(256),
                    height: 1,
                    depth: 1,
                };
                self.maybe_serial_barrier();
                self.encoder
                    .dispatchThreads_threadsPerThreadgroup(grid, tpg);
                self.dispatches += 1;
                return Ok(());
            }
            self.encoder
                .setComputePipelineState(&self.pipelines.relu_sq_f16);
            self.bind_buffer(input, 0);
            self.bind_buffer(out, 1);
            self.bind_bytes(&n_elems, 2);

            let grid = MTLSize {
                width: n_elems as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: (n_elems as usize).min(256),
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreads_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode fused single-pass online-softmax `sdpa_qknorm_f16`.
        #[allow(clippy::too_many_arguments)]
        pub fn sdpa_qknorm_f16(
            &mut self,
            q: BufferView<'_>,
            k: BufferView<'_>,
            v: BufferView<'_>,
            mask: Option<BufferView<'_>>,
            qwen_gate: Option<BufferView<'_>>,
            out: BufferView<'_>,
            cfg: SdpaConfig,
        ) -> Result<(), MetalError> {
            if cfg.batch == 0
                || cfg.seq_q == 0
                || cfg.seq_k == 0
                || cfg.n_heads == 0
                || cfg.d_head == 0
                || cfg.d_head > 64
            {
                return Err(MetalError::InvalidDimensions(format!(
                    "sdpa_qknorm_f16 invalid dims: B={}, Sq={}, Sk={}, H={}, Dh={} (requires 1 <= Dh <= 64)",
                    cfg.batch, cfg.seq_q, cfg.seq_k, cfg.n_heads, cfg.d_head
                )));
            }
            let mask_flag = match (cfg.mask_mode, mask.is_some()) {
                (SdpaMaskMode::Mask1D, true) => 2u32,
                (SdpaMaskMode::Mask2D, true) => 4u32,
                _ => 0u32,
            };
            let gate_flag = if cfg.apply_qwen_gate && qwen_gate.is_some() {
                8u32
            } else {
                0u32
            };
            let flags = u32::from(cfg.apply_qk_norm) | mask_flag | gate_flag;
            let params = SdpaParamsRaw {
                batch: cfg.batch,
                seq_q: cfg.seq_q,
                seq_k: cfg.seq_k,
                n_heads: cfg.n_heads,
                d_head: cfg.d_head,
                q_row_stride: cfg.q_row_stride,
                k_row_stride: cfg.k_row_stride,
                v_row_stride: cfg.v_row_stride,
                o_row_stride: cfg.o_row_stride,
                scale: cfg.scale,
                eps: cfg.eps,
                flags,
            };

            if cfg.d_head == 64 {
                self.encoder
                    .setComputePipelineState(&self.pipelines.sdpa_qknorm_f16_mma);
                self.bind_buffer(q, 0);
                self.bind_buffer(k, 1);
                self.bind_buffer(v, 2);
                self.bind_buffer(mask.unwrap_or(q), 3);
                self.bind_buffer(qwen_gate.unwrap_or(q), 4);
                self.bind_buffer(out, 5);
                self.bind_bytes(&params, 6);

                let grid = MTLSize {
                    width: (cfg.seq_q as usize).div_ceil(32),
                    height: cfg.n_heads as usize,
                    depth: cfg.batch as usize,
                };
                let tpg = MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                };
                self.maybe_serial_barrier();
                self.encoder
                    .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
                self.dispatches += 1;
                return Ok(());
            }

            self.encoder
                .setComputePipelineState(&self.pipelines.sdpa_qknorm_f16);
            self.bind_buffer(q, 0);
            self.bind_buffer(k, 1);
            self.bind_buffer(v, 2);
            self.bind_buffer(mask.unwrap_or(q), 3);
            self.bind_buffer(qwen_gate.unwrap_or(q), 4);
            self.bind_buffer(out, 5);
            self.bind_bytes(&params, 6);

            let grid = MTLSize {
                width: (cfg.seq_q as usize).div_ceil(4),
                height: cfg.n_heads as usize,
                depth: cfg.batch as usize,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode fused 5-bank hand-card pointer scoring `pointer_5bank_f16` (`[B, 10, 5]`).
        pub fn pointer_5bank_f16(
            &mut self,
            q_card: BufferView<'_>,
            k_banks: BufferView<'_>,
            hand_bank_oh: BufferView<'_>,
            play_notarget: Option<BufferView<'_>>,
            out: BufferView<'_>,
            cfg: Pointer5BankConfig,
        ) -> Result<(), MetalError> {
            if cfg.batch == 0 || cfg.n_cards == 0 || cfg.ptr_dim == 0 || cfg.ptr_dim > 32 {
                return Err(MetalError::InvalidDimensions(format!(
                    "pointer_5bank_f16 invalid dims: B={}, cards={}, ptr_dim={} (requires 1 <= ptr_dim <= 32)",
                    cfg.batch, cfg.n_cards, cfg.ptr_dim
                )));
            }
            let has_notarget = cfg.has_notarget && play_notarget.is_some();
            let flags = u32::from(has_notarget) | (u32::from(cfg.zero_char_slot3) << 1);
            let params = Pointer5BankParamsRaw {
                batch: cfg.batch,
                n_cards: cfg.n_cards,
                ptr_dim: cfg.ptr_dim,
                ptr_scale: cfg.ptr_scale,
                flags,
            };

            self.encoder
                .setComputePipelineState(&self.pipelines.pointer_5bank_f16);
            self.bind_buffer(q_card, 0);
            self.bind_buffer(k_banks, 1);
            self.bind_buffer(hand_bank_oh, 2);
            self.bind_buffer(play_notarget.unwrap_or(q_card), 3);
            self.bind_buffer(out, 4);
            self.bind_bytes(&params, 5);

            let grid = MTLSize {
                width: (cfg.batch as usize) * (cfg.n_cards as usize),
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `pack_tokens_f16`: packs `[B, 96, t_in_stride]` token inputs + `core_live` + `ctx_bias` + `hand_bank_oh`.
        #[allow(clippy::too_many_arguments)]
        pub fn pack_tokens_f16(
            &mut self,
            actor_obs: BufferView<'_>,
            token_ids: BufferView<'_>,
            dense_to_vocab: BufferView<'_>,
            id_emb: BufferView<'_>,
            static_sem: BufferView<'_>,
            t_in: BufferView<'_>,
            core_live: BufferView<'_>,
            ctx_bias: BufferView<'_>,
            hand_bank_oh: BufferView<'_>,
            batch: u32,
            dense_vocab_size: u32,
            vocab_size: u32,
            t_in_stride: u32,
        ) -> Result<(), MetalError> {
            let params = PackTokensParamsRaw {
                batch,
                dense_vocab_size,
                vocab_size,
                t_in_stride,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.pack_tokens_f16);
            self.bind_buffer(actor_obs, 0);
            self.bind_buffer(token_ids, 1);
            self.bind_buffer(dense_to_vocab, 2);
            self.bind_buffer(id_emb, 3);
            self.bind_buffer(static_sem, 4);
            self.bind_buffer(t_in, 5);
            self.bind_buffer(core_live, 6);
            self.bind_buffer(ctx_bias, 7);
            self.bind_buffer(hand_bank_oh, 8);
            self.bind_bytes(&params, 9);
            let grid = MTLSize {
                width: 96,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `pack_global_and_equip_f16`: packs `g_feat [B, 144]` + `char_eq_in [B*6, 96]`.
        #[allow(clippy::too_many_arguments)]
        pub fn pack_global_and_equip_f16(
            &mut self,
            actor_obs: BufferView<'_>,
            char_equip_ids: BufferView<'_>,
            dense_to_vocab: BufferView<'_>,
            id_emb: BufferView<'_>,
            equip_slot_emb: BufferView<'_>,
            static_sem: BufferView<'_>,
            g_feat: BufferView<'_>,
            char_eq_in: BufferView<'_>,
            batch: u32,
            dense_vocab_size: u32,
            vocab_size: u32,
        ) -> Result<(), MetalError> {
            let params = PackGlobalEquipParamsRaw {
                batch,
                dense_vocab_size,
                vocab_size,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.pack_global_and_equip_f16);
            self.bind_buffer(actor_obs, 0);
            self.bind_buffer(char_equip_ids, 1);
            self.bind_buffer(dense_to_vocab, 2);
            self.bind_buffer(id_emb, 3);
            self.bind_buffer(equip_slot_emb, 4);
            self.bind_buffer(static_sem, 5);
            self.bind_buffer(g_feat, 6);
            self.bind_buffer(char_eq_in, 7);
            self.bind_bytes(&params, 8);
            let grid = MTLSize {
                width: 7,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `pack_global_and_equip_mean_f16`: packs `g_feat [B, 144]` + masked-mean `char_eq_in [B*6, 96]`.
        #[allow(clippy::too_many_arguments)]
        pub fn pack_global_and_equip_mean_f16(
            &mut self,
            actor_obs: BufferView<'_>,
            char_equip_ids: BufferView<'_>,
            dense_to_vocab: BufferView<'_>,
            id_emb: BufferView<'_>,
            equip_slot_emb: BufferView<'_>,
            static_sem: BufferView<'_>,
            g_feat: BufferView<'_>,
            char_eq_in: BufferView<'_>,
            batch: u32,
            dense_vocab_size: u32,
            vocab_size: u32,
        ) -> Result<(), MetalError> {
            let params = PackGlobalEquipParamsRaw {
                batch,
                dense_vocab_size,
                vocab_size,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.pack_global_and_equip_mean_f16);
            self.bind_buffer(actor_obs, 0);
            self.bind_buffer(char_equip_ids, 1);
            self.bind_buffer(dense_to_vocab, 2);
            self.bind_buffer(id_emb, 3);
            self.bind_buffer(equip_slot_emb, 4);
            self.bind_buffer(static_sem, 5);
            self.bind_buffer(g_feat, 6);
            self.bind_buffer(char_eq_in, 7);
            self.bind_bytes(&params, 8);
            let grid = MTLSize {
                width: 7,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `pack_simple_deck_mean_f16`: packs masked-mean starting deck `[B, 96]` for Arm B.
        #[allow(clippy::too_many_arguments)]
        pub fn pack_simple_deck_mean_f16(
            &mut self,
            my_deck_ids: BufferView<'_>,
            dense_to_vocab: BufferView<'_>,
            id_emb: BufferView<'_>,
            gts_sem: BufferView<'_>,
            deck_mean_out: BufferView<'_>,
            batch: u32,
            dense_vocab_size: u32,
            vocab_size: u32,
        ) -> Result<(), MetalError> {
            let params = PackR0DeckParamsRaw {
                batch,
                dense_vocab_size,
                vocab_size,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.pack_simple_deck_mean_f16);
            self.bind_buffer(my_deck_ids, 0);
            self.bind_buffer(dense_to_vocab, 1);
            self.bind_buffer(id_emb, 2);
            self.bind_buffer(gts_sem, 3);
            self.bind_buffer(deck_mean_out, 4);
            self.bind_bytes(&params, 5);
            let grid = MTLSize {
                width: batch as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 96,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `split_fuse_core_ctx_f16`: splits & fuses `e_tok_raw` into `core`, `ctx_tok`, `ptr_ctx_raw`.
        #[allow(clippy::too_many_arguments)]
        pub fn split_fuse_core_ctx_f16(
            &mut self,
            e_tok_raw: BufferView<'_>,
            char_eq_proj: BufferView<'_>,
            g_proj: BufferView<'_>,
            core_pos_emb: BufferView<'_>,
            ctx_pos_emb: BufferView<'_>,
            core_out: BufferView<'_>,
            ctx_out: BufferView<'_>,
            ptr_ctx_raw: BufferView<'_>,
            batch: u32,
            d: u32,
        ) -> Result<(), MetalError> {
            let params = SplitFuseParamsRaw { batch, d };
            self.encoder
                .setComputePipelineState(&self.pipelines.split_fuse_core_ctx_f16);
            self.bind_buffer(e_tok_raw, 0);
            self.bind_buffer(char_eq_proj, 1);
            self.bind_buffer(g_proj, 2);
            self.bind_buffer(core_pos_emb, 3);
            self.bind_buffer(ctx_pos_emb, 4);
            self.bind_buffer(core_out, 5);
            self.bind_buffer(ctx_out, 6);
            self.bind_buffer(ptr_ctx_raw, 7);
            self.bind_bytes(&params, 8);
            let grid = MTLSize {
                width: 96,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `pool_ctx_cat_f16`: pools `[cls_tok, masked_live_core_mean, g_proj]` -> `[B, 3*D]`.
        pub fn pool_ctx_cat_f16(
            &mut self,
            core: BufferView<'_>,
            core_live: BufferView<'_>,
            g_proj: BufferView<'_>,
            ctx_in: BufferView<'_>,
            batch: u32,
            d: u32,
        ) -> Result<(), MetalError> {
            let params = PoolCtxParamsRaw { batch, d };
            self.encoder
                .setComputePipelineState(&self.pipelines.pool_ctx_cat_f16);
            self.bind_buffer(core, 0);
            self.bind_buffer(core_live, 1);
            self.bind_buffer(g_proj, 2);
            self.bind_buffer(ctx_in, 3);
            self.bind_bytes(&params, 4);
            let grid = MTLSize {
                width: batch as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `policy_ptr_proj32_f16`: projects all 32-dim card/target/select pointer vectors in 1 dispatch.
        #[allow(clippy::too_many_arguments)]
        pub fn policy_ptr_proj32_f16(
            &mut self,
            core: BufferView<'_>,
            ptr_ctx: BufferView<'_>,
            ctx_h3: BufferView<'_>,
            ptr32_w: BufferView<'_>,
            q_card: BufferView<'_>,
            k_banks: BufferView<'_>,
            sel_q: BufferView<'_>,
            sel_k: BufferView<'_>,
            batch: u32,
            d: u32,
        ) -> Result<(), MetalError> {
            let params = PolicyPtrProjParamsRaw { batch, d };
            self.encoder
                .setComputePipelineState(&self.pipelines.policy_ptr_proj32_f16);
            self.bind_buffer(core, 0);
            self.bind_buffer(ptr_ctx, 1);
            self.bind_buffer(ctx_h3, 2);
            self.bind_buffer(ptr32_w, 3);
            self.bind_buffer(q_card, 4);
            self.bind_buffer(k_banks, 5);
            self.bind_buffer(sel_q, 6);
            self.bind_buffer(sel_k, 7);
            self.bind_bytes(&params, 8);
            let grid = MTLSize {
                width: 34 * 8,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `policy_assemble_log_softmax_f32`: scalar heads + mulligan + select + 122-action FP32 log_softmax.
        #[allow(clippy::too_many_arguments)]
        pub fn policy_assemble_log_softmax_f32(
            &mut self,
            core: BufferView<'_>,
            ctx_h3: BufferView<'_>,
            scalar_w: BufferView<'_>,
            head_meta_bias: BufferView<'_>,
            play_5bank: BufferView<'_>,
            sel_q: BufferView<'_>,
            sel_k: BufferView<'_>,
            action_mask: BufferView<'_>,
            out_log_probs: BufferView<'_>,
            batch: u32,
            d: u32,
            ptr_scale: f32,
        ) -> Result<(), MetalError> {
            let params = PolicyAssembleParamsRaw {
                batch,
                d,
                ptr_scale,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.policy_assemble_log_softmax_f32);
            self.bind_buffer(core, 0);
            self.bind_buffer(ctx_h3, 1);
            self.bind_buffer(scalar_w, 2);
            self.bind_buffer(head_meta_bias, 3);
            self.bind_buffer(play_5bank, 4);
            self.bind_buffer(sel_q, 5);
            self.bind_buffer(sel_k, 6);
            self.bind_buffer(action_mask, 7);
            self.bind_buffer(out_log_probs, 8);
            self.bind_bytes(&params, 9);
            let grid = MTLSize {
                width: batch as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `linear_f16_to_f32_head`: FP32 linear head with optional bias and `2*sigmoid(x)-1`.
        #[allow(clippy::too_many_arguments)]
        pub fn linear_f16_to_f32_head(
            &mut self,
            a: BufferView<'_>,
            b: BufferView<'_>,
            bias: Option<BufferView<'_>>,
            out: BufferView<'_>,
            m: u32,
            n: u32,
            k: u32,
            apply_2sigmoid_minus_1: bool,
        ) -> Result<(), MetalError> {
            let flags = u32::from(bias.is_some()) | (u32::from(apply_2sigmoid_minus_1) << 1);
            let params = LinearHeadF32ParamsRaw { m, n, k, flags };
            self.encoder
                .setComputePipelineState(&self.pipelines.linear_f16_to_f32_head);
            self.bind_buffer(a, 0);
            self.bind_buffer(b, 1);
            self.bind_buffer(bias.unwrap_or(a), 2);
            self.bind_buffer(out, 3);
            self.bind_bytes(&params, 4);
            let grid = MTLSize {
                width: n as usize,
                height: (m as usize).div_ceil(4),
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `concat_ctx_priv_f16`: concatenates `ctx [B, D]` (f16) and `priv_f32 [B, priv_dim]` (f32 -> f16).
        pub fn concat_ctx_priv_f16(
            &mut self,
            ctx: BufferView<'_>,
            priv_f32: BufferView<'_>,
            out: BufferView<'_>,
            batch: u32,
            d: u32,
            priv_dim: u32,
        ) -> Result<(), MetalError> {
            let params = ConcatCtxPrivParamsRaw { batch, d, priv_dim };
            self.encoder
                .setComputePipelineState(&self.pipelines.concat_ctx_priv_f16);
            self.bind_buffer(ctx, 0);
            self.bind_buffer(priv_f32, 1);
            self.bind_buffer(out, 2);
            self.bind_bytes(&params, 3);
            let grid = MTLSize {
                width: batch as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `pack_global_and_equip_v7_f16`: packs `g_feat [B, 144]` + un-summed `eq_in [B*24, 96]` + `eq_present [B*24]`.
        #[allow(clippy::too_many_arguments)]
        pub fn pack_global_and_equip_v7_f16(
            &mut self,
            actor_obs: BufferView<'_>,
            char_equip_ids: BufferView<'_>,
            dense_to_vocab: BufferView<'_>,
            id_emb: BufferView<'_>,
            equip_slot_emb: BufferView<'_>,
            static_sem: BufferView<'_>,
            g_feat: BufferView<'_>,
            eq_in: BufferView<'_>,
            eq_present: BufferView<'_>,
            batch: u32,
            dense_vocab_size: u32,
            vocab_size: u32,
        ) -> Result<(), MetalError> {
            let params = PackGlobalEquipParamsRaw {
                batch,
                dense_vocab_size,
                vocab_size,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.pack_global_and_equip_v7_f16);
            self.bind_buffer(actor_obs, 0);
            self.bind_buffer(char_equip_ids, 1);
            self.bind_buffer(dense_to_vocab, 2);
            self.bind_buffer(id_emb, 3);
            self.bind_buffer(equip_slot_emb, 4);
            self.bind_buffer(static_sem, 5);
            self.bind_buffer(g_feat, 6);
            self.bind_buffer(eq_in, 7);
            self.bind_buffer(eq_present, 8);
            self.bind_bytes(&params, 9);
            let grid = MTLSize {
                width: 25,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `gather_chars_f16`: extracts `e_tok_raw[:, 0..6, :] -> h_chars [B*6, D]`.
        pub fn gather_chars_f16(
            &mut self,
            e_tok_raw: BufferView<'_>,
            h_chars: BufferView<'_>,
            batch: u32,
            d: u32,
        ) -> Result<(), MetalError> {
            let params = GatherCharsParamsRaw { batch, d };
            self.encoder
                .setComputePipelineState(&self.pipelines.gather_chars_f16);
            self.bind_buffer(e_tok_raw, 0);
            self.bind_buffer(h_chars, 1);
            self.bind_bytes(&params, 2);
            let grid = MTLSize {
                width: 6,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `sheaf_equip_reduce_f16`: signed cellular-sheaf restriction reduction over 4 equip slots.
        pub fn sheaf_equip_reduce_f16(
            &mut self,
            r_h: BufferView<'_>,
            ev: BufferView<'_>,
            eq_present: BufferView<'_>,
            char_eq_proj: BufferView<'_>,
            batch: u32,
            d: u32,
        ) -> Result<(), MetalError> {
            let params = SheafEquipReduceParamsRaw { batch, d };
            self.encoder
                .setComputePipelineState(&self.pipelines.sheaf_equip_reduce_f16);
            self.bind_buffer(r_h, 0);
            self.bind_buffer(ev, 1);
            self.bind_buffer(eq_present, 2);
            self.bind_buffer(char_eq_proj, 3);
            self.bind_bytes(&params, 4);
            let grid = MTLSize {
                width: 6,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `pack_r0_chars_f16`: packs static `[id_emb(32), static_sem(64)]` for 6 chars.
        #[allow(clippy::too_many_arguments)]
        pub fn pack_r0_chars_f16(
            &mut self,
            token_ids: BufferView<'_>,
            dense_to_vocab: BufferView<'_>,
            id_emb: BufferView<'_>,
            static_sem: BufferView<'_>,
            r0_in: BufferView<'_>,
            batch: u32,
            dense_vocab_size: u32,
            vocab_size: u32,
            tok_row_stride: u32,
        ) -> Result<(), MetalError> {
            let params = PackR0CharsParamsRaw {
                batch,
                dense_vocab_size,
                vocab_size,
                tok_row_stride,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.pack_r0_chars_f16);
            self.bind_buffer(token_ids, 0);
            self.bind_buffer(dense_to_vocab, 1);
            self.bind_buffer(id_emb, 2);
            self.bind_buffer(static_sem, 3);
            self.bind_buffer(r0_in, 4);
            self.bind_bytes(&params, 5);
            let grid = MTLSize {
                width: 6,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `add_pos_emb_f16`: `out[b, t, :] = x[b, t, :] + pos_emb[t, :]`.
        pub fn add_pos_emb_f16(
            &mut self,
            x: BufferView<'_>,
            pos_emb: BufferView<'_>,
            out: BufferView<'_>,
            batch: u32,
            seq: u32,
            d: u32,
        ) -> Result<(), MetalError> {
            let params = AddPosEmbParamsRaw { batch, seq, d };
            self.encoder
                .setComputePipelineState(&self.pipelines.add_pos_emb_f16);
            self.bind_buffer(x, 0);
            self.bind_buffer(pos_emb, 1);
            self.bind_buffer(out, 2);
            self.bind_bytes(&params, 3);
            let grid = MTLSize {
                width: seq as usize,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `r0_pool_mean_f16`: pools `[mean(h_norm[0..3]), mean(h_norm[3..6])] -> [B, 2*d_m]`.
        pub fn r0_pool_mean_f16(
            &mut self,
            h_norm: BufferView<'_>,
            out: BufferView<'_>,
            batch: u32,
            d_m: u32,
        ) -> Result<(), MetalError> {
            let params = R0PoolMeanParamsRaw { batch, d_m };
            self.encoder
                .setComputePipelineState(&self.pipelines.r0_pool_mean_f16);
            self.bind_buffer(h_norm, 0);
            self.bind_buffer(out, 1);
            self.bind_bytes(&params, 2);
            let grid = MTLSize {
                width: batch as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `split_fuse_core_ctx_v7_f16`: fuses `char_eq`, `pos_emb`, `g_proj`, and optional `R0-HyperNet`
        /// `(z_char -> chars 0..6, z_matchup -> REGISTER_TOK_IDX 31 ONLY)`.
        #[allow(clippy::too_many_arguments)]
        pub fn split_fuse_core_ctx_v7_f16(
            &mut self,
            e_tok_raw: BufferView<'_>,
            char_eq_proj: BufferView<'_>,
            g_proj: BufferView<'_>,
            core_pos_emb: BufferView<'_>,
            ctx_pos_emb: BufferView<'_>,
            z_char: Option<BufferView<'_>>,
            z_matchup: Option<BufferView<'_>>,
            core_out: BufferView<'_>,
            ctx_out: BufferView<'_>,
            ptr_ctx_raw: BufferView<'_>,
            batch: u32,
            d: u32,
            r0_broadcast: bool,
        ) -> Result<(), MetalError> {
            let has_r0 = z_char.is_some() && z_matchup.is_some();
            let flags = u32::from(has_r0) | (u32::from(has_r0 && r0_broadcast) << 1);
            let params = SplitFuseV7ParamsRaw { batch, d, flags };
            self.encoder
                .setComputePipelineState(&self.pipelines.split_fuse_core_ctx_v7_f16);
            self.bind_buffer(e_tok_raw, 0);
            self.bind_buffer(char_eq_proj, 1);
            self.bind_buffer(g_proj, 2);
            self.bind_buffer(core_pos_emb, 3);
            self.bind_buffer(ctx_pos_emb, 4);
            self.bind_buffer(z_char.unwrap_or(char_eq_proj), 5);
            self.bind_buffer(z_matchup.unwrap_or(g_proj), 6);
            self.bind_buffer(core_out, 7);
            self.bind_buffer(ctx_out, 8);
            self.bind_buffer(ptr_ctx_raw, 9);
            self.bind_bytes(&params, 10);
            let grid = MTLSize {
                width: 96,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `bus_incidence_pass_f16`: fused 32×32 hypergraph incidence MMA pass over Core 32.
        #[allow(clippy::too_many_arguments)]
        pub fn bus_incidence_pass_f16(
            &mut self,
            actor_obs: BufferView<'_>,
            token_ids: BufferView<'_>,
            dense_to_vocab: BufferView<'_>,
            bus_prod: BufferView<'_>,
            bus_cons: BufferView<'_>,
            v_prod: BufferView<'_>,
            gate_logits: BufferView<'_>,
            bus_read: BufferView<'_>,
            batch: u32,
            d_bus: u32,
            dense_vocab_size: u32,
            vocab_size: u32,
        ) -> Result<(), MetalError> {
            let params = BusIncidenceParamsRaw {
                batch,
                d_bus,
                dense_vocab_size,
                vocab_size,
                inv_scale: (32.0f32).sqrt().recip(),
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.bus_incidence_pass_f16);
            self.bind_buffer(actor_obs, 0);
            self.bind_buffer(token_ids, 1);
            self.bind_buffer(dense_to_vocab, 2);
            self.bind_buffer(bus_prod, 3);
            self.bind_buffer(bus_cons, 4);
            self.bind_buffer(v_prod, 5);
            self.bind_buffer(gate_logits, 6);
            self.bind_buffer(bus_read, 7);
            self.bind_bytes(&params, 8);
            let grid = MTLSize {
                width: (d_bus as usize).div_ceil(32),
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `adt_compute_mods_f16`: fused GLOBAL_CLS RMSNorm + mode softmax + all-layer `1 + 0.5*tanh(...)`.
        #[allow(clippy::too_many_arguments)]
        pub fn adt_compute_mods_f16(
            &mut self,
            core: BufferView<'_>,
            router_w: BufferView<'_>,
            router_b: BufferView<'_>,
            mod_all_w: BufferView<'_>,
            ffn_mods: BufferView<'_>,
            batch: u32,
            d: u32,
            n_modes: u32,
            n_layers: u32,
        ) -> Result<(), MetalError> {
            if d > 1024 || n_modes == 0 || n_modes > 32 {
                return Err(MetalError::InvalidDimensions(format!(
                    "adt_compute_mods_f16 requires d <= 1024 and 1 <= n_modes <= 32 (got d={d}, n_modes={n_modes})"
                )));
            }
            let params = AdtComputeModsParamsRaw {
                batch,
                d,
                n_modes,
                n_layers,
                eps: 1e-5,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.adt_compute_mods_f16);
            self.bind_buffer(core, 0);
            self.bind_buffer(router_w, 1);
            self.bind_buffer(router_b, 2);
            self.bind_buffer(mod_all_w, 3);
            self.bind_buffer(ffn_mods, 4);
            self.bind_bytes(&params, 5);
            let grid = MTLSize {
                width: batch as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `adt_mod_residual_f16`: `out[b, t, :] = residual[b, t, :] + ff[b, t, :] * ffn_mods[layer_idx, b, :]`.
        #[allow(clippy::too_many_arguments)]
        pub fn adt_mod_residual_f16(
            &mut self,
            residual: BufferView<'_>,
            ff: BufferView<'_>,
            ffn_mods: BufferView<'_>,
            out: BufferView<'_>,
            batch: u32,
            seq: u32,
            d: u32,
            layer_idx: u32,
        ) -> Result<(), MetalError> {
            let params = AdtModResidualParamsRaw {
                batch,
                seq,
                d,
                layer_idx,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.adt_mod_residual_f16);
            self.bind_buffer(residual, 0);
            self.bind_buffer(ff, 1);
            self.bind_buffer(ffn_mods, 2);
            self.bind_buffer(out, 3);
            self.bind_bytes(&params, 4);
            let grid = MTLSize {
                width: seq as usize,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `pack_r0_deck_f16`: maps & packs 30 starting deck IDs + empty-deck NaN guard.
        #[allow(clippy::too_many_arguments)]
        pub fn pack_r0_deck_f16(
            &mut self,
            my_deck_ids: BufferView<'_>,
            dense_to_vocab: BufferView<'_>,
            id_emb: BufferView<'_>,
            gts_sem: BufferView<'_>,
            deck_in: BufferView<'_>,
            deck_present: BufferView<'_>,
            deck_bias: BufferView<'_>,
            has_deck: BufferView<'_>,
            deck_vocab: BufferView<'_>,
            batch: u32,
            dense_vocab_size: u32,
            vocab_size: u32,
        ) -> Result<(), MetalError> {
            let params = PackR0DeckParamsRaw {
                batch,
                dense_vocab_size,
                vocab_size,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.pack_r0_deck_f16);
            self.bind_buffer(my_deck_ids, 0);
            self.bind_buffer(dense_to_vocab, 1);
            self.bind_buffer(id_emb, 2);
            self.bind_buffer(gts_sem, 3);
            self.bind_buffer(deck_in, 4);
            self.bind_buffer(deck_present, 5);
            self.bind_buffer(deck_bias, 6);
            self.bind_buffer(has_deck, 7);
            self.bind_buffer(deck_vocab, 8);
            self.bind_bytes(&params, 9);
            let grid = MTLSize {
                width: batch as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `mul_row_mask_f16`: `out[r] = (x[r] [+ res[r]]) * mask[r]`.
        pub fn mul_row_mask_f16(
            &mut self,
            x: BufferView<'_>,
            residual: Option<BufferView<'_>>,
            mask: BufferView<'_>,
            out: BufferView<'_>,
            rows: u32,
            d: u32,
        ) -> Result<(), MetalError> {
            let flags = u32::from(residual.is_some());
            let params = MulRowMaskParamsRaw { rows, d, flags };
            self.encoder
                .setComputePipelineState(&self.pipelines.mul_row_mask_f16);
            self.bind_buffer(x, 0);
            self.bind_buffer(residual.unwrap_or(x), 1);
            self.bind_buffer(mask, 2);
            self.bind_buffer(out, 3);
            self.bind_bytes(&params, 4);
            let grid = MTLSize {
                width: rows as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `r0_deck_bus_pass_f16`: 1-hop 30x32 hypergraph incidence MMA pass.
        #[allow(clippy::too_many_arguments)]
        pub fn r0_deck_bus_pass_f16(
            &mut self,
            deck_vocab: BufferView<'_>,
            deck_present: BufferView<'_>,
            bus_prod: BufferView<'_>,
            bus_cons: BufferView<'_>,
            v_prod: BufferView<'_>,
            gate_logits: BufferView<'_>,
            bus_read: BufferView<'_>,
            batch: u32,
            d_bus: u32,
            vocab_size: u32,
        ) -> Result<(), MetalError> {
            let params = R0DeckBusParamsRaw {
                batch,
                d_bus,
                vocab_size,
                inv_scale: (30.0f32).sqrt().recip(),
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.r0_deck_bus_pass_f16);
            self.bind_buffer(deck_vocab, 0);
            self.bind_buffer(deck_present, 1);
            self.bind_buffer(bus_prod, 2);
            self.bind_buffer(bus_cons, 3);
            self.bind_buffer(v_prod, 4);
            self.bind_buffer(gate_logits, 5);
            self.bind_buffer(bus_read, 6);
            self.bind_bytes(&params, 7);
            let grid = MTLSize {
                width: (d_bus as usize).div_ceil(32),
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `r0_speed_fuse_f16`: `z_speed = silu(linear([z_matchup, z_deck]))`.
        pub fn r0_speed_fuse_f16(
            &mut self,
            z_matchup: BufferView<'_>,
            z_deck: BufferView<'_>,
            speed_w: BufferView<'_>,
            speed_b: BufferView<'_>,
            z_speed: BufferView<'_>,
            batch: u32,
            d: u32,
        ) -> Result<(), MetalError> {
            let params = R0SpeedFuseParamsRaw { batch, d };
            self.encoder
                .setComputePipelineState(&self.pipelines.r0_speed_fuse_f16);
            self.bind_buffer(z_matchup, 0);
            self.bind_buffer(z_deck, 1);
            self.bind_buffer(speed_w, 2);
            self.bind_buffer(speed_b, 3);
            self.bind_buffer(z_speed, 4);
            self.bind_bytes(&params, 5);
            let grid = MTLSize {
                width: 16,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `split_fuse_core_ctx_v9_f16`: fuses `char_eq`, `pos_emb`, `g_proj`, and
        /// optional `R0-DeckCompiler` (`z_char -> 0..6, z_deck -> 30, z_matchup -> 31`).
        #[allow(clippy::too_many_arguments)]
        pub fn split_fuse_core_ctx_v9_f16(
            &mut self,
            e_tok_raw: BufferView<'_>,
            char_eq_proj: BufferView<'_>,
            g_proj: BufferView<'_>,
            core_pos_emb: BufferView<'_>,
            ctx_pos_emb: BufferView<'_>,
            z_char: Option<BufferView<'_>>,
            z_matchup: Option<BufferView<'_>>,
            z_deck: Option<BufferView<'_>>,
            core_out: BufferView<'_>,
            ctx_out: BufferView<'_>,
            ptr_ctx_raw: BufferView<'_>,
            batch: u32,
            d: u32,
            r0_broadcast: bool,
        ) -> Result<(), MetalError> {
            let has_r0 = z_char.is_some() && z_matchup.is_some() && z_deck.is_some();
            let has_simple_deck = !has_r0 && z_deck.is_some();
            let flags = u32::from(has_r0)
                | (u32::from(has_r0 && r0_broadcast) << 1)
                | (u32::from(has_simple_deck) << 2);
            let params = SplitFuseV7ParamsRaw { batch, d, flags };
            self.encoder
                .setComputePipelineState(&self.pipelines.split_fuse_core_ctx_v9_f16);
            self.bind_buffer(e_tok_raw, 0);
            self.bind_buffer(char_eq_proj, 1);
            self.bind_buffer(g_proj, 2);
            self.bind_buffer(core_pos_emb, 3);
            self.bind_buffer(ctx_pos_emb, 4);
            self.bind_buffer(z_char.unwrap_or(char_eq_proj), 5);
            self.bind_buffer(z_matchup.unwrap_or(g_proj), 6);
            self.bind_buffer(z_deck.unwrap_or(g_proj), 7);
            self.bind_buffer(core_out, 8);
            self.bind_buffer(ctx_out, 9);
            self.bind_buffer(ptr_ctx_raw, 10);
            self.bind_bytes(&params, 11);
            let grid = MTLSize {
                width: 96,
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `full_bus96_incidence_pass_f16`: `96 -> 32-ch -> Core 32` MMA incidence pass.
        #[allow(clippy::too_many_arguments)]
        pub fn full_bus96_incidence_pass_f16(
            &mut self,
            actor_obs: BufferView<'_>,
            token_ids: BufferView<'_>,
            dense_to_vocab: BufferView<'_>,
            bus_prod: BufferView<'_>,
            bus_cons: BufferView<'_>,
            v_prod_core: BufferView<'_>,
            v_prod_ctx: BufferView<'_>,
            prio_96: BufferView<'_>,
            gate_logits: BufferView<'_>,
            bus_read: BufferView<'_>,
            batch: u32,
            d_bus: u32,
            dense_vocab_size: u32,
            vocab_size: u32,
        ) -> Result<(), MetalError> {
            let params = BusIncidenceParamsRaw {
                batch,
                d_bus,
                dense_vocab_size,
                vocab_size,
                inv_scale: (96.0f32).sqrt().recip(),
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.full_bus96_incidence_pass_f16);
            self.bind_buffer(actor_obs, 0);
            self.bind_buffer(token_ids, 1);
            self.bind_buffer(dense_to_vocab, 2);
            self.bind_buffer(bus_prod, 3);
            self.bind_buffer(bus_cons, 4);
            self.bind_buffer(v_prod_core, 5);
            self.bind_buffer(v_prod_ctx, 6);
            self.bind_buffer(prio_96, 7);
            self.bind_buffer(gate_logits, 8);
            self.bind_buffer(bus_read, 9);
            self.bind_bytes(&params, 10);
            let grid = MTLSize {
                width: (d_bus as usize).div_ceil(32),
                height: batch as usize,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `adt_compute_mods_v9_f16`: `ADT([GLOBAL_CLS, z_speed])` all-layer FFN mods.
        #[allow(clippy::too_many_arguments)]
        pub fn adt_compute_mods_v9_f16(
            &mut self,
            core: BufferView<'_>,
            z_speed: Option<BufferView<'_>>,
            router_w: BufferView<'_>,
            router_b: BufferView<'_>,
            mod_fused_w: BufferView<'_>,
            ffn_mods: BufferView<'_>,
            batch: u32,
            d: u32,
            n_modes: u32,
            n_layers: u32,
            r0_broadcast: bool,
        ) -> Result<(), MetalError> {
            if d > 1024 || n_modes == 0 || n_modes > 32 {
                return Err(MetalError::InvalidDimensions(format!(
                    "adt_compute_mods_v9_f16 requires d <= 1024 and 1 <= n_modes <= 32 (got d={d}, n_modes={n_modes})"
                )));
            }
            let has_speed = z_speed.is_some();
            let flags = u32::from(has_speed) | (u32::from(has_speed && r0_broadcast) << 1);
            let params = AdtComputeModsV9ParamsRaw {
                batch,
                d,
                n_modes,
                n_layers,
                eps: 1e-5,
                flags,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.adt_compute_mods_v9_f16);
            self.bind_buffer(core, 0);
            self.bind_buffer(z_speed.unwrap_or(core), 1);
            self.bind_buffer(router_w, 2);
            self.bind_buffer(router_b, 3);
            self.bind_buffer(mod_fused_w, 4);
            self.bind_buffer(ffn_mods, 5);
            self.bind_bytes(&params, 6);
            let grid = MTLSize {
                width: batch as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }

        /// Encode `block_attnres_aggregate_f16`: Kimi Block-Delta AttnRes weighted aggregation.
        #[allow(clippy::too_many_arguments)]
        pub fn block_attnres_aggregate_f16(
            &mut self,
            bank: BufferView<'_>,
            query: BufferView<'_>,
            out: BufferView<'_>,
            rows: u32,
            d: u32,
            num_sources: u32,
            query_row: u32,
        ) -> Result<(), MetalError> {
            if num_sources == 0 || num_sources > 16 {
                return Err(MetalError::InvalidDimensions(format!(
                    "block_attnres_aggregate_f16 requires 1 <= num_sources <= 16 (got {num_sources})"
                )));
            }
            let params = BlockAttnResParamsRaw {
                rows,
                d,
                num_sources,
                query_row,
                eps: 1e-5,
            };
            self.encoder
                .setComputePipelineState(&self.pipelines.block_attnres_aggregate_f16);
            self.bind_buffer(bank, 0);
            self.bind_buffer(query, 1);
            self.bind_buffer(out, 2);
            self.bind_bytes(&params, 3);
            let grid = MTLSize {
                width: rows as usize,
                height: 1,
                depth: 1,
            };
            let tpg = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            self.maybe_serial_barrier();
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(grid, tpg);
            self.dispatches += 1;
            Ok(())
        }
    }
}

// ============================================================================
// Non-macOS CI Stub Implementation
// ============================================================================

#[cfg(not(target_os = "macos"))]
mod imp {
    use half::f16;

    use super::{
        ARENA_ALIGN_BYTES, ArenaSlice, BatchTiming, BufferView, DEFAULT_ARENA_BYTES, GemmConfig,
        Pointer5BankConfig, RmsNormConfig, SdpaConfig, align_up,
    };
    use crate::error::MetalError;

    /// Non-macOS stub for [`SharedBuffer`] so workspace compilation & CI stay cross-platform.
    pub struct SharedBuffer {
        data: Vec<u8>,
    }

    impl SharedBuffer {
        #[inline]
        pub fn len_bytes(&self) -> usize {
            self.data.len()
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.data.is_empty()
        }

        #[inline]
        pub fn view(&self) -> BufferView<'_> {
            BufferView {
                buffer: self,
                offset_bytes: 0,
                len_bytes: self.data.len(),
            }
        }

        #[inline]
        pub fn subview(
            &self,
            offset_bytes: usize,
            len_bytes: usize,
        ) -> Result<BufferView<'_>, MetalError> {
            let end = offset_bytes.checked_add(len_bytes).ok_or_else(|| {
                MetalError::InvalidDimensions("buffer subview offset overflow".into())
            })?;
            if end > self.data.len() {
                return Err(MetalError::InvalidDimensions(
                    "buffer subview out of bounds".into(),
                ));
            }
            Ok(BufferView {
                buffer: self,
                offset_bytes,
                len_bytes,
            })
        }

        #[inline]
        pub fn as_bytes(&self) -> &[u8] {
            &self.data
        }

        #[inline]
        pub fn as_bytes_mut(&mut self) -> &mut [u8] {
            &mut self.data
        }

        pub fn write_f16_at(
            &mut self,
            _offset_bytes: usize,
            _data: &[f16],
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn read_f16_at(
            &self,
            _offset_bytes: usize,
            _elems: usize,
        ) -> Result<Vec<f16>, MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn write_f32_at(
            &mut self,
            _offset_bytes: usize,
            _data: &[f32],
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn read_f32_at(
            &self,
            _offset_bytes: usize,
            _elems: usize,
        ) -> Result<Vec<f32>, MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn write_i32_at(
            &mut self,
            _offset_bytes: usize,
            _data: &[i32],
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }
    }

    /// Non-macOS stub for [`SharedArena`].
    pub struct SharedArena {
        buffer: SharedBuffer,
        cursor: usize,
    }

    impl SharedArena {
        pub fn new(buffer: SharedBuffer) -> Self {
            Self { buffer, cursor: 0 }
        }

        #[inline]
        pub fn capacity_bytes(&self) -> usize {
            self.buffer.len_bytes()
        }

        #[inline]
        pub fn used_bytes(&self) -> usize {
            self.cursor
        }

        #[inline]
        pub fn reset(&mut self) {
            self.cursor = 0;
        }

        pub fn alloc_bytes(&mut self, bytes: usize) -> Result<ArenaSlice, MetalError> {
            let aligned_len = align_up(bytes.max(1), ARENA_ALIGN_BYTES);
            let next = self
                .cursor
                .checked_add(aligned_len)
                .ok_or(MetalError::ArenaOverflow {
                    requested: usize::MAX,
                    capacity: self.buffer.len_bytes(),
                })?;
            if next > self.buffer.len_bytes() {
                return Err(MetalError::ArenaOverflow {
                    requested: next,
                    capacity: self.buffer.len_bytes(),
                });
            }
            let slice = ArenaSlice {
                offset_bytes: self.cursor,
                len_bytes: bytes,
            };
            self.cursor = next;
            Ok(slice)
        }

        pub fn alloc_f16(&mut self, elems: usize) -> Result<ArenaSlice, MetalError> {
            self.alloc_bytes(elems * std::mem::size_of::<f16>())
        }

        pub fn alloc_f32(&mut self, elems: usize) -> Result<ArenaSlice, MetalError> {
            self.alloc_bytes(elems * std::mem::size_of::<f32>())
        }

        pub fn alloc_i32(&mut self, elems: usize) -> Result<ArenaSlice, MetalError> {
            self.alloc_bytes(elems * std::mem::size_of::<i32>())
        }

        pub fn view(&self, slice: ArenaSlice) -> BufferView<'_> {
            BufferView {
                buffer: &self.buffer,
                offset_bytes: slice.offset_bytes,
                len_bytes: slice.len_bytes,
            }
        }

        pub fn subview(&self, slice: ArenaSlice, extra_offset_bytes: usize) -> BufferView<'_> {
            BufferView {
                buffer: &self.buffer,
                offset_bytes: slice.offset_bytes + extra_offset_bytes,
                len_bytes: slice.len_bytes.saturating_sub(extra_offset_bytes),
            }
        }

        pub fn buffer(&self) -> &SharedBuffer {
            &self.buffer
        }

        pub fn buffer_mut(&mut self) -> &mut SharedBuffer {
            &mut self.buffer
        }

        pub fn write_f16(&mut self, _slice: ArenaSlice, _data: &[f16]) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn read_f16(&self, _slice: ArenaSlice, _elems: usize) -> Result<Vec<f16>, MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn write_f32(&mut self, _slice: ArenaSlice, _data: &[f32]) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn read_f32(&self, _slice: ArenaSlice, _elems: usize) -> Result<Vec<f32>, MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn write_i32(&mut self, _slice: ArenaSlice, _data: &[i32]) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }
    }

    /// Non-macOS stub for [`MetalEngine`]: always returns [`MetalError::UnsupportedPlatform`].
    pub struct MetalEngine {
        arena: SharedArena,
    }

    impl MetalEngine {
        pub fn new() -> Result<Self, MetalError> {
            Self::with_arena_bytes(DEFAULT_ARENA_BYTES)
        }

        pub fn with_arena_bytes(_arena_bytes: usize) -> Result<Self, MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn device_name(&self) -> String {
            "unsupported".to_string()
        }

        pub fn arena(&self) -> &SharedArena {
            &self.arena
        }

        pub fn arena_mut(&mut self) -> &mut SharedArena {
            &mut self.arena
        }

        pub fn alloc_shared(&self, _bytes: usize) -> Result<SharedBuffer, MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn upload_bytes(&self, _data: &[u8]) -> Result<SharedBuffer, MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn upload_f16(&self, _data: &[f16]) -> Result<SharedBuffer, MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn upload_f32(&self, _data: &[f32]) -> Result<SharedBuffer, MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn upload_i32(&self, _data: &[i32]) -> Result<SharedBuffer, MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn encode_batch<F>(&self, _f: F) -> Result<(), MetalError>
        where
            F: FnOnce(&mut ComputeBatch<'_>) -> Result<(), MetalError>,
        {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn encode_batch_timed<F>(&self, _f: F) -> Result<BatchTiming, MetalError>
        where
            F: FnOnce(&mut ComputeBatch<'_>) -> Result<(), MetalError>,
        {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn encode_concurrent_batch<F>(&self, _f: F) -> Result<(), MetalError>
        where
            F: FnOnce(&mut ComputeBatch<'_>) -> Result<(), MetalError>,
        {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn encode_concurrent_batch_timed<F>(&self, _f: F) -> Result<BatchTiming, MetalError>
        where
            F: FnOnce(&mut ComputeBatch<'_>) -> Result<(), MetalError>,
        {
            Err(MetalError::UnsupportedPlatform)
        }
    }

    /// Non-macOS stub for [`ComputeBatch`].
    pub struct ComputeBatch<'a> {
        _marker: std::marker::PhantomData<&'a ()>,
    }

    impl<'a> ComputeBatch<'a> {
        pub fn dispatch_count(&self) -> usize {
            0
        }

        pub fn barrier(&mut self) {}

        pub fn rmsnorm_f16(
            &mut self,
            _x: BufferView<'_>,
            _residual: Option<BufferView<'_>>,
            _weight: Option<BufferView<'_>>,
            _out: BufferView<'_>,
            _resid_out: Option<BufferView<'_>>,
            _cfg: RmsNormConfig,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn rmsnorm_f32(
            &mut self,
            _x: BufferView<'_>,
            _residual: Option<BufferView<'_>>,
            _weight: Option<BufferView<'_>>,
            _out: BufferView<'_>,
            _resid_out: Option<BufferView<'_>>,
            _cfg: RmsNormConfig,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn gemm_f16(
            &mut self,
            _a: BufferView<'_>,
            _b: BufferView<'_>,
            _bias: Option<BufferView<'_>>,
            _residual: Option<BufferView<'_>>,
            _c: BufferView<'_>,
            _cfg: GemmConfig,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn gemm_f16_tiled(
            &mut self,
            _a: BufferView<'_>,
            _b: BufferView<'_>,
            _bias: Option<BufferView<'_>>,
            _residual: Option<BufferView<'_>>,
            _c: BufferView<'_>,
            _cfg: GemmConfig,
            _use_64: bool,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn relu_sq_gate_f16(
            &mut self,
            _input: BufferView<'_>,
            _out: BufferView<'_>,
            _rows: u32,
            _d_ff: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn swiglu_f16(
            &mut self,
            _input: BufferView<'_>,
            _out: BufferView<'_>,
            _rows: u32,
            _d_ff: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn relu_sq_f16(
            &mut self,
            _input: BufferView<'_>,
            _out: BufferView<'_>,
            _n_elems: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn sdpa_qknorm_f16(
            &mut self,
            _q: BufferView<'_>,
            _k: BufferView<'_>,
            _v: BufferView<'_>,
            _mask: Option<BufferView<'_>>,
            _qwen_gate: Option<BufferView<'_>>,
            _out: BufferView<'_>,
            _cfg: SdpaConfig,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn pointer_5bank_f16(
            &mut self,
            _q_card: BufferView<'_>,
            _k_banks: BufferView<'_>,
            _hand_bank_oh: BufferView<'_>,
            _play_notarget: Option<BufferView<'_>>,
            _out: BufferView<'_>,
            _cfg: Pointer5BankConfig,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn pack_tokens_f16(
            &mut self,
            _actor_obs: BufferView<'_>,
            _token_ids: BufferView<'_>,
            _dense_to_vocab: BufferView<'_>,
            _id_emb: BufferView<'_>,
            _static_sem: BufferView<'_>,
            _t_in: BufferView<'_>,
            _core_live: BufferView<'_>,
            _ctx_bias: BufferView<'_>,
            _hand_bank_oh: BufferView<'_>,
            _batch: u32,
            _dense_vocab_size: u32,
            _vocab_size: u32,
            _t_in_stride: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn pack_global_and_equip_f16(
            &mut self,
            _actor_obs: BufferView<'_>,
            _char_equip_ids: BufferView<'_>,
            _dense_to_vocab: BufferView<'_>,
            _id_emb: BufferView<'_>,
            _equip_slot_emb: BufferView<'_>,
            _static_sem: BufferView<'_>,
            _g_feat: BufferView<'_>,
            _char_eq_in: BufferView<'_>,
            _batch: u32,
            _dense_vocab_size: u32,
            _vocab_size: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn pack_global_and_equip_mean_f16(
            &mut self,
            _actor_obs: BufferView<'_>,
            _char_equip_ids: BufferView<'_>,
            _dense_to_vocab: BufferView<'_>,
            _id_emb: BufferView<'_>,
            _equip_slot_emb: BufferView<'_>,
            _static_sem: BufferView<'_>,
            _g_feat: BufferView<'_>,
            _char_eq_in: BufferView<'_>,
            _batch: u32,
            _dense_vocab_size: u32,
            _vocab_size: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn pack_simple_deck_mean_f16(
            &mut self,
            _my_deck_ids: BufferView<'_>,
            _dense_to_vocab: BufferView<'_>,
            _id_emb: BufferView<'_>,
            _gts_sem: BufferView<'_>,
            _deck_mean_out: BufferView<'_>,
            _batch: u32,
            _dense_vocab_size: u32,
            _vocab_size: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn split_fuse_core_ctx_f16(
            &mut self,
            _e_tok_raw: BufferView<'_>,
            _char_eq_proj: BufferView<'_>,
            _g_proj: BufferView<'_>,
            _core_pos_emb: BufferView<'_>,
            _ctx_pos_emb: BufferView<'_>,
            _core_out: BufferView<'_>,
            _ctx_out: BufferView<'_>,
            _ptr_ctx_raw: BufferView<'_>,
            _batch: u32,
            _d: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn pool_ctx_cat_f16(
            &mut self,
            _core: BufferView<'_>,
            _core_live: BufferView<'_>,
            _g_proj: BufferView<'_>,
            _ctx_in: BufferView<'_>,
            _batch: u32,
            _d: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn policy_ptr_proj32_f16(
            &mut self,
            _core: BufferView<'_>,
            _ptr_ctx: BufferView<'_>,
            _ctx_h3: BufferView<'_>,
            _ptr32_w: BufferView<'_>,
            _q_card: BufferView<'_>,
            _k_banks: BufferView<'_>,
            _sel_q: BufferView<'_>,
            _sel_k: BufferView<'_>,
            _batch: u32,
            _d: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn policy_assemble_log_softmax_f32(
            &mut self,
            _core: BufferView<'_>,
            _ctx_h3: BufferView<'_>,
            _scalar_w: BufferView<'_>,
            _head_meta_bias: BufferView<'_>,
            _play_5bank: BufferView<'_>,
            _sel_q: BufferView<'_>,
            _sel_k: BufferView<'_>,
            _action_mask: BufferView<'_>,
            _out_log_probs: BufferView<'_>,
            _batch: u32,
            _d: u32,
            _ptr_scale: f32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn linear_f16_to_f32_head(
            &mut self,
            _a: BufferView<'_>,
            _b: BufferView<'_>,
            _bias: Option<BufferView<'_>>,
            _out: BufferView<'_>,
            _m: u32,
            _n: u32,
            _k: u32,
            _apply_2sigmoid_minus_1: bool,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn concat_ctx_priv_f16(
            &mut self,
            _ctx: BufferView<'_>,
            _priv_f32: BufferView<'_>,
            _out: BufferView<'_>,
            _batch: u32,
            _d: u32,
            _priv_dim: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn pack_global_and_equip_v7_f16(
            &mut self,
            _actor_obs: BufferView<'_>,
            _char_equip_ids: BufferView<'_>,
            _dense_to_vocab: BufferView<'_>,
            _id_emb: BufferView<'_>,
            _equip_slot_emb: BufferView<'_>,
            _static_sem: BufferView<'_>,
            _g_feat: BufferView<'_>,
            _eq_in: BufferView<'_>,
            _eq_present: BufferView<'_>,
            _batch: u32,
            _dense_vocab_size: u32,
            _vocab_size: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn gather_chars_f16(
            &mut self,
            _e_tok_raw: BufferView<'_>,
            _h_chars: BufferView<'_>,
            _batch: u32,
            _d: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn sheaf_equip_reduce_f16(
            &mut self,
            _r_h: BufferView<'_>,
            _ev: BufferView<'_>,
            _eq_present: BufferView<'_>,
            _char_eq_proj: BufferView<'_>,
            _batch: u32,
            _d: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn pack_r0_chars_f16(
            &mut self,
            _token_ids: BufferView<'_>,
            _dense_to_vocab: BufferView<'_>,
            _id_emb: BufferView<'_>,
            _static_sem: BufferView<'_>,
            _r0_in: BufferView<'_>,
            _batch: u32,
            _dense_vocab_size: u32,
            _vocab_size: u32,
            _tok_row_stride: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn add_pos_emb_f16(
            &mut self,
            _x: BufferView<'_>,
            _pos_emb: BufferView<'_>,
            _out: BufferView<'_>,
            _batch: u32,
            _seq: u32,
            _d: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn r0_pool_mean_f16(
            &mut self,
            _h_norm: BufferView<'_>,
            _out: BufferView<'_>,
            _batch: u32,
            _d_m: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn split_fuse_core_ctx_v7_f16(
            &mut self,
            _e_tok_raw: BufferView<'_>,
            _char_eq_proj: BufferView<'_>,
            _g_proj: BufferView<'_>,
            _core_pos_emb: BufferView<'_>,
            _ctx_pos_emb: BufferView<'_>,
            _z_char: Option<BufferView<'_>>,
            _z_matchup: Option<BufferView<'_>>,
            _core_out: BufferView<'_>,
            _ctx_out: BufferView<'_>,
            _ptr_ctx_raw: BufferView<'_>,
            _batch: u32,
            _d: u32,
            _r0_broadcast: bool,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn bus_incidence_pass_f16(
            &mut self,
            _actor_obs: BufferView<'_>,
            _token_ids: BufferView<'_>,
            _dense_to_vocab: BufferView<'_>,
            _bus_prod: BufferView<'_>,
            _bus_cons: BufferView<'_>,
            _v_prod: BufferView<'_>,
            _gate_logits: BufferView<'_>,
            _bus_read: BufferView<'_>,
            _batch: u32,
            _d_bus: u32,
            _dense_vocab_size: u32,
            _vocab_size: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn adt_compute_mods_f16(
            &mut self,
            _core: BufferView<'_>,
            _router_w: BufferView<'_>,
            _router_b: BufferView<'_>,
            _mod_all_w: BufferView<'_>,
            _ffn_mods: BufferView<'_>,
            _batch: u32,
            _d: u32,
            _n_modes: u32,
            _n_layers: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn adt_mod_residual_f16(
            &mut self,
            _residual: BufferView<'_>,
            _ff: BufferView<'_>,
            _ffn_mods: BufferView<'_>,
            _out: BufferView<'_>,
            _batch: u32,
            _seq: u32,
            _d: u32,
            _layer_idx: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn pack_r0_deck_f16(
            &mut self,
            _my_deck_ids: BufferView<'_>,
            _dense_to_vocab: BufferView<'_>,
            _id_emb: BufferView<'_>,
            _gts_sem: BufferView<'_>,
            _deck_in: BufferView<'_>,
            _deck_present: BufferView<'_>,
            _deck_bias: BufferView<'_>,
            _has_deck: BufferView<'_>,
            _deck_vocab: BufferView<'_>,
            _batch: u32,
            _dense_vocab_size: u32,
            _vocab_size: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn mul_row_mask_f16(
            &mut self,
            _x: BufferView<'_>,
            _residual: Option<BufferView<'_>>,
            _mask: BufferView<'_>,
            _out: BufferView<'_>,
            _rows: u32,
            _d: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn r0_deck_bus_pass_f16(
            &mut self,
            _deck_vocab: BufferView<'_>,
            _deck_present: BufferView<'_>,
            _bus_prod: BufferView<'_>,
            _bus_cons: BufferView<'_>,
            _v_prod: BufferView<'_>,
            _gate_logits: BufferView<'_>,
            _bus_read: BufferView<'_>,
            _batch: u32,
            _d_bus: u32,
            _vocab_size: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        pub fn r0_speed_fuse_f16(
            &mut self,
            _z_matchup: BufferView<'_>,
            _z_deck: BufferView<'_>,
            _speed_w: BufferView<'_>,
            _speed_b: BufferView<'_>,
            _z_speed: BufferView<'_>,
            _batch: u32,
            _d: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn split_fuse_core_ctx_v9_f16(
            &mut self,
            _e_tok_raw: BufferView<'_>,
            _char_eq_proj: BufferView<'_>,
            _g_proj: BufferView<'_>,
            _core_pos_emb: BufferView<'_>,
            _ctx_pos_emb: BufferView<'_>,
            _z_char: Option<BufferView<'_>>,
            _z_matchup: Option<BufferView<'_>>,
            _z_deck: Option<BufferView<'_>>,
            _core_out: BufferView<'_>,
            _ctx_out: BufferView<'_>,
            _ptr_ctx_raw: BufferView<'_>,
            _batch: u32,
            _d: u32,
            _r0_broadcast: bool,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn full_bus96_incidence_pass_f16(
            &mut self,
            _actor_obs: BufferView<'_>,
            _token_ids: BufferView<'_>,
            _dense_to_vocab: BufferView<'_>,
            _bus_prod: BufferView<'_>,
            _bus_cons: BufferView<'_>,
            _v_prod_core: BufferView<'_>,
            _v_prod_ctx: BufferView<'_>,
            _prio_96: BufferView<'_>,
            _gate_logits: BufferView<'_>,
            _bus_read: BufferView<'_>,
            _batch: u32,
            _d_bus: u32,
            _dense_vocab_size: u32,
            _vocab_size: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn adt_compute_mods_v9_f16(
            &mut self,
            _core: BufferView<'_>,
            _z_speed: Option<BufferView<'_>>,
            _router_w: BufferView<'_>,
            _router_b: BufferView<'_>,
            _mod_fused_w: BufferView<'_>,
            _ffn_mods: BufferView<'_>,
            _batch: u32,
            _d: u32,
            _n_modes: u32,
            _n_layers: u32,
            _r0_broadcast: bool,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn block_attnres_aggregate_f16(
            &mut self,
            _bank: BufferView<'_>,
            _query: BufferView<'_>,
            _out: BufferView<'_>,
            _rows: u32,
            _d: u32,
            _num_sources: u32,
            _query_row: u32,
        ) -> Result<(), MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }
    }
}

pub use imp::{ComputeBatch, MetalEngine, SharedArena, SharedBuffer};
