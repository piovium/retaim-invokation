// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Error types for native Apple Silicon Metal inference primitives.

use std::fmt;

/// Unified error type for Metal device initialization, kernel dispatch, arena allocation,
/// and fail-closed `.safetensors` checkpoint loading.
#[derive(Debug)]
pub enum MetalError {
    /// Metal compute is only available on macOS targets.
    UnsupportedPlatform,
    /// `MTLCreateSystemDefaultDevice()` returned null.
    DeviceUnavailable,
    /// Failed to create an `MTLCommandQueue`.
    QueueCreationFailed,
    /// Metal Shading Language (MSL) compilation failed.
    ShaderCompile(String),
    /// Named kernel function was missing from the compiled `MTLLibrary`.
    FunctionNotFound(String),
    /// Failed to build an `MTLComputePipelineState`.
    PipelineCreation(String),
    /// Failed to allocate an `MTLBuffer` of the requested byte length.
    BufferAllocation { bytes: usize },
    /// Command buffer completed with `MTLCommandBufferStatus::Error` or failed to allocate.
    CommandBufferError(String),
    /// Scratch arena capacity exceeded.
    ArenaOverflow { requested: usize, capacity: usize },
    /// Invalid tensor dimensions, strides, alignment, or kernel parameter values.
    InvalidDimensions(String),
    /// Filesystem or mmap I/O failure.
    Io(std::io::Error),
    /// `safetensors` deserialization or tensor lookup error.
    Safetensors(String),
    /// Fail-closed `__metadata__` validation mismatch or missing key.
    MetadataValidation(String),
    /// Encountered an unsupported tensor dtype in a `.safetensors` file.
    UnsupportedDtype { tensor: String, dtype: String },
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => {
                write!(f, "Metal inference engine is only supported on macOS")
            }
            Self::DeviceUnavailable => write!(f, "no default Metal GPU device available"),
            Self::QueueCreationFailed => write!(f, "failed to create Metal command queue"),
            Self::ShaderCompile(msg) => write!(f, "Metal shader compilation failed: {msg}"),
            Self::FunctionNotFound(name) => {
                write!(f, "Metal kernel function `{name}` not found in library")
            }
            Self::PipelineCreation(msg) => {
                write!(f, "failed to create Metal compute pipeline: {msg}")
            }
            Self::BufferAllocation { bytes } => {
                write!(f, "failed to allocate shared Metal buffer ({bytes} bytes)")
            }
            Self::CommandBufferError(msg) => write!(f, "Metal command buffer error: {msg}"),
            Self::ArenaOverflow {
                requested,
                capacity,
            } => write!(
                f,
                "Metal SharedArena overflow: requested {requested} bytes exceeds capacity {capacity}"
            ),
            Self::InvalidDimensions(msg) => write!(f, "invalid Metal kernel dimensions: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Safetensors(msg) => write!(f, "safetensors error: {msg}"),
            Self::MetadataValidation(msg) => {
                write!(f, "safetensors metadata validation failed: {msg}")
            }
            Self::UnsupportedDtype { tensor, dtype } => {
                write!(
                    f,
                    "unsupported safetensors dtype `{dtype}` for tensor `{tensor}`"
                )
            }
        }
    }
}

impl std::error::Error for MetalError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for MetalError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
