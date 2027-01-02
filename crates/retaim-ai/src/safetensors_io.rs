// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-Burn `.safetensors` header/tensor reader shared by native Metal (`--features native-metal`)
// and Burn (`--features burn-infer`) inference paths.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Parsed `.safetensors` header JSON + byte offset where tensor payload begins.
pub struct SafetensorsHeader {
    pub json: serde_json::Value,
    pub data_start: u64,
}

/// Read the standard SafeTensors 8-byte LE header length and UTF-8 JSON header.
pub fn read_safetensors_header(path: &Path) -> Result<SafetensorsHeader, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("failed to open safetensors {}: {e}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("failed to read safetensors header length: {e}"))?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        return Err(format!("invalid safetensors header length: {header_len}"));
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    f.read_exact(&mut header_bytes)
        .map_err(|e| format!("failed to read safetensors header bytes: {e}"))?;
    let json: serde_json::Value = serde_json::from_slice(&header_bytes)
        .map_err(|e| format!("invalid safetensors header JSON: {e}"))?;
    Ok(SafetensorsHeader {
        json,
        data_start: 8 + header_len,
    })
}

/// Extract string metadata map from a parsed `.safetensors` header.
pub fn safetensors_metadata(hdr: &SafetensorsHeader) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if let Some(obj) = hdr.json.get("__metadata__").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                map.insert(k.clone(), s.to_string());
            }
        }
    }
    map
}

/// Read a named tensor as `Vec<f32>` (supports `F32` and `BF16` dtypes) from a `.safetensors` file.
#[cfg_attr(not(feature = "burn-infer"), allow(dead_code))]
pub fn read_safetensors_tensor_f32(
    path: &Path,
    hdr: &SafetensorsHeader,
    name: &str,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    let entry = hdr
        .json
        .get(name)
        .ok_or_else(|| format!("missing tensor `{name}` in {}", path.display()))?;
    let dtype = entry
        .get("dtype")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("missing dtype for `{name}`"))?;
    let shape: Vec<usize> = entry
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing shape for `{name}`"))?
        .iter()
        .map(|d| {
            d.as_u64()
                .ok_or_else(|| "invalid dim".to_string())
                .map(|x| x as usize)
        })
        .collect::<Result<_, _>>()?;
    let offsets = entry
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing data_offsets for `{name}`"))?;
    if offsets.len() != 2 {
        return Err(format!("invalid data_offsets for `{name}`"));
    }
    let start = offsets[0].as_u64().ok_or("invalid start offset")?;
    let end = offsets[1].as_u64().ok_or("invalid end offset")?;
    let byte_len = end
        .checked_sub(start)
        .ok_or_else(|| format!("inverted data_offsets for `{name}`"))? as usize;
    let mut f = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    f.seek(SeekFrom::Start(hdr.data_start + start))
        .map_err(|e| format!("seek failed for `{name}`: {e}"))?;
    let mut bytes = vec![0u8; byte_len];
    f.read_exact(&mut bytes)
        .map_err(|e| format!("read failed for `{name}`: {e}"))?;
    let out = match dtype {
        "F32" => {
            if !byte_len.is_multiple_of(4) {
                return Err(format!("unaligned F32 byte_len={byte_len} for `{name}`"));
            }
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        }
        "BF16" => {
            if !byte_len.is_multiple_of(2) {
                return Err(format!("unaligned BF16 byte_len={byte_len} for `{name}`"));
            }
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                .collect()
        }
        other => {
            return Err(format!(
                "unsupported dtype `{other}` for f32 tensor `{name}` (expected F32/BF16)"
            ));
        }
    };
    Ok((shape, out))
}

/// Read a named tensor as `Vec<i32>` (supports `I32` and `I64` dtypes) from a `.safetensors` file.
#[cfg_attr(not(feature = "burn-infer"), allow(dead_code))]
pub fn read_safetensors_tensor_i32(
    path: &Path,
    hdr: &SafetensorsHeader,
    name: &str,
) -> Result<(Vec<usize>, Vec<i32>), String> {
    let entry = hdr
        .json
        .get(name)
        .ok_or_else(|| format!("missing tensor `{name}` in {}", path.display()))?;
    let dtype = entry
        .get("dtype")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("missing dtype for `{name}`"))?;
    let shape: Vec<usize> = entry
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing shape for `{name}`"))?
        .iter()
        .map(|d| {
            d.as_u64()
                .ok_or_else(|| "invalid dim".to_string())
                .map(|x| x as usize)
        })
        .collect::<Result<_, _>>()?;
    let offsets = entry
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing data_offsets for `{name}`"))?;
    if offsets.len() != 2 {
        return Err(format!("invalid data_offsets for `{name}`"));
    }
    let start = offsets[0].as_u64().ok_or("invalid start offset")?;
    let end = offsets[1].as_u64().ok_or("invalid end offset")?;
    let byte_len = end
        .checked_sub(start)
        .ok_or_else(|| format!("inverted data_offsets for `{name}`"))? as usize;
    let mut f = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    f.seek(SeekFrom::Start(hdr.data_start + start))
        .map_err(|e| format!("seek failed for `{name}`: {e}"))?;
    let mut bytes = vec![0u8; byte_len];
    f.read_exact(&mut bytes)
        .map_err(|e| format!("read failed for `{name}`: {e}"))?;
    let out = match dtype {
        "I32" => {
            if !byte_len.is_multiple_of(4) {
                return Err(format!("unaligned I32 byte_len={byte_len} for `{name}`"));
            }
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect()
        }
        "I64" => {
            if !byte_len.is_multiple_of(8) {
                return Err(format!("unaligned I64 byte_len={byte_len} for `{name}`"));
            }
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c) as i32)
                .collect()
        }
        other => {
            return Err(format!(
                "unsupported dtype `{other}` for i32 tensor `{name}` (expected I32/I64)"
            ));
        }
    };
    Ok((shape, out))
}
