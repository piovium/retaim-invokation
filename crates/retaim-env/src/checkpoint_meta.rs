// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Unified fail-closed `.safetensors` `__metadata__` validator shared verbatim by
// `retaim-ai` (Burn 0.22) and `retaim-infer-metal` (native Apple Silicon Metal).

use std::collections::HashMap;

use retaim_core::encoder::PRIVILEGED_DIM;
use retaim_core::encoder_v10::{V10_PRIVILEGED_DIM, V10_SAFETENSORS_DIMS_STR, V10_SCHEMA_HASH};
use retaim_core::generated_schema::{ARCH_NAME, SAFETENSORS_DIMS_STR, SCHEMA_HASH};
use retaim_core::v2::generated::vocab::{
    THREAT_BUCKET_PREFIX_HASH, VOCAB_ACTIVE_LEN, VOCAB_HASH, VOCAB_PREFIX_HASH,
};
use retaim_core::v2::gts_bus::{GTS_BUS_DIM, gts_bus_v9_prefix_hash, gts_bus_v10_prefix_hash};
use retaim_core::v2::gts_ir::gts_ir_schema_hash;

/// Architecture identifier string written by `train/retaim_train/model_v7.py` (`ARCH_V7_NAME`).
pub const ARCH_V7_NAME: &str = "v7.0-sheaf-evoformer-hypernet-adt";

/// Architecture identifier string written by `train/retaim_train/model_v9.py` (`ARCH_V9_NAME`).
pub const ARCH_V9_NAME: &str = "v9.0-gts-core";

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

/// Validated `RetaimNetV9` (`v9.0-gts-core`) modular architecture toggles & sub-module dims.
#[derive(Clone, Debug, PartialEq)]
pub struct V9Metadata {
    pub use_gts_ir_net: bool,
    pub use_block_attnres: bool,
    pub attnres_groups: usize,
    pub use_full_bus96: bool,
    pub use_r0_deck_compiler: bool,
    pub use_adt_modes: bool,
    pub use_sheaf_equip: bool,
    pub use_simple_deck_pool: bool,
    pub bus_channels: usize,
    pub r0_d_model: usize,
    pub r0_n_heads: usize,
    pub r0_n_layers: usize,
    pub adt_num_modes: usize,
    pub id_soft_cap_radius: f32,
    pub id_emb_baked: bool,
    pub vocab_prefix_hash: String,
    pub vocab_active_len: usize,
    pub gts_ir_schema_hash: String,
    pub schema_hash: String,
    pub threat_bucket_prefix_hash: String,
    pub gts_bus_prefix_hash: String,
    pub schema_version: u32,
    pub privileged_dim: usize,
    pub use_v10_bus_tables: bool,
}

/// Validated `RetaimNet` checkpoint architecture metadata parsed from `.safetensors` `__metadata__`.
#[derive(Clone, Debug, PartialEq)]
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
    pub v9: Option<V9Metadata>,
}

impl CheckpointMetadata {
    /// Returns `true` if this checkpoint uses the `RetaimNet-v7` architecture (`ARCH_V7_NAME`).
    #[inline]
    pub fn is_v7(&self) -> bool {
        self.v7.is_some()
    }

    /// Returns `true` if this checkpoint uses the `RetaimNetV9` architecture (`ARCH_V9_NAME`).
    #[inline]
    pub fn is_v9(&self) -> bool {
        self.v9.is_some()
    }

    /// Expected hex-formatted `VOCAB_HASH` matching the compiled `retaim-core` registry.
    pub fn expected_vocab_hash() -> String {
        format!("{VOCAB_HASH:#018x}")
    }

    /// Expected hex-formatted `VOCAB_PREFIX_HASH` matching the compiled `retaim-core` registry.
    pub fn expected_vocab_prefix_hash() -> String {
        format!("{VOCAB_PREFIX_HASH:#018x}")
    }

    /// Expected hex-formatted `gts_ir_schema_hash` matching embedded `gts_ir_tokens.bin`.
    pub fn expected_gts_ir_schema_hash() -> String {
        format!("{:#018x}", gts_ir_schema_hash())
    }

    /// Expected `SCHEMA_HASH` matching the compiled `retaim-core` encoder layout.
    pub fn expected_schema_hash() -> String {
        format!("{SCHEMA_HASH:#018x}")
    }

    /// Expected `V10_SCHEMA_HASH` matching the compiled `retaim-core::encoder_v10` layout.
    pub fn expected_v10_schema_hash() -> String {
        format!("{V10_SCHEMA_HASH:#018x}")
    }

    /// Expected hex-formatted `THREAT_BUCKET_PREFIX_HASH` matching `REGISTRY_V2`.
    pub fn expected_threat_bucket_prefix_hash() -> String {
        format!("{THREAT_BUCKET_PREFIX_HASH:#018x}")
    }

    /// Expected hex-formatted `gts_bus_v9` prefix hash matching embedded `gts_bus_v9.bin`.
    pub fn expected_gts_bus_v9_prefix_hash() -> String {
        format!("{:#018x}", gts_bus_v9_prefix_hash())
    }

    /// Expected hex-formatted `gts_bus_v10` prefix hash matching embedded `gts_bus_v10.bin`.
    pub fn expected_gts_bus_v10_prefix_hash() -> String {
        format!("{:#018x}", gts_bus_v10_prefix_hash())
    }

    /// Active encoder schema version (`9` for v6/v7/v9, `10` for `v10` checkpoints).
    #[inline]
    pub fn schema_version(&self) -> u32 {
        self.v9.as_ref().map_or(9, |v9| v9.schema_version)
    }

    /// Active privileged critic/belief vector dimension (`64` for v9, `96` for v10).
    #[inline]
    pub fn privileged_dim(&self) -> usize {
        self.v9
            .as_ref()
            .map_or(PRIVILEGED_DIM, |v9| v9.privileged_dim)
    }

    /// Fail-closed validation of `__metadata__` against `ARCH_NAME` (v6), `ARCH_V7_NAME` (v7),
    /// or `ARCH_V9_NAME` (v9), enforcing identical invariants across Burn and Metal backends.
    pub fn validate_from_map(meta: &HashMap<String, String>) -> Result<Self, String> {
        let req = |key: &str| -> Result<&str, String> {
            meta.get(key)
                .map(String::as_str)
                .ok_or_else(|| format!("missing required `{key}` metadata key"))
        };
        let req_alias = |primary: &str, alias: &str| -> Result<&str, String> {
            meta.get(primary)
                .or_else(|| meta.get(alias))
                .map(String::as_str)
                .ok_or_else(|| format!("missing required `{primary}` (or `{alias}`) metadata key"))
        };

        let arch = req("arch")?;
        let (is_v7, is_v9) = if arch == ARCH_NAME {
            (false, false)
        } else if arch == ARCH_V7_NAME {
            (true, false)
        } else if arch == ARCH_V9_NAME {
            (false, true)
        } else {
            return Err(format!(
                "`arch` mismatch: saved=`{arch}` expected=`{ARCH_NAME}`, `{ARCH_V7_NAME}`, or `{ARCH_V9_NAME}`"
            ));
        };

        let vocab_hash = req("vocab_hash")?;
        let expected_hash = Self::expected_vocab_hash();
        if vocab_hash != expected_hash {
            return Err(format!(
                "`vocab_hash` mismatch: saved=`{vocab_hash}` expected=`{expected_hash}`"
            ));
        }

        if !is_v9 && meta.contains_key("use_v10_bus_tables") {
            return Err(format!(
                "`use_v10_bus_tables` is only valid on v9/v10 checkpoints, got arch=`{arch}`"
            ));
        }
        // All current serving architectures (v6.0-final, v7, v9) require exact `dims` match.
        let schema_version: u32 = match meta.get("schema_version").map(String::as_str) {
            None => 9,
            Some("9") => 9,
            Some("10") if is_v9 => 10,
            Some(other) => {
                return Err(format!(
                    "unsupported `schema_version`=`{other}` for arch=`{arch}` (expected `9` or `10` on v9)"
                ));
            }
        };
        let expected_dims = if schema_version == 10 {
            V10_SAFETENSORS_DIMS_STR
        } else {
            SAFETENSORS_DIMS_STR
        };
        let dims = req("dims")?;
        if dims != expected_dims {
            return Err(format!(
                "`dims` mismatch: saved=`{dims}` expected=`{expected_dims}` (schema_version={schema_version})"
            ));
        }

        let parse_usize = |name: &str, raw: &str| -> Result<usize, String> {
            raw.parse::<usize>()
                .map_err(|_| format!("invalid integer `{name}`=`{raw}`"))
        };
        let parse_f32 = |name: &str, raw: &str| -> Result<f32, String> {
            raw.parse::<f32>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("invalid float `{name}`=`{raw}`"))
        };
        let parse_bool = |name: &str, raw: &str| -> Result<bool, String> {
            match raw {
                "true" | "True" | "1" => Ok(true),
                "false" | "False" | "0" => Ok(false),
                _ => Err(format!("invalid boolean `{name}`=`{raw}`")),
            }
        };

        let d_model = parse_usize("d_model", req("d_model")?)?;
        let heads = parse_usize("heads", req_alias("n_heads", "heads")?)?;
        let layers = parse_usize("layers", req_alias("n_layers", "layers")?)?;
        let ffn_mult = parse_usize("ffn_mult", req("ffn_mult")?)?;
        let relu_sq = parse_bool("relu_sq", req_alias("use_relu_sq", "relu_sq")?)?;

        if d_model == 0 || heads == 0 || !d_model.is_multiple_of(heads) {
            return Err(format!(
                "invalid transformer dims: d_model={d_model}, heads={heads}"
            ));
        }
        if layers == 0 {
            return Err("invalid `layers`=0 (must be >= 1)".into());
        }
        if ffn_mult == 0 {
            return Err("invalid `ffn_mult`=0 (must be >= 1)".into());
        }

        let actor_h3_blocks = parse_usize("actor_h3_blocks", req("actor_h3_blocks")?)?;
        let critic_h3_blocks = parse_usize("critic_h3_blocks", req("critic_h3_blocks")?)?;

        let v7 = if is_v7 {
            let use_sheaf_bus = parse_bool("use_sheaf_bus", req("use_sheaf_bus")?)?;
            let use_r0_hypernet = parse_bool("use_r0_hypernet", req("use_r0_hypernet")?)?;
            let use_sheaf_sdpa = parse_bool("use_sheaf_sdpa", req("use_sheaf_sdpa")?)?;
            let use_mini_evoformer = parse_bool("use_mini_evoformer", req("use_mini_evoformer")?)?;
            let use_adt_modes = parse_bool("use_adt_modes", req("use_adt_modes")?)?;
            let use_structured_heads =
                parse_bool("use_structured_heads", req("use_structured_heads")?)?;

            if use_sheaf_sdpa {
                return Err(
                    "`use_sheaf_sdpa=true` is unsupported by locked v7.0 serving (expected `false`)"
                        .into(),
                );
            }
            if use_mini_evoformer {
                return Err(
                    "`use_mini_evoformer=true` is unsupported by locked v7.0 serving (expected `false`)"
                        .into(),
                );
            }

            let bus_channels = parse_usize("bus_channels", req("bus_channels")?)?;
            let r0_d_model = parse_usize("r0_d_model", req("r0_d_model")?)?;
            let r0_n_heads = parse_usize("r0_n_heads", req("r0_n_heads")?)?;
            let r0_n_layers = parse_usize("r0_n_layers", req("r0_n_layers")?)?;
            let pair_dim = parse_usize("pair_dim", req("pair_dim")?)?;
            let adt_num_modes = parse_usize("adt_num_modes", req("adt_num_modes")?)?;

            if use_sheaf_bus && bus_channels != GTS_BUS_DIM {
                return Err(format!(
                    "unsupported `bus_channels`={bus_channels} (SSOT gts_bus requires {GTS_BUS_DIM})"
                ));
            }
            if use_r0_hypernet
                && (r0_d_model == 0
                    || r0_n_heads == 0
                    || !r0_d_model.is_multiple_of(r0_n_heads)
                    || r0_n_layers == 0)
            {
                return Err(format!(
                    "invalid R0-HyperNet dims: r0_d_model={r0_d_model}, r0_n_heads={r0_n_heads}, r0_n_layers={r0_n_layers}"
                ));
            }
            if use_adt_modes && adt_num_modes == 0 {
                return Err("invalid `adt_num_modes`=0 when `use_adt_modes=true`".into());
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

        let v9 = if is_v9 {
            let vocab_prefix_hash = req("vocab_prefix_hash")?;
            let expected_ph = Self::expected_vocab_prefix_hash();
            if vocab_prefix_hash != expected_ph {
                return Err(format!(
                    "`vocab_prefix_hash` mismatch: saved=`{vocab_prefix_hash}` expected=`{expected_ph}`"
                ));
            }
            let expected_val_len = VOCAB_ACTIVE_LEN + 1;
            let vocab_active_len = parse_usize("vocab_active_len", req("vocab_active_len")?)?;
            if vocab_active_len != expected_val_len {
                return Err(format!(
                    "`vocab_active_len` mismatch: saved=`{vocab_active_len}` expected=`{expected_val_len}`"
                ));
            }
            let gts_ir_schema_hash_s = req("gts_ir_schema_hash")?;
            let expected_sh = Self::expected_gts_ir_schema_hash();
            if gts_ir_schema_hash_s != expected_sh {
                return Err(format!(
                    "`gts_ir_schema_hash` mismatch: saved=`{gts_ir_schema_hash_s}` expected=`{expected_sh}`"
                ));
            }
            let schema_hash_s = req("schema_hash")?;
            let expected_enc_sh = if schema_version == 10 {
                Self::expected_v10_schema_hash()
            } else {
                Self::expected_schema_hash()
            };
            if schema_hash_s != expected_enc_sh {
                return Err(format!(
                    "`schema_hash` mismatch: saved=`{schema_hash_s}` expected=`{expected_enc_sh}` (schema_version={schema_version})"
                ));
            }
            let threat_bucket_prefix_hash_s = req("threat_bucket_prefix_hash")?;
            let expected_tb_ph = Self::expected_threat_bucket_prefix_hash();
            if threat_bucket_prefix_hash_s != expected_tb_ph {
                return Err(format!(
                    "`threat_bucket_prefix_hash` mismatch: saved=`{threat_bucket_prefix_hash_s}` expected=`{expected_tb_ph}`"
                ));
            }
            let explicit_v10_bus = meta
                .get("use_v10_bus_tables")
                .map(|raw| parse_bool("use_v10_bus_tables", raw))
                .transpose()?;
            let gts_bus_prefix_hash_s = req("gts_bus_prefix_hash")?;
            let expected_v9_bus = Self::expected_gts_bus_v9_prefix_hash();
            let expected_v10_bus = Self::expected_gts_bus_v10_prefix_hash();
            let use_v10_bus_tables = if schema_version == 10 {
                if explicit_v10_bus == Some(false) {
                    return Err(
                        "`use_v10_bus_tables=false` is incompatible with `schema_version=10`"
                            .into(),
                    );
                }
                if gts_bus_prefix_hash_s != expected_v10_bus {
                    return Err(format!(
                        "`gts_bus_prefix_hash` mismatch: saved=`{gts_bus_prefix_hash_s}` expected=`{expected_v10_bus}` (schema_version=10)"
                    ));
                }
                true
            } else if let Some(b) = explicit_v10_bus {
                let expected_bus_ph = if b {
                    &expected_v10_bus
                } else {
                    &expected_v9_bus
                };
                if gts_bus_prefix_hash_s != *expected_bus_ph {
                    return Err(format!(
                        "`gts_bus_prefix_hash` mismatch: saved=`{gts_bus_prefix_hash_s}` expected=`{expected_bus_ph}` (use_v10_bus_tables={b})"
                    ));
                }
                b
            } else if gts_bus_prefix_hash_s == expected_v9_bus {
                false
            } else if gts_bus_prefix_hash_s == expected_v10_bus {
                true
            } else {
                return Err(format!(
                    "`gts_bus_prefix_hash` mismatch: saved=`{gts_bus_prefix_hash_s}` expected=`{expected_v9_bus}` (v9) or `{expected_v10_bus}` (v10)"
                ));
            };
            let privileged_dim = if schema_version == 10 {
                V10_PRIVILEGED_DIM
            } else {
                PRIVILEGED_DIM
            };

            let id_emb_baked = parse_bool("id_emb_baked", req("id_emb_baked")?)?;
            let use_gts_ir_net = parse_bool("use_gts_ir_net", req("use_gts_ir_net")?)?;
            let use_block_attnres = parse_bool("use_block_attnres", req("use_block_attnres")?)?;
            let attnres_groups = parse_usize("attnres_groups", req("attnres_groups")?)?;
            let use_full_bus96 = parse_bool("use_full_bus96", req("use_full_bus96")?)?;
            let use_r0_deck_compiler =
                parse_bool("use_r0_deck_compiler", req("use_r0_deck_compiler")?)?;
            let use_adt_modes = parse_bool("use_adt_modes", req("use_adt_modes")?)?;
            let use_sheaf_equip = meta
                .get("use_sheaf_equip")
                .map(|raw| parse_bool("use_sheaf_equip", raw))
                .transpose()?
                .unwrap_or(true);
            let use_simple_deck_pool = meta
                .get("use_simple_deck_pool")
                .map(|raw| parse_bool("use_simple_deck_pool", raw))
                .transpose()?
                .unwrap_or(false);
            if use_r0_deck_compiler && use_simple_deck_pool {
                return Err(
                    "invalid v9 metadata: cannot enable both `use_r0_deck_compiler` and `use_simple_deck_pool`"
                        .into(),
                );
            }
            if meta
                .get("use_isotropic_96")
                .map(|raw| parse_bool("use_isotropic_96", raw))
                .transpose()?
                .unwrap_or(false)
            {
                return Err("`use_isotropic_96=true` is not yet supported by serving".into());
            }
            if meta
                .get("use_peri_ln")
                .map(|raw| parse_bool("use_peri_ln", raw))
                .transpose()?
                .unwrap_or(false)
            {
                return Err("`use_peri_ln=true` is not yet supported by serving".into());
            }
            let bus_channels = parse_usize("bus_channels", req("bus_channels")?)?;
            let r0_d_model = parse_usize("r0_d_model", req("r0_d_model")?)?;
            let r0_n_heads = parse_usize("r0_n_heads", req("r0_n_heads")?)?;
            let r0_n_layers = parse_usize("r0_n_layers", req("r0_n_layers")?)?;
            let adt_num_modes = parse_usize("adt_num_modes", req("adt_num_modes")?)?;
            let id_soft_cap_radius = parse_f32("id_soft_cap_radius", req("id_soft_cap_radius")?)?;

            if use_block_attnres && (attnres_groups == 0 || layers < 2) {
                return Err(format!(
                    "invalid BlockAttnRes config: groups={attnres_groups}, layers={layers}"
                ));
            }
            if (use_full_bus96 || use_r0_deck_compiler) && bus_channels != GTS_BUS_DIM {
                return Err(format!(
                    "unsupported `bus_channels`={bus_channels} (SSOT gts_bus requires {GTS_BUS_DIM})"
                ));
            }
            if use_r0_deck_compiler
                && (r0_d_model == 0
                    || r0_n_heads == 0
                    || !r0_d_model.is_multiple_of(r0_n_heads)
                    || r0_n_layers == 0)
            {
                return Err(format!(
                    "invalid R0DeckCompiler dims: r0_d_model={r0_d_model}, r0_n_heads={r0_n_heads}, r0_n_layers={r0_n_layers}"
                ));
            }
            if use_adt_modes && adt_num_modes == 0 {
                return Err("invalid `adt_num_modes`=0 when `use_adt_modes=true`".into());
            }
            if !id_soft_cap_radius.is_finite() || id_soft_cap_radius < 0.0 {
                return Err(format!(
                    "invalid `id_soft_cap_radius`={id_soft_cap_radius} (must be finite and >= 0.0)"
                ));
            }

            Some(V9Metadata {
                use_gts_ir_net,
                use_block_attnres,
                attnres_groups,
                use_full_bus96,
                use_r0_deck_compiler,
                use_adt_modes,
                use_sheaf_equip,
                use_simple_deck_pool,
                bus_channels,
                r0_d_model,
                r0_n_heads,
                r0_n_layers,
                adt_num_modes,
                id_soft_cap_radius,
                id_emb_baked,
                vocab_prefix_hash: vocab_prefix_hash.to_string(),
                vocab_active_len,
                gts_ir_schema_hash: gts_ir_schema_hash_s.to_string(),
                schema_hash: schema_hash_s.to_string(),
                threat_bucket_prefix_hash: threat_bucket_prefix_hash_s.to_string(),
                gts_bus_prefix_hash: gts_bus_prefix_hash_s.to_string(),
                schema_version,
                privileged_dim,
                use_v10_bus_tables,
            })
        } else {
            None
        };

        Ok(Self {
            arch: arch.to_string(),
            vocab_hash: vocab_hash.to_string(),
            dims: Some(dims.to_string()),
            d_model,
            heads,
            layers,
            ffn_mult,
            relu_sq,
            actor_h3_blocks,
            critic_h3_blocks,
            v7,
            v9,
        })
    }

    /// Fail-closed compatibility check ensuring a distilled `FastLeaf` checkpoint shares
    /// the exact architecture family, tensor dimensions, vocabulary, and schema hashes
    /// with the flagship checkpoint before two-tier search serving.
    pub fn assert_fast_leaf_compatible(&self, fast: &Self) -> Result<(), String> {
        if self.arch != fast.arch {
            return Err(format!(
                "fast-leaf `arch` mismatch: flagship=`{}` fast_leaf=`{}`",
                self.arch, fast.arch
            ));
        }
        if self.dims != fast.dims {
            return Err(format!(
                "fast-leaf `dims` mismatch: flagship=`{:?}` fast_leaf=`{:?}`",
                self.dims, fast.dims
            ));
        }
        if self.vocab_hash != fast.vocab_hash {
            return Err(format!(
                "fast-leaf `vocab_hash` mismatch: flagship=`{}` fast_leaf=`{}`",
                self.vocab_hash, fast.vocab_hash
            ));
        }
        if let (Some(fv9), Some(lv9)) = (&self.v9, &fast.v9) {
            if fv9.schema_hash != lv9.schema_hash {
                return Err(format!(
                    "fast-leaf `schema_hash` mismatch: flagship=`{}` fast_leaf=`{}`",
                    fv9.schema_hash, lv9.schema_hash
                ));
            }
            if fv9.vocab_prefix_hash != lv9.vocab_prefix_hash {
                return Err(format!(
                    "fast-leaf `vocab_prefix_hash` mismatch: flagship=`{}` fast_leaf=`{}`",
                    fv9.vocab_prefix_hash, lv9.vocab_prefix_hash
                ));
            }
            if fv9.gts_ir_schema_hash != lv9.gts_ir_schema_hash {
                return Err(format!(
                    "fast-leaf `gts_ir_schema_hash` mismatch: flagship=`{}` fast_leaf=`{}`",
                    fv9.gts_ir_schema_hash, lv9.gts_ir_schema_hash
                ));
            }
            if fv9.threat_bucket_prefix_hash != lv9.threat_bucket_prefix_hash {
                return Err(format!(
                    "fast-leaf `threat_bucket_prefix_hash` mismatch: flagship=`{}` fast_leaf=`{}`",
                    fv9.threat_bucket_prefix_hash, lv9.threat_bucket_prefix_hash
                ));
            }
            if fv9.gts_bus_prefix_hash != lv9.gts_bus_prefix_hash {
                return Err(format!(
                    "fast-leaf `gts_bus_prefix_hash` mismatch: flagship=`{}` fast_leaf=`{}`",
                    fv9.gts_bus_prefix_hash, lv9.gts_bus_prefix_hash
                ));
            }
            if fv9.bus_channels != lv9.bus_channels {
                return Err(format!(
                    "fast-leaf `bus_channels` mismatch: flagship=`{}` fast_leaf=`{}`",
                    fv9.bus_channels, lv9.bus_channels
                ));
            }
            if fv9.schema_version != lv9.schema_version {
                return Err(format!(
                    "fast-leaf `schema_version` mismatch: flagship=`{}` fast_leaf=`{}`",
                    fv9.schema_version, lv9.schema_version
                ));
            }
            if fv9.privileged_dim != lv9.privileged_dim {
                return Err(format!(
                    "fast-leaf `privileged_dim` mismatch: flagship=`{}` fast_leaf=`{}`",
                    fv9.privileged_dim, lv9.privileged_dim
                ));
            }
            if fv9.use_v10_bus_tables != lv9.use_v10_bus_tables {
                return Err(format!(
                    "fast-leaf `use_v10_bus_tables` mismatch: flagship=`{}` fast_leaf=`{}`",
                    fv9.use_v10_bus_tables, lv9.use_v10_bus_tables
                ));
            }
        }
        if let (Some(fv7), Some(lv7)) = (&self.v7, &fast.v7)
            && fv7.bus_channels != lv7.bus_channels
        {
            return Err(format!(
                "fast-leaf `bus_channels` mismatch: flagship=`{}` fast_leaf=`{}`",
                fv7.bus_channels, lv7.bus_channels
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_v6_map() -> HashMap<String, String> {
        HashMap::from([
            ("arch".into(), ARCH_NAME.into()),
            (
                "vocab_hash".into(),
                CheckpointMetadata::expected_vocab_hash(),
            ),
            ("dims".into(), SAFETENSORS_DIMS_STR.into()),
            ("d_model".into(), "384".into()),
            ("n_heads".into(), "6".into()),
            ("n_layers".into(), "6".into()),
            ("ffn_mult".into(), "2".into()),
            ("use_relu_sq".into(), "true".into()),
            ("actor_h3_blocks".into(), "0".into()),
            ("critic_h3_blocks".into(), "1".into()),
        ])
    }

    fn valid_v7_map() -> HashMap<String, String> {
        let mut m = valid_v6_map();
        m.insert("arch".into(), ARCH_V7_NAME.into());
        for (k, v) in [
            ("use_sheaf_bus", "true"),
            ("use_r0_hypernet", "true"),
            ("use_sheaf_sdpa", "false"),
            ("use_mini_evoformer", "false"),
            ("use_adt_modes", "true"),
            ("use_structured_heads", "true"),
            ("bus_channels", "32"),
            ("r0_d_model", "192"),
            ("r0_n_heads", "4"),
            ("r0_n_layers", "2"),
            ("pair_dim", "32"),
            ("adt_num_modes", "4"),
        ] {
            m.insert(k.into(), v.into());
        }
        m
    }

    fn valid_v9_map() -> HashMap<String, String> {
        let mut m = valid_v6_map();
        m.insert("arch".into(), ARCH_V9_NAME.into());
        m.insert("n_layers".into(), "8".into());
        for (k, v) in [
            (
                "vocab_prefix_hash",
                CheckpointMetadata::expected_vocab_prefix_hash(),
            ),
            ("vocab_active_len", (VOCAB_ACTIVE_LEN + 1).to_string()),
            (
                "gts_ir_schema_hash",
                CheckpointMetadata::expected_gts_ir_schema_hash(),
            ),
            ("schema_hash", CheckpointMetadata::expected_schema_hash()),
            (
                "threat_bucket_prefix_hash",
                CheckpointMetadata::expected_threat_bucket_prefix_hash(),
            ),
            (
                "gts_bus_prefix_hash",
                CheckpointMetadata::expected_gts_bus_v9_prefix_hash(),
            ),
            ("id_emb_baked", "false".into()),
            ("use_gts_ir_net", "false".into()),
            ("use_block_attnres", "false".into()),
            ("attnres_groups", "4".into()),
            ("use_full_bus96", "true".into()),
            ("use_r0_deck_compiler", "true".into()),
            ("use_adt_modes", "true".into()),
            ("bus_channels", "32".into()),
            ("r0_d_model", "192".into()),
            ("r0_n_heads", "4".into()),
            ("r0_n_layers", "2".into()),
            ("adt_num_modes", "4".into()),
            ("id_soft_cap_radius", "1.5".into()),
        ] {
            m.insert(k.into(), v);
        }
        m
    }

    #[test]
    fn unified_validator_accepts_v6_v7_v9_and_rejects_asymmetries() {
        assert!(
            !CheckpointMetadata::validate_from_map(&valid_v6_map())
                .unwrap()
                .is_v7()
        );
        assert!(
            CheckpointMetadata::validate_from_map(&valid_v7_map())
                .unwrap()
                .is_v7()
        );
        assert!(
            CheckpointMetadata::validate_from_map(&valid_v9_map())
                .unwrap()
                .is_v9()
        );

        for key in ["dims", "actor_h3_blocks", "critic_h3_blocks"] {
            let mut bad = valid_v6_map();
            bad.remove(key);
            assert!(
                CheckpointMetadata::validate_from_map(&bad).is_err(),
                "v6 must require `{key}`"
            );
        }

        for (k, v) in [
            ("use_sheaf_sdpa", "true"),
            ("use_mini_evoformer", "true"),
            ("bus_channels", "16"),
            ("r0_n_layers", "0"),
        ] {
            let mut bad = valid_v7_map();
            bad.insert(k.into(), v.into());
            assert!(
                CheckpointMetadata::validate_from_map(&bad).is_err(),
                "v7 must reject {k}={v}"
            );
        }

        for (k, v) in [
            ("schema_hash", "0x0000000000000000"),
            ("threat_bucket_prefix_hash", "0x0000000000000000"),
            ("gts_bus_prefix_hash", "0x0000000000000000"),
            ("bus_channels", "16"),
            ("r0_n_layers", "0"),
            ("id_soft_cap_radius", "-0.5"),
            ("id_soft_cap_radius", "NaN"),
        ] {
            let mut bad = valid_v9_map();
            bad.insert(k.into(), v.into());
            assert!(
                CheckpointMetadata::validate_from_map(&bad).is_err(),
                "v9 must reject {k}={v}"
            );
        }

        let v9 = CheckpointMetadata::validate_from_map(&valid_v9_map()).unwrap();
        let v7 = CheckpointMetadata::validate_from_map(&valid_v7_map()).unwrap();
        assert!(v9.assert_fast_leaf_compatible(&v9).is_ok());
        assert!(v9.assert_fast_leaf_compatible(&v7).is_err());

        let mut v9_narrow = v9.clone();
        v9_narrow.d_model = 128;
        v9_narrow.heads = 2;
        v9_narrow.layers = 2;
        assert!(v9.assert_fast_leaf_compatible(&v9_narrow).is_ok());

        let mut v9_bad_dims = v9.clone();
        v9_bad_dims.dims = Some("2448,96,24,122,96,64".into());
        assert!(v9.assert_fast_leaf_compatible(&v9_bad_dims).is_err());

        let mut v9_bad_bus = v9.clone();
        v9_bad_bus.v9.as_mut().unwrap().gts_bus_prefix_hash = "0xdeadbeefdeadbeef".into();
        assert!(v9.assert_fast_leaf_compatible(&v9_bad_bus).is_err());

        let mut v9_bad_vocab = v9.clone();
        v9_bad_vocab.vocab_hash = "0xdeadbeefdeadbeef".into();
        assert!(v9.assert_fast_leaf_compatible(&v9_bad_vocab).is_err());

        // Legacy v9_final omits `use_sheaf_equip`/`use_simple_deck_pool` and defaults to (true, false).
        assert!(v9.v9.as_ref().unwrap().use_sheaf_equip);
        assert!(!v9.v9.as_ref().unwrap().use_simple_deck_pool);

        // Valid Arm B metadata (`use_sheaf_equip=false`, `use_simple_deck_pool=true`).
        let mut arm_b_map = valid_v9_map();
        arm_b_map.insert("use_full_bus96".into(), "false".into());
        arm_b_map.insert("use_r0_deck_compiler".into(), "false".into());
        arm_b_map.insert("use_adt_modes".into(), "false".into());
        arm_b_map.insert("use_sheaf_equip".into(), "false".into());
        arm_b_map.insert("use_simple_deck_pool".into(), "true".into());
        let arm_b = CheckpointMetadata::validate_from_map(&arm_b_map).unwrap();
        assert!(!arm_b.v9.as_ref().unwrap().use_sheaf_equip);
        assert!(arm_b.v9.as_ref().unwrap().use_simple_deck_pool);

        // Reject conflicting deck pooling / unsupported serving flags.
        let mut bad_both_deck = arm_b_map.clone();
        bad_both_deck.insert("use_r0_deck_compiler".into(), "true".into());
        assert!(CheckpointMetadata::validate_from_map(&bad_both_deck).is_err());

        let mut bad_iso = arm_b_map.clone();
        bad_iso.insert("use_isotropic_96".into(), "true".into());
        assert!(CheckpointMetadata::validate_from_map(&bad_iso).is_err());

        let mut bad_peri = arm_b_map;
        bad_peri.insert("use_peri_ln".into(), "true".into());
        assert!(CheckpointMetadata::validate_from_map(&bad_peri).is_err());

        // Valid v10 metadata WITHOUT `use_v10_bus_tables` key (exact model_v9.py output)
        // and strict cross-schema rejection.
        let mut v10_map = valid_v9_map();
        v10_map.insert("schema_version".into(), "10".into());
        v10_map.insert("dims".into(), V10_SAFETENSORS_DIMS_STR.into());
        v10_map.insert(
            "schema_hash".into(),
            CheckpointMetadata::expected_v10_schema_hash(),
        );
        v10_map.insert(
            "gts_bus_prefix_hash".into(),
            CheckpointMetadata::expected_gts_bus_v10_prefix_hash(),
        );
        let v10 = CheckpointMetadata::validate_from_map(&v10_map).unwrap();
        assert_eq!(v10.schema_version(), 10);
        assert_eq!(v10.privileged_dim(), V10_PRIVILEGED_DIM);
        assert!(v10.v9.as_ref().unwrap().use_v10_bus_tables);
        assert!(v10.assert_fast_leaf_compatible(&v10).is_ok());
        assert!(v9.assert_fast_leaf_compatible(&v10).is_err());

        // v9 metadata with v10 bus hash (no explicit key) derives use_v10_bus_tables=true.
        let mut v9_v10bus_map = valid_v9_map();
        v9_v10bus_map.insert(
            "gts_bus_prefix_hash".into(),
            CheckpointMetadata::expected_gts_bus_v10_prefix_hash(),
        );
        let v9_v10bus = CheckpointMetadata::validate_from_map(&v9_v10bus_map).unwrap();
        assert_eq!(v9_v10bus.schema_version(), 9);
        assert_eq!(v9_v10bus.privileged_dim(), PRIVILEGED_DIM);
        assert!(v9_v10bus.v9.as_ref().unwrap().use_v10_bus_tables);
        assert!(v9_v10bus.assert_fast_leaf_compatible(&v9).is_err());

        // v9 with corrupted bus hash rejected.
        let mut v9_bad_bus_map = valid_v9_map();
        v9_bad_bus_map.insert("gts_bus_prefix_hash".into(), "0xdeadbeefdeadbeef".into());
        assert!(CheckpointMetadata::validate_from_map(&v9_bad_bus_map).is_err());

        // v9 with explicit use_v10_bus_tables=false but v10 hash rejected.
        let mut v9_mismatch_bus_map = v9_v10bus_map.clone();
        v9_mismatch_bus_map.insert("use_v10_bus_tables".into(), "false".into());
        assert!(CheckpointMetadata::validate_from_map(&v9_mismatch_bus_map).is_err());

        // v10 with explicit use_v10_bus_tables=false rejected.
        let mut v10_false_bus = v10_map.clone();
        v10_false_bus.insert("use_v10_bus_tables".into(), "false".into());
        assert!(CheckpointMetadata::validate_from_map(&v10_false_bus).is_err());

        for (k, v) in [
            ("dims", SAFETENSORS_DIMS_STR.to_string()),
            ("schema_hash", CheckpointMetadata::expected_schema_hash()),
            (
                "gts_bus_prefix_hash",
                CheckpointMetadata::expected_gts_bus_v9_prefix_hash(),
            ),
            ("schema_version", "11".to_string()),
        ] {
            let mut bad = v10_map.clone();
            bad.insert(k.into(), v);
            assert!(
                CheckpointMetadata::validate_from_map(&bad).is_err(),
                "v10 must reject {k}"
            );
        }
    }
}
