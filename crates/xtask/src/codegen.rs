// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Single-Source-of-Truth schema & CLI code generator (`cargo xtask codegen [--check]`).
// Reads `schema/model_spec.toml` and emits checked-in Rust, Python, and TypeScript artifacts.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[derive(Debug, Clone)]
struct TokenSlot {
    name: String,
    len: usize,
    single: bool,
}

#[derive(Debug, Clone)]
struct SearchFlag {
    flag: String,
    field: String,
    ty: String,
    help: String,
}

#[derive(Debug)]
struct ModelSpec {
    schema_version: u32,
    arch_name: String,
    dims: BTreeMap<String, usize>,
    core_tokens: Vec<TokenSlot>,
    context_tokens: Vec<TokenSlot>,
    search_flags: Vec<SearchFlag>,
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn strip_toml_comment(raw: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in raw.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &raw[..idx],
            _ => {}
        }
    }
    raw
}

fn unquote(raw: &str) -> Result<String, String> {
    let t = raw.trim();
    if let Some(inner) = t.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        Ok(inner.to_string())
    } else {
        Err(format!("expected quoted string, got `{raw}`"))
    }
}

fn parse_bool(raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(format!("expected bool, got `{other}`")),
    }
}

fn parse_spec(src: &str) -> Result<ModelSpec, String> {
    let mut schema_version: Option<u32> = None;
    let mut arch_name: Option<String> = None;
    let mut dims = BTreeMap::new();
    let mut core_tokens = Vec::new();
    let mut context_tokens = Vec::new();
    let mut search_flags = Vec::new();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Top,
        Dims,
        CoreToken,
        ContextToken,
        SearchFlag,
    }
    let mut section = Section::Top;
    let mut cur_kv: BTreeMap<String, String> = BTreeMap::new();

    let flush = |sec: Section,
                 kv: &mut BTreeMap<String, String>,
                 core: &mut Vec<TokenSlot>,
                 ctx: &mut Vec<TokenSlot>,
                 flags: &mut Vec<SearchFlag>|
     -> Result<(), String> {
        if kv.is_empty() {
            return Ok(());
        }
        match sec {
            Section::CoreToken | Section::ContextToken => {
                let name = unquote(kv.get("name").ok_or("token missing `name`")?)?;
                let len: usize = kv
                    .get("len")
                    .ok_or("token missing `len`")?
                    .parse()
                    .map_err(|_| format!("invalid len for token `{name}`"))?;
                let single = match kv.get("single") {
                    Some(v) => parse_bool(v)?,
                    None => false,
                };
                let slot = TokenSlot { name, len, single };
                if sec == Section::CoreToken {
                    core.push(slot);
                } else {
                    ctx.push(slot);
                }
            }
            Section::SearchFlag => {
                let flag = unquote(kv.get("flag").ok_or("search_flag missing `flag`")?)?;
                let field = unquote(kv.get("field").ok_or("search_flag missing `field`")?)?;
                let ty = unquote(kv.get("ty").ok_or("search_flag missing `ty`")?)?;
                let help = unquote(kv.get("help").ok_or("search_flag missing `help`")?)?;
                if !matches!(ty.as_str(), "usize" | "f32" | "bool" | "string") {
                    return Err(format!("unsupported search_flag ty `{ty}` for `{flag}`"));
                }
                flags.push(SearchFlag {
                    flag,
                    field,
                    ty,
                    help,
                });
            }
            _ => {}
        }
        kv.clear();
        Ok(())
    };

    for (line_no, raw_line) in src.lines().enumerate() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            flush(
                section,
                &mut cur_kv,
                &mut core_tokens,
                &mut context_tokens,
                &mut search_flags,
            )
            .map_err(|e| format!("line {}: {e}", line_no + 1))?;
            section = match line {
                "[dims]" => Section::Dims,
                "[[tokens.core]]" => Section::CoreToken,
                "[[tokens.context]]" => Section::ContextToken,
                "[[search_flags]]" => Section::SearchFlag,
                other => return Err(format!("line {}: unknown section `{other}`", line_no + 1)),
            };
            continue;
        }
        let (k, v) = line
            .split_once('=')
            .ok_or_else(|| format!("line {}: expected key = value, got `{line}`", line_no + 1))?;
        let key = k.trim();
        let val = v.trim();
        match section {
            Section::Top => match key {
                "schema_version" => {
                    schema_version =
                        Some(val.parse().map_err(|_| {
                            format!("line {}: invalid schema_version", line_no + 1)
                        })?);
                }
                "arch_name" => arch_name = Some(unquote(val)?),
                other => return Err(format!("line {}: unknown top key `{other}`", line_no + 1)),
            },
            Section::Dims => {
                let n: usize = val
                    .parse()
                    .map_err(|_| format!("line {}: invalid dim `{key}` = `{val}`", line_no + 1))?;
                dims.insert(key.to_string(), n);
            }
            Section::CoreToken | Section::ContextToken | Section::SearchFlag => {
                cur_kv.insert(key.to_string(), val.to_string());
            }
        }
    }
    flush(
        section,
        &mut cur_kv,
        &mut core_tokens,
        &mut context_tokens,
        &mut search_flags,
    )?;

    Ok(ModelSpec {
        schema_version: schema_version.ok_or("missing `schema_version`")?,
        arch_name: arch_name.ok_or("missing `arch_name`")?,
        dims,
        core_tokens,
        context_tokens,
        search_flags,
    })
}

fn dim(spec: &ModelSpec, key: &str) -> Result<usize, String> {
    spec.dims
        .get(key)
        .copied()
        .ok_or_else(|| format!("missing `[dims].{key}` in schema/model_spec.toml"))
}

fn compute_schema_hash(spec: &ModelSpec) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    h = fnv1a_update(h, spec.schema_version.to_string().as_bytes());
    h = fnv1a_update(h, b"|");
    h = fnv1a_update(h, spec.arch_name.as_bytes());
    for (k, v) in &spec.dims {
        h = fnv1a_update(h, b"|");
        h = fnv1a_update(h, k.as_bytes());
        h = fnv1a_update(h, b"=");
        h = fnv1a_update(h, v.to_string().as_bytes());
    }
    for (tag, list) in [("C", &spec.core_tokens), ("X", &spec.context_tokens)] {
        for slot in list {
            h = fnv1a_update(h, b"|");
            h = fnv1a_update(h, tag.as_bytes());
            h = fnv1a_update(h, b":");
            h = fnv1a_update(h, slot.name.as_bytes());
            h = fnv1a_update(h, b":");
            h = fnv1a_update(h, slot.len.to_string().as_bytes());
        }
    }
    h
}

fn compute_token_offsets(spec: &ModelSpec) -> (Vec<(TokenSlot, usize)>, usize, usize) {
    let mut out = Vec::new();
    let mut offset = 0usize;
    for slot in &spec.core_tokens {
        out.push((slot.clone(), offset));
        offset += slot.len;
    }
    let core_total = offset;
    for slot in &spec.context_tokens {
        out.push((slot.clone(), offset));
        offset += slot.len;
    }
    (out, core_total, offset - core_total)
}

fn render_rust_schema(spec: &ModelSpec) -> Result<String, String> {
    let (offsets, core_tokens, context_tokens) = compute_token_offsets(spec);
    let num_entity_tokens = core_tokens + context_tokens;
    let global_feat_dim = dim(spec, "global_feat_dim")?;
    let token_feat_dim = dim(spec, "token_feat_dim")?;
    let privileged_dim = dim(spec, "privileged_dim")?;
    let action_space_size = dim(spec, "action_space_size")?;
    let static_sem_dim = dim(spec, "static_sem_dim")?;
    let actor_obs_dim = global_feat_dim + num_entity_tokens * token_feat_dim;
    let dims_str = format!(
        "{actor_obs_dim},{num_entity_tokens},{token_feat_dim},{action_space_size},{privileged_dim},{static_sem_dim}"
    );
    let schema_hash = compute_schema_hash(spec);

    let mut s = String::new();
    s.push_str(
        "// Copyright (C) 2026 Piovium Labs\n\
         // SPDX-License-Identifier: AGPL-3.0-or-later\n\
         //\n\
         // AUTO-GENERATED by `cargo xtask codegen` from `schema/model_spec.toml`.\n\
         // DO NOT EDIT BY HAND.\n\n",
    );
    s.push_str(&format!(
        "pub const SCHEMA_VERSION: u32 = {};\n",
        spec.schema_version
    ));
    s.push_str(&format!(
        "pub const SCHEMA_HASH: u64 = {schema_hash:#018x};\n"
    ));
    s.push_str(&format!(
        "pub const ARCH_NAME: &str = \"{}\";\n",
        spec.arch_name
    ));
    s.push_str(&format!(
        "pub const SAFETENSORS_DIMS_STR: &str = \"{dims_str}\";\n\n"
    ));

    for (k, v) in [
        ("VOCAB_SIZE", dim(spec, "vocab_size")?),
        ("DENSE_VOCAB_SIZE", dim(spec, "dense_vocab_size")?),
        ("DENSE_CHAR_ID_BASE", dim(spec, "dense_char_id_base")?),
        ("DENSE_ENTITY_ID_BASE", dim(spec, "dense_entity_id_base")?),
        ("DENSE_SKILL_ID_BASE", dim(spec, "dense_skill_id_base")?),
        ("STATIC_SEM_DIM", static_sem_dim),
        ("GLOBAL_FEAT_DIM", global_feat_dim),
        ("TOKEN_FEAT_DIM", token_feat_dim),
        ("CHAR_EQUIP_SLOTS", dim(spec, "char_equip_slots")?),
        ("PRIVILEGED_DIM", privileged_dim),
        ("ACTION_SPACE_SIZE", action_space_size),
        ("MAX_LEGAL_ACTIONS", dim(spec, "max_legal_actions")?),
        ("EMB_DIM", dim(spec, "emb_dim")?),
        ("PTR_DIM", dim(spec, "ptr_dim")?),
        ("HL_NUM_BINS", dim(spec, "hl_num_bins")?),
        ("HAND_BANK_FEAT_START", dim(spec, "hand_bank_feat_start")?),
        ("HAND_BANK_FEAT_END", dim(spec, "hand_bank_feat_end")?),
    ] {
        s.push_str(&format!("pub const {k}: usize = {v};\n"));
    }

    s.push_str(&format!(
        "\npub const CORE_TOKENS: usize = {core_tokens};\n"
    ));
    s.push_str(&format!(
        "pub const CONTEXT_TOKENS: usize = {context_tokens};\n"
    ));
    s.push_str(&format!(
        "pub const NUM_ENTITY_TOKENS: usize = {num_entity_tokens};\n"
    ));
    s.push_str(&format!(
        "pub const ACTOR_OBS_DIM: usize = {actor_obs_dim};\n"
    ));
    s.push_str(&format!(
        "pub const CRITIC_OBS_DIM: usize = {};\n\n",
        actor_obs_dim + privileged_dim
    ));

    for (slot, start) in &offsets {
        if slot.single {
            s.push_str(&format!(
                "pub const {}_TOK_IDX: usize = {start};\n",
                slot.name
            ));
        } else {
            s.push_str(&format!(
                "pub const {}_TOK_START: usize = {start};\n",
                slot.name
            ));
        }
    }
    s.push('\n');
    for (slot, _) in &offsets {
        if !slot.single {
            s.push_str(&format!(
                "pub const {}_TOK_LEN: usize = {};\n",
                slot.name, slot.len
            ));
        }
    }
    Ok(s)
}

fn render_rust_cli(spec: &ModelSpec) -> String {
    let val_flags: Vec<&SearchFlag> = spec
        .search_flags
        .iter()
        .filter(|f| f.ty != "bool")
        .collect();
    let bool_flags: Vec<&SearchFlag> = spec
        .search_flags
        .iter()
        .filter(|f| f.ty == "bool")
        .collect();

    let mut s = String::new();
    s.push_str(
        "// Copyright (C) 2026 Piovium Labs\n\
         // SPDX-License-Identifier: AGPL-3.0-or-later\n\
         //\n\
         // AUTO-GENERATED by `cargo xtask codegen` from `schema/model_spec.toml`.\n\
         // DO NOT EDIT BY HAND.\n\n\
         use crate::search_nn::{BeliefSearchConfig, MAX_PARTICLES};\n\n",
    );

    let emit_list = |s: &mut String, name: &str, items: &[&SearchFlag], suffix: &str| {
        s.push_str(&format!("pub const {name}: &[&str] = &[\n"));
        for f in items {
            s.push_str(&format!("    \"{}{suffix}\",\n", f.flag));
        }
        s.push_str("];\n\n");
    };
    emit_list(&mut s, "SEARCH_VALUE_FLAGS", &val_flags, "");
    emit_list(&mut s, "SEARCH_BOOL_FLAGS", &bool_flags, "");
    emit_list(&mut s, "SEARCH_VALUE_FLAGS_A", &val_flags, "-a");
    emit_list(&mut s, "SEARCH_VALUE_FLAGS_B", &val_flags, "-b");
    emit_list(&mut s, "SEARCH_BOOL_FLAGS_A", &bool_flags, "-a");
    emit_list(&mut s, "SEARCH_BOOL_FLAGS_B", &bool_flags, "-b");

    s.push_str("pub const SEARCH_USAGE_LINES: &str = \"\\\n");
    for f in &spec.search_flags {
        let arg_hint = match f.ty.as_str() {
            "bool" => "",
            "usize" => " <n>",
            "f32" => " <f32>",
            "string" => " <path>",
            _ => "",
        };
        let label = format!("{}{arg_hint}", f.flag);
        s.push_str(&format!("  {label:<28} {}\\n\\\n", f.help));
    }
    s.push_str("\";\n\n");

    s.push_str(
        "/// Apply a single CLI flag (with optional suffix such as `\"-a\"` or `\"-b\"`) to `BeliefSearchConfig`.\n\
         /// Returns `Ok(true)` if consumed, `Ok(false)` if not a search flag.\n\
         pub fn apply_search_flag(\n    \
             cfg: &mut BeliefSearchConfig,\n    \
             flag: &str,\n    \
             suffix: &str,\n    \
             val: Option<&str>,\n\
         ) -> Result<bool, String> {\n    \
             let base = if suffix.is_empty() {\n        \
                 flag\n    \
             } else if let Some(stripped) = flag.strip_suffix(suffix) {\n        \
                 stripped\n    \
             } else {\n        \
                 return Ok(false);\n    \
             };\n    \
             match base {\n",
    );
    for f in &spec.search_flags {
        match f.ty.as_str() {
            "bool" => {
                s.push_str(&format!("        \"{}\" => {{\n            cfg.{} = true;\n            Ok(true)\n        }}\n", f.flag, f.field));
            }
            "usize" if f.field == "num_worlds" => {
                s.push_str(&format!(
                    "        \"{}\" => {{\n            \
                     let raw = val.ok_or_else(|| format!(\"missing value for {{flag}}\"))?;\n            \
                     let n = raw\n                \
                         .parse::<usize>()\n                \
                         .ok()\n                \
                         .filter(|&n| (1..=MAX_PARTICLES).contains(&n))\n                \
                         .ok_or_else(|| format!(\"invalid {{flag}}: `{{raw}}` (expected 1..={{MAX_PARTICLES}})\"))?;\n            \
                     cfg.num_worlds = n;\n            \
                     Ok(true)\n        }}\n",
                    f.flag
                ));
            }
            "usize" if f.field == "max_considered_actions" => {
                s.push_str(&format!(
                    "        \"{}\" => {{\n            \
                     let raw = val.ok_or_else(|| format!(\"missing value for {{flag}}\"))?;\n            \
                     let n = raw\n                \
                         .parse::<usize>()\n                \
                         .ok()\n                \
                         .filter(|&n| n > 0)\n                \
                         .ok_or_else(|| format!(\"invalid {{flag}}: `{{raw}}`\"))?;\n            \
                     cfg.max_considered_actions = n;\n            \
                     Ok(true)\n        }}\n",
                    f.flag
                ));
            }
            "usize" if f.field == "root_min_keep" => {
                s.push_str(&format!(
                    "        \"{}\" => {{\n            \
                     let raw = val.ok_or_else(|| format!(\"missing value for {{flag}}\"))?;\n            \
                     let n = raw\n                \
                         .parse::<usize>()\n                \
                         .map_err(|_| format!(\"invalid {{flag}}: `{{raw}}`\"))?\n                \
                         .max(2);\n            \
                     cfg.root_min_keep = n;\n            \
                     Ok(true)\n        }}\n",
                    f.flag
                ));
            }
            "usize" => {
                s.push_str(&format!(
                    "        \"{}\" => {{\n            \
                     let raw = val.ok_or_else(|| format!(\"missing value for {{flag}}\"))?;\n            \
                     cfg.{} = raw\n                \
                         .parse::<usize>()\n                \
                         .map_err(|_| format!(\"invalid {{flag}}: `{{raw}}`\"))?;\n            \
                     Ok(true)\n        }}\n",
                    f.flag, f.field
                ));
            }
            "f32" if f.field == "mps_prior_weight" => {
                s.push_str(&format!(
                    "        \"{}\" => {{\n            \
                     let raw = val.ok_or_else(|| format!(\"missing value for {{flag}}\"))?;\n            \
                     let v = raw\n                \
                         .parse::<f32>()\n                \
                         .ok()\n                \
                         .filter(|v| v.is_finite())\n                \
                         .ok_or_else(|| format!(\"invalid {{flag}}: `{{raw}}`\"))?;\n            \
                     cfg.mps_prior_weight = v.clamp(0.0, 1.0);\n            \
                     Ok(true)\n        }}\n",
                    f.flag
                ));
            }
            "f32" if f.field == "opp_tech_floor" => {
                s.push_str(&format!(
                    "        \"{}\" => {{\n            \
                     let raw = val.ok_or_else(|| format!(\"missing value for {{flag}}\"))?;\n            \
                     let v = raw\n                \
                         .parse::<f32>()\n                \
                         .ok()\n                \
                         .filter(|v| v.is_finite())\n                \
                         .ok_or_else(|| format!(\"invalid {{flag}}: `{{raw}}`\"))?;\n            \
                     cfg.opp_tech_floor = v.clamp(0.0, 0.25);\n            \
                     Ok(true)\n        }}\n",
                    f.flag
                ));
            }
            "f32" => {
                s.push_str(&format!(
                    "        \"{}\" => {{\n            \
                     let raw = val.ok_or_else(|| format!(\"missing value for {{flag}}\"))?;\n            \
                     cfg.{} = raw\n                \
                         .parse::<f32>()\n                \
                         .map_err(|_| format!(\"invalid {{flag}}: `{{raw}}`\"))?;\n            \
                     Ok(true)\n        }}\n",
                    f.flag, f.field
                ));
            }
            "string" => {
                s.push_str(&format!(
                    "        \"{}\" => {{\n            \
                     let raw = val.ok_or_else(|| format!(\"missing value for {{flag}}\"))?;\n            \
                     cfg.{} = if raw.is_empty() {{\n                \
                         None\n            \
                     }} else {{\n                \
                         Some(raw.to_string())\n            \
                     }};\n            \
                     Ok(true)\n        }}\n",
                    f.flag, f.field
                ));
            }
            _ => {}
        }
    }
    s.push_str("        _ => Ok(false),\n    }\n}\n\n");

    s.push_str(
        "#[cfg(test)]\n\
         mod tests {\n    \
             use super::*;\n\n    \
             #[test]\n    \
             fn all_search_flags_roundtrip() {\n        \
                 let mut cfg = BeliefSearchConfig::default();\n        \
                 for &f in SEARCH_VALUE_FLAGS {\n            \
                     let v = match f {\n                \
                         \"--search-worlds\" => \"16\",\n                \
                         \"--root-min-keep\" => \"4\",\n                \
                         \"--ood-tail-thresh\" => \"-12.5\",\n                \
                         \"--opp-tech-floor\" => \"0.12\",\n                \
                         \"--mps-prior-weight\" => \"0.35\",\n                \
                         \"--mps-prior-path\" => \"runs/mps_prior_chi8.bin\",\n                \
                         _ => \"3\",\n            \
                     };\n            \
                     assert!(\n                \
                         apply_search_flag(&mut cfg, f, \"\", Some(v)).unwrap(),\n                \
                         \"flag {f}\"\n            \
                     );\n        \
                 }\n        \
                 for &f in SEARCH_BOOL_FLAGS {\n            \
                     assert!(\n                \
                         apply_search_flag(&mut cfg, f, \"\", None).unwrap(),\n                \
                         \"flag {f}\"\n            \
                     );\n        \
                 }\n        \
                 assert_eq!(cfg.num_worlds, 16);\n        \
                 assert_eq!(cfg.sims_per_world, 3);\n        \
                 assert_eq!(cfg.max_considered_actions, 3);\n        \
                 assert_eq!(cfg.root_min_keep, 4);\n        \
                 assert!((cfg.ood_tail_threshold + 12.5).abs() < 1e-6);\n        \
                 assert!(cfg.use_opp_oracle_leaf);\n        \
                 assert!((cfg.opp_burst_tilt - 3.0).abs() < 1e-6);\n        \
                 assert!((cfg.opp_tech_floor - 0.12).abs() < 1e-6);\n        \
                 assert!(cfg.adaptive_budget);\n        \
                 assert!(cfg.belief_hand_order);\n        \
                 assert!(cfg.weight_opp_templates);\n        \
                 assert!(cfg.meucci_ep);\n        \
                 assert!(cfg.rpo_mcts);\n        \
                 assert!((cfg.dro_beta - 3.0).abs() < 1e-6);\n        \
                 assert!(cfg.mg_round_cutoff);\n        \
                 assert!((cfg.na_st_mpc_rho - 3.0).abs() < 1e-6);\n        \
                 assert!((cfg.quantal_eps_pool - 3.0).abs() < 1e-6);\n        \
                 assert!((cfg.mps_prior_weight - 0.35).abs() < 1e-6);\n        \
                 assert!(cfg.public_obs_merge);\n        \
                 assert!(cfg.stratified_roll_crn);\n        \
                 assert!(cfg.use_sym_oracle_leaf);\n        \
                 assert_eq!(\n            \
                     cfg.mps_prior_path.as_deref(),\n            \
                     Some(\"runs/mps_prior_chi8.bin\")\n        \
                 );\n    \
             }\n\
         }\n",
    );
    s
}

fn render_py_schema(spec: &ModelSpec) -> Result<String, String> {
    let (offsets, core_tokens, context_tokens) = compute_token_offsets(spec);
    let num_entity_tokens = core_tokens + context_tokens;
    let global_feat_dim = dim(spec, "global_feat_dim")?;
    let token_feat_dim = dim(spec, "token_feat_dim")?;
    let privileged_dim = dim(spec, "privileged_dim")?;
    let action_space_size = dim(spec, "action_space_size")?;
    let static_sem_dim = dim(spec, "static_sem_dim")?;
    let actor_obs_dim = global_feat_dim + num_entity_tokens * token_feat_dim;
    let dims_str = format!(
        "{actor_obs_dim},{num_entity_tokens},{token_feat_dim},{action_space_size},{privileged_dim},{static_sem_dim}"
    );
    let schema_hash = compute_schema_hash(spec);

    let mut s = String::new();
    s.push_str(
        "# Copyright (C) 2026 Piovium Labs\n\
         # SPDX-License-Identifier: AGPL-3.0-or-later\n\n\
         \"\"\"AUTO-GENERATED by `cargo xtask codegen` from `schema/model_spec.toml`.\n\
         DO NOT EDIT BY HAND.\n\
         \"\"\"\n\n",
    );
    s.push_str(&format!("SCHEMA_VERSION = {}\n", spec.schema_version));
    s.push_str(&format!("SCHEMA_HASH = {schema_hash:#018x}\n"));
    s.push_str(&format!("ARCH_NAME = \"{}\"\n", spec.arch_name));
    s.push_str(&format!("SAFETENSORS_DIMS_STR = \"{dims_str}\"\n\n"));

    for (k, v) in [
        ("VOCAB_SIZE", dim(spec, "vocab_size")?),
        ("DENSE_VOCAB_SIZE", dim(spec, "dense_vocab_size")?),
        ("STATIC_SEM_DIM", static_sem_dim),
        ("GLOBAL_FEAT_DIM", global_feat_dim),
        ("TOKEN_FEAT_DIM", token_feat_dim),
        ("CHAR_EQUIP_SLOTS", dim(spec, "char_equip_slots")?),
        ("PRIVILEGED_DIM", privileged_dim),
        ("ACTION_SPACE_SIZE", action_space_size),
        ("EMB_DIM", dim(spec, "emb_dim")?),
        ("PTR_DIM", dim(spec, "ptr_dim")?),
        ("HL_NUM_BINS", dim(spec, "hl_num_bins")?),
        ("HAND_BANK_FEAT_START", dim(spec, "hand_bank_feat_start")?),
        ("HAND_BANK_FEAT_END", dim(spec, "hand_bank_feat_end")?),
    ] {
        s.push_str(&format!("{k} = {v}\n"));
    }
    s.push_str(&format!(
        "\nCORE_TOKENS = {core_tokens}\nCONTEXT_TOKENS = {context_tokens}\nNUM_ENTITY_TOKENS = {num_entity_tokens}\nACTOR_OBS_DIM = {actor_obs_dim}\n\n"
    ));
    for (slot, start) in &offsets {
        if slot.single {
            s.push_str(&format!("{}_TOK_IDX = {start}\n", slot.name));
        } else {
            s.push_str(&format!("{}_TOK_START = {start}\n", slot.name));
        }
    }
    Ok(s)
}

fn render_ts_schema(spec: &ModelSpec) -> Result<String, String> {
    let schema_hash = compute_schema_hash(spec);
    Ok(format!(
        "// Copyright (C) 2026 Piovium Labs\n\
         // SPDX-License-Identifier: AGPL-3.0-or-later\n\
         //\n\
         // AUTO-GENERATED by `cargo xtask codegen` from `schema/model_spec.toml`.\n\
         // DO NOT EDIT BY HAND.\n\n\
         export const SCHEMA_VERSION = {};\n\
         export const SCHEMA_HASH = \"{schema_hash:#018x}\";\n\
         export const VOCAB_SIZE = {};\n\
         export const STATIC_SEM_DIM = {};\n\
         export const DENSE_CHAR_ID_BASE = {};\n\
         export const DENSE_ENTITY_ID_BASE = {};\n\
         export const DENSE_SKILL_ID_BASE = {};\n\
         export const DENSE_VOCAB_SIZE = {};\n",
        spec.schema_version,
        dim(spec, "vocab_size")?,
        dim(spec, "static_sem_dim")?,
        dim(spec, "dense_char_id_base")?,
        dim(spec, "dense_entity_id_base")?,
        dim(spec, "dense_skill_id_base")?,
        dim(spec, "dense_vocab_size")?,
    ))
}

pub fn run_codegen(root: &Path, args: &[String]) -> Result<(), String> {
    let check_only = match args {
        [] => false,
        [a] if a == "--check" => true,
        _ => return Err("usage: cargo xtask codegen [--check]".to_string()),
    };

    let spec_path = root.join("schema/model_spec.toml");
    let raw = fs::read_to_string(&spec_path)
        .map_err(|e| format!("failed to read {}: {e}", spec_path.display()))?;
    let spec = parse_spec(&raw)?;

    let outputs = [
        (
            "crates/retaim-core/src/generated_schema.rs",
            render_rust_schema(&spec)?,
        ),
        (
            "crates/retaim-search/src/generated_cli.rs",
            render_rust_cli(&spec),
        ),
        ("train/retaim_train/_schema.py", render_py_schema(&spec)?),
        (
            "ts/src/compiler/generated_schema.ts",
            render_ts_schema(&spec)?,
        ),
    ];

    for (rel, content) in outputs {
        let path = root.join(rel);
        if check_only {
            let existing = fs::read_to_string(&path).map_err(|_| {
                format!("generated file missing: {rel} (run `cargo xtask codegen`)")
            })?;
            if existing != content {
                return Err(format!(
                    "generated file out of date: {rel} (run `cargo xtask codegen`)"
                ));
            }
        } else {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create dir for {rel}: {e}"))?;
            }
            fs::write(&path, &content).map_err(|e| format!("failed to write {rel}: {e}"))?;
            println!("[codegen] wrote {rel} ({} bytes)", content.len());
        }
    }
    if check_only {
        println!("[codegen] OK (all 4 generated schema files match schema/model_spec.toml)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::strip_toml_comment;

    #[test]
    fn strip_toml_comment_preserves_hash_inside_quotes() {
        assert_eq!(
            strip_toml_comment(r#"help = "room #1 \"quote #2\"" # trailing comment"#).trim(),
            r#"help = "room #1 \"quote #2\"""#
        );
        assert_eq!(
            strip_toml_comment("key = 42 # comment # nested").trim(),
            "key = 42"
        );
        assert_eq!(strip_toml_comment("  # full comment"), "  ");
    }
}
