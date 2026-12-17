// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// GamingTS (.gts) -> Rust static catalog & card metadata generator.
// Scans `genius-invokation/packages/data/src/**/*.gts` (excluding `old_versions`)
// and emits sorted zero-allocation lookup tables into `crates/retaim-core/src/generated_catalog.rs`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
struct ParsedDef {
    official_id: u32,
    kind: String,
    name: String,
    cost_total: u8,
    hp: i8,
    energy: u8,
}

fn collect_gts_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            if path.file_name().and_then(|n| n.to_str()) == Some("old_versions") {
                continue;
            }
            collect_gts_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("gts") {
            out.push(path);
        }
    }
}

/// Extract brace-balanced `define <kind> { ... }` blocks from a `.gts` source file.
fn parse_gts_file(src: &str, out: &mut BTreeMap<u32, ParsedDef>) {
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        // Skip line comments
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Skip block comments
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
            continue;
        }

        if src[i..].starts_with("define ") {
            let after_define = i + "define ".len();
            let rest = &src[after_define..];
            if let Some(brace_rel) = rest.find('{') {
                let kind = rest[..brace_rel].trim().to_string();
                let valid_kind = matches!(
                    kind.as_str(),
                    "character"
                        | "skill"
                        | "summon"
                        | "status"
                        | "combatStatus"
                        | "equipment"
                        | "eventCard"
                        | "support"
                        | "attachment"
                        | "extension"
                );
                if valid_kind {
                    let block_start = after_define + brace_rel + 1;
                    let mut depth = 1i32;
                    let mut j = block_start;
                    let mut in_str: Option<u8> = None;
                    while j < bytes.len() && depth > 0 {
                        let b = bytes[j];
                        if let Some(q) = in_str {
                            if b == b'\\' {
                                j += 2;
                                continue;
                            }
                            if b == q {
                                in_str = None;
                            }
                        } else {
                            match b {
                                b'"' | b'\'' | b'`' => in_str = Some(b),
                                b'{' => depth += 1,
                                b'}' => depth -= 1,
                                _ => {}
                            }
                        }
                        j += 1;
                    }
                    let body = &src[block_start..j.saturating_sub(1)];
                    if let Some(def) = parse_define_body(&kind, body) {
                        out.insert(def.official_id, def);
                    }
                    i = j;
                    continue;
                }
            }
        }
        i += 1;
    }
}

fn parse_define_body(kind: &str, body: &str) -> Option<ParsedDef> {
    let mut official_id: Option<u32> = None;
    let mut name = String::new();
    let mut cost_total: u8 = 0;
    let mut hp: i8 = 0;
    let mut energy: u8 = 0;

    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.starts_with("//") || line.is_empty() {
            continue;
        }
        // `id 1401 as Fischl;` or `id 303301 as private JueyunGuobaInEffect;`
        if let Some(rest) = line.strip_prefix("id ") {
            let cleaned = rest.trim_end_matches(';').trim();
            let parts: Vec<&str> = cleaned.split_whitespace().collect();
            if parts.len() >= 3 && parts[1] == "as" {
                if let Ok(id_num) = parts[0].parse::<u32>() {
                    official_id = Some(id_num);
                    name = if parts[2] == "private" && parts.len() >= 4 {
                        parts[3].to_string()
                    } else {
                        parts[2].to_string()
                    };
                }
            }
        } else if let Some(rest) = line.strip_prefix("health ") {
            let tok = rest.trim_end_matches(';').trim();
            if let Ok(v) = tok.parse::<i8>() {
                hp = v;
            }
        } else if let Some(rest) = line.strip_prefix("energy ") {
            let tok = rest.trim_end_matches(';').trim();
            if let Ok(v) = tok.parse::<u8>() {
                energy = v;
            }
        } else if let Some(rest) = line.strip_prefix("cost ") {
            // `cost DiceType.Electro, 3;` or `cost DiceType.Energy, 2;`
            let cleaned = rest.trim_end_matches(';').trim();
            let parts: Vec<&str> = cleaned.split(',').map(|s| s.trim()).collect();
            if parts.len() == 2 {
                if let Ok(n) = parts[1].parse::<u8>() {
                    if !parts[0].contains("Energy") && !parts[0].contains("Legend") {
                        cost_total = cost_total.saturating_add(n);
                    }
                }
            }
        }
    }

    let id = official_id?;
    Some(ParsedDef {
        official_id: id,
        kind: kind.to_string(),
        name,
        cost_total,
        hp,
        energy,
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let src_dir = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../genius-invokation/packages/data/src"));
    let out_file = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("crates/retaim-core/src/generated_catalog.rs"));

    let mut files = Vec::new();
    collect_gts_files(&src_dir, &mut files);

    let mut defs = BTreeMap::new();
    for file in &files {
        let content = fs::read_to_string(file).expect("failed to read .gts file");
        parse_gts_file(&content, &mut defs);
    }

    let mut kind_counts: BTreeMap<String, usize> = BTreeMap::new();
    for d in defs.values() {
        *kind_counts.entry(d.kind.clone()).or_default() += 1;
    }

    let mut code = String::with_capacity(defs.len() * 96);
    code.push_str("// Copyright (C) 2026 Piovium Labs\n");
    code.push_str("// SPDX-License-Identifier: AGPL-3.0-or-later\n");
    code.push_str("//\n");
    code.push_str("// AUTO-GENERATED by `retaim-data-gen` from `piovium/genius-invokation` `.gts` sources.\n");
    code.push_str("// Sorted by `official_id` for O(log N) zero-allocation binary search.\n\n");
    code.push_str("use crate::types::OfficialId;\n\n");
    code.push_str("#[derive(Clone, Copy, Debug)]\n");
    code.push_str("pub struct CatalogEntry {\n");
    code.push_str("    pub official_id: OfficialId,\n");
    code.push_str("    pub kind: &'static str,\n");
    code.push_str("    pub name: &'static str,\n");
    code.push_str("    pub cost_total: u8,\n");
    code.push_str("    pub hp: i8,\n");
    code.push_str("    pub energy: u8,\n");
    code.push_str("}\n\n");
    code.push_str("#[inline]\n");
    code.push_str("pub fn lookup_catalog(official_id: OfficialId) -> Option<&'static CatalogEntry> {\n");
    code.push_str("    FULL_CATALOG\n");
    code.push_str("        .binary_search_by_key(&official_id, |e| e.official_id)\n");
    code.push_str("        .ok()\n");
    code.push_str("        .map(|i| &FULL_CATALOG[i])\n");
    code.push_str("}\n\n");
    code.push_str("#[inline]\n");
    code.push_str("pub fn lookup_catalog_idx(official_id: OfficialId) -> Option<usize> {\n");
    code.push_str("    FULL_CATALOG\n");
    code.push_str("        .binary_search_by_key(&official_id, |e| e.official_id)\n");
    code.push_str("        .ok()\n");
    code.push_str("}\n\n");
    code.push_str("pub static FULL_CATALOG: &[CatalogEntry] = &[\n");

    for d in defs.values() {
        let escaped_name = d.name.replace('"', "");
        code.push_str(&format!(
            "    CatalogEntry {{ official_id: {}, kind: \"{}\", name: \"{}\", cost_total: {}, hp: {}, energy: {} }},\n",
            d.official_id, d.kind, escaped_name, d.cost_total, d.hp, d.energy
        ));
    }
    code.push_str("];\n");

    fs::write(&out_file, code).expect("failed to write generated_catalog.rs");
    println!(
        "Parsed {} .gts files -> {} unique definitions written to {}",
        files.len(),
        defs.len(),
        out_file.display()
    );
    for (k, v) in kind_counts {
        println!("  {k:<14}: {v}");
    }
}
