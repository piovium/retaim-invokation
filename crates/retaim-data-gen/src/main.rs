// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Full GamingTS (.gts) -> Executable Rust `Registry` transpiler.
// Scans `genius-invokation/packages/data/src/**/*.gts` (excluding `old_versions`)
// and emits `crates/retaim-core/src/generated_registry.rs` (`FULL_REGISTRY` covering
// all 157 characters, 612 skills, 112 summons, 502 statuses, and 640 action cards).

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
struct RawBlock {
    file_idx: usize,
    kind: String,
    official_id: u32,
    name: String,
    body: String,
}

#[derive(Debug, Clone, Default)]
struct ParsedCost {
    elem_type: String,
    elem_count: u8,
    aligned: u8,
    void: u8,
    energy: u8,
    legend: u8,
}

impl ParsedCost {
    fn to_rust(&self) -> String {
        let et = if self.elem_type.is_empty() {
            "DiceType::Unspecified"
        } else {
            &self.elem_type
        };
        format!(
            "DiceCost {{ elem_type: {}, elem_count: {}, aligned: {}, void: {}, energy: {}, legend: {} }}",
            et, self.elem_count, self.aligned, self.void, self.energy, self.legend
        )
    }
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

fn strip_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let mut in_str: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_str {
            out.push(b);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i]);
            } else if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push(b'\n');
                }
                i += 1;
            }
            i += 2;
            continue;
        }
        if matches!(b, b'"' | b'\'' | b'`') {
            in_str = Some(b);
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out).expect("valid UTF-8 after comment stripping")
}

fn find_matching_brace(src: &str, open_brace_idx: usize) -> usize {
    let bytes = src.as_bytes();
    let mut depth = 1i32;
    let mut j = open_brace_idx + 1;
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
    j.saturating_sub(1)
}

fn extract_blocks(file_idx: usize, src: &str, out: &mut Vec<RawBlock>) {
    let clean = strip_comments(src);
    let bytes = clean.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'd' && clean[i..].starts_with("define ") {
            let after = i + "define ".len();
            if let Some(brace_rel) = clean[after..].find('{') {
                let kind = clean[after..after + brace_rel].trim().to_string();
                let valid = matches!(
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
                if valid {
                    let open_idx = after + brace_rel;
                    let close_idx = find_matching_brace(&clean, open_idx);
                    let body = clean[open_idx + 1..close_idx].to_string();
                    if let Some((official_id, name)) = extract_id_name(&body) {
                        out.push(RawBlock {
                            file_idx,
                            kind,
                            official_id,
                            name,
                            body,
                        });
                    }
                    i = close_idx + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
}

fn extract_id_name(body: &str) -> Option<(u32, String)> {
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("id ") {
            let cleaned = rest.trim_end_matches(';').trim();
            let parts: Vec<&str> = cleaned.split_whitespace().collect();
            if parts.len() >= 3
                && parts[1] == "as"
                && let Ok(id_num) = parts[0].parse::<u32>()
            {
                let name = if parts[2] == "private" && parts.len() >= 4 {
                    parts[3].to_string()
                } else {
                    parts[2].to_string()
                };
                return Some((id_num, name));
            }
            if parts.len() == 1
                && let Ok(id_num) = parts[0].parse::<u32>()
            {
                return Some((id_num, format!("Def{id_num}")));
            }
        }
    }
    None
}

/// Extract a potentially multi-line semicolon-terminated directive value (e.g. `skills A,\n  B,\n  C;`).
fn extract_directive<'a>(body: &'a str, keyword: &str) -> Option<&'a str> {
    let bytes = body.as_bytes();
    let kw_bytes = keyword.as_bytes();
    let mut i = 0;
    let mut depth = 0i32;
    while i < bytes.len() {
        if depth == 0 && body[i..].starts_with(keyword) {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let after_pos = i + kw_bytes.len();
            let next_ok = after_pos < bytes.len() && bytes[after_pos].is_ascii_whitespace();
            if prev_ok && next_ok {
                let start = after_pos;
                if let Some(semi_rel) = body[start..].find(';') {
                    return Some(body[start..start + semi_rel].trim());
                }
            }
        }
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    None
}

fn has_standalone_directive(body: &str, keyword: &str) -> bool {
    let mut depth = 0i32;
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if depth == 0 && line == format!("{keyword};") {
            return true;
        }
        for ch in line.bytes() {
            match ch {
                b'{' => depth += 1,
                b'}' => depth -= 1,
                _ => {}
            }
        }
    }
    false
}

fn has_tag(body: &str, tag: &str) -> bool {
    extract_directive(body, "tags")
        .map(|s| {
            s.split(|c: char| c == ',' || c.is_whitespace())
                .any(|tok| tok == tag)
        })
        .unwrap_or(false)
}

fn parse_cost(body: &str) -> ParsedCost {
    let mut c = ParsedCost::default();
    let mut depth = 0i32;
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if depth == 0 {
            if line == "legend;" {
                c.legend = 1;
            } else if let Some(rest) = line.strip_prefix("cost ") {
                let cleaned = rest.trim_end_matches(';').trim();
                let parts: Vec<&str> = cleaned.split(',').map(|s| s.trim()).collect();
                if parts.len() == 2
                    && let Ok(n) = parts[1].parse::<u8>()
                {
                    match parts[0] {
                        "DiceType.Cryo" => {
                            c.elem_type = "DiceType::Cryo".into();
                            c.elem_count = n;
                        }
                        "DiceType.Hydro" => {
                            c.elem_type = "DiceType::Hydro".into();
                            c.elem_count = n;
                        }
                        "DiceType.Pyro" => {
                            c.elem_type = "DiceType::Pyro".into();
                            c.elem_count = n;
                        }
                        "DiceType.Electro" => {
                            c.elem_type = "DiceType::Electro".into();
                            c.elem_count = n;
                        }
                        "DiceType.Anemo" => {
                            c.elem_type = "DiceType::Anemo".into();
                            c.elem_count = n;
                        }
                        "DiceType.Geo" => {
                            c.elem_type = "DiceType::Geo".into();
                            c.elem_count = n;
                        }
                        "DiceType.Dendro" => {
                            c.elem_type = "DiceType::Dendro".into();
                            c.elem_count = n;
                        }
                        "DiceType.Aligned" => c.aligned = n,
                        "DiceType.Void" => c.void = n,
                        "DiceType.Energy" | "DiceType.SpecialEnergy" => c.energy = n,
                        "DiceType.Legend" => c.legend = n,
                        _ => {}
                    }
                }
            }
        }
        for ch in line.bytes() {
            match ch {
                b'{' => depth += 1,
                b'}' => depth -= 1,
                _ => {}
            }
        }
    }
    if has_tag(body, "legend") && c.legend == 0 {
        c.legend = 1;
    }
    c
}

/// Extract named event hooks (`on <ev> { ... }` or `once <ev> { ... }`) at brace depth 0 of `body`.
fn extract_hooks(body: &str) -> Vec<(bool, String, String)> {
    let mut hooks = Vec::new();
    let bytes = body.as_bytes();
    let mut i = 0;
    let mut depth = 0i32;
    while i < bytes.len() {
        if depth == 0 {
            let (is_once, prefix_len) = if body[i..].starts_with("once ") {
                (true, 5)
            } else if body[i..].starts_with("on ") {
                (false, 3)
            } else {
                (false, 0)
            };
            if prefix_len > 0 {
                let after = i + prefix_len;
                if let Some(brace_rel) = body[after..].find('{') {
                    let ev_name = body[after..after + brace_rel].trim().to_string();
                    if !ev_name.is_empty()
                        && ev_name
                            .chars()
                            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
                    {
                        let open_idx = after + brace_rel;
                        let close_idx = find_matching_brace(body, open_idx);
                        let hook_body = body[open_idx + 1..close_idx].to_string();
                        hooks.push((is_once, ev_name, hook_body));
                        i = close_idx + 1;
                        continue;
                    }
                }
            }
        }
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    hooks
}

fn parse_damage_type(tok: &str) -> Option<&'static str> {
    match tok.trim() {
        "DamageType.Physical" => Some("DamageType::Physical"),
        "DamageType.Cryo" => Some("DamageType::Cryo"),
        "DamageType.Hydro" => Some("DamageType::Hydro"),
        "DamageType.Pyro" => Some("DamageType::Pyro"),
        "DamageType.Electro" => Some("DamageType::Electro"),
        "DamageType.Anemo" => Some("DamageType::Anemo"),
        "DamageType.Geo" => Some("DamageType::Geo"),
        "DamageType.Dendro" => Some("DamageType::Dendro"),
        "DamageType.Piercing" => Some("DamageType::Piercing"),
        _ => None,
    }
}

fn parse_dice_type(tok: &str) -> &'static str {
    match tok.trim() {
        "DiceType.Cryo" => "DiceType::Cryo",
        "DiceType.Hydro" => "DiceType::Hydro",
        "DiceType.Pyro" => "DiceType::Pyro",
        "DiceType.Electro" => "DiceType::Electro",
        "DiceType.Anemo" => "DiceType::Anemo",
        "DiceType.Geo" => "DiceType::Geo",
        "DiceType.Dendro" => "DiceType::Dendro",
        "DiceType.Omni" => "DiceType::Omni",
        _ => "DiceType::Unspecified",
    }
}

fn parse_first_int(s: &str) -> Option<i32> {
    let trimmed = s.trim();
    if let Ok(v) = trimmed.parse::<i32>() {
        return Some(v);
    }
    let digits: String = trimmed
        .chars()
        .skip_while(|c| !c.is_ascii_digit() && *c != '-')
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    digits.parse::<i32>().ok()
}

fn resolve_sym(
    file_idx: usize,
    ident: &str,
    local_syms: &HashMap<(usize, String), u32>,
    global_syms: &HashMap<String, u32>,
) -> Option<u32> {
    let clean = ident.trim().trim_end_matches(';');
    if let Ok(num) = clean.parse::<u32>() {
        return Some(num);
    }
    local_syms
        .get(&(file_idx, clean.to_string()))
        .or_else(|| global_syms.get(clean))
        .copied()
}

/// Split top-level comma-separated call arguments respecting nested parentheses.
fn split_args(arg_str: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in arg_str.chars() {
        match ch {
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => {
                args.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        args.push(cur.trim().to_string());
    }
    args
}

struct DenseIndices {
    characters: HashMap<u32, u16>,
    skills: HashMap<u32, u16>,
    cards: HashMap<u32, u16>,
    summons: HashMap<u32, u16>,
    statuses: HashMap<u32, u16>,
}

/// Strip non-default conditional branches before static `EffectOp` extraction:
/// - `if (...) { A } else { B }` -> keeps only the default `else` branch `B` (preventing double-damage / double-summon).
/// - `if (cond) { A }` (no `else`) where `cond` is talent/count/hp-gated -> drops `A` so base skills don't fire conditional upgrades.
fn select_default_branches(code: &str) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut i = 0;

    while i < bytes.len() {
        let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if prev_ok && code[i..].starts_with("if") {
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'(' {
                let cond_start = j + 1;
                let mut pdepth = 1i32;
                let mut k = cond_start;
                while k < bytes.len() && pdepth > 0 {
                    match bytes[k] {
                        b'(' => pdepth += 1,
                        b')' => pdepth -= 1,
                        _ => {}
                    }
                    k += 1;
                }
                if pdepth == 0 {
                    let cond = &code[cond_start..k - 1];
                    let mut m = k;
                    while m < bytes.len() && bytes[m].is_ascii_whitespace() {
                        m += 1;
                    }
                    if m < bytes.len() && bytes[m] == b'{' {
                        let then_close = find_matching_brace(code, m);
                        let then_body = &code[m + 1..then_close];

                        let mut cur_end = then_close + 1;
                        let mut final_else: Option<&str> = None;
                        let mut has_else = false;

                        loop {
                            let mut epos = cur_end;
                            while epos < bytes.len() && bytes[epos].is_ascii_whitespace() {
                                epos += 1;
                            }
                            if !code[epos..].starts_with("else") {
                                break;
                            }
                            let after_else = epos + 4;
                            if after_else < bytes.len()
                                && (bytes[after_else].is_ascii_alphanumeric()
                                    || bytes[after_else] == b'_')
                            {
                                break;
                            }
                            has_else = true;
                            let mut n = after_else;
                            while n < bytes.len() && bytes[n].is_ascii_whitespace() {
                                n += 1;
                            }
                            if code[n..].starts_with("if") {
                                let mut p = n + 2;
                                while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                                    p += 1;
                                }
                                if p < bytes.len() && bytes[p] == b'(' {
                                    let mut pd = 1i32;
                                    p += 1;
                                    while p < bytes.len() && pd > 0 {
                                        match bytes[p] {
                                            b'(' => pd += 1,
                                            b')' => pd -= 1,
                                            _ => {}
                                        }
                                        p += 1;
                                    }
                                    while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                                        p += 1;
                                    }
                                    if p < bytes.len() && bytes[p] == b'{' {
                                        let close = find_matching_brace(code, p);
                                        cur_end = close + 1;
                                        continue;
                                    }
                                }
                                break;
                            } else if n < bytes.len() && bytes[n] == b'{' {
                                let close = find_matching_brace(code, n);
                                final_else = Some(&code[n + 1..close]);
                                cur_end = close + 1;
                                break;
                            } else {
                                break;
                            }
                        }

                        if has_else {
                            if let Some(ebody) = final_else {
                                out.push_str(&select_default_branches(ebody));
                            }
                            i = cur_end;
                            continue;
                        } else {
                            let is_gated = cond.contains("hasEquipment")
                                || (cond.contains("countOfSkill")
                                    && !cond.contains("countOfSkill() === 0"))
                                || cond.contains("health <=")
                                || cond.contains("hasStatus")
                                || cond.contains("hasCenterOfAttention")
                                || cond.contains("query($.my.summon")
                                || cond.contains("queryAll($.my.hand")
                                || cond.contains("exp >=")
                                || cond.contains("energy === 0")
                                || cond.contains("talent &&");
                            if !is_gated {
                                out.push_str(&select_default_branches(then_body));
                            }
                            i = then_close + 1;
                            continue;
                        }
                    }
                }
            }
        }
        let ch = code[i..].chars().next().expect("valid UTF-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Merge two `event_mask::*` expressions cleanly without duplicates or redundant `event_mask::NONE`.
fn merge_mask(base: &str, extra: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for src in [base, extra] {
        for tok in src.split('|').map(str::trim) {
            if !tok.is_empty() && tok != "event_mask::NONE" && !parts.contains(&tok) {
                parts.push(tok);
            }
        }
    }
    if parts.is_empty() {
        "event_mask::NONE".to_string()
    } else {
        parts.join(" | ")
    }
}

/// Extract declarative `EffectOp` list with pre-resolved dense `DefIdx` (O(1) runtime lookup).
fn extract_ops(
    file_idx: usize,
    raw_code: &str,
    local_syms: &HashMap<(usize, String), u32>,
    global_syms: &HashMap<String, u32>,
    dense: &DenseIndices,
) -> Vec<String> {
    let cleaned = select_default_branches(raw_code);
    let code = cleaned.as_str();
    let mut ops = Vec::new();
    let bytes = code.as_bytes();
    let mut search_from = 0usize;
    while search_from < bytes.len() {
        let Some(rel_colon) = code[search_from..].find(':') else {
            break;
        };
        let pos = search_from + rel_colon;
        let after = &code[pos + 1..];
        if after.starts_with("e.")
            || after.starts_with("self.")
            || after.starts_with('(')
            || after.starts_with('{')
            || after.starts_with(':')
        {
            search_from = pos + 1;
            continue;
        }
        // Read identifier right after `:`
        let ident_len = after
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        if ident_len == 0 || !after[ident_len..].starts_with('(') {
            search_from = pos + 1;
            continue;
        }
        let op_name = &after[..ident_len];
        let args_start = pos + 1 + ident_len + 1;
        let mut pdepth = 1i32;
        let mut k = args_start;
        while k < bytes.len() && pdepth > 0 {
            if bytes[k] == b'(' {
                pdepth += 1;
            } else if bytes[k] == b')' {
                pdepth -= 1;
            }
            k += 1;
        }
        if pdepth != 0 || k <= args_start {
            search_from = args_start;
            continue;
        }
        let args_str = &code[args_start..k - 1];
        let args = split_args(args_str);
        search_from = k;

        match op_name {
            "damage" if args.len() >= 2 => {
                let resolved_val = parse_first_int(&args[1]).or_else(|| {
                    let var = args[1].trim();
                    if var.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                        let decl = format!("const {var} =");
                        code.find(&decl)
                            .and_then(|p| parse_first_int(&code[p + decl.len()..]))
                    } else {
                        None
                    }
                });
                if args[0].trim() == "DamageType.Heal"
                    && let Some(val) = resolved_val
                {
                    let v = val.clamp(1, 20) as i8;
                    let is_standby = args.get(2).is_some_and(|t| t.contains("standby"));
                    let is_most_injured = args.get(2).is_some_and(|t| t.contains("myMostInjured"));
                    let is_all = args
                        .get(2)
                        .is_some_and(|t| t.contains(".all") || t.contains("character"));
                    if is_standby {
                        ops.push(format!("EffectOp::HealStandby {{ value: {v} }}"));
                    } else if is_most_injured {
                        ops.push(format!("EffectOp::HealMostInjured {{ value: {v} }}"));
                    } else if is_all {
                        ops.push(format!("EffectOp::HealAllMy {{ value: {v} }}"));
                    } else {
                        ops.push(format!("EffectOp::HealTarget {{ value: {v} }}"));
                    }
                } else if let (Some(dt), Some(val)) = (parse_damage_type(&args[0]), resolved_val) {
                    let v = val.clamp(0, 30) as i8;
                    let is_self = args.get(2).is_some_and(|t| {
                        (t.contains(":self") || t.contains("$.my.active"))
                            && !t.contains("$.opp")
                            && !t.contains("recentOppFrom")
                    });
                    let is_standby = args.get(2).is_some_and(|t| t.contains("standby"));
                    let is_opp_next = args.get(2).is_some_and(|t| t.contains("$.opp.next"));
                    let is_opp_all = args.get(2).is_some_and(|t| t.contains("$.opp.character"));
                    if is_self {
                        if dt == "DamageType::Piercing" {
                            let min_hp = raw_code
                                .find("health >=")
                                .and_then(|p| parse_first_int(&raw_code[p + 9..]))
                                .unwrap_or(0)
                                .clamp(0, 20) as i8;
                            ops.push(format!(
                                "EffectOp::SelfDamage {{ value: {v}, min_hp: {min_hp} }}"
                            ));
                        } else {
                            ops.push(format!(
                                "EffectOp::DamageSelfActive {{ dmg_type: {dt}, value: {v} }}"
                            ));
                        }
                    } else if is_standby {
                        ops.push(format!(
                            "EffectOp::DamageOppStandby {{ dmg_type: {dt}, value: {v} }}"
                        ));
                    } else if is_opp_next {
                        ops.push(format!(
                            "EffectOp::DamageOppNext {{ dmg_type: {dt}, value: {v} }}"
                        ));
                    } else if is_opp_all {
                        ops.push(format!(
                            "EffectOp::DamageActive {{ dmg_type: {dt}, value: {v} }}"
                        ));
                        ops.push(format!(
                            "EffectOp::DamageOppStandby {{ dmg_type: {dt}, value: {v} }}"
                        ));
                    } else {
                        ops.push(format!(
                            "EffectOp::DamageActive {{ dmg_type: {dt}, value: {v} }}"
                        ));
                    }
                }
            }
            "heal" if !args.is_empty() => {
                if let Some(val) = parse_first_int(&args[0]) {
                    let v = val.clamp(1, 20) as i8;
                    let is_standby = args.get(1).is_some_and(|t| t.contains("standby"));
                    let is_most_injured = args.get(1).is_some_and(|t| t.contains("myMostInjured"));
                    let is_all = args
                        .get(1)
                        .is_some_and(|t| t.contains(".all") || t.contains("character"));
                    if is_standby {
                        ops.push(format!("EffectOp::HealStandby {{ value: {v} }}"));
                    } else if is_most_injured {
                        ops.push(format!("EffectOp::HealMostInjured {{ value: {v} }}"));
                    } else if is_all {
                        ops.push(format!("EffectOp::HealAllMy {{ value: {v} }}"));
                    } else {
                        ops.push(format!("EffectOp::HealTarget {{ value: {v} }}"));
                    }
                }
            }
            "drawCards" if !args.is_empty() => {
                let is_opp = args.get(1).is_some_and(|opt| opt.contains("\"opp\""));
                if args[0].contains("4 -") {
                    let both = raw_code.contains("\"opp\"");
                    if !ops.iter().any(|o| o.starts_with("EffectOp::DrawUpTo")) {
                        ops.push(format!(
                            "EffectOp::DrawUpTo {{ target: 4, both_players: {both} }}"
                        ));
                    }
                } else if let Some(val) = parse_first_int(&args[0]) {
                    let v = val.clamp(1, 5) as u8;
                    let filter = args.get(1).and_then(|opt| {
                        if opt.contains("\"food\"") {
                            Some("DrawFilter::Food")
                        } else if opt.contains("\"weapon\"") {
                            Some("DrawFilter::Weapon")
                        } else if opt.contains("\"artifact\"") {
                            Some("DrawFilter::Artifact")
                        } else if opt.contains("\"talent\"") {
                            Some("DrawFilter::Talent")
                        } else if opt.contains("\"technique\"") {
                            Some("DrawFilter::Technique")
                        } else if opt.contains("\"place\"") {
                            Some("DrawFilter::Place")
                        } else {
                            None
                        }
                    });
                    let def_filter = args.get(1).and_then(|opt| {
                        let pos = opt.find("withDefinition:")?;
                        let sym: String = opt[pos + "withDefinition:".len()..]
                            .trim_start()
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect();
                        let cid = resolve_sym(file_idx, &sym, local_syms, global_syms)?;
                        dense.cards.get(&cid).copied()
                    });
                    if is_opp {
                        ops.push(format!("EffectOp::DrawOppCards {{ count: {v} }}"));
                    } else if let Some(cidx) = def_filter {
                        ops.push(format!(
                            "EffectOp::DrawByDef {{ count: {v}, card_idx: {cidx} }}"
                        ));
                    } else if let Some(f) = filter {
                        ops.push(format!(
                            "EffectOp::DrawFiltered {{ count: {v}, filter: {f} }}"
                        ));
                    } else {
                        ops.push(format!("EffectOp::DrawCards {{ count: {v} }}"));
                    }
                }
            }
            "generateDice" if args.len() >= 2 => {
                let dt = parse_dice_type(&args[0]);
                if let Some(val) = parse_first_int(&args[1]) {
                    let v = val.clamp(1, 8) as u8;
                    ops.push(format!(
                        "EffectOp::GenerateDice {{ dice_type: {dt}, count: {v} }}"
                    ));
                }
            }
            "gainEnergy" if !args.is_empty() => {
                if let Some(val) = parse_first_int(&args[0]) {
                    let v = val.clamp(1, 4) as u8;
                    let is_first_not_full = args
                        .get(1)
                        .is_some_and(|t| t.contains("myFirstEnergyNotFull"));
                    let is_one_standby = args
                        .get(1)
                        .is_some_and(|t| t.contains("standby") && t.contains("limit(1)"));
                    let is_standby = args
                        .get(1)
                        .is_some_and(|t| t.contains("exclude(:self)") || t.contains("standby"));
                    if is_first_not_full {
                        ops.push(format!("EffectOp::GainFirstNotFullEnergy {{ value: {v} }}"));
                    } else if is_one_standby {
                        ops.push(format!("EffectOp::GainOneStandbyEnergy {{ value: {v} }}"));
                    } else if is_standby {
                        ops.push(format!("EffectOp::GainStandbyEnergy {{ value: {v} }}"));
                    } else {
                        ops.push(format!("EffectOp::GainEnergy {{ value: {v} }}"));
                    }
                }
            }
            "summon" if !args.is_empty() => {
                if let Some(sid) = resolve_sym(file_idx, &args[0], local_syms, global_syms)
                    && let Some(&idx) = dense.summons.get(&sid)
                {
                    let on_opp = args.get(1).is_some_and(|t| t.contains("opp"));
                    ops.push(format!(
                        "EffectOp::CreateSummon {{ summon_idx: {idx}, on_opp: {on_opp} }}"
                    ));
                }
            }
            "combatStatus" if !args.is_empty() => {
                if let Some(sid) = resolve_sym(file_idx, &args[0], local_syms, global_syms)
                    && let Some(&idx) = dense.statuses.get(&sid)
                {
                    if sid == 203
                        && let Some(opt) = args.get(2)
                        && let Some(sp) = opt.find("shield:")
                        && let Some(v) = parse_first_int(&opt[sp + 7..])
                    {
                        ops.push(format!(
                            "EffectOp::GainShield {{ value: {} }}",
                            v.clamp(1, 8)
                        ));
                    } else if args.get(1).is_some_and(|t| t.contains("opp")) {
                        ops.push(format!(
                            "EffectOp::AddOppCombatStatus {{ status_idx: {idx} }}"
                        ));
                    } else {
                        let repeat = args
                            .get(2)
                            .and_then(|opt| {
                                opt.find("shield:")
                                    .and_then(|sp| parse_first_int(&opt[sp + 7..]))
                                    .or_else(|| {
                                        opt.find("usage:")
                                            .and_then(|sp| parse_first_int(&opt[sp + 6..]))
                                    })
                            })
                            .unwrap_or(1)
                            .clamp(1, 6);
                        for _ in 0..repeat {
                            ops.push(format!("EffectOp::AddCombatStatus {{ status_idx: {idx} }}"));
                        }
                    }
                }
            }
            "characterStatus" if !args.is_empty() => {
                if let Some(sid) = resolve_sym(file_idx, &args[0], local_syms, global_syms)
                    && let Some(&idx) = dense.statuses.get(&sid)
                {
                    let on_opp = args.get(1).is_some_and(|t| t.contains("$.opp"));
                    let repeat = args
                        .get(2)
                        .and_then(|opt| {
                            opt.find("shield:")
                                .and_then(|sp| parse_first_int(&opt[sp + 7..]))
                                .or_else(|| {
                                    opt.find("usage:")
                                        .and_then(|sp| parse_first_int(&opt[sp + 6..]))
                                })
                        })
                        .unwrap_or(1)
                        .clamp(1, 8);
                    for _ in 0..repeat {
                        ops.push(format!(
                            "EffectOp::AddCharStatus {{ status_idx: {idx}, on_opp: {on_opp} }}"
                        ));
                    }
                }
            }
            "createHandCard" if !args.is_empty() => {
                if let Some(cid) = resolve_sym(file_idx, &args[0], local_syms, global_syms)
                    && let Some(&idx) = dense.cards.get(&cid)
                {
                    ops.push(format!("EffectOp::CreateHandCard {{ card_idx: {idx} }}"));
                }
            }
            "createPileCards" if args.len() >= 2 => {
                if let Some(cid) = resolve_sym(file_idx, &args[0], local_syms, global_syms)
                    && let Some(&idx) = dense.cards.get(&cid)
                    && let Some(val) = parse_first_int(&args[1])
                {
                    let cnt = val.clamp(1, 10) as u8;
                    let on_opp = args.get(3).is_some_and(|t| t.contains("opp"));
                    ops.push(format!(
                        "EffectOp::CreatePileCards {{ card_idx: {idx}, count: {cnt}, on_opp: {on_opp} }}"
                    ));
                }
            }
            "selectAndCreateHandCard" if !args.is_empty() => {
                let inner = args[0].trim().trim_start_matches('[').trim_end_matches(']');
                if let Some(first_sym) = inner.split(',').map(str::trim).find(|s| !s.is_empty())
                    && let Some(cid) = resolve_sym(file_idx, first_sym, local_syms, global_syms)
                    && let Some(&idx) = dense.cards.get(&cid)
                {
                    ops.push(format!("EffectOp::CreateHandCard {{ card_idx: {idx} }}"));
                }
            }
            "createEntity" if args.len() >= 2 => {
                if args[0].contains("\"support\"")
                    && let Some(cid) = resolve_sym(file_idx, &args[1], local_syms, global_syms)
                    && let Some(&idx) = dense.cards.get(&cid)
                {
                    let on_opp = args
                        .get(2)
                        .is_some_and(|t| t.contains("opp") || t.contains("flip("));
                    ops.push(format!(
                        "EffectOp::CreateSupport {{ card_idx: {idx}, on_opp: {on_opp} }}"
                    ));
                }
            }
            "gainNightsoul" => {
                if let Some(sid) =
                    resolve_sym(file_idx, "NightsoulsBlessing", local_syms, global_syms)
                    && let Some(&idx) = dense.statuses.get(&sid)
                {
                    ops.push(format!(
                        "EffectOp::AddCharStatus {{ status_idx: {idx}, on_opp: false }}"
                    ));
                }
            }
            "adventure" => {
                ops.push("EffectOp::Adventure".into());
            }
            "support" if !args.is_empty() => {
                if let Some(cid) = resolve_sym(file_idx, &args[0], local_syms, global_syms)
                    && let Some(&idx) = dense.cards.get(&cid)
                {
                    let on_opp = args.get(1).is_some_and(|t| t.contains("opp"));
                    ops.push(format!(
                        "EffectOp::CreateSupport {{ card_idx: {idx}, on_opp: {on_opp} }}"
                    ));
                }
            }
            "discardMaxCostHands" if !args.is_empty() => {
                if let Some(val) = parse_first_int(&args[0]) {
                    let v = val.clamp(1, 10) as u8;
                    ops.push(format!("EffectOp::DiscardHighestHand {{ count: {v} }}"));
                }
            }
            "discard" if !args.is_empty() => {
                if raw_code.contains("player.hands.toSorted") {
                    ops.push("EffectOp::DiscardHighestHand { count: 255 }".into());
                }
            }
            "undrawCards" if !args.is_empty() => {
                ops.push("EffectOp::UndrawHighestHand { count: 1 }".into());
            }
            "useSkill" if !args.is_empty() => {
                if let Some(skid) = resolve_sym(file_idx, &args[0], local_syms, global_syms)
                    && let Some(&idx) = dense.skills.get(&skid)
                {
                    ops.push(format!("EffectOp::TriggerSkill {{ skill_idx: {idx} }}"));
                }
            }
            "apply" if !args.is_empty() => {
                if let Some(dt) = parse_damage_type(&args[0]) {
                    let on_opp = args.get(1).is_some_and(|t| t.contains("$.opp"));
                    ops.push(format!(
                        "EffectOp::ApplyAura {{ dmg_type: {dt}, on_opp: {on_opp} }}"
                    ));
                }
            }
            "switchActive" => {
                let is_opp = args.first().is_some_and(|a| a.contains("opp"));
                if is_opp {
                    let prev = args.first().is_some_and(|a| a.contains(".prev"));
                    ops.push(format!("EffectOp::ForceSwitchOpp {{ prev: {prev} }}"));
                } else {
                    ops.push("EffectOp::SwitchNextMyChar".into());
                }
            }
            "increaseMaxHealth" if !args.is_empty() => {
                if let Some(val) = parse_first_int(&args[0]) {
                    let v = val.clamp(1, 10) as i8;
                    ops.push(format!("EffectOp::IncreaseMaxHp {{ value: {v} }}"));
                }
            }
            _ => {}
        }
    }
    // Also detect method-chained ops such as `:query($.my.active)?.gainEnergy(1)` or `?.addVariable("shield", 1)`
    if code.contains(".loseEnergy(")
        && code.contains(".gainEnergy(")
        && !code.contains("$.opp.active")
    {
        ops.push("EffectOp::TransferStandbyEnergy".into());
    } else if let Some(pos) = code.find("?.gainEnergy(")
        && let Some(val) = parse_first_int(&code[pos + 13..])
    {
        let v = val.clamp(1, 4) as u8;
        ops.push(format!("EffectOp::GainEnergy {{ value: {v} }}"));
    }
    if let Some(pos) = code.find("addVariable(\"shield\",")
        && let Some(val) = parse_first_int(&code[pos + 21..])
    {
        let v = val.clamp(1, 5) as i8;
        ops.push(format!(
            "EffectOp::AddShieldToCombatStatus {{ value: {v} }}"
        ));
    }
    ops
}

fn parse_usage(code: &str) -> (u8, u8) {
    // Returns (total_usage, per_round_limit)
    let mut usage = 0u8;
    let mut per_round = 0u8;
    for raw_line in code.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("usage ") {
            let cleaned = rest.trim_end_matches(';').trim();
            if cleaned.starts_with("perRound") {
                let parts: Vec<&str> = cleaned.split(',').collect();
                if let Some(p) = parts.get(1).and_then(|s| parse_first_int(s)) {
                    per_round = p.clamp(1, 10) as u8;
                }
            } else if let Some(u) = parse_first_int(cleaned) {
                usage = u.clamp(1, 20) as u8;
            }
        }
    }
    (usage, per_round)
}

fn parse_damage_elem_mask(code: &str) -> u16 {
    let mut emask = 0u16;
    for (pat, bit) in [
        ("DamageType.Physical", 1u16 << 0),
        ("DamageType.Cryo", 1u16 << 1),
        ("DamageType.Hydro", 1u16 << 2),
        ("DamageType.Pyro", 1u16 << 3),
        ("DamageType.Electro", 1u16 << 4),
        ("DamageType.Anemo", 1u16 << 5),
        ("DamageType.Geo", 1u16 << 6),
        ("DamageType.Dendro", 1u16 << 7),
    ] {
        if code.contains(pat) {
            emask |= bit;
        }
    }
    emask
}

fn parse_skill_filter(code: &str) -> &'static str {
    if code.contains("\"normal\"") {
        "Some(SkillType::Normal)"
    } else if code.contains("\"elemental\"") {
        "Some(SkillType::Elemental)"
    } else if code.contains("\"burst\"") {
        "Some(SkillType::Burst)"
    } else {
        "None"
    }
}

fn parse_char_tags(body: &str) -> (&'static str, u32) {
    let mut elem = "DiceType::Pyro";
    let mut tags = 0u32;
    if let Some(rest) = extract_directive(body, "tags") {
        for tok in rest.split(',') {
            match tok.trim() {
                "cryo" => elem = "DiceType::Cryo",
                "hydro" => elem = "DiceType::Hydro",
                "pyro" => elem = "DiceType::Pyro",
                "electro" => elem = "DiceType::Electro",
                "anemo" => elem = "DiceType::Anemo",
                "geo" => elem = "DiceType::Geo",
                "dendro" => elem = "DiceType::Dendro",
                "sword" => tags |= 1 << 0,
                "claymore" => tags |= 1 << 1,
                "pole" => tags |= 1 << 2,
                "bow" => tags |= 1 << 3,
                "catalyst" => tags |= 1 << 4,
                "otherWeapon" => tags |= 1 << 5,
                "mondstadt" => tags |= 1 << 8,
                "liyue" => tags |= 1 << 9,
                "inazuma" => tags |= 1 << 10,
                "sumeru" => tags |= 1 << 11,
                "fontaine" => tags |= 1 << 12,
                "natlan" => tags |= 1 << 13,
                "fatui" => tags |= 1 << 14,
                "monster" => tags |= 1 << 15,
                "hilichurl" => tags |= 1 << 16,
                "eremite" => tags |= 1 << 17,
                "arkhePneuma" => tags |= 1 << 18,
                "arkheOusia" => tags |= 1 << 19,
                _ => {}
            }
        }
    }
    (elem, tags)
}

fn parse_weapon_tag(body: &str) -> u32 {
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("weapon ") {
            return match rest.trim_end_matches(';').trim() {
                "sword" => 1 << 0,
                "claymore" => 1 << 1,
                "pole" => 1 << 2,
                "bow" => 1 << 3,
                "catalyst" => 1 << 4,
                _ => 0,
            };
        }
    }
    0
}

fn emit_ops_slice(ops: &[String]) -> String {
    if ops.is_empty() {
        "&[]".to_string()
    } else {
        format!("&[{}]", ops.join(", "))
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let src_dir = args.get(1).map(PathBuf::from).unwrap_or_else(|| {
        let sub = PathBuf::from("vendor/genius-invokation/packages/data/src");
        if sub.exists() {
            sub
        } else {
            PathBuf::from("../genius-invokation/packages/data/src")
        }
    });
    let registry_out = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("crates/retaim-core/src/generated_registry.rs"));

    let mut files = Vec::new();
    collect_gts_files(&src_dir, &mut files);

    let mut raw_blocks = Vec::new();
    for (fidx, file) in files.iter().enumerate() {
        let content = fs::read_to_string(file).expect("failed to read .gts file");
        extract_blocks(fidx, &content, &mut raw_blocks);
    }

    // Pass 1: build symbol tables and deduplicated BTreeMap by official_id
    let mut local_syms: HashMap<(usize, String), u32> = HashMap::new();
    let mut global_syms: HashMap<String, u32> = HashMap::new();
    let mut by_id: BTreeMap<u32, RawBlock> = BTreeMap::new();
    for b in raw_blocks {
        local_syms.insert((b.file_idx, b.name.clone()), b.official_id);
        global_syms.insert(b.name.clone(), b.official_id);
        let is_reserved = b.body.contains("reserved;");
        let should_insert = match by_id.get(&b.official_id) {
            None => true,
            Some(existing) => existing.body.contains("reserved;") && !is_reserved,
        };
        if should_insert {
            by_id.insert(b.official_id, b);
        }
    }

    // Pass 1.5: precompute sorted dense DefIdx tables so all cross-references are O(1)
    let mut skill_id_set = std::collections::BTreeSet::<u32>::new();
    let mut card_id_set = std::collections::BTreeSet::<u32>::new();
    let mut summon_id_set = std::collections::BTreeSet::<u32>::from([115]);
    let mut status_id_set = std::collections::BTreeSet::<u32>::from([106, 111, 116, 117]);
    let mut char_id_set: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    for b in by_id.values() {
        match b.kind.as_str() {
            "character" => {
                char_id_set.insert(b.official_id);
            }
            "skill" => {
                skill_id_set.insert(b.official_id);
            }
            "eventCard" | "support" | "equipment" => {
                card_id_set.insert(b.official_id);
            }
            "summon" => {
                summon_id_set.insert(b.official_id);
            }
            "status" | "combatStatus" => {
                status_id_set.insert(b.official_id);
            }
            _ => {}
        }
    }
    let dense = DenseIndices {
        characters: char_id_set
            .into_iter()
            .enumerate()
            .map(|(i, id)| (id, i as u16))
            .collect(),
        skills: skill_id_set
            .into_iter()
            .enumerate()
            .map(|(i, id)| (id, i as u16))
            .collect(),
        cards: card_id_set
            .into_iter()
            .enumerate()
            .map(|(i, id)| (id, i as u16))
            .collect(),
        summons: summon_id_set
            .into_iter()
            .enumerate()
            .map(|(i, id)| (id, i as u16))
            .collect(),
        statuses: status_id_set
            .into_iter()
            .enumerate()
            .map(|(i, id)| (id, i as u16))
            .collect(),
    };

    // Pass 1.8: analyze passive skills for `on selfActivated` (character `init_ops`) and
    // `on useSkill { when :( :e.skill.definition.id === TargetSkill ); ... }` (skill follow-up ops).
    let mut passive_init_ops: HashMap<u32, Vec<String>> = HashMap::new();
    let mut passive_skill_extra_ops: HashMap<u32, Vec<String>> = HashMap::new();
    for b in by_id.values() {
        if b.kind != "skill" || !b.body.contains("skillType passive") {
            continue;
        }
        // Extract inner body of `skillType passive { ... }`
        let pbody = if let Some(ppos) = b.body.find("skillType passive")
            && let Some(brace_rel) = b.body[ppos..].find('{')
        {
            let open = ppos + brace_rel;
            let close = find_matching_brace(&b.body, open);
            &b.body[open + 1..close]
        } else {
            &b.body
        };
        let hooks = extract_hooks(pbody);
        for (_, ev, hbody) in &hooks {
            if ev == "selfActivated" {
                let iops = extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                if !iops.is_empty() {
                    passive_init_ops
                        .entry(b.official_id)
                        .or_default()
                        .extend(iops);
                }
            } else if ev == "useSkill" {
                // Match simple `when :( :e.skill.definition.id === TargetSkill );` (no extra `&&` guard)
                if let Some(eq_pos) = hbody.find(":e.skill.definition.id ===") {
                    let after = hbody[eq_pos + ":e.skill.definition.id ===".len()..].trim_start();
                    let sym: String = after
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    let rest_after_sym = after[sym.len()..].trim_start();
                    let simple_when = rest_after_sym.starts_with(')');
                    if simple_when
                        && !sym.is_empty()
                        && let Some(target_sid) =
                            resolve_sym(b.file_idx, &sym, &local_syms, &global_syms)
                    {
                        let mut xops =
                            extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                        if target_sid == 22062 {
                            // Hydro Tulpa StormSurge (22062) gains energy in a separate `on useSkill`
                            // handler that runs AFTER `DefeatedSwitch`; handled in `finish_post_skill`.
                            xops.retain(|op| !op.starts_with("EffectOp::GainEnergy"));
                        }
                        if target_sid == 14152 {
                            // Varesa RidingTheNightrainbowPassive (14156) switches in `on useSkill`
                            // AFTER `DefeatedSwitch`; handled in `finish_post_skill`.
                            xops.retain(|op| op != "EffectOp::SwitchNextMyChar");
                        }
                        if !xops.is_empty() {
                            passive_skill_extra_ops
                                .entry(target_sid)
                                .or_default()
                                .extend(xops);
                        }
                    }
                }
            }
        }
    }

    // Partition into typed sorted tables for generated_registry.rs
    let mut char_entries: BTreeMap<u32, String> = BTreeMap::new();
    let mut skill_entries: BTreeMap<u32, String> = BTreeMap::new();
    let mut card_entries: BTreeMap<u32, String> = BTreeMap::new();
    let mut summon_entries: BTreeMap<u32, String> = BTreeMap::new();
    let mut status_entries: BTreeMap<u32, String> = BTreeMap::new();

    let mut skills_with_ops = 0usize;

    for b in by_id.values() {
        let cost = parse_cost(&b.body);
        let mut hp: i8 = 10;
        let mut energy: u8 = 2;
        for raw_line in b.body.lines() {
            let line = raw_line.trim();
            if let Some(r) = line.strip_prefix("health ") {
                if let Some(v) = parse_first_int(r) {
                    hp = v.clamp(1, 50) as i8;
                }
            } else if let Some(r) = line.strip_prefix("energy ")
                && let Some(v) = parse_first_int(r)
            {
                energy = v.clamp(0, 10) as u8;
            }
        }
        let clean_name = b.name.replace('"', "");

        match b.kind.as_str() {
            "character" => {
                let (elem, tags) = parse_char_tags(&b.body);
                let mut skill_idxs = Vec::new();
                let mut init_ops = Vec::new();
                if let Some(rest) = extract_directive(&b.body, "skills") {
                    for tok in rest.split(',') {
                        let sym = tok.trim();
                        if !sym.is_empty()
                            && let Some(sid) =
                                resolve_sym(b.file_idx, sym, &local_syms, &global_syms)
                        {
                            if let Some(&sidx) = dense.skills.get(&sid) {
                                skill_idxs.push(sidx.to_string());
                            }
                            if let Some(pops) = passive_init_ops.get(&sid) {
                                init_ops.extend(pops.iter().cloned());
                            }
                        }
                    }
                }
                let lmask = match b.official_id {
                    1203 => "event_mask::MODIFY_ACTION_FAST | event_mask::HAS_SWITCH_MOD",
                    2304 => "event_mask::HAS_EMPEROR_CHAR",
                    _ => "event_mask::NONE",
                };
                let sflags = match b.official_id {
                    1105 => "special_flag::HAS_AYAKA",
                    1417 => "special_flag::HAS_INEFFA",
                    1418 => "special_flag::HAS_FLINS",
                    1712 => "special_flag::HAS_NEFER",
                    1116 | 6605 => "special_flag::HAS_SKIRK",
                    1315 => "special_flag::HAS_MAVUIKA",
                    _ => "special_flag::NONE",
                };
                char_entries.insert(
                    b.official_id,
                    format!(
                        "    CharacterDef {{ official_id: {}, name: \"{}\", element: {}, max_hp: {}, max_energy: {}, tags: {}, skill_idxs: &[{}], init_ops: {}, listen_mask: {}, special_flags: {} }},",
                        b.official_id,
                        clean_name,
                        elem,
                        hp,
                        energy,
                        tags,
                        skill_idxs.join(", "),
                        emit_ops_slice(&init_ops),
                        lmask,
                        sflags
                    ),
                );
            }
            "skill" => {
                let mut sk_type = "SkillType::Normal";
                for raw_line in b.body.lines() {
                    let line = raw_line.trim();
                    if let Some(rest) = line.strip_prefix("skillType ") {
                        let word = rest
                            .trim()
                            .split(|c: char| !c.is_ascii_alphabetic())
                            .next()
                            .unwrap_or("");
                        sk_type = match word {
                            "normal" => "SkillType::Normal",
                            "elemental" => "SkillType::Elemental",
                            "burst" => "SkillType::Burst",
                            _ => "SkillType::Passive",
                        };
                    }
                }
                let is_prepared = has_standalone_directive(&b.body, "prepared");
                let is_hidden = has_standalone_directive(&b.body, "hidden");
                let raw_sk_type = sk_type;
                let non_castable = is_prepared || is_hidden;
                let gain_energy = !is_prepared
                    && raw_sk_type != "SkillType::Burst"
                    && raw_sk_type != "SkillType::Passive"
                    && cost.energy == 0
                    && !has_standalone_directive(&b.body, "noEnergy");
                let only_char_id = if let Some(pos) = b.body.find(":self.definition.id ===") {
                    let after = b.body[pos + ":self.definition.id ===".len()..].trim_start();
                    let sym: String = after
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    resolve_sym(b.file_idx, &sym, &local_syms, &global_syms).unwrap_or(0)
                } else {
                    0
                };
                let uses_special_energy = b.body.contains("DiceType.SpecialEnergy");
                let once_per_round = b.body.contains(":self.variables.canE");
                let forbid_status_idx = if let Some(pos) = b.body.find("!:self.hasStatus(") {
                    let after = &b.body[pos + "!:self.hasStatus(".len()..];
                    let sym: String = after
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    resolve_sym(b.file_idx, &sym, &local_syms, &global_syms)
                        .and_then(|sid| dense.statuses.get(&sid).copied())
                        .map(|idx| idx.to_string())
                        .unwrap_or_else(|| "crate::types::INVALID_DEF".to_string())
                } else {
                    "crate::types::INVALID_DEF".to_string()
                };
                let mut ops = if b.official_id == 12043 {
                    // Tartaglia Havoc: Obliteration (Ranged vs Melee Stance)
                    vec!["EffectOp::TartagliaBurst".into()]
                } else if b.official_id == 11163 {
                    // Skirk Havoc: Ruin (consumes all special_energy, deals sub Cryo + 2/3 standby piercing)
                    vec!["EffectOp::SkirkBurst".into()]
                } else if b.official_id == 14151 {
                    // Varesa By the Horns (Plunging 2 Electro vs Normal 1 Electro)
                    vec!["EffectOp::DamageActiveIfPlunging { dmg_type: DamageType::Electro, plunging_val: 2, normal_val: 1 }".into()]
                } else if b.official_id == 15173 {
                    // Varka Northwind Avatar (team element priority + NorthwindAvatarInEffect)
                    let mut v = vec!["EffectOp::DamageActiveByTeamElement { value: 3 }".into()];
                    if let Some(&st_idx) = dense.statuses.get(&115179) {
                        v.push(format!(
                            "EffectOp::AddCombatStatus {{ status_idx: {st_idx} }}"
                        ));
                    }
                    v
                } else if b.official_id == 16043 {
                    // Albedo Rite of Progeniture: Tectonic Tide (6 Geo if Solar Isotoma on field else 4 Geo)
                    let sm_idx = dense.summons.get(&116041).copied().unwrap_or(0);
                    vec![format!(
                        "EffectOp::DamageActiveIfSummon {{ summon_idx: {sm_idx}, dmg_type: DamageType::Geo, value_with: 6, value_without: 4 }}"
                    )]
                } else if b.official_id == 16092 {
                    // Chiori Fluttering Hasode
                    vec!["EffectOp::ChioriSummon".into()]
                } else if b.official_id == 16113 {
                    // Xilonen Ocelotlicue Point
                    vec!["EffectOp::XilonenBurst".into()]
                } else if b.official_id == 17112 {
                    // Lauma Runo: Dawnless Rest of Karsikko
                    vec!["EffectOp::FrostgroveSkill".into()]
                } else if b.official_id == 22012 {
                    // Rhodeia Oceanid Mimic Summoning (1 mimic)
                    vec!["EffectOp::RhodeiaSummon { count: 1 }".into()]
                } else if b.official_id == 22013 {
                    // Rhodeia The Myriad Wilds (2 mimics)
                    vec!["EffectOp::RhodeiaSummon { count: 2 }".into()]
                } else if b.official_id == 24063 {
                    // Abyss Lector: Violet Lightning Wild Thunderburst (5 if opp energy <= 1 else 3)
                    vec!["EffectOp::DamageActiveIfOppEnergyLe { dmg_type: DamageType::Electro, max_energy: 1, then_val: 5, else_val: 3 }".into()]
                } else {
                    extract_ops(b.file_idx, &b.body, &local_syms, &global_syms, &dense)
                };
                if b.official_id == 11061 || b.official_id == 11062 {
                    // Eula Normal/Elemental: noEnergy if LightfallSword is on field, else +1 energy
                    if let Some(&sm_idx) = dense.summons.get(&111062) {
                        ops.push(format!(
                            "EffectOp::GainEnergyIfNoSummon {{ summon_idx: {sm_idx}, value: 1 }}"
                        ));
                    }
                }
                if b.official_id == 11162 {
                    // Skirk Havoc: Warp grants +2 Serpent's Subtlety (max 7)
                    ops.insert(
                        0,
                        "EffectOp::GainSpecialEnergy { value: 2, max_val: 7 }".into(),
                    );
                }
                if b.official_id == 14131 {
                    // Sethos Royal Reed Archery passive (Black Kite's Enigma)
                    ops.push("EffectOp::SethosNormalPassive".into());
                }
                if b.official_id == 15082 {
                    // Lynette Enigmatic Feint: first cast if HP <= 8 heals 2
                    ops.insert(0, "EffectOp::HealSelfIfHpLe { value: 2, max_hp: 8 }".into());
                }
                if let Some(extra) = passive_skill_extra_ops.get(&b.official_id) {
                    ops.extend(extra.iter().cloned());
                }
                if !ops.is_empty() {
                    skills_with_ops += 1;
                }
                skill_entries.insert(
                    b.official_id,
                    format!(
                        "    SkillDef {{ official_id: {}, name: \"{}\", skill_type: {}, cost: {}, gain_energy: {}, only_char_id: {}, forbid_status_idx: {}, uses_special_energy: {}, once_per_round: {}, is_prepared: {}, ops: {} }},",
                        b.official_id,
                        clean_name,
                        sk_type,
                        cost.to_rust(),
                        gain_energy,
                        only_char_id,
                        forbid_status_idx,
                        uses_special_energy,
                        once_per_round,
                        non_castable,
                        emit_ops_slice(&ops)
                    ),
                );
            }
            "summon" => {
                let hooks = extract_hooks(&b.body);
                let mut usage = 2u8;
                let mut end_ops = Vec::new();
                let mut has_usage_end_phase = false;
                let mut lmask_parts: Vec<&str> = Vec::new();
                for (_, ev, hbody) in &hooks {
                    let (u, _) = parse_usage(hbody);
                    if u > 0 {
                        usage = u;
                    }
                    if ev == "endPhase" {
                        if u > 0 {
                            has_usage_end_phase = true;
                        }
                        if b.official_id == 205 {
                            end_ops = vec![
                                "EffectOp::DamageActive { dmg_type: DamageType::Electro, value: 2 }".into(),
                            ];
                        } else if hbody.contains("shield === 0") {
                            // e.g. Baron Bunny only explodes once its shield breaks
                            continue;
                        } else {
                            end_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                        }
                        if !lmask_parts.contains(&"event_mask::ON_END_PHASE") {
                            lmask_parts.push("event_mask::ON_END_PHASE");
                        }
                    } else if ev == "decreaseDamaged"
                        && !lmask_parts.contains(&"event_mask::ON_REDUCE_DAMAGE")
                    {
                        lmask_parts.push("event_mask::ON_REDUCE_DAMAGE");
                    } else if ev == "beforeFastSwitch"
                        && !lmask_parts.contains(&"event_mask::MODIFY_ACTION_FAST")
                    {
                        lmask_parts.push("event_mask::MODIFY_ACTION_FAST");
                    }
                }
                let (top_u, _) = parse_usage(&b.body);
                if b.body.lines().any(|l| l.trim() == "usage 0;") {
                    usage = 0;
                } else if top_u > 0 {
                    usage = top_u;
                }
                let (append_usage, max_usage) = if let Some(pos) = b.body.find("append ")
                    && let Some(mv) = parse_first_int(&b.body[pos + 7..])
                {
                    (true, (mv.clamp(1, 10) as u8).max(usage))
                } else if b.body.contains("append;") {
                    (true, 99)
                } else {
                    (false, usage.max(2))
                };
                let lmask = if lmask_parts.is_empty() {
                    "event_mask::NONE".to_string()
                } else {
                    lmask_parts.join(" | ")
                };
                let trig = if b.official_id == 112111 {
                    "TriggerKind::EndPhaseOps { ops: &[EffectOp::FurinaSalonTick] }".to_string()
                } else if b.official_id == 112112 {
                    "TriggerKind::EndPhaseOps { ops: &[EffectOp::FurinaSingerTick] }".to_string()
                } else if b.official_id == 301028 {
                    "TriggerKind::EndPhaseOps { ops: &[EffectOp::DamageActive { dmg_type: DamageType::Physical, value: 1 }] }".to_string()
                } else if b.official_id == 301029 {
                    if let Some(&es_idx) = dense.statuses.get(&169) {
                        format!(
                            "TriggerKind::EndPhaseOps {{ ops: &[EffectOp::AddCombatStatus {{ status_idx: {es_idx} }}] }}"
                        )
                    } else {
                        "TriggerKind::None".to_string()
                    }
                } else if b.official_id == 301030 {
                    "TriggerKind::EndPhaseOps { ops: &[EffectOp::DrawCards { count: 1 }] }"
                        .to_string()
                } else if b.official_id == 301031 {
                    "TriggerKind::EndPhaseOps { ops: &[EffectOp::HealMostInjured { value: 2 }] }"
                        .to_string()
                } else if b.official_id == 116148 {
                    "TriggerKind::EndPhaseOps { ops: &[] }".to_string()
                } else if !end_ops.is_empty() {
                    format!(
                        "TriggerKind::EndPhaseOps {{ ops: {} }}",
                        emit_ops_slice(&end_ops)
                    )
                } else if has_usage_end_phase {
                    "TriggerKind::EndPhaseOps { ops: &[] }".to_string()
                } else {
                    "TriggerKind::None".to_string()
                };
                let lmask = match b.official_id {
                    116096 => merge_mask(
                        &lmask,
                        "event_mask::MODIFY_ACTION_COST | event_mask::HAS_SKILL_COST_MOD",
                    ),
                    115012 => merge_mask(&lmask, "event_mask::ON_INCREASE_DAMAGE"),
                    116041 | 112011 => merge_mask(&lmask, "event_mask::HAS_SWITCH_MOD"),
                    124013 => merge_mask(&lmask, "event_mask::HAS_OPP_SWITCH_MOD"),
                    122043 => merge_mask(&lmask, "event_mask::HAS_DARK_SHADOW"),
                    _ => lmask,
                };
                let sflags = match b.official_id {
                    116041 => "special_flag::HAS_SOLAR_ISOTOMA",
                    112082 => "special_flag::HAS_BOUNTIFUL_CORE",
                    _ => "special_flag::NONE",
                };
                summon_entries.insert(
                    b.official_id,
                    format!(
                        "    SummonDef {{ official_id: {}, name: \"{}\", initial_usage: {}, max_usage: {}, append_usage: {}, listen_mask: {}, special_flags: {}, trigger: {} }},",
                        b.official_id, clean_name, usage, max_usage, append_usage, lmask, sflags, trig
                    ),
                );
            }
            "status" | "combatStatus" => {
                let is_combat = b.kind == "combatStatus";
                let mut duration_val = if b.body.contains("oneDuration;") {
                    1u8
                } else {
                    0u8
                };
                let disable_skill = b.body.contains("disableSkill");
                let hooks = extract_hooks(&b.body);
                let mut usage = 1u8;
                let (top_u, _) = parse_usage(&b.body);
                if b.body.lines().any(|l| l.trim() == "usage 0;") {
                    usage = 0;
                } else if top_u > 0 {
                    usage = top_u;
                }
                for raw_line in b.body.lines() {
                    let line = raw_line.trim();
                    if let Some(rest) = line.strip_prefix("duration ")
                        && let Some(d) = parse_first_int(rest)
                    {
                        let dc = d.clamp(1, 10) as u8;
                        duration_val = dc;
                        usage = dc;
                    }
                }
                let mut shield_val = 0u8;
                let mut shield_append = false;
                let mut shield_max = 0u8;
                for raw_line in b.body.lines() {
                    let line = raw_line.trim();
                    if let Some(rest) = line.strip_prefix("shield ")
                        && let Some(v) = parse_first_int(rest)
                    {
                        shield_val = v.clamp(1, 10) as u8;
                        if let Some(comma) = rest.find(',') {
                            let arg2 = rest[comma + 1..].trim().trim_end_matches(';').trim();
                            if arg2 == "open" {
                                shield_append = true;
                                shield_max = 99;
                            } else if let Some(mv) = parse_first_int(arg2) {
                                shield_append = true;
                                shield_max = (mv.clamp(1, 15) as u8).max(shield_val);
                            }
                        }
                    }
                }

                let (lmask, triggers) = if b.official_id == 112032 {
                    // Mona Illusory Bubble (exact double damage)
                    (
                        "event_mask::ON_INCREASE_DAMAGE".to_string(),
                        "&[TriggerKind::DoubleDamage { consume_usage: true }]".to_string(),
                    )
                } else if b.official_id == 112021 {
                    // Xingqiu Rain Sword (>=3 dmg -> -1)
                    usage = 2;
                    (
                        "event_mask::ON_REDUCE_DAMAGE".to_string(),
                        "&[TriggerKind::ReduceDamage { delta: 1, min_trigger_dmg: 3, is_shield: false, consume_usage: true }]".to_string(),
                    )
                } else if b.official_id == 300001 {
                    // Ancient Courtyard (In Effect): next weapon/artifact costs 2 less Omni
                    (
                        "event_mask::MODIFY_ACTION_COST".to_string(),
                        "&[]".to_string(),
                    )
                } else if b.official_id == 303202 {
                    // Changing Shifts
                    (
                        "event_mask::MODIFY_ACTION_COST".to_string(),
                        "&[TriggerKind::ModifySwitch { cost_reduction: 1, make_fast: false, per_round_limit: 0, consume_usage: true }]".to_string(),
                    )
                } else if b.official_id == 303206 {
                    // Leave It to Me
                    (
                        "event_mask::MODIFY_ACTION_FAST".to_string(),
                        "&[TriggerKind::ModifySwitch { cost_reduction: 0, make_fast: true, per_round_limit: 0, consume_usage: true }]".to_string(),
                    )
                } else if disable_skill {
                    (
                        "event_mask::NONE".to_string(),
                        "&[TriggerKind::DisableSkill]".to_string(),
                    )
                } else if shield_val > 0 {
                    usage = shield_val;
                    (
                        "event_mask::ON_REDUCE_DAMAGE".to_string(),
                        format!(
                            "&[TriggerKind::ReduceDamage {{ delta: {}, min_trigger_dmg: 1, is_shield: true, consume_usage: true }}]",
                            shield_val as i8
                        ),
                    )
                } else {
                    let mut masks: Vec<&'static str> = Vec::new();
                    let mut trigs: Vec<String> = Vec::new();
                    for (is_once, ev, hbody) in &hooks {
                        let (hu, hpr) = parse_usage(hbody);
                        if hu > 0 {
                            usage = hu;
                        }
                        if ev == "increaseSkillDamage" || ev == "increaseDamage" {
                            if hbody.contains("getReaction()")
                                || hbody.contains("isUsingPlunging")
                                || (hbody.contains("isUsingChargedSkill")
                                    && b.official_id != 113071)
                                || (hbody.contains("variables.") && b.official_id != 300007)
                                || hbody.contains("hasStatus(")
                                || hbody.contains("isReactionRelatedTo")
                                || hbody.contains("fromReaction")
                                || hbody.contains(".includes(:e.source.definition.id)")
                                || matches!(b.official_id, 112116 | 114063 | 116011 | 126041)
                            {
                                continue;
                            }
                            let hdefault = select_default_branches(hbody);
                            let delta = hdefault
                                .find("increaseDamage(")
                                .and_then(|p| parse_first_int(&hdefault[p + 15..]))
                                .unwrap_or(1)
                                .clamp(1, 5) as i8;
                            let sf = if b.official_id == 111061 {
                                "Some(SkillType::Elemental)"
                            } else {
                                parse_skill_filter(hbody)
                            };
                            let consume = *is_once
                                || hu > 0
                                || hbody.contains("consumeUsage(")
                                || hbody.contains(":dispose()");
                            let min_hp = hbody
                                .find("health >=")
                                .and_then(|p| parse_first_int(&hbody[p + 9..]))
                                .unwrap_or(0)
                                .clamp(0, 20) as u8;
                            let require_shield = hbody.contains(".tag(\"shield\")");
                            let emask = parse_damage_elem_mask(hbody);
                            let skill_only = ev == "increaseSkillDamage"
                                || hbody.contains(".caller.definition.type === \"character\"");
                            masks.push("event_mask::ON_INCREASE_DAMAGE");
                            trigs.push(format!(
                                "TriggerKind::IncreaseDamage {{ delta: {delta}, skill_filter: {sf}, elem_mask: {emask}, consume_usage: {consume}, per_round_limit: {hpr}, min_hp: {min_hp}, require_shield: {require_shield}, skill_only: {skill_only} }}"
                            ));
                        } else if ev == "decreaseDamaged" && b.official_id != 222062 {
                            let delta = hbody
                                .find("decreaseDamage(")
                                .and_then(|p| parse_first_int(&hbody[p + 15..]))
                                .unwrap_or(1)
                                .clamp(1, 5) as i8;
                            let min_trigger = hbody
                                .find("value >=")
                                .and_then(|p| parse_first_int(&hbody[p + 8..]))
                                .unwrap_or(1)
                                .clamp(1, 10) as i8;
                            let consume = *is_once || hu > 0 || hbody.contains("consumeUsage(");
                            masks.push("event_mask::ON_REDUCE_DAMAGE");
                            trigs.push(format!(
                                "TriggerKind::ReduceDamage {{ delta: {delta}, min_trigger_dmg: {min_trigger}, is_shield: false, consume_usage: {consume} }}"
                            ));
                        } else if ev == "increaseDamaged" {
                            if matches!(b.official_id, 106 | 114091 | 124022 | 112143) {
                                continue;
                            }
                            let delta = hbody
                                .find("increaseDamage(")
                                .and_then(|p| parse_first_int(&hbody[p + 15..]))
                                .unwrap_or(1)
                                .clamp(1, 5) as i8;
                            let emask = parse_damage_elem_mask(hbody);
                            let consume = *is_once || hu > 0 || hbody.contains("consumeUsage(");
                            masks.push("event_mask::ON_REDUCE_DAMAGE");
                            trigs.push(format!(
                                "TriggerKind::IncreaseDamaged {{ delta: {delta}, elem_mask: {emask}, consume_usage: {consume} }}"
                            ));
                        } else if ev == "modifySkillDamageType" {
                            if hbody.contains("isUsingChargedSkill")
                                || hbody.contains("variables.")
                                || hbody.contains("hasStatus")
                            {
                                continue;
                            }
                            let dt = [
                                ("DamageType.Cryo", "DamageType::Cryo"),
                                ("DamageType.Hydro", "DamageType::Hydro"),
                                ("DamageType.Pyro", "DamageType::Pyro"),
                                ("DamageType.Electro", "DamageType::Electro"),
                                ("DamageType.Anemo", "DamageType::Anemo"),
                                ("DamageType.Geo", "DamageType::Geo"),
                                ("DamageType.Dendro", "DamageType::Dendro"),
                            ]
                            .into_iter()
                            .find(|(k, _)| hbody.contains(k))
                            .map(|(_, v)| v)
                            .unwrap_or("DamageType::Pyro");
                            let normal_only = hbody.contains("\"normal\"");
                            if usage == 1 && !b.body.contains("duration ") && top_u == 0 {
                                usage = 2;
                            }
                            trigs.push(format!(
                                "TriggerKind::InfuseNormal {{ dmg_type: {dt}, normal_only: {normal_only} }}"
                            ));
                        } else if ev == "deductVoidDiceSkill"
                            || ev == "deductOmniDiceSkill"
                            || ev == "deductOmniDice"
                            || ev == "deductElementDice"
                            || ev == "deductElementDiceSkill"
                        {
                            if b.official_id == 312029
                                || b.official_id == 312025
                                || b.official_id == 312026
                                || b.official_id == 111162
                                || b.official_id == 321010
                                || b.official_id == 312045
                                || hbody.contains("isUsingPlunging")
                                || hbody.contains("variables.")
                                || hbody.contains("isInInitialPile")
                                || (ev == "deductOmniDice"
                                    && !hbody.contains("isSkillOrTalentOf")
                                    && !hbody.contains("isUseSkill"))
                            {
                                continue;
                            }
                            let charged_only = hbody.contains("isUsingChargedSkill");
                            let consume = *is_once || hu > 0;
                            let elem_filter = [
                                ("DiceType.Cryo", "DiceType::Cryo"),
                                ("DiceType.Hydro", "DiceType::Hydro"),
                                ("DiceType.Pyro", "DiceType::Pyro"),
                                ("DiceType.Electro", "DiceType::Electro"),
                                ("DiceType.Anemo", "DiceType::Anemo"),
                                ("DiceType.Geo", "DiceType::Geo"),
                                ("DiceType.Dendro", "DiceType::Dendro"),
                            ]
                            .into_iter()
                            .find(|(k, _)| hbody.contains(k))
                            .map(|(_, v)| v)
                            .unwrap_or("DiceType::Unspecified");
                            let for_talent = hbody.contains("isSkillOrTalentOf");
                            let cost_red = hbody
                                .find("deductOmniCost(")
                                .and_then(|p| parse_first_int(&hbody[p + 15..]))
                                .or_else(|| {
                                    hbody
                                        .find("deductVoidCost(")
                                        .and_then(|p| parse_first_int(&hbody[p + 15..]))
                                })
                                .unwrap_or(1)
                                .clamp(1, 3) as u8;
                            masks.push("event_mask::MODIFY_ACTION_COST");
                            trigs.push(format!(
                                "TriggerKind::ModifyCardOrSkillCost {{ for_skill: true, for_card: false, for_talent: {for_talent}, charged_only: {charged_only}, elem_filter: {elem_filter}, cost_reduction: {cost_red}, per_round_limit: {hpr}, consume_usage: {consume} }}"
                            ));
                        } else if ev == "damaged"
                            && !hbody.contains("!:e.target.isMine()")
                            && b.official_id != 111143
                            && b.official_id != 113141
                            && b.official_id != 117031
                        {
                            let mut d_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                            if hbody.contains(":generateDice(:self.master.element(), 1)") {
                                d_ops.retain(|op| {
                                    op != "EffectOp::GenerateDice { dice_type: DiceType::Unspecified, count: 1 }"
                                });
                                d_ops.push("EffectOp::GenerateSelfElementDice { count: 1 }".into());
                            }
                            if !d_ops.is_empty() {
                                let pr = if hpr > 0 {
                                    hpr
                                } else if hu > 0 {
                                    0
                                } else {
                                    1
                                };
                                masks.push("event_mask::ON_AFTER_DAMAGE");
                                trigs.push(format!(
                                    "TriggerKind::OnDamagedOps {{ per_round_limit: {pr}, ops: {} }}",
                                    emit_ops_slice(&d_ops)
                                ));
                            }
                        } else if ev == "dealReaction" && b.body.contains("elementalBlessing") {
                            if let Some(sp) = hbody.find("selectAndCreateHandCard([") {
                                let after = &hbody[sp + "selectAndCreateHandCard([".len()..];
                                let first_sym: String = after
                                    .trim_start()
                                    .chars()
                                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                                    .collect();
                                if let Some(cid) =
                                    resolve_sym(b.file_idx, &first_sym, &local_syms, &global_syms)
                                    && let Some(&cidx) = dense.cards.get(&cid)
                                {
                                    let mut rmask = 0u32;
                                    let reactions = [
                                        ("Reaction.Melt", 1u32 << 0),
                                        ("Reaction.Vaporize", 1 << 1),
                                        ("Reaction.Overloaded", 1 << 2),
                                        ("Reaction.Superconduct", 1 << 3),
                                        ("Reaction.ElectroCharged", 1 << 4),
                                        ("Reaction.Frozen", 1 << 5),
                                        ("Reaction.SwirlCryo", 1 << 6),
                                        ("Reaction.SwirlHydro", 1 << 7),
                                        ("Reaction.SwirlPyro", 1 << 8),
                                        ("Reaction.SwirlElectro", 1 << 9),
                                        ("Reaction.CrystallizeCryo", 1 << 10),
                                        ("Reaction.CrystallizeHydro", 1 << 11),
                                        ("Reaction.CrystallizePyro", 1 << 12),
                                        ("Reaction.CrystallizeElectro", 1 << 13),
                                        ("Reaction.Burning", 1 << 14),
                                        ("Reaction.Bloom", 1 << 15),
                                        ("Reaction.Quicken", 1 << 16),
                                        ("Reaction.LunarElectroCharged", 1 << 17),
                                        ("Reaction.LunarBloom", 1 << 18),
                                        ("Reaction.LunarCrystallizeHydro", 1 << 19),
                                    ];
                                    for (name, bit) in reactions {
                                        if hbody.contains(name) {
                                            rmask |= bit;
                                        }
                                    }
                                    if rmask != 0 {
                                        masks.push("event_mask::ON_AFTER_DAMAGE");
                                        trigs.push(format!(
                                            "TriggerKind::OnReactionDisposeCreateCard {{ reaction_mask: {rmask}, card_idx: {cidx} }}"
                                        ));
                                    }
                                }
                            }
                        } else if ev == "useSkill"
                            && !matches!(
                                b.official_id,
                                111092 | 111121 | 111131 | 117012 | 213171 | 214121 | 216021
                            )
                        {
                            if b.official_id == 113031 {
                                // Bennett Inspiration Field hp<=6 heal is handled directly in engine.rs
                                continue;
                            }
                            let u_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                            if !u_ops.is_empty() {
                                masks.push("event_mask::ON_USE_SKILL");
                                let charged_only = hbody.contains("isUsedChargedSkill");
                                if hbody.contains("\"normal\"") && !charged_only {
                                    trigs.push(format!(
                                        "TriggerKind::AfterNormalAttack {{ ops: {} }}",
                                        emit_ops_slice(&u_ops)
                                    ));
                                } else {
                                    let sf = if charged_only {
                                        "Some(SkillType::Normal)"
                                    } else {
                                        parse_skill_filter(hbody)
                                    };
                                    let trig_on_create = *is_once;
                                    trigs.push(format!(
                                        "TriggerKind::AfterSkillOps {{ skill_filter: {sf}, per_round_limit: {hpr}, trigger_on_creating_skill: {trig_on_create}, charged_only: {charged_only}, ops: {} }}",
                                        emit_ops_slice(&u_ops)
                                    ));
                                }
                            }
                        } else if ev == "beforeAction" {
                            let ba_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                            if !ba_ops.is_empty() || hbody.contains(":switchActive(:self.master)") {
                                masks.push("event_mask::ON_BEFORE_ACTION");
                                let ops_str = if hbody.contains(":switchActive(:self.master)") {
                                    "&[]".to_string()
                                } else {
                                    emit_ops_slice(&ba_ops)
                                };
                                trigs.push(format!(
                                    "TriggerKind::BeforeActionOps {{ per_round_limit: {hpr}, ops: {ops_str} }}"
                                ));
                            }
                        } else if ev == "endPhase" {
                            if b.official_id == 117111 {
                                masks.push("event_mask::ON_END_PHASE");
                                trigs.push(
                                    "TriggerKind::EndPhaseOps { ops: &[EffectOp::DamageActiveFromCounter { dmg_type: DamageType::Dendro }] }".to_string(),
                                );
                            } else if b.official_id == 111101 {
                                masks.push("event_mask::ON_END_PHASE");
                                trigs.push(
                                    "TriggerKind::EndPhaseOps { ops: &[EffectOp::SnappySilhouetteTick] }".to_string(),
                                );
                            } else {
                                let e_ops = extract_ops(
                                    b.file_idx,
                                    hbody,
                                    &local_syms,
                                    &global_syms,
                                    &dense,
                                );
                                if !e_ops.is_empty() {
                                    masks.push("event_mask::ON_END_PHASE");
                                    trigs.push(format!(
                                        "TriggerKind::EndPhaseOps {{ ops: {} }}",
                                        emit_ops_slice(&e_ops)
                                    ));
                                }
                            }
                        } else if ev == "switchActive" && is_combat && b.official_id != 112152 {
                            let s_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                            if !s_ops.is_empty() {
                                masks.push("event_mask::ON_SWITCH_ACTIVE");
                                trigs.push(format!(
                                    "TriggerKind::OnSwitchActiveOps {{ per_round_limit: {hpr}, ops: {} }}",
                                    emit_ops_slice(&s_ops)
                                ));
                            }
                        } else if ev == "actionPhase" {
                            let mut r_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                            if b.official_id == 300010 {
                                r_ops = vec!["EffectOp::AttachCostReductionRandomHand".to_string()];
                            }
                            if !r_ops.is_empty() {
                                masks.push("event_mask::ON_ROUND_START");
                                trigs.push(format!(
                                    "TriggerKind::RoundStartOps {{ ops: {} }}",
                                    emit_ops_slice(&r_ops)
                                ));
                            }
                        } else if ev == "beforeFastSwitch" {
                            let consume = *is_once || hu > 0;
                            masks.push("event_mask::MODIFY_ACTION_FAST");
                            trigs.push(format!(
                                "TriggerKind::ModifySwitch {{ cost_reduction: 0, make_fast: true, per_round_limit: {hpr}, consume_usage: {consume} }}"
                            ));
                        } else if ev == "deductOmniDiceSwitch" {
                            let consume = *is_once || hu > 0;
                            masks.push("event_mask::MODIFY_ACTION_COST");
                            trigs.push(format!(
                                "TriggerKind::ModifySwitch {{ cost_reduction: 1, make_fast: false, per_round_limit: {hpr}, consume_usage: {consume} }}"
                            ));
                        } else if ev == "declareEnd" {
                            let mut d_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                            let switch_to_owner = hbody.contains(":switchActive(:self.master)");
                            if switch_to_owner {
                                d_ops.retain(|op| op != "EffectOp::SwitchNextMyChar");
                            }
                            if !d_ops.is_empty() || switch_to_owner {
                                masks.push("event_mask::ON_DECLARE_END");
                                trigs.push(format!(
                                    "TriggerKind::DeclareEndOps {{ switch_to_owner: {switch_to_owner}, ops: {} }}",
                                    emit_ops_slice(&d_ops)
                                ));
                            }
                        }
                    }
                    masks.sort_unstable();
                    masks.dedup();
                    let lm = if masks.is_empty() {
                        "event_mask::NONE".to_string()
                    } else {
                        masks.join(" | ")
                    };
                    let tr = if trigs.is_empty() {
                        "&[]".to_string()
                    } else {
                        format!("&[{}]", trigs.join(", "))
                    };
                    (lm, tr)
                };

                let mut enter_ops = Vec::new();
                for (_, ev, hbody) in &hooks {
                    if ev == "selfEnter" {
                        enter_ops.extend(extract_ops(
                            b.file_idx,
                            hbody,
                            &local_syms,
                            &global_syms,
                            &dense,
                        ));
                    }
                }
                if b.official_id == 111162 {
                    let from_idx = dense.characters[&1116];
                    let to_idx = dense.characters[&6605];
                    enter_ops.push(format!(
                        "EffectOp::TransformTargetChar {{ from_idx: {from_idx}, to_idx: {to_idx} }}"
                    ));
                }
                let is_nightsoul = b.body.contains("nightsoulsBlessing");
                let prepare_skill_idx = if let Some(pos) = b.body.find("prepare ") {
                    let after = &b.body[pos + "prepare ".len()..];
                    let sym: String = after
                        .trim_start()
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    resolve_sym(b.file_idx, &sym, &local_syms, &global_syms)
                        .and_then(|sid| dense.skills.get(&sid).copied())
                        .map(|idx| idx.to_string())
                        .unwrap_or_else(|| "crate::types::INVALID_DEF".to_string())
                } else if let Some(rpos) = b.body.find("replaceActionBySkill")
                    && let Some(upos) = b.body[rpos..].find(":useSkill(")
                {
                    let after = &b.body[rpos + upos + ":useSkill(".len()..];
                    let sym: String = after
                        .trim_start()
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    resolve_sym(b.file_idx, &sym, &local_syms, &global_syms)
                        .and_then(|sid| dense.skills.get(&sid).copied())
                        .map(|idx| idx.to_string())
                        .unwrap_or_else(|| "crate::types::INVALID_DEF".to_string())
                } else {
                    "crate::types::INVALID_DEF".to_string()
                };
                let (append_usage, max_usage) = if shield_append {
                    (true, shield_max)
                } else if let Some(pos) = b.body.find("append ")
                    && let Some(mv) = parse_first_int(&b.body[pos + 7..])
                {
                    (true, (mv.clamp(1, 15) as u8).max(usage))
                } else if b.body.contains("append;") {
                    (true, usage.max(9))
                } else {
                    (false, usage.max(2))
                };
                let extra_lmask = match b.official_id {
                    112091 | 114091 | 121042 | 122041 | 126031 | 127011 => {
                        Some("event_mask::ON_END_PHASE")
                    }
                    114041 => Some("event_mask::ON_END_PHASE | event_mask::ON_INCREASE_DAMAGE"),
                    114072 => Some("event_mask::ON_USE_SKILL | event_mask::ON_INCREASE_DAMAGE"),
                    111072 | 111133 | 112042 | 112061 | 113174 | 114063 | 115061 | 116054
                    | 117032 | 117033 | 123051 | 126041 | 127041 | 223052 | 301113 => {
                        Some("event_mask::ON_INCREASE_DAMAGE")
                    }
                    111131 => Some("event_mask::ON_USE_SKILL"),
                    117091 | 117122 => Some("event_mask::ON_BEFORE_ACTION"),
                    122033 | 212062 | 303224 | 303232 | 303239 => {
                        Some("event_mask::MODIFY_ACTION_COST")
                    }
                    222062 => Some("event_mask::ON_REDUCE_DAMAGE"),
                    _ => None,
                };
                let mut lmask = if let Some(extra) = extra_lmask {
                    merge_mask(&lmask, extra)
                } else {
                    lmask
                };
                if triggers.contains("TriggerKind::ModifySwitch")
                    || matches!(
                        b.official_id,
                        122021 | 122022 | 115062 | 115041 | 115051 | 115053..=115056 | 115032
                    )
                {
                    lmask = merge_mask(&lmask, "event_mask::HAS_SWITCH_MOD");
                }
                if triggers.contains("for_card: true")
                    || triggers.contains("for_talent: true")
                    || matches!(
                        b.official_id,
                        300001 | 303224 | 303232 | 301204 | 301103 | 127026 | 303239
                    )
                {
                    lmask = merge_mask(&lmask, "event_mask::HAS_CARD_COST_MOD");
                }
                if triggers.contains("for_skill: true")
                    || matches!(
                        b.official_id,
                        215033
                            | 111121
                            | 116054
                            | 111162
                            | 301204
                            | 111157
                            | 172
                            | 303311
                            | 111111
                            | 301111
                            | 301103
                            | 114082
                            | 212062
                            | 116073
                            | 122033
                    )
                {
                    lmask = merge_mask(&lmask, "event_mask::HAS_SKILL_COST_MOD");
                }
                if b.official_id == 117082 {
                    lmask = merge_mask(&lmask, "event_mask::HAS_CUSTOM_BEFORE_ACTION");
                }
                if matches!(b.official_id, 111121 | 111122) {
                    lmask = merge_mask(&lmask, "event_mask::HAS_DRAW_HOOK");
                }
                let mut sf_parts: Vec<&'static str> = Vec::new();
                match b.official_id {
                    111162 => sf_parts.push("special_flag::HAS_SEVENPHASE_FLASH"),
                    113061 | 113062 => sf_parts.push("special_flag::HAS_EXPLOSIVE_SPARK"),
                    300001 => sf_parts.push("special_flag::HAS_ANCIENT_COURTYARD"),
                    111143 => sf_parts.push("special_flag::HAS_CITLALI_ITZPAPA"),
                    112114 => sf_parts.push("special_flag::HAS_VETERANS_VISAGE"),
                    _ => {}
                }
                if triggers.contains("TriggerKind::DisableSkill") {
                    sf_parts.push("special_flag::HAS_FROZEN_OR_DISABLE");
                }
                if prepare_skill_idx != "crate::types::INVALID_DEF"
                    || matches!(b.official_id, 122053 | 301303 | 301305)
                {
                    sf_parts.push("special_flag::HAS_PREPARED_SKILL");
                }
                let sflags = if sf_parts.is_empty() {
                    "special_flag::NONE".to_string()
                } else {
                    sf_parts.join(" | ")
                };
                status_entries.insert(
                    b.official_id,
                    format!(
                        "    StatusDef {{ official_id: {}, name: \"{}\", initial_usage: {}, max_usage: {}, append_usage: {}, duration: {}, is_combat: {}, is_nightsoul: {}, prepare_skill_idx: {}, listen_mask: {}, special_flags: {}, enter_ops: {}, triggers: {} }},",
                        b.official_id,
                        clean_name,
                        usage,
                        max_usage,
                        append_usage,
                        duration_val,
                        is_combat,
                        is_nightsoul,
                        prepare_skill_idx,
                        lmask,
                        sflags,
                        emit_ops_slice(&enter_ops),
                        triggers
                    ),
                );
            }
            "eventCard" | "support" | "equipment" => {
                let kind_rust = match b.kind.as_str() {
                    "eventCard" => "CardKind::Event",
                    "support" => "CardKind::Support",
                    _ => "CardKind::Equipment",
                };
                let is_food_combat = b.body.contains("food combat");
                let is_food = b.body.contains("food;")
                    || b.body.contains("food {")
                    || b.body.contains("food{")
                    || is_food_combat
                    || has_tag(&b.body, "food");
                let is_legend = cost.legend > 0
                    || has_standalone_directive(&b.body, "legend")
                    || has_tag(&b.body, "legend");
                let is_place = has_tag(&b.body, "place");
                let is_token = b.body.contains("undiscoverable;");
                let mut blessing_elem_mask: u8 = 0;
                if let Some(rest) = extract_directive(&b.body, "elementalBlessing") {
                    for part in rest.split(',') {
                        let bit = match part.trim() {
                            "DiceType.Cryo" => Some(0u8),
                            "DiceType.Hydro" => Some(1u8),
                            "DiceType.Pyro" => Some(2u8),
                            "DiceType.Electro" => Some(3u8),
                            "DiceType.Anemo" => Some(4u8),
                            "DiceType.Geo" => Some(5u8),
                            "DiceType.Dendro" => Some(6u8),
                            _ => None,
                        };
                        if let Some(bi) = bit {
                            blessing_elem_mask |= 1 << bi;
                        }
                    }
                }
                let weapon_tag = parse_weapon_tag(&b.body);

                let mut eq_slot = "EquipmentSlot::Talent";
                let mut talent_char_id = 0u32;
                let mut is_fast = !has_tag(&b.body, "action")
                    && !has_standalone_directive(&b.body, "combatAction")
                    && b.official_id != 114031;

                let mut talent_requires_active = false;
                if let Some(rest) = extract_directive(&b.body, "talent") {
                    // `talent Zhongli;` / `talent [FurinaPneuma, FurinaOusia];` / `talent Razor, action;` -> Combat Action (active)
                    // `talent Illuga, active;` -> Fast Action (active)
                    // `talent Fischl, none;` -> Fast Action (any alive matching char)
                    let parts = split_args(rest);
                    if parts.len() == 1 || parts.get(1).map(String::as_str) == Some("action") {
                        is_fast = false;
                        talent_requires_active = true;
                    } else if parts.get(1).map(String::as_str) == Some("active") {
                        talent_requires_active = true;
                    }
                    if let Some(first) = parts.first() {
                        let sym = first
                            .trim_start_matches('[')
                            .trim_end_matches(']')
                            .split(',')
                            .next()
                            .unwrap_or("")
                            .trim();
                        if let Some(cid) = resolve_sym(b.file_idx, sym, &local_syms, &global_syms) {
                            talent_char_id = cid;
                        }
                    }
                }

                if b.kind == "equipment" {
                    if weapon_tag != 0 {
                        eq_slot = "EquipmentSlot::Weapon";
                    } else if b.body.contains("artifact;") || b.body.contains("artifact ") {
                        eq_slot = "EquipmentSlot::Artifact";
                    } else if b.body.contains("technique ") || b.body.contains("technique {") {
                        eq_slot = "EquipmentSlot::Technique";
                    } else {
                        eq_slot = "EquipmentSlot::Talent";
                    }
                }

                if b.official_id == 114031 {
                    // Lightning Stiletto targets Keqing (active or standby)
                    talent_char_id = 1403;
                } else if b.official_id == 117121 {
                    // Seeds of Deceit targets active Nefer
                    talent_char_id = 1712;
                }
                if talent_char_id == 0 {
                    let target_pat = b
                        .body
                        .find("addTarget $.my.character.def(")
                        .map(|p| p + "addTarget $.my.character.def(".len())
                        .or_else(|| {
                            b.body
                                .find("target $.my.character.def(")
                                .map(|p| p + "target $.my.character.def(".len())
                        });
                    if let Some(start) = target_pat {
                        let sym: String = b.body[start..]
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect();
                        if let Some(cid) = resolve_sym(b.file_idx, &sym, &local_syms, &global_syms)
                        {
                            talent_char_id = cid;
                        }
                    }
                }

                let target_kind = if b.body.contains("addTarget $.my.character.onlyDefeated") {
                    "CardTargetKind::MyDefeatedChar"
                } else if b.body.contains("addTarget $.my.standby") {
                    "CardTargetKind::MyStandbyChar"
                } else if b.body.contains("addTarget $.my.character.tag(\"monster\")") {
                    "CardTargetKind::MyMonsterChar"
                } else if b.kind == "equipment" || talent_char_id != 0 || b.official_id == 114031 {
                    if weapon_tag != 0 || talent_char_id != 0 {
                        "CardTargetKind::MyMatchingChar"
                    } else {
                        "CardTargetKind::MyAliveChar"
                    }
                } else if is_food && !is_food_combat {
                    // GI v6.1.0+ `versionBehavior.foodOmitInjuredOnly = true`: all single-target food targets any alive non-satiated ally
                    "CardTargetKind::MyAliveChar"
                } else if b.body.contains("target $.opp")
                    || b.body.contains("addTarget $.opp.character")
                {
                    "CardTargetKind::OppAliveChar"
                } else if b.body.contains("target $.my")
                    || b.body.contains("addTarget $.my.character;")
                    || b.body.contains("addTarget $.my.character\n")
                {
                    "CardTargetKind::MyAliveChar"
                } else {
                    "CardTargetKind::None"
                };

                let play_filter = match b.official_id {
                    332002 | 332006 => "CardPlayFilter::NeedAlive2",
                    332008 => "CardPlayFilter::NeedActiveEnergyNotFull",
                    332009 => "CardPlayFilter::NeedCalxsArts",
                    330001 => "CardPlayFilter::NeedWeaponOrArtifact",
                    330002 => "CardPlayFilter::NeedZeroDice",
                    330005 => "CardPlayFilter::NeedTwoTalentsR1",
                    330015 => "CardPlayFilter::NeedThreeElements",
                    213131 => "CardPlayFilter::NeedPyroElectroOnly",
                    331702 => "CardPlayFilter::NeedDendroReaction",
                    332005 => "CardPlayFilter::NeedAllyDefeated",
                    332010 | 332022 => "CardPlayFilter::NeedEquippedWeapon",
                    332011 | 332024 => "CardPlayFilter::NeedEquippedArtifact",
                    332039 => "CardPlayFilter::NeedEquippedTechnique",
                    332012 | 332054 => "CardPlayFilter::NeedMySummon",
                    332013 => "CardPlayFilter::NeedOppSummon",
                    332041 => "CardPlayFilter::NeedTwoTotalSummons",
                    332029 | 332053 => "CardPlayFilter::NeedMySupport",
                    332030 => "CardPlayFilter::NeedOppEntities4",
                    332044 => "CardPlayFilter::NeedOppHandsGt5",
                    331402 => "CardPlayFilter::NeedAnyEnergyNotFull",
                    331805 => "CardPlayFilter::NeedAnyInjured",
                    332040 | 332057 => "CardPlayFilter::NeedSameAttrPair",
                    111163 => "CardPlayFilter::NeedHandCost3",
                    117121 => "CardPlayFilter::NeedActiveNeferNotDisabled",
                    332023 => "CardPlayFilter::NeedPankration",
                    116143 | 116144 => "CardPlayFilter::NeedNoLumiSummon",
                    _ if b.body.contains("satiatedFilter \"allNot\"") => {
                        "CardPlayFilter::NeedAllNotSatiated"
                    }
                    _ if b.body.contains("!ch.hasNightsoulsBlessing()")
                        || b.body.contains("!:self.hasNightsoulsBlessing()") =>
                    {
                        "CardPlayFilter::NeedTargetNoNightsoul"
                    }
                    _ if talent_requires_active => "CardPlayFilter::NeedActiveTarget",
                    _ => "CardPlayFilter::None",
                };

                let hooks = extract_hooks(&b.body);
                let mut play_ops = Vec::new();
                // Extract top-level ops for eventCards (outside nested hooks)
                if b.kind == "eventCard" {
                    play_ops = extract_ops(b.file_idx, &b.body, &local_syms, &global_syms, &dense);
                    if b.official_id == 114031 {
                        // LightningStiletto switches directly to target Keqing in PlayCard
                        play_ops.retain(|op| op != "EffectOp::SwitchNextMyChar");
                    }
                }
                for (_, ev, hbody) in &hooks {
                    if ev == "staged" {
                        play_ops.extend(extract_ops(
                            b.file_idx,
                            hbody,
                            &local_syms,
                            &global_syms,
                            &dense,
                        ));
                    }
                }
                // High-fidelity card play_ops overrides for dynamic/procedural cards
                let fallback_card = dense.cards.get(&332004).copied().unwrap_or(0);
                match b.official_id {
                    112113 => {
                        // Seats Sacred and Secular: toggle Furina Pneuma <-> Ousia & summon
                        play_ops = vec!["EffectOp::SeatsSacredToggle".into()];
                    }
                    214171 => {
                        // Ineffa Rectifying Processor: attach Conductive to 2 random opp hand cards
                        play_ops = vec!["EffectOp::AttachConductiveOppHand { count: 2 }".into()];
                    }
                    212111 => {
                        play_ops = vec!["EffectOp::FurinaTalentSkill".into()];
                    }
                    216042 => {
                        // Albedo Book of Blinding Light: entityEnter(SolarIsotoma) handled in engine.rs
                    }
                    226022 => {
                        // Azhdaha Lunar Cycles Unending: status + generate 1 die per distinct team element
                        play_ops.retain(|op| !op.starts_with("EffectOp::GenerateDice"));
                        play_ops.push("EffectOp::GenerateTeamElementDice".into());
                    }
                    227041 => {
                        // Gluttonous Yumkasaur The All-Devourer: opp draws 1, then steal opp max-cost hand card
                        play_ops = vec![
                            "EffectOp::DrawOppCards { count: 1 }".into(),
                            "EffectOp::StealOppHighestHand".into(),
                        ];
                    }
                    312018 => {
                        // Gilded Dreams: generate 2 dice if >=3 distinct elements else 1
                        play_ops = vec!["EffectOp::GenerateDiceByTeamElements".into()];
                    }
                    213062 | 214022 | 223021 => {
                        // Handled dynamically in engine.rs (conditional status on staged)
                        play_ops.clear();
                    }
                    222031 => {
                        // Abyss Herald SurgingUndercurrent: only add 122034 unconditionally;
                        // 122033 (CurseOfTheUndercurrent) is conditional on wateryRebirthTriggered in engine.rs
                        play_ops.retain(|op| !op.starts_with("EffectOp::AddOppCombatStatus"));
                    }
                    330013 | 331721 => {
                        // The Other Side of the Frostmoon / Moonsign: Ascendant Gleam: -1 cost to 1 random non-free hand card
                        play_ops.push("EffectOp::AttachCostReductionRandomHand".into());
                    }
                    311405 => {
                        // Engulfing Lightning: gain 1 energy on staged ONLY if target energy === 0
                        play_ops = vec!["EffectOp::GainEnergyIfZero { value: 1 }".into()];
                    }
                    321029 | 322027 | 322029 | 322031 | 332045 | 332049 | 332060 => {
                        // Cards that create 1 random/selected hand card on staged/play
                        play_ops.push(format!(
                            "EffectOp::CreateRandomHandCards {{ count: 1, fallback_card_idx: {fallback_card} }}"
                        ));
                    }
                    332061 => {
                        // Clink-Clank Legion: creates 3 random 3-cost cards
                        play_ops.push(format!(
                            "EffectOp::CreateRandomHandCards {{ count: 3, fallback_card_idx: {fallback_card} }}"
                        ));
                    }
                    322033 => {
                        // Lepine-Pauline: selectAndPlay option 0 deals 1 piercing to my active
                        play_ops.push("EffectOp::SelfDamage { value: 1, min_hp: 0 }".into());
                    }
                    330005 => {
                        play_ops = vec!["EffectOp::InEveryHouseAStove".into()];
                    }
                    330012 => {
                        // Lost Legacies in the Sand: selectAndPlay option 0 (Disperse the Calamity) undraws 1 opp max-cost hand
                        play_ops = vec!["EffectOp::UndrawOppHighestHand { count: 1 }".into()];
                    }
                    331805 => {
                        play_ops = vec!["EffectOp::WaterAndJustice".into()];
                    }
                    332015 => {
                        play_ops = vec!["EffectOp::AbyssalSummons".into()];
                    }
                    332017 => {
                        play_ops = vec!["EffectOp::PlungingStrike".into()];
                    }
                    332040 => {
                        play_ops = vec!["EffectOp::EremiteTeatime".into()];
                    }
                    332057 => {
                        play_ops = vec!["EffectOp::NarzissenkreuzAdventure".into()];
                    }
                    332059 => {
                        play_ops = vec!["EffectOp::UndrawAndRedrawMin { count: 2 }".into()];
                    }
                    333030 => {
                        play_ops = vec!["EffectOp::RouletteSpecial".into()];
                    }
                    _ => {}
                }

                let mut init_usage = if b.kind == "support" { 2u8 } else { 0u8 };
                let (top_u, _) = parse_usage(&b.body);
                if top_u > 0 {
                    init_usage = top_u;
                }

                // Ongoing triggers for Support & Equipment (multi-hook slice!)
                let (lmask, ongoing_triggers) = if b.official_id == 322008 {
                    // Liben
                    init_usage = 1;
                    (
                        "event_mask::ON_END_PHASE | event_mask::ON_ROUND_START".to_string(),
                        "&[TriggerKind::LibenCollect]".to_string(),
                    )
                } else if b.official_id == 322002 {
                    // Katheryne
                    init_usage = 255;
                    (
                        "event_mask::MODIFY_ACTION_FAST".to_string(),
                        "&[TriggerKind::ModifySwitch { cost_reduction: 0, make_fast: true, per_round_limit: 1, consume_usage: false }]".to_string(),
                    )
                } else if b.official_id == 321004 {
                    // Dawn Winery
                    init_usage = 255;
                    (
                        "event_mask::MODIFY_ACTION_COST".to_string(),
                        "&[TriggerKind::ModifySwitch { cost_reduction: 1, make_fast: false, per_round_limit: 2, consume_usage: false }]".to_string(),
                    )
                } else if b.official_id == 300006 {
                    // Flames of War: permanent support (no finite usage)
                    init_usage = 255;
                    ("event_mask::NONE".to_string(), "&[]".to_string())
                } else if b.official_id == 322007 {
                    // Timmie
                    init_usage = 3;
                    (
                        "event_mask::ON_ROUND_START".to_string(),
                        "&[TriggerKind::RoundStartOps { ops: &[EffectOp::DrawCards { count: 1 }, EffectOp::GenerateDice { dice_type: DiceType::Omni, count: 1 }] }]".to_string(),
                    )
                } else {
                    let mut masks: Vec<&'static str> = Vec::new();
                    let mut trigs: Vec<String> = Vec::new();
                    for (_, ev, hbody) in &hooks {
                        let (hu, hpr) = parse_usage(hbody);
                        if hu > 0 && b.kind == "support" {
                            init_usage = hu;
                        }
                        if ev == "endPhase" && b.official_id != 311110 {
                            let e_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                            if !e_ops.is_empty() {
                                masks.push("event_mask::ON_END_PHASE");
                                trigs.push(format!(
                                    "TriggerKind::EndPhaseOps {{ ops: {} }}",
                                    emit_ops_slice(&e_ops)
                                ));
                            }
                        } else if ev == "actionPhase" && !matches!(b.official_id, 321003 | 323008) {
                            let r_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                            if !r_ops.is_empty() {
                                masks.push("event_mask::ON_ROUND_START");
                                trigs.push(format!(
                                    "TriggerKind::RoundStartOps {{ ops: {} }}",
                                    emit_ops_slice(&r_ops)
                                ));
                            }
                        } else if ev == "beforeAction" && b.official_id != 311110 {
                            if hbody.contains("CryoDendro") {
                                continue;
                            }
                            let b_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                            if !b_ops.is_empty() {
                                let pr = if hpr > 0 { hpr } else { 1 };
                                masks.push("event_mask::ON_BEFORE_ACTION");
                                trigs.push(format!(
                                    "TriggerKind::BeforeActionOps {{ per_round_limit: {pr}, ops: {} }}",
                                    emit_ops_slice(&b_ops)
                                ));
                            }
                        } else if ev == "increaseSkillDamage" || ev == "increaseDamage" {
                            if hbody.contains("variables.")
                                || hbody.contains("isUsingChargedSkill")
                                || hbody.contains("isUsingPlunging")
                                || hbody.contains("aura ===")
                                || hbody.contains("hands.length <=")
                                || hbody.contains("via.definition.id ===")
                                || hbody.contains("isReactionRelatedTo")
                                || hbody.contains("source.definition.id")
                                || hbody.contains("queryAll($.my.character).length")
                                || hbody.contains("DamageType.Cryo")
                                || hbody.contains("getReaction()")
                                || hbody.contains("AdventureCompleted")
                                || (hbody.contains("health <=") && b.official_id != 311303)
                                || b.official_id == 215012
                            {
                                continue;
                            }
                            let hdefault = select_default_branches(hbody);
                            let delta = hdefault
                                .find("increaseDamage(")
                                .and_then(|p| parse_first_int(&hdefault[p + 15..]))
                                .unwrap_or(1)
                                .clamp(1, 3) as i8;
                            let sf = parse_skill_filter(hbody);
                            let min_hp = hbody
                                .find("health >=")
                                .and_then(|p| parse_first_int(&hbody[p + 9..]))
                                .unwrap_or(0)
                                .clamp(0, 20) as u8;
                            let require_shield = hbody.contains(".tag(\"shield\")");
                            let emask = parse_damage_elem_mask(hbody);
                            let skill_only = ev == "increaseSkillDamage"
                                || hbody.contains(".caller.definition.type === \"character\"");
                            masks.push("event_mask::ON_INCREASE_DAMAGE");
                            trigs.push(format!(
                                "TriggerKind::IncreaseDamage {{ delta: {delta}, skill_filter: {sf}, elem_mask: {emask}, consume_usage: false, per_round_limit: {hpr}, min_hp: {min_hp}, require_shield: {require_shield}, skill_only: {skill_only} }}"
                            ));
                        } else if ev == "deductVoidDiceSkill"
                            || ev == "deductOmniDiceSkill"
                            || ev == "deductOmniDice"
                            || ev == "deductElementDice"
                            || ev == "deductElementDiceSkill"
                        {
                            if b.official_id == 312029
                                || b.official_id == 312025
                                || b.official_id == 312026
                                || b.official_id == 111162
                                || b.official_id == 321010
                                || b.official_id == 312045
                                || hbody.contains("isUsingPlunging")
                                || hbody.contains("variables.")
                                || hbody.contains("isInInitialPile")
                                || (ev == "deductOmniDice"
                                    && !hbody.contains("isSkillOrTalentOf")
                                    && !hbody.contains("isUseSkill"))
                            {
                                continue;
                            }
                            let charged_only = hbody.contains("isUsingChargedSkill");
                            let pr = if hpr > 0 { hpr } else { 1 };
                            let elem_filter = [
                                ("DiceType.Cryo", "DiceType::Cryo"),
                                ("DiceType.Hydro", "DiceType::Hydro"),
                                ("DiceType.Pyro", "DiceType::Pyro"),
                                ("DiceType.Electro", "DiceType::Electro"),
                                ("DiceType.Anemo", "DiceType::Anemo"),
                                ("DiceType.Geo", "DiceType::Geo"),
                                ("DiceType.Dendro", "DiceType::Dendro"),
                            ]
                            .into_iter()
                            .find(|(k, _)| hbody.contains(k))
                            .map(|(_, v)| v)
                            .unwrap_or("DiceType::Unspecified");
                            let for_talent = hbody.contains("isSkillOrTalentOf");
                            masks.push("event_mask::MODIFY_ACTION_COST");
                            trigs.push(format!(
                                "TriggerKind::ModifyCardOrSkillCost {{ for_skill: true, for_card: false, for_talent: {for_talent}, charged_only: {charged_only}, elem_filter: {elem_filter}, cost_reduction: 1, per_round_limit: {pr}, consume_usage: false }}"
                            ));
                        } else if ev == "damaged"
                            && !hbody.contains("!:e.target.isMine()")
                            && b.official_id != 111143
                            && b.official_id != 113141
                            && b.official_id != 117031
                        {
                            let mut d_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                            if hbody.contains(":generateDice(:self.master.element(), 1)") {
                                d_ops.retain(|op| {
                                    op != "EffectOp::GenerateDice { dice_type: DiceType::Unspecified, count: 1 }"
                                });
                                d_ops.push("EffectOp::GenerateSelfElementDice { count: 1 }".into());
                            }
                            if !d_ops.is_empty() {
                                let pr = if hpr > 0 {
                                    hpr
                                } else if hu > 0 {
                                    0
                                } else {
                                    1
                                };
                                masks.push("event_mask::ON_AFTER_DAMAGE");
                                trigs.push(format!(
                                    "TriggerKind::OnDamagedOps {{ per_round_limit: {pr}, ops: {} }}",
                                    emit_ops_slice(&d_ops)
                                ));
                            }
                        } else if ev == "dealReaction" && b.body.contains("elementalBlessing") {
                            if let Some(sp) = hbody.find("selectAndCreateHandCard([") {
                                let after = &hbody[sp + "selectAndCreateHandCard([".len()..];
                                let first_sym: String = after
                                    .trim_start()
                                    .chars()
                                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                                    .collect();
                                if let Some(cid) =
                                    resolve_sym(b.file_idx, &first_sym, &local_syms, &global_syms)
                                    && let Some(&cidx) = dense.cards.get(&cid)
                                {
                                    let mut rmask = 0u32;
                                    let reactions = [
                                        ("Reaction.Melt", 1u32 << 0),
                                        ("Reaction.Vaporize", 1 << 1),
                                        ("Reaction.Overloaded", 1 << 2),
                                        ("Reaction.Superconduct", 1 << 3),
                                        ("Reaction.ElectroCharged", 1 << 4),
                                        ("Reaction.Frozen", 1 << 5),
                                        ("Reaction.SwirlCryo", 1 << 6),
                                        ("Reaction.SwirlHydro", 1 << 7),
                                        ("Reaction.SwirlPyro", 1 << 8),
                                        ("Reaction.SwirlElectro", 1 << 9),
                                        ("Reaction.CrystallizeCryo", 1 << 10),
                                        ("Reaction.CrystallizeHydro", 1 << 11),
                                        ("Reaction.CrystallizePyro", 1 << 12),
                                        ("Reaction.CrystallizeElectro", 1 << 13),
                                        ("Reaction.Burning", 1 << 14),
                                        ("Reaction.Bloom", 1 << 15),
                                        ("Reaction.Quicken", 1 << 16),
                                        ("Reaction.LunarElectroCharged", 1 << 17),
                                        ("Reaction.LunarBloom", 1 << 18),
                                        ("Reaction.LunarCrystallizeHydro", 1 << 19),
                                    ];
                                    for (name, bit) in reactions {
                                        if hbody.contains(name) {
                                            rmask |= bit;
                                        }
                                    }
                                    if rmask != 0 {
                                        masks.push("event_mask::ON_AFTER_DAMAGE");
                                        trigs.push(format!(
                                            "TriggerKind::OnReactionDisposeCreateCard {{ reaction_mask: {rmask}, card_idx: {cidx} }}"
                                        ));
                                    }
                                }
                            }
                        } else if ev == "useSkill"
                            && !matches!(
                                b.official_id,
                                111092 | 111121 | 111131 | 117012 | 213171 | 214121 | 216021
                            )
                        {
                            if b.official_id == 113031 {
                                // Bennett Inspiration Field hp<=6 heal is handled directly in engine.rs
                                continue;
                            }
                            let u_ops =
                                extract_ops(b.file_idx, hbody, &local_syms, &global_syms, &dense);
                            if !u_ops.is_empty() {
                                let charged_only = hbody.contains("isUsedChargedSkill");
                                let sf = if charged_only {
                                    "Some(SkillType::Normal)"
                                } else {
                                    parse_skill_filter(hbody)
                                };
                                let pr = if hpr > 0 { hpr } else { 1 };
                                masks.push("event_mask::ON_USE_SKILL");
                                trigs.push(format!(
                                    "TriggerKind::AfterSkillOps {{ skill_filter: {sf}, per_round_limit: {pr}, trigger_on_creating_skill: false, charged_only: {charged_only}, ops: {} }}",
                                    emit_ops_slice(&u_ops)
                                ));
                            }
                        }
                    }
                    masks.sort_unstable();
                    masks.dedup();
                    let lm = if masks.is_empty() {
                        "event_mask::NONE".to_string()
                    } else {
                        masks.join(" | ")
                    };
                    let og = if trigs.is_empty() {
                        "&[]".to_string()
                    } else {
                        format!("&[{}]", trigs.join(", "))
                    };
                    (lm, og)
                };

                let extra_lmask = match b.official_id {
                    311110 => Some("event_mask::ON_END_PHASE | event_mask::ON_BEFORE_ACTION"),
                    311508 | 212011 | 323005 | 323008 | 321010 => {
                        Some("event_mask::MODIFY_ACTION_COST")
                    }
                    312025 | 312026 | 212041 | 213091 | 321019 => Some("event_mask::ON_END_PHASE"),
                    312043 | 312044 | 211111 | 213071 | 213121 | 214041 | 215012 | 216031
                    | 226051 => Some("event_mask::ON_INCREASE_DAMAGE"),
                    312045 => {
                        Some("event_mask::MODIFY_ACTION_COST | event_mask::ON_INCREASE_DAMAGE")
                    }
                    213141 => Some("event_mask::ON_REDUCE_DAMAGE"),
                    321011 => Some("event_mask::ON_END_PHASE | event_mask::ON_ROUND_START"),
                    _ => None,
                };
                let mut lmask = if let Some(extra) = extra_lmask {
                    merge_mask(&lmask, extra)
                } else {
                    lmask
                };
                if ongoing_triggers.contains("TriggerKind::ModifySwitch")
                    || matches!(b.official_id, 212011 | 217071 | 211051)
                {
                    lmask = merge_mask(&lmask, "event_mask::HAS_SWITCH_MOD");
                }
                if ongoing_triggers.contains("for_card: true")
                    || ongoing_triggers.contains("for_talent: true")
                    || matches!(
                        b.official_id,
                        312025 | 312026 | 322016 | 323005 | 321010 | 321015 | 311112
                    )
                {
                    lmask = merge_mask(&lmask, "event_mask::HAS_CARD_COST_MOD");
                }
                if ongoing_triggers.contains("for_skill: true")
                    || matches!(
                        b.official_id,
                        216141
                            | 311508
                            | 213011
                            | 312025
                            | 312026
                            | 216041
                            | 312029
                            | 311107
                            | 321012
                            | 312012
                            | 312013
                            | 212032
                            | 323008
                            | 312045
                            | 321010
                            | 321015
                    )
                {
                    lmask = merge_mask(&lmask, "event_mask::HAS_SKILL_COST_MOD");
                }
                if matches!(b.official_id, 311110 | 224041) {
                    lmask = merge_mask(&lmask, "event_mask::HAS_CUSTOM_BEFORE_ACTION");
                }
                if b.official_id == 323006 {
                    lmask = merge_mask(&lmask, "event_mask::HAS_MEMENTO_LENS");
                }
                let mut sf_parts: Vec<&'static str> = Vec::new();
                match b.official_id {
                    311104 => sf_parts.push("special_flag::HAS_FLOATING_DREAMS"),
                    311109 | 312023 | 312024 | 211111 => {
                        sf_parts.push("special_flag::HAS_VETERANS_VISAGE")
                    }
                    312004 => sf_parts.push("special_flag::HAS_GAMBLERS"),
                    312029 => sf_parts.push("special_flag::HAS_GLADIATOR"),
                    312030 => sf_parts.push("special_flag::HAS_CONDUCTORS_TOP_HAT"),
                    312025 | 312026 => sf_parts.push("special_flag::HAS_GOLDEN_TROUPE"),
                    312017 | 312018 => sf_parts.push("special_flag::HAS_GILDED_DREAMS"),
                    213011 => sf_parts.push("special_flag::HAS_DILUC_TALENT"),
                    216041 => sf_parts.push("special_flag::HAS_ALBEDO_TALENT"),
                    212171 => sf_parts.push("special_flag::HAS_COLUMBINA_TALENT"),
                    321003 => sf_parts.push("special_flag::HAS_JADE_CHAMBER"),
                    300006 => sf_parts.push("special_flag::HAS_FLAMES_OF_WAR"),
                    322021 | 322016 | 303061 | 322005 => sf_parts.push("special_flag::HAS_MAMERE"),
                    111159 => sf_parts.push("special_flag::HAS_ESCOFFIER_MEK"),
                    _ => {}
                }
                if eq_slot == "EquipmentSlot::Artifact" && lmask.contains("ON_ROUND_START") {
                    sf_parts.push("special_flag::HAS_ARTIFACT_ROUND_START");
                }
                let sflags = if sf_parts.is_empty() {
                    "special_flag::NONE".to_string()
                } else {
                    sf_parts.join(" | ")
                };

                card_entries.insert(
                    b.official_id,
                    format!(
                        "    CardDef {{ official_id: {}, name: \"{}\", kind: {}, cost: {}, is_fast: {}, is_food: {}, is_legend: {}, is_place: {}, is_token: {}, blessing_elem_mask: {}, target_kind: {}, play_filter: {}, equipment_slot: {}, weapon_tag: {}, talent_char_id: {}, play_ops: {}, initial_usage: {}, listen_mask: {}, special_flags: {}, ongoing_triggers: {} }},",
                        b.official_id,
                        clean_name,
                        kind_rust,
                        cost.to_rust(),
                        is_fast,
                        is_food,
                        is_legend,
                        is_place,
                        is_token,
                        blessing_elem_mask,
                        target_kind,
                        play_filter,
                        eq_slot,
                        weapon_tag,
                        talent_char_id,
                        emit_ops_slice(&play_ops),
                        init_usage,
                        lmask,
                        sflags,
                        ongoing_triggers
                    ),
                );
            }
            _ => {}
        }
    }

    // Authoritative built-in elemental reaction statuses & summons (inserted AFTER loop so commons.gts cannot drop element bitmasks)
    // DamageType bits: Pyro=3 (1<<3=8), Electro=4 (1<<4=16), Dendro=7 (1<<7=128)
    summon_entries.insert(
        115,
        "    SummonDef { official_id: 115, name: \"BurningFlame\", initial_usage: 1, max_usage: 2, append_usage: true, listen_mask: event_mask::ON_END_PHASE, special_flags: special_flag::NONE, trigger: TriggerKind::EndPhaseOps { ops: &[EffectOp::DamageActive { dmg_type: DamageType::Pyro, value: 1 }] } },".into(),
    );
    summon_entries.insert(
        112082,
        "    SummonDef { official_id: 112082, name: \"BountifulCore\", initial_usage: 1, max_usage: 3, append_usage: true, listen_mask: event_mask::ON_END_PHASE | event_mask::ON_DECLARE_END, special_flags: special_flag::HAS_BOUNTIFUL_CORE, trigger: TriggerKind::EndPhaseOps { ops: &[EffectOp::DamageActive { dmg_type: DamageType::Dendro, value: 2 }] } },".into(),
    );
    summon_entries.insert(
        115011,
        "    SummonDef { official_id: 115011, name: \"LargeWindSpirit\", initial_usage: 3, max_usage: 3, append_usage: false, listen_mask: event_mask::ON_END_PHASE, special_flags: special_flag::NONE, trigger: TriggerKind::EndPhaseOps { ops: &[EffectOp::DamageActive { dmg_type: DamageType::Anemo, value: 2 }] } },".into(),
    );
    status_entries.insert(
        112083,
        "    StatusDef { official_id: 112083, name: \"LingeringAeon\", initial_usage: 1, max_usage: 1, append_usage: false, duration: 0, is_combat: false, is_nightsoul: false, prepare_skill_idx: crate::types::INVALID_DEF, listen_mask: event_mask::ON_END_PHASE, special_flags: special_flag::NONE, enter_ops: &[], triggers: &[TriggerKind::EndPhaseOps { ops: &[EffectOp::DamageActive { dmg_type: DamageType::Hydro, value: 2 }] }] },".into(),
    );
    status_entries.insert(
        106,
        "    StatusDef { official_id: 106, name: \"Frozen\", initial_usage: 1, max_usage: 1, append_usage: false, duration: 1, is_combat: false, is_nightsoul: false, prepare_skill_idx: crate::types::INVALID_DEF, listen_mask: event_mask::NONE, special_flags: special_flag::HAS_FROZEN_OR_DISABLE, enter_ops: &[], triggers: &[TriggerKind::DisableSkill] },".into(),
    );
    status_entries.insert(
        111,
        "    StatusDef { official_id: 111, name: \"CrystallizeShield\", initial_usage: 1, max_usage: 2, append_usage: true, duration: 0, is_combat: true, is_nightsoul: false, prepare_skill_idx: crate::types::INVALID_DEF, listen_mask: event_mask::ON_REDUCE_DAMAGE, special_flags: special_flag::NONE, enter_ops: &[], triggers: &[TriggerKind::ReduceDamage { delta: 1, min_trigger_dmg: 1, is_shield: true, consume_usage: true }] },".into(),
    );
    status_entries.insert(
        116,
        "    StatusDef { official_id: 116, name: \"DendroCore\", initial_usage: 1, max_usage: 1, append_usage: false, duration: 0, is_combat: true, is_nightsoul: false, prepare_skill_idx: crate::types::INVALID_DEF, listen_mask: event_mask::ON_INCREASE_DAMAGE, special_flags: special_flag::NONE, enter_ops: &[], triggers: &[TriggerKind::IncreaseDamage { delta: 2, skill_filter: None, elem_mask: (1 << 3) | (1 << 4), consume_usage: true, per_round_limit: 0, min_hp: 0, require_shield: false, skill_only: false }] },".into(),
    );
    status_entries.insert(
        117,
        "    StatusDef { official_id: 117, name: \"CatalyzingField\", initial_usage: 2, max_usage: 2, append_usage: false, duration: 0, is_combat: true, is_nightsoul: false, prepare_skill_idx: crate::types::INVALID_DEF, listen_mask: event_mask::ON_INCREASE_DAMAGE, special_flags: special_flag::NONE, enter_ops: &[], triggers: &[TriggerKind::IncreaseDamage { delta: 1, skill_filter: None, elem_mask: (1 << 4) | (1 << 7), consume_usage: true, per_round_limit: 0, min_hp: 0, require_shield: false, skill_only: false }] },".into(),
    );

    let upstream_commit = std::process::Command::new("git")
        .arg("-C")
        .arg(&src_dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());

    // Emit generated_registry.rs
    let mut reg = String::with_capacity(512 * 1024);
    reg.push_str("// Copyright (C) 2026 Piovium Labs\n");
    reg.push_str("// SPDX-License-Identifier: AGPL-3.0-or-later\n");
    reg.push_str("//\n");
    reg.push_str(
        "// AUTO-GENERATED by `retaim-data-gen` from `piovium/genius-invokation` `.gts` sources.\n",
    );
    if let Some(ref sha) = upstream_commit {
        reg.push_str(&format!("// Upstream commit: {sha}\n"));
    }
    reg.push_str("// All tables are sorted by `official_id` for O(log N) binary search.\n\n");
    reg.push_str("use crate::card_def::{\n");
    reg.push_str(
        "    CardDef, CardPlayFilter, CardTargetKind, CharacterDef, DrawFilter, EffectOp, Registry, SkillDef,\n",
    );
    reg.push_str("    StatusDef, SummonDef, TriggerKind, event_mask,\n");
    reg.push_str("};\n");
    reg.push_str("use crate::dice::DiceCost;\n");
    reg.push_str("use crate::state::special_flag;\n");
    reg.push_str(
        "use crate::types::{CardKind, DamageType, DiceType, EquipmentSlot, SkillType};\n\n",
    );

    reg.push_str("static GEN_CHARACTERS: &[CharacterDef] = &[\n");
    for line in char_entries.values() {
        reg.push_str(line);
        reg.push('\n');
    }
    reg.push_str("];\n\n");

    reg.push_str("static GEN_SKILLS: &[SkillDef] = &[\n");
    for line in skill_entries.values() {
        reg.push_str(line);
        reg.push('\n');
    }
    reg.push_str("];\n\n");

    reg.push_str("static GEN_CARDS: &[CardDef] = &[\n");
    for line in card_entries.values() {
        reg.push_str(line);
        reg.push('\n');
    }
    reg.push_str("];\n\n");

    reg.push_str("static GEN_SUMMONS: &[SummonDef] = &[\n");
    for line in summon_entries.values() {
        reg.push_str(line);
        reg.push('\n');
    }
    reg.push_str("];\n\n");

    reg.push_str("static GEN_STATUSES: &[StatusDef] = &[\n");
    for line in status_entries.values() {
        reg.push_str(line);
        reg.push('\n');
    }
    reg.push_str("];\n\n");

    reg.push_str("pub static FULL_REGISTRY: Registry = Registry {\n");
    reg.push_str("    characters: GEN_CHARACTERS,\n");
    reg.push_str("    skills: GEN_SKILLS,\n");
    reg.push_str("    cards: GEN_CARDS,\n");
    reg.push_str("    summons: GEN_SUMMONS,\n");
    reg.push_str("    statuses: GEN_STATUSES,\n");
    reg.push_str(&format!(
        "    frozen_status_idx: {},\n",
        dense.statuses[&106]
    ));
    reg.push_str(&format!(
        "    crystallize_shield_idx: {},\n",
        dense.statuses[&111]
    ));
    reg.push_str(&format!(
        "    burning_flame_summon_idx: {},\n",
        dense.summons[&115]
    ));
    reg.push_str(&format!("    dendro_core_idx: {},\n", dense.statuses[&116]));
    reg.push_str(&format!(
        "    catalyze_field_idx: {},\n",
        dense.statuses[&117]
    ));
    reg.push_str(&format!(
        "    reflection_summon_idx: {},\n",
        dense.summons[&112031]
    ));
    reg.push_str(&format!(
        "    inspiration_field_idx: {},\n",
        dense.statuses[&113031]
    ));
    reg.push_str(&format!(
        "    ayaka_infusion_idx: {},\n",
        dense.statuses[&111052]
    ));
    reg.push_str(&format!(
        "    ayaka_senho_idx: {},\n",
        dense.statuses[&111054]
    ));
    reg.push_str(&format!("    oz_summon_idx: {},\n", dense.summons[&114011]));
    reg.push_str(&format!(
        "    oz01_summon_idx: {},\n",
        dense.summons[&114012]
    ));
    reg.push_str(&format!(
        "    golden_chalice_idx: {},\n",
        dense.statuses[&112081]
    ));
    reg.push_str(&format!(
        "    bountiful_core_idx: {},\n",
        dense.summons[&112082]
    ));
    reg.push_str(&format!(
        "    lingering_aeon_idx: {},\n",
        dense.statuses[&112083]
    ));
    reg.push_str(&format!(
        "    electro_infusion_idx: {},\n",
        dense.statuses[&114032]
    ));
    reg.push_str(&format!(
        "    lightning_stiletto_card_idx: {},\n",
        dense.cards[&114031]
    ));
    reg.push_str("};\n");

    fs::write(&registry_out, reg).expect("failed to write generated_registry.rs");

    // Emit generated_share_ids.rs from sibling `assets-manager/src/data/share_id.json` if present.
    let share_json = src_dir.join("../../assets-manager/src/data/share_id.json");
    if share_json.exists() {
        let share_out = registry_out
            .parent()
            .unwrap_or_else(|| Path::new("crates/retaim-core/src"))
            .join("generated_share_ids.rs");
        let n_share = emit_share_ids(&share_json, &share_out, upstream_commit.as_deref());
        println!("  share_ids:  {n_share} -> {}", share_out.display());
    }

    println!(
        "Generated FULL_REGISTRY from {} .gts files:\n  characters: {}\n  skills:     {} ({} with executable ops)\n  cards:      {}\n  summons:    {}\n  statuses:   {}",
        files.len(),
        char_entries.len(),
        skill_entries.len(),
        skills_with_ops,
        card_entries.len(),
        summon_entries.len(),
        status_entries.len(),
    );
}

fn emit_share_ids(share_json: &Path, out_path: &Path, upstream_commit: Option<&str>) -> usize {
    let raw = fs::read_to_string(share_json).expect("failed to read share_id.json");
    let mut by_share: BTreeMap<u16, u32> = BTreeMap::new();
    let mut by_official: BTreeMap<u32, u16> = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim().trim_end_matches(',');
        if let Some((k, v)) = trimmed.split_once(':') {
            let ks = k.trim().trim_matches('"');
            let vs = v.trim();
            if let (Ok(sid), Ok(oid)) = (ks.parse::<u16>(), vs.parse::<u32>()) {
                by_share.insert(sid, oid);
                by_official.entry(oid).or_insert(sid);
            }
        }
    }

    let mut out = String::with_capacity(32 * 1024);
    out.push_str("// Copyright (C) 2026 Piovium Labs\n");
    out.push_str("// SPDX-License-Identifier: AGPL-3.0-or-later\n");
    out.push_str("//\n");
    out.push_str("// AUTO-GENERATED by `retaim-data-gen` from `piovium/genius-invokation` `share_id.json`.\n");
    if let Some(sha) = upstream_commit {
        out.push_str(&format!("// Upstream commit: {sha}\n"));
    }
    out.push_str(
        "// Sorted lookup tables for O(log N) 68-char deck share code encoding/decoding.\n\n",
    );
    out.push_str("use crate::types::OfficialId;\n\n");

    out.push_str("pub static SHARE_ID_TO_OFFICIAL: &[(u16, OfficialId)] = &[\n");
    for (sid, oid) in &by_share {
        out.push_str(&format!("    ({sid}, {oid}),\n"));
    }
    out.push_str("];\n\n");

    out.push_str("pub static OFFICIAL_TO_SHARE_ID: &[(OfficialId, u16)] = &[\n");
    for (oid, sid) in &by_official {
        out.push_str(&format!("    ({oid}, {sid}),\n"));
    }
    out.push_str("];\n\n");

    out.push_str("/// Look up official card/character ID from an official 12-bit share ID.\n");
    out.push_str("#[inline]\n");
    out.push_str("pub fn share_id_to_official(share_id: u16) -> Option<OfficialId> {\n");
    out.push_str("    SHARE_ID_TO_OFFICIAL\n");
    out.push_str("        .binary_search_by_key(&share_id, |&(s, _)| s)\n");
    out.push_str("        .ok()\n");
    out.push_str("        .map(|i| SHARE_ID_TO_OFFICIAL[i].1)\n");
    out.push_str("}\n\n");

    out.push_str("/// Look up official 12-bit share ID from an official card/character ID.\n");
    out.push_str("#[inline]\n");
    out.push_str("pub fn official_to_share_id(official_id: OfficialId) -> Option<u16> {\n");
    out.push_str("    OFFICIAL_TO_SHARE_ID\n");
    out.push_str("        .binary_search_by_key(&official_id, |&(o, _)| o)\n");
    out.push_str("        .ok()\n");
    out.push_str("        .map(|i| OFFICIAL_TO_SHARE_ID[i].1)\n");
    out.push_str("}\n");

    fs::write(out_path, out).expect("failed to write generated_share_ids.rs");
    by_share.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_comments_and_extract_blocks_handle_utf8_and_strings() {
        let src = r#"
// line comment with UTF-8: 优菈 æ
/* block comment { define skill { id 999 as Ignored; }; } */
define skill {
  id 11062 as IcetideVortex;
  skillType elemental;
  cost DiceType.Cryo, 3;
  // comment with brace }
  const label = "æ } define character";
  :damage(DamageType.Cryo, 3);
};
"#;
        let stripped = strip_comments(src);
        assert!(!stripped.contains("Ignored"));
        assert!(stripped.contains("IcetideVortex"));

        let mut blocks = Vec::new();
        extract_blocks(0, src, &mut blocks);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].kind, "skill");
        assert_eq!(blocks[0].official_id, 11062);
        assert_eq!(blocks[0].name, "IcetideVortex");
    }

    #[test]
    fn parse_cost_usage_skill_filter_weapon_tag_and_hooks() {
        let skill_body = r#"
  cost DiceType.Pyro, 2;
  cost DiceType.Void, 1;
  cost DiceType.Energy, 2;
  cost DiceType.Legend, 1;
"#;
        let c = parse_cost(skill_body);
        assert_eq!(c.elem_type, "DiceType::Pyro");
        assert_eq!(c.elem_count, 2);
        assert_eq!(c.void, 1);
        assert_eq!(c.energy, 2);
        assert_eq!(c.legend, 1);

        let aligned_cost = parse_cost("cost DiceType.Aligned, 3;");
        assert_eq!(aligned_cost.aligned, 3);

        assert_eq!(parse_usage("usage 3;"), (3, 0));
        assert_eq!(parse_usage("usage perRound, 2;"), (0, 2));
        assert_eq!(
            parse_skill_filter(":e.isSkillType(\"normal\")"),
            "Some(SkillType::Normal)"
        );
        assert_eq!(
            parse_skill_filter(":e.viaSkillType(\"burst\")"),
            "Some(SkillType::Burst)"
        );
        assert_eq!(parse_skill_filter("unfiltered"), "None");
        assert_eq!(parse_weapon_tag("weapon claymore;"), 1 << 1);
        assert_eq!(parse_weapon_tag("weapon catalyst;"), 1 << 4);
        assert_eq!(parse_weapon_tag("artifact;"), 0);
        assert_eq!(parse_first_int("  -12, foo"), Some(-12));
        assert_eq!(emit_ops_slice(&[]), "&[]");
        assert_eq!(emit_ops_slice(&["A".into(), "B".into()]), "&[A, B]");

        let hook_src = r#"
  on endPhase { usage 2; :damage(DamageType.Cryo, 1); };
  once beforeFastSwitch { :e.setFastAction(); };
"#;
        let hooks = extract_hooks(hook_src);
        assert_eq!(hooks.len(), 2);
        assert!(!hooks[0].0);
        assert_eq!(hooks[0].1, "endPhase");
        assert!(hooks[1].0);
        assert_eq!(hooks[1].1, "beforeFastSwitch");
    }

    #[test]
    fn select_default_branches_picks_else_branch_cleanly() {
        let body = r#"
  if (:self.hasStatus(Foo)) {
    :damage(DamageType.Pyro, 5);
  } else {
    :damage(DamageType.Pyro, 3);
  }
"#;
        let selected = select_default_branches(body);
        assert!(selected.contains("DamageType.Pyro, 3"));
        assert!(!selected.contains("DamageType.Pyro, 5"));
    }

    #[test]
    fn parser_edge_cases_empty_unclosed_comment_and_missing_id() {
        assert_eq!(strip_comments(""), "");
        assert_eq!(strip_comments("abc /* unclosed comment"), "abc ");
        let mut blocks = Vec::new();
        extract_blocks(0, "", &mut blocks);
        assert!(blocks.is_empty());

        // Block without `id <N> as <Name>;` is safely ignored without panicking
        extract_blocks(0, "define skill { skillType normal; };", &mut blocks);
        assert!(blocks.is_empty());

        // Cost inside nested hook block must NOT overwrite top-level card cost
        let nested = "cost DiceType.Hydro, 2;\non endPhase {\n  cost DiceType.Pyro, 9;\n};\n";
        let c = parse_cost(nested);
        assert_eq!(c.elem_type, "DiceType::Hydro");
        assert_eq!(c.elem_count, 2);
    }
}
