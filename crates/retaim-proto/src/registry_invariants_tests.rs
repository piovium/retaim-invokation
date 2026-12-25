// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Wave B3 invariant tests: verify every hardcoded entity, character, skill, and variable
// referenced by `retaim-proto` non-test code exists in `REGISTRY_V2` with expected kind,
// `var_configs`, and `visible_var`, plus pin `SHADOW_WATCHED_{HOOK,SKILL}_HASHES` so any
// upstream `.gts` rule change on shadow-watched cards fails loudly with the offending ID.

use retaim_core::REGISTRY_V2;
use retaim_core::v2::generated::meta::{SHADOW_WATCHED_HOOK_HASHES, SHADOW_WATCHED_SKILL_HASHES};
use retaim_core::v2::types::EntityKind;

fn assert_entity_spec(
    id: u32,
    kind: EntityKind,
    required_vars: &[&str],
    visible_var: Option<&str>,
) {
    let idx = REGISTRY_V2
        .find_entity(id)
        .unwrap_or_else(|| panic!("hardcoded retaim-proto entity {id} missing from REGISTRY_V2"));
    let ed = &REGISTRY_V2.entities[idx as usize];
    assert_eq!(
        ed.kind, kind,
        "entity {id} kind mismatch: got {:?}, expected {kind:?}",
        ed.kind
    );
    for &vname in required_vars {
        let vid = REGISTRY_V2
            .find_var_id(vname)
            .unwrap_or_else(|| panic!("var `{vname}` missing from VAR_NAMES"));
        assert!(
            ed.var_configs.iter().any(|vc| vc.var_id == vid),
            "entity {id} missing required var `{vname}` (var_id={vid})"
        );
    }
    if let Some(vis_name) = visible_var {
        let vid = REGISTRY_V2
            .find_var_id(vis_name)
            .unwrap_or_else(|| panic!("visible var `{vis_name}` missing from VAR_NAMES"));
        assert_eq!(
            ed.visible_var, vid,
            "entity {id} visible_var mismatch: got {}, expected `{vis_name}` ({vid})",
            ed.visible_var
        );
    }
}

#[test]
fn hardcoded_retaim_proto_entities_match_registry_invariants() {
    use EntityKind::{CombatStatus, Equipment, EventCard, Status, Summon, Support};
    let specs: &[(u32, EntityKind, &[&str], Option<&str>)] = &[
        (115, Summon, &["hintIcon", "usage"], None),
        (111072, CombatStatus, &["noUsageEffect", "usage"], None),
        (
            111141,
            Status,
            &["duration", "nightsoul"],
            Some("nightsoul"),
        ),
        (112042, Status, &["duration", "usagePerRound"], None),
        (112043, Status, &[], None),
        (
            112073,
            CombatStatus,
            &["duration", "usagePerRound", "usagePerRound1"],
            None,
        ),
        (113155, Equipment, &["usage"], None),
        (114011, Summon, &["hintIcon", "usage"], None),
        (114012, Summon, &["hintIcon", "usage"], None),
        (114041, Status, &["reliance"], Some("reliance")),
        (115071, Status, &["swirled", "usage"], None),
        (115132, Status, &["henkaku"], None),
        (115171, Status, &["duration", "normalAttackCount"], None),
        (
            116051,
            Summon,
            &["addStatusUsage", "hintIcon", "usage"],
            None,
        ),
        (116091, Summon, &["hintIcon", "usage"], None),
        (
            116092,
            Summon,
            &["hintIcon", "usage", "usagePerRound"],
            None,
        ),
        (
            116093,
            Summon,
            &["hintIcon", "usage", "usagePerRound"],
            None,
        ),
        (116094, Summon, &["hintIcon", "usage"], None),
        (
            116095,
            Summon,
            &["hintIcon", "usage", "usagePerRound"],
            Some("usage"),
        ),
        (
            116096,
            Summon,
            &["hintIcon", "usage", "usagePerRound"],
            None,
        ),
        (116146, EventCard, &[], None),
        (
            122041,
            CombatStatus,
            &[
                "card0Cost",
                "card1Cost",
                "cardCount",
                "extraMaxHealth",
                "totalMaxCost",
                "totalMaxCostCount",
            ],
            Some("cardCount"),
        ),
        (
            123031,
            Equipment,
            &["barrierUsage", "usage", "usagePerRound"],
            None,
        ),
        (123032, CombatStatus, &["blessing"], Some("blessing")),
        (124032, Status, &["decreaseDamageFromSummon", "usage"], None),
        (211081, Equipment, &[], None),
        (214012, Equipment, &["usagePerRound"], None),
        (214041, Equipment, &["usagePerRound"], None),
        (215141, Equipment, &["usagePerRound"], None),
        (216031, Equipment, &["usagePerRound"], None),
        (224031, Equipment, &[], None),
        (226051, Equipment, &["usagePerRound"], None),
        (300002, CombatStatus, &["duration", "usage"], None),
        (
            300012,
            CombatStatus,
            &["card0Id", "card1Id", "card2Id", "usage"],
            None,
        ),
        (303071, Support, &["usagePerRound"], None),
        (303102, Support, &["usagePerRound"], None),
        (303183, CombatStatus, &["duration", "usage"], None),
        (303184, CombatStatus, &["cardDefId", "usage"], None),
        (311104, Equipment, &["usagePerRound"], None),
        (
            311508,
            Equipment,
            &["lake", "usagePerRound", "usagePerRound1"],
            Some("lake"),
        ),
        (
            312020,
            Equipment,
            &["usagePerRound", "usagePerRound1"],
            None,
        ),
        (312038, Equipment, &["usagePerRound"], None),
        (
            312044,
            Equipment,
            &["usagePerRound", "usagePerRound1"],
            None,
        ),
        (
            312045,
            Equipment,
            &["usagePerRound", "usagePerRound1"],
            None,
        ),
        (321002, Support, &[], None),
        (321011, Support, &["count", "d1", "d2"], Some("count")),
        (
            321032,
            Support,
            &["exp", "stage1", "stage2", "stage3"],
            Some("exp"),
        ),
        (321033, Support, &["exp", "stage5", "stage12"], Some("exp")),
        (
            321034,
            Support,
            &["exp", "stage1", "stage2", "stage3"],
            Some("exp"),
        ),
        (321040, Support, &["exp", "stage3"], Some("exp")),
        (322005, Support, &["usage", "usagePerRound"], None),
        (322016, Support, &["usage", "usagePerRound"], None),
        (323008, Support, &["cardPlayed", "memory"], None),
        (
            330016,
            CombatStatus,
            &["usagePerRound", "usagePerRound1"],
            None,
        ),
        (332004, EventCard, &[], None),
        (332012, EventCard, &[], None),
    ];
    assert_eq!(
        specs.len(),
        SHADOW_WATCHED_HOOK_HASHES.len(),
        "entity invariant spec list must stay 1:1 with SHADOW_WATCHED_HOOK_HASHES"
    );
    for &(id, kind, vars, vis) in specs {
        assert_entity_spec(id, kind, vars, vis);
        assert!(
            SHADOW_WATCHED_HOOK_HASHES.iter().any(|&(wid, _)| wid == id),
            "entity {id} missing from SHADOW_WATCHED_HOOK_HASHES"
        );
    }
}

#[test]
fn hardcoded_retaim_proto_chars_skills_and_entity_vars_exist() {
    for cid in [1101u32, 1108, 1603, 1609, 6601, 6602, 6603, 6604] {
        assert!(
            REGISTRY_V2.find_char(cid).is_some(),
            "hardcoded character {cid} missing from REGISTRY_V2"
        );
    }
    let skill_ids = [
        11013u32, 11072, 11083, 11142, 12042, 12073, 14042, 15072, 16052, 21052, 1131551,
    ];
    assert_eq!(
        skill_ids.len(),
        SHADOW_WATCHED_SKILL_HASHES.len(),
        "skill invariant list must stay 1:1 with SHADOW_WATCHED_SKILL_HASHES"
    );
    for sid in skill_ids {
        assert!(
            REGISTRY_V2.find_skill(sid, 0).is_some(),
            "hardcoded skill ({sid}, 0) missing from REGISTRY_V2"
        );
        assert!(
            SHADOW_WATCHED_SKILL_HASHES
                .iter()
                .any(|&(wid, _)| wid == sid),
            "skill {sid} missing from SHADOW_WATCHED_SKILL_HASHES"
        );
    }
    // Every variable name referenced in `entity_vars.rs` reverse token extractors & reconcilers.
    for vname in [
        "hintIcon",
        "swirledUsage",
        "chpeDamagedUsage",
        "effect",
        "ferocity",
        "damageValue",
        "atk",
        "supports",
        "playedCard",
        "drawnCard",
        "count",
        "summons",
        "extraMaxHealth",
        "healedPts",
        "shield",
        "exp",
    ] {
        assert!(
            REGISTRY_V2.find_var_id(vname).is_some(),
            "entity_vars.rs var `{vname}` missing from REGISTRY_V2"
        );
    }
}

#[test]
fn shadow_watched_hook_and_skill_hashes_match_v730_baseline() {
    const PINNED_ENTITIES: &[(u32, u64)] = &[
        (115, 0x9E80943A7EF6E09F_u64),
        (111072, 0xE1FE6AA96705A7C3_u64),
        (111141, 0x603D7A21EE4165D6_u64),
        (112042, 0x08C6EE01ABD58CC1_u64),
        (112043, 0xA48CF1B4C31187C5_u64),
        (112073, 0x60DDB035C1FCBB71_u64),
        (113155, 0xA49552621E6A4DF2_u64),
        (114011, 0xC8928ED2B7B74604_u64),
        (114012, 0x7F74E1C02C28F154_u64),
        (114041, 0xA00A0A2C93D954F6_u64),
        (115071, 0x5830CD674D5BF80E_u64),
        (115132, 0xB88578F9EE8E00EF_u64),
        (115171, 0x5BF1493DF12DA2E2_u64),
        (116051, 0xA8808BFC50D08643_u64),
        (116091, 0xFE51427F0B501E17_u64),
        (116092, 0x34FB7104884685DC_u64),
        (116093, 0x057B3C65241D05BD_u64),
        (116094, 0xB979446A1F96193C_u64),
        (116095, 0x627C9BA2034BAD90_u64),
        (116096, 0xB0F8A1BFBE27DC2E_u64),
        (116146, 0x5E2EDD452CE32808_u64),
        (122041, 0xE04B849D2A1A903F_u64),
        (123031, 0x30062D51714E546B_u64),
        (123032, 0x09AB72F205D555AC_u64),
        (124032, 0xC95112491FE7C250_u64),
        (211081, 0xF8DB4BE5F92EC6C9_u64),
        (214012, 0xEAEF59EF892562AA_u64),
        (214041, 0xA114C59ED1FD1B56_u64),
        (215141, 0x516A8117CCBA93C2_u64),
        (216031, 0xB6F92885161E4426_u64),
        (224031, 0x64BFBA68F71E8A23_u64),
        (226051, 0x4BE729414236B8DA_u64),
        (300002, 0xD8149545AF309F82_u64),
        (300012, 0x5F6ECECCDE8A8291_u64),
        (303071, 0x4536453AC0086CC8_u64),
        (303102, 0x101396035FFDCA83_u64),
        (303183, 0x292BB66B13679BBB_u64),
        (303184, 0x01553B8643A122CB_u64),
        (311104, 0x59873A71D6C5FFD8_u64),
        (311508, 0x5452CAD038F86F55_u64),
        (312020, 0x12662C19A4267DB1_u64),
        (312038, 0x4C091FB4A464565D_u64),
        (312044, 0xAFC6608BF62B26F5_u64),
        (312045, 0xA3ECFE1FAA77BB43_u64),
        (321002, 0xE39A4C8BCC07A375_u64),
        (321011, 0x2AEA4E91699CDA45_u64),
        (321032, 0x6A55C2702C387E97_u64),
        (321033, 0x8FB88E54DA130A76_u64),
        (321034, 0x779EF5A4FDA6914A_u64),
        (321040, 0xF2921FD16C5B30FF_u64),
        (322005, 0x164F64E0E426D2A0_u64),
        (322016, 0xAD26BF7A5CCBD72B_u64),
        (323008, 0x677649ECF0E6657A_u64),
        (330016, 0x5D3271538D6AAD67_u64),
        (332004, 0x44C53BFBDDDBCCD4_u64),
        (332012, 0x8742E6467E2B94E8_u64),
    ];
    const PINNED_SKILLS: &[(u32, u64)] = &[
        (11013, 0x11871818E759598A_u64),
        (11072, 0x4DEA1518C9A572E4_u64),
        (11083, 0xD22896F163E409CC_u64),
        (11142, 0x765CE53D21BFA71C_u64),
        (12042, 0xDE9816A080C09A08_u64),
        (12073, 0xFA8395918DF69BCC_u64),
        (14042, 0x4F25B2E2A676B0BE_u64),
        (15072, 0x51BFFC464B73D07F_u64),
        (16052, 0x043ACFCC5B160966_u64),
        (21052, 0xFD3E52D3FED4CC7A_u64),
        (1131551, 0x052D87BD01967F60_u64),
    ];
    assert_eq!(
        SHADOW_WATCHED_HOOK_HASHES.len(),
        PINNED_ENTITIES.len(),
        "SHADOW_WATCHED_HOOK_HASHES length changed"
    );
    assert!(
        SHADOW_WATCHED_HOOK_HASHES
            .windows(2)
            .all(|w| w[0].0 < w[1].0),
        "SHADOW_WATCHED_HOOK_HASHES must be strictly sorted by official_id"
    );
    for (&(got_id, got_h), &(exp_id, exp_h)) in SHADOW_WATCHED_HOOK_HASHES
        .iter()
        .zip(PINNED_ENTITIES.iter())
    {
        assert_eq!(got_id, exp_id, "SHADOW_WATCHED_HOOK_HASHES ID mismatch");
        assert_eq!(
            got_h, exp_h,
            "upstream .gts AST hash changed for shadow-watched entity {got_id}: got {got_h:#018X}, expected {exp_h:#018X} — audit retaim-proto shadow rules before updating pin"
        );
    }
    assert_eq!(
        SHADOW_WATCHED_SKILL_HASHES.len(),
        PINNED_SKILLS.len(),
        "SHADOW_WATCHED_SKILL_HASHES length changed"
    );
    assert!(
        SHADOW_WATCHED_SKILL_HASHES
            .windows(2)
            .all(|w| w[0].0 < w[1].0),
        "SHADOW_WATCHED_SKILL_HASHES must be strictly sorted by official_id"
    );
    for (&(got_id, got_h), &(exp_id, exp_h)) in
        SHADOW_WATCHED_SKILL_HASHES.iter().zip(PINNED_SKILLS.iter())
    {
        assert_eq!(got_id, exp_id, "SHADOW_WATCHED_SKILL_HASHES ID mismatch");
        assert_eq!(
            got_h, exp_h,
            "upstream .gts AST hash changed for shadow-watched skill {got_id}: got {got_h:#018X}, expected {exp_h:#018X} — audit retaim-proto shadow rules before updating pin"
        );
    }
}
