// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

fn board() -> pb::State {
    pb::State {
        player: vec![pb::PlayerState {
            active_character_id: Some(7),
            dice: vec![2, 2, 4],
            character: vec![pb::CharacterState {
                id: 7,
                definition_id: 1301,
                ..Default::default()
            }],
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn entity(id: i32, definition_id: i32) -> pb::EntityState {
    pb::EntityState {
        id,
        definition_id,
        ..Default::default()
    }
}

fn entity_upr(id: i32, definition_id: i32) -> pb::EntityState {
    pb::EntityState {
        id,
        definition_id,
        has_usage_per_round: true,
        ..Default::default()
    }
}

fn send(c: &mut Counters, st: &pb::State, events: Vec<M>) {
    let n = pb::Notification {
        state: None,
        mutation: events
            .into_iter()
            .map(|m| pb::ExposedMutation { mutation: Some(m) })
            .collect(),
    };
    c.observe(Some(st), &n, 0, [PlungingKind::None; 2], [true, false]);
}

fn skill(id: i32, definition: i32, who: i32, trigger: &str) -> M {
    M::SkillUsed(pb::SkillUsedEm {
        caller_id: id,
        caller_definition_id: definition,
        skill_definition_id: definition,
        who,
        triggered_on: Some(trigger.into()),
        ..Default::default()
    })
}

#[test]
fn absorption_is_local_and_replaces_both_slots() {
    let mut c = Counters::default();
    let mut st = board();
    st.player.push(st.player[0].clone());
    let absorb = |who, dice| {
        M::ResetDice(pb::ResetDiceEm {
            who,
            dice,
            reason: pb::ResetDiceReason::Absorb as i32,
            ..Default::default()
        })
    };
    let d1 = REG.find_var_id("d1").unwrap();
    let d2 = REG.find_var_id("d2").unwrap();
    send(
        &mut c,
        &st,
        vec![absorb(0, vec![2]), skill(42, STORED_DICE, 0, "onEndPhase")],
    );
    assert_eq!(c.values[&(42, d1)], 2);
    assert_eq!(c.values[&(42, d2)], 4);
    send(
        &mut c,
        &st,
        vec![
            absorb(0, vec![2, 2]),
            skill(42, STORED_DICE, 0, "onEndPhase"),
            absorb(1, vec![2]),
            skill(43, STORED_DICE, 1, "onEndPhase"),
        ],
    );
    assert_eq!(c.values[&(42, d1)], 4);
    assert!(!c.values.contains_key(&(42, d2)));
    assert!(!c.values.contains_key(&(43, d1)));
}

#[test]
fn normal_attack_uses_pre_payment_charge_and_only_the_initiative_hit() {
    let mut st = board();
    st.player.push(pb::PlayerState {
        active_character_id: Some(17),
        character: vec![pb::CharacterState {
            id: 17,
            definition_id: 1301,
            ..Default::default()
        }],
        ..Default::default()
    });
    st.player[0].character[0].entity.push(entity(9, 312044));
    st.player[0].combat_status.push(entity(10, 111072));
    let cast = |kind| {
        M::SkillUsed(pb::SkillUsedEm {
            caller_id: 7,
            caller_definition_id: 1301,
            skill_definition_id: 13011,
            skill_type: kind,
            triggered_on: Some("initiative".into()),
            ..Default::default()
        })
    };
    let hit = |main| {
        M::Damage(pb::DamageEm {
            target_id: 17,
            source_id: 7,
            is_skill_main_damage: main,
            damage_type: D::Cryo as i32,
            ..Default::default()
        })
    };
    let mut c = Counters::default();
    let normal = cast(pb::SkillType::Normal as i32);
    let quill = REG.find_var_id("noUsageEffect").unwrap();
    send(
        &mut c,
        &st,
        vec![
            cast(pb::SkillType::Technique as i32),
            hit(true),
            normal.clone(),
            hit(false),
        ],
    );
    // `312044` is `on increaseSkillDamage` (ignores non-main `hit(false)`),
    // while `111072` is `on increaseDamage` (fires on Cryo reaction/Swirl splash too!).
    assert!(!c.values.contains_key(&(9, VAR_USAGEPERROUND)));
    assert_eq!(c.values[&(10, quill)], 0);
    c.reset_round();
    send(&mut c, &st, vec![hit(true)]);
    assert!(c.is_empty());
    for reset in [
        M::HandleEvent(pb::HandleEventEm {
            event_name: "onRoundEnd".into(),
            is_close: true,
        }),
        M::StepRound(Default::default()),
    ] {
        send(&mut c, &st, vec![normal.clone(), hit(true)]);
        assert_eq!(
            c.values[&(9, VAR_USAGEPERROUND)],
            0,
            "three dice remain, but charged was latched before payment"
        );
        assert_eq!(c.values[&(10, quill)], 0);
        send(&mut c, &st, vec![reset]);
        assert!(c.is_empty());
    }
}

#[test]
fn the_return_orders_by_original_hand_not_disposal() {
    let mut st = board();
    let mut c = Counters::default();
    st.player[0].hand_card = vec![entity(41, 332004), entity(42, 322005), entity(43, 322016)];
    let discard = |i: usize| {
        M::RemoveEntity(pb::RemoveEntityEm {
            entity: Some(st.player[0].hand_card[i].clone()),
            r#where: pb::EntityArea::Hand as i32,
            reason: pb::RemoveEntityReason::Discarded as i32,
            ..Default::default()
        })
    };
    send(
        &mut c,
        &st,
        vec![
            discard(1),
            discard(0),
            discard(2),
            skill(1, DISCARD_SLOTS, 0, "onEnter"),
        ],
    );
    for (name, value) in [
        ("card0Id", 322016),
        ("card1Id", 322005),
        ("card2Id", 332004),
    ] {
        assert_eq!(c.values[&(1, REG.find_var_id(name).unwrap())], value);
    }
}

#[test]
fn piercing_bypasses_pearl_and_doll_six_triggers_geo_counter() {
    let mut st = board();
    st.player.push(pb::PlayerState {
        active_character_id: Some(17),
        character: vec![pb::CharacterState {
            id: 17,
            definition_id: 1301,
            ..Default::default()
        }],
        ..Default::default()
    });
    let mut c = Counters::default();
    st.player[0].character[0].entity.push(entity(8, PEARL));
    st.player[0].summon = vec![entity(10, 116095), entity(11, 116096)];
    let hit = |target_id, kind| {
        M::Damage(pb::DamageEm {
            target_id,
            source_id: 11,
            source_definition_id: 116096,
            damage_type: kind,
            value: 1,
            ..Default::default()
        })
    };
    send(&mut c, &st, vec![hit(17, D::Piercing as i32)]);
    assert!(c.is_empty());
    // Self-hit increments Pearl (`on decreaseDamaged`) but must not spend 116095 (`!isDebuff`).
    send(&mut c, &st, vec![hit(7, D::Geo as i32)]);
    assert_eq!(
        c.values[&(8, REG.find_var_id("decreaseDamageFromSummon").unwrap())],
        1
    );
    assert!(!c.values.contains_key(&(10, VAR_USAGEPERROUND)));
    // Hostile hit decrements 116095.
    send(&mut c, &st, vec![hit(17, D::Geo as i32)]);
    assert_eq!(c.values[&(10, VAR_USAGEPERROUND)], 1);
}

#[test]
fn inplace_takemax_refreshes_and_equip_overridden() {
    let mut st = board();
    st.player.push(pb::PlayerState {
        active_character_id: Some(17),
        character: vec![pb::CharacterState {
            id: 17,
            definition_id: 1301,
            ..Default::default()
        }],
        ..Default::default()
    });
    let mut c = Counters::default();
    let quill = REG.find_var_id("noUsageEffect").unwrap();
    st.player[0].combat_status.push(entity(10, 111072));
    st.player[0].character[0].entity.push(entity(11, 112042));
    st.player[0].character[0].entity.push(entity(12, 214012));
    st.player[0].summon.push(entity(13, 116095));

    // Seed stale values for all 4 refresh targets.
    c.values.insert((10, quill), 0);
    c.values.insert((11, VAR_USAGEPERROUND), 1);
    c.explicit.insert((11, VAR_USAGEPERROUND));
    c.values.insert((12, VAR_USAGEPERROUND), 0);
    c.explicit.insert((12, VAR_USAGEPERROUND));
    c.values.insert((13, VAR_USAGEPERROUND), 1);
    c.explicit.insert((13, VAR_USAGEPERROUND));

    send(
        &mut c,
        &st,
        vec![
            M::SkillUsed(pb::SkillUsedEm {
                caller_id: 7,
                skill_definition_id: 11072,
                ..Default::default()
            }),
            M::SkillUsed(pb::SkillUsedEm {
                caller_id: 7,
                skill_definition_id: 12042,
                ..Default::default()
            }),
            M::ModifyEntityVar(pb::ModifyEntityVarEm {
                entity_id: 13,
                entity_definition_id: 116095,
                variable_name: "usage".into(),
                direction: pb::ModifyDirection::Increase as i32,
                ..Default::default()
            }),
            M::RemoveEntity(pb::RemoveEntityEm {
                who: 0,
                entity: Some(entity(99, 214012)),
                r#where: pb::EntityArea::Hand as i32,
                reason: pb::RemoveEntityReason::EquipOverridden as i32,
            }),
        ],
    );
    assert!(c.is_empty());
    assert!(c.explicit.is_empty());
}

#[test]
fn same_batch_remove_entity_does_not_reinsert_zombie_entry() {
    let mut st = board();
    st.player.push(pb::PlayerState {
        active_character_id: Some(17),
        character: vec![pb::CharacterState {
            id: 17,
            definition_id: 1301,
            ..Default::default()
        }],
        ..Default::default()
    });
    let mut c = Counters::default();
    st.player[0].character[0]
        .entity
        .push(entity(20, HIDDEN_DURATION));
    st.player[0].combat_status.push(entity(21, 111072));
    send(
        &mut c,
        &st,
        vec![
            M::RemoveEntity(pb::RemoveEntityEm {
                who: 0,
                entity: Some(entity(20, HIDDEN_DURATION)),
                r#where: pb::EntityArea::Character as i32,
                ..Default::default()
            }),
            M::RemoveEntity(pb::RemoveEntityEm {
                who: 0,
                entity: Some(entity(21, 111072)),
                r#where: pb::EntityArea::CombatStatus as i32,
                ..Default::default()
            }),
            skill(20, HIDDEN_DURATION, 0, "onRoundEnd"),
            M::SkillUsed(pb::SkillUsedEm {
                caller_id: 7,
                caller_definition_id: 1301,
                skill_definition_id: 13011,
                skill_type: pb::SkillType::Normal as i32,
                triggered_on: Some("initiative".into()),
                ..Default::default()
            }),
            M::Damage(pb::DamageEm {
                target_id: 17,
                source_id: 7,
                is_skill_main_damage: true,
                damage_type: D::Cryo as i32,
                ..Default::default()
            }),
        ],
    );
    assert!(c.is_empty());
}

#[test]
fn pearl_skips_zero_hit_after_earlier_character_barrier() {
    let mut st = board();
    let mut c = Counters::default();
    st.player[0].character[0].entity.push(entity(6, 311509));
    st.player[0].character[0].entity.push(entity(8, PEARL));
    st.player[0].summon.push(entity(11, 116096));
    let zero_hit = M::Damage(pb::DamageEm {
        target_id: 7,
        source_id: 11,
        source_definition_id: 116096,
        damage_type: D::Geo as i32,
        value: 0,
        ..Default::default()
    });
    send(&mut c, &st, vec![zero_hit.clone()]);
    assert!(c.is_empty());
    st.player[0].character[0].entity.remove(0);
    send(&mut c, &st, vec![zero_hit]);
    assert_eq!(
        c.values[&(8, REG.find_var_id("decreaseDamageFromSummon").unwrap())],
        1
    );
}

#[test]
fn competing_shield_and_same_instance_refresh() {
    let mut st = board();
    let mut c = Counters::default();
    st.player[0].combat_status.push(entity(8, 111));
    st.player[0].summon.push(entity(9, 116051));
    let hit = M::Damage(pb::DamageEm {
        target_id: 7,
        damage_type: D::Anemo as i32,
        ..Default::default()
    });
    send(&mut c, &st, vec![hit.clone()]);
    assert!(c.is_empty());
    st.player[0].combat_status.clear();
    send(&mut c, &st, vec![hit]);
    assert_eq!(c.values[&(9, VAR_USAGE)], 0);
    send(
        &mut c,
        &st,
        vec![M::SkillUsed(pb::SkillUsedEm {
            caller_id: 7,
            skill_definition_id: 16052,
            ..Default::default()
        })],
    );
    assert!(c.is_empty());
}

#[test]
fn pyro_scorpion_tracks_double_fire_copy_budget_and_ignores_zero_defeat_energy() {
    let mut st = board();
    let mut c = Counters::default();
    st.player[0].character[0]
        .entity
        .push(entity_upr(30, PYRO_SCORPION));

    let energy_loss = M::ModifyEntityVar(pb::ModifyEntityVarEm {
        entity_id: 7,
        entity_definition_id: 2303,
        variable_name: "energy".into(),
        variable_value: 1,
        old_value: 2,
        direction: pb::ModifyDirection::Decrease as i32,
    });
    let zero_defeat_loss = M::ModifyEntityVar(pb::ModifyEntityVarEm {
        entity_id: 7,
        entity_definition_id: 2303,
        variable_name: "energy".into(),
        variable_value: 0,
        old_value: 0,
        direction: pb::ModifyDirection::Decrease as i32,
    });
    let hit = M::Damage(pb::DamageEm {
        target_id: 7,
        source_id: 17,
        damage_type: D::Hydro as i32,
        value: 1,
        ..Default::default()
    });
    let create_blessing = M::CreateEntity(pb::CreateEntityEm {
        who: 0,
        r#where: pb::EntityArea::CombatStatus as i32,
        entity: Some(entity(31, SCORPION_BLESSING)),
        ..Default::default()
    });
    let inc_blessing = M::ModifyEntityVar(pb::ModifyEntityVarEm {
        entity_id: 31,
        entity_definition_id: SCORPION_BLESSING,
        variable_name: "blessing".into(),
        variable_value: 2,
        old_value: 1,
        direction: pb::ModifyDirection::Increase as i32,
    });

    // 0 -> 0 defeat energy decrease must NOT consume Pyro Scorpion.
    send(
        &mut c,
        &st,
        vec![create_blessing.clone(), zero_defeat_loss, hit.clone()],
    );
    assert!(c.is_empty());

    // BlazingStrike creating ScorpionBlessing without energy loss/damage must NOT consume.
    send(&mut c, &st, vec![create_blessing.clone()]);
    assert!(c.is_empty());

    // Same-batch double fire (CreateEntity + ModifyEntityVar on new id=31 with n.state == None) -> 2 -> 0.
    send(
        &mut c,
        &st,
        vec![
            create_blessing.clone(),
            inc_blessing,
            energy_loss.clone(),
            energy_loss.clone(),
            hit.clone(),
            hit.clone(),
        ],
    );
    assert_eq!(c.values[&(30, VAR_USAGEPERROUND)], 0);

    // 2-copy shared budget cap: 1 ScorpionBlessing gain consumes ONLY 1 copy even if both chars hit+lose energy.
    let mut st2 = st.clone();
    let mut ch2 = st2.player[0].character[0].clone();
    ch2.id = 8;
    ch2.entity = vec![entity_upr(32, PYRO_SCORPION)];
    st2.player[0].character.push(ch2);
    let energy_loss_8 = M::ModifyEntityVar(pb::ModifyEntityVarEm {
        entity_id: 8,
        entity_definition_id: 2303,
        variable_name: "energy".into(),
        variable_value: 1,
        old_value: 2,
        direction: pb::ModifyDirection::Decrease as i32,
    });
    let hit_8 = M::Damage(pb::DamageEm {
        target_id: 8,
        source_id: 17,
        damage_type: D::Hydro as i32,
        value: 1,
        ..Default::default()
    });
    let mut c2 = Counters::default();
    send(
        &mut c2,
        &st2,
        vec![create_blessing, energy_loss, energy_loss_8, hit, hit_8],
    );
    assert_eq!(c2.values[&(30, VAR_USAGEPERROUND)], 1);
    assert!(!c2.values.contains_key(&(32, VAR_USAGEPERROUND)));
}

#[test]
fn echoes_of_an_offering_disambiguates_separated_notifications_and_empty_pile() {
    let mut st = board();
    st.player[0].character[0]
        .entity
        .push(entity_upr(60, ECHOES_OF_AN_OFFERING));
    st.player[0].dice = vec![1; 2];
    st.player[0].hand_card = vec![entity(90, 332001); 4]; // dice <= hand

    let echo_trig = M::SkillUsed(pb::SkillUsedEm {
        who: 0,
        caller_id: 60,
        caller_definition_id: ECHOES_OF_AN_OFFERING,
        skill_definition_id: ECHOES_OF_AN_OFFERING,
        triggered_on: Some("onUseSkill".into()),
        ..Default::default()
    });
    let gen_dice = M::ResetDice(pb::ResetDiceEm {
        who: 0,
        dice: vec![1; 3],
        reason: pb::ResetDiceReason::Generate as i32,
        ..Default::default()
    });

    // Separated live notifications:
    // N17: empty-pile draw emits bare SkillUsed(312020, "onUseSkill") with dice <= hand -> VAR_USAGEPERROUND.
    let mut c = Counters::default();
    send(&mut c, &st, vec![echo_trig.clone()]);
    assert_eq!(c.values[&(60, VAR_USAGEPERROUND)], 0);
    assert!(!c.values.contains_key(&(60, VAR_USAGEPERROUND1)));

    // N20: generateDice emits ResetDice(Generate) + SkillUsed(312020, "onUseSkill") -> VAR_USAGEPERROUND1.
    send(&mut c, &st, vec![gen_dice.clone(), echo_trig.clone()]);
    assert_eq!(c.values[&(60, VAR_USAGEPERROUND)], 0);
    assert_eq!(c.values[&(60, VAR_USAGEPERROUND1)], 0);

    // Standalone generate notification only touches VAR_USAGEPERROUND1.
    let mut c2 = Counters::default();
    send(&mut c2, &st, vec![gen_dice, echo_trig]);
    assert!(!c2.values.contains_key(&(60, VAR_USAGEPERROUND)));
    assert_eq!(c2.values[&(60, VAR_USAGEPERROUND1)], 0);
}

#[test]
fn sayu_fuufuu_windwheel_recovers_and_projects_swirled_element() {
    let st = board();
    let mut c = Counters::default();
    let swirled_var = REG.find_var_id("swirled").unwrap();
    let create_fw = M::CreateEntity(pb::CreateEntityEm {
        who: 0,
        r#where: pb::EntityArea::Character as i32,
        master_character_id: Some(7),
        entity: Some(entity(70, FUUFUU_WINDWHEEL)),
    });
    let dash = M::SkillUsed(pb::SkillUsedEm {
        who: 0,
        caller_id: 7,
        caller_definition_id: 1507,
        skill_definition_id: SAYU_DASH,
        skill_type: pb::SkillType::Elemental as i32,
        triggered_on: Some("initiative".into()),
    });

    for (aura, expected) in [
        (pb::AuraType::Cryo as i32, D::Cryo as i32),
        (pb::AuraType::CryoDendro as i32, D::Cryo as i32),
        (pb::AuraType::Pyro as i32, D::Pyro as i32),
        (0, D::Anemo as i32),
    ] {
        let hit = M::Damage(pb::DamageEm {
            source_id: 7,
            target_id: 17,
            is_skill_main_damage: true,
            damage_type: D::Anemo as i32,
            old_aura: aura,
            ..Default::default()
        });
        send(&mut c, &st, vec![create_fw.clone(), dash.clone(), hit]);
        assert_eq!(c.values[&(70, swirled_var)], expected);
    }

    // Re-apply Cryo swirl and verify `Counters::project` writes it into GameV2.
    let cryo_hit = M::Damage(pb::DamageEm {
        source_id: 7,
        target_id: 17,
        is_skill_main_damage: true,
        damage_type: D::Anemo as i32,
        old_aura: pb::AuraType::Cryo as i32,
        ..Default::default()
    });
    send(&mut c, &st, vec![create_fw, dash, cryo_hit]);
    assert_eq!(c.values[&(70, swirled_var)], D::Cryo as i32);

    // Survives round reset.
    c.reset_round();
    assert_eq!(c.values[&(70, swirled_var)], D::Cryo as i32);

    // Projects cleanly onto GameV2 Sayu status entity.
    let mut proj_st = board();
    proj_st.phase = pb::PhaseType::Action as i32;
    proj_st.player[0].character[0].definition_id = 1507;
    proj_st.player[0].character[0]
        .entity
        .push(entity(70, FUUFUU_WINDWHEEL));
    for (id, def_id) in [(8, 1101), (9, 1301)] {
        proj_st.player[0].character.push(pb::CharacterState {
            id,
            definition_id: def_id,
            health: 10,
            ..Default::default()
        });
    }
    proj_st.player[0].character[0].health = 10;
    proj_st.player.push(pb::PlayerState {
        active_character_id: Some(17),
        character: vec![
            pb::CharacterState {
                id: 17,
                definition_id: 1101,
                health: 10,
                ..Default::default()
            },
            pb::CharacterState {
                id: 18,
                definition_id: 1301,
                health: 10,
                ..Default::default()
            },
            pb::CharacterState {
                id: 19,
                definition_id: 1302,
                health: 10,
                ..Default::default()
            },
        ],
        ..Default::default()
    });
    let session = crate::session::ShadowSession::new(0, None);
    let mut game = session
        .build_shadow_game(&proj_st, 0, None, None, true)
        .expect("build_shadow_game");
    assert!(c.project(&mut game, &proj_st, |_, _| false));
    let fw_ent = &game.state.players[0].characters[0].entities.as_slice()[0];
    let fw_def = &REG.entities[fw_ent.def_idx as usize];
    let slot = fw_def
        .var_configs
        .iter()
        .position(|vc| vc.var_id == swirled_var)
        .unwrap();
    assert_eq!(fw_ent.vars[slot], D::Cryo as i32);

    // RemoveEntity clears it cleanly.
    send(
        &mut c,
        &proj_st,
        vec![M::RemoveEntity(pb::RemoveEntityEm {
            who: 0,
            entity: Some(entity(70, FUUFUU_WINDWHEEL)),
            r#where: pb::EntityArea::Character as i32,
            ..Default::default()
        })],
    );
    assert!(c.is_empty());
}

#[test]
fn queued_modify_action_discounts_tracked_by_shadow_session_and_not_corrupted_by_free_skills() {
    let mut st = board();
    st.player.push(pb::PlayerState {
        active_character_id: Some(17),
        character: vec![pb::CharacterState {
            id: 17,
            definition_id: 1101,
            ..Default::default()
        }],
        ..Default::default()
    });
    st.player[0].character[0]
        .entity
        .push(entity_upr(50, 312045)); // GladiatorsFinale
    // Verify `312045` (`on increaseDamage`) consumes `VAR_USAGEPERROUND1` even on non-main splash hits.
    st.player[0].character[0].defeated = false;
    st.player.push(pb::PlayerState {
        active_character_id: Some(17),
        character: vec![pb::CharacterState {
            id: 17,
            definition_id: 1301,
            ..Default::default()
        }],
        ..Default::default()
    });
    let mut c_glad = Counters::default();
    send(
        &mut c_glad,
        &st,
        vec![
            M::SkillUsed(pb::SkillUsedEm {
                caller_id: 7,
                caller_definition_id: 1301,
                skill_definition_id: 13011,
                skill_type: pb::SkillType::Normal as i32,
                triggered_on: Some("initiative".into()),
                ..Default::default()
            }),
            M::Damage(pb::DamageEm {
                target_id: 17,
                source_id: 7,
                is_skill_main_damage: false,
                damage_type: D::Cryo as i32,
                ..Default::default()
            }),
        ],
    );
    assert_eq!(
        c_glad.values.get(&(50, VAR_USAGEPERROUND1)).copied(),
        Some(1),
        "312045 on increaseDamage must consume VAR_USAGEPERROUND1 on non-main normal splash"
    );
    st.player.pop();
    st.player[0].character[0]
        .entity
        .push(entity_upr(51, 311107)); // Tulaytullah
    st.player[0].support.push(entity_upr(40, 321004)); // DawnWinery
    st.player[0].support.push(entity_upr(80, 303052)); // VaporizeBlessingSearingBurn
    st.player[0].support.push(entity_upr(81, 3003112)); // ThunderbloomBlessingShatteringThunder

    let mut session = crate::session::ShadowSession::new(0, None);
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![],
        },
        0,
    );

    // Free requestUseSkill (e.g. Talent staged Elemental skill) emits SkillUsed(initiative)
    // WITHOUT modifyAction0/2 -> must NOT decrement any of the 5 queued discounts.
    session.observe_notification(
        &pb::Notification {
            state: Some(st.clone()),
            mutation: vec![pb::ExposedMutation {
                mutation: Some(M::SkillUsed(pb::SkillUsedEm {
                    who: 0,
                    caller_id: 7,
                    caller_definition_id: 1301,
                    skill_definition_id: 13012,
                    skill_type: pb::SkillType::Elemental as i32,
                    triggered_on: Some("initiative".into()),
                })),
            }],
        },
        0,
    );
    for id in [40, 50, 51, 80, 81] {
        let vars = session.tracked_entity_vars(id).unwrap_or(&[]);
        assert!(
            vars.iter().all(|&(k, v)| k != VAR_USAGEPERROUND || v == 2),
            "free SkillUsed corrupted entity {id}: {vars:?}"
        );
    }

    // Real queued SkillUsed(modifyAction0/2) notifications decrement each 2 -> 1 exactly.
    for (id, def_id, trig) in [
        (40, 321004, "modifyAction2"),
        (50, 312045, "modifyAction0"),
        (51, 311107, "modifyAction0"),
        (80, 303052, "modifyAction2"),
        (81, 3003112, "modifyAction2"),
    ] {
        session.observe_notification(
            &pb::Notification {
                state: Some(st.clone()),
                mutation: vec![pb::ExposedMutation {
                    mutation: Some(skill(id, def_id, 0, trig)),
                }],
            },
            0,
        );
        let vars = session.tracked_entity_vars(id).expect("tracked vars");
        assert!(
            vars.contains(&(VAR_USAGEPERROUND, 1)),
            "entity {id} ({def_id}) expected VAR_USAGEPERROUND=1, got {vars:?}"
        );
    }
}

#[test]
fn wave_b1_narwhal_122041_tracks_devoured_costs_and_ignores_hidden_opp_tunes() {
    let mut st = board();
    st.player.push(pb::PlayerState {
        active_character_id: Some(17),
        character: vec![pb::CharacterState {
            id: 17,
            definition_id: 1301,
            ..Default::default()
        }],
        combat_status: vec![entity(60, DEEP_DEVOURERS_DOMAIN)],
        ..Default::default()
    });
    st.player[0]
        .combat_status
        .push(entity(50, DEEP_DEVOURERS_DOMAIN));
    let mut c = Counters::default();
    let v_count = REG.find_var_id("cardCount").unwrap();
    let v_c0 = REG.find_var_id("card0Cost").unwrap();
    let v_c1 = REG.find_var_id("card1Cost").unwrap();
    let v_max = REG.find_var_id("totalMaxCost").unwrap();
    let v_max_cnt = REG.find_var_id("totalMaxCostCount").unwrap();
    let v_extra = REG.find_var_id("extraMaxHealth").unwrap();

    // Discard 331804 (cost 1), tune 311201 (cost 2), discard 311201 (cost 2) -> 2 distinct -> +2 extraMaxHealth.
    // Hidden opponent tune (`definition_id == 0`) MUST be ignored (no fabricated cost).
    let rm_card = |who: i32, id: i32, def_id: i32, reason: pb::RemoveEntityReason| {
        M::RemoveEntity(pb::RemoveEntityEm {
            who,
            r#where: pb::EntityArea::Hand as i32,
            reason: reason as i32,
            entity: Some(entity(id, def_id)),
        })
    };
    send(
        &mut c,
        &st,
        vec![
            rm_card(0, 701, 331804, pb::RemoveEntityReason::Discarded),
            rm_card(0, 702, 311201, pb::RemoveEntityReason::ElementalTuning),
            rm_card(0, 703, 311201, pb::RemoveEntityReason::Discarded),
            rm_card(1, 801, 0, pb::RemoveEntityReason::ElementalTuning),
        ],
    );
    assert_eq!(c.values[&(50, v_count)], 0);
    assert_eq!(c.values[&(50, v_c0)], 1);
    assert_eq!(c.values[&(50, v_c1)], 2);
    assert_eq!(c.values[&(50, v_max)], 2);
    assert_eq!(c.values[&(50, v_max_cnt)], 2);
    assert_eq!(c.values[&(50, v_extra)], 2);
    assert!(!c.values.contains_key(&(60, v_count)));

    // onEndPhase clears `extraMaxHealth` to 0 even when sharing a batch with discard #3.
    send(
        &mut c,
        &st,
        vec![
            rm_card(0, 704, 331804, pb::RemoveEntityReason::Discarded),
            rm_card(0, 705, 331804, pb::RemoveEntityReason::Discarded),
            rm_card(0, 706, 331804, pb::RemoveEntityReason::Discarded),
            M::SkillUsed(pb::SkillUsedEm {
                who: 0,
                caller_id: 50,
                caller_definition_id: DEEP_DEVOURERS_DOMAIN,
                triggered_on: Some("onEndPhase".into()),
                ..Default::default()
            }),
        ],
    );
    assert_eq!(c.values[&(50, v_extra)], 0);

    // Authoritative wire-visible pre-state `cardCount` overrides stale cached `cardCount`.
    let mut st_sync = st.clone();
    st_sync.player[0].combat_status[0].variable_name = Some("cardCount".into());
    st_sync.player[0].combat_status[0].variable_value = Some(2);
    c.values.insert((50, v_count), 0); // stale after a hidden tune
    send(
        &mut c,
        &st_sync,
        vec![rm_card(0, 707, 311201, pb::RemoveEntityReason::Discarded)],
    );
    assert_eq!(
        c.values[&(50, v_count)],
        0,
        "wire cardCount=2 + 1 visible discard must wrap to 0"
    );
    assert_eq!(
        c.values[&(50, v_extra)],
        2,
        "wire cardCount=2 with c0=1,c1=1 and cost=2 -> 2 distinct -> +2 extraMaxHealth"
    );
}

#[test]
fn wave_b1_quick_knit_splendor_candace_and_untagged_ushi_reducer() {
    // 1. Quick Knit (332012) +usage on 116095 Tamoto MUST NOT reset VAR_USAGEPERROUND.
    let mut st = board();
    st.player[0].summon.push(entity(13, 116095));
    let mut c = Counters::default();
    c.values.insert((13, VAR_USAGEPERROUND), 1);
    c.explicit.insert((13, VAR_USAGEPERROUND));
    send(
        &mut c,
        &st,
        vec![
            M::RemoveEntity(pb::RemoveEntityEm {
                who: 0,
                r#where: pb::EntityArea::Hand as i32,
                reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                entity: Some(entity(91, QUICK_KNIT)),
            }),
            M::ModifyEntityVar(pb::ModifyEntityVarEm {
                entity_id: 13,
                entity_definition_id: 116095,
                variable_name: "usage".into(),
                direction: pb::ModifyDirection::Increase as i32,
                ..Default::default()
            }),
        ],
    );
    assert_eq!(c.values.get(&(13, VAR_USAGEPERROUND)).copied(), Some(1));
    assert!(c.explicit.contains(&(13, VAR_USAGEPERROUND)));
    // 1b. Friendly Companion (116146) +usage on 116095 Tamoto MUST NOT reset VAR_USAGEPERROUND.
    send(
        &mut c,
        &st,
        vec![
            M::RemoveEntity(pb::RemoveEntityEm {
                who: 0,
                r#where: pb::EntityArea::Hand as i32,
                reason: pb::RemoveEntityReason::EventCardPlayed as i32,
                entity: Some(entity(92, FRIENDLY_COMPANION)),
            }),
            M::ModifyEntityVar(pb::ModifyEntityVarEm {
                entity_id: 13,
                entity_definition_id: 116095,
                variable_name: "usage".into(),
                direction: pb::ModifyDirection::Increase as i32,
                ..Default::default()
            }),
        ],
    );
    assert_eq!(c.values.get(&(13, VAR_USAGEPERROUND)).copied(), Some(1));
    assert!(c.explicit.contains(&(13, VAR_USAGEPERROUND)));

    // 2. Splendor (311508): consumes VAR_USAGEPERROUND1 ONLY on lake Decrease, not normal hit.
    st.player[0].character[0].entity.push(pb::EntityState {
        id: 22,
        definition_id: 311508,
        variable_name: Some("lake".into()),
        variable_value: Some(12),
        ..Default::default()
    });
    st.player.push(pb::PlayerState {
        active_character_id: Some(17),
        character: vec![pb::CharacterState {
            id: 17,
            definition_id: 1301,
            ..Default::default()
        }],
        ..Default::default()
    });
    send(
        &mut c,
        &st,
        vec![
            M::SkillUsed(pb::SkillUsedEm {
                caller_id: 7,
                caller_definition_id: 1301,
                skill_definition_id: 13011,
                skill_type: pb::SkillType::Normal as i32,
                triggered_on: Some("initiative".into()),
                ..Default::default()
            }),
            M::Damage(pb::DamageEm {
                target_id: 17,
                source_id: 7,
                is_skill_main_damage: true,
                damage_type: D::Hydro as i32,
                ..Default::default()
            }),
        ],
    );
    assert!(!c.values.contains_key(&(22, VAR_USAGEPERROUND1)));
    send(
        &mut c,
        &st,
        vec![M::ModifyEntityVar(pb::ModifyEntityVarEm {
            entity_id: 22,
            entity_definition_id: 311508,
            variable_name: "lake".into(),
            old_value: 12,
            variable_value: 0,
            direction: pb::ModifyDirection::Decrease as i32,
        })],
    );
    assert_eq!(c.values.get(&(22, VAR_USAGEPERROUND1)).copied(), Some(0));

    // 3. Candace Burst (12073) clears both VAR_USAGEPERROUND and VAR_USAGEPERROUND1 on 112073.
    st.player[0].combat_status.push(entity(33, 112073));
    c.values.insert((33, VAR_USAGEPERROUND), 0);
    c.explicit.insert((33, VAR_USAGEPERROUND));
    c.values.insert((33, VAR_USAGEPERROUND1), 0);
    c.explicit.insert((33, VAR_USAGEPERROUND1));
    send(
        &mut c,
        &st,
        vec![M::SkillUsed(pb::SkillUsedEm {
            who: 0,
            caller_id: 7,
            skill_definition_id: 12073,
            ..Default::default()
        })],
    );
    assert!(!c.values.contains_key(&(33, VAR_USAGEPERROUND)));
    assert!(!c.values.contains_key(&(33, VAR_USAGEPERROUND1)));
    assert!(!c.explicit.contains(&(33, VAR_USAGEPERROUND)));
    assert!(!c.explicit.contains(&(33, VAR_USAGEPERROUND1)));

    // 4. Ushi (116051): 0-damage hit with untagged ModifyDamage3 combat_status (112023) must not spend usage.
    st.player[0].combat_status = vec![entity(44, 112023)];
    st.player[0].summon = vec![entity(45, 116051)];
    let mut c_ushi = Counters::default();
    let zero_hit = M::Damage(pb::DamageEm {
        target_id: 7,
        value: 0,
        damage_type: D::Anemo as i32,
        ..Default::default()
    });
    send(&mut c_ushi, &st, vec![zero_hit.clone()]);
    assert!(!c_ushi.values.contains_key(&(45, VAR_USAGE)));
    st.player[0].combat_status.clear();
    send(&mut c_ushi, &st, vec![zero_hit]);
    assert_eq!(c_ushi.values.get(&(45, VAR_USAGE)).copied(), Some(0));
}

#[test]
fn wave_b5_vanarana_absorbed_matches_upstream_sort_order() {
    // 1. Non-Omni before Omni: [8, 1] -> d1 = 1, d2 = 8.
    assert_eq!(absorbed(&[8, 1], &[]), Some(vec![1, 8]));
    // 2. Higher frequency first (using frequency from `before`), non-Omni before Omni.
    assert_eq!(
        absorbed(&[8, 8, 8, 3, 2, 2], &[8, 8, 8, 3]),
        Some(vec![2, 2])
    );
    assert_eq!(absorbed(&[1, 3, 3, 4], &[1, 4]), Some(vec![3, 3]));
    assert_eq!(absorbed(&[1, 3, 3, 4], &[3, 1]), Some(vec![3, 4]));
    // 3. Anemo (5) has diceIndex = Omni + 1 = 9, so Geo (6) and Dendro (7) precede Anemo (5).
    assert_eq!(absorbed(&[5, 6, 7], &[7]), Some(vec![6, 5]));
    assert_eq!(absorbed(&[5, 6, 8], &[8]), Some(vec![6, 5]));
    assert_eq!(absorbed(&[5, 8], &[]), Some(vec![5, 8]));

    // End-to-end Counters::observe for Vanarana (321011) with before=[8, 1] -> after=[].
    let mut st = board();
    st.player[0].dice = vec![8, 1];
    st.player[0].support.push(entity(90, STORED_DICE));
    let mut c = Counters::default();
    send(
        &mut c,
        &st,
        vec![
            M::ResetDice(pb::ResetDiceEm {
                who: 0,
                dice: vec![],
                reason: pb::ResetDiceReason::Absorb as i32,
                ..Default::default()
            }),
            skill(90, STORED_DICE, 0, "onEndPhase"),
        ],
    );
    let v_d1 = REG.find_var_id("d1").unwrap();
    let v_d2 = REG.find_var_id("d2").unwrap();
    assert_eq!(c.values.get(&(90, v_d1)).copied(), Some(1));
    assert_eq!(c.values.get(&(90, v_d2)).copied(), Some(8));
}
