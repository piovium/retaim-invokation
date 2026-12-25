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
            source_id: 7,
            is_skill_main_damage: main,
            damage_type: D::Cryo as i32,
            ..Default::default()
        })
    };
    let mut c = Counters::default();
    let normal = cast(pb::SkillType::Normal as i32);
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
    send(&mut c, &st, vec![hit(true)]);
    assert!(c.is_empty());
    let quill = REG.find_var_id("noUsageEffect").unwrap();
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
    let mut c = Counters::default();
    st.player[0].character[0].entity.push(entity(8, PEARL));
    st.player[0].summon = vec![entity(10, 116095), entity(11, 116096)];
    let hit = |kind| {
        M::Damage(pb::DamageEm {
            target_id: 7,
            source_id: 11,
            source_definition_id: 116096,
            damage_type: kind,
            ..Default::default()
        })
    };
    send(&mut c, &st, vec![hit(D::Piercing as i32)]);
    assert!(c.is_empty());
    send(&mut c, &st, vec![hit(D::Geo as i32)]);
    assert_eq!(
        c.values[&(8, REG.find_var_id("decreaseDamageFromSummon").unwrap())],
        1
    );
    assert_eq!(c.values[&(10, VAR_USAGEPERROUND)], 1);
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
