# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reviewed 7.3 model vocabulary, not simulator aliases or executable rules."""

SOURCE = '4f9cf0ba124eccfa03829e774c9eba7ceefd9d3e'
FAMILY = {1212: 1211, 6301: 2102, 6601: 2602, 6602: 2602, 6603: 2602,
          6604: 2602, 6605: 1116, 6606: 1317}

# In tag_bit order for this revision. Keep categories independent (no ordinal distance).
TAGS = '''abyss action adventureSpot ally anemo artifact barrier blessing bondOfLife bow
calamity catalyst claymore conductive cryo dendro disableSkill electro eremite eventEffectless
fatui fontaine food geo hexenzirkel hilichurl hydro immuneControl inazuma item legend liyue
mondstadt monster natlan nightsoulsBlessing nodkrai normalAsPlunging ousia place pneuma pole
preparingSkill pyro resonance sacread shield sumeru sword talent technique weapon'''.split()

# Variable names are join keys, never learned identities. Only use a name-wide
# classification where the definitions agree. An unreviewed key must not inherit
# a guessed meaning from a suffix such as "Usage" or "Count".
GROUPS = {
    'health': 'health',
    'energy': 'energy fightingSpirit serpentsSubtlety',
    'current_cap': 'maxEnergy maxHealth',
    'remaining_usage': 'activatedUsage addStatusUsage chpeDamagedUsage createCardUsage swirledUsage totalUsage usage',
    'per_round_remaining': 'gainNightsoulPassiveUsagePerRound gainNightsoulUsagePerRound usagePerRound usagePerRound1 usagePerRound2',
    'remaining_duration': 'duration',
    'shield': 'shield',
    'bounded_counter': '''absorbedCount agile break bubble cardsPlayed clue collected conductive
        consumedNightingales crystal damage decreaseDamageFromSummon disposedCardCount drawnCard
        drawnCardCount extraDamage fishing flame forbidden healedPts inspiration intuition
        justice level longing memory nightsoul normalAttackCount pigeon progress readiness reliance
        reward star summons supports switchCount techniquesPlayedCount thought vitality''',
    'nonnegative_accumulator': '''attention blessing card0Cost card1Cost chakra damageOrHealCount
        discardOrTuneCardCount drawValue elementalSkillDrawCardsCount extraMaxHealth feather ferocity
        henkaku increasedDamage lake material oppPlayedCount organismCount playCount point reductCount
        reignite shieldValue shouldHeal solidarity spirit stack stoic surplus totalMaxCost totalMaxCostCount''',
    'boolean': '''alive canE canShot cardPlayed dealDamage deductDiceTriggered
        deductEffectHasBeenTriggeredFromThisCard disposeDrawCard fieryRebirthTriggered noUsageEffect
        shouldAttachCatalysisOfStone skillIsUsedWithKanka stage1 stage12 stage2 stage3 stage5
        talentExtraDamage triggerOnUseSkill triggerSeal triggered wateryRebirthTriggered''',
    'aura': 'aura',
    'dice_type': 'd1 d2',
    'damage_type': 'swirled',
    'card_definition_reference': 'card0Id card1Id card2Id cardDefId',
    'render_hint_icon': 'hintIcon',
    'render_only': 'hintCount',
    'extension_derived': 'experience supp',
}
BY_NAME = {name: meaning for meaning, names in GROUPS.items() for name in names.split()}
SCOPED = {
    'atk': {'enum': [114081], 'nonnegative_accumulator': [122043]},
    # Narwhal's shadow uses a transient hand-off latch. The other five
    # declarations are zero-valued barrier hints, not consumable counters.
    'barrierUsage': {'boolean': [122043], 'render_only': [123031, 221021, 311309, 311409, 311509]},
    'cardCount': {'bounded_counter': [122041, 303244], 'nonnegative_accumulator': [123052]},
    'count': {'nonnegative_accumulator': [112143, 311108, 321035],
              'bounded_counter': [211111, 312023, 312024, 321011, 322024, 3003132],
              'extension_derived': [322023]},
    'damageValue': {'nonnegative_accumulator': [2104, 121052, 221052, 221053],
                    'enum': [205, 117111], 'bounded_counter': [303122]},
    'effect': {'bounded_counter': [212, 303245],
               'nonnegative_accumulator': [301028, 301029, 301030, 301031, 301302]},
    'exp': {'bounded_counter': [321032, 321033, 321034], 'nonnegative_accumulator': [321040, 321042]},
    'increaseDmg': {'nonnegative_accumulator': [1513], 'bounded_counter': [301113]},
    'layer': {'nonnegative_accumulator': [171, 111131, 123051, 221056, 301206, 201, 202, 204],
              'extension_derived': [116113, 116114, 116115, 116116, 116117], 'bounded_counter': [301025]},
    'playedCard': {'bounded_counter': [117073, 124044], 'nonnegative_accumulator': [323007]},
}
BY_OWNER = {(owner, name): meaning for name, groups in SCOPED.items()
            for meaning, owners in groups.items() for owner in owners}


def semantic(owner, name):
    if name in BY_NAME:
        return BY_NAME[name]
    return BY_OWNER[owner, name]


# Static capabilities, not the dice rolled this round. Order matters when the
# number of free dice is smaller than the sum. Dynamic conditions stay symbolic.
FIXED_DICE = {212091: ('omni:distinct_elements_capped_3',), 321003: ('active_element:2',),
              330016: ('omni:3',)}
for i, element in enumerate('cryo hydro pyro electro anemo geo dendro'.split(), 1):
    FIXED_DICE[312002 + 100*i] = (f'{element}:2',)
for pair, owners in {
    'cryo electro': [303041, 303042, 331004], 'hydro pyro': [303051, 303052, 331005],
    'hydro dendro': [303061, 303062, 331006], 'pyro geo': [303071, 303072, 331007],
    'cryo dendro': [303081, 303082, 331008], 'electro anemo': [303091, 303092, 331009],
    'hydro anemo': [303101, 303102, 331010], 'electro dendro': [303111, 331011, 3003112],
    'pyro electro': [303121, 303122, 331012], 'pyro dendro': [303131, 331013, 3003132],
    'hydro cryo': [303141, 303142, 331014],
}.items():
    for owner in owners:
        FIXED_DICE[owner] = tuple(f'{element}:2' for element in pair.split())

# Selected *necessary* conditions reviewed against the corresponding GTS hooks.
# These are deliberately partial and keyed to a specific response, not a guess
# that a particular wire mutation consumed a charge. No filter or hook IDs.
CONDITIONS = {
    (322005, 'PlayCard'): ('food',),
    (322016, 'PlayCard'): ('ally', 'not_self'),
    (322016, 'DeductOmniDiceCard'): ('ally',),
    (321003, 'ActionPhase'): ('own_hand_le_3',),
    (115171, 'UseSkill'): ('normal',),
    (330016, 'IncreaseDamage'): ('reaction',),
    (303102, 'IncreaseDamage'): ('reaction_related_anemo',),
    (311104, 'IncreaseSkillDamage', 'SamePlayer'): ('reaction',),
    (312044, 'IncreaseSkillDamage'): ('charged',),
    (226051, 'IncreaseSkillDamage'): ('plunging',),
    (216031, 'IncreaseDamage'): ('host_hp_ge_7', 'zhongli_or_geo_summon'),
    (215141, 'IncreaseDamage'): ('host_active', 'cryo_hydro_pyro_electro'),
    (123031, 'DecreaseDamaged'): ('host_energy_positive',),
    (116051, 'DecreaseDamaged'): ('target_active',),
    (312045, 'IncreaseDamage'): ('normal', 'one_friendly_character'),
    (311508, 'IncreaseSkillDamage'): ('normal', 'lake_ge_12'),
}

# Exposure on an identified, visible instance at a resolved boundary. A
# history-dependent field can still be exact given an uninterrupted stream.
# These annotations are for auditing only, not permission to read a value.
HISTORY = {
    'usagePerRound1': [1105, 1116, 1117, 1203, 1211, 1212, 1216, 1313, 1416, 1516, 1612,
                       1614, 1710, 1712, 2205, 2206, 2303, 2403, 2504, 2703, 2704, 2705,
                       6605, 112073, 311306, 311508, 312020, 312028, 312044, 312045, 330016],
    'damageOrHealCount': [1111], 'gainNightsoulUsagePerRound': [1114],
    'activatedUsage': [1115, 1211, 1212, 1511, 1516, 1611, 2103, 2105, 2203, 2204, 2208,
                       2301, 2302, 2304, 2401, 2402, 2403, 2406, 2503, 2601, 2702, 2705],
    'canE': [1116, 6605], 'usagePerRound2': [1217], 'canShot': [1313],
    'gainNightsoulPassiveUsagePerRound': [1414], 'switchCount': [1414], 'increaseDmg': [1513],
    'discardOrTuneCardCount': [1607], 'damageValue': [2104], 'createCardUsage': [2303, 2703],
    'elementalSkillDrawCardsCount': [2503], 'shouldAttachCatalysisOfStone': [2604],
    'organismCount': [2702], 'duration': [106, 111141, 113176, 300001, 300002, 300003, 300004, 300007, 303172],
    'noUsageEffect': [111072], 'triggerOnUseSkill': [111121],
    'usage': [111164, 113158, 113175, 116051, 117083, 117104, 126054, 300001, 300011, 301032,
              301037, 301308, 302021, 302204, 303053, 303112, 303132, 303133, 303136, 303173,
              303174, 303175, 303182, 303183, 303184, 303202, 303206, 303207, 303220, 303222,
              303223, 303224, 303229, 303232, 303238, 303239, 303243, 303244, 303250, 322005, 322016],
    'usagePerRound': [112042, 112073, 116095, 123031, 211121, 212171, 213062, 214012, 214041,
                      215101, 215141, 215151, 216031, 216111, 217121, 222081, 226051, 303041,
                      303042, 303051, 303052, 303071, 303082, 303102, 303131, 311104, 311107,
                      311109, 311207, 311306, 311503, 311506, 311508, 312001, 312005, 312018,
                      312020, 312031, 312033, 312038, 312043, 312044, 312045, 321004, 322035,
                      330016, 3003112],
    'triggerSeal': [113081], 'dealDamage': [115062], 'swirled': [115071],
    'normalAttackCount': [115171], 'talentExtraDamage': [121011], 'card0Cost': [122041],
    'card1Cost': [122041], 'totalMaxCost': [122041], 'totalMaxCostCount': [122041],
    'barrierUsage': [122043], 'decreaseDamageFromSummon': [124032],
    'deductEffectHasBeenTriggeredFromThisCard': [212061], 'card0Id': [300012],
    'card1Id': [300012], 'card2Id': [300012], 'triggered': [302303], 'cardDefId': [303184],
    'deductDiceTriggered': [313006], 'd1': [321011], 'd2': [321011], 'cardPlayed': [323008],
}

# Highest annotated impact of a random choice on its chain, not a probability.
# Historical chain labels have incomplete coverage. Keep them out of the default
# encoder; absence means unclassified (never infer determinism).
RANDOM_IMPACT = {
    'direct_only': [1217, 1614, 1711, 205, 111159, 112152, 112171, 115113, 115114, 115115,
                    115116, 115117, 115172, 214171, 216042, 227021, 301022, 301038, 302213,
                    302226, 302227, 302228, 303041, 303230, 303244, 303248, 311110, 311506,
                    321018, 321022, 321023, 321024, 321033, 321035, 321038, 321043, 322030,
                    322033, 323001, 330002, 330012, 330013, 331721, 332019, 332031, 332054, 332062],
    'conditional_sequence': [1312, 1313, 1315, 1403, 1511, 1608, 1611, 1706, 1709, 2105, 2204,
        2207, 2305, 2405, 2503, 2504, 2702, 2705, 6605, 111092, 111122, 111161, 111163, 112091,
        113081, 113156, 115112, 115118, 115142, 116081, 116082, 116112, 117071, 117082, 121051,
        123061, 124032, 124051, 211121, 213151, 215071, 215161, 216061, 216081, 216101, 216141,
        217091, 217121, 224021, 224051, 227041, 227051, 300009, 300010, 300012, 301020, 301030,
        301044, 302206, 302207, 302208, 302209, 302211, 302212, 302214, 302215, 302219, 302223,
        302224, 302225, 303082, 303121, 303182, 303223, 303237, 303250, 311105,
        311207, 311309, 311409, 311509, 312017, 312018, 312019, 312020, 312021, 312022, 312023,
        312024, 312028, 312030, 313002, 313004, 313005, 313006, 313009, 313010, 321001, 321015,
        321016, 321027, 321037, 321039, 321040, 321042, 322003, 322004, 322005, 322007, 322008,
        322009, 322016, 322019, 322021, 322023, 322025, 322026, 322027, 322029, 322031, 323002,
        323004, 323007, 323008, 330005, 330011, 331004, 331005, 331006, 331007, 331008, 331009,
        331010, 331011, 331012, 331013, 331804, 332004, 332020, 332028, 332029,
        332032, 332033, 332034, 332035, 332040, 332043, 332044, 332045, 332046, 332049,
        332050, 332055, 332057, 332059, 332060, 332061, 332065, 332067, 333020, 333027],
    'whole_sequence': [1609, 2201, 2206, 2704, 111131, 113155, 212141, 302216, 302217, 302229,
                       302230, 302231, 321029, 321034, 332015, 332016, 332041, 332063, 333030],
}
