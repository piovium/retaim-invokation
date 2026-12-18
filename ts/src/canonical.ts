// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

import type {
  AttachmentState,
  CharacterState,
  EntityState,
  ExtensionState,
  GameState,
  InitiativeSkillDefinition,
  PhaseType,
  PlayerState,
  Variables,
} from "@gi-tcg/core";
import type { Action, PbDiceRequirement, RpcRequest } from "@gi-tcg/typings";

export type PlayerIndex = 0 | 1;

export type PendingRpcRequest = NonNullable<RpcRequest["request"]>;

export interface PendingRpc {
  readonly who: PlayerIndex;
  readonly request: PendingRpcRequest;
}

export interface GameLike {
  readonly state: GameState;
}

export type CanonicalVars = Record<string, number>;

export interface CanonicalAttachment {
  readonly def_id: number;
  readonly vars: CanonicalVars;
}

export interface CanonicalEntity {
  readonly def_id: number;
  readonly vars: CanonicalVars;
}

export interface CanonicalCard {
  readonly def_id: number;
  readonly vars: CanonicalVars;
  readonly attachments: CanonicalAttachment[];
}

export interface CanonicalCharacter {
  readonly def_id: number;
  readonly hp: number;
  readonly max_hp: number;
  readonly alive: boolean;
  readonly energy: number;
  readonly max_energy: number;
  readonly aura: number;
  readonly extra_vars: CanonicalVars;
  readonly entities: CanonicalEntity[];
}

export interface CanonicalRoundSkillEntry {
  readonly char_def_id: number;
  readonly skill_ids: number[];
}

export interface CanonicalDamageEntry {
  readonly type: number;
  readonly value: number;
  readonly reaction: number | null;
  readonly source_def_id: number;
}

export interface CanonicalPhaseDamageLogEntry {
  readonly target_who: PlayerIndex;
  readonly target_slot: number;
  readonly target_def_id: number;
  readonly total_value: number;
  readonly cause_defeated: boolean;
  readonly damages: CanonicalDamageEntry[];
}

export interface CanonicalPhaseReactionLogEntry {
  readonly type: number;
  readonly via_who: PlayerIndex;
  readonly target_who: PlayerIndex;
  readonly target_slot: number;
  readonly target_def_id: number;
  readonly caller_def_id: number;
  readonly from_damage: boolean;
}

export interface CanonicalPlayer {
  readonly active_slot: number | null;
  readonly dice: number[];
  readonly declared_end: boolean;
  readonly legend_used: boolean;
  readonly has_defeated: boolean;
  readonly can_charged: boolean;
  readonly plunging_status: number;
  readonly skip_next_turn: boolean;
  readonly defeated_switching: boolean;
  readonly initial_pile_def_ids: number[];
  readonly round_skill_log: CanonicalRoundSkillEntry[];
  readonly phase_damage_log: CanonicalPhaseDamageLogEntry[];
  readonly phase_reaction_log: CanonicalPhaseReactionLogEntry[];
  readonly hands: CanonicalCard[];
  readonly pile: CanonicalCard[];
  readonly summons: CanonicalEntity[];
  readonly supports: CanonicalEntity[];
  readonly combat_statuses: CanonicalEntity[];
  readonly characters: CanonicalCharacter[];
}

export interface CanonicalExtension {
  readonly id: number;
  readonly state: unknown;
}

export type CanonicalTargetArea =
  | "my_char"
  | "opp_char"
  | "my_support"
  | "opp_support"
  | "my_summon"
  | "opp_summon"
  | "my_combat_status"
  | "opp_combat_status"
  | "my_hand"
  | "opp_hand"
  | "my_char_entity"
  | "opp_char_entity"
  | "unknown";

export interface CanonicalTarget {
  readonly area: CanonicalTargetArea;
  readonly slot: number;
  readonly entity_slot?: number;
  readonly def_id: number;
}

export interface CanonicalEntityLocator {
  readonly who: PlayerIndex;
  readonly area:
    | "character"
    | "char_entity"
    | "hand"
    | "hand_attachment"
    | "pile"
    | "pile_attachment"
    | "summon"
    | "support"
    | "combat_status";
  readonly slot: number;
  readonly sub_slot?: number;
  readonly def_id: number;
}

export interface CanonicalCostEntry {
  readonly type: number;
  readonly count: number;
}

export interface CanonicalUseSkillAction {
  readonly kind: "use_skill";
  readonly source: "innate" | "technique";
  readonly skill_slot: number;
  readonly skill_def_id: number;
  readonly caller_def_id: number;
  readonly targets: CanonicalTarget[];
  readonly required_cost: CanonicalCostEntry[];
  readonly is_fast: boolean;
}

export interface CanonicalPlayCardAction {
  readonly kind: "play_card";
  readonly hand_idx: number;
  readonly card_def_id: number;
  readonly targets: CanonicalTarget[];
  readonly will_be_effectless: boolean;
  readonly required_cost: CanonicalCostEntry[];
  readonly is_fast: boolean;
}

export interface CanonicalElementalTuningAction {
  readonly kind: "elemental_tuning";
  readonly hand_idx: number;
  readonly card_def_id: number;
  readonly target_dice: number;
  readonly allow_tuning_any_dice: boolean;
  readonly required_cost: CanonicalCostEntry[];
  readonly is_fast: boolean;
}

export interface CanonicalSwitchActiveAction {
  readonly kind: "switch_active";
  readonly target_slot: number;
  readonly char_def_id: number;
  readonly required_cost: CanonicalCostEntry[];
  readonly is_fast: boolean;
}

export interface CanonicalDeclareEndAction {
  readonly kind: "declare_end";
  readonly required_cost: CanonicalCostEntry[];
  readonly is_fast: boolean;
}

export type CanonicalAction =
  | CanonicalUseSkillAction
  | CanonicalPlayCardAction
  | CanonicalElementalTuningAction
  | CanonicalSwitchActiveAction
  | CanonicalDeclareEndAction;

export interface CanonicalSelectOption {
  readonly key: string;
  readonly text: string;
  readonly title: string | null;
}

export type CanonicalWaiting =
  | { readonly kind: "game_over"; readonly actor: null }
  | {
      readonly kind: "switch_hands";
      readonly actor: PlayerIndex;
      readonly hand_count: number;
    }
  | {
      readonly kind: "choose_active";
      readonly actor: PlayerIndex;
      readonly candidate_slots: number[];
    }
  | { readonly kind: "reroll_dice"; readonly actor: PlayerIndex }
  | { readonly kind: "action"; readonly actor: PlayerIndex }
  | {
      readonly kind: "select_card";
      readonly actor: PlayerIndex;
      readonly candidate_def_ids: number[];
    }
  | {
      readonly kind: "select_option";
      readonly actor: PlayerIndex;
      readonly prompt: string;
      readonly options: CanonicalSelectOption[];
    };

export interface CanonicalState {
  readonly phase: PhaseType;
  readonly prev_phase: PhaseType | null;
  readonly round: number;
  readonly current_turn: PlayerIndex;
  readonly winner: PlayerIndex | null;
  readonly rng_state: number;
  readonly waiting: CanonicalWaiting | null;
  readonly extensions: CanonicalExtension[];
  readonly players: readonly [CanonicalPlayer, CanonicalPlayer];
  readonly legal_actions: CanonicalAction[] | null;
}

const ACTION_VALIDITY_VALID = 0;

const CORE_CHARACTER_VAR_NAMES = new Set([
  "health",
  "maxHealth",
  "alive",
  "energy",
  "maxEnergy",
  "aura",
]);

export function serializeCanonicalState(
  game: GameLike,
  pendingRpc: PendingRpc | null = null,
): CanonicalState {
  return serializeCanonicalStateFromGameState(game.state, pendingRpc);
}

export function serializeCanonicalStateFromGameState(
  state: GameState,
  pendingRpc: PendingRpc | null = null,
): CanonicalState {
  const waiting = serializeWaiting(state, pendingRpc);
  const legalActions =
    pendingRpc && pendingRpc.request.$case === "action"
      ? pendingRpc.request.value.action
          .filter((a) => a.validity === ACTION_VALIDITY_VALID && a.action)
          .map((a) => canonicalizeAction(state, pendingRpc.who, a))
          .filter((a): a is CanonicalAction => a !== null)
      : null;

  return {
    phase: state.phase,
    prev_phase: state.prevPhase ?? null,
    round: state.roundNumber,
    current_turn: state.currentTurn,
    winner: state.winner ?? null,
    rng_state: state.iterators.random,
    waiting,
    extensions: [...state.extensions]
      .sort((a, b) => a.definition.id - b.definition.id)
      .map(serializeExtension),
    players: [
      serializePlayer(state, state.players[0]),
      serializePlayer(state, state.players[1]),
    ],
    legal_actions: legalActions,
  };
}

export function canonicalizeJsonValue(value: unknown): unknown {
  if (value === null || typeof value !== "object") {
    return value;
  }
  if (Array.isArray(value)) {
    return value.map(canonicalizeJsonValue);
  }
  if (value instanceof Set) {
    return [...value].map(canonicalizeJsonValue);
  }
  if (value instanceof Map) {
    return [...value.entries()]
      .sort(([ka], [kb]) => String(ka).localeCompare(String(kb)))
      .map(([k, v]) => [canonicalizeJsonValue(k), canonicalizeJsonValue(v)]);
  }
  const sorted: Record<string, unknown> = {};
  for (const key of Object.keys(value).sort()) {
    const v = (value as Record<string, unknown>)[key];
    if (typeof v !== "undefined") {
      sorted[key] = canonicalizeJsonValue(v);
    }
  }
  return sorted;
}

export function serializeRequiredCost(
  requiredCost: readonly PbDiceRequirement[],
): CanonicalCostEntry[] {
  return requiredCost
    .filter((entry) => entry.count !== 0)
    .map((entry) => ({
      type: Number(entry.type),
      count: entry.count,
    }))
    .sort((a, b) => a.type - b.type);
}

export function resolveTargetRef(
  state: GameState,
  actorWho: PlayerIndex,
  entityId: number,
): CanonicalTarget {
  const me = state.players[actorWho];
  const opp = state.players[(1 - actorWho) as PlayerIndex];

  const myCharIdx = me.characters.findIndex((c) => c.id === entityId);
  if (myCharIdx >= 0) {
    return {
      area: "my_char",
      slot: myCharIdx,
      def_id: me.characters[myCharIdx]!.definition.id,
    };
  }
  const oppCharIdx = opp.characters.findIndex((c) => c.id === entityId);
  if (oppCharIdx >= 0) {
    return {
      area: "opp_char",
      slot: oppCharIdx,
      def_id: opp.characters[oppCharIdx]!.definition.id,
    };
  }
  const mySupIdx = me.supports.findIndex((s) => s.id === entityId);
  if (mySupIdx >= 0) {
    return {
      area: "my_support",
      slot: mySupIdx,
      def_id: me.supports[mySupIdx]!.definition.id,
    };
  }
  const oppSupIdx = opp.supports.findIndex((s) => s.id === entityId);
  if (oppSupIdx >= 0) {
    return {
      area: "opp_support",
      slot: oppSupIdx,
      def_id: opp.supports[oppSupIdx]!.definition.id,
    };
  }
  const mySumIdx = me.summons.findIndex((s) => s.id === entityId);
  if (mySumIdx >= 0) {
    return {
      area: "my_summon",
      slot: mySumIdx,
      def_id: me.summons[mySumIdx]!.definition.id,
    };
  }
  const oppSumIdx = opp.summons.findIndex((s) => s.id === entityId);
  if (oppSumIdx >= 0) {
    return {
      area: "opp_summon",
      slot: oppSumIdx,
      def_id: opp.summons[oppSumIdx]!.definition.id,
    };
  }
  const myCsIdx = me.combatStatuses.findIndex((s) => s.id === entityId);
  if (myCsIdx >= 0) {
    return {
      area: "my_combat_status",
      slot: myCsIdx,
      def_id: me.combatStatuses[myCsIdx]!.definition.id,
    };
  }
  const oppCsIdx = opp.combatStatuses.findIndex((s) => s.id === entityId);
  if (oppCsIdx >= 0) {
    return {
      area: "opp_combat_status",
      slot: oppCsIdx,
      def_id: opp.combatStatuses[oppCsIdx]!.definition.id,
    };
  }
  const myHandIdx = me.hands.findIndex((h) => h.id === entityId);
  if (myHandIdx >= 0) {
    return {
      area: "my_hand",
      slot: myHandIdx,
      def_id: me.hands[myHandIdx]!.definition.id,
    };
  }
  const oppHandIdx = opp.hands.findIndex((h) => h.id === entityId);
  if (oppHandIdx >= 0) {
    return {
      area: "opp_hand",
      slot: oppHandIdx,
      def_id: opp.hands[oppHandIdx]!.definition.id,
    };
  }
  for (let ci = 0; ci < me.characters.length; ci++) {
    const ents = me.characters[ci]!.entities;
    const ei = ents.findIndex((e) => e.id === entityId);
    if (ei >= 0) {
      return {
        area: "my_char_entity",
        slot: ci,
        entity_slot: ei,
        def_id: ents[ei]!.definition.id,
      };
    }
  }
  for (let ci = 0; ci < opp.characters.length; ci++) {
    const ents = opp.characters[ci]!.entities;
    const ei = ents.findIndex((e) => e.id === entityId);
    if (ei >= 0) {
      return {
        area: "opp_char_entity",
        slot: ci,
        entity_slot: ei,
        def_id: ents[ei]!.definition.id,
      };
    }
  }
  return {
    area: "unknown",
    slot: -1,
    def_id: 0,
  };
}

export function locateEntityInState(
  state: GameState,
  entityId: number,
): CanonicalEntityLocator | null {
  for (const who of [0, 1] as const) {
    const p = state.players[who];
    const ci = p.characters.findIndex((c) => c.id === entityId);
    if (ci >= 0) {
      return {
        who,
        area: "character",
        slot: ci,
        def_id: p.characters[ci]!.definition.id,
      };
    }
    for (let charIdx = 0; charIdx < p.characters.length; charIdx++) {
      const ents = p.characters[charIdx]!.entities;
      const ei = ents.findIndex((e) => e.id === entityId);
      if (ei >= 0) {
        return {
          who,
          area: "char_entity",
          slot: charIdx,
          sub_slot: ei,
          def_id: ents[ei]!.definition.id,
        };
      }
    }
    const hi = p.hands.findIndex((h) => h.id === entityId);
    if (hi >= 0) {
      return {
        who,
        area: "hand",
        slot: hi,
        def_id: p.hands[hi]!.definition.id,
      };
    }
    for (let handIdx = 0; handIdx < p.hands.length; handIdx++) {
      const atts = p.hands[handIdx]!.attachments;
      const ai = atts.findIndex((a) => a.id === entityId);
      if (ai >= 0) {
        return {
          who,
          area: "hand_attachment",
          slot: handIdx,
          sub_slot: ai,
          def_id: atts[ai]!.definition.id,
        };
      }
    }
    const pi = p.pile.findIndex((c) => c.id === entityId);
    if (pi >= 0) {
      return {
        who,
        area: "pile",
        slot: pi,
        def_id: p.pile[pi]!.definition.id,
      };
    }
    for (let pileIdx = 0; pileIdx < p.pile.length; pileIdx++) {
      const atts = p.pile[pileIdx]!.attachments;
      const ai = atts.findIndex((a) => a.id === entityId);
      if (ai >= 0) {
        return {
          who,
          area: "pile_attachment",
          slot: pileIdx,
          sub_slot: ai,
          def_id: atts[ai]!.definition.id,
        };
      }
    }
    const sui = p.summons.findIndex((s) => s.id === entityId);
    if (sui >= 0) {
      return {
        who,
        area: "summon",
        slot: sui,
        def_id: p.summons[sui]!.definition.id,
      };
    }
    const spi = p.supports.findIndex((s) => s.id === entityId);
    if (spi >= 0) {
      return {
        who,
        area: "support",
        slot: spi,
        def_id: p.supports[spi]!.definition.id,
      };
    }
    const csi = p.combatStatuses.findIndex((s) => s.id === entityId);
    if (csi >= 0) {
      return {
        who,
        area: "combat_status",
        slot: csi,
        def_id: p.combatStatuses[csi]!.definition.id,
      };
    }
  }
  return null;
}

export function canonicalizeAction(
  state: GameState,
  who: PlayerIndex,
  action: Action,
): CanonicalAction | null {
  const inner = action.action;
  if (!inner) {
    return null;
  }
  const p = state.players[who];
  const required_cost = serializeRequiredCost(action.requiredCost);
  const is_fast = Boolean(action.isFast);

  switch (inner.$case) {
    case "declareEnd": {
      return {
        kind: "declare_end",
        required_cost,
        is_fast,
      };
    }
    case "switchActive": {
      const target_slot = p.characters.findIndex(
        (c) => c.id === inner.value.characterId,
      );
      return {
        kind: "switch_active",
        target_slot,
        char_def_id: inner.value.characterDefinitionId,
        required_cost,
        is_fast,
      };
    }
    case "useSkill": {
      const active = p.characters.find((c) => c.id === p.activeCharacterId);
      const skillDefId = inner.value.skillDefinitionId;
      const { source, skill_slot, caller_def_id } = resolveSkillOrigin(
        active,
        skillDefId,
      );
      const targets = inner.value.targetIds.map((tid) =>
        resolveTargetRef(state, who, tid),
      );
      return {
        kind: "use_skill",
        source,
        skill_slot,
        skill_def_id: skillDefId,
        caller_def_id,
        targets,
        required_cost,
        is_fast,
      };
    }
    case "playCard": {
      const hand_idx = p.hands.findIndex((h) => h.id === inner.value.cardId);
      const targets = inner.value.targetIds.map((tid) =>
        resolveTargetRef(state, who, tid),
      );
      return {
        kind: "play_card",
        hand_idx,
        card_def_id: inner.value.cardDefinitionId,
        targets,
        will_be_effectless: Boolean(inner.value.willBeEffectless),
        required_cost,
        is_fast,
      };
    }
    case "elementalTuning": {
      const hand_idx = p.hands.findIndex(
        (h) => h.id === inner.value.removedCardId,
      );
      const card_def_id =
        hand_idx >= 0 ? p.hands[hand_idx]!.definition.id : 0;
      return {
        kind: "elemental_tuning",
        hand_idx,
        card_def_id,
        target_dice: Number(inner.value.targetDice),
        allow_tuning_any_dice: Boolean(inner.value.allowTuningAnyDice),
        required_cost,
        is_fast,
      };
    }
  }
}

function resolveSkillOrigin(
  active: CharacterState | undefined,
  skillDefId: number,
): {
  readonly source: "innate" | "technique";
  readonly skill_slot: number;
  readonly caller_def_id: number;
} {
  if (!active) {
    return { source: "innate", skill_slot: -1, caller_def_id: 0 };
  }
  const innateSkills = active.definition.skills.filter(
    (s): s is InitiativeSkillDefinition =>
      s.triggerOn === "initiative" && !s.initiativeSkillConfig.hidden,
  );
  const innateIdx = innateSkills.findIndex((s) => s.id === skillDefId);
  if (innateIdx >= 0) {
    return {
      source: "innate",
      skill_slot: innateIdx,
      caller_def_id: active.definition.id,
    };
  }

  const techniqueSkills = active.entities.flatMap((ent) =>
    ent.definition.skills
      .filter(
        (s): s is InitiativeSkillDefinition =>
          s.triggerOn === "initiative" &&
          s.skillType !== "playCard" &&
          !s.initiativeSkillConfig.hidden,
      )
      .map((skill) => ({ caller: ent, skill })),
  );
  const techIdx = techniqueSkills.findIndex((t) => t.skill.id === skillDefId);
  if (techIdx >= 0) {
    return {
      source: "technique",
      skill_slot: techIdx,
      caller_def_id: techniqueSkills[techIdx]!.caller.definition.id,
    };
  }

  // Fallback including hidden initiative skills if ever exposed
  const allInnate = active.definition.skills.filter(
    (s): s is InitiativeSkillDefinition => s.triggerOn === "initiative",
  );
  const allInnateIdx = allInnate.findIndex((s) => s.id === skillDefId);
  if (allInnateIdx >= 0) {
    return {
      source: "innate",
      skill_slot: allInnateIdx,
      caller_def_id: active.definition.id,
    };
  }
  const allTech = active.entities.flatMap((ent) =>
    ent.definition.skills
      .filter(
        (s): s is InitiativeSkillDefinition =>
          s.triggerOn === "initiative" && s.skillType !== "playCard",
      )
      .map((skill) => ({ caller: ent, skill })),
  );
  const allTechIdx = allTech.findIndex((t) => t.skill.id === skillDefId);
  if (allTechIdx >= 0) {
    return {
      source: "technique",
      skill_slot: allTechIdx,
      caller_def_id: allTech[allTechIdx]!.caller.definition.id,
    };
  }

  return {
    source: "innate",
    skill_slot: -1,
    caller_def_id: active.definition.id,
  };
}

function serializeWaiting(
  state: GameState,
  pendingRpc: PendingRpc | null,
): CanonicalWaiting | null {
  if (!pendingRpc) {
    if (state.phase === "gameEnd") {
      return { kind: "game_over", actor: null };
    }
    return null;
  }
  const { who, request } = pendingRpc;
  const p = state.players[who];
  switch (request.$case) {
    case "switchHands": {
      return {
        kind: "switch_hands",
        actor: who,
        hand_count: p.hands.length,
      };
    }
    case "chooseActive": {
      const candidate_slots = request.value.candidateIds.map((cid) =>
        p.characters.findIndex((c) => c.id === cid),
      );
      return {
        kind: "choose_active",
        actor: who,
        candidate_slots,
      };
    }
    case "rerollDice": {
      return {
        kind: "reroll_dice",
        actor: who,
      };
    }
    case "action": {
      return {
        kind: "action",
        actor: who,
      };
    }
    case "selectCard": {
      return {
        kind: "select_card",
        actor: who,
        candidate_def_ids: [...request.value.candidateDefinitionIds],
      };
    }
    case "selectOption": {
      return {
        kind: "select_option",
        actor: who,
        prompt: request.value.prompt,
        options: request.value.options.map((opt) => ({
          key: opt.key,
          text: opt.text,
          title: opt.title ?? null,
        })),
      };
    }
  }
}

function serializeSortedVars(
  variables: Variables | undefined,
  excludeKeys?: ReadonlySet<string>,
): CanonicalVars {
  const out: CanonicalVars = {};
  if (!variables) {
    return out;
  }
  const keys = Object.keys(variables).sort();
  for (const key of keys) {
    if (excludeKeys?.has(key)) {
      continue;
    }
    const val = variables[key];
    if (typeof val === "number") {
      out[key] = val;
    }
  }
  return out;
}

function serializeAttachment(att: AttachmentState): CanonicalAttachment {
  return {
    def_id: att.definition.id,
    vars: serializeSortedVars(att.variables),
  };
}

function serializeEntity(ent: EntityState): CanonicalEntity {
  return {
    def_id: ent.definition.id,
    vars: serializeSortedVars(ent.variables),
  };
}

function serializeCard(card: EntityState): CanonicalCard {
  return {
    def_id: card.definition.id,
    vars: serializeSortedVars(card.variables),
    attachments: card.attachments.map(serializeAttachment),
  };
}

function serializeCharacter(ch: CharacterState): CanonicalCharacter {
  return {
    def_id: ch.definition.id,
    hp: ch.variables.health,
    max_hp: ch.variables.maxHealth,
    alive: ch.variables.alive === 1,
    energy: ch.variables.energy,
    max_energy: ch.variables.maxEnergy,
    aura: Number(ch.variables.aura),
    extra_vars: serializeSortedVars(ch.variables, CORE_CHARACTER_VAR_NAMES),
    entities: ch.entities.map(serializeEntity),
  };
}

function serializeExtension(ext: ExtensionState): CanonicalExtension {
  return {
    id: ext.definition.id,
    state: canonicalizeJsonValue(ext.state),
  };
}

function serializeRoundSkillLog(
  log: ReadonlyMap<number, number[]>,
): CanonicalRoundSkillEntry[] {
  return [...log.entries()]
    .sort(([a], [b]) => a - b)
    .map(([char_def_id, skill_ids]) => ({
      char_def_id,
      skill_ids: [...skill_ids],
    }));
}

interface DamageEventLike {
  readonly targetWho: PlayerIndex;
  readonly target: CharacterState;
  readonly damageSet: {
    readonly totalValue: number;
    readonly causeDefeated: boolean;
    readonly damages: readonly {
      readonly type: number;
      readonly value: number;
      readonly reaction: number | null;
      readonly source: { readonly definition: { readonly id: number } };
    }[];
  };
}

interface ReactionEventLike {
  readonly type: number;
  readonly viaWho: PlayerIndex;
  readonly who: PlayerIndex;
  readonly target: CharacterState;
  readonly caller: { readonly definition: { readonly id: number } };
  readonly fromDamage: boolean;
}

function isDamageEventLike(entry: unknown): entry is DamageEventLike {
  return (
    typeof entry === "object" &&
    entry !== null &&
    "damageSet" in entry &&
    "targetWho" in entry &&
    "target" in entry
  );
}

function isReactionEventLike(entry: unknown): entry is ReactionEventLike {
  return (
    typeof entry === "object" &&
    entry !== null &&
    "reactionInfo" in entry &&
    "viaWho" in entry &&
    "target" in entry
  );
}

function serializePhaseDamageLog(
  state: GameState,
  entries: readonly unknown[],
): CanonicalPhaseDamageLogEntry[] {
  return entries.filter(isDamageEventLike).map((d) => {
    const targetPlayer = state.players[d.targetWho];
    const target_slot = targetPlayer.characters.findIndex(
      (c) => c.id === d.target.id,
    );
    return {
      target_who: d.targetWho,
      target_slot,
      target_def_id: d.target.definition.id,
      total_value: d.damageSet.totalValue,
      cause_defeated: d.damageSet.causeDefeated,
      damages: d.damageSet.damages.map((dmg) => ({
        type: Number(dmg.type),
        value: dmg.value,
        reaction: dmg.reaction === null ? null : Number(dmg.reaction),
        source_def_id: dmg.source.definition.id,
      })),
    };
  });
}

function serializePhaseReactionLog(
  state: GameState,
  entries: readonly unknown[],
): CanonicalPhaseReactionLogEntry[] {
  return entries.filter(isReactionEventLike).map((r) => {
    const targetPlayer = state.players[r.who];
    const target_slot = targetPlayer.characters.findIndex(
      (c) => c.id === r.target.id,
    );
    return {
      type: Number(r.type),
      via_who: r.viaWho,
      target_who: r.who,
      target_slot,
      target_def_id: r.target.definition.id,
      caller_def_id: r.caller.definition.id,
      from_damage: Boolean(r.fromDamage),
    };
  });
}

function serializePlayer(
  state: GameState,
  player: PlayerState,
): CanonicalPlayer {
  const activeIdx = player.characters.findIndex(
    (c) => c.id === player.activeCharacterId,
  );
  return {
    active_slot: activeIdx >= 0 ? activeIdx : null,
    dice: [...player.dice].map(Number).sort((a, b) => a - b),
    declared_end: Boolean(player.declaredEnd),
    legend_used: Boolean(player.legendUsed),
    has_defeated: Boolean(player.hasDefeated),
    can_charged: Boolean(player.canCharged),
    plunging_status: Number(player.plungingStatus),
    skip_next_turn: Boolean(player.skipNextTurn),
    defeated_switching: Boolean(player.defeatedSwitching),
    initial_pile_def_ids: player.initialPile
      .map((def) => def.id)
      .sort((a, b) => a - b),
    round_skill_log: serializeRoundSkillLog(player.roundSkillLog),
    phase_damage_log: serializePhaseDamageLog(state, player.phaseDamageLog),
    phase_reaction_log: serializePhaseReactionLog(
      state,
      player.phaseReactionLog,
    ),
    hands: player.hands.map(serializeCard),
    pile: player.pile.map(serializeCard),
    summons: player.summons.map(serializeEntity),
    supports: player.supports.map(serializeEntity),
    combat_statuses: player.combatStatuses.map(serializeEntity),
    characters: player.characters.map(serializeCharacter),
  };
}
