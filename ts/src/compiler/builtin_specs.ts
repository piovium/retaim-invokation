// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Single declarative SSOT table for all 14 compiler builtins, shared by
// `emit_registry.ts`, `emit_gts_ir_tokens.ts`, and `op_semantics.ts`.

export interface BuiltinSpec {
  readonly code: number;
  readonly irToken: string;
  readonly defaultDetEv?: string;
  readonly defaultListenTo?: string;
  readonly enableHandTriggering?: boolean;
  readonly enablePileTriggering?: boolean;
  readonly bypassDefeatedFilter?: boolean;
  readonly autoUsageVar?: string;
  readonly isBoilerplateNonDamage?: boolean;
  readonly isBoilerplateNonShield?: boolean;
  readonly busProd?: ReadonlyArray<readonly [number, number]>;
  readonly busCons?: ReadonlyArray<readonly [number, number]>;
}

export const BUILTIN_SPECS: Readonly<Record<string, BuiltinSpec>> = {
  disposeOnMasterDefeated: {
    code: 1,
    irToken: "BUILTIN_DISPOSE_MASTER_DEFEATED",
    defaultDetEv: "DetailedEvent::Defeated",
    defaultListenTo: "ListenTo::SameArea",
    bypassDefeatedFilter: true,
    isBoilerplateNonDamage: true,
    isBoilerplateNonShield: true,
  },
  roundEndCleanup: {
    code: 2,
    irToken: "BUILTIN_ROUND_END_CLEANUP",
    defaultDetEv: "DetailedEvent::RoundEnd",
    defaultListenTo: "ListenTo::All",
  },
  playCardEquipment: {
    code: 3,
    irToken: "BUILTIN_PLAY_CARD_EQUIPMENT",
  },
  playCardSupport: {
    code: 4,
    irToken: "BUILTIN_PLAY_CARD_SUPPORT",
    busProd: [[21, 0.5]],
  },
  shield: {
    code: 5,
    irToken: "BUILTIN_SHIELD",
    defaultDetEv: "DetailedEvent::DecreaseDamaged",
    busProd: [[19, 1.0]],
  },
  prepareReplace: {
    code: 6,
    irToken: "BUILTIN_PREPARE_REPLACE",
    defaultDetEv: "DetailedEvent::ReplaceActionBySkill",
    autoUsageVar: "usage",
    busProd: [[30, 0.8]],
    busCons: [[31, 0.5]],
  },
  prepareSwitch: {
    code: 7,
    irToken: "BUILTIN_PREPARE_SWITCH",
    defaultDetEv: "DetailedEvent::SwitchActive",
  },
  elementalBlessingAutoPlay: {
    code: 8,
    irToken: "BUILTIN_ELEMENTAL_BLESSING_AUTO_PLAY",
    defaultDetEv: "DetailedEvent::ActionPhase",
    enableHandTriggering: true,
    enablePileTriggering: true,
    busProd: [
      [12, 0.6],
      [30, 0.8],
    ],
  },
  selfDiscardEqualsPlay: {
    code: 9,
    irToken: "BUILTIN_SELF_DISCARD_EQUALS_PLAY",
    defaultDetEv: "DetailedEvent::SelfDiscard",
    enableHandTriggering: true,
    busProd: [[30, 0.8]],
    busCons: [[28, 1.0]],
  },
  techniqueNightsoulDispose: {
    code: 10,
    irToken: "BUILTIN_TECHNIQUE_NIGHTSOUL_DISPOSE",
    defaultDetEv: "DetailedEvent::BeforeAction",
    defaultListenTo: "ListenTo::All",
  },
  techniqueNightsoulSelfDispose: {
    code: 11,
    irToken: "BUILTIN_TECHNIQUE_NIGHTSOUL_SELF_DISPOSE",
    defaultDetEv: "DetailedEvent::SelfDispose",
  },
  nightsoulAutoDispose: {
    code: 12,
    irToken: "BUILTIN_NIGHTSOUL_AUTO_DISPOSE",
    defaultDetEv: "DetailedEvent::BeforeAction",
    defaultListenTo: "ListenTo::All",
  },
  hintSwirled: {
    code: 13,
    irToken: "BUILTIN_HINT_SWIRLED",
    defaultDetEv: "DetailedEvent::DealDamage",
    defaultListenTo: "ListenTo::SamePlayer",
    autoUsageVar: "swirledUsage",
    isBoilerplateNonDamage: true,
    busProd: [[10, 1.0]],
    busCons: [[10, 1.0]],
  },
  hintChpeDamaged: {
    code: 14,
    irToken: "BUILTIN_HINT_CHPE_DAMAGED",
    defaultDetEv: "DetailedEvent::Damaged",
    autoUsageVar: "chpeDamagedUsage",
    isBoilerplateNonDamage: true,
    busProd: [[10, 1.0]],
    busCons: [[10, 1.0]],
  },
};

export function getBuiltinSpec(name: string | undefined): BuiltinSpec | undefined {
  if (!name) return undefined;
  return Object.prototype.hasOwnProperty.call(BUILTIN_SPECS, name) ? BUILTIN_SPECS[name] : undefined;
}

export function requireBuiltinSpec(name: string): BuiltinSpec {
  const spec = getBuiltinSpec(name);
  if (!spec) {
    throw new Error(`Unknown compiler builtin \`${name}\` (add to ts/src/compiler/builtin_specs.ts)`);
  }
  return spec;
}
