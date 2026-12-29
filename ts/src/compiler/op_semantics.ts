// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Shared typed semantic extraction helpers for Retaim-v9/v10 (`static_sem_v{9,10}.bin` & `gts_bus_v{9,10}.bin`).
// Eliminates substring false positives (`onDamageOrHeal`, `.includes("damage")`, `"polearm"` typo),
// resolves ESTree `MemberExpression` enums (`DamageType.*`, `DiceType.*`), fixes upstream arg-index
// extraction (`:e.fixDice`, `:convertDice`, `:attachCostReduction`, `:createPileCards`, `:generateDice`),
// and consumes `sk.hook.filters`, `sk.hook.queries`, `stagedHooks`, `snippets`, and `builtins`.
// Legacy v6/v7 `static_sem.bin` and `gts_bus.bin` remain untouched for 0.0 ULP benchmark isolation.

import { VOCAB_SIZE } from "./generated_schema.ts";
import { getBuiltinSpec, requireBuiltinSpec } from "./builtin_specs.ts";

export const BUS_DIM_V9 = 32;

// Upstream `DamageType` enum (`crates/retaim-core/src/v2/types.rs` `DamageKind`).
export const DAMAGE_TYPE_MAP: Readonly<Record<string, number>> = {
  Physical: 0,
  Cryo: 1,
  Hydro: 2,
  Pyro: 3,
  Electro: 4,
  Anemo: 5,
  Geo: 6,
  Dendro: 7,
  Piercing: 8,
  Heal: 9,
};

// Upstream `DiceType` enum (`crates/retaim-core/src/v2/types.rs` `DiceKind`).
export const DICE_TYPE_MAP: Readonly<Record<string, number>> = {
  Void: 0,
  Cryo: 1,
  Hydro: 2,
  Pyro: 3,
  Electro: 4,
  Anemo: 5,
  Geo: 6,
  Dendro: 7,
  Omni: 8,
  Aligned: 8,
  Energy: 9,
  SpecialEnergy: 11,
};

// ReactionType -> reaction bus channels 8..11:
//  8: Amp (Melt, Vaporize)
//  9: Cryo-control (Frozen, Superconduct)
// 10: Transformative (Swirl*, Crystallize*, Overloaded, ElectroCharged, LunarElectroCharged, LunarCrystallize*)
// 11: Dendro / Burning / LunarBloom
const REACTION_NAME_TO_BUS: Readonly<Record<string, number>> = {
  Melt: 8,
  Vaporize: 8,
  Frozen: 9,
  Superconduct: 9,
  Swirl: 10,
  SwirlCryo: 10,
  SwirlHydro: 10,
  SwirlPyro: 10,
  SwirlElectro: 10,
  Crystallize: 10,
  CrystallizeCryo: 10,
  CrystallizeHydro: 10,
  CrystallizePyro: 10,
  CrystallizeElectro: 10,
  Overloaded: 10,
  ElectroCharged: 10,
  LunarElectroCharged: 10,
  LunarCrystallize: 10,
  LunarCrystallizeHydro: 10,
  Bloom: 11,
  LunarBloom: 11,
  Burning: 11,
  Quicken: 11,
  Catalyze: 11,
};

const DAMAGE_KIND_TO_BUS: Readonly<Record<number, number>> = {
  0: 7,
  1: 0,
  2: 1,
  3: 2,
  4: 3,
  5: 4,
  6: 5,
  7: 6,
  8: 7,
  9: 18,
};

const ELEM_TAG_TO_BUS: Readonly<Record<string, number>> = {
  cryo: 0,
  hydro: 1,
  pyro: 2,
  electro: 3,
  anemo: 4,
  geo: 5,
  dendro: 6,
  physical: 7,
  piercing: 7,
};

function unwrapTsNode(node: unknown): Record<string, unknown> | null {
  let cur = node;
  while (cur && typeof cur === "object") {
    const rec = cur as Record<string, unknown>;
    const t = rec.type;
    if (
      t === "TSAsExpression" ||
      t === "TSNonNullExpression" ||
      t === "ParenthesizedExpression" ||
      t === "ChainExpression"
    ) {
      cur = rec.expression;
      continue;
    }
    return rec;
  }
  return null;
}

/** Resolve a numeric literal or `Enum.Member` AST node (e.g. `DamageType.Cryo`, `DiceType.Omni`). */
export function resolveAstEnumOrNum(
  node: unknown,
  enumMap?: Readonly<Record<string, number>>,
): number | null {
  const rec = unwrapTsNode(node);
  if (!rec) return null;
  if (rec.type === "Literal" && typeof rec.value === "number" && Number.isFinite(rec.value)) {
    return Math.abs(rec.value);
  }
  if (rec.type === "UnaryExpression" && rec.operator === "-" && rec.argument) {
    const v = resolveAstEnumOrNum(rec.argument, enumMap);
    return v !== null ? v : null;
  }
  if (rec.type === "MemberExpression" && enumMap) {
    const obj = unwrapTsNode(rec.object);
    const prop = unwrapTsNode(rec.property);
    if (obj?.type === "Identifier" && prop?.type === "Identifier") {
      const objName = String(obj.name ?? "");
      const propName = String(prop.name ?? "");
      if (
        (enumMap === DAMAGE_TYPE_MAP && objName === "DamageType") ||
        (enumMap === DICE_TYPE_MAP && objName === "DiceType")
      ) {
        const hit = enumMap[propName];
        if (hit !== undefined) return hit;
      }
    }
  }
  return null;
}

/** Resolve a dice-count or resource-count numeric value using exact upstream parameter indices. */
export function resolveDiceCountArg(
  opName: string,
  args: readonly unknown[],
  isAst: boolean,
): number | null {
  const numAt = (idx: number): number | null => {
    const a = args[idx];
    if (a === undefined || a === null) return null;
    if (!isAst) {
      if (typeof a === "number" && Number.isFinite(a)) return Math.abs(a);
      if (a === "all" && opName.endsWith("convertDice")) return 8;
      return null;
    }
    const rec = unwrapTsNode(a);
    if (rec?.type === "Literal" && rec.value === "all" && opName.endsWith("convertDice")) {
      return 8;
    }
    return resolveAstEnumOrNum(a);
  };
  const norm = opName.startsWith(":e.") ? opName.slice(3) : opName.startsWith(":") ? opName.slice(1) : opName;
  switch (norm) {
    case "fixDice":
    case "convertDice":
    case "attachCostReduction":
    case "createPileCards":
    case "generateDice":
    case "deductCost":
      return numAt(1);
    case "deductOmniCost":
    case "deductVoidCost":
    case "deductElementDice":
    case "addRerollCount":
    case "rerollDice":
      return numAt(0);
    case "deductAllCost":
      return 1;
    default:
      return numAt(0);
  }
}

export interface SemFastOpIr {
  op: string;
  args?: unknown[];
}

export type SemQueryRefIr = number | { readonly queryId?: number; readonly kind?: string };

export interface SemFilterIr {
  kind?: string;
  source?: string;
  ast?: unknown;
  queries?: SemQueryRefIr[];
}

export interface SemHookIr {
  classification?: string;
  ops?: SemFastOpIr[];
  filters?: SemFilterIr[];
  queries?: SemQueryRefIr[];
  source?: string;
  ast?: unknown;
  referencedSymbols?: Record<string, number>;
}

function extractQueryId(q: SemQueryRefIr | undefined): number | undefined {
  if (q === undefined) return undefined;
  if (typeof q === "number" && Number.isFinite(q)) return q;
  if (
    q &&
    typeof q === "object" &&
    typeof q.queryId === "number" &&
    Number.isFinite(q.queryId)
  ) {
    return q.queryId;
  }
  throw new Error(`Invalid SemQueryRefIr entry: ${JSON.stringify(q)}`);
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function assertFiniteNumber(v: unknown, ctx: string): number {
  if (typeof v !== "number" || !Number.isFinite(v)) {
    throw new Error(`Invalid ${ctx}: expected finite number, got ${typeof v}`);
  }
  return v;
}

function assertValidQueryRef(q: unknown, ctx: string): void {
  if (typeof q === "number" && Number.isFinite(q)) return;
  if (isPlainObject(q) && typeof q.queryId === "number" && Number.isFinite(q.queryId)) {
    return;
  }
  throw new Error(
    `Invalid ${ctx}: expected finite queryId number or { queryId: number }, got ${JSON.stringify(q)}`,
  );
}

function assertOptionalStringArray(v: unknown, ctx: string): void {
  if (v === undefined || v === null) return;
  if (!Array.isArray(v)) {
    throw new Error(`Invalid ${ctx}: expected array`);
  }
  for (let i = 0; i < v.length; i++) {
    if (typeof v[i] !== "string") {
      throw new Error(`Invalid ${ctx}[${i}]: expected string, got ${typeof v[i]}`);
    }
  }
}

function assertValidSemHookIr(hook: unknown, ctx: string): void {
  if (hook === undefined || hook === null) return;
  if (!isPlainObject(hook)) {
    throw new Error(`Invalid ${ctx}: expected object`);
  }
  if (hook.ast !== undefined && hook.ast !== null && !Array.isArray(hook.ast)) {
    throw new Error(`Invalid ${ctx}.ast: expected array`);
  }
  if (hook.ops !== undefined) {
    if (!Array.isArray(hook.ops)) {
      throw new Error(`Invalid ${ctx}.ops: expected array`);
    }
    for (let i = 0; i < hook.ops.length; i++) {
      const fop = hook.ops[i];
      if (!isPlainObject(fop) || typeof fop.op !== "string") {
        throw new Error(`Invalid ${ctx}.ops[${i}]: expected { op: string }`);
      }
      if (fop.args !== undefined) {
        if (!Array.isArray(fop.args)) {
          throw new Error(`Invalid ${ctx}.ops[${i}].args: expected array`);
        }
        for (let j = 0; j < fop.args.length; j++) {
          const arg = fop.args[j];
          if (typeof arg === "number" && !Number.isFinite(arg)) {
            throw new Error(`Invalid ${ctx}.ops[${i}].args[${j}]: non-finite number`);
          }
        }
      }
    }
  }
  if (hook.queries !== undefined) {
    if (!Array.isArray(hook.queries)) {
      throw new Error(`Invalid ${ctx}.queries: expected array`);
    }
    for (let i = 0; i < hook.queries.length; i++) {
      assertValidQueryRef(hook.queries[i], `${ctx}.queries[${i}]`);
    }
  }
  if (hook.filters !== undefined) {
    if (!Array.isArray(hook.filters)) {
      throw new Error(`Invalid ${ctx}.filters: expected array`);
    }
    for (let i = 0; i < hook.filters.length; i++) {
      const f = hook.filters[i];
      if (!isPlainObject(f)) {
        throw new Error(`Invalid ${ctx}.filters[${i}]: expected object`);
      }
      if (f.ast !== undefined && f.ast !== null && !isPlainObject(f.ast)) {
        throw new Error(`Invalid ${ctx}.filters[${i}].ast: expected plain object`);
      }
      if (f.queries !== undefined) {
        if (!Array.isArray(f.queries)) {
          throw new Error(`Invalid ${ctx}.filters[${i}].queries: expected array`);
        }
        for (let j = 0; j < f.queries.length; j++) {
          assertValidQueryRef(f.queries[j], `${ctx}.filters[${i}].queries[${j}]`);
        }
      }
    }
  }
  if (hook.referencedSymbols !== undefined && !isPlainObject(hook.referencedSymbols)) {
    throw new Error(`Invalid ${ctx}.referencedSymbols: expected plain object`);
  }
}

function assertValidSemSkillIr(sk: unknown, ctx: string): void {
  if (sk === undefined || sk === null) return;
  if (!isPlainObject(sk)) {
    throw new Error(`Invalid ${ctx}: expected object`);
  }
  assertFiniteNumber(sk.id, `${ctx}.id`);
  assertOptionalStringArray(sk.tags, `${ctx}.tags`);
  if (sk.origin !== undefined && sk.origin !== null) {
    if (!isPlainObject(sk.origin)) {
      throw new Error(`Invalid ${ctx}.origin: expected plain object`);
    }
    if (sk.origin.detailedEvent !== undefined && typeof sk.origin.detailedEvent !== "string") {
      throw new Error(`Invalid ${ctx}.origin.detailedEvent: expected string`);
    }
    if (sk.origin.builtin !== undefined) {
      if (typeof sk.origin.builtin !== "string") {
        throw new Error(`Invalid ${ctx}.origin.builtin: expected string`);
      }
      if (sk.origin.builtin !== "") {
        requireBuiltinSpec(sk.origin.builtin);
      }
    }
    if (
      sk.origin.params !== undefined &&
      sk.origin.params !== null &&
      !isPlainObject(sk.origin.params)
    ) {
      throw new Error(`Invalid ${ctx}.origin.params: expected plain object`);
    }
  }
  if (sk.initiativeConfig !== undefined && sk.initiativeConfig !== null) {
    if (!isPlainObject(sk.initiativeConfig)) {
      throw new Error(`Invalid ${ctx}.initiativeConfig: expected plain object`);
    }
    const ic = sk.initiativeConfig;
    if (ic.costSize !== undefined && ic.costSize !== null) {
      assertFiniteNumber(ic.costSize, `${ctx}.initiativeConfig.costSize`);
    }
    if (ic.diceCostSize !== undefined && ic.diceCostSize !== null) {
      assertFiniteNumber(ic.diceCostSize, `${ctx}.initiativeConfig.diceCostSize`);
    }
    if (ic.requiredCost !== undefined && ic.requiredCost !== null) {
      if (Array.isArray(ic.requiredCost)) {
        for (let i = 0; i < ic.requiredCost.length; i++) {
          const pair = ic.requiredCost[i];
          if (!Array.isArray(pair) || pair.length < 2) {
            throw new Error(
              `Invalid ${ctx}.initiativeConfig.requiredCost[${i}]: expected [diceType, count] pair`,
            );
          }
          assertFiniteNumber(pair[0], `${ctx}.initiativeConfig.requiredCost[${i}][0]`);
          assertFiniteNumber(pair[1], `${ctx}.initiativeConfig.requiredCost[${i}][1]`);
        }
      } else if (isPlainObject(ic.requiredCost)) {
        for (const [k, v] of Object.entries(ic.requiredCost)) {
          assertFiniteNumber(v, `${ctx}.initiativeConfig.requiredCost.${k}`);
        }
      } else {
        throw new Error(`Invalid ${ctx}.initiativeConfig.requiredCost: expected array or object`);
      }
    }
    if (ic.targetQueries !== undefined && ic.targetQueries !== null) {
      if (!Array.isArray(ic.targetQueries)) {
        throw new Error(`Invalid ${ctx}.initiativeConfig.targetQueries: expected array`);
      }
      for (let i = 0; i < ic.targetQueries.length; i++) {
        const tq = ic.targetQueries[i];
        if (!isPlainObject(tq)) {
          throw new Error(`Invalid ${ctx}.initiativeConfig.targetQueries[${i}]: expected object`);
        }
        const hasTop = tq.queryId !== undefined;
        const hasSub = tq.queries !== undefined;
        if (hasTop) {
          assertValidQueryRef(
            tq.queryId,
            `${ctx}.initiativeConfig.targetQueries[${i}].queryId`,
          );
        }
        if (hasSub) {
          if (!Array.isArray(tq.queries)) {
            throw new Error(
              `Invalid ${ctx}.initiativeConfig.targetQueries[${i}].queries: expected array`,
            );
          }
          for (let j = 0; j < tq.queries.length; j++) {
            assertValidQueryRef(
              tq.queries[j],
              `${ctx}.initiativeConfig.targetQueries[${i}].queries[${j}]`,
            );
          }
        }
        if (!hasTop && !hasSub) {
          throw new Error(
            `Invalid ${ctx}.initiativeConfig.targetQueries[${i}]: expected queryId or queries`,
          );
        }
      }
    }
  }
  assertValidSemHookIr(sk.hook, `${ctx}.hook`);
}

function assertValidSemEntityIr(ent: unknown, ctx: string): void {
  if (!isPlainObject(ent)) {
    throw new Error(`Invalid ${ctx}: expected object`);
  }
  assertFiniteNumber(ent.id, `${ctx}.id`);
  if (typeof ent.type !== "string") {
    throw new Error(`Invalid ${ctx}.type: expected string, got ${typeof ent.type}`);
  }
  assertOptionalStringArray(ent.tags, `${ctx}.tags`);
  if (ent.modifications !== undefined && ent.modifications !== null) {
    if (!Array.isArray(ent.modifications)) {
      throw new Error(`Invalid ${ctx}.modifications: expected array`);
    }
    for (let i = 0; i < ent.modifications.length; i++) {
      const m = ent.modifications[i];
      if (!isPlainObject(m)) {
        throw new Error(`Invalid ${ctx}.modifications[${i}]: expected object`);
      }
      if (m.type !== undefined && typeof m.type !== "string") {
        throw new Error(`Invalid ${ctx}.modifications[${i}].type: expected string`);
      }
    }
  }
  if (ent.stagedHooks !== undefined) {
    if (!Array.isArray(ent.stagedHooks)) {
      throw new Error(`Invalid ${ctx}.stagedHooks: expected array`);
    }
    for (let i = 0; i < ent.stagedHooks.length; i++) {
      assertValidSemHookIr(ent.stagedHooks[i], `${ctx}.stagedHooks[${i}]`);
    }
  }
  if (ent.snippets !== undefined) {
    if (!Array.isArray(ent.snippets)) {
      throw new Error(`Invalid ${ctx}.snippets: expected array`);
    }
    for (let i = 0; i < ent.snippets.length; i++) {
      const sn = ent.snippets[i];
      if (!isPlainObject(sn)) {
        throw new Error(`Invalid ${ctx}.snippets[${i}]: expected object`);
      }
      assertValidSemHookIr(sn.hook, `${ctx}.snippets[${i}].hook`);
    }
  }
  if (ent.skills !== undefined) {
    if (!Array.isArray(ent.skills)) {
      throw new Error(`Invalid ${ctx}.skills: expected array`);
    }
    for (let i = 0; i < ent.skills.length; i++) {
      assertValidSemSkillIr(ent.skills[i], `${ctx}.skills[${i}]`);
    }
  }
}

/**
 * Runtime schema validator for `SemExportedIr`. Throws loudly on missing arrays,
 * renamed fields, or malformed `hook.queries` / `hook.ops` / `hook.filters` entries
 * so schema drift never silently zeroes semantic bus channels.
 */
export function assertValidSemExportedIr(raw: unknown): SemExportedIr {
  if (!isPlainObject(raw)) {
    throw new Error("Invalid SemExportedIr: expected non-null plain object");
  }
  const requiredArrays = [
    "characters",
    "skills",
    "cards",
    "summons",
    "statuses",
    "combatStatuses",
    "attachments",
  ] as const;
  for (const key of requiredArrays) {
    if (!Array.isArray(raw[key])) {
      throw new Error(`Invalid SemExportedIr.${key}: expected array`);
    }
  }
  if (raw.queries !== undefined) {
    if (!Array.isArray(raw.queries)) {
      throw new Error("Invalid SemExportedIr.queries: expected array");
    }
    for (let i = 0; i < raw.queries.length; i++) {
      const q = raw.queries[i];
      if (!isPlainObject(q)) {
        throw new Error(`Invalid SemExportedIr.queries[${i}]: expected object`);
      }
      assertFiniteNumber(q.queryId, `SemExportedIr.queries[${i}].queryId`);
      if (!Array.isArray(q.sexpr)) {
        throw new Error(`Invalid SemExportedIr.queries[${i}].sexpr: expected array`);
      }
    }
  }
  for (let i = 0; i < (raw.characters as unknown[]).length; i++) {
    const ch = (raw.characters as unknown[])[i];
    if (!isPlainObject(ch)) {
      throw new Error(`Invalid SemExportedIr.characters[${i}]: expected object`);
    }
    assertFiniteNumber(ch.id, `SemExportedIr.characters[${i}].id`);
    assertOptionalStringArray(ch.tags, `SemExportedIr.characters[${i}].tags`);
    if (ch.maxEnergy !== undefined && ch.maxEnergy !== null) {
      assertFiniteNumber(ch.maxEnergy, `SemExportedIr.characters[${i}].maxEnergy`);
    }
    if (ch.skills !== undefined) {
      if (!Array.isArray(ch.skills)) {
        throw new Error(`Invalid SemExportedIr.characters[${i}].skills: expected array`);
      }
      for (let j = 0; j < ch.skills.length; j++) {
        assertValidSemSkillIr(ch.skills[j], `SemExportedIr.characters[${i}].skills[${j}]`);
      }
    }
  }
  for (const key of ["cards", "summons", "statuses", "combatStatuses", "attachments"] as const) {
    const arr = raw[key] as unknown[];
    for (let i = 0; i < arr.length; i++) {
      assertValidSemEntityIr(arr[i], `SemExportedIr.${key}[${i}]`);
    }
  }
  for (let i = 0; i < (raw.skills as unknown[]).length; i++) {
    const top = (raw.skills as unknown[])[i];
    if (!isPlainObject(top)) {
      throw new Error(`Invalid SemExportedIr.skills[${i}]: expected object`);
    }
    assertFiniteNumber(top.id, `SemExportedIr.skills[${i}].id`);
    assertValidSemSkillIr(top.skill, `SemExportedIr.skills[${i}].skill`);
    if (top.skills !== undefined) {
      if (!Array.isArray(top.skills)) {
        throw new Error(`Invalid SemExportedIr.skills[${i}].skills: expected array`);
      }
      for (let j = 0; j < top.skills.length; j++) {
        assertValidSemSkillIr(top.skills[j], `SemExportedIr.skills[${i}].skills[${j}]`);
      }
    }
  }
  return raw as unknown as SemExportedIr;
}

export interface SemTargetQueryIr {
  queryId?: number;
  queries?: Array<{ queryId?: number }>;
}

export interface SemSkillIr {
  id: number;
  ownerType?: string;
  triggerOn?: string;
  detailedEvent?: string;
  skillType?: string | null;
  tags?: string[];
  origin?: {
    detailedEvent?: string;
    listenTo?: string;
    builtin?: string;
    asSkillType?: string;
    enableHandTriggering?: boolean;
    enablePileTriggering?: boolean;
    params?: Record<string, unknown>;
  };
  initiativeConfig?: {
    costSize?: number;
    diceCostSize?: number;
    requiredCost?: readonly (readonly [number, number])[] | Record<string, number>;
    gainEnergy?: boolean;
    shouldFast?: boolean;
    targetQueries?: SemTargetQueryIr[];
  };
  hook?: SemHookIr;
}

export interface SemEntityIr {
  id: number;
  type: string;
  tags?: string[];
  obtainable?: boolean;
  varConfigs?: Record<string, unknown>;
  modifications?: Array<{ type?: string }>;
  stagedHooks?: SemHookIr[];
  snippets?: Array<{ hook?: SemHookIr }>;
  skills?: SemSkillIr[];
}

export interface SemCharacterIr {
  id: number;
  tags?: string[];
  maxHealth?: number;
  maxEnergy?: number;
  specialEnergy?: unknown;
  skills?: SemSkillIr[];
}

export interface SemExportedIr {
  characters: SemCharacterIr[];
  skills: Array<{ id: number; skill?: SemSkillIr; skills?: SemSkillIr[] }>;
  cards: SemEntityIr[];
  summons: SemEntityIr[];
  statuses: SemEntityIr[];
  combatStatuses: SemEntityIr[];
  attachments: SemEntityIr[];
  queries?: Array<{ queryId: number; sexpr?: unknown }>;
}

function setReactionProdByElem(ch: number, prod: Float32Array, w = 0.45): void {
  if (ch === 0) {
    prod[8] = Math.max(prod[8] ?? 0, w);
    prod[9] = Math.max(prod[9] ?? 0, w);
    prod[10] = Math.max(prod[10] ?? 0, w * 0.7);
  } else if (ch === 1) {
    prod[8] = Math.max(prod[8] ?? 0, w);
    prod[9] = Math.max(prod[9] ?? 0, w);
    prod[10] = Math.max(prod[10] ?? 0, w * 0.7);
    prod[11] = Math.max(prod[11] ?? 0, w);
  } else if (ch === 2) {
    prod[8] = Math.max(prod[8] ?? 0, w);
    prod[10] = Math.max(prod[10] ?? 0, w * 0.7);
    prod[11] = Math.max(prod[11] ?? 0, w);
  } else if (ch === 3) {
    prod[9] = Math.max(prod[9] ?? 0, w);
    prod[10] = Math.max(prod[10] ?? 0, w);
    prod[11] = Math.max(prod[11] ?? 0, w);
  } else if (ch === 4 || ch === 5) {
    prod[10] = Math.max(prod[10] ?? 0, w);
  } else if (ch === 6) {
    prod[11] = Math.max(prod[11] ?? 0, w);
  }
}

function scanQuerySexprIntoBus(sexpr: unknown, cons: Float32Array, prod?: Float32Array): void {
  if (!Array.isArray(sexpr) || sexpr.length === 0) return;
  const head = sexpr[0];
  if (typeof head === "string") {
    if (head === "area") {
      const area = String(sexpr[1] ?? "").toLowerCase();
      if (area === "summons") cons[20] = Math.max(cons[20] ?? 0, 1.0);
      else if (area === "supports") cons[21] = Math.max(cons[21] ?? 0, 1.0);
      else if (area === "hands" || area === "pile") cons[14] = Math.max(cons[14] ?? 0, 0.75);
      else if (area === "combatstatuses") cons[27] = Math.max(cons[27] ?? 0, 1.0);
      else if (area === "removedentities") cons[28] = Math.max(cons[28] ?? 0, 0.5);
    } else if (head === "type") {
      const ty = String(sexpr[1] ?? "").toLowerCase();
      if (ty === "summon") cons[20] = Math.max(cons[20] ?? 0, 1.0);
      else if (ty === "support") cons[21] = Math.max(cons[21] ?? 0, 1.0);
      else if (ty === "equipment") {
        cons[22] = Math.max(cons[22] ?? 0, 0.75);
        cons[23] = Math.max(cons[23] ?? 0, 0.75);
        cons[24] = Math.max(cons[24] ?? 0, 0.75);
      } else if (ty === "status" || ty === "combatstatus" || ty === "attachment") {
        cons[27] = Math.max(cons[27] ?? 0, 1.0);
      } else if (ty === "eventcard") {
        cons[14] = Math.max(cons[14] ?? 0, 0.5);
      }
    } else if (head === "tag") {
      const t = String(sexpr[1] ?? "").toLowerCase();
      const ech = ELEM_TAG_TO_BUS[t];
      if (ech !== undefined) cons[ech] = Math.max(cons[ech] ?? 0, 0.85);
      if (t === "weapon" || t === "sword" || t === "claymore" || t === "pole" || t === "bow" || t === "catalyst") {
        cons[22] = Math.max(cons[22] ?? 0, 1.0);
      } else if (t === "artifact") cons[23] = Math.max(cons[23] ?? 0, 1.0);
      else if (t === "talent") cons[24] = Math.max(cons[24] ?? 0, 1.0);
      else if (t === "food") cons[25] = Math.max(cons[25] ?? 0, 1.0);
      else if (t === "legend") cons[26] = Math.max(cons[26] ?? 0, 1.0);
      else if (t === "shield" || t === "barrier") cons[19] = Math.max(cons[19] ?? 0, 1.0);
      else if (t === "ally" || t === "place" || t === "item") cons[21] = Math.max(cons[21] ?? 0, 1.0);
      else if (t.includes("nightsoul") || t.includes("lunar")) cons[31] = Math.max(cons[31] ?? 0, 1.0);
    } else if (head === "variables" || head === "expr") {
      const scanVarsLeaf = (node: unknown): void => {
        if (typeof node === "string") {
          if (node === "energy" || node === "maxEnergy") {
            cons[15] = Math.max(cons[15] ?? 0, 0.9);
          } else if (node === "shield" || node === "barrierUsage") {
            cons[19] = Math.max(cons[19] ?? 0, 0.9);
          } else if (node === "special:diceCost") {
            cons[13] = Math.max(cons[13] ?? 0, 0.7);
          } else if (node === "usage" || node === "usagePerRound" || node === "duration") {
            cons[31] = Math.max(cons[31] ?? 0, 0.6);
          } else if (node === "aura") {
            cons[10] = Math.max(cons[10] ?? 0, 0.5);
          } else if (node === "health" && prod) {
            // Never treat `health` as a Heal consumer.
            cons[18] = Math.max(cons[18] ?? 0, 0.0);
          }
          return;
        }
        if (Array.isArray(node)) {
          for (const el of node) scanVarsLeaf(el);
        }
      };
      for (let i = 1; i < sexpr.length; i++) scanVarsLeaf(sexpr[i]);
    } else if (head === "special:diceCost") {
      cons[13] = Math.max(cons[13] ?? 0, 0.7);
    }
  }
  for (let i = 1; i < sexpr.length; i++) {
    scanQuerySexprIntoBus(sexpr[i], cons, prod);
  }
}

function scanFilterAstIntoBus(
  node: unknown,
  cons: Float32Array,
  queryById: Map<number, unknown>,
  v10Clean = false,
  depth = 0,
): void {
  if (!node || typeof node !== "object" || depth > 28) return;
  if (Array.isArray(node)) {
    for (const item of node) scanFilterAstIntoBus(item, cons, queryById, v10Clean, depth + 1);
    return;
  }
  const rec = node as Record<string, unknown>;
  if (rec.type === "MemberExpression") {
    const obj = unwrapTsNode(rec.object);
    const prop = unwrapTsNode(rec.property);
    if (obj?.type === "Identifier" && prop?.type === "Identifier") {
      const oName = String(obj.name ?? "");
      const pName = String(prop.name ?? "");
      if (oName === "DamageType") {
        const dt = DAMAGE_TYPE_MAP[pName];
        if (dt !== undefined) {
          const ch = DAMAGE_KIND_TO_BUS[dt];
          if (ch !== undefined) cons[ch] = Math.max(cons[ch] ?? 0, 0.9);
        }
      } else if (oName === "DiceType") {
        const dt = DICE_TYPE_MAP[pName];
        if (dt !== undefined && dt >= 1 && dt <= 7) {
          cons[dt - 1] = Math.max(cons[dt - 1] ?? 0, 0.7);
        } else if (dt === 9 || (v10Clean && dt === 11)) {
          cons[15] = Math.max(cons[15] ?? 0, 0.8);
        }
        cons[12] = Math.max(cons[12] ?? 0, 0.7);
      } else if (oName === "ReactionType") {
        const rch = REACTION_NAME_TO_BUS[pName];
        if (rch !== undefined) cons[rch] = Math.max(cons[rch] ?? 0, 1.0);
      } else if (oName === "EntityType") {
        const et = pName.toLowerCase();
        if (et === "summon") cons[20] = Math.max(cons[20] ?? 0, 1.0);
        else if (et === "support") cons[21] = Math.max(cons[21] ?? 0, 1.0);
        else if (et === "status" || et === "combatstatus") cons[27] = Math.max(cons[27] ?? 0, 1.0);
      } else if (v10Clean && pName === "specialEnergy") {
        cons[15] = Math.max(cons[15] ?? 0, 0.85);
      }
    } else if (prop?.type === "Identifier") {
      const pName = String(prop.name ?? "");
      if (pName === "energy" || pName === "maxEnergy" || (v10Clean && pName === "specialEnergy")) {
        cons[15] = Math.max(cons[15] ?? 0, 0.85);
      } else if (pName === "isHeal") cons[18] = Math.max(cons[18] ?? 0, 1.0);
      else if (pName === "isShield" || pName === "hasShield") cons[19] = Math.max(cons[19] ?? 0, 1.0);
      else if (pName === "hands" || pName === "pile") cons[14] = Math.max(cons[14] ?? 0, 0.7);
      else if (pName === "summons") cons[20] = Math.max(cons[20] ?? 0, 0.9);
      else if (pName === "supports") cons[21] = Math.max(cons[21] ?? 0, 0.9);
      else if (pName === "dice" || pName === "diceCount") cons[12] = Math.max(cons[12] ?? 0, 0.8);
    }
  } else if (rec.type === "Literal" && typeof rec.value === "string") {
    const s = rec.value;
    if (s === "weapon" || s === "sword" || s === "claymore" || s === "pole" || s === "bow" || s === "catalyst") {
      cons[22] = Math.max(cons[22] ?? 0, 1.0);
    } else if (s === "artifact") cons[23] = Math.max(cons[23] ?? 0, 1.0);
    else if (s === "talent") cons[24] = Math.max(cons[24] ?? 0, 1.0);
    else if (s === "food") cons[25] = Math.max(cons[25] ?? 0, 1.0);
    else if (s === "legend") cons[26] = Math.max(cons[26] ?? 0, 1.0);
    else if (s === "shield" || s === "barrier") cons[19] = Math.max(cons[19] ?? 0, 1.0);
    else if (s === "summon") cons[20] = Math.max(cons[20] ?? 0, 0.9);
    else if (s === "support" || s === "ally" || s === "place" || s === "item") cons[21] = Math.max(cons[21] ?? 0, 0.9);
    else if (s === "status" || s === "combatStatus" || s === "attachment") cons[27] = Math.max(cons[27] ?? 0, 0.9);
    else if (s === "normal" || s === "elemental" || s === "burst" || s === "technique") cons[30] = Math.max(cons[30] ?? 0, 0.8);
    else if (s === "playCard") cons[30] = Math.max(cons[30] ?? 0, 0.8);
    else if (s === "endPhase") cons[29] = Math.max(cons[29] ?? 0, 0.9);
    else if (s === "heal") cons[18] = Math.max(cons[18] ?? 0, 1.0);
    else if (s === "lunar") cons[31] = Math.max(cons[31] ?? 0, 0.9);
    else if (REACTION_NAME_TO_BUS[s] !== undefined) {
      const rch = REACTION_NAME_TO_BUS[s]!;
      cons[rch] = Math.max(cons[rch] ?? 0, 1.0);
    }
  } else if (rec.type === "CallExpression" && rec.callee && typeof rec.callee === "object") {
    const callee = rec.callee as Record<string, unknown>;
    if (callee.type === "MemberExpression" && callee.property && typeof callee.property === "object") {
      const mname = String((callee.property as Record<string, unknown>).name ?? "");
      if (mname === "hasShield") cons[19] = Math.max(cons[19] ?? 0, 1.0);
      else if (mname === "hasNightsoulsBlessing") cons[31] = Math.max(cons[31] ?? 0, 1.0);
      else if (mname === "isSwirl" || mname === "hasReaction") {
        cons[10] = Math.max(cons[10] ?? 0, 0.9);
      } else if (mname === "hasElementalType") {
        for (let ch = 0; ch < 7; ch++) cons[ch] = Math.max(cons[ch] ?? 0, 0.4);
      }
    }
  }
  for (const val of Object.values(rec)) {
    if (val && typeof val === "object") scanFilterAstIntoBus(val, cons, queryById, v10Clean, depth + 1);
  }
}

/// Exact set of `hook.ops[*].op` strings handled by `scanHookBodyIntoBus`.
/// Every op emitted into `target/gts_ir.json` MUST appear in either this set or
/// `EXPLICITLY_IGNORED_HOOK_OPS` (enforced fail-closed by `op_semantics.test.ts`).
export const HANDLED_HOOK_OPS: ReadonlySet<string> = new Set([
  ":damage",
  ":apply",
  ":e.changeDamageType",
  ":heal",
  ":increaseMaxHealth",
  ":e.decreaseDamage",
  ":immune",
  ":generateDice",
  ":convertDice",
  ":e.fixDice",
  ":e.addRerollCount",
  ":rerollDice",
  ":e.deductCost",
  ":e.deductOmniCost",
  ":e.deductVoidCost",
  ":e.deductAllCost",
  ":attachCostReduction",
  ":drawCards",
  ":createHandCard",
  ":createPileCards",
  ":selectAndCreateHandCard",
  ":gainEnergy",
  ":switchActive",
  ":e.setFastAction",
  ":summon",
  ":selectAndSummon",
  ":characterStatus",
  ":combatStatus",
  ":attach",
  ":createEntity",
  ":discard",
  ":discardMaxCostHands",
  ":undrawCards",
  ":triggerEndPhaseSkill",
  ":useSkill",
  ":playCard",
  ":selectAndPlay",
  ":gainNightsoul",
  ":consumeNightsoul",
  ":consumeUsage",
]);

/// The 11 hook ops promoted from `EXPLICITLY_IGNORED_HOOK_OPS` into `v12` bus tables.
export const PROMOTED_HOOK_OPS_V12: ReadonlySet<string> = new Set([
  ":adventure",
  ":finishAdventure",
  ":continueNextTurn",
  ":cleanAura",
  ":dispose",
  ":e.addCost",
  ":e.cancelApplyAura",
  ":e.divideDamage",
  ":e.increaseDamage",
  ":e.multiplyDamage",
  ":switchCards",
]);

/// Full set of `hook.ops[*].op` strings handled under `v12` (`HANDLED_HOOK_OPS ∪ PROMOTED_HOOK_OPS_V12`).
export const HANDLED_HOOK_OPS_V12: ReadonlySet<string> = new Set([
  ...HANDLED_HOOK_OPS,
  ...PROMOTED_HOOK_OPS_V12,
]);

/// `hook.ops[*].op` strings explicitly classified as non-bus-emitted (keeps `v9`
/// `static_sem_v9.bin` / `gts_bus_v9.bin` bit-identical while preventing silent skips
/// of newly introduced upstream `.gts` ops).
export const EXPLICITLY_IGNORED_HOOK_OPS: ReadonlyMap<string, string> = new Map([
  [":abortPreview", "UI preview control flow only; no board resource delta"],
  [":adventure", "Deferred to v12 schema rebake (bus bit layout frozen for v9)"],
  [":cleanAura", "Removes aura without adding elemental prod; handled via AST/v12"],
  [":continueNextTurn", "Deferred to v12 schema rebake (fixes Mavuika 113155 bus)"],
  [":dispose", "Removal bookkeeping; non-producer in v9 bus tables"],
  [":e.addCost", "Negative cost modifier; deferred to v12 bus rebake"],
  [":e.cancel", "Event cancellation control flow; non-resource op"],
  [":e.cancelApplyAura", "Aura suppression control flow; deferred to v12"],
  [":e.cancelCoreEffects", "Core-effect cancellation control flow; non-resource op"],
  [":e.divideDamage", "Damage division modifier; deferred to v12 bus rebake"],
  [":e.increaseDamage", "Damage amp modifier; deferred to v12 bus rebake"],
  [":e.multiplyDamage", "Damage multiplier modifier; deferred to v12 bus rebake"],
  [":emitCustomEvent", "Internal event dispatch; effects reside in listener hooks"],
  [":eventBoundary", "Event batching delimiter only; zero semantic delta"],
  [":finishAdventure", "Deferred to v12 schema rebake alongside :adventure"],
  [":handleCustomEventInline", "Inline event dispatch; effects reside in listener hooks"],
  [":switchCards", "Hand/pile card swap; deferred to v12 schema rebake"],
]);

/// Fail-closed check ensuring every `hook.ops[*].op` present in exported `.gts` IR is
/// explicitly classified in `HANDLED_HOOK_OPS` or `EXPLICITLY_IGNORED_HOOK_OPS`.
export function assertAllHookOpsClassified(ir: SemExportedIr): void {
  const unclassified = new Set<string>();
  const scanHook = (hook: SemHookIr | undefined): void => {
    if (!hook?.ops) return;
    for (const fop of hook.ops) {
      if (!HANDLED_HOOK_OPS.has(fop.op) && !EXPLICITLY_IGNORED_HOOK_OPS.has(fop.op)) {
        unclassified.add(fop.op);
      }
    }
  };
  const scanEntity = (
    items:
      | ReadonlyArray<{
          skill?: SemSkillIr;
          skills?: ReadonlyArray<SemSkillIr>;
          stagedHooks?: ReadonlyArray<SemHookIr>;
          snippets?: ReadonlyArray<{ hook?: SemHookIr }>;
        }>
      | undefined,
  ): void => {
    if (!items) return;
    for (const item of items) {
      if (item.skill) scanHook(item.skill.hook);
      for (const sk of item.skills ?? []) scanHook(sk.hook);
      for (const h of item.stagedHooks ?? []) scanHook(h);
      for (const sn of item.snippets ?? []) scanHook(sn.hook);
    }
  };
  scanEntity(ir.characters);
  scanEntity(ir.skills);
  scanEntity(ir.cards);
  scanEntity(ir.summons);
  scanEntity(ir.statuses);
  scanEntity(ir.combatStatuses);
  scanEntity(ir.attachments);
  if (unclassified.size > 0) {
    const list = [...unclassified].sort().join(", ");
    throw new Error(
      `Unclassified .gts hook op(s): ${list}. Add each to HANDLED_HOOK_OPS or EXPLICITLY_IGNORED_HOOK_OPS in op_semantics.ts.`,
    );
  }
}

function scanHookBodyIntoBus(
  hook: SemHookIr | undefined,
  prod: Float32Array,
  cons: Float32Array,
  spawnsOut: Set<number>,
  queryById: Map<number, unknown>,
  knownEntIds: Set<number>,
  v10Clean = false,
  v12Clean = false,
): void {
  if (!hook) return;
  if (hook.queries) {
    for (const qref of hook.queries) {
      const qid = extractQueryId(qref);
      if (qid !== undefined) {
        const sx = queryById.get(qid);
        if (sx !== undefined) scanQuerySexprIntoBus(sx, cons, prod);
      }
    }
  }
  if (hook.filters) {
    for (const f of hook.filters) {
      if (f.queries) {
        for (const qref of f.queries) {
          const qid = extractQueryId(qref);
          if (qid !== undefined) {
            const sx = queryById.get(qid);
            if (sx !== undefined) scanQuerySexprIntoBus(sx, cons, prod);
          }
        }
      }
      scanFilterAstIntoBus(f.ast, cons, queryById, v10Clean);
    }
  }
  if (hook.ops) {
    for (const fop of hook.ops) {
      const op = fop.op;
      const args = fop.args ?? [];
      if (op === ":damage") {
        const dt = typeof args[0] === "number" ? args[0] : -1;
        const ch = DAMAGE_KIND_TO_BUS[dt];
        if (ch !== undefined) {
          const amt = typeof args[1] === "number" ? Math.min(1.0, Math.max(0.25, args[1] / 5.0)) : 0.7;
          prod[ch] = Math.max(prod[ch] ?? 0, amt);
          if (ch <= 6) setReactionProdByElem(ch, prod);
        }
      } else if (op === ":apply") {
        const dt = typeof args[0] === "number" ? args[0] : -1;
        const ch = DAMAGE_KIND_TO_BUS[dt];
        if (ch !== undefined) {
          prod[ch] = Math.max(prod[ch] ?? 0, 0.8);
          if (ch <= 6) setReactionProdByElem(ch, prod);
        }
      } else if (op === ":e.changeDamageType") {
        const dt = typeof args[0] === "number" ? args[0] : -1;
        const ch = DAMAGE_KIND_TO_BUS[dt];
        if (ch !== undefined) {
          prod[ch] = Math.max(prod[ch] ?? 0, 0.85);
          if (ch <= 6) setReactionProdByElem(ch, prod);
        }
      } else if (op === ":heal" || op === ":increaseMaxHealth") {
        prod[18] = 1.0;
      } else if (op === ":e.decreaseDamage" || op === ":immune") {
        prod[19] = 1.0;
      } else if (op === ":generateDice" || op === ":convertDice" || op === ":e.fixDice" || op === ":e.addRerollCount" || op === ":rerollDice") {
        prod[12] = 1.0;
        const canMapElem = !v10Clean || (op === ":generateDice" || op === ":convertDice" || op === ":e.fixDice");
        if (canMapElem && typeof args[0] === "number" && args[0] >= 1 && args[0] <= 7) {
          prod[args[0] - 1] = Math.max(prod[args[0] - 1] ?? 0, 0.7);
        }
      } else if (
        op === ":e.deductCost" ||
        op === ":e.deductOmniCost" ||
        op === ":e.deductVoidCost" ||
        op === ":e.deductAllCost" ||
        op === ":attachCostReduction"
      ) {
        prod[13] = 1.0;
        if (op === ":e.deductCost" && typeof args[0] === "number" && args[0] >= 1 && args[0] <= 7) {
          prod[args[0] - 1] = Math.max(prod[args[0] - 1] ?? 0, 0.5);
        }
      } else if (op === ":drawCards" || op === ":createHandCard" || op === ":createPileCards" || op === ":selectAndCreateHandCard") {
        prod[14] = 1.0;
        if (typeof args[0] === "number" && knownEntIds.has(args[0])) spawnsOut.add(args[0]);
        else if (Array.isArray(args[0])) {
          for (const id of args[0]) if (typeof id === "number" && knownEntIds.has(id)) spawnsOut.add(id);
        }
      } else if (op === ":gainEnergy") {
        prod[15] = 1.0;
      } else if (op === ":switchActive") {
        prod[16] = 1.0;
      } else if (op === ":e.setFastAction") {
        prod[17] = 1.0;
      } else if (op === ":summon" || op === ":selectAndSummon") {
        prod[20] = 1.0;
        if (typeof args[0] === "number" && knownEntIds.has(args[0])) spawnsOut.add(args[0]);
        else if (Array.isArray(args[0])) {
          for (const id of args[0]) if (typeof id === "number" && knownEntIds.has(id)) spawnsOut.add(id);
        }
      } else if (op === ":characterStatus" || op === ":combatStatus" || op === ":attach") {
        prod[27] = 1.0;
        if (typeof args[0] === "number" && knownEntIds.has(args[0])) spawnsOut.add(args[0]);
      } else if (op === ":createEntity") {
        if (args[0] === "support") prod[21] = 1.0;
        else if (args[0] === "summon") prod[20] = 1.0;
        else prod[27] = 1.0;
        if (typeof args[1] === "number" && knownEntIds.has(args[1])) spawnsOut.add(args[1]);
      } else if (op === ":discard" || op === ":discardMaxCostHands" || op === ":undrawCards") {
        prod[28] = 1.0;
      } else if (op === ":triggerEndPhaseSkill") {
        prod[29] = 1.0;
      } else if (op === ":useSkill" || op === ":playCard" || op === ":selectAndPlay") {
        prod[30] = 1.0;
      } else if (op === ":gainNightsoul" || op === ":consumeNightsoul" || op === ":consumeUsage") {
        prod[31] = 1.0;
      } else if (v12Clean) {
        if (op === ":adventure" || op === ":finishAdventure") {
          prod[21] = Math.max(prod[21] ?? 0, 0.8);
          cons[21] = Math.max(cons[21] ?? 0, 0.8);
        } else if (op === ":continueNextTurn") {
          prod[17] = 1.0;
        } else if (op === ":cleanAura") {
          prod[10] = Math.max(prod[10] ?? 0, 0.7);
          cons[10] = Math.max(cons[10] ?? 0, 0.7);
          if (typeof args[0] === "number" && args[0] >= 1 && args[0] <= 7) {
            cons[args[0] - 1] = Math.max(cons[args[0] - 1] ?? 0, 0.8);
          }
        } else if (op === ":dispose") {
          cons[27] = Math.max(cons[27] ?? 0, 0.7);
          prod[28] = Math.max(prod[28] ?? 0, 0.6);
        } else if (op === ":e.addCost") {
          cons[13] = Math.max(cons[13] ?? 0, 0.8);
          if (typeof args[0] === "number" && args[0] >= 1 && args[0] <= 7) {
            cons[args[0] - 1] = Math.max(cons[args[0] - 1] ?? 0, 0.6);
          }
        } else if (op === ":e.cancelApplyAura") {
          prod[19] = Math.max(prod[19] ?? 0, 0.6);
        } else if (op === ":e.divideDamage") {
          prod[19] = Math.max(prod[19] ?? 0, 0.9);
          cons[7] = Math.max(cons[7] ?? 0, 0.8);
        } else if (op === ":e.increaseDamage") {
          cons[7] = Math.max(cons[7] ?? 0, 0.7);
        } else if (op === ":e.multiplyDamage") {
          cons[7] = Math.max(cons[7] ?? 0, 0.9);
        } else if (op === ":switchCards") {
          prod[14] = 1.0;
          prod[28] = Math.max(prod[28] ?? 0, 0.8);
        }
      }
    }
  }
  const refSyms = hook.referencedSymbols ?? {};
  const walkAst = (node: unknown, depth = 0): void => {
    if (!node || typeof node !== "object" || depth > 28) return;
    if (Array.isArray(node)) {
      for (const item of node) walkAst(item, depth + 1);
      return;
    }
    const rec = node as Record<string, unknown>;
    if (rec.type === "CallExpression" && rec.callee && typeof rec.callee === "object") {
      const callee = rec.callee as Record<string, unknown>;
      const args = Array.isArray(rec.arguments) ? rec.arguments : [];
      let rawName = "";
      let isEventMethod = false;
      if (callee.type === "GTSShortcutArgumentExpression" && callee.property && typeof callee.property === "object") {
        rawName = String((callee.property as Record<string, unknown>).name ?? "");
      } else if (callee.type === "MemberExpression" && callee.property && typeof callee.property === "object") {
        rawName = String((callee.property as Record<string, unknown>).name ?? "");
        const obj = unwrapTsNode(callee.object);
        isEventMethod =
          obj?.type === "GTSShortcutArgumentExpression" &&
          String((obj.property as Record<string, unknown> | undefined)?.name ?? "") === "e";
      }
      const addSymArg = (arg: unknown): void => {
        const u = unwrapTsNode(arg);
        if (!u) return;
        if (u.type === "Literal" && typeof u.value === "number" && knownEntIds.has(u.value)) {
          spawnsOut.add(u.value);
        } else if (u.type === "Identifier" && typeof u.name === "string") {
          const id = refSyms[u.name];
          if (typeof id === "number" && knownEntIds.has(id)) spawnsOut.add(id);
        } else if (u.type === "ArrayExpression" && Array.isArray(u.elements)) {
          for (const el of u.elements) addSymArg(el);
        }
      };
      if (rawName === "damage" || rawName === "apply" || rawName === "changeDamageType") {
        const dt = resolveAstEnumOrNum(args[0], DAMAGE_TYPE_MAP);
        if (dt !== null) {
          const ch = DAMAGE_KIND_TO_BUS[dt];
          if (ch !== undefined) {
            prod[ch] = Math.max(prod[ch] ?? 0, rawName === "damage" ? 0.7 : 0.85);
            if (ch <= 6) setReactionProdByElem(ch, prod);
          }
        }
      } else if (rawName === "heal" || rawName === "increaseMaxHealth") {
        prod[18] = 1.0;
      } else if (isEventMethod && (rawName === "decreaseDamage" || rawName === "immune")) {
        prod[19] = 1.0;
      } else if (rawName === "immune") {
        prod[19] = 1.0;
      } else if (
        rawName === "generateDice" ||
        rawName === "convertDice" ||
        rawName === "fixDice" ||
        rawName === "addRerollCount" ||
        rawName === "rerollDice"
      ) {
        prod[12] = 1.0;
        const canMapElem = !v10Clean || (rawName === "generateDice" || rawName === "convertDice" || rawName === "fixDice");
        if (canMapElem) {
          const dk = resolveAstEnumOrNum(args[0], DICE_TYPE_MAP);
          if (dk !== null && dk >= 1 && dk <= 7) prod[dk - 1] = Math.max(prod[dk - 1] ?? 0, 0.7);
        }
      } else if (
        rawName === "deductCost" ||
        rawName === "deductOmniCost" ||
        rawName === "deductVoidCost" ||
        rawName === "deductAllCost" ||
        rawName === "deductElementDice" ||
        rawName === "attachCostReduction"
      ) {
        prod[13] = 1.0;
      } else if (
        rawName === "drawCards" ||
        rawName === "createHandCard" ||
        rawName === "createPileCards" ||
        rawName === "selectAndCreateHandCard"
      ) {
        prod[14] = 1.0;
        if (rawName !== "drawCards") addSymArg(args[0]);
      } else if (rawName === "gainEnergy") {
        prod[15] = 1.0;
      } else if (rawName === "switchActive") {
        prod[16] = 1.0;
      } else if (rawName === "setFastAction") {
        prod[17] = 1.0;
      } else if (rawName === "summon" || rawName === "selectAndSummon") {
        prod[20] = 1.0;
        addSymArg(args[0]);
      } else if (rawName === "characterStatus" || rawName === "combatStatus" || rawName === "attach") {
        prod[27] = 1.0;
        addSymArg(args[0]);
      } else if (rawName === "createEntity") {
        const a0 = unwrapTsNode(args[0]);
        if (a0?.type === "Literal" && a0.value === "support") prod[21] = 1.0;
        else if (a0?.type === "Literal" && a0.value === "summon") prod[20] = 1.0;
        else prod[27] = 1.0;
        addSymArg(args[1]);
      } else if (rawName === "discard" || rawName === "discardMaxCostHands" || rawName === "undrawCards") {
        prod[28] = 1.0;
      } else if (rawName === "triggerEndPhaseSkill") {
        prod[29] = 1.0;
      } else if (rawName === "useSkill" || rawName === "playCard" || rawName === "selectAndPlay") {
        prod[30] = 1.0;
        if (rawName === "selectAndPlay") addSymArg(args[0]);
      } else if (rawName === "gainNightsoul" || rawName === "consumeNightsoul" || rawName === "consumeUsage") {
        prod[31] = 1.0;
      } else if (v12Clean && (rawName === "adventure" || rawName === "finishAdventure")) {
        prod[21] = Math.max(prod[21] ?? 0, 0.8);
        cons[21] = Math.max(cons[21] ?? 0, 0.8);
      } else if (v12Clean && rawName === "continueNextTurn") {
        prod[17] = 1.0;
      } else if (v12Clean && rawName === "cleanAura") {
        prod[10] = Math.max(prod[10] ?? 0, 0.7);
        cons[10] = Math.max(cons[10] ?? 0, 0.7);
        const dt = resolveAstEnumOrNum(args[0], DAMAGE_TYPE_MAP);
        if (dt !== null && dt >= 1 && dt <= 7) {
          cons[dt - 1] = Math.max(cons[dt - 1] ?? 0, 0.8);
        }
      } else if (v12Clean && rawName === "dispose") {
        cons[27] = Math.max(cons[27] ?? 0, 0.7);
        prod[28] = Math.max(prod[28] ?? 0, 0.6);
      } else if (v12Clean && isEventMethod && rawName === "addCost") {
        cons[13] = Math.max(cons[13] ?? 0, 0.8);
        const dk = resolveAstEnumOrNum(args[0], DICE_TYPE_MAP);
        if (dk !== null && dk >= 1 && dk <= 7) {
          cons[dk - 1] = Math.max(cons[dk - 1] ?? 0, 0.6);
        }
      } else if (v12Clean && isEventMethod && rawName === "cancelApplyAura") {
        prod[19] = Math.max(prod[19] ?? 0, 0.6);
      } else if (v12Clean && isEventMethod && rawName === "divideDamage") {
        prod[19] = Math.max(prod[19] ?? 0, 0.9);
        cons[7] = Math.max(cons[7] ?? 0, 0.8);
      } else if (v12Clean && isEventMethod && rawName === "increaseDamage") {
        cons[7] = Math.max(cons[7] ?? 0, 0.7);
      } else if (v12Clean && isEventMethod && rawName === "multiplyDamage") {
        cons[7] = Math.max(cons[7] ?? 0, 0.9);
      } else if (v12Clean && rawName === "switchCards") {
        prod[14] = 1.0;
        prod[28] = Math.max(prod[28] ?? 0, 0.8);
      } else if (rawName === "mutate") {
        const arg0 = unwrapTsNode(args[0]);
        if (arg0?.type === "ObjectExpression" && Array.isArray(arg0.properties)) {
          for (const pr of arg0.properties) {
            const pRec = pr as Record<string, unknown>;
            const val = unwrapTsNode(pRec.value);
            if (val?.type === "Literal" && val.value === "legendUsed") {
              prod[26] = 1.0;
              cons[26] = Math.max(cons[26] ?? 0, 1.0);
            }
          }
        }
      }
    } else if (rec.type === "MemberExpression") {
      const obj = unwrapTsNode(rec.object);
      const prop = unwrapTsNode(rec.property);
      if (obj?.type === "Identifier" && prop?.type === "Identifier") {
        const oName = String(obj.name ?? "");
        const pName = String(prop.name ?? "");
        if (oName === "ReactionType" && REACTION_NAME_TO_BUS[pName] !== undefined) {
          prod[REACTION_NAME_TO_BUS[pName]!] = 1.0;
        }
      }
    }
    for (const val of Object.values(rec)) {
      if (val && typeof val === "object") walkAst(val, depth + 1);
    }
  };
  walkAst(hook.ast);
}

function addCleanTagsToBus(
  tags: readonly string[] | undefined,
  entType: string | undefined,
  prod: Float32Array,
  cons: Float32Array,
): void {
  if (entType) {
    const et = entType.toLowerCase();
    if (et === "summon") prod[20] = 1.0;
    else if (et === "support") prod[21] = 1.0;
    else if (et === "status" || et === "combatstatus" || et === "attachment") prod[27] = 1.0;
  }
  if (!tags) return;
  for (const raw of tags) {
    const t = raw.toLowerCase();
    const elem = ELEM_TAG_TO_BUS[t];
    if (elem !== undefined) {
      prod[elem] = 1.0;
      cons[elem] = Math.max(cons[elem] ?? 0, 0.5);
    }
    if (t === "weapon" || t === "sword" || t === "claymore" || t === "pole" || t === "bow" || t === "catalyst") {
      prod[22] = 1.0;
    } else if (t === "artifact") {
      prod[23] = 1.0;
    } else if (t === "talent") {
      prod[24] = 1.0;
    } else if (t === "food") {
      prod[25] = 1.0;
    } else if (t === "legend") {
      prod[26] = 1.0;
      cons[26] = Math.max(cons[26] ?? 0, 1.0); // consumes the once-per-game Arcane Legend slot
    } else if (t === "shield" || t === "barrier") {
      prod[19] = 1.0;
    } else if (t.includes("lunar") || t.includes("nightsoul")) {
      prod[31] = 1.0;
    } else if (t === "ally" || t === "place" || t === "item") {
      prod[21] = 1.0;
    }
  }
}

function analyzeSkillClean(
  sk: SemSkillIr,
  prod: Float32Array,
  cons: Float32Array,
  spawnsOut: Set<number>,
  queryById: Map<number, unknown>,
  knownEntIds: Set<number>,
  isCharSkill: boolean,
  v10Clean = false,
  v12Clean = false,
  ownerHasSpecialEnergy = false,
): void {
  const trig = sk.triggerOn ?? "";
  const det = sk.origin?.detailedEvent ?? sk.detailedEvent ?? "";
  const builtin = sk.origin?.builtin ?? "";

  // Exact event-based consumer/producer classification (zero substring false positives!)
  if (trig === "onEndPhase" || trig === "onDeclareEnd" || det === "endPhase" || det === "declareEnd") {
    cons[29] = 1.0;
    prod[29] = Math.max(prod[29] ?? 0, 0.75);
  }
  if (
    trig === "onUseSkill" ||
    trig === "onBeforeUseSkill" ||
    trig === "onPlayCard" ||
    trig === "onAction" ||
    trig === "onBeforeAction" ||
    det === "useSkill" ||
    det === "useSkillOrTechnique" ||
    det === "useTechnique" ||
    det === "playCard" ||
    det === "action" ||
    det === "beforeAction" ||
    det === "beforeSkill" ||
    det === "beforeTechnique"
  ) {
    cons[30] = 1.0;
  }
  if (trig === "onSwitchActive" || det === "switchActive" || det === "beforeFastSwitch") {
    cons[16] = 1.0;
  }
  if (det === "beforeFastSwitch" || builtin === "prepareSwitch") {
    prod[16] = 1.0;
  }
  if (
    det === "discard" ||
    det === "discardOrTuneCard" ||
    det === "selfDiscard" ||
    sk.origin?.enableHandTriggering
  ) {
    cons[28] = 1.0;
  }
  if (det === "discard" || det === "discardOrTuneCard" || det === "selfDiscard") {
    cons[14] = Math.max(cons[14] ?? 0, 0.6);
  }
  if (
    trig === "onReaction" ||
    trig === "modifyReaction" ||
    det === "reaction" ||
    det === "dealReaction" ||
    det === "modifyReaction"
  ) {
    cons[8] = Math.max(cons[8] ?? 0, 0.7);
    cons[9] = Math.max(cons[9] ?? 0, 0.7);
    cons[10] = Math.max(cons[10] ?? 0, 0.7);
    cons[11] = Math.max(cons[11] ?? 0, 0.7);
  }
  const builtinSpec = builtin !== "" ? requireBuiltinSpec(builtin) : undefined;
  const isBoilerplateNonDamage =
    Boolean(builtinSpec?.isBoilerplateNonDamage) ||
    det === "healed" ||
    det === "defeated" ||
    det === "cancelHealed" ||
    det === "decreaseHealed";
  if (
    !isBoilerplateNonDamage &&
    (trig.startsWith("modifyDamage") ||
      det === "damaged" ||
      det === "dealDamage" ||
      det === "skillDamage" ||
      det === "damagedOrHealed" ||
      det === "increaseDamage" ||
      det === "increaseDamaged" ||
      det === "increaseSkillDamage" ||
      det === "increaseTechniqueDamage" ||
      det === "decreaseDamaged" ||
      det === "multiplyDamaged" ||
      det === "multiplySkillDamage" ||
      (trig === "onDamageOrHeal" && builtin === "" && det === ""))
  ) {
    cons[7] = 1.0;
  }
  if (
    !builtinSpec?.isBoilerplateNonShield &&
    (trig === "modifyDamage3" || det === "decreaseDamaged" || det === "damaged")
  ) {
    cons[19] = Math.max(cons[19] ?? 0, 0.5);
  }
  if (
    trig === "modifyHeal0" ||
    trig === "modifyHeal1" ||
    det === "healed" ||
    det === "cancelHealed" ||
    det === "decreaseHealed"
  ) {
    cons[18] = 1.0;
  }
  if (
    trig === "onGenerateDice" ||
    trig === "modifyRoll" ||
    det === "addDice" ||
    det === "generateDice" ||
    det === "roll"
  ) {
    cons[12] = 1.0;
  }
  if (trig.startsWith("modifyAction") || det.startsWith("deduct")) {
    cons[13] = Math.max(cons[13] ?? 0, 0.9);
  }
  if (det === "drawCard" || det === "handCardInserted" || det === "selfHandCardInserted") {
    cons[14] = Math.max(cons[14] ?? 0, 0.9);
  }
  if (
    det === "consumeNightsoul" ||
    det === "gainNightsoul" ||
    det === "cancelConsumeNightsoul" ||
    det === "consumeUsage" ||
    det === "gainUsage" ||
    det === "gainEffect"
  ) {
    cons[31] = 1.0;
  }

  // Exact builtins from declarative SSOT (`builtin_specs.ts`)
  for (const [ch, val] of builtinSpec?.busProd ?? []) {
    prod[ch] = Math.max(prod[ch] ?? 0, val);
  }
  for (const [ch, val] of builtinSpec?.busCons ?? []) {
    cons[ch] = Math.max(cons[ch] ?? 0, val);
  }
  if (typeof sk.origin?.params?.nextStatus === "number" && knownEntIds.has(sk.origin.params.nextStatus)) {
    spawnsOut.add(sk.origin.params.nextStatus);
  }

  // Initiative config
  if (sk.initiativeConfig) {
    prod[30] = Math.max(prod[30] ?? 0, 0.9);
    if (sk.initiativeConfig.shouldFast) {
      prod[17] = 1.0;
    } else {
      cons[17] = Math.max(cons[17] ?? 0, 0.6);
    }
    const costSz = sk.initiativeConfig.costSize ?? sk.initiativeConfig.diceCostSize ?? 0;
    if (costSz > 0) {
      cons[12] = Math.max(cons[12] ?? 0, Math.min(1.0, costSz / 5.0));
    }
    if (costSz >= 2) {
      cons[13] = Math.max(cons[13] ?? 0, Math.min(1.0, costSz / 4.0));
    }
    const reqCost = sk.initiativeConfig.requiredCost;
    if (Array.isArray(reqCost)) {
      for (const pair of reqCost) {
        const dt = Number(pair[0]);
        const cnt = Number(pair[1]);
        if (!Number.isFinite(cnt) || cnt <= 0) continue;
        if (dt === 9 || (v10Clean && dt === 11)) {
          cons[15] = Math.max(cons[15] ?? 0, Math.min(1.0, cnt / 3.0));
        } else if (dt >= 1 && dt <= 7) {
          cons[dt - 1] = Math.max(cons[dt - 1] ?? 0, Math.min(0.85, cnt / 4.0));
        }
      }
    } else if (reqCost && typeof reqCost === "object") {
      const rec = reqCost as Record<string, number>;
      const energyReq =
        (rec["9"] ?? rec.energy ?? 0) +
        (v10Clean ? (rec["11"] ?? rec.specialEnergy ?? 0) : 0);
      if (energyReq > 0) {
        cons[15] = Math.max(cons[15] ?? 0, Math.min(1.0, energyReq / 3.0));
      }
    }
    if (
      sk.initiativeConfig.gainEnergy &&
      isCharSkill &&
      (sk.skillType === "normal" || sk.skillType === "elemental" || sk.skillType === "burst") &&
      sk.ownerType !== "equipment" &&
      !(v12Clean && ownerHasSpecialEnergy)
    ) {
      prod[15] = 1.0;
    }
    for (const tq of sk.initiativeConfig.targetQueries ?? []) {
      if (typeof tq.queryId === "number") {
        const sx = queryById.get(tq.queryId);
        if (sx !== undefined) scanQuerySexprIntoBus(sx, cons);
      }
      for (const sub of tq.queries ?? []) {
        if (typeof sub.queryId === "number") {
          const sx = queryById.get(sub.queryId);
          if (sx !== undefined) scanQuerySexprIntoBus(sx, cons);
        }
      }
    }
  }

  scanHookBodyIntoBus(sk.hook, prod, cons, spawnsOut, queryById, knownEntIds, v10Clean, v12Clean);
}

interface CleanGtsBusResult {
  prodTable: Float32Array;
  consTable: Float32Array;
  entProd2: Map<number, Float32Array>;
  entCons2: Map<number, Float32Array>;
  populated: number;
}

function computeCleanGtsBusTables(
  ir: unknown,
  vocabEntries: Record<string, number>,
  v10Clean: boolean,
  v12Clean = false,
): CleanGtsBusResult {
  const validIr = assertValidSemExportedIr(ir);
  const allEntities: SemEntityIr[] = [
    ...validIr.cards,
    ...validIr.summons,
    ...validIr.statuses,
    ...validIr.combatStatuses,
    ...validIr.attachments,
  ];
  const knownEntIds = new Set<number>(allEntities.map((e) => e.id));
  const queryById = new Map<number, unknown>();
  for (const q of validIr.queries ?? []) {
    queryById.set(q.queryId, q.sexpr);
  }
  const specialEnergyCharIds = new Set<number>();
  for (const ch of validIr.characters) {
    if (typeof ch.specialEnergy === "object" && ch.specialEnergy !== null) {
      specialEnergyCharIds.add(ch.id);
    }
  }
  const specialEnergySkillIds = new Set<number>();
  if (v12Clean) {
    for (const ch of validIr.characters) {
      if (specialEnergyCharIds.has(ch.id)) {
        for (const sk of ch.skills ?? []) {
          specialEnergySkillIds.add(Math.floor(sk.id + 1e-6));
        }
      }
    }
  }

  const entProd1 = new Map<number, Float32Array>();
  const entCons1 = new Map<number, Float32Array>();
  const entSpawns = new Map<number, Set<number>>();

  for (const e of allEntities) {
    const p = new Float32Array(BUS_DIM_V9);
    const c = new Float32Array(BUS_DIM_V9);
    const sp = new Set<number>();
    addCleanTagsToBus(e.tags, e.type, p, c);
    for (const mod of e.modifications ?? []) {
      if (mod.type === "decreaseCardCost") p[13] = 1.0;
    }
    for (const sh of e.stagedHooks ?? []) {
      scanHookBodyIntoBus(sh, p, c, sp, queryById, knownEntIds, v10Clean, v12Clean);
    }
    for (const sn of e.snippets ?? []) {
      scanHookBodyIntoBus(sn.hook, p, c, sp, queryById, knownEntIds, v10Clean, v12Clean);
    }
    for (const sk of e.skills ?? []) {
      analyzeSkillClean(sk, p, c, sp, queryById, knownEntIds, false, v10Clean, v12Clean, false);
    }
    entProd1.set(e.id, p);
    entCons1.set(e.id, c);
    entSpawns.set(e.id, sp);
  }

  // 2-hop spawned-entity propagation
  const entProd2 = new Map<number, Float32Array>();
  const entCons2 = new Map<number, Float32Array>();
  for (const e of allEntities) {
    const p = new Float32Array(entProd1.get(e.id)!);
    const c = new Float32Array(entCons1.get(e.id)!);
    const hop1 = entSpawns.get(e.id)!;
    const hop2 = new Set<number>(hop1);
    for (const s1 of hop1) {
      const next = entSpawns.get(s1);
      if (next) for (const s2 of next) hop2.add(s2);
    }
    hop2.delete(e.id);
    for (const sid of hop2) {
      const sp = entProd1.get(sid);
      const sc = entCons1.get(sid);
      if (sp) for (let j = 0; j < BUS_DIM_V9; j++) p[j] = Math.max(p[j]!, sp[j]! * 0.7);
      if (sc) for (let j = 0; j < BUS_DIM_V9; j++) c[j] = Math.max(c[j]!, sc[j]! * 0.7);
    }
    entProd2.set(e.id, p);
    entCons2.set(e.id, c);
  }

  const prodTable = new Float32Array(VOCAB_SIZE * BUS_DIM_V9);
  const consTable = new Float32Array(VOCAB_SIZE * BUS_DIM_V9);
  let populated = 0;
  const writeRow = (vid: number | undefined, p: Float32Array, c: Float32Array): void => {
    if (vid === undefined || vid <= 0 || vid >= VOCAB_SIZE) return;
    prodTable.set(p, vid * BUS_DIM_V9);
    consTable.set(c, vid * BUS_DIM_V9);
    populated += 1;
  };

  for (const ch of validIr.characters) {
    const p = new Float32Array(BUS_DIM_V9);
    const c = new Float32Array(BUS_DIM_V9);
    const sp = new Set<number>();
    addCleanTagsToBus(ch.tags, "character", p, c);
    if (
      (ch.maxEnergy ?? 0) > 0 ||
      (v10Clean && typeof ch.specialEnergy === "object" && ch.specialEnergy !== null)
    ) {
      c[15] = Math.max(c[15] ?? 0, 0.8);
    }
    const chHasSp = v12Clean && specialEnergyCharIds.has(ch.id);
    for (const sk of ch.skills ?? []) {
      analyzeSkillClean(sk, p, c, sp, queryById, knownEntIds, true, v10Clean, v12Clean, chHasSp);
    }
    for (const sid of sp) {
      const ep = entProd2.get(sid);
      const ec = entCons2.get(sid);
      if (ep) for (let j = 0; j < BUS_DIM_V9; j++) p[j] = Math.max(p[j]!, ep[j]! * 0.6);
      if (ec) for (let j = 0; j < BUS_DIM_V9; j++) c[j] = Math.max(c[j]!, ec[j]! * 0.6);
    }
    writeRow(vocabEntries[`c:${ch.id}`], p, c);
  }
  for (const e of allEntities) {
    writeRow(vocabEntries[`e:${e.id}`], entProd2.get(e.id)!, entCons2.get(e.id)!);
  }

  const skillKey = (id: number): string => {
    const main = Math.floor(id + 1e-6);
    const sub = Math.round((id - main) * 100);
    return `s:${main}.${sub}`;
  };
  const seenSkillVids = new Set<number>();
  const populateSkill = (
    sk: SemSkillIr | undefined,
    isCharSkill: boolean,
    ownerHasSpecialEnergy = false,
  ): void => {
    if (!sk || typeof sk.id !== "number") return;
    const vid = vocabEntries[skillKey(sk.id)];
    if (vid === undefined || seenSkillVids.has(vid)) return;
    seenSkillVids.add(vid);
    const p = new Float32Array(BUS_DIM_V9);
    const c = new Float32Array(BUS_DIM_V9);
    const sp = new Set<number>();
    addCleanTagsToBus(sk.tags, undefined, p, c);
    const skMain = Math.floor(sk.id + 1e-6);
    const hasSp =
      v12Clean &&
      (ownerHasSpecialEnergy ||
        specialEnergySkillIds.has(skMain) ||
        specialEnergyCharIds.has(Math.floor(skMain / 10)));
    analyzeSkillClean(sk, p, c, sp, queryById, knownEntIds, isCharSkill, v10Clean, v12Clean, hasSp);
    for (const sid of sp) {
      const ep = entProd2.get(sid);
      const ec = entCons2.get(sid);
      if (ep) for (let j = 0; j < BUS_DIM_V9; j++) p[j] = Math.max(p[j]!, ep[j]! * 0.6);
      if (ec) for (let j = 0; j < BUS_DIM_V9; j++) c[j] = Math.max(c[j]!, ec[j]! * 0.6);
    }
    writeRow(vid, p, c);
  };
  for (const ch of validIr.characters) {
    const chHasSp = v12Clean && specialEnergyCharIds.has(ch.id);
    for (const sk of ch.skills ?? []) populateSkill(sk, true, chHasSp);
  }
  for (const e of allEntities) for (const sk of e.skills ?? []) populateSkill(sk, false, false);
  for (const top of validIr.skills) {
    const isCh = top.skill?.ownerType === "character";
    populateSkill(top.skill, isCh, false);
    for (const sub of top.skills ?? []) populateSkill(sub, sub.ownerType === "character", false);
  }

  return { prodTable, consTable, entProd2, entCons2, populated };
}

/**
 * Compute clean 32-channel `PROD_BUS_V9` and `CONS_BUS_V9` (`[VOCAB_SIZE * 32]`) tables.
 * Preserved byte-identically for `v9_final` checkpoints.
 */
export function computeCleanGtsBusV9Tables(
  ir: unknown,
  vocabEntries: Record<string, number>,
): CleanGtsBusResult {
  return computeCleanGtsBusTables(ir, vocabEntries, false, false);
}

/**
 * Compute `v10` 32-channel `PROD_BUS_V10` and `CONS_BUS_V10` (`[VOCAB_SIZE * 32]`) tables
 * with C2 (`rerollDice`/`addRerollCount` element leak) and C3 (`SpecialEnergy=11`) fixes.
 */
export function computeCleanGtsBusV10Tables(
  ir: unknown,
  vocabEntries: Record<string, number>,
): CleanGtsBusResult {
  return computeCleanGtsBusTables(ir, vocabEntries, true, false);
}

/**
 * Compute `v12` 32-channel `PROD_BUS_V12` and `CONS_BUS_V12` (`[VOCAB_SIZE * 32]`) tables
 * promoting the 11 deferred ops (`PROMOTED_HOOK_OPS_V12`) and suppressing `PROD_BUS[15]`
 * `gainEnergy` on `SpecialEnergy(11)` character skills (`11161, 11162, 13151, 13152`, etc.),
 * `PlayCard`, and `Technique`. Keeps `v9` and `v10` outputs bit-identical.
 */
export function computeCleanGtsBusV12Tables(
  ir: unknown,
  vocabEntries: Record<string, number>,
): CleanGtsBusResult {
  return computeCleanGtsBusTables(ir, vocabEntries, true, true);
}

/** Audit dead channels and noisy false-positive rates on `[VOCAB_SIZE * 32]` tables. */
export function summarizeBusChannels(
  prodTable: Float32Array,
  consTable: Float32Array,
): {
  deadProd: number[];
  deadCons: number[];
  liveE2e: number;
  nonZeroRows: number;
  prod7Pct: number;
  cons18Pct: number;
} {
  const prodCnt = new Array<number>(BUS_DIM_V9).fill(0);
  const consCnt = new Array<number>(BUS_DIM_V9).fill(0);
  let nonZeroRows = 0;
  for (let vid = 1; vid < VOCAB_SIZE; vid++) {
    const off = vid * BUS_DIM_V9;
    let any = false;
    for (let j = 0; j < BUS_DIM_V9; j++) {
      if ((prodTable[off + j] ?? 0) !== 0) {
        prodCnt[j]! += 1;
        any = true;
      }
      if ((consTable[off + j] ?? 0) !== 0) {
        consCnt[j]! += 1;
        any = true;
      }
    }
    if (any) nonZeroRows += 1;
  }
  const deadProd: number[] = [];
  const deadCons: number[] = [];
  let liveE2e = 0;
  for (let j = 0; j < BUS_DIM_V9; j++) {
    if (prodCnt[j] === 0) deadProd.push(j);
    if (consCnt[j] === 0) deadCons.push(j);
    if ((prodCnt[j] ?? 0) > 0 && (consCnt[j] ?? 0) > 0) liveE2e += 1;
  }
  const denom = Math.max(1, nonZeroRows);
  return {
    deadProd,
    deadCons,
    liveE2e,
    nonZeroRows,
    prod7Pct: (prodCnt[7]! * 100) / denom,
    cons18Pct: (consCnt[18]! * 100) / denom,
  };
}
