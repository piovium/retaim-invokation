// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Emits `crates/retaim-core/src/v2/generated/gts_ir_tokens.bin` for `GTS-IR-Net`:
// - Reads `target/gts_ir.json`, frozen append-only `schema/gts_ir_vocab.toml`,
//   `vocab_registry.json`, and optional `static_sem.bin`.
// - Packs up to `K_OPS=16` typed ops and `K_NBR=16` typed graph edges per append-only
//   `vocab_id` row (`0..v_act`, `v_act = min(8192, ceil(max(next_id, 5400) / 64) * 64)`).
// - Covers skills, `182` `stagedHooks`, `12` snippets, `14` builtins, `6` attachment mods,
//   `807` filters (`fmask: u16`), and `391` `$` queries (`qmask: u16`, zero raw query/official IDs).
// - Computes 2-pass `ir_row_hash[v]: u64` propagating neighbor mutations to owner rows.

import console from "node:console";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";
import { VOCAB_SIZE } from "./generated_schema.ts";

interface FastOpIr {
  readonly op: string;
  readonly args?: readonly unknown[];
}

interface QueryRefIr {
  readonly kind?: string;
  readonly queryId?: number;
  readonly sexprString?: string;
}

interface FilterIr {
  readonly kind?: string;
  readonly source?: string;
  readonly ast?: unknown;
}

interface HookIr {
  readonly classification?: string;
  readonly ops?: readonly FastOpIr[];
  readonly filters?: readonly FilterIr[];
  readonly queries?: readonly QueryRefIr[];
  readonly source?: string;
  readonly ast?: unknown;
  readonly referencedSymbols?: Readonly<Record<string, unknown>>;
}

interface SkillOriginIr {
  readonly builtin?: string;
  readonly detailedEvent?: string;
  readonly asSkillType?: string;
  readonly params?: Readonly<Record<string, unknown>>;
}

interface InitiativeConfigIr {
  readonly requiredCost?: readonly (readonly [number, number])[];
  readonly targetQueries?: readonly QueryRefIr[];
  readonly shouldFast?: boolean;
  readonly gainEnergy?: boolean;
}

interface SkillIr {
  readonly id: number;
  readonly ownerType?: string;
  readonly skillType?: string | null;
  readonly triggerOn?: string;
  readonly origin?: SkillOriginIr;
  readonly initiativeConfig?: InitiativeConfigIr;
  readonly hook?: HookIr;
}

interface TopSkillIr {
  readonly id: number;
  readonly skill: SkillIr;
}

interface VarConfigIr {
  readonly initialValue?: number;
}

interface AttachmentModIr {
  readonly type: string;
  readonly toType?: number;
  readonly tuningTarget?: number;
}

interface SnippetIr {
  readonly name?: string;
  readonly hook?: HookIr;
}

interface EntityIr {
  readonly id: number;
  readonly type: string;
  readonly tags?: readonly string[];
  readonly varConfigs?: Readonly<Record<string, VarConfigIr>>;
  readonly conflictWith?: readonly number[] | number | { readonly ids?: readonly number[] };
  readonly disposeWhenUsageIsZero?: boolean;
  readonly disposeOnMasterDefeated?: boolean;
  readonly macros?: { readonly talent?: { readonly characters?: readonly number[] } };
  readonly modifications?: readonly AttachmentModIr[];
  readonly snippets?: readonly SnippetIr[];
  readonly stagedHooks?: readonly HookIr[];
  readonly skills?: readonly SkillIr[];
}

interface CharacterIr {
  readonly id: number;
  readonly tags?: readonly string[];
  readonly maxHealth?: number;
  readonly maxEnergy?: number;
  readonly specialEnergy?: { readonly slotSize?: number; readonly max?: number };
  readonly associatedNightsoulsBlessingId?: number | null;
  readonly enabledLunarReactions?: readonly unknown[];
  readonly snippets?: readonly SnippetIr[];
  readonly skills?: readonly SkillIr[];
}

interface QueryDefIr {
  readonly queryId: number;
  readonly sexpr?: unknown;
  readonly sexprString?: string;
}

interface ExportedIr {
  readonly queries: readonly QueryDefIr[];
  readonly characters: readonly CharacterIr[];
  readonly skills: readonly TopSkillIr[];
  readonly cards: readonly EntityIr[];
  readonly summons: readonly EntityIr[];
  readonly statuses: readonly EntityIr[];
  readonly combatStatuses: readonly EntityIr[];
  readonly attachments: readonly EntityIr[];
}

interface VocabRegistryJson {
  readonly vocab_size: number;
  readonly next_id: number;
  readonly entries: Readonly<Record<string, number>>;
}

interface IrGrammar {
  readonly version: number;
  readonly kOps: number;
  readonly kNbr: number;
  readonly numVals: number;
  readonly opCap: number;
  readonly trigCap: number;
  readonly relCap: number;
  readonly elemTagCap: number;
  readonly ops: Map<string, number>;
  readonly triggers: Map<string, number>;
  readonly relations: Map<string, number>;
  readonly elemTags: Map<string, number>;
  readonly schemaHash: bigint;
}

interface OpSlot {
  readonly trigId: number;
  readonly opId: number;
  readonly elemTagId: number;
  readonly qmask: number;
  readonly fmask: number;
  readonly n0: number;
  readonly n1: number;
  readonly n2: number;
  readonly n3: number;
}

const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x100000001b3n;
const FNV_MASK = 0xffffffffffffffffn;

function fnvByte(h: bigint, b: number): bigint {
  return ((h ^ BigInt(b & 0xff)) * FNV_PRIME) & FNV_MASK;
}

function fnvBytes(h: bigint, bytes: Uint8Array): bigint {
  let out = h;
  for (const b of bytes) {
    out = ((out ^ BigInt(b)) * FNV_PRIME) & FNV_MASK;
  }
  return out;
}

function fnvStr(h: bigint, s: string): bigint {
  return fnvBytes(h, Buffer.from(s, "utf8"));
}

function fnvU16(h: bigint, v: number): bigint {
  let out = fnvByte(h, v & 0xff);
  out = fnvByte(out, (v >>> 8) & 0xff);
  return out;
}

function fnvU64(h: bigint, v: bigint): bigint {
  let out = h;
  let cur = v;
  for (let i = 0; i < 8; i++) {
    out = fnvByte(out, Number(cur & 0xffn));
    cur >>= 8n;
  }
  return out;
}

function fnvF32(h: bigint, v: number): bigint {
  const buf = Buffer.allocUnsafe(4);
  buf.writeFloatLE(Number.isFinite(v) ? v : 0, 0);
  return fnvBytes(h, buf);
}

function compareKeys(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function splitSkillId(rawId: number): [number, number] {
  const main = Math.floor(rawId + 1e-6);
  const sub = Math.round((rawId - main) * 100);
  return [main, sub];
}

function parseIrGrammar(tomlPath: string): IrGrammar {
  const text = fs.readFileSync(tomlPath, "utf8");
  const meta = new Map<string, number>();
  const ops = new Map<string, number>();
  const triggers = new Map<string, number>();
  const relations = new Map<string, number>();
  const elemTags = new Map<string, number>();

  let section = "";
  for (const rawLine of text.split(/\r?\n/)) {
    const hashIdx = rawLine.indexOf("#");
    const line = (hashIdx >= 0 ? rawLine.slice(0, hashIdx) : rawLine).trim();
    if (!line) continue;
    if (line.startsWith("[") && line.endsWith("]")) {
      section = line.slice(1, -1).trim();
      continue;
    }
    const eqIdx = line.indexOf("=");
    if (eqIdx < 0) continue;
    const lhs = line.slice(0, eqIdx).trim();
    const rhs = line.slice(eqIdx + 1).trim();
    if (section === "meta") {
      const n = Number(rhs);
      if (!Number.isInteger(n)) {
        throw new Error(`Invalid [meta] integer for ${lhs}: ${rhs}`);
      }
      meta.set(lhs, n);
    } else {
      const id = Number(lhs);
      const val = rhs.replace(/^"/, "").replace(/"$/, "");
      if (!Number.isInteger(id) || id < 0) {
        throw new Error(`Invalid table ID in [${section}]: ${lhs}`);
      }
      if (section === "ops") ops.set(val, id);
      else if (section === "triggers") triggers.set(val, id);
      else if (section === "relations") relations.set(val, id);
      else if (section === "elem_tags") elemTags.set(val, id);
    }
  }

  const version = meta.get("version") ?? 1;
  const kOps = meta.get("k_ops") ?? 16;
  const kNbr = meta.get("k_nbr") ?? 16;
  const numVals = meta.get("num_vals") ?? 4;
  const opCap = meta.get("op_cap") ?? 128;
  const trigCap = meta.get("trig_cap") ?? 64;
  const relCap = meta.get("rel_cap") ?? 16;
  const elemTagCap = meta.get("elem_tag_cap") ?? 64;

  let h = FNV_OFFSET;
  h = fnvStr(
    h,
    `meta:v=${version},k_ops=${kOps},k_nbr=${kNbr},num_vals=${numVals},op_cap=${opCap},trig_cap=${trigCap},rel_cap=${relCap},elem_tag_cap=${elemTagCap}\n`,
  );
  const hashTable = (name: string, m: Map<string, number>, cap: number): void => {
    const entries = [...m.entries()].sort((a, b) => a[1] - b[1]);
    for (const [k, id] of entries) {
      if (id >= cap) {
        throw new Error(`Grammar entry ${name}:${k}=${id} exceeds cap ${cap}`);
      }
      h = fnvStr(h, `${name}:${id}=${k}\n`);
    }
  };
  hashTable("ops", ops, opCap);
  hashTable("triggers", triggers, trigCap);
  hashTable("relations", relations, relCap);
  hashTable("elem_tags", elemTags, elemTagCap);

  return {
    version,
    kOps,
    kNbr,
    numVals,
    opCap,
    trigCap,
    relCap,
    elemTagCap,
    ops,
    triggers,
    relations,
    elemTags,
    schemaHash: h,
  };
}

const BUILTIN_TO_OPCODE: Readonly<Record<string, string>> = {
  disposeOnMasterDefeated: "BUILTIN_DISPOSE_MASTER_DEFEATED",
  elementalBlessingAutoPlay: "BUILTIN_ELEMENTAL_BLESSING_AUTO_PLAY",
  hintChpeDamaged: "BUILTIN_HINT_CHPE_DAMAGED",
  hintSwirled: "BUILTIN_HINT_SWIRLED",
  nightsoulAutoDispose: "BUILTIN_NIGHTSOUL_AUTO_DISPOSE",
  playCardEquipment: "BUILTIN_PLAY_CARD_EQUIPMENT",
  playCardSupport: "BUILTIN_PLAY_CARD_SUPPORT",
  prepareReplace: "BUILTIN_PREPARE_REPLACE",
  prepareSwitch: "BUILTIN_PREPARE_SWITCH",
  roundEndCleanup: "BUILTIN_ROUND_END_CLEANUP",
  selfDiscardEqualsPlay: "BUILTIN_SELF_DISCARD_EQUALS_PLAY",
  shield: "BUILTIN_SHIELD",
  techniqueNightsoulDispose: "BUILTIN_TECHNIQUE_NIGHTSOUL_DISPOSE",
  techniqueNightsoulSelfDispose: "BUILTIN_TECHNIQUE_NIGHTSOUL_SELF_DISPOSE",
};

const ATT_MOD_TO_OPCODE: Readonly<Record<string, string>> = {
  increaseCardCost: "ATT_INC_COST_LAYER",
  decreaseCardCost: "ATT_DEC_COST_LAYER",
  changeCardCostType: "ATT_CHANGE_COST_TYPE",
  changeCardTuningTarget: "ATT_CHANGE_TUNING_TARGET",
  disableCardTuning: "ATT_DISABLE_TUNING",
  makeEffectless: "ATT_MAKE_EFFECTLESS",
};

const DMG_CODE_TO_TAG: Readonly<Record<number, string>> = {
  0: "physical",
  1: "cryo",
  2: "hydro",
  3: "pyro",
  4: "electro",
  5: "anemo",
  6: "geo",
  7: "dendro",
  8: "piercing",
  9: "heal",
};

const DICE_CODE_TO_TAG: Readonly<Record<number, string>> = {
  1: "cryo",
  2: "hydro",
  3: "pyro",
  4: "electro",
  5: "anemo",
  6: "geo",
  7: "dendro",
  8: "omni",
  9: "void",
};

const CHAR_TAG_TO_ELEM_TAG: Readonly<Record<string, string>> = {
  cryo: "cryo",
  hydro: "hydro",
  pyro: "pyro",
  electro: "electro",
  anemo: "anemo",
  geo: "geo",
  dendro: "dendro",
  weapon: "weapon",
  bow: "bow",
  catalyst: "catalyst",
  claymore: "claymore",
  pole: "pole",
  sword: "sword",
  artifact: "artifact",
  talent: "talent",
  technique: "technique",
  food: "food",
  legend: "legend",
  blessing: "blessing",
  resonance: "resonance",
  place: "place",
  ally: "ally",
  item: "item",
  action: "action",
  adventureSpot: "adventureSpot",
  shield: "shield",
  barrier: "barrier",
  bondOfLife: "bondOfLife",
  nightsoulsBlessing: "nightsoulsBlessing",
  conductive: "conductive",
  eventEffectless: "eventEffectless",
  disableSkill: "disableSkill",
  immuneControl: "immuneControl",
  normalAsPlunging: "normalAsPlunging",
  preparingSkill: "preparingSkill",
  ousia: "arkhe_ousia",
  pneuma: "arkhe_pneuma",
  mondstadt: "faction_mondstadt",
  liyue: "faction_liyue",
  inazuma: "faction_inazuma",
  sumeru: "faction_sumeru",
  fontaine: "faction_fontaine",
  natlan: "faction_natlan",
  nodkrai: "faction_nodkrai",
  fatui: "faction_fatui",
  hilichurl: "faction_hilichurl",
  eremite: "faction_eremite",
  monster: "faction_monster",
  hexenzirkel: "faction_hexenzirkel",
  abyss: "faction_abyss",
  sacread: "faction_sacread",
  calamity: "faction_calamity",
};

function queryToMaskAndDefs(
  sexpr: unknown,
  outDefs: Set<number>,
): number {
  let mask = 0;
  const walk = (node: unknown): void => {
    if (!Array.isArray(node) || node.length === 0) return;
    const op = String(node[0]);
    if (op === "who") {
      if (node[1] === "my") mask |= 1 << 0;
      else if (node[1] === "opp") mask |= 1 << 1;
    } else if (op === "area") {
      const area = String(node[1]);
      if (area === "characters") mask |= 1 << 2;
      else if (area === "summons") mask |= 1 << 3;
      else if (area === "supports") mask |= 1 << 4;
      else if (area === "combatStatuses") mask |= 1 << 5;
      else if (area === "hands") mask |= 1 << 6;
      else if (area === "pile") mask |= 1 << 7;
    } else if (op === "position") {
      const pos = String(node[1]);
      if (pos === "active") mask |= 1 << 8;
      else mask |= 1 << 9;
    } else if (op === "has" || op === "at" || op === "with" || op === "on") {
      mask |= 1 << 10;
    } else if (op === "tag" || op === "tagOf") {
      mask |= 1 << 11;
    } else if (op === "variables") {
      mask |= 1 << 12;
    } else if (op === "orderBy") {
      mask |= 1 << 13;
    } else if (op === "exclude" || op === "not" || op === "defeated") {
      mask |= 1 << 14;
    } else if (op === "definition") {
      mask |= 1 << 15;
      if (typeof node[1] === "number" && node[1] > 0) {
        outDefs.add(node[1]);
      }
    }
    for (let i = 1; i < node.length; i++) {
      walk(node[i]);
    }
  };
  walk(sexpr);
  return mask;
}

function filterToMask(filters: readonly FilterIr[] | undefined): number {
  if (!filters || filters.length === 0) return 0;
  let mask = 0;
  for (const f of filters) {
    const src = f.source ?? "";
    if (/isMyTurn|who\s*===|myTurn/.test(src)) mask |= 1 << 0;
    if (/isCharged|isPlunging|charged|plunging/i.test(src)) mask |= 1 << 1;
    if (/hasPhaseDamage/.test(src)) mask |= 1 << 2;
    if (/hasPhaseReaction/.test(src)) mask |= 1 << 3;
    if (/damageType|element|Element\./i.test(src)) mask |= 1 << 4;
    if (/reaction/i.test(src)) mask |= 1 << 5;
    if (/skillType|SkillType/i.test(src)) mask |= 1 << 6;
    if (/tag|equipment|card|artifact|weapon|talent|food/i.test(src)) mask |= 1 << 7;
    if (/variables|health|hp|energy/i.test(src)) mask |= 1 << 8;
    if (/usage|perRound/i.test(src)) mask |= 1 << 9;
    if (/active|standby|position/i.test(src)) mask |= 1 << 10;
    if (/hasStatus|hasEquipment|hasCombatStatus|hasSummon/i.test(src)) mask |= 1 << 11;
    if (/query|length|count/i.test(src)) mask |= 1 << 12;
    if (/initialPile|notInitial|initial/i.test(src)) mask |= 1 << 13;
    if (/extension|extState/i.test(src)) mask |= 1 << 14;
    if (/round|phase|dice/i.test(src)) mask |= 1 << 15;
  }
  return mask;
}

function pickElemTag(
  grammar: IrGrammar,
  tags: readonly string[] | undefined,
): number {
  if (!tags) return 0;
  for (const t of tags) {
    const mapped = CHAR_TAG_TO_ELEM_TAG[t];
    if (mapped) {
      return grammar.elemTags.get(mapped) ?? 1;
    }
  }
  return 0;
}

function safeNum(v: unknown, clampMax = 32): number {
  if (typeof v !== "number" || !Number.isFinite(v)) return 0;
  return Math.max(-clampMax, Math.min(clampMax, v));
}

function safeCostTuple(cost: readonly (readonly [number, number])[] | undefined): [number, number, number] {
  if (!cost) return [0, 0, 0];
  let diceTotal = 0;
  let voidTotal = 0;
  let energyTotal = 0;
  for (const [k, v] of cost) {
    if (k >= 0 && k <= 7) diceTotal += v;
    else if (k === 8) {
      diceTotal += v;
      voidTotal += v;
    } else if (k === 9 || k === 11) {
      energyTotal += v;
    }
  }
  return [diceTotal, voidTotal, energyTotal];
}

function extractAstCallsAndRefs(
  node: unknown,
  opsOut: string[],
  refsOut: Set<number>,
  varOpsOut: string[],
  depth = 0,
): void {
  if (!node || typeof node !== "object" || depth > 28) return;
  if (Array.isArray(node)) {
    for (const item of node) extractAstCallsAndRefs(item, opsOut, refsOut, varOpsOut, depth + 1);
    return;
  }
  const rec = node as Record<string, unknown>;
  if (rec.type === "CallExpression" && rec.callee && typeof rec.callee === "object") {
    const callee = rec.callee as Record<string, unknown>;
    let rawName = "";
    if (callee.type === "GTSShortcutArgumentExpression" && callee.property && typeof callee.property === "object") {
      rawName = String((callee.property as Record<string, unknown>).name ?? "");
      if (rawName) opsOut.push(`:${rawName}`);
    } else if (callee.type === "MemberExpression" && callee.property && typeof callee.property === "object") {
      rawName = String((callee.property as Record<string, unknown>).name ?? "");
      if (rawName === "increaseDamage" || rawName === "increaseSkillDamage") opsOut.push(":e.increaseDamage");
      else if (rawName === "decreaseDamage") opsOut.push(":e.decreaseDamage");
      else if (rawName === "multiplyDamage") opsOut.push(":e.multiplyDamage");
      else if (rawName === "divideDamage") opsOut.push(":e.divideDamage");
      else if (rawName === "deductOmniCost") opsOut.push(":e.deductOmniCost");
      else if (rawName === "deductVoidCost") opsOut.push(":e.deductVoidCost");
      else if (rawName === "deductCost") opsOut.push(":e.deductCost");
      else if (rawName === "addCost") opsOut.push(":e.addCost");
      else if (rawName === "fixDice") opsOut.push(":e.fixDice");
      else if (rawName === "setFastAction") opsOut.push(":e.setFastAction");
      else if (rawName === "cancel") opsOut.push(":e.cancel");
      else if (rawName === "mutate") varOpsOut.push("VAR_ADD");
      else if (rawName === "setExtensionState") opsOut.push(":setExtensionState");
    }
  } else if (rec.type === "AssignmentExpression" && typeof rec.operator === "string") {
    const left = rec.left as Record<string, unknown> | undefined;
    if (left && left.type === "MemberExpression") {
      if (rec.operator === "+=" || rec.operator === "-=") varOpsOut.push("VAR_ADD");
      else if (rec.operator === "=") varOpsOut.push("VAR_SET");
    }
  }
  if (typeof rec.entityId === "number" && rec.entityId > 0) refsOut.add(rec.entityId);
  if (typeof rec.defId === "number" && rec.defId > 0) refsOut.add(rec.defId);
  for (const val of Object.values(rec)) {
    if (val && typeof val === "object") {
      extractAstCallsAndRefs(val, opsOut, refsOut, varOpsOut, depth + 1);
    }
  }
}

export function emitGtsIrTokens(
  irPath: string,
  grammarPath: string,
  outBinPath: string,
  vocabRegistryPath: string,
  staticSemPath?: string,
): void {
  const grammar = parseIrGrammar(grammarPath);
  const ir = JSON.parse(fs.readFileSync(irPath, "utf8")) as ExportedIr;
  const vocab = JSON.parse(fs.readFileSync(vocabRegistryPath, "utf8")) as VocabRegistryJson;
  if (vocab.vocab_size !== VOCAB_SIZE) {
    throw new Error(`vocab_size mismatch: expected ${VOCAB_SIZE}, got ${vocab.vocab_size}`);
  }

  const nextId = vocab.next_id;
  const vocabActiveLen = nextId;
  const vAct = Math.min(VOCAB_SIZE, Math.ceil(Math.max(nextId, 5400) / 64) * 64);
  if (vAct % 64 !== 0 || vAct > VOCAB_SIZE) {
    throw new Error(`Invalid padded vAct=${vAct} (next_id=${nextId}, VOCAB_SIZE=${VOCAB_SIZE})`);
  }

  // Compute vocab_hash (sorted-key) and vocab_prefix_hash (ascending vid = 1..nextId-1)
  const entriesList = Object.entries(vocab.entries);
  const sortedByKey = [...entriesList].sort((a, b) => compareKeys(a[0], b[0]));
  let vocabHash = FNV_OFFSET;
  for (const [k, id] of sortedByKey) {
    vocabHash = fnvStr(vocabHash, `${k}=${id}\n`);
  }
  const sortedByVid = [...entriesList].sort((a, b) => a[1] - b[1]);
  let vocabPrefixHash = FNV_OFFSET;
  for (const [k, id] of sortedByVid) {
    vocabPrefixHash = fnvStr(vocabPrefixHash, `${id}:${k}\n`);
  }

  // Load optional static_sem.bin rows keyed by vocab_id
  const semByVid = new Map<number, Float32Array>();
  if (staticSemPath && fs.existsSync(staticSemPath)) {
    const semBuf = fs.readFileSync(staticSemPath);
    const recBytes = 2 + 64 * 4;
    for (let off = 0; off + recBytes <= semBuf.length; off += recBytes) {
      const vid = semBuf.readUInt16LE(off);
      const row = new Float32Array(64);
      for (let d = 0; d < 64; d++) {
        row[d] = semBuf.readFloatLE(off + 2 + d * 4);
      }
      semByVid.set(vid, row);
    }
  }

  const queryById = new Map<number, QueryDefIr>();
  for (const q of ir.queries) queryById.set(q.queryId, q);

  const allEnts: EntityIr[] = [
    ...ir.cards,
    ...ir.summons,
    ...ir.statuses,
    ...ir.combatStatuses,
    ...ir.attachments,
  ];
  const entById = new Map<number, EntityIr>();
  for (const e of allEnts) entById.set(e.id, e);
  const charById = new Map<number, CharacterIr>();
  for (const c of ir.characters) charById.set(c.id, c);

  const skillVidByMainId = new Map<number, number>();
  const resolveSkillVid = (rawId: number): number | undefined => {
    const [m, s] = splitSkillId(rawId);
    return vocab.entries[`s:${m}.${s}`] ?? skillVidByMainId.get(m);
  };
  for (const [k, vid] of entriesList) {
    if (k.startsWith("s:")) {
      const dot = k.indexOf(".");
      if (dot > 2) {
        const m = Number(k.slice(2, dot));
        if (!skillVidByMainId.has(m)) skillVidByMainId.set(m, vid);
      }
    }
  }

  const opIdOf = (name: string): number => grammar.ops.get(name) ?? 1;
  const trigIdOf = (name: string | undefined): number =>
    name ? (grammar.triggers.get(name) ?? 1) : 0;
  const relIdOf = (name: string): number => grammar.relations.get(name) ?? 1;
  const elemTagOf = (name: string | undefined): number =>
    name ? (grammar.elemTags.get(name) ?? 1) : 0;

  // Per-row buffers
  const rowActive = new Uint8Array(vAct);
  const rowOps: OpSlot[][] = Array.from({ length: vAct }, () => []);
  const rowEdges: Map<string, [number, number]>[] = Array.from({ length: vAct }, () => new Map());

  const addOp = (vid: number, slot: OpSlot): void => {
    if (vid <= 0 || vid >= vocabActiveLen) return;
    const arr = rowOps[vid];
    if (arr && arr.length < grammar.kOps) {
      arr.push(slot);
    }
  };

  const addEdge = (srcVid: number, relName: string, dstVid: number | undefined): void => {
    if (dstVid === undefined || srcVid <= 0 || dstVid <= 0) return;
    if (srcVid >= vocabActiveLen || dstVid >= vocabActiveLen) return;
    if (srcVid === dstVid) return; // strictly strip self-loops
    const rel = relIdOf(relName);
    const map = rowEdges[srcVid];
    if (map) {
      map.set(`${rel}:${dstVid}`, [rel, dstVid]);
    }
  };

  const collectHookOps = (
    vid: number,
    trigName: string,
    hook: HookIr | undefined,
    fallbackTags: readonly string[] | undefined,
    checkDefs: Set<number>,
    queryDefs: Set<number>,
    spawnDefs: Set<number>,
    callSkillIds: Set<number>,
  ): void => {
    if (!hook) return;
    const trigId = trigIdOf(trigName);
    const fmask = filterToMask(hook.filters);
    let qmask = 0;
    for (const qref of hook.queries ?? []) {
      if (typeof qref.queryId === "number") {
        const qdef = queryById.get(qref.queryId);
        if (qdef?.sexpr) {
          qmask |= queryToMaskAndDefs(qdef.sexpr, queryDefs);
        }
      }
    }
    if (hook.referencedSymbols) {
      for (const v of Object.values(hook.referencedSymbols)) {
        if (typeof v === "number" && entById.has(v)) {
          checkDefs.add(v);
        }
      }
    }

    if (hook.classification === "FastOp" && hook.ops && hook.ops.length > 0) {
      for (const fo of hook.ops) {
        const args = fo.args ?? [];
        const opId = opIdOf(fo.op);
        let elemTag = pickElemTag(grammar, fallbackTags);
        let n0 = 0;
        let n1 = 0;
        let n2 = 0;
        let n3 = 0;
        if (fo.op === ":damage") {
          const dt = typeof args[0] === "number" ? Math.trunc(args[0]) : 0;
          elemTag = elemTagOf(DMG_CODE_TO_TAG[dt] ?? "physical");
          n0 = safeNum(args[1]);
        } else if (fo.op === ":heal" || fo.op === ":increaseMaxHealth") {
          elemTag = elemTagOf("heal");
          n0 = safeNum(args[0]);
        } else if (fo.op === ":generateDice" || fo.op === ":convertDice" || fo.op === ":e.fixDice") {
          if (args[0] === "activeElement") elemTag = elemTagOf("activeElement");
          else if (args[0] === "randomElement") elemTag = elemTagOf("randomElement");
          else if (typeof args[0] === "number") elemTag = elemTagOf(DICE_CODE_TO_TAG[Math.trunc(args[0])] ?? "omni");
          n0 = args[1] === "all" ? 8 : safeNum(args[1]);
        } else if (fo.op === ":drawCards" || fo.op === ":discardMaxCostHands" || fo.op === ":gainEnergy" || fo.op === ":consumeUsage" || fo.op === ":immune" || fo.op === ":rerollDice") {
          n0 = safeNum(args[0] ?? 1);
        } else if (fo.op === ":e.increaseDamage" || fo.op === ":e.decreaseDamage" || fo.op === ":e.multiplyDamage" || fo.op === ":e.divideDamage" || fo.op === ":e.deductOmniCost" || fo.op === ":e.deductVoidCost") {
          n0 = safeNum(args[0] ?? 1);
        } else if (fo.op === ":e.deductCost" || fo.op === ":e.addCost") {
          if (typeof args[0] === "number") elemTag = elemTagOf(DICE_CODE_TO_TAG[Math.trunc(args[0])] ?? "omni");
          n0 = safeNum(args[1] ?? 1);
        } else if (fo.op === ":summon" || fo.op === ":combatStatus" || fo.op === ":characterStatus" || fo.op === ":createHandCard" || fo.op === ":createPileCards") {
          if (typeof args[0] === "number" && entById.has(args[0])) spawnDefs.add(args[0]);
          if (fo.op === ":createPileCards") n0 = safeNum(args[1] ?? 1);
        } else if (fo.op === ":createEntity") {
          if (typeof args[1] === "number" && entById.has(args[1])) spawnDefs.add(args[1]);
        } else if (fo.op === ":useSkill" && typeof args[0] === "number") {
          callSkillIds.add(args[0]);
        } else if (fo.op === ":selectAndCreateHandCard" || fo.op === ":selectAndPlay") {
          if (Array.isArray(args[0])) {
            for (const x of args[0]) {
              if (typeof x === "number" && entById.has(x)) spawnDefs.add(x);
            }
          }
        } else if (fo.op === ":gainNightsoul" || fo.op === ":consumeNightsoul" || fo.op === ":attachCostReduction") {
          elemTag = fo.op === ":attachCostReduction" ? elemTagOf("omni") : elemTagOf("nightsoulsBlessing");
          n0 = safeNum(args[1] ?? 1);
        }
        addOp(vid, { trigId, opId, elemTagId: elemTag, qmask, fmask, n0, n1, n2, n3 });
      }
      return;
    }

    const astOps: string[] = [];
    const astRefs = new Set<number>();
    const varOps: string[] = [];
    extractAstCallsAndRefs(hook.ast, astOps, astRefs, varOps);
    for (const r of astRefs) {
      if (entById.has(r)) checkDefs.add(r);
    }
    const dedup = [...new Set([...astOps, ...varOps])];
    if (dedup.length === 0) {
      if (fmask !== 0 || qmask !== 0) {
        addOp(vid, {
          trigId,
          opId: opIdOf(fmask !== 0 ? "FILTER_ONLY" : "QUERY_ONLY"),
          elemTagId: pickElemTag(grammar, fallbackTags),
          qmask,
          fmask,
          n0: hook.filters?.length ?? 0,
          n1: hook.queries?.length ?? 0,
          n2: 0,
          n3: 0,
        });
      }
      return;
    }
    for (const opName of dedup.slice(0, 6)) {
      addOp(vid, {
        trigId,
        opId: opIdOf(opName),
        elemTagId: pickElemTag(grammar, fallbackTags),
        qmask,
        fmask,
        n0: hook.filters?.length ?? 0,
        n1: hook.queries?.length ?? 0,
        n2: 0,
        n3: 0,
      });
    }
  };

  const processSkill = (
    sk: SkillIr,
    ownerVid: number | undefined,
    ownerTags: readonly string[] | undefined,
  ): void => {
    const vid = resolveSkillVid(sk.id);
    if (vid === undefined || vid <= 0 || vid >= vocabActiveLen) return;
    const alreadyActive = rowActive[vid] === 1;
    rowActive[vid] = 1;
    if (ownerVid !== undefined) {
      addEdge(ownerVid, "OWNS_SKILL", vid);
      addEdge(vid, "OWNED_BY", ownerVid);
    }
    if (alreadyActive) return;

    const queryDefs = new Set<number>();
    const checkDefs = new Set<number>();
    const spawnDefs = new Set<number>();
    const callSkillIds = new Set<number>();
    const trigName = sk.triggerOn ?? "initiative";
    const trigId = trigIdOf(trigName);
    let initQmask = 0;
    for (const tq of sk.initiativeConfig?.targetQueries ?? []) {
      if (typeof tq.queryId === "number") {
        const qdef = queryById.get(tq.queryId);
        if (qdef?.sexpr) initQmask |= queryToMaskAndDefs(qdef.sexpr, queryDefs);
      }
    }
    const [dTot, vTot, eTot] = safeCostTuple(sk.initiativeConfig?.requiredCost);
    if (sk.initiativeConfig) {
      addOp(vid, {
        trigId,
        opId: opIdOf("SKILL_COST_PROFILE"),
        elemTagId: pickElemTag(grammar, ownerTags),
        qmask: initQmask,
        fmask: filterToMask(sk.hook?.filters),
        n0: safeNum(dTot),
        n1: safeNum(vTot),
        n2: safeNum(eTot),
        n3: (sk.initiativeConfig.shouldFast ? 1 : 0) + (sk.initiativeConfig.gainEnergy ? 2 : 0),
      });
    }

    const bn = sk.origin?.builtin;
    if (bn) {
      const bnOp = BUILTIN_TO_OPCODE[bn];
      addOp(vid, {
        trigId,
        opId: bnOp ? opIdOf(bnOp) : 1,
        elemTagId: pickElemTag(grammar, ownerTags),
        qmask: initQmask,
        fmask: filterToMask(sk.hook?.filters),
        n0: 0,
        n1: 0,
        n2: 0,
        n3: 0,
      });
    }

    collectHookOps(vid, trigName, sk.hook, ownerTags, checkDefs, queryDefs, spawnDefs, callSkillIds);

    if (typeof sk.origin?.params?.nextStatus === "number") {
      addEdge(vid, "NEXT_STATUS", vocab.entries[`e:${sk.origin.params.nextStatus}`]);
    }
    if (typeof sk.origin?.params?.skill === "number") {
      addEdge(vid, "PREPARES_SKILL", resolveSkillVid(sk.origin.params.skill));
    }
    for (const sid of spawnDefs) {
      const se = entById.get(sid);
      const rel = se && (se.type === "eventCard" || se.type === "equipment" || se.type === "support")
        ? "CREATES_CARD"
        : "SPAWNS_ENTITY";
      addEdge(vid, rel, vocab.entries[`e:${sid}`]);
    }
    for (const cid of callSkillIds) addEdge(vid, "CALLS_SKILL", resolveSkillVid(cid));
    for (const qd of queryDefs) addEdge(vid, "QUERIES_DEF", vocab.entries[`e:${qd}`] ?? vocab.entries[`c:${qd}`]);
    for (const cd of checkDefs) addEdge(vid, "CHECKS_DEF", vocab.entries[`e:${cd}`]);
  };

  // Populate Characters
  for (const ch of ir.characters) {
    const vid = vocab.entries[`c:${ch.id}`];
    if (vid === undefined || vid <= 0 || vid >= vocabActiveLen) continue;
    rowActive[vid] = 1;
    const maxE = ch.maxEnergy ?? ch.specialEnergy?.slotSize ?? ch.specialEnergy?.max ?? 0;
    addOp(vid, {
      trigId: trigIdOf("PASSIVE_TAG"),
      opId: opIdOf("CHAR_PROFILE"),
      elemTagId: pickElemTag(grammar, ch.tags),
      qmask: 0,
      fmask: 0,
      n0: safeNum(ch.maxHealth ?? 10),
      n1: safeNum(maxE),
      n2: safeNum((ch.skills ?? []).length),
      n3: (ch.enabledLunarReactions && ch.enabledLunarReactions.length > 0 ? 1 : 0) + (ch.associatedNightsoulsBlessingId ? 2 : 0),
    });
    if (ch.associatedNightsoulsBlessingId) {
      addEdge(vid, "NIGHTSOUL_OF_CHAR", vocab.entries[`e:${ch.associatedNightsoulsBlessingId}`]);
    }
    const checkDefs = new Set<number>();
    const queryDefs = new Set<number>();
    const spawnDefs = new Set<number>();
    const callSkillIds = new Set<number>();
    for (const sn of ch.snippets ?? []) {
      collectHookOps(vid, "SNIPPET", sn.hook, ch.tags, checkDefs, queryDefs, spawnDefs, callSkillIds);
    }
    for (const sk of ch.skills ?? []) {
      processSkill(sk, vid, ch.tags);
    }
    for (const sid of spawnDefs) addEdge(vid, "SPAWNS_ENTITY", vocab.entries[`e:${sid}`]);
    for (const qd of queryDefs) addEdge(vid, "QUERIES_DEF", vocab.entries[`e:${qd}`]);
    for (const cd of checkDefs) addEdge(vid, "CHECKS_DEF", vocab.entries[`e:${cd}`]);
  }

  // Populate Entities (cards, summons, statuses, combatStatuses, attachments)
  for (const e of allEnts) {
    const vid = vocab.entries[`e:${e.id}`];
    if (vid === undefined || vid <= 0 || vid >= vocabActiveLen) continue;
    rowActive[vid] = 1;
    const varVals = Object.values(e.varConfigs ?? {}).map((v) => v.initialValue ?? 0);
    addOp(vid, {
      trigId: trigIdOf("PASSIVE_TAG"),
      opId: opIdOf("ENTITY_PROFILE"),
      elemTagId: pickElemTag(grammar, e.tags),
      qmask: 0,
      fmask: 0,
      n0: safeNum(varVals[0] ?? 0),
      n1: safeNum(varVals[1] ?? 0),
      n2: safeNum((e.skills ?? []).length),
      n3: (e.disposeWhenUsageIsZero ? 1 : 0) + (e.disposeOnMasterDefeated ? 2 : 0) + ((e.stagedHooks?.length ?? 0) > 0 ? 4 : 0),
    });

    const talentCharId = e.macros?.talent?.characters?.[0];
    if (talentCharId !== undefined && charById.has(talentCharId)) {
      const cVid = vocab.entries[`c:${talentCharId}`];
      addEdge(vid, "TALENT_OF_CHAR", cVid);
      addEdge(cVid ?? 0, "TALENT_OF_CHAR", vid);
    }

    const conflictRaw: readonly number[] = Array.isArray(e.conflictWith)
      ? e.conflictWith
      : typeof e.conflictWith === "number"
        ? [e.conflictWith]
        : typeof e.conflictWith === "object" &&
            e.conflictWith !== null &&
            "ids" in e.conflictWith &&
            Array.isArray(e.conflictWith.ids)
          ? e.conflictWith.ids
          : [];
    for (const cid of conflictRaw) {
      addEdge(vid, "CONFLICTS_WITH", vocab.entries[`e:${cid}`]);
    }

    for (const mod of e.modifications ?? []) {
      const mop = ATT_MOD_TO_OPCODE[mod.type];
      addOp(vid, {
        trigId: trigIdOf("ATTACHMENT_MOD"),
        opId: mop ? opIdOf(mop) : 1,
        elemTagId: elemTagOf(
          mod.toType !== undefined
            ? DICE_CODE_TO_TAG[mod.toType]
            : mod.tuningTarget !== undefined
              ? DICE_CODE_TO_TAG[mod.tuningTarget]
              : undefined,
        ),
        qmask: 0,
        fmask: 0,
        n0: safeNum(mod.toType ?? mod.tuningTarget ?? 0),
        n1: 0,
        n2: 0,
        n3: 0,
      });
    }

    const checkDefs = new Set<number>();
    const queryDefs = new Set<number>();
    const spawnDefs = new Set<number>();
    const callSkillIds = new Set<number>();
    for (const sh of e.stagedHooks ?? []) {
      collectHookOps(vid, "STAGED", sh, e.tags, checkDefs, queryDefs, spawnDefs, callSkillIds);
    }
    for (const sn of e.snippets ?? []) {
      collectHookOps(vid, "SNIPPET", sn.hook, e.tags, checkDefs, queryDefs, spawnDefs, callSkillIds);
    }
    for (const sk of e.skills ?? []) {
      processSkill(sk, vid, e.tags);
    }
    for (const sid of spawnDefs) {
      const se = entById.get(sid);
      const rel = se && (se.type === "eventCard" || se.type === "equipment" || se.type === "support")
        ? "CREATES_CARD"
        : "SPAWNS_ENTITY";
      addEdge(vid, rel, vocab.entries[`e:${sid}`]);
    }
    for (const cid of callSkillIds) addEdge(vid, "CALLS_SKILL", resolveSkillVid(cid));
    for (const qd of queryDefs) addEdge(vid, "QUERIES_DEF", vocab.entries[`e:${qd}`] ?? vocab.entries[`c:${qd}`]);
    for (const cd of checkDefs) addEdge(vid, "CHECKS_DEF", vocab.entries[`e:${cd}`]);
  }

  // Ensure any standalone top-level skills are also processed
  for (const top of ir.skills) {
    if (top.skill) {
      processSkill(top.skill, undefined, undefined);
    }
  }

  // Pack contiguous sections
  const kOps = grammar.kOps;
  const kNbr = grammar.kNbr;
  const numVals = grammar.numVals;
  const opTrig = new Uint8Array(vAct * kOps);
  const opIdBuf = new Uint8Array(vAct * kOps);
  const opElem = new Uint8Array(vAct * kOps);
  const opQmask = new Uint16Array(vAct * kOps);
  const opFmask = new Uint16Array(vAct * kOps);
  const opNums = new Float32Array(vAct * kOps * numVals);
  const nbrVid = new Uint16Array(vAct * kNbr);
  const nbrRel = new Uint8Array(vAct * kNbr);

  let totalOps = 0;
  let totalEdges = 0;
  let activeCount = 0;

  for (let vid = 1; vid < vocabActiveLen; vid++) {
    if (rowActive[vid] === 0) continue;
    activeCount += 1;
    const ops = rowOps[vid] ?? [];
    for (let i = 0; i < ops.length && i < kOps; i++) {
      const s = ops[i]!;
      const off = vid * kOps + i;
      opTrig[off] = s.trigId;
      opIdBuf[off] = s.opId;
      opElem[off] = s.elemTagId;
      opQmask[off] = s.qmask;
      opFmask[off] = s.fmask;
      opNums[off * numVals + 0] = s.n0;
      opNums[off * numVals + 1] = s.n1;
      opNums[off * numVals + 2] = s.n2;
      opNums[off * numVals + 3] = s.n3;
      totalOps += 1;
    }
    const edgeMap = rowEdges[vid];
    if (edgeMap) {
      const sortedEdges = [...edgeMap.values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      for (let i = 0; i < sortedEdges.length && i < kNbr; i++) {
        const pair = sortedEdges[i]!;
        const off = vid * kNbr + i;
        nbrRel[off] = pair[0];
        nbrVid[off] = pair[1];
        totalEdges += 1;
      }
    }
  }

  // 2-pass ir_row_hash[v] (propagates 1-hop neighbor mutations to owners)
  const h0 = new BigUint64Array(vAct);
  for (let vid = 1; vid < vocabActiveLen; vid++) {
    if (rowActive[vid] === 0) continue;
    let h = FNV_OFFSET;
    h = fnvByte(h, 1);
    const sem = semByVid.get(vid);
    if (sem) {
      for (let d = 0; d < 64; d++) h = fnvF32(h, sem[d] ?? 0);
    }
    for (let i = 0; i < kOps; i++) {
      const off = vid * kOps + i;
      h = fnvByte(h, opTrig[off] ?? 0);
      h = fnvByte(h, opIdBuf[off] ?? 0);
      h = fnvByte(h, opElem[off] ?? 0);
      h = fnvU16(h, opQmask[off] ?? 0);
      h = fnvU16(h, opFmask[off] ?? 0);
      for (let j = 0; j < numVals; j++) h = fnvF32(h, opNums[off * numVals + j] ?? 0);
    }
    h0[vid] = h;
  }
  const irRowHash = new BigUint64Array(vAct);
  for (let vid = 1; vid < vocabActiveLen; vid++) {
    if (rowActive[vid] === 0) continue;
    let h = fnvU64(FNV_OFFSET, h0[vid] ?? 0n);
    for (let i = 0; i < kNbr; i++) {
      const off = vid * kNbr + i;
      const nv = nbrVid[off] ?? 0;
      const nr = nbrRel[off] ?? 0;
      if (nv === 0) continue;
      h = fnvByte(h, nr);
      h = fnvU16(h, nv);
      h = fnvU64(h, h0[nv] ?? 0n);
    }
    irRowHash[vid] = h;
  }

  // Write contiguous little-endian binary
  const totalBytes =
    64 +
    vAct +
    vAct * kOps * 3 +
    vAct * kOps * 2 * 2 +
    vAct * kOps * numVals * 4 +
    vAct * kNbr * 2 +
    vAct * kNbr +
    vAct * 8;
  const buf = Buffer.alloc(totalBytes);
  let pos = 0;
  buf.write("GTSIR01\0", pos, 8, "ascii");
  pos += 8;
  buf.writeUInt32LE(grammar.version, pos);
  pos += 4;
  buf.writeUInt32LE(vAct, pos);
  pos += 4;
  buf.writeUInt32LE(vocabActiveLen, pos);
  pos += 4;
  buf.writeUInt32LE(kOps, pos);
  pos += 4;
  buf.writeUInt32LE(kNbr, pos);
  pos += 4;
  buf.writeUInt32LE(numVals, pos);
  pos += 4;
  buf.writeBigUInt64LE(grammar.schemaHash, pos);
  pos += 8;
  buf.writeBigUInt64LE(vocabPrefixHash, pos);
  pos += 8;
  buf.writeBigUInt64LE(vocabHash, pos);
  pos += 8;
  buf.writeBigUInt64LE(0n, pos);
  pos += 8;

  Buffer.from(rowActive.buffer).copy(buf, pos);
  pos += rowActive.byteLength;
  Buffer.from(opTrig.buffer).copy(buf, pos);
  pos += opTrig.byteLength;
  Buffer.from(opIdBuf.buffer).copy(buf, pos);
  pos += opIdBuf.byteLength;
  Buffer.from(opElem.buffer).copy(buf, pos);
  pos += opElem.byteLength;
  for (let i = 0; i < opQmask.length; i++) {
    buf.writeUInt16LE(opQmask[i] ?? 0, pos);
    pos += 2;
  }
  for (let i = 0; i < opFmask.length; i++) {
    buf.writeUInt16LE(opFmask[i] ?? 0, pos);
    pos += 2;
  }
  for (let i = 0; i < opNums.length; i++) {
    buf.writeFloatLE(opNums[i] ?? 0, pos);
    pos += 4;
  }
  for (let i = 0; i < nbrVid.length; i++) {
    buf.writeUInt16LE(nbrVid[i] ?? 0, pos);
    pos += 2;
  }
  Buffer.from(nbrRel.buffer).copy(buf, pos);
  pos += nbrRel.byteLength;
  for (let i = 0; i < irRowHash.length; i++) {
    buf.writeBigUInt64LE(irRowHash[i] ?? 0n, pos);
    pos += 8;
  }
  if (pos !== totalBytes) {
    throw new Error(`Binary size mismatch: wrote ${pos}, expected ${totalBytes}`);
  }

  fs.mkdirSync(path.dirname(outBinPath), { recursive: true });
  fs.writeFileSync(outBinPath, buf);
  console.log(
    `[emit_gts_ir_tokens] v_act=${vAct} (active=${activeCount}/${vocabActiveLen - 1}), ops=${totalOps}, edges=${totalEdges}, bytes=${totalBytes} (${(totalBytes / 1024).toFixed(1)} KiB), gts_ir_schema_hash=0x${grammar.schemaHash.toString(16).padStart(16, "0")}, vocab_prefix_hash=0x${vocabPrefixHash.toString(16).padStart(16, "0")}`,
  );
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href
) {
  const irPath = process.argv[2];
  const grammarPath = process.argv[3] ?? "schema/gts_ir_vocab.toml";
  const outBinPath = process.argv[4] ?? "crates/retaim-core/src/v2/generated/gts_ir_tokens.bin";
  const vocabRegistryPath = process.argv[5] ?? "vocab_registry.json";
  const staticSemPath = process.argv[6];
  if (!irPath) {
    throw new Error(
      "Usage: node ts/src/compiler/emit_gts_ir_tokens.ts <ir.json> [schema/gts_ir_vocab.toml] [out.bin] [vocab_registry.json] [static_sem.bin]",
    );
  }
  emitGtsIrTokens(irPath, grammarPath, outBinPath, vocabRegistryPath, staticSemPath);
}
