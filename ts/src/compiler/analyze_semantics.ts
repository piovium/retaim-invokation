// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Wave E1 / Tier C `.gts` 2-hop Semantic Analyzer:
// - Extracts 32-channel `PROD_BUS` and `CONS_BUS [VOCAB_SIZE, 32]` directly from exported `.gts` IR
//   (FastOps, triggers, tags, and 2-hop spawned-entity closure) with ZERO per-card hardcoding.
// - Audits `STATIC_SEM_V2` vs `STATIC_SEM_V3` collision rates across obtainable action cards.
// - Computes compile-time `Constant-Q` 32-bucket threat clustering (0/32 dead buckets, entropy >= 4.7 bits).
// - Writes `runs/gts_bus_tables_v7.bin` (`[VOCAB_SIZE, 32]` FP32 `prod` + `[VOCAB_SIZE, 32]` FP32 `cons`)
//   for direct consumption by `RetaimNetV7` `GTS-Sheaf-Bus`.

import console from "node:console";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath, pathToFileURL } from "node:url";
import { VOCAB_SIZE } from "./generated_schema.ts";
import {
  computeCleanGtsBusV10Tables,
  computeCleanGtsBusV12Tables,
  computeCleanGtsBusV9Tables,
  summarizeBusChannels,
} from "./op_semantics.ts";

const BUS_DIM = 32;
const NUM_THREAT_BUCKETS = 32;

// 32 universal semantic bus channels (matching GI-TCG mechanics, zero per-card IDs):
//  0.. 7: Cryo, Hydro, Pyro, Electro, Anemo, Geo, Dendro, Physical/Piercing damage or aura
//  8..11: Elemental reactions (Amp: Melt/Vape, Freeze/Superconduct, Electro/Swirl/Cryst, Dendro/Burning/Lunar)
// 12..19: Economy & tempo (DiceGen, CostReduce, CardDraw, EnergyGen, FastSwitch, FastAction, Heal, Shield)
// 20..27: Entity/Zone lifecycle (Summon, Support, Weapon, Artifact, Talent, Food, ArcaneLegend, Status/Attach)
// 28..31: Trigger / Resource mechanics (Discard/Tune, EndPhase, OnSkill/OnPlayCard, Nightsoul/Lunar/UsageMod)

interface FastOpIr {
  op: string;
  args?: unknown[];
}

interface HookIr {
  classification?: string;
  ops?: FastOpIr[];
  source?: string;
  ast?: unknown;
  referencedSymbols?: Record<string, number>;
}

interface SkillOriginIr {
  detailedEvent?: string;
  listenTo?: string;
  enableHandTriggering?: boolean;
  enablePileTriggering?: boolean;
}

interface InitiativeConfigIr {
  costSize?: number;
  diceCostSize?: number;
  gainEnergy?: boolean;
  shouldFast?: boolean;
}

interface SkillIr {
  id: number;
  ownerType?: string;
  triggerOn?: string;
  skillType?: string | null;
  tags?: string[];
  origin?: SkillOriginIr;
  initiativeConfig?: InitiativeConfigIr;
  hook?: HookIr;
}

interface TopSkillIr {
  id: number;
  skill: SkillIr;
}

interface EntityIr {
  id: number;
  type: string;
  tags?: string[];
  obtainable?: boolean;
  varConfigs?: Record<string, unknown>;
  stagedHooks?: HookIr[];
  skills?: SkillIr[];
}

interface CharacterIr {
  id: number;
  tags?: string[];
  maxHealth?: number;
  maxEnergy?: number;
  skills?: SkillIr[];
}

interface ExportedIr {
  characters: CharacterIr[];
  skills: TopSkillIr[];
  cards: EntityIr[];
  summons: EntityIr[];
  statuses: EntityIr[];
  combatStatuses: EntityIr[];
  attachments: EntityIr[];
}

interface VocabRegistryJson {
  vocab_size: number;
  entries: Record<string, number>;
}

const ELEM_CH: Readonly<Record<string, number>> = {
  cryo: 0,
  Cryo: 0,
  hydro: 1,
  Hydro: 1,
  pyro: 2,
  Pyro: 2,
  electro: 3,
  Electro: 3,
  anemo: 4,
  Anemo: 4,
  geo: 5,
  Geo: 5,
  dendro: 6,
  Dendro: 6,
  physical: 7,
  Physical: 7,
  piercing: 7,
  Piercing: 7,
};

function strArg(v: unknown): string {
  if (typeof v === "string") return v;
  if (typeof v === "number") return String(v);
  if (v && typeof v === "object") {
    const rec = v as Record<string, unknown>;
    if (typeof rec.name === "string") return rec.name;
    if (typeof rec.value === "string") return rec.value;
    if (typeof rec.member === "string") return rec.member;
    if (typeof rec.id === "number") return String(rec.id);
  }
  return "";
}

// DamageKind enum from crates/retaim-core/src/v2/types.rs:
// 0=Physical, 1=Cryo, 2=Hydro, 3=Pyro, 4=Electro, 5=Anemo, 6=Geo, 7=Dendro, 8=Piercing, 9=Heal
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

function collectAstOps(node: unknown, ops: string[], spawns: number[], depth = 0): void {
  if (!node || typeof node !== "object" || depth > 24) return;
  if (Array.isArray(node)) {
    for (const item of node) collectAstOps(item, ops, spawns, depth + 1);
    return;
  }
  const rec = node as Record<string, unknown>;
  if (rec.type === "GTSShortcutArgumentExpression" && rec.property && typeof rec.property === "object") {
    const prop = rec.property as Record<string, unknown>;
    if (typeof prop.name === "string") ops.push(`:${prop.name}`);
  }
  if (rec.type === "MemberExpression" && rec.object && typeof rec.object === "object" && rec.property && typeof rec.property === "object") {
    const obj = rec.object as Record<string, unknown>;
    const prop = rec.property as Record<string, unknown>;
    if (obj.name === "DamageType" && typeof prop.name === "string") {
      ops.push(`DamageType.${prop.name}`);
    } else if (obj.name === "Element" && typeof prop.name === "string") {
      ops.push(`Element.${prop.name}`);
    } else if (typeof prop.name === "string") {
      ops.push(`.${prop.name}`);
    }
  }
  if (typeof rec.op === "string") ops.push(rec.op);
  if (typeof rec.entityId === "number") spawns.push(rec.entityId);
  if (typeof rec.defId === "number") spawns.push(rec.defId);
  for (const val of Object.values(rec)) {
    if (val && typeof val === "object") {
      collectAstOps(val, ops, spawns, depth + 1);
    }
  }
}

function analyzeSkill(
  sk: SkillIr,
  prod: Float32Array,
  cons: Float32Array,
  spawnsOut: Set<number>,
): void {
  const trig = (sk.triggerOn ?? "").toLowerCase();
  const det = (sk.origin?.detailedEvent ?? "").toLowerCase();

  // Consumer channels from trigger/event listening
  if (det.includes("endphase") || trig.includes("endphase")) cons[29] = 1.0;
  if (
    det.includes("useskill") ||
    det.includes("playcard") ||
    det.includes("action") ||
    trig.includes("useskill") ||
    trig.includes("playcard")
  ) {
    cons[30] = 1.0;
  }
  if (det.includes("switch") || trig.includes("switch")) cons[16] = 1.0;
  if (det.includes("discard") || det.includes("tune") || sk.origin?.enableHandTriggering) cons[28] = 1.0;
  if (det.includes("reaction") || trig.includes("reaction")) {
    cons[8] = 1.0;
    cons[9] = 1.0;
    cons[10] = 1.0;
    cons[11] = 1.0;
  }
  if (det.includes("damage") || trig.includes("damage")) cons[7] = 1.0;
  if (det.includes("heal") || trig.includes("heal")) cons[18] = 1.0;
  if (det.includes("dice") || det.includes("roll") || trig.includes("roll")) cons[12] = 1.0;
  if (det.includes("nightsoul") || det.includes("usage") || det.includes("effect") || det.includes("lunar")) {
    cons[31] = 1.0;
  }
  if (sk.initiativeConfig?.shouldFast) prod[17] = 1.0;
  if (sk.initiativeConfig?.costSize !== undefined) {
    cons[12] = Math.max(cons[12] ?? 0, Math.min(1.0, sk.initiativeConfig.costSize / 5.0));
  }

  const ops: string[] = [];
  const spawns: number[] = [];
  if (sk.hook?.referencedSymbols) {
    for (const symId of Object.values(sk.hook.referencedSymbols)) {
      if (typeof symId === "number") spawns.push(symId);
    }
  }
  if (sk.hook?.ops) {
    for (const fop of sk.hook.ops) {
      ops.push(fop.op);
      const args = fop.args ?? [];
      if (fop.op === ":damage" || fop.op === ":applyAura" || fop.op === ":piercingDamage") {
        const arg0 = args[0];
        if (typeof arg0 === "number") {
          const ch = DAMAGE_KIND_TO_BUS[arg0];
          if (ch !== undefined) {
            const amt = typeof args[1] === "number" ? Math.min(1.0, Math.max(0.25, args[1] / 5.0)) : 0.7;
            prod[ch] = Math.max(prod[ch] ?? 0, amt);
          }
        } else {
          const dt = strArg(arg0);
          for (const [k, ch] of Object.entries(ELEM_CH)) {
            if (dt.includes(k)) prod[ch] = 1.0;
          }
        }
      }
      if (
        fop.op === ":summon" ||
        fop.op === ":characterStatus" ||
        fop.op === ":combatStatus" ||
        fop.op === ":createEntity" ||
        fop.op === ":createHandCard" ||
        fop.op === ":createHandCards" ||
        fop.op === ":createPileCard" ||
        fop.op === ":createPileCards" ||
        fop.op === ":attach"
      ) {
        for (const a of args) {
          if (typeof a === "number" && a >= 100) spawns.push(a);
        }
      }
    }
  }
  if (sk.hook?.ast) {
    collectAstOps(sk.hook.ast, ops, spawns);
  }
  for (const sid of spawns) spawnsOut.add(sid);

  for (const op of ops) {
    const o = op.toLowerCase();
    for (const [k, ch] of Object.entries(ELEM_CH)) {
      if (o.includes(`.${k}`) || o === k) prod[ch] = Math.max(prod[ch] ?? 0, 0.8);
    }
    if (o.includes("damage")) prod[7] = Math.max(prod[7] ?? 0, 0.4);
    if (o.includes("heal")) prod[18] = 1.0;
    if (o.includes("shield") || o.includes("decreasedamage") || o.includes("immune")) prod[19] = 1.0;
    if (o.includes("generatedice") || o.includes("adddice") || o.includes("fixdice") || o.includes("reroll")) {
      prod[12] = 1.0;
    }
    if (o.includes("deduct") || o.includes("costreduction") || o.includes("lesscost")) prod[13] = 1.0;
    if (o.includes("draw")) prod[14] = 1.0;
    if (o.includes("gainenergy") || o.includes("energy")) prod[15] = 1.0;
    if (o.includes("switchactive") || o.includes("switch")) prod[16] = 1.0;
    if (o.includes("setfastaction") || o.includes("fastaction")) prod[17] = 1.0;
    if (o.includes("summon")) prod[20] = 1.0;
    if (o.includes("support")) prod[21] = 1.0;
    if (o.includes("status") || o.includes("attach")) prod[27] = 1.0;
    if (o.includes("discard") || o.includes("tune")) prod[28] = 1.0;
    if (o.includes("nightsoul") || o.includes("lunar") || o.includes("usage")) prod[31] = 1.0;
    if (o.includes("melt") || o.includes("vaporize")) prod[8] = 1.0;
    if (o.includes("freeze") || o.includes("frozen") || o.includes("superconduct")) prod[9] = 1.0;
    if (o.includes("swirl") || o.includes("crystallize") || o.includes("overload") || o.includes("electrocharged")) {
      prod[10] = 1.0;
    }
    if (o.includes("bloom") || o.includes("quicken") || o.includes("burning")) prod[11] = 1.0;
  }
}

function addTagsToBus(tags: string[] | undefined, entType: string | undefined, prod: Float32Array, cons: Float32Array): void {
  if (entType) {
    const et = entType.toLowerCase();
    if (et === "summon") prod[20] = 1.0;
    else if (et === "support") prod[21] = 1.0;
    else if (et === "equipment") prod[22] = 1.0;
    else if (et.includes("status") || et === "attachment") prod[27] = 1.0;
  }
  if (!tags) return;
  for (const raw of tags) {
    const t = raw.toLowerCase();
    const elem = ELEM_CH[t];
    if (elem !== undefined) {
      prod[elem] = 1.0;
      cons[elem] = Math.max(cons[elem] ?? 0, 0.5);
    }
    if (t.includes("weapon") || t === "sword" || t === "claymore" || t === "polearm" || t === "bow" || t === "catalyst") {
      prod[22] = 1.0;
    }
    if (t === "artifact") prod[23] = 1.0;
    if (t === "talent") prod[24] = 1.0;
    if (t === "food") prod[25] = 1.0;
    if (t === "legend") prod[26] = 1.0;
    if (t === "shield") prod[19] = 1.0;
    if (t.includes("lunar") || t.includes("nightsoul")) prod[31] = 1.0;
    if (t === "companion" || t === "location" || t === "item") prod[21] = 1.0;
  }
}

function entropyBits(counts: number[]): number {
  const total = counts.reduce((a, b) => a + b, 0);
  if (total <= 0) return 0;
  let h = 0;
  for (const c of counts) {
    if (c > 0) {
      const p = c / total;
      h -= p * Math.log2(p);
    }
  }
  return h;
}

/** Deterministic capacity-balanced k-means ("Constant-Q" 32 buckets) over feature vectors. */
export function fitConstantQBuckets(
  vecs: readonly Float32Array[],
  k: number,
  maxCapMult = 1.25,
): { assign: number[]; counts: number[]; entropy: number } {
  const n = vecs.length;
  const dim = vecs[0]?.length ?? 0;
  const maxCap = Math.ceil((n / k) * maxCapMult);

  // Deterministic k-means++ farthest-point seeding
  const centers: Float32Array[] = [];
  centers.push(new Float32Array(vecs[0] ?? []));
  const minD = new Float64Array(n).fill(Infinity);
  for (let c = 1; c < k; c++) {
    const prev = centers[c - 1]!;
    let bestIdx = 0;
    let bestVal = -1;
    for (let i = 0; i < n; i++) {
      const v = vecs[i]!;
      let d2 = 0;
      for (let j = 0; j < dim; j++) {
        const diff = (v[j] ?? 0) - (prev[j] ?? 0);
        d2 += diff * diff;
      }
      if (d2 < minD[i]!) minD[i] = d2;
      if (minD[i]! > bestVal) {
        bestVal = minD[i]!;
        bestIdx = i;
      }
    }
    centers.push(new Float32Array(vecs[bestIdx]!));
  }

  const assign = new Array<number>(n).fill(0);
  const counts = new Array<number>(k).fill(0);
  for (let iter = 0; iter < 25; iter++) {
    counts.fill(0);
    // Order items by sharpest preference (distance to 2nd-best minus best) for tight balanced assignment
    const pref: { idx: number; order: number[]; margin: number }[] = [];
    for (let i = 0; i < n; i++) {
      const v = vecs[i]!;
      const dists: [number, number][] = [];
      for (let c = 0; c < k; c++) {
        const cen = centers[c]!;
        let d2 = 0;
        for (let j = 0; j < dim; j++) {
          const diff = (v[j] ?? 0) - (cen[j] ?? 0);
          d2 += diff * diff;
        }
        dists.push([d2, c]);
      }
      dists.sort((a, b) => a[0] - b[0]);
      const margin = (dists[1]?.[0] ?? 0) - (dists[0]?.[0] ?? 0);
      pref.push({ idx: i, order: dists.map((x) => x[1]), margin });
    }
    pref.sort((a, b) => b.margin - a.margin);
    for (const item of pref) {
      let chosen = item.order[0]!;
      for (const c of item.order) {
        if ((counts[c] ?? 0) < maxCap) {
          chosen = c;
          break;
        }
      }
      assign[item.idx] = chosen;
      counts[chosen] = (counts[chosen] ?? 0) + 1;
    }
    // Recompute centroids
    for (let c = 0; c < k; c++) {
      centers[c]!.fill(0);
    }
    for (let i = 0; i < n; i++) {
      const c = assign[i]!;
      const cen = centers[c]!;
      const v = vecs[i]!;
      for (let j = 0; j < dim; j++) {
        cen[j] = (cen[j] ?? 0) + (v[j] ?? 0);
      }
    }
    for (let c = 0; c < k; c++) {
      const cnt = counts[c] ?? 0;
      if (cnt > 0) {
        const cen = centers[c]!;
        for (let j = 0; j < dim; j++) cen[j] = (cen[j] ?? 0) / cnt;
      }
    }
  }
  return { assign, counts, entropy: entropyBits(counts) };
}

export function computeGtsBusTables(
  ir: ExportedIr,
  vocabEntries: Readonly<Record<string, number>>,
): {
  prodTable: Float32Array;
  consTable: Float32Array;
  entProd2: Map<number, Float32Array>;
  entCons2: Map<number, Float32Array>;
  populated: number;
} {
  const allEntities: EntityIr[] = [
    ...ir.cards,
    ...ir.summons,
    ...ir.statuses,
    ...ir.combatStatuses,
    ...ir.attachments,
  ];

  // Pass 1: 1-hop per-entity bus features (including all 182 `stagedHooks`!) + spawn graph
  const entProd = new Map<number, Float32Array>();
  const entCons = new Map<number, Float32Array>();
  const entSpawns = new Map<number, Set<number>>();

  for (const e of allEntities) {
    const p = new Float32Array(BUS_DIM);
    const c = new Float32Array(BUS_DIM);
    const sp = new Set<number>();
    addTagsToBus(e.tags, e.type, p, c);
    if (e.varConfigs) {
      const vk = Object.keys(e.varConfigs).join(" ").toLowerCase();
      if (vk.includes("shield")) p[19] = 1.0;
      if (vk.includes("usage")) c[31] = Math.max(c[31] ?? 0, 0.5);
    }
    for (const sk of e.skills ?? []) {
      analyzeSkill(sk, p, c, sp);
    }
    for (const sh of e.stagedHooks ?? []) {
      analyzeSkill({ id: e.id, triggerOn: "onAction", hook: sh }, p, c, sp);
    }
    entProd.set(e.id, p);
    entCons.set(e.id, c);
    entSpawns.set(e.id, sp);
  }

  // Pass 2: 2-hop closure over spawned entities (summons/statuses/created cards)
  const entProd2 = new Map<number, Float32Array>();
  const entCons2 = new Map<number, Float32Array>();
  for (const e of allEntities) {
    const p = new Float32Array(entProd.get(e.id)!);
    const c = new Float32Array(entCons.get(e.id)!);
    const visited = new Set<number>([e.id]);
    let frontier = Array.from(entSpawns.get(e.id) ?? []);
    for (let hop = 1; hop <= 2; hop++) {
      const decay = hop === 1 ? 0.7 : 0.4;
      const nextFrontier: number[] = [];
      for (const sid of frontier) {
        if (visited.has(sid)) continue;
        visited.add(sid);
        const sp = entProd.get(sid);
        const sc = entCons.get(sid);
        if (sp && sc) {
          for (let j = 0; j < BUS_DIM; j++) {
            p[j] = Math.max(p[j] ?? 0, (sp[j] ?? 0) * decay);
            c[j] = Math.max(c[j] ?? 0, (sc[j] ?? 0) * decay);
          }
        }
        for (const n2 of entSpawns.get(sid) ?? []) {
          if (!visited.has(n2)) nextFrontier.push(n2);
        }
      }
      frontier = nextFrontier;
    }
    entProd2.set(e.id, p);
    entCons2.set(e.id, c);
  }

  // Pack [VOCAB_SIZE, BUS_DIM] tables for prod and cons
  const prodTable = new Float32Array(VOCAB_SIZE * BUS_DIM);
  const consTable = new Float32Array(VOCAB_SIZE * BUS_DIM);
  let populated = 0;

  for (const ch of ir.characters) {
    const vid = vocabEntries[`c:${ch.id}`];
    if (vid === undefined || vid >= VOCAB_SIZE) continue;
    const p = new Float32Array(BUS_DIM);
    const c = new Float32Array(BUS_DIM);
    const sp = new Set<number>();
    addTagsToBus(ch.tags, "character", p, c);
    for (const sk of ch.skills ?? []) {
      analyzeSkill(sk, p, c, sp);
    }
    for (const sid of sp) {
      const ep = entProd2.get(sid);
      const ec = entCons2.get(sid);
      if (ep && ec) {
        for (let j = 0; j < BUS_DIM; j++) {
          p[j] = Math.max(p[j] ?? 0, (ep[j] ?? 0) * 0.7);
          c[j] = Math.max(c[j] ?? 0, (ec[j] ?? 0) * 0.7);
        }
      }
    }
    prodTable.set(p, vid * BUS_DIM);
    consTable.set(c, vid * BUS_DIM);
    populated++;
  }

  for (const e of allEntities) {
    const vid = vocabEntries[`e:${e.id}`];
    if (vid === undefined || vid >= VOCAB_SIZE) continue;
    prodTable.set(entProd2.get(e.id)!, vid * BUS_DIM);
    consTable.set(entCons2.get(e.id)!, vid * BUS_DIM);
    populated++;
  }

  const skillVocabKey = (rawId: number): string => {
    const mainId = Math.floor(rawId + 1e-9);
    const subId = Math.round((rawId - mainId) * 100);
    return `s:${mainId}.${subId}`;
  };

  const populateSkillRow = (sk: SkillIr): void => {
    const vid = vocabEntries[skillVocabKey(sk.id)];
    if (vid === undefined || vid >= VOCAB_SIZE) return;
    const p = new Float32Array(BUS_DIM);
    const c = new Float32Array(BUS_DIM);
    const sp = new Set<number>();
    analyzeSkill(sk, p, c, sp);
    for (const sid of sp) {
      const ep = entProd2.get(sid);
      const ec = entCons2.get(sid);
      if (ep && ec) {
        for (let j = 0; j < BUS_DIM; j++) {
          p[j] = Math.max(p[j] ?? 0, (ep[j] ?? 0) * 0.7);
          c[j] = Math.max(c[j] ?? 0, (ec[j] ?? 0) * 0.7);
        }
      }
    }
    prodTable.set(p, vid * BUS_DIM);
    consTable.set(c, vid * BUS_DIM);
    populated++;
  };

  const seenSkillVids = new Set<number>();
  const maybePopulateSkill = (sk: SkillIr | undefined): void => {
    if (!sk || typeof sk.id !== "number") return;
    const vid = vocabEntries[skillVocabKey(sk.id)];
    if (vid === undefined || seenSkillVids.has(vid)) return;
    seenSkillVids.add(vid);
    populateSkillRow(sk);
  };

  for (const ch of ir.characters) {
    for (const sk of ch.skills ?? []) maybePopulateSkill(sk);
  }
  for (const e of allEntities) {
    for (const sk of e.skills ?? []) maybePopulateSkill(sk);
  }
  for (const topSk of ir.skills) {
    maybePopulateSkill(topSk.skill);
  }
  return { prodTable, consTable, entProd2, entCons2, populated };
}

function main(): void {
  const __dirname = path.dirname(fileURLToPath(import.meta.url));
  const repoRoot = path.resolve(__dirname, "../../..");
  const irPath = process.argv[2] ?? "/tmp/gts_ir_analyze.json";
  const outBinPath = process.argv[3] ?? path.join(repoRoot, "runs/gts_bus_tables_v7.bin");

  if (!fs.existsSync(irPath)) {
    throw new Error(`Missing IR JSON at ${irPath}. Run: npm --prefix ts run export-ir -- --out ${irPath}`);
  }

  const ir = JSON.parse(fs.readFileSync(irPath, "utf-8")) as ExportedIr;
  const vocabPath = process.argv[5] ?? path.join(repoRoot, "vocab_registry.json");
  const vocab = JSON.parse(fs.readFileSync(vocabPath, "utf-8")) as VocabRegistryJson;
  const sharePath = path.join(repoRoot, "vendor/genius-invokation/packages/assets-manager/src/data/share_id.json");
  const shareIds = new Set<number>(
    fs.existsSync(sharePath)
      ? Object.values(JSON.parse(fs.readFileSync(sharePath, "utf-8")) as Record<string, number>).map(Number)
      : [],
  );

  const { prodTable, consTable, entProd2, entCons2, populated } = computeGtsBusTables(
    ir,
    vocab.entries,
  );

  // Load STATIC_SEM_V2 binary (prefer staged sibling next to sparse `gts_bus.bin` during `xtask sync`).
  const sparseBinDir = path.dirname(
    process.argv[4] ?? path.join(repoRoot, "crates/retaim-core/src/v2/generated/gts_bus.bin"),
  );
  const stagedSemPath = path.join(sparseBinDir, "static_sem.bin");
  const semPath = fs.existsSync(stagedSemPath)
    ? stagedSemPath
    : path.join(repoRoot, "crates/retaim-core/src/v2/generated/static_sem.bin");
  const semBin = fs.readFileSync(semPath);
  const semByVid = new Map<number, Float32Array>();
  const recBytes = 2 + 64 * 4;
  for (let off = 0; off + recBytes <= semBin.length; off += recBytes) {
    const vid = semBin.readUInt16LE(off);
    const row = new Float32Array(64);
    for (let d = 0; d < 64; d++) row[d] = semBin.readFloatLE(off + 2 + d * 4);
    semByVid.set(vid, row);
  }

  const obtainable = ir.cards.filter(
    (e) =>
      (shareIds.size > 0 ? shareIds.has(e.id) : e.obtainable !== false) &&
      vocab.entries[`e:${e.id}`] !== undefined,
  );

  const v2Sigs = new Set<string>();
  const v3Sigs = new Set<string>();
  const clusterVecs: Float32Array[] = [];
  for (const e of obtainable) {
    const vid = vocab.entries[`e:${e.id}`]!;
    const s2 = semByVid.get(vid) ?? new Float32Array(64);
    const p = entProd2.get(e.id)!;
    const c = entCons2.get(e.id)!;
    v2Sigs.add(Array.from(s2, (x) => Math.round(x * 100)).join(","));
    const combined = new Float32Array(64 + BUS_DIM * 2);
    combined.set(s2, 0);
    combined.set(p, 64);
    combined.set(c, 64 + BUS_DIM);
    v3Sigs.add(Array.from(combined, (x) => Math.round(x * 100)).join(","));
    clusterVecs.push(combined);
  }

  const v2Collision = 1.0 - v2Sigs.size / Math.max(1, obtainable.length);
  const v3Collision = 1.0 - v3Sigs.size / Math.max(1, obtainable.length);
  const cq = fitConstantQBuckets(clusterVecs, NUM_THREAT_BUCKETS);
  const deadBuckets = cq.counts.filter((x) => x === 0).length;

  // Write dense binary [prodTable (8192*32 f32), consTable (8192*32 f32)]
  fs.mkdirSync(path.dirname(outBinPath), { recursive: true });
  const outBuf = Buffer.alloc((prodTable.length + consTable.length) * 4);
  for (let i = 0; i < prodTable.length; i++) outBuf.writeFloatLE(prodTable[i]!, i * 4);
  const baseOff = prodTable.length * 4;
  for (let i = 0; i < consTable.length; i++) outBuf.writeFloatLE(consTable[i]!, baseOff + i * 4);
  fs.writeFileSync(outBinPath, outBuf);

  // Also write compact sparse SSOT binary `[u16 vocab_id, 32*f32 prod, 32*f32 cons]` for `retaim-core`
  const sparseBinPath =
    process.argv[4] ?? path.join(repoRoot, "crates/retaim-core/src/v2/generated/gts_bus.bin");
  const sparseRecBytes = 2 + BUS_DIM * 2 * 4;
  const nonZeroVids: number[] = [];
  for (let vid = 1; vid < VOCAB_SIZE; vid++) {
    let any = false;
    const off = vid * BUS_DIM;
    for (let j = 0; j < BUS_DIM; j++) {
      if ((prodTable[off + j] ?? 0) !== 0 || (consTable[off + j] ?? 0) !== 0) {
        any = true;
        break;
      }
    }
    if (any) nonZeroVids.push(vid);
  }
  const sparseBuf = Buffer.alloc(nonZeroVids.length * sparseRecBytes);
  for (let idx = 0; idx < nonZeroVids.length; idx++) {
    const vid = nonZeroVids[idx]!;
    const recOff = idx * sparseRecBytes;
    sparseBuf.writeUInt16LE(vid, recOff);
    const srcOff = vid * BUS_DIM;
    for (let j = 0; j < BUS_DIM; j++) {
      sparseBuf.writeFloatLE(prodTable[srcOff + j]!, recOff + 2 + j * 4);
      sparseBuf.writeFloatLE(consTable[srcOff + j]!, recOff + 2 + (BUS_DIM + j) * 4);
    }
  }
  fs.mkdirSync(path.dirname(sparseBinPath), { recursive: true });
  fs.writeFileSync(sparseBinPath, sparseBuf);

  // Also emit clean version-isolated `gts_bus_v9.bin` and `gts_bus_v10.bin` siblings
  // (legacy `gts_bus.bin` stays untouched for v7; `gts_bus_v9.bin` stays frozen for v9_final).
  const writeSparseBus = (
    outPath: string,
    prodTable: Float32Array,
    consTable: Float32Array,
  ): Buffer => {
    const nonZero: number[] = [];
    for (let vid = 1; vid < VOCAB_SIZE; vid++) {
      let any = false;
      const off = vid * BUS_DIM;
      for (let j = 0; j < BUS_DIM; j++) {
        if ((prodTable[off + j] ?? 0) !== 0 || (consTable[off + j] ?? 0) !== 0) {
          any = true;
          break;
        }
      }
      if (any) nonZero.push(vid);
    }
    const buf = Buffer.alloc(nonZero.length * sparseRecBytes);
    for (let idx = 0; idx < nonZero.length; idx++) {
      const vid = nonZero[idx]!;
      const recOff = idx * sparseRecBytes;
      buf.writeUInt16LE(vid, recOff);
      const srcOff = vid * BUS_DIM;
      for (let j = 0; j < BUS_DIM; j++) {
        buf.writeFloatLE(prodTable[srcOff + j]!, recOff + 2 + j * 4);
        buf.writeFloatLE(consTable[srcOff + j]!, recOff + 2 + (BUS_DIM + j) * 4);
      }
    }
    fs.writeFileSync(outPath, buf);
    return buf;
  };

  const cleanV9 = computeCleanGtsBusV9Tables(ir, vocab.entries);
  const v9Stats = summarizeBusChannels(cleanV9.prodTable, cleanV9.consTable);
  const sparseV9Path = path.join(path.dirname(sparseBinPath), "gts_bus_v9.bin");
  const sparseV9Buf = writeSparseBus(sparseV9Path, cleanV9.prodTable, cleanV9.consTable);

  const cleanV10 = computeCleanGtsBusV10Tables(ir, vocab.entries);
  const v10Stats = summarizeBusChannels(cleanV10.prodTable, cleanV10.consTable);
  const sparseV10Path = path.join(path.dirname(sparseBinPath), "gts_bus_v10.bin");
  const sparseV10Buf = writeSparseBus(sparseV10Path, cleanV10.prodTable, cleanV10.consTable);

  if (process.argv.includes("--emit-v12")) {
    const cleanV12 = computeCleanGtsBusV12Tables(ir, vocab.entries);
    const v12Stats = summarizeBusChannels(cleanV12.prodTable, cleanV12.consTable);
    const sparseV12Path = path.join(path.dirname(sparseBinPath), "gts_bus_v12.bin");
    const sparseV12Buf = writeSparseBus(sparseV12Path, cleanV12.prodTable, cleanV12.consTable);
    console.log(
      `[analyze_semantics_v12] -> ${sparseV12Path} (${v12Stats.nonZeroRows} rows, ${(sparseV12Buf.length / 1024).toFixed(1)} KiB) live_e2e=${v12Stats.liveE2e}/32 dead_prod=[${v12Stats.deadProd.join(",")}] dead_cons=[${v12Stats.deadCons.join(",")}] prod7=${v12Stats.prod7Pct.toFixed(1)}% cons18=${v12Stats.cons18Pct.toFixed(1)}%`,
    );
  }

  console.log(
    `[analyze_semantics] populated=${populated} vocab rows -> ${outBinPath} (${(outBuf.length / 1024).toFixed(1)} KiB) + sparse ${sparseBinPath} (${nonZeroVids.length} non-zero rows, ${(sparseBuf.length / 1024).toFixed(1)} KiB)`,
  );
  console.log(
    `[analyze_semantics_v9] -> ${sparseV9Path} (${v9Stats.nonZeroRows} rows, ${(sparseV9Buf.length / 1024).toFixed(1)} KiB) live_e2e=${v9Stats.liveE2e}/32 dead_prod=[${v9Stats.deadProd.join(",")}] dead_cons=[${v9Stats.deadCons.join(",")}] prod7=${v9Stats.prod7Pct.toFixed(1)}% cons18=${v9Stats.cons18Pct.toFixed(1)}%`,
  );
  console.log(
    `[analyze_semantics_v10] -> ${sparseV10Path} (${v10Stats.nonZeroRows} rows, ${(sparseV10Buf.length / 1024).toFixed(1)} KiB) live_e2e=${v10Stats.liveE2e}/32 dead_prod=[${v10Stats.deadProd.join(",")}] dead_cons=[${v10Stats.deadCons.join(",")}] prod7=${v10Stats.prod7Pct.toFixed(1)}% cons18=${v10Stats.cons18Pct.toFixed(1)}%`,
  );
  console.log(
    `[analyze_semantics] obtainable_cards=${obtainable.length} | STATIC_SEM_V2 collision=${(v2Collision * 100).toFixed(1)}% (${v2Sigs.size} unique) -> V3 collision=${(v3Collision * 100).toFixed(1)}% (${v3Sigs.size} unique)`,
  );
  console.log(
    `[analyze_semantics] Constant-Q 32 buckets: dead=${deadBuckets}/32, entropy=${cq.entropy.toFixed(3)}/5.000 bits, min=${Math.min(...cq.counts)}, max=${Math.max(...cq.counts)}`,
  );
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href
) {
  main();
}
