// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Statistical, RNG, TOML deck-pool, and share-code helpers for `dual_arena.ts`,
// matching `crates/retaim-ai/src/arena.rs` and `crates/retaim-core/src/deck_pool.rs`.

import fs from "node:fs";
import path from "node:path";

export const WILSON_Z_95 = 1.959963984540054;
export const ELO_PROB_EPS = 1e-4;
export const ECE_BINS = 10;

export type GameOutcome = "win_a" | "loss_a" | "draw";

export function outcomeScoreA(o: GameOutcome): number {
  if (o === "win_a") return 1.0;
  if (o === "draw") return 0.5;
  return 0.0;
}

export interface PairStats {
  a_2_0: number;
  split_1_1: number;
  a_0_2: number;
  mcnemar_n10: number;
  mcnemar_n01: number;
}

export function createPairStats(): PairStats {
  return { a_2_0: 0, split_1_1: 0, a_0_2: 0, mcnemar_n10: 0, mcnemar_n01: 0 };
}

export function recordPairOutcome(
  stats: PairStats,
  seat0Outcome: GameOutcome,
  seat1Outcome: GameOutcome,
): void {
  if (seat0Outcome === "win_a" && seat1Outcome === "win_a") {
    stats.a_2_0 += 1;
  } else if (seat0Outcome === "loss_a" && seat1Outcome === "loss_a") {
    stats.a_0_2 += 1;
  } else {
    stats.split_1_1 += 1;
  }
  const pairScore = outcomeScoreA(seat0Outcome) + outcomeScoreA(seat1Outcome);
  if (pairScore > 1.0) {
    stats.mcnemar_n10 += 1;
  } else if (pairScore < 1.0) {
    stats.mcnemar_n01 += 1;
  }
}

export interface CalibrationReport {
  count: number;
  brier: number | null;
  ece_10bin: number | null;
}

export class CalibrationAccum {
  private count = 0;
  private brierSum = 0;
  private readonly binCount = new Float64Array(ECE_BINS);
  private readonly binPredSum = new Float64Array(ECE_BINS);
  private readonly binObsSum = new Float64Array(ECE_BINS);

  record(pWin: number, outcome: number): void {
    if (!Number.isFinite(pWin) || !Number.isFinite(outcome)) return;
    const p = Math.min(1.0, Math.max(0.0, pWin));
    const y = Math.min(1.0, Math.max(0.0, outcome));
    const diff = p - y;
    this.count += 1;
    this.brierSum += diff * diff;
    const bin = Math.min(ECE_BINS - 1, Math.floor(p * ECE_BINS));
    this.binCount[bin] = (this.binCount[bin] ?? 0) + 1;
    this.binPredSum[bin] = (this.binPredSum[bin] ?? 0) + p;
    this.binObsSum[bin] = (this.binObsSum[bin] ?? 0) + y;
  }

  flushGame(preds: readonly number[], outcome: number): void {
    for (const p of preds) this.record(p, outcome);
  }

  report(): CalibrationReport {
    if (this.count === 0) {
      return { count: 0, brier: null, ece_10bin: null };
    }
    const nf = this.count;
    const brier = this.brierSum / nf;
    let ece = 0;
    for (let b = 0; b < ECE_BINS; b++) {
      const bc = this.binCount[b] ?? 0;
      if (bc > 0) {
        const avgP = (this.binPredSum[b] ?? 0) / bc;
        const avgY = (this.binObsSum[b] ?? 0) / bc;
        ece += (bc / nf) * Math.abs(avgP - avgY);
      }
    }
    return { count: this.count, brier, ece_10bin: ece };
  }
}

export function wilsonCi95(scoreSum: number, n: number): [number, number] {
  if (n <= 0) return [0.0, 1.0];
  const p = Math.min(1.0, Math.max(0.0, scoreSum / n));
  const z2 = WILSON_Z_95 * WILSON_Z_95;
  const denom = 1.0 + z2 / n;
  const center = (p + z2 / (2.0 * n)) / denom;
  const half =
    (WILSON_Z_95 / denom) *
    Math.sqrt(Math.max(0.0, (p * (1.0 - p)) / n + z2 / (4.0 * n * n)));
  return [
    Math.min(1.0, Math.max(0.0, center - half)),
    Math.min(1.0, Math.max(0.0, center + half)),
  ];
}

export function pairedScoreCi95(pairMeans: readonly number[]): [number, number] {
  const m = pairMeans.length;
  if (m < 2) return [0.0, 1.0];
  let sum = 0;
  for (const d of pairMeans) sum += d;
  const mean = sum / m;
  let sq = 0;
  for (const d of pairMeans) {
    const diff = d - mean;
    sq += diff * diff;
  }
  const variance = sq / (m - 1);
  if (variance === 0.0) {
    return wilsonCi95(2.0 * sum, 2 * m);
  }
  const se = Math.sqrt(variance / m);
  const half = WILSON_Z_95 * se;
  return [
    Math.min(1.0, Math.max(0.0, mean - half)),
    Math.min(1.0, Math.max(0.0, mean + half)),
  ];
}

export function eloDeltaFromScore(p: number): number {
  const pc = Math.min(1.0 - ELO_PROB_EPS, Math.max(ELO_PROB_EPS, p));
  return 400.0 * Math.log10(pc / (1.0 - pc));
}

const LN_GAMMA_COEFFS: readonly number[] = [
  0.9999999999998099,
  676.5203681218851,
  -1259.1392167224028,
  771.3234287776531,
  -176.6150291621406,
  12.507343278686905,
  -0.13857109526572012,
  9.984369578019572e-6,
  1.5056327351493116e-7,
];

function lnGamma(z: number): number {
  if (z < 0.5) {
    return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * z)) - lnGamma(1.0 - z);
  }
  const z1 = z - 1.0;
  let x = LN_GAMMA_COEFFS[0]!;
  for (let i = 1; i < LN_GAMMA_COEFFS.length; i++) {
    x += LN_GAMMA_COEFFS[i]! / (z1 + i);
  }
  const t = z1 + 7.5;
  return 0.5 * Math.log(2.0 * Math.PI) + (z1 + 0.5) * Math.log(t) - t + Math.log(x);
}

export function mcnemarExactTwoSidedP(n10: number, n01: number): number {
  const n = n10 + n01;
  if (n <= 0) return 1.0;
  const k = Math.min(n10, n01);
  const lnNFact = lnGamma(n + 1);
  const lnHalfPowN = n * Math.LN2;
  const lnPmf = (i: number): number =>
    lnNFact - lnGamma(i + 1) - lnGamma(n - i + 1) - lnHalfPowN;
  const maxLn = lnPmf(k);
  let scaledSum = 0;
  for (let i = 0; i <= k; i++) {
    scaledSum += Math.exp(lnPmf(i) - maxLn);
  }
  return Math.min(1.0, 2.0 * Math.exp(maxLn + Math.log(scaledSum)));
}

const U64_MASK = (1n << 64n) - 1n;

export function splitmix64Step(state: { s: bigint }): bigint {
  state.s = (state.s + 0x9e3779b97f4a7c15n) & U64_MASK;
  let z = state.s;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & U64_MASK;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & U64_MASK;
  return (z ^ (z >> 31n)) & U64_MASK;
}

export function mixBotSeed(pairGameSeed: number, who: 0 | 1): number {
  const st = { s: (BigInt(pairGameSeed >>> 0) ^ (BigInt(who) << 32n)) & U64_MASK };
  const v = Number(splitmix64Step(st) & 0xffffffffn) >>> 0;
  return v === 0 ? 1 : v;
}

export class MinStdRng {
  private state: bigint;

  constructor(seed: number) {
    const m = 2147483647n;
    const clamped = BigInt(Math.abs(Math.trunc(seed))) % (m - 1n);
    this.state = clamped + 1n;
  }

  next(): number {
    this.state = (this.state * 48271n) % 2147483647n;
    return Number(this.state);
  }

  nextFloat(): number {
    return (this.next() - 1) / 2147483646.0;
  }

  nextInt(bound: number): number {
    if (bound <= 1) return 0;
    return (this.next() - 1) % bound;
  }
}

/** Deterministic Fisher-Yates shuffle returning a new array (never mutates input). */
export function shuffleDeterministic(items: readonly number[], seed: number): number[] {
  const out = items.slice();
  const rng = new MinStdRng(seed);
  for (let i = out.length - 1; i > 0; i--) {
    const j = rng.nextInt(i + 1);
    const tmp = out[i]!;
    out[i] = out[j]!;
    out[j] = tmp;
  }
  return out;
}

export interface DecodedDeck {
  name: string;
  share_code: string;
  weight: number;
  tags: string[];
  characters: number[];
  /** Canonical sorted official card IDs (used for both `reset` and order-invariant shuffling). */
  sortedCards: number[];
  /** Original card order parsed from share code (retained for inspection only). */
  cards: number[];
}

export interface DeckPoolData {
  source: string;
  decks: DecodedDeck[];
  cumWeights: number[];
  totalWeight: number;
}

export function loadShareIdMap(giRepo: string): Map<number, number> {
  const sharePath = path.join(giRepo, "packages/assets-manager/src/data/share_id.json");
  if (!fs.existsSync(sharePath)) {
    throw new Error(`Missing share_id.json at ${sharePath}`);
  }
  const raw = JSON.parse(fs.readFileSync(sharePath, "utf8")) as Record<string, unknown>;
  const map = new Map<number, number>();
  for (const [k, v] of Object.entries(raw)) {
    const sid = Number(k);
    if (Number.isInteger(sid) && typeof v === "number" && Number.isInteger(v)) {
      map.set(sid, v);
    }
  }
  return map;
}

export function decodeShareCodeStrict(
  codeRaw: string,
  shareToOfficial: ReadonlyMap<number, number>,
): { characters: number[]; cards: number[] } {
  const code = codeRaw.trim();
  if (!/^[A-Za-z0-9+/]{68}$/.test(code)) {
    throw new Error(`Invalid share code format/length (expected 68 standard base64 chars): ${code}`);
  }
  const bytes = Array.from(Buffer.from(code, "base64"));
  if (bytes.length !== 51) {
    throw new Error(`Invalid decoded share code byte length ${bytes.length} (expected 51)`);
  }
  const last = bytes.pop()!;
  const reordered: number[] = [];
  for (let i = 0; i < 25; i++) reordered.push((bytes[2 * i]! - last) & 0xff);
  for (let i = 0; i < 25; i++) reordered.push((bytes[2 * i + 1]! - last) & 0xff);
  reordered.push(0);
  const raw: number[] = [];
  for (let i = 0; i < 17; i++) {
    raw.push((reordered[i * 3]! << 4) + (reordered[i * 3 + 1]! >> 4));
    raw.push(((reordered[i * 3 + 1]! & 0xf) << 8) + reordered[i * 3 + 2]!);
  }
  raw.pop();
  if (raw.length !== 33) {
    throw new Error(`Invalid raw share code ID count ${raw.length} (expected 33)`);
  }
  const official: number[] = [];
  for (const sid of raw) {
    const oid = shareToOfficial.get(sid);
    if (oid === undefined) {
      throw new Error(`Unknown share_id ${sid} in share code ${code}`);
    }
    official.push(oid);
  }
  const characters = official.slice(0, 3);
  const cards = official.slice(3, 33);
  if (characters.length !== 3 || cards.length !== 30) {
    throw new Error(`Malformed deck counts chars=${characters.length} cards=${cards.length}`);
  }
  return { characters, cards };
}

function stripTomlComment(line: string): string {
  let inQuote = false;
  let escaped = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i]!;
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inQuote && ch === "\\") {
      escaped = true;
      continue;
    }
    if (ch === '"') {
      inQuote = !inQuote;
      continue;
    }
    if (!inQuote && ch === "#") {
      return line.slice(0, i).trim();
    }
  }
  return line.trim();
}

function parseQuotedString(raw: string, ctx: string): string {
  const trimmed = raw.trim();
  if (!trimmed.startsWith('"') || !trimmed.endsWith('"')) {
    throw new Error(`Expected quoted TOML string for ${ctx}, got: ${raw}`);
  }
  return JSON.parse(trimmed) as string;
}

export function parseTagsArray(raw: string, ctx: string): string[] {
  const trimmed = raw.trim();
  if (!trimmed.startsWith("[") || !trimmed.endsWith("]")) {
    throw new Error(`Expected TOML string array for ${ctx}, got: ${raw}`);
  }
  // Strip a single trailing comma outside quotes (valid in TOML, rejected by JSON.parse).
  let inQuote = false;
  let escaped = false;
  let lastNonWsOutside = -1;
  for (let i = 1; i < trimmed.length - 1; i++) {
    const ch = trimmed[i]!;
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inQuote && ch === "\\") {
      escaped = true;
      continue;
    }
    if (ch === '"') {
      if (inQuote) {
        lastNonWsOutside = i;
      }
      inQuote = !inQuote;
      continue;
    }
    if (!inQuote && !/\s/.test(ch)) {
      lastNonWsOutside = i;
    }
  }
  const normalized =
    lastNonWsOutside >= 0 && trimmed[lastNonWsOutside] === ","
      ? trimmed.slice(0, lastNonWsOutside) + trimmed.slice(lastNonWsOutside + 1)
      : trimmed;
  let parsed: unknown;
  try {
    parsed = JSON.parse(normalized);
  } catch (err) {
    throw new Error(`Invalid TOML string array for ${ctx}: ${String(err)}`);
  }
  if (!Array.isArray(parsed) || !parsed.every((v): v is string => typeof v === "string")) {
    throw new Error(`Expected TOML string array for ${ctx}, got: ${raw}`);
  }
  return parsed;
}

export interface CoreIdRegistry {
  characters: ReadonlyMap<number, unknown>;
  entities: ReadonlyMap<number, unknown>;
}

export function loadTomlDeckPool(
  filePath: string,
  shareToOfficial: ReadonlyMap<number, number>,
  data?: CoreIdRegistry,
): DeckPoolData {
  if (!fs.existsSync(filePath)) {
    throw new Error(`Deck TOML not found: ${filePath}`);
  }
  const text = fs.readFileSync(filePath, "utf8");
  const rawEntries: Array<{
    name?: string;
    share_code?: string;
    weight?: number;
    tags?: string[];
  }> = [];
  let cur: { name?: string; share_code?: string; weight?: number; tags?: string[] } | null = null;

  const lines = text.split(/\r?\n/);
  for (let li = 0; li < lines.length; li++) {
    const line = stripTomlComment(lines[li]!);
    if (!line) continue;
    if (line === "[[deck]]") {
      if (cur) rawEntries.push(cur);
      cur = {};
      continue;
    }
    if (line.startsWith("[")) {
      throw new Error(`Unsupported TOML section in ${filePath}:${li + 1}: ${line}`);
    }
    if (!cur) continue;
    const eqIdx = line.indexOf("=");
    if (eqIdx < 0) {
      throw new Error(`Malformed TOML assignment in ${filePath}:${li + 1}: ${line}`);
    }
    const key = line.slice(0, eqIdx).trim();
    const val = line.slice(eqIdx + 1).trim();
    const ctx = `${filePath}:${li + 1}`;
    if (key === "name") {
      cur.name = parseQuotedString(val, ctx);
    } else if (key === "share_code") {
      cur.share_code = parseQuotedString(val, ctx);
    } else if (key === "weight") {
      const w = Number(val);
      if (!Number.isFinite(w) || w <= 0) {
        throw new Error(`Invalid deck weight in ${ctx}: ${val}`);
      }
      cur.weight = w;
    } else if (key === "tags") {
      cur.tags = parseTagsArray(val, ctx);
    }
  }
  if (cur) rawEntries.push(cur);
  if (rawEntries.length === 0) {
    throw new Error(`Deck pool ${filePath} contains zero [[deck]] entries`);
  }

  const decks: DecodedDeck[] = [];
  const cumWeights: number[] = [];
  let totalWeight = 0;
  for (const e of rawEntries) {
    if (!e.share_code) {
      throw new Error(`Deck entry '${e.name ?? "<unnamed>"}' missing share_code in ${filePath}`);
    }
    const { characters, cards } = decodeShareCodeStrict(e.share_code, shareToOfficial);
    if (data) {
      for (const cid of characters) {
        if (!data.characters.has(cid)) {
          throw new Error(
            `Unknown character id ${cid} in deck '${e.name ?? "<unnamed>"}' (${filePath})`,
          );
        }
      }
      for (const cid of cards) {
        if (!data.entities.has(cid)) {
          throw new Error(
            `Unknown card id ${cid} in deck '${e.name ?? "<unnamed>"}' (${filePath})`,
          );
        }
      }
    }
    const weight = e.weight ?? 1.0;
    totalWeight += weight;
    cumWeights.push(totalWeight);
    decks.push({
      name: e.name ?? e.share_code.slice(0, 12),
      share_code: e.share_code.trim(),
      weight,
      tags: e.tags ?? [],
      characters,
      cards,
      sortedCards: cards.slice().sort((a, b) => a - b),
    });
  }
  return { source: filePath, decks, cumWeights, totalWeight };
}

export function sampleDeckWeighted(pool: DeckPoolData, rng: MinStdRng): DecodedDeck {
  const target = rng.nextFloat() * pool.totalWeight;
  let lo = 0;
  let hi = pool.cumWeights.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if ((pool.cumWeights[mid] ?? 0) <= target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return pool.decks[lo]!;
}

export interface PairScheduleItem {
  pairIdx: number;
  deck0: DecodedDeck;
  deck1: DecodedDeck;
  pairGameSeed: number;
  hostWho: 0 | 1;
  asymmetric: boolean;
}

export function buildPairSchedule(
  poolA: DeckPoolData,
  poolB: DeckPoolData,
  numPairs: number,
  seed: number,
  matchupMode: "cross" | "mirror",
  alternateHostWho: boolean,
  asymmetric: boolean,
): PairScheduleItem[] {
  const sm = { s: BigInt(seed) & U64_MASK };
  const deckRngSeed = Number(splitmix64Step(sm) % 2147483646n) + 1;
  const deckRng = new MinStdRng(deckRngSeed);
  const items: PairScheduleItem[] = [];
  for (let k = 0; k < numPairs; k++) {
    const pairGameSeed = Number(splitmix64Step(sm) % 2147483646n) + 1;
    const deck0 = sampleDeckWeighted(poolA, deckRng);
    const deck1 =
      matchupMode === "mirror" && !asymmetric ? deck0 : sampleDeckWeighted(poolB, deckRng);
    const hostWho: 0 | 1 = alternateHostWho ? ((k & 1) as 0 | 1) : 0;
    items.push({ pairIdx: k, deck0, deck1, pairGameSeed, hostWho, asymmetric });
  }
  return items;
}
