// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Native Node v26 TypeScript helper: extract the opponent's initial 3+30 deck
// from an official genius-invokation gameLog JSON (works even on instant
// forfeits!) and encode it into a clean 68-character share code.

import console from "node:console";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
const SHARE_ID_PATH = path.join(
  REPO_ROOT,
  "vendor/genius-invokation/packages/assets-manager/src/data/share_id.json",
);
const CHS_NAMES_PATH = path.join(
  REPO_ROOT,
  "vendor/genius-invokation/packages/assets-manager/src/data/CHS/names.json",
);

const B64_ALPHABET =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

// Exact list from crates/retaim-core/src/share_code.rs
const BLOCK_WORDS: readonly string[] = [
  "1s", "2c8", "2g1c", "4jg", "4jk", "5l3", "64", "6four", "6iv", "6si", "89", "8jiu", "92f",
  "99bb", "a55", "anal", "anus", "ass", "ash0le", "b00b", "b1tch", "b17ch", "ba9", "bb1", "bbw",
  "bdsm", "beaner", "bi7ch", "bimbos", "bitch", "boob", "boner", "c0cks", "c0n", "c4", "cag",
  "ccp", "chink", "clit", "cnm", "cnn", "cock", "coons", "cum", "cunt", "cuum", "cv0", "darkie",
  "dick", "dildo", "dilld0", "dommes", "dpp", "dvda", "ecchi", "erotic", "f4k", "fag1t",
  "fagg1t", "faggot", "fck", "fdp", "fecal", "felch", "feltch", "femdom", "flg", "fm2", "fuck",
  "gay", "gcd", "gdm", "ggc", "girlon", "goatcx", "goatse", "gokkun", "grope", "guro", "gwg",
  "hentai", "hitler", "hjt", "honkey", "hooker", "incest", "j8", "jba", "ji8", "jiba", "jiz",
  "juggs", "jzm", "k7", "kike", "kinky", "kmt", "kock", "liu4", "liusi", "lolita", "lsp", "m0m",
  "m2f", "mh0", "milf", "mof0", "nambla", "negro", "nignog", "nigga", "nigger", "nipple",
  "njink", "nmd", "ntd", "ntr", "nympho", "orgasm", "orgy", "p0rn", "p2np", "p3t", "paki",
  "panty", "pcp", "penis", "phuq", "pig", "poof", "poon", "porn", "pqp", "prr", "pthc", "pu55i",
  "pu55y", "pubes", "puki", "punany", "pussy", "queaf", "queef", "queer", "quim", "rape",
  "raping", "rapist", "rbq", "rectum", "rimjob", "s2x", "s3x", "sadism", "scat", "semen", "sex",
  "sh7t", "shit", "shota", "six4", "skeet", "slut", "slvt", "smut", "sodomy", "spic", "spooge",
  "spunk", "suck", "t3k", "t41", "t43", "t4e", "t4i", "tits", "tiedup", "titty", "tmd", "tosser",
  "tranny", "tushy", "twat", "twink", "vagina", "vi4", "viiv", "vpn", "vulva", "waf", "wank",
  "whore", "wh0re", "wtf", "x3r", "xdd", "xjp", "yaoi", "yiffy",
];

export interface ExtractedDeck {
  opp_who: number;
  opp_name: string;
  characters: number[];
  cards: number[];
  share_code: string;
  label: string;
  outcome: "WIN" | "LOSS" | "DRAW" | "UNKNOWN";
  final_round: number;
  rpc_count: number;
  opp_conceded: boolean;
  opp_alive_count: number;
  opp_total_hp: number;
  is_instant_forfeit: boolean;
}

interface ShareMaps {
  shareToOfficial: Map<number, number>;
  officialToShare: Map<number, number>;
}

interface LogPlayerMeta {
  who?: number;
  id?: number;
  name?: string;
}

interface GameLogJson {
  store: unknown[];
  log: Array<{ s: unknown }>;
  m?: { players?: LogPlayerMeta[] };
}

function containsBlockWord(code: string): boolean {
  const stripped = code.replace(/[+/]/g, "").toLowerCase();
  return BLOCK_WORDS.some((w) => stripped.includes(w));
}

function loadShareMaps(): ShareMaps {
  const raw = JSON.parse(fs.readFileSync(SHARE_ID_PATH, "utf8")) as Record<string, number>;
  const shareToOfficial = new Map<number, number>();
  const officialToShare = new Map<number, number>();
  for (const [sidStr, oid] of Object.entries(raw)) {
    const sid = Number(sidStr);
    shareToOfficial.set(sid, Number(oid));
    officialToShare.set(Number(oid), sid);
  }
  return { shareToOfficial, officialToShare };
}

function loadChsNames(): Record<string, string> {
  try {
    return JSON.parse(fs.readFileSync(CHS_NAMES_PATH, "utf8")) as Record<string, string>;
  } catch {
    return {};
  }
}

function b64Decode51(src: string): Uint8Array {
  const s = src.trim();
  if (s.length !== 68) {
    throw new Error(`Invalid share code length: ${s.length}`);
  }
  const out = new Uint8Array(51);
  for (let i = 0; i < 17; i++) {
    const c0 = B64_ALPHABET.indexOf(s[i * 4] ?? "");
    const c1 = B64_ALPHABET.indexOf(s[i * 4 + 1] ?? "");
    const c2 = B64_ALPHABET.indexOf(s[i * 4 + 2] ?? "");
    const c3 = B64_ALPHABET.indexOf(s[i * 4 + 3] ?? "");
    if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0) {
      throw new Error(`Invalid base64 char at chunk ${i}`);
    }
    const n = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
    out[i * 3] = (n >>> 16) & 0xff;
    out[i * 3 + 1] = (n >>> 8) & 0xff;
    out[i * 3 + 2] = n & 0xff;
  }
  return out;
}

function b64Encode51(raw: Uint8Array): string {
  let out = "";
  for (let i = 0; i < 17; i++) {
    const b0 = raw[i * 3] ?? 0;
    const b1 = raw[i * 3 + 1] ?? 0;
    const b2 = raw[i * 3 + 2] ?? 0;
    const n = (b0 << 16) | (b1 << 8) | b2;
    out += B64_ALPHABET[(n >>> 18) & 0x3f] ?? "";
    out += B64_ALPHABET[(n >>> 12) & 0x3f] ?? "";
    out += B64_ALPHABET[(n >>> 6) & 0x3f] ?? "";
    out += B64_ALPHABET[n & 0x3f] ?? "";
  }
  return out;
}

export function decodeRawShareIds(code: string): number[] {
  const buf = b64Decode51(code);
  const last = buf[50] ?? 0;
  const reordered = new Uint8Array(51);
  for (let i = 0; i < 25; i++) {
    reordered[i] = ((buf[2 * i] ?? 0) - last) & 0xff;
    reordered[25 + i] = ((buf[2 * i + 1] ?? 0) - last) & 0xff;
  }
  const ids = new Uint16Array(33);
  for (let i = 0; i < 17; i++) {
    const r0 = reordered[i * 3] ?? 0;
    const r1 = reordered[i * 3 + 1] ?? 0;
    const r2 = reordered[i * 3 + 2] ?? 0;
    ids[i * 2] = (r0 << 4) | (r1 >>> 4);
    if (i * 2 + 1 < 33) {
      ids[i * 2 + 1] = ((r1 & 0x0f) << 8) | r2;
    }
  }
  return Array.from(ids);
}

export function encodeRawShareIds(ids: readonly number[], salt: number): string {
  const padded = new Uint16Array(34);
  for (let i = 0; i < 33; i++) padded[i] = ids[i] ?? 0;
  const reordered = new Uint8Array(51);
  for (let i = 0; i < 17; i++) {
    const a = padded[i * 2] ?? 0;
    const b = padded[i * 2 + 1] ?? 0;
    reordered[i * 3] = (a >>> 4) & 0xff;
    reordered[i * 3 + 1] = (((a & 0x0f) << 4) | (b >>> 8)) & 0xff;
    reordered[i * 3 + 2] = b & 0xff;
  }
  const buf = new Uint8Array(51);
  for (let i = 0; i < 25; i++) {
    buf[2 * i] = ((reordered[i] ?? 0) + salt) & 0xff;
    buf[2 * i + 1] = ((reordered[25 + i] ?? 0) + salt) & 0xff;
  }
  buf[50] = salt & 0xff;
  return b64Encode51(buf);
}

export function encodeShareCode(
  characters: readonly number[],
  cards: readonly number[],
  officialToShare: Map<number, number>,
): string {
  if (characters.length !== 3 || cards.length !== 30) {
    throw new Error(`Expected 3 chars and 30 cards, got ${characters.length}+${cards.length}`);
  }
  const rawIds: number[] = [];
  for (const oid of [...characters, ...cards]) {
    const sid = officialToShare.get(Number(oid));
    if (sid === undefined) {
      throw new Error(`Official ID ${oid} missing from share_id.json`);
    }
    rawIds.push(sid);
  }
  for (let salt = 0; salt < 255; salt++) {
    const code = encodeRawShareIds(rawIds, salt);
    if (!containsBlockWord(code)) return code;
  }
  throw new Error("No clean share code salt found in 0..255");
}

export function derefLogValue(
  store: readonly unknown[],
  cache: Map<number, unknown>,
  v: unknown,
  depth = 0,
): unknown {
  if (depth > 64) return null;
  if (v === null || typeof v !== "object") return v;
  if (Array.isArray(v)) {
    return v.map((x) => derefLogValue(store, cache, x, depth + 1));
  }
  const rec = v as Record<string, unknown>;
  if ("$" in rec && typeof rec.$ === "number") {
    const idx = rec.$;
    if (!cache.has(idx)) {
      cache.set(idx, null);
      cache.set(idx, derefLogValue(store, cache, store[idx], depth + 1));
    }
    return cache.get(idx);
  }
  if (rec.__type === "map" && Array.isArray(rec.entries)) {
    return (rec.entries as Array<[unknown, unknown]>).map(([k, val]) => [
      derefLogValue(store, cache, k, depth + 1),
      derefLogValue(store, cache, val, depth + 1),
    ]);
  }
  if (rec.__type === "set" && Array.isArray(rec.values)) {
    return rec.values.map((x) => derefLogValue(store, cache, x, depth + 1));
  }
  const out: Record<string, unknown> = {};
  for (const [k, val] of Object.entries(rec)) {
    out[k] = derefLogValue(store, cache, val, depth + 1);
  }
  return out;
}

function getDefId(obj: unknown): number | null {
  if (!obj || typeof obj !== "object") return null;
  const rec = obj as Record<string, unknown>;
  if (rec.definition && typeof rec.definition === "object") {
    const def = rec.definition as Record<string, unknown>;
    if (typeof def.id === "number") return def.id;
  }
  if (typeof rec.definitionId === "number") return rec.definitionId;
  if (typeof rec.id === "number") return rec.id;
  return null;
}

function charDisplayLabel(characters: readonly number[], chsNames: Record<string, string>): string {
  const shortNames = characters.map((id) => {
    const raw = chsNames[String(id)] || String(id);
    return raw.length > 5 ? raw.slice(0, 5) : raw;
  });
  return shortNames.join("/");
}

interface ThinkMatchEnd {
  outcome?: unknown;
  final_round?: unknown;
  rpc_count?: unknown;
  winner?: unknown;
}

interface LastLogState {
  phase?: unknown;
  winner?: unknown;
  roundNumber?: unknown;
  players?: Array<{
    characters?: Array<{
      variables?: {
        alive?: unknown;
        health?: unknown;
      };
    }>;
  }>;
}

export function extractOpponentDeckFromGameLog(
  gameLogPath: string,
  thinkPath: string | null = null,
  botPrefix = "Retaim",
): ExtractedDeck {
  const logJson = JSON.parse(fs.readFileSync(gameLogPath, "utf8")) as GameLogJson;
  if (!Array.isArray(logJson.log) || logJson.log.length === 0 || !Array.isArray(logJson.store)) {
    throw new Error("Invalid gameLog JSON: missing log/store");
  }

  const firstEntry = logJson.log[0];
  const lastEntry = logJson.log[logJson.log.length - 1];
  if (!firstEntry || !lastEntry) {
    throw new Error("Invalid gameLog JSON: empty log entries");
  }

  let myWho: number | null = null;
  let matchEnd: ThinkMatchEnd | null = null;
  if (thinkPath && fs.existsSync(thinkPath)) {
    const lines = fs.readFileSync(thinkPath, "utf8").split(/\r?\n/).filter(Boolean);
    for (const line of lines) {
      try {
        const obj = JSON.parse(line) as { type?: unknown; my_who?: unknown } & ThinkMatchEnd;
        if (myWho === null && typeof obj.my_who === "number") {
          myWho = obj.my_who;
        }
        if (obj.type === "match_end") {
          matchEnd = obj;
        }
      } catch {
        // ignore malformed line
      }
    }
  }

  const playersMeta = Array.isArray(logJson?.m?.players) ? logJson.m.players : [];
  if (myWho === null) {
    const me = playersMeta.find(
      (p) =>
        p &&
        typeof p.name === "string" &&
        (p.name.includes(botPrefix) || p.name.startsWith("🤖") || /^#\d+.*v\d+/.test(p.name)),
    );
    if (me && typeof me.who === "number") {
      myWho = me.who;
    }
  }
  if (myWho !== 0 && myWho !== 1) {
    throw new Error(`Could not determine bot seat (myWho=${myWho})`);
  }
  const oppWho = 1 - myWho;
  const oppMeta = playersMeta.find((p) => p && p.who === oppWho);
  const oppName = oppMeta?.name ?? `player${oppWho}`;

  const cache = new Map<number, unknown>();
  const state0 = derefLogValue(logJson.store, cache, firstEntry.s) as {
    players?: Array<{
      characters?: unknown[];
      initialPile?: unknown[];
      pile?: unknown[];
      hands?: unknown[];
    }>;
  };
  const opp = state0?.players?.[oppWho];
  if (!opp) {
    throw new Error(`Missing state.players[${oppWho}] in log[0]`);
  }

  const characters = (opp.characters ?? [])
    .map(getDefId)
    .filter((x): x is number => x !== null);
  let cards: number[] = [];
  if (Array.isArray(opp.initialPile) && opp.initialPile.length === 30) {
    cards = opp.initialPile.map(getDefId).filter((x): x is number => x !== null);
  }
  if (cards.length !== 30) {
    const combined = [...(opp.pile ?? []), ...(opp.hands ?? [])]
      .map(getDefId)
      .filter((x): x is number => x !== null);
    if (combined.length === 30) {
      cards = combined;
    }
  }
  if (characters.length !== 3 || cards.length !== 30) {
    throw new Error(`Invalid extracted deck size: chars=${characters.length}, cards=${cards.length}`);
  }

  const lastState = derefLogValue(logJson.store, cache, lastEntry.s) as LastLogState;
  const lastPhase = typeof lastState?.phase === "string" ? lastState.phase : null;
  const lastWinner =
    typeof lastState?.winner === "number"
      ? lastState.winner
      : typeof matchEnd?.winner === "number"
        ? matchEnd.winner
        : null;
  const lastRound = typeof lastState?.roundNumber === "number" ? lastState.roundNumber : null;

  const oppLastChars = lastState?.players?.[oppWho]?.characters ?? [];
  let oppAliveCount = 0;
  let oppTotalHp = 0;
  for (const ch of oppLastChars) {
    const aliveVar = ch?.variables?.alive;
    const hpVar = ch?.variables?.health;
    const isAlive = aliveVar === 1 && typeof hpVar === "number" && hpVar > 0;
    if (isAlive) {
      oppAliveCount += 1;
      oppTotalHp += hpVar;
    }
  }

  let outcome: "WIN" | "LOSS" | "DRAW" | "UNKNOWN" = "UNKNOWN";
  if (
    matchEnd?.outcome === "WIN" ||
    matchEnd?.outcome === "LOSS" ||
    matchEnd?.outcome === "DRAW"
  ) {
    outcome = matchEnd.outcome;
  } else if (lastWinner === myWho) {
    outcome = "WIN";
  } else if (lastWinner === oppWho) {
    outcome = "LOSS";
  }

  const finalRound =
    typeof matchEnd?.final_round === "number"
      ? matchEnd.final_round
      : lastRound !== null
        ? lastRound
        : 0;
  const rpcCount = typeof matchEnd?.rpc_count === "number" ? matchEnd.rpc_count : 0;
  const oppConceded =
    outcome === "WIN" && ((lastPhase === "gameEnd" && lastWinner === myWho) || oppAliveCount > 0);
  const isInstantForfeit =
    outcome === "WIN" &&
    oppConceded &&
    (finalRound === 0 ||
      (finalRound === 1 && rpcCount <= 8 && oppAliveCount === 3 && oppTotalHp >= 24));

  const { officialToShare } = loadShareMaps();
  const shareCode = encodeShareCode(characters, cards, officialToShare);
  const chsNames = loadChsNames();
  return {
    opp_who: oppWho,
    opp_name: oppName,
    characters,
    cards,
    share_code: shareCode,
    label: charDisplayLabel(characters, chsNames),
    outcome,
    final_round: finalRound,
    rpc_count: rpcCount,
    opp_conceded: oppConceded,
    opp_alive_count: oppAliveCount,
    opp_total_hp: oppTotalHp,
    is_instant_forfeit: isInstantForfeit,
  };
}

function runSelfTest(): void {
  const { shareToOfficial, officialToShare } = loadShareMaps();
  const chsNames = loadChsNames();
  const testCodes = [
    "J0Hiim0YHaHhuuEbJ6LyA38gCTJxBLkgDEKgBsogDWKQONkkIXLSR0UmJKJQavQkD0AA",
    "JECR9GwPJmHAA30QCzHxBvQQH2FBivcYH6JyBR0gJFIwHuEhDuISOEUkJHJSR0YlD+AA",
    "HVJST3YkJvLCe3gnJ7CB1n8NF2LwfZgPCUGBA5MQGTEwDLQQC8FAEL0RCwHR1DUdE0AA",
  ];
  for (const code of testCodes) {
    const ids = decodeRawShareIds(code);
    const oids = ids.map((sid) => {
      const oid = shareToOfficial.get(sid);
      if (oid === undefined) throw new Error(`Unknown share_id ${sid} in ${code}`);
      return oid;
    });
    const chars = oids.slice(0, 3);
    const cards = oids.slice(3, 33);
    const reencoded = encodeShareCode(chars, cards, officialToShare);
    const reIds = decodeRawShareIds(reencoded);
    if (JSON.stringify(ids) !== JSON.stringify(reIds)) {
      throw new Error(`Roundtrip mismatch for ${code} -> ${reencoded}`);
    }
    if (containsBlockWord(reencoded)) {
      throw new Error(`Blocked word in reencoded code: ${reencoded}`);
    }
    console.log("OK", charDisplayLabel(chars, chsNames), reencoded);
  }

  // Synthetic SerializedLog dereference test (simulating instant forfeit with only log[0])
  const firstCode = testCodes[0]!;
  const sampleIds = decodeRawShareIds(firstCode).map((sid) => {
    const oid = shareToOfficial.get(sid);
    if (oid === undefined) throw new Error(`Unknown share_id ${sid}`);
    return oid;
  });
  const store: unknown[] = [
    { $$: "characters", id: sampleIds[0] },
    { $$: "characters", id: sampleIds[1] },
    { $$: "characters", id: sampleIds[2] },
    { definition: { $: 0 }, variables: { alive: 1, health: 10 } },
    { definition: { $: 1 }, variables: { alive: 1, health: 10 } },
    { definition: { $: 2 }, variables: { alive: 1, health: 10 } },
    [{ $: 3 }, { $: 4 }, { $: 5 }],
  ];
  const cardRefs: Array<{ $: number }> = [];
  for (let i = 0; i < 30; i++) {
    const defIdx = store.length;
    store.push({ $$: "entities", id: sampleIds[3 + i] });
    const entIdx = store.length;
    store.push({ definition: { $: defIdx } });
    cardRefs.push({ $: entIdx });
  }
  const initPileIdx = store.length;
  store.push(cardRefs);
  const fakePath = path.join(os.tmpdir(), "extract_opp_deck_selftest.json");
  fs.writeFileSync(
    fakePath,
    JSON.stringify({
      v: "7.3.0",
      store,
      log: [
        {
          s: {
            phase: "gameEnd",
            roundNumber: 0,
            winner: 0,
            players: [
              { characters: [], initialPile: [] },
              { characters: { $: 6 }, initialPile: { $: initPileIdx } },
            ],
          },
          e: [],
          r: true,
        },
      ],
      m: {
        roomId: 9999,
        players: [
          { who: 0, id: 1, name: "🤖🔥2 菲法哥 · Retaim v5-u4700 菲林斯/法尔伽/哥伦比娅" },
          { who: 1, id: 2, name: "TestPlayer" },
        ],
      },
    }),
  );
  try {
    const extracted = extractOpponentDeckFromGameLog(fakePath);
    if (
      extracted.opp_who !== 1 ||
      extracted.opp_name !== "TestPlayer" ||
      extracted.cards.length !== 30 ||
      extracted.outcome !== "WIN" ||
      !extracted.is_instant_forfeit ||
      extracted.opp_alive_count !== 3 ||
      extracted.opp_total_hp !== 30
    ) {
      throw new Error(`Synthetic fixture failed: ${JSON.stringify(extracted)}`);
    }
    const gotIds = decodeRawShareIds(extracted.share_code).map((sid) => shareToOfficial.get(sid));
    if (JSON.stringify(gotIds) !== JSON.stringify(sampleIds)) {
      throw new Error("Synthetic fixture deck IDs mismatch");
    }
    console.log("SYNTHETIC_LOG_OK", extracted.label, extracted.share_code);
  } finally {
    if (fs.existsSync(fakePath)) {
      fs.unlinkSync(fakePath);
    }
  }
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const args = process.argv.slice(2);
  if (args[0] === "--self-test") {
    runSelfTest();
  } else if (args.length >= 1 && args[0]) {
    const res = extractOpponentDeckFromGameLog(args[0], args[1] || null);
    console.log(JSON.stringify(res));
  } else {
    console.error("Usage: node ts/src/koth/extract_opp_deck.ts [--self-test | <game_log.json> [think.jsonl]]");
    process.exit(1);
  }
}
