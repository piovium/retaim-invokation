// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Deterministic 100%-coverage set-cover deck generator for Layer 4.5 / Wave B5 parity audits.
// Reads authoritative `share_id.json`, `EN/characters.json`, and `EN/entities.json` from
// `vendor/genius-invokation/packages/assets-manager/src/data`, intersected with `@gi-tcg/data`,
// and enforces upstream `packages/server/src/utils.ts` legality strictly on every deck.

import fs from "node:fs";
import path from "node:path";
import type { GameData } from "@gi-tcg/core";

export interface SetCoverDeck {
  readonly name: string;
  readonly characters: number[];
  readonly cards: number[];
}

export interface SetCoverResult {
  readonly decks: SetCoverDeck[];
  readonly coveredChars: number;
  readonly totalChars: number;
  readonly coveredCards: number;
  readonly totalCards: number;
}

interface RawCharMeta {
  readonly id: number;
  readonly tags: string[];
}

interface RawEntityMeta {
  readonly id: number;
  readonly tags: string[];
  readonly relatedCharacterId: number | null;
  readonly relatedCharacterTags: string[];
}

const SINGLETON_REQUIRED_TAGS = new Set(["GCG_TAG_LEGEND", "GCG_TAG_CARD_BLESSING"]);

function isSingletonCard(meta: RawEntityMeta): boolean {
  return meta.tags.some((t) => SINGLETON_REQUIRED_TAGS.has(t));
}

function isLegendCard(meta: RawEntityMeta): boolean {
  return meta.tags.includes("GCG_TAG_LEGEND");
}

function satisfiesTagMultiset(charTags: string[], required: string[]): boolean {
  if (required.length === 0) return true;
  const pool = charTags.slice();
  for (const tag of required) {
    const idx = pool.indexOf(tag);
    if (idx === -1) return false;
    pool.splice(idx, 1);
  }
  return true;
}

function countTagMatches(charTags: string[], required: string[]): number {
  const pool = charTags.slice();
  let matched = 0;
  for (const tag of required) {
    const idx = pool.indexOf(tag);
    if (idx !== -1) {
      pool.splice(idx, 1);
      matched += 1;
    }
  }
  return matched;
}

function buildCharTagPool(trio: readonly number[], charMap: Map<number, RawCharMeta>): string[] {
  const out: string[] = [];
  for (const cid of trio) {
    const ch = charMap.get(cid);
    if (ch) out.push(...ch.tags);
  }
  return out;
}

/** Assert upstream `packages/server/src/utils.ts` legality strictly on a generated deck. */
export function verifyLegalDeck(
  deck: SetCoverDeck,
  charMap: Map<number, RawCharMeta>,
  entMap: Map<number, RawEntityMeta>,
): void {
  if (deck.characters.length !== 3 || new Set(deck.characters).size !== 3) {
    throw new Error(`Deck ${deck.name}: must have 3 unique characters, got ${deck.characters}`);
  }
  if (deck.cards.length !== 30) {
    throw new Error(`Deck ${deck.name}: must have 30 cards, got ${deck.cards.length}`);
  }
  const charTags = buildCharTagPool(deck.characters, charMap);
  const counts = new Map<number, number>();
  let legendCount = 0;
  for (const cid of deck.cards) {
    const meta = entMap.get(cid);
    if (!meta) {
      throw new Error(`Deck ${deck.name}: card ${cid} not obtainable`);
    }
    const maxCnt = isSingletonCard(meta) ? 1 : 2;
    const next = (counts.get(cid) ?? 0) + 1;
    if (next > maxCnt) {
      throw new Error(`Deck ${deck.name}: card ${cid} exceeds max count ${maxCnt}`);
    }
    counts.set(cid, next);
    if (next === 1) {
      if (isLegendCard(meta)) {
        legendCount += 1;
        if (legendCount > 1) {
          throw new Error(`Deck ${deck.name}: contains >1 legend card`);
        }
      }
      if (meta.relatedCharacterId !== null && !deck.characters.includes(meta.relatedCharacterId)) {
        throw new Error(
          `Deck ${deck.name}: card ${cid} requires char ${meta.relatedCharacterId}`,
        );
      }
      if (!satisfiesTagMultiset(charTags, meta.relatedCharacterTags)) {
        throw new Error(
          `Deck ${deck.name}: card ${cid} fails relatedCharacterTags [${meta.relatedCharacterTags.join(",")}]`,
        );
      }
    }
  }
}

export function buildSetCoverDecks(giRepo: string, data: GameData): SetCoverResult {
  const dataDir = path.join(giRepo, "packages/assets-manager/src/data");
  const shareRaw = JSON.parse(fs.readFileSync(path.join(dataDir, "share_id.json"), "utf8")) as Record<
    string,
    number
  >;
  const shareIds = new Set<number>(Object.values(shareRaw));
  const charsRaw = JSON.parse(
    fs.readFileSync(path.join(dataDir, "EN/characters.json"), "utf8"),
  ) as Record<string, RawCharMeta>;
  const entsRaw = JSON.parse(
    fs.readFileSync(path.join(dataDir, "EN/entities.json"), "utf8"),
  ) as Record<string, RawEntityMeta>;

  const charMap = new Map<number, RawCharMeta>();
  for (const ch of Object.values(charsRaw)) {
    if (shareIds.has(ch.id) && data.characters.has(ch.id)) {
      charMap.set(ch.id, { id: ch.id, tags: ch.tags.slice() });
    }
  }
  const entMap = new Map<number, RawEntityMeta>();
  for (const ent of Object.values(entsRaw)) {
    if (shareIds.has(ent.id) && data.entities.has(ent.id)) {
      entMap.set(ent.id, {
        id: ent.id,
        tags: ent.tags.slice(),
        relatedCharacterId: ent.relatedCharacterId ?? null,
        relatedCharacterTags: (ent.relatedCharacterTags ?? []).slice(),
      });
    }
  }

  const allCharIds = [...charMap.keys()].sort((a, b) => a - b);
  const allCardIds = [...entMap.keys()].sort((a, b) => a - b);
  const uncoveredChars = new Set<number>(allCharIds);
  const uncoveredCards = new Set<number>(allCardIds);
  const trios: number[][] = [];

  const pickTrioForTags = (reqTags: string[]): number[] => {
    const chosen: number[] = [];
    const remainingReq = reqTags.slice();
    while (chosen.length < 3) {
      let bestId = -1;
      let bestGain = -1;
      let bestUncov = -1;
      for (const cid of allCharIds) {
        if (chosen.includes(cid)) continue;
        const ch = charMap.get(cid)!;
        const gain = countTagMatches(ch.tags, remainingReq);
        const uncov = uncoveredChars.has(cid) ? 1 : 0;
        if (
          gain > bestGain ||
          (gain === bestGain && uncov > bestUncov) ||
          (gain === bestGain && uncov === bestUncov && cid < bestId)
        ) {
          bestId = cid;
          bestGain = gain;
          bestUncov = uncov;
        }
      }
      if (bestId === -1) {
        throw new Error(`Unable to form legal trio for tags [${reqTags.join(",")}]`);
      }
      chosen.push(bestId);
      const chTags = charMap.get(bestId)!.tags;
      for (const t of chTags) {
        const idx = remainingReq.indexOf(t);
        if (idx !== -1) remainingReq.splice(idx, 1);
      }
    }
    if (remainingReq.length > 0) {
      throw new Error(`Cannot satisfy relatedCharacterTags [${reqTags.join(",")}]`);
    }
    return chosen;
  };

  // Step 1: cover every `relatedCharacterTags` group (resonance / nation / camp cards).
  const tagGroups = new Map<string, string[]>();
  for (const id of allCardIds) {
    const meta = entMap.get(id)!;
    if (meta.relatedCharacterTags.length === 0) continue;
    const sorted = meta.relatedCharacterTags.slice().sort();
    tagGroups.set(sorted.join(","), sorted);
  }
  for (const key of [...tagGroups.keys()].sort()) {
    const reqTags = tagGroups.get(key)!;
    // Reuse an existing trio if one already satisfies this tag group.
    if (
      trios.some((trio) =>
        satisfiesTagMultiset(buildCharTagPool(trio, charMap), reqTags),
      )
    ) {
      continue;
    }
    const trio = pickTrioForTags(reqTags);
    trios.push(trio);
    for (const cid of trio) uncoveredChars.delete(cid);
  }

  // Step 2: cover all remaining uncovered characters in trios of 3.
  const remChars = allCharIds.filter((cid) => uncoveredChars.has(cid));
  for (let i = 0; i < remChars.length; i += 3) {
    const trio = remChars.slice(i, i + 3);
    for (const pad of allCharIds) {
      if (trio.length >= 3) break;
      if (!trio.includes(pad)) trio.push(pad);
    }
    trios.push(trio);
    for (const cid of trio) uncoveredChars.delete(cid);
  }

  const talentCardsByChar = new Map<number, number[]>();
  const tagCards: RawEntityMeta[] = [];
  const legendCards: RawEntityMeta[] = [];
  const generalCards: RawEntityMeta[] = [];
  for (const id of allCardIds) {
    const meta = entMap.get(id)!;
    if (meta.relatedCharacterId !== null) {
      const list = talentCardsByChar.get(meta.relatedCharacterId) ?? [];
      list.push(id);
      talentCardsByChar.set(meta.relatedCharacterId, list);
    } else if (meta.relatedCharacterTags.length > 0) {
      tagCards.push(meta);
    } else if (isLegendCard(meta)) {
      legendCards.push(meta);
    } else {
      generalCards.push(meta);
    }
  }

  const buildDeckFromTrio = (trio: number[], idx: number): SetCoverDeck => {
    const cards: number[] = [];
    const counts = new Map<number, number>();
    let hasLegend = false;
    const charTags = buildCharTagPool(trio, charMap);

    const tryAdd = (cid: number): boolean => {
      if (cards.length >= 30) return false;
      const meta = entMap.get(cid);
      if (!meta) return false;
      const maxCnt = isSingletonCard(meta) ? 1 : 2;
      const cur = counts.get(cid) ?? 0;
      if (cur >= maxCnt) return false;
      if (cur === 0 && isLegendCard(meta) && hasLegend) return false;
      if (meta.relatedCharacterId !== null && !trio.includes(meta.relatedCharacterId)) return false;
      if (!satisfiesTagMultiset(charTags, meta.relatedCharacterTags)) return false;
      cards.push(cid);
      counts.set(cid, cur + 1);
      if (isLegendCard(meta)) hasLegend = true;
      uncoveredCards.delete(cid);
      return true;
    };

    // 1. Uncovered character-specific talent cards
    for (const chId of trio) {
      for (const tid of talentCardsByChar.get(chId) ?? []) {
        if (uncoveredCards.has(tid)) tryAdd(tid);
      }
    }
    // 2. Uncovered relatedCharacterTags cards legal for this trio
    for (const meta of tagCards) {
      if (uncoveredCards.has(meta.id)) tryAdd(meta.id);
    }
    // 3. Up to 1 uncovered legend card
    for (const meta of legendCards) {
      if (uncoveredCards.has(meta.id)) {
        if (tryAdd(meta.id)) break;
      }
    }
    // 4. Fill remaining slots with uncovered general cards (1 copy each to maximize coverage)
    for (const meta of generalCards) {
      if (cards.length >= 30) break;
      if (uncoveredCards.has(meta.id)) tryAdd(meta.id);
    }
    // 5. Pad remaining slots deterministically with legal general cards (respecting max copy limit)
    for (const meta of generalCards) {
      while (cards.length < 30 && tryAdd(meta.id)) {
        // fill up to 2 copies
      }
      if (cards.length >= 30) break;
    }

    const deck: SetCoverDeck = {
      name: `setcover_${String(idx).padStart(2, "0")}_${trio.join("_")}`,
      characters: trio.slice(),
      cards,
    };
    verifyLegalDeck(deck, charMap, entMap);
    return deck;
  };

  const decks: SetCoverDeck[] = [];
  for (const trio of trios) {
    decks.push(buildDeckFromTrio(trio, decks.length));
  }

  // Step 3: cover any remaining uncovered cards (e.g. extra legends or crowded talents)
  let guard = 0;
  while (uncoveredCards.size > 0 && guard < 100) {
    guard += 1;
    const nextId = [...uncoveredCards].sort((a, b) => a - b)[0]!;
    const meta = entMap.get(nextId)!;
    let trio: number[];
    if (meta.relatedCharacterId !== null) {
      trio = [meta.relatedCharacterId];
      for (const pad of allCharIds) {
        if (trio.length >= 3) break;
        if (!trio.includes(pad)) trio.push(pad);
      }
    } else if (meta.relatedCharacterTags.length > 0) {
      trio = pickTrioForTags(meta.relatedCharacterTags);
    } else {
      trio = allCharIds.slice(0, 3);
    }
    const before = uncoveredCards.size;
    decks.push(buildDeckFromTrio(trio, decks.length));
    if (uncoveredCards.size === before) {
      throw new Error(`Set-cover made no progress covering card ${nextId}`);
    }
  }

  const coveredCharsSet = new Set<number>();
  const coveredCardsSet = new Set<number>();
  for (const d of decks) {
    for (const c of d.characters) coveredCharsSet.add(c);
    for (const c of d.cards) coveredCardsSet.add(c);
  }
  if (coveredCharsSet.size !== allCharIds.length || coveredCardsSet.size !== allCardIds.length) {
    throw new Error(
      `Set-cover incomplete: chars=${coveredCharsSet.size}/${allCharIds.length}, cards=${coveredCardsSet.size}/${allCardIds.length}`,
    );
  }
  return {
    decks,
    coveredChars: coveredCharsSet.size,
    totalChars: allCharIds.length,
    coveredCards: coveredCardsSet.size,
    totalCards: allCardIds.length,
  };
}
