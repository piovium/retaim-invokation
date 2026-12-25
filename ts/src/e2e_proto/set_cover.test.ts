// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { Game as GameClass, GameData } from "@gi-tcg/core";
import { buildSetCoverDecks } from "./set_cover.ts";

test("buildSetCoverDecks covers 100% obtainable chars/cards legally and initializes in @gi-tcg/core", async (t) => {
  const here = path.dirname(fileURLToPath(import.meta.url));
  const giRepo = path.resolve(here, "../../../vendor/genius-invokation");
  const corePath = path.join(giRepo, "packages/core/dist/index.js");
  const dataPath = path.join(giRepo, "packages/data/dist/index.js");
  if (!fs.existsSync(corePath) || !fs.existsSync(dataPath)) {
    t.skip(`built @gi-tcg/core or @gi-tcg/data missing in ${giRepo}`);
    return;
  }

  const coreMod = (await import(pathToFileURL(corePath).href)) as { Game: typeof GameClass };
  const dataMod = (await import(pathToFileURL(dataPath).href)) as { default: () => GameData };
  const data = dataMod.default();

  const res = buildSetCoverDecks(giRepo, data);
  assert.equal(res.coveredChars, res.totalChars);
  assert.equal(res.coveredCards, res.totalCards);
  assert.ok(res.totalChars >= 149, `expected >= 149 chars, got ${res.totalChars}`);
  assert.ok(res.totalCards >= 493, `expected >= 493 cards, got ${res.totalCards}`);
  assert.ok(res.decks.length <= 75, `expected <= 75 decks, got ${res.decks.length}`);

  // Confirm determinism
  const res2 = buildSetCoverDecks(giRepo, data);
  assert.deepEqual(res.decks, res2.decks);

  // Confirm every deck initializes cleanly in real @gi-tcg/core Game.createInitialState
  for (let i = 0; i < res.decks.length; i++) {
    const d0 = res.decks[i]!;
    const d1 = res.decks[(i + 1) % res.decks.length]!;
    const state = coreMod.Game.createInitialState({
      decks: [
        { characters: d0.characters, cards: d0.cards },
        { characters: d1.characters, cards: d1.cards },
      ],
      data,
      randomSeed: 90000 + i,
      hostWho: 0,
    });
    assert.ok(state);
  }
});
