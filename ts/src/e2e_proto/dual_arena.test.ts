// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";

import { StdioArenaBot, loadCoreRuntime, runDualGame } from "./dual_arena.ts";
import {
  CalibrationAccum,
  buildPairSchedule,
  createPairStats,
  decodeShareCodeStrict,
  eloDeltaFromScore,
  loadShareIdMap,
  loadTomlDeckPool,
  mcnemarExactTwoSidedP,
  pairedScoreCi95,
  parseTagsArray,
  recordPairOutcome,
  shuffleDeterministic,
  wilsonCi95,
} from "./dual_arena_stats.ts";

const REPO_ROOT = path.resolve(import.meta.dirname, "../../..");
const GI_REPO = process.env.GI_REPO || path.join(REPO_ROOT, "vendor/genius-invokation");

test("dual_arena_stats matches arena.rs textbook and edge values", () => {
  const [lo, hi] = wilsonCi95(50.0, 100);
  assert.ok(Math.abs(lo - 0.4038) < 1e-3);
  assert.ok(Math.abs(hi - 0.5962) < 1e-3);
  const [lo0, hi0] = wilsonCi95(0.0, 20);
  assert.ok(Math.abs(lo0) < 1e-12);
  assert.ok(Math.abs(hi0 - 0.1611) < 1e-3);
  const [lo1, hi1] = wilsonCi95(20.0, 20);
  assert.ok(Math.abs(lo1 - 0.8389) < 1e-3);
  assert.ok(Math.abs(hi1 - 1.0) < 1e-12);
  assert.deepEqual(wilsonCi95(0, 0), [0.0, 1.0]);

  assert.ok(Math.abs(eloDeltaFromScore(0.5)) < 1e-9);
  const e75 = 400.0 * Math.log10(3.0);
  assert.ok(Math.abs(eloDeltaFromScore(0.75) - e75) < 1e-6);
  assert.ok(Math.abs(eloDeltaFromScore(0.25) + e75) < 1e-6);
  assert.ok(Math.abs(eloDeltaFromScore(1.0) + eloDeltaFromScore(0.0)) < 1e-9);

  assert.equal(mcnemarExactTwoSidedP(0, 0), 1.0);
  assert.ok(Math.abs(mcnemarExactTwoSidedP(10, 0) - 2.0 / 1024.0) < 1e-12);
  assert.ok(Math.abs(mcnemarExactTwoSidedP(0, 10) - 2.0 / 1024.0) < 1e-12);
  assert.ok(Math.abs(mcnemarExactTwoSidedP(5, 1) - 14.0 / 64.0) < 1e-12);
  assert.ok(Math.abs(mcnemarExactTwoSidedP(5, 5) - 1.0) < 1e-12);
  const pLarge = mcnemarExactTwoSidedP(600, 500);
  assert.ok(Number.isFinite(pLarge) && pLarge > 0 && pLarge < 0.005);

  const cal = new CalibrationAccum();
  assert.deepEqual(cal.report(), { count: 0, brier: null, ece_10bin: null });
  cal.record(0.8, 1.0);
  cal.record(0.8, 0.0);
  const rep = cal.report();
  assert.equal(rep.count, 2);
  assert.ok(Math.abs((rep.brier ?? 0) - 0.34) < 1e-6);
  assert.ok(Math.abs((rep.ece_10bin ?? 0) - 0.3) < 1e-6);

  const ps = createPairStats();
  recordPairOutcome(ps, "win_a", "win_a");
  recordPairOutcome(ps, "win_a", "loss_a");
  recordPairOutcome(ps, "loss_a", "win_a");
  recordPairOutcome(ps, "loss_a", "loss_a");
  recordPairOutcome(ps, "draw", "draw");
  recordPairOutcome(ps, "win_a", "draw");
  recordPairOutcome(ps, "draw", "loss_a");
  assert.equal(ps.a_2_0, 1);
  assert.equal(ps.a_0_2, 1);
  assert.equal(ps.split_1_1, 5);
  assert.equal(ps.mcnemar_n10, 2);
  assert.equal(ps.mcnemar_n01, 2);

  const pairMeans = [
    ...Array<number>(68).fill(0.5),
    ...Array<number>(16).fill(1.0),
    ...Array<number>(16).fill(0.0),
  ];
  const [plo, phi] = pairedScoreCi95(pairMeans);
  const [wlo, whi] = wilsonCi95(100.0, 200);
  assert.ok(phi - plo < whi - wlo);
});

test("TOML deck pool loader parses meta.toml (weighted) and live_meta.toml fail-closed", () => {
  const shareMap = loadShareIdMap(GI_REPO);
  const meta = loadTomlDeckPool(path.join(REPO_ROOT, "decks/meta.toml"), shareMap);
  assert.equal(meta.decks.length, 20);
  assert.ok(meta.decks.some((d) => d.weight > 1.0));
  for (const d of meta.decks) {
    assert.equal(d.characters.length, 3);
    assert.equal(d.cards.length, 30);
    assert.equal(d.sortedCards.length, 30);
    for (let i = 1; i < d.sortedCards.length; i++) {
      assert.ok(d.sortedCards[i - 1]! <= d.sortedCards[i]!);
    }
  }
  const liveMeta = loadTomlDeckPool(path.join(REPO_ROOT, "decks/live_meta.toml"), shareMap);
  assert.equal(liveMeta.decks.length, 175);

  assert.throws(() => decodeShareCodeStrict("too-short", shareMap));
  // P1-5: reject URL-safe base64 alphabet (- and _) even when length is 68.
  const urlSafe68 = `${meta.decks[0]!.share_code.slice(0, 66)}-_`;
  assert.throws(() => decodeShareCodeStrict(urlSafe68, shareMap));
  // P1-4: trailing commas and commas inside quoted tags parse cleanly.
  assert.deepEqual(parseTagsArray('["a, b", "c",]', "test"), ["a, b", "c"]);
  assert.deepEqual(parseTagsArray("[]", "test"), []);
  // P1-5: fail closed when decoded ID is absent from core registry data.
  assert.throws(() =>
    loadTomlDeckPool(path.join(REPO_ROOT, "decks/meta.toml"), shareMap, {
      characters: new Map(),
      entities: new Map(),
    }),
  );

  const s1 = buildPairSchedule(meta, meta, 6, 42, "cross", false, false);
  const s2 = buildPairSchedule(meta, meta, 6, 42, "cross", false, false);
  assert.deepEqual(
    s1.map((x) => [x.deck0.name, x.deck1.name, x.pairGameSeed, x.hostWho]),
    s2.map((x) => [x.deck0.name, x.deck1.name, x.pairGameSeed, x.hostWho]),
  );

  const shuffled = shuffleDeterministic(meta.decks[0]!.cards, 12345);
  assert.equal(shuffled.length, 30);
  assert.deepEqual(shuffled.slice().sort((a, b) => a - b), meta.decks[0]!.sortedCards);
});

test("runDualGame enforces unshuffled reset, parallel zero-leak wave, and GiTcgIoError attribution", async () => {
  const typingsUrl = pathToFileURL(
    path.join(GI_REPO, "packages/typings/dist/index.js"),
  ).href;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "retaim-dual-arena-test-"));
  const logFile = path.join(tmpDir, "events.jsonl");
  const mockBotPath = path.join(tmpDir, "mock_bot.mjs");
  const mockBotCode = `
import fs from "node:fs";
import readline from "node:readline";
const typings = await import(${JSON.stringify(typingsUrl)});
const { Notification, RpcRequest, RpcResponse, base64Decode, base64Encode } = typings;
const mode = process.argv[2] || "ok";
const logPath = process.argv[3];
let who = 0;
let lastState = null;
let rpcIdx = 0;
let sawSwitchHandsDone = false;
const log = (obj) => fs.appendFileSync(logPath, JSON.stringify({ mode, who, ...obj }) + "\\n");
const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  const t = line.trim();
  if (!t) continue;
  const msg = JSON.parse(t);
  if (msg.op === "reset") {
    who = msg.who;
    rpcIdx = 0;
    sawSwitchHandsDone = false;
    lastState = null;
    log({ ev: "reset", cards: msg.deck.cards, seed: msg.seed });
    process.stdout.write(JSON.stringify({ ok: true, meta: { arch: "mock-" + mode } }) + "\\n");
  } else if (msg.op === "notify") {
    const n = Notification.decode(base64Decode(msg.payload_b64));
    if (n.state) lastState = n.state;
    if (n.mutations?.some((m) => m.mutation?.$case === "switchHandsDone")) sawSwitchHandsDone = true;
  } else if (msg.op === "rpc") {
    rpcIdx++;
    const req = RpcRequest.decode(base64Decode(msg.payload_b64));
    const rc = req.request?.$case;
    const rv = req.request?.value;
    let respCase = rc;
    let respVal;
    if (rc === "switchHands") {
      log({ ev: "switchHands", sawSwitchHandsDone, handDefIds: lastState?.players?.[who]?.handCard?.map((c) => c.definitionId) ?? [] });
      if (mode === "crash_seat1" && who === 1) {
        process.exit(42);
      }
      if (mode === "slow0" && who === 0) {
        await new Promise((r) => setTimeout(r, 80));
      }
      respVal = { removedHandIds: [] };
    } else if (rc === "chooseActive") {
      if (mode === "bad_active") {
        respVal = { activeCharacterId: 999999 };
      } else {
        respVal = { activeCharacterId: rv.candidateIds[0] };
      }
    } else if (rc === "rerollDice") {
      respVal = { diceToReroll: [] };
    } else if (rc === "action") {
      const idx = rv.action.findIndex((a) => a.action?.$case === "declareEnd");
      respVal = { chosenActionIndex: idx >= 0 ? idx : 0, usedDice: [] };
    } else if (rc === "selectCard") {
      respVal = { selectedDefinitionId: rv.candidateDefinitionIds[0] ?? 0 };
    } else if (rc === "selectOption") {
      respVal = { selectedIndex: 0 };
    }
    const response_b64 = base64Encode(
      RpcResponse.encode({ response: { $case: respCase, value: respVal } }).finish(),
    );
    process.stdout.write(JSON.stringify({ response_b64, mode: "policy", p_win: 0.5, elapsed_ms: 1 }) + "\\n");
  } else if (msg.op === "quit") {
    break;
  }
}
`;
  fs.writeFileSync(mockBotPath, mockBotCode);

  const rt = await loadCoreRuntime(GI_REPO);
  const shareMap = loadShareIdMap(GI_REPO);
  const meta = loadTomlDeckPool(path.join(REPO_ROOT, "decks/meta.toml"), shareMap);
  const d0 = meta.decks[0]!;
  const d1 = meta.decks[1]!;

  try {
    // 1. P0-1 unshuffled reset + paired mirror opening hands + zero switchHandsDone cross-leak
    const mkBot = (side: "A" | "B", mode: string) =>
      new StdioArenaBot({
        label: `${side}-${mode}`,
        side,
        cmd: [process.execPath, mockBotPath, mode, logFile],
        cwd: REPO_ROOT,
        startupTimeoutMs: 10_000,
        rpcTimeoutMs: 10_000,
        rayonNumThreads: null,
        liveMetaOverlay: null,
        lowPriority: false,
      });

    const botA = mkBot("A", "slow0");
    const botB = mkBot("B", "fast");
    try {
      const g1 = await runDualGame(rt, botA, botB, d0, d1, 7777, 0, 0);
      assert.equal(g1.fault, null);
      assert.equal(g1.ioErrorsA, 0);
      assert.equal(g1.ioErrorsB, 0);

      const g2 = await runDualGame(rt, botA, botB, d0, d1, 7777, 0, 1);
      assert.equal(g2.fault, null);

      const events = fs
        .readFileSync(logFile, "utf8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l) as Record<string, unknown>);
      const resets = events.filter((e) => e.ev === "reset");
      assert.equal(resets.length, 4);
      for (const r of resets) {
        const expected = r.who === 0 ? d0.sortedCards : d1.sortedCards;
        assert.deepEqual(r.cards, expected, "reset must send canonical sorted unshuffled cards");
      }
      const switches = events.filter((e) => e.ev === "switchHands");
      assert.equal(switches.length, 4);
      for (const sw of switches) {
        assert.equal(
          sw.sawSwitchHandsDone,
          false,
          "concurrent switchHands must not leak opponent switchHandsDone",
        );
      }
      const s0g1 = switches[0]!.handDefIds;
      const s1g1 = switches[1]!.handDefIds;
      const s0g2 = switches[2]!.handDefIds;
      const s1g2 = switches[3]!.handDefIds;
      assert.deepEqual(s0g1, s0g2, "paired mirror must deal identical seat-0 opening hands");
      assert.deepEqual(s1g1, s1g2, "paired mirror must deal identical seat-1 opening hands");
    } finally {
      await Promise.all([botA.close(), botB.close()]);
    }

    // 2. P0-2 GiTcgIoError attribution to offending side (bad_active on Side A at aSeat=1)
    const badA = mkBot("A", "bad_active");
    const goodB = mkBot("B", "ok");
    try {
      const gBad = await runDualGame(rt, badA, goodB, d0, d1, 8888, 0, 1);
      assert.equal(gBad.ioErrorsA, 1);
      assert.equal(gBad.ioErrorsB, 0);
      assert.equal(gBad.fault?.side, "A");
      assert.equal(gBad.fault?.kind, "io_error");
    } finally {
      await Promise.all([badA.close(), goodB.close()]);
    }

    // 3. P0-1 maxRpcs terminates cleanly as a draw with zero ioErrors and no throw.
    const capA = mkBot("A", "ok");
    const capB = mkBot("B", "ok");
    try {
      const gCap = await runDualGame(rt, capA, capB, d0, d1, 9999, 0, 0, 2);
      assert.equal(gCap.outcome, "draw");
      assert.equal(gCap.fault, null);
      assert.equal(gCap.ioErrorsA, 0);
      assert.equal(gCap.ioErrorsB, 0);
    } finally {
      await Promise.all([capA.close(), capB.close()]);
    }

    // 4. P0-2 concurrent-wave crash on Seat 1 (side A) must NOT blame innocent Seat 0 (side B).
    const crashA = mkBot("A", "crash_seat1");
    const inocB = mkBot("B", "ok");
    try {
      const gCrash = await runDualGame(rt, crashA, inocB, d0, d1, 9991, 0, 1);
      assert.equal(gCrash.crashesA, 1);
      assert.equal(gCrash.crashesB, 0);
      assert.equal(gCrash.ioErrorsA, 0);
      assert.equal(gCrash.ioErrorsB, 0);
      assert.equal(gCrash.fault?.side, "A");
      assert.equal(gCrash.fault?.kind, "crash");
    } finally {
      await Promise.all([crashA.close(), inocB.close()]);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
