// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Layer 4 End-to-End Protobuf Wire Parity Harness:
// Drives real `@gi-tcg/core` `Game` + `exposeState` + `exposeMutation` + `verifyRpcResponse`
// over real protobuf-encoded `Notification` / `RpcRequest` / `RpcResponse` wire frames
// to a Rust `retaim-proto` stdio bot process and verifies 0 `GiTcgIoError` across full games.

import { spawn, type ChildProcessByStdio } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import type { Readable, Writable } from "node:stream";
import { pathToFileURL } from "node:url";
import type {
  Notification as NotificationType,
  RpcRequest as RpcRequestType,
  RpcResponse as RpcResponseType,
} from "@gi-tcg/typings";
import type { Game as GameClass, GameData } from "@gi-tcg/core";

import { serializeCanonicalState } from "../canonical.ts";
import { buildSetCoverDecks } from "./set_cover.ts";

interface CliArgs {
  giRepo: string;
  botCmd: string[];
  games: number | null;
  seed: number;
  verifyParity: boolean;
  verifyHiddenVars: boolean;
  reverseConcurrent: boolean;
  policy: "greedy" | "random";
  deckMode: "toml" | "set-cover";
  shard: { idx: number; total: number } | null;
}

function parseArgs(argv: string[]): CliArgs {
  const defaultGi = path.resolve(
    import.meta.dirname,
    "../../../vendor/genius-invokation",
  );
  let giRepo = process.env.GI_REPO || defaultGi;
  let games: number | null = null;
  let seed = 73001;
  let verifyParity = false;
  let verifyHiddenVars = false;
  let reverseConcurrent = false;
  let policy: "greedy" | "random" = "greedy";
  let deckMode: "toml" | "set-cover" = "toml";
  let shard: { idx: number; total: number } | null = null;
  let botCmd: string[] = [];

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === "--gi-repo" && argv[i + 1]) {
      giRepo = path.resolve(argv[++i]!);
    } else if (a === "--games" && argv[i + 1]) {
      games = Math.max(1, Number(argv[++i]!));
    } else if (a === "--seed" && argv[i + 1]) {
      seed = Number(argv[++i]!);
    } else if (a === "--verify-parity") {
      verifyParity = true;
    } else if (a === "--verify-hidden-vars") {
      verifyHiddenVars = true;
      verifyParity = true;
    } else if (a === "--reverse-concurrent") {
      reverseConcurrent = true;
    } else if (a === "--deck-mode" && argv[i + 1]) {
      const m = argv[++i]!;
      if (m !== "toml" && m !== "set-cover") {
        throw new Error(`Invalid --deck-mode "${m}" (expected "toml" or "set-cover")`);
      }
      deckMode = m;
    } else if (a === "--shard" && argv[i + 1]) {
      const raw = argv[++i]!;
      const match = /^(\d+)\/(\d+)$/.exec(raw);
      if (!match) {
        throw new Error(`Invalid --shard "${raw}" (expected "<idx>/<total>")`);
      }
      const idx = Number(match[1]);
      const total = Number(match[2]);
      if (total < 1 || idx >= total) {
        throw new Error(`Invalid --shard bounds "${raw}"`);
      }
      shard = { idx, total };
    } else if (a === "--policy" && argv[i + 1]) {
      const p = argv[++i]!;
      if (p !== "greedy" && p !== "random") {
        throw new Error(`Invalid --policy "${p}" (expected "greedy" or "random")`);
      }
      policy = p;
    } else if (a === "--bot") {
      botCmd = argv.slice(i + 1);
      break;
    }
  }
  if (botCmd.length === 0) {
    botCmd = [
      "cargo",
      "run",
      "--release",
      "-p",
      "retaim-proto",
      "--example",
      "proto_stdio_bot",
    ];
  }
  return {
    giRepo,
    botCmd,
    games,
    seed,
    verifyParity,
    verifyHiddenVars,
    reverseConcurrent,
    policy,
    deckMode,
    shard,
  };
}

class ProtoStdioBot {
  private readonly proc: ChildProcessByStdio<Writable, Readable, null>;
  private readonly rl: readline.Interface;
  private readonly waiters: Array<{
    resolve: (line: string) => void;
    reject: (err: Error) => void;
    timer: NodeJS.Timeout;
  }> = [];
  private closed = false;
  private exitErr: Error | null = null;
  private static readonly RPC_TIMEOUT_MS = 30_000;

  constructor(cmd: string[], cwd: string) {
    this.proc = spawn(cmd[0]!, cmd.slice(1), {
      cwd,
      stdio: ["pipe", "pipe", "inherit"],
    });
    this.rl = readline.createInterface({ input: this.proc.stdout });
    this.rl.on("line", (line) => {
      const waiter = this.waiters.shift();
      if (waiter) {
        clearTimeout(waiter.timer);
        waiter.resolve(line);
      }
    });
    const failAll = (err: Error) => {
      if (this.closed) return;
      if (!this.exitErr) this.exitErr = err;
      while (this.waiters.length > 0) {
        const waiter = this.waiters.shift()!;
        clearTimeout(waiter.timer);
        waiter.reject(err);
      }
    };
    this.proc.on("error", (err) => {
      failAll(new Error(`proto_stdio_bot spawn/process error: ${err.message}`));
    });
    this.proc.on("exit", (code, signal) => {
      failAll(
        new Error(
          `proto_stdio_bot exited unexpectedly (code=${String(code)}, signal=${String(signal)})`,
        ),
      );
    });
    this.rl.on("close", () => {
      failAll(new Error("proto_stdio_bot stdout closed unexpectedly"));
    });
  }

  private nextLine(): Promise<string> {
    if (this.exitErr) return Promise.reject(this.exitErr);
    return new Promise((resolve, reject) => {
      const entry = {
        resolve,
        reject,
        timer: setTimeout(() => {
          const idx = this.waiters.indexOf(entry);
          if (idx >= 0) this.waiters.splice(idx, 1);
          reject(
            new Error(
              `proto_stdio_bot RPC timed out after ${ProtoStdioBot.RPC_TIMEOUT_MS}ms`,
            ),
          );
        }, ProtoStdioBot.RPC_TIMEOUT_MS),
      };
      this.waiters.push(entry);
    });
  }

  sendOneWay(msg: Record<string, unknown>): void {
    if (this.exitErr) throw this.exitErr;
    this.proc.stdin.write(`${JSON.stringify(msg)}\n`);
  }

  async send(msg: Record<string, unknown>): Promise<Record<string, unknown>> {
    if (this.exitErr) throw this.exitErr;
    this.proc.stdin.write(`${JSON.stringify(msg)}\n`);
    const line = await this.nextLine();
    return JSON.parse(line) as Record<string, unknown>;
  }

  close(): void {
    this.closed = true;
    while (this.waiters.length > 0) {
      const waiter = this.waiters.shift()!;
      clearTimeout(waiter.timer);
      waiter.reject(new Error("proto_stdio_bot closed"));
    }
    try {
      this.proc.stdin.write(`${JSON.stringify({ op: "quit" })}\n`);
      this.proc.stdin.end();
    } catch {
      // ignore
    }
    this.rl.close();
    this.proc.kill();
  }
}

interface DecodedDeck {
  name: string;
  characters: number[];
  cards: number[];
}

function decodeShareCode(
  code: string,
  shareToOfficial: Map<number, number>,
): { characters: number[]; cards: number[] } | null {
  const bytes = Array.from(Buffer.from(code, "base64"));
  if (bytes.length !== 51) return null;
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
  if (raw.length !== 33) return null;
  const official = raw.map((sid) => shareToOfficial.get(sid));
  if (official.some((v) => v === undefined)) return null;
  const ids = official as number[];
  return { characters: ids.slice(0, 3), cards: ids.slice(3, 33) };
}

function loadTomlDecks(
  repoRoot: string,
  giRepo: string,
  data: GameData,
): DecodedDeck[] {
  const sharePath = path.join(giRepo, "packages/assets-manager/src/data/share_id.json");
  if (!fs.existsSync(sharePath)) return [];
  const rawShare = JSON.parse(fs.readFileSync(sharePath, "utf8")) as Record<string, number>;
  const shareToOfficial = new Map<number, number>();
  for (const [sidStr, oid] of Object.entries(rawShare)) {
    const sid = Number(sidStr);
    if (Number.isFinite(sid) && typeof oid === "number") {
      shareToOfficial.set(sid, oid);
    }
  }
  const decks: DecodedDeck[] = [];
  for (const rel of ["decks/meta.toml", "decks/classic.toml"]) {
    const full = path.join(repoRoot, rel);
    if (!fs.existsSync(full)) continue;
    const text = fs.readFileSync(full, "utf8");
    let curName = rel;
    for (const rawLine of text.split(/\r?\n/)) {
      const line = rawLine.trim();
      const nameMatch = /^name\s*=\s*"([^"]+)"/.exec(line);
      if (nameMatch) {
        curName = nameMatch[1]!;
        continue;
      }
      const codeMatch = /^share_code\s*=\s*"([^"]+)"/.exec(line);
      if (codeMatch) {
        const dec = decodeShareCode(codeMatch[1]!, shareToOfficial);
        if (
          dec &&
          dec.characters.every((c) => data.characters.has(c)) &&
          dec.cards.every((c) => data.entities.has(c))
        ) {
          decks.push({ name: curName, ...dec });
        }
      }
    }
  }
  return decks;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const coreEntry = pathToFileURL(
    path.join(args.giRepo, "packages/core/dist/index.js"),
  ).href;
  const dataEntry = pathToFileURL(
    path.join(args.giRepo, "packages/data/dist/index.js"),
  ).href;
  if (!fs.existsSync(path.join(args.giRepo, "packages/core/dist/index.js"))) {
    throw new Error(`Built @gi-tcg/core not found in ${args.giRepo}`);
  }

  const typingsEntry = pathToFileURL(
    path.join(args.giRepo, "packages/typings/dist/index.js"),
  ).href;
  const coreMod = (await import(coreEntry)) as { Game: typeof GameClass };
  const dataMod = (await import(dataEntry)) as { default: () => GameData };
  const typingsMod = (await import(typingsEntry)) as {
    Notification: { encode: (msg: NotificationType) => { finish: () => Uint8Array } };
    RpcRequest: { encode: (msg: RpcRequestType) => { finish: () => Uint8Array } };
    RpcResponse: { decode: (bytes: Uint8Array) => RpcResponseType };
    base64Decode: (s: string) => Uint8Array;
    base64Encode: (b: Uint8Array) => string;
  };
  const { Notification, RpcRequest, RpcResponse, base64Decode, base64Encode } = typingsMod;
  const data = dataMod.default();

  const repoRoot = path.resolve(import.meta.dirname, "../../..");
  let decks: DecodedDeck[];
  let coveredChars: number | null = null;
  let coveredCards: number | null = null;
  if (args.deckMode === "set-cover") {
    const sc = buildSetCoverDecks(args.giRepo, data);
    decks = sc.decks;
    coveredChars = sc.coveredChars;
    coveredCards = sc.coveredCards;
  } else {
    decks = loadTomlDecks(repoRoot, args.giRepo, data);
  }
  if (decks.length === 0) {
    // Fallback starter deck if TOML pools are unavailable
    const chars = [1301, 1103, 1501];
    const cards: number[] = [];
    for (const def of data.entities.values()) {
      if (
        def.obtainable &&
        (def.type === "eventCard" ||
          def.type === "support" ||
          def.type === "equipment") &&
        !def.tags.includes("legend") &&
        !def.tags.includes("blessing") &&
        !def.tags.includes("resonance") &&
        !def.tags.includes("talent")
      ) {
        cards.push(def.id, def.id);
        if (cards.length >= 30) break;
      }
    }
    decks.push({ name: "starter", characters: chars, cards: cards.slice(0, 30) });
  }
  const totalGames = args.games ?? (args.deckMode === "set-cover" ? decks.length : 5);

  const bots = [
    new ProtoStdioBot(args.botCmd, repoRoot),
    new ProtoStdioBot(args.botCmd, repoRoot),
  ];

  let totalRpcs = 0;
  let totalNotifs = 0;
  let ioErrors = 0;
  let totalParityErrors = 0;
  let gamesRun = 0;
  const parityByCategory = new Map<string, number>();
  const paritySamples: string[] = [];

  try {
    for (let g = 0; g < totalGames; g++) {
      if (args.shard && g % args.shard.total !== args.shard.idx) {
        continue;
      }
      gamesRun++;
      const seed = args.seed + g;
      const d0 = decks[g % decks.length]!;
      const d1 =
        args.deckMode === "set-cover"
          ? decks[(g + 1) % decks.length]!
          : decks[(g * 3 + 1) % decks.length]!;
      const deck0 = { characters: d0.characters, cards: d0.cards };
      const deck1 = { characters: d1.characters, cards: d1.cards };
      await bots[0]!.send({
        op: "reset",
        who: 0,
        deck: deck0,
        policy: args.policy,
        verify_hidden_vars: args.verifyHiddenVars,
        seed: seed * 2,
      });
      await bots[1]!.send({
        op: "reset",
        who: 1,
        deck: deck1,
        policy: args.policy,
        verify_hidden_vars: args.verifyHiddenVars,
        seed: seed * 2 + 1,
      });

      // `Game.createInitialState()` calls `shuffle()` (`utils.ts:1160`), which uses `Math.random()`.
      // Temporarily seed `Math.random` per game so every run with the same `--seed` is 100% deterministic.
      const prevMathRandom = Math.random;
      let mrState = (seed ^ 0x9e3779b9) >>> 0;
      Math.random = () => {
        mrState = (mrState + 0x6d2b79f5) >>> 0;
        let t = Math.imul(mrState ^ (mrState >>> 15), 1 | mrState);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
      let initState: ReturnType<typeof coreMod.Game.createInitialState>;
      try {
        initState = coreMod.Game.createInitialState({
          decks: [deck0, deck1],
          data,
          randomSeed: seed,
          hostWho: (g & 1) as 0 | 1,
        });
      } finally {
        Math.random = prevMathRandom;
      }

      const game = new coreMod.Game(initState, { errorLevel: "strict" });
      game.onIoError = (err) => {
        ioErrors++;
        process.stderr.write(
          `[Game ${g} (${d0.name} vs ${d1.name}) seed=${seed}] GiTcgIoError: ${String(err)}\n`,
        );
      };

      // Deterministic microtask-batched RPC scheduler matching `ts/src/oracle/worker.ts`:
      // Ensures concurrent `Promise.all([0, 1])` phases (`initHands`, `chooseActive`, `rollPhase`)
      // execute all synchronous setup mutations (e.g. both players' `resetDice`) before capturing
      // canonical truth and drain strictly in `0 -> 1` (or `--reverse-concurrent` `1 -> 0`) order.
      interface AwaitingRpc {
        who: 0 | 1;
        req: RpcRequestType;
        resolve: (resp: RpcResponseType) => void;
        reject: (err: unknown) => void;
      }
      const awaitingQueue: AwaitingRpc[] = [];
      let flushing = false;
      let flushScheduled = false;

      const flushQueue = async () => {
        if (flushing) return;
        flushing = true;
        try {
          while (awaitingQueue.length > 0) {
            awaitingQueue.sort((a, b) =>
              args.reverseConcurrent ? b.who - a.who : a.who - b.who,
            );
            const item = awaitingQueue.shift()!;
            try {
              totalRpcs++;
              const b64 = base64Encode(RpcRequest.encode(item.req).finish());
              const msg: Record<string, unknown> = { op: "rpc", payload_b64: b64 };
              if (args.verifyParity && item.req.request) {
                msg.truth_canonical = serializeCanonicalState(game, {
                  who: item.who,
                  request: item.req.request,
                });
              }
              const reply = await bots[item.who]!.send(msg);
              if (args.verifyParity && Array.isArray(reply.parity_errors)) {
                for (const rawErr of reply.parity_errors) {
                  const err = String(rawErr);
                  totalParityErrors++;
                  const cat = err.split(":")[0]!.replace(/\[\d+\]/g, "[*]");
                  parityByCategory.set(cat, (parityByCategory.get(cat) ?? 0) + 1);
                  if (paritySamples.length < 40) {
                    paritySamples.push(
                      `[Game ${g} (${d0.name} vs ${d1.name}) p${item.who}] ${err}`,
                    );
                  }
                }
              }
              const respB64 = String(reply.response_b64 ?? "");
              item.resolve(RpcResponse.decode(base64Decode(respB64)));
              // Yield a microtask so any notifications emitted by resolving this RPC
              // reach both bots before the next queued RPC is serialized/dispatched.
              await Promise.resolve();
            } catch (err) {
              item.reject(err);
            }
          }
        } finally {
          flushing = false;
        }
      };

      const scheduleFlush = () => {
        if (flushing || flushScheduled) return;
        flushScheduled = true;
        queueMicrotask(() => {
          flushScheduled = false;
          void flushQueue();
        });
      };

      for (const who of [0, 1] as const) {
        const player = game.players[who];
        player.io.notify = (notif) => {
          totalNotifs++;
          const b64 = base64Encode(Notification.encode(notif).finish());
          bots[who]!.sendOneWay({ op: "notify", payload_b64: b64 });
        };
        player.io.rpc = (req) =>
          new Promise<RpcResponseType>((resolve, reject) => {
            awaitingQueue.push({ who, req, resolve, reject });
            scheduleFlush();
          });
      }

      await game.start();
      if (ioErrors > 0) {
        throw new Error(
          `Encountered ${ioErrors} GiTcgIoError(s) in game ${g} (${d0.name} vs ${d1.name})`,
        );
      }
    }
  } finally {
    bots[0]!.close();
    bots[1]!.close();
  }

  if (totalRpcs === 0) {
    throw new Error("E2E completed with 0 RPCs processed");
  }
  const categoryObj = Object.fromEntries(
    [...parityByCategory.entries()].sort((a, b) => b[1] - a[1]),
  );
  if (args.verifyParity && paritySamples.length > 0) {
    process.stderr.write("=== Layer 4.5 Parity Drift Samples ===\n");
    for (const s of paritySamples) {
      process.stderr.write(`${s}\n`);
    }
  }
  process.stdout.write(
    `${JSON.stringify({
      status: totalParityErrors === 0 ? "ok" : "parity_drift",
      deck_mode: args.deckMode,
      shard: args.shard ? `${args.shard.idx}/${args.shard.total}` : null,
      games: gamesRun,
      total_games: totalGames,
      policy: args.policy,
      verify_hidden_vars: args.verifyHiddenVars,
      reverse_concurrent: args.reverseConcurrent,
      unique_decks_loaded: decks.length,
      covered_chars: coveredChars,
      covered_cards: coveredCards,
      total_rpcs: totalRpcs,
      total_notifications: totalNotifs,
      io_errors: ioErrors,
      parity_errors: totalParityErrors,
      parity_by_category: categoryObj,
    })}\n`,
  );
  if (args.verifyParity && totalParityErrors > 0) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  process.stderr.write(`${String(err)}\n`);
  process.exit(1);
});
