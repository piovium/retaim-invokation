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

interface CliArgs {
  giRepo: string;
  botCmd: string[];
  games: number;
  seed: number;
  verifyParity: boolean;
}

function parseArgs(argv: string[]): CliArgs {
  const defaultGi = path.resolve(
    import.meta.dirname,
    "../../../vendor/genius-invokation",
  );
  let giRepo = process.env.GI_REPO || defaultGi;
  let games = 5;
  let seed = 73001;
  let verifyParity = false;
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
  return { giRepo, botCmd, games, seed, verifyParity };
}

class ProtoStdioBot {
  private readonly proc: ChildProcessByStdio<Writable, Readable, null>;
  private readonly rl: readline.Interface;
  private readonly waiters: Array<(line: string) => void> = [];

  constructor(cmd: string[], cwd: string) {
    this.proc = spawn(cmd[0]!, cmd.slice(1), {
      cwd,
      stdio: ["pipe", "pipe", "inherit"],
    });
    this.rl = readline.createInterface({ input: this.proc.stdout });
    this.rl.on("line", (line) => {
      const resolve = this.waiters.shift();
      if (resolve) resolve(line);
    });
  }

  private nextLine(): Promise<string> {
    return new Promise((resolve) => this.waiters.push(resolve));
  }

  sendOneWay(msg: Record<string, unknown>): void {
    this.proc.stdin.write(`${JSON.stringify(msg)}\n`);
  }

  async send(msg: Record<string, unknown>): Promise<Record<string, unknown>> {
    this.proc.stdin.write(`${JSON.stringify(msg)}\n`);
    const line = await this.nextLine();
    return JSON.parse(line) as Record<string, unknown>;
  }

  close(): void {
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
  const decks = loadTomlDecks(repoRoot, args.giRepo, data);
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

  const bots = [
    new ProtoStdioBot(args.botCmd, repoRoot),
    new ProtoStdioBot(args.botCmd, repoRoot),
  ];

  let totalRpcs = 0;
  let totalNotifs = 0;
  let ioErrors = 0;
  let totalParityErrors = 0;
  const parityByCategory = new Map<string, number>();
  const paritySamples: string[] = [];

  try {
    for (let g = 0; g < args.games; g++) {
      const seed = args.seed + g;
      const d0 = decks[g % decks.length]!;
      const d1 = decks[(g * 3 + 1) % decks.length]!;
      const deck0 = { characters: d0.characters, cards: d0.cards };
      const deck1 = { characters: d1.characters, cards: d1.cards };
      await bots[0]!.send({ op: "reset", who: 0, deck: deck0 });
      await bots[1]!.send({ op: "reset", who: 1, deck: deck1 });

      const initState = coreMod.Game.createInitialState({
        decks: [deck0, deck1],
        data,
        randomSeed: seed,
        hostWho: (g & 1) as 0 | 1,
      });

      const game = new coreMod.Game(initState, { errorLevel: "strict" });
      game.onIoError = (err) => {
        ioErrors++;
        process.stderr.write(
          `[Game ${g} (${d0.name} vs ${d1.name}) seed=${seed}] GiTcgIoError: ${String(err)}\n`,
        );
      };

      for (const who of [0, 1] as const) {
        const player = game.players[who];
        player.io.notify = (notif) => {
          totalNotifs++;
          const b64 = base64Encode(Notification.encode(notif).finish());
          bots[who]!.sendOneWay({ op: "notify", payload_b64: b64 });
        };
        player.io.rpc = async (req) => {
          totalRpcs++;
          const b64 = base64Encode(RpcRequest.encode(req).finish());
          const msg: Record<string, unknown> = { op: "rpc", payload_b64: b64 };
          if (args.verifyParity && req.request) {
            msg.truth_canonical = serializeCanonicalState(game, {
              who,
              request: req.request,
            });
          }
          const reply = await bots[who]!.send(msg);
          if (args.verifyParity && Array.isArray(reply.parity_errors)) {
            for (const rawErr of reply.parity_errors) {
              const err = String(rawErr);
              totalParityErrors++;
              const cat = err.split(":")[0]!.replace(/\[\d+\]/g, "[*]");
              parityByCategory.set(cat, (parityByCategory.get(cat) ?? 0) + 1);
              if (paritySamples.length < 40) {
                paritySamples.push(`[Game ${g} (${d0.name} vs ${d1.name}) p${who}] ${err}`);
              }
            }
          }
          const respB64 = String(reply.response_b64 ?? "");
          return RpcResponse.decode(base64Decode(respB64));
        };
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
      games: args.games,
      unique_decks_loaded: decks.length,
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
