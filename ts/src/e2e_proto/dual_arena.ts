// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Official `@gi-tcg/core` paired-mirror out-of-process dual-bot Arena referee.
// Pits any two stdio JSON-RPC bot binaries (`--bot-a` vs `--bot-b`, e.g. v9 2448-dim `HEAD`
// vs v7_final 2436-dim `832ccd1`) over real protobuf wire frames with zero hidden-info leak,
// parallel concurrent-RPC wave dispatch (no `switchHandsDone`/`rerollDone` cross-leak),
// strict `0 -> 1` `setImmediate`-drained RNG resolution, and exact paired-mirror 95% CIs.
//
// Usage:
//   node ts/src/e2e_proto/dual_arena.ts [referee flags...] \
//     --bot-a <exe> [bot-a args...] \
//     --bot-b <exe> [bot-b args...]

import { execFileSync, spawn, type ChildProcessByStdio } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import type { Readable, Writable } from "node:stream";
import { pathToFileURL } from "node:url";
import type { Game as GameClass, GameData } from "@gi-tcg/core";
import type {
  Notification as NotificationType,
  RpcRequest as RpcRequestType,
  RpcResponse as RpcResponseType,
} from "@gi-tcg/typings";

import {
  CalibrationAccum,
  buildPairSchedule,
  createPairStats,
  eloDeltaFromScore,
  loadShareIdMap,
  loadTomlDeckPool,
  mcnemarExactTwoSidedP,
  mixBotSeed,
  outcomeScoreA,
  pairedScoreCi95,
  recordPairOutcome,
  shuffleDeterministic,
  wilsonCi95,
  type DecodedDeck,
  type GameOutcome,
  type PairScheduleItem,
} from "./dual_arena_stats.ts";

const MAX_RPCS_PER_GAME = 1200;
const STDERR_RING_MAX = 40;
const BELOW_NORMAL_PRIORITY = 10;

export interface CoreRuntime {
  Game: typeof GameClass;
  setAsyncContext: (enabled: boolean) => Promise<void> | void;
  data: GameData;
  encodeNotification: (msg: NotificationType) => Uint8Array;
  encodeRequest: (msg: RpcRequestType) => Uint8Array;
  decodeResponse: (bytes: Uint8Array) => RpcResponseType;
  base64Encode: (b: Uint8Array) => string;
  base64Decode: (s: string) => Uint8Array;
}

export async function loadCoreRuntime(giRepo: string): Promise<CoreRuntime> {
  const corePath = path.join(giRepo, "packages/core/dist/index.js");
  if (!fs.existsSync(corePath)) {
    throw new Error(`Built @gi-tcg/core not found in ${giRepo}`);
  }
  const coreMod = (await import(pathToFileURL(corePath).href)) as {
    Game: typeof GameClass;
    setAsyncContext: (enabled: boolean) => Promise<void> | void;
  };
  const dataMod = (await import(
    pathToFileURL(path.join(giRepo, "packages/data/dist/index.js")).href
  )) as { default: () => GameData };
  const typingsMod = (await import(
    pathToFileURL(path.join(giRepo, "packages/typings/dist/index.js")).href
  )) as {
    Notification: { encode: (msg: NotificationType) => { finish: () => Uint8Array } };
    RpcRequest: { encode: (msg: RpcRequestType) => { finish: () => Uint8Array } };
    RpcResponse: { decode: (bytes: Uint8Array) => RpcResponseType };
    base64Decode: (s: string) => Uint8Array;
    base64Encode: (b: Uint8Array) => string;
  };
  await coreMod.setAsyncContext(true);
  return {
    Game: coreMod.Game,
    setAsyncContext: coreMod.setAsyncContext,
    data: dataMod.default(),
    encodeNotification: (m) => typingsMod.Notification.encode(m).finish(),
    encodeRequest: (m) => typingsMod.RpcRequest.encode(m).finish(),
    decodeResponse: (b) => typingsMod.RpcResponse.decode(b),
    base64Encode: typingsMod.base64Encode,
    base64Decode: typingsMod.base64Decode,
  };
}

export class BotFaultError extends Error {
  readonly kind: "timeout" | "crash" | "protocol";
  readonly side: "A" | "B";
  readonly botLabel: string;

  constructor(
    kind: "timeout" | "crash" | "protocol",
    side: "A" | "B",
    botLabel: string,
    message: string,
  ) {
    super(message);
    this.name = "BotFaultError";
    this.kind = kind;
    this.side = side;
    this.botLabel = botLabel;
  }
}

export interface BotSpawnConfig {
  label: string;
  side: "A" | "B";
  cmd: string[];
  cwd: string;
  startupTimeoutMs: number;
  rpcTimeoutMs: number;
  rayonNumThreads: number | null;
  liveMetaOverlay: string | null;
  lowPriority: boolean;
}

export class StdioArenaBot {
  readonly label: string;
  readonly side: "A" | "B";
  private readonly cfg: BotSpawnConfig;
  private readonly proc: ChildProcessByStdio<Writable, Readable, Readable>;
  private readonly rl: readline.Interface;
  private readonly lineQueue: string[] = [];
  private readonly waiters: Array<{
    resolve: (line: string) => void;
    reject: (err: Error) => void;
    timer: NodeJS.Timeout;
  }> = [];
  private readonly stderrRing: string[] = [];
  private exitErr: BotFaultError | null = null;
  private closed = false;
  lastMeta: Record<string, unknown> | null = null;

  constructor(cfg: BotSpawnConfig) {
    const exe = cfg.cmd[0];
    if (!exe) throw new Error(`Empty command for bot ${cfg.label}`);
    this.cfg = cfg;
    this.label = cfg.label;
    this.side = cfg.side;

    const env: NodeJS.ProcessEnv = { ...process.env };
    if (cfg.liveMetaOverlay !== null) {
      env.RETAIM_LIVE_META_OVERLAY = cfg.liveMetaOverlay;
    } else {
      delete env.RETAIM_LIVE_META_OVERLAY;
    }
    if (cfg.rayonNumThreads !== null) {
      env.RAYON_NUM_THREADS = String(cfg.rayonNumThreads);
    }

    this.proc = spawn(exe, cfg.cmd.slice(1), {
      cwd: cfg.cwd,
      env,
      stdio: ["pipe", "pipe", "pipe"],
    });
    if (cfg.lowPriority && typeof this.proc.pid === "number") {
      try {
        os.setPriority(this.proc.pid, BELOW_NORMAL_PRIORITY);
      } catch {
        // Best-effort QoS lowering.
      }
    }

    this.rl = readline.createInterface({ input: this.proc.stdout });
    this.rl.on("line", (line) => {
      const waiter = this.waiters.shift();
      if (waiter) {
        clearTimeout(waiter.timer);
        waiter.resolve(line);
      } else {
        this.lineQueue.push(line);
      }
    });
    this.proc.stderr.setEncoding("utf8");
    let stderrBuf = "";
    this.proc.stderr.on("data", (chunk: string) => {
      stderrBuf += chunk;
      const parts = stderrBuf.split(/\r?\n/);
      stderrBuf = parts.pop() ?? "";
      for (const p of parts) {
        if (!p) continue;
        this.stderrRing.push(p);
        if (this.stderrRing.length > STDERR_RING_MAX) this.stderrRing.shift();
      }
    });
    this.proc.on("error", (err) => {
      this.failAll(
        new BotFaultError(
          "crash",
          this.side,
          this.label,
          `[${this.label}] spawn error: ${err.message}${this.stderrTail()}`,
        ),
      );
    });
    this.proc.on("exit", (code, signal) => {
      if (!this.closed) {
        this.failAll(
          new BotFaultError(
            "crash",
            this.side,
            this.label,
            `[${this.label}] exited unexpectedly (code=${String(code)}, signal=${String(signal)})${this.stderrTail()}`,
          ),
        );
      }
    });
    this.proc.stdout.on("close", () => {
      if (!this.closed) {
        this.failAll(
          new BotFaultError(
            "crash",
            this.side,
            this.label,
            `[${this.label}] stdout closed unexpectedly${this.stderrTail()}`,
          ),
        );
      }
    });
    this.proc.stdin.on("error", () => {
      // Handled by exit / stdout close handlers.
    });
  }

  private stderrTail(): string {
    if (this.stderrRing.length === 0) return "";
    return `\n--- ${this.label} stderr tail ---\n${this.stderrRing.slice(-12).join("\n")}`;
  }

  private failAll(err: BotFaultError): void {
    this.exitErr = this.exitErr ?? err;
    while (this.waiters.length > 0) {
      const waiter = this.waiters.shift()!;
      clearTimeout(waiter.timer);
      waiter.reject(this.exitErr);
    }
  }

  private nextLine(timeoutMs: number): Promise<string> {
    if (this.lineQueue.length > 0) {
      return Promise.resolve(this.lineQueue.shift()!);
    }
    if (this.exitErr) return Promise.reject(this.exitErr);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        const idx = this.waiters.findIndex((w) => w.resolve === resolve);
        if (idx >= 0) this.waiters.splice(idx, 1);
        reject(
          new BotFaultError(
            "timeout",
            this.side,
            this.label,
            `[${this.label}] timed out after ${timeoutMs}ms${this.stderrTail()}`,
          ),
        );
      }, timeoutMs);
      this.waiters.push({ resolve, reject, timer });
    });
  }

  sendOneWay(msg: Record<string, unknown>): void {
    if (this.closed || this.exitErr) return;
    try {
      this.proc.stdin.write(`${JSON.stringify(msg)}\n`);
    } catch {
      // Handled on next RPC await via exitErr.
    }
  }

  async send(msg: Record<string, unknown>, timeoutMs: number): Promise<Record<string, unknown>> {
    if (this.exitErr) throw this.exitErr;
    try {
      this.proc.stdin.write(`${JSON.stringify(msg)}\n`);
    } catch (err) {
      throw new BotFaultError(
        "crash",
        this.side,
        this.label,
        `[${this.label}] stdin write failed: ${String(err)}${this.stderrTail()}`,
      );
    }
    const line = await this.nextLine(timeoutMs);
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch (err) {
      throw new BotFaultError(
        "protocol",
        this.side,
        this.label,
        `[${this.label}] invalid JSON on stdout: ${String(err)} | raw=${JSON.stringify(line.slice(0, 400))}${this.stderrTail()}`,
      );
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new BotFaultError(
        "protocol",
        this.side,
        this.label,
        `[${this.label}] expected JSON object reply, got=${JSON.stringify(line.slice(0, 400))}`,
      );
    }
    return parsed as Record<string, unknown>;
  }

  async reset(
    who: 0 | 1,
    deck: { characters: number[]; cards: number[] },
    seed: number,
  ): Promise<void> {
    const reply = await this.send({ op: "reset", who, deck, seed }, this.cfg.startupTimeoutMs);
    if (reply.ok !== true) {
      throw new BotFaultError(
        "protocol",
        this.side,
        this.label,
        `[${this.label}] reset did not return ok=true: ${JSON.stringify(reply)}`,
      );
    }
    if (reply.meta && typeof reply.meta === "object" && !Array.isArray(reply.meta)) {
      this.lastMeta = reply.meta as Record<string, unknown>;
    }
  }

  async rpc(payloadB64: string): Promise<Record<string, unknown>> {
    return this.send({ op: "rpc", payload_b64: payloadB64 }, this.cfg.rpcTimeoutMs);
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    while (this.waiters.length > 0) {
      const waiter = this.waiters.shift()!;
      clearTimeout(waiter.timer);
      waiter.reject(new BotFaultError("crash", this.side, this.label, `[${this.label}] closed`));
    }
    try {
      this.proc.stdin.write(`${JSON.stringify({ op: "quit" })}\n`);
      this.proc.stdin.end();
    } catch {
      // ignore
    }
    this.rl.close();
    if (this.proc.exitCode === null && this.proc.signalCode === null) {
      await new Promise<void>((resolve) => {
        const killTimer = setTimeout(() => {
          try {
            this.proc.kill("SIGKILL");
          } catch {
            // ignore
          }
          resolve();
        }, 500);
        this.proc.once("exit", () => {
          clearTimeout(killTimer);
          resolve();
        });
        try {
          this.proc.kill("SIGTERM");
        } catch {
          clearTimeout(killTimer);
          resolve();
        }
      });
    }
  }
}

export interface GameTelemetry {
  outcome: GameOutcome;
  rounds: number;
  rpcCount: number;
  movesA: number;
  movesB: number;
  moveMsA: number;
  moveMsB: number;
  refereeMs: number;
  predsA: number[];
  predsB: number[];
  searchesA: number;
  searchesB: number;
  carryoverHitsA: number;
  carryoverHitsB: number;
  ttProbesA: number;
  ttProbesB: number;
  ttHitsA: number;
  ttHitsB: number;
  maskDriftsA: number;
  maskDriftsB: number;
  shadowMissingA: number;
  shadowMissingB: number;
  ioErrorsA: number;
  ioErrorsB: number;
  timeoutsA: number;
  timeoutsB: number;
  crashesA: number;
  crashesB: number;
  fault: { side: "A" | "B"; kind: string; message: string } | null;
}

export async function runDualGame(
  rt: CoreRuntime,
  botA: StdioArenaBot,
  botB: StdioArenaBot,
  deckSeat0: DecodedDeck,
  deckSeat1: DecodedDeck,
  pairGameSeed: number,
  hostWho: 0 | 1,
  aSeat: 0 | 1,
  maxRpcs: number = MAX_RPCS_PER_GAME,
): Promise<GameTelemetry> {
  const tGameStart = performance.now();
  const seatBots: readonly [StdioArenaBot, StdioArenaBot] =
    aSeat === 0 ? [botA, botB] : [botB, botA];
  const seatDecks: readonly [DecodedDeck, DecodedDeck] = [deckSeat0, deckSeat1];

  const tel: GameTelemetry = {
    outcome: "draw",
    rounds: 0,
    rpcCount: 0,
    movesA: 0,
    movesB: 0,
    moveMsA: 0,
    moveMsB: 0,
    refereeMs: 0,
    predsA: [],
    predsB: [],
    searchesA: 0,
    searchesB: 0,
    carryoverHitsA: 0,
    carryoverHitsB: 0,
    ttProbesA: 0,
    ttProbesB: 0,
    ttHitsA: 0,
    ttHitsB: 0,
    maskDriftsA: 0,
    maskDriftsB: 0,
    shadowMissingA: 0,
    shadowMissingB: 0,
    ioErrorsA: 0,
    ioErrorsB: 0,
    timeoutsA: 0,
    timeoutsB: 0,
    crashesA: 0,
    crashesB: 0,
    fault: null,
  };

  // P0-1: Send canonical sorted (UNSHUFFLED) deck cards in `reset` so bots never learn
  // true future draw order; pass pre-shuffled copies strictly to `@gi-tcg/core` `noShuffle: true`.
  // Use a separate domain-mixed salt for bot RNG seed vs deck shuffle seed (P2-15).
  const shuffleSeed0 = mixBotSeed(pairGameSeed, 0);
  const shuffleSeed1 = mixBotSeed(pairGameSeed, 1);
  const botSeed0 = mixBotSeed((pairGameSeed ^ 0x517cc1b7) >>> 0, 0);
  const botSeed1 = mixBotSeed((pairGameSeed ^ 0x517cc1b7) >>> 0, 1);
  try {
    await Promise.all([
      seatBots[0].reset(
        0,
        { characters: seatDecks[0].characters.slice(), cards: seatDecks[0].sortedCards.slice() },
        botSeed0,
      ),
      seatBots[1].reset(
        1,
        { characters: seatDecks[1].characters.slice(), cards: seatDecks[1].sortedCards.slice() },
        botSeed1,
      ),
    ]);
  } catch (err) {
    if (err instanceof BotFaultError) {
      if (err.kind === "timeout") {
        if (err.side === "A") tel.timeoutsA++;
        else tel.timeoutsB++;
      } else {
        if (err.side === "A") tel.crashesA++;
        else tel.crashesB++;
      }
      tel.fault = { side: err.side, kind: err.kind, message: err.message };
      tel.outcome = err.side === "A" ? "loss_a" : "win_a";
      return tel;
    }
    throw err;
  }

  const coreSeed = 1 + ((pairGameSeed >>> 0) % 2147483646);
  const initState = rt.Game.createInitialState({
    decks: [
      {
        characters: seatDecks[0].characters.slice(),
        cards: shuffleDeterministic(seatDecks[0].sortedCards, shuffleSeed0),
        noShuffle: true,
      },
      {
        characters: seatDecks[1].characters.slice(),
        cards: shuffleDeterministic(seatDecks[1].sortedCards, shuffleSeed1),
        noShuffle: true,
      },
    ],
    data: rt.data,
    randomSeed: coreSeed,
    hostWho,
  });

  const game = new rt.Game(initState, { errorLevel: "strict" });
  let gameDone = false;
  let maxRpcsExceeded = false;
  let botComputeMs = 0;

  game.onIoError = (err) => {
    // P0-2: suppress secondary GiTcgIoError fired after a bot fault/timeout/terminate().
    if (gameDone) return;
    const errSide: "A" | "B" = err.who === aSeat ? "A" : "B";
    gameDone = true;
    if (errSide === "A") tel.ioErrorsA++;
    else tel.ioErrorsB++;
    if (!tel.fault) {
      tel.fault = {
        side: errSide,
        kind: "io_error",
        message: `[seat=${err.who} side=${errSide}] GiTcgIoError: ${String(err)}`,
      };
    }
  };

  interface PendingRpc {
    who: 0 | 1;
    req: RpcRequestType;
    resolve: (r: RpcResponseType) => void;
    reject: (e: unknown) => void;
  }
  const awaitingQueue: PendingRpc[] = [];
  let flushing = false;
  let flushScheduled = false;

  const rejectAllPending = (err: Error) => {
    const rest = awaitingQueue.splice(0, awaitingQueue.length);
    for (const item of rest) item.reject(err);
  };

  const dispatchOne = async (
    item: PendingRpc,
  ): Promise<
    | { ok: true; item: PendingRpc; resp: RpcResponseType; reply: Record<string, unknown>; ms: number }
    | { ok: false; item: PendingRpc; err: unknown }
  > => {
    const side: "A" | "B" = item.who === aSeat ? "A" : "B";
    const bot = seatBots[item.who];
    const b64 = rt.base64Encode(rt.encodeRequest(item.req));
    const t0 = performance.now();
    try {
      const reply = await bot.rpc(b64);
      const ms = performance.now() - t0;
      const respB64 = reply.response_b64;
      if (typeof respB64 !== "string") {
        throw new BotFaultError(
          "protocol",
          side,
          bot.label,
          `[${bot.label}] rpc reply missing string response_b64`,
        );
      }
      const resp = rt.decodeResponse(rt.base64Decode(respB64));
      return { ok: true, item, resp, reply, ms };
    } catch (err) {
      return { ok: false, item, err };
    }
  };

  const flushQueue = async () => {
    if (flushing) return;
    flushing = true;
    try {
      while (awaitingQueue.length > 0 && !gameDone) {
        if (tel.rpcCount >= maxRpcs) {
          // P0-1: end cleanly as a draw when MAX_RPCS_PER_GAME is reached (no unhandled throw).
          maxRpcsExceeded = true;
          gameDone = true;
          game.terminate();
          rejectAllPending(new Error(`MAX_RPCS_PER_GAME (${maxRpcs}) exceeded`));
          break;
        }
        // Snapshot the full simultaneous wave (handles extra-reroll re-enqueue cleanly).
        const wave = awaitingQueue.splice(0, awaitingQueue.length);
        wave.sort((a, b) => a.who - b.who);

        const tWave0 = performance.now();
        const settled = await Promise.all(wave.map((item) => dispatchOne(item)));
        botComputeMs += performance.now() - tWave0;

        let failed: { item: PendingRpc; err: unknown } | null = null;
        for (const s of settled) {
          if (!s.ok) {
            failed = { item: s.item, err: s.err };
            break;
          }
        }
        if (failed) {
          gameDone = true;
          const errSide: "A" | "B" = failed.item.who === aSeat ? "A" : "B";
          if (failed.err instanceof BotFaultError) {
            if (failed.err.kind === "timeout") {
              if (failed.err.side === "A") tel.timeoutsA++;
              else tel.timeoutsB++;
            } else {
              if (failed.err.side === "A") tel.crashesA++;
              else tel.crashesB++;
            }
            tel.fault = {
              side: failed.err.side,
              kind: failed.err.kind,
              message: failed.err.message,
            };
          } else {
            if (errSide === "A") tel.crashesA++;
            else tel.crashesB++;
            tel.fault = {
              side: errSide,
              kind: "crash",
              message: String(failed.err),
            };
          }
          game.terminate();
          for (const item of wave) item.reject(failed.err);
          rejectAllPending(
            failed.err instanceof Error ? failed.err : new Error(String(failed.err)),
          );
          break;
        }

        // Resolve strictly in `who = 0 -> 1` order with full macrotask drain between items.
        for (const s of settled) {
          if (!s.ok) continue;
          if (gameDone) break;
          const side: "A" | "B" = s.item.who === aSeat ? "A" : "B";
          const r = s.reply;
          const elapsedMs = typeof r.elapsed_ms === "number" ? r.elapsed_ms : s.ms;
          tel.rpcCount += 1;
          if (side === "A") {
            tel.movesA += 1;
            tel.moveMsA += elapsedMs;
            if (typeof r.p_win === "number" && Number.isFinite(r.p_win)) tel.predsA.push(r.p_win);
            if (r.mode === "so_ismcts") {
              tel.searchesA += 1;
              if (r.carryover_hit === true) tel.carryoverHitsA += 1;
              if (typeof r.tt_probes === "number") tel.ttProbesA += r.tt_probes;
              if (typeof r.tt_hits === "number") tel.ttHitsA += r.tt_hits;
            }
            if (r.mask_drift === true) tel.maskDriftsA += 1;
            if (r.shadow_missing === true) tel.shadowMissingA += 1;
          } else {
            tel.movesB += 1;
            tel.moveMsB += elapsedMs;
            if (typeof r.p_win === "number" && Number.isFinite(r.p_win)) tel.predsB.push(r.p_win);
            if (r.mode === "so_ismcts") {
              tel.searchesB += 1;
              if (r.carryover_hit === true) tel.carryoverHitsB += 1;
              if (typeof r.tt_probes === "number") tel.ttProbesB += r.tt_probes;
              if (typeof r.tt_hits === "number") tel.ttHitsB += r.tt_hits;
            }
            if (r.mask_drift === true) tel.maskDriftsB += 1;
            if (r.shadow_missing === true) tel.shadowMissingB += 1;
          }
          s.item.resolve(s.resp);
          await new Promise<void>((resolve) => setImmediate(resolve));
        }
      }
    } finally {
      flushing = false;
      if (awaitingQueue.length > 0 && !gameDone && !flushScheduled) {
        flushScheduled = true;
        queueMicrotask(() => {
          flushScheduled = false;
          void flushQueue();
        });
      }
    }
  };

  for (const who of [0, 1] as const) {
    game.players[who].io = {
      notify(notif: NotificationType) {
        // P0-2: suppress post-termination notifies during concurrent wave unwind.
        if (gameDone) return;
        const b64 = rt.base64Encode(rt.encodeNotification(notif));
        seatBots[who].sendOneWay({ op: "notify", payload_b64: b64 });
      },
      rpc(req: RpcRequestType): Promise<RpcResponseType> {
        if (gameDone) {
          return Promise.reject(new Error("game already terminated"));
        }
        return new Promise((resolve, reject) => {
          awaitingQueue.push({ who, req, resolve, reject });
          if (!flushing && !flushScheduled) {
            flushScheduled = true;
            queueMicrotask(() => {
              flushScheduled = false;
              void flushQueue();
            });
          }
        });
      },
    };
  }

  let winner: 0 | 1 | null = null;
  try {
    winner = await game.start();
  } catch (err) {
    if (!tel.fault && !maxRpcsExceeded) {
      throw err;
    }
  } finally {
    gameDone = true;
  }

  tel.rounds = game.state.roundNumber;
  tel.refereeMs = Math.max(0, performance.now() - tGameStart - botComputeMs);
  if (tel.fault) {
    tel.outcome = tel.fault.side === "A" ? "loss_a" : "win_a";
  } else if (maxRpcsExceeded || winner === null) {
    tel.outcome = "draw";
  } else {
    tel.outcome = winner === aSeat ? "win_a" : "loss_a";
  }
  return tel;
}

function tryGitShortSha(cwd: string): string {
  try {
    return execFileSync("git", ["rev-parse", "--short", "HEAD"], {
      cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    }).trim();
  } catch {
    return "unknown";
  }
}

interface CliArgs {
  giRepo: string;
  decksPath: string;
  decksAPath: string | null;
  decksBPath: string | null;
  matchupMode: "cross" | "mirror";
  games: number;
  seed: number;
  workers: number;
  rayonThreads: number | null;
  startupTimeoutMs: number;
  rpcTimeoutMs: number;
  onError: "abort" | "skip-pair" | "forfeit";
  liveMetaOverlay: string | null;
  alternateHostWho: boolean;
  outPath: string | null;
  botACmd: string[];
  botBCmd: string[];
}

function parseCliArgs(argv: string[], repoRoot: string): CliArgs {
  const botAIdx = argv.indexOf("--bot-a");
  const botBIdx = argv.indexOf("--bot-b");
  if (botAIdx < 0 || botBIdx < 0 || botBIdx <= botAIdx) {
    throw new Error(
      "Usage: dual_arena.ts [flags...] --bot-a <exe> [args...] --bot-b <exe> [args...]",
    );
  }
  const refArgs = argv.slice(0, botAIdx);
  const botACmd = argv.slice(botAIdx + 1, botBIdx);
  const botBCmd = argv.slice(botBIdx + 1);
  if (botACmd.length === 0 || botBCmd.length === 0) {
    throw new Error("--bot-a and --bot-b must each specify an executable");
  }

  let giRepo = process.env.GI_REPO || path.join(repoRoot, "vendor/genius-invokation");
  let decksPath = path.join(repoRoot, "decks/meta.toml");
  let decksAPath: string | null = null;
  let decksBPath: string | null = null;
  let matchupMode: "cross" | "mirror" = "cross";
  let games = 64;
  let seed = 42;
  let workers = 2;
  let rayonThreads: number | null = null;
  let startupTimeoutMs = 60_000;
  let rpcTimeoutMs: number | null = null;
  let onError: "abort" | "skip-pair" | "forfeit" = "abort";
  let liveMetaOverlay: string | null = null;
  let alternateHostWho = false;
  let outPath: string | null = null;

  for (let i = 0; i < refArgs.length; i++) {
    const a = refArgs[i]!;
    if (a === "--gi-repo" && refArgs[i + 1]) {
      giRepo = path.resolve(refArgs[++i]!);
    } else if (a === "--decks" && refArgs[i + 1]) {
      decksPath = path.resolve(refArgs[++i]!);
    } else if (a === "--decks-a" && refArgs[i + 1]) {
      decksAPath = path.resolve(refArgs[++i]!);
    } else if (a === "--decks-b" && refArgs[i + 1]) {
      decksBPath = path.resolve(refArgs[++i]!);
    } else if (a === "--matchup-mode" && refArgs[i + 1]) {
      const m = refArgs[++i]!;
      if (m !== "cross" && m !== "mirror") {
        throw new Error(`Invalid --matchup-mode "${m}" (expected "cross" or "mirror")`);
      }
      matchupMode = m;
    } else if (a === "--games" && refArgs[i + 1]) {
      games = Number(refArgs[++i]!);
      if (!Number.isInteger(games) || games < 2) {
        throw new Error(`Invalid --games "${games}" (expected integer >= 2)`);
      }
    } else if (a === "--seed" && refArgs[i + 1]) {
      seed = Number(refArgs[++i]!);
      if (!Number.isInteger(seed)) {
        throw new Error(`Invalid --seed "${seed}" (expected integer)`);
      }
    } else if (a === "--workers" && refArgs[i + 1]) {
      workers = Number(refArgs[++i]!);
      if (!Number.isInteger(workers) || workers < 1) {
        throw new Error(`Invalid --workers "${workers}" (expected integer >= 1)`);
      }
    } else if (a === "--rayon-threads" && refArgs[i + 1]) {
      rayonThreads = Number(refArgs[++i]!);
      if (!Number.isInteger(rayonThreads) || rayonThreads < 1) {
        throw new Error(`Invalid --rayon-threads "${rayonThreads}"`);
      }
    } else if (a === "--startup-timeout-ms" && refArgs[i + 1]) {
      startupTimeoutMs = Number(refArgs[++i]!);
      if (!Number.isFinite(startupTimeoutMs) || startupTimeoutMs < 1000) {
        throw new Error(`Invalid --startup-timeout-ms "${startupTimeoutMs}" (expected >= 1000)`);
      }
      startupTimeoutMs = Math.floor(startupTimeoutMs);
    } else if (a === "--rpc-timeout-ms" && refArgs[i + 1]) {
      rpcTimeoutMs = Number(refArgs[++i]!);
      if (!Number.isFinite(rpcTimeoutMs) || rpcTimeoutMs < 1000) {
        throw new Error(`Invalid --rpc-timeout-ms "${rpcTimeoutMs}" (expected >= 1000)`);
      }
      rpcTimeoutMs = Math.floor(rpcTimeoutMs);
    } else if (a === "--on-error" && refArgs[i + 1]) {
      const mode = refArgs[++i]!;
      if (mode !== "abort" && mode !== "skip-pair" && mode !== "forfeit") {
        throw new Error(`Invalid --on-error "${mode}" (expected abort|skip-pair|forfeit)`);
      }
      onError = mode;
    } else if (a === "--live-meta-overlay" && refArgs[i + 1]) {
      liveMetaOverlay = path.resolve(refArgs[++i]!);
    } else if (a === "--alternate-host-who") {
      alternateHostWho = true;
    } else if (a === "--out" && refArgs[i + 1]) {
      outPath = path.resolve(refArgs[++i]!);
    } else {
      throw new Error(`Unknown referee argument: "${a}"`);
    }
  }

  const cmdHasPositiveSearch = (cmd: readonly string[]): boolean => {
    for (let i = 0; i < cmd.length; i++) {
      if (cmd[i] === "--search-sims" && cmd[i + 1] !== undefined) {
        const sims = Number(cmd[i + 1]);
        if (Number.isFinite(sims) && sims > 0) return true;
      }
    }
    return false;
  };
  const hasSearch = cmdHasPositiveSearch(botACmd) || cmdHasPositiveSearch(botBCmd);
  const resolvedRpcTimeout = rpcTimeoutMs ?? (hasSearch ? 180_000 : 60_000);

  return {
    giRepo,
    decksPath,
    decksAPath,
    decksBPath,
    matchupMode,
    games,
    seed,
    workers,
    rayonThreads,
    startupTimeoutMs,
    rpcTimeoutMs: resolvedRpcTimeout,
    onError,
    liveMetaOverlay,
    alternateHostWho,
    outPath,
    botACmd,
    botBCmd,
  };
}

function fmtOpt(v: number | null, digits = 4): string {
  return v === null ? "n/a" : v.toFixed(digits);
}

async function main() {
  const repoRoot = path.resolve(import.meta.dirname, "../../..");
  const args = parseCliArgs(process.argv.slice(2), repoRoot);

  // P1-1: fail fast if pinned repoRoot lacks deck prior files used by 832ccd1 / HEAD.
  for (const rel of ["decks/universal_v6.toml", "decks/live_meta.toml"]) {
    const p = path.join(repoRoot, rel);
    if (!fs.existsSync(p)) {
      throw new Error(`Required deck prior file missing at ${p}`);
    }
  }

  const rt = await loadCoreRuntime(args.giRepo);
  const shareToOfficial = loadShareIdMap(args.giRepo);
  const asymmetric = args.decksAPath !== null || args.decksBPath !== null;
  const poolBase = loadTomlDeckPool(args.decksPath, shareToOfficial, rt.data);
  const poolA = args.decksAPath
    ? loadTomlDeckPool(args.decksAPath, shareToOfficial, rt.data)
    : poolBase;
  const poolB = args.decksBPath
    ? loadTomlDeckPool(args.decksBPath, shareToOfficial, rt.data)
    : poolBase;

  const numPairs = Math.floor(args.games / 2);
  const totalRequestedGames = numPairs * 2;
  const schedule = buildPairSchedule(
    poolA,
    poolB,
    numPairs,
    args.seed,
    args.matchupMode,
    args.alternateHostWho,
    asymmetric,
  );
  const numWorkers = Math.min(args.workers, numPairs);
  // P1-6: Cap Rayon threads by default when unset to prevent 4x-8x oversubscription.
  const effectiveRayonThreads =
    args.rayonThreads ??
    (process.env.RAYON_NUM_THREADS
      ? null
      : Math.max(1, Math.floor(os.availableParallelism() / (2 * numWorkers))));

  const activeBots = new Set<StdioArenaBot>();
  const closeAllActiveBots = async () => {
    const bots = Array.from(activeBots);
    activeBots.clear();
    await Promise.all(bots.map((b) => b.close()));
  };
  const spawnBot = (side: "A" | "B"): StdioArenaBot => {
    const bot = new StdioArenaBot({
      label: side === "A" ? "botA" : "botB",
      side,
      cmd: side === "A" ? args.botACmd : args.botBCmd,
      cwd: repoRoot,
      startupTimeoutMs: args.startupTimeoutMs,
      rpcTimeoutMs: args.rpcTimeoutMs,
      rayonNumThreads: effectiveRayonThreads,
      liveMetaOverlay: args.liveMetaOverlay,
      lowPriority: true,
    });
    activeBots.add(bot);
    return bot;
  };
  const retireBots = async (a: StdioArenaBot, b: StdioArenaBot) => {
    activeBots.delete(a);
    activeBots.delete(b);
    await Promise.all([a.close(), b.close()]);
  };

  let aborted = false;
  let abortReason: string | null = null;
  const onSignal = (sig: NodeJS.Signals) => {
    if (aborted) {
      void closeAllActiveBots().finally(() => process.exit(130));
      return;
    }
    aborted = true;
    abortReason = `received ${sig}`;
    void closeAllActiveBots();
  };
  process.on("SIGINT", onSignal);
  process.on("SIGTERM", onSignal);
  const tStart = performance.now();
  let nextIdx = 0;
  let botAMeta: Record<string, unknown> | null = null;
  let botBMeta: Record<string, unknown> | null = null;

  const pairDetails: Array<Record<string, unknown>> = [];
  const pairMeans: number[] = [];
  const pairStats = createPairStats();
  const calA = new CalibrationAccum();
  const calB = new CalibrationAccum();
  let aWins = 0;
  let aLosses = 0;
  let draws = 0;
  let aSeat0Sum = 0;
  let aSeat1Sum = 0;
  let totalRounds = 0;
  let movesA = 0;
  let movesB = 0;
  let moveMsA = 0;
  let moveMsB = 0;
  let refereeMs = 0;
  let searchesA = 0;
  let searchesB = 0;
  let carryoverHitsA = 0;
  let carryoverHitsB = 0;
  let ttProbesA = 0;
  let ttProbesB = 0;
  let ttHitsA = 0;
  let ttHitsB = 0;
  let maskDriftsA = 0;
  let maskDriftsB = 0;
  let shadowMissingA = 0;
  let shadowMissingB = 0;
  let ioErrorsA = 0;
  let ioErrorsB = 0;
  let timeoutsA = 0;
  let timeoutsB = 0;
  let crashesA = 0;
  let crashesB = 0;
  let abortedPairs = 0;
  const errorSamples: Array<Record<string, unknown>> = [];

  const absorbErrors = (pair: PairScheduleItem, seat: 0 | 1, t: GameTelemetry) => {
    ioErrorsA += t.ioErrorsA;
    ioErrorsB += t.ioErrorsB;
    timeoutsA += t.timeoutsA;
    timeoutsB += t.timeoutsB;
    crashesA += t.crashesA;
    crashesB += t.crashesB;
    maskDriftsA += t.maskDriftsA;
    maskDriftsB += t.maskDriftsB;
    shadowMissingA += t.shadowMissingA;
    shadowMissingB += t.shadowMissingB;
    if (t.fault && errorSamples.length < 32) {
      errorSamples.push({
        pair_idx: pair.pairIdx,
        a_seat: seat,
        deck0: pair.deck0.name,
        deck1: pair.deck1.name,
        seed: pair.pairGameSeed,
        ...t.fault,
      });
    }
  };

  const workerLoop = async () => {
    let botA = spawnBot("A");
    let botB = spawnBot("B");
    try {
      while (!aborted) {
        const idx = nextIdx++;
        if (idx >= schedule.length) break;
        const pair = schedule[idx]!;

        const g1 = await runDualGame(
          rt,
          botA,
          botB,
          pair.deck0,
          pair.deck1,
          pair.pairGameSeed,
          pair.hostWho,
          0,
        );
        botAMeta = botAMeta ?? botA.lastMeta;
        botBMeta = botBMeta ?? botB.lastMeta;
        absorbErrors(pair, 0, g1);
        if (aborted) break;

        if (g1.fault && args.onError !== "forfeit") {
          abortedPairs += 1;
          await retireBots(botA, botB);
          if (args.onError === "abort") {
            aborted = true;
            abortReason = g1.fault.message;
            break;
          }
          botA = spawnBot("A");
          botB = spawnBot("B");
          continue;
        }
        if (g1.fault && args.onError === "forfeit") {
          await retireBots(botA, botB);
          botA = spawnBot("A");
          botB = spawnBot("B");
        }
        if (aborted) break;

        const g2Deck0 = pair.asymmetric ? pair.deck1 : pair.deck0;
        const g2Deck1 = pair.asymmetric ? pair.deck0 : pair.deck1;
        const g2 = await runDualGame(
          rt,
          botA,
          botB,
          g2Deck0,
          g2Deck1,
          pair.pairGameSeed,
          pair.hostWho,
          1,
        );
        botAMeta = botAMeta ?? botA.lastMeta;
        botBMeta = botBMeta ?? botB.lastMeta;
        absorbErrors(pair, 1, g2);
        if (aborted) break;

        if (g2.fault && args.onError !== "forfeit") {
          abortedPairs += 1;
          await retireBots(botA, botB);
          if (args.onError === "abort") {
            aborted = true;
            abortReason = g2.fault.message;
            break;
          }
          botA = spawnBot("A");
          botB = spawnBot("B");
          continue;
        }
        if (g2.fault && args.onError === "forfeit") {
          await retireBots(botA, botB);
          botA = spawnBot("A");
          botB = spawnBot("B");
        }

        for (const g of [g1, g2]) {
          if (g.outcome === "win_a") aWins += 1;
          else if (g.outcome === "loss_a") aLosses += 1;
          else draws += 1;
          totalRounds += g.rounds;
          movesA += g.movesA;
          movesB += g.movesB;
          moveMsA += g.moveMsA;
          moveMsB += g.moveMsB;
          refereeMs += g.refereeMs;
          searchesA += g.searchesA;
          searchesB += g.searchesB;
          carryoverHitsA += g.carryoverHitsA;
          carryoverHitsB += g.carryoverHitsB;
          ttProbesA += g.ttProbesA;
          ttProbesB += g.ttProbesB;
          ttHitsA += g.ttHitsA;
          ttHitsB += g.ttHitsB;
          if (!g.fault) {
            const yA = outcomeScoreA(g.outcome);
            calA.flushGame(g.predsA, yA);
            calB.flushGame(g.predsB, 1.0 - yA);
          }
        }
        const s0 = outcomeScoreA(g1.outcome);
        const s1 = outcomeScoreA(g2.outcome);
        aSeat0Sum += s0;
        aSeat1Sum += s1;
        recordPairOutcome(pairStats, g1.outcome, g2.outcome);
        pairMeans.push(0.5 * (s0 + s1));
        pairDetails.push({
          pair_idx: pair.pairIdx,
          deck0: pair.deck0.name,
          deck1: pair.deck1.name,
          seed: pair.pairGameSeed,
          host_who: pair.hostWho,
          g1_a_seat0: g1.outcome,
          g2_a_seat1: g2.outcome,
          g1_rounds: g1.rounds,
          g2_rounds: g2.rounds,
        });

        const donePairs = pairMeans.length;
        if (donePairs % 4 === 0 || donePairs === numPairs) {
          const curScore = (aWins + 0.5 * draws) / (donePairs * 2);
          process.stderr.write(
            `[DualArena] ${donePairs}/${numPairs} pairs (${donePairs * 2}/${totalRequestedGames}g) | A=${(curScore * 100).toFixed(1)}% (${aWins}W-${aLosses}L-${draws}D) | drifts=(${maskDriftsA},${maskDriftsB}) ioErr=(${ioErrorsA},${ioErrorsB})\n`,
          );
        }
      }
    } finally {
      await retireBots(botA, botB);
    }
  };

  try {
    await Promise.all(Array.from({ length: numWorkers }, () => workerLoop()));
  } finally {
    process.off("SIGINT", onSignal);
    process.off("SIGTERM", onSignal);
    await closeAllActiveBots();
  }
  pairDetails.sort((a, b) => Number(a.pair_idx) - Number(b.pair_idx));

  const wallTimeS = (performance.now() - tStart) / 1000.0;
  const completedPairs = pairMeans.length;
  const totalGames = completedPairs * 2;
  const scoreSum = aWins + 0.5 * draws;
  const aScore = totalGames > 0 ? scoreSum / totalGames : 0.5;
  const wilson = wilsonCi95(scoreSum, totalGames);
  const paired = pairedScoreCi95(pairMeans);
  const eloDelta = eloDeltaFromScore(aScore);
  const eloCi: [number, number] = [eloDeltaFromScore(wilson[0]), eloDeltaFromScore(wilson[1])];
  const pairedEloCi: [number, number] = [
    eloDeltaFromScore(paired[0]),
    eloDeltaFromScore(paired[1]),
  ];
  const mcnemarP = mcnemarExactTwoSidedP(pairStats.mcnemar_n10, pairStats.mcnemar_n01);
  const calRepA = calA.report();
  const calRepB = calB.report();

  const report = {
    provenance: {
      timestamp_utc_s: Math.floor(Date.now() / 1000),
      referee: "@gi-tcg/core",
      git_sha: tryGitShortSha(repoRoot),
      gi_core_commit: tryGitShortSha(args.giRepo),
      wall_time_s: wallTimeS,
      bot_a_cmd: args.botACmd,
      bot_b_cmd: args.botBCmd,
      bot_a_meta: botAMeta,
      bot_b_meta: botBMeta,
      decks: poolBase.source,
      asymmetric_decks: asymmetric,
      decks_a: args.decksAPath,
      decks_b: args.decksBPath,
      matchup_mode: args.matchupMode,
      host_who_mode: args.alternateHostWho ? "alternate_per_pair" : "fixed0",
      workers: numWorkers,
      rayon_num_threads: effectiveRayonThreads,
      seed: args.seed,
      games: totalGames,
      aborted,
      abort_reason: abortReason,
    },
    config: {
      decks: poolBase.source,
      deck_count: poolBase.decks.length,
      asymmetric_decks: asymmetric,
      decks_a: args.decksAPath,
      decks_b: args.decksBPath,
      matchup_mode: args.matchupMode,
      requested_games: totalRequestedGames,
      total_games: totalGames,
      num_pairs: completedPairs,
      seed: args.seed,
      rpc_timeout_ms: args.rpcTimeoutMs,
      on_error: args.onError,
      live_meta_overlay: args.liveMetaOverlay,
    },
    results: {
      a_wins: aWins,
      a_losses: aLosses,
      draws,
      a_score: aScore,
      wilson_ci_95: wilson,
      paired_score_ci_95: paired,
      elo_delta: eloDelta,
      elo_ci_95: eloCi,
      paired_elo_ci_95: pairedEloCi,
      mean_rounds: totalGames > 0 ? totalRounds / totalGames : 0.0,
    },
    seat_splits: {
      a_seat0_score: completedPairs > 0 ? aSeat0Sum / completedPairs : 0.5,
      a_seat1_score: completedPairs > 0 ? aSeat1Sum / completedPairs : 0.5,
    },
    pairs: {
      a_2_0: pairStats.a_2_0,
      split_1_1: pairStats.split_1_1,
      a_0_2: pairStats.a_0_2,
    },
    mcnemar: {
      n10: pairStats.mcnemar_n10,
      n01: pairStats.mcnemar_n01,
      p_two_sided_exact: mcnemarP,
    },
    timing: {
      moves_a: movesA,
      moves_b: movesB,
      mean_ms_per_move_a: movesA > 0 ? moveMsA / movesA : 0.0,
      mean_ms_per_move_b: movesB > 0 ? moveMsB / movesB : 0.0,
      referee_ms_per_game: totalGames > 0 ? refereeMs / totalGames : 0.0,
    },
    search_telemetry: {
      a_searches: searchesA,
      a_carryover_hit_rate: searchesA > 0 ? carryoverHitsA / searchesA : 0.0,
      a_intra_pid_tt_probes: ttProbesA,
      a_intra_pid_tt_hit_rate: ttProbesA > 0 ? ttHitsA / ttProbesA : 0.0,
      b_searches: searchesB,
      b_carryover_hit_rate: searchesB > 0 ? carryoverHitsB / searchesB : 0.0,
      b_intra_pid_tt_probes: ttProbesB,
      b_intra_pid_tt_hit_rate: ttProbesB > 0 ? ttHitsB / ttProbesB : 0.0,
    },
    calibration_a: { metric: "terminal_mc_v_pub", ...calRepA },
    calibration_b: { metric: "terminal_mc_v_pub", ...calRepB },
    errors: {
      io_errors_a: ioErrorsA,
      io_errors_b: ioErrorsB,
      timeouts_a: timeoutsA,
      timeouts_b: timeoutsB,
      crashes_a: crashesA,
      crashes_b: crashesB,
      mask_drifts_a: maskDriftsA,
      mask_drifts_b: maskDriftsB,
      shadow_missing_a: shadowMissingA,
      shadow_missing_b: shadowMissingB,
      aborted_pairs: abortedPairs,
      samples: errorSamples,
    },
    pair_details: pairDetails,
  };

  if (args.outPath) {
    fs.mkdirSync(path.dirname(args.outPath), { recursive: true });
    fs.writeFileSync(args.outPath, `${JSON.stringify(report, null, 2)}\n`);
  }

  process.stdout.write(
    [
      "============================================================",
      `DualArena (@gi-tcg/core) ${totalGames}/${totalRequestedGames} games (${completedPairs} pairs, ${wallTimeS.toFixed(1)}s)`,
      `  Decks        : ${path.basename(poolBase.source)} (${args.matchupMode}, seed=${args.seed}, workers=${numWorkers})`,
      `  Result (A)   : ${aWins}W-${aLosses}L-${draws}D | score=${(aScore * 100).toFixed(2)}% | paired95=[${(paired[0] * 100).toFixed(2)}%, ${(paired[1] * 100).toFixed(2)}%]`,
      `  Elo (A-B)    : ${eloDelta >= 0 ? "+" : ""}${eloDelta.toFixed(1)} | paired95=[${pairedEloCi[0].toFixed(1)}, ${pairedEloCi[1].toFixed(1)}] | wilson95=[${eloCi[0].toFixed(1)}, ${eloCi[1].toFixed(1)}]`,
      `  Seats (A)    : S0=${completedPairs > 0 ? ((aSeat0Sum / completedPairs) * 100).toFixed(1) : "n/a"}% | S1=${completedPairs > 0 ? ((aSeat1Sum / completedPairs) * 100).toFixed(1) : "n/a"}% | pairs=${pairStats.a_2_0}-${pairStats.split_1_1}-${pairStats.a_0_2} | McNemar p=${mcnemarP.toFixed(4)}`,
      `  Cal (A/B)    : Brier=${fmtOpt(calRepA.brier)}/${fmtOpt(calRepB.brier)} | ECE=${fmtOpt(calRepA.ece_10bin)}/${fmtOpt(calRepB.ece_10bin)} (n=${calRepA.count}/${calRepB.count})`,
      `  Drifts/Faults: drift=(${maskDriftsA},${maskDriftsB}) shadow_miss=(${shadowMissingA},${shadowMissingB}) ioErr=(${ioErrorsA},${ioErrorsB}) timeout=(${timeoutsA},${timeoutsB}) crash=(${crashesA},${crashesB}) aborted_pairs=${abortedPairs}`,
      "============================================================",
      "",
    ].join("\n"),
  );

  if (aborted || abortedPairs > 0) {
    process.exitCode = 1;
  }
}

const isEntrypoint =
  process.argv[1] !== undefined &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isEntrypoint) {
  main().catch((err) => {
    process.stderr.write(`[DualArena] FATAL: ${String(err)}\n`);
    process.exit(1);
  });
}
