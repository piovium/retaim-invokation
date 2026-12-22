// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// King-of-the-Hill ("擂台") room supervisor (native Node v26 TypeScript):
// keeps one live play.piovium.org room open.
// - Instant forfeit (R0, or R1 with rpc<=8 and opp 3 alive / HP>=24):
//   swap_forfeit by default — swaps to the opponent's deck (win_streak reset
//   to 0) so players can intentionally feed/swap decks (pass --keep-forfeit
//   to keep the current deck and preserve win_streak instead).
// - Normal WIN: keeps the current deck and increments win_streak.
// - LOSS / DRAW: swaps to the opponent's deck (win_streak reset to 0).
// - UNKNOWN outcome: keeps the current deck unchanged.
// Shows deck character names in the public room title by default (--hide-deck
// to omit them), applies jittered exponential backoff (15s->30s->60s + 0..3s) on
// no-room / 409 Conflict exits, logs extracted opponent decks to
// <runs-dir>/stolen_decks.jsonl, and picks up new checkpoints gracefully when
// <runs-dir>/current_deployed_upd.txt changes and the child receives SIGINT.

import console from "node:console";
import fs from "node:fs";
import path from "node:path";
import { spawn, type ChildProcess } from "node:child_process";
import { fileURLToPath } from "node:url";
import { extractOpponentDeckFromGameLog } from "./extract_opp_deck.ts";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");

interface CliConfig {
  slot: number;
  checkpoint: string | null;
  checkpointTemplate: string;
  tag: string | null;
  deckCode: string | null;
  deckLabel: string | null;
  serverUrl: string;
  botBin: string;
  runsDir: string;
  searchWorlds: number;
  searchSims: number;
  searchMaxActions: number;
  preset: string | null;
  precision: string | null;
  revealDeck: boolean;
  keepForfeit: boolean;
}

interface SlotDeckConfig {
  share_code: string;
  label?: string;
  win_streak?: number;
  deck_source?: "seed" | "stolen";
  deck_age_matches?: number;
  parent_room_id?: number;
  source_room?: number;
  source_opp?: string;
  updated_at?: string;
}

function printUsage(): void {
  console.log(`Usage: node ts/src/koth/koth_room.ts [OPTIONS]

Options:
  --slot <N>                   Room slot number (positive integer, default: 1)
  --checkpoint <path>          Direct checkpoint path (overrides template & current_deployed_upd.txt)
  --checkpoint-template <path> Template with {upd} placeholder (default: checkpoints/pt_bw_d384_l6_univ_u{upd}.ema.safetensors)
  --tag <str>                  Room label tag (e.g. v5-u5725; auto-derived from checkpoint if omitted)
  --deck-code <68-char>        Optional seed share code used when slot<N>_deck.json does not exist yet
  --deck-label <str>           Optional label for the seed deck (default: 种子卡组)
  --server <url>               Game server URL (default: https://play.piovium.org)
  --bin <path>                 Path to retaim-ai binary (default: <repo>/target/release/retaim-ai)
  --runs-dir <path>            State/log directory (default: <repo>/runs)
  --search-worlds <n>          SO-ISMCTS worlds (default: 32)
  --search-sims <n>            SO-ISMCTS sims per world (default: 128)
  --search-max-actions <n>     SO-ISMCTS max root actions (default: 16)
  --preset <name>              Optional preset passed through to retaim-ai bot
  --precision <f16|bf16|f32>   Optional precision override passed through to retaim-ai bot
  --hide-deck                  Omit deck character names from the public room title (default: shown)
  --reveal-deck                Include deck character names in the public room title (default)
  --keep-forfeit               Keep current deck and streak on instant forfeit (default: swap_forfeit)
  -h, --help                   Show this help message and exit`);
}

function parsePositiveInt(flag: string, raw: string | undefined): number {
  const n = Number(raw);
  if (!Number.isInteger(n) || n <= 0) {
    console.error(`Invalid value for ${flag}: ${raw ?? "(missing)"}`);
    process.exit(1);
  }
  return n;
}

function requireValue(flag: string, raw: string | undefined): string {
  if (raw === undefined || raw.length === 0) {
    console.error(`Missing value for ${flag}`);
    process.exit(1);
  }
  return raw;
}

function parseArgs(argv: readonly string[]): CliConfig {
  const cfg: CliConfig = {
    slot: 1,
    checkpoint: null,
    checkpointTemplate: path.join(
      REPO_ROOT,
      "checkpoints/pt_bw_d384_l6_univ_u{upd}.ema.safetensors",
    ),
    tag: null,
    deckCode: null,
    deckLabel: null,
    serverUrl: "https://play.piovium.org",
    botBin: path.join(REPO_ROOT, "target/release/retaim-ai"),
    runsDir: path.join(REPO_ROOT, "runs"),
    searchWorlds: 32,
    searchSims: 128,
    searchMaxActions: 16,
    preset: null,
    precision: null,
    revealDeck: true,
    keepForfeit: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    switch (arg) {
      case "-h":
      case "--help":
        printUsage();
        process.exit(0);
        break;
      case "--slot":
        cfg.slot = parsePositiveInt(arg, next);
        i++;
        break;
      case "--checkpoint":
        cfg.checkpoint = path.resolve(requireValue(arg, next));
        i++;
        break;
      case "--checkpoint-template":
        cfg.checkpointTemplate = path.resolve(requireValue(arg, next));
        i++;
        break;
      case "--tag":
        cfg.tag = requireValue(arg, next);
        i++;
        break;
      case "--deck-code":
        cfg.deckCode = requireValue(arg, next).trim();
        i++;
        break;
      case "--deck-label":
        cfg.deckLabel = requireValue(arg, next);
        i++;
        break;
      case "--server":
        cfg.serverUrl = requireValue(arg, next).replace(/\/+$/, "");
        i++;
        break;
      case "--bin":
        cfg.botBin = path.resolve(requireValue(arg, next));
        i++;
        break;
      case "--runs-dir":
        cfg.runsDir = path.resolve(requireValue(arg, next));
        i++;
        break;
      case "--search-worlds":
        cfg.searchWorlds = parsePositiveInt(arg, next);
        i++;
        break;
      case "--search-sims":
        cfg.searchSims = parsePositiveInt(arg, next);
        i++;
        break;
      case "--search-max-actions":
        cfg.searchMaxActions = parsePositiveInt(arg, next);
        i++;
        break;
      case "--preset":
        cfg.preset = requireValue(arg, next);
        i++;
        break;
      case "--precision": {
        const prec = requireValue(arg, next);
        if (prec !== "f16" && prec !== "bf16" && prec !== "f32") {
          console.error(`Invalid value for --precision: ${prec} (expected f16, bf16, or f32)`);
          process.exit(1);
        }
        cfg.precision = prec;
        i++;
        break;
      }
      case "--hide-deck":
        cfg.revealDeck = false;
        break;
      case "--reveal-deck":
        cfg.revealDeck = true;
        break;
      case "--keep-forfeit":
        cfg.keepForfeit = true;
        break;
      default:
        console.error(`Unknown option: ${arg}`);
        printUsage();
        process.exit(1);
    }
  }

  return cfg;
}

function truncateChars(str: string, maxLen: number): string {
  const chars = Array.from(str);
  return chars.length <= maxLen ? str : chars.slice(0, maxLen).join("");
}

const TITLE_QUOTE_OR_BRACKET_RE = /^[「」『』“”‘’"'（）()【】[\]《》·\s]+$/;

function cleanDeckLabel(baseLabel: string): string {
  return baseLabel.replace(/[「」『』]/g, "");
}

// Community 50-character single-glyph alias table (plus unambiguous legacy 5-char truncated prefixes).
const CHAR_SHORT_ALIASES: Readonly<Record<string, string>> = {
  迪奥娜: "猫",
  申鹤: "鹤",
  达达利亚: "公",
  珊瑚宫心海: "心",
  那维莱特: "龙",
  哥伦比娅: "少",
  迪卢克: "卢",
  阿蕾奇诺: "仆",
  菲谢尔: "皇",
  雷泽: "狼",
  伊涅芙: "机",
  菲林斯: "灯",
  枫原万叶: "万",
  流浪者: "散",
  荒泷一斗: "斗",
  纳西妲: "草",
  艾尔海森: "海",
  绮良良: "猫",
  艾梅莉埃: "调",
  菈乌玛: "鹿",
  "愚人众·冰萤术士": "萤",
  "愚人众·冰": "萤",
  女士: "女",
  "愚人众·霜役人": "霜",
  "愚人众·霜": "霜",
  "愚人众·藏镜仕女": "镜",
  "愚人众·藏": "镜",
  "深渊使徒·激流": "水",
  "深渊使徒·": "水",
  吞星之鲸: "鲸",
  圣骸角鳄: "鳄",
  无相之水: "水",
  "愚人众·火之债务处理人": "债",
  "愚人众·火": "债",
  "深渊咏者·渊火": "渊",
  "深渊咏者·渊": "渊",
  "镀金旅团·炽沙叙事人": "炽",
  "镀金旅团·炽": "炽",
  铁甲熔火帝皇: "蟹",
  铁甲熔火帝: "蟹",
  蚀灭的源焰之主: "火",
  蚀灭的源焰: "火",
  无相之雷: "拳",
  雷音权现: "权",
  千年珍珠骏麟: "马",
  千年珍珠骏: "马",
  "愚人众·雷萤术士": "萤",
  "愚人众·雷": "萤",
  圣骸毒蝎: "蝎",
  "深渊咏者·紫电": "雷",
  "深渊咏者·紫": "雷",
  魔偶剑鬼: "剑",
  特瓦林: "风",
  圣骸飞蛇: "蛇",
  "黑蛇骑士·斩风之剑": "斩",
  若陀龙王: "龙",
  黄金王兽: "狗",
  "黑蛇骑士·摧岩之钺": "摧",
  翠翎恐蕈: "鸡",
  "阿佩普的绿洲守望者": "龙",
  "阿佩普的绿": "龙",
  "镀金旅团·叶轮舞者": "叶",
  "镀金旅团·叶": "叶",
  贪食匿叶龙山王: "山",
  贪食匿叶龙: "山",
  圣骸牙兽: "虎",
  神里绫华: "绫",
  神里绫人: "人",
  胡桃: "桃",
  八重神子: "神",
  丽莎: "莎",
  砂糖: "糖",
  伊法: "法",
  法尔伽: "团",
  希诺宁: "宁",
  无相之冰: "冰",
  水形幻人: "幻",
  金焰绒翼龙暴君: "暴",
  金焰绒翼龙: "暴",
};

function shortDeckTag(baseLabel: string): string {
  const parts = baseLabel
    .split("/")
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length >= 2) {
    return parts
      .map((p) => {
        const clean = cleanDeckLabel(p);
        const alias = CHAR_SHORT_ALIASES[clean];
        if (alias) return alias;
        const chars = Array.from(clean);
        return chars.find((ch) => !TITLE_QUOTE_OR_BRACKET_RE.test(ch)) ?? chars[0] ?? "";
      })
      .join("");
  }
  const cleanSingle = cleanDeckLabel(baseLabel.trim());
  const singleAlias = CHAR_SHORT_ALIASES[cleanSingle];
  if (singleAlias) return singleAlias;
  const cleaned = cleanSingle.replace(/[「」『』“”‘’"'（）()【】[\]《》]/g, "");
  return truncateChars(cleaned, 3);
}

const BACKOFF_BASE_MS = 15_000;
const BACKOFF_MAX_MS = 60_000;
const BACKOFF_JITTER_MS = 3_000;
const HEALTHY_SESSION_MS = 60_000;

function findGameLogForRoom(
  matchesDir: string,
  roomId: string | null,
  startedAtMs: number,
): string | null {
  if (!roomId || !fs.existsSync(matchesDir)) return null;
  const suffix = `_room${roomId}.json`;
  const candidates = fs
    .readdirSync(matchesDir)
    .filter((f) => f.endsWith(suffix))
    .map((f) => {
      const full = path.join(matchesDir, f);
      return { full, mtimeMs: fs.statSync(full).mtimeMs };
    })
    .filter((x) => x.mtimeMs >= startedAtMs - 2000)
    .sort((a, b) => b.mtimeMs - a.mtimeMs);
  return candidates[0]?.full ?? null;
}

function readSlotDeck(slotPath: string): SlotDeckConfig {
  return JSON.parse(fs.readFileSync(slotPath, "utf8")) as SlotDeckConfig;
}

function writeJsonAtomic(filePath: string, data: SlotDeckConfig): void {
  const tmp = `${filePath}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n");
  fs.renameSync(tmp, filePath);
}

function resolveCheckpointAndTag(
  cfg: CliConfig,
  updPath: string,
): { ckpt: string; tag: string; updNum: number | null } {
  if (cfg.checkpoint) {
    const match = path.basename(cfg.checkpoint).match(/u(\d+)/);
    const updNum = match && match[1] ? Number(match[1]) : null;
    const tag = cfg.tag ?? (updNum !== null ? `v5-u${updNum}` : "v5");
    return { ckpt: cfg.checkpoint, tag, updNum };
  }
  if (!fs.existsSync(updPath)) {
    throw new Error(
      `Neither --checkpoint nor ${updPath} exists. Pass --checkpoint <path> or create current_deployed_upd.txt.`,
    );
  }
  const upd = fs.readFileSync(updPath, "utf8").trim();
  const ckpt = cfg.checkpointTemplate.replaceAll("{upd}", upd);
  const parsedUpd = /^\d+$/.test(upd) ? Number(upd) : null;
  const tag = cfg.tag ?? `v5-u${upd}`;
  return { ckpt, tag, updNum: parsedUpd };
}

function ensureSeedDeck(cfg: CliConfig, slotDeckPath: string): void {
  if (fs.existsSync(slotDeckPath)) return;
  if (!cfg.deckCode) {
    console.error(
      `Missing ${slotDeckPath} and no --deck-code provided. Pass --deck-code <68-char> [--deck-label <str>] to seed slot ${cfg.slot}.`,
    );
    process.exit(1);
  }
  writeJsonAtomic(slotDeckPath, {
    share_code: cfg.deckCode,
    label: cfg.deckLabel ?? "种子卡组",
    win_streak: 0,
    deck_source: "seed",
    deck_age_matches: 0,
    updated_at: new Date().toISOString(),
  });
}

const cfg = parseArgs(process.argv.slice(2));
const matchesDir = path.join(cfg.runsDir, "matches");
const slotDeckPath = path.join(cfg.runsDir, `slot${cfg.slot}_deck.json`);
const pidPath = path.join(cfg.runsDir, `bot_room${cfg.slot}.pid`);
const logPath = path.join(cfg.runsDir, `bot_room${cfg.slot}.log`);
const updPath = path.join(cfg.runsDir, "current_deployed_upd.txt");
const stolenPath = path.join(cfg.runsDir, "stolen_decks.jsonl");

fs.mkdirSync(matchesDir, { recursive: true });
ensureSeedDeck(cfg, slotDeckPath);

let stopping = false;
let activeChild: ChildProcess | null = null;
const stopController = new AbortController();
for (const sig of ["SIGTERM", "SIGINT"] as const) {
  process.on(sig, () => {
    stopping = true;
    stopController.abort();
    if (activeChild && !activeChild.killed) {
      activeChild.kill("SIGINT");
    }
  });
}

function sleep(ms: number): Promise<void> {
  if (stopping || ms <= 0) return Promise.resolve();
  return new Promise((resolve) => {
    const onAbort = (): void => {
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(() => {
      stopController.signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    stopController.signal.addEventListener("abort", onAbort, { once: true });
  });
}

const logStream = fs.createWriteStream(logPath, { flags: "a" });
function log(line: string): void {
  const ts = new Date().toISOString();
  const msg = `[${ts}] [slot${cfg.slot}] ${line}\n`;
  logStream.write(msg);
  process.stdout.write(msg);
}

async function waitForServer(): Promise<boolean> {
  while (!stopping) {
    try {
      await fetch(`${cfg.serverUrl}/api/rooms`, {
        signal: AbortSignal.any([AbortSignal.timeout(5000), stopController.signal]),
      });
      return true;
    } catch (err) {
      if (stopping) return false;
      const msg = err instanceof Error ? err.message : String(err);
      log(`Server unreachable (${msg}); retrying in 15s (zero GPU churn)...`);
      await sleep(15_000);
    }
  }
  return false;
}

log("King-of-the-Hill room supervisor (TypeScript) started.");

let noRoomBackoffAttempts = 0;

while (!stopping) {
  if (!(await waitForServer())) break;
  const { ckpt, tag, updNum } = resolveCheckpointAndTag(cfg, updPath);
  const deck = readSlotDeck(slotDeckPath);
  const baseLabel = cleanDeckLabel((deck.label || "通用").replace(/^克隆:/, ""));
  const streak = Math.max(0, Math.floor(deck.win_streak ?? 0));
  const compactTag = tag.replace(/[-\s]+/g, "");
  const prefix = streak >= 1 ? `#${cfg.slot}🔥${streak}` : `#${cfg.slot}`;
  const rawRoomName = cfg.revealDeck
    ? `${prefix}${shortDeckTag(baseLabel)}${compactTag}`
    : `${prefix}${compactTag}`;
  const roomName = truncateChars(rawRoomName, 60);

  const args = [
    "bot",
    "--server", cfg.serverUrl,
    "--name", roomName,
    "--deck-code", deck.share_code,
    "--checkpoint", ckpt,
    "--search-worlds", String(cfg.searchWorlds),
    "--search-sims", String(cfg.searchSims),
    "--search-max-actions", String(cfg.searchMaxActions),
    "--log-dir", matchesDir,
  ];
  if (cfg.preset) {
    args.push("--preset", cfg.preset);
  }
  if (cfg.precision) {
    args.push("--precision", cfg.precision);
  }

  log(
    `Spawning: ${roomName} (ckpt=${path.basename(ckpt)}, label=${baseLabel}, streak=${streak}, reveal_deck=${cfg.revealDeck}, deck=${deck.share_code})`,
  );
  const startedAtMs = Date.now();

  const { exitCode, createdRoomId, sawConflict409 } = await new Promise<{
    exitCode: number;
    createdRoomId: string | null;
    sawConflict409: boolean;
  }>((resolve) => {
    let roomId: string | null = null;
    let conflict409 = false;
    let outputTail = "";
    const child = spawn(cfg.botBin, args, {
      cwd: REPO_ROOT,
      stdio: ["ignore", "pipe", "pipe"],
    });
    activeChild = child;
    if (child.pid !== undefined) {
      fs.writeFileSync(pidPath, `${child.pid}\n`);
    }

    const onChunk = (chunk: Buffer): void => {
      const text = chunk.toString("utf8");
      logStream.write(text);
      const combined = outputTail + text;
      outputTail = combined.slice(-128);
      if (!roomId) {
        const m = text.match(/created room (\d+)/);
        if (m && m[1]) {
          roomId = m[1];
          log(`Live room active: #${roomId} (${roomName})`);
        }
      }
      if (/409\s*Conflict|HTTP\s+409|status[:=\s]+409/i.test(combined)) {
        conflict409 = true;
      }
    };
    child.stdout?.on("data", onChunk);
    child.stderr?.on("data", onChunk);
    child.on("close", (code, signal) => {
      activeChild = null;
      log(`Child exited (code=${code}, signal=${signal}, room=${roomId ?? "none"})`);
      resolve({ exitCode: code ?? 1, createdRoomId: roomId, sawConflict409: conflict409 });
    });
    child.on("error", (err) => {
      activeChild = null;
      log(`Child spawn error: ${err.message}`);
      resolve({ exitCode: 1, createdRoomId: roomId, sawConflict409: conflict409 });
    });
  });

  // Always check for a finished gameLog (works for normal finish AND instant forfeit/concede!)
  let gameLogFound = false;
  if (createdRoomId) {
    const gameLog = findGameLogForRoom(matchesDir, createdRoomId, startedAtMs);
    if (gameLog) {
      gameLogFound = true;
      const thinkPath = gameLog.replace(/\.json$/, ".think.jsonl");
      try {
        const extracted = extractOpponentDeckFromGameLog(
          gameLog,
          fs.existsSync(thinkPath) ? thinkPath : null,
          roomName,
        );
        const nowIso = new Date().toISOString();
        let decision: "keep_forfeit" | "swap_forfeit" | "keep_win" | "swap_loss" | "keep_unknown";
        let swapped = false;
        let resultingStreak = streak;

        const decisionSource: "seed" | "stolen" = deck.deck_source ?? "seed";
        const prevAge = Math.max(0, Math.floor(deck.deck_age_matches ?? 0));
        let resultingAge = prevAge;
        if (extracted.is_instant_forfeit) {
          if (cfg.keepForfeit) {
            decision = "keep_forfeit";
            swapped = false;
            resultingStreak = streak;
            resultingAge = prevAge;
          } else {
            decision = "swap_forfeit";
            swapped = true;
            resultingStreak = 0;
            resultingAge = 0;
            writeJsonAtomic(slotDeckPath, {
              share_code: extracted.share_code,
              label: extracted.label,
              win_streak: 0,
              deck_source: "stolen",
              deck_age_matches: 0,
              parent_room_id: Number(createdRoomId),
              source_room: Number(createdRoomId),
              source_opp: extracted.opp_name,
              updated_at: nowIso,
            });
          }
        } else if (extracted.outcome === "WIN") {
          decision = "keep_win";
          swapped = false;
          resultingStreak = streak + 1;
          resultingAge = prevAge + 1;
          writeJsonAtomic(slotDeckPath, {
            ...deck,
            label: baseLabel,
            win_streak: resultingStreak,
            deck_source: decisionSource,
            deck_age_matches: resultingAge,
            updated_at: nowIso,
          });
        } else if (extracted.outcome === "LOSS" || extracted.outcome === "DRAW") {
          decision = "swap_loss";
          swapped = true;
          resultingStreak = 0;
          resultingAge = 0;
          writeJsonAtomic(slotDeckPath, {
            share_code: extracted.share_code,
            label: extracted.label,
            win_streak: 0,
            deck_source: "stolen",
            deck_age_matches: 0,
            parent_room_id: Number(createdRoomId),
            source_room: Number(createdRoomId),
            source_opp: extracted.opp_name,
            updated_at: nowIso,
          });
        } else {
          decision = "keep_unknown";
          swapped = false;
          resultingAge = prevAge + 1;
        }

        fs.appendFileSync(
          stolenPath,
          JSON.stringify({
            ts: nowIso,
            slot: cfg.slot,
            room_id: Number(createdRoomId),
            parent_room_id: deck.parent_room_id ?? null,
            deck_source: decisionSource,
            deck_age_matches: prevAge,
            opp_name: extracted.opp_name,
            label: extracted.label,
            characters: extracted.characters,
            share_code: extracted.share_code,
            checkpoint_upd: updNum,
            game_log: path.basename(gameLog),
            outcome: extracted.outcome,
            final_round: extracted.final_round,
            rpc_count: extracted.rpc_count,
            is_instant_forfeit: extracted.is_instant_forfeit,
            swapped,
            decision,
            win_streak: resultingStreak,
          }) + "\n",
        );

        if (decision === "keep_forfeit") {
          log(
            `Instant forfeit (R${extracted.final_round}, rpc=${extracted.rpc_count}, opp=${extracted.opp_alive_count}c/${extracted.opp_total_hp}hp) from ${extracted.opp_name} -> keep_forfeit, keeping ${baseLabel} (streak=${resultingStreak})`,
          );
        } else if (decision === "keep_win") {
          log(
            `Defended title (WIN R${extracted.final_round}, rpc=${extracted.rpc_count}, streak=${resultingStreak}) vs ${extracted.opp_name} (${extracted.label}) -> keeping ${baseLabel}`,
          );
        } else if (decision === "swap_loss") {
          log(
            `Dethroned (${extracted.outcome} R${extracted.final_round}, rpc=${extracted.rpc_count}) by ${extracted.opp_name} -> swapped to ${extracted.label} (${extracted.share_code})`,
          );
        } else {
          log(
            `Unknown outcome (R${extracted.final_round}, rpc=${extracted.rpc_count}) vs ${extracted.opp_name} -> keeping ${baseLabel}`,
          );
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        log(`Deck extraction skipped/failed for ${path.basename(gameLog)}: ${msg}`);
      }
    }
  }

  if (stopping) break;

  const sessionDurationMs = Date.now() - startedAtMs;
  const healthySession =
    createdRoomId !== null &&
    (gameLogFound || (!sawConflict409 && exitCode === 0 && sessionDurationMs >= HEALTHY_SESSION_MS));
  const hadRoomFailure = createdRoomId === null || (sawConflict409 && !gameLogFound && exitCode !== 0);

  if (healthySession) {
    noRoomBackoffAttempts = 0;
    await sleep(exitCode === 0 ? 1500 : 3000);
  } else if (hadRoomFailure) {
    const exponent = Math.min(noRoomBackoffAttempts, 2); // 15s -> 30s -> 60s cap
    const baseDelayMs = Math.min(BACKOFF_BASE_MS * 2 ** exponent, BACKOFF_MAX_MS);
    const jitterMs = Math.floor(Math.random() * (BACKOFF_JITTER_MS + 1));
    const delayMs = baseDelayMs + jitterMs;
    noRoomBackoffAttempts += 1;
    const reason = sawConflict409 ? "409 Conflict" : "no room created";
    log(
      `Backing off ${(delayMs / 1000).toFixed(1)}s (${reason}, attempt=${noRoomBackoffAttempts}, exit=${exitCode})`,
    );
    await sleep(delayMs);
  } else {
    await sleep(exitCode === 0 ? 1500 : 3000);
  }
}
log("King-of-the-Hill room supervisor exited cleanly.");
logStream.end();
