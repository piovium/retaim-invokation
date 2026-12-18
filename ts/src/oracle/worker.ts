// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { pathToFileURL } from "node:url";
import type {
  Game as GameClass,
  GameData,
  GameState,
  InsufficientDiceBehavior,
  Version,
} from "@gi-tcg/core";
import type {
  Action,
  ActionValidity as ActionValidityEnum,
  PbDiceType,
  RpcMethod,
  RpcRequest,
  RpcResponse,
  RpcResponsePayloadOf,
} from "@gi-tcg/typings";
import {
  canonicalizeAction,
  serializeCanonicalState,
  type CanonicalAction,
  type CanonicalTarget,
  type PendingRpc,
  type PlayerIndex,
} from "../canonical.ts";

function resolveDefaultGiRepo(): string {
  const submodule = path.resolve(
    import.meta.dirname,
    "../../../vendor/genius-invokation",
  );
  if (fs.existsSync(path.join(submodule, "packages/core/dist/index.js"))) {
    return submodule;
  }
  return path.resolve(import.meta.dirname, "../../../../genius-invokation");
}

function parseGiRepoArg(argv: readonly string[]): string {
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === "--gi-repo" && i + 1 < argv.length) {
      return path.resolve(argv[i + 1]!);
    }
    if (arg.startsWith("--gi-repo=")) {
      return path.resolve(arg.slice("--gi-repo=".length));
    }
    if (!arg.startsWith("-")) {
      return path.resolve(arg);
    }
  }
  return path.resolve(
    process.env.GI_REPO || process.env.GI_REPO_DIR || resolveDefaultGiRepo(),
  );
}

const giRepo = parseGiRepoArg(process.argv.slice(2));

const coreMod = (await import(
  pathToFileURL(path.join(giRepo, "packages/core/dist/index.js")).href
)) as {
  Game: typeof GameClass;
  ActionValidity: typeof ActionValidityEnum;
  setAsyncContext: (enabled: boolean) => Promise<void>;
};
const dataMod = (await import(
  pathToFileURL(path.join(giRepo, "packages/data/dist/index.js")).href
)) as { default: (version?: Version) => GameData };
const typingsMod = (await import(
  pathToFileURL(path.join(giRepo, "packages/typings/dist/index.js")).href
)) as {
  createRpcResponse: <const M extends RpcMethod>(
    method: M,
    value: RpcResponsePayloadOf<M>,
  ) => RpcResponse;
};

const { Game, ActionValidity, setAsyncContext } = coreMod;
const { createRpcResponse } = typingsMod;

await setAsyncContext(true);
const officialData = dataMod.default();

export type SessionMode = "strict" | "compat";

export interface StartRequest {
  readonly cmd: "start";
  readonly mode?: SessionMode;
  readonly p0_chars: number[];
  readonly p1_chars: number[];
  readonly p0_cards: number[];
  readonly p1_cards: number[];
  readonly always_omni?: boolean | readonly [boolean, boolean];
  readonly allow_tuning_any_dice?: boolean | readonly [boolean, boolean];
  readonly no_shuffle?: boolean;
  readonly seed?: number;
  readonly host_who?: PlayerIndex;
  readonly unexpected_insufficient_dice?: InsufficientDiceBehavior;
  readonly random_element_includes_omni?: boolean;
  readonly p0_energy?: readonly number[];
  readonly p1_energy?: readonly number[];
  readonly p0_aura?: readonly number[];
  readonly p1_aura?: readonly number[];
  readonly p0_hp?: readonly (number | null)[];
  readonly p1_hp?: readonly (number | null)[];
}

export interface StepActionInput {
  readonly kind: string;
  readonly index?: number;
  readonly chosen_action_index?: number;
  readonly slot?: number;
  readonly chosen_slot?: number;
  readonly target_slot?: number;
  readonly skill_slot?: number;
  readonly skill_id?: number;
  readonly skill_def_id?: number;
  readonly source?: "innate" | "technique";
  readonly caller_def_id?: number;
  readonly hand_idx?: number;
  readonly card_id?: number;
  readonly card_def_id?: number;
  readonly targets?: readonly CanonicalTarget[];
  readonly used_dice?: readonly number[];
  readonly removed_hand_indices?: readonly number[];
  readonly indices?: readonly number[];
  readonly dice_to_reroll?: readonly number[];
  readonly selected_def_id?: number;
  readonly selected_index?: number;
  readonly selected_idx?: number;
}

export type WorkerCommand =
  | StartRequest
  | { readonly cmd: "step"; readonly action: StepActionInput }
  | { readonly cmd: "state" }
  | { readonly cmd: "ping" }
  | { readonly cmd: "quit" };

interface AwaitingRpc extends PendingRpc {
  readonly resolve: (response: RpcResponse) => void;
}

function normalizePerPlayerFlag(
  value: boolean | readonly [boolean, boolean] | undefined,
  fallback: boolean,
): readonly [boolean, boolean] {
  if (typeof value === "undefined") {
    return [fallback, fallback];
  }
  if (Array.isArray(value)) {
    return [Boolean(value[0]), Boolean(value[1])];
  }
  return [Boolean(value), Boolean(value)];
}

function targetsEqual(
  actual: readonly CanonicalTarget[],
  expected: readonly CanonicalTarget[],
): boolean {
  if (actual.length !== expected.length) {
    return false;
  }
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i]!;
    const e = expected[i]!;
    if (a.area !== e.area || a.slot !== e.slot) {
      return false;
    }
    if (
      typeof e.entity_slot === "number" &&
      a.entity_slot !== e.entity_slot
    ) {
      return false;
    }
    if (typeof e.def_id === "number" && e.def_id > 0 && a.def_id !== e.def_id) {
      return false;
    }
  }
  return true;
}

class OracleSession {
  readonly mode: SessionMode;
  readonly game: GameClass;
  private awaitingQueue: AwaitingRpc[] = [];
  private pendingWake: (() => void) | null = null;
  private ended = false;
  private winner: PlayerIndex | null = null;
  private error: string | null = null;
  private hadSubprompt = false;

  constructor(req: StartRequest) {
    this.mode = req.mode === "strict" ? "strict" : "compat";
    const alwaysOmni = normalizePerPlayerFlag(req.always_omni, true);
    const allowTuningAnyDice = normalizePerPlayerFlag(
      req.allow_tuning_any_dice,
      false,
    );
    const noShuffle = req.no_shuffle ?? true;
    const seed = req.seed ?? 42;
    const hostWho = req.host_who ?? 0;

    const initState = Game.createInitialState({
      decks: [
        { characters: req.p0_chars, cards: req.p0_cards, noShuffle },
        { characters: req.p1_chars, cards: req.p1_cards, noShuffle },
      ],
      data: officialData,
      randomSeed: seed,
      hostWho,
      unexpectedInsufficientDice:
        req.unexpected_insufficient_dice ?? "skipConsume",
      randomElementIncludesOmni: req.random_element_includes_omni ?? false,
    });

    applyInitialOverrides(initState, req);

    this.game = new Game(initState, { errorLevel: "strict" });
    this.game.onIoError = (err) => {
      this.error = String(err);
    };

    for (const who of [0, 1] as const) {
      const player = this.game.players[who];
      player.config = {
        allowTuningAnyDice: allowTuningAnyDice[who],
        alwaysOmni: alwaysOmni[who],
      };
      player.io.rpc = async (rpc: RpcRequest): Promise<RpcResponse> => {
        const request = rpc.request;
        if (!request) {
          throw new Error("Received empty RPC request");
        }

        if (this.mode === "compat") {
          if (request.$case === "switchHands") {
            return createRpcResponse("switchHands", { removedHandIds: [] });
          }
          if (request.$case === "rerollDice") {
            return createRpcResponse("rerollDice", { diceToReroll: [] });
          }
          if (request.$case === "selectOption") {
            this.hadSubprompt = true;
            return createRpcResponse("selectOption", { selectedIndex: 0 });
          }
          if (request.$case === "selectCard") {
            this.hadSubprompt = true;
            const cands = request.value.candidateDefinitionIds;
            const chosen = cands.includes(321032) ? 321032 : (cands[0] ?? 0);
            return createRpcResponse("selectCard", {
              selectedDefinitionId: chosen,
            });
          }
          if (
            request.$case === "chooseActive" &&
            this.game.state.phase === "initActives"
          ) {
            const firstCharId = this.game.state.players[who].characters[0]!.id;
            return createRpcResponse("chooseActive", {
              activeCharacterId: firstCharId,
            });
          }
        }

        return await new Promise<RpcResponse>((resolve) => {
          this.awaitingQueue.push({ who, request, resolve });
          this.wake();
        });
      };
    }

    void this.game
      .start()
      .then((winner) => {
        this.ended = true;
        this.winner = winner;
        this.wake();
      })
      .catch((err) => {
        this.ended = true;
        this.error = String(err);
        this.wake();
      });
  }

  private wake(): void {
    if (this.pendingWake) {
      const fn = this.pendingWake;
      this.pendingWake = null;
      fn();
    }
  }

  private currentAwaiting(): AwaitingRpc | null {
    return this.awaitingQueue[0] ?? null;
  }

  async waitUntilReady(): Promise<void> {
    while (this.awaitingQueue.length === 0 && !this.ended) {
      await new Promise<void>((resolve) => {
        this.pendingWake = resolve;
      });
    }
    // Drain microtasks so concurrent RPC setup mutations (e.g. both players' rollPhase dice)
    // settle into `this.game.state` before snapshotting.
    await new Promise<void>((resolve) => setImmediate(resolve));
  }

  async step(act: StepActionInput): Promise<void> {
    this.hadSubprompt = false;
    const awaiting = this.awaitingQueue.shift();
    if (this.ended || !awaiting) {
      throw new Error("Game is not awaiting an RPC");
    }

    const { who, request, resolve } = awaiting;
    const pState = this.game.state.players[who];
    let resp: RpcResponse;

    try {
      resp = this.buildRpcResponse(who, pState, request, act);
    } catch (err) {
      // Put the awaiting RPC back at the front so the session remains recoverable after a bad input.
      this.awaitingQueue.unshift(awaiting);
      throw err;
    }

    resolve(resp);
    await this.waitUntilReady();
  }

  private buildRpcResponse(
    who: PlayerIndex,
    pState: GameState["players"][PlayerIndex],
    request: PendingRpc["request"],
    act: StepActionInput,
  ): RpcResponse {
    switch (request.$case) {
      case "switchHands": {
        if (act.kind !== "switch_hands" && act.kind !== "switchHands") {
          throw new Error(`Expected switch_hands, got ${act.kind}`);
        }
        const indices = act.removed_hand_indices ?? act.indices ?? [];
        const removedHandIds = indices.map((idx) => {
          const card = pState.hands[idx];
          if (!card) {
            throw new Error(`Hand index ${idx} out of range`);
          }
          return card.id;
        });
        return createRpcResponse("switchHands", { removedHandIds });
      }
      case "rerollDice": {
        if (act.kind !== "reroll_dice" && act.kind !== "rerollDice") {
          throw new Error(`Expected reroll_dice, got ${act.kind}`);
        }
        const diceToReroll = (act.dice_to_reroll ?? []).map(
          (d) => d as PbDiceType,
        );
        return createRpcResponse("rerollDice", { diceToReroll });
      }
      case "chooseActive": {
        if (act.kind !== "choose_active" && act.kind !== "chooseActive") {
          throw new Error(`Expected choose_active, got ${act.kind}`);
        }
        const slot = act.chosen_slot ?? act.slot;
        if (typeof slot !== "number") {
          throw new Error("choose_active requires slot or chosen_slot");
        }
        const ch = pState.characters[slot];
        if (!ch) {
          throw new Error(`Character slot ${slot} out of range`);
        }
        return createRpcResponse("chooseActive", { activeCharacterId: ch.id });
      }
      case "selectCard": {
        if (act.kind !== "select_card" && act.kind !== "selectCard") {
          throw new Error(`Expected select_card, got ${act.kind}`);
        }
        const selectedDefinitionId = act.selected_def_id ?? act.card_id;
        if (typeof selectedDefinitionId !== "number") {
          throw new Error("select_card requires selected_def_id or card_id");
        }
        return createRpcResponse("selectCard", { selectedDefinitionId });
      }
      case "selectOption": {
        if (act.kind !== "select_option" && act.kind !== "selectOption") {
          throw new Error(`Expected select_option, got ${act.kind}`);
        }
        const selectedIndex = act.selected_index ?? act.selected_idx;
        if (typeof selectedIndex !== "number") {
          throw new Error(
            "select_option requires selected_index or selected_idx",
          );
        }
        return createRpcResponse("selectOption", { selectedIndex });
      }
      case "action": {
        const actions = request.value.action;
        const idx = this.findMatchingActionIndex(who, actions, act);
        if (idx === -1) {
          throw new Error(
            `Action ${JSON.stringify(act)} is NOT legal in TS (actor=${who})`,
          );
        }
        const chosen = actions[idx]!;
        const usedDice = act.used_dice
          ? act.used_dice.map((d) => d as PbDiceType)
          : chosen.autoSelectedDice;
        return createRpcResponse("action", {
          chosenActionIndex: idx,
          usedDice,
        });
      }
    }
  }

  private findMatchingActionIndex(
    who: PlayerIndex,
    actions: readonly Action[],
    act: StepActionInput,
  ): number {
    if (act.kind === "action_index") {
      const idx = act.chosen_action_index ?? act.index ?? -1;
      const candidate = actions[idx];
      return candidate && candidate.validity === ActionValidity.VALID
        ? idx
        : -1;
    }

    const st = this.game.state;
    const pState = st.players[who];
    const oppState = st.players[(1 - who) as PlayerIndex];

    const normalizedKind = normalizeActionKind(act.kind);
    if (!normalizedKind) {
      return -1;
    }

    return actions.findIndex((raw) => {
      if (raw.validity !== ActionValidity.VALID || !raw.action) {
        return false;
      }
      const canon = canonicalizeAction(st, who, raw);
      if (!canon || canon.kind !== normalizedKind) {
        return false;
      }
      return matchesCanonicalAction(canon, raw, pState, oppState, act);
    });
  }

  snapshot(): Record<string, unknown> {
    const awaiting = this.ended ? null : this.currentAwaiting();
    const canonical = serializeCanonicalState(
      this.game,
      awaiting ? { who: awaiting.who, request: awaiting.request } : null,
    );

    if (this.mode === "strict") {
      return {
        ok: this.error === null,
        error: this.error,
        had_subprompt: this.hadSubprompt,
        state: canonical,
      };
    }

    return {
      ...buildCompatSnapshot(
        this.game.state,
        awaiting,
        this.ended,
        this.winner,
        this.error,
        this.hadSubprompt,
      ),
      state: canonical,
    };
  }
}

function normalizeActionKind(kind: string): CanonicalAction["kind"] | null {
  switch (kind) {
    case "declare_end":
    case "declareEnd":
      return "declare_end";
    case "switch_active":
    case "switchActive":
      return "switch_active";
    case "use_skill":
    case "useSkill":
      return "use_skill";
    case "play_card":
    case "playCard":
      return "play_card";
    case "elemental_tuning":
    case "elementalTuning":
      return "elemental_tuning";
    default:
      return null;
  }
}

function matchesCanonicalAction(
  canon: CanonicalAction,
  raw: Action,
  pState: GameState["players"][PlayerIndex],
  oppState: GameState["players"][PlayerIndex],
  act: StepActionInput,
): boolean {
  switch (canon.kind) {
    case "declare_end":
      return true;
    case "switch_active": {
      const targetSlot = act.target_slot ?? act.slot;
      return typeof targetSlot === "number" && canon.target_slot === targetSlot;
    }
    case "use_skill": {
      const wantedDefId = act.skill_def_id ?? act.skill_id;
      if (typeof wantedDefId === "number" && canon.skill_def_id !== wantedDefId) {
        return false;
      }
      if (act.source && canon.source !== act.source) {
        return false;
      }
      if (
        typeof act.caller_def_id === "number" &&
        canon.caller_def_id !== act.caller_def_id
      ) {
        return false;
      }
      const wantedSlot = act.skill_slot ?? act.slot;
      if (
        typeof wantedSlot === "number" &&
        typeof wantedDefId !== "number" &&
        canon.skill_slot !== wantedSlot
      ) {
        return false;
      }
      if (act.targets) {
        return targetsEqual(canon.targets, act.targets);
      }
      if (typeof act.target_slot === "number") {
        if (act.target_slot === 0) {
          return canon.targets.length === 0;
        }
        return (
          canon.targets.length === 1 &&
          canon.targets[0]!.slot === act.target_slot - 1
        );
      }
      return true;
    }
    case "play_card": {
      if (typeof act.hand_idx === "number" && canon.hand_idx !== act.hand_idx) {
        return false;
      }
      const wantedCardId = act.card_def_id ?? act.card_id;
      if (
        typeof wantedCardId === "number" &&
        typeof act.hand_idx !== "number" &&
        canon.card_def_id !== wantedCardId
      ) {
        return false;
      }
      if (act.targets) {
        return targetsEqual(canon.targets, act.targets);
      }
      if (typeof act.target_slot === "number") {
        const tids =
          raw.action?.$case === "playCard" ? raw.action.value.targetIds : [];
        if (act.target_slot === 0) {
          if (tids.length === 0) {
            return true;
          }
          if (tids.length === 1) {
            const isCharTarget =
              pState.characters.some((ch) => ch.id === tids[0]) ||
              oppState.characters.some((ch) => ch.id === tids[0]);
            return !isCharTarget;
          }
          return false;
        }
        if (tids.length !== 1) {
          return false;
        }
        const slot = act.target_slot - 1;
        return (
          tids[0] === pState.characters[slot]?.id ||
          tids[0] === oppState.characters[slot]?.id
        );
      }
      return true;
    }
    case "elemental_tuning": {
      if (typeof act.hand_idx === "number") {
        return canon.hand_idx === act.hand_idx;
      }
      const wantedCardId = act.card_def_id ?? act.card_id;
      if (typeof wantedCardId === "number") {
        return canon.card_def_id === wantedCardId;
      }
      return false;
    }
  }
}

function applyInitialOverrides(initState: GameState, req: StartRequest): void {
  const applyPlayerOverrides = (
    who: PlayerIndex,
    energy?: readonly number[],
    aura?: readonly number[],
    hp?: readonly (number | null)[],
  ) => {
    const chars = initState.players[who].characters;
    for (let i = 0; i < chars.length; i++) {
      const vars = chars[i]!.variables as Record<string, number>;
      if (energy && typeof energy[i] === "number") {
        vars.energy = energy[i]!;
      }
      if (aura && typeof aura[i] === "number") {
        vars.aura = aura[i]!;
      }
      if (hp && typeof hp[i] === "number") {
        vars.health = hp[i]!;
        vars.alive = hp[i]! > 0 ? 1 : 0;
      }
    }
  };
  applyPlayerOverrides(0, req.p0_energy, req.p0_aura, req.p0_hp);
  applyPlayerOverrides(1, req.p1_energy, req.p1_aura, req.p1_hp);
}

function buildCompatSnapshot(
  st: GameState,
  awaiting: AwaitingRpc | null,
  ended: boolean,
  winner: PlayerIndex | null,
  error: string | null,
  hadSubprompt: boolean,
): Record<string, unknown> {
  const players = ([0, 1] as const).map((who) => {
    const p = st.players[who];
    const activeIdx = p.characters.findIndex(
      (c) => c.id === p.activeCharacterId,
    );
    return {
      active_idx: activeIdx < 0 ? 0 : activeIdx,
      declared_end: Boolean(p.declaredEnd),
      legend_used: Boolean(p.legendUsed),
      dice: [...p.dice],
      hands: p.hands.map((h) => h.definition.id),
      pile: p.pile.map((c) => c.definition.id),
      hand_cost_deltas: p.hands.map((h) => {
        let delta = 0;
        for (const e of h.attachments) {
          if (e.definition.id === 202) {
            delta -= e.variables.layer ?? 1;
          } else if (e.definition.id === 201) {
            delta += e.variables.layer ?? 1;
          }
        }
        return delta;
      }),
      hand_conductive: p.hands.map((h) => {
        let layers = 0;
        for (const e of h.attachments) {
          if (e.definition.id === 204) {
            layers += e.variables.layer ?? 1;
          }
        }
        return layers;
      }),
      hand_no_tuning: p.hands.map((h) => {
        if (h.definition.disableTuning) {
          return true;
        }
        return h.attachments.some((e) => e.definition.id === 207);
      }),
      supports: p.supports.map((s) => ({
        id: s.definition.id,
        usage: s.variables.usage ?? 0,
      })),
      summons: p.summons.map((s) => ({
        id: s.definition.id,
        usage: s.variables.usage ?? 0,
      })),
      combat_statuses: p.combatStatuses.map((s) => ({
        id: s.definition.id,
        usage: s.variables.usage ?? 0,
      })),
      characters: p.characters.map((c) => ({
        id: c.definition.id,
        hp: c.variables.health,
        max_hp: c.variables.maxHealth,
        alive: c.variables.alive === 1,
        energy: c.variables.energy,
        max_energy: c.variables.maxEnergy,
        aura: c.variables.aura,
      })),
    };
  });

  let waiting = "game_over";
  let actor: PlayerIndex | null = null;
  const legal: Record<string, unknown>[] = [];

  if (!ended && awaiting) {
    const { who, request } = awaiting;
    actor = who;
    const pState = st.players[who];
    const oppState = st.players[(1 - who) as PlayerIndex];
    if (request.$case === "chooseActive") {
      waiting = "choose_active";
      for (const cid of request.value.candidateIds) {
        const slot = pState.characters.findIndex((c) => c.id === cid);
        if (slot >= 0) {
          legal.push({ kind: "chooseActive", slot });
        }
      }
    } else if (request.$case === "action") {
      waiting = "action";
      const active = pState.characters.find(
        (c) => c.id === pState.activeCharacterId,
      );
      const initSkills = active
        ? active.definition.skills.filter((s) => s.triggerOn === "initiative")
        : [];
      const seen = new Set<string>();
      for (const a of request.value.action) {
        if (a.validity !== ActionValidity.VALID || !a.action) {
          continue;
        }
        const c = a.action.$case;
        if (c === "declareEnd") {
          const k = "end";
          if (!seen.has(k)) {
            seen.add(k);
            legal.push({ kind: "declareEnd" });
          }
        } else if (c === "switchActive") {
          const val = a.action.value;
          const slot = pState.characters.findIndex(
            (ch) => ch.id === val.characterId,
          );
          if (slot >= 0) {
            const k = `sw:${slot}`;
            if (!seen.has(k)) {
              seen.add(k);
              legal.push({ kind: "switchActive", slot });
            }
          }
        } else if (c === "useSkill") {
          const val = a.action.value;
          const slot = initSkills.findIndex(
            (s) => s.id === val.skillDefinitionId,
          );
          if (slot >= 0) {
            const k = `sk:${slot}`;
            if (!seen.has(k)) {
              seen.add(k);
              legal.push({
                kind: "useSkill",
                slot,
                skill_id: val.skillDefinitionId,
              });
            }
          }
        } else if (c === "playCard") {
          const val = a.action.value;
          const hIdx = pState.hands.findIndex((h) => h.id === val.cardId);
          if (hIdx >= 0) {
            const tids = val.targetIds;
            let tSlot = 0;
            if (tids.length === 1) {
              const myIdx = pState.characters.findIndex(
                (ch) => ch.id === tids[0],
              );
              if (myIdx >= 0) {
                tSlot = myIdx + 1;
              } else {
                const oppIdx = oppState.characters.findIndex(
                  (ch) => ch.id === tids[0],
                );
                if (oppIdx >= 0) {
                  tSlot = oppIdx + 1;
                }
              }
            }
            if (tids.length <= 1) {
              const k = `pc:${hIdx}:${tSlot}`;
              if (!seen.has(k)) {
                seen.add(k);
                legal.push({
                  kind: "playCard",
                  hand_idx: hIdx,
                  target_slot: tSlot,
                  card_id: pState.hands[hIdx]!.definition.id,
                });
              }
            }
          }
        } else if (c === "elementalTuning") {
          const val = a.action.value;
          const hIdx = pState.hands.findIndex(
            (h) => h.id === val.removedCardId,
          );
          if (hIdx >= 0) {
            const k = `et:${hIdx}`;
            if (!seen.has(k)) {
              seen.add(k);
              legal.push({ kind: "elementalTuning", hand_idx: hIdx });
            }
          }
        }
      }
    }
  }

  return {
    ok: error === null,
    error,
    round: st.roundNumber,
    rng: st.iterators.random,
    phase: st.phase,
    waiting,
    actor,
    winner,
    had_subprompt: hadSubprompt,
    players,
    legal,
  };
}

let session: OracleSession | null = null;

const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Number.POSITIVE_INFINITY,
});

for await (const line of rl) {
  const trimmed = line.trim();
  if (!trimmed) {
    continue;
  }
  try {
    const req = JSON.parse(trimmed) as WorkerCommand;
    if (req.cmd === "quit") {
      process.stdout.write(`${JSON.stringify({ ok: true })}\n`);
      break;
    }
    if (req.cmd === "ping") {
      process.stdout.write(`${JSON.stringify({ ok: true, gi_repo: giRepo })}\n`);
      continue;
    }
    if (req.cmd === "start") {
      session = new OracleSession(req);
      await session.waitUntilReady();
      process.stdout.write(`${JSON.stringify(session.snapshot())}\n`);
    } else if (req.cmd === "step") {
      if (!session) {
        throw new Error("No active session");
      }
      await session.step(req.action);
      process.stdout.write(`${JSON.stringify(session.snapshot())}\n`);
    } else if (req.cmd === "state") {
      if (!session) {
        throw new Error("No active session");
      }
      process.stdout.write(`${JSON.stringify(session.snapshot())}\n`);
    } else {
      process.stdout.write(
        `${JSON.stringify({ ok: false, error: `Unknown cmd: ${(req as { cmd?: string }).cmd}` })}\n`,
      );
    }
  } catch (err) {
    process.stdout.write(
      `${JSON.stringify({ ok: false, error: String(err) })}\n`,
    );
  }
}

process.exit(0);
