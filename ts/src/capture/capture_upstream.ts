// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { threadId } from "node:worker_threads";
import { afterEach, expect } from "vitest";
import type {
  Game as GameClass,
  GameData,
  GameState,
  InsufficientDiceBehavior,
  Mutation,
  Version,
  VersionBehavior,
} from "@gi-tcg/core";
import type { RpcRequest, RpcResponse } from "@gi-tcg/typings";
import {
  canonicalizeAction,
  canonicalizeJsonValue,
  locateEntityInState,
  serializeCanonicalState,
  type CanonicalAction,
  type CanonicalEntityLocator,
  type CanonicalSelectOption,
  type CanonicalState,
  type PendingRpc,
  type PlayerIndex,
} from "../canonical.ts";

function resolveDefaultGiRepo(): string {
  const submodule = path.resolve(
    import.meta.dirname,
    "../../../vendor/genius-invokation",
  );
  if (fs.existsSync(path.join(submodule, "packages/core/src/index.ts"))) {
    return submodule;
  }
  return path.resolve(import.meta.dirname, "../../../../genius-invokation");
}

const giRepo = path.resolve(
  process.env.GI_REPO || process.env.GI_REPO_DIR || resolveDefaultGiRepo(),
);

const OUT_DIR = process.env.UPSTREAM_TRACE_OUT_DIR;
const OUT_FILE = process.env.UPSTREAM_TRACE_OUT;

function resolveOutputPath(): string | null {
  if (OUT_DIR) {
    fs.mkdirSync(OUT_DIR, { recursive: true });
    const workerTag = process.env.VITEST_WORKER_ID ?? String(threadId);
    return path.join(OUT_DIR, `${process.pid}-${workerTag}.jsonl`);
  }
  if (OUT_FILE) {
    fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true });
    return OUT_FILE;
  }
  return null;
}

export type DecodedRpcStepPayload =
  | {
      readonly who: PlayerIndex;
      readonly kind: "action";
      readonly chosen_action_index: number;
      readonly action: CanonicalAction;
      readonly used_dice: number[];
    }
  | {
      readonly who: PlayerIndex;
      readonly kind: "select_card";
      readonly candidate_def_ids: number[];
      readonly selected_def_id: number;
    }
  | {
      readonly who: PlayerIndex;
      readonly kind: "select_option";
      readonly prompt: string;
      readonly options: CanonicalSelectOption[];
      readonly selected_index: number;
    }
  | {
      readonly who: PlayerIndex;
      readonly kind: "switch_hands";
      readonly removed_hand_indices: number[];
      readonly removed_card_def_ids: number[];
    }
  | {
      readonly who: PlayerIndex;
      readonly kind: "reroll_dice";
      readonly dice_to_reroll: number[];
    }
  | {
      readonly who: PlayerIndex;
      readonly kind: "choose_active";
      readonly candidate_slots: number[];
      readonly chosen_slot: number;
      readonly chosen_char_def_id: number;
    };

export type SerializedInjectedMutation =
  | {
      readonly type: "modifyEntityVar";
      readonly target: CanonicalEntityLocator | null;
      readonly var_name: string;
      readonly old_value: number;
      readonly value: number;
      readonly direction: "increase" | "decrease" | null;
    }
  | {
      readonly type: "resetDice";
      readonly who: PlayerIndex;
      readonly value: number[];
      readonly reason: string;
    }
  | {
      readonly type: "setPlayerFlag";
      readonly who: PlayerIndex;
      readonly flag_name: string;
      readonly value: boolean;
    }
  | {
      readonly type: "setPlungingStatus";
      readonly who: PlayerIndex;
      readonly value: number;
    }
  | {
      readonly type: "mutateExtensionState";
      readonly extension_id: number;
      readonly new_state: unknown;
    }
  | {
      readonly type: string;
      readonly detail: unknown;
    };

export type CapturedStep =
  | {
      readonly kind: "rpc";
      readonly rpc: DecodedRpcStepPayload;
      after_state: CanonicalState | null;
    }
  | {
      readonly kind: "injected_mutate";
      readonly mutation: SerializedInjectedMutation;
      readonly after_state: CanonicalState;
    };

export interface CapturedTraceRecord {
  readonly file: string;
  readonly test_name: string;
  readonly current_version: Version;
  readonly is_current_version: boolean;
  readonly version_mismatch_reason: string | null;
  readonly unexpected_insufficient_dice: InsufficientDiceBehavior;
  readonly initial_hands_count: number;
  readonly random_seed: number;
  readonly host_who: PlayerIndex;
  readonly always_omni: readonly [boolean, boolean];
  readonly allow_tuning_any_dice: readonly [boolean, boolean];
  readonly init_state: CanonicalState;
  readonly steps: CapturedStep[];
  readonly final_state: CanonicalState;
}

interface ActiveTrace {
  readonly file: string;
  readonly test_name: string;
  readonly game: GameClass;
  readonly current_version: Version;
  readonly is_current_version: boolean;
  readonly version_mismatch_reason: string | null;
  readonly unexpected_insufficient_dice: InsufficientDiceBehavior;
  readonly initial_hands_count: number;
  readonly random_seed: number;
  readonly host_who: PlayerIndex;
  readonly always_omni: readonly [boolean, boolean];
  readonly allow_tuning_any_dice: readonly [boolean, boolean];
  readonly init_state: CanonicalState;
  readonly steps: CapturedStep[];
  pendingStep: Extract<CapturedStep, { readonly kind: "rpc" }> | null;
  currentPendingRpc: PendingRpc | null;
}

function checkVersionMatch(
  state: GameState,
  v73Data: GameData,
  v73Behavior: VersionBehavior,
): { readonly isCurrent: boolean; readonly reason: string | null } {
  const behavior = state.versionBehavior;
  if (
    behavior.defaultRecreateBehavior !== v73Behavior.defaultRecreateBehavior ||
    behavior.foodOmitInjuredOnly !== v73Behavior.foodOmitInjuredOnly ||
    behavior.discardMaxCostHandsAbortPreview !==
      v73Behavior.discardMaxCostHandsAbortPreview ||
    behavior.diceCostApplyAttachments !== v73Behavior.diceCostApplyAttachments
  ) {
    return {
      isCurrent: false,
      reason: "versionBehavior differs from current version",
    };
  }

  const diceBehavior = state.config.unexpectedInsufficientDice;
  if (diceBehavior !== "skipConsume") {
    return {
      isCurrent: false,
      reason: `unexpectedInsufficientDice=${diceBehavior}`,
    };
  }

  const data = state.data;
  if (data.entities.size !== v73Data.entities.size) {
    return {
      isCurrent: false,
      reason: `entities.size ${data.entities.size} !== ${v73Data.entities.size}`,
    };
  }
  if (data.characters.size !== v73Data.characters.size) {
    return {
      isCurrent: false,
      reason: `characters.size ${data.characters.size} !== ${v73Data.characters.size}`,
    };
  }
  if (data.extensions.size !== v73Data.extensions.size) {
    return {
      isCurrent: false,
      reason: `extensions.size ${data.extensions.size} !== ${v73Data.extensions.size}`,
    };
  }
  if (data.attachments.size !== v73Data.attachments.size) {
    return {
      isCurrent: false,
      reason: `attachments.size ${data.attachments.size} !== ${v73Data.attachments.size}`,
    };
  }

  for (const [id, def] of data.entities) {
    if (v73Data.entities.get(id) !== def) {
      return {
        isCurrent: false,
        reason: `entity ${id} definition differs from current version`,
      };
    }
  }
  for (const [id, def] of data.extensions) {
    if (v73Data.extensions.get(id) !== def) {
      return {
        isCurrent: false,
        reason: `extension ${id} definition differs from current version`,
      };
    }
  }
  for (const [id, def] of data.attachments) {
    if (v73Data.attachments.get(id) !== def) {
      return {
        isCurrent: false,
        reason: `attachment ${id} definition differs from current version`,
      };
    }
  }
  for (const [id, ch] of data.characters) {
    const ref = v73Data.characters.get(id);
    if (!ref) {
      return {
        isCurrent: false,
        reason: `character ${id} missing in current version`,
      };
    }
    if (
      ch.version !== ref.version ||
      ch.associatedNightsoulsBlessing !== ref.associatedNightsoulsBlessing ||
      ch.skills.length !== ref.skills.length ||
      ch.skills.some((sk, idx) => sk !== ref.skills[idx])
    ) {
      return {
        isCurrent: false,
        reason: `character ${id} definition differs from current version`,
      };
    }
  }

  return { isCurrent: true, reason: null };
}

function decodeRpcStep(
  state: GameState,
  who: PlayerIndex,
  request: RpcRequest["request"],
  response: RpcResponse["response"],
): DecodedRpcStepPayload | null {
  if (!request || !response) {
    return null;
  }
  const player = state.players[who];

  if (request.$case === "rerollDice" && response.$case === "rerollDice") {
    return {
      who,
      kind: "reroll_dice",
      dice_to_reroll: response.value.diceToReroll.map(Number),
    };
  }
  if (request.$case === "switchHands" && response.$case === "switchHands") {
    const removedHandIds = response.value.removedHandIds;
    const removed_hand_indices: number[] = [];
    const removed_card_def_ids: number[] = [];
    for (const hid of removedHandIds) {
      const idx = player.hands.findIndex((h) => h.id === hid);
      if (idx >= 0) {
        removed_hand_indices.push(idx);
        removed_card_def_ids.push(player.hands[idx]!.definition.id);
      }
    }
    return {
      who,
      kind: "switch_hands",
      removed_hand_indices,
      removed_card_def_ids,
    };
  }
  if (request.$case === "chooseActive" && response.$case === "chooseActive") {
    const candidate_slots = request.value.candidateIds.map((cid) =>
      player.characters.findIndex((c) => c.id === cid),
    );
    const chosenId = response.value.activeCharacterId;
    const chosen_slot = player.characters.findIndex((c) => c.id === chosenId);
    const chosen_char_def_id =
      chosen_slot >= 0 ? player.characters[chosen_slot]!.definition.id : 0;
    return {
      who,
      kind: "choose_active",
      candidate_slots,
      chosen_slot,
      chosen_char_def_id,
    };
  }
  if (request.$case === "selectOption" && response.$case === "selectOption") {
    return {
      who,
      kind: "select_option",
      prompt: request.value.prompt,
      options: request.value.options.map((opt) => ({
        key: opt.key,
        text: opt.text,
        title: opt.title ?? null,
      })),
      selected_index: response.value.selectedIndex,
    };
  }
  if (request.$case === "selectCard" && response.$case === "selectCard") {
    return {
      who,
      kind: "select_card",
      candidate_def_ids: [...request.value.candidateDefinitionIds],
      selected_def_id: response.value.selectedDefinitionId,
    };
  }
  if (request.$case === "action" && response.$case === "action") {
    const idx = response.value.chosenActionIndex;
    const rawAction = request.value.action[idx];
    if (!rawAction) {
      return null;
    }
    const action = canonicalizeAction(state, who, rawAction);
    if (!action) {
      return null;
    }
    return {
      who,
      kind: "action",
      chosen_action_index: idx,
      action,
      used_dice: response.value.usedDice.map(Number),
    };
  }
  return null;
}

function serializeInjectedMutation(
  state: GameState,
  mutation: Mutation,
): SerializedInjectedMutation {
  switch (mutation.type) {
    case "modifyEntityVar": {
      return {
        type: "modifyEntityVar",
        target: locateEntityInState(state, mutation.state.id),
        var_name: mutation.varName,
        old_value: mutation.oldValue,
        value: mutation.value,
        direction: mutation.direction,
      };
    }
    case "resetDice": {
      return {
        type: "resetDice",
        who: mutation.who,
        value: mutation.value.map(Number),
        reason: mutation.reason,
      };
    }
    case "setPlayerFlag": {
      return {
        type: "setPlayerFlag",
        who: mutation.who,
        flag_name: mutation.flagName,
        value: mutation.value,
      };
    }
    case "setPlungingStatus": {
      return {
        type: "setPlungingStatus",
        who: mutation.who,
        value: Number(mutation.value),
      };
    }
    case "mutateExtensionState": {
      return {
        type: "mutateExtensionState",
        extension_id: mutation.extensionId,
        new_state: canonicalizeJsonValue(mutation.newState),
      };
    }
    default: {
      return {
        type: mutation.type,
        detail: canonicalizeJsonValue(
          Object.fromEntries(
            Object.entries(mutation).filter(
              ([k, v]) => k !== "type" && typeof v !== "function",
            ),
          ),
        ),
      };
    }
  }
}

function isExternalMutateCall(): boolean {
  const stack = new Error().stack;
  if (!stack) {
    return false;
  }
  const lines = stack.split("\n");
  // lines[0] = "Error"
  // lines[1] = isExternalMutateCall
  // lines[2] = patchedMutate
  // lines[3] = direct caller of game.mutate(...)
  const callerLine = (lines[3] ?? "").replaceAll("\\", "/");
  return !callerLine.includes("/packages/core/");
}

const PATCH_STATE_SYM = Symbol.for("@retaim-invokation/capture-patch-state");

interface CapturePatchState {
  activeTraces: ActiveTrace[];
  readonly gameToTrace: WeakMap<GameClass, ActiveTrace>;
}

const outPath = resolveOutputPath();

if (outPath) {
  const coreMod = (await import(
    pathToFileURL(path.join(giRepo, "packages/core/src/index.ts")).href
  )) as {
    Game: typeof GameClass;
    CURRENT_VERSION: Version;
    getVersionBehavior: (version: Version) => VersionBehavior;
  };
  const dataMod = (await import(
    pathToFileURL(path.join(giRepo, "packages/data/src/index.ts")).href
  )) as { default: (version?: Version) => GameData };

  const { Game, CURRENT_VERSION, getVersionBehavior } = coreMod;
  const gameProto = Game.prototype as unknown as Record<
    symbol,
    CapturePatchState | undefined
  >;

  function flushPendingStep(
    trace: ActiveTrace,
    pendingRpc: PendingRpc | null,
  ): void {
    const step = trace.pendingStep;
    if (!step) {
      return;
    }
    step.after_state = serializeCanonicalState(trace.game, pendingRpc);
    trace.steps.push(step);
    trace.pendingStep = null;
  }

  let patchState = gameProto[PATCH_STATE_SYM];
  if (!patchState) {
    const v73Data = dataMod.default();
    const v73Behavior = getVersionBehavior(CURRENT_VERSION);
    patchState = {
      activeTraces: [],
      gameToTrace: new WeakMap<GameClass, ActiveTrace>(),
    };
    gameProto[PATCH_STATE_SYM] = patchState;

    const origStart = Game.prototype.start;
    const origMutate = Game.prototype.mutate;
    const stateRef = patchState;

    Game.prototype.mutate = function patchedMutate(
      this: GameClass,
      mutation: Mutation,
    ): void {
      const trace = stateRef.gameToTrace.get(this);
      if (!trace || !isExternalMutateCall()) {
        origMutate.call(this, mutation);
        return;
      }

      flushPendingStep(trace, trace.currentPendingRpc);

      const serialized = serializeInjectedMutation(this.state, mutation);
      origMutate.call(this, mutation);
      trace.steps.push({
        kind: "injected_mutate",
        mutation: serialized,
        after_state: serializeCanonicalState(this, trace.currentPendingRpc),
      });
    };

    Game.prototype.start = function patchedStart(
      this: GameClass,
    ): Promise<0 | 1 | null> {
      const st = expect.getState();
      const versionCheck = checkVersionMatch(this.state, v73Data, v73Behavior);
      const trace: ActiveTrace = {
        file: st.testPath ? path.basename(st.testPath) : "unknown",
        test_name: st.currentTestName ?? "unknown",
        game: this,
        current_version: CURRENT_VERSION,
        is_current_version: versionCheck.isCurrent,
        version_mismatch_reason: versionCheck.reason,
        unexpected_insufficient_dice:
          this.state.config.unexpectedInsufficientDice,
        initial_hands_count: this.state.config.initialHandsCount,
        random_seed: this.state.config.randomSeed,
        host_who: this.state.config.hostWho,
        always_omni: [
          Boolean(this.players[0].config.alwaysOmni),
          Boolean(this.players[1].config.alwaysOmni),
        ],
        allow_tuning_any_dice: [
          Boolean(this.players[0].config.allowTuningAnyDice),
          Boolean(this.players[1].config.allowTuningAnyDice),
        ],
        init_state: serializeCanonicalState(this, null),
        steps: [],
        pendingStep: null,
        currentPendingRpc: null,
      };
      stateRef.activeTraces.push(trace);
      stateRef.gameToTrace.set(this, trace);

      for (const who of [0, 1] as const) {
        const origRpc = this.players[who].io.rpc;
        if (typeof origRpc !== "function") {
          continue;
        }
        this.players[who].io.rpc = async (
          rpc: RpcRequest,
        ): Promise<RpcResponse> => {
          const pendingRpc: PendingRpc | null = rpc.request
            ? { who, request: rpc.request }
            : null;

          const respPromise = origRpc(rpc);
          if (pendingRpc?.request.$case === "rerollDice" && who === 0) {
            // Allow `Promise.all([0, 1])` in `rollPhase` to synchronously roll player 1's dice
            // before snapshotting the settled start-of-roll-phase state.
            await Promise.resolve();
          }
          if (!(pendingRpc?.request.$case === "rerollDice" && who === 1 && trace.pendingStep)) {
            flushPendingStep(trace, pendingRpc);
          }
          trace.currentPendingRpc = pendingRpc;

          const resp = await respPromise;

          flushPendingStep(trace, null);
          if (trace.currentPendingRpc === pendingRpc) {
            trace.currentPendingRpc = null;
          }

          const decoded = decodeRpcStep(
            this.state,
            who,
            rpc.request,
            resp.response,
          );
          if (decoded) {
            trace.pendingStep = {
              kind: "rpc",
              rpc: decoded,
              after_state: null,
            };
          }
          return resp;
        };
      }

      return origStart.call(this);
    };
  }

  const stateRef = patchState;
  afterEach(() => {
    for (const trace of stateRef.activeTraces) {
      flushPendingStep(trace, trace.currentPendingRpc);
      const record: CapturedTraceRecord = {
        file: trace.file,
        test_name: trace.test_name,
        current_version: trace.current_version,
        is_current_version: trace.is_current_version,
        version_mismatch_reason: trace.version_mismatch_reason,
        unexpected_insufficient_dice: trace.unexpected_insufficient_dice,
        initial_hands_count: trace.initial_hands_count,
        random_seed: trace.random_seed,
        host_who: trace.host_who,
        always_omni: trace.always_omni,
        allow_tuning_any_dice: trace.allow_tuning_any_dice,
        init_state: trace.init_state,
        steps: trace.steps,
        final_state: serializeCanonicalState(
          trace.game,
          trace.currentPendingRpc,
        ),
      };
      fs.appendFileSync(outPath, `${JSON.stringify(record)}\n`);
    }
    stateRef.activeTraces = [];
  });
}
