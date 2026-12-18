// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Persistent Node.js Differential Oracle worker wrapping the official
// `piovium/genius-invokation` TypeScript engine (`@gi-tcg/core` + `@gi-tcg/data`).
// Speaks newline-delimited JSON on stdin/stdout for `retaim-diff`.

import path from "node:path";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

const giRepo = path.resolve(
  process.argv[2] || process.env.GI_REPO_DIR || "../genius-invokation",
);

const coreMod = await import(
  pathToFileURL(path.join(giRepo, "packages/core/dist/index.js")).href
);
const dataMod = await import(
  pathToFileURL(path.join(giRepo, "packages/data/dist/index.js")).href
);
const typingsMod = await import(
  pathToFileURL(path.join(giRepo, "packages/typings/dist/index.js")).href
);

const { Game, ActionValidity, setAsyncContext } = coreMod;
const { createRpcResponse } = typingsMod;

await setAsyncContext(true);
const officialData = dataMod.default();

let session = null;

class OracleSession {
  constructor(req) {
    const p0Chars = req.p0_chars;
    const p1Chars = req.p1_chars;
    const p0Cards = req.p0_cards;
    const p1Cards = req.p1_cards;
    const alwaysOmni = req.always_omni ?? true;
    const seed = req.seed ?? 42;

    const initState = Game.createInitialState({
      decks: [
        { characters: p0Chars, cards: p0Cards, noShuffle: true },
        { characters: p1Chars, cards: p1Cards, noShuffle: true },
      ],
      data: officialData,
      randomSeed: seed,
      hostWho: 0,
    });

    // Optional initial character overrides (for Micro-Oracle tests)
    if (req.p0_energy) {
      for (let i = 0; i < 3; i++) {
        initState.players[0].characters[i].variables.energy = req.p0_energy[i] ?? 0;
      }
    }
    if (req.p1_energy) {
      for (let i = 0; i < 3; i++) {
        initState.players[1].characters[i].variables.energy = req.p1_energy[i] ?? 0;
      }
    }
    if (req.p1_aura) {
      for (let i = 0; i < 3; i++) {
        initState.players[1].characters[i].variables.aura = req.p1_aura[i] ?? 0;
      }
    }
    if (req.p0_hp) {
      for (let i = 0; i < 3; i++) {
        if (req.p0_hp[i] != null) {
          initState.players[0].characters[i].variables.health = req.p0_hp[i];
          initState.players[0].characters[i].variables.alive = req.p0_hp[i] > 0 ? 1 : 0;
        }
      }
    }
    if (req.p1_hp) {
      for (let i = 0; i < 3; i++) {
        if (req.p1_hp[i] != null) {
          initState.players[1].characters[i].variables.health = req.p1_hp[i];
          initState.players[1].characters[i].variables.alive = req.p1_hp[i] > 0 ? 1 : 0;
        }
      }
    }

    this.game = new Game(initState, { errorLevel: "strict" });
    this.game.onIoError = () => {};
    this.awaiting = null;
    this.ended = false;
    this.winner = null;
    this.hadSubprompt = false;
    this.pendingWake = null;

    for (const who of [0, 1]) {
      const player = this.game.players[who];
      player.config = { allowTuningAnyDice: false, alwaysOmni };
      player.io.rpc = async (rpc) => {
        const request = rpc.request;
        // Auto-answer setup & reroll & interactive sub-prompts deterministically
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
          const firstCharId = this.game.state.players[who].characters[0].id;
          return createRpcResponse("chooseActive", {
            activeCharacterId: firstCharId,
          });
        }

        return await new Promise((resolve) => {
          this.awaiting = { who, request, resolve };
          if (this.pendingWake) {
            const wake = this.pendingWake;
            this.pendingWake = null;
            wake();
          }
        });
      };
    }

    this.gamePromise = this.game
      .start()
      .then((winner) => {
        this.ended = true;
        this.winner = winner;
        if (this.pendingWake) {
          const wake = this.pendingWake;
          this.pendingWake = null;
          wake();
        }
      })
      .catch((err) => {
        this.ended = true;
        this.error = String(err);
        if (this.pendingWake) {
          const wake = this.pendingWake;
          this.pendingWake = null;
          wake();
        }
      });
  }

  async waitUntilReady() {
    while (!this.awaiting && !this.ended) {
      await new Promise((resolve) => {
        this.pendingWake = resolve;
      });
    }
  }

  async step(act) {
    this.hadSubprompt = false;
    if (this.ended || !this.awaiting) {
      throw new Error("Game is not awaiting an RPC");
    }
    const { who, request, resolve } = this.awaiting;
    const pState = this.game.state.players[who];
    let resp = null;

    if (request.$case === "chooseActive") {
      if (act.kind !== "chooseActive") {
        throw new Error(`Expected chooseActive, got ${act.kind}`);
      }
      const ch = pState.characters[act.slot];
      resp = createRpcResponse("chooseActive", { activeCharacterId: ch.id });
    } else if (request.$case === "action") {
      const actions = request.value.action;
      const idx = this.findMatchingActionIndex(who, actions, act);
      if (idx === -1) {
        throw new Error(
          `Action ${JSON.stringify(act)} is NOT legal in TS (actor=${who})`,
        );
      }
      resp = createRpcResponse("action", {
        chosenActionIndex: idx,
        usedDice: actions[idx].autoSelectedDice,
      });
    } else {
      throw new Error(`Unexpected RPC case ${request.$case}`);
    }

    this.awaiting = null;
    resolve(resp);
    await this.waitUntilReady();
  }

  findMatchingActionIndex(who, actions, act) {
    const pState = this.game.state.players[who];
    const oppState = this.game.state.players[1 - who];
    if (act.kind === "declareEnd") {
      return actions.findIndex(
        (a) =>
          a.validity === ActionValidity.VALID &&
          a.action?.$case === "declareEnd",
      );
    }
    if (act.kind === "switchActive") {
      const targetId = pState.characters[act.slot]?.id;
      return actions.findIndex(
        (a) =>
          a.validity === ActionValidity.VALID &&
          a.action?.$case === "switchActive" &&
          a.action.value.characterId === targetId,
      );
    }
    if (act.kind === "useSkill") {
      const active = pState.characters.find(
        (c) => c.id === pState.activeCharacterId,
      );
      if (!active) return -1;
      const initSkills = active.definition.skills.filter(
        (s) => s.type !== "passive",
      );
      const skillDef = initSkills[act.slot];
      if (!skillDef) return -1;
      return actions.findIndex(
        (a) =>
          a.validity === ActionValidity.VALID &&
          a.action?.$case === "useSkill" &&
          a.action.value.skillDefinitionId === skillDef.id,
      );
    }
    if (act.kind === "playCard") {
      const hand = pState.hands[act.hand_idx];
      if (!hand) return -1;
      return actions.findIndex((a) => {
        if (
          a.validity !== ActionValidity.VALID ||
          a.action?.$case !== "playCard"
        ) {
          return false;
        }
        if (a.action.value.cardId !== hand.id) return false;
        const tids = a.action.value.targetIds;
        if (act.target_slot === 0) {
          if (tids.length === 0) return true;
          if (tids.length === 1) {
            const isCharTarget =
              pState.characters.some((ch) => ch.id === tids[0]) ||
              oppState.characters.some((ch) => ch.id === tids[0]);
            return !isCharTarget;
          }
          return false;
        }
        if (tids.length !== 1) return false;
        const slot = act.target_slot - 1;
        return (
          tids[0] === pState.characters[slot]?.id ||
          tids[0] === oppState.characters[slot]?.id
        );
      });
    }
    if (act.kind === "elementalTuning") {
      const hand = pState.hands[act.hand_idx];
      if (!hand) return -1;
      return actions.findIndex(
        (a) =>
          a.validity === ActionValidity.VALID &&
          a.action?.$case === "elementalTuning" &&
          a.action.value.removedCardId === hand.id,
      );
    }
    return -1;
  }

  snapshot() {
    const st = this.game.state;
    const players = [0, 1].map((who) => {
      const p = st.players[who];
      const activeIdx = p.characters.findIndex(
        (c) => c.id === p.activeCharacterId,
      );
      return {
        active_idx: activeIdx < 0 ? 0 : activeIdx,
        declared_end: Boolean(p.declaredEnd),
        legend_used: Boolean(p.legendUsed),
        dice: p.dice.slice(),
        hands: p.hands.map((h) => h.definition.id),
        pile: p.pile.map((c) => c.definition.id),
        hand_cost_deltas: p.hands.map((h) => {
          let delta = 0;
          for (const e of h.attachments ?? []) {
            if (e.definition?.id === 202) delta -= e.variables?.layer ?? 1;
            else if (e.definition?.id === 201) delta += e.variables?.layer ?? 1;
          }
          return delta;
        }),
        hand_conductive: p.hands.map((h) => {
          let layers = 0;
          for (const e of h.attachments ?? []) {
            if (e.definition?.id === 204) layers += e.variables?.layer ?? 1;
          }
          return layers;
        }),
        hand_no_tuning: p.hands.map((h) => {
          if (h.definition?.disableTuning) return true;
          for (const e of h.attachments ?? []) {
            if (e.definition?.id === 207) return true;
          }
          return false;
        }),
        supports: p.supports.map((s) => ({
          id: s.definition.id,
          usage: s.variables?.usage ?? 0,
        })),
        summons: p.summons.map((s) => ({
          id: s.definition.id,
          usage: s.variables?.usage ?? 0,
        })),
        combat_statuses: p.combatStatuses.map((s) => ({
          id: s.definition.id,
          usage: s.variables?.usage ?? 0,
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
    let actor = null;
    const legal = [];

    if (!this.ended && this.awaiting) {
      const { who, request } = this.awaiting;
      actor = who;
      const pState = st.players[who];
      const oppState = st.players[1 - who];
      if (request.$case === "chooseActive") {
        waiting = "choose_active";
        for (const cid of request.value.candidateIds) {
          const slot = pState.characters.findIndex((c) => c.id === cid);
          if (slot >= 0) legal.push({ kind: "chooseActive", slot });
        }
      } else if (request.$case === "action") {
        waiting = "action";
        const active = pState.characters.find(
          (c) => c.id === pState.activeCharacterId,
        );
        const initSkills = active
          ? active.definition.skills.filter((s) => s.type !== "passive")
          : [];
        const seen = new Set();
        for (const a of request.value.action) {
          if (a.validity !== ActionValidity.VALID || !a.action) continue;
          const c = a.action.$case;
          if (c === "declareEnd") {
            const k = "end";
            if (!seen.has(k)) {
              seen.add(k);
              legal.push({ kind: "declareEnd" });
            }
          } else if (c === "switchActive") {
            const slot = pState.characters.findIndex(
              (ch) => ch.id === a.action.value.characterId,
            );
            if (slot >= 0) {
              const k = `sw:${slot}`;
              if (!seen.has(k)) {
                seen.add(k);
                legal.push({ kind: "switchActive", slot });
              }
            }
          } else if (c === "useSkill") {
            const slot = initSkills.findIndex(
              (s) => s.id === a.action.value.skillDefinitionId,
            );
            if (slot >= 0) {
              const k = `sk:${slot}`;
              if (!seen.has(k)) {
                seen.add(k);
                legal.push({
                  kind: "useSkill",
                  slot,
                  skill_id: a.action.value.skillDefinitionId,
                });
              }
            }
          } else if (c === "playCard") {
            const hIdx = pState.hands.findIndex(
              (h) => h.id === a.action.value.cardId,
            );
            if (hIdx >= 0) {
              const tids = a.action.value.targetIds;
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
                  if (oppIdx >= 0) tSlot = oppIdx + 1;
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
                    card_id: pState.hands[hIdx].definition.id,
                  });
                }
              }
            }
          } else if (c === "elementalTuning") {
            const hIdx = pState.hands.findIndex(
              (h) => h.id === a.action.value.removedCardId,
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
      ok: !this.error,
      error: this.error ?? null,
      round: st.roundNumber,
      rng: st.iterators.random,
      phase: st.phase,
      waiting,
      actor,
      winner: this.winner,
      had_subprompt: this.hadSubprompt,
      players,
      legal,
    };
  }
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });

for await (const line of rl) {
  const trimmed = line.trim();
  if (!trimmed) continue;
  try {
    const req = JSON.parse(trimmed);
    if (req.cmd === "quit") {
      process.stdout.write(JSON.stringify({ ok: true }) + "\n");
      break;
    }
    if (req.cmd === "start") {
      session = new OracleSession(req);
      await session.waitUntilReady();
      process.stdout.write(JSON.stringify(session.snapshot()) + "\n");
    } else if (req.cmd === "step") {
      if (!session) throw new Error("No active session");
      await session.step(req.action);
      process.stdout.write(JSON.stringify(session.snapshot()) + "\n");
    } else {
      process.stdout.write(
        JSON.stringify({ ok: false, error: `Unknown cmd: ${req.cmd}` }) + "\n",
      );
    }
  } catch (err) {
    process.stdout.write(
      JSON.stringify({ ok: false, error: String(err) }) + "\n",
    );
  }
}
process.exit(0);
