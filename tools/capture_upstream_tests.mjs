// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Vitest setupFile that hooks `@gi-tcg/core`'s `Game.prototype.start` to record
// every upstream edge-case test's initial GameState, exact action sequence, and
// post-step canonical snapshots into a JSONL file (`UPSTREAM_TRACE_OUT`) without
// modifying any file in the upstream `genius-invokation` repository.

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { afterEach, expect } from "vitest";

function resolveDefaultGiRepo() {
  const submodule = path.join(import.meta.dirname, "../vendor/genius-invokation");
  if (fs.existsSync(path.join(submodule, "packages/core/src/index.ts"))) {
    return submodule;
  }
  return path.join(import.meta.dirname, "../../genius-invokation");
}

const giRepo = path.resolve(process.env.GI_REPO_DIR || resolveDefaultGiRepo());
const { Game, CURRENT_VERSION } = await import(
  pathToFileURL(path.join(giRepo, "packages/core/src/index.ts")).href
);

const OUT_PATH = process.env.UPSTREAM_TRACE_OUT;

function serializeEntity(e) {
  const vars = {};
  if (e.variables) {
    for (const [k, v] of Object.entries(e.variables)) {
      if (typeof v === "number") vars[k] = v;
    }
  }
  return {
    id: e.definition.id,
    type: e.definition.type,
    tags: e.definition.tags ?? [],
    usage: e.variables?.usage ?? 0,
    duration: e.variables?.duration ?? 0,
    shield: e.variables?.shield ?? 0,
    round_used: e.variables?.usagePerRound ?? 0,
    vars,
  };
}

function serializeState(st) {
  return {
    phase: st.phase,
    prev_phase: st.prevPhase ?? null,
    round: st.roundNumber,
    current_turn: st.currentTurn,
    winner: st.winner ?? null,
    random_seed: st.config?.randomSeed ?? 0,
    random_iter: st.iterators?.random ?? 0,
    players: [0, 1].map((who) => {
      const p = st.players[who];
      const activeIdx = p.characters.findIndex(
        (c) => c.id === p.activeCharacterId,
      );
      const initPileIds = new Set((p.initialPile ?? []).map((c) => c.id));
      return {
        active_idx: activeIdx < 0 ? 0 : activeIdx,
        declared_end: Boolean(p.declaredEnd),
        legend_used: Boolean(p.legendUsed),
        can_charged: Boolean(p.canCharged),
        plunging_status: p.plungingStatus ?? 0,
        has_defeated: Boolean(p.hasDefeated),
        dice: p.dice.slice(),
        hands: p.hands.map((h) => {
          let cost_delta = 0;
          let conductive = 0;
          let no_tuning = Boolean(h.definition?.disableTuning);
          for (const a of h.attachments ?? []) {
            if (a.definition?.id === 202) cost_delta -= a.variables?.layer ?? 1;
            else if (a.definition?.id === 201)
              cost_delta += a.variables?.layer ?? 1;
            else if (a.definition?.id === 204)
              conductive += a.variables?.layer ?? 1;
            else if (a.definition?.id === 207) no_tuning = true;
          }
          return {
            id: h.definition.id,
            cost_delta,
            conductive,
            no_tuning,
            not_in_initial_pile: !initPileIds.has(h.definition.id),
          };
        }),
        pile: p.pile.map((c) => c.definition.id),
        pile_meta: p.pile.map((c) => {
          let cost_delta = 0;
          for (const a of c.attachments ?? []) {
            if (a.definition?.id === 202) cost_delta -= a.variables?.layer ?? 1;
            else if (a.definition?.id === 201)
              cost_delta += a.variables?.layer ?? 1;
          }
          return {
            cost_delta,
            not_in_initial_pile: !initPileIds.has(c.definition.id),
          };
        }),
        initial_pile: (p.initialPile ?? []).map((c) => c.id),
        supports: p.supports.map(serializeEntity),
        summons: p.summons.map(serializeEntity),
        combat_statuses: p.combatStatuses.map(serializeEntity),
        characters: p.characters.map((c) => {
          const entities = c.entities ?? [];
          const statuses = [];
          const equipments = [];
          for (const ent of entities) {
            if (ent.definition.type === "equipment") {
              equipments.push(serializeEntity(ent));
            } else {
              statuses.push(serializeEntity(ent));
            }
          }
          const extraVars = {};
          for (const [k, v] of Object.entries(c.variables ?? {})) {
            if (
              typeof v === "number" &&
              ![
                "health",
                "maxHealth",
                "alive",
                "energy",
                "maxEnergy",
                "aura",
              ].includes(k)
            ) {
              extraVars[k] = v;
            }
          }
          return {
            id: c.definition.id,
            hp: c.variables.health,
            max_hp: c.variables.maxHealth,
            alive: c.variables.alive === 1,
            energy: c.variables.energy,
            max_energy: c.variables.maxEnergy,
            aura: c.variables.aura,
            extra_vars: extraVars,
            statuses,
            equipments,
          };
        }),
      };
    }),
  };
}

function decodeRpcAction(game, who, request, response) {
  const st = game.state;
  const p = st.players[who];
  const opp = st.players[1 - who];
  const reqCase = request?.$case;
  const resp = response?.response;
  if (!reqCase || !resp) return null;

  if (reqCase === "rerollDice") {
    return { who, kind: "rerollDice" };
  }
  if (reqCase === "switchHands") {
    const ids = resp.value?.removedHandIds ?? [];
    const indices = ids
      .map((id) => p.hands.findIndex((h) => h.id === id))
      .filter((i) => i >= 0);
    return { who, kind: "switchHands", indices };
  }
  if (reqCase === "chooseActive") {
    const cid = resp.value?.activeCharacterId;
    const slot = p.characters.findIndex((c) => c.id === cid);
    return { who, kind: "chooseActive", slot };
  }
  if (reqCase === "selectOption") {
    return {
      who,
      kind: "selectOption",
      selected_idx: resp.value?.selectedIndex ?? 0,
    };
  }
  if (reqCase === "selectCard") {
    return {
      who,
      kind: "selectCard",
      card_id: resp.value?.selectedDefinitionId ?? 0,
    };
  }
  if (reqCase === "action") {
    const idx = resp.value?.chosenActionIndex ?? -1;
    const chosen = request.value?.action?.[idx]?.action;
    if (!chosen) return null;
    if (chosen.$case === "declareEnd") {
      return { who, kind: "declareEnd" };
    }
    if (chosen.$case === "switchActive") {
      const slot = p.characters.findIndex(
        (c) => c.id === chosen.value.characterId,
      );
      return { who, kind: "switchActive", slot };
    }
    if (chosen.$case === "useSkill") {
      const active = p.characters.find((c) => c.id === p.activeCharacterId);
      const skillId = chosen.value.skillDefinitionId;
      const initSkills = active
        ? active.definition.skills.filter((s) => s.type !== "passive")
        : [];
      let slot = initSkills.findIndex((s) => s.id === skillId);
      if (slot < 0 && active) {
        const hasTech = (active.entities ?? []).some(
          (e) =>
            e.definition.type === "equipment" &&
            (e.definition.skills ?? []).some((s) => s.id === skillId),
        );
        if (hasTech) slot = initSkills.length;
      }
      const tids = chosen.value.targetIds ?? [];
      let target_slot = 0;
      if (tids.length > 0) {
        const myIdx = p.characters.findIndex((c) => c.id === tids[0]);
        const oppIdx = opp.characters.findIndex((c) => c.id === tids[0]);
        if (myIdx >= 0) target_slot = myIdx + 1;
        else if (oppIdx >= 0) target_slot = oppIdx + 1;
      }
      return {
        who,
        kind: "useSkill",
        skill_id: skillId,
        slot,
        target_slot,
      };
    }
    if (chosen.$case === "playCard") {
      const handIdx = p.hands.findIndex((h) => h.id === chosen.value.cardId);
      const cardId = handIdx >= 0 ? p.hands[handIdx].definition.id : 0;
      const tids = chosen.value.targetIds ?? [];
      let target_slot = 0;
      let target_area = "none";
      if (tids.length > 0) {
        const tid = tids[0];
        const myC = p.characters.findIndex((c) => c.id === tid);
        const oppC = opp.characters.findIndex((c) => c.id === tid);
        const mySup = p.supports.findIndex((s) => s.id === tid);
        const mySum = p.summons.findIndex((s) => s.id === tid);
        const oppSum = opp.summons.findIndex((s) => s.id === tid);
        const oppSup = opp.supports.findIndex((s) => s.id === tid);
        if (myC >= 0) {
          target_slot = myC + 1;
          target_area = "my_char";
        } else if (oppC >= 0) {
          target_slot = oppC + 1;
          target_area = "opp_char";
        } else if (mySup >= 0) {
          target_slot = mySup + 1;
          target_area = "my_support";
        } else if (mySum >= 0) {
          target_slot = mySum + 1;
          target_area = "my_summon";
        } else if (oppSum >= 0) {
          target_slot = oppSum + 1;
          target_area = "opp_summon";
        } else if (oppSup >= 0) {
          target_slot = oppSup + 1;
          target_area = "opp_support";
        }
      }
      return {
        who,
        kind: "playCard",
        hand_idx: handIdx,
        card_id: cardId,
        target_slot,
        target_area,
      };
    }
    if (chosen.$case === "elementalTuning") {
      const handIdx = p.hands.findIndex(
        (h) => h.id === chosen.value.removedCardId,
      );
      return {
        who,
        kind: "elementalTuning",
        hand_idx: handIdx,
      };
    }
  }
  return { who, kind: reqCase };
}

let activeTraces = [];

if (OUT_PATH) {
  const origStart = Game.prototype.start;
  Game.prototype.start = function patchedStart(...args) {
    const st = expect.getState();
    const trace = {
      file: st.testPath ? path.basename(st.testPath) : "unknown",
      test_name: st.currentTestName ?? "unknown",
      game: this,
      data_version: this.state.data?.version ?? CURRENT_VERSION,
      is_current_version:
        (this.state.data?.version ?? CURRENT_VERSION) === CURRENT_VERSION &&
        this.state.config?.unexpectedInsufficientDice !== "allow" &&
        this.state.config?.unexpectedInsufficientDice !== "error",
      always_omni: Boolean(this.players[0]?.config?.alwaysOmni),
      init_state: serializeState(this.state),
      steps: [],
      pending_step: null,
    };
    activeTraces.push(trace);

    for (const who of [0, 1]) {
      const origRpc = this.players[who].io.rpc;
      if (typeof origRpc !== "function") continue;
      this.players[who].io.rpc = async (rpc) => {
        // Close previous pending step now that the engine reached its next waiting point
        if (trace.pending_step) {
          trace.pending_step.after_state = serializeState(this.state);
          trace.steps.push(trace.pending_step);
          trace.pending_step = null;
        }
        const resp = await origRpc(rpc);
        const decoded = decodeRpcAction(this, who, rpc.request, resp);
        if (decoded && decoded.kind !== "rerollDice") {
          const before_crystals = [];
          for (let pi = 0; pi < 2; pi++) {
            for (let ci = 0; ci < this.state.players[pi].characters.length; ci++) {
              for (const ent of this.state.players[pi].characters[ci].entities ?? []) {
                if (ent.definition.id === 312028 && (ent.variables?.crystal ?? 0) > 0) {
                  before_crystals.push([pi, ci, ent.variables.crystal]);
                }
              }
            }
          }
          trace.pending_step = {
            action: decoded,
            before_crystals,
            after_state: null,
          };
        }
        return resp;
      };
    }

    return origStart.apply(this, args);
  };

  afterEach(() => {
    for (const trace of activeTraces) {
      if (trace.pending_step) {
        trace.pending_step.after_state = serializeState(trace.game.state);
        trace.steps.push(trace.pending_step);
        trace.pending_step = null;
      }
      const record = {
        file: trace.file,
        test_name: trace.test_name,
        data_version: trace.data_version,
        is_current_version: trace.is_current_version,
        always_omni: trace.always_omni,
        init_state: trace.init_state,
        steps: trace.steps,
        final_state: serializeState(trace.game.state),
      };
      fs.appendFileSync(OUT_PATH, JSON.stringify(record) + "\n");
    }
    activeTraces = [];
  });
}
