// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { BUILTIN_SPECS, requireBuiltinSpec } from "./builtin_specs.ts";
import { assertValidSemExportedIr, computeCleanGtsBusV9Tables } from "./op_semantics.ts";

function minimalIr() {
  return {
    characters: [] as unknown[],
    skills: [] as unknown[],
    cards: [] as unknown[],
    summons: [] as unknown[],
    statuses: [] as unknown[],
    combatStatuses: [] as unknown[],
    attachments: [] as unknown[],
    queries: [{ queryId: 1, sexpr: ["area", "summons"] }] as unknown[],
  };
}

test("assertValidSemExportedIr accepts valid minimal IR and computes bus tables", () => {
  const ir = minimalIr();
  const validated = assertValidSemExportedIr(ir);
  assert.equal(validated.cards.length, 0);
  const res = computeCleanGtsBusV9Tables(ir, {});
  assert.equal(res.populated, 0);
});

test("assertValidSemExportedIr rejects malformed hook.queries", () => {
  const ir = minimalIr();
  ir.cards.push({
    id: 332004,
    type: "eventCard",
    skills: [{ id: 332004, hook: { queries: [{ id: 1 }] } }],
  });
  assert.throws(() => assertValidSemExportedIr(ir), /queryId/);

  const ir2 = minimalIr();
  ir2.cards.push({
    id: 332004,
    type: "eventCard",
    skills: [{ id: 332004, hook: { queries: ["bad"] } }],
  });
  assert.throws(() => computeCleanGtsBusV9Tables(ir2, {}), /queryId/);
});

test("assertValidSemExportedIr rejects missing top-level array", () => {
  const ir = minimalIr() as Record<string, unknown>;
  delete ir.cards;
  assert.throws(() => assertValidSemExportedIr(ir), /cards/);
});

test("assertValidSemExportedIr rejects malformed hook.ops and non-finite args", () => {
  const ir = minimalIr();
  ir.summons.push({
    id: 115,
    type: "summon",
    skills: [{ id: 115, hook: { ops: [{ args: [1] }] } }],
  });
  assert.throws(() => assertValidSemExportedIr(ir), /ops\[0\]/);

  const ir2 = minimalIr();
  ir2.summons.push({
    id: 115,
    type: "summon",
    skills: [{ id: 115, hook: { ops: [{ op: ":damage", args: [Number.NaN] }] } }],
  });
  assert.throws(() => assertValidSemExportedIr(ir2), /non-finite/);
});

test("assertValidSemExportedIr rejects malformed ir.queries and sexpr", () => {
  const ir = minimalIr();
  ir.queries.push({ id: 99, sexpr: [] });
  assert.throws(() => assertValidSemExportedIr(ir), /queries\[1\]\.queryId/);

  const ir2 = minimalIr();
  ir2.queries.push({ queryId: 99, expr: [] });
  assert.throws(() => assertValidSemExportedIr(ir2), /queries\[1\]\.sexpr/);
});

test("assertValidSemExportedIr rejects malformed filters, ast, stagedHooks, snippets, modifications, and symbols", () => {
  const cases: Array<[RegExp, (ir: ReturnType<typeof minimalIr>) => void]> = [
    [
      /filters\[0\]\.queries\[0\]/,
      (ir) => {
        ir.cards.push({
          id: 1,
          type: "eventCard",
          skills: [{ id: 1, hook: { filters: [{ queries: [{ id: 1 }] }] } }],
        });
      },
    ],
    [
      /filters\[0\]\.ast/,
      (ir) => {
        ir.cards.push({
          id: 1,
          type: "eventCard",
          skills: [{ id: 1, hook: { filters: [{ ast: "bad" }] } }],
        });
      },
    ],
    [
      /hook\.ast/,
      (ir) => {
        ir.cards.push({
          id: 1,
          type: "eventCard",
          skills: [{ id: 1, hook: { ast: 42 } }],
        });
      },
    ],
    [
      /stagedHooks\[0\]/,
      (ir) => {
        ir.cards.push({
          id: 1,
          type: "eventCard",
          stagedHooks: [{ ops: "bad" }],
        });
      },
    ],
    [
      /snippets\[0\]\.hook/,
      (ir) => {
        ir.cards.push({
          id: 1,
          type: "eventCard",
          snippets: [{ hook: { referencedSymbols: [] } }],
        });
      },
    ],
    [
      /\.type:/,
      (ir) => {
        ir.cards.push({ id: 1, type: 123 });
      },
    ],
    [
      /modifications\[0\]\.type/,
      (ir) => {
        ir.cards.push({ id: 1, type: "equipment", modifications: [{ type: 9 }] });
      },
    ],
    [
      /origin\.detailedEvent/,
      (ir) => {
        ir.cards.push({ id: 1, type: "eventCard", skills: [{ id: 1, origin: { detailedEvent: 7 } }] });
      },
    ],
    [
      /Unknown compiler builtin/,
      (ir) => {
        ir.cards.push({
          id: 1,
          type: "eventCard",
          skills: [{ id: 1, origin: { builtin: "bogusBuiltin" } }],
        });
      },
    ],
    [
      /initiativeConfig\.costSize/,
      (ir) => {
        ir.cards.push({
          id: 1,
          type: "eventCard",
          skills: [{ id: 1, initiativeConfig: { costSize: Number.POSITIVE_INFINITY } }],
        });
      },
    ],
    [
      /initiativeConfig\.targetQueries\[0\]/,
      (ir) => {
        ir.cards.push({
          id: 1,
          type: "eventCard",
          skills: [{ id: 1, initiativeConfig: { targetQueries: [{ id: 1 }] } }],
        });
      },
    ],
  ];
  for (const [pat, mutate] of cases) {
    const ir = minimalIr();
    mutate(ir);
    assert.throws(() => assertValidSemExportedIr(ir), pat);
  }
});

test("assertValidSemExportedIr validates real exported target/gts_ir.json when present", (t) => {
  const here = path.dirname(fileURLToPath(import.meta.url));
  const irPath = path.resolve(here, "../../../target/gts_ir.json");
  if (!fs.existsSync(irPath)) {
    if (process.env.RETAIM_REQUIRE_GTS_IR === "1") {
      assert.fail(`RETAIM_REQUIRE_GTS_IR=1 but ${irPath} is missing`);
    }
    t.skip(`target/gts_ir.json not present at ${irPath}`);
    return;
  }
  const raw = JSON.parse(fs.readFileSync(irPath, "utf8")) as unknown;
  const validated = assertValidSemExportedIr(raw);
  assert.ok(validated.characters.length >= 100);
  assert.ok(validated.cards.length >= 100);
});

test("BUILTIN_SPECS has unique codes/tokens and covers all builtins in target/gts_ir.json", (t) => {
  const entries = Object.entries(BUILTIN_SPECS);
  assert.equal(entries.length, 14);
  const codes = new Set<number>();
  const tokens = new Set<string>();
  for (const [name, spec] of entries) {
    assert.ok(!codes.has(spec.code), `duplicate code ${spec.code} on ${name}`);
    assert.ok(!tokens.has(spec.irToken), `duplicate irToken ${spec.irToken} on ${name}`);
    codes.add(spec.code);
    tokens.add(spec.irToken);
    assert.equal(requireBuiltinSpec(name).code, spec.code);
  }
  assert.throws(() => requireBuiltinSpec("nonExistentBuiltin"), /Unknown compiler builtin/);

  const here = path.dirname(fileURLToPath(import.meta.url));
  const irPath = path.resolve(here, "../../../target/gts_ir.json");
  if (!fs.existsSync(irPath)) {
    if (process.env.RETAIM_REQUIRE_GTS_IR === "1") {
      assert.fail(`RETAIM_REQUIRE_GTS_IR=1 but ${irPath} is missing`);
    }
    t.skip(`target/gts_ir.json not present at ${irPath}`);
    return;
  }
  const ir = assertValidSemExportedIr(JSON.parse(fs.readFileSync(irPath, "utf8")));
  const checkSkills = (skills: Array<{ origin?: { builtin?: string } }> | undefined) => {
    for (const sk of skills ?? []) {
      const b = sk.origin?.builtin;
      if (b) assert.ok(requireBuiltinSpec(b), `missing builtin ${b}`);
    }
  };
  for (const ch of ir.characters) checkSkills(ch.skills);
  for (const e of [...ir.cards, ...ir.summons, ...ir.statuses, ...ir.combatStatuses, ...ir.attachments]) {
    checkSkills(e.skills);
  }
  for (const top of ir.skills) {
    if (top.skill?.origin?.builtin) requireBuiltinSpec(top.skill.origin.builtin);
  }
});
