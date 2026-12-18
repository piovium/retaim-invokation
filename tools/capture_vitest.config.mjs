// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Custom Vitest config extending the upstream `genius-invokation` config with
// `tools/capture_upstream_tests.mjs` as an extra setupFile so we can capture
// every official upstream edge-case test trace without touching upstream files.

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

function resolveDefaultGiRepo() {
  const submodule = path.join(import.meta.dirname, "../vendor/genius-invokation");
  if (fs.existsSync(path.join(submodule, "vitest.config.ts"))) {
    return submodule;
  }
  return path.join(import.meta.dirname, "../../genius-invokation");
}

const giRepo = path.resolve(process.env.GI_REPO_DIR || resolveDefaultGiRepo());
const baseMod = await import(
  pathToFileURL(path.join(giRepo, "vitest.config.ts")).href
);
const base = baseMod.default;

export default {
  ...base,
  root: giRepo,
  test: {
    ...base.test,
    // Serialize file execution so `capture_upstream_tests.mjs` appends JSONL records deterministically without interleaving.
    fileParallelism: false,
    setupFiles: [
      ...(base.test?.setupFiles ?? []),
      path.join(import.meta.dirname, "capture_upstream_tests.mjs"),
    ],
    typecheck: {
      enabled: false,
    },
  },
};
