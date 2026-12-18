// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Custom Vitest config extending the upstream `genius-invokation` config with
// `tools/capture_upstream_tests.mjs` as an extra setupFile so we can capture
// every official upstream edge-case test trace without touching upstream files.

import path from "node:path";
import { pathToFileURL } from "node:url";

const giRepo = path.resolve(
  process.env.GI_REPO_DIR ||
    path.join(import.meta.dirname, "../../genius-invokation"),
);
const baseMod = await import(
  pathToFileURL(path.join(giRepo, "vitest.config.ts")).href
);
const base = baseMod.default;

export default {
  ...base,
  test: {
    ...base.test,
    setupFiles: [
      ...(base.test?.setupFiles ?? []),
      path.join(import.meta.dirname, "capture_upstream_tests.mjs"),
    ],
    typecheck: {
      enabled: false,
    },
  },
};
