// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import type { ViteUserConfig } from "vitest/config";

function resolveDefaultGiRepo(): string {
  const submodule = path.resolve(
    import.meta.dirname,
    "../../../vendor/genius-invokation",
  );
  if (fs.existsSync(path.join(submodule, "vitest.config.ts"))) {
    return submodule;
  }
  return path.resolve(import.meta.dirname, "../../../../genius-invokation");
}

const giRepo = path.resolve(
  process.env.GI_REPO || process.env.GI_REPO_DIR || resolveDefaultGiRepo(),
);

const baseMod = (await import(
  pathToFileURL(path.join(giRepo, "vitest.config.ts")).href
)) as { default: ViteUserConfig };
const base = baseMod.default;

const existingSetupFiles = base.test?.setupFiles;
const setupFilesList = Array.isArray(existingSetupFiles)
  ? existingSetupFiles
  : existingSetupFiles
    ? [existingSetupFiles]
    : [];

const config: ViteUserConfig = {
  ...base,
  root: giRepo,
  test: {
    ...base.test,
    fileParallelism: true,
    isolate: false,
    setupFiles: [
      ...setupFilesList,
      path.join(import.meta.dirname, "capture_upstream.ts"),
    ],
    typecheck: {
      enabled: false,
    },
  },
};

export default config;
