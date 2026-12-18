// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

import { spawnSync } from "node:child_process";
import console from "node:console";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { CapturedTraceRecord } from "./capture_upstream.ts";

interface CliOptions {
  readonly giRepo: string;
  readonly outPath: string;
  readonly testFilter: string[];
}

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

function parseArgs(argv: readonly string[]): CliOptions {
  let giRepo =
    process.env.GI_REPO || process.env.GI_REPO_DIR || resolveDefaultGiRepo();
  let outPath =
    process.env.UPSTREAM_TRACE_OUT ||
    path.resolve(import.meta.dirname, "../../../target/upstream_traces.jsonl");
  const testFilter: string[] = [];

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === "--gi-repo" && i + 1 < argv.length) {
      giRepo = argv[++i]!;
    } else if (arg.startsWith("--gi-repo=")) {
      giRepo = arg.slice("--gi-repo=".length);
    } else if ((arg === "--out" || arg === "-o") && i + 1 < argv.length) {
      outPath = argv[++i]!;
    } else if (arg.startsWith("--out=")) {
      outPath = arg.slice("--out=".length);
    } else {
      testFilter.push(arg);
    }
  }

  return {
    giRepo: path.resolve(giRepo),
    outPath: path.resolve(outPath),
    testFilter,
  };
}

function main(): void {
  const startedAt = performance.now();
  const opts = parseArgs(process.argv.slice(2));
  const vitestBin = path.join(opts.giRepo, "node_modules/.bin/vitest");
  const vitestConfig = path.join(import.meta.dirname, "vitest.config.ts");

  if (!fs.existsSync(vitestBin)) {
    console.error(`vitest binary not found at ${vitestBin}`);
    process.exit(1);
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "retaim-capture-"));
  try {
    const vitestArgs = [
      "run",
      "--config",
      vitestConfig,
      ...(opts.testFilter.length > 0
        ? opts.testFilter
        : ["packages/test/__tests__"]),
    ];

    const result = spawnSync(vitestBin, vitestArgs, {
      cwd: opts.giRepo,
      stdio: "inherit",
      env: {
        ...process.env,
        GI_REPO: opts.giRepo,
        GI_REPO_DIR: opts.giRepo,
        UPSTREAM_TRACE_OUT_DIR: tmpDir,
      },
    });

    if (result.status !== 0) {
      console.error(
        `Vitest exited with code ${result.status ?? "unknown"} (signal: ${result.signal ?? "none"})`,
      );
      process.exit(result.status ?? 1);
    }

    const workerFiles = fs
      .readdirSync(tmpDir)
      .filter((f) => f.endsWith(".jsonl"))
      .sort();

    const records: {
      readonly line: string;
      readonly parsed: CapturedTraceRecord;
      readonly order: number;
    }[] = [];

    let order = 0;
    for (const file of workerFiles) {
      const content = fs.readFileSync(path.join(tmpDir, file), "utf8");
      for (const rawLine of content.split("\n")) {
        const line = rawLine.trim();
        if (!line) {
          continue;
        }
        const parsed = JSON.parse(line) as CapturedTraceRecord;
        records.push({ line, parsed, order: order++ });
      }
    }

    records.sort((a, b) => {
      const byFile = a.parsed.file.localeCompare(b.parsed.file);
      if (byFile !== 0) {
        return byFile;
      }
      const byName = a.parsed.test_name.localeCompare(b.parsed.test_name);
      if (byName !== 0) {
        return byName;
      }
      return a.order - b.order;
    });

    fs.mkdirSync(path.dirname(opts.outPath), { recursive: true });
    fs.writeFileSync(
      opts.outPath,
      records.map((r) => r.line).join("\n") + (records.length > 0 ? "\n" : ""),
    );

    const currentRecords = records.filter((r) => r.parsed.is_current_version);
    const nonCurrentRecords = records.filter(
      (r) => !r.parsed.is_current_version,
    );
    const selectCardCurrent = currentRecords.filter((r) =>
      r.parsed.steps.some(
        (s) => s.kind === "rpc" && s.rpc.kind === "select_card",
      ),
    );
    const injectedMutateCurrent = currentRecords.filter((r) =>
      r.parsed.steps.some((s) => s.kind === "injected_mutate"),
    );
    const recoveredFocus = currentRecords.filter((r) =>
      ["baizhu.test.tsx", "fell_dragon.test.tsx", "tartaglia.test.tsx"].includes(
        r.parsed.file,
      ),
    );

    const elapsedSec = ((performance.now() - startedAt) / 1000).toFixed(2);
    console.log(
      `\nCaptured ${records.length} traces (${currentRecords.length} current v7.3.0, ${nonCurrentRecords.length} non-current) across ${workerFiles.length} worker file(s) in ${elapsedSec}s -> ${opts.outPath}`,
    );
    console.log(
      `  Current v7.3.0 highlights: select_card=${selectCardCurrent.length}, injected_mutate=${injectedMutateCurrent.length}, baizhu/fell_dragon/tartaglia=${recoveredFocus.length}`,
    );
    if (recoveredFocus.length > 0) {
      for (const r of recoveredFocus) {
        console.log(`    [v7.3.0] ${r.parsed.file} :: ${r.parsed.test_name}`);
      }
    }
    if (nonCurrentRecords.length > 0) {
      console.log(`  Non-current traces (${nonCurrentRecords.length}):`);
      for (const r of nonCurrentRecords) {
        console.log(
          `    [skip] ${r.parsed.file} :: ${r.parsed.test_name} (${r.parsed.version_mismatch_reason})`,
        );
      }
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main();
