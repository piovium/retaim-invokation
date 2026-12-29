#!/usr/bin/env python3
# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lightweight SessionStart hook reminding agents of scoped AGENTS.md and ledgers."""

from __future__ import annotations

import json
import sys


def main() -> int:
    try:
        raw = sys.stdin.read()
        if raw.strip():
            json.loads(raw)
        out = {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": (
                            "[v12 Guard] Before editing crates/retaim-search/, train/, "
                            "crates/retaim-infer-metal/, or ts/src/compiler/, read its local "
                            "AGENTS.md. Reconcile docs/EMPIRICAL_LEDGER.md & docs/META_LOG.md; "
                            "check Issue #26 V12_STATE on takeover."
                        )
                    }
                }
            ]
        }
        sys.stdout.write(json.dumps(out))
    except Exception as exc:  # noqa: BLE001 - top-level fail-open hook safeguard
        sys.stderr.write(f"session_start_hint error: {exc}\n")
        sys.stdout.write("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
