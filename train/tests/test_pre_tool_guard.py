# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for .agents/hooks/pre_tool_guard.py and session_start_hint.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOKS_DIR = REPO_ROOT / ".agents" / "hooks"
GUARD_PATH = HOOKS_DIR / "pre_tool_guard.py"
HINT_PATH = HOOKS_DIR / "session_start_hint.py"


def _load_guard() -> Any:
    spec = importlib.util.spec_from_file_location("pre_tool_guard", GUARD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPreToolGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.guard = _load_guard()

    def _eval(
        self,
        cmd: str,
        *,
        cwd: Path | None = None,
        launchctl_output: str = "",
        use_legacy_arguments_key: bool = False,
    ) -> dict[str, str]:
        args_key = "arguments" if use_legacy_arguments_key else "args"
        payload = {
            "cwd": str(cwd or REPO_ROOT),
            "toolCall": {"name": "run_command", args_key: {"CommandLine": cmd}},
        }
        out = self.guard.evaluate_payload(payload, launchctl_output=launchctl_output)
        self.assertLessEqual(set(out.keys()), {"decision", "reason"})
        return out

    def test_koth_metal_lock_distinguishes_idle_dash_from_numeric_pid(self) -> None:
        idle = "PID\tStatus\tLabel\n-\t0\torg.piovium.retaim.koth-blue\n"
        live = "PID\tStatus\tLabel\n-\t0\torg.piovium.retaim.koth-blue\n6827\t0\torg.piovium.retaim.koth-green\n"
        cmd = "cargo test -p retaim-infer-metal -- --ignored"
        self.assertEqual(self._eval(cmd, launchctl_output=idle), {})
        res = self._eval(cmd, launchctl_output=live)
        self.assertEqual(res.get("decision"), "deny")
        self.assertIn("koth-green", res.get("reason", ""))
        self.assertEqual(
            self._eval("retaim-ai koth --help --native-metal", launchctl_output=live), {}
        )

    def test_gh_readonly_allowed_and_body_file_resolved_from_cwd(self) -> None:
        self.assertEqual(
            self._eval("gh issue view 25 --json body"), {}
        )
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "dirty.md").write_text("path=/Users/alice/repo\n", encoding="utf-8")
            (d / "clean.md").write_text(
                "Policy: never leak literal `/Users/` or `guest-*`.\n", encoding="utf-8"
            )
            res_dirty = self._eval("gh issue comment 25 --body-file dirty.md", cwd=d)
            self.assertEqual(res_dirty.get("decision"), "deny")
            self.assertIn("home_path", res_dirty.get("reason", ""))
            self.assertNotIn("alice", res_dirty.get("reason", ""))
            self.assertEqual(self._eval("gh issue comment 25 --body-file clean.md", cwd=d), {})

    def test_gh_inline_pii_and_pipe_cat_blocked(self) -> None:
        self.assertEqual(
            self._eval("gh issue comment 25 --body 'ip 192.168.1.42'").get("decision"),
            "deny",
        )
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "note.md").write_text("user guest-abc12345\n", encoding="utf-8")
            res = self._eval("cat note.md | gh api -X POST repos/o/r/issues/1/comments -F body=-", cwd=d)
            self.assertEqual(res.get("decision"), "deny")
            self.assertIn("guest_id", res.get("reason", ""))

    def test_gcp_cost_and_safety_gate_autonomous_spot_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "runs").mkdir()
            valid = (
                "gcloud compute instances create retaim-v12 "
                "--machine-type=g4-standard-48 --provisioning-model=SPOT --zone=asia-southeast1-c"
            )
            no_spot = (
                "gcloud compute instances create retaim-v12 "
                "--machine-type=g4-standard-48 --zone=asia-southeast1-c"
            )
            multi = (
                "gcloud compute instances create retaim-v12 "
                "--machine-type=g4-standard-96 --provisioning-model=SPOT --zone=asia-southeast1-c"
            )
            self.assertEqual(self._eval(no_spot, cwd=d).get("decision"), "deny")
            self.assertEqual(self._eval(multi, cwd=d).get("decision"), "deny")
            self.assertEqual(self._eval(valid, cwd=d).get("decision"), "allow")

            (d / "runs" / "active_vm.json").write_text(
                json.dumps({"vm": "retaim-old", "status": "running"}), encoding="utf-8"
            )
            self.assertEqual(self._eval(valid, cwd=d).get("decision"), "deny")

            (d / "runs" / "active_vm.json").write_text(
                json.dumps({"vm": "retaim-old", "status": "deleted"}), encoding="utf-8"
            )
            (d / "runs" / "v12_spend_usd.json").write_text(
                json.dumps({"total_usd": 740.0}), encoding="utf-8"
            )
            self.assertEqual(self._eval(valid, cwd=d).get("decision"), "force_ask")

    def test_cli_subprocess_strict_protojson_and_session_hint(self) -> None:
        payload = {
            "cwd": str(REPO_ROOT),
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "gh issue view 4"},
            },
        }
        proc = subprocess.run(
            [sys.executable, str(GUARD_PATH)],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed, {})

        hint = subprocess.run(
            [sys.executable, str(HINT_PATH)],
            input="{}",
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        self.assertEqual(hint.returncode, 0)
        hint_data = json.loads(hint.stdout)
        self.assertIn("injectSteps", hint_data)


if __name__ == "__main__":
    unittest.main()
