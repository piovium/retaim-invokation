#!/usr/bin/env python3
# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fast PreToolUse(run_command) safety guard for KOTH Metal lock, gh PII, and GCP Spot/budget."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

MAX_SCAN_BYTES = 1_048_576
GCP_FORCE_ASK_CUMULATIVE_USD = 740.0

KOTH_GPU_RE = re.compile(
    r"(?:retaim-infer-metal.*--ignored|--ignored.*retaim-infer-metal"
    r"|bench_v11_suite\.sh"
    r"|--native-metal\b)"
)
GH_MUTATE_RE = re.compile(
    r"\bgh\s+(?:(?:issue|pr)\s+(?:create|edit|comment)|release\s+(?:create|edit))\b"
)
GH_API_RE = re.compile(r"\bgh\s+api\b")
GH_API_MUTATE_FLAG_RE = re.compile(
    r"(?:(?:-X|--method)(?:=|\s+)(?:POST|PATCH|PUT)\b|(?:^|\s)(?:-f|-F|--raw-field|--input)(?:=|\s+))"
)
SEGMENT_SPLIT_RE = re.compile(r"(?:&&|\|\||[;|\n])")
FILE_ARG_RE = re.compile(
    r"(?:--body-file|--input|-F)(?:=|\s+)(\"[^\"]+\"|'[^']+'|\S+)"
)
PIPE_CAT_RE = re.compile(r"\bcat\s+(\"[^\"]+\"|'[^']+'|\S+)")
REDIRECT_IN_RE = re.compile(r"(?<![<>])<\s*(\"[^\"]+\"|'[^']+'|\S+)")

GCP_CREATE_RE = re.compile(r"\bgcloud\s+compute\s+(?:instances|tpus)\s+create\b")
GCP_GPU_MACHINE_RE = re.compile(
    r"--machine-type(?:=|\s+)(?:g4-|g2-|a2-|a3-)[^\s'\"]+", re.IGNORECASE
)
GCP_MULTI_GPU_RE = re.compile(
    r"--machine-type(?:=|\s+)(?:g4-standard-(?:96|192|384)|a3-[^\s'\"]+|a2-highgpu-[248]g)\b",
    re.IGNORECASE,
)
GCP_SPOT_RE = re.compile(
    r"(?:--provisioning-model(?:=|\s+)SPOT\b|--preemptible\b)", re.IGNORECASE
)

PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("home_path", re.compile(r"(?:/Users/|/home/)[A-Za-z0-9._-]+")),
    (
        "secret_token",
        re.compile(
            r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
            r"|AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9]{20,}"
            r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
        ),
    ),
    (
        "private_ip",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
            r"|192\.168\.\d{1,3}\.\d{1,3}"
            r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
            r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    ("guest_id", re.compile(r"\bguest-[A-Za-z0-9_-]{4,}\b")),
    ("room_id", re.compile(r"(?:--room[=\s]+|/rooms/)[A-Za-z0-9_-]{6,}")),
)


def _strip_quotes(val: str) -> str:
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def _find_pii(text: str) -> list[str]:
    return [name for name, pat in PII_PATTERNS if pat.search(text)]


def _read_text_capped(path: Path) -> str | None:
    try:
        if not path.is_file():
            return None
        with path.open("rb") as fh:
            data = fh.read(MAX_SCAN_BYTES)
        return data.decode("utf-8", errors="ignore")
    except OSError:
        return None


def _active_koth_from_launchctl(output: str) -> tuple[str, str] | None:
    for raw_line in output.splitlines():
        parts = raw_line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, _rc, label = parts
        if pid.isdigit() and label.startswith("org.piovium.retaim.koth-"):
            return (label, pid)
    return None


def _query_launchctl_list() -> str:
    if sys.platform != "darwin":
        return ""
    try:
        res = subprocess.run(
            ["launchctl", "list"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        return res.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _check_koth_gpu_lock(cmd: str, launchctl_output: str | None = None) -> dict[str, str] | None:
    if not KOTH_GPU_RE.search(cmd):
        return None
    if (
        "--native-metal" in cmd
        and "retaim-infer-metal" not in cmd
        and "bench_v11_suite.sh" not in cmd
        and re.search(r"\bkoth\b|--help\b", cmd)
    ):
        # Allow koth CLI management / --help invocations.
        return None
    output = _query_launchctl_list() if launchctl_output is None else launchctl_output
    active = _active_koth_from_launchctl(output)
    if active is None:
        return None
    label, pid = active
    return {
        "decision": "deny",
        "reason": (
            f"Blocked: live Metal KOTH ({label} PID {pid}) is running. "
            "Stop KOTH or use CPU `flex` backend."
        ),
    }


def _is_gh_mutating_segment(seg: str) -> bool:
    return bool(
        GH_MUTATE_RE.search(seg)
        or (GH_API_RE.search(seg) and GH_API_MUTATE_FLAG_RE.search(seg))
    )


def _check_gh_pii(cmd: str, agent_cwd: Path) -> dict[str, str] | None:
    segments = [s.strip() for s in SEGMENT_SPLIT_RE.split(cmd) if s.strip()]
    for idx, seg in enumerate(segments):
        if not _is_gh_mutating_segment(seg):
            continue
        hits = _find_pii(seg)
        if hits:
            return {
                "decision": "deny",
                "reason": (
                    f"Blocked by PII guard: matched [{', '.join(hits)}] in inline gh command. "
                    "Redact before posting."
                ),
            }
        uses_stdin = False
        for m in FILE_ARG_RE.finditer(seg):
            raw_arg = _strip_quotes(m.group(1))
            # gh api -F key=@path, key=-, or key=value
            if raw_arg.startswith("@"):
                raw_arg = raw_arg[1:]
            elif "=" in raw_arg:
                _, after_eq = raw_arg.split("=", 1)
                if after_eq == "-":
                    uses_stdin = True
                    continue
                if after_eq.startswith("@"):
                    raw_arg = after_eq[1:]
                else:
                    continue
            if raw_arg == "-":
                uses_stdin = True
                continue
            target = Path(raw_arg)
            if not target.is_absolute():
                target = agent_cwd / target
            content = _read_text_capped(target)
            if content is None:
                continue
            file_hits = _find_pii(content)
            if file_hits:
                return {
                    "decision": "deny",
                    "reason": (
                        f"Blocked by PII guard: matched [{', '.join(file_hits)}] in "
                        f"{target.name}. Redact before posting."
                    ),
                }
        candidate_files: list[str] = []
        for rm in REDIRECT_IN_RE.finditer(seg):
            candidate_files.append(_strip_quotes(rm.group(1)))
        if uses_stdin and idx > 0:
            for cm in PIPE_CAT_RE.finditer(segments[idx - 1]):
                candidate_files.append(_strip_quotes(cm.group(1)))
        for raw_p in candidate_files:
            target = Path(raw_p)
            if not target.is_absolute():
                target = agent_cwd / target
            content = _read_text_capped(target)
            if content is None:
                continue
            file_hits = _find_pii(content)
            if file_hits:
                return {
                    "decision": "deny",
                    "reason": (
                        f"Blocked by PII guard: matched [{', '.join(file_hits)}] in "
                        f"{target.name}. Redact before posting."
                    ),
                }
    return None


def _check_gcp_cost_gate(cmd: str, agent_cwd: Path) -> dict[str, str] | None:
    if not GCP_CREATE_RE.search(cmd):
        return None
    if GCP_MULTI_GPU_RE.search(cmd):
        return {
            "decision": "deny",
            "reason": (
                "Blocked by GCP safety gate: unapproved multi-GPU VM requested. "
                "Use single-GPU Spot g4-standard-48 unless explicitly overridden."
            ),
        }
    if GCP_GPU_MACHINE_RE.search(cmd) and not GCP_SPOT_RE.search(cmd):
        return {
            "decision": "deny",
            "reason": (
                "Blocked by GCP safety gate: GPU VM launch missing "
                "--provisioning-model=SPOT (or --preemptible)."
            ),
        }
    active_lock = agent_cwd / "runs" / "active_vm.json"
    if active_lock.is_file():
        try:
            lock_data = json.loads(active_lock.read_text(encoding="utf-8"))
            if isinstance(lock_data, dict) and lock_data.get("status") == "running":
                vm = str(lock_data.get("vm") or "unknown")
                return {
                    "decision": "deny",
                    "reason": (
                        f"Blocked by active VM lock: runs/active_vm.json shows {vm} running. "
                        "Delete/verify teardown before launching a second VM."
                    ),
                }
        except (OSError, json.JSONDecodeError):
            pass
    spend_file = agent_cwd / "runs" / "v12_spend_usd.json"
    if spend_file.is_file():
        try:
            spend_data = json.loads(spend_file.read_text(encoding="utf-8"))
            total = float(spend_data.get("total_usd", 0.0)) if isinstance(spend_data, dict) else 0.0
            if total >= GCP_FORCE_ASK_CUMULATIVE_USD:
                return {
                    "decision": "force_ask",
                    "reason": (
                        f"GCP budget gate: cumulative v12 spend ${total:.2f} >= "
                        f"${GCP_FORCE_ASK_CUMULATIVE_USD:.0f} (50% of SGD 2,000 cap). "
                        "Confirm before launching another GPU VM."
                    ),
                }
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    return {"decision": "allow"}


def evaluate_payload(
    payload: dict[str, Any], *, launchctl_output: str | None = None
) -> dict[str, str]:
    tc = payload.get("toolCall") or {}
    if not isinstance(tc, dict):
        return {}
    args = tc.get("args")
    if not isinstance(args, dict):
        args = tc.get("arguments")
    if not isinstance(args, dict):
        return {}
    cmd = args.get("CommandLine") or ""
    if not isinstance(cmd, str) or not cmd.strip():
        return {}
    agent_cwd = Path(payload.get("cwd") or ".")

    koth_res = _check_koth_gpu_lock(cmd, launchctl_output=launchctl_output)
    if koth_res is not None:
        return koth_res
    pii_res = _check_gh_pii(cmd, agent_cwd=agent_cwd)
    if pii_res is not None:
        return pii_res
    gcp_res = _check_gcp_cost_gate(cmd, agent_cwd=agent_cwd)
    if gcp_res is not None:
        return gcp_res
    return {}


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
        out = evaluate_payload(payload)
        sys.stdout.write(json.dumps(out))
    except Exception as exc:  # noqa: BLE001 - top-level fail-open hook safeguard
        sys.stderr.write(f"pre_tool_guard error: {exc}\n")
        sys.stdout.write("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
