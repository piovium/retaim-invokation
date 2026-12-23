# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Wave E1 Spot-VM resilience primitives:
- `SpotPreemptionWatcher`: 1 Hz GCP metadata preemption poller + SIGTERM/SIGINT latch.
- `save_optimizer_safetensors` / `load_optimizer_safetensors`: zero-pickle pure-`.safetensors`
  optimizer state persistence for `AdamW`, `Muon`, and `SlicedMuon`.
- `AtomicGenerationWriter`: generation-atomic `<stem>_gen/u{upd:06d}/` async background writer
  with atomic `LATEST.json` pointer + optional async GCS sync.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

GCP_PREEMPT_URL = "http://metadata.google.internal/computeMetadata/v1/instance/preempted"


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class SpotPreemptionWatcher:
    """1 Hz GCP Spot preemption metadata poller + SIGTERM/SIGINT graceful-exit latch.

    Auto-disables HTTP polling after 2 consecutive non-GCP connection failures so local
    workstations incur zero network noise while keeping signal handling active.
    """

    def __init__(self, poll_interval_s: float = 1.0, enable_gcp_poll: bool = True) -> None:
        self._poll_interval_s = max(0.2, poll_interval_s)
        self._stop_event = threading.Event()
        self._preempt_event = threading.Event()
        self._reason: str = ""
        self._thread: threading.Thread | None = None
        self._prev_sigterm = None
        self._prev_sigint = None
        self._enable_gcp_poll = enable_gcp_poll

    def start(self) -> None:
        def _handle_sig(signum: int, _frame: Any) -> None:
            sig_name = signal.Signals(signum).name
            self._trigger(f"signal:{sig_name}")

        if threading.current_thread() is threading.main_thread():
            self._prev_sigterm = signal.signal(signal.SIGTERM, _handle_sig)
            self._prev_sigint = signal.signal(signal.SIGINT, _handle_sig)

        if self._enable_gcp_poll:
            self._thread = threading.Thread(
                target=self._poll_loop, name="gcp-spot-watcher", daemon=True
            )
            self._thread.start()

    def _trigger(self, reason: str) -> None:
        if not self._reason:
            self._reason = reason
        self._preempt_event.set()

    def _poll_loop(self) -> None:
        consec_failures = 0
        while not self._stop_event.is_set() and not self._preempt_event.is_set():
            try:
                req = urllib.request.Request(
                    GCP_PREEMPT_URL, headers={"Metadata-Flavor": "Google"}
                )
                with urllib.request.urlopen(req, timeout=0.5) as resp:
                    body = resp.read().decode("utf-8", errors="ignore").strip().upper()
                consec_failures = 0
                if body == "TRUE":
                    self._trigger("gcp_metadata:preempted")
                    return
            except (urllib.error.URLError, TimeoutError, OSError):
                consec_failures += 1
                if consec_failures >= 2:
                    # Non-GCP host (local Mac/Linux dev); stop HTTP polling cleanly.
                    return
            self._stop_event.wait(self._poll_interval_s)

    def should_stop(self) -> bool:
        return self._preempt_event.is_set()

    @property
    def reason(self) -> str:
        return self._reason

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if threading.current_thread() is threading.main_thread():
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
                self._prev_sigterm = None
            if self._prev_sigint is not None:
                signal.signal(signal.SIGINT, self._prev_sigint)
                self._prev_sigint = None


def _pack_optimizer_tensors(
    optimizers: list[torch.optim.Optimizer],
    extra_tensors: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Flatten optimizer state dicts into a pure-tensor map + JSON metadata (zero pickle)."""
    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, Any] = {"optimizers": []}
    for oi, opt in enumerate(optimizers):
        sd = opt.state_dict()
        state_meta: dict[str, dict[str, Any]] = {}
        for pid, pstate in sd["state"].items():
            pid_s = str(pid)
            p_meta: dict[str, Any] = {}
            for k, v in pstate.items():
                if isinstance(v, torch.Tensor):
                    t_key = f"opt{oi}.p{pid_s}.{k}"
                    t_cpu = v.detach().cpu().contiguous()
                    if t_cpu.ndim == 0:
                        t_cpu = t_cpu.reshape(1)
                        p_meta[k] = {"tensor": t_key, "scalar": True}
                    else:
                        p_meta[k] = {"tensor": t_key, "scalar": False}
                    tensors[t_key] = t_cpu
                else:
                    p_meta[k] = {"value": v}
            state_meta[pid_s] = p_meta
        # Sanitize param_groups (JSON-only; convert any tensor lr to float)
        pg_meta = []
        for g in sd["param_groups"]:
            g_clean = {}
            for gk, gv in g.items():
                if isinstance(gv, torch.Tensor):
                    g_clean[gk] = float(gv.item())
                elif isinstance(gv, tuple):
                    g_clean[gk] = list(gv)
                else:
                    g_clean[gk] = gv
            pg_meta.append(g_clean)
        meta["optimizers"].append(
            {
                "class": type(opt).__name__,
                "state": state_meta,
                "param_groups": pg_meta,
            }
        )

    if extra_tensors:
        for ek, ev in extra_tensors.items():
            t_cpu = ev.detach().cpu().contiguous()
            tensors[f"extra.{ek}"] = t_cpu
    if not tensors:
        tensors["_empty"] = torch.zeros((1,), dtype=torch.float32)
    return tensors, meta


def save_optimizer_safetensors(
    path: Path,
    optimizers: list[torch.optim.Optimizer],
    extra_tensors: dict[str, torch.Tensor] | None = None,
) -> None:
    """Save optimizer states + auxiliary tensors atomically as pure `.safetensors` (zero pickle)."""
    tensors, meta = _pack_optimizer_tensors(optimizers, extra_tensors)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    st_save_file(tensors, str(tmp), metadata={"opt_meta_json": json.dumps(meta)})
    os.replace(tmp, path)


def load_optimizer_safetensors(
    path: Path,
    optimizers: list[torch.optim.Optimizer],
) -> dict[str, torch.Tensor]:
    """Restore optimizer states from `.safetensors` and return any `extra.*` tensors."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
    if "opt_meta_json" not in raw_meta:
        raise ValueError(f"missing `opt_meta_json` metadata in {path}")
    meta = json.loads(raw_meta["opt_meta_json"])
    tensors = st_load_file(str(path), device="cpu")

    saved_opts = meta["optimizers"]
    if len(saved_opts) != len(optimizers):
        raise ValueError(
            f"optimizer count mismatch in {path}: saved={len(saved_opts)} vs active={len(optimizers)}"
        )

    for opt, o_meta in zip(optimizers, saved_opts):
        if type(opt).__name__ != o_meta["class"]:
            raise ValueError(
                f"optimizer class mismatch: saved={o_meta['class']} vs active={type(opt).__name__}"
            )
        restored_state: dict[int, dict[str, Any]] = {}
        for pid_s, p_meta in o_meta["state"].items():
            p_dict: dict[str, Any] = {}
            for k, spec in p_meta.items():
                if "tensor" in spec:
                    t = tensors[spec["tensor"]]
                    if spec.get("scalar", False):
                        t = t.reshape(())
                    p_dict[k] = t
                else:
                    p_dict[k] = spec["value"]
            restored_state[int(pid_s)] = p_dict
        restored_pgs = []
        for g in o_meta["param_groups"]:
            g_fix = dict(g)
            if "betas" in g_fix and isinstance(g_fix["betas"], list):
                g_fix["betas"] = tuple(g_fix["betas"])
            restored_pgs.append(g_fix)
        opt.load_state_dict({"state": restored_state, "param_groups": restored_pgs})

    extras: dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        if k.startswith("extra."):
            extras[k[len("extra.") :]] = v
    return extras


class AsyncGenerationCheckpointer:
    """Single-slot background generation-atomic checkpointer with optional GCS sync."""

    def __init__(self, gcs_prefix: str | None = None, keep_generations: int = 3) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt-io")
        self._pending: Future[None] | None = None
        self._gcs_prefix = gcs_prefix.rstrip("/") if gcs_prefix else None
        self._keep_generations = max(1, keep_generations)

    def wait(self) -> None:
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    def submit_generation(
        self,
        gen_root: Path,
        update: int,
        files_fn,
    ) -> None:
        """Wait for any prior write, then serialize generation `u{update:06d}` asynchronously."""
        self.wait()
        gen_dir = gen_root / f"u{update:06d}"

        def _worker() -> None:
            t0 = time.perf_counter()
            gen_dir.mkdir(parents=True, exist_ok=True)
            files_fn(gen_dir)
            write_json_atomic(
                gen_root / "LATEST.json",
                {"update": update, "dir": gen_dir.name, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
            )
            # Prune old generation dirs beyond `keep_generations`
            existing = sorted(
                [p for p in gen_root.iterdir() if p.is_dir() and p.name.startswith("u")],
                key=lambda p: p.name,
            )
            for old_dir in existing[: -self._keep_generations]:
                for child in old_dir.iterdir():
                    child.unlink(missing_ok=True)
                old_dir.rmdir()
            if self._gcs_prefix:
                subprocess.run(
                    ["gcloud", "storage", "cp", "-r", str(gen_dir), f"{self._gcs_prefix}/"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                subprocess.run(
                    ["gcloud", "storage", "cp", str(gen_root / "LATEST.json"), f"{self._gcs_prefix}/LATEST.json"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            _ = time.perf_counter() - t0

        self._pending = self._pool.submit(_worker)

    def close(self) -> None:
        self.wait()
        self._pool.shutdown(wait=True)
