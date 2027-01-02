# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Extract CPU-only Linux x86_64 Py3.12 requirements from `train/uv.lock` for CI."""

from __future__ import annotations

import operator
import pathlib
import re
import sys
import tomllib

ENV = {
    "python_full_version": "3.12.0",
    "python_version": "3.12",
    "sys_platform": "linux",
    "os_name": "posix",
    "platform_system": "Linux",
    "platform_machine": "x86_64",
}
_VER_KEYS = {"python_full_version", "python_version"}
_OPS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "in": lambda a, b: a in b,
    "not in": lambda a, b: a not in b,
}
_TOK_RE = re.compile(
    r"\s*(?:(\(|\))|('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")|(not\s+in|==|!=|<=|>=|<|>|\bin\b|\band\b|\bor\b)|([A-Za-z_][A-Za-z0-9_]*))"
)
_SKIP_PREFIXES = ("cuda-", "nvidia-", "triton")


def _ver(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v))


def eval_marker(expr: str | None) -> bool:
    if not expr:
        return True
    tokens, pos = [], 0
    while pos < len(expr):
        m = _TOK_RE.match(expr, pos)
        if not m:
            raise ValueError(f"Unsupported marker syntax in {expr!r} at offset {pos}")
        if m.group(1):
            tokens.append(("PAREN", m.group(1)))
        elif m.group(2):
            tokens.append(("STR", m.group(2)[1:-1]))
        elif m.group(3):
            tokens.append(("OP", re.sub(r"\s+", " ", m.group(3))))
        else:
            tokens.append(("IDENT", m.group(4)))
        pos = m.end()
    idx = [0]

    def peek():
        return tokens[idx[0]] if idx[0] < len(tokens) else None

    def take():
        t = tokens[idx[0]]
        idx[0] += 1
        return t

    def parse_or() -> bool:
        val = parse_and()
        while peek() == ("OP", "or"):
            take()
            rhs = parse_and()
            val = val or rhs
        return val

    def parse_and() -> bool:
        val = parse_atom()
        while peek() == ("OP", "and"):
            take()
            rhs = parse_atom()
            val = val and rhs
        return val

    def parse_atom() -> bool:
        if peek() == ("PAREN", "("):
            take()
            val = parse_or()
            if take() != ("PAREN", ")"):
                raise ValueError(f"Unclosed '(' in marker {expr!r}")
            return val
        lk, lv = take()
        ok, ov = take()
        rk, rv = take()
        if ok != "OP" or ov not in _OPS:
            raise ValueError(f"Expected operator in marker {expr!r}, got {(ok, ov)}")
        lhs = ENV[lv] if lk == "IDENT" else lv
        rhs = ENV[rv] if rk == "IDENT" else rv
        is_ver = (lk == "IDENT" and lv in _VER_KEYS) or (rk == "IDENT" and rv in _VER_KEYS)
        if is_ver and ov not in ("in", "not in"):
            return bool(_OPS[ov](_ver(lhs), _ver(rhs)))
        return bool(_OPS[ov](lhs, rhs))

    result = parse_or()
    if idx[0] != len(tokens):
        raise ValueError(f"Trailing tokens in marker {expr!r}: {tokens[idx[0]:]}")
    return result


def main() -> None:
    reqs_path, torch_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    pyproj = tomllib.loads(pathlib.Path("pyproject.toml").read_text())
    lock = tomllib.loads(pathlib.Path("uv.lock").read_text())

    pkgs: dict[str, dict] = {}
    for p in lock["package"]:
        name = p["name"]
        if name == "retaim-train":
            continue
        markers = p.get("resolution-markers") or []
        if markers and not any(eval_marker(m) for m in markers):
            continue
        if name in pkgs:
            raise ValueError(f"Duplicate Linux x86_64 Py3.12 lock entry for {name!r}")
        pkgs[name] = p

    def active_deps(pkg: dict) -> list[str]:
        return [
            d["name"]
            for d in pkg.get("dependencies", [])
            if eval_marker(d.get("marker")) and not d["name"].startswith(_SKIP_PREFIXES)
        ]

    queue = ["safetensors", "numpy", "ruff"] + active_deps(pkgs["torch"])
    seen: set[str] = set()
    while queue:
        dep = queue.pop()
        if dep in seen or dep.startswith(_SKIP_PREFIXES) or dep == "torch":
            continue
        if dep not in pkgs:
            raise KeyError(f"Missing locked package for Linux x86_64 Py3.12: {dep!r}")
        seen.add(dep)
        for cname in active_deps(pkgs[dep]):
            if cname not in seen:
                queue.append(cname)

    lines = list(pyproj["build-system"]["requires"])
    lines.extend(f"{name}=={pkgs[name]['version']}" for name in sorted(seen))
    reqs_path.write_text("\n".join(lines) + "\n")

    torch_base = pkgs["torch"]["version"].split("+", 1)[0]
    torch_path.write_text(f"torch=={torch_base}+cpu\n")


if __name__ == "__main__":
    main()
