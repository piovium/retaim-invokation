# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Local v7.3 Card Grounding & Strict Proposal Validator for LLM `ReEvo / LMX` Deck Mutations.

Eliminates LLM card-text hallucination by loading exact compiled v7.3 character skills and
obtainable action-card descriptions directly from `vendor/genius-invokation/packages/assets-manager`,
emitting compact `<5k`-token JSON prompts paired with simulator card telemetry, and hard-validating
every proposed swap via `native.encode_share_code_strict`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ASSETS_DATA_DIR = (
    REPO_ROOT
    / "vendor"
    / "genius-invokation"
    / "packages"
    / "assets-manager"
    / "src"
    / "data"
)

_COST_SHORT: dict[str, str] = {
    "GCG_COST_DICE_SAME": "同",
    "GCG_COST_DICE_VOID": "黑",
    "GCG_COST_DICE_CRYO": "冰",
    "GCG_COST_DICE_HYDRO": "水",
    "GCG_COST_DICE_PYRO": "火",
    "GCG_COST_DICE_ELECTRO": "雷",
    "GCG_COST_DICE_ANEMO": "风",
    "GCG_COST_DICE_GEO": "岩",
    "GCG_COST_DICE_DENDRO": "草",
    "GCG_COST_ENERGY": "能",
    "GCG_COST_LEGEND": "秘",
}


def _clean_text(text: str | None) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<[^>]+>", "", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _format_cost(play_cost: list[dict[str, Any]] | None) -> str:
    if not play_cost:
        return "0"
    parts: list[str] = []
    for item in play_cost:
        ctype = str(item.get("type", ""))
        cnt = int(item.get("count", 0))
        if cnt <= 0:
            continue
        short = _COST_SHORT.get(ctype, ctype.replace("GCG_COST_", ""))
        parts.append(f"{cnt}{short}")
    return "+".join(parts) if parts else "0"


def _short_tags(tags: list[str] | None) -> str:
    if not tags:
        return ""
    out = [str(t).replace("GCG_TAG_", "") for t in tags if t]
    return ",".join(out)


class CardFactStore:
    """Exact local v7.3 character + action-card text lookup from `vendor/genius-invokation`."""

    def __init__(
        self,
        chars_by_id: dict[int, dict[str, Any]],
        entities_by_id: dict[int, dict[str, Any]],
        lang: str = "CHS",
    ) -> None:
        self.chars_by_id = chars_by_id
        self.entities_by_id = entities_by_id
        self.lang = lang

    @classmethod
    def load(cls, data_dir: Path | None = None, *, lang: str = "CHS") -> CardFactStore:
        base = (data_dir or DEFAULT_ASSETS_DATA_DIR) / lang
        chars_p = base / "characters.json"
        ents_p = base / "entities.json"
        if not chars_p.is_file() or not ents_p.is_file():
            raise FileNotFoundError(f"card grounding JSONs not found under {base}")
        chars_raw = json.loads(chars_p.read_text(encoding="utf-8"))
        ents_raw = json.loads(ents_p.read_text(encoding="utf-8"))
        chars_by_id = {int(c["id"]): c for c in chars_raw if isinstance(c, dict) and "id" in c}
        ents_by_id = {int(e["id"]): e for e in ents_raw if isinstance(e, dict) and "id" in e}
        return cls(chars_by_id, ents_by_id, lang=lang)

    def format_character(self, char_id: int) -> str:
        c = self.chars_by_id.get(int(char_id))
        if c is None:
            return f"[{char_id}] (unknown character)"
        name = c.get("name") or c.get("englishName") or str(char_id)
        tags = _short_tags(c.get("tags"))
        lines = [f"### [{char_id}] {name} ({tags})"]
        for sk in c.get("skills", []):
            if sk.get("hidden"):
                continue
            sk_name = sk.get("name", "")
            sk_type = str(sk.get("type", "")).replace("GCG_SKILL_TAG_", "")
            cost = _format_cost(sk.get("playCost"))
            desc = _clean_text(sk.get("description") or sk.get("rawDescription"))
            lines.append(f"  - {sk_type} {sk_name} [{cost}]: {desc}")
        return "\n".join(lines)

    def format_action_card(
        self,
        card_id: int,
        *,
        copies: int | None = None,
        telemetry: list[int] | tuple[int, int, int] | None = None,
    ) -> str:
        e = self.entities_by_id.get(int(card_id))
        prefix = f"{copies}x " if copies is not None else ""
        if e is None:
            return f"- {prefix}[{card_id}] (unknown card)"
        name = e.get("name") or e.get("englishName") or str(card_id)
        cost = _format_cost(e.get("playCost"))
        tags = _short_tags(e.get("tags"))
        desc = _clean_text(e.get("description") or e.get("playingDescription"))
        tel_str = ""
        if telemetry is not None and len(telemetry) >= 3:
            p, t, s = int(telemetry[0]), int(telemetry[1]), int(telemetry[2])
            tot = p + t
            burn_pct = (100.0 * t / tot) if tot > 0 else 0.0
            tel_str = f" | play={p} tune={t}({burn_pct:.0f}%) stuck={s}"
        tag_part = f" {{{tags}}}" if tags else ""
        return f"- {prefix}[{card_id}] {name} [{cost}]{tag_part}{tel_str}: {desc}"

    def build_reevo_prompt(
        self,
        chars: tuple[int, int, int] | list[int],
        current_cards: list[int] | tuple[int, ...],
        legal_shortlist: list[int],
        *,
        card_telemetry: dict[int, list[int]] | None = None,
        losing_matchups: list[str] | None = None,
        max_shortlist: int = 50,
        num_proposals: int = 5,
    ) -> str:
        """Build a compact grounded prompt for LLM `ReEvo / LMX` package-swap synthesis."""
        if len(chars) != 3:
            raise ValueError(f"chars must have length 3, got {len(chars)}")
        counts = Counter(int(c) for c in current_cards)
        tel = card_telemetry or {}

        sections: list[str] = [
            "You are a Genius Invokation TCG (v7.3) deckbuilding optimizer.",
            "Use ONLY the exact card IDs and rules text listed below. Do NOT invent card effects.",
            "Respect strict rules: 30 cards total, max 2 copies per card, max 1 Arcane Legend, max 1 Elemental Blessing.",
            "",
            "## Team Characters",
            *[self.format_character(int(cid)) for cid in chars],
            "",
            "## Current 30-Card Deck (with simulator play/tune/stuck telemetry)",
        ]
        for cid, cnt in sorted(counts.items()):
            sections.append(
                self.format_action_card(cid, copies=cnt, telemetry=tel.get(cid))
            )

        if losing_matchups:
            sections.append("")
            sections.append("## Priority Weak Matchups")
            for row in losing_matchups[:8]:
                sections.append(f"- {row}")

        sections.append("")
        sections.append("## Legal Candidate Cards (shortlist)")
        shown = 0
        for cid in legal_shortlist:
            ci = int(cid)
            if counts.get(ci, 0) >= 2:
                continue
            sections.append(self.format_action_card(ci))
            shown += 1
            if shown >= max_shortlist:
                break

        sections.extend(
            [
                "",
                "## Task",
                f"Propose up to {num_proposals} cohesive 1/2/4/6-card swaps (including 1-of tech or 2->1+1 splits).",
                'Output strict JSON ONLY: {"proposals": [{"remove": [id, ...], "add": [id, ...], "rationale": "..."}]}',
                "Every proposal must satisfy len(remove) == len(add) >= 1 and use only IDs from the lists above.",
            ]
        )
        return "\n".join(sections)


def _extract_json_dict(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Robustly extract the proposal JSON dict even when prose mentions `{TAG}` braces."""
    decoder = json.JSONDecoder()
    # 1. Prefer fenced ```json ... ``` blocks first.
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE):
        block = m.group(1).strip()
        try:
            obj = json.loads(block)
            if isinstance(obj, dict) and "proposals" in obj:
                return obj, None
        except json.JSONDecodeError:
            pass

    # 2. Scan every `{` offset via JSONDecoder.raw_decode, preferring a dict with `"proposals"`.
    first_dict: dict[str, Any] | None = None
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end_idx = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                if "proposals" in obj:
                    return obj, None
                if first_dict is None:
                    first_dict = obj
            pos = max(idx + 1, end_idx)
        except json.JSONDecodeError:
            pos = idx + 1
    if first_dict is not None:
        return first_dict, None
    return None, "no valid JSON object found in response"


def parse_and_validate_proposals(
    chars: tuple[int, int, int] | list[int],
    base_cards: list[int] | tuple[int, ...],
    raw_response: str | dict[str, Any],
    *,
    filter_weapons: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse LLM JSON proposals and hard-validate every candidate via `legal_cards_for_team` +
    `encode_share_code_strict`."""
    from retaim_train import _retaim_native as native

    char_list = [int(c) for c in chars]
    if len(char_list) != 3 or len(base_cards) != 30:
        raise ValueError("chars must have length 3 and base_cards length 30")

    if isinstance(raw_response, str):
        payload, err = _extract_json_dict(raw_response.strip())
        if payload is None:
            return [], [err or "invalid JSON"]
    else:
        payload = raw_response

    raw_props = payload.get("proposals", []) if isinstance(payload, dict) else []
    if not isinstance(raw_props, list):
        return [], ["`proposals` field must be a list"]

    legal_add_set = {int(c) for c in native.legal_cards_for_team(char_list, filter_weapons)}
    base_sig = tuple(sorted(int(c) for c in base_cards))
    seen_sigs: set[tuple[int, ...]] = {base_sig}
    valid: list[dict[str, Any]] = []
    rejections: list[str] = []

    for idx, prop in enumerate(raw_props):
        if not isinstance(prop, dict):
            rejections.append(f"proposal[{idx}]: not a dict")
            continue
        rem_raw = prop.get("remove")
        add_raw = prop.get("add")
        if not isinstance(rem_raw, list) or not isinstance(add_raw, list):
            rejections.append(f"proposal[{idx}]: remove/add must be lists")
            continue
        if any(isinstance(x, bool) or not isinstance(x, int) for x in rem_raw) or any(
            isinstance(x, bool) or not isinstance(x, int) for x in add_raw
        ):
            rejections.append(f"proposal[{idx}]: non-integer card ID")
            continue
        rem_ids = list(rem_raw)
        add_ids = list(add_raw)
        if not rem_ids or len(rem_ids) != len(add_ids):
            rejections.append(
                f"proposal[{idx}]: len(remove)={len(rem_ids)} != len(add)={len(add_ids)}"
            )
            continue
        illegal_adds = [aid for aid in add_ids if aid not in legal_add_set]
        if illegal_adds:
            rejections.append(
                f"proposal[{idx}]: illegal or unequippable add ID(s) {illegal_adds}"
            )
            continue

        trial = [int(c) for c in base_cards]
        missing = False
        for rid in rem_ids:
            try:
                trial.remove(rid)
            except ValueError:
                rejections.append(f"proposal[{idx}]: remove ID {rid} not in current deck")
                missing = True
                break
        if missing:
            continue
        trial.extend(add_ids)
        if len(trial) != 30:
            rejections.append(f"proposal[{idx}]: resulting deck len {len(trial)} != 30")
            continue

        sig = tuple(sorted(trial))
        if sig in seen_sigs:
            rejections.append(f"proposal[{idx}]: duplicate or no-op deck")
            continue
        try:
            code = native.encode_share_code_strict(char_list, list(sig))
        except (ValueError, OverflowError) as exc:
            rejections.append(f"proposal[{idx}]: illegal deck ({exc})")
            continue
        seen_sigs.add(sig)
        valid.append(
            {
                "remove": rem_ids,
                "add": add_ids,
                "cards": list(sig),
                "share_code": code,
                "swap_k": len(rem_ids),
                "rationale": str(prop.get("rationale", "")),
            }
        )

    return valid, rejections
