# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Tier A4 Benchmark: R0-contracted U(1) x Z_2 Matrix Product State (MPS) Deck Prior
# vs OppDeckPosterior (crates/retaim-search/src/opp_card_prior.rs) and exact-DP baselines.
#
# Evaluates:
#   1. In-library LOO NLL (both exact `offline_ot_eb_vs_flat_recall_logloss` metric and
#      strictly proper normalized unseen-card marginal NLL across k in {0, 2, 5, 10}).
#   2. 20% held-out unseen character trios NLL (trios removed from BOTH library & training set).
#   3. 4-card tech-swap adaptation NLL (4 realistic legal card copies swapped in live_meta decks).
#   4. R0 illegal-site pre-contraction exactness and CPU forward-backward sweep latency.

from __future__ import annotations

import argparse
import base64
import json
import math
import re
import struct
import time
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------------------
# 1. Exact Catalog, Share-Code, Static-Sem & Deck Pool Loader (matches Rust)
# ---------------------------------------------------------------------------

EXACT_TEAM_LOG_BONUS = 2.5
EB_EXACT_BONUS_KAPPA = 2.0
EB_PAIR_FALLBACK_THRESHOLD = 8
EB_TEAM_PRIOR_KAPPA = 4.0
TECH_SWAP_LOG_PENALTY = -2.5257287  # ln(0.08)
OT_SIM_MAX_DISCOUNT = 0.65
POSTERIOR_TOP_K = 32
UNKNOWN_CARD_PRIOR = 0.05

ELEM_NAMES = ("CRYO", "HYDRO", "PYRO", "ELECTRO", "ANEMO", "GEO", "DENDRO")
FACTION_NAMES = (
    "MONDSTADT",
    "LIYUE",
    "INAZUMA",
    "SUMERU",
    "FONTAINE",
    "NATLAN",
    "NODKRAI",
    "MONSTER",
    "FATUI",
    "HEXENZIRKEL",
    "HILICHURL",
    "EREMITE",
)
WEAPON_NAMES = ("BOW", "CATALYST", "CLAYMORE", "POLE", "SWORD")


class MinStdRng:
    """Exact replica of `retaim_core::rng::MinStdRng` (Park-Miller LCG)."""

    def __init__(self, seed: int) -> None:
        s = seed % 2147483647
        self.state = s if s != 0 else 1

    def next_u32(self) -> int:
        self.state = (self.state * 48271) % 2147483647
        return self.state

    def next_bound(self, bound: int) -> int:
        return self.next_u32() % bound

    def shuffle(self, arr: list) -> None:
        for i in range(len(arr) - 1, 0, -1):
            j = self.next_bound(i + 1)
            arr[i], arr[j] = arr[j], arr[i]


@dataclass
class DeckRecord:
    trio: tuple[int, int, int]
    cards: tuple[int, ...]  # 30 sorted official_ids
    weight: float
    name: str
    sample_scale: float = 1.0
    source: str = ""


def deck_effective_weight(d: DeckRecord) -> float:
    """Effective training weight: `sample_scale * (1.0 + 0.25 * log1p(max(weight, 0.0)))`."""
    return max(0.0, float(d.sample_scale)) * (1.0 + 0.25 * math.log1p(max(float(d.weight), 0.0)))


def parse_extra_pool_spec(raw: str) -> tuple[Path, float]:
    """Parse repeatable `--extra-pool <path>:<mult>` spec with finite positive multiplier."""
    if ":" not in raw:
        raise ValueError(f"--extra-pool must be <path>:<mult>, got {raw!r}")
    path_s, mult_s = raw.rsplit(":", 1)
    if not path_s.strip():
        raise ValueError(f"--extra-pool path is empty in {raw!r}")
    mult = float(mult_s.strip())
    if not math.isfinite(mult) or mult <= 0.0:
        raise ValueError(f"--extra-pool multiplier must be finite and > 0, got {mult_s!r}")
    return Path(path_s.strip()), mult


def merge_weighted_pools(
    base_decks: list[DeckRecord],
    extra_pools: list[tuple[list[DeckRecord], float]],
) -> tuple[list[DeckRecord], dict[str, dict[str, float | int]]]:
    """Merge `base_decks` (mult=1.0) with weighted `extra_pools`, deduplicating canonical decks.

    Canonical key is `(tuple(sorted(trio)), tuple(sorted(cards)))`. Duplicates keep the entry
    with maximum `deck_effective_weight(d) = mult * (1 + 0.25 * log1p(max(raw_weight, 0)))`.
    """
    best: dict[tuple[tuple[int, int, int], tuple[int, ...]], DeckRecord] = {}
    best_eff: dict[tuple[tuple[int, int, int], tuple[int, ...]], float] = {}
    raw_counts: dict[str, int] = Counter()
    dups_dropped: dict[str, int] = Counter()

    def _ingest(decks: list[DeckRecord], mult: float, default_src: str) -> None:
        for d in decks:
            src = d.source or default_src
            raw_counts[src] += 1
            cand = DeckRecord(
                trio=tuple(sorted(int(c) for c in d.trio)),
                cards=tuple(sorted(int(c) for c in d.cards)),
                weight=float(d.weight),
                name=d.name,
                sample_scale=float(mult),
                source=src,
            )
            key = (cand.trio, cand.cards)
            eff = deck_effective_weight(cand)
            prev_eff = best_eff.get(key)
            if prev_eff is None:
                best[key] = cand
                best_eff[key] = eff
            elif eff > prev_eff:
                dups_dropped[best[key].source] += 1
                best[key] = cand
                best_eff[key] = eff
            else:
                dups_dropped[src] += 1

    _ingest(base_decks, 1.0, "base")
    for idx, (pool_decks, mult) in enumerate(extra_pools):
        _ingest(pool_decks, mult, f"extra_{idx}")

    merged = list(best.values())
    total_mass = sum(deck_effective_weight(d) for d in merged)
    kept_counts: dict[str, int] = Counter(d.source for d in merged)
    mass_by_src: dict[str, float] = defaultdict(float)
    for d in merged:
        mass_by_src[d.source] += deck_effective_weight(d)
    summary: dict[str, dict[str, float | int]] = {}
    for src, raw_cnt in raw_counts.items():
        summary[src] = {
            "raw_count": int(raw_cnt),
            "kept_count": int(kept_counts[src]),
            "dups_dropped": int(dups_dropped[src]),
            "mass": round(mass_by_src[src], 2),
            "mass_frac": round(mass_by_src[src] / max(total_mass, 1e-12), 4),
        }
    return merged, summary


@dataclass
class GameCatalog:
    share_to_off: dict[int, int]
    off_to_share: dict[int, int]
    tag_bits: dict[str, int]
    chars: dict[int, dict]  # official_id -> {tags, hp, energy, idx, sem}
    char_ids: list[int]
    char_to_idx: dict[int, int]
    action_cards: dict[int, dict]  # official_id -> {kind, tags, is_legend, max_copies, sem, bucket}
    card_cond_rate: dict[int, float]  # CARD_COND_RATE_X10K / 10000
    site_oids: list[int]  # ordered L=493 official_ids
    oid_to_site: dict[int, int]
    n_legend_sites: int
    req_elem: dict[int, int]
    req_tag: dict[int, int]
    weapon_mask_all: int
    card_sem_mat: np.ndarray  # [L, 64] unit-normed
    char_sem_mat: np.ndarray  # [N_chars, 64] unit-normed
    site_max_copies: np.ndarray  # [L] int64 (1 or 2)
    site_is_legend: np.ndarray  # [L] bool
    v3_special_energy: bool = False
    custom_static_sem_override: bool = False


def load_catalog(
    repo_root: Path,
    *,
    static_sem_path: Path | None = None,
    v3_special_energy: bool = False,
) -> GameCatalog:
    s_txt = (repo_root / "crates/retaim-core/src/generated_share_ids.rs").read_text()
    m_tbl = re.search(r"SHARE_ID_TO_OFFICIAL.*?=\s*&\[(.*?)\];", s_txt, re.DOTALL)
    assert m_tbl is not None
    share_to_off: dict[int, int] = {}
    off_to_share: dict[int, int] = {}
    for sid, oid in re.findall(r"\((\d+),\s*(\d+)\)", m_tbl.group(1)):
        share_to_off[int(sid)] = int(oid)
        off_to_share[int(oid)] = int(sid)

    t_txt = (repo_root / "crates/retaim-core/src/v2/types.rs").read_text()
    m_tb = re.search(r"pub mod tag_bit \{(.*?)\n\}", t_txt, re.DOTALL)
    assert m_tb is not None
    tag_bits = {
        name: 1 << int(shift)
        for name, shift in re.findall(r"pub const (\w+): u(?:64|128) = 1 << (\d+);", m_tb.group(1))
    }

    def parse_tags(expr: str) -> int:
        val = 0
        for tok in re.findall(r"tag_bit::(\w+)", expr):
            val |= tag_bits[tok]
        return val

    # Parse CARD_COND_RATE_X10K from opp_card_prior.rs
    ocp_txt = (repo_root / "crates/retaim-search/src/opp_card_prior.rs").read_text()
    m_ccr = re.search(r"CARD_COND_RATE_X10K.*?=\s*&\[(.*?)\];", ocp_txt, re.DOTALL)
    assert m_ccr is not None
    card_cond_rate = {
        int(oid): int(val) * 1e-4 for oid, val in re.findall(r"\((\d+),\s*(\d+)\)", m_ccr.group(1))
    }

    # Parse vocab IDs + static_sem.bin
    v_txt = (repo_root / "crates/retaim-core/src/v2/generated/vocab.rs").read_text()
    m_cv = re.search(r"CHAR_VOCAB_ID.*?=\s*\[(.*?)\];", v_txt, re.DOTALL)
    m_ev = re.search(r"ENTITY_VOCAB_ID.*?=\s*\[(.*?)\];", v_txt, re.DOTALL)
    assert m_cv is not None and m_ev is not None
    char_vocab_ids = [int(x) for x in re.findall(r"\d+", m_cv.group(1))]
    ent_vocab_ids = [int(x) for x in re.findall(r"\d+", m_ev.group(1))]

    default_sem_name = "static_sem_v10.bin" if v3_special_energy else "static_sem.bin"
    default_sem_path = (repo_root / "crates/retaim-core/src/v2/generated" / default_sem_name).resolve()
    sem_path = static_sem_path.resolve() if static_sem_path is not None else default_sem_path
    if static_sem_path is not None and sem_path != default_sem_path:
        print(
            f"[WARN] Custom static_sem path `{sem_path}` differs from Rust default "
            f"`{default_sem_path}` for v3_special_energy={v3_special_energy}; "
            "RMPS export will be blocked unless matching default table is used.",
            flush=True,
        )
    sem_bin = sem_path.read_bytes()
    rec_bytes = 2 + 64 * 4
    sem_table: dict[int, np.ndarray] = {}
    for off in range(0, len(sem_bin), rec_bytes):
        vid = struct.unpack_from("<H", sem_bin, off)[0]
        vec = np.frombuffer(sem_bin, dtype="<f4", count=64, offset=off + 2).copy()
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        sem_table[vid] = vec

    # Parse CHARACTERS and ENTITIES from registry.rs
    r_txt = (repo_root / "crates/retaim-core/src/v2/generated/registry.rs").read_text()
    char_block = r_txt.split("pub static CHARACTERS:")[1].split("pub static ENTITIES:")[0]
    ent_block = r_txt.split("pub static ENTITIES:")[1].split("pub static SKILLS:")[0]

    chars: dict[int, dict] = {}
    char_ids: list[int] = []
    for ci, m in enumerate(re.finditer(r"CharDefV2\s*\{(.*?)\n    \},", char_block, re.DOTALL)):
        b = m.group(1)
        oid = int(re.search(r"official_id:\s*(\d+)", b).group(1))
        tags = parse_tags(re.search(r"tags:\s*([^,]+),", b).group(1))
        hp = int(re.search(r"max_health:\s*(\d+)", b).group(1))
        en = int(re.search(r"max_energy:\s*(\d+)", b).group(1))
        m_sp = re.search(r"special_energy_max:\s*(\d+)", b)
        sp_en = int(m_sp.group(1)) if m_sp is not None else 0
        lunar = int(re.search(r"enabled_lunar_mask:\s*(\d+)", b).group(1))
        vid = char_vocab_ids[ci] if ci < len(char_vocab_ids) else 0
        sem = sem_table.get(vid, np.zeros(64, dtype=np.float32))
        chars[oid] = {
            "tags": tags,
            "hp": hp,
            "energy": en,
            "special_energy_max": sp_en,
            "lunar": lunar,
            "idx": len(char_ids),
            "sem": sem,
        }
        char_ids.append(oid)
    char_to_idx = {oid: i for i, oid in enumerate(char_ids)}
    char_sem_mat = np.stack([chars[oid]["sem"] for oid in char_ids], axis=0).astype(np.float32)

    action_cards: dict[int, dict] = {}
    for ei, m in enumerate(re.finditer(r"EntityDefV2\s*\{(.*?)\n    \},", ent_block, re.DOTALL)):
        b = m.group(1)
        oid = int(re.search(r"official_id:\s*(\d+)", b).group(1))
        kind = re.search(r"kind:\s*EntityKind::(\w+)", b).group(1)
        tags = parse_tags(re.search(r"tags:\s*([^,]+),", b).group(1))
        if kind in ("EventCard", "Support", "Equipment") and oid in off_to_share:
            is_leg = bool(tags & tag_bits["LEGEND"])
            is_bless = bool(tags & tag_bits["BLESSING"])
            max_c = 1 if (is_leg or is_bless) else 2
            vid = ent_vocab_ids[ei] if ei < len(ent_vocab_ids) else 0
            sem = sem_table.get(vid, np.zeros(64, dtype=np.float32))
            # Functional coarse bucket for OT sim (matches major categories)
            if is_leg:
                bucket = 1
            elif tags & tag_bits["FOOD"]:
                bucket = 2
            elif tags & tag_bits["WEAPON"]:
                bucket = 3
            elif tags & tag_bits["ARTIFACT"]:
                bucket = 4
            elif tags & tag_bits["TALENT"]:
                bucket = 5
            elif tags & tag_bits["TECHNIQUE"]:
                bucket = 6
            elif kind == "Support":
                bucket = 7
            else:
                bucket = 8
            action_cards[oid] = {
                "kind": kind,
                "tags": tags,
                "is_legend": is_leg,
                "is_blessing": is_bless,
                "max_copies": max_c,
                "sem": sem,
                "bucket": bucket,
            }

    req_elem = {
        331101: tag_bits["CRYO"],
        331102: tag_bits["CRYO"],
        331201: tag_bits["HYDRO"],
        331202: tag_bits["HYDRO"],
        331301: tag_bits["PYRO"],
        331302: tag_bits["PYRO"],
        331401: tag_bits["ELECTRO"],
        331402: tag_bits["ELECTRO"],
        331501: tag_bits["ANEMO"],
        331502: tag_bits["ANEMO"],
        331601: tag_bits["GEO"],
        331602: tag_bits["GEO"],
        331701: tag_bits["DENDRO"],
        331702: tag_bits["DENDRO"],
    }
    req_tag = {
        331801: tag_bits["MONDSTADT"],
        331802: tag_bits["LIYUE"],
        331803: tag_bits["INAZUMA"],
        331804: tag_bits["SUMERU"],
        331805: tag_bits["FONTAINE"],
        331806: tag_bits["NATLAN"],
        331721: tag_bits["NODKRAI"],
        331807: tag_bits["NODKRAI"],
        332015: tag_bits["MONSTER"],
        332063: tag_bits["MONSTER"],
        332016: tag_bits["FATUI"],
    }
    weapon_mask_all = sum(tag_bits[k] for k in WEAPON_NAMES)

    # Initial site ordering:
    #   [0..15)   Arcane Legends (contiguous so Z_2 state collapses right after site 15!)
    #   [15..198) Team-restricted cards (Talents, Elemental Res, Faction Res -> R0-contracted!)
    #   [198..247) Weapons
    #   [247..493) Universal cards (will be spectrally seriated on train set!)
    legends = sorted(oid for oid, v in action_cards.items() if v["is_legend"])
    restricted = sorted(
        oid
        for oid, v in action_cards.items()
        if not v["is_legend"]
        and (
            ((v["tags"] & tag_bits["TALENT"]) and 210000 <= oid < 300000)
            or oid in req_elem
            or oid in req_tag
        )
    )
    weapons = sorted(
        oid
        for oid, v in action_cards.items()
        if not v["is_legend"] and oid not in restricted and (v["tags"] & tag_bits["WEAPON"])
    )
    universals = sorted(
        oid
        for oid in action_cards
        if oid not in legends and oid not in restricted and oid not in weapons
    )
    site_oids = legends + restricted + weapons + universals
    assert len(site_oids) == len(action_cards)
    oid_to_site = {oid: i for i, oid in enumerate(site_oids)}

    card_sem_mat = np.stack([action_cards[oid]["sem"] for oid in site_oids], axis=0).astype(
        np.float32
    )
    site_max_copies = np.array(
        [action_cards[oid]["max_copies"] for oid in site_oids], dtype=np.int64
    )
    site_is_legend = np.array([action_cards[oid]["is_legend"] for oid in site_oids], dtype=bool)

    return GameCatalog(
        share_to_off=share_to_off,
        off_to_share=off_to_share,
        tag_bits=tag_bits,
        chars=chars,
        char_ids=char_ids,
        char_to_idx=char_to_idx,
        action_cards=action_cards,
        card_cond_rate=card_cond_rate,
        site_oids=site_oids,
        oid_to_site=oid_to_site,
        n_legend_sites=len(legends),
        req_elem=req_elem,
        req_tag=req_tag,
        weapon_mask_all=weapon_mask_all,
        card_sem_mat=card_sem_mat,
        char_sem_mat=char_sem_mat,
        site_max_copies=site_max_copies,
        site_is_legend=site_is_legend,
        v3_special_energy=bool(v3_special_energy),
        custom_static_sem_override=bool(static_sem_path is not None and sem_path != default_sem_path),
    )


def reorder_universal_sites_spectral(cat: GameCatalog, train_decks: list[DeckRecord]) -> None:
    """Spectrally seriate the universal card block (Fiedler vector of PMI co-occurrence)
    so strongly co-occurring synergy cards are adjacent along the 1D MPS chain."""
    L_leg = cat.n_legend_sites
    # Keep legends [0..L_leg) and restricted+weapons contiguous; seriate the universal tail
    n_fixed = 0
    for i, oid in enumerate(cat.site_oids):
        v = cat.action_cards[oid]
        is_restr = (
            v["is_legend"]
            or ((v["tags"] & cat.tag_bits["TALENT"]) and 210000 <= oid < 300000)
            or oid in cat.req_elem
            or oid in cat.req_tag
            or bool(v["tags"] & cat.tag_bits["WEAPON"])
        )
        if is_restr:
            n_fixed = i + 1
        else:
            break
    univ_oids = cat.site_oids[n_fixed:]
    m = len(univ_oids)
    u_idx = {oid: i for i, oid in enumerate(univ_oids)}
    X = np.zeros((len(train_decks), m), dtype=np.float32)
    for di, d in enumerate(train_decks):
        for oid in d.cards:
            j = u_idx.get(oid)
            if j is not None:
                X[di, j] += 1.0
    # Positive cosine similarity matrix of centered card presence
    X_bin = (X > 0).astype(np.float32)
    norms = np.linalg.norm(X_bin, axis=0, keepdims=True) + 1e-6
    Xn = X_bin / norms
    sim = np.clip(Xn.T @ Xn, 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    deg = sim.sum(axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-6))
    lap = np.eye(m, dtype=np.float32) - (inv_sqrt_d[:, None] * sim * inv_sqrt_d[None, :])
    _, vecs = np.linalg.eigh(lap)
    fiedler = vecs[:, 1]
    order = np.argsort(fiedler)
    new_univ = [univ_oids[i] for i in order]
    cat.site_oids = cat.site_oids[:n_fixed] + new_univ
    cat.oid_to_site = {oid: i for i, oid in enumerate(cat.site_oids)}
    cat.card_sem_mat = np.stack([cat.action_cards[oid]["sem"] for oid in cat.site_oids], axis=0).astype(
        np.float32
    )
    cat.site_max_copies = np.array(
        [cat.action_cards[oid]["max_copies"] for oid in cat.site_oids], dtype=np.int64
    )
    cat.site_is_legend = np.array(
        [cat.action_cards[oid]["is_legend"] for oid in cat.site_oids], dtype=bool
    )
    assert cat.n_legend_sites == L_leg


def decode_share_code(cat: GameCatalog, code: str) -> tuple[tuple[int, int, int], tuple[int, ...]]:
    buf = base64.b64decode(code.strip())
    assert len(buf) == 51
    last = buf[50]
    reordered = bytearray(51)
    for i in range(25):
        reordered[i] = (buf[2 * i] - last) & 0xFF
        reordered[25 + i] = (buf[2 * i + 1] - last) & 0xFF
    ids = []
    for i in range(17):
        ids.append((reordered[i * 3] << 4) | (reordered[i * 3 + 1] >> 4))
        if len(ids) < 33:
            ids.append(((reordered[i * 3 + 1] & 0x0F) << 8) | reordered[i * 3 + 2])
    trio = tuple(sorted(cat.share_to_off[x] for x in ids[:3]))
    cards = tuple(sorted(cat.share_to_off[x] for x in ids[3:33]))
    return trio, cards


def load_deck_pool(cat: GameCatalog, path: Path) -> list[DeckRecord]:
    data = tomllib.loads(path.read_text())
    src = path.name
    out = []
    for d in data["deck"]:
        trio, cards = decode_share_code(cat, d["share_code"])
        out.append(
            DeckRecord(
                trio=trio,
                cards=cards,
                weight=float(d.get("weight", 1.0)),
                name=d.get("name", ""),
                sample_scale=1.0,
                source=src,
            )
        )
    return out


def legal_mask_for_team(cat: GameCatalog, trio: tuple[int, int, int], filter_weapon: bool = False) -> np.ndarray:
    """Boolean mask of shape [L] indicating deck-legal action cards for `trio`."""
    ttags = [cat.chars[c]["tags"] for c in trio]
    wmask = (ttags[0] | ttags[1] | ttags[2]) & cat.weapon_mask_all
    mask = np.ones(len(cat.site_oids), dtype=bool)
    trio_set = set(trio)
    tal_bit = cat.tag_bits["TALENT"]
    wep_bit = cat.tag_bits["WEAPON"]
    for i, oid in enumerate(cat.site_oids):
        t = cat.action_cards[oid]["tags"]
        if (t & tal_bit) and 210000 <= oid < 300000 and (oid - 200000) // 10 not in trio_set:
            mask[i] = False
            continue
        eb = cat.req_elem.get(oid)
        if eb is not None and sum(1 for x in ttags if x & eb) < 2:
            mask[i] = False
            continue
        tb = cat.req_tag.get(oid)
        if tb is not None and sum(1 for x in ttags if x & tb) < 2:
            mask[i] = False
            continue
        if filter_weapon and (t & wep_bit) and not (t & cat.weapon_mask_all & wmask):
            mask[i] = False
            continue
    return mask


def team_features_np(
    cat: GameCatalog,
    trio: tuple[int, int, int],
    *,
    v3_special_energy: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(char_indices [3], dense_team_feats [D])` invariant to char ordering."""
    c_idx = np.array([cat.char_to_idx[c] for c in trio], dtype=np.int64)
    ttags = [cat.chars[c]["tags"] for c in trio]
    feats: list[float] = []

    # 1. Element counts (7) + >=2 indicators (7)
    elem_cnts = [sum(1 for t in ttags if t & cat.tag_bits[e]) for e in ELEM_NAMES]
    feats.extend(c / 3.0 for c in elem_cnts)
    feats.extend(1.0 if c >= 2 else 0.0 for c in elem_cnts)

    # 2. Pairwise element reaction indicators (21 pairs)
    for i in range(7):
        for j in range(i + 1, 7):
            feats.append(1.0 if (elem_cnts[i] > 0 and elem_cnts[j] > 0) else 0.0)

    # 3. Faction counts (12) + >=2 indicators (12)
    for f in FACTION_NAMES:
        fc = sum(1 for t in ttags if t & cat.tag_bits[f])
        feats.append(fc / 3.0)
        feats.append(1.0 if fc >= 2 else 0.0)

    # 4. Weapon counts (5) + presence (5)
    for w in WEAPON_NAMES:
        wc = sum(1 for t in ttags if t & cat.tag_bits[w])
        feats.append(wc / 3.0)
        feats.append(1.0 if wc > 0 else 0.0)

    # 5. Special mechanics & stats (9)
    hps = [cat.chars[c]["hp"] for c in trio]
    use_v3_energy = cat.v3_special_energy if v3_special_energy is None else bool(v3_special_energy)
    if use_v3_energy:
        ens = [
            max(cat.chars[c]["energy"], cat.chars[c].get("special_energy_max", 0)) for c in trio
        ]
        en_sum_denom, en_max_denom = 15.0, 7.0
    else:
        ens = [cat.chars[c]["energy"] for c in trio]
        en_sum_denom, en_max_denom = 9.0, 4.0
    feats.append(sum(hps) / 36.0)
    feats.append(max(hps) / 15.0)
    feats.append(sum(ens) / en_sum_denom)
    feats.append(max(ens) / en_max_denom)
    for mech in ("NIGHTSOULS_BLESSING", "OUSIA", "PNEUMA", "BOND_OF_LIFE"):
        feats.append(sum(1 for t in ttags if t & cat.tag_bits[mech]) / 3.0)
    feats.append(sum(1 for c in trio if cat.chars[c]["lunar"] > 0) / 3.0)

    # 6. Mean char static_sem (64)
    sem_mean = cat.char_sem_mat[c_idx].mean(axis=0)
    feats.extend(sem_mean.tolist())

    return c_idx, np.array(feats, dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. Faithful Replica of Current Rust `OppDeckPosterior` (opp_card_prior.rs)
# ---------------------------------------------------------------------------


class OppDeckPosteriorReplica:
    """Faithful replica of `crates/retaim-search/src/opp_card_prior.rs`."""

    def __init__(self, cat: GameCatalog, library_decks: list[DeckRecord]) -> None:
        self.cat = cat
        self.templates: list[tuple[int, ...]] = []
        self.template_counts: list[Counter[int]] = []
        self.team_index: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        self.pair_index: dict[tuple[int, int], list[int]] = defaultdict(list)
        self.team_marginals: dict[tuple[int, int, int], tuple[int, dict[int, float]]] = {}

        raw_marg: dict[tuple[int, int, int], list] = {}
        seen_canon: set[tuple[tuple[int, int, int], tuple[int, ...]]] = set()
        for d in library_decks:
            key = (d.trio, d.cards)
            if key in seen_canon:
                continue
            seen_canon.add(key)
            ti = len(self.templates)
            self.templates.append(d.cards)
            self.template_counts.append(Counter(d.cards))
            self.team_index[d.trio].append(ti)
            c0, c1, c2 = d.trio
            for pair in {(c0, c1), (c0, c2), (c1, c2)}:
                self.pair_index[pair].append(ti)
            if d.trio not in raw_marg:
                raw_marg[d.trio] = [0, Counter()]
            raw_marg[d.trio][0] += 1
            raw_marg[d.trio][1].update(d.cards)

        for trio, (n_d, cnts) in raw_marg.items():
            self.team_marginals[trio] = (n_d, {oid: c / n_d for oid, c in cnts.items()})

        # Precompute card functional similarity matrix [L, L]
        sem = cat.card_sem_mat
        dot = np.clip(sem @ sem.T, 0.0, 1.0)
        buckets = np.array([cat.action_cards[oid]["bucket"] for oid in cat.site_oids])
        same_b = (buckets[:, None] == buckets[None, :]).astype(np.float32) * 0.25
        self.sim_mat = np.clip(dot + same_b, 0.0, 1.0)
        np.fill_diagonal(self.sim_mat, 1.0)

    def _card_sim(self, oid_a: int, oid_b: int) -> float:
        if oid_a == oid_b:
            return 1.0
        ia = self.cat.oid_to_site.get(oid_a)
        ib = self.cat.oid_to_site.get(oid_b)
        if ia is None or ib is None:
            return 0.0
        return float(self.sim_mat[ia, ib])

    def team_card_prior(self, trio: tuple[int, int, int], oid: int) -> float:
        entry = self.team_marginals.get(trio)
        glob_r = self.cat.card_cond_rate.get(oid, UNKNOWN_CARD_PRIOR)
        if entry is not None:
            n_d, rates = entry
            w_team = min(0.90, n_d / (n_d + EB_TEAM_PRIOR_KAPPA))
            return max(1e-4, w_team * rates.get(oid, 0.0) + (1.0 - w_team) * glob_r)
        return max(1e-4, (max(glob_r, 0.0) ** 0.85)) if oid in self.cat.card_cond_rate else UNKNOWN_CARD_PRIOR

    def posterior(
        self,
        trio: tuple[int, int, int],
        seen_counts: dict[int, int],
        exclude_cards: tuple[int, ...] | None = None,
    ) -> tuple[list[tuple[int, float]], float, int]:
        """Returns `(top_k [(ti, prob)], log_evidence, n_exact_templates)`."""
        exact_all = self.team_index.get(trio, [])
        exact_list = [
            ti for ti in exact_all if exclude_cards is None or self.templates[ti] != exclude_cards
        ]
        n_exact = len(exact_list)
        used_pair_fallback = n_exact < EB_PAIR_FALLBACK_THRESHOLD
        exact_bonus = EXACT_TEAM_LOG_BONUS * max(0.35, min(1.0, n_exact / (n_exact + EB_EXACT_BONUS_KAPPA)))

        def score_tmpl(ti: int, is_exact: bool) -> float:
            tc = self.template_counts[ti]
            ll = exact_bonus if is_exact else 0.0
            excess: list[int] = []
            for oid, s in seen_counts.items():
                c = tc.get(oid, 0)
                if s <= c:
                    if s == 1 and c >= 2:
                        ll += math.log(2.0)
                else:
                    excess.extend([oid] * (s - c))
            if excess:
                unused: list[list[int]] = []
                for oid, cnt in tc.items():
                    rem = cnt - seen_counts.get(oid, 0)
                    if rem > 0:
                        unused.append([oid, rem])
                for exc_oid in excess:
                    best_ui = -1
                    best_sim = 0.0
                    for ui, (cand_oid, rem) in enumerate(unused):
                        if rem <= 0:
                            continue
                        sim = self._card_sim(exc_oid, cand_oid)
                        if sim > best_sim:
                            best_sim = sim
                            best_ui = ui
                    if best_ui >= 0:
                        unused[best_ui][1] -= 1
                        ll += TECH_SWAP_LOG_PENALTY * (1.0 - OT_SIM_MAX_DISCOUNT * best_sim)
                    else:
                        ll += TECH_SWAP_LOG_PENALTY
            return ll

        scored: list[tuple[float, int]] = [(score_tmpl(ti, True), ti) for ti in exact_list]
        if used_pair_fallback:
            exact_set = set(exact_all)
            c0, c1, c2 = trio
            seen_pair_tis: set[int] = set()
            for pair in ((c0, c1), (c0, c2), (c1, c2)):
                for ti in self.pair_index.get(pair, ()):
                    if ti in exact_set or ti in seen_pair_tis:
                        continue
                    if exclude_cards is not None and self.templates[ti] == exclude_cards:
                        continue
                    seen_pair_tis.add(ti)
                    scored.append((score_tmpl(ti, False), ti))

        if not scored:
            return [], -1e9, 0

        scored.sort(key=lambda x: (-x[0], x[1]))
        # Log-marginal evidence over candidate pool (normalized by number of candidates)
        lls = np.array([x[0] for x in scored], dtype=np.float64)
        m_ll = float(lls.max())
        log_ev = m_ll + math.log(float(np.exp(lls - m_ll).mean()))

        top = scored[:POSTERIOR_TOP_K]
        top_lls = np.array([x[0] for x in top], dtype=np.float64)
        top_m = float(top_lls.max())
        ws = np.exp(top_lls - top_m)
        ws /= ws.sum()
        return [(ti, float(w)) for (_, ti), w in zip(top, ws)], log_ev, n_exact

    def predict_remaining_dist(
        self,
        trio: tuple[int, int, int],
        seen_counts: dict[int, int],
        exclude_cards: tuple[int, ...] | None = None,
        smooth_alpha: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Returns:
        - `q_rem [L]`: strictly proper probability distribution over the `30 - k` unseen slots (sums to 1.0)
        - `exp_total_copies [L]`: expected total deck copies `E[c_i]` (for exact `offline_ot_eb` metric)
        - `log_ev`: template pool log-evidence
        - `n_exact`: exact template count
        """
        L = len(self.cat.site_oids)
        k_seen = sum(seen_counts.values())
        rem_budget = max(1, 30 - k_seen)
        legal = legal_mask_for_team(self.cat, trio, filter_weapon=True)
        legend_seen = any(self.cat.action_cards[oid]["is_legend"] for oid, c in seen_counts.items() if c > 0)

        # Fallback prior vector over remaining legal copies (matches `sample_coherent_deck`)
        fb_w = np.zeros(L, dtype=np.float64)
        for i, oid in enumerate(self.cat.site_oids):
            if not legal[i]:
                continue
            if legend_seen and self.cat.site_is_legend[i]:
                continue
            rem_c = max(0, int(self.cat.site_max_copies[i]) - seen_counts.get(oid, 0))
            if rem_c > 0:
                fb_w[i] = rem_c * self.team_card_prior(trio, oid)
        fb_sum = fb_w.sum()
        q_fb = fb_w / fb_sum if fb_sum > 0 else np.ones(L, dtype=np.float64) / L

        cands, log_ev, n_exact = self.posterior(trio, seen_counts, exclude_cards=exclude_cards)
        if not cands:
            return q_fb, q_fb * rem_budget, log_ev, 0

        exp_rem = np.zeros(L, dtype=np.float64)
        exp_tot = np.zeros(L, dtype=np.float64)
        for ti, w in cands:
            tc = self.template_counts[ti]
            t_rem = np.zeros(L, dtype=np.float64)
            for oid, cnt in tc.items():
                si = self.cat.oid_to_site[oid]
                exp_tot[si] += w * cnt
                if not legal[si]:
                    continue
                if legend_seen and self.cat.site_is_legend[si]:
                    continue
                r = max(0, min(cnt, int(self.cat.site_max_copies[si])) - seen_counts.get(oid, 0))
                if r > 0:
                    t_rem[si] = r
            r_sum = t_rem.sum()
            if r_sum >= rem_budget:
                t_rem *= rem_budget / r_sum
            else:
                deficit = rem_budget - r_sum
                t_rem += deficit * q_fb
            exp_rem += w * t_rem

        q_rem = exp_rem / max(exp_rem.sum(), 1e-12)
        if smooth_alpha > 0.0:
            q_rem = (1.0 - smooth_alpha) * q_rem + smooth_alpha * q_fb
            q_rem /= q_rem.sum()
        return q_rem, exp_tot, log_ev, n_exact


# ---------------------------------------------------------------------------
# 3. U(1) x Z_2 Matrix Product State (NN-MPS / Diagonal MPS / Factorized-DP)
# ---------------------------------------------------------------------------


class U1Z2MpsDeckPrior(nn.Module):
    """Exact U(1) (sum=30) x Z_2 (legends<=1) Non-Negative Matrix Product State.

    Modes:
      - `mode="factorized"` (chi=1): team-conditioned unary potentials + exact U(1) x Z_2 DP.
      - `mode="diagonal"`   (chi>=2): diagonal site cores = mixture of `chi` exact-DP archetypes.
      - `mode="full"`       (chi>=2): full non-negative [chi, chi] site transfer matrices with
                                      near-identity W(0) to prevent Perron-Frobenius collapse.
    """

    def __init__(
        self,
        num_chars: int,
        team_feat_dim: int,
        num_sites: int,
        n_legend_sites: int,
        site_max_copies: np.ndarray,
        card_sem_mat: np.ndarray,
        chi: int = 8,
        mode: str = "full",
        hidden_dim: int = 128,
        dropout: float = 0.15,
        char_id_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_sites = num_sites
        self.n_legend_sites = n_legend_sites
        self.chi = 1 if mode == "factorized" else chi
        self.mode = mode
        self.char_id_dropout = float(char_id_dropout)
        self.register_buffer("site_max_copies", torch.tensor(site_max_copies, dtype=torch.long))
        self.register_buffer("has_two", torch.tensor(site_max_copies >= 2, dtype=torch.float32))
        self.register_buffer("card_sem", torch.tensor(card_sem_mat, dtype=torch.float32))

        # Team encoder (permutation-invariant over 3 chars + pairwise Hadamard + rich features)
        self.char_emb = nn.Embedding(num_chars, 32)
        nn.init.normal_(self.char_emb.weight, std=0.05)
        in_dim = 32 * 3 + team_feat_dim  # [sum_char, pair_hadamard, max_char, team_feats]
        self.team_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        # Unary card log-affinity: low-rank + direct head + static_sem projection
        self.card_proj = nn.Linear(hidden_dim, num_sites)
        self.sem_proj = nn.Linear(hidden_dim, 64)
        # Per-site base log-odds for n=1 and n=2 (captures 2-of vs 1-of preference!)
        self.bias1 = nn.Parameter(torch.full((num_sites,), -3.0))
        self.bias2 = nn.Parameter(torch.full((num_sites,), -3.5))
        # Left boundary vector v_L(T) in Delta^{chi-1}
        self.vL_head = nn.Linear(hidden_dim, self.chi)

        # MPS site transfer parameters
        if self.mode == "full":
            # Near-identity W0 = diag(softplus(d0)+0.5) + eps * softplus(off0)
            self.w0_diag = nn.Parameter(torch.full((num_sites, self.chi), 0.5))
            self.w0_off = nn.Parameter(torch.full((num_sites, self.chi, self.chi), -4.5))
            # W1, W2: diagonal-biased positive matrices so archetype memory flows cleanly
            self.w1_diag = nn.Parameter(torch.randn(num_sites, self.chi) * 0.25)
            self.w1_off = nn.Parameter(torch.full((num_sites, self.chi, self.chi), -3.0))
            self.w2_diag = nn.Parameter(torch.randn(num_sites, self.chi) * 0.25)
            self.w2_off = nn.Parameter(torch.full((num_sites, self.chi, self.chi), -3.0))
            self.register_buffer("eye_chi", torch.eye(self.chi))
            self.register_buffer("off_mask", 1.0 - torch.eye(self.chi))
        elif self.mode == "diagonal":
            # Diagonal transfer vectors [L, chi] (W0 = 1 identically, W1/W2 > 0)
            self.w1_log = nn.Parameter(torch.randn(num_sites, self.chi) * 0.35)
            self.w2_log = nn.Parameter(torch.randn(num_sites, self.chi) * 0.35)

    def init_biases_from_empirical(
        self,
        decks: list[DeckRecord],
        cat: GameCatalog,
        filter_weapon: bool = True,
        sample_weights: list[float] | np.ndarray | None = None,
    ) -> None:
        """Initialize bias1/bias2 to sample-weighted empirical log-odds."""
        L = self.num_sites
        c1 = np.full(L, 0.5, dtype=np.float64)
        c2 = np.full(L, 0.5, dtype=np.float64)
        n_elig = np.full(L, 1.0, dtype=np.float64)
        team_leg_cache: dict[tuple[int, int, int], np.ndarray] = {}
        for i, d in enumerate(decks):
            w = max(0.0, float(sample_weights[i])) if sample_weights is not None else deck_effective_weight(d)
            if w <= 0.0:
                continue
            lm = team_leg_cache.get(d.trio)
            if lm is None:
                lm = legal_mask_for_team(cat, d.trio, filter_weapon=filter_weapon)
                team_leg_cache[d.trio] = lm
            n_elig += w * lm
            cnt = Counter(d.cards)
            for oid, c in cnt.items():
                si = cat.oid_to_site[oid]
                if c == 1:
                    c1[si] += w
                elif c >= 2:
                    c2[si] += w
        c0 = np.maximum(n_elig - c1 - c2, 1.0)
        b1 = np.clip(np.log(c1 / c0), -7.0, 2.0)
        b2 = np.clip(np.log(c2 / c0), -7.0, 2.0)
        with torch.no_grad():
            self.bias1.copy_(torch.tensor(b1, dtype=torch.float32))
            self.bias2.copy_(torch.tensor(b2, dtype=torch.float32))

    def encode_teams(
        self, char_idx: torch.Tensor, team_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(vL [B, chi], log_u1 [B, L], log_u2 [B, L])`."""
        emb = self.char_emb(char_idx)  # [B, 3, 32]
        if self.training and self.char_id_dropout > 0.0:
            # Independent binary dropout with NO 1/(1-p) rescaling (unseen chars map to 0 in Rust).
            keep = (
                torch.rand(emb.shape[0], emb.shape[1], 1, device=emb.device)
                >= self.char_id_dropout
            ).to(emb.dtype)
            emb = emb * keep
        e0, e1, e2 = emb[:, 0], emb[:, 1], emb[:, 2]
        pair_sym = e0 * e1 + e0 * e2 + e1 * e2
        x = torch.cat([emb.sum(dim=1), pair_sym, emb.amax(dim=1), team_feats], dim=-1)
        h = self.team_mlp(x)
        aff = self.card_proj(h) + self.sem_proj(h) @ self.card_sem.T  # [B, L]
        aff = aff.clamp(-8.0, 8.0)
        log_u1 = (aff + self.bias1.unsqueeze(0)).clamp(-12.0, 8.0)
        log_u2 = (2.0 * aff + self.bias2.unsqueeze(0)).clamp(-12.0, 8.0)
        vL = F.softmax(self.vL_head(h), dim=-1)
        return vL, log_u1, log_u2

    def get_site_cores(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns positive site cores `(W0, W1, W2)`:
        - full:     each `[L, chi, chi]`
        - diagonal: each `[L, chi]`
        - factorized: each `[L, 1]`
        """
        if self.mode == "full":
            eye = self.eye_chi.unsqueeze(0)
            off = self.off_mask.unsqueeze(0)
            d0 = F.softplus(self.w0_diag) + 0.5
            W0 = d0.unsqueeze(-1) * eye + 0.05 * F.softplus(self.w0_off) * off
            # Normalize W0 rows so spectral radius stays ~1 (prevents drift)
            W0 = W0 / W0.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            W1 = torch.exp(self.w1_diag.clamp(-4.0, 4.0)).unsqueeze(-1) * eye + 0.1 * F.softplus(
                self.w1_off
            ) * off
            W2 = torch.exp(self.w2_diag.clamp(-4.0, 4.0)).unsqueeze(-1) * eye + 0.1 * F.softplus(
                self.w2_off
            ) * off
            return W0, W1, W2
        if self.mode == "diagonal":
            W0 = torch.ones(self.num_sites, self.chi, device=self.bias1.device)
            W1 = torch.exp(self.w1_log.clamp(-4.0, 4.0))
            W2 = torch.exp(self.w2_log.clamp(-4.0, 4.0))
            return W0, W1, W2
        ones = torch.ones(self.num_sites, 1, device=self.bias1.device)
        return ones, ones, ones

    def compute_logZ(
        self,
        vL: torch.Tensor,
        log_u1: torch.Tensor,
        log_u2: torch.Tensor,
        legal: torch.Tensor,
    ) -> torch.Tensor:
        """Exact U(1) (q=30) x Z_2 (ell<=1) log partition function for batch of `B` teams."""
        B = vL.shape[0]
        device = vL.device
        Q = 31
        L_leg = self.n_legend_sites
        W0, W1, W2 = self.get_site_cores()
        u1 = torch.exp(log_u1) * legal
        u2 = torch.exp(log_u2) * legal * self.has_two.unsqueeze(0)

        a0 = vL  # [B, chi]
        a1 = torch.zeros_like(vL)
        log_s = torch.zeros(B, device=device)

        if self.mode == "full":
            for k in range(L_leg):
                a0_n = a0 @ W0[k]
                a1_n = a1 @ W0[k] + (a0 * u1[:, k : k + 1]) @ W1[k]
                sc = torch.maximum(a0_n.amax(dim=-1), a1_n.amax(dim=-1)).clamp_min(1e-30)
                a0 = a0_n / sc.unsqueeze(-1)
                a1 = a1_n / sc.unsqueeze(-1)
                log_s = log_s + torch.log(sc)

            alpha = torch.zeros(B, Q, self.chi, device=device)
            alpha[:, 0] = a0
            alpha[:, 1] = a1
            for k in range(L_leg, self.num_sites):
                m0 = alpha @ W0[k]
                m1 = (alpha[:, :-1] @ W1[k]) * u1[:, k].view(B, 1, 1)
                m2 = (alpha[:, :-2] @ W2[k]) * u2[:, k].view(B, 1, 1)
                nxt = torch.cat(
                    [
                        m0[:, :1],
                        m0[:, 1:2] + m1[:, :1],
                        m0[:, 2:] + m1[:, 1:] + m2,
                    ],
                    dim=1,
                )
                sc = nxt.amax(dim=(1, 2)).clamp_min(1e-30)
                alpha = nxt / sc.view(B, 1, 1)
                log_s = log_s + torch.log(sc)
            return log_s + torch.log(alpha[:, 30].sum(dim=-1).clamp_min(1e-30))

        # Diagonal / factorized fast path: O(B * Q * chi)
        for k in range(L_leg):
            a1 = a1 + a0 * (u1[:, k : k + 1] * W1[k].unsqueeze(0))
            sc = torch.maximum(a0.amax(dim=-1), a1.amax(dim=-1)).clamp_min(1e-30)
            a0 = a0 / sc.unsqueeze(-1)
            a1 = a1 / sc.unsqueeze(-1)
            log_s = log_s + torch.log(sc)

        alpha = torch.zeros(B, Q, self.chi, device=device)
        alpha[:, 0] = a0
        alpha[:, 1] = a1
        for k in range(L_leg, self.num_sites):
            w1k = u1[:, k : k + 1] * W1[k].unsqueeze(0)  # [B, chi]
            w2k = u2[:, k : k + 1] * W2[k].unsqueeze(0)  # [B, chi]
            m1 = alpha[:, :-1] * w1k.unsqueeze(1)
            m2 = alpha[:, :-2] * w2k.unsqueeze(1)
            nxt = torch.cat(
                [
                    alpha[:, :1],
                    alpha[:, 1:2] + m1[:, :1],
                    alpha[:, 2:] + m1[:, 1:] + m2,
                ],
                dim=1,
            )
            sc = nxt.amax(dim=(1, 2)).clamp_min(1e-30)
            alpha = nxt / sc.view(B, 1, 1)
            log_s = log_s + torch.log(sc)
        return log_s + torch.log(alpha[:, 30].sum(dim=-1).clamp_min(1e-30))

    def compute_deck_log_unnorm(
        self,
        vL: torch.Tensor,
        log_u1: torch.Tensor,
        log_u2: torch.Tensor,
        deck_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Exact unnormalized log-probability `ln P_tilde(n | T)` for batch of `M` decks."""
        M = deck_counts.shape[0]
        W0, W1, W2 = self.get_site_cores()

        # Unary log-potential sum: sum_k [ (n==1)*log_u1 + (n==2)*log_u2 ]
        is1 = (deck_counts == 1).float()
        is2 = (deck_counts == 2).float()
        unary_ll = (is1 * log_u1 + is2 * log_u2).sum(dim=-1)

        if self.mode == "factorized":
            return unary_ll

        if self.mode == "diagonal":
            # sum_k log W[k, n_k] per component chi, then logsumexp with vL
            log_w1 = torch.log(W1.clamp_min(1e-30))  # [L, chi]
            log_w2 = torch.log(W2.clamp_min(1e-30))  # [L, chi]
            comp_ll = is1 @ log_w1 + is2 @ log_w2 + torch.log(vL.clamp_min(1e-30))  # [M, chi]
            return unary_ll + torch.logsumexp(comp_ll, dim=-1)

        # Full NN-MPS contraction: [M, chi] across L sites
        vec = vL  # [M, chi]
        log_s = torch.zeros(M, device=vL.device)
        for k in range(self.num_sites):
            nk = deck_counts[:, k]  # [M] in {0, 1, 2}
            v0 = vec @ W0[k]
            v1 = vec @ W1[k]
            v2 = vec @ W2[k]
            m1 = (nk == 1).unsqueeze(-1)
            m2 = (nk == 2).unsqueeze(-1)
            vec = torch.where(m2, v2, torch.where(m1, v1, v0))
            sc = vec.amax(dim=-1).clamp_min(1e-30)
            vec = vec / sc.unsqueeze(-1)
            log_s = log_s + torch.log(sc)
        return unary_ll + log_s + torch.log(vec.sum(dim=-1).clamp_min(1e-30))

    # -----------------------------------------------------------------------
    # Pure-NumPy R0-Contracted Exact Conditional Inference (Production Engine!)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def export_numpy_params(self) -> dict[str, np.ndarray]:
        W0, W1, W2 = self.get_site_cores()
        return {
            "W0": W0.detach().cpu().numpy().astype(np.float64),
            "W1": W1.detach().cpu().numpy().astype(np.float64),
            "W2": W2.detach().cpu().numpy().astype(np.float64),
            "has_two": self.has_two.detach().cpu().numpy().astype(bool),
        }

    @torch.no_grad()
    def get_team_params_np(
        self,
        cat: GameCatalog,
        trio: tuple[int, int, int],
        mask_slot: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        device = self.bias1.device
        c_idx, tf = team_features_np(cat, trio)
        char_t = torch.tensor(c_idx, dtype=torch.long, device=device).unsqueeze(0)
        tf_t = torch.tensor(tf, dtype=torch.float32, device=device).unsqueeze(0)
        if mask_slot is None:
            vL, log_u1, log_u2 = self.encode_teams(char_t, tf_t)
        else:
            # Simulate a brand-new patch char (ID unknown -> emb=0, dense tags preserved).
            emb = self.char_emb(char_t)
            emb = emb.clone()
            emb[:, mask_slot, :] = 0.0
            e0, e1, e2 = emb[:, 0], emb[:, 1], emb[:, 2]
            pair_sym = e0 * e1 + e0 * e2 + e1 * e2
            x = torch.cat([emb.sum(dim=1), pair_sym, emb.amax(dim=1), tf_t], dim=-1)
            h = self.team_mlp(x)
            aff = (self.card_proj(h) + self.sem_proj(h) @ self.card_sem.T).clamp(-8.0, 8.0)
            log_u1 = (aff + self.bias1.unsqueeze(0)).clamp(-12.0, 8.0)
            log_u2 = (2.0 * aff + self.bias2.unsqueeze(0)).clamp(-12.0, 8.0)
            vL = F.softmax(self.vL_head(h), dim=-1)
        return (
            vL[0].cpu().numpy().astype(np.float64),
            np.exp(log_u1[0].cpu().numpy().astype(np.float64)),
            np.exp(log_u2[0].cpu().numpy().astype(np.float64)),
        )


def r0_precontract_team(
    params: dict[str, np.ndarray],
    vL: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    legal: np.ndarray,
    n_legend_sites: int,
    mode: str,
) -> dict:
    """R0 illegal-site pre-contraction:
        M_tilde^{[j]}(n) = M^{[k_j]}(n) * prod_{r=k_j+1}^{k_{j+1}-1} M^{[r]}(0)
    Returns compact legal-only chain tensors ready for fast forward-backward sweeps.
    """
    W0, W1, W2 = params["W0"], params["W1"], params["W2"]
    has_two = params["has_two"]
    L = len(legal)
    chi = vL.shape[0]

    def contract_block(start: int, end: int):
        leg_sites = [k for k in range(start, end) if legal[k]]
        if mode == "full":
            lead = np.eye(chi, dtype=np.float64)
            first = leg_sites[0] if leg_sites else end
            for r in range(start, first):
                lead = lead @ W0[r]
            m0_l, m1_l, m2_l = [], [], []
            for idx, kj in enumerate(leg_sites):
                nxt_k = leg_sites[idx + 1] if idx + 1 < len(leg_sites) else end
                tail = np.eye(chi, dtype=np.float64)
                for r in range(kj + 1, nxt_k):
                    tail = tail @ W0[r]
                m0_l.append(W0[kj] @ tail)
                m1_l.append((u1[kj] * W1[kj]) @ tail)
                m2_l.append(((u2[kj] * W2[kj]) @ tail) if has_two[kj] else np.zeros((chi, chi)))
            return (
                np.array(leg_sites, dtype=np.int64),
                lead,
                np.stack(m0_l, axis=0) if m0_l else np.zeros((0, chi, chi)),
                np.stack(m1_l, axis=0) if m1_l else np.zeros((0, chi, chi)),
                np.stack(m2_l, axis=0) if m2_l else np.zeros((0, chi, chi)),
            )
        # Diagonal / factorized: W0 = 1 identically
        lead = np.ones(chi, dtype=np.float64)
        m0_l = np.ones((len(leg_sites), chi), dtype=np.float64)
        m1_l = np.array([u1[kj] * W1[kj] for kj in leg_sites], dtype=np.float64)
        m2_l = np.array(
            [(u2[kj] * W2[kj]) if has_two[kj] else np.zeros(chi) for kj in leg_sites],
            dtype=np.float64,
        )
        return np.array(leg_sites, dtype=np.int64), lead, m0_l, m1_l, m2_l

    leg_b = contract_block(0, n_legend_sites)
    non_b = contract_block(n_legend_sites, L)
    return {"leg": leg_b, "non": non_b, "vL": vL, "mode": mode, "L": L, "chi": chi}


def r0_forward_backward(
    r0: dict,
    seen_site_counts: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact U(1) x Z_2 conditional forward-backward on the R0-contracted legal chain.
    Conditioning uses exact hypergeometric weights C(n, s) * 1[n >= s].

    Returns:
      - `p_n [L, 3]`: exact conditional marginal P(n_k = c | S, T) for c in {0, 1, 2}
      - `exp_rem [L]`: exact E[n_k - s_k | S, T] (sums to 30 - K_seen)
      - `logZ_cond`: exact log partition function under evidence S (for Bayes factor!)
    """
    L = r0["L"]
    chi = r0["chi"]
    mode = r0["mode"]
    l_leg, lead_leg, m0_leg, m1_leg, _ = r0["leg"]
    l_non, lead_non, m0_non, m1_non, m2_non = r0["non"]
    vL = r0["vL"]

    # Guard against >1 observed legend (3% of real decks) under hard Z_2
    obs_legs = [k for k, c in seen_site_counts.items() if k in set(l_leg.tolist()) and c > 0]
    effective_seen = dict(seen_site_counts)
    if len(obs_legs) > 1:
        # Keep only the first observed legend for hard-Z_2 feasibility
        for extra_k in obs_legs[1:]:
            effective_seen[extra_k] = 0

    Q = 31
    J_leg = len(l_leg)
    J_non = len(l_non)

    # Effective hypergeometric weights at each legal site
    # Legend sites (max 1 copy): s=0 -> (1, 1); s=1 -> (0, 1)
    # Non-legend sites (max 1 or 2): s=0 -> (1,1,1); s=1 -> (0,1,2); s=2 -> (0,0,1)
    leg_c0 = np.ones(J_leg, dtype=np.float64)
    leg_c1 = np.ones(J_leg, dtype=np.float64)
    for j, kj in enumerate(l_leg):
        if effective_seen.get(int(kj), 0) >= 1:
            leg_c0[j] = 0.0

    non_c0 = np.ones(J_non, dtype=np.float64)
    non_c1 = np.ones(J_non, dtype=np.float64)
    non_c2 = np.ones(J_non, dtype=np.float64)
    for j, kj in enumerate(l_non):
        s = effective_seen.get(int(kj), 0)
        if s == 1:
            non_c0[j] = 0.0
            non_c1[j] = 1.0
            non_c2[j] = 2.0
        elif s >= 2:
            non_c0[j] = 0.0
            non_c1[j] = 0.0
            non_c2[j] = 1.0

    # --- FORWARD PASS ---
    alpha_leg = np.zeros((J_leg + 1, 2, chi), dtype=np.float64)
    alpha_leg[0, 0] = (vL @ lead_leg) if mode == "full" else (vL * lead_leg)
    log_s = 0.0

    if mode == "full":
        for j in range(J_leg):
            a0 = alpha_leg[j, 0]
            a1 = alpha_leg[j, 1]
            n0 = a0 @ m0_leg[j] * leg_c0[j]
            n1 = (a1 @ m0_leg[j]) * leg_c0[j] + (a0 @ m1_leg[j]) * leg_c1[j]
            sc = max(float(n0.max()), float(n1.max()), 1e-300)
            alpha_leg[j + 1, 0] = n0 / sc
            alpha_leg[j + 1, 1] = n1 / sc
            log_s += math.log(sc)

        alpha_non = np.zeros((J_non + 1, Q, chi), dtype=np.float64)
        alpha_non[0, 0] = alpha_leg[J_leg, 0] @ lead_non
        alpha_non[0, 1] = alpha_leg[J_leg, 1] @ lead_non
        for j in range(J_non):
            a = alpha_non[j]
            nxt = np.zeros((Q, chi), dtype=np.float64)
            c0, c1, c2 = non_c0[j], non_c1[j], non_c2[j]
            if c0 > 0.0:
                nxt += (a @ m0_non[j]) * c0
            if c1 > 0.0:
                nxt[1:] += (a[:-1] @ m1_non[j]) * c1
            if c2 > 0.0:
                nxt[2:] += (a[:-2] @ m2_non[j]) * c2
            sc = max(float(nxt.max()), 1e-300)
            alpha_non[j + 1] = nxt / sc
            log_s += math.log(sc)

        z_end = float(alpha_non[J_non, 30].sum())
        logZ = log_s + math.log(max(z_end, 1e-300))

        # --- BACKWARD PASS ---
        beta_non = np.zeros((J_non + 1, Q, chi), dtype=np.float64)
        beta_non[J_non, 30] = 1.0
        for j in range(J_non - 1, -1, -1):
            b = beta_non[j + 1]
            prv = np.zeros((Q, chi), dtype=np.float64)
            c0, c1, c2 = non_c0[j], non_c1[j], non_c2[j]
            if c0 > 0.0:
                prv += (b @ m0_non[j].T) * c0
            if c1 > 0.0:
                prv[:-1] += (b[1:] @ m1_non[j].T) * c1
            if c2 > 0.0:
                prv[:-2] += (b[2:] @ m2_non[j].T) * c2
            sc = max(float(prv.max()), 1e-300)
            beta_non[j] = prv / sc

        beta_leg = np.zeros((J_leg + 1, 2, chi), dtype=np.float64)
        beta_leg[J_leg, 0] = beta_non[0, 0] @ lead_non.T
        beta_leg[J_leg, 1] = beta_non[0, 1] @ lead_non.T
        for j in range(J_leg - 1, -1, -1):
            b0 = beta_leg[j + 1, 0]
            b1 = beta_leg[j + 1, 1]
            p0 = (b0 @ m0_leg[j].T) * leg_c0[j] + (b1 @ m1_leg[j].T) * leg_c1[j]
            p1 = (b1 @ m0_leg[j].T) * leg_c0[j]
            sc = max(float(p0.max()), float(p1.max()), 1e-300)
            beta_leg[j, 0] = p0 / sc
            beta_leg[j, 1] = p1 / sc

        # --- EXACT MARGINALS ---
        p_n = np.zeros((L, 3), dtype=np.float64)
        p_n[:, 0] = 1.0
        for j, kj in enumerate(l_leg):
            w0 = (
                float((alpha_leg[j, 0] @ m0_leg[j]) @ beta_leg[j + 1, 0])
                + float((alpha_leg[j, 1] @ m0_leg[j]) @ beta_leg[j + 1, 1])
            ) * leg_c0[j]
            w1 = float((alpha_leg[j, 0] @ m1_leg[j]) @ beta_leg[j + 1, 1]) * leg_c1[j]
            tot = max(w0 + w1, 1e-300)
            p_n[kj, 0] = w0 / tot
            p_n[kj, 1] = w1 / tot
            p_n[kj, 2] = 0.0

        for j, kj in enumerate(l_non):
            a = alpha_non[j]
            b = beta_non[j + 1]
            w0 = float(((a @ m0_non[j]) * b).sum()) * non_c0[j] if non_c0[j] > 0 else 0.0
            w1 = float(((a[:-1] @ m1_non[j]) * b[1:]).sum()) * non_c1[j] if non_c1[j] > 0 else 0.0
            w2 = float(((a[:-2] @ m2_non[j]) * b[2:]).sum()) * non_c2[j] if non_c2[j] > 0 else 0.0
            tot = max(w0 + w1 + w2, 1e-300)
            p_n[kj, 0] = w0 / tot
            p_n[kj, 1] = w1 / tot
            p_n[kj, 2] = w2 / tot
    else:
        # Diagonal / factorized exact forward-backward: O(J * Q * chi)
        for j in range(J_leg):
            a0 = alpha_leg[j, 0]
            a1 = alpha_leg[j, 1]
            n0 = a0 * leg_c0[j]
            n1 = a1 * leg_c0[j] + (a0 * m1_leg[j]) * leg_c1[j]
            sc = max(float(n0.max()), float(n1.max()), 1e-300)
            alpha_leg[j + 1, 0] = n0 / sc
            alpha_leg[j + 1, 1] = n1 / sc
            log_s += math.log(sc)

        alpha_non = np.zeros((J_non + 1, Q, chi), dtype=np.float64)
        alpha_non[0, 0] = alpha_leg[J_leg, 0]
        alpha_non[0, 1] = alpha_leg[J_leg, 1]
        for j in range(J_non):
            a = alpha_non[j]
            nxt = np.zeros((Q, chi), dtype=np.float64)
            c0, c1, c2 = non_c0[j], non_c1[j], non_c2[j]
            if c0 > 0.0:
                nxt += a * c0
            if c1 > 0.0:
                nxt[1:] += (a[:-1] * m1_non[j]) * c1
            if c2 > 0.0:
                nxt[2:] += (a[:-2] * m2_non[j]) * c2
            sc = max(float(nxt.max()), 1e-300)
            alpha_non[j + 1] = nxt / sc
            log_s += math.log(sc)

        z_end = float(alpha_non[J_non, 30].sum())
        logZ = log_s + math.log(max(z_end, 1e-300))

        beta_non = np.zeros((J_non + 1, Q, chi), dtype=np.float64)
        beta_non[J_non, 30] = 1.0
        for j in range(J_non - 1, -1, -1):
            b = beta_non[j + 1]
            prv = np.zeros((Q, chi), dtype=np.float64)
            c0, c1, c2 = non_c0[j], non_c1[j], non_c2[j]
            if c0 > 0.0:
                prv += b * c0
            if c1 > 0.0:
                prv[:-1] += (b[1:] * m1_non[j]) * c1
            if c2 > 0.0:
                prv[:-2] += (b[2:] * m2_non[j]) * c2
            sc = max(float(prv.max()), 1e-300)
            beta_non[j] = prv / sc

        beta_leg = np.zeros((J_leg + 1, 2, chi), dtype=np.float64)
        beta_leg[J_leg, 0] = beta_non[0, 0]
        beta_leg[J_leg, 1] = beta_non[0, 1]
        for j in range(J_leg - 1, -1, -1):
            b0 = beta_leg[j + 1, 0]
            b1 = beta_leg[j + 1, 1]
            p0 = b0 * leg_c0[j] + (b1 * m1_leg[j]) * leg_c1[j]
            p1 = b1 * leg_c0[j]
            sc = max(float(p0.max()), float(p1.max()), 1e-300)
            beta_leg[j, 0] = p0 / sc
            beta_leg[j, 1] = p1 / sc

        p_n = np.zeros((L, 3), dtype=np.float64)
        p_n[:, 0] = 1.0
        for j, kj in enumerate(l_leg):
            w0 = (
                float((alpha_leg[j, 0] * beta_leg[j + 1, 0]).sum())
                + float((alpha_leg[j, 1] * beta_leg[j + 1, 1]).sum())
            ) * leg_c0[j]
            w1 = float((alpha_leg[j, 0] * m1_leg[j] * beta_leg[j + 1, 1]).sum()) * leg_c1[j]
            tot = max(w0 + w1, 1e-300)
            p_n[kj, 0] = w0 / tot
            p_n[kj, 1] = w1 / tot
            p_n[kj, 2] = 0.0

        for j, kj in enumerate(l_non):
            a = alpha_non[j]
            b = beta_non[j + 1]
            w0 = float((a * b).sum()) * non_c0[j] if non_c0[j] > 0 else 0.0
            w1 = float(((a[:-1] * m1_non[j]) * b[1:]).sum()) * non_c1[j] if non_c1[j] > 0 else 0.0
            w2 = float(((a[:-2] * m2_non[j]) * b[2:]).sum()) * non_c2[j] if non_c2[j] > 0 else 0.0
            tot = max(w0 + w1 + w2, 1e-300)
            p_n[kj, 0] = w0 / tot
            p_n[kj, 1] = w1 / tot
            p_n[kj, 2] = w2 / tot

    exp_tot = p_n[:, 1] + 2.0 * p_n[:, 2]
    exp_rem = exp_tot.copy()
    for si, s in effective_seen.items():
        exp_rem[si] = max(0.0, exp_rem[si] - s)
    return p_n, exp_rem, logZ


# ---------------------------------------------------------------------------
# 4. Fast Team-Grouped Training Loop
# ---------------------------------------------------------------------------


def filter_decks_for_support(
    cat: GameCatalog,
    decks: list[DeckRecord],
    *,
    filter_weapon: bool = True,
    filter_blessing: bool = True,
) -> tuple[list[DeckRecord], dict[str, int]]:
    """Filter decks to strict U(1)xZ2 support (`<= 1 Legend`, optional `<= 1 Blessing` & weapons)."""
    kept: list[DeckRecord] = []
    dropped = {"legend": 0, "blessing": 0, "weapon": 0}
    leg_cache: dict[tuple[int, int, int], np.ndarray] = {}
    bless_bit = cat.tag_bits["BLESSING"]
    for d in decks:
        if sum(1 for c in d.cards if cat.action_cards[c]["is_legend"]) > 1:
            dropped["legend"] += 1
            continue
        if filter_blessing and sum(1 for c in d.cards if cat.action_cards[c]["tags"] & bless_bit) > 1:
            dropped["blessing"] += 1
            continue
        if filter_weapon:
            lm = leg_cache.get(d.trio)
            if lm is None:
                lm = legal_mask_for_team(cat, d.trio, filter_weapon=True)
                leg_cache[d.trio] = lm
            if not all(bool(lm[cat.oid_to_site[oid]]) for oid in d.cards):
                dropped["weapon"] += 1
                continue
        kept.append(d)
    return kept, dropped


def train_mps_model(
    cat: GameCatalog,
    train_decks: list[DeckRecord],
    val_decks: list[DeckRecord],
    mode: str,
    chi: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    seed: int = 42,
    char_id_dropout: float = 0.0,
    filter_weapon: bool = True,
    filter_blessing: bool = True,
) -> tuple[U1Z2MpsDeckPrior, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Filter training/val decks to exact support (`<=1 Legend`, optional `<=1 Blessing`, legal weapons)
    z2_train, drop_tr = filter_decks_for_support(
        cat, train_decks, filter_weapon=filter_weapon, filter_blessing=filter_blessing
    )
    z2_val, drop_va = filter_decks_for_support(
        cat, val_decks, filter_weapon=filter_weapon, filter_blessing=filter_blessing
    )
    if any(drop_tr.values()) or any(drop_va.values()):
        print(
            f"Filtered out-of-support decks (wf={filter_weapon}, bf={filter_blessing}): "
            f"train={drop_tr}, val={drop_va}",
            flush=True,
        )

    # Group decks by unique team so logZ(T) is computed ONCE per unique team per epoch!
    team_groups: dict[tuple[int, int, int], list[DeckRecord]] = defaultdict(list)
    for d in z2_train:
        team_groups[d.trio].append(d)
    unique_trios = sorted(team_groups.keys())

    # Pre-encode all unique training teams and their deck count vectors
    L = len(cat.site_oids)
    team_cidx = []
    team_tf = []
    team_leg = []
    team_deck_counts = []
    team_deck_weights = []
    for trio in unique_trios:
        ci, tf = team_features_np(cat, trio)
        team_cidx.append(ci)
        team_tf.append(tf)
        team_leg.append(legal_mask_for_team(cat, trio, filter_weapon=filter_weapon).astype(np.float32))
        d_list = team_groups[trio]
        mat = np.zeros((len(d_list), L), dtype=np.int64)
        ws = np.zeros(len(d_list), dtype=np.float32)
        for i, d in enumerate(d_list):
            for oid in d.cards:
                mat[i, cat.oid_to_site[oid]] += 1
            ws[i] = deck_effective_weight(d)
        team_deck_counts.append(mat)
        team_deck_weights.append(ws)

    team_cidx_t = torch.tensor(np.stack(team_cidx), dtype=torch.long)
    team_tf_t = torch.tensor(np.stack(team_tf), dtype=torch.float32)
    team_leg_t = torch.tensor(np.stack(team_leg), dtype=torch.float32)

    # Validation tensor bundle
    val_trios = sorted({d.trio for d in z2_val})
    val_trio_map = {t: i for i, t in enumerate(val_trios)}
    val_cidx_t = torch.tensor(
        np.stack([team_features_np(cat, t)[0] for t in val_trios]), dtype=torch.long, device=device
    )
    val_tf_t = torch.tensor(
        np.stack([team_features_np(cat, t)[1] for t in val_trios]), dtype=torch.float32, device=device
    )
    val_leg_t = torch.tensor(
        np.stack(
            [legal_mask_for_team(cat, t, filter_weapon=filter_weapon).astype(np.float32) for t in val_trios]
        ),
        dtype=torch.float32,
        device=device,
    )
    val_deck_tidx = torch.tensor([val_trio_map[d.trio] for d in z2_val], dtype=torch.long, device=device)
    val_deck_mat = np.zeros((len(z2_val), L), dtype=np.int64)
    for i, d in enumerate(z2_val):
        for oid in d.cards:
            val_deck_mat[i, cat.oid_to_site[oid]] += 1
    val_deck_t = torch.tensor(val_deck_mat, dtype=torch.long, device=device)

    for ti, mat in enumerate(team_deck_counts):
        assert int((mat[:, team_leg[ti] < 0.5]).sum()) == 0, (
            f"out-of-support card in train trio {unique_trios[ti]}"
        )
    assert int((val_deck_t * (1 - val_leg_t[val_deck_tidx].long())).sum().item()) == 0, (
        "out-of-support card in validation decks"
    )

    model = U1Z2MpsDeckPrior(
        num_chars=len(cat.char_ids),
        team_feat_dim=team_tf_t.shape[1],
        num_sites=L,
        n_legend_sites=cat.n_legend_sites,
        site_max_copies=cat.site_max_copies,
        card_sem_mat=cat.card_sem_mat,
        chi=chi,
        mode=mode,
        char_id_dropout=char_id_dropout,
    ).to(device)
    model.init_biases_from_empirical(
        z2_train,
        cat,
        filter_weapon=filter_weapon,
        sample_weights=[deck_effective_weight(d) for d in z2_train],
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    n_teams = len(unique_trios)
    teams_per_batch = 128 if mode == "full" else 256
    best_val_nll = float("inf")
    best_state = None
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n_teams)
        tr_loss_sum = 0.0
        tr_w_sum = 0.0
        for s in range(0, n_teams, teams_per_batch):
            b_idx = perm[s : s + teams_per_batch]
            ci_b = team_cidx_t[b_idx].to(device)
            tf_b = team_tf_t[b_idx].to(device)
            lg_b = team_leg_t[b_idx].to(device)

            # Gather all decks for these teams
            d_mats = [team_deck_counts[i] for i in b_idx]
            d_ws = [team_deck_weights[i] for i in b_idx]
            d_tidx = np.concatenate(
                [np.full(len(m), loc_i, dtype=np.int64) for loc_i, m in enumerate(d_mats)]
            )
            d_mat_t = torch.tensor(np.concatenate(d_mats, axis=0), dtype=torch.long, device=device)
            d_w_t = torch.tensor(np.concatenate(d_ws, axis=0), dtype=torch.float32, device=device)
            d_tidx_t = torch.tensor(d_tidx, dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            vL, log_u1, log_u2 = model.encode_teams(ci_b, tf_b)
            logZ = model.compute_logZ(vL, log_u1, log_u2, lg_b)  # [B_teams]
            log_unnorm = model.compute_deck_log_unnorm(
                vL[d_tidx_t], log_u1[d_tidx_t], log_u2[d_tidx_t], d_mat_t
            )
            nll_per_deck = logZ[d_tidx_t] - log_unnorm  # exact -ln P(deck | team)
            loss = (nll_per_deck * d_w_t).sum() / (d_w_t.sum() * 30.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tr_loss_sum += float((nll_per_deck.detach() * d_w_t).sum().item())
            tr_w_sum += float(d_w_t.sum().item()) * 30.0
        sched.step()

        # Validation exact joint NLL (nats/card)
        model.eval()
        with torch.no_grad():
            vL_v, lu1_v, lu2_v = model.encode_teams(val_cidx_t, val_tf_t)
            logZ_v = model.compute_logZ(vL_v, lu1_v, lu2_v, val_leg_t)
            lun_v = model.compute_deck_log_unnorm(
                vL_v[val_deck_tidx], lu1_v[val_deck_tidx], lu2_v[val_deck_tidx], val_deck_t
            )
            val_nll = float((logZ_v[val_deck_tidx] - lun_v).mean().item()) / 30.0
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  [{mode:10s} chi={chi:2d}] ep {ep:2d}/{epochs} "
                f"train_joint_nll={tr_loss_sum/tr_w_sum:.4f} val_joint_nll={val_nll:.4f} "
                f"({time.perf_counter()-t_start:.1f}s)",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "mode": mode,
        "chi": chi,
        "best_val_joint_nll": best_val_nll,
        "train_sec": time.perf_counter() - t_start,
        "n_params": sum(p.numel() for p in model.parameters()),
    }


# ---------------------------------------------------------------------------
# 5. Evaluation Suite (LOO, Unseen Trios, 4-Card Tech Swaps, R0 Latency)
# ---------------------------------------------------------------------------


def make_4card_tech_swap(
    cat: GameCatalog, deck: DeckRecord, rng: MinStdRng
) -> tuple[int, ...]:
    """Swap 4 legal card copies in `deck` with 4 realistic legal alternative cards."""
    cards = list(deck.cards)
    rng.shuffle(cards)
    kept = cards[4:]
    removed = set(cards[:4])
    kept_counts = Counter(kept)
    has_legend = any(cat.action_cards[c]["is_legend"] for c in kept)

    legal = legal_mask_for_team(cat, deck.trio, filter_weapon=True)
    # Candidate legal cards not in `removed` with remaining copy headroom, weighted by empirical rate
    cand_oids = []
    cand_ws = []
    for i, oid in enumerate(cat.site_oids):
        if not legal[i] or oid in removed:
            continue
        if has_legend and cat.site_is_legend[i]:
            continue
        rem = int(cat.site_max_copies[i]) - kept_counts.get(oid, 0)
        if rem <= 0:
            continue
        w = cat.card_cond_rate.get(oid, 0.01)
        if w < 0.02:
            continue
        cand_oids.append(oid)
        cand_ws.append(w)

    ws = np.array(cand_ws, dtype=np.float64)
    ws /= ws.sum()
    swapped = list(kept)
    while len(swapped) < 30:
        u = rng.next_u32() / 2147483647.0
        idx = int(np.searchsorted(np.cumsum(ws), u))
        idx = min(idx, len(cand_oids) - 1)
        oid = cand_oids[idx]
        if cat.action_cards[oid]["is_legend"] and has_legend:
            continue
        if kept_counts.get(oid, 0) >= cat.action_cards[oid]["max_copies"]:
            continue
        swapped.append(oid)
        kept_counts[oid] += 1
        if cat.action_cards[oid]["is_legend"]:
            has_legend = True
    return tuple(sorted(swapped))


def eval_exact_offline_ot_eb_protocol(
    cat: GameCatalog,
    opp_merged: OppDeckPosteriorReplica,
    live_decks: list[DeckRecord],
    mps_models: dict[str, tuple[U1Z2MpsDeckPrior, dict[str, np.ndarray]]],
) -> dict[str, dict]:
    """Replicates `opp_card_prior::tests::offline_ot_eb_vs_flat_recall_logloss` 1:1
    (278 cases, 4575 unseen card queries, baseline = 1.2791 nats/card)."""
    rng = MinStdRng(20261223)
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])  # [nll_sum, q_cnt, marg_nll_sum]
    total_cases = 0
    total_queries = 0
    total_unseen_copies = 0

    # Cache R0 per (model_name, trio)
    r0_cache: dict[tuple[str, tuple[int, int, int]], dict] = {}
    prior_logZ_cache: dict[tuple[str, tuple[int, int, int]], float] = {}

    for di, deck in enumerate(live_decks):
        exact_list = opp_merged.team_index.get(deck.trio, [])
        if len(exact_list) < 2:
            continue
        shuffled = list(deck.cards)
        rng.shuffle(shuffled)
        for reveal_k in (4, 8):
            seen: dict[int, int] = {}
            for oid in shuffled[:reveal_k]:
                seen[oid] = seen.get(oid, 0) + 1
            if di % 2 == 1:
                sub_oid = 333003 if (deck.trio[0] % 2 == 0) else 332004
                seen[sub_oid] = min(2, seen.get(sub_oid, 0) + 1)
            unseen_cards = shuffled[reveal_k:]
            unseen_distinct = sorted(set(unseen_cards))
            total_cases += 1
            total_queries += len(unseen_distinct)
            total_unseen_copies += len(unseen_cards)

            # 1. OppDeckPosterior (merged lib, LOO)
            q_opp, exp_tot_opp, log_ev_opp, _ = opp_merged.predict_remaining_dist(
                deck.trio, seen, exclude_cards=deck.cards, smooth_alpha=0.0
            )
            q_opp_s, _, _, _ = opp_merged.predict_remaining_dist(
                deck.trio, seen, exclude_cards=deck.cards, smooth_alpha=0.05
            )
            for oid in unseen_distinct:
                si = cat.oid_to_site[oid]
                p_old_metric = min(1.0, max(1e-4, exp_tot_opp[si] / 2.0))
                acc["OppDeckPosterior (LOO)"][0] -= math.log(p_old_metric)
            for oid in unseen_cards:
                si = cat.oid_to_site[oid]
                acc["OppDeckPosterior (LOO)"][2] -= math.log(max(1e-4, q_opp[si]))
                acc["OppDeckPosterior+Smooth5%"][2] -= math.log(max(1e-4, q_opp_s[si]))

            # 2. MPS models (strictly trained on universal_v6 ONLY -> zero live_meta leakage!)
            seen_sites = {cat.oid_to_site[oid]: c for oid, c in seen.items()}
            for name, (mdl, params) in mps_models.items():
                key = (name, deck.trio)
                r0 = r0_cache.get(key)
                if r0 is None:
                    vL, u1, u2 = mdl.get_team_params_np(cat, deck.trio)
                    legal = legal_mask_for_team(cat, deck.trio, filter_weapon=True)
                    r0 = r0_precontract_team(params, vL, u1, u2, legal, cat.n_legend_sites, mdl.mode)
                    r0_cache[key] = r0
                    _, _, lz0 = r0_forward_backward(r0, {})
                    prior_logZ_cache[key] = lz0
                p_n, exp_rem, logZ_c = r0_forward_backward(r0, seen_sites)
                exp_tot = p_n[:, 1] + 2.0 * p_n[:, 2]
                q_mps = exp_rem / max(exp_rem.sum(), 1e-12)
                for oid in unseen_distinct:
                    si = cat.oid_to_site[oid]
                    acc[name][0] -= math.log(min(1.0, max(1e-4, exp_tot[si] / 2.0)))
                for oid in unseen_cards:
                    si = cat.oid_to_site[oid]
                    acc[name][2] -= math.log(max(1e-4, q_mps[si]))

                # Hybrid Bayes-Factor with OppDeckPosterior (only for full chi=8 MPS)
                if name == "Full-MPS (chi=8)":
                    k_eff = sum(seen.values())
                    log_comb = math.lgamma(31) - math.lgamma(k_eff + 1) - math.lgamma(31 - k_eff)
                    log_ev_mps = logZ_c - prior_logZ_cache[key] - log_comb
                    # Approximate normalized template log-evidence on same scale
                    # (calibrate offset via simple Bayes-factor sigmoid)
                    w_lib = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (log_ev_opp - log_ev_mps - 15.0) * 0.5))))
                    # Also test fixed 0.70/0.30 and adaptive blend
                    q_hyb = w_lib * q_opp + (1.0 - w_lib) * q_mps
                    exp_hyb = w_lib * exp_tot_opp + (1.0 - w_lib) * exp_tot
                    for oid in unseen_distinct:
                        si = cat.oid_to_site[oid]
                        acc["Hybrid (Opp + Full-MPS8)"][0] -= math.log(
                            min(1.0, max(1e-4, exp_hyb[si] / 2.0))
                        )
                    for oid in unseen_cards:
                        si = cat.oid_to_site[oid]
                        acc["Hybrid (Opp + Full-MPS8)"][2] -= math.log(max(1e-4, q_hyb[si]))

    out = {}
    for name, vals in acc.items():
        out[name] = {
            "cases": total_cases,
            "queries": total_queries,
            "offline_ot_eb_nll": vals[0] / max(total_queries, 1) if vals[0] > 0 else None,
            "proper_marg_nll": vals[2] / max(total_unseen_copies, 1),
        }
    return out


def eval_benchmark_suite(
    cat: GameCatalog,
    eval_decks: list[DeckRecord],
    opp_lib: OppDeckPosteriorReplica,
    mps_models: dict[str, tuple[U1Z2MpsDeckPrior, dict[str, np.ndarray]]],
    ks: tuple[int, ...] = (0, 2, 5, 10),
    exclude_true_deck: bool = True,
    tech_swap_4: bool = False,
    seed: int = 20261223,
) -> dict[str, dict]:
    """Evaluate proper normalized unseen-card marginal NLL (nats/card) + copy-count CE +
    exact `offline_ot_eb` NLL across `k in ks`."""
    rng = MinStdRng(seed)
    r0_cache: dict[tuple[str, tuple[int, int, int]], dict] = {}
    prior_lz_cache: dict[tuple[str, tuple[int, int, int]], float] = {}

    # Per-model, per-k accumulators: [marg_nll_sum, copy_count, z2_marg_nll_sum, z2_copy_cnt, ot_eb_sum, ot_eb_cnt]
    stats: dict[str, dict[int, list[float]]] = defaultdict(lambda: {k: [0.0] * 6 for k in ks})
    # Also store per-(deck, k) predictions for Opp and Full-MPS8 to evaluate clean Bayes-factor Hybrid
    for deck in eval_decks:
        true_cards = make_4card_tech_swap(cat, deck, rng) if tech_swap_4 else deck.cards
        is_z2_deck = sum(1 for c in true_cards if cat.action_cards[c]["is_legend"]) <= 1
        shuffled = list(true_cards)
        rng.shuffle(shuffled)
        excl = deck.cards if exclude_true_deck else None

        for k in ks:
            seen: dict[int, int] = {}
            for oid in shuffled[:k]:
                seen[oid] = seen.get(oid, 0) + 1
            unseen_cards = shuffled[k:]
            unseen_distinct = sorted(set(unseen_cards))
            seen_sites = {cat.oid_to_site[oid]: c for oid, c in seen.items()}

            # 1. OppDeckPosterior (unsmoothed & 5% smoothed)
            q_opp, exp_tot_opp, log_ev_opp, n_exact = opp_lib.predict_remaining_dist(
                deck.trio, seen, exclude_cards=excl, smooth_alpha=0.0
            )
            q_opp_s, _, _, _ = opp_lib.predict_remaining_dist(
                deck.trio, seen, exclude_cards=excl, smooth_alpha=0.05
            )
            for label, q_vec, et_vec in (
                ("OppDeckPosterior", q_opp, exp_tot_opp),
                ("OppDeckPosterior+Smooth5%", q_opp_s, exp_tot_opp),
            ):
                s_k = stats[label][k]
                nll_c = sum(-math.log(max(1e-4, q_vec[cat.oid_to_site[o]])) for o in unseen_cards)
                ot_c = sum(
                    -math.log(min(1.0, max(1e-4, et_vec[cat.oid_to_site[o]] / 2.0)))
                    for o in unseen_distinct
                )
                s_k[0] += nll_c
                s_k[1] += len(unseen_cards)
                if is_z2_deck:
                    s_k[2] += nll_c
                    s_k[3] += len(unseen_cards)
                s_k[4] += ot_c
                s_k[5] += len(unseen_distinct)

            # 2. MPS & Exact-DP models
            for name, (mdl, params) in mps_models.items():
                key = (name, deck.trio)
                r0 = r0_cache.get(key)
                if r0 is None:
                    vL, u1, u2 = mdl.get_team_params_np(cat, deck.trio)
                    legal = legal_mask_for_team(cat, deck.trio, filter_weapon=True)
                    r0 = r0_precontract_team(params, vL, u1, u2, legal, cat.n_legend_sites, mdl.mode)
                    r0_cache[key] = r0
                    _, _, lz0 = r0_forward_backward(r0, {})
                    prior_lz_cache[key] = lz0
                p_n, exp_rem, _logZ_c = r0_forward_backward(r0, seen_sites)
                exp_tot = p_n[:, 1] + 2.0 * p_n[:, 2]
                q_mps = exp_rem / max(exp_rem.sum(), 1e-12)
                s_k = stats[name][k]
                nll_c = sum(-math.log(max(1e-4, q_mps[cat.oid_to_site[o]])) for o in unseen_cards)
                ot_c = sum(
                    -math.log(min(1.0, max(1e-4, exp_tot[cat.oid_to_site[o]] / 2.0)))
                    for o in unseen_distinct
                )
                s_k[0] += nll_c
                s_k[1] += len(unseen_cards)
                if is_z2_deck:
                    s_k[2] += nll_c
                    s_k[3] += len(unseen_cards)
                s_k[4] += ot_c
                s_k[5] += len(unseen_distinct)

                # Hybrid Bayes-Factor for primary Factorized-DP1, Diag-MPS8, and Full-MPS8
                if name in ("Factorized-DP (chi=1)", "Diag-MPS (chi=8)", "Full-MPS (chi=8)"):
                    # Exact Bayes-factor weight: compare exact-team / evidence match vs MPS prior
                    # Prior weight scales smoothly with exact templates n_exact / (n_exact + 4)
                    # AND decays via log_ev_opp (which drops by ~2.5 per tech swap!)
                    prior_w_lib = (n_exact / (n_exact + 4.0)) if n_exact > 0 else 0.15
                    # When k>0, log_ev_opp reflects exact fit vs tech-swap penalties;
                    # normalize relative to baseline exact bonus
                    exact_b = EXACT_TEAM_LOG_BONUS * max(0.35, min(1.0, n_exact / (n_exact + EB_EXACT_BONUS_KAPPA))) if n_exact > 0 else 0.0
                    excess_pen = min(0.0, log_ev_opp - exact_b)  # <= 0 when tech swaps occur
                    # Bayes-factor gate: smoothly shifts mass to MPS when n_exact==0 or tech swaps occur
                    bf_logit = math.log(max(prior_w_lib, 1e-4) / max(1.0 - prior_w_lib, 1e-4)) + 0.6 * excess_pen
                    w_lib = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, bf_logit))))
                    q_hyb = w_lib * q_opp + (1.0 - w_lib) * q_mps
                    et_hyb = w_lib * exp_tot_opp + (1.0 - w_lib) * exp_tot
                    h_name = f"Hybrid (Opp+{name})"
                    sh_k = stats[h_name][k]
                    hnll = sum(-math.log(max(1e-4, q_hyb[cat.oid_to_site[o]])) for o in unseen_cards)
                    hot = sum(
                        -math.log(min(1.0, max(1e-4, et_hyb[cat.oid_to_site[o]] / 2.0)))
                        for o in unseen_distinct
                    )
                    sh_k[0] += hnll
                    sh_k[1] += len(unseen_cards)
                    if is_z2_deck:
                        sh_k[2] += hnll
                        sh_k[3] += len(unseen_cards)
                    sh_k[4] += hot
                    sh_k[5] += len(unseen_distinct)

    summary = {}
    for name, by_k in stats.items():
        per_k = {}
        tot_nll, tot_c = 0.0, 0.0
        tot_z2_nll, tot_z2_c = 0.0, 0.0
        tot_ot, tot_ot_c = 0.0, 0.0
        for k in ks:
            v = by_k[k]
            per_k[str(k)] = {
                "marg_nll": v[0] / max(v[1], 1.0),
                "z2_marg_nll": v[2] / max(v[3], 1.0),
                "ot_eb_nll": v[4] / max(v[5], 1.0),
            }
            tot_nll += v[0]
            tot_c += v[1]
            tot_z2_nll += v[2]
            tot_z2_c += v[3]
            tot_ot += v[4]
            tot_ot_c += v[5]
        summary[name] = {
            "mean_marg_nll": tot_nll / max(tot_c, 1.0),
            "mean_z2_marg_nll": tot_z2_nll / max(tot_z2_c, 1.0),
            "mean_ot_eb_nll": tot_ot / max(tot_ot_c, 1.0),
            "by_k": per_k,
        }
    return summary


def benchmark_r0_exactness_and_latency(
    cat: GameCatalog,
    mdl: U1Z2MpsDeckPrior,
    params: dict[str, np.ndarray],
    sample_deck: DeckRecord,
) -> dict:
    """Verify exact R0 normalization preservation & measure NumPy CPU sweep latency."""
    trio = sample_deck.trio
    vL, u1, u2 = mdl.get_team_params_np(cat, trio)
    legal_full = legal_mask_for_team(cat, trio, filter_weapon=True)

    # Full 493-site (no illegal contraction) vs R0-contracted legal chain
    r0_all_sites = r0_precontract_team(
        params,
        vL,
        u1 * legal_full,
        u2 * legal_full,
        np.ones(len(cat.site_oids), dtype=bool),
        cat.n_legend_sites,
        mdl.mode,
    )
    r0_legal = r0_precontract_team(params, vL, u1, u2, legal_full, cat.n_legend_sites, mdl.mode)

    seen_sites = dict(Counter(cat.oid_to_site[c] for c in sample_deck.cards[:5]))
    p_full, _rem_full, lz_full = r0_forward_backward(r0_all_sites, seen_sites)
    p_r0, rem_r0, lz_r0 = r0_forward_backward(r0_legal, seen_sites)

    logz_diff = abs(lz_full - lz_r0)
    marg_max_diff = float(np.max(np.abs(p_full - p_r0)))
    sum_rem = float(rem_r0.sum())
    expected_rem = float(30 - sum(seen_sites.values()))
    leg_prob_sum = float(p_r0[: cat.n_legend_sites, 1].sum())

    # Benchmark NumPy CPU latency for:
    # (a) Full legal chain (~316 legal sites)
    # (b) Pruned <=120 legal sites (15 legends + top 105 legal non-legends by unary affinity)
    top120_mask = np.zeros(len(cat.site_oids), dtype=bool)
    top120_mask[: cat.n_legend_sites] = True
    non_scores = (u1 + u2) * legal_full
    non_scores[: cat.n_legend_sites] = -1.0
    top_non = np.argsort(non_scores)[-105:]
    top120_mask[top_non] = True
    r0_120 = r0_precontract_team(params, vL, u1, u2, top120_mask, cat.n_legend_sites, mdl.mode)

    # Time R0 pre-contraction + sweep
    n_rep = 20
    t0 = time.perf_counter()
    for _ in range(n_rep):
        r0_precontract_team(params, vL, u1, u2, legal_full, cat.n_legend_sites, mdl.mode)
    t_pre_full_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    t0 = time.perf_counter()
    for _ in range(n_rep):
        r0_forward_backward(r0_legal, seen_sites)
    t_fb_full_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    t0 = time.perf_counter()
    for _ in range(n_rep):
        r0_forward_backward(r0_120, seen_sites)
    t_fb_120_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    return {
        "n_legal_full": int(legal_full.sum()),
        "n_legal_120": int(top120_mask.sum()),
        "logZ_diff": logz_diff,
        "marginal_max_diff": marg_max_diff,
        "sum_exp_rem": sum_rem,
        "expected_rem": expected_rem,
        "sum_legend_prob": leg_prob_sum,
        "numpy_r0_precontract_full_ms": t_pre_full_ms,
        "numpy_fb_sweep_full_ms": t_fb_full_ms,
        "numpy_fb_sweep_120_ms": t_fb_120_ms,
    }


def print_table(title: str, results: dict[str, dict], ks: tuple[int, ...]) -> None:
    print(f"\n=== {title} ===")
    hdr = f"{'Model':32s} | {'Mean Marg':>9s} | {'Z2 Marg':>9s} | {'OT-EB NLL':>9s} | " + " | ".join(
        f"k={k:2d}" for k in ks
    )
    print(hdr)
    print("-" * len(hdr))
    for name, d in results.items():
        k_str = " | ".join(f"{d['by_k'][str(k)]['marg_nll']:6.4f}" for k in ks)
        print(
            f"{name:32s} | {d['mean_marg_nll']:9.4f} | {d['mean_z2_marg_nll']:9.4f} | "
            f"{d['mean_ot_eb_nll']:9.4f} | {k_str}"
        )


RMPS_MAGIC = b"RMPS"
RMPS_VERSION = 1
RMPS_VERSION_V3 = 2


@torch.no_grad()
def export_mps_binary(cat: GameCatalog, mdl: U1Z2MpsDeckPrior, out_path: Path) -> int:
    """Export trained Full-MPS (`mode == 'full'`) model in compact little-endian RMPS v1/v3 format."""
    if mdl.mode != "full":
        raise ValueError(f"RMPS binary export requires mode='full', got {mdl.mode!r}")
    mdl.eval()
    W0, W1, W2 = mdl.get_site_cores()
    w0_np = W0.detach().cpu().numpy().astype("<f4")
    w1_np = W1.detach().cpu().numpy().astype("<f4")
    w2_np = W2.detach().cpu().numpy().astype("<f4")

    n_sites = mdl.num_sites
    n_legend_sites = mdl.n_legend_sites
    chi = mdl.chi
    n_chars = len(cat.char_ids)
    char_emb_w = mdl.char_emb.weight.detach().cpu().numpy().astype("<f4")
    char_emb_dim = int(char_emb_w.shape[1])

    fc1 = mdl.team_mlp[0]
    fc2 = mdl.team_mlp[3]
    assert isinstance(fc1, nn.Linear) and isinstance(fc2, nn.Linear)
    fc1_w = fc1.weight.detach().cpu().numpy().astype("<f4")
    fc1_b = fc1.bias.detach().cpu().numpy().astype("<f4")
    fc2_w = fc2.weight.detach().cpu().numpy().astype("<f4")
    fc2_b = fc2.bias.detach().cpu().numpy().astype("<f4")
    hidden_dim = int(fc1_w.shape[0])
    in_dim = int(fc1_w.shape[1])
    n_char_feats = in_dim - 3 * char_emb_dim
    assert n_char_feats > 0

    vl_w = mdl.vL_head.weight.detach().cpu().numpy().astype("<f4")
    vl_b = mdl.vL_head.bias.detach().cpu().numpy().astype("<f4")

    # Algebraically fold `card_proj(h) + sem_proj(h) @ card_sem.T` into `[n_sites, hidden_dim]`.
    card_w = mdl.card_proj.weight.detach().cpu().numpy().astype(np.float64)
    card_b = mdl.card_proj.bias.detach().cpu().numpy().astype(np.float64)
    sem_w = mdl.sem_proj.weight.detach().cpu().numpy().astype(np.float64)
    sem_b = mdl.sem_proj.bias.detach().cpu().numpy().astype(np.float64)
    card_sem = mdl.card_sem.detach().cpu().numpy().astype(np.float64)
    aff_w = (card_w + card_sem @ sem_w).astype("<f4")
    aff_b = (card_b + card_sem @ sem_b).astype("<f4")
    bias1 = mdl.bias1.detach().cpu().numpy().astype("<f4")
    bias2 = mdl.bias2.detach().cpu().numpy().astype("<f4")

    rmps_version = RMPS_VERSION_V3 if cat.v3_special_energy else RMPS_VERSION
    if getattr(cat, "custom_static_sem_override", False):
        raise ValueError(
            "Refusing to export RMPS binary with a non-default --static-sem override: "
            "Rust RMPS v1/v3 hardcodes static_sem.bin (v1) and static_sem_v10.bin (v3)."
        )
    buf = bytearray()
    buf += struct.pack(
        "<4sIIIIIIII",
        RMPS_MAGIC,
        rmps_version,
        chi,
        n_sites,
        n_legend_sites,
        n_chars,
        char_emb_dim,
        n_char_feats,
        hidden_dim,
    )
    buf += np.asarray(cat.char_ids, dtype="<u4").tobytes()
    buf += np.ascontiguousarray(char_emb_w, dtype="<f4").tobytes()
    buf += np.ascontiguousarray(fc1_w, dtype="<f4").tobytes()
    buf += np.ascontiguousarray(fc1_b, dtype="<f4").tobytes()
    buf += np.ascontiguousarray(fc2_w, dtype="<f4").tobytes()
    buf += np.ascontiguousarray(fc2_b, dtype="<f4").tobytes()
    buf += np.ascontiguousarray(vl_w, dtype="<f4").tobytes()
    buf += np.ascontiguousarray(vl_b, dtype="<f4").tobytes()
    buf += np.ascontiguousarray(aff_w, dtype="<f4").tobytes()
    buf += np.ascontiguousarray(aff_b, dtype="<f4").tobytes()
    buf += np.ascontiguousarray(bias1, dtype="<f4").tobytes()
    buf += np.ascontiguousarray(bias2, dtype="<f4").tobytes()

    for k in range(n_sites):
        oid = int(cat.site_oids[k])
        max_c = int(cat.site_max_copies[k])
        is_leg = 1 if bool(cat.site_is_legend[k]) else 0
        buf += struct.pack("<IBB2x", oid, max_c, is_leg)
        buf += np.ascontiguousarray(w0_np[k], dtype="<f4").tobytes()
        buf += np.ascontiguousarray(w1_np[k], dtype="<f4").tobytes()
        buf += np.ascontiguousarray(w2_np[k], dtype="<f4").tobytes()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    return len(buf)


def print_golden_reference(
    cat: GameCatalog,
    mdl: U1Z2MpsDeckPrior,
    params: dict[str, np.ndarray],
    sample_deck: DeckRecord,
) -> dict:
    """Compute and print a 1-team golden reference check for Python-vs-Rust `< 1e-4` parity."""
    trio = sample_deck.trio
    vL, u1, u2 = mdl.get_team_params_np(cat, trio)
    legal = legal_mask_for_team(cat, trio, filter_weapon=True)
    r0 = r0_precontract_team(params, vL, u1, u2, legal, cat.n_legend_sites, mdl.mode)
    seen_oids = Counter(sample_deck.cards[:5])
    seen_pairs = sorted((int(oid), int(c)) for oid, c in seen_oids.items())
    seen_sites = {cat.oid_to_site[oid]: c for oid, c in seen_pairs}
    _p_n, exp_rem, log_z = r0_forward_backward(r0, seen_sites)
    top5_idx = np.argsort(-exp_rem)[:5]
    top5 = [(int(cat.site_oids[i]), float(exp_rem[i])) for i in top5_idx]
    golden = {
        "team_ids": [int(c) for c in trio],
        "seen_cards": seen_pairs,
        "log_z": float(log_z),
        "sum_exp_remaining": float(exp_rem.sum()),
        "v_left": [float(x) for x in vL],
        "top5_exp_remaining": top5,
    }
    print(f"\n=== GOLDEN REFERENCE CHECK (Full-MPS chi={mdl.chi}) ===", flush=True)
    print(f"  team_ids           = {golden['team_ids']}", flush=True)
    print(f"  seen_cards         = {golden['seen_cards']}", flush=True)
    print(f"  log_z              = {golden['log_z']:.6f}", flush=True)
    print(f"  sum_exp_remaining  = {golden['sum_exp_remaining']:.6f}", flush=True)
    print(
        f"  top5_exp_remaining = {[(oid, round(val, 6)) for oid, val in top5]}",
        flush=True,
    )
    print(f"  GOLDEN_JSON: {json.dumps(golden)}", flush=True)
    return golden


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier A4 U(1)xZ2 MPS Deck Prior Benchmark")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--chi", type=int, default=8, help="Bond dimension for --export-only (default 8).")
    parser.add_argument(
        "--char-id-dropout",
        type=float,
        default=0.0,
        help="Unscaled per-char-slot embedding dropout during training (default 0.0).",
    )
    parser.add_argument(
        "--no-filter-weapon",
        action="store_true",
        help="Disable weapon-type legality filter during training (legacy v1 behavior).",
    )
    parser.add_argument(
        "--filter-blessing",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Filter training/val decks to tournament-strict <= 1 Blessing (default True).",
    )
    parser.add_argument(
        "--extra-pool",
        action="append",
        default=[],
        help=(
            "Repeatable <path>:<mult> extra TOML deck pool merged with universal_v6.toml. "
            "Deduplicates canonical (trio, cards) keeping max effective weight = "
            "mult * (1 + 0.25 * log1p(max(raw_weight, 0)))."
        ),
    )
    parser.add_argument(
        "--eval-overlay",
        type=str,
        default="",
        help="Optional TOML deck pool for held-out overlay NLL + unseen-trio NLL gating.",
    )
    parser.add_argument(
        "--compare-v2",
        action="store_true",
        help="Run fast holdout unseen-trio comparison: chi=8/drop=0.0, chi=12/drop=0.0, chi=8/drop=0.10 (wf=1).",
    )
    parser.add_argument(
        "--export-bin",
        type=str,
        default="",
        help="Optional path to export trained Full-MPS binary (RMPS v1).",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Train ONLY Full-MPS (--chi, --char-id-dropout) on full universal_v6, export --export-bin, and exit.",
    )
    parser.add_argument(
        "--v3-special-energy",
        action="store_true",
        help="Use max(max_energy, special_energy_max) with /15.0 and /7.0 denominators (default False keeps v2 exact).",
    )
    parser.add_argument(
        "--static-sem",
        type=str,
        default="",
        help="Optional override path for static_sem*.bin (default: crates/retaim-core/src/v2/generated/static_sem.bin).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    device = torch.device(args.device)
    static_sem_path = Path(args.static_sem).resolve() if args.static_sem else None
    print(f"Loading catalog & deck pools from {repo_root} (device={device})...", flush=True)
    cat = load_catalog(
        repo_root,
        static_sem_path=static_sem_path,
        v3_special_energy=args.v3_special_energy,
    )
    univ_decks = load_deck_pool(cat, repo_root / "decks/universal_v6.toml")
    live_decks = load_deck_pool(cat, repo_root / "decks/live_meta.toml")
    extra_pools: list[tuple[list[DeckRecord], float]] = []
    for raw_ep in args.extra_pool:
        ep_path, ep_mult = parse_extra_pool_spec(raw_ep)
        ep_resolved = ep_path.resolve()
        if not ep_resolved.is_file():
            raise SystemExit(f"--extra-pool file not found: {ep_resolved}")
        extra_pools.append((load_deck_pool(cat, ep_resolved), ep_mult))
    eval_overlay_decks: list[DeckRecord] = []
    if args.eval_overlay:
        eo_path = Path(args.eval_overlay).resolve()
        if not eo_path.is_file():
            raise SystemExit(f"--eval-overlay file not found: {eo_path}")
        eval_overlay_decks = load_deck_pool(cat, eo_path)
    print(
        f"Loaded {len(cat.site_oids)} action cards ({cat.n_legend_sites} Legends), "
        f"{len(univ_decks)} universal_v6 decks, {len(live_decks)} live_meta decks, "
        f"{len(extra_pools)} extra pool(s), {len(eval_overlay_decks)} eval_overlay decks.",
        flush=True,
    )

    filter_weapon = not args.no_filter_weapon
    filter_blessing = bool(args.filter_blessing)
    rng_split = np.random.default_rng(20261223)

    if args.export_only:
        if not args.export_bin:
            raise SystemExit("--export-only requires --export-bin <path>")
        export_corpus, pool_summary = merge_weighted_pools(univ_decks, extra_pools)
        print(f"Merged export corpus ({len(export_corpus)} unique decks): {pool_summary}", flush=True)
        # Spectrally seriate on the FULL export training corpus (never omitting held-out live_meta).
        reorder_universal_sites_spectral(cat, export_corpus)
        print(
            f"\n--- Training Full-MPS (chi={args.chi}, char_id_dropout={args.char_id_dropout}, "
            f"filter_weapon={filter_weapon}, filter_blessing={filter_blessing}) "
            f"on FULL merged corpus ({len(export_corpus)} decks) for export ---",
            flush=True,
        )
        u_all_trios = sorted({d.trio for d in export_corpus})
        perm_all = rng_split.permutation(len(u_all_trios))
        val_all_trios = {u_all_trios[i] for i in perm_all[: max(1, len(u_all_trios) // 20)]}
        train_all = [d for d in export_corpus if d.trio not in val_all_trios]
        val_all = [d for d in export_corpus if d.trio in val_all_trios]
        mdl, info = train_mps_model(
            cat,
            train_all,
            val_all,
            mode="full",
            chi=args.chi,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.wd,
            device=device,
            seed=args.seed,
            char_id_dropout=args.char_id_dropout,
            filter_weapon=filter_weapon,
            filter_blessing=filter_blessing,
        )
        params = mdl.export_numpy_params()
        export_path = Path(args.export_bin)
        n_bytes = export_mps_binary(cat, mdl, export_path)
        print(
            f"Exported Full-MPS (chi={args.chi}) binary to {export_path} ({n_bytes:,} bytes, "
            f"val_joint_nll={info['best_val_joint_nll']:.4f}, train_sec={info['train_sec']:.1f}s)",
            flush=True,
        )
        golden = print_golden_reference(cat, mdl, params, live_decks[0])
        overlay_eval_res = None
        if eval_overlay_decks:
            exp_keys = {(d.trio, d.cards) for d in export_corpus}
            overlap = sum(1 for d in eval_overlay_decks if (d.trio, d.cards) in exp_keys)
            if overlap > 0:
                print(
                    f"[WARN] {overlap}/{len(eval_overlay_decks)} --eval-overlay decks overlap "
                    "the export training corpus (in-sample diagnostic only).",
                    flush=True,
                )
            opp_exp = OppDeckPosteriorReplica(cat, export_corpus)
            lbl = f"Full-MPS (chi={args.chi})"
            overlay_eval_res = eval_benchmark_suite(
                cat,
                eval_overlay_decks,
                opp_exp,
                {lbl: (mdl, params)},
                ks=(0, 2, 5, 10),
                exclude_true_deck=True,
                tech_swap_4=False,
            )
            print_table(
                f"EXPORT DIAGNOSTIC: --eval-overlay ({len(eval_overlay_decks)} decks)",
                overlay_eval_res,
                (0, 2, 5, 10),
            )
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(
                json.dumps(
                    {
                        "chi": args.chi,
                        "char_id_dropout": args.char_id_dropout,
                        "filter_weapon": filter_weapon,
                        "filter_blessing": filter_blessing,
                        "pool_summary": pool_summary,
                        "train_meta": info,
                        "export_bytes": n_bytes,
                        "golden": golden,
                        "eval_overlay": overlay_eval_res,
                    },
                    indent=2,
                )
            )
        return

    # -----------------------------------------------------------------------
    # Split 1: Full universal_v6 -> live_meta (In-Library LOO + 4-Card Tech Swaps)
    # Split 2: 20% Held-Out Unseen Character Trios (strictly removed from ALL
    #          training pools AND OppDeckPosterior library!)
    # -----------------------------------------------------------------------
    live_trios_sorted = sorted({d.trio for d in live_decks})
    perm_t = rng_split.permutation(len(live_trios_sorted))
    n_holdout = max(1, round(0.20 * len(live_trios_sorted)))  # 20 out of 102 trios
    holdout_trios = {live_trios_sorted[i] for i in perm_t[:n_holdout]}
    holdout_live_decks = [d for d in live_decks if d.trio in holdout_trios]
    overlay_keys = {(d.trio, d.cards) for d in eval_overlay_decks}

    univ_no_holdout = [
        d for d in univ_decks if d.trio not in holdout_trios and (d.trio, d.cards) not in overlay_keys
    ]
    extra_no_holdout = [
        ([d for d in ds if d.trio not in holdout_trios and (d.trio, d.cards) not in overlay_keys], m)
        for ds, m in extra_pools
    ]
    train_corpus_no_holdout, pool_summary_no_holdout = merge_weighted_pools(
        univ_no_holdout, extra_no_holdout
    )
    print(
        f"Held-out unseen trios split: {len(holdout_trios)}/{len(live_trios_sorted)} trios "
        f"({len(holdout_live_decks)} live_meta decks; removed "
        f"{len(univ_decks) - len(univ_no_holdout)} decks from universal_v6).",
        flush=True,
    )
    if extra_pools or overlay_keys:
        print(
            f"Merged no-holdout corpus ({len(train_corpus_no_holdout)} unique decks): "
            f"{pool_summary_no_holdout}",
            flush=True,
        )

    # Spectrally seriate universal sites using ONLY `train_corpus_no_holdout` (zero leakage!)
    reorder_universal_sites_spectral(cat, train_corpus_no_holdout)

    def _eval_overlay_bundle(
        opp_lib: OppDeckPosteriorReplica,
        models: dict[str, tuple[U1Z2MpsDeckPrior, dict[str, np.ndarray]]],
        ks: tuple[int, ...],
        label_prefix: str,
    ) -> dict[str, Any] | None:
        if not eval_overlay_decks:
            return None
        lib_trios = {d.trio for d in train_corpus_no_holdout}
        ov_unseen = [d for d in eval_overlay_decks if d.trio not in lib_trios]
        res_all = eval_benchmark_suite(
            cat, eval_overlay_decks, opp_lib, models, ks=ks, exclude_true_deck=True, tech_swap_4=False
        )
        print_table(
            f"{label_prefix}: --eval-overlay ALL ({len(eval_overlay_decks)} decks, canon-excluded)",
            res_all,
            ks,
        )
        res_unseen_ov = None
        if ov_unseen:
            res_unseen_ov = eval_benchmark_suite(
                cat, ov_unseen, opp_lib, models, ks=ks, exclude_true_deck=True, tech_swap_4=False
            )
            print_table(
                f"{label_prefix}: --eval-overlay UNSEEN TRIOS ({len(ov_unseen)} decks)",
                res_unseen_ov,
                ks,
            )
        return {"all": res_all, "unseen_trios": res_unseen_ov}

    if args.compare_v2:
        u_trios = sorted({d.trio for d in train_corpus_no_holdout})
        perm_u = rng_split.permutation(len(u_trios))
        val_u_trios = {u_trios[i] for i in perm_u[: max(1, len(u_trios) // 20)]}
        train_u = [d for d in train_corpus_no_holdout if d.trio not in val_u_trios]
        val_u = [d for d in train_corpus_no_holdout if d.trio in val_u_trios]
        opp_no_holdout = OppDeckPosteriorReplica(cat, train_corpus_no_holdout)
        wf_int = int(filter_weapon)
        raw_v2_configs = [
            (
                f"Full-MPS (chi={args.chi}, drop={args.char_id_dropout}, wf={wf_int})",
                "full",
                args.chi,
                args.char_id_dropout,
                filter_weapon,
            ),
            (f"Full-MPS (chi=12, drop=0.0, wf={wf_int})", "full", 12, 0.0, filter_weapon),
            (f"Full-MPS (chi=8, drop=0.10, wf={wf_int})", "full", 8, 0.10, filter_weapon),
        ]
        seen_cfg: set[tuple[str, int, float, bool]] = set()
        v2_configs: list[tuple[str, str, int, float, bool]] = []
        for name, mode, chi, cdrop, wf in raw_v2_configs:
            key = (mode, int(chi), round(float(cdrop), 6), bool(wf))
            if key not in seen_cfg:
                seen_cfg.add(key)
                v2_configs.append((name, mode, chi, cdrop, wf))
        models_v2: dict[str, tuple[U1Z2MpsDeckPrior, dict[str, np.ndarray]]] = {}
        meta_v2: dict[str, dict] = {}
        for name, mode, chi, cdrop, wf in v2_configs:
            print(f"\n--- Training {name} (bf={int(filter_blessing)}) ---", flush=True)
            mdl, info = train_mps_model(
                cat,
                train_u,
                val_u,
                mode=mode,
                chi=chi,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.wd,
                device=device,
                seed=args.seed,
                char_id_dropout=cdrop,
                filter_weapon=wf,
                filter_blessing=filter_blessing,
            )
            models_v2[name] = (mdl, mdl.export_numpy_params())
            meta_v2[name] = info
        ks = (0, 2, 5, 10)
        res_unseen = eval_benchmark_suite(
            cat,
            holdout_live_decks,
            opp_no_holdout,
            models_v2,
            ks=ks,
            exclude_true_deck=True,
            tech_swap_4=False,
        )
        print_table(
            f"V2 COMPARISON: 20% HELD-OUT UNSEEN TRIOS ({len(holdout_trios)} trios, {len(holdout_live_decks)} decks)",
            res_unseen,
            ks,
        )
        res_swap = eval_benchmark_suite(
            cat, live_decks, opp_no_holdout, models_v2, ks=ks, exclude_true_deck=True, tech_swap_4=True
        )
        print_table(
            "V2 COMPARISON: 4-CARD TECH-SWAP (live_meta vs univ_no_holdout)",
            res_swap,
            ks,
        )
        res_overlay_v2 = _eval_overlay_bundle(opp_no_holdout, models_v2, ks, "V2 COMPARISON")
        # Zero-shot unseen-char probe: mask 1 character slot ID to unknown (emb=0, dense tags kept).
        zs_res: dict[str, dict[str, float]] = {}
        for name, (mdl, params) in models_v2.items():
            mdl.eval()
            tot_nll = 0.0
            tot_c = 0
            tot_ot = 0.0
            tot_d = 0
            for deck in holdout_live_decks:
                legal = legal_mask_for_team(cat, deck.trio, filter_weapon=filter_weapon)
                for mslot in (0, 1, 2):
                    vL, u1, u2 = mdl.get_team_params_np(cat, deck.trio, mask_slot=mslot)
                    r0 = r0_precontract_team(params, vL, u1, u2, legal, cat.n_legend_sites, mdl.mode)
                    p_n, exp_rem, _ = r0_forward_backward(r0, {})
                    exp_tot = p_n[:, 1] + 2.0 * p_n[:, 2]
                    q_mps = exp_rem / max(exp_rem.sum(), 1e-12)
                    for oid in deck.cards:
                        tot_nll -= math.log(max(1e-4, q_mps[cat.oid_to_site[oid]]))
                        tot_c += 1
                    for oid in set(deck.cards):
                        tot_ot -= math.log(min(1.0, max(1e-4, exp_tot[cat.oid_to_site[oid]] / 2.0)))
                        tot_d += 1
            zs_res[name] = {
                "mean_marg_nll": tot_nll / max(tot_c, 1),
                "mean_ot_eb_nll": tot_ot / max(tot_d, 1),
            }
        print("\n=== ZERO-SHOT UNSEEN-CHAR PROBE (1 slot emb=0, dense tags kept, k=0) ===", flush=True)
        for name, r in zs_res.items():
            print(
                f"  {name:34s} | marg_nll={r['mean_marg_nll']:.4f} | ot_eb_nll={r['mean_ot_eb_nll']:.4f}",
                flush=True,
            )
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(
                json.dumps(
                    {
                        "pool_summary": pool_summary_no_holdout,
                        "filter_weapon": filter_weapon,
                        "filter_blessing": filter_blessing,
                        "train_meta": meta_v2,
                        "bench_2_unseen_trios": res_unseen,
                        "bench_3_tech_swap_4": res_swap,
                        "eval_overlay": res_overlay_v2,
                        "zero_shot_masked_char": zs_res,
                    },
                    indent=2,
                )
            )
            print(f"\nSaved v2 comparison JSON to {args.out_json}", flush=True)
        return

    # Internal 5% validation split of `train_corpus_no_holdout` for early stopping
    u_trios = sorted({d.trio for d in train_corpus_no_holdout})
    perm_u = rng_split.permutation(len(u_trios))
    val_u_trios = {u_trios[i] for i in perm_u[: max(1, len(u_trios) // 20)]}

    # Build OppDeckPosterior libraries
    univ_no_overlay = [d for d in univ_decks if (d.trio, d.cards) not in overlay_keys]
    extra_no_overlay = [
        ([d for d in ds if (d.trio, d.cards) not in overlay_keys], m) for ds, m in extra_pools
    ]
    full_corpus, pool_summary_full = merge_weighted_pools(univ_no_overlay, extra_no_overlay)
    opp_merged = OppDeckPosteriorReplica(cat, full_corpus + live_decks)
    opp_univ_only = OppDeckPosteriorReplica(cat, full_corpus)
    opp_no_holdout = OppDeckPosteriorReplica(cat, train_corpus_no_holdout)

    train_u = [d for d in train_corpus_no_holdout if d.trio not in val_u_trios]
    val_u = [d for d in train_corpus_no_holdout if d.trio in val_u_trios]

    configs = [
        ("Factorized-DP (chi=1)", "factorized", 1),
        ("Diag-MPS (chi=4)", "diagonal", 4),
        ("Diag-MPS (chi=8)", "diagonal", 8),
        ("Diag-MPS (chi=16)", "diagonal", 16),
        ("Full-MPS (chi=4)", "full", 4),
        (f"Full-MPS (chi={args.chi})", "full", args.chi),
        ("Full-MPS (chi=16)", "full", 16),
    ]
    dedup_configs: list[tuple[str, str, int]] = []
    seen_dc: set[tuple[str, int]] = set()
    for name, mode, chi in configs:
        if (mode, int(chi)) not in seen_dc:
            seen_dc.add((mode, int(chi)))
            dedup_configs.append((name, mode, chi))

    print(
        f"\n--- Training models on no-holdout corpus (cdrop={args.char_id_dropout}, "
        f"wf={filter_weapon}, bf={filter_blessing}) ---",
        flush=True,
    )
    models_no_holdout: dict[str, tuple[U1Z2MpsDeckPrior, dict[str, np.ndarray]]] = {}
    train_meta: dict[str, dict] = {}
    for name, mode, chi in dedup_configs:
        mdl, info = train_mps_model(
            cat,
            train_u,
            val_u,
            mode=mode,
            chi=chi,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.wd,
            device=device,
            seed=args.seed,
            char_id_dropout=args.char_id_dropout,
            filter_weapon=filter_weapon,
            filter_blessing=filter_blessing,
        )
        models_no_holdout[name] = (mdl, mdl.export_numpy_params())
        train_meta[name] = info

    # Also train primary Full-MPS (`--chi`), Diag-MPS (chi=8), Factorized-DP (chi=1) on FULL corpus
    print(
        f"\n--- Training primary models on FULL merged corpus ({len(full_corpus)} decks) ---",
        flush=True,
    )
    u_all_trios = sorted({d.trio for d in full_corpus})
    perm_all = rng_split.permutation(len(u_all_trios))
    val_all_trios = {u_all_trios[i] for i in perm_all[: max(1, len(u_all_trios) // 20)]}
    train_all = [d for d in full_corpus if d.trio not in val_all_trios]
    val_all = [d for d in full_corpus if d.trio in val_all_trios]
    primary_full_key = f"Full-MPS (chi={args.chi})"
    models_full: dict[str, tuple[U1Z2MpsDeckPrior, dict[str, np.ndarray]]] = {}
    for name, mode, chi in (
        ("Factorized-DP (chi=1)", "factorized", 1),
        ("Diag-MPS (chi=8)", "diagonal", 8),
        (primary_full_key, "full", args.chi),
    ):
        mdl, info = train_mps_model(
            cat,
            train_all,
            val_all,
            mode=mode,
            chi=chi,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.wd,
            device=device,
            seed=args.seed,
            char_id_dropout=args.char_id_dropout,
            filter_weapon=filter_weapon,
            filter_blessing=filter_blessing,
        )
        models_full[name] = (mdl, mdl.export_numpy_params())
        train_meta[f"full:{name}"] = info

    # -----------------------------------------------------------------------
    # Benchmark 1a: Exact `offline_ot_eb_vs_flat_recall_logloss` LOO Protocol
    # -----------------------------------------------------------------------
    res_ot_eb = eval_exact_offline_ot_eb_protocol(cat, opp_merged, live_decks, models_full)
    print("\n=== BENCHMARK 1a: EXACT `offline_ot_eb_vs_flat_recall_logloss` LOO (278 cases) ===")
    for name, d in res_ot_eb.items():
        ot_s = f"{d['offline_ot_eb_nll']:.4f}" if d["offline_ot_eb_nll"] is not None else "   N/A"
        print(f"  {name:32s} | offline_ot_eb_nll={ot_s} | proper_marg_nll={d['proper_marg_nll']:.4f}")

    # -----------------------------------------------------------------------
    # Benchmark 1b: In-Library LOO on live_meta (175 decks, k in {0, 2, 5, 10})
    # -----------------------------------------------------------------------
    ks = (0, 2, 5, 10)
    res_inlib_merged = eval_benchmark_suite(
        cat, live_decks, opp_merged, models_full, ks=ks, exclude_true_deck=True, tech_swap_4=False
    )
    print_table(
        "BENCHMARK 1b: IN-LIBRARY LOO (live_meta 175 decks; Opp=merged_lib LOO, MPS=univ_v6 only)",
        res_inlib_merged,
        ks,
    )

    res_inlib_univ = eval_benchmark_suite(
        cat, live_decks, opp_univ_only, models_full, ks=ks, exclude_true_deck=True, tech_swap_4=False
    )
    print_table(
        "BENCHMARK 1c: STRICT ZERO-LEAKAGE (live_meta 175 decks; BOTH Opp & MPS = univ_v6 only)",
        res_inlib_univ,
        ks,
    )

    univ_trio_set = {d.trio for d in univ_decks}
    live_seen_trios = [d for d in live_decks if d.trio in univ_trio_set]
    live_unseen_trios = [d for d in live_decks if d.trio not in univ_trio_set]
    res_1c_seen = eval_benchmark_suite(
        cat, live_seen_trios, opp_univ_only, models_full, ks=ks, exclude_true_deck=True, tech_swap_4=False
    )
    print_table(
        f"BENCHMARK 1c-SEEN: live_meta trios IN universal_v6 ({len(live_seen_trios)} decks)",
        res_1c_seen,
        ks,
    )
    res_1c_unseen = eval_benchmark_suite(
        cat, live_unseen_trios, opp_univ_only, models_full, ks=ks, exclude_true_deck=True, tech_swap_4=False
    )
    print_table(
        f"BENCHMARK 1c-UNSEEN: live_meta trios ABSENT from universal_v6 ({len(live_unseen_trios)} decks, 41 trios)",
        res_1c_unseen,
        ks,
    )

    # -----------------------------------------------------------------------
    # Benchmark 2: 20% Held-Out Unseen Character Trios (strictly removed from both!)
    # -----------------------------------------------------------------------
    res_unseen = eval_benchmark_suite(
        cat,
        holdout_live_decks,
        opp_no_holdout,
        models_no_holdout,
        ks=ks,
        exclude_true_deck=True,
        tech_swap_4=False,
    )
    print_table(
        f"BENCHMARK 2: 20% HELD-OUT UNSEEN TRIOS ({len(holdout_trios)} trios, {len(holdout_live_decks)} decks)",
        res_unseen,
        ks,
    )

    # -----------------------------------------------------------------------
    # Benchmark 3: 4-Card Tech-Swap Adaptation (175 live_meta decks)
    # -----------------------------------------------------------------------
    res_swap = eval_benchmark_suite(
        cat, live_decks, opp_merged, models_full, ks=ks, exclude_true_deck=True, tech_swap_4=True
    )
    print_table(
        "BENCHMARK 3: 4-CARD TECH-SWAP ADAPTATION (175 live_meta decks, 4 legal cards swapped)",
        res_swap,
        ks,
    )

    res_overlay_full = _eval_overlay_bundle(opp_no_holdout, models_no_holdout, ks, "BENCHMARK")

    # -----------------------------------------------------------------------
    # Benchmark 4: R0 Pre-Contraction Exactness & CPU Latency
    # -----------------------------------------------------------------------
    r0_bench = {}
    for name in ("Diag-MPS (chi=8)", primary_full_key):
        mdl, params = models_full[name]
        r0_bench[name] = benchmark_r0_exactness_and_latency(cat, mdl, params, live_decks[0])
    print("\n=== BENCHMARK 4: R0 PRE-CONTRACTION EXACTNESS & NUMPY CPU LATENCY ===")
    for name, b in r0_bench.items():
        print(
            f"  {name:20s}: logZ_diff={b['logZ_diff']:.2e}, marg_max_diff={b['marginal_max_diff']:.2e}, "
            f"sum_rem={b['sum_exp_rem']:.5f}/{b['expected_rem']:.0f}, sum_leg={b['sum_legend_prob']:.4f}"
        )
        print(
            f"    NumPy latency: precontract({b['n_legal_full']})={b['numpy_r0_precontract_full_ms']:.2f} ms, "
            f"FB_sweep({b['n_legal_full']})={b['numpy_fb_sweep_full_ms']:.2f} ms, "
            f"FB_sweep({b['n_legal_120']})={b['numpy_fb_sweep_120_ms']:.2f} ms"
        )

    golden_ref = None
    if args.export_bin:
        mdl_exp, params_exp = models_full[primary_full_key]
        export_path = Path(args.export_bin)
        n_bytes = export_mps_binary(cat, mdl_exp, export_path)
        print(
            f"\nExported {primary_full_key} binary to {export_path} ({n_bytes:,} bytes)",
            flush=True,
        )
        golden_ref = print_golden_reference(cat, mdl_exp, params_exp, live_decks[0])

    if args.out_json:
        payload = {
            "pool_summary_no_holdout": pool_summary_no_holdout,
            "pool_summary_full": pool_summary_full,
            "filter_weapon": filter_weapon,
            "filter_blessing": filter_blessing,
            "train_meta": train_meta,
            "bench_1a_offline_ot_eb": res_ot_eb,
            "bench_1b_inlib_merged": res_inlib_merged,
            "bench_1c_inlib_univ_only": res_inlib_univ,
            "bench_1c_seen_trios": res_1c_seen,
            "bench_1c_unseen_trios": res_1c_unseen,
            "bench_2_unseen_trios": res_unseen,
            "bench_3_tech_swap_4": res_swap,
            "eval_overlay": res_overlay_full,
            "bench_4_r0_exactness_latency": r0_bench,
            "golden_ref": golden_ref,
        }
        Path(args.out_json).write_text(json.dumps(payload, indent=2))
        print(f"\nSaved JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
