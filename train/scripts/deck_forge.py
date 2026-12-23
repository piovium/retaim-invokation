# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase C2: Tournament-strict Deck Forge (`refine` mode).

Implements the Day-0 Red-Team-gated deck refinement loop:
- Decodes a target deck `(characters[3], cards[30])` via `_retaim_native.decode_share_code_full`.
- Builds a legal action-card candidate pool via `_retaim_native.legal_cards_for_team`
  (optionally intersected with observed cards from `--candidate-pools`).
- Enumerates tournament-strict legal 2-copy playset swaps (and optional 1-copy swaps),
  validated via `_retaim_native.encode_share_code_strict` (`total_legends <= 1`,
  `total_blessings <= 1`, resonance/talent/copy caps, `BLOCK_WORDS_RE`-clean 68-char code).
- Evaluates baseline and candidate decks against `--opp-decks` using CRN paired-seat
  `PyBatchEnv.paired_focus_eval` (`dtype=torch.int64`, `actions_is_i64=True`, step cap `512`).
- Applies the Day-0 significance gate (`delta_pp >= --min-delta-pp`, default `+3.0 pp`) plus
  optional direct paired H2H confirmation (`--h2h-games`, `paired_score_ci_95` from `cuda_arena`).
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

import torch


def load_decks(path: Path) -> list[dict[str, Any]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return list(data["deck"])


def _elo_from_score(score: float) -> float:
    s = min(max(score, 1e-4), 1.0 - 1e-4)
    return 400.0 * math.log10(s / (1.0 - s))


def _write_single_deck_toml(path: Path, name: str, share_code: str) -> None:
    safe_name = (
        name.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", " ")
        .replace("\r", " ")
    )
    path.write_text(
        f'[[deck]]\nname = "{safe_name}"\nshare_code = "{share_code}"\n',
        encoding="utf-8",
    )


def build_candidate_cards(
    characters: tuple[int, int, int],
    *,
    candidate_pools: list[Path] | None = None,
    all_legal: bool = False,
) -> list[int]:
    """Return sorted legal card official IDs for `characters`."""
    from retaim_train import _retaim_native as native

    legal = [int(c) for c in native.legal_cards_for_team(list(characters))]
    if all_legal or not candidate_pools:
        return legal
    legal_set = set(legal)
    observed: set[int] = set()
    for pool_path in candidate_pools:
        for d in load_decks(pool_path):
            sc = d.get("share_code")
            if not sc:
                continue
            _, cards = native.decode_share_code_full(str(sc))
            for cid in cards:
                ci = int(cid)
                if ci in legal_set:
                    observed.add(ci)
    return sorted(observed)


def generate_swap_candidates(
    characters: tuple[int, int, int],
    base_cards: tuple[int, ...],
    candidate_pool: list[int],
    *,
    include_singletons: bool = False,
    max_swaps: int | None = None,
) -> list[dict[str, Any]]:
    """Generate tournament-strict legal `-k x old -> +k x new` swap candidates."""
    from retaim_train import _retaim_native as native

    if len(base_cards) != 30:
        raise ValueError(f"base_cards must have length 30, got {len(base_cards)}")
    if max_swaps is not None and max_swaps <= 0:
        return []
    counts = Counter(int(c) for c in base_cards)
    char_list = list(characters)
    pool_set = sorted({int(c) for c in candidate_pool})
    seen_sigs: set[tuple[int, ...]] = {tuple(sorted(int(c) for c in base_cards))}
    out: list[dict[str, Any]] = []

    removable_2 = sorted(cid for cid, cnt in counts.items() if cnt == 2)
    for old_id in removable_2:
        for new_id in pool_set:
            if counts.get(new_id, 0) != 0:
                continue
            new_cards = [new_id if int(c) == old_id else int(c) for c in base_cards]
            sig = tuple(sorted(new_cards))
            if sig in seen_sigs:
                continue
            try:
                new_code = native.encode_share_code_strict(char_list, new_cards)
            except (ValueError, OverflowError):
                continue
            seen_sigs.add(sig)
            out.append(
                {
                    "copies": 2,
                    "remove": [old_id, old_id],
                    "add": [new_id, new_id],
                    "cards": new_cards,
                    "share_code": new_code,
                    "label": f"-2x{old_id}+2x{new_id}",
                }
            )
            if max_swaps is not None and len(out) >= max_swaps:
                return out

    if include_singletons:
        removable_1 = sorted(cid for cid, cnt in counts.items() if cnt >= 1)
        for old_id in removable_1:
            for new_id in pool_set:
                if new_id == old_id or counts.get(new_id, 0) >= 2:
                    continue
                new_cards = [int(c) for c in base_cards]
                pos = new_cards.index(old_id)
                new_cards[pos] = new_id
                sig = tuple(sorted(new_cards))
                if sig in seen_sigs:
                    continue
                try:
                    new_code = native.encode_share_code_strict(char_list, new_cards)
                except ValueError:
                    continue
                seen_sigs.add(sig)
                out.append(
                    {
                        "copies": 1,
                        "remove": [old_id],
                        "add": [new_id],
                        "cards": new_cards,
                        "share_code": new_code,
                        "label": f"-1x{old_id}+1x{new_id}",
                    }
                )
                if max_swaps is not None and len(out) >= max_swaps:
                    return out

    return out


@torch.no_grad()
def eval_paired_share_codes(
    net: Any,
    device: torch.device,
    cand_code: str,
    opp_toml_path: Path,
    num_games: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate `cand_code` vs `opp_toml_path` using paired-seat CRN `paired_focus_eval`."""
    from retaim_train import _retaim_native as native
    from retaim_train.cuda_arena import paired_score_ci_95
    from retaim_train.eval import _alloc_eval_host

    if num_games < 2 or num_games % 2 != 0:
        raise ValueError(f"num_games must be an even integer >= 2, got {num_games}")
    if not opp_toml_path.is_file():
        raise FileNotFoundError(f"opponent deck TOML not found: {opp_toml_path}")

    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    with tempfile.TemporaryDirectory() as tmpdir:
        cand_toml = Path(tmpdir) / "cand.toml"
        _write_single_deck_toml(cand_toml, "Cand", cand_code)
        env = native.PyBatchEnv.paired_focus_eval(
            num_games,
            seed,
            str(cand_toml),
            str(opp_toml_path),
        )
        buf, ptrs = _alloc_eval_host(num_games)
        env.encode_all_into_ptrs(ptrs)

        finished = [False] * num_games
        scores = [0.5] * num_games
        chosen = torch.full((num_games,), 67, dtype=torch.int64)
        for _ in range(512):
            active_idx = [k for k in range(num_games) if not finished[k]]
            if not active_idx:
                break
            chosen.fill_(67)
            idx_t = torch.tensor(active_idx, dtype=torch.long)
            obs_t = buf["obs"].index_select(0, idx_t).to(device)
            tok_t = buf["tok"].index_select(0, idx_t).to(device)
            eq_t = buf["eq"].index_select(0, idx_t).to(device)
            msk_t = buf["mask"].index_select(0, idx_t).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                lp_t, _ = net.forward_policy(obs_t, tok_t, eq_t, msk_t)
            preds = lp_t.argmax(dim=-1).cpu().tolist()
            for gi, act in zip(active_idx, preds):
                chosen[gi] = int(act)
            env.step_range_into_ptrs(0, num_games, chosen.data_ptr(), True, ptrs)
            dones = buf["dones"].tolist()
            winners = buf["winners"].tolist()
            for k in range(num_games):
                if dones[k] and not finished[k]:
                    finished[k] = True
                    seat_cand = k % 2
                    if winners[k] == seat_cand:
                        scores[k] = 1.0
                    elif winners[k] <= 1:
                        scores[k] = 0.0
                    else:
                        scores[k] = 0.5

    done_scores = [scores[k] for k in range(num_games) if finished[k]]
    played = len(done_scores)
    wins = sum(1.0 for s in done_scores if s == 1.0)
    draws = sum(1.0 for s in done_scores if s == 0.5)
    losses = sum(1.0 for s in done_scores if s == 0.0)
    wr = (sum(done_scores) / played) if played > 0 else 0.5

    pair_means = [
        0.5 * (scores[2 * p] + scores[2 * p + 1])
        for p in range(num_games // 2)
        if finished[2 * p] and finished[2 * p + 1]
    ]
    ci_lo, ci_hi = paired_score_ci_95(pair_means) if pair_means else (0.0, 1.0)
    return {
        "played": played,
        "unfinished": num_games - played,
        "wins": int(wins),
        "losses": int(losses),
        "draws": int(draws),
        "win_rate": round(wr, 6),
        "paired_score_ci_95": [round(ci_lo, 6), round(ci_hi, 6)],
        "elo_delta": round(_elo_from_score(wr), 2),
        "paired_elo_ci_95": [round(_elo_from_score(ci_lo), 2), round(_elo_from_score(ci_hi), 2)],
    }


def select_promoted_swap(
    base_wr: float,
    ranked_results: list[dict[str, Any]],
    *,
    min_delta_pp: float = 3.0,
    h2h_min_ci_low: float = 0.50,
    require_h2h: bool = False,
) -> dict[str, Any] | None:
    """Fail-closed Day-0 significance gate for promoting a refined deck."""
    if not ranked_results:
        return None
    if not math.isfinite(base_wr) or not math.isfinite(min_delta_pp):
        return None
    best = ranked_results[0]
    best_wr = float(best.get("win_rate", float("nan")))
    if not math.isfinite(best_wr):
        return None
    if int(best.get("played", 0)) <= 0:
        return None
    delta_pp = (best_wr - float(base_wr)) * 100.0
    if delta_pp < min_delta_pp:
        return None
    h2h = best.get("h2h")
    if require_h2h and h2h is None:
        return None
    if h2h is not None:
        if "played" in h2h and int(h2h["played"]) <= 0:
            return None
        h2h_wr = float(h2h.get("win_rate", float("nan")))
        h2h_ci_lo = float(h2h["paired_score_ci_95"][0])
        if not math.isfinite(h2h_wr) or not math.isfinite(h2h_ci_lo):
            return None
        if h2h_wr <= 0.5:
            return None
        if h2h_ci_lo < h2h_min_ci_low:
            return None
    return best


def refine_deck(
    net: Any,
    device: torch.device,
    base_code: str,
    opp_toml_path: Path,
    candidate_pool: list[int],
    *,
    games: int = 128,
    h2h_games: int = 128,
    seed: int = 42,
    include_singletons: bool = False,
    max_swaps: int | None = None,
    top_k: int = 10,
    min_delta_pp: float = 3.0,
    h2h_min_ci_low: float = 0.50,
) -> dict[str, Any]:
    """Run full Day-0 Red-Team-gated deck refinement (`refine` mode)."""
    from retaim_train import _retaim_native as native

    if games < 2 or games % 2 != 0:
        raise ValueError(f"games must be an even integer >= 2, got {games}")
    if h2h_games < 0 or (h2h_games != 0 and (h2h_games < 2 or h2h_games % 2 != 0)):
        raise ValueError(f"h2h_games must be 0 or an even integer >= 2, got {h2h_games}")
    if not (math.isfinite(h2h_min_ci_low) and 0.0 < h2h_min_ci_low <= 1.0):
        raise ValueError(f"h2h_min_ci_low must be in (0, 1], got {h2h_min_ci_low}")
    if not math.isfinite(min_delta_pp):
        raise ValueError(f"min_delta_pp must be finite, got {min_delta_pp}")
    if not opp_toml_path.is_file():
        raise FileNotFoundError(f"opponent deck TOML not found: {opp_toml_path}")

    chars_raw, cards_raw = native.decode_share_code_full(base_code)
    chars = (int(chars_raw[0]), int(chars_raw[1]), int(chars_raw[2]))
    cards = tuple(int(c) for c in cards_raw)
    try:
        canonical_base = native.encode_share_code_strict(list(chars), list(cards))
        base_is_strict_legal = True
    except ValueError:
        # Allow refining server-legal decks (e.g. multiple Arcane Legends) into strict-legal swaps.
        canonical_base = base_code
        base_is_strict_legal = False

    swaps = generate_swap_candidates(
        chars,
        cards,
        candidate_pool,
        include_singletons=include_singletons,
        max_swaps=max_swaps,
    )
    t0 = time.perf_counter()
    base_stats = eval_paired_share_codes(net, device, canonical_base, opp_toml_path, games, seed)
    if int(base_stats["played"]) <= 0:
        raise RuntimeError("baseline evaluation finished 0 games; refusing to promote against phantom baseline")
    base_wr = float(base_stats["win_rate"])

    scored: list[dict[str, Any]] = []
    for idx, sw in enumerate(swaps):
        st = eval_paired_share_codes(net, device, sw["share_code"], opp_toml_path, games, seed)
        delta_pp = (float(st["win_rate"]) - base_wr) * 100.0
        scored.append(
            {
                "label": sw["label"],
                "copies": sw["copies"],
                "remove": sw["remove"],
                "add": sw["add"],
                "share_code": sw["share_code"],
                "win_rate": st["win_rate"],
                "delta_pp": round(delta_pp, 3),
                "paired_score_ci_95": st["paired_score_ci_95"],
                "played": st["played"],
            }
        )
        if (idx + 1) % 25 == 0 or idx + 1 == len(swaps):
            print(f"[DeckForge] {idx + 1}/{len(swaps)} swaps evaluated in {time.perf_counter() - t0:.1f}s")

    scored.sort(key=lambda r: (float(r["win_rate"]), float(r["paired_score_ci_95"][0])), reverse=True)
    top_results = scored[: max(1, top_k)]

    require_h2h = h2h_games > 0
    if require_h2h and top_results:
        best = top_results[0]
        raw_delta_pp = (float(best["win_rate"]) - base_wr) * 100.0
        if int(best["played"]) > 0 and math.isfinite(raw_delta_pp) and raw_delta_pp >= min_delta_pp:
            with tempfile.TemporaryDirectory() as tmpdir:
                base_toml = Path(tmpdir) / "base.toml"
                _write_single_deck_toml(base_toml, "Base", canonical_base)
                h2h_seed = (seed + 100_000) & 0xFFFF_FFFF
                best["h2h"] = eval_paired_share_codes(
                    net, device, best["share_code"], base_toml, h2h_games, h2h_seed
                )

    promoted = select_promoted_swap(
        base_wr,
        top_results,
        min_delta_pp=min_delta_pp,
        h2h_min_ci_low=h2h_min_ci_low,
        require_h2h=require_h2h,
    )
    return {
        "mode": "refine",
        "characters": list(chars),
        "base_share_code": canonical_base,
        "base_is_strict_legal": base_is_strict_legal,
        "base_stats": base_stats,
        "num_candidate_cards": len(candidate_pool),
        "num_swaps_evaluated": len(scored),
        "min_delta_pp": min_delta_pp,
        "h2h_games": h2h_games,
        "h2h_min_ci_low": h2h_min_ci_low,
        "top_swaps": top_results,
        "promoted": promoted,
        "promoted_share_code": promoted["share_code"] if promoted is not None else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _resolve_target_code(args: argparse.Namespace) -> str:
    if args.share_code:
        return str(args.share_code).strip()
    if not args.decks:
        raise ValueError("provide either --share-code or --decks (+ --deck-idx)")
    decks = load_decks(Path(args.decks))
    if args.deck_idx < 0 or args.deck_idx >= len(decks):
        raise ValueError(f"--deck-idx {args.deck_idx} out of range [0, {len(decks)})")
    return str(decks[args.deck_idx]["share_code"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase C2 Tournament-Strict Deck Forge (`refine` mode)")
    ap.add_argument("mode", nargs="?", choices=["refine"], default="refine")
    ap.add_argument("--ckpt", required=True, help="v6/v7/v8 .safetensors checkpoint")
    ap.add_argument("--share-code", default="", help="Target 68-char deck share code")
    ap.add_argument("--decks", default="", help="TOML pool to select target deck from")
    ap.add_argument("--deck-idx", type=int, default=0, help="Deck index inside --decks")
    ap.add_argument("--opp-decks", default="../decks/meta.toml", help="Opponent evaluation pool TOML")
    ap.add_argument(
        "--candidate-pools",
        default="../decks/meta.toml,../decks/live_meta.toml",
        help="Comma-separated TOML pools supplying candidate cards (ignored if --all-legal)",
    )
    ap.add_argument("--all-legal", action="store_true", help="Consider all legal action cards for the team")
    ap.add_argument("--include-singletons", action="store_true", help="Also evaluate 1-copy swaps")
    ap.add_argument("--max-swaps", type=int, default=0, help="0 = evaluate all legal swaps")
    ap.add_argument("--games", type=int, default=128, help="Paired CRN games per deck vs --opp-decks")
    ap.add_argument("--h2h-games", type=int, default=128, help="Direct paired H2H games (0 disables)")
    ap.add_argument("--min-delta-pp", type=float, default=3.0, help="Day-0 Stage-A promotion gate (pp)")
    ap.add_argument("--h2h-min-ci-low", type=float, default=0.50, help="Direct H2H lower CI gate")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from retaim_train import _retaim_native as native
    from retaim_train.cuda_arena import load_eval_net

    base_code = _resolve_target_code(args)
    chars_raw, _ = native.decode_share_code_full(base_code)
    chars = (int(chars_raw[0]), int(chars_raw[1]), int(chars_raw[2]))
    pool_paths = [Path(p.strip()) for p in args.candidate_pools.split(",") if p.strip()]
    cand_pool = build_candidate_cards(chars, candidate_pools=pool_paths, all_legal=args.all_legal)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    net, arch = load_eval_net(Path(args.ckpt), device)
    print(f"[DeckForge] Loaded {args.ckpt} (arch={arch}) on {device} | candidates={len(cand_pool)}")
    max_swaps = args.max_swaps if args.max_swaps > 0 else None
    res = refine_deck(
        net,
        device,
        base_code,
        Path(args.opp_decks),
        cand_pool,
        games=args.games,
        h2h_games=args.h2h_games,
        seed=args.seed,
        include_singletons=args.include_singletons,
        max_swaps=max_swaps,
        top_k=args.top_k,
        min_delta_pp=args.min_delta_pp,
        h2h_min_ci_low=args.h2h_min_ci_low,
    )
    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
