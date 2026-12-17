# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Arena evaluator comparing a trained checkpoint against Random and Rust Alpha-Beta Search."""

from __future__ import annotations

import argparse

from retaim_ai.model import select_device
from retaim_ai.server_bot import load_model
from retaim_ai.train_ppo import evaluate_vs_opponent


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Retaim AI checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--games", type=int, default=64)
    args = parser.parse_args()

    device = select_device("auto")
    net = load_model(args.checkpoint, device)
    assert net is not None

    wr_rnd, len_rnd = evaluate_vs_opponent(net, device, opponent="random", num_games=args.games)
    wr_d1, len_d1 = evaluate_vs_opponent(net, device, opponent="search", num_games=args.games, search_depth=1)
    wr_d2, len_d2 = evaluate_vs_opponent(net, device, opponent="search", num_games=min(args.games, 32), search_depth=2)

    print(f"[Arena] Checkpoint: {args.checkpoint} (device={device})")
    print(f"  vs Random      ({args.games} games): {wr_rnd*100:5.1f}% win | avg {len_rnd:.1f} steps")
    print(f"  vs Search(d=1) ({args.games} games): {wr_d1*100:5.1f}% win | avg {len_d1:.1f} steps")
    print(f"  vs Search(d=2) ({min(args.games, 32)} games): {wr_d2*100:5.1f}% win | avg {len_d2:.1f} steps")


if __name__ == "__main__":
    main()
