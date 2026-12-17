# Copyright (C) 2026 Piovium Labs
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Live AI Bot client connecting a trained PyTorch `RetaimNet` directly to
`piovium/genius-invokation/packages/server` over HTTP + SSE + Base64 Protobuf.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests
import torch

import retaim_py
from retaim_ai.model import RetaimNet, select_device

DEFAULT_DECK = {
    "characters": [1301, 1202, 1303],  # Diluc, Xingqiu, Bennett
    "cards": [
        332001, 332001, 332002, 332002, 332004, 332004, 332006, 332006,
        332008, 332008, 332009, 332009, 322001, 322001, 322002, 322002,
        322008, 322008, 321001, 321001, 321004, 321004, 333001, 333001,
        333002, 333002, 333003, 333003, 333006, 333006,
    ],
}


def load_model(ckpt_path: str | None, device: torch.device) -> RetaimNet | None:
    if not ckpt_path:
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    net = RetaimNet(
        global_dim=retaim_py.GLOBAL_FEAT_DIM,
        num_tokens=retaim_py.NUM_ENTITY_TOKENS,
        token_feat_dim=retaim_py.TOKEN_FEAT_DIM,
        privileged_dim=retaim_py.PRIVILEGED_DIM,
        action_dim=retaim_py.ACTION_SPACE_SIZE,
        d_model=int(cfg.get("d_model", 128)),
        n_heads=int(cfg.get("n_heads", 4)),
        n_layers=int(cfg.get("n_layers", 3)),
    ).to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()
    return net


def normalize_api_base(server_url: str) -> str:
    base = server_url.rstrip("/")
    return base if base.endswith("/api") else f"{base}/api"


def run_bot(server_url: str, room_id: int | None, name: str, ckpt_path: str | None) -> int | None:
    base = normalize_api_base(server_url)
    device = select_device("auto")
    net = load_model(ckpt_path, device)
    session = requests.Session()

    if room_id is None:
        r = session.post(f"{base}/rooms", json={"name": name, "deck": DEFAULT_DECK})
        r.raise_for_status()
        data = r.json()
        room_id = data["room"]["id"]
        print(f"[RetaimBot] Created room {room_id} on {base} — join from Web UI to play!", flush=True)
    else:
        r = session.post(f"{base}/rooms/{room_id}/players", json={"name": name, "deck": DEFAULT_DECK})
        r.raise_for_status()
        data = r.json()
        print(f"[RetaimBot] Joined room {room_id} on {base}", flush=True)

    token = data["accessToken"]
    player_id = data["playerId"]
    headers = {"Authorization": f"Bearer {token}"}

    my_who = 0
    latest_notif_b64 = ""
    rpc_count = 0

    with session.get(
        f"{base}/rooms/{room_id}/players/{player_id}/notification",
        headers=headers,
        stream=True,
    ) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data:"):
                continue
            payload = json.loads(raw_line[5:].strip())
            ev_type = payload.get("type")
            if ev_type == "initialized":
                my_who = int(payload["who"])
                print(f"[RetaimBot] Match initialized! Playing as seat {my_who}", flush=True)
            elif ev_type == "notification":
                latest_notif_b64 = payload["data"]
            elif ev_type == "rpc" and payload.get("data"):
                rpc_id = payload["data"]["id"]
                req_b64 = payload["data"]["request"]
                rpc_count += 1

                chosen_rl_idx = 999
                if net is not None and latest_notif_b64:
                    actor_obs, token_ids, mask = retaim_py.encode_server_state(
                        latest_notif_b64, req_b64, my_who
                    )
                    if mask.any():
                        with torch.no_grad():
                            logits, _ = net.forward_actor(
                                torch.from_numpy(actor_obs).unsqueeze(0).to(device),
                                torch.from_numpy(token_ids).long().unsqueeze(0).to(device),
                                torch.from_numpy(mask).unsqueeze(0).to(device),
                            )
                            chosen_rl_idx = int(logits.argmax(dim=-1).item())

                resp_b64 = retaim_py.build_server_response(
                    latest_notif_b64, req_b64, my_who, chosen_rl_idx
                )
                post = session.post(
                    f"{base}/rooms/{room_id}/players/{player_id}/actionResponse",
                    headers=headers,
                    json={"id": rpc_id, "response": resp_b64},
                )
                post.raise_for_status()
            elif ev_type == "error":
                print(f"[RetaimBot] Server error: {payload.get('message')}", flush=True)
                break
    print(f"[RetaimBot] Stream closed after {rpc_count} RPC decisions.", flush=True)
    return room_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Connect Retaim AI bot to genius-invokation server")
    parser.add_argument("--server", type=str, default="http://localhost:3000")
    parser.add_argument("--room", type=int, default=None, help="Room ID to join (omit to create room)")
    parser.add_argument("--name", type=str, default="RetaimAI")
    parser.add_argument("--checkpoint", type=str, default=None, help="Trained .pt checkpoint path")
    args = parser.parse_args()
    run_bot(args.server, args.room, args.name, args.checkpoint)


if __name__ == "__main__":
    main()
