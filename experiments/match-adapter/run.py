# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline V7 terminal MC handoff harness. Run one matchup at a time."""
import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from adapter import Adapter
from fixtures import fixtures, summarize

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / 'runs'
V7 = RUNS / 'adapter-v7'
REV = 'ec436c70e822c9275802e5aa34f35afa55e6865c'


def extension(name):
    path = RUNS / 'adapter-lib' / (name.rsplit('.', 1)[-1] + '.so')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected V7 artifact: {path.name}')
    return path


class Frozen:
    def __init__(self, weights, device):
        from retaim_train.model_v7 import RetaimNetV7, RetaimNetV7Config, load_and_verify_safetensors_v7

        cfg = RetaimNetV7Config.v7_locked(attn_backend='math')
        self.model = RetaimNetV7(cfg).eval().requires_grad_(False)
        path = checked(weights / 'pt_bw_d384_l6_v7_final.ema.safetensors',
                       '7a73ad00af0302d47f8a1e3ae8ee15281b8a9b40591d87ebf9176adda147b028')
        self.model.load_state_dict(load_and_verify_safetensors_v7(path, cfg))
        self.device = device
        self.model.to(device)
        self.graphs = {}
        if device == 'cuda':
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.inference_mode():
                for n in (1, 4, 8, 16, 32, 64):
                    xs = [torch.ones((n, w), device=device, dtype=d) for w, d in zip(
                        (2436, 96, 24, 122), (torch.float32, torch.int32, torch.int32, torch.float32))]
                    for _ in range(3):
                        self.forward(*xs)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        out = self.forward(*xs)
                    self.graphs[n] = graph, xs, out
            torch.cuda.current_stream().wait_stream(stream)
        data = load_file(checked(weights / 'golden_v7_final.safetensors',
                                 '5b8b7f22ac05b3adaa89841f76f1e3c83eba61e4f99acabe363fbfe61e64ca4a'))
        out = self(*(data[k].numpy() for k in ('actor_obs', 'token_ids', 'char_equip_ids', 'action_mask')))
        expected = torch.cat([data['log_probs'], data['value'][:, None], data['belief']], 1).numpy()
        error = np.max(np.abs(out[:, :187] - expected))
        if not error < 1e-4:
            raise ValueError(f'Golden mismatch: {error}')
        print('V7 golden max error:', error, flush=True)

    def forward(self, obs, tokens, equip, mask):
        model = self.model
        ctx, core, ptr, bank, pair, *_ = model.encode_backbone(obs, tokens, equip, True)
        h = model._apply_actor_h3(ctx)
        lp = model.policy_from_backbone(h, core, ptr, bank, mask, pair_z=pair)
        value = torch.sigmoid(model._pwin_logit(h)) * 2 - 1
        return torch.cat((lp, value[:, None], model._belief(h), h), 1)

    @torch.inference_mode()
    def __call__(self, *data):
        xs = [torch.from_numpy(x).reshape(-1, w) for x, w in zip(data, (2436, 96, 24, 122), strict=True)]
        if self.device == 'cpu':
            return self.forward(*xs).numpy()
        chunks = []
        for i in range(0, len(xs[0]), 64):
            n = min(64, len(xs[0]) - i)
            graph, buffers, result = self.graphs[next(k for k in self.graphs if k >= n)]
            for x, buf in zip(xs, buffers):
                buf[:n].copy_(x[i:i+n])
            graph.replay()
            chunks.append(result[:n].cpu().numpy())
        return np.concatenate(chunks)


def play(bridge, model, job, seat_a, arm, args):
    decks = job['decks'][::1 if seat_a == 0 else -1]
    seats = [bridge.Seat(i, d['characters'], d['cards']) for i, d in enumerate(decks)]
    side = seat_a ^ int(arm == 'b')
    adapter = None if arm == 'base' else Adapter()
    rng = random.Random(73427 + job['id'] * 2 + side + 10000 * (side != seat_a))
    seconds = []
    windows = 0

    def choose(o, t, e, m):
        out = model(o, t, e, m)[0]
        if adapt:
            return adapter.choose(out, t, m)
        return int(np.where(m, out[:122], -np.inf).argmax())

    with subprocess.Popen(['node', HERE / 'referee.mjs'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        try:
            print(json.dumps(dict(seed=job['seed'], decks=decks)), file=proc.stdin, flush=True)
            for line in proc.stdout:
                event = json.loads(line)
                if 'winner' in event:
                    if proc.wait(timeout=10):
                        raise RuntimeError('referee failed')
                    score = .5 if event['winner'] is None else int(event['winner'] == side)
                    return dict(score=score, seconds=seconds, windows=windows,
                                metrics=adapter.log if adapter else {})
                i = event['who']
                if 'notify' in event:
                    seats[i].notify(base64.b64decode(event['notify']))
                    continue
                action = event['task'] == 'action'
                if adapter and i != side and action:
                    # Only a timing signal. Never pass the request, real response,
                    # seed, opponent seat or opposing deck to the learner.
                    if windows % args.stride == 0:
                        seconds.append(adapter.think(seats[side], model, rng, args.worlds, args.seconds))
                    windows += 1
                adapt = adapter and i == side and action
                response = seats[i].respond(base64.b64decode(event['request']), choose)
                print(base64.b64encode(bytes(response)).decode(), file=proc.stdin, flush=True)
        finally:
            if proc.poll() is None:
                proc.kill()
    raise RuntimeError('missing outcome')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--pairs', type=int, default=2)
    p.add_argument('--worlds', type=int, default=24)
    p.add_argument('--stride', type=int, default=5)
    p.add_argument('--seconds', type=float, default=15.)
    args = p.parse_args()
    if not (1 <= args.pairs <= 64 and 6 <= args.worlds <= 128 and args.stride > 0 and 0 < args.seconds <= 22):
        p.error('invalid pair count, world count, stride or budget')
    if subprocess.check_output(['git', '-C', V7, 'rev-parse', 'HEAD'], text=True).strip() != REV:
        raise RuntimeError('V7 revision mismatch')
    sys.path.insert(0, str(V7 / 'train'))
    native = extension('retaim_train._retaim_native')
    bridge = extension('_match_adapter')
    torch.set_num_threads(1)
    model = Frozen(args.weights, args.device)
    jobs = list(fixtures(V7, native.decode_share_code_full))[:args.pairs]
    args.output.mkdir(parents=True, exist_ok=False)
    config = {k: v for k, v in vars(args).items() if k not in ('weights', 'output')}
    (args.output / 'plan.json').write_text(json.dumps(dict(rev=REV, jobs=jobs, config=config), indent=2))
    rows = []
    with (args.output / 'results.jsonl').open('x') as f:
        for job in jobs:
            for seat_a in (0, 1):
                base, a, b = [play(bridge, model, job, seat_a, arm, args) for arm in ('base', 'a', 'b')]
                row = dict(id=job['id'], group=job['group'], seat_a=seat_a, base=base['score'], a=a, b=b)
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(job['id'], seat_a, base['score'], a['score'], b['score'], flush=True)
    report = summarize(rows)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == '__main__':
    main()
