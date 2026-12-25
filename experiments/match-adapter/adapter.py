# SPDX-License-Identifier: AGPL-3.0-or-later
"""Match-local policy and value residuals. Only the frozen model runs on GPU."""
from collections import Counter, deque
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def action_keys(tokens):
    """V7 core tokens: characters 0:3, hands 6:16, skills 16:21.

    Share corrections by card token across changing hand positions. The original
    logits and mask remain instance-specific. Target indices are still positional.
    """
    hand = tokens[6:16]
    return (
        [('switch', x) for x in tokens[:3]]
        + [('skill', x) for x in tokens[16:20]]
        + [('play', x, t) for x in hand for t in range(5)]
        + [('tune', x) for x in hand]
        + [('end',)] + [None] * 53 + [('technique', tokens[20])]
    )


def rollout(batch, predict, rng, log):
    """Stop each world at our next nontrivial Action, then fork paired trials."""
    def greedy(data):
        mask = data[3].reshape(-1, 122).astype(bool)
        return np.where(mask, predict(*data)[:, :122], -np.inf).argmax(1).tolist()

    for depth in range(9):
        live, roots, _, *data = batch.observe(True)
        if not live or depth == 8:
            break
        batch.step(live, greedy(data))
    if not roots:
        return []
    live, _, _, *data = batch.observe(False)
    rows = {idx: j for j, idx in enumerate(live)}
    out = predict(*data)
    tokens = data[1].reshape(-1, 96)
    masks = data[3].reshape(-1, 122)
    cases, indices, actions = [], [], []
    for idx in roots:
        j = rows[idx]
        legal = np.flatnonzero(masks[j])
        ranked = legal[np.argsort(-out[j, legal], kind='stable')]
        chosen = ranked[:2].tolist()
        if len(ranked) > 2:
            chosen.append(int(rng.choice(ranked[2:])))
            log.update(explored=1, low_prior=int(out[j, chosen[-1]] < np.log(.01)))
        cases.append((j, chosen, len(actions)))
        actions.extend(chosen)
        indices.extend([idx] * len(chosen))

    games = batch.fork(indices, actions)
    log.update(trajectories=len(actions))
    for depth in range(321):
        live, _, finished, *obs = games.observe(False)
        if not live or depth == 320:
            break
        games.step(live, greedy(obs))
        log.update(sim_steps=len(live))
    scores = dict(finished)
    log.update(terminal=len(scores), truncated=len(live))
    result = []
    for j, chosen, start in cases:
        slots = range(start, start + len(chosen))
        if not all(k in scores for k in slots):
            continue  # Never treat a truncated trajectory as a loss or draw.
        z = torch.tensor([scores[k] for k in slots], dtype=torch.float32)
        log.update(contrasts=int(z.max() != z.min()), explore_wins=int(len(z) == 3 and z[2] > z[0]))
        result.append((out[j], tokens[j], masks[j], chosen, z))
    return result


class Adapter:
    def __init__(self):
        self.ids = {None: 0}
        self.head = nn.Linear(384, 512, bias=False)
        self.value = nn.Linear(384, 1, bias=False)
        self.params = [self.head.weight, self.value.weight]
        for param in self.params:
            nn.init.zeros_(param)
        # No momentum: parameter rollback is also optimizer rollback.
        self.opt = torch.optim.SGD([
            {'params': self.head.parameters(), 'lr': .35},
            {'params': self.value.parameters(), 'lr': .05},
        ])
        self.buffer = deque(maxlen=256)
        self.log = Counter()

    def features(self, output, tokens, mask):
        x = torch.from_numpy(output.copy())
        h = F.normalize(x[187:], dim=0)
        legal = torch.from_numpy(mask.copy()).bool()
        if not legal.any() or legal[68:121].any():
            raise ValueError('expected an ordinary Action RPC')
        ids = torch.tensor([self.ids.setdefault(k, len(self.ids)) if valid else 0
                            for k, valid in zip(action_keys(tokens.tolist()), mask, strict=True)])
        if len(self.ids) > self.head.out_features:
            raise ValueError('action-key capacity exceeded')
        return h, x[:122], ids, legal

    def policy(self, h, base, ids, legal):
        delta = self.head(h).gather(1, ids).clamp(-1.5, 1.5)
        return (base + delta).masked_fill(~legal, -1e9).log_softmax(1)

    @torch.no_grad()
    def choose(self, output, tokens, mask):
        sample = self.features(output, tokens, mask)
        lp = self.policy(*(v[None] for v in sample))[0]
        base = sample[1]
        self.log.update(actions=1, changed=int(lp.argmax() != base.argmax()),
                        kl=float((base.exp() * (base - lp)).sum()))
        return int(lp.argmax())

    def pack(self, rows):
        for output, tokens, mask, actions, z in rows:
            h, base, ids, legal = self.features(output, tokens, mask)
            selected = torch.zeros_like(legal)
            selected[actions] = True
            returns = torch.zeros_like(base)
            returns[actions] = z
            # Predict the result of greedy V7, not the best hindsight result.
            yield h, base, ids, legal, torch.tensor(output[122]), selected, returns, z[0]

    def losses(self, data):
        h, base, ids, legal, v0, selected, z, greedy = data
        v = (v0 + self.value(h).squeeze(-1).clamp(-.4, .4)).clamp(-1, 1)
        lp = self.policy(h, base, ids, legal)
        kl = (base.exp() * (base - lp)).sum(1).mean()
        # Both successful and failed deviations count. Ties give no preference.
        gain = (z - greedy[:, None]) * selected
        credit = gain.abs() * (1 + .5 * (z - v.detach()[:, None]).abs())
        margin = lp - lp.gather(1, base.argmax(1, keepdim=True))
        policy = (credit * F.softplus(-gain.sign() * margin)).sum() / credit.sum().clamp_min(1.)
        return policy, (v - greedy).square().mean(), kl, lp

    @torch.no_grad()
    def validate(self, data):
        _, _, _, _, _, selected, z, greedy = data
        _, value, kl, lp = self.losses(data)
        # Conditional score over tested candidates, not a full-policy win rate.
        p = lp.masked_fill(~selected, -torch.inf).softmax(1)
        score = ((p * z).sum(1) - greedy).mean()
        return float(score), float(value), float(kl)

    def update(self, rows, deadline):
        if len(rows) < 6:
            self.log.update(insufficient=1)
            return
        test, train = rows[::4], [r for i, r in enumerate(rows) if i % 4]
        self.buffer.extend(self.pack(train))

        def stack(records):
            return tuple(torch.stack(x) for x in zip(*records))

        data, held = stack(self.buffer), stack(self.pack(test))
        self.log.update(labels=len(train), heldout=len(test))
        before = self.validate(held)
        snapshot = [p.detach().clone() for p in self.params]
        for _ in range(12):
            if time.monotonic() >= deadline:
                break
            policy, value, kl, _ = self.losses(data)
            loss = policy + .5 * value + .8 * kl
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
            self.opt.step()
            self.log.update(updates=1, samples=len(self.buffer))
        score, mse, kl = self.validate(held)
        on_time = time.monotonic() < deadline
        with torch.no_grad():
            if on_time and score > before[0] + 1e-5 and kl < .04:
                self.log.update(accepted=1)
            else:
                self.params[0].copy_(snapshot[0])
                self.log.update(rejected=1)
            if on_time and mse < before[1]:
                self.log.update(value_accepted=1)
            else:
                self.params[1].copy_(snapshot[1])
                self.log.update(value_rejected=1)

    def think(self, seat, infer, rng, count, seconds):
        start = time.monotonic()
        deadline = start + min(seconds, 22)

        def predict(*data):
            if time.monotonic() >= deadline:
                raise BudgetExpired
            out = infer(*data)
            if time.monotonic() >= deadline:
                raise BudgetExpired
            return out

        batch = seat.worlds(rng.randrange(1, 2**31 - 1), count)
        if batch is None:
            self.log.update(no_state=1)
        else:
            self.log.update(worlds=count)
            try:
                self.update(rollout(batch, predict, rng, self.log), deadline)
            except BudgetExpired:
                self.log.update(expired=1)
        elapsed = time.monotonic() - start
        if elapsed >= 25:
            raise TimeoutError('opponent window exceeded')
        return elapsed


class BudgetExpired(Exception):
    pass
