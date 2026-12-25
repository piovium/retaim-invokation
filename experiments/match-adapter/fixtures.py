# SPDX-License-Identifier: AGPL-3.0-or-later
"""Select by training-pool mass, never by wins. Bootstrap entire matchups."""
from collections import Counter, defaultdict
import random
import tomllib

import numpy as np


def fixtures(root, decode):
    def pool(name):
        records = tomllib.loads((root / 'decks' / f'{name}.toml').read_text())['deck']
        return [(r, decode(r['share_code'])) for r in records]

    def team(deck):
        return tuple(sorted(deck[0]))

    general = pool('universal_v6')
    excluded = {team(d) for name in ('meta', 'live_meta', 'v6_curriculum') for _, d in pool(name)}
    mass = Counter()
    by_code = {}
    for i, (row, deck) in enumerate(general):
        mass[team(deck)] += max(.01, row['weight'])
        by_code[row['share_code']] = i
    eligible = defaultdict(list)
    for i, (row, deck) in enumerate(general):
        key = team(deck)
        if key not in excluded and mass[key] <= .65 and row['weight'] <= .15:
            eligible[key].append(i)
    rng = random.Random(73826)
    cold = [rng.choice(eligible[k]) for k in rng.sample(sorted(eligible), 96)]
    meta = [by_code[row['share_code']] for row, _ in pool('meta')]
    meta += rng.sample(meta, 32 - len(meta))
    rng.shuffle(meta)
    for i in range(64):
        k = i // 2
        ids = [meta[k], cold[k]] if i % 2 == 0 else cold[32 + 2*k:34 + 2*k]
        decks = [dict(characters=general[j][1][0], cards=general[j][1][1]) for j in ids]
        yield dict(id=i, group='meta-cold' if i % 2 == 0 else 'cold-cold',
                   seed=rng.randrange(1, 2**31 - 1), indices=ids, decks=decks)


def summarize(rows):
    groups = defaultdict(list)
    blocks = defaultdict(list)
    seen = set()
    active = []
    metrics = Counter()
    for r in rows:
        key = (r['id'], r['seat_a'])
        if key in seen:
            raise ValueError('duplicate result')
        seen.add(key)
        for i, arm in enumerate(('a', 'b')):
            base = r['base'] if i == 0 else 1 - r['base']
            score = r[arm]['score']
            metrics.update(r[arm]['metrics'])
            active.extend(r[arm]['seconds'])
            label = ('meta_vs_cold', 'cold_vs_meta')[i] if r['group'] == 'meta-cold' else 'cold_vs_cold'
            groups[label].append((base, score))
            if label != 'meta_vs_cold':
                groups['all_cold'].append((base, score))
                blocks[r['group'], r['id']].append(score - base)
    if not seen or any((i, seat ^ 1) not in seen for i, seat in seen):
        raise ValueError('need both seats for each matchup')
    rng = np.random.default_rng(123)
    totals = np.zeros(50000)
    for group in ('meta-cold', 'cold-cold'):
        values = [sum(v) for (k, _), v in sorted(blocks.items()) if k == group]
        if values:
            totals += rng.choice(values, (len(totals), len(values))).sum(1)
    scores = {}
    for name, pairs in groups.items():
        scores[name] = dict(n=len(pairs), base=sum(b for b, _ in pairs), adapted=sum(a for _, a in pairs),
                            changes=Counter(f'{b:g}->{a:g}' for b, a in pairs))
    return dict(scores=scores, metrics=metrics, active_windows=len(active),
                max_seconds=max(active, default=0), p95_seconds=float(np.percentile(active, 95)) if active else None,
                cold_delta_ci95=np.percentile(totals / len(groups['all_cold']), [2.5, 97.5]).tolist())
