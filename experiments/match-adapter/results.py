# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute historical paired scores without a GPU, game logs or checkpoints."""
from collections import Counter
import numpy as np

# Two digits per fixture: A in seat 0, then A in seat 1. Score from A's perspective.
BASE = (
    '0111111011001000000011011111111111001101110011111100011011001110'
    '1110001101000011000011100101111011000110001111101111111011111100'
)
# Only changed outcomes, indexed by (fixture, seat of A, adapted deck).
# Values are from the adapted deck's perspective. Duplicating baselines would
# incorrectly treat the two one-sided comparisons as independent trials.
EXIT = {(1, 0, 'a'): 0, (6, 0, 'b'): 1, (35, 0, 'b'): 1}
MC = {
    (13, 1, 'b'): 1, (16, 1, 'b'): 1, (28, 0, 'b'): .5, (31, 0, 'a'): 0,
    (47, 0, 'b'): 1, (50, 0, 'b'): 0, (59, 1, 'a'): 1, (60, 0, 'b'): 1,
}


def scores(first=0):
    strata = [[], []]
    counts = Counter()
    for i in range(first, 64):
        block = np.zeros(3)
        for seat_a in (0, 1):
            a = int(BASE[2*i + seat_a])
            for arm, base in [('a', a), ('b', 1-a)]:
                key = (i, seat_a, arm)
                row = [base, EXIT.get(key, base), MC.get(key, base)]
                group = 'cold/cold' if i % 2 else ('meta/cold' if arm == 'a' else 'cold/meta')
                for name, points in zip(('base', 'exit', 'mc'), row):
                    counts[group, name] += points
                if group != 'meta/cold':
                    block += row
        strata[i % 2].append(block)
    rng = np.random.default_rng(123)
    draws = np.zeros((50000, 3))
    for blocks in strata:
        draws += np.asarray(blocks)[rng.integers(len(blocks), size=(len(draws), len(blocks)))].sum(1)
    n = 2*len(strata[0]) + 4*len(strata[1])
    print('First fixture:', first, 'group points:', counts)
    print('Cold points [base, ExIt, MC]:', np.sum(strata, axis=(0, 1)), 'out of', n)
    print('MC minus [base, ExIt], paired 95% intervals in percentage points:')
    print(np.percentile(100*(draws[:, 2:] - draws[:, :2])/n, [2.5, 97.5], axis=0).T)


if __name__ == '__main__':
    scores()
    scores(4)
