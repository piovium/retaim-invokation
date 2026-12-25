# SPDX-License-Identifier: AGPL-3.0-or-later
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from adapter import Adapter, action_keys
from fixtures import summarize


def example(outcome):
    mask = np.zeros(122, dtype=np.float32)
    mask[[3, 4]] = 1
    out = np.ones(187 + 384, dtype=np.float32)
    out[:122] = -1e9
    out[3:5] = np.log([.51, .49])
    out[122] = 0
    return out, np.arange(96), mask, [3, 4], torch.tensor(outcome, dtype=torch.float32)


class TestAdapter(unittest.TestCase):
    def test_card_slot_permutation(self):
        tokens = list(range(96))
        before = action_keys(tokens)
        tokens[6], tokens[9] = tokens[9], tokens[6]
        after = action_keys(tokens)
        self.assertEqual(before[7:12], after[22:27])
        self.assertEqual(before[57], after[60])
        self.assertNotEqual(before[7], before[57])

    def test_holdout_rejects_reversed_preferences_and_keeps_value(self):
        adapter = Adapter()
        rows = [example([-1, 1]) for _ in range(8)]
        # The held-out outcomes contradict the training preference. No gradient
        # may come from these two worlds. Greedy value prediction can improve.
        rows[0] = rows[4] = example([0, -1])
        rows[0][0][122] = .5
        with patch.object(adapter, 'validate', wraps=adapter.validate) as check:
            adapter.update(rows, time.monotonic() + 30)
        self.assertEqual(check.call_count, 2)
        self.assertEqual(len(adapter.buffer), 6)
        self.assertEqual(adapter.log['rejected'], 1)
        self.assertEqual(adapter.log['value_accepted'], 1)
        self.assertFalse(adapter.head.weight.any())
        self.assertTrue(adapter.value.weight.any())

    def test_paired_scoring(self):
        def arm(score):
            return dict(score=score, seconds=[], metrics={})

        rows = [dict(id=0, group='meta-cold', seat_a=i, base=1, a=arm(1), b=arm(.5)) for i in (0, 1)]
        rows += [dict(id=1, group='cold-cold', seat_a=i, base=0, a=arm(1), b=arm(1)) for i in (0, 1)]
        result = summarize(rows)
        cold = result['scores']['all_cold']
        self.assertEqual((cold['n'], cold['base'], cold['adapted']), (6, 2, 5))
        self.assertEqual(result['cold_delta_ci95'], [.5, .5])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
