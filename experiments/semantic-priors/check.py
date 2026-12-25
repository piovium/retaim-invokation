# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline registry audit and optional V9 training/export smoke test."""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch.nn.utils import parametrize

from priors import IdentityPrior, attach, features, materialize, validate
from reviewed import FAMILY, FIXED_DICE, CONDITIONS, HISTORY, RANDOM_IMPACT, semantic


def audit(facts):
    owners = validate(facts)
    chars = [d for d in owners.values() if d['kind'] == 'Character']
    types = Counter(semantic(d['id'], v['name']) for d in owners.values() for v in d['variables'])
    policies = {}
    for mode in ('off', 'integer', 'family', 'global'):
        prior = IdentityPrior(facts, 32, passive=mode)
        policies[mode] = prior.passive_groups
    assert policies == {'off': 138, 'integer': 82, 'family': 70, 'global': 1}, policies
    assert len(chars) == 157 and sum(types.values()) == 2141
    tag_only = IdentityPrior(facts, 32, channels={'tag'}, passive='off', tie_forms=False, pool_skills=False)
    assert len(tag_only.names) == 52 and torch.equal(tag_only.aliases, torch.arange(facts['vocab_size']))
    assert sum(name.startswith('tag:') for name in prior.names) == 52
    assert len(FIXED_DICE) == 43
    # Invariance to duplicated responders, ordering and invisible ordinal choices.
    clone = copy.deepcopy(facts)
    furina = next(d for d in clone['definitions'] if d['id'] == 1211)
    furina['skills'].append(next(s for s in furina['skills'] if not s['initiative']))
    furina['skills'].reverse()
    weight = torch.randn(facts['vocab_size'], 32, requires_grad=True)
    control = IdentityPrior(facts, 32, tie_forms=False, passive='off', pool_skills=False, use_features=False)
    assert torch.equal(control(weight), weight)
    alternate = IdentityPrior(clone, 32)
    alternate.load_state_dict(prior.state_dict())
    table = prior(weight)
    torch.testing.assert_close(table, alternate(weight), atol=0, rtol=0)
    assert torch.equal(table[0], weight[0])
    assert table[prior.passive_rows].unique(dim=0).size(0) == 1
    history = {(i, k) for k, ids in HISTORY.items() for i in ids}
    assert len(history) == 189 and history <= {(d['id'], v['name']) for d in owners.values() for v in d['variables']}
    impact = [i for ids in RANDOM_IMPACT.values() for i in ids]
    assert len(impact) == len(set(impact)) == 227 and set(impact) <= owners.keys()
    assert semantic(122043, 'barrierUsage') == 'boolean'
    assert semantic(311309, 'barrierUsage') == 'render_only'
    assert not any('render_only' in name or 'render_hint_icon' in name for name in prior.names)
    assert 'when:IncreaseSkillDamage:SamePlayer:reaction' in features(owners[311104])
    assert 'when:IncreaseSkillDamage:SameArea:reaction' not in features(owners[311104])
    # Check distinguishing information before adding any random weights or
    # relying on STATIC_SEM_V3. No passive implementation ID in the signature.
    signatures = set()
    for d in chars:
        family = FAMILY.get(d['id'], d['id'])
        active = frozenset((s['id'], s['initiative']['called']) for s in d['skills'] if s['initiative'])
        signatures.add((family, d['tags'], active))
        assert prior.aliases[d['row']] == owners[family]['row']
    assert len(signatures) == len(chars)
    assert table[[d['row'] for d in chars]].unique(dim=0).size(0) == len(chars)
    base, form = [owners[i]['row'] for i in (1211, 1212)]
    table[[base, form]].sum().backward()
    assert torch.all(weight.grad[base] == 2) and torch.all(weight.grad[form] == 0)
    assert weight.grad[prior.passive_rows].abs().sum(1).count_nonzero() == 1
    print('Character rows / family bases / distinct signatures:', len(chars),
          len({int(prior.aliases[d['row']]) for d in chars}), len(signatures))
    print('Passive groups:', policies, 'reviewed condition routes:', len(CONDITIONS))
    print('Variables:', dict(types))
    print('Features:', dict(Counter(x.split(':')[0] for x in prior.names)))
    print('Extra parameters:', sum(p.numel() for p in prior.parameters()))


def smoke(facts):
    from retaim_train.model_v9 import RetaimNetV9, RetaimNetV9Config, export_safetensors_v9

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'train/tests'))
    from test_model_v9 import _sample_real_v9_batch

    cfg = RetaimNetV9Config.v9_base(d_model=64, n_heads=4, n_layers=2,
                                    use_gts_ir_net=False, attn_backend='math')
    batch = _sample_real_v9_batch(8)
    model = RetaimNetV9(cfg)
    original_semantics = model.gts_sem.weight.detach().clone()
    prior = attach(model, facts)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def forward(net):
        with parametrize.cached():
            return net.forward_search_with_belief(
                batch['actor_obs'], batch['token_ids'], batch['char_equip_ids'],
                batch['action_mask_f32'], my_deck_ids=batch['my_deck_ids'])

    lp, value, belief = forward(model)
    loss = -lp.max(1).values.mean() + value.square().mean() + belief.square().mean()
    loss.backward()
    for p in prior.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    optimizer.step()
    assert torch.equal(model.gts_sem.weight, original_semantics)
    with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
        expected = forward(model.eval())
        # Rebuild rather than deepcopying a dynamically parametrized module.
        export = RetaimNetV9(cfg)
        assert attach(export, facts).signature == prior.signature
        export.load_state_dict(model.state_dict(), strict=True)
        materialize(export.eval())
        path = Path(tmp) / 'serving.safetensors'
        meta = export_safetensors_v9(export, path, cfg, bake_serving=True)
        assert meta['id_emb_baked'] == 'true'
        restored = RetaimNetV9(cfg).eval()
        restored.load_from_safetensors_v9(path)
        actual = forward(restored)
        for x, y in zip(expected, actual, strict=True):
            torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
        print('V9 CPU max abs diff (policy, value, belief):',
              [float((x - y).abs().max()) for x, y in zip(expected, actual, strict=True)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v9', action='store_true', help='Requires the current retaim-py extension')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(73)
    registry = json.load(sys.stdin)
    audit(registry)
    if args.v9:
        smoke(registry)
