# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional train-time parametrization of V9 ID rows. No change to the rules LUT."""
from collections import defaultdict
import hashlib
import json

import torch
from torch import nn
from torch.nn.utils import parametrize

from reviewed import CONDITIONS, FAMILY, FIXED_DICE, SOURCE, TAGS, semantic


def validate(facts):
    if facts['source'] != SOURCE:
        raise ValueError('Review variable types, tags, identities and conditions for the new rules first')
    owners = {d['id']: d for d in facts['definitions']}
    if len(owners) != len(facts['definitions']):
        raise ValueError('ambiguous definition ID')
    for form, base in FAMILY.items():
        if owners[form]['kind'] != 'Character' or owners[base]['kind'] != 'Character':
            raise ValueError('invalid character family')
    for key in CONDITIONS:
        i, event, *scope = key
        if not any(s['detail'] == event and s['event'] and (not scope or s['scope'] == scope[0])
                   for s in owners[i]['skills']):
            raise ValueError(f'stale condition {key}')
    for i in FIXED_DICE:
        if not any(s['event'] == 'ModifyRoll' for s in owners[i]['skills']):
            raise ValueError(f'stale fixed dice capability {i}')
    return owners


def features(d):
    """A set: splitting or duplicating a listener should not amplify a feature."""
    owner = d['id']
    tags = int(d['tags'], 16)
    if tags >> len(TAGS):
        raise ValueError('unreviewed tag')
    result = {f'tag:{tag}' for bit, tag in enumerate(TAGS) if tags & (1 << bit)}
    result.add('kind:' + d['kind'])
    for flag in ('special_energy', 'nightsoul', 'dispose_zero', 'dispose_defeat', 'deck_legal', 'obtainable'):
        if d.get(flag):
            result.add('flag:' + flag)
    for i in range(3):
        if d.get('lunar', 0) & (1 << i):
            result.add(f'lunar:{i}')
    if d.get('target_bank'):
        result.add(f"target:{d['target_bank']}")
    for i, value in enumerate(FIXED_DICE.get(owner, ())):
        result.add(f'fix:{i}:{value}')
    for var in d['variables']:
        meaning = semantic(owner, var['name'])
        if meaning in ('render_only', 'render_hint_icon'):
            continue
        result.add(f'variable:{meaning}')
        result.add(f"refresh:{meaning}:{var['refresh']}")
        if var['visible_slot']:
            result.add(f'display:{meaning}')
    for skill in d['skills']:
        init = skill['initiative']
        if init is not None:
            role = 'called' if init['called'] else 'active'
            prefix = f"{role}:{skill['kind']}"
            result.add(prefix)
            for flag in ('fast', 'charged', 'plunging'):
                if init[flag]:
                    result.add(f'{prefix}:{flag}')
            if not init['called']:
                # Native ExactCost order, including separate energy/legend/special lanes.
                for lane, count in enumerate(init['cost']):
                    if count:
                        result.add(f'{prefix}:cost:{lane}:{count}')
        elif skill['event']:
            detail, scope = skill['detail'], skill['scope']
            result.add('event:' + skill['event'])
            result.add(f'listener:{detail}:{scope}')
            for place in ('hand', 'pile'):
                if skill[place]:
                    result.add(f'{place}:{detail}')
            for key in ((owner, detail), (owner, detail, scope)):
                for condition in CONDITIONS.get(key, ()):
                    result.add(f'when:{detail}:{scope}:{condition}')
    return result


class IdentityPrior(nn.Module):
    """Compile all static corrections at once. Prototype for ablations, not a PPO preset."""

    def __init__(self, facts, width, *, tie_forms=True, passive='global',
                 pool_skills=True, use_features=True, channels=None):
        super().__init__()
        if passive not in ('global', 'family', 'integer', 'off'):
            raise ValueError(passive)
        owners = validate(facts)
        aliases = torch.arange(facts['vocab_size'])
        rows, bags, pools = [], [], []
        passive_groups = defaultdict(set)
        active_rows = set()
        for d in owners.values():
            rows.append(d['row'])
            bags.append(features(d) if use_features else set())
            pool = set()
            if d['kind'] == 'Character':
                family = FAMILY.get(d['id'], d['id'])
                if tie_forms:
                    aliases[d['row']] = owners[family]['row']
                for s in d['skills']:
                    if s['initiative'] is not None:
                        active_rows.add(s['row'])
                    else:
                        group = {'global': 0, 'family': family, 'integer': s['id'],
                                 'off': s['row']}[passive]
                        passive_groups[group].add(s['row'])
                    pool.add(s['row'])
            pools.append(pool)
        # A single global passive base, including for families not sharing any
        # active skills. Do not merge equipment, summons, extensions or skills
        # merely because their numeric ID looks like a character skill.
        assigned = set()
        for group in passive_groups.values():
            if group & (active_rows | assigned):
                raise ValueError('ambiguous passive owner or active/passive overlap')
            assigned.update(group)
            aliases[sorted(group)] = min(group)
        if any(s['row'] in assigned for d in owners.values() if d['kind'] != 'Character' for s in d['skills']):
            raise ValueError('passive row also owned by a non-character')
        self.passive_rows = sorted(assigned)
        self.passive_groups = len(passive_groups)
        if channels is not None:
            available = {s.partition(':')[0] for bag in bags for s in bag}
            if not channels or not set(channels) <= available:
                raise ValueError('empty or unknown feature channel selection')
            bags = [{s for s in bag if s.partition(':')[0] in channels} for bag in bags]
        self.names = sorted(set().union(*bags))
        columns = {name: i for i, name in enumerate(self.names)}
        indicators = torch.zeros(len(rows), len(columns))
        for i, bag in enumerate(bags):
            if bag:
                indicators[i, [columns[k] for k in bag]] = len(bag) ** -.5
        canon = aliases.tolist()
        # Deduplicate *after* tying. Ten passive hooks must not get ten votes.
        pooled = [sorted({canon[v] for v in pool}) for pool in pools]
        size = max(map(len, pooled))
        indices = torch.tensor([p + [0] * (size-len(p)) for p in pooled])
        self.register_buffer('aliases', aliases, persistent=False)
        self.register_buffer('rows', torch.tensor(rows), persistent=False)
        self.register_buffer('indicators', indicators, persistent=False)
        self.register_buffer('indices', indices, persistent=False)
        self.register_buffer('counts', indices.ne(0).sum(1, keepdim=True).clamp_min(1), persistent=False)
        self.project = nn.Linear(len(columns), width, bias=False) if use_features else None
        self.skill_mix = nn.Linear(width, width, bias=False) if pool_skills else None
        if self.project is not None:
            nn.init.normal_(self.project.weight, std=.01)
        if self.skill_mix is not None:
            nn.init.eye_(self.skill_mix.weight)
        self.signature = hashlib.sha256(json.dumps(
            [facts, self.names, canon, pooled, tie_forms, passive, pool_skills, use_features],
            sort_keys=True).encode()).hexdigest()

    def forward(self, weight):
        table = weight.index_select(0, self.aliases)
        if self.project is None and self.skill_mix is None:
            return table
        residual = weight.new_zeros((len(self.rows), weight.shape[1]))
        if self.project is not None:
            residual = residual + self.project(self.indicators).to(weight.dtype)
        if self.skill_mix is not None:
            skills = weight[self.indices].masked_fill(self.indices.eq(0).unsqueeze(-1), 0)
            residual = residual + self.skill_mix(skills.sum(1) / self.counts).to(weight.dtype)
        return table.index_add(0, self.rows, residual)


def attach(model, facts, **options):
    """Attach before constructing the optimizer. V9's own radial cap runs afterwards."""
    from retaim_train import native

    if model._id_emb_baked or parametrize.is_parametrized(model.id_emb):
        raise ValueError('need a fresh or unbaked model')
    w = model.id_emb.weight
    if facts['vocab_hash'] != native.VOCAB_HASH_HEX or facts['vocab_size'] != len(w):
        raise ValueError('registry mismatch')
    prior = IdentityPrior(facts, w.shape[1], **options).to(device=w.device, dtype=w.dtype)
    parametrize.register_parametrization(model.id_emb, 'weight', prior)
    return prior


def materialize(model):
    """Destructively finalize an evaluation copy, then use normal V9 serving export."""
    if model.training or not parametrize.is_parametrized(model.id_emb, 'weight'):
        raise ValueError('expected an eval copy with the prior attached')
    parametrize.remove_parametrizations(model.id_emb, 'weight', leave_parametrized=True)
