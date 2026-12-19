"""Candidate offline Stage 1 confirmatory workflow (spec §§9–11, A5–A7).

No checker, policy, split reader or training invocation. Inputs are normalized,
independently sealed evidence; this module does not authorize their generation.
"""
from __future__ import annotations

import math
import numpy as np
from .p12b_analysis import (paired_context_bootstrap, exact_sign_flip,
                            exact_seed_permutation, holm_adjust, break_even_n)

SEEDS = set(range(10))
ENTRIES = {'f0_r1', 'f1_r1', 'f2_r3', 'f1_rc'}


def _number(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0:
        raise ValueError(f'invalid {name}')
    return float(x)


def select_on_validation(summaries, *, expected_ids, entries):
    """Rank full ten-seed V summaries only, at the final checkpoint."""
    entries = set(entries)
    if not entries or not entries <= ENTRIES:
        raise ValueError('invalid expected entries')
    expected_ids = list(expected_ids)
    ids = set(expected_ids)
    if len(ids) != len(expected_ids):
        raise ValueError('duplicate validation ID')
    if not ids:
        raise ValueError('independent validation IDs required')
    grouped = {e: [] for e in entries}
    for r in summaries:
        if type(r['seed']) is not int or r['entry'] not in grouped or r['split'] != 'V' or r['checkpoint'] != 200000:
            raise ValueError('unexpected validation summary')
        if set(r['context_ids']) != ids or len(r['context_ids']) != len(ids):
            raise ValueError('incomplete validation coverage')
        if r['n_verified_missing_gap'] != 0:
            raise ValueError('missing validation gap')
        grouped[r['entry']].append(r)
    ranking = []
    for entry, rows in sorted(grouped.items()):
        if len(rows) != 10 or {r['seed'] for r in rows} != SEEDS:
            raise ValueError('incomplete validation seeds')
        f = [_number(r['verified_feasibility'], 'feasibility') for r in rows]
        if max(f) > 1:
            raise ValueError('invalid feasibility')
        # No feasible output has undefined gap, not a zero gap.
        g = [r['gap_pct_mean'] for r in rows]
        gap = None if any(x is None for x in g) else float(np.mean([_number(x, 'gap') for x in g]))
        calls = float(np.mean([_number(r['mean_calls_feasible_contexts'], 'calls') for r in rows]))
        ranking.append(dict(entry=entry, feasibility=float(np.mean(f)), gap=gap, calls=calls))
    key = lambda r: (-r['feasibility'], math.inf if r['gap'] is None else r['gap'], r['calls'])
    ranking.sort(key=key)
    tied = len(ranking) > 1 and key(ranking[0]) == key(ranking[1])
    return {'selected_entry': None if tied else ranking[0]['entry'], 'ranking': ranking,
            'status': 'tie_requires_resolution' if tied else 'candidate_selected'}


def _matrix(rows, expected_ids, *, deterministic, metric):
    ids = list(expected_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('invalid independent context IDs')
    seeds = {None} if deterministic else SEEDS
    records = {}
    for r in rows:
        key = (r['seed'], r['context_id'])
        if (not deterministic and type(key[0]) is not int) or key in records or key[0] not in seeds or key[1] not in ids:
            raise ValueError('duplicate or unexpected seed/context')
        value = r.get('value')
        if value is not None:
            value = _number(value, metric)
            if metric == 'calls' and (not value.is_integer() or value < 1):
                raise ValueError('invalid verified call count')
            if metric == 'diversity' and (value != int(value) or value > 50):
                raise ValueError('invalid diversity count')
        records[key] = value
    if len(records) != len(seeds) * len(ids):
        raise ValueError('incomplete seed/context matrix')
    return np.asarray([[np.nan if records[s, i] is None else records[s, i]
                        for i in ids] for s in sorted(seeds)], dtype=float)


def _count_margin(metric, a, b):
    """Compare integer totals on the same seed/context grid, including equality."""
    left = sum(map(int, a.flat))
    right = sum(map(int, b.flat)) * (a.size // b.size)
    if metric == 'calls':
        return 5 * abs(right - left) >= right
    return abs(left - right) >= a.size


def _adjust_family(results):
    """Keep every registered slot, including unavailable comparisons."""
    if [r['hypothesis'] for r in results] != ['P1', 'P2', 'P3', 'P4']:
        raise ValueError('ordered four-slot family required')
    inputs = [r['p_raw'] if r['p_raw'] is not None else 1.0 for r in results]
    for r, p in zip(results, holm_adjust(inputs)):
        r.update(holm_family_size=4, p_holm=None, candidate_direction=None)
        if r['p_raw'] is None:
            continue
        r['p_holm'] = p
        d = r['mean_difference']
        if p < .05 and r['practical_threshold_met']:
            if d > 0 and r['ci95_low'] > 0:
                r['candidate_direction'] = 'left_better'
            elif d < 0 and r['ci95_high'] < 0:
                r['candidate_direction'] = 'right_better'
    return results


def confirmatory_family(comparisons, *, selected_entry, expected_ids, historical=False):
    """Return candidate P1–P4 inference, never an authorized publication claim.

    Legacy fixtures block the family on missing data. The historical workflow
    reserves unavailable slots at one for multiplicity and suppresses their claims.
    P1/P4 split choices must be supplied independently; not chosen from results.
    Each row is a normalized metric for an independently specified context.
    """
    if selected_entry not in ENTRIES or set(comparisons) != {'P1', 'P2', 'P3', 'P4'}:
        raise ValueError('selected entry and complete primary family required')
    results = []
    for name in ('P1', 'P2', 'P3', 'P4'):
        c = comparisons[name]
        metric = {'P1': 'calls', 'P2': 'gap', 'P3': 'gap', 'P4': 'diversity'}[name]
        left, right = {'P1': (selected_entry, 'heuristic_iteration'),
                       'P2': (selected_entry, 'mlp_i'),
                       'P3': (selected_entry, 'mass_order_ga'),
                       'P4': ('f2_r3', 'f1_r1')}[name]
        if (c['left'], c['right']) != (left, right) or c['checkpoint'] != 200000:
            raise ValueError(f'{name}: wrong comparison or checkpoint')
        if c['split'] not in {'T1', 'T2', 'T3', 'T4', 'T5'}:
            raise ValueError(f'{name}: held-out split required')
        if c['split'] != 'T1':
            raise ValueError(f'{name}: requires T1')
        if name == 'P3' and c.get('comparator_budget') != 20:
            raise ValueError('P3: requires GA budget 20')
        if name == 'P2' and historical and c.get('matched_calls_verified') is not False:
            raise ValueError('historical P2 is unmatched')
        if name == 'P2' and not historical and c.get('matched_calls_verified') is not True:
            raise ValueError('P2: matched-call evidence required')
        if name == 'P4' and c.get('samples_per_context') != 50:
            raise ValueError('P4: requires K=50')
        ids = expected_ids[name]
        if historical and name=='P4' and not ids:
            if c['left_rows'] or c['right_rows']:
                raise ValueError('draws outside opportunity population')
            results.append(dict(hypothesis=name,split='T1',left=left,right=right,
                                metric=metric,n_contexts=0,status='no_opportunity',p_raw=None))
            continue
        a = _matrix(c['left_rows'], ids, deterministic=False, metric=metric)
        b = _matrix(c['right_rows'], ids, deterministic=name == 'P1', metric=metric)
        r = dict(hypothesis=name, split=c['split'], left=left, right=right, metric=metric,
                 n_contexts=len(ids), missing_left=int(np.isnan(a).sum()),
                 missing_right=int(np.isnan(b).sum()), status='computed')
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            r.update(status='undefined_metric_requires_review', p_raw=None)
        else:
            # Positive differences favour the RL entry (F2 for P4).
            diff = a-b if name == 'P4' else b-a
            r.update(paired_context_bootstrap(diff, resamples=10_000, seed=0))
            r['bootstrap_seed'] = 0
            r.update(left_mean=float(a.mean()), right_mean=float(b.mean()))
            if not (historical and name == 'P2'):
                r['practical_margin'] = r['right_mean'] / 5 if name == 'P1' else 1.
                r['practical_threshold_met'] = (
                    _count_margin(metric, a, b) if metric in ('calls', 'diversity')
                    else abs(r['mean_difference']) >= 1.
                )
                if name == 'P1':
                    r.update(seed_test='two_sided_sign_flip', arrangements=2 ** len(a),
                             p_raw=exact_sign_flip(diff.mean(axis=1)))
                else:
                    r.update(seed_test='two_sided_permutation',
                             arrangements=math.comb(len(a) + len(b), len(a)),
                             p_raw=exact_seed_permutation(a.mean(axis=1), b.mean(axis=1)))
        if historical and name == 'P2':
            r.update(status='unavailable_unmatched_cost', p_raw=None)
        results.append(r)
    # An incomplete family never receives a reduced multiplicity correction.
    if not historical and any(r['p_raw'] is None for r in results):
        for r in results:
            r.update(p_holm=None, candidate_direction=None)
        return results
    return _adjust_family(results)


def diversity_from_records(samples, reference):
    """Exactly 50 recorded draws; reference contains every section's checker result.

    Keep the P12b partner count separate from the P9 optimum-relative count.
    """
    if len(samples) != 50 or not reference or any(i not in reference for i in samples):
        raise ValueError('requires 50 recorded samples and matching reference sections')
    feasible = {i: (_number(r['mass'], 'mass'), _number(r['depth_mm'], 'depth'))
                for i, r in reference.items() if r['feasible'] is True}
    if not feasible:
        return {'distinct': None, 'depth_separated': None, 'reference_distinct': 0,
                'reference_depth_separated': 0, 'depth_offset_from_optimum': None,
                'reference_depth_offset_from_optimum': 0}
    optimum = min(m for m, _ in feasible.values())
    if optimum <= 0:
        raise ValueError('invalid optimum mass')
    near = {i for i, (m, _) in feasible.items() if m <= 1.05*optimum}
    def separated(ids):
        return sum(any(abs(feasible[i][1]-feasible[j][1]) >= 50 for j in ids) for i in ids)
    # P9 uses the first optimum in catalogue mass order, even if never drawn.
    opt = min(feasible, key=lambda i: (feasible[i][0], i))
    offsets = {i for i in near if abs(feasible[i][1] - feasible[opt][1]) >= 50}
    got = near.intersection(samples)
    return {'distinct': len(got), 'depth_separated': separated(got),
            'reference_distinct': len(near), 'reference_depth_separated': separated(near),
            'depth_offset_from_optimum': len(got & offsets),
            'reference_depth_offset_from_optimum': len(offsets)}


def amortization(components, learned, conventional, *, feasibility, mean_gap_pct):
    """One deployed policy; costs are measured inputs, not estimated from results."""
    required = {'training', 'pilot', 'tuning', 'labels'}
    if set(components) != required or set(conventional) != {'enumeration', 'ordered_scan', 'heuristic_iteration'}:
        raise ValueError('complete one-off ledger and conventional comparators required')
    f = _number(feasibility, 'feasibility')
    if f > 1:
        raise ValueError('invalid feasibility')
    gap = None if mean_gap_pct is None else _number(mean_gap_pct, 'gap')
    eligible = f == 1 and gap is not None and gap <= .5
    if set(learned) != {'calls', 'seconds'}:
        raise ValueError('learned calls and seconds required')
    out = []
    for unit in ('calls', 'seconds'):
        if any(set(x) != {'calls', 'seconds'} for x in components.values()):
            raise ValueError('complete measured component units required')
        total = sum(_number(x[unit], unit) for x in components.values())
        lc = _number(learned[unit], unit)
        for name, costs in sorted(conventional.items()):
            if set(costs) != {'calls', 'seconds'}:
                raise ValueError('complete comparator units required')
            cc = _number(costs[unit], unit)
            item = break_even_n(total, cc, lc, eligible=eligible)
            out.append(dict(comparator=name, unit=unit, oneoff=total, learned=lc,
                            conventional=cc, feasibility=f, mean_gap_pct=gap, **item,
                            candidate_below_nref=(name == 'heuristic_iteration' and item['n_star'] is not None
                                                   and item['n_star'] < 10000),
                            savings_per_task_at_call_seconds=({str(s): (cc-lc)*s for s in (1e-6,.001,1.)}
                                                             if unit == 'calls' else None)))
    return out
