"""December 18 candidate amendment. Offline calculations only."""

import math
from .p12b_confirmatory import SEEDS, select_on_validation, confirmatory_family, amortization, _number

ORDER = ('f0_r1', 'f1_r1', 'f2_r3', 'f1_rc')
TEMPERATURES = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


def rank(rows, ids):
    rows = sorted(rows, key=lambda x: (x['entry'], x['seed']))
    result = select_on_validation(rows, expected_ids=ids, entries=ORDER)
    ranking = result['ranking']
    ranking.sort(
        key=lambda r: (
            -r['feasibility'],
            math.inf if r['gap'] is None else r['gap'],
            r['calls'],
            ORDER.index(r['entry']),
        )
    )
    if ranking[0]['feasibility'] == 0:
        raise ValueError('no viable validation policy')
    return dict(
        selected_entry=ranking[0]['entry'],
        ranking=ranking,
        tie_resolved=result['selected_entry'] is None,
    )


def temperature(records, ids):
    ids = list(ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('no unique validation opportunities')
    expected = {(t, s, i) for t in TEMPERATURES for s in SEEDS for i in ids}
    totals = dict.fromkeys(TEMPERATURES, 0)
    for row in records:
        key = row['temperature'], row['seed'], row['context_id']
        n = row['distinct']
        if (
            row['split'] != 'V'
            or row['entry'] != 'f1_r1'
            or key not in expected
            or type(n) is not int
            or not 0 <= n <= 50
            or type(key[1]) is not int
            or row['checkpoint'] != 200000
            or row['draws'] != 50
        ):
            raise ValueError('invalid V temperature observation')
        expected.remove(key)
        totals[key[0]] += n
    if expected:
        raise ValueError('missing temperature observations')
    return max(TEMPERATURES, key=totals.get)


def historical_family(comparisons, selected, feasible_ids, opportunity_ids, audit):
    """Use only the audited historical MLP. No caller assertion can make P2 eligible."""
    ledger = audit['mlp_cost_ledger']
    if (
        audit['status'] != 'PASS'
        or ledger['full_enumeration_label_calls'] != 236418
        or ledger['nominal_rl_training_calls'] != 200000
        or ledger['tuning_calls'] != 81722
        or ledger['ordered_scan_label_calls'] != 163382
        or ledger.get('usable_labels') != 2197
        or ledger.get('skipped_infeasible') != 401
        or ledger.get('label_call_delta_vs_rl') != 36418
        or ledger.get('matched_calls_verified') is not False
        or ledger.get('p2_match_status') != 'unavailable_unmatched_cost'
    ):
        raise ValueError('unexpected historical cost evidence')
    feasible_ids, opportunity_ids = list(feasible_ids), list(opportunity_ids)
    if not set(opportunity_ids) <= set(feasible_ids):
        raise ValueError('opportunity outside feasible population')
    ids = {p: feasible_ids for p in ('P1', 'P2', 'P3')}
    ids['P4'] = opportunity_ids
    family = confirmatory_family(
        comparisons, selected_entry=selected, expected_ids=ids, historical=True
    )
    p2 = next(r for r in family if r['hypothesis'] == 'P2')
    p2['cost_evidence'] = {k: ledger[k] for k in (
        'usable_labels', 'skipped_infeasible', 'full_enumeration_label_calls',
        'nominal_rl_training_calls', 'label_call_delta_vs_rl', 'matched_calls_verified',
        'tuning_calls',
    )}
    return family


def sensitivity(runs, shared, conventional, quality):
    """One row per seed and comparator. Count shared pilot/tuning once per scenario."""
    if (
        len(runs) != 10
        or {r['seed'] for r in runs} != SEEDS
        or any(type(r['seed']) is not int for r in runs)
    ):
        raise ValueError('ten independent seeds required')
    if set(shared) != {'pilot', 'tuning', 'labels'} or set(quality) != set(conventional):
        raise ValueError('missing cost or quality evidence')
    units = ('calls', 'seconds')
    total = {u: sum(_number(r['training'][u], u) for r in runs) for u in units}
    for r in runs:
        for mode, cost in [('one', r['training']), ('all_ten', total)]:
            for row in amortization(
                dict(shared, training=cost),
                r['learned'],
                conventional,
                feasibility=r['feasibility'],
                mean_gap_pct=r['gap'],
            ):
                f, g = quality[row['comparator']]
                if _number(f, 'feasibility') > 1:
                    raise ValueError('invalid comparator feasibility')
                if f != 1 or g is None or _number(g, 'gap') > 0.5:
                    row.update(n_star=None, candidate_below_nref=False, status='ineligible_comparator')
                yield dict(row, scenario=mode, seed=r['seed'])
