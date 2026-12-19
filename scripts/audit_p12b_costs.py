"""Reconcile historical label identities to sealed TRAIN enumeration, without fitting any policy."""

import csv
import json
from pathlib import Path

from audit_p12b_baselines import audit, check, digest
from audit_p12b_freeze import inspect

ROOT = Path(__file__).resolve().parents[1]


def reconcile(rows, labels):
    check(len(rows) == 20000 and len({r['id'] for r in rows}) == len(rows), 'training coverage')
    check(
        all(
            r['set'] == 'train'
            and r['method'] == 'enumeration'
            and r['calls'] == '91'
            and r['status'] in ('feasible', 'abstain')
            for r in rows
        ),
        'training identity',
    )
    prefix = []
    visited = 0
    for row in rows:
        visited += 1
        if row['status'] == 'feasible':
            check(row['verified'] == '1' and 0 <= int(row['section_index']) < 91, 'invalid label')
            prefix.append((row['id'], int(row['section_index'])))
        if len(prefix) == 2197:
            break
    check(
        len(prefix) == 2197
        and [i for i, _ in prefix] == labels['context_ids']
        and [v for _, v in prefix] == labels['labels'],
        'MLP labels differ from training optima',
    )
    check(visited - len(prefix) == labels['n_skipped_no_feasible_ref'], 'skipped context count')
    complete, remainder = divmod(200000, 91)
    feasible = sum(r['status'] == 'feasible' for r in rows[:complete])
    return dict(
        observed_contexts=visited,
        observed_label_calls=visited * 91,
        ordered_scan_alternative=sum(v + 1 for _, v in prefix) + (visited - len(prefix)) * 91,
        capped_complete_contexts=complete,
        capped_usable_labels=feasible,
        capped_skipped=complete - feasible,
        capped_label_calls=complete * 91,
        remainder=remainder,
        matched_calls_verified=False,
    )


def validation_bounds(root):
    """No policy reads. Keep the feasible-task cost distinct from the all-task search mean."""

    def rows(rel):
        with (root / rel).open(newline='') as f:
            return list(csv.DictReader(f))

    names = [r['id'] for r in rows('data/splits/val.csv')]
    opt = rows('results/baselines1/enumeration_val.csv')
    heuristic = rows('results/baselines1/heuristic_val.csv')
    rel = 'results/p9/p9_contexts_val.csv'
    landscape = rows(rel)
    meta = json.loads((root / (rel + '_meta.json')).read_bytes())
    check(
        meta['result_sha256'] == digest(root / rel)
        and meta['split_sha256'] == digest(root / 'data/splits/val.csv'),
        'P9 val provenance',
    )
    check(all([r['id'] for r in data] == names for data in (opt, heuristic, landscape)), 'V ID mismatch')
    pairs = [(a, b) for a, b in zip(opt, heuristic) if a['status'] == 'feasible']
    check(
        all(
            b['status'] == 'feasible'
            and b['verified'] == '1'
            and b['section_index'] == a['section_index']
            for a, b in pairs
        ),
        'heuristic not exact on feasible V',
    )
    cost = sum(int(b['calls']) + int(b['verification_calls']) for _, b in pairs)
    mean_cost = cost / len(pairs)
    opportunities = [int(r['n_within5']) for r in landscape if int(r['n_within5']) >= 3]
    return dict(
        n=len(names),
        feasible=len(pairs),
        heuristic_exact=len(pairs),
        heuristic_verified_calls=cost,
        mean_verified_calls=mean_cost,
        lower_bound_nstar_training_alone_zero_inference=200000 / mean_cost,
        diversity_eligible=len(opportunities),
        maximum_near_optima=max(opportunities, default=0),
    )


def main():
    report = audit(ROOT)
    check(report['status'] == 'PASS' and inspect(ROOT)['status'] == 'PASS', 'failed upstream audit')
    ref = ROOT / 'results/baselines1/enumeration_train.csv'
    with ref.open(newline='') as f:
        rows = list(csv.DictReader(f))
    with (ROOT / 'data/splits/train.csv').open(newline='') as f:
        check([r['id'] for r in rows] == [r['id'] for r in csv.DictReader(f)], 'training order mismatch')
    labels = json.loads((ROOT / 'results/baselines2/mlp_labels.json').read_bytes())
    proof = reconcile(rows, labels)
    ledger = report['mlp_cost_ledger']
    check(
        proof['observed_label_calls'] == ledger['full_enumeration_label_calls']
        and proof['ordered_scan_alternative'] == ledger['ordered_scan_label_calls'],
        'cost disagreement',
    )
    check(
        proof['observed_label_calls'] - ledger['nominal_rl_training_calls']
        == ledger['label_call_delta_vs_rl'] == 36418
        and ledger['matched_calls_verified'] is False
        and ledger['p2_match_status'] == 'unavailable_unmatched_cost',
        'unexpected historical P2 budget or eligibility',
    )
    runs = json.loads((ROOT / 'results/p12a/manifest.json').read_bytes())['runs']
    shared = {
        e: {
            kind: sum(r['total_calls'] for k, r in runs.items() if k.startswith(f'{kind}/{e}/'))
            for kind in ('pilot', 'tune')
        }
        for e in ('f0_r1', 'f1_r1', 'f2_r3')
    }
    print(
        json.dumps(
            dict(
                status='PASS',
                train_csv_sha256=digest(ref),
                labels=proof,
                p2_match_status=ledger['p2_match_status'],
                label_call_delta_vs_rl=ledger['label_call_delta_vs_rl'],
                validation_bounds=validation_bounds(ROOT),
                p12a_calls=shared,
                mlp_tuning=ledger['tuning_calls'],
                production_authorized=False,
            ),
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
