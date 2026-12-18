"""Analysis after signed evaluation. Pure functions also accept synthetic records."""

import json
from statistics import mean
import subprocess
import sys
from pathlib import Path

from .p12b_analysis import break_even_n, safety_quality_criteria, summarize_rows
from .p12b_eval import _csv, write_rows
from .p12b_protocol import historical_family
from .p12b_validation import _typed
from .splits import sha256_file


def check(ok, message):
    if not ok:
        raise ValueError(message)


def baseline(rows, meta, method, ids):
    check(
        meta['method'] == method and meta['status'] == 'complete' and meta['n_contexts'] == len(ids),
        'baseline identity',
    )
    stochastic = method in ('ga', 'mlp')
    if stochastic:
        check(meta['seeds'] == list(range(10)), 'baseline seeds')
    if method == 'ga':
        check(
            meta['ga_variant'] == 'mass-order (Amendment A6)' and set(meta['budgets']) == {20, 91},
            'GA variant',
        )
    if method == 'mlp':
        check(meta['n_labels'] == 2197, 'MLP labels')
    needed = {(s, i) for s in (range(10) if stochastic else [None]) for i in ids}
    output = {}
    for r in rows:
        check(r['method'] == method, 'baseline method')
        if method == 'ga' and r['budget'] == '91':
            continue
        if method == 'ga':
            check(r['budget'] == '20' and int(r['calls']) == 20, 'GA budget')
        if stochastic:
            check(int(r['config']) == meta['config']['id'], 'baseline config')
        key = (int(r['seed']) if r['seed'] != '' else None, r['id'])
        check(key in needed, 'unexpected or duplicate comparator')
        needed.remove(key)
        ok = r['status'] == 'feasible'
        check(
            r['status'] in ('feasible', 'abstain') and (not ok or r['verified'] == '1'),
            'unverified comparator',
        )
        cost = int(r['calls']) + int(r['verification_calls'])
        check(cost >= 0 and (not ok or cost >= 1), 'comparator cost')
        output[key] = dict(
            gap=float(r['gap_pct']) if ok else None,
            calls=cost,
            mass=float(r['mass_kg_m']) if ok else None,
            index=int(r['section_index']),
        )
    check(not needed, 'missing comparator')
    return output


def joined(rows, ids, ref):
    check([r['context_id'] for r in rows] == ids, 'design coverage')
    for row in rows:
        opt = ref[None, row['context_id']]
        row.update(
            reference_feasible=int(opt['mass'] is not None),
            reference_mass=opt['mass'],
            exact_match=int(int(row['final_index']) == opt['index']),
        )
    return list(_typed(rows))


def primary(selected, ids, opportunities, designs, samples, baselines, audit):
    def item(s, i, v):
        return dict(seed=s, context_id=i, value=v)

    left_cost, left_gap = [], []
    for s in range(10):
        for row in designs[s]:
            i = row['context_id']
            if not row['reference_feasible']:
                continue
            ok = row['verified_feasible']
            left_cost.append(item(s, i, row['calls'] if ok else None))
            gap = 100 * (row['verified_mass'] / row['reference_mass'] - 1) if ok else None
            left_gap.append(item(s, i, gap))
    comparisons = {}
    cohort = set(ids)
    for name, method, label in [
        ('P1', 'heuristic', 'heuristic_iteration'),
        ('P2', 'mlp', 'mlp_i'),
        ('P3', 'ga', 'mass_order_ga'),
    ]:
        right = [
            item(s, i, (v['calls'] if v['mass'] is not None else None) if name == 'P1' else v['gap'])
            for (s, i), v in baselines[method].items()
            if i in cohort
        ]
        comparisons[name] = dict(
            left=selected,
            right=label,
            split='T1',
            checkpoint=200000,
            left_rows=left_cost if name == 'P1' else left_gap,
            right_rows=right,
            matched_calls_verified=False,
            comparator_budget=20,
        )

    def diversity(entry):
        return [item(r['seed'], r['context_id'], r['distinct']) for r in samples[entry]]

    comparisons['P4'] = dict(
        left='f2_r3',
        right='f1_r1',
        split='T1',
        checkpoint=200000,
        samples_per_context=50,
        left_rows=diversity('f2_r3'),
        right_rows=diversity('f1_r1'),
    )
    return historical_family(comparisons, selected, ids, opportunities, audit)


def costs(root, runs, entry):
    pilot = json.loads((root / 'results/p12a/manifest.json').read_bytes())['runs']
    parent = 'f1_r1' if entry == 'f1_rc' else entry

    def shared(prefix, count):
        rows = [r for k, r in pilot.items() if k.startswith(f'{prefix}/{parent}/')]
        check(len(rows) == count, 'P12a cost records')
        return sum(r['total_calls'] for r in rows)

    pilot_calls, tuning = shared('pilot', 3), shared('tune', 12)
    train = {
        s: json.loads((runs / entry / f'seed{s}/run_meta.json').read_bytes())['total_calls']
        for s in range(10)
    }
    selection = sum(
        json.loads(p.read_bytes())['total_calls']
        for p in [
            runs / e / f'seed{s}/run_meta.json'
            for e in ('f0_r1', 'f1_r1', 'f2_r3', 'f1_rc')
            for s in range(10)
        ]
    ) + sum(r['total_calls'] for r in pilot.values())
    return dict(
        pilot=pilot_calls,
        tuning=tuning,
        training_with_validation=train,
        full_selection=selection,
        wall_clock='unavailable: P12a per-run timings missing',
    )


def efficiency(split, summaries, feasible, baselines, ledger):
    train = ledger['training_with_validation']
    shared = ledger['pilot'] + ledger['tuning']
    for method in ('enumeration', 'ordered_scan', 'heuristic'):
        values = [baselines[method][None, i] for i in feasible]
        cc = mean(v['calls'] for v in values)
        good = all(v['gap'] is not None for v in values) and mean(v['gap'] for v in values) <= 0.5
        for row in summaries:
            seed = row['seed']
            eligible = (
                good
                and row['verified_feasibility'] == 1
                and row['gap_pct_mean'] is not None
                and row['gap_pct_mean'] <= 0.5
            )
            actual = row['mean_calls_feasible_contexts']
            registered = (
                row['mean_steps_plus_repair_feasible_contexts']
                if row['entry'].startswith('f1_')
                else actual
            )
            for mode, lc in [('actual', actual), ('registered', registered)]:
                for scenario, total in [
                    ('one', train[seed] + shared),
                    ('ten', sum(train.values()) + shared),
                    ('selection', ledger['full_selection']),
                ]:
                    out = break_even_n(total, cc, lc, eligible=eligible)
                    yield dict(
                        split=split,
                        seed=seed,
                        method=method,
                        mode=mode,
                        scenario=scenario,
                        oneoff=total,
                        conventional=cc,
                        learned=lc,
                        **out,
                        below_nref=method == 'heuristic'
                        and out['n_star'] is not None
                        and out['n_star'] < 10000,
                        saving_us=(cc - lc) * 1e-6,
                        saving_ms=(cc - lc) * 0.001,
                        saving_s=cc - lc,
                    )


def analyze(root, runs, dest, selected):
    result = subprocess.check_output(
        [sys.executable, str(root / 'scripts/audit_p12b_baselines.py')], cwd=root
    )
    audit = json.loads(result)
    check(audit['status'] == 'PASS', 'comparator audit')
    ledger = costs(root, runs, selected)
    summaries, nstar, gates = [], [], {}
    for j in range(1, 6):
        split, label = f'test_t{j}', f'T{j}'
        report = json.loads((dest / f'{split}.json').read_bytes())
        ids = [r['id'] for r in _csv(root / f'data/splits/{split}.csv')]

        def read(method):
            stage = 2 if method in ('ga', 'mlp') else 1
            path = root / f'results/baselines{stage}/{method}_{split}.csv'
            meta = json.loads(Path(str(path) + '_meta.json').read_bytes())
            check(
                meta['result_sha256'] == sha256_file(path)
                and meta['split_sha256'] == report['split_sha256'],
                'baseline provenance',
            )
            return baseline(_csv(path), meta, method, ids)

        methods = ['enumeration', 'ordered_scan', 'heuristic'] + (['ga', 'mlp'] if j == 1 else [])
        base = {m: read(m) for m in methods}
        ref = base['enumeration']
        feasible = [i for i in ids if ref[None, i]['mass'] is not None]
        designs, samples = {}, {'f1_r1': [], 'f2_r3': []}
        for key, digest in sorted(report['runs'].items()):
            e, seed = key.split('/')
            s = int(seed)
            folder = dest / split / e / f'seed{s}'
            check(sha256_file(folder / 'meta.json') == digest, 'run seal')
            meta = json.loads((folder / 'meta.json').read_bytes())
            check(
                (meta['entry'], meta['seed'], meta['split'], meta['checkpoint']) == (e, s, split, 200000)
                and all(sha256_file(folder / k) == v for k, v in meta['files'].items()),
                'artifact seal',
            )
            rows = joined(_csv(folder / 'designs.csv'), ids, ref)
            if e == selected:
                designs[s] = rows
            summaries.append(
                dict(
                    entry=e,
                    seed=s,
                    checkpoint=200000,
                    split=label,
                    role='selected' if e == selected else 'exploratory',
                    **summarize_rows(rows),
                )
            )
            if j == 1 and e in samples:
                with (folder / 'samples.jsonl').open() as f:
                    for line in f:
                        r = json.loads(line)
                        check(
                            (r['entry'], r['seed'], r['split'], r['draws']) == (e, s, split, 50)
                            and len(r['indices']) == 50,
                            'P4 record',
                        )
                        samples[e].append(r)
        chosen = [r for r in summaries if r['entry'] == selected and r['split'] == label]
        gates[label] = safety_quality_criteria(
            [dict(r, context_ids=ids) for r in chosen], label, expected_context_ids=ids
        )
        if j <= 3:
            nstar.extend(efficiency(label, chosen, feasible, base, ledger))
        if j == 1:
            family = primary(
                selected, feasible, report['opportunity_ids'], designs, samples, base, audit
            )
    write_rows(dest / 'break_even.csv', nstar)
    write_rows(dest / 'by_seed.csv', summaries)
    plot_feasibility(dest / 'feasibility.svg', summaries, selected)
    return dict(costs=ledger, criteria=gates, family=family, baseline_warnings=audit['warnings'])


def plot_feasibility(path, summaries, selected):
    """Use one dot per seed. Raw and repaired outcomes share the full probability axis."""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="385" viewBox="0 0 760 385">',
        '<rect width="760" height="385" fill="white"/>',
        '<g font-family="sans-serif" fill="#16293a">',
        f'<text x="30" y="34" font-size="20">Verified feasibility by split · {selected}</text>',
        '<text x="30" y="60" font-size="13">Each dot represents one seed. Vertical offsets separate seeds.</text>',
        '<text x="535" y="34" fill="#83451b">Raw</text>',
        '<text x="605" y="34" fill="#006962">Repaired</text>',
    ]
    for i in range(6):
        x = 90 + 120 * i
        svg.append(
            f'<path d="M{x} 80V340" stroke="#d7e1e9"/><text x="{x}" y="363" text-anchor="middle">{i*20}%</text>'
        )
    for j in range(1, 6):
        y = 105 + (j - 1) * 52
        svg.append(f'<text x="30" y="{y+4}">T{j}</text>')
        for row in summaries:
            if row['entry'] != selected or row['split'] != f'T{j}':
                continue
            for key, dy, color in [
                ('raw_top1_feasibility', -11, '#83451b'),
                ('verified_feasibility', 11, '#006962'),
            ]:
                if row[key] is not None:
                    x = 90 + 600 * row[key]
                    cy = y + dy + (row['seed'] - 4.5) * 1.8
                    svg.append(
                        f'<circle cx="{x:.3f}" cy="{cy:.2f}" r="2" fill="{color}" opacity=".72"/>'
                    )
    path.write_text(''.join(svg) + '</g></svg>', encoding='utf-8')
