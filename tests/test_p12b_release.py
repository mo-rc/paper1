"""Only synthetic contexts, fresh untrained networks and temporary evidence."""

from dataclasses import replace
import json
import pytest

from ub_rl.context import Context
from ub_rl import p12b_release as r, p12b_protocol as p
from ub_rl.p12b_eval import _csv


@pytest.mark.parametrize('entry', p.ORDER)
def test_inference_round_trip(C, tmp_path, entry):
    cfg = r.configurations()[entry, 0]
    kc = r.CountingChecker(r.Checker(C))
    r.harness._seed_all(0)
    agent = r.harness.AGENTS[entry](cfg, r.harness.make_env(entry, kc))
    folder = tmp_path / 'seed0'
    folder.mkdir()
    r.harness._checkpoint(cfg, agent, folder, 200000, 200000, lambda _: None)
    path = folder / 'policy_200000.pt'
    files = {path.name: r.sha(path)}
    restored = r.load_policy(cfg, kc, folder, files)
    assert not r.network(restored, entry).training
    ctx = Context(6.0, 3.0, 2.0, 3.0)
    contexts = [ctx, Context(6.0, 3.0, 2.0, 3.0, depth_cap=100.0)]
    counts = r.evaluate(cfg, restored, kc, ['a', 'b'], contexts, tmp_path / 'toy')
    assert kc.sections == sum(counts.values())
    rows = _csv(tmp_path / 'toy/designs.csv')
    assert rows[1]['abstained'] == '1' and rows[1]['final_index'] == '-1'
    with pytest.raises(FileExistsError):
        r.evaluate(cfg, restored, kc, ['a', 'b'], contexts, tmp_path / 'toy')
    if entry in ('f1_r1', 'f2_r3'):

        def draws():
            return r.sample(cfg, restored, kc, ctx, 'V', 'a', 0.1 if entry == 'f1_r1' else None)

        first = draws()
        assert first == draws() and len(first['indices']) == 50
        assert first['calls'] == sum(first['draw_calls']) >= 50
    with pytest.raises(ValueError, match='identity'):
        r.load_policy(replace(cfg, seed=1), kc, folder, files)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='digest'):
        r.load_policy(cfg, kc, folder, files)


def test_no_release(tmp_path, monkeypatch):
    monkeypatch.setattr(r, 'source', lambda: (_ for _ in ()).throw(ValueError('no freeze')))
    with pytest.raises(ValueError, match='no freeze'):
        r.execute('train', tmp_path / 'missing', tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_protocol():
    rows = [
        dict(
            split='V',
            entry=e,
            seed=s,
            checkpoint=200000,
            context_ids=['x'],
            verified_feasibility=1.0,
            gap_pct_mean=0.0,
            mean_calls_feasible_contexts=2,
            n_verified_missing_gap=0,
        )
        for e, s in reversed(r.MATRIX)
    ]
    assert p.rank(rows, ['x'])['selected_entry'] == 'f0_r1'
    with pytest.raises(ValueError):
        p.rank(rows[:-1], ['x'])
    scores = [
        dict(
            entry='f1_r1',
            split='V',
            seed=s,
            context_id='x',
            checkpoint=200000,
            temperature=t,
            distinct=2 if t >= 0.5 else 1,
            draws=50,
        )
        for s in range(10)
        for t in p.TEMPERATURES
    ]
    assert p.temperature(scores, ['x']) == 0.5
    with pytest.raises(ValueError):
        p.temperature(scores[:-1], ['x'])


def test_sensitivity():
    cost = dict(calls=5, seconds=0.5)
    shared = dict(labels=dict(calls=0, seconds=0), pilot=cost, tuning=cost)
    conventional = dict.fromkeys(('enumeration', 'ordered_scan', 'heuristic_iteration'), cost)
    runs = [
        dict(seed=s, learned=dict(calls=2, seconds=0.2), training=cost, feasibility=1.0, gap=0.2)
        for s in range(10)
    ]
    quality = dict.fromkeys(conventional, (1.0, 0.2))
    quality['enumeration'] = (0.9, None)
    out = list(p.sensitivity(runs, shared, conventional, quality))
    assert len(out) == 120
    assert {x['oneoff'] for x in out if x['unit'] == 'calls'} == {15, 60}
    assert all(x['n_star'] is None for x in out if x['comparator'] == 'enumeration')


def test_synthetic_matrix(C, tmp_path, monkeypatch):
    """Exercise all 40 run identities and 120 V joins without any training or test data."""
    import shutil
    from test_p12b_eval import artifacts as fixture

    # The existing tiny enumeration fixture includes one infeasible depth cap.
    root, _, reference = fixture.__wrapped__(tmp_path, C, monkeypatch)
    configs = r.configurations()
    for name in ('envs', 'agents', 'agent_rc', 'replay', 'harness'):
        rel = f'src/ub_rl/{name}.py'
        shutil.copyfile(r.ROOT / rel, root / rel)
    (root / 'data/splits/train.csv').write_text('id\nsynthetic-train\n')
    monkeypatch.setattr(r, 'ROOT', root)
    monkeypatch.setattr(r, 'REFERENCE', reference)
    monkeypatch.setattr(r.harness, '_git_commit', lambda: 'synthetic')
    monkeypatch.setattr(r, 'source', lambda: 'synthetic')

    def untrained(cfg, agent, kc, folder):
        def log(event):
            with (folder / 'run.jsonl').open('a') as f:
                f.write(json.dumps(event) + '\n')

        summary = dict(
            event='summary',
            entry=cfg.entry,
            seed=cfg.seed,
            budget=200000,
            training_calls=200000,
            unused_calls=0,
            eval_calls=0,
            verification_calls=0,
            repair_calls=0,
            n_episodes=0,
        )
        for cp in r.CHECKPOINTS:
            r.harness._checkpoint(cfg, agent, folder, cp, cp, log)
            counts = r.harness._evaluate(
                cfg, agent, r.harness.make_env(cfg.entry, kc), kc, folder, cp, log
            )
            for name, value in counts.items():
                summary[name] += value
        summary['total_calls'] = 200000 + kc.sections
        log(summary)
        r.harness._write_meta(cfg, folder, [(c, c) for c in r.CHECKPOINTS], summary, 0, kc)

    monkeypatch.setattr(r.harness, 'run', untrained)
    dest = tmp_path / 'mock'
    r.training(dest, configs, 'synthetic', 'test-only')
    result = r.validation(dest, configs, 'synthetic')
    assert len(result['summaries']) == 120
    assert result['selection']['selected_entry'] in p.ORDER
    synthetic_reports(tmp_path, root, dest, configs, result, monkeypatch, C)
    folder = dest / 'f0_r1/seed0'
    with (folder / 'run.jsonl').open('a') as f:
        f.write('\n')
    with pytest.raises(ValueError, match='changed run'):
        r.validation(dest, configs, 'synthetic')


def test_negative_unavailable_and_undefined():
    from ub_rl.p12b_results import primary

    audit = dict(
        status='PASS',
        mlp_cost_ledger=dict(
            full_enumeration_label_calls=236418,
            nominal_rl_training_calls=200000,
            tuning_calls=81722,
            ordered_scan_label_calls=163382,
            usable_labels=2197,
            skipped_infeasible=401,
            label_call_delta_vs_rl=36418,
            matched_calls_verified=False,
            p2_match_status='unavailable_unmatched_cost',
        ),
    )

    def rows(seeds):
        return {(s, 'a'): dict(mass=100.0, gap=0.0, calls=1) for s in seeds}

    base = dict(ga=rows(range(10)), mlp=rows(range(10)), heuristic=rows([None]))
    designs = {
        s: [
            dict(
                context_id='a',
                reference_feasible=True,
                verified_feasible=True,
                verified_mass=105.0,
                reference_mass=100.0,
                calls=3,
            )
        ]
        for s in range(10)
    }
    samples = {
        e: [dict(seed=s, context_id='a', distinct=2) for s in range(10)] for e in ('f1_r1', 'f2_r3')
    }

    def calculate():
        return primary('f1_r1', ['a'], ['a'], designs, samples, base, audit)

    out = calculate()
    assert out[0]['candidate_direction'] == out[2]['candidate_direction'] == 'right_better'
    assert out[0]['p_holm'] == pytest.approx(3 * 2 / 1024)
    assert out[1]['p_raw'] is None and out[1]['status'] == 'unavailable_unmatched_cost'
    assert out[1]['p_holm'] is None and out[1]['candidate_direction'] is None
    assert out[1]['cost_evidence']['label_call_delta_vs_rl'] == 36418
    assert out[3]['p_holm'] == 1 and out[3]['candidate_direction'] is None
    ledger = audit['mlp_cost_ledger']
    for key, bad in [('matched_calls_verified', True), ('p2_match_status', 'matched'),
                     ('label_call_delta_vs_rl', 0), ('skipped_infeasible', 0),
                     ('full_enumeration_label_calls', 163382)]:
        original = ledger[key]
        ledger[key] = bad
        with pytest.raises(ValueError, match='unexpected historical cost evidence'):
            calculate()
        ledger[key] = original
    designs[0][0]['verified_feasible'] = False
    assert [r['p_holm'] for r in calculate()] == [None, None, None, 1]
    samples['f2_r3'].pop()
    with pytest.raises(ValueError, match='incomplete'):
        calculate()


def test_ga_identity():
    from ub_rl.p12b_results import baseline

    meta = dict(
        method='ga',
        status='complete',
        seeds=list(range(10)),
        n_contexts=1,
        config=dict(id=0),
        budgets=[20, 91],
        ga_variant='mass-order (Amendment A6)',
    )
    rows = [
        dict(
            method='ga',
            seed=s,
            id='x',
            budget='20',
            calls='20',
            verification_calls='1',
            config=0,
            status='feasible',
            verified='1',
            mass_kg_m='42',
            gap_pct='1',
            section_index='3',
        )
        for s in range(10)
    ]
    assert len(baseline(rows, meta, 'ga', ['x'])) == 10
    for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], budget='21')] + rows[1:]):
        with pytest.raises(ValueError):
            baseline(bad, meta, 'ga', ['x'])
    with pytest.raises(ValueError, match='variant'):
        baseline(rows, dict(meta, ga_variant='DE'), 'ga', ['x'])


def synthetic_reports(tmp, root, runs, configs, result, monkeypatch, C):
    from ub_rl import splits, p12b_results as report
    from ub_rl.p12b_eval import write_rows

    contexts = [Context(10.0, 5.0, 2.0, 3.0), Context(6.0, 3.0, 2.0, 3.0, depth_cap=100.0)]
    ids = ['artificial-a', 'artificial-b']
    monkeypatch.setattr(splits, 'load_split', lambda name, root: ([dict(id=i) for i in ids], contexts))
    monkeypatch.setattr(r.harness, '_resolve_eval_contexts', lambda cfg: cfg.eval_contexts)
    target = tmp / 'synthetic-evidence'
    v = r.split_report(target, runs, configs, 'val')
    assert v['opportunity_ids'] == ids[:1] and v['sample_calls'] >= 3000
    manifest = root / 'results/p12a/manifest.json'
    manifest.parent.mkdir(parents=True)
    r.save(
        manifest,
        dict(
            runs={
                f'{kind}/{e}/{i}': dict(total_calls=123)
                for kind, n in [('tune', 12), ('pilot', 3)]
                for e in p.ORDER[:3]
                for i in range(n)
            }
        ),
    )
    opt = r.Checker(C).lightest_feasible_context(contexts[0])
    for j in range(1, 6):
        split = f'test_t{j}'
        write_rows(root / f'data/splits/{split}.csv', [dict(id=i) for i in ids])
        evidence = r.split_report(target, runs, configs, split, v['temperature'])
        r.save(target / f'{split}.json', evidence)
        for method in ('ga', 'mlp', 'enumeration', 'heuristic', 'ordered_scan'):
            stage = 2 if method in ('ga', 'mlp') else 1
            path = root / f'results/baselines{stage}/{method}_{split}.csv'
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                dict(
                    method=method,
                    id=i,
                    seed=s,
                    budget=20 if method == 'ga' else '',
                    calls=20,
                    verification_calls=int(k == 0),
                    verified=int(k == 0),
                    gap_pct=0 if k == 0 else '',
                    mass_kg_m=float(C['m'][opt]) if k == 0 else '',
                    section_index=opt if k == 0 else -1,
                    config=0,
                    status='feasible' if k == 0 else 'abstain',
                )
                for k, i in enumerate(ids)
                for s in (range(10) if stage == 2 else [''])
            ]
            write_rows(path, rows)
            r.save(
                path.with_name(path.name + '_meta.json'),
                dict(
                    method=method,
                    status='complete',
                    n_contexts=2,
                    config=dict(id=0),
                    seeds=list(range(10)),
                    n_labels=2197,
                    budgets=[20, 91],
                    result_sha256=r.sha(path),
                    split_sha256=evidence['split_sha256'],
                    ga_variant='mass-order (Amendment A6)',
                ),
            )
    audit = dict(
        status='PASS',
        warnings=['synthetic'],
        mlp_cost_ledger=dict(
            full_enumeration_label_calls=236418,
            nominal_rl_training_calls=200000,
            tuning_calls=81722,
            ordered_scan_label_calls=163382,
            usable_labels=2197,
            skipped_infeasible=401,
            label_call_delta_vs_rl=36418,
            matched_calls_verified=False,
            p2_match_status='unavailable_unmatched_cost',
        ),
    )
    monkeypatch.setattr(report.subprocess, 'check_output', lambda *args, **kw: r.encode(audit))
    result = report.analyze(root, runs, target, result['selection']['selected_entry'])
    assert len(result['family']) == 4 and result['family'][1]['p_raw'] is None
    assert len(_csv(target / 'by_seed.csv')) == 200
    assert len(_csv(target / 'break_even.csv')) == 540
    r.encode(result)


def test_order_signature_and_scope(tmp_path, monkeypatch):
    """Ephemeral key in a temporary directory, no actual tag, order, run or data release."""
    import subprocess

    configs = r.configurations()
    monkeypatch.setattr(r, 'ROOT', tmp_path)
    monkeypatch.setattr(r, 'source', lambda: 'synthetic')
    monkeypatch.setattr(r, 'git', lambda *args: 'test-tag')
    for rel in (r.WORKBOOK, 'data/splits/SHA256SUMS'):
        (tmp_path / rel).parent.mkdir(exist_ok=True, parents=True)
        (tmp_path / rel).write_text('test-only')
    monkeypatch.setattr(r, 'REFERENCE', tmp_path / 'reference')
    (tmp_path / 'reference').write_text('test')
    (tmp_path / 'reference_meta.json').write_text('test')
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'scripts').mkdir()
    for name in ('freeze', 'baselines'):
        (tmp_path / f'scripts/audit_p12b_{name}.py').write_text('pass')
    monkeypatch.setattr(r, 'configurations', lambda: configs)
    key = tmp_path / 'temp.key'
    pub = tmp_path / 'docs/p13-reviewer.pem'
    subprocess.run(
        ['openssl', 'genpkey', '-algorithm', 'EC', '-pkeyopt', 'ec_paramgen_curve:P-256', '-out', key],
        check=True,
    )
    subprocess.run(['openssl', 'pkey', '-in', key, '-pubout', '-out', pub], check=True)
    order = tmp_path / 'mock.json'
    target = tmp_path / 'mock'
    r.save(order, r.order_record('validate', target, {'runs': 'dummy'}, 'synthetic', configs))
    subprocess.run(
        ['openssl', 'dgst', '-sha256', '-sign', key, '-out', str(order) + '.sig', order], check=True
    )
    key.unlink()
    assert r.authorize(order, 'validate', target, {'runs': 'dummy'})[1] == 'synthetic'
    with pytest.raises(ValueError, match='order mismatch'):
        r.authorize(order, 'heldout', target, {'runs': 'dummy'})
    with pytest.raises(ValueError, match='order mismatch'):
        r.authorize(order, 'validate', tmp_path / 'elsewhere', {'runs': 'dummy'})
    order.write_text('changed')
    with pytest.raises(subprocess.CalledProcessError):
        r.authorize(order, 'validate', target, {'runs': 'dummy'})


def test_p14_inventory():
    import runpy

    module = runpy.run_path(str(r.ROOT / 'scripts/audit_p14_domain.py'))
    assert module['inventory']() == dict(
        geometry=710325,
        class4=143482,
        class1_to_3=566843,
        outside_candidate_domain=112130,
        inside_candidate_domain=454713,
    )
