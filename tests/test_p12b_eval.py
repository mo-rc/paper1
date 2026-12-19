"""Synthetic evaluation and artifact integration tests; no registered test policy runs."""
import csv
import json
from pathlib import Path
import shutil
from dataclasses import asdict

import pytest

from ub_rl import harness
from ub_rl.baselines import CountingChecker
from ub_rl.checker import Checker
from ub_rl.context import Context
from ub_rl.p12b_eval import (WORKBOOK, catalogue_order_sha256, join_saved_evaluation,
                             write_rows)
from ub_rl.p12b_analysis import read_saved_rows, summarize_rows
from ub_rl.splits import sha256_file

ROOT = Path(__file__).resolve().parents[1]


class ToyPolicy:
    def greedy_act(self, env):
        return 0


@pytest.fixture
def artifacts(tmp_path, C, monkeypatch):
    root = tmp_path / 'root'
    for rel in (WORKBOOK, *(f'src/ub_rl/{name}.py' for name in
                           ('checker', 'context', 'config', 'catalogue', 'splits', 'p12b_eval'))):
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dest)
    split = root / 'data/splits/val.csv'
    split.parent.mkdir(parents=True)
    ids = ['synthetic-0', 'synthetic-1']
    write_rows(split, [{'id': x} for x in ids])
    labels = split.with_name('abstention_contexts.csv')
    write_rows(labels, [{'id': ids[1], 'set': 'val', 'status': 'abstain_depth'}])
    split.with_name('SHA256SUMS').write_text(f'{sha256_file(split)}  val.csv\n{sha256_file(labels)}  abstention_contexts.csv\n')
    contexts = [Context(6., 3., 2., 3.), Context(6., 3., 2., 3., depth_cap=100.)]
    checker = Checker(C)
    kc = CountingChecker(checker)
    cfg = harness.RunConfig.from_dict(dict(entry='f0_r1', seed=0, budget=100,
        checkpoints=[100], budget_includes_eval=False, eval_contexts='val',
        eval_repair=True, network={'hidden': [8], 'lr': .01}))
    run = tmp_path / 'run'
    run.mkdir()
    monkeypatch.setattr(harness, 'ROOT', root)
    monkeypatch.setattr(harness, '_resolve_eval_contexts', lambda cfg: contexts)
    counts = harness._evaluate(cfg, ToyPolicy(), harness.make_env(cfg.entry, kc), kc, run, 100, lambda record: None)
    assert kc.sections == counts['eval_calls'] + counts['repair_calls']
    assert counts['eval_calls'] == 2 and counts['verification_calls'] == 0
    detail = run / 'eval_details_100.csv'
    rows = read_saved_rows(detail)
    assert [r['context_id'] for r in rows] == ids
    assert rows[1]['abstained'] and rows[1]['code_safe'] is None
    assert rows[1]['raw_depth_ok'] is False
    assert rows[0]['verified_feasible'] and rows[0]['max_utilisation'] <= 1.000000001
    assert all(r['wall_seconds'] >= 0 for r in rows)
    assert sum(r['calls'] for r in rows) == kc.sections
    # Enumerate the synthetic contexts independently, never a registered split.
    opt = [checker.lightest_feasible_context(ctx) for ctx in contexts]
    assert opt[0] >= 0 and opt[1] == -1
    ref = tmp_path / 'enumeration.csv'
    write_rows(ref, [dict(id=id_, set='val', method='enumeration', status='feasible' if i >= 0 else 'abstain',
                         section_index=i, section_name=C.names[i] if i >= 0 else '',
                         mass_kg_m=float(C['m'][i]) if i >= 0 else '', verified=int(i >= 0))
                     for id_, i in zip(ids, opt)])
    source = {name + '.py': sha256_file(root / f'src/ub_rl/{name}.py') for name in
              ('checker', 'context', 'config', 'catalogue', 'splits', 'p12b_eval')}
    cfgdict = asdict(checker.cfg)
    refmeta = dict(status='complete', method='enumeration', split_file='data/splits/val.csv',
        split_sha256=sha256_file(split), catalogue_set='C', catalogue_rows=91, limit=None,
        catalogue_order='mass ascending, ties by smaller depth, then catalogue order (spec section 9)',
        result_sha256=sha256_file(ref), catalogue_sha256=sha256_file(root / WORKBOOK),
        environment_sha256=source['checker.py'], checker_config=cfgdict,
        file_sha256={f'src/ub_rl/{k}': v for k, v in source.items()}, n_rows=2, n_contexts=2,
        n_feasible=1, n_abstain=1)
    refmetapath = Path(str(ref) + '_meta.json')
    refmetapath.write_text(json.dumps(refmeta))
    meta = dict(status='complete', eval_contexts='val', eval_split_file='data/splits/val.csv',
        eval_split_sha256=sha256_file(split), checkpoints=[{'threshold': 100, 'training_calls': 100}],
        evaluation_artifact_sha256={p.name: sha256_file(p) for p in (detail, run / 'eval_100.csv')},
        catalogue_workbook_sha256=sha256_file(root / WORKBOOK), catalogue_rows=91, catalogue_set='C',
        catalogue_order_sha256=catalogue_order_sha256(C), checker_config=cfgdict,
        checker_sha256=source['checker.py'], evaluation_source_sha256=source,
        abstention_split_sha256=sha256_file(labels), entry='f0_r1', seed=0)
    (run / 'run_meta.json').write_text(json.dumps(meta))
    return root, run, ref


def test_record_and_join_then_summarize(artifacts, tmp_path):
    root, run, ref = artifacts
    joined = join_saved_evaluation(run, 100, ref, root)
    output = tmp_path / 'joined.csv'
    write_rows(output, joined)
    rows = read_saved_rows(output)
    summary = summarize_rows(rows)
    assert summary['verified_feasibility'] == 1.
    assert summary['all_context_verified_design_rate'] == .5
    assert summary['abstention_precision'] == summary['abstention_recall'] == 1.
    assert summary['n_abstain_depth'] == 1
    assert summary['output_code_safety'] == 1.
    assert summary['output_depth_compliance'] == 1.
    assert summary['gap_denominator'] == 1
    assert summary['n_verified_missing_gap'] == 0


@pytest.mark.parametrize('target', ['reference', 'sidecar', 'legacy', 'split', 'labels'])
def test_join_rejects_artifact_tampering(artifacts, target):
    root, run, ref = artifacts
    path = {'reference': ref, 'sidecar': run / 'eval_details_100.csv',
            'legacy': run / 'eval_100.csv', 'split': root / 'data/splits/val.csv',
            'labels': root / 'data/splits/abstention_contexts.csv'}[target]
    with path.open('a') as f:
        f.write('\n')
    with pytest.raises(ValueError, match='mismatch'):
        join_saved_evaluation(run, 100, ref, root)


def test_join_rejects_checker_config_mismatch(artifacts):
    root, run, ref = artifacts
    path = run / 'run_meta.json'
    meta = json.loads(path.read_text())
    meta['checker_config']['gamma_G'] = 1.0
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='reference provenance'):
        join_saved_evaluation(run, 100, ref, root)


def test_cli_groups_checkpoints_and_rejects_duplicate_contexts(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('analysis_cli', ROOT / 'scripts/p12b_analyze.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    row = dict(context_id='a', split='V', entry='f0_r1', seed=0,
        raw_feasible=1, verified_feasible=1, reference_feasible=1, verified_mass=100,
        reference_mass=100, exact_match=1, abstained=0, calls=1, wall_seconds=.01)
    source = tmp_path / 'rows.csv'
    write_rows(source, [dict(row, checkpoint=10000), dict(row, checkpoint=50000)])
    out = tmp_path / 'analysis'
    module.main([str(source), '--outdir', str(out)])
    with (out / 'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert [r['checkpoint'] for r in rows] == ['10000', '50000']
    reports = json.loads((out / 'seed_groups.json').read_text())
    assert len(reports) == 2 and not any(r['context_and_seed_complete'] for r in reports)
    with pytest.raises(ValueError, match='duplicate'):
        module.main([str(source), str(source), '--outdir', str(out)])


def test_verified_catalogue_reuses_parse_and_rechecks_bytes(tmp_path, monkeypatch):
    from ub_rl import p12b_eval as ev

    path = tmp_path / 'catalogue.xlsx'
    shutil.copyfile(ROOT / WORKBOOK, path)
    calls = []
    parse = ev.parse_workbook

    def counted(source):
        calls.append(source)
        return parse(source)

    monkeypatch.setattr(ev, 'parse_workbook', counted)
    first = ev.verified_catalogue(path)
    original = ev.catalogue_order_sha256(first)
    first['m'][0] = -1
    first.names[0] = 'changed'
    second = ev.verified_catalogue(path)
    assert len(second) == 91 and ev.catalogue_order_sha256(second) == original
    assert calls == [path.resolve()]
    with pytest.raises(ValueError, match='catalogue workbook mismatch'):
        ev.verified_catalogue(path, '0' * 64)
    with path.open('ab') as stream:
        stream.write(b'changed')
    for expected in (ev.EXPECTED_SHA256, sha256_file(path)):
        with pytest.raises(ValueError, match='catalogue workbook mismatch'):
            ev.verified_catalogue(path, expected)
    assert len(calls) == 1
