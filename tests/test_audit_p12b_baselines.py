"""Synthetic-only tests for baseline provenance and cost bookkeeping."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('audit_p12b_baselines',
    Path(__file__).resolve().parents[1] / 'scripts/audit_p12b_baselines.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def put(root, rel, data):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return a.digest(path)


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    root = tmp_path
    catalogue = put(root, a.CATALOGUE, 'synthetic catalogue')
    split_hashes = {s: put(root, f'data/splits/{s}.csv', 'synthetic split ' + s)
                    for s in a.SPLITS1}
    source_hashes = {s: put(root, s, 'synthetic source ' + s)
                     for s in set.union(*a.SOURCES.values())}
    snapshot_hashes = {}
    def meta(stage, method, split):
        return dict(status='complete', method=method, limit=None,
                    split_file=f'data/splits/{split}.csv', split_sha256=split_hashes[split],
                    catalogue_set='C', catalogue_rows=91, catalogue_sha256=catalogue,
                    environment_file='src/ub_rl/checker.py',
                    environment_sha256=source_hashes['src/ub_rl/checker.py'],
                    file_sha256={s: source_hashes[s] for s in a.SOURCES[stage]},
                    working_tree_dirty=stage == 2)
    for stage, files in a.EXPECTED.items():
        lines = []
        for name, (method, split) in files.items():
            rel = f'results/baselines{stage}/{name}'
            # Intentionally not CSV for every held-out file. The audit must hash only.
            if name == 'mlp_tune.csv':
                content = 'set,calls,verification_calls\n' + 'val,2,1\n' * 12000
            else:
                content = 'opaque fixture ' + name
            sha = put(root, rel, content)
            m = dict(meta(stage, method, split), result_sha256=sha)
            if name == 'mlp_tune.csv':
                m['tuning_calls_verification_and_repair'] = 36000
            put(root, rel + '_meta.json', m)
            lines.append(f'{sha}  ' + (rel if stage == 1 else name))
        snapshot_hashes[stage] = put(root, f'paper/tables/baselines{stage}_run_output.txt', '\n'.join(lines)+'\n')
    monkeypatch.setattr(a, 'SNAPSHOT_SHA256', snapshot_hashes)
    lab = dict(n_labels=2197, n_skipped_no_feasible_ref=2, labels=[0]*2197,
               context_ids=[str(i) for i in range(2197)],
               cost_full_enumeration_calls=2199*91, cost_ordered_scan_calls=2197+2*91)
    put(root, 'results/baselines2/mlp_labels.json', lab)
    put(root, 'results/baselines2/mlp_labels.json_meta.json',
        dict(meta(2, 'mlp_labels', 'train'), n_labels=2197, n_contexts=2197, n_feasible=2197, n_abstain=2))
    put(root, 'results/baselines2/run_summary.json',
        {'mlp': {'labels': lab, 'tuning_calls_verification_and_repair': 36000}})
    return root


def test_audit_and_no_production_authorization(evidence):
    r = a.audit(evidence)
    assert r['status'] == 'PASS', r['errors']
    assert r['counts'] == {'baselines1_csv_verified': 36, 'baselines2_csv_verified': 20}
    assert r['production_authorized'] is False
    assert r['mlp_cost_ledger']['full_enumeration_label_calls'] == 2199*91
    assert r['mlp_cost_ledger']['tuning_calls'] == 36000
    ledger = r['mlp_cost_ledger']
    assert ledger['p2_match_status'] == 'unavailable_unmatched_cost'
    assert ledger['matched_calls_verified'] is False
    assert ledger['label_call_delta_vs_rl'] == 2199 * 91 - 200000
    assert len(r['warnings']) == 2


@pytest.mark.parametrize('defect', ['result', 'snapshot', 'sidecar', 'source', 'label_cost', 'summary'])
def test_audit_rejects_changes(evidence, defect):
    root = evidence
    if defect == 'result':
        put(root, 'results/baselines2/ga_test_t1.csv', 'tampered')
    elif defect == 'snapshot':
        put(root, 'paper/tables/baselines2_run_output.txt', 'tampered')
    elif defect == 'sidecar':
        p = root / 'results/baselines2/ga_test_t1.csv_meta.json'
        m = json.loads(p.read_text()); m['result_sha256'] = 'bad'; p.write_text(json.dumps(m))
    elif defect == 'source':
        put(root, 'src/ub_rl/checker.py', 'tampered')
    elif defect == 'label_cost':
        p = root / 'results/baselines2/mlp_labels.json'
        m = json.loads(p.read_text()); m['cost_full_enumeration_calls'] = 200000; p.write_text(json.dumps(m))
    else:
        p = root / 'results/baselines2/run_summary.json'
        m = json.loads(p.read_text()); m['mlp']['tuning_calls_verification_and_repair'] = 1; p.write_text(json.dumps(m))
    r = a.audit(root)
    assert r['status'] == 'NEEDS FIX'
    assert r['errors'] and not r['production_authorized']
