"""Synthetic matrix integration; never read registered policy artifacts."""
import hashlib
import json

import pytest

from ub_rl import p12b_validation as v


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def matrix(tmp_path, monkeypatch):
    root = tmp_path / 'root'
    runs = tmp_path / 'runs'
    ref = tmp_path / 'ref.csv'
    mp = tmp_path / 'manifest.json'
    m = dict(purpose='synthetic', run_commit='synthetic', runs=[],
             reference_sha256=put(ref, 'reference'),
             reference_meta_sha256=put(tmp_path / 'ref.csv_meta.json', '{}'),
             validation_sha256=put(root / 'data/splits/val.csv', 'id\nx\n'))
    for entry in sorted(v.ENTRIES):
        for seed in sorted(v.SEEDS):
            run = runs / entry / f'seed{seed}'
            meta = dict(entry=entry, seed=seed, status='complete', budget=200000,
                        budget_includes_eval=False, eval_repair=True, eval_contexts='val',
                        config_sha256='fixture', commit='synthetic',
                        checkpoints=[dict(threshold=cp) for cp in v.CHECKPOINTS])
            m['runs'].append(dict(entry=entry, seed=seed, config_sha256='fixture',
                meta_sha256=put(run / 'run_meta.json', meta), checkpoint_sha256={
                    str(cp): put(run / f'checkpoint_{cp}.pt', 'not a real checkpoint') for cp in v.CHECKPOINTS}))
    def join(run, cp, reference, root):
        return [dict(context_id='x', raw_feasible='1', verified_feasible='1',
                     reference_feasible=1, exact_match=1, abstained='0', code_safe='1', depth_ok='1',
                     verified_mass='10', reference_mass='10', calls='1' if run.parent.name == 'f0_r1' else '2',
                     steps='1', repair_calls='0', wall_seconds='0.1')]
    monkeypatch.setattr(v, 'join_saved_evaluation', join)
    return root, runs, ref, mp, m


def test_full_matrix(matrix):
    root, runs, ref, mp, m = matrix
    r = v.candidate_validation_matrix(root, runs, ref, mp, put(mp, m))
    assert len(r['summaries']) == 120
    assert r['selection']['selected_entry'] == 'f0_r1'


@pytest.mark.parametrize('defect', ['missing', 'duplicate', 'checkpoint', 'metadata', 'purpose', 'manifest'])
def test_matrix_rejects_invalid_evidence(matrix, defect):
    root, runs, ref, mp, m = matrix
    if defect == 'missing':
        m['runs'].pop()
    elif defect == 'duplicate':
        m['runs'][-1] = m['runs'][0]
    elif defect == 'checkpoint':
        put(runs / 'f0_r1/seed0/checkpoint_10000.pt', 'changed')
    elif defect == 'metadata':
        put(runs / 'f0_r1/seed0/run_meta.json', '{}')
    elif defect == 'purpose':
        m['purpose'] = 'production'
    digest = put(mp, m)
    with pytest.raises(ValueError):
        v.candidate_validation_matrix(root, runs, ref, mp, 'bad' if defect == 'manifest' else digest)
