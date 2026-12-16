"""Synthetic-only checks for the read-only P12b integrity auditor."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


auditor = _load('audit_p12b_freeze')
preparer = _load('prepare_p12b_freeze')


def _fixture(root):
    split_dir = root / 'data/splits'
    split_dir.mkdir(parents=True)
    splitnames = ['train.csv', 'val.csv'] + [f'test_t{i}.csv' for i in range(1, 6)] + [
        'v12_substudy.csv', 'reference.csv', 'heldout_cells.csv', 'abstention_contexts.csv']
    seals = []
    for filename in splitnames:
        payload = (f'synthetic fixture {filename}\n').encode()
        (split_dir / filename).write_bytes(payload)
        seals.append(f'{auditor.digest(payload)}  {filename}')
    (split_dir / 'SHA256SUMS').write_text('\n'.join(seals) + '\n')
    manifest = {'selection': {}, 'runs': {}}
    for entry in ('f0_r1', 'f1_r1', 'f2_r3'):
        run_id = f'tune/{entry}/cfg01'
        key = entry.split('_')[0]
        hp = {'network': {'hidden': [8], 'lr': .001},
              key: ({'beta_anneal_steps': 3000, 'n': 2} if key == 'f1'
                    else {'batch_size': 8})}
        manifest['selection'][entry] = {'selected_config_id': run_id, 'selected_slot': 1}
        manifest['runs'][run_id] = {'slot': 1, 'config': hp}
    trigger = {'run_rc': True, 'pilot_seeds': [0, 1, 2], 'threshold': 0.99,
               'entries_reaching_bar': {e: False for e in manifest['selection']},
               'eval_split_sha256': auditor.digest((split_dir / 'val.csv').read_bytes()),
               'selected_f1_config_id': 'tune/f1_r1/cfg01', 'selected_f1_slot': 1}
    resultdir = root / 'results/p12a'
    resultdir.mkdir(parents=True)
    (resultdir / 'manifest.json').write_text(json.dumps(manifest))
    (resultdir / 'trigger.json').write_text(json.dumps(trigger))
    preparer.prepare(root)
    for subdir, n in (('pilot', 9), ('tune', 36)):
        for i in range(n):
            directory = resultdir / subdir / f'run{i:02}'
            directory.mkdir(parents=True)
            artifacts = {}
            for name in ('checkpoint.pt', 'eval.csv', 'run.jsonl', 'run_meta.json'):
                raw = f'synthetic {subdir} {i} {name}'.encode()
                (directory / name).write_bytes(raw)
                artifacts[name] = auditor.digest(raw)
            (directory / 'p12a_artifacts.json').write_text(json.dumps({
                'status': 'complete', 'eval_split_sha256': trigger['eval_split_sha256'],
                'artifacts': artifacts}))


def test_complete_synthetic_freeze_audit(tmp_path):
    _fixture(tmp_path)
    result = auditor.inspect(tmp_path)
    assert result['status'] == 'PASS', result['errors']
    assert result['counts'] == {'split_seals': 11, 'candidate_configs': 40,
                                'source_runs': 45, 'sealed_artifacts': 180}


@pytest.mark.parametrize('damaged', ['config', 'split', 'artifact', 'trigger'])
def test_freeze_audit_detects_tampering(tmp_path, damaged):
    _fixture(tmp_path)
    if damaged == 'config':
        file = tmp_path / 'configs/p12b/f1_rc_seed0.json'
        data = json.loads(file.read_text())
        data['rc']['eta'] = 0.99
        file.write_text(json.dumps(data))
    elif damaged == 'split':
        (tmp_path / 'data/splits/train.csv').write_text('tampered')
    elif damaged == 'artifact':
        (tmp_path / 'results/p12a/pilot/run00/eval.csv').write_text('tampered')
    elif damaged == 'trigger':
        file = tmp_path / 'results/p12a/trigger.json'
        data = json.loads(file.read_text())
        data['selected_f1_slot'] = 2
        file.write_text(json.dumps(data))
    result = auditor.inspect(tmp_path)
    assert result['status'] == 'NEEDS FIX'
    assert result['errors']
