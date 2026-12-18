"""Candidate full-V evidence adapter; no training, test splits or policy loading.

The independent manifest must be recorded by a future approved release workflow.
A digest is an integrity check, not authorization or proof of artifact origin.
"""
import csv
import hashlib
import json
from pathlib import Path

from .p12b_confirmatory import ENTRIES, SEEDS, select_on_validation
from .p12b_eval import join_saved_evaluation
from .p12b_analysis import summarize_rows

CHECKPOINTS = (10000, 50000, 200000)


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verify(path, expected):
    if _digest(path) != expected:
        raise ValueError(f'artifact digest mismatch: {path.name}')


def _typed(rows):
    for row in rows:
        r = dict(row)
        for name in ('raw_feasible', 'verified_feasible', 'reference_feasible', 'exact_match',
                     'abstained', 'code_safe', 'depth_ok'):
            value = r.get(name)
            if value not in (None, '', '0', '1', 0, 1):
                raise ValueError(f'invalid Boolean: {name}')
            r[name] = None if value in (None, '') else bool(int(value))
        for name in ('verified_mass', 'reference_mass', 'max_utilisation', 'calls',
                     'wall_seconds', 'steps', 'repair_calls'):
            value = r.get(name)
            r[name] = None if value in (None, '') else float(value)
        for name in list(r):
            if name.startswith('u_') and r[name] == '':
                r[name] = None
        yield r


def candidate_validation_matrix(root, runs_root, reference, manifest_path, manifest_sha256):
    """Join 40 complete runs, all 120 V checkpoints, against independent seals.

    No production CLI is exposed. Caller must not supply real policy evidence
    before approval. Selection is a candidate only; ties remain unresolved.
    """
    root, runs_root, reference, manifest_path = map(Path, (root, runs_root, reference, manifest_path))
    _verify(manifest_path, manifest_sha256)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('purpose') != 'synthetic':
        raise ValueError('candidate validation adapter accepts synthetic evidence only')
    expected = {(e, s) for e in ENTRIES for s in SEEDS}
    records = manifest['runs']
    keys = [(r['entry'], r['seed']) for r in records]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('incomplete or duplicate run matrix')
    _verify(reference, manifest['reference_sha256'])
    _verify(Path(str(reference) + '_meta.json'), manifest['reference_meta_sha256'])
    split = root / 'data/splits/val.csv'
    _verify(split, manifest['validation_sha256'])
    with split.open(newline='') as f:
        ids = [r['id'] for r in csv.DictReader(f)]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('invalid validation context IDs')
    summaries = []
    for record in records:
        entry, seed = record['entry'], record['seed']
        run = runs_root / entry / f'seed{seed}'
        meta_path = run / 'run_meta.json'
        _verify(meta_path, record['meta_sha256'])
        meta = json.loads(meta_path.read_text())
        if (meta['entry'], meta['seed']) != (entry, seed) or meta['status'] != 'complete':
            raise ValueError('run identity/status mismatch')
        if (meta['budget'] != 200000 or meta['budget_includes_eval'] is not False
                or meta['eval_repair'] is not True or meta['eval_contexts'] != 'val'
                or meta['config_sha256'] != record['config_sha256']
                or meta['commit'] != manifest['run_commit']):
            raise ValueError('run protocol mismatch')
        if [x['threshold'] for x in meta['checkpoints']] != list(CHECKPOINTS):
            raise ValueError('checkpoint schedule mismatch')
        for cp in CHECKPOINTS:
            _verify(run / f'checkpoint_{cp}.pt', record['checkpoint_sha256'][str(cp)])
            rows = list(_typed(join_saved_evaluation(run, cp, reference, root)))
            if [r['context_id'] for r in rows] != ids:
                raise ValueError('validation coverage mismatch')
            summaries.append(dict(split='V', entry=entry, seed=seed, checkpoint=cp,
                                  context_ids=ids, **summarize_rows(rows)))
    selection = select_on_validation([r for r in summaries if r['checkpoint'] == CHECKPOINTS[-1]],
                                     expected_ids=ids, entries=ENTRIES)
    return dict(status='synthetic_candidate_not_publication_evidence', summaries=summaries,
                selection=selection, input_sha256=manifest_sha256)
