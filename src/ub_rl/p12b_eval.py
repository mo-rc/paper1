"""Record already-counted evaluation checks and join sealed reference artifacts.

No policy or checker is invoked by the offline join. Reference data are never
passed to a policy or training environment.
"""
from copy import deepcopy
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from .checker import CHECKS
from .catalogue import EXPECTED_SHA256, parse_workbook
from .splits import sha256_file


WORKBOOK = 'data/raw/UB-secpropsdimsprops-EC3UKNA-UK-10-16-2026.xlsx'


@lru_cache(maxsize=1)
def _ordered_catalogue(path):
    # parse_workbook also verifies the pinned digest on a cache miss.
    return parse_workbook(path)[0].mass_ordered(False)


def verified_catalogue(path, expected=EXPECTED_SHA256):
    """Reuse only the pinned workbook. Never share mutable arrays between runs."""
    path = Path(path).resolve()
    if sha256_file(path) != EXPECTED_SHA256 or expected != EXPECTED_SHA256:
        raise ValueError('catalogue workbook mismatch')
    return deepcopy(_ordered_catalogue(path))


def catalogue_order_sha256(cat):
    # Include identity, mass and original workbook row; not a new engineering calculation.
    rows = list(zip(cat.names, map(float, cat['m']), map(int, cat.rows)))
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


class EvaluationRecorder:
    """Transparent proxy for the evaluation environment's counted checker."""
    def __init__(self, kc):
        self.kc = kc
        self.records = {}

    def __len__(self):
        return len(self.kc)

    def __getattr__(self, name):
        return getattr(self.kc, name)

    def evaluate_context(self, ctx, idx):
        result = self.kc.evaluate_context(ctx, idx)
        for j, i in enumerate(idx):
            u = [float(x) for x in result['U'][j]]
            top = max(u)
            cls = int(result['section_class'][j])
            self.records[int(i)] = {
                'mass': float(self.mass[i]), 'feasible': int(result['feasible'][j]),
                'code_safe': int(result['feasible_code'][j]), 'depth_ok': int(result['depth_ok'][j]),
                'max_utilisation': top,
                'governing_check': 'class4' if cls == 4 else CHECKS[next(k for k, v in enumerate(u) if v >= top - 1e-12)],
                **{'u_' + k: v for k, v in zip(CHECKS, u)},
            }
        return result

    def row(self, index, context_id, output, repaired, calls, repair_calls, steps, seconds):
        raw = self.records[output]
        final = self.records[repaired] if repaired >= 0 else None
        return {'index': index, 'context_id': context_id, 'output_index': output,
                'final_index': repaired, 'raw_feasible': raw['feasible'],
                'verified_feasible': int(final is not None and final['feasible']),
                'verified_mass': final['mass'] if final and final['feasible'] else None,
                'abstained': int(final is None), 'calls': calls + repair_calls,
                'rollout_calls': calls, 'repair_calls': repair_calls, 'steps': steps,
                'wall_seconds': seconds,
                **{k: (final[k] if final else None) for k in ('code_safe', 'depth_ok', 'max_utilisation', 'governing_check', *('u_' + k for k in CHECKS))},
                **{'raw_' + k: v for k, v in raw.items() if k != 'feasible'}}


def write_rows(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def join_saved_evaluation(run_dir, checkpoint, reference, root):
    """Join a complete named validation checkpoint to its sealed enumeration.

    Fail closed on missing or inconsistent provenance. This interface is limited
    to V; held-out policy evaluation requires its own approved workflow.
    """
    run_dir, reference, root = map(Path, (run_dir, reference, root))
    meta = json.loads((run_dir / 'run_meta.json').read_text())
    refmeta = json.loads(Path(str(reference) + '_meta.json').read_text())
    path = run_dir / f'eval_details_{checkpoint}.csv'
    legacy = run_dir / f'eval_{checkpoint}.csv'
    split = root / 'data/splits/val.csv'
    expected = sha256_file(split)
    seals = {name: digest for digest, name in (line.split() for line in
             (root / 'data/splits/SHA256SUMS').read_text().splitlines())}
    if seals['val.csv'] != expected:
        raise ValueError('validation split seal mismatch')
    if (meta['status'] != 'complete' or meta['eval_contexts'] != 'val'
            or meta['eval_split_sha256'] != expected
            or checkpoint not in [x['threshold'] for x in meta['checkpoints'] if x['training_calls'] != 'skipped']
            or meta['evaluation_artifact_sha256'][path.name] != sha256_file(path)
            or meta['evaluation_artifact_sha256'][legacy.name] != sha256_file(legacy)):
        raise ValueError('evaluation provenance mismatch')
    if (refmeta['status'] != 'complete' or refmeta['method'] != 'enumeration'
            or refmeta['split_sha256'] != expected or refmeta['catalogue_set'] != 'C'
            or refmeta['catalogue_rows'] != 91 or refmeta['limit'] is not None
            or refmeta['catalogue_order'] != 'mass ascending, ties by smaller depth, then catalogue order (spec section 9)'
            or refmeta['split_file'] != 'data/splits/val.csv'
            or meta['eval_split_file'] != 'data/splits/val.csv'
            or refmeta['result_sha256'] != sha256_file(reference)
            or refmeta['catalogue_sha256'] != meta['catalogue_workbook_sha256']
            or refmeta['environment_sha256'] != meta['checker_sha256']
            or refmeta['checker_config'] != meta['checker_config']
            or meta['catalogue_rows'] != 91):
        raise ValueError('reference provenance mismatch')
    for name in ('checker', 'context', 'config', 'catalogue', 'splits'):
        rel = f'src/ub_rl/{name}.py'
        if refmeta['file_sha256'][rel] != sha256_file(root / rel) or meta['evaluation_source_sha256'][name + '.py'] != refmeta['file_sha256'][rel]:
            raise ValueError(f'reference source mismatch: {rel}')
    if meta['evaluation_source_sha256']['p12b_eval.py'] != sha256_file(root / 'src/ub_rl/p12b_eval.py'):
        raise ValueError('evaluation schema source mismatch')
    cat = verified_catalogue(root / WORKBOOK, refmeta['catalogue_sha256'])
    if meta['catalogue_set'] != 'C' or meta['catalogue_order_sha256'] != catalogue_order_sha256(cat):
        raise ValueError('evaluation catalogue ordering mismatch')
    ids = [r['id'] for r in _csv(split)]
    rows, refs, old = _csv(path), _csv(reference), _csv(legacy)
    if ([r['context_id'] for r in rows] != ids or [r['id'] for r in refs] != ids
            or len(old) != len(ids) or len(set(ids)) != len(ids)
            or refmeta['n_rows'] != len(ids) or refmeta['n_contexts'] != len(ids)):
        raise ValueError('context coverage or ordering mismatch')
    abstention_path = root / 'data/splits/abstention_contexts.csv'
    if not meta['abstention_split_sha256'] == sha256_file(abstention_path) == seals['abstention_contexts.csv']:
        raise ValueError('abstention labels mismatch')
    reason_rows = [r for r in _csv(abstention_path) if r['set'] == 'val']
    reasons = {r['id']: r['status'] for r in reason_rows}
    if len(reasons) != len(reason_rows) or not set(reasons) <= set(ids) or not set(reasons.values()) <= {'abstain_code', 'abstain_depth'}:
        raise ValueError('invalid reference abstention labels')
    if refmeta['n_feasible'] != len(ids) - len(reasons) or refmeta['n_abstain'] != len(reasons):
        raise ValueError('reference counts mismatch')
    for i, (row, ref, prev) in enumerate(zip(rows, refs, old)):
        if (int(row['index']) != i or int(prev['index']) != i
                or any(int(row[k]) != int(prev[v]) for k, v in
                       [('output_index','output'), ('final_index','repaired'), ('raw_feasible','feasible'), ('repair_calls','repair_calls'), ('rollout_calls','calls'), ('steps','steps')])
                or int(row['calls']) != int(prev['calls']) + int(prev['repair_calls'])):
            raise ValueError('evaluation sidecar disagrees with counted rollout')
        feasible = ref['status'] == 'feasible'
        if (ref['status'] not in ('feasible', 'abstain') or ref['method'] != 'enumeration'
                or ref['set'] != 'val' or feasible == (ids[i] in reasons)
                or (not feasible and (int(row['verified_feasible']) or int(row['raw_feasible'])))):
            raise ValueError('reference feasibility mismatch')
        if (int(row['verified_feasible']) not in (0, 1) or int(row['raw_feasible']) not in (0, 1)
                or int(row['abstained']) != int(int(row['final_index']) == -1)
                or (int(row['verified_feasible']) and (row['code_safe'] != '1' or row['depth_ok'] != '1'))):
            raise ValueError('invalid final outcome')
        raw_idx, final_idx = int(row['output_index']), int(row['final_index'])
        if not 0 <= raw_idx < len(cat) or not -1 <= final_idx < len(cat):
            raise ValueError('output section index outside C')
        if not math.isclose(float(row['raw_mass']), float(cat['m'][raw_idx]), abs_tol=1e-8):
            raise ValueError('raw output mass mismatch')
        if int(row['verified_feasible']) and (final_idx < 0 or not math.isclose(float(row['verified_mass']), float(cat['m'][final_idx]), abs_tol=1e-8)):
            raise ValueError('verified output mass mismatch')
        if feasible:
            mass = float(ref['mass_kg_m'])
            opt = int(ref['section_index'])
            if (not math.isfinite(mass) or mass <= 0 or ref['verified'] != '1'
                    or not 0 <= opt < len(cat) or ref['section_name'] != cat.names[opt]
                    or not math.isclose(mass, float(cat['m'][opt]), abs_tol=1e-8)):
                raise ValueError('invalid optimum')
            if int(row['verified_feasible']) and float(row['verified_mass']) < mass - 1e-8:
                raise ValueError('output lighter than exact optimum')
        elif int(ref['section_index']) != -1 or ref['mass_kg_m']:
            raise ValueError('invalid reference abstention')
        row.update(split='V', entry=meta['entry'], seed=meta['seed'], checkpoint=checkpoint,
                   reference_feasible=int(feasible), reference_mass=ref['mass_kg_m'] if feasible else None,
                   exact_match=int(bool(int(row['verified_feasible'])) and final_idx == int(ref['section_index'])) if feasible else None,
                   reference_abstention_reason=reasons.get(ids[i]),
                   reference_sha256=refmeta['result_sha256'], split_sha256=expected,
                   evaluation_sha256=meta['evaluation_artifact_sha256'][path.name])
    return rows
