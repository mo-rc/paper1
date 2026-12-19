"""Read-only pre-freeze baseline audit. Never parse held-out result rows or run a model.

The committed snapshots anchor CSV hashes. JSON cost ledgers and metadata are
checked for consistency, not treated as independently authenticated artifacts.
PASS means integrity/consistency, not P2 eligibility or P13 authorization.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TESTS = [f'test_t{i}' for i in range(1, 6)]
SPLITS1 = ['reference', *TESTS, 'train', 'v12_substudy', 'val']
EXPECTED = {
    1: {f'{method}_{split}.csv': (method, split)
        for method in ('enumeration', 'heuristic', 'ordered_scan', 'random')
        for split in SPLITS1},
    2: {**{f'ga_{split}.csv': ('ga', split) for split in ['reference', *TESTS]},
        **{f'mlp_{split}.csv': ('mlp', split) for split in TESTS},
        **{f'ref_{split}.csv': ('ref', split) for split in ['reference', *TESTS, 'val']},
        'ga_tune.csv': ('ga_tune', 'val'), 'mlp_tune.csv': ('mlp_tune', 'val')},
}
CATALOGUE = 'data/raw/UB-secpropsdimsprops-EC3UKNA-UK-10-16-2026.xlsx'
# Snapshots independently blob-checked against review 3166978, before editing.
SNAPSHOT_SHA256 = {
    1: '1fe0f5330289656eefa895c725d1d4b6e99157a74d7367d3d7714396a7f73874',
    2: '6612d3a3754c95b7a73a181cee908457abdb276f3d723248fd843dd4a62bc0ea',
}
COMMON_SOURCES = {f'src/ub_rl/{name}.py' for name in
                  ('checker', 'context', 'config', 'splits', 'catalogue', 'baselines', 'runstore')}
SOURCES = {1: COMMON_SOURCES | {'scripts/run_baselines1.py'},
           2: COMMON_SOURCES | {'scripts/run_baselines2.py', 'src/ub_rl/baselines2.py',
                                'src/ub_rl/mlp_baseline.py'}}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def snapshot_seals(path, stage):
    result = {}
    for line in Path(path).read_text().splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  (\S+)', line)
        if not match:
            continue
        sha, name = match.groups()
        prefix = f'results/baselines{stage}/'
        if name.startswith(prefix):
            name = name[len(prefix):]
        check(name in EXPECTED[stage] and name not in result,
              f'unknown or duplicate baseline seal: {name}')
        result[name] = sha
    check(set(result) == set(EXPECTED[stage]), f'incomplete baselines{stage} snapshot')
    return result


def audit(root):
    root = Path(root)
    errors, warnings = [], []
    counts = {f'baselines{i}_csv_verified': 0 for i in EXPECTED}
    dirty_stages = set()
    cache = {}

    def sha(rel):
        if rel not in cache:
            cache[rel] = digest(root / rel)
        return cache[rel]

    def metadata(path, method, split, stage):
        m = read_json(path)
        check(m['status'] == 'complete' and m['method'] == method and m['limit'] is None,
              f'{path.name}: incomplete/wrong method')
        split_file = f'data/splits/{split}.csv'
        check(m['split_file'] == split_file and m['split_sha256'] == sha(split_file),
              f'{path.name}: split mismatch')
        check(m['catalogue_set'] == 'C' and m['catalogue_rows'] == 91
              and m['catalogue_sha256'] == sha(CATALOGUE), f'{path.name}: catalogue mismatch')
        # Source filenames are limited to the known source locations. Metadata
        # does not independently prove a historical working tree was clean.
        sources = m['file_sha256']
        check(isinstance(sources, dict) and set(sources) == SOURCES[stage],
              f'{path.name}: incomplete source ledger')
        check(m['environment_file'] == 'src/ub_rl/checker.py'
              and m['environment_sha256'] == sources['src/ub_rl/checker.py'],
              f'{path.name}: environment mismatch')
        for rel, expected in sources.items():
            check(re.fullmatch(r'(?:src/ub_rl|scripts)/[A-Za-z0-9_]+\.py', rel) is not None,
                  f'{path.name}: unexpected source path')
            check(sha(rel) == expected, f'{path.name}: source mismatch: {rel}')
        return m

    for stage, expected_files in EXPECTED.items():
        try:
            snapshot = root / f'paper/tables/baselines{stage}_run_output.txt'
            check(digest(snapshot) == SNAPSHOT_SHA256[stage], f'baselines{stage}: snapshot digest mismatch')
            seals = snapshot_seals(snapshot, stage)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
            continue
        for name, (method, split) in sorted(expected_files.items()):
            try:
                path = root / f'results/baselines{stage}' / name
                check(digest(path) == seals[name], f'{name}: snapshot digest mismatch')
                m = metadata(Path(str(path) + '_meta.json'), method, split, stage)
                check(m['result_sha256'] == seals[name], f'{name}: sidecar digest mismatch')
                if m.get('working_tree_dirty') is not False:
                    dirty_stages.add(stage)
                counts[f'baselines{stage}_csv_verified'] += 1
            except (OSError, KeyError, TypeError, ValueError) as exc:
                errors.append(str(exc))
    for stage in sorted(dirty_stages):
        warnings.append(f'baselines{stage}: historical metadata reports dirty or unknown working tree; '
                        'recorded source hashes checked, not proof of clean historical provenance')

    ledger = None
    if counts['baselines2_csv_verified'] == len(EXPECTED[2]):
        try:
            base = root / 'results/baselines2'
            labels_path = base / 'mlp_labels.json'
            lab = read_json(labels_path)
            meta = metadata(base / 'mlp_labels.json_meta.json', 'mlp_labels', 'train', 2)
            count, skipped = lab['n_labels'], lab['n_skipped_no_feasible_ref']
            check(type(count) is int and count == 2197 and type(skipped) is int and skipped >= 0,
                  'unexpected MLP label/skip count')
            ranks, ids = lab['labels'], lab['context_ids']
            check(len(ranks) == len(ids) == len(set(ids)) == count
                  and all(type(r) is int and 0 <= r < 91 for r in ranks), 'invalid MLP label ledger')
            check(meta['n_labels'] == meta['n_contexts'] == meta['n_feasible'] == count
                  and meta['n_abstain'] == skipped, 'MLP label metadata mismatch')
            full = (count + skipped) * 91
            scan = sum(r + 1 for r in ranks) + skipped * 91
            check(lab['cost_full_enumeration_calls'] == full and lab['cost_ordered_scan_calls'] == scan,
                  'MLP label cost arithmetic mismatch')
            # V-only CSV, read only the two counted-cost columns and row count.
            with (base / 'mlp_tune.csv').open(newline='') as f:
                tune_rows = list(csv.DictReader(f))
            check(len(tune_rows) == 12000 and all(r['set'] == 'val' for r in tune_rows),
                  'MLP tuning coverage mismatch')
            pairs = [(int(r['calls']), int(r['verification_calls'])) for r in tune_rows]
            check(all(a >= 0 and b in (0, 1) for a, b in pairs), 'invalid MLP tuning counters')
            tuning = sum(a + b for a, b in pairs)
            tm = read_json(base / 'mlp_tune.csv_meta.json')
            # Only the cost fields are used from the historical summary.
            summary_path = base / 'run_summary.json'
            sm = read_json(summary_path)['mlp']
            check(tm['tuning_calls_verification_and_repair'] == tuning ==
                  sm['tuning_calls_verification_and_repair'] and sm['labels'] == lab,
                  'MLP cost summary mismatch')
            ledger = {'nominal_rl_training_calls': 200000, 'usable_labels': count,
                      'skipped_infeasible': skipped, 'full_enumeration_label_calls': full,
                      'ordered_scan_label_calls': scan, 'tuning_calls': tuning,
                      'full_label_plus_tuning': full + tuning, 'scan_label_plus_tuning': scan + tuning,
                      'labels_sha256_observed': digest(labels_path),
                      'summary_sha256_observed': digest(summary_path),
                      'label_call_delta_vs_rl': full - 200000,
                      'matched_calls_verified': False,
                      'p2_match_status': 'unavailable_unmatched_cost'}
            warnings.append('MLP label/summary JSON and sidecar provenance are internally consistent only; '
                            'no independent historical JSON seals supplied. Observed hashes are not authorization.')
        except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
            errors.append(str(exc))
    return {'status': 'PASS' if not errors else 'NEEDS FIX', 'counts': counts,
            'mlp_cost_ledger': ledger, 'warnings': warnings, 'errors': errors,
            'production_authorized': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    a = p.parse_args()
    report = audit(a.root)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
