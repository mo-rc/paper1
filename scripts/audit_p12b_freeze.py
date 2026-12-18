"""Read-only P12b pre-freeze integrity audit; does not authorize or run P13.

Usage: python scripts/audit_p12b_freeze.py
       python scripts/audit_p12b_freeze.py --root /path/to/repo

No experiment/result CSV is parsed: split data is only SHA-256 checked, and
P12a artifacts are only hashed against their existing seal manifests.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ENTRIES = ("f0_r1", "f1_r1", "f2_r3", "f1_rc")
EXPECTED_CHECKPOINTS = [10000, 50000, 200000]
RC = {"lambda_init": 1.0, "eta": 0.01, "cadence": 100}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def inspect(root):
    """Return structured findings. Raises no exception for ordinary integrity failures."""
    root = Path(root)
    failures = []
    stats = {}

    def require(condition, message):
        if not condition:
            failures.append(message)

    def read(path):
        try:
            return path.read_bytes()
        except (OSError, ValueError) as exc:
            failures.append(f"unreadable {path.relative_to(root)}: {exc}")
            return None

    def jsonfile(path):
        raw = read(path)
        if raw is None:
            return None, None
        try:
            return json.loads(raw), raw
        except (ValueError, UnicodeError) as exc:
            failures.append(f"invalid JSON {path.relative_to(root)}: {exc}")
            return None, raw

    # Only hashes are read from sealed splits: never use these as observations.
    sums = read(root / 'data/splits/SHA256SUMS')
    split_hashes = {}
    if sums is not None:
        for line in sums.decode().splitlines():
            parts = line.split()
            if len(parts) != 2 or len(parts[0]) != 64 or Path(parts[1]).name != parts[1]:
                failures.append('malformed SHA256SUMS entry')
                continue
            expected, name = parts
            require(name not in split_hashes, f'duplicate split seal: {name}')
            split_hashes[name] = expected
            raw = read(root / 'data/splits' / name)
            if raw is not None:
                require(digest(raw) == expected, f'split seal mismatch: {name}')
    require(all(name in split_hashes for name in ('train.csv', 'val.csv', *(f'test_t{i}.csv' for i in range(1, 6)))),
            'missing registered train/val/test split seals')
    stats['split_seals'] = len(split_hashes)

    manifest, manifest_raw = jsonfile(root / 'results/p12a/manifest.json')
    trigger, trigger_raw = jsonfile(root / 'results/p12a/trigger.json')
    required_selection = ('f0_r1', 'f1_r1', 'f2_r3')
    if trigger is not None:
        require(trigger.get('eval_split_sha256') == split_hashes.get('val.csv'),
                'R-C trigger validation split hash differs from frozen seal')
        require(trigger.get('pilot_seeds') == [0, 1, 2], 'R-C trigger pilot seeds are not 0,1,2')
        require(trigger.get('threshold') == 0.99, 'R-C trigger threshold differs from A7')
        reached = trigger.get('entries_reaching_bar', {})
        require(all(reached.get(e) is False for e in required_selection),
                'stored R-C trigger conclusion needs review')
        require(trigger.get('run_rc') is True, 'this P12b candidate matrix expects fired R-C trigger')

    records = []
    ledger_path = root / 'paper/tables/p12b_frozen_configs.csv'
    try:
        with ledger_path.open(newline='') as fh:
            records = list(csv.DictReader(fh))
    except (OSError, csv.Error) as exc:
        failures.append(f'unreadable candidate ledger: {exc}')
    counts = Counter(r.get('entry') for r in records)
    require(len(records) == 40 and counts == Counter({e: 10 for e in EXPECTED_ENTRIES}),
            'expected 40 P12b candidates: ten per entry')
    require(len({(r.get('entry'), r.get('seed')) for r in records}) == len(records),
            'candidate ledger has duplicate entry/seed')
    paths = set()
    if manifest is not None and trigger is not None and manifest_raw is not None and trigger_raw is not None:
        selection = manifest.get('selection', {})
        for row in records:
            label = f"{row.get('entry')}/seed{row.get('seed')}"
            try:
                entry = row['entry']
                seed = int(row['seed'])
                require(0 <= seed <= 9, f'{label}: seed outside 0-9')
                source_entry = 'f1_r1' if entry == 'f1_rc' else entry
                selected = selection[source_entry]
                run_id = selected['selected_config_id']
                source_run = manifest['runs'][run_id]
                require(selected['selected_slot'] == 1 and source_run['slot'] == 1,
                        f'{label}: selected slot not 1')
                require(row['source_run'] == run_id and int(row['source_slot']) == 1,
                        f'{label}: source provenance differs from P12a selection')
                if entry == 'f1_rc':
                    require(trigger['selected_f1_config_id'] == run_id and
                            trigger['selected_f1_slot'] == 1,
                            f'{label}: R-C trigger does not match selected F1')
                hpkey = source_entry.split('_')[0]
                source_hp = {'network': source_run['config']['network'],
                             hpkey: source_run['config'][hpkey]}
                if entry == 'f1_rc':
                    source_hp['rc'] = RC
                deployed_hp = json.loads(canonical_json(source_hp))
                if entry in ('f1_r1', 'f1_rc'):
                    deployed_hp['f1']['beta_anneal_steps'] = 200000
                src_text = canonical_json(source_hp)
                deployed_text = canonical_json(deployed_hp)
                require(row['source_hyperparameters_json'] == src_text and
                        row['source_hyperparameters_sha256'] == digest(src_text.encode()),
                        f'{label}: source hyperparameter provenance mismatch')
                require(row['hyperparameters_json'] == deployed_text and
                        row['hyperparameters_sha256'] == digest(deployed_text.encode()),
                        f'{label}: deployed hyperparameters mismatch')
                require(row['manifest_sha256'] == digest(manifest_raw) and
                        row['trigger_sha256'] == digest(trigger_raw),
                        f'{label}: manifest/trigger provenance hash mismatch')
                relpath = Path(row['config_path'])
                require(not relpath.is_absolute() and '..' not in relpath.parts and
                        relpath.parts[:2] == ('configs', 'p12b'),
                        f'{label}: candidate path outside configs/p12b')
                if relpath.is_absolute() or '..' in relpath.parts:
                    continue
                paths.add(str(relpath))
                config, raw = jsonfile(root / relpath)
                if config is None:
                    continue
                require(row['config_sha256'] == digest(canonical_json(config).encode()),
                        f'{label}: config SHA-256 mismatch')
                expected = {'entry': entry, 'seed': seed, 'budget': 200000,
                            'checkpoints': EXPECTED_CHECKPOINTS,
                            'budget_includes_eval': False, 'eval_contexts': 'val',
                            'eval_repair': True, 'provisional': True, **deployed_hp}
                require(config == expected, f'{label}: candidate configuration differs from freeze plan')
                require(row['budget'] == '200000' and row['checkpoints'] == '10000;50000;200000' and
                        row['eval_contexts'] == 'val' and row['eval_repair'] == 'True' and
                        row['budget_includes_eval'] == 'False',
                        f'{label}: ledger run-level fields differ from configuration')
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                failures.append(f'{label}: malformed candidate metadata: {exc}')
    actual_paths = {str(p.relative_to(root)) for p in (root / 'configs/p12b').glob('*.json')}
    require(paths == actual_paths, 'candidate config files do not match ledger set')
    stats['candidate_configs'] = len(records)

    # P12a source artifacts are checked without loading their result/eval contents.
    seals = list((root / 'results/p12a').glob('**/p12a_artifacts.json'))
    pilot_count = sum(p.relative_to(root / 'results/p12a').parts[0] == 'pilot' for p in seals)
    tune_count = sum(p.relative_to(root / 'results/p12a').parts[0] == 'tune' for p in seals)
    require(pilot_count == 9 and tune_count == 36,
            'expected 9 pilot and 36 tuning artifact seals')
    artifact_count = 0
    for seal in seals:
        metadata, _ = jsonfile(seal)
        if metadata is None:
            continue
        require(metadata.get('status') == 'complete', f'{seal}: source run not complete')
        require(metadata.get('eval_split_sha256') == split_hashes.get('val.csv'),
                f'{seal}: source eval split hash mismatch')
        for name, expected_hash in metadata.get('artifacts', {}).items():
            if Path(name).name != name:
                failures.append(f'{seal}: unsafe artifact name')
                continue
            data = read(seal.parent / name)
            artifact_count += 1
            if data is not None:
                require(digest(data) == expected_hash, f'{seal}: artifact seal mismatch: {name}')
    require(artifact_count == 180, 'expected 180 sealed P12a artifacts')
    stats['source_runs'] = len(seals)
    stats['sealed_artifacts'] = artifact_count
    return {'status': 'PASS' if not failures else 'NEEDS FIX',
            'counts': stats, 'errors': failures,
            'note': 'Integrity only; P12b amendment remains pending review and no P13 run is authorized.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    report = inspect(args.root)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
