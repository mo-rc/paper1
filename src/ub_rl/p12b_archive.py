"""Offline Gate 5 export after separately authorized phases. Never runs a policy."""

from collections import Counter
import json
from pathlib import Path
import shutil
from statistics import median

from .p12b_release import (
    ROOT,
    MATRIX,
    configurations,
    source,
    verify_prior,
    verify_run,
    save,
    sha,
    require,
    encode,
)
from .p12b_eval import write_rows
from .p12b_protocol import TEMPERATURES, temperature


def read(path):
    return json.loads(path.read_bytes())


def check_samples(folder, report, entry, seed):
    val = report['split'] == 'val'
    ids = report['opportunity_ids']
    grid = TEMPERATURES if val else [report['temperature'] if entry == 'f1_r1' else None]
    expected = {(i, t) for i in ids for t in grid}
    require(len(expected) == len(ids) * len(grid), 'duplicate opportunity')
    rows = []
    with (folder / 'samples.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            key = row['context_id'], row['temperature']
            require(
                key in expected
                and row['seed'] == seed
                and row['entry'] == entry
                and row['split'] == ('V' if val else report['split'])
                and row['checkpoint'] == 200000,
                'sample identity',
            )
            expected.remove(key)
            require(
                row['draws'] == len(row['indices']) == len(row['draw_calls']) == 50
                and all(type(i) is int and 0 <= i < 91 for i in row['indices'])
                and all(type(x) is int and x >= 1 for x in row['draw_calls'])
                and sum(row['draw_calls']) == row['calls'],
                'draw evidence',
            )
            require(
                row['reference_distinct'] >= 3
                and 0
                <= row['depth_separated']
                <= row['distinct']
                <= min(row['reference_distinct'], len(set(row['indices'])))
                and row['depth_separated']
                <= row['reference_depth_separated']
                <= row['reference_distinct'],
                'diversity bounds',
            )
            offset = row.get('depth_offset_from_optimum')
            available = row.get('reference_depth_offset_from_optimum')
            require(
                type(offset) is int and type(available) is int
                and 0 <= offset <= min(available, row['distinct'])
                and available < row['reference_distinct']
                and (not available or available + 1 <= row['reference_depth_separated'])
                and row['distinct'] - offset <= row['reference_distinct'] - available,
                'optimum-relative depth bounds',
            )
            rows.append(row)
    require(not expected, 'missing opportunity')
    return rows


def diversity_table(report, entry, seed, rows):
    values = [r['distinct'] for r in rows]
    depths = [r['depth_separated'] for r in rows if r['reference_depth_separated'] >= 2]
    offsets = [r['depth_offset_from_optimum'] for r in rows
               if r['reference_depth_offset_from_optimum'] >= 1]
    return dict(
        split=report['split'],
        entry=entry,
        seed=seed,
        eligible=len(values),
        median_distinct=median(values) if values else None,
        distribution=encode(Counter(values)).decode(),
        depth_eligible=len(depths),
        median_depth_count=median(depths) if depths else None,
        optimum_offset_eligible=len(offsets),
        median_depth_offset_from_optimum=median(offsets) if offsets else None,
        sample_calls=sum(r['calls'] for r in rows),
    )


def verify_split(folder, report, manifest):
    split = report['split']
    val = split == 'val'
    keys = [(e, s) for e, s in MATRIX if not val or e == 'f1_r1']
    require(
        set(report['runs']) == {f'{e}/{s}' for e, s in keys}
        and report['split_sha256'] == sha(ROOT / f'data/splits/{split}.csv'),
        'split inventory',
    )
    calls, scores, summaries = 0, [], []
    for e, s in keys:
        run = folder / split / e / f'seed{s}'
        meta = run / 'meta.json'
        require(sha(meta) == report['runs'][f'{e}/{s}'], 'metadata digest')
        m = read(meta)
        require(
            (m['entry'], m['seed'], m['checkpoint'], m['split']) == (e, s, 200000, split)
            and m['weights'] == manifest['runs'][f'{e}/{s}']['files']['policy_200000.pt'],
            'model identity',
        )
        names = set() if val else {'designs.csv', 'eval_200000.csv', 'eval_details_200000.csv'}
        if e in ('f1_r1', 'f2_r3'):
            names.add('samples.jsonl')
        require(
            set(m['files']) == names and all(sha(run / n) == m['files'][n] for n in names),
            'artifact inventory',
        )
        if 'samples.jsonl' in names:
            rows = check_samples(run, report, e, s)
            calls += sum(r['calls'] for r in rows)
            if val:
                scores.extend(rows)
            else:
                summaries.append(diversity_table(report, e, s, rows))
    require(calls == report['sample_calls'], 'sampling ledger')
    if val:
        require(
            temperature(scores, report['opportunity_ids']) == report['temperature'], 'temperature lock'
        )
    return summaries


def export(runs, validation, heldout, expected_digest):
    head = source()
    require(sha(heldout / 'complete.json') == expected_digest, 'external receipt mismatch')
    evidence = dict(runs=sha(runs / 'runs.json'))
    verify_prior(runs, 'train', head, None, 'runs.json')
    verify_prior(validation, 'validate', head, evidence, 'selection.json')
    verify_prior(
        heldout,
        'heldout',
        head,
        dict(evidence, selection=sha(validation / 'selection.json')),
        'analysis.json',
    )
    manifest = read(runs / 'runs.json')
    cfg = configurations()
    for e, s in MATRIX:
        require(
            verify_run(runs / e / f'seed{s}', cfg[e, s], head) == manifest['runs'][f'{e}/{s}']['files'],
            'training evidence changed',
        )
    locked = read(validation / 'selection.json')['sampling']
    require(locked['split'] == 'val', 'wrong selection split')
    verify_split(validation, locked, manifest)
    receipts = read(heldout / 'complete.json')
    paths = ['analysis.json', 'by_seed.csv', 'break_even.csv', 'feasibility.svg'] + [
        f'test_t{i}.json' for i in range(1, 6)
    ]
    require(all(sha(heldout / n) == receipts[n] for n in paths), 'held-out report mismatch')
    summaries = []
    for i in range(1, 6):
        split = f'test_t{i}'
        report = read(heldout / f'{split}.json')
        require(
            report['split'] == split and report['temperature'] == locked['temperature'], 'split lock'
        )
        summaries.extend(verify_split(heldout, report, manifest))
    out = ROOT / 'results/p13' / expected_digest
    out.mkdir(parents=True)
    try:
        for n in paths:
            shutil.copyfile(heldout / n, out / n)
            require(sha(out / n) == receipts[n], 'copy digest')
        write_rows(out / 'diversity.csv', summaries)
        for n in paths + ['diversity.csv']:
            save(
                out / (n + '_meta.json'),
                dict(
                    status='complete',
                    commit=head,
                    environment_sha256=sha(ROOT / 'src/ub_rl/envs.py'),
                    checker_sha256=sha(ROOT / 'src/ub_rl/checker.py'),
                    result_sha256=sha(out / n),
                    heldout_receipt=expected_digest,
                    selection=sha(validation / 'selection.json'),
                    runs=evidence['runs'],
                ),
            )
        save(out / 'complete.json', {p.name: sha(p) for p in out.iterdir()})
    except BaseException as exc:
        save(out / 'failed.json', dict(error=type(exc).__name__))
        raise
    return out


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    for name in ('runs', 'validation', 'heldout'):
        parser.add_argument(name, type=Path)
    parser.add_argument('expected_digest')
    print(export(**vars(parser.parse_args())))
