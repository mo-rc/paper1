"""Small independent checks on the publication export and its sampling denominators."""

import json
import pytest
from ub_rl import p12b_archive as archive


def test_frequency_and_depth_denominator(tmp_path):
    report = dict(split='test_t1', opportunity_ids=['x', 'y'], temperature=0.25)
    row = dict(
        split='test_t1',
        entry='f1_r1',
        seed=0,
        checkpoint=200000,
        temperature=0.25,
        draws=50,
        indices=[0, 1] * 25,
        draw_calls=[2] * 50,
        calls=100,
        reference_distinct=3,
        reference_depth_separated=2,
        depth_separated=2,
        depth_offset_from_optimum=1,
        reference_depth_offset_from_optimum=1,
        distinct=2,
        context_id='x',
    )
    other = dict(row, context_id='y', depth_offset_from_optimum=0,
                 reference_depth_offset_from_optimum=0)

    def parse(rows):
        (tmp_path / 'samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return archive.check_samples(tmp_path, report, 'f1_r1', 0)

    summary = archive.diversity_table(report, 'f1_r1', 0, parse([row, other]))
    assert summary['eligible'] == 2 and summary['depth_eligible'] == 2
    assert summary['optimum_offset_eligible'] == 1
    assert summary['median_depth_offset_from_optimum'] == 1
    assert summary['median_depth_count'] == 2 and json.loads(summary['distribution']) == {'2': 2}
    for bad in (
        [row, dict(other, depth_offset_from_optimum=1)],
        [row, dict(other, reference_depth_offset_from_optimum=3)],
        [row, {k: v for k, v in other.items() if k != 'depth_offset_from_optimum'}],
        [row],
        [row, row],
        [row, dict(other, draws=49)],
        [row, dict(other, calls=0)],
        [row, dict(other, indices=[91] * 50)],
        [row, dict(other, temperature=0.5)],
    ):
        with pytest.raises(ValueError):
            parse(bad)


def test_archive_refuses_untrusted_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, 'source', lambda: 'synthetic')
    (tmp_path / 'complete.json').write_text('{}')
    with pytest.raises(ValueError, match='external receipt'):
        archive.export(tmp_path, tmp_path, tmp_path, 'bad')


def test_three_phase_receipts(tmp_path, monkeypatch):
    """Use a throwaway signing identity and stub every workload. No project data or model."""
    import subprocess
    from ub_rl import p12b_release as release, p12b_results as results

    root = tmp_path / 'mock-source'
    monkeypatch.setattr(release, 'ROOT', root)
    monkeypatch.setattr(release, 'REFERENCE', root / 'reference')
    monkeypatch.setattr(release, 'source', lambda: 'synthetic')
    monkeypatch.setattr(release, 'git', lambda *args: 'mock-tag')
    monkeypatch.setattr(release, 'configurations', lambda: {})
    for name in (
        release.WORKBOOK,
        'data/splits/SHA256SUMS',
        'reference',
        'reference_meta.json',
        'scripts/audit_p12b_freeze.py',
        'scripts/audit_p12b_baselines.py',
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('pass')
    (root / 'docs').mkdir()
    key = tmp_path / 'mock-key'
    subprocess.run(
        ['openssl', 'genpkey', '-algorithm', 'EC', '-pkeyopt', 'ec_paramgen_curve:P-256', '-out', key],
        check=True,
    )
    subprocess.run(
        ['openssl', 'pkey', '-in', key, '-pubout', '-out', root / 'docs/p13-reviewer.pem'], check=True
    )

    def signed(phase, dest, evidence):
        order = tmp_path / (phase + '.json')
        release.save(order, release.order_record(phase, dest, evidence, 'synthetic', {}))
        subprocess.run(
            ['openssl', 'dgst', '-sha256', '-sign', key, '-out', str(order) + '.sig', order], check=True
        )
        return order

    def fake_training(dest, cfg, head, auth):
        release.save(dest / 'runs.json', dict(order=auth))

    monkeypatch.setattr(release, 'training', fake_training)
    monkeypatch.setattr(
        release, 'validation', lambda *args: dict(selection=dict(selected_entry='f0_r1'))
    )
    visited = []

    def stub(dest, runs, configs, split, temp=None):
        visited.append(split)
        return dict(split=split, temperature=0.25)

    monkeypatch.setattr(release, 'split_report', stub)
    monkeypatch.setattr(results, 'analyze', lambda *args: dict(synthetic=True))
    train, valid, test = [tmp_path / p for p in ('mock-train', 'mock-valid', 'mock-test')]
    first = signed('train', train, None)
    release.execute('train', first, train)
    with pytest.raises(FileExistsError):
        release.execute('train', first, train)
    evidence = dict(runs=release.sha(train / 'runs.json'))
    release.execute('validate', signed('validate', valid, evidence), valid, train)
    selection = valid / 'selection.json'
    third = signed('heldout', test, dict(evidence, selection=release.sha(selection)))
    key.unlink()
    assert visited == ['val']
    frozen = selection.read_bytes()
    selection.write_text('{}')
    with pytest.raises(ValueError, match='order mismatch'):
        release.execute('heldout', third, test, train, selection)
    assert visited == ['val'] and not test.exists()
    selection.write_bytes(frozen)
    release.execute('heldout', third, test, train, selection)
    assert visited == ['val'] + [f'test_t{i}' for i in range(1, 6)]
    assert archive.read(test / 'complete.json')['analysis.json'] == release.sha(test / 'analysis.json')
