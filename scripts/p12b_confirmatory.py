"""Offline candidate report from a normalized, SHA-256-bound JSON bundle."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from ub_rl.p12b_confirmatory import confirmatory_family, select_on_validation, amortization


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('--sha256', required=True, help='independently recorded bundle digest')
    p.add_argument('--outdir', type=Path, required=True)
    a = p.parse_args(argv)
    raw = a.bundle.read_bytes()
    if hashlib.sha256(raw).hexdigest() != a.sha256:
        p.error('bundle digest mismatch')
    b = json.loads(raw)
    # Production release and provenance adapters are not implemented here.
    if b.get('purpose') != 'synthetic':
        p.error('candidate workflow accepts synthetic bundles only')
    selection = select_on_validation(b['validation'], expected_ids=b['validation_ids'], entries=b['entries'])
    if selection['selected_entry'] is None:
        p.error('validation selection tied; requires pre-freeze resolution')
    family = confirmatory_family(b['comparisons'], selected_entry=selection['selected_entry'],
                                 expected_ids=b['comparison_ids'])
    costs = []
    for case in b.get('amortization', []):
        if case['entry'] != selection['selected_entry']:
            p.error('cost ledger entry differs from selected policy')
        costs.extend(dict(split=case['split'], seed=case['seed'], checkpoint=case['checkpoint'], **r)
                     for r in amortization(case['components'], case['learned'], case['conventional'],
                                           feasibility=case['feasibility'], mean_gap_pct=case['mean_gap_pct']))
    a.outdir.mkdir(parents=True, exist_ok=False)
    report = dict(status='synthetic_candidate_not_publication_evidence', input_sha256=a.sha256,
                  selection=selection, primary_family=family, amortization=costs)
    (a.outdir / 'confirmatory.json').write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+'\n')
    for name, rows in [('primary_family', family), ('amortization', costs)]:
        if rows:
            with (a.outdir / (name+'.csv')).open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}), lineterminator='\n')
                w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
