"""Describe saved result rows; never train or run a checker."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from ub_rl.p12b_analysis import (read_saved_rows, summarize_rows, write_summary_artifacts,
                                safety_quality_criteria, seed_spread)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('input', nargs='+', help='saved CSV rows conforming to summarize_rows')
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--expected-context-ids', type=Path,
                        help='independent JSON mapping split to complete context ID list; not inferred from results')
    args = parser.parse_args(argv)
    expected = json.loads(args.expected_context_ids.read_text()) if args.expected_context_ids else {}
    for split, ids in expected.items():
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            parser.error(f'invalid independent context ID list for {split}')
    groups = defaultdict(list)
    for path in args.input:
        for row in read_saved_rows(path):
            groups[(row['split'], row['entry'], int(row['checkpoint']), int(row['seed']))].append(row)
    if not groups:
        parser.error('no result rows')
    summaries, grouped = [], defaultdict(list)
    for (split, entry, checkpoint, seed), rows in sorted(groups.items()):
        if any(not row.get('context_id') for row in rows):
            parser.error('context_id required for every row')
        summary = dict(split=split, entry=entry, seed=seed, checkpoint=checkpoint, **summarize_rows(rows))
        summaries.append(summary)
        grouped[(split, entry, checkpoint)].append(dict(summary, context_ids=[r['context_id'] for r in rows]))
    reports = []
    for (split, entry, checkpoint), seeds in sorted(grouped.items()):
        ids = set(expected.get(split, []))
        complete = (bool(ids) and {r['seed'] for r in seeds} == set(range(10))
                    and all(set(r['context_ids']) == ids for r in seeds))
        reports.append(dict(split=split, entry=entry, checkpoint=checkpoint,
                            seed_count=len(seeds), expected_context_count=len(ids) if ids else None,
                            context_and_seed_complete=complete,
                            # No registered claims from validation or intermediate checkpoints.
                            criteria=(safety_quality_criteria(seeds, split, expected_context_ids=ids)
                                      if checkpoint == 200000 else {'applicable': False}),
                            raw_feasibility_spread=seed_spread(seeds, 'raw_top1_feasibility'),
                            verified_feasibility_spread=seed_spread(seeds, 'verified_feasibility'),
                            mean_gap_spread=seed_spread(seeds, 'gap_pct_mean')))
    out = Path(args.outdir)
    write_summary_artifacts(summaries, out)
    (out / 'seed_groups.json').write_text(json.dumps(reports, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
