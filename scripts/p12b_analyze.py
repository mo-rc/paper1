"""Summarize saved P13 CSV rows; this command never trains or runs a checker."""
import argparse
from collections import defaultdict
from pathlib import Path

from ub_rl.p12b_analysis import read_saved_rows, summarize_rows, write_summary_artifacts


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="saved CSV rows conforming to p12b_analysis.summarize_rows")
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args(argv)
    groups = defaultdict(list)
    for row in read_saved_rows(args.input):
        groups[(row["split"], row["entry"], int(row["seed"]))].append(row)
    summaries = []
    for (split, entry, seed), rows in sorted(groups.items()):
        summaries.append({"split": split, "entry": entry, "seed": seed,
                          **summarize_rows(rows)})
    write_summary_artifacts(summaries, Path(args.outdir))


if __name__ == "__main__":
    main()
