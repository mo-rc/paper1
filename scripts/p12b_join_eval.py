"""Offline join of a completed V checkpoint with the existing enumeration."""
import argparse
from pathlib import Path
from ub_rl.p12b_eval import join_saved_evaluation, write_rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    p.add_argument('checkpoint', type=int)
    p.add_argument('--reference', type=Path, default=Path('results/baselines1/enumeration_val.csv'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    if a.output.exists():
        p.error('output already exists; refusing overwrite')
    rows = join_saved_evaluation(a.run_dir, a.checkpoint, a.reference, Path(__file__).resolve().parents[1])
    write_rows(a.output, rows)


if __name__ == '__main__':
    main()
