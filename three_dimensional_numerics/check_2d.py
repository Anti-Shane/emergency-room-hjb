#!/usr/bin/env python3
"""Compare the labelled Bellman solver to the exact two-coordinate value."""

import argparse
import csv
from pathlib import Path

import numpy as np

import solve_3d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    solve_3d.OUT = args.out_dir
    box_size = 6
    rows = []
    previous_error = None
    for spacing in (.2, .1, .05):
        computed, _, _ = solve_3d.solve(2, box_size, spacing, 'exact')
        axis = np.linspace(0, box_size, round(box_size / spacing) + 1)
        exact = solve_3d.v2(axis[:, None], axis[None, :])
        max_error = float(np.max(np.abs(computed - exact)))
        order = np.log2(previous_error / max_error) if previous_error is not None else ''
        rows.append((box_size, spacing, max_error, order))
        previous_error = max_error
    with (args.out_dir / 'verification_2d.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['L', 'h', 'maximum_grid_error', 'observed_order'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
