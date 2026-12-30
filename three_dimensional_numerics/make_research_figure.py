#!/usr/bin/env python3
"""Generate the three-dimensional paper figure and a CSV of the lattice runs."""
import argparse
import csv
from shutil import copyfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np


OUTPUT = Path(__file__).resolve().parent
PAPER = OUTPUT.parent / 'minimum-coordinate-proof'
EXPERIMENTS = [(8, 1/4), (8, 1/8), (8, 1/16), (8, 1/32),
               (12, 1/4), (12, 1/8), (12, 1/16), (12, 1/32),
               (16, 1/8), (16, 1/16), (16, 1/32)]
STATES = [(1., 1., 1.), (2., 2., 2.), (1., 2., 3.)]
COLORS = ['#006b79', '#9c4a0b', '#57469c']
MARKERS = ['o', 's', '^']


def locate(dirs, L, h, kind):
    filename = f'sorted_L{L:g}_h{h:g}_{kind}.npz'
    return next((directory / filename for directory in dirs
                 if (directory / filename).is_file()), None)


def read_experiments(dirs):
    data = {}
    diagnostics = {}
    for L, h in EXPERIMENTS:
        files = [locate(dirs, L, h, kind) for kind in ('lower', 'upper')]
        if not all(files):
            raise FileNotFoundError(f'Missing lattice results for L={L:g}, h={h:g}')
        with np.load(files[0]) as low, np.load(files[1]) as high:
            np.testing.assert_array_equal(low['points'], high['points'])
            if np.any(low['values'] > high['values'] + 1e-10):
                raise ValueError(f'Boundary values are out of numerical order at L={L}, h={h}')
            data[L, h] = {tuple(point): (float(a), float(b)) for point, a, b
                          in zip(low['points'], low['values'], high['values'])}
            diagnostics[L, h] = tuple(
                (float(run['linear_residual']), float(run['max_gain'])) for run in (low, high)
            )
    return data, diagnostics


def write_csv(data, diagnostics, output):
    path = output / 'benchmark_values.csv'
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['L', 'h', 'x1', 'x2', 'x3', 'lower', 'upper', 'midpoint',
                         'boundary_spread', 'lower_residual', 'lower_gain',
                         'upper_residual', 'upper_gain', 'max_discrete_bellman_gap_bound'])
        for (L, h), points in data.items():
            (lr, lg), (ur, ug) = diagnostics[L, h]
            gap = 3 * L * max(2 * lr + lg, 2 * ur + ug)
            for point, (lo, hi) in points.items():
                values = [lo, hi, (lo + hi) / 2, hi - lo, lr, lg, ur, ug, gap]
                writer.writerow([L, h, *point, *(f'{x:.12g}' for x in values)])


def sample_grid(grid, x, y, z):
    coordinates = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    i, j, k = np.sort(coordinates, axis=-1).reshape(-1, 3).T
    values = np.zeros(len(i))
    positive = i > 0
    i, j, k = i[positive], j[positive], k[positive]
    index = (k - 1) * k * (k + 1) // 6 + (j - 1) * j // 2 + i - 1
    values[positive] = grid[index]
    return values.reshape(coordinates.shape[:-1])


def draw(dirs, data, output):
    L, h = 16, 1/32
    with np.load(locate(dirs, L, h, 'lower')) as lower, \
            np.load(locate(dirs, L, h, 'upper')) as upper:
        grid = (lower['sol'] + upper['sol']) / 2
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 12,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 9,
        'axes.axisbelow': True, 'savefig.dpi': 300,
    })
    fig, axs = plt.subplots(2, 2, figsize=(9.35, 7.5), layout='constrained')
    q = np.arange(round(5 / h) + 1, dtype=np.int64)
    x, y = np.meshgrid(q, q)
    section = sample_grid(grid, x, y, round(1 / h))
    ax = axs[0, 0]
    levels = np.linspace(0, 1, 21)
    filled = ax.contourf(x * h, y * h, section, levels=levels, cmap='viridis')
    contours = ax.contour(x * h, y * h, section, levels=[.2, .4, .6, .8],
                          colors='white', linewidths=.7)
    ax.clabel(contours, fontsize=9, fmt='%.1f')
    ax.set(title=r'(a) Value at $x_3=1$', xlabel=r'$x_1$', ylabel=r'$x_2$', aspect='equal')
    fig.colorbar(filled, ax=ax, label='Survival probability', shrink=.87, pad=.03,
                 ticks=np.linspace(0, 1, 6))

    ax = axs[0, 1]
    diagonal = sample_grid(grid, q, q, q)
    equal = (-np.expm1(-2 * q * h / 3))**3
    ax.plot(q * h, diagonal, color=COLORS[0], lw=2.2, label='Minimum-coordinate feedback')
    ax.plot(q * h, equal, color=COLORS[1], lw=1.9, ls='--', label='Equal allocation')
    ax.set(title='(b) Policies on the diagonal', xlabel=r'Initial state $(x,x,x)$',
           ylabel='Survival probability', xlim=(0, 5), ylim=(0, 1.02))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(loc='lower right', frameon=False)

    spacings = np.array([1/4, 1/8, 1/16, 1/32])
    ax = axs[1, 0]
    for point, color, marker in zip(STATES, COLORS, MARKERS):
        mid = [np.mean(data[12, spacing][point]) for spacing in spacings]
        ax.loglog(spacings[:-1], np.abs(np.diff(mid)), marker=marker, color=color,
                  lw=1.65, ms=5, label=str(tuple(int(v) for v in point)))
    ax.loglog(spacings[:-1], .001 * (spacings[:-1] / .25)**2,
              '--', color='#616161', lw=1.3, label=r'$h^2$ reference')
    ax.xaxis.set_major_locator(FixedLocator(spacings[:-1]))
    ax.set_xticklabels(['1/4', '1/8', '1/16'])
    ax.tick_params(which='minor', bottom=False, labelbottom=False)
    ax.set(title='(c) Mesh refinement at $L=12$', xlabel='Coarser spacing $h$',
           ylabel=r'$|m_{12,h}-m_{12,h/2}|$')
    ax.legend(loc='upper left', frameon=False, ncol=2)

    ax = axs[1, 1]
    sizes = [8, 12, 16]
    for point, color, marker in zip(STATES, COLORS, MARKERS):
        spread = [np.ptp(data[size, 1/16][point]) for size in sizes]
        ax.semilogy(sizes, spread, marker=marker, color=color, lw=1.65, ms=5)
    ax.set_xticks(sizes)
    ax.set(title='(d) Truncation at $h=1/16$', xlabel='Box side length $L$',
           ylabel='Computed upper minus lower')
    for ax in (axs[0, 1], axs[1, 0], axs[1, 1]):
        ax.grid(alpha=.22)

    png = output / 'numerical_study.png'
    fig.savefig(png)
    if output == OUTPUT:
        copyfile(png, PAPER / 'images' / png.name)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, action='append', default=[])
    parser.add_argument('--out-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dirs = [*args.runs, OUTPUT]
    data, diagnostics = read_experiments(dirs)
    write_csv(data, diagnostics, args.out_dir)
    draw(dirs, data, args.out_dir)


if __name__ == '__main__':
    main()
