#!/usr/bin/env python3
"""Fit exact chamber modes to the two reflecting faces of the upper exit problem."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq
from scipy.stats import qmc

from solve_3d import v2

HERE = Path(__file__).resolve().parent
ALL_FAMILIES = ('first', 'third', 'second_minus', 'second_plus')
NORMAL_FACTOR = np.sqrt(2)


def face_points(length, face, side, shift, corner_count=0, seed=143):
    axis = (np.arange(side) + shift) / side
    radial, ratio = np.meshgrid(axis, axis, indexing='ij')
    top = length * np.sqrt(radial.ravel())
    low = top * ratio.ravel()
    if corner_count:
        corner = qmc.Halton(2, scramble=True, seed=seed).random(corner_count)
        extra_top = length * corner[:, 0]**2
        top = np.concatenate((top, extra_top))
        low = np.concatenate((low, extra_top * corner[:, 1]))
    return np.column_stack((low, low if face == 1 else top, top))


def frequencies(length, order):
    wave_numbers = np.arange(1, order + 1) * np.pi / length
    p, q = (item.ravel() for item in np.meshgrid(wave_numbers, wave_numbers, indexing='ij'))
    return p, q, np.sqrt(1 + p*p + q*q)


def columns(points, length, waves, face, family):
    """Values at face=0, or inward unit-normal derivatives at face=1,2."""
    x, y, z = points.T[:, :, None]
    p, q, root = waves
    if family == 'first':
        decay = np.exp(-2 * root * x)
        scale = np.exp((root - 1) * (x - length)) / (-np.expm1(-2 * root * length))
        radial = scale * (-np.expm1(-2 * root * x))
        sy, sz = np.sin(p * y), np.sin(q * z)
        if face == 1:
            derivative = scale * ((root - 1) + (root + 1) * decay)
            return sz * (radial * p * np.cos(p * y) - derivative * sy) / NORMAL_FACTOR
        if face == 2:
            return radial * (sy * q * np.cos(q * z) - sz * p * np.cos(p * y)) / NORMAL_FACTOR
        return radial * sy * sz

    sx = np.sin(p * x)
    if family == 'third':
        sy = np.sin(q * y)
        image = np.exp(-2 * root * (length - z))
        scale = np.exp(-root * z - x)
        radial = scale * (1 - image)
        if face == 1:
            return radial * (sx * q * np.cos(q * y) + (sx - p * np.cos(p * x)) * sy) / NORMAL_FACTOR
        if face == 2:
            derivative = -root * scale * (1 + image)
            return sx * (sy * derivative - q * np.cos(q * y) * radial) / NORMAL_FACTOR
        return radial * sx * sy

    rate = root if family == 'second_plus' else -root
    shift = length if family == 'second_plus' else 0
    radial = np.exp(rate * (y - shift) - x)
    sz = np.sin(q * z)
    if face == 1:
        return radial * sz * ((rate + 1) * sx - p * np.cos(p * x)) / NORMAL_FACTOR
    if face == 2:
        return radial * sx * (q * np.cos(q * z) - rate * sz) / NORMAL_FACTOR
    return radial * sx * sz


def target(points, face):
    if face == 1:
        return np.zeros(len(points))
    x, y, _ = points.T
    return NORMAL_FACTOR * x * np.exp(-x - y)


def evaluate(points, length, waves, face, families, coefficients):
    total = np.zeros(len(points))
    for start in range(0, len(points), 512):
        sl = slice(start, start + 512)
        for family, coeff in zip(families, coefficients, strict=True):
            total[sl] += columns(points[sl], length, waves, face, family) @ coeff
    return total


def fit(length, order, families, cutoff, points, train_seed=143):
    waves = frequencies(length, order)
    train = [face_points(length, face, 2 * order + 12, .5, 3 * order**2, seed=train_seed)
             for face in (1, 2)]
    matrix = np.vstack([
        np.column_stack([columns(p, length, waves, face, family) for family in families])
        for face, p in enumerate(train, 1)
    ])
    rhs = np.concatenate([target(p, face) for face, p in enumerate(train, 1)])
    norms = np.linalg.norm(matrix, axis=0)
    matrix /= norms
    coefficient, _, rank, singular = lstsq(matrix, rhs, cond=cutoff)
    coefficient = (coefficient / norms).reshape(len(families), order**2)
    del matrix
    values = v2(*points[:, :2].T) + evaluate(points, length, waves, 0, families, coefficient)
    abs_report = []
    for face in (1, 2):
        test = face_points(length, face, 55, .273, 700, seed=274)
        residual = evaluate(test, length, waves, face, families, coefficient) - target(test, face)
        abs_report.extend((float(np.sqrt(np.mean(residual**2))), float(np.max(np.abs(residual)))))
    for edge in (0, 3):
        trace = points.copy()
        trace[:, 0 if edge == 0 else 2] = 0 if edge == 0 else length
        correction = evaluate(trace, length, waves, 0, families, coefficient)
        if np.max(np.abs(correction)) > 1e-8:
            raise ArithmeticError('Correction violates a Dirichlet face')
    return values, coefficient, int(rank), float(singular[0] / singular[rank-1]), abs_report


def read_reference(path):
    data = {}
    with path.open(newline='') as stream:
        for record in csv.DictReader(stream):
            length = float(record['L'])
            step = float(record['h'])
            point = tuple(float(record[x]) for x in ('x1', 'x2', 'x3'))
            data.setdefault(length, {}).setdefault(step, {})[point] = float(record['upper'])
    return data


def write_csv(out_dir, name, headers, rows):
    with (out_dir / name).open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def check_sensitivity(out_dir, reference):
    meshes = reference[16]
    points = np.array(list(meshes[1/32]))
    fine = np.array([meshes[1/32][tuple(p)] for p in points])
    coarse = np.array([meshes[1/16][tuple(p)] for p in points])
    extrapolated = (4*fine - coarse) / 3
    example = list(meshes[1/32]).index((1., 2., 3.))
    rows = []
    for cutoff, seed in [(1e-10, 143), (1e-11, 143), (1e-12, 143), (1e-11, 419)]:
        print(f'L=16, N=24 sensitivity, cutoff={cutoff}, seed={seed}', flush=True)
        values, _, rank, condition, residuals = fit(
            16, 24, ALL_FAMILIES, cutoff, points, train_seed=seed
        )
        rows.append((cutoff, seed, rank, condition, *residuals,
                     np.max(np.abs(values-fine)), np.max(np.abs(values-extrapolated)),
                     values[example]))
    write_csv(out_dir, 'sensitivity_L16.csv',
              ('relative_svd_cutoff', 'training_corner_seed', 'retained_rank',
               'retained_condition', 'face12_rms', 'face12_max_sampled', 'face23_rms',
               'face23_max_sampled', 'max_difference_fine_at_targets',
               'max_difference_extrapolated_at_targets', 'value_at_1_2_3'), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--L', type=float, nargs='+', default=[8, 12, 16])
    parser.add_argument('--orders', type=int, nargs='+', default=[8, 12, 16, 24])
    parser.add_argument('--cutoff', type=float, default=1e-11)
    parser.add_argument('--reference', type=Path, default=HERE / 'benchmark_values.csv')
    parser.add_argument('--out-dir', type=Path, default=HERE / 'chamber_series')
    parser.add_argument('--sensitivity', action='store_true', help='Repeat the L=16 fit under four SVD and sampling configurations')
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    reference = read_reference(args.reference)
    rows, diagnostics = [], []
    for length in args.L:
        meshes = reference[length]
        points = np.array(list(meshes[1/32]))
        fine = np.array([meshes[1/32][tuple(p)] for p in points])
        coarse = np.array([meshes[1/16][tuple(p)] for p in points])
        extrapolated = (4*fine - coarse) / 3
        configs = [('original', ('first',), max(args.orders))]
        configs += [('enriched', ALL_FAMILIES, n) for n in args.orders]
        for name, families, order in configs:
            print(f'L={length:g}, {name}, N={order}', flush=True)
            result = fit(length, order, families, args.cutoff, points)
            values, coefficients, rank, condition, residuals = result
            delta = np.abs(values - fine)
            delta_extrapolated = np.abs(values - extrapolated)
            diagnostics.append((length, name, order, len(families)*order**2, rank, condition,
                                *residuals, float(np.max(delta)), float(np.max(delta_extrapolated))))
            rows.extend((length, name, order, *p, value, f, ex, v1, v2_)
                        for p, value, f, ex, v1, v2_
                        in zip(points, values, fine, extrapolated, delta, delta_extrapolated))
            if order == max(args.orders):
                stem = f'coefficients_L{length:g}_{name}_N{order}'
                orders = [(m, n) for m in range(1, order+1) for n in range(1, order+1)]
                write_csv(args.out_dir, stem + '.csv', ('family', 'm', 'n', 'coefficient'),
                          [(family, m, n, c)
                           for family, group in zip(families, coefficients, strict=True)
                           for (m, n), c in zip(orders, group, strict=True)])
    write_csv(args.out_dir, 'comparison.csv',
              ('L', 'basis', 'N', 'x1', 'x2', 'x3', 'series', 'fd_upper_h1_32',
               'fd_upper_extrapolated', 'abs_difference_fine', 'abs_difference_extrapolated'), rows)
    write_csv(args.out_dir, 'diagnostics.csv',
              ('L', 'basis', 'N', 'number_of_modes', 'retained_rank', 'retained_condition',
               'face12_rms', 'face12_max_sampled', 'face23_rms', 'face23_max_sampled',
               'max_difference_fine_at_targets', 'max_difference_extrapolated_at_targets'), diagnostics)

    if args.sensitivity:
        check_sensitivity(args.out_dir, reference)


if __name__ == '__main__':
    main()
