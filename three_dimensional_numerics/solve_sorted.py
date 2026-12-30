#!/usr/bin/env python3
"""Evaluate the minimum-coordinate policy on a sorted three-dimensional lattice.

The central generator stencil is monotone for h <= 1. Sorting each neighbor
implements permutation symmetry, including at ties. The two high-face payoffs
are feasible lower and two-particle upper continuation values for the continuous
problem. Numerical diagnostics bound solve and policy errors on the lattice.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pyamg
import scipy.sparse as sp
from scipy.sparse.linalg import bicgstab

from solve_3d import v2

OUTPUT = Path(__file__).resolve().parent
STATES = np.array([
    [.5, .5, .5], [1, 1, 1], [2, 2, 2], [3, 3, 3],
    [.5, 1, 2], [1, 1, 3], [1, 2, 3], [2, 3, 4],
])


def rank(i, j, k):
    """Zero-based index for integer triples 1 <= i <= j <= k."""
    k = np.asarray(k, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    return (k - 1) * k * (k + 1) // 6 + (j - 1) * j // 2 + i - 1


def sorted_nodes(n):
    size = n * (n + 1) * (n + 2) // 6
    nodes = np.empty((size, 3), dtype=np.int32)
    for k in range(1, n + 1):
        start = (k - 1) * k * (k + 1) // 6
        end = k * (k + 1) * (k + 2) // 6
        j, i = np.tril_indices(k)
        nodes[start:end, 0] = i + 1
        nodes[start:end, 1] = j + 1
        nodes[start:end, 2] = k
    return nodes


def boundary_table(L, h, M, kind):
    a, b = np.meshgrid(np.arange(M + 1) * h, np.arange(M + 1) * h, indexing='ij')
    if kind == 'upper':
        return v2(a, b)
    lower = np.zeros_like(a)
    for c in np.linspace(0, 1, 201):
        lower = np.maximum(lower, -np.expm1(-2 * c * L) * v2(a, b, 1 - c))
    return lower


def sorted_neighbor(nodes, axis, sign, M):
    neighbor = nodes.copy()
    neighbor[:, axis] += sign
    neighbor.sort(axis=1)
    high = (neighbor[:, 0] > 0) & (neighbor[:, 2] == M)
    interior = (neighbor[:, 0] > 0) & (neighbor[:, 2] < M)
    return neighbor, interior, high


def assemble(nodes, h, M, payoffs):
    size = len(nodes)
    ids = np.arange(size, dtype=np.int32)
    diffusion = 0.5 / h**2
    rows, cols, coeffs = [ids], [ids], [np.full(size, 6 * diffusion)]
    rhs = {kind: np.zeros(size) for kind in payoffs}
    for axis in range(3):
        for sign in (-1, 1):
            neighbor, interior, high = sorted_neighbor(nodes, axis, sign, M)
            weight = diffusion + (sign / (2 * h) if axis == 0 else 0)
            rows.append(ids[interior])
            cols.append(rank(*neighbor[interior].T).astype(np.int32))
            coeffs.append(np.full(interior.sum(), -weight))
            i, j = neighbor[high, :2].T
            for kind, boundary in payoffs.items():
                rhs[kind][high] += weight * boundary[i, j]
    matrix = sp.coo_matrix(
        (np.concatenate(coeffs), (np.concatenate(rows), np.concatenate(cols))),
        shape=(size, size),
    ).tocsr()
    return matrix, rhs


def bellman_gain(nodes, sol, boundary, h, M):
    slopes = []
    for axis in range(3):
        neighbors = []
        for sign in (-1, 1):
            neighbor, interior, high = sorted_neighbor(nodes, axis, sign, M)
            values = np.zeros(len(nodes))
            values[interior] = sol[rank(*neighbor[interior].T)]
            values[high] = boundary[tuple(neighbor[high, :2].T)]
            neighbors.append(values)
        slopes.append((neighbors[1] - neighbors[0]) / (2 * h))
    return float(np.max(np.maximum.reduce(slopes) - slopes[0]))


def run(L, h, kinds, rtol, out_dir):
    start = time.perf_counter()
    M = round(L / h)
    if not (0 < h <= 1 and M >= 2 and np.isclose(M * h, L, rtol=0, atol=1e-10)):
        raise ValueError('Require h in (0,1] and integer L/h of at least two')
    nodes = sorted_nodes(M - 1)
    print(f'L={L:g} h={h:g}: {len(nodes):,} sorted nodes', flush=True)
    payoffs = {kind: boundary_table(L, h, M, kind) for kind in kinds}
    matrix, rhs = assemble(nodes, h, M, payoffs)
    amg = pyamg.smoothed_aggregation_solver(matrix, symmetry='nonsymmetric', max_coarse=50)
    preconditioner = amg.aspreconditioner()
    point_idx = np.rint(STATES / h).astype(np.int64)
    on_grid = np.all(np.isclose(point_idx * h, STATES), axis=1)
    valid = on_grid & (point_idx[:, 0] > 0) & (point_idx[:, 2] < M)
    points = STATES[valid]
    out_dir.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        sol, info = bicgstab(
            matrix, rhs[kind], M=preconditioner, rtol=rtol, atol=1e-11, maxiter=500,
        )
        if info != 0:
            raise RuntimeError(f'BiCGSTAB failed for {kind}: {info}')
        residual = float(np.max(np.abs(matrix @ sol - rhs[kind])))
        gain = bellman_gain(nodes, sol, payoffs[kind], h, M)
        gap = 3 * L * (gain + 2 * residual)
        values = sol[rank(*point_idx[valid].T)]
        print(f'{kind}: residual={residual:.3g} gain={gain:.3g} '
              f'discrete gap<={gap:.3g} elapsed={time.perf_counter()-start:.1f}s', flush=True)
        for point, value in zip(points, values):
            print(point, f'{value:.9f}', flush=True)
        np.savez_compressed(
            out_dir / f'sorted_L{L:g}_h{h:g}_{kind}.npz',
            values=values, points=points, sol=sol, L=L, h=h, kind=kind,
            linear_residual=residual, max_gain=gain, discrete_gap_bound=gap,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--L', type=float, default=12)
    parser.add_argument('--h', type=float, default=.0625)
    parser.add_argument('--kind', choices=['upper', 'lower', 'both'], default='lower')
    parser.add_argument('--rtol', type=float, default=1e-11)
    parser.add_argument('--out-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    kinds = ('lower', 'upper') if args.kind == 'both' else (args.kind,)
    run(args.L, args.h, kinds, args.rtol, args.out_dir)
