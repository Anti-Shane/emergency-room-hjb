#!/usr/bin/env python3
"""Sample a frozen minimum-coordinate policy with exact interval bridge killing.

Equal drift after T gives an achievable continuation and a lower bound on
the optimal value. The pairwise upper continuation bounds the value of using
the same frozen policy until T and optimizing afterwards.
"""

import argparse
import json
from pathlib import Path

import numpy as np


POINTS = [(.5, .5, .5), (1., 1., 1.), (2., 2., 2.), (1., 2., 3.)]


def simulate(start, paths, steps, dt, rng):
    living = np.broadcast_to(start, (paths, 3)).copy()
    sd = np.sqrt(dt)
    for _ in range(steps):
        if not len(living):
            break
        next_state = living + sd * rng.standard_normal(living.shape)
        next_state[np.arange(len(living)), np.argmin(living, axis=1)] += dt
        survives_end = np.all(next_state > 0, axis=1)
        next_state = next_state[survives_end]
        prior_state = living[survives_end]
        no_hit = -np.expm1(-2 * prior_state * next_state / dt)
        survives_bridge = rng.random(len(next_state)) < np.prod(no_hit, axis=1)
        living = next_state[survives_bridge]

    lower = np.prod(-np.expm1(-2 * living / 3), axis=1)
    smallest, second, _ = np.sort(living, axis=1).T
    upper = -np.expm1(-2 * smallest) - 2 * smallest * np.exp(-smallest - second)

    def estimate(scores):
        mean = float(np.sum(scores) / paths)
        squared_deviations = np.sum((scores - mean)**2) + (paths - len(scores)) * mean**2
        standard_error = float(np.sqrt(squared_deviations / (paths - 1) / paths))
        return mean, standard_error

    mean, se = estimate(lower)
    upper_mean, upper_se = estimate(upper)
    width, width_se = estimate(upper - lower)
    return dict(
        initial=start, lower_estimate=mean, mc_standard_error=se,
        mc_95_interval=[mean - 1.96 * se, mean + 1.96 * se],
        upper_continuation_estimate=upper_mean, upper_mc_standard_error=upper_se,
        continuation_width=width, width_mc_standard_error=width_se,
        survived_to_T=len(living),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=50000)
    parser.add_argument('--dt', type=float, default=.02)
    parser.add_argument('--T', type=float, default=40)
    parser.add_argument('--seed', type=int, default=847321)
    parser.add_argument('--output', default='monte_carlo_results.json')
    args = parser.parse_args()
    if args.n < 2 or args.dt <= 0 or args.T <= 0:
        parser.error('Require n >= 2, dt > 0 and T > 0')
    steps = round(args.T / args.dt)
    if not np.isclose(steps * args.dt, args.T, rtol=0, atol=1e-10):
        parser.error('T must be an integer multiple of dt')
    seeds = np.random.SeedSequence(args.seed).spawn(len(POINTS))
    results = []
    for start, seed in zip(POINTS, seeds):
        row = simulate(start, args.n, steps, args.dt, np.random.default_rng(seed))
        results.append(row)
        print(json.dumps(row), flush=True)
    path = Path(__file__).resolve().parent / args.output
    path.write_text(json.dumps(dict(parameters=vars(args), results=results), indent=2) + '\n')


if __name__ == '__main__':
    main()
