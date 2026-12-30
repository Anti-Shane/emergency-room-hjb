# The Emergency Room Problem

I started this work during a research internship with Gaoyue Guo at CentraleSupélec’s MICS Lab. Several Brownian reserves share a drift budget, and the system fails when the first reserve reaches zero. The question is how to allocate that budget as the reserves move.

[Portfolio case study](https://portfolio.chang-kong.xyz/emergency-room) · [Research manuscript](minimum-coordinate-proof/Pathwise-Majorization-Brownian-Drift-Allocation.pdf) · [Short coupling proof](coupling-note/coupling-note.pdf)

## Policy and HJB

The baseline model has independent unit-variance Brownian motions, common baseline drift $b$, and a shared unit budget. An admissible policy $a(t)$ uses current and past information, with $a_i(t)\geq 0$ and $\sum_i a_i(t)=1$.

$$
dX_i(t)=(b+a_i(t))\,dt+dW_i(t),\qquad \tau=\inf\{t\geq0:\min_i X_i(t)\leq0\}.
$$

In the interior, the formal stationary HJB equation for optimal joint survival is

$$
\tfrac12\Delta V+b\sum_i\partial_i V+\max_i\partial_i V=0,
\qquad V=0\quad\text{when }\min_i x_i=0.
$$

The ranked coupling in the manuscript gives drift to the current minimum. With the same starting state, it keeps every lower partial sum at least as large as under a competing allocation, while the total is equal. The first partial sum is the minimum itself. This orders the first hitting times and yields optimality for all-survive at any fixed horizon and over the infinite horizon, under the coupling assumptions. In the numerical experiment $b=0$.

## Numerical results

![Three-coordinate survival and numerical checks](three_dimensional_numerics/numerical_study.png)

| Check | Result |
| --- | --- |
| Exact two-coordinate benchmark, $L=6$ | Maximum error falls from 0.001190 at $h=0.1$ to 0.000297 at $h=0.05$. |
| Ordered 3D grid, state $(1,2,3)$, $L=16$, $h=1/32$ | Lower and upper boundary runs give 0.700455 and 0.700473. The mesh-extrapolated estimate is about 0.70038. |
| Brownian-bridge Monte Carlo, same state | At $T=36$, $\Delta t=0.005$, 150,000 paths give a lower estimate of 0.69904 (sampling SE 0.00118) for the time-discretized policy. |
| Separated series, same state | The enriched fit gives 0.700323 versus 0.700387 from grid extrapolation with matched boundary data. |

The grid boundary spread is measured at fixed mesh spacing. The extrapolated estimate has no certified continuous mesh error bound. Brownian-bridge weights account for between-step hits under piecewise constant allocations. Their standard error measures sampling variability for that policy. The series fits rank-tie conditions by collocation; its sampled residuals are numerical checks.

## Reproduce

Python 3.12 was used for the reruns. The pinned scientific stack is in [requirements.txt](requirements.txt).

```bash
git clone https://github.com/Anti-Shane/emergency-room-hjb.git
cd emergency-room-hjb
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh quick
```

The quick run checks the exact 2D value, solves both ordered 3D boundary problems at $L=8$, $h=1/4$, runs a 10,000-path bridge simulation per starting state and fits a small separated series. Outputs go to `runs/quick/`. To rerun both fine Monte Carlo and the full series independently of the grids:

```bash
mkdir -p runs/targeted
python three_dimensional_numerics/monte_carlo.py \
  --T 36 --dt .005 --n 150000 --seed 250319 --output "$PWD/runs/targeted/mc.json"
OPENBLAS_NUM_THREADS=1 python three_dimensional_numerics/solve_chamber_series.py \
  --sensitivity --out-dir runs/targeted/series
```

`bash reproduce.sh full` rebuilds all 11 grid configurations, the main figure, both Monte Carlo runs and the series. Allow substantial memory and time for the largest system (22,369,536 ordered nodes). Outputs go to `runs/full/`. [Reported grid values](three_dimensional_numerics/benchmark_values.csv), [simulation results](three_dimensional_numerics/monte_carlo_T36_dt0005.json), and [series comparisons](three_dimensional_numerics/chamber_series/comparison.csv) are included for inspection without solving the largest grid. The manuscript source can be built with `latexmk -pdf main.tex` from [minimum-coordinate-proof](minimum-coordinate-proof).

Release checks reproduced the 2D errors, the 150,000-path experiment and all 120 archived series comparisons. The full launcher also rebuilds the fine-grid evidence from scratch.

## Research record

The first numerical check was the exact 2D benchmark. For 3D I switched to a grid of ordered coordinates and tracked three separate effects: mesh refinement, truncation at the outer boundary, and sampling error. I kept the old 3D calculations in the archive alongside the newer results. The expanded manuscript is an unpublished follow-up. Codex assisted with proof development, computations and writing.

The exact 2D benchmark is due to [McKean and Shepp](https://www.mathnet.ru/eng/znsl312). See [Guo, Tang and Touzi](https://arxiv.org/abs/2603.27622v2) for the infinite-horizon all-survive result in the relevant drift regime.
