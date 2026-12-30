# The Emergency Room Problem

A stochastic control problem from my work at the MICS Lab at CentraleSupélec. Several Brownian reserves share a fixed amount of additional drift. The system fails as soon as any reserve hits zero. A tax-funded support budget divided among vulnerable assets is one interpretation of the model.

[Portfolio case study](https://portfolio.chang-kong.xyz/emergency-room) · [Manuscript](https://portfolio.chang-kong.xyz/assets/emergency-room/research-manuscript.pdf) · [Code and reproduction archive](https://portfolio.chang-kong.xyz/assets/emergency-room/research-reproduction.zip)

## Model and optimal policy

For positive initial reserves and independent standard Brownian motions, consider

$$
dX_i(t)=\bigl(\mu+a_i(t)\bigr)\,dt+dB_i(t),
\qquad a_i(t)\ge 0,
\qquad \sum_{i=1}^{n}a_i(t)=b.
$$

Here $\mu$ is a common baseline drift, $b$ is the fixed support budget, and the allocation is adapted to current and past observations. Let $\tau=\inf\{t\ge 0:\min_i X_i(t)\le 0\}$.

**Allocating the entire budget to a current minimum maximizes the probability that all reserves survive.** In the pathwise coupling, the policy raises the sum of the $k$ smallest ranked reserves for every $k$ at every time, with the same total reserve. The case $k=1$ orders the first default times and gives the survival comparison. The manuscript also treats per-coordinate caps and other constrained allocations.

## HJB formulation

For remaining horizon $s$, set $V(s,x)=\sup_a\Pr_x(\tau>s)$. On the positive orthant the finite-horizon HJB is

$$
\partial_s V
= \tfrac12\Delta V + \mu\sum_i\partial_{x_i}V
+ \sup_{\substack{a_i\ge0\\\sum_i a_i=b}} a\cdot\nabla V.
$$

The initial value is $V(0,x)=1$ for positive $x$. The survival value is zero on the absorbing faces for $s>0$. The control term can be written as $b\max_i\partial_{x_i}V$ for smooth $V$. The pathwise coupling in the manuscript establishes which policy is optimal.

<!-- For a solver implementation, document the outer boundary, rank-tie conditions, mesh, and convergence diagnostics here. -->

## Monte Carlo check

The Python experiment chooses an allocation at each time step and holds it fixed between observations. It uses Brownian bridges to account for zero crossings between positive endpoints. Report the initial state, time horizon, step size, path count, random seed, and sampling standard error with each estimate.

For the initial state $(1,2,3)$, the simulation used horizon 36, step size 0.005, and 150,000 paths. It estimated a survival probability of 0.69904 for the time-discretized policy, with a sampling standard error of 0.00118. Mesh sensitivity and finite-domain error are reported separately for the finite-difference calculation.

## Reproduce the numerical results

The linked archive includes the Python scripts, benchmark data, separated-series fits, and manuscript source. Use Python 3.12 with NumPy, SciPy, PyAMG, and Matplotlib. From the extracted archive root, a small check is

```sh
cd three_dimensional_numerics
python3 check_2d.py --out-dir runs/2d
```

Run `bash reproduce.sh` from the archive root for the full study. The largest grid used several gigabytes of memory.
