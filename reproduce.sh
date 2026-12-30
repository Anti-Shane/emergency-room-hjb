#!/usr/bin/env bash
set -euo pipefail

mode="${1:-quick}"
case "$mode" in
  quick|full) ;;
  *) printf 'Usage: %s [quick|full]\n' "$0" >&2; exit 2 ;;
esac

root="$(cd "$(dirname "$0")" && pwd)"
out="$root/runs/$mode"
mkdir -p "$out"
cd "$root/three_dimensional_numerics"
export MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python3 check_2d.py --out-dir "$out/2d"

if [[ "$mode" == quick ]]; then
  python3 solve_sorted.py --L 8 --h .25 --kind both --out-dir "$out/grid"
  python3 monte_carlo.py --T 36 --dt .02 --n 10000 --seed 218512 --output "$out/monte_carlo.json"
  python3 solve_chamber_series.py --L 16 --orders 8 --out-dir "$out/series"
else
  for specification in '8 0.25' '8 0.125' '8 0.0625' '8 0.03125' \
                       '12 0.25' '12 0.125' '12 0.0625' '12 0.03125' \
                       '16 0.125' '16 0.0625' '16 0.03125'; do
    read -r length spacing <<< "$specification"
    python3 solve_sorted.py --L "$length" --h "$spacing" --kind both --out-dir "$out/grid"
  done
  python3 make_research_figure.py --runs "$out/grid" --out-dir "$out"
  python3 monte_carlo.py --T 36 --dt .02 --n 120000 --seed 218512 --output "$out/monte_carlo_T36_dt002.json"
  python3 monte_carlo.py --T 36 --dt .005 --n 150000 --seed 250319 --output "$out/monte_carlo_T36_dt0005.json"
  python3 solve_chamber_series.py --reference "$out/benchmark_values.csv" --sensitivity --out-dir "$out/series"
fi
printf 'Wrote %s\n' "$out"
