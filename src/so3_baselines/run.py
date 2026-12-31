"""OPENBLAS_NUM_THREADS=1 python -m so3_baselines.run PANEL.csv OUT.csv [--first-year 2013] [--refit year|origin] [--workers 8]

Writes every forecast (method, rate, city, origin, target, horizon, forecast) and prints the time and the mean error one quarter ahead."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from . import linear_panel, statistical, studies
from .panel import HORIZONS, RATES, absolute_errors, read, scored


def methods(panel, first_year, every, workers):
    for name in statistical.MODELS:
        yield name, lambda name=name: statistical.forecast(panel, name, first_year, every, workers)
    yield "linear panel", lambda: linear_panel.forecast(panel, first_year, every)
    yield "linear panel, labor history only", lambda: linear_panel.forecast(panel, first_year, every, inputs="labor")
    for name in ("persistence", "SARIMA", *studies.POOLED):  # refit each year, SARIMA at each origin; networks: City_Margins_Benchmark.runs methods
        yield name, lambda name=name: studies.forecast(panel, name, first_year, workers)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("panel")
    a.add_argument("out", type=Path)
    a.add_argument("--first-year", type=int, default=2013)
    a.add_argument("--refit", choices=("year", "origin"), default="year")
    a.add_argument("--workers", type=int, default=8)
    o = a.parse_args()
    if o.out.exists():
        raise SystemExit(f"{o.out} exists")
    panel = read(o.panel)
    rows, summary = [], {}
    for name, run in methods(panel, o.first_year, o.refit, o.workers):
        start = time.perf_counter()
        f = run()
        seconds, errors = time.perf_counter() - start, absolute_errors(panel, f)[..., 0]
        mean = lambda mask: {k: round(float(np.nanmean(errors[r][mask])), 3) for r, k in enumerate(RATES)}  # noqa: B023
        summary[name] = {"seconds": round(seconds, 1)}
        if scored(panel).any():
            summary[name] |= {"error, main quarters": mean(scored(panel)), "error, with 2020 and 2021": mean(scored(panel, True))}
        for r, t, c, j in np.argwhere(~np.isnan(f)):
            target = panel.label(t + HORIZONS[j]) if t + HORIZONS[j] < len(panel.quarters) else ""
            rows.append((name, RATES[r], panel.cities[c], panel.label(t), target, HORIZONS[j], f"{f[r, t, c, j]:.6f}"))
    with open(o.out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("method", "rate", "city", "origin", "target", "horizon", "forecast"))
        w.writerows(rows)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
