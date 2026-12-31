"""E8: yearly rises of the minimum wage across the cities, on unemployment and its two margins.

The dose is the bite of the year before times the rise of the decree (Eq. 27). The rise is national, so the test deals the rises again among
the years and the bites among the cities, whole years and whole cities, and reports the wider interval (Eq. 28).

python -m City_Margins.wage check|estimate --panel panel.csv --national national.csv [--out file.json]

`check` gives the coverage on shuffled residuals and the rise of the following year. `estimate` reads the effect and needs the file of `check`."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from City_Margins_Benchmark.inference import holm

from .margins import margins

__provenance__ = {
    "revision": "research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r11.md",
    "sections": ["A shock that repeats: the yearly rise of the minimum wage"],
    "equations": ["27", "28"],
    "invariants": ["effects_of_the_margins_add_up", "interval_holds_the_values_not_rejected", "what_is_common_to_a_year_or_a_city_changes_nothing"],
}
DRAWS, SEED = 9999, 1701
YEARS = tuple(y for y in range(2009, 2026) if y not in (2020, 2021))
OUTCOMES = ("employment margin", "participation margin", "unemployment")


def level(x):
    """Removes the effects of city and of year from [..., city, year]."""
    return x - x.mean(-1, keepdims=True) - x.mean(-2, keepdims=True) + x.mean((-1, -2), keepdims=True)


class Dealt:
    """Doses of the draws, without the effects of city and year and without the controls [city, year]."""

    def __init__(self, bite, rise, controls=(), draws=DRAWS, seed=SEED):
        n, m = bite.shape
        self.Q = None
        if len(controls):
            Z = np.column_stack([level(z).ravel() for z in controls])
            U, s, _ = np.linalg.svd(Z, full_matrices=False)
            self.Q = U[:, s > 1e-9 * s.max()]
        rng = np.random.default_rng(seed)
        self.dose = self.left(bite * rise)
        self.V = {"years": self.left(np.stack([bite * rise[rng.permutation(m)] for _ in range(draws)])),
                  "cities": self.left(np.stack([bite[rng.permutation(n)] * rise for _ in range(draws)]))}

    def left(self, x):
        x = level(x)
        if self.Q is None:
            return x
        f = x.reshape(*x.shape[:-2], -1)
        return (f - (f @ self.Q) @ self.Q.T).reshape(x.shape)

    def slope(self, y):
        return float((self.dose * y).sum() / (self.dose ** 2).sum())

    def test(self, kind, y):
        """Probability of each slope, as a function."""
        r = self.left(y)
        a, c = ((self.V[kind] * x).sum((-1, -2))[:, None] for x in (r, self.dose))
        seen, own = (self.dose * r).sum(), (self.dose ** 2).sum()

        def p(t):
            t = np.atleast_1d(t)
            return (1 + (np.abs(a - t * c) >= np.abs(seen - t * own) - 1e-12).sum(0)) / (len(a) + 1)

        return p


def interval(p, estimate, unit, span=10., step=.05, refine=12):
    """Effects of one unit not rejected at 5%; beyond `span` points a limit is infinite."""
    grid = np.sort(np.append(np.arange(-span, span + step / 2, step), estimate))
    ok = np.concatenate([p(g / unit) for g in np.array_split(grid, max(1, len(grid) // 60))]) > .05
    at = np.flatnonzero(ok)
    if not len(at):
        return [np.nan, np.nan]

    def edge(inside, outside):
        for _ in range(refine):
            half = (inside + outside) / 2
            inside, outside = (half, outside) if p(half / unit)[0] > .05 else (inside, half)
        return float(inside)

    i, j = at[0], at[-1]
    return [-np.inf if i == 0 else edge(grid[i], grid[i - 1]), np.inf if j == len(grid) - 1 else edge(grid[j], grid[j + 1])]


def read_one(dealt, y, unit, **how):
    """Estimate, both intervals, the wider one and the larger probability of zero for one outcome [city, year]."""
    b, out = dealt.slope(y) * unit, {}
    for kind in ("years", "cities"):
        p = dealt.test(kind, y)
        out[kind] = {"interval": interval(p, b, unit, **how), "p": float(p(0.)[0])}
    wide = max(("years", "cities"), key=lambda k: out[k]["interval"][1] - out[k]["interval"][0])
    low, high = out[wide]["interval"]
    return {"estimate": b, "interval": [low, high], "from": wide, "p": max(out[k]["p"] for k in out), "zero inside": bool(low <= 0 <= high),
            "largest allowed": max(abs(low), abs(high))} | out


def read_all(Y, bite, rise, unit, controls=(), draws=DRAWS, seed=SEED):
    d = Dealt(bite, rise, controls, draws, seed)
    got = {o: read_one(d, Y[..., k], unit) for k, o in enumerate(OUTCOMES)}
    for o, q in zip(OUTCOMES, holm([got[o]["p"] for o in OUTCOMES])):
        got[o]["p Holm"] = float(q)
    return got


def coverage(Y, bite, rise, unit, truths=(0., .5, 1.), samples=1000, draws=999, seed=SEED):
    """Share of shuffled samples whose reported interval holds a planted effect. The rows of the residuals are exchanged, so no effect is read."""
    d, rng, out = Dealt(bite, rise, (), draws, seed), np.random.default_rng(seed + 1), {}
    for k, o in enumerate(OUTCOMES):
        e = level(Y[..., k])
        n, m = e.shape
        for tag in ("cities exchanged", "years exchanged"):
            hit = np.zeros(len(truths))
            for _ in range(samples):
                s = e[rng.permutation(n)] * rng.choice([-1, 1], (n, 1)) if tag[0] == "c" else e[:, rng.permutation(m)] * rng.choice([-1, 1], (1, m))
                for j, t in enumerate(truths):
                    low, high = read_one(d, s + t / unit * bite * rise, unit, step=.1, refine=6)["interval"]
                    hit[j] += low <= t <= high
            out[f"{o}, {tag}"] = dict(zip(map(str, truths), (hit / samples).tolist()))
    return out


# ---- data

class Data:
    def __init__(self, panel, national):
        with open(national, newline="") as f:
            N = {int(r["year"]): r for r in csv.DictReader(f)}
        with open(panel, newline="") as f:
            rows = list(csv.DictReader(f))
        self.cities = list(dict.fromkeys(r["city"] for r in rows))
        self.region = np.array([next(r["region"] for r in rows if r["city"] == c) for c in self.cities])
        self.rate = {(r["city"], r["quarter"]): (float(r["employment"]), float(r["participation"])) for r in rows}
        self.wage = {y: float(r["minimum_wage"]) for y, r in N.items()}
        self.inflation = {y: float(r["december_inflation"]) for y, r in N.items() if r["december_inflation"]}
        self.growth = {y: float(r["activity_growth"]) for y, r in N.items() if r["activity_growth"]}
        self.over = {(r["city"], int(r["quarter"][:4])): float(r["relative_minimum_wage"]) for r in rows if r["quarter"].endswith("Q1") and r["relative_minimum_wage"]}

    def state(self, year, quarters=(1, 2, 3, 4)):
        return np.array([np.mean([self.rate[c, f"{year}Q{q}"] for q in quarters], 0) for c in self.cities]).T

    def change(self, year, quarters=(1, 2, 3, 4)):
        """Margins and their sum [city, outcome] from the mean of the year before."""
        m = margins(*self.state(year - 1, quarters), *self.state(year, quarters))
        return np.column_stack([*m, m[0] + m[1]])

    def changes(self, years):
        return np.stack([self.change(y) for y in years], 1)

    def bite(self, year):
        """Legal wage of `year` over the 70th percentile of wages of that same year."""
        return np.array([self.over[c, year + 1] * self.wage[year] / self.wage[year + 1] for c in self.cities])

    def bites(self, years):
        return np.column_stack([self.bite(y - 1) for y in years])

    def rise(self, year):
        return 100 * (self.wage[year] / self.wage[year - 1] - 1)

    def rises(self, years):
        return np.array([self.rise(y) for y in years])


def spread(bite):
    """Mean over the years of the distance between the quartiles of the bite."""
    return float(np.mean(np.subtract(*np.percentile(bite, [75, 25], axis=0))))


def check(d, draws=DRAWS, samples=1000):
    Y, B, g = d.changes(YEARS), d.bites(YEARS), d.rises(YEARS)
    unit = spread(B) * g.mean()
    later = d.rises([y + 1 for y in YEARS])
    short = np.array([y != 2025 for y in YEARS])
    return {"unit": unit, "quartile distance of the bite": spread(B), "mean rise": float(g.mean()), "rises": dict(zip(map(str, YEARS), g.tolist())),
            "coverage": coverage(Y, B, g, unit, samples=samples),
            "rise of the following year": read_all(Y, B, later, unit, (B * g,), draws),
            "rise of the following year, without 2025": read_all(Y[:, short], B[:, short], later[short], unit, ((B * g)[:, short],), draws)}


def estimate(d, checked, draws=DRAWS):
    Y, B, g = d.changes(YEARS), d.bites(YEARS), d.rises(YEARS)
    unit, y = spread(B) * g.mean(), np.array(YEARS)
    main = read_all(Y, B, g, unit, (), draws)
    lowest = {o: min(min(v.values()) for k, v in checked["coverage"].items() if k.startswith(o)) for o in OUTCOMES}
    for o in OUTCOMES:
        lead = checked["rise of the following year"][o]["zero inside"]
        main[o] |= {"lowest coverage": lowest[o], "following year leaves zero out": not lead,
                    "named": bool(not main[o]["zero inside"] and main[o]["p Holm"] < .05 and lead and lowest[o] >= .93)}
    before = np.stack([d.change(t)[:, 2] for t in range(2008, 2013)], 1)
    grow = np.array([d.growth[t] for t in range(2008, 2013)])
    pull = ((before - before.mean(1, keepdims=True)) @ (grow - grow.mean())) / ((grow - grow.mean()) ** 2).sum()
    cycle = pull[:, None] * np.array([d.growth[t] for t in YEARS])
    two = (B + d.bites([t - 1 for t in YEARS])) / 2
    real = g - np.array([d.inflation[t - 1] for t in YEARS])
    recent, calm, inland = y >= 2013, y != 2023, d.region != "Caribbean"

    def some(rows=slice(None), cols=slice(None), controls=(), bite=B, rise=g):
        return read_all(Y[rows][:, cols], bite[rows][:, cols], rise[cols], unit, [z[rows][:, cols] for z in controls], draws)

    tries = {"bite as a control": some(controls=(B,)), "mean bite of two years": some(bite=two), "rise above the inflation of the year before": some(rise=real),
             "without 2023": some(cols=calm), "without the Caribbean": some(rows=inland), "sensitivity to the national cycle": some(controls=(cycle,)),
             "from 2013": some(cols=recent), "sensitivity to the national cycle, from 2013": some(cols=recent, controls=(cycle,))}
    slope = lambda r, c: {o: Dealt(B[r][:, c], g[c], (), 1).slope(Y[r][:, c][..., k]) * unit for k, o in enumerate(OUTCOMES)}
    everyone, always = np.ones(len(d.cities), bool), np.ones(len(YEARS), bool)
    byyear = {}
    for j, t in enumerate(YEARS):
        x = B[:, j] - B[:, j].mean()
        byyear[str(t)] = {"rise": float(g[j])} | {o: float(x @ Y[:, j, k] / (x @ x) * spread(B)) for k, o in enumerate(OUTCOMES)}
    last, x = d.change(2026, (1, 2, 3)), d.bite(2025) - d.bite(2025).mean()
    return {"unit": unit, "main": main, "sensitivities": tries,
            "each year out": {str(t): slope(everyone, y != t) for t in YEARS},
            "each city out": {c: slope(np.array(d.cities) != c, always) for c in d.cities},
            "slope on the bite by year, between quartiles": byyear,
            "2026, three quarters, described": {"rise": d.rise(2026)} | {o: float(x @ last[:, k] / (x @ x) * spread(B)) for k, o in enumerate(OUTCOMES)}}


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("check", "estimate"))
    a.add_argument("--panel", required=True)
    a.add_argument("--national", required=True, help="CSV with year, minimum_wage, december_inflation and activity_growth")
    a.add_argument("--checked", help="file written by `check`; `estimate` does not run without it")
    a.add_argument("--draws", type=int, default=DRAWS)
    a.add_argument("--samples", type=int, default=1000)
    a.add_argument("--out", type=Path)
    o = a.parse_args(argv)
    if o.what == "estimate" and not o.checked:
        raise SystemExit("--checked: the checks are read before the effect")
    d = Data(o.panel, o.national)
    got = check(d, o.draws, o.samples) if o.what == "check" else estimate(d, json.loads(Path(o.checked).read_text()), o.draws)
    text = json.dumps(got, indent=1) + "\n"
    o.out.write_text(text) if o.out else print(text, end="")


if __name__ == "__main__":
    main()
