"""Synthetic panel for the proof of concept of protocol v04 (E1 to E3): 23 made-up cities, 2007Q1 to 2026Q3.

python -I make_toy.py            writes signal.csv, none.csv and truth.csv
python -I make_toy.py check      builds the panel in memory, compares it with the files and checks what they promise

The two versions share inputs, noise, season and pandemic. In `signal`, building permits move employment and graduates move
participation, and the other inputs weigh little. In `none`, no input moves anything.
The seven blocks of protocol v04 are here, with the late starts of the real sources: a value that would not exist is an empty cell."""
import csv, hashlib, io, sys
from pathlib import Path
import numpy as np

HERE, SEED, C, T = Path(__file__).resolve().parent, 1701, 23, 79
REGION = ["Caribbean"] * 7 + ["Eastern"] * 4 + ["Central"] * 7 + ["Pacific"] * 4 + ["Bogota"]
BLOCKS = {"permits": ["permits_growth"], "demand, prices and money": ["activity_growth", "department_growth", "relative_inflation", "expected_growth", "policy_rate"], "taxes": ["income_tax_growth", "vat_growth"],
          "local structure": ["informality", "relative_minimum_wage"],
          "graduates": ["graduates_technical", "graduates_university", "graduates_postgraduate", "share_engineering", "share_health", "share_education", "share_business", "share_social", "share_other",
                        "private_university", "private_technical", "distance_programs"]}
EFFECT = {"employment": {"permits": .8, "demand, prices and money": .2, "taxes": .1, "local structure": -.15, "graduates": .1},  # points of the rate in one quarter, per unit of tanh(driver)
          "participation": {"permits": .1, "demand, prices and money": .15, "taxes": .05, "local structure": .1, "graduates": .8}}
NOISE = {"common": .15, "city": .35, "survey": .3}  # points; the first two belong to the state, the third only to what is observed


def ar(r, rho, shape):
    x = np.empty((T,) + shape); x[0] = r.normal(size=shape)
    for t in range(1, T): x[t] = rho * x[t - 1] + np.sqrt(1 - rho ** 2) * r.normal(size=shape)
    return x


def build():
    r = np.random.default_rng(SEED); one = np.ones((1, C)); q = np.arange(T) % 4; year = 2007 + np.arange(T) // 4
    wide = lambda x: x[:, None] * one  # noqa: E731
    yearly = lambda rho, shape: np.repeat(ar(r, rho, shape)[:20], 4, 0)[:T]  # noqa: E731
    d = {"permits": .32 * wide(ar(r, .75, ())) + .95 * ar(r, .67, (C,)), "graduates": yearly(.7, (C,))}
    activity, rate, income, vat = (ar(r, k, ()) for k in (.7, .95, .7, .7)); expected = .6 * activity + .8 * ar(r, .8, ())
    department, prices, informal, bite = yearly(.6, (C,)), ar(r, .85, (C,)), yearly(.9, (C,)), yearly(.8, (C,))
    d["demand, prices and money"] = (wide(activity + expected - rate) / np.sqrt(3) + (department - prices) / np.sqrt(2)) / np.sqrt(2)  # half national, half local
    d["taxes"], d["local structure"] = wide((income + vat) / np.sqrt(2)), (informal + bite) / np.sqrt(2)
    x = {"permits_growth": .41 * d["permits"], "activity_growth": 3 + 2.5 * wide(activity), "department_growth": 3 + 2.5 * department, "relative_inflation": .5 * prices, "expected_growth": 3 + 1.2 * wide(expected),
         "policy_rate": wide(np.clip(6 + 2.2 * rate, .5, None)), "income_tax_growth": wide(5 + 6 * income), "vat_growth": wide(4 + 5 * vat),
         "informality": r.uniform(38, 68, C) + 1.5 * informal, "relative_minimum_wage": r.uniform(.62, .95, C) + .02 * bite}
    when = year * 4 + q  # first quarter with a value: prices of ten cities, the forecasts of the IMF, and what is known one year late
    for k, first, cities in (("relative_inflation", 2010 * 4, slice(13, None)), ("expected_growth", 2008 * 4 + 1, slice(None)), ("department_growth", 2007 * 4 + 1, slice(None)), ("informality", 2008 * 4, slice(None)), ("relative_minimum_wage", 2008 * 4, slice(None))):
        x[k][when < first, cities] = np.nan
    size, g = r.uniform(.5, 1.8, C), d["graduates"]
    for k, m in (("technical", 6), ("university", 8), ("postgraduate", 3)): x[f"graduates_{k}"] = m * size * np.exp(.15 * g + .03 * yearly(.7, (C,)))
    w = np.exp(r.normal(size=(6, C)) * .3 + np.stack([.05 * yearly(.7, (C,)) for _ in range(6)], 0).transpose(1, 0, 2)); w /= w.sum(1, keepdims=True)
    for i, k in enumerate(("engineering", "health", "education", "business", "social", "other")): x[f"share_{k}"] = w[:, i]
    for k in ("private_university", "private_technical", "distance_programs"): x[k] = 1 / (1 + np.exp(-(r.normal(size=C) + .1 * yearly(.7, (C,)))))
    p0, u0 = r.uniform(58, 70, C), np.array([{"Caribbean": 10.7, "Eastern": 12.7, "Central": 13.7, "Pacific": 15.6, "Bogota": 9.8}[k] for k in REGION]) + r.normal(size=C)
    base = np.stack([p0 * (1 - u0 / 100), p0])
    season = np.array([[-1.0, -.1, .2, .9], [-.3, -.1, .1, .3]])[:, :, None] * r.uniform(.6, 1.4, C)  # employment, participation
    shock = np.zeros((2, T)); i = list(zip(year, q)); shock[:, i.index((2020, 1))] = -11, -8  # second quarter of 2020; it fades by a third each quarter
    noise = NOISE["common"] * r.normal(size=(2, T, 1)) + NOISE["city"] * r.normal(size=(2, T, C)); survey = NOISE["survey"] * r.normal(size=(2, T, C))
    parts = np.array([[EFFECT[m][b] * np.tanh(d[b]) for b in BLOCKS] for m in EFFECT])  # margin, input, quarter, city: what the inputs of quarter t do to t+1
    out = {}
    for name, on in (("signal", 1.), ("none", 0.)):
        z, bad = np.zeros((2, T, C)), np.zeros((2, T))
        for t in range(1, T):
            z[:, t] = .7 * z[:, t - 1] + on * parts[:, :, t - 1].sum(1) + noise[:, t]; bad[:, t] = .67 * bad[:, t - 1] + shock[:, t]
        out[name] = base[:, None] + z + season[:, q] + bad[:, :, None] + survey
    force = r.uniform(100, 900, C) * 1.012 ** (np.arange(T)[:, None] / 4)  # thousands of persons
    return {"year": year, "q": q, "x": x, "parts": parts, "rates": out, "force": force}


def text(rows):
    f = io.StringIO(); csv.writer(f, lineterminator="\n").writerows(rows); return f.getvalue()


def files(b):
    key = lambda t, c: [f"C{c + 1:02d}", REGION[c], f"{b['year'][t]}Q{b['q'][t] + 1}", int(b["year"][t] in (2020, 2021)), int(b["year"][t] >= 2021)]  # noqa: E731
    cols, out = list(b["x"]), {}
    for n, (e, p) in b["rates"].items():
        out[f"{n}.csv"] = text([["city", "region", "quarter", "pandemic", "new_frame", "employment", "participation", "unemployment", "labor_force"] + cols] +
                               [key(t, c) + [f"{v:.6f}" for v in (e[t, c], p[t, c], 100 * (1 - e[t, c] / p[t, c]), b["force"][t, c])] + ["" if np.isnan(b["x"][k][t, c]) else f"{b['x'][k][t, c]:.6f}" for k in cols] for c in range(C) for t in range(T)])
    out["truth.csv"] = text([["city", "quarter"] + [f"{m}: {k}" for m in EFFECT for k in BLOCKS]] + [[f"C{c + 1:02d}", key(t, c)[2]] + [f"{v:.6f}" for v in b["parts"][:, :, t, c].ravel()] for c in range(C) for t in range(T)])
    return out


def margins(e0, p0, e1, p1): return -50 * (1 / p0 + 1 / p1) * (e1 - e0), -50 * (e0 + e1) * (1 / p1 - 1 / p0)


def check(b, got):
    r = {"files equal to a new build": all((HERE / k).read_text() == v for k, v in got.items()), "empty cells": {k: int(np.isnan(v).sum()) for k, v in b["x"].items() if np.isnan(v).any()}}
    lead = np.abs(b["parts"]).argmax(1); names = list(BLOCKS)
    for i, m in enumerate(EFFECT): r[f"share of cases led in {m}"] = {names[k]: round(float((lead[i] == k).mean()), 2) for k in range(5) if (lead[i] == k).any()}
    keep = ~np.isin(b["year"][1:], (2020, 2021)) & ~np.isin(b["year"][:-1], (2020, 2021))
    for n, (e, p) in b["rates"].items():
        u = 100 * (1 - e / p); me, mp = margins(e[:-1], p[:-1], e[1:], p[1:])
        assert np.abs(me + mp - np.diff(u, axis=0)).max() < 1e-10 and (e < p).all() and p.max() < 100
        fit = {}
        for i, (m, y) in enumerate((("employment", np.diff(e, axis=0)), ("participation", np.diff(p, axis=0)))):
            y = y - np.stack([y[keep & (b["q"][1:] == k)].mean(0) for k in range(4)])[b["q"][1:]]; s = b["parts"][i].sum(0)[:-1]
            fit[m] = round(float(np.corrcoef(y[keep].ravel(), s[keep].ravel())[0, 1]), 2)
        r[n] = {"correlation of the quarterly change with what the inputs do": fit, "unemployment, 1% and 99%": [round(float(v), 1) for v in np.percentile(u[:, :], (1, 99))],
                "sd of yearly change of unemployment, without 2020 to 2022": round(float((u[4:] - u[:-4])[~np.isin(b["year"][4:], (2020, 2021, 2022))].std()), 2), "mean unemployment of 2020Q2": round(float(u[53].mean()), 1)}
    return r


if __name__ == "__main__":
    b = build(); got = files(b)
    if sys.argv[1:] != ["check"]:
        for k, v in got.items(): (HERE / k).write_text(v)
    import json
    print(json.dumps(check(b, got), indent=1)); print({k: hashlib.sha256(v.encode()).hexdigest()[:12] for k, v in got.items()})
