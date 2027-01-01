"""Pieces of the approved plan that need no training: they are read from stored runs, the panel and the survey tables.

python scripts/analysis/so3_plan_pieces.py PIECE...     plane order attention states pandemic payroll wage
Writes City-Margins/Results/real-2026-r3/restored/plan-<piece>.json. Every piece was read after the results of the study were known and
carries no verdict. The estimators are those of effects.py (Eqs. 14 to 16) and wage.py (Eqs. 27 and 28)."""
import csv
import json
import os
import sys
import unicodedata
from itertools import permutations
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / "src"))
from City_Margins import effects as F  # noqa: E402
from City_Margins import reasons as R  # noqa: E402
from City_Margins import wage as G  # noqa: E402
from City_Margins.margins import margins  # noqa: E402
from City_Margins_Benchmark import people as H  # noqa: E402
from City_Margins_Benchmark import readings as Q  # noqa: E402
from City_Margins_Benchmark import score as K  # noqa: E402
from so3_baselines.panel import read  # noqa: E402

RUNS, CACHE = W / "City-Margins/Results/real-2026-r3", Path.home() / ".cache/so3-sources"
PANEL, PRE = W / "datasets/so3-city-panel/panel-2007-2026.csv", W / "datasets/so3-city-panel/panel-2007-2012.csv"
MAIN = ("payroll cut", "migration", "pandemic", "recent")
LEVELS = [["demand, prices and money"], ["permits", "taxes", "graduates", "local structure"], ["employment history", "participation history"]]
plain = lambda s: "".join(c for c in unicodedata.normalize("NFD", str(s)) if unicodedata.category(c) != "Mn").upper().replace("A.M.", "").replace("D.C.", "").strip(" *.")


def origins(z, key):
    return sorted(int(k.split()[0]) for k in z.files if k.endswith(f" {key}"))


def plane():
    """Forecast and observed margins of the change one and four quarters ahead, by period."""
    panel = read(PANEL)
    said = K.coherent(panel, np.load(RUNS / "forecasts.npz")["changes"].mean(1).mean(0))
    e, p, out = panel.rates[K.E], panel.rates[K.P], {}
    for h in (1, 4):
        seen = np.stack(margins(e[:-h], p[:-h], e[h:], p[h:]))
        told = np.stack(margins(e[:-h], p[:-h], said[K.E, :-h, :, h - 1], said[K.P, :-h, :, h - 1]))
        for name in MAIN:
            k = Q.in_period(panel, name)[h:]
            a, b = seen[:, k].reshape(2, -1), told[:, k].reshape(2, -1)
            ok = np.isfinite(a).all(0) & np.isfinite(b).all(0)
            a, b = a[:, ok], b[:, ok]
            out[f"{name}, {h}"] = {"cases": int(ok.sum()), "observed": a.round(4).tolist(), "forecast": b.round(4).tolist(),
                                   "correlation": [float(np.corrcoef(a[i], b[i])[0, 1]) for i in range(2)], "spread of the forecast over the observed one": (b.std(1) / a.std(1)).tolist(),
                                   "same quadrant": float((np.sign(a) == np.sign(b)).all(0).mean()),
                                   "margins of opposite signs, observed and forecast": [float((x[0] * x[1] < 0).mean()) for x in (a, b)]}
    return out


def ordered(v, levels, names):
    """Shapley parts [case, block, margin] over the orders that respect the levels (asymmetric Shapley values)."""
    code = lambda s: int(sum(1 << (R.J - 1 - j) for j in s))
    out, before = np.zeros((len(v), R.J, v.shape[-1])), []
    for level in levels:
        group = [names.index(k) for k in level]
        orders = list(permutations(group))
        for order in orders:
            seen = list(before)
            for j in order:
                out[:, j] += (v[:, code([*seen, j])] - v[:, code(seen)]) / len(orders)
                seen.append(j)
        before += group
    return out


def order():
    panel, z, names = read(PANEL), np.load(RUNS / "reasons.npz"), list(R.BLOCKS)
    at, rows = origins(z, "set_values"), []
    for o in at:
        v, phi = z[f"{o} set_values"].astype(float).mean(1), z[f"{o} phi"][0]
        assert np.abs(R.parts_of(v) - phi).max() < 1e-3, (o, np.abs(R.parts_of(v) - phi).max())
        new = ordered(v, LEVELS, names)
        assert np.abs(new.sum(1) - phi.sum(1)).max() < 1e-3
        rows.append((phi, new))
    phi, new = (np.stack(x) for x in zip(*rows))  # origin, city, block, margin
    a, b = np.abs(phi[:, :, R.SURVEY:]), np.abs(new[:, :, R.SURVEY:])
    changed = a.argmax(2) != b.argmax(2)
    years = np.array([(panel.quarters[o] + 1) // 4 for o in at])
    return {"levels": LEVELS, "quarters": len(at), "first and last quarter": [panel.label(at[0] + 1), panel.label(at[-1] + 1)], "leading group changes": float(changed.mean()),
            "by margin": dict(zip(("employment", "participation"), changed.mean((0, 1)).tolist())), "by year": {str(y): float(changed[years == y].mean()) for y in np.unique(years)},
            "mean size of a part": float(a.mean()), "mean change of a part": float(np.abs(new - phi)[:, :, R.SURVEY:].mean()),
            "sign of the leading group kept": float((np.sign(np.take_along_axis(phi[:, :, R.SURVEY:], a.argmax(2)[:, :, None], 2)) == np.sign(np.take_along_axis(new[:, :, R.SURVEY:], a.argmax(2)[:, :, None], 2))).mean()),
            "mean size by block, usual": dict(zip(names, np.abs(phi).mean((0, 1, 3)).tolist())), "mean size by block, ordered": dict(zip(names, np.abs(new).mean((0, 1, 3)).tolist()))}


def attention():
    """Attention of the window of a rate to the other series, by city and group.

    The first two tokens are the two other rates, which differ between the networks of unemployment and of participation, so they form one group.
    The window of the rate itself does not pass through this attention. Attention and parts are compared over the input groups only."""
    panel, z, names = read(PANEL), np.load(RUNS / "reasons.npz"), list(R.BLOCKS)[2:]
    at = origins(z, "attention")
    w = np.stack([z[f"{o} attention"] for o in at]).astype(float)  # origin, network, city, token
    owner = np.array([0, 0, *(R.owners(panel.input_names) - 1)])
    assert len(owner) == w.shape[-1] and set(owner) == set(range(R.J - 1)), (owner, w.shape)
    group = np.stack([w[..., owner == j].sum(-1) for j in range(R.J - 1)], -1)
    count, mean = np.bincount(owner), group.mean((0, 1))
    phi = np.stack([np.abs(z[f"{o} phi"][0]).mean(-1) for o in at])[..., 2:]  # origin, city, input group
    share = phi / phi.sum(-1, keepdims=True)
    own = group[..., 1:].mean(1)
    own = own / own.sum(-1, keepdims=True)
    flat = lambda x: (x - x.mean((0, 1))).ravel()
    return {"quarters": len(at), "groups": ["two other rates", *names], "series by group": count.tolist(), "cities": list(panel.cities), "regions": list(panel.regions), "sum of the weights": float(w.sum(-1).mean()),
            "share by city and group": mean.tolist(), "share by group": mean.mean(0).tolist(), "even share by group": (count / count.sum()).tolist(),
            "share by network and group": group.mean((0, 2)).tolist(), "spread between cities, by group": mean.std(0).tolist(), "spread between quarters, by group": group.mean((1, 2)).std(0).tolist(),
            "input groups only": {"names": names, "attention": own.mean((0, 1)).tolist(), "parts": share.mean((0, 1)).tolist(), "same leading group": float((own.argmax(-1) == share.argmax(-1)).mean()),
                                  "correlation over cities and quarters, without the mean of each group": float(np.corrcoef(flat(own), flat(share))[0, 1])}}


def two(x):
    """Two principal components of the standardized rows, with the share of variance of each."""
    x = np.nan_to_num((x - np.nanmean(x, 0)) / np.where(np.nanstd(x, 0) > 0, np.nanstd(x, 0), 1))
    x = x - x.mean(0)
    u, s, v = np.linalg.svd(x, full_matrices=False)
    sign = np.sign(v[np.arange(2), np.abs(v[:2]).argmax(1)])
    return u[:, :2] * s[:2] * sign, (s ** 2 / (s ** 2).sum())[:2]


def states():
    """City states up to 2012 and categories learned by the transformer for tables, on two principal components."""
    d, learned = H.load(CACHE / "people/groups.npz"), H.load(CACHE / "people/smooth-transformer.npz")
    keep = d["quarters"] <= 2012 * 4 + 3
    _, e, p = H.group_rates(d["sums"][keep])
    x = np.concatenate([e, p], -1)
    xy, share = two(x.reshape(-1, 24))
    xy = xy.reshape(*x.shape[:2], 2)
    panel = read(PANEL)
    region = {plain(c): r for c, r in zip(panel.cities, panel.regions)}
    g = np.array([region[plain(c)] for c in d["cities"]])
    c = xy.mean(0)
    between = lambda lab: sum((lab == r).sum() * ((c[lab == r].mean(0) - c.mean(0)) ** 2).sum() for r in np.unique(lab)) / ((c - c.mean(0)) ** 2).sum()
    rng, own = np.random.default_rng(1701), between(g)
    deal = np.array([between(rng.permutation(g)) for _ in range(9999)])
    out = {"quarters": int(keep.sum()), "cities": d["cities"].tolist(), "regions": g.tolist(), "variance of the two components": share.tolist(), "points": xy.round(4).tolist(),
           "variance between cities": float(((c - xy.mean((0, 1))) ** 2).sum() * len(xy) / ((xy - xy.mean((0, 1))) ** 2).sum()),
           "variance of the city means between regions": float(own), "random groups": float(deal.mean()), "probability": float((1 + (deal >= own - 1e-12).sum()) / 10000)}
    out["categories"] = {k: {"count": len(v), "width": v.shape[1], "variance of the two components": two(v)[1].tolist(), "points": two(v)[0].round(4).tolist()} for k, v in learned.items() if k.startswith("category ") and len(v) > 4}
    return out


def service_share(cities):
    """Share of employment in accommodation, arts and other services, mean of 2019 (%), from the annex of the survey."""
    rows = [list(r) for r in F.xlsx_rows(CACHE / "anex-GEIH-oct2026.xlsx", "Ocupados 23 Ciudades_rama_Trim")]
    names, D, city, years = {plain(c) for c in cities}, {}, None, []
    for i, r in enumerate(rows):
        if r and r[0] and plain(r[0]) == "CONCEPTO":
            above = [x for x in (rows[i - 1], rows[i - 2]) if x and x[0] and "SERIE" not in plain(x[0])]
            city, y, years = plain(above[0][0]), None, []
            for v, q in zip(r[1:], rows[i + 1][1:]):
                y = int(str(v)[:4]) if v not in (None, "") else y
                years.append((y, str(q).replace(" ", "")))
        elif r and r[0] and city in names and years:
            v = [float(x) for (y, q), x in zip(years, r[1:]) if y == 2019 and q in ("Ene-Mar", "Abr-Jun", "Jul-Sep", "Oct-Dic")]
            if len(v) == 4:
                D.setdefault(city, {})[plain(r[0])[:14].strip()] = np.mean(v)
    assert set(D) == names, names - set(D)
    get = lambda d, start: next(v for k, v in d.items() if k.startswith(start))
    return np.array([100 * (get(D[plain(c)], "ALOJAMIENTO Y") + get(D[plain(c)], "ACTIVIDADES AR")) / get(D[plain(c)], "POBLACION OCUP") for c in cities])


def base_values():
    pre = read(PRE)
    return F.city_values(pre, W / "scripts/analysis/so3_city_exposures.csv", CACHE / "survey-2007-2012.csv", CACHE / "anex-PIBDep-Activecono-2025pr.xlsx")


def said(got):
    return dict(zip(F.MARGINS, got["effect"]))


def pandemic():
    """Change from 2019 to 2020 by the exposure of the sectors. The exposure is its own dose. Exploratory, planned as such."""
    panel, values = read(PANEL), base_values()
    x, y = service_share(panel.cities), F.change(panel, 2019, 2020)
    y4, regions = {}, np.array(panel.regions)
    controls = {"payroll and migration": ("payroll_2012", "ven_2019"), "none": ()}
    out = {"exposure": dict(zip(panel.cities, x.round(2).tolist())), "quartile distance": float(np.subtract(*np.percentile(x, [75, 25]))), "mean change": dict(zip(F.MARGINS, y.mean(0).tolist())),
           "effect": {k: said(F.effect(y, x, x, F.matrix(values, v, np.ones(len(x), bool)))) for k, v in controls.items()}}
    for name, a, b in (("false date 2018 to 2019", 2018, 2019), ("false date 2017 to 2018", 2017, 2018)):
        y4[name] = said(F.effect(F.change(panel, a, b), x, x, F.matrix(values, controls["payroll and migration"], np.ones(len(x), bool))))
    out["false dates"] = y4
    out["without one region"] = {r: said(F.effect(y[regions != r], x[regions != r], x[regions != r], F.matrix(values, controls["payroll and migration"], regions != r))) for r in sorted(set(regions))}
    return out


def yearly_sums(cities):
    """Weighted persons by year [city, group, state], in the order of `cities`."""
    d = H.load(CACHE / "people/groups.npz")
    at = [[plain(c) for c in d["cities"]].index(plain(c)) for c in cities]
    return lambda year, quarters=(0, 1, 2, 3): d["sums"][(d["quarters"] // 4 == year) & np.isin(d["quarters"] % 4, quarters)].sum(0)[at]


def parts_between(a, b):
    """[city, (behavior by group shown, composition in total), margin]: points of unemployment."""
    x = H.decompose(a, b)  # part, city, margin, group
    s = H.shown(x)
    return np.concatenate([np.moveaxis(s[0], -1, 1), x[1].sum(-1)[:, None]], 1), x.sum((0, -1))


KINDS = (*(f"behavior, {g}" for g in H.SHOWN), "composition, all groups")


def payroll():
    """Persons beside the payroll cut: the estimate of the article on each part of the change from 2012 to 2015."""
    panel, values, s = read(PANEL), base_values(), F.SHOCKS["payroll"]
    sums = yearly_sums(panel.cities)
    parts, total = parts_between(sums(s["base"]), sums(s["end"]))
    Z, keep = F.matrix(values, F.PROTOCOL["payroll"], np.ones(len(panel.cities), bool)), values
    run = lambda y: F.effect(y, keep[s["dose"]], keep[s["exposure"]], Z)["effect"]
    official = F.change(panel, s["base"], s["end"])
    both = np.column_stack([total, total.sum(1)])
    return {"difference with the official margins, mean absolute": np.abs(both - official).mean(0).tolist(), "official rates": dict(zip(F.MARGINS, run(official))), "persons, whole change": dict(zip(F.MARGINS, run(both))),
            "parts": {k: dict(zip(F.MARGINS, run(np.column_stack([parts[:, i], parts[:, i].sum(1)])))) for i, k in enumerate(KINDS)}}


def wage():
    """Persons beside the rises of the minimum wage: the estimate of the article on each part of the yearly changes."""
    d = G.Data(PANEL, RUNS / "wage/national.csv")
    Y, B, g = d.changes(G.YEARS), d.bites(G.YEARS), d.rises(G.YEARS)
    unit, sums = G.spread(B) * g.mean(), yearly_sums(d.cities)
    got = [parts_between(sums(y - 1), sums(y)) for y in G.YEARS]
    parts, total = np.stack([x[0] for x in got], 1), np.stack([x[1] for x in got], 1)  # city, year, kind, margin
    whole = lambda x: np.concatenate([x, x.sum(-1, keepdims=True)], -1)
    keep = ("estimate", "interval", "p", "zero inside", "largest allowed")
    run = lambda y: {o: {k: v[k] for k in keep} for o, v in G.read_all(y, B, g, unit, (), 4999).items()}
    return {"unit": unit, "difference with the official margins, mean absolute": np.abs(whole(total) - Y).mean((0, 1)).tolist(), "official rates": run(Y), "persons, whole change": run(whole(total)),
            "parts": {k: run(whole(parts[:, :, i])) for i, k in enumerate(KINDS)}}


if __name__ == "__main__":
    for name in sys.argv[1:]:
        got = {"analysis": "planned in proposal r11 or protocol v09; read after the results of the study were known; no verdict"} | globals()[name]()
        (RUNS / f"restored/plan-{name}.json").write_text(json.dumps(got, indent=1, default=float) + "\n")
        print(name, "stored", flush=True)
