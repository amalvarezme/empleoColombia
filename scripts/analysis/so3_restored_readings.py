"""Readings of the plan of the study that were calculated, or follow from stored forecasts, and are not in the article.

Run from the workspace: python scripts/analysis/so3_restored_readings.py
Writes City-Margins/Results/real-2026-r3/restored/readings.json and the LaTeX tables of output/supplement/tables/. Nothing is trained.
No verdict and no test is added: a test appears only where the protocol made it one. Code of the study is imported, never written again:
score.py, scores.py, readings.py and people.py of `src`."""
import os

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
RUNS = W / "City-Margins/Results/real-2026-r3"
OUT, TABLES = RUNS / "restored", W / "output/supplement/tables"
PANEL = W / "datasets/so3-city-panel/panel-2007-2026.csv"
CACHE, LOGS = Path.home() / ".cache/so3-sources", Path.home() / ".cache/so3-runs"
sys.dont_write_bytecode = True
sys.path.insert(0, str(W / "src"))

from City_Margins import scores as S  # noqa: E402
from City_Margins.identity import employment, unemployment  # noqa: E402
from City_Margins.margins import dominant, margins  # noqa: E402
from City_Margins.reasons import BLOCKS  # noqa: E402
from City_Margins_Benchmark import people as H  # noqa: E402
from City_Margins_Benchmark import readings as Q  # noqa: E402
from City_Margins_Benchmark import score as K  # noqa: E402
from so3_baselines import linear_panel, statistical  # noqa: E402
from so3_baselines.panel import PANDEMIC, absolute_errors, read, scored  # noqa: E402

U, E, P = K.U, K.E, K.P
MAIN_PERIODS = ("payroll cut", "migration", "pandemic", "recent")
CITY = {"Bogota": "Bogot\\'a", "Cucuta": "C\\'ucuta", "Quibdo": "Quibd\\'o", "Medellin": "Medell\\'in", "Ibague": "Ibagu\\'e", "Monteria": "Monter\\'ia", "Popayan": "Popay\\'an"}
EXAMPLES = ("Bogota", "Cucuta", "Quibdo", "Manizales")
load = lambda p: json.loads(Path(p).read_text())
npz = lambda p: dict(np.load(p))


def subset(panel, cs):
    """The panel of some cities only, so that the functions of the study can be read by region."""
    return replace(panel, cities=tuple(panel.cities[c] for c in cs), rates=panel.rates[:, :, cs], flags=panel.flags[:, :, cs], inputs=panel.inputs[:, :, cs],
                   regions=tuple(panel.regions[c] for c in cs), labor_force=panel.labor_force[:, cs])


def stored_of(reasons, cs):
    return {k: (v[:, cs] if k.split()[1] in ("phi", "confirmed", "confirmed_whole", "value", "base") else v) for k, v in reasons.items()
            if k.split()[1] in ("phi", "confirmed", "confirmed_whole", "value", "base", "change")}


# 1. Contradictions of the rates forecast apart


def contradictions(panel, free):
    masks = {"47 quarters": scored(panel), "55 quarters": scored(panel, True), "2013 to 2019": scored(panel) & (panel.quarters < 2020 * 4),
             "2022 to 2026": scored(panel) & (panel.quarters >= 2022 * 4)}

    def summary(x):
        x = x[~np.isnan(x)]
        return {"cases": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)), "largest": float(x.max()),
                **{f"share above {t}": float((x > t).mean()) for t in (.05, .1, .5)}}

    out = {}
    for h in (1, 4):
        gap = np.full(panel.rates.shape[1:], np.nan)
        f = free[..., h - 1]
        gap[h:] = np.abs(f[U] - unemployment(f[E], f[P]))[:-h]
        other = np.full(panel.rates.shape[1:], np.nan)
        other[h:] = np.abs(f[E] - employment(f[U], f[P]))[:-h]  # the same break, in points of the employment rate
        out[f"{h} quarters ahead"] = {name: summary(gap[m]) for name, m in masks.items()} | {
            "in points of the employment rate": {name: summary(other[m]) for name, m in masks.items()},
            "by city, 47 quarters": {c: summary(gap[masks["47 quarters"], i]) for i, c in enumerate(panel.cities)}}
    return out


# 2. Table by city


def cities(panel, scores, sources):
    by_city = scores["main"]["E1, by city"]
    old = dict(zip(sources["names"].tolist(), sources["changes"]))["inputs of version 03"]
    less = K.by_city(panel, {"without": K.coherent(panel, old.mean(1).mean(0))}, scored(panel))
    out = {}
    for c, got in by_city.items():
        refs = {k: got[k] for k in K.CONDITIONS}
        best = min(refs, key=lambda k: refs[k]["points"])
        out[c] = {"FORCE-Col": got["reference"], "best reference": {"method": best, **refs[best]}, "without the added inputs": less[c]["without"],
                  "a reference has a lower error": refs[best]["points"] < got["reference"]["points"]}
    persons = [v["FORCE-Col"]["persons, thousands"] for v in out.values()]
    return {"rule": "error in points times the labor force of the quarter (thousands of persons) over 100, then the mean over the 47 quarters",
            "median persons, thousands": float(np.median(persons)), "cities with a reference below FORCE-Col": sorted(c for c, v in out.items() if v["a reference has a lower error"]), "cities": out}


# 3. H1, H2 and H5 by region and by period


def hypotheses(panel, forecasts, reasons):
    q = panel.quarters
    periods = {"all 47 quarters": scored(panel)} | {p: Q.in_period(panel, p) & scored(panel, p == "pandemic") for p in MAIN_PERIODS}
    regions = {"all cities": list(range(len(panel.cities)))} | {r: [i for i, x in enumerate(panel.regions) if x == r] for r in sorted(set(panel.regions))}

    def read_one(cs, mask):
        sub = subset(panel, cs)
        fc = {k: v[:, :, cs] for k, v in forecasts.items()}
        a = K.accuracy(sub, fc, mask)
        refs = {k: a["errors"][k]["unemployment"] for k in K.CONDITIONS}
        best = min(refs, key=refs.get)
        diff = {k: a["tests"][f"unemployment against {k}"]["mean"] for k in K.CONDITIONS}
        n = K.names(sub, fc["reference"], mask)
        d = K.divided(sub, stored_of(reasons, cs), mask)
        return {"cities": len(cs), "quarters": int(mask.sum()), "years": len(np.unique(q[mask] // 4)),
                "H1": {"cases": int(mask.sum()) * len(cs), "error of unemployment, FORCE-Col": a["errors"]["reference"]["unemployment"], "best reference": best,
                       "error of the best reference": refs[best], "extra error of employment against the free version, mean of years": a["tests"]["employment against free"]["mean"],
                       "FORCE-Col minus each reference, mean of years": diff, "FORCE-Col minus the closest reference, mean of years": max(diff.values())},
                "H2": {"cases": n["cases"], "share named": n["share"], "difference against each reference, mean of years": {k: v["mean"] for k, v in n["tests"].items()}},
                "H5": {"confirmed cases": d["cases"], "share confirmed": d["share confirmed"], "agreement": d["agreement"],
                       "divided minus undivided, mean of years": d["tests"]["undivided"]["mean"], "divided minus one reason of opposite sign, mean of years": d["tests"]["one reason, opposite sign"]["mean"],
                       "leading group of the divided reason": d["leading block"], "leading group, undivided": d["leading block, undivided"]}}

    return {"by period": {p: read_one(regions["all cities"], m) for p, m in periods.items()},
            "by region, 47 quarters": {r: read_one(cs, periods["all 47 quarters"]) for r, cs in regions.items()},
            "by region and period": {r: {p: read_one(cs, periods[p]) for p in MAIN_PERIODS} for r, cs in regions.items() if r != "all cities"}}


# 4. Margins of opposite sign


def opposite(panel, survey):
    """The rule of so3_opposite_margins.py, read by region and by the period of the last quarter of the yearly change."""
    u, e, p = panel.rates
    calm = ~np.isin(panel.quarters, PANDEMIC)

    def signs(e, p):
        a = np.stack(margins(e[:-4], p[:-4], e[4:], p[4:]))
        return np.where(~np.isnan(a[0]), np.sign(a[0]) * np.sign(a[1]) < 0, np.nan)

    seen = signs(e, p)
    noise = Q.draw_error(Q.survey_error(panel, survey), np.random.default_rng(Q.SEED), 1000)
    flat = lambda r: np.nanmean(r[calm], 0)[None, :, None]  # no real change: every city stays at its own mean
    alone = signs(flat(e) + noise[:, :, 0], flat(p) + noise[:, :, 1])
    both = calm[4:] & calm[:-4]
    windows = {"all, without 2020 and 2021 at either end": both}
    for name in Q.PERIODS:
        k = Q.in_period(panel, name)[4:]
        windows[name] = k if name == "pandemic" else k & both
    out = {}
    for region in ("all cities", *sorted(set(panel.regions))):
        cs = [i for i, x in enumerate(panel.regions) if region in ("all cities", x)]
        out[region] = {}
        for name, m in windows.items():
            o, a = seen[np.ix_(m, cs)], alone[np.ix_(m, cs)]
            out[region][name] = {"changes": int((~np.isnan(o)).sum()), "observed": float(np.nanmean(o)), "survey error alone": float(np.nanmean(a)),
                                 "survey error alone, 2.5 and 97.5 percentiles of draws": np.percentile(np.nanmean(a, (0, 1)), [2.5, 97.5]).tolist()}
    return out


# 5 and 12. Phases, turn, energy, and the paths of the four cities


def plane_and_phases(panel, forecasts, reasons, stored, survey):
    error = Q.survey_error(panel, survey)
    phases = Q.phases(panel, forecasts["reference"], error)
    assert phases == stored["phases"], "the phases differ from readings.json"
    got = Q.energy(panel, reasons)
    table = Q.energy_table(panel, got)
    for a, b in zip(table, stored["energy"]["table"]):
        assert a["block"] == b["block"] and a["phase"] == b["phase"] and abs(a["energy added"] - b["energy added"]) < 1e-9
    plane = {}
    for k, v in stored["plane"].items():
        low, high = v["walks, common part"]["turn, 2.5th and 97.5th percentiles"]
        plane[k] = {x: v[x] for x in ("quarters", "cases", "decay", "turn", "smallest eigenvalue of R", "largest eigenvalue of R", "return earned", "turn beyond the walks")} | {
            "turn of walks without return, 2.5th and 97.5th percentiles": [low, high], "decay of walks without return, 95th percentile": v["walks, common part"]["decay, 95th percentile"],
            "share of walks with R positive semidefinite": v["walks, common part"]["share with R positive semidefinite"],
            "rate that leads by the sign of the turn": "employment" if v["turn"] > 0 else "participation"}
    s = np.stack([panel.rates[E], panel.rates[P]], -1)
    base = Q.usual(s, panel.quarters)
    x, _ = Q.plane_states(s, panel.quarters, 5, 4)
    scale = Q.scales(s - base)
    paths = {}
    for city in EXAMPLES:
        c = panel.cities.index(city)
        paths[city] = {}
        for period in MAIN_PERIODS:
            at = np.flatnonzero(Q.in_period(panel, period) & np.isfinite(x[:, c]).all(-1))
            seen = [{"quarter": panel.label(t), "state": x[t, c].round(6).tolist()} for t in at]
            said = []
            for t in at:
                f = forecasts["reference"][[E, P], t - 1, c, 0]
                if np.isfinite(f).all() and np.isfinite(scale[t - 1, c]).all():
                    said.append({"quarter": panel.label(t), "from": x[t - 1, c].round(6).tolist(), "to": ((f - base[t, c]) / scale[t - 1, c]).round(6).tolist()})
            origin = panel.label(at[-1] - 1)
            w = got["parts"][got["origins"].index(at[-1] - 1), c]
            j = int(np.abs(w).argmax())
            paths[city][period] = {"observed": seen, "forecast one quarter ahead": said,
                                   "block with most energy at the last origin": {"origin": origin, "block": list(BLOCKS)[j], "energy": float(w[j])}}
    return {"phases by period": phases, "plane": plane, "energy by group and phase": table, "paths of the four cities": paths}


# 6. Usual and recent, past growth, slowdown


def economic(stored):
    return {"usual and recent": {h: stored["usual and recent"][h] for h in ("1", "4")},
            "usual and recent with terms for the quarter of the year": {h: load(RUNS / "readings/usual-season.json")[h] for h in ("1", "4")},
            "slope of later unemployment on past growth of the department": stored["past growth"], "response to a change of growth": stored["slowdown"]["response"],
            "origins of the response": stored["slowdown"]["origins"]}


# 7. H2 four quarters ahead, dominant margin and leading reasons by period


def margin_reading(panel, forecasts, scores, byp):
    e, p = panel.rates[E], panel.rates[P]
    periods = {name: Q.in_period(panel, name) for name in Q.PERIODS}
    out = {"H2, four quarters ahead": {k: scores[k]["E2, 4 quarters"] for k in ("main", "with 2020 and 2021")}, "by period": {}}
    for name, k in periods.items():
        row = {}
        for h in (1, 4):
            m = np.stack(margins(e[:-h], p[:-h], e[h:], p[h:]))[:, k[h:]]
            size = np.abs(m).sum(0)
            d = dominant(m[0], m[1])
            row[f"observed, {h} quarters"] = {"cases": int((size >= 1).sum()), "share with employment dominant, changes of one point or more": float((d[size >= 1] == 0).mean()),
                                               "share with employment dominant, all changes": float((d[~np.isnan(size)] == 0).mean()), "all changes": int((~np.isnan(size)).sum())}
        if name in MAIN_PERIODS:
            mask = k & scored(panel, name == "pandemic")
            four = K.names(panel, forecasts["reference"], mask, horizon=4)
            row["forecaster names it, 1 quarter"] = {"cases": byp[name]["H2"]["cases"], "share": byp[name]["H2"]["share named"]}
            row["forecaster names it, 4 quarters"] = {"cases": four["cases"], "share": four["share"]}
            row["leading group of the divided reason"] = byp[name]["H5"]["leading group of the divided reason"]
            row["leading group, undivided"] = byp[name]["H5"]["leading group, undivided"]
        out["by period"][name] = row
    return out


# 8. Division by group of people, with intervals of the period means


def people_city(d, first, quarters, h, draws, seed, city):
    """The draws of people.city_intervals, kept: observed parts [pair, margin, part, group] and the same by draw."""
    rng = np.random.default_rng([seed, city])
    observed, drawn = np.zeros((quarters, 12, 3)), np.zeros((draws, quarters, 12, 3))
    code, when = H.group_of(d) * 3 + d["state"], d["t"].astype(int) - first
    for t in range(quarters):
        m = when == t
        c, w, n = code[m], d["w"][m], int(m.sum())
        observed[t] = np.bincount(c, w, 36).reshape(12, 3)
        for b in range(draws):
            i = rng.integers(n, size=n)
            drawn[b, t] = np.bincount(c[i], w[i], 36).reshape(12, 3)
    point = np.moveaxis(H.shown(H.decompose(observed[:-h], observed[h:])), 0, -2)
    again = np.moveaxis(H.shown(H.decompose(drawn[:, :-h], drawn[:, h:])), 0, -2)
    return point, again


def people(panel):
    d = H.load_persons(CACHE / "people")
    first = int(d["t"].min())
    quarters, n = int(d["t"].max()) - first + 1, int(d["city"].max()) + 1
    jobs = [{k: d[k][d["city"] == c] for k in ("t", "w", "sex", "age", "higher", "state")} for c in range(n)]
    # Forked, so that the processes keep the paths set above.
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as pool:
        got = list(pool.map(people_city, jobs, [first] * n, [quarters] * n, [4] * n, [500] * n, [1701] * n, range(n)))
    stored = npz(CACHE / "people/margins.npz")
    point = np.stack([g[0] for g in got], 1)
    assert np.nanmax(np.abs(point - stored["h4 point"])) < 1e-9, "the parts differ from margins.npz"
    for c, (_, again) in enumerate(got):
        low, high = np.quantile(again, [.025, .975], 0)
        assert np.nanmax(np.abs(low - stored["h4 low"][:, c])) < 1e-9 and np.nanmax(np.abs(high - stored["h4 high"][:, c])) < 1e-9, "the draws differ from margins.npz"
    q = stored["quarters"][4:]
    out = {"groups": stored["shown"].tolist(), "change": "yearly, by the period of its last quarter; points of unemployment, mean of cities and quarters",
           "draws": 500, "seed": 1701, "periods": {}}
    for name, (lo, hi) in Q.PERIODS.items():
        k = (q >= lo * 4) & (q <= hi * 4 + 3)
        m = np.nanmean(point[k], (0, 1))
        boot = sum(np.nan_to_num(g[1][:, k]).sum(1) for g in got) / sum((~np.isnan(g[1][:, k])).sum(1) for g in got)
        low, high = np.quantile(boot, [.025, .975], 0)
        rows = {}
        for i, margin in enumerate(("employment", "participation")):
            for j, part in enumerate(("behavior", "composition")):
                rows[f"{margin}, {part}"] = [{"group": g, "part": float(m[i, j, a]), "interval": [float(low[i, j, a]), float(high[i, j, a])],
                                              "named": bool(low[i, j, a] > 0 or high[i, j, a] < 0)} for a, g in enumerate(out["groups"])]
        out["periods"][name] = {"quarters": int(k.sum()), "parts": rows}
    return out


# 9. Versions with data on people


def versions_of_people(panel):
    src = CACHE / "people"
    compare, later = load(src / "compare.json"), load(src / "later.json")
    stamp = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    at = {(m[2], m[3]): stamp(m[1]) for m in re.finditer(r"^(\S+ \S+) (trees|tabnet|transformer) (starts|ends)$", (LOGS / "people-smooth.log").read_text(), re.M)}
    smooth = {m: (at[m, "ends"] - at[m, "starts"]).total_seconds() / 3600 for m in ("trees", "tabnet", "transformer")}

    def tabpfn(span):
        change = npz(RUNS / "tabpfn-ts.npz")["changes"][:, :, 0].mean(1).mean(0)[:len(panel.quarters) - 1, :, 0]
        origin, target = panel.quarters[:-1], panel.quarters[1:]
        mask = (origin // 4 >= span[0]) & (origin // 4 <= span[1]) & ~np.isin(target, PANDEMIC)
        return float(np.abs(panel.rates[0, :-1] + change - panel.rates[0, 1:])[mask].mean())

    names = {"reference": "Reference version", "name": "With the name of the city", "groups": "With group rates", "gates": "With traits through gates",
             "table-trees": "With table model, trees", "table-tabnet": "With table model, TabNet", "table-transformer": "With table model, transformer"}
    rows = []
    for key, label in names.items():
        e, mask = H.errors(src, panel, key, H.SELECTION)
        model = key.partition("-")[2]
        rows.append({"version": label, "error, origins 2013 to 2019": float(e[mask].mean()), "error, origins 2022 to 2026": later["error"].get(key),
                     "log loss, 2013 to 2019": compare["log loss, persons"].get(model), "log loss, 2022 to 2026": later["log loss, persons"].get(model),
                     "hours of the forecasts": load(src / f"forecast-{key}.json")["wall seconds"] / 3600, "hours of the table model": smooth.get(model),
                     "cases 2013 to 2019": int(mask.sum())})
    rows.append({"version": "TabPFN-TS, outside reference", "error, origins 2013 to 2019": tabpfn(H.SELECTION), "error, origins 2022 to 2026": tabpfn(H.LATER),
                 "log loss, 2013 to 2019": None, "log loss, 2022 to 2026": None, "hours of the forecasts": load(RUNS / "tabpfn-ts.json")["wall seconds"] / 3600,
                 "hours of the table model": None, "cases 2013 to 2019": rows[0]["cases 2013 to 2019"]})
    return {"rows": rows, "Friedman p, 2013 to 2019": compare["Friedman"]["p"], "note": "hours are wall seconds of the logs, with 10 to 12 processes on one machine and runs side by side; "
            "those of the reference version include the other versions of its run; in 2022 to 2026 only the chosen version and the reference were scored, as planned"}


# 10. Training loss of the attention network


def curves():
    z = np.load(RUNS / "forecasts.npz")
    out = {}
    for rate in ("unemployment", "participation"):
        c = np.concatenate([z[k] for k in sorted(z.files) if k.startswith("curve ") and k.split()[2] == rate]).astype(float)  # network, epoch, (train, validation)
        row = {"networks": len(c), "epochs": c.shape[1]}
        for i, name in enumerate(("training loss", "validation error")):
            at = np.flatnonzero(~np.isnan(c[0, :, i]))
            x = c[:, at, i]
            row[name] = {"epoch": (at + 1).tolist(), "mean": x.mean(0).round(6).tolist(), "10th percentile": np.quantile(x, .1, axis=0).round(6).tolist(),
                         "90th percentile": np.quantile(x, .9, axis=0).round(6).tolist()}
        out[rate] = row
    return out


# 13. Marks of the contrast between reasons and reports


def marks():
    """Counts only. No passage, answer of a reader or key of the sheet leaves e4.json."""
    group = {"employment": "labor history", "unemployment": "labor history", "participation": "labor history", "informality": "local structure", "building": "permits",
             "production": "demand, prices and money", "inflation": "demand, prices and money", "national activity": "demand, prices and money",
             "expected growth": "demand, prices and money", "policy rate": "demand, prices and money", "taxes": "taxes", "graduates": "graduates"}
    rows = load(RUNS / "documents/e4.json")["grades"]["rows"]
    grades = ("confirmed and documented", "confirmed only", "documented only", "open")

    def count(keep):
        got = {g: sum(1 for r in rows if r["grade"] == g and keep(r)) for g in grades}
        return got | {"all": sum(got.values())}

    both = ("employment", "participation")
    return {"reasons by margin": len(rows), "all": count(lambda r: True), "by margin": {m: count(lambda r: r["margin"] == m) for m in both},
            "by input group and margin": {g: {m: count(lambda r: group[r["input"]] == g and r["margin"] == m) for m in both} for g in dict.fromkeys(group.values())},
            "by input and margin": {i: {m: count(lambda r: r["input"] == i and r["margin"] == m) for m in both} for i in group}}


# LaTeX


def num(x, d=2):
    if x is None:
        return "--"
    s = f"{x:,.{d}f}"
    if s.startswith("-"):
        return "$-$" + s[1:] if float(s.replace(",", "")) != 0 else s[1:]
    return s


pct = lambda x, d=1: num(100 * x, d)
span = lambda v, d=2: f"[{num(v[0], d)}, {num(v[1], d)}]"
cap = lambda s: s[:1].upper() + s[1:]


def table(name, caption, note, spec, head, body, colsep=None):
    lines = [f"% Suggested caption: {caption}", f"% Suggested note: {note}", "% Source: restored/readings.json, scripts/analysis/so3_restored_readings.py"]
    if colsep:
        lines.append(f"\\setlength{{\\tabcolsep}}{{{colsep}pt}}")
    lines += [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *head, "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


def tables(r):
    row = lambda cells: " & ".join(map(str, cells)) + " \\\\"
    group = lambda title, n: f"\\multicolumn{{{n}}}{{l}}{{\\textit{{{title}}}}} \\\\"

    one, four = (r["contradictions"][f"{h} quarters ahead"] for h in (1, 4))
    cells = lambda v: [num(v["mean"]), pct(v["share above 0.05"], 0), pct(v["share above 0.1"], 0), pct(v["share above 0.5"], 0)]
    table("contradictions-by-city", "How far the three rates forecast apart are from the identity $u = 100(1-e/p)$.",
          f"Gap in points between the forecast unemployment rate and the one that the forecast employment and participation imply. Shares in percent of cases above 0.05, 0.1 and 0.5 points. {one['47 quarters']['cases']:,} cases one quarter ahead and {four['47 quarters']['cases']:,} four ahead, 2020 and 2021 left out. Measured in the employment rate, $|e - p(1-u/100)|$, the same break has a mean of {num(one['in points of the employment rate']['47 quarters']['mean'])} points one quarter ahead and {pct(one['in points of the employment rate']['47 quarters']['share above 0.05'], 0)}\\% of cases above 0.05. A count of the stored forecasts, without a test.",
          "lcccccccc", [row(["", "\\multicolumn{4}{c}{One quarter ahead}", "\\multicolumn{4}{c}{Four quarters ahead}"]), "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
                        row(["City", "Mean", "$>$0.05", "$>$0.1", "$>$0.5", "Mean", "$>$0.05", "$>$0.1", "$>$0.5"])],
          [row([CITY.get(c, c), *cells(v), *cells(four["by city, 47 quarters"][c])]) for c, v in one["by city, 47 quarters"].items()]
          + ["\\midrule", row(["All cities", *cells(one["47 quarters"]), *cells(four["47 quarters"])])], 4)

    c = r["errors by city"]
    short = {"seasonal naive": "Seasonal naive", "local linear": "Local linear", "pooled ridge": "Pooled ridge", "linear panel": "Linear panel", "persistence": "Persistence"}
    body = []
    for name, v in c["cities"].items():
        b = v["best reference"]
        body.append(row([CITY.get(name, name), num(v["FORCE-Col"]["points"]), num(1000 * v["FORCE-Col"]["persons, thousands"], 0), num(v["without the added inputs"]["points"]),
                         short.get(b["method"], b["method"]), num(b["points"]), num(1000 * b["persons, thousands"], 0)]))
    table("errors-by-city", "Error of the unemployment rate one quarter ahead by city.",
          "Mean absolute error over the 47 scored quarters. Persons: error in points times the labor force of the quarter over 100. Fewer inputs: without production, relative inflation, expected growth, local structure and enrolment at SENA. Best reference: the lowest of the eight economic and statistical references in that city, chosen after seeing the errors, without a test.",
          "lccclcc", [row(["", "\\multicolumn{2}{c}{FORCE-Col}", "Fewer inputs", "\\multicolumn{3}{c}{Best reference}"]), "\\cmidrule(lr){2-3}\\cmidrule(lr){5-7}",
                      row(["City", "Points", "Persons", "Points", "Method", "Points", "Persons"])], body, 4)

    h = r["hypotheses by region and period"]

    def hrow(label, v):
        a, b, d = v["H1"], v["H2"], v["H5"]
        return row([label, num(a["error of unemployment, FORCE-Col"]), num(a["FORCE-Col minus the closest reference, mean of years"]),
                    num(a["extra error of employment against the free version, mean of years"], 3), f"{b['cases']:,}", pct(b["share named"]["forecaster"]),
                    num(100 * min(b["difference against each reference, mean of years"].values()), 1), f"{d['confirmed cases']:,}", pct(d["agreement"]["divided"]),
                    num(100 * d["divided minus undivided, mean of years"], 1), num(100 * d["divided minus one reason of opposite sign, mean of years"], 1)])

    plabel = {"all 47 quarters": "All 47 quarters", "payroll cut": "2013--2015", "migration": "2016--2019", "pandemic": "2020--2021", "recent": "2022--2026"}
    body = [group("By period, all cities", 11)] + [hrow(plabel[p], v) for p, v in h["by period"].items()]
    body += ["\\midrule", group("By region, 47 quarters", 11)] + [hrow(f"{CITY.get(k, k)} ({v['cities']})", v) for k, v in h["by region, 47 quarters"].items() if k != "all cities"]
    table("measures-by-region-period", "Primary measures of three comparisons by period and by region.",
          "Cost: error of FORCE-Col; its difference with the closest of the eight references; extra error of employment against the free version (points). Margin: cases; share of dominant margins named (\\%); smallest difference with the four references (percentage points). Direction: confirmed cases; agreement of the divided reason (\\%); its difference with the undivided reason and with one reason of opposite sign (percentage points). Differences are means of yearly values. Cases of the cost: cities times quarters. The number of cities of each region is in parentheses. Short periods rest on two to five years.",
          "lcccrccrccc", [row(["", "\\multicolumn{3}{c}{Cost}", "\\multicolumn{3}{c}{Margin}", "\\multicolumn{4}{c}{Direction}"]), "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-11}",
                          row(["", "Error", "Ref.", "Empl.", "$n$", "Named", "Diff.", "$n$", "Agree", "Und.", "Opp."])], body, 3)

    o = r["opposite margins"]
    cols = ["before the shocks", "payroll cut", "migration", "pandemic", "recent", "all, without 2020 and 2021 at either end"]
    body = []
    for region, v in o.items():
        body.append(row([CITY.get(region, cap(region)), *[f"{pct(v[p]['observed'], 0)} ({pct(v[p]['survey error alone'], 0)})" for p in cols]]))
    body.append("\\midrule")
    body.append(row(["Changes, all cities", *[f"{o['all cities'][p]['changes']:,}" for p in cols]]))
    table("opposite-margins", "Share of yearly changes whose two margins have opposite signs (\\%), with the share under survey error alone in parentheses.",
          "Survey error alone: 1,000 draws in which every city stays at its own mean. Periods by the last quarter of the change; outside 2020--2021, changes with an end in those years are left out.",
          "lcccccc", [row(["Region", "2008--12", "2013--15", "2016--19", "2020--21", "2022--26", "All"])], body, 4)

    ph = r["plane and phases"]["phases by period"]
    names = {"before the shocks": "2012", "payroll cut": "2013--2015", "migration": "2016--2019", "pandemic": "2020--2021", "recent": "2022--2026"}
    body = []
    for p, v in ph.items():
        body.append(group(f"{names[p]}, {v['cases']:,} cases", 7))
        for key, label in (("observed", "Observed"), ("survey error alone", "Survey error alone"), ("forecast", "Forecast")):
            if key in v:
                hit = [pct(v["same phase as observed: forecast"]), pct(v["same phase as observed: last quarter"])] if key == "forecast" else ["", ""]
                body.append(row([label, *[pct(v[key][x]) for x in Q.PHASES], *hit]))
    table("phases-by-period", "Phases of the labor market by period (\\%).",
          "Signs of employment and participation against the usual state of the city; the forecast is one quarter ahead. Entry: expansion with entry; exit: employment with exit; search: search without jobs; contraction: contraction with exit. Same phase: share of cases in which the forecast, or the phase of the last quarter, is the observed phase. Before 2012 no city has a usual state. Described, without a test.",
          "lcccccc", [row(["", "", "", "", "", "\\multicolumn{2}{c}{Same phase (\\%)}"]), "\\cmidrule(lr){6-7}", row(["", "Entry", "Exit", "Search", "Contraction", "Forecast", "Last quarter"])], body, 3)

    plane = r["plane and phases"]["plane"]
    label = {"observed, whole line": "Observed, 2013--2026", "observed, migration": "Observed, 2016--2019", "observed, recent": "Observed, 2022--2026",
             "forecast, whole line": "Forecast, 2013--2026", "forecast, migration": "Forecast, 2016--2019", "forecast, recent": "Forecast, 2022--2026"}
    table("plane-return-turn", "Return to the usual state, turn and dissipation of the plane of employment and participation.",
          "Walks: walks without return with the survey error and the common part of the data. Return is read only if the decay passes the 95th percentile of the walks; a positive semidefinite dissipation alone is met by short series without return and is not enough. A positive turn says that employment leads participation; it is read only outside the range of the walks.",
          "lccccccc", [row(["", "", "Walks", "", "Walks", "\\multicolumn{2}{c}{Eigenvalues of $R$}", ""]), "\\cmidrule(lr){6-7}", row(["Plane", "Decay", "95th", "Turn", "2.5 to 97.5", "Smallest", "Largest", "Cases"])],
          [row([label[k], num(v["decay"], 3), num(v["decay of walks without return, 95th percentile"], 3), num(v["turn"], 3), span(v["turn of walks without return, 2.5th and 97.5th percentiles"]),
                num(v["smallest eigenvalue of R"], 3), num(v["largest eigenvalue of R"], 3), f"{v['cases']:,}"]) for k, v in plane.items()], 2.6)

    energy = r["plane and phases"]["energy by group and phase"]
    body = []
    for x in Q.PHASES:
        rows = [v for v in energy if v["phase"] == x]
        body.append(group(f"{cap(x)}, {rows[0]['cases']:,} cases", 6))
        body += [row([cap(v["block"]), num(v["energy added"], 3), span(v["energy added, interval"]), num(v["energy removed"], 3), span(v["energy removed, interval"]), pct(v["share confirmed"], 0)]) for v in rows]
    table("energy-by-group-phase", "Energy that each group of inputs adds to the distance between a city and its usual state, or removes from it, by phase at the origin.",
          "Mean over cases of the positive and the negative parts, one quarter ahead, 2013 to 2026; 95\\% intervals with cities and years drawn again. Confirmed: share of cases whose sign both members and methods give (\\%). Described, without a test.",
          "lccccc", [row(["Group", "Added", "Interval", "Removed", "Interval", "Confirmed"])], body, 2.5)

    ec = r["economic readings"]
    four = ec["usual and recent"]["4"]
    season = ec["usual and recent with terms for the quarter of the year"]["4"]["with quarter terms"]
    body = [group(f"Four quarters ahead, {four['cases']:,} cases, {four['origins']} origins", 4)]
    for kind, label in (("observed", "Observed"), ("forecast", "Forecast")):
        for part, plab in (("usual", "usual rate"), ("distance", "distance"), ("distance minus usual", "difference")):
            v = four[kind][part]
            body.append(row([f"{label}, {plab}", *[f"{num(v[m].get('slope', v[m].get('difference')))} {span(v[m]['interval'])}" for m in ("unemployment", "employment margin", "participation margin")]]))
    body.append(row(["Survey error alone", *[num(four["survey error alone, slope on the distance"][m]) for m in ("unemployment", "employment margin", "participation margin")]]))
    body += ["\\midrule", group("The same with terms for the quarter of the year", 4)]
    for kind, label in (("observed", "Observed"), ("forecast", "Forecast")):
        for part, plab in (("distance", "distance"), ("distance minus usual", "difference")):
            body.append(row([f"{label}, {plab}", *[f"{num(season[kind][m][part][0])} {span(season[kind][m][part][1:])}" for m in ("unemployment", "employment margin", "participation margin")]]))
    body += ["\\midrule", group("Later unemployment on past growth of the department, 2012 to 2019", 4)]
    for k, v in ec["slope of later unemployment on past growth of the department"].items():
        body.append(row([f"{k} q. later ($n$={v['cases']:,})", f"{num(v['slope'], 3)} {span(v['interval'])}", "", ""]))
    table("usual-recent-four-quarters", "Usual and recent unemployment four quarters ahead, and the slope of later unemployment on past growth.",
          "Slopes of the change on the usual rate and on the distance to it, with 95\\% intervals from drawing cities and years again. The forecaster tells them apart only if its slope on the distance is negative and the interval of the difference excludes zero. The survey-error row is the slope on the distance that error alone gives. Past growth ($q$: quarters): slope given the rate, its last rise and the quarter.",
          "lccc", [row(["", "Unemployment", "Empl. margin", "Part. margin"])], body, 2.2)

    resp = ec["response to a change of growth"]
    pick = {(x["variant"], x["points lowered"], x["member"], x["horizon"], x["margin"]): x for x in resp}
    body = []
    for variant in Q.VARIANTS:
        for hor, hlab in ((1, "one quarter ahead"), (4, "four quarters ahead")):
            body.append(group(f"{cap(variant)}, {hlab}", 4))
            for size, slab in ((.5, "0.5 lower"), (2.0, "2 lower"), (-2.0, "2 higher")):
                for member, mlab in (("trees", "Trees"), ("attention", "Attention"), ("mean", "Both")):
                    v = [pick[variant, size, member, hor, m] for m in ("employment", "participation")]
                    body.append(row([slab if member == "trees" else "", mlab, *[f"{num(x['response'])} {span(x['interval'])}" for x in v]]))
    table("response-to-growth", "Response of the forecast margins to a change of past growth, by member and horizon (points of unemployment).",
          f"Origins of 2022 to 2026 ({len(ec['origins of the response'])}). Growth of national activity and of the department changed by the points of the first column over the last four quarters, everything else as it was. 95\\% intervals from drawing cities and years again. It changes what the forecaster reads and is not a scenario of the economy.",
          "llcc", [row(["Growth", "Member", "Employment margin", "Participation margin"])], body, 4)

    m = r["margins by period"]["H2, four quarters ahead"]["main"]
    both = r["margins by period"]["H2, four quarters ahead"]["with 2020 and 2021"]
    body = []
    for block, v in (("47 quarters", m), ("55 quarters", both)):
        body.append(group(f"{block}: {v['cases']:,} cases, share named {pct(v['share']['forecaster'])}\\%", 7))
        for k, t in v["tests"].items():
            body.append(row([cap(k), pct(v["share"][k]), num(100 * t["mean"], 1), num(100 * t["bound"], 1), num(t["p"], 3),
                             num(100 * t["blocks of two years"]["bound"], 1), num(t["blocks of two years"]["p"], 3)]))
    table("margin-four-quarters", "H2 four quarters ahead: share of dominant margins named, a secondary result without a verdict.",
          "Difference and one-sided 95\\% lower limit in percentage points, exchanging signs of years and of blocks of two years. Overlapping targets make the blocks of two years the column to read. The same quarter of the last year has no margin to name at this distance. One quarter ahead, with 2020 and 2021: 66.7\\% against 65.1\\% for the last row, $p$-value 0.149; without them, blocks of two years raise the $p$-value against the same quarter of the last year from 0.016 to 0.063.",
          "lcccccc", [row(["", "Share", "", "\\multicolumn{2}{c}{Years}", "\\multicolumn{2}{c}{Blocks of two years}"]), "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
                      row(["Reference", "(\\%)", "Diff.", "Lower", "$p$-value", "Lower", "$p$-value"])], body, 4)

    bp = r["margins by period"]["by period"]
    cols = ["before the shocks", "payroll cut", "migration", "pandemic", "recent"]
    body = [group("Observed: employment is the dominant margin (\\% of changes of one point or more)", 6)]
    for hor in (1, 4):
        body.append(row([f"{hor} quarter{'s' * (hor > 1)} apart", *[pct(bp[p][f"observed, {hor} quarters"]["share with employment dominant, changes of one point or more"]) for p in cols]]))
        body.append(row(["\\quad cases", *[f"{bp[p][f'observed, {hor} quarters']['cases']:,}" for p in cols]]))
    body.append(group("Dominant margin named by the forecast (\\%)", 6))
    for hor, lab in ((1, "1 quarter ahead"), (4, "4 quarters ahead")):
        key = f"forecaster names it, {hor} quarter{'s' * (hor > 1)}"
        body.append(row([lab, *[pct(bp[p][key]["share"]["forecaster"]) if key in bp[p] else "--" for p in cols]]))
    body.append(group("Leading group of the divided reason, one quarter ahead (\\% of confirmed cases)", 6))
    for g in list(BLOCKS)[3:]:
        body.append(row([cap(g), *[pct(bp[p]["leading group of the divided reason"][g]) if "leading group of the divided reason" in bp[p] else "--" for p in cols]]))
    table("dominant-margin-and-reasons-by-period", "Dominant margin and leading reasons by period.",
          "The groups from the labor survey (both histories and local structure) may not lead a reason. No forecast is scored before 2013. Described, without a test.",
          "lccccc", [row(["", "2007--12", "2013--15", "2016--19", "2020--21", "2022--26"])], body, 4.8)

    g = r["groups of people"]
    glab = dict(zip(g["groups"], ["Men", "Women", "15--24", "25--54", "55+", "Sec. or less", "Above sec."]))
    body = []
    for margin in ("employment", "participation"):
        for part in ("behavior", "composition"):
            body.append(group(f"{cap(margin)} margin, {part}", 6))
            for i, name in enumerate(g["groups"]):
                cells = []
                for p in cols:
                    v = g["periods"][p]["parts"][f"{margin}, {part}"][i]
                    cells.append(f"\\shortstack{{{num(v['part'])}{'' if v['named'] else '$^{\\circ}$'}\\\\{{\\scriptsize {span(v['interval'])}}}}}")
                body.append(row([glab[name], *cells]))
    table("groups-behind-change-intervals", "Division of the yearly change of unemployment by group of persons, with intervals (points).",
          "Sec.: upper secondary education. Mean of cities and quarters, by the period of the last quarter of the change. 95\\% intervals from 500 resamples of persons within city and quarter, seed 1701: they hold the survey error, not the variation between quarters. A circle marks a part whose interval holds zero; it is not named. An account of who moved, not a cause.",
          "lccccc", [row(["Group", "2008--12", "2013--15", "2016--19", "2020--21", "2022--26"])], body, 1.5)

    v6 = r["versions with data on people"]
    short = {"With traits through gates": "With gated traits", "With table model, trees": "Table model, trees", "With table model, TabNet": "Table model, TabNet",
             "With table model, transformer": "Table model, transformer", "With the name of the city": "With city name", "TabPFN-TS, outside reference": "TabPFN-TS (outside)"}
    table("versions-with-data-on-people", "Versions with data on people: error of unemployment one quarter ahead, log loss of the table model and hours.",
          "Error in points, by origin. Dash: not a table model, or, for 2022 to 2026, not scored because only the chosen version and the reference are scored there. Hours are wall time of the logs on one shared machine; those of the reference version ($^{*}$) include the other versions of its run.",
          "lcccccc", [row(["", "\\multicolumn{2}{c}{Error, points}", "\\multicolumn{2}{c}{Log loss}", "\\multicolumn{2}{c}{Hours}"]), "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
                      row(["Version", "2013--19", "2022--26", "2013--19", "2022--26", "Forecast", "Table"])],
          [row([short.get(x["version"], x["version"]), num(x["error, origins 2013 to 2019"], 3), num(x["error, origins 2022 to 2026"], 3), num(x["log loss, 2013 to 2019"], 3), num(x["log loss, 2022 to 2026"], 3),
                num(x["hours of the forecasts"]) + ("$^{*}$" if x["version"] == "Reference version" else ""), num(x["hours of the table model"])]) for x in v6["rows"]], 2.6)

    k = r["marks of reasons and reports"]
    order = ("confirmed and documented", "confirmed only", "documented only", "open")
    body = []
    for gname, v in k["by input group and margin"].items():
        body.append(row([cap(gname), *[f"{v['employment'][x]:,}" for x in order], *[f"{v['participation'][x]:,}" for x in order]]))
    body += ["\\midrule", row(["All", *[f"{k['by margin']['employment'][x]:,}" for x in order], *[f"{k['by margin']['participation'][x]:,}" for x in order]])]
    table("reason-report-marks", "Marks of the contrast between reasons and city reports, by group of inputs and margin.",
          f"{k['reasons by margin']:,} reasons by margin. C+D: confirmed and documented; C: confirmed only; D: documented only; O: open. Documented comes from readings by language models; the reading by a person is pending. Labor history holds unemployment, employment and participation. Counts only.",
          "lrrrrrrrr", [row(["", "\\multicolumn{4}{c}{Employment margin}", "\\multicolumn{4}{c}{Participation margin}"]), "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
                        row(["Group", "C+D", "C", "D", "O", "C+D", "C", "D", "O"])], body, 4)


def main():
    OUT.mkdir(exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    panel = read(PANEL)
    survey = [CACHE / "survey-2007-2012.csv", CACHE / "survey-2013-2025.csv"]
    scores, stored = load(RUNS / "scores.json"), load(RUNS / "readings/readings.json")
    changes = npz(RUNS / "forecasts.npz")
    reasons, methods, sources = npz(RUNS / "reasons.npz"), npz(RUNS / "methods.npz"), npz(RUNS / "sources.npz")
    ours = K.versions(panel, changes["changes"])
    base = {k: statistical.forecast(panel, k, 2013, workers=4) for k in statistical.MODELS}
    base["linear panel"] = linear_panel.forecast(panel, 2013)
    learned = K.others(panel, methods["names"].tolist(), methods["changes"])
    forecasts = {"reference": ours["reference"], "free": ours["free"]} | {k: (base | learned)[k] for k in K.CONDITIONS}
    for k, v in forecasts.items():  # the forecasts read here are the ones that were scored
        for r, i in (("unemployment", U), ("employment", E)):
            got = np.nanmean(absolute_errors(panel, v)[i, scored(panel), :, 0])
            assert abs(got - scores["main"]["E1"]["errors"][k][r]) < 1e-6, (k, r, got)
    by = hypotheses(panel, forecasts, reasons)
    whole = by["by period"]["all 47 quarters"]
    assert abs(whole["H2"]["share named"]["forecaster"] - scores["main"]["E2"]["share"]["forecaster"]) < 1e-12
    assert abs(whole["H5"]["agreement"]["divided"] - scores["main"]["E3"]["agreement"]["divided"]) < 1e-12
    opp = opposite(panel, survey)
    before = load(RUNS / "readings/opposite-margins.json")["share of yearly changes with margins of opposite sign"]["2008 to 2026"]
    mine = opp["all cities"]["all, without 2020 and 2021 at either end"]
    assert mine["observed"] == before["observed"] and mine["survey error alone"] == before["survey error alone"]
    r = {"status": {"contradictions": "new count of the stored forecasts; the plan names the cause and compares the free version, it has no such count",
                    "errors by city": "in protocol v09 (E1)", "hypotheses by region and period": "in proposal r11 and protocol v09; described, no verdict",
                    "opposite margins": "in proposal r11; the split by period is new", "plane and phases": "in protocol v09 (E7)",
                    "economic readings": "in protocol v09 (E7); the terms for the quarter of the year are an addition made before", "margins by period": "H2 at four quarters in protocol v09; shares of observed dominance by period are new",
                    "groups of people": "in protocol v09 (E6); intervals of the period means are computed here from the same draws", "versions with data on people": "in protocol v09 (E6); hours of the table model apart are new",
                    "training curve": "in protocol v09 (E1); only the total loss is stored, not its terms", "official projections": "in protocol v09 (E1); missing",
                    "marks of reasons and reports": "in proposal r11; counts only"},
         "contradictions": contradictions(panel, ours["free"]), "errors by city": cities(panel, scores, sources), "hypotheses by region and period": by,
         "opposite margins": opp, "plane and phases": plane_and_phases(panel, forecasts, reasons, stored, survey), "economic readings": economic(stored),
         "margins by period": margin_reading(panel, forecasts, scores, by["by period"]), "groups of people": people(panel),
         "versions with data on people": versions_of_people(panel), "training curve": curves(),
         "official projections": {"status": "missing", "searched": "the workspace and the source cache of this computer; nothing was downloaded and the site of the bank was not visited",
                                  "found": "no file with yearly projections of urban unemployment by Banco de la Republica"},
         "marks of reasons and reports": marks()}
    (OUT / "readings.json").write_text(json.dumps(r, indent=1) + "\n")
    tables(r)
    print("wrote", OUT / "readings.json", "and the tables of", TABLES)


if __name__ == "__main__":
    main()
