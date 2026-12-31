"""E5: effects of the payroll cut and of migration from Venezuela on unemployment and its two margins, between quartiles of the dose.

The closed graph of r09 gives the controls and the implications; the exposure before each shock is the instrument of the dose (Eqs. 14
and 15); the test deals the exposure left again over the cities and the interval holds the values not rejected (Eq. 16); the forecast of
a model trained before the shock gives a second estimate (Eq. 25); the signs of the stored reasons of E3 are set against the arrows (Eq. 26).

python -m City_Margins.effects graph|implications|recover|placebo|estimate|forecast|contrast [options]

Outcomes after 2012 are read only with --open-outcomes."""
import argparse
import csv
import json
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
from City_Margins_Benchmark.inference import holm
from scipy.optimize import minimize
from so3_baselines.panel import read

from .identity import unemployment
from .margins import margins
from .reasons import BLOCKS, past_origins

__provenance__ = {
    "revision": "research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r09.md",
    "sections": ["Effects by margin", "Causal graph", "Contrast of the reasons with the graph"],
    "equations": ["14", "15", "16", "25", "26"],
    "invariants": ["effects_of_the_margins_add_up", "interval_holds_the_values_not_rejected", "controls_close_every_path_outside_the_dose"],
}

DRAWS, SEED, MARGINS = 9999, 1701, ("employment", "participation", "rate")
# Arrows of r09, as printed. A shock is what the city was before it (the exposure), times the later event (the dose).
# "definition" and "identity" are not arrows of the table: exposure to dose, and formal plus informal jobs to employment.
EDGES = [
    ("payroll_2010", "payroll_2012", "definition"), ("payroll_2012", "formal", "supported"), ("payroll_2012", "informal", "supported"),
    ("formal", "employment", "identity"), ("informal", "employment", "identity"),
    ("ven_2013", "ven_2019", "definition"), ("ven_2019", "participation", "supported"), ("ven_2019", "employment", "assumed"),
    ("ties", "ven_2013", "assumed"), ("ties", "employment", "assumed"), ("mining", "employment", "assumed"),
    ("manufacturing", "payroll_2010", "assumed"), ("manufacturing", "employment", "assumed"),
    ("ven_2019", "prices", "assumed"), ("ven_2019", "production", "assumed"),
    ("min_wage", "informality", "assumed"), ("min_wage", "employment", "assumed"), ("cycle", "employment", "assumed")]
OBSERVED = {"payroll_2010", "payroll_2012", "ven_2013", "ven_2019", "manufacturing", "mining", "min_wage", "informality", "prices",
            "production", "employment", "participation"}  # ties with Venezuela and sensitivity to the cycle have no measure
OUTCOMES = ("employment", "participation")
SHOCKS = {"payroll": {"exposure": "payroll_2010", "dose": "payroll_2012", "other": "ven_2013", "base": 2012, "end": 2015, "drop": ()},
          "migration": {"exposure": "ven_2013", "dose": "ven_2019", "other": "payroll_2010", "base": 2014, "end": 2019, "drop": ("Cucuta",)}}
# Lists of protocol v07, read by hand from the graph. `usual` is the mean unemployment rate of 2008 to 2011.
PROTOCOL = {"payroll": ("ven_2013", "manufacturing", "usual"), "migration": ("payroll_2010", "mining", "usual")}
# Sign of each arrow on the rate of employment and of participation: 0, an arrow without a sign; None, no arrow.
ARROWS = {"permits_growth": (1, None), "activity_growth": (1, 0), "department_growth": (1, 0), "expected_growth": (1, 0),
          "policy_rate": (-1, None), "relative_minimum_wage": (-1, 0), "graduates_technical": (None, 1), "graduates_university": (None, 1),
          "graduates_postgraduate": (None, 1), "sena_enrolled_growth": (None, 0), "income_tax_growth": (None, None),
          "vat_growth": (None, None), "relative_inflation": (None, None), "informality": (None, None)}


# ---- graph

def descendants(edges, node):
    out, todo = set(), [node]
    while todo:
        a = todo.pop()
        new = {y for x, y, _ in edges if x == a} - out
        out |= new
        todo += new
    return out


def paths(edges, a, b):
    """Simple paths between two nodes, whatever the direction of the arrows."""
    near, out = {}, []
    for x, y, _ in edges:
        near.setdefault(x, set()).add(y)
        near.setdefault(y, set()).add(x)
    todo = [(a,)]
    while todo:
        p = todo.pop()
        for n in near.get(p[-1], ()):
            if n == b:
                out.append((*p, n))
            elif n not in p:
                todo.append((*p, n))
    return sorted(out)


def blocked(edges, path, given):
    arrows = {(x, y) for x, y, _ in edges}
    for a, m, b in zip(path, path[1:], path[2:]):
        if (a, m) in arrows and (b, m) in arrows:  # a collider is closed unless it or one of its effects is given
            if not ({m} | descendants(edges, m)) & set(given):
                return True
        elif m in given:
            return True
    return False


def subsets(nodes):
    return (s for k in range(len(nodes) + 1) for s in combinations(sorted(nodes), k))


def controls(edges, exposure, dose, outcomes, observed):
    """Paths from the exposure to the outcomes that do not leave the dose, the smallest observed set that closes them, and those none closes."""
    cut = [e for e in edges if e[0] != dose]
    found = sorted({p for y in outcomes for p in paths(cut, exposure, y) if not set(p[1:-1]) & set(outcomes)})
    allowed = set(observed) - {exposure, dose, *outcomes} - descendants(edges, dose)
    closable = [p for p in found if any(blocked(cut, p, s) for s in subsets(allowed & set(p)))]
    best = next(s for s in subsets(allowed) if all(blocked(cut, p, s) for p in closable))
    return {"paths": found, "controls": best, "open": [p for p in found if p not in closable or not blocked(cut, p, best)]}


def program_controls(shock, edges=EDGES):
    s = SHOCKS[shock]
    return controls(edges, s["exposure"], s["dose"], OUTCOMES, OBSERVED)


def variants(edges=EDGES):
    """Each assumed edge removed, and reversed when that leaves no cycle."""
    out = []
    for i, (a, b, state) in enumerate(edges):
        if state != "assumed":
            continue
        rest = edges[:i] + edges[i + 1:]
        out.append((f"without {a} -> {b}", rest))
        if a not in descendants(rest, b) and a != b:
            out.append((f"reversed {a} -> {b}", [*rest, (b, a, state)]))
    return out


def implications(edges=EDGES):
    """Pairs that the graph before the shocks leaves unrelated once a set of measured variables is fixed."""
    before = [e for e in edges if e[0] not in {s["dose"] for s in SHOCKS.values()}]
    linked = {n for x, y, _ in before for n in (x, y)} | set(OUTCOMES)
    # informality is coverage seen from the other side (the dose under another name), so it cannot test anything
    nodes = sorted(linked & OBSERVED - {"informality", "ven_2019"})
    out = []
    for a, b in combinations(nodes, 2):
        if (a in OUTCOMES and b in OUTCOMES) or any({x, y} == {a, b} for x, y, _ in before):
            continue
        given = next((s for s in subsets(set(nodes) - {a, b, *OUTCOMES}) if all(blocked(before, p, s) for p in paths(before, a, b))), None)
        if given is not None:
            out.append((a, b, given))
    return out


# ---- estimator

class Reassignment:
    """Eq. (16): the exposure left after the controls, dealt again over the cities."""

    def __init__(self, exposure, Z, draws=DRAWS, seed=SEED, scaled=True):
        W = np.column_stack([np.ones(len(exposure)), Z])
        self.M, self.scaled = np.eye(len(exposure)) - W @ np.linalg.pinv(W), scaled
        self.ez, rng = self.M @ exposure, np.random.default_rng(seed)
        self.P = np.array([self.ez[rng.permutation(len(exposure))] for _ in range(draws)])

    def residual(self, v):
        return self.M @ v

    def p(self, r):
        """Probability for residuals [city] or [city, sample]."""
        a, b = np.abs(self.P @ r), np.abs(self.ez @ r)
        if self.scaled:
            with np.errstate(invalid="ignore"):  # residuals that are all zero reject nothing
                a, b = np.nan_to_num(a / np.sqrt(self.P ** 2 @ r ** 2)), np.nan_to_num(b / np.sqrt(self.ez ** 2 @ r ** 2))
        return (1 + (a >= b - 1e-12).sum(0)) / (len(self.P) + 1)


def inverted(test, r, d, iqr, span=40., step=.1):
    """Slopes per unit of dose not rejected at 5%, searched to `span` points between quartiles; beyond it a limit is infinite."""
    estimate = float(test.ez @ r / (test.ez @ d))  # the estimate is never rejected, so no narrow set slips between grid points
    grid = np.sort(np.append(np.arange(-span, span + step / 2, step) / iqr, estimate))
    ok = np.concatenate([test.p(r[:, None] - d[:, None] * g) for g in np.array_split(grid, 9)]) > .05
    at = np.flatnonzero(ok)
    if not len(at):
        return {"low": np.nan, "high": np.nan, "pieces": 0}

    def edge(inside, outside):
        for _ in range(12):
            m = (inside + outside) / 2
            inside, outside = (m, outside) if test.p(r - m * d) > .05 else (inside, m)
        return float(inside)

    i, j = at[0], at[-1]
    return {"low": -np.inf if i == 0 else edge(grid[i], grid[i - 1]), "high": np.inf if j == len(grid) - 1 else edge(grid[j], grid[j + 1]),
            "pieces": int(1 + (np.diff(at) > 1).sum())}


def effect(y, dose, exposure, Z, draws=DRAWS, seed=SEED, scaled=True):
    """Eqs. (14) to (16) for each column of `y` [city, outcome]. `slope` and `interval` per unit of dose; `effect` between its quartiles."""
    test = Reassignment(exposure, Z, draws, seed, scaled)
    d, iqr = test.residual(dose), float(np.subtract(*np.percentile(dose, [75, 25])))
    out = {"n": len(dose), "quartile distance": iqr, "slope": [], "interval": [], "effect": []}
    for k in range(y.shape[1]):
        r = test.residual(y[:, k])
        slope, got = float(test.ez @ r / (test.ez @ d)), inverted(test, r, d, iqr)
        low, high = got["low"] * iqr, got["high"] * iqr
        out["slope"].append(slope)
        out["interval"].append(got)
        out["effect"].append({"estimate": slope * iqr, "low": low, "high": high, "zero inside": bool(low <= 0 <= high),
                              "largest allowed": max(abs(low), abs(high)), "p of zero": float(test.p(r)), "pieces": got["pieces"]})
    return out


def recover(dose, exposure, Z, sd, truths=(0., 2., 4.), samples=1000, draws=DRAWS, seed=SEED):
    """Share of synthetic samples whose interval holds an effect of each size planted between quartiles of the dose."""
    test, iqr = Reassignment(exposure, Z, draws, seed), np.subtract(*np.percentile(dose, [75, 25]))
    noise = np.random.default_rng(seed + 1).normal(scale=sd, size=(len(dose), samples))
    d, out = test.residual(dose), {}
    for truth in truths:
        r = test.residual(noise + (truth / iqr * dose)[:, None]) - (truth / iqr * d)[:, None]
        out[truth] = float(np.mean(np.concatenate([test.p(x) for x in np.array_split(r, max(1, samples // 100), 1)]) > .05))
    return out


# ---- outcomes

def closed(panel, opened):
    if panel.quarters[-1] // 4 > 2012 and not opened:
        raise SystemExit("the panel holds outcomes after 2012: they are opened only with --open-outcomes")
    return panel


def quarters_of(panel, year):
    return np.flatnonzero(panel.quarters // 4 == year)


def annual(panel, year, like=None):
    """Employment and participation of each city in a year; with `like`, over the quarters that this other year has."""
    t = quarters_of(panel, year)
    if like is not None:
        t = t[np.isin(panel.quarters[t] % 4, panel.quarters[quarters_of(panel, like)] % 4)]
    if not len(t):
        raise ValueError(f"no quarters of {year} in the panel")
    return panel.rates[1, t].mean(0), panel.rates[2, t].mean(0)


def both(e_a, p_a, e_b, p_b):
    """Margins and their sum [city, (employment, participation, rate)]."""
    m = margins(e_a, p_a, e_b, p_b)
    return np.column_stack([*m, m[0] + m[1]])


def change(panel, base, end):
    return both(*annual(panel, base, like=end), *annual(panel, end))


def second(forecasts, panel, dose, exposure, Z, origin, draws=DRAWS, seed=SEED, scaled=True):
    """Eq. (25). `forecasts` is [rate, origin, city, horizon] from a model that saw nothing after `origin`.

    The constant of each regression holds what is common to all the cities, forecast error included, and is not an effect."""
    t = [panel.label(i) for i in range(len(panel.quarters))].index(origin)
    said, seen = forecasts[1:, t], np.moveaxis(panel.rates[1:, t + 1:t + 5], 1, -1)  # (e, p), city, horizon
    if seen.shape[-1] < 4 or np.isnan(said).any():
        raise ValueError(f"the origin {origin} needs four stored forecasts and four observed quarters")
    gaps = {f"h={h + 1}": both(*said[..., h], *seen[..., h]) for h in range(4)}
    gaps["year"] = both(*said.mean(-1), *seen.mean(-1))
    return {k: effect(y, dose, exposure, Z, draws, seed, scaled) for k, y in gaps.items()}


# ---- city values, all from before 2013 except the doses

def xlsx_rows(path, name):
    """Rows of a sheet as tuples, read with the standard library (the environment has no spreadsheet package)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    with zipfile.ZipFile(path) as z:
        text = ["".join(t.text or "" for t in s.iter(f"{{{ns['m']}}}t")) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        ids = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        at = next(s.get(rel) for s in ET.fromstring(z.read("xl/workbook.xml")).iterfind(".//m:sheet", ns) if s.get("name") == name)
        sheet = ET.fromstring(z.read("xl/" + ids[at].lstrip("/").removeprefix("xl/")))
    for row in sheet.iterfind(".//m:sheetData/m:row", ns):
        cells = {}
        for c in row.iterfind("m:c", ns):
            column = 0
            for ch in c.get("r").rstrip("0123456789"):
                column = column * 26 + ord(ch) - 64
            v, kind = c.findtext("m:v", None, ns), c.get("t")
            if kind == "inlineStr":
                cells[column - 1] = "".join(t.text or "" for t in c.iter(f"{{{ns['m']}}}t"))
            elif v is not None:
                cells[column - 1] = text[int(v)] if kind == "s" else v if kind in ("str", "e", "b") else float(v)
        yield tuple(cells.get(i) for i in range(max(cells, default=-1) + 1))


DEPARTMENT = dict(zip(("Medellin", "Barranquilla", "Bogota", "Cartagena", "Tunja", "Manizales", "Florencia", "Popayan", "Valledupar", "Monteria",
                       "Quibdo", "Neiva", "Riohacha", "Santa Marta", "Villavicencio", "Pasto", "Cucuta", "Armenia", "Pereira", "Bucaramanga",
                       "Sincelejo", "Ibague", "Cali"), "05 08 11 13 15 17 18 19 20 23 27 41 44 47 50 52 54 63 66 68 70 73 76".split()))


def mining_share(path):
    """Mining in the production of each department in 2013, per cent, current prices (rule of scripts/analysis/so3_h4_bound_v04.py)."""
    plain = lambda x: unicodedata.normalize("NFD", str(x)).encode("ascii", "ignore").decode().strip()
    out, title, head, last = {}, None, None, None
    for r in xlsx_rows(path, "Cuadro 1"):
        r = (*r, *[None] * 3)
        a, b = plain(r[0] or ""), plain(r[1] or "")
        if "DIVIPOLA" in a.upper():
            head, title = r, last
            continue
        if a and not b and not any(isinstance(x, float) for x in r[2:6]):
            last = a
        code = a.removesuffix(".0")
        if head and code.isdigit() and isinstance(r[2], float):
            for y, v in zip(head[2:], r[2:]):
                if str(y)[:4] == "2013" and isinstance(v, float):
                    out.setdefault((title, code.zfill(2)), v)  # the same years return later in the row, as shares
    names = sorted({k[0] for k in out})
    mine = [n for n in names if "minas" in n.lower()]
    total = [n for n in names if "producto interno bruto" in n.lower() or n.lower().startswith("pib")]
    if len(mine) != 1 or len(total) != 1:
        raise ValueError(f"mining and total not found among {names}")
    return {c: 100 * out[mine[0], k] / out[total[0], k] for c, k in DEPARTMENT.items()}


def city_values(panel, exposures, survey, gdp):
    """{name: [city]} in the order of the panel of 2007 to 2012. `gdp` is a path to the DANE annex or {city: share}."""
    if panel.quarters[-1] // 4 > 2012:
        raise ValueError("the controls are read from the panel of 2007 to 2012")

    def table(path, value):
        with open(path, newline="") as f:
            return {(r["city"].upper(), *([r["y"]] if "y" in r else [])): value(r) for r in csv.DictReader(f)}

    X = table(exposures, lambda r: r)
    made = table(survey, lambda r: float(r["manufacturing"]))
    names = [c.upper() for c in panel.cities]
    out = {k: np.array([float(X[c,][k]) for c in names]) for k in ("payroll_2010", "payroll_2012", "ven_2013", "ven_2019")}
    out["manufacturing"] = np.array([np.mean([made[c, str(y)] for y in (2008, 2009, 2010)]) for c in names])
    mining = gdp if isinstance(gdp, dict) else mining_share(gdp)
    out["mining"] = np.array([mining[c] for c in panel.cities])
    rate = {y: unemployment(*annual(panel, y)) for y in range(2007, 2013)}
    out["usual"] = np.mean([rate[y] for y in range(2008, 2012)], 0)
    out["usual before 2009"] = (rate[2007] + rate[2008]) / 2
    out["trend payroll"], out["trend migration"] = rate[2011] - rate[2007], rate[2012] - rate[2007]
    mean = lambda name, years: np.nanmean(panel.inputs[panel.input_names.index(name), np.isin(panel.quarters // 4, years)], 0)
    out["min_wage"] = mean("relative_minimum_wage", range(2008, 2012))
    out["prices"], out["production"] = mean("relative_inflation", range(2010, 2013)), mean("department_growth", range(2008, 2013))
    for i, name in enumerate(("employment", "participation")):
        out[name] = change(panel, 2007, 2012)[:, i]
    return out


def matrix(values, names, keep):
    return np.column_stack([values[n][keep] for n in names]) if names else np.empty((keep.sum(), 0))


def tested(values, draws=DRAWS, seed=SEED):
    """The implications on 2007 to 2012: partial correlation, reassignment of cities and Holm."""
    every, out = np.ones(len(values["usual"]), bool), []
    for a, b, given in implications():
        test = Reassignment(values[a], matrix(values, given, every), draws, seed)
        y = test.residual(values[b])
        out.append({"pair": [a, b], "given": list(given), "partial correlation": float(np.corrcoef(test.ez, y)[0, 1]), "p": float(test.p(y))})
    for row, p in zip(out, holm([r["p"] for r in out])):
        row["p, Holm"] = float(p)
    return out


# ---- sensitivities

def omitted(y, exposure, Z, names):
    """How many times as strong as each control an unmeasured cause must be to bring the effect of the exposure to zero
    (Cinelli and Hazlett, 10.1111/rssb.12348). None: no multiple of that control reaches it."""
    W = np.column_stack([np.ones(len(y)), exposure, Z])
    res = lambda v, A: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    ey, ee = res(y, np.delete(W, 1, 1)), res(exposure, np.delete(W, 1, 1))
    slope, df = ee @ ey / (ee @ ee), len(y) - W.shape[1]
    se = np.sqrt(((ey - slope * ee) ** 2).sum() / df / (ee @ ee))
    out = {}
    for j, name in enumerate(names):
        k = 2 + j
        gain = lambda v, A: 1 - (res(v, A) ** 2).sum() / (res(v, np.delete(A, k, 1)) ** 2).sum()
        rd, ry = gain(exposure, np.column_stack([W[:, 0], 0 * W[:, 1], W[:, 2:]])), gain(y, W)  # the column of the exposure is blanked

        def bias(t):
            dz = t * rd / (1 - rd)
            z = t * rd ** 2 / ((1 - t * rd) * (1 - rd))
            if dz >= 1 or z >= 1 or t * rd >= 1:
                return np.inf
            yz = min(1., ((np.sqrt(t) + np.sqrt(z)) / np.sqrt(1 - z)) ** 2 * ry / (1 - ry))
            return se * np.sqrt(df * yz * dz / (1 - dz))

        low, high = 0., 1 / max(rd, 1e-9)
        if bias(high * (1 - 1e-9)) < abs(slope):
            out[name] = None
            continue
        for _ in range(60):
            m = (low + high) / 2
            low, high = (m, high) if bias(m) < abs(slope) else (low, m)
        out[name] = float(high)
    return out


def synthetic_did(Y, treated, control, pre):
    """Synthetic difference in differences (10.1257/aer.20190159) for outcomes [city, year], the last year after the shock."""
    def weights(A, b, ridge):
        n = A.shape[1]
        loss = lambda w: ((w[0] + A @ w[1:] - b) ** 2).sum() + ridge * (w[1:] ** 2).sum()
        got = minimize(loss, np.r_[0., np.full(n, 1 / n)], method="SLSQP", bounds=[(None, None)] + [(0, 1)] * n,
                       constraints={"type": "eq", "fun": lambda w: w[1:].sum() - 1}, options={"maxiter": 1000, "ftol": 1e-12})
        return got.x[1:]

    co, tr = Y[control], Y[treated].mean(0)
    noise = np.diff(co[:, :pre], axis=1).std()
    unit = weights(co[:, :pre].T, tr[:pre], np.sqrt(len(treated)) * noise ** 2 * pre)
    time = weights(co[:, :pre], co[:, -1], 1e-6 * noise ** 2 * len(control))
    gap = tr - unit @ co
    return float(gap[-1] - time @ gap[:pre])


def thirds(panel, values, shock, keep):
    """Effect between quartiles of the dose from the thirds of cities with the most and the least exposure."""
    s = SHOCKS[shock]
    at = np.flatnonzero(keep)
    order = at[np.argsort(values[s["exposure"]][at], kind="stable")]
    low, high = order[:len(at) // 3], order[-(len(at) // 3):]
    years = [*range(2007, s["base"] + 1), s["end"]]
    Y = np.stack([change(panel, s["base"], y) if y != s["base"] else np.zeros((len(panel.cities), 3)) for y in years], 1)
    dose = values[s["dose"]]
    scale = np.subtract(*np.percentile(dose[keep], [75, 25])) / (dose[high].mean() - dose[low].mean())
    return {m: synthetic_did(Y[..., k], high, low, len(years) - 1) * scale for k, m in enumerate(MARGINS)}


def chosen(shock, choice):
    """Controls of the real estimate. While the program and the protocol differ, whoever runs it says which."""
    program, protocol = program_controls(shock)["controls"], PROTOCOL[shock]
    if choice is None and set(program) != set(protocol):
        raise SystemExit(f"{shock}: the program returns {program or 'no control'} and protocol v07 lists {protocol}; "
                         "say which with --controls protocol|program")
    return program if choice == "program" else protocol


def samples(panel, shock):
    """Cities kept by sample. The first is the main one."""
    cities, regions = np.array(panel.cities), np.array(panel.regions)
    main = ~np.isin(cities, SHOCKS[shock]["drop"])
    other = cities != "Cucuta" if shock == "payroll" else np.ones(len(cities), bool)
    out = {f"{main.sum()} cities": main, f"{other.sum()} cities": other}
    out |= {f"without region {r}": main & (regions != r) for r in sorted(set(regions)) if (main & (regions == r)).any()}
    return out


def assembled(panel, pre, values, shock, names, extra=(), draws=DRAWS, paths_by_year=True):
    """Every row of the report of one shock, with `names` as controls. `panel` holds the outcomes, `pre` the years to 2012."""
    s = SHOCKS[shock]
    y, z, d = change(panel, s["base"], s["end"]), values[s["exposure"]], values[s["dose"]]
    keeps = samples(panel, shock)
    main = next(iter(keeps.values()))

    def row(keep, names, outcome=y):
        # With Cucuta, migration has no limits under the scaled statistic: the numerator alone, which assumes equal noise (Eq. 16).
        scaled = not (shock == "migration" and keep[np.array(panel.cities) == "Cucuta"].any())
        got = effect(outcome[keep], d[keep], z[keep], matrix(values, names, keep), draws, scaled=scaled)
        return {"controls": list(names), "cities": int(keep.sum()), "quartile distance": got["quartile distance"],
                "relation of exposure and dose": partial(values, s, names, keep), "effect": dict(zip(MARGINS, got["effect"]))} | (
                    {} if scaled else {"warning": "assumes equal noise in every city"})

    out = {"samples": {k: row(v, names) for k, v in keeps.items()}}
    lists = {"protocol": PROTOCOL[shock], "program": program_controls(shock)["controls"], "other exposure only": (s["other"],), "none": ()}
    lists |= {f"protocol without {n}": tuple(x for x in PROTOCOL[shock] if x != n) for n in PROTOCOL[shock]}
    out["other control lists"] = {k: row(main, v) for k, v in lists.items()}
    out["missing arrows"] = {n: row(main, (*names, n)) for n in (f"trend {shock}", *extra)}
    full = row(main, program_controls(shock)["controls"])
    out["doubtful edges"] = {}
    for name, edges in variants():
        got = program_controls(shock, edges)
        r = full if set(got["controls"]) == set(full["controls"]) else row(main, got["controls"])
        out["doubtful edges"][name] = {"controls": list(got["controls"]), "open paths": [" - ".join(p) for p in got["open"]], "effect": r["effect"],
                                       "depends on this edge": [m for m in MARGINS if r["effect"][m]["zero inside"] != full["effect"][m]["zero inside"]]}
    out["without one city"] = {c: row(main & (np.array(panel.cities) != c), names)["effect"] for i, c in enumerate(panel.cities) if main[i]}
    out["omitted cause"] = {m: omitted(y[main, k], z[main], matrix(values, names, main), names) for k, m in enumerate(MARGINS)}
    out["synthetic thirds"] = thirds(panel, values, shock, main)
    if paths_by_year:
        years = range(s["base"] + 1, int(panel.quarters[-1] // 4) + 1)
        out["by year"] = {str(h): row(main, names, change(panel, s["base"], h))["effect"] | {"main window": h <= s["end"]} for h in years}
    return out


def partial(values, s, names, keep):
    """Correlation of exposure and dose after the controls, and share of the variation of the dose that is left."""
    W = np.column_stack([np.ones(keep.sum()), matrix(values, names, keep)])
    z, d = (v - W @ np.linalg.lstsq(W, v, rcond=None)[0] for v in (values[s["exposure"]][keep], values[s["dose"]][keep]))
    raw = values[s["dose"]][keep]
    return {"correlation": float(np.corrcoef(z, d)[0, 1]), "dose left": float(d @ d / ((raw - raw.mean()) ** 2).sum())}


def placebo(pre, values, choice, draws=DRAWS):
    """Dates before the shocks, and the changes of 2007 to 2012 against each exposure."""
    out = {}
    for shock, s in SHOCKS.items():
        keep = next(iter(samples(pre, shock).values()))
        names = chosen(shock, choice)
        swap = {"usual": "usual before 2009"} if shock == "payroll" else {"usual": None}
        base, end = (2009, 2012) if shock == "payroll" else (2007, 2012)
        for label, a, b, use in ((f"placebo {shock}", base, end, tuple(swap.get(n, n) for n in names)),
                                 (f"changes 2007-2012, {shock}", 2007, 2012, tuple(n for n in names if n != "usual"))):
            use = tuple(n for n in use if n)
            got = effect(change(pre, a, b)[keep], values[s["dose"]][keep], values[s["exposure"]][keep], matrix(values, use, keep), draws)
            out[label] = {"years": [a, b], "controls": list(use), "effect": dict(zip(MARGINS, got["effect"])),
                          "passes": all(e["zero inside"] for e in got["effect"])}
        out[f"exposure and dose, {shock}"] = partial(values, s, names, keep)
    return out


# ---- contrast of signs

def sigma(series, margin):
    """Sign of an arrow written for its margin of unemployment: more employment lowers it. 0 without a sign, None without an arrow."""
    s = ARROWS.get(series, (None, None))[margin == "participation"]
    return None if s is None else s if margin == "participation" else -s


def contrast(parts, confirmed, delta, null, reports=None, effects=None, draws=DRAWS, seed=SEED):
    """Eq. (26). `parts` and `confirmed` are {series: [case, margin]} and `delta` {series: [case]}, the change of the series from the past
    origins; `null` {series: [margin]} is the 95th percentile of the parts without signal. `reports` is {(series, margin): cause};
    `effects` {series: {"moved": +1 or -1, margin: (estimate, low, high)}} holds the inputs that a shock moves."""
    cards, loose, supported = {}, [], {}
    for series in sorted(parts):
        for q, margin in enumerate(("employment", "participation")):
            phi = parts[series][:, q]
            use = confirmed[series][:, q] & (np.abs(phi) > null[series][q]) & (delta[series] != 0) & ~np.isnan(delta[series])
            signs = np.sign(phi[use]) * np.sign(delta[series][use])
            name, s = f"{series}, {margin}", sigma(series, margin)
            if s is None and use.any():
                loose.append(name)
            if not s:
                continue
            share = float((signs == s).mean()) if use.any() else None
            cards[name] = {"expected": s, "reasons": int(use.sum()), "share": share, "plus": int((signs > 0).sum()), "minus": int((signs < 0).sum()),
                           "cause": (reports or {}).get((series, margin)),
                           "reading": "no reading" if share is None or share == .5 else "agrees" if share > .5 else "disagrees"}
            moved = (effects or {}).get(series)
            if moved and margin in moved:
                estimate, low, high = moved[margin]
                cards[name]["effect"] = [estimate, low, high]
                if use.any():
                    supported[name] = bool(np.sign(signs.sum()) * moved["moved"] == np.sign(estimate) and not low <= 0 <= high)
    used = [c for c in cards.values() if c["reasons"]]
    A = p = None
    if used:
        plus, minus = (np.array([c[k] / c["reasons"] for c in used]) for k in ("plus", "minus"))
        s = np.array([c["expected"] for c in used])
        rng = np.random.default_rng(seed)
        score = lambda s: np.where(s > 0, plus, minus).mean(-1)
        A = float(score(s))
        p = float((1 + (score(np.array([rng.permutation(s) for _ in range(draws)])) >= A - 1e-12).sum()) / (draws + 1))
    return {"A": A, "p": p, "arrows with a reading": len(used), "cards": cards, "without an arrow": loose,
            "causally supported": supported or "empty comparison"}


def stored_parts(stored, panel):
    """Parts by series from the reasons of E3, which are stored by block: only a block of one series can be read.
    Returns (parts, confirmed, delta, blocks that need the nested division and are not here)."""
    of = {b: [n for n in panel.input_names if any(n.startswith(k) for k in keys)] for b, keys in BLOCKS.items() if keys}
    single = {j: of[b][0] for j, b in enumerate(BLOCKS) if b in of and len(of[b]) == 1}
    origins = sorted(int(k.split()[0]) for k in stored if k.endswith(" phi"))
    if not origins:
        raise ValueError("no reasons with past origins in the file")
    parts, sure, delta = ({s: [] for s in single.values()} for _ in range(3))
    for o in origins:
        for j, s in single.items():
            x = panel.inputs[panel.input_names.index(s)]
            parts[s].append(stored[f"{o} phi"][0, :, j])
            sure[s].append(stored[f"{o} confirmed"][0, :, j])
            delta[s].append(x[o] - x[past_origins(panel, o)].mean(0))
    join = lambda d: {k: np.concatenate(v) for k, v in d.items()}
    return join(parts), join(sure), join(delta), [b for b, names in of.items() if len(names) > 1]


# ---- command line

def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else str(float(x))  # "inf": no limit
    return x.item() if isinstance(x, np.generic) else x


def main(argv=None):
    root = next((p for p in Path(__file__).resolve().parents if (p / "datasets" / "so3-city-panel").is_dir()), Path.cwd())
    cache = Path.home() / ".cache" / "so3-sources"
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("graph", "implications", "recover", "placebo", "estimate", "forecast", "contrast"))
    a.add_argument("--pre", default=root / "datasets/so3-city-panel/panel-2007-2012.csv", help="panel of 2007 to 2012: controls and placebos")
    a.add_argument("--panel", help="panel with the outcomes of `estimate`, `forecast` and `contrast`")
    a.add_argument("--exposures", default=root / "scripts/analysis/so3_city_exposures.csv")
    a.add_argument("--survey", default=cache / "survey-2007-2012.csv")
    a.add_argument("--gdp", default=cache / "anex-PIBDep-Activecono-2025pr.xlsx")
    a.add_argument("--extra", help="CSV with a column `city` and one column for each missing arrow measured by city")
    a.add_argument("--controls", choices=("protocol", "program"))
    a.add_argument("--open-outcomes", action="store_true", help="allow quarters after 2012")
    a.add_argument("--toy", default=root / "datasets/so3-toy-panel-v04/none.csv", help="noise of `recover`")
    a.add_argument("--stored", help="forecasts.npz of a run (`forecast`) or reasons.npz of E3 (`contrast`)")
    a.add_argument("--null", help="reasons.npz of the panel without signal (`contrast`)")
    a.add_argument("--cards", help="JSON {\"series, margin\": cause named by the reports}")
    a.add_argument("--shock", choices=tuple(SHOCKS), default="payroll")
    a.add_argument("--only", choices=tuple(SHOCKS), help="`estimate`: one shock, when the checks before the outcomes stopped the other one")
    a.add_argument("--origin", help="last quarter the model saw; by default the last one of the base year")
    a.add_argument("--draws", type=int, default=DRAWS)
    a.add_argument("--out", type=Path, help="file for the result; never written over")
    o = a.parse_args(argv)
    if o.out and o.out.exists():
        raise SystemExit(f"{o.out} exists")
    if o.what == "graph":
        got = {k: program_controls(k) | {"protocol": PROTOCOL[k], "same as protocol": set(program_controls(k)["controls"]) == set(PROTOCOL[k])}
               for k in SHOCKS}
        got["doubtful edges"] = {n: {k: program_controls(k, e)["controls"] for k in SHOCKS} for n, e in variants()}
    elif o.what == "contrast":
        panel = closed(read(o.panel or o.pre), o.open_outcomes)
        parts, sure, delta, missing = stored_parts(np.load(o.stored), panel)
        quiet = read(o.toy)
        zero = stored_parts(np.load(o.null), quiet)[0]
        cards = json.loads(Path(o.cards).read_text()) if o.cards else {}
        got = contrast(parts, sure, delta, {k: np.percentile(np.abs(v), 95, axis=0) for k, v in zero.items()},
                       {tuple(k.split(", ")): v for k, v in cards.items()}, draws=o.draws) | {"blocks without parts by series": missing}
    else:
        pre = read(o.pre)
        values = city_values(pre, o.exposures, o.survey, o.gdp)
        extra = ()
        if o.extra:
            with open(o.extra, newline="") as f:
                rows = {r["city"]: r for r in csv.DictReader(f)}
            extra = tuple(k for k in next(iter(rows.values())) if k != "city")
            values |= {k: np.array([float(rows[c][k]) for c in pre.cities]) for k in extra}
        if o.what == "implications":
            got = tested(values, o.draws)
        elif o.what == "recover":
            quiet, got = read(o.toy), {}
            for shock, s in SHOCKS.items():
                keep = next(iter(samples(pre, shock).values()))
                h = s["end"] - s["base"]
                years = sorted(set(quiet.quarters // 4) - {2020, 2021, 2022, 2023, 2024, 2025, 2026})
                sd = float(np.sqrt(np.mean([change(quiet, y, y + h)[:, 2].var() for y in years if y + h in years])))
                got[shock] = {"noise": sd, "coverage": recover(values[s["dose"]][keep], values[s["exposure"]][keep],
                                                               matrix(values, chosen(shock, o.controls), keep), sd, draws=o.draws)}
        elif o.what == "placebo":
            got = placebo(pre, values, o.controls, o.draws)
        else:
            if not o.panel:
                raise SystemExit("--panel: the panel with the outcomes")
            panel = closed(read(o.panel), o.open_outcomes)
            if panel.cities != pre.cities:
                raise SystemExit("both panels need the same cities")
            if o.what == "estimate":
                use = {k: chosen(k, o.controls) for k in ([o.only] if o.only else SHOCKS)}  # before any outcome is used
                got = {k: assembled(panel, pre, values, k, v, extra, o.draws) for k, v in use.items()} | {"placebo": placebo(pre, values, o.controls, o.draws)}
                got["graph"] = {k: program_controls(k) | {"protocol": PROTOCOL[k]} for k in SHOCKS}
            else:
                from City_Margins_Benchmark.score import coherent

                s, names = SHOCKS[o.shock], chosen(o.shock, o.controls)
                stored = np.load(o.stored)["changes"].mean(1).mean(0)  # repetitions, then members: the reference version
                forecasts = coherent(panel, stored)
                keep = next(iter(samples(panel, o.shock).values()))
                origin = o.origin or f"{s['base']}Q4"
                t = [panel.label(i) for i in range(len(panel.quarters))].index(origin)
                some = replace(panel, cities=tuple(np.array(panel.cities)[keep]), rates=panel.rates[:, :, keep])
                got = {"origin": origin} | second(forecasts[:, :, keep], some, values[s["dose"]][keep], values[s["exposure"]][keep],
                                                  matrix(values, names, keep), origin, o.draws)
                same = effect(change(panel, s["base"], int(panel.quarters[t] // 4) + 1)[keep], values[s["dose"]][keep],
                              values[s["exposure"]][keep], matrix(values, names, keep), o.draws)
                got["main estimate of the same year"] = same
    text = json.dumps(plain(got), indent=1) + "\n"
    if o.out:
        o.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
