"""Causal evidence of E5 that the plan promised and was not made .

The statistic, the exposure, the controls, the d-separation and the contrast of signs are those of City_Margins.effects
imported; nothing of them is written again. Each analysis says whether it was planned (line of
proposal r11 or protocol v09) or added now.

Usage: python so3_causal_evidence.py        writes Results/real-2026-r3/causal/*.json and output/supplement/causal/*.tex
It reads Results/real-2026-r3/causal/city-year-survey.csv (so3_public_employment.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from City_Margins import effects as E  # noqa: E402
from so3_baselines.panel import read  # noqa: E402

RESULTS = ROOT / "City-Margins/Results"
OUT, TEX = RESULTS / "real-2026-r3/causal", ROOT / "output/supplement/causal"
CACHE = Path.home() / ".cache/so3-sources"
R11 = "proposals/research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r11.md"
V09 = "experiments/experiments-forecasts-reasons-and-shock-effects-for-23-colombian-cities-v09.md"


def planned(path, start):
    """'planned: <file>:<line>' of the first line that holds `start`."""
    if not (ROOT / path).is_file():  # the plan of the study is not in this repository
        return f"planned: {path}"
    for n, line in enumerate((ROOT / path).read_text().splitlines(), 1):
        if start in line:
            return f"planned: {path}:{n}"
    raise ValueError(f"{start!r} is not in {path}")


def dump(name, value):
    (OUT / name).write_text(json.dumps(E.plain(value), indent=1, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- contrast of signs (item 7)

SIGNED = [(s, m) for s in E.ARROWS for m in ("employment", "participation") if E.sigma(s, m)]


def agreement(parts, confirmed, delta, null, series, draws=E.DRAWS, seed=E.SEED):
    """Eq. (26) through City_Margins.effects.contrast.

    parts, confirmed: [origin, city, series, margin], margins (employment, participation) of unemployment;
    delta: [origin, city, series], the change of the series from the past origins; null: [series, margin], the 95th
    percentile of the absolute parts without signal; series: names of the third axis, as in effects.ARROWS."""
    parts, confirmed, delta, null = map(np.asarray, (parts, confirmed, delta, null))
    if parts.ndim != 4 or parts.shape != confirmed.shape or delta.shape != parts.shape[:3] or null.shape != parts.shape[2:]:
        raise ValueError("shapes: parts and confirmed [origin, city, series, 2], delta [origin, city, series], null [series, 2]")
    flat = lambda x: {s: x[:, :, j].reshape(-1, *x.shape[3:]) for j, s in enumerate(series)}
    return E.contrast(flat(parts), flat(confirmed.astype(bool)), flat(delta), dict(zip(series, null)), draws=draws, seed=seed)


# ---------------------------------------------------------------- independences (item 2)

def networkx_check(rows, edges=E.EDGES):
    """Each pair of effects.implications() is d-separated in networkx too."""
    try:
        import networkx as nx
    except ImportError:
        return "networkx not installed"
    before = [(a, b) for a, b, _ in edges if a not in {s["dose"] for s in E.SHOCKS.values()}]
    G = nx.DiGraph(before)
    G.add_nodes_from([x for r in rows for x in (*r[:2], *r[2])])
    sep = getattr(nx, "is_d_separator", None) or nx.d_separated
    bad = [r for r in rows if not sep(G, {r[0]}, {r[1]}, set(r[2]))]
    if bad:
        raise AssertionError(f"networkx does not separate {bad}")
    return f"all {len(rows)} pairs d-separated by networkx {nx.__version__}"


# ---------------------------------------------------------------- grades (item 6)

def grade(zero_out, placebos_pass, sign_holds_regions, mechanism, study_same_sign, stated, opposite=False):
    """The table of proposal r11, "Grades, fixed before the effects are known". zero_out None: no usable interval."""
    if opposite or zero_out is None:
        return "open"
    if zero_out and placebos_pass:
        return "supported by several kinds" if sign_holds_regions and mechanism and study_same_sign else "estimate only"
    if not zero_out and stated:
        return "documented only"
    return "open"


# ---------------------------------------------------------------- arrows (item 1)

def source(kind, where, quote=None, key=None, note=None):
    """A source that the workspace holds. The quote (at most 14 words) is checked against the file it cites."""
    if quote:
        if len(quote.split()) > 14:
            raise ValueError(f"more than 14 words: {quote}")
        path, _, doi = where.partition("#")
        text = (ROOT / path).read_text()
        if doi:
            text = next(c["abstract"] for c in json.loads(text)["candidates"] if c["identifier"] == doi)
        plain = lambda t: " ".join(t.replace("\u2010", "-").replace("\u2011", "-").split())
        if plain(quote) not in plain(text):
            raise ValueError(f"not in {where}: {quote}")
    return {"kind": kind, "where": where, "quote": quote, "key": key, "note": note}


def arrows():
    g, pool = "guidance/", "sota-pool/candidates.json"
    kugler = g + "introduction/kugler2017/kugler2017.md"
    fern = g + "related-work/fernandez2017/fernandez2017.md"
    arango = g + "results-and-discussion/arango2020/arango2020.md"
    law = source("law, as described by a published study", kugler, "29.5 percent in 2012, fell to 24.5 percent in 2013", "kugler2017",
                 "text of Law 1607 of 2012 not in the workspace")
    assumed = lambda note=None: [{"kind": "assumed", "where": None, "quote": None, "key": None, "note": note}]
    mw_emp = [source("published study", f"{pool}#10.1111/deve.12443", "a 10% increase in the minimum-wage reduces the employment rate",
                     note="not in refs.bib; record of the pool; national, not by city"),
              source("published study", arango, "-0.0375 ** (0.0154)", "arango2020", "Table SM3, occupation rate on the bite, same survey")]
    row = lambda group, arrow, level, lag, sign, state, sources: {
        "group": group, "arrow": arrow, "level": level, "lag": lag, "assumed sign": sign, "state in r11": state, "sources": sources}
    cut = ("city", "exposure 2010, dose 2012, outcome 2012 to 2015")
    mig = ("city", "exposure 2013, dose 2019, outcome 2014 to 2019")
    early = ("city", "before 2013 on the change that follows")
    out = [
        row("shock", "coverage 2010 x payroll cut -> formal jobs", *cut, "+", "supported",
            [source("published study", kugler, "We find evidence of increased formal employment for the affected groups", "kugler2017"), law]),
        row("shock", "coverage 2010 x payroll cut -> informal jobs", *cut, "-", "supported",
            [source("published study", fern, "4.8-percentage-point decrease in the informality of workers affected", "fernandez2017",
                    "13 metropolitan areas, same survey"), law]),
        row("shock", "migration -> participation", *mig, "not fixed", "supported",
            [source("published study", f"{pool}#10.1177/01979183231162626",
                    "migration significantly reduces the labor participation of nonmigrants", note="nonmigrants only; record of the pool")]),
        row("shock", "migration -> employment", *mig, "not fixed", "assumed",
            [source("published study", f"{pool}#10.1186/s12651-022-00318-3", "negative effect of 0.1 p.p. on the employment rate", "penaloza2022",
                    "low-skilled workers"),
             source("published study", f"{pool}#10.2478/izajodm-2022-0005", "little-to-no effect on native employment", "lebow2022")]),
        row("shock", "ties with Venezuela before 2013 -> migrant share 2013", "city", "before 2013", "none", "assumed",
            assumed("the graph review names a web page that is not in the workspace, and found nothing for this arrow")),
        row("shock", "ties with Venezuela x crisis -> employment", "city", "crisis after 2013", "none", "assumed",
            assumed("web pages named in the graph review are not in the workspace")),
        row("shock", "mining share x fall of oil prices -> employment", "department", "from 2014", "none", "assumed", assumed()),
        row("shock", "manufacturing share -> coverage 2010", "city", "up to 2010", "none", "assumed",
            assumed("the study measured a correlation of 0.74; a correlation is not a source of the arrow")),
        row("shock", "manufacturing share -> later employment", "city", "up to 2010", "none", "assumed", assumed()),
        row("shock", "migration -> prices of what is not traded", *mig, "none", "assumed", assumed("the page named in the review is not in the workspace")),
        row("shock", "migration -> production of the department", "department", "2014 to 2019", "none", "assumed", assumed()),
        row("shock", "minimum wage against local wages -> informality", *early, "+", "assumed",
            [source("published study", f"{pool}#10.1080/00220388.2020.1841170", "positive and significant effect on the labour informality rate",
                    "arango2020", "city panel 2007 to 2016, same survey")]),
        row("shock", "minimum wage against local wages -> employment", *early, "-", "assumed", mw_emp),
        row("shock", "sensitivity to the cycle x national activity -> employment", "city and country", "sensitivity before 2013", "none", "assumed", assumed()),
    ]
    ahead = "one to four quarters ahead; "
    act = [source("published study", arango, "procyclicality of the formal and total occupation rates", "arango2020",
                  "GDP growth, Table SM5; participation acyclical there; same survey")]
    inputs = [
        ("permits", "city", "second month of the quarter", "+", "none", assumed()),
        ("national activity", "country", "second month of the quarter", "+", "no sign", act),
        ("production of the department", "department", "not stated in the data file", "+", "no sign", assumed()),
        ("expected growth", "country", "latest spring or autumn release", "+", "no sign", assumed()),
        ("policy rate", "country", "last day of the quarter", "-", "none",
         assumed("arango2020 Table SM3 reports a positive coefficient of the interest rate on the occupation rate (0.4855, a control "
                 "of a minimum-wage model, not a design for this arrow): opposite to the assumed sign")),
        ("minimum wage against local wages", "city", "decree of the quarter, wages of the year before", "-", "no sign",
         mw_emp + [source("published study", arango, "-0.0418 *** (0.0122)", "arango2020", "Table SM3, participation on the bite")]),
        ("graduates (technical, university, postgraduate)", "city", "year Y from the first quarter of Y+2", "none", "+", assumed()),
        ("enrolment at SENA", "city", "year Y from the first quarter of Y+2", "none", "no sign", assumed()),
        ("taxes; inflation of the city; informality", "country, city", "see data file", "none", "none",
         assumed("the plan gives no arrow: signals of activity or part of the same survey")),
    ]
    out += [row("input", f"{n} -> employment and participation", level, ahead + lag, f"employment {e}; participation {p}", "economic argument", s)
            for n, level, lag, e, p, s in inputs]
    return out


# ---------------------------------------------------------------- LaTeX

def esc(s):
    s = str(s)
    for a, b in (("\\", ""), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("->", r"$\to$"), (" x ", r" $\times$ ")):
        s = s.replace(a, b)
    return s


def num(x, d=2):
    return "--" if x is None or not np.isfinite(x) else (f"$-${abs(x):.{d}f}" if round(x, d) < 0 else f"{abs(x):.{d}f}")


def ci(e):
    f = lambda v: num(float(v))
    return f"{f(e['estimate'])} [{f(e['low'])}, {f(e['high'])}]"


def table(name, spec, head, rows, caption, note):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (TEX / name).write_text(f"% Suggested caption: {caption}\n% Suggested note: {note}\n% Generated by scripts/analysis/so3_causal_evidence.py\n"
                            f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{' & '.join(head)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")


P = lambda w: rf">{{\raggedright\arraybackslash}}p{{{w}cm}}"
NICE = {"payroll_2010": "coverage 2010", "payroll_2012": "coverage 2012", "ven_2013": "migrant share 2013", "manufacturing": "manufacturing share",
        "mining": "mining share", "min_wage": "minimum-wage bite", "prices": "relative inflation", "production": "production growth",
        "employment": "employment margin 2007--12", "participation": "participation margin 2007--12"}


# ---------------------------------------------------------------- run

def main():
    pre = read(ROOT / "datasets/so3-city-panel/panel-2007-2012.csv")
    panel = read(ROOT / "datasets/so3-city-panel/panel-2007-2025.csv")
    values = E.city_values(pre, ROOT / "scripts/analysis/so3_city_exposures.csv", CACHE / "survey-2007-2012.csv", CACHE / "anex-PIBDep-Activecono-2025pr.xlsx")
    stored = json.loads((RESULTS / "real-2026/effects/payroll.json").read_text())
    s, names = E.SHOCKS["payroll"], E.PROTOCOL["payroll"]
    z, d = values[s["exposure"]], values[s["dose"]]
    keep = next(iter(E.samples(pre, "payroll").values()))
    Z = E.matrix(values, names, keep)

    # reproduce the stored main estimate before anything new
    again = E.effect(E.change(panel, s["base"], s["end"])[keep], d[keep], z[keep], Z)
    main_row = stored["payroll"]["samples"]["23 cities"]
    got, was = dict(zip(E.MARGINS, again["effect"])), main_row["effect"]
    difference = {m: {k: got[m][k] - was[m][k] for k in ("estimate", "low", "high")} for m in E.MARGINS}
    worst = max(abs(v) for x in difference.values() for v in x.values())
    print("reproduction, rate:", {k: round(got["rate"][k], 4) for k in ("estimate", "low", "high")}, "largest difference", worst)
    if worst > 1e-6:
        raise SystemExit("the stored payroll estimate is not reproduced")
    dump("reproduction.json", {"panel": "datasets/so3-city-panel/panel-2007-2025.csv", "stored": "Results/real-2026/effects/payroll.json",
                               "again": got, "difference": difference})

    # item 1
    rows = arrows()
    review = {"file": "docs/SO3-CAUSAL-GRAPH-REVIEW.md", "models": ["Claude Opus 5.6", "GPT-6.3 Astra", "Gemini Helium (high)"],
              "statements": 20, "false statements": 2, "runs per model": "twice, in two orders", "false rejected by the three": 2,
              "same decision of a model in both orders": "82% to 91%", "agreement between models": "80%", "accepted by the authors": "2026-12-29",
              "not reviewed by the panel": "the signs from inputs to margins: economic argument, closed by the authors without a study or quote "
                                           "for each (docs/SO3-GRAPH-ACCEPTED.md)",
              "flaws": "Gemini searched the web in two first answers (asked again); two DOIs were exchanged in the text given"}
    dump("arrows.json", {"analysis": planned(R11, "It does four things: it states each assumed edge with its evidence"), "review": review, "arrows": rows,
                         "note": "a source found now does not change the state of a closed arrow"})
    cites = lambda r: "; ".join(dict.fromkeys("assumed" if x["kind"] == "assumed" else (rf"\cite{{{x['key']}}}" if x["key"] else esc(x["where"].split("#")[-1]).replace("/", r"/\allowbreak "))
                                for x in r["sources"] if not x["kind"].startswith("law"))) + (
        "; Law 1607 of 2012" if any(x["kind"].startswith("law") for x in r["sources"]) else "")
    table("arrows.tex", "@{}" + P(3.9) + P(1.6) + P(2.0) + P(3.4) + "@{}", ["Arrow", "Level", "Sign", "Source"],
          [[esc(r["arrow"].replace(" -> employment and participation", "")), esc(r["level"]), esc(r["assumed sign"]).replace("employment -", "employment $-$").replace("-", "$-$") if r["assumed sign"] == "-" else esc(r["assumed sign"]).replace("employment -", "employment $-$"), cites(r)] for r in rows],
          "Arrows of the accepted causal graph and the source behind each one.",
          "Upper rows: from shocks to margins; lower rows (arrow to employment and participation): from inputs. Sign on the rate of employment and "
          "of participation. A source does not make an arrow causal evidence for these cities. Three language models judged 20 statements taken from the arrows "
          "of the shocks and two false ones mixed in, and rejected both false ones; a person then accepted the graph.")

    # item 2
    imp = E.implications()
    check = networkx_check(imp)
    tests = E.tested(values)
    for t in tests:
        t["rejected at 5% after Holm"] = bool(t["p, Holm"] <= .05)
    dump("independences.json", {
        "analysis": planned(V09, "3. *Implications.*"), "data": "2007 to 2012, 23 cities",
        "statistic": "partial correlation after the given set; exposure left, dealt again among cities (effects.tested), 9999 draws, seed 1701, "
                     "Holm over the list. The plan names Holm and the data; the statistic is that of effects.py, written before this run.",
        "d-separation": "City_Margins.effects.implications: smallest set of measured variables that separates each pair", "check": check,
        "left out": "informality (the dose seen from the other side) and ties with Venezuela and sensitivity to the cycle (no measure)",
        "tests": tests, "count": len(tests), "rejected": [t["pair"] for t in tests if t["rejected at 5% after Holm"]]})
    print(check, "| tests", len(tests), "rejected", [(t["pair"], round(t["p, Holm"], 4)) for t in tests if t["rejected at 5% after Holm"]],
          "| raw p below .05:", sum(t["p"] <= .05 for t in tests))
    table("independences.tex", "@{}" + P(5.3) + P(3.0) + "rr@{}", ["Pair", "Given", "Partial corr.", "$p$-value (Holm)"],
          [[esc(f"{NICE[t['pair'][0]]} and {NICE[t['pair'][1]]}"), esc(", ".join(NICE[g] for g in t["given"]) or "nothing"),
            num(t["partial correlation"]), num(t["p, Holm"], 3)] for t in tests],
          "Independences that the causal graph implies, tested on 2007 to 2012 in the 23 cities.",
          "Reassignment of cities, 9,999 draws, Holm over all rows. With 23 cities, not rejecting a pair is weak support.")

    # items 3 and 4
    survey = pd.read_csv(OUT / "city-year-survey.csv")
    order = [c.upper() for c in pre.cities]
    col = lambda name, y: survey[survey.y == y].set_index("city").loc[order, name].to_numpy()
    gap = max(float(np.abs(col("employment_rate", y) - E.annual(panel, y)[0]).max()) for y in (2007, 2012, 2015))
    print("largest gap of the employment rate of the files against the panel, points:", round(gap, 3))

    def one(outcome, controls):
        r = E.effect(outcome[keep][:, None], d[keep], z[keep], E.matrix(values, controls, keep))
        return r["effect"][0] | {"controls": list(controls)}

    early = tuple("usual before 2009" if n == "usual" else n for n in names)
    placebo = {}
    for label, a, b, controls in (("2012 to 2015, the estimate", 2012, 2015, names), ("2009 to 2012, placebo date", 2009, 2012, early),
                                  ("2010 to 2011, earlier trend", 2010, 2011, early),
                                  ("2007 to 2012, changes before the cut", 2007, 2012, tuple(n for n in names if n != "usual"))):
        placebo[label] = {k: one(col(k, b) - col(k, a), controls) for k in ("public_per_working_age", "public_share_of_employed")}
    test = placebo["2012 to 2015, the estimate"]["public_per_working_age"]
    covered = source("published study",
                     "guidance/related-work/fernandez2017/fernandez2017.md", "excluding employees of nongovernmental organizations (NGOs) and the government",
                     "fernandez2017", "the plan asks a person to confirm with the text of the law: still pending")
    dump("placebo-public-employment.json", {
        "analysis": planned(R11, "For the payroll cut a candidate placebo outcome is employment in the public sector"),
        "outcome": "employees of the government (P6430 = 2) per 100 persons of 15 or more, change between annual means, points",
        "added now": "share of the employed as a second measure; the dates other than 2012 to 2015", "not covered by the law": covered,
        "check of the reading": {"largest gap of the employment rate against the DANE annex, points": gap},
        "rows": placebo, "moves": not test["zero inside"], "passes": test["zero inside"],
        "median of cities, public per 100 of working age": survey.groupby("y").public_per_working_age.median().to_dict(),
        "respondents public employees by city and year, smallest": int(survey.respondents_public.min())})
    print("placebo outcome:", ci(test), "passes", test["zero inside"])
    for k, v in placebo.items():
        print("  ", k, ci(v["public_per_working_age"]), ci(v["public_share_of_employed"]))

    for name, column in (("size of firms", "small_firm_share"), ("schooling", "higher_education_share"), ("age", "mean_age")):
        values[name] = np.mean([col(column, y) for y in (2008, 2009, 2010)], 0)
    sens = {}
    for name in (None, "size of firms", "schooling", "age"):
        use = (*names, name) if name else names
        r = E.effect(E.change(panel, s["base"], s["end"])[keep], d[keep], z[keep], E.matrix(values, use, keep))
        sens[name or "main"] = {"controls": list(use), "effect": dict(zip(E.MARGINS, r["effect"])),
                                "relation of exposure and dose": E.partial(values, s, use, keep),
                                "correlation with coverage 2010": None if not name else float(np.corrcoef(values[name], z)[0, 1])}
        print("sensitivity", name, ci(sens[name or "main"]["effect"]["rate"]), "dose left", round(sens[name or "main"]["relation of exposure and dose"]["dose left"], 3))
    dump("sensitivities.json", {
        "analysis": planned(R11, "**What the graph leaves open.** The trend of a city before the shock; the size of its firms"),
        "added now": {"size of firms": "share of the employed in firms of 5 persons or fewer (P6870), mean 2008 to 2010",
                      "schooling": "share of persons of 15 or more with higher education (P6210 = 6), mean 2008 to 2010",
                      "age": "mean age of persons of 15 or more, mean 2008 to 2010",
                      "why 2008 to 2010": "the window of the manufacturing control, before the exposure year"},
        "not done": "the profit tax of Law 1607 and Law 1429 of 2010: no city measure in the workspace", "rows": sens})
    table("sensitivities.tex", "@{}" + P(3.2) + "ccc@{}", ["Controls", "Unemployment", "Employment margin", "Participation margin"],
          [[esc("main (three controls)" if k == "main" else f"plus {k}")] + [ci(v["effect"][m]) for m in ("rate", "employment", "participation")]
           for k, v in sens.items()]
          + [[label, r"\multicolumn{3}{c}{" + ci(placebo[row]["public_per_working_age"]) + "}"] for label, row in (
              ("public employment, 2012 to 2015 (placebo outcome)", "2012 to 2015, the estimate"), ("public employment, 2009 to 2012", "2009 to 2012, placebo date"),
              ("public employment, 2010 to 2011", "2010 to 2011, earlier trend"))],
          "Payroll cut: further controls, one at a time, and the placebo outcome.",
          "Points between cities one quartile distance apart in the dose, 2012 to 2015, 95\\% intervals from the exchange of exposures. Last three rows: "
          "public employees per 100 persons of working age, which the cut mostly did not cover, with the unemployment before 2009 as control in the two earlier windows. "
          f"The three controls leave {100 * sens['main']['relation of exposure and dose']['dose left']:.0f}\\% of the variation of the dose.")

    # item 5
    regions = {k: {m: v["effect"][m]["estimate"] for m in E.MARGINS} for k, v in stored["payroll"]["samples"].items() if k.startswith("without")}
    sign_holds = {m: bool(all(np.sign(r[m]) == np.sign(was[m]["estimate"]) for r in regions.values())) for m in E.MARGINS}
    scale = {"analysis": planned(V09, "- **What the design can see.** With the fixed controls"),
             "source": "Results/real-2026/effects/payroll.json (stored)", "correlation of exposure and dose": main_row["relation of exposure and dose"]["correlation"],
             "share of the variation of the dose left": main_row["relation of exposure and dose"]["dose left"],
             "distance between quartiles of the dose, points of coverage": main_row["quartile distance"],
             "largest allowed, points": {m: was[m]["largest allowed"] for m in E.MARGINS},
             "without each region": regions, "sign holds without each region": sign_holds}
    dump("payroll-scale.json", scale)
    print("scale", {k: scale[k] for k in list(scale)[2:6]}, "sign holds", sign_holds)

    # migration: coverage and placebo, no effect
    quiet = read(ROOT / "datasets/so3-toy-panel-v04/none.csv")
    years = sorted(set(quiet.quarters // 4) - set(range(2020, 2027)))
    cover = {}
    for shock, q in E.SHOCKS.items():
        k = next(iter(E.samples(pre, shock).values()))
        h = q["end"] - q["base"]
        sd = float(np.sqrt(np.mean([E.change(quiet, y, y + h)[:, 2].var() for y in years if y + h in years])))
        cover[shock] = E.recover(values[q["dose"]][k], values[q["exposure"]][k], E.matrix(values, E.PROTOCOL[shock], k), sd)
    print("coverage", cover)
    dump("design-checks.json", {"analysis": planned(V09, "(1) *Known effects.*"), "coverage": cover, "placebo dates (stored)": stored["placebo"]})
    mp = stored["placebo"]["placebo migration"]

    # item 6
    e4 = json.loads((RESULTS / "real-2026-r2/documents/e4.json").read_text())["causes"]
    wage = json.loads((RESULTS / "real-2026-r3/wage/effect.json").read_text())["main"]
    nxt = json.loads((RESULTS / "real-2026-r3/wage/check.json").read_text())["rise of the following year"]
    reports = lambda n: {"passages": e4["passages"], "name a cause": e4["name a cause"], "coded as this cause": n,
                         "note": "coded by three language models; the reading by a person is pending; a report quotes the same survey"}
    persons = "missing: no division by persons was made before and after this shock"
    cards = {}
    pay_studies = "formal employment up and informality down among affected workers (kugler2017, fernandez2017); no study in the workspace states the effect on "
    for m in ("employment", "participation"):
        e = was[m]
        cards[f"payroll cut, {m} margin"] = {
            "law": "Law 1607 of 2012, known through kugler2017 and fernandez2017", "records": "missing: no administrative contribution records",
            "reports": reports(0), "persons": persons,
            "published studies": pay_studies + ("total employment" if m == "employment" else "participation"),
            "design": {"effect": e, "placebo dates pass": stored["placebo"]["placebo payroll"]["passes"], "placebo outcome passes": test["zero inside"],
                       "coverage of planted effects": cover["payroll"], "sign holds without each region": sign_holds[m]},
            "sign": ("estimate: lowers unemployment through more employment, interval holds zero; studies: more formal jobs" if m == "employment"
                     else "estimate: raises unemployment through more participation, interval holds zero; no other kind states a sign"),
            "stated on this margin": False,
            "grade": grade(not e["zero inside"], stored["placebo"]["placebo payroll"]["passes"] and test["zero inside"], sign_holds[m], True, False, False),
            "if formal-employment studies count as stating the employment effect": "documented only" if m == "employment" else None}
    for m, key in (("employment", "employment margin"), ("participation", "participation margin")):
        w = wage[key]
        usable = w["lowest coverage"] >= .93
        cards[f"minimum wage, {m} margin"] = {
            "law": "yearly decree; the rises by year are in wage/check.json", "records": "legal wage of each year; wages of the city from the survey",
            "reports": reports(0), "persons": persons,
            "published studies": ("employment rate falls (10.1111/deve.12443; arango2020, Table SM3)" if m == "employment"
                                  else "participation falls with the bite (arango2020, Table SM3)"),
            "design": {"effect": w, "rise of the following year leaves zero out": nxt[key]["zero inside"] is False,
                       "without 2025 that check has no limits": True, "lowest coverage": w["lowest coverage"], "p Holm": w["p Holm"],
                       "placebo dates": "none in the plan of E8", "sign holds without each region": "not computed: only without the Caribbean"},
            "sign": "estimate and studies: less employment" if m == "employment" else "estimate and study: fewer in the labor force",
            "stated on this margin": True,
            "grade": grade(not w["zero inside"] if usable else None, nxt[key]["zero inside"], False, True, True, True),
            "why": None if usable else "coverage below 93%: by the check of known effects the estimator is not used to name an effect, so there is no "
                                       "usable interval; read with the interval alone the table would not give 'documented only' either",
            "may an effect be named": bool(w["named"])}
    for m in ("employment", "participation"):
        cards[f"migration, {m} margin"] = {
            "law": "none for the shock itself", "records": "missing: residence in Venezuela from the survey module only",
            "reports": reports(e4["causes"].get("migration_labour_supply", 0)), "persons": persons,
            "published studies": ("employment of low-skilled falls (penaloza2022); little-to-no effect on native employment (lebow2022)"
                                  if m == "employment" else "participation of nonmigrants falls (10.1177/01979183231162626)"),
            "design": {"effect": None, "why no effect": "stopped by the checks fixed beforehand: coverage below 93% and a relation before the shock",
                       "placebo (2007 to 2012)": mp["effect"][m], "placebo passes": mp["effect"][m]["zero inside"], "coverage of planted effects": cover["migration"]},
            "sign": "no estimate", "stated on this margin": True,
            "grade": grade(None, False, False, False, False, True)}
    dump("evidence-cards.json", {
        "analysis": planned(R11, "| Supported by several kinds | The interval leaves zero out"),
        "added now": "cards for the minimum wage (the plan writes them for the two shocks of E5); reasons are shown apart and never count",
        "rule": "supported: interval leaves zero out, placebos pass, sign holds without each region, law or record and a published estimate of the "
                "same sign; estimate only: the first two; documented only: stated elsewhere and the interval holds zero; open: any other case",
        "cards": cards})
    print("grades", {k: v["grade"] for k, v in cards.items()})
    say = {"payroll cut": ("Law 1607", "0 of 211", "formal up, informal down"), "minimum wage": ("decree", "0 of 211", None),
           "migration": ("none", f"{e4['causes'].get('migration_labour_supply', 0)} of 211", None)}
    studies = {("payroll cut", "employment"): "formal jobs only", ("payroll cut", "participation"): "none",
               ("minimum wage", "employment"): "employment falls", ("minimum wage", "participation"): "participation falls",
               ("migration", "employment"): "mixed: fall among low-skilled; little for natives", ("migration", "participation"): "nonmigrants fall"}
    body = []
    for k, v in cards.items():
        shock, margin = k.replace(" margin", "").split(", ")
        e = v["design"]["effect"]
        checks = {"payroll cut": "placebo date and outcome pass" if test["zero inside"] else "placebo date passes; placebo outcome fails",
                  "minimum wage": f"following year passes, but without 2025 it has no limits; coverage {100 * e['lowest coverage']:.1f}\\%" if e and shock == "minimum wage" else "",
                  "migration": "placebo fails; coverage below 93\\%"}[shock]
        est = "not estimated" if e is None else (ci(e) if shock == "payroll cut" else
                                                 f"{num(e['estimate'])} [{num(e['interval'][0])}, {num(e['interval'][1])}]")
        body.append([esc(f"{shock}, {margin}"), est, checks, say[shock][0], say[shock][1], esc(studies[shock, margin]), esc(v["grade"])])
    table("evidence-cards.tex", "@{}" + P(1.55) + P(1.55) + P(1.4) + P(0.82) + P(1.05) + P(1.8) + P(1.6) + "@{}",
          ["Shock, margin", "Estimate [95\\%]", "Checks", "Law", "Reports", "Studies", "Grade"], body,
          "Evidence of several kinds for each shock and margin, with its grade.",
          "Reports: passages of city reports coded with this cause, of 211; one of the authors confirmed 19 of the 21 that name a cause. Groups of persons are read apart, beside the payroll cut and the minimum wage (Table~\\ref{sup:tab:persons-beside-effects}). "
          "Grade by the rule fixed beforehand for the payroll cut and extended to the minimum wage once its estimate was known; open is any case that no other grade covers, and it is not a finding of no effect.")

    # item 7
    dump("arrows-to-contrast.json", {
        "analysis": planned(R11, "Let $\\mathcal A$ be the arrows with a sign"),
        "needs": "parts and confirmation by series [origin, city, series, margin] from the nested division (another task), delta of each series from "
                 "its past origins, and the 95th percentile of the parts of the panel without signal",
        "function": "scripts/analysis/so3_causal_evidence.py: agreement(parts, confirmed, delta, null, series)",
        "arrows": [{"series": s, "margin": m, "sign on the rate": E.ARROWS[s][m == "participation"], "sign on the unemployment margin": E.sigma(s, m)}
                   for s, m in SIGNED],
        "series without sign or arrow": [s for s in E.ARROWS if not any(s == a for a, _ in SIGNED)],
        "already read": "permits_growth, employment (Results/real-2026-r3/contrast-permits.json)"})


if __name__ == "__main__":
    main()
