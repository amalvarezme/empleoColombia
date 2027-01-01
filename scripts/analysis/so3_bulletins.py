"""Second set of reports of E4: the regional bulletins of the central bank, fourth quarters of 2013 to 2025, read with the form of the first set.

so3_bulletins.py sections                what each bulletin gives: characters by section and cities named in its labor section
so3_bulletins.py requests                WORK/cases.json and one request by bulletin and city, decoys included; sends nothing
so3_bulletins.py read MODEL WORKERS      SENDS the pending requests to one reader
so3_bulletins.py score                   WORK/bulletins.json
so3_bulletins.py table                   the table of the supplement
so3_bulletins.py sheet                   100 passages and 12 decoys for a person, and the key apart

Rules fixed on 31 December 2026, before any answer was read:
1. One request by bulletin and city of its region, when the labor section names the city. Same form, readers, vote of two of three, check of passages and 20 decoys as the first set.
2. A bulletin is about a fourth quarter, so a statement is compared with the change of that quarter against the same quarter a year before.
   The comparison of the first set, with the change of the yearly mean, is given beside it. Building and inflation use the value of the fourth quarter in both.
3. A movement counts as stable within the same part (0.3 / 1.362) of the usual change, here that of the fourth quarters from 2007 to 2012.
4. The advantage of the own report is that of Eq. (13), over every city input stated about at least two quarters. The other cities of the comparison are those of the same year.
   Blocks of years are the check that three years could not give. Pandemic years are also left out in a second reading.
5. The set is counted apart. It has no verdict and does not change the one of H3, whatever it gives."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
from City_Margins_Benchmark import documents as D  # noqa: E402

CACHE = Path.home() / ".cache/so3-sources"
TEXT, WORK = CACHE / "ber/text", CACHE / "ber/work"
PANEL, IPC = ROOT / "datasets/so3-city-panel/panel-2007-2026.csv", CACHE / "anex-IPC-Indices-nov2026.xlsx"
REGION = {"bogota": ["Bogota"], "centro": ["Florencia", "Ibague", "Neiva"], "costa-caribe": ["Barranquilla", "Cartagena", "Monteria", "Riohacha", "Santa Marta", "Sincelejo", "Valledupar"],
          "eje-cafetero": ["Armenia", "Manizales", "Pereira"], "noroccidente": ["Medellin", "Quibdo"], "nororiente": ["Bucaramanga", "Cucuta", "Tunja"],
          "suroccidente": ["Cali", "Pasto", "Popayan"], "suroriente": ["Villavicencio"]}
REGION["central-cafetera"] = REGION["eje-cafetero"]
START = {"summary": r"panorama economico", "labor": r"mercado laboral", "prices": r"precios|inflacion", "construction": r"construccion( e inmobiliario| y vivienda)?"}
NEXT = (r"panorama economico|agropecuario.*|agricultura|mineria.*|industria.*|servicios publicos|electricidad.*|construccion( e inmobiliario| y vivienda)?|materiales de construccion|comercio( y turismo| interno)?|"
        r"turismo|transporte|sistema financiero.*|financiero|comercio exterior|exportaciones|importaciones|sector externo|mercado laboral|precios|inflacion|otras variables( economicas)?.*|fuentes.*|recuadro.*|"
        r"siglas.*|glosario|anexo.*|sector publico.*|confianza.*|expectativas.*")
CAPS = {"summary": 5000, "labor": 9000, "prices": 3000, "construction": 3000}  # they add up to the limit of the first set


def titles(lines):
    """[(heading without its numeral or None, sure)] by line. It starts with a capital letter after an empty line or a numeral and has at most seven words.

    `sure`: it has a numeral or opens a page of the bulletins from 2024 on. The labels of a chart look like headings but are never sure, so only a sure one ends a section."""
    out, last, empty = [], "", True
    for _, line in lines:
        if not line:
            out.append((None, False))
            empty = True
            continue
        m = re.match(r"^\W*((?:[IVX]+|\d+)\s*[.)])?\s*(.*)$", line)
        text, sure = m[2], bool(m[1] or re.fullmatch(r"\W*(?:[IVX]+|\d+)\s*[.)]?", last) and re.search(r"[IVX]", last) or re.match(r"Bolet.n Econ.mico Regional", last))
        good = not re.search(r"\.{4}|…", line) and len(text.split()) <= 7 and text[:1].isupper() and text[-1:] not in ".,;:-" and (sure or empty)
        out.append((re.sub(r"\s*\d+$", "", D.plain(text)).strip(), sure) if good else (None, False))
        last, empty = line, False
    return out


def sections(pages):
    """Every place where a heading appears, joined: some bulletins have a chapter by department and others repeat the heading in each page."""
    lines = [(n, x.strip()) for n, page in enumerate(pages, 1) for x in page.split("\n")]
    names, out = titles(lines), {}
    for name, start in START.items():
        keep = set()
        for i, (t, _) in enumerate(names):
            if t and re.fullmatch(start, t):
                j = next((j for j in range(i + 1, len(lines)) if names[j][1] and re.fullmatch(NEXT, names[j][0]) and not re.fullmatch(start, names[j][0])), len(lines))
                keep |= set(range(i + 1, j))
        out[name] = [(n, D.squeeze(x)) for n, x in D.prose([line if k in keep else (line[0], "") for k, line in enumerate(lines)])]
    return out


def packet(got, city, without=None):
    """The paragraphs that name the city go first when a section does not fit, then the rest in the order of the bulletin."""
    out = []
    for name, rows in got.items():
        rows = [r for r in rows if not (without and D.names_city(r[1], without))]
        left, kept = CAPS[name], {}
        for i in sorted(range(len(rows)), key=lambda i: not D.names_city(rows[i][1], city)):
            text = rows[i][1]
            if len(text) > left:
                if kept:
                    continue
                text = text[:left].rsplit(" ", 1)[0]
            kept[i], left = text, left - len(text)
        parts, last = [], None
        for i in sorted(kept):
            parts.append(f"[page {rows[i][0]}]\n{kept[i]}" if rows[i][0] != last else kept[i])
            last = rows[i][0]
        if parts:
            out.append(f"## {name.upper()}\n" + "\n\n".join(parts))
    return "\n\n".join(out)


def bulletins():
    out = {}
    for f in sorted(TEXT.glob("*.txt")):
        year, region = re.fullmatch(r"BER-(\d{4})-T4-(.+)", f.stem).groups()
        pages = f.read_text(encoding="utf-8").rstrip("\f").split("\f")
        got = sections(pages)
        named = [c for c in REGION[region] if any(re.search(rf"\b{re.escape(D.plain(c))}\b", D.plain(t)) for _, t in got["labor"])]
        out[f.stem] = {"year": int(year), "region": region, "pages": pages, "sections": got, "cities": named}
    return out


def cases(B):
    real = [{"report": n, "city": c, "year": b["year"], "decoy": False, "text": packet(b["sections"], c)} for n, b in B.items() for c in b["cities"]]
    rng, fake = D.random.Random(D.SEED), []
    for c in rng.sample(real, len(real)):
        others = [o for o in real if o["year"] == c["year"] and c["city"] not in REGION[B[o["report"]]["region"]]]
        if others and len(fake) < D.DECOYS:
            o = rng.choice(others)
            fake.append(c | {"report": o["report"], "text": packet(B[o["report"]]["sections"], o["city"], without=c["city"]), "decoy": True})
    out = real + fake
    rng.shuffle(out)
    return [{"id": f"B{i:03d}"} | c for i, c in enumerate(out, 1)]


def prompt(case):
    y, old = case["year"], D.prompt(case)
    new = old.replace(f"Read an annual report on the year {y}, written in Spanish.", f"Read a regional bulletin on the fourth quarter of {y}, written in Spanish. It covers several cities of a region or one city.")
    assert new != old
    return new


def fourth(values_year, panel):
    """The values of the year with the three rates of the labor survey taken in the fourth quarter."""
    out, start = dict(values_year), int(panel.quarters[0])
    for (c, i, y) in values_year:
        if i in ("unemployment", "employment", "participation"):
            x, t = panel.rates[("unemployment", "employment", "participation").index(i)], y * 4 + 3 - start
            if 0 <= t < len(x) and np.isfinite(x[t, list(panel.cities).index(c)]):
                out[c, i, y] = float(x[t, list(panel.cities).index(c)])
            else:
                del out[c, i, y]
    return out


def score():
    """Everything of rule 2 to 5, plus what the bulletins add to the first reports in the years that both cover."""
    from so3_baselines.panel import read

    B, C = bulletins(), json.loads((WORK / "cases.json").read_text())
    A = {m: D.read_answers(WORK, m)[0] for m in D.READERS}
    panel = read(PANEL)
    mean = D.yearly_values(panel, D.national_inflation(IPC))
    moved = {"fourth quarter": D.moves(fourth(mean, panel)), "yearly mean": D.moves(mean)}
    reports = {n: b["pages"] for n, b in B.items()}
    real = [c for c in C if not c["decoy"] and all(c["id"] in a for a in A.values())]
    each, rows = {m: {} for m in A}, {}
    for c in real:
        reads = {m: D.checked(reports[c["report"]], a[c["id"]], c["year"]) for m, a in A.items()}
        for m, r in reads.items():
            each[m] |= {(c["city"], c["year"], v): x for v, x in r.items()}
        rows |= {(c["city"], c["year"], v): x | {"report": c["report"]} for v, x in D.vote(list(reads.values())).items()}
    stated = D.statements(rows)
    labor = ("unemployment", "employment", "participation")

    def test(s, m, years=None, inputs=None):
        d = {k: v for k, v in D.advantage(s, m).items() if (years is None or k[1] in years) and (inputs is None or k[2] in inputs)}
        r = D.compare(d)
        r.pop("verdict")  # rule 5
        own = [stated.get(k) == m[k] for k in d] if s is stated else []
        return r | {"own agrees": float(np.mean(own)) if own else None}

    out = {"rules": __doc__.split("Rules fixed")[1], "bulletins": len(B), "measures": D.measures(C, reports, A), "statements": len(stated), "statements by input": dict(Counter(k[2] for k in stated)),
           "statements by year": dict(sorted(Counter(k[1] for k in stated).items()))}
    for name, m in moved.items():
        out[name] = {"all": test(stated, m), "labor rates": test(stated, m, inputs=labor), "without 2020 and 2021": test(stated, m, years=set(range(2013, 2026)) - {2020, 2021}),
                     "2016 to 2025": test(stated, m, years=range(2016, 2026)), "observed sentences only": test(D.statements(rows, observed=True), m), "any period": test(D.statements(rows, least=0), m),
                     "each reader": {r: test(D.statements(each[r]), m) for r in A}, "each input": {i: test(stated, m, inputs=(i,)) for i in D.CITY_INPUTS}}
    first = CACHE / "e4-69"
    R, FC = D.load(CACHE / "icer-text-69"), json.loads((first / "cases.json").read_text())
    FA = {m: D.read_answers(first, m)[0] for m in D.READERS}
    old = {}
    for c in FC:
        if not c["decoy"] and all(c["id"] in a for a in FA.values()):
            old |= {(c["city"], c["year"], v): x for v, x in D.vote([D.checked(R[c["report"]], a[c["id"]], c["year"]) for a in FA.values()]).items()}
    before = D.statements(old)
    both = [k for k in stated if k in before]
    out["beside the first reports"] = {"statements of both": len(both), "same direction": sum(stated[k] == before[k] for k in both), "opposite": sum({stated[k], before[k]} == {"rise", "fall"} for k in both),
                                       "only in the bulletin, same years": sum(k not in before and k[1] <= 2015 for k in stated), "only in the first report": sum(k not in stated for k in before)}
    out["documented"] = [{"city": k[0], "year": k[1], "input": k[2], "direction": s, "report": rows[k]["report"], "page": rows[k]["page"], "quote": rows[k]["quote"], "table": rows[k]["table"], "kind": rows[k]["kind"],
                          "context": D.around(reports[rows[k]["report"]][rows[k]["page"] - 1], rows[k]["quote"])} for k, s in sorted(stated.items()) if s == moved["fourth quarter"].get(k)]
    disagree = [k for k, s in stated.items() if {s, moved["fourth quarter"].get(k)} == {"rise", "fall"}]
    out["opposite to the data"] = [{"city": c, "year": y, "input": i, "stated": stated[c, y, i], "report": rows[c, y, i]["report"], "page": rows[c, y, i]["page"], "quote": rows[c, y, i]["quote"]} for c, y, i in sorted(disagree)]
    out["statements list"] = [[*k, s, moved["fourth quarter"].get(k), rows[k]["report"], rows[k]["page"], rows[k]["quote"]] for k, s in sorted(stated.items())]
    D.dump(WORK / "bulletins.json", out)
    short = lambda r: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("cases", "cities", "years", "mean", "lower", "upper", "p", "own agrees")} | {"blocks": {k: round(v, 3) for k, v in r.get("blocks of years", {}).items() if isinstance(v, float)}}
    print({k: out[k] for k in ("statements", "statements by input", "statements by year", "beside the first reports")}, len(disagree), "opposite to the data")
    print(json.dumps(out["measures"]))
    for name in moved:
        for k, r in out[name].items():
            print(name, "|", k, "|", short(r) if "cases" in r else {a: short(b) for a, b in r.items()})


def table():
    r = json.loads((WORK / "bulletins.json").read_text())
    q, y = r["fourth quarter"], r["yearly mean"]
    p = lambda v: "$<$0.001" if v < .001 else f"{v:.3f}"
    cell = lambda a: f"{100 * a['mean']:.1f} [{100 * a['lower']:.1f}, {100 * a['upper']:.1f}]".replace("-", "$-$")
    name = {"unemployment": "Unemployment", "employment": "Employment", "participation": "Participation", "informality": "Informality", "building": "Building", "inflation": "Inflation"}
    rows = [("Every statement", q["all"], y["all"]), ("Three labor rates", q["labor rates"], y["labor rates"]), ("Without 2020--2021", q["without 2020 and 2021"], y["without 2020 and 2021"]), ("From 2016 to 2025", q["2016 to 2025"], y["2016 to 2025"]), None]
    rows += [(n, q["each input"][i], y["each input"][i]) for i, n in name.items()]
    body = ["\\midrule" if x is None else f"{x[0]} & {x[1]['cases']:,} & {100 * x[1]['own agrees']:.1f} & {cell(x[1])} & {cell(x[1]['blocks of years'])} & {p(x[1]['blocks of years']['p'])} & {cell(x[2])} \\\\" for x in rows]
    text = ["% Suggested caption: Statements of the regional bulletins that agree with the data of their own city, and advantage over the statements about other cities of the same year, in points.",
            "% Suggested note: Limits in brackets, one-sided at 5\\% each. The $p$-value is one-sided, by exchange of signs over the 13 years. Yearly mean: the comparison used for the first reports. Two statements on production are only in the first rows.".replace("\\\\%", "\\%"),
            "\\begin{tabular}{@{}lrrcccc@{}}", "\\toprule", "& & Own city & \\multicolumn{3}{c}{Advantage, change of the fourth quarter} & Yearly mean \\\\", "\\cmidrule(lr){4-6}\\cmidrule(lr){7-7}",
            "Statements & Cases & agrees (\\%) & Over cities & Over years & $p$-value & Over cities \\\\", "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]
    (ROOT / "output/supplement/tables/regional-bulletins.tex").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main():
    step = sys.argv[1]
    if step in ("sections", "requests"):
        B = bulletins()
        if step == "sections":
            for n, b in B.items():
                size = {k: sum(len(t) for _, t in v) for k, v in b["sections"].items()}
                miss = [c for c in REGION[b["region"]] if c not in b["cities"]]
                if miss or min(size.values()) < 600 or size["labor"] > 14000:
                    print(n, size, "not named:", miss)
            print(len(B), "bulletins,", sum(len(b["cities"]) for b in B.values()), "bulletin-cities", dict(sorted(Counter(b["year"] for b in B.values() for _ in b["cities"]).items())))
            return
        assert not (WORK / "cases.json").exists(), "requests exist already"
        C = cases(B)
        for c in C:
            D.dump(WORK / "requests" / f"{c['id']}.json", {"id": c["id"], "prompt": prompt(c), "schema": D.schema()})
        D.dump(WORK / "cases.json", C)
        print(len(C), "requests,", sum(c["decoy"] for c in C), "decoys,", sum(len(prompt(c)) for c in C) // 4, "tokens, about")
    elif step == "read":
        D.send(WORK, sys.argv[2], int(sys.argv[3]))
    elif step == "score":
        score()
    elif step == "table":
        table()
    elif step == "sheet":
        D.write_sheet(json.loads((WORK / "bulletins.json").read_text())["documented"], WORK / "sheet-bulletins.csv", WORK / "sheet-bulletins-key.json")


if __name__ == "__main__":
    main()
