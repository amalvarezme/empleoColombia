"""One agreement and one contradiction by survey region, drawn at random (seed 1701) among the counted statements of the city reports; phases of the reports. Calls no model."""
import json, os, random, sys
from collections import Counter
from pathlib import Path
from City_Margins_Benchmark import documents as D
from so3_baselines.panel import read
W, R = Path(os.path.expanduser("~/.cache/so3-sources/e4")), Path(__file__).resolve().parents[2]
panel = read(R / "datasets/so3-city-panel/panel-2007-2026.csv")
plain = lambda t: D.plain(t).lower() if hasattr(D, "plain") else t.lower()
reg = {plain(c): r for c, r in zip(panel.cities, panel.regions)}
reports = D.load(W.parent / "icer-text")
cases = [c for c in json.loads((W / "cases.json").read_text()) if not c["decoy"]]
got = {m: D.read_answers(W, m)[0] for m in D.READERS}
moved = {tuple(r[:3]): r[3] for r in json.loads((W / "moves.json").read_text())}
rows = {}
for c in cases:
    reads = [D.checked(reports[c["report"]], a[c["id"]], c["year"]) for a in got.values()]
    rows |= {(c["city"], c["year"], v): x | {"report": c["report"]} for v, x in D.vote(reads).items()}
st = D.statements(rows)
S = {k: s for k, s in st.items() if k[2] in D.CITY_INPUTS and moved.get(k, "unknown") != "unknown"}
print(len(S), "counted statements;", Counter(s == moved[k] for k, s in S.items()))
rng, out = random.Random(1701), []
for r in sorted(set(reg.values())):
    for ok in (True, False):
        pool = sorted(k for k, s in S.items() if (s == moved[k]) == ok and reg[plain(k[0])] == r and not rows[k]["table"])
        if pool:
            k = rng.choice(pool); out.append({"region": r, "agrees": ok, "of": len(pool), "city": k[0], "year": k[1], "input": k[2], "report says": S[k], "data": moved[k], "report": rows[k]["report"], "page": rows[k]["page"], "quote": " ".join(rows[k]["quote"].split())})
        else:
            print("none:", r, ok)
for o in out: print(json.dumps(o, ensure_ascii=False))
p = D.phases(st, moved); same = sum(v for k, v in p.items() if k.split(" / ")[0] == k.split(" / ")[1]); print("phases", sum(p.values()), "same", same)
f = {(a, b): "" for a in "rf" for b in "rf"}
json.dump({"quotes": out, "phases": p, "phases, cases": sum(p.values()), "phases, same pair": same}, open(R / "City-Margins/Results/real-2026-r3/restored/report-quotes.json", "w"), ensure_ascii=False, indent=1)
