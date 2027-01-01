"""Share of cases whose leading reason is confirmed, by margin, with the scoring rule of the article, in the 47 quarters and in all 55:
the synthetic panel without any signal, the one with planted signals and the cities. Stored runs only.

Usage: PYTHONPATH=src python scripts/analysis/so3_no_signal_confirmed.py <none.csv> <signal.csv>"""
import sys
import numpy as np
from City_Margins import reasons as R
from City_Margins_Benchmark import score as Q

root = "City-Margins/Results/"
for name, csv_, folder in (("without signal", sys.argv[1], "synthetic-v04-r3/none"), ("planted signals", sys.argv[2], "synthetic-v04-r3/signal"), ("cities", "datasets/so3-city-panel/panel-2007-2026.csv", "real-2026-r3")):
    panel, z = Q.read(csv_), np.load(root + folder + "/reasons.npz")
    print(name, panel.label(0), panel.label(len(panel.quarters) - 1))
    for span, mask in (("47", Q.scored(panel)), ("55", panel.quarters >= 2013 * 4)):
        kept = []
        for o in range(len(panel.quarters) - 1):
            if not mask[o + 1] or f"{o} phi" not in z:
                continue
            g = lambda k: z[f"{o} {k}"][0]
            a = Q.S.agreement(g("phi"), g("confirmed"), g("confirmed_whole"), Q.moved(panel, o, R.past_origins(panel, o)), g("value") - g("base"))
            kept.append(~np.isnan(a["divided"]))
        k = np.concatenate(kept)
        print("  quarters", len(kept), "asked", span, "cases", int(k.sum()), "of", k.size, "share", round(100 * k.mean(), 1), "by margin", (100 * k.mean(0)).round(1))
