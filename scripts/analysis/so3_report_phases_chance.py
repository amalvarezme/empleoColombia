"""Pairs of directions (employment, participation) that a city report and the data share, against 9,999 exchanges of the data among reports (seed 1701)."""
import json, random
from collections import Counter
from pathlib import Path
F = Path(__file__).resolve().parents[2] / "City-Margins/Results/real-2026-r2/restored/report-quotes.json"
d = json.loads(F.read_text()); L, R = Counter(), Counter()
for k, v in d["phases"].items():
    a, b = k.split(" / "); L[a] += v; R[b] += v
n, same = sum(L.values()), d["phases, same pair"]
left, right, rng, c = list(L.elements()), list(R.elements()), random.Random(1701), 0
for _ in range(9999):
    rng.shuffle(right); c += sum(a == b for a, b in zip(left, right)) >= same
d["phases, same pair by chance"], d["phases, p"] = sum(L[k] * R[k] for k in L) / n, (c + 1) / 10000
F.write_text(json.dumps(d, ensure_ascii=False, indent=1)); print(n, same, d["phases, same pair by chance"], d["phases, p"])
