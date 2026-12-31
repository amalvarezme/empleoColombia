"""Map of the 23 cities as TikZ paths, for the method diagram (same colors and cities as so3_city_map.py).
Usage: python -I so3_map_tikz.py <geojson> <height in mm>  (prints the paths, lower left corner at the origin, units of 1 mm)"""
import json, math, re, sys
from pathlib import Path
src = (Path(__file__).parent / "so3_city_map.py").read_text(); ns = {}
exec(src[src.index("REGIONS ="):src.index("def main")], ns); R, C = ns["REGIONS"], ns["CITIES"]
def rdp(p, e):
    if len(p) < 3: return p
    (x0, y0), (x1, y1) = p[0], p[-1]; L = math.hypot(x1 - x0, y1 - y0)
    d = [abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / L if L else math.hypot(x - x0, y - y0) for x, y in p]; i = max(range(len(p)), key=d.__getitem__)
    return rdp(p[:i + 1], e)[:-1] + rdp(p[i:], e) if d[i] > e else [p[0], p[-1]]
sys.setrecursionlimit(10000); data = json.load(open(sys.argv[1])); H = float(sys.argv[2]); rings = []
color = {d: n for n, (_, ds) in R.items() for d in ds}
for f in data["features"]:
    n = f["properties"]["shapeName"]
    if n.startswith("San Andr"): continue
    g = f["geometry"]; parts = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    for p in parts:
        q = [tuple(x[:2]) for x in p[0]]; xs, ys = zip(*q)
        if (max(xs) - min(xs)) * (max(ys) - min(ys)) > .02: rings.append((color.get(n), q))
X = [x for _, q in rings for x, _ in q]; Y = [y for _, q in rings for _, y in q]; k = H / (max(Y) - min(Y)); t = lambda x, y: ((x - min(X)) * k, (y - min(Y)) * k)
key = {"Bogotá": "mapBogota", None: "mapNone"}
for n, (c, _) in R.items(): print(f"\\definecolor{{{key.get(n, 'map' + n)}}}{{HTML}}{{{c[1:]}}}")
print("\\definecolor{mapNone}{HTML}{EFEFEC}"); print(f"% width {(max(X) - min(X)) * k:.1f} mm")
for n, q in rings:
    h = len(q) // 2; s = rdp([t(*p) for p in q[:h + 1]], .12)[:-1] + rdp([t(*p) for p in q[h:]], .12)
    print(f"\\filldraw[draw=white, line width=0.3pt, fill={key.get(n, 'map' + str(n))}] " + " -- ".join(f"({x:.2f},{y:.2f})" for x, y in s[:-1]) + " -- cycle;")
for n, (la, lo, _) in C.items(): x, y = t(lo, la); print(f"\\filldraw[draw=white, line width=0.3pt, fill={'mapBogota' if n == 'Bogotá' else 'pgink'}] ({x:.2f},{y:.2f}) circle ({1.05 if n == 'Bogotá' else 0.62});")
