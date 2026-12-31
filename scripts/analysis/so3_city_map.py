"""Map of Colombia by department and survey region with the 23 cities, for the method diagram.
Boundaries: geoBoundaries COL ADM1 (IGAC, 2024), CC BY 4.0. Usage: python -I so3_city_map.py <geojson> <out.pdf> [plain]
With "plain", cities are dots without names and the legend is left out, for the method diagram."""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import PolyCollection
plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "Nimbus Roman", "Times New Roman", "DejaVu Serif"], "pdf.fonttype": 42})
REGIONS = {"Caribbean": ("#86C5BD", ["Atlántico", "Bolívar", "Cesar", "Córdoba", "La Guajira", "Magdalena", "Sucre"]),
           "Central": ("#F2C19B", ["Antioquia", "Caldas", "Caquetá", "Huila", "Quindío", "Risaralda", "Tolima"]),
           "Eastern": ("#B9D3A8", ["Boyacá", "Meta", "Norte de Santander", "Santander", "Cundinamarca"]),
           "Pacific": ("#D3B5D8", ["Cauca", "Chocó", "Nariño", "Valle del Cauca"]), "Bogotá": ("#A87900", ["Distrito Capital de Bogotá"])}
CITIES = {"Barranquilla": (10.97, -74.80, "l"), "Cartagena": (10.40, -75.51, "l"), "Montería": (8.75, -75.88, "l"), "Riohacha": (11.54, -72.91, "u"), "Santa Marta": (11.24, -74.20, "u"),
          "Sincelejo": (9.30, -75.40, "l"), "Valledupar": (10.47, -73.25, "r"), "Armenia": (4.53, -75.68, "ld"), "Florencia": (1.61, -75.61, "r"), "Ibagué": (4.44, -75.24, "rd"),
          "Manizales": (5.07, -75.52, "ru"), "Medellín": (6.25, -75.56, "r"), "Neiva": (2.93, -75.28, "r"), "Pereira": (4.81, -75.69, "lu"), "Bucaramanga": (7.12, -73.12, "r"),
          "Cúcuta": (7.89, -72.51, "r"), "Tunja": (5.54, -73.36, "r"), "Villavicencio": (4.14, -73.63, "rd"), "Cali": (3.45, -76.53, "l"), "Pasto": (1.21, -77.28, "l"),
          "Popayán": (2.44, -76.61, "l"), "Quibdó": (5.69, -76.66, "l"), "Bogotá": (4.71, -74.07, "ru")}
BOG = "Distrito Capital de Bogotá"
MOVE = {"Ibagué": (1, -6, "center"), "Manizales": (-3, 6.5, "left"), "Pereira": (-3.4, .4, "right"), "Armenia": (-3.4, -3.4, "right"), "Riohacha": (-2, 6, "center"), "Santa Marta": (-1, 6, "right")}
def main(source, out, plain=False):
    data = json.load(open(source)); fig, ax = plt.subplots(figsize=(3.1, 4.1))
    color = {d: c for c, ds in REGIONS.values() for d in ds}; names = {f["properties"]["shapeName"] for f in data["features"]}
    missing = set(color) - names; assert not missing, missing
    assert len(CITIES) == 23
    for f in data["features"]:
        n = f["properties"]["shapeName"]
        if n.startswith("San Andr"): continue
        g = f["geometry"]; parts = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        ax.add_collection(PolyCollection([p[0] for p in parts], facecolor=color.get(n, "#EFEFEC"), edgecolor="white", linewidth=.5))
    for n, (la, lo, side) in CITIES.items():
        ax.plot(lo, la, "o", ms=4.6 if n == "Bogotá" else 3.2, mfc=color[BOG] if n == "Bogotá" else "#20252B", mec="white", mew=.5, zorder=3)
        if plain: continue
        dx, ha = (3.4, "left") if "r" in side else (-3.4, "right"); dy = 2.6 if "u" in side else -2.6 if "d" in side else 0
        if side == "u": dx, dy, ha = 1, 5.5, "right"
        dx, dy, ha = MOVE.get(n, (dx, dy, ha))
        ax.annotate(n, (lo, la), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6.4, color="#20252B", zorder=4,
                    path_effects=[pe.withStroke(linewidth=1.3, foreground="white", alpha=.75)])
    for i, (r, (c, _)) in enumerate([*REGIONS.items(), ("No city in the panel", ("#EFEFEC", 0))]):
        if plain: break
        ax.add_patch(plt.Rectangle((-79.4, -.9 - .58 * i), .55, .38, fc=c, ec="#777", lw=.4)); ax.text(-78.65, -.71 - .58 * i, r, fontsize=6.6, va="center", color="#20252B")
    ax.set_xlim(-79.6, -66.6); ax.set_ylim(-4.4, 12.9); ax.set_aspect(1); ax.axis("off")
    fig.savefig(out, bbox_inches="tight", pad_inches=.02); fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight", pad_inches=.02)
main(sys.argv[1], sys.argv[2], "plain" in sys.argv[3:])
