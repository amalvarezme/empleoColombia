"""Local biplot of the divided reasons, one quarter ahead: the method of the 2025 article as coded by the study of PSANH (ulbiplot.py), on 14 parts (7 groups by 2 margins, in points).
A description of the forecaster, without a verdict. Usage: python -I so3_local_biplot.py <ulbiplot dir> <reasons.npz> <panel.csv> <out.json> <out.npz>"""
import csv, json, sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1]); import numpy as np, ulbiplot as U
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import adjusted_rand_score as ari
G = ["Employment history", "Participation history", "Local structure", "Permits", "Demand, prices, money", "Taxes", "Graduates"]
def layout(a):
    X, s = a; Z = U.embed(X, s); c = U.choose_clusters(Z, ks=(2, 3, 4, 5, 6)); return Z, c, U.trust(X, Z)
def main():
    z = np.load(sys.argv[2]); O = sorted({k.split()[0] for k in z.files}, key=int); V = np.stack([z[f"{o} phi"][0] for o in O])
    R = list(csv.DictReader(open(sys.argv[3]))); cities = list(dict.fromkeys(r["city"] for r in R)); Q = sorted({r["quarter"] for r in R}); reg = {r["city"]: r["region"] for r in R}
    keep = ~np.isnan(V).any(axis=(1, 2, 3)); O = [o for o, k in zip(O, keep) if k]; X = V[keep].reshape(-1, 14); city = np.tile(np.arange(len(cities)), len(O)); when = np.repeat([Q[int(o)] for o in O], len(cities)); year = np.array([w[:4] for w in when])
    with ProcessPoolExecutor(5) as ex: L = list(ex.map(layout, [(X, s) for s in U.SEEDS]))
    Z, c, _ = L[0]; k = c["k"]; two = [U.kmeans(l[0], 2) for l in L]; three = [U.kmeans(l[0], 3) for l in L]; lab = c["labels"]
    lab = lab if (X[lab == 0].mean(0)[0] > X[lab == 1].mean(0)[0]) or k != 2 else 1 - lab
    rng = np.random.default_rng(1701); names = np.array(cities); groups = np.array([reg[n] for n in cities])
    def shuffled(g, unit): u = np.unique(unit); return dict(zip(u, rng.permutation([g[list(unit).index(x)] for x in u])))
    obs_r = U.ami(lab, groups[city]); null_r = [U.ami(lab, rng.permutation(groups)[city]) for _ in range(499)]
    share_city = np.array([(lab[city == i] == 0).mean() for i in range(len(cities))]); share_quarter = {w: float((lab[when == w] == 0).mean()) for w in dict.fromkeys(when)}
    season = {q: float((lab[[w.endswith(q) for w in when]] == 0).mean()) for q in ("Q1", "Q2", "Q3", "Q4")}
    s = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2
    out = {"cases": len(X), "origins": len(O), "first": str(when[0]), "last": str(when[-1]), "neighbours": U.n_neighbors(len(X)), "k by seed": [l[1]["k"] for l in L], "silhouettes seed 0": {str(a): round(b, 3) for a, b in c["silhouettes"].items()},
           "trustworthiness": [round(l[2], 3) for l in L], "ari two clusters against seed 0": [round(float(ari(two[0], t)), 3) for t in two[1:]], "ari three clusters against seed 0": [round(float(ari(three[0], t)), 3) for t in three[1:]],
           "size": np.bincount(lab).tolist(), "mean parts by cluster": {str(j): {f"{G[i // 2]}, {'employment' if i % 2 == 0 else 'participation'}": round(float(X[lab == j].mean(0)[i]), 3) for i in range(14)} for j in range(k)},
           "region ami": round(obs_r, 4), "region p": U.p_value(obs_r, null_r), "share of cluster 0 by season of the origin": season, "share of cluster 0 by city, min max": [float(share_city.min()), float(share_city.max())],
           "variance of two linear components": round(float(s[:2].sum() / s.sum()), 3)}
    json.dump(out, open(sys.argv[4], "w"), indent=1); np.savez(sys.argv[5], X=X, Z=Z, labels=lab, city=city, when=when, cities=names); print(json.dumps(out, indent=1))
if __name__ == "__main__": main()
