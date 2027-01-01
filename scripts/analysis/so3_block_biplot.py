"""Local biplot of the reasons by economic block: so3_local_biplot.py on 12 parts (the two histories of the state of the labor market and the four other blocks, by 2 margins), 47 quarters without 2020 and 2021.
A description, without a verdict. Usage: python -I so3_block_biplot.py <ulbiplot dir> <city-blocks.npz> <panel.csv> <out.json> <out.npz>"""
import csv, json, sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1]); import numpy as np, ulbiplot as U
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import adjusted_rand_score as ari
def layout(a):
    X, s = a; Z = U.embed(X, s); return Z, U.choose_clusters(Z, ks=(2, 3, 4, 5, 6)), U.trust(X, Z)
def main():
    d = np.load(sys.argv[2]); G = list(d["blocks"]); cities = list(d["cities"]); V = d["parts"]; at = d["parts_at"]
    reg = {r["city"]: r["region"] for r in csv.DictReader(open(sys.argv[3]))}; X = V.reshape(-1, 12); city = np.tile(np.arange(len(cities)), len(at)); when = np.repeat([str(d["labels"][o]) for o in at], len(cities))
    with ProcessPoolExecutor(5) as ex: L = list(ex.map(layout, [(X, s) for s in U.SEEDS]))
    Z, c, _ = L[0]; two = [U.kmeans(l[0], 2) for l in L]; lab = c["labels"]; k = c["k"]
    lab = lab if k != 2 or X[lab == 0].mean(0)[0] > X[lab == 1].mean(0)[0] else 1 - lab
    rng = np.random.default_rng(1701); groups = np.array([reg[n] for n in cities]); obs = U.ami(lab, groups[city]); null = [U.ami(lab, rng.permutation(groups)[city]) for _ in range(499)]
    share = np.array([(lab[city == i] == 0).mean() for i in range(len(cities))]); last = when == when[-1]
    out = {"cases": len(X), "first": str(when[0]), "last": str(when[-1]), "k by seed": [l[1]["k"] for l in L], "silhouettes seed 0": {str(a): round(float(b), 3) for a, b in c["silhouettes"].items()}, "trustworthiness": [round(float(l[2]), 3) for l in L],
           "ari two clusters against seed 0": [round(float(ari(two[0], t)), 3) for t in two[1:]], "size": np.bincount(lab).tolist(), "mean parts": {str(j): {f"{G[i // 2]}, {'EP'[i % 2]}": round(float(X[lab == j].mean(0)[i]), 3) for i in range(12)} for j in range(k)},
           "region p": float(U.p_value(obs, null)), "share of the first by city, min max": [float(share.min()), float(share.max())], "first at the last origin": [cities[i] for i in city[last & (lab == 0)]], "second at the last origin": [cities[i] for i in city[last & (lab == 1)]]}
    json.dump(out, open(sys.argv[4], "w"), indent=1); np.savez(sys.argv[5], X=X, Z=Z, labels=lab, city=city, when=when, cities=np.array(cities)); print(json.dumps(out))
if __name__ == "__main__": main()
