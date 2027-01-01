"""The two attributions of each reason side by side: Shapley parts and line-integral parts (integrated gradients in the network, block steps in the trees),
by member, input group and margin, one quarter ahead. A description after the results, without a verdict. Reads reasons.npz only.
Usage: PYTHONPATH=<signed>/src python so3_hybrid_agreement.py PANEL RESULTS OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np
from City_Margins import reasons as R
from City_Margins_Benchmark import score as Q

panel, res = Q.read(sys.argv[1]), Path(sys.argv[2])
z, mask, blocks = np.load(res / "reasons.npz"), Q.scored(panel), list(R.BLOCKS)
rows = [o for o in range(len(panel.quarters) - 1) if mask[o + 1] and f"{o} phi_members" in z.files]
a, b, phi, conf = (np.concatenate([z[f"{o} {k}"][0].reshape(-1, 23, 7, 2) for o in rows], 1) for k in ("phi_members", "psi", "phi", "confirmed"))
pct = lambda x: np.round(100 * x, 1)
same, members = np.sign(a) == np.sign(b), np.sign(a[0]) == np.sign(a[1])
four = same.all(0) & members
assert (four == conf[0].astype(bool)).mean() > .999, (four == conf[0].astype(bool)).mean()
lead = np.abs(phi[0][:, 3:]).argmax(1) + 3
out = {"cases": int(a.shape[1]), "quarters": len(rows), "members": list(Q.MEMBERS)}
for q, m in enumerate(("employment", "participation")):
    L = lead[:, q]; n = np.arange(len(L)); at = lambda x: x[n, L, q]
    out[m] = {"same sign of both methods, by member (%)": {k: float(pct(same[i, ..., q].mean())) for i, k in enumerate(Q.MEMBERS)},
              "correlation of both methods, by member": {k: round(float(np.corrcoef(a[i, ..., q].ravel(), b[i, ..., q].ravel())[0, 1]), 3) for i, k in enumerate(Q.MEMBERS)},
              "same sign of both members, Shapley (%)": float(pct(members[..., q].mean())), "four signs equal (%)": float(pct(four[..., q].mean())),
              "four signs equal, by group (%)": dict(zip(blocks, pct(four[..., q].mean(0)).tolist())),
              "mean size, by group (points)": dict(zip(blocks, np.abs(phi[0][..., q]).mean(0).round(3).tolist())),
              "leading group: same sign of both methods, by member (%)": {k: float(pct(at(same[i]).mean())) for i, k in enumerate(Q.MEMBERS)},
              "leading group: same sign of both members (%)": float(pct(at(members).mean())), "leading group: four signs equal (%)": float(pct(at(four).mean())),
              "leading group, all cases (%)": {blocks[j]: float(pct((L == j).mean())) for j in range(3, 7)},
              "leading group, four signs (%)": {blocks[j]: float(pct(at(four)[L == j].mean())) for j in range(3, 7)}}
Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
