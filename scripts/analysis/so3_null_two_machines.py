"""Reasons of the panel without signal: this computer (nested_reasons, 16 quarters) against Kaggle (reasons, all quarters)."""
import sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1])
n, r = np.load(D / "nested_reasons.npz"), np.load(D / "reasons.npz")
at = sorted({int(k.split()[0]) for k in n.files if k.endswith(" phi")})
print("nested keys", [k for k in n.files if k.startswith(str(at[0]) + " ")][:12], [k for k in n.files if " " not in k])
print("whole keys", [k for k in r.files if k.startswith(str(at[0]) + " ")][:12], [k for k in r.files if " " not in k])
from City_Margins.reasons import BLOCKS
names = list(BLOCKS); group = [str(g) for g in n["group"]]
a = np.stack([n[f"{o} phi"][0] for o in at]); b = np.stack([r[f"{o} phi"][0] for o in at])
print("shapes", a.shape, b.shape, "groups", sorted(set(group), key=group.index), names)
s = np.stack([a[:, :, [i for i, g in enumerate(group) if g == k]].sum(2) for k in names], 2)
ca = np.stack([n[f"{o} confirmed_whole"] for o in at]) if f"{at[0]} confirmed_whole" in n.files else None
cb = np.stack([r[f"{o} confirmed"] for o in at]) if f"{at[0]} confirmed" in r.files else None
print("confirmed shapes", None if ca is None else ca.shape, None if cb is None else cb.shape)
for m, name in enumerate(("employment", "participation")):
    x, y = s[..., m], b[..., m]
    print(name, "size here/there", np.abs(x).mean((0, 1)).round(4), np.abs(y).mean((0, 1)).round(4))
    print("  corr", [round(float(np.corrcoef(x[..., g].ravel(), y[..., g].ravel())[0, 1]), 3) for g in range(len(names))], "same sign", (np.sign(x) == np.sign(y)).mean((0, 1)).round(3))
    if ca is not None and cb is not None and ca.shape == cb.shape: print("  confirmed here/there", ca[..., m].mean((0, 1)).round(3), cb[..., m].mean((0, 1)).round(3))
    lead = [i for i, k in enumerate(names) if i >= 2 and "history" not in k]
    print("  95% limit here/there", np.quantile(np.abs(x), .95, (0, 1)).round(3), np.quantile(np.abs(y), .95, (0, 1)).round(3))
