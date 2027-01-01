"""Folder of results of the constrained forecaster: what does not depend on it is copied from real-2026-r2, the rest comes from the new runs.

python so3_build_r3.py OUT_FOLDER   Stored fits give forecasts.npz until the official run exists; nothing is written over."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(W / "scripts/analysis"), str(W / "src")]
OLD = W / "City-Margins/Results/real-2026-r2"
RUNS = Path.home() / ".cache/so3-runs"
SAME = ["methods", "fewer", "tabicl", "chronos", "tabpfn-ts", "network_reasons"]
FOLDERS = ["causal", "wage", "people"]


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    put = lambda a, b: None if (out / b).exists() or not Path(a).exists() else (shutil.copytree if Path(a).is_dir() else shutil.copy2)(a, out / b)
    for k in SAME:
        for x in ("npz", "json"):
            put(OLD / f"{k}.{x}", f"{k}.{x}")
    for k in FOLDERS:
        put(OLD / k, k)
    for x in ("npz", "json"):
        put(OLD / f"forecasts.{x}", f"without_sign.{x}")
        for k in ("reasons", "nested_reasons", "sources"):
            put(RUNS / f"signed-r3/{k}.{x}", f"{k}.{x}")
        put(RUNS / f"signed-r3/real/forecasts.{x}", f"forecasts.{x}")
    if not (out / "forecasts.npz").exists():
        from so3_signed_growth import PANEL, joined
        from so3_baselines.panel import read
        p = read(PANEL)
        c = joined(RUNS / "signed", p, "signed", 5)[:, :, :, 0]
        np.savez_compressed(out / "forecasts.npz", changes=c, by_city=np.full((2, 1, *c.shape[2:]), np.nan))
        (out / "forecasts.json").write_text(json.dumps({"preliminary": "joined from the stored fits, without the forecasts city by city"}) + "\n")
    print(sorted(x.name for x in out.iterdir()))


main(Path(sys.argv[1]))
