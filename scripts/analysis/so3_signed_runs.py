"""Runs of the study with the forecaster that keeps the sign of growth, one file for each quarter, so that a stop loses little.

python so3_signed_runs.py reasons|nested|sources|join OUT_FOLDER WORKERS   (PYTHONPATH = src of the code to use)

The models trained for the reasons of a quarter are kept in OUT/models and read again by `nested`, which needs the same ones."""
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from City_Margins import reasons as R
from City_Margins_Benchmark import runs as K
from joblib import Parallel, delayed
from so3_baselines.panel import read, scored

PANEL = str(Path(__file__).resolve().parents[2] / "datasets/so3-city-panel/panel-2007-2026.csv")
OLD = Path(__file__).resolve().parents[2] / "City-Margins/Results/real-2026-r2"
REPETITIONS, TRAINED = 5, K.trained


def kept(folder):
    """`runs.trained`, with the models of each quarter kept in a file."""
    def trained(panel, origin, repetitions, horizon=1, device=None):
        file = folder / f"{origin}-{horizon}.joblib"
        if not file.exists():
            got = TRAINED(panel, origin, repetitions, horizon, device)
            joblib.dump(got, file.with_suffix(".part"), compress=1)
            os.replace(file.with_suffix(".part"), file)
        return joblib.load(file)
    return trained


def one(kind, panel, origin, out):
    file = out / kind / f"{origin}.npz"
    if file.exists():
        return
    import torch
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    K.trained = kept(out / "models")
    got = {"reasons": K.reasons_of, "nested": K.nested_reasons_of}[kind](panel, origin, REPETITIONS)
    with open(file.with_suffix(".part"), "wb") as f:
        np.savez_compressed(f, **got)
    os.replace(file.with_suffix(".part"), file)


def origins(kind, panel):
    every = range(2013 * 4 - 1 - int(panel.quarters[0]), len(panel.quarters) - 1)
    return [o for o in reversed(every) if kind == "reasons" or scored(panel)[o + 1]]


def join(panel, out):
    """The files of `runs.store`, from those of each quarter."""
    from City_Margins import nested as D
    for kind, name in (("reasons", "reasons"), ("nested", "nested_reasons")):
        got, seconds = {}, np.zeros(2)
        for o in origins(kind, panel):
            with np.load(out / kind / f"{o}.npz") as z:
                got |= {f"{o} {k}": z[k] for k in z if k != "seconds"}
                seconds += z["seconds"]
        record = {"panel": Path(PANEL).name, "first year": 2013, "last quarter": panel.label(len(panel.quarters) - 1), "repetitions": REPETITIONS,
                  "networks": "one by one", "sign of growth": True, "core seconds": dict(zip(("trainings", "parts"), np.round(seconds, 1).tolist()))}
        if kind == "nested":
            group = D.groups(R.owners(panel.input_names))
            got |= {"series": np.array(D.names(panel.input_names)), "group": np.array(list(R.BLOCKS))[group], "cities": np.array(panel.cities)}
            np.savez_compressed(out / f"{name}.npz", **got)
            record["settings"] = K.nested_settings(panel, D.ORDERS)
            record["difference from the stored reasons"] = K.against(got, group, out / "reasons.npz")
        else:
            np.savez_compressed(out / f"{name}.npz", **got)
        (out / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")


def sources(panel, out, workers):
    """PTAH with some kinds of source only. A kind without any growth series has no sign to keep, so its stored run is the same and is read."""
    from City_Margins.forecaster import signed
    old, all_of, seconds = np.load(OLD / "sources.npz"), [], {}
    for i, (kind, starts) in enumerate(K.SOURCES.items()):
        part = K.only(panel, starts)
        if signed(part.input_names, 0) is None:
            all_of.append(old["changes"][i])
            seconds[kind] = "read from the run without signs"
            continue
        got, sec = K.forecasts(part, 2013, REPETITIONS, workers, 0, (K.F.U, K.F.P))
        all_of.append(got["changes"])
        seconds[kind] = round(sum(sec.values()), 1)
        print(kind, seconds[kind], flush=True)
    np.savez_compressed(out / "sources.npz", names=np.array(list(K.SOURCES)), changes=np.stack(all_of))
    (out / "sources.json").write_text(json.dumps({"panel": Path(PANEL).name, "first year": 2013, "repetitions": REPETITIONS, "sign of growth": True, "core seconds": seconds}, indent=1) + "\n")


if __name__ == "__main__":
    kind, out, workers = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    panel, start = read(PANEL), time.time()
    for d in ("models", "reasons", "nested"):
        (out / d).mkdir(parents=True, exist_ok=True)
    if kind == "join":
        join(panel, out)
    elif kind == "sources" and (out / "sources.elsewhere").exists():
        print("sources runs on Colab", flush=True)
    elif kind == "sources":
        sources(panel, out, workers)
    else:
        Parallel(workers)(delayed(one)(kind, panel, o, out) for o in origins(kind, panel))
    print(kind, "done in", round(time.time() - start), "s", flush=True)
