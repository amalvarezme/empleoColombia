"""TabICLv2 and Chronos-2 (E1): trained beforehand by their authors, not trained here.

python -m City_Margins_Benchmark.pretrained tabicl|chronos PANEL.csv OUT --weights HUB [--first-year 2013] [--last-quarter 2012Q4] [--workers 6]

It runs in an environment with `tabicl` 2.2.1 and `chronos-forecasting` 3.0.0, apart from the one of the other methods. HUB is a folder with
the stored weights, in the form of the Hugging Face cache. Nothing is downloaded. The settings are those of the second study (modern.py, tables.py).

TabICLv2 reads the table of the trees and the same training cases, with one model for each horizon, and gives the median. It takes no
weights, so 2020 and 2021 count as any other year. Chronos-2 reads, at each origin, the rate from the first quarter of the panel, and the
other two rates and the inputs as series of the past. Both are deterministic: every repetition would be equal, so one is stored.

Each is stored with all the inputs and with those of version 03, as the other methods that read outside inputs."""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "1")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
from City_Margins import forecaster as F  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from so3_baselines.panel import own_means, read, refits  # noqa: E402

from .runs import SOURCES, only, until  # noqa: E402

NAMES = {"tabicl": "TabICLv2", "chronos": "Chronos-2"}
WEIGHTS = {"tabicl": "models--jingang--TabICL/snapshots/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-regressor-v2-20260212.ckpt",
           "chronos": "models--amazon--chronos-2/snapshots/915ec4364a8c2ad819c5cbfaf17fb092943969b0"}
FITTED = (F.U, F.P)  # employment follows from the identity


class Table(F.Trees):
    """TabICLv2 on the table of the trees."""

    path = None

    def model(self, x, y, _):
        from tabicl import TabICLRegressor

        return Median(TabICLRegressor(n_estimators=4, device="cpu", random_state=0, n_jobs=1, model_path=self.path, allow_auto_download=False).fit(x, y))


class Median:
    def __init__(self, fitted):
        self.fitted = fitted

    def predict(self, x):
        return self.fitted.predict(x, output_type="median")


def table(panel, last, origins, rate, path, kind=Table):
    """Changes [origin, city, horizon] of the model that serves these origins."""
    warnings.filterwarnings("ignore")
    model = type("Stored", (kind,), {"path": path})
    past, n = np.arange(F.WINDOW - 1, last), len(panel.cities)
    y = F.targets(panel, past, rate, last)
    fitted = model(F.cases(panel, past), y, np.ones_like(y), n, len(set(panel.regions)), own_means(panel, last))
    return fitted(F.cases(panel, origins)).reshape(len(origins), n, F.H)


def task(panel, origin, rate, city):
    """What Chronos-2 receives: the past of the rate and of every other series with some value by then."""
    others = {f"rate {k}": panel.rates[k, :origin + 1, city] for k in range(3) if k != rate}
    others |= {k: v[:origin + 1, city] for k, v in zip(panel.input_names, panel.inputs)}
    return {"target": panel.rates[rate, :origin + 1, city].astype("float32"), "past_covariates": {k: v.astype("float32") for k, v in others.items() if np.isfinite(v).any()}}


def alike(tasks):
    """Positions of the tasks with the same names: Chronos-2 takes one set of names in each call."""
    out = {}
    for i, t in enumerate(tasks):
        out.setdefault(tuple(t["past_covariates"]), []).append(i)
    return list(out.values())


def series(panel, origins, rate, pipe):
    """Changes [origin, city, horizon]; `pipe` gives the median path of a list of tasks."""
    n = len(panel.cities)
    tasks = [task(panel, o, rate, c) for o in origins for c in range(n)]
    out = np.full((len(tasks), F.H), np.nan)
    for at in alike(tasks):
        out[at] = pipe([tasks[i] for i in at])
    return out.reshape(len(origins), n, F.H) - panel.rates[rate, origins][..., None]


def chronos(path, threads):
    import torch
    from chronos import BaseChronosPipeline

    torch.set_num_threads(threads)
    stored = BaseChronosPipeline.from_pretrained(path, device_map="cpu")
    return lambda tasks: np.array([q[0, :, 0].numpy() for q in stored.predict_quantiles(tasks, prediction_length=F.H, quantile_levels=[.5])[0]])


def run(panel, name, first_year, workers, path):
    """Changes [1, 1, rate, origin, city, horizon], in the form of runs.methods."""
    out = np.full((1, 1, 3, len(panel.quarters), len(panel.cities), F.H), np.nan)
    jobs = [(last, list(o), r) for last, o in refits(panel, first_year)[::-1] for r in FITTED]
    if name == "chronos":
        pipe = chronos(path, workers)
        got = [series(panel, o, r, pipe) for _, o, r in jobs]
    else:
        got = Parallel(workers)(delayed(table)(panel, *j, path) for j in jobs)
    for (_, o, r), v in zip(jobs, got):
        assert np.isfinite(v).all()
        out[0, 0, r, o] = v
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("model", choices=tuple(NAMES))
    a.add_argument("panel")
    a.add_argument("out", type=Path)
    a.add_argument("--weights", type=Path, required=True)
    a.add_argument("--first-year", type=int, default=2013)
    a.add_argument("--last-quarter")
    a.add_argument("--workers", type=int, default=6)
    o = a.parse_args()
    path = o.weights / WEIGHTS[o.model]
    if not path.exists():
        a.error(f"no stored weights at {path}")
    panel, seconds = read(o.panel), {}
    if o.last_quarter:
        panel = until(panel, o.last_quarter)
    got = {}
    for key, p in (("changes", panel), ("fewer", only(panel, SOURCES["inputs of version 03"]))):
        start = time.perf_counter()
        got[key] = run(p, o.model, o.first_year, o.workers, str(path))
        seconds[key] = round(time.perf_counter() - start, 1)
    o.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(o.out / f"{o.model}.npz", names=np.array([NAMES[o.model]]), **got)
    note = {"panel": Path(o.panel).name, "first year": o.first_year, "last quarter": panel.label(len(panel.quarters) - 1), "workers": o.workers, "weights": WEIGHTS[o.model], "wall seconds": seconds}
    (o.out / f"{o.model}.json").write_text(json.dumps(note, indent=1) + "\n")
    print(json.dumps(note))


if __name__ == "__main__":
    main()
