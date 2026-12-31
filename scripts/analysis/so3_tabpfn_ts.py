"""TabPFN-TS, outside reference of E6: trained beforehand by its authors on synthetic tables, not trained here.

python so3_tabpfn_ts.py PANEL.csv OUT [--first-year 2013] [--last-quarter 2012Q4] [--device cpu|cuda] [--workers 4] [--stride 1]
python so3_tabpfn_ts.py --check TOY.csv        no value after the origin changes a forecast, and the store has the form of pretrained.py

Interpreter: cache/venv (tabpfn-time-series 1.0.5, tabpfn 2.2.1). Weights: tabpfn-v2-regressor-2noar4o2.ckpt, the default of
that version, revision 02a4470 of Prior-Labs/TabPFN-v2-reg, Prior Labs License 1.1 (Apache 2.0 with attribution: "Built with PriorLabs-TabPFN").
The license of the weights has to be accepted by whoever runs it.

Each city and rate is read alone, from the first quarter of the panel to the origin, with the features of the package (index, calendar, automatic
seasons). The median of one to four quarters ahead is stored as a change. Unemployment and participation are forecast; employment follows from the
identity. Nothing leaves the computer: the default of the package is its cloud client, which is never used here, and telemetry is off."""
import argparse, json, os, sys, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path.cwd()
os.environ.update(TABPFN_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1", TABPFN_ALLOW_CPU_LARGE_DATASET="1")
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "1")
sys.path.insert(0, os.environ.get("SO3_SRC", str(ROOT / "src")))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from so3_baselines.panel import HORIZONS, read, refits
WEIGHTS = Path(os.environ.get("TABPFN_WEIGHTS", ROOT / "cache/weights/tabpfn-v2-regressor-2noar4o2.ckpt"))
H, FITTED = len(HORIZONS), (0, 2)  # unemployment and participation


def stamp(quarter, n):
    return pd.date_range(f"{quarter // 4}-{3 * (quarter % 4) + 1:02d}-01", periods=n, freq="QS")


def forecast(first, history, device):
    """Changes [city, horizon] over the last value of `history` (quarter, city), whose first quarter is `first`."""
    warnings.filterwarnings("ignore")
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn_time_series import FeatureTransformer, TimeSeriesDataFrame
    from tabpfn_time_series.defaults import TABPFN_TS_DEFAULT_CONFIG
    from tabpfn_time_series.features import AutoSeasonalFeature, CalendarFeature, RunningIndexFeature
    from tabpfn_time_series.tabpfn_worker import TabPFNWorker
    torch.set_num_threads(1)

    class Local(TabPFNWorker):
        def _get_tabpfn_engine(self):
            return TabPFNRegressor(model_path=str(WEIGHTS), device=device, random_state=0)

    t, n = len(history), history.shape[1]
    when = stamp(first, t + H)
    frame = lambda values, dates: TimeSeriesDataFrame(pd.DataFrame({"target": values.T.ravel()}, index=pd.MultiIndex.from_product([range(n), dates], names=["item_id", "timestamp"])))
    past, future = FeatureTransformer([RunningIndexFeature(), CalendarFeature(), AutoSeasonalFeature()]).transform(frame(history, when[:t]), frame(np.full((H, n), np.nan), when[t:]))
    worker = Local(TABPFN_TS_DEFAULT_CONFIG, num_workers=1)
    got = [worker._prediction_routine(c, past.loc[c], future.loc[c])["target"].to_numpy() for c in range(n)]
    return np.stack(got) - history[-1][:, None]


def run(panel, first_year, workers, device, stride=1):
    """Changes [1, 1, rate, origin, city, horizon], as pretrained.run."""
    out = np.full((1, 1, 3, len(panel.quarters), len(panel.cities), H), np.nan)
    jobs = [(r, o) for _, origins in refits(panel, first_year) for o in origins for r in FITTED][::-1][::stride]
    got = Parallel(workers)(delayed(forecast)(int(panel.quarters[0]), panel.rates[r, :o + 1], device) for r, o in jobs)
    for (r, o), v in zip(jobs, got):
        assert np.isfinite(v).all(), (r, o)
        out[0, 0, r, o] = v
    return out


def check(path):
    p = read(path); o, few = 40, slice(0, 3)
    a = forecast(int(p.quarters[0]), p.rates[0, :o + 1, few], "cpu")
    wrong = p.rates.copy(); wrong[:, o + 1:] = 99.
    b = forecast(int(p.quarters[0]), wrong[0, :o + 1, few], "cpu")
    assert np.array_equal(a, b) and a.shape == (3, H) and np.isfinite(a).all()
    assert list(stamp(2012 * 4 + 3, 2).strftime("%Y-%m")) == ["2012-10", "2013-01"]
    c = forecast(int(p.quarters[0]), p.rates[0, :o + 1, slice(1, 3)], "cpu"); assert np.allclose(c, a[1:], atol=1e-5)  # each city alone
    s = np.sin(np.arange(48) * np.pi / 2)[:, None] * 2 + 10; d = forecast(2001 * 4, s, "cpu")[0] + s[-1]  # a pure season is recovered
    assert np.abs(d - (np.sin(np.arange(48, 52) * np.pi / 2) * 2 + 10)).max() < .3, d
    print("check passed; forecast changes", a.round(2).tolist())


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--check"); a.add_argument("panel", nargs="?"); a.add_argument("out", type=Path, nargs="?")
    a.add_argument("--first-year", type=int, default=2013); a.add_argument("--last-quarter"); a.add_argument("--device", default="cpu"); a.add_argument("--workers", type=int, default=4)
    a.add_argument("--stride", type=int, default=1, help="only one of so many fits, to time it; nothing is stored")
    o = a.parse_args()
    if o.check:
        sys.exit(check(o.check))
    panel, start = read(o.panel), time.perf_counter()
    if o.last_quarter:
        from City_Margins_Benchmark.runs import until
        panel = until(panel, o.last_quarter)
    got = run(panel, o.first_year, o.workers, o.device, o.stride)
    note = {"panel": Path(o.panel).name, "first year": o.first_year, "last quarter": panel.label(len(panel.quarters) - 1), "workers": o.workers, "device": o.device, "stride": o.stride, "weights": WEIGHTS.name, "forecasts": int(np.isfinite(got).sum()), "wall seconds": round(time.perf_counter() - start, 1)}
    if o.stride == 1:
        o.out.mkdir(parents=True, exist_ok=True); np.savez_compressed(o.out / "tabpfn-ts.npz", names=np.array(["TabPFN-TS"]), changes=got); (o.out / "tabpfn-ts.json").write_text(json.dumps(note, indent=1) + "\n")
    print(json.dumps(note))
