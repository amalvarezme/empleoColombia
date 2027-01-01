"""Forecasts and reasons of the reference version and forecasts of the other methods, stored once and read by every score.

python -m City_Margins_Benchmark.runs forecasts|methods|fewer|sources|reasons|nested_reasons|sena|sena_reasons|network_reasons PANEL.csv OUT [--first-year 2013] [--last-quarter 2012Q4] [--repetitions 5] [--workers 12] [--by-city 1] [--device cuda]

`forecasts` (E1, E2): a refit each year. `methods` (E1): the methods of the two earlier studies, with the same refits. `fewer` (E1): the
methods that read outside inputs, without the series added in protocol v04. `sources` (E1): PTAH without some kinds of source. `reasons` (E3): a training for each scored quarter, without the outcomes of its past origins.
`nested_reasons` (E3): the same trainings, with the parts of each group divided among its series and those of the two histories among level,
last year and older changes, the last year placed in its quarters; one quarter ahead, for the scored quarters only
[--origins 2019Q1,2019Q2] [--orders 8] [--reasons FOLDER/reasons.npz to compare the group parts].

Beside the main runs: `sena` (E1) and `sena_reasons` (E3, from 2016) fit PTAH, and `sena` the network of PSANH too, with a panel that has the graduates of SENA;
`network_reasons` (E3) calculates the reasons with the network of PSANH as base method."""
import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np  # noqa: E402
from City_Margins import forecaster as F  # noqa: E402
from City_Margins import nested as D  # noqa: E402
from City_Margins import reasons as R  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from so3_baselines import studies as S  # noqa: E402
from so3_baselines import study_nets as N  # noqa: E402
from so3_baselines.panel import RATES, read, refits, scored  # noqa: E402

MEMBERS = ("trees", "attention")
NETWORKS = (*N.KINDS, "TSMixer")
METHODS = ("persistence", "SARIMA", *S.POOLED, *NETWORKS)
OUTSIDE = tuple(k for k in METHODS if k not in ("persistence", "SARIMA", "local linear"))  # methods that read outside inputs
CITY, NATION = ("permits_", *R.BLOCKS["graduates"]), ("activity_", "policy_", *R.BLOCKS["taxes"])  # starts of the names of the inputs
EARLIER = ("permits_", *(f"graduates_{k}" for k in ("technical", "university", "postgraduate")), "share_", "private_", "distance_")  # city records of version 03: no series of SENA
SOURCES = {"labor histories": (), "labor histories and city records": CITY, "labor histories and national series": (*NATION, "expected_"), "inputs of version 03": (*EARLIER, *NATION)}


def until(panel, label):
    """The panel without the quarters after `label`."""
    n = [panel.label(t) for t in range(len(panel.quarters))].index(label) + 1
    return dataclasses.replace(panel, quarters=panel.quarters[:n], rates=panel.rates[:, :n], flags=panel.flags[:, :n], inputs=panel.inputs[:, :n],
                               labor_force=None if panel.labor_force is None else panel.labor_force[:n])


def one_city(panel, c):
    return dataclasses.replace(panel, cities=panel.cities[c:c + 1], regions=panel.regions[c:c + 1], labor_force=None,
                               **{k: getattr(panel, k)[:, :, c:c + 1] for k in ("rates", "flags", "inputs")})


def card(device, k):
    """The graphics card of job `k`, when there are several."""
    import torch

    return f"cuda:{k % torch.cuda.device_count()}" if device == "cuda" and torch.cuda.device_count() > 1 else device


def refit(panel, last, origins, rate, member, repetition, signs=True):
    start = time.perf_counter()
    model = F.fit(panel, last, rate, F.seeds(repetition), members=(member,), signs=signs)[member]
    out = model(F.cases(panel, origins)).reshape(len(origins), -1, F.H)
    return out, getattr(model, "curves", None), time.perf_counter() - start


def refit_many(panels, last, origins, rate, repetitions, device, signs=True):
    """The network member of each panel, all the repetitions trained together: [panel][repetition] of what `refit` gives."""
    start, seeds = time.perf_counter(), [s for k in range(repetitions) for s in F.seeds(k)]
    models = F.fit_alone(panels, last, rate, seeds, device, signs) if len(panels) > 1 else [F.fit(panels[0], last, rate, seeds, members=("attention",), device=device, signs=signs)["attention"]]
    out = [[(m.only(range(3 * k, 3 * k + 3))(F.cases(p, origins)).reshape(len(origins), -1, F.H), m.curves[3 * k:3 * k + 3]) for k in range(repetitions)] for p, m in zip(panels, models)]
    each = (time.perf_counter() - start) / (len(panels) * repetitions)
    return [[(*v, each) for v in one] for one in out]


def forecasts(panel, first_year, repetitions, workers, by_city=1, rates=range(3), device=None, signs=True):
    """Changes [member, repetition, rate, origin, city, horizon]. The trees have no random part, so all their repetitions are equal.

    `signs=False` leaves the sign of growth free."""
    plan, n = refits(panel, first_year), len(panel.cities)
    alone = [one_city(panel, c) for c in range(n)] if by_city else []
    single = MEMBERS if device is None else ("trees",)
    jobs = [(None, s, o, r, m, k) for s, o in plan for r in rates for m in single for k in range(repetitions if m == "attention" else 1)]
    jobs += [(c, s, o, r, m, k) for c in range(len(alone)) for s, o in plan for r in rates for m in single for k in range(by_city if m == "attention" else 1)]
    jobs.sort(key=lambda j: -j[1])  # the longest trainings first
    joint = [] if device is None else sorted(((c, s, o, r) for c in (False, True)[:1 + bool(alone)] for s, o in plan for r in rates), key=lambda j: -j[1])
    tasks = [delayed(refit_many)(alone if c else [panel], s, o, r, by_city if c else repetitions, card(device, i), signs) for i, (c, s, o, r) in enumerate(joint)]
    got = Parallel(workers)(tasks + [delayed(refit)(panel if j[0] is None else alone[j[0]], *j[1:], signs) for j in jobs])
    done = list(zip(jobs, got[len(joint):]))
    for (c, s, o, r), v in zip(joint, got):
        done += [((i if c else None, s, o, r, "attention", k), x) for i, one in enumerate(v) for k, x in enumerate(one)]
    shape = lambda k: np.full((2, k, 3, len(panel.quarters), n, F.H), np.nan)
    out, single, curves, seconds = shape(repetitions), shape(max(by_city, 1)), {}, {}
    for (c, s, o, r, m, k), (v, curve, sec) in done:
        at = slice(None) if m == "trees" else k
        if c is None:
            out[MEMBERS.index(m), at, r, o[0]:o[-1] + 1] = v
            if curve:
                curves[f"{panel.label(s)} {RATES[r]} {k}"] = np.array(curve)
        else:
            single[MEMBERS.index(m), at, r, o[0]:o[-1] + 1, c] = v[:, 0]
        key = m if c is None else f"{m}, city by city"
        seconds[key] = seconds.get(key, 0) + sec
    return {"changes": out, "by_city": single, "curves": curves}, seconds


def method(panel, name, last, origins, rate, repetition):
    start = time.perf_counter()
    if name in NETWORKS:
        out = N.change(panel, last, origins, rate, name, F.seeds(repetition))
    else:
        out = S.POOLED[name](panel, last, rate)(S.samples(panel, origins, rate)).reshape(len(origins), -1, F.H)
    return out, time.perf_counter() - start


def network_many(panel, name, last, origins, rate, repetitions, device):
    """A network of the other methods with all its repetitions trained together [repetition, origin, city, horizon]."""
    start, seeds = time.perf_counter(), [s for k in range(repetitions) for s in F.seeds(k)]
    out = N.changes(panel, last, origins, rate, name, seeds, device)
    return out.reshape(repetitions, 3, *out.shape[1:]).mean(1), time.perf_counter() - start


def methods(panel, first_year, repetitions, workers, names=METHODS, device=None):
    """Changes [method, repetition, rate, origin, city, horizon]. Only the networks have a random part."""
    plan = refits(panel, first_year)
    out = np.full((len(names), repetitions, 3, len(panel.quarters), len(panel.cities), F.H), np.nan)
    every, start = [o for _, k in plan for o in k], time.perf_counter()
    seconds = {}
    if "SARIMA" in names:
        got = S.sarima(panel, every, workers)
        seconds["SARIMA, wall"] = time.perf_counter() - start
        for r in (F.U, F.P):
            out[names.index("SARIMA"), :, r, every] = got[r][:, None]
    if "persistence" in names:
        out[names.index("persistence")][:, [[F.U], [F.P]], every] = 0.
    every_time = range(repetitions) if device is None else (None,)  # None: all the repetitions together
    jobs = [(m, s, o, r, k) for m in NETWORKS if m in names for s, o in plan for r in (F.U, F.P) for k in every_time]
    jobs += [(m, s, o, r, 0) for m in S.POOLED if m in names for s, o in plan for r in (F.U, F.P)]
    jobs.sort(key=lambda j: -j[1])
    for (m, _, o, r, k), (v, sec) in zip(jobs, Parallel(workers)(
            delayed(method)(panel, *j) if j[4] is not None else delayed(network_many)(panel, *j[:4], repetitions, card(device, i)) for i, j in enumerate(jobs))):
        out[names.index(m), k if m in NETWORKS and k is not None else slice(None), r, o[0]:o[-1] + 1] = v
        seconds[m] = seconds.get(m, 0) + sec
    return {"names": np.array(names), "changes": out}, seconds


def only(panel, starts):
    """The panel with the inputs whose names start like this, and no other."""
    keep = np.array([k.startswith(starts) for k in panel.input_names], bool)
    return dataclasses.replace(panel, inputs=panel.inputs[keep], input_names=tuple(k for k, yes in zip(panel.input_names, keep) if yes))


def fewer(panel, first_year, repetitions, workers, device=None):
    """The methods that read outside inputs, with those of version 03 of the protocol."""
    return methods(only(panel, SOURCES["inputs of version 03"]), first_year, repetitions, workers, OUTSIDE, device)


def sources(panel, first_year, repetitions, workers, device=None):
    """Changes of PTAH fitted with some kinds of source only [kind, member, repetition, rate, origin, city, horizon].

    Employment stays empty: the score takes it from the identity."""
    got, seconds = [], {}
    for name, starts in SOURCES.items():
        one, sec = forecasts(only(panel, starts), first_year, repetitions, workers, 0, (F.U, F.P), device)
        got.append(one["changes"])
        seconds[name] = sum(sec.values())
    return {"names": np.array(list(SOURCES)), "changes": np.stack(got)}, seconds


def trained(panel, origin, repetitions, horizon=1, device=None):
    """What the reasons of one origin read: the members for U and P without the outcomes of the past origins, the cases and their past origins."""
    n = len(panel.cities)
    past, target = R.past_origins(panel, origin), origin + horizon
    last = target - int(panel.quarters[target] % 4) - 1  # last quarter of the year before the target
    starts = [s for k in range(repetitions) for s in F.seeds(k)]
    models = {k: F.fit(panel, last, k, starts, left_out=past, device=device) for k in (F.U, F.P)}
    c = F.cases(panel, [origin])
    back = F.cases(panel, past)[(np.arange(n)[:, None] + n * np.arange(len(past))).ravel()] if past else None
    return models, c, back, past, starts


def reasons_of(panel, origin, repetitions, horizon=1, device=None):
    """Parts of the 23 cities at one origin, with all the networks (index 0) and with those of each repetition."""
    start = time.perf_counter()
    models, c, back, past, starts = trained(panel, origin, repetitions, horizon, device)
    fitted = time.perf_counter()
    change = np.stack([np.stack([models[k][m](c, [horizon - 1])[:, 0] for m in MEMBERS]) for k in (F.U, F.P)])  # rate, member, city
    share = np.stack([models[k]["attention"].weights(c) for k in (F.U, F.P)])
    if not past:
        return {"change": change, "attention": share, "seconds": np.array([fitted - start, 0])}
    owner, all_of = R.owners(panel.input_names), []
    for which in [range(len(starts)), *(range(3 * k, 3 * k + 3) for k in range(repetitions if repetitions > 1 else 0))]:
        some = {k: {"trees": v["trees"], "attention": v["attention"].only(which)} for k, v in models.items()}
        all_of.append(R.explain(some, c, back, owner, horizon))
    out = {"phi": np.stack([a["phi"]["mean"] for a in all_of]), "psi": np.stack([np.stack([a["psi"][m] for m in MEMBERS]) for a in all_of])}
    out |= {k.replace(" ", "_"): np.stack([a[k] for a in all_of]) for k in ("base", "value", "confirmed", "confirmed whole")}
    out["set_values"] = all_of[0]["values"].astype("float32")  # all the networks; for the checks of the explanation
    out["phi_members"] = np.stack([np.stack([a["phi"][m] for m in MEMBERS]) for a in all_of])
    return out | {"change": change, "attention": share, "seconds": np.array([fitted - start, time.perf_counter() - fitted])}


def network_reasons_of(panel, origin, repetitions, horizon=1, device=None):
    """What `reasons_of` gives, with the network of PSANH as base method and the same training quarters, starts, cases and past origins."""
    start, n = time.perf_counter(), len(panel.cities)
    past, target = R.past_origins(panel, origin), origin + horizon
    last = target - int(panel.quarters[target] % 4) - 1
    starts = [s for k in range(repetitions) for s in F.seeds(k)]
    models = {k: N.At(N.Network(panel, last, k, "PSANH network", starts, device, past), panel, origin) for k in (F.U, F.P)}
    c, fitted = F.cases(panel, [origin]), time.perf_counter()
    change = np.stack([models[k](c, [horizon - 1])[:, 0] for k in (F.U, F.P)])  # rate, city
    if not past:
        return {"change": change, "seconds": np.array([fitted - start, 0])}
    back = F.cases(panel, past)[(np.arange(n)[:, None] + n * np.arange(len(past))).ravel()]
    owner = R.owners(panel.input_names)
    all_of = [R.explain_network({k: v.only(which) for k, v in models.items()}, c, back, owner, horizon)
              for which in [range(len(starts)), *(range(3 * k, 3 * k + 3) for k in range(repetitions if repetitions > 1 else 0))]]
    out = {k.replace(" ", "_"): np.stack([a[k] for a in all_of]) for k in ("phi", "psi", "base", "value", "confirmed", "confirmed whole")}
    return out | {"set_values": all_of[0]["values"].astype("float32"), "change": change, "seconds": np.array([fitted - start, time.perf_counter() - fitted])}


TOLERANCE = 1e-3  # points: difference from the stored group parts that is read as the same, for trainings on two machines


def nested_reasons_of(panel, origin, repetitions, horizon=1, device=None, orders=D.ORDERS):
    """Series, pieces and quarters of the 23 cities at one origin, with all the networks, from the trainings of `reasons_of`."""
    start = time.perf_counter()
    models, c, back, _, _ = trained(panel, origin, repetitions, horizon, device)
    fitted = time.perf_counter()
    got = D.explain(models, c, back, R.owners(panel.input_names), horizon, orders=orders)
    out = {k: np.stack([got[k][m] for m in D.FORECASTERS]) for k in ("phi", "pieces", "dated")}
    out |= {k.replace(" ", "_"): np.stack([got[k][m] for m in MEMBERS]) for k in ("psi", "psi quarters")}
    out |= {k.replace(" ", "_"): got[k] for k in ("error", "base", "value", "confirmed", "confirmed whole")}
    out["sets"] = np.array(got["sets"])
    return out | {"seconds": np.array([fitted - start, time.perf_counter() - fitted])}


def against(got, group, file):
    """Difference between the group parts, the sums of the series, and those stored by `reasons` (all the networks)."""
    stored, gaps = np.load(file), {"phi": [], "psi attention": []}
    summed = lambda a: np.stack([a[..., group == j, :].sum(-2) for j in range(R.J)], -2)
    for o in sorted({int(k.split()[0]) for k in got if k.endswith(" phi")}):
        gaps["phi"] += [np.abs(summed(got[f"{o} phi"][0]) - stored[f"{o} phi"][0]).ravel(),
                        np.abs(summed(got[f"{o} phi"][1:]) - stored[f"{o} phi_members"][0]).ravel()]
        gaps["psi attention"] += [np.abs(summed(got[f"{o} psi"][1]) - stored[f"{o} psi"][0, 1]).ravel()]
    out = {"file": str(file), "tolerance, points": TOLERANCE}
    for k, v in gaps.items():
        v = np.concatenate(v)
        out |= {f"{k}, largest": float(v.max()), f"{k}, median": float(np.median(v)), f"{k}, share above the tolerance": float((v > TOLERANCE).mean())}
    return out


def nested_reasons(panel, first_year, repetitions, workers, device=None, origins=None, orders=D.ORDERS):
    """The series, pieces and quarters of the reasons one quarter ahead, at the origins whose quarter ahead is scored in the main test."""
    start = first_year * 4 - 1 - int(panel.quarters[0])
    every = [o for o in range(start, len(panel.quarters) - 1) if scored(panel)[o + 1]]
    if origins:
        wanted = origins.split(",")
        every = [o for o in every if panel.label(o) in wanted]
        if len(every) != len(wanted):
            raise SystemExit(f"origins without a scored quarter ahead: {origins}")
    done = Parallel(workers)(delayed(nested_reasons_of)(panel, o, repetitions, device=card(device, i), orders=orders) for i, o in enumerate(reversed(every)))
    out = {f"{o} {k}": v for o, d in zip(reversed(every), done) for k, v in d.items() if k != "seconds"}
    group = D.groups(R.owners(panel.input_names))
    out |= {"series": np.array(D.names(panel.input_names)), "group": np.array(list(R.BLOCKS))[group], "cities": np.array(panel.cities)}
    return out, dict(zip(("trainings", "parts"), np.sum([d["seconds"] for d in done], 0).tolist()))


def nested_settings(panel, orders):
    group = D.groups(R.owners(panel.input_names))
    size = {name: int((group == j).sum()) for j, name in enumerate(R.BLOCKS)}
    return {"horizon": 1, "forecasters": list(D.FORECASTERS), "members": list(MEMBERS), "networks": "all the repetitions", "pieces": list(D.PIECES),
            "quarters of the last year": D.QUARTERS, "series by group": size, "groups read over sampled orders": [k for k, n in size.items() if n > D.EXACT],
            "exact up to": D.EXACT, "orders": orders, "each order also reversed": True, "seed of the orders": D.SEED, "path steps": R.STEPS,
            "quarters": "path parts completed to the Shapley part in proportion to their size, an approximation; only the two histories have quarters",
            "arrays": {"phi": "[mean, trees, attention; city; series; margin]", "pieces": "[forecaster; city; history; level, last year, older; margin]",
                       "dated": "[forecaster; city; history; quarter, oldest first; margin]", "psi": "[trees, attention; city; series; margin]",
                       "psi_quarters": "[member; city; history; quarter; margin]", "error": "[city; series; margin] standard error of phi of the mean",
                       "confirmed": "[city; series; margin]", "confirmed_whole": "[city; series]", "margins": "employment, participation"}}


def reasons(panel, first_year, repetitions, workers, device=None, of=reasons_of):
    origins = range(first_year * 4 - 1 - int(panel.quarters[0]), len(panel.quarters) - 1)
    done = Parallel(workers)(delayed(of)(panel, o, repetitions, device=card(device, i)) for i, o in enumerate(reversed(origins)))
    out = {f"{o} {k}": v for o, d in zip(reversed(origins), done) for k, v in d.items() if k != "seconds"}
    return out, dict(zip(("trainings", "parts"), np.sum([d["seconds"] for d in done], 0).tolist()))


def network_reasons(panel, first_year, repetitions, workers, device=None):
    return reasons(panel, first_year, repetitions, workers, device, network_reasons_of)


SENA = "graduates_sena"


def with_series(panel):
    if SENA not in panel.input_names:
        raise SystemExit(f"this run needs a panel with the column {SENA}")
    return panel.inputs[panel.input_names.index(SENA)]


def sena(panel, first_year, repetitions, workers, device=None):
    """PTAH and the network of PSANH fitted once more with the graduates of SENA. The mean of that network and SARIMA is left to the score,
    because SARIMA reads no outside input. Employment stays empty: the score takes it from the identity."""
    with_series(panel)
    one, a = forecasts(panel, first_year, repetitions, workers, 0, (F.U, F.P), device)
    two, b = methods(panel, first_year, repetitions, workers, ("PSANH network",), device)
    return {"changes": one["changes"], "network": two["changes"][0]}, a | b


def sena_reasons(panel, first_year, repetitions, workers, device=None):
    """The reasons of PTAH with that series, from 2016 on. Each quarter says how many of its past origins have the series in every city:
    the first quarter of 2016 has two, because its third one is the last quarter of 2012, so it does not enter the comparison."""
    known = ~np.isnan(with_series(panel)).any(1)
    out, seconds = reasons(panel, max(first_year, 2016), repetitions, workers, device)
    origins = {int(k.split()[0]) for k in out}
    return out | {f"{o} past origins with the series": np.array(known[R.past_origins(panel, o)].sum()) for o in origins}, seconds


RUNS = {"methods": methods, "fewer": fewer, "sources": sources, "reasons": reasons, "nested_reasons": nested_reasons, "sena": sena, "sena_reasons": sena_reasons, "network_reasons": network_reasons}


def store(what, panel, out, first_year=2013, last_quarter=None, repetitions=5, workers=12, by_city=1, device=None, origins=None, orders=D.ORDERS, reference=None):
    """One run and its record in the folder `out`. Refuses to write over a stored one."""
    file, source = Path(out) / f"{what}.npz", panel
    if file.exists():
        raise SystemExit(f"{file} exists")
    panel, start = read(panel), time.perf_counter()
    if last_quarter:
        panel = until(panel, last_quarter)
    if what == "forecasts":
        got, seconds = forecasts(panel, first_year, repetitions, workers, by_city, device=device)
        got = {k: v for k, v in got.items() if k != "curves"} | {f"curve {k}": v for k, v in got["curves"].items()}
    elif what == "nested_reasons":
        got, seconds = nested_reasons(panel, first_year, repetitions, workers, device, origins, orders)
    else:
        got, seconds = RUNS[what](panel, first_year, repetitions, workers, device=device)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, **got)
    record = {"panel": Path(source).name, "first year": first_year, "last quarter": panel.label(len(panel.quarters) - 1), "repetitions": repetitions, "workers": workers,
              "networks": f"together on {device}" if device else "one by one",
              "wall seconds": round(time.perf_counter() - start, 1), "core seconds": {k: round(v, 1) for k, v in seconds.items()}}
    if what == "nested_reasons":
        record["settings"] = nested_settings(panel, orders)
        if reference:
            record["difference from the stored reasons"] = against(got, D.groups(R.owners(panel.input_names)), reference)
    file.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("forecasts", *RUNS))
    a.add_argument("panel")
    a.add_argument("out", type=Path, help="folder")
    a.add_argument("--first-year", type=int, default=2013)
    a.add_argument("--last-quarter", help="quarters after this one are dropped before anything is calculated")
    a.add_argument("--repetitions", type=int, default=5)
    a.add_argument("--workers", type=int, default=12, help="processes; more than 12 gave nothing on a processor of 12 cores")
    a.add_argument("--device", help="cpu or cuda: trains together the networks of each fit; without it, one by one")
    a.add_argument("--origins", help="nested_reasons: only these quarters, as 2019Q1,2019Q2")
    a.add_argument("--orders", type=int, default=D.ORDERS, help="nested_reasons: orders of the series of a large group, each one also reversed")
    a.add_argument("--reasons", dest="reference", help="nested_reasons: the stored reasons.npz to compare the group parts with")
    a.add_argument("--by-city", type=int, default=1, help="repetitions of the forecaster fitted city by city; 0 leaves it out")
    o = a.parse_args()
    print(json.dumps(store(**vars(o))))


if __name__ == "__main__":
    main()
