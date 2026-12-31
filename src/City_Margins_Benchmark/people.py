"""E6, people and tables (protocol v07). Source: Departamento Administrativo Nacional de Estadistica: www.dane.gov.co.

nice -n 15 env OMP_NUM_THREADS=1 python -m City_Margins_Benchmark.people STEP ... [--out ~/.cache/so3-sources/people]

Every step stores its result once and refuses to write over one. Steps, in this order:

  table                      persons of the 23 cities from the survey files                    persons.npz
  rates                      weighted rates of 12 groups and the traits of each city           groups.npz
  margins                    behavior and composition of each margin, with intervals           margins.npz
  smooth trees|tabnet|transformer   the table model of each quarter, fitted up to it           smooth-<model>.npz
  forecast reference PANEL   and `forecast groups PANEL`                                       forecast-<version>.npz
  judge groups PANEL         does the piece lower the error in the origins of 2013 to 2019     judge-groups.json
  forecast name PANEL        the control, and `forecast gates PANEL`
  judge gates PANEL
  forecast table-<model> PANEL, for the three models
  judge table PANEL
  compare PANEL              Friedman and Holm over the 7 years of selection                   compare.json
  later PANEL                the chosen version, once, in the origins of 2022 to 2026          later.json
  map                        UMAP projections, if umap-learn is installed                      map.npz

TabNet needs pytorch_tabnet, which is in the environment of the people experiment and not in that of the study."""
import argparse
import dataclasses
import importlib.util
import io
import json
import os
import re
import sys
import time
import unicodedata
import zipfile
from functools import partial
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from so3_baselines.panel import PANDEMIC, WINDOW, read  # noqa: E402

from . import inference as T  # noqa: E402
from . import people_models as M  # noqa: E402

OUT = Path.home() / ".cache" / "so3-sources" / "people"
SOURCES = (Path.home() / ".cache" / "so3-geih", Path.home() / ".cache" / "so3-sources" / "geih")  # 2007 to 2012, and later
TRAITS = ("stratum_1_2", "stratum_3", "stratum_4_6", "head", "child")
SHOWN = ("men", "women", "15-24", "25-54", "55+", "up to upper secondary", "after upper secondary")
TABLES = tuple(f"table-{m}" for m in M.MODELS)
VERSIONS = ("reference", "name", "groups", "gates", *TABLES)
ORDER = ("groups", "gates", "table")
SELECTION, LATER = (2013, 2019), (2022, 2026)  # years of the origins
NO_SEEKERS = {(2020, 3), (2020, 4)}  # DANE published no file of the unemployed for these two months: they are left out


def _probe():
    """The solved reading of the survey of 2007 to 2012: city codes, months and the weights of the 2018 frame."""
    name = "scripts/analysis/so3_survey_2007_2012.py"
    path = next(f for p in Path(__file__).resolve().parents if (f := p / name).is_file())
    spec = importlib.util.spec_from_file_location("so3_survey_2007_2012", path)
    module, argv = importlib.util.module_from_spec(spec), sys.argv
    sys.argv = [str(path), "", ""]  # it reads its two arguments when loaded
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    return module


EARLY = _probe()
CITIES = tuple(sorted(EARLY.CITY.values()))


# ---------------------------------------------------------------- the survey files

def flat(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def month_zip(sources, y, m):
    """The files of one month and the folder that holds them; same resolution as so3_survey_2013_2025.py."""
    name = f"{y}/{m:02d}.zip" if y < 2010 else f"E{y}.zip" if y < 2021 else f"2021-S{1 if m < 7 else 2}.zip" if y == 2021 else f"{y}-{m:02d}.zip"
    folder = next((Path(s) for s in sources if (Path(s) / name).is_file()), None)
    if folder is None:
        raise SystemExit(f"{name} is in none of {[str(s) for s in sources]}")
    z = zipfile.ZipFile(folder / name)
    if 2010 <= y < 2021:
        n = [i for i in z.namelist() if i.endswith(".zip") and EARLY.M[m - 1].lower() in flat(i)]
        assert len(n) == 1, (y, m, n)
        z = zipfile.ZipFile(io.BytesIO(z.read(n[0])))
    if y > 2021 and len(k := [i for i in z.namelist() if re.fullmatch(r"csv.*\.zip", flat(i.split("/")[-1]))]) == 1:
        z = zipfile.ZipFile(io.BytesIO(z.read(k[0])))
    return z, folder


def csv_table(z, y, m, wanted, columns, optional=False):
    """The one table of the month whose file name passes `wanted`, as numbers. Before 2010 only the urban (Cabecera) files are read.
    An `optional` table that the month does not hold comes back empty."""
    month = EARLY.M[m - 1].lower()

    def passes(i):
        base = flat(i.split("/")[-1])
        if not base.endswith(".csv") or (y < 2010 and not base.startswith("cabecera")):
            return False
        if y == 2021 and not re.search(rf"(?:^|[/ _-])({month}|{month[:3]})[ _]", flat(i.split("/", 1)[1])):
            return False
        return wanted(re.sub(r"^cabecera\s*-\s*", "", base))  # the names vary between months

    n = [i for i in z.namelist() if passes(i)]
    if optional and not n:
        return pd.DataFrame(columns=columns, dtype=float)
    assert len(n) == 1, (y, m, n, z.namelist())
    b = z.read(n[0])
    head = b.split(b"\n", 1)[0].decode("latin-1")
    sep = max(";,\t", key=head.count)
    names = [c.replace("ï»¿", "").strip().strip('"').upper() for c in head.strip().split(sep)]
    d = pd.read_csv(io.BytesIO(b), sep=sep, encoding="latin-1", dtype=str, header=0, names=names, usecols=[c for c in columns if c in names], on_bad_lines="skip")
    for c in d:
        # September 2021 writes the number of the household as "1,234,567": a comma is a decimal mark only outside the keys
        d[c] = pd.to_numeric(d[c].str.strip().str.replace(",", "" if c in EARLY.KEY else "."), errors="coerce")
    return d


def read_month(sources, y, m):
    """Persons of 15 or more in the urban part of the 23 cities, one month, with the weight of the survey.

    As in so3_survey_2013_2025.py, the area code also covers rural rows in 2020 and up to June 2021: only CLASE 1 is kept."""
    z, folder = month_zip(sources, y, m)
    key = list(EARLY.KEY)
    weights = ["FEX_C18", "FEX_C"] if y >= 2013 else ["FEX_C_2011", "FEX_C"]
    p = csv_table(z, y, m, lambda b: "caract" in b,  # one month says "Caractericas", another "Capitulos de..."
                  [*key, "AREA", "CLASE", "MES", *weights, "P6040", "P6020", "P3271", "P6210", "P6220", "P3042", "P6050"])
    occupied = csv_table(z, y, m, lambda b: b.startswith("ocupados"), key)
    seeking = csv_table(z, y, m, lambda b: bool(re.match(r"de[a-z]*pados|no ocupado", b)), [*key, "DSI"])
    homes = csv_table(z, y, m, lambda b: "vivienda" in b, ["DIRECTORIO", "SECUENCIA_P", "P4030S1A1"], optional=True)
    home = ["DIRECTORIO", "SECUENCIA_P"]
    young = p.groupby(home).P6040.transform("min") < 15
    p = p.assign(child=young.astype(int)).merge(homes.drop_duplicates(home).reindex(columns=[*home, "P4030S1A1"]).astype(float), on=home, how="left")
    if y < 2010:
        EARLY.D = str(folder)
        EARLY.weights.cache_clear()
        f = EARLY.weights(y)
        p = p.drop(columns=[c for c in weights if c in p]).merge(f[f.MES == m][[*key, "FEX_C"]], on=key, how="left")
    present = [c for c in weights if c in p]
    p["w"] = p[present].bfill(axis=1).iloc[:, 0]
    if "MES" in p:
        assert set(p.MES.dropna().unique()) == {m}, (y, m, p.MES.unique())
    p = p[p.AREA.isin(EARLY.CITY) & (p.CLASE.fillna(1) == 1 if "CLASE" in p else True) & (p.P6040 >= 15)]
    assert p.w.isna().mean() < .001, (y, m, p.w.isna().mean())
    p = p[p.w.notna()]
    if "DSI" in seeking:
        seeking = seeking[seeking.DSI == 1]
    assert not p[key].isna().any(axis=None) and not p.duplicated(key).any(), (y, m, "empty or repeated person keys")
    index = pd.MultiIndex.from_frame(p[key])
    state = np.where(index.isin(pd.MultiIndex.from_frame(occupied[key])), 0, np.where(index.isin(pd.MultiIndex.from_frame(seeking[key])), 1, 2))
    if "P3042" in p:  # from 2022: 13 levels
        level = p.P3042.fillna(0).to_numpy()
        higher = (level >= 8) & (level <= 13)
        edu = np.select([(level >= 5) & (level <= 7), (level == 8) | (level == 9), level == 10, (level >= 11) & (level <= 13)], [1, 2, 3, 4], 0)
    else:  # level attended (P6210) and highest degree (P6220); after upper secondary without a degree counts as upper secondary
        level, degree = p.P6210.to_numpy(), p.P6220.to_numpy()
        higher = level == 6
        edu = np.select([level == 5, higher & (degree == 3), higher & (degree == 4), higher & (degree == 5), higher], [1, 2, 3, 4, 1], 0)
    stratum = p.P4030S1A1.to_numpy()
    age = p.P6040.to_numpy()
    out = {"city": p.AREA.map(EARLY.CITY).map(CITIES.index), "sex": (p.P3271 if "P3271" in p else p.P6020) == 2,
           "age": np.digitize(age, (25, 55)), "edu": edu, "higher": higher, "stratum": np.where(np.isin(stratum, range(1, 7)), stratum, 0),
           "head": p.P6050 == 1, "child": p.child, "state": state}
    return {k: np.asarray(v).astype("int8") for k, v in out.items()} | {"w": p.w.to_numpy("float64")}


# ---------------------------------------------------------------- storing

def refuse(path):
    if Path(path).exists():
        raise SystemExit(f"{path} exists")


def save(path, **arrays):
    refuse(path)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with open(part, "wb") as f:
        np.savez_compressed(f, **arrays)
    part.rename(path)


def save_json(path, value):
    refuse(path)
    Path(path).write_text(json.dumps(value, indent=1) + "\n")


def load(path):
    if not Path(path).is_file():
        raise SystemExit(f"{path} is missing: run its step first")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load_persons(out):
    return {k: v for k, v in load(Path(out) / "persons.npz").items() if k != "cities"}


def quarter_of(label):
    return int(label[:4]) * 4 + int(label[5]) - 1


def build_table(out, first="2007Q1", last="2026Q3", sources=SOURCES, workers=2):
    """All the persons of the quarters asked, in one file of arrays; `t` is year * 4 + quarter - 1."""
    from joblib import Parallel, delayed

    path = Path(out) / "persons.npz"
    refuse(path)
    months = [(t // 4, t % 4 * 3 + i) for t in range(quarter_of(first), quarter_of(last) + 1) for i in (1, 2, 3) if (t // 4, t % 4 * 3 + i) not in NO_SEEKERS]
    got = Parallel(workers)(delayed(read_month)(sources, y, m) for y, m in months)
    for (y, m), d in zip(months, got):
        d["t"] = np.full(len(d["w"]), y * 4 + (m - 1) // 3, "int32")
    save(path, cities=np.array(CITIES), **{k: np.concatenate([d[k] for d in got]) for k in got[0]})


# ---------------------------------------------------------------- groups, behavior and composition

def group_of(d):
    return d["sex"].astype(int) * 6 + d["age"] * 2 + d["higher"]


def group_sums(d, first, quarters, cities):
    """Weighted persons [quarter, city, group, state]; groups are sex by three ages by two levels of education."""
    at = ((d["t"].astype(int) - first) * cities + d["city"]) * 36 + group_of(d) * 3 + d["state"]
    return np.bincount(at, d["w"], quarters * cities * 36).reshape(quarters, cities, 12, 3)


def group_rates(sums):
    """Share of each group and its employment and participation rates, Eq. (18); NaN for a group without persons."""
    n = sums.sum(-1)
    with np.errstate(invalid="ignore"):
        return n / n.sum(-1, keepdims=True), 100 * sums[..., 0] / n, 100 * sums[..., :2].sum(-1) / n


def decompose(a, b):
    """Eq. (19) from the sums [.., group, state] of state a to those of state b: [behavior or composition, .., margin, group].

    A group without persons at one end takes there its rate of the other end, so the parts still add up to each margin."""
    share_a, *rates_a = group_rates(a)
    share_b, *rates_b = group_rates(b)
    city = [np.stack([100 * x[..., 0].sum(-1) / x.sum((-1, -2)), 100 * x[..., :2].sum((-1, -2)) / x.sum((-1, -2))]) for x in (a, b)]
    (e_a, p_a), (e_b, p_b) = city
    kappa = (-50 * (1 / p_a + 1 / p_b), 50 * (e_a + e_b) / (p_a * p_b))
    behavior, composition = [], []
    for q in range(2):
        mean = (city[0][q] + city[1][q]) / 2
        qa = np.where(np.isnan(rates_a[q]), np.where(np.isnan(rates_b[q]), mean[..., None], rates_b[q]), rates_a[q])
        qb = np.where(np.isnan(rates_b[q]), qa, rates_b[q])
        behavior.append(kappa[q][..., None] * (share_a + share_b) / 2 * (qb - qa))
        composition.append(kappa[q][..., None] * ((qa + qb) / 2 - mean[..., None]) * (share_b - share_a))
    return np.stack([np.stack(behavior, -2), np.stack(composition, -2)])


def shown(parts):
    """Parts of the 12 groups summed by sex, by age and by education: [.., group shown]."""
    x = parts.reshape(*parts.shape[:-1], 2, 3, 2)
    return np.concatenate([x.sum((-1, -2)), x.sum((-1, -3)), x.sum((-2, -3))], -1)


def city_intervals(d, first, quarters, h, draws, seed, city):
    """One city: persons are drawn again within each quarter."""
    rng = np.random.default_rng([seed, city])
    observed, drawn = np.zeros((quarters, 12, 3)), np.zeros((draws, quarters, 12, 3))
    code, when = group_of(d) * 3 + d["state"], d["t"].astype(int) - first
    for t in range(quarters):
        m = when == t
        c, w, n = code[m], d["w"][m], int(m.sum())
        observed[t] = np.bincount(c, w, 36).reshape(12, 3)
        for b in range(draws):
            i = rng.integers(n, size=n)
            drawn[b, t] = np.bincount(c[i], w[i], 36).reshape(12, 3)

    def parts(x):
        return np.moveaxis(shown(decompose(x[..., :-h, :, :], x[..., h:, :, :])), 0, -2)  # [.., pair, margin, part, shown]

    point, again = parts(observed), np.moveaxis(shown(decompose(drawn[:, :-h], drawn[:, h:])), 0, -2)
    low, high = np.quantile(again, [.025, .975], 0)
    return point, low, high


def intervals(d, first, h, draws=500, seed=1701, workers=1):
    """Behavior and composition of the change over `h` quarters [pair, city, margin, part, group shown], with 95% intervals; a part
    whose interval holds zero is not named."""
    from joblib import Parallel, delayed

    quarters, cities = int(d["t"].max()) - first + 1, int(d["city"].max()) + 1
    jobs = []
    for c in range(cities):
        m = d["city"] == c
        jobs.append(delayed(city_intervals)({k: d[k][m] for k in ("t", "w", "sex", "age", "higher", "state")}, first, quarters, h, draws, seed, c))
    point, low, high = (np.stack(x, 1) for x in zip(*Parallel(workers)(jobs)))
    return {"point": point, "low": low, "high": high, "named": (low > 0) | (high < 0)}


def rates_step(out):
    """Rates by group with the weights of the survey, and the traits of each city that enter through gates."""
    out = Path(out)
    refuse(out / "groups.npz")
    d, cities = load_persons(out), load(out / "persons.npz")["cities"]
    first = int(d["t"].min())
    quarters, n = int(d["t"].max()) - first + 1, len(cities)
    at = (d["t"].astype(int) - first) * n + d["city"]
    total = np.bincount(at, d["w"], quarters * n)
    known = np.bincount(at, d["w"] * (d["stratum"] > 0), quarters * n)  # the shares of stratum leave out homes without one
    flags = (np.isin(d["stratum"], (1, 2)), d["stratum"] == 3, d["stratum"] >= 4, d["head"] == 1, d["child"] == 1)
    with np.errstate(invalid="ignore"):
        traits = np.stack([np.bincount(at, d["w"] * f, quarters * n) / (known if i < 3 else total) for i, f in enumerate(flags)],
                          -1).reshape(quarters, n, len(TRAITS))
    save(out / "groups.npz", quarters=np.arange(first, first + quarters), cities=cities, sums=group_sums(d, first, quarters, n), traits=traits)


def margins_step(out, draws=500, workers=1):
    out = Path(out)
    refuse(out / "margins.npz")
    d = load_persons(out)
    first = int(d["t"].min())
    got = {"quarters": np.arange(first, int(d["t"].max()) + 1), "shown": np.array(SHOWN), "cities": load(out / "persons.npz")["cities"]}
    for h in (1, 4):
        got |= {f"h{h} {k}": v for k, v in intervals(d, first, h, draws, workers=workers).items()}
    save(out / "margins.npz", **got)


def smooth_step(out, model, workers=2):
    out = Path(out)
    path = out / f"smooth-{model}.npz"
    refuse(path)
    d, cities, start = load_persons(out), load(out / "persons.npz")["cities"], time.perf_counter()
    first = int(d["t"].min())
    quarters = int(d["t"].max()) - first + 1
    got = M.smooth(d, first, quarters, len(cities), model, workers, map_until=min(2012 * 4 + 3, first + quarters - 1))
    save(path, quarters=np.arange(first, first + quarters), cities=cities, seconds=np.array(time.perf_counter() - start), **got)


# ---------------------------------------------------------------- the pieces added to the reference version

def pieces(version, kept):
    """What a version adds to the reference: the kept pieces and its own one. Smoothed rates take the place of the raw ones."""
    if version == "reference":
        return ()
    if version == "groups":
        return ("groups",)
    if version.startswith("table-"):
        return (version, *(k for k in kept if k == "gates"))
    return (*(k for k in kept if k != "gates"), version)


def augment(panel, parts, stores):
    """The panel with the columns of the pieces after its own inputs, and how many are series and context.

    A group series is 8 columns, the origin quarter and the 7 before. The traits of the gates are the mean of the calendar year before
    the origin, as the local structure of the reference; the control has the city itself in their place."""
    T_, C = len(panel.quarters), len(panel.cities)
    names, columns, series, context = [], [], 0, 0

    def aligned(store, values):
        if [c.upper() for c in panel.cities] != [str(c).upper() for c in store["cities"]]:
            raise SystemExit("the cities of the survey table are not those of the panel")
        out = np.full((T_, *values.shape[1:]), np.nan)
        for i, q in enumerate(panel.quarters):
            at = np.flatnonzero(store["quarters"] == q)
            if len(at):
                out[i] = values[at[0]]
        return out

    source = next((p for p in parts if p == "groups" or p.startswith("table-")), None)
    if source:
        store = stores[source]
        _, e, p = group_rates(aligned(store, store["sums"]))
        for g in range(12):
            for label, rate in (("e", e), ("p", p)):
                series += 1
                for lag in range(WINDOW):
                    column = np.full((T_, C), np.nan)
                    column[lag:] = rate[:T_ - lag, :, g]
                    names.append(f"group_{g}_{label}_lag{lag}")
                    columns.append(column)
    if "gates" in parts:
        traits = aligned(stores["groups"], stores["groups"]["traits"])
        year = panel.quarters // 4
        before = np.full((T_, C, len(TRAITS)), np.nan)
        for i, y in enumerate(year):
            if (year == y - 1).sum() == 4:
                before[i] = traits[year == y - 1].mean(0)
        names += [f"trait_{k}" for k in TRAITS]
        columns += [before[:, :, j] for j in range(len(TRAITS))]
        context = len(TRAITS)
    if "name" in parts:
        names += [f"name_{c}" for c in panel.cities]
        columns += [np.tile(np.eye(C)[j], (T_, 1)) for j in range(C)]
        context = C
    if not columns:
        return panel, {"series": 0, "context": 0}
    return (dataclasses.replace(panel, inputs=np.concatenate([panel.inputs, np.stack(columns)]), input_names=(*panel.input_names, *names)),
            {"series": series, "context": context})


def refit(panel, layout, last, origins, rate, member, repetition):
    """One member of the forecaster of the study, fitted up to `last`: change [origin, city, horizon]."""
    from City_Margins import forecaster as F

    build = partial(M.GatedNet, **layout) if member == "attention" and any(layout.values()) else F.Net
    model = F.fit(panel, last, rate, F.seeds(repetition), members=(member,), build=build)[member]
    return model(F.cases(panel, origins)).reshape(len(origins), -1, F.H)


def judged(out, piece):
    path = Path(out) / f"judge-{piece}.json"
    if not path.is_file():
        raise SystemExit(f"judge the piece {piece} first: {path} is missing")
    return json.loads(path.read_text())


def kept_before(out, version):
    """The pieces that stay when a version is built."""
    if version in ("reference", "groups"):
        return []
    return judged(out, "gates" if version.startswith("table-") else "groups")["kept"]


def forecast_step(out, panel, version, last_quarter=None, first_year=2013, repetitions=5, workers=2, members=("trees", "attention")):
    """Changes [member, repetition, rate, origin, city, horizon] of one version, with a refit each year, as the reference of E1."""
    from City_Margins import forecaster as F
    from joblib import Parallel, delayed
    from so3_baselines.panel import refits

    from .runs import until

    out = Path(out)
    file = out / f"forecast-{version}.npz"
    refuse(file)
    parts, start = pieces(version, kept_before(out, version)), time.perf_counter()
    if last_quarter:
        panel = until(panel, last_quarter)
    stores = {}
    if "groups" in parts or "gates" in parts:
        stores["groups"] = load(out / "groups.npz")
    for p in parts:
        if p.startswith("table-"):
            stores[p] = load(out / f"smooth-{p.removeprefix('table-')}.npz")
    panel, layout = augment(panel, parts, stores)
    jobs = [(s, o, r, m, k) for s, o in refits(panel, first_year) for r in (F.U, F.P) for m in members for k in range(repetitions if m == "attention" else 1)]
    jobs.sort(key=lambda j: -j[0])
    got = Parallel(workers)(delayed(refit)(panel, layout, *j) for j in jobs)
    changes = np.full((2, repetitions, 3, len(panel.quarters), len(panel.cities), F.H), np.nan)
    for (_, o, r, m, k), v in zip(jobs, got):
        changes[("trees", "attention").index(m), slice(None) if m == "trees" else k, r, o[0]:o[-1] + 1] = v
    record = {"pieces": list(parts), "first year": first_year, "last quarter": panel.label(len(panel.quarters) - 1), "repetitions": repetitions,
              "workers": workers, "members": list(members), "wall seconds": round(time.perf_counter() - start, 1)}
    save(file, changes=changes)
    save_json(file.with_suffix(".json"), record)
    return record


# ---------------------------------------------------------------- selection, comparison and the later span

def errors(out, panel, version, span, parts=None):
    """Absolute error of unemployment one quarter ahead [origin, city], mean of members and repetitions, in the origins of the years
    `span` whose target is not of the pandemic; with the mask of those origins. `parts`: the pieces the stored forecast must hold."""
    file = Path(out) / f"forecast-{version}.npz"
    changes = load(file)["changes"]
    record = json.loads(file.with_suffix(".json").read_text())
    if parts is not None and tuple(record["pieces"]) != tuple(parts):
        raise SystemExit(f"{file} has the pieces {record['pieces']} and {list(parts)} are expected")
    origin, target = panel.quarters[:-1], panel.quarters[1:]
    mask = (origin // 4 >= span[0]) & (origin // 4 <= span[1]) & ~np.isin(target, PANDEMIC)
    change = changes[:, :, 0].mean(1).mean(0)[:len(origin), :, 0]
    error = np.abs(panel.rates[0, :-1] + change - panel.rates[0, 1:])
    error[~mask] = np.nan
    if not mask.any() or np.isnan(error[mask]).any():
        raise SystemExit(f"{file} lacks forecasts in the origins of {span[0]} to {span[1]}")
    return error, mask


def labels(panel, mask):
    at = np.flatnonzero(mask)
    return [panel.label(at[0]), panel.label(at[-1])]


def judge(out, panel, piece, span=SELECTION):
    """A piece stays if it lowers the mean absolute error of unemployment in the origins of selection. Of the three table models,
    the one with the lowest error there is the candidate."""
    path = Path(out) / f"judge-{piece}.json"
    refuse(path)
    before = judged(out, ORDER[ORDER.index(piece) - 1]) if piece != ORDER[0] else {"kept": [], "chosen": "reference"}
    kept, base = before["kept"], before["chosen"]
    error = {}

    def score(version, expected):
        e, mask = errors(out, panel, version, span, expected)
        error[version] = float(e[mask].mean())
        return mask

    # the base is the chosen version so far, checked when it was judged
    mask = score(base, None)
    candidates = TABLES if piece == "table" else (piece,)
    for version in candidates:
        score(version, pieces(version, kept))
    if piece == "gates":
        score("name", pieces("name", kept))  # the control, described
    winner = min(candidates, key=error.get)
    stays = error[winner] < error[base]
    result = {"piece": piece, "base": base, "winner": winner, "chosen": winner if stays else base,
              "kept": list(pieces(winner, kept)) if stays else kept, "error": error, "origins": labels(panel, mask)}
    save_json(path, result)
    return result


def log_loss(out, panel, span):
    """Mean log loss of each table model on the next quarter, over the origins of the span."""
    rows = {}
    for name in M.MODELS:
        path = Path(out) / f"smooth-{name}.npz"
        if path.is_file():
            d = load(path)
            year = d["quarters"] // 4
            m = (year >= span[0]) & (year <= span[1]) & ~np.isin(d["quarters"] + 1, PANDEMIC) & ~np.isnan(d["log loss"])
            if m.any():
                rows[name] = float(d["log loss"][m].mean())
    return rows


def compare(out, panel, span=SELECTION):
    """Friedman test over the years of selection, and each version against the reference with Holm. A description, without a verdict."""
    from scipy.stats import friedmanchisquare

    path = Path(out) / "compare.json"
    refuse(path)
    judged(out, "table")
    yearly, hours = {}, {}
    for version in VERSIONS:
        if (Path(out) / f"forecast-{version}.npz").is_file():
            e, mask = errors(out, panel, version, span)
            yearly[version] = T.yearly(e, panel.quarters[:-1], mask)
            hours[version] = json.loads((Path(out) / f"forecast-{version}.json").read_text())["wall seconds"] / 3600
    test = friedmanchisquare(*yearly.values())
    others = [v for v in yearly if v != "reference"]
    rows = {v: T.interval(yearly[v] - yearly["reference"]) for v in others}
    for v, adjusted in zip(others, T.holm([rows[v]["p"] for v in others])):
        rows[v]["adjusted p"] = float(adjusted)
    result = {"years": len(yearly["reference"]), "error by year": {v: y.tolist() for v, y in yearly.items()},
              "Friedman": {"statistic": float(test.statistic), "p": float(test.pvalue)}, "differences with the reference": rows,
              "forecast hours": hours, "log loss, persons": log_loss(out, panel, span)}
    save_json(path, result)
    return result


def later(out, panel, span=LATER):
    """The chosen version, once, in the later origins, with the reference and the versions that led to it: a piece is useful only if
    its error is lower there too. No other version is scored."""
    path = Path(out) / "later.json"
    refuse(path)
    judged(out, "table")
    chain = ["reference"]
    for piece in ORDER:
        chosen = judged(out, piece)["chosen"]
        if chosen != chain[-1]:
            chain.append(chosen)
    error = {}
    for version in chain:
        e, mask = errors(out, panel, version, span)
        error[version] = float(e[mask].mean())
    result = {"chosen": chain[-1], "error": error, "useful": {v: error[v] < error[u] for u, v in zip(chain, chain[1:])},
              "origins": labels(panel, mask), "log loss, persons": log_loss(out, panel, span)}
    save_json(path, result)
    return result


def city_map(out, until_quarter=2012 * 4 + 3):
    """UMAP (seed 1701) of the city states, as their group rates, and of the categories of the transformer, on the training span."""
    try:
        import umap
    except ImportError:
        print("map skipped: umap-learn is not installed; nothing was stored")
        return
    out = Path(out)
    refuse(out / "map.npz")
    d, learned = load(out / "groups.npz"), load(out / "smooth-transformer.npz")
    keep = d["quarters"] <= until_quarter
    _, e, p = group_rates(d["sums"][keep])
    x = np.concatenate([e, p], -1).reshape(-1, 24)
    x = np.nan_to_num((x - np.nanmean(x, 0)) / np.nanstd(x, 0))
    got = {"city states": umap.UMAP(random_state=1701).fit_transform(x), "quarters": d["quarters"][keep], "cities": d["cities"]}
    for k, v in learned.items():
        if k.startswith("category ") and len(v) > 4:
            got[k] = umap.UMAP(random_state=1701, n_neighbors=min(15, len(v) - 1)).fit_transform(v)
    save(out / "map.npz", **got)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = a.add_subparsers(dest="step", required=True)

    def step(name, *arguments, **kw):
        p = s.add_parser(name, **kw)
        p.add_argument("--out", type=Path, default=OUT)
        for flags, options in arguments:
            p.add_argument(flags, **options)
        return p

    workers = ("--workers", {"type": int, "default": 2})
    panel = ("panel", {})
    step("table", ("--first", {"default": "2007Q1"}), ("--last", {"default": "2026Q3"}), ("--sources", {"nargs": "+", "default": SOURCES}), workers)
    step("rates")
    step("margins", ("--draws", {"type": int, "default": 500}), workers)
    step("smooth", ("model", {"choices": tuple(M.MODELS)}), workers)
    step("forecast", ("version", {"choices": VERSIONS}), panel, ("--last-quarter", {}), ("--first-year", {"type": int, "default": 2013}),
         ("--repetitions", {"type": int, "default": 5}), workers, ("--members", {"nargs": "+", "default": ("trees", "attention")}))
    step("judge", ("piece", {"choices": ORDER}), panel)
    step("compare", panel)
    step("later", panel)
    step("map")
    o = vars(a.parse_args())
    name = o.pop("step")
    if "panel" in o:
        o["panel"] = read(o["panel"])
    run = {"table": build_table, "rates": rates_step, "margins": margins_step, "smooth": smooth_step, "forecast": forecast_step,
           "judge": judge, "compare": compare, "later": later, "map": city_map}[name]
    start = time.perf_counter()
    result = run(**o)
    if result is not None:
        print(json.dumps(result, indent=1))
    print(f"{name}: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    from City_Margins_Benchmark import people  # so that worker processes receive the functions by name

    people.main()
