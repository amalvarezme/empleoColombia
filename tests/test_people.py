"""E6, people and tables: one test for each rule of the protocol that the code applies. Every survey table here is synthetic."""
import io
import json
import zipfile

import numpy as np
import pytest
from City_Margins import forecaster as F
from City_Margins.margins import margins
from City_Margins_Benchmark import people as P
from City_Margins_Benchmark import people_models as M

Q = 2007 * 4  # first quarter


def synthetic(quarters=10, cities=("Alfa", "Beta"), n=300, seed=1701):
    """Persons of a made-up survey: the state depends on sex and education, so a table model has something to learn."""
    r, size = np.random.default_rng(seed), quarters * len(cities) * n
    d = {"t": np.repeat(np.arange(Q, Q + quarters), len(cities) * n), "city": np.tile(np.repeat(np.arange(len(cities)), n), quarters)}
    for name, high in (("sex", 2), ("age", 3), ("edu", 5), ("stratum", 7), ("head", 2), ("child", 2)):
        d[name] = r.integers(high, size=size)
    d["higher"] = (d["edu"] >= 2).astype(int)
    u = r.random(size)
    d["state"] = np.where(u < .5 + .2 * d["higher"] - .1 * d["sex"], 0, np.where(u < .85, 1, 2))
    d["w"] = r.uniform(50, 150, size)
    return d


def later(d, t):
    """The same survey with every quarter after `t` turned upside down."""
    out = {k: v.copy() for k, v in d.items()}
    m = out["t"] > t
    out["state"][m] = (out["state"][m] + 1) % 3
    out["w"][m] = out["w"][m][::-1] * 3
    out["stratum"][m] = 6
    return out


# ---------------------------------------------------------------- the reader

def table(columns, rows):
    return "\n".join([";".join(columns), *(";".join(map(str, r)) for r in rows)]).encode("latin-1")


KEY = ["DIRECTORIO", "SECUENCIA_P", "ORDEN"]
# directory, order, area, class, age, sex, P6210, P6220, P6050, weight, stratum
PEOPLE = [(1, 1, "05", 1, 40, 1, 6, 4, 1, "100,5", 2), (1, 2, "05", 1, 10, 2, 3, 1, 3, "100,5", 2),
          (2, 1, "05", 1, 22, 2, 5, 2, 1, "200", 5), (2, 2, "05", 1, 70, 1, 3, 1, 2, "200", 5),
          (3, 1, "05", 2, 30, 1, 5, 2, 1, "999", 1), (4, 1, "99", 1, 30, 1, 5, 2, 1, "999", 1)]


def classic(month, weight="FEX_C"):
    """The three files of one month with the questions used until 2021: the first is occupied, the third unemployed."""
    head = [*KEY, "HOGAR", "AREA", "CLASE", "MES", weight]
    base = lambda p: [p[0], 1, p[1], 1, p[2], p[3], month, p[9]]
    return {"Características generales (personas).CSV": table([*head, "P6040", "P6020", "P6210", "P6220", "P6050"],
                                                             [[*base(p), p[4], p[5], p[6], p[7], p[8]] for p in PEOPLE]),
            "Ocupados.CSV": table(head, [base(PEOPLE[0])]),
            "Desocupados.CSV": table([*head, "DSI"], [[*base(PEOPLE[2]), 1]]),
            "Vivienda y Hogares.CSV": table(["DIRECTORIO", "SECUENCIA_P", "HOGAR", "AREA", "CLASE", "MES", weight, "P4030S1A1"],
                                            [[p[0], 1, 1, p[2], p[3], month, p[9], p[10]] for p in PEOPLE if p[1] == 1])}


def zipped(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, b in files.items():
            z.writestr(name, b)
    return out.getvalue()


def expect(d):
    assert d["city"].tolist() == [P.CITIES.index("MEDELLIN")] * 3  # no child, no rural row, no other area
    assert d["state"].tolist() == [0, 1, 2]
    assert d["w"].tolist() == [100.5, 200, 200]  # weights of the survey
    assert d["sex"].tolist() == [0, 1, 0] and d["age"].tolist() == [1, 0, 2]
    assert d["edu"].tolist() == [3, 1, 0] and d["higher"].tolist() == [1, 0, 0]
    assert d["stratum"].tolist() == [2, 5, 5]
    assert d["head"].tolist() == [1, 1, 0] and d["child"].tolist() == [1, 0, 0]


def test_reader_of_spliced_files(tmp_path):
    names = ("Enero", "Febrero")
    def month(i):
        files = classic(i)
        files["Deocupados.CSV"] = files.pop("Desocupados.CSV")  # as in March 2010
        return files

    (tmp_path / "E2012.zip").write_bytes(zipped({f"{m}.csv.zip": zipped({f"CSV/{k}": v for k, v in month(i + 1).items()}) for i, m in enumerate(names)}))
    expect(P.read_month([tmp_path / "empty", tmp_path], 2012, 2))


def test_reader_of_original_files_takes_the_weights_of_the_2018_frame(tmp_path):
    (tmp_path / "2007").mkdir()
    files = classic(1, "FEX_C_2011")
    files = {f"Enero.csv/Cabecera - {k.replace('.CSV', '.csv')}": v for k, v in files.items()}
    files["Enero.csv/Resto - Ocupados.csv"] = table(KEY, [])
    # spellings found in real months
    files["Enero.csv/Cabecera- Ocupados.csv"] = files.pop("Enero.csv/Cabecera - Ocupados.csv")
    files["Enero.csv/Cabecera - Caractericas generales.csv"] = files.pop("Enero.csv/Cabecera - Características generales (personas).csv")
    (tmp_path / "2007" / "01.zip").write_bytes(zipped(files))
    weights = {(p[0], p[1]): 2 * float(p[9].replace(",", ".")) for p in PEOPLE}
    (tmp_path / "2007" / "fex2018.zip").write_bytes(zipped({"fex.csv": table([*KEY, "FEX_C", "MES"], [[d, 1, o, w, 1] for (d, o), w in weights.items()])}))
    d = P.read_month([tmp_path], 2007, 1)
    assert d["w"].tolist() == [201, 400, 400]
    assert d["state"].tolist() == [0, 1, 2]


def test_reader_of_files_from_2022(tmp_path):
    head = [*KEY, "HOGAR", "AREA", "CLASE", "MES", "FEX_C18"]
    base = lambda p: [p[0], 1, p[1], 1, p[2], p[3], 3, p[9]]
    level = {6: 10, 5: 5, 3: 3}
    files = {"CSV/Características generales, seguridad social en salud y educación.csv":
             table([*head, "P6040", "P3271", "P3042", "P6050"], [[*base(p), p[4], p[5], level[p[6]], p[8]] for p in PEOPLE]),
             "CSV/Ocupados.csv": table(head, [base(PEOPLE[0])]),
             "CSV/No ocupados.csv": table([*head, "DSI"], [[*base(PEOPLE[2]), 1], [*base(PEOPLE[3]), ""]]),
             "CSV/Datos del hogar y la vivienda.CSV": table([*head[:2], *head[3:], "P4030S1A1"], [[p[0], 1, 1, p[2], p[3], 3, p[9], p[10]] for p in PEOPLE if p[1] == 1]),
             "DTA/Ocupados.dta": b"x"}
    (tmp_path / "2022-03.zip").write_bytes(zipped(files))
    expect(P.read_month([tmp_path], 2022, 3))


def test_household_numbers_with_thousands_commas_join_the_same_persons(tmp_path):
    """September 2021 writes the household as "1,234,567". Read as decimals, every key was empty and all the persons counted as employed."""
    whole = lambda d: f"{1234000 + int(d):,}"
    head = [*KEY, "HOGAR", "AREA", "CLASE", "MES", "FEX_C18"]
    base = lambda p: [whole(p[0]), 1, p[1], 1, p[2], p[3], 9, p[9]]
    quoted = lambda names, rows: "\n".join([",".join(names), *(",".join(f'"{v}"' for v in r) for r in rows)]).encode("latin-1")
    folder = "GEIH(II. semestre)/GEIH_Septiembre_Marco_2018/CSV/"
    files = {folder + "Características generales, seguridad social en salud y educación.csv":
             quoted([*head, "P6040", "P3271", "P6210", "P6220", "P6050"], [[*base(p), p[4], p[5], p[6], p[7], p[8]] for p in PEOPLE]),
             folder + "Ocupados.csv": quoted(head, [base(PEOPLE[0])]),
             folder + "No ocupados.csv": quoted([*head, "DSI"], [[*base(PEOPLE[2]), 1], [*base(PEOPLE[3]), ""]]),
             folder + "Datos del hogar y la vivienda.CSV": quoted([*head[:2], *head[3:], "P4030S1A1"],
                                                                 [[whole(p[0]), 1, 1, p[2], p[3], 9, p[9], p[10]] for p in PEOPLE if p[1] == 1])}
    (tmp_path / "2021-S2.zip").write_bytes(zipped(files))
    expect(P.read_month([tmp_path], 2021, 9))


def test_a_month_with_empty_or_repeated_person_keys_is_refused(tmp_path):
    head = [*KEY, "HOGAR", "AREA", "CLASE", "MES", "FEX_C18"]
    rows = [["x", 1, 1, 1, PEOPLE[0][2], PEOPLE[0][3], 3, 100]] * 2
    files = {"CSV/Características generales.csv": table([*head, "P6040", "P3271", "P3042", "P6050"], [[*r, 30, 1, 5, 1] for r in rows]),
             "CSV/Ocupados.csv": table(head, rows), "CSV/No ocupados.csv": table([*head, "DSI"], [[*r, 1] for r in rows]),
             "CSV/Datos del hogar y la vivienda.CSV": table([*head[:2], *head[3:], "P4030S1A1"], [[1, 1, 1, 5, 1, 3, 100, 2]])}
    (tmp_path / "2022-03.zip").write_bytes(zipped(files))
    with pytest.raises(AssertionError, match="person"):
        P.read_month([tmp_path], 2022, 3)


def test_the_table_is_stored_once_and_holds_whole_quarters(tmp_path, monkeypatch):
    asked = []

    def month(sources, y, m):
        asked.append((y, m))
        return {k: v[:3] for k, v in synthetic(1, n=3).items() if k != "t"}

    monkeypatch.setattr(P, "read_month", month)
    P.build_table(tmp_path, "2007Q1", "2007Q2", [tmp_path], workers=1)
    assert asked == [(2007, m) for m in range(1, 7)]
    d = P.load_persons(tmp_path)
    assert np.unique(d["t"]).tolist() == [Q, Q + 1] and len(d["t"]) == 18
    with pytest.raises(SystemExit, match="exists"):
        P.build_table(tmp_path, "2007Q1", "2007Q2", [tmp_path], workers=1)


# ---------------------------------------------------------------- rates by group and behavior against composition

def test_the_rates_of_the_groups_add_up_to_the_rate_of_the_city_with_the_weights_of_the_survey():
    d = synthetic(3)
    share, e, p = P.group_rates(P.group_sums(d, Q, 3, 2))  # Eq. 18
    for t in range(3):
        for c in range(2):
            m = (d["t"] == Q + t) & (d["city"] == c)
            w, s = d["w"][m], d["state"][m]
            assert share[t, c].sum() == pytest.approx(1)
            assert (share[t, c] * e[t, c]).sum() == pytest.approx(100 * w[s == 0].sum() / w.sum())
            assert (share[t, c] * p[t, c]).sum() == pytest.approx(100 * w[s < 2].sum() / w.sum())
    flat = dict(d, w=np.ones_like(d["w"]))
    assert not np.allclose(P.group_sums(flat, Q, 3, 2) / P.group_sums(flat, Q, 3, 2).sum(), P.group_sums(d, Q, 3, 2) / P.group_sums(d, Q, 3, 2).sum())


def test_behavior_and_composition_add_up_to_each_margin_also_with_an_empty_group(rng):
    a, b = rng.uniform(1, 100, (2, 4, 12, 3))
    a[0, 3], b[1, 5] = 0, 0  # a group without persons at one end
    parts = P.decompose(a, b)  # Eq. 19: [behavior or composition, case, margin, group]
    ea, pa = 100 * a[..., 0].sum(-1) / a.sum((-1, -2)), 100 * a[..., :2].sum((-1, -2)) / a.sum((-1, -2))
    eb, pb = 100 * b[..., 0].sum(-1) / b.sum((-1, -2)), 100 * b[..., :2].sum((-1, -2)) / b.sum((-1, -2))
    np.testing.assert_allclose(parts.sum((0, -1)), np.stack(margins(ea, pa, eb, pb), -1), atol=1e-9)


def test_intervals_resample_persons_of_each_quarter_and_zero_is_not_named():
    d = synthetic(2, cities=("Alfa",), n=400)
    one = P.intervals(d, Q, 1, draws=500, seed=1701)
    again = P.intervals(d, Q, 1, draws=500, seed=1701)
    for k in ("point", "low", "high"):
        np.testing.assert_array_equal(one[k], again[k])
    assert one["point"].shape == (1, 1, 2, 2, len(P.SHOWN))  # pair of quarters, city, margin, behavior or composition, group shown
    assert (one["low"] <= one["high"]).all()
    assert (one["named"] == ((one["low"] > 0) | (one["high"] < 0))).all()
    by_sex = one["point"][0, 0, :, :, :2].sum((-1, -2))
    np.testing.assert_allclose(by_sex, one["point"][0, 0, :, :, 2:5].sum((-1, -2)), atol=1e-9)  # the same total by age
    assert P.SHOWN == ("men", "women", "15-24", "25-54", "55+", "up to upper secondary", "after upper secondary")


# ---------------------------------------------------------------- table models

SEEN = {}


class Spy:
    def __init__(self, x, counts):
        SEEN.setdefault("quarters", []).append(int(x[:, M.FEATURES.index("time")].max()))

    def __call__(self, x):
        return np.full((len(x), 3), 1 / 3)


def test_a_table_model_of_a_quarter_sees_no_later_person(monkeypatch):
    SEEN.clear()
    monkeypatch.setitem(M.MODELS, "spy", Spy)
    M.smooth(synthetic(4, n=40), Q, 4, 2, "spy", workers=1)
    assert SEEN["quarters"] == [0, 1, 2, 3]


def test_no_later_person_changes_the_smoothed_rates_or_the_loss():
    d = synthetic(5, n=150)
    a, b = M.smooth(d, Q, 5, 2, "trees", workers=1), M.smooth(later(d, Q + 2), Q, 5, 2, "trees", workers=1)
    np.testing.assert_array_equal(a["sums"][:3], b["sums"][:3])
    np.testing.assert_array_equal(a["log loss"][:2], b["log loss"][:2])  # the loss of quarter t reads quarter t + 1
    assert a["log loss"][2] != b["log loss"][2] and np.isnan(a["log loss"][-1])
    assert a["confusion"].shape == (5, 3, 3)
    assert a["confusion"][0].sum() == pytest.approx(d["w"][d["t"] == Q + 1].sum())  # persons of the next quarter, weighted
    share, e, p = P.group_rates(a["sums"])
    np.testing.assert_allclose(share, P.group_rates(P.group_sums(d, Q, 5, 2))[0])  # smoothing keeps the weights of the groups
    assert not np.allclose(e, P.group_rates(P.group_sums(d, Q, 5, 2))[1])


def weighted_cells():
    """Every cell lists the three states; only the weight says that men are employed and women are looking for work."""
    r = np.random.default_rng(7)
    x = np.stack([r.integers(n, size=600) for n in M.SIZES] + [r.integers(20, size=600)], 1).astype(float)
    counts = np.ones((600, 3))
    counts[np.arange(600), x[:, M.FEATURES.index("sex")].astype(int)] = 500
    both = x[:2].copy()
    both[:, M.FEATURES.index("sex")] = 0, 1
    both[1] = np.where(np.arange(len(M.FEATURES)) == M.FEATURES.index("sex"), 1, both[0])
    return x, counts, both


@pytest.mark.parametrize("name", ["trees", "transformer", "tabnet"])
def test_each_table_model_learns_from_the_weights_of_the_survey(name, monkeypatch):
    if name == "tabnet":
        pytest.importorskip("pytorch_tabnet")
    monkeypatch.setattr(M, "STEPS", 150)
    x, counts, both = weighted_cells()
    p = M.MODELS[name](x, counts)(both)
    assert p.shape == (2, 3)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
    assert p[0].argmax() == 0 and p[1].argmax() == 1


# ---------------------------------------------------------------- the pieces added to the reference version

def stores(panel, seed=3):
    r = np.random.default_rng(seed)
    T, C = len(panel.quarters), len(panel.cities)
    one = {"quarters": panel.quarters, "cities": np.array([c.upper() for c in panel.cities]), "sums": r.uniform(1, 9, (T, C, 12, 3))}
    one["traits"] = r.random((T, C, len(P.TRAITS)))
    return {"groups": one, "table-trees": dict(one, sums=r.uniform(1, 9, (T, C, 12, 3)))}


def test_group_series_and_traits_hold_nothing_after_the_origin(signal):
    s = stores(signal)
    panel, layout = P.augment(signal, ("groups", "gates"), s)
    assert layout == {"series": 24, "context": len(P.TRAITS)}
    n = len(signal.input_names)
    assert panel.input_names[:n] == signal.input_names and len(panel.input_names) == n + 24 * 8 + len(P.TRAITS)
    share, e, p = P.group_rates(s["groups"]["sums"])
    at = panel.input_names.index("group_0_e_lag0")
    np.testing.assert_allclose(panel.inputs[at, 20], e[20, :, 0])
    np.testing.assert_allclose(panel.inputs[at + 3, 20], e[17, :, 0])
    assert np.isnan(panel.inputs[at + 3, 2]).all()  # before the first quarter
    year = signal.quarters[20] // 4
    before = s["groups"]["traits"][signal.quarters // 4 == year - 1].mean(0)
    np.testing.assert_allclose(panel.inputs[-len(P.TRAITS):, 20].T, before)  # traits of the year before
    assert np.isnan(panel.inputs[-1, 0]).all()
    changed = dict(s["groups"], sums=s["groups"]["sums"].copy(), traits=s["groups"]["traits"].copy())
    changed["sums"][21:] *= np.random.default_rng(9).uniform(.5, 2, changed["sums"][21:].shape)
    changed["traits"][21:] = 0
    again = P.augment(signal, ("groups", "gates"), {"groups": changed})[0]
    np.testing.assert_array_equal(panel.inputs[:, :21], again.inputs[:, :21])


def test_the_control_has_the_name_of_the_city_as_its_only_context(signal):
    panel, layout = P.augment(signal, ("name",), stores(signal))
    assert layout == {"series": 0, "context": len(signal.cities)}
    np.testing.assert_array_equal(panel.inputs[-len(signal.cities):, 7], np.eye(len(signal.cities)))
    assert not any(k.startswith("trait_") for k in panel.input_names)


def test_the_smoothed_rates_replace_the_raw_ones(signal):
    s = stores(signal)
    panel, layout = P.augment(signal, ("table-trees",), s)
    assert layout["series"] == 24
    np.testing.assert_allclose(panel.inputs[panel.input_names.index("group_0_e_lag0"), 30], P.group_rates(s["table-trees"]["sums"])[1][30, :, 0])


def test_pieces_are_added_in_turn():
    assert P.pieces("reference", []) == ()
    assert P.pieces("groups", []) == ("groups",)
    assert P.pieces("name", ["groups"]) == ("groups", "name")
    assert P.pieces("gates", ["groups"]) == ("groups", "gates")
    assert P.pieces("gates", []) == ("gates",)
    assert P.pieces("table-tabnet", ["groups", "gates"]) == ("table-tabnet", "gates")
    assert P.pieces("table-trees", []) == ("table-trees",)


def test_the_network_reads_series_as_tokens_and_the_context_only_through_gates():
    import torch

    net = M.GatedNet(F.U, 3 + 2 * 8 + 4, 2, 2, 2, series=2, context=4)
    assert net.name.shape[0] == 2 + 3 + 2
    z, level = torch.zeros(5, 8, 3), torch.zeros(5, 3)
    x = torch.rand(5, 3 + 16 + 4)
    zeros = torch.zeros(5, dtype=torch.long)
    seen = net.value(torch.stack([x, torch.ones_like(x)], -1))
    assert seen.shape == (5, 5, F.WIDTH)
    other = x.clone()
    other[:, -4:] = 1 - other[:, -4:]
    np.testing.assert_allclose(seen.detach(), net.value(torch.stack([other, torch.ones_like(x)], -1)).detach())  # gates start open
    with torch.no_grad():
        net.value.gate[-1].weight.fill_(.1)
    assert not torch.allclose(seen, net.value(torch.stack([other, torch.ones_like(x)], -1)))
    assert net(z, level, x, zeros, zeros, zeros, torch.zeros(5, 2)).shape == (5, F.H)


@pytest.mark.parametrize("parts", [("groups", "gates"), ("name",)])
def test_no_quarter_after_the_origin_enters_a_forecast_with_the_pieces(signal, monkeypatch, parts):
    import dataclasses

    monkeypatch.setattr(F, "EPOCHS", 3)
    s, last = stores(signal), 30
    rates = signal.rates.copy()
    rates[:, last + 1:] *= 1.3
    spoiled = dataclasses.replace(signal, rates=rates, inputs=np.where(np.arange(len(signal.quarters))[:, None] > last, signal.inputs * 2, signal.inputs))
    late = dict(s["groups"], sums=s["groups"]["sums"].copy(), traits=s["groups"]["traits"].copy())
    late["sums"][last + 1:] *= 5
    late["traits"][last + 1:] = 0
    out = []
    for panel, group in ((signal, s["groups"]), (spoiled, late)):
        aug, layout = P.augment(panel, parts, {"groups": group})
        out += [P.refit(aug, layout, last, [last], F.U, m, 0) for m in ("trees", "attention")]
    np.testing.assert_array_equal(out[0], out[2])
    np.testing.assert_array_equal(out[1], out[3])


def test_the_reference_version_is_the_forecaster_of_the_study(signal):
    aug, layout = P.augment(signal, (), {})
    assert aug.input_names == signal.input_names and layout == {"series": 0, "context": 0}
    want = F.fit(signal, 30, F.U, F.seeds(0), members=("trees",))["trees"](F.cases(signal, [30]))
    np.testing.assert_array_equal(P.refit(aug, layout, 30, [30], F.U, "trees", 0), want.reshape(1, -1, F.H))


# ---------------------------------------------------------------- steps: selection, comparison and the later span

def small_panel():
    from so3_baselines.panel import Panel

    T, C, r = 79, 3, np.random.default_rng(5)
    u, p = r.uniform(8, 20, (T, C)), r.uniform(55, 70, (T, C))
    return Panel(("Alfa", "Beta", "Gamma"), np.arange(Q, Q + T), np.stack([u, p * (1 - u / 100), p]), np.zeros((2, T, C)), np.zeros((0, T, C)), ())


def fake(out, panel, version, error, parts=None, later_error=None):
    """A stored forecast of unemployment that misses by `error` points in every case, and by `later_error` from 2020 on."""
    T, C = len(panel.quarters), len(panel.cities)
    changes = np.full((2, 1, 3, T, C, 4), np.nan)
    miss = np.where(panel.quarters[:-1] >= 2020 * 4, error if later_error is None else later_error, error)
    changes[:, :, 0, :-1, :, 0] = (np.diff(panel.rates[0], axis=0) + miss[:, None])[None, None]
    np.savez(out / f"forecast-{version}.npz", changes=changes)
    (out / f"forecast-{version}.json").write_text(json.dumps({"pieces": list(P.pieces(version, parts or [])), "wall seconds": 3600}))


def test_a_piece_stays_only_if_it_lowers_the_error_in_the_origins_of_2013_to_2019(tmp_path):
    panel = small_panel()
    fake(tmp_path, panel, "reference", 1.)
    fake(tmp_path, panel, "groups", .8, later_error=9)
    out = P.judge(tmp_path, panel, "groups")
    assert out["kept"] == ["groups"] and out["error"] == {"reference": pytest.approx(1), "groups": pytest.approx(.8)}
    assert out["origins"] == ["2013Q1", "2019Q3"]  # the target of the last one, 2019Q4, is before the pandemic
    with pytest.raises(SystemExit, match="exists"):
        P.judge(tmp_path, panel, "groups")


def test_judging_needs_the_piece_before_and_a_forecast_with_the_right_pieces(tmp_path):
    panel = small_panel()
    fake(tmp_path, panel, "reference", 1.)
    fake(tmp_path, panel, "gates", .5, parts=["groups"])
    with pytest.raises(SystemExit, match="groups"):
        P.judge(tmp_path, panel, "gates")
    fake(tmp_path, panel, "groups", 2.)
    assert P.judge(tmp_path, panel, "groups")["kept"] == []
    with pytest.raises(SystemExit, match="pieces"):
        P.judge(tmp_path, panel, "gates")


def judged(tmp_path, later_error=.6):
    panel = small_panel()
    fake(tmp_path, panel, "reference", 1., later_error=1.)
    fake(tmp_path, panel, "groups", .9, later_error=later_error)
    P.judge(tmp_path, panel, "groups")
    fake(tmp_path, panel, "name", .99, ["groups"])
    fake(tmp_path, panel, "gates", .95, ["groups"])
    assert P.judge(tmp_path, panel, "gates")["kept"] == ["groups"]
    for model, error in (("trees", .85), ("tabnet", .7), ("transformer", .95)):
        fake(tmp_path, panel, f"table-{model}", error, ["groups"], later_error=1.2)
    return panel, P.judge(tmp_path, panel, "table")


def test_the_three_table_models_compete_and_the_best_one_replaces_the_group_rates(tmp_path):
    _, out = judged(tmp_path)
    assert out["winner"] == "table-tabnet" and out["kept"] == ["table-tabnet"]


def test_comparison_uses_the_years_of_selection_with_holm(tmp_path):
    panel, _ = judged(tmp_path)
    out = P.compare(tmp_path, panel)
    assert out["years"] == 7 and out["Friedman"]["p"] < .05
    rows = out["differences with the reference"]
    assert rows["groups"]["p"] == pytest.approx(2 / 128) and rows["groups"]["adjusted p"] == pytest.approx(len(rows) * 2 / 128)


@pytest.mark.parametrize("error, useful", [(.6, True), (1.5, False)])
def test_the_later_span_is_scored_once_for_the_chosen_version(tmp_path, error, useful):
    panel = small_panel()
    fake(tmp_path, panel, "reference", 1.)
    fake(tmp_path, panel, "groups", .9, later_error=error)
    with pytest.raises(SystemExit, match="table"):
        P.later(tmp_path, panel)
    P.judge(tmp_path, panel, "groups")
    fake(tmp_path, panel, "name", .99, ["groups"])
    fake(tmp_path, panel, "gates", .95, ["groups"])
    P.judge(tmp_path, panel, "gates")
    for model in ("trees", "tabnet", "transformer"):
        fake(tmp_path, panel, f"table-{model}", 2., ["groups"])
    P.judge(tmp_path, panel, "table")
    out = P.later(tmp_path, panel)
    assert out["chosen"] == "groups" and set(out["error"]) == {"reference", "groups"}  # no other version is scored there
    assert out["origins"] == ["2022Q1", "2026Q2"] and out["useful"] == {"groups": useful}
    with pytest.raises(SystemExit, match="exists"):
        P.later(tmp_path, panel)


def test_each_step_stores_once_and_the_map_is_optional(tmp_path, capsys, monkeypatch):
    import sys

    P.save(tmp_path / "a.npz", x=np.zeros(2))
    with pytest.raises(SystemExit, match="exists"):
        P.save(tmp_path / "a.npz", x=np.ones(2))
    monkeypatch.setitem(sys.modules, "umap", None)
    P.city_map(tmp_path)
    assert "skipped" in capsys.readouterr().out and not (tmp_path / "map.npz").exists()


def test_the_steps_run_on_a_synthetic_table(tmp_path, signal, monkeypatch):
    cities = tuple(c.upper() for c in signal.cities)
    d = synthetic(20, cities=cities, n=30)
    P.save(tmp_path / "persons.npz", cities=np.array(cities), **d)
    P.rates_step(tmp_path)
    P.margins_step(tmp_path, draws=20)
    P.smooth_step(tmp_path, "trees", workers=1)
    got = np.load(tmp_path / "groups.npz")
    assert got["sums"].shape == (20, 23, 12, 3) and got["traits"].shape == (20, 23, len(P.TRAITS))
    assert np.load(tmp_path / "margins.npz")["h4 point"].shape[0] == 16
    for step in (P.rates_step, lambda o: P.smooth_step(o, "trees", workers=1)):
        with pytest.raises(SystemExit, match="exists"):
            step(tmp_path)
    record = P.forecast_step(tmp_path, signal, "groups", last_quarter="2011Q4", first_year=2011, repetitions=1, workers=1, members=("trees",))
    changes = np.load(tmp_path / "forecast-groups.npz")["changes"]
    assert changes.shape == (2, 1, 3, 20, 23, 4) and record["pieces"] == ["groups"]
    assert np.isfinite(changes[0, 0, 0, 15:19]).all() and np.isnan(changes[0, 0, 0, :15]).all()


def test_months_without_a_file_of_the_unemployed_are_left_out_and_no_dwelling_file_means_no_stratum(tmp_path, monkeypatch):
    head = [*KEY, "HOGAR", "AREA", "CLASE", "MES", "FEX_C"]
    files = {f"5.Mayo/CSV/{k}": v for k, v in classic(5).items() if not k.startswith("Vivienda")}
    files["5.Mayo/CSV/Desoucpados.CSV"] = files.pop("5.Mayo/CSV/Desocupados.CSV")
    files["5.Mayo/CSV/Fuerza de trabajo.CSV"] = table(head, [])
    (tmp_path / "E2020.zip").write_bytes(zipped({"Mayo.csv.zip": zipped(files)}))
    d = P.read_month([tmp_path], 2020, 5)
    assert d["state"].tolist() == [0, 1, 2] and d["stratum"].tolist() == [0, 0, 0]
    asked = []
    monkeypatch.setattr(P, "read_month", lambda s, y, m: asked.append(m) or {k: v[:3] for k, v in synthetic(1, n=3).items() if k != "t"})
    P.build_table(tmp_path, "2020Q1", "2020Q2", [tmp_path], workers=1)
    assert asked == [1, 2, 5, 6]


def test_the_shares_of_stratum_leave_out_homes_without_one(tmp_path):
    d = synthetic(2, cities=("Alfa",), n=200)
    P.save(tmp_path / "persons.npz", cities=np.array(["ALFA"]), **d)
    P.rates_step(tmp_path)
    traits = np.load(tmp_path / "groups.npz")["traits"]
    np.testing.assert_allclose(traits[:, :, :3].sum(-1), 1)
