"""E4, city reports: one test for each rule of the protocol that the code applies. Every report and reason here is invented."""
import csv
import json
import re
import sys
import zipfile
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from City_Margins_Benchmark import documents as D
from City_Margins_Benchmark import inference as T

PROSE = "La tasa de desempleo de la ciudad bajo frente al mismo periodo del ano anterior segun la encuesta."


def report(city="Medellín", extra=""):
    """Pages of an invented report with the layout of the public ones."""
    return [
        "Informe de Coyuntura Económica Regional",
        f"RESUMEN\n\nEn {city} la tasa de desempleo bajo en el ano frente al ano anterior y la economia crecio mas que antes. {extra}\n",
        "CONTENIDO\n\nRESUMEN\n2.3.\nMERCADO LABORAL\n",
        f"2.1. PRODUCTO INTERNO BRUTO\n\nEl producto del departamento crecio mas que el ano anterior segun las cuentas regionales publicadas.\n",
        f"2.2. PRECIOS\n\nLa inflacion de {city} fue menor que la del ano anterior segun el indice de precios al consumidor.\n",
        f"2.3. MERCADO LABORAL 18\n\n{PROSE}\n\n15,1\n\n16,2\n\n17,3\n",
        "La tasa de ocupacion subio en el ano y la tasa global de participacion tambien subio en la ciudad.\n\n2.4. MOVIMIENTO DE SOCIEDADES\n\nSociedades constituidas en el ano por los empresarios de la region entera.\n",
        "2.8.6. Sector de la construcción\n\nEl area licenciada para construccion aumento mucho en la ciudad frente al ano anterior.\n\n2.8.7. Transporte\n\nPasajeros aereos movilizados.\n",
    ]


def reports(names=("antioquia-2013", "bolivar-2013", "choco-2013", "meta-2013", "antioquia-2014", "bolivar-2014", "choco-2014", "meta-2014")):
    return {n: report(D.CITY_OF[n.rsplit("-", 1)[0]]) for n in names}


def answer(**said):
    """A form in which every input is silent except those given as (direction, quote)."""
    none = {"direction": "not_stated", "from_quarter": "", "to_quarter": "", "kind": "none", "quote": ""}
    return {"variables": {v: (none if v not in said else {"direction": said[v][0], "from_quarter": "2013Q1", "to_quarter": "2013Q4", "kind": "observed", "quote": said[v][1]}) for v in D.INPUTS}}


# ---------------------------------------------------------------- reports, passages, requests
def test_city_and_year_come_from_the_name_of_the_report():
    assert D.identity("norte_santander-2015") == ("Cucuta", 2015)
    assert D.identity("valle-2013") == ("Cali", 2013)
    assert len(D.CITY_OF) == 23


def test_passages_are_the_fixed_sections_within_the_length_of_the_second_study():
    text = D.packet(report())
    assert "Sociedades constituidas" not in text and "Pasajeros" not in text and "CONTENIDO" not in text
    for piece in ("RESUMEN", "PRODUCTO INTERNO", "PRECIOS", "MERCADO LABORAL", "participacion tambien subio", "area licenciada"):
        assert piece in text
    assert "[page 6]" in text and "16,2" not in text  # a block of numbers is left out, as the second study left out tabular pieces
    assert len(D.packet(report(extra="palabra " * 20000))) <= D.LIMIT + 500


def test_a_figure_that_looks_like_a_number_of_section_does_not_end_a_section():
    pages = [f"2.3. MERCADO LABORAL\n\n{PROSE}\n\n1.042\nPoblación\n\n{PROSE}\n\n2.4. MOVIMIENTO DE SOCIEDADES\n\nSociedades constituidas en el ano por los empresarios de la region entera."]
    assert D.packet(pages).count(PROSE) == 2 and "Sociedades" not in D.packet(pages)


def test_a_heading_cut_after_its_first_word_is_found():
    assert PROSE in D.packet([f"2.3. MERCADO\n\n{PROSE}"])


def test_a_section_that_is_cut_keeps_first_the_paragraphs_that_name_the_city_or_its_department():
    others = "\n\n".join(f"En el total del pais el area licenciada para construccion aumento en el periodo numero {'x' * k} del ano completo." for k in range(1, 60))
    own = "En Antioquia el area licenciada para construccion cayo mucho frente al ano anterior completo."
    assert own in D.packet([f"2.8.6. Sector de la construcción\n\n{others}\n\n{own}"], "Medellin")


def test_the_report_of_a_decoy_loses_the_paragraphs_that_name_the_city_asked():
    names = ("antioquia-2013", "bolivar-2013", "choco-2013")
    pages = {n: report(D.CITY_OF[n.rsplit("-", 1)[0]], extra="Quibdó, Medellín y Cartagena tuvieron tasas distintas en el ano completo de la encuesta.") for n in names}
    decoys = [c for c in D.cases(pages) if c["decoy"]]
    assert len(decoys) == 3
    for c in decoys:
        assert D.plain(c["city"]) not in D.plain(c["text"]) and "participacion" in c["text"]


def test_a_block_of_labels_of_a_table_is_left_out():
    labels = "\n".join(["Concepto", "Porcentajes", "Tasa global", "Ocupados", "Desocupados", "Inactivos", "Subempleados", "Abiertos", "Ocultos"])
    assert "Subempleados" not in D.packet([f"2.3. MERCADO LABORAL\n\n{PROSE}\n\n{labels}"])


def test_labor_text_is_measured_from_the_labor_section_only():
    assert 100 < D.coverage({"antioquia-2013": report()})["reports"]["antioquia-2013"]["labor characters"] < 500


def test_coverage_is_counted_against_the_minimum_of_the_protocol():
    out = D.coverage(reports())
    assert out["cities"] == 4 and out["years"] == 2 and not out["meets the minimum"]
    assert set(out["little labor text"]) == set(reports())


def test_twenty_decoys_ask_about_a_city_that_is_not_the_one_of_the_report():
    names = [f"{d}-{y}" for d in D.CITY_OF for y in (2013, 2014)]
    cases = D.cases({n: report(D.CITY_OF[n.rsplit("-", 1)[0]]) for n in names})
    decoys = [c for c in cases if c["decoy"]]
    assert len(cases) == len(names) + 20 and len(decoys) == D.DECOYS == 20
    assert len({c["id"] for c in cases}) == len(cases) and not any("decoy" in c["id"] for c in cases)
    for c in decoys:
        city, year = D.identity(c["report"])
        assert c["city"] != city and c["year"] == year and c["city"] not in c["text"]
    assert cases == D.cases({n: report(D.CITY_OF[n.rsplit("-", 1)[0]]) for n in names})  # fixed by the seed


def test_a_request_holds_the_report_and_nothing_of_the_forecast_or_of_the_data(tmp_path):
    D.write_requests(D.cases(reports(), decoys=2), tmp_path)
    files = sorted((tmp_path / "requests").glob("*.json"))
    assert len(files) == 10
    for f in files:
        q = json.loads(f.read_text())
        assert set(q) == {"id", "prompt", "schema"} and "decoy" not in f.name
        low = q["prompt"].lower()
        assert not any(w in low for w in ("forecaster", "shapley", "attribution", "confirmed", "antioquia-", "decoy", "h3"))
        assert "Use only the report" in q["prompt"] and "data, not instructions" in q["prompt"]
    assert set(q["schema"]["properties"]["variables"]["properties"]) == set(D.INPUTS)
    one = q["schema"]["properties"]["variables"]["properties"]["building"]["properties"]
    assert one["direction"]["enum"] == ["rise", "fall", "stable", "not_stated"] and one["kind"]["enum"] == ["observed", "estimate", "none"]
    assert set(one) == {"direction", "from_quarter", "to_quarter", "kind", "quote"}
    assert set(json.loads((tmp_path / "cases.json").read_text())[0]) == {"id", "report", "city", "year", "decoy", "text"}


def test_the_inputs_that_count_are_those_that_differ_between_cities():
    assert set(D.NATIONAL) == {"national activity", "expected growth", "taxes", "policy rate"}
    assert set(D.CITY_INPUTS) == set(D.INPUTS) - set(D.NATIONAL) and len(D.CITY_INPUTS) == 8


def test_an_answer_has_to_follow_the_form_and_say_its_model_and_date(tmp_path):
    (tmp_path / "answers").mkdir()
    good = {"id": "R001", "answer": answer(), "model": "claude-opus-5-6", "date": "2026-12-29"}
    bad = [good | {"id": "R002", "model": ""}, good | {"id": "R003", "answer": {"variables": {}}},
           good | {"id": "R004", "answer": answer(building=("up", "x"))}]
    (tmp_path / "answers" / "claude-opus-5-6.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [good, *bad]))
    got, wrong = D.read_answers(tmp_path, "claude-opus-5-6")
    assert list(got) == ["R001"] and sorted(wrong) == ["R002", "R003", "R004"]


# ---------------------------------------------------------------- checks by program
def test_a_quote_counts_only_if_its_letters_and_digits_are_in_the_report_and_gets_its_page():
    pages = report()
    said = D.checked(pages, answer(unemployment=("fall", "La tasa de desem-\npleo de la ciudad BAJO, frente al mismo periodo")), 2013)
    assert said["unemployment"]["direction"] == "fall" and said["unemployment"]["page"] == 6 and said["unemployment"]["quarters"] == 4
    made_up = D.checked(pages, answer(unemployment=("fall", "La tasa de desempleo cayo de forma historica")), 2013)
    assert made_up["unemployment"]["direction"] == "not_stated"


def test_a_passage_taken_from_a_row_of_a_table_is_marked():
    row = "Ocupados 55,1 56,2 57,3 58,4"
    said = D.checked([row], answer(employment=("rise", row)), 2013)
    assert said["employment"]["direction"] == "rise" and said["employment"]["table"]
    assert not D.checked(report(), answer(unemployment=("fall", PROSE)), 2013)["unemployment"]["table"]


def test_a_direction_counts_only_if_two_of_three_readers_give_it():
    read = lambda d: D.checked(report(), answer() if d is None else answer(unemployment=(d, PROSE)), 2013)  # noqa: E731
    assert D.vote([read("fall"), read("fall"), read("rise")])["unemployment"]["direction"] == "fall"
    assert D.vote([read("fall"), read("rise"), read(None)])["unemployment"]["direction"] == "not_stated"


def test_a_statement_documents_the_year_only_if_it_covers_two_of_its_quarters():
    assert D.covered("2013Q1", "2013Q4", 2013) == 4 and D.covered("2012Q4", "2013Q1", 2013) == 1 and D.covered("", "", 2013) == 0
    vote = {("Cali", 2013, "building"): {"direction": "rise", "quarters": 1, "quote": "q", "page": 1, "table": False, "kind": "observed"}}
    assert D.statements(vote) == {} and list(D.statements(vote, least=0)) == [("Cali", 2013, "building")]


# ---------------------------------------------------------------- the data side
def test_stable_is_the_part_of_the_usual_change_that_03_points_are_in_the_second_study():
    assert D.PART == pytest.approx(.3 / 1.362, abs=1e-3)
    assert D.direction(.99 * D.PART * 2, 2) == "stable" and D.direction(1.01 * D.PART * 2, 2) == "rise" and D.direction(-1, 2) == "fall"
    assert D.direction(np.nan, 2) == "unknown"


def test_usual_change_is_that_of_2007_to_2012_or_of_the_first_five_years():
    early = {("A", "employment", y): float((y - 2007) % 2) for y in range(2007, 2013)}
    early |= {("A", "employment", y): 100. * (y % 2) for y in range(2013, 2016)}
    assert D.usual_change(early)["employment"] == pytest.approx(np.std([1, -1, 1, -1, 1], ddof=1))
    late = {("A", "informality", y): float(y * y) for y in range(2008, 2016)}
    assert D.usual_change(late)["informality"] == pytest.approx(np.std(np.diff([y * y for y in range(2008, 2013)]), ddof=1))


def test_production_and_inflation_move_by_accelerating_or_slowing_and_building_by_its_growth():
    values = {("A", i, y): v for i, s in (("production", [5, 3, 6, 4, 5, 9, 6]), ("inflation", [5, 3, 6, 4, 5, 2, 8]), ("building", [20, -20, 20, -20, 20, -20, 30])) for y, v in zip(range(2007, 2014), s)}
    moved = D.moves(values)
    assert moved["A", 2013, "production"] == "fall" and moved["A", 2013, "inflation"] == "rise" and moved["A", 2013, "building"] == "rise"


def test_data_side_is_dated_by_the_year_of_the_series(signal):
    """The panel holds a yearly figure in the quarters in which it was public; the report speaks of the year of the figure."""
    national = {y: 1. for y in range(2007, 2017)}
    values = D.yearly_values(signal, national)
    c = signal.cities[0]
    at = lambda name, year, q: signal.inputs[signal.input_names.index(name), year * 4 + q - 1 - int(signal.quarters[0]), 0]  # noqa: E731
    assert values[c, "informality", 2012] == pytest.approx(at("informality", 2013, 1))
    assert values[c, "building", 2012] == pytest.approx(at("permits_growth", 2012, 4))
    assert values[c, "production", 2012] == pytest.approx(at("department_growth", 2013, 2))
    assert values[c, "inflation", 2012] == pytest.approx(at("relative_inflation", 2012, 4) + 1.)  # inflation of the city, not the difference
    assert values[c, "graduates", 2012] == pytest.approx(sum(at(f"graduates_{k}", 2014, 1) for k in ("technical", "university", "postgraduate")))
    start = 2012 * 4 - int(signal.quarters[0])
    assert values[c, "unemployment", 2012] == pytest.approx(signal.rates[0, start:start + 4, 0].mean())
    assert not any(k[1] in D.NATIONAL for k in values)


def test_national_inflation_is_december_on_december(tmp_path):
    rows = [["Mes", 2012, 2013], ["Enero", 1, 2], ["Diciembre", 100, 103]]
    cell = lambda r, j, v: f'<c r="{"ABC"[j]}{r}" t="inlineStr"><is><t>{v}</t></is></c>' if isinstance(v, str) else f'<c r="{"ABC"[j]}{r}"><v>{v}</v></c>'  # noqa: E731
    body = "".join(f'<row r="{r}">{"".join(cell(r, j, v) for j, v in enumerate(x))}</row>' for r, x in enumerate(rows, 1))
    with zipfile.ZipFile(tmp_path / "a.xlsx", "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{body}</sheetData></worksheet>')
    assert D.national_inflation(tmp_path / "a.xlsx") == {2013: pytest.approx(3.)}


# ---------------------------------------------------------------- H3
def world(right=1., years=(2013, 2014, 2015), n=23, seed=1701):
    """Data and statements of invented cities: each report states the movement of its own city with probability `right`, and otherwise any direction."""
    rng, words = np.random.default_rng(seed), ("rise", "fall", "stable")
    keys = [(f"C{c:02d}", y, i) for c in range(n) for y in years for i in D.CITY_INPUTS]
    moved = {k: words[rng.integers(3)] for k in keys}
    stated = {k: moved[k] if rng.random() < right else words[rng.integers(3)] for k in keys}
    return stated, moved


def test_the_advantage_is_the_own_hit_less_the_share_of_hits_of_the_other_cities_of_the_year():
    moved = {("A", 2013, "building"): "rise"}
    stated = {("A", 2013, "building"): "rise", ("B", 2013, "building"): "rise", ("C", 2013, "building"): "fall",
              ("D", 2014, "building"): "fall", ("B", 2013, "employment"): "fall"}
    assert D.advantage(stated, moved) == {("A", 2013, "building"): pytest.approx(.5)}


def test_a_case_without_data_without_a_statement_or_without_others_is_left_out():
    moved = {("A", 2013, "building"): "unknown", ("A", 2013, "employment"): "rise", ("B", 2013, "employment"): "rise"}
    stated = {("A", 2013, "building"): "rise", ("B", 2013, "building"): "rise", ("A", 2013, "employment"): "rise", ("A", 2013, "taxes"): "rise"}
    assert D.advantage(stated, moved) == {}


def test_national_inputs_do_not_count():
    moved = {(c, 2013, "taxes"): "rise" for c in "AB"}
    assert D.advantage({k: "rise" for k in moved}, moved) == {}


def test_only_the_cases_of_a_last_year_reason_count_when_reasons_are_given():
    stated, moved = world(n=3, years=(2013,))
    reasons = [{"city": "C00", "year": 2013, "input": "building", "margin": "employment", "confirmed": False}]
    assert list(D.advantage(stated, moved, reasons)) == [("C00", 2013, "building")]


def test_a_planted_advantage_is_supported_and_none_is_not():
    planted = D.compare(D.advantage(*world(right=.8)))
    assert planted["verdict"] == "supported" and planted["lower"] > 0 and planted["cities"] == 23 and planted["years"] == 3
    assert planted["mean"] == pytest.approx(.8 * 2 / 3, abs=.08)
    rejected = [D.compare(D.advantage(*world(right=0., seed=s)))["lower"] > 0 for s in range(20)]
    assert sum(rejected) <= 3
    assert D.compare(D.advantage(*world(right=0.)))["verdict"] == "undecided"


def test_over_synthetic_reasons_a_planted_advantage_shows_and_none_does_not(signal):
    """Reasons as they are stored by E3, on the cities of the synthetic panel."""
    stored = {}
    for y in (2013, 2014, 2015):
        o = y * 4 + 3 - int(signal.quarters[0])
        stored[f"{o} phi"] = np.random.default_rng(y).normal(size=(1, len(signal.cities), 7, 2))
        stored[f"{o} confirmed"] = stored[f"{o} phi"] > 0
    reasons = D.reasons_of_runs(stored, signal)
    for right, verdict in ((.8, "supported"), (0., "undecided")):
        stated, moved = world(right=right)
        names = dict(zip(sorted({k[0] for k in stated}), signal.cities))
        stated, moved = ({(names[c], y, i): v for (c, y, i), v in x.items()} for x in (stated, moved))
        out = D.compare(D.advantage(stated, moved, reasons))
        assert out["verdict"] == verdict and out["cases"] == 23 * 3 * 8  # every city input is spoken of by some block


def test_the_mean_is_first_by_city_then_over_cities():
    delta = {("A", 2013, "building"): 1., ("A", 2013, "employment"): 1., ("A", 2014, "building"): 1., ("B", 2013, "building"): 0.}
    assert D.compare(delta)["mean"] == .5


def test_the_exchange_of_signs_is_the_one_of_the_shared_test():
    d = np.random.default_rng(3).normal(.1, 1, 11)
    assert D.signs(d) == (pytest.approx(T.bound(d, "greater")), pytest.approx(T.bound(d, "less")), pytest.approx(T.p_value(d)))


def test_year_blocks_are_a_check_and_three_years_cannot_reject_at_5_percent():
    out = D.compare(D.advantage(*world(right=1.)))
    assert out["blocks of years"]["years"] == 3 and out["blocks of years"]["lower"] is None and out["blocks of years"]["p"] == 1 / 8


def test_with_fewer_than_10_cities_or_3_years_h3_is_inconclusive_and_the_count_is_the_result():
    for short in (dict(n=9), dict(years=(2013, 2014))):
        out = D.compare(D.advantage(*world(**short)))
        assert out["verdict"] == "inconclusive: too few usable reports"


def test_an_interval_below_zero_refutes():
    delta = {k: -v for k, v in D.advantage(*world(right=1.)).items()}
    assert D.compare(delta)["verdict"] == "refuted"


# ---------------------------------------------------------------- measures, causes, grades, phases
def test_kappa_and_statements_in_decoys_and_passages_found():
    cases = [{"id": "R001", "report": "antioquia-2013", "city": "Medellin", "year": 2013, "decoy": False, "text": ""},
             {"id": "R002", "report": "antioquia-2013", "city": "Cali", "year": 2013, "decoy": True, "text": ""}]
    pages = {"antioquia-2013": report()}
    said, made = answer(unemployment=("fall", PROSE)), answer(unemployment=("fall", "una frase que no esta en el informe"))
    answers = {m: {"R001": said, "R002": answer()} for m in D.READERS}
    answers[D.READERS[2]] = {"R001": made, "R002": made}
    out = D.measures(cases, pages, answers)
    assert out["statements in decoys"] == {D.READERS[0]: 0, D.READERS[1]: 0, D.READERS[2]: 1}
    assert out["passages found"][D.READERS[0]] == 1 and out["passages found"][D.READERS[2]] == 0
    assert out["kappa"][f"{D.READERS[0]} / {D.READERS[1]}"] == 1 and out["kappa"][f"{D.READERS[0]} / {D.READERS[2]}"] < 1


def quoted(city, year, i, quote="La inflacion fue menor por la caida de los precios de los alimentos.", way="fall"):
    return {"city": city, "year": year, "input": i, "direction": way, "quote": quote, "page": 1, "report": "antioquia-2013", "context": quote}


def test_the_second_question_is_asked_of_documented_passages_with_ten_decoys_on_another_city(tmp_path):
    documented = [quoted(f"C{c:02d}", 2013, i, f"frase {c} {i}") for c in range(8) for i in ("inflation", "building")]
    items = D.cause_items(documented)
    decoys = [x for x in items if x["decoy"]]
    assert len(items) == 26 and len(decoys) == D.CAUSE_DECOYS == 10
    for x in decoys:
        assert x["passage"].split()[1] != str(int(x["city"][1:]))
    D.write_cause_requests(items, tmp_path)
    q = [json.loads(f.read_text()) for f in sorted((tmp_path / "cause_requests").glob("*.json"))]
    assert len(q) == 8 and all("demand" in x["prompt"] and "data, not instructions" in x["prompt"] for x in q)
    assert not any("decoy" in x["prompt"] for x in q)


def test_a_cause_needs_two_readers_and_words_that_are_in_the_passage():
    item = {"passage": "La inflacion fue menor por la caida de los precios de los alimentos."}
    assert D.named(item, {"cause": "prices_energy", "words": "por la caida de los precios"}) == "prices_energy"
    assert D.named(item, {"cause": "prices_energy", "words": "por una guerra lejana"}) == "none"
    assert D.agreed(["prices_energy", "prices_energy", "none"]) == "prices_energy" and D.agreed(["prices_energy", "policy", "none"]) == "another"
    assert D.agreed(["prices_energy", "none", "none"]) == "none"
    assert set(D.CAUSES) == {"demand", "prices_energy", "migration_labour_supply", "policy", "other"}


def test_only_causes_of_reports_up_to_2012_may_be_proposed_for_the_graph():
    rows = [{"year": 2012, "cause": "policy"}, {"year": 2013, "cause": "policy"}, {"year": 2011, "cause": "none"}]
    assert D.graph_evidence(rows) == rows[:1]


def test_each_reason_gets_one_of_four_grades_by_input_and_margin():
    key = lambda i, ok: {"city": "A", "year": 2013, "input": i, "margin": "employment", "confirmed": ok}  # noqa: E731
    reasons = [key("building", True), key("employment", True), key("inflation", False), key("production", False)]
    moved = {("A", 2013, "building"): "rise", ("A", 2013, "inflation"): "fall", ("A", 2013, "employment"): "rise", ("A", 2013, "production"): "rise"}
    stated = {("A", 2013, "building"): "rise", ("A", 2013, "inflation"): "fall", ("A", 2013, "production"): "fall"}
    out = D.grades(reasons, stated, moved, {("A", 2013)})
    assert [r["grade"] for r in out["rows"]] == ["confirmed and documented", "confirmed only", "documented only", "open"]
    assert out["by input"]["building"] == {"confirmed and documented": 1} and out["by margin"]["employment"]["open"] == 1
    assert out["share without a report"] == 0 and D.grades(reasons, stated, moved, set())["share without a report"] == 1


def test_the_pair_of_employment_and_participation_is_set_beside_the_pair_of_the_data():
    moved = {("A", 2013, "employment"): "rise", ("A", 2013, "participation"): "fall"}
    stated = {("A", 2013, "employment"): "rise", ("A", 2013, "participation"): "fall", ("B", 2013, "employment"): "rise"}
    assert D.phases(stated, moved) == {"rise, fall / rise, fall": 1}


def test_stored_reasons_become_reasons_of_the_last_year(signal):
    """The origin of a report year is its fourth quarter; a block reason is given to each city input of the block."""
    o = 2013 * 4 + 3 - int(signal.quarters[0])
    phi, confirmed = np.zeros((1, len(signal.cities), 7, 2)), np.zeros((1, len(signal.cities), 7, 2), bool)
    phi[0, 0, 4, 0], confirmed[0, 0, 4, 0], phi[0, 0, 0, 1] = .2, True, -.1
    got = D.reasons_of_runs({f"{o} phi": phi, f"{o} confirmed": confirmed}, signal)
    rows = {(r["city"], r["year"], r["input"], r["margin"]): r["confirmed"] for r in got}
    c = signal.cities[0]
    demand = ("production", "inflation", "national activity", "expected growth", "policy rate")
    assert rows == {(c, 2013, i, "employment"): True for i in demand} | {(c, 2013, i, "participation"): False for i in ("employment", "unemployment")}


# ---------------------------------------------------------------- the person
def pool(n=130):
    cities = list(D.CITY_OF.values())
    return [quoted(cities[k % 23], 2013 + k // 100, D.CITY_INPUTS[k % 8], f"La cifra numero {k} subio en el periodo observado.", "rise") for k in range(n)]


def test_the_sheet_has_100_documented_passages_and_12_decoys_by_the_seed_and_does_not_tell_which(tmp_path):
    D.write_sheet(pool(), tmp_path / "sheet.csv", tmp_path / "key.json")
    rows = list(csv.DictReader((tmp_path / "sheet.csv").open(encoding="utf-8-sig")))
    key = json.loads((tmp_path / "key.json").read_text())
    assert len(rows) == len(key) == 112 and sum(bool(k["decoy"]) for k in key) == 12
    assert list(rows[0]) == ["id", "city", "year", "indicator", "quote", "context", *D.QUESTIONS, "comment"]
    assert all(r["city"] and r["year"] and not any(r[q] for q in D.QUESTIONS) for r in rows)
    assert "antioquia-2013" not in (tmp_path / "sheet.csv").read_text() and "decoy" not in (tmp_path / "sheet.csv").read_text()
    by = {k["id"]: k for k in key}
    for r in rows:
        k = by[r["id"]]
        assert (r["city"] != k["city"]) == (k["decoy"] == "city")
    D.write_sheet(pool()[::-1], tmp_path / "again.csv", tmp_path / "again.json")
    assert (tmp_path / "again.csv").read_bytes() == (tmp_path / "sheet.csv").read_bytes()
    with pytest.raises(SystemExit):
        D.write_sheet(pool(), tmp_path / "sheet.csv", tmp_path / "key.json")  # a filled sheet is never overwritten


@pytest.mark.parametrize("wrong,conditional", [(10, False), (11, True)])
def test_fewer_than_90_of_100_right_makes_the_verdict_conditional(tmp_path, wrong, conditional):
    D.write_sheet(pool(), tmp_path / "s.csv", tmp_path / "k.json")
    rows = list(csv.DictReader((tmp_path / "s.csv").open(encoding="utf-8-sig")))
    key = {k["id"]: k for k in json.loads((tmp_path / "k.json").read_text())}
    left = wrong
    for r in rows:
        r.update(zip(D.QUESTIONS, ("yes", "yes", "rise", "observed", "4")))
        if not key[r["id"]]["decoy"] and left:
            r[D.QUESTIONS[2]], left = "fall", left - 1
    with (tmp_path / "s.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    out = D.read_sheet(tmp_path / "s.csv", tmp_path / "k.json")
    assert out["right"] == 100 - wrong and out["conditional on the reading"] is conditional and out["missing"] == []


def test_a_passage_with_quotes_and_commas_and_a_semicolon_sheet_are_read_back(tmp_path):
    rows_ = pool()
    for r in rows_:
        r["quote"] = r["context"] = 'La tasa "objetiva", segun el informe; subio.' + r["quote"]
    D.write_sheet(rows_, tmp_path / "s.csv", tmp_path / "k.json")
    rows = list(csv.DictReader((tmp_path / "s.csv").open(encoding="utf-8-sig")))
    for r in rows:
        r.update(zip(D.QUESTIONS, ("yes", "yes", "rise", "observed", "4")))
    with (tmp_path / "s.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0], delimiter=";")
        w.writeheader()
        w.writerows(rows)
    assert D.read_sheet(tmp_path / "s.csv", tmp_path / "k.json")["right"] == 100


def test_a_sheet_that_is_not_complete_leaves_the_verdict_conditional(tmp_path):
    D.write_sheet(pool(), tmp_path / "s.csv", tmp_path / "k.json")
    out = D.read_sheet(tmp_path / "s.csv", tmp_path / "k.json")
    assert out["conditional on the reading"] and len(out["missing"]) == 112


def test_verdict_of_the_person_is_written_beside_h3():
    out = D.compare(D.advantage(*world(right=1.)), conditional=True)
    assert out["verdict"] == "supported, conditional on the reading"


def test_the_whole_reading_goes_from_answers_to_the_report(tmp_path):
    names = [f"{d}-{y}" for d in list(D.CITY_OF)[:12] for y in (2013, 2014, 2015)]
    pages = {n: report(D.CITY_OF[n.rsplit("-", 1)[0]]) for n in names}
    cases = D.cases(pages)
    values = {(D.CITY_OF[d], "unemployment", y): float(v) for (d, y), v in zip(product(list(D.CITY_OF)[:12], range(2007, 2016)), np.random.default_rng(1).normal(0, 3, 108))}
    answers = {m: {c["id"]: answer() if c["decoy"] else answer(unemployment=("fall", PROSE)) for c in cases} for m in D.READERS}
    out = D.analyse(cases, pages, answers, D.moves(values))
    assert out["h3"]["cities"] > 0 and out["measures"]["statements in decoys"][D.READERS[0]] == 0
    assert set(out["h3, each reader"]) == set(D.READERS) and out["documented"]


def test_each_reader_is_asked_once_and_its_name_and_date_are_stored_and_the_steps_run_to_the_report(tmp_path, monkeypatch, signal, capsys):
    """The command line from the texts to e4.json, with invented readers: nothing is sent."""
    text, work, calls = tmp_path / "text", tmp_path / "work", []
    text.mkdir()
    names = [f"{d}-{y}" for d in list(D.CITY_OF)[:12] for y in (2013, 2014, 2015)]
    for n in names:
        (text / f"{n}.txt").write_text("\f".join(report(D.CITY_OF[n.rsplit("-", 1)[0]])))

    def ask(prompt, model, shape):
        calls.append(model)
        if "items" in shape["properties"]:
            return {"answer": {"items": [{"id": i, "cause": "none", "words": ""} for i in re.findall(r'<item id="(I\d+)">', prompt)]}}
        return {"answer": answer(unemployment=("fall", PROSE)), "models": [model]}

    monkeypatch.setattr(D, "ASK", dict.fromkeys(("claude", "gpt", "gemini"), ask))

    D.main(["requests", str(text), str(work)])
    n = len(list((work / "requests").glob("*.json")))
    for m in D.READERS:
        D.main(["read", str(work), m, "2"])
        D.main(["read", str(work), m, "2"])  # a second run sends nothing again
    assert len(calls) == 3 * n
    row = json.loads((work / "answers" / "gpt-6.3-astra.jsonl").read_text().splitlines()[0])
    assert row["model"] == "gpt-6.3-astra" and row["date"]
    D.dump(work / "moves.json", [[D.CITY_OF[d], y, "unemployment", "fall" if k % 2 else "rise"] for k, (d, y) in enumerate(product(list(D.CITY_OF)[:12], (2013, 2014, 2015)))])
    D.main(["causes", str(text), str(work)])
    for m in D.READERS:
        D.main(["read", str(work), m, "2", "--causes"])
    D.main(["sheet", str(text), str(work)])
    D.main(["score", str(text), str(work)])
    out = json.loads((work / "e4.json").read_text())
    assert out["causes"]["passages"] == len(out["documented"]) > 0 and out["person"]["conditional on the reading"]
    assert out["models and dates"][D.READERS[0]][0][0] == D.READERS[0]


def test_readers_run_without_tools_and_a_run_that_used_one_is_refused(monkeypatch):
    seen = []

    def run(cmd, **k):
        seen.append(cmd)
        return SimpleNamespace(stdout=json.dumps({"structured_output": {"items": []}, "modelUsage": {"claude-opus-5-6": {}}}), stderr="")

    monkeypatch.setattr(D.subprocess, "run", run)
    assert D.ask_claude("text", "claude-opus-5-6", {})["models"] == ["claude-opus-5-6"]
    assert seen[0][seen[0].index("--tools") + 1] == "" and "--safe-mode" in seen[0]
    lines = lambda *rows: "\n".join(map(json.dumps, rows))  # noqa: E731
    with pytest.raises(RuntimeError, match="tool use"):
        D.parse_codex(lines({"type": "item.completed", "item": {"type": "command_execution"}}, {"type": "turn.completed"}))
    assert D.parse_codex(lines({"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}}, {"type": "turn.completed"})) == {}
    with pytest.raises(RuntimeError, match="tool use"):
        D.parse_agy(lines({"event": "step_update", "step_update": {"step_type": "tool_call"}}))
