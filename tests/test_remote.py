"""The entry points of a private session: the panel is found by its hash, never copied, and the rehearsal leaves its stamp."""
import hashlib
import json

import numpy as np
import pytest
from City_Margins import forecaster as F
from City_Margins_Benchmark import remote, runs
from conftest import TOY
from so3_baselines import study_nets as N

HASH = hashlib.sha256((TOY / "signal.csv").read_bytes()).hexdigest()


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FORGE_RUN_MODE", "smoke")
    monkeypatch.setenv("FORGE_INPUT_DATASETS", json.dumps({"someone/private": str(TOY), "someone/absent": None}))
    return tmp_path


def test_panel_needs_its_hash(session, monkeypatch):
    assert remote.panel_file("signal.csv", HASH) == TOY / "signal.csv"
    with pytest.raises(SystemExit, match="hash"):
        remote.panel_file("signal.csv", "0" * 64)
    monkeypatch.delenv("FORGE_INPUT_DATASETS")
    with pytest.raises(SystemExit, match="not attached"):
        remote.panel_file("signal.csv", HASH)
    monkeypatch.setenv("SO3_DATA", str(TOY))
    assert remote.panel_file("signal.csv", HASH) == TOY / "signal.csv"


def test_rehearsal_measures_and_stamps(session):
    got = remote.rehearse("signal.csv", HASH, networks=2, epochs=2, processes=(1, 2), device="cpu")
    assert got["largest difference with the processor"] == 0
    assert all(v > 0 for one in got["network-epochs by second"].values() for v in one.values())
    stamp = json.loads((session / "shard.json").read_text())
    assert stamp["mode"] == "smoke" and stamp["runs"] == got and stamp["evidence"]["sourcesDigest"]
    assert sorted(p.name for p in session.iterdir()) == ["rehearsal.json", "shard.json"]


def test_a_run_leaves_its_results_and_not_the_panel(session, monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 3)
    monkeypatch.setattr(N, "EPOCHS", 3)
    options = {"last_quarter": "2013Q2", "repetitions": 1, "workers": 1}
    record = remote.run("methods", "signal.csv", HASH, device="cpu", **options)
    assert record["networks"] == "together on cpu" and record["panel"] == "signal.csv"
    assert sorted(p.name for p in session.iterdir()) == ["methods.json", "methods.npz", "shard.json"]
    assert np.load("methods.npz")["changes"].shape[:3] == (len(runs.METHODS), 1, 3)
    with pytest.raises(SystemExit, match="exists"):
        remote.run("methods", "signal.csv", HASH, device="cpu", **options)


def test_controls_go_to_their_own_folders(session, monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 3)
    panels = {name: {"sha256": hashlib.sha256((TOY / name).read_bytes()).hexdigest(), "repetitions": 1} for name in ("none.csv", "signal.csv")}
    got = remote.controls(panels, device="cpu", last_quarter="2013Q2", workers=1)
    assert sorted(p.name for p in session.iterdir()) == ["none", "shard.json", "signal"]
    for name in ("none", "signal"):
        assert got[f"{name}.csv"]["panel"] == f"{name}.csv"
        assert any(k.endswith(" phi") for k in np.load(session / name / "reasons.npz"))
    with pytest.raises(SystemExit, match="hash"):
        remote.controls({"none.csv": {"sha256": "0" * 64, "repetitions": 1}}, device="cpu")
