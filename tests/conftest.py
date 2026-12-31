"""Shared panel and fits. One thread for linear algebra: more threads compete with other runs and do not help at this size."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

TOY = next(d for p in Path(__file__).resolve().parents if (d := p / "datasets" / "so3-toy-panel-v04").is_dir())


@pytest.fixture
def rng():
    return np.random.default_rng(1701)


@pytest.fixture(scope="session")
def signal():
    from so3_baselines.panel import read
    return read(TOY / "signal.csv")


@pytest.fixture(scope="session")
def fitted(signal):
    """One network and the trees for unemployment and participation, with the quarters up to 2019Q4."""
    from City_Margins import forecaster as F
    from joblib import Parallel, delayed
    return dict(zip((F.U, F.P), Parallel(2)(delayed(F.fit)(signal, 51, k, (1701,)) for k in (F.U, F.P))))
