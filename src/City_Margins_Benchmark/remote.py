"""What a private session on Kaggle or Colab calls: `rehearse` measures the graphics card, `run` makes one whole run of the study
and `controls` the reasons of the synthetic panels.

The panel never travels with the code. It is a private input of the account, looked for by name and accepted only with the hash given,
and nothing here copies it to the results. Source of the labor data: Departamento Administrativo Nacional de Estadistica: www.dane.gov.co."""
import hashlib
import json
import os
import time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from City_Margins import forecaster as F  # noqa: E402
from City_Margins.remote_stamp import stamped  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from so3_baselines import study_nets as N  # noqa: E402
from so3_baselines.panel import own_means, read, refits  # noqa: E402

from . import runs  # noqa: E402


def panel_file(name, sha256):
    """The private panel of this session: in the inputs that the runner attached, or in the folder of SO3_DATA."""
    folders = [v for v in json.loads(os.environ.get("FORGE_INPUT_DATASETS", "{}")).values() if v] + [v for v in (os.environ.get("SO3_DATA"),) if v]
    found = sorted({p for d in folders for p in Path(d).rglob(name)})
    good = [p for p in found if hashlib.sha256(p.read_bytes()).hexdigest() == sha256]
    if not good:
        raise SystemExit(f"{name}: {'its hash is not the expected one' if found else 'not attached to this session'}")
    return good[0]


@stamped
def run(what, panel, sha256, **options):
    """One run of `runs.py`, in the working folder of the session."""
    return runs.store(what, panel_file(panel, sha256), Path.cwd(), **{"device": "cuda", "workers": os.cpu_count()} | options)


@stamped
def controls(panels, **options):
    """The reasons of the synthetic controls, each one in its own folder. `panels`: {name of the file: {"sha256": ..., "repetitions": ...}}."""
    files = {name: panel_file(name, one["sha256"]) for name, one in panels.items()}  # all of them before the first training
    return {name: runs.store("reasons", files[name], Path.cwd() / Path(name).stem, **{"device": "cuda", "workers": os.cpu_count(), "repetitions": one["repetitions"]} | options)
            for name, one in panels.items()}


def plain(build):
    """The design without dropout, so that two devices follow the same steps."""
    def make(*a):
        net = build(*a)
        for m in net.modules():
            if hasattr(m, "p"):
                m.p = 0.
            if hasattr(m, "dropout") and isinstance(m.dropout, float):
                m.dropout = 0.
        return net
    return make


def distance(panel, device):
    """Largest difference between the parameters of the same three networks after one epoch here and on the processor, in double precision.

    In single precision AdamW moves a weight whose gradient is only rounding by a whole step, so two ways of adding on ONE processor already differ
    by twice the rate of learning with the sign of growth, and that difference says nothing of the card."""
    s, _ = refits(panel, 2013)[-1]
    full, _, _, own = F.parts(panel, s, F.U)
    kind = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        a, b = (F.train_many(F.U, F.seeds(0), [(*full, None, own[0])], len(panel.cities), len(set(panel.regions)), 1, plain(F.Net), d, F.signed(panel.input_names, F.U))[0][0] for d in ("cpu", device))
    finally:
        torch.set_default_dtype(kind)
    return max(float((x - y).detach().abs().max()) for p, q in zip(a, b) for x, y in zip(p.parameters(), q.parameters()))


def network_distance(panel, device):
    """The same check for the network of PSANH."""
    s, _ = refits(panel, 2013)[-1]
    _, (_, x, y), _ = N.S.parts(panel, s, F.U)
    n, regions, kept, nets = len(panel.cities), len(set(panel.regions)), N.PSANHNet, []
    N.PSANHNet = plain(kept)
    try:
        for d in ("cpu", device):
            nets.append(N.train_many("PSANH network", F.seeds(0), x, y, np.ones_like(y), 1., n, regions, 1, None, own_means(panel, s - 4), d)[0])
    finally:
        N.PSANHNet = kept
    return max(float((a - b).detach().abs().max()) for p, q in zip(*nets) for a, b in zip(p.parameters(), q.parameters()))


def trained(panel, name, networks, epochs, device):
    """Seconds of a joint training of the last refit, the longest of the study, with a fixed number of epochs."""
    s, _ = refits(panel, 2013)[-1]
    seeds, n, regions = [1701 + k for k in range(networks)], len(panel.cities), len(set(panel.regions))
    if name in N.KINDS:
        _, (o, x, y), _ = N.S.parts(panel, s, F.U)
        work = lambda k: N.train_many(name, seeds, x, y, np.ones_like(y), 1., n, regions, k, None, own_means(panel, s), device)
    else:
        full, _, _, own = F.parts(panel, s, F.U)
        work = lambda k: F.train_many(F.U, seeds, [(*full, None, own[0])], n, regions, k, {"transformer": F.Net, "TSMixer": N.Mixer}[name], device, F.signed(panel.input_names, F.U) if name == "transformer" else None)
    work(1)  # the first use of a card is slower
    start = time.perf_counter()
    work(epochs)
    return time.perf_counter() - start


@stamped
def rehearse(panel, sha256, networks=15, epochs=30, processes=(1, 2, 4), names=("transformer", "TSMixer", "LSTNet", "PSANH network"), device="cuda", limit=1e-3, limit_double=1e-6):
    """Checks the card against the processor and measures network-epochs by second with several processes on it."""
    p = read(panel_file(panel, sha256))
    gap, other = distance(p, device), network_distance(p, device)
    if gap > limit_double or other > limit:
        raise SystemExit(f"the card and the processor differ after one epoch: {gap:.2g} in double precision, {other:.2g} in the network of PSANH")
    out = {"largest difference with the processor": gap, "largest difference, network of PSANH in single precision": other, "processors": os.cpu_count(), "networks": networks, "epochs": epochs, "network-epochs by second": {}}
    for name in names:
        out["network-epochs by second"][name] = {}
        for k in processes:
            each = Parallel(k)(delayed(trained)(p, name, networks, epochs, runs.card(device, i)) for i in range(k))
            out["network-epochs by second"][name][str(k)] = round(k * networks * epochs / max(each), 1)
    Path("rehearsal.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    return out
