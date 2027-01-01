"""The sign of growth in the forecaster."""
import dataclasses

import numpy as np
import pytest
import torch
from City_Margins import forecaster as F
from so3_baselines.study_nets import Mixer

LAST = 51


def against_growth(panel, points=.4):
    """The same panel, with changes of unemployment and participation that follow growth with the wrong sign."""
    x = panel.inputs.copy()
    names = list(panel.input_names)
    rng = np.random.default_rng(3)
    wave = rng.normal(size=len(panel.quarters)).cumsum()
    wave = (wave - wave.mean()) / wave.std()
    for k in F.GROWTH:
        x[names.index(k)] = (3 + 1.5 * wave)[:, None]
    r = panel.rates.copy()
    path = np.concatenate([[0], wave[:-1].cumsum()])[:, None]
    r[F.U] += points * path
    r[F.P] -= points * path
    r[F.E] = F.employment(r[F.U], r[F.P])
    return dataclasses.replace(panel, inputs=x, rates=r)


def answer(model, panel, points=2.):
    """Change of the forecast when the growth series are lowered."""
    c = F.cases(panel, [LAST - 2, LAST - 1, LAST])
    x = c.inputs.copy()
    x[:, [panel.input_names.index(k) for k in F.GROWTH]] -= points
    return model(c.with_inputs(c.history, x)) - model(c)


@pytest.mark.parametrize("rate", (F.U, F.P))
@pytest.mark.parametrize("member, device", (("trees", None), ("attention", None), ("attention", "cpu")))  # "cpu": the networks trained together
def test_growth_keeps_its_sign(signal, monkeypatch, rate, member, device):
    """Data with the wrong sign give a wrong answer to the free forecaster and not to the one with signs."""
    monkeypatch.setattr(F, "EPOCHS", 24)
    panel = against_growth(signal)
    free, kept = (F.SIGN[rate] * answer(F.fit(panel, LAST, rate, (1701,), members=(member,), signs=s, device=device)[member], panel) for s in (False, True))
    assert (free > .05).mean() > .2  # lower growth moves the rate the way that higher growth should
    assert (kept > .05).mean() < .05


def test_positions_and_sign_come_from_the_names():
    names = ("policy_rate", "department_growth", "informality", "expected_growth", "activity_growth")
    assert F.signed(names, F.U) == ([1, 3, 4], -1) and F.signed(names, F.P) == ([1, 3, 4], 1)
    assert F.signed(("policy_rate", "informality"), F.U) is None


def test_without_growth_among_the_inputs_nothing_changes(signal, monkeypatch):
    monkeypatch.setattr(F, "EPOCHS", 3)
    keep = [k for k, n in enumerate(signal.input_names) if n not in F.GROWTH]
    panel = dataclasses.replace(signal, inputs=signal.inputs[keep], input_names=tuple(signal.input_names[k] for k in keep))
    c = F.cases(panel, [LAST])
    a, b = (F.fit(panel, LAST, F.U, (1701,), signs=s) for s in (True, False))
    assert all(np.array_equal(a[m](c), b[m](c)) for m in a)


def test_the_penalty_reads_only_the_wrong_sign():
    class Line(torch.nn.Module):
        def __init__(self, slope):
            super().__init__()
            self.slope = torch.nn.Parameter(torch.tensor(slope))

        def forward(self, z, level, inputs, *context, shown=None):
            return self.slope * inputs[:, :1]

    x = [torch.zeros(80, 8, 3), torch.zeros(80, 3), torch.zeros(80, 2), *[torch.zeros(80, dtype=torch.long)] * 3, torch.zeros(80, 2)]
    value = lambda slope, sign: F.wrong_sign(Line(slope), x, torch.ones(80, 5), ([0], sign), torch.ones(1), *F.lowered(80, 1, torch.Generator().manual_seed(1))).item()
    assert value(1., -1) > .1 and value(1., 1) == 0 and value(-1., 1) > .1 and value(-1., -1) == 0


def test_the_comparison_network_has_no_sign(signal, monkeypatch):
    from so3_baselines import study_nets as N
    seen, fit = [], F.fit
    monkeypatch.setattr(F, "EPOCHS", 1)
    monkeypatch.setattr(F, "fit", lambda *a, **k: seen.append(k.get("signs", True)) or fit(*a, **k))
    N.change(signal, 27, [27], F.U, "TSMixer", (1701,))
    assert seen == [False] and Mixer is not F.Net
