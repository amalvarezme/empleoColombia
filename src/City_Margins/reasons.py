"""Parts of the forecast change of unemployment by input and by margin, and the rule that confirms their sign.

Two methods read the same functions F^e and F^p (Eq. 6): exact Shapley values over every set of inputs (Eq. 7) and gradients
along the line from a past origin (Eq. 9). A network gives its gradient; trees walk the line in steps, as in the second study.

An input that starts late can be missing in a past origin and not in the case. The Shapley value compares both as they are. The line has
no start there, so that input does not move along it: it keeps the value of the case. A series the case lacks, because it has not started
or is no longer published, is erased from its past origins too, so its part is zero: the end of a series is not a reason."""
from itertools import product
from math import factorial

import numpy as np
import torch
from so3_baselines.panel import PANDEMIC, WINDOW

from .identity import employment, unemployment
from .margins import margins

__provenance__ = {
    "revision": "research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r09.md",
    "sections": ["Reasons by margin"],
    "equations": ["6", "7", "8", "9", "10"],
    "invariants": ["forecast_margins_add_up", "parts_add_up_over_inputs_and_margins", "shapley_equals_mean_over_orders", "path_parts_add_up", "reason_needs_four_equal_signs"],
}

BLOCKS = {
    "employment history": (), "participation history": (), "local structure": ("informality", "relative_minimum_wage"), "permits": ("permits_growth",),
    "demand, prices and money": ("activity_growth", "department_growth", "relative_inflation", "expected_growth", "policy_rate"),
    "taxes": ("income_tax_growth", "vat_growth"), "graduates": ("graduates_", "share_", "private_", "distance_", "sena_")}
J, STEPS = len(BLOCKS), 24
HISTORIES, SURVEY = 2, 3  # the first two blocks are the labor history; the first three come from the labor survey and may not lead a reason
SETS = np.array(list(product((False, True), repeat=J)))


def owners(input_names):
    """Block of each input column."""
    out = [[j for j, keys in enumerate(BLOCKS.values()) if any(name.startswith(k) for k in keys)] for name in input_names]
    if any(len(k) != 1 for k in out):
        raise ValueError(f"inputs without one block: {[n for n, k in zip(input_names, out) if len(k) != 1]}")
    return np.array([k[0] for k in out])


def past_origins(panel, origin, horizon=1, count=3):
    """Origins of the same quarter in earlier years, the three most recent ones that neither fall nor end in 2020 or 2021."""
    r = range(origin - 4, WINDOW - 2, -4)
    return [k for k in r if not np.isin(panel.quarters[0] + np.array([k, k + horizon]), PANDEMIC).any()][:count]


def forecast_margins(history, du, dp):
    """Eq. (6): F^e and F^p, stacked last. The last observed state is read from the inputs."""
    e, p = history[:, -1, 0], history[:, -1, 1]
    u1, p1 = unemployment(e, p) + du, p + dp
    m = margins(e, p, employment(u1, p1), p1)
    return torch.stack(m, -1) if isinstance(history, torch.Tensor) else np.stack(m, -1)


def mix(c, back, take, owner):
    """Cases with the blocks of `take` [case, block] from `c` and the others from `back`; the context is always of `c`."""
    h = np.where(take[:, None, :HISTORIES], c.history, back.history)
    return c.with_inputs(h, np.where(take[:, owner], c.inputs, back.inputs))


def without_lost(c, back):
    """The past origins without the inputs their own case lacks."""
    return back.with_inputs(back.history, np.where(np.isnan(np.repeat(c.inputs, len(back) // len(c), 0)), np.nan, back.inputs))


def set_values(f, c, back, owner, sets=SETS):
    """Values of every set of blocks: {name: [case, past origin, set, margin]}. `f` maps cases to {name: values [case, margin]}; `back` has R past origins for each case, in order."""
    n, r, s = len(c), len(back) // len(c), len(sets)
    i, k = np.repeat(np.arange(n), r * s), np.repeat(np.arange(n * r), s)
    return {name: v.reshape(n, r, s, -1) for name, v in f(mix(c[i], back[k], np.tile(sets, (n * r, 1)), owner)).items()}


def parts_of(v):
    """Eq. (7): parts [case, player, margin] from the values of the sets [case, set, margin], in the order of `product`; the players are the blocks, or those of a smaller game."""
    n = v.shape[1].bit_length() - 1
    sets = np.array(list(product((False, True), repeat=n))).reshape(-1, n)
    size, parts = sets.sum(1), []
    code = sets @ (1 << np.arange(n)[::-1])  # position of each set
    for j in range(n):
        without = np.flatnonzero(~sets[:, j])
        w = np.array([factorial(a) * factorial(n - 1 - a) / factorial(n) for a in size[without]])
        parts.append(np.einsum("s,nsq->nq", w, v[:, code[without] + (1 << (n - 1 - j))] - v[:, without]))
    return np.stack(parts, 1)


def shapley(f, c, back, owner):
    """Eqs. (7) and (8), over the mean of the past origins: {name: (parts [case, block, margin], base [case, margin], value [case, margin])}."""
    means = {name: v.mean(1) for name, v in set_values(f, c, back, owner).items()}
    return {name: (parts_of(v), v[:, 0], v[:, -1]) for name, v in means.items()}


def start_of_line(far, back):
    """The past origins with the inputs they lack taken from the case."""
    return back.with_inputs(back.history, np.where(np.isnan(back.inputs), far.inputs, back.inputs))


def path_network(du, dp, c, back, owner, players=J, each=None):
    """Eq. (9) for a function with gradient. `du` and `dp` map (history, inputs, cases) to changes [case].

    The parts are those of the blocks, or of the `players` that `owner` names. `each(q, a, b, g)` sees the gradient of margin `q` at every step."""
    n, r = len(c), len(back) // len(c)
    far, total = c[np.repeat(np.arange(n), r)], 0
    back = start_of_line(far, back)
    a, b = [(torch.as_tensor(x.history), torch.as_tensor(x.inputs)) for x in (far, back)]
    for t in (np.arange(STEPS) + .5) / STEPS:
        z = [(q + t * (v - q)).requires_grad_() for v, q in zip(a, b)]
        f = forecast_margins(z[0], du(*z, far), dp(*z, far))
        rows = []
        for q in range(2):
            g = torch.autograd.grad(f[:, q].sum(), z, retain_graph=q == 0)
            if each:
                each(q, a, b, g)
            history, inputs = ((torch.nan_to_num(v - w) * k).numpy() for v, w, k in zip(a, b, g))
            rows.append(np.column_stack([history.sum(1), *(inputs[:, owner == j].sum(1) for j in range(HISTORIES, players))]))
        total = total + np.stack(rows, -1) / STEPS
    return total.reshape(n, r, players, 2).mean(1)


def path_steps(f, c, back, owner, players=J, move=None):
    """Eq. (9) for trees: the line in steps, each block moved first and last in every step, and the mean of both.

    `move(high, low, j)` gives the two cases of another kind of player: `low` with only `j` moved, and `high` with only `j` left."""
    n, r = len(c), len(back) // len(c)
    far = c[np.repeat(np.arange(n), r)]
    back = start_of_line(far, back)
    at = lambda t: (far.history, far.inputs) if t == STEPS else tuple(q + t / STEPS * (v - q) for v, q in ((far.history, back.history), (far.inputs, back.inputs)))
    grid = [far.with_inputs(*at(t)) for t in range(STEPS + 1)]
    if move is None:
        def move(high, low, j):
            only = np.tile(np.arange(players) == j, (n * r, 1))
            return mix(high, low, only, owner), mix(high, low, ~only, owner)
    rows = list(grid)
    for low, high in zip(grid, grid[1:]):
        for j in range(players):
            rows += move(high, low, j)
    whole = type(c)(*(np.concatenate([getattr(x, k) for x in rows]) for k in c.__dataclass_fields__))
    v = f(whole).reshape(len(rows), n, r, 2)
    ends, moved = v[:STEPS + 1], v[STEPS + 1:].reshape(STEPS, players, 2, n, r, 2)
    parts = .5 * ((moved[:, :, 0] - ends[:-1, None]) + (ends[1:, None] - moved[:, :, 1])).sum(0)
    return parts.mean(2).transpose(1, 0, 2)


def confirmed(phi_trees, phi_attention, psi_trees, psi_attention):
    """Eq. (10): the four signs are equal and none is zero."""
    s = np.sign(np.stack([phi_trees, phi_attention, psi_trees, psi_attention]))
    return np.abs(s.sum(0)) == 4


def functions_of(models, j=0):
    """The functions that are explained, {forecaster: margins [case, margin]} of cases, for the members and their mean, and the changes of one member."""
    from .forecaster import P, U

    change = lambda member, x: [models[k][member](x, [j])[:, 0] for k in (U, P)]

    def functions(x):
        d = {m: change(m, x) for m in ("trees", "attention")}
        d["mean"] = [(a + b) / 2 for a, b in zip(d["trees"], d["attention"])]
        return {k: forecast_margins(x.history, *v) for k, v in d.items()}

    return functions, change


def network_of(model, j=0):
    """The change of a network as a function of tensors with gradient."""
    return lambda history, inputs, x: model.tensor(history, inputs, x)[:, j]


def explain(models, c, back, owner, horizon=1):
    """Parts of a set of cases with the same number of past origins. `models` is {rate: {member: model}} for U and P.

    `phi` has [block, margin] in the last axes, for the averaged forecaster and each member; `psi` only for the members; `values` are those of the sets for the averaged forecaster."""
    from .forecaster import P, U

    j, back = horizon - 1, without_lost(c, back)
    functions, change = functions_of(models, j)
    values = set_values(functions, c, back, owner)
    exact = {k: (parts_of(v), v[:, 0], v[:, -1]) for k, v in ((k, v.mean(1)) for k, v in values.items())}
    network = lambda k: network_of(models[k]["attention"], j)
    psi = {"trees": path_steps(lambda x: forecast_margins(x.history, *change("trees", x)), c, back, owner),
           "attention": path_network(network(U), network(P), c, back, owner)}
    phi = {k: v[0] for k, v in exact.items()}
    four = [phi["trees"], phi["attention"], psi["trees"], psi["attention"]]
    return {"phi": phi, "psi": psi, "values": values["mean"], "base": exact["mean"][1], "value": exact["mean"][2],
            "confirmed": confirmed(*four), "confirmed whole": confirmed(*(a.sum(-1) for a in four))}


def explain_network(models, c, back, owner, horizon=1):
    """The same parts for a forecaster with one member that gives its gradient. `models` is {rate: model} for U and P.

    Only two signs can be compared, one by method, so `confirmed` asks for both."""
    from .forecaster import P, U

    j, back = horizon - 1, without_lost(c, back)
    values = set_values(lambda x: {"network": forecast_margins(x.history, *(models[k](x, [j])[:, 0] for k in (U, P)))}, c, back, owner)["network"]
    function = lambda k: lambda history, inputs, x: models[k].tensor(history, inputs, x)[:, j]
    v = values.mean(1)
    phi, psi = parts_of(v), path_network(function(U), function(P), c, back, owner)
    both = lambda f=lambda a: a: confirmed(f(phi), f(phi), f(psi), f(psi))
    return {"phi": phi, "psi": psi, "values": values, "base": v[:, 0], "value": v[:, -1], "confirmed": both(), "confirmed whole": both(lambda a: a.sum(-1))}
