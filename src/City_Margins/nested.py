"""The part of each group divided among its series, its pieces and the quarters of its last year, as in the second study.

Three nested games (a priori unions, Owen): the groups of inputs, the series of a group and, for the two histories, the level, the last
year and the older changes of a series. The parts of the series add up to the part of their group, and those of the pieces to that of
their series, in each margin. A group of more than `exact` series is read over `orders` orders of its series (each one also reversed)
with every set of the other groups: the parts still add up to the group part, but each one is an estimate, stored with its standard error.

The last-year part of a history is placed in its four quarters with the path parts of the changes, completed in proportion to their size
(an approximation). The path of the trees walks the line in steps. Only the two histories have a window of quarters: the other series
enter with one value, the one known at the origin, so their parts have no date."""
from itertools import product
from math import factorial

import numpy as np

from . import reasons as R

__provenance__ = {
    "revision": "research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r09.md",
    "sections": ["Reasons by margin"],
    "equations": ["7", "8", "9", "10"],
    "invariants": ["series_parts_add_up_to_the_group_part", "piece_and_quarter_parts_add_up"],
}

PIECES = ("level", "last year", "older")
QUARTERS = 4  # quarters of the last year, the newest last
EXACT, ORDERS, SEED = 5, 8, 1701
ROWS = 20000  # cases given to the models at once
FORECASTERS = ("mean", "trees", "attention")


def players(owner):
    """The column of each series in a mask (the two histories first, then the inputs) and the group of each series."""
    return np.arange(len(owner)) + R.HISTORIES, np.concatenate([np.arange(R.HISTORIES), owner])


def groups(owner):
    return players(owner)[1]


def names(input_names):
    return (*list(R.BLOCKS)[:R.HISTORIES], *input_names)


def orders_of(n, count, seed=SEED):
    """`count` orders of `n` series, each followed by its reverse."""
    rng = np.random.default_rng(seed)
    return [o for p in (rng.permutation(n) for _ in range(count)) for o in (p, p[::-1])]


def outer(group, g):
    """The sets of the other groups, as masks of series, and their weights."""
    sets = R.SETS[~R.SETS[:, g]]
    size = sets.sum(1)
    w = np.array([factorial(a) * factorial(R.J - 1 - a) / factorial(R.J) for a in size])
    return sets[:, group], w


def plan(group, g, exact, orders, seed):
    """The series of a group and the masks of series its parts need [set of other groups, inside, series]."""
    members = np.flatnonzero(group == g)
    others, w = outer(group, g)
    n = len(members)
    if n <= exact:
        inside = np.array(list(product((False, True), repeat=n)))
    else:
        rows = orders_of(n, orders, seed)
        inside = np.array([np.isin(np.arange(n), o[:k]) for o in rows for k in range(n + 1)])
    masks = np.repeat(others[:, None], len(inside), 1)
    masks[:, :, members] = inside
    return members, masks, w, None if n <= exact else rows


def nested_values(value, group, exact=EXACT, orders=ORDERS, seed=SEED):
    """Parts [case, series, margin] of the series, their standard errors and the values of all series off and on.

    `value` maps masks of series [set, series] to values [case, set, margin]."""
    plans = [plan(group, g, exact, orders, seed) for g in range(R.J)]
    every = np.concatenate([m.reshape(-1, len(group)) for _, m, _, _ in plans])
    one, back = np.unique(every, axis=0, return_inverse=True)
    v = value(one)
    parts, error, start = np.zeros((len(v), len(group), v.shape[2])), np.zeros((len(v), len(group), v.shape[2])), 0
    for members, masks, w, rows in plans:
        at = back.ravel()[start: (start := start + masks.shape[0] * masks.shape[1])].reshape(masks.shape[:2])
        u = np.einsum("s,nsiq->niq", w, v[:, at])  # [case, inside, margin]
        if rows is None:
            parts[:, members] = R.parts_of(u)
            continue
        n = len(members)
        u = u.reshape(len(u), len(rows), n + 1, -1)
        marginal = np.zeros((len(u), len(rows), n, u.shape[-1]))
        for i, o in enumerate(rows):
            marginal[:, i, o] = np.diff(u[:, i], axis=1)
        pairs = marginal.reshape(len(u), -1, 2, n, u.shape[-1]).mean(2)
        parts[:, members] = pairs.mean(1)
        if pairs.shape[1] > 1:
            error[:, members] = pairs.std(1, ddof=1) / np.sqrt(pairs.shape[1])
    off, on = (v[:, np.flatnonzero((one == k).all(1))[0]] for k in (False, True))
    return parts, error, off, on


def compose(x, y, take):
    """Windows [case, quarter] of one series with the pieces (level, last year, older) of `take` from `x` and the others from `y`."""
    level = (x if take[0] else y)[:, -1:]
    moves = np.diff(y, axis=1)
    last, older = slice(-QUARTERS, None), slice(None, -QUARTERS)
    for yes, at in ((take[1], last), (take[2], older)):
        if yes:
            moves[:, at] = np.diff(x, axis=1)[:, at]
    before = np.cumsum(moves[:, ::-1], 1)[:, ::-1]
    return level - np.concatenate([before, np.zeros_like(level)], 1)


def evaluate(functions, c, back, owner_s, masks, history=None):
    """Values {forecaster: [case, set, margin]} of the masks of series, as means over the past origins.

    With `history` = (series, takes), the window of that series is composed of the pieces `takes[set]`, the case's where taken."""
    n, r = len(c), len(back) // len(c)
    step, out = max(1, ROWS // (n * r)), {}
    i, k = np.repeat(np.arange(n), r), np.arange(n * r)
    for low in range(0, len(masks), step):
        some = masks[low:low + step]
        if history is None:
            got = {name: v.mean(1) for name, v in R.set_values(functions, c, back, owner_s, sets=some).items()}
        else:
            s, takes = history
            far, near = c[i], back[k]
            whole = []
            for mask, take in zip(some, takes[low:low + step]):
                x = R.mix(far, near, np.tile(mask, (n * r, 1)), owner_s)
                h = x.history.copy()
                h[:, :, s] = compose(far.history[:, :, s], near.history[:, :, s], take)
                whole.append(x.with_inputs(h, x.inputs))
            joined = type(c)(*(np.concatenate([getattr(x, f) for x in whole]) for f in c.__dataclass_fields__))
            got = {name: v.reshape(len(some), n, r, -1).mean(2).swapaxes(0, 1) for name, v in functions(joined).items()}
        for name, v in got.items():
            out.setdefault(name, []).append(v)
    return {name: np.concatenate(v, 1) for name, v in out.items()}


def pieces_of(functions, c, back, owner_s, group, series, sets):
    """Pieces [case, piece, margin] of the history `series`, by forecaster; `sets` holds the values with that series all off and on."""
    others, w = outer(group, series)
    takes = np.array(list(product((False, True), repeat=len(PIECES))))
    inner = takes[1:-1]  # none and all of the pieces are the sets of series, already calculated
    masks = np.repeat(others, len(inner), 0)
    got = evaluate(functions, c, back, owner_s, masks, (series, np.tile(inner, (len(others), 1))))
    off, on = sets(others), sets(others | (np.arange(len(group)) == series))
    out = {}
    for name, v in got.items():
        table = np.concatenate([off[name][:, :, None], v.reshape(len(v), len(others), len(inner), -1), on[name][:, :, None]], 2)
        out[name] = R.parts_of(np.einsum("s,nstq->ntq", w, table))
    return out


def placed(total, shape):
    """Parts `total` [case, series, margin] spread over the quarters as `shape` [case, series, quarter, margin], completed in proportion to its size."""
    size = np.abs(shape)
    whole = size.sum(2, keepdims=True)
    share = np.where(whole > 0, size / np.where(whole > 0, whole, 1), 1 / shape.shape[2])
    return shape + (total[:, :, None] - shape.sum(2, keepdims=True)) * share


def quarter_move(high, low, j):
    """One quarterly change of one history moved alone; the changes are the players of `path_steps`."""
    series, quarter = divmod(j, QUARTERS)
    s = low.history.shape[1] - QUARTERS + quarter  # position of the quarter the change ends in
    d = (high.history[:, s, series] - high.history[:, s - 1, series]) - (low.history[:, s, series] - low.history[:, s - 1, series])
    first, last = low.history.copy(), high.history.copy()
    first[:, :s, series] -= d[:, None]
    last[:, :s, series] += d[:, None]
    return low.with_inputs(first, low.inputs), high.with_inputs(last, high.inputs)


def network_path(models, c, back, owner_s, group, j):
    """Path parts of the network: [case, series, margin] and of the quarterly changes [case, history, quarter, margin]."""
    from .forecaster import P, U

    steps = [0, 0]

    def each(q, a, b, g):
        # the slope of a change is minus the sum of the slopes of the quarters before it
        slope = -np.cumsum(g[0].numpy(), 1)[:, -QUARTERS - 1:-1]
        move = np.diff((a[0] - b[0]).numpy(), axis=1)[:, -QUARTERS:]
        steps[q] = steps[q] + move * slope / R.STEPS

    function = lambda k: R.network_of(models[k]["attention"], j)
    series = R.path_network(function(U), function(P), c, back, owner_s, players=len(group), each=each)
    quarters = np.stack(steps, -1)  # case and past origin, quarter, history, margin
    quarters = quarters.reshape(len(c), -1, *quarters.shape[1:]).mean(1).swapaxes(1, 2)
    return series, quarters


def explain(models, c, back, owner, horizon=1, exact=EXACT, orders=ORDERS, seed=SEED):
    """Series, pieces and quarters of a set of cases with the same number of past origins. `models` is {rate: {member: model}} for U and P.

    `phi`, `pieces` and `dated` are by forecaster (the mean and the members) with the margin last; `psi` and `psi quarters` by member."""
    j, back = horizon - 1, R.without_lost(c, back)
    functions, change = R.functions_of(models, j)
    owner_s, group = players(owner)
    seen = {}

    def values(masks):
        """Values of the masks of series, each one calculated once."""
        new = [m for m in masks if m.tobytes() not in seen]
        if new:
            got = evaluate(functions, c, back, owner_s, np.array(new))
            for i, m in enumerate(new):
                seen[m.tobytes()] = {name: v[:, i] for name, v in got.items()}
        return {name: np.stack([seen[m.tobytes()][name] for m in masks], 1) for name in FORECASTERS}

    plans = [plan(group, g, exact, orders, seed)[1].reshape(-1, len(group)) for g in range(R.J)]
    values(np.unique(np.concatenate(plans), axis=0))
    phi, error, base, value = {}, {}, {}, {}
    for name in FORECASTERS:
        phi[name], error[name], base[name], value[name] = nested_values(lambda m: values(m)[name], group, exact, orders, seed)
    pieces = [pieces_of(functions, c, back, owner_s, group, s, values) for s in range(R.HISTORIES)]
    pieces = {name: np.stack([p[name] for p in pieces], 1) for name in FORECASTERS}

    trees = lambda x: R.forecast_margins(x.history, *change("trees", x))
    psi = {"trees": R.path_steps(trees, c, back, owner_s, players=len(group))}
    moved = R.path_steps(trees, c, back, owner_s, players=R.HISTORIES * QUARTERS, move=quarter_move)
    psi_quarters = {"trees": moved.reshape(len(c), R.HISTORIES, QUARTERS, -1)}
    psi["attention"], psi_quarters["attention"] = network_path(models, c, back, owner_s, group, j)

    paths = psi_quarters | {"mean": (psi_quarters["trees"] + psi_quarters["attention"]) / 2}
    dated = {name: placed(pieces[name][:, :, PIECES.index("last year")], paths[name]) for name in FORECASTERS}
    four = [phi["trees"], phi["attention"], psi["trees"], psi["attention"]]
    return {"phi": phi, "error": error["mean"], "pieces": pieces, "dated": dated, "psi": psi, "psi quarters": psi_quarters,
            "base": base["mean"], "value": value["mean"], "confirmed": R.confirmed(*four), "confirmed whole": R.confirmed(*(a.sum(-1) for a in four)),
            "sets": len(seen)}
