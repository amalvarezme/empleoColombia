"""Models of E6: the three table models that smooth the rates of the groups, and the network member with group series and gates.

A table model reads cells of people (persons with the same characteristics, city and quarter, with their weighted number in each
state), which is the same weighted likelihood as one row for each person. Boosted trees take the settings of the trees of PTAH,
TabNet those of its library. The transformer for tables is a compact one written here after Gorishniy et al. (2106.11959): the
package of its authors is not installed. torch, sklearn and pytorch_tabnet are read only by the model that needs them."""
import numpy as np
from so3_baselines.panel import WINDOW

FEATURES = ("city", "sex", "age", "edu", "higher", "stratum", "season", "time")
SIZES = (23, 2, 3, 5, 2, 7, 4)  # categories of all features but `time`, which is a number
STATES = 3  # employed, unemployed, out of the labor force
STEPS = 1500  # gradient steps of each fit of a network: the same cost for a short and a long history
BATCH, SEED = 1024, 1701


class Trees:
    """One row for each cell and state, with the weighted number of persons as its weight."""

    def __init__(self, x, counts):
        from City_Margins.forecaster import TREES
        from sklearn.ensemble import HistGradientBoostingClassifier

        row, state = np.nonzero(counts)
        settings = TREES | {"loss": "log_loss", "categorical_features": list(range(len(SIZES)))}
        self.model = HistGradientBoostingClassifier(**settings).fit(x[row], state, sample_weight=counts[row, state])

    def __call__(self, x):
        out = np.zeros((len(x), STATES))
        out[:, self.model.classes_] = self.model.predict_proba(x)
        return out


def rows_of(x, counts):
    """(features, state, weight) with the time divided by ten years."""
    row, state = np.nonzero(counts)
    z = x[row].astype("float32")
    z[:, -1] /= 40
    return z, state, counts[row, state]


class TabNet:
    """TabNet of pytorch_tabnet (Arik and Pfister, 1908.07442) with its default sizes. Its `weights` draw cells in proportion to
    their weight, so an epoch is a sample of persons."""

    def __init__(self, x, counts):
        import torch
        from pytorch_tabnet.tab_model import TabNetClassifier

        torch.manual_seed(SEED)
        z, state, w = rows_of(x, counts)
        missing = [k for k in range(STATES) if not (state == k).any()]
        z, state, w = np.vstack([z, z[:len(missing)]]), np.r_[state, missing].astype(int), np.r_[w, np.zeros(len(missing))]
        size = min(BATCH, len(z))
        self.model = TabNetClassifier(cat_idxs=list(range(len(SIZES))), cat_dims=list(SIZES), cat_emb_dim=4, seed=SEED, verbose=0, device_name="cpu")
        epochs = int(np.ceil(STEPS / max(1, len(z) // size)))
        self.model.fit(z, state, max_epochs=epochs, patience=0, batch_size=size, virtual_batch_size=min(128, size), weights=w / w.sum(),
                       drop_last=len(z) > size, compute_importance=False)

    def __call__(self, x):
        z = x.astype("float32").copy()
        z[:, -1] /= 40
        return self.model.predict_proba(z)


class Transformer:
    """One token for each feature and one that is read at the end; weighted cross-entropy over cells."""

    WIDTH, HEADS, BLOCKS, RATE = 32, 4, 2, 1e-3

    def __init__(self, x, counts):
        import torch
        from torch import nn

        torch.manual_seed(SEED)
        torch.set_num_threads(1)
        width = self.WIDTH

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.categories = nn.ModuleList([nn.Embedding(n, width) for n in SIZES])
                self.number = nn.Linear(1, width)
                self.read = nn.Parameter(.02 * torch.randn(width))
                layer = nn.TransformerEncoderLayer(width, Transformer.HEADS, 2 * width, .1, batch_first=True, norm_first=True)
                self.blocks = nn.TransformerEncoder(layer, Transformer.BLOCKS, enable_nested_tensor=False)
                self.head = nn.Linear(width, STATES)

            def forward(self, c, t):
                tokens = [e(c[:, i]) for i, e in enumerate(self.categories)] + [self.number(t)]
                return self.head(self.blocks(torch.stack([self.read.expand(len(c), -1), *tokens], 1))[:, 0])

        z, state, w = rows_of(x, counts)
        self.net = Net()
        step = torch.optim.AdamW(self.net.parameters(), lr=self.RATE, weight_decay=1e-5)
        c, t = torch.as_tensor(z[:, :-1], dtype=torch.long), torch.as_tensor(z[:, -1:])
        y, w = torch.as_tensor(state), torch.as_tensor(w / w.mean(), dtype=torch.float32)
        size, order, at = min(BATCH, len(y)), torch.randperm(len(y)), 0
        for _ in range(STEPS):
            if at + size > len(y):
                order, at = torch.randperm(len(y)), 0
            b, at = order[at:at + size], at + size
            loss = (nn.functional.cross_entropy(self.net(c[b], t[b]), y[b], reduction="none") * w[b]).sum() / w[b].sum()
            step.zero_grad()
            loss.backward()
            step.step()
        self.net.eval()

    def __call__(self, x):
        import torch

        c, t = torch.as_tensor(x[:, :-1], dtype=torch.long), torch.as_tensor(x[:, -1:] / 40, dtype=torch.float32)
        with torch.no_grad():
            return torch.cat([self.net(c[i:i + 8192], t[i:i + 8192]).double().softmax(1) for i in range(0, len(x), 8192)]).numpy()

    def categories(self):
        """Learned vector of each category, by feature."""
        return {name: e.weight.detach().numpy() for name, e in zip(FEATURES, self.net.categories)}


MODELS = {"trees": Trees, "tabnet": TabNet, "transformer": Transformer}


def cells(persons, first):
    """Persons to cells: features [cell, feature], weighted persons [cell, state] and number of persons [cell]."""
    columns = [persons[k] for k in FEATURES[:-2]] + [persons["t"] % 4, persons["t"] - first]
    x, at = np.unique(np.stack(columns, 1), axis=0, return_inverse=True)
    at = at.ravel()
    counts = np.bincount(at * STATES + persons["state"], persons["w"], len(x) * STATES).reshape(len(x), STATES)
    return x, counts, np.bincount(at, minlength=len(x))


def one_quarter(x, counts, number, following, step, cities, name, keep):
    """Model of the quarter `step` fitted with the cells up to it; its smoothed sums [city, group, state], the loss and the confusion
    matrix of the persons of the next quarter. Weights are divided by their mean, so that the penalties keep their size."""
    past = x[:, -1] <= step
    model = MODELS[name](x[past], counts[past] * (number[past].sum() / counts[past].sum()))
    now = x[:, -1] == step
    weight = counts[now].sum(1)
    group = x[now, 1] * 6 + x[now, 2] * 2 + x[now, 4]
    sums = np.zeros((cities, 12, STATES))
    np.add.at(sums, (x[now, 0], group), weight[:, None] * model(x[now]))
    loss, confusion = np.nan, np.full((STATES, STATES), np.nan)
    if following:
        then = x[x[:, -1] == step + 1].copy()
        seen = counts[x[:, -1] == step + 1]
        then[:, -1] = step  # the model knows no later quarter; the season is that of the quarter that comes
        p = model(then)
        loss = float(-(seen * np.log(p.clip(1e-12))).sum() / seen.sum())
        confusion = np.zeros((STATES, STATES))
        np.add.at(confusion.T, p.argmax(1), seen)  # [observed, predicted]
    learned = model.categories() if keep and hasattr(model, "categories") else None
    return sums, loss, confusion, learned


def smooth(persons, first, quarters, cities, name, workers=2, map_until=None):
    """Smoothed sums [quarter, city, group, state] with one model for each quarter. `map_until`: the categories learned by the model of
    that quarter are kept for the map."""
    from joblib import Parallel, delayed

    x, counts, number = cells(persons, first)
    done = Parallel(workers)(delayed(one_quarter)(x[x[:, -1] <= k + 1], counts[x[:, -1] <= k + 1], number[x[:, -1] <= k + 1], k < quarters - 1,
                                                  k, cities, name, first + k == map_until) for k in range(quarters))
    out = {"sums": np.stack([d[0] for d in done]), "log loss": np.array([d[1] for d in done]), "confusion": np.stack([d[2] for d in done])}
    for d in done:
        out |= {f"category {k}": v for k, v in (d[3] or {}).items()}
    return out


# ---------------------------------------------------------------- network member of the forecaster

def _nets():
    """The classes need torch, which is read here and not with the module."""
    import torch
    from City_Margins import forecaster as F
    from torch import nn

    class Tokens(nn.Module):
        """Takes the place of the token of each input: one for each scalar input, one for each group series (its window), and none for
        the context, which only opens or closes the gates of those tokens, as in the Temporal Fusion Transformer (1912.09363)."""

        def __init__(self, scalars, series, context):
            super().__init__()
            self.scalars, self.series, self.context = scalars, series, context
            self.value = nn.Linear(2, F.WIDTH)
            self.window = nn.Linear(2 * WINDOW, F.WIDTH) if series else None
            if context:
                self.gate = nn.Sequential(nn.Linear(2 * context, F.WIDTH), nn.ELU(), nn.Linear(F.WIDTH, scalars + series))
                nn.init.zeros_(self.gate[-1].weight)
                nn.init.zeros_(self.gate[-1].bias)

        def forward(self, x):
            """`x` [case, column, (value, kept)]."""
            n, s = len(x), self.scalars
            out = self.value(x[:, :s])
            if self.series:
                out = torch.cat([out, self.window(x[:, s:s + self.series * WINDOW].reshape(n, self.series, 2 * WINDOW))], 1)
            if self.context:
                out = out * 2 * torch.sigmoid(self.gate(x[:, -self.context:].reshape(n, -1)))[..., None]
            return out

    class GatedNet(F.Net):
        def __init__(self, rate, inputs, cities, regions, flags, series=0, context=0):
            super().__init__(rate, inputs, cities, regions, flags)
            scalars = inputs - series * WINDOW - context
            self.value = Tokens(scalars, series, context)
            self.name = nn.Parameter(.02 * torch.randn(2 + scalars + series, F.WIDTH))

    return Tokens, GatedNet


def __getattr__(name):
    if name in ("Tokens", "GatedNet"):
        Tokens, GatedNet = _nets()
        globals().update(Tokens=Tokens, GatedNet=GatedNet)
        return globals()[name]
    raise AttributeError(name)
