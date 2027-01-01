"""Networks of one design trained in one computation, for a graphics card. On a processor it gains nothing (measured on 29 December 2026).

Each network keeps its own start, order of the cases, hidden series, dropout, clipping and number of epochs, as if it were alone.
It is AdamW written over a first axis that counts the networks; the design and the settings are those of the caller."""
import copy
from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.func import functional_call, grad_and_value, stack_module_state, vmap

BETAS, EPSILON = (.9, .999), 1e-8


class Recurrent(torch.nn.GRU):
    """The recurrent layer of torch, written step by step while networks are trained together, because `vmap` has no rule for it."""

    together = False

    def forward(self, z):
        if not self.together:
            return super().forward(z)
        h, out = z.new_zeros(len(z), self.hidden_size), []
        for x in z.unbind(1):
            r, u, n = (x @ self.weight_ih_l0.T + self.bias_ih_l0).chunk(3, 1)
            a, b, c = (h @ self.weight_hh_l0.T + self.bias_hh_l0).chunk(3, 1)
            r, u = torch.sigmoid(r + a), torch.sigmoid(u + b)
            h = (1 - u) * torch.tanh(n + r * c) + u * h
            out.append(h)
        return torch.stack(out, 1), h[None]


@contextmanager
def in_parts():
    """Attention calculated by its own operations: `vmap` goes network by network over the joint ones, and that loses the gain."""
    fast = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)


def mode(net, train):
    """A copy without values, used only for its design."""
    out = copy.deepcopy(net).to("meta").train(train)
    for m in out.modules():
        if isinstance(m, Recurrent):
            m.together = True
    return out


class Group:
    def __init__(self, nets, rate, decay, clip=None, device="cpu"):
        self.design, self.rate, self.decay, self.clip = nets, rate, decay, clip
        stacked, self.fixed = stack_module_state(nets)
        self.values = {k: v.detach().to(device) for k, v in stacked.items()}
        self.fixed = {k: v.to(device) for k, v in self.fixed.items()}
        self.first, self.second = ({k: torch.zeros_like(v) for k, v in self.values.items()} for _ in range(2))
        self.steps = torch.zeros(len(nets), device=device)
        self.live, (self.learner, self.reader) = list(range(len(nets))), (mode(nets[0], k) for k in (True, False))

    def step(self, loss, *data):
        """One step. `loss(net, *data of one network)` gives what is lowered, and the loss to report with the weight behind it, or only that weight
        when both losses are the same. `net.still` is the same network without dropout. A network without weight does not move."""
        def one(values, fixed, *d):
            net, still = (lambda *a, _design=design, **k: functional_call(_design, (values, fixed), a, k) for design in (self.learner, self.reader))
            net.still = still
            return loss(net, *d)

        with in_parts():
            g, (value, aux) = vmap(grad_and_value(one, has_aux=True), randomness="different")(self.values, self.fixed, *data)
        value, weight = aux if isinstance(aux, tuple) else (value, aux)
        ok = weight > 0
        self.steps += ok
        size = torch.sqrt(sum(v.flatten(1).square().sum(1) for v in g.values()))
        shrink = torch.ones_like(size) if self.clip is None else (self.clip / (size + 1e-6)).clamp(max=1.)
        a, b = (1 - k ** self.steps.clamp(min=1).double() for k in BETAS)
        for k, v in g.items():
            wide = lambda t: t.to(v.dtype).view(-1, *[1] * (v.dim() - 1))
            v, on = torch.nan_to_num(v) * wide(shrink.nan_to_num()), wide(ok)
            self.values[k].mul_(1 - on * self.rate * self.decay)
            self.first[k].add_(on * (1 - BETAS[0]) * (v - self.first[k]))
            self.second[k].add_(on * (1 - BETAS[1]) * (v * v - self.second[k]))
            self.values[k].sub_(on * wide(self.rate / a) * self.first[k] / (self.second[k].sqrt() / wide(b.sqrt()) + EPSILON))
        return value.detach(), weight.detach()

    @torch.no_grad()
    def read(self, score, *data):
        """`score(net, *data of one network)` for each network, without dropout."""
        with in_parts():
            return vmap(lambda v, f, *d: score(lambda *a, **k: functional_call(self.reader, (v, f), a, k), *d))(self.values, self.fixed, *data)

    def retire(self, done):
        """Writes the networks in the positions `done` in their own modules and leaves the others in training."""
        for i in done:
            net = self.design[self.live[i]]
            net.load_state_dict({k: v[i].cpu() for k, v in {**self.values, **self.fixed}.items()})
            net.eval()
        keep = [i for i in range(len(self.live)) if i not in set(done)]
        at = torch.tensor(keep, dtype=torch.long, device=self.steps.device)
        self.values, self.fixed, self.first, self.second = ({k: v[at] for k, v in d.items()} for d in (self.values, self.fixed, self.first, self.second))
        self.steps, self.live = self.steps[at], [self.live[i] for i in keep]
        return keep


def generators(seeds, make):
    """A network for each seed and the source of its later draws, both as when it is trained alone."""
    nets, sources = [], []
    for s in seeds:
        torch.manual_seed(s)
        nets.append(make())
        g = torch.Generator()
        g.set_state(torch.get_rng_state())
        sources.append(g)
    torch.manual_seed(seeds[0])  # dropout on this device
    return nets, sources
