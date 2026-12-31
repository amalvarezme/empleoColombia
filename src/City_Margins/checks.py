"""Checks of the explanation in protocol v05 (E3): reliance and stability. They read the stored values of the sets and train nothing.

`values` is [case, past origin, set, margin], with the sets in the order of `reasons.SETS`."""
from itertools import combinations

import numpy as np

from .reasons import J, SETS, SURVEY, parts_of

__provenance__ = {
    "revision": "research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r09.md",
    "sections": ["The explanation, layer by layer"],
    "equations": ["7", "8"],
    "invariants": ["deletion_ratio_of_an_additive_function", "same_origins_keep_every_leader"],
}


def deletion(values, k=1, first=0):
    """Absolute change of each margin when its `k` blocks with the largest parts return to the past origins, and its mean over every other choice of `k`.

    Both are [case, margin], as in the first study. Only the blocks from `first` on are ranked and compared."""
    v = values.mean(1)
    phi = np.abs(parts_of(v))
    choices = list(combinations(range(first, J), k))
    code = 1 << np.arange(J)[::-1]
    change = np.stack([np.abs(v[:, -1] - v[:, len(SETS) - 1 - code[list(s)].sum()]) for s in choices], 1)
    top = np.sort(np.argsort(-phi[:, first:], axis=1, kind="stable")[:, :k] + first, 1)  # [case, k, margin]
    pick = (np.array(choices)[None, :, :, None] == top[:, None]).all(2).argmax(1)
    lead = np.take_along_axis(change, pick[:, None], 1)[:, 0]
    return lead, (change.sum(1) - lead) / (len(choices) - 1)


def leader(phi):
    """Block with the largest part among those that may lead a reason, by case and margin."""
    return np.abs(phi[:, SURVEY:]).argmax(1) + SURVEY


def same_leader(values):
    """Whether the leading block with all the past origins is also the leading one with each of them alone: [case, past origin, margin]."""
    whole = leader(parts_of(values.mean(1)))
    return np.stack([leader(parts_of(values[:, r])) == whole for r in range(values.shape[1])], 1)


def cosine(phi):
    """Mean cosine between the parts of each pair of repetitions, by case and margin. `phi` is [repetition, case, block, margin]."""
    unit = phi / np.linalg.norm(phi, axis=2, keepdims=True)
    return np.mean([(unit[a] * unit[b]).sum(1) for a, b in combinations(range(len(phi)), 2)], 0)
