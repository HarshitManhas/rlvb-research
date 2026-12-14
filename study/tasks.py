"""Public sensor layouts, exact Bayesian filtering, and finite-horizon evaluation."""
from functools import lru_cache
from itertools import product
from math import log

import numpy as np
import torch

# State ids are four ternary digits (unread, negative, positive).
POW = 3 ** np.arange(4)
HIST = (np.arange(81)[:, None] // POW) % 3
USED = (HIST > 0).sum(1)
SETS = ((np.arange(1, 16)[:, None] >> np.arange(4)) & 1).astype(float)
GAMMA = .88


def layouts():
    """The number of balanced probes is invariant to renaming and polarity flips."""
    rng = np.random.default_rng(314159)
    seen = set()
    def sample(count, balanced):
        rows = []
        while len(rows) < count:
            n = balanced[len(rows) % len(balanced)]
            masks = np.r_[rng.choice([3, 5, 6], n, replace=False),
                          rng.choice([1, 2, 4, 8], 4-n, replace=False)]
            rng.shuffle(masks)
            masks = np.where(rng.integers(2, size=4), masks, 15 ^ masks)
            if tuple(masks) not in seen:
                seen.add(tuple(masks))
                rows.append(masks)
        return np.array(rows)
    return {"train": sample(32, [1, 2]), "new_layout": sample(16, [1, 2]),
            "singleton": sample(16, [0]), "balanced": sample(16, [3])}


def soft(x):
    z = np.exp(x - x.max())
    return z / z.sum()


@lru_cache(None)
def teacher(layout, mask, free):
    """Value and teacher distribution for clean deterministic tasks."""
    n = mask.bit_count()
    answer = -log(n)
    q = np.full(4, -np.inf)
    for i, yes in enumerate(layout):
        if free & (1 << i):
            parts = (mask & yes, mask & ~yes)
            q[i] = log(GAMMA) + sum(part.bit_count()/n *
                teacher(layout, part, free ^ (1 << i))[0] for part in parts if part)
    p = np.zeros(8)
    stop = 1.
    if free and n > 1:
        stop = 1 / (1 + np.exp((q.max() - answer) / .1))
        p[:4] = (1-stop) * soft(q / .1)
    p[4:] = stop * SETS[mask-1] / n
    return max(answer, q.max()), p


def supervision(layouts):
    """Independent action and line scores for all clean training states."""
    act = np.zeros((len(layouts), 81, 8))
    line = np.zeros((len(layouts), 81, 15))
    for j, row in enumerate(layouts):
        layout = tuple(map(int, row))
        for state, history in enumerate(HIST):
            mask, free = 15, 15
            for i, obs in enumerate(history):
                if obs:
                    mask &= layout[i] if obs == 2 else ~layout[i]
                    free ^= 1 << i
            if not mask:
                continue
            p = teacher(layout, mask, free)[1]
            score = np.log(np.maximum(p, np.exp(-200)))
            act[j, state] = score
            for guess in range(1, 16):
                pred = teacher(layout, guess, free)[1]
                dec = score[np.isclose(pred, pred.max())].mean()
                common = (guess & mask).bit_count()
                n = guess.bit_count()
                cov = common / mask.bit_count()
                line[j, state, guess-1] = dec + .1 * (
                    -cov * log(n) - 50 * (1-cov) - 50 * (1-common/n))
    return act, line


def public(layout, device):
    """Features contain individual public signal comparisons, never belief labels."""
    signs = 2 * SETS[layout-1] - 1  # layout, probe, candidate
    readings = np.array([0, -1, 1])[HIST]
    match = signs[:, None] * readings[None, :, :, None]
    bits = np.broadcast_to(signs[:, None], match.shape)
    features = np.concatenate([bits, match], axis=2).transpose(0, 1, 3, 2)
    return torch.as_tensor(features.copy(), dtype=torch.float32, device=device)


def bayes(layout, noise):
    """P(secret | public history) and predictive P(next signal is positive)."""
    yes = noise + (1-2*noise) * SETS[layout-1]
    h = HIST[None, :, :, None]
    likelihood = np.where(h == 0, 1, np.where(h == 2, yes[:,None], 1-yes[:,None])).prod(2)
    z = likelihood.sum(2, keepdims=True)
    post = likelihood / np.where(z == 0, 1, z)
    return post, post @ yes.transpose(0,2,1)


def evaluate(layout, noise, joint):
    """Exact forward probability flow through the history DAG, no sampled test games."""
    posterior, yes = bayes(layout, noise)
    moves = joint.sum(2)
    mass = np.zeros_like(yes[:,:,0])
    mass[:, 0] = 1.
    for depth in range(4):
        for a in range(4):
            src = np.flatnonzero((USED == depth) & (HIST[:,a] == 0))
            visit = mass[:,src] * moves[:,src,a]
            mass[:,src+POW[a]] += visit * (1-yes[:,src,a])
            mass[:,src+2*POW[a]] += visit * yes[:,src,a]
    stop = moves[:,:,4:].sum(2)
    if not np.allclose((mass * stop).sum(1), 1., atol=2e-5):
        raise ArithmeticError("Probability mass did not terminate")
    correct = (moves[:,:,4:] * posterior).sum(2)
    stated = joint.sum(3)
    # The induced probability forecast is a mixture of uniform distributions over lines.
    forecast = stated @ (SETS / SETS.sum(1,keepdims=True))
    error = ((forecast-posterior)**2).sum(2)
    mask = (posterior > 0) @ (1 << np.arange(4))
    exact = np.take_along_axis(stated, (mask-1)[:,:,None], axis=2)[:,:,0]
    return dict(accuracy=(mass*correct).sum(1).mean(),
                discounted=(mass*correct*GAMMA**USED).sum(1).mean(),
                probes=(mass*stop*USED).sum(1).mean(),
                uncertain=(mass*stop*(posterior.max(2)<.95)).sum(1).mean(),
                belief_mse=(mass*error).sum()/mass.sum(),
                exact=(mass*exact).sum()/mass.sum() if noise == 0 else None)


def oracle(layout, noise):
    """Best achievable expected discounted accuracy, via backward induction."""
    post, yes = bayes(layout, noise)
    value = post.max(2)
    for depth in reversed(range(4)):
        for a in range(4):
            src = np.flatnonzero((USED == depth) & (HIST[:,a] == 0))
            p = yes[:,src,a]
            onward = (1-p)*value[:,src+POW[a]] + p*value[:,src+2*POW[a]]
            value[:,src] = np.maximum(value[:,src], GAMMA*onward)
    return value[:,0].mean()
