"""Exact finite-horizon planner and turn rewards. Never called by the agent."""
from functools import lru_cache
from math import log

import numpy as np

from .worlds import ALL, CASES, LINES, available, support

DISCOUNT, TEMPERATURE, FLOOR = .88, .10, -200.


def indices(mask):
    return [i for i in range(4) if mask & (1 << i)]


def softmax(x):
    weights = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


@lru_cache(None)
def values(task, possible, unused):
    """Equation 3 with Bayes-optimal answer accuracy and the full remaining horizon."""
    q = np.full(8, -np.inf)
    n = possible.bit_count()
    for i in indices(possible):
        q[4+i] = -log(n)
    for p in indices(unused):
        yes = CASES[task].positive[p] & possible
        q[p] = log(DISCOUNT) + sum(
            outcome.bit_count() / n * max(values(task, outcome, unused ^ (1 << p)))
            for outcome in (yes, possible ^ yes) if outcome
        )
    return q


@lru_cache(None)
def policy(task, possible, unused):
    """Separate the stop decision from the two conditional choices, equation 4."""
    q = values(task, possible, unused)
    probs = np.zeros(8)
    stop = 1.
    if unused and possible.bit_count() > 1:
        stop = 1 / (1 + np.exp((q[:4].max() - q[4:].max()) / TEMPERATURE))
        probs[:4] = (1 - stop) * softmax(q[:4] / TEMPERATURE)
    probs[4:] = stop * softmax(q[4:] / TEMPERATURE)
    return probs


@lru_cache(None)
def rewards(task, history, score_line):
    """Return [15 statements, 8 actions]. No future result or secret is an input."""
    truth, unused = support(task, history), available(history)
    logp = np.log(np.maximum(policy(task, truth, unused), np.exp(FLOOR)))
    result = np.tile(logp, (ALL, 1))
    if score_line:
        for row, mask in enumerate(LINES.tolist()):
            guessed = policy(task, mask, unused)
            best = np.isclose(guessed, guessed.max(), rtol=1e-10, atol=1e-12)
            decision = logp[best].mean()
            coverage = (truth & mask).bit_count() / truth.bit_count()
            size = mask.bit_count()
            score = -coverage * log(size) - 50 * (1 - coverage)
            excess = -50 * (mask & ~truth).bit_count() / size
            result[row] += decision + .1 * (score + excess)
    return result
