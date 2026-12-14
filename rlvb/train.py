"""Collect on-policy histories, sample alternatives, then update a frozen phase batch."""
import numpy as np

from .evaluate import evaluate
from .model import Adam, Agent, normalize
from .teacher import policy, rewards
from .worlds import CASES, START, available, catalogue, observe, support


def credit(scores, method):
    if method == "em":
        return normalize(scores)  # EM temperature 1
    if method != "grpo" or scores.shape[1] < 2:
        raise ValueError("Use em or grpo with at least two samples")
    # Limit the influence of zero-probability moves, then subtract the other turns' mean.
    scores = np.maximum(scores, scores.max(axis=1, keepdims=True) - 20)
    n = scores.shape[1]
    return (scores - scores.mean(axis=1, keepdims=True)) * n / (n-1)


def collect(states, prior, rng, episodes, mix):
    lookup = {s: i for i, s in enumerate(states)}
    moves = prior.sum(axis=1)
    rows = []
    for _ in range(episodes):
        task = int(rng.integers(len(CASES)))
        secret = int(rng.integers(4))
        h = START
        while True:
            i = lookup[task, h]
            rows.append(i)
            p = moves[i]
            if rng.random() < mix:
                p = policy(task, support(task, h), available(h))
            a = int(rng.choice(8, p=p))
            if a >= 4:
                break
            h = observe(task, secret, h, a)
    return np.array(rows)


def clipped_weights(credit_values, ratio, clip=.2):
    """Derivative multiplier for PPO's clipped surrogate w.r.t. joint log probability."""
    blocked = ((credit_values > 0) & (ratio > 1 + clip)) | (
        (credit_values < 0) & (ratio < 1 - clip))
    return np.where(blocked, 0, credit_values * ratio)


def divergence(old, new):
    return (old * np.log(old.clip(1e-300) / new.clip(1e-300))).sum(axis=(1, 2))


def fit(method, seed=7, phases=80, episodes=144, samples=24, kl_limit=.05):
    if min(phases, episodes) < 1 or samples < 2 or method not in ("grpo", "em"):
        raise ValueError("Choose grpo/em, positive phases and episodes, and samples >= 2")
    rng = np.random.default_rng(seed + 1)
    model = Agent(seed)
    opt = Adam(model.params)
    states = catalogue()
    table = np.stack([rewards(*state, method == "em") for state in states])
    log = [dict(phase=0, **evaluate(model)["Overall"])]
    for phase in range(phases):
        old = model.forward(states)[0]
        rows = collect(states, old, rng, episodes, .5 * .97**phase)
        # Draw a group of complete (statement, move) pairs at every visited history.
        cdf = old.reshape(len(states), -1).cumsum(axis=1)
        cdf[:, -1] = 1.
        turns = np.stack([np.searchsorted(cdf[i], rng.random(samples)) for i in rows])
        idx = (rows[:, None], turns // 8, turns % 8)
        scores = table[idx]
        w = credit(scores, method)
        for step in range(4):
            joint, cache = model.forward(states)
            multiplier = w
            if method == "grpo":
                multiplier = clipped_weights(w, joint[idx] / old[idx]) / samples
            # Aggregate repeated draws only after computing group-specific credit.
            coeff = np.zeros_like(joint)
            np.add.at(coeff, idx, multiplier / len(rows))
            opt.ascend(model.params, model.gradients(cache, coeff))
            kl = float(divergence(old, model.forward(states)[0])[rows].mean())
            if kl > kl_limit:
                break
        log.append(dict(phase=phase + 1, histories=len(rows), steps=step+1,
                        kl=kl, reward=float(scores.mean())))
        if (phase + 1) % 5 == 0 or phase == phases - 1:
            log[-1].update(evaluate(model)["Overall"])
    return model, log
