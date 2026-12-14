"""Exact evaluation integrates all moves, belief lines, and uniformly drawn secrets."""
from functools import lru_cache

import numpy as np

from .worlds import CASES, START, LINES, catalogue, observe, support


def evaluate(agent):
    states = catalogue()
    prediction = dict(zip(states, agent.forward(states)[0]))
    results = {}
    for t, case in enumerate(CASES):
        @lru_cache(None)
        def visit(secret, h):
            joint = prediction[t, h]
            p = joint.sum(axis=0)
            truth = support(t, h)  # diagnostics only
            metrics = np.array([p[4+secret], p[:4].sum(),
                                p[4:].sum() if truth.bit_count() > 1 else 0.,
                                joint[truth-1].sum(), 1.,
                                joint[[i for i,b in enumerate(LINES) if int(b).bit_count()>1], 4:].sum()])
            for a in range(4):
                if p[a] > 0:
                    metrics += p[a] * visit(secret, observe(t, secret, h, a))
            return metrics

        results[case.name] = np.mean([visit(s, START) for s in range(4)], axis=0)
    results["Overall"] = np.mean(list(results.values()), axis=0)
    return {name: dict(accuracy=float(acc), probes=float(probes), early=float(early),
                       exact_line=float(correct / turns), multi_commit=float(multi))
            for name, (acc, probes, early, correct, turns, multi) in results.items()}
