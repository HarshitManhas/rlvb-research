"""A public signal catalogue, observations, and a separate hidden-world simulator."""
from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    suspects: tuple[str, ...]
    tests: tuple[str, ...]
    # Each integer encodes the set of suspects that would return a positive signal.
    positive: tuple[int, ...]


CASES = (
    Case("Midnight radio", "Which station sent the transmission?",
         ("Aurora", "Birch", "Cobalt", "Delta"),
         ("Short wave", "Pulse pair", "High pitch", "Echo"),
         (0b0011, 0b0101, 0b1001, 0b1000)),
    Case("Lost parcel", "Where did the sorting line send the parcel?",
         ("Arches", "Brook", "Cliff", "Dunes"),
         ("North belt", "Blue gate", "Fast lane", "Lift used"),
         (0b0111, 0b0110, 0b0010, 0b1001)),
    Case("Greenhouse", "Which room has the open skylight?",
         ("Atrium", "Bamboo", "Citrus", "Dahlia"),
         ("West draft", "Wet sill", "Cool floor", "Loose latch"),
         (0b0100, 0b0001, 0b1000, 0b0010)),
)
ALL = 15
LINES = np.arange(1, ALL + 1)
START = (0, 0, 0, 0)  # zero is unread, +1 is yes, -1 is no
WIDTH = len(CASES) * 9


def observe(task, secret, history, probe):
    """Only the simulator sees the secret. A probe can be used once."""
    if not 0 <= secret < 4 or not 0 <= probe < 4 or history[probe]:
        raise ValueError("Invalid secret or unavailable probe")
    sign = 1 if CASES[task].positive[probe] & (1 << secret) else -1
    return history[:probe] + (sign,) + history[probe + 1:]


def support(task, history):
    """Uniform prior plus deterministic observations gives a uniform posterior."""
    remaining = ALL
    for result, yes in zip(history, CASES[task].positive, strict=True):
        if result not in (-1, 0, 1):
            raise ValueError("Unknown observation")
        if result:
            remaining &= yes if result == 1 else ALL ^ yes
    if not remaining:
        raise ValueError("Contradictory evidence")
    return remaining


def available(history):
    return sum(1 << i for i, v in enumerate(history) if not v)


def encode(states):
    """Only task identity and the public observation record enter the network."""
    features = np.zeros((len(states), WIDTH))
    allowed = np.ones((len(states), 8), dtype=bool)
    for row, (task, history) in enumerate(states):
        offset = task * 9
        features[row, offset] = 1
        for i, result in enumerate(history):
            if result:
                features[row, offset + 1 + 2*i + int(result > 0)] = 1
                allowed[row, i] = False
    return features, allowed


def catalogue():
    """All reachable public states, with histories canonicalized by probe index."""
    states = set()
    for task, secret, subset in product(range(len(CASES)), range(4), range(16)):
        h = START
        for p in range(4):
            if subset & (1 << p):
                h = observe(task, secret, h, p)
        states.add((task, h))
    return sorted(states)
