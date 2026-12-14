"""A small two-stage policy, with explicit NumPy gradients for the whole turn."""
import numpy as np

from .worlds import WIDTH, encode


def normalize(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Agent:
    def __init__(self, seed=7, hidden=64):
        rng = np.random.default_rng(seed)
        # A weak preference for reporting a plausible answer on singleton lines.
        coupling = np.zeros((15, 8))
        for i in range(4):
            coupling[(1 << i) - 1, 4+i] = 1.
        self.params = {
            "encoder": rng.normal(0, .24, (WIDTH, hidden)),
            "readout": rng.normal(0, .08, (hidden, 23)),
            "coupling": coupling,
        }

    def forward(self, states):
        x, legal = encode(states)
        h = np.tanh(x @ self.params["encoder"])
        logits = h @ self.params["readout"]
        statement = normalize(logits[:, :15])
        moves = logits[:, None, 15:] + self.params["coupling"]
        action = normalize(np.where(legal[:, None, :], moves, -np.inf))
        return statement[:, :, None] * action, (x, h, statement, action)

    def gradients(self, cache, weights):
        """Gradient of sum(weights * log joint_probability) with fixed weights."""
        x, h, statement, action = cache
        marginal = weights.sum(axis=2)
        db = marginal - marginal.sum(axis=1, keepdims=True) * statement
        da = weights - marginal[:, :, None] * action
        dout = np.concatenate((db, da.sum(axis=1)), axis=1)
        dh = (dout @ self.params["readout"].T) * (1 - h*h)
        return {"coupling": da.sum(axis=0), "readout": h.T @ dout, "encoder": x.T @ dh}

    def save(self, path):
        np.savez_compressed(path, **self.params)

    @classmethod
    def load(cls, path):
        model = cls()
        with np.load(path, allow_pickle=False) as f:
            for k, v in model.params.items():
                if f[k].shape != v.shape or not np.isfinite(f[k]).all():
                    raise ValueError(f"Bad checkpoint parameter {k}")
                model.params[k] = f[k].copy()
        return model


class Adam:
    def __init__(self, params, rate=.012):
        self.rate, self.t = rate, 0
        self.m = {k: np.zeros_like(x) for k, x in params.items()}
        self.v = {k: np.zeros_like(x) for k, x in params.items()}

    def ascend(self, params, grad):
        self.t += 1
        for key, g in grad.items():
            self.m[key] = .9 * self.m[key] + .1 * g
            self.v[key] = .999 * self.v[key] + .001 * g*g
            m = self.m[key] / (1 - .9**self.t)
            v = self.v[key] / (1 - .999**self.t)
            params[key] += self.rate * m / (np.sqrt(v) + 1e-8)
