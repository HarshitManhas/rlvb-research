"""On-policy experiments, with identical optimizers and budgets for each condition."""
import torch
from .policy import Policy
from .tasks import GAMMA, POW, SETS, public, supervision

METHODS = ("reinforce", "grpo", "grpo_line", "em", "em_line")


def device_for(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Select a GPU runtime or explicitly use --device cpu.")
    if name not in ("cuda", "cpu"):
        raise ValueError(name)
    return torch.device(name)


class TrainingSet:
    def __init__(self, layout, device):
        self.x = public(layout, device)
        self.outcome = torch.as_tensor(SETS[layout-1], dtype=torch.long, device=device)
        self.power = torch.tensor(POW, device=device)
        self.action, self.line = [torch.as_tensor(a, dtype=torch.float32, device=device)
                                  for a in supervision(layout)]


@torch.no_grad()
def rollout(model, data, batch):
    """Sample secrets and actual trajectories. Keep the terminal reward per episode."""
    device = data.x.device
    layout = torch.randint(len(data.x), (batch,), device=device)
    secret = torch.randint(4, (batch,), device=device)
    h = torch.zeros_like(secret)
    alive = torch.ones_like(secret, dtype=torch.bool)
    outcome = torch.zeros_like(secret, dtype=torch.float32)
    rows = []
    for depth in range(5):
        old = model(data.x[layout, h])
        turn = torch.multinomial(old.exp(), 1).squeeze(1)
        rows.append((h, alive, turn, old))
        a = turn % 8
        outcome += (alive & (a == secret+4)).float() * GAMMA**depth
        alive = alive & (a < 4)
        probe = a.clamp_max(3)
        observation = data.outcome[layout, probe, secret] + 1
        h = h + alive.long() * data.power[probe] * observation
    states, active, turns, prior = (torch.stack(field) for field in zip(*rows))
    return (layout.expand_as(states)[active], states[active], turns[active].unsqueeze(1),
            prior[active], active, outcome)


def weights(scores, method):
    if method.startswith("em"):
        return scores.softmax(1)
    floor = scores.amax(1, keepdim=True) - 20
    bounded = torch.maximum(scores, floor)
    return (bounded - bounded.mean(1, keepdim=True)) / (scores.shape[1]-1)


def train(data, method, seed, phases, batch, group):
    torch.manual_seed(seed)
    model = Policy().to(data.x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    log = []
    for phase in range(phases):
        ix, h, turns, old, active, outcome = rollout(model, data, batch)
        if method == "reinforce":
            advantage = (outcome-outcome.mean()) * batch/(batch-1)
            w = advantage.expand_as(active)[active].unsqueeze(1)
            scale = batch
        else:
            turns = torch.multinomial(old.exp(), group, replacement=True)
            reward = data.action[ix,h].gather(1, turns % 8)
            if method.endswith("_line"):
                reward = reward + data.line[ix,h].gather(1, turns // 8)
            w = weights(reward, method)
            scale = len(ix)
        reference = old.gather(1, turns)
        x = data.x[ix,h]
        for update in range(2):
            pred = model(x).gather(1, turns)
            if method.startswith("grpo"):
                ratio = (pred-reference).exp()
                target = torch.minimum(w*ratio, w*ratio.clamp(.8, 1.2))
            else:
                target = w * pred
            loss = -target.sum() / scale
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                kl = (old.exp() * (old-model(x))).sum(1).mean()
            if method == "reinforce" or kl.item() > .05:
                break
        log.append(dict(phase=phase+1, states=len(ix), steps=update+1,
                        kl=float(kl), sampled_return=float(outcome.mean())))
    return model, log
