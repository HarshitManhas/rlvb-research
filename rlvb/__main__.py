"""Train, evaluate, or export an offline demonstration."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .evaluate import evaluate
from .model import Agent
from .train import fit
from .worlds import CASES, catalogue


def report(name, stats):
    print(f"\n{name:18}   Accuracy   Early   Probes  Exact line  Multi-commit")
    for task, s in stats.items():
        print(f"{task:18} {s['accuracy']:9.2%} {s['early']:7.2%} {s['probes']:8.2f}"
              f" {s['exact_line']:10.2%} {s['multi_commit']:13.2%}")


def export(folder):
    data = {"tasks": [asdict(c) for c in CASES], "models": {}}
    states = catalogue()
    for name in ("base", "grpo", "em"):
        agent = Agent.load(folder / f"{name}.npz")
        stats = evaluate(agent)
        log = json.loads((folder / f"{name}.json").read_text())
        moves = {}
        for (task, h), joint in zip(states, agent.forward(states)[0]):
            b = int(joint.sum(axis=1).argmax())
            a = int(joint[b].argmax())
            moves[','.join(map(str, (task, *h)))] = [
                b+1, a, round(float(joint[b].sum()), 5),
                round(float(joint[b, a] / joint[b].sum()), 5)]
        data["models"][name] = dict(stats=stats, moves=moves,
            curve=[r for r in log if "accuracy" in r])
    template = Path(__file__).resolve().parents[1] / "demo" / "template.html"
    html = template.read_text(encoding="utf-8").replace("/*DATA*/", json.dumps(data))
    (folder / "index.html").write_text(html, encoding="utf-8")
    print("Open", folder / "index.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate", "demo", "all"])
    parser.add_argument("--method", choices=["grpo", "em", "both"], default="both")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--phases", type=int, default=80)
    parser.add_argument("--episodes", type=int, default=144)
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    names = ["base", "grpo", "em"] if args.method == "both" else ["base", args.method]
    if args.command == "all" and args.method != "both":
        parser.error("all requires both learners. Use train for a single learner.")
    if args.command != "demo":
        for name in names:
            checkpoint = args.out / f"{name}.npz"
            if args.command in ("train", "all"):
                if name == "base":
                    model, log = Agent(args.seed), []
                else:
                    model, log = fit(name, args.seed, args.phases, args.episodes, args.samples)
                model.save(checkpoint)
                (args.out / f"{name}.json").write_text(json.dumps(log, indent=2))
                config = {k: v for k, v in vars(args).items() if k not in ("command", "out")}
                config["method"] = name
                (args.out / f"{name}-config.json").write_text(json.dumps(config, indent=2))
            stats = evaluate(Agent.load(checkpoint))
            (args.out / f"{name}-metrics.json").write_text(json.dumps(stats, indent=2))
            report(name, stats)
    if args.command in ("demo", "all"):
        export(args.out)


if __name__ == "__main__":
    main()
