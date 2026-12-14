"""Macro-average the two out-of-family panels within seed, then compare paired runs."""
import csv
import json
from pathlib import Path

import numpy as np

METRICS = ("discounted","accuracy","probes","belief_mse","exact","uncertain","oracle")
PAIRS = (("grpo","reinforce"), ("em_line","reinforce"), ("grpo_line","grpo"),
         ("em_line","em"), ("grpo","em"), ("grpo_line","em_line"))


def report(folder):
    folder = Path(folder)
    config = json.loads((folder/"manifest.json").read_text())
    seeds = config["seeds"]
    with (folder/"metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    raw = {(int(r["seed"]),r["method"],r["split"],float(r["noise"])):r for r in rows}
    methods = ["untrained", *config["methods"]]
    if len(raw) != len(rows) or len(raw) != len(seeds)*len(methods)*8:
        raise ValueError("Missing or duplicate results")
    rng = np.random.default_rng(901)
    draw = rng.integers(len(seeds), size=(10000,len(seeds)))
    out = []
    panels = {"held_out":("singleton","balanced"), "new_layout":("new_layout",),
              "train":("train",)}
    for label, splits in panels.items():
        for noise in (0., .1):
            for metric in METRICS:
                if metric == "exact" and noise:
                    continue
                estimates = {m: np.array([np.mean([float(raw[s,m,k,noise][metric])
                              for k in splits]) for s in seeds]) for m in methods}
                for a,b in [(m,None) for m in methods]+list(PAIRS):
                    x = estimates[a] if b is None else estimates[a]-estimates[b]
                    lo, hi = np.quantile(x[draw].mean(1), [.025,.975])
                    out.append(dict(panel=label, noise=noise, metric=metric, method=a,
                                    minus=b or "", mean=x.mean(), sd=x.std(ddof=1),
                                    low=lo, high=hi))
    with (folder/"summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("Held-out family averages. Intervals resample paired seeds.")
    for row in out:
        if row["panel"] == "held_out" and row["metric"] == "discounted" and not row["minus"]:
            print("{noise:.0%} noise  {method:12s} {mean:.4f}  [{low:.4f}, {high:.4f}]".format(**row))


if __name__ == "__main__":
    import sys
    report(sys.argv[1])
