"""Run the full paired study. Choose CPU explicitly for portability checks."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .tasks import layouts, public, evaluate, oracle
from .policy import Policy
from .train import device_for, METHODS, TrainingSet, train


@torch.no_grad()
def score(model, suites):
    model.eval()
    rows = []
    for name, (layout, features) in suites.items():
        chunks = features.flatten(0,1).split(512)
        joint = torch.cat([model(x).exp() for x in chunks]).cpu().double().numpy()
        joint = joint.reshape(len(layout),81,15,8)
        for noise in (0., .1):
            rows.append(dict(split=name, noise=noise, oracle=oracle(layout,noise), **evaluate(layout, noise, joint)))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    p.add_argument("--out", type=Path, default=Path("experiment"))
    p.add_argument("--phases", type=int, default=120)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--group", type=int, default=24)
    p.add_argument("--seeds", nargs="+", type=int, default=[7,17,27,37,47])
    args = p.parse_args()
    if (args.phases < 1 or min(args.batch,args.group)<2 or
            len(set(args.seeds)) != len(args.seeds)):
        p.error("Use unique seeds, positive phases and batch/group sizes >= 2")
    device = device_for(args.device)
    torch.set_num_threads(1)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"manifest.json").exists():
        p.error("Output folder already contains a study. Choose a fresh --out folder.")
    tables = layouts()
    info = dict(device=str(device), gpu=torch.cuda.get_device_name(0) if device.type=="cuda" else None,
                torch=str(torch.__version__), cuda=torch.version.cuda, python=platform.python_version(),
                numpy=np.__version__, phases=args.phases, batch=args.batch, group=args.group,
                seeds=args.seeds, methods=list(METHODS), parameters=sum(x.numel() for x in Policy().parameters()))
    print(info, flush=True)
    (folder/"manifest.json").write_text(json.dumps(info,indent=2))
    (folder/"layouts.json").write_text(json.dumps({k:v.tolist() for k,v in tables.items()}))
    suites = {k:(v,public(v,device)) for k,v in tables.items()}
    training = TrainingSet(tables["train"],device)
    rows, traces = [], []
    for seed in args.seeds:
        for name in ("untrained", *METHODS):
            start = time.monotonic()
            if name == "untrained":
                torch.manual_seed(seed)
                model = Policy().to(device)
            else:
                model, log = train(training,name,seed,args.phases,args.batch,args.group)
                traces.extend(dict(seed=seed,method=name,**x) for x in log)
                write_csv(folder/"training.csv", traces)
            assert next(model.parameters()).device.type == args.device
            stats = score(model,suites)
            rows.extend(dict(seed=seed,method=name,**x) for x in stats)
            write_csv(folder/"metrics.csv",rows)
            torch.save(model.cpu().state_dict(), folder/f"{name}-{seed}.pt")
            print(seed,name,round(time.monotonic()-start,1),"s",
                  [round(x["accuracy"],3) for x in stats if x["noise"]==0],flush=True)
    if len(args.seeds) >= 2:
        from .report import report
        report(folder)


if __name__ == "__main__":
    main()
