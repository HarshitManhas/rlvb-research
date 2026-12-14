"""Verify saved data and recompute GPU-run metrics on CPU using the project evaluator."""
import csv
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from .policy import Policy
from .run import score
from .tasks import layouts, public
from .report import report, METRICS
from .train import METHODS


def read(file):
    with open(file) as f:
        return list(csv.DictReader(f))


def audit(folder):
    cfg = json.loads((folder/'manifest.json').read_text())
    assert cfg['methods'] == list(METHODS)
    assert cfg['parameters'] == sum(p.numel() for p in Policy().parameters())
    assert len(set(cfg['seeds']))==len(cfg['seeds'])
    tables = layouts()
    assert json.loads((folder/'layouts.json').read_text()) == {k:v.tolist() for k,v in tables.items()}
    suites = {k:(v,public(v,'cpu')) for k,v in tables.items()}
    trace = read(folder/'training.csv')
    phases = {(int(r['seed']),r['method'],int(r['phase'])) for r in trace}
    assert len(phases)==len(trace)
    assert phases == {(s,m,i) for s in cfg['seeds'] for m in METHODS for i in range(1,cfg['phases']+1)}
    for r in trace:
        assert 0<=float(r['sampled_return'])<=1 and np.isfinite(float(r['kl']))
        assert 1<=int(r['steps'])<=2 and cfg['batch']<=int(r['states'])<=5*cfg['batch']
    rows = read(folder/'metrics.csv')
    raw = {(int(r['seed']),r['method'],r['split'],float(r['noise'])):r for r in rows}
    assert len(raw)==len(rows)==len(cfg['seeds'])*(1+len(METHODS))*len(tables)*2
    errors={k:0. for k in METRICS}
    counts=0
    for seed in cfg['seeds']:
        for method in ('untrained',*METHODS):
            model=Policy()
            state=torch.load(folder/f'{method}-{seed}.pt',map_location='cpu',weights_only=True)
            assert all(torch.isfinite(t).all() for t in state.values())
            assert torch.equal(state['sets'],model.sets)
            model.load_state_dict(state,strict=True)
            counts+=1
            for r in score(model,suites):
                orig=raw[seed,method,r['split'],r['noise']]
                for key in errors:
                    if r[key] is None:
                        assert orig[key]==''
                        continue
                    error=abs(r[key]-float(orig[key]))
                    assert np.isfinite(error), (seed,method,key,error)
                    errors[key]=max(errors[key],float(error))
    # Allow 0.005 percentage points on probabilities and 0.00005 on other metrics.
    if max(errors.values()) > 5e-5:
        raise ValueError(f"Unexpected cross-device error {errors}")
    with TemporaryDirectory() as tmp:
        dst=Path(tmp)
        for name in ('metrics.csv','manifest.json'):
            shutil.copyfile(folder/name,dst/name)
        report(dst)
        saved=read(folder/'summary.csv')
        fresh=read(dst/'summary.csv')
        assert len(saved)==len(fresh)
        for a,b in zip(saved,fresh):
            for k in a:
                if k in ('mean','low','high','sd'):
                    assert abs(float(a[k])-float(b[k]))<1e-10
                else:
                    assert a[k]==b[k]
    return dict(checkpoints=counts, phases=len(trace),metric_rows=len(rows),
                summary_rows=len(saved), max_absolute_error=errors)


if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
