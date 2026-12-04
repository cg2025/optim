"""Reproduce the large scaling and trace snapshot study with python -m studies.scaling."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import time

from studies import PROJECT_ROOT
import highspy
import numpy as np
import pandas as pd

from placement.data import (NODE_CSV, POD_CSV, ORIGINAL_TIMES, _make, load_pods,
                            modal_configurations, snapshot_times)
from placement.heuristics import HEURISTICS, check, lower_bound
from placement.patterns import solve_patterns, _counts_for_placement
from placement.scaling_greedy import GreedyKernel

OUT = PROJECT_ROOT/'results'/'stage-1-scale'
SIZES = [25,50,75,100,200,400,600,800,1200,1600,2400,3200,4800,6400]
NODES = ['G2','V100M16','T4','P100']
BUDGETS = [(100,30),(400,60),(800,120),(1600,180),(3200,240),(6400,300)]


def time_budget(n):
    return next((s for threshold,s in BUDGETS if n<=threshold),300)


def choose_snapshots(pods):
    peaks = snapshot_times(pods,24)
    former = set(snapshot_times(pods,12))
    active = pods[pods.deletion_time > pods.creation_time]
    ts = np.setdiff1d(np.unique(active.creation_time), peaks)
    spread = [int(block[len(block)//2]) for block in np.array_split(ts,96)]
    return sorted([(t,'original_peak' if t in ORIGINAL_TIMES else
                    'previous_peak' if t in former else 'added_peak') for t in peaks]
                  + [(t,'arrival_stratum') for t in spread])


def build_tasks(pods,sizes,draws):
    return ([('snapshot',t,kind) for t,kind in choose_snapshots(pods)] +
            [('sample',size,seed) for size in sizes for seed in range(draws)])


def _init(native, nodes=NODES):
    global PODS, CONFIGS, KERNEL
    PODS = load_pods()
    CONFIGS = modal_configurations(nodes)
    KERNEL = GreedyKernel() if native else None


def workload(pods,task):
    kind, value, sub = task
    if kind == 'sample':
        return pods.sample(n=value, random_state=sub), f'sample_n{value}_s{sub}'
    return pods[(pods.creation_time<=value)&(pods.deletion_time>value)], f'snapshot_t{value}'


def _run(task):
    kind,value,sub = task
    pods, name = workload(PODS,task)
    rows, witnesses = [], []
    for node in CONFIGS:
        inst = _make(name,pods,node)
        d,cap = inst.demand,node.capacity
        placements = (KERNEL.placements(d,cap) if KERNEL else
                      {key: fn(d,cap) for key,fn in HEURISTICS.items()})
        greedy = {key: check(a,d,cap) for key,a in placements.items()}
        start = placements[min(greedy,key=greedy.get)]
        tick = time.perf_counter()
        cert = {}
        a,bound,proof,calls = solve_patterns(d,cap,start,time_budget(len(pods)),cert)
        elapsed = time.perf_counter()-tick
        k = check(a,d,cap)
        volume = lower_bound(d,cap)
        if not volume <= bound <= k <= min(greedy.values()):
            raise RuntimeError(f'inconsistent bounds for {name} on {node.name}')
        _, inv = np.unique(d,axis=0,return_inverse=True)
        cert.update(instance=name,node_type=node.name,
                    patterns=[[list(p),n] for p,n in sorted(_counts_for_placement(inv,a).items())])
        row=dict(instance=name,kind=kind,node_type=node.name,requested=len(pods),placed=len(d),
                 dropped=inst.dropped,cpu_only_drops=inst.dropped_cpu_only,
                 timestamp=value if kind=='snapshot' else '',snapshot_group=sub if kind=='snapshot' else '',
                 seed=sub if kind=='sample' else '',
                 jobs_sha256=hashlib.sha256('\n'.join(inst.jobs.name).encode()).hexdigest(),
                 **greedy,optimized=k,volume_bound=volume,proven_bound=bound,gap_nodes=k-bound,
                 certified=k==bound,optimization_method=proof,pricing_rounds=calls,
                 budget_s=time_budget(len(pods)),optimization_wall_s=round(elapsed,6))
        rows.append(row); witnesses.append(cert)
    return rows,witnesses


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--nodes', nargs='+', default=NODES, help='OpenB model names (defaults to the four historical benchmark types)')
    parser.add_argument('--sizes',type=int,nargs='+',default=SIZES)
    parser.add_argument('--draws',type=int,default=100)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--python-greedy',action='store_true',help='skip the optional C++ compiler')
    a=parser.parse_args()
    if len(set(a.nodes)) != len(a.nodes) or set(a.nodes) - set(pd.read_csv(NODE_CSV).model):
        parser.error("use distinct OpenB inventory model names")
    if a.output.resolve() == OUT.resolve() and a.nodes != NODES:
        parser.error("use a separate --output directory when changing the published model list")
    pods=load_pods()
    if (a.draws<1 or a.workers<1 or not all(1<=n<=len(pods) for n in a.sizes)
            or len(set(a.sizes))!=len(a.sizes)):
        parser.error('use positive draw/worker counts and unique valid sizes')
    a.output.mkdir(parents=True,exist_ok=True)
    tasks=build_tasks(pods,a.sizes,a.draws)
    manifest=dict(sizes=a.sizes,seeds=list(range(a.draws)),population=len(pods),
                  snapshot_selection=choose_snapshots(pods),budget_by_max_size=BUDGETS,
                  capacities=[vars(n) for n in modal_configurations(a.nodes)],
                  exact_model='node patterns on <=4 GPUs; grouped assignment on 8 GPUs if bound remains open',
                  workers=a.workers,solver_threads=1,greedy='Python' if a.python_greedy else 'C++',
                  platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
                  pandas=pd.__version__,highs=highspy.Highs().version(),
                  input_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (POD_CSV,NODE_CSV)})
    with (a.output/'cases.partial').open('w',newline='') as f, gzip.open(a.output/'witnesses.partial','wt') as g:
        writer=None
        if a.workers==1:
            _init(not a.python_greedy, a.nodes)
            executor=None
            outputs=map(_run,tasks)
        else:
            executor=ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),
                                         initializer=_init,initargs=(not a.python_greedy, a.nodes))
            outputs=executor.map(_run,tasks,chunksize=1)
        try:
            for idx,(rows,certs) in enumerate(outputs,1):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
                writer.writerows(rows)
                for cert in certs:
                    g.write(json.dumps(cert,separators=(',',':'))+'\n')
                if idx%20==0 or idx==len(tasks):
                    f.flush()
                    print(f'{idx}/{len(tasks)} workloads complete through {rows[0]["instance"]}',flush=True)
        finally:
            if executor:
                executor.shutdown(cancel_futures=True)
    os.replace(a.output/'cases.partial',a.output/'cases.csv')
    os.replace(a.output/'witnesses.partial',a.output/'witnesses.jsonl.gz')
    (a.output/'run_config.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    main()
