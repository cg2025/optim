"""Paired, single-worker OpenB placement benchmark for CP-SAT and HiGHS."""
import argparse
import csv
import gzip
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

from studies import PROJECT_ROOT
import numpy as np
import pandas as pd

from placement.data import NODE_CSV, POD_CSV, load_pods, modal_configurations, sampled_instances, snapshot_instances
from placement.heuristics import HEURISTICS, check, lower_bound
from placement.ilp import solve_ilp

ROOT=PROJECT_ROOT
EXP=ROOT/"results/stage-1-expanded"
OUT=EXP/"frontier-solvers"
SEED=731
LIMITS=(8,30)
RULES={k:(k,) for k in HEURISTICS}
RULES.update(best_of_first_fit_orders=("first_fit","first_fit_decreasing"),best_of_four_greedy=tuple(HEURISTICS))
VARIANTS=[("highs",8),("cp_sat",8),("highs",30),("cp_sat",30)]
ORDERS=[[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]]
REPEATS=5


def inputs():
    cfg=json.loads((EXP/"run_config.json").read_text())
    for p in (POD_CSV,NODE_CSV):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==cfg["input_sha256"][p.name]
    pods=load_pods()
    cases=[i for node in modal_configurations(cfg["nodes"]) for i in
           (snapshot_instances(pods,node,cfg["times"])+sampled_instances(pods,node,cfg["sizes"],cfg["seeds"]))]
    return cfg, cases


def greedy(method,d,cap):
    best=None; count=len(d)+1; rule=None
    for key in RULES[method]:
        a=HEURISTICS[key](d,cap); k=int(a.max()+1) if len(a) else 0
        if k<count: best,count,rule=a,k,key
    return best,count,rule


def run(out):
    from studies.cp_sat import build, compare_models, solve
    from placement.ilp import _model
    cfg,cases=inputs()
    hist=pd.read_csv(EXP/"results.csv").set_index(["node_type","instance","method"])
    old_trials=pd.read_csv(EXP/"solver_trials.csv").query("solver=='highs' and start=='warm'").set_index(["node_type","instance"])
    truth=pd.read_csv(ROOT/"results/stage-1-scale/cases.csv").set_index(["node_type","instance"])
    assert len(cases)==len(old_trials)==168
    rng=np.random.default_rng(SEED); rng.shuffle(cases)
    out.mkdir(parents=True,exist_ok=True)
    manifest=dict(case_count=len(cases),limits_seconds=LIMITS,workers_per_solve=1,parallel_trials=1,greedy_reps=REPEATS,
                  case_shuffle_seed=SEED,balanced_solver_orders=ORDERS,variants=VARIANTS,source_hashes=cfg["input_sha256"],
                  solver_start="All four original greedy rules, select least nodes with historical tie order",
                  timing="Greedy median of five measurements per case including selection. Each solver is timed once per case and budget, with its own greedy preparation, build, solve, decoding and checking. No model reused.",
                  versions={k:version(k) for k in ("ortools","highspy","pulp","numpy","pandas")},platform=platform.platform())
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+'\n')
    with (out/"trials.csv").open("w") as f, gzip.open(out/"placements.jsonl.gz","wt") as z:
        writer=None
        def write(base,method,assignment,stats):
            nonlocal writer
            row=dict(**base,method=method,**stats)
            if writer is None:writer=csv.DictWriter(f,fieldnames=row.keys()); writer.writeheader()
            writer.writerow(row)
            z.write(json.dumps(dict(node_type=base['node_type'],instance=base['instance'],method=method,
                     jobs_sha256=base['jobs_sha256'],assignment=assignment.tolist()),separators=(',',':'))+'\n')
        for i,inst in enumerate(cases):
            node=inst.node.name; key=(node,inst.name); d=inst.demand;cap=inst.node.capacity
            h=old_trials.loc[key]; sha=hashlib.sha256('\n'.join(inst.jobs.name).encode()).hexdigest()
            assert h.jobs_sha256==sha and h.n_jobs==len(d)
            base=dict(node_type=node,instance=inst.name,kind=inst.name.split('_')[0],jobs_sha256=sha,n_jobs=len(d),case_position=i+1)
            timings={k:[] for k in RULES}; plans={}
            for rep in range(REPEATS):
                for method in rng.permutation(list(RULES)):
                    tic=time.perf_counter();a,k,rule=greedy(method,d,cap);elapsed=time.perf_counter()-tic
                    assert check(a,d,cap)==k
                    if rep: assert np.array_equal(a,plans[method])
                    timings[method].append(elapsed); plans[method]=a
            for k in HEURISTICS:assert int(hist.loc[(*key,k),"nodes"])==check(plans[k],d,cap)
            seed=plans["best_of_four_greedy"];K=check(seed,d,cap);lb=lower_bound(d,cap)
            assert (K,lb)==(h.upper_bound,h.lower_bound)
            mh=compare_models(build(d,cap,K,lb,seed)[0],_model(d,cap,K,lb,seed)[0])
            for method,a in plans.items():
                write(base,method,a,dict(engine="greedy",budget_s=0,position=0,time_s=float(np.median(timings[method])),
                      prep_s="",solver_wall_s="",engine_s="",status="greedy",solver_nodes="",used_start=False,
                      nodes=check(a,d,cap),bound=lb,model_sha256="",repeat_times_s=json.dumps(timings[method],separators=(',',':'))))
            for pos,j in enumerate(ORDERS[i%4],1):
                engine,limit=VARIANTS[j]
                tic=time.perf_counter();start,U,rule=greedy("best_of_four_greedy",d,cap);L=lower_bound(d,cap)
                prep=time.perf_counter()-tic
                if engine=="cp_sat":
                    _,a,result=solve(d,cap,U,L,start,limit,1); status=result["status"]; bd=result["proven_bound"]
                    solver_wall=result["time_s"]; engine_s=result["optimizer_s"]; n=result["solver_nodes"]
                else:
                    result=solve_ilp(d,cap,U,L,time_limit=limit,threads=1,warm_assign=start)
                    a=result['assign']; status=result["status"];bd=result["bound"]
                    solver_wall=result["time_s"];engine_s=result["solve_s"];n=result['nodes']
                use_start=a is None or n>U
                if use_start:a=start
                count=check(a,d,cap);wall=time.perf_counter()-tic
                assert U==K and L==lb and rule==h.best_heuristic
                assert (result['n_vars'],result['n_cons'])==(h.n_vars,h.n_cons)
                ref=truth.loc[key]
                assert ref.certified and ref.jobs_sha256==sha and lb<=bd<=ref.optimized<=count<=K
                if status.upper()=="OPTIMAL":assert count==bd==ref.optimized and not use_start
                write(base,f"{engine}_{limit}",a,dict(engine=engine,budget_s=limit,position=pos,time_s=wall,
                      prep_s=prep,solver_wall_s=solver_wall,engine_s=engine_s,status=status,solver_nodes=n,
                      used_start=use_start,nodes=count,bound=bd,model_sha256=mh,repeat_times_s=""))
            f.flush()
            print(f"{i+1}/{len(cases)} {node} {inst.name}",flush=True)
    assert len(pd.read_csv(out/"trials.csv"))==168*10


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,default=OUT);run(p.parse_args().output)
