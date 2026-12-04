"""Run the matched OpenB warm-start Gurobi experiments at 8/30, 120 or 600 seconds.

The default baseline comes from `python -m studies.solver_budgets`. A licensed
`gurobi_cl` on PATH writes its MPS, start file and solver JSON in a temporary
directory. Only validated placements, timings and interruption metadata persist.
The run also needs the expanded OpenB configuration and historical solver
trials, the scale study's certified cases, and OR-Tools for model validation.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from placement.heuristics import check, lower_bound
from placement.ilp import _decode, _model
from studies.solver_budgets import EXP, OUT, ROOT, greedy, inputs


def solve(cli, case, K, lb, start, limit, ref):
    """Time construction, serialization, CLI startup, optimization and solution decoding."""
    begin = time.perf_counter()
    d, cap = case.demand, case.node.capacity
    prob, x, y, groups = _model(d, cap, K, lb, start)
    variables = {v.name:v for v in prob.variables()}
    if (len(variables), len(prob.constraints)) != (ref.n_vars,ref.n_cons):
        raise ValueError("model dimensions differ from matched reference")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        prob.writeMPS(str(tmp/"model.mps"), rename=0)
        args = [cli, "Threads=1", f"TimeLimit={limit}", "MIPGap=0",
                "JSONSolDetail=1", "ResultFile=out.json", "LogFile="]
        with (tmp/"greedy.mst").open("w") as fh:
            fh.write("# Full integer greedy placement\n")
            for key,v in variables.items():
                if v.varValue is None: raise ValueError("incomplete start")
                fh.write(f"{key} {int(v.varValue)}\n")
        args.append("InputFile=greedy.mst")
        t_cli = time.perf_counter()
        # Solver logs can contain machine-specific licensing fields. Never save or echo them.
        if limit<120:
            r = subprocess.run([*args,"model.mps"],cwd=tmp,stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT,text=True,timeout=limit+60)
        else:
            # A CLI launch that never reads the model cannot benefit from more search time.
            # Preserve the full optimizer budget once model reading or search is visible.
            with subprocess.Popen([*args,"model.mps"],cwd=tmp,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True) as proc:
                try:
                    try:
                        log=proc.communicate(timeout=60)[0]
                    except subprocess.TimeoutExpired as early:
                        prefix=early.stdout or b""
                        if isinstance(prefix,bytes):prefix=prefix.decode(errors="replace")
                        if not any(marker in prefix for marker in ("Read MPS format model","Optimize a model","Presolve time","Explored ")):
                            raise
                        log=proc.communicate(timeout=max(.001,limit+60-(time.perf_counter()-t_cli)))[0]
                except subprocess.TimeoutExpired:
                    proc.kill();proc.communicate();raise
                r=subprocess.CompletedProcess(proc.args,proc.returncode,stdout=log)
        call_s = time.perf_counter()-t_cli
        if r.returncode or not (tmp/"out.json").exists():
            raise RuntimeError("Gurobi CLI failed to return a solution summary")
        read_start = "Read MIP start from file" in r.stdout
        loaded_start = "Loaded user MIP start with objective" in r.stdout
        if not read_start or "violates constraint" in r.stdout:
            raise RuntimeError("MIP start not read or not accepted")
        obj = json.loads((tmp/"out.json").read_bytes())
        info = obj["SolutionInfo"]
        status = {2:"Optimal",9:"TimeLimit"}.get(info["Status"])
        if not status: raise ValueError("unexpected termination on a known-feasible model")
        k = None; assign = None
        if info["SolCount"]:
            vals = {v["VarName"]:v["X"] for v in obj["Vars"]}
            if set(vals)!=set(variables): raise ValueError("incomplete solver variable output")
            for key,v in variables.items(): v.varValue = vals[key]
            assign = _decode(x, y, groups, d, cap)
            k = check(assign,d,cap)
            if abs(k-info["ObjVal"])>1e-5: raise ValueError("objective mismatch")
        grb_bound = info.get("ObjBound")
        bound = max(lb,math.ceil(grb_bound-1e-6)) if grb_bound is not None and math.isfinite(grb_bound) else lb
    wall_s = time.perf_counter()-begin
    return dict(assignment=assign, solver_nodes=k,status=status,proven_bound=bound,optimizer_s=info["Runtime"],
                cli_s=call_s,time_s=wall_s,start_read=read_start,start_loaded=loaded_start,
                n_vars=len(variables),n_cons=len(prob.constraints))


def target_scope(text, baseline, out):
    """Validate the exact baseline workload and any existing ten-minute output."""
    parts = text.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("--only-case requires an exact NODE/INSTANCE")
    node, instance = parts
    base = pd.read_csv(baseline, usecols=["node_type","instance","method","case_position","jobs_sha256"])
    found = base.loc[base.method.eq("highs_8") & base.node_type.eq(node) & base.instance.eq(instance)]
    if len(found) != 1:
        raise ValueError(f"Expected one baseline workload matching {text!r}, found {len(found)}")
    r = found.iloc[0]
    description = ("Targeted follow-up on the sole batch above the independently certified minimum after 30 seconds. "
                   "It is excluded from the 168-workload frontier." if (node, instance)==("V100M16","sample_n400_s1")
                   else "Single-workload follow-up, excluded from the 168-workload frontier.")
    scope = dict(budget_s=600, node_type=node, instance=instance, description=description)
    path = out/"gurobi_extended_scope.json"
    if path.exists() and json.loads(path.read_text()) != scope:
        raise ValueError(f"The saved ten-minute scope disagrees with {text!r}. Choose its scope or another --output.")
    for tag in ("gurobi_extended", "gurobi_extended_recovery"):
        old = out/f"{tag}_trials.csv"
        if old.exists() and old.stat().st_size:
            rows = pd.read_csv(old)
            if len(rows) > 1 or not (rows.node_type.eq(node) & rows.instance.eq(instance) &
                    rows.budget_s.eq(600) & rows.method.eq("gurobi_600") &
                    rows.jobs_sha256.eq(r.jobs_sha256) & rows.case_position.eq(r.case_position)).all():
                raise ValueError(f"{old.name} contains trials outside the requested scope")
    out.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps(scope, indent=2)+"\n")
    return node, instance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume",action="store_true",help="Continue from complete matching CSV and placement records after an interrupted invocation.")
    parser.add_argument("--long",action="store_true",help="Use a fresh 120-second cap on every case.")
    parser.add_argument("--extended",action="store_true",help="Fresh ten-minute cap on the one workload named by --only-case.")
    parser.add_argument("--only-case", metavar="NODE/INSTANCE",
                        help="Select exactly one recorded workload for --extended (for example V100M16/sample_n400_s1).")
    parser.add_argument("--recover",action="store_true",help="Repeat only CLI timeouts and save replacements separately. Solver time limits stand.")
    parser.add_argument("--worker-cases", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--cli", help="Gurobi CLI command or executable path (defaults to gurobi_cl on PATH).")
    parser.add_argument("--output", type=Path, default=OUT,
                        help="Directory for Gurobi manifests, trial CSVs, placement files and interruption logs.")
    parser.add_argument("--baseline", type=Path, default=OUT/"trials.csv",
                        help="Case order and model hashes from the public studies.solver_budgets trial CSV.")
    args=parser.parse_args()
    out = args.output.resolve()
    baseline = args.baseline.resolve()
    child = [sys.executable, "-m", "studies.gurobi_budgets", "--output", str(out),
             "--baseline", str(baseline)]
    if args.cli:
        child.extend(["--cli", args.cli])
    def recover(extra):
        subprocess.run([*child, *extra, "--recover"], check=True)
    if args.worker_cases < 0:parser.error("--worker-cases must be nonnegative")
    if args.long and args.extended:parser.error("choose either --long or --extended")
    if args.extended != (args.only_case is not None):
        parser.error("--extended requires --only-case NODE/INSTANCE, and --only-case applies only to --extended")
    target = target_scope(args.only_case, baseline, out) if args.extended else None
    if target:
        child.extend(["--only-case", args.only_case])
    tag="gurobi_extended" if args.extended else ("gurobi_long" if args.long else "gurobi")
    limits=(600,) if args.extended else ((120,) if args.long else (8,30))
    source_tag=tag
    selection = {(*target,600)} if target else None
    if args.long and not args.recover and not args.worker_cases:
        # Only the Python controller restarts. The timed case still uses one fresh Gurobi CLI.
        mode = "--long"
        path = out/f"{tag}_trials.csv"
        def completed():
            if not path.exists():
                return 0
            with path.open() as f:
                return sum(1 for _ in csv.DictReader(f))
        count = completed() if args.resume else 0
        while count < 168:
            cmd = [*child, mode, "--worker-cases", "8"]
            if count or args.resume:
                cmd.append("--resume")
            subprocess.run(cmd, check=True)
            new_count = completed()
            if new_count <= count:
                raise RuntimeError("Controller completed no new cases.")
            count = new_count
        recover([mode])
        return
    if args.recover:
        original=pd.read_csv(out/f"{source_tag}_trials.csv")
        expected=1 if target else (336 if source_tag=="gurobi" else 168)
        assert len(original)==expected
        selection=set(original.loc[original.status.eq("CLI timeout"),["node_type","instance","budget_s"]].itertuples(index=False,name=None))
        if not selection:return
        tag+="_recovery"
        if (out/f"{tag}_trials.csv").exists():args.resume=True
    cli=shutil.which(args.cli or "gurobi_cl")
    if cli is None:raise RuntimeError("A working local gurobi_cl is required")
    cli=str(Path(cli).resolve())
    match = re.search(r"version\s+([\d.]+)", subprocess.check_output([cli, "--version"], text=True), re.I)
    if not match:
        raise RuntimeError("Could not identify the local Gurobi CLI version")
    version = match[1]
    from studies.cp_sat import build, compare_models
    _,cases=inputs()
    earlier=pd.read_csv(baseline); saved=earlier.query("method=='highs_8'").set_index(["node_type","instance"])
    assert len(saved)==168
    cases.sort(key=lambda i:saved.loc[(i.node.name,i.name),"case_position"])
    indexed = [(j,i) for j,i in enumerate(cases) if target is None or (i.node.name,i.name)==target]
    if target and len(indexed)!=1:
        raise ValueError(f"Exactly one reconstructed workload must match {args.only_case!r}")
    ref=pd.read_csv(EXP/"solver_trials.csv").query("solver=='highs' and start=='warm'").set_index(["node_type","instance"])
    known=pd.read_csv(ROOT/"results/stage-1-scale/cases.csv").set_index(["node_type","instance"])
    manifest=dict(backend="local Gurobi CLI",version=version,
        platform=platform.platform(),limits=list(limits),threads=1,mode="warm",trials_per_case_budget=1,limits_order="one fresh run per case" if args.long or args.extended else "alternated by case",
        input_trials_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
        timing="Separate sequential session on the same machine. Full greedy preparation, model export, CLI startup, optimization, decoding and checking.",
        optimum_available_to_solver=False)
    if args.long or args.extended:manifest["startup_guard_s"]=60
    if args.recover:manifest["selection"]="Only original CLI timeout rows; same budget, case and start. Genuine optimizer timeouts are retained."
    out.mkdir(parents=True, exist_ok=True)
    done=set()
    if args.resume:
        assert json.loads((out/f"{tag}_manifest.json").read_text())==manifest
        with (out/f"{tag}_trials.csv").open() as old: rows=list(csv.DictReader(old))
        with gzip.open(out/f"{tag}_placements.jsonl.gz","rt") as old: plans=list(map(json.loads,old))
        def key(r): return (r['node_type'],r['instance'],r['jobs_sha256'],r['method'])
        assert list(map(key,rows))==list(map(key,plans))
        done=set(map(key,rows)); assert len(done)==len(rows)
    else:
        (out/f"{tag}_interruptions.jsonl").write_text("")
        (out/f"{tag}_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    with (out/f"{tag}_trials.csv").open("a" if args.resume else "w") as f, gzip.open(out/f"{tag}_placements.jsonl.gz","at" if args.resume else "wt") as z:
        wr=None
        finished_here=0
        for j,i in indexed:
            key=(i.node.name,i.name); h=saved.loc[key];historical=ref.loc[key]
            digest=hashlib.sha256("\n".join(i.jobs.name).encode()).hexdigest()
            assert digest==h.jobs_sha256==historical.jobs_sha256 and h.case_position==j+1
            remaining = [b for b in limits if (selection is None or (*key,b) in selection)
                         and (*key,digest,f"gurobi_{b}") not in done]
            if not remaining: continue
            d=i.demand;cap=i.node.capacity
            a,ub,_=greedy("best_of_four_greedy",d,cap);lb=lower_bound(d,cap)
            model_hash=compare_models(build(d,cap,ub,lb,a)[0],_model(d,cap,ub,lb,a)[0])
            assert model_hash==h.model_sha256
            for pos,limit in enumerate(limits if j%2==0 else tuple(reversed(limits)),1):
                if limit not in remaining: continue
                for attempt in range(6 if args.recover else 2):
                    tic=time.perf_counter(); a,K,rule=greedy("best_of_four_greedy",d,cap);L=lower_bound(d,cap)
                    prep=time.perf_counter()-tic
                    try:
                        result=solve(cli,i,K,L,a,limit,historical)
                        break
                    except subprocess.TimeoutExpired as error:
                        elapsed=time.perf_counter()-tic
                        if args.recover or attempt==0:
                            event=dict(node_type=key[0],instance=key[1],case_position=j+1,budget_s=limit,
                                       outcome="CLI exceeded the outer process deadline. Retried the same case and budget.",
                                       outer_deadline_s=error.timeout,elapsed_s=elapsed)
                            with (out/f"{tag}_interruptions.jsonl").open("a") as log:log.write(json.dumps(event)+"\n")
                            if args.recover and attempt==5:
                                raise RuntimeError("No optimizer response after six replacement launches. Resume after checking the local CLI.") from None
                            continue
                        # A second failed launch still returns the feasible greedy start.
                        result=dict(solver_nodes=None,proven_bound=L,status="CLI timeout",assignment=None,
                                    time_s=elapsed-prep,optimizer_s=None,cli_s=error.timeout,start_read=False,start_loaded=False)
                n=result['solver_nodes'];use_start=n is None or n>K
                plan=a if use_start else result['assignment']
                used=check(plan,d,cap);wall=time.perf_counter()-tic
                r=known.loc[key]
                assert (K,L,rule)==(historical.upper_bound,historical.lower_bound,historical.best_heuristic)
                assert r.jobs_sha256==digest and r.certified and L<=result['proven_bound']<=r.optimized<=used<=K
                assert result["status"]!="Optimal" or (used==r.optimized==result["proven_bound"] and not use_start)
                method=f"gurobi_{limit}"
                row=dict(node_type=key[0],instance=key[1],kind=h.kind,jobs_sha256=digest,n_jobs=len(d),case_position=j+1,
                         method=method,engine="gurobi",budget_s=limit,position=pos,time_s=wall,prep_s=prep,
                         solver_wall_s=result['time_s'],engine_s=result['optimizer_s'],status=result['status'],
                         solver_nodes=n,used_start=use_start,nodes=used,bound=result['proven_bound'],model_sha256=model_hash,
                         repeat_times_s="",cli_s=result['cli_s'],start_read=result["start_read"],start_loaded=result["start_loaded"])
                if wr is None:
                    wr=csv.DictWriter(f,fieldnames=row)
                    if not done:wr.writeheader()
                wr.writerow(row);z.write(json.dumps(dict(node_type=key[0],instance=key[1],method=method,jobs_sha256=digest,
                    assignment=plan.tolist()),separators=(',',':'))+"\n")
            f.flush()
            print(j+1,"/168",*key,flush=True)
            finished_here += 1
            if args.worker_cases and (finished_here >= args.worker_cases or wall > 1 or result["status"] == "CLI timeout"):
                break

    if not args.recover and not args.worker_cases:
        if target:
            final = pd.read_csv(out/"gurobi_extended_trials.csv")
            if len(final)!=1:
                raise RuntimeError("The ten-minute run must contain exactly one trial")
            if final.status.iat[0]=="CLI timeout":
                recover(["--extended"])
        else:
            recover(["--long"] if args.long else [])


if __name__=="__main__":main()
