"""Run the CPU/GPU/RAM sweep and paired solver trials on the Alibaba OpenB trace."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import highspy
import numpy as np
import pandas as pd
import pulp

from placement.data import (NODE_CSV, POD_CSV, load_pods, modal_configurations,
                            sampled_instances, snapshot_instances, snapshot_times)
from placement.heuristics import HEURISTICS, check, lower_bound
from placement.ilp import solve_ilp

OUT = Path(__file__).resolve().parent / "results" / "stage-1-expanded"


def run_instance(inst, time_limit, threads, paired, case_index):
    d, cap = inst.demand, inst.node.capacity
    lb = lower_bound(d, cap)
    base = dict(instance=inst.name, kind=inst.name.split("_")[0], node_type=inst.node.name,
                jobs_sha256=hashlib.sha256("\n".join(inst.jobs.name).encode()).hexdigest(),
                n_jobs=len(d), dropped=inst.dropped, dropped_cpu_only=inst.dropped_cpu_only,
                gpu_capacity=cap[0], ram_capacity_mib=cap[1], cpu_capacity_milli=cap[2],
                total_gpu=d[:, 0].sum(), total_mem_mib=d[:, 1].sum(),
                total_cpu_milli=d[:, 2].sum(), lower_bound=lb)
    rows, placements = [], {}
    for name, heuristic in HEURISTICS.items():
        tick = time.perf_counter()
        a = heuristic(d, cap)
        elapsed = time.perf_counter() - tick
        nodes = check(a, d, cap)
        rows.append(dict(**base, method=name, nodes=nodes, time_s=elapsed, status="heuristic",
                         source="heuristic", proven_bound=lb))
        placements[name] = a

    best = min(rows, key=lambda row: row["nodes"])
    greedy_s = sum(r["time_s"] for r in rows)
    start, K = placements[best["method"]], best["nodes"]
    variants = [("highs", "warm"), ("cbc", "cold"), ("highs", "cold"), ("cbc", "warm")]
    if paired:
        rotation = case_index % len(variants)
        variants = variants[rotation:] + variants[:rotation]
    else:
        variants = [("highs", "warm")]
    trials = []
    for backend, mode in variants:
        sol = solve_ilp(d, cap, K, lb, time_limit=time_limit, threads=threads, backend=backend,
                        warm_assign=start if mode == "warm" else None)
        trials.append(dict(**base, solver=backend, start=mode, paired=paired, upper_bound=K,
                           best_heuristic=best["method"], solver_nodes=sol["nodes"],
                           status=sol["status"], proven_bound=sol["bound"], solve_s=sol["solve_s"],
                           time_s=sol["time_s"], with_greedy_s=sol["time_s"] + greedy_s,
                           n_vars=sol["n_vars"], n_cons=sol["n_cons"]))
        if (backend, mode) == ("highs", "warm"):
            fallback = sol["assign"] is None
            a = start if fallback else sol["assign"]
            placements["ilp"] = a
            rows.append(dict(**base, method="ilp", nodes=check(a, d, cap), status=sol["status"],
                             source="greedy_fallback" if fallback else "solver",
                             proven_bound=sol["bound"], time_s=sol["time_s"] + greedy_s))
    for r in rows:
        util = d.sum(axis=0) / (cap * r["nodes"]) if r["nodes"] else [np.nan] * 3
        r.update(zip(("gpu_util", "mem_util", "cpu_util"), util))
    return rows, placements, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-limit", type=float, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 75, 100, 200, 400])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--snapshots", type=int, default=12)
    parser.add_argument("--nodes", nargs="+", default=["G2", "V100M16", "T4", "P100"])
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.time_limit <= 0 or args.threads < 1 or args.snapshots < 0 or min(args.sizes) < 1:
        parser.error("time, threads and sizes must be positive and snapshots nonnegative")
    for seq in (args.sizes, args.seeds, args.nodes):
        if len(set(seq)) != len(seq):
            parser.error("duplicate sizes, seeds or node models would repeat cases")
    pods = load_pods()
    times = snapshot_times(pods, args.snapshots)
    configs = modal_configurations(args.nodes)
    # Small, middle and largest batch sizes. For the defaults these are 25, 100 and 400.
    sizes = sorted(args.sizes)
    paired_cases = {f"sample_n{n}_s{args.seeds[0]}" for n in (sizes[0], sizes[len(sizes)//2], sizes[-1])}
    if times:
        paired_cases.update(f"snapshot_t{t}" for t in [times[0], times[-1]])
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cbc = pulp.PULP_CBC_CMD().path
    versions = subprocess.check_output([cbc, "-stop"], text=True).splitlines()
    manifest = dict(**{k: v for k, v in vars(args).items() if k != "output"},
                    times=times, paired_instances=sorted(paired_cases), capacities=[vars(n) for n in configs],
                    platform=platform.platform(), machine=platform.machine(), python=platform.python_version(),
                    numpy=np.__version__, pandas=pd.__version__, pulp=pulp.__version__,
                    highs=highspy.Highs().version(), cbc=next(v for v in versions if "Version:" in v).strip(),
                    input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (POD_CSV, NODE_CSV)})
    (out / "run_config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows, trials = [], []
    paired_index = 0
    for node in configs:
        cases = snapshot_instances(pods, node, times) + sampled_instances(pods, node, args.sizes, args.seeds)
        for case in cases:
            paired = case.name in paired_cases
            results, placements, solves = run_instance(case, args.time_limit, args.threads, paired, paired_index)
            paired_index += int(paired)
            rows.extend(results)
            trials.extend(solves)
            print(f"{node.name:8} {case.name:22} LB={results[-1]['lower_bound']:3} "
                  f"ILP={results[-1]['nodes']:3} {results[-1]['status']} ({len(solves)} solve(s))", flush=True)
            if node == configs[min(1, len(configs)-1)] and case is cases[0]:
                example = case.jobs.assign(instance=case.name, node_type=node.name)
                for method, a in placements.items():
                    example[f"node_{method}"] = a
                example.to_csv(out / "example_placement.csv", index=False)
        # Keep completed configurations available during long sweeps.
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
        pd.DataFrame(trials).to_csv(out / "solver_trials.csv", index=False)


if __name__ == "__main__":
    main()
