
"""
Run the offline GPU and RAM placement experiments on the Alibaba
GPU trace (v2023 / OpenB).

Compare the ILP solution with first-fit, best-fit, and the decreasing
versions of both heuristics.

Example:
    python run_experiments.py --time-limit 60 --sizes 25 50 100 200 400
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import (
    NodeType,
    load_pods,
    sampled_instances,
    snapshot_instances,
)
from placement.heuristics import HEURISTICS, check, lower_bound
from placement.ilp import solve_ilp


OUT = Path(__file__).resolve().parent / "results"

# Node types used in the experiments.
# G2 has more GPUs and RAM per GPU, while V100M16 has a tighter RAM limit.
NODE_TYPES = [
    NodeType("G2", 8, 393216),
    NodeType("V100M16", 4, 131072),
]


def run_instance(inst, time_limit):
    gpu = inst.jobs.gpu.values
    mem = inst.jobs.mem.values

    num_gpus = inst.node.gpus
    node_mem = inst.node.mem_mib

    lb = lower_bound(gpu, mem, num_gpus, node_mem)

    results = []
    placements = {}

    # Information shared by all methods for this instance
    base = {
        "instance": inst.name,
        "kind": inst.name.split("_")[0],
        "node_type": inst.node.name,
        "n_jobs": inst.n,
        "dropped": inst.dropped,
        "total_gpu": int(gpu.sum()),
        "total_mem_gib": round(mem.sum() / 1024, 1),
        "lower_bound": lb,
    }

    # Run each heuristic and save its placement
    for name, heuristic in HEURISTICS.items():
        start = time.perf_counter()
        assignment = heuristic(gpu, mem, num_gpus, node_mem)
        elapsed = time.perf_counter() - start

        nodes_used = check(
            assignment, gpu, mem, num_gpus, node_mem
        )

        results.append({
            **base,
            "method": name,
            "nodes": nodes_used,
            "time_s": elapsed,
            "status": "heuristic",
            "proven_bound": lb,
        })

        placements[name] = assignment

    # Use the best heuristic solution as a starting point for the ILP
    best_result = min(results, key=lambda x: x["nodes"])
    upper_bound = best_result["nodes"]
    best_assignment = placements[best_result["method"]]

    ilp_result = solve_ilp(
        gpu,
        mem,
        num_gpus,
        node_mem,
        K=upper_bound,
        lb=lb,
        time_limit=time_limit,
        warm_assign=best_assignment,
    )

    if ilp_result["nodes"] is not None:
        assignment = ilp_result["assign"]
        nodes_used = check(
            assignment, gpu, mem, num_gpus, node_mem
        )
        placements["ilp"] = assignment

    else:
        # If the solver does not find a feasible solution in time,
        # keep the best heuristic placement.
        nodes_used = upper_bound
        placements["ilp"] = best_assignment

    results.append({
        **base,
        "method": "ilp",
        "nodes": nodes_used,
        "time_s": ilp_result["time_s"],
        "status": ilp_result["status"],
        "proven_bound": ilp_result["bound"],
        "gap_nodes": nodes_used - ilp_result["bound"],
        "n_vars": ilp_result["n_vars"],
        "n_cons": ilp_result["n_cons"],
    })

    return results, placements


def utilisation(inst, assignment):
    gpu = inst.jobs.gpu.values
    mem = inst.jobs.mem.values

    # Sum the resources assigned to each node
    usage = pd.DataFrame({
        "node": assignment,
        "gpu": gpu,
        "mem": mem,
    }).groupby("node").sum()

    gpu_util = (usage["gpu"] / inst.node.gpus).mean()
    mem_util = (usage["mem"] / inst.node.mem_mib).mean()

    return gpu_util, mem_util


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--time-limit", type=float, default=60)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[25, 50, 100, 200, 400],
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2],
    )
    parser.add_argument("--snapshots", type=int, default=5)

    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)

    pods = load_pods()

    all_results = []
    example = None

    for node_type in NODE_TYPES:
        # Test both real snapshots and randomly sampled instances
        instances = snapshot_instances(
            pods, node_type, k=args.snapshots
        )

        instances += sampled_instances(
            pods, node_type, args.sizes, args.seeds
        )

        for inst in instances:
            results, placements = run_instance(
                inst, args.time_limit
            )

            # Record average GPU and RAM utilization for each method
            for result in results:
                method = result["method"]

                if method in placements:
                    gpu_util, mem_util = utilisation(
                        inst, placements[method]
                    )

                    result["gpu_util"] = gpu_util
                    result["mem_util"] = mem_util

            all_results.extend(results)

            # Print a short summary for this instance
            ilp_result = results[-1]

            heuristic_summary = " ".join(
                f"{result['method'][:6]}={result['nodes']}"
                for result in results[:-1]
            )

            print(
                f"{node_type.name:8s} {inst.name:22s} "
                f"n={inst.n:4d} "
                f"LB={ilp_result['lower_bound']:3d} "
                f"{heuristic_summary} "
                f"ILP={ilp_result['nodes']} "
                f"({ilp_result['status']}, "
                f"bound {ilp_result['proven_bound']}, "
                f"{ilp_result['time_s']:.1f}s)",
                flush=True,
            )

            # Keep one real snapshot so we can inspect the assignments
            if (
                example is None
                and inst.name.startswith("snapshot")
                and node_type.name == "V100M16"
            ):
                example = (inst, placements)

    # Save all experiment results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(OUT / "results.csv", index=False)

    # Save the individual job assignments for one example snapshot
    inst, placements = example

    example_df = inst.jobs.copy()

    for method, assignment in placements.items():
        example_df[f"node_{method}"] = assignment

    example_df.to_csv(
        OUT / "example_placement_snapshot.csv",
        index=False,
    )

    # Save the arguments used to run the experiment
    with open(OUT / "run_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)


if __name__ == "__main__":
    main()
