"""Measure placement time per arrival and per buffered group."""

import argparse
from functools import partial
from math import ceil
from pathlib import Path

import pandas as pd

from placement.online import place_buffered, place_online
from placement.timing import compare, machine, quiet_problems
from studies.phase2_common import (
    OUT,
    Workloads,
    arrival_orders,
    workload_specs,
    write_machine_info,
)


def time_workload(inst, kind, group, args):
    demand, capacity = inst.demand, inst.node.capacity
    # Replay snapshots in trace order and batches in their first shuffled order.
    _, _, order = next(arrival_orders(inst, kind, 1))
    calls = {
        ("online_ff", 1): partial(place_online, demand, capacity, order),
        ("online_bf", 1): partial(place_online, demand, capacity, order, best=True),
    }
    for k in args.ks:
        for method in ("ffd", "ilp"):
            calls[f"wait_{method}", k] = partial(
                place_buffered, demand, capacity, order, k, method, args.time_limit
            )

    for (method, k), (_, stats) in compare(calls, repeats=args.repeats).items():
        decisions = ceil(len(demand) / k)
        fastest = stats["min_s"] * 1000
        median = stats["median_s"] * 1000
        yield {
            "node_type": inst.node.name,
            "instance": inst.name,
            "kind": kind,
            "group": group,
            "n_jobs": len(demand),
            "method": method,
            "k": k,
            "decisions": decisions,
            "total_min_ms": fastest,
            "total_median_ms": median,
            "per_decision_min_ms": fastest / decisions,
            "per_decision_median_ms": median / decisions,
            "cpu_min_ms": stats["cpu_min_s"] * 1000,
            "wall_over_cpu": stats["wall_over_cpu"],
            "rel_spread": stats["rel_spread"],
            "repeats": stats["repeats"],
            "loops": stats["loops"],
        }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nodes", nargs="+", default=["V100M16", "P100"])
    p.add_argument("--sizes", type=int, nargs="+", default=[400])
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--ks", type=int, nargs="+", default=[5, 10, 25, 50])
    p.add_argument("--time-limit", type=float, default=10)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--output", type=Path, default=OUT / "timing")
    a = p.parse_args()
    problems = quiet_problems()
    if problems:
        print("Timing conditions:", "; ".join(problems))
    a.output.mkdir(parents=True, exist_ok=True)
    inputs = Workloads(a.nodes)
    specs = workload_specs(inputs.minima, a.nodes, a.sizes, a.draws)
    before = machine()
    rows = []
    for node, instance, kind, group in specs:
        inst, _ = inputs.get(node, instance)
        rows.extend(time_workload(inst, kind, group, a))
        print(f"{node:8} {instance:22} timed", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.output / "timings.csv", index=False)
    write_machine_info(a, before, machine(), problems)
    print(
        df.groupby(["node_type", "kind", "method", "k"])[
            ["per_decision_min_ms", "per_decision_median_ms", "total_min_ms", "wall_over_cpu"]
        ]
        .median()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
