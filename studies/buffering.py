"""Compare immediate First-Fit with sorting or optimizing groups of arrivals."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import load_pods
from placement.heuristics import check
from placement.online import place_buffered
from studies.phase2_common import (
    OUT,
    Workloads,
    add_workload_args,
    arrival_orders,
    load_minima,
    workload_specs,
    write_config,
)


def _init(nodes):
    global WORKLOADS
    WORKLOADS = Workloads(nodes)


def run(task):
    node, instance, kind, group, orders_by_kind, ks, time_limit = task
    n_orders = orders_by_kind[kind]
    inst, known = WORKLOADS.get(node, instance)
    d, cap = inst.demand, inst.node.capacity
    orders = arrival_orders(inst, kind, n_orders)
    rows, solves = [], []
    base = {
        "node_type": node,
        "instance": instance,
        "kind": kind,
        "group": group,
        "n_jobs": len(d),
        "minimum": int(known.optimized),
    }
    for order_kind, idx, order in orders:
        for k in ks:
            for method in ("ffd",) if k == 1 else ("ffd", "ilp"):
                log = []
                a = place_buffered(d, cap, order, k, method, time_limit, log)
                rows.append(
                    dict(
                        base,
                        order_kind=order_kind,
                        order_index=idx,
                        k=k,
                        method="ff" if k == 1 else method,
                        nodes=check(a, d, cap),
                        ilp_calls=len(log),
                        ilp_improved=sum(e["improved"] for e in log),
                        ilp_time_limits=sum(e["status"] == "TimeLimit" for e in log),
                    )
                )
                solves += [dict(base, order_kind=order_kind, order_index=idx, k=k, **e) for e in log]
    return rows, solves


def waiting_hours(pods, ks):
    """Average the median time to wait for each possible number of remaining arrivals."""
    times = np.sort(pods.creation_time.to_numpy())
    delays = [0.0]
    for n in range(1, max(ks)):
        delays.append(float(np.median(times[n:] - times[:-n])) / 3600)
    return {k: float(np.mean(delays[k - 1 :: -1])) for k in ks}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_workload_args(p)
    p.add_argument(
        "--snapshot-orders",
        type=int,
        default=10,
        help="random orders per snapshot (the trace order is always added)",
    )
    p.add_argument(
        "--batch-orders",
        type=int,
        default=3,
        help="random orders per sampled batch; batch-to-batch variation dominates, "
        "so more batches beat more orders",
    )
    p.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10, 25, 50])
    p.add_argument("--time-limit", type=float, default=10, help="seconds per group ILP")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, default=OUT / "buffering")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)

    specs = workload_specs(load_minima(), a.nodes, a.sizes, a.draws, a.snapshots)
    orders = {"snapshot": a.snapshot_orders, "sample": a.batch_orders}
    tasks = [(*s, orders, a.ks, a.time_limit) for s in specs]
    rows, solves = [], []
    with ProcessPoolExecutor(
        a.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init, initargs=(a.nodes,)
    ) as ex:
        for i, (r, s) in enumerate(ex.map(run, tasks), 1):
            rows += r
            solves += s
            if i % 20 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} workloads done", flush=True)
    res = pd.DataFrame(rows)
    res["extra"] = res.nodes - res.minimum
    res.to_csv(a.output / "results.csv.gz", index=False)
    pd.DataFrame(solves).to_csv(a.output / "group_solves.csv.gz", index=False)
    wait = waiting_hours(load_pods(), a.ks)
    pd.DataFrame(
        {
            "k": a.ks,
            "mean_wait_arrivals": [(k - 1) / 2 for k in a.ks],
            "mean_wait_hours": [wait[k] for k in a.ks],
        }
    ).to_csv(a.output / "waiting.csv", index=False)
    write_config(a, len(specs))

    table = res.groupby(["node_type", "kind", "group", "order_kind", "k", "method"]).agg(
        runs=("extra", "size"),
        mean_extra=("extra", "mean"),
        at_minimum=("extra", lambda s: (s == 0).mean()),
        ilp_calls=("ilp_calls", "mean"),
        ilp_time_limits=("ilp_time_limits", "sum"),
    )
    print(table.round(3).to_string())
    print("\nMean wait per job (hours):", {k: round(v, 2) for k, v in wait.items()})


if __name__ == "__main__":
    main()
