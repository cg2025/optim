"""Compare First-Fit and Best-Fit across shuffled, largest-first and trace orders."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from placement.heuristics import check
from placement.online import place_online
from studies.phase2_common import (
    OUT,
    Workloads,
    add_workload_args,
    arrival_orders,
    load_minima,
    workload_specs,
    write_config,
)

RULES = {"first_fit": False, "best_fit": True}


def _init(native, nodes):
    global WORKLOADS, KERNEL
    WORKLOADS = Workloads(nodes)
    KERNEL = None
    if native:
        from placement.scaling_greedy import GreedyKernel

        KERNEL = GreedyKernel()


def _place(d, cap, order, best):
    if KERNEL is None:
        return place_online(d, cap, order, best)
    a = np.empty(len(d), dtype=np.int64)
    KERNEL.pack(len(d), d, cap, np.ascontiguousarray(order, dtype=np.int64), int(best), a)
    return a


def run(task):
    node, instance, kind, group, perms = task
    inst, known = WORKLOADS.get(node, instance)
    d = np.ascontiguousarray(inst.demand, dtype=np.int64)
    cap = np.ascontiguousarray(inst.node.capacity, dtype=np.int64)
    orders = list(arrival_orders(inst, kind, perms, largest_first=True))
    base = (node, instance, kind, group, len(d), int(known.optimized))
    rows = []
    for rule, best in RULES.items():
        for order_kind, idx, order in orders:
            nodes = check(_place(d, cap, order, best), d, cap)
            rows.append((*base, rule, order_kind, idx, nodes))
    return rows


def summarize(raw):
    raw = raw.assign(extra=raw.nodes - raw.minimum)
    key = ["node_type", "instance", "kind", "group", "n_jobs", "minimum", "rule"]
    random = raw[raw.order_kind == "random"]
    rnd = random.groupby(key).extra
    per = pd.DataFrame(
        {
            "random_mean_extra": rnd.mean(),
            "random_std": rnd.std(),
            "random_min_extra": rnd.min(),
            "random_p90_extra": rnd.quantile(0.9),
            "random_max_extra": rnd.max(),
            "random_at_minimum": random.assign(at_minimum=random.extra == 0).groupby(key).at_minimum.mean(),
        }
    )
    for name in ("largest_first", "trace"):
        sub = raw[raw.order_kind == name].set_index(key).extra
        per[f"{name}_extra"] = sub
    snapshots = random[random.kind == "snapshot"].join(per.trace_extra, on=key)
    if not snapshots.empty:
        comparisons = snapshots.assign(
            random_beats_trace=snapshots.extra < snapshots.trace_extra,
            random_loses_to_trace=snapshots.extra > snapshots.trace_extra,
        )
        rates = comparisons.groupby(key)[["random_beats_trace", "random_loses_to_trace"]].mean()
        per = per.join(rates)
    return per.reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_workload_args(p)
    p.add_argument("--perms", type=int, default=500, help="random orders per workload")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--python-greedy", action="store_true", help="skip the C++ greedy loop")
    p.add_argument("--output", type=Path, default=OUT / "arrival-order")
    a = p.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=True)

    specs = workload_specs(load_minima(), a.nodes, a.sizes, a.draws, a.snapshots)
    tasks = [(*s, a.perms) for s in specs]
    with ProcessPoolExecutor(
        a.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init,
        initargs=(not a.python_greedy, a.nodes),
    ) as ex:
        rows = [r for chunk in ex.map(run, tasks, chunksize=4) for r in chunk]
    raw = pd.DataFrame(
        rows,
        columns=[
            "node_type",
            "instance",
            "kind",
            "group",
            "n_jobs",
            "minimum",
            "rule",
            "order_kind",
            "order_index",
            "nodes",
        ],
    )
    raw.to_csv(out / "raw.csv.gz", index=False)
    per = summarize(raw)
    write_config(a, len(specs))
    groups = per.groupby(["node_type", "kind", "group", "rule"])
    metrics = [col for col in per if col.startswith("random_") and col != "random_min_extra"]
    table = groups[["minimum", *metrics, "largest_first_extra", "trace_extra"]].mean()
    table = table.rename(columns={"minimum": "mean_minimum"})
    table.insert(0, "workloads", groups.size())
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
