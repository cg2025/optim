"""Phase 2, E1: how much does arrival order change online First-Fit and Best-Fit?

Jobs arrive one at a time and are placed immediately; nothing moves or leaves.
Each workload is run in many random orders, in largest-first order (the best
known offline order) and, for snapshots, in the real trace order. Every result
is compared with the proven offline minimum from results/stage-1-capped.
Aggregate tables: python -m studies.phase2_summary.

    python -m studies.arrival_order
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd

from placement.heuristics import check
from placement.online import place_online
from studies.phase2_common import (OUT, build, config_value, load_minima, load_pods, named_orders, node_configs,
                                   random_orders, verify, workload_specs)

RULES = {"first_fit": False, "best_fit": True}


def _init(native, nodes):
    global PODS, CFG, MINIMA, KERNEL
    PODS, CFG, MINIMA = load_pods(), node_configs(nodes), load_minima()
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
    inst = build(PODS, CFG[node], instance)
    known = MINIMA.loc[(node, instance)]
    verify(inst, known)
    d = np.ascontiguousarray(inst.demand, dtype=np.int64)
    cap = np.ascontiguousarray(inst.node.capacity, dtype=np.int64)
    orders = [(name, -1, o) for name, o in named_orders(inst, kind).items()]
    orders += [("random", i, o) for i, o in enumerate(random_orders(instance, len(d), perms))]
    rows = []
    for rule, best in RULES.items():
        for order_kind, idx, order in orders:
            nodes = check(_place(d, cap, order, best), d, cap)
            rows.append((node, instance, kind, group, len(d), int(known.optimized), rule, order_kind, idx, nodes))
    return rows


def summarize(raw):
    raw = raw.assign(extra=raw.nodes - raw.minimum)
    key = ["node_type", "instance", "kind", "group", "n_jobs", "minimum", "rule"]
    rnd = raw[raw.order_kind == "random"].groupby(key).extra
    per = pd.DataFrame({
        "random_mean_extra": rnd.mean(), "random_std": rnd.std(), "random_min_extra": rnd.min(),
        "random_p90_extra": rnd.quantile(.9), "random_max_extra": rnd.max(),
        "random_at_minimum": rnd.apply(lambda s: (s == 0).mean())})
    for name in ("largest_first", "trace"):
        sub = raw[raw.order_kind == name].set_index(key).extra
        per[f"{name}_extra"] = sub
    # Where the trace order falls among the random orders (snapshots only).
    merged = raw[raw.order_kind == "random"].join(per["trace_extra"], on=key)
    merged = merged[merged.trace_extra.notna()]
    if not merged.empty:
        g = merged.groupby(key)
        per["random_beats_trace"] = g.apply(lambda s: (s.extra < s.trace_extra).mean())
        per["random_loses_to_trace"] = g.apply(lambda s: (s.extra > s.trace_extra).mean())
    return per.reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nodes", nargs="+", default=["V100M16", "P100", "G2"])
    p.add_argument("--sizes", type=int, nargs="+", default=[100, 200, 400])
    p.add_argument("--draws", type=int, default=100, help="sampled batches per size")
    p.add_argument("--snapshots", choices=["peaks", "all", "none"], default="all")
    p.add_argument("--perms", type=int, default=500, help="random orders per workload")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--python-greedy", action="store_true", help="skip the C++ greedy loop")
    p.add_argument("--output", type=Path, default=OUT / "arrival-order")
    a = p.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=True)

    specs = workload_specs(load_minima(), a.nodes, a.sizes, a.draws, a.snapshots)
    tasks = [(*s, a.perms) for s in specs]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init, initargs=(not a.python_greedy, a.nodes)) as ex:
        rows = [r for chunk in ex.map(run, tasks, chunksize=4) for r in chunk]
    raw = pd.DataFrame(rows, columns=["node_type", "instance", "kind", "group", "n_jobs", "minimum",
                                      "rule", "order_kind", "order_index", "nodes"])
    raw.to_csv(out / "raw.csv.gz", index=False)
    per = summarize(raw)
    (out / "run_config.json").write_text(json.dumps(dict({k: config_value(v) for k, v in vars(a).items()},
                                                         workloads=len(specs), order_seed=2025), indent=2) + "\n")

    cols = ["random_mean_extra", "random_std", "random_p90_extra", "random_max_extra", "random_at_minimum",
            "largest_first_extra", "trace_extra", "random_beats_trace", "random_loses_to_trace"]
    cols = [c for c in cols if c in per]
    table = per.groupby(["node_type", "kind", "group", "rule"])[cols].mean()
    table.insert(0, "workloads", per.groupby(["node_type", "kind", "group", "rule"]).size())
    table.insert(1, "mean_minimum", per.groupby(["node_type", "kind", "group", "rule"]).minimum.mean())
    pd.set_option("display.width", 250)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
