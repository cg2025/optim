"""Phase 2, E2: wait for k arrivals, then place them together.

Jobs arrive in an order. Instead of placing each one immediately, we collect k
of them and place the group on top of the machines already in use; placed jobs
never move or leave. k = 1 is plain online First-Fit. Within a group we either
sort largest first and use First-Fit ("ffd"), or solve a small ILP that opens
as few new machines as possible ("ilp", which keeps the ffd placement unless
the ILP opens fewer). Results are compared with the proven offline minimum,
which is what waiting for every job would achieve.

Waiting cost is measured in arrivals and converted to hours with the trace's
own arrival times. The defaults reproduce results/phase-2/buffering (about 1.5 h on
an M5 with 4 workers). Aggregate tables: python -m studies.phase2_summary.

    python -m studies.buffering
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd

from placement.heuristics import check
from placement.online import place_buffered
from studies.phase2_common import (OUT, build, config_value, load_minima, load_pods, named_orders, node_configs,
                                   random_orders, verify, workload_specs)


def _init(nodes):
    global PODS, CFG, MINIMA
    PODS, CFG, MINIMA = load_pods(), node_configs(nodes), load_minima()


def run(task):
    node, instance, kind, group, orders_by_kind, ks, time_limit = task
    n_orders = orders_by_kind[kind]
    inst = build(PODS, CFG[node], instance)
    known = MINIMA.loc[(node, instance)]
    verify(inst, known)
    d, cap = inst.demand, inst.node.capacity
    orders = [(n, -1, o) for n, o in named_orders(inst, kind).items() if n == "trace"]
    orders += [("random", i, o) for i, o in enumerate(random_orders(instance, len(d), n_orders))]
    rows, solves = [], []
    base = dict(node_type=node, instance=instance, kind=kind, group=group, n_jobs=len(d),
                minimum=int(known.optimized))
    for order_kind, idx, order in orders:
        for k in ks:
            for method in (["ff"] if k == 1 else ["ffd", "ilp"]):
                log = []
                a = place_buffered(d, cap, order, k, "ilp" if method == "ilp" else "ffd", time_limit, log)
                rows.append(dict(base, order_kind=order_kind, order_index=idx, k=k, method=method,
                                 nodes=check(a, d, cap), ilp_calls=len(log),
                                 ilp_improved=sum(e["improved"] for e in log),
                                 ilp_time_limits=sum(e["status"] == "TimeLimit" for e in log)))
                solves += [dict(base, order_kind=order_kind, order_index=idx, k=k, **e) for e in log]
    return rows, solves


def waiting_hours(pods, ks):
    """Mean wait per job for a group of k: a job in position j waits for k-1-j
    more arrivals. Converted with the median time the trace takes for m arrivals."""
    ct = np.sort(pods.creation_time.to_numpy())
    span = lambda m: 0.0 if m == 0 else float(np.median(ct[m:] - ct[:-m])) / 3600
    return {k: float(np.mean([span(k - 1 - j) for j in range(k)])) for k in ks}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nodes", nargs="+", default=["V100M16", "P100", "G2"])
    p.add_argument("--sizes", type=int, nargs="+", default=[100, 200, 400])
    p.add_argument("--draws", type=int, default=100, help="sampled batches per size")
    p.add_argument("--snapshots", choices=["peaks", "all", "none"], default="all")
    p.add_argument("--snapshot-orders", type=int, default=10,
                   help="random orders per snapshot (the trace order is always added)")
    p.add_argument("--batch-orders", type=int, default=3,
                   help="random orders per sampled batch; batch-to-batch variation dominates, "
                        "so more batches beat more orders")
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
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init, initargs=(a.nodes,)) as ex:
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
    pd.DataFrame({"k": a.ks, "mean_wait_arrivals": [(k - 1) / 2 for k in a.ks],
                  "mean_wait_hours": [wait[k] for k in a.ks]}).to_csv(a.output / "waiting.csv", index=False)
    (a.output / "run_config.json").write_text(json.dumps(
        dict({k: config_value(v) for k, v in vars(a).items()},
             workloads=len(specs), order_seed=2025), indent=2) + "\n")

    pd.set_option("display.width", 250)
    table = (res.groupby(["node_type", "kind", "group", "order_kind", "k", "method"])
             .agg(runs=("extra", "size"), mean_extra=("extra", "mean"), at_minimum=("extra", lambda s: (s == 0).mean()),
                  ilp_calls=("ilp_calls", "mean"), ilp_time_limits=("ilp_time_limits", "sum")))
    print(table.round(3).to_string())
    print("\nMean wait per job (hours):", {k: round(v, 2) for k, v in wait.items()})


if __name__ == "__main__":
    main()
