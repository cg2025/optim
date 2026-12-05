"""Phase 2 latency: how long each online decision takes.

Times, with placement.timing (warm-up, repeated interleaved samples), the
Python online rules and the wait-then-place variants on a fixed set of
workloads. Reports the time for the whole arrival sequence and per decision:
per arrival for k = 1, per group otherwise.

The headline number is the minimum over repeats. On this M5 under heavy
background load (1-minute load about 7), the minimum of 15 repeats reproduced
within 1-5% across independent runs, while the median varied by up to 18%:
a busy macOS moves the process between fast and slow cores, which changes
CPU time as much as wall time. Medians and CPU times are kept as well.

    python -m studies.phase2_timing
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from placement.online import place_buffered, place_online
from placement.timing import compare, machine, quiet_problems
from studies.phase2_common import (OUT, build, config_value, load_minima, load_pods, named_orders, node_configs,
                                   random_orders, verify, workload_specs)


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
        print("Note, busy machine (minimum over repeats is still reliable):", "; ".join(problems))
    a.output.mkdir(parents=True, exist_ok=True)
    minima, pods, cfg = load_minima(), load_pods(), node_configs(a.nodes)
    before = machine()
    rows = []
    for node, instance, kind, group in workload_specs(minima, a.nodes, a.sizes, a.draws, "peaks"):
        inst = build(pods, cfg[node], instance)
        verify(inst, minima.loc[(node, instance)])
        d, cap = inst.demand, inst.node.capacity
        order = named_orders(inst, kind).get("trace", random_orders(instance, len(d), 1)[0])
        calls = {("online_ff", 1): lambda: place_online(d, cap, order),
                 ("online_bf", 1): lambda: place_online(d, cap, order, best=True)}
        for k in a.ks:
            for m in ("ffd", "ilp"):
                calls[(f"wait_{m}", k)] = (lambda k=k, m=m: place_buffered(d, cap, order, k, m, a.time_limit))
        timed = compare({f"{n}|{k}": f for (n, k), f in calls.items()}, repeats=a.repeats)
        for key, (_, st) in timed.items():
            name, k = key.split("|")
            decisions = len(d) if int(k) == 1 else -(-len(d) // int(k))
            rows.append(dict(node_type=node, instance=instance, kind=kind, group=group, n_jobs=len(d),
                             method=name, k=int(k), decisions=decisions,
                             total_min_ms=st["min_s"] * 1e3, total_median_ms=st["median_s"] * 1e3,
                             per_decision_min_ms=st["min_s"] * 1e3 / decisions,
                             per_decision_median_ms=st["median_s"] * 1e3 / decisions,
                             cpu_min_ms=st["cpu_min_s"] * 1e3, wall_over_cpu=st["wall_over_cpu"],
                             rel_spread=st["rel_spread"], repeats=st["repeats"], loops=st["loops"]))
        print(f"{node:8} {instance:22} timed", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.output / "timings.csv", index=False)
    (a.output / "machine.json").write_text(json.dumps(dict(before=before, after=machine(), quiet_problems=problems,
                                                           args={k: config_value(v) for k, v in vars(a).items()}), indent=2) + "\n")
    pd.set_option("display.width", 200)
    print(df.groupby(["node_type", "kind", "method", "k"])[["per_decision_min_ms", "per_decision_median_ms",
                                                         "total_min_ms", "wall_over_cpu"]]
          .median().round(4).to_string())


if __name__ == "__main__":
    main()
