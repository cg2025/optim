"""Check timing variability and solver bounds against the offline benchmark."""

import argparse
from functools import partial
from pathlib import Path

import pandas as pd

from placement.heuristics import HEURISTICS, check, lower_bound
from placement.ilp import solve_ilp
from placement.timing import compare, machine, quiet_problems
from studies.phase2_common import OUT, Workloads, workload_specs, write_machine_info


def best_of_four(d, cap):
    plans = [f(d, cap) for f in HEURISTICS.values()]
    return min(plans, key=lambda a: a.max())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nodes", nargs="+", default=["V100M16", "P100"])
    p.add_argument("--sizes", type=int, nargs="+", default=[100, 400])
    p.add_argument("--draws", type=int, default=10)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--time-limit", type=float, default=30)
    p.add_argument("--output", type=Path, default=OUT / "timing-check")
    a = p.parse_args()

    problems = quiet_problems()
    if problems:
        print("Note, busy machine (use the minimum over repeats):", "; ".join(problems))
    inputs = Workloads(a.nodes)
    specs = workload_specs(inputs.minima, a.nodes, a.sizes, a.draws)
    a.output.mkdir(parents=True, exist_ok=True)
    before = machine()
    rows = []
    for node, name, kind, _ in specs:
        inst, known = inputs.get(node, name)
        d, cap = inst.demand, inst.node.capacity
        start = best_of_four(d, cap)
        K, lb = check(start, d, cap), lower_bound(d, cap)
        calls = {
            "first_fit": partial(HEURISTICS["first_fit"], d, cap),
            "best_fit": partial(HEURISTICS["best_fit"], d, cap),
            "best_of_four": partial(best_of_four, d, cap),
            "highs_ilp": partial(
                solve_ilp, d, cap, K, lb, time_limit=a.time_limit, threads=1, warm_assign=start
            ),
        }
        for method, (result, st) in compare(calls, repeats=a.repeats).items():
            row = {
                "node_type": node,
                "instance": name,
                "kind": kind,
                "n_jobs": len(d),
                "method": method,
                "min_ms": st["min_s"] * 1e3,
                "median_ms": st["median_s"] * 1e3,
                "q1_ms": st["q1_s"] * 1e3,
                "q3_ms": st["q3_s"] * 1e3,
                "rel_spread": st["rel_spread"],
                "first_call_ms": st["first_call_s"] * 1e3,
                "repeats": st["repeats"],
                "loops": st["loops"],
                "proven_minimum": int(known.optimized),
            }
            if method == "highs_ilp":
                nodes = result["nodes"] if result["nodes"] is not None else K
                assert lb <= result["bound"] <= known.optimized <= nodes <= K
                row.update(
                    nodes=nodes,
                    status=result["status"],
                    build_ms=result["build_s"] * 1e3,
                    engine_ms=result["engine_s"] * 1e3,
                    at_minimum=nodes == known.optimized,
                )
            else:
                nodes = check(result, d, cap)
                row.update(nodes=nodes, at_minimum=nodes == known.optimized)
            rows.append(row)
        print(f"{node:8} {name:22} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.output / "timings.csv", index=False)
    after = machine()
    write_machine_info(a, before, after, problems)
    df["single_shot_error"] = (df.first_call_ms - df.median_ms).abs() / df.median_ms
    summary = df.groupby(["kind", "method"]).agg(
        cases=("median_ms", "size"),
        min_ms=("min_ms", "median"),
        median_ms=("median_ms", "median"),
        mean_ms=("median_ms", "mean"),
        p90_ms=("median_ms", lambda s: s.quantile(0.9)),
        typical_spread=("rel_spread", "median"),
        worst_spread=("rel_spread", "max"),
        single_shot_error_p90=("single_shot_error", lambda s: s.quantile(0.9)),
        at_minimum=("at_minimum", "mean"),
    )
    print(
        "\nMachine:",
        {k: before[k] for k in ("chip", "power", "low_power_mode", "load_1min")},
        "-> load after",
        after["load_1min"],
    )
    if problems:
        print("WARNING, timed on a busy machine:", "; ".join(problems))
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
