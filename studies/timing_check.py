"""Check that Phase 2 latency measurements are repeatable on this machine.

Times First-Fit, Best-Fit, the best of the four greedy rules and the warm
HiGHS ILP on the 24 peak snapshots and on sampled batches, using
placement.timing. Reports the typical time of each method, how much repeated
samples disagree, and how far a single cold call (the Phase 1 style) lands from
the repeated median. Every ILP placement is checked against the proven minimum
in results/stage-1-capped.

    python -m studies.timing_check            # refuses to run on a busy machine
    python -m studies.timing_check --force    # run anyway, flagged in the output
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from studies import PROJECT_ROOT
from placement.data import _make, load_pods, modal_configurations, snapshot_times
from placement.heuristics import HEURISTICS, check, lower_bound
from placement.ilp import solve_ilp
from placement.timing import compare, machine, quiet_problems

MINIMA = PROJECT_ROOT / "results" / "stage-1-capped" / "cases.csv"
OUT = PROJECT_ROOT / "results" / "phase-2" / "timing-check"


def best_of_four(d, cap):
    plans = [f(d, cap) for f in HEURISTICS.values()]
    return min(plans, key=lambda a: a.max())


def workloads(pods, nodes, sizes, draws):
    peaks = snapshot_times(pods, 24)
    for node in nodes:
        for t in peaks:
            yield node, f"snapshot_t{t}", _make(f"snapshot_t{t}", pods[(pods.creation_time <= t) & (pods.deletion_time > t)], node)
        for n in sizes:
            for s in range(draws):
                yield node, f"sample_n{n}_s{s}", _make(f"sample_n{n}_s{s}", pods.sample(n=n, random_state=s), node)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nodes", nargs="+", default=["V100M16", "P100"])
    p.add_argument("--sizes", type=int, nargs="+", default=[100, 400])
    p.add_argument("--draws", type=int, default=10)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--time-limit", type=float, default=30)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--force", action="store_true", help="time even if the machine is busy or on battery")
    a = p.parse_args()

    problems = quiet_problems()
    if problems and not a.force:
        p.error("machine not quiet: " + "; ".join(problems) + " (or pass --force)")
    minima = pd.read_csv(MINIMA).set_index(["node_type", "instance"])
    pods = load_pods()
    a.output.mkdir(parents=True, exist_ok=True)
    before = machine()
    rows = []
    for node, name, inst in workloads(pods, modal_configurations(a.nodes), a.sizes, a.draws):
        d, cap = inst.demand, node.capacity
        start = best_of_four(d, cap)
        K, lb = check(start, d, cap), lower_bound(d, cap)
        calls = {"first_fit": lambda: HEURISTICS["first_fit"](d, cap),
                 "best_fit": lambda: HEURISTICS["best_fit"](d, cap),
                 "best_of_four": lambda: best_of_four(d, cap),
                 "highs_ilp": lambda: solve_ilp(d, cap, K, lb, time_limit=a.time_limit, threads=1,
                                                warm_assign=start)}
        known = minima.loc[(node.name, name)]
        assert known.jobs_sha256 == hashlib.sha256("\n".join(inst.jobs.name).encode()).hexdigest()
        for method, (result, st) in compare(calls, repeats=a.repeats).items():
            row = dict(node_type=node.name, instance=name, kind=name.split("_")[0], n_jobs=len(d),
                       method=method, median_ms=st["median_s"] * 1e3, q1_ms=st["q1_s"] * 1e3,
                       q3_ms=st["q3_s"] * 1e3, rel_spread=st["rel_spread"], first_call_ms=st["first_call_s"] * 1e3,
                       repeats=st["repeats"], loops=st["loops"], proven_minimum=int(known.optimized))
            if method == "highs_ilp":
                nodes = result["nodes"] if result["nodes"] is not None else K
                assert lb <= result["bound"] <= known.optimized <= nodes <= K
                row.update(nodes=nodes, status=result["status"], build_ms=result["build_s"] * 1e3,
                           engine_ms=result["engine_s"] * 1e3, at_minimum=nodes == known.optimized)
            else:
                row.update(nodes=check(result, d, cap), at_minimum=check(result, d, cap) == known.optimized)
            rows.append(row)
        print(f"{node.name:8} {name:22} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.output / "timings.csv", index=False)
    after = machine()
    (a.output / "machine.json").write_text(json.dumps(dict(before=before, after=after, quiet_problems=problems,
                                                           args={k: str(v) for k, v in vars(a).items()}), indent=2) + "\n")
    df["single_shot_error"] = (df.first_call_ms - df.median_ms).abs() / df.median_ms
    summary = df.groupby(["kind", "method"]).agg(
        cases=("median_ms", "size"), median_ms=("median_ms", "median"), mean_ms=("median_ms", "mean"),
        p90_ms=("median_ms", lambda s: s.quantile(.9)), typical_spread=("rel_spread", "median"),
        worst_spread=("rel_spread", "max"), single_shot_error_p90=("single_shot_error", lambda s: s.quantile(.9)),
        at_minimum=("at_minimum", "mean"))
    print("\nMachine:", {k: before[k] for k in ("chip", "power", "low_power_mode", "load_1min")},
          "-> load after", after["load_1min"])
    if problems:
        print("WARNING, timed on a busy machine:", "; ".join(problems))
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
