"""Compare detailed OpenB frontiers against block-matched Poisson clocks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import load_pods, modal_configurations
from studies.phase2 import OUT, simulate_on
from studies.phase2_extensions import MODELS
from studies.phase2_trace import COUNTS, HOURS, IDLE_SECONDS, block_data, dispatch
from studies.phase2_trace_report import replay

K = sorted(set(COUNTS) | {4, 6, 7, 9, 12, 15, 25, 30})
M = sorted(
    set(HOURS)
    | {m / 60 for m in (4, 6, 7, 9, 12, 14, 16, 18, 22, 25, 28, 35, 40, 50, 55)}
)
REPEATS = 5


def grid():
    for k in K:
        yield "k", k, 0
    for m in M:
        yield "m", 0, m
        for k in K:
            yield "hybrid", k, m


def conditioned(t, start, rep):
    """Condition on first and last submission and the number in between."""
    rng = np.random.default_rng([657, start, rep])
    return np.r_[t[0], np.sort(rng.uniform(t[0], t[-1], size=len(t) - 2)), t[-1]]


def run(task, placements=None):
    node, start, out, rep = task
    pods = load_pods().sort_values("creation_time", kind="stable")
    d, original = block_data(pods, node, start)
    idle = IDLE_SECONDS
    ref = pd.read_csv(out / "trace_sweeps.csv.gz", converters={"m": float})
    ref = ref[(ref.model == node.name) & (ref.start == start)]
    counts = {} if placements is None else placements
    for r in ref.itertuples():
        sig = tuple(b.stop for b in dispatch(original, r.policy, r.k, r.m, idle))
        if counts.setdefault(sig, r.nodes) != r.nodes or r.jobs != len(d):
            raise ValueError("Conflicting reference placements")
    offline = ref.offline.unique().item()
    t = original if rep == 0 else conditioned(original, start, rep)
    if rep:
        idle = np.inf
    cache = {}
    rows = []
    for policy, k, m in grid():
        events = dispatch(t, policy, k, m, idle)
        key = tuple(b.stop for b in events)
        w = (np.repeat([b.release for b in events], np.diff((0, *key))) - t) / 3600
        if key not in counts:
            value = {"k": k, "m": m * 3600, "hybrid": (k, m * 3600)}[policy]
            y, actual, _ = simulate_on(d, node, t, policy, value, idle, cache=cache)
            np.testing.assert_allclose(w, actual / 3600, atol=1e-8)
            counts[key] = y
        if counts[key] < offline or not np.allclose(
            w, replay(t, policy, k, m, idle), atol=1e-8, rtol=0
        ):
            raise ValueError("Invalid matched replay")
        rows.append(
            {
                "model": node.name,
                "start": start,
                "rep": rep,
                "jobs": len(d),
                "policy": policy,
                "k": k,
                "m": m,
                "nodes": counts[key],
                "offline": offline,
                "mean_hours": w.mean(),
                "max_hours": w.max(),
                "p95_hours": np.quantile(w, 0.95),
                "batches": len(events),
                "idle": sum(e.reason == "idle" for e in events),
            }
        )
    return rows


def run_block(task):
    """Share a placement for identical partitions of one ordered workload."""
    node, start, out, repeats = task
    counts = {}
    return [
        row
        for rep in range(repeats + 1)
        for row in run((node, start, out, rep), counts)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()
    tasks = [
        (n, s, args.output, args.repeats)
        for s in range(0, len(load_pods()), 400)
        for n in modal_configurations(MODELS)
    ]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run_block, task) for task in tasks]
        for i, f in enumerate(as_completed(jobs), 1):
            rows.extend(f.result())
            print(f"{i}/{len(jobs)} blocks", flush=True)
    pd.DataFrame(rows).sort_values(
        ["model", "rep", "start", "policy", "k", "m"]
    ).to_csv(
        args.output / "frontier_runs.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
