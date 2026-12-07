"""Replay consecutive OpenB requests with their original submission times."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import _make, load_pods, modal_configurations
from placement.heuristics import best_fit, check, first_fit
from placement.online import batches
from studies.phase2 import OUT, simulate_on
from studies.phase2_extensions import MODELS


def median_gaps(pods):
    """Compare adjacent raw gaps with gaps after sampling, before GPU filtering."""
    sampled = [
        np.diff(np.sort(pods.sample(n=400, random_state=seed).creation_time))
        for seed in range(100)
    ]
    return np.median(np.diff(np.sort(pods.creation_time))), np.median(
        np.concatenate(sampled)
    )


COUNTS = [1, 2, 3, 5, 8, 10, 20, 40, 80, 160, 400]
MINUTES = [0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60]
HOURS = [m / 60 for m in MINUTES]
IDLE_SECONDS = 30 * 60


def settings():
    for k in COUNTS:
        yield "k", k, 0
    for m in HOURS:
        yield "m", 0, m
        for k in COUNTS:
            yield "hybrid", k, m


def block_data(pods, node, start):
    block = pods.iloc[start : start + 400]
    inst = _make(f"block{start}", block, node)
    times = (
        block.set_index("name")
        .loc[inst.jobs.name, "creation_time"]
        .to_numpy(dtype=float)
    )
    return inst.demand, times - times[0]


def dispatch(times, policy, k, m, idle):
    value = {"k": k, "m": m * 3600, "hybrid": (k, m * 3600)}[policy]
    return list(batches(times, policy, value, idle))


def run(task):
    node, start = task
    pods = load_pods().sort_values("creation_time", kind="stable")
    d, times = block_data(pods, node, start)
    grid = []
    cache, counts = {}, {}
    ff = check(first_fit(d, node.capacity), d, node.capacity)
    bf = check(best_fit(d, node.capacity), d, node.capacity)
    base = {
        "model": node.name,
        "start": start,
        "requested": min(400, len(pods) - start),
        "jobs": len(d),
        "first_fit": ff,
        "best_fit": bf,
    }

    def place(policy, k, m, idle):
        events = dispatch(times, policy, k, m, idle)
        key = tuple(b.stop for b in events)
        w = (np.repeat([b.release for b in events], np.diff((0, *key))) - times) / 3600
        if key not in counts:
            if len(key) == len(d):
                counts[key] = bf
            else:
                value = {"k": k, "m": m * 3600, "hybrid": (k, m * 3600)}[policy]
                y, measured, _ = simulate_on(
                    d, node, times, policy, value, idle, cache=cache
                )
                np.testing.assert_allclose(measured / 3600, w)
                counts[key] = y
        if w.min() < 0 or (policy != "k" and w.max() > m + 1e-8):
            raise ValueError("Invalid trace waits")
        return dict(
            base,
            nodes=counts[key],
            mean_hours=w.mean(),
            max_hours=w.max(),
            idle=sum(b.reason == "idle" for b in events),
            over_60min=int((w > 1).sum()),
        )

    idle = IDLE_SECONDS
    base["offline"] = place("k", len(d), 0, np.inf)["nodes"]
    for policy, k, m in settings():
        stats = place(policy, k, m, idle)
        grid.append(dict(stats, policy=policy, k=k, m=m))
    if any(r["nodes"] < base["offline"] for r in grid):
        raise ValueError("Below the single-batch optimum")
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    full, sampled = median_gaps(load_pods())
    print(f"Median gap in seconds, full trace {full:g}, sampled {sampled:g}")
    tasks = [
        (node, start)
        for start in range(0, len(load_pods()), 400)
        for node in modal_configurations(MODELS)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        blocks = list(pool.map(run, tasks))
    grid = pd.DataFrame([r for part in blocks for r in part])
    if len(grid) != len(tasks) * len(list(settings())):
        raise ValueError("Missing trace runs")
    grid.to_csv(
        args.output / "trace_sweeps.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
