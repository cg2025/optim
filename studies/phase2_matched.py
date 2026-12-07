"""Compare Count and Timer at nearly equal mean waits, using arrivals alone to tune m."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import modal_configurations, sampled_instances
from placement.online import batches
from studies.phase2 import OUT, clock, inputs, simulate_on
from studies.phase2_extensions import MODELS, clocks
from studies.phase2_trace import IDLE_SECONDS, block_data
from studies.phase2_trace_report import replay

COUNTS = {
    "Poisson": (20, 40, 60, 80, 160),
    "Gamma": (40, 80),
    "OpenB": (2, 3, 5, 8),
}


def timer_mean(streams, m):
    """Integrate accumulated waiting time across all complete and partial batches."""
    total = 0.0
    for t in streams:
        ends = np.searchsorted(t, t + m, side="right")
        i = 0
        while i < len(t):
            j = ends[i]
            total += (j - i) * min(t[i] + m, t[-1])
            i = j
        total -= t.sum()
    return total / sum(map(len, streams))


def match(streams, target, ceiling=np.inf):
    """Wait can jump at a boundary. Keep the closest visited candidate."""
    lo, hi = 0.0, min(ceiling, max(t[-1] - t[0] for t in streams))
    best = (np.inf, 0.0)
    for _ in range(30):
        m = (lo + hi) / 2
        wait = timer_mean(streams, m)
        best = min(best, (abs(wait - target), m))
        if wait < target:
            lo = m
        else:
            hi = m
    return best[1]


def arrivals(source, index, n, cfg):
    if source == "Poisson":
        return clock(index, n, cfg["clock_seed"])
    return next(t for name, t in clocks(index, n, cfg["clock_seed"]) if name == source)


def design(out):
    cfg = json.loads((out / "config.json").read_text())
    base = (
        pd.read_csv(out / "runs.csv.gz")
        .query("policy=='k'")
        .rename(columns={"value": "k"})
    )
    extra = pd.read_csv(out / "extensions.csv.gz").query(
        "policy=='k' and method=='ILP' and clock=='Gamma'"
    )
    real = (
        pd.read_csv(out / "trace_sweeps.csv.gz")
        .query("policy=='k'")
        .rename(columns={"start": "seed", "mean_hours": "mean_wait"})
    )
    frames = {
        "Poisson": pd.concat([base, pd.read_csv(out / "refined.csv.gz")]),
        "Gamma": extra,
        "OpenB": real,
    }
    pods = inputs()[0].sort_values("creation_time", kind="stable")
    for source, counts in COUNTS.items():
        for node in modal_configurations(MODELS):
            frame = frames[source]
            group = frame[(frame.model == node.name) & frame.k.isin(counts)]
            streams = {}
            for index, g in group.groupby("seed"):
                if set(g.k) != set(counts) or len(g) != len(counts):
                    raise ValueError("Incomplete Count reference")
                if source == "OpenB":
                    t = block_data(pods, node, index)[1] / 3600
                else:
                    t = arrivals(source, index, g.jobs.iloc[0], cfg)
                streams[index] = t
            expected = (
                range(0, len(pods), 400) if source == "OpenB" else range(cfg["draws"])
            )
            if set(streams) != set(expected):
                raise ValueError("Missing paired workloads")
            deadlines = {}
            for k in counts:
                a = group[group.k == k]
                deadlines[k] = match(
                    list(streams.values()),
                    np.average(a.mean_wait, weights=a.jobs),
                    1 if source == "OpenB" else np.inf,
                )
            for index, g in group.groupby("seed"):
                refs = {r.k: (r.nodes, r.mean_wait, r.offline) for r in g.itertuples()}
                yield node, source, index, streams[index], deadlines, refs, cfg


def run(task):
    node, source, index, t, deadlines, refs, cfg = task
    pods, _ = inputs()
    if source == "OpenB":
        d = block_data(pods.sort_values("creation_time", kind="stable"), node, index)[0]
        idle = IDLE_SECONDS / 3600
    else:
        d = sampled_instances(pods, node, [cfg["requested"]], [index])[0].demand
        idle = np.inf if source == "Poisson" else cfg["sensitivity_idle"]
    cache, rows = {}, []
    for k, m in deadlines.items():
        count_nodes, count_wait, offline = refs[k]
        count_w = replay(t, "k", k, 0, idle) * 3600
        y, w, stats = simulate_on(d, node, t, "m", m, np.inf, cache=cache)
        np.testing.assert_allclose(
            w, 3600 * replay(t, "m", 0, m / 3600, np.inf), atol=1e-8
        )
        if (
            abs(count_w.mean() - count_wait) > 1e-8
            or stats["idle"]
            or y < offline
            or w.max() > m + 1e-8
        ):
            raise ValueError("Unmatched placement or clock")
        rows.append(
            {
                "source": source,
                "model": node.name,
                "stream": index,
                "jobs": len(t),
                "k": k,
                "m": m,
                "count_nodes": count_nodes,
                "timer_nodes": y,
                "count_wait": count_wait,
                "timer_wait": w.mean(),
                "count_max": count_w.max(),
                "timer_max": w.max(),
                "count_batches": len(list(batches(t, "k", k, idle))),
                "timer_batches": stats["timer"] + stats["end"],
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    work = list(design(args.output))
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, part in enumerate(pool.map(run, work), 1):
            rows.extend(part)
            if i % 40 == 0 or i == len(work):
                print(f"{i}/{len(work)} streams", flush=True)
    pd.DataFrame(rows).to_csv(
        args.output / "matched.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
