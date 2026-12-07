"""Run the full count-by-deadline grid on the same OpenB streams as Phase 2."""

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import modal_configurations, sampled_instances
from placement.online import batches
from studies.phase2 import OUT, clock, inputs, simulate_on


@lru_cache(maxsize=1)
def baseline(folder):
    raw = pd.read_csv(folder / "runs.csv.gz")
    return raw[raw.policy.isin(["k", "m"])].set_index(["model", "seed"]).sort_index()


def run(task):
    folder, cfg, node, seed = task
    pods, table = inputs()
    inst = sampled_instances(pods, node, [cfg["requested"]], [seed])[0]
    ref = table.loc[node.name, inst.name]
    digest = hashlib.sha256("\n".join(inst.jobs.name).encode()).hexdigest()
    if digest != ref.jobs_sha256 or not ref.certified:
        raise ValueError("Stage 1 workload mismatch")
    demand = inst.demand
    times = clock(seed, len(demand), cfg["clock_seed"])
    idle = np.inf
    # Identical boundaries imply identical ordered ILPs, regardless of when
    # they dispatch. Only reuse node counts. Recompute every job's delay.
    counts = {}
    for r in baseline(folder).loc[node.name, seed].itertuples():
        partition = tuple(b.stop for b in batches(times, r.policy, r.value, idle))
        if counts.setdefault(partition, r.nodes) != r.nodes:
            raise ValueError("Different placements for the same batch sequence")
    cache = {}
    rows = []
    for k in cfg["k"]:
        for m in cfg["m"]:
            events = list(batches(times, "hybrid", (k, m), idle))
            partition = tuple(b.stop for b in events)
            w = np.repeat([b.release for b in events], np.diff((0, *partition))) - times
            if partition not in counts:
                y, actual, _ = simulate_on(
                    demand, node, times, "hybrid", (k, m), idle, cache=cache
                )
                np.testing.assert_allclose(actual, w)
                counts[partition] = y
            y = counts[partition]
            if y < ref.optimized or w.min() < 0 or w.max() > m + 1e-8:
                raise RuntimeError("Inconsistent hybrid result")
            reasons = Counter(b.reason for b in events)
            rows.append(
                {
                    "model": node.name,
                    "seed": seed,
                    "jobs": len(times),
                    "offline": int(ref.optimized),
                    "k": k,
                    "m": m,
                    "nodes": y,
                    "mean_wait": w.mean(),
                    "p95_wait": np.quantile(w, 0.95),
                    **{
                        name: reasons[name]
                        for name in ("count", "timer", "idle", "end")
                    },
                }
            )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    cfg = json.loads((a.output / "config.json").read_text())
    tasks = [
        (a.output, cfg, n, i)
        for n in modal_configurations(cfg["nodes"])
        for i in range(cfg["draws"])
    ]
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for i, block in enumerate(pool.map(run, tasks), 1):
            rows.extend(block)
            if i % 10 == 0:
                print(
                    f"{i}/{len(tasks)} streams in {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    if len(rows) != len(tasks) * len(cfg["k"]) * len(cfg["m"]):
        raise RuntimeError("Incomplete hybrid grid")
    pd.DataFrame(rows).to_csv(
        a.output / "hybrid.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
