"""Paired online placement on the certified Stage 1 OpenB streams."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import highspy
import numpy as np
import pandas as pd

from placement.data import load_pods, modal_configurations, sampled_instances
from placement.heuristics import best_fit, check, first_fit
from placement.online import simulate
from studies import PROJECT_ROOT

OUT = PROJECT_ROOT / "results/phase-2"
NODES = ["V100M16", "P100", "G2", "V100M32", "G3", "T4", "A10"]
K = [1, 2, 5, 10, 20, 40, 80, 160, 240, 320, 400]
M = [0, 1, 4, 9, 19, 39, 79, 159, 239, 319, 399, 480]
IDLE = -np.log(0.001)
CLOCK_SEED = 657


@lru_cache(maxsize=1)
def inputs():
    table = pd.read_csv(PROJECT_ROOT / "results/stage-1-capped/cases.csv")
    table = table.set_index(["node_type", "instance"])
    if not table.index.is_unique:
        raise ValueError("Duplicate benchmark case")
    return load_pods(), table


def clock(seed, n, clock_seed=CLOCK_SEED):
    rng = np.random.default_rng([clock_seed, seed])
    return rng.exponential(size=n).cumsum()


def tie_break(model):
    return "best_fit_arrival" if model == "V100M16" else "best_fit_decreasing"


def simulate_on(demand, node, times, policy, value, idle, *, cache=None):
    """Use one tie-break per GPU across all clocks and batch settings."""
    return simulate(
        demand,
        node.capacity,
        times,
        policy,
        value,
        idle,
        cache=cache,
        prefer_arrival=tie_break(node.name) == "best_fit_arrival",
    )


def run(task):
    node, seed, size = task
    pods, table = inputs()
    inst = sampled_instances(pods, node, [size], [seed])[0]
    known = table.loc[node.name, inst.name]
    digest = hashlib.sha256("\n".join(inst.jobs.name).encode()).hexdigest()
    if digest != known.jobs_sha256 or not known.certified:
        raise ValueError(f"Unmatched Stage 1 workload {node.name} {inst.name}")
    d, cap = inst.demand, node.capacity
    ts = clock(seed, len(d))
    base = {
        "model": node.name,
        "seed": seed,
        "jobs": len(d),
        "offline": int(known.optimized),
    }
    rows = []
    waits = {}
    cache = {}
    for fn in (first_fit, best_fit):
        y = check(fn(d, cap), d, cap)
        if y != known[fn.__name__]:
            raise RuntimeError("Baseline differs from Stage 1")
        rows.append(
            dict(base, policy=fn.__name__, value=0, nodes=y, mean_wait=0, p95_wait=0)
        )
    for policy, grid in [("k", K), ("m", M)]:
        for value in grid:
            y, w, stats = simulate_on(d, node, ts, policy, value, np.inf, cache=cache)
            if y < known.optimized or (
                (policy, value) in {("k", 1), ("m", 0)}
                and (y != rows[1]["nodes"] or w.any())
            ):
                raise RuntimeError("Inconsistent placement")
            if policy == "k" and value >= len(d) and y != known.optimized:
                raise RuntimeError("Full batch differs from offline optimum")
            rows.append(
                dict(
                    base,
                    policy=policy,
                    value=value,
                    nodes=y,
                    mean_wait=w.mean(),
                    p95_wait=np.quantile(w, 0.95),
                    **stats,
                )
            )
            if node.name == "V100M16":
                waits[f"{policy}{value}"] = w
    return rows, waits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nodes", nargs="+", default=NODES)
    p.add_argument(
        "--draws", type=int, default=100, choices=range(1, 101), metavar="1..100"
    )
    p.add_argument("--size", type=int, default=400, choices=[100, 200, 400])
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    tasks = [
        (node, seed, args.size)
        for node in modal_configurations(args.nodes)
        for seed in range(args.draws)
    ]
    rows = []
    waits = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (block, samples) in enumerate(pool.map(run, tasks), 1):
            rows.extend(block)
            for key, w in samples.items():
                waits.setdefault(key, []).append(w)
            if i % 10 == 0 or i == len(tasks):
                print(
                    f"{i}/{len(tasks)} streams in {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    data = pd.DataFrame(rows).fillna(0)
    data.to_csv(
        out / "runs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    if waits:
        np.savez_compressed(
            out / "v100m16_waits.npz",
            **{k: np.concatenate(v) for k, v in waits.items()},
        )
    pods, _ = inputs()
    cfg = {
        "nodes": args.nodes,
        "draws": args.draws,
        "requested": args.size,
        "k": K,
        "m": M,
        "idle": None,
        "sensitivity_idle": IDLE,
        "idle_policies": [],
        "gap_seconds": np.diff(np.sort(pods.creation_time)).mean(),
        "clock_seed": CLOCK_SEED,
        "tie_break": {name: tie_break(name) for name in args.nodes},
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "highs": highspy.Highs().version(),
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(data.groupby(["policy", "value"]).nodes.mean())


if __name__ == "__main__":
    main()
