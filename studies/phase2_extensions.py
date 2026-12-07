"""Matched placement, trigger and arrival-clock experiments on two GPU models."""

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import modal_configurations, sampled_instances
from placement.heuristics import best_fit, check, first_fit, size_order
from placement.online import batches
from studies.hybrid import baseline
from studies.phase2 import OUT, clock, inputs, simulate_on

MODELS = ("V100M16", "P100")
ANCHORS = (40, 80)


def sorted_batch(demand, cap, events):
    """Sort within each release, retaining a single cluster for the whole run."""
    order = np.concatenate(
        [b.start + size_order(demand[b.start : b.stop], cap) for b in events]
    )
    if not np.array_equal(np.sort(order), np.arange(len(demand))):
        raise ValueError("Invalid permutation")
    ordered = demand[order]
    for fn, name in [(first_fit, "FFD"), (best_fit, "BFD")]:
        yield name, check(fn(ordered, cap), ordered, cap)


def clocks(seed, n, clock_seed):
    yield "Poisson", clock(seed, n, clock_seed)
    # Gamma shape 1/4 and scale 4 give mean 1 and standard deviation 2.
    rng = np.random.default_rng([clock_seed, seed, 1])
    yield "Gamma", rng.gamma(0.25, 4, n).cumsum()
    # Keep adjacent gaps together. Only timing comes from this window.
    pods, _ = inputs()
    gaps = np.diff(np.sort(pods.creation_time))
    offset = np.random.default_rng([clock_seed, seed, 2]).integers(len(gaps) - n + 1)
    yield "OpenB", (gaps[offset : offset + n] / gaps.mean()).cumsum()


def scenarios(kind, cfg):
    if kind == "Poisson":
        for k in cfg["k"]:
            yield "k", k, 0, False
    for k in ANCHORS:
        if kind != "Poisson":
            yield "k", k, 0, True
        for rule in ("m", "hybrid"):
            yield rule, k if rule != "m" else 0, k - 1, False


@lru_cache(maxsize=1)
def original_hybrids(folder):
    return (
        pd.read_csv(folder / "hybrid.csv.gz").set_index(["model", "seed"]).sort_index()
    )


def known_partitions(folder, model, seed, ts, cfg):
    """Reuse the original result whenever either main sweep saw the partition."""
    counts = {}
    for r in baseline(folder).loc[model, seed].itertuples():
        key = tuple(b.stop for b in batches(ts, r.policy, r.value, np.inf))
        if counts.setdefault(key, r.nodes) != r.nodes:
            raise RuntimeError("Inconsistent cached partition")
    for r in original_hybrids(folder).loc[model, seed].itertuples():
        key = tuple(b.stop for b in batches(ts, "hybrid", (r.k, r.m), np.inf))
        if counts.setdefault(key, r.nodes) != r.nodes:
            raise RuntimeError("Inconsistent original hybrid partition")
    return counts


def run(task):
    folder, cfg, node, seed = task
    pods, table = inputs()
    inst = sampled_instances(pods, node, [cfg["requested"]], [seed])[0]
    ref = table.loc[node.name, inst.name]
    digest = hashlib.sha256("\n".join(inst.jobs.name).encode()).hexdigest()
    if digest != ref.jobs_sha256 or not ref.certified:
        raise ValueError("Stage 1 workload mismatch")
    d, cap = inst.demand, node.capacity
    cache, rows = {}, []
    ts = clock(seed, len(d), cfg["clock_seed"])
    counts = known_partitions(folder, node.name, seed, ts, cfg)
    for kind, ts in clocks(seed, len(d), cfg["clock_seed"]):
        for rule, k, m, cutoff in scenarios(kind, cfg):
            value = {"k": k, "m": m}.get(rule, (k, m))
            idle = cfg["sensitivity_idle"] if cutoff else np.inf
            events = list(batches(ts, rule, value, idle))
            key = tuple(b.stop for b in events)
            w = np.repeat([b.release for b in events], np.diff((0, *key))) - ts
            if key not in counts:
                y, actual, _ = simulate_on(d, node, ts, rule, value, idle, cache=cache)
                np.testing.assert_allclose(w, actual)
                counts[key] = y
            if w.min() < 0 or (rule in ("hybrid", "m") and w.max() > m + 1e-9):
                raise RuntimeError("Invalid wait")
            methods = [("ILP", counts[key])]
            if kind == "Poisson" and (
                rule == "k" or (m in (39, 79) and k in (0, m + 1))
            ):
                methods.extend(sorted_batch(d, cap, events))
            reasons = Counter(b.reason for b in events)
            stats = {
                "model": node.name,
                "seed": seed,
                "jobs": len(d),
                "offline": int(ref.optimized),
                "clock": kind,
                "policy": rule,
                "k": k,
                "m": m,
                "cutoff": cutoff,
                "mean_wait": w.mean(),
                "p95_wait": np.quantile(w, 0.95),
                "max_wait": w.max(),
                "over_m": int((w > m + 1e-9).sum()) if rule != "k" else 0,
                "batches": len(events),
                "idle": reasons["idle"],
                "end": reasons["end"],
            }
            for method, nodes in methods:
                if nodes < ref.optimized:
                    raise RuntimeError("Below certified optimum")
                rows.append(dict(stats, method=method, nodes=nodes))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    cfg = json.loads((args.output / "config.json").read_text())
    tasks = [
        (args.output, cfg, node, seed)
        for seed in range(cfg["draws"])
        for node in modal_configurations(MODELS)
    ]
    rows = []
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, t) for t in tasks]
        for i, f in enumerate(as_completed(futures), 1):
            rows.extend(f.result())
            if i % 10 == 0:
                print(
                    f"{i}/{len(tasks)} streams in {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    keys = ["model", "seed", "clock", "policy", "k", "m", "cutoff", "method"]
    frame = pd.DataFrame(rows).set_index(keys).sort_index()
    if not frame.index.is_unique:
        raise ValueError("Duplicate supplemental run")
    frame.to_csv(
        args.output / "extensions.csv.gz", compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    main()
