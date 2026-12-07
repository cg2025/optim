"""Vary only the silence required to dispatch a partial batch."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import modal_configurations, sampled_instances
from placement.online import batches
from studies.phase2 import OUT, clock, inputs, simulate_on
from studies.phase2_extensions import MODELS
from studies.phase2_trace import IDLE_SECONDS, block_data
from studies.phase2_trace_report import replay

# Tail probabilities under the normalized exponential clock, plus no cutoff.
TAILS = (0.05, 0.01, 0.001, 0.0001, 0.0)


TRACE_CUTOFFS = (5, 15, IDLE_SECONDS / 60, 60, np.inf)


def run(task):
    node, source, index, cfg, reference = task
    pods, table = inputs()
    if source == "Poisson":
        inst = sampled_instances(pods, node, [cfg["requested"]], [index])[0]
        ref = table.loc[node.name, inst.name]
        digest = hashlib.sha256("\n".join(inst.jobs.name).encode()).hexdigest()
        if digest != ref.jobs_sha256 or not ref.certified:
            raise ValueError("Stage 1 workload mismatch")
        d = inst.demand
        t = clock(index, len(d), cfg["clock_seed"])
        choices = [(-np.log(p) if p else np.inf, p) for p in TAILS]
    else:
        d, t = block_data(pods.sort_values("creation_time", kind="stable"), node, index)
        choices = [(60 * minutes, np.nan) for minutes in TRACE_CUTOFFS]
    scale = 1 if source == "Poisson" else 3600
    cache, costs, result = {}, {}, []
    reference_index = 4 if source == "Poisson" else 2
    for i in sorted(range(5), key=lambda j: j != reference_index):
        idle, tail = choices[i]
        events = list(batches(t, "k", 80, idle))
        key = tuple(b.stop for b in events)
        w = np.repeat([b.release for b in events], np.diff((0, *key))) - t
        np.testing.assert_allclose(w, 3600 * replay(t, "k", 80, 0, idle), atol=1e-8)
        y, mean, jobs, offline = reference
        if i == reference_index and (
            costs.setdefault(key, y) != y
            or jobs != len(d)
            or abs(w.mean() / scale - mean) > 1e-8
        ):
            raise ValueError("Reference does not match the original sweep")
        if key not in costs:
            costs[key], actual, _ = simulate_on(d, node, t, "k", 80, idle, cache=cache)
            np.testing.assert_allclose(w, actual)
        if costs[key] < offline:
            raise ValueError("Invalid placement or wait")
        result.append(
            {
                "source": source,
                "model": node.name,
                "stream": index,
                "jobs": len(d),
                "policy": "k",
                "k": 80,
                "m": 0,
                "tail": tail,
                "idle_limit": idle / scale,
                "batches": len(events),
                "idle_releases": sum(b.reason == "idle" for b in events),
                "nodes": costs[key],
                "offline": offline,
                "mean_wait": w.mean() / scale,
                "max_wait": w.max() / scale,
            }
        )
    return result


def tasks(out):
    cfg = json.loads((out / "config.json").read_text())
    if cfg["idle"] is not None or cfg["idle_policies"]:
        raise ValueError("Expected pure Poisson Count")
    sim = pd.read_csv(out / "runs.csv.gz").query("policy=='k' and value==80")
    trace = (
        pd.read_csv(out / "trace_sweeps.csv.gz")
        .query("policy=='k' and k==80")
        .rename(columns={"start": "seed", "mean_hours": "mean_wait"})
    )
    for source, frame in [("Poisson", sim), ("OpenB", trace)]:
        for node in modal_configurations(MODELS):
            groups = frame[frame.model == node.name].groupby("seed")
            expected = (
                range(cfg["draws"])
                if source == "Poisson"
                else range(0, len(inputs()[0]), 400)
            )
            if set(groups.groups) != set(expected):
                raise ValueError("Missing reference streams")
            for index, group in groups:
                if len(group) != 1:
                    raise ValueError("Duplicate count reference")
                r = group.iloc[0]
                yield (
                    node,
                    source,
                    index,
                    cfg,
                    (r.nodes, r.mean_wait, r.jobs, r.offline),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    work = list(tasks(args.output))
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, part in enumerate(pool.map(run, work), 1):
            rows.extend(part)
            if i % 20 == 0 or i == len(work):
                print(f"{i}/{len(work)} streams", flush=True)
    pd.DataFrame(rows).to_csv(
        args.output / "idle.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
