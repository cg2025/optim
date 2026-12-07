"""Check fixed thresholds on nested prefixes of the Stage 1 scaling workloads."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import load_pods, modal_configurations, sampled_instances
from studies.phase2 import CLOCK_SEED, OUT, clock, simulate_on
from studies.phase2 import inputs as main_inputs
from studies.phase2_budget import policies
from studies.phase2_extensions import MODELS

SIZES = [100, 200, 400, 800, 1600, 3200]
DRAWS = 20
SETTINGS = [("k", 80), ("m", 79), ("hybrid", (80, 79))]


@lru_cache(maxsize=1)
def inputs():
    ref = pd.read_csv(OUT / "scale_reference.csv.gz").set_index(
        ["node_type", "instance"]
    )
    if not ref.index.is_unique:
        raise ValueError("Duplicate Stage 1 scaling reference")
    return load_pods(), ref


def run(task):
    node, seed = task
    pods, ref = inputs()
    streams = sampled_instances(pods, node, SIZES, [seed])
    largest = streams[-1].demand
    cache = {}
    rows = []
    for size, inst in zip(SIZES, streams):
        bench = ref.loc[node.name, inst.name]
        digest = hashlib.sha256("\n".join(inst.jobs.name).encode()).hexdigest()
        if digest != bench.jobs_sha256 or not bench.certified:
            raise ValueError("Missing Stage 1 reference")
        d = inst.demand
        if not np.array_equal(d, largest[: len(d)]):
            raise ValueError("Non-nested workload")
        ts = clock(seed, len(d))
        for policy, v in SETTINGS:
            y, w, _ = simulate_on(d, node, ts, policy, v, np.inf, cache=cache)
            if y < bench.optimized:
                raise RuntimeError("Below certified minimum")
            rows.append(
                {
                    "model": node.name,
                    "seed": seed,
                    "requested": size,
                    "jobs": len(d),
                    "policy": policy,
                    "nodes": y,
                    "first_fit": bench.first_fit,
                    "best_fit": bench.best_fit,
                    "offline": bench.optimized,
                    "mean_wait": w.mean(),
                    "max_wait": w.max(),
                }
            )
    return rows


def paired_scale(frame, out):
    """Use the original measurement wherever the main sweep tested the same stream."""
    cfg = json.loads((out / "config.json").read_text())
    if (
        cfg["clock_seed"] != CLOCK_SEED
        or cfg["idle"] is not None
        or cfg["idle_policies"]
    ):
        raise ValueError("Incompatible main clock")
    original = policies(out).query(
        "seed < @DRAWS and ((policy=='k' and k==80) or (policy=='m' and m==79) or (policy=='hybrid' and k==80 and m==79))"
    )
    result = frame.copy()
    _, reference = inputs()
    _, main = main_inputs()
    for row in original.itertuples():
        match = result[
            (result.model == row.model)
            & (result.requested == cfg["requested"])
            & (result.seed == row.seed)
            & (result.policy == row.policy)
        ]
        if len(match) != 1:
            raise ValueError("Missing shared scaling stream")
        run = match.iloc[0]
        cases = main.loc[row.model]
        key = cases[
            (cases.seed == row.seed) & (cases.requested == cfg["requested"])
        ].index.item()
        if (
            reference.loc[(row.model, key), "jobs_sha256"]
            != main.loc[(row.model, key), "jobs_sha256"]
            or run.jobs != row.jobs
            or run.offline != row.offline
            or abs(run.mean_wait - row.mean_wait) > 1e-8
        ):
            raise ValueError("Unmatched scaling workload or wait")
        result.loc[match.index, "nodes"] = row.nodes
    return result.sort_values(["model", "seed", "requested", "policy"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = [(node, s) for s in range(DRAWS) for node in modal_configurations(MODELS)]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, t) for t in tasks]
        for i, f in enumerate(as_completed(futures), 1):
            rows.extend(f.result())
            print(f"{i}/{len(tasks)} streams", flush=True)
    paired_scale(pd.DataFrame(rows), args.output).to_csv(
        args.output / "scale.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
