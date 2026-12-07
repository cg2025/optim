"""Standalone round deadlines for the two Poisson sweep panels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import modal_configurations, sampled_instances
from studies.phase2 import OUT, clock, inputs, simulate_on

DEADLINES = (0, 5, 10, 20, 40, 60, 80, 100, 120, 160, 200, 300, 400, 480)


def sweep(task):
    node, seed = task
    pods, cases = inputs()
    inst = sampled_instances(pods, node, [400], [seed])[0]
    case = cases.loc[node.name, inst.name]
    times = clock(seed, len(inst.demand))
    rows, cache = [], {}
    for m in DEADLINES:
        y, w, _ = simulate_on(inst.demand, node, times, "m", m, np.inf, cache=cache)
        if not case.certified or y < case.optimized or w.max() > m + 1e-8:
            raise ValueError("Invalid timer result")
        rows.append((node.name, seed, m, y, case.optimized, w.mean()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    out = parser.parse_args().output
    original = (
        pd.read_csv(out / "runs.csv.gz")
        .query("policy=='m'")
        .rename(columns={"value": "m"})
    )
    tasks = [
        (node, i)
        for node in modal_configurations(["P100", "V100M16"])
        for i in sorted(original.seed.unique())
    ]
    with ProcessPoolExecutor(6) as pool:
        rows = [row for batch in pool.map(sweep, tasks) for row in batch]
    df = pd.DataFrame(
        rows, columns=["model", "seed", "m", "nodes", "offline", "mean_wait"]
    )
    check = df.merge(original, on=["model", "seed", "m"], validate="1:1")
    assert (
        len(check) == 2 * len(tasks)
        and (check.nodes_x == check.nodes_y).all()
        and np.allclose(check.mean_wait_x, check.mean_wait_y)
    )
    df.to_csv(
        out / "deadlines.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
