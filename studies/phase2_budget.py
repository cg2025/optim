"""Select fixed and randomized policies with a mean waiting-time budget."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import modal_configurations, sampled_instances
from studies.phase2 import OUT, clock, inputs, simulate_on
from studies.phase2_extensions import MODELS

BUDGETS = (0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 120, 160, 200)


def choose(nodes, waits, budget, randomized):
    """Solve the two-row LP by vertex enumeration, with shorter waits breaking ties.

    A vertex either picks one feasible policy or spends the full budget on
    a pair that straddles it. A fixed policy can use only the first case.
    """
    lo = np.flatnonzero(waits <= budget)
    if not len(lo):
        raise ValueError("No policy meets this waiting budget")
    best = lo[np.lexsort((waits[lo], nodes[lo]))[0]]
    weights = np.zeros_like(waits, dtype=float)
    weights[best] = 1
    hi = np.flatnonzero((waits > budget) & (nodes < nodes[best]))
    if randomized and len(hi):
        below = lo[waits[lo] < budget]
        if not len(below):
            return weights
        alpha = (budget - waits[below, None]) / (waits[hi] - waits[below, None])
        y = (1 - alpha) * nodes[below, None] + alpha * nodes[hi]
        i, j = np.unravel_index(y.argmin(), y.shape)
        if y[i, j] < nodes[best] - 1e-10:
            weights[best] = 0
            weights[below[i]] = 1 - alpha[i, j]
            weights[hi[j]] = alpha[i, j]
    if (
        (weights < 0).any()
        or not np.isclose(weights.sum(), 1)
        or weights @ waits > budget + 1e-8
    ):
        raise ValueError("Invalid policy weights")
    return weights


def policies(out):
    """All ILP settings and immediate baselines on common Poisson streams."""
    single = pd.read_csv(out / "runs.csv.gz")
    single["k"] = np.where(single.policy == "k", single.value, 0)
    single["m"] = np.where(single.policy == "m", single.value, 0)
    hybrid = pd.read_csv(out / "hybrid.csv.gz")
    hybrid["policy"] = "hybrid"
    cols = [
        "model",
        "seed",
        "jobs",
        "offline",
        "policy",
        "k",
        "m",
        "mean_wait",
        "nodes",
    ]
    return pd.concat(
        [x.loc[x.model.isin(MODELS), cols] for x in (single, hybrid)],
        ignore_index=True,
    )


def evaluate(data):
    """Fit on four folds, integrate the mixture on held-out seeds exactly."""
    records = []
    for model, g in data.groupby("model"):
        policy = ["policy", "k", "m"]
        pivot = g.pivot(
            index="seed", columns=policy, values=["nodes", "mean_wait", "jobs"]
        )
        if pivot.isna().any().any() or (pivot.jobs.nunique(axis=1) != 1).any():
            raise ValueError("Mismatched workload grid")
        y = pivot.nodes.to_numpy()
        w = pivot.mean_wait.to_numpy()
        jobs = pivot.jobs.iloc[:, 0].to_numpy()
        if len(jobs) < 2:
            raise ValueError("Training and evaluation need at least two streams")
        folds = pivot.index.to_numpy() % min(5, len(jobs))
        for fold in np.unique(folds):
            train = folds != fold
            costs = y[train].mean(axis=0)
            waits = np.average(w[train], weights=jobs[train], axis=0)
            for budget in BUDGETS:
                for randomized in (False, True):
                    q = choose(costs, waits, budget, randomized)
                    for i in np.flatnonzero(q):
                        rule, k, m = pivot.nodes.columns[i]
                        records.append(
                            {
                                "model": model,
                                "fold": fold,
                                "budget": budget,
                                "selector": "Mix" if randomized else "Fixed",
                                "policy": rule,
                                "k": k,
                                "m": m,
                                "weight": q[i],
                                "train_wait": waits[i],
                                "train_nodes": costs[i],
                                "test_jobs": int(jobs[~train].sum()),
                                "test_streams": int((~train).sum()),
                                "test_wait": np.average(
                                    w[~train, i], weights=jobs[~train]
                                ),
                                "test_nodes": y[~train, i].mean(),
                            }
                        )
    return pd.DataFrame(records)


def aggregate(r):
    data = r.copy()
    data["y"] = data.weight * data.test_nodes * data.test_streams
    data["w"] = data.weight * data.test_wait * data.test_jobs
    data["streams"] = data.test_streams * data.weight
    data["jobs"] = data.test_jobs * data.weight
    groups = data.groupby(["model", "budget", "selector"])[
        ["y", "w", "jobs", "streams"]
    ].sum()
    return groups.assign(
        nodes=groups.y / groups.streams, wait=groups.w / groups.jobs
    ).reset_index()


def refine(task):
    """Fill four gaps in the count grid to test sensitivity to coarse spacing."""
    node, seed, cfg = task
    pods, table = inputs()
    inst = sampled_instances(pods, node, [cfg["requested"]], [seed])[0]
    ref = table.loc[node.name, inst.name]
    d = inst.demand
    ts = clock(seed, len(d), cfg["clock_seed"])
    rows = []
    for k in [30, 50, 60, 70]:
        y, w, _ = simulate_on(d, node, ts, "k", k, np.inf)
        if y < ref.optimized or not ref.certified:
            raise ValueError("Invalid reference minimum")
        rows.append((node.name, seed, len(d), ref.optimized, "k", k, 0, w.mean(), y))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    cfg = json.loads((args.output / "config.json").read_text())
    tasks = [
        (n, s, cfg) for s in range(cfg["draws"]) for n in modal_configurations(MODELS)
    ]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, block in enumerate(pool.map(refine, tasks), 1):
            rows.extend(block)
            if i % 20 == 0:
                print(f"{i}/{len(tasks)} streams", flush=True)
    pd.DataFrame(
        rows,
        columns=[
            "model",
            "seed",
            "jobs",
            "offline",
            "policy",
            "k",
            "m",
            "mean_wait",
            "nodes",
        ],
    ).to_csv(
        args.output / "refined.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
