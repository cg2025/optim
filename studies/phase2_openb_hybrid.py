"""Extend the recorded Timer and Hybrid sweeps on the same blocks."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from placement.data import load_pods, modal_configurations
from placement.online import batches
from studies.phase2 import simulate_on
from studies.phase2_extensions import MODELS
from studies.phase2_trace import block_data

LONG_TIMERS = (90, 120, 180, 240, 300, 360, 420, 450, 480, 600, 720, 840, 960)
COUNTS = (1, 2, 5, 10, 20, 40, 80, 160)


def design(pods):
    # A representative gap keeps long periods without submissions from
    # determining the deadline. Round the observed median to whole minutes.
    gap = round(np.median(np.diff(pods.creation_time)) / 60)
    if gap <= 0:
        raise ValueError("Expected a positive median gap in minutes")
    return {k: gap * (k - 1) for k in COUNTS}


def solve(task):
    node, start, settings, offline = task
    pods = load_pods().sort_values("creation_time", kind="stable")
    d, t = block_data(pods, node, start)
    rows = []
    cache = {}
    for policy, k, minutes in settings:
        value = (k, minutes * 60) if policy == "hybrid" else minutes * 60
        y, w, stats = simulate_on(d, node, t, policy, value, np.inf, cache=cache)
        events = list(batches(t, policy, value, np.inf))
        assert y >= offline and w.max() <= minutes * 60 + 1e-7 and not stats["idle"]
        for e in events:
            stop = min(e.start + k, len(t)) if policy == "hybrid" else len(t)
            end = min(t[stop - 1], t[e.start] + minutes * 60)
            assert np.isclose(end, e.release)
        rows.append(
            {
                "model": node.name,
                "start": start,
                "jobs": len(d),
                "policy": policy,
                "k": k,
                "m": minutes / 60,
                "nodes": y,
                "offline": offline,
                "mean_hours": w.mean() / 3600,
                "max_hours": w.max() / 3600,
                "p95_hours": np.quantile(w, 0.95) / 3600,
                "batches": len(events),
            }
        )
    return rows


def extend(raw, workers=5):
    pods = load_pods().sort_values("creation_time", kind="stable")
    nodes = modal_configurations(MODELS)
    starts = range(0, len(pods), 400)
    pairs = design(pods)
    known = {(r.k, round(60 * r.m)) for r in raw[raw.policy == "hybrid"].itertuples()}
    extra = [("hybrid", k, m) for k, m in pairs.items() if (k, m) not in known]
    timers = set((raw.loc[raw.policy == "m", "m"] * 60).round())
    extra.extend(("m", 0, m) for m in LONG_TIMERS if m not in timers)
    opt = raw.groupby(["model", "start"]).offline.first()
    tasks = [(n, s, extra, opt[n.name, s]) for n in nodes for s in starts]
    with ProcessPoolExecutor(workers) as pool:
        added = pd.DataFrame([row for group in pool.map(solve, tasks) for row in group])
    results = pd.concat([raw, added], ignore_index=True)
    results["hybrid_sweep"] = (results.policy == "hybrid") & (
        results.k.map(pairs) == (results.m * 60).round()
    )
    assert results.hybrid_sweep.sum() == len(tasks) * len(pairs)
    return results[(results.policy != "hybrid") | results.hybrid_sweep].copy()
