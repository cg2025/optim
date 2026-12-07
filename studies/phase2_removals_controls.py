"""Sensitivity to the sparse prefix and to synchronized job starts."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from placement.data import load_pods, modal_configurations
from studies.phase2 import OUT
from studies.phase2_extensions import MODELS
from studies.phase2_removals import (
    load_trace,
    online_rows,
    replay,
    run,
    schedule,
    settings,
)
from studies.phase2_removals_report import STYLES, frontier


def warm_start():
    """Use a common initial placement for jobs predating the last five weeks."""
    rows = []
    grid = settings()
    with ProcessPoolExecutor(6) as pool:
        for node in modal_configurations(MODELS):
            trace = load_trace(node, evaluation_days=35)
            rows.extend(online_rows(trace, pool, grid))
            print(node.name, trace.warmup, "initial jobs", flush=True)
    return pd.DataFrame(rows).sort_values(["model", "policy", "k", "minutes"])


def matched_control(trace, row):
    """Replay Best-Fit with exactly the same starts, job order and runtimes."""
    events = list(schedule(trace, row.policy, row.k, row.minutes))
    starts = np.repeat([b.release for b in events], [b.stop - b.start for b in events])
    waits = starts - trace.arrival
    np.testing.assert_allclose(waits.mean() / 3600, row.mean_hours, atol=1e-10)
    _, hours, peak = replay(replace(trace, arrival=starts), "best_fit", 0, 0)

    # Aggregate simultaneous events before taking peaks. Each resource yields a
    # necessary node count for this fixed start schedule, even with migration.
    times = np.r_[starts, starts + trace.runtime]
    _, index = np.unique(times, return_inverse=True)
    changes = np.zeros((index.max() + 1, 3), dtype=np.int64)
    np.add.at(changes, index, np.vstack([trace.demand, -trace.demand]))
    load = changes.cumsum(axis=0)
    cap = trace.node.capacity
    floor = ((load + cap - 1) // cap).max()
    if floor > min(peak, row.peak_nodes) or np.any(load[-1]) or np.any(load < 0):
        raise ValueError("Inconsistent aggregate resource use")
    return dict(
        **row._asdict(),
        max_wait_hours=waits.max() / 3600,
        max_simultaneous_starts=np.unique(starts, return_counts=True)[1].max(),
        peak_resource_bound=floor,
        matched_bf_hours=hours,
        matched_bf_peak=peak,
    )


def timing_controls():
    """Cover both frontiers and include the long-wait extremes as stress tests."""
    runs = pd.read_csv(OUT / "removals.csv")
    records = []
    for node in modal_configurations(MODELS):
        trace = load_trace(node)
        data = runs[runs.model == node.name]
        for policy in STYLES:
            group = data[data.policy == policy]
            indices = {group.mean_hours.idxmax()}
            for metric in ("node_hours", "peak_nodes"):
                indices.update(frontier(group, metric).index)
            for row in group.loc[sorted(indices)].itertuples(index=False):
                records.append(matched_control(trace, row))
    return pd.DataFrame(records)


def temporal_check():
    """Select on three weeks and evaluate frozen settings on the final two weeks.

    Both periods start from a common Best-Fit history. Training closes its
    last partial batch and stops billing at the split. Testing drains all jobs.
    """
    horizon = int(load_pods().deletion_time.max())
    start = horizon - 35 * 86400
    split = horizon - 14 * 86400
    grid = settings()
    records = []
    with ProcessPoolExecutor(4) as pool:
        for node in modal_configurations(MODELS):
            full = load_trace(node)
            cut = int(np.searchsorted(full.arrival, split))
            train = replace(
                full,
                demand=full.demand[:cut],
                arrival=full.arrival[:cut],
                runtime=full.runtime[:cut],
                warmup=int(np.searchsorted(full.arrival, start)),
                score_start=start,
                score_end=split,
            )
            test = replace(full, warmup=cut, score_start=split)
            scores = pd.DataFrame(online_rows(train, pool, grid))
            eligible = scores[scores.mean_hours <= 5 / 60]
            for objective in ("node_hours", "peak_nodes"):
                chosen = eligible.sort_values(
                    [objective, "mean_hours", "k", "minutes"]
                ).drop_duplicates("policy")
                for row in chosen.itertuples(index=False):
                    measured = run((test, row.policy, row.k, row.minutes))
                    records.append(
                        dict(
                            **measured,
                            objective=objective,
                            train_jobs=row.jobs,
                            train_mean_hours=row.mean_hours,
                            train_node_hours=row.node_hours,
                            train_peak_nodes=row.peak_nodes,
                        )
                    )
            print(node.name, "temporal comparison complete", flush=True)
    return pd.DataFrame(records)


if __name__ == "__main__":
    timing_controls().to_csv(OUT / "removals_matched.csv", index=False)
    warm_start().to_csv(OUT / "removals_warm.csv", index=False)
    temporal_check().to_csv(OUT / "removals_temporal.csv", index=False)
