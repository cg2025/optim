"""Replay OpenB continuously, releasing each job after its recorded runtime.

Run from the repository root with the saved OpenB threshold grid:
    python -m studies.phase2_removals
    python -m studies.phase2_removals_controls
    python -m studies.phase2_removals_report
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count, repeat

import numpy as np
import pandas as pd

from placement.data import NodeType, _make, load_pods, modal_configurations
from placement.heuristics import check
from placement.online import Batch, Cluster, batches, optimize
from studies.phase2 import OUT, tie_break
from studies.phase2_extensions import MODELS


@dataclass
class Trace:
    node: NodeType
    demand: np.ndarray
    arrival: np.ndarray
    runtime: np.ndarray
    warmup: int = 0
    score_start: int | None = None
    score_end: int | None = None


def load_trace(node, *, evaluation_days=None):
    pods = load_pods().dropna(subset=["scheduled_time"])
    pods = pods.sort_values("creation_time", kind="stable")
    instance = _make("full", pods, node)
    jobs = pods.set_index("name").loc[instance.jobs.name]
    runtime = (jobs.deletion_time - jobs.scheduled_time).to_numpy(dtype=int)
    if np.any(runtime <= 0):
        raise ValueError("Expected positive scheduled lifetimes")
    arrival = jobs.creation_time.to_numpy()
    warmup = 0
    if evaluation_days is not None:
        start = pods.deletion_time.max() - evaluation_days * 86400
        warmup = int(np.searchsorted(arrival, start))
    return Trace(node, instance.demand, arrival, runtime, warmup)


def usage(times, counts, start=None, end=None):
    """Integrate occupied nodes on half-open intervals, including the final drain."""
    if counts[-1] != 0 or min(counts) < 0:
        raise ValueError("Invalid occupancy history")
    if start is not None or end is not None:
        times = np.clip(times, start, end)
    seconds = np.diff(times)
    return np.dot(seconds, counts[:-1]) / 3600, np.max(
        np.asarray(counts[:-1])[seconds > 0]
    )


def minimum_nodes(capacity, demands):
    if not demands:
        return 0
    group = np.asarray(demands)
    targets, _ = optimize(Cluster(capacity, len(group)), group, 30)
    assignment = [targets[j] for j in range(len(group))]
    return check(assignment, group, capacity)


def offline(trace, pool=None):
    """Repack at every event. Identical multisets of active demands share a solve."""
    events = {}
    for i, start in enumerate(trace.arrival):
        events.setdefault(start, []).append(i)
        events.setdefault(start + trace.runtime[i], []).append(i)
    times = sorted(events)
    demands = list(map(tuple, trace.demand))
    active = {}
    snapshots = []
    for time in times:
        for i in events[time]:
            if trace.arrival[i] == time:
                active[i] = demands[i]
            else:
                del active[i]
        snapshots.append(tuple(sorted(active.values())))

    unique = dict.fromkeys(snapshots)
    capacities = repeat(trace.node.capacity)
    if pool is None:
        counts = map(minimum_nodes, capacities, unique)
    else:
        counts = pool.map(minimum_nodes, capacities, unique, chunksize=20)
    optimum = dict(zip(unique, counts, strict=True))
    return usage(times, [optimum[snapshot] for snapshot in snapshots])


def releases(arrival, policy, k, minutes):
    """Convert thresholds once to whole seconds on the trace clock."""
    seconds = round(minutes * 60)
    if policy in ("first_fit", "best_fit"):
        return batches(arrival, "k", 1, np.inf)
    value = {"k": k, "m": seconds, "hybrid": (k, seconds)}[policy]
    return batches(arrival, policy, value, np.inf)


def schedule(trace, policy, k, minutes):
    """The warm-start control admits earlier jobs immediately and keeps their load."""
    offset = trace.warmup
    if not offset:
        yield from releases(trace.arrival, policy, k, minutes)
        return
    for i in range(offset):
        yield Batch(i, i + 1, trace.arrival[i], "warmup")
    for b in releases(trace.arrival[offset:], policy, k, minutes):
        yield Batch(b.start + offset, b.stop + offset, b.release, b.reason)


def replay(trace, policy, k, minutes):
    """Keep active hosts in opening order and return freed resources before placement."""
    cap = trace.node.capacity
    active = {}
    host_ids = count()
    departures = []
    times, counts = [], []
    starts = np.empty_like(trace.arrival)
    immediate = policy in ("first_fit", "best_fit")
    events = list(schedule(trace, policy, k, minutes))
    prefer_arrival = tie_break(trace.node.name) == "best_fit_arrival"

    def expire(until):
        while departures and departures[0][0] <= until:
            end, job, host = heappop(departures)
            active[host] += trace.demand[job]
            if np.array_equal(active[host], cap):
                del active[host]
            times.append(end)
            counts.append(len(active))

    for batch in events:
        expire(batch.release)
        group = trace.demand[batch.start : batch.stop]
        hosts = list(active)
        cluster = Cluster(cap, len(hosts) + len(group))
        cluster.used = len(hosts)
        if hosts:
            cluster.free[: cluster.used] = list(active.values())
        if batch.reason == "warmup":
            targets = {0: cluster.best_fit(group[0])}
        elif immediate:
            targets = {0: getattr(cluster, policy)(group[0])}
        else:
            targets, _ = optimize(cluster, group, 30, prefer_arrival=prefer_arrival)
        starts[batch.start : batch.stop] = batch.release
        for j, demand in enumerate(group):
            job = batch.start + j
            while targets[j] >= len(hosts):
                host = next(host_ids)
                hosts.append(host)
                active[host] = cap.copy()
            host = hosts[targets[j]]
            active[host] -= demand
            if np.any(active[host] < 0):
                raise ValueError("Host capacity exceeded")
            heappush(departures, (starts[job] + trace.runtime[job], job, host))
        times.append(batch.release)
        counts.append(len(active))
    expire(np.inf)
    waits = starts - trace.arrival
    if np.any(waits < 0) or len(times) != len(events) + len(starts):
        raise ValueError("Invalid job history")
    scored = waits[trace.warmup :] if trace.score_start is not None else waits
    return scored.mean() / 3600, *usage(
        times, counts, trace.score_start, trace.score_end
    )


def result(trace, policy, k, minutes, wait, hours, peak):
    return dict(
        model=trace.node.name,
        jobs=len(trace.arrival)
        - (trace.warmup if trace.score_start is not None else 0),
        policy=policy,
        k=k,
        minutes=minutes,
        mean_hours=wait,
        node_hours=hours,
        peak_nodes=peak,
    )


def run(task):
    return result(*task, *replay(*task))


def settings():
    """Cross the OpenB thresholds and resolve waits below one minute to the second."""
    sweep = pd.read_csv(OUT / "openb_runs.csv.gz", usecols=["policy", "k", "m"])
    grid = {
        (r.policy, r.k, round(60 * r.m)) for r in sweep.drop_duplicates().itertuples()
    }
    counts = {k for policy, k, _ in grid if policy == "k"}
    grid.update(("m", 0, second / 60) for second in range(1, 60))
    timers = {m for policy, _, m in grid if policy == "m"}
    grid.update(("hybrid", k, m) for k in counts for m in timers)
    return sorted(grid | {("first_fit", 0, 0), ("best_fit", 0, 0)})


def online_rows(trace, pool, grid):
    """Reuse Timer exactly when the count trigger cannot fire before the deadline."""
    rows = {}
    limits = {}
    for policy, _, minutes in grid:
        if policy == "m":
            groups = releases(trace.arrival[trace.warmup :], policy, 0, minutes)
            limits[minutes] = max(b.stop - b.start for b in groups)
    aliases = {}
    tasks = []
    for key in grid:
        policy, k, minutes = key
        if policy == "hybrid" and k == 1:
            aliases[key] = ("k", 1, 0)
        elif policy == "hybrid" and k > limits.get(minutes, np.inf):
            aliases[key] = ("m", 0, minutes)
        else:
            tasks.append((trace, *key))
    for row in pool.map(run, tasks):
        rows[row["policy"], row["k"], row["minutes"]] = row
    for (policy, k, minutes), source in aliases.items():
        rows[policy, k, minutes] = dict(
            rows[source], policy=policy, k=k, minutes=minutes
        )
    return list(rows.values())


def main():
    rows = []
    grid = settings()
    with ProcessPoolExecutor(5) as pool:
        for node in modal_configurations(MODELS):
            trace = load_trace(node)
            rows.extend(online_rows(trace, pool, grid))
            rows.append(result(trace, "offline", 0, 0, 0, *offline(trace, pool)))
    pd.DataFrame(rows).sort_values(["model", "policy", "k", "minutes"]).to_csv(
        OUT / "removals.csv", index=False
    )


if __name__ == "__main__":
    main()
