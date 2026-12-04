"""Build homogeneous placement experiments from the OpenB trace."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
POD_CSV = DATA_DIR / "openb_pod_list_default.csv"
NODE_CSV = DATA_DIR / "openb_node_list_gpu_node.csv"
RESOURCES = ["gpu", "mem", "cpu_milli"]  # Whole GPUs, MiB, millicores, in this order.
# Prefer the historical timestamps when several creation events tie for peak load.
ORIGINAL_TIMES = {11821598, 12533558, 12622916, 12725237, 12824105}


@dataclass(frozen=True)
class NodeType:
    name: str
    gpus: int
    mem_mib: int
    cpu_milli: int

    @property
    def capacity(self):
        return np.array([self.gpus, self.mem_mib, self.cpu_milli], dtype=int)


@dataclass
class Instance:
    name: str
    node: NodeType
    jobs: pd.DataFrame
    dropped: int
    dropped_cpu_only: int

    @property
    def demand(self):
        return self.jobs[RESOURCES].to_numpy(dtype=int)


def load_pods():
    return pd.read_csv(POD_CSV).query("num_gpu > 0")


def load_node_types():
    keys = ["model", "gpu", "memory_mib", "cpu_milli"]
    return (pd.read_csv(NODE_CSV).groupby(keys).size().rename("count")
            .reset_index().sort_values(["count", *keys], ascending=[False, True, True, True, True]))


def modal_configurations(names):
    inventory = load_node_types().drop_duplicates("model").set_index("model")
    return [NodeType(name, *map(int, inventory.loc[name, ["gpu", "memory_mib", "cpu_milli"]]))
            for name in names]


def _make(name, pods, node):
    jobs = pods[["name", "num_gpu", "memory_mib", "cpu_milli"]].rename(
        columns={"num_gpu": "gpu", "memory_mib": "mem"})
    fits = jobs[RESOURCES].to_numpy() <= node.capacity
    keep = fits.all(axis=1)
    return Instance(name, node, jobs[keep].reset_index(drop=True), int((~keep).sum()),
                    int((fits[:, :2].all(axis=1) & ~fits[:, 2]).sum()))


def snapshot_times(pods, k=12, min_gap=60_000):
    """Busiest distinct arrival times, with creation <= t < deletion."""
    alive = pods[pods.deletion_time > pods.creation_time]
    ts = np.unique(alive.creation_time)
    counts = (np.searchsorted(np.sort(alive.creation_time), ts, side="right")
              - np.searchsorted(np.sort(alive.deletion_time), ts, side="right"))
    ranking = sorted(zip(counts, ts), key=lambda p: (-p[0], p[1] not in ORIGINAL_TIMES, p[1]))
    chosen = []
    for _, t in ranking:
        if len(chosen) == k:
            break
        if all(abs(t - u) >= min_gap for u in chosen):
            chosen.append(int(t))
    if len(chosen) != k:
        raise ValueError(f"Only {len(chosen)} separated timestamps available for k={k}")
    return sorted(chosen)


def snapshot_instances(pods, node, times):
    return [_make(f"snapshot_t{t}", pods[(pods.creation_time <= t) & (pods.deletion_time > t)], node)
            for t in times]


def sampled_instances(pods, node, sizes, seeds):
    return [_make(f"sample_n{n}_s{s}", pods.sample(n=n, random_state=s), node)
            for n in sizes for s in seeds]
