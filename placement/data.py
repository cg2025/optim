"""Load the Alibaba cluster-trace-gpu-v2023 (OpenB) trace and build placement instances.

Each job j has   g_j = num_gpu      (whole GPUs requested)
                 m_j = memory_mib   (node RAM requested, MiB)
Each node type has capacity (G, M) = (gpu, memory_mib) taken from the node list.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
POD_CSV = DATA_DIR / "openb_pod_list_default.csv"
NODE_CSV = DATA_DIR / "openb_node_list_gpu_node.csv"


@dataclass(frozen=True)
class NodeType:
    name: str
    gpus: int
    mem_mib: int


@dataclass
class Instance:
    name: str
    node: NodeType
    jobs: pd.DataFrame  # columns: name, gpu, mem
    dropped: int = 0    # jobs that cannot fit on an empty node of this type

    @property
    def n(self):
        return len(self.jobs)


def load_pods() -> pd.DataFrame:
    p = pd.read_csv(POD_CSV)
    p = p[p.num_gpu > 0].copy()  # GPU jobs only
    return p


def load_node_types() -> pd.DataFrame:
    n = pd.read_csv(NODE_CSV)
    return (n.groupby(["model", "gpu", "memory_mib"]).size()
             .rename("count").reset_index().sort_values("count", ascending=False))


def _make(name, pods, node: NodeType) -> Instance:
    jobs = pd.DataFrame({"name": pods["name"].values,
                         "gpu": pods["num_gpu"].astype(int).values,
                         "mem": pods["memory_mib"].astype(int).values})
    fits = (jobs.gpu <= node.gpus) & (jobs.mem <= node.mem_mib)
    return Instance(name, node, jobs[fits].reset_index(drop=True), int((~fits).sum()))


def snapshot_instances(pods, node: NodeType, k=5, min_gap=60_000):
    """Real 'must run simultaneously' sets: jobs alive at the k busiest moments
    (creation_time <= t < deletion_time), with distinct times at least min_gap s apart."""
    ts = np.unique(pods.creation_time.values)
    c = pd.Series([((pods.creation_time <= t) & (pods.deletion_time > t)).sum() for t in ts], index=ts)
    chosen = []
    for t, _ in c.sort_values(ascending=False).items():
        if all(abs(t - u) >= min_gap for u in chosen):
            chosen.append(t)
        if len(chosen) == k:
            break
    out = []
    for t in sorted(chosen):
        alive = pods[(pods.creation_time <= t) & (pods.deletion_time > t)]
        out.append(_make(f"snapshot_t{t}", alive, node))
    return out


def sampled_instances(pods, node: NodeType, sizes, seeds):
    """Larger synthetic 'simultaneous' sets: uniform samples of trace jobs."""
    out = []
    for n in sizes:
        for s in seeds:
            sub = pods.sample(n=n, random_state=s)
            out.append(_make(f"sample_n{n}_s{s}", sub, node))
    return out
