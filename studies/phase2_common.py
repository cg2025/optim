"""Workloads, arrival orders and proven minima shared by the Phase 2 studies."""
import hashlib
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from studies import PROJECT_ROOT
from placement.data import _make, load_pods, modal_configurations
from placement.heuristics import size_order

MINIMA = PROJECT_ROOT / "results" / "stage-1-capped" / "cases.csv"
OUT = PROJECT_ROOT / "results" / "phase-2"


def config_value(v):
    """JSON-friendly argument value; paths inside the repo are stored relative to it."""
    if isinstance(v, Path):
        try:
            return str(v.resolve().relative_to(PROJECT_ROOT))
        except ValueError:
            return str(v)
    return v


def load_minima():
    return pd.read_csv(MINIMA).set_index(["node_type", "instance"])


def workload_specs(minima, nodes, sizes, draws, snapshots="peaks"):
    """(node, instance, kind, group) for every workload, taken from the minima file
    so each one has a proven minimum. snapshots: "peaks", "all" or "none"."""
    specs = []
    for node in nodes:
        rows = minima.loc[node].reset_index()
        snaps = rows[rows.kind == "snapshot"]
        if snapshots == "peaks":
            snaps = snaps[snaps.snapshot_group != "arrival_stratum"]
        if snapshots != "none":
            specs += [(node, r.instance, "snapshot", "peak" if r.snapshot_group != "arrival_stratum" else "other")
                      for r in snaps.itertuples()]
        specs += [(node, f"sample_n{n}_s{s}", "sample", f"n{n}") for n in sizes for s in range(draws)]
    return specs


def build(pods, node_cfg, instance):
    """Rebuild a workload exactly as the minima study did (same jobs, same order)."""
    if instance.startswith("snapshot_t"):
        t = int(instance[len("snapshot_t"):])
        jobs = pods[(pods.creation_time <= t) & (pods.deletion_time > t)]
    else:
        n, s = instance[len("sample_n"):].split("_s")
        jobs = pods.sample(n=int(n), random_state=int(s))
    return _make(instance, jobs, node_cfg)


def verify(inst, known):
    digest = hashlib.sha256("\n".join(inst.jobs.name).encode()).hexdigest()
    if digest != known.jobs_sha256 or len(inst.demand) != known.placed:
        raise ValueError(f"{inst.name}: jobs differ from the minima file")


def random_orders(instance, n_jobs, count, seed=2025):
    """The same ``count`` random orders for a workload in every study."""
    rng = np.random.default_rng([seed, zlib.crc32(instance.encode())])
    return [rng.permutation(n_jobs) for _ in range(count)]


def named_orders(inst, kind):
    """Arrival orders that are not random: the trace order (snapshots only) and largest first."""
    d, cap = inst.demand, inst.node.capacity
    orders = {"largest_first": size_order(d, cap)}
    if kind == "snapshot":
        orders["trace"] = np.arange(len(d))  # jobs are listed by creation time
    return orders


def node_configs(names):
    return {n.name: n for n in modal_configurations(names)}


__all__ = ["OUT", "config_value", "load_minima", "workload_specs", "build", "verify", "random_orders",
           "named_orders", "node_configs", "load_pods"]
