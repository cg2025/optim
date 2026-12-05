"""Shared inputs and reproducible arrival orders for the online placement studies."""

import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import (
    load_pods,
    modal_configurations,
    sampled_instances,
    snapshot_instances,
)
from placement.heuristics import size_order
from studies import PROJECT_ROOT

MINIMA = PROJECT_ROOT / "results" / "stage-1-capped" / "cases.csv"
OUT = PROJECT_ROOT / "results" / "phase-2"
ORDER_SEED = 2025


def add_workload_args(parser):
    parser.add_argument("--nodes", nargs="+", default=["V100M16", "P100", "G2"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 200, 400])
    parser.add_argument("--draws", type=int, default=100, help="sampled batches per size")
    parser.add_argument("--snapshots", choices=["peaks", "all", "none"], default="all")


def config_value(value):
    if isinstance(value, Path):
        try:
            return str(value.resolve().relative_to(PROJECT_ROOT))
        except ValueError:
            return str(value)
    return value


def write_config(args, workloads):
    config = {key: config_value(value) for key, value in vars(args).items()}
    config.update(workloads=workloads, order_seed=ORDER_SEED)
    (args.output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")


def write_machine_info(args, before, after, problems):
    metadata = {
        "before": before,
        "after": after,
        "quiet_problems": problems,
        "args": {key: config_value(value) for key, value in vars(args).items()},
    }
    (args.output / "machine.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load_minima():
    return pd.read_csv(MINIMA).set_index(["node_type", "instance"], verify_integrity=True)


def workload_specs(minima, nodes, sizes, draws, snapshots="peaks"):
    """List snapshots in benchmark order, followed by the requested draws."""
    specs = []
    for node in nodes:
        if snapshots != "none":
            rows = minima.loc[node]
            for row in rows[rows.kind == "snapshot"].itertuples():
                group = "other" if row.snapshot_group == "arrival_stratum" else "peak"
                if snapshots == "all" or group == "peak":
                    specs.append((node, row.Index, "snapshot", group))
        for size in sizes:
            for seed in range(draws):
                specs.append((node, f"sample_n{size}_s{seed}", "sample", f"n{size}"))
    return specs


def build(pods, node, instance):
    """Recreate the jobs in the same order as the offline benchmark."""
    if instance.startswith("snapshot_t"):
        timestamp = int(instance.removeprefix("snapshot_t"))
        return snapshot_instances(pods, node, [timestamp])[0]
    size, seed = instance.removeprefix("sample_n").split("_s")
    return sampled_instances(pods, node, [int(size)], [int(seed)])[0]


class Workloads:
    """Load the trace and offline benchmarks once per worker."""

    def __init__(self, nodes):
        self.pods = load_pods()
        self.nodes = {node.name: node for node in modal_configurations(nodes)}
        self.minima = load_minima()

    def get(self, node, instance):
        workload = build(self.pods, self.nodes[node], instance)
        known = self.minima.loc[(node, instance)]
        digest = hashlib.sha256("\n".join(workload.jobs.name).encode()).hexdigest()
        if digest != known.jobs_sha256 or len(workload.jobs) != known.placed:
            raise ValueError(f"{node} {instance}: jobs differ from the offline benchmark")
        if not known.certified:
            raise ValueError(f"{node} {instance}: offline minimum is unverified")
        return workload, known


def random_orders(instance, n_jobs, count, seed=ORDER_SEED):
    """Shorter runs use the same prefix of permutations as longer runs."""
    rng = np.random.default_rng([seed, zlib.crc32(instance.encode())])
    for _ in range(count):
        yield rng.permutation(n_jobs)


def arrival_orders(workload, kind, count, *, largest_first=False):
    demand = workload.demand
    if largest_first:
        yield "largest_first", -1, size_order(demand, workload.node.capacity)
    if kind == "snapshot":
        # The trace is sorted by creation time.
        yield "trace", -1, np.arange(len(demand))
    for index, order in enumerate(random_orders(workload.name, len(demand), count)):
        yield "random", index, order
