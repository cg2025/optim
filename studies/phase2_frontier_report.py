"""Rebuild the dense chronological frontier and the matched timing controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import load_pods, modal_configurations
from studies.phase2 import OUT
from studies.phase2_frontiers import REPEATS, grid
from studies.phase2_openb_hybrid import extend
from studies.phase2_report import (
    BLUE,
    GRAY,
    MODELS,
    ROSE,
    VIOLET,
    frontier,
    plt,
    policy_panels,
    save,
)
from studies.phase2_trace import IDLE_SECONDS, block_data

INDEX = ["model", "policy", "k", "m"]
BUDGETS = [
    m / 60 for m in (0, 1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
]


def verify(raw, reference, repeats):
    keys = INDEX + ["start"]
    expected = set(grid())
    starts = list(range(0, len(load_pods()), 400))
    if raw.duplicated(keys + ["rep"]).any() or set(raw.model) != set(MODELS):
        raise ValueError("Missing model or duplicate clock setting")
    if len(raw) != len(starts) * len(MODELS) * (repeats + 1) * len(expected):
        raise ValueError("Incomplete timing comparison")
    for (_, rep, start), g in raw.groupby(["model", "rep", "start"]):
        if (
            rep not in range(repeats + 1)
            or start not in starts
            or set(zip(g.policy, g.k, g.m)) != expected
        ):
            raise ValueError("Missing block or thresholds")
    if (
        (raw.groupby(["model", "start"])[["jobs", "offline"]].nunique() != 1)
        .any()
        .any()
    ):
        raise ValueError("Matched clocks must have the same jobs and offline optimum")
    on_timer = raw.policy != "k"
    if (
        (raw.nodes < raw.offline).any()
        or (raw.mean_hours < 0).any()
        or (raw.mean_hours > raw.max_hours + 1e-8).any()
        or (raw.loc[on_timer, "max_hours"] > raw.loc[on_timer, "m"] + 1e-8).any()
        or raw.loc[on_timer | (raw.rep > 0), "idle"].any()
    ):
        raise ValueError("Invalid time or placement")
    records = raw[raw.rep == 0].set_index(keys)
    base = reference.set_index(keys)
    cols = ["jobs", "mean_hours", "max_hours", "nodes", "offline", "idle"]
    np.testing.assert_allclose(
        records.loc[base.index, cols], base[cols], atol=1e-8, rtol=0
    )


def summarize(raw):
    """Pool job delays and average final nodes per block for each fixed setting."""
    data = raw.assign(total=raw.jobs * raw.mean_hours)
    table = data.groupby(INDEX, as_index=False).agg(
        nodes=("nodes", "mean"),
        total=("total", "sum"),
        jobs=("jobs", "sum"),
        offline=("offline", "mean"),
        max_wait=("max_hours", "max"),
    )
    table["mean_wait"] = table.pop("total") / table.jobs
    return table


def envelope(g, metric="mean_wait"):
    """Pick the lowest node count reachable without exceeding each budget."""
    ordered = g.sort_values(
        [metric, "nodes", "mean_wait", "max_wait", "policy", "k", "m"]
        if metric != "mean_wait"
        else ["mean_wait", "nodes", "max_wait", "policy", "k", "m"]
    )
    return ordered[
        ordered.nodes < ordered.nodes.astype(float).cummin().shift(fill_value=np.inf)
    ]


def limits(table, idle_hours):
    # Even at the slowest possible arrival rate before each reset, Count
    # dispatches within (k-1) idle intervals of the oldest arrival.
    return np.where(
        table.policy == "k",
        (table.k - 1) * idle_hours,
        np.where(table.k == 1, 0, table.m),
    )


def choose_at_budgets(table):
    records = []
    for (sample, source, model), group in table.groupby(["sample", "source", "model"]):
        for metric in ["mean_wait", "limit"]:
            line = envelope(group, metric)
            for budget in BUDGETS:
                eligible = line[line[metric] <= budget + 1e-10]
                r = eligible.iloc[-1]
                records.append(
                    {
                        "sample": sample,
                        "source": source,
                        "model": model,
                        "constraint": metric,
                        "hours": budget,
                        **r[
                            [
                                "policy",
                                "k",
                                "m",
                                "mean_wait",
                                "max_wait",
                                "limit",
                                "nodes",
                                "offline",
                            ]
                        ].to_dict(),
                    }
                )
    return pd.DataFrame(records)


def plots(choices, out):
    for kind in ["clock", "limit"]:
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.65))
        fig.subplots_adjust(bottom=0.255, wspace=0.23)
        for ax, model in zip(axes, MODELS):
            ax.set_title(model, loc="left")
            ax.grid(axis="y")
            ax.set_xlim(0, 60)
            ax.set_xticks(np.arange(0, 61, 10))
            d = choices[(choices.model == model) & (choices["sample"] == "all")]
            lines = (
                [
                    ("Recorded pure", "mean_wait", "Recorded arrivals", VIOLET),
                    ("Poisson", "mean_wait", "Matched Poisson arrivals", GRAY),
                ]
                if kind == "clock"
                else [
                    ("Recorded", "mean_wait", "Mean wait budget", BLUE),
                    ("Recorded", "limit", "Deadline for every job", ROSE),
                ]
            )
            for i, (source, metric, label, color) in enumerate(lines):
                best = d[(d.source == source) & (d.constraint == metric)].sort_values(
                    "hours"
                )
                ax.plot(
                    best.hours * 60,
                    best.nodes,
                    color=color,
                    lw=2.1,
                    marker="s" if i else "o",
                    markersize=5,
                    mfc="white" if i else color,
                    markeredgewidth=1.5,
                    label=label,
                )
            ax.margins(y=0.10)
        axes[0].set_ylabel("Mean nodes per block")
        fig.supxlabel(
            "Allowed mean wait (minutes)"
            if kind == "clock"
            else "Allowed wait (minutes)",
            fontsize=12,
            y=0.105,
        )
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
        save(fig, out, "trace_" + kind)


def recorded_pure(raw):
    """Hold Count fixed for the clock comparison. Only timestamps change."""
    pods = load_pods().sort_values("creation_time", kind="stable")
    recorded = raw[raw.rep == 0].copy()
    count = raw[(raw.rep > 0) & (raw.policy == "k")]
    if (count.groupby(["model", "start", "k"]).nodes.nunique() != 1).any():
        raise ValueError("Pure Count placements must be invariant to the clock")
    costs = count.groupby(["model", "start", "k"]).nodes.first()
    for node in modal_configurations(MODELS):
        groups = recorded[
            (recorded.model == node.name) & (recorded.policy == "k")
        ].groupby("start")
        for start, group in groups:
            _, t = block_data(pods, node, start)
            for i, k in zip(group.index, group.k):
                ends = np.minimum((np.arange(len(t)) // k + 1) * k, len(t)) - 1
                waits = (t[ends] - t) / 3600
                recorded.loc[
                    i,
                    [
                        "nodes",
                        "mean_hours",
                        "max_hours",
                        "p95_hours",
                        "batches",
                        "idle",
                    ],
                ] = [
                    costs.loc[node.name, start, k],
                    waits.mean(),
                    waits.max(),
                    np.quantile(waits, 0.95),
                    len(range(0, len(t), k)),
                    0,
                ]
    return recorded


def render(out, repeats=REPEATS):
    raw = pd.read_csv(out / "frontier_runs.csv.gz", converters={"m": float})
    ref = pd.read_csv(out / "trace_sweeps.csv.gz", converters={"m": float})
    verify(raw, ref, repeats)
    idle = IDLE_SECONDS / 3600
    rows = []
    control = recorded_pure(raw)
    for sample, g in [("all", raw), ("without_first", raw[raw.start > 0])]:
        pure = control if sample == "all" else control[control.start > 0]
        for name, d in [
            ("Recorded", g[g.rep == 0]),
            ("Poisson", g[g.rep > 0]),
            ("Recorded pure", pure),
        ]:
            rows.append(summarize(d).assign(source=name, sample=sample))
    table = pd.concat(rows, ignore_index=True)
    table["limit"] = limits(table, idle)
    table.loc[
        (table.source != "Recorded") & (table.policy == "k") & (table.k > 1), "limit"
    ] = np.inf
    if (table.max_wait > table.limit + 1e-8).any():
        raise ValueError("A job exceeded its policy guarantee")
    table["efficient"] = False
    for _, group in table.groupby(["model", "source", "sample"]):
        by_wait = group.groupby("mean_wait").nodes.min().sort_index()
        best = by_wait[by_wait < by_wait.cummin().shift(fill_value=np.inf)]
        keep = group.nodes.eq(group.mean_wait.map(best))
        table.loc[group.index, "efficient"] = keep
    table.to_csv(out / "frontier_summary.csv", index=False)
    choices = choose_at_budgets(table)
    choices.to_csv(out / "frontier_choices.csv", index=False)
    # The article uses consecutive blocks with ordinary Count. Keep the timing
    # comparisons separate so their release rules never enter the article.
    core = control[control.k <= 160].copy()
    if core.idle.any() or len(core) != len(MODELS) * raw.start.nunique() * sum(
        k <= 160 for _, k, _ in grid()
    ):
        raise ValueError("Unexpected recorded release rules or thresholds")
    count = core[core.policy == "k"]
    if not (count.batches == (count.jobs + count.k - 1) // count.k).all():
        raise ValueError("Count must wait for k jobs except at the end")
    core = extend(core.drop(columns=["idle", "rep"]))
    core.to_csv(
        out / "openb_runs.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    base = pd.read_csv(out / "trace_summary.csv")
    base["jobs"] = base.model.map(
        core[core.policy == "k"].query("k==1").groupby("model").jobs.sum()
    )
    full = pd.concat(
        [
            summarize(core),
            base[base.policy.isin(["first_fit", "best_fit"])][
                [
                    "model",
                    "policy",
                    "k",
                    "m",
                    "nodes",
                    "jobs",
                    "offline",
                    "mean_wait",
                    "max_wait",
                ]
            ],
        ],
        ignore_index=True,
    )
    pairs = core[core.hybrid_sweep][INDEX].drop_duplicates().assign(hybrid_sweep=True)
    full = full.merge(pairs, on=INDEX, how="left", validate="1:1")
    full["hybrid_sweep"] = full.hybrid_sweep.eq(True)
    full.to_csv(out / "openb_summary.csv", index=False)
    policy_panels(full, out, trace=True)
    frontier(full, out, {"draws": raw.start.nunique()}, trace=True)
    plots(choices, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()
    render(args.output, args.repeats)
