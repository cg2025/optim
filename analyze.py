
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import json
from matplotlib.ticker import FixedLocator, NullFormatter


OUT = Path(__file__).resolve().parent / "results"

methods = [
    "first_fit",
    "best_fit",
    "first_fit_decreasing",
    "best_fit_decreasing",
    "ilp",
]

labels = {
    "first_fit": "First-fit",
    "best_fit": "Best-fit",
    "first_fit_decreasing": "First-fit decr.",
    "best_fit_decreasing": "Best-fit decr.",
    "ilp": "ILP",
}

colors = {
    "first_fit": "#257de0",
    "best_fit": "#f47230",
    "first_fit_decreasing": "#00b894",
    "best_fit_decreasing": "#6a4ce2",
    "ilp": "#191919",
}


# Load the results and compare each method against the ILP solution
df = pd.read_csv(OUT / "results.csv")

ilp_results = df[df["method"] == "ilp"].set_index(
    ["node_type", "instance"]
)

df = df.join(
    ilp_results[["nodes"]].rename(columns={"nodes": "ilp_nodes"}),
    on=["node_type", "instance"],
)

df["excess_nodes"] = df["nodes"] - df["ilp_nodes"]
df["pct_over_ilp"] = (
    df["excess_nodes"] / df["ilp_nodes"] * 100
)
df["pct_over_lb"] = (
    (df["nodes"] - df["lower_bound"]) / df["lower_bound"] * 100
)

df["size"] = df["instance"].str.extract(r"_n(\d+)_")[0].astype(float)

df["group"] = df.apply(
    lambda row: (
        "snapshots"
        if row["kind"] == "snapshot"
        else f"n={int(row['instance'].split('_')[1][1:])}"
    ),
    axis=1,
)


# Build the summary tables
lines = ["# Results summary\n"]

for node_type, data in df.groupby("node_type", sort=False):
    lines.append(f"\n## Node type {node_type}\n")

    # Average number of nodes used by each method
    table = data.pivot_table(
        index="group",
        columns="method",
        values="nodes",
        aggfunc="mean",
    )

    table = table[methods]

    lower_bounds = data.groupby("group")["lower_bound"].mean()
    table.insert(0, "volume LB", lower_bounds)

    order = ["snapshots"] + sorted(
        [g for g in table.index if g != "snapshots"],
        key=lambda x: int(x[2:]),
    )
    table = table.loc[order]

    lines.append("Mean nodes used per instance group:\n")
    lines.append(table.round(2).to_markdown())

    # How far the heuristics are from the ILP
    overhead = data.pivot_table(
        index="group",
        columns="method",
        values="pct_over_ilp",
        aggfunc="mean",
    )

    overhead = overhead[methods[:-1]].loc[order]

    lines.append("\n\nMean % more nodes than the ILP solution:\n")
    lines.append(overhead.round(2).to_markdown())

    # ILP solve statistics
    ilp_data = data[data["method"] == "ilp"]

    solve_stats = ilp_data.groupby("group").agg(
        instances=("instance", "count"),
        optimal=("status", lambda x: (x == "Optimal").sum()),
        mean_time_s=("time_s", "mean"),
        max_time_s=("time_s", "max"),
        mean_vars=("n_vars", "mean"),
    )

    solve_stats = solve_stats.loc[order]

    lines.append("\n\nILP solve stats:\n")
    lines.append(solve_stats.round(2).to_markdown())

    # Average GPU and memory utilization
    utilization = data.groupby("method")[
        ["gpu_util", "mem_util"]
    ].mean()

    utilization = utilization.loc[methods]

    lines.append("\n\nMean per-node utilisation (GPU / RAM):\n")
    lines.append(utilization.round(3).to_markdown())
    lines.append("")


# Overall comparison across all node types and instances
heuristics = df[df["method"] != "ilp"]

overall = heuristics.groupby("method").agg(
    instances=("instance", "count"),
    matches_ilp=("excess_nodes", lambda x: (x == 0).sum()),
    total_extra_nodes=("excess_nodes", "sum"),
    mean_pct_over_ilp=("pct_over_ilp", "mean"),
    max_pct_over_ilp=("pct_over_ilp", "max"),
)

overall = overall.loc[methods[:-1]]

lines.append("\n## Overall (all node types and instances)\n")
lines.append(overall.round(2).to_markdown())

summary = "\n".join(lines) + "\n"
(OUT / "summary.md").write_text(summary)

print(summary)


# Figure 1: Heuristic overhead compared to ILP as instance size grows
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)

sample_data = df[df["kind"] == "sample"]

for ax, (node_type, data) in zip(
    axes, sample_data.groupby("node_type", sort=False)
):
    for method in methods[:-1]:
        values = data[data["method"] == method].groupby("size")[
            "pct_over_ilp"
        ].mean()

        ax.plot(
            values.index,
            values.values,
            marker="o",
            markersize=6,
            linewidth=2,
            color=colors[method],
            label=labels[method],
        )

    sizes = sorted(data["size"].unique())

    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(int(x)) for x in sizes])
    ax.set_title(f"{node_type} nodes", loc="left", fontsize=11)
    ax.set_xlabel("jobs placed simultaneously")
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("% more nodes than ILP")

handles, legend_labels = axes[1].get_legend_handles_labels()
fig.legend(
    handles,
    legend_labels,
    frameon=False,
    ncol=4,
    loc="lower center",
)

fig.suptitle(
    "Heuristic overhead vs. ILP "
    "(mean over 3 seeds; ILP time-limited at n>=100 on V100M16)",
    x=0.01,
    ha="left",
    fontsize=11,
)

fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "fig_overhead_vs_ilp.png", dpi=200)


# Figure 2: Number of nodes used on real cluster snapshots
snapshots = df[df["kind"] == "snapshot"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

for ax, (node_type, data) in zip(
    axes, snapshots.groupby("node_type", sort=False)
):
    instances = list(dict.fromkeys(data["instance"]))
    bar_width = 0.16

    for i, method in enumerate(methods):
        values = (
            data[data["method"] == method]
            .set_index("instance")
            .loc[instances, "nodes"]
        )

        positions = [
            x + (i - 2) * bar_width
            for x in range(len(instances))
        ]

        ax.bar(
            positions,
            values,
            width=bar_width - 0.02,
            color=colors[method],
            label=labels[method],
        )

    # Show the volume lower bound for each snapshot
    lower_bounds = (
        data[data["method"] == "ilp"]
        .set_index("instance")
        .loc[instances, "lower_bound"]
    )

    ax.scatter(
        range(len(instances)),
        lower_bounds,
        marker="_",
        s=600,
        color="#c00",
        zorder=3,
        label="Volume LB",
    )

    tick_labels = [
        f"t={instance.split('_t')[1]}"
        for instance in instances
    ]

    ax.set_xticks(
        range(len(instances)),
        tick_labels,
        rotation=20,
        fontsize=8,
    )

    ax.set_title(
        f"{node_type}: real concurrent-job snapshots",
        loc="left",
        fontsize=11,
    )
    ax.set_ylabel("nodes used")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)

handles, legend_labels = axes[1].get_legend_handles_labels()

fig.legend(
    handles,
    legend_labels,
    frameon=False,
    ncol=6,
    loc="lower center",
    fontsize=9,
)

fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "fig_snapshots.png", dpi=200)


# Figure 3: ILP solve time as the number of jobs increases
fig, ax = plt.subplots(figsize=(6, 4))

node_types = df["node_type"].unique()
plot_colors = ["#257de0", "#f47230"]

for node_type, color in zip(node_types, plot_colors):
    data = df[
        (df["method"] == "ilp")
        & (df["node_type"] == node_type)
    ]

    ax.scatter(
        data["n_jobs"],
        data["time_s"],
        color=color,
        s=40,
        label=node_type,
        alpha=0.85,
    )

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("jobs")
ax.set_ylabel("ILP wall time (s)")

with open(OUT / "run_config.json") as f:
    time_limit = json.load(f)["time_limit"]

ax.set_title(
    f"ILP solve time (HiGHS, {time_limit:g} s limit)",
    loc="left",
    fontsize=11,
)

ax.xaxis.set_major_locator(
    FixedLocator([25, 50, 100, 200, 400])
)
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticklabels(["25", "50", "100", "200", "400"])

ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(OUT / "fig_ilp_time.png", dpi=200)
