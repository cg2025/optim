"""Rebuild the Phase 2 figures and paired summaries from one set of runs."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import PillowWriter
from matplotlib.ticker import MaxNLocator

from placement.online import batches
from studies.phase2 import OUT, clock

BLUE, ROSE, INK, GRAY, VIOLET = "#157BAF", "#BC4869", "#253044", "#626D7F", "#573983"
MODELS = ("V100M16", "P100")
mpl.rcParams.update(
    {
        "font.size": 12,
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 7,
        "ytick.major.pad": 7,
        "axes.labelpad": 10,
        "axes.labelsize": 11.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "grid.linewidth": 0.8,
        "lines.solid_capstyle": "round",
        "legend.fontsize": 11.5,
        "legend.handlelength": 1.65,
        "legend.handletextpad": 0.55,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#acbac5",
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 14,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "grid.color": "#e5eaf0",
        "axes.titlepad": 10,
        "xtick.color": "#506078",
        "ytick.color": "#506078",
    }
)


def batches_for_report(g, cfg, p, v):
    """Replay only the arrival clock, checking every saved per-stream wait."""
    samples = []
    for r in g.itertuples():
        times = clock(r.seed, r.jobs, cfg["clock_seed"])
        w = np.empty(r.jobs)
        events = list(batches(times, p, v, np.inf))
        for b in events:
            w[b.start : b.stop] = b.release - times[b.start : b.stop]
        if (
            len(events)
            != sum(
                getattr(r, k, 0)
                for k in ("bound", "assignment", "pattern", "offline_solve")
            )
            or not np.isclose(w.mean(), r.mean_wait)
            or not np.isclose(np.quantile(w, 0.95), r.p95_wait)
            or w.min() < 0
            or getattr(r, "idle", 0)
            or (p == "m" and w.max() > v + 1e-9)
            or (p == "k" and (r.count != r.jobs // v or r.end != int(r.jobs % v != 0)))
        ):
            raise ValueError(f"Invalid waiting times for {r.model} seed {r.seed}")
        samples.append(w)
    return np.concatenate(samples)


def summarize(data, cfg, waits):
    """Check completeness, reconstruct release events and pair by workload."""
    rows = []
    if set(data.model) != set(cfg["nodes"]):
        raise ValueError("Unexpected hardware models in results")
    for model in cfg["nodes"]:
        sub = data[data.model == model]
        keys = [("first_fit", 0), ("best_fit", 0)] + [
            (p, v) for p in "km" for v in cfg[p]
        ]
        if len(sub) != len(keys) * cfg["draws"]:
            raise ValueError("Incomplete grid")
        ff = sub[sub.policy == "first_fit"].sort_values("seed")
        for p, v in keys:
            g = sub[(sub.policy == p) & (sub.value == v)].sort_values("seed")
            if (
                g.seed.tolist() != list(range(cfg["draws"]))
                or (g.nodes < g.offline).any()
            ):
                raise ValueError("Unmatched or infeasible results")
            if not np.array_equal(g[["jobs", "offline"]], ff[["jobs", "offline"]]):
                raise ValueError("Workload changed between methods")
            delta = ff.nodes.to_numpy() - g.nodes.to_numpy()
            w = np.zeros(int(g.jobs.sum()))
            if p in "km":
                w = batches_for_report(g, cfg, p, v)
                if model == "V100M16":
                    np.testing.assert_allclose(w, waits[f"{p}{v}"])
            rows.append(
                {
                    "model": model,
                    "policy": p,
                    "value": v,
                    "streams": len(g),
                    "jobs": int(g.jobs.sum()),
                    "nodes": g.nodes.mean(),
                    "offline": g.offline.mean(),
                    "mean_wait": w.mean(),
                    "median_wait": np.median(w),
                    "p95_wait": np.quantile(w, 0.95),
                    "max_wait": w.max(),
                    "saved_vs_ff": delta.mean(),
                    "paired_se": delta.std(ddof=1) / np.sqrt(len(g))
                    if len(g) > 1
                    else np.nan,
                    "wins": sum(delta > 0),
                    "ties": sum(delta == 0),
                    "losses": sum(delta < 0),
                }
            )
    table = pd.DataFrame(rows)
    table["k"] = table.value.where(table.policy == "k")
    table["m"] = table.value.where(table.policy == "m")
    return table


def check_hybrid_waits(raw, cfg):
    """Find the earlier of the count and the oldest-job deadline by binary search."""
    result = []
    for (model, k, m), g in raw.groupby(["model", "k", "m"]):
        samples = []
        for r in g.itertuples():
            t = clock(r.seed, r.jobs, cfg["clock_seed"])
            ends = np.searchsorted(t, t + m, side="right")
            w = np.empty(len(t))
            start = 0
            triggers = [0, 0, 0, 0]
            while start < len(t):
                j = min(start + k, ends[start])
                if j == start + k:
                    b, why = t[j - 1], 0
                elif j == len(t):
                    b, why = t[-1], 3
                else:
                    b, why = t[start] + m, 1
                w[start:j] = b - t[start:j]
                triggers[why] += 1
                start = j
            if (
                triggers != [r.count, r.timer, r.idle, r.end]
                or abs(w.mean() - r.mean_wait) > 1e-8
                or abs(np.quantile(w, 0.95) - r.p95_wait) > 1e-8
            ):
                raise ValueError(
                    f"Hybrid release mismatch for {model}, seed {r.seed}, {k=}, {m=}"
                )
            samples.append(w)
        all_waits = np.concatenate(samples)
        result.append(
            (
                model,
                k,
                m,
                np.median(all_waits),
                np.quantile(all_waits, 0.95),
                all_waits.max(),
            )
        )
    return pd.DataFrame(
        result, columns=["model", "k", "m", "median_wait", "p95_wait", "max_wait"]
    )


def hybrid_summary(raw, base, cfg):
    """Pair all hybrid runs with First-Fit. Validate the two limiting policies."""
    keys = ["model", "seed"]
    ff = base[base.policy == "first_fit"].set_index(keys)
    timed = (
        base[base.policy == "m"].rename(columns={"value": "m"}).set_index(keys + ["m"])
    )
    if raw.duplicated(keys + ["k", "m"]).any() or len(raw) != len(ff) * len(
        cfg["k"]
    ) * len(cfg["m"]):
        raise ValueError("Missing hybrid combinations")
    df = raw.join(ff[["nodes", "jobs", "offline"]].add_suffix("_ff"), on=keys)
    if not (
        (df.jobs == df.jobs_ff)
        & (df.offline == df.offline_ff)
        & (df.nodes >= df.offline)
        & (df.mean_wait >= 0)
        & (df.mean_wait <= df.m + 1e-8)
        & (df.p95_wait <= df.m + 1e-8)
    ).all():
        raise ValueError("Invalid placement or deadline")
    complete = df[df.k == max(cfg["k"])].set_index(keys + ["m"]).sort_index()
    np.testing.assert_allclose(
        complete[["mean_wait", "nodes"]], timed.sort_index()[["mean_wait", "nodes"]]
    )
    # With both thresholds beyond the stream, all jobs are optimized together.
    whole = df[(df.k == max(cfg["k"])) & (df.m == max(cfg["m"]))]
    if (whole.nodes != whole.offline).any() or df.idle.any():
        raise ValueError(
            "Hybrid must have no idle releases and recover the offline endpoint"
        )
    now = df[(df.k == 1) | (df.m == 0)]
    immediate = now.join(
        base[base.policy == "best_fit"].set_index(keys).nodes.rename("nodes_bf"),
        on=keys,
    )
    if (immediate.nodes != immediate.nodes_bf).any() or now.mean_wait.any():
        raise ValueError("Immediate hybrid differs from Best-Fit")
    df["saved"] = df.nodes_ff - df.nodes
    df["total_wait"] = df.jobs * df.mean_wait
    df["wins"] = df.saved > 0
    df["losses"] = df.saved < 0
    df["ties"] = df.saved == 0
    agg = df.groupby(["model", "k", "m"], as_index=False).agg(
        nodes=("nodes", "mean"),
        offline=("offline", "mean"),
        jobs=("jobs", "sum"),
        streams=("seed", "size"),
        total_wait=("total_wait", "sum"),
        saved_vs_ff=("saved", "mean"),
        paired_se=("saved", "sem"),
        wins=("wins", "sum"),
        ties=("ties", "sum"),
        losses=("losses", "sum"),
        by_count=("count", "sum"),
        by_timer=("timer", "sum"),
        by_idle=("idle", "sum"),
        at_end=("end", "sum"),
    )
    if not (agg.streams == cfg["draws"]).all():
        raise ValueError("Missing hybrid streams")
    agg["mean_wait"] = agg.pop("total_wait") / agg.jobs
    agg["policy"] = "hybrid"
    return agg.merge(
        check_hybrid_waits(raw, cfg), on=["model", "k", "m"], validate="one_to_one"
    )


def flag_frontiers(table):
    table["efficient"] = False
    for _, g in table.groupby("model"):
        for i, r in g.iterrows():
            dominates = (
                (g.nodes <= r.nodes)
                & (g.mean_wait <= r.mean_wait + 1e-9)
                & ((g.nodes < r.nodes) | (g.mean_wait < r.mean_wait - 1e-9))
            )
            table.loc[i, "efficient"] = not dominates.any()
    return table


def save(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=185, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def arrival_example(out):
    """Show the two hybrid triggers against the same time axis."""
    fig, ax = plt.subplots(figsize=(9.4, 3.95))
    fig.subplots_adjust(left=0.04, right=0.96, top=0.94, bottom=0.16)
    ax.set_xlim(-1.62, 6.2)
    ax.set_ylim(-0.24, 2.58)
    ax.set_xticks(range(7))
    ax.set_yticks([])
    ax.set_xlabel("Time since the first arrival")
    ax.set_axisbelow(True)
    ax.vlines(range(7), -0.18, 2.1, color="#edf0f5", lw=0.8, zorder=0)
    ax.text(-1.6, 2.37, "Hybrid", fontsize=15, weight="bold")
    ax.text(0, 2.37, "5 jobs", color=BLUE, fontsize=14, weight="bold")
    ax.text(0.79, 2.37, "or", color=GRAY, fontsize=13)
    ax.text(1.27, 2.37, "4 time units", color=ROSE, fontsize=14, weight="bold")
    ax.text(4, 2.37, "Deadline", color=ROSE, fontsize=11.5, ha="center")
    ax.vlines(4, 0.05, 2.2, color=ROSE, lw=1.6, linestyle=(0, (3, 3)), zorder=2)
    for y, arrivals in [(1.65, [0, 1, 2.5, 5, 6]), (0.52, [0, 0.75, 1.5, 2.25, 3, 5])]:
        first = next(batches(np.array(arrivals), "hybrid", (5, 4), np.inf))
        count = first.reason == "count"
        ax.text(
            -1.6,
            y + 0.08,
            "Count first" if count else "Timer first",
            weight="bold",
            fontsize=13,
            va="center",
        )
        ax.text(
            -1.6,
            y - 0.19,
            f"{first.stop} jobs placed",
            color=GRAY,
            fontsize=11.5,
            va="center",
        )
        ax.hlines(y, 0, 6, color="#ced6e1", lw=1.3)
        ax.hlines(y, 0, first.release, color=VIOLET, lw=3, zorder=2)
        for j, t in enumerate(arrivals, 1):
            included = j <= first.stop
            fill = BLUE if j == 5 and included else VIOLET if included else "#e5eaf0"
            ax.scatter(t, y, s=370, facecolor=fill, edgecolor="white", lw=1.6, zorder=4)
            ax.text(
                t,
                y,
                str(j),
                ha="center",
                va="center",
                color="white" if included else GRAY,
                weight="bold",
                fontsize=10.5,
                zorder=5,
            )
        if not count:
            ax.scatter(4, y, s=70, color=ROSE, marker="s", zorder=4)
        ax.text(
            first.release - 0.08,
            y - 0.29,
            f"Close at {first.release:g}",
            fontsize=11.5,
            color=BLUE if count else ROSE,
            ha="right" if not count else "center",
            va="top",
            weight="medium",
        )
    save(fig, out, "arrival_clock")


def formulation(out):
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.axis("off")
    lines = [
        ("Minimize new nodes", r"$\min\quad \sum_{j\in N} y_j$"),
        ("Place each job once", r"$\sum_{j\in E\,\cup\, N} x_{ij}=1\quad (i\in B)$"),
        (
            "Use remaining space",
            r"$\sum_{i\in B} d_{ir} x_{ij}\leq R_{jr}\quad (j\in E,\;r\in D)$",
        ),
        (
            "Open new nodes as needed",
            r"$\sum_{i\in B} d_{ir} x_{ij}\leq C_r y_j\quad (j\in N,\;r\in D)$",
        ),
        ("Keep jobs indivisible", r"$x_{ij},\;y_j\in\{0,1\}$"),
    ]
    ax.plot([0.02, 0.02], [0.83, 1], lw=2.3, color=BLUE, transform=ax.transAxes)
    for i, (label, expr) in enumerate(lines):
        y = 0.91 - i * 0.208
        ax.text(
            0.052,
            y,
            expr,
            va="center",
            fontsize=16,
            math_fontfamily="stix",
            color=BLUE if not i else INK,
            transform=ax.transAxes,
        )
        ax.text(
            0.66,
            y,
            label,
            va="center",
            fontsize=11.5,
            color=GRAY if i else BLUE,
            weight="medium",
            transform=ax.transAxes,
        )
    save(fig, out, "formulation")


STYLES = {
    "k": ("Count", BLUE, "o"),
    "m": ("Timer", ROSE, "s"),
    "hybrid": ("Hybrid", VIOLET, "^"),
}


def display_grid(values):
    """Keep near-full batches in the raw data for validation."""
    return [v for v in values if v <= 160]


def reference_lines(ax, table, model):
    """Compare mean node counts on the same streams as the displayed policy."""
    group = table[table.model == model]
    base = group[group.policy.isin(["first_fit", "best_fit"])].set_index("policy")
    for level, label, shade, dash in [
        (base.loc["first_fit", "nodes"], "First-Fit", "#77869b", (6, 3)),
        (base.loc["best_fit", "nodes"], "Best-Fit", "#28384e", (2, 2)),
        (base.loc["best_fit", "offline"], "Offline optimum", "#52667a", (7, 3, 1.5, 3)),
    ]:
        ax.axhline(level, color=shade, ls=(0, dash), lw=1.55, label=label, zorder=1.8)


def policy_panels(table, out, *, trace=False):
    """Compare each policy to the two greedy rules and the offline optimum."""
    data = table[table.model.isin(MODELS)]
    timer = None if trace else pd.read_csv(out / "deadlines.csv.gz")
    wide, panels = plt.subplots(2, 3, figsize=(13.9, 7.6 if trace else 7.35), sharey="row")
    wide.subplots_adjust(
        wspace=0.115, hspace=0.63 if trace else 0.48, bottom=0.235, top=0.90,
        left=0.115, right=0.985,
    )
    for col, (policy, (name, color, marker)) in enumerate(STYLES.items()):
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.15))
        paired = trace and policy == "hybrid"
        fig.subplots_adjust(wspace=0.22, bottom=0.39 if paired else 0.31)
        for row, (ax, model) in enumerate(zip(axes, MODELS)):
            group = data[(data.model == model) & (data.policy == policy)]
            if trace:
                if policy == "hybrid":
                    group = group[group.hybrid_sweep].sort_values("k")
                if policy == "m":
                    vals = (
                        group.assign(minutes=(group.m * 60).round().astype(int))
                        .set_index("minutes")
                        .nodes.sort_index()
                    )
                else:
                    vals = (
                        group[group.k.isin([1, 2, 3, 5, 8, 10, 20, 40, 80, 160])]
                        .set_index("k")
                        .nodes.sort_index()
                    )
            elif policy == "m":
                vals = (
                    timer[(timer.model == model) & (timer.m <= 160)]
                    .groupby("m")
                    .nodes.mean()
                )
            else:
                if policy == "hybrid":
                    group = group[group.k == group.m + 1]
                vals = group[group.k <= 160].set_index("k").nodes.sort_index()
            reference_lines(ax, data, model)
            ax.set_title(f"{name}  ·  {model}", loc="left", color=color)
            ax.grid(axis="y")
            ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
            ax.margins(y=0.11)
            # Shift only the Timer coordinates so zero remains visible on a log axis.
            offset = int(policy == "m")
            ticks = np.array(
                [0, 5, 10, 20, 40, 80, 160]
                if offset
                else [1, 2, 5, 10, 20, 40, 80, 160]
            )
            if trace and policy == "m":
                # Show one measured setting per tick in the OpenB sweep only.
                ticks = np.array([0, 1, 5, 15, 30, 60, 120, 240, 480, 960])
                vals = vals.loc[ticks]
            ax.set_xscale("log", base=2)
            if paired:
                assert np.array_equal(group.k, ticks)
                minutes = (group.m * 60).round().astype(int)
                ax.set_xticks(
                    ticks, [f"{k}\n{m}" for k, m in zip(ticks, minutes)], fontsize=10.5
                )
                ax.text(
                    -0.038,
                    -0.067,
                    "k\nm",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=10.5,
                    color=GRAY,
                )
                ax.axvline(
                    np.sqrt(20 * 40), color="#99a5b6", ls=(0, (2, 3)), lw=1.15, zorder=1
                )
            else:
                ax.set_xticks(ticks + offset, [str(t) for t in ticks])
            ax.minorticks_off()
            ax.set_xlim(0.84, 1150 if trace and policy == "m" else 190)
            ax.plot(
                vals.index + offset,
                vals,
                color=color,
                marker=marker,
                lw=2.35,
                ms=6.3,
                mec="white",
                mew=0.9,
            )
            panel = panels[row, col]
            reference_lines(panel, data, model)
            panel.set_xscale("log", base=2)
            panel.set_xlim(ax.get_xlim())
            panel.grid(axis="y")
            panel.yaxis.set_major_locator(MaxNLocator(5, integer=True))
            panel.set_xticks(
                ticks + offset,
                [t.get_text() for t in ax.get_xticklabels()],
                fontsize=10.8,
            )
            panel.minorticks_off()
            panel.margins(y=0.13)
            panel.plot(
                vals.index + offset,
                vals,
                color=color,
                marker=marker,
                lw=2.3,
                ms=6.5,
                mec="white",
                mew=0.85,
            )
            if not row:
                panel.set_title(name, color=color, fontsize=15)
            if not col:
                panel.set_ylabel(model + "\nMean nodes used", fontsize=12, labelpad=12)
            if trace and policy == "m":
                for chart in (ax, panel):
                    chart.axvline(61, color="#99a5b6", ls=(0, (2, 3)), lw=1.1, zorder=1)
            if paired:
                panel.axvline(np.sqrt(20 * 40), color="#99a5b6", ls=(0, (2, 3)), lw=1.1)
                panel.text(
                    -0.035,
                    -0.057,
                    "k\nm",
                    transform=panel.transAxes,
                    ha="right",
                    va="top",
                    fontsize=10.8,
                    color=GRAY,
                )
            legend = {
                "k": "Batch size k (jobs)",
                "m": "Deadline m (minutes)"
                if trace
                else "Deadline m (mean arrival gaps)",
                "hybrid": "Count k and deadline m (minutes)"
                if trace
                else "Batch size k with m = k − 1",
            }
            panel.set_xlabel(
                legend[policy],
                fontsize=11.4,
                labelpad=8 if paired else (20 if trace else 8),
            )
        axes[0].set_ylabel("Mean nodes used")
        label = {
            "k": "Batch size k (jobs)",
            "m": "Deadline m (mean arrival gaps)",
            "hybrid": "Batch size k (jobs)",
        }[policy]
        if trace:
            label = {
                "k": "Batch size k (jobs)",
                "m": "Deadline m (minutes)",
                "hybrid": "Job count k (top) and deadline m in minutes (bottom)",
            }[policy]
        fig.supxlabel(label, y=0.127, fontsize=12)
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="lower center",
            ncol=3,
            handlelength=3,
            fontsize=11,
        )
        save(fig, out, "openb_" + policy if trace else policy)
    wide.legend(
        *panels[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        handlelength=3,
        fontsize=11.5,
        bbox_to_anchor=(0.54, 0.006),
    )
    save(wide, out, "openb_grid" if trace else "poisson_grid")


def trace_compare(table, out, policy):
    """Hold one hybrid threshold fixed to isolate the effect of the other."""
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.25))
    name, color, marker = STYLES[policy]
    table = table.assign(m=table.m * 60)
    other, fixed = ("m", 30) if policy == "k" else ("k", 5)
    for ax, model in zip(axes, MODELS):
        d = table[table.model == model]
        single = d[d.policy == policy].sort_values(policy)
        both = d[(d.policy == "hybrid") & (d[other] == fixed)].sort_values(policy)
        shown = display_grid(single[policy].tolist())
        single = single[single[policy].isin(shown)]
        both = both[both[policy].isin(shown)]
        x = np.arange(len(single))
        ax.set_title(f"{name} ({policy})  ·  {model}", loc="left", color=color)
        ax.grid(axis="y")
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        reference_lines(ax, table, model)
        ax.plot(
            x,
            single.nodes,
            color=color,
            marker=marker,
            lw=2.25,
            ms=6.6,
            mec="white",
            mew=1,
            label=f"{name} ({policy})",
        )
        ax.plot(
            x,
            both.nodes,
            color=VIOLET,
            marker="^",
            mfc="white",
            ls="--",
            lw=2.05,
            label=f"Hybrid ({other} = {fixed}" + (" min)" if other == "m" else ")"),
        )
        ax.set_xticks(
            x,
            [f"{v:g}" for v in single[policy]],
            ha="center",
            fontsize=10.5,
        )
        ax.margins(y=0.12)
    axes[0].set_ylabel("Mean nodes used")
    fig.subplots_adjust(wspace=0.24, bottom=0.29)
    fig.supxlabel(
        "Batch size k (jobs)" if policy == "k" else "Timer m (minutes)",
        y=0.06,
        fontsize=12,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    order = [3, 4, 0, 1, 2]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.01),
        fontsize=10.5,
        columnspacing=1.1,
        handlelength=2,
    )
    save(fig, out, "trace_" + policy)


def frontier(table, out, cfg, *, trace=False):
    """Compare OpenB policies through 60 minutes and Poisson through 81 gaps."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    fig.subplots_adjust(wspace=0.24, top=0.86, bottom=0.30)
    for ax, model in zip(axes, MODELS):
        sub = table[table.model == model]
        if trace:
            sub = sub.assign(mean_wait=sub.mean_wait * 60)
        else:
            sub = sub[(sub.k.fillna(0) <= 160) & (sub.m.fillna(0) <= 160)]
        end, step = (60, 10) if trace else (81, 20)
        if not trace:
            sub = sub[sub.mean_wait <= end]
        ax.set_title(
            f"{model}   ·   {cfg['draws']} " + ("blocks" if trace else "streams"),
            loc="left",
            fontsize=13,
        )
        reference_lines(ax, table, model)
        ax.grid(axis="y")
        if trace:
            ticks = np.array([0, 1, 3, 5, 10, 20, 30, 60])
            ax.set_xscale("log")
            ax.set_xticks(ticks + 1, [str(t) for t in ticks])
            ax.set_xlim(0.88, end + 1)
            ax.minorticks_off()
            # Separate the distant offline reference from the short-wait range.
            shown = sub[sub.mean_wait <= end]
            ax.set_ylim(shown.nodes.min() - 0.09, shown.nodes.max() + 0.09)
            box = ax.get_position()
            ax.set_position([box.x0, box.y0 + 0.105, box.width, box.height - 0.105])
            strip = fig.add_axes([box.x0, box.y0, box.width, 0.055], sharex=ax)
            offline = sub.offline.iloc[0]
            strip.set_ylim(offline - 0.07, offline + 0.07)
            strip.set_yticks([offline], [f"{offline:.2f}"])
            strip.axhline(offline, color="#52667a", ls=(0, (7, 3, 1.5, 3)), lw=1.55)
            ax.tick_params(labelbottom=False)
            for x in (0, 1):
                for y in (-0.047, -0.068):
                    ax.plot([x-0.012, x+0.012], [y-0.012, y+0.012],
                            transform=ax.transAxes, color=GRAY, lw=1, clip_on=False)
        else:
            ax.set(xlim=(-end * 0.024, end), xticks=np.arange(0, end, step))
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=not trace))
        ax.margins(y=0.1)
        if ax is axes[0]:
            ax.set_ylabel("Mean nodes used")
        for policy, (name, color, marker) in STYLES.items():
            pts = (
                sub[sub.policy == policy]
                .sort_values(["mean_wait", "nodes"])
                .drop_duplicates("mean_wait")
            )
            best = pts[pts.nodes < pts.nodes.cummin().shift(fill_value=np.inf)]
            if not trace:
                ax.scatter(pts.mean_wait, pts.nodes, s=15, color="#a6b5c9", alpha=0.75)
            ax.plot(
                best.mean_wait + int(trace),
                best.nodes,
                color=color,
                lw=2.1,
                marker=marker,
                ms=6.4 if policy != "hybrid" else 4.5,
                zorder=4 if policy == "m" else 3,
                mfc="white" if policy == "m" else color,
                ls={"k": "-", "m": "--", "hybrid": (0, (1.5, 1.8))}[policy],
                label={"k": "Count (k)", "m": "Timer (m)", "hybrid": "Hybrid"}[policy]
                if trace
                else name,
            )
    handles, labels = axes[0].get_legend_handles_labels()
    order = [3, 4, 5, 0, 1, 2]
    fig.supxlabel(
        "Mean wait per job (minutes, log spacing for wait + 1)"
        if trace
        else "Mean wait per job (mean arrival gaps)",
        y=0.135,
        fontsize=12,
    )
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="lower center",
        ncol=6,
        fontsize=10.5,
        columnspacing=1.2,
        handlelength=2.6,
    )
    save(fig, out, "trace_frontier" if trace else "wait")


def smooth_waits(w, deadline, *, max_sigma=np.inf):
    """Gaussian smoothing on the original time scale, reflected at both boundaries."""
    if w.max() == 0:
        return np.array([0.0, 0.0]), np.array([0.0, float(len(w))])
    sigma = min(max_sigma, max(0.45, 0.035 * w.max()))
    upper = int(min(deadline, np.ceil(w.max() + 4 * sigma)))
    hist = np.bincount(np.floor(w + 0.5).astype(int), minlength=upper + 1)
    radius = int(np.ceil(4 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    smoothed = np.convolve(
        np.pad(hist, radius, mode="symmetric"), kernel / kernel.sum(), mode="valid"
    )
    return np.arange(len(hist)), smoothed


def distribution(waits, grid, p, out, *, trace=False):
    """Animate a single highlighted curve while keeping the other settings visible."""
    name, color, _ = STYLES[p]
    long_trace = trace and p == "k"
    floor = 0.1
    series = []
    for v in grid:
        w = waits[v] if p == "hybrid" else waits[f"{p}{v}"]
        deadline = v[1] if p == "hybrid" else (v if p == "m" else np.inf)
        label = f"k = {v[0]}    m = {v[1]}" if p == "hybrid" else f"{p} = {v}"
        if trace:
            w = w * 60
            x, y = smooth_waits(w, np.round(60 * deadline), max_sigma=2)
            if p != "k":
                label = (
                    f"k = {v[0]}    " if p == "hybrid" else ""
                ) + f"m = {60 * deadline:g} min"
        else:
            x, y = smooth_waits(w, deadline)
        y = np.ma.masked_less_equal(y, 0)
        series.append(
            (label, x, y, w.mean(), np.quantile(w, 0.95), w.max(), int((w > 300).sum()))
        )
    fig, ax = plt.subplots(figsize=(10.4, 5.3))
    fig.subplots_adjust(left=0.115, right=0.96, top=0.77, bottom=0.15)
    xmax = (300 if long_trace else 60) if trace else 220
    ymax = 10000 if trace else 50000
    prefix = "trace_" if trace else ""
    writer = PillowWriter(fps=0.65)
    with writer.saving(
        fig, str(out / f"{prefix}wait_{p}.gif"), dpi=140 if trace else 130
    ):
        for i, (label, x, y, mean, p95, longest, beyond) in enumerate(series):
            fig.texts.clear()
            fig.text(
                0.045,
                0.93,
                f"{name}   /   V100M16"
                + ("   /   OpenB" if trace else "   /   Poisson"),
                fontsize=16,
                weight="bold",
            )
            fig.text(
                0.96, 0.93, label, fontsize=16, weight="bold", color=color, ha="right"
            )
            fig.text(
                0.045,
                0.85,
                (
                    f"Mean  {mean:.1f} min     95th percentile  {p95:.1f} min     Longest  {longest:.1f} min"
                    + (f"     Over 300 min  {beyond}" if long_trace else "")
                    if trace
                    else f"Mean wait  {mean:.1f}      95th percentile  {p95:.1f}"
                ),
                fontsize=12,
                color=GRAY,
            )
            fig.text(0.96, 0.85, f"{i + 1} / {len(series)}", ha="right", color=GRAY)
            fig.text(
                0.52,
                0.025,
                "Wait per job (minutes)" if trace else "Wait per job (time units)",
                ha="center",
                fontsize=13,
            )
            ax.clear()
            ax.set_xlim(0, xmax)
            ax.set_xticks(np.linspace(0, xmax, 5) if trace else np.arange(0, xmax, 40))
            ax.set_yscale("log", nonpositive="mask")
            ax.minorticks_off()
            ticks = [0.1, 1, 10, 100, 1000, 10000]
            ax.set_yticks(ticks, [f"{v:,}" for v in ticks])
            ax.set_ylim(floor, ymax)
            ax.tick_params(labelsize=10.5)
            ax.grid(axis="y")
            ax.set_ylabel("Jobs (log scale)")
            for j, (_, xx, yy, *_) in enumerate(series):
                if j != i:
                    ax.plot(xx, yy, color="#bac7d7", lw=1.25, alpha=0.8)
            ax.fill_between(x, floor, y, color=color, alpha=0.10)
            ax.plot(x, y, color=color, lw=2.9, zorder=4)
            if mean == 0:
                ax.vlines(0, floor, min(y[-1], ymax), color=color, lw=4, clip_on=False)
                ax.scatter([0], [y[-1]], s=42, color=color, zorder=6, clip_on=False)
                ax.text(
                    0.05,
                    0.75,
                    f"All {int(y[-1]):,} jobs wait zero time",
                    color=color,
                    weight="bold",
                    transform=ax.transAxes,
                )
            else:
                ax.axvline(mean, ls="--", color=color, lw=1.4, alpha=0.85)
                if not np.ma.is_masked(y[-1]) and y[-1] > floor:
                    ax.vlines(x[-1], floor, y[-1], color=color, lw=1.5)
            writer.grab_frame()
    plt.close(fig)


def hybrid_waits(data, cfg):
    grid = list(zip(display_grid(cfg["k"]), display_grid(cfg["m"]), strict=True))
    sizes = data[(data.model == "V100M16") & (data.policy == "first_fit")].sort_values(
        "seed"
    )
    result = {}
    for pair in grid:
        values = []
        for r in sizes.itertuples():
            t = clock(r.seed, r.jobs, cfg["clock_seed"])
            events = list(batches(t, "hybrid", pair, np.inf))
            values.append(
                np.repeat(
                    [b.release for b in events], [b.stop - b.start for b in events]
                )
                - t
            )
        result[pair] = np.concatenate(values)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    out = parser.parse_args().output
    cfg = json.loads((out / "config.json").read_text())
    data = pd.read_csv(out / "runs.csv.gz")
    if not set(MODELS).issubset(cfg["nodes"]):
        parser.error("The paired figures require both V100M16 and P100")
    with np.load(out / "v100m16_waits.npz") as waits:
        base = summarize(data, cfg, waits)
        raw = pd.read_csv(out / "hybrid.csv.gz")
        hybrid = hybrid_summary(raw, data, cfg)
        table = flag_frontiers(pd.concat([base, hybrid], ignore_index=True))
        table.to_csv(out / "summary.csv", index=False, float_format="%.8g")
        arrival_example(out)
        formulation(out)
        frontier(table, out, cfg)
        policy_panels(table, out)
        for p in ("k", "m"):
            distribution(waits, display_grid(cfg[p]), p, out)
        samples = hybrid_waits(data, cfg)
        distribution(samples, list(samples), "hybrid", out)


if __name__ == "__main__":
    main()
