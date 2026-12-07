"""Rebuild Phase 2's supplemental analyses from the paired runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from studies.phase2 import OUT
from studies.phase2_budget import aggregate, evaluate, policies
from studies.phase2_extensions import MODELS, clocks, scenarios
from studies.phase2_idle import TAILS, TRACE_CUTOFFS
from studies.phase2_matched import COUNTS as MATCH_COUNTS
from studies.phase2_report import (
    BLUE,
    GRAY,
    ROSE,
    VIOLET,
    display_grid,
    plt,
    reference_lines,
    save,
)
from studies.phase2_scale import DRAWS, SETTINGS, SIZES

RULES = {
    "k": ("Count", BLUE, "o"),
    "m": ("Timer", ROSE, "s"),
    "hybrid": ("Hybrid", VIOLET, "^"),
}


def verify(x, cfg):
    """Check dispatch times independently from deadlines and gaps."""
    required = {
        (kind, p, k, m, cut)
        for kind in ["Poisson", "Gamma", "OpenB"]
        for p, k, m, cut in scenarios(kind, cfg)
    }
    for (model, seed), g in x.query("method=='ILP'").groupby(["model", "seed"]):
        if (
            len(g) != len(required)
            or set(zip(g.clock, g.policy, g.k, g.m, g.cutoff)) != required
        ):
            raise ValueError("Missing or duplicate scenario")
        n = g.jobs.iloc[0]
        if (g.jobs != n).any() or (g.nodes < g.offline).any():
            raise ValueError("Inconsistent stream")
        for name, t in clocks(seed, n, cfg["clock_seed"]):
            breaks = np.flatnonzero(np.diff(t) > cfg["sensitivity_idle"])
            cutoff = np.full(n, np.inf)
            start = 0
            for end in breaks:
                cutoff[start : end + 1] = t[end] + cfg["sensitivity_idle"]
                start = end + 1
            for r in g[g.clock == name].itertuples():
                i = 0
                w = np.empty(n)
                batches = 0
                while i < n:
                    c = t[i + r.k - 1] if r.k and i + r.k <= n else np.inf
                    b = min(
                        c,
                        t[i] + r.m if r.policy != "k" else np.inf,
                        cutoff[i] if r.cutoff else np.inf,
                        t[-1],
                    )
                    j = np.searchsorted(t, b, side="right")
                    # A count dispatch is immediate, even for tied timestamps.
                    if b == c and i + r.k <= n:
                        j = i + r.k
                    w[i:j] = b - t[i:j]
                    i = j
                    batches += 1
                if (
                    abs(w.mean() - r.mean_wait) > 1e-7
                    or abs(w.max() - r.max_wait) > 1e-7
                    or (r.policy != "k" and w.max() > r.m + 1e-9)
                    or batches != r.batches
                    or abs(np.quantile(w, 0.95) - r.p95_wait) > 1e-7
                ):
                    raise ValueError(f"Bad wait: {model} {seed} {name} {r.k} {r.m}")
    if x.groupby(["model", "seed"]).ngroups != len(MODELS) * cfg["draws"]:
        raise ValueError("Incomplete workload set")


def paired(x):
    """Bootstrap complete demand streams while keeping all policies paired."""
    sample = (
        x[x.clock == "Poisson"]
        .pivot(
            index=["model", "policy", "k", "m", "cutoff", "seed"],
            columns="method",
            values="nodes",
        )
        .dropna()
    )
    groups = []
    for keys, g in sample.groupby(level=["model", "policy", "k", "m", "cutoff"]):
        for method in ("FFD", "BFD"):
            delta = (g[method] - g.ILP).to_numpy()
            rng = np.random.default_rng(657)
            means = rng.choice(delta, (10000, len(delta))).mean(axis=1)
            groups.append(
                (
                    *keys,
                    method,
                    len(delta),
                    delta.mean(),
                    *np.quantile(means, [0.025, 0.975]),
                    (delta > 0).sum(),
                    (delta == 0).sum(),
                    (delta < 0).sum(),
                )
            )
    return pd.DataFrame(
        groups,
        columns=[
            "model",
            "policy",
            "k",
            "m",
            "cutoff",
            "heuristic",
            "streams",
            "saved_by_ilp",
            "low",
            "high",
            "wins",
            "ties",
            "losses",
        ],
    )


def panels(ylabel, xlabel=None, height=4.25):
    fig, axes = plt.subplots(1, 2, figsize=(10.25, height))
    fig.subplots_adjust(wspace=0.25, bottom=0.27)
    for ax, model in zip(axes, MODELS):
        ax.set_title(model, loc="left")
        ax.grid(axis="y")
        ax.margins(y=0.14)
    axes[0].set_ylabel(ylabel)
    if xlabel:
        fig.supxlabel(xlabel, fontsize=12, y=0.105)
    return fig, axes


def finish(fig, axes, out, name):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=len(labels),
        fontsize=11,
        columnspacing=1.4,
        handlelength=2,
    )
    save(fig, out, name)


def sorting_plot(data, out):
    fig, axes = panels("Mean nodes saved by the ILP", "Jobs per batch (k)")
    for ax, model in zip(axes, MODELS):
        ax.axhline(0, color=GRAY, lw=1.2)
        sub = data[(data.model == model) & (data.policy == "k")]
        sub = sub[sub.k.isin(display_grid(sub.k.unique()))]
        for fn, label, color, marker, off in [
            ("FFD", "vs. sorted First-Fit", BLUE, "o", -0.09),
            ("BFD", "vs. sorted Best-Fit", ROSE, "s", 0.09),
        ]:
            g = sub[sub.heuristic == fn].sort_values("k")
            xp = np.arange(len(g))
            ax.errorbar(
                xp + off,
                g.saved_by_ilp,
                yerr=[g.saved_by_ilp - g.low, g.high - g.saved_by_ilp],
                color=color,
                marker=marker,
                lw=1.6,
                capsize=3,
                label=label,
                ms=5,
            )
        ax.set_xticks(xp, g.k.astype(int), rotation=45, fontsize=10)
    finish(fig, axes, out, "sorting")


def scale_plot(raw, out):
    if len(raw) != DRAWS * len(MODELS) * len(SETTINGS) * len(SIZES):
        raise ValueError("Incomplete scaling experiment")
    fig, axes = panels("First-Fit gap closed (%)", "Requests sampled before filtering")
    for ax, model in zip(axes, MODELS):
        for policy, (label, color, marker) in RULES.items():
            g = raw[(raw.model == model) & (raw.policy == policy)]
            by = g.groupby("requested")[["nodes", "offline", "first_fit"]].sum()
            fraction = (by.first_fit - by.nodes) / (by.first_fit - by.offline)
            ax.plot(
                np.arange(len(by)),
                100 * fraction,
                color=color,
                marker=marker,
                lw=1.8,
                ls="--" if policy == "m" else "-",
                label=label,
            )
        ax.set_xticks(np.arange(len(by)), [f"{n:,}" for n in by.index], fontsize=10.5)
        ax.axhline(100, color=GRAY, ls=":", lw=1.2)
    finish(fig, axes, out, "horizon")


def budget_plot(results, out):
    fig, axes = panels(
        "Mean nodes on held-out streams", "Target mean wait (time units)"
    )
    for ax, model in zip(axes, MODELS):
        for key, label, color, marker in [
            ("Coarse", "Original grid", GRAY, "s"),
            ("Fixed", "Finer grid", BLUE, "o"),
            ("Mix", "Finer grid + LP mixture", VIOLET, "^"),
        ]:
            g = results[(results.model == model) & (results.selector == key)]
            ax.plot(
                g.budget,
                g.nodes,
                marker=marker,
                ms=5,
                color=color,
                lw=1.9,
                label=label,
                ls="--" if key == "Mix" else "-",
            )
        ax.set_xticks(
            [0, 40, 80, 120, 160, 200],
            fontsize=10,
            labels=["0", "40", "80", "120", "160", "200"],
        )
    finish(fig, axes, out, "budget")


def clock_plot(x, out):
    sub = x[
        (x.model == "V100M16")
        & (x.method == "ILP")
        & (((x.policy == "k") & (x.k == 80)) | ((x.policy != "k") & (x.m == 79)))
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.25, 4.05))
    fig.subplots_adjust(wspace=0.24, bottom=0.23)
    xp = np.arange(3)
    for ax, title in zip(axes, ["Mean wait per job", "Mean nodes above offline"]):
        ax.set_title(title, loc="left")
        ax.grid(axis="y")
        ax.set_xticks(xp, ["Poisson", "Bursty", "OpenB gaps"])
    for idx, (policy, (label, color, _)) in enumerate(RULES.items()):
        g = sub[sub.policy == policy]
        agg = (
            g.assign(time=g.jobs * g.mean_wait, excess=g.nodes - g.offline)
            .groupby("clock")
            .agg(total=("time", "sum"), jobs=("jobs", "sum"), extra=("excess", "mean"))
            .loc[["Poisson", "Gamma", "OpenB"]]
        )
        for ax, values in zip(axes, [agg.total / agg.jobs, agg.extra]):
            ax.bar(
                xp + 0.245 * (idx - 1), values, width=0.225, color=color, label=label
            )
            ax.margins(y=0.1)
    finish(fig, axes, out, "clocks")


def idle_summary(raw, draws):
    """Use each job once for delays and each matched stream once for nodes."""
    keys = ["source", "model", "stream"]
    if set(zip(raw.source, raw.model)) != {
        (a, b) for a in ("Poisson", "OpenB") for b in MODELS
    }:
        raise ValueError("Missing idle experiment")
    for (source, model), group in raw.groupby(keys[:2]):
        streams = range(draws) if source == "Poisson" else range(0, 7064, 400)
        expected = (
            sorted(-np.log(p) if p else np.inf for p in TAILS)
            if source == "Poisson"
            else np.array(TRACE_CUTOFFS) / 60
        )
        if set(group.stream) != set(streams):
            raise ValueError(f"Missing streams for {model}")
        for _, g in group.groupby("stream"):
            if (
                len(g) != len(expected)
                or not (g.policy == "k").all()
                or not np.allclose(sorted(g.idle_limit), expected)
                or g.jobs.nunique() != 1
                or g.offline.nunique() != 1
                or (g.nodes < g.offline).any()
                or (g.mean_wait < 0).any()
                or (g.mean_wait > g.max_wait + 1e-8).any()
                or g.loc[np.isinf(g.idle_limit), "idle_releases"].any()
            ):
                raise ValueError("Unmatched idle comparisons")
    result = (
        raw.assign(total=raw.jobs * raw.mean_wait, extra=raw.nodes - raw.offline)
        .groupby(["source", "model", "policy", "idle_limit"], as_index=False)
        .agg(
            nodes=("nodes", "mean"),
            extra=("extra", "mean"),
            total=("total", "sum"),
            jobs=("jobs", "sum"),
            tail=("tail", "first"),
            max_wait=("max_wait", "max"),
            idle_releases=("idle_releases", "sum"),
            batches=("batches", "sum"),
        )
    )
    result["mean_wait"] = result.pop("total") / result.jobs
    return result


def idle_plot(data, source, out):
    trace = source == "OpenB"
    unit = "minutes" if trace else "time units"
    ref = pd.read_csv(out / ("trace_summary.csv" if trace else "summary.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.75), sharex="col")
    fig.subplots_adjust(wspace=0.24, hspace=0.20, bottom=0.21)
    chosen = 2 if trace else 4
    for j, model in enumerate(MODELS):
        g = data[(data.source == source) & (data.model == model)].sort_values(
            "idle_limit"
        )
        x = np.arange(len(g))
        axes[0, j].set_title(model, loc="left")
        for row, values in enumerate([g.mean_wait * (60 if trace else 1), g.nodes]):
            ax = axes[row, j]
            ax.axvspan(chosen - 0.15, chosen + 0.15, color="#e7eef4", zorder=0)
            ax.grid(axis="y")
            if row:
                reference_lines(ax, ref, model)
            ax.plot(x, values, marker="o", color=BLUE, lw=2.2, ms=6.8, mec="white")
            ax.margins(y=0.15, x=0.08)
        axes[1, j].set_xticks(
            x,
            [
                (f"{v * 60:g}" if trace else f"{v:.2f}") if np.isfinite(v) else "Off"
                for v in g.idle_limit
            ],
        )
        axes[1, j].get_xticklabels()[chosen].set_weight("bold")
    axes[0, 0].set_ylabel(f"Mean wait ({unit})")
    axes[1, 0].set_ylabel("Mean nodes used")
    fig.supxlabel(f"Idle cutoff for k = 80 ({unit})", y=0.085, fontsize=12)
    fig.legend(
        *axes[1, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        handlelength=3,
    )
    save(fig, out, "trace_idle" if trace else "idle")


def matched_summary(raw, draws):
    """Pair by seed. Resample entire seeds jointly across all simulated contrasts."""
    keys = ["source", "model", "k"]
    expected = {
        (name, model, k)
        for name, grid in MATCH_COUNTS.items()
        for model in MODELS
        for k in grid
    }
    groups = raw.groupby(keys)
    if set(groups.groups) != expected or raw.duplicated(keys + ["stream"]).any():
        raise ValueError("Missing or duplicate matched cases")
    rows = []
    simulated = {}
    for key, g in groups:
        source, model, k = key
        g = g.sort_values("stream")
        real = source == "OpenB"
        if (
            g.stream.tolist() != list(range(0, 7064, 400) if real else range(draws))
            or g.m.nunique() != 1
        ):
            raise ValueError("Mismatched thresholds or streams")
        delta = (g.timer_nodes - g.count_nodes).to_numpy()
        if not real:
            simulated[key] = delta
        a, b = (np.average(w, weights=g.jobs) for w in (g.count_wait, g.timer_wait))
        if (g.timer_max > g.m + 1e-8).any() or abs(a - b) > 0.01:
            raise ValueError(f"Deadline or wait match failed for {key}: {a}, {b}")
        rows.append(
            {
                "source": source,
                "model": model,
                "k": k,
                "m": g.m.iloc[0],
                "streams": len(g),
                "count_wait": a,
                "timer_wait": b,
                "count_nodes": g.count_nodes.mean(),
                "timer_nodes": g.timer_nodes.mean(),
                "delta": delta.mean(),
                "count_wins": (delta > 0).sum(),
                "ties": (delta == 0).sum(),
                "timer_wins": (delta < 0).sum(),
                "count_max": g.count_max.max(),
                "timer_max": g.timer_max.max(),
                "count_batch_size": g.jobs.sum() / g.count_batches.sum(),
                "timer_batch_size": g.jobs.sum() / g.timer_batches.sum(),
            }
        )
    table = pd.DataFrame(rows).set_index(keys)
    table["low"] = table["high"] = np.nan
    if draws > 1:
        # A common maximum standardized deviation protects the whole family.
        mat = np.column_stack(list(simulated.values())).astype(float)
        weights = np.random.default_rng(657).multinomial(
            draws, np.full(draws, 1 / draws), size=10000
        )
        se = mat.std(axis=0, ddof=1) / np.sqrt(draws)
        diff = (weights / draws) @ (mat - mat.mean(axis=0))
        z = np.divide(diff, se, out=np.zeros_like(diff), where=se > 0)
        critical = np.quantile(np.max(np.abs(z), axis=1), 0.95)
        for key, width in zip(simulated, critical * se):
            if width > 0:
                table.loc[key, ["low", "high"]] = table.loc[key, "delta"] + np.array(
                    [-width, width]
                )
    return table.reset_index()


def matched_plot(data, out):
    """Signed node differences, with the same zero and scale for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(10.15, 7.0), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.10, left=0.16, right=0.98, bottom=0.125, top=0.87)
    names = {"Poisson": "Poisson", "Gamma": "Bursty", "OpenB": "Recorded"}
    limit = np.nanmax(np.abs(data[["delta", "low", "high"]].values)) * 1.18
    for ax, model in zip(axes, MODELS):
        ax.set_title(model, fontsize=15, pad=29)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(14.5, -0.8)
        ax.axvline(0, color=GRAY, lw=1)
        ax.grid(axis="x", alpha=0.75)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=12)
        for x, label, color in [
            (0.245, "Timer uses fewer", ROSE),
            (0.755, "Count uses fewer", BLUE),
        ]:
            ax.text(
                x,
                1.018,
                label,
                color=color,
                transform=ax.transAxes,
                ha="center",
                fontsize=11,
                weight="bold",
            )
        ticks, labels = [], []
        y = 0
        for name, counts in MATCH_COUNTS.items():
            ax.axhspan(y - 0.44, y + 0.44, color="#edf2f5")
            ax.text(
                0, y, names[name], ha="center", va="center", weight="bold", fontsize=11
            )
            y += 1
            for k in counts:
                r = data[
                    (data.model == model) & (data.source == name) & (data.k == k)
                ].iloc[0]
                ticks.append(y)
                labels.append(f"k = {k}")
                if np.isfinite(r.low):
                    ax.hlines(y, r.low, r.high, color=GRAY, lw=1.65)
                    ax.vlines([r.low, r.high], y - 0.105, y + 0.105, color=GRAY, lw=1.4)
                ax.scatter(
                    r.delta,
                    y,
                    color=BLUE if r.delta > 0 else ROSE if r.delta < 0 else GRAY,
                    edgecolor="white",
                    lw=0.7,
                    s=58,
                    zorder=4,
                )
                y += 1
        ax.set_yticks(ticks, labels, fontsize=11)
    fig.supxlabel("Mean nodes used by Timer minus Count", fontsize=12, y=0.03)
    save(fig, out, "matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output
    cfg = json.loads((out / "config.json").read_text())
    matched = matched_summary(pd.read_csv(out / "matched.csv.gz"), cfg["draws"])
    matched.to_csv(out / "matched_summary.csv", index=False)
    matched_plot(matched, out)
    idle = idle_summary(pd.read_csv(out / "idle.csv.gz"), cfg["draws"])
    idle.to_csv(out / "idle_summary.csv", index=False)
    for source in ("Poisson", "OpenB"):
        idle_plot(idle, source, out)
    x = pd.read_csv(out / "extensions.csv.gz")
    verify(x, cfg)
    effects = paired(x)
    if (
        len(effects) != len(MODELS) * (len(cfg["k"]) + 4) * 2
        or (effects.streams != cfg["draws"]).any()
    ):
        raise ValueError("Incomplete paired comparison")
    effects.to_csv(out / "paired.csv", index=False)
    data = policies(out)
    fine = pd.read_csv(out / "refined.csv.gz")
    if len(fine) != len(MODELS) * cfg["draws"] * 4:
        raise ValueError("Incomplete finer count grid")
    coarse = evaluate(data).query("selector=='Fixed'").assign(selector="Coarse")
    refined = evaluate(pd.concat([data, fine], ignore_index=True))
    comparisons = pd.concat([coarse, refined], ignore_index=True)
    comparisons.to_csv(out / "budget.csv", index=False)
    sorting_plot(effects, out)
    clock_plot(x, out)
    scale_plot(pd.read_csv(out / "scale.csv.gz"), out)
    budget_plot(aggregate(comparisons), out)


if __name__ == "__main__":
    main()
