"""Validate the expanded sweep and generate tables and figures from its recorded rows."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results" / "stage-1-expanded"
KEY = ["node_type", "instance"]
METHODS = {"first_fit": "FF", "best_fit": "BF", "first_fit_decreasing": "FFD",
           "best_fit_decreasing": "BFD", "ilp": "ILP"}
COLORS = ["#29649a", "#b44f28", "#2e7d63", "#785396", "#18242a"]


def verify(df, trials, cfg):
    cases = {f"snapshot_t{t}" for t in cfg["times"]} | {
        f"sample_n{n}_s{s}" for n in cfg["sizes"] for s in cfg["seeds"]}
    expected = {(node, case) for node in cfg["nodes"] for case in cases}
    if (set(df[KEY].itertuples(index=False, name=None)) != expected or len(df) != 5*len(expected)
            or df.duplicated(KEY+["method"]).any() or set(df.method) != METHODS.keys()):
        raise ValueError("missing, duplicate or unexpected method results")
    paired_cases = set(cfg["paired_instances"])
    variants = {("highs","warm"), ("highs","cold"), ("cbc","warm"), ("cbc","cold")}
    expected_trials = {(node, case, solver, mode) for node, case in expected
                       for solver, mode in (variants if case in paired_cases else {("highs","warm")})}
    if (set(trials[KEY+["solver","start"]].itertuples(index=False, name=None)) != expected_trials
            or len(trials) != len(expected_trials) or not trials.paired.eq(trials.instance.isin(paired_cases)).all()):
        raise ValueError("incomplete solver comparison")
    if not (trials.groupby(KEY)[["jobs_sha256", "upper_bound", "lower_bound", "n_vars", "n_cons"]]
            .nunique().eq(1).all().all()):
        raise ValueError("paired solver models differ")
    if ((df.proven_bound > df.nodes).any() or (trials.proven_bound > trials.upper_bound).any()
            or (trials.proven_bound > trials.solver_nodes).any()
            or (trials.proven_bound < trials.lower_bound).any()
            or not df[["gpu_util", "mem_util", "cpu_util"]].stack().between(0,1).all()
            or not (trials.loc[trials.status == "Optimal", "solver_nodes"]
                    == trials.loc[trials.status == "Optimal", "proven_bound"]).all()):
        raise ValueError("invalid bound, objective or utilisation")
    warm = trials[(trials.solver == "highs") & (trials.start == "warm")].set_index(KEY)
    main = df[df.method == "ilp"].set_index(KEY).reindex(warm.index)
    if (not main.jobs_sha256.eq(warm.jobs_sha256).all() or not main.status.eq(warm.status).all()
            or not main.nodes.eq(warm.solver_nodes.fillna(warm.upper_bound)).all()
            or not main.source.eq(np.where(warm.solver_nodes.isna(), "greedy_fallback", "solver")).all()):
        raise ValueError("main results disagree with solver trials")
    known_ub = pd.concat([df.groupby(KEY).nodes.min(), trials.groupby(KEY).solver_nodes.min()], axis=1).min(axis=1)
    if (trials.groupby(KEY).proven_bound.max() > known_ub).any():
        raise ValueError("a solver proof contradicts a verified feasible placement")


def panels(names, height=2.8):
    cols = min(2, len(names))
    rows = (len(names)+cols-1)//cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, height*rows+.8), squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    return fig, axes.flatten()


def finish_fig(fig, axes, title, path):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=14)
    if handles:
        fig.legend(handles, labels, loc="lower center", frameon=False, ncol=len(handles))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout(rect=[0, .06, 1, .96])
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figures(wide, pairs, cfg, out):
    names = cfg["nodes"]
    samples = wide[wide.kind == "sample"]
    if not samples.empty:
        fig, axes = panels(names)
        for ax, node in zip(axes, names):
            sub = samples[samples.node_type == node]
            for (name, color) in zip(["FF", "BF", "FFD", "BFD"], COLORS):
                delta = (sub[name] - sub.ILP).groupby(sub.requested).mean()
                ax.plot(delta.index, delta, color=color, marker=".", label=name)
            ax.set(xlabel="Requested batch size", ylabel="Mean additional nodes", title=node)
            if (sub[["FF", "BF", "FFD", "BFD"]].eq(sub.ILP, axis=0)).all().all():
                ax.set_ylim(-0.1, 1)
                ax.set_yticks([0, .5, 1])
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(sub.requested.unique()), sorted(sub.requested.unique()))
        finish_fig(fig, axes, "Greedy node count above the warm HiGHS placement", out/"fig_scaling.png")
    snaps = wide[wide.kind == "snapshot"]
    if not snaps.empty:
        fig, axes = panels(names)
        for ax, node in zip(axes, names):
            sub = snaps[snaps.node_type == node].sort_values("instance", key=lambda s: s.str[10:].astype(int))
            x = np.arange(1, len(sub)+1)
            for name, color, style in [("FF", COLORS[0], "o--"), ("ILP", COLORS[4], ".-")]:
                ax.plot(x, sub[name], style, color=color, label=name)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set(xticks=x, xlabel="Busy snapshot in chronological order", ylabel="Nodes used", title=node)
        finish_fig(fig, axes, "Placements at the selected trace timestamps", out/"fig_snapshots.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    for ax, (solver, grp) in zip(axes, pairs.groupby("solver", sort=True)):
        for both, sub in grp.groupby("both_optimal"):
            ax.scatter(sub.cold_s, sub.warm_s, s=35, alpha=.75, marker="o" if both else "x",
                       color=COLORS[0] if both else COLORS[1])
        positive = grp[["cold_s","warm_s"]].to_numpy()
        positive = positive[positive > 0]
        if positive.size:
            lo, hi = positive.min()*.8, positive.max()*1.25
            ax.plot([lo, hi], [lo, hi], color="gray", lw=1)
            ax.set(xscale="log", yscale="log", xlim=(lo,hi), ylim=(lo,hi))
        ax.set(title=solver.upper() if solver == "cbc" else "HiGHS", xlabel="Cold start (s)",
               ylabel="Greedy start (s)")
    fig.suptitle("Paired ILP wall times · points below the line favor a greedy start")
    fig.text(.5, .025, "Circle = both proved optimal     × = at least one time limit", ha="center")
    fig.tight_layout(rect=[0,.07,1,.95])
    fig.savefig(out/"fig_solver_times.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def paired_timings(trials):
    paired = trials[trials.paired]
    pairs = paired.pivot(index=KEY+["solver"], columns="start",
                         values=["time_s","status","solver_nodes","proven_bound"])
    pairs.columns = [f"{mode}_{'s' if metric == 'time_s' else metric}" for metric, mode in pairs.columns]
    pairs = pairs.reset_index()
    pairs[["cold_s","warm_s"]] = pairs[["cold_s","warm_s"]].astype(float)
    pairs["both_optimal"] = (pairs.cold_status == "Optimal") & (pairs.warm_status == "Optimal")
    pairs["cold_minus_warm_s"] = pairs.cold_s - pairs.warm_s
    return pairs


def analyze(out):
    cfg = json.loads((out / "run_config.json").read_text())
    placements = pd.read_csv(out / "results.csv")
    trials = pd.read_csv(out / "solver_trials.csv")
    verify(placements, trials, cfg)

    nodes = placements.pivot(index=KEY, columns="method", values="nodes").rename(columns=METHODS)
    ilp = placements[placements.method == "ilp"].set_index(KEY)
    cases = nodes.join(ilp[["kind", "n_jobs", "dropped"]]).reset_index()
    cases["requested"] = cases.n_jobs + cases.dropped

    pairs = paired_timings(trials)
    pairs.to_csv(out / "paired_starts.csv", index=False)
    figures(cases, pairs, cfg, out)

    methods = list(METHODS.values())
    sections = [
        "# GPU placement results",
        f"{len(cases)} cases across {len(cfg['nodes'])} hardware configurations. "
        "The tables show mean machine counts. FF and BF stand for First-Fit and Best-Fit. "
        "FFD and BFD run the same rules with larger jobs first. ILP uses the warm HiGHS placement, "
        "or the best greedy placement if the solver returned none.",
    ]
    for kind, title, group, image in [
        ("sample", "Sampled batches", ["node_type", "requested"], "fig_scaling.png"),
        ("snapshot", "Trace snapshots", ["node_type"], "fig_snapshots.png"),
    ]:
        subset = cases[cases.kind == kind]
        if not subset.empty:
            means = subset.groupby(group)[methods].mean().reset_index()
            sections.extend([f"## {title}", means.to_markdown(index=False, floatfmt=".2f"),
                             f"![{title}]({image})"])

    sections.extend([
        "## Solver timing",
        "Each point compares a cold start with a greedy start on the same workload. "
        "A feasible placement at the time limit can still be above the minimum.",
        "![Paired solver wall times](fig_solver_times.png)",
        "[Placements](results.csv) · [Solver trials and bounds](solver_trials.csv) · "
        "[Paired timings](paired_starts.csv) · [Run settings](run_config.json)",
    ])
    (out / "summary.md").write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT, help="directory created by run_experiments.py")
    analyze(parser.parse_args().output)
