"""Validate recorded dispatches in seconds and render the chronological sweeps."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from placement.data import load_pods, modal_configurations
from studies.phase2 import OUT
from studies.phase2_report import (
    BLUE,
    GRAY,
    MODELS,
    ROSE,
    VIOLET,
    distribution,
    flag_frontiers,
    plt,
    save,
    trace_compare,
)
from studies.phase2_trace import COUNTS, HOURS, IDLE_SECONDS, block_data, settings


def replay(t, policy, k, m, idle):
    """Compute the next deadline and idle gap directly from timestamps."""
    if policy != "k" and m == 0:
        return np.zeros(len(t))
    gaps = np.flatnonzero(np.diff(t) > idle)
    w = np.empty(len(t))
    i = 0
    while i < len(t):
        count = t[i + k - 1] if k and i + k <= len(t) else np.inf
        deadline = t[i] + 3600 * m if policy != "k" else np.inf
        future = gaps[gaps >= i]
        silence = t[future[0]] + idle if policy == "k" and len(future) else np.inf
        end = min(count, deadline, silence, t[-1])
        j = i + k if end == count else np.searchsorted(t, end, side="right")
        w[i:j] = (end - t[i:j]) / 3600
        i = j
    return w


def summary(out):
    raw = pd.read_csv(out / "trace_sweeps.csv.gz", converters={"m": float})
    pods = load_pods().sort_values("creation_time", kind="stable")
    idle = IDLE_SECONDS
    starts = list(range(0, len(pods), 400))
    samples = {}
    rows = []
    for node in modal_configurations(MODELS):
        blocks = {s: block_data(pods, node, s)[1] for s in starts}
        g = raw[raw.model == node.name]
        ref = g[(g.policy == "k") & (g.k == 400)].sort_values("start")
        for name in ["first_fit", "best_fit"]:
            rows.append(
                {
                    "model": node.name,
                    "policy": name,
                    "k": 0,
                    "m": 0,
                    "nodes": ref[name].mean(),
                    "offline": ref.offline.mean(),
                    "mean_wait": 0,
                    "p95_wait": 0,
                    "max_wait": 0,
                    "over_60min": 0,
                }
            )
        for policy, k, m in settings():
            part = g[(g.policy == policy) & (g.k == k) & (g.m == m)].sort_values(
                "start"
            )
            if (
                part.start.tolist() != starts
                or (part.nodes.to_numpy() < ref.offline.to_numpy()).any()
            ):
                raise ValueError("Incomplete or inconsistent chronological sweep")
            waits = []
            for r in part.itertuples():
                w = replay(blocks[r.start], policy, k, m, idle)
                if (
                    len(w) != r.jobs
                    or abs(w.mean() - r.mean_hours) > 1e-8
                    or abs(w.max() - r.max_hours) > 1e-8
                    or (w > 1).sum() != r.over_60min
                    or (w == 0).all()
                    and r.nodes != r.best_fit
                ):
                    raise ValueError(f"Invalid chronological replay {r}")
                waits.append(w)
            pooled = np.concatenate(waits)
            rows.append(
                {
                    "model": node.name,
                    "policy": policy,
                    "k": k,
                    "m": m,
                    "nodes": part.nodes.mean(),
                    "offline": ref.offline.mean(),
                    "mean_wait": pooled.mean(),
                    "p95_wait": np.quantile(pooled, 0.95),
                    "max_wait": pooled.max(),
                    "over_60min": int((pooled > 1).sum()),
                }
            )
            if node.name == "V100M16":
                key = {"k": f"k{k}", "m": f"m{m}"}.get(policy, (k, m))
                samples[key] = pooled
    table = flag_frontiers(pd.DataFrame(rows))
    table.to_csv(out / "trace_summary.csv", index=False)
    return table, samples, len(starts)


def arrival_gap(out):
    """One consecutive OpenB example, measured from a real Count batch start."""
    pods = load_pods().sort_values("creation_time", kind="stable")
    node = next(n for n in modal_configurations(MODELS) if n.name == "V100M16")
    _, times = block_data(pods, node, 1200)
    t = times[11:16] - times[11]
    fig, ax = plt.subplots(figsize=(9.4, 3.6))
    fig.subplots_adjust(left=0.21, right=0.955, top=0.86, bottom=0.21)
    ax.set(xlim=(-1, 72), ylim=(-0.48, 1.62), xticks=range(0, 71, 10))
    ax.set_yticks([])
    ax.set_xlabel("Minutes since the first job arrived")
    ax.grid(axis="x")
    for y, idle, title, color in [
        (1, np.inf, "Pure Count", BLUE),
        (0, IDLE_SECONDS, "Idle cutoff", VIOLET),
    ]:
        w = replay(t, "k", 5, 0, idle)
        end = 60 * w[0]
        included = t / 60 <= end
        ax.text(
            -5,
            y + 0.07,
            title,
            color=color,
            ha="right",
            va="center",
            weight="bold",
            fontsize=13,
        )
        ax.text(
            -5,
            y - 0.16,
            f"{included.sum()} jobs placed",
            color=GRAY,
            ha="right",
            va="center",
            fontsize=11.5,
        )
        ax.hlines(y, 0, 70, color="#d0d9e5", lw=1.4)
        ax.hlines(y, 0, end, color=color, lw=3)
        ax.scatter(
            t / 60,
            np.full(len(t), y),
            s=95,
            color=np.where(included, color, "#cbd5e1"),
            edgecolor="white",
            lw=1.3,
            zorder=5,
        )
        ax.text(
            end,
            y + 0.24,
            f"Close at {end:.1f} min",
            ha="right",
            color=color,
            weight="medium",
        )
        if np.isfinite(idle):
            ax.vlines(end, y - 0.16, y + 0.16, color=ROSE, lw=2.1)
            ax.text(
                (t[2] / 60 + end) / 2,
                y - 0.27,
                "30 min of silence",
                ha="center",
                color=ROSE,
                fontsize=11,
            )
        else:
            ax.text(
                (t[2] + t[3]) / 120,
                y - 0.27,
                f"{(t[3] - t[2]) / 60:.1f} min between jobs",
                ha="center",
                color=GRAY,
                fontsize=11,
            )
    save(fig, out, "trace_arrivals")


def render(out):
    arrival_gap(out)
    table, waits, _ = summary(out)
    for p, grid in [("k", COUNTS), ("m", HOURS)]:
        trace_compare(table, out, p)
        distribution(waits, grid, p, out, trace=True)
    pairs = list(
        zip(
            COUNTS,
            [m / 60 for m in [0, 1, 2, 3, 5, 10, 15, 20, 30, 45, 60]],
            strict=True,
        )
    )
    distribution(waits, pairs, "hybrid", out, trace=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    render(parser.parse_args().output)
