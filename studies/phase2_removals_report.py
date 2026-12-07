"""Draw policy-specific Pareto frontiers for the continuous OpenB replay."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

from studies.phase2_report import GRAY, MODELS, OUT, STYLES, save

REFERENCES = {
    "first_fit": ("First-Fit", "#77869b", (6, 3)),
    "best_fit": ("Best-Fit", "#28384e", (2, 2)),
    "offline": ("Offline", "#52667a", (7, 3, 1.5, 3)),
}


def frontier(points, metric):
    """Keep only strict improvements, resolving tied waits by minimum cost."""
    ordered = points.sort_values(["mean_hours", metric]).drop_duplicates("mean_hours")
    previous = ordered[metric].astype(float).cummin().shift(fill_value=np.inf)
    return ordered[ordered[metric] < previous]


def offline_strip(fig, ax, level):
    """Give the distant offline node-hour reference its own labeled y-axis tick."""
    box = ax.get_position()
    ax.set_position([box.x0, box.y0 + 0.105, box.width, box.height - 0.105])
    strip = fig.add_axes([box.x0, box.y0, box.width, 0.05], sharex=ax)
    strip.set_ylim(level - 1, level + 1)
    strip.set_yticks([level], [f"{level:,.0f}"])
    ax.tick_params(labelbottom=False)
    for x in (0, 1):
        for y in (-0.05, -0.075):
            ax.plot(
                [x - 0.012, x + 0.012],
                [y - 0.012, y + 0.012],
                transform=ax.transAxes,
                color=GRAY,
                lw=1,
                clip_on=False,
            )
    return strip


def references(ax, offline_ax, levels):
    """Label coincident references together, using a single guide per level."""
    for level in levels.unique():
        keys = levels.index[levels == level]
        target = offline_ax if "offline" in keys else ax
        names = " / ".join(REFERENCES[key][0] for key in keys)
        _, color, dash = REFERENCES[keys[0]]
        target.axhline(level, color=color, ls=(0, dash), lw=1.1, zorder=1)
        left = "first_fit" in keys and level < levels.best_fit
        target.annotate(
            names,
            xy=(0.01 if left else 0.99, level),
            xycoords=("axes fraction", "data"),
            xytext=(0, 5),
            textcoords="offset points",
            ha="left" if left else "right",
            color="#465670",
            fontsize=10.5,
        )


def plot(results, metric, label, filename):
    hours = metric == "node_hours"
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.3 if hours else 4.5))
    fig.subplots_adjust(wspace=0.26, top=0.89, bottom=0.27 if hours else 0.30)
    for ax, model in zip(axes, MODELS):
        data = results[results.model == model]
        refs = data[data.policy.isin(REFERENCES)].set_index("policy")[metric]
        ax.set_title(model, loc="left", pad=15)
        offline_ax = offline_strip(fig, ax, refs.offline) if hours else ax
        references(ax, offline_ax, refs)
        curves = []
        for key, (name, color, marker) in STYLES.items():
            best = frontier(data[data.policy == key], metric)
            seconds = best.mean_hours * 3600
            x = seconds + 1 if hours else seconds
            (line,) = ax.plot(
                x,
                best[metric],
                color=color,
                marker=marker,
                markevery=[-1],
                ms=11 if len(best) == 1 and key == "k" else 7,
                mfc=color,
                mec="white",
                mew=0.9,
                lw=2.2,
                zorder=5 if len(best) == 1 else 4,
                ls={"k": "-", "m": "--", "hybrid": "-"}[key],
                label=name,
            )
            if not hours and len(best) > 1:
                ax.annotate(
                    f"{seconds.iloc[-1]:.1f} s",
                    (x.iloc[-1], best[metric].iloc[-1]),
                    xytext=(0, -18),
                    textcoords="offset points",
                    color=color,
                    ha="center",
                    fontsize=11,
                )
            curves.append(line)

        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if hours:
            ax.set_xscale("log")
            ticks = np.array([0, 5, 30, 120, 600, 3600, 10800])
            ax.set_xticks(ticks + 1, ["0", "5s", "30s", "2m", "10m", "1h", "3h"])
            ax.set_xlim(0.72, 13000)
            ax.minorticks_off()
            ax.yaxis.set_major_locator(
                MultipleLocator(100 if model == "V100M16" else 150)
            )
            ax.set_ylim((19730, 20060) if model == "V100M16" else (39815, 40480))
        else:
            step = 5 if model == "V100M16" else 50
            ax.set_xticks(np.arange(0, 6 * step + 1, step))
            ax.set_xlim(-0.22 * step, 6.15 * step)
            ax.yaxis.set_major_locator(MultipleLocator(1))
            ax.set_ylim(refs.offline - 0.25, refs.best_fit + 0.45)
        for curve in curves:
            if max(curve.get_xdata()) > ax.get_xlim()[1]:
                raise ValueError("Frontier exceeds displayed wait range")
            low, high = ax.get_ylim()
            if not all(low <= value <= high for value in curve.get_ydata()):
                raise ValueError("Frontier exceeds displayed node range")
    axes[0].set_ylabel(label)
    xlabel = (
        "Mean wait per job (log spacing for seconds + 1)"
        if hours
        else "Mean wait per job (seconds)"
    )
    fig.supxlabel(xlabel, y=0.125 if hours else 0.145, fontsize=12)
    fig.legend(
        handles=curves,
        loc="lower center",
        ncol=3,
        fontsize=12,
        columnspacing=2.4,
        handlelength=2.5,
    )
    save(fig, OUT, filename)


def all_settings(results):
    """Show the entire sweep, including dominated and long-wait settings."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2), sharex=True)
    fig.subplots_adjust(wspace=0.27, hspace=0.18, bottom=0.2)
    for column, model in enumerate(MODELS):
        data = results[results.model == model]
        axes[0, column].set_title(model, loc="left")
        for ax, metric in zip(axes[:, column], ("node_hours", "peak_nodes")):
            ax.grid(axis="y")
            for key, (name, color, marker) in STYLES.items():
                pts = data[data.policy == key].drop_duplicates(["mean_hours", metric])
                ax.scatter(
                    pts.mean_hours * 60 + 1,
                    pts[metric],
                    color=color,
                    marker=marker,
                    label=name,
                    alpha=0.65,
                    s=15,
                )
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.set_xscale("log")
            ticks = np.array([0, 1, 5, 15, 60, 240, 960])
            ax.set_xticks(ticks + 1, ticks)
            ax.minorticks_off()
    axes[0, 0].set_ylabel("Total node-hours")
    axes[1, 0].set_ylabel("Peak occupied nodes")
    fig.supxlabel(
        "Mean wait per job (log spacing for minutes + 1)", y=0.09, fontsize=12
    )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3)
    save(fig, OUT, "removal_sweep")


if __name__ == "__main__":
    runs = pd.read_csv(OUT / "removals.csv")
    plot(runs, "node_hours", "Total node-hours", "removal_hours")
    plot(runs, "peak_nodes", "Peak occupied nodes", "removal_peak")
    all_settings(runs)
