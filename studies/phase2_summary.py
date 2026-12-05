"""Check the online placement runs and rebuild the five published summary tables."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from studies.arrival_order import summarize
from studies.phase2_common import OUT, Workloads, load_minima

GROUP_ORDER = ["peak", "other", "n100", "n200", "n400"]


def _sort(df, cols=("node_type", "group")):
    df = df.copy()
    if "group" in cols:
        df["_g"] = df.group.map({g: i for i, g in enumerate(GROUP_ORDER)})
        cols = [c if c != "group" else "_g" for c in cols]
    return df.sort_values(list(cols)).drop(columns="_g", errors="ignore").reset_index(drop=True)


def _se(x):
    return x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")


def sign_test(wins, losses):
    """Two-sided exact sign test (ties dropped)."""
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def workloads(raw_e1):
    """Size, arrival span, durations and real overlap of every workload E1 used."""
    specs = raw_e1[["node_type", "instance", "kind", "group"]].drop_duplicates()
    inputs = Workloads(specs.node_type.unique())
    by_name = inputs.pods.set_index("name")
    rows = []
    for node, instance, kind, group in specs.itertuples(index=False):
        workload, _ = inputs.get(node, instance)
        jobs = by_name.loc[workload.jobs.name]
        c, d = jobs.creation_time.to_numpy(), jobs.deletion_time.to_numpy()
        dur_h = (d - c) / 3600
        # At equal timestamps a departure frees capacity before an arrival.
        events = np.r_[np.c_[c, np.ones_like(c)], np.c_[d, -np.ones_like(d)]]
        events = events[np.lexsort((events[:, 1], events[:, 0]))]
        t = int(instance[len("snapshot_t") :]) if kind == "snapshot" else c.max()
        rows.append(
            {
                "node_type": node,
                "kind": kind,
                "group": group,
                "jobs": len(c),
                "arrival_span_days": (c.max() - c.min()) / 86400,
                "arrival_span_mid90_days": (np.quantile(c, 0.95) - np.quantile(c, 0.05)) / 86400,
                "median_job_hours": np.median(dur_h),
                "share_jobs_under_2h": np.mean(dur_h < 2),
                "max_running_together": int(np.cumsum(events[:, 1]).max()),
                "median_age_at_snapshot_days": np.median(t - c) / 86400 if kind == "snapshot" else np.nan,
                "share_arrived_last_24h": np.mean(c >= t - 86400) if kind == "snapshot" else np.nan,
            }
        )
    df = pd.DataFrame(rows)
    out = (
        df.groupby(["node_type", "kind", "group"])
        .agg(
            workloads=("jobs", "size"),
            jobs_median=("jobs", "median"),
            jobs_min=("jobs", "min"),
            jobs_max=("jobs", "max"),
            **{
                c: (c, "median")
                for c in [
                    "arrival_span_days",
                    "arrival_span_mid90_days",
                    "median_job_hours",
                    "share_jobs_under_2h",
                    "median_age_at_snapshot_days",
                    "share_arrived_last_24h",
                ]
            },
            max_running_together_median=("max_running_together", "median"),
            max_running_together_max=("max_running_together", "max"),
        )
        .reset_index()
    )
    return _sort(out)


def e1_tables(raw):
    per = summarize(raw)
    key = ["node_type", "kind", "group", "rule"]
    cols = [
        "minimum",
        "random_mean_extra",
        "random_std",
        "random_p90_extra",
        "random_max_extra",
        "random_at_minimum",
        "largest_first_extra",
    ]
    groups = per.groupby(key)
    tab = groups[cols].mean()
    tab.insert(0, "workloads", groups.size())
    tab["random_mean_extra_se"] = groups.random_mean_extra.apply(_se)
    tab["random_mean_share_of_minimum"] = (
        (per.random_mean_extra / per.minimum).groupby([per[k] for k in key]).mean()
    )
    tab = tab.rename(columns={"minimum": "mean_minimum"}).reset_index()

    return _sort(tab, key), trace_table(per)


def trace_table(per):
    """Compare each snapshot's real order with its own random-order mean."""
    snaps = per[per.trace_extra.notna()].copy()
    snaps["trace_minus_random"] = snaps.trace_extra - snaps.random_mean_extra
    rows = []
    for (node, group, rule), s in snaps.groupby(["node_type", "group", "rule"]):
        better, worse = int((s.trace_minus_random < 0).sum()), int((s.trace_minus_random > 0).sum())
        rows.append(
            {
                "node_type": node,
                "group": group,
                "rule": rule,
                "snapshots": len(s),
                "trace_mean_extra": s.trace_extra.mean(),
                "random_mean_extra": s.random_mean_extra.mean(),
                "trace_minus_random": s.trace_minus_random.mean(),
                "trace_better": better,
                "trace_worse": worse,
                "sign_test_p": sign_test(better, worse),
            }
        )
    return _sort(pd.DataFrame(rows), ("node_type", "group", "rule"))


def e2_table(res, minima, waiting):
    cohort = ["node_type", "kind", "group", "order_kind"]
    key = [*cohort, "method", "k"]
    # Average permutations first so each workload has the same weight.
    per = (
        res.assign(at_min=res.extra == 0)
        .groupby([*key, "instance"])
        .agg(
            extra=("extra", "mean"),
            at_min=("at_min", "mean"),
            time_limits=("ilp_time_limits", "sum"),
            runs=("extra", "size"),
        )
    )
    tab = (
        per.groupby(key)
        .agg(
            workloads=("runs", "size"),
            runs=("runs", "sum"),
            mean_extra=("extra", "mean"),
            mean_extra_se=("extra", _se),
            at_minimum=("at_min", "mean"),
            ilp_time_limits=("time_limits", "sum"),
        )
        .reset_index()
    )
    tab = tab.join(res.groupby(cohort).minimum.mean().rename("mean_minimum"), on=cohort)
    baseline = tab[tab.method == "ff"].set_index(cohort).mean_extra
    base = tab.join(baseline.rename("baseline"), on=cohort).baseline
    tab["ff_gap_closed"] = 1 - tab.mean_extra / base.where(base > 0)
    tab["mean_wait_hours"] = tab.k.map(waiting.set_index("k").mean_wait_hours)
    tab["k"] = tab.k.astype(str)
    combined = pd.concat([tab, offline_endpoints(res, minima)], ignore_index=True)
    return _sort(combined, [*cohort, "method"])


def offline_endpoints(res, minima):
    """Waiting for all jobs recovers the offline benchmark for the same workloads."""
    cases = res[["node_type", "instance", "group"]].drop_duplicates()
    m = minima.reset_index().merge(cases, on=["node_type", "instance"], validate="one_to_one")
    m["ffd_extra"] = m.first_fit_decreasing - m.optimized
    end = []
    for (node, kind, group), s in m.groupby(["node_type", "kind", "group"]):
        for method, extra in (("ffd", s.ffd_extra), ("ilp", 0 * s.ffd_extra)):
            end.append(
                {
                    "node_type": node,
                    "kind": kind,
                    "group": group,
                    "order_kind": "any",
                    "method": method,
                    "k": "all (Phase 1)",
                    "workloads": len(s),
                    "mean_extra": extra.mean(),
                    "mean_extra_se": _se(extra),
                    "at_minimum": (extra == 0).mean(),
                    "mean_minimum": s.optimized.mean(),
                }
            )
    return pd.DataFrame(end)


def latency_table(t):
    return (
        t.groupby(["node_type", "kind", "method", "k"])
        .agg(
            workloads=("instance", "nunique"),
            jobs=("n_jobs", "median"),
            per_decision_ms=("per_decision_min_ms", "median"),
            per_decision_ms_max=("per_decision_min_ms", "max"),
            whole_sequence_ms=("total_min_ms", "median"),
            repeats=("repeats", "min"),
        )
        .reset_index()
    )


def checks(raw, res):
    """Match the two independent First-Fit implementations order by order."""
    key = ["node_type", "instance", "order_kind", "order_index"]
    immediate = raw[raw.rule == "first_fit"].set_index(key)
    buffered = res[res.k == 1].set_index(key)
    columns = ["nodes", "minimum"]
    matched = immediate[columns].reindex(buffered.index)
    if not matched.equals(buffered[columns]):
        raise ValueError("Missing or inconsistent First-Fit run for a buffer of one")
    if (res.nodes < res.minimum).any() or (raw.nodes < raw.minimum).any():
        raise ValueError("A placement used fewer machines than the proven minimum")
    if not (res.extra == res.nodes - res.minimum).all():
        raise ValueError("Incorrect extra machine count in the buffering results")
    return f"Verified {len(buffered):,} matching First-Fit runs and all lower bounds."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=OUT,
        help="Study directory containing arrival-order, buffering and timing",
    )
    parser.add_argument("--output", type=Path, help="Summary destination (defaults to INPUT/summary)")
    args = parser.parse_args()
    output = args.output or args.input / "summary"
    raw = pd.read_csv(args.input / "arrival-order" / "raw.csv.gz")
    res = pd.read_csv(args.input / "buffering" / "results.csv.gz")
    waiting = pd.read_csv(args.input / "buffering" / "waiting.csv")
    timings = pd.read_csv(args.input / "timing" / "timings.csv")
    print(checks(raw, res))

    arrivals, trace = e1_tables(raw)
    tables = {
        "workloads": workloads(raw),
        "e1_arrival_order": arrivals,
        "e1_trace_order": trace,
        "e2_buffering": e2_table(res, load_minima(), waiting),
        "latency": latency_table(timings),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = output / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.4g")
        print(f"{len(table):4} rows  {path}")


if __name__ == "__main__":
    main()
