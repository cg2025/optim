"""Phase 2 summary tables, computed from the raw outputs of the three studies.

Reads results/phase-2/{arrival-order,buffering,timing} and the proven minima,
checks that the studies agree where they overlap, and writes to
results/phase-2/summary:

* workloads.csv         jobs per workload, arrival span, job durations, overlap
* e1_arrival_order.csv  online First-Fit / Best-Fit over arrival orders
* e1_trace_order.csv    real arrival order against random orders (snapshots)
* e2_buffering.csv      wait-then-place, with the offline end point from Phase 1
* latency.csv           time per decision (minimum of repeated samples)

    python -m studies.phase2_summary
"""
import math

import numpy as np
import pandas as pd

from studies.arrival_order import summarize
from studies.phase2_common import MINIMA, OUT, build, load_pods, node_configs

SUMMARY = OUT / "summary"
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
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def workloads(raw_e1):
    """Size, arrival span, durations and real overlap of every workload E1 used."""
    pods = load_pods()
    by_name = pods.set_index("name")
    specs = raw_e1[["node_type", "instance", "kind", "group"]].drop_duplicates()
    cfg = node_configs(specs.node_type.unique())
    rows = []
    for node, instance, kind, group in specs.itertuples(index=False):
        jobs = by_name.loc[build(pods, cfg[node], instance).jobs.name]
        c, d = jobs.creation_time.to_numpy(), jobs.deletion_time.to_numpy()
        dur_h = (d - c) / 3600
        events = np.r_[np.c_[c, np.ones_like(c)], np.c_[d, -np.ones_like(d)]]
        events = events[np.lexsort((events[:, 1], events[:, 0]))]
        t = int(instance[len("snapshot_t"):]) if kind == "snapshot" else c.max()
        rows.append(dict(node_type=node, kind=kind, group=group, jobs=len(c),
                         arrival_span_days=(c.max() - c.min()) / 86400,
                         arrival_span_mid90_days=(np.quantile(c, .95) - np.quantile(c, .05)) / 86400,
                         median_job_hours=np.median(dur_h), share_jobs_under_2h=np.mean(dur_h < 2),
                         max_running_together=int(np.cumsum(events[:, 1]).max()),
                         median_age_at_snapshot_days=np.median(t - c) / 86400 if kind == "snapshot" else np.nan,
                         share_arrived_last_24h=np.mean(c >= t - 86400) if kind == "snapshot" else np.nan))
    df = pd.DataFrame(rows)
    out = df.groupby(["node_type", "kind", "group"]).agg(
        workloads=("jobs", "size"), jobs_median=("jobs", "median"), jobs_min=("jobs", "min"),
        jobs_max=("jobs", "max"),
        **{c: (c, "median") for c in ["arrival_span_days", "arrival_span_mid90_days", "median_job_hours",
                                      "share_jobs_under_2h", "median_age_at_snapshot_days",
                                      "share_arrived_last_24h"]},
        max_running_together_median=("max_running_together", "median"),
        max_running_together_max=("max_running_together", "max")).reset_index()
    return _sort(out)


def e1_tables(raw):
    per = summarize(raw)
    key = ["node_type", "kind", "group", "rule"]
    cols = ["minimum", "random_mean_extra", "random_std", "random_p90_extra", "random_max_extra",
            "random_at_minimum", "largest_first_extra"]
    tab = per.groupby(key)[cols].mean()
    tab.insert(0, "workloads", per.groupby(key).size())
    tab["random_mean_extra_se"] = per.groupby(key).random_mean_extra.apply(_se)
    tab["random_mean_share_of_minimum"] = (per.random_mean_extra / per.minimum).groupby(
        [per[k] for k in key]).mean()
    tab = tab.rename(columns={"minimum": "mean_minimum"}).reset_index()

    snaps = per[per.trace_extra.notna()].copy()
    snaps["trace_minus_random"] = snaps.trace_extra - snaps.random_mean_extra
    rows = []
    for (node, group, rule), s in snaps.groupby(["node_type", "group", "rule"]):
        better, worse = int((s.trace_minus_random < 0).sum()), int((s.trace_minus_random > 0).sum())
        rows.append(dict(node_type=node, group=group, rule=rule, snapshots=len(s),
                         trace_mean_extra=s.trace_extra.mean(), random_mean_extra=s.random_mean_extra.mean(),
                         trace_minus_random=s.trace_minus_random.mean(),
                         trace_better=better, trace_worse=worse, sign_test_p=sign_test(better, worse)))
    return _sort(tab, ("node_type", "kind", "group", "rule")), _sort(pd.DataFrame(rows), ("node_type", "group", "rule"))


def e2_table(res, minima, waiting):
    key = ["node_type", "kind", "group", "order_kind", "method", "k"]
    per = res.groupby(key + ["instance"]).agg(extra=("extra", "mean"), at_min=("extra", lambda s: (s == 0).mean()),
                                              time_limits=("ilp_time_limits", "sum"), runs=("extra", "size"))
    g = per.groupby(key)
    tab = pd.DataFrame({"workloads": g.size(), "runs": g.runs.sum(), "mean_extra": g.extra.mean(),
                        "mean_extra_se": g.extra.apply(_se), "at_minimum": g.at_min.mean(),
                        "ilp_time_limits": g.time_limits.sum()}).reset_index()
    tab["mean_minimum"] = tab.merge(res.groupby(key[:4]).minimum.mean().rename("m").reset_index(), on=key[:4]).m
    ff = tab[tab.method == "ff"].set_index(key[:4]).mean_extra
    base = tab.set_index(key[:4]).index.map(ff)
    tab["ff_gap_closed"] = np.where(base > 0, 1 - tab.mean_extra / base, np.nan)
    tab["mean_wait_hours"] = tab.k.map(waiting.set_index("k").mean_wait_hours)
    tab["k"] = tab.k.astype(str)

    # Waiting for every job is the offline problem: Phase 1's FFD and proven minimum.
    m = minima.reset_index()
    m = m[m.node_type.isin(res.node_type.unique()) & m.instance.isin(res.instance.unique())]
    m = m.merge(res[["node_type", "instance", "group"]].drop_duplicates(), on=["node_type", "instance"])
    m["ffd_extra"] = m.first_fit_decreasing - m.optimized
    end = []
    for (node, kind, group), s in m.groupby(["node_type", "kind", "group"]):
        for method, extra in (("ffd", s.ffd_extra), ("ilp", 0 * s.ffd_extra)):
            end.append(dict(node_type=node, kind=kind, group=group, order_kind="any", method=method,
                            k="all (Phase 1)", workloads=len(s), mean_extra=extra.mean(),
                            mean_extra_se=_se(extra), at_minimum=(extra == 0).mean(), mean_minimum=s.optimized.mean()))
    tab = pd.concat([tab, pd.DataFrame(end)], ignore_index=True)
    return _sort(tab, ("node_type", "kind", "group", "order_kind", "method"))


def latency_table(t):
    return (t.groupby(["node_type", "kind", "method", "k"])
            .agg(workloads=("instance", "nunique"), jobs=("n_jobs", "median"),
                 per_decision_ms=("per_decision_min_ms", "median"),
                 per_decision_ms_max=("per_decision_min_ms", "max"),
                 whole_sequence_ms=("total_min_ms", "median"), repeats=("repeats", "min"))
            .reset_index())


def checks(raw_e1, res):
    ff = raw_e1[raw_e1.rule == "first_fit"]
    m = res[res.k == 1].merge(ff, on=["node_type", "instance", "order_kind", "order_index"], suffixes=("", "_e1"))
    assert len(m) == (res.k == 1).sum(), "an E2 k=1 run has no E1 counterpart"
    assert (m.nodes == m.nodes_e1).all() and (m.minimum == m.minimum_e1).all(), "E2 k=1 differs from E1 First-Fit"
    assert (res.extra >= 0).all() and (raw_e1.nodes >= raw_e1.minimum).all(), "a run beat the proven minimum"
    return f"E2 k=1 equals E1 First-Fit in all {len(m)} runs; no run is below the proven minimum."


def main():
    SUMMARY.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(OUT / "arrival-order" / "raw.csv.gz")
    res = pd.read_csv(OUT / "buffering" / "results.csv.gz")
    waiting = pd.read_csv(OUT / "buffering" / "waiting.csv")
    minima = pd.read_csv(MINIMA).set_index(["node_type", "instance"])
    print(checks(raw, res))

    tables = {"workloads": workloads(raw), "e2_buffering": e2_table(res, minima, waiting),
              "latency": latency_table(pd.read_csv(OUT / "timing" / "timings.csv"))}
    tables["e1_arrival_order"], tables["e1_trace_order"] = e1_tables(raw)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    for name, df in tables.items():
        df.to_csv(SUMMARY / f"{name}.csv", index=False, float_format="%.4g")
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
