"""Checks independent of the main clock loop and solver formulations."""

import unittest

import highspy as hs
import numpy as np
import pandas as pd

from placement.data import load_pods, modal_configurations
from placement.online import Cluster, batches, optimize
from studies.phase2 import IDLE, OUT
from studies.phase2_analysis import idle_summary, matched_summary
from studies.phase2_budget import choose
from studies.phase2_extensions import MODELS, sorted_batch
from studies.phase2_matched import match, timer_mean
from studies.phase2_report import smooth_waits
from studies.phase2_trace import COUNTS, IDLE_SECONDS, dispatch, median_gaps, settings
from studies.phase2_trace_report import replay


class ExtensionTests(unittest.TestCase):
    def test_smoothed_bins_preserve_absolute_counts(self):
        for w, upper in [
            (np.zeros(17), 0),
            (np.arange(12.0), 11),
            (np.arange(91.0), np.inf),
        ]:
            x, y = smooth_waits(w, upper)
            self.assertAlmostEqual(y.sum(), len(w))
            self.assertLessEqual(x.max(), upper)
            np.testing.assert_allclose(smooth_waits(np.tile(w, 2), upper)[1], 2 * y)

    def test_batch_tie_prefers_decreasing_best_fit(self):
        from placement.heuristics import best_fit_decreasing

        rng = np.random.default_rng(672)
        cap = np.array([4, 16, 16])
        tied = improved = 0
        for _ in range(100):
            group = rng.integers(1, [3, 10, 10], size=(8, 3))
            sorted_bf = best_fit_decreasing(group, cap)
            actual, _ = optimize(Cluster(cap, len(group)), group, 10)
            opened = max(actual.values()) + 1
            if opened == len(set(sorted_bf)):
                tied += 1
                np.testing.assert_array_equal(
                    [actual[i] for i in range(len(group))], sorted_bf
                )
            else:
                self.assertLess(opened, len(set(sorted_bf)))
                improved += 1
        self.assertGreater(tied, 0)
        self.assertGreater(improved, 0)

    def test_arrival_preference_changes_only_optimal_ties(self):
        from placement.heuristics import best_fit
        from studies.phase2 import tie_break

        self.assertEqual(tie_break("V100M16"), "best_fit_arrival")
        self.assertEqual(tie_break("P100"), "best_fit_decreasing")
        rng = np.random.default_rng(657)
        cap = np.array([4, 16, 16])
        changed = rejected = 0
        for _ in range(50):
            group = rng.integers(1, [3, 10, 10], size=(8, 3))
            arrival = best_fit(group, cap)
            original, _ = optimize(Cluster(cap, len(group)), group, 10)
            current, _ = optimize(
                Cluster(cap, len(group)), group, 10, prefer_arrival=True
            )
            minimum = len(set(original.values()))
            self.assertEqual(len(set(current.values())), minimum)
            if len(set(arrival)) == minimum:
                np.testing.assert_array_equal(
                    [current[i] for i in range(len(group))], arrival
                )
                changed += current != original
            else:
                self.assertEqual(current, original)
                rejected += 1
        self.assertGreater(changed, 0)
        self.assertGreater(rejected, 0)

    def test_trace_grid_and_deadline_limits(self):
        grid = pd.read_csv(OUT / "trace_sweeps.csv.gz", converters={"m": float})
        for _, block in grid.groupby(["model", "start"]):
            self.assertEqual(len(block), len(list(settings())))
            self.assertEqual(set(zip(block.policy, block.k, block.m)), set(settings()))
            self.assertTrue((block.nodes >= block.offline).all())
            self.assertFalse(block.loc[block.policy != "k", "idle"].any())
            single = block[block.policy == "m"].sort_values("m")
            hybrid = block[
                (block.policy == "hybrid") & (block.k == max(COUNTS))
            ].sort_values("m")
            for col in ["nodes", "mean_hours", "max_hours"]:
                np.testing.assert_allclose(single[col], hybrid[col])
            timed = block[block.policy != "k"]
            self.assertLessEqual(timed.m.max(), 1)
            self.assertTrue((timed.max_hours <= timed.m + 1e-8).all())
        self.assertEqual(grid.groupby(["model", "start"]).ngroups, 36)

    def test_replay_handles_ties_at_idle_cutoff(self):
        times = np.array([0.0, 0.0, 2.0, 5.0, 5.0, 7.0, 11.0])
        for policy, k, m in settings():
            events = dispatch(times, policy, k, m, 2.0)
            w = (
                np.repeat(
                    [b.release for b in events], [b.stop - b.start for b in events]
                )
                - times
            )
            np.testing.assert_allclose(w, 3600 * replay(times, policy, k, m, 2.0))

    def test_idle_sweep_matches_both_reference_clocks(self):
        raw = pd.read_csv(OUT / "idle.csv.gz")
        summary = idle_summary(raw, 100)
        self.assertEqual(len(summary), 20)
        for source, file in [
            ("Poisson", "summary.csv"),
            ("OpenB", "trace_summary.csv"),
        ]:
            data = summary[summary.source == source]
            ref = pd.read_csv(OUT / file).fillna(0)
            for r in data.itertuples():
                if np.isinf(r.idle_limit):
                    self.assertEqual(r.idle_releases, 0)
                elif source == "Poisson":
                    self.assertAlmostEqual(np.exp(-r.idle_limit), r.tail)
                else:
                    self.assertLessEqual(r.idle_limit, 1)
                if np.isclose(
                    r.idle_limit, np.inf if source == "Poisson" else IDLE_SECONDS / 3600
                ):
                    row = ref[
                        (ref.model == r.model)
                        & (ref.policy == r.policy)
                        & (ref.k == 80)
                        & (ref.m == 0)
                    ]
                    self.assertEqual(len(row), 1)
                    self.assertAlmostEqual(r.nodes, row.nodes.iloc[0])
                    self.assertAlmostEqual(r.mean_wait, row.mean_wait.iloc[0], places=5)
        with self.assertRaises(ValueError):
            idle_summary(raw.iloc[1:], 100)

    def test_timer_calibration_uses_pooled_jobs(self):
        streams = [np.array([0.0, 2.0, 4.0, 4.0, 15.0]), np.array([2.0, 3.0, 8.0])]
        for m in (0.0, 1.0, 2.0, 4.0, 10.0, 20.0):
            waits = []
            for t in streams:
                for e in batches(t, "m", m, np.inf):
                    waits.extend(e.release - t[e.start : e.stop])
            self.assertAlmostEqual(timer_mean(streams, m), np.mean(waits))
        target = timer_mean(streams, 1.25)
        self.assertAlmostEqual(
            timer_mean(streams, match(streams, target)), target, places=6
        )

    def test_matched_waits_and_intervals(self):
        raw = pd.read_csv(OUT / "matched.csv.gz")
        g = matched_summary(raw, 100)
        self.assertEqual(len(g), 22)
        self.assertTrue((abs(g.count_wait - g.timer_wait) < 0.01).all())
        self.assertTrue((g.count_wins + g.ties + g.timer_wins == g.streams).all())
        np.testing.assert_allclose(g.delta, g.timer_nodes - g.count_nodes, atol=1e-10)
        self.assertTrue(g[g.source == "OpenB"].low.isna().all())
        self.assertTrue((g[g.source == "OpenB"].m <= 1).all())
        sim = g[g.source != "OpenB"]
        self.assertTrue(((sim.low <= sim.delta) & (sim.delta <= sim.high)).all())
        with self.assertRaises(ValueError):
            matched_summary(raw.iloc[1:], 100)

    def test_sampling_changes_the_observed_clock(self):
        self.assertEqual(median_gaps(load_pods()), (187, 4009))

    def test_every_chronological_wait_against_raw_seconds(self):
        """Use the actual timestamps and release formula, independent of the simulator."""
        pods = load_pods().sort_values("creation_time", kind="stable")
        raw = pd.read_csv(OUT / "trace_sweeps.csv.gz").query(
            "(policy == 'k' and k == 80) or (m == 0.5 and k in [0, 80])"
        )
        self.assertEqual(len(raw), 2 * 3 * ((len(pods) + 399) // 400))
        for node in modal_configurations(MODELS):
            model = raw[raw.model == node.name]
            for start, block in model.groupby("start"):
                jobs = pods.iloc[start : start + 400]
                d = jobs[["num_gpu", "memory_mib", "cpu_milli"]].to_numpy()
                t = jobs.creation_time.to_numpy()[(d <= node.capacity).all(axis=1)]
                self.assertEqual(len(block), 3)
                for row in block.itertuples():
                    self.assertEqual(row.jobs, len(t))
                    i = 0
                    w = np.zeros(len(t))
                    silence = np.flatnonzero(np.diff(t) > IDLE_SECONDS)
                    while i < len(t):
                        c = t[i + 79] if i + 79 < len(t) else np.inf
                        deadline = t[i] + 1800
                        future = silence[silence >= i]
                        idle = t[future[0]] + IDLE_SECONDS if len(future) else np.inf
                        b = min(
                            t[-1],
                            {
                                "k": min(c, idle),
                                "m": deadline,
                                "hybrid": min(c, deadline),
                            }[row.policy],
                        )
                        j = np.searchsorted(t, b, side="right")
                        if row.policy != "m" and b == c:
                            j = i + 80
                        w[i:j] = (b - t[i:j]) / 3600
                        i = j
                    self.assertAlmostEqual(w.mean(), row.mean_hours)
                    self.assertAlmostEqual(w.max(), row.max_hours)
                    self.assertEqual((w > 1).sum(), row.over_60min)

    def test_tie_changes_the_next_batch(self):
        cl = Cluster([2, 10, 10], 4)
        cl.put(np.array([1, 4, 6]), cl.open())
        cl.put(np.array([1, 6, 6]), cl.open())
        current = np.array([[1, 4, 4]])
        future = np.array([1, 6, 4])
        original = cl.copy()
        original.first_fit(current[0])
        result, _ = optimize(cl, current, 10)
        self.assertEqual(result[0], 1)
        cl.put(current[0], result[0])
        self.assertEqual(original.used, cl.used)
        original.first_fit(future)
        cl.first_fit(future)
        self.assertEqual((original.used, cl.used), (3, 2))

    def test_sorted_policy_keeps_old_nodes(self):
        d = np.array([[1, 3, 2], [1, 5, 2], [1, 5, 2], [1, 3, 2]])
        events = list(batches(np.arange(4.0), "k", 2, IDLE))
        self.assertEqual(
            dict(sorted_batch(d, np.array([4, 16, 8]), events)), {"FFD": 1, "BFD": 1}
        )

    def test_budget_selector_matches_highs(self):
        rng = np.random.default_rng(657)
        for budget in [0, 1, 3, 10, 50]:
            for _ in range(10):
                n = 12
                y = rng.integers(10, 50, n).astype(float)
                w = rng.uniform(0, 20, n)
                w[0] = 0.0
                fixed = choose(y, w, budget, False)
                self.assertEqual(fixed @ y, y[w <= budget].min())
                mix = choose(y, w, budget, True)
                h = hs.Highs()
                h.setOptionValue("output_flag", False)
                h.setOptionValue("threads", 1)
                h.addCols(n, y, np.zeros(n), np.ones(n), 0, [], [], [])
                h.addRows(
                    2,
                    [1.0, 0.0],
                    [1.0, budget],
                    2 * n,
                    [0, n],
                    np.tile(np.arange(n), 2),
                    np.r_[np.ones(n), w],
                )
                h.run()
                self.assertEqual(h.getModelStatus(), hs.HighsModelStatus.kOptimal)
                self.assertAlmostEqual(mix @ y, h.getObjectiveValue())
                self.assertLessEqual(np.count_nonzero(mix), 2)
