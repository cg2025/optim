"""Check the arrival clock and compare both ILP encodings to exhaustive search."""

import json
import unittest

import numpy as np
import pandas as pd

from placement.data import modal_configurations, sampled_instances
from placement.heuristics import best_fit, check
from placement.online import (
    Cluster,
    batches,
    optimize,
    packed_prefix,
    pattern_ilp,
    residual_ilp,
    simulate,
)
from studies.phase2 import IDLE, NODES, OUT, K, M, clock, inputs


def exhaustive(free, cap, jobs):
    if not len(jobs):
        return 0
    job = jobs[0]
    choices = [1 + exhaustive([*free, cap - job], cap, jobs[1:])]
    for i, left in enumerate(free):
        if (left >= job).all():
            choices.append(
                exhaustive([*free[:i], left - job, *free[i + 1 :]], cap, jobs[1:])
            )
    return min(choices)


class OnlineTests(unittest.TestCase):
    def test_count_and_tail(self):
        ts = np.array([1.0, 2.0, 4.0, 8.0, 12.0])
        events = list(batches(ts, "k", 3, IDLE))
        self.assertEqual(
            [(b.start, b.stop, b.release, b.reason) for b in events],
            [(0, 3, 4.0, "count"), (3, 5, 12.0, "end")],
        )

    def test_count_resets_idle_and_flushes_before_next_arrival(self):
        ts = np.array([0.0, 2.0, 4.0, 9.0, 10.0, 11.0, 12.0, 15.0])
        events = list(batches(ts, "k", 4, 2))
        self.assertEqual(
            [(b.start, b.stop, b.release, b.reason) for b in events],
            [(0, 3, 6.0, "idle"), (3, 7, 12.0, "count"), (7, 8, 15.0, "end")],
        )
        self.assertEqual(next(batches(ts, "hybrid", (4, 100), 2)).release, 9.0)
        self.assertEqual(next(batches(ts, "hybrid", (4, 3), 2)).release, 3.0)

    def test_timer_includes_boundary_and_ignores_idle(self):
        ts = np.array([0.0, 1.0, 3.0, 4.0, 9.0, 10.0])
        events = list(batches(ts, "m", 3, 2))
        self.assertEqual(
            [(b.stop, b.release, b.reason) for b in events],
            [(3, 3.0, "timer"), (4, 7.0, "timer"), (6, 10.0, "end")],
        )
        d = np.ones((6, 3), int)
        y, w, _ = simulate(d, np.array([4, 4, 4]), ts, "m", 3, 2)
        np.testing.assert_array_equal(w, [3, 2, 0, 3, 1, 0])
        self.assertEqual(y, 2)

    def test_only_count_releases_on_silence(self):
        t = np.array([0.0, 1.0, 2.0, 100.0, 101.0])
        for policy, value in [("m", 10), ("hybrid", (4, 10))]:
            expected = list(batches(t, policy, value, np.inf))
            self.assertEqual(
                [(b.release, b.reason) for b in expected],
                [(10.0, "timer"), (101.0, "end")],
            )
            for idle in (0.25, 1, 6.91, 12):
                self.assertEqual(list(batches(t, policy, value, idle)), expected)
        self.assertEqual(next(batches(t, "k", 4, 2)).release, 4.0)

    def test_zero_deadline_separates_simultaneous_arrivals(self):
        times = np.array([0.0, 0.0, 0.0, 1.0])
        for rule, value in [("m", 0), ("hybrid", (3, 0))]:
            events = list(batches(times, rule, value, IDLE))
            self.assertEqual([b.stop for b in events], [1, 2, 3, 4])
            self.assertEqual([b.release for b in events], times.tolist())

    def test_time_scaling_and_immediate_policies(self):
        d = np.array([[1, 2, 3], [2, 3, 1], [1, 2, 2], [1, 2, 3], [1, 1, 1]])
        cap = np.array([4, 5, 6])
        ts = clock(7, len(d))
        for policy, v in [("m", 0), ("k", 1)]:
            y, w, _ = simulate(d, cap, ts, policy, v, IDLE)
            self.assertEqual(y, check(best_fit(d, cap), d, cap))
            self.assertFalse(w.any())
        y, w, _ = simulate(d, cap, ts, "m", 1, IDLE)
        y2, w2, _ = simulate(d, cap, ts * 60, "m", 60, 60 * IDLE)
        self.assertEqual(y, y2)
        np.testing.assert_allclose(w2, w * 60)

    def test_small_optima(self):
        rng = np.random.default_rng(11)
        for _ in range(50):
            cap = np.array([4, 9, 9])
            cl = Cluster(cap, 10)
            for j in range(2):
                cl.put(rng.integers(1, [4, 8, 8]), cl.open())
            jobs = rng.integers(1, [3, 7, 7], size=(5, 3))
            jobs[1] = jobs[0]
            optimum = exhaustive(list(cl.free[:2]), cap, jobs)
            start = {j: j + 2 for j in range(5)}
            for targets, opened in [
                pattern_ilp(cl, jobs, 5),
                residual_ilp(cl, jobs, 5, start, 5),
                (optimize(cl, jobs, 5)[0], optimum),
            ]:
                self.assertEqual(opened, optimum)
                test = cl.copy()
                for _ in range(opened):
                    test.open()
                for j, job in enumerate(jobs):
                    self.assertLess(targets[j], test.used)
                    test.put(job, targets[j])
                self.assertTrue((test.free[: test.used] >= 0).all())

    def test_one_batch_recovers_offline_minimum(self):
        pods, table = inputs()
        for node in modal_configurations(["V100M16", "P100", "G2"]):
            inst = sampled_instances(pods, node, [100], [4])[0]
            d = inst.demand
            offline = table.loc[node.name, inst.name].optimized
            y, w, _ = simulate(d, node.capacity, clock(4, len(d)), "k", 100, np.inf)
            self.assertEqual(y, offline)
            self.assertEqual(w[-1], 0)

    def test_poisson_wait_predictions(self):
        # With no early or partial releases, a count batch averages (k-1)/2.
        ts = clock(831, 50000)
        k = 10
        blocks = ts.reshape(-1, k)
        self.assertAlmostEqual((blocks[:, -1:] - blocks).mean(), (k - 1) / 2, delta=0.1)
        # A newly opened window contains its first job plus Poisson(m) others.
        sizes = [
            b.stop - b.start for b in batches(ts, "m", 9, np.inf) if b.reason != "end"
        ]
        self.assertAlmostEqual(np.mean(sizes), 10, delta=0.15)

    def test_compressed_loads_remain_on_distinct_hosts(self):
        cap = np.array([4, 12, 12])
        cluster = Cluster(cap, 10)
        for load in ([3, 3, 3], [2, 7, 6]):
            cluster.put(load, cluster.open())
        group = np.array([[1, 3, 3], [1, 2, 4], [2, 4, 4], [1, 4, 2]])
        start = {i: cluster.used + i for i in range(len(group))}
        targets, opened = packed_prefix(cluster, group, start, 5)
        self.assertEqual(opened, exhaustive(list(cluster.free[:2]), cap, group))
        trial = cluster.copy()
        for _ in range(opened):
            trial.open()
        for i, demand in enumerate(group):
            trial.put(demand, targets[i])
        self.assertTrue((trial.free[: trial.used] >= 0).all())
        cluster.free[:2] = [3, 11, 11]
        self.assertIsNone(packed_prefix(cluster, group, start, 5))

    def test_saturation(self):
        ts = np.array([1.0, 2.0, 3.0, 14.0, 16.0, 20.0])
        for policy in ("k", "m"):
            self.assertEqual(
                list(batches(ts, policy, 20, IDLE)),
                list(batches(ts, policy, 1000, IDLE)),
            )
        self.assertEqual(len(list(batches(ts, "m", 20, IDLE))), 1)
        self.assertEqual(len(list(batches(ts, "k", 20, IDLE))), 2)

    def test_pure_count_runs(self):
        cfg = json.loads((OUT / "config.json").read_text())
        self.assertIsNone(cfg["idle"])
        self.assertEqual(cfg["idle_policies"], [])
        d = pd.read_csv(OUT / "runs.csv.gz").query("policy=='k'")
        self.assertFalse(d.idle.any())
        self.assertTrue((d["count"] == d.jobs // d.value).all())
        self.assertTrue((d.end == (d.jobs % d.value != 0)).all())
        full = d[d.value == max(K)]
        self.assertTrue((full.nodes == full.offline).all())
        h = pd.read_csv(OUT / "hybrid.csv.gz").query("m==480")
        paired = d.merge(
            h,
            left_on=["model", "seed", "value"],
            right_on=["model", "seed", "k"],
            validate="one_to_one",
        )
        self.assertEqual(len(paired), len(d))
        self.assertFalse(paired.timer_y.any())
        np.testing.assert_array_equal(paired.nodes_x, paired.nodes_y)
        np.testing.assert_allclose(paired.mean_wait_x, paired.mean_wait_y)
        for r in d.itertuples():
            t = clock(r.seed, r.jobs)
            k = int(r.value)
            expected = t[np.minimum((np.arange(len(t)) // k + 1) * k, len(t)) - 1] - t
            self.assertAlmostEqual(expected.mean(), r.mean_wait)
            self.assertAlmostEqual(np.quantile(expected, 0.95), r.p95_wait)

    def test_sweep_endpoints_on_all_streams(self):
        def releases(times, policy, value):
            return [
                (b.start, b.stop, b.release)
                for b in batches(times, policy, value, np.inf)
            ]

        _, table = inputs()
        for model in NODES:
            for r in table.loc[model].query("requested==400").itertuples():
                ts = clock(int(r.seed), r.placed)
                for policy, limit in (("k", K[-1]), ("m", M[-1])):
                    self.assertEqual(
                        releases(ts, policy, limit), releases(ts, policy, 2 * limit)
                    )

    def test_hybrid_restarts_after_each_trigger(self):
        times = np.array([0.0, 1.0, 2.0, 5.0, 7.0, 11.0, 18.0, 19.0])
        events = list(batches(times, "hybrid", (3, 5), 4))
        self.assertEqual(
            [(x.start, x.stop, x.release, x.reason) for x in events],
            [
                (0, 3, 2.0, "count"),
                (3, 5, 10.0, "timer"),
                (5, 6, 16.0, "timer"),
                (6, 8, 19.0, "end"),
            ],
        )

    def test_hybrid_matches_uncached_simulation(self):
        d = np.tile([[1, 3, 1], [1, 1, 3], [1, 3, 3], [1, 2, 2]], (6, 1))
        cap = np.array([4, 7, 7])
        times = clock(27, len(d))
        cache = {}
        for pair in ((1, 10), (4, 0), (4, 3), (4, 9), (8, 3), (100, 3)):
            args = (d, cap, times, "hybrid", pair, IDLE)
            y, w, _ = simulate(*args, cache=cache)
            y2, w2, _ = simulate(*args)
            self.assertEqual(y, y2)
            np.testing.assert_array_equal(w, w2)
            self.assertLessEqual(w.max(), pair[1] + 1e-8)
        yt, wt, _ = simulate(d, cap, times, "m", 3, IDLE)
        self.assertEqual(y, yt)
        np.testing.assert_array_equal(w, wt)

    def test_invalid_streams(self):
        for ts, policy, v in [([2, 1], "k", 1), ([0, 1], "m", -1), ([0, 2], "k", 0)]:
            with self.assertRaises(ValueError):
                list(batches(np.array(ts), policy, v, IDLE))
