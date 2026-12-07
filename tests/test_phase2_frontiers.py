import unittest

import numpy as np
import pandas as pd

from studies.phase2 import OUT
from studies.phase2_frontier_report import choose_at_budgets, limits, summarize
from studies.phase2_frontiers import REPEATS, conditioned, grid


class FrontierTests(unittest.TestCase):
    def test_matched_arrivals(self):
        t = np.array([4, 4, 5, 6, 100])
        times = conditioned(t, 400, 1)
        np.testing.assert_array_equal(times, conditioned(t, 400, 1))
        np.testing.assert_array_equal(times[[0, -1]], t[[0, -1]])
        self.assertEqual(len(times), len(t))
        self.assertTrue(np.all(np.diff(times) >= 0))
        self.assertFalse(np.array_equal(times, conditioned(t, 400, 2)))
        self.assertEqual(len(set(grid())), 559)
        self.assertEqual(max(m for _, _, m in grid()), 1)

    def test_budget_choices(self):
        table = pd.DataFrame(
            [
                ("k", 1, 0, 0, 0, 10),
                ("k", 3, 0, 1, 5, 8),
                ("m", 0, 4, 2, 4, 9),
                ("hybrid", 3, 4, 2, 3, 7),
                ("hybrid", 1, 4, 0, 0, 10),
            ],
            columns=["policy", "k", "m", "mean_wait", "max_wait", "nodes"],
        ).assign(model="P100", sample="all", source="Recorded", offline=7)
        table["limit"] = limits(table, 3)
        np.testing.assert_array_equal(table.limit, [0, 6, 4, 4, 0])
        result = choose_at_budgets(table)
        for r in result.itertuples():
            feasible = table[table[r.constraint] <= r.hours]
            self.assertEqual(r.nodes, feasible.nodes.min())
            self.assertLessEqual(getattr(r, r.constraint), r.hours)
        pivot = result.pivot(index="hours", columns="constraint", values="nodes")
        self.assertTrue((pivot.limit >= pivot.mean_wait).all())
        self.assertEqual(pivot.loc[1, "mean_wait"], 8)
        self.assertEqual(pivot.loc[1, "limit"], 10)

    def test_saved_replay_deadlines(self):
        raw = pd.read_csv(OUT / "frontier_runs.csv.gz")
        self.assertEqual(set(raw.rep), set(range(REPEATS + 1)))
        self.assertEqual(len(raw), 36 * (REPEATS + 1) * len(list(grid())))
        timed = raw[raw.policy.isin(["m", "hybrid"])]
        self.assertTrue(timed.m.between(0, 1).all())
        self.assertTrue((timed.max_hours <= timed.m + 1e-8).all())
        self.assertFalse(timed.idle.any())
        self.assertFalse(raw.loc[raw.rep > 0, "idle"].any())
        self.assertTrue(raw.loc[(raw.rep == 0) & (raw.policy == "k"), "idle"].any())
        choices = pd.read_csv(OUT / "frontier_choices.csv")
        self.assertTrue(choices.hours.between(0, 1).all())
        for metric, data in choices.groupby("constraint"):
            self.assertTrue((data[metric] <= data.hours + 1e-8).all())

    def test_weighting(self):
        raw = pd.DataFrame(
            {
                "jobs": [300, 100],
                "mean_hours": [1, 5],
                "max_hours": [2, 8],
                "nodes": [100, 40],
                "offline": [90, 40],
            }
        ).assign(model="P100", policy="m", k=0, m=8)
        row = summarize(raw).iloc[0]
        self.assertEqual(row.mean_wait, 2)
        self.assertEqual(row.nodes, 70)
        self.assertEqual(row.max_wait, 8)
