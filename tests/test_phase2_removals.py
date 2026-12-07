"""Regression checks for continuous occupancy and coincident events."""

import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from placement.data import NodeType
from studies.phase2_removals import Trace, offline, online_rows, replay
from studies.phase2_removals_report import frontier


class RemovalTests(unittest.TestCase):
    def setUp(self):
        self.trace = Trace(
            NodeType("test", 2, 8, 8),
            np.ones((3, 3), dtype=int),
            np.array([0, 1800, 3600]),
            np.array([3600, 3600, 7200]),
        )

    def test_reuse_at_departure_and_final_drain(self):
        # A half-full node is billed in full. Job three takes job one's slot.
        for policy in ("first_fit", "best_fit", "k"):
            self.assertEqual(replay(self.trace, policy, 1, 0), (0, 3, 1))
        self.assertEqual(offline(self.trace), (3, 1))

    def test_delay_preserves_runtime(self):
        # The first two jobs start at 0.5 h. The third needs its own node at 1 h.
        for policy in ("k", "m", "hybrid"):
            self.assertEqual(replay(self.trace, policy, 2, 30), (1 / 6, 3, 2))

    def test_idle_gap_is_free(self):
        self.trace.arrival[-1] = 36000
        self.assertEqual(replay(self.trace, "best_fit", 1, 0), (0, 3.5, 1))

    def test_hybrid_reuse_requires_identical_release_times(self):
        self.trace.arrival = np.array([0, 10, 90])
        grid = [("k", 1, 0), ("m", 0, 0.5)]
        grid.extend(("hybrid", k, 0.5) for k in (1, 2, 3))
        with ThreadPoolExecutor(1) as pool:
            rows = online_rows(self.trace, pool, grid)
        self.assertEqual(len(rows), len(grid))
        for row in rows:
            expected = replay(self.trace, row["policy"], row["k"], row["minutes"])
            self.assertEqual(
                (row["mean_hours"], row["node_hours"], row["peak_nodes"]), expected
            )

    def test_frontier_resolves_ties_on_both_axes(self):
        points = pd.DataFrame({"mean_hours": [2, 1, 1, 0, 3], "peak": [4, 5, 4, 6, 3]})
        self.assertEqual(frontier(points, "peak").index.tolist(), [3, 2, 4])

    def test_shared_history_is_billed_only_inside_scoring_window(self):
        self.trace.warmup = 1
        self.trace.score_start = 900
        self.trace.score_end = 4500
        # The carry-in job runs until t=3600. Both later jobs start at t=3600.
        self.assertEqual(replay(self.trace, "k", 2, 0), (0.25, 1, 1))

    def test_departure_releases_memory_and_cpu(self):
        self.trace.demand[:, 1:] = [8, 8]
        self.assertEqual(replay(self.trace, "first_fit", 1, 0), (0, 4, 2))
