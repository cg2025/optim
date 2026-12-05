"""Exact vector packing, grouping interchangeable jobs by resource request."""
import math
import re
import tempfile
import time
import warnings
from pathlib import Path

import highspy
import numpy as np
import pulp

from .heuristics import check, size_order


class _HiGHSWarm(pulp.HiGHS):
    def callSolver(self, lp):
        # PuLP 2.9 sets the highspy column indices during model construction.
        variables = lp.variables()
        indices = [v.index for v in variables]
        status = lp.solverModel.setSolution(len(indices), np.asarray(indices, dtype=np.int32),
                                            np.asarray([v.varValue for v in variables], dtype=float))
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS rejected MIP start ({status})")
        super().callSolver(lp)


def _model(demand, capacity, K, lb, start):
    types, inverse, counts = np.unique(demand, axis=0, return_inverse=True, return_counts=True)
    order = size_order(types, capacity)
    groups = [np.flatnonzero(inverse == i) for i in order]
    types, counts = types[order], counts[order]
    # Label nodes by first appearance when visiting groups in order. No member
    # of group i can need a label >= the number of jobs through group i.
    widths = np.minimum(np.cumsum(counts), K)
    prob = pulp.LpProblem("placement", pulp.LpMinimize)
    y = [pulp.LpVariable(f"y_{k}", cat="Binary") for k in range(K)]
    x = {}
    for i, (t, count, width) in enumerate(zip(types, counts, widths)):
        positive = t > 0
        max_per_bin = min(int(count), int((capacity[positive] // t[positive]).min()))
        for k in range(width):
            x[i, k] = pulp.LpVariable(f"x_{i}_{k}", 0, max_per_bin, cat="Integer")
        prob += pulp.lpSum(x[i, k] for k in range(width)) == int(count)
    prob += pulp.lpSum(y)
    prob += pulp.lpSum(y) >= lb
    for k in range(K):
        for r, limit in enumerate(capacity):
            prob += pulp.lpSum(int(types[i, r]) * x[i, k] for i in range(len(types))
                               if k < widths[i]) <= int(limit) * y[k]
        if k + 1 < K:
            prob += y[k] >= y[k + 1]

    if start is not None:
        check(start, demand, capacity)
        labels = {}
        for i, jobs in enumerate(groups):
            bins = [labels.setdefault(start[j], len(labels)) for j in jobs]
            freq = np.bincount(bins, minlength=widths[i])
            if len(freq) != widths[i]:
                raise ValueError("start exceeds candidate node count")
            for k, value in enumerate(freq):
                x[i, k].setInitialValue(int(value))
        for k in range(K):
            y[k].setInitialValue(int(k < len(labels)))
    return prob, x, y, groups


def _decode(x, y, groups, demand, capacity):
    def integer(v):
        val = v.value()
        if val is None or not math.isfinite(val) or abs(val - round(val)) > 1e-5 or val < -1e-5:
            raise ValueError("solver returned nonintegral counts")
        return round(val)

    bins = [[] for _ in groups]
    for (i, k), var in x.items():
        count = integer(var)
        if count:
            if integer(y[k]) != 1:
                raise ValueError("solver used an inactive node")
            bins[i].extend([k] * count)
    assign = np.empty(len(demand), dtype=int)
    for jobs, labels in zip(groups, bins):
        if len(jobs) != len(labels):
            raise ValueError("solver did not assign each job exactly once")
        assign[jobs] = labels
    if check(assign, demand, capacity) != sum(integer(v) for v in y):
        raise ValueError("solver objective differs from its occupied node count")
    return assign


def solve_ilp(demand, capacity, K, lb, time_limit=8, threads=1, backend="highs", warm_assign=None):
    """Solve the same model for either backend/start. Never substitute a greedy incumbent."""
    begin = time.perf_counter()
    if len(demand) == 0:
        return dict(assign=np.empty(0, dtype=int), nodes=0, status="Optimal", bound=0,
                    solve_s=0., time_s=0., build_s=0., engine_s=0., n_vars=0, n_cons=0)
    prob, x, y, groups = _model(demand, capacity, K, lb, warm_assign)
    build_s = time.perf_counter() - begin
    engine_s = None  # the solver's own clock, without PuLP or process overhead
    opts = dict(timeLimit=time_limit, threads=threads, gapRel=0)
    bound = lb
    if backend == "highs":
        solver = (_HiGHSWarm if warm_assign is not None else pulp.HiGHS)(msg=False, **opts)
        solve_begin = time.perf_counter()
        prob.solve(solver)
        solve_s = time.perf_counter() - solve_begin
        h = prob.solverModel
        engine_s = h.getRunTime()
        status = h.modelStatusToString(h.getModelStatus())
        info = h.getInfo()
        feasible = info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
        if math.isfinite(info.mip_dual_bound):
            bound = max(lb, math.ceil(info.mip_dual_bound - 1e-6))
        if h.getModelStatus() == highspy.HighsModelStatus.kTimeLimit:
            status = "TimeLimit"
    elif backend == "cbc":
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "cbc.log"
            solver = pulp.PULP_CBC_CMD(**opts, msg=True, warmStart=warm_assign is not None, logPath=str(log))
            solve_begin = time.perf_counter()
            # msg=False plus logPath leaks a /dev/null handle in PuLP 2.9.
            # With msg=True the only notice is that output goes to our log.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r"`logPath` argument replaces `msg=1`.*",
                                        category=UserWarning, module=r"pulp\.apis\.coin_api")
                prob.solve(solver)
            solve_s = time.perf_counter() - solve_begin
            report = log.read_text()
        clock = re.search(r"\(Wallclock seconds\):\s+([\d.]+)", report)
        engine_s = float(clock[1]) if clock else None
        # PuLP can map CBC's stopped-with-incumbent status to LpStatusOptimal.
        # Check the termination message and incumbent independently.
        status = ("TimeLimit" if "Stopped on time limit" in report
                  else "Optimal" if "Result - Optimal solution found" in report else "UnknownCBCStatus")
        feasible = (prob.sol_status in (pulp.LpSolutionOptimal, pulp.LpSolutionIntegerFeasible)
                    and "No feasible solution found" not in report)
        match = re.search(r"^Lower bound:\s+([-\d.]+)", report, re.MULTILINE)
        if match:
            # CBC prints this bound rounded to three decimal places.
            bound = max(lb, math.ceil(float(match[1]) - 0.000501))
    else:
        raise ValueError(f"unknown solver {backend}")

    if status not in ("Optimal", "TimeLimit"):
        raise RuntimeError(f"{backend} ended with {status} on a known feasible model")
    assign = _decode(x, y, groups, demand, capacity) if feasible else None
    nodes = check(assign, demand, capacity) if feasible else None
    if status == "Optimal":
        if nodes is None:
            raise RuntimeError("solver reported optimality without an incumbent")
        bound = nodes
    if bound > (K if nodes is None else nodes):
        raise RuntimeError("solver lower bound exceeds verified upper bound")
    return dict(assign=assign, nodes=nodes, status=status, bound=bound, solve_s=solve_s,
                time_s=time.perf_counter() - begin, build_s=build_s, engine_s=engine_s,
                n_vars=len(x) + len(y), n_cons=len(prob.constraints))
