"""Place arrivals immediately or in groups, keeping earlier assignments fixed."""

import time

import highspy as hs
import numpy as np

from .heuristics import check, size_order


class Cluster:
    """Identical machines; ``free[k]`` is machine k's spare capacity."""

    def __init__(self, capacity, max_nodes):
        self.cap = np.asarray(capacity, dtype=np.int64)
        self.free = np.empty((max_nodes, len(self.cap)), dtype=np.int64)
        self.used = 0

    def open(self):
        k = self.used
        self.free[k] = self.cap
        self.used += 1
        return k

    def put(self, job, k):
        self.free[k] -= job
        return k

    def first_fit(self, job):
        fits = np.flatnonzero((self.free[: self.used] >= job).all(axis=1))
        return self.put(job, fits[0] if fits.size else self.open())

    def best_fit(self, job):
        fits = np.flatnonzero((self.free[: self.used] >= job).all(axis=1))
        if not fits.size:
            return self.put(job, self.open())
        scores = ((self.free[fits] - job) / self.cap).sum(axis=1)
        return self.put(job, fits[scores.argmin()])

    def copy(self):
        c = Cluster(self.cap, len(self.free))
        c.free[: self.used] = self.free[: self.used]
        c.used = self.used
        return c


def place_online(demand, capacity, order, best=False):
    """First-Fit (or Best-Fit) taking jobs in ``order``. Returns a node per job."""
    cl = Cluster(capacity, len(demand))
    rule = cl.best_fit if best else cl.first_fit
    assign = np.empty(len(demand), dtype=np.int64)
    for j in order:
        assign[j] = rule(demand[j])
    return assign


def _ffd_into(cl, demand, jobs):
    """Largest-first First-Fit of ``jobs`` into cluster ``cl`` (modified in place)."""
    out = {}
    for j in jobs[size_order(demand[jobs], cl.cap)]:
        out[j] = cl.first_fit(demand[j])
    return out


def _new_machine_bound(cl, d):
    """Volume bound on new machines a group needs beyond the spare capacity."""
    spare = cl.free[: cl.used].sum(axis=0) if cl.used else 0
    extra = np.maximum(d.sum(axis=0) - spare, 0)
    return int(((extra + cl.cap - 1) // cl.cap).max())


def _columns(cluster, types, counts, max_new):
    """Bound job counts on existing (x) and new (z) machines. Only openings (y) cost one."""
    bounds = {}
    free = np.vstack((cluster.free[: cluster.used], cluster.cap))
    for i, demand in enumerate(types):
        positive = demand > 0
        count = int(counts[i])
        limits = np.full(cluster.used + 1, count)
        if positive.any():
            fits = (free[:, positive] // demand[positive]).min(axis=1)
            limits = np.minimum(limits, fits)
        for j, bound in enumerate(limits[:-1]):
            if bound:
                bounds["x", i, j] = int(bound)
        new_bound = int(limits[-1])
        for j in range(max_new):
            bounds["z", i, j] = new_bound
    for j in range(max_new):
        bounds["y", j] = 1
    return bounds


def _constraints(cl, types, counts, max_new, index):
    """Assign every request and enforce each machine's remaining capacity."""
    T, M, R = len(types), cl.used, len(cl.cap)
    cap = cl.cap
    rows = []  # (lower, upper, {col: coef})
    for i in range(T):
        coefs = {c: 1.0 for k, c in index.items() if k[0] in "xz" and k[1] == i}
        rows.append((float(counts[i]), float(counts[i]), coefs))
    for j in range(M):
        on_j = [(index[("x", i, j)], i) for i in range(T) if ("x", i, j) in index]
        if on_j:
            for r in range(R):
                rows.append((-hs.kHighsInf, float(cl.free[j][r]), {c: float(types[i][r]) for c, i in on_j}))
    for s in range(max_new):
        for r in range(R):
            coefs = {index[("z", i, s)]: float(types[i][r]) for i in range(T)}
            coefs[index[("y", s)]] = -float(cap[r])
            rows.append((-hs.kHighsInf, 0.0, coefs))
        if s + 1 < max_new:
            rows.append((0.0, hs.kHighsInf, {index[("y", s)]: 1.0, index[("y", s + 1)]: -1.0}))

    return rows


def _model(bounds, rows, time_limit):
    n = len(bounds)
    cost = np.array([float(key[0] == "y") for key in bounds])
    cols_ub = list(bounds.values())
    h = hs.Highs()
    for key, val in [
        ("output_flag", False),
        ("threads", 1),
        ("mip_rel_gap", 0.0),
        ("mip_abs_gap", 0.0),
        ("time_limit", float(time_limit)),
    ]:
        h.setOptionValue(key, val)
    h.addCols(n, cost, np.zeros(n), np.asarray(cols_ub, dtype=float), 0, [], [], [])
    starts, idx, vals = [], [], []
    for _, _, coefs in rows:
        starts.append(len(idx))
        idx.extend(coefs)
        vals.extend(coefs.values())
    h.addRows(
        len(rows),
        np.array([r[0] for r in rows]),
        np.array([r[1] for r in rows]),
        len(idx),
        np.asarray(starts, dtype=np.int32),
        np.asarray(idx, dtype=np.int32),
        np.asarray(vals, dtype=float),
    )
    h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.ones(n, dtype=np.uint8))

    return h


def residual_ilp(cl, d, max_new, start, time_limit=10.0):
    """Minimize new machines for one group, starting from its greedy placement."""
    types, inv, counts = np.unique(d, axis=0, return_inverse=True, return_counts=True)
    bounds = _columns(cl, types, counts, max_new)
    index = {key: col for col, key in enumerate(bounds)}
    rows = _constraints(cl, types, counts, max_new, index)
    h = _model(bounds, rows, time_limit)

    n, M = len(index), cl.used
    x0 = np.zeros(n)
    for job, target in start.items():
        i = inv[job]
        key = ("x", i, target) if target < M else ("z", i, target - M)
        x0[index[key]] += 1
        if target >= M:
            x0[index[("y", target - M)]] = 1
    if h.setSolution(n, np.arange(n, dtype=np.int32), x0) != hs.HighsStatus.kOk:
        raise RuntimeError("HiGHS rejected the warm start")
    h.run()
    engine_s = h.getRunTime()
    info = h.getInfo()
    if info.primal_solution_status != hs.SolutionStatus.kSolutionStatusFeasible:
        return None
    sol = np.rint(np.asarray(h.getSolution().col_value)).astype(int)
    status = "Optimal" if h.getModelStatus() == hs.HighsModelStatus.kOptimal else "TimeLimit"
    targets, opened = _decode(index, sol, inv, cl.used, len(types))
    return targets, opened, status, engine_s


def _decode(index, sol, inv, M, T):
    """Expand counts to jobs and give newly opened machines consecutive labels."""
    pools = [list(np.flatnonzero(inv == i)) for i in range(T)]
    used_new = sorted({k[2] for k, c in index.items() if k[0] == "z" and sol[c] > 0})
    relabel = {s: M + r for r, s in enumerate(used_new)}
    targets = {}
    for k, c in index.items():
        if k[0] in "xz" and sol[c] > 0:
            dest = k[2] if k[0] == "x" else relabel[k[2]]
            for _ in range(sol[c]):
                targets[pools[k[1]].pop()] = dest
    if any(pools):
        raise RuntimeError("ILP did not place every job")
    return targets, len(used_new)


def _optimize_group(cluster, group, greedy, new_ffd, offset, time_limit, log):
    """Keep the greedy assignment on ties or when the solver has no incumbent."""
    tick = time.perf_counter()
    result = residual_ilp(cluster, group, new_ffd, greedy, time_limit)
    wall = time.perf_counter() - tick
    if result is None:
        targets, opened, status, engine_s = greedy, None, "NoIncumbent", None
    else:
        targets, opened, status, engine_s = result
    improved = opened is not None and opened < new_ffd
    if log is not None:
        log.append(
            {
                "group_start": offset,
                "group_size": len(group),
                "open_before": cluster.used,
                "new_ffd": new_ffd,
                "new_ilp": opened,
                "status": status,
                "wall_s": wall,
                "engine_s": engine_s,
                "improved": improved,
            }
        )
    return targets if improved else greedy


def place_buffered(demand, capacity, order, k, method="ffd", time_limit=10.0, log=None):
    """Place each group largest first, optionally using an ILP to open fewer machines."""
    if k < 1 or method not in ("ffd", "ilp"):
        raise ValueError("Expected a positive group size and method 'ffd' or 'ilp'")
    order = np.asarray(order)
    cluster = Cluster(capacity, len(demand))
    assign = np.empty(len(demand), dtype=np.int64)
    for offset in range(0, len(order), k):
        jobs = order[offset : offset + k]
        trial = cluster.copy()
        ffd = _ffd_into(trial, demand, jobs)
        new_ffd = trial.used - cluster.used
        targets = {pos: ffd[job] for pos, job in enumerate(jobs)}
        if method == "ilp" and len(jobs) > 1 and new_ffd > _new_machine_bound(cluster, demand[jobs]):
            targets = _optimize_group(cluster, demand[jobs], targets, new_ffd, offset, time_limit, log)

        for pos, dest in targets.items():
            while dest >= cluster.used:
                cluster.open()
            job = jobs[pos]
            assign[job] = cluster.put(demand[job], dest)
    check(assign, demand, capacity)
    return assign
