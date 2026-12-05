"""Online placement: jobs arrive one at a time and never move once placed.

``place_online`` runs First-Fit or Best-Fit in a given arrival order.
``place_buffered`` waits for ``k`` arrivals, then places that group together on
top of the machines already in use, either largest-first with First-Fit
("ffd") or with a small ILP that opens as few new machines as possible ("ilp").
Jobs never leave.
"""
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
        fits = np.flatnonzero((self.free[:self.used] >= job).all(axis=1))
        return self.put(job, fits[0] if fits.size else self.open())

    def best_fit(self, job):
        fits = np.flatnonzero((self.free[:self.used] >= job).all(axis=1))
        if not fits.size:
            return self.put(job, self.open())
        scores = ((self.free[fits] - job) / self.cap).sum(axis=1)
        return self.put(job, fits[scores.argmin()])

    def copy(self):
        c = Cluster(self.cap, len(self.free))
        c.free[:self.used] = self.free[:self.used]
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
    spare = cl.free[:cl.used].sum(axis=0) if cl.used else 0
    extra = np.maximum(d.sum(axis=0) - spare, 0)
    return int(((extra + cl.cap - 1) // cl.cap).max())


def residual_ilp(cl, d, max_new, start, time_limit=10.0):
    """Place group ``d`` on machines in ``cl`` plus at most ``max_new`` new ones.

    Minimizes new machines. ``start`` maps each job index of ``d`` to a target:
    an existing machine index or ``cl.used + t`` for the t-th new machine.
    Returns (targets, new_machines, status, engine_s), or None without an
    incumbent. Existing machines' contents are fixed: only spare capacity is used.
    """
    cap = cl.cap
    types, inv, counts = np.unique(d, axis=0, return_inverse=True, return_counts=True)
    T, M, R = len(types), cl.used, len(cap)
    cols_ub, col_key = [], []           # col_key: ("x", i, j) | ("z", i, t) | ("y", t)
    for i, t in enumerate(types):
        pos = t > 0
        for j in range(M):
            ub = min(int(counts[i]), int((cl.free[j][pos] // t[pos]).min()) if pos.any() else int(counts[i]))
            if ub > 0:
                col_key.append(("x", i, j)); cols_ub.append(ub)
        cap_ub = min(int(counts[i]), int((cap[pos] // t[pos]).min()) if pos.any() else int(counts[i]))
        for s in range(max_new):
            col_key.append(("z", i, s)); cols_ub.append(cap_ub)
    for s in range(max_new):
        col_key.append(("y", s)); cols_ub.append(1)
    index = {k: c for c, k in enumerate(col_key)}
    n = len(col_key)
    cost = np.array([1.0 if k[0] == "y" else 0.0 for k in col_key])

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

    h = hs.Highs()
    for key, val in [("output_flag", False), ("threads", 1), ("mip_rel_gap", 0.0),
                     ("mip_abs_gap", 0.0), ("time_limit", float(time_limit))]:
        h.setOptionValue(key, val)
    h.addCols(n, cost, np.zeros(n), np.asarray(cols_ub, dtype=float), 0, [], [], [])
    starts, idx, vals = [], [], []
    for _, _, coefs in rows:
        starts.append(len(idx)); idx.extend(coefs); vals.extend(coefs.values())
    h.addRows(len(rows), np.array([r[0] for r in rows]), np.array([r[1] for r in rows]),
              len(idx), np.asarray(starts, dtype=np.int32), np.asarray(idx, dtype=np.int32),
              np.asarray(vals, dtype=float))
    h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.ones(n, dtype=np.uint8))

    # Warm start from the given placement.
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
    # Decode counts to individual jobs; label the used new machines 0..u-1 in order.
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
    return targets, len(used_new), status, engine_s


def place_buffered(demand, capacity, order, k, method="ffd", time_limit=10.0, log=None):
    """Collect ``k`` arrivals, then place them together; earlier jobs stay put.

    method "ffd": largest-first First-Fit within each group.
    method "ilp": the "ffd" placement unless an ILP opens fewer new machines
    for that group. With k = 1 both are plain First-Fit. ``log`` (a list)
    receives one dict per group that needed the ILP.
    """
    order = np.asarray(order)
    cl = Cluster(capacity, len(demand))
    assign = np.empty(len(demand), dtype=np.int64)
    for s in range(0, len(order), k):
        jobs = order[s:s + k]
        trial = cl.copy()
        ffd = _ffd_into(trial, demand, jobs)
        new_ffd = trial.used - cl.used
        if method == "ilp" and len(jobs) > 1 and new_ffd > _new_machine_bound(cl, demand[jobs]):
            local = {pos: ffd[j] for pos, j in enumerate(jobs)}
            open_before = cl.used
            tick = time.perf_counter()
            res = residual_ilp(cl, demand[jobs], new_ffd, local, time_limit)
            wall = time.perf_counter() - tick
            if res is not None and res[1] < new_ffd:
                targets, _, status, engine_s = res
                for pos, dest in sorted(targets.items(), key=lambda p: p[1]):
                    j = jobs[pos]
                    while dest >= cl.used:
                        cl.open()
                    assign[j] = cl.put(demand[j], dest)
                improved = True
            else:
                status, engine_s = (res[2], res[3]) if res is not None else ("NoIncumbent", None)
                improved = False
            if log is not None:
                log.append(dict(group_start=s, group_size=len(jobs), open_before=open_before,
                                new_ffd=new_ffd, new_ilp=res[1] if res is not None else None,
                                status=status, wall_s=wall, engine_s=engine_s, improved=improved))
            if improved:
                continue
        for j, dest in ffd.items():
            while dest >= cl.used:
                cl.open()
            assign[j] = cl.put(demand[j], dest)
    check(assign, demand, capacity)
    return assign
