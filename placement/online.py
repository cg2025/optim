"""Place arrivals immediately or in groups, keeping earlier assignments fixed."""

from collections import Counter, defaultdict
from dataclasses import dataclass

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
                rows.append(
                    (
                        -hs.kHighsInf,
                        float(cl.free[j][r]),
                        {c: float(types[i][r]) for c, i in on_j},
                    )
                )
    for s in range(max_new):
        for r in range(R):
            coefs = {index[("z", i, s)]: float(types[i][r]) for i in range(T)}
            coefs[index[("y", s)]] = -float(cap[r])
            rows.append((-hs.kHighsInf, 0.0, coefs))
        if s + 1 < max_new:
            rows.append(
                (0.0, hs.kHighsInf, {index[("y", s)]: 1.0, index[("y", s + 1)]: -1.0})
            )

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

    info = h.getInfo()
    if info.primal_solution_status != hs.SolutionStatus.kSolutionStatusFeasible:
        raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
    sol = np.rint(np.asarray(h.getSolution().col_value)).astype(int)
    if h.getModelStatus() != hs.HighsModelStatus.kOptimal:
        raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
    targets, opened = _decode(index, sol, inv, cl.used, len(types))
    return targets, opened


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


def _solve_patterns(h, incumbent):
    """Use a restricted integer solve only when the full LP certifies its result."""
    n = h.getNumCol()
    cols = np.arange(n, dtype=np.int32)
    h.run()
    if h.getModelStatus() != hs.HighsModelStatus.kOptimal:
        if h.getModelStatus() == hs.HighsModelStatus.kTimeLimit:
            raise TimeoutError("Pattern solve reached the time limit")
        raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
    lower = int(np.ceil(h.getObjectiveValue() - 1e-6))
    if lower == incumbent:
        return None
    lp = h.getSolution()
    x = np.asarray(lp.col_value)
    if np.max(np.abs(x - np.rint(x))) < 1e-7:
        return np.rint(x).astype(int)
    h.changeColsIntegrality(n, cols, np.ones(n, dtype=np.uint8))
    h.setOptionValue("objective_target", float(lower))
    limit = h.getOptionValue("time_limit")[1]
    inf = np.full(n, hs.kHighsInf)
    zero = np.zeros(n)
    if n > 350:
        # Try completing the integral part of the LP first, then allow
        # recombination across a spread of low reduced-cost alternatives.
        rng = np.random.default_rng(657)
        base = np.floor(x + 1e-7)

        def restrictions():
            yield base, inf
            for _ in range(5):
                # Unfix a few bins so the LP remainder can be repacked.
                movable = np.flatnonzero(base)
                lo = base.copy()
                if not len(movable):
                    break
                lo[rng.choice(movable, min(3, len(movable)), replace=False)] -= 1
                yield lo, inf
            for budget in (400, 1000, 2000):
                score = np.asarray(lp.col_dual) + rng.uniform(0, 0.25, n)
                score[x > 1e-7] = -1
                hi = inf.copy()
                hi[np.argsort(score)[budget:]] = 0
                yield zero, hi

        h.setOptionValue("time_limit", 1.0)
        h.setOptionValue("mip_max_nodes", 20)
        for lo, hi in restrictions():
            if h.changeColsBounds(n, cols, lo, hi) != hs.HighsStatus.kOk:
                raise RuntimeError("Invalid pattern restrictions")
            h.run()
            if (
                h.getInfo().primal_solution_status
                == hs.SolutionStatus.kSolutionStatusFeasible
                and round(h.getObjectiveValue()) == lower
            ):
                return np.rint(h.getSolution().col_value).astype(int)
        h.setOptionValue("mip_max_nodes", 2147483647)
        h.changeColsBounds(n, cols, zero, inf)
        h.setOptionValue("time_limit", limit)
    h.run()
    if (
        h.getInfo().primal_solution_status != hs.SolutionStatus.kSolutionStatusFeasible
        or (
            h.getModelStatus() != hs.HighsModelStatus.kOptimal
            and round(h.getObjectiveValue()) != lower
        )
    ):
        if h.getModelStatus() == hs.HighsModelStatus.kTimeLimit:
            raise TimeoutError("Pattern solve reached the time limit")
        raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
    return np.rint(h.getSolution().col_value).astype(int)


def pattern_model(cl, group, limit):
    """One integer column per fitting multiset and residual capacity class."""
    from .patterns import catalogue

    types, inv, counts = np.unique(
        group, axis=0, return_inverse=True, return_counts=True
    )
    old = defaultdict(list)
    for j, free in enumerate(cl.free[: cl.used]):
        if free[0] and (types <= free).all(axis=1).any():
            old[tuple(free)].append(j)

    # Enumerate once per group. Discard patterns requiring unavailable copies.
    pats = catalogue(types, cl.cap)
    multiplicities = np.zeros((len(pats), len(types) + 1), dtype=np.int32)
    np.add.at(multiplicities, (np.arange(len(pats))[:, None], pats), 1)
    keep = (multiplicities[:, :-1] <= counts).all(axis=1)
    pats = pats[keep]
    multiplicities = multiplicities[keep, :-1]
    loads = np.vstack([types, np.zeros_like(cl.cap)])[pats].sum(axis=1)
    n = len(types)
    rhs = np.r_[counts, [len(ids) for ids in old.values()]].astype(float)
    low = rhs.copy()
    low[n:] = 0
    h = hs.Highs()
    for k, v in [
        ("output_flag", False),
        ("threads", 1),
        ("mip_rel_gap", 0.0),
        ("mip_abs_gap", 0.0),
        ("time_limit", limit),
    ]:
        h.setOptionValue(k, v)
    h.addRows(len(rhs), low, rhs, 0, [], [], [])
    blocks = []
    for a, free in enumerate([*old, None]):
        existing = free is not None
        mask = (loads <= free).all(axis=1) if existing else slice(None)
        use = pats[mask]
        if not len(use):
            continue
        matrix = multiplicities[mask]
        if existing:
            matrix = np.column_stack((matrix, np.ones(len(use), dtype=int)))
        col, idx = np.nonzero(matrix)
        vals = matrix[col, idx]
        idx[idx == n] = n + a
        starts = np.flatnonzero(np.r_[True, np.diff(col) != 0])
        status = h.addCols(
            len(use),
            np.full(len(use), float(not existing)),
            np.zeros(len(use)),
            np.full(len(use), hs.kHighsInf),
            len(idx),
            starts,
            idx,
            vals,
        )
        if status != hs.HighsStatus.kOk:
            raise RuntimeError("Invalid pattern columns")
        blocks.append((free, use))
    return h, inv, old, blocks


def pattern_ilp(cl, group, limit, incumbent=None):
    """Solve the full pattern model and expand its columns into job assignments."""
    h, inv, old, blocks = pattern_model(cl, group, limit)
    n = int(inv.max()) + 1
    pools = [list(np.flatnonzero(inv == i)) for i in range(n)]
    amounts = _solve_patterns(h, incumbent)
    if amounts is None:
        return None, incumbent
    targets = {}
    opened = offset = 0
    for free, use in blocks:
        num = amounts[offset : offset + len(use)]
        offset += len(use)
        for j in np.flatnonzero(num):
            for _ in range(num[j]):
                if free is None:
                    dest = cl.used + opened
                    opened += 1
                else:
                    dest = old[free].pop()
                for t in use[j]:
                    if t != n:
                        targets[pools[t].pop()] = dest
    if any(pools) or opened != round(h.getObjectiveValue()):
        raise RuntimeError("Inconsistent pattern solution")
    return targets, opened


def packed_prefix(cl, group, targets, limit):
    """Represent the fixed load on each usable node by one indivisible item.

    If no pair of these items fits together, every packing has distinct hosts
    for them. Relabel those hosts back to their original IDs after the solve.
    """
    from .patterns import solve_patterns

    old = [
        j
        for j, free in enumerate(cl.free[: cl.used])
        if free[0] and (group <= free).all(axis=1).any()
    ]
    loads = cl.cap - cl.free[old]
    for j, load in enumerate(loads):
        if ((loads[:j] + load) <= cl.cap).all(axis=1).any():
            return None
    fixed = len(old)
    labels = {j: i for i, j in enumerate(old)}
    warm = list(range(fixed))
    for i in range(len(group)):
        dest = targets[i]
        warm.append(labels.setdefault(dest, len(labels)))
    d = np.vstack((loads, group))
    assignment, lb, _, _ = solve_patterns(d, cl.cap, np.asarray(warm), limit)
    used = check(assignment, d, cl.cap)
    if used != lb:
        # Equivalent resource ordering gives column generation a different
        # basis on degenerate LPs. Accept only a certified feasible packing.
        perm = [0, 2, 1]
        assignment, lb, _, _ = solve_patterns(
            d[:, perm], cl.cap[perm], np.asarray(warm), limit
        )
        used = check(assignment, d, cl.cap)
    if used != lb:
        return None
    hosts = dict(zip(assignment[:fixed], old))
    if len(hosts) != fixed:
        raise RuntimeError("Fixed placements merged")
    result = {}
    for i, k in enumerate(assignment[fixed:]):
        result[i] = hosts.setdefault(k, cl.used + len(hosts) - fixed)
    return result, used - fixed


def _minimum_placement(cl, group, limit):
    """Try feasible upper bounds first. Resolve objective ties in a fixed order."""
    lower = _new_machine_bound(cl, group)
    best = len(group) + 1
    # Prefer decreasing Best-Fit among placements with minimum openings.
    # Only a strict improvement can replace it, including in the ILP below.
    arrival = range(len(group))
    decreasing = size_order(group, cl.cap) if len(group) > 1 else arrival
    for order, rule in (
        (decreasing, "best_fit"),
        (arrival, "first_fit"),
        (arrival, "best_fit"),
        (decreasing, "first_fit"),
    ):
        trial = cl.copy()
        place = getattr(trial, rule)
        candidate = {j: place(group[j]) for j in order}
        if trial.used - cl.used < best:
            best, targets = trial.used - cl.used, candidate
        if best == lower or len(group) == 1:
            return targets, "bound"
    if len(group) >= 60 and cl.cap[0] == 4:
        packed = packed_prefix(cl, group, targets, min(limit, 3.0))
        if packed is not None:
            solution, opened = packed
            if not lower <= opened <= best:
                raise RuntimeError("Invalid compressed objective")
            return (solution if opened < best else targets), "offline_solve"
    if cl.cap[0] <= 4:
        try:
            solution, opened = pattern_ilp(cl, group, limit, best)
            method = "pattern"
        except TimeoutError:
            # A wall-clock limit can interrupt an otherwise easy certificate
            # on busy machines. Retry the equivalent compressed model once.
            if cl.cap[0] != 4:
                raise
            packed = packed_prefix(cl, group, targets, limit)
            if packed is None:
                raise
            solution, opened = packed
            method = "offline_solve"
    else:
        solution, opened = residual_ilp(cl, group, best, targets, limit)
        method = "assignment"
    if not lower <= opened <= best:
        raise RuntimeError("Solver disagrees with placement bounds")
    return solution if opened < best else targets, method


def optimize(cl, group, limit, *, prefer_arrival=False):
    """Use arrival-order Best-Fit only if it matches the certified minimum."""
    targets, method = _minimum_placement(cl, group, limit)
    if not prefer_arrival or len(group) == 1:
        return targets, method
    optimum = max(cl.used, max(targets.values()) + 1)
    trial = cl.copy()
    candidate = {}
    for j, job in enumerate(group):
        candidate[j] = trial.best_fit(job)
        if trial.used > optimum:
            return targets, method
    if trial.used != optimum:
        raise RuntimeError("Greedy placement beat the certified minimum")
    return candidate, method


@dataclass(frozen=True)
class Batch:
    start: int
    stop: int
    release: float
    reason: str


def batches(times, policy, value, idle):
    """Only count batching resets an idle clock. Every policy flushes at end."""
    if not len(times) or np.any(np.diff(times) < 0) or not np.isfinite(times).all():
        raise ValueError("Expected ordered, finite arrival times")
    if policy == "k":
        k, m = value, np.inf
    elif policy == "m":
        k, m = len(times) + 1, value
    elif policy == "hybrid":
        k, m = value
    else:
        raise ValueError("Unknown batching policy")
    if k < 1 or int(k) != k or m < 0 or idle <= 0 or np.isnan(m) or np.isnan(idle):
        raise ValueError("Invalid batch thresholds")
    start = 0
    for j, t in enumerate(times):
        deadline = times[start] + m
        silence = t + idle if policy == "k" else np.inf
        if j - start + 1 == k:
            release, why = t, "count"
        elif j + 1 == len(times):
            release, why = t, "end"
        elif m == 0:
            release, why = t, "timer"
        elif times[j + 1] <= min(deadline, silence):
            continue
        elif deadline <= silence:
            release, why = deadline, "timer"
        else:
            release, why = silence, "idle"
        yield Batch(start, j + 1, release, why)
        start = j + 1


def simulate(
    demand,
    capacity,
    times,
    policy,
    value,
    idle,
    limit=30.0,
    *,
    cache=None,
    prefer_arrival=False,
):
    """A decision cache must be local to this one demand stream and node type."""
    if (
        len(demand) != len(times)
        or (demand > capacity).any()
        or (demand[:, 0] < 1).any()
    ):
        raise ValueError("Expected one feasible GPU request per arrival")
    cl = Cluster(capacity, len(demand))
    assign = np.full(len(demand), -1, dtype=int)
    wait = np.full(len(demand), np.nan)
    stats = Counter()
    for b in batches(times, policy, value, idle):
        group = demand[b.start : b.stop]
        if cache is None:
            targets, method = optimize(cl, group, limit, prefer_arrival=prefer_arrival)
        else:
            key = (prefer_arrival, b.start, b.stop, cl.free[: cl.used].tobytes())
            if key not in cache:
                cache[key] = optimize(cl, group, limit, prefer_arrival=prefer_arrival)
            targets, method = cache[key]
        stats[method] += 1
        stats[b.reason] += 1
        wait[b.start : b.stop] = b.release - times[b.start : b.stop]
        for j in range(len(group)):
            dest = targets[j]
            while dest >= cl.used:
                cl.open()
            assign[b.start + j] = cl.put(group[j], dest)
    if (
        check(assign, demand, capacity) != cl.used
        or not np.isfinite(wait).all()
        or min(wait) < 0
    ):
        raise RuntimeError("Invalid simulation")
    return cl.used, wait, stats
