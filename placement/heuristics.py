"""Greedy vector bin packing. Columns are GPUs, RAM in MiB and CPU in millicores."""
import numpy as np


def size_order(demand, capacity):
    shares = demand / capacity
    return np.lexsort((-shares.sum(axis=1), -shares.max(axis=1)))


def _pack(demand, capacity, decreasing, best):
    if np.any(demand > capacity):
        raise ValueError("job exceeds empty node capacity")
    assign = np.empty(len(demand), dtype=int)
    free = np.empty_like(demand)
    used = 0
    order = size_order(demand, capacity) if decreasing else range(len(demand))
    for j in order:
        candidates = np.flatnonzero((free[:used] >= demand[j]).all(axis=1))
        if not candidates.size:
            k = used
            free[k] = capacity
            used += 1
        elif best:
            scores = ((free[candidates] - demand[j]) / capacity).sum(axis=1)
            k = candidates[scores.argmin()]
        else:
            k = candidates[0]
        free[k] -= demand[j]
        assign[j] = k
    return assign


def first_fit(demand, capacity):
    return _pack(demand, capacity, decreasing=False, best=False)


def best_fit(demand, capacity):
    return _pack(demand, capacity, decreasing=False, best=True)


def first_fit_decreasing(demand, capacity):
    return _pack(demand, capacity, decreasing=True, best=False)


def best_fit_decreasing(demand, capacity):
    return _pack(demand, capacity, decreasing=True, best=True)


HEURISTICS = {fn.__name__: fn for fn in (first_fit, best_fit, first_fit_decreasing, best_fit_decreasing)}


def lower_bound(demand, capacity):
    """Volume bound, using integer ceiling division in each dimension."""
    return int(((demand.sum(axis=0) + capacity - 1) // capacity).max())


def check(assign, demand, capacity):
    """Count used nodes only after validating one integral label per input job."""
    assign = np.asarray(assign)
    if assign.shape != (len(demand),) or assign.dtype.kind not in "iu" or (assign < 0).any():
        raise ValueError("missing or invalid node label")
    nodes, inverse = np.unique(assign, return_inverse=True)
    usage = np.zeros((len(nodes), len(capacity)), dtype=int)
    np.add.at(usage, inverse, demand)
    if np.any(usage > capacity):
        raise ValueError("placement exceeds node capacity")
    return len(nodes)
