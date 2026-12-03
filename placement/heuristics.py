"""Online / greedy 2-D (GPU, RAM) bin-packing heuristics.

All return a list `assign` with assign[j] = node index of job j.
"""
import numpy as np


def _pack(gpu, mem, G, M, order, rule):
    free_g, free_m = [], []
    assign = np.full(len(gpu), -1, dtype=int)
    for j in order:
        g, m = gpu[j], mem[j]
        best, best_score = -1, None
        for k in range(len(free_g)):
            if free_g[k] >= g and free_m[k] >= m:
                if rule == "first":
                    best = k
                    break
                # best fit: node with least normalised leftover capacity after placement
                score = (free_g[k] - g) / G + (free_m[k] - m) / M
                if best_score is None or score < best_score:
                    best, best_score = k, score
        if best == -1:
            free_g.append(G)
            free_m.append(M)
            best = len(free_g) - 1
        free_g[best] -= g
        free_m[best] -= m
        assign[j] = best
    return assign


def _size_key(gpu, mem, G, M):
    # decreasing by the dominant normalised resource, ties by the other one
    a, b = gpu / G, mem / M
    return np.lexsort((-(a + b), -np.maximum(a, b)))


def first_fit(gpu, mem, G, M):
    return _pack(gpu, mem, G, M, range(len(gpu)), "first")


def best_fit(gpu, mem, G, M):
    return _pack(gpu, mem, G, M, range(len(gpu)), "best")


def first_fit_decreasing(gpu, mem, G, M):
    return _pack(gpu, mem, G, M, _size_key(gpu, mem, G, M), "first")


def best_fit_decreasing(gpu, mem, G, M):
    return _pack(gpu, mem, G, M, _size_key(gpu, mem, G, M), "best")


HEURISTICS = {
    "first_fit": first_fit,
    "best_fit": best_fit,
    "first_fit_decreasing": first_fit_decreasing,
    "best_fit_decreasing": best_fit_decreasing,
}


def lower_bound(gpu, mem, G, M):
    """Volume bound: max over resources of ceil(total demand / capacity)."""
    return int(max(np.ceil(gpu.sum() / G), np.ceil(mem.sum() / M), 1 if len(gpu) else 0))


def check(assign, gpu, mem, G, M):
    """Verify every job is placed and no node exceeds GPU or RAM capacity. Returns #nodes used."""
    assert (assign >= 0).all(), "unplaced job"
    for k in np.unique(assign):
        on = assign == k
        assert gpu[on].sum() <= G, f"GPU overflow on node {k}"
        assert mem[on].sum() <= M, f"RAM overflow on node {k}"
    return len(np.unique(assign))
