"""Pattern ILP for repeated 2- and 4-GPU placements.

A column is a feasible multiset of jobs on one node. A restricted pattern ILP
gives a feasible upper bound. Only a bound valid for the entire catalogue may
certify it. Integer dual weights make the pricing certificate check exact.
"""
from collections import Counter
import math
import time

import highspy as hs
import numpy as np

from .heuristics import check, lower_bound
from .ilp import solve_ilp


def catalogue(types, capacity, max_gpu=4):
    t = np.asarray(types).tolist()
    G, M, C = map(int, capacity)
    if G > max_gpu:
        raise ValueError("capacity exceeds configured catalogue limit")
    rows = []
    def visit(prefix, lo, g, m, c):
        for i in range(lo, len(t)):
            u, v, w = t[i]
            if u <= g and v <= m and w <= c:
                pat = (*prefix, i)
                rows.append(pat + (len(t),) * (G - len(pat)))
                if g > u:
                    visit(pat, i, g-u, m-v, c-w)
    visit((), 0, G, M, C)
    return np.asarray(rows, dtype=np.int32)


def _counts_for_placement(inv, a):
    if len(a) == 0:
        return Counter()
    order = np.argsort(a, kind="stable")
    bins = np.split(inv[order], np.flatnonzero(np.diff(a[order]))+1)
    return Counter(tuple(sorted(b.tolist())) for b in bins)


def _columns(h, pats):
    ix, val, starts = [], [], []
    for p in pats:
        starts.append(len(ix))
        for i, count in Counter(p).items():
            ix.append(i)
            val.append(count)
    n = len(pats)
    status = h.addCols(n, np.ones(n), np.zeros(n), np.full(n, hs.kHighsInf),
                       len(ix), starts, ix, val)
    if status != hs.HighsStatus.kOk:
        raise RuntimeError("invalid pattern columns")


def _highs():
    h = hs.Highs()
    for k,v in [('output_flag',False),('threads',1),('mip_rel_gap',0.),('mip_abs_gap',0.)]:
        h.setOptionValue(k, v)
    return h


def _master(pats, counts):
    h = _highs()
    h.addRows(len(counts), counts, counts, 0, [], [], [])
    _columns(h, pats)
    return h


def _scores(arr, weights):
    w = np.append(weights, 0)
    score = w[arr[:,0]]
    for j in range(1, arr.shape[1]):
        score += w[arr[:,j]]
    return score


def dual_bound(counts, integer_weights, max_weight):
    # Every feasible bin has weight <= max_weight. Sum over occupied bins.
    return (-(-int(counts @ integer_weights) // max_weight)) if max_weight > 0 else 0


def _expand(pats, amounts, inv):
    by_type = [iter(np.flatnonzero(inv == i)) for i in range(int(inv.max())+1)]
    a = np.full(len(inv), -1, dtype=int)
    k = 0
    for p, num in zip(pats, amounts):
        for _ in range(int(num)):
            for i in p:
                a[next(by_type[i])] = k
            k += 1
    return a


def _mip(pats, counts, start, seconds, goal):
    h = _master(pats, counts)
    cols = np.arange(len(pats), dtype=np.int32)
    h.changeColsIntegrality(len(cols), cols, np.ones(len(cols), dtype=np.uint8))
    if h.setSolution(len(cols), cols, np.asarray(start,dtype=float)) != hs.HighsStatus.kOk:
        raise RuntimeError("invalid pattern start")
    h.setOptionValue('objective_target', float(goal))
    h.setOptionValue('time_limit', max(.001, seconds))
    h.run()
    info = h.getInfo()
    if info.primal_solution_status != hs.SolutionStatus.kSolutionStatusFeasible:
        return None, info.mip_dual_bound
    values = np.asarray(h.getSolution().col_value)
    if (values < -1e-6).any() or not np.allclose(values, np.rint(values), atol=1e-6, rtol=0):
        raise RuntimeError("noninteger pattern incumbent")
    return np.rint(values).astype(int), info.mip_dual_bound


def solve_patterns(d, cap, start, seconds, witness=None, pattern_gpu_limit=4):
    begin = time.perf_counter()
    if witness is None:
        witness = {}
    types, inv, counts = np.unique(d, axis=0, return_inverse=True, return_counts=True)
    ub = check(start, d, cap)
    lb = lower_bound(d, cap)
    if lb == ub:
        return start, lb, 'volume', 0
    if cap[0] > 4:
        # Target the volume bound by spreading large GPU jobs first, then CPU.
        a = balanced(d, cap, lb)
        if a is not None and check(a, d, cap) == lb:
            return a, lb, 'balanced_volume', 0
        if cap[0] > pattern_gpu_limit:
            sol = solve_ilp(d, cap, ub, lb, time_limit=seconds, warm_assign=start)
            return (start if sol['assign'] is None else sol['assign']), sol['bound'], 'assignment_ilp', 1
    # A <=2 GPU node can pair at most two one-GPU jobs. Relax RAM or CPU,
    # match the largest remaining job with the smallest, and bound the pairs.
    if cap[0] == 2:
        for r in (1, 2):
            req = np.sort(d[d[:,0] == 1, r])
            i, j, pairs = 0, len(req)-1, 0
            while i < j:
                if req[i]+req[j] <= cap[r]:
                    pairs += 1
                    i += 1
                j -= 1
            lb = max(lb, len(d)-pairs)
        if lb == ub:
            return start, lb, 'pair_bound', 0

    cat = catalogue(types, cap, max_gpu=pattern_gpu_limit)
    seed = _counts_for_placement(inv, start)
    pats = list(dict.fromkeys([*( (i,) for i in range(len(types)) ), *seed]))
    seen = set(pats)
    lp = _master(pats, counts)
    first = np.r_[0, np.flatnonzero(np.diff(cat[:,0]))+1]
    end = np.r_[first[1:], len(cat)]
    price_calls = 0
    while True:
        lp.run()
        if lp.getModelStatus() != hs.HighsModelStatus.kOptimal:
            raise RuntimeError("pattern LP did not solve")
        # Round weights to integers and reprice EVERY feasible pattern. The
        # ratio is a valid global lower bound even with inexact LP duals.
        w = np.rint(np.asarray(lp.getSolution().row_dual)*1_000_000).astype(np.int64)
        scores = _scores(cat, w)
        price_calls += 1
        price_lb = dual_bound(counts, w, int(scores.max()))
        if price_lb > lb:
            lb = price_lb
            witness["weights"] = w.tolist()
        if lb == ub:
            return start, lb, 'pattern_dual', price_calls
        if lb > ub:
            raise RuntimeError("bound larger than checked solution")
        # Add the most violated pattern starting at each demand type.
        added = []
        for left, right in zip(first,end):
            ix = left+scores[left:right].argmax()
            if scores[ix] <= 1_000_002:
                continue
            p = tuple(int(i) for i in cat[ix] if i < len(types))
            if p not in seen:
                seen.add(p)
                added.append(p)
        if not added:
            break
        pats.extend(added)
        _columns(lp, added)
    # Keep the integral part of the LP solution; often only a few jobs
    # remain. An integer placement at the global bound certifies the whole case.
    floor = np.floor(np.maximum(0.,np.asarray(lp.getSolution().col_value)) + 1e-7).astype(int)
    left = counts.copy()
    for p, n in zip(pats, floor):
        if n:
            for i in p:
                left[i] -= n
    if (left < 0).any():
        raise RuntimeError("invalid LP floor")
    if left.sum():
        # Every feasible residual pattern is a complete-catalogue pattern.
        # Limit each pattern to available residual multiplicities.
        ok = np.ones(len(cat), dtype=bool)
        padded = np.append(left, 10)
        same = np.ones(len(cat), dtype=int)
        for j in range(cat.shape[1]):
            if j:
                same = np.where(cat[:,j] == cat[:,j-1], same+1, 1)
            ok &= padded[cat[:,j]] >= same
        residual = [tuple(int(i) for i in p if i<len(types)) for p in cat[ok]]
        rstart = [left[p[0]] if len(p)==1 else 0 for p in residual]
        amt, _ = _mip(residual,left,rstart,min(1.,seconds/10),max(0,lb-floor.sum()))
        if amt is not None:
            assignment = _expand(pats+residual, np.r_[floor,amt], inv)
            k = check(assignment,d,cap)
            if k < ub:
                start, ub = assignment, k
    else:
        start = _expand(pats, floor, inv)
        ub = check(start,d,cap)
    if ub == lb:
        return start, lb, 'pattern_ilp', price_calls
    # Recombine all priced columns before loading the larger full model.
    seed = _counts_for_placement(inv,start)
    restricted = list(dict.fromkeys([*pats,*seed]))
    amt, _ = _mip(restricted, counts, [seed[p] for p in restricted], min(3.,seconds/8),lb)
    if amt is not None:
        a = _expand(restricted,amt,inv)
        k = check(a,d,cap)
        if k <= ub:
            start, ub = a, k
    if ub == lb:
        return start, lb, 'pattern_ilp', price_calls
    # Escalate to the unrestricted catalogue if the small repair left a gap.
    # Only this final MIP's dual bound is global.
    allp = [tuple(int(i) for i in p if i<len(types)) for p in cat]
    seed = _counts_for_placement(inv,start)
    amt, bd = _mip(allp, counts, [seed[p] for p in allp],
                   max(.001,seconds-(time.perf_counter()-begin)),lb)
    if amt is not None:
        a = _expand(allp,amt,inv)
        if check(a,d,cap) <= ub:
            start = a
    if math.isfinite(bd):
        lb = max(lb, math.ceil(bd-1e-6))
    return start, lb, 'full_pattern_ilp', price_calls


def balanced(d, cap, K):
    import heapq
    g,m,c = map(int,cap)
    bins = [(-g,-c,-m,k) for k in range(K)]
    a = np.empty(len(d),dtype=int)
    for j in np.lexsort((-d[:,1],-d[:,2],-d[:,0])):
        u,v,w = map(int,d[j])
        skip = []
        while bins:
            x,y,z,k = heapq.heappop(bins)
            if -x>=u and -y>=w and -z>=v:
                break
            skip.append((x,y,z,k))
        else:
            return None
        a[j]=k
        heapq.heappush(bins,(x+u,y+w,z+v,k))
        for b in skip:
            heapq.heappush(bins,b)
    return a
