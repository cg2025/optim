"""CP-SAT implementation of the placement model used in the solver budget study."""
from collections import Counter
import hashlib
import math
import time

import numpy as np
from ortools.sat.python import cp_model

from placement.heuristics import check, size_order

MI, MA = -(2**63), 2**63 - 1


def build(d,cap,K,lb,start):
    m=cp_model.CpModel()
    t,inv,cnt=np.unique(d,axis=0,return_inverse=True,return_counts=True)
    order=size_order(t,cap)
    groups=[np.flatnonzero(inv==i) for i in order]
    t=t[order];cnt=cnt[order];width=np.minimum(K,np.cumsum(cnt))
    y=[m.new_bool_var(f"y_{k}") for k in range(K)]; x={}
    for i,(dem,n,w) in enumerate(zip(t,cnt,width)):
        pos=dem>0
        bound=min(int(n),int((cap[pos]//dem[pos]).min()))
        for k in range(w):
            x[i,k]=m.new_int_var(0,bound,f"x_{i}_{k}")
        m.add(sum(x[i,k] for k in range(w))==int(n))
    m.minimize(sum(y))
    m.add(sum(y)>=lb)
    for k in range(K):
        for j in range(len(cap)):
            m.add(sum(int(t[i,j])*x[i,k] for i in range(len(t)) if k<width[i])<=int(cap[j])*y[k])
        if k+1<K: m.add(y[k]>=y[k+1])
    if start is not None:
        check(start,d,cap)
        labels={}
        for i,jobs in enumerate(groups):
            freq=np.bincount([labels.setdefault(int(start[j]),len(labels)) for j in jobs],minlength=width[i])
            if len(freq)!=width[i]:raise ValueError("invalid warm start")
            for k,v in enumerate(freq):m.add_hint(x[i,k],int(v))
        for k,v in enumerate(y):m.add_hint(v,int(k<len(labels)))
    return m,x,y,groups


def compare_models(m,p):
    """Compare domains, objective, every linear inequality and complete MIP hints by variable name."""
    proto=m.proto
    spec={v.name:tuple(v.domain) for v in proto.variables}
    ref={v.name:(int(v.lowBound),int(v.upBound)) for v in p.variables()}
    assert spec==ref and p.sense==1
    names=[v.name for v in proto.variables]
    def terms(a):return tuple(sorted((v.name,int(w)) for v,w in a.items() if w))
    assert proto.objective.scaling_factor==1 and proto.objective.offset==0
    assert tuple(sorted((names[i],int(w)) for i,w in zip(proto.objective.vars,proto.objective.coeffs)))==terms(p.objective)
    a,b=Counter(),Counter()
    for c in proto.constraints:
        z=c.linear
        a[(tuple(sorted((names[i],int(w)) for i,w in zip(z.vars,z.coeffs) if w)),tuple(z.domain))]+=1
    for c in p.constraints.values():
        rhs=int(-c.constant);bounds=(rhs,MA) if c.sense==1 else (MI,rhs) if c.sense==-1 else (rhs,rhs)
        b[(terms(c),bounds)]+=1
    assert a==b
    hints={names[i]:int(v) for i,v in zip(proto.solution_hint.vars,proto.solution_hint.values)}
    expected={v.name:int(v.varValue) for v in p.variables() if v.varValue is not None}
    assert hints==expected
    raw=repr((sorted(spec.items()),sorted(a.items()),terms(p.objective))).encode()
    return hashlib.sha256(raw).hexdigest()


def solve(d,cap,K,lb,start,limit,workers):
    # This function deliberately takes no reference optimum or reference solution.
    begin=time.perf_counter()
    m,x,y,groups=build(d,cap,K,lb,start)
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=workers
    solver.parameters.max_time_in_seconds=limit
    solver.parameters.relative_gap_limit=0
    solver.parameters.absolute_gap_limit=0
    solver.parameters.random_seed=0
    before_call=time.perf_counter()
    status=solver.solve(m)
    call_s=time.perf_counter()-before_call
    status=solver.status_name(status)
    if status not in ("OPTIMAL","FEASIBLE","UNKNOWN"):raise ValueError(f"unexpected CP-SAT status {status}")
    plan=None;nodes=None
    if status in ("OPTIMAL","FEASIBLE"):
        bins=[[] for _ in groups]
        active=[int(solver.value(v)) for v in y]
        for (i,k),v in x.items():
            n=int(solver.value(v))
            if n<0 or (n and not active[k]):raise ValueError("invalid active labels")
            bins[i].extend([k]*n)
        plan=np.empty(len(d),dtype=np.int64)
        for idx,ls in zip(groups,bins):
            if len(idx)!=len(ls):raise ValueError("demand coverage mismatch")
            plan[idx]=ls
        nodes=check(plan,d,cap)
        if nodes!=sum(active) or nodes!=solver.objective_value: raise ValueError("inconsistent objective")
    wall=time.perf_counter()-begin
    raw_bound=float(solver.best_objective_bound)
    lb_used=max(lb,math.ceil(raw_bound-1e-6))
    if not math.isfinite(raw_bound) or lb_used>(nodes if nodes is not None else K):raise ValueError("bound exceeds checked feasible count")
    if status=="OPTIMAL" and (nodes is None or nodes!=math.ceil(raw_bound-1e-6)):raise ValueError("no zero-gap CP-SAT proof")
    return m,plan,dict(status=status,solver_nodes=nodes,solver_bound=raw_bound,proven_bound=lb_used,
               time_s=wall,solver_call_s=call_s,optimizer_s=solver.wall_time,n_vars=len(x)+len(y),
               n_cons=len(m.proto.constraints),hint_values=len(m.proto.solution_hint.vars),
               branches=solver.num_branches,conflicts=solver.num_conflicts)
