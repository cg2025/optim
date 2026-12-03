"""
ILP for GPU- and RAM-aware job placement.

The goal is to assign every job to a node while minimizing the
total number of nodes used. Each node has a GPU limit and a RAM
limit, so both resources need to be considered when placing jobs.

We formulate this as a 2D vector bin-packing problem.

Sets:
    j = 1, ..., n       Jobs
    k = 1, ..., K       Candidate nodes
                        (K is the best heuristic's node count)

Variables:
    x_jk = 1 if job j is assigned to node k, else 0
    y_k  = 1 if node k is used, else 0

Objective:
    Minimize the number of active nodes.

Constraints:
    Each job must be assigned to exactly one node.
    Total GPU usage on a node cannot exceed its capacity.
    Total RAM usage on a node cannot exceed its capacity.
    A job can only be assigned to an active node.
    Nodes are used in order to avoid equivalent solutions.
    Job j can only be assigned to one of the first j nodes.
    The number of active nodes must be at least the volume lower bound.
"""

import time

import highspy
import numpy as np
import pulp


class _HiGHSWarm(pulp.HiGHS):
    """Extend the PuLP HiGHS interface to pass an initial solution to the solver."""

    def callSolver(self, lp):
        vs = lp.variables()
        if any(v.varValue is not None for v in vs):
            sol = highspy.HighsSolution()
            sol.col_value = [float(v.varValue or 0.0) for v in vs]
            sol.value_valid = True
            lp.solverModel.setSolution(sol)
        lp.solverModel.run()


def solve_ilp(gpu, mem, G, M, K, lb, time_limit=60, threads=4, msg=False, warm_assign=None):
    """
    Find a minimum-node placement using an ILP.

    Args:
        gpu: GPU demand for each job.
        mem: RAM demand for each job.
        G: GPU capacity of each node.
        M: RAM capacity of each node.
        K: Maximum number of candidate nodes.
        lb: Lower bound on the number of nodes required.
        time_limit: Maximum solver runtime in seconds.
        threads: Number of solver threads.
        msg: Whether to print solver output.
        warm_assign: Optional placement from a heuristic to use as
                     an initial solution.

    Returns the job-to-node assignment, number of nodes used,
    solver status, lower bound, runtime, and model size.
    """
    n = len(gpu)

    # Put larger jobs first. This also makes the symmetry-breaking
    # constraints more useful.
    order = np.lexsort((-mem / M, -gpu / G))
    g, m = gpu[order], mem[order]
    K = min(K, n)

    prob = pulp.LpProblem("gpu_ram_placement", pulp.LpMinimize)

    # y[k] indicates whether node k is used.
    y = [pulp.LpVariable(f"y_{k}", cat="Binary") for k in range(K)]

    # x[j,k] indicates whether job j is assigned to node k.
    # Job j only considers the first j+1 nodes to reduce symmetry.
    x = {
        (j, k): pulp.LpVariable(f"x_{j}_{k}", cat="Binary")
        for j in range(n)
        for k in range(min(j + 1, K))
    }

    # Minimize the number of nodes that are switched on.
    prob += pulp.lpSum(y)

    # Every job must be assigned exactly once.
    for j in range(n):
        prob += pulp.lpSum(
            x[j, k] for k in range(min(j + 1, K))
        ) == 1

    for k in range(K):
        # Only jobs j >= k can be assigned to node k.
        on_k = [j for j in range(k, n)]

        # Keep both resource requirements within the node's capacity.
        prob += pulp.lpSum(
            int(g[j]) * x[j, k] for j in on_k
        ) <= int(G) * y[k]

        prob += pulp.lpSum(
            int(m[j]) * x[j, k] for j in on_k
        ) <= int(M) * y[k]

        # Jobs cannot be assigned to nodes that are switched off.
        for j in on_k:
            prob += x[j, k] <= y[k]

        # Use lower-indexed nodes before opening additional ones.
        if k + 1 < K:
            prob += y[k] >= y[k + 1]

    # The solution cannot use fewer nodes than the volume lower bound.
    prob += pulp.lpSum(y) >= lb

    if warm_assign is not None:
        # Rename the heuristic's nodes based on the first job assigned
        # to each one. This keeps the initial solution consistent with
        # the symmetry-breaking constraints.
        relabel = {}
        for j in range(n):
            relabel.setdefault(warm_assign[order[j]], len(relabel))

        if len(relabel) <= K:
            for (j, k), v in x.items():
                v.setInitialValue(
                    1 if relabel[warm_assign[order[j]]] == k else 0
                )

            for k in range(K):
                y[k].setInitialValue(1 if k < len(relabel) else 0)

    solver = _HiGHSWarm(msg=msg, timeLimit=time_limit, threads=threads)

    # Solve and keep track of the actual wall-clock runtime.
    t0 = time.perf_counter()
    prob.solve(solver)
    wall = time.perf_counter() - t0

    # Get the final solver status.
    h = prob.solverModel
    ms = h.getModelStatus()

    status = {
        highspy.HighsModelStatus.kOptimal: "Optimal",
        highspy.HighsModelStatus.kTimeLimit: "TimeLimit",
    }.get(ms, h.modelStatusToString(ms))

    # Convert the solution back to the original job order.
    assign = np.full(n, -1, dtype=int)
    for (j, k), v in x.items():
        if v.value() is not None and v.value() > 0.5:
            assign[order[j]] = k

    # Only report a node count if every job received an assignment.
    obj = (
        int(round(sum(v.value() or 0 for v in y)))
        if (assign >= 0).all()
        else None
    )

    # Use HiGHS' best proven lower bound, but never go below
    # the volume lower bound calculated before solving.
    bound = max(
        lb,
        int(np.ceil(h.getInfo().mip_dual_bound - 1e-6))
    )

    # If optimality was proven, the objective is also the lower bound.
    if obj is not None and status == "Optimal":
        bound = obj

    return {
        "assign": assign,
        "nodes": obj,
        "status": status,
        "bound": bound,
        "time_s": wall,
        "n_vars": len(x) + len(y),
        "n_cons": len(prob.constraints),
    }
