# Stage 1 working notes

Experiment log for the [Final Stage 1 Results](../final-stage-1-results.md).

| Experiment | Working note |
|---|---|
| Matched workloads | Reused the 120 OpenB batches and 48 snapshots. Matched the ordered job IDs, node capacities, model and greedy start across solvers. |
| HiGHS and CP-SAT | Ran each solver at eight and 30 seconds. More time saved nodes on four batches with HiGHS and two with CP-SAT. All four settings proved all 48 snapshots. |
| Gurobi | Ran the same eight- and 30-second comparison. Tested the two-minute budget on all workloads. The final ten-minute test covered the one batch still above the minimum at 30 seconds. |
| Timing | Count regular startup, model construction, search and verification. Keep unsuccessful launches in a separate reliability table. Rerun the same case and budget when no optimizer result came back. Retain genuine optimizer timeouts. |
| Figures | Straight lines connect nondominated points. The batch and snapshot plots have separate axes and no zoom inset. The initial completed-attempt figure shows 117 matched batches while three missing short-budget timings are remeasured. |

The short-budget reruns restored all 120 matched batches. At 30 seconds Gurobi placed 119 at the minimum, HiGHS 116 and CP-SAT 110. Gurobi used 115 machines on the remaining V100M16 batch of 400 requested jobs. A separate certificate gives a 114-machine minimum. We moved that batch earlier in the two- and ten-minute runs to test whether more time closes the one-node gap.

The two-minute Gurobi search returned a verified 114-machine placement on V100M16/sample_n400_s1. It used 115 at eight and 30 seconds. Its lower bound at the two-minute search deadline was 111, so the placement reached the separately certified minimum without an in-run proof.

The full two-minute comparison covers all 168 workloads. Only the one outstanding batch gets ten minutes, so it is shown separately from the frontier.

The targeted ten-minute search returned 114 machines and a lower bound of 111. Both numbers matched the two-minute run. No work was added at ten minutes on any other case.

To finish the requested two-minute frontier sooner, three remaining hard batches ran side by side with the regular worker. Each solver still used one worker, the same jobs, start and search cap. The two-minute timings include the observed shared CPU load. All ten-minute work remained confined to the one named batch.

Verified 2,184 full-cohort placements across 13 strategies and the separate ten-minute placement. Gurobi reached 120/120 batch minima at two minutes, proving 110 during the run. The sole ten-minute test used 114 nodes. Gurobi’s ten-minute lower bound was still 111. The independent certificate proves 114. Normal startup and genuine search timeouts are included. The saved reliability table covers 24 stalled launches across the full-cohort Gurobi limits.

## Report cleanup

Consolidated the solver results in Sections 5 and 6 of the final report. Kept the median-time frontier and the Gurobi budget figure. The underlying timing measurements are unchanged.
