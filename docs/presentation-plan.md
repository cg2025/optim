# Presentation plan: assumptions, research questions, and what we leave out

**The problem.** A set of GPU jobs has to run at the same time. Each job asks for some GPUs, CPU cores and RAM, and must run on a single machine. Our goal is to place the jobs on as few identical machines as possible without going over any machine's GPU, CPU or RAM capacity.

**Scope decisions:**
- No cross-trace results.
- Sampled batches are capped at 400 jobs. Phase 1 uses 25–400 jobs; Phase 2 uses 100, 200 and 400.
- Each simulated cluster uses one machine type.
- All jobs in a workload must be placed together, and no job leaves.

## 1. Assumptions

| # | Assumption | Why it's reasonable | What it makes easier |
|---|---|---|---|
| 1 | **Each job gets whole GPUs.** A request for part of a GPU (44% of GPU jobs, 0.56 of a GPU on average) counts as one full GPU. | Matches an "exclusive GPU" policy, which is the default in Kubernetes and Slurm. It's conservative: a placement is never over capacity, though it may use more machines than strictly needed. On V100M16 and P100 machines CPU is the scarce resource, so rounding barely changes those results. | Each machine stays a single container. With GPU sharing, every GPU becomes a smaller container inside the machine (a 0.6 job and a 0.5 job can't share one GPU), which is a two-level packing problem. |
| 2 | **All machines in a run are identical.** We use one GPU model's most common configuration, e.g. 4 GPUs, 32 cores and 128 GiB for V100M16. | Separates the effect of machine shape from everything else, and is the standard bin-packing setup. The real cluster mixes 15 configurations, so our machine counts describe a hypothetical cluster of one type. | One objective: minimize machines. Mixed machines would need a cost for each type and a different model. |
| 3 | **Each job runs on exactly one machine.** | True for these jobs: 99% need one GPU, and multi-GPU jobs ask for all their GPUs on one machine. | Simple assignment variables. Jobs never need to be split. |
| 4 | **All jobs in a workload are placed together and never leave.** In Phase 1 every job is known up front (equivalently, the whole cluster is repacked at that moment). In Phase 2 jobs arrive one at a time but still never leave, and machines are opened whenever a job doesn't fit, never capped. | Holds exactly for snapshots: every job in a snapshot is still running at that moment, so none has left. Phase 2's real-order replay uses only those jobs, not the jobs that came and went before. Batches are synthetic (see row 9). | One static optimization problem with a minimum we can prove, which gives Phase 2 a fixed benchmark. |
| 5 | **We use requested resources, not actual usage.** | Schedulers reserve what a job asks for. | No usage modeling needed. |
| 6 | **Job outcome is ignored.** Failed and pending jobs keep their requests. | Placement happens before anyone knows whether a job will fail. | No data-cleaning rules needed. |
| 7 | **Jobs too big for an empty machine of the chosen type are dropped.** This removes 0–6% of jobs depending on type. | Those jobs can't run on that machine type at all. | Every workload is guaranteed to have a valid placement. |
| 8 | **Priorities and job classes are ignored.** | This job list has no GPU-type requirements, and priorities would be a different objective. | One objective. |
| 9 | **Sampled batches are synthetic bursts of 25–400 jobs**, drawn at random from the trace's 7,064 GPU jobs. | They keep the trace's real mix of job shapes and let us vary problem size. They are not moments in the cluster's history: 95% of the trace's jobs arrive in its last 32 days, so the middle 90% of a batch's jobs arrived over about 30 days, while the median job runs 9 minutes. At most 11 of 400 (median 6) were ever running at the same time. We describe them as "a hypothetical burst of requests". | Problem sizes beyond the real snapshots (40–53 jobs), plus 100 independent draws per size. At 400 jobs, two draws share only about 6% of their jobs. |

### Workloads

Medians over workloads; sizes are after dropping jobs too big for the machine type (P100 drops the most). From [results/phase-2/summary/workloads.csv](../results/phase-2/summary/workloads.csv).

| Workload | Count per machine type | Jobs (V100M16 / P100 / G2) | Middle 90% of arrivals span | Median job runs | Jobs ever running together |
|---|---|---|---|---|---|
| Peak snapshots | 24 | 43 / 43 / 44.5 (range 38–53) | 114 days | 22 days (21% under 2 h) | all of them |
| Other snapshots | 96 | 36.5 / 36 / 37 (range 28–50) | 117 days | 30 days (10% under 2 h) | all of them |
| Batches of 100 | 100 | 99 / 94 / 100 | 30 days | 9 min (91% under 2 h) | median 3, max 6 |
| Batches of 200 | 100 | 198.5 / 188 / 200 | 31 days | 9 min | median 4, max 7 |
| Batches of 400 | 100 | 397 / 376 / 400 | 31 days | 9 min | median 6, max 11 |

- **Snapshots** are the jobs running at one moment, so they mostly catch long-running jobs. A peak snapshot is about 12 jobs older than 30 days plus about 20 that arrived within the past week (38% in the last 24 hours). The long span of arrival times comes from those old jobs, which are still running.
- **Batches** treat a month of mostly short jobs as one burst: a stress test, not a real moment.

## 2. Research questions

### RQ1: When does optimal placement use fewer machines than simple greedy rules?

**Evidence**
- **Greedy vs optimal across 7 GPU models.** The share of batches where each greedy rule reaches the proven minimum. This covers 600 batches of 25–400 jobs per model, all 4,200 minima proven, from [results/stage-1-capped/cases.csv](../results/stage-1-capped/cases.csv).

  | Machine type | First-Fit | Best-Fit | First-Fit Decreasing | Best-Fit Decreasing |
  |---|---|---|---|---|
  | V100M16 | 11.7% | 11.8% | 10.5% | 10.7% |
  | P100 | 19.3% | 27.3% | 100% | 100% |
  | G2 | 98.7% | 98.7% | 53.8% | 53.8% |
  | V100M32 | 99.2% | 99.2% | 57.7% | 57.7% |
  | G3 | 100% | 100% | 89.5% | 89.5% |
  | T4, A10 | 100% | 100% | 100% | 100% |

  On V100M16, First-Fit's extra machines grow with batch size: 0.5 at 25 jobs, 1.8 at 100 and 6.4 at 400.
- **Real snapshots (120 timestamps × 7 models).**
  - Optimization beat First-Fit at 17 of 24 busy peaks and 57 of 96 other timestamps on V100M16, and at 6 of 24 and 3 of 96 on P100.
  - On the other five models it never beat First-Fit.
  - All 840 minima are proven.
- **Why: total demand compared with each machine type's capacity.** The most-used resource is scaled to 1.0.

  | Machine type | GPU | RAM | CPU |
  |---|---|---|---|
  | G2, G3, T4, A10, V100M32 | **1.0** | 0.03–0.68 | 0.07–0.74 |
  | P100 | 0.97 | 0.49 | **1.0** |
  | V100M16 | 0.90 | 0.91 | **1.0** |

- **The CPU limit matters** (one setup sentence). Adding CPU raised the minimum on 5 V100M16 snapshots from 13.2 to 16.6 machines on average.

**Slide content**
1. **Eight real jobs on three machine types** (worked example).

   | Job | GPU | CPU cores | RAM (GiB) |
   |---|---|---|---|
   | A | 1 | 3.2 | 5.5 |
   | B | 1 | 4.2 | 10.4 |
   | C | 1 | 15.7 | 57 |
   | D | 1 | 12.0 | 15 |
   | E | 1 | 11.3 | 48 |
   | F | 1 | 16.0 | 32 |
   | G | 1 | 11.9 | 46 |
   | H | 1 | 15.7 | 57 |
   | **Total** | **8** | **89.9** | **271** |

   - **G2** (8 GPUs, 96 cores, 384 GiB): everything fits on 1 machine with any rule.
   - **V100M16** (4 GPUs, 32 cores, 128 GiB):
     - First-Fit uses 4 machines.
     - The optimum is 3: {C, F}, {B, E, H}, {A, D, G}. CPU is nearly full on every machine while 4 of the 12 GPUs sit unused.
   - **P100** (2 GPUs, 16 cores, 120 GiB):
     - First-Fit uses 7, because it puts the two small jobs A and B on the same machine.
     - Sorting jobs largest first (First-Fit Decreasing) fixes this and reaches the optimum of 6.
2. **Results figure.** The 7-model table above (as a heatmap) next to the demand-vs-capacity table.
3. **Takeaway.** Optimization pays off only when a second resource (CPU or RAM) competes with GPU. When GPU alone is the limit, First-Fit is already optimal.

### RQ2: What does an optimal answer cost in computing time?

**Evidence: speed vs quality on 120 batches (25–400 jobs, 4 GPU models)**

| Method | Median time | Extra machines per batch (mean) | Batches at the minimum |
|---|---|---|---|
| First-Fit | 0.23 ms | 1.00 | 73 / 120 |
| Best-Fit | 0.38 ms | 0.85 | 76 / 120 |
| Best of 4 greedy rules | 1.2 ms | 0.49 | 95 / 120 |
| HiGHS ILP (30 s limit) | 21 ms | 0.03 | 116 / 120 |
| Gurobi ILP (2 min limit) | 50 ms | 0 | 120 / 120 |

- **Averages are much higher than medians.** HiGHS averages 2.0 s and Gurobi 10.2 s, because a few hard V100M16 batches dominate the total.
- **Snapshots are easy.** On 48 snapshots every solver reached the minimum in all 48, with HiGHS taking about 10 ms.
- **How precise these times are.** Each solver was timed once per workload, and Gurobi's times include about 25 ms of fixed overhead from starting a separate program. On snapshots, which every solver proves instantly, Gurobi takes 37 ms against HiGHS's 10 ms. So we report orders of magnitude (under 1 ms, tens of ms, seconds) and don't rank Gurobi or CBC by speed. Optionally, rerun the greedy and HiGHS timings with the Phase 2 timing module on the M5, so both phases are timed the same way on the same machine.
- **Formulation matters more than solver choice** (possible extra point). Some 100-job V100M16 batches take HiGHS 10–19 s with the standard assignment model. The pattern model proves every minimum for 25–400 jobs in at most 1.1 s.

**Slide content**
- **Figure:** the batch panel of the speed-vs-quality figure.
- **Bullets:**
  - Greedy rules take under a millisecond. The ILP is about 100 times slower in a typical case and much slower in the hardest ones.
  - Running all four greedy rules and keeping the best result recovers half the gap for about 1 ms.
  - HiGHS (free) is fastest in a typical case; Gurobi finds the best placements.

### RQ3: What does not knowing future jobs cost, and how much does waiting help? (Phase 2)

**Setup common to E1 and E2**
- **Machine types:** V100M16 and P100 (where optimization mattered in Phase 1), with G2 as a control.
- **Workloads:** all 120 snapshots, plus 100 batches each of 100, 200 and 400 jobs, per machine type.
- **Orders:** snapshots in the real (trace) order and in random orders; batches in random orders only, since they have no real order. Both experiments draw random orders from the same per-workload sequence, so E2's orders are the first ones E1 uses.
- **Measure:** extra machines over the proven offline minimum from Phase 1.
- **Machines are never capped:** a new machine opens whenever a job doesn't fit. Jobs never move or leave.
- **Check:** E2 with k = 1 is E1's First-Fit, and the two codebases agree on all 6,660 such runs.

**E1: Arrival order.** Jobs arrive one at a time and are placed immediately with First-Fit or Best-Fit. 500 random orders per workload, plus largest first (First-Fit Decreasing, the best-known offline order) and, for snapshots, the trace order. From [results/phase-2/summary/e1_arrival_order.csv](../results/phase-2/summary/e1_arrival_order.csv).

| First-Fit, random orders | V100M16 | P100 | G2 |
|---|---|---|---|
| Batches of 100: extra machines (minimum) | 1.69 (29.2) | 1.92 (53.3) | 0.01 (13.6) |
| Batches of 400: extra machines (minimum) | 6.32 (114.5) | 4.55 (208.9) | 0.05 (52.7) |
| Batches of 400: worst of 500 orders (mean over batches) | 9.2 | 13.0 | 0.5 |
| Batches of 400: largest-first order | 13.66 | 0 | 2.54 |
| Peak snapshots: extra machines (minimum) | 0.59 (14.3) | 0.28 (31.6) | 0.01 (7.0) |

- **V100M16:** online placement costs about 5.5–6% extra machines at every batch size. No order rescues it: largest first is twice as bad, and Best-Fit is no better than First-Fit.
- **P100:** order matters a lot. Largest first reaches the minimum every time, and Best-Fit beats First-Fit (3.52 vs 4.55 extra at 400 jobs).
- **G2:** order barely matters (control).
- **Real order vs random orders** (snapshots, sign test, [e1_trace_order.csv](../results/phase-2/summary/e1_trace_order.csv)):
  - P100: the real order is better than an average random order in 90 of 96 other snapshots and 18 of 24 peaks (p < 0.05).
  - V100M16: no consistent effect (10 better, 13 worse on peaks; p = 0.68).
  - G2: no meaningful difference.
  - Real arrivals come in runs of similar jobs: the next job has the same shape as the previous one 29% of the time, against 9.5% if the order were random.

**E2: Wait, then place.** Collect k arriving jobs, then place them together on top of the machines already in use.
- **Buffer sizes:** k = 1 (E1's First-Fit), 5, 10, 25, 50. Waiting for every job is the offline problem, so that end point comes from Phase 1 (its FFD result and the proven minimum), not a new run.
- **Placing a group:**
  - ffd: sort the group largest first and use First-Fit.
  - ilp: a small ILP solved with HiGHS (10 s limit per group) that opens as few new machines as possible, using the leftover space on open machines. It starts from the ffd placement and is only called when ffd might not be optimal for the group.
- **Orders:** 10 random orders plus the trace order per snapshot; 3 random orders per batch. Variation between batches is larger than between orders, so more batches beat more orders.

From [results/phase-2/summary/e2_buffering.csv](../results/phase-2/summary/e2_buffering.csv). "Gap closed" is the share of First-Fit's extra machines that waiting removes.

| Extra machines (gap closed) | Wait for | 100 jobs | 200 jobs | 400 jobs |
|---|---|---|---|---|
| V100M16, First-Fit | 1 | 1.66 | 3.30 | 6.29 |
| V100M16, ilp | 25 | 1.01 (39%) | 2.32 (30%) | 4.90 (22%) |
| V100M16, ilp | 50 | 0.41 (75%) | 1.18 (64%) | 2.72 (57%) |
| V100M16, ffd | 50 | 3.05 (−84%) | 6.23 (−89%) | 12.44 (−98%) |
| P100, First-Fit | 1 | 1.75 | 3.05 | 4.55 |
| P100, ffd = ilp | 50 | 0.24 (86%) | 0.96 (69%) | 1.81 (60%) |
| G2, First-Fit | 1 | 0.01 | 0.05 | 0.04 |
| G2, ilp | 50 | 0.11 | 0.46 | 0.81 |

Standard errors are 0.04–0.23 machines. E2's First-Fit rows average 3 orders per batch, so they differ slightly from E1's 500-order averages.

- **Snapshots:** most have 50 or fewer jobs, so k = 50 is the offline problem and reaches the minimum. V100M16 peaks with ilp at k = 25: 0.34 extra (67% at the minimum) vs 0.58 for First-Fit (43%). P100 peaks: 0.29 → 0.01 at k = 25 with either method.
- **Waiting helps less as batches grow,** because a fixed k is a smaller share of the batch.
- **V100M16 needs the ILP.** Sorting each group largest first is worse than not waiting at all.
- **P100 doesn't need the ILP.** Sorting each group is enough.
- **G2: waiting slightly hurts** (under 1 machine out of 53). Largest-first placement is G2's weak spot, and the ILP keeps it unless it saves a machine in that group.
- **The ILP is myopic.** Each group is placed optimally given what's already there, but the objective counts only new machines and ignores whether the leftover space suits later jobs. At small k this can be slightly worse than First-Fit (V100M16, 400 jobs, k = 10: 6.73 vs 6.29).
- **Time limit:** 932 of 143,573 batch group solves (840 of them V100M16 at k = 50) and 9 of 25,765 snapshot solves hit the 10 s limit, so those results are slightly pessimistic.

**Waiting time vs computing time.** Mean wait per job, converted with the trace's arrival rate ([waiting.csv](../results/phase-2/buffering/waiting.csv)), against computing time per decision: minimum of 15 repeated samples on the M5 ([latency.csv](../results/phase-2/summary/latency.csv)); calls over 5 s were timed once.

| Wait for | Mean wait per job | Computing per decision (V100M16, 400 jobs) |
|---|---|---|
| 1 | 0 | First-Fit 0.002 ms, Best-Fit 0.004 ms per arrival |
| 5 | 0.15 h | ffd 0.02 ms, ilp 0.9 ms per group |
| 10 | 0.37 h | ffd 0.03 ms, ilp 4 ms |
| 25 | 1.09 h | ffd 0.07 ms, ilp 0.17 s |
| 50 | 2.34 h | ffd 0.14 ms, ilp about 3 s |

- Computing time is negligible next to waiting, even for the ILP: seconds against hours.
- Waiting is the real cost: the median job runs 9 minutes and 75% run under 33 minutes.

**Slide content (planned)**
1. **E1 figure:** the spread of machines used over random orders, with markers for the real order and largest first (V100M16 and P100).
2. **E2 figure:** extra machines against mean waiting time as k grows, for ffd and ilp, by batch size.

## 3. Phase 1 results we will not present

| Result | Why we leave it out | Problems that make it unusable as is |
|---|---|---|
| Cross-trace comparison (Marconi100, PAI 2020, Helios) | Outside our research questions | The traces use different rules: PAI models fractional GPU sharing and Helios ignores RAM. The code that prepared them and the raw outputs aren't in the repo, so we can't check or rerun it. |
| Batches of 800–6,400 jobs, including the headline "98 machines saved at 6,400 jobs" | Batches are capped at 400 | Batches are drawn from only 7,064 jobs, so large draws overlap: two 6,400-job draws share 90% of their jobs, and two 3,200-job draws share 45%. The "100 draws" at those sizes are close to copies of each other, so their error bars are too narrow. Also, 6,400 jobs fill about 1,600 V100M16 machines, while the real cluster has 28 machines of that type. |
| The 7-model figure and scaling figure in their current form | Both include the 800–6,400 batches | The data for batches of 400 or fewer is regenerated (section 4). We'll redraw the figures once all results are in. |
| Warm vs cold starts across 5 solvers | Not one of our research questions | Only 20 cases. CBC ran as an x86 build under emulation on an Arm Mac, which slows it unfairly. For HiGHS the effect is small (26.8 vs 27.5 ms). |
| Gurobi at 8 s, 30 s, 2 min and 10 min | Secondary; one sentence at most | 24 Gurobi launches stalled and had to be repeated. The last three hard batches shared the CPU with other jobs. Gurobi was run through its command-line program, which adds fixed startup time. |
| CP-SAT, SCIP and CBC details | Secondary | Same timing issues as above. CP-SAT was clearly worse (110 of 120 at the minimum, and slow cases hit the 30 s limit). |
| CPU before/after figure | Reduced to one setup sentence | None; it just doesn't need its own slide. |
| Original GPU+RAM-only results: [results/summary.md](../results/summary.md), `results/results.csv`, `results/fig_*.png`, utilization tables | Replaced by later runs | No CPU limit, a different solver time limit (120 s) and only 3 draws per size. These files are stale and should be moved or deleted so nobody cites them. |

## 4. Status of open items

1. **Proven minima: done.** We regenerated them for all 5,040 workloads: 120 snapshots plus 600 batches of 25–400 jobs, on each of 7 machine types. All are proven, in 15.5 s on an M5 with 4 workers.
   - Output: [results/stage-1-capped/](../results/stage-1-capped/).
   - The snapshot results match the published ones exactly: V100M16 beat First-Fit at 17 of 24 peaks and 57 of 96 other timestamps; P100 at 6 and 3.
   - Command: `python -m studies.scaling --sizes 25 50 75 100 200 400 --nodes G2 V100M16 T4 P100 G3 V100M32 A10 --output results/stage-1-capped`
2. **Phase 2 experiments: done.** Each command's defaults reproduce the published results.
   - E1: `python -m studies.arrival_order` → [results/phase-2/arrival-order/](../results/phase-2/arrival-order/) (about 20 s).
   - E2: `python -m studies.buffering` → [results/phase-2/buffering/](../results/phase-2/buffering/) (about 1.5 h on the M5 with 4 workers).
   - Latency: `python -m studies.phase2_timing` → [results/phase-2/timing/](../results/phase-2/timing/).
   - Summary tables and consistency checks: `python -m studies.phase2_summary` → [results/phase-2/summary/](../results/phase-2/summary/).
3. **Timing.**
   - Phase 2 measures latency with [placement/timing.py](../placement/timing.py): warm-up, repeated interleaved samples, garbage collection off, and machine state recorded. The laptop was busy during the run (1-minute load about 7), so we report the minimum over 15 repeats, which reproduced within 1–5% across runs.
   - [studies/timing_check.py](../studies/timing_check.py) checks that the measurements are repeatable.
   - We compare timings only among runs on the same machine.
   - Phase 1 times are reported as rough orders of magnitude only (see RQ2).
