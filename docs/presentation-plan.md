# Presentation plan: assumptions, research questions, and what we leave out

**The problem.** A set of GPU jobs has to run at the same time. Each job asks for some GPUs, CPU cores and RAM, and must run on a single machine. Our goal is to place the jobs on as few identical machines as possible without going over any machine's GPU, CPU or RAM capacity.

**Scope decisions:**
- No cross-trace results.
- Sampled batches are capped at 400 jobs.
- Each simulated cluster uses one machine type.
- All jobs in a workload must be placed together, and no job leaves.

## 1. Assumptions

| # | Assumption | Why it's reasonable | What it makes easier |
|---|---|---|---|
| 1 | **Each job gets whole GPUs.** A request for part of a GPU (44% of GPU jobs, 0.56 of a GPU on average) counts as one full GPU. | Matches an "exclusive GPU" policy, which is the default in Kubernetes and Slurm. It's conservative: a placement is never over capacity, though it may use more machines than strictly needed. On V100M16 and P100 machines CPU is the scarce resource, so rounding barely changes those results. | Each machine stays a single container. With GPU sharing, every GPU becomes a smaller container inside the machine (a 0.6 job and a 0.5 job can't share one GPU), which is a two-level packing problem. |
| 2 | **All machines in a run are identical.** We use one GPU model's most common configuration, e.g. 4 GPUs, 32 cores and 128 GiB for V100M16. | Separates the effect of machine shape from everything else, and is the standard bin-packing setup. The real cluster mixes 15 configurations, so our machine counts describe a hypothetical cluster of one type. | One objective: minimize machines. Mixed machines would need a cost for each type and a different model. |
| 3 | **Each job runs on exactly one machine.** | True for these jobs: 99% need one GPU, and multi-GPU jobs ask for all their GPUs on one machine. | Simple assignment variables. Jobs never need to be split. |
| 4 | **All jobs in a workload are placed together and never leave.** In Phase 1 every job is known up front. In Phase 2 jobs arrive one at a time but still never leave. | Holds exactly for snapshots: every job in a snapshot is still running at that moment, so none has left. Batches are synthetic (see row 9). | One static optimization problem with a minimum we can prove, which gives Phase 2 a fixed benchmark. |
| 5 | **We use requested resources, not actual usage.** | Schedulers reserve what a job asks for. | No usage modeling needed. |
| 6 | **Job outcome is ignored.** Failed and pending jobs keep their requests. | Placement happens before anyone knows whether a job will fail. | No data-cleaning rules needed. |
| 7 | **Jobs too big for an empty machine of the chosen type are dropped.** This removes 0–6% of jobs depending on type. | Those jobs can't run on that machine type at all. | Every workload is guaranteed to have a valid placement. |
| 8 | **Priorities and job classes are ignored.** | This job list has no GPU-type requirements, and priorities would be a different objective. | One objective. |
| 9 | **Sampled batches are synthetic bursts of 25–400 jobs**, drawn at random from the trace's 7,064 GPU jobs. | They keep the trace's real mix of job shapes and let us vary problem size. They are not moments in the cluster's history: a random batch's jobs arrived over about a month, and at most 6 of 400 were ever running at the same time. We describe them as "a hypothetical burst of requests". | Problem sizes beyond the real snapshots (40–53 jobs), plus 100 independent draws per size. At 400 jobs, two draws share only about 6% of their jobs. |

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

**E1: Arrival order.** Jobs arrive one at a time and must be placed right away. Each arriving job goes to a machine using First-Fit or Best-Fit (the rules that don't need to see future jobs).
- **Real order:** the trace's order. Real arrivals come in groups: the next job has the same shape as the previous one 29% of the time, against 9.5% if the order were random.
- **Random orders:** 300–500 random orders of the same jobs.
- **Sorted order:** largest first (the best-known offline order, i.e. First-Fit Decreasing).
- **Measure:** machines used compared with the proven offline minimum: the mean, the spread, and how often the minimum is reached.
- **Workloads:** the 24 peak snapshots in real order and in random orders. Batches of 100 and 400 jobs in random orders only, since synthetic batches have no real order.
- **Machine types:** V100M16 and P100, with G2 as a control.
- **Preview** (greedy only, 24 peak snapshots, 300 random orders):
  - G2: order doesn't matter.
  - V100M16: per snapshot, the real order uses about 0.2 more machines than an average random order. Random orders beat it 29% of the time and lose to it 11% of the time.
  - P100: the real order is about average.

**E2: Wait, then place.** Collect k arriving jobs, then place them together on top of the machines already in use.
- **Buffer sizes:** k = 1 (fully online), 5, 10, 25, and all jobs (the Phase 1 optimum).
- **Measure:** machines used against how long jobs wait. Waiting is counted in arrivals and converted to time using the trace's arrival rate: 10 arrivals take about 0.8 h at the median.
- **Why this is a real trade-off:**
  - Placing about 50 jobs takes about 10 ms, so computing time doesn't matter.
  - The real cost is waiting: 75% of jobs run for less than 33 minutes.

**Slide content (planned)**
1. **E1 figure:** the spread of machines used over random orders, with markers for the real order and the sorted order (V100M16 and P100).
2. **E2 figure:** machines used against waiting time as k grows.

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
2. **Timing.**
   - Phase 2 measures latency with [placement/timing.py](../placement/timing.py): warm-up, repeated interleaved samples, garbage collection off, a busy-machine check, and machine state recorded.
   - [studies/timing_check.py](../studies/timing_check.py) checks that the measurements are repeatable.
   - We compare timings only among runs on the same machine.
   - Phase 1 times are reported as rough orders of magnitude only (see RQ2).
