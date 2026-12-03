# Phase 1: Offline GPU- and RAM-Aware Job Placement
This project looks at how to pack a set of jobs onto a cluster while using as few nodes as possible. We model each job set as if all its jobs need to run at the same time. Multiple jobs can share a node as long as their combined GPU and RAM requests fit.

We compare an exact integer linear programming (ILP) solution against four standard placement heuristics: First-Fit (FF), Best-Fit (BF), and their decreasing variants (FFD and BFD).

## Dataset
We use the `alibaba/clusterdata` repository, specifically `cluster-trace-gpu-v2023`, which contains the OpenB trace from Alibaba's PAI GPU cluster

This dataset is a good fit for the problem because it includes both job-level resource requests and actual node specifications.

| What we need | Where it comes from |
|---|---|
| GPUs requested by each job | `openb_pod_list_default.csv` → `num_gpu` |
| RAM requested by each job | `openb_pod_list_default.csv` → `memory_mib` |
| Node GPU and RAM capacities | `openb_node_list_gpu_node.csv` → `gpu`, `memory_mib` |
| When a pod was created and deleted | `creation_time` / `deletion_time` |

The node file contains 1,213 real nodes across 15 hardware types. The pod file contains 8,152 jobs, of which 7,064 request GPUs. Both CSVs are relatively small and are included in `data/`.

We chose this trace over the other datasets in the repository because it requires much less preprocessing. The 2020 PAI trace, for example, is around 100 GB and is spread across job, task, and instance tables, with less detailed machine specifications. The 2017 and 2018 traces do not include GPU information.

## ILP formulation

We model the problem as a two-dimensional bin-packing problem: every job needs to be assigned to exactly one node, and neither GPU nor RAM capacity can be exceeded.

Notation:

- Jobs are indexed by \(j=1,\ldots,n\), with GPU demand \(g_j\) and RAM demand \(m_j\).
- Candidate nodes are indexed by \(k=1,\ldots,K\), each with capacity \((G,M)\).
- We set \(K\) to the number of nodes used by the best heuristic, giving us a valid upper bound.
- \(x_{jk}=1\) if job \(j\) is assigned to node \(k\).
- \(y_k=1\) if node \(k\) is used.

The objective is to minimize the number of active nodes:

\[
\begin{aligned}
\min\quad & \sum_k y_k\\
\text{s.t.}\quad
& \sum_k x_{jk}=1 && \forall j\\
& \sum_j g_jx_{jk}\leq Gy_k && \forall k\\
& \sum_j m_jx_{jk}\leq My_k && \forall k\\
& x_{jk}\leq y_k && \forall j,k\\
& y_k\geq y_{k+1} && \\
& x_{jk}=0 && \text{for }k>j\\
& \sum_k y_k\geq LB\\
& x_{jk},y_k\in\{0,1\}
\end{aligned}
\]

Here, the lower bound is

\[
LB=\max\left(
\left\lceil\frac{\sum_jg_j}{G}\right\rceil,
\left\lceil\frac{\sum_jm_j}{M}\right\rceil
\right).
\]

The first three constraints ensure that every job is assigned once and that neither resource limit is exceeded. The \(x_{jk}\leq y_k\) constraint prevents jobs from being assigned to inactive nodes.

We also include a few constraints to make the solver's job easier. The ordering constraint on \(y_k\) and the restriction \(x_{jk}=0\) for \(k>j\) reduce symmetric solutions, since swapping node labels does not change the actual placement. The jobs are pre-sorted by size before applying this restriction.

We implement the model in PuLP and solve it with HiGHS. The solver is given the best heuristic placement as a warm start, so it has a good feasible solution from the beginning. If it reaches the time limit before proving optimality, we also report its best lower bound so we can see how far the solution is from optimal.

## Heuristics (`placement/heuristics.py`)

First-Fit and Best-Fit process jobs in the order supplied by each workload. Snapshots preserve trace order. Random batches use the order returned by the random sampler.

- **First-Fit (FF)** places each job on the first existing node where it fits, opening a new node if necessary.
- **Best-Fit (BF)** chooses the feasible node with the smallest sum of remaining GPU and RAM shares after placement, opening a new node if necessary.

  \[
  \frac{G_{\text{free}}-g}{G}
  +
  \frac{M_{\text{free}}-m}{M}.
  \]

- First-Fit Decreasing (FFD): Sort jobs by decreasing dominant resource share before applying First-Fit.
- Best-Fit Decreasing (BFD): Use the same ordering, but apply Best-Fit.

For the decreasing variants, the sorting key is

\[
\max\left(\frac{g_j}{G},\frac{m_j}{M}\right).
\]

This prioritizes jobs that consume a large fraction of at least one resource.

We run `check()` on every placement, including the ILP solution, to verify that all jobs are assigned and no node exceeds its GPU or RAM capacity.

## Experiments

We evaluate two node types from the trace. They represent two different resource bottlenecks:

- G2 (8 GPUs / 384 GiB RAM): The most common node type in the trace, with 549 machines. GPU capacity is generally the limiting resource.
- V100M16 (4 GPUs / 128 GiB RAM): Has 32 GiB of RAM per GPU, close to the jobs' average of 32.5 GiB per GPU. Both GPUs and RAM can therefore limit how many jobs fit on a node.

We test the algorithms on two types of job sets:

- **Trace snapshots.** We select five busy moments at least 60,000 seconds apart. Each contains 50–53 outstanding GPU requests before filtering by node type. We include a request from creation until deletion, so these snapshots also include jobs waiting to be scheduled.
- Random samples: We generate random job sets of 25, 50, 100, 200, and 400 jobs, using three different random seeds for each size.

We exclude a job if its GPU or RAM request exceeds the capacity of one empty node of the chosen type. For example, `openb-pod-6810` requests 2 GPUs and 157 GiB of RAM. Its GPU request fits a V100M16 node, but its RAM request exceeds the 128 GiB limit. The `dropped` column records the number excluded in each case. In these runs, G2 had no exclusions and V100M16 had up to four per workload.

We give the ILP a 120-second time limit and use four solver threads.

## Results

The complete results are available in `results/summary.md`, with individual experiment runs in `results/results.csv`.

### V100M16: Both GPUs and RAM matter

The table shows the average number of nodes used across instances. Lower is better.

| Instances | Volume LB | FF | BF | FFD | BFD | **ILP** |
|---|---:|---:|---:|---:|---:|---:|
| Real snapshots (~50 jobs) | 13.2 | 15.2 | 15.2 | 14.6 | 14.6 | **13.2** (all optimal) |
| n = 25 | 7.7 | 8.7 | 8.7 | 8.7 | 8.7 | **7.7** (optimal) |
| n = 100 | 26.7 | 29.0 | 29.3 | 31.0 | 30.3 | **27.7** (2 of 3 optimal) |
| n = 200 | 51.3 | 56.0 | 56.3 | 61.7 | 60.0 | **53.7** (gap to bound 3.6–5.7%) |
| n = 400 | 102.7 | 111.0 | 111.3 | 123.0 | 119.3 | **111.0** (gap to bound 6–9%) |

### G2: GPU is the main bottleneck

For G2 nodes, the ILP, FF, and BF all reach the volume lower bound on every instance, meaning their solutions are provably optimal.

FFD and BFD use around 2–3% more nodes for instances with at least 100 jobs. The ILP solves every instance to optimality in under one second.

### Figures

![overhead](results/fig_overhead_vs_ilp.png)

![snapshots](results/fig_snapshots.png)

![ilp time](results/fig_ilp_time.png)

### What we found

1. The ILP makes the biggest difference when both resources are limiting.

On the real V100M16 snapshots, the ILP finds a provably optimal placement and uses about 13% fewer nodes than FF or BF. For example, at timestamp `12824105`, the ILP needs just 13 nodes, compared with 17 for both heuristics.

The improved packing also leads to better resource utilization. Average GPU utilization increases from 84% with FF to 97% with the ILP, while RAM utilization increases from 73% to 84%.

2. Simple heuristics are already enough when one resource dominates.

On G2 nodes, GPU capacity is the main constraint. Even with GPUs completely full, RAM is only around 63% utilized. This makes the problem behave much more like ordinary one-dimensional bin packing, which explains why FF and BF already achieve the optimal node count.

3. Sorting jobs by size can actually make things worse.

The effect of sorting depends on the workload. On the five V100M16 snapshots, largest-first improved on trace order for both rules, reducing the mean from 15.2 to 14.6 nodes. On the V100M16 batches sampled at size 400, First-Fit averaged 111 nodes in random sample order and 123 after sorting by size. These larger runs compare largest-first with a random ordering of the same jobs.

4. The exact ILP becomes harder as the number of jobs grows.

The two-resource formulation scales less well than the GPU-dominated case. At 400 jobs, the model has around 38,000 binary variables. Even with a 120-second time limit, the solver does not improve on the initial First-Fit warm start, and the remaining gap to the proven lower bound is around 6–9%.

For smaller instances, particularly those with around 100 jobs or fewer, the ILP solves much more comfortably. It finds a proven optimum for all five snapshots of outstanding requests. This suggests that exact optimization is practical for workloads around the size of the real snapshots, even if it becomes more challenging for much larger job sets.

## Caveats and limitations

There are a few simplifications in this first phase:

- GPU sharing: We count GPUs as whole devices using `num_gpu` and ignore the fractional GPU allocation field `gpu_milli`. For example, a job requesting 0.46 of a GPU is treated as needing one full GPU.
- CPU resources: CPU requests are not included in the model, since this phase focuses specifically on GPU and RAM placement.

## Project structure and reproduction

```text
optim/
├── data/                      # Alibaba trace CSVs and README
├── placement/
│   ├── data.py                # Data loading, node types, snapshots, samples
│   ├── heuristics.py          # FF, BF, FFD, BFD, lower bound, feasibility checks
│   └── ilp.py                 # PuLP/HiGHS model, warm start, solver bounds
├── run_experiments.py         # Runs experiments and writes results/results.csv
├── analyze.py                 # Generates summary tables and figures
└── results/
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the experiments (approximately 20 minutes, mostly due to the time-limited ILP runs):

```bash
python run_experiments.py --time-limit 120
```

Generate the summary tables and plots:

```bash
python analyze.py
```

The file `results/example_placement_snapshot.csv` also contains a job-by-job comparison of which node each algorithm selected for one of the real V100M16 snapshots.
