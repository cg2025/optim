# Original Stage 1 Status (12/3 5pm)

Iris's summary of the handoff from Chinmayi.

**Objective.** Given a batch of jobs that must run at the same time, assign each job to one node and minimize the number of nodes used. The GPU-and-RAM experiments are complete. CPU is the main gap against the [proposal](Optimization_Methods_Writeup.pdf).

## Dataset

- Use Alibaba’s **2023 OpenB cluster trace**. Switched from the proposed 2020 trace because OpenB provides job requests and machine capacities in two small files.
  - 2023 gives us one row per pod and one per machine. The old 2020 trace splits workload records across job, task, and instance tables, so preparing placement inputs would take more preprocessing.
- The job file contains 8,152 pod records. We treat each pod as one job and use the 7,064 that request GPUs. Each record includes requested resources and timestamps for submission, scheduling, and deletion. [Job data](../data/openb_pod_list_default.csv)
  - Each pod specifies a GPU count, a fractional share for jobs that share a GPU, a CPU request, and system RAM. We use creation and deletion times to find requests that overlap at each snapshot.
- The node file lists 1,213 GPU machines, with the hardware model and capacity of each machine. We use it to choose two configurations to test. [Node data](../data/openb_node_list_gpu_node.csv)
  - Each node record specifies its GPU model and count, CPU capacity, and system RAM. The placement model uses the GPU count and RAM as limits on the total requests assigned to that node.

## Resources

- **GPUs and system RAM** constrain placement. Jobs can share a node if their combined requests fit both limits. We count fractional GPU requests as whole devices (round up).
- **CPU cores** appear in both data files and in the proposal, but we haven't been using that yet -> next step.

## Experimental setup

- **Simulated hardware.** We run each workload once using only G2 nodes (8 GPUs, 384 GiB RAM each) and once using only V100M16 nodes (4 GPUs, 128 GiB each). V100M16 has less RAM per GPU. These are two of the GPU node types that are in the alibaba GPU files, but there are more types -> next step.
- **Job snapshots.** We select 5 busy moments (need to do more snapshots -> next step) and collect outstanding GPU requests at each. This includes jobs still waiting to be scheduled.
- **Random batches.** We sample 25, 50, 100, 200, and 400 jobs, three times per size. This lets us sample more jobs than in a given snapshot, thus they are simulated workloads but it allows us to do "scaling experiments" Need to do more scaling type stuff e.g. not 3 per size -> next step. 
- Overall currently: 15 batches and five snapshots give 20 workloads per node type, or 40 cases total.
- **Job selection.** For each node type, we exclude jobs that exceed even an empty node’s capacity. Some exceed the RAM limit alone. [Experiment setup](../run_experiments.py) · [Workload construction](../placement/data.py)

## Methods

- **First-Fit** takes the first open node with room. **Best-Fit** picks the one that would leave the least spare GPU and RAM capacity, measured as shares of the node. Both open another node if needed.
- We run each rule in the supplied order and again with the largest jobs first, giving four greedy baselines. For random batches, the supplied order is shuffled.
- The **integer linear program (ILP)** optimizes all assignments together. Starting from the best greedy placement, the solver gets two minutes per case to find a better assignment and prove the minimum. The ILP solver is **HiGHS** solver, need to investigate why this was chosen and what to use -> next step [Greedy methods](../placement/heuristics.py) · [ILP model](../placement/ilp.py)

## Results

- **G2.** First-Fit and Best-Fit reached the minimum in all 20 cases. The ILP used the same number of nodes.
- **V100M16.** Across the five snapshots, the ILP averaged **13.2 nodes**, compared with **15.2** for either simple rule. It saved two nodes per snapshot on average.
- **Verification.** We reproduced all 160 greedy node counts. The solver proved optimality in 33 of 40 cases. The other seven V100M16 runs hit the time limit, so their minimum node counts remain uncertain. [Results by workload](../results/summary.md)
## Next steps

1. Add CPU constraints to all five methods.
2. Test more GPU node types from the Alibaba inventory beyond G2 and V100M16.
3. Sample more than five snapshots from the trace and check whether the placement results hold across more timestamps.
4. Expand the scaling experiments by drawing more than three random batches per job count and possibly doing more batch sizes.
5. Investigate why HiGHS was chosen and compare it with other ILP solver options to decide which to use.
6. Compare ILP runtimes on the same workloads with and without the greedy starting placement. The proposal asks which approach is fastest, and we have timed one setup.