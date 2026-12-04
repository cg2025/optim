# Final Stage 1 Results

How many machines can we save by repacking GPU jobs? On OpenB’s V100M16 hardware, the savings over First-Fit grew to **98 machines per batch on average** at 6,400 requested jobs.

## 1. Added CPU limits

Adding CPU limits alongside GPU and RAM limits raised the minimum by **two to five machines** on each of the five original V100M16 snapshots. The jobs were the same in both runs.

![The paired change in minimum nodes on the five original V100M16 snapshots after adding CPU limits.](../results/stage-1/cpu_before_after.png)

<details>
<summary>Formulation and proof of optimality</summary>

Minimize the number of active nodes. If $x_{ij}$ assigns job $i$ to node $j$ and $y_j$ marks an active node, require $\sum_j x_{ij}=1$ and $\sum_i d_{ir}x_{ij}\le C_r y_j$ on each node for each resource. Both variables are binary. A checked placement proves a minimum when its node count matches a valid lower bound.

</details>

## 2. Add more GPU types

I tested all seven OpenB GPU models on 1,400 sampled batches each. The **optimizer** row includes the ILP. A placement counts as proved when its node count matches a lower bound. Simple capacity bounds often settled the minimum without running an ILP. Of 9,800 batches, 9,798 were proved. The other two count as unconfirmed for every method.

- First-Fit takes the first node with room. In the sampled batches, jobs arrive in shuffled order.
- Best-Fit takes the feasible node with the least combined spare capacity.
- “Decreasing” means placing jobs with the largest resource share first.

**Sorting helped on P100 and hurt on G2.** Each rule saw the same jobs within each hardware case.

![Percentage of batches reaching the proved minimum for four greedy rules and the optimizer on all seven OpenB GPU models.](../results/stage-1/batch_methods.png)

## 3. Check the trace snapshots

I expanded the five original peak snapshots to **120 timestamps** and tested each on seven GPU models. All 840 minima were proved. On V100M16, repacking beat First-Fit at **17 of 24 peaks** and **57 of 96 other timestamps**.

![Snapshot coverage and counts of improvements. V100M16 improved at 17 of 24 peaks and 57 of 96 other timestamps.](../results/stage-1/snapshot_coverage.png)

## 4. Scaling Laws

I expanded the original three draws at five sizes to **100 draws at each of 14 sizes**, from 25 to 6,400 requested jobs. On V100M16, mean savings over First-Fit rose from **0.51 to 97.58 nodes per batch**. At 6,400 jobs, P100 saved 9.74 nodes on average. A10, G3 and T4 saved none.

![Mean extra nodes used by each greedy rule as OpenB batch size increases.](../results/stage-1/scaling_overhead.png)

For harder V100M16 batches we used a pattern ILP. It counts how many machines use each feasible combination of jobs. Only two of the 9,800 batches still have a one-node gap between the best placement and its lower bound.

<a id="placement-frontier"></a>

## 5. Pareto frontier of speed vs. placement

The line connects methods offering the best trade-offs between **median placement time** (left is faster) and **machines above the minimum** (lower is better). Each solver started with the best of four greedy placements.

![Median placement time and mean extra machines on 120 OpenB batches and 48 snapshots. Each panel has its own axis ranges.](../results/stage-1/fig_method_pareto.png)

**Batches.** With a 30-second limit, Gurobi reached the minimum on **119/120** batches, HiGHS on 116 and CP-SAT on 110. HiGHS took 21 ms at the median and Gurobi took 45 ms. With two minutes, Gurobi reached **120/120**.

**Snapshots.** All three solvers reached the minimum on **48/48**. At the 30-second limit, HiGHS was fastest at the median (10 ms).

<a id="solver-decision"></a>

## 6. Compare solver types and starting placements

The five solvers received the same assignment model.

| Solvers | Type | How they search |
|---|---|---|
| HiGHS, CBC, Gurobi | Mixed-integer linear programming | Use a relaxed model to bound the node count, then search the integer assignments that could improve it. |
| SCIP | Constraint integer programming | Combine linear bounds with rules that eliminate impossible assignments. |
| OR-Tools CP-SAT | Constraint programming with SAT | Narrow the choices using resource limits and learn which combinations lead to conflicts. |

We ran each solver twice on the same 12 batches and eight snapshots. A **warm start** gives it a valid greedy placement to improve. With a **cold start**, it must find its own. Both runs had one worker and eight seconds of search.

![Median wall times and optimality proofs for each solver with warm and cold starts, shown separately for batches and snapshots.](../results/stage-1/matched_solvers.png)

**Warm HiGHS had the lowest median time on both workloads.** A warm start cut SCIP’s median batch time from 59.6 to 30.6 ms. CP-SAT took longer with a start, but returned a placement on all 12 batches, up from 10. Gurobi reached all 12 batch minima with either start.

<details>
<summary>What the timings include</summary>

Each solve used one worker and could finish early. Frontier timings include preparing the greedy start, building the model, startup, search and placement checks. They exclude 24 interrupted Gurobi launches. Searches that reached their time limit still count. The last three hard two-minute batches shared CPU with other jobs. The separate warm/cold comparison excludes common greedy preparation. Gurobi used its command-line interface, and CBC used an x86 build on an Arm Mac.

</details>

<a id="cross-trace-scaling"></a>
<a id="does-the-method-transfer-to-other-datasets"></a>

## 7. Does the method transfer to other datasets?

Across 50 batches of 3,200 jobs per dataset, repacking saved an average of **6.28 machines on CINECA Marconi100**, **5.26 on Alibaba PAI 2020 (P100)** and **2.24 on SenseTime Helios (Earth)** over each trace’s First-Fit baseline. Across 24 execution snapshots per dataset, savings appeared on PAI and Helios, but none on Marconi100.

![Mean nodes saved and cases improved on Marconi100, PAI P100 and Helios Earth. Marconi100 saved 6.28 nodes per batch and zero per snapshot.](../results/stage-1/transfer_highlights.png)
