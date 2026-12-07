# Final Phase 2 Results

Phase 2 adds online arrivals to the Phase 1 placement problem. How many nodes can we save by letting jobs wait for a batch? Once placed, jobs stay on their nodes and keep their resources until the run ends.

## 1. Jobs and arrivals

I reused the 100 draws of 400 OpenB requests from Phase 1, the largest benchmark with a certified offline minimum for every draw and GPU model. After the same feasibility checks, each stream contained 364 to 400 jobs.

I generated arrivals with a **Poisson process** at rate λ = 1 job per time unit. The gaps are independent exponentials with mean 1, so one time unit represents the average gap between arrivals. Each rule sees the same jobs and arrival times. I then repeat the comparison using recorded submission times.

## 2. Formulation

Each time a batch closes, an integer linear program minimizes how many new nodes to open. It can use spare capacity on existing nodes. Earlier jobs stay where they are. When several placements reach the same minimum, I prefer Best-Fit in arrival order on V100M16 and largest-first order on P100. I chose these tie-breaks after comparing both orders on these streams.

![Minimize new nodes. Assign each job once, respecting the remaining GPU, RAM and CPU capacity of existing nodes and the full capacity of each new node opened.](../results/phase-2/formulation.png)

B is the batch, E the existing nodes and N the candidate new nodes. For each resource in D, d is demand, R is remaining capacity and C is full capacity. The binary variables x and y assign jobs and open nodes. Allowing values from zero to one gives the LP relaxation.

## 3. Batching rule algorithms

**Count** closes a batch when the kth job arrives. **Timer** closes it m time units after the first job arrives. **Hybrid** uses whichever trigger comes first. Each numbered circle below represents one job. Gray circles belong to the next batch.

![Hybrid with k = 5 and m = 4. The first example places three jobs at the deadline. The second places five jobs at time three.](../results/phase-2/arrival_clock.png)

For Poisson arrivals, Count waits for all k jobs, even across a long gap. All three rules place the remaining jobs when the stream ends.

## 4. Baselines

**First-Fit** and **Best-Fit** place each job immediately. Both have zero batching delay. I focus on V100M16 and P100 because they showed the most room for improvement over immediate placement.

## 5. Results

![Count on V100M16 and P100. The dashed lines show First-Fit, Best-Fit and the offline optimum.](../results/phase-2/k.png)

![Timer on V100M16 and P100. Mean node counts generally fall as the deadline increases from zero to 160 mean arrival gaps.](../results/phase-2/m.png)

![Hybrid on V100M16 and P100. Each deadline is one unit less than the job count.](../results/phase-2/hybrid.png)

## 6. Waits under Count

Waiting starts when a job arrives and ends when its batch goes to the solver. It excludes computation time. Each curve shows smoothed job counts in one-unit intervals across 39,666 V100M16 jobs. The dashed line marks the mean. All three animations use a logarithmic job-count axis. Each tick up means ten times as many jobs. Time stays linear.

![Animated waiting-time curves highlighting eight count thresholds in blue against the other settings in gray.](../results/phase-2/wait_k.gif)

The job that fills a batch waits zero time. The first job waits for the other k − 1 arrivals. At k = 80, the mean wait was 39.3 units and the longest was 109.3.

## 7. Waits under Timer

With a deadline, the first job often waits the full m units. This creates a peak at the deadline, especially for short timers. Jobs arriving later wait less.

![Animated waiting-time curves highlighting eight timers in rose, with a dashed line at the mean wait.](../results/phase-2/wait_m.gif)

At m = 79 the mean was 38.5 units, compared with 39.3 for Count at k = 80. The longest wait fell to 79. Similar averages can hide different experiences for the jobs that wait longest.

## 8. Waits under Hybrid

The hybrid does both. This animation pairs k with m = k − 1 through k = 160. Each pair gets a fresh deadline for every batch.

![Animated waiting-time curves for eight hybrid settings, with the active count and deadline in violet.](../results/phase-2/wait_hybrid.gif)

At k = 80 and m = 79, Hybrid averaged 36.8 units of waiting and used 115.55 nodes. Count averaged 39.3 units and used 115.23 nodes. Timer averaged 38.5 units and used 115.40 nodes.

## 9. Nodes used versus mean wait

Each dot is a tested setting. Each line connects the best tradeoffs for one rule. Lower and farther left is better. Read the curves at the same mean wait to compare node use.

![Count, timer and hybrid placement frontiers for V100M16 and P100.](../results/phase-2/wait.png)

Under Poisson arrivals, a timer of length m collects about m + 1 jobs. That gives Count and Timer similar batches when k is close to m + 1. On V100M16, k = 80 and m = 79 differed by 0.17 nodes on average. Timer capped each wait at 79, while one job under Count waited 109 units.

## 10. Using real OpenB arrival times

I replaced the simulated arrivals with each job’s recorded submission time. Sampling 400 requests stretches the median gap from 3.1 to 66.8 minutes. I kept all 7,064 requests in submission order, with 17 consecutive blocks of 400 jobs and a final block of 264 before filtering for each GPU. Each block starts empty. Timer uses deadlines of **1 to 960 minutes**, plus immediate placement.

Count waits for k jobs, even during long gaps. Each block ends by placing any remaining jobs. Timer starts from the first pending job. Hybrid closes at k jobs or the deadline, whichever comes first. For the Hybrid sweep, I rounded the median gap to three minutes and set m = 3(k − 1) minutes. The dashed vertical lines mark the transition to deadlines over one hour.

## 11. OpenB results

![Count on V100M16 and P100 with consecutive groups of k jobs.](../results/phase-2/openb_k.png)

![Timer on V100M16 and P100 with deadlines from zero to 960 minutes.](../results/phase-2/openb_m.png)

![Hybrid with k increasing from 1 to 160 and m from 0 to 477 minutes.](../results/phase-2/openb_hybrid.png)

## 12. OpenB nodes versus mean wait

I tested eight Hybrid pairs **(k jobs, m minutes)** — (1, 0), (2, 3), (5, 12), (10, 27), (20, 57), (40, 117), (80, 237) and (160, 477).

![Recorded frontiers for Count, Timer and Hybrid.](../results/phase-2/trace_frontier.png)

Each colored line connects settings that use fewer nodes than all shorter waits for that policy.
