# Online GPU placement

## Workload and clock

Each run starts empty. We draw 400 requests without replacement from the GPU rows of Alibaba OpenB, using the same seeds 0–99 and job order as Stage 1. For each GPU model we use its most common machine configuration and remove requests that cannot fit on an empty node. Each stream must match its Stage 1 job hash, certified offline minimum and both greedy counts. Different models can admit different jobs, so comparisons are paired **within** a model.

Jobs arrive as a homogeneous Poisson process of rate $\lambda$. The number arriving in an interval of length $t$ has distribution $\operatorname{Poisson}(\lambda t)$. Independent gaps have distribution $\operatorname{Exp}(\lambda)$. We work in units of $\tau=1/\lambda$ and generate unit-mean gaps with a random seed separate from job sampling. Every policy sees the same arrivals. The clock starts fresh for each stream.

The mean gap across all GPU submission timestamps in OpenB is about 30.4 minutes, including long quiet periods. The simulated time units have no fixed conversion to wall time. The experiment uses a normalized clock because a single constant rate does not capture bursts in this trace. Multiplying the gaps and both timer thresholds by the same factor scales waits by that factor and leaves assignments unchanged.

To check the effect of retaining only a random subset of the timestamps, I sorted each of the 100 draws by submission time before any hardware filtering. Pooling the 399 adjacent gaps per draw gave a median of 4,009 seconds. The median of all 7,063 gaps in the unfiltered GPU trace was 187 seconds. This diagnostic uses no simulated timestamps. It explains why randomly sampling requests and keeping their times changes the arrival process.

This is an online packing problem. Jobs stay assigned and keep their resources through the end of the stream. The outcome $Y$ is the final number of occupied nodes. The experiment does not model job completion, migration, or the time needed to solve each batch.

## Release rules

- **First-Fit** uses the first feasible node in opening order. **Best-Fit** minimizes the sum of remaining GPU, RAM and CPU fractions after placement, breaking ties by opening order. Both open a node only when necessary. Both have zero batching delay.
- **Count** releases at $k$ jobs in the Poisson experiment. Only the final batch can be smaller. We test 1, 2, 5, 10, 20, 40, 80, 160, 240, 320 and 400 jobs.
- **Timer** releases at $a+m$, where $a$ is the first pending arrival. Later arrivals leave this deadline unchanged. We test $m/\tau$ equal to 0, 1, 4, 9, 19, 39, 79, 159, 239, 319, 399 and 480. Before end effects the expected group size is $1+\lambda m$.
- **Hybrid** releases at $k$ jobs or the oldest job’s deadline, whichever comes first. We cross all 11 counts with all 12 deadlines. A job arriving exactly at a positive deadline joins the batch. Count wins an exact tie. At $m=0$ we place jobs immediately in order.
- All policies dispatch remaining jobs at the final arrival. At $k=400$ and $m=480$, Count and Timer each placed the entire stream together and recovered the offline optimum in all 700 cases. Doubling either endpoint left the respective schedules unchanged.

The Poisson figures show thresholds through 160. Larger thresholds remain in the data as checks on near-offline placement. The standalone Timer plot in section 5 uses a separate sweep on V100M16 and P100 with deadlines 0, 5, 10, 20, 40, 60, 80, 100, 120, 160, 200, 300, 400 and 480. These runs use the same jobs and clocks. The animations and frontiers retain the original matched grid so a deadline of k − 1 can be compared with a batch of k jobs.

## From arrivals to a placement decision

For the first unassigned job $s$, let $a_i$ be the arrival time of job $i$ and $T$ the end of the stream. The count deadline is $c=a_{s+k-1}$, or infinity if too few arrivals remain. The time deadline is $h=a_s+m$. Count waits for the kth job or the end of the stream.

$$
b_{\rm count}=\min(c,T),\quad
b_{\rm timer}=\min(h,T),\quad
b_{\rm hybrid}=\min(c,h,T).
$$

Dispatch the pending jobs at $b$, taking at most $k$ in the count and hybrid rules. Start the applicable clock again with the next batch. Each job in this batch waits $b-a_i$. These times are determined by the policy. The integer program decides where the released jobs go.

## Batch integer linear program

Let $B$ be the released jobs, $E$ the already open nodes, $N$ candidate new nodes and $D$ the resources (GPUs, MiB of RAM and millicores of CPU). For each resource $r$, job $i$ requests $d_{ir}$, an empty node has capacity $C_r$ and open node $j$ has $R_{jr}$ free. A feasible greedy solution gives a sufficient number of candidate nodes.

Set $x_{ij}=1$ if job $i$ goes to node $j$ and $y_j=1$ if new node $j$ opens.

$$
\begin{aligned}
\min_{x,y}\quad & \sum_{j\in N} y_j \\
\text{subject to}\quad
&\sum_{j\in E\cup N}x_{ij}=1 &&i\in B,\\
&\sum_{i\in B}d_{ir}x_{ij}\le R_{jr} && j\in E,\ r\in D,\\
&\sum_{i\in B}d_{ir}x_{ij}\le C_r y_j && j\in N,\ r\in D,\\
&x_{ij}\in\{0,1\} &&i\in B,\ j\in E\cup N,\\
&y_j\in\{0,1\} && j\in N.
\end{aligned}
$$

The LP relaxation replaces both binary domains with $[0,1]$. Its objective gives a lower bound. Fractional assignments cannot be deployed. After each solve, subtract assigned demands from remaining capacity and add the new nodes to $E$. Summing openings over batches gives $Y$. A batch optimum depends on past choices and need not minimize $Y$ for the entire stream.

## Solving and checking

A lower bound on new nodes is the largest resource shortfall after pooling remaining capacity, divided by the corresponding empty-node capacity and rounded up, with a floor of zero. The first candidate is Best-Fit Decreasing. Jobs are ordered by decreasing largest resource share, then decreasing sum of shares, with the original order breaking remaining ties. For V100M16, once the minimum is certified I choose arrival-order Best-Fit whenever it attains the same objective. Otherwise I keep the certified placement. On the remaining models Best-Fit Decreasing wins ties. I selected this rule after comparing the two orders on the reported streams, so this is an in-sample choice. The same rule applies to every threshold and clock for that model. To find a better incumbent I also try First-Fit and Best-Fit in arrival order, then First-Fit Decreasing. A feasible placement matching the bound is already optimal. With one job, any feasible existing node is optimal and a new node is necessary only if none fits. Both k = 1 and m = 0 therefore reproduce immediate Best-Fit.

When search is necessary, HiGHS solves an equivalent integer model. For nodes with at most four GPUs, enumerate feasible nonempty multisets of job types. An integer variable counts uses of each multiset on new nodes or nodes with identical free resources. Require exact demand counts and limit each existing capacity class to its available node count. Only new nodes cost one. A restricted solution is accepted only if it reaches the rounded full LP lower bound. Otherwise the full integer model must certify the result. On nodes with more than four GPUs we use the assignment model with identical jobs grouped and a greedy warm start. A timeout on the four-GPU pattern solve allows one further attempt with the compressed model. The experiment stops if no certificate is obtained. Every final placement is checked against all three capacities and the offline minimum.

### Reusing the Stage 1 solver

For four-GPU batches of at least 60 jobs we first try a smaller representation. Ignore old nodes that cannot fit any pending job. Represent the load of each remaining old node by a single indivisible item. We check that no two such items fit on one node. Consequently every feasible packing assigns them distinct hosts. Relabeling those hosts restores the original placements, and subtracting their count from the total gives the number of new nodes. Conversely, every feasible batch assignment yields a packing of these items. This makes the two optima equal. If the pairwise check fails or Stage 1 does not certify a minimum, we use the full residual formulation.

### Checking the hybrid results

For a fixed stream, identical batch boundaries give the same sequence of placement problems because jobs never depart. We reuse a checked node count only for the same partition of that stream. For new partitions we reuse individual solves only when the jobs and remaining capacity on every node match. Every policy calculates its own release times. An independent calculation finds each deadline by binary search and compares it with the count threshold and stream end. It checks the release triggers, mean wait and 95th percentile for every hybrid run.

## Reading the results

For job $i$ with arrival $a_i$ and release $b_i$, wait is $w_i=b_i-a_i$. We pool individual jobs for mean wait and empirical percentiles and give each stream equal weight for mean $Y$. For complete batches the expected mean wait for a count batch is $(k-1)\tau/2$. Partial batches can lower the observed mean. For each animation frame I round waits to the nearest time unit and count jobs in those common bins. I smooth the counts with a Gaussian kernel of width 3.5% of the longest observed wait, with a minimum of 0.45 units. Reflection at the boundaries preserves total mass. The smoothed bin counts sum to the original job count. Immediate placement puts all jobs at zero. Every animation uses a logarithmic job-count axis with fixed limits across policies on each clock. Zero bins are omitted and the visible lower limit is 0.1 smoothed jobs per bin. Time is linear. Each animation shows one plot. The Poisson plots cover 0–220 time units. Means and percentiles use the original waits.

Each line connects the efficient tested settings within one policy. The displayed Poisson frontier and animations use thresholds up to 160. The hybrid animation pairs k with m = k − 1. The plotted hybrid frontier considers all 64 pairs within this range. The downloadable summary retains the full grid, including the near-offline endpoints. The efficient column in the CSV compares all three policies and both immediate baselines together on each model. A point is dominated when another tested choice is no worse on both observed means and strictly better on at least one. The offline minimum uses future information and is excluded. Sampling variation can change which points lie on this frontier. The summary includes paired wins, ties, losses and the standard error of First-Fit minus policy node counts across draws. These describe simulated streams sampled from this trace.

## Chronological replay

The separate chronological replay uses all 7,064 requests exactly once per model and policy in stable creation-time order. The first 17 blocks contain 400 requests each and the last contains 264. Each block starts empty and ends at its last eligible arrival. Filtering leaves 7,005 eligible jobs on V100M16 and 6,625 on P100. Job names link each demand vector to its original timestamp. The replay retains the arrival order and actual elapsed seconds between eligible jobs. It still ignores completions and migration. Independent blocks limit the influence of the experiment horizon, so the sum over blocks is not a simultaneous cluster size.

Timer and Hybrid both test longer deadlines after the first hour. Timer extends to 960 minutes and Hybrid to 477 minutes. The median gap is 3.1 minutes, so this range covers both a fraction of a typical gap and several arrivals. The limit is an experimental choice. It does not come from a service requirement in OpenB.

Count closes on the kth eligible arrival. The last batch closes at the last arrival in the block. Timer closes m minutes after the first pending job. Hybrid uses the earlier trigger. The end of the block also closes any remaining Timer or Hybrid batch. Each new block starts with an empty cluster.

For Count, a job at zero-based position i in a block of n jobs is placed at the arrival time of job min(k floor(i/k) + k − 1, n − 1). With no departures, the ordered groups determine node counts, so the same groups can reuse certified placements. Waiting times always use the original submission timestamps.

The recorded sweeps use 18 counts through 160, 40 Timer deadlines through 960 minutes and eight Hybrid pairs. Hybrid uses k = 1, 2, 5, 10, 20, 40, 80 and 160 with m = 3(k − 1) minutes, based on the rounded median submission gap. The frontier uses the same settings and shows mean waits up to 60 minutes. The sweeps and downloadable files include all settings. Mean wait pools all eligible jobs. Each block has equal weight for mean node count. The files openb_runs.csv.gz and openb_summary.csv contain the block measurements and aggregate results. Times in these files are in hours. The site displays minutes.
