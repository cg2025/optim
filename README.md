# GPU job placement

How many identical machines do we need for a batch of GPU jobs? Each job must fit on one machine, and jobs on the same machine share its GPUs, CPU cores, and RAM. This project compares four greedy placement rules with an integer program on the Alibaba OpenB trace.

The [Final Stage 1 Results](docs/final-stage-1-results.md) show how placement changes across seven GPU models. On V100M16, for example, repacking a batch of 6,400 requested jobs saved about 98 machines on average compared with First-Fit.

The [Final Phase 2 Results](docs/final-phase-2-results.md) compare immediate placement with count batching, timer batching and a hybrid that uses both triggers. The [online model](docs/phase-2-methods.md) gives the integer program, its LP relaxation and the arrival assumptions.

## Reproduce Phase 2

Use Python 3.12 and install the dependencies in `requirements.txt`. Run the following from the repository root. The report commands regenerate the figures and [paired comparison](results/phase-2/summary.csv) from saved runs without solving any ILPs.

```sh
python -m studies.phase2_report
python -m studies.phase2_trace_report
python -m studies.phase2_frontier_report
python -m studies.phase2_analysis
python -m unittest discover -s tests
```

To rerun the entire experiment in a separate directory, use the commands below. For a quick check of the main grid add `--draws 2` to the first command. The separate scaling study always uses its 20 paired draws.

```sh
python -m studies.phase2 --workers 5 --output tmp/online
python -m studies.hybrid --output tmp/online
python -m studies.phase2_deadlines --output tmp/online
python -m studies.phase2_report --output tmp/online
python -m studies.phase2_extensions --output tmp/online
python -m studies.phase2_scale --output tmp/online
python -m studies.phase2_trace --output tmp/online
python -m studies.phase2_trace_report --output tmp/online
python -m studies.phase2_frontiers --output tmp/online
python -m studies.phase2_frontier_report --output tmp/online
python -m studies.phase2_budget --output tmp/online
python -m studies.phase2_idle --output tmp/online
python -m studies.phase2_matched --output tmp/online
python -m studies.phase2_analysis --output tmp/online
```

Poisson Count releases at k jobs and flushes the last partial batch at the end. The recorded replay adds a 30-minute idle cutoff to Count. Timer releases at the oldest job’s deadline. Hybrid releases at k jobs or that deadline, whichever comes first. The hybrid study tests every pair of thresholds and saves `hybrid.csv.gz`. Each row of `runs.csv.gz` represents one hardware model, stream and policy setting. Seeds identify paired streams. The run configuration records the clock, thresholds and solver version. Per-job waits for the distribution plots are saved in `v100m16_waits.npz`. The report verifies them against the arrival clock. The batch solver keeps decreasing Best-Fit whenever it is optimal. Other equally good placements can leave different space for later jobs, so solver versions can affect ties. The original Phase 2 outputs are archived separately in `results/phase-2-joy/` and are excluded from the study.

The matched-wait study uses arrival times to select deadlines, then compares Timer with Count on identical jobs. For count batching at k = 80, the idle cutoff sweep compares four exponential gap percentiles on Poisson streams and 5, 15, 30 and 60 minutes on the recorded blocks. Both include a run with no idle cutoff. It reads the main and chronological runs. The additional experiments isolate the effect of sorting and clock assumptions on V100M16 and P100. A chronological replay keeps original timestamps across 18 consecutive blocks and tests 132 count and deadline pairs with deadlines up to 60 minutes in the initial sweep. The expanded frontiers use 513 pairs and five matched Poisson replays per block, with separate comparisons for mean waits and firm deadlines. The studies also evaluate fixed and mixed settings on held-out draws. The scaling study uses the certified subset in [scale_reference.csv.gz](results/phase-2/scale_reference.csv.gz), extracted from the Stage 1 scaling cases for seeds 0–19 and the six sample sizes listed in [phase2_scale.py](studies/phase2_scale.py). See the [methods](docs/phase-2-methods.md) for the calculation behind each chart.

## Run the Stage 1 benchmark

Run these commands from the repository root with Python 3.12.

```sh
python -m pip install -r requirements.txt
python run_experiments.py
python analyze.py
```

The input CSVs are in `data/`. The two scripts write placements, solver timings, figures, and a summary to `results/stage-1-expanded/`. For a quick run, use a separate output folder.

```sh
python run_experiments.py --nodes G2 --sizes 25 --seeds 0 --snapshots 1 --time-limit 2 --output tmp/example
python analyze.py --output tmp/example
```

<a id="node-indexed-ilp-used-for-the-solver-benchmark"></a>

## Placement model

First-Fit picks the first machine with room. Best-Fit picks the feasible machine with the least total spare capacity after normalizing each resource by the machine's capacity. The decreasing variants place the largest jobs first. The [integer program](placement/ilp.py) groups identical requests and minimizes the number of machines used. Every returned placement is checked against all three capacity limits.

## Studies

The main comparisons are separate scripts in [studies/](studies/).

| Question | Script |
|---|---|
| How do hardware and batch size affect placement? | [OpenB scaling](studies/scaling.py) |
| How do search limits affect placement? | [HiGHS and CP-SAT](studies/solver_budgets.py) · [Gurobi from eight seconds to ten minutes](studies/gurobi_budgets.py) |
| Do the savings show up on other traces? | [Cross-trace comparison](studies/transfer.py) |

Run these as modules from the repository root, for example `python -m studies.scaling --help`. The scaling study uses a C++ greedy loop by default. Pass `--python-greedy` to use Python instead. The solver budget study also requires OR-Tools.

Run `python -m studies.transfer` to redraw the cross-trace figure from the [published six-row table](results/stage-1/transfer_highlights.csv). If the original per-case trace outputs are available locally, add `--from-runs` to recompute the values.
