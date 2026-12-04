# Offline GPU job placement

How many identical machines do we need for a batch of GPU jobs? Each job must fit on one machine, and jobs on the same machine share its GPUs, CPU cores, and RAM. This project compares four greedy placement rules with an integer program on the Alibaba OpenB trace.

The [Final Stage 1 Results](docs/final-stage-1-results.md) show how placement changes across seven GPU models. On V100M16, for example, repacking a batch of 6,400 requested jobs saved about 98 machines on average compared with First-Fit.

## Run the benchmark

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
