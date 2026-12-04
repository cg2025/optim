"""Compare node savings on the PAI, Helios, and Marconi traces."""

import argparse

from studies import PROJECT_ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "cross-trace"
TRACE = RESULTS / "new-traces"
PAI = OUT / "pai-sharing" / "extended"
COHORTS = {
    "Marconi100-V100": ("CINECA Marconi100", "V100 · whole GPUs"),
    "PAI-P100": ("Alibaba PAI 2020", "P100 · fractional GPU sharing"),
    "Helios-Earth": ("SenseTime Helios", "Earth · GPU and CPU only"),
}


def collect():
    inputs = {
        "Marconi100-V100": (TRACE / "marconi-followup/cases.csv", TRACE / "marconi/Marconi100-V100/snapshot.csv"),
        "PAI-P100": (PAI / "cases.csv", PAI / "snapshots.csv"),
        "Helios-Earth": (TRACE / "helios/Helios-Earth/batch.csv", TRACE / "helios/Helios-Earth/snapshot.csv"),
    }
    rows = []
    for cohort, paths in inputs.items():
        for kind, path in zip(("batch", "snapshot"), paths):
            frame = pd.read_csv(path)
            if "cohort" in frame:
                frame = frame.loc[frame.cohort.eq(cohort)]
            if kind == "batch":
                frame = frame.loc[frame.requested.eq(3200)]
                assert sorted(frame.seed) == list(range(50))
            else:
                assert len(frame) == 24 and frame.timestamp.is_unique
            base, achieved = ("share_first_fit", "share_optimized") if cohort == "PAI-P100" else ("first_fit", "achieved")
            saved = frame[base] - frame[achieved]
            assert saved.notna().all() and saved.ge(0).all()
            rows.append(dict(cohort=cohort, workload=kind, cases=len(saved), improved=int(saved.gt(0).sum()),
                             mean_nodes_saved=saved.mean(), source=path.relative_to(RESULTS).as_posix()))
    return pd.DataFrame(rows)


def plot(data):
    ink, muted = "#203445", "#526777"
    fig = plt.figure(figsize=(10.8, 3.55))
    grid = fig.add_gridspec(1, 5, width_ratios=(2.12, 2.65, .84, 2.65, .84),
                            left=.025, right=.985, top=.73, bottom=.18, wspace=.13)
    fig.text(.025,.935,"Batch savings persisted in snapshots on two of three traces",fontsize=17,color=ink,weight="bold")
    fig.text(.025,.845,"Bars show mean nodes saved over First-Fit. Counts show how often at least one node was saved.",
             fontsize=10.7,color=muted)
    labels=fig.add_subplot(grid[0,0]); labels.set(ylim=(2.5,-.5),xlim=(0,1)); labels.axis("off")
    for i,(name,policy) in enumerate(COHORTS.values()):
        labels.text(0,i-.09,name,fontsize=12,weight="bold",color=ink,va="center")
        labels.text(0,i+.21,policy,fontsize=9.3,color=muted,va="center")
    for i, (kind, title, color) in enumerate((("batch","3,200-job batches","#166b64"),("snapshot","Execution snapshots","#386691"))):
        bar = fig.add_subplot(grid[0,1+2*i]); counts = fig.add_subplot(grid[0,2+2*i])
        group=data[data.workload.eq(kind)].set_index("cohort").loc[list(COHORTS)]
        for y,r in enumerate(group.itertuples()):
            v=r.mean_nodes_saved
            if v:
                bar.barh(y,v,height=.36,color=color,zorder=2)
            bar.text(v+.16,y,f"{v:.2f}" if v else "0",ha="left",va="center",weight="bold",color=ink,fontsize=10)
            counts.text(.43,y,f"{r.improved}/{r.cases}",ha="center",va="center",color=ink,fontsize=11)
        counts.set(ylim=(2.5,-.5),xlim=(0,1));counts.axis("off")
        counts.set_title("Improved",color=muted,fontsize=9.5,pad=4)
        bar.set_title(title,loc="left",fontsize=12.5,color=ink,weight="bold",pad=4)
        bar.set(ylim=(2.5,-.5),xlim=(0,7.55),yticks=[],xticks=[0,2,4,6],xlabel="Mean nodes saved")
        bar.grid(axis="x",color="#dce4e8",linewidth=.8,zorder=0);bar.spines[:].set_visible(False)
        bar.tick_params(axis="x",length=0,labelcolor=muted);bar.xaxis.label.set_color(muted)
    fig.savefig(OUT/"transfer_highlights.png",dpi=180,bbox_inches="tight",pad_inches=.13)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-runs", action="store_true",
                        help="Recompute the means from the original per-case trace outputs")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.from_runs:
        data = collect()
        data.to_csv(OUT / "transfer_highlights.csv", index=False, float_format="%.6f")
    else:
        data = pd.read_csv(RESULTS / "stage-1" / "transfer_highlights.csv")
    plot(data)
