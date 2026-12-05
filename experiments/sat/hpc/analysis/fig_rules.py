"""Step grids (validation, last three evaluations, 12 simulated hours) of the first-order rules, one panel per setting.
Usage: python fig_rules.py <out.png> [with_all]"""
import statistics, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import grid

out = sys.argv[1]
with_all = len(sys.argv) > 2
RULES = [("Mean over senders", "#6a4ce2", "X", "revised"), ("Noise-shrunk mean", "#0097a7", "p", "revised_shrink")]
if with_all:
    RULES.append(("HO-FL's rule + search", "#5d4037", "o", "revised_all"))
OLD = {"revised": {"t3": ["hpc4", "hpc7"], "t3-hr": ["hpc4"], "t2": ["hpc2"], "t2-hr": ["hpc2"], "t1": ["hpc2", "hpc7"],
                   "t3-pib": ["hpc13"], "t2-pib": ["hpc19"]},
       "revised_shrink": "hpc24", "revised_all": "hpc26"}
PANELS = [("RESISC45", "t3", "", "t3"), ("RESISC45, head rows", "t3", "-hr", "t3-hr"), ("EuroSAT", "t2", "", "t2"),
          ("HumAID", "t1", "", "t1"), ("RESISC45, backbone invited 0.1", "t3", "-pib0.1", "t3-pib"),
          ("RESISC45, backbone invited 0.05", "t3", "-pib0.05", "t3-pib"), ("EuroSAT, backbone invited 0.1", "t2", "-pib0.1", "t2-pib"),
          ("EuroSAT, backbone invited 0.05", "t2", "-pib0.05", "t2-pib")]
GROUND = [("Ground, 1 station, head rows", ""), ("Ground, 3 stations, head rows", "-3gs")]


def sessions_for(config, key):
    found = OLD[config]
    return found[key] if isinstance(found, dict) else [found]


def draw(ax, series):
    for name, colour, marker, g in series:
        xs, ys, es = [], [], []
        for step in grid.STEPS:
            vals = [g[step, s] for s in (42, 43, 44) if (step, s) in g]
            if vals:
                xs.append(step)
                ys.append(statistics.mean(vals))
                es.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
        if xs:
            ax.errorbar(xs, ys, yerr=es, color=colour, marker=marker, ms=5, lw=1.6, capsize=2, label=name)
    ax.set_xscale("log")
    ax.set_xticks(grid.STEPS)
    ax.set_xticklabels([str(s) for s in grid.STEPS])
    ax.grid(alpha=0.3)


fig, axes = plt.subplots(2, 5, figsize=(20, 7.5))
for ax, (title, task, suffix, key) in zip(axes.flat, PANELS):
    series = []
    for name, colour, marker, config in RULES:
        series.append((name, colour, marker, grid.grid(f"tune-{task}-{config}{suffix}", sessions_for(config, key))))
    draw(ax, series)
    ax.set_title(title, fontsize=10)
for ax, (title, suffix) in zip(axes.flat[len(PANELS):], GROUND):
    series = [("HO-FL (no search)", "#999999", "H", grid.grid(f"tune-t3-ground{suffix}-hr", ["hpc12", "hpc11"])),
              ("Mean over senders", "#6a4ce2", "X", grid.grid(f"tune-t3-ground_revised{suffix}-hr", ["hpc19"])),
              ("Noise-shrunk mean", "#0097a7", "p", grid.grid(f"tune-t3-ground_shrink{suffix}-hr", ["hpc24"]))]
    if with_all:
        series.append(("HO-FL's rule + search", "#5d4037", "o", grid.grid(f"tune-t3-ground_line{suffix}-hr", ["hpc26"])))
    draw(ax, series)
    ax.set_title(title, fontsize=10)
for ax in axes[:, 0]:
    ax.set_ylabel("Validation accuracy, last 3 evaluations (%)")
for ax in axes[1, :]:
    ax.set_xlabel("Server step")
handles, labels = [], []
for ax in axes.flat:
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in labels:
            handles.append(h)
            labels.append(l)
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=len(labels), frameon=False, fontsize=10)
fig.suptitle("Step grids of the first-order rules (12 simulated hours, validation; error bars: seeds 42-44 where run)", y=0.995, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(out, dpi=130)
print("wrote", out)
