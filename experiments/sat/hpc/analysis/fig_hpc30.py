"""hpc30 figure: the served model (every replica averaged over one orbital period) against the replica itself.
(a), (b): our method's curves per seed, replica dashed, served solid; (c) served minus replica at the end of the day,
per method and setting (paired over seeds 42-44, ±2 SE)."""
from results_root import RESULTS
import io, contextlib, json, statistics, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import served
OUT = str(RESULTS) + "/hpc30/served.png"
R = served.R
METHODS = (("ideal_avg", "Ideal (centralised)", "#000000", "o"), ("backbone_avg", "Backbone only", "#9e9e9e", "s"),
           ("per_node_avg", "Hybrid by node (senders)", "#e65100", "D"), ("revised_avg", "Ours, mean over senders", "#6a4cdb", "P"),
           ("all_avg", "Ours, HO-FL's rule", "#5d4037", "X"))
figure = plt.figure(figsize=(14, 8.6))
grid = figure.add_gridspec(2, 3, width_ratios=[1, 1, 1.25])
for column, (title, fmt) in enumerate((("EuroSAT, spread 0.5", "t2-all_avg-s{s}-sa0.5"), ("HumAID, spread 0.1", "t1-all_avg-s{s}-sa0.1"))):
    for row, (seedset, colours) in enumerate((((42, 43, 44), ("#5d4037", "#8d6e63", "#bcaaa4")),)):
        axis = figure.add_subplot(grid[0, column])
        for seed, colour in zip(seedset, colours):
            run = R / fmt.format(s=seed)
            if not (run / "summary.json").exists():
                continue
            raw, avg = served.curves(run)
            hours = range(len(raw))
            axis.plot(hours, raw, color=colour, linestyle="--", linewidth=1.0)
            axis.plot(hours, avg, color=colour, linestyle="-", linewidth=2.0, label=f"seed {seed}")
        axis.set_title(f"({'ab'[column]}) {title}: our method (HO-FL's rule)\nreplica dashed, served average solid", fontsize=9)
        axis.set_xlabel("Simulated hours"); axis.set_ylabel("Test accuracy (%)"); axis.grid(alpha=0.3); axis.legend(fontsize=7)
for column, (title, fmt) in enumerate((("RESISC45 hr, spread 0.1", "t3-all_avg-hr-s{s}-sa0.1"), ("EuroSAT, spread 0.1", "t2-all_avg-s{s}-sa0.1"))):
    axis = figure.add_subplot(grid[1, column])
    for seed, colour in zip((42, 43, 44), ("#5d4037", "#8d6e63", "#bcaaa4")):
        run = R / fmt.format(s=seed)
        if not (run / "summary.json").exists():
            continue
        raw, avg = served.curves(run)
        axis.plot(range(len(raw)), raw, color=colour, linestyle="--", linewidth=1.0)
        axis.plot(range(len(avg)), avg, color=colour, linestyle="-", linewidth=2.0, label=f"seed {seed}")
    axis.set_title(f"({'cd'[column]}) {title}: our method (HO-FL's rule)", fontsize=9)
    axis.set_xlabel("Simulated hours"); axis.set_ylabel("Test accuracy (%)"); axis.grid(alpha=0.3); axis.legend(fontsize=7)
axis = figure.add_subplot(grid[:, 2])
titles = [title for title, _ in served.SETTINGS]
for row, title in enumerate(reversed(titles)):
    for offset, (config, name, colour, marker) in zip((0.28, 0.14, 0.0, -0.14, -0.28), METHODS):
        if (title, config) not in served.table:
            continue
        raw, avg = served.table[title, config]
        seeds = sorted(set(raw) & set(avg))
        diffs = [avg[s]["final"] - raw[s]["final"] for s in seeds]
        if len(diffs) < 2:
            continue
        m, se = statistics.mean(diffs), statistics.stdev(diffs) / len(diffs) ** 0.5
        axis.errorbar([m], [row + offset], xerr=[[2 * se], [2 * se]], color=colour, marker=marker, markersize=5, capsize=0)
for config, name, colour, marker in METHODS:
    axis.errorbar([], [], color=colour, marker=marker, linestyle="none", label=name)
axis.axvline(0, color="#333333", linewidth=0.8)
axis.set_yticks(range(len(titles))); axis.set_yticklabels(list(reversed(titles)), fontsize=8)
axis.set_xscale("symlog", linthresh=2, linscale=1.5)
ticks = [-2, 0, 1, 2, 5, 15]
axis.set_xticks(ticks); axis.set_xticklabels([f"{t:+d}" if t else "0" for t in ticks])
axis.set_xlabel("Served average minus replica after a day (points, ±2 SE)", fontsize=8)
axis.set_title("(e) What serving the orbit average adds, per method", fontsize=9)
axis.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False); axis.grid(axis="x", alpha=0.3)
figure.tight_layout()
figure.savefig(OUT, dpi=120)
print(OUT)
