"""hpc32 figure: (a) two simulated days on RESISC45 with the head rule (seeds 42-44, mean); (b) the class River,
held only by forward-only satellites, after one day."""
from results_root import RESULTS
import io, contextlib, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import days32, held32
OUT = str(RESULTS) + "/hpc32/days_river.png"
COLOUR = {"ideal": "#222222", "revised_all": "#5d4037", "revised": "#6a4cdb", "per_node_all": "#00897b", "per_node": "#80cbc4",
          "backbone": "#e53935", "backbone_mom90": "#ef9a9a"}
NAME = dict(days32.CONFIGS)
figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
axis = axes[0]
for config in ("ideal", "revised_all", "revised", "per_node_all", "per_node", "backbone"):
    if config not in days32.data:
        continue
    curves = list(days32.data[config][2].values())
    mean = [statistics.mean(c[h] for c in curves) for h in range(len(curves[0]))]
    axis.plot(range(len(mean)), mean, color=COLOUR[config], linewidth=2.2 if config == "revised_all" else 1.3,
              linestyle="--" if config in ("revised", "per_node") else "-", label=NAME[config])
axis.axvline(24, color="#999999", linewidth=0.8, linestyle=":")
axis.set_xlabel("Simulated hours")
axis.set_ylabel("Test accuracy (%), mean of 3 seeds")
axis.set_ylim(60, 95)
axis.set_xlim(0, 48)
axis.set_xticks(range(0, 49, 6))
axis.grid(alpha=0.3)
axis.legend(fontsize=7, loc="lower right")
axis.set_title("(a) Two days, RESISC45 with the head rule", fontsize=9)

axis = axes[1]
import json, glob
from pathlib import Path
R = Path(str(RESULTS))
rows = (("EuroSAT", "t2z-{c}-s{s}"), ("EuroSAT, head rows", "t2z-{c}-hr-s{s}"), ("RESISC45, head rows", "t3z-{c}-hr-s{s}"))
configs = (("ideal", "Ideal"), ("backbone", "Backbone only"), ("revised", "Ours, senders"), ("revised_all", "Ours, HO-FL's rule"),
           ("revised_ztop", "Ours, forward-only satellites\nalso train the top block"))
colours = ("#222222", "#e53935", "#6a4cdb", "#5d4037", "#ffb300")
width = 0.16
for i, (title, fmt) in enumerate(rows):
    for j, ((config, name), colour) in enumerate(zip(configs, colours)):
        values = []
        for seed in (42, 43, 44):
            run = held32.find(fmt.format(c=config, s=seed))
            if run is None:
                continue
            held = (json.loads((run / "summary.json").read_text()).get("held_out") or {}).get("held_out_accuracy")
            if held is not None:
                values.append(100 * held)
        if values:
            axis.bar(i + (j - 2) * width, statistics.mean(values), width, color=colour, label=name if i == 2 else None,
                     yerr=statistics.stdev(values) if len(values) > 1 else 0, capsize=2)
axis.set_xticks(range(len(rows)))
axis.set_xticklabels([title for title, _ in rows], fontsize=8)
axis.set_ylabel("Accuracy on River after a day (%)")
axis.set_ylim(0, 135)
axis.set_yticks(range(0, 101, 20))
axis.grid(axis="y", alpha=0.3)
axis.legend(fontsize=7, loc="upper center", ncol=2)
axis.set_title("(b) River held only by forward-only satellites", fontsize=9)
figure.tight_layout()
figure.savefig(OUT, dpi=130)
print(OUT)
