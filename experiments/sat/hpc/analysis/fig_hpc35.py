"""hpc35 figure: (a-c) invitations moved to the start or the end of the day at the same total: paired gap to the usual
invitations over the day (served model, ±2 SE), one panel per task; (d) the served average over 0.5, 1 and 2 orbital
periods on EuroSAT with spread 0.1 (mean of seeds 42-44) next to the replica."""
from results_root import RESULTS
import io, contextlib, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import ramp35 as P
OUT = str(RESULTS) + "/hpc35/schedule.png"
TITLES = {"t3": "RESISC45, head rows", "t2": "EuroSAT", "t1": "HumAID"}
figure, axes = plt.subplots(1, 4, figsize=(18, 4.3))
for axis, task in zip(axes[:3], ("t3", "t2", "t1")):
    runs = P.out[task]
    for name, colour, label in (("front", "#2e7d32", "Front-loaded (1.5x -> 0.5x) minus usual"), ("back", "#c62828", "Back-loaded (0.5x -> 1.5x) minus usual")):
        a, b = runs[name], runs["usual"]
        seeds = sorted(set(a) & set(b))
        if len(seeds) < 2:
            continue
        n = min(len(a[s]["avg"]) for s in seeds)
        diffs = [[a[s]["avg"][h] - b[s]["avg"][h] for s in seeds] for h in range(n)]
        mean = [statistics.mean(d) for d in diffs]
        se = [statistics.stdev(d) / len(d) ** 0.5 for d in diffs]
        axis.plot(range(n), mean, color=colour, linewidth=1.8, label=f"{label} ({len(seeds)} seeds)")
        axis.fill_between(range(n), [m - 2 * e for m, e in zip(mean, se)], [m + 2 * e for m, e in zip(mean, se)], color=colour, alpha=0.15)
    axis.axhline(0, color="#333333", linewidth=0.8)
    axis.set_xlim(0, 24); axis.set_xticks(range(0, 25, 4))
    axis.set_xlabel("Simulated hours")
    axis.set_title(TITLES[task] + " (served model)", fontsize=9)
    axis.grid(alpha=0.3)
axes[0].set_ylabel("Paired gap in test accuracy (points, ±2 SE)")
axes[0].legend(fontsize=7, loc="upper right")
axis = axes[3]
runs = P.periods["EuroSAT, spread 0.1"]
for periods, colour in ((0.5, "#90caf9"), (1.0, "#1565c0"), (2.0, "#0d2b5e")):
    values = list(runs.get(periods, {}).values())
    if not values:
        continue
    n = min(len(v["avg"]) for v in values)
    axis.plot(range(n), [statistics.mean(v["avg"][h] for v in values) for h in range(n)], color=colour, linewidth=1.8,
              label=f"Served, {periods:g} orbital period" + ("s" if periods != 1 else ""))
values = list(runs.get(1.0, {}).values())
if values:
    n = min(len(v["raw"]) for v in values)
    axis.plot(range(n), [statistics.mean(v["raw"][h] for v in values) for h in range(n)], color="#999999", linewidth=1.2, linestyle="--", label="Replica")
axis.set_ylim(60, 100); axis.set_xlim(0, 24); axis.set_xticks(range(0, 25, 4))
axis.set_xlabel("Simulated hours"); axis.set_ylabel("Test accuracy (%), mean of seeds 42-44")
axis.set_title("EuroSAT, spread 0.1: period of the served average", fontsize=9)
axis.grid(alpha=0.3); axis.legend(fontsize=7, loc="lower right")
figure.tight_layout()
figure.savefig(OUT, dpi=130)
print(OUT)
