"""hpc33 figure: when do more participants help? Paired gaps per evaluation hour (twice vs usual, usual vs half; the
backbone with every strong satellite vs its usual), the test loss over the day, and our method against the backbone
with every strong satellite every round."""
from results_root import RESULTS
import io, contextlib, json, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import participation as P
import rules
OUT = str(RESULTS) + "/hpc33/participation.png"
TITLES = {"t3": "RESISC45, head rows", "t2": "EuroSAT", "t1": "HumAID"}
PAIRS = (("x2", "x1", "#5d4037", "Ours: invitations x2 minus x1"), ("x1", "x0.5", "#a1887f", "Ours: invitations x1 minus x0.5"),
         ("bb x2", "bb x1", "#e53935", "Backbone: every strong satellite minus usual"))


def gap(a, b):
    seeds = sorted(set(a) & set(b))
    n = min(len(a[s]["curve"]) for s in seeds)
    diffs = [[a[s]["curve"][h] - b[s]["curve"][h] for s in seeds] for h in range(n)]
    mean = [statistics.mean(d) for d in diffs]
    se = [statistics.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0 for d in diffs]
    return mean, se


def loss_curve(label):
    hits = rules.locate(label)
    rows = [json.loads(l) for l in (hits[0] / "eval.jsonl").read_text().splitlines() if l.strip()]
    return [r["loss"] for r in rows if not r.get("final")]


figure, axes = plt.subplots(1, 4, figsize=(17, 4.3))
for axis, task in zip(axes[:3], ("t3", "t2", "t1")):
    runs = P.out[task]
    for a, b, colour, label in PAIRS:
        if not runs.get(a) or not runs.get(b):
            continue
        mean, se = gap(runs[a], runs[b])
        hours = range(len(mean))
        axis.plot(hours, mean, color=colour, linewidth=1.8, label=label)
        axis.fill_between(hours, [m - 2 * s for m, s in zip(mean, se)], [m + 2 * s for m, s in zip(mean, se)], color=colour, alpha=0.15)
    axis.axhline(0, color="#333333", linewidth=0.8)
    axis.set_xlim(0, 24)
    axis.set_xticks(range(0, 25, 4))
    axis.set_xlabel("Simulated hours")
    axis.set_title(TITLES[task], fontsize=9)
    axis.grid(alpha=0.3)
axes[0].set_ylabel("Paired gap in test accuracy (points, ±2 SE)")
axes[0].legend(fontsize=7, loc="upper right")
axis = axes[3]
for name, suffix, colour in (("x0.5", "-pix0.5", "#d7ccc8"), ("x1", "", "#a1887f"), ("x2", "-pix2", "#5d4037")):
    curves = [loss_curve(f"t3-revised_all-hr-s{seed}{suffix}") for seed in range(42, 47)]
    mean = [statistics.mean(c[h] for c in curves) for h in range(len(curves[0]))]
    axis.plot(range(len(mean)), mean, color=colour, linewidth=1.8, label=f"Ours, invitations {name}")
    best = min(range(len(mean)), key=lambda h: mean[h])
    axis.plot([best], [mean[best]], marker="o", color=colour)
axis.set_ylim(0.3, 1.6)
axis.set_xlim(0, 24)
axis.set_xticks(range(0, 25, 4))
axis.set_xlabel("Simulated hours")
axis.set_ylabel("Test loss (mean of 5 seeds)")
axis.set_title("RESISC45, head rows: test loss (dot = lowest)", fontsize=9)
axis.grid(alpha=0.3)
axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(OUT, dpi=130)
print(OUT)
