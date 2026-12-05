"""hpc29 figure: our margin over hybrid by node and over the static version, each pair under the same first-order rule
(mean over the senders, noise-shrunk mean, HO-FL's rule), paired over seeds, test split, end of the day."""
from results_root import RESULTS
import io, contextlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv = sys.argv[:1]
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import fair29
OUT = str(RESULTS) + "/hpc29/margins.png"
COLOURS = {"senders": "#6a4cdb", "shrunk": "#0097a7", "all": "#5d4037"}
NAMES = {"senders": "Mean over senders", "shrunk": "Noise-shrunk mean", "all": "HO-FL's rule"}
titles = [title for title, *_ in fair29.SETTINGS]
figure, axes = plt.subplots(1, 2, figsize=(13.5, 0.5 * len(titles) + 1.6), sharey=True)
for axis, role, text in zip(axes, ("node", "static"), ("hybrid by node", "the static cut")):
    for row, title in enumerate(reversed(titles)):
        for offset, rule in zip((0.25, 0.0, -0.25), ("senders", "shrunk", "all")):
            hits = [item for item in fair29.summary if item[0] == title and item[1] == rule and item[2] == role]
            if not hits:
                continue
            _, _, _, mean, se, verdict, n = hits[0]
            axis.barh(row + offset, mean, height=0.22, xerr=2 * se, color=COLOURS[rule], alpha=1.0 if verdict == "成立" else 0.45, capsize=1.5)
            axis.text(mean + 2 * se + 0.4 if mean >= 0 else 0.4, row + offset, f"{mean:+.1f} ({n})", va="center", fontsize=6)
    axis.axvline(0, color="#333333", linewidth=0.8)
    axis.set_title(f"Our method minus {text}, both under the same rule", fontsize=9)
    axis.set_xlabel("Paired difference after a day (points, ±2 SE; pale: not every seed agrees)", fontsize=8)
    axis.grid(axis="x", alpha=0.3)
axes[0].set_yticks(range(len(titles)))
axes[0].set_yticklabels(list(reversed(titles)), fontsize=8)
from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(color=COLOURS[rule], label=NAMES[rule]) for rule in ("senders", "shrunk", "all")], fontsize=7, loc="lower right")
figure.tight_layout()
figure.savefig(OUT, dpi=130)
print(OUT)
