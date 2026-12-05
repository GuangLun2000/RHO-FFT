"""hpc27 figure: HumAID under the three first-order rules (HO-FL's rule selected step 100, the others 30): accuracy and
macro-F1 over the day, mean over five seeds; and the same for the within-plane spread 0.1 (three seeds)."""
from results_root import RESULTS
import json, statistics, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv = sys.argv[:1]
import rules

OUT = Path(str(RESULTS) + "/hpc27/humaid.png")
LINES = (("HO-FL's rule + search (step 100)", "t1-revised_all-s{s}", "#5d4037", "-"),
         ("Noise-shrunk mean (step 30)", "t1-revised_shrink-s{s}", "#0097a7", "-"),
         ("Mean over senders (step 30)", "t1-revised-s{s}", "#6a4cdb", "--"),
         ("Backbone only", "t1-backbone-s{s}", "#9e9e9e", ":"),
         ("Ideal (centralised)", "t1-ideal-s{s}", "#000000", "-."))


def curve(label):
    hits = rules.locate(label)
    if not hits:
        return None
    rows = [json.loads(l) for l in (hits[0] / "eval.jsonl").read_text().splitlines() if l.strip()]
    return [(r["round"] / 6.0, 100 * r["accuracy"], 100 * r["macro_f1"]) for r in rows if not r.get("final")]


figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for column, (suffix, title) in enumerate((("", "HumAID, usual data (5 seeds)"), ("-sa0.1", "HumAID, within-plane spread 0.1 (3 seeds)"))):
    for name, fmt, colour, style in LINES:
        curves = [c for c in (curve(fmt.format(s=s) + suffix) for s in range(42, 47)) if c]
        if not curves:
            continue
        n = min(len(c) for c in curves)
        hours = [curves[0][i][0] for i in range(n)]
        for row, index in ((0, 1), (1, 2)):
            mean = [statistics.mean(c[i][index] for c in curves) for i in range(n)]
            axes[row][column].plot(hours, mean, color=colour, linestyle=style, linewidth=2.0 if "HO-FL" in name else 1.2,
                                   label=f"{name} (n={len(curves)})")
    axes[0][column].set_title(title, fontsize=10)
    axes[1][column].set_xlabel("Simulated hours")
axes[0][0].set_ylabel("Test accuracy (%)")
axes[1][0].set_ylabel("Test macro-F1 (%)")
axes[0][0].legend(fontsize=7, loc="lower right")
for axis in axes.flat:
    axis.grid(alpha=0.3)
figure.suptitle("Step 100 (selected for HO-FL's rule on validation, last three evaluations at 12 h) ends higher but starts slowly", fontsize=10)
figure.tight_layout()
figure.savefig(OUT, dpi=130)
print(OUT)
