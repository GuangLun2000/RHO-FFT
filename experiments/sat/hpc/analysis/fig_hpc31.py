"""hpc31 figure: (a) RESISC45 with the head rule, end accuracy against the within-plane spread, every in-orbit method
under HO-FL's rule (five seeds); (b) the GPU satellites' memory ladder at spread 0.1 under HO-FL's rule and under the
mean over the senders (three seeds)."""
from results_root import RESULTS
import statistics, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv = sys.argv[:1]
import rules

OUT = str(RESULTS) + "/hpc31/regime_all.png"
ALPHAS = (("0.1", "-sa0.1"), ("0.5", "-sa0.5"), ("5", ""), ("100", "-sa100"))
LINES = (("Ideal (centralised)", "ideal", "#000000", "o", "-."), ("Our method (HO-FL's rule + search)", "revised_all", "#5d4037", "X", "-"),
         ("No forward-only satellites", "all_noz", "#a1887f", "x", "--"), ("Static cut (same rule)", "static_all", "#2e7d32", "^", "-"),
         ("Hybrid by node (same rule)", "per_node_all", "#e65100", "D", "-"), ("Backbone only", "backbone", "#9e9e9e", "s", ":"))
figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
axis = axes[0]
for name, config, colour, marker, style in LINES:
    xs, means, sds = [], [], []
    for alpha, suffix in ALPHAS:
        values, _ = rules.values(f"t3-{config}-hr-s{{s}}{suffix}")
        if len(values) >= 3:
            xs.append(float(alpha)); means.append(statistics.mean(values.values())); sds.append(statistics.stdev(values.values()))
    if xs:
        axis.errorbar(xs, means, yerr=sds, color=colour, marker=marker, linestyle=style, label=name, capsize=2, linewidth=2 if config == "revised_all" else 1.2)
axis.set_xscale("log")
axis.set_xticks([0.1, 0.5, 5, 100]); axis.set_xticklabels(["0.1", "0.5", "5 (usual)", "100"])
axis.set_xlabel("Within-plane concentration α (small: weak satellites hold classes the strong ones lack)")
axis.set_ylabel("Test accuracy after a day (%), mean ± sd")
axis.set_title("(a) RESISC45, head rows: every method under HO-FL's rule, 5 seeds", fontsize=9)
axis.legend(fontsize=7, loc="lower right"); axis.grid(alpha=0.3)
axis = axes[1]
levels = (("two steps\nless (3/0)", "hless2"), ("one step\nless (6/3)", "hless"), ("default\n(9/6)", ""), ("one step\nmore (12/9)", "hmore"))
for name, family, colour, style in (("HO-FL's rule + search", "all", "#5d4037", "-"), ("Mean over senders + search", "revised", "#6a4cdb", "--")):
    xs, means, sds = [], [], []
    for index, (text, level) in enumerate(levels):
        config = (f"{family}_{level}" if level else ("revised_all" if family == "all" else "revised"))
        values, _ = rules.values(f"t3-{config}-hr-s{{s}}-sa0.1", seeds=range(42, 45))
        if len(values) >= 2:
            xs.append(index); means.append(statistics.mean(values.values())); sds.append(statistics.stdev(values.values()))
    axis.errorbar(xs, means, yerr=sds, color=colour, linestyle=style, marker="X", label=name, capsize=2)
axis.set_xticks(range(len(levels))); axis.set_xticklabels([text for text, _ in levels], fontsize=8)
axis.set_xlabel("Blocks a GPU satellite backpropagates when idle / imaging (of 12)")
axis.set_ylabel("Test accuracy after a day (%), mean ± sd")
axis.set_title("(b) RESISC45, head rows, spread 0.1: GPU memory, seeds 42-44", fontsize=9)
axis.legend(fontsize=7, loc="lower right"); axis.grid(alpha=0.3)
figure.tight_layout()
figure.savefig(OUT, dpi=130)
print(OUT)
