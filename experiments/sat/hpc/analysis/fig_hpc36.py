"""hpc36 figure: RESISC45 with the head rule, accuracy after a day against the within-plane spread, every method under
HO-FL's rule, read through the replica (left) and through the served one-orbit average (right); five seeds."""
from results_root import RESULTS
import io, contextlib, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import table_final as T
OUT = str(RESULTS) + "/hpc36/regime_served.png"
ALPHAS = ((0.1, "RESISC45，分类头平均，α=0.1"), (0.5, "RESISC45，分类头平均，α=0.5"), (5, "RESISC45，分类头平均"), (100, "RESISC45，分类头平均，α=100"))
LINES = (("Ideal (centralised)", "ideal", "#000000", "o", "-."), ("Our method", "ours", "#5d4037", "X", "-"),
         ("Static cut", "static", "#fb8c00", "^", "-"), ("Hybrid by node", "per_node", "#00897b", "D", "-"), ("Backbone only", "backbone", "#e53935", "s", ":"))
data = T.table()
figure, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
for axis, index, title in zip(axes, (0, 1), ("(a) Replica after the day", "(b) Served model: the replica averaged over one orbit")):
    for name, role, colour, marker, style in LINES:
        xs, means, sds, ns = [], [], [], []
        for alpha, setting in ALPHAS:
            values = data[setting][role][index]
            if len(values) >= 3:
                xs.append(alpha); means.append(statistics.mean(values.values())); sds.append(statistics.stdev(values.values())); ns.append(len(values))
        if xs:
            axis.errorbar(xs, means, yerr=sds, color=colour, marker=marker, linestyle=style, capsize=2, linewidth=2 if role == "ours" else 1.2,
                          label=name + ("" if set(ns) == {5} else f" (seeds {min(ns)}-{max(ns)})"))
    axis.set_xscale("log")
    axis.set_xticks([0.1, 0.5, 5, 100]); axis.set_xticklabels(["0.1", "0.5", "5 (usual)", "100"])
    axis.set_xlabel("Within-plane concentration α (small: satellites of a plane hold different classes)", fontsize=8)
    axis.set_title(title, fontsize=9)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7, loc="lower right")
axes[0].set_ylabel("Test accuracy after a day (%), mean ± sd over seeds")
figure.suptitle("RESISC45 with the head rule, every in-orbit method under HO-FL's rule", fontsize=10)
figure.tight_layout()
figure.savefig(OUT, dpi=130)
print(OUT)
