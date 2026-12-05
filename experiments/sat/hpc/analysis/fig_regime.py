"""The regime map on all three tasks, through the served model: accuracy after a day against the within-plane spread,
five methods under HO-FL's rule, mean ± sd over seeds. Usage: python fig_regime.py <out.png>"""
import io, contextlib, statistics, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import table_final as T
PANELS = (("RESISC45 (head rule)", ((0.1, "RESISC45，分类头平均，α=0.1"), (0.5, "RESISC45，分类头平均，α=0.5"), (5, "RESISC45，分类头平均"),
                                    (100, "RESISC45，分类头平均，α=100"))),
          ("EuroSAT", ((0.1, "EuroSAT，α=0.1"), (0.5, "EuroSAT，α=0.5"), (5, "EuroSAT"))),
          ("HumAID", ((0.1, "HumAID，α=0.1"), (0.5, "HumAID，α=0.5"), (5, "HumAID"))))
LINES = (("Ideal (centralised)", "ideal", "#000000", "o", "-."), ("Our method", "ours", "#5d4037", "X", "-"),
         ("Static cut", "static", "#fb8c00", "^", "-"), ("Hybrid by node", "per_node", "#00897b", "D", "-"), ("Backbone only", "backbone", "#e53935", "s", ":"))
data = T.table()
figure, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for axis, (title, settings) in zip(axes, PANELS):
    for name, role, colour, marker, style in LINES:
        xs, means, sds, ns = [], [], [], []
        for alpha, setting in settings:
            values = data[setting][role][1]
            if len(values) >= 3:
                xs.append(alpha); means.append(statistics.mean(values.values())); sds.append(statistics.stdev(values.values())); ns.append(len(values))
        if xs:
            axis.errorbar(xs, means, yerr=sds, color=colour, marker=marker, linestyle=style, capsize=2, linewidth=2 if role == "ours" else 1.2,
                          label=name + ("" if set(ns) == {5} else f" (seeds {min(ns)}-{max(ns)})"))
    axis.set_xscale("log")
    ticks = [alpha for alpha, _ in settings]
    axis.set_xticks(ticks); axis.set_xticklabels([("5 (usual)" if a == 5 else f"{a:g}") for a in ticks])
    axis.set_xlabel("Within-plane concentration α (small: satellites of a plane hold different classes)", fontsize=8)
    axis.set_title(title, fontsize=10)
    axis.grid(alpha=0.3)
axes[0].set_ylabel("Test accuracy of the served model after a day (%)\nmean ± sd over 5 seeds")
axes[0].legend(fontsize=7, loc="lower right")
figure.suptitle("Where hybrid order pays: the lead grows as the satellites' data differ more (served model, HO-FL's rule for every in-orbit method)", fontsize=10)
figure.tight_layout()
figure.savefig(sys.argv[1], dpi=130)
print(sys.argv[1])
