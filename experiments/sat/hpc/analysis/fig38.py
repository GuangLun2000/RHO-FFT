"""hpc38 figure: HumAID served accuracy over the day, five seeds, under the two ways of picking the server step
(last three evaluations vs mean over the day). Usage: python fig38.py <out.png>"""
import io, contextlib, statistics, sys
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import table_final as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = (("ours", "all_avg", "#5d4037", "-", "Our method"), ("per_node", "per_node_all_avg", "#00897b", "-", "Hybrid by node"),
           ("static", "static_all_avg", "#fb8c00", "-", "Static cut"), ("backbone", "backbone_avg", "#e53935", "-", "Backbone only"),
           ("ideal", "ideal_avg", "#222222", "--", "Ideal (centralised)"))
CHANGED = {"ours", "per_node", "backbone"}   # their step is 100 under the last-three rule and 30 under the day rule
SETTINGS = (("HumAID, usual data", "t1-{c}{lr}-s{s}"), ("HumAID, spread 0.1", "t1-{c}{lr}-s{s}-sa0.1"))
PROTOCOLS = (("step by the last three evaluations", ""), ("step by the mean over the day", "-lr30"))


def mean_curve(pattern, config, lr):
    curves = []
    for seed in range(42, 47):
        run = T.find(pattern.format(c=config, lr=lr, s=seed))
        if run is None:
            continue
        curves.append([100 * row["averaged_accuracy"] for row in T.curve(run)])
    if not curves:
        return None, 0
    length = min(len(c) for c in curves)
    return [statistics.mean(c[i] for c in curves) for i in range(length)], len(curves)


figure, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
for row, (title, pattern) in enumerate(SETTINGS):
    for column, (name, suffix) in enumerate(PROTOCOLS):
        axis = axes[row][column]
        for role, config, colour, style, label in METHODS:
            lr = suffix if role in CHANGED else ""
            values, n = mean_curve(pattern, config, lr)
            if values is None:
                continue
            step = ("30" if lr else "100") if role in CHANGED else "fixed"
            axis.plot(range(len(values)), values, color=colour, linestyle=style, linewidth=1.8 if role == "ours" else 1.2,
                      label=f"{label} (step {step})" + (f", {n} seeds" if n != 5 else ""))
        axis.set_title(f"{title}: {name}", fontsize=10)
        axis.set_ylim(0, 80)
        axis.grid(alpha=0.3)
        if column == 0:
            axis.set_ylabel("served model, test accuracy (%)")
        if row == 1:
            axis.set_xlabel("simulated hour")
        axis.legend(fontsize=7, loc="lower right")
figure.suptitle("HumAID: which server step the protocol picks decides the early hours (mean of five seeds)", fontsize=11)
figure.tight_layout()
figure.savefig(sys.argv[1], dpi=150)
print("saved", sys.argv[1])
