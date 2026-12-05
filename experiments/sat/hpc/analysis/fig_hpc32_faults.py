"""hpc32 figure: what each fault costs under the two first-order rules, with and without the protection measures
(test accuracy after a day minus the run without the fault, seeds 42-44)."""
from results_root import RESULTS
import io, contextlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import faults32
OUT = str(RESULTS) + "/hpc32/faults.png"
NAMES = {"root:1": "1 backbone plane down", "root:3": "3 backbone planes down", "laser:0.1": "laser links lost 10%", "laser:0.3": "laser links lost 30%",
         "flood:0.1": "flood packets lost 10%", "flood:0.3": "flood packets lost 30%", "bitflip:0.01": "bit flips 1%", "bitflip:0.1": "bit flips 10%"}
STYLE = {("senders", True): ("#6a4cdb", 1.0, "Mean over senders, protected"), ("senders", False): ("#6a4cdb", 0.4, "Mean over senders, unprotected"),
         ("all", True): ("#5d4037", 1.0, "HO-FL's rule, protected"), ("all", False): ("#5d4037", 0.4, "HO-FL's rule, unprotected")}
figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for axis, task, title in zip(axes, ("t3", "t2"), ("RESISC45, head rows", "EuroSAT")):
    items = [(fault, cell) for t, fault, cell in faults32.rows if t == task]
    for row, (fault, cell) in enumerate(reversed(items)):
        for offset, key in zip((0.3, 0.1, -0.1, -0.3), (("senders", True), ("senders", False), ("all", True), ("all", False))):
            if key not in cell:
                continue
            mean_acc, drop, se, verdict, n = cell[key]
            colour, alpha, _ = STYLE[key]
            axis.barh(row + offset, drop, height=0.18, xerr=2 * se, color=colour, alpha=alpha, capsize=1)
    axis.axvline(0, color="#333333", linewidth=0.8)
    axis.set_yticks(range(len(items)))
    axis.set_yticklabels([NAMES[fault] for fault, _ in reversed(items)], fontsize=8)
    axis.set_xlabel("Test accuracy after a day minus the run without the fault (points, ±2 SE)")
    axis.set_title(title, fontsize=9)
    axis.grid(axis="x", alpha=0.3)
from matplotlib.patches import Patch
handles = [Patch(facecolor=colour, alpha=alpha, label=label) for colour, alpha, label in STYLE.values()]
axes[1].legend(handles=handles, fontsize=7, loc="lower left")
figure.tight_layout()
figure.savefig(OUT, dpi=130)
print(OUT)
