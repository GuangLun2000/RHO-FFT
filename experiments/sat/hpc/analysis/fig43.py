"""hpc43 figure: what each part of the method is worth, three tasks, served model, usual data, five seeds, paired.
Usage: python fig43.py <out.png>"""
import io, contextlib, sys
with contextlib.redirect_stdout(io.StringIO()):
    import table_final as T
import acc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

TASKS = (("RESISC45 (head rule)", "t3", "-hr", "#3949ab"), ("EuroSAT", "t2", "", "#43a047"), ("HumAID", "t1", "", "#8e24aa"))
ROWS = (("GPU satellites backpropagate the top blocks\n(-> hybrid by node)", "{t}-per_node_all_avg{r}-s{s}", None),
        ("cut follows the orbit\n(-> static cut)", "{t}-static_all_avg{r}-s{s}", None),
        ("forward-only satellites take part\n(-> left out)", "{t}-all_noz_avg{r}-s{s}", None),
        ("step-length search\n(-> probes taken, extension unused)", "{t}-all_nosearch_avg{r}-s{s}", None),
        ("GPU and forward-only satellites take part\n(-> backbone only)", "{t}-backbone_avg{r}-s{s}", None),
        ("in-orbit exchange\n(-> ground server, 1 station)", "{t}-ground_line_avg{r}-s{s}", "t3"),
        ("in-orbit exchange\n(-> ground server, 3 stations)", "{t}-ground_line_avg-3gs{r}-s{s}", "t3"),
        ("head rule\n(-> plain head)", "{t}-all_avg-s{s}", "t3"))


def served(label):
    out = {}
    for seed in range(42, 47):
        run = T.find(label.format(s=seed))
        if run is not None:
            row = T.curve(run)[-1]
            if "averaged_accuracy" in row:
                out[seed] = 100 * row["averaged_accuracy"]
    return out


ours = {task: served(f"{task}-all_avg{rows}-s{{s}}") for _, task, rows, _ in TASKS}
figure, axis = plt.subplots(figsize=(9.5, 7.5))
y = 0.0
ticks, names = [], []
for name, pattern, only in ROWS:
    present = [t for t in TASKS if only is None or t[1] == only]
    for k, (label, task, rows, colour) in enumerate(present):
        other = served(pattern.replace("{t}", task).replace("{r}", rows))
        seeds, diffs, m, se, verdict = acc.contrast(ours[task], other)
        if m is None:
            continue
        offset = (k - (len(present) - 1) / 2) * 0.22
        axis.barh(y + offset, m, height=0.2, color=colour, alpha=1.0 if verdict == "成立" else 0.35, xerr=2 * se, capsize=2,
                  error_kw={"elinewidth": 0.8})
        axis.text(max(m, 0) + 2 * se + 0.15, y + offset, f"{m:+.1f}", va="center", fontsize=7)
    ticks.append(y)
    names.append(name)
    y -= 1.0
axis.set_yticks(ticks)
axis.set_yticklabels(names, fontsize=8)
axis.axvline(0, color="#333333", linewidth=0.8)
axis.set_xlabel("accuracy lost when the part is removed (points, served model, end of day; +/- 2 SE)")
axis.grid(axis="x", alpha=0.3)
handles = [Patch(facecolor=c, label=l) for l, _, _, c in TASKS] + [Patch(facecolor="#999999", alpha=0.35, label="pale: not every seed agrees")]
axis.legend(handles=handles, fontsize=8, loc="lower right")
axis.set_title("What each part of the method is worth (usual data, five seeds, paired)", fontsize=11)
figure.tight_layout()
figure.savefig(sys.argv[1], dpi=150)
print("saved", sys.argv[1])
