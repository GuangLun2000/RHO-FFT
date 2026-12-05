"""The main comparison under HO-FL's rule: our method minus each baseline, paired over seeds, every task and setting,
read through the replica (left) and through the served average (right). Usage: python fig_main.py <out.png> [--hours 48]"""
import io, contextlib, sys, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import table_final as T
import acc
OUT = sys.argv[1]
ENGLISH = {"RESISC45，分类头平均，α=100": "RESISC45 hr, spread 100", "RESISC45，分类头平均": "RESISC45 hr (usual)",
           "RESISC45，分类头平均，α=0.5": "RESISC45 hr, spread 0.5", "RESISC45，分类头平均，α=0.1": "RESISC45 hr, spread 0.1",
           "RESISC45": "RESISC45 (no head rule)", "EuroSAT": "EuroSAT (usual)", "EuroSAT，α=0.5": "EuroSAT, spread 0.5",
           "EuroSAT，α=0.1": "EuroSAT, spread 0.1", "HumAID": "HumAID (usual)", "HumAID，α=0.5": "HumAID, spread 0.5", "HumAID，α=0.1": "HumAID, spread 0.1",
           "RESISC45，分类头平均，两天": "RESISC45 hr, 48 h", "EuroSAT，两天": "EuroSAT, 48 h", "HumAID，两天": "HumAID, 48 h"}
BASELINES = (("per_node", "#00897b", "vs hybrid by node (HO-FL's node split)"), ("static", "#fb8c00", "vs static cut"),
             ("backbone", "#e53935", "vs backbone only"), ("ideal", "#222222", "vs ideal (centralised)"))
data = T.table()
titles = list(data)
if "--only" in sys.argv:
    keep = sys.argv[sys.argv.index("--only") + 1].split(",")
    titles = [t for t in titles if any(t.startswith(k) for k in keep)]
figure, axes = plt.subplots(1, 2, figsize=(14, 0.55 * len(titles) + 1.8), sharey=True)
for axis, index, name in zip(axes, (0, 1), ("Replica after the day", "Served model (one-orbit average) after the day")):
    for row, title in enumerate(reversed(titles)):
        cells = data[title]
        for k, (role, colour, _) in enumerate(BASELINES):
            seeds, diffs, m, se, verdict = acc.contrast(cells["ours"][index], cells[role][index])
            if m is None:
                continue
            y = row + 0.3 - 0.2 * k
            axis.barh(y, m, height=0.18, color=colour, alpha=1.0 if verdict != "无法判断" else 0.35, xerr=2 * se, capsize=1.5,
                      error_kw={"linewidth": 0.8})
            end = m + 2 * se + 0.5 if m >= 0 else m - 2 * se - 0.5
            axis.text(end, y, f"{m:+.1f}" + (f" ({len(seeds)})" if len(seeds) != 5 else ""), va="center", ha="left" if m >= 0 else "right", fontsize=6)
    axis.axvline(0, color="#333333", linewidth=0.8)
    axis.set_yticks(range(len(titles)))
    axis.set_yticklabels([ENGLISH.get(t, t) for t in reversed(titles)], fontsize=8)
    axis.set_ylim(-0.6, len(titles) - 0.4)
    axis.set_xlabel("Our method minus the baseline (test accuracy points, paired, ±2 SE)")
    axis.set_title(name, fontsize=9)
    axis.grid(axis="x", alpha=0.3)
handles = [Patch(facecolor=c, label=l) for _, c, l in BASELINES] + [Patch(facecolor="#999999", alpha=0.35, label="pale: not every seed agrees"),
                                                              Patch(facecolor="white", label="(n): seeds, if not 5")]
figure.legend(handles=handles, fontsize=7, loc="lower center", ncol=len(handles))
figure.tight_layout(rect=(0, 0.05, 1, 1))
figure.savefig(OUT, dpi=130)
print(OUT)
