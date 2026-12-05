"""The method with HO-FL's rule against every baseline under its fair rule, paired over seeds (test split, end of the
day): a dot per baseline and setting, ±2 SE. Usage: python fig_fair.py [--auc] OUT.png"""
import sys
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = [a for a in sys.argv[1:] if not a.startswith("--")][0]
import rules, acc

BASELINES = (("Backbone only", "#9e9e9e", "s"), ("Hybrid by node", "#e65100", "D"), ("Static cut", "#2e7d32", "^"),
             ("Ground + search, 1 station", "#1565c0", "v"), ("Ground + search, 3 stations", "#64b5f6", "v"),
             ("Ground HO-FL, 1 station", "#1565c0", "<"), ("Ideal (centralised)", "#000000", "o"))
SET = [
    ("RESISC45", "t3-revised_all-s{s}", {"Backbone only": "t3-backbone-s{s}", "Hybrid by node": "t3-per_node_all-s{s}",
                                         "Static cut": "t3-static_all-s{s}", "Ideal (centralised)": "t3-ideal-s{s}"}),
    ("RESISC45, head rows", "t3-revised_all-hr-s{s}", {"Backbone only": "t3-backbone-hr-s{s}", "Hybrid by node": "t3-per_node_all-hr-s{s}",
                                                       "Static cut": "t3-static_all-hr-s{s}", "Ground + search, 1 station": "t3-ground_line-hr-s{s}",
                                                       "Ground + search, 3 stations": "t3-ground_line-3gs-hr-s{s}", "Ideal (centralised)": "t3-ideal-hr-s{s}"}),
    ("EuroSAT", "t2-revised_all-s{s}", {"Backbone only": "t2-backbone-s{s}", "Hybrid by node": "t2-per_node_all-s{s}",
                                        "Static cut": "t2-static_all-s{s}", "Ground HO-FL, 1 station": "t2-ground-s{s}", "Ideal (centralised)": "t2-ideal-s{s}"}),
    ("HumAID", "t1-revised_all-s{s}", {"Backbone only": "t1-backbone-s{s}", "Hybrid by node": "t1-per_node_all-s{s}", "Static cut": "t1-static_all-s{s}",
                                       "Ground HO-FL, 1 station": "t1-ground-s{s}", "Ideal (centralised)": "t1-ideal-s{s}"}),
]
for alpha in ("100", "0.5", "0.1"):
    SET.append((f"RESISC45, head rows, spread {alpha}", f"t3-revised_all-hr-s{{s}}-sa{alpha}", {
        "Backbone only": f"t3-backbone-hr-s{{s}}-sa{alpha}", "Hybrid by node": f"t3-per_node_all-hr-s{{s}}-sa{alpha}",
        "Static cut": f"t3-static_all-hr-s{{s}}-sa{alpha}", "Ideal (centralised)": f"t3-ideal-hr-s{{s}}-sa{alpha}"}))
for alpha in ("0.5", "0.1"):
    SET.append((f"EuroSAT, spread {alpha}", f"t2-revised_all-s{{s}}-sa{alpha}", {
        "Backbone only": f"t2-backbone-s{{s}}-sa{alpha}", "Hybrid by node": f"t2-per_node_all-s{{s}}-sa{alpha}",
        "Ideal (centralised)": f"t2-ideal-s{{s}}-sa{alpha}"}))
for task, name in (("t3", "RESISC45"), ("t2", "EuroSAT")):
    for pi in ("0.1", "0.05"):
        SET.append((f"{name}, backbone invited {pi}", f"{task}-revised_all-pib{pi}-s{{s}}", {
            "Backbone only": f"{task}-backbone-pib{pi}-s{{s}}-retuned", "Hybrid by node": f"{task}-per_node_all-pib{pi}-s{{s}}-retuned",
            "Static cut": f"{task}-static_all-pib{pi}-s{{s}}", "Ideal (centralised)": f"{task}-ideal-pib{pi}-s{{s}}"}))

rows = []
for title, ours_fmt, others in SET:
    ours, _ = rules.values(ours_fmt)
    if len(ours) < 2:
        continue
    entry = {"title": title, "ours": statistics.mean(ours.values()), "n": len(ours), "diffs": {}}
    for name, fmt in others.items():
        other, _ = rules.values(fmt)
        seeds, diffs, mean, se, verdict = acc.contrast(ours, other)
        if mean is not None:
            entry["diffs"][name] = (mean, se, verdict, len(seeds), statistics.mean(other[s] for s in seeds))
    rows.append(entry)
    print(f"== {title}: ours {entry['ours']:.1f} (n={entry['n']})")
    for name, (mean, se, verdict, n, other_mean) in entry["diffs"].items():
        print(f"     - {name:28s} {other_mean:5.1f}  {mean:+6.2f} ± {se:4.2f}  {verdict} (n={n})")

figure, axis = plt.subplots(figsize=(10, 0.45 * len(rows) + 2.2))
offsets = {name: (index - (len(BASELINES) - 1) / 2) * 0.11 for index, (name, *_r) in enumerate(BASELINES)}
for row, entry in enumerate(reversed(rows)):
    for name, colour, marker in BASELINES:
        if name not in entry["diffs"]:
            continue
        mean, se, verdict, n, _ = entry["diffs"][name]
        y = row + offsets[name]
        axis.errorbar([mean], [y], xerr=[[2 * se], [2 * se]], color=colour, marker=marker, markersize=5,
                      markerfacecolor=colour if verdict != "无法判断" else "white", capsize=0, linewidth=1)
for name, colour, marker in BASELINES:
    axis.errorbar([], [], color=colour, marker=marker, linestyle="none", label=name)
axis.axvline(0, color="#333333", linewidth=0.8)
axis.set_yticks(range(len(rows)))
axis.set_yticklabels([f"{e['title']}  ({e['ours']:.1f}%, n={e['n']})" for e in reversed(rows)], fontsize=7)
axis.set_xscale("symlog", linthresh=10, linscale=1.5)
axis.set_xlim(-15, 60)
ticks = [-10, -5, -2, 0, 2, 5, 10, 20, 40]
axis.set_xticks(ticks); axis.set_xticklabels([f"{t:+d}" if t else "0" for t in ticks])
axis.set_xlabel("Our method minus the baseline, test accuracy after a day (points; ±2 SE; hollow: not every seed agrees)", fontsize=8)
axis.set_title("Our method (HO-FL's rule + step search) against baselines under the same rule", fontsize=9)
axis.grid(axis="x", alpha=0.3)
axis.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False)
figure.tight_layout()
figure.savefig(OUT, dpi=130)
print(OUT)
