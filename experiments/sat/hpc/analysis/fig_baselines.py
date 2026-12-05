"""Our method against the methods of the literature in their original form, and the strengthened versions: accuracy
at the end of the day (replica, seeds 42 to 46; mean, one standard deviation, and the seeds as dots), centralised
training as a dashed line, and the paired lead of our method next to each bar (* when it holds: every seed positive
and the mean above two standard errors). Usage: python fig_baselines.py <out.png>"""
import sys, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import acc
import baselines as B

# (config, label, colour): a method keeps its colour in every figure (ours, static, hybrid by node, backbone as in fig_main.py)
METHODS = (("all_avg", "Our method", "#5d4037"),
           ("ground", "HO-FL, ground server, 1 station", "#1e88e5"),
           ("ground-3gs", "HO-FL, ground server, 3 stations", "#90caf9"),
           ("per_node_brief", "Node-wise hybrid order (HDO-style)", "#4db6ac"),
           ("full", "Orbit-aware cut, random-direction ZO", "#a1887f"),
           ("static_all_avg", "Static cut (our rule, search, averaging)", "#fb8c00"),
           ("per_node_all_avg", "Node-wise hybrid (our rule, search, averaging)", "#00897b"),
           ("backbone_avg", "In-orbit FedAvg, hub satellites only", "#e53935"),
           ("neighbour", "Neighbour averaging (DFedSat-style)", "#f06292"),
           ("zo_flood", "Zeroth-order flooding (SeedFlood-style)", "#8e24aa"))
TITLES = ("RESISC45 (per-class head averaging)", "EuroSAT", "HumAID")


def main(out):
    figure, axes = plt.subplots(1, 3, figsize=(17, 6.2), sharey=True, gridspec_kw={"wspace": 0.28})
    for axis, (_, pattern), title in zip(axes, B.TASKS, TITLES):
        moved = B.MOVED.get(pattern[:2], {})
        ours = B.read(pattern, "all_avg")[0]
        ideal = B.read(pattern, "ideal_avg")[0]
        low, high = 100.0, 0.0
        for y, (config, label, colour) in enumerate(METHODS):
            values = B.read(pattern, moved.get(config, config))[0]
            if not values:
                axis.text(1.02, y, "not run", transform=axis.get_yaxis_transform(), va="center", fontsize=8, color="#777777")
                continue
            m = statistics.mean(values.values())
            sd = statistics.stdev(values.values()) if len(values) > 1 else 0.0
            low, high = min(low, min(values.values())), max(high, max(values.values()))
            axis.errorbar(m, y, xerr=sd, fmt="D" if config == "all_avg" else "o", color=colour, markersize=9 if config == "all_avg" else 7,
                          capsize=3, markeredgecolor="#222222" if config == "all_avg" else colour, zorder=3)
            axis.scatter(list(values.values()), [y] * len(values), s=10, color=colour, alpha=0.45, zorder=2)
            text = "lead" if config == "all_avg" else ""
            if config != "all_avg":
                _, _, lead, _, verdict = acc.contrast(ours, values)
                text = "" if lead is None else f"{lead:+.1f}" + ("*" if verdict == "成立" else "")
            if len(values) != 5:
                text += f" ({len(values)} seeds)"
            axis.text(1.02, y, text, transform=axis.get_yaxis_transform(), va="center", fontsize=8.5,
                      fontweight="bold" if text.endswith("*") else "normal")
        if ideal:
            axis.axvline(statistics.mean(ideal.values()), color="#000000", linestyle="--", linewidth=1, label="Centralised (upper bound)")
        top = max([high] + list(ideal.values()))
        axis.set_xlim(max(0.0, low - 3), min(100.0, top + 3))
        axis.set_title(title, fontsize=11)
        axis.grid(axis="x", alpha=0.3)
        axis.set_xlabel("test accuracy after one day, replica (%)")
    axes[0].set_yticks(range(len(METHODS)), [label for _, label, _ in METHODS], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper left", fontsize=8)
    figure.suptitle("Our method against hybrid-order, first-order-only and zeroth-order-only baselines: mean and standard deviation "
                    "over five seeds (dots: seeds); right of each panel: our lead, * when every seed agrees and the mean exceeds two "
                    "standard errors", fontsize=10)
    figure.subplots_adjust(left=0.19, right=0.96, top=0.88, bottom=0.1)
    figure.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
