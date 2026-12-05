"""Figures of the afternoon sessions of 2026-12-05: (scale) every method on 120 and on 240 satellites (hpc53 against
the main comparison), (model) HumAID on Qwen2.5-1.5B and on SmolLM3-3B (hpc55 against the main comparison).
Mean and one standard deviation over seeds 42 to 46, the seeds as dots; the served average for the in-orbit
configurations, the replica for the ground server and zeroth-order flooding (no served reading in their original form).
Usage: HPC_RESULTS=<merged folder> python fig_afternoon.py scale|model <out.png>"""
import statistics, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import afternoon as A

# (config, label, colour, served): colours as in fig_baselines.py and fig_main.py
SCALE = (("all_avg", "Our method", "#5d4037", True), ("per_node_all_avg", "Node-wise hybrid\n(our rule, search)", "#00897b", True),
         ("backbone_avg", "In-orbit FedAvg,\nhub satellites only", "#e53935", True), ("ground", "HO-FL, ground server,\n1 station", "#1e88e5", False),
         ("ideal_avg", "Centralised", "#222222", True))
MODEL = (("all_avg", "Our method", "#5d4037", True), ("per_node_all_avg", "Node-wise hybrid\n(our rule, search)", "#00897b", True),
         ("backbone_avg", "In-orbit FedAvg,\nhub satellites only", "#e53935", True), ("zo_flood", "Zeroth-order\nflooding", "#8e24aa", False),
         ("ideal_avg", "Centralised", "#222222", True))
TASKS = (("t3", "-hr", "RESISC45 (per-class head averaging)"), ("t2", "", "EuroSAT"), ("t1", "", "HumAID"))


def bars(axis, groups, labels):
    """groups: [(config label, colour, [values per variant])]; labels: the variants (hatched from the second on)."""
    width = 0.8 / len(labels)
    for x, (name, colour, variants) in enumerate(groups):
        for k, values in enumerate(variants):
            position = x - 0.4 + width * (k + 0.5)
            if not values:
                axis.text(position, axis.get_ylim()[0], "not run", rotation=90, ha="center", va="bottom", fontsize=7, color="#777777")
                continue
            data = list(values.values())
            mean, sd = statistics.mean(data), statistics.stdev(data) if len(data) > 1 else 0.0
            axis.bar(position, mean, width * 0.9, color=colour, alpha=1.0 if k == 0 else 0.55, hatch=None if k == 0 else "//",
                     edgecolor="#222222", linewidth=0.5, yerr=sd, capsize=2)
            axis.scatter([position] * len(data), data, s=8, color="#000000", alpha=0.5, zorder=3)
    axis.set_xticks(range(len(groups)))
    axis.set_xticklabels([name for name, _, _ in groups], fontsize=7)
    axis.grid(axis="y", alpha=0.3)


def scale(out):
    figure, axes = plt.subplots(1, 3, figsize=(19, 4.8))
    for axis, (task, rows, title) in zip(axes, TASKS):
        groups, low = [], []
        for config, label, colour, served in SCALE:
            small = A.values(f"{task}-{config}{rows}-s{{s}}", A.S42, served)
            large = A.values(f"{task}-{config}{rows}-n240-s{{s}}", A.S42, served)
            groups.append((label, colour, [small, large]))
            low += list(small.values()) + list(large.values())
        if low:
            axis.set_ylim(max(0, min(low) - 5), min(100, max(low) + 2))
        bars(axis, groups, ["120", "240"])
        axis.set_title(title)
        axis.set_ylabel("test accuracy after a day (%)")
    figure.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor="#999999", edgecolor="#222222"),
                           plt.Rectangle((0, 0), 1, 1, facecolor="#999999", alpha=0.55, hatch="//", edgecolor="#222222")],
                  labels=["120 satellites (12 planes)", "240 satellites (24 planes)"], loc="upper center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(out, dpi=160)


def model(out):
    figure, axis = plt.subplots(1, 1, figsize=(9, 4.8))
    groups, low = [], []
    for config, label, colour, served in MODEL:
        small = A.values(f"t1-{config}" + ("-lr300" if config == "zo_flood" else "") + "-s{s}", A.S42, served)
        large = A.values(f"t4-{config}-s{{s}}", A.S42, served)
        groups.append((label, colour, [small, large]))
        low += list(small.values()) + list(large.values())
    if low:
        axis.set_ylim(max(0, min(low) - 5), min(100, max(low) + 2))
    bars(axis, groups, ["Qwen2.5-1.5B", "SmolLM3-3B"])
    axis.set_title("HumAID: a language model twice the size")
    axis.set_ylabel("test accuracy after a day (%)")
    figure.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor="#999999", edgecolor="#222222"),
                           plt.Rectangle((0, 0), 1, 1, facecolor="#999999", alpha=0.55, hatch="//", edgecolor="#222222")],
                  labels=["Qwen2.5-1.5B (28 blocks)", "SmolLM3-3B (36 blocks)"], loc="upper center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(out, dpi=160)


if __name__ == "__main__":
    {"scale": scale, "model": model}[sys.argv[1]](sys.argv[2])
