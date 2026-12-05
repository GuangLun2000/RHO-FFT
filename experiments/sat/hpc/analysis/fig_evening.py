"""Figures of the evening sessions of 2026-12-05.
- knobs: every exploratory knob (constellation size, on-board compute, radio gain, solar input, GPU satellites per plane,
  how alike the planes' data are) on every task: the mean over seeds 42 to 46 with one standard deviation, the served average; a knob's default is the
  main comparison's run. Configurations a knob does not touch (the strong satellites alone, the ideal) are drawn as
  flat lines at their main-comparison value, except for the constellation size, which they depend on.
- models: the four configurations of the model-size scan (hpc69 and the main comparison) per model.
Colours as in fig_baselines.py. Settings without runs are left out of a line, knobs without runs out of the figure.
Usage: HPC_RESULTS=<merged folder> python fig_evening.py knobs|models <out.png>"""
import statistics, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import afternoon as A

COLOURS = {"all_avg": "#5d4037", "per_node_all_avg": "#00897b", "static_all_avg": "#fb8c00", "backbone_avg": "#e53935",
           "ideal_avg": "#222222", "ground_line_avg": "#1e88e5", "ground": "#90caf9", "ground3": "#0d47a1"}
NAMES = {"all_avg": "Our method", "per_node_all_avg": "Hybrid by node (our rule, search)", "static_all_avg": "Static cut (our rule, search)",
         "backbone_avg": "Strong satellites only", "ideal_avg": "Centralised (reference)", "ground_line_avg": "HO-FL, ground server + our search",
         "ground": "HO-FL, ground server (original)", "ground3": "HO-FL, 3 ground stations, our compute + search"}
# Configurations whose run label carries more than the configuration's name (hpc63's closest competitor).
LABELS = {"ground3": "{task}-ground_line_avg-3gs{rows}-e10{part}-s{{s}}"}
TASKS = (("t3", "-hr", "RESISC45"), ("t2", "", "EuroSAT"), ("t1", "", "HumAID"))
MOVING = ("all_avg", "per_node_all_avg", "static_all_avg")
FLAT = ("backbone_avg", "ideal_avg")
# (title, label part per setting (None: the main comparison), x position, x tick, configurations that move)
KNOBS = (("Satellites in the constellation", [("-n60", 60), (None, 120), ("-n240", 240)], MOVING + ("backbone_avg", "ideal_avg")),
         ("On-board compute (x default speed)", [(f"-chip{s:g}", s) for s in (0.05, 0.1, 0.2, 0.5)] + [(None, 1.0)]
          + [(f"-chip{s:g}", s) for s in (3.0, 10.0)], MOVING),
         ("In-plane radio gain (dBi per end)", [(f"-rf{g:g}", g) for g in (10.0, 12.0, 15.0)] + [(None, 20.0)], MOVING + ("ground_line_avg",)),
         ("Solar input (x default)", [("-solar0.5", 0.5), (None, 1.0)], MOVING + ("ground_line_avg",)),
         ("GPU satellites per plane (of 9)", [(f"-gpu{n}", n) for n in (0, 2)] + [(None, 4)] + [(f"-gpu{n}", n) for n in (7, 9)], MOVING),
         ("How alike the planes' data are", [("-alike", 0), (None, 1), ("-apart", 2)],
          ("all_avg", "per_node_all_avg", "backbone_avg", "ideal_avg", "ground_line_avg", "ground3")))
LOG_X = {"On-board compute (x default speed)"}
TICKS = {"How alike the planes' data are": ["alike", "main comparison", "apart"]}


def label_of(task, config, rows, part):
    return LABELS.get(config, "{task}-{config}{rows}{part}-s{{s}}").format(task=task, config=config, rows=rows, part=part or "")


MIN_SEEDS = 3   # a point needs three seeds: one or two seeds of a session stopped early say nothing about a setting


def stats(label):
    values = A.values(label, A.S42, True)
    if len(values) < MIN_SEEDS:
        return None
    data = list(values.values())
    return statistics.mean(data), statistics.stdev(data)


def present(settings, moving):
    """The settings of a knob with points on any task: the main comparison's, and those whose runs exist."""
    return [(part, x) for part, x in settings
            if part is None or any(stats(label_of(task, config, rows, part)) for task, rows, _ in TASKS for config in moving)]


def knobs(out):
    # Knobs whose sessions did not run (only the main comparison's setting left) are left out.
    shown = [(title, present(settings, moving), moving, [TICKS[title][i] for i, s in enumerate(settings) if s in present(settings, moving)]
              if title in TICKS else None) for title, settings, moving in KNOBS]
    shown = [knob for knob in shown if len(knob[1]) > 1]
    figure, axes = plt.subplots(len(shown), len(TASKS), figsize=(16, 3.3 * len(shown)), squeeze=False)
    for row, (title, settings, moving, ticks) in enumerate(shown):
        for col, (task, rows, name) in enumerate(TASKS):
            axis = axes[row][col]
            means = []   # the range follows the means: one collapsed seed would otherwise stretch it (EuroSAT, 240 satellites)
            for config in moving:
                points = [(x, stats(label_of(task, config, rows, part))) for part, x in settings]
                points = [(x, value) for x, value in points if value]
                means += [m for _, (m, _) in points]
                if points:
                    axis.errorbar([x for x, _ in points], [m for _, (m, _) in points], yerr=[sd for _, (_, sd) in points], color=COLOURS[config],
                                  marker="o", markersize=4, capsize=2, linewidth=1.6 if config == "all_avg" else 1.1, label=NAMES[config])
            for config in FLAT:
                if config in moving:
                    continue
                value = stats(f"{task}-{config}{rows}-s{{s}}")
                if value:
                    means.append(value[0])
                    axis.axhline(value[0], color=COLOURS[config], linestyle="--" if config == "ideal_avg" else ":", linewidth=1, label=NAMES[config])
            if means:
                span = max(means) - min(means)
                axis.set_ylim(min(means) - max(1.0, 0.15 * span), min(100.5, max(means) + max(0.6, 0.08 * span)))
            if title in LOG_X:
                axis.set_xscale("log")
            axis.set_xticks([x for _, x in settings])
            axis.set_xticklabels(ticks or [f"{x:g}" for _, x in settings], fontsize=8)
            if ticks:   # categories: room for the labels at both ends
                axis.set_xlim(min(x for _, x in settings) - 0.4, max(x for _, x in settings) + 0.4)
            axis.grid(alpha=0.3)
            if row == 0:
                axis.set_title(name)
            if col == 0:
                axis.set_ylabel("test accuracy (%)", fontsize=8)
            axis.set_xlabel(title, fontsize=8)
    handles, labels = {}, {}
    for axis in axes.flat:
        for handle, label in zip(*axis.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    figure.legend(list(handles.values()), list(handles), loc="upper center", ncol=4, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    figure.savefig(out, dpi=150)


MODELS = (("HumAID", [("t7", "", "Qwen2.5-0.5B"), ("t1", "", "Qwen2.5-1.5B"), ("t5", "", "Qwen2.5-3B"), ("t4", "", "SmolLM3-3B")]),
          ("RESISC45", [("t3", "-hr", "ViT-B/16"), ("t6", "-hr", "ViT-L/16")]))


def models(out):
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [2, 1.2]})
    for axis, (title, entries) in zip(axes, MODELS):
        width = 0.8 / 4
        for k, config in enumerate(("all_avg", "per_node_all_avg", "backbone_avg", "ideal_avg")):
            for x, (task, rows, _) in enumerate(entries):
                values = A.values(f"{task}-{config}{rows}-s{{s}}", A.S42, True)
                position = x - 0.4 + width * (k + 0.5)
                if not values:
                    axis.text(position, 0.02, "not run", rotation=90, ha="center", va="bottom", fontsize=6, color="#777777", transform=axis.get_xaxis_transform())
                    continue
                data = list(values.values())
                axis.bar(position, statistics.mean(data), width * 0.9, color=COLOURS[config], edgecolor="#222222", linewidth=0.5,
                         yerr=statistics.stdev(data) if len(data) > 1 else 0.0, capsize=2)
                axis.scatter([position] * len(data), data, s=7, color="#000000", alpha=0.5, zorder=3)
        axis.set_xticks(range(len(entries)))
        axis.set_xticklabels([label for _, _, label in entries])
        axis.set_title(title)
        axis.set_ylabel("test accuracy after a day (%)")
        axis.grid(axis="y", alpha=0.3)
        low = [m for task, rows, _ in entries for config in ("all_avg", "per_node_all_avg", "backbone_avg")
               for m in A.values(f"{task}-{config}{rows}-s{{s}}", A.S42, True).values()]
        if low:
            axis.set_ylim(max(0, min(low) - 6), min(100, max(low) + 3))
    configs = ("all_avg", "per_node_all_avg", "backbone_avg", "ideal_avg")
    figure.legend([plt.Rectangle((0, 0), 1, 1, facecolor=COLOURS[c], edgecolor="#222222") for c in configs], [NAMES[c] for c in configs],
                  loc="upper center", ncol=4, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(out, dpi=160)


if __name__ == "__main__":
    {"knobs": knobs, "models": models}[sys.argv[1]](sys.argv[2])
