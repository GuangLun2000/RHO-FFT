#!/usr/bin/env python
"""Figures and numbers across the HPC sessions, from their run directories on this machine.

    python experiments/sat/hpc/overview.py --results colab_results_feedback/4_HPC_results

Reads every session whose folder exists under ``--results`` (``hpc1`` ... ``hpc5``, ``e3``, ``topology``), collects its
runs the way ``report.py`` does, and writes ``overview/overview.json`` and the figures ``overview/*.png``. A figure
whose runs are missing is skipped and named as such. Words inside figures are English; the numbers behind every
figure are in ``overview.json``. Needs matplotlib.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report as R  # noqa: E402
import sessions as S  # noqa: E402

COLOURS = {"ideal": ("#f47230", "s", "-"), "backbone": ("#00b894", "^", "-"), "backbone_mom90": ("#008a17", "P", "--"),
           "zo_flood": ("#f2a600", "D", "-"), "full": ("#257de0", "o", "-"), "revised": ("#6a4ce2", "X", "-"),
           "revised_nosearch": ("#6a4ce2", "X", ":"), "revised_fixed90": ("#ee7fac", "v", "--"), "fo_only": ("#9b59b6", "x", ":"),
           "revised_noz": ("#34495e", "1", ":"), "per_node_brief": ("#ec4647", "*", "--"), "per_node": ("#ec4647", "*", "-"),
           "static": ("#16a085", "h", "-"), "static_nosearch": ("#16a085", "h", ":"), "revised_ztop": ("#8e44ad", "8", "-."),
           "ground": ("#666666", "H", "-"), "ground_fill": ("#999999", "H", "--"), "neighbour": ("#8c564b", "d", "-"),
           "revised_restart90": ("#c0392b", "P", "-")}
SHORT = {"ideal": "Ideal centralised", "backbone": "Backbone only", "backbone_mom90": "Backbone only + momentum 0.9", "zo_flood": "ZO flooding",
         "full": "Full method (brief rule)", "revised": "Revised (step search)", "revised_nosearch": "Revised, no search",
         "revised_fixed90": "Revised, momentum 0.9", "fo_only": "No zeroth order", "revised_noz": "Revised, no forward-only sats",
         "per_node_brief": "Hybrid by node (HDO)", "per_node": "Hybrid by node, revised rules", "static": "Static cuts",
         "static_nosearch": "Static cuts, no search", "revised_ztop": "Forward-only sats train top blocks*", "ground": "Ground server (HO-FL)",
         "revised_restart90": "Revised, momentum 0.9 + restart",
         "ground_fill": "Ground server, filled up", "neighbour": "Neighbour averaging (DFedSat)"}


def launched_step(root):
    """The server step the runs of a session were launched with (one step for all of them), from their configs."""
    steps = {json.loads(path.read_text()).get("server_lr") for path in (root / "runs").glob("*/config.json")}
    return steps.pop() if len(steps) == 1 else None


def sessions(results):
    """``{name: (session, data)}`` for every session folder under ``results`` that can be built."""
    found = {}
    roots = {name: results / name for name in ("hpc1", "hpc2", "hpc3", "hpc4", "hpc5", "e3", "hpc6", "hpc7", "hpc8")}
    builders = {"hpc1": lambda: S.hpc1(), "hpc2": lambda: S.hpc2(), "hpc4": lambda: S.hpc4(),
                "hpc3": lambda: S.hpc3(R.steps_from(roots["hpc2"], S.hpc2())),
                "hpc5": lambda: S.hpc5({**R.steps_from(roots["hpc2"], S.hpc2()), **R.steps_from(roots["hpc4"], S.hpc4())}),
                "e3": lambda: S.e3(launched_step(roots["e3"]) or R.steps_from(roots["hpc2"], S.hpc2())[("t2", "revised")]),
                "hpc6": lambda: S.hpc6(R.steps_from(roots["hpc2"], S.hpc2())), "hpc7": lambda: S.hpc7(),
                "hpc8": lambda: S.hpc8(R.steps_from(roots["hpc4"], S.hpc4()))}
    for name, root in roots.items():
        if not (root / "runs").exists():
            continue
        try:
            session = builders[name]()
        except (KeyError, ValueError) as error:
            print(f"{name}: not built ({error})")
            continue
        found[name] = (session, R.collect(session, root))
    return found


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": "#e7e7e7", "axes.spines.top": False, "axes.spines.right": False,
                         "legend.fontsize": 7, "legend.frameon": False, "figure.dpi": 150})
    return plt


def step_points(found, hours=12.0):
    """``{(task, config, step): {seed: last3}}`` over the step grids of hpc2, hpc4 and hpc7 (no head rule, the usual
    data): seed 42 of a configuration comes from hpc2 or hpc4, seeds 43 and 44 from hpc2 or hpc7. A run that diverged
    is left out and counted under ``"diverged"``."""
    points, diverged = {}, {}
    for name in ("hpc2", "hpc4", "hpc7"):
        if name not in found:
            continue
        session, data = found[name]
        for run in session.runs:
            result = data["runs"].get(run.label)
            if run.hours != hours or run.head_rows or run.zonly or run.pi_b or run.gs3 or run.faults or run.satellite_alpha:
                continue
            if not R.usable(result) or result.get("last3") is None:
                continue
            key = (run.task, run.config, run.server_lr)
            if result["status"] == "DIVERGED":
                diverged.setdefault(key, set()).add(run.seed)
                continue
            points.setdefault(key, {})[run.seed] = result["last3"]
    return points, diverged


def step_figure(plt, found, out):
    if "hpc2" not in found:
        return None
    points, diverged = step_points(found)
    configs = ("ideal", "backbone", "backbone_mom90", "revised", "revised_nosearch", "revised_fixed90", "revised_restart90", "full", "per_node")
    tasks = [task for task in ("t2", "t3", "t1") if any(key[0] == task for key in points)]
    figure, axes = plt.subplots(1, len(tasks), figsize=(4.8 * len(tasks), 3.8))
    axes = axes if len(tasks) > 1 else [axes]
    table = {}
    for axis, task in zip(axes, tasks):
        seeds_seen = set()
        for config in configs:
            rows = sorted((step, values) for (t, c, step), values in points.items() if t == task and c == config)
            if not rows:
                continue
            colour, marker, style = COLOURS[config]
            steps = [step for step, _ in rows]
            means = [100 * statistics.mean(values.values()) for _, values in rows]
            spread = [100 * statistics.stdev(values.values()) if len(values) > 1 else 0.0 for _, values in rows]
            seeds = max(len(values) for _, values in rows)
            seeds_seen.add(seeds)
            axis.plot(steps, means, color=colour, marker=marker, linestyle=style, label=f"{SHORT[config]} ({seeds})", markersize=4,
                      linewidth=2.0 if config == "revised_restart90" else 1.2)
            if any(spread):
                axis.fill_between(steps, [m - d for m, d in zip(means, spread)], [m + d for m, d in zip(means, spread)], color=colour, alpha=0.10)
            table[f"{task}:{config}"] = {f"{step:g}": {"mean": mean, "sd": sd, "seeds": sorted(values)} for (step, values), mean, sd in zip(rows, means, spread)}
        axis.set_xscale("log")
        axis.set_xticks(list(S.STEPS_WIDE))
        axis.set_xticklabels([f"{step:g}" for step in S.STEPS_WIDE])
        axis.set_xlabel("Server step")
        axis.set_ylabel("Validation accuracy, last 3 evaluations (%)")
        axis.set_title(f"{S.TASK_NAMES[task]}: 12 simulated hours, by server step")
        axis.legend(loc="lower left", fontsize=6, title="(seeds)", title_fontsize=6)
    figure.tight_layout()
    figure.savefig(out / "step_sensitivity.png")
    plt.close(figure)
    table["diverged"] = {f"{task}:{config}:{step:g}": sorted(seeds) for (task, config, step), seeds in diverged.items()}
    return table


def tuned_figure(plt, found, out):
    """Best of the step grid per configuration (12 simulated hours, validation, seed 42), every task side by side:
    hpc2 (EuroSAT, HumAID) and hpc4 (ground server, neighbour averaging, RESISC45)."""
    best = {}
    for name in ("hpc2", "hpc4", "hpc7"):
        if name not in found:
            continue
        for item in found[name][1]["tunings"]:
            if item["selected"] is None or "+3gs" in item["config"] or "+hr" in item["config"]:
                continue
            best[item["task"], item["config"]] = 100 * item["scores"][item["selected"]]
    if not best:
        return None
    tasks = [task for task in ("t2", "t1", "t3") if any(key[0] == task for key in best)]
    figure, axes = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks), 4.6))
    axes = axes if len(tasks) > 1 else [axes]
    for axis, task in zip(axes, tasks):
        rows = sorted(((config, value) for (t, config), value in best.items() if t == task), key=lambda item: item[1])
        axis.barh(range(len(rows)), [value for _, value in rows], color=[COLOURS.get(config, ("#444444",))[0] for config, _ in rows])
        axis.set_yticks(range(len(rows)))
        axis.set_yticklabels([SHORT.get(config, config) for config, _ in rows], fontsize=7)
        for index, (_, value) in enumerate(rows):
            axis.text(value + 0.5, index, f"{value:.1f}", va="center", fontsize=7)
        axis.set_xlim(max(0, min(value for _, value in rows) - 10), 100)
        axis.set_title(f"{S.TASK_NAMES[task]}: best step, 12 h, seed 42")
        axis.set_xlabel("Validation accuracy (%)")
    figure.tight_layout()
    figure.savefig(out / "tuned_best.png")
    plt.close(figure)
    return {f"{task}:{config}": value for (task, config), value in best.items()}


def bars(plt, rows, title, path, label_of=lambda row: SHORT.get(row["config"], row["config"])):
    rows = [row for row in rows if row.get("final")]
    if not rows:
        return None
    rows.sort(key=lambda row: row["final"]["mean"])
    figure, axis = plt.subplots(figsize=(6.5, 0.32 * len(rows) + 1.2))
    for index, row in enumerate(rows):
        colour = COLOURS.get(row["config"].split("+")[0], ("#444444", "o", "-"))[0]
        axis.barh(index, 100 * row["final"]["mean"], xerr=100 * row["final"]["sd"], color=colour, alpha=0.85, error_kw={"elinewidth": 0.8})
        axis.text(100 * row["final"]["mean"] + 0.3, index, f"{100 * row['final']['mean']:.1f} ± {100 * row['final']['sd']:.1f} (n={row['done']})", va="center", fontsize=7)
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([label_of(row) for row in rows])
    low = min(100 * row["final"]["mean"] for row in rows)
    axis.set_xlim(max(0, low - 10), 100)
    axis.set_xlabel("Test accuracy at 24 simulated hours, mean ± sd over seeds (%)")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return {label_of(row): (row["final"]["mean"], row["final"]["sd"], row["done"]) for row in rows}


def main_figures(plt, found, out):
    tables = {}
    rows = []
    for name in ("hpc3", "hpc5"):
        if name in found:
            rows += [row for row in found[name][1]["groups"] if row["hours"] == 24.0 and row["pi_b"] is None and not row["zonly"]
                     and "+" not in row["config"] and row["seeds"] >= 3]
    for task in ("t2", "t1", "t3"):
        for rule in (False, True):
            chosen = [row for row in rows if row["task"] == task and row["head_rows"] == rule]
            if chosen:
                suffix = "_hr" if rule else ""
                tables[f"{task}{suffix}"] = bars(plt, chosen, f"{S.TASK_NAMES[task]}{', head rows by class' if rule else ''}: one simulated day",
                                                 out / f"main_{task}{suffix}.png")
    return tables


def curve_figure(plt, found, out):
    if "hpc3" not in found:
        return None
    session, data = found["hpc3"]
    runs = data["runs"]
    configs = ("ideal", "backbone", "backbone_mom90", "zo_flood", "revised", "revised_nosearch", "per_node_brief", "static")
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    table = {}
    for axis, task in zip(axes, ("t2", "t1")):
        for config in configs:
            curves = [runs[run.label]["curve"] for run in session.runs if run.task == task and run.config == config and not run.head_rows
                      and run.pi_b is None and not run.zonly and runs[run.label].get("curve")]
            if not curves:
                continue
            length = min(len(curve) for curve in curves)
            hours = [curves[0][index][0] for index in range(length)]
            mean = [100 * statistics.mean(curve[index][1] for curve in curves) for index in range(length)]
            colour, marker, style = COLOURS[config]
            axis.plot(hours, mean, color=colour, linestyle=style, label=f"{SHORT[config]} (n={len(curves)})")
            table[f"{task}:{config}"] = list(zip(hours, mean))
        axis.set_xlabel("Simulated hours")
        axis.set_ylabel("Test accuracy, mean over seeds (%)")
        axis.set_title(f"{S.TASK_NAMES[task]}: accuracy over a day, selected server steps")
    axes[0].legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(out / "curves.png")
    plt.close(figure)
    return table


def scarcity_figure(plt, found, out):
    if "hpc3" not in found:
        return None
    rows = [row for row in found["hpc3"][1]["groups"] if row["task"] == "t2" and not row["zonly"] and not row["head_rows"] and row["final"]]
    table = {}
    figure, axis = plt.subplots(figsize=(5.5, 3.6))
    for config in S.SCARCE_CONFIGS:
        points = sorted(((row["pi_b"] if row["pi_b"] is not None else 0.5), row["final"]) for row in rows if row["config"] == config)
        if len(points) < 2:
            continue
        colour, marker, style = COLOURS[config]
        axis.errorbar([p for p, _ in points], [100 * s["mean"] for _, s in points], yerr=[100 * s["sd"] for _, s in points], color=colour,
                      marker=marker, linestyle=style, label=SHORT[config], capsize=2)
        table[config] = {p: s["mean"] for p, s in points}
    axis.set_xscale("log")
    axis.set_xticks([0.05, 0.1, 0.25, 0.5])
    axis.set_xticklabels(["0.05", "0.1", "0.25", "0.5"])
    axis.set_xlabel("Invitation probability of backbone satellites")
    axis.set_ylabel("Test accuracy at 24 h (%)")
    axis.set_title("EuroSAT: fewer backbone satellites")
    axis.legend()
    figure.tight_layout()
    figure.savefig(out / "scarcity.png")
    plt.close(figure)
    return table


def held_figure(plt, found, out):
    if "hpc3" not in found:
        return None
    rows = [row for row in found["hpc3"][1]["groups"] if row["zonly"] and row["held_out"]]
    if not rows:
        return None
    rows.sort(key=lambda row: (row["config"], row["head_rows"]))
    figure, axis = plt.subplots(figsize=(6.5, 3.6))
    labels, table = [], {}
    for index, row in enumerate(rows):
        colour = COLOURS[row["config"]][0]
        axis.bar(index, 100 * row["held_out"]["mean"], yerr=100 * row["held_out"]["sd"], color=colour, alpha=0.9 if row["head_rows"] else 0.4)
        labels.append(f"{SHORT[row['config']]}{' (head rows)' if row['head_rows'] else ''}")
        table[labels[-1]] = (row["held_out"]["mean"], row["final"]["mean"] if row["final"] else None)
    axis.set_xticks(range(len(rows)))
    axis.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    axis.set_ylabel("Accuracy on River (%)")
    axis.set_title("EuroSAT: River held only by forward-only satellites")
    figure.tight_layout()
    figure.savefig(out / "held_out.png")
    plt.close(figure)
    return table


def fault_figure(plt, found, out):
    """E3 in two panels: the test accuracy after a day under every fault, with and without protection (a diverged run
    is counted apart and named above its bar), and the curves of the worst faults on seed 42 with the number of
    distinct replicas the constellation held."""
    if "e3" not in found:
        return None
    session, data = found["e3"]
    runs = data["runs"]
    table, diverged = {}, {}
    for run in session.runs:
        result = runs[run.label]
        if not R.usable(result):
            continue
        key = (run.faults or "none", run.protect if run.faults else True)
        if result["status"] == "DIVERGED":
            diverged.setdefault(key, []).append(result["final"])
        else:
            table.setdefault(key, []).append(result["final"])
    if not table:
        return None
    faults = ["none"] + list(S.FAULTS)
    figure, axes = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1.3, 1, 0.9]})
    axis, width = axes[0], 0.38
    for offset, protect, colour in ((-width / 2, True, "#257de0"), (width / 2, False, "#ec4647")):
        keys = [(fault, protect) if fault != "none" else ("none", True) for fault in faults]
        if not protect:
            keys[0] = None   # no fault has no bare twin
        means = [100 * statistics.mean(table[key]) if key in table else 0 for key in keys]
        errors = [100 * statistics.stdev(table[key]) if key in table and len(table[key]) > 1 else 0 for key in keys]
        positions = [index + offset for index in range(len(faults))]
        axis.bar(positions, means, width, yerr=errors, color=colour, label="protected" if protect else "no protection")
        for position, key, value in zip(positions, keys, means):
            if key in diverged:
                axis.text(position, value + 2, f"{len(diverged[key])} div.", ha="center", va="bottom", fontsize=6, color=colour, rotation=90)
    axis.set_xticks(range(len(faults)))
    axis.set_xticklabels(faults, rotation=30, ha="right")
    axis.set_ylim(0, 105)
    axis.set_ylabel("Test accuracy after 24 h (%)")
    axis.set_title("(a) EuroSAT, revised method, 3 seeds (div. = diverged, left out of the bar)")
    axis.legend(loc="lower left")
    axis = axes[1]
    curves = {}
    for fault, colour in (("root:3", "#00b894"), ("laser:0.3", "#6a4ce2"), ("flood:0.3", "#f2a600"), ("bitflip:0.1", "#ec4647")):
        for protect, style in ((True, "-"), (False, "--")):
            run = next((run for run in session.runs if run.faults == fault and run.protect == protect and run.seed == 42), None)
            result = runs.get(run.label) if run else None
            if not result or not result.get("curve"):
                continue
            hours, accuracy = zip(*result["curve"])
            axis.plot(hours, [100 * value for value in accuracy], style, color=colour, linewidth=1.2,
                      label=f"{fault} {'protected' if protect else 'bare'}")
            curves[f"{fault}|{'protected' if protect else 'bare'}"] = result["curve"]
    axis.axvspan(6, 12, color="#dddddd", alpha=0.5, linewidth=0)
    axis.set_xlabel("Simulated hours (grey: roots offline in root:3)")
    axis.set_ylabel("Test accuracy (%)")
    axis.set_ylim(0, 100)
    axis.set_title("(b) Seed 42 over the day (bitflip bare: diverged)")
    axis.legend(fontsize=6, loc="lower right", ncol=2)
    # (c) What the loss comes from: how far the replicas ended apart, against the loss to the same seed without a fault.
    axis = axes[2]
    clean = {run.seed: runs[run.label]["final"] for run in session.runs if not run.faults and R.usable(runs[run.label])}
    points = []
    for run in session.runs:
        result = runs[run.label]
        if not run.faults or not R.usable(result) or result["status"] == "DIVERGED" or run.seed not in clean:
            continue
        rows = [row for row in R.read_jsonl(out.parent / "e3" / "runs" / run.label / "eval.jsonl") if not row.get("final")]
        if not rows:
            continue
        points.append({"fault": run.faults, "protect": run.protect, "seed": run.seed, "replicas": rows[-1].get("replica_groups", 1),
                       "difference": rows[-1].get("replica_difference") or 0.0, "loss": 100 * (clean[run.seed] - result["final"])})
    palette = {"root": "#00b894", "laser": "#6a4ce2", "flood": "#f2a600", "bitflip": "#ec4647"}
    for point in points:
        kind = point["fault"].split(":")[0]
        axis.scatter(point["difference"], point["loss"], s=22 if point["protect"] else 30, color=palette[kind],
                     marker="o" if point["protect"] else "X", alpha=0.85, linewidths=0)
    for kind, colour in palette.items():
        axis.scatter([], [], color=colour, marker="X", label=kind)
    axis.scatter([], [], color="#777777", marker="o", label="protected (all at 0)")
    axis.set_xlabel("Replica difference at 24 h")
    axis.set_ylabel("Accuracy lost to the same seed without fault (points)")
    axis.set_title("(c) Loss follows replica inconsistency")
    axis.legend(fontsize=6, loc="upper left")
    figure.tight_layout()
    figure.savefig(out / "faults.png")
    plt.close(figure)
    return {"final": {f"{fault}|{'protected' if protect else 'bare'}": values for (fault, protect), values in table.items()},
            "diverged": {f"{fault}|{'protected' if protect else 'bare'}": values for (fault, protect), values in diverged.items()},
            "curves": curves, "replicas_and_loss": points}


def topology_figure(plt, results, out):
    path = results / "topology" / "topology.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    names = list(data["scenarios"])
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    difference = [next(item for item in data["scenarios"][name]["divergence"] if item["noise"] == 1.0)["final_mean"] for name in names]
    axes[0].bar(names, difference, color="#8c564b")
    axes[0].set_title("Replica difference after a day\n(neighbour averaging; exact exchange: 0)")
    flood = [data["scenarios"][name]["flood"]["worst_s"] for name in names]
    axes[1].bar(names, flood, color="#f2a600")
    axes[1].set_title("Flooding a 58-byte report to all (s)\n(deadline 480 s)")
    ring = [data["scenarios"][name]["traffic"]["t2"]["dual_channel"]["root_ring_all_gather"] / 1e6 for name in names]
    pair = [data["scenarios"][name]["traffic"]["t2"]["neighbour_averaging"]["root_to_two_neighbours"] / 1e6 for name in names]
    axes[2].bar([index - 0.2 for index in range(len(names))], ring, 0.4, label="dual channel (ring)", color="#6a4ce2")
    axes[2].bar([index + 0.2 for index in range(len(names))], pair, 0.4, label="neighbour averaging", color="#8c564b")
    axes[2].set_xticks(range(len(names)))
    axes[2].set_xticklabels(names)
    axes[2].set_title("MB a plane root sends per round (ViT)")
    axes[2].legend()
    figure.tight_layout()
    figure.savefig(out / "topology.png")
    plt.close(figure)
    return {"replica_difference": dict(zip(names, difference)), "flood_s": dict(zip(names, flood)), "ring_mb": dict(zip(names, ring))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("colab_results_feedback/4_HPC_results"))
    args = parser.parse_args(argv)
    out = args.results / "overview"
    out.mkdir(parents=True, exist_ok=True)
    found = sessions(args.results)
    plt = setup()
    summary = {"sessions": {name: {"runs": len(data["runs"]), "completed": sum(result["status"] == "COMPLETED" for result in data["runs"].values()),
                                   "launch": {key: data["launch"].get(key) for key in ("commit", "gpus", "started_at", "finished_at", "wall_s", "gpu_hours")}}
                            for name, (_, data) in found.items()}}
    for name, builder in (("step_sensitivity", lambda: step_figure(plt, found, out)), ("tuned_best", lambda: tuned_figure(plt, found, out)),
                          ("main", lambda: main_figures(plt, found, out)),
                          ("curves", lambda: curve_figure(plt, found, out)), ("scarcity", lambda: scarcity_figure(plt, found, out)),
                          ("held_out", lambda: held_figure(plt, found, out)), ("faults", lambda: fault_figure(plt, found, out)),
                          ("topology", lambda: topology_figure(plt, args.results, out))):
        summary[name] = builder()
        print(f"{name}: {'drawn' if summary[name] else 'no data yet'}")
    for name, (_, data) in found.items():
        summary.setdefault("contrasts", {})[name] = [{key: item[key] for key in ("text", "n", "mean", "se", "holds", "reversed", "a_mean", "b_mean", "held_mean")}
                                                     for item in data.get("contrasts", [])]
        summary.setdefault("tunings", {})[name] = [{key: item[key] for key in ("task", "config", "selected", "note")} | {"scores": {f"{k:g}": v for k, v in item["scores"].items()}}
                                                   for item in data.get("tunings", [])]
    (out / "overview.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
