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
           "ground": ("#666666", "H", "-"), "ground_fill": ("#999999", "H", "--"), "neighbour": ("#8c564b", "d", "-")}
SHORT = {"ideal": "Ideal centralised", "backbone": "Backbone only", "backbone_mom90": "Backbone only + momentum 0.9", "zo_flood": "ZO flooding",
         "full": "Full method (brief rule)", "revised": "Revised (step search)", "revised_nosearch": "Revised, no search",
         "revised_fixed90": "Revised, momentum 0.9", "fo_only": "No zeroth order", "revised_noz": "Revised, no forward-only sats",
         "per_node_brief": "Hybrid by node (HDO)", "per_node": "Hybrid by node, revised rules", "static": "Static cuts",
         "static_nosearch": "Static cuts, no search", "revised_ztop": "Forward-only sats train top blocks*", "ground": "Ground server (HO-FL)",
         "ground_fill": "Ground server, filled up", "neighbour": "Neighbour averaging (DFedSat)"}


def sessions(results):
    """``{name: (session, data)}`` for every session folder under ``results`` that can be built."""
    found = {}
    roots = {name: results / name for name in ("hpc1", "hpc2", "hpc3", "hpc4", "hpc5", "e3")}
    builders = {"hpc1": lambda: S.hpc1(), "hpc2": lambda: S.hpc2(), "hpc4": lambda: S.hpc4(),
                "hpc3": lambda: S.hpc3(R.steps_from(roots["hpc2"], S.hpc2())),
                "hpc5": lambda: S.hpc5({**R.steps_from(roots["hpc2"], S.hpc2()), **R.steps_from(roots["hpc4"], S.hpc4())}),
                "e3": lambda: S.e3(R.steps_from(roots["hpc2"], S.hpc2())[("t2", "revised")])}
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


def step_figure(plt, found, out):
    if "hpc2" not in found:
        return None
    _, data = found["hpc2"]
    rows = [row for row in data["groups"] if row["hours"] == 12.0 and not row["head_rows"]]
    configs = ("ideal", "backbone", "backbone_mom90", "revised", "revised_nosearch", "revised_fixed90", "full", "per_node")
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    table = {}
    for axis, task in zip(axes, ("t2", "t1")):
        for config in configs:
            points = sorted((row["step"], row["last3"]) for row in rows if row["task"] == task and row["config"] == config and row["last3"])
            if not points:
                continue
            colour, marker, style = COLOURS[config]
            steps = [step for step, _ in points]
            means = [100 * stat["mean"] for _, stat in points]
            spread = [100 * stat["sd"] for _, stat in points]
            axis.plot(steps, means, color=colour, marker=marker, linestyle=style, label=SHORT[config], markersize=4)
            if any(spread):
                axis.fill_between(steps, [m - s for m, s in zip(means, spread)], [m + s for m, s in zip(means, spread)], color=colour, alpha=0.12)
            table[f"{task}:{config}"] = dict(zip(steps, means))
        axis.set_xscale("log")
        axis.set_xticks(list(S.STEPS_WIDE))
        axis.set_xticklabels([f"{step:g}" for step in S.STEPS_WIDE])
        axis.set_xlabel("Server step")
        axis.set_ylabel("Validation accuracy, last 3 evaluations (%)")
        axis.set_title(f"{S.TASK_NAMES[task]}: 12 simulated hours, by server step")
    axes[0].legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(out / "step_sensitivity.png")
    plt.close(figure)
    return table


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
    if "e3" not in found:
        return None
    session, data = found["e3"]
    runs = data["runs"]
    table = {}
    for run in session.runs:
        result = runs[run.label]
        if not R.usable(result):
            continue
        key = (run.faults or "none", run.protect)
        table.setdefault(key, []).append(result["final"])
    if not table:
        return None
    faults = ["none"] + list(S.FAULTS)
    figure, axis = plt.subplots(figsize=(8, 3.6))
    width = 0.38
    for offset, protect, colour in ((-width / 2, True, "#257de0"), (width / 2, False, "#ec4647")):
        values = [table.get((fault, protect) if fault != "none" else ("none", True), []) for fault in faults]
        axis.bar([index + offset for index in range(len(faults))], [100 * statistics.mean(v) if v else 0 for v in values], width,
                 yerr=[100 * statistics.stdev(v) if len(v) > 1 else 0 for v in values], color=colour, label="protected" if protect else "no protection")
    axis.set_xticks(range(len(faults)))
    axis.set_xticklabels(faults, rotation=30, ha="right")
    axis.set_ylabel("Test accuracy at 24 h (%)")
    axis.set_title("EuroSAT, revised method: faults with and without protection")
    axis.legend()
    figure.tight_layout()
    figure.savefig(out / "faults.png")
    plt.close(figure)
    return {f"{fault}|{'protected' if protect else 'bare'}": values for (fault, protect), values in table.items()}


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
    for name, builder in (("step_sensitivity", lambda: step_figure(plt, found, out)), ("main", lambda: main_figures(plt, found, out)),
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
