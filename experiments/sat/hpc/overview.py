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
           "static": ("#9a8700", "h", "-"), "static_nosearch": ("#9a8700", "h", ":"), "revised_ztop": ("#8e44ad", "8", "-."),
           "ground": ("#666666", "H", "-"), "ground_fill": ("#999999", "H", "--"), "neighbour": ("#8c564b", "d", "-"),
           "revised_restart90": ("#c0392b", "P", "-"), "revised_trend": ("#16a085", "D", "-"), "ground_revised": ("#333333", "H", "-."),
           "revised_back": ("#d35400", "<", "-"), "revised_hmore": ("#3d2a99", "X", "--"), "revised_hless": ("#9d8cf0", "X", "--"), "revised_hless2": ("#c9c0f7", "X", "--"),
           "revised_shrink": ("#0097a7", "p", "-"), "ground_shrink": ("#333333", "p", ":"), "shrink_hless2": ("#80deea", "p", "--"),
           "revised_all": ("#5d4037", "o", "-"), "ground_line": ("#666666", "o", "--"), "all_hless2": ("#bcaaa4", "o", "--"),
           "per_node_shrink": ("#ec4647", "p", ":"), "per_node_all": ("#ec4647", "o", "-."), "static_shrink": ("#9a8700", "p", ":"),
           "static_all": ("#9a8700", "o", "-."), "ideal_avg": ("#f47230", "s", "--"), "backbone_avg": ("#00b894", "^", "--"),
           "per_node_avg": ("#ec4647", "*", "--"), "revised_avg": ("#6a4ce2", "X", "--"), "all_avg": ("#5d4037", "o", "--"),
           "all_noz": ("#34495e", "o", ":"), "all_hmore": ("#3e2723", "o", "--"), "all_hless": ("#a1887f", "o", "--")}
SHORT = {"ideal": "Ideal centralised", "backbone": "Backbone only", "backbone_mom90": "Backbone only + momentum 0.9", "zo_flood": "ZO flooding",
         "full": "Full method (brief rule)", "revised": "Revised (step search)", "revised_nosearch": "Revised, no search",
         "revised_fixed90": "Revised, momentum 0.9", "fo_only": "No zeroth order", "revised_noz": "Revised, no forward-only sats",
         "per_node_brief": "Hybrid by node (HDO)", "per_node": "Hybrid by node, revised rules", "static": "Static cuts",
         "static_nosearch": "Static cuts, no search", "revised_ztop": "Forward-only sats train top blocks*", "ground": "Ground server (HO-FL)",
         "revised_restart90": "Revised, momentum 0.9 + restart", "revised_trend": "Revised, search along the average step",
         "ground_fill": "Ground server, filled up", "neighbour": "Neighbour averaging (DFedSat)",
         "ground_revised": "Ground server, revised rules", "revised_back": "Revised, search that can step back", "revised_hmore": "Revised, GPU sats one memory step more",
         "revised_hless": "Revised, GPU sats one memory step less", "revised_hless2": "Revised, GPU sats two memory steps less",
         "revised_shrink": "Revised, noise-shrunk mean", "ground_shrink": "Ground server, noise-shrunk mean",
         "shrink_hless2": "Noise-shrunk mean, GPU sats two memory steps less",
         "revised_all": "Revised, HO-FL's rule (divide by all)", "ground_line": "Ground server (HO-FL) + step search",
         "all_hless2": "HO-FL's rule, GPU sats two memory steps less", "per_node_shrink": "Hybrid by node, noise-shrunk mean",
         "per_node_all": "Hybrid by node, HO-FL's rule + search", "static_shrink": "Static cuts, noise-shrunk mean",
         "static_all": "Static cuts, HO-FL's rule + search", "ideal_avg": "Ideal centralised (served average)",
         "backbone_avg": "Backbone only (served average)", "per_node_avg": "Hybrid by node (served average)",
         "revised_avg": "Revised (served average)", "all_avg": "Revised, HO-FL's rule (served average)",
         "all_noz": "HO-FL's rule, no forward-only sats", "all_hmore": "HO-FL's rule, GPU sats one memory step more",
         "all_hless": "HO-FL's rule, GPU sats one memory step less"}


def launched_step(root):
    """The server step the runs of a session were launched with (one step for all of them), from their configs."""
    steps = {json.loads(path.read_text()).get("server_lr") for path in (root / "runs").glob("*/config.json")}
    return steps.pop() if len(steps) == 1 else None


def sessions(results):
    """``{name: (session, data)}`` for every session folder under ``results`` that can be built."""
    found = {}
    roots = {name: results / name for name in ("hpc1", "hpc2", "hpc3", "hpc4", "hpc5", "e3", "hpc6", "hpc7", "hpc8", "hpc9", "e3r", "hpc10",
                                               "hpc11", "hpc12", "hpc13", "hpc14", "hpc15", "hpc16", "hpc17", "hpc18", "hpc19", "hpc20",
                                               "hpc21", "hpc22", "hpc23", "hpc24", "hpc25", "hpc26", "hpc27", "hpc28", "hpc29", "hpc30", "hpc31",
                                               "hpc32", "hpc33", "hpc34", "hpc35", "hpc36", "hpc37", "hpc38", "hpc39", "hpc40", "hpc41", "hpc42", "hpc43", "hpc44", "hpc45", "hpc46", "hpc47", "hpc48")}
    builders = {"hpc1": lambda: S.hpc1(), "hpc2": lambda: S.hpc2(), "hpc4": lambda: S.hpc4(),
                "hpc3": lambda: S.hpc3(R.steps_from(roots["hpc2"], S.hpc2())),
                "hpc5": lambda: S.hpc5({**R.steps_from(roots["hpc2"], S.hpc2()), **R.steps_from(roots["hpc4"], S.hpc4())}),
                "e3": lambda: S.e3(launched_step(roots["e3"]) or R.steps_from(roots["hpc2"], S.hpc2())[("t2", "revised")]),
                "hpc6": lambda: S.hpc6(R.steps_from(roots["hpc2"], S.hpc2())), "hpc7": lambda: S.hpc7(),
                "hpc8": lambda: S.hpc8(R.steps_from(roots["hpc4"], S.hpc4())), "hpc9": lambda: S.hpc9(R.steps_from(roots["hpc4"], S.hpc4())),
                "e3r": lambda: S.e3r(launched_step(roots["e3r"]) or R.steps_from(roots["hpc4"], S.hpc4())[("t3", "revised+hr")]),
                "hpc10": lambda: S.hpc10({**R.steps_from(roots["hpc2"], S.hpc2()), **R.steps_from(roots["hpc4"], S.hpc4())}),
                "hpc11": lambda: S.hpc11(R.steps_from(roots["hpc4"], S.hpc4())),
                "hpc12": lambda: S.hpc12(R.steps_from(roots["hpc11"], S.hpc11(R.steps_from(roots["hpc4"], S.hpc4())))),
                "hpc13": lambda: S.hpc13(), "hpc14": lambda: S.hpc14(R.steps_from(roots["hpc13"], S.hpc13())),
                "hpc15": lambda: S.hpc15(), "hpc16": lambda: S.hpc16(R.steps_from(roots["hpc15"], S.hpc15())),
                "hpc17": lambda: S.hpc17(R.steps_from(roots["hpc4"], S.hpc4())), "hpc18": lambda: S.hpc18(R.steps_from(roots["hpc4"], S.hpc4())),
                "hpc19": lambda: S.hpc19(), "hpc20": lambda: S.hpc20(R.steps_from(roots["hpc19"], S.hpc19())),
                "hpc21": lambda: S.hpc21(R.steps_from(roots["hpc4"], S.hpc4())), "hpc22": lambda: S.hpc22(),
                "hpc23": lambda: S.hpc23({**R.steps_from(roots["hpc4"], S.hpc4()), **R.steps_from(roots["hpc13"], S.hpc13())}),
                "hpc24": lambda: S.hpc24(), "hpc25": lambda: S.hpc25(R.steps_from(roots["hpc24"], S.hpc24())),
                "hpc26": lambda: S.hpc26(), "hpc27": lambda: S.hpc27(R.steps_from(roots["hpc26"], S.hpc26())), "hpc28": lambda: S.hpc28(),
                "hpc29": lambda: S.hpc29(R.steps_from(roots["hpc28"], S.hpc28())),
                "hpc30": lambda: S.hpc30({**R.steps_from(roots["hpc2"], S.hpc2()), **R.steps_from(roots["hpc4"], S.hpc4()),
                                          **R.steps_from(roots["hpc26"], S.hpc26())}),
                "hpc31": lambda: S.hpc31({**R.steps_from(roots["hpc26"], S.hpc26()), **R.steps_from(roots["hpc28"], S.hpc28())}),
                "hpc32": lambda: S.hpc32({**R.steps_from(roots["hpc26"], S.hpc26()), **R.steps_from(roots["hpc28"], S.hpc28())}),
                "hpc33": lambda: S.hpc33({**R.steps_from(roots["hpc2"], S.hpc2()), **R.steps_from(roots["hpc4"], S.hpc4()),
                                          **R.steps_from(roots["hpc26"], S.hpc26())}),
                "hpc34": lambda: S.hpc34({**R.steps_from(roots["hpc2"], S.hpc2()), **R.steps_from(roots["hpc26"], S.hpc26()),
                                          **R.steps_from(roots["hpc28"], S.hpc28()),
                                          **R.steps_from(roots["hpc32"], S.hpc32({**R.steps_from(roots["hpc26"], S.hpc26()),
                                                                                  **R.steps_from(roots["hpc28"], S.hpc28())}))}),
                "hpc35": lambda: S.hpc35(R.steps_from(roots["hpc26"], S.hpc26())),
                "hpc36": lambda: S.hpc36({**R.steps_from(roots["hpc4"], S.hpc4()), **R.steps_from(roots["hpc26"], S.hpc26()),
                                          **R.steps_from(roots["hpc28"], S.hpc28())}),
                "hpc37": lambda: S.hpc37({**R.steps_from(roots["hpc2"], S.hpc2()), **R.steps_from(roots["hpc4"], S.hpc4()),
                                          **R.steps_from(roots["hpc26"], S.hpc26()), **R.steps_from(roots["hpc28"], S.hpc28()),
                                          **R.steps_from(roots["hpc32"], S.hpc32({**R.steps_from(roots["hpc26"], S.hpc26()),
                                                                                  **R.steps_from(roots["hpc28"], S.hpc28())}))}),
                "hpc38": lambda: S.hpc38(R.steps_of_five([roots[name] for name in ("hpc2", "hpc4", "hpc26", "hpc28", "hpc32")]),
                                         R.steps_of_five([roots[name] for name in ("hpc2", "hpc4", "hpc26", "hpc28", "hpc32")], "day")),
                "hpc39": lambda: S.hpc39({**R.steps_from(roots["hpc2"], S.hpc2()), **R.steps_from(roots["hpc28"], S.hpc28())}),
                "hpc40": lambda: S.hpc40(R.steps_from(roots["hpc26"], S.hpc26())),
                "hpc41": lambda: S.hpc41({**R.steps_from(roots["hpc2"], S.hpc2()), **R.steps_from(roots["hpc26"], S.hpc26()),
                                          **R.steps_from(roots["hpc28"], S.hpc28()),
                                          **R.steps_from(roots["hpc32"], S.hpc32({**R.steps_from(roots["hpc26"], S.hpc26()),
                                                                                  **R.steps_from(roots["hpc28"], S.hpc28())}))}),
                "hpc42": lambda: S.hpc42(R.steps_from(roots["hpc26"], S.hpc26())),
                "hpc43": lambda: S.hpc43({**R.steps_from(roots["hpc26"], S.hpc26()),
                                          **R.steps_from(roots["hpc42"], S.hpc42(R.steps_from(roots["hpc26"], S.hpc26())))}),
                "hpc44": lambda: S.hpc44(R.steps_of_five([roots[name] for name in ("hpc2", "hpc4", "hpc26", "hpc28", "hpc32")])),
                "hpc45": lambda: S.hpc45(R.steps_from(roots["hpc26"], S.hpc26())),
                "hpc46": lambda: S.hpc46(R.steps_of_five([roots[name] for name in ("hpc2", "hpc4", "hpc26", "hpc28", "hpc32")]),
                                         R.steps_of_five([roots[name] for name in ("hpc2", "hpc4", "hpc26", "hpc28", "hpc32")], "day")),
                "hpc47": lambda: S.hpc47(R.steps_of_five([roots[name] for name in ("hpc2", "hpc4", "hpc26", "hpc28", "hpc32")])),
                "hpc48": lambda: S.hpc48(*R.continued_steps([roots[name] for name in ("hpc2", "hpc4", "hpc26", "hpc28", "hpc32")], roots["hpc47"]))}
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
    for name in ("hpc2", "hpc4", "hpc7", "hpc15", "hpc22"):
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
    configs = ("ideal", "backbone", "backbone_mom90", "revised", "revised_nosearch", "revised_fixed90", "revised_restart90", "revised_trend", "revised_back", "full",
               "per_node")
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
                      linewidth=2.0 if config in ("revised_restart90", "revised_trend") else 1.2)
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
    for name in ("hpc2", "hpc4", "hpc7", "hpc11", "hpc15", "hpc19", "hpc22"):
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


MAIN_SOURCES = ("hpc3", "hpc5", "hpc8", "hpc10", "hpc12", "hpc16", "hpc17", "hpc18", "hpc20", "hpc21", "hpc23")      # one simulated day, test split: the seeds of a configuration may come from several
OURS = ("revised", "revised_restart90", "revised_trend", "revised_back")


def merged_main(found):
    """``{(task, config, head_rows): {"steps": set, "seeds": {seed: result}}}`` over every run of one simulated day on
    the test split with the usual data (no scarcity, no held-out class, no fault, the default within-plane spread)."""
    table = {}
    for name in MAIN_SOURCES:
        if name not in found:
            continue
        session, data = found[name]
        for run in session.runs:
            if run.hours != 24.0 or run.eval_split != "test" or run.zonly or run.pi_b or run.faults or run.satellite_alpha:
                continue
            result = data["runs"].get(run.label)
            if not R.usable(result):
                continue
            entry = table.setdefault((run.task, run.config + ("+3gs" if run.gs3 else ""), run.head_rows), {"steps": set(), "seeds": {}})
            entry["steps"].add(run.server_lr)
            entry["seeds"][run.seed] = {**result, "session": name}
    return table


def main_rows(table):
    """Per configuration: end accuracy and mean over the day (mean and spread over seeds; a diverged run counts with
    its last evaluation and is named), hours to 95% of the ideal run's mean end accuracy; paired contrasts of our
    configurations against every other over the seeds both have (brief v2, section 10.3)."""
    rows, contrasts = [], []

    def stats(values):
        values = [value for value in values if value is not None]
        return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "n": len(values)} if values else None

    for (task, config, rule), entry in sorted(table.items()):
        seeds = entry["seeds"]
        ideal = table.get((task, "ideal", rule))
        target = 0.95 * statistics.mean(result["final"] for result in ideal["seeds"].values()) if ideal else None
        reach = [next((hours for hours, value in result.get("curve", []) if value >= target), None) for result in seeds.values()] if target else []
        rows.append({"task": task, "config": config, "head_rows": rule, "steps": sorted(entry["steps"]), "seeds": sorted(seeds),
                     "sessions": sorted({result["session"] for result in seeds.values()}),
                     "diverged": sorted(seed for seed, result in seeds.items() if result["status"] == "DIVERGED"),
                     "final": stats([result["final"] for result in seeds.values()]), "auc": stats([result.get("auc") for result in seeds.values()]),
                     "reach_95": stats([value for value in reach if value is not None]), "never_reached": sum(value is None for value in reach) if target else None})
    results = {f"{task}|{config}|{rule}|{seed}": result for (task, config, rule), entry in table.items() for seed, result in entry["seeds"].items()}
    for (task, ours, rule), entry in sorted(table.items()):
        if ours not in OURS:
            continue
        for (task_b, other, rule_b), other_entry in sorted(table.items()):
            if task_b != task or rule_b != rule or other == ours:
                continue
            common = sorted(set(entry["seeds"]) & set(other_entry["seeds"]))
            if len(common) < 2:
                continue
            item = S.Contrast(f"{task}|{ours}|{other}|{rule}", tuple((seed, f"{task}|{ours}|{rule}|{seed}", f"{task}|{other}|{rule}|{seed}") for seed in common))
            result = R.contrast(item, results)
            result.update(task=task, ours=ours, other=other, head_rows=rule)
            contrasts.append(result)
    return rows, contrasts


def main_figures(plt, found, out):
    rows, contrasts = main_rows(merged_main(found))
    if not rows:
        return None
    tables = {}
    for task in ("t2", "t1", "t3"):
        for rule in (False, True):
            chosen = [row for row in rows if row["task"] == task and row["head_rows"] == rule and row["final"] and row["final"]["n"] >= 2]
            if not chosen:
                continue
            chosen.sort(key=lambda row: row["final"]["mean"])
            figure, axis = plt.subplots(figsize=(7.2, 0.32 * len(chosen) + 1.3))
            for index, row in enumerate(chosen):
                colour = COLOURS.get(row["config"].split("+")[0], ("#444444", "o", "-"))[0]
                mean, sd = 100 * row["final"]["mean"], 100 * row["final"]["sd"]
                axis.barh(index, mean, xerr=sd, color=colour, alpha=0.85, error_kw={"elinewidth": 0.8})
                note = f"{mean:.1f} ± {sd:.1f} (n={row['final']['n']}{', ' + str(len(row['diverged'])) + ' div.' if row['diverged'] else ''})"
                axis.text(mean + 0.4, index, note, va="center", fontsize=7)
            axis.set_yticks(range(len(chosen)))
            axis.set_yticklabels([SHORT.get(row["config"], row["config"].replace("+3gs", ", 3 stations")) for row in chosen], fontsize=7)
            axis.set_xlim(max(0, min(100 * row["final"]["mean"] for row in chosen) - 10), 100)
            axis.set_xlabel("Test accuracy after one simulated day, mean ± sd over seeds (%)")
            axis.set_title(f"{S.TASK_NAMES[task]}{', head rows by class' if rule else ''}: each method at its best server step")
            figure.tight_layout()
            suffix = "_hr" if rule else ""
            figure.savefig(out / f"main_{task}{suffix}.png")
            plt.close(figure)
            tables[f"{task}{suffix}"] = [row["config"] for row in chosen]
    (out / "main_table.md").write_text(main_markdown(rows, contrasts), encoding="utf-8")
    return {"rows": rows, "contrasts": [{key: value for key, value in item.items() if key != "diffs"} | {"diffs": [[seed, diff] for seed, diff, _, _ in item["diffs"]]}
                                        for item in contrasts], "figures": tables}


def main_markdown(rows, contrasts):
    """The main table across sessions in Chinese, for the analysis documents."""
    lines = ["# 主表：一个仿真日、测试集、各方法在自己最好的服务器步长下", "",
             "由 `experiments/sat/hpc/overview.py` 从 hpc3、hpc5、hpc8 的运行目录生成；同一配置的种子可能来自不同会话（见“会话”一栏）。", ""]
    for task in ("t2", "t3", "t1"):
        for rule in (False, True):
            chosen = [row for row in rows if row["task"] == task and row["head_rows"] == rule and row["final"]]
            if not chosen:
                continue
            chosen.sort(key=lambda row: -row["final"]["mean"])
            lines += [f"## {S.TASK_NAMES[task]}{'，分类头按类别平均' if rule else ''}", "",
                      "| 配置 | 步长 | 种子 | 结束时（%） | 全天平均（%） | 到理想 95% 的小时 | 会话 |", "| --- | --- | --- | --- | --- | --- | --- |"]
            for row in chosen:
                name = S.config_text(row["config"].replace("+3gs", ""), "+3gs" in row["config"]) if row["config"].replace("+3gs", "") in S.CONFIGS else row["config"]
                final = f"{100 * row['final']['mean']:.1f} ± {100 * row['final']['sd']:.1f}" + (f"（{len(row['diverged'])} 个发散）" if row["diverged"] else "")
                auc = f"{100 * row['auc']['mean']:.1f}" if row["auc"] else ""
                reach = (f"{row['reach_95']['mean']:.1f}" if row["reach_95"] else "") + (f"（{row['never_reached']} 个没到）" if row["never_reached"] else "")
                lines.append(f"| {name} | {', '.join(f'{step:g}' for step in row['steps'])} | {len(row['seeds'])} | {final} | {auc} | {reach} | {', '.join(row['sessions'])} |")
            lines.append("")
            chosen_contrasts = [item for item in contrasts if item["task"] == task and item["head_rows"] == rule]
            if chosen_contrasts:
                lines += ["配对比较（结束时准确率，个点；“成立”：每个种子的差都为正且平均差大于两倍标准误）：", "",
                          "| 比较 | 种子 | 平均差 | 标准误 | 判定 |", "| --- | --- | --- | --- | --- |"]
                for item in chosen_contrasts:
                    verdict = "成立" if item["holds"] else "反过来成立" if item["reversed"] else "无法判断"
                    se = f"{100 * item['se']:.2f}" if item["se"] is not None else ""
                    other = item["other"].replace("+3gs", "")
                    other = S.config_text(other, "+3gs" in item["other"]) if other in S.CONFIGS else item["other"]
                    lines.append(f"| {S.CONFIGS[item['ours']][2]} 对 {other} | {item['n']} | {100 * item['mean']:+.2f} | {se} | {verdict} |")
                lines.append("")
    return "\n".join(lines) + "\n"


def cost_figure(plt, found, out):
    """What each method spends for its accuracy over one simulated day (test split, no head rule, mean over seeds):
    bytes sent over all links of the constellation (laser, radio, ground) and the energy of a satellite (compute and
    transmit, averaged over the 120 satellites: per plane 1 backbone, 4 hybrid, 5 forward-only)."""
    table = merged_main(found)
    shares = {"B": 1, "H": 4, "Z": 5}
    points = {}
    for (task, config, rule), entry in table.items():
        if rule:
            continue
        sent, energy, accuracy = [], [], []
        for seed, result in entry["seeds"].items():
            summary = R.read_json(out.parent / result["session"] / "runs" / result["label"] / "summary.json")
            if not summary or not summary.get("bytes_per_day"):
                continue
            sent.append(sum(summary["bytes_per_day"].values()) / 1e9)
            parts = summary["energy_wh_per_satellite_day"]
            energy.append(sum(shares[kind] * (parts["compute"].get(kind, 0.0) + parts["transmit"].get(kind, 0.0)) for kind in shares) / sum(shares.values()))
            accuracy.append(100 * result["final"])
        if accuracy:
            points[task, config] = {"gb_per_day": statistics.mean(sent), "wh_per_satellite_day": statistics.mean(energy),
                                    "accuracy": statistics.mean(accuracy), "seeds": len(accuracy)}
    tasks = [task for task in ("t3", "t2", "t1") if any(key[0] == task for key in points)]
    if not tasks:
        return None
    figure, axes = plt.subplots(2, len(tasks), figsize=(4.6 * len(tasks), 7.0), squeeze=False)
    for column, task in enumerate(tasks):
        chosen = {config: point for (t, config), point in points.items() if t == task}
        for row, (field, label) in enumerate((("gb_per_day", "GB sent per simulated day, whole constellation"),
                                              ("wh_per_satellite_day", "Wh per satellite per simulated day"))):
            axis = axes[row][column]
            for config, point in chosen.items():
                colour, marker, _ = COLOURS.get(config.split("+")[0], ("#444444", "o", "-"))
                axis.scatter(point[field], point["accuracy"], color=colour, marker=marker, s=40, zorder=3)
                axis.annotate(SHORT.get(config, config.replace("+3gs", ", 3 st.")), (point[field], point["accuracy"]), fontsize=5.5,
                              xytext=(3, 2), textcoords="offset points")
            axis.set_xlabel(label)
            axis.set_ylabel("Test accuracy after a day (%)")
            if field == "gb_per_day":
                axis.set_xscale("symlog", linthresh=1.0)
            axis.set_title(f"{S.TASK_NAMES[task]}: accuracy against {'traffic' if row == 0 else 'energy'}")
    figure.tight_layout()
    figure.savefig(out / "cost.png")
    plt.close(figure)
    return {f"{task}:{config}": point for (task, config), point in points.items()}


def curve_figure(plt, found, out):
    """Accuracy over the simulated day, mean over seeds, each method at its selected step: EuroSAT and HumAID without
    and RESISC45 with the head rule (the configurations of the main table)."""
    table = merged_main(found)
    configs = ("ideal", "backbone", "backbone_mom90", "zo_flood", "neighbour", "ground", "per_node", "per_node_brief", "static", "revised", "revised_nosearch")
    panels = [(task, rule) for task, rule in (("t3", True), ("t2", False), ("t1", False)) if any(key[0] == task and key[2] == rule for key in table)]
    if not panels:
        return None
    figure, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 3.9), squeeze=False)
    summary = {}
    for axis, (task, rule) in zip(axes[0], panels):
        for config in configs:
            entry = table.get((task, config, rule))
            curves = [result["curve"] for result in entry["seeds"].values() if result.get("curve")] if entry else []
            if len(curves) < 2:
                continue
            length = min(len(curve) for curve in curves)
            hours = [curves[0][index][0] for index in range(length)]
            mean = [100 * statistics.mean(curve[index][1] for curve in curves) for index in range(length)]
            colour, marker, style = COLOURS[config]
            axis.plot(hours, mean, color=colour, linestyle=style, linewidth=2.0 if config == "revised" else 1.1, label=f"{SHORT[config]} (n={len(curves)})")
            summary[f"{task}{'+hr' if rule else ''}:{config}"] = list(zip(hours, mean))
        axis.set_xlabel("Simulated hours")
        axis.set_ylabel("Test accuracy, mean over seeds (%)")
        axis.set_title(f"{S.TASK_NAMES[task]}{', head rows by class' if rule else ''}: accuracy over a day", fontsize=9)
        axis.legend(loc="lower right", fontsize=6)
    figure.tight_layout()
    figure.savefig(out / "curves.png")
    plt.close(figure)
    return summary


def long_figure(plt, found, out):
    """Two simulated days (hpc9, RESISC45 with the head rule, three seeds): does the backbone-only method catch up
    given time? Accuracy over the hours, mean over seeds, each method at its selected step."""
    if "hpc9" not in found:
        return None
    session, data = found["hpc9"]
    curves = {}
    for run in session.runs:
        result = data["runs"].get(run.label)
        if run.hours == 48.0 and R.usable(result) and result.get("curve"):
            curves.setdefault(run.config, []).append(result["curve"])
    if not curves:
        return None
    figure, axis = plt.subplots(figsize=(6.0, 3.9))
    summary = {}
    for config in ("ideal", "revised", "per_node", "backbone", "backbone_mom90"):
        if len(curves.get(config, [])) < 2:
            continue
        length = min(len(curve) for curve in curves[config])
        hours = [curves[config][0][index][0] for index in range(length)]
        mean = [100 * statistics.mean(curve[index][1] for curve in curves[config]) for index in range(length)]
        colour, marker, style = COLOURS[config]
        axis.plot(hours, mean, color=colour, linestyle=style, linewidth=2.0 if config == "revised" else 1.1,
                  label=f"{SHORT[config]} (n={len(curves[config])})")
        summary[config] = {"24h": next((value for hour, value in zip(hours, mean) if abs(hour - 24.0) < 1e-6), None), "48h": mean[-1]}
    axis.axvline(24.0, color="#999999", linewidth=0.8, linestyle=":")
    axis.set_xlabel("Simulated hours")
    axis.set_ylabel("Test accuracy, mean over seeds (%)")
    axis.set_title("RESISC45, head rows by class: two simulated days", fontsize=9)
    axis.legend(loc="lower right", fontsize=7)
    figure.tight_layout()
    figure.savefig(out / "two_days.png")
    plt.close(figure)
    return summary


def headline_figure(plt, found, out):
    """One page for the summary: (a) the paired gain of the revised method over the backbone-only method per task
    (main table, five seeds), (b) RESISC45 accuracy against the within-plane spread, (c) against scarce backbone
    satellites (baselines also at their re-selected steps), (d) the revised method against the other ways of
    aggregating without a ground server's help or with it (RESISC45 with the head rule, five seeds)."""
    table = merged_main(found)
    _, contrasts = main_rows(table)
    gains = []
    for task, rule, name in (("t2", False, "EuroSAT"), ("t1", False, "HumAID"), ("t3", False, "RESISC45"), ("t3", True, "RESISC45\n(head rows)")):
        item = next((c for c in contrasts if c["task"] == task and c["head_rows"] == rule and c["ours"] == "revised" and c["other"] == "backbone"), None)
        if item and item["n"]:
            gains.append((name, 100 * item["mean"], 100 * (item["se"] or 0.0), item["holds"]))
    if not gains:
        return None
    figure, axes = plt.subplots(1, 4, figsize=(18.0, 3.9))
    axis = axes[0]
    axis.bar(range(len(gains)), [g for _, g, _, _ in gains], yerr=[2 * e for _, _, e, _ in gains], color=["#6a4ce2" if h else "#b9b0f0" for *_, h in gains],
             capsize=3)
    for index, (_, gain, _, holds) in enumerate(gains):
        axis.text(index, gain + 0.6, f"{gain:+.1f}{'' if holds else ' (n.s.)'}", ha="center", fontsize=8)
    axis.axhline(0, color="#444444", linewidth=0.8)
    axis.set_xticks(range(len(gains)))
    axis.set_xticklabels([name for name, *_ in gains], fontsize=8)
    axis.set_ylabel("Revised minus backbone-only (points)")
    axis.set_title("(a) Gain grows with task difficulty (5 seeds, ±2 SE)", fontsize=9)
    summary = {"gain_by_task": {name.replace("\n", " "): {"mean": gain, "se": se, "holds": holds} for name, gain, se, holds in gains}}
    # (b) within-plane spread, RESISC45 with the head rule
    alpha_runs = {}
    for name in ("hpc9", "hpc11", "hpc16", "hpc17", "hpc18", "hpc23"):
        if name not in found:
            continue
        session, data = found[name]
        for run in session.runs:
            result = data["runs"].get(run.label)
            if run.task == "t3" and run.head_rows and run.satellite_alpha and R.usable(result) and run.hours == 24.0:
                alpha_runs.setdefault((run.config, run.satellite_alpha), {})[run.seed] = result["final"]
    for (task, config, rule), entry in table.items():
        if task == "t3" and rule and any(key[0] == config for key in alpha_runs):
            alpha_runs[config, 5.0] = {seed: result["final"] for seed, result in entry["seeds"].items() if seed in (42, 43, 44)}
    axis = axes[1]
    summary["alpha"] = {}
    for config in ("ideal", "revised", "per_node", "backbone"):
        points = sorted((alpha, values) for (c, alpha), values in alpha_runs.items() if c == config and values)
        if len(points) < 2:
            continue
        colour, marker, style = COLOURS[config]
        means = [100 * statistics.mean(values.values()) for _, values in points]
        axis.plot([alpha for alpha, _ in points], means, color=colour, marker=marker, linestyle=style, linewidth=2.0 if config == "revised" else 1.2, label=SHORT[config])
        summary["alpha"][config] = {f"{alpha:g}": mean for (alpha, _), mean in zip(points, means)}
    axis.set_xscale("log")
    axis.set_xlabel("Within-plane concentration α (small: weak satellites hold other classes)", fontsize=8)
    axis.set_ylabel("Test accuracy after a day (%)")
    axis.set_title("(b) RESISC45: the more the weak satellites' data differ", fontsize=9)
    axis.legend(fontsize=7)
    # (c) scarce backbone satellites, RESISC45 without the head rule
    usual = day_runs(found, lambda run: None if run.zonly or run.head_rows or run.task != "t3" else (run.config, run.pi_b if run.pi_b is not None else 0.5))
    retuned = {}
    for name in ("hpc14", "hpc23"):
        if name not in found:
            continue
        session, data = found[name]
        for run in session.runs:
            result = data["runs"].get(run.label)
            if run.task == "t3" and run.pi_b is not None and run.label.endswith("-retuned") and R.usable(result):
                retuned.setdefault((run.config, run.pi_b), {})[run.seed] = result
    axis = axes[2]
    summary["scarcity"] = {}
    for config in ("ideal", "revised", "per_node", "backbone"):
        points = {pi: seeds for (c, pi), seeds in usual.items() if c == config}
        if config in ("per_node", "backbone"):   # the baselines at the step re-selected for the scarce settings
            points.update({pi: seeds for (c, pi), seeds in retuned.items() if c == config})
        points = sorted(points.items())
        if len(points) < 2:
            continue
        colour, marker, style = COLOURS[config]
        means = [100 * statistics.mean(result["final"] for result in seeds.values()) for _, seeds in points]
        axis.plot([pi for pi, _ in points], means, color=colour, marker=marker, linestyle=style, linewidth=2.0 if config == "revised" else 1.2,
                  label=SHORT[config] + (" (step re-selected at 0.1, 0.05)" if config in ("per_node", "backbone") and retuned else ""))
        summary["scarcity"][config] = {f"{pi:g}": mean for (pi, _), mean in zip(points, means)}
    axis.set_xscale("log")
    axis.set_xticks([0.05, 0.1, 0.25, 0.5])
    axis.set_xticklabels(["0.05", "0.1", "0.25", "0.5"])
    axis.set_xlabel("Invitation probability of backbone satellites", fontsize=8)
    axis.set_ylabel("Test accuracy after a day (%)")
    axis.set_title("(c) RESISC45: when backbone satellites are scarce", fontsize=9)
    axis.legend(fontsize=7)
    # (d) ways of aggregating, RESISC45 with the head rule
    axis = axes[3]
    rows = []
    for config in ("ideal", "revised", "ground_revised+3gs", "ground_revised", "ground+3gs", "ground", "per_node", "backbone", "neighbour"):
        entry = table.get(("t3", config, True)) or (table.get(("t3", config, False)) if config == "neighbour" else None)
        if entry and len(entry["seeds"]) >= 2:
            values = [100 * result["final"] for result in entry["seeds"].values()]
            rows.append((config, statistics.mean(values), statistics.stdev(values)))
    rows.sort(key=lambda row: row[1])
    for index, (config, mean, sd) in enumerate(rows):
        colour = COLOURS.get(config.split("+")[0], ("#444444",))[0]
        axis.barh(index, mean, xerr=sd, color=colour, alpha=0.9, capsize=2)
        axis.text(mean + sd + 0.6, index, f"{mean:.1f}", va="center", fontsize=7)
    names = {"ground": "Ground server, 1 station (HO-FL)", "ground+3gs": "Ground server, 3 stations (HO-FL)",
             "ground_revised": "Ground server, 1 station, revised rules", "ground_revised+3gs": "Ground server, 3 stations, revised rules"}
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([names.get(config, SHORT.get(config, config)) for config, _, _ in rows], fontsize=7)
    axis.set_xlim(max(0, min(mean for _, mean, _ in rows) - 10), 100)
    axis.set_xlabel("Test accuracy after a day (%)")
    axis.set_title("(d) Ways to aggregate (RESISC45, head rows)", fontsize=9, loc="right")
    summary["aggregation"] = {config: mean for config, mean, _ in rows}
    figure.tight_layout()
    figure.savefig(out / "headline.png", dpi=150)
    plt.close(figure)
    return summary


def day_runs(found, keep):
    """``{key: {seed: result}}`` over the one-day test-split runs of hpc3, hpc5 and hpc8 that ``keep(run)`` maps to
    a key (``None``: left out)."""
    table = {}
    for name in MAIN_SOURCES:
        if name not in found:
            continue
        session, data = found[name]
        for run in session.runs:
            if run.hours != 24.0 or run.eval_split != "test" or run.faults or run.satellite_alpha or run.label.endswith("-retuned"):
                continue   # a step selected again for a scarce setting is drawn apart (scarcity_figure)
            key = keep(run)
            result = data["runs"].get(run.label)
            if key is None or not R.usable(result):
                continue
            table.setdefault(key, {})[run.seed] = result
    return table


def held_figure(plt, found, out):
    """The class held only by forward-only satellites (River), on EuroSAT and RESISC45: its accuracy per method."""
    table = day_runs(found, lambda run: (run.task, run.config, run.head_rows) if run.zonly else None)
    table = {key: seeds for key, seeds in table.items() if any(result.get("held_out") is not None for result in seeds.values())}
    tasks = [task for task in ("t2", "t3") if any(key[0] == task for key in table)]
    if not tasks:
        return None
    figure, axes = plt.subplots(1, len(tasks), figsize=(5.6 * len(tasks), 3.8), squeeze=False)
    summary = {}
    for axis, task in zip(axes[0], tasks):
        keys = sorted((key for key in table if key[0] == task), key=lambda key: (key[2], key[1]))
        labels = []
        for index, key in enumerate(keys):
            values = [100 * result["held_out"] for result in table[key].values() if result.get("held_out") is not None]
            finals = [100 * result["final"] for result in table[key].values()]
            colour = COLOURS[key[1]][0]
            axis.bar(index, statistics.mean(values), yerr=statistics.stdev(values) if len(values) > 1 else 0, color=colour, alpha=0.9 if key[2] else 0.45)
            axis.text(index, statistics.mean(values) + 2, f"{statistics.mean(values):.0f}", ha="center", fontsize=7)
            labels.append(f"{SHORT[key[1]]}{' (head rows)' if key[2] else ''}")
            summary[f"{task}:{key[1]}{'+hr' if key[2] else ''}"] = {"river": statistics.mean(values), "overall": statistics.mean(finals), "seeds": len(values)}
        axis.set_xticks(range(len(keys)))
        axis.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
        axis.set_ylim(0, 105)
        axis.set_ylabel("Test accuracy on River after a day (%)")
        axis.set_title(f"{S.TASK_NAMES[task]}: River held only by forward-only satellites")
    figure.tight_layout()
    figure.savefig(out / "held_out.png")
    plt.close(figure)
    return summary


def scarcity_figure(plt, found, out):
    """Fewer backbone satellites (their invitation probability from 0.5 down to 0.05): EuroSAT (hpc3) and RESISC45
    (hpc8; the point at 0.5 is the main comparison of hpc5 and hpc8)."""
    table = day_runs(found, lambda run: None if run.zonly or run.head_rows else (run.task, run.config, run.pi_b if run.pi_b is not None else 0.5))
    configs = ("ideal", "backbone", "backbone_mom90", "revised", "revised_nosearch", "revised_trend", "revised_fixed90", "static", "per_node")
    tasks = [task for task in ("t2", "t3") if any(key[0] == task and key[2] < 0.5 for key in table)]
    if not tasks:
        return None
    retuned = {}   # hpc14 (RESISC45) and hpc20 (EuroSAT): the scarce settings with each configuration's step selected again
    for name in ("hpc14", "hpc20", "hpc23"):
        if name not in found:
            continue
        session, data = found[name]
        for run in session.runs:
            result = data["runs"].get(run.label)
            if run.pi_b is not None and R.usable(result):
                retuned.setdefault((run.task, run.config, run.pi_b), {})[run.seed] = result
    figure, axes = plt.subplots(1, len(tasks), figsize=(5.6 * len(tasks), 3.8), squeeze=False)
    summary = {}
    for axis, task in zip(axes[0], tasks):
        for config in configs:
            points = sorted((pi, seeds) for (t, c, pi), seeds in table.items() if t == task and c == config)
            if len(points) < 2 or not any(pi < 0.5 for pi, _ in points):
                continue
            colour, marker, style = COLOURS[config]
            means = [100 * statistics.mean(result["final"] for result in seeds.values()) for _, seeds in points]
            spread = [100 * statistics.stdev(result["final"] for result in seeds.values()) if len(seeds) > 1 else 0 for _, seeds in points]
            axis.errorbar([pi for pi, _ in points], means, yerr=spread, color=colour, marker=marker, linestyle=style, label=SHORT[config], capsize=2)
            summary[f"{task}:{config}"] = {f"{pi:g}": {"mean": mean, "seeds": len(seeds)} for (pi, seeds), mean in zip(points, means)}
        for config in dict.fromkeys(S.SCARCE_RETUNE + S.SCARCE_RETUNE_T2):
            points = sorted((pi, seeds) for (t, c, pi), seeds in retuned.items() if t == task and c == config)
            if not points:
                continue
            colour, marker, _ = COLOURS[config]
            means = [100 * statistics.mean(result["final"] for result in seeds.values()) for _, seeds in points]
            axis.plot([pi for pi, _ in points], means, color=colour, marker=marker, markerfacecolor="white", linestyle="-.",
                      label=SHORT[config] + ", step re-selected")
            summary[f"{task}:{config}:retuned"] = {f"{pi:g}": {"mean": mean, "seeds": len(seeds)} for (pi, seeds), mean in zip(points, means)}
        axis.set_xscale("log")
        axis.set_xticks([0.05, 0.1, 0.25, 0.5])
        axis.set_xticklabels(["0.05", "0.1", "0.25", "0.5"])
        axis.set_xlabel("Invitation probability of backbone satellites")
        axis.set_ylabel("Test accuracy after a day (%)")
        axis.set_title(f"{S.TASK_NAMES[task]}: fewer backbone satellites")
        axis.legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(out / "scarcity.png")
    plt.close(figure)
    return summary


def regime_figure(plt, found, out):
    """Where the hybrid order pays off (hpc6 on EuroSAT and HumAID, hpc9 on RESISC45): the end accuracy against the
    within-plane concentration (the default 5 from the main table), and against the hybrid satellites' memory."""
    alpha_runs = {}
    for name in ("hpc6", "hpc9", "hpc10", "hpc11", "hpc16", "hpc17", "hpc18", "hpc23"):
        if name not in found:
            continue
        session, data = found[name]
        for run in session.runs:
            result = data["runs"].get(run.label)
            if run.satellite_alpha and R.usable(result) and result["status"] != "DIVERGED" and run.hours == 24.0:
                alpha_runs.setdefault((run.task, run.config, run.head_rows, run.satellite_alpha), {})[run.seed] = result["final"]
    if not alpha_runs:
        return None
    main = merged_main(found)
    for (task, config, rule), entry in main.items():   # the default concentration, on the seeds the sweep used
        if any(key[:3] == (task, config, rule) for key in alpha_runs):
            seeds = {seed for key, values in alpha_runs.items() if key[:3] == (task, config, rule) for seed in values}
            values = {seed: result["final"] for seed, result in entry["seeds"].items() if seed in seeds}
            if values:
                alpha_runs[task, config, rule, 5.0] = values
    panels = sorted({(task, rule) for task, _, rule, _ in alpha_runs}, key=lambda key: ("t2", "t3", "t1").index(key[0]))
    memory = {}
    if "hpc6" in found:
        session, data = found["hpc6"]
        for run in session.runs:
            result = data["runs"].get(run.label)
            if run.config in ("revised_hmore", "revised_hless", "revised_hless2", "nosearch_hmore", "nosearch_hless", "nosearch_hless2") and R.usable(result):
                memory.setdefault(run.config, {})[run.seed] = result["final"]
        for config in ("revised", "revised_nosearch"):
            entry = main.get(("t2", config, False))
            if entry:
                memory[config] = {seed: result["final"] for seed, result in entry["seeds"].items() if seed in (42, 43, 44)}
    figure, axes = plt.subplots(1, len(panels) + (1 if memory else 0), figsize=(4.6 * (len(panels) + (1 if memory else 0)), 3.6), squeeze=False)
    summary = {"alpha": {}, "memory": {}}
    for axis, (task, rule) in zip(axes[0], panels):
        for config in ("ideal", "backbone", "backbone_mom90", "revised", "revised_nosearch", "revised_trend", "revised_noz", "revised_ztop", "static",
                       "per_node"):
            points = sorted((alpha, values) for (t, c, r, alpha), values in alpha_runs.items() if t == task and c == config and r == rule)
            if not points:
                continue
            colour, marker, style = COLOURS[config]
            means = [100 * statistics.mean(values.values()) for _, values in points]
            axis.plot([alpha for alpha, _ in points], means, color=colour, marker=marker, linestyle=style, label=SHORT[config])
            summary["alpha"][f"{task}{'+hr' if rule else ''}:{config}"] = {f"{alpha:g}": {"mean": mean, "seeds": len(values)} for (alpha, values), mean in zip(points, means)}
        seeds = max((len(values) for (t, _, r, _), values in alpha_runs.items() if t == task and r == rule), default=0)
        axis.set_xscale("log")
        axis.set_xlabel("Within-plane concentration α (small: weak satellites hold other classes)")
        axis.set_ylabel("Test accuracy after a day (%)")
        axis.set_title(f"{S.TASK_NAMES[task]}{', head rows' if rule else ''}: data spread in a plane ({seeds} seed{'s' if seeds > 1 else ''})", fontsize=8)
        axis.legend(fontsize=6)
    if memory:
        axis = axes[0][-1]
        levels = ("hmore", "", "hless", "hless2")
        for family, colour, style in (("revised", "#6a4ce2", "-"), ("nosearch", "#6a4ce2", ":")):
            names = [(f"{family}_{level}" if level else ("revised" if family == "revised" else "revised_nosearch")) for level in levels]
            means = [100 * statistics.mean(memory[name].values()) if memory.get(name) else None for name in names]
            xs = [index for index, mean in enumerate(means) if mean is not None]
            axis.plot(xs, [means[index] for index in xs], color=colour, linestyle=style, marker="X", label="Revised" + (", no search" if family == "nosearch" else ""))
            summary["memory"][family] = dict(zip(["one more", "default", "one less", "two less"], means))
        axis.set_xticks(range(4))
        axis.set_xticklabels(["one step\nmore", "default", "one step\nless", "two steps\nless"])
        axis.set_xlabel("Memory of the hybrid (GPU) satellites")
        axis.set_ylabel("Test accuracy after a day (%)")
        axis.set_title("EuroSAT: how many blocks hybrid satellites backpropagate", fontsize=8)
        axis.legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(out / "regime.png")
    plt.close(figure)
    return summary


LADDER_SETTINGS = (("a0.1", "Within-plane α=0.1, head rows"), ("a0.5", "Within-plane α=0.5, head rows"), ("usual", "Usual data, head rows"),
                   ("p0.1", "Backbone invited w.p. 0.1"), ("p0.05", "Backbone invited w.p. 0.05"))
LADDER_CONFIGS = ("revised_hless2", "revised_hless", "revised", "revised_hmore")   # blocks a GPU satellite trains when idle / imaging: 3/0, 6/3, 9/6, 12/9


def ladder_setting(run):
    """The setting of a RESISC45 run of one day on the test split for the memory figure, or ``None``."""
    if run.task != "t3" or run.hours != 24.0 or run.eval_split != "test" or run.zonly or run.gs3 or run.faults or run.label.endswith("-retuned"):
        return None
    if run.pi_b is None and run.head_rows:
        return "usual" if run.satellite_alpha is None else (f"a{run.satellite_alpha:g}" if run.satellite_alpha in (0.1, 0.5) else None)
    if run.pi_b in (0.1, 0.05) and not run.head_rows and run.satellite_alpha is None:
        return f"p{run.pi_b:g}"
    return None


def ladder_figure(plt, found, out):
    """How many blocks the hybrid (GPU) satellites train, where the method matters most (RESISC45, seeds 42 to 44):
    the cut ladder one step more, the default, one and two steps less (hpc21, with the default from hpc5, hpc8 and
    hpc9), and the static cut that never follows the orbit (hpc18 and the main table)."""
    if "hpc21" not in found:
        return None
    values = {}
    for name in ("hpc5", "hpc8", "hpc9", "hpc18", "hpc21", "hpc23"):
        if name not in found:
            continue
        session, data = found[name]
        for run in session.runs:
            setting = ladder_setting(run)
            result = data["runs"].get(run.label)
            if setting is None or run.seed not in (42, 43, 44) or run.config not in LADDER_CONFIGS + ("static", "backbone") or not R.usable(result):
                continue
            values.setdefault((setting, run.config), {})[run.seed] = 100 * result["final"]
    figure, axis = plt.subplots(1, 1, figsize=(6.4, 4.0))
    colours = ("#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#9467bd")
    summary = {}
    for (setting, text), colour in zip(LADDER_SETTINGS, colours):
        points = [(index, statistics.mean(values[setting, config].values()), len(values[setting, config]))
                  for index, config in enumerate(LADDER_CONFIGS) if values.get((setting, config))]
        if len(points) < 2:
            continue
        axis.plot([x for x, _, _ in points], [y for _, y, _ in points], color=colour, marker="o", label=text)
        static = values.get((setting, "static"))
        if static:
            axis.plot([1.5], [statistics.mean(static.values())], color=colour, marker="s", markerfacecolor="white", linestyle="none")
        summary[setting] = {config: {"mean": statistics.mean(values[setting, config].values()), "seeds": len(values[setting, config])}
                            for config in LADDER_CONFIGS + ("static", "backbone") if values.get((setting, config))}
    axis.plot([], [], color="#666666", marker="s", markerfacecolor="white", linestyle="none", label="Static cut (6 blocks, never moves)")
    axis.set_xticks(range(len(LADDER_CONFIGS)))
    axis.set_xticklabels(["two steps less\n(3 / 0 blocks)", "one step less\n(6 / 3)", "default\n(9 / 6)", "one step more\n(12 / 9)"], fontsize=7)
    axis.set_xlabel("Blocks a GPU satellite backpropagates when idle / imaging (of 12)")
    axis.set_ylabel("Test accuracy after a day (%)")
    axis.set_title("RESISC45: memory of the GPU satellites (3 seeds)", fontsize=9)
    axis.legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(out / "ladder.png")
    plt.close(figure)
    return summary


SHRINK_PAIRS = (   # (text, task, head rows, backbone invitation, within-plane spread, three stations, ours, compared with)
    ("RESISC45", "t3", False, None, None, False, "revised_shrink", "revised"),
    ("RESISC45, head rows", "t3", True, None, None, False, "revised_shrink", "revised"),
    ("EuroSAT", "t2", False, None, None, False, "revised_shrink", "revised"),
    ("HumAID", "t1", False, None, None, False, "revised_shrink", "revised"),
    ("RESISC45, head rows, spread 0.1", "t3", True, None, 0.1, False, "revised_shrink", "revised"),
    ("RESISC45, head rows, spread 0.5", "t3", True, None, 0.5, False, "revised_shrink", "revised"),
    ("EuroSAT, spread 0.1", "t2", False, None, 0.1, False, "revised_shrink", "revised"),
    ("EuroSAT, spread 0.5", "t2", False, None, 0.5, False, "revised_shrink", "revised"),
    ("HumAID, spread 0.1", "t1", False, None, 0.1, False, "revised_shrink", "revised"),
    ("RESISC45, backbone invited 0.1", "t3", False, 0.1, None, False, "revised_shrink", "revised"),
    ("RESISC45, backbone invited 0.05", "t3", False, 0.05, None, False, "revised_shrink", "revised"),
    ("EuroSAT, backbone invited 0.1", "t2", False, 0.1, None, False, "revised_shrink", "revised"),
    ("EuroSAT, backbone invited 0.05", "t2", False, 0.05, None, False, "revised_shrink", "revised"),
    ("RESISC45, GPU sats 2 memory steps less, backbone 0.1", "t3", False, 0.1, None, False, "shrink_hless2", "revised_hless2"),
    ("Ground, 1 station: vs mean over senders", "t3", True, None, None, False, "ground_shrink", "ground_revised"),
    ("Ground, 1 station: vs HO-FL's rule", "t3", True, None, None, False, "ground_shrink", "ground"),
    ("Ground, 3 stations: vs mean over senders", "t3", True, None, None, True, "ground_shrink", "ground_revised"),
    ("Ground, 3 stations: vs HO-FL's rule", "t3", True, None, None, True, "ground_shrink", "ground"),
)


def shrink_figure(plt, found, out, results):
    """The first-order mean shrunk by the measured noise scale against the mean over the senders (and on the ground
    against HO-FL's rule): (a) paired differences over the seeds every pair shares (one simulated day, test split,
    each configuration at its step selected with the usual data, no re-selection for a regime); (b) the noise scale
    the rounds measured, in orbit and on the ground (RESISC45 with the head rule, median over the seeds)."""
    if "hpc25" not in found:
        return None
    values, where = {}, {}
    for name, (session, data) in found.items():
        for run in session.runs:
            if run.hours != 24.0 or run.eval_split != "test" or run.faults or run.label.endswith("-retuned") or run.zonly:
                continue
            result = data["runs"].get(run.label)
            if not R.usable(result):
                continue
            key = (run.task, run.config, run.head_rows, run.pi_b, run.satellite_alpha, run.gs3)
            if run.seed not in values.setdefault(key, {}):
                values[key][run.seed] = 100 * result["final"]
                where[key, run.seed] = (name, run.label)
    rows, summary = [], {}
    for text, task, rule, pi_b, alpha, gs3, ours, other in SHRINK_PAIRS:
        a = values.get((task, ours, rule, pi_b, alpha, gs3), {})
        b = values.get((task, other, rule, pi_b, alpha, gs3), {})
        seeds = sorted(set(a) & set(b))
        if len(seeds) < 2:
            continue
        diffs = [a[seed] - b[seed] for seed in seeds]
        mean = statistics.mean(diffs)
        se = statistics.stdev(diffs) / len(diffs) ** 0.5
        holds = all(d > 0 for d in diffs) and mean > 2 * se
        reverse = all(d < 0 for d in diffs) and -mean > 2 * se
        rows.append((text, mean, se, holds, reverse, len(seeds)))
        summary[text] = {"seeds": seeds, "ours": statistics.mean(a[s] for s in seeds), "other": statistics.mean(b[s] for s in seeds),
                         "diffs": diffs, "mean": mean, "se": se, "holds": holds, "reversed": reverse,
                         "runs": [where[(task, ours, rule, pi_b, alpha, gs3), s] for s in seeds]}
    if not rows:
        return None
    figure, axes = plt.subplots(1, 2, figsize=(14.0, 0.32 * len(rows) + 1.6), gridspec_kw={"width_ratios": [1.5, 1.0]})
    axis = axes[0]
    for index, (text, mean, se, holds, reverse, n) in enumerate(reversed(rows)):
        colour = "#0097a7" if holds else ("#c0392b" if reverse else "#b0bec5")
        axis.barh(index, mean, xerr=2 * se, color=colour, capsize=2)
        axis.text(max(mean + 2 * se, 0) + 0.4, index, f"{mean:+.1f} ({n})", va="center", fontsize=7)
    axis.axvline(0, color="#333333", linewidth=0.8)
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([row[0] for row in reversed(rows)], fontsize=7)
    axis.set_xlabel("Noise-shrunk mean minus the compared rule (points, ±2 SE; seeds in brackets)")
    axis.set_title("(a) Paired difference after a day (teal: holds for every seed, red: reversed)", fontsize=9)
    axis = axes[1]
    curves = (("In orbit", "t3-revised_shrink-hr-s{}", "#0097a7"), ("Ground, 3 stations", "t3-ground_shrink-3gs-hr-s{}", "#555555"),
              ("Ground, 1 station", "t3-ground_shrink-hr-s{}", "#999999"))
    drawn = False
    for text, pattern, colour in curves:
        per_round = {}
        for seed in range(42, 47):
            path = results / "hpc25" / "runs" / pattern.format(seed) / "rounds.jsonl"
            if not path.exists():
                continue
            for line in path.read_text().splitlines():
                row = json.loads(line)
                scale = (row.get("search") or {}).get("noise_scale")
                per_round.setdefault(row["round"], []).append(scale if scale is not None else float("inf"))
        if not per_round:
            continue
        hours = [r / 6.0 for r in sorted(per_round)]
        medians = [statistics.median(per_round[r]) for r in sorted(per_round)]
        smooth = [statistics.median(medians[max(0, i - 3):i + 4]) for i in range(len(medians))]
        axis.plot(hours, [min(v, 1e3) for v in smooth], color=colour, label=text)
        drawn = True
    if drawn:
        axis.set_yscale("log")
        axis.set_xlabel("Simulated hour")
        axis.set_ylabel("Measured noise scale B (median over seeds)")
        axis.set_title("(b) How many senders a mean needs before signal equals noise", fontsize=9)
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(out / "shrink.png")
    plt.close(figure)
    return summary


RULES = (("revised", "revised_shrink", "revised_all"), ("revised_hless2", "shrink_hless2", "all_hless2"),
         ("ground_revised", "ground_shrink", "ground_line"))
RULE_SETTINGS = (   # (text, task, head rows, backbone invitation, within-plane spread, three stations, family index of RULES)
    ("RESISC45", "t3", False, None, None, False, 0), ("RESISC45, head rows", "t3", True, None, None, False, 0),
    ("EuroSAT", "t2", False, None, None, False, 0), ("HumAID", "t1", False, None, None, False, 0),
    ("RESISC45, head rows, spread 0.1", "t3", True, None, 0.1, False, 0), ("RESISC45, head rows, spread 0.5", "t3", True, None, 0.5, False, 0),
    ("EuroSAT, spread 0.1", "t2", False, None, 0.1, False, 0), ("EuroSAT, spread 0.5", "t2", False, None, 0.5, False, 0),
    ("HumAID, spread 0.1", "t1", False, None, 0.1, False, 0),
    ("RESISC45, backbone invited 0.1", "t3", False, 0.1, None, False, 0), ("RESISC45, backbone invited 0.05", "t3", False, 0.05, None, False, 0),
    ("EuroSAT, backbone invited 0.1", "t2", False, 0.1, None, False, 0), ("EuroSAT, backbone invited 0.05", "t2", False, 0.05, None, False, 0),
    ("RESISC45, GPU sats 2 memory steps less, backbone 0.1", "t3", False, 0.1, None, False, 1),
    ("Ground, 1 station, head rows", "t3", True, None, None, False, 2), ("Ground, 3 stations, head rows", "t3", True, None, None, True, 2),
)
RULE_NAMES = ("Mean over senders", "Noise-shrunk mean", "HO-FL's rule + search")
RULE_COLOURS = ("#6a4ce2", "#0097a7", "#5d4037")


def rules_figure(plt, found, out):
    """The three first-order rules side by side (mean over the senders, noise-shrunk mean, HO-FL's rule; all with the
    step search, each at the step selected with the usual data): (a) test accuracy after a day, the mean over the seeds
    the three share; (b) the paired difference of the shrunk mean and HO-FL's rule, which tells whether measuring the
    noise adds anything beyond dividing by all participants."""
    if "hpc27" not in found:
        return None
    values = {}
    for name, (session, data) in found.items():
        for run in session.runs:
            if run.hours != 24.0 or run.eval_split != "test" or run.faults or run.label.endswith("-retuned") or run.zonly:
                continue
            result = data["runs"].get(run.label)
            if R.usable(result):
                values.setdefault((run.task, run.config, run.head_rows, run.pi_b, run.satellite_alpha, run.gs3), {}).setdefault(
                    run.seed, (100 * result["final"], name, run.label))
    rows, summary = [], {}
    for text, task, rule, pi_b, alpha, gs3, family in RULE_SETTINGS:
        found_values = [values.get((task, config, rule, pi_b, alpha, gs3), {}) for config in RULES[family]]
        seeds = sorted(set.intersection(*(set(v) for v in found_values)))
        if len(seeds) < 2:
            continue
        means = [statistics.mean(v[s][0] for s in seeds) for v in found_values]
        diffs = [found_values[1][s][0] - found_values[2][s][0] for s in seeds]
        mean, se = statistics.mean(diffs), statistics.stdev(diffs) / len(diffs) ** 0.5
        holds, reverse = all(d > 0 for d in diffs) and mean > 2 * se, all(d < 0 for d in diffs) and -mean > 2 * se
        rows.append((text, means, mean, se, holds, reverse, len(seeds)))
        summary[text] = {"seeds": seeds, "means": dict(zip(RULE_NAMES, means)), "shrunk_minus_all": diffs, "mean": mean, "se": se,
                         "holds": holds, "reversed": reverse,
                         "runs": {RULE_NAMES[i]: [found_values[i][s][1:] for s in seeds] for i in range(3)}}
    if not rows:
        return None
    figure, axes = plt.subplots(1, 2, figsize=(14.0, 0.34 * len(rows) + 1.8), gridspec_kw={"width_ratios": [1.4, 1.0]})
    axis = axes[0]
    for index, (text, means, *_rest) in enumerate(reversed(rows)):
        axis.plot([min(means), max(means)], [index, index], color="#cccccc", linewidth=1.0, zorder=1)
        for value, colour, marker in zip(means, RULE_COLOURS, ("X", "p", "o")):
            axis.scatter([value], [index], color=colour, marker=marker, s=34, zorder=2)
    for name, colour, marker in zip(RULE_NAMES, RULE_COLOURS, ("X", "p", "o")):
        axis.scatter([], [], color=colour, marker=marker, label=name)
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([row[0] for row in reversed(rows)], fontsize=7)
    axis.set_xlabel("Test accuracy after a day (%), mean over the seeds all three share")
    axis.set_title("(a) Three first-order rules, all with the step search", fontsize=9)
    axis.legend(fontsize=7, loc="lower left")
    axis.grid(axis="x", alpha=0.3)
    axis = axes[1]
    for index, (text, means, mean, se, holds, reverse, n) in enumerate(reversed(rows)):
        colour = "#0097a7" if holds else ("#5d4037" if reverse else "#b0bec5")
        axis.barh(index, mean, xerr=2 * se, color=colour, capsize=2)
        axis.text(max(mean + 2 * se, 0) + 0.3, index, f"{mean:+.1f} ({n})", va="center", fontsize=7)
    axis.axvline(0, color="#333333", linewidth=0.8)
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([])
    axis.set_xlabel("Noise-shrunk mean minus HO-FL's rule (points, ±2 SE; seeds in brackets)")
    axis.set_title("(b) Does measuring the noise add anything? (teal / brown: holds for every seed)", fontsize=9)
    for axis in axes:
        axis.set_ylim(-0.6, len(rows) - 0.4)
    figure.tight_layout()
    figure.savefig(out / "rules.png")
    plt.close(figure)
    return summary


REACH = (("ideal", "hpc5", "t3-ideal-hr-s42"), ("revised", "hpc5", "t3-revised-hr-s42"), ("static", "hpc5", "t3-static-hr-s42"),
         ("ground+3gs", "hpc12", "t3-ground-3gs-hr-s42"), ("per_node", "hpc5", "t3-per_node-hr-s42"), ("backbone", "hpc5", "t3-backbone-hr-s42"),
         ("ground", "hpc12", "t3-ground-hr-s42"))


def reach_figure(plt, found, out, results):
    """Whose data reach which block (RESISC45 with the head rule, seed 42, one day): from the ledger of a run, the
    first-order updates that were used, counted for every block a participant trains (its cut and everything above,
    the head included). One row per method: the number of distinct satellites whose updates reached each block, and
    on the right the method's accuracy (five seeds with the usual data; three seeds with within-plane spread 0.1)."""
    import matplotlib.colors as mcolors

    table = merged_main(found)
    spread = {}
    for name in ("hpc9", "hpc18", "hpc23"):
        if name in found:
            session, data = found[name]
            for run in session.runs:
                result = data["runs"].get(run.label)
                if run.task == "t3" and run.head_rows and run.satellite_alpha == 0.1 and R.usable(result):
                    spread.setdefault(run.config, []).append(100 * result["final"])
    rows, summary = [], {}
    for config, session, label in REACH:
        path = results / session / "runs" / label / "ledger.jsonl"
        if not path.exists():
            continue
        used = [row for row in R.read_jsonl(path) if row["first_order_used"]]
        blocks = 13   # ViT-B: twelve blocks and the head; a cut of 12 trains the head only
        satellites = [len({row["sid"] for row in used if row["cut"] <= block}) for block in range(blocks)]
        participations = [sum(row["cut"] <= block for row in used) for block in range(blocks)]
        entry = table.get(("t3", config, True))
        accuracy = 100 * statistics.mean(result["final"] for result in entry["seeds"].values()) if entry else None
        hard = statistics.mean(spread[config]) if spread.get(config) else None
        name = {"ground": "Ground server, 1 station (HO-FL)", "ground+3gs": "Ground server, 3 stations (HO-FL)"}.get(config) or SHORT[config]
        rows.append((name, satellites, accuracy, hard))
        summary[config] = {"satellites": satellites, "participations": participations, "accuracy": accuracy, "accuracy_spread_0.1": hard}
    if not rows:
        return None
    figure, axis = plt.subplots(1, 1, figsize=(10.5, 0.55 * len(rows) + 1.6))
    matrix = [satellites for _, satellites, _, _ in rows]
    axis.imshow(matrix, cmap="Purples", norm=mcolors.LogNorm(vmin=8, vmax=160), aspect="auto")
    for i, (_, satellites, _, _) in enumerate(rows):
        for j, value in enumerate(satellites):
            axis.text(j, i, str(value), ha="center", va="center", fontsize=7, color="white" if value >= 60 else "#222222")
    axis.set_xticks(range(13))
    axis.set_xticklabels([str(index) for index in range(1, 13)] + ["head"], fontsize=7)
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([name for name, *_ in rows], fontsize=8)
    axis.set_xlabel("ViT block (1 = closest to the input): number of distinct satellites whose updates reached it in one simulated day")
    axis.grid(False)
    axis.text(13.0, -0.8, "accuracy\nusual | α=0.1", fontsize=7, ha="left", va="bottom")
    for i, (_, _, accuracy, hard) in enumerate(rows):
        axis.text(13.0, i, f"{accuracy:.1f} | {hard:.1f}" if hard is not None else f"{accuracy:.1f} |  –", fontsize=8, ha="left", va="center")
    axis.set_title("RESISC45, head rows: whose data reach which layer (seed 42; 120 satellites, 12 of them backbone)", fontsize=9)
    figure.tight_layout()
    figure.savefig(out / "reach.png")
    plt.close(figure)
    return summary


def class_shares(manifests, out):
    """From partition manifests (``<cache>/sat/manifests/t3-*.json``, copied from the cluster), the share of every
    class's training examples held by each kind of satellite, written to ``out/class_shares.json`` so that the
    figure can be drawn again without the manifests."""
    shares = {}
    for path in sorted(Path(manifests).glob("t3-*.json")):
        manifest = json.loads(path.read_text())
        classes = manifest["classes"]
        held = {kind: [0] * len(classes) for kind in "BHZ"}
        for record in manifest["satellites"]:
            for index, count in enumerate(record["label_counts"]):
                held[record["kind"]][index] += count
        total = [sum(held[kind][index] for kind in "BHZ") for index in range(len(classes))]
        shares[path.stem] = {"classes": classes, "examples": total,
                             **{kind: [held[kind][index] / total[index] if total[index] else None for index in range(len(classes))] for kind in "BHZ"}}
    (out / "class_shares.json").write_text(json.dumps(shares, indent=1) + "\n", encoding="utf-8")
    return shares


CLASS_PANELS = (("sa0.1", "hpc9", "-sa0.1", "Within-plane α=0.1"), ("sa0.5", "hpc9", "-sa0.5", "Within-plane α=0.5"), ("", "hpc5", "", "Usual data (α=5)"))


def classes_figure(plt, found, out, results):
    """Who learns the classes the backbone satellites barely hold (RESISC45, head rule, seeds 42 to 44): the classes
    of every seed in bins of the share of their training examples that backbone satellites hold, and the mean
    accuracy on them after a day. Needs ``class_shares.json`` (``--manifests``)."""
    path = out / "class_shares.json"
    if not path.exists():
        return None
    shares = json.loads(path.read_text())
    bins = ((0.0, 0.02, "<2%"), (0.02, 0.05, "2-5%"), (0.05, 0.1, "5-10%"), (0.1, 0.2, "10-20%"), (0.2, 1.01, "≥20%"))
    figure, axes = plt.subplots(1, len(CLASS_PANELS), figsize=(4.6 * len(CLASS_PANELS), 3.8), squeeze=False)
    summary = {}
    for axis, (tag, session, suffix, title) in zip(axes[0], CLASS_PANELS):
        counts = None
        for config in ("ideal", "revised", "per_node", "backbone"):
            points = []
            for seed in (42, 43, 44):
                key = f"t3-base-{tag}-s{seed}" if tag else f"t3-base-s{seed}"
                evals = results / session / "runs" / f"t3-{config}-hr-s{seed}{suffix}" / "eval.jsonl"
                if key not in shares or not evals.exists():
                    continue
                rows = [row for row in R.read_jsonl(evals) if not row.get("final")]
                accuracy = ((rows[-1].get("groups") or [{}])[0]).get("per_class_accuracy") or []
                points += [(shares[key]["B"][index], 100 * value) for index, value in enumerate(accuracy) if value is not None and shares[key]["B"][index] is not None]
            if not points:
                continue
            colour, marker, _ = COLOURS[config]
            means = [(index, statistics.mean(y for x, y in points if lo <= x < hi), sum(lo <= x < hi for x, _ in points))
                     for index, (lo, hi, _) in enumerate(bins) if any(lo <= x < hi for x, _ in points)]
            axis.plot([i for i, _, _ in means], [y for _, y, _ in means], color=colour, marker=marker, linewidth=2.2 if config == "revised" else 1.3,
                      label=SHORT[config])
            counts = counts or {i: n for i, _, n in means}
            summary[f"{tag or 'sa5'}:{config}"] = [{"bin": bins[i][2], "mean_accuracy": y, "classes": n} for i, y, n in means]
        axis.set_xticks(range(len(bins)))
        axis.set_xticklabels([f"{label}\n({counts.get(i, 0)} classes)" if counts else label for i, (_, _, label) in enumerate(bins)], fontsize=7)
        axis.set_ylim(0, 102)
        axis.set_xlabel("Share of a class's training examples held by backbone satellites")
        axis.set_ylabel("Accuracy on the class after a day (%)")
        axis.set_title(f"RESISC45, head rows, {title}\n(45 classes × 3 seeds)", fontsize=8)
        axis.legend(fontsize=6, loc="lower right")
    figure.tight_layout()
    figure.savefig(out / "classes.png")
    plt.close(figure)
    return summary


def fault_figure(plt, found, out, name="e3", filename="faults.png"):
    """E3 in two panels: the test accuracy after a day under every fault, with and without protection (a diverged run
    is counted apart and named above its bar), and the curves of the worst faults on seed 42 with the number of
    distinct replicas the constellation held."""
    if name not in found:
        return None
    session, data = found[name]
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
    task = session.runs[0].task
    axis.set_title(f"(a) {S.TASK_NAMES[task]}{', head rows' if session.runs[0].head_rows else ''}, revised method, 3 seeds (div.: diverged, not in the bar)")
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
        rows = [row for row in R.read_jsonl(out.parent / name / "runs" / run.label / "eval.jsonl") if not row.get("final")]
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
    figure.savefig(out / filename)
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
    parser.add_argument("--manifests", type=Path, help="partition manifests (t3-*.json) to refresh overview/class_shares.json from")
    args = parser.parse_args(argv)
    out = args.results / "overview"
    out.mkdir(parents=True, exist_ok=True)
    if args.manifests:
        class_shares(args.manifests, out)
    found = sessions(args.results)
    plt = setup()
    summary = {"sessions": {name: {"runs": len(data["runs"]), "completed": sum(result["status"] == "COMPLETED" for result in data["runs"].values()),
                                   "launch": {key: data["launch"].get(key) for key in ("commit", "gpus", "started_at", "finished_at", "wall_s", "gpu_hours")}}
                            for name, (_, data) in found.items()}}
    for name, builder in (("step_sensitivity", lambda: step_figure(plt, found, out)), ("tuned_best", lambda: tuned_figure(plt, found, out)),
                          ("main", lambda: main_figures(plt, found, out)), ("cost", lambda: cost_figure(plt, found, out)),
                          ("curves", lambda: curve_figure(plt, found, out)), ("scarcity", lambda: scarcity_figure(plt, found, out)),
                          ("held_out", lambda: held_figure(plt, found, out)), ("regime", lambda: regime_figure(plt, found, out)), ("faults", lambda: fault_figure(plt, found, out)),
                          ("faults_t3", lambda: fault_figure(plt, found, out, "e3r", "faults_t3.png")),
                          ("two_days", lambda: long_figure(plt, found, out)), ("ladder", lambda: ladder_figure(plt, found, out)),
                          ("reach", lambda: reach_figure(plt, found, out, args.results)),
                          ("classes", lambda: classes_figure(plt, found, out, args.results)),
                          ("shrink", lambda: shrink_figure(plt, found, out, args.results)),
                          ("rules", lambda: rules_figure(plt, found, out)),
                          ("headline", lambda: headline_figure(plt, found, out)),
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
