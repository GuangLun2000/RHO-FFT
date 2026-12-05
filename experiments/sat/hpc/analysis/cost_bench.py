"""Measured cost of every compared method: GPU time, floating-point operations and memory per satellite class and
simulated day, from the benchmark of one participation of every kind (ho_fl.sat.bench, session bench1 on an MI355X)
and the ledgers of the test runs (every participation of a run maps to the operations it computed,
``bench.operation_of``). Usual data, test, a day, seeds 42 to 46; the accuracy is the served average where the run
records it, else the replica (the original baselines), as in baselines.py.

Two totals: as the simulation computes them (every operation by itself) and as a satellite would (a prober's pass at
the model it holds is the pass its head is trained from, or, on the text task without a head, its only use: so a
participation that trains the head and probes costs the probe, 3E forward passes, as policy.py charges it).
Usage: python cost_bench.py [--bench <dir with t1/ t2/ t3/>[,<dir with t4/>]] [--json out.json] [--figure out.png]
(default: bench1 and bench2 of 5_HPC_resluts_2; t4 is HumAID on SmolLM3-3B, measured in bench2)"""
import io, contextlib, json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
with contextlib.redirect_stdout(io.StringIO()):
    import table_final as T
    import baselines as B
from ho_fl.sat.bench import operation_of

FEEDBACK = Path(__file__).resolve().parents[4] / "colab_results_feedback"
ROOTS = (T.R, FEEDBACK / "5_HPC_resluts_2")   # the morning's sessions, then the afternoon's
CLASSES = ("B", "H", "Z")
COUNT = {"B": 12, "H": 48, "Z": 60}   # satellites of each class in the 120 of scenario s1
SEEDS = range(42, 47)
# Our method's cheaper forms, next to the rows of baselines.py: without the inference-chip satellites (hpc42, hpc43) and
# with the step search on one batch (hpc56)
ROWS = B.ROWS[:2] + (("all_probe1_avg", "我们的方法，只在一个批次上测步长", "混合阶（按层、跟着轨道）"),
                     ("all_noz_avg", "我们的方法，去掉推理芯片卫星", "混合阶（按层、跟着轨道）")) + B.ROWS[2:]
# Other numbers of local steps per participation, each after its row at 5 steps: our method at 2, 3 and 10 (hpc64,
# hpc65), the strong satellites alone at 14 (hpc57, hpc58), the ground server with three stations at 10 (hpc62, hpc63)
LADDER = (2, 3, 10)
MORE_STEPS = {"all_avg": tuple((f"all_avg-e{e}", f"我们的方法，每次参与 {e} 个本地步", "混合阶（按层、跟着轨道）") for e in LADDER),
              "backbone_avg": (("backbone_avg-e14", "只让强星训练，每次参与 14 个本地步", "纯一阶"),),
              "ground_line_avg-3gs": (("ground_line_avg-3gs-e10", "HO-FL 加我们的步长搜索和平均模型（3 个地面站），每次参与 10 个本地步", "混合阶（按层、固定）"),)}
ROWS = tuple(row for config_row in ROWS for row in ((config_row,) + MORE_STEPS.get(config_row[0], ())))


TASKS = B.TASKS + (("HumAID（SmolLM3-3B）", "t4-{c}-s{s}"),)   # hpc55: our method, three in-orbit baselines, the ideal, zeroth-order flooding


def label_pattern(pattern, task, config):
    """The label pattern and configuration of a row's runs: a configuration ending in -e<n> (local steps other than
    5) carries them just before the seed."""
    config = B.MOVED.get(task, {}).get(config, config)
    head, _, tail = config.rpartition("-e")
    if head and tail.isdigit():
        return pattern.replace("-s{s}", f"-e{tail}-s{{s}}"), head
    return pattern, config


def argument(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def find(label):
    for root in ROOTS:
        hits = sorted(Path(p) for p in root.glob(f"*/runs/{label}") if (Path(p) / "summary.json").exists() and not Path(p).parent.parent.name.startswith("e3"))
        if hits:
            return hits[0]
    return None


def load_bench(directories):
    out = {}
    for task, directory in ((task, directory) for directory in str(directories).split(",") for task in ("t1", "t2", "t3", "t4")):
        path = Path(directory) / task / "bench.json"
        if task in out:
            continue
        if path.exists():
            result = json.loads(path.read_text())
            result["by_key"] = {row["operation"]: row for row in result["rows"]}
            out[task] = result
    return out


def run_cost(run, bench):
    """Per class: participations, GPU seconds, FLOPs, the largest working memory of one participation (bytes; at full
    prompt length for the text task) per simulated day, and the operations that were missing from the benchmark."""
    config = json.loads((run / "config.json").read_text())
    variants = [part.strip() for part in config.get("variant", "").split(",")]
    search, depth, scale = "line" in variants or "line_b" in variants, bench["depth"], 24.0 / float(config["hours"])
    q_scale = (1 + config.get("q", 2)) / (1 + bench["q"])   # the zeroth-order part grows with the directions per step
    e_scale = int(config.get("E", bench["E"])) / bench["E"]   # every operation of a participation grows with its local steps
    keys = bench["by_key"]
    probe_batches = 1 if "probe1" in variants else 0
    totals = {k: {"participations": 0.0, "seconds": 0.0, "flops": 0.0, "seconds_shared": 0.0, "flops_shared": 0.0, "memory": 0,
                  "operations": {}} for k in CLASSES}
    missing = set()
    for line in (run / "ledger.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        kind, cut, zo = row["kind"], row["cut"], bool(row.get("zo"))
        probed = search and zo and row["round"] >= 1
        ops = operation_of(cut, zo, depth, search, probed)
        cell = totals[kind]
        cell["participations"] += scale
        for op in ops:
            got = keys.get(op)
            if got is None:
                missing.add(op)
                continue
            factor = (q_scale if got["zo"] and op != "head" else 1.0) * e_scale
            seconds = got["median_s"] * factor
            flops = got["flops"] * factor
            cell["seconds"] += scale * seconds
            cell["flops"] += scale * flops
            cell["operations"][op] = cell["operations"].get(op, 0) + scale
            if op == "head" and "probe" in ops:   # the probe's pass at the model is the one the head trains from
                if probe_batches and not bench.get("max_length"):   # vision: a probe on one batch shares one of the head's E passes
                    infer = keys["infer"]
                    cell["seconds_shared"] += scale * (seconds - infer["median_s"])
                    cell["flops_shared"] += scale * (flops - infer["flops"])
            elif op == "probe" and probe_batches:   # a probe on one of the E batches: 3 forward passes instead of 3E
                cell["seconds_shared"] += scale * seconds * probe_batches / bench["E"]
                cell["flops_shared"] += scale * flops * probe_batches / bench["E"]
            else:
                cell["seconds_shared"] += scale * seconds
                cell["flops_shared"] += scale * flops
            memory = got["working_bytes_full_length"] or got["working_bytes"] or 0
            cell["memory"] = max(cell["memory"], memory)
    return totals, missing, config


def links_energy(run, hours):
    """Per simulated day from the run's rounds: bytes per channel (laser, RF, ground) and the nominal energy of every
    class (compute and transmission, Wh, the whole class). The energy follows the simulator's nominal cost model,
    not the benchmark."""
    scale = 24.0 / hours
    out = {"bytes": {"laser": 0.0, "rf": 0.0, "ground": 0.0}, "compute_wh": {k: 0.0 for k in CLASSES}, "transmit_wh": {k: 0.0 for k in CLASSES}}
    for line in (run / "rounds.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for channel in out["bytes"]:
            out["bytes"][channel] += scale * float((row.get("bytes") or {}).get(channel) or 0)
        for k in CLASSES:
            out["compute_wh"][k] += scale * float((row.get("energy_compute_wh") or {}).get(k) or 0)
            out["transmit_wh"][k] += scale * float((row.get("energy_transmit_wh") or {}).get(k) or 0)
    return out


def accuracy(run):
    row = T.curve(run)[-1]
    return 100 * row.get("averaged_accuracy", row["accuracy"]), "averaged_accuracy" in row


def table(bench):
    out = {}
    for title, pattern in TASKS:
        task = pattern[:2]
        if task not in bench:
            continue
        rows = []
        for config, name, family in ROWS:
            label, label_config = label_pattern(pattern, task, config)
            costs, accs, served, missing, where, flows = [], [], [], set(), set(), []
            for seed in SEEDS:
                run = find(label.format(c=label_config, s=seed))
                if run is None:
                    continue
                totals, lost, run_config = run_cost(run, bench[task])
                costs.append(totals)
                flows.append(links_energy(run, float(run_config["hours"])))
                value, is_served = accuracy(run)
                accs.append(value)
                served.append(is_served)
                missing |= lost
                where.add(run.parent.parent.name)
            if not costs:
                continue
            mean = lambda key, k: statistics.mean(c[k][key] for c in costs)  # noqa: E731
            cells = {k: {"participations": mean("participations", k), "seconds": mean("seconds", k), "flops": mean("flops", k),
                         "seconds_shared": mean("seconds_shared", k), "flops_shared": mean("flops_shared", k),
                         "memory": max(c[k]["memory"] for c in costs),
                         "operations": {op: statistics.mean(c[k]["operations"].get(op, 0) for c in costs)
                                        for op in sorted({op for c in costs for op in c[k]["operations"]})}} for k in CLASSES}
            rows.append({"config": config, "name": name, "family": family, "seeds": len(costs), "accuracy": statistics.mean(accs),
                         "served": all(served), "classes": cells, "seconds": sum(cells[k]["seconds"] for k in CLASSES),
                         "flops": sum(cells[k]["flops"] for k in CLASSES), "seconds_shared": sum(cells[k]["seconds_shared"] for k in CLASSES),
                         "flops_shared": sum(cells[k]["flops_shared"] for k in CLASSES), "missing": sorted(missing), "sessions": sorted(where),
                         "bytes": {channel: statistics.mean(f["bytes"][channel] for f in flows) for channel in ("laser", "rf", "ground")},
                         "compute_wh": {k: statistics.mean(f["compute_wh"][k] for f in flows) for k in CLASSES},
                         "transmit_wh": {k: statistics.mean(f["transmit_wh"][k] for f in flows) for k in CLASSES}})
        out[task] = {"title": title, "rows": rows}
    return out


def to_match(result):
    """Compute our method spends until its mean curve (replica, seeds 42 to 46, hourly) first reaches each other
    method's accuracy at the end of the day, against what that method spends in the whole day (shared totals; our
    participations are spread evenly over the day). Replica for every method, as in speed.py."""
    import speed
    out = {}
    for title, pattern in TASKS:
        task = pattern[:2]
        if task not in result:
            continue
        rows = {row["config"]: row for row in result[task]["rows"]}
        ours, _ = speed.mean_curve(pattern, "all_avg")
        if ours is None or "all_avg" not in rows:
            continue
        lines = []
        for config, row in rows.items():
            if config in ("all_avg", "ideal_avg") or config.startswith("all_"):   # our own cheaper forms are not baselines
                continue
            theirs, n = speed.mean_curve(*label_pattern(pattern, task, config))
            if theirs is None:
                continue
            target = theirs[-1]
            hour = next((h for h in range(len(ours)) if ours[h] >= target), None)
            spent = None if hour is None else hour / (len(ours) - 1) * rows["all_avg"]["seconds_shared"]
            lines.append({"config": config, "name": row["name"], "target": target, "hour": hour, "ours_seconds": spent,
                          "their_seconds": row["seconds_shared"], "ratio": None if not spent else row["seconds_shared"] / spent})
        out[task] = {"title": title, "rows": lines}
    return out


def render_match(match):
    lines = ["## 达到同样准确率要多少计算（复本，五个种子的平均曲线）", "",
             "我们的方法的平均曲线第一次达到对照一天结束时的准确率的时刻，到那时我们的方法用掉的计算（共用后的 GPU 秒，参与在一天里均匀分布），和对照一整天用的计算。", ""]
    for task, block in match.items():
        lines += [f"### {block['title']}", "", "| 对照 | 对照一天结束时 | 我们的方法到达的时刻 | 我们的方法到那时用的 GPU 秒 | 对照一天用的 GPU 秒 | 倍数 |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for row in block["rows"]:
            if row["hour"] is None:
                lines.append(f"| {row['name']} | {row['target']:.1f} | 一天内没有到达 | — | {row['their_seconds']:.0f} | — |")
            else:
                ratio = f"{row['ratio']:.1f}" if row["ratio"] else "—"
                lines.append(f"| {row['name']} | {row['target']:.1f} | 第 {row['hour']} 小时 | {row['ours_seconds']:.0f} | {row['their_seconds']:.0f} | {ratio} |")
        lines.append("")
    return "\n".join(lines)


def gb(value):
    return f"{value / 1e9:.2f}" if value else "0"


def render_bench(bench):
    lines = []
    for task in ("t3", "t2", "t1"):
        if task not in bench:
            continue
        result = bench[task]
        lines += [f"### {task}：{result['model']}，{result['depth']} 块，批 {'x'.join(str(n) for n in result['batch_shape'])}，E={result['E']}，q={result['q']}，"
                  f"{result['device']}，权重 {gb(result['weights_bytes'])} GB", "",
                  "| 操作 | 一次参与的时间 ms（四分位） | 工作显存 GB | 满长度工作显存 GB | GFLOP | 前向当量（实测 / 模型） |", "| --- | --- | --- | --- | --- | --- |"]
        for row in result["rows"]:
            full = gb(row["working_bytes_full_length"]) if row["working_bytes_full_length"] else "—"
            lines.append(f"| {row['operation']} | {1000 * row['median_s']:.1f}（{1000 * row['q1_s']:.1f}–{1000 * row['q3_s']:.1f}） | {gb(row['working_bytes'])} | {full} | "
                         f"{row['flops'] / 1e9:.1f} | {row['forward_equivalents_measured']:.2f} / {row['forward_equivalents_model']:.2f} |")
        lines.append("")
    return lines


def render(result, bench):
    lines = ["## 每种操作一次的成本（实测）", ""] + render_bench(bench) + ["## 每个方法一天的计算量（实测单价 × 账本里的参与）", ""]
    for task, block in result.items():
        weights = bench[task]["weights_bytes"]
        lines += [f"### {block['title']}", "",
                  "| 方法 | 种子 | 准确率 | 每天参与次数（强星 / GPU 卫星 / 推理芯片卫星） | 每天 GPU 秒（强星 / GPU / 推理芯片 / 合计） | 卫星上共用第 0 点后的合计 GPU 秒 | "
                  "每天 TFLOP 合计（共用后） | 一次参与的最大工作显存 GB（强星 / GPU / 推理芯片；另加权重 " + gb(weights) + " GB） |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for row in block["rows"]:
            c = row["classes"]
            accuracy_text = f"{row['accuracy']:.1f}" + ("" if row["served"] else "（复本）")
            lines.append(f"| {row['name']} | {row['seeds']} | {accuracy_text} | " + " / ".join(f"{c[k]['participations']:.0f}" for k in CLASSES)
                         + " | " + " / ".join(f"{c[k]['seconds']:.0f}" for k in CLASSES) + f" / {row['seconds']:.0f} | {row['seconds_shared']:.0f} | "
                         + f"{row['flops'] / 1e12:.0f}（{row['flops_shared'] / 1e12:.0f}） | "
                         + " / ".join(gb(c[k]["memory"]) for k in CLASSES) + " |" + (f" 缺 {row['missing']}" if row["missing"] else ""))
        lines.append("")
    lines += ["## 每个方法一天的通信和能耗（仿真的名义模型，账本）", "",
              "能耗是仿真按名义计算时间算的（一阶的反传按两次前向算，实测约一次，所以一阶多的方法偏高）；强星的电池不计，它的能耗照列。"
              "零阶报告（每次几十字节的标量）的泛洪计入了字节数，量很小。理想中心化不是星座，不列。", ""]
    for task, block in result.items():
        lines += [f"### {block['title']}", "",
                  "| 方法 | 星间激光 GB/天 | 星间射频（同一轨道面） GB/天 | 星地（地面站） GB/天 | 计算能耗 Wh/星/天（强星 / GPU / 推理芯片） | 发送能耗 Wh/星/天（强星 / GPU / 推理芯片） |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for row in block["rows"]:
            if row["config"] == "ideal_avg":
                continue
            b = row["bytes"]
            lines.append(f"| {row['name']} | {b['laser'] / 1e9:.1f} | {b['rf'] / 1e9:.1f} | {b['ground'] / 1e9:.2f} | "
                         + " / ".join(f"{row['compute_wh'][k] / COUNT[k]:.2f}" for k in CLASSES) + " | "
                         + " / ".join(f"{row['transmit_wh'][k] / COUNT[k]:.3f}" for k in CLASSES) + " |")
        lines.append("")
    return "\n".join(lines)


def figure(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(result), figsize=(5 * len(result), 4.2))
    axes = [axes] if len(result) == 1 else axes
    names = {"all_avg": "ours", "ideal_avg": "ideal", "backbone_avg": "backbone only", "per_node_all_avg": "hybrid by node +search",
             "static_all_avg": "static cut +search", "full": "brief's full method", "ground_line_avg": "HO-FL ground +search",
             "ground_line_avg-3gs": "HO-FL ground +search 3gs", "ground": "HO-FL ground", "ground-3gs": "HO-FL ground 3gs",
             "per_node_brief": "HDO (by node)", "neighbour": "DFedSat (neighbours)", "zo_flood": "ZO flooding",
             "backbone_avg-e14": "backbone only, 14 local steps", "ground_line_avg-3gs-e10": "HO-FL ground +search 3gs, 10 steps",
             **{f"all_avg-e{e}": f"ours, {e} local steps" for e in LADDER}, "all_probe1_avg": "ours, probe on 1 batch", "all_noz_avg": "ours without Z"}
    for ax, (task, block) in zip(axes, result.items()):
        ladder = sorted((row["seconds_shared"] / 60, row["accuracy"]) for row in block["rows"]
                        if row["config"] == "all_avg" or row["config"].startswith("all_avg-e"))
        if len(ladder) > 1:   # our method at every number of local steps, joined in order of compute
            ax.plot([x for x, _ in ladder], [y for _, y in ladder], color="crimson", linewidth=1, alpha=0.6, zorder=2)
        for row in block["rows"]:
            ours = row["config"] == "all_avg" or row["config"].startswith("all_avg-e")
            if row["config"] == "ideal_avg":   # a central reference, not a constellation
                continue
            ax.scatter(row["seconds_shared"] / 60, row["accuracy"], s=60 if ours else 30, color="crimson" if ours else "0.35", zorder=3)
            ax.annotate(names.get(row["config"], row["config"]), (row["seconds_shared"] / 60, row["accuracy"]), fontsize=7, xytext=(3, 2),
                        textcoords="offset points")
        ax.set_xlim(left=0)
        ax.set_xlabel("GPU minutes per simulated day, whole constellation (MI355X)")
        ax.set_ylabel("test accuracy after a day (%)")
        ax.set_title(block["title"].split("（")[0] if task != "t3" else "RESISC45 (head rule)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    bench = load_bench(argument("--bench", f"{FEEDBACK / '5_HPC_resluts_2' / 'bench1'},{FEEDBACK / '5_HPC_resluts_2' / 'bench2'}"))
    if not bench:
        raise SystemExit("no bench.json found: give --bench <directory holding t1/ t2/ t3/>")
    result = table(bench)
    print(render(result, bench))
    match = to_match(result)
    print(render_match(match))
    if argument("--json"):
        Path(argument("--json")).write_text(json.dumps({"bench": {t: {k: v for k, v in b.items() if k != "by_key"} for t, b in bench.items()},
                                                        "methods": result, "to_match": match}, ensure_ascii=False, indent=1))
    if argument("--figure"):
        figure(result, argument("--figure"))
