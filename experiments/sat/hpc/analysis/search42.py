"""hpc42 (c): what the forward-only satellites' step search is worth under HO-FL's rule. Validation grids (steps 1 to
100, 12 simulated hours, seeds 42 to 44): our method with the search (hpc26) and with the probes taken but the extension
left out (hpc42), paired run for run. Score: mean of the last three evaluations (the brief's protocol); also the mean
over the day. Usage: python search42.py [<out.png>]"""
import json, statistics, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import acc

R = acc.ROOT
STEPS = (1, 3, 10, 30, 100)
TASKS = (("t3", "RESISC45"), ("t2", "EuroSAT"), ("t1", "HumAID"))
CONFIGS = (("hpc26", "revised_all", "with the search", "#5d4037", "-"), ("hpc42", "all_nosearch", "search measured, not used", "#8d6e63", "--"))


def score(session, task, config, step, seed):
    label = f"tune-{task}-{config}-lr{step:g}" + ("" if seed == 42 else f"-s{seed}")
    run = R / session / "runs" / label
    if not (run / "summary.json").exists():
        return None
    rows = [json.loads(l) for l in (run / "eval.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if not r.get("final")]
    acc_ = [100 * r["accuracy"] for r in rows]
    return statistics.mean(acc_[-3:]), statistics.mean(acc_[1:])


data = {}
for task, name in TASKS:
    for session, config, *_ in CONFIGS:
        for step in STEPS:
            for seed in (42, 43, 44):
                got = score(session, task, config, step, seed)
                if got is not None:
                    data[task, config, step, seed] = got

for which, index in (("最后三次评估", 0), ("全天平均", 1)):
    print(f"\n### 验证集，{which}（三个种子的均值；差是带搜索减不带，逐个种子配对）\n")
    print("| 任务 | 步长 | 带搜索 | 测了但不用 | 差 |")
    print("| --- | --- | --- | --- | --- |")
    for task, name in TASKS:
        for step in STEPS:
            a = {s: data[task, "revised_all", step, s][index] for s in (42, 43, 44) if (task, "revised_all", step, s) in data}
            b = {s: data[task, "all_nosearch", step, s][index] for s in (42, 43, 44) if (task, "all_nosearch", step, s) in data}
            if not a and not b:
                continue
            seeds, diffs, m, se, verdict = acc.contrast(a, b)
            diff = "—" if m is None else (f"**{m:+.1f}**" if verdict == "成立" else f"{m:+.1f}" + ("（反）" if verdict == "反过来成立" else ""))
            fa = f"{statistics.mean(a.values()):.1f}" if a else "—"
            fb = f"{statistics.mean(b.values()):.1f}" if b else "—"
            print(f"| {name} | {step} | {fa} | {fb} | {diff} |")
    print(f"\n{which}：按种子 42 选出的步长（实现说明的协议）和网格上最好与最差之差（三个种子的均值）\n")
    for task, name in TASKS:
        for _, config, label, *_ in CONFIGS:
            seed42 = {step: data[task, config, step, 42][index] for step in STEPS if (task, config, step, 42) in data}
            means = {step: statistics.mean(data[task, config, step, s][index] for s in (42, 43, 44) if (task, config, step, s) in data)
                     for step in STEPS if any((task, config, step, s) in data for s in (42, 43, 44))}
            if seed42:
                best = max(sorted(seed42), key=lambda k: seed42[k])
                print(f"- {name} {label}: 选 {best:g}（{means[best]:.1f}）；网格上 {min(means.values()):.1f} 到 {max(means.values()):.1f}，差 {max(means.values()) - min(means.values()):.1f}")

if len(sys.argv) > 1:
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for axis, (task, name) in zip(axes, TASKS):
        for _, config, label, colour, style in CONFIGS:
            xs, ms, sds = [], [], []
            for step in STEPS:
                v = [data[task, config, step, s][0] for s in (42, 43, 44) if (task, config, step, s) in data]
                if v:
                    xs.append(step); ms.append(statistics.mean(v)); sds.append(statistics.stdev(v) if len(v) > 1 else 0.0)
            if xs:
                axis.errorbar(xs, ms, yerr=sds, color=colour, linestyle=style, marker="o", capsize=2, label=label)
        axis.set_xscale("log")
        axis.set_xticks(STEPS); axis.set_xticklabels([str(s) for s in STEPS])
        axis.set_xlabel("Server step")
        axis.set_title(name, fontsize=10)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Validation accuracy, last 3 evaluations (%)\nmean ± sd of 3 seeds, 12 simulated hours")
    axes[0].legend(fontsize=8, loc="lower right")
    figure.suptitle("Our method under HO-FL's rule: the forward-only satellites' step search, used or not", fontsize=10)
    figure.tight_layout()
    figure.savefig(sys.argv[1], dpi=130)
    print(sys.argv[1])
