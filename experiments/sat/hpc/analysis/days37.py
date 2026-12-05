"""hpc37: two simulated days on every task, the five methods under HO-FL's rule, read through the replica and the served
one-orbit average; five seeds. Tables at 24 and 48 hours, the day-2 change per method, the growth of each margin, and a
figure of the served curves. Usage: python days37.py <out.png>"""
import json, statistics, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import acc

ROOT = acc.ROOT / "hpc37" / "runs"
TASKS = (("RESISC45 (head rule)", "t3-{c}-hr-s{s}-48h"), ("EuroSAT", "t2-{c}-s{s}-48h"), ("HumAID", "t1-{c}-s{s}-48h"))
METHODS = (("ours", "all_avg", "Our method", "#5d4037", "-"), ("per_node", "per_node_all_avg", "Hybrid by node", "#00897b", "-"),
           ("static", "static_all_avg", "Static cut", "#fb8c00", "-"), ("backbone", "backbone_avg", "Backbone only", "#e53935", ":"),
           ("ideal", "ideal_avg", "Ideal (centralised)", "#000000", "-."))
NAMES = {"ours": "我们的方法", "per_node": "按节点混合", "static": "静态分界", "backbone": "只让强星训练", "ideal": "理想中心化"}


def curves(pattern, config):
    out = {}
    for seed in range(42, 47):
        run = ROOT / pattern.format(c=config, s=seed)
        path = run / "eval.jsonl"
        if not (run / "summary.json").exists():
            continue
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if not r.get("final")]
        out[seed] = ([100 * r["accuracy"] for r in rows], [100 * r["averaged_accuracy"] for r in rows])
    return out


def at(data, hour, index):
    return {seed: c[index][hour] for seed, c in data.items() if len(c[index]) > hour}


def day2(data, index):
    return {seed: statistics.mean(c[index][25:49]) for seed, c in data.items() if len(c[index]) > 48}


def fmt(values):
    if not values:
        return "—"
    m, sd, n = acc.mean_sd(values)
    return f"{m:.1f}" + (f"（{n}）" if n != 5 else "")


def margin(a, b):
    seeds, diffs, m, se, verdict = acc.contrast(a, b)
    if m is None:
        return "—"
    text = f"{m:+.1f}"
    return f"**{text}**" if verdict == "成立" else (text + "（反）" if verdict == "反过来成立" else text)


data = {title: {role: curves(pattern, config) for role, config, *_ in METHODS} for title, pattern in TASKS}
for index, which in ((1, "平均模型"), (0, "复本")):
    print(f"\n### {which}：24 小时 → 48 小时（第二天平均）\n")
    print("| 任务 | " + " | ".join(NAMES[r] for r, *_ in METHODS) + " |")
    print("| --- " * (len(METHODS) + 1) + "|")
    for title, _ in TASKS:
        cells = []
        for role, *_ in METHODS:
            d = data[title][role]
            a, b, c = at(d, 24, index), at(d, 48, index), day2(d, index)
            cells.append(f"{fmt(a)} → {fmt(b)}（{fmt(c)}）；变化 {margin(b, a)}")
        print(f"| {title} | " + " | ".join(cells) + " |")
    print(f"\n### {which}：我们的方法的领先，24 小时 → 48 小时；领先的变化\n")
    print("| 任务 | 对按节点混合 | 对静态分界 | 对只让强星训练 | 对理想中心化 |")
    print("| --- | --- | --- | --- | --- |")
    for title, _ in TASKS:
        cells = []
        ours = data[title]["ours"]
        for role in ("per_node", "static", "backbone", "ideal"):
            other = data[title][role]
            a24, b24 = at(ours, 24, index), at(other, 24, index)
            a48, b48 = at(ours, 48, index), at(other, 48, index)
            growth_a = {s: a48[s] - b48[s] for s in set(a48) & set(b48)}
            growth_b = {s: a24[s] - b24[s] for s in set(a24) & set(b24)}
            cells.append(f"{margin(a24, b24)} → {margin(a48, b48)}；变化 {margin(growth_a, growth_b)}")
        print(f"| {title} | " + " | ".join(cells) + " |")

if len(sys.argv) > 1:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for axis, (title, _) in zip(axes, TASKS):
        lows = []
        for role, config, name, colour, style in METHODS:
            d = data[title][role]
            if not d:
                continue
            length = min(len(c[1]) for c in d.values())
            mean = [statistics.mean(c[1][h] for c in d.values()) for h in range(length)]
            axis.plot(range(length), mean, color=colour, linestyle=style, linewidth=2 if role == "ours" else 1.3,
                      label=name + ("" if len(d) == 5 else f" ({len(d)} seeds)"))
            lows.append(min(mean[4:]))
        axis.axvline(24, color="#999999", linewidth=0.8, linestyle="--")
        axis.set_ylim(min(lows) - 2, None)
        axis.set_xlabel("Simulated hours")
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Test accuracy of the served model (%), mean of 5 seeds")
    axes[0].legend(fontsize=8, loc="lower right")
    figure.suptitle("Two simulated days: the served model (replica averaged over one orbit), every method under HO-FL's rule", fontsize=10)
    figure.tight_layout()
    figure.savefig(sys.argv[1], dpi=130)
    print(sys.argv[1])
