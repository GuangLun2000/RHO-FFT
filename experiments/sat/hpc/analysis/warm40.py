"""hpc40: the served average that starts as the plain mean of the rounds so far (served_warm) against the usual one
(one period, from the initial model; hpc30) and hpc35's half and two periods. Seeds 42-44. Final, swing over the last
six evaluations, day average, the first four hours against the replica, paired contrasts warm - usual.
Usage: python warm40.py [<out.png>]"""
import statistics, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ramp35 import load, paired, cell
import acc

SETTINGS = (("RESISC45 (head rule)", "t3", "-hr", ""), ("EuroSAT", "t2", "", ""), ("HumAID", "t1", "", ""), ("EuroSAT, spread 0.1", "t2", "", "-sa0.1"))
VERSIONS = (("half period", "-sp0.5"), ("one period", ""), ("one period, warm start", "-warm"), ("two periods", "-sp2"))

data = {}
for title, task, rows, alpha in SETTINGS:
    data[title] = {name: {s: v for s in (42, 43, 44) if (v := load(f"{task}-all_avg{rows}-s{s}{alpha}{suffix}"))} for name, suffix in VERSIONS}

print("| 设置 | 版本 | 结束时（平均模型 / 复本） | 最后六次评估的摆动 | 全天平均（平均模型 / 复本） | 第 1–4 小时比复本 | 会话 |")
print("| --- | --- | --- | --- | --- | --- | --- |")
for title, *_ in SETTINGS:
    for name, _ in VERSIONS:
        values = data[title][name]
        if not values:
            continue
        mean = lambda f: statistics.mean(f(v) for v in values.values())  # noqa: E731
        print(f"| {title} | {name}（{len(values)}） | {mean(lambda v: v['avg'][-1]):.1f} / {mean(lambda v: v['raw'][-1]):.1f} | "
              f"{mean(lambda v: max(v['avg'][-6:]) - min(v['avg'][-6:])):.1f}（复本 {mean(lambda v: max(v['raw'][-6:]) - min(v['raw'][-6:])):.1f}） | "
              f"{mean(lambda v: statistics.mean(v['avg'][1:])):.1f} / {mean(lambda v: statistics.mean(v['raw'][1:])):.1f} | "
              f"{mean(lambda v: statistics.mean(v['avg'][1:5]) - statistics.mean(v['raw'][1:5])):+.1f} | "
              f"{', '.join(sorted({v['where'] for v in values.values()}))} |")
print("\n暖启动减一个周期（配对，种子 42 到 44；* 成立，! 反过来成立）：")
for title, *_ in SETTINGS:
    a, b = data[title]["one period, warm start"], data[title]["one period"]
    if not a or not b:
        continue
    print(f"- {title}: 结束时 {cell(paired(a, b, lambda v: v['avg'][-1]))}  全天平均 {cell(paired(a, b, lambda v: statistics.mean(v['avg'][1:])))}"
          f"  第 1–4 小时 {cell(paired(a, b, lambda v: statistics.mean(v['avg'][1:5])))}  第 5–12 小时 {cell(paired(a, b, lambda v: statistics.mean(v['avg'][5:13])))}"
          f"  暖启动减半个周期的全天平均 {cell(paired(a, data[title]['half period'], lambda v: statistics.mean(v['avg'][1:])))}")

if len(sys.argv) > 1:
    colours = {"half period": "#90caf9", "one period": "#1e88e5", "one period, warm start": "#d81b60", "two periods": "#0d47a1"}
    figure, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for axis, (title, *_) in zip(axes, SETTINGS):
        replica = data[title]["one period"]
        if replica:
            n = min(len(v["raw"]) for v in replica.values())
            axis.plot(range(n), [statistics.mean(v["raw"][h] for v in replica.values()) for h in range(n)], color="#9e9e9e", linewidth=1, label="replica")
        for name, _ in VERSIONS:
            values = data[title][name]
            if not values:
                continue
            n = min(len(v["avg"]) for v in values.values())
            axis.plot(range(n), [statistics.mean(v["avg"][h] for v in values.values()) for h in range(n)], color=colours[name],
                      linewidth=2 if "warm" in name else 1.2, linestyle="-" if "warm" in name else "--", label=f"served, {name}")
        axis.set_xlim(0, 24)
        lows = [statistics.mean(v["raw"][3] for v in replica.values())] if replica else [0]
        axis.set_ylim(max(0, min(lows) - 25), None)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("Simulated hours")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Test accuracy (%), mean of seeds 42-44")
    axes[0].legend(fontsize=7, loc="lower right")
    figure.suptitle("The served model: exponential average over half / one / two orbits, and one orbit with a warm start", fontsize=10)
    figure.tight_layout()
    figure.savefig(sys.argv[1], dpi=130)
    print(sys.argv[1])
