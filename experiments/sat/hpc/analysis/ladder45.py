"""hpc45: the ladder of the GPU satellites' memory on EuroSAT (spread 0.1) and HumAID (spread 0.5), next to RESISC45
(spread 0.1, hpc41), served model and replica, five seeds. Tables for the two new settings and a three-panel figure.
Usage: python ladder45.py [<out.png>]"""
import io, contextlib, statistics, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()):
    import table_final as T
import acc

CONFIGS = (("per_node_all", "per_node_all_avg"), ("all_hless2", "all_hless2_avg"), ("all_hless", "all_hless_avg"),
           ("revised_all", "all_avg"), ("all_hmore", "all_hmore_avg"))
VIT = ("0 / 0\n(hybrid by node)", "3 / 0", "6 / 3", "9 / 6\n(default)", "12 / 9")
QWEN = ("0 / 0\n(hybrid by node)", "4 / 0", "12 / 4", "20 / 12\n(default)", "28 / 20")
OTHERS = (("static", "static_all", "static_all_avg"), ("backbone", "backbone", "backbone_avg"), ("ideal", "ideal", "ideal_avg"))
SETTINGS = (("RESISC45，分类头平均，面内差异 0.1（hpc41）", "RESISC45 (head rule), spread 0.1", "t3-{c}-hr-s{s}-sa0.1", VIT, "6 / 6", 12),
            ("EuroSAT，面内差异 0.1", "EuroSAT, spread 0.1", "t2-{c}-s{s}-sa0.1", VIT, "6 / 6", 12),
            ("HumAID，面内差异 0.5", "HumAID, spread 0.5", "t1-{c}-s{s}-sa0.5", QWEN, "12 / 12", 28))


def values(pattern, plain, served):
    replica, average, where = {}, {}, set()
    for seed in range(42, 47):
        got = T.read(pattern, plain, served, seed)
        if got is None:
            continue
        replica[seed] = got[0]
        if got[1] is not None:
            average[seed] = got[1]
        where.add(got[2])
    return replica, average, sorted(where)


def fmt(v):
    if not v:
        return "未运行"
    m, sd, n = acc.mean_sd(v)
    return f"{m:.1f} ± {sd:.1f}" + (f"（{n}）" if n != 5 else "")


def margin(a, b):
    seeds, diffs, m, se, verdict = acc.contrast(a, b)
    if m is None:
        return "—"
    text = f"{m:+.1f}"
    text = f"**{text}**" if verdict == "成立" else (text + "（反）" if verdict == "反过来成立" else text)
    return text + (f"（{len(seeds)}）" if len(seeds) != 5 else "")


data = []
for title, english, pattern, labels, static_label, depth in SETTINGS:
    rungs = [values(pattern, plain, served) for plain, served in CONFIGS]
    others = {role: values(pattern, plain, served) for role, plain, served in OTHERS}
    data.append((title, english, labels, static_label, depth, rungs, others))
    for index, which in ((1, "平均模型"), (0, "复本")):
        print(f"\n### {title}，{which}\n")
        print(f"| GPU 卫星能反传的层数（空闲 / 成像，共 {depth} 层） | 准确率 | 比低一档多 | 对静态分界 | 离理想中心化 | 会话 |")
        print("| --- | --- | --- | --- | --- | --- |")
        for k, label in enumerate(labels):
            v = rungs[k][index]
            step = margin(v, rungs[k - 1][index]) if k else "—"
            print(f"| {label.replace(chr(10), ' ')} | {fmt(v)} | {step} | {margin(v, others['static'][index])} | "
                  f"{margin(v, others['ideal'][index])} | {', '.join(rungs[k][2])} |")
        print(f"| 静态分界（{static_label}） | {fmt(others['static'][index])} | | | | {', '.join(others['static'][2])} |")
        print(f"| 只让强星训练 | {fmt(others['backbone'][index])} | | | | {', '.join(others['backbone'][2])} |")
        print(f"| 理想中心化 | {fmt(others['ideal'][index])} | | | | {', '.join(others['ideal'][2])} |")

if len(sys.argv) > 1:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for axis, (title, english, labels, static_label, depth, rungs, others) in zip(axes, data):
        for index, colour, style, label in ((1, "#5d4037", "-", "Our method, served model"), (0, "#a1887f", "--", "Our method, replica")):
            xs = [k for k in range(len(labels)) if rungs[k][index]]
            means = [statistics.mean(rungs[k][index].values()) for k in xs]
            sds = [statistics.stdev(rungs[k][index].values()) if len(rungs[k][index]) > 1 else 0 for k in xs]
            axis.errorbar(xs, means, yerr=sds, color=colour, linestyle=style, marker="X" if index else "x", capsize=2, label=label)
        static = others["static"][1]
        if static:
            axis.errorbar([2], [statistics.mean(static.values())], yerr=[statistics.stdev(static.values())], color="#fb8c00", marker="^",
                          linestyle="none", capsize=2, markersize=8, label=f"Static cut ({static_label}), served")
        for role, colour, style, label in (("backbone", "#e53935", ":", "Backbone only, served"), ("ideal", "#000000", "-.", "Ideal, served")):
            v = others[role][1]
            if v:
                axis.axhline(statistics.mean(v.values()), color=colour, linestyle=style, linewidth=1.2, label=label)
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels, fontsize=8)
        axis.set_xlabel(f"blocks a GPU satellite backpropagates, idle / imaging (of {depth})", fontsize=8)
        axis.set_title(english, fontsize=10)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy after a day (%), mean ± sd, 5 seeds")
    axes[0].legend(fontsize=7, loc="lower right")
    figure.suptitle("Vision: each rung of GPU memory buys accuracy, and a cut that follows the orbit is worth about one rung; HumAID: flat below the default, one seed of five collapses at the top rung", fontsize=11)
    figure.tight_layout()
    figure.savefig(sys.argv[1], dpi=150)
    print("saved", sys.argv[1])
