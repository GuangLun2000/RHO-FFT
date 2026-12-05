"""hpc41 (a): the ladder of the GPU satellites' memory on RESISC45 with the head rule, read through the replica and the
served one-orbit average, five seeds, spread 0.1 and the usual data. The default rung, hybrid by node (no block
backpropagated by the GPU satellites), the static cut, the backbone and the ideal come from hpc36 (served).
Usage: python ladder41.py [<out.png>]"""
import io, contextlib, statistics, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import table_final as T
import acc

RUNGS = (("0 / 0\n(hybrid by node)", "per_node_all", "per_node_all_avg"), ("3 / 0", "all_hless2", "all_hless2_avg"),
         ("6 / 3", "all_hless", "all_hless_avg"), ("9 / 6\n(default)", "revised_all", "all_avg"), ("12 / 9", "all_hmore", "all_hmore_avg"))
OTHERS = (("static", "static_all", "static_all_avg"), ("backbone", "backbone", "backbone_avg"), ("ideal", "ideal", "ideal_avg"))
SETTINGS = (("面内数据差异 α=0.1", "Spread 0.1 (satellites of a plane hold different classes)", "t3-{c}-hr-s{s}-sa0.1"),
            ("常规数据（α=5）", "Usual data (spread 5)", "t3-{c}-hr-s{s}"))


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
        return "—"
    m, sd, n = acc.mean_sd(v)
    return f"{m:.1f} ± {sd:.1f}" + (f"（{n}）" if n != 5 else "")


def margin(a, b):
    seeds, diffs, m, se, verdict = acc.contrast(a, b)
    if m is None:
        return "—"
    text = f"{m:+.1f}"
    text = f"**{text}**" if verdict == "成立" else (text + "（反）" if verdict == "反过来成立" else text)
    return text + (f"（{len(seeds)}）" if len(seeds) != 5 else "")


data = {}
for title, english, pattern in SETTINGS:
    rungs = [values(pattern, plain, served) for _, plain, served in RUNGS]
    others = {role: values(pattern, plain, served) for role, plain, served in OTHERS}
    data[title] = (rungs, others)
    for index, which in ((0, "复本"), (1, "平均模型")):
        print(f"\n### {title}，{which}\n")
        print("| GPU 卫星能反传的层数（空闲 / 成像） | 准确率 | 比低一档多 | 对静态分界 | 对只让强星训练 | 离理想中心化 | 会话 |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for k, (name, _, _) in enumerate(RUNGS):
            v = rungs[k][index]
            step = margin(v, rungs[k - 1][index]) if k else "—"
            print(f"| {name.replace(chr(10), ' ')} | {fmt(v)} | {step} | {margin(v, others['static'][index])} | {margin(v, others['backbone'][index])} | "
                  f"{margin(v, others['ideal'][index])} | {', '.join(rungs[k][2])} |")
        print(f"| 静态分界（6 / 6） | {fmt(others['static'][index])} | | | | | {', '.join(others['static'][2])} |")
        print(f"| 只让强星训练 | {fmt(others['backbone'][index])} | | | | | {', '.join(others['backbone'][2])} |")
        print(f"| 理想中心化 | {fmt(others['ideal'][index])} | | | | | {', '.join(others['ideal'][2])} |")

if len(sys.argv) > 1:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=False)
    for axis, (title, english, _) in zip(axes, SETTINGS):
        rungs, others = data[title]
        for index, colour, style, label in ((1, "#5d4037", "-", "Our method, served model"), (0, "#a1887f", "--", "Our method, replica")):
            xs = [k for k in range(len(RUNGS)) if len(rungs[k][index]) >= 3]
            means = [statistics.mean(rungs[k][index].values()) for k in xs]
            sds = [statistics.stdev(rungs[k][index].values()) for k in xs]
            axis.errorbar(xs, means, yerr=sds, color=colour, linestyle=style, marker="X" if index else "x", capsize=2,
                          linewidth=2 if index else 1.2, label=label)
        static = others["static"][1]
        if len(static) >= 3:
            axis.errorbar([3], [statistics.mean(static.values())], yerr=[statistics.stdev(static.values())], color="#fb8c00", marker="^",
                          linestyle="none", capsize=2, label="Static cut, served (default memory, cut fixed at 6)")
        for role, colour, style, label in (("backbone", "#e53935", ":", "Backbone only, served"), ("ideal", "#000000", "-.", "Ideal, served")):
            v = others[role][1]
            if v:
                axis.axhline(statistics.mean(v.values()), color=colour, linestyle=style, linewidth=1.2, label=label)
        axis.set_xticks(range(len(RUNGS)))
        axis.set_xticklabels([name for name, _, _ in RUNGS], fontsize=8)
        axis.set_xlabel("ViT blocks (of 12) a GPU satellite can backpropagate through: idle / imaging", fontsize=8)
        axis.set_title(english, fontsize=9)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("Test accuracy after a day (%)")
    figure.suptitle("RESISC45 with the head rule: what each block of on-board memory is worth (mean ± sd of 5 seeds)", fontsize=10)
    figure.tight_layout()
    figure.savefig(sys.argv[1], dpi=130)
    print(sys.argv[1])
