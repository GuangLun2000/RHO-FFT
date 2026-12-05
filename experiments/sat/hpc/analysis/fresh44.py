"""hpc44 / hpc46: the main comparison on the unused seeds 47 to 51 next to seeds 42 to 46, served and replica.
Usage: python fresh44.py"""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import table_final as T
import acc

OLD, NEW = range(42, 47), range(47, 52)
METHODS = (("ours", "all_avg"), ("per_node", "per_node_all_avg"), ("static", "static_all_avg"), ("backbone", "backbone_avg"), ("ideal", "ideal_avg"))
NAMES = {"ours": "我们的方法", "per_node": "按节点混合", "static": "静态分界", "backbone": "只让强星训练", "ideal": "理想中心化"}
# (title, pattern; {role: label insert before the seed})
BRIEF = (("RESISC45（分类头平均）", "t3-{c}-hr-s{s}", {}), ("EuroSAT", "t2-{c}-s{s}", {}), ("HumAID", "t1-{c}-s{s}", {}))
DAY = (("HumAID，按全天平均选步长", "t1-{c}{lr}-s{s}", {"ours": "-lr30", "per_node": "-lr30", "backbone": "-lr30"}),
       ("HumAID，α=0.1，按全天平均选步长", "t1-{c}{lr}-s{s}-sa0.1", {"ours": "-lr30", "per_node": "-lr30", "backbone": "-lr30"}))


def values(pattern, config, lr, seeds):
    replica, served, where = {}, {}, set()
    for seed in seeds:
        run = T.find(pattern.format(c=config, lr=lr, s=seed))
        if run is None:
            continue
        row = T.curve(run)[-1]
        where.add(run.parent.parent.name)
        replica[seed] = 100 * row["accuracy"]
        if "averaged_accuracy" in row:
            served[seed] = 100 * row["averaged_accuracy"]
    return replica, served, where


def margin(a, b):
    seeds, diffs, m, se, verdict = acc.contrast(a, b)
    if m is None:
        return "未运行"
    text = f"{m:+.1f}"
    text = f"**{text}**" if verdict == "成立" else text + ("（反）" if verdict == "反过来成立" else "")
    return text + (f"（{len(seeds)}）" if len(seeds) != 5 else "")


def mean(v):
    if not v:
        return "未运行"
    m, sd, n = acc.mean_sd(v)
    return f"{m:.1f}" + (f"（{n}）" if n != 5 else "")


def block(settings):
    for index, reading in ((1, "平均模型"), (0, "复本")):
        print(f"\n#### {reading}\n")
        print("| 设置 | 种子 | 我们的方法 | 按节点混合 | 静态分界 | 只让强星训练 | 理想中心化 | 对按节点混合 | 对静态分界 | 对只让强星训练 | 对理想中心化 | 会话 |")
        print("| --- " * 12 + "|")
        for title, pattern, inserts in settings:
            for name, seeds in (("42–46", OLD), ("47–51", NEW)):
                got = {role: values(pattern, config, inserts.get(role, ""), seeds) for role, config in METHODS}
                cells = [mean(got[role][index]) for role, _ in METHODS]
                margins = [margin(got["ours"][index], got[role][index]) for role in ("per_node", "static", "backbone", "ideal")]
                where = sorted(set().union(*(got[role][2] for role, _ in METHODS)))
                print(f"| {title} | {name} | " + " | ".join(cells + margins) + f" | {', '.join(where)} |")


print("### 主表：实现说明的步长（最后三次评估）")
block(BRIEF)
print("\n### HumAID：按全天平均选的步长")
block(DAY)
