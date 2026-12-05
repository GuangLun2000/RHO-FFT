"""The ablation table of the method under HO-FL's rule: our method minus the method without one part, every task,
usual data, five seeds, paired; replica and served. Usage: python ablation43.py"""
import io, contextlib
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import table_final as T
import acc

TASKS = (("RESISC45（分类头平均）", "t3", "-hr"), ("EuroSAT", "t2", ""), ("HumAID", "t1", ""))
ROWS = (("GPU 卫星反传上面几层（换成按节点混合：GPU 卫星只前向）", "per_node_all_avg"),
        ("分界跟着轨道走（换成静态分界：分界固定在成像时的位置）", "static_all_avg"),
        ("推理芯片卫星参加（去掉它们）", "all_noz_avg"),
        ("步长搜索（推理芯片卫星照样测，延长量不用）", "all_nosearch_avg"),
        ("GPU 卫星和推理芯片卫星都参加（换成只让强星训练）", "backbone_avg"))


def values(label):
    replica, served = {}, {}
    for seed in range(42, 47):
        run = T.find(label.format(s=seed))
        if run is None:
            continue
        rows = T.curve(run)
        replica[seed] = 100 * rows[-1]["accuracy"]
        if "averaged_accuracy" in rows[-1]:
            served[seed] = 100 * rows[-1]["averaged_accuracy"]
    return replica, served


def margin(a, b):
    seeds, diffs, m, se, verdict = acc.contrast(a, b)
    if m is None:
        return "未运行" if not b else "—"
    text = f"{m:+.1f}"
    text = f"**{text}**" if verdict == "成立" else text + ("（反）" if verdict == "反过来成立" else "")
    return text + (f"（{len(seeds)}）" if len(seeds) != 5 else "")


ours = {task: values(f"{task}-all_avg{rows}-s{{s}}") for _, task, rows in TASKS}
for index, which in ((1, "平均模型"), (0, "复本")):
    print(f"\n### 我们的方法减去掉一部分之后（{which}，常规数据，五个种子，配对；粗体成立）\n")
    print("| 去掉的部分 | " + " | ".join(name for name, _, _ in TASKS) + " |")
    print("| --- " * (len(TASKS) + 1) + "|")
    for name, config in ROWS:
        cells = [margin(ours[task][index], values(f"{task}-{config}{rows}-s{{s}}")[index]) for _, task, rows in TASKS]
        print(f"| {name} | " + " | ".join(cells) + " |")
    head = margin(ours["t3"][index], values("t3-all_avg-s{s}")[index])
    ground1 = margin(ours["t3"][index], values("t3-ground_line_avg-hr-s{s}")[index])
    ground3 = margin(ours["t3"][index], values("t3-ground_line_avg-3gs-hr-s{s}")[index])
    nosearch_plain = margin(values("t3-all_avg-s{s}")[index], values("t3-all_nosearch_avg-s{s}")[index])
    print(f"| 分类头按类别平均（不用它） | {head} | — | — |")
    print(f"| 在轨交换（换成地面服务器：1 个 / 3 个地面站） | {ground1} / {ground3} | — | — |")
    print(f"| （RESISC45 不加分类头平均时的步长搜索） | {nosearch_plain} | — | — |")
