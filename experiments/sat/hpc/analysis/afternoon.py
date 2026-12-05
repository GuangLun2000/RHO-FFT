"""The sessions of 2026-12-05 afternoon (hpc49 to hpc65): every comparison they were run for, as paired contrasts over
seeds (acc.contrast). Reads every session folder under HPC_RESULTS (point it at a folder that holds the morning's and
the afternoon's sessions). The served average where both runs record it, else the replica, as each line says.
Usage: HPC_RESULTS=<merged folder> python afternoon.py [section ...]   (sections: A B C D E F G H; default all)"""
import io, contextlib, glob, statistics, sys
from pathlib import Path
with contextlib.redirect_stdout(io.StringIO()):
    import table_final as T
import acc

R = T.R
S42, S47, S10 = range(42, 47), range(47, 52), range(42, 52)
WHICH = [a for a in sys.argv[1:] if not a.startswith("-")] or list("ABCDEFGH")


def run_of(label):
    """The run folder of ``label`` (a glob is allowed), the first session in name order that completed it."""
    hits = sorted(Path(p) for p in glob.glob(str(R / "*" / "runs" / label)) if (Path(p) / "summary.json").exists())
    hits = [h for h in hits if not h.parent.parent.name.startswith("e3")]
    return hits[0] if hits else None


def reading(label, served, at=None, day=False):
    """The accuracy at the end of the run (or at hour ``at``); with ``day``, the mean over every evaluation after the
    start (the model is in use all day)."""
    run = run_of(label)
    if run is None:
        return None
    rows = T.curve(run)
    if not rows:
        return None
    if day:
        key = "averaged_accuracy" if served else "accuracy"
        return 100 * statistics.mean(r[key] for r in rows[1:]) if all(key in r for r in rows[1:]) and len(rows) > 1 else None
    row = rows[-1] if at is None else next((r for r in rows if abs(r["sim_hours"] - at) < 1e-6), None)
    if row is None:
        return None
    if served:
        return 100 * row["averaged_accuracy"] if "averaged_accuracy" in row else None
    return 100 * row["accuracy"]


def values(pattern, seeds, served, at=None, day=False):
    return {s: v for s in seeds for v in [reading(pattern.format(s=s), served, at, day)] if v is not None}


def where(pattern, seeds):
    return sorted({run.parent.parent.name for s in seeds for run in [run_of(pattern.format(s=s))] if run is not None})


def fmt(a):
    if not a:
        return "未运行"
    m, sd, n = acc.mean_sd(a)
    return f"{m:.1f} ± {sd:.1f}（{n}）"


def contrast_cell(ours, theirs):
    seeds, d, m, se, verdict = acc.contrast(ours, theirs)
    if m is None:
        return "—"
    text = f"{m:+.1f}（{min(d):+.1f} 到 {max(d):+.1f}，{verdict}）"
    return f"**{text}**" if verdict == "成立" else text


def table(title, rows, ours_label, ours, seeds, served, note="", day=False):
    """rows: (name, pattern); ours: the pattern of the run every row is compared with; ``day``: the all-day mean."""
    print(f"\n#### {title}{'，全天平均' if day else ''}\n")
    if note:
        print(note + "\n")
    mine = values(ours, seeds, served, day=day)
    print(f"| 配置 | 准确率（均值 ± 标准差，种子数） | {ours_label}领先（各种子范围，判断） | 会话 |")
    print("| --- | --- | --- | --- |")
    print(f"| {ours_label} | {fmt(mine)} | — | {'、'.join(where(ours, seeds))} |")
    for name, pattern in rows:
        theirs = values(pattern, seeds, served, day=day)
        print(f"| {name} | {fmt(theirs)} | {contrast_cell(mine, theirs) if theirs else '—'} | {'、'.join(where(pattern, seeds)) or '未运行'} |")


def section_a():
    print("\n## A hpc49、hpc50：还缺的对照、每步 8 个零阶方向")
    table("A1 RESISC45（分类头平均）上实现说明里的完整方法（复本，种子 42 到 51）",
          [("实现说明里的完整方法（零阶沿随机方向）", "t3-full-hr-s{s}")], "我们的方法", "t3-all_avg-hr-s{s}", S10, False)
    for task, name, rows in (("t3", "RESISC45（分类头平均）", "-hr"), ("t2", "EuroSAT", ""), ("t1", "HumAID", "")):
        for day in (False, True):
            table(f"A2 {name}：HO-FL 加我们的步长搜索和平均模型（平均模型，种子 42 到 46）",
                  [("HO-FL 加强版，1 个地面站", f"{task}-ground_line_avg{rows}-s{{s}}"), ("HO-FL 加强版，3 个地面站", f"{task}-ground_line_avg-3gs{rows}-s{{s}}")],
                  "我们的方法", f"{task}-all_avg{rows}-s{{s}}", S42, True, day=day)
    for day in (False, True):
        table("A2' HumAID，每个配置都用按全天平均选的步长 30（hpc61；我们的方法 hpc38；平均模型，种子 42 到 46）",
              [("HO-FL 加强版，1 个地面站，步长 30", "t1-ground_line_avg-lr30-s{s}"), ("HO-FL 加强版，3 个地面站，步长 30", "t1-ground_line_avg-3gs-lr30-s{s}")],
              "我们的方法（步长 30）", "t1-all_avg-lr30-s{s}", S42, True, day=day)
    for task, rows, name in (("t3", "-hr", "RESISC45（分类头平均）"), ("t2", "", "EuroSAT")):
        table(f"A3 {name}：零阶方向从每步 2 个加到 8 个（复本，种子 42 到 46）",
              [("HDO 式按节点混合，2 个方向", f"{task}-per_node_brief{rows}-s{{s}}"), ("HDO 式按节点混合，8 个方向", f"{task}-per_node_brief{rows}-q8-s{{s}}"),
               ("纯零阶泛洪，2 个方向", f"{task}-zo_flood{rows}-s{{s}}"), ("纯零阶泛洪，8 个方向", f"{task}-zo_flood{rows}-q8-s{{s}}")],
              "我们的方法", f"{task}-all_avg{rows}-s{{s}}", S42, False)
        for config in ("per_node_brief", "zo_flood"):
            eight, two = values(f"{task}-{config}{rows}-q8-s{{s}}", S42, False), values(f"{task}-{config}{rows}-s{{s}}", S42, False)
            if eight and two:
                print(f"- {config}：8 个方向减 2 个方向 {contrast_cell(eight, two)}")


def section_b():
    print("\n## B hpc51：推理芯片卫星的机制、HumAID 的全天步长、文献对照的新种子")
    for task, rows, name, alphas in (("t3", "-hr", "RESISC45（分类头平均）", ("", "-sa0.5", "-sa0.1")), ("t2", "", "EuroSAT", ("",)), ("t1", "", "HumAID", ("",))):
        for alpha in alphas:
            table(f"B1 {name}{('，面内差异 ' + alpha[3:]) if alpha else ''}：去掉推理芯片卫星，步长乘 0.75（平均模型，种子 42 到 46）",
                  [("去掉推理芯片卫星，步长乘 0.75", f"{task}-all_noz_avg{rows}-lr*-s{{s}}{alpha}"),
                   ("去掉推理芯片卫星，原步长（hpc42、hpc43）", f"{task}-all_noz_avg{rows}-s{{s}}{alpha}")],
                  "我们的方法", f"{task}-all_avg{rows}-s{{s}}{alpha}", S42, True)
    table("B2 HumAID 两个仿真日，按全天平均选的步长（平均模型，种子 42 到 46）",
          [("按节点混合（加强版）", "t1-per_node_all_avg-lr30-s{s}-48h"), ("只让强星训练", "t1-backbone_avg-lr30-s{s}-48h"),
           ("静态分界（步长没变，hpc37）", "t1-static_all_avg-s{s}-48h"), ("理想中心化（步长没变，hpc37）", "t1-ideal_avg-s{s}-48h")],
          "我们的方法（步长 30）", "t1-all_avg-lr30-s{s}-48h", S42, True)
    table("B3 HumAID 面内差异 0.5，按全天平均选的步长 30：显存阶梯（平均模型，种子 42 到 46）",
          [("GPU 卫星显存多一档", "t1-all_hmore_avg-lr30-s{s}-sa0.5"), ("GPU 卫星显存少一档", "t1-all_hless_avg-lr30-s{s}-sa0.5"),
           ("GPU 卫星显存少两档", "t1-all_hless2_avg-lr30-s{s}-sa0.5"), ("按节点混合（加强版）", "t1-per_node_all_avg-lr30-s{s}-sa0.5"),
           ("只让强星训练", "t1-backbone_avg-lr30-s{s}-sa0.5")],
          "我们的方法（步长 30）", "t1-all_avg-lr30-s{s}-sa0.5", S42, True)
    for task, rows, name in (("t3", "-hr", "RESISC45（分类头平均）"), ("t2", "", "EuroSAT"), ("t1", "", "HumAID")):
        lr = "-lr300" if task == "t1" else ""
        cases = [("HO-FL 原版，1 个地面站", f"{task}-ground{rows}-s{{s}}"), ("HO-FL 原版，3 个地面站", f"{task}-ground-3gs{rows}-s{{s}}"),
                 ("HDO 式按节点混合", f"{task}-per_node_brief{rows}-s{{s}}"), ("相邻平均（DFedSat 式）", f"{task}-neighbour{rows}-s{{s}}"),
                 ("纯零阶泛洪", f"{task}-zo_flood{rows}{lr}-s{{s}}")]
        if task != "t3":
            cases.append(("实现说明里的完整方法", f"{task}-full-s{{s}}"))
        table(f"B4 {name}：文献里的原版方法，没用过的种子 47 到 51（复本）", cases, "我们的方法", f"{task}-all_avg{rows}-s{{s}}", S47, False)
        table(f"B4' {name}：同上，十个种子 42 到 51（复本）", cases, "我们的方法", f"{task}-all_avg{rows}-s{{s}}", S10, False)


SEED_SETS = ((S42, "种子 42 到 46"), (S47, "种子 47 到 51"), (S10, "十个种子 42 到 51"))


def section_c():
    print("\n## C hpc52、hpc53、hpc59：两倍大的星座（240 颗）")
    for task, rows, name in (("t3", "-hr", "RESISC45（分类头平均）"), ("t2", "", "EuroSAT"), ("t1", "", "HumAID")):
        for seeds, words in SEED_SETS:
            table(f"C {name}，240 颗（在轨配置读平均模型，{words}）",
                  [("按节点混合（加强版）", f"{task}-per_node_all_avg{rows}-n240-s{{s}}"), ("只让强星训练", f"{task}-backbone_avg{rows}-n240-s{{s}}"),
                   ("理想中心化", f"{task}-ideal_avg{rows}-n240-s{{s}}")],
                  "我们的方法", f"{task}-all_avg{rows}-n240-s{{s}}", seeds, True)
            table(f"C {name}，240 颗：地面服务器版 HO-FL 原版（复本，{words}）", [("HO-FL 原版，1 个地面站", f"{task}-ground{rows}-n240-s{{s}}")],
                  "我们的方法", f"{task}-all_avg{rows}-n240-s{{s}}", seeds, False)
        table(f"C {name}，120 颗（主实验，对照用）",
              [("按节点混合（加强版）", f"{task}-per_node_all_avg{rows}-s{{s}}"), ("只让强星训练", f"{task}-backbone_avg{rows}-s{{s}}"),
               ("理想中心化", f"{task}-ideal_avg{rows}-s{{s}}")], "我们的方法", f"{task}-all_avg{rows}-s{{s}}", S42, True)
        for config in ("all_avg", "backbone_avg", "per_node_all_avg", "ideal_avg"):
            big, small = values(f"{task}-{config}{rows}-n240-s{{s}}", S42, True), values(f"{task}-{config}{rows}-s{{s}}", S42, True)
            if big and small:
                print(f"- {config}：240 颗减 120 颗 {contrast_cell(big, small)}")


def section_d():
    print("\n## D hpc54、hpc55、hpc60：更大的语言模型（SmolLM3-3B，HumAID）")
    for seeds, words in SEED_SETS:
        for day in (False, True):
            table(f"D HumAID，SmolLM3-3B（在轨配置读平均模型，{words}）",
                  [("按节点混合（加强版）", "t4-per_node_all_avg-s{s}"), ("只让强星训练", "t4-backbone_avg-s{s}"), ("理想中心化", "t4-ideal_avg-s{s}")],
                  "我们的方法", "t4-all_avg-s{s}", seeds, True, day=day)
        table(f"D HumAID，SmolLM3-3B：纯零阶泛洪（复本，{words}）", [("纯零阶泛洪", "t4-zo_flood-s{s}")], "我们的方法", "t4-all_avg-s{s}", seeds, False)
    for config in ("all_avg", "backbone_avg", "per_node_all_avg", "ideal_avg"):
        big, small = values(f"t4-{config}-s{{s}}", S42, True), values(f"t1-{config}-s{{s}}", S42, True)
        if big and small:
            print(f"- {config}：SmolLM3-3B 减 Qwen2.5-1.5B {contrast_cell(big, small)}")


def section_e():
    print("\n## E hpc56：步长搜索只在一个批次上测")
    for task, rows, name, alpha in (("t3", "-hr", "RESISC45（分类头平均）", ""), ("t3", "-hr", "RESISC45（分类头平均），面内差异 0.5", "-sa0.5"),
                                    ("t3", "-hr", "RESISC45（分类头平均），面内差异 0.1", "-sa0.1"), ("t2", "", "EuroSAT", ""), ("t1", "", "HumAID", "")):
        table(f"E {name}（平均模型，种子 42 到 46）",
              [("只在一个批次上测", f"{task}-all_probe1_avg{rows}-s{{s}}{alpha}"), ("去掉推理芯片卫星（hpc42、hpc43）", f"{task}-all_noz_avg{rows}-s{{s}}{alpha}")],
              "我们的方法（在 5 个批次上测）", f"{task}-all_avg{rows}-s{{s}}{alpha}", S42, True)
        one, none = values(f"{task}-all_probe1_avg{rows}-s{{s}}{alpha}", S42, True), values(f"{task}-all_noz_avg{rows}-s{{s}}{alpha}", S42, True)
        if one and none:
            print(f"- 一个批次减去掉推理芯片卫星：{contrast_cell(one, none)}")


def section_f():
    print("\n## F hpc57、hpc58：只让强星训练，计算加到和我们的方法一样多（每次参与 14 个本地步）")
    for task, rows, name in (("t3", "-hr", "RESISC45（分类头平均）"), ("t2", "", "EuroSAT"), ("t1", "", "HumAID")):
        table(f"F {name}（平均模型，种子 42 到 46）",
              [("只让强星训练，14 个本地步（一天的计算是 5 步时的 2.8 倍）", f"{task}-backbone_avg{rows}-e14-s{{s}}"),
               ("只让强星训练，5 个本地步（主实验）", f"{task}-backbone_avg{rows}-s{{s}}")],
              "我们的方法", f"{task}-all_avg{rows}-s{{s}}", S42, True)
        more, base = values(f"{task}-backbone_avg{rows}-e14-s{{s}}", S42, True), values(f"{task}-backbone_avg{rows}-s{{s}}", S42, True)
        if more and base:
            print(f"- 14 个本地步减 5 个本地步：{contrast_cell(more, base)}")


def section_g():
    print("\n## G hpc62、hpc63：地面服务器（3 个地面站），计算加到和我们的方法一样多（每次参与 10 个本地步）")
    for task, rows, name in (("t3", "-hr", "RESISC45（分类头平均）"), ("t2", "", "EuroSAT"), ("t1", "", "HumAID")):
        for day in (False, True):
            table(f"G {name}（平均模型，种子 42 到 46）",
                  [("HO-FL 加强版，3 个地面站，10 个本地步（一天的计算是 5 步时的 2 倍）", f"{task}-ground_line_avg-3gs{rows}-e10-s{{s}}"),
                   ("HO-FL 加强版，3 个地面站，5 个本地步（hpc42、hpc50）", f"{task}-ground_line_avg-3gs{rows}-s{{s}}")],
                  "我们的方法", f"{task}-all_avg{rows}-s{{s}}", S42, True, day=day)
            more, base = (values(f"{task}-ground_line_avg-3gs{rows}-e10-s{{s}}", S42, True, day=day),
                          values(f"{task}-ground_line_avg-3gs{rows}-s{{s}}", S42, True, day=day))
            if more and base:
                print(f"- 10 个本地步减 5 个本地步：{contrast_cell(more, base)}")


def section_h():
    print("\n## H hpc64、hpc65：我们的方法在不同本地步数下（2、3、5、10 步）")
    for task, rows, name in (("t3", "-hr", "RESISC45（分类头平均）"), ("t2", "", "EuroSAT"), ("t1", "", "HumAID")):
        for day in (False, True):
            table(f"H {name}（平均模型，种子 42 到 46）",
                  [(f"我们的方法，{e} 个本地步", f"{task}-all_avg{rows}-e{e}-s{{s}}") for e in (2, 3, 10)]
                  + [("只让强星训练（5 步，计算和我们的 2 步相当）", f"{task}-backbone_avg{rows}-s{{s}}"),
                     ("HO-FL 加强版，3 个地面站（5 步，计算和我们的 3 步相当）", f"{task}-ground_line_avg-3gs{rows}-s{{s}}")],
                  "我们的方法（5 步）", f"{task}-all_avg{rows}-s{{s}}", S42, True, day=day)
            two, three = values(f"{task}-all_avg{rows}-e2-s{{s}}", S42, True, day=day), values(f"{task}-all_avg{rows}-e3-s{{s}}", S42, True, day=day)
            strong = values(f"{task}-backbone_avg{rows}-s{{s}}", S42, True, day=day)
            ground = values(f"{task}-ground_line_avg-3gs{rows}-s{{s}}", S42, True, day=day)
            if two and strong:
                print(f"- 我们的方法 2 步减只让强星训练（计算相当）：{contrast_cell(two, strong)}")
            if three and ground:
                print(f"- 我们的方法 3 步减 3 个地面站的地面版（计算相当）：{contrast_cell(three, ground)}")


if __name__ == "__main__":
    for key, function in (("A", section_a), ("B", section_b), ("C", section_c), ("D", section_d), ("E", section_e), ("F", section_f),
                          ("G", section_g), ("H", section_h)):
        if key in WHICH:
            function()
