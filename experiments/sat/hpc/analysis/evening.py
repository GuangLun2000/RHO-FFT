"""The sessions of 2026-12-05 evening (hpc67 to hpc77): every comparison they were run for, as paired contrasts over
seeds (acc.contrast), with the helpers of afternoon.py. Reads every session folder under HPC_RESULTS.
Usage: HPC_RESULTS=<merged folder> python evening.py [section ...]   (sections: I J K L M N O P Q; default all)"""
import sys

import afternoon as A

S42 = A.S42
WHICH = [a for a in sys.argv[1:] if not a.startswith("-")] or list("IJKLMNOPQ")
VISION_ROWS = {"t3": "-hr", "t6": "-hr"}
NAMES = {"t1": "HumAID（Qwen2.5-1.5B）", "t2": "EuroSAT", "t3": "RESISC45（分类头平均）", "t4": "HumAID（SmolLM3-3B）",
         "t5": "HumAID（Qwen2.5-3B）", "t6": "RESISC45（ViT-L/16，分类头平均）", "t7": "HumAID（Qwen2.5-0.5B）"}
MAIN = (("t3", "-hr"), ("t2", ""), ("t1", ""))


def line(text, mine, theirs):
    if mine and theirs:
        print(f"- {text}：{A.contrast_cell(mine, theirs)}")


def section_i():
    print("\n## I hpc67：SmolLM3-3B 上换步长、去掉搜索的延伸、服务器步长预热（两个 HumAID 模型）")
    for day in (False, True):
        A.table("I SmolLM3-3B，两个网格合起来选的步长（平均模型）",
                [("我们的方法，步长 30（hpc55）", "t4-all_avg-s{s}"), ("只让强星训练，步长 55", "t4-backbone_avg-lr55-s{s}"),
                 ("只让强星训练，步长 30（hpc55）", "t4-backbone_avg-s{s}"), ("按节点混合，步长 100（hpc55）", "t4-per_node_all_avg-s{s}"),
                 ("我们的方法不用测出的步长，步长 100", "t4-all_nosearch_avg-lr100-s{s}")],
                "我们的方法，步长 55", "t4-all_avg-lr55-s{s}", S42, True, day=day)
        A.table("I SmolLM3-3B，不用测出的步长（步长 100）对其他在轨方法（平均模型）",
                [("只让强星训练，步长 30（hpc55）", "t4-backbone_avg-s{s}"), ("只让强星训练，步长 55", "t4-backbone_avg-lr55-s{s}"),
                 ("按节点混合，步长 100（hpc55）", "t4-per_node_all_avg-s{s}")],
                "不用测出步长的我们的方法", "t4-all_nosearch_avg-lr100-s{s}", S42, True, day=day)
    for task, steps in (("t4", {"all_avg": 100, "backbone_avg": 30, "per_node_all_avg": 100, "ideal_avg": 100}),
                        ("t1", {"all_avg": 100, "backbone_avg": 100, "per_node_all_avg": 30, "ideal_avg": 100})):
        for day in (False, True):
            A.table(f"I {NAMES[task]}，四个配置都预热 3 小时（平均模型）",
                    [("只让强星训练，预热", f"{task}-backbone_avg-wu3-lr{steps['backbone_avg']}-s{{s}}"),
                     ("按节点混合，预热", f"{task}-per_node_all_avg-wu3-lr{steps['per_node_all_avg']}-s{{s}}"),
                     ("理想中心化，预热", f"{task}-ideal_avg-wu3-lr{steps['ideal_avg']}-s{{s}}")],
                    "我们的方法，预热", f"{task}-all_avg-wu3-lr{steps['all_avg']}-s{{s}}", S42, True, day=day)
            for config in steps:
                warm = A.values(f"{task}-{config}-wu3-lr{steps[config]}-s{{s}}", S42, True, day=day)
                plain = A.values(f"{task}-{config}-s{{s}}", S42, True, day=day)
                line(f"{config}：预热减不预热（主实验的步长）{'，全天平均' if day else ''}", warm, plain)


def section_j():
    print("\n## J hpc68、hpc69：换模型大小（Qwen2.5-0.5B、Qwen2.5-3B、ViT-L/16）")
    for task in ("t7", "t5", "t6"):
        rows = VISION_ROWS.get(task, "")
        for day in (False, True):
            A.table(f"J {NAMES[task]}（在轨配置读平均模型，种子 42 到 46）",
                    [("按节点混合（加强版）", f"{task}-per_node_all_avg{rows}-s{{s}}"), ("只让强星训练", f"{task}-backbone_avg{rows}-s{{s}}"),
                     ("理想中心化", f"{task}-ideal_avg{rows}-s{{s}}")],
                    "我们的方法", f"{task}-all_avg{rows}-s{{s}}", S42, True, day=day)
    print("\n#### J 我们的方法领先多少，随模型大小（一天结束，平均模型，种子 42 到 46）\n")
    print("| 模型 | 对只让强星训练 | 对按节点混合 | 离理想中心化 |")
    print("| --- | --- | --- | --- |")
    for task in ("t7", "t1", "t5", "t4", "t3", "t6"):
        rows = VISION_ROWS.get(task, "")
        ours = A.values(f"{task}-all_avg{rows}-s{{s}}", S42, True)
        cells = [A.contrast_cell(ours, A.values(f"{task}-{config}{rows}-s{{s}}", S42, True)) if ours else "未运行"
                 for config in ("backbone_avg", "per_node_all_avg", "ideal_avg")]
        print(f"| {NAMES[task]} | " + " | ".join(cells) + " |")


def section_k():
    print("\n## K hpc70、hpc71：一半大的星座（60 颗）")
    for task, rows in MAIN:
        A.table(f"K {NAMES[task]}，60 颗（在轨配置读平均模型）",
                [("按节点混合（加强版）", f"{task}-per_node_all_avg{rows}-n60-s{{s}}"), ("只让强星训练", f"{task}-backbone_avg{rows}-n60-s{{s}}"),
                 ("理想中心化", f"{task}-ideal_avg{rows}-n60-s{{s}}")],
                "我们的方法", f"{task}-all_avg{rows}-n60-s{{s}}", S42, True)
        A.table(f"K {NAMES[task]}，60 颗：地面服务器版 HO-FL 原版（复本）", [("HO-FL 原版，1 个地面站", f"{task}-ground{rows}-n60-s{{s}}")],
                "我们的方法", f"{task}-all_avg{rows}-n60-s{{s}}", S42, False)
    print("\n#### K 每个配置随星座大小（一天结束，在轨读平均模型、地面服务器版读复本，种子 42 到 46）\n")
    print("| 任务 | 配置 | 60 颗 | 120 颗 | 240 颗 |")
    print("| --- | --- | --- | --- | --- |")
    for task, rows in MAIN:
        for config, served in (("all_avg", True), ("backbone_avg", True), ("per_node_all_avg", True), ("ideal_avg", True), ("ground", False)):
            cells = [A.fmt(A.values(f"{task}-{config}{rows}{size}-s{{s}}", S42, served)) for size in ("-n60", "", "-n240")]
            print(f"| {NAMES[task]} | {config} | " + " | ".join(cells) + " |")


def knob_section(title, key, settings, configs, tasks, default_word, word=None):
    """Every configuration at every setting of a knob (``key`` in the label), against our method at the same setting
    and against itself at the default (the main comparison's run). ``word`` formats a setting for the reader."""
    def named(s):
        return default_word if s is None else (word.format(s) if word else f"{key} {s:g}")

    print(f"\n## {title}")
    for task, rows in tasks:
        print(f"\n#### {NAMES[task]}（一天结束，平均模型，种子 42 到 46）\n")
        print("| 配置 | " + " | ".join(named(s) for s in settings) + " |")
        print("| --- |" + " --- |" * len(settings))
        for name, config in configs:
            cells = [A.fmt(A.values(f"{task}-{config}{rows}{'' if s is None else f'-{key}{s:g}'}-s{{s}}", S42, True)) for s in settings]
            print(f"| {name} | " + " | ".join(cells) + " |")
        for s in settings:
            part = "" if s is None else f"-{key}{s:g}"
            ours = A.values(f"{task}-all_avg{rows}{part}-s{{s}}", S42, True)
            for name, config in configs[1:]:
                line(f"{named(s)}：我们的方法减{name}", ours, A.values(f"{task}-{config}{rows}{part}-s{{s}}", S42, True))
            line(f"{named(s)}：我们的方法减只让强星训练（不受影响，主实验的运行）", ours, A.values(f"{task}-backbone_avg{rows}-s{{s}}", S42, True))
            line(f"{named(s)}：我们的方法减理想中心化（不受影响，主实验的运行）", ours, A.values(f"{task}-ideal_avg{rows}-s{{s}}", S42, True))
        for name, config in configs:
            base = A.values(f"{task}-{config}{rows}-s{{s}}", S42, True)
            for s in settings:
                if s is not None:
                    line(f"{name}：{named(s)} 减{default_word}", A.values(f"{task}-{config}{rows}-{key}{s:g}-s{{s}}", S42, True), base)


IN_ORBIT = (("我们的方法", "all_avg"), ("按节点混合（加强版）", "per_node_all_avg"), ("静态版", "static_all_avg"))
WITH_GROUND = IN_ORBIT + (("地面服务器版 HO-FL 加步长搜索（1 个地面站）", "ground_line_avg"),)


def section_l():
    knob_section("L hpc72、hpc76：星上算力（GPU 卫星和推理芯片卫星快或慢几倍）", "chip", (0.05, 0.1, 0.2, 0.5, None, 3.0, 10.0), IN_ORBIT, MAIN,
                 "原来的算力", word="{:g} 倍")


def section_m():
    knob_section("M hpc73：面内无线电变弱（天线增益每端 dBi）", "rf", (None, 15.0, 12.0, 10.0), WITH_GROUND, MAIN, "20 dBi")


def section_n():
    knob_section("N hpc74：太阳能输入减半", "solar", (None, 0.5), WITH_GROUND, MAIN[:2], "原来的太阳能")


def section_o():
    knob_section("O hpc75：每个轨道面除强星外 9 颗卫星里几颗带 GPU（其余带推理芯片）", "gpu", (0, 2, None, 7, 9), IN_ORBIT, MAIN,
                 "4 颗（主实验）", word="{:g} 颗")


def section_p():
    print("\n## P hpc77：三个较弱的假设同时成立（算力减半、面内无线电 12 dBi、太阳能减半）")
    part = "-chip0.5-rf12-solar0.5"
    for task, rows in MAIN:
        print(f"\n#### {NAMES[task]}（一天结束，平均模型，种子 42 到 46）\n")
        print("| 配置 | 原来 | 三个一起 | 只算力减半 | 只有 12 dBi | 只有太阳能减半 |")
        print("| --- | --- | --- | --- | --- | --- |")
        for name, config in WITH_GROUND:
            cells = [A.fmt(A.values(f"{task}-{config}{rows}{extra}-s{{s}}", S42, True)) for extra in ("", part, "-chip0.5", "-rf12", "-solar0.5")]
            print(f"| {name} | " + " | ".join(cells) + " |")
        ours = A.values(f"{task}-all_avg{rows}{part}-s{{s}}", S42, True)
        for name, config in WITH_GROUND[1:]:
            line(f"三个一起：我们的方法减{name}", ours, A.values(f"{task}-{config}{rows}{part}-s{{s}}", S42, True))
        line("三个一起：我们的方法减只让强星训练（不受影响，主实验的运行）", ours, A.values(f"{task}-backbone_avg{rows}-s{{s}}", S42, True))
        for name, config in WITH_GROUND:
            line(f"{name}：三个一起减原来", A.values(f"{task}-{config}{rows}{part}-s{{s}}", S42, True), A.values(f"{task}-{config}{rows}-s{{s}}", S42, True))


# (name, configuration, label part after the head rule): the label of the closest competitor carries its local steps
MIX_ROWS = (("我们的方法", "all_avg", ""), ("按节点混合（加强版）", "per_node_all_avg", ""), ("只让强星训练", "backbone_avg", ""),
            ("理想中心化", "ideal_avg", ""), ("地面服务器版 HO-FL 加步长搜索（1 个地面站）", "ground_line_avg", ""),
            ("3 个地面站、计算和我们一样多（最近的对照）", "ground_line_avg-3gs", "-e10"))
MIXES = (("alike", "几乎一样"), (None, "主实验"), ("apart", "差异很大"))


def section_q():
    print("\n## Q hpc78：各轨道面之间的数据有多不同（几乎一样、主实验、差异很大）")
    for task, rows in MAIN:
        def label(config, after, mix):
            return f"{task}-{config}{rows}{after}{'' if mix is None else '-' + mix}-s{{s}}"

        print(f"\n#### {NAMES[task]}（一天结束，平均模型，种子 42 到 46）\n")
        print("| 配置 | " + " | ".join(word for _, word in MIXES) + " |")
        print("| --- |" + " --- |" * len(MIXES))
        for name, config, after in MIX_ROWS:
            print(f"| {name} | " + " | ".join(A.fmt(A.values(label(config, after, mix), S42, True)) for mix, _ in MIXES) + " |")
        for mix, word in MIXES:
            ours = A.values(label("all_avg", "", mix), S42, True)
            for name, config, after in MIX_ROWS[1:]:
                line(f"{word}：我们的方法减{name}", ours, A.values(label(config, after, mix), S42, True))
        for name, config, after in MIX_ROWS:
            base = A.values(label(config, after, None), S42, True)
            for mix, word in MIXES:
                if mix:
                    line(f"{name}：{word}减主实验", A.values(label(config, after, mix), S42, True), base)


if __name__ == "__main__":
    for key, function in (("I", section_i), ("J", section_j), ("K", section_k), ("L", section_l), ("M", section_m), ("N", section_n), ("O", section_o), ("P", section_p),
                          ("Q", section_q)):
        if key in WHICH:
            function()
