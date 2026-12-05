"""The sessions of 2026-12-05 evening (hpc67 to hpc79): every comparison they were run for, as paired contrasts over
seeds (acc.contrast), with the helpers of afternoon.py. Reads every session folder under HPC_RESULTS.
Section R: what the forward-only satellites add and could add (the zeroth-order question; hpc79 and earlier runs).
Section S: the forward-only satellites choose the served model (hpc80, variant pick).
Usage: HPC_RESULTS=<merged folder> python evening.py [section ...]   (sections: I J K L M N O P Q R S; default all)"""
import glob, json, os, re, statistics, sys

import afternoon as A

S42 = A.S42
WHICH = [a for a in sys.argv[1:] if not a.startswith("-")] or list("IJKLMNOPQRS")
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


def section_r():
    print("\n## R 推理芯片卫星的数据带来多少、最多能带来多少（零阶的问题；hpc79 和已有运行）")
    print("\n#### 一天结束 / 全天平均（平均模型，种子 42 到 46）\n")
    configs = (("我们的方法", "all_avg"), ("去掉推理芯片卫星", "all_noz_avg"), ("去掉步长搜索（照常测、不使用）", "all_nosearch_avg"),
               ("推理芯片卫星反传最上面几层（hpc79，只有 HumAID）", "all_ztop_avg"), ("理想中心化", "ideal_avg"))
    print("| 任务 | " + " | ".join(name for name, _ in configs) + " |")
    print("| --- |" + " --- |" * len(configs))
    for task, rows in MAIN:
        cells = []
        for _, config in configs:
            label = f"{task}-{config}{rows}-s{{s}}"
            end, day = A.values(label, S42, True), A.values(label, S42, True, day=True)
            cells.append(f"{A.fmt(end)} / {A.fmt(day)} {','.join(A.where(label, S42))}" if end else "未运行")
        print(f"| {NAMES[task]} | " + " | ".join(cells) + " |")
    for task, rows in MAIN:
        ours = f"{task}-all_avg{rows}-s{{s}}"
        for name, config in configs[1:]:
            theirs = f"{task}-{config}{rows}-s{{s}}"
            line(f"{NAMES[task]}：我们的方法减{name}", A.values(ours, S42, True), A.values(theirs, S42, True))
            line(f"{NAMES[task]}：我们的方法减{name}，全天平均", A.values(ours, S42, True, day=True), A.values(theirs, S42, True, day=True))
    ztop, nosearch = "t1-all_ztop_avg-s{s}", "t1-all_nosearch_avg-s{s}"
    line("HumAID：反传最上面几层减去掉步长搜索（两者都不延伸步长）", A.values(ztop, S42, True), A.values(nosearch, S42, True))
    line("HumAID：反传最上面几层减去掉步长搜索，全天平均", A.values(ztop, S42, True, day=True), A.values(nosearch, S42, True, day=True))
    print("\n#### HumAID：0 颗 GPU 卫星（强星加 9 颗推理芯片卫星）对只让强星训练的两个步长\n")
    gpu0 = A.values("t1-all_avg-gpu0-s{s}", S42, True)
    line("0 颗 GPU 卫星减只让强星训练（步长 100，主表）", gpu0, A.values("t1-backbone_avg-s{s}", S42, True))
    line("0 颗 GPU 卫星减只让强星训练（步长 30，hpc38）", gpu0, A.values("t1-backbone_avg-lr30-s{s}", S42, True))
    line("我们的方法（4 颗）减只让强星训练（步长 30，hpc38）", A.values("t1-all_avg-s{s}", S42, True), A.values("t1-backbone_avg-lr30-s{s}", S42, True))
    run = A.run_of("t1-all_avg-gpu0-s42")
    if run is not None:
        rounds = [json.loads(text) for text in open(run / "rounds.jsonl")]
        counted = [r["channels"]["counted"] for r in rounds if r.get("channels")]
        senders = [r["channels"]["fo_n"][-1] for r in rounds if r.get("channels") and r["channels"].get("fo_n")]
        print(f"- 0 颗 GPU 卫星，种子 42（{run.parent.parent.name}）：每轮平均 {statistics.mean(counted):.1f} 个参与者计入除数，"
              f"{statistics.mean(senders):.1f} 个送来一阶更新")
    print("\n#### 挑对外用的模型（离线）：每次评估取测试损失更低的那个（正在训练的模型或一个轨道周期的平均），全天平均\n")
    print("| 任务 | 配置 | 平均模型 | 挑选后 | 各种子的差 | 挑了正在训练的模型 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for task, rows in MAIN:
        for name, config in (("我们的方法", "all_avg"), ("按节点混合（加强版）", "per_node_all_avg"), ("只让强星训练", "backbone_avg")):
            served, picked, share, where = [], [], [], set()
            for seed in S42:
                run = A.run_of(f"{task}-{config}{rows}-s{seed}")
                curve = A.T.curve(run)[1:] if run is not None else []
                if not curve or "averaged_loss" not in curve[0]:
                    continue
                where.add(run.parent.parent.name)
                served.append(100 * statistics.mean(r["averaged_accuracy"] for r in curve))
                picked.append(100 * statistics.mean(r["accuracy"] if r["loss"] < r["averaged_loss"] else r["averaged_accuracy"] for r in curve))
                share.append(statistics.mean(r["loss"] < r["averaged_loss"] for r in curve))
            if served:
                print(f"| {NAMES[task]} | {name} | {statistics.mean(served):.1f} | {statistics.mean(picked):.1f} | "
                      f"{'、'.join(f'{b - a:+.1f}' for a, b in zip(served, picked))} | {100 * statistics.mean(share):.0f}%（{','.join(sorted(where))}） |")
    print("\n#### 步长搜索测到什么（我们的方法的步长网格 hpc26：12 个仿真小时，验证集，种子 42 到 44）\n")
    print("每格：测出的倍数的平均 / 说上坡（倍数不大于 0）的轮次占比 / 最后一次验证准确率的平均")
    grid = {}
    for path in sorted(glob.glob(str(A.R / "hpc26" / "runs" / "tune-t*-revised_all*-lr*"))):
        match = re.fullmatch(r"tune-(t\d)-revised_all(-hr)?-lr([\d.]+)(-s\d+)?", os.path.basename(path))
        if not match or not os.path.exists(os.path.join(path, "summary.json")):
            continue
        alphas = [r["search"]["alpha"] for r in map(json.loads, open(os.path.join(path, "rounds.jsonl")))
                  if (r.get("search") or {}).get("reports") and r["search"].get("alpha") is not None]
        last = json.load(open(os.path.join(path, "summary.json")))["last_evaluation"]["accuracy"]
        grid.setdefault((match.group(1) + (match.group(2) or ""), float(match.group(3))), []).append(
            (statistics.mean(alphas), sum(a <= 0 for a in alphas) / len(alphas), 100 * last))
    tasks = sorted({task for task, _ in grid})
    print("\n| 服务器步长 | " + " | ".join(tasks) + " |")
    print("| --- |" + " --- |" * len(tasks))
    for step in sorted({step for _, step in grid}):
        cells = []
        for task in tasks:
            v = grid.get((task, step))
            cells.append(f"{statistics.mean(x[0] for x in v):.2f} / {100 * statistics.mean(x[1] for x in v):.0f}% / {statistics.mean(x[2] for x in v):.1f}（{len(v)}）" if v else "—")
        print(f"| {step:g} | " + " | ".join(cells) + " |")


def picked(label, key="picked_accuracy", day=False):
    """``reading`` for the model the forward-only satellites chose (eval rows of variant pick): {seed: value}."""
    result = {}
    for seed in S42:
        run = A.run_of(label.format(s=seed))
        rows = A.T.curve(run) if run is not None else []
        if not rows or key not in rows[-1]:
            continue
        result[seed] = 100 * (statistics.mean(r[key] for r in rows[1:]) if day else rows[-1][key])
    return result


def section_s():
    print("\n## S hpc80：推理芯片卫星选对外用哪个模型（变体 pick）")
    for task, rows in MAIN:
        label, main = f"{task}-all_pick_avg{rows}-s{{s}}", f"{task}-all_avg{rows}-s{{s}}"
        print(f"\n#### {NAMES[task]}（种子 42 到 46；同一次运行里选出的模型、平均模型、训练中的模型，以及主实验同种子的平均模型）\n")
        print("| 读法 | 选出的模型 | 同一次运行的平均模型 | 同一次运行的训练中模型 | 主实验的平均模型 |")
        print("| --- | --- | --- | --- | --- |")
        for word, day in (("一天结束", False), ("全天平均", True)):
            print(f"| {word} | {A.fmt(picked(label, day=day))} | {A.fmt(picked(label, 'averaged_accuracy', day))} | "
                  f"{A.fmt(picked(label, 'accuracy', day))} | {A.fmt(A.values(main, S42, True, day=day))} |")
        for word, day in (("一天结束", False), ("全天平均", True)):
            line(f"{word}：选出的模型减同一次运行的平均模型", picked(label, day=day), picked(label, "averaged_accuracy", day))
            line(f"{word}：选出的模型减主实验的平均模型", picked(label, day=day), A.values(main, S42, True, day=day))
        shares, runs_seen = [], []
        for seed in S42:
            run = A.run_of(label.format(s=seed))
            if run is None:
                continue
            runs_seen.append(run.parent.parent.name)
            chosen = [r["pick"]["chosen"].get("0") for r in map(json.loads, open(run / "rounds.jsonl")) if r.get("pick")]
            shares.append(sum(c == "replica" for c in chosen) / len(chosen))
        if shares:
            print(f"- 选了训练中模型的轮次：{'、'.join(f'{100 * x:.0f}%' for x in shares)}（{','.join(sorted(set(runs_seen)))}）")
        same_training(label, main)
        rules(label)


def same_training(label, main):
    """Whether the extra forward passes changed training: the served average at every evaluation and the participants
    of every round, against the main comparison's run of the same seed."""
    for seed in S42:
        run, base = A.run_of(label.format(s=seed)), A.run_of(main.format(s=seed))
        if run is None or base is None:
            continue
        ours, theirs = A.T.curve(run), A.T.curve(base)
        gap = max(abs(a["averaged_accuracy"] - b["averaged_accuracy"]) for a, b in zip(ours, theirs))
        rounds = [json.loads(l) for l in open(run / "rounds.jsonl")], [json.loads(l) for l in open(base / "rounds.jsonl")]
        differ = sum(a["participants"] != b["participants"] for a, b in zip(*rounds))
        print(f"- 种子 {seed}：平均模型和主实验（{base.parent.parent.name}）最大相差 {100 * gap:.2f} 个点，参与人数不同的轮次 {differ}/{len(rounds[0])}")


def rules(label):
    """The all-day mean of the served model under other rules of choice, from what the runs logged: the rule run (the
    last round's measurements), the measurements pooled over the last 3 and 6 rounds, and the oracle that reads the
    test loss at every evaluation (the offline upper bound). The evaluation after R rounds serves what rounds < R chose."""
    def served(rows, choose):
        return 100 * statistics.mean(r["accuracy"] if choose(r) == "replica" else r["averaged_accuracy"] for r in rows[1:])
    results = {"本轮测量（跑的规则）": {}, "最近 3 轮合起来": {}, "最近 6 轮合起来": {}, "按测试损失挑（离线上限）": {}, "总用平均模型": {}}
    agree = []
    for seed in S42:
        run = A.run_of(label.format(s=seed))
        if run is None:
            continue
        rows = A.T.curve(run)
        measured = {}
        for r in map(json.loads, open(run / "rounds.jsonl")):
            m = (r.get("pick") or {}).get("measured", {}).get("0")
            if m:
                measured[r["round"]] = m

        def pooled(k):
            def choose(row):
                window = [measured[i] for i in range(row["round"] - k, row["round"]) if i in measured]
                if not window:
                    return "average"
                return "replica" if sum(w["replica_loss"] * w["examples"] for w in window) < sum(w["average_loss"] * w["examples"] for w in window) else "average"
            return choose
        oracle = lambda row: "replica" if row["loss"] < row["averaged_loss"] else "average"
        ran = lambda row: row["groups"][0].get("picked", "average")   # one replica group in these runs (no faults)
        results["本轮测量（跑的规则）"][seed] = served(rows, ran)
        results["最近 3 轮合起来"][seed] = served(rows, pooled(3))
        results["最近 6 轮合起来"][seed] = served(rows, pooled(6))
        results["按测试损失挑（离线上限）"][seed] = served(rows, oracle)
        results["总用平均模型"][seed] = served(rows, lambda row: "average")
        agree.append(statistics.mean(ran(row) == oracle(row) for row in rows[1:]))
    if not agree:
        return
    print("\n| 选法（全天平均） | 五个种子 | 减总用平均模型 |\n| --- | --- | --- |")
    for name, value in results.items():
        cell = "—" if name == "总用平均模型" else A.contrast_cell(value, results["总用平均模型"])
        print(f"| {name} | {A.fmt(value)} | {cell} |")
    print(f"- 推理芯片卫星的选择和按测试损失挑的一致的评估：{'、'.join(f'{100 * x:.0f}%' for x in agree)}")


if __name__ == "__main__":
    for key, function in (("I", section_i), ("J", section_j), ("K", section_k), ("L", section_l), ("M", section_m), ("N", section_n), ("O", section_o), ("P", section_p),
                          ("Q", section_q), ("R", section_r), ("S", section_s)):
        if key in WHICH:
            function()
