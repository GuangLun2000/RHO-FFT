"""hpc38: the server step selected by the mean over the whole validation curve ("day protocol") instead of the last three
evaluations (the brief's protocol). Per setting, every method under both protocols (a method whose step is the same
under both has one set of runs), end of the day and mean over the day (evaluations after the first), replica and served;
our method's margins under each protocol. Usage: python protocol38.py"""
import io, contextlib, json, statistics
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import table_final as T
import acc

METHODS = (("ours", "all_avg"), ("per_node", "per_node_all_avg"), ("static", "static_all_avg"), ("backbone", "backbone_avg"), ("ideal", "ideal_avg"))
NAMES = {"ours": "我们的方法", "per_node": "按节点混合", "static": "静态分界", "backbone": "只让强星训练", "ideal": "理想中心化"}
# (title, pattern, {role: day-protocol suffix inserted before the seed, when the step changes})
SETTINGS = (("HumAID", "t1-{c}{lr}-s{s}", {"ours": "-lr30", "per_node": "-lr30", "backbone": "-lr30"}),
            ("HumAID，α=0.1", "t1-{c}{lr}-s{s}-sa0.1", {"ours": "-lr30", "per_node": "-lr30", "backbone": "-lr30"}),
            ("RESISC45（不加分类头平均）", "t3-{c}{lr}-s{s}", {"static": "-lr30"}))


def curve(label):
    run = T.find(label)
    if run is None:
        return None
    rows = T.curve(run)
    return run.parent.parent.name, rows


def collect(pattern, config, lr):
    out = {"end": ({}, {}), "day": ({}, {})}
    where = set()
    for seed in range(42, 47):
        got = curve(pattern.format(c=config, lr=lr, s=seed))
        if got is None:
            continue
        where.add(got[0])
        rows = got[1]
        out["end"][0][seed] = 100 * rows[-1]["accuracy"]
        out["day"][0][seed] = 100 * statistics.mean(r["accuracy"] for r in rows[1:])
        if "averaged_accuracy" in rows[-1]:
            out["end"][1][seed] = 100 * rows[-1]["averaged_accuracy"]
            out["day"][1][seed] = 100 * statistics.mean(r["averaged_accuracy"] for r in rows[1:])
    return out, sorted(where)


def fmt(v):
    if not v:
        return "—"
    m, sd, n = acc.mean_sd(v)
    return f"{m:.1f}" + (f"（{n}）" if n != 5 else "")


def margin(a, b):
    seeds, diffs, m, se, verdict = acc.contrast(a, b)
    if m is None:
        return "—"
    text = f"{m:+.1f}"
    text = f"**{text}**" if verdict == "成立" else (text + "（反）" if verdict == "反过来成立" else text)
    return text + (f"（{len(seeds)}）" if len(seeds) != 5 else "")


for title, pattern, changed in SETTINGS:
    brief = {role: collect(pattern, config, "") for role, config in METHODS}
    day = {role: (collect(pattern, config, changed[role]) if role in changed else brief[role]) for role, config in METHODS}
    print(f"\n### {title}\n")
    print("| 方法 | 实现说明的选法：结束时（复本 / 平均模型） | 全天平均（复本 / 平均模型） | 按全天平均选：结束时 | 全天平均 | 会话 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for role, _ in METHODS:
        b, d = brief[role][0], day[role][0]
        mark = "" if role in changed else "（步长不变）"
        print(f"| {NAMES[role]}{mark} | {fmt(b['end'][0])} / {fmt(b['end'][1])} | {fmt(b['day'][0])} / {fmt(b['day'][1])} | "
              f"{fmt(d['end'][0])} / {fmt(d['end'][1])} | {fmt(d['day'][0])} / {fmt(d['day'][1])} | "
              f"{', '.join(sorted(set(brief[role][1]) | set(day[role][1])))} |")
    print("\n我们的方法的领先（平均模型；结束时 / 全天平均）：\n")
    print("| 选法 | 对按节点混合 | 对静态分界 | 对只让强星训练 | 对理想中心化 |")
    print("| --- | --- | --- | --- | --- |")
    for name, table in (("实现说明（最后三次评估）", brief), ("全天平均", day)):
        ours = table["ours"][0]
        cells = [f"{margin(ours['end'][1], table[r][0]['end'][1])} / {margin(ours['day'][1], table[r][0]['day'][1])}"
                 for r in ("per_node", "static", "backbone", "ideal")]
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("\n复本：\n")
    print("| 选法 | 对按节点混合 | 对静态分界 | 对只让强星训练 | 对理想中心化 |")
    print("| --- | --- | --- | --- | --- |")
    for name, table in (("实现说明（最后三次评估）", brief), ("全天平均", day)):
        ours = table["ours"][0]
        cells = [f"{margin(ours['end'][0], table[r][0]['end'][0])} / {margin(ours['day'][0], table[r][0]['day'][0])}"
                 for r in ("per_node", "static", "backbone", "ideal")]
        print(f"| {name} | " + " | ".join(cells) + " |")
