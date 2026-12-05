"""hpc42 (a, b): our method against HO-FL with a ground server (same rule and search; one and three stations) and
without the forward-only satellites, RESISC45 with the head rule, replica and served, five seeds, paired."""
import io, contextlib, json, statistics
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import table_final as T
import acc


def values(label_of):
    replica, served, where = {}, {}, set()
    for seed in range(42, 47):
        run = T.find(label_of(seed))
        if run is None:
            continue
        rows = T.curve(run)
        replica[seed] = 100 * rows[-1]["accuracy"]
        if "averaged_accuracy" in rows[-1]:
            served[seed] = 100 * rows[-1]["averaged_accuracy"]
        where.add(run.parent.parent.name)
    return replica, served, sorted(where)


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
    return (f"**{text}**" if verdict == "成立" else text + ("（反）" if verdict == "反过来成立" else "")) + (f"（{len(seeds)}）" if len(seeds) != 5 else "")


for alpha in ("", "-sa0.5", "-sa0.1"):
    ours = values(lambda s: f"t3-all_avg-hr-s{s}{alpha}")
    rows = [("去掉推理芯片卫星", values(lambda s: f"t3-all_noz_avg-hr-s{s}{alpha}"))]
    if not alpha:
        rows = [("地面服务器版 HO-FL，1 个地面站", values(lambda s: f"t3-ground_line_avg-hr-s{s}")),
                ("地面服务器版 HO-FL，3 个地面站", values(lambda s: f"t3-ground_line_avg-3gs-hr-s{s}"))] + rows
    title = {"": "常规数据", "-sa0.5": "面内数据差异 0.5", "-sa0.1": "面内数据差异 0.1"}[alpha]
    print(f"\n### RESISC45，分类头平均，{title}\n")
    print("| 配置 | 复本 | 平均模型 | 我们的方法领先（复本） | 我们的方法领先（平均模型） | 会话 |")
    print("| --- | --- | --- | --- | --- | --- |")
    print(f"| 我们的方法 | {fmt(ours[0])} | {fmt(ours[1])} | | | {', '.join(ours[2])} |")
    for name, v in rows:
        print(f"| {name} | {fmt(v[0])} | {fmt(v[1])} | {margin(ours[0], v[0])} | {margin(ours[1], v[1])} | {', '.join(v[2])} |")
