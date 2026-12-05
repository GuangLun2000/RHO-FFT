"""Our method against the baselines in their original form (no step search, no served average, HO-FL's rule), the
strengthened baselines (with our step search and served average) and the ideal; usual data, test, a day, seeds 42 to
46. The original baselines ran before the served model existed (hpc3, hpc5, hpc8, hpc12; their code paths have not
changed since: the plain backbone runs of hpc3 and hpc5 are bit-identical to hpc30's), so the common reading is the
replica; the served model is shown where it exists. Paired contrasts over seeds (acc.contrast).
Usage: python baselines.py"""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import table_final as T
import acc

SEEDS = range(42, 47)
# (label config, plain words, family)
ROWS = (("ideal_avg", "理想中心化（上限）", "上限"),
        ("all_avg", "我们的方法", "混合阶（按层、跟着轨道）"),
        ("static_all_avg", "静态分界，加我们的步长搜索和平均模型", "混合阶（按层、固定）"),
        ("per_node_all_avg", "按节点混合，加我们的步长搜索和平均模型", "混合阶（按节点）"),
        ("full", "实现说明里的完整方法（零阶沿随机方向）", "混合阶（按层、跟着轨道）"),
        ("ground_line_avg", "HO-FL 加我们的步长搜索和平均模型（1 个地面站）", "混合阶（按层、固定）"),
        ("ground_line_avg-3gs", "HO-FL 加我们的步长搜索和平均模型（3 个地面站）", "混合阶（按层、固定）"),
        ("ground", "HO-FL 原版：地面服务器（1 个地面站）、固定分界、零阶沿随机方向", "混合阶（按层、固定）"),
        ("ground-3gs", "HO-FL 原版，3 个地面站", "混合阶（按层、固定）"),
        ("per_node_brief", "按节点混合原版（HDO：强星全一阶，其余全零阶）", "混合阶（按节点）"),
        ("backbone_avg", "只让强星训练（在轨 FedAvg）", "纯一阶"),
        ("neighbour", "只和相邻轨道面平均（DFedSat，只有强星训练）", "纯一阶"),
        ("zo_flood", "纯零阶泛洪（所有卫星只做前向，视觉任务的分类头仍反传）", "纯零阶"))
TASKS = (("RESISC45（分类头按类别平均）", "t3-{c}-hr-s{s}"), ("EuroSAT", "t2-{c}-s{s}"), ("HumAID", "t1-{c}-s{s}"))
# Where the grid continued above 100 moved a configuration's step (hpc47), its test runs at the new step (hpc48) replace
# the old ones; the old runs stay in the table as an extra row.
MOVED = {"t1": {"zo_flood": "zo_flood-lr300"}}
OLD_ROWS = {"zo_flood": "纯零阶泛洪，网格边上的步长 100（hpc47 以前的数字）"}


def read(pattern, config):
    replica, served, where, steps = {}, {}, set(), set()
    for seed in SEEDS:
        run = T.find(pattern.format(c=config, s=seed))
        if run is None:
            continue
        row = T.curve(run)[-1]
        where.add(run.parent.parent.name)
        replica[seed] = 100 * row["accuracy"]
        if "averaged_accuracy" in row:
            served[seed] = 100 * row["averaged_accuracy"]
        text = (run / "config.json").read_text()
        steps.add(text.split('"server_lr":')[1].split(",")[0].strip())
    return replica, served, where, steps


def cell(values):
    if not values:
        return "未运行"
    m, sd, n = acc.mean_sd(values)
    return f"{m:.1f} ± {sd:.1f}" + (f"（{n}）" if n != 5 else "")


def lead(ours, other):
    seeds, diffs, m, se, verdict = acc.contrast(ours, other)
    if m is None:
        return "—"
    text = f"{m:+.1f}"
    return f"**{text}**" if verdict == "成立" else text + ("（反）" if verdict == "反过来成立" else "")


if __name__ == "__main__":
    for title, pattern in TASKS:
        print(f"\n### {title}\n")
        print("| 方法 | 类别 | 复本 | 平均模型 | 我们的方法领先（复本） | 我们的方法领先（平均模型） | 步长 | 会话 |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        ours = read(pattern, "all_avg")
        moved = MOVED.get(pattern[:2], {})
        rows = [(moved.get(config, config), name, family) for config, name, family in ROWS]
        rows += [(config, OLD_ROWS[config], family) for config, _, family in ROWS if config in moved]
        for config, name, family in rows:
            replica, served, where, steps = read(pattern, config)
            print(f"| {name} | {family} | {cell(replica)} | {cell(served) if served else '没有记录'} | "
                  f"{'' if config == 'all_avg' else lead(ours[0], replica)} | {'' if config == 'all_avg' or not served else lead(ours[1], served)} | "
                  f"{', '.join(sorted(steps)) or '—'} | {', '.join(sorted(where)) or '—'} |")
