"""How fast our method gets there: the hour at which the mean curve of our method (replica, seeds 42 to 46) first
reaches each baseline's accuracy at the end of the day, and the hour from which it stays above the baseline's curve.
Replica for every method, since the original baselines have no served reading. Usual data, test, hourly evaluations.
Usage: python speed.py"""
import io, contextlib, statistics
with contextlib.redirect_stdout(io.StringIO()):
    import table_final as T
from baselines import MOVED   # a step moved by the continued grid (hpc47): the runs at the new step (hpc48)

SEEDS = range(42, 47)
ROWS = (("ground", "HO-FL 原版，1 个地面站"), ("ground-3gs", "HO-FL 原版，3 个地面站"), ("per_node_brief", "HDO 式按节点混合（原版）"),
        ("per_node_all_avg", "按节点混合（加强版）"), ("static_all_avg", "静态分界"), ("backbone_avg", "只让强星训练"),
        ("neighbour", "相邻平均（DFedSat 式）"), ("zo_flood", "纯零阶泛洪"), ("ideal_avg", "理想中心化"))
TASKS = (("RESISC45（分类头平均）", "t3-{c}-hr-s{s}"), ("EuroSAT", "t2-{c}-s{s}"), ("HumAID", "t1-{c}-s{s}"))


def mean_curve(pattern, config):
    curves = []
    for seed in SEEDS:
        run = T.find(pattern.format(c=config, s=seed))
        if run is not None:
            curves.append([100 * row["accuracy"] for row in T.curve(run)])
    if not curves:
        return None, 0
    length = min(len(c) for c in curves)
    return [statistics.mean(c[i] for c in curves) for i in range(length)], len(curves)


if __name__ == "__main__":
    for title, pattern in TASKS:
        ours, n = mean_curve(pattern, "all_avg")
        print(f"\n### {title}（我们的方法一天结束时 {ours[-1]:.1f}，{n} 个种子）\n")
        print("| 对照 | 对照一天结束时 | 我们的方法到达这个准确率的时刻 | 从哪个小时起一直高于对照 | 种子数 |")
        print("| --- | --- | --- | --- | --- |")
        for config, name in ROWS:
            theirs, m = mean_curve(pattern, MOVED.get(pattern[:2], {}).get(config, config))
            if theirs is None:
                print(f"| {name} | 未运行 | — | — | 0 |")
                continue
            length = min(len(ours), len(theirs))
            reach = next((hour for hour in range(length) if ours[hour] >= theirs[length - 1]), None)
            above = next((hour for hour in range(length) if all(ours[h] > theirs[h] for h in range(hour, length))), None)
            print(f"| {name} | {theirs[length - 1]:.1f} | " + (f"第 {reach} 小时" if reach is not None else "一天内没有到达") + " | "
                  + (f"第 {above} 小时" if above is not None else "—") + f" | {m} |")
