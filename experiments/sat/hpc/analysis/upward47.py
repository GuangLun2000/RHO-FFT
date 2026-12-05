"""hpc47 / hpc48: the step grids continued above 100 where the best step was the largest one tried. For every such
configuration, the validation score of each step (mean of the last three evaluations, 12 simulated hours, seed 42) over
the old grid and the new steps together, and the step selected by the grid rule and by the day rule.
Usage: python upward47.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report as R
import sessions as S
from results_root import RESULTS

OLD = ("hpc2", "hpc4", "hpc26", "hpc28", "hpc32")
NAMES = {"revised_all": "我们的方法", "per_node_all": "按节点混合（加强版）", "backbone": "只让强星训练", "per_node_all+hr": "按节点混合（加强版）",
         "zo_flood": "纯零阶泛洪", "zo_flood+hr": "纯零阶泛洪", "per_node_brief": "HDO 式按节点混合（原版）",
         "per_node_brief+hr": "HDO 式按节点混合（原版）", "neighbour": "相邻平均（DFedSat 式）"}
TASKS = {"t1": "HumAID", "t2": "EuroSAT", "t3": "RESISC45（分类头平均）"}


def tunings():
    """``{(task, key): (labels, results)}`` over the old grids, hpc47 and hpc48, merged per configuration."""
    roots = [str(RESULTS / name) for name in OLD]
    steps = R.steps_of_five(roots)
    method, baselines = R.steps_from(roots[2], S.hpc26()), R.steps_from(roots[3], S.hpc28())
    merged = {}
    sessions = [(root, session) for root, session in zip(roots, (S.hpc2(), S.hpc4(), S.hpc26(), S.hpc28(), S.hpc32({**method, **baselines})))]
    sessions.append((str(RESULTS / "hpc47"), S.hpc47(steps)))
    root48 = RESULTS / "hpc48"
    if root48.exists():
        sessions.append((str(root48), S.hpc48(*R.continued_steps(roots, str(RESULTS / "hpc47")))))
    for root, session in sessions:
        results = {run.label: R.read_run(root, run) for run in session.runs}
        for tuning in session.tunings:
            labels, known = merged.get((tuning.task, tuning.config), ((), {}))
            prefix = Path(root).name + "/"
            merged[tuning.task, tuning.config] = (labels + tuple((step, prefix + label) for step, label in tuning.labels),
                                                  {**known, **{prefix + label: results[label] for _, label in tuning.labels}})
    return merged


if __name__ == "__main__":
    merged = tunings()
    keys = [key for key in list(S.UPWARD) + [("t3", "per_node_brief+hr")] if key in merged]
    print("| 任务 | 方法 | 各步长的验证集得分（最后三次评估的平均，%） | 选出的步长（最后三次） | 选出的步长（全天平均） |")
    print("| --- | --- | --- | --- | --- |")
    for task, key in keys:
        labels, results = merged[task, key]
        tuning = S.Tuning(task, key, tuple(sorted(labels)))
        grid, scores, note = R.select(tuning, results, "grid")
        day = R.select(tuning, results, "day")[0]
        cells = "，".join(f"{step:g}: " + (f"{100 * score:.1f}" if score is not None else "未完成") for step, score in sorted(scores.items()))
        print(f"| {TASKS[task]} | {NAMES[key]} | {cells} | {grid:g} | {day:g} |" if grid is not None and day is not None else
              f"| {TASKS[task]} | {NAMES[key]} | {cells} | {grid} | {day} |")
