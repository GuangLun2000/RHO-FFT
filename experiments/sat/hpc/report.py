#!/usr/bin/env python
"""The report of an HPC session, in Chinese, written for the research lead from the run directories alone.

    python experiments/sat/hpc/report.py --session hpc1 --root <session root> [--tuned-from <hpc1 root>]

It writes ``report.md`` and ``report.json`` into the root and prints the report. What it says follows fixed rules,
which the tests check on made-up run directories:

- a run's numbers come from its own files (``runs/<label>/summary.json``, ``eval.jsonl``, ``config.json``,
  ``run_meta.json``), and every table names the run directory;
- the server step is selected by the rule of the brief (section 10.2): the highest mean of the last three
  evaluations among 1, 3 and 10, then 30 only when 10 is best; a run that did not complete takes no part; a tie
  goes to the smaller step;
- a run that did not run is written as "未运行", never estimated.

Imports nothing beyond the standard library and the session lists, so it runs anywhere the files are.
"""
import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import sessions as S  # noqa: E402

EXPECTED = json.loads((REPO / "experiments" / "sat" / "e0" / "expected.json").read_text())
STATUS_WORDS = {"COMPLETED": "完成", "DIVERGED": "发散", "FAILED": "失败", "INTERRUPTED": "中断", "RUNNING": "进行中", "NOT RUN": "未运行"}
TARGETS = (0.8, 0.9, 0.95)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def read_jsonl(path):
    rows = []
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass   # a line still being written
    return rows


def mean(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def read_run(root, run, ended=True):
    """What the report needs from one run directory. ``ended``: the session is over, so a run that still says
    RUNNING and has no record of its end was stopped from outside (the job ended or was cancelled)."""
    path = Path(root) / "runs" / run.label
    summary, meta, state, config = (read_json(path / name) for name in ("summary.json", "run_meta.json", "status.json", "config.json"))
    evals = [row for row in read_jsonl(path / "eval.jsonl") if not row.get("final")]
    status = (summary or {}).get("status") or (meta or {}).get("status") or (state or {}).get("status") or "NOT RUN"
    if status == "RUNNING" and meta is None and ended:
        status = "INTERRUPTED"
    result = {"label": run.label, "what": run.describe(), "task": run.task, "config": run.config, "status": status,
              "server_lr": run.server_lr, "evaluations": len(evals), "wall_min": (meta or {}).get("wall_s") and meta["wall_s"] / 60,
              "error": (meta or {}).get("error") or (state or {}).get("error")}
    if evals:
        accuracy = [row["accuracy"] for row in evals]
        last = evals[-1]
        result.update(final=accuracy[-1], last3=mean(accuracy[-3:]) if len(accuracy) >= 3 else None, hours=last["sim_hours"],
                      macro_f1=last.get("macro_f1"), held_out=last.get("held_out_accuracy"),
                      reach={target: next((row["sim_hours"] for row in evals if row["accuracy"] >= target), None) for target in TARGETS})
        classes = (config or {}).get("classes") or []
        per_class = ((last.get("groups") or [{}])[0]).get("per_class_accuracy") or []
        present = [(value, classes[index] if index < len(classes) else str(index)) for index, value in enumerate(per_class) if value is not None]
        if present:
            result["worst"] = min(present)
    if summary:
        result["seconds_per_round"] = summary.get("wall_s_per_round")
    if config and not config.get("tiny"):   # the synthetic assets of a dry run have no reference hashes
        land, data = config.get("land_source"), "zonly" if run.zonly else "base"
        expected_trace = EXPECTED["trace_sha256"].get(land)
        expected_partition = EXPECTED["partition_sha256"].get(f"{run.task}-{data}-s{run.seed}")
        result["inputs"] = {"trace": None if expected_trace is None else config.get("trace_sha256") == expected_trace,
                            "partition": None if expected_partition is None else config.get("partition_sha256") == expected_partition}
    if config:
        git = config.get("git")
        result["environment"] = {"gpu": config.get("gpu"), "torch": config.get("torch_version"), "git": git.get("head") if isinstance(git, dict) else git}
    return result


def select(tuning, results):
    """``(selected step or None, {step: score}, note)`` by the rule of section 10.2 (see the module docstring)."""
    scores = {step: (results[label]["last3"] if results[label]["status"] == "COMPLETED" else None) for step, label in tuning.labels}
    base = {step: score for step, score in scores.items() if step in (1.0, 3.0, 10.0) and score is not None}
    if not base:
        return None, scores, "1、3、10 都没有完成的运行"
    best = max(sorted(base), key=lambda step: base[step])   # max keeps the first of equal scores: the smaller step
    note = ""
    if best == 10.0:
        if scores.get(30.0) is None:
            note = "最好的是 10，30 没有完成的运行"
        elif scores[30.0] > base[10.0]:
            best, note = 30.0, "最好的是 10，再看 30：30 更好"
        else:
            note = "最好的是 10，再看 30：30 不更好"
    return best, scores, note


def steps_from(root):
    """The selected server step of every tuned configuration of hpc1 whose runs are under ``root``."""
    session = S.hpc1()
    results = {run.label: read_run(root, run) for run in session.runs}
    return {(tuning.task, tuning.config): step for tuning in session.tunings
            for step in [select(tuning, results)[0]] if step is not None}


def previous_runs(session, root, previous_root):
    """The runs of the session that repeat an earlier run (``Session.previous``) next to that run: end accuracy,
    mean of the last three evaluations, the largest difference over the evaluations, and whether the final
    parameters are bitwise the same."""
    rows = []
    for old, label in session.previous:
        then_dir, now_dir = Path(previous_root) / "study" / old, Path(root) / "runs" / label
        then_summary, now_summary = read_json(then_dir / "summary.json") or {}, read_json(now_dir / "summary.json") or {}
        then = [row["accuracy"] for row in read_jsonl(then_dir / "eval.jsonl") if not row.get("final")]
        now = [row["accuracy"] for row in read_jsonl(now_dir / "eval.jsonl") if not row.get("final")]
        rows.append({"previous": old, "label": label, "then": then[-1] if then else None, "now": now[-1] if now else None,
                     "largest": max((abs(a - b) for a, b in zip(then, now)), default=None),
                     "same_bits": (then_summary.get("final_parameter_sha256") == now_summary.get("final_parameter_sha256"))
                     if then_summary and now_summary else None})
    return rows


def collect(session, root, previous_root=None):
    root = Path(root)
    launch = read_json(root / "session.json") or {}
    ended = bool(launch.get("finished_at")) or not launch
    results = {run.label: read_run(root, run, ended) for run in session.runs}
    tunings = []
    for tuning in session.tunings:
        step, scores, note = select(tuning, results)
        tunings.append({"task": tuning.task, "config": tuning.config, "selected": step, "scores": scores, "note": note,
                        "labels": dict(tuning.labels)})
    questions = [{"text": question.text, "held_out": question.held_out,
                  "pairs": [{"a": a, "b": b} for a, b in question.pairs]} for question in session.questions]
    return {"session": session.name, "title": session.title, "notes": list(session.notes), "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "launch": launch, "runs": results, "order": [run.label for run in session.runs],
            "tunings": tunings, "questions": questions,
            "previous": previous_runs(session, root, previous_root) if previous_root and session.previous else [], "previous_root": str(previous_root) if previous_root else None}


# --- rendering -------------------------------------------------------------------------------------------------------

def pct(value, digits=1):
    return "未运行" if value is None else f"{100 * value:.{digits}f}"


def hours(value):
    return "没有" if value is None else f"{value:g}"


def short(label, runs):
    return runs[label]["what"].split(" · ")[1] if label in runs else label


def usable(result):
    return result is not None and result["status"] in ("COMPLETED", "DIVERGED") and result.get("final") is not None


def pair_line(a, b, runs, held_out):
    ra, rb = runs.get(a), runs.get(b)
    if not usable(ra) or not usable(rb):
        missing = [label for label, result in ((a, ra), (b, rb)) if not usable(result)]
        return f"`{a}` 对 `{b}`：未运行（{', '.join(missing)} 没有结果）"
    score = lambda result: result["last3"] if result["last3"] is not None else result["final"]   # noqa: E731
    line = (f"{short(a, runs)} {pct(score(ra))}% 对 {short(b, runs)} {pct(score(rb))}%"
            f"（最后三次评估平均，差 {100 * (score(ra) - score(rb)):+.1f} 个点；结束时 {pct(ra['final'])} 对 {pct(rb['final'])}）")
    if held_out:
        line += f"；River {pct(ra.get('held_out'))}% 对 {pct(rb.get('held_out'))}%"
    return line


def render(data):
    runs, launch = data["runs"], data["launch"]
    total = len(runs)
    count = lambda *states: sum(result["status"] in states for result in runs.values())   # noqa: E731
    lines = [f"# HPC 会话报告：{data['title']}", ""]
    env = launch.get("environment") or {}
    head = [f"会话 `{data['session']}`", f"生成于 {data['generated_at']} UTC"]
    if launch.get("commit"):
        head.append(f"代码 `{launch['commit'][:12]}`")
    if env.get("gpu"):
        head.append(f"GPU {env['gpu']} × {launch.get('gpus')}，每张卡同时 {launch.get('per_gpu')} 次运行")
    if env.get("torch"):
        head.append(f"PyTorch {env['torch']}")
    lines.append(" · ".join(head) + "。")
    status = f"运行 {count('COMPLETED')}/{total} 完成，{count('FAILED', 'INTERRUPTED')} 失败或中断，{count('DIVERGED')} 发散，{count('NOT RUN')} 未运行"
    if launch.get("wall_s"):
        status += f"；会话用时 {launch['wall_s'] / 60:.0f} 分钟，约 {launch['wall_s'] / 3600 * (launch.get('gpus') or 1):.1f} GPU 小时（占用的卡数 × 用时）"
    lines += [status + "。", ""] + [f"- {note}" for note in data["notes"]] + [""]

    if data.get("previous"):
        rows = data["previous"]
        same = sum(1 for row in rows if row["same_bits"])
        largest = max((row["largest"] for row in rows if row["largest"] is not None), default=None)
        lines += ["## 0 与 12 月 4 日的运行对齐", "",
                  f"这些运行与 `{data['previous_root']}` 下的运行设置完全相同（同一种 GPU、同一套软件），只是用的是新代码、开关都关着。"
                  f"{len(rows)} 次里 {same} 次训练结束时的参数逐位相同" + ("" if largest is None else f"；各次评估之间最大相差 {100 * largest:.2f} 个点") + "。", "",
                  "| 当时的运行 | 这次的运行 | 当时结束时 % | 这次结束时 % | 参数逐位相同 |", "| --- | --- | --- | --- | --- |"]
        for row in rows:
            bits = "是" if row["same_bits"] else ("未运行" if row["same_bits"] is None else "否")
            lines.append(f"| `{row['previous']}` | `{row['label']}` | {pct(row['then'], 2)} | {pct(row['now'], 2)} | {bits} |")
        lines.append("")
    lines += ["## 1 结论", ""]
    for task in ("t2", "t1"):
        chosen = [item for item in data["tunings"] if item["task"] == task and item["selected"] is not None]
        if not chosen:
            continue
        chosen.sort(key=lambda item: -item["scores"][item["selected"]])
        parts = [f"{S.CONFIGS[item['config']][2]} {pct(item['scores'][item['selected']])}%（步长 {item['selected']:g}）" for item in chosen]
        lines.append(f"- **{S.TASK_NAMES[task]}，各配置在选定的服务器步长下**（12 个仿真小时，最后三次评估平均，从高到低）：" + "；".join(parts) + "。")
    for question in data["questions"]:
        lines.append(f"- **{question['text']}**")
        lines += [f"  - {pair_line(pair['a'], pair['b'], runs, question['held_out'])}" for pair in question["pairs"]]
    lines += ["", "单种子的差别只说明这一次运行；结论要等三个种子。", ""]

    if data["tunings"]:
        lines += ["## 2 选服务器步长", "", "最后三次评估的平均验证准确率（%），12 个仿真小时。规则：1、3、10 里取最高；最好的是 10 时再看 30；没有完成的运行不参加；相同时取小的。", ""]
        lines += ["| 任务 | 配置 | 1 | 3 | 10 | 30 | 选定 | 说明 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for item in data["tunings"]:
            cells = []
            for step in S.STEPS:
                label = item["labels"].get(step)
                result = runs.get(label) if label else None
                if result is None:
                    cells.append("")
                elif result["status"] != "COMPLETED":
                    cells.append(STATUS_WORDS.get(result["status"], result["status"]))
                else:
                    cells.append(pct(item["scores"][step]))
            chosen = "无" if item["selected"] is None else f"{item['selected']:g}"
            lines.append(f"| {S.TASK_NAMES[item['task']]} | {S.CONFIGS[item['config']][2]} | " + " | ".join(cells) + f" | {chosen} | {item['note']} |")
        lines.append("")

    lines += ["## 3 每次运行", "", "准确率都是验证集或测试集上的（见运行描述），%；“最差的类别”是结束时准确率最低的类。", ""]
    lines += ["| 运行目录 | 是什么 | 状态 | 结束时 | 最后三次平均 | 宏平均 F1 | 最差的类别 | River | 首次到 80 / 90 / 95% 的仿真小时 | 每轮秒数 | 分钟 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for label in data["order"]:
        result = runs[label]
        worst, reach = result.get("worst"), result.get("reach") or {}
        f1 = "" if result.get("macro_f1") is None else f"{result['macro_f1']:.3f}"
        weakest = "" if worst is None else f"{worst[1]} {100 * worst[0]:.0f}"
        river = "" if result.get("held_out") is None else pct(result["held_out"])
        reached = " / ".join(hours(reach.get(target)) for target in TARGETS) if reach else ""
        per_round = "" if result.get("seconds_per_round") is None else f"{result['seconds_per_round']:.2f}"
        minutes = "" if not result.get("wall_min") else f"{result['wall_min']:.1f}"
        state = STATUS_WORDS.get(result["status"], result["status"])
        lines.append(f"| `{label}` | {result['what']} | {state} | {pct(result.get('final'))} | {pct(result.get('last3'))} | {f1} | {weakest} | "
                     f"{river} | {reached} | {per_round} | {minutes} |")
    lines.append("")

    checked = [result for result in runs.values() if result.get("inputs")]
    same = [result for result in checked if all(value is not False for value in result["inputs"].values())]
    differ = [result["label"] for result in checked if any(value is False for value in result["inputs"].values())]
    lines += ["## 4 输入核对", "", f"{len(checked)} 次运行记录了轨迹和划分的哈希：{len(same)} 次与 `experiments/sat/e0/expected.json` 相同（没有参照值的不算不同）"
              + (f"；**不同的**：{', '.join(differ)}" if differ else "") + "。", ""]

    failed = [result for result in runs.values() if result["status"] in ("FAILED", "INTERRUPTED", "DIVERGED")]
    lines += ["## 5 失败与异常", ""]
    if not failed:
        lines += ["无。", ""]
    for result in failed:
        lines += [f"- `{result['label']}`：{STATUS_WORDS.get(result['status'], result['status'])}" + (f"（{result['error']}）" if result.get("error") else "")]
        tail = launch.get("tails", {}).get(result["label"])
        if tail:
            lines += ["", "```text", *tail, "```", ""]
    not_run = [label for label in data["order"] if runs[label]["status"] == "NOT RUN"]
    lines += ["", "## 6 没有运行的", "", ("无。" if not not_run else "、".join(f"`{label}`" for label in not_run)), ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", required=True, choices=sorted(S.SESSIONS))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--tuned-from", type=Path, help="root of the hpc1 session (hpc2 takes its server steps from it)")
    parser.add_argument("--previous-root", type=Path, help="root of the earlier session the runs of Session.previous repeat")
    args = parser.parse_args(argv)
    session = S.hpc2(steps_from(args.tuned_from)) if args.session == "hpc2" else S.SESSIONS[args.session]()
    data = collect(session, args.root, args.previous_root)
    text = render(data)
    (args.root / "report.md").write_text(text + "\n", encoding="utf-8")
    (args.root / "report.json").write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
