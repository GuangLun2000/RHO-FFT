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
import dataclasses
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
    used = (config or {}).get("server_lr")
    if used is not None and float(used) != float(run.server_lr):
        run = dataclasses.replace(run, server_lr=float(used))   # the step the run was launched with wins over the plan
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
        result.update(curve=[(row["sim_hours"], row["accuracy"]) for row in evals], auc=mean(accuracy[1:]) if len(accuracy) > 1 else None)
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
        main = getattr(run, "scenario", None) in (None, "s1")   # expected.json pins s1's trace and partitions only
        expected_trace = EXPECTED["trace_sha256"].get(land) if main else None
        expected_partition = EXPECTED["partition_sha256"].get(f"{run.task}-{data}-s{run.seed}") if main else None
        result["inputs"] = {"trace": None if expected_trace is None else config.get("trace_sha256") == expected_trace,
                            "partition": None if expected_partition is None else config.get("partition_sha256") == expected_partition}
    if config:
        git = config.get("git")
        result["environment"] = {"gpu": config.get("gpu"), "torch": config.get("torch_version"), "git": git.get("head") if isinstance(git, dict) else git}
    return result


def select(tuning, results, rule="grid"):
    """``(selected step or None, {step: score}, note)``.

    ``rule="grid"`` (used since 2026-12-05, when every configuration runs the whole grid 1 to 100): the highest score
    over the whole grid. ``rule="brief"``: the stepwise rule of section 10.2, continued upwards: the highest score among
    1, 3 and 10; while the best is the largest step counted so far, the next larger step is counted too. The stepwise
    rule was a way to save runs; with every run made, it can stop at a noisy dip (3 better than 10, 30 best of all)
    and then chooses a step far from the best for that configuration. Both are reported; every configuration gets
    the same rule. A run that did not complete takes no part; a tie goes to the smaller step.

    ``rule="day"`` (an alternative examined in hpc38, 2026-12-05): the highest mean over the whole validation curve
    instead of the last three evaluations, over the whole grid; a satellite serves its model all day long."""
    if rule == "day":
        days = {step: (results[label]["auc"] if results[label]["status"] == "COMPLETED" else None) for step, label in tuning.labels}
        counted = {step: score for step, score in days.items() if score is not None}
        if not counted:
            return None, days, "没有完成的运行"
        return max(sorted(counted), key=lambda step: counted[step]), days, ""
    scores = {step: (results[label]["last3"] if results[label]["status"] == "COMPLETED" else None) for step, label in tuning.labels}
    grid = sorted(scores)
    if rule == "grid":
        counted = {step: score for step, score in scores.items() if score is not None}
        if not counted:
            return None, scores, "没有完成的运行"
        best = max(sorted(counted), key=lambda step: counted[step])
        brief = select(tuning, results, "brief")[0]
        return best, scores, "" if brief == best else f"实现说明的逐级规则会选 {brief:g}" if brief is not None else ""
    counted = {step: score for step, score in scores.items() if step in (1.0, 3.0, 10.0) and score is not None}
    if not counted:
        return None, scores, "1、3、10 都没有完成的运行"
    best, notes = max(sorted(counted), key=lambda step: counted[step]), []   # max keeps the first of equal scores
    while best == max(counted):
        larger = [step for step in grid if step > best]
        if not larger:
            break
        following = larger[0]
        if scores.get(following) is None:
            notes.append(f"最好的是 {best:g}，{following:g} 没有完成的运行")
            break
        counted[following] = scores[following]
        if scores[following] > counted[best]:
            notes.append(f"最好的是 {best:g}，再看 {following:g}：{following:g} 更好")
            best = following
        else:
            notes.append(f"最好的是 {best:g}，再看 {following:g}：{following:g} 不更好")
            break
    return best, scores, "；".join(notes)


def steps_from(root, session=None, rule="grid"):
    """The selected server step of every tuned configuration of a session (hpc1 by default) whose runs are under
    ``root``: ``{(task, config): step}``; a configuration tuned with the head rule is ``config + "+hr"``. ``rule``:
    as in ``select``."""
    session = session or S.hpc1()
    results = {run.label: read_run(root, run) for run in session.runs}
    return {(tuning.task, tuning.config): step for tuning in session.tunings
            for step in [select(tuning, results, rule)[0]] if step is not None}


def steps_of_runs(runs_root, sources):
    """``{key: server step}`` of the runs that ``sources`` (``{key: label}``) names, wherever under ``runs_root`` (one
    directory per session) they ran. A label found in two sessions with different steps is an error; a label found
    nowhere is left out."""
    found = {}
    for key, label in sources.items():
        steps = {json.loads(path.read_text())["server_lr"] for path in Path(runs_root).glob(f"*/runs/{label}/config.json")}
        if len(steps) > 1:
            raise ValueError(f"{label} ran with different server steps: {sorted(steps)}")
        if steps:
            found[key] = steps.pop()
    return found


def steps_of_five(roots, rule="grid"):
    """The steps of every configuration of the main comparison from the roots of hpc2, hpc4, hpc26, hpc28 and hpc32
    (a list of five), selected by ``rule`` (as in ``select``). hpc32 is built with the brief's steps of hpc26 and
    hpc28 (its other runs use them); its grids are read with ``rule``."""
    method, baselines = steps_from(roots[2], S.hpc26()), steps_from(roots[3], S.hpc28())
    built = S.hpc32({**method, **baselines})
    return {**steps_from(roots[0], S.hpc2(), rule), **steps_from(roots[1], S.hpc4(), rule), **steps_from(roots[2], S.hpc26(), rule),
            **steps_from(roots[3], S.hpc28(), rule), **steps_from(roots[4], built, rule)}



def continued_steps(roots, root47, rule="grid"):
    """``(steps, continued)``: the steps of the main comparison from the roots of hpc2, hpc4, hpc26, hpc28 and hpc32
    (as ``steps_of_five``), and for every configuration hpc47 tunes, the step selected over its old grid and hpc47's
    steps together (``root47``: the root of hpc47). ``rule``: as in ``select``."""
    method, baselines = steps_from(roots[2], S.hpc26()), steps_from(roots[3], S.hpc28())
    old = {}
    for root, session in zip(roots, (S.hpc2(), S.hpc4(), S.hpc26(), S.hpc28(), S.hpc32({**method, **baselines}))):
        results = {run.label: read_run(root, run) for run in session.runs}
        for tuning in session.tunings:
            old[tuning.task, tuning.config] = (tuning, results)
    steps = {key: step for key, (tuning, results) in old.items() for step in [select(tuning, results, rule)[0]] if step is not None}
    session = S.hpc47(steps)
    results = {run.label: read_run(root47, run) for run in session.runs}
    continued = {}
    for tuning in session.tunings:
        labels, merged = tuning.labels, dict(results)
        if (tuning.task, tuning.config) in old:
            before, theirs = old[tuning.task, tuning.config]
            labels = tuple(sorted(before.labels + tuning.labels))
            merged.update(theirs)
        step = select(S.Tuning(tuning.task, tuning.config, labels), merged, rule)[0]
        if step is not None:
            continued[tuning.task, tuning.config] = step
    return steps, continued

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


def launch_record(root):
    """The launch record of a session: ``session.json``, or the records of its shards (``session.<i>of<n>.json``)
    merged: the union of their runs, the GPUs of all shards, the earliest start and, once every shard has
    ended, the latest end. A shard whose record is not there yet (its node still starting) counts as not ended: the
    names say how many shards there are."""
    paths = sorted(Path(root).glob("session*.json"))
    expected = max((int(path.name.rsplit("of", 1)[1].split(".")[0]) for path in paths if "of" in path.name), default=1)
    records = [read_json(path) for path in paths]
    records = [record for record in records if record]
    if len(records) <= 1 and expected <= 1:
        return records[0] if records else {}
    merged = {key: records[0].get(key) for key in ("session", "title", "commit", "per_gpu", "device", "environment")}
    merged["gpus"] = sum(record.get("gpus") or 0 for record in records)
    merged["shards"] = len(records)
    for key in ("runs", "running", "tails", "workers"):
        merged[key] = {}
        for index, record in enumerate(records):
            for name, value in (record.get(key) or {}).items():
                merged[key][name if key != "workers" else f"{index}:{name}"] = value
    merged["reused"] = [label for record in records for label in record.get("reused") or []]
    merged["plan"] = [item for record in records for item in record.get("plan") or []]
    starts = [record["started_at"] for record in records if record.get("started_at")]
    merged["started_at"] = min(starts) if starts else None
    ends = [record.get("finished_at") for record in records]
    complete = all(ends) and len(records) >= expected
    merged["finished_at"] = max(ends) if complete else None
    walls = [record.get("wall_s") for record in records if record.get("wall_s")]
    merged["wall_s"] = max(walls) if walls and complete else None
    merged["gpu_hours"] = sum((record.get("wall_s") or 0) / 3600 * (record.get("gpus") or 0) for record in records)
    return merged


def group_key(run):
    return run.group()


def summarise(session, results):
    """Per group of runs that differ only in the seed: mean and spread of the end accuracy, of the mean of the last
    three evaluations, of macro-F1, of the accuracy averaged over the day (an area under the curve), of the
    held-out class, and the hours to 95% of the ideal centralised run's mean end accuracy in the same setting."""
    groups = {}
    for run in session.runs:
        groups.setdefault(group_key(run), []).append(run)
    ideal = {}
    for key, runs in groups.items():
        task, config, zonly, head_rows, pi_b, _, hours_, split = key
        if config == "ideal":
            finals = [results[run.label].get("final") for run in runs if usable(results[run.label])]
            if finals:
                ideal[task, zonly, head_rows, pi_b, hours_, split] = statistics.mean(finals)
    rows = []
    for key, runs in groups.items():
        task, config, zonly, head_rows, pi_b, step, hours_, split = key
        done = [results[run.label] for run in runs if usable(results[run.label])]
        target = ideal.get((task, zonly, head_rows, pi_b, hours_, split))
        target = None if target is None else 0.95 * target
        reached = [next((point[0] for point in result.get("curve", []) if point[1] >= target), None) for result in done] if target else []

        def stats(values):
            values = [value for value in values if value is not None]
            if not values:
                return None
            return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "n": len(values)}
        rows.append({"key": list(key), "task": task, "config": config, "zonly": zonly, "head_rows": head_rows, "pi_b": pi_b, "step": step,
                     "hours": hours_, "split": split, "seeds": len(runs), "done": len(done),
                     "final": stats([result.get("final") for result in done]), "last3": stats([result.get("last3") for result in done]),
                     "macro_f1": stats([result.get("macro_f1") for result in done]), "auc": stats([result.get("auc") for result in done]),
                     "held_out": stats([result.get("held_out") for result in done]),
                     "target": target, "to_target": stats(reached), "not_reached": sum(value is None for value in reached)})
    return rows


def contrast(item, results, metric="final"):
    """Paired differences over seeds (brief v2, section 10.3) of ``metric``, and of the held-out class if asked."""
    diffs, held = [], []
    for seed, a, b in item.pairs:
        ra, rb = results.get(a), results.get(b)
        if usable(ra) and usable(rb) and ra.get(metric) is not None and rb.get(metric) is not None:
            diffs.append((seed, ra[metric] - rb[metric], ra[metric], rb[metric]))
            if item.held_out and ra.get("held_out") is not None and rb.get("held_out") is not None:
                held.append(ra["held_out"] - rb["held_out"])
    values = [diff for _, diff, _, _ in diffs]
    mean_ = statistics.mean(values) if values else None
    sd = statistics.stdev(values) if len(values) > 1 else None
    se = sd / len(values) ** 0.5 if sd is not None else None
    holds = bool(values) and all(value > 0 for value in values) and se is not None and mean_ > 2 * se
    against = bool(values) and all(value < 0 for value in values) and se is not None and -mean_ > 2 * se
    return {"text": item.text, "n": len(values), "planned": len(item.pairs), "mean": mean_, "sd": sd, "se": se, "holds": holds, "reversed": against,
            "a_mean": statistics.mean(a for _, _, a, _ in diffs) if diffs else None, "b_mean": statistics.mean(b for _, _, _, b in diffs) if diffs else None,
            "held_mean": statistics.mean(held) if held else None, "diffs": diffs}


def collect(session, root, previous_root=None):
    root = Path(root)
    launch = launch_record(root)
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
            "groups": summarise(session, results) if any(len(runs) > 1 for runs in _by_group(session).values()) or session.contrasts else [],
            "contrasts": [contrast(item, results) for item in session.contrasts],
            "previous": previous_runs(session, root, previous_root) if previous_root and session.previous else [], "previous_root": str(previous_root) if previous_root else None}


def _by_group(session):
    groups = {}
    for run in session.runs:
        groups.setdefault(group_key(run), []).append(run)
    return groups


# --- rendering -------------------------------------------------------------------------------------------------------

def pct(value, digits=1):
    return "未运行" if value is None else f"{100 * value:.{digits}f}"


def hours(value):
    return "没有" if value is None else f"{value:g}"


def rule_words(rule):
    """One ``+``-part of a group key (``sessions.Run.group``) in plain words: a fault has a colon (``!``: unprotected)."""
    number = rule.lstrip("abcdefghijklmnopqrstuvwxyz")
    prefix = rule[:len(rule) - len(number)]
    if ":" in rule:
        return f"故障 {rule.rstrip('!')}{'（无保护）' if rule.endswith('!') else '（有保护）'}"
    if rule in S.SCENARIO_WORDS:
        return f"星座 {rule}（{S.SCENARIO_WORDS[rule]}）"
    words = {"sa": "面内数据差异 α={}", "pib": "强星受邀概率 {}", "pix": "所有卫星的受邀概率乘以 {}",
             "ramp": "受邀概率随时间线性变化（幅度 {}）", "sp": "提供的模型在 {} 个轨道周期上平均",
             "q": "每个本地步沿 {} 个随机方向做零阶估计", "e": "每次参与 {} 个本地步（原来 5 个）",
             "wu": "服务器步长在头 {} 个仿真小时里线性升到设定值", "chip": "GPU 卫星和推理芯片卫星的算力 ×{}",
             "rf": "星间无线电天线增益每端 {} dBi", "solar": "太阳能输入 ×{}", "gpu": "每个轨道面除强星外 {} 颗 GPU 卫星"}
    if rule == "warm":
        return "提供的平均模型从头几轮的简单平均开始"
    if rule in S.PLANE_MIX_WORDS:
        return S.PLANE_MIX_WORDS[rule]
    return words[prefix].format(number) if prefix in words and number else rule


def config_name(key):
    """A configuration in plain words; ``+hr`` marks the head rule, ``+3gs`` three ground stations."""
    base, *rules = key.split("+")
    return (S.config_text(base, "3gs" in rules) + ("，分类头按类别平均" if "hr" in rules else "")
            + ("，3 个地面站" if "3gs" in rules and "地面站" not in S.CONFIGS[base][2] else "")
            + "".join(f"，{rule_words(rule)}" for rule in rules if rule not in ("hr", "3gs")))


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
        for rule in ("", "+hr"):
            chosen = [item for item in data["tunings"] if item["task"] == task and item["selected"] is not None and item["config"].endswith(rule)
                      and (rule or "+hr" not in item["config"])]
            if not chosen:
                continue
            chosen.sort(key=lambda item: -item["scores"][item["selected"]])
            parts = [f"{config_name(item['config'])} {pct(item['scores'][item['selected']])}%（步长 {item['selected']:g}）" for item in chosen]
            lines.append(f"- **{S.TASK_NAMES[task]}{'，分类头按类别平均' if rule else ''}，各配置在选定的服务器步长下**（12 个仿真小时，最后三次评估平均，从高到低）："
                         + "；".join(parts) + "。")
    held = [item for item in data.get("contrasts", []) if item["n"]]
    if held:
        lines.append(f"- **配对比较（实现说明 §10.3：每个种子的配对差都为正，且平均差大于两倍标准误）**：{len(held)} 组里 "
                     f"{sum(item['holds'] for item in held)} 组成立，{sum(item['reversed'] for item in held)} 组反过来成立，其余无法判断（见第 2.3 节）。")
    for question in data["questions"]:
        lines.append(f"- **{question['text']}**")
        lines += [f"  - {pair_line(pair['a'], pair['b'], runs, question['held_out'])}" for pair in question["pairs"]]
    if not held:
        lines += ["", "单种子的差别只说明这一次运行；结论要等三个种子。"]
    lines.append("")

    if data["tunings"]:
        steps = sorted({step for item in data["tunings"] for step in item["labels"]})
        lines += ["## 2 选服务器步长", "",
                  "最后三次评估的平均验证准确率（%），12 个仿真小时，种子 42。选定的是整个网格里最高的步长（每种配置都跑了整个网格，规则对所有配置相同）；"
                  "实现说明的逐级规则（1、3、10 里取最高，最高的是 10 才看 30）在“说明”一栏里，只在它会选得不一样时写出。没有完成的运行不参加；相同时取小的。", ""]
        lines += ["| 任务 | 配置 | " + " | ".join(f"{step:g}" for step in steps) + " | 选定 | 说明 |", "| --- | --- | " + " | ".join("---" for _ in steps) + " | --- | --- |"]
        for item in data["tunings"]:
            cells = []
            for step in steps:
                label = item["labels"].get(step)
                result = runs.get(label) if label else None
                if result is None:
                    cells.append("")
                elif result["status"] != "COMPLETED":
                    cells.append(STATUS_WORDS.get(result["status"], result["status"]))
                else:
                    cells.append(pct(item["scores"][step]))
            chosen = "无" if item["selected"] is None else f"{item['selected']:g}"
            lines.append(f"| {S.TASK_NAMES[item['task']]} | {config_name(item['config'])} | " + " | ".join(cells) + f" | {chosen} | {item['note']} |")
        lines.append("")

    sensitive = [row for row in data.get("groups", []) if row["seeds"] > 1 and row["hours"] == 12.0]
    if sensitive:
        by_config = {}
        for row in sensitive:
            by_config.setdefault((row["task"], row["config"], row["head_rows"]), {})[row["step"]] = row
        steps = sorted({row["step"] for row in sensitive})
        lines += ["### 2.1 对步长的敏感程度（多个种子）", "", "各步长下最后三次评估的平均（%），种子之间的均值 ± 标准差；“跨度”是各步长均值的最大减最小：越小，越不需要调步长。", "",
                  "| 任务 | 配置 | " + " | ".join(f"{step:g}" for step in steps) + " | 跨度 |", "| --- | --- | " + " | ".join("---" for _ in steps) + " | --- |"]
        for (task, config, rows_), cells in sorted(by_config.items(), key=lambda item: (item[0][0], item[0][1])):
            means = [cells[step]["last3"]["mean"] for step in steps if step in cells and cells[step]["last3"]]
            shown = [f"{pct(cells[step]['last3']['mean'])} ± {100 * cells[step]['last3']['sd']:.1f}" if step in cells and cells[step]["last3"] else "" for step in steps]
            lines.append(f"| {S.TASK_NAMES[task]} | {config_name(config + ('+hr' if rows_ else ''))} | " + " | ".join(shown)
                         + f" | {100 * (max(means) - min(means)):.1f} |" if means else "")
        lines.append("")

    days = [row for row in data.get("groups", []) if row["hours"] == 24.0]
    if days:
        lines += ["### 2.2 多个种子的汇总（一个仿真日）", "",
                  "结束时的准确率、宏平均 F1、全天平均准确率（相当于曲线下面积）：种子之间的均值 ± 标准差（%）。“达标”是首次达到同一设置下理想中心化平均结束精度 95% 的仿真小时（均值；括号里是没达到的种子数）。", "",
                  "| 任务 | 配置 | 数据与设置 | 步长 | 种子 | 结束时 | 宏平均 F1 | 全天平均 | 达标（小时） | River |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for row in sorted(days, key=lambda row: (row["task"], row["zonly"], row["pi_b"] or 1, row["head_rows"], -(row["final"] or {}).get("mean", 0))):
            setting = "、".join(part for part in (("River 只在推理芯片卫星上" if row["zonly"] else ""), ("分类头按类别平均" if row["head_rows"] else ""),
                                                   (f"强星受邀概率 {row['pi_b']:g}" if row["pi_b"] is not None else "")) if part) or "常规"
            fmt = lambda stat: "" if not stat else f"{100 * stat['mean']:.1f} ± {100 * stat['sd']:.1f}"   # noqa: E731
            target = "" if not row["to_target"] and not row["not_reached"] else (
                (f"{row['to_target']['mean']:.1f}" if row["to_target"] else "—") + (f"（{row['not_reached']}）" if row["not_reached"] else ""))
            lines.append(f"| {S.TASK_NAMES[row['task']]} | {config_name(row['config'])} | {setting} | {row['step']:g} | {row['done']}/{row['seeds']} | "
                         f"{fmt(row['final'])} | {fmt(row['macro_f1'])} | {fmt(row['auc'])} | {target} | {fmt(row['held_out'])} |")
        lines.append("")

    if data.get("contrasts"):
        lines += ["### 2.3 配对比较（种子之间）", "", "结束时准确率的配对差（个点）：均值、标准误、每个种子的差；“成立”按实现说明 §10.3。", "",
                  "| 比较 | 种子 | 前者 | 后者 | 平均差 | 标准误 | 判定 | 各种子的差 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for item in data["contrasts"]:
            if not item["n"]:
                lines.append(f"| {item['text']} | 0/{item['planned']} | | | | | 未运行 | |")
                continue
            verdict = "成立" if item["holds"] else ("反过来成立" if item["reversed"] else "无法判断")
            each = "、".join(f"{100 * diff:+.1f}" for _, diff, _, _ in item["diffs"])
            se = "" if item["se"] is None else f"{100 * item['se']:.2f}"
            extra = "" if item["held_mean"] is None else f"；River 平均差 {100 * item['held_mean']:+.1f}"
            lines.append(f"| {item['text']} | {item['n']}/{item['planned']} | {pct(item['a_mean'])} | {pct(item['b_mean'])} | {100 * item['mean']:+.2f} | {se} | {verdict} | {each}{extra} |")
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
    parser.add_argument("--tuned-from", type=Path, help="root of the hpc2 session (hpc3 takes its server steps from it)")
    parser.add_argument("--previous-root", type=Path, help="root of the earlier session the runs of Session.previous repeat")
    args = parser.parse_args(argv)
    if args.session == "hpc3":
        session = S.hpc3(steps_from(args.tuned_from, S.hpc2()))
    elif args.session == "hpc6":
        session = S.hpc6(steps_from(args.tuned_from, S.hpc2()))
    elif args.session == "hpc8":
        session = S.hpc8(steps_from(args.tuned_from, S.hpc4()))
    elif args.session == "hpc9":
        session = S.hpc9(steps_from(args.tuned_from, S.hpc4()))
    elif args.session == "hpc10":
        first, second = str(args.tuned_from).split("+")
        session = S.hpc10({**steps_from(first, S.hpc2()), **steps_from(second, S.hpc4())})
    elif args.session == "e3r":
        session = S.e3r(steps_from(args.tuned_from, S.hpc4())["t3", "revised+hr"])
    elif args.session == "hpc25":
        session = S.hpc25(steps_from(args.tuned_from, S.hpc24()))
    elif args.session == "hpc27":
        session = S.hpc27(steps_from(args.tuned_from, S.hpc26()))
    elif args.session == "hpc29":
        session = S.hpc29(steps_from(args.tuned_from, S.hpc28()))
    elif args.session == "hpc30":
        first, second, third = str(args.tuned_from).split("+")
        session = S.hpc30({**steps_from(first, S.hpc2()), **steps_from(second, S.hpc4()), **steps_from(third, S.hpc26())})
    elif args.session == "hpc31":
        first, second = str(args.tuned_from).split("+")
        session = S.hpc31({**steps_from(first, S.hpc26()), **steps_from(second, S.hpc28())})
    elif args.session == "hpc32":
        first, second = str(args.tuned_from).split("+")
        session = S.hpc32({**steps_from(first, S.hpc26()), **steps_from(second, S.hpc28())})
    elif args.session == "hpc33":
        first, second, third = str(args.tuned_from).split("+")
        session = S.hpc33({**steps_from(first, S.hpc2()), **steps_from(second, S.hpc4()), **steps_from(third, S.hpc26())})
    elif args.session == "hpc34":
        first, second, third, fourth = str(args.tuned_from).split("+")
        method, baselines = steps_from(second, S.hpc26()), steps_from(third, S.hpc28())
        session = S.hpc34({**steps_from(first, S.hpc2()), **method, **baselines, **steps_from(fourth, S.hpc32({**method, **baselines}))})
    elif args.session == "hpc35":
        session = S.hpc35(steps_from(args.tuned_from, S.hpc26()))
    elif args.session == "hpc36":
        first, second, third = str(args.tuned_from).split("+")
        session = S.hpc36({**steps_from(first, S.hpc4()), **steps_from(second, S.hpc26()), **steps_from(third, S.hpc28())})
    elif args.session == "hpc37":
        first, second, third, fourth, fifth = str(args.tuned_from).split("+")
        method, baselines = steps_from(third, S.hpc26()), steps_from(fourth, S.hpc28())
        session = S.hpc37({**steps_from(first, S.hpc2()), **steps_from(second, S.hpc4()), **method, **baselines,
                           **steps_from(fifth, S.hpc32({**method, **baselines}))})
    elif args.session == "hpc38":
        roots = str(args.tuned_from).split("+")
        session = S.hpc38(steps_of_five(roots), steps_of_five(roots, "day"))
    elif args.session == "hpc39":
        first, second = str(args.tuned_from).split("+")
        session = S.hpc39({**steps_from(first, S.hpc2()), **steps_from(second, S.hpc28())})
    elif args.session == "hpc40":
        session = S.hpc40(steps_from(args.tuned_from, S.hpc26()))
    elif args.session == "hpc41":
        first, second, third, fourth = str(args.tuned_from).split("+")
        method, baselines = steps_from(second, S.hpc26()), steps_from(third, S.hpc28())
        session = S.hpc41({**steps_from(first, S.hpc2()), **method, **baselines, **steps_from(fourth, S.hpc32({**method, **baselines}))})
    elif args.session == "hpc42":
        session = S.hpc42(steps_from(args.tuned_from, S.hpc26()))
    elif args.session == "hpc43":
        first, second = str(args.tuned_from).split("+")
        method = steps_from(first, S.hpc26())
        session = S.hpc43({**method, **steps_from(second, S.hpc42(method))})
    elif args.session == "hpc44":
        session = S.hpc44(steps_of_five(str(args.tuned_from).split("+")))
    elif args.session == "hpc45":
        session = S.hpc45(steps_from(args.tuned_from, S.hpc26()))
    elif args.session == "hpc46":
        roots = str(args.tuned_from).split("+")
        session = S.hpc46(steps_of_five(roots), steps_of_five(roots, "day"))
    elif args.session == "hpc47":
        session = S.hpc47(steps_of_five(str(args.tuned_from).split("+")))
    elif args.session == "hpc48":
        roots = str(args.tuned_from).split("+")
        session = S.hpc48(*continued_steps(roots[:5], roots[5]))
    elif args.session == "hpc23":
        first, second = str(args.tuned_from).split("+")
        session = S.hpc23({**steps_from(first, S.hpc4()), **steps_from(second, S.hpc13())})
    elif args.session == "hpc21":
        session = S.hpc21(steps_from(args.tuned_from, S.hpc4()))
    elif args.session == "hpc20":
        session = S.hpc20(steps_from(args.tuned_from, S.hpc19()))
    elif args.session == "hpc18":
        session = S.hpc18(steps_from(args.tuned_from, S.hpc4()))
    elif args.session == "hpc17":
        session = S.hpc17(steps_from(args.tuned_from, S.hpc4()))
    elif args.session == "hpc16":
        session = S.hpc16(steps_from(args.tuned_from, S.hpc15()))
    elif args.session == "hpc14":
        session = S.hpc14(steps_from(args.tuned_from, S.hpc13()))
    elif args.session == "hpc11":
        session = S.hpc11(steps_from(args.tuned_from, S.hpc4()))
    elif args.session == "hpc12":
        first, second = str(args.tuned_from).split("+")
        session = S.hpc12(steps_from(second, S.hpc11(steps_from(first, S.hpc4()))))
    elif args.session == "e3":
        session = S.e3(steps_from(args.tuned_from, S.hpc2())["t2", "revised"])
    elif args.session == "hpc5":
        first, second = str(args.tuned_from).split("+")
        session = S.hpc5({**steps_from(first, S.hpc2()), **steps_from(second, S.hpc4())})
    else:
        session = S.SESSIONS[args.session]()
    data = collect(session, args.root, args.previous_root)
    text = render(data)
    (args.root / "report.md").write_text(text + "\n", encoding="utf-8")
    (args.root / "report.json").write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
