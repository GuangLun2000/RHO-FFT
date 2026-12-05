#!/usr/bin/env python
"""Follow an HPC session from this machine: copy its files here and show how far it is.

    python experiments/sat/hpc/monitor.py --remote <session root on the server> --local <folder here> [--job <Slurm id>]
                                          [--every 60] [--once] [--quiet]

Every ``--every`` seconds it copies the session root from the server into ``--local`` (rsync over the SSH master
connection that is already open; it never opens a new login, so it cannot trigger a password prompt), together with
the job's Slurm log, and prints one screen: the job's state, how many runs are done, running and waiting, how much
of the planned work is done and the time left, what every GPU is running and at which round, the runs that ended
last with their accuracy, and any failure. A line per check is appended to ``<local>/monitor.log``.

``--quiet`` only copies and logs (to collect the files in the background); ``--once`` checks once and exits. Two
copies of the monitor can run at once: the copying is locked, the one that finds it busy only shows.

Standard library only; it reads what ``launch.py`` writes (``session.json``, ``runs/<label>/status.json``,
``summary.json``).
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SSH = ["ssh", "-o", "ControlMaster=no", "-o", "BatchMode=yes", "-o", "ProxyCommand=false"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import report as R   # merges the records of a session run in shards
except Exception:  # noqa: BLE001 - the monitor still works on an unsharded session without it
    R = None
WORDS = {"COMPLETED": "完成", "DIVERGED": "发散", "FAILED": "失败", "RUNNING": "运行中", "PENDING": "排队中", "CONFIGURING": "开机中",
         "CANCELLED": "已取消", "TIMEOUT": "超时", "NODE_FAIL": "节点故障", "OUT_OF_MEMORY": "内存不足"}


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def clock(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def bar(fraction, width=30):
    filled = int(round(max(0.0, min(1.0, fraction)) * width))
    return "█" * filled + "░" * (width - filled)


def parse_time(text):
    return datetime.fromisoformat(text).timestamp() if text else None


def sync(host, remote, local, job_log):
    """Copy the session root (and the Slurm log) here; False when another monitor is copying right now."""
    local.mkdir(parents=True, exist_ok=True)
    with open(local / ".sync.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        shell = " ".join(SSH)
        try:
            subprocess.run(["rsync", "-a", "--exclude", "_tiny/", "--exclude", "*.tmp", "-e", shell, f"{host}:{remote.rstrip('/')}/", str(local) + "/"],
                           capture_output=True, text=True, timeout=600)
            if job_log:
                (local / "slurm").mkdir(exist_ok=True)
                subprocess.run(["rsync", "-a", "-e", shell, f"{host}:{job_log}", str(local / "slurm") + "/"], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return False   # the server did not answer in time: the next round copies again
    return True


def job_state(host, job):
    """The state of a job, or of all tasks of a job array (one per shard): RUNNING while any task runs."""
    if not job:
        return None
    def ask(command):
        try:
            return subprocess.run([*SSH, host, command], capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:   # a busy controller or accounting database: try again next round
            return None

    done = ask(f"squeue -h -j {job} -o '%T|%M|%l|%N' 2>/dev/null")
    if done is None:
        return {"state": "NO ANSWER"}
    if done.returncode == 255:
        return {"state": "NO CONNECTION"}
    rows = [(line.split("|") + ["", "", "", ""])[:4] for line in done.stdout.strip().splitlines() if line.strip()]
    if rows:
        states = [row[0] for row in rows]
        state = "RUNNING" if "RUNNING" in states else states[0]
        nodes = ",".join(sorted({row[3] for row in rows if row[3]}))
        return {"state": state, "elapsed": max(row[1] for row in rows), "limit": rows[0][2], "node": nodes,
                "tasks": f"{states.count('RUNNING')}/{len(states)}" if len(states) > 1 else None}
    done = ask(f"sacct -X -n -P -j {job} -o State,Elapsed,NodeList 2>/dev/null")   # only once the job has left the queue
    if done is None:
        return {"state": "NO ANSWER"}
    past = [(line.split("|") + ["", "", ""])[:3] for line in done.stdout.strip().splitlines() if line.strip()]
    if past:
        states = [row[0].split()[0] for row in past]
        state = "COMPLETED" if all(item == "COMPLETED" for item in states) else next(item for item in states if item != "COMPLETED")
        return {"state": state, "elapsed": max(row[1] for row in past), "node": ",".join(sorted({row[2] for row in past if row[2]}))}
    return {"state": "UNKNOWN"}


def progress(local):
    """What the copied files say: the plan, every run's state and round, the work done (all shards together)."""
    record = R.launch_record(local) if R else (read_json(local / "session.json") or {})
    plan = record.get("plan") or []
    rows, work_total, work_done = [], 0.0, 0.0
    for item in plan:
        label = item["label"]
        summary, status = read_json(local / "runs" / label / "summary.json"), read_json(local / "runs" / label / "status.json")
        finished = (record.get("runs") or {}).get(label)
        state = (summary or {}).get("status") or (finished or {}).get("status") or (
            "RUNNING" if label in (record.get("running") or {}) else ("REUSED" if label in (record.get("reused") or []) else "WAITING"))
        rounds = item["rounds"]
        done_rounds = rounds if state in ("COMPLETED", "DIVERGED", "REUSED") else (status or {}).get("last_completed_round", 0)
        fraction = 1.0 if state in ("COMPLETED", "DIVERGED", "FAILED", "REUSED") else done_rounds / max(1, rounds)
        work_total += item["expected_minutes"]
        work_done += item["expected_minutes"] * fraction
        accuracy = ((summary or {}).get("last_evaluation") or {}).get("accuracy")
        rows.append({"label": label, "task": item["task"], "state": state, "round": done_rounds, "rounds": rounds,
                     "accuracy": accuracy, "finished_at": (finished or {}).get("finished_at"), "wall_s": (finished or {}).get("wall_s"),
                     "gpu": ((record.get("running") or {}).get(label) or {}).get("gpu"),
                     "node": ((record.get("running") or {}).get(label) or {}).get("node", 0)})
    return record, rows, (work_done / work_total if work_total else 0.0)


def screen(args, record, rows, fraction, job):
    now = time.time()
    lines = [f"RHO-FFT 会话 {record.get('session', '?')}：{record.get('title', '')}    {datetime.now().strftime('%H:%M:%S')}"]
    if job:
        state = job.get("state", "?")
        lines.append(f"作业 {args.job}：{WORDS.get(state, state)}" + (f" · 节点 {job['node']}" if job.get("node") else "")
                     + (f" · 已用 {job['elapsed']}" if job.get("elapsed") else "") + (f" / 上限 {job['limit']}" if job.get("limit") else ""))
    if not record:
        lines.append("还没有 session.json：作业还没开始，或刚开始、还在启动。")
        return "\n".join(lines)
    count = lambda *states: sum(row["state"] in states for row in rows)   # noqa: E731
    total = len(rows)
    lines.append(f"运行：{count('COMPLETED', 'DIVERGED', 'REUSED')}/{total} 完成 · {count('RUNNING')} 在跑 · {count('WAITING')} 等待 · "
                 f"{count('FAILED')} 失败" + (f"（其中 {count('DIVERGED')} 次发散）" if count("DIVERGED") else ""))
    started = parse_time(record.get("started_at"))
    eta = ""
    if started and 0.03 < fraction < 1.0:
        elapsed = (parse_time(record.get("finished_at")) or now) - started
        eta = f" · 预计还要约 {clock(elapsed * (1 - fraction) / fraction)}"
    lines.append(f"工作量 {bar(fraction)} {100 * fraction:5.1f}%" + (f" · 会话已运行 {clock(now - started)}" if started and not record.get("finished_at") else "") + eta)
    workers = record.get("workers") or {}
    if record.get("slots") and len(workers) < record["slots"] and not record.get("finished_at"):
        lines.append(f"启动中：{len(workers)}/{record['slots']} 个进程已导入 torch，可以接任务")
    if record.get("finished_at"):
        lines.append(f"会话已结束：{record['finished_at']}" + (f"（被 {record['stopped']} 中止）" if record.get("stopped") else ""))
    by_gpu = {}
    for row in rows:
        if row["state"] == "RUNNING" and row["gpu"] is not None:
            by_gpu.setdefault((row.get("node") or 0, row["gpu"]), []).append(row)
    if by_gpu:
        nodes = len({node for node, _ in by_gpu})
        lines.append("")
        lines.append("每张卡正在跑的（运行 · 已完成轮数/总轮数）：")
        for node, gpu in sorted(by_gpu):
            parts = [f"{row['label']} {row['round']}/{row['rounds']}" for row in sorted(by_gpu[node, gpu], key=lambda row: row["label"])]
            lines.append(f"  {'节点 ' + str(node) + ' ' if nodes > 1 else ''}GPU {gpu}: " + " | ".join(parts))
    ended = sorted((row for row in rows if row["finished_at"] and row["state"] in ("COMPLETED", "DIVERGED")), key=lambda row: row["finished_at"])[-args.last:]
    if ended:
        lines.append("")
        lines.append("最近结束的：")
        for row in reversed(ended):
            accuracy = "" if row["accuracy"] is None else f"验证准确率 {100 * row['accuracy']:.2f}%"
            lines.append(f"  {row['label']:34s} {WORDS.get(row['state'], row['state'])}  {accuracy}  用时 {clock(row['wall_s'] or 0)}")
    failed = [row for row in rows if row["state"] == "FAILED"]
    if failed:
        lines.append("")
        lines.append("失败的（日志在 logs/<运行>.log）：" + "、".join(row["label"] for row in failed))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--remote", required=True, help="session root on the server")
    parser.add_argument("--local", required=True, type=Path, help="folder here that receives the files")
    parser.add_argument("--job", help="Slurm job id (its state and its log)")
    parser.add_argument("--job-log", help="path of the job's log on the server (default: <remote>/../../logs/rho-fft-hpc-<job>.out)")
    parser.add_argument("--host", default="csd3")
    parser.add_argument("--every", type=float, default=60.0)
    parser.add_argument("--last", type=int, default=6, help="how many recently ended runs to show")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="copy and log only, show nothing")
    parser.add_argument("--no-sync", action="store_true", help="only show what is already in --local")
    args = parser.parse_args(argv)
    job_log = args.job_log or (f"{os.path.dirname(os.path.dirname(args.remote.rstrip('/')))}/logs/rho-fft-hpc-{args.job}*.out" if args.job else None)
    check = subprocess.run(["ssh", "-O", "check", args.host], capture_output=True, text=True)
    if check.returncode != 0 and not args.no_sync:
        print(f"没有到 {args.host} 的主连接：请先在终端里运行 ssh {args.host} 登录，再运行本脚本。", file=sys.stderr)
        return 2
    while True:
        copied = None if args.no_sync else sync(args.host, args.remote, args.local, job_log)
        job = None if args.no_sync else job_state(args.host, args.job)
        record, rows, fraction = progress(args.local)
        done = sum(row["state"] in ("COMPLETED", "DIVERGED", "REUSED") for row in rows)
        line = (f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} job={job.get('state') if job else '-'} done={done}/{len(rows)} "
                f"running={sum(row['state'] == 'RUNNING' for row in rows)} failed={sum(row['state'] == 'FAILED' for row in rows)} "
                f"work={100 * fraction:.1f}% copied={copied}")
        args.local.mkdir(parents=True, exist_ok=True)
        with open(args.local / "monitor.log", "a", encoding="utf-8") as log:
            log.write(line + "\n")
        if not args.quiet:
            if not args.once:
                print("\033[2J\033[H", end="")
            print(screen(args, record, rows, fraction, job), flush=True)
        ended = record.get("finished_at") or (job and job.get("state") in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"))
        if args.once or ended:
            if ended and not args.once and not args.no_sync:
                time.sleep(min(30.0, args.every))   # the report is written right after the session ends
                sync(args.host, args.remote, args.local, job_log)
            return 0
        time.sleep(args.every)


if __name__ == "__main__":
    sys.exit(main())
