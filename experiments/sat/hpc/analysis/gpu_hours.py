"""GPU hours per session: the Slurm jobs are the files <session>/slurm/rho-fft-hpc-<job>[_<task>].out, each assigned
to the session its first line names; their allocated GPUs times elapsed seconds come from a sacct dump made with
    sacct -u <user> -S <start> -X --format=JobID,JobName,State,ElapsedRaw,AllocTRES%80,Start -P > sacct.txt
Jobs in the dump that no session names (cancelled submissions, self-checks) are listed apart.
Usage: python gpu_hours.py <sacct.txt>"""
import re, sys
from results_root import RESULTS

jobs = {}
for line in open(sys.argv[1]):
    parts = line.rstrip("\n").split("|")
    if len(parts) < 6 or parts[0] == "JobID" or not parts[3].isdigit():
        continue
    gpus = re.search(r"gres/gpu=(\d+)", parts[4])
    if gpus:
        jobs[parts[0]] = (int(gpus.group(1)) * int(parts[3]) / 3600, parts[2], parts[5])
named, owner = {}, {}
for out in sorted(RESULTS.glob("*/slurm/rho-fft-hpc-*.out")):   # a job's output can be copied into several sessions:
    job = out.stem[len("rho-fft-hpc-"):]                         # its first line names the session it ran
    job = job.removesuffix("_4294967294")                        # a job outside an array: Slurm writes NO_VAL for %a
    first = out.read_text(errors="replace").split("\n", 1)[0]
    found = re.search(r"session (\S+) ->", first)
    owner.setdefault(job, found.group(1) if found else out.parent.parent.name)
for job, session in owner.items():
    named.setdefault(session, set()).add(job)
total, seen = 0.0, set()
print("| 会话 | 作业 | GPU 小时 |\n| --- | --- | --- |")
for session in sorted(named, key=lambda s: (not s.startswith("hpc"), int(s[3:]) if s[3:].isdigit() else 0, s)):
    ids = sorted(i for i in named[session] if i in jobs)
    hours = sum(jobs[i][0] for i in ids)
    total += hours
    seen.update(ids)
    print(f"| {session} | {', '.join(ids)} | {hours:.1f} |")
rest = sorted(set(jobs) - seen)
hours = sum(jobs[i][0] for i in rest)
total += hours
print(f"| 不属于任何会话的作业 | {', '.join(f'{i}（{jobs[i][1]}）' for i in rest)} | {hours:.1f} |")
print(f"\n合计 {total:.1f} GPU 小时，{len(jobs)} 个作业（数组作业的每个元素算一个）。")
