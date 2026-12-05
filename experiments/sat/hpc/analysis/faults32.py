"""Faults under both first-order rules: the drop from the run without a fault, with and without the protection
measures (paired over seeds 42-44; senders: e3 and e3r; HO-FL's rule: hpc32, its runs without a fault from hpc27)."""
import glob, statistics, sys
from pathlib import Path
import acc
R = acc.ROOT
FAULTS = ("root:1", "root:3", "laser:0.1", "laser:0.3", "flood:0.1", "flood:0.3", "bitflip:0.01", "bitflip:0.1")


def value(session, label):
    run = R / session / "runs" / label
    return acc.final(run) if (run / "summary.json").exists() else None


def series(session, fmt):
    out = {}
    for seed in (42, 43, 44):
        v = value(session, fmt.format(s=seed))
        if v is not None:
            out[seed] = v
    return out


rows = []
for task, rows_tag, sess_senders, base_all_session in (("t3", "-hr", "e3r", "hpc27"), ("t2", "", "e3", "hpc27")):
    print(f"== {task}{rows_tag}")
    base = {"senders": series(sess_senders, f"{task}-revised{rows_tag}-s{{s}}"), "all": series(base_all_session, f"{task}-revised_all{rows_tag}-s{{s}}")}
    print(f"   no fault: senders {statistics.mean(base['senders'].values()):.1f}  all {statistics.mean(base['all'].values()):.1f}" if base["senders"] and base["all"] else "   no fault: missing")
    for fault in FAULTS:
        tag = fault.replace(":", "")
        line = [f"   {fault:13s}"]
        cell = {}
        for rule, session, config in (("senders", sess_senders, "revised"), ("all", "hpc32", "revised_all")):
            for protect in (True, False):
                v = series(session, f"{task}-{config}{rows_tag}-s{{s}}-{tag}" + ("" if protect else "-bare"))
                if len(v) >= 2 and base[rule]:
                    seeds, diffs, m, se, verdict = acc.contrast(v, base[rule])
                    cell[rule, protect] = (statistics.mean(v.values()), m, se, verdict, len(seeds))
                    line.append(f"{rule[:3]}{'+' if protect else '-'}p {statistics.mean(v.values()):5.1f} ({m:+5.1f}{'*' if verdict != '无法判断' else ' '})")
                else:
                    line.append(f"{rule[:3]}{'+' if protect else '-'}p   未运行      ")
        print("  ".join(line))
        rows.append((task, fault, cell))
