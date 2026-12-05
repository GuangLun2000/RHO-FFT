from results_root import RESULTS
import json, glob, statistics, sys
from pathlib import Path
R = Path(str(RESULTS))
STEPS = (1, 3, 10, 30, 100)
def last3(run):
    rows = [json.loads(l) for l in (run / "eval.jsonl").read_text().splitlines() if l.strip()]
    acc = [r["accuracy"] for r in rows if not r.get("final")]
    return 100 * statistics.mean(acc[-3:]) if len(acc) >= 3 else None
def grid(prefix, sessions, seeds=(42, 43, 44)):
    out = {}
    for step in STEPS:
        for seed in seeds:
            suffix = "" if seed == 42 else f"-s{seed}"
            for sess in sessions:
                run = R / sess / "runs" / f"{prefix}-lr{step}{suffix}"
                if (run / "eval.jsonl").exists() and (run / "summary.json").exists():
                    v = last3(run)
                    if v is not None:
                        out[(step, seed)] = v
                        break
    return out
def show(name, g):
    cells = []
    for step in STEPS:
        vals = [g[(step, s)] for s in (42, 43, 44) if (step, s) in g]
        cells.append(f"{statistics.mean(vals):5.1f}({len(vals)})" if vals else "   -    ")
    print(f"  {name:28s} " + "  ".join(cells))
if __name__ == "__main__":
    pairs = [
        ("t3 line", "tune-t3-revised", ["hpc4", "hpc7"]), ("t3 back", "tune-t3-revised_back", ["hpc22"]),
        ("t3 hr line", "tune-t3-revised-hr", ["hpc4"]), ("t3 hr back", "tune-t3-revised_back-hr", ["hpc22"]),
        ("t2 line", "tune-t2-revised", ["hpc2"]), ("t2 back", "tune-t2-revised_back", ["hpc22"]),
        ("t2 hr line", "tune-t2-revised-hr", ["hpc2"]), ("t2 hr back", "tune-t2-revised_back-hr", ["hpc22"]),
        ("t1 line", "tune-t1-revised", ["hpc2", "hpc7"]), ("t1 back", "tune-t1-revised_back", ["hpc22"]),
        ("t3 pib0.1 line", "tune-t3-revised-pib0.1", ["hpc13"]), ("t3 pib0.1 back", "tune-t3-revised_back-pib0.1", ["hpc22"]),
        ("t3 pib0.05 line", "tune-t3-revised-pib0.05", ["hpc13"]), ("t3 pib0.05 back", "tune-t3-revised_back-pib0.05", ["hpc22"]),
        ("t2 pib0.1 line", "tune-t2-revised-pib0.1", ["hpc19"]), ("t2 pib0.1 back", "tune-t2-revised_back-pib0.1", ["hpc22"]),
        ("t2 pib0.05 line", "tune-t2-revised-pib0.05", ["hpc19"]), ("t2 pib0.05 back", "tune-t2-revised_back-pib0.05", ["hpc22"]),
    ]
    print(" " * 31 + "  ".join(f"{s:^8}" for s in STEPS))
    for name, prefix, sessions in pairs:
        show(name, grid(prefix, sessions))
