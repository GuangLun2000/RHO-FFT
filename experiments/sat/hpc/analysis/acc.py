"""Final test accuracy per run directory, and paired contrasts over seeds (brief 10.3)."""
from results_root import RESULTS
import json, glob, re, statistics, sys
from pathlib import Path
ROOT = Path(str(RESULTS))

def final(run):
    s = json.loads((run / "summary.json").read_text())
    e = s.get("last_evaluation") or s.get("final_evaluation")   # the report and the main table use the last curve evaluation
    if e is None:
        return None
    return 100 * e["accuracy"] if e["accuracy"] <= 1 else e["accuracy"]

def find(pattern):
    """{seed: accuracy} for run directories matching pattern (glob relative to ROOT; '{s}' marks the seed)."""
    out = {}
    for seed in range(42, 47):
        hits = sorted(glob.glob(str(ROOT / pattern.format(s=seed))))
        hits = [Path(h) for h in hits if (Path(h) / "summary.json").exists()]
        if hits:
            value = final(hits[0])
            if value is not None:
                out[seed] = value
    return out

def contrast(a, b):
    seeds = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in seeds]
    if len(d) < 2:
        return seeds, d, None, None, False
    m = statistics.mean(d); se = statistics.stdev(d) / len(d) ** 0.5
    holds = all(x > 0 for x in d) and m > 2 * se
    rev = all(x < 0 for x in d) and -m > 2 * se
    return seeds, d, m, se, "成立" if holds else ("反过来成立" if rev else "无法判断")

def mean_sd(a):
    v = list(a.values())
    return (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0, len(v))

if __name__ == "__main__":
    for line in sys.argv[1:]:
        print(line, find(line))
