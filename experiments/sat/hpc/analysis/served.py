"""hpc30: the served model (every replica averaged over one orbital period) against the replica itself, per run and
per method, and the method comparisons under both. Usage: python served.py"""
from results_root import RESULTS
import json, statistics, sys
from pathlib import Path

R = Path(str(RESULTS) + "/hpc30/runs")
SETTINGS = [("EuroSAT", "t2-{c}-s{s}"), ("EuroSAT, spread 0.1", "t2-{c}-s{s}-sa0.1"), ("EuroSAT, spread 0.5", "t2-{c}-s{s}-sa0.5"),
            ("HumAID", "t1-{c}-s{s}"), ("HumAID, spread 0.1", "t1-{c}-s{s}-sa0.1"),
            ("RESISC45 hr", "t3-{c}-hr-s{s}"), ("RESISC45 hr, spread 0.1", "t3-{c}-hr-s{s}-sa0.1")]
CONFIGS = ("ideal_avg", "backbone_avg", "per_node_avg", "revised_avg", "all_avg")


def curves(run):
    rows = [json.loads(line) for line in (run / "eval.jsonl").read_text().splitlines() if line.strip()]
    rows = [r for r in rows if not r.get("final")]
    return [100 * r["accuracy"] for r in rows], [100 * r["averaged_accuracy"] for r in rows]


def stats(values):
    return {"final": values[-1], "last3": statistics.mean(values[-3:]), "auc": statistics.mean(values), "swing": max(values[-6:]) - min(values[-6:])}


def contrast(a, b):
    seeds = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in seeds]
    if len(d) < 2:
        return None
    m = statistics.mean(d)
    se = statistics.stdev(d) / len(d) ** 0.5
    verdict = "成立" if all(x > 0 for x in d) and m > 2 * se else ("反过来成立" if all(x < 0 for x in d) and -m > 2 * se else "无法判断")
    return f"{m:+5.1f} ± {se:3.1f} {verdict:5s} {[round(x, 1) for x in d]}"


table = {}
for title, fmt in SETTINGS:
    print(f"== {title}")
    for config in CONFIGS:
        raw, avg = {}, {}
        for seed in (42, 43, 44):
            run = R / fmt.format(c=config, s=seed)
            if not (run / "summary.json").exists():
                continue
            a, b = curves(run)
            raw[seed], avg[seed] = stats(a), stats(b)
        if not raw:
            continue
        table[title, config] = (raw, avg)
        line = f"   {config:13s} n={len(raw)}"
        for key in ("final", "last3", "auc", "swing"):
            r = statistics.mean(v[key] for v in raw.values())
            v = statistics.mean(v[key] for v in avg.values())
            line += f" | {key} {r:5.1f} -> {v:5.1f}"
        print(line)
        diff = contrast({s: avg[s]["final"] for s in avg}, {s: raw[s]["final"] for s in raw})
        if diff:
            print(f"      served minus replica, final: {diff}")
    for us in ("all_avg", "revised_avg"):
        if (title, us) not in table:
            continue
        for other in ("backbone_avg", "per_node_avg", "ideal_avg"):
            if (title, other) not in table:
                continue
            for which, index in (("replica", 0), ("served", 1)):
                a = {s: v["final"] for s, v in table[title, us][index].items()}
                b = {s: v["final"] for s, v in table[title, other][index].items()}
                c = contrast(a, b)
                if c:
                    print(f"      {us} - {other:13s} ({which:7s}): {c}")
