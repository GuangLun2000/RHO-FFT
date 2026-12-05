"""hpc33: invitations times 0.5 and 2 against the usual ones (the method with HO-FL's rule), and the backbone-only
method with every strong satellite every round. Paired over seeds; per evaluation hour; realized participations and
energy per satellite and day."""
import json, statistics, sys
from pathlib import Path
import acc, rules

TASKS = (("RESISC45, head rows", "t3", "-hr"), ("EuroSAT", "t2", ""), ("HumAID", "t1", ""))


def load(label):
    hits = rules.locate(label)
    if not hits:
        return None
    run = hits[0]
    rows = [json.loads(l) for l in (run / "eval.jsonl").read_text().splitlines() if l.strip()]
    curve = [100 * r["accuracy"] for r in rows if not r.get("final")]
    s = json.loads((run / "summary.json").read_text())
    energy = sum(s["energy_wh_per_satellite_day"]["compute"].values()) + sum(s["energy_wh_per_satellite_day"]["transmit"].values())
    return {"curve": curve, "final": acc.final(run), "part": sum(s["participations"].values()), "parts": s["participations"],
            "energy": s["energy_wh_per_satellite_day"], "where": run.parent.parent.name}


def seeds_of(fmt):
    return {seed: v for seed in range(42, 47) if (v := load(fmt.format(s=seed)))}


def window(curves_a, curves_b, lo, hi):
    seeds = sorted(set(curves_a) & set(curves_b))
    diffs = [statistics.mean(curves_a[s]["curve"][lo:hi]) - statistics.mean(curves_b[s]["curve"][lo:hi]) for s in seeds]
    if len(diffs) < 2:
        return None
    m, se = statistics.mean(diffs), statistics.stdev(diffs) / len(diffs) ** 0.5
    verdict = "成立" if all(d > 0 for d in diffs) and m > 2 * se else ("反过来成立" if all(d < 0 for d in diffs) and -m > 2 * se else "无法判断")
    return m, se, verdict, len(diffs)


out = {}
for title, task, rows in TASKS:
    print(f"== {title}")
    runs = {"x0.5": seeds_of(f"{task}-revised_all{rows}-s{{s}}-pix0.5"), "x1": seeds_of(f"{task}-revised_all{rows}-s{{s}}"),
            "x2": seeds_of(f"{task}-revised_all{rows}-s{{s}}-pix2"), "bb x1": seeds_of(f"{task}-backbone{rows}-s{{s}}"),
            "bb x2": seeds_of(f"{task}-backbone{rows}-s{{s}}-pix2")}
    for name, values in runs.items():
        if not values:
            continue
        parts = statistics.mean(v["part"] for v in values.values()) / 144
        print(f"   {name:6s} n={len(values)} final {statistics.mean(v['final'] for v in values.values()):5.1f}  "
              f"day avg {statistics.mean(statistics.mean(v['curve']) for v in values.values()):5.1f}  participants/round {parts:5.1f}  "
              f"{sorted({v['where'] for v in values.values()})}")
    for a, b in (("x2", "x1"), ("x1", "x0.5"), ("bb x2", "bb x1"), ("x1", "bb x2")):
        if not runs[a] or not runs[b]:
            continue
        cells = []
        for lo, hi, text in ((1, 5, "h1-4"), (5, 13, "h5-12"), (13, 21, "h13-20"), (21, 25, "h21-24")):
            w = window(runs[a], runs[b], lo, hi)
            if w:
                cells.append(f"{text} {w[0]:+5.1f}{'*' if w[2] != '无法判断' else ' '}")
        seeds, diffs, m, se, verdict = acc.contrast({s: v["final"] for s, v in runs[a].items()}, {s: v["final"] for s, v in runs[b].items()})
        if m is not None:
            print(f"      {a:6s} - {b:6s}: final {m:+5.1f} ± {se:3.1f} {verdict:5s} | " + "  ".join(cells))
    out[task] = runs
