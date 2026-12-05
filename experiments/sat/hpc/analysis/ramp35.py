"""hpc35: (a) invitations moved to the start (front0.5) or the end (back0.5) of the day at the same expected total,
paired with the usual invitations (all_avg: hpc30 seeds 42-44, hpc35 seeds 45-46); replica and served, final and day
average, windows; realized participations and energy. (b) the served average over 0.5, 1 and 2 orbital periods."""
import json, statistics, glob
from pathlib import Path
import acc

R = acc.ROOT
TASKS = (("RESISC45, head rows", "t3", "-hr"), ("EuroSAT", "t2", ""), ("HumAID", "t1", ""))


def find(label):
    hits = sorted(Path(p) for p in glob.glob(str(R / "*" / "runs" / label)) if (Path(p) / "summary.json").exists())
    return hits[0] if hits else None


def load(label):
    run = find(label)
    if run is None:
        return None
    rows = [json.loads(l) for l in (run / "eval.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if not r.get("final")]
    s = json.loads((run / "summary.json").read_text())
    e = s["energy_wh_per_satellite_day"]
    return {"raw": [100 * r["accuracy"] for r in rows], "avg": [100 * r["averaged_accuracy"] for r in rows],
            "loss": [r["loss"] for r in rows], "part": sum(s["participations"].values()),
            "energy": {k: e["compute"][k] + e["transmit"].get(k, 0) for k in e["compute"]}, "where": run.parent.parent.name}


def paired(a, b, f):
    seeds = sorted(set(a) & set(b))
    d = {s: f(a[s]) - f(b[s]) for s in seeds}
    if len(d) < 2:
        return None
    seeds_, diffs, m, se, verdict = acc.contrast({s: f(a[s]) for s in seeds}, {s: f(b[s]) for s in seeds})
    return m, se, verdict, len(seeds)


def cell(result):
    if result is None:
        return "  --  "
    m, se, verdict, n = result
    mark = "*" if verdict == "成立" else ("!" if verdict == "反过来成立" else " ")
    return f"{m:+5.1f}{mark}"


out = {}
if __name__ == "__main__":
    print("(a) invitations moved (paired with the usual; * holds, ! reversed holds)")
for title, task, rows in TASKS:
    runs = {name: {s: v for s in range(42, 47) if (v := load(f"{task}-all_avg{rows}-s{s}{suffix}"))}
            for name, suffix in (("usual", ""), ("front", "-front0.5"), ("back", "-back0.5"))}
    out[task] = runs
    if __name__ != "__main__":
        continue
    print(f"== {title}  n: " + ", ".join(f"{k} {len(v)}" for k, v in runs.items()))
    for name, values in runs.items():
        if values:
            print(f"   {name:6s} final raw {statistics.mean(v['raw'][-1] for v in values.values()):5.1f} served {statistics.mean(v['avg'][-1] for v in values.values()):5.1f}"
                  f" | day avg raw {statistics.mean(statistics.mean(v['raw']) for v in values.values()):5.1f} served {statistics.mean(statistics.mean(v['avg']) for v in values.values()):5.1f}"
                  f" | participations/round {statistics.mean(v['part'] for v in values.values()) / 144:5.1f}"
                  f" | energy Wh/sat/day B {statistics.mean(v['energy']['B'] for v in values.values()):4.1f} H {statistics.mean(v['energy']['H'] for v in values.values()):4.1f}"
                  f" Z {statistics.mean(v['energy']['Z'] for v in values.values()):4.1f}")
    for name in ("front", "back"):
        if not runs[name] or not runs["usual"]:
            continue
        a, b = runs[name], runs["usual"]
        cells = [f"final raw {cell(paired(a, b, lambda v: v['raw'][-1]))}", f"served {cell(paired(a, b, lambda v: v['avg'][-1]))}",
                 f"day raw {cell(paired(a, b, lambda v: statistics.mean(v['raw'])))}", f"served {cell(paired(a, b, lambda v: statistics.mean(v['avg'])))}"]
        for lo, hi, text in ((1, 5, "h1-4"), (5, 13, "h5-12"), (13, 21, "h13-20"), (21, 25, "h21-24")):
            cells.append(f"{text} {cell(paired(a, b, lambda v, lo=lo, hi=hi: statistics.mean(v['avg'][lo:hi])))}")
        print(f"   {name:5s} - usual: " + "  ".join(cells))

periods = {}
if __name__ == "__main__":
    print("\n(b) served average over 0.5 / 1 / 2 orbital periods (seeds 42-44; swing = max - min of the last six evaluations)")
for title, task, rows, alpha in (("RESISC45, head rows", "t3", "-hr", ""), ("EuroSAT", "t2", "", ""), ("HumAID", "t1", "", ""),
                                 ("EuroSAT, spread 0.1", "t2", "", "-sa0.1")):
    runs = {p: {s: v for s in (42, 43, 44) if (v := load(f"{task}-all_avg{rows}-s{s}{alpha}{suffix}"))}
            for p, suffix in ((0.5, "-sp0.5"), (1.0, ""), (2.0, "-sp2"))}
    periods[title] = runs
    if __name__ != "__main__":
        continue
    print(f"== {title}")
    for p, values in runs.items():
        if not values:
            continue
        mean = lambda f: statistics.mean(f(v) for v in values.values())
        print(f"   {p:3g} periods (n={len(values)}): final served {mean(lambda v: v['avg'][-1]):5.1f} (replica {mean(lambda v: v['raw'][-1]):5.1f})"
              f"  day avg served {mean(lambda v: statistics.mean(v['avg'])):5.1f} (replica {mean(lambda v: statistics.mean(v['raw'])):5.1f})"
              f"  swing served {mean(lambda v: max(v['avg'][-6:]) - min(v['avg'][-6:])):4.1f} (replica {mean(lambda v: max(v['raw'][-6:]) - min(v['raw'][-6:])):4.1f})"
              f"  lag h1-4 {mean(lambda v: statistics.mean(v['avg'][1:5]) - statistics.mean(v['raw'][1:5])):+5.1f}")
