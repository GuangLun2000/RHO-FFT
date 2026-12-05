"""hpc33 in the units of the noise-scale argument: how much sooner does a run with more participants reach the same
test loss? For every hour t of the run with more participants, the best test loss so far, and the (interpolated) hour
at which the run with fewer participants first reached it; speed-up = that hour / t. Mean over seeds."""
import json, statistics, sys
from pathlib import Path
import rules

TASKS = (("RESISC45, head rows", "t3", "-hr"), ("EuroSAT", "t2", ""), ("HumAID", "t1", ""))


def curve(label, key="loss"):
    hits = rules.locate(label)
    if not hits:
        return None
    rows = [json.loads(l) for l in (hits[0] / "eval.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if not r.get("final")]
    return [r["sim_hours"] for r in rows], [r[key] for r in rows]


def runmin(xs):
    out, best = [], float("inf")
    for x in xs:
        best = min(best, x)
        out.append(best)
    return out


def first_reach(hours, losses, target):
    """Interpolated hour at which the running-minimum loss first gets to target; None if never."""
    m = runmin(losses)
    for i, v in enumerate(m):
        if v <= target:
            if i == 0:
                return hours[0]
            h0, h1, v0, v1 = hours[i - 1], hours[i], m[i - 1], m[i]
            return h0 + (h1 - h0) * (v0 - target) / (v0 - v1) if v0 != v1 else h1
    return None


def speedups(fast, slow):
    hf, lf = fast
    hs, ls = slow
    out = {}
    mf = runmin(lf)
    for h, target in zip(hf, mf):
        if h <= 0:
            continue
        t = first_reach(hs, ls, target)
        out[round(h)] = (t / h) if t is not None else None
    return out


result = {}
for title, task, rows in TASKS:
    print(f"== {title}")
    labels = {"x0.5": f"{task}-revised_all{rows}-s{{s}}-pix0.5", "x1": f"{task}-revised_all{rows}-s{{s}}",
              "x2": f"{task}-revised_all{rows}-s{{s}}-pix2", "bb x1": f"{task}-backbone{rows}-s{{s}}", "bb x2": f"{task}-backbone{rows}-s{{s}}-pix2"}
    result[task] = {}
    for fast, slow in (("x2", "x1"), ("x1", "x0.5"), ("bb x2", "bb x1")):
        per_hour = {}
        never = {}
        for seed in range(42, 47):
            a, b = curve(labels[fast].format(s=seed)), curve(labels[slow].format(s=seed))
            if not a or not b:
                continue
            for h, v in speedups(a, b).items():
                if v is None:
                    never[h] = never.get(h, 0) + 1
                else:
                    per_hour.setdefault(h, []).append(v)
        if not per_hour:
            continue
        hours = sorted(set(per_hour) | set(never))
        cells = []
        for h in (1, 2, 4, 8, 12, 16, 20, 24):
            vals = per_hour.get(h, [])
            n_never = never.get(h, 0)
            text = f"{statistics.mean(vals):4.2f}" if vals else " -- "
            cells.append(f"h{h:<2d} {text}{'+' + str(n_never) if n_never else '  '}")
        print(f"   {fast:5s} over {slow:5s}: " + "  ".join(cells))
        result[task][f"{fast}/{slow}"] = {h: (statistics.mean(per_hour[h]) if per_hour.get(h) else None, never.get(h, 0)) for h in hours}
    # loss at hours for reference
    for name in ("x0.5", "x1", "x2"):
        cs = [curve(labels[name].format(s=s)) for s in range(42, 47)]
        cs = [c for c in cs if c]
        if cs:
            print(f"   test loss {name:4s}: " + " ".join(f"{statistics.mean(c[1][h] for c in cs):.3f}" for h in (0, 1, 2, 4, 8, 12, 16, 20, 24)))
json.dump(result, open(Path(__file__).with_name("speedup33.json"), "w"), indent=1)
print("(+k: k seeds where the run with fewer participants never reached that loss within the day)")
