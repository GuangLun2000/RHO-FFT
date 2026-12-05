"""River held only by forward-only satellites: its test accuracy and the overall accuracy per method (seeds 42-44)."""
import glob, json, statistics
from pathlib import Path
import acc
R = acc.ROOT


def find(label):
    hits = sorted(Path(p) for p in glob.glob(str(R / "*" / "runs" / label)) if (Path(p) / "summary.json").exists())
    return hits[0] if hits else None


for setting, prefix, rows in (("EuroSAT", "t2z", ""), ("EuroSAT, head rows", "t2z", "-hr"), ("RESISC45, head rows", "t3z", "-hr")):
    print(f"== {setting} (River only on forward-only satellites)")
    base = {}
    for config in ("ideal", "backbone", "revised", "revised_nosearch", "revised_ztop", "revised_all"):
        river, overall, where = {}, {}, set()
        for seed in (42, 43, 44):
            run = find(f"{prefix}-{config}{rows}-s{seed}")
            if run is None:
                continue
            s = json.loads((run / "summary.json").read_text())
            held = (s.get("held_out") or {}).get("held_out_accuracy")
            if held is not None:
                river[seed], overall[seed] = 100 * held, acc.final(run)
                where.add(run.parent.parent.name)
        if river:
            base[config] = river
            print(f"   {config:17s} River {statistics.mean(river.values()):5.1f} ± {statistics.stdev(river.values()) if len(river) > 1 else 0:4.1f}"
                  f"  overall {statistics.mean(overall.values()):5.1f}  (n={len(river)}) {sorted(where)}  {[round(v, 1) for v in river.values()]}")
    if "revised_all" in base:
        for other in ("revised", "backbone", "ideal"):
            if other in base:
                seeds, diffs, m, se, verdict = acc.contrast(base["revised_all"], base[other])
                if m is not None:
                    print(f"      River: revised_all - {other:10s} {m:+6.1f} ± {se:4.1f} {verdict}")
