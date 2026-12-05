import json, glob, statistics
from pathlib import Path
import acc
R = acc.ROOT
ORDER = ["hpc9", "hpc11", "hpc17", "hpc18", "hpc23", "hpc8", "hpc14", "hpc10", "hpc6", "hpc5", "hpc3", "hpc12", "hpc16", "hpc21"]
def find(label_fmt, seeds=range(42, 47)):
    out, where = {}, {}
    for seed in seeds:
        label = label_fmt.format(s=seed)
        for sess in ORDER:
            run = R / sess / "runs" / label
            if (run / "summary.json").exists():
                v = acc.final(run)
                if v is not None:
                    out[seed], where[seed] = v, sess
                    break
    return out, where
def report(title, rows, ours="revised"):
    print("==", title)
    data = {}
    for name, fmt in rows.items():
        d, w = find(fmt)
        data[name] = d
        m = statistics.mean(d.values()) if d else float("nan")
        print(f"  {name:22s} {m:5.1f} n={len(d)}  {sorted(set(w.values()))}")
    for name in rows:
        if name == ours: continue
        seeds, diffs, m, se, v = acc.contrast(data[ours], data[name])
        if m is None: continue
        print(f"    {ours} vs {name:20s} {m:+6.2f} ± {se:4.2f} {v} {[round(x,1) for x in diffs]}")
    return data
if __name__ == "__main__":
    for alpha in ("0.1", "0.5", "100"):
        rows = {c: f"t3-{c}-hr-s{{s}}-sa{alpha}" for c in ("revised", "ideal", "backbone", "backbone_mom90", "per_node", "revised_nosearch", "revised_noz", "static")}
        report(f"alpha {alpha}", rows)
    for pi in ("0.1", "0.05"):
        rows = {"revised": f"t3-revised-pib{pi}-s{{s}}", "ideal": f"t3-ideal-pib{pi}-s{{s}}", "backbone": f"t3-backbone-pib{pi}-s{{s}}",
                "backbone retuned": f"t3-backbone-pib{pi}-s{{s}}-retuned", "per_node": f"t3-per_node-pib{pi}-s{{s}}",
                "per_node retuned": f"t3-per_node-pib{pi}-s{{s}}-retuned", "revised_nosearch": f"t3-revised_nosearch-pib{pi}-s{{s}}",
                "static": f"t3-static-pib{pi}-s{{s}}"}
        report(f"pi {pi}", rows)
