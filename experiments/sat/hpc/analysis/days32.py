"""Two simulated days (RESISC45, head rows, seeds 42-44): accuracy at 24 and 48 hours per method; our method and hybrid
by node under HO-FL's rule (hpc32) next to hpc9's runs."""
import json, statistics
import acc, rules

CONFIGS = (("ideal", "Ideal"), ("revised_all", "Ours, HO-FL's rule"), ("revised", "Ours, senders"), ("per_node_all", "Hybrid by node, HO-FL's rule"),
           ("per_node", "Hybrid by node, senders"), ("backbone", "Backbone only"), ("backbone_mom90", "Backbone + momentum 0.9"))
data = {}
for config, name in CONFIGS:
    at24, at48, curves = {}, {}, {}
    for seed in (42, 43, 44):
        hits = rules.locate(f"t3-{config}-hr-s{seed}-48h")
        if not hits:
            continue
        rows = [json.loads(l) for l in (hits[0] / "eval.jsonl").read_text().splitlines() if l.strip()]
        curve = [100 * r["accuracy"] for r in rows if not r.get("final")]
        at24[seed], at48[seed], curves[seed] = curve[24], curve[-1], curve
    if at48:
        data[config] = (at24, at48, curves)
        print(f"{name:30s} n={len(at48)}  24h {statistics.mean(at24.values()):5.1f}  48h {statistics.mean(at48.values()):5.1f}")
for other in ("backbone", "per_node_all", "ideal", "revised"):
    if "revised_all" in data and other in data:
        for index, text in ((1, "48h"), (0, "24h")):
            seeds, diffs, m, se, verdict = acc.contrast(data["revised_all"][index], data[other][index])
            if m is not None:
                print(f"   ours(all) - {other:13s} at {text}: {m:+6.2f} ± {se:4.2f} {verdict}")
