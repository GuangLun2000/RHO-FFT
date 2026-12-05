"""Paired test-split comparison of the first-order rules (mean over the senders, noise-shrunk mean, HO-FL's rule with
the search) and the references, setting by setting. Finds every label in every session; warns when a label is in two."""
import glob, statistics, sys
from pathlib import Path
import acc

R = acc.ROOT
METRIC = next((arg[2:] for arg in sys.argv[1:] if arg.startswith("--")), "final")   # --auc: day average; --last3; --avg: served average


def metric_of(run):
    import json
    rows = [json.loads(line) for line in (run / "eval.jsonl").read_text().splitlines() if line.strip()]
    curve = [r for r in rows if not r.get("final")]
    if METRIC == "auc":
        return 100 * statistics.mean(r["accuracy"] for r in curve)
    if METRIC == "last3":
        return 100 * statistics.mean(r["accuracy"] for r in curve[-3:])
    if METRIC == "avg":
        return 100 * curve[-1]["averaged_accuracy"] if "averaged_accuracy" in curve[-1] else None
    raise SystemExit(f"unknown metric {METRIC}")


def locate(label):
    hits = [Path(p) for p in glob.glob(str(R / "*" / "runs" / label)) if (Path(p) / "summary.json").exists()]
    hits = sorted((h for h in hits if not h.parent.parent.name.startswith("e3")), key=lambda h: h.parent.parent.name)   # e3, e3r: fault runs
    return hits


def values(fmt, seeds=range(42, 47)):
    out, where = {}, {}
    for seed in seeds:
        hits = locate(fmt.format(s=seed))
        if not hits:
            continue
        if len(hits) > 1:
            sessions = sorted(h.parent.parent.name for h in hits)
            print(f"   ! {fmt.format(s=seed)} in {sessions}; using {hits[0].parent.parent.name}", file=sys.stderr)
        v = acc.final(hits[0]) if METRIC == "final" else metric_of(hits[0])
        if v is not None:
            out[seed], where[seed] = v, hits[0].parent.parent.name
    return out, where


SETTINGS = [
    # title, {name: label format}
    ("RESISC45", {"senders": "t3-revised-s{s}", "shrunk": "t3-revised_shrink-s{s}", "all": "t3-revised_all-s{s}",
                  "backbone": "t3-backbone-s{s}", "per_node": "t3-per_node-s{s}", "static": "t3-static-s{s}", "ideal": "t3-ideal-s{s}"}),
    ("RESISC45, head rows", {"senders": "t3-revised-hr-s{s}", "shrunk": "t3-revised_shrink-hr-s{s}", "all": "t3-revised_all-hr-s{s}",
                             "backbone": "t3-backbone-hr-s{s}", "per_node": "t3-per_node-hr-s{s}", "static": "t3-static-hr-s{s}",
                             "ideal": "t3-ideal-hr-s{s}"}),
    ("EuroSAT", {"senders": "t2-revised-s{s}", "shrunk": "t2-revised_shrink-s{s}", "all": "t2-revised_all-s{s}",
                 "backbone": "t2-backbone-s{s}", "per_node": "t2-per_node-s{s}", "ideal": "t2-ideal-s{s}"}),
    ("HumAID", {"senders": "t1-revised-s{s}", "shrunk": "t1-revised_shrink-s{s}", "all": "t1-revised_all-s{s}",
                "backbone": "t1-backbone-s{s}", "ideal": "t1-ideal-s{s}"}),
]
for alpha in ("0.1", "0.5"):
    SETTINGS.append((f"RESISC45, head rows, spread {alpha}", {k: f"t3-{c}-hr-s{{s}}-sa{alpha}" for k, c in (
        ("senders", "revised"), ("shrunk", "revised_shrink"), ("all", "revised_all"), ("backbone", "backbone"), ("per_node", "per_node"),
        ("static", "static"), ("ideal", "ideal"))}))
for alpha in ("0.1", "0.5"):
    SETTINGS.append((f"EuroSAT, spread {alpha}", {k: f"t2-{c}-s{{s}}-sa{alpha}" for k, c in (
        ("senders", "revised"), ("shrunk", "revised_shrink"), ("all", "revised_all"), ("backbone", "backbone"), ("per_node", "per_node"),
        ("ideal", "ideal"))}))
SETTINGS.append(("HumAID, spread 0.1", {k: f"t1-{c}-s{{s}}-sa0.1" for k, c in (
    ("senders", "revised"), ("shrunk", "revised_shrink"), ("all", "revised_all"), ("backbone", "backbone"), ("ideal", "ideal"))}))
for task, name in (("t3", "RESISC45"), ("t2", "EuroSAT")):
    for pi in ("0.1", "0.05"):
        SETTINGS.append((f"{name}, backbone invited {pi}", {
            "senders": f"{task}-revised-pib{pi}-s{{s}}", "senders retuned": f"{task}-revised-pib{pi}-s{{s}}-retuned",
            "shrunk": f"{task}-revised_shrink-pib{pi}-s{{s}}", "all": f"{task}-revised_all-pib{pi}-s{{s}}",
            "backbone retuned": f"{task}-backbone-pib{pi}-s{{s}}-retuned", "per_node retuned": f"{task}-per_node-pib{pi}-s{{s}}-retuned",
            "static": f"{task}-static-pib{pi}-s{{s}}", "ideal": f"{task}-ideal-pib{pi}-s{{s}}"}))
SETTINGS.append(("RESISC45, GPU sats 2 memory steps less, backbone invited 0.1", {
    "senders": "t3-revised_hless2-pib0.1-s{s}", "shrunk": "t3-shrink_hless2-pib0.1-s{s}", "all": "t3-all_hless2-pib0.1-s{s}",
    "static": "t3-static-pib0.1-s{s}"}))
for gs, tag in (("1 station", ""), ("3 stations", "-3gs")):
    SETTINGS.append((f"Ground, {gs}, head rows", {
        "senders": f"t3-ground_revised{tag}-hr-s{{s}}", "shrunk": f"t3-ground_shrink{tag}-hr-s{{s}}", "all": f"t3-ground_line{tag}-hr-s{{s}}",
        "HO-FL (no search)": f"t3-ground{tag}-hr-s{{s}}", "orbit, senders": "t3-revised-hr-s{s}", "orbit, shrunk": "t3-revised_shrink-hr-s{s}"}))


def show(title, rows, ours=("shrunk", "all")):
    print(f"== {title}")
    data = {}
    for name, fmt in rows.items():
        d, w = values(fmt)
        data[name] = d
        if d:
            m, sd, n = acc.mean_sd(d)
            print(f"   {name:18s} {m:5.1f} ± {sd:4.1f} (n={n}) {sorted(set(w.values()))}")
    for us in ours:
        if not data.get(us):
            continue
        for name in rows:
            if name == us or not data.get(name) or (us == "all" and name == "shrunk"):
                continue
            seeds, diffs, m, se, verdict = acc.contrast(data[us], data[name])
            if m is not None:
                print(f"      {us} - {name:18s} {m:+6.2f} ± {se:4.2f}  {verdict}  {[round(x, 1) for x in diffs]}")
    return data


if __name__ == "__main__":
    wanted = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    for title, rows in SETTINGS:
        if not wanted or any(w in title for w in wanted):
            show(title, rows)
