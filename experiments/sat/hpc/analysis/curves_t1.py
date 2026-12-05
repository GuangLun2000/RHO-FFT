"""HumAID curves: HO-FL's rule (step 100) against the mean over the senders and the references, mean over seeds."""
import json, statistics, sys
import rules

def curve(label):
    hits = rules.locate(label)
    if not hits:
        return None
    rows = [json.loads(l) for l in (hits[0] / "eval.jsonl").read_text().splitlines() if l.strip()]
    return [(r["round"], 100 * r["accuracy"], 100 * r.get("macro_f1", float("nan"))) for r in rows if not r.get("final")]

suffix = sys.argv[1] if len(sys.argv) > 1 else ""
for name, fmt in (("all (step 100)", "t1-revised_all-s{s}"), ("shrunk", "t1-revised_shrink-s{s}"), ("senders", "t1-revised-s{s}"),
                  ("backbone", "t1-backbone-s{s}"), ("ideal", "t1-ideal-s{s}")):
    curves = [c for c in (curve(fmt.format(s=s) + suffix) for s in range(42, 47)) if c]
    if not curves:
        continue
    n = min(len(c) for c in curves)
    acc = [statistics.mean(c[i][1] for c in curves) for i in range(n)]
    f1 = [statistics.mean(c[i][2] for c in curves) for i in range(n)]
    print(f"{name:16s} n={len(curves)} acc " + " ".join(f"{a:4.0f}" for a in acc[::2]))
    print(f"{'':16s}      f1  " + " ".join(f"{a:4.0f}" for a in f1[::2]))
