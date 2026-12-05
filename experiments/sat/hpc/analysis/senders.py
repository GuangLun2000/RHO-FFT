from results_root import RESULTS
import json, statistics, sys
from collections import defaultdict
from pathlib import Path
R = Path(str(RESULTS))
def senders(run):
    per = defaultdict(lambda: defaultdict(int))
    for line in (R / run / "ledger.jsonl").read_text().splitlines():
        row = json.loads(line)
        if not row.get("first_order_used") or row.get("late"):
            continue
        r = per[row["round"]]
        r["N"] += 1
        for block in (1, 4, 7, 10):
            if row["cut"] < block:
                r[block] += 1
    rounds = 144
    out = {}
    for key in ("N", 1, 4, 7, 10):
        values = [per[r][key] for r in range(rounds)]
        out[key] = (statistics.mean(values), sum(1 for v in values if v == 0) / rounds, sum(1 for v in values if v == 1) / rounds)
    return out
for run in sys.argv[1:]:
    o = senders(run)
    print(run)
    for k, (m, z, one) in o.items():
        print(f"   {'counted' if k == 'N' else 'block %d' % k:8s} mean {m:5.2f}  rounds with 0: {100*z:4.0f}%  with exactly 1: {100*one:4.0f}%")
