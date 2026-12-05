"""How often the shrunk mean sits at HO-FL's rule (c = N - n) for the lowest block, and its mean shrink there."""
from results_root import RESULTS
import json, statistics, sys
from pathlib import Path
R = Path(str(RESULTS))
for run in sys.argv[1:]:
    rows = [json.loads(l) for l in (R / run / "rounds.jsonl").read_text().splitlines() if l.strip()]
    capped, ratio_mean, ratio_shrunk = 0, [], []
    for r in rows:
        ch = r.get("channels") or {}
        b = (r.get("search") or {}).get("noise_scale")
        if not ch or 0 not in ch["blocks"]:
            continue
        N, n = ch["counted"], ch["fo_n"][ch["blocks"].index(0)]
        if n == 0:
            continue
        c = min(b if b is not None else float("inf"), N - n)
        capped += (c == N - n)
        ratio_shrunk.append(n / (n + c))
        ratio_mean.append(n / N)
    k = len(ratio_shrunk)
    print(f"{run:50s} rounds {k:3d}  at HO-FL's rule {100 * capped / k:3.0f}%  shrink {statistics.mean(ratio_shrunk):.2f}  (HO-FL's n/N {statistics.mean(ratio_mean):.2f}, mean over senders 1.00)")
