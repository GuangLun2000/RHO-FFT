"""Noise scale B per round and the shrink n / (n + min(B, N - n)) of the lowest, a middle and the top block."""
from results_root import RESULTS
import json, statistics, sys
from pathlib import Path
R = Path(str(RESULTS))
def q(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))] if values else float("nan")
def summarise(run):
    rows = [json.loads(l) for l in (R / run / "rounds.jsonl").read_text().splitlines() if l.strip()]
    scales = [(r.get("search") or {}).get("noise_scale") for r in rows]
    known = [b for b in scales if b is not None]
    shrink = {0: [], 4: [], 9: []}
    for r, b in zip(rows, scales):
        ch = r.get("channels") or {}
        if not ch:
            continue
        N = ch["counted"]
        for block in shrink:
            if block in ch["blocks"]:
                n = ch["fo_n"][ch["blocks"].index(block)]
                if n > 0:
                    c = min(b if b is not None else float("inf"), N - n)
                    shrink[block].append(n / (n + c))
    line = f"{run:52s} B: median {q(known, .5):6.2f} [{q(known, .25):5.2f}, {q(known, .75):6.2f}] none {100 * (1 - len(known) / len(scales)):3.0f}%"
    for block, values in shrink.items():
        line += f" | block {block + 1}: {statistics.mean(values):.2f}" if values else ""
    return line
for run in sys.argv[1:]:
    print(summarise(run))
