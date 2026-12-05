import acc, statistics
def pick(name, sessions):
    out = {}
    for sess in sessions:
        out.update({k: v for k, v in acc.find(f"{sess}/runs/{name}").items() if k not in out})
    return out
for rows in ("", "-hr"):
    print("== head rows" if rows else "== no head rows")
    C = {
        "HO-FL ground 1gs": pick(f"t3-ground{rows}-s{{s}}", ["hpc12"]),
        "HO-FL ground 3gs": pick(f"t3-ground-3gs{rows}-s{{s}}", ["hpc12"]),
        "ground_revised 1gs": pick(f"t3-ground_revised{rows}-s{{s}}", ["hpc20"]),
        "ground_revised 3gs": pick(f"t3-ground_revised-3gs{rows}-s{{s}}", ["hpc20"]),
        "static orbit": pick(f"t3-static{rows}-s{{s}}", ["hpc5", "hpc8"]),
        "revised orbit": pick(f"t3-revised{rows}-s{{s}}", ["hpc5", "hpc8"]),
    }
    for k, v in C.items():
        m, sd, n = acc.mean_sd(v)
        print(f"  {k:20s} {m:5.1f} ± {sd:3.1f} (n={n})  {[round(v[s],1) for s in sorted(v)]}")
    for a, b in [("ground_revised 1gs", "HO-FL ground 1gs"), ("ground_revised 3gs", "HO-FL ground 3gs"),
                 ("static orbit", "ground_revised 3gs"), ("static orbit", "ground_revised 1gs"), ("static orbit", "HO-FL ground 3gs"),
                 ("revised orbit", "static orbit"), ("revised orbit", "HO-FL ground 1gs"), ("revised orbit", "HO-FL ground 3gs"),
                 ("HO-FL ground 3gs", "HO-FL ground 1gs"), ("ground_revised 3gs", "ground_revised 1gs")]:
        seeds, d, m, se, v = acc.contrast(C[a], C[b])
        print(f"  {a} vs {b}: {m:+.2f} ± {se:.2f} {v}  {[round(x,1) for x in d]}")
