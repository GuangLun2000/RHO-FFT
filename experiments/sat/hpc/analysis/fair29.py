"""hpc29: the hybrid-by-node and static baselines under each first-order rule, paired with the method under the same
rule (test split, end of the day). Usage: python fair29.py [--auc|--last3]"""
import sys
import rules, acc

RULE_CFG = {"senders": ("revised", "per_node", "static"), "shrunk": ("revised_shrink", "per_node_shrink", "static_shrink"),
            "all": ("revised_all", "per_node_all", "static_all")}
SETTINGS = [("RESISC45", "t3-{c}-s{{s}}", True), ("RESISC45, head rows", "t3-{c}-hr-s{{s}}", True), ("EuroSAT", "t2-{c}-s{{s}}", False),
            ("RESISC45 hr, spread 0.1", "t3-{c}-hr-s{{s}}-sa0.1", True), ("RESISC45 hr, spread 0.5", "t3-{c}-hr-s{{s}}-sa0.5", True)]
for task, name in (("t3", "RESISC45"), ("t2", "EuroSAT")):
    for pi in ("0.1", "0.05"):
        SETTINGS.append((f"{name}, backbone invited {pi}", f"{task}-{{c}}-pib{pi}-s{{{{s}}}}", task == "t3"))
summary = []
for title, pattern, has_static in SETTINGS:
    print(f"== {title}")
    data = {}
    for rule, (ours, node, static) in RULE_CFG.items():
        for role, config in (("ours", ours), ("node", node), ("static", static)):
            if role == "static" and not has_static:
                continue
            fmt = pattern.format(c=config)
            if role == "node" and "pib" in pattern:
                fmt = fmt + "-retuned"
            if role == "ours" and "pib" in pattern and rule == "senders":
                fmt = fmt + "-retuned" if title.startswith("EuroSAT") else fmt
            values, where = rules.values(fmt)
            data[rule, role] = values
            if values:
                m, sd, n = acc.mean_sd(values)
                print(f"   {rule:8s} {role:7s} {m:5.1f} ± {sd:4.1f} (n={n}) {sorted(set(where.values()))}  [{fmt}]")
    for rule in RULE_CFG:
        for role in ("node", "static"):
            if data.get((rule, "ours")) and data.get((rule, role)):
                seeds, diffs, m, se, verdict = acc.contrast(data[rule, "ours"], data[rule, role])
                if m is not None:
                    print(f"      {rule:8s} ours - {role:7s} {m:+6.2f} ± {se:4.2f}  {verdict}  n={len(seeds)}")
                    summary.append((title, rule, role, m, se, verdict, len(seeds)))
    for rule in ("shrunk", "all"):
        for role in ("node", "static"):
            if data.get((rule, role)) and data.get(("senders", role)):
                seeds, diffs, m, se, verdict = acc.contrast(data[rule, role], data["senders", role])
                if m is not None:
                    print(f"      {role:7s} {rule} - senders {m:+6.2f} ± {se:4.2f}  {verdict}  n={len(seeds)}")
