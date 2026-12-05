"""The method with HO-FL's rule (revised_all) against everything else, paired over seeds (test split).
Usage: python final_rule.py [--auc|--last3] [filter words]"""
import sys
import rules

SET = []
SET.append(("RESISC45", {"ours": "t3-revised_all-s{s}", "senders": "t3-revised-s{s}", "backbone": "t3-backbone-s{s}",
                         "per_node_all": "t3-per_node_all-s{s}", "per_node (senders)": "t3-per_node-s{s}", "static_all": "t3-static_all-s{s}",
                         "static (senders)": "t3-static-s{s}", "ideal": "t3-ideal-s{s}", "neighbour": "t3-neighbour-s{s}", "zo_flood": "t3-zo_flood-s{s}"}))
SET.append(("RESISC45, head rows", {"ours": "t3-revised_all-hr-s{s}", "senders": "t3-revised-hr-s{s}", "backbone": "t3-backbone-hr-s{s}",
                                    "per_node_all": "t3-per_node_all-hr-s{s}", "per_node (senders)": "t3-per_node-hr-s{s}",
                                    "static_all": "t3-static_all-hr-s{s}", "static (senders)": "t3-static-hr-s{s}", "ideal": "t3-ideal-hr-s{s}",
                                    "no forward-only": "t3-all_noz-hr-s{s}", "no fwd-only (senders)": "t3-revised_noz-hr-s{s}",
                                    "neighbour": "t3-neighbour-hr-s{s}", "ground HO-FL 1gs": "t3-ground-hr-s{s}", "ground+search 1gs": "t3-ground_line-hr-s{s}",
                                    "ground HO-FL 3gs": "t3-ground-3gs-hr-s{s}", "ground+search 3gs": "t3-ground_line-3gs-hr-s{s}"}))
SET.append(("EuroSAT", {"ours": "t2-revised_all-s{s}", "senders": "t2-revised-s{s}", "backbone": "t2-backbone-s{s}",
                        "per_node_all": "t2-per_node_all-s{s}", "per_node (senders)": "t2-per_node-s{s}", "ideal": "t2-ideal-s{s}"}))
SET.append(("HumAID", {"ours": "t1-revised_all-s{s}", "senders": "t1-revised-s{s}", "backbone": "t1-backbone-s{s}", "ideal": "t1-ideal-s{s}"}))
for alpha in ("0.1", "0.5", "100"):
    SET.append((f"RESISC45 head rows, spread {alpha}", {
        "ours": f"t3-revised_all-hr-s{{s}}-sa{alpha}", "senders": f"t3-revised-hr-s{{s}}-sa{alpha}", "backbone": f"t3-backbone-hr-s{{s}}-sa{alpha}",
        "per_node_all": f"t3-per_node_all-hr-s{{s}}-sa{alpha}", "per_node (senders)": f"t3-per_node-hr-s{{s}}-sa{alpha}",
        "static_all": f"t3-static_all-hr-s{{s}}-sa{alpha}", "static (senders)": f"t3-static-hr-s{{s}}-sa{alpha}",
        "no forward-only": f"t3-all_noz-hr-s{{s}}-sa{alpha}", "ideal": f"t3-ideal-hr-s{{s}}-sa{alpha}",
        "GPU sats +1 step": f"t3-all_hmore-hr-s{{s}}-sa{alpha}", "GPU sats -1 step": f"t3-all_hless-hr-s{{s}}-sa{alpha}",
        "GPU sats -2 steps": f"t3-all_hless2-hr-s{{s}}-sa{alpha}"}))
for alpha in ("0.1", "0.5"):
    SET.append((f"EuroSAT, spread {alpha}", {"ours": f"t2-revised_all-s{{s}}-sa{alpha}", "senders": f"t2-revised-s{{s}}-sa{alpha}",
                                             "backbone": f"t2-backbone-s{{s}}-sa{alpha}", "per_node (senders)": f"t2-per_node-s{{s}}-sa{alpha}",
                                             "ideal": f"t2-ideal-s{{s}}-sa{alpha}"}))
SET.append(("HumAID, spread 0.1", {"ours": "t1-revised_all-s{s}-sa0.1", "senders": "t1-revised-s{s}-sa0.1", "backbone": "t1-backbone-s{s}-sa0.1",
                                   "ideal": "t1-ideal-s{s}-sa0.1"}))
for task, name in (("t3", "RESISC45"), ("t2", "EuroSAT")):
    for pi in ("0.1", "0.05"):
        SET.append((f"{name}, backbone invited {pi}", {
            "ours": f"{task}-revised_all-pib{pi}-s{{s}}", "senders retuned": f"{task}-revised-pib{pi}-s{{s}}-retuned",
            "senders": f"{task}-revised-pib{pi}-s{{s}}",
            "backbone retuned": f"{task}-backbone-pib{pi}-s{{s}}-retuned", "per_node_all retuned": f"{task}-per_node_all-pib{pi}-s{{s}}-retuned",
            "per_node (senders) retuned": f"{task}-per_node-pib{pi}-s{{s}}-retuned", "static_all": f"{task}-static_all-pib{pi}-s{{s}}",
            "static (senders)": f"{task}-static-pib{pi}-s{{s}}", "ideal": f"{task}-ideal-pib{pi}-s{{s}}"}))
SET.append(("RESISC45, GPU sats -2 steps, backbone invited 0.1", {"ours": "t3-all_hless2-pib0.1-s{s}", "senders": "t3-revised_hless2-pib0.1-s{s}",
                                                                   "static_all": "t3-static_all-pib0.1-s{s}"}))

if __name__ == "__main__":
    wanted = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    for title, rows in SET:
        if not wanted or any(w in title for w in wanted):
            rules.show(title, rows, ours=("ours",))
