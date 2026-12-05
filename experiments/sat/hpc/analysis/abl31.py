"""hpc31 ablations under HO-FL's rule: without the forward-only satellites; the GPU satellites' memory ladder."""
import sys
import rules
SET = []
for alpha, sfx in (("usual", ""), ("0.5", "-sa0.5"), ("0.1", "-sa0.1"), ("100", "-sa100")):
    SET.append((f"RESISC45 head rows, spread {alpha}", {
        "ours": f"t3-revised_all-hr-s{{s}}{sfx}", "no forward-only": f"t3-all_noz-hr-s{{s}}{sfx}",
        "senders": f"t3-revised-hr-s{{s}}{sfx}", "senders, no fwd-only": f"t3-revised_noz-hr-s{{s}}{sfx}",
        "GPU +1": f"t3-all_hmore-hr-s{{s}}{sfx}", "GPU -1": f"t3-all_hless-hr-s{{s}}{sfx}", "GPU -2": f"t3-all_hless2-hr-s{{s}}{sfx}",
        "senders GPU +1": f"t3-revised_hmore-hr-s{{s}}{sfx}", "senders GPU -1": f"t3-revised_hless-hr-s{{s}}{sfx}",
        "senders GPU -2": f"t3-revised_hless2-hr-s{{s}}{sfx}",
        "per_node_all": f"t3-per_node_all-hr-s{{s}}{sfx}", "static_all": f"t3-static_all-hr-s{{s}}{sfx}",
        "backbone": f"t3-backbone-hr-s{{s}}{sfx}", "ideal": f"t3-ideal-hr-s{{s}}{sfx}"}))
for title, rows in SET:
    rules.show(title, rows, ours=("ours",))
