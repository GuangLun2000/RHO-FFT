"""Cost of each method under HO-FL's rule: energy per satellite and day by class (compute + transmit), bytes per day by
link, participations per day, next to the served accuracy; five seeds, usual data. Usage: python cost.py"""
import io, contextlib, json, statistics
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    import table_final as T

METHODS = (("我们的方法", "revised_all", "all_avg"), ("按节点混合", "per_node_all", "per_node_all_avg"), ("静态分界", "static_all", "static_all_avg"),
           ("只让强星训练", "backbone", "backbone_avg"), ("理想中心化", "ideal", "ideal_avg"))
SETTINGS = (("RESISC45，分类头平均", "t3-{c}-hr-s{s}"), ("EuroSAT", "t2-{c}-s{s}"), ("HumAID", "t1-{c}-s{s}"))


def mean(values):
    return statistics.mean(values) if values else float("nan")


for title, pattern in SETTINGS:
    print(f"\n### {title}（五个种子的均值）\n")
    print("| 方法 | 平均模型准确率 | 每颗卫星每天的能耗 Wh（强星 / GPU 卫星 / 推理芯片卫星） | 其中计算 | 每天参与次数（全类合计：强星 12 颗 / GPU 卫星 48 颗 / 推理芯片卫星 60 颗） | 每天传输 GB（激光 / 星间无线电） |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name, plain, served in METHODS:
        energy, compute, parts, laser, rf, accs = {k: [] for k in "BHZ"}, {k: [] for k in "BHZ"}, {k: [] for k in "BHZ"}, [], [], []
        for seed in range(42, 47):
            run = T.find(pattern.format(c=served, s=seed)) or T.find(pattern.format(c=plain, s=seed))
            if run is None:
                continue
            s = json.loads((run / "summary.json").read_text())
            e = s["energy_wh_per_satellite_day"]
            for k in "BHZ":
                energy[k].append(e["compute"][k] + e["transmit"][k])
                compute[k].append(e["compute"][k])
                parts[k].append(s["participations"][k])
            laser.append(s["bytes_per_day"]["laser"] / 1e9)
            rf.append(s["bytes_per_day"]["rf"] / 1e9)
            last = s["last_evaluation"]
            accs.append(100 * last.get("averaged_accuracy", last["accuracy"]))
        n = len(laser)
        print(f"| {name}（{n}） | {mean(accs):.1f} | " + " / ".join(f"{mean(energy[k]):.2f}" for k in "BHZ") + " | "
              + " / ".join(f"{mean(compute[k]):.2f}" for k in "BHZ") + " | " + " / ".join(f"{mean(parts[k]):.0f}" for k in "BHZ") + f" | {mean(laser):.1f} / {mean(rf):.1f} |")
