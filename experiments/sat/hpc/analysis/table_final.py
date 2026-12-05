"""The main comparison under HO-FL's rule, every task and setting, read two ways: the replica after a day and the
served average (one orbital period). Values per seed come from the run with the served average when it exists (its
replica is bit-identical to the plain run), else from the plain run (replica only). Paired contrasts over seeds.
Usage: python table_final.py [--hours 48] [--json out.json]"""
import json, statistics, sys, glob
from pathlib import Path
import acc

R = acc.ROOT
HOURS48 = "--hours" in sys.argv and sys.argv[sys.argv.index("--hours") + 1] == "48"
METHODS = (("ours", "revised_all", "all_avg"), ("per_node", "per_node_all", "per_node_all_avg"), ("static", "static_all", "static_all_avg"),
           ("backbone", "backbone", "backbone_avg"), ("ideal", "ideal", "ideal_avg"))
NAMES = {"ours": "我们的方法", "per_node": "按节点混合", "static": "静态分界", "backbone": "只让强星训练", "ideal": "理想中心化"}
SETTINGS = [("RESISC45，分类头平均，α=100", "t3-{c}-hr-s{s}-sa100"), ("RESISC45，分类头平均", "t3-{c}-hr-s{s}"),
            ("RESISC45，分类头平均，α=0.5", "t3-{c}-hr-s{s}-sa0.5"), ("RESISC45，分类头平均，α=0.1", "t3-{c}-hr-s{s}-sa0.1"),
            ("RESISC45", "t3-{c}-s{s}"),
            ("EuroSAT", "t2-{c}-s{s}"), ("EuroSAT，α=0.5", "t2-{c}-s{s}-sa0.5"), ("EuroSAT，α=0.1", "t2-{c}-s{s}-sa0.1"),
            ("HumAID", "t1-{c}-s{s}"), ("HumAID，α=0.5", "t1-{c}-s{s}-sa0.5"), ("HumAID，α=0.1", "t1-{c}-s{s}-sa0.1")]
if HOURS48:
    SETTINGS = [("RESISC45，分类头平均，两天", "t3-{c}-hr-s{s}-48h"), ("EuroSAT，两天", "t2-{c}-s{s}-48h"), ("HumAID，两天", "t1-{c}-s{s}-48h")]


def find(label):
    hits = sorted(Path(p) for p in glob.glob(str(R / "*" / "runs" / label)) if (Path(p) / "summary.json").exists())
    hits = [h for h in hits if not h.parent.parent.name.startswith("e3")]
    return hits[0] if hits else None


def curve(run):
    rows = [json.loads(l) for l in (run / "eval.jsonl").read_text().splitlines() if l.strip()]
    return [r for r in rows if not r.get("final")]


def read(pattern, plain, served, seed, at=None):
    """(replica, served, where) for one seed; served is None without a run that records it. ``at``: evaluation hour."""
    run = find(pattern.format(c=served, s=seed))
    if run is not None:
        rows = curve(run)
        row = rows[-1] if at is None else rows[at]
        return 100 * row["accuracy"], 100 * row["averaged_accuracy"], run.parent.parent.name
    run = find(pattern.format(c=plain, s=seed))
    if run is not None:
        rows = curve(run)
        row = rows[-1] if at is None else rows[at]
        return 100 * row["accuracy"], None, run.parent.parent.name
    return None


def table(at=None):
    out = {}
    for title, pattern in SETTINGS:
        cells = {}
        for role, plain, served in METHODS:
            replica, average, where = {}, {}, set()
            for seed in range(42, 47):
                got = read(pattern, plain, served, seed, at)
                if got is None:
                    continue
                replica[seed] = got[0]
                if got[1] is not None:
                    average[seed] = got[1]
                where.add(got[2])
            cells[role] = (replica, average, sorted(where))
        out[title] = cells
    return out


def fmt(values):
    if not values:
        return "—"
    m, sd, n = acc.mean_sd(values)
    return f"{m:.1f} ± {sd:.1f}" + (f"（{n}）" if n != 5 else "")


def margin(a, b):
    seeds, diffs, m, se, verdict = acc.contrast(a, b)
    if m is None:
        return "—"
    text = f"{m:+.1f}"
    if verdict == "成立":
        text = f"**{text}**"
    elif verdict == "反过来成立":
        text += "（反）"
    return text + (f"（{len(seeds)}）" if len(seeds) != 5 else "")


if __name__ == "__main__":
    data = table()
    for which, index in (("复本（以前报告的数字）", 0), ("卫星提供的平均模型", 1)):
        print(f"\n### {which}\n")
        print("| 设置 | " + " | ".join(NAMES[r] for r, _, _ in METHODS) + " | 对按节点混合 | 对静态分界 | 对只让强星训练 | 对理想中心化 |")
        print("| --- " * (len(METHODS) + 5) + "|")
        for title, cells in data.items():
            ours = cells["ours"][index]
            row = [fmt(cells[r][index]) for r, _, _ in METHODS]
            row += [margin(ours, cells[r][index]) for r in ("per_node", "static", "backbone", "ideal")]
            print(f"| {title} | " + " | ".join(row) + " |")
    print("\n（括号里是种子数，不写的是 5 个；粗体：每个种子都更好且均值超过两个标准误；（反）：反过来成立。）")
    where = sorted({w for cells in data.values() for c in cells.values() for w in c[2]})
    print("会话：", ", ".join(where))
    if "--json" in sys.argv:
        path = sys.argv[sys.argv.index("--json") + 1]
        json.dump({t: {r: {"replica": c[0], "served": c[1], "where": c[2]} for r, c in cells.items()} for t, cells in data.items()},
                  open(path, "w"), ensure_ascii=False, indent=1)
