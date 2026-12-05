"""hpc44 / hpc46: the lead of our method over each baseline on the seeds behind every decision (42 to 46) and on the
unused seeds (47 to 51), served model: paired mean difference with two standard errors, filled when it holds.
Panels: the three tasks at the brief's steps (hpc44), and HumAID at the steps picked by the mean over the day (hpc46):
usual data at the end and over the day, spread 0.1 at the end.
Usage: python fig44.py <out.png>"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import acc
import fresh44 as F

BASELINES = (("per_node", "vs hybrid by node"), ("static", "vs static cut"), ("backbone", "vs backbone only"), ("ideal", "vs ideal"))
PANELS = (("RESISC45 (head rule), brief's steps", F.BRIEF[0], False), ("EuroSAT, brief's steps", F.BRIEF[1], False),
          ("HumAID, brief's steps", F.BRIEF[2], False), ("HumAID, day-picked steps, end of day", F.DAY[0], False),
          ("HumAID, day-picked steps, mean over the day", F.DAY[0], True), ("HumAID spread 0.1, day-picked steps, end", F.DAY[1], False))
SEEDS = (("seeds 42-46 (used for every decision)", F.OLD, "#7a5c52", -0.12), ("seeds 47-51 (unused, prediction written first)", F.NEW, "#2b6cb0", 0.12))


def main(out):
    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (title, (_, pattern, inserts), day) in zip(axes.flat, PANELS):
        for label, seeds, colour, shift in SEEDS:
            got = {role: F.values(pattern, config, inserts.get(role, ""), seeds, day)[1] for role, config in F.METHODS}
            for x, (role, _) in enumerate(BASELINES):
                used, diffs, m, se, verdict = acc.contrast(got["ours"], got[role])
                if m is None:
                    ax.text(x + shift, 0, "not run", rotation=90, ha="center", va="bottom", fontsize=7, color=colour)
                    continue
                filled = verdict == "成立"
                ax.errorbar(x + shift, m, yerr=2 * se, fmt="o", color=colour, mfc=colour if filled else "white", capsize=3,
                            label=label if x == 0 else None)
                ax.scatter([x + shift] * len(diffs), diffs, s=8, color=colour, alpha=0.35)
                if len(used) != 5:
                    ax.annotate(f"{len(used)} seeds", (x + shift, m), textcoords="offset points", xytext=(4, 4), fontsize=7, color=colour)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(BASELINES)), [name for _, name in BASELINES], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("our method minus baseline, served model (points)")
    axes[1, 0].set_ylabel("our method minus baseline, served model (points)")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    figure.suptitle("The leads on five unused seeds (filled: every seed positive and mean above two standard errors; bars: two standard errors; dots: seeds)", fontsize=11)
    figure.tight_layout()
    figure.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
