# Analysis scripts of the HPC sessions

The scripts that produced the numbers and figures in `colab_results_feedback/4_HPC_results/<session>/分析.md` and in
`晨间总结.md`. In particular, every number read through the served model (`averaged_accuracy` in a run's
`eval.jsonl`) comes from these scripts: `report.py` and `overview.py` read only the replica.

These are research scripts, kept as they were used. They are not tested. They read the local copies of the sessions:
`<repository>/colab_results_feedback/4_HPC_results`, or the directory in the environment variable `HPC_RESULTS`
(`results_root.py`). Run them from anywhere, for example
`python experiments/sat/hpc/analysis/table_final.py`. Figures need matplotlib.

## Shared helpers

| Script | What it does |
| --- | --- |
| `results_root.py` | Where the session copies are |
| `acc.py` | Final accuracy per run, the paired contrast over seeds (holds: every difference positive and the mean above two standard errors), mean ± sd |
| `table_final.py` | Finds a run by label across sessions; the main table of every task and setting, replica and served model (`--hours 48` for two days) |

## Scripts by session and question

The session is the one a script was written for; for the few scripts without a docstring (`grid.py`, `grid_rules.py`,
`grid_shrink.py`, `ground.py`, `regime.py`, `senders.py`) it is read from their names and inputs.

| Script | Session | What it gives |
| --- | --- | --- |
| `rules.py`, `fig_rules.py`, `grid.py`, `grid_rules.py`, `grid_shrink.py`, `senders.py`, `noise.py`, `cap.py` | hpc20 to hpc27 | The first-order rules (mean over senders, noise-shrunk mean, HO-FL's rule): step grids, paired tests, measured noise scale |
| `fig_hpc27.py`, `curves_t1.py` | hpc27 | HumAID curves under the three rules |
| `final_rule.py`, `fair29.py`, `fig_fair.py`, `fig_hpc29.py` | hpc26 to hpc29 | The method with HO-FL's rule against every baseline under the same rule |
| `served.py`, `fig_hpc30.py` | hpc30 | The served model against the replica |
| `abl31.py`, `fig_hpc31.py`, `regime.py` | hpc31 | Ablations and the regime map, replica |
| `faults32.py`, `fig_hpc32_faults.py`, `days32.py`, `held32.py`, `fig_hpc32_more.py` | hpc32 | Faults with and without protection, two days on RESISC45, the class held by forward-only satellites |
| `participation.py`, `speedup33.py`, `fig_hpc33.py` | hpc33 | Participation: more or fewer invitations, noise-limited and data-limited phases |
| `ramp35.py`, `fig_hpc35.py` | hpc35 | Invitations moved to the start or the end of the day; served-average time constants |
| `fig_hpc36.py` | hpc36 | Regime map through the served model, RESISC45 |
| `days37.py` | hpc37 | Two days on every task, served and replica |
| `protocol38.py`, `fig38.py` | hpc38 | Steps picked by the last three evaluations against the mean over the day |
| `warm40.py` | hpc40 | The warm-started served average |
| `ladder41.py`, `ladder45.py` | hpc41, hpc45 | The ladder of the GPU satellites' memory |
| `ground42.py`, `ground.py`, `search42.py` | hpc42 | Ground server against in-orbit exchange; the step search with and without its extension |
| `ablation43.py`, `fig43.py` | hpc43 | The full ablation table and figure |
| `fresh44.py`, `fig44.py` | hpc44, hpc46 | The main comparison on the unused seeds 47 to 51 next to 42 to 46 and on all ten together: end of the day, and for the HumAID steps picked by the mean over the day also that mean; the figure of the paired leads |
| `upward47.py` | hpc47, hpc48 | The step grids continued above 100 where the best step was the largest tried: every step's validation score and the selection |
| `baselines.py`, `fig_baselines.py` | hpc3, hpc5, hpc8, hpc12, hpc42, hpc47, hpc48 | Our method against every baseline, original and strengthened, with the steps and sessions behind each cell; the figure of accuracies and leads |
| `speed.py` | main-comparison runs | The hour at which our method reaches each baseline's end-of-day accuracy, and from which it stays above it |
| `fig_main.py`, `fig_regime.py`, `cost.py` | all | Main-comparison figure, regime figure, energy and bytes per method |
| `afternoon.py`, `fig_afternoon.py` | hpc49 to hpc66 | The afternoon of 2026-12-05: 240 satellites, SmolLM3-3B, fresh seeds, the ground server with more stations, local steps; the figures of the 240-satellite and the SmolLM3-3B comparisons |
| `cost_bench.py` | bench1, bench2, the ledgers | GPU time, floating-point operations and memory of every method per satellite class and simulated day |
| `evening.py` | hpc67 to hpc74 | The evening of 2026-12-05: the SmolLM3-3B follow-up and the server-step warm-up, model sizes, 60 satellites, on-board compute, weaker radios, half the solar input |
| `gpu_hours.py` | all | GPU hours per session from a `sacct` dump (usage in its docstring) |
