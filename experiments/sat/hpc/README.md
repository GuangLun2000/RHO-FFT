# HPC sessions (Cambridge Zenith, AMD MI355X)

Many training runs at once on one node. Each GPU gets a few long-lived worker processes. A worker imports torch once
and then runs one training run after another, so different runs use different GPUs at the same time. On Zenith a
fresh Python process took 3.5 to 5.5 minutes to import the ROCm build of torch from the project storage, while a
run of the method study keeps a GPU busy for only 2 to 4 minutes. Without long-lived workers, most of the GPU time
would go to start-up.

| File | Role |
| --- | --- |
| `sessions.py` | What a session runs, as data: runs, server-step selections, the questions that pairs of runs answer |
| `launch.py` | `plan` (runs and estimated cost), `run` (the workers, the queue, `session.json`, then the report), `report` |
| `hpc_worker.py` | One worker: runs a run in-process exactly as `python -m ho_fl.sat.cli train` would |
| `report.py` | The Chinese report for the research lead, built from the run directories alone (`report.md`, `report.json`) |
| `prefetch.py` | Downloads the pinned data and models on a login node (compute nodes are offline) |
| `zenith.sbatch` | The Slurm job: one Zenith node, 8 GPUs, 3 runs per GPU |
| `stage.py` | At the start of a job: copies the data cache into node memory, many files at once (the project storage reads at about 67 MB/s per stream) |
| `monitor.py` | Runs on this machine: copies the session from the server every minute and shows how far it is (runs done, what each GPU runs, time left) |

## Sessions

- `hpc1` (run on 2026-12-05, job 42534966), 66 runs:
  - the server step of the first configurations;
  - the two controls of the step-length search;
  - the head rule;
  - the 12-04 study repeated.
- `hpc2`, 285 runs, all 12 simulated hours on the validation split:
  - the server-step grid 1 to 100 for every configuration on both tasks;
  - EuroSAT again with the head rule;
  - two more seeds over all steps for the configurations whose sensitivity to the step is the question.
- `hpc3`, 270 runs, one simulated day on the test split. It needs `--tuned-from <hpc2 root>`.
  - the main comparison: every configuration, five seeds, its selected step, EuroSAT with and without the head rule;
  - backbone satellites made scarcer;
  - the class held by forward-only satellites alone;
  - paired contrasts over seeds by the criterion of brief §10.3.
- `selfcheck` (job script only): the correctness checks on the real models for gate G0.

A session can run on several nodes at once: `sbatch --array=0-<n-1> --export=...,SHARDS=<n>`. Each node runs the
shard of the runs that `launch.py --shard i/n` assigns it, balanced by expected work. The shards write
`session.<i>of<n>.json`; the report and the monitor merge them.

## How a session runs

1. **Code and environment.** Commit locally, then copy a git bundle of the commit to the server
   (`git bundle create code.bundle HEAD main`, one file). The job clones the code from it into node memory.
   The Python environment is installed in node memory as well, from a folder of wheels on the project
   storage: one file per package, at the exact versions of the environment of 2026-12-04. On that storage
   every file lookup takes about 150 ms, so nothing with many small files is read from it during a job.
2. **Data.** Once per task, on the login node:
   `python experiments/sat/hpc/prefetch.py --cache-dir <cache> --tasks t1,t2`.
3. **Job.**
   ```
   sbatch --export=SESSION=hpc1,RUN=<root>,BUNDLE=<code.bundle> --time=03:00:00 --output=<logs>/%x-%j.out experiments/sat/hpc/zenith.sbatch
   ```
   Ask the research lead before a job of more than 4 GPU-hours. A whole node is 8 GPU-hours per hour.
4. **Following it.** On this machine, with the SSH master open:
   `python experiments/sat/hpc/monitor.py --remote <root> --local colab_results_feedback/<folder> --job <id>`.
   It copies the session here every minute and shows one screen of progress. The job log on the server shows a
   line when a run starts or ends and a status line every minute. Each run's
   own output, a line per round, is in `<root>/logs/<label>.log`.
5. **Results.** `<root>/report.md` is written at the end of the job. `report.py` (or `launch.py report`) rebuilds it
   at any time from the run directories. Copy the root back into `colab_results_feedback/` and update the milestone
   report from it.

Restarting a job with the same root reuses the completed runs. A directory left by an interrupted run is moved to
`_stale/` and that run starts again.

## What is guaranteed, and how it is checked

Each guarantee has a CPU test in `tests/sat/test_sat_hpc.py`.

- **An in-process run equals the command line.** Four tiny runs on two workers are compared with the same runs
  started from `python -m ho_fl.sat.cli train`, and their final parameters are bitwise identical. The runs include
  the text task, a fixed coefficient and the head rule.
- **Shared cache files are created by one run first.** Several runs read the same trace, the same prepared data of a
  task and the same partition of a split and seed. One run creates such a file before the others that need it
  start.
- **The server step follows the selection rule of the brief.** The rule is in section 10.2 of the brief, and runs
  that did not complete take no part.
- **A run that did not run is reported as "未运行".**
