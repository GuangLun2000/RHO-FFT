#!/usr/bin/env python
"""Many satellite training runs at once on one node: a few long-lived workers per GPU, each running one run after
another.

    python experiments/sat/hpc/launch.py plan   --session hpc1 [--gpus 8 --per-gpu 3] [--tuned-from <hpc1 root>]
    python experiments/sat/hpc/launch.py run    --session hpc1 --root <root> --cache-dir <cache> [--gpus 8] [--per-gpu 3]
                                                [--only label,label] [--tiny] [--tuned-from <hpc1 root>]
    python experiments/sat/hpc/launch.py report --session hpc1 --root <root> [--tuned-from <hpc1 root>]

Why it works this way (measured on Zenith on 2026-12-04, job 42521190): a run of the method study keeps one MI355X
busy for 2 to 4 minutes and uses a few GB of its 288, while a fresh Python process needed 3.5 to 5.5 minutes to
import the ROCm build of torch from the project storage. So the runs of a session do not each get a process: every
GPU gets ``--per-gpu`` worker processes (``hpc_worker.py``) that import torch once and then run one training run after
another in-process, exactly as ``python -m ho_fl.sat.cli train`` would (the same options, the same function, the same
files). Different runs go to different GPUs and several share one; nothing waits but for a free worker.

Rules the launcher keeps:

- A run's result does not depend on the worker or on what ran before it in the same process: every run loads its
  model with its own seed and all randomness comes from ``stable_seed`` (a CPU test compares an in-process run with
  the command line, bit for bit).
- Files that the first run of a kind creates and the others read (the trace, the prepared data of a task, the
  partition of a split and seed: ``Run.resources``) are created by one run before others that need them start; two
  processes writing one cache file at once could corrupt it.
- A run that completed under the same root is reused; a directory left by an interrupted attempt is moved to
  ``_stale/`` (kept and reported) and the run starts again.
- The longest runs start first, so the session ends with short runs filling the GPUs.
- A worker that dies takes its current run with it (reported as failed) and is replaced, at most three times per slot.

The job page shows a line whenever a run starts or ends and a status line every minute; each run's own output (a line
per round) goes to ``logs/<label>.log``. At the end the launcher writes ``session.json`` and the report
(``report.py``).
"""
import argparse
import json
import multiprocessing as mp
import os
import queue
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for path in (str(HERE), str(REPO)):
    if path not in sys.path:
        sys.path.insert(0, path)
import hpc_worker  # noqa: E402
import report as R  # noqa: E402
import sessions as S  # noqa: E402

FINISHED = ("COMPLETED", "DIVERGED")
RESTARTS = 3
STATUS_EVERY_S = 60.0
CONTENTION = 1.5   # how much slower a run is assumed to be next to others on its GPU, until runs have ended


def say(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def minutes(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}" if seconds >= 3600 else f"{seconds // 60}:{seconds % 60:02d}"


def steps_given(tuned_from, grids):
    """The selected steps of ``grids`` (a session): from a JSON file of them (``{"task|config": step}``, written where
    the grids were read once), or by reading the grids under the session root ``tuned_from`` (slow on the project
    storage: every file lookup costs about 150 ms)."""
    if str(tuned_from).endswith(".json"):
        return {tuple(key.split("|")): value for key, value in json.loads(Path(tuned_from).read_text()).items()}
    return R.steps_from(tuned_from, grids)


def build_session(name, tuned_from=None):
    if name == "hpc3":
        if tuned_from is None:
            raise SystemExit("hpc3 takes its server steps from hpc2: give --tuned-from <root of the hpc2 session>")
        return S.hpc3(R.steps_from(tuned_from, S.hpc2()))
    if name == "hpc6":
        if tuned_from is None:
            raise SystemExit("hpc6 takes its server steps from hpc2: give --tuned-from <root of the hpc2 session>")
        return S.hpc6(R.steps_from(tuned_from, S.hpc2()))
    if name == "e3":
        if tuned_from is None:
            raise SystemExit("e3 takes the revised method's server step from hpc2: give --tuned-from <root of the hpc2 session>")
        return S.e3(R.steps_from(tuned_from, S.hpc2())["t2", "revised"])
    if name == "hpc10":
        if tuned_from is None:
            raise SystemExit("hpc10 takes its server steps from hpc2 and hpc4: give --tuned-from <hpc2 root>+<hpc4 root>")
        roots = str(tuned_from).split("+")
        return S.hpc10({**R.steps_from(roots[0], S.hpc2()), **R.steps_from(roots[1], S.hpc4())})
    if name == "e3r":
        if tuned_from is None:
            raise SystemExit("e3r takes the revised method's server step from hpc4: give --tuned-from <root of the hpc4 session>")
        return S.e3r(R.steps_from(tuned_from, S.hpc4())["t3", "revised+hr"])
    if name == "hpc9":
        if tuned_from is None:
            raise SystemExit("hpc9 takes its server steps from hpc4: give --tuned-from <root of the hpc4 session>")
        return S.hpc9(R.steps_from(tuned_from, S.hpc4()))
    if name == "hpc8":
        if tuned_from is None:
            raise SystemExit("hpc8 takes its server steps from hpc4: give --tuned-from <root of the hpc4 session>")
        return S.hpc8(R.steps_from(tuned_from, S.hpc4()))
    if name == "hpc25":
        if not tuned_from:
            raise SystemExit("hpc25 takes its server steps from hpc24: give --tuned-from <root of the hpc24 session>")
        return S.hpc25(R.steps_from(tuned_from, S.hpc24()))
    if name == "hpc27":
        if not tuned_from:
            raise SystemExit("hpc27 takes its server steps from hpc26: give --tuned-from <root of the hpc26 session>")
        return S.hpc27(R.steps_from(tuned_from, S.hpc26()))
    if name == "hpc29":
        if not tuned_from:
            raise SystemExit("hpc29 takes its server steps from hpc28: give --tuned-from <root of the hpc28 session>")
        return S.hpc29(R.steps_from(tuned_from, S.hpc28()))
    if name == "hpc30":
        if not tuned_from or str(tuned_from).count("+") != 2:
            raise SystemExit("hpc30 takes its server steps from hpc2, hpc4 and hpc26: give --tuned-from <hpc2 root>+<hpc4 root>+<hpc26 root>")
        roots = str(tuned_from).split("+")
        return S.hpc30({**R.steps_from(roots[0], S.hpc2()), **R.steps_from(roots[1], S.hpc4()), **R.steps_from(roots[2], S.hpc26())})
    if name == "hpc31":
        if not tuned_from or str(tuned_from).count("+") != 1:
            raise SystemExit("hpc31 takes its server steps from hpc26 and hpc28: give --tuned-from <hpc26 root>+<hpc28 root>")
        roots = str(tuned_from).split("+")
        return S.hpc31({**R.steps_from(roots[0], S.hpc26()), **R.steps_from(roots[1], S.hpc28())})
    if name == "hpc32":
        if not tuned_from or str(tuned_from).count("+") != 1:
            raise SystemExit("hpc32 takes its server steps from hpc26 and hpc28: give --tuned-from <hpc26 root>+<hpc28 root>")
        roots = str(tuned_from).split("+")
        return S.hpc32({**R.steps_from(roots[0], S.hpc26()), **R.steps_from(roots[1], S.hpc28())})
    if name == "hpc33":
        if not tuned_from or str(tuned_from).count("+") != 2:
            raise SystemExit("hpc33 takes its server steps from hpc2, hpc4 and hpc26: give --tuned-from <hpc2 root>+<hpc4 root>+<hpc26 root>")
        roots = str(tuned_from).split("+")
        return S.hpc33({**R.steps_from(roots[0], S.hpc2()), **R.steps_from(roots[1], S.hpc4()), **R.steps_from(roots[2], S.hpc26())})
    if name == "hpc34":
        if not tuned_from or str(tuned_from).count("+") != 3:
            raise SystemExit("hpc34 takes its server steps from hpc2, hpc26, hpc28 and hpc32: give --tuned-from <hpc2>+<hpc26>+<hpc28>+<hpc32 root>")
        roots = str(tuned_from).split("+")
        method, baselines = R.steps_from(roots[1], S.hpc26()), R.steps_from(roots[2], S.hpc28())
        return S.hpc34({**R.steps_from(roots[0], S.hpc2()), **method, **baselines,
                        **R.steps_from(roots[3], S.hpc32({**method, **baselines}))})
    if name == "hpc35":
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit("hpc35 takes its server steps from hpc26: give --tuned-from <hpc26 root>")
        return S.hpc35(R.steps_from(tuned_from, S.hpc26()))
    if name == "hpc36":
        if not tuned_from or str(tuned_from).count("+") != 2:
            raise SystemExit("hpc36 takes its server steps from hpc4, hpc26 and hpc28: give --tuned-from <hpc4 root>+<hpc26 root>+<hpc28 root>")
        roots = str(tuned_from).split("+")
        return S.hpc36({**R.steps_from(roots[0], S.hpc4()), **R.steps_from(roots[1], S.hpc26()), **R.steps_from(roots[2], S.hpc28())})
    if name == "hpc37":
        if not tuned_from or str(tuned_from).count("+") != 4:
            raise SystemExit("hpc37 takes its server steps from hpc2, hpc4, hpc26, hpc28 and hpc32: give --tuned-from <hpc2>+<hpc4>+<hpc26>+<hpc28>+<hpc32 root>")
        roots = str(tuned_from).split("+")
        method, baselines = R.steps_from(roots[2], S.hpc26()), R.steps_from(roots[3], S.hpc28())
        return S.hpc37({**R.steps_from(roots[0], S.hpc2()), **R.steps_from(roots[1], S.hpc4()), **method, **baselines,
                        **R.steps_from(roots[4], S.hpc32({**method, **baselines}))})
    if name == "hpc38":
        if not tuned_from or str(tuned_from).count("+") != 4:
            raise SystemExit("hpc38 reads the grids of hpc2, hpc4, hpc26, hpc28 and hpc32: give --tuned-from <hpc2>+<hpc4>+<hpc26>+<hpc28>+<hpc32 root>")
        roots = str(tuned_from).split("+")
        return S.hpc38(R.steps_of_five(roots), R.steps_of_five(roots, "day"))
    if name == "hpc39":
        if not tuned_from or str(tuned_from).count("+") != 1:
            raise SystemExit("hpc39 takes its server steps from hpc2 and hpc28: give --tuned-from <hpc2 root>+<hpc28 root>")
        roots = str(tuned_from).split("+")
        return S.hpc39({**R.steps_from(roots[0], S.hpc2()), **R.steps_from(roots[1], S.hpc28())})
    if name == "hpc40":
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit("hpc40 takes its server steps from hpc26: give --tuned-from <hpc26 root>")
        return S.hpc40(R.steps_from(tuned_from, S.hpc26()))
    if name == "hpc41":
        if not tuned_from or str(tuned_from).count("+") != 3:
            raise SystemExit("hpc41 takes its server steps from hpc2, hpc26, hpc28 and hpc32: give --tuned-from <hpc2>+<hpc26>+<hpc28>+<hpc32 root>")
        roots = str(tuned_from).split("+")
        method, baselines = R.steps_from(roots[1], S.hpc26()), R.steps_from(roots[2], S.hpc28())
        return S.hpc41({**R.steps_from(roots[0], S.hpc2()), **method, **baselines, **R.steps_from(roots[3], S.hpc32({**method, **baselines}))})
    if name == "hpc42":
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit("hpc42 takes its server steps from hpc26: give --tuned-from <hpc26 root>")
        return S.hpc42(R.steps_from(tuned_from, S.hpc26()))
    if name == "hpc43":
        if not tuned_from or str(tuned_from).count("+") != 1:
            raise SystemExit("hpc43 takes its server steps from hpc26 and hpc42: give --tuned-from <hpc26 root>+<hpc42 root>")
        roots = str(tuned_from).split("+")
        method = R.steps_from(roots[0], S.hpc26())
        return S.hpc43({**method, **R.steps_from(roots[1], S.hpc42(method))})
    if name == "hpc44":
        if not tuned_from or str(tuned_from).count("+") != 4:
            raise SystemExit("hpc44 reads the steps of hpc2, hpc4, hpc26, hpc28 and hpc32: give --tuned-from <hpc2>+<hpc4>+<hpc26>+<hpc28>+<hpc32 root>")
        return S.hpc44(R.steps_of_five(str(tuned_from).split("+")))
    if name == "hpc45":
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit("hpc45 takes its server steps from hpc26: give --tuned-from <hpc26 root>")
        return S.hpc45(R.steps_from(tuned_from, S.hpc26()))
    if name == "hpc46":
        if not tuned_from or str(tuned_from).count("+") != 4:
            raise SystemExit("hpc46 reads the grids of hpc2, hpc4, hpc26, hpc28 and hpc32: give --tuned-from <hpc2>+<hpc4>+<hpc26>+<hpc28>+<hpc32 root>")
        roots = str(tuned_from).split("+")
        return S.hpc46(R.steps_of_five(roots), R.steps_of_five(roots, "day"))
    if name == "hpc47":
        if not tuned_from or str(tuned_from).count("+") != 4:
            raise SystemExit("hpc47 reads the grids of hpc2, hpc4, hpc26, hpc28 and hpc32: give --tuned-from <hpc2>+<hpc4>+<hpc26>+<hpc28>+<hpc32 root>")
        return S.hpc47(R.steps_of_five(str(tuned_from).split("+")))
    if name == "hpc48":
        if not tuned_from or str(tuned_from).count("+") != 5:
            raise SystemExit("hpc48 reads the grids of hpc2, hpc4, hpc26, hpc28, hpc32 and hpc47: give --tuned-from <hpc2>+<hpc4>+<hpc26>+<hpc28>+<hpc32>+<hpc47 root>")
        roots = str(tuned_from).split("+")
        return S.hpc48(*R.continued_steps(roots[:5], roots[5]))
    if name == "hpc50":
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit("hpc50 takes its server steps from hpc49: give --tuned-from <root of the hpc49 session>")
        grids = S.hpc49()
        top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in grids.tunings}
        return S.hpc50(R.steps_from(tuned_from, grids), top)
    if name == "hpc56":
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit("hpc56 reads the grids of hpc2, hpc4, hpc26, hpc28 and hpc32: give --tuned-from <runs root>, or a JSON "
                             "file of their selections ({\"task|config\": step}; reading the grids on the project storage takes minutes)")
        if str(tuned_from).endswith(".json"):
            return S.hpc56({tuple(key.split("|")): value for key, value in json.loads(Path(tuned_from).read_text()).items()})
        root = Path(tuned_from)
        return S.hpc56(R.steps_of_five([str(root / name) for name in ("hpc2", "hpc4", "hpc26", "hpc28", "hpc32")]))
    if name in ("hpc55", "hpc60"):
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit(f"{name} takes its server steps from hpc54: give --tuned-from <root of the hpc54 session>, or a JSON file of its selections")
        grids = S.hpc54()
        top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in grids.tunings}
        return S.SESSIONS[name](steps_given(tuned_from, grids), top)
    if name == "hpc58":
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit("hpc58 takes its server steps from hpc57: give --tuned-from <root of the hpc57 session>, or a JSON file of its selections")
        grids = S.hpc57()
        top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in grids.tunings}
        return S.hpc58(steps_given(tuned_from, grids), top)
    if name == "hpc67":
        if not tuned_from or not str(tuned_from).endswith(".json"):
            raise SystemExit("hpc67 takes the steps of the configurations to test from a JSON file ({\"<task>|<test configuration>[+wu]\": step}; "
                             "+wu: with the server-step warm-up)")
        given = {tuple(key.split("|")): value for key, value in json.loads(Path(tuned_from).read_text()).items()}
        return S.hpc67({key: value for key, value in given.items() if not key[1].endswith("+wu")},
                       warm={(task, config[:-3]): value for (task, config), value in given.items() if config.endswith("+wu")})
    if name == "hpc65":
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit("hpc65 takes its server steps from hpc64: give --tuned-from <root of the hpc64 session>, or a JSON file of its selections")
        grids = S.hpc64()
        top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in grids.tunings}
        return S.hpc65(steps_given(tuned_from, grids), top)
    if name == "hpc63":
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit("hpc63 takes its server steps from hpc62: give --tuned-from <root of the hpc62 session>, or a JSON file of its selections")
        grids = S.hpc62()
        top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in grids.tunings}
        return S.hpc63(steps_given(tuned_from, grids), top)
    if name in ("hpc69", "hpc71"):
        grids = {"hpc69": S.hpc68, "hpc71": S.hpc70}[name]()
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit(f"{name} takes its server steps from {grids.name}: give --tuned-from <root of the {grids.name} session>, or a JSON file of its selections")
        top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in grids.tunings}
        return S.SESSIONS[name](steps_given(tuned_from, grids), top)
    if name in ("hpc72", "hpc73", "hpc74", "hpc75", "hpc76", "hpc77", "hpc78", "hpc79", "hpc80"):
        if not tuned_from or not str(tuned_from).endswith(".json"):
            raise SystemExit(f"{name} takes the main comparison's steps from a JSON file ({{\"task|config[+hr]\": step}})")
        return S.SESSIONS[name]({tuple(key.split("|")): value for key, value in json.loads(Path(tuned_from).read_text()).items()})
    if name in ("hpc53", "hpc59"):
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit(f"{name} takes its server steps from hpc52: give --tuned-from <root of the hpc52 session>, or a JSON file of its selections")
        grids = S.hpc52()
        top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in grids.tunings}
        return S.SESSIONS[name](steps_given(tuned_from, grids), top)
    if name == "hpc51":
        if not tuned_from or "+" in str(tuned_from):
            raise SystemExit("hpc51 reads the grids of hpc2, hpc4, hpc26, hpc28 and hpc32 and the seed-42 runs of the original baselines: "
                             "give --tuned-from <the runs root that holds every session>")
        root = Path(tuned_from)
        roots = [str(root / session) for session in ("hpc2", "hpc4", "hpc26", "hpc28", "hpc32")]
        return S.hpc51(R.steps_of_five(roots), R.steps_of_five(roots, "day"), R.steps_of_runs(root, S.table_b_sources()))
    if name == "hpc23":
        if tuned_from is None:
            raise SystemExit("hpc23 takes its server steps from hpc4 and hpc13: give --tuned-from <hpc4 root>+<hpc13 root>")
        roots = str(tuned_from).split("+")
        return S.hpc23({**R.steps_from(roots[0], S.hpc4()), **R.steps_from(roots[1], S.hpc13())})
    if name == "hpc21":
        if tuned_from is None:
            raise SystemExit("hpc21 takes the revised method's server steps from hpc4: give --tuned-from <root of the hpc4 session>")
        return S.hpc21(R.steps_from(tuned_from, S.hpc4()))
    if name == "hpc20":
        if tuned_from is None:
            raise SystemExit("hpc20 takes its server steps from hpc19: give --tuned-from <root of the hpc19 session>")
        return S.hpc20(R.steps_from(tuned_from, S.hpc19()))
    if name == "hpc18":
        if tuned_from is None:
            raise SystemExit("hpc18 takes the static version's server steps from hpc4: give --tuned-from <root of the hpc4 session>")
        return S.hpc18(R.steps_from(tuned_from, S.hpc4()))
    if name == "hpc17":
        if tuned_from is None:
            raise SystemExit("hpc17 takes the revised method's server step from hpc4: give --tuned-from <root of the hpc4 session>")
        return S.hpc17(R.steps_from(tuned_from, S.hpc4()))
    if name == "hpc16":
        if tuned_from is None:
            raise SystemExit("hpc16 takes its server steps from hpc15: give --tuned-from <root of the hpc15 session>")
        return S.hpc16(R.steps_from(tuned_from, S.hpc15()))
    if name == "hpc14":
        if tuned_from is None:
            raise SystemExit("hpc14 takes its server steps from hpc13: give --tuned-from <root of the hpc13 session>")
        return S.hpc14(R.steps_from(tuned_from, S.hpc13()))
    if name == "hpc11":
        if tuned_from is None:
            raise SystemExit("hpc11 takes the revised method's server step from hpc4: give --tuned-from <root of the hpc4 session>")
        return S.hpc11(R.steps_from(tuned_from, S.hpc4()))
    if name == "hpc12":
        if tuned_from is None:
            raise SystemExit("hpc12 takes its server steps from hpc11 (built with hpc4's): give --tuned-from <hpc4 root>+<hpc11 root>")
        roots = str(tuned_from).split("+")
        return S.hpc12(R.steps_from(roots[1], S.hpc11(R.steps_from(roots[0], S.hpc4()))))
    if name == "hpc5":
        if tuned_from is None:
            raise SystemExit("hpc5 takes its server steps from hpc2 and hpc4: give --tuned-from <hpc2 root>+<hpc4 root>")
        roots = str(tuned_from).split("+")
        steps = {**R.steps_from(roots[0], S.hpc2()), **R.steps_from(roots[1], S.hpc4())}
        return S.hpc5(steps)
    return S.SESSIONS[name]()


def argv_for(run, output, base):
    """The command-line options of ``python -m ho_fl.sat.cli train`` for ``run`` (``base``: cache, device, assets)."""
    fields = {**run.fields(), **base, "output": str(output)}
    argv = []
    for key, value in fields.items():
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            argv.append(f"--{flag}" if value else f"--no-{flag}")
        elif isinstance(value, (dict, list)):
            argv += [f"--{flag}", json.dumps(value, sort_keys=True)]
        else:
            argv += [f"--{flag}", str(value)]
    return argv


def default_gpus():
    for name in ("SLURM_GPUS_ON_NODE",):
        if os.environ.get(name, "").isdigit():
            return int(os.environ[name])
    for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if os.environ.get(name):
            return len([part for part in os.environ[name].split(",") if part.strip()])
    return 1


def git_commit():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip())
        return head + ("-dirty" if dirty else "") if head else None
    except (OSError, subprocess.SubprocessError):
        return None


class Resources:
    """Which shared files exist (``ready``) and which run is creating one (``holder``)."""

    def __init__(self):
        self.ready, self.holder = set(), {}

    def free(self, run):
        return all(name in self.ready or name not in self.holder for name in run.resources())

    def take(self, run):
        for name in run.resources():
            if name not in self.ready:
                self.holder[name] = run.label

    def created(self, run):
        for name in run.resources():
            self.ready.add(name)
            self.holder.pop(name, None)

    def release(self, label):
        for name in [name for name, holder in self.holder.items() if holder == label]:
            del self.holder[name]


def existing_resources(run, cfg):
    """The shared files of ``run`` (``Run.resources``) that are already in the cache: nobody has to create them.
    The paths are those of ``ho_fl.sat.datasets.data_dir`` and ``load_humaid_tokens``, written out here because
    importing that module imports torch, which takes minutes on the project storage (the tests compare them)."""
    cache, spec = Path(cfg.cache_dir), cfg.spec

    def data_dir(root, dataset, tiny=False):
        return Path(root) / "sat" / "data" / (dataset + ("-tiny" if tiny else ""))

    if spec.kind == "text":
        prepared = [data_dir(cache, "humaid", cfg.tiny) / "data.json",
                    cache / "sat" / "tokens" / f"humaid{'-tiny' if cfg.tiny else ''}-{spec.model}-len{spec.max_length}.json"]
    else:
        prepared = [data_dir(cache, "eurosat" if cfg.tiny else spec.dataset, cfg.tiny) / "meta.json"]
    files = dict(zip(run.resources(), ([Path(cfg.trace_dir) / "meta.json"], prepared, [Path(cfg.manifest_path)])))
    return {name for name, paths in files.items() if all(path.exists() for path in paths)}


def plan(session, gpus, per_gpu):
    total = sum(run.expected_minutes() for run in session.runs)
    say(f"session {session.name}: {session.title}")
    for run in sorted(session.runs, key=lambda run: (-run.expected_minutes(), run.label)):
        print(f"  {run.label:44s} {run.expected_minutes():6.1f} min   {run.describe()}")
    slots = max(1, gpus * per_gpu)
    longest = max(run.expected_minutes() for run in session.runs) * CONTENTION
    wall = max(longest, total * CONTENTION / slots)
    say(f"{len(session.runs)} runs, {total / 60:.1f} hours if each ran alone on a GPU; on {gpus} GPU(s) with {per_gpu} runs each "
        f"about {wall:.0f} minutes, {wall / 60 * gpus:.1f} GPU-hours (an estimate: {CONTENTION:g}x slower next to other runs)")


def shard_runs(runs, index, count):
    """The runs of shard ``index`` of ``count``: the longest first, each to the shard with the least expected work so
    far (ties to the lower index). Deterministic, so every shard computes the same split on its own."""
    loads, chosen = [0.0] * count, []
    for run in sorted(runs, key=lambda run: (-run.expected_minutes(), run.label)):
        target = min(range(count), key=lambda shard: (loads[shard], shard))
        loads[target] += run.expected_minutes()
        if target == index:
            chosen.append(run)
    return [run for run in runs if run in chosen]


def parse_shard(text):
    if not text:
        return None
    index, _, count = text.partition("/")
    index, count = int(index), int(count)
    if not 0 <= index < count:
        raise SystemExit(f"--shard {text}: the index must lie in 0..{count - 1}")
    return index, count


def launch(args, session):
    root = args.root.resolve()
    for name in ("runs", "logs"):
        (root / name).mkdir(parents=True, exist_ok=True)
    runs = [run for run in session.runs if not args.only or run.label in args.only]
    unknown = sorted(set(args.only or ()) - {run.label for run in session.runs})
    if unknown:
        raise SystemExit(f"not runs of {session.name}: {', '.join(unknown)}")
    shard = parse_shard(getattr(args, "shard", None))
    if shard:
        runs = shard_runs(runs, *shard)
    device = "cpu" if args.tiny else args.device
    if args.tiny:
        sys.path.insert(0, str(REPO))
        from ho_fl.sat.testing import build_tiny_assets
        assets = build_tiny_assets(root / "_tiny")
        base = lambda task: {**assets[task], "device": "cpu"}   # noqa: E731
    else:
        base = lambda task: {"cache_dir": str(args.cache_dir.resolve()), "device": device}   # noqa: E731
    # Every configuration is checked before anything starts (pure: nothing is loaded).
    from ho_fl.sat.config import parse_sat_config
    argvs, existing = {}, set()
    for run in runs:
        argvs[run.label] = argv_for(run, root / "runs" / run.label, base(run.task))
        existing |= existing_resources(run, parse_sat_config(argvs[run.label]))
    gpus = 1 if device == "cpu" else args.gpus
    record = {"session": session.name, "title": session.title, "root": str(root), "commit": git_commit(), "gpus": gpus, "per_gpu": args.per_gpu,
              "device": device, "tiny": args.tiny, "started_at": stamp(), "finished_at": None, "workers": {}, "runs": {}, "reused": [], "stale": [],
              "tails": {}, "environment": {}, "slots": args.per_gpu * (1 if device == "cpu" else args.gpus), "running": {},
              # What a monitor needs to show progress without the session lists: every run, its rounds and expected minutes.
              "plan": [{"label": run.label, "task": run.task, "rounds": int(round(run.hours * 6)), "expected_minutes": run.expected_minutes(),
                        "what": run.describe()} for run in runs]}
    resources, todo = Resources(), []
    resources.ready |= existing
    for run in runs:
        output = root / "runs" / run.label
        summary = R.read_json(output / "summary.json") or {}
        if summary.get("status") in FINISHED:
            record["reused"].append(run.label)
            resources.created(run)
            continue
        if output.exists() and any(output.iterdir()):
            stale = root / "_stale" / f"{run.label}-{time.strftime('%Y%m%dT%H%M%S')}"
            stale.parent.mkdir(exist_ok=True)
            shutil.move(str(output), str(stale))
            record["stale"].append(str(stale.relative_to(root)))
        todo.append(run)
    todo.sort(key=lambda run: (-run.expected_minutes(), run.label))
    expected = {run.label: run.expected_minutes() for run in todo}
    say(f"session {session.name}: {len(todo)} runs to do, {len(record['reused'])} reused, {len(record['stale'])} interrupted earlier (kept in _stale/); "
        f"{gpus} GPU(s) x {args.per_gpu} workers on {device}; root {root}")

    record_name = f"session.{shard[0]}of{shard[1]}.json" if shard else "session.json"
    record["shard"] = list(shard) if shard else None

    def save():
        (root / record_name).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    started = time.perf_counter()

    def stop(signum, frame):   # Slurm ends the job: leave a record that says so
        record["finished_at"], record["stopped"] = stamp(), signal.Signals(signum).name
        record["wall_s"] = time.perf_counter() - started
        save()
        raise SystemExit(128 + signum)

    previous_handler = signal.signal(signal.SIGTERM, stop)
    save()
    context = mp.get_context("spawn")
    outbox = context.Queue()
    slots = [gpu for _ in range(args.per_gpu) for gpu in range(gpus)]   # slot -> GPU, spread over the GPUs first
    workers, restarts = {}, {slot: 0 for slot in range(len(slots))}

    def start(slot):
        inbox = context.Queue()
        process = context.Process(target=hpc_worker.serve, args=(slot, slots[slot], device, args.threads, inbox, outbox), daemon=True)
        process.start()
        workers[slot] = {"process": process, "inbox": inbox, "ready": False, "busy": None, "since": None}

    if todo:
        for slot in range(len(slots)):
            start(slot)
    running, done, ratios, last_status = {}, [], [], time.perf_counter()
    by_label = {run.label: run for run in todo}

    def finish(label, meta):
        if label in done:   # reported by the worker and found dead with it: once is enough
            return
        run = by_label[label]
        running.pop(label, None)
        record["running"].pop(label, None)
        resources.release(label)
        if (root / "runs" / label / "config.json").exists():
            resources.created(run)
        record["runs"][label] = {key: meta.get(key) for key in ("status", "error", "wall_s", "started_at", "finished_at", "worker", "gpu")}
        if meta.get("status") in FINISHED:
            ratios.append(meta["wall_s"] / 60 / max(expected[label], 1e-6))
        else:
            log = root / "logs" / f"{label}.log"
            record["tails"][label] = log.read_text(errors="replace").splitlines()[-15:] if log.exists() else []
        done.append(label)
        summary = R.read_json(root / "runs" / label / "summary.json") or {}
        accuracy = (summary.get("last_evaluation") or {}).get("accuracy")
        say(f"END   {label}: {meta.get('status')}" + (f", accuracy {100 * accuracy:.2f}%" if accuracy is not None else "")
            + f", {minutes(meta.get('wall_s') or 0)} on GPU {meta.get('gpu')} ({len(done)}/{len(by_label)} done)")
        save()

    def handle(message):
        if message[0] == "hello":
            _, slot, info = message
            if slot in workers:
                workers[slot]["ready"] = True
            record["workers"][str(slot)] = info
            record["environment"] = record["environment"] or {"torch": info["torch"], "gpu": info["device_name"], "hip": info["hip"], "cuda": info["cuda"]}
            if len(record["workers"]) == len(slots):
                say(f"all {len(slots)} workers ready; importing torch took {statistics.median(w['import_s'] for w in record['workers'].values()):.0f} s (median); "
                    f"torch {info['torch']}, {info['device_name']}")
        elif message[0] == "done":
            _, slot, label, meta = message
            if slot in workers:
                workers[slot]["busy"] = None
            finish(label, meta)

    def drain():
        while True:
            try:
                handle(outbox.get_nowait())
            except queue.Empty:
                return

    while todo or running:
        drain()   # what the workers said comes first: a run that ended is not mistaken for one lost with its worker
        for slot, worker in list(workers.items()):
            if not worker["process"].is_alive():   # a worker died: its run failed with it
                label = worker["busy"]
                if label:
                    finish(label, {"status": "FAILED", "error": f"worker process exited with code {worker['process'].exitcode}", "wall_s": time.perf_counter() - worker["since"],
                                   "worker": slot, "gpu": slots[slot]})
                del workers[slot]
                if restarts[slot] < RESTARTS and (todo or running):
                    restarts[slot] += 1
                    say(f"worker {slot} on GPU {slots[slot]} exited (code {worker['process'].exitcode}); starting it again ({restarts[slot]}/{RESTARTS})")
                    start(slot)
        if not workers:
            say("no worker is left: the remaining runs are not started")
            break
        for label in list(running):   # a run that has written its configuration has created the shared files it needed
            if (root / "runs" / label / "config.json").exists():
                resources.created(by_label[label])
        for slot, worker in workers.items():
            if worker["ready"] and worker["busy"] is None:
                run = next((run for run in todo if resources.free(run)), None)
                if run is None:
                    break
                todo.remove(run)
                resources.take(run)
                worker["busy"], worker["since"] = run.label, time.perf_counter()
                running[run.label] = slot
                worker["inbox"].put((run.label, argvs[run.label], str(root / "runs" / run.label), str(root / "logs" / f"{run.label}.log")))
                record["running"][run.label] = {"gpu": slots[slot], "worker": slot, "started_at": stamp(), "node": shard[0] if shard else 0}
                save()
                say(f"START {run.label} on GPU {slots[slot]} (worker {slot}): {run.describe()}")
        try:
            handle(outbox.get(timeout=5))
        except queue.Empty:
            pass
        if time.perf_counter() - last_status >= STATUS_EVERY_S:
            last_status = time.perf_counter()
            factor = statistics.median(ratios) if ratios else CONTENTION
            left = sum(expected[label] for label in [run.label for run in todo]) + sum(
                max(0.0, expected[label] - (time.perf_counter() - workers[slot]["since"]) / 60 / factor) for label, slot in running.items() if slot in workers)
            eta = left * factor / max(1, len(workers))
            say(f"STATUS {len(done)}/{len(by_label)} done, {len(running)} running, {len(todo)} queued; "
                f"{minutes(time.perf_counter() - started)} elapsed, about {minutes(60 * eta)} left")
    for worker in workers.values():
        worker["inbox"].put(None)
    for worker in workers.values():
        worker["process"].join(timeout=60)
        if worker["process"].is_alive():
            worker["process"].terminate()
    record["finished_at"], record["wall_s"] = stamp(), time.perf_counter() - started
    save()
    signal.signal(signal.SIGTERM, previous_handler)
    failed = [label for label in done if record["runs"][label]["status"] not in FINISHED]
    say(f"session {session.name} over in {minutes(record['wall_s'])}: {len(done) - len(failed)} finished, {len(failed)} failed"
        + (f" ({', '.join(failed)})" if failed else "") + f", {len(todo)} not started")
    return 1 if failed or todo else 0


def write_report(session, root, previous_root=None):
    """The shards of a session each write the report when they end; each file is written aside and renamed into place,
    so two shards that end together leave the later report whole instead of an interleaving of both (hpc53)."""
    data = R.collect(session, root, previous_root)
    text = R.render(data)
    for name, content in (("report.md", text + "\n"), ("report.json", json.dumps(data, indent=1, ensure_ascii=False, default=str) + "\n")):
        aside = root / f".{name}.{os.getpid()}"
        aside.write_text(content, encoding="utf-8")
        os.replace(aside, root / name)
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("plan", "run", "report"))
    parser.add_argument("--session", required=True, choices=sorted(S.SESSIONS))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=REPO / "cache")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpus", type=int, default=default_gpus())
    parser.add_argument("--per-gpu", type=int, default=3, help="worker processes per GPU: runs that share one GPU at a time")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads of one worker")
    parser.add_argument("--only", type=lambda text: [part for part in text.split(",") if part], help="comma-separated run labels")
    parser.add_argument("--shard", help="i/n: run only shard i of n of the session (one node each; the shards split the runs by expected work)")
    parser.add_argument("--tiny", action="store_true", help="CPU dry run on the synthetic assets of ho_fl.sat.testing")
    parser.add_argument("--tuned-from", type=Path, help="hpc3: root of the hpc2 session; hpc5: <hpc2 root>+<hpc4 root>")
    parser.add_argument("--previous-root", type=Path, help="root of the earlier session whose runs this one repeats (the report compares them)")
    args = parser.parse_args(argv)
    session = build_session(args.session, args.tuned_from)
    if args.command == "plan":
        plan(session, args.gpus, args.per_gpu)
        return 0
    if args.root is None:
        parser.error("--root is required")
    code = launch(args, session) if args.command == "run" else 0
    print(write_report(session, args.root.resolve(), args.previous_root), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
