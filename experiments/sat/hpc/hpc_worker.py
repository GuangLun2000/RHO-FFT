"""A worker process of the launcher: it imports torch once and then runs one training run after another, in-process.

A job is ``(label, argv, output directory, log file)``: ``argv`` are the options of ``python -m ho_fl.sat.cli
train``, so the run is configured exactly as on the command line (``parse_sat_config``) and executed by the same
function (``ho_fl.sat.engine.run``). The run's output (a line per round) goes to its log file; what the worker
learnt about the run goes to ``run_meta.json`` next to the engine's files and back to the launcher.

This module is separate from ``launch.py`` so that a worker started with the "spawn" method imports it by name.
"""
import contextlib
import gc
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def iso(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds")


def serve(slot, gpu, device, threads, inbox, outbox):
    """Run the jobs of ``inbox`` until it hands over ``None``; report on ``outbox``."""
    if device == "cuda":
        # Before torch is imported: the process sees one GPU, which is then "cuda" (device 0) for the run.
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"] = str(gpu)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(threads)
    # MIOpen (ROCm) keeps its kernel databases in SQLite files; two dozen processes writing one of them at once can
    # fail with a locked database. Every worker gets its own copy; it fills once per worker.
    for name in ("MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR"):
        if os.environ.get(name):
            os.environ[name] = os.path.join(os.environ[name], f"worker{slot}")
            os.makedirs(os.environ[name], exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("PYTHONUTF8", "1")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    started = time.perf_counter()
    import torch

    from ho_fl.io import write_json
    from ho_fl.sat.config import parse_sat_config
    from ho_fl.sat.engine import run

    cuda = device == "cuda" and torch.cuda.is_available()
    outbox.put(("hello", slot, {"slot": slot, "gpu": gpu, "pid": os.getpid(), "import_s": time.perf_counter() - started,
                                "torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "cuda": torch.version.cuda,
                                "device_name": torch.cuda.get_device_name(0) if cuda else "cpu"}))
    while True:
        job = inbox.get()
        if job is None:
            return
        label, argv, output, log = job
        begun, clock = time.time(), time.perf_counter()
        status, error = "FAILED", None
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8", buffering=1) as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            try:
                status = run(parse_sat_config(argv))["status"]
            except Exception as exc:  # noqa: BLE001 - a failed run is reported; the worker goes on with the next one
                traceback.print_exc()
                error = repr(exc)
        meta = {"label": label, "command": [sys.executable, "-m", "ho_fl.sat.cli", "train", *argv], "status": status, "error": error,
                "returncode": 0 if status in ("COMPLETED", "DIVERGED") else 1, "wall_s": time.perf_counter() - clock,
                "started_at": iso(begun), "finished_at": iso(time.time()), "worker": slot, "gpu": gpu, "in_process": True}
        Path(output).mkdir(parents=True, exist_ok=True)
        write_json(Path(output) / "run_meta.json", meta)
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        outbox.put(("done", slot, label, meta))
