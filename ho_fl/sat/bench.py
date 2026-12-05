"""Cost of one participation of every kind the compared methods ask of a satellite: wall time, peak GPU memory and
floating-point operations, measured on the device that runs them.

    python -m ho_fl.sat.bench --task t3 --output <dir> [--device cuda] [--cache-dir cache] [--repetitions 30]

The other options are those of a run (``parse_sat_config``): the run's model, data and partition are loaded (seed
42 unless given), and a satellite trains from the initial model through the functions a run uses
(``client.train_participation``, ``client.probe_step``), on its own batches; every operation and repetition starts
from the same batches. What a participation computes depends on the method and on the class and memory state of the
satellite; these operations cover all of them (``operation_of`` maps a participation of a run's ledger to one):

    fo:c       E local steps, backpropagation through the blocks at and above cut c, the blocks below untouched
               (c = 0: every block, a backbone satellite in every method; a GPU satellite of our method at the cut
               its memory allows)
    hybrid:c   the same and, per step, q forward passes through the blocks below c along random directions (the
               zeroth-order part of HO-FL, of the brief's full method and of the static version without the search)
    zo         cut at the model depth with the zeroth-order part: forward passes only, q directions per step
               (per-node hybrid and zeroth-order flooding; the head of a vision task is still trained)
    head       cut at the model depth without it: one forward pass per step and the head trained (our method's
               inference-chip satellites; the text task has no head, which leaves the forward pass)
    probe      the step-length search: the loss at three points along the previous update on the E batches of the
               participation (forward passes only)
    infer      one forward pass of one batch without gradients: the unit of the forward-equivalent cost model

For each operation: the wall time of a whole participation (median and quartiles of the repetitions after the
warm-ups, the device synchronised before and after each), the memory it adds to what is already on the device (peak
of ``torch.cuda.max_memory_allocated`` minus the allocation before it, measured after emptying the cache, in a pass
of its own so that the timed passes do not pay for allocations), and the floating-point operations of one
participation counted by ``torch.utils.flop_counter.FlopCounterMode`` (matrix products, convolutions, attention),
next to the forward-equivalents of ``ho_fl.costs`` that the simulated clock uses. A satellite holds the weights of
the model and the working memory of an operation; the dataset this process keeps on the device is not counted.
For the text task the memory is also measured on prompts of the full length (the worst case a satellite must fit).
On a device without CUDA the times and operations are measured and the memory columns stay empty (a dry run).
"""
import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from ..algorithms import restore
from ..costs import forward_equivalents
from ..io import write_json
from .backend import SatBackend
from .client import train_participation, probe_step
from .config import parse_sat_config

DEFAULTS = {"vision": (30, 5), "text": (10, 3)}   # (repetitions, warm-ups) per task kind


def operations(task):
    """``[(name, cut)]``: the operations measured for a task, in the order of the table."""
    below = list(task.ladder[:-1])
    return ([("infer", 0)] + [("fo", cut) for cut in [0, *below]] + [("head", task.depth)]
            + [("hybrid", cut) for cut in below] + [("zo", task.depth), ("probe", task.depth)])


def operation_of(cut, zo, depth, search, probed):
    """The operations of one participation of a run's ledger: ``cut`` and ``zo`` as the ledger records them,
    ``search`` whether the method searches the step (variant ``line``: nobody runs the zeroth-order part, the
    participants with ``zo`` probe instead) and ``probed`` whether this participant probed (``line`` probes from the
    second round on). Returns a list of operation keys (``"fo:3"``, ``"head"``, ``"probe"`` ...)."""
    if cut == 0:
        return ["fo:0"]
    if cut >= depth:
        if zo and not search:
            return ["zo"]
        return ["head"] + (["probe"] if probed else [])
    return [f"hybrid:{cut}" if zo and not search else f"fo:{cut}"]


def key_of(name, cut):
    return f"{name}:{cut}" if name in ("fo", "hybrid") else name


class _Stream:
    """The state of a satellite's data stream, so that every repetition draws the same batches."""

    def __init__(self, stream):
        self.state = (stream.generator.get_state(), list(stream.order), stream.cursor, stream.batches_seen)

    def restore(self, stream):
        stream.generator.set_state(self.state[0])
        stream.order, stream.cursor, stream.batches_seen = list(self.state[1]), self.state[2], self.state[3]


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _full_length(b, length):
    """``b.batch`` with every prompt replaced by one of ``length`` tokens (the worst case of the text task)."""
    real, token = type(b).batch, b.tokenizer.encode("good", add_special_tokens=False)[0]

    def batch(split, indices):
        out = real(b, split, indices)
        ids = torch.full((out["input_ids"].shape[0], length), token, dtype=torch.long, device=out["input_ids"].device)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": out["labels"]}
    return batch


def run(sat, out, repetitions=None, warmups=None):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    task, device = sat.spec, sat.device
    cuda = torch.device(device).type == "cuda"
    if cuda and torch.device(device).index is not None:
        torch.cuda.set_device(torch.device(device))
    default_reps, default_warm = DEFAULTS[task.kind]
    repetitions, warmups = repetitions or default_reps, default_warm if warmups is None else warmups
    started = time.perf_counter()
    print(f"> loading task {task.key} ({task.model}, {task.depth} blocks) on {device}", flush=True)
    b = SatBackend(sat)
    cfg = b.cfg
    sid = next(s for s, kind in enumerate(b.kinds) if kind == "H")   # one satellite's batches for every operation
    saved = _Stream(b.streams[sid])
    state = {name: param.detach().clone() for name, param in b.params.items()}
    # The previous global update the probes move along: one backbone participation's update (its size does not
    # change the cost of a probe).
    report = train_participation(b, state, 0, sid, 0, zo=False)
    step = {name: value.detach().clone() for name, value in report.delta.items()}
    batches = report.batches
    del report
    restore(b.params, state)
    first = b.batch("train", batches[0])
    weights = sum(p.numel() * p.element_size() for p in b.model.parameters()) + sum(x.numel() * x.element_size() for x in b.model.buffers())

    def call(name, cut):
        saved.restore(b.streams[sid])
        if name == "infer":
            with torch.no_grad():
                return b.wrapper.forward(first["input_ids"], first["attention_mask"], token_ids=b.tokens)
        if name == "probe":
            return probe_step(b, state, step, batches)
        return train_participation(b, state, 0, sid, cut, zo=name in ("hybrid", "zo"))

    def memory(name, cut):
        """Peak bytes the operation adds to the device's allocation (None without CUDA)."""
        if not cuda:
            call(name, cut)
            return None, None
        peaks, before = [], None
        for _ in range(2):
            gc.collect()
            torch.cuda.empty_cache()
            _sync(device)
            torch.cuda.reset_peak_memory_stats(device)
            before = torch.cuda.memory_allocated(device)
            result = call(name, cut)
            _sync(device)
            peaks.append(torch.cuda.max_memory_allocated(device) - before)
            del result
        restore(b.params, state)
        return max(peaks), before

    rows = []
    plan = operations(task)
    for index, (name, cut) in enumerate(plan, 1):
        zo = name in ("hybrid", "zo")
        working, resident = memory(name, cut)
        worst = None
        if task.kind == "text" and name != "infer":
            b.batch = _full_length(b, task.max_length)
            try:
                worst = memory(name, cut)[0]
            finally:
                del b.batch
        with FlopCounterMode(display=False) as counter:
            call(name, cut)
        flops = counter.get_total_flops()
        restore(b.params, state)
        seconds = []
        for repeat in range(warmups + repetitions):
            _sync(device)
            clock = time.perf_counter()
            result = call(name, cut)
            _sync(device)
            if repeat >= warmups:
                seconds.append(time.perf_counter() - clock)
            del result
        restore(b.params, state)
        quartiles = statistics.quantiles(seconds, n=4) if len(seconds) > 1 else [seconds[0]] * 3
        if name == "infer":
            model = 1.0
        elif name == "probe":
            model = 3.0 * cfg.E
        else:
            model = forward_equivalents("hofl", cut=cut, depth=task.depth, E=cfg.E, q=cfg.q, zo=zo)
        rows.append({"operation": key_of(name, cut), "name": name, "cut": cut, "zo": zo, "seconds": seconds,
                     "median_s": statistics.median(seconds), "q1_s": quartiles[0], "q3_s": quartiles[2],
                     "working_bytes": working, "working_bytes_full_length": worst, "flops": flops,
                     "forward_equivalents_model": model,
                     "first_order_parameters": 0 if name in ("infer", "probe") else b.total - b.dimensions[cut],
                     "first_order_bytes": 0 if name in ("infer", "probe") else b.fo_bytes(cut)})
        row = rows[-1]
        print(f"> {index}/{len(plan)} {row['operation']}: {1000 * row['median_s']:.1f} ms, "
              + ("memory n/a" if working is None else f"{working / 1e9:.3f} GB working")
              + ("" if worst is None else f" ({worst / 1e9:.3f} GB at full length)") + f", {flops / 1e9:.1f} GFLOP", flush=True)
    unit = next(row["flops"] for row in rows if row["name"] == "infer")
    for row in rows:
        row["forward_equivalents_measured"] = row["flops"] / unit if unit else None
    shape = list(first["input_ids"].shape)
    result = {"task": task.key, "model": task.model, "dataset": task.dataset, "depth": task.depth, "ladder": list(task.ladder),
              "E": cfg.E, "q": cfg.q, "batch_size": cfg.batch_size, "batch_shape": shape, "max_length": task.max_length or None,
              "tokens_first_batch": int(first["attention_mask"].sum()) if task.kind == "text" else None,
              "satellite": sid, "seed": sat.seed, "repetitions": repetitions, "warmups": warmups,
              "weights_bytes": weights, "trainable_parameters": b.total, "resident_bytes_before": resident,
              "device": torch.cuda.get_device_name(torch.device(device)) if cuda else "cpu", "torch_version": torch.__version__,
              "hip_version": getattr(torch.version, "hip", None), "cuda_version": torch.version.cuda,
              "scope": ("one participation (E local steps from the received model, a fresh optimizer, the update) or one probe; "
                        "working memory excludes the weights and the dataset held by this process"),
              "rows": rows, "wall_s": time.perf_counter() - started, "status": "COMPLETED"}
    write_json(out / "bench.json", result)
    (out / "bench.md").write_text(render(result))
    print(render(result), flush=True)
    return result


def render(result):
    gb = lambda value: "n/a" if value is None else f"{value / 1e9:.3f}"  # noqa: E731
    lines = [f"Cost of one participation, task {result['task']} ({result['model']}, {result['depth']} blocks, ladder "
             f"{result['ladder']}), batch {'x'.join(str(n) for n in result['batch_shape'])}, E={result['E']}, q={result['q']}, "
             f"on {result['device']} (torch {result['torch_version']}); {result['repetitions']} repetitions after "
             f"{result['warmups']} warm-ups. Weights {gb(result['weights_bytes'])} GB.", "",
             "| operation | median ms (quartiles) | working GB | at full length GB | GFLOP | forward-equivalents measured | model | first-order MB |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in result["rows"]:
        lines.append(f"| {row['operation']} | {1000 * row['median_s']:.1f} ({1000 * row['q1_s']:.1f}-{1000 * row['q3_s']:.1f}) | "
                     f"{gb(row['working_bytes'])} | {gb(row['working_bytes_full_length'])} | {row['flops'] / 1e9:.2f} | "
                     f"{row['forward_equivalents_measured']:.2f} | {row['forward_equivalents_model']:.2f} | {row['first_order_bytes'] / 1e6:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--repetitions", type=int, default=None)
    parser.add_argument("--warmups", type=int, default=None)
    own, rest = parser.parse_known_args(argv)
    sat = parse_sat_config(rest)
    result = run(sat, sat.output, own.repetitions, own.warmups)
    print(json.dumps({"status": result["status"], "wall_s": result["wall_s"]}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
