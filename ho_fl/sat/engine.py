"""The round loop of a satellite run (brief v2, sections 4.2 and 9.1).

A round: every satellite decides from its state in the round's first slot (``policy``); the participants train,
each from the replica of its plane (``client``); the network delivers the reports (``network``); every replica
group applies the sum of what it received (``aggregate``); batteries are updated and the round is logged.

Simulated time and compute time are separate things: the clock of the scenario advances by nominal compute and
link times, never by the wall time of this process.

Evaluations take place on the state after 0, ``eval_every``, 2 x ``eval_every``, ... completed rounds and after
the last one, i.e. at whole simulated hours with the defaults: 25 points from 0 h to 24 h.

Files written to the run directory:

    config.json    the configuration and everything that identifies the inputs (trace, partition and git hashes)
    rounds.jsonl   one row per round; ``channels`` holds, block by block, how many participants sent a first-order
                   and a zeroth-order update, how large the two parts of the update were (``channel_statistics``)
                   and how far the first-order sum turned since the previous round (``fo_cos_prev``); ``search``
                   holds what the step-length search of a variant with it found (``aggregate.advance``); ``pick``
                   (variant ``pick``) the pooled losses the forward-only satellites measured at every replica and its
                   served average, and the model every replica group serves after the round
    ledger.jsonl   one row per participation
    eval.jsonl     one row per evaluation; with the variant ``orbit_avg`` also the ``averaged_*`` metrics of the model
                   a satellite would serve, the replicas averaged over about one orbital period (``Averages``); with
                   ``pick`` also the ``picked_*`` metrics of the one of the two each replica group serves
    summary.json   final metrics and the status: COMPLETED, or DIVERGED when values stopped being finite
    status.json    RUNNING / COMPLETED / DIVERGED / FAILED, as for upstream runs (the run harness reads it)

Wall times of this process are logged next to the results and never enter them: ``wall_s`` of a participation,
of a round (with its parts in ``wall_parts_s``) and of an evaluation, and their sums in ``wall_breakdown_s`` of the
summary. They are what the GPU budget of the experiments is planned from. All of them are differences of a
monotonic clock, so an adjustment of the system time cannot make one negative.
"""
import copy
import math
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..algorithms import restore
from ..grid import git_head
from ..io import append_jsonl, tensor_hash, write_json
from .aggregate import Groups, advance, channel_statistics, first_order_turn, neighbour_round, replica_difference, round_updates
from .backend import SatBackend
from .client import PROBE_POINTS, PROBE_POINTS_BACK, probe_step, train_participation
from .config import CLASSES
from .energy import Batteries
from .links import LinkBudget
from .methods import resolve
from .network import deliver, fault_views, timeline
from .policy import SKIP_REASONS, decide
from .protect import corrupt, draw_round, envelope, parse_faults
from .roles import Roles
from .scenario import ensure_trace

REPO = Path(__file__).resolve().parents[2]
AVERAGES = {"all": "all participants", "senders": "its senders",
            "shrunk": "its senders plus the round's noise scale of the first-order updates, at most all participants"}


def _by_class(roles, values):
    """Sum of a per-satellite array for each class."""
    return {kind: float(sum(values[sid] for sid in roles.members(kind))) for kind in CLASSES}


def _clock(cuda):
    """A monotonic clock, read after the device has finished what was queued (GPU work is asynchronous)."""
    if cuda:
        torch.cuda.synchronize()
    return time.perf_counter()


def _minutes(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def _finite_or_none(value):
    """``value`` with every number that is not finite replaced by ``None``: a corrupted update (experiment E3, no
    protection) can make a diagnostic overflow, and the logs only take finite numbers. Finite values pass unchanged."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_none(item) for item in value]
    return value


def _all_finite(tensors):
    """Whether every value of every tensor is finite (one synchronisation with the device)."""
    flags = [torch.isfinite(tensor).all() for tensor in tensors]
    return bool(torch.stack(flags).all().item()) if flags else True


class Averages:
    """The model a satellite serves between updates (variant ``orbit_avg``): every replica group's state averaged
    over about one orbital period, as an exponential moving average whose time constant is the period. Who takes
    part follows the orbit, so a replica that each round moves towards the data of the planes that just took part
    swings with the orbit; its average over a period does not. Training never reads it; evaluations read it next to
    the replica itself. A group that splits off starts from the average of the group its planes were in; a group
    merged into another is dropped."""

    def __init__(self, groups, keep, warm=False):
        self.keep = keep   # share of the old average kept each round
        # warm: the plain mean of the rounds so far for as long as its weight exceeds 1 - keep (about one period), so
        # the initial model does not linger in the average during the first, fastest hours of learning.
        self.warm, self.count = warm, 0
        self.states = {group: {name: tensor.detach().float().clone() for name, tensor in groups.state(group).items()} for group in groups.ids}
        self.group_of = list(groups.group_of)

    @torch.no_grad()
    def update(self, groups):
        states = {}
        for group in groups.ids:   # first who starts from what, then the update (a split-off copy takes the old average)
            source = group if group in self.states else self.group_of[groups.members(group)[0]]
            states[group] = self.states[source] if source == group else {name: tensor.clone() for name, tensor in self.states[source].items()}
        self.count += 1
        keep, weight = self.keep, 1.0 - self.keep
        if self.warm and 1.0 / self.count > weight:
            keep, weight = 1.0 - 1.0 / self.count, 1.0 / self.count
        for group, average in states.items():
            for name, tensor in groups.state(group).items():
                average[name].mul_(keep).add_(tensor.float(), alpha=weight)
        self.states, self.group_of = states, list(groups.group_of)

    def state(self, group):
        return self.states[group]


AVERAGED = ("averaged_accuracy", "averaged_macro_f1", "averaged_loss")
PICKED = ("picked_accuracy", "picked_macro_f1", "picked_loss")


def evaluate(b, groups, initial, rounds_done, cfg, final=False, averages=None, chosen=None):
    """One evaluation row: every replica group on the evaluation set, their plane-weighted mean and how far the
    replicas are apart. The last evaluation of a test run uses the whole split (HumAID curves use a subset). With
    ``averages`` (variant ``orbit_avg``) every group's served average is evaluated on the same examples too. With
    ``chosen`` (variant ``pick``: group -> "replica" or "average", the average where a group has no choice yet) the
    metrics of the model each group serves are repeated as ``picked_*``; nothing more is evaluated."""
    indices = b.final_indices if final else b.curve_indices
    started, rows = time.perf_counter(), []
    for group in groups.ids:
        restore(b.params, groups.state(group))
        metrics = b.evaluate(b.eval_split, indices)
        row = {"group": group, "planes": groups.members(group), "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
               "loss": metrics["loss"], "per_class_accuracy": metrics["per_class_accuracy"]}
        if b.held_out_indices:
            held = b.evaluate(b.eval_split, b.held_out_indices)
            row.update(held_out_accuracy=held["accuracy"], held_out_macro_f1=held["macro_f1"], held_out_count=held["count"])
        if averages is not None:
            restore(b.params, averages.state(group))
            served = b.evaluate(b.eval_split, indices)
            row.update(zip(AVERAGED, (served["accuracy"], served["macro_f1"], served["loss"])))
            if chosen is not None:
                row["picked"] = chosen.get(group, "average")
                row.update(zip(PICKED, (row[key] for key in (("accuracy", "macro_f1", "loss") if row["picked"] == "replica" else AVERAGED))))
        rows.append(row)
    weight = {row["group"]: len(row["planes"]) / groups.planes for row in rows}
    result = {"round": rounds_done, "sim_hours": rounds_done * cfg.round_s / 3600, "split": b.eval_split,
              "scope": "whole split" if indices is None else f"fixed subset of {len(indices)}", "final": final,
              "count": metrics["count"], "groups": rows, "replica_groups": len(rows),
              "replica_difference": replica_difference(groups, initial), "wall_s": None}
    for key in ("accuracy", "macro_f1", "loss") + (("held_out_accuracy", "held_out_macro_f1") if b.held_out_indices else ()) + \
            (AVERAGED if averages is not None else ()) + (PICKED if averages is not None and chosen is not None else ()):
        result[key] = sum(weight[row["group"]] * row[key] for row in rows)
    result["wall_s"] = time.perf_counter() - started
    return result


def run(cfg):
    """Run the configuration (a resolved ``SatConfig``) and return its summary."""
    out = Path(cfg.output)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    status = {"status": "RUNNING", "last_completed_round": 0}
    write_json(out / "status.json", status)
    started = time.perf_counter()
    try:
        method = resolve(cfg.method, cfg.variants)
        print(f"START: {cfg.task} {cfg.method} seed {cfg.seed} | {cfg.rounds} rounds ({cfg.hours:g} simulated hours), an evaluation every "
              f"{cfg.eval_every} rounds | loading the trace, the model and the data", flush=True)
        trace = ensure_trace(cfg.trace_dir, cfg.scenario, hours=cfg.trace_hours, slot_s=cfg.slot_s)
        if trace.meta["scenario"] != cfg.scenario or trace.slot_s != cfg.slot_s or trace.slots < cfg.rounds * cfg.slots_per_round:
            raise ValueError(f"The trace at {cfg.trace_dir} does not fit this run (scenario, slot length or duration)")
        if cfg.class_pattern:   # another mix of hardware: the classes are this run's, the trace (shared) keeps its own
            trace = copy.copy(trace)
            trace.roles = Roles(trace.roles.planes, trace.roles.per_plane, cfg.class_pattern)
        roles = trace.roles
        b = SatBackend(cfg)
        if cfg.class_pattern:   # the partition records the default classes; the reports carry the run's
            b.kinds = [roles.kind(sid) for sid in range(roles.count)]
        batteries = Batteries(roles, cfg.solar_scale)
        initial = {name: param.detach().clone() for name, param in b.params.items()}
        groups = Groups(initial, roles.planes)
        if method.exchange == "neighbour":   # every plane keeps a replica of its own (m3)
            groups.split(0, [[plane] for plane in range(roles.planes)])
        # The served model of the variant orbit_avg: an average whose time constant is one orbital period (served_periods).
        averages = (Averages(groups, math.exp(-cfg.round_s / (cfg.served_periods * trace.meta["period_s"])), warm=cfg.served_warm)
                    if method.served_average else None)
        # Variant pick: the model every replica group serves, as the forward-only satellites last chose it.
        chosen = {} if method.serve_pick else None
        cuda = torch.device(cfg.device).type == "cuda"
        config = {**cfg.to_dict(), "rounds": cfg.rounds, "method_label": method.label, "method_switches": asdict(method),
                  "task_model": b.task.model, "task_dataset": b.task.dataset, "depth": b.task.depth, "cuts": b.cuts,
                  "first_order_bytes_by_cut": {str(cut): b.fo_bytes(cut) for cut in b.cuts}, "report_bytes": b.zo_bytes(),
                  "trainable_parameters": b.total, "classes": b.class_names, "prompt_tokens": b.token_meta,
                  "trace_sha256": trace.sha256, "land_source": trace.meta["land_source"],
                  "partition_sha256": b.manifest["partition_sha256"], "manifest_sha256": b.manifest_id,
                  "data_sha256": b.data_sha256, "initial_parameter_sha256": b.initial_hash, "git": git_head(REPO),
                  "evaluation": {"split": b.eval_split, "curve_examples": len(b.curve_indices) if b.curve_indices else b.split_size(b.eval_split),
                                 "held_out_examples": len(b.held_out_indices) if b.held_out_indices else 0,
                                 "held_out_names": (b.manifest.get("held_out") or {}).get("names")},
                  "aggregation": "mean_all: sum over the participants in ascending satellite number, divided by their number"
                                 if method.upstream_rule else
                                 f"first-order sum of a tensor divided by {AVERAGES[method.fo_average]}; "
                                 f"zeroth-order part with weight {method.zo_weight:g}, divided by all participants"
                                 + (f"; extended along the previous update by the step-length search of the "
                                    f"{'backbone' if method.prober == 'backbone' else 'forward-only'} satellites" if method.zo_search else "")
                                 + (f"; a fixed {method.momentum:g} of the previous step added every round"
                                    + (" in place of the measured extension (the probes are still taken)" if method.zo_search else "")
                                    if method.momentum else "")
                                 + ("; every row of the head divided by the participants that saw its class" if method.head_rows else "")
                                 + ("; evaluations also read the served model, every replica averaged over one orbital period "
                                    "(training never reads it)" if method.served_average else "")
                                 + ("; the forward-only satellites also measure the served average on their probed batches and every "
                                    "replica serves the one of the two with the lower pooled loss (picked_*)" if method.serve_pick else ""),
                  "direction_seed_scheme": "stable_seed(seed, model, round, sid, 'zo_master')",
                  "lottery_seed_scheme": "stable_seed(seed, 'sat-lottery', round, sid) / 2**32",
                  "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                  "gpu": torch.cuda.get_device_name(0) if cuda else None}
        write_json(out / "config.json", config)
        spec = parse_faults(cfg.faults)   # E3: one kind of fault, with or without the protection of C3

        def log_evaluation(rounds_done, final=False):
            # Said before it starts: on a slow GPU an evaluation takes minutes, and the page must not look stuck meanwhile.
            indices = b.final_indices if final else b.curve_indices
            print(f"EVALUATING at round {rounds_done}/{cfg.rounds}: {b.split_size(b.eval_split) if indices is None else len(indices)} examples of the "
                  f"{b.eval_split} split, {len(groups.ids)} replica group(s)", flush=True)
            row = evaluate(b, groups, initial, rounds_done, cfg, final, averages, chosen)
            append_jsonl(out / "eval.jsonl", row)
            extra = f" | held-out accuracy {100 * row['held_out_accuracy']:.2f}%" if "held_out_accuracy" in row else ""
            extra += f" | served average {100 * row['averaged_accuracy']:.2f}%" if "averaged_accuracy" in row else ""
            extra += f" | picked {100 * row['picked_accuracy']:.2f}%" if "picked_accuracy" in row else ""
            print(f"EVAL {row['sim_hours']:5.1f} h (round {rounds_done}/{cfg.rounds}) | {row['split']} accuracy {100 * row['accuracy']:.2f}% | "
                  f"macro-F1 {row['macro_f1']:.4f} | loss {row['loss']:.4f}{extra} | {row['replica_groups']} replica group(s) | "
                  f"{row['scope']} | {row['wall_s']:.1f} s", flush=True)
            return row

        def log_evaluation_or_stop(rounds_done, final=False):
            """An evaluation, or ``None`` when the model no longer gives finite values (the run then ends as DIVERGED)."""
            try:
                return log_evaluation(rounds_done, final)
            except (AssertionError, ValueError):
                return None

        wall = Counter(startup=time.perf_counter() - started)   # loading the model, the data, the trace and the partition
        evaluation_started = time.perf_counter()
        last = log_evaluation(0)
        wall["evaluation"] += time.perf_counter() - evaluation_started
        diverged, total_loss, energy_total = None, [], {"compute": np.zeros(roles.count), "transmit": np.zeros(roles.count)}
        bytes_total, participations, wall_training = Counter(), Counter(), 0.0
        turned = None   # the first-order sums of the previous round, for the diagnostic of how far they turn
        for r in range(cfg.rounds):
            round_started = _clock(cuda)
            view = trace.view(r, cfg.slots_per_round)
            budget = LinkBudget(trace, view, cfg.rf_gain_dbi, cfg.laser_gbps)
            times = timeline(cfg, budget, trace, b.full_bytes)
            faults = draw_round(spec, cfg.seed, r, trace)
            decisions = decide(r, view, budget, times, batteries, method, cfg, b, roles, offline=faults.offline)
            participants = sorted(sid for sid, decision in decisions.items() if decision.participate)
            # Local training, each participant from the replica of its plane.
            reports, probes, seconds, seen, mark = {}, {}, {}, {}, _clock(cuda)
            tallies = {}   # variant pick: group -> [loss at the replica, loss at its served average, examples], pooled
            for sid in participants:
                group = groups.of_plane(roles.plane(sid))
                # With the step-length search nobody estimates a gradient along random directions: the satellites
                # that flood a report (those without backpropagation, or the backbone under line_b) probe the
                # previous step instead.
                reports[sid] = train_participation(b, groups.state(group), r, sid, decisions[sid].cut,
                                                   zo=decisions[sid].zo and not method.zo_search)
                if method.zo_search and decisions[sid].zo and groups.step(group) is not None:
                    measured = reports[sid].batches[:method.probe_batches] if method.probe_batches else reports[sid].batches
                    probes[sid] = probe_step(b, groups.state(group), groups.step(group), measured,
                                             points=PROBE_POINTS_BACK if method.back else PROBE_POINTS)
                    if method.serve_pick:   # the same batches at the served average: which of the two models serves better
                        served = probe_step(b, averages.state(group), {}, measured, points=(0.0,))
                        here = (PROBE_POINTS_BACK if method.back else PROBE_POINTS).index(0.0)
                        tally = tallies.setdefault(group, [0.0, 0.0, 0])
                        tally[0] += probes[sid]["losses"][here]
                        tally[1] += served["losses"][0]
                        tally[2] += served["examples"]
                if method.head_rows:   # the classes of the examples the participant trained on in this round
                    used = torch.as_tensor([i for batch in reports[sid].batches for i in batch], dtype=torch.long)
                    labels = b.data["train"]["labels"]
                    seen[sid] = set(torch.unique(labels[used.to(labels.device)]).tolist())
                finished = _clock(cuda)
                seconds[sid], mark = finished - mark, finished
            if not _all_finite(value for report in reports.values() for value in [*report.losses, *report.delta.values()]):
                diverged = r   # detected before anything of this round is aggregated or logged
                break
            trained = _clock(cuda)
            corrupted = corrupt(reports, probes, faults, cfg.seed, r) if spec else []   # in transmission, after training
            delivery = deliver(trace, budget, times, decisions, b, method, cfg.round_s, view=view, sites=cfg.gs_sites)
            delivered = time.perf_counter()
            search, received, fault_log = None, delivery, None
            if spec:
                rejected = envelope(reports, probes) if cfg.protect else {"fo": set(), "zo": set(), "probe": set()}
                probes = {sid: probe for sid, probe in probes.items() if sid not in rejected["probe"]}
                assign, views = fault_views(delivery, faults, trace, cfg.protect, cfg.seed, r, rejected)
                for group in list(groups.ids):   # replicas that receive different information go separate ways
                    parts = {}
                    for plane in groups.members(group):
                        parts.setdefault(assign[plane], []).append(plane)
                    if len(parts) > 1:
                        groups.split(group, list(parts.values()))
                received = {group: (views[assign[groups.members(group)[0]]] if assign[groups.members(group)[0]] is not None else None)
                            for group in groups.ids}
                fault_log = {"offline": sorted(faults.offline), "laser_down": len(faults.laser_down), "corrupted": [list(item) for item in corrupted],
                             "rejected": {key: sorted(value) for key, value in rejected.items()}, "views": len(views),
                             "without_update": sorted(plane for plane, key in assign.items() if key is None)}
            if method.exchange == "neighbour":
                updates, terms = None, neighbour_round(groups, reports, delivery, roles, cfg.server_step(r))
            elif method.upstream_rule:
                updates, terms = round_updates(groups, reports, received, b.cfg)
                groups.apply(updates, cfg.server_step(r))
            else:
                updates = None
                terms, search = advance(groups, reports, received, b.cfg, method, cfg.server_step(r), probes, seen)
            if spec:
                groups.merge_identical()
            if not _all_finite(tensor for group in groups.ids for tensor in groups.state(group).values()):
                diverged = r
                break
            if averages is not None:
                averages.update(groups)
            picked = None
            if chosen is not None:
                for group, (replica_loss, average_loss, _) in tallies.items():
                    chosen[group] = "replica" if replica_loss < average_loss else "average"   # a loss that is not a number: the average
                picked = {"measured": {str(group): {"replica_loss": tally[0] / tally[2], "average_loss": tally[1] / tally[2], "examples": tally[2]}
                                       for group, tally in tallies.items() if tally[2]},
                          "chosen": {str(group): chosen.get(group, "average") for group in groups.ids}}
            aggregated = _clock(cuda)
            # Energy: what the participants computed and what every satellite sent; then the batteries.
            compute = np.zeros(roles.count)
            for sid in participants:
                compute[sid] = decisions[sid].energy_cmp_j
            before = [batteries.share(sid) for sid in range(roles.count)]
            if method.exchange in ("orbit", "neighbour", "ground"):
                batteries.update(view.sun_seconds, cfg.round_s, compute + delivery.tx_energy_j)
            energy_total["compute"] += compute
            energy_total["transmit"] += delivery.tx_energy_j
            bytes_total.update(delivery.bytes)
            # Logs. The channel statistics are a diagnostic of the first replica group (the only one without faults);
            # nothing of the run depends on them, so a failure to compute them is reported and the run goes on.
            try:
                channels = channel_statistics(terms[min(terms)]) if terms else None
                turn, turned = first_order_turn(terms[min(terms)] if terms else None, turned)
                if channels is not None:
                    channels["fo_cos_prev"] = [turn.get(block) for block in channels["blocks"]]
            except Exception as error:  # noqa: BLE001
                channels = None
                if r == 0:
                    print(f"NOTE: the channel statistics could not be computed ({error!r}); the run is not affected", flush=True)
            losses = [report.train_loss for report in reports.values()]
            round_loss = float(np.mean(losses)) if losses else None
            total_loss += losses
            for sid in participants:
                decision, report = decisions[sid], reports[sid]
                participations[decision.kind] += 1
                append_jsonl(out / "ledger.jsonl", {
                    "round": r, "sid": sid, "kind": decision.kind, "plane": roles.plane(sid), "slot": roles.slot(sid),
                    "cut": decision.cut, "zo": decision.zo, "moved_up": decision.moved_up, "imaging": decision.imaging,
                    "sunlit": decision.sunlit, "tau_s": decision.tau_s, "hops": decision.hops,
                    "arrival_s": delivery.arrival_s.get(sid), "first_order_used": sid in delivery.on_time,
                    "late": sid in delivery.late, "report_received": sid in delivery.beacons,
                    "zo_used": sid in delivery.zo_received, "fo_bytes": decision.fo_bytes,
                    "report_bytes": b.zo_bytes() if decision.zo else b.beacon_bytes,
                    "energy_compute_wh": decision.energy_cmp_j / 3600, "energy_transmit_wh": float(delivery.tx_energy_j[sid]) / 3600,
                    "battery_before": before[sid], "battery_after": batteries.share(sid), "train_loss": report.train_loss,
                    "lottery": decision.lottery, "direction_master_seed": report.direction_master_seed, "fault": report.fault,
                    "wall_s": seconds[sid]})
            logged = time.perf_counter()
            invited = Counter(decision.kind for decision in decisions.values() if decision.invited)
            taking_part = Counter(decisions[sid].kind for sid in participants)
            skipped = Counter(decision.reason for decision in decisions.values() if decision.reason)
            append_jsonl(out / "rounds.jsonl", {
                "round": r, "sim_start_s": r * cfg.round_s, "sim_hours": (r + 1) * cfg.round_s / 3600,
                "invited": {kind: invited.get(kind, 0) for kind in CLASSES},
                "participants": {kind: taking_part.get(kind, 0) for kind in CLASSES}, "participant_count": len(participants),
                "counted": len(delivery.beacons),
                "cut_histogram": {str(cut): count for cut, count in sorted(Counter(decisions[sid].cut for sid in participants).items())},
                "moved_up": sum(decisions[sid].moved_up > 0 for sid in participants),
                "deadline_s": times.deadline_s, "ring_s": times.ring_s, "broadcast_s": times.broadcast_s, "flood_s": delivery.flood_s,
                "first_order_sent": len(delivery.arrival_s) if method.exchange == "orbit" else len(delivery.on_time),
                "first_order_late": len(delivery.late),
                "zo_reports": {"sent": sum(decisions[sid].zo for sid in participants), "used": len(delivery.zo_received),
                               "dropped": len(delivery.zo_dropped)},
                "replica_groups": len(groups.ids), "bytes": dict(delivery.bytes),
                "energy_compute_wh": {kind: value / 3600 for kind, value in _by_class(roles, compute).items()},
                "energy_transmit_wh": {kind: value / 3600 for kind, value in _by_class(roles, delivery.tx_energy_j).items()},
                "skipped": {reason: skipped.get(reason, 0) for reason in SKIP_REASONS},
                "battery_min": {kind: min((batteries.share(sid) for sid in roles.members(kind)), default=None) if kind != "B" else None
                                for kind in CLASSES},
                "task_loss": round_loss, "channels": _finite_or_none(channels) if spec else channels,
                "search": _finite_or_none(search) if spec else search, "wall_s": logged - round_started,
                **({"faults": fault_log} if spec else {}), **({"pick": _finite_or_none(picked)} if chosen is not None else {}),
                # Where the round's wall time went: local training, the network model (CPU), replay and aggregation, logging.
                "wall_parts_s": {"train": trained - round_started, "deliver": delivered - trained,
                                 "aggregate": aggregated - delivered, "log": logged - aggregated}})
            wall_training += logged - round_started
            wall.update(train=trained - round_started, deliver=delivered - trained, aggregate=aggregated - delivered,
                        log=logged - aggregated)
            status["last_completed_round"] = r + 1
            write_json(out / "status.json", status)
            done = r + 1
            # One line per round: where the run is, what the round did, and what is left of it in wall time
            # (the remaining rounds at the mean round time so far, the remaining evaluations at the mean evaluation time).
            evaluations_done = (done - 1) // cfg.eval_every + 1
            evaluations_left = sum(1 for k in range(done, cfg.rounds + 1) if k % cfg.eval_every == 0 or k == cfg.rounds)
            left = (cfg.rounds - done) * wall_training / done + evaluations_left * wall["evaluation"] / evaluations_done
            shown = "n/a" if round_loss is None else f"{round_loss:.4f}"
            print(f"round {done}/{cfg.rounds} ({done * cfg.round_s / 3600:.1f} h) | participants B {taking_part.get('B', 0)} "
                  f"H {taking_part.get('H', 0)} Z {taking_part.get('Z', 0)} | train loss {shown} | {logged - round_started:.1f} s | "
                  f"{_minutes(time.perf_counter() - started)} elapsed, about {_minutes(left)} left", flush=True)
            if done % cfg.eval_every == 0 or done == cfg.rounds:
                evaluation_started = time.perf_counter()
                evaluated = log_evaluation_or_stop(done)
                wall["evaluation"] += time.perf_counter() - evaluation_started
                if evaluated is None:
                    diverged = r
                    break
                last = evaluated
            del reports, probes, updates, terms
        final = None
        if diverged is None and b.final_indices != b.curve_indices:
            evaluation_started = time.perf_counter()
            final = log_evaluation_or_stop(cfg.rounds, final=True)
            wall["evaluation"] += time.perf_counter() - evaluation_started
        outcome = "COMPLETED" if diverged is None else "DIVERGED"
        days = cfg.rounds * cfg.round_s / 86400
        members = {kind: len(roles.members(kind)) for kind in CLASSES}
        summary = {
            "status": outcome, "task": cfg.task, "method": cfg.method, "method_label": method.label, "variant": cfg.variant,
            "seed": cfg.seed, "hours": cfg.hours, "rounds": cfg.rounds, "server_lr": cfg.server_lr, "eval_split": b.eval_split,
            "last_evaluation": {key: last[key] for key in ("round", "sim_hours", "accuracy", "macro_f1", "loss", "scope", "replica_groups", "replica_difference")
                                + (AVERAGED if averages is not None else ())},
            "final_evaluation": None if final is None else {key: final[key] for key in ("accuracy", "macro_f1", "loss", "scope", "count")
                                                            + (AVERAGED if averages is not None else ())},
            "held_out": {key: last[key] for key in ("held_out_accuracy", "held_out_macro_f1")} if "held_out_accuracy" in last else None,
            "train_loss_first_rounds": float(np.mean(total_loss[:max(1, len(total_loss) // 10)])) if total_loss else None,
            "train_loss_last_rounds": float(np.mean(total_loss[-max(1, len(total_loss) // 10):])) if total_loss else None,
            "participations": {kind: participations.get(kind, 0) for kind in CLASSES},
            "energy_wh_per_satellite_day": {name: {kind: float(sum(values[sid] for sid in roles.members(kind))) / 3600 / members[kind] / days
                                                    if members[kind] else None for kind in CLASSES} for name, values in energy_total.items()},
            "bytes_per_day": {link: bytes_total.get(link, 0) / days for link in ("rf", "laser", "ground")},
            "trace_sha256": trace.sha256, "partition_sha256": b.manifest["partition_sha256"], "manifest_sha256": b.manifest_id,
            "data_sha256": b.data_sha256, "git": config["git"], "gpu": config["gpu"],
            "initial_parameter_sha256": b.initial_hash,
            "final_parameter_sha256": {str(group): tensor_hash(groups.state(group)) for group in groups.ids},
            "wall_s": time.perf_counter() - started, "wall_s_per_round": wall_training / max(1, status["last_completed_round"]),
            "wall_breakdown_s": {key: float(wall.get(key, 0.0)) for key in ("startup", "train", "deliver", "aggregate", "log", "evaluation")}}
        if diverged is not None:
            summary["diverged_round"] = status["diverged_round"] = diverged
        write_json(out / "summary.json", summary)
        write_json(out / "status.json", {**status, "status": outcome})
        print(f"{outcome}: {cfg.task} {cfg.method} seed {cfg.seed} | {b.eval_split} accuracy {100 * last['accuracy']:.2f}% at {last['sim_hours']:.1f} h"
              + (f" | whole {b.eval_split} split {100 * final['accuracy']:.2f}%" if final else "") + f" | {summary['wall_s'] / 60:.1f} min", flush=True)
        return summary
    except BaseException as error:
        write_json(out / "status.json", {**status, "status": "FAILED", "error": repr(error)})
        raise
