"""Faults of experiment E3 and the protection measures C3 (brief v2, sections 6.3 and 10.1; research document 3.5 and 4.7).

A fault is given as ``SatConfig.faults``, a short text (the brief foresaw a JSON file; one kind at two strengths is
all E3 needs):

    root:<planes>[@<first>-<end>]     the backbone satellites (plane roots) of 1 or 3 planes are offline, rounds 36 to 71
                                      by default (six simulated hours); 1 plane is plane 0, 3 planes are 0, 4 and 8
    laser:<p>                         every laser link between plane roots is down with probability p in a round
    flood:<p>                         every link loses every flooded report with probability p
    bitflip:<q>                       every first-order update and every report has one random bit of one random value
                                      flipped with probability q

Without protection a fault takes effect as it is: a plane without a root collects no first-order updates, joins no
exchange and receives no global sum (its replica stays where it was); the ring splits where laser links are down; a
replica holds only the reports that reached its root; corrupted values enter the model. With protection (``protect``,
the default) the measures of C3 apply:

- root handover: the next satellite of the plane (slot 1) collects, exchanges over radio links and broadcasts;
- radio detour: a plane sum goes around a laser link that is down through the radio links of the adjacent slots;
- report reconciliation: the roots of the planes that exchanged their sums also exchange the reports they hold, so
  every replica of a connected part holds the same reports;
- numerical envelope: a first-order update or a report with a value that is not finite or exceeds
  ``ENVELOPE`` times the median of the round is set aside (the participant still counts).

What is not modelled: the time and energy of handover and detour (radio hops of the same size as on the ring; they fit
the deadline by a wide margin) are not added to the round's accounting.

Every draw comes from ``stable_seed(seed, "fault", kind, round, ...)``, so all methods of a seed meet the same faults.
"""
import math
from dataclasses import dataclass, field

import numpy as np

# torch and ho_fl.randomness (which imports torch) are imported where they are used: parse_faults runs in processes
# that only check a configuration and must not pay for importing torch.


def stable_seed(*parts):
    from ..randomness import stable_seed as seed

    return seed(*parts)

KINDS = ("root", "laser", "flood", "bitflip")
WINDOW = (36, 72)                       # rounds of the root failure: six simulated hours from hour six
ROOT_PLANES = {1: (0,), 3: (0, 4, 8)}
ENVELOPE = 100.0


@dataclass(frozen=True)
class FaultSpec:
    kind: str
    level: float
    window: tuple = WINDOW


def parse_faults(text):
    """``FaultSpec`` from ``SatConfig.faults``, or ``None``; raises ``ValueError`` for an unknown form."""
    if not text:
        return None
    kind, _, rest = text.partition(":")
    level, _, window = rest.partition("@")
    if kind not in KINDS or not level:
        raise ValueError(f"faults {text!r}: expected one of {KINDS} with a level, e.g. root:3, laser:0.3, flood:0.1, bitflip:0.01")
    value = float(level)
    if kind == "root" and int(value) not in ROOT_PLANES:
        raise ValueError(f"faults {text!r}: root failures concern 1 or 3 planes")
    if kind != "root" and not 0 <= value <= 1:
        raise ValueError(f"faults {text!r}: a probability lies in [0, 1]")
    rounds = WINDOW
    if window:
        first, _, end = window.partition("-")
        rounds = (int(first), int(end))
    return FaultSpec(kind, value, rounds)


def _draw(seed, *parts):
    return stable_seed(seed, "fault", *parts) / 2 ** 32


@dataclass
class RoundFaults:
    offline: set = field(default_factory=set)        # satellites that are down this round
    laser_down: set = field(default_factory=set)     # edge indices of laser links that are down
    flood_loss: float = 0.0                          # probability that a link loses a report
    bitflip: float = 0.0                             # probability that an update or a report is corrupted


def draw_round(spec, seed, r, trace):
    """The faults of round ``r``."""
    faults = RoundFaults()
    if spec is None:
        return faults
    roles = trace.roles
    if spec.kind == "root" and spec.window[0] <= r < spec.window[1]:
        faults.offline = {roles.root(plane) for plane in ROOT_PLANES[int(spec.level)]}
    elif spec.kind == "laser":
        from .scenario import EDGE_LASER
        laser = np.flatnonzero(trace.edge_kind == EDGE_LASER)
        faults.laser_down = {int(edge) for edge in laser if _draw(seed, "laser", r, int(edge)) < spec.level}
    elif spec.kind == "flood":
        faults.flood_loss = spec.level
    elif spec.kind == "bitflip":
        faults.bitflip = spec.level
    return faults


def flip_bit(tensor, seed, *parts):
    """Flip one random bit of one random value of ``tensor`` in place (float32 values; others are cast through it)."""
    import torch

    flat = tensor.view(-1)
    index = stable_seed(seed, "fault", "bitflip-index", *parts) % flat.numel()
    bit = stable_seed(seed, "fault", "bitflip-bit", *parts) % 32
    value = flat[index:index + 1].detach().float().cpu().clone()
    as_int = value.view(torch.int32)
    as_int ^= torch.tensor(-(2 ** 31) if bit == 31 else 1 << bit, dtype=torch.int32)
    flat[index] = value.view(torch.float32).to(flat.dtype).to(flat.device)[0]
    return int(index), int(bit)


def corrupt(reports, probes, faults, seed, r):
    """Bit flips of a round, applied in place after training (in transmission). Returns what was corrupted."""
    import torch

    hit = []
    if not faults.bitflip:
        return hit
    for sid in sorted(reports):
        report = reports[sid]
        if report.delta and _draw(seed, "bitflip", r, sid, "fo") < faults.bitflip:
            names = sorted(report.delta)
            name = names[stable_seed(seed, "fault", "bitflip-tensor", r, sid) % len(names)]
            flip_bit(report.delta[name], seed, r, sid, "fo")
            hit.append((sid, "fo"))
        if report.zo and report.scalars and _draw(seed, "bitflip", r, sid, "zo") < faults.bitflip:
            step = stable_seed(seed, "fault", "bitflip-step", r, sid) % len(report.scalars)
            values = report.scalars[step]
            index = stable_seed(seed, "fault", "bitflip-scalar", r, sid) % len(values)
            target = values[index].reshape(1).clone()
            flip_bit(target, seed, r, sid, "zo")
            values[index] = target.reshape(values[index].shape)
            hit.append((sid, "zo"))
        if sid in probes and _draw(seed, "bitflip", r, sid, "probe") < faults.bitflip:
            losses = probes[sid]["losses"]
            point = stable_seed(seed, "fault", "bitflip-point", r, sid) % len(losses)
            target = torch.tensor([losses[point]], dtype=torch.float32)
            flip_bit(target, seed, r, sid, "probe")
            losses[point] = float(target[0])
            hit.append((sid, "probe"))
    return hit


def envelope(reports, probes):
    """The numerical envelope (C3): participants whose first-order update, zeroth-order scalars or probes are not
    finite or exceed ``ENVELOPE`` times the round's median. Returns ``{"fo": set, "zo": set, "probe": set}``."""
    import torch

    def peak(values):
        values = [float(value) for value in values]
        return math.inf if not all(math.isfinite(value) for value in values) else max((abs(value) for value in values), default=0.0)

    fo = {sid: max((float(tensor.abs().max()) if torch.isfinite(tensor).all() else math.inf) for tensor in report.delta.values())
          for sid, report in reports.items() if report.delta}
    zo = {sid: peak(float(value) for step in report.scalars for value in step) for sid, report in reports.items() if report.zo and report.scalars}
    pr = {sid: peak(probe["losses"]) for sid, probe in probes.items()}

    def outliers(values):
        finite = [value for value in values.values() if math.isfinite(value)]
        median = float(np.median(finite)) if finite else 0.0
        return {sid for sid, value in values.items() if not math.isfinite(value) or (median > 0 and value > ENVELOPE * median)}
    return {"fo": outliers(fo), "zo": outliers(zo), "probe": outliers(pr)}
