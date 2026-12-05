"""E4 (brief v2, section 10.1; figure F6b): what changes when the constellation grows, computed from the topology
alone, without training. S1 is the 120-satellite constellation of the experiments (12 planes of 10); S2 a
Starlink-like shell (72 planes of 22, 1584 satellites).

Three questions, each answered for both scenarios:

1. **How far do replicas drift apart?** Neighbour averaging (m3, DFedSat) mixes every plane only with its two
   neighbours, so an update needs about half the number of planes in rounds to reach the farthest plane, and the
   replicas differ in between. The exact exchange of the dual channel gives every replica the same sum, so in a round
   without faults the replicas are identical. Model of a round: a plane takes part with the backbone invitation
   probability; its update is a common direction (what all planes' data agree on) plus independent noise of relative
   size ``noise``; the replica difference is the engine's ``replica_difference``: the spread of the replicas around
   their mean, relative to how far the mean moved.
2. **How long does a forward-only report take to reach every satellite?** A 58-byte report flooded over the +Grid
   links of the trace, each hop costing transmission, propagation and one millisecond: the time until the last
   satellite has it, from every possible sender, against the collection deadline of a round.
3. **What does one satellite send in a round?** For the exact exchange: the in-plane partial sum (at most one update),
   the plane sums the roots pass around the ring (an all-gather: every root forwards the sums of the other planes),
   the broadcast of the global sum, and the flooded reports. For neighbour averaging: a root sends its replica to its
   two neighbours.

All randomness comes from ``stable_seed``.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ..randomness import stable_seed
from .config import SCENARIOS
from .links import LinkBudget, hop_delay_s
from .scenario import ensure_trace

REPORT_BYTES = 58                 # a zeroth-order or probe report: header and ten float32 scalars
UPDATE_BYTES = {"t1": 4_358_144, "t2": 1_210_120}   # first-order update of the whole trainable state (P-S3, section 4)
PI_B = 0.5


def replica_divergence(planes, rounds=144, noise=1.0, pi=PI_B, dimension=2048, seed=42, every=6):
    """Neighbour averaging over ``planes`` replicas in a ring: the replica difference after each ``every`` rounds
    (``[(round, difference)]``) and the rounds an update of one plane needs before the farthest plane holds at least
    half of its final share. The exact exchange keeps the difference at zero."""
    rng = np.random.default_rng(stable_seed(seed, "topology", planes, noise))
    replicas = np.zeros((planes, dimension))
    curve = []
    for r in range(rounds):
        common = rng.standard_normal(dimension)
        common /= np.linalg.norm(common)
        taking_part = rng.random(planes) < pi
        noisy = rng.standard_normal((planes, dimension)) * noise / math.sqrt(dimension)
        stepped = replicas + taking_part[:, None] * (common[None, :] + noisy)
        replicas = (np.roll(stepped, 1, axis=0) + stepped + np.roll(stepped, -1, axis=0)) / 3
        if (r + 1) % every == 0:
            mean = replicas.mean(0)
            spread = math.sqrt(float(((replicas - mean) ** 2).sum(1).mean()))
            curve.append((r + 1, spread / float(np.linalg.norm(mean)) if np.linalg.norm(mean) > 0 else None))
    # How long one plane's update takes to arrive elsewhere: powers of the mixing matrix applied to a unit impulse.
    weights, delay = np.zeros(planes), None
    weights[0] = 1.0
    for r in range(1, 10 * planes):
        weights = (np.roll(weights, 1) + weights + np.roll(weights, -1)) / 3
        if weights[planes // 2] >= 0.5 / planes:
            delay = r
            break
    return {"planes": planes, "noise": noise, "curve": curve, "final": curve[-1][1] if curve else None, "half_share_rounds": delay}


def flood_times(trace, rounds=(0, 36, 72, 108), report_bytes=REPORT_BYTES, slots_per_round=20, deadline_s=480.0):
    """Seconds until a flooded report has reached every satellite, over all senders, in the given rounds."""
    rows = []
    for r in rounds:
        view = trace.view(r, slots_per_round)
        budget = LinkBudget(trace, view)
        ends = trace.edges.astype(int)
        delay = np.array([hop_delay_s(report_bytes, float(budget.rate_bps[edge]), float(budget.distance_km[edge])) for edge in range(len(ends))])
        graph = csr_matrix((delay, (ends[:, 0], ends[:, 1])), shape=(trace.count, trace.count))
        distance = dijkstra(graph, directed=False)
        reach = distance.max(1)   # per sender: the last satellite to receive its report
        rows.append({"round": r, "worst_s": float(reach.max()), "median_s": float(np.median(reach)), "mean_hops_bound": int(trace.roles.planes // 2 + trace.roles.per_plane // 2)})
    worst = max(row["worst_s"] for row in rows)
    return {"rounds": rows, "worst_s": worst, "deadline_s": deadline_s, "share_of_deadline": worst / deadline_s}


def traffic_per_satellite(planes, per_plane, task="t2", pi=None):
    """Bytes one satellite sends in a round, by role and exchange (expected values)."""
    pi = pi or {"B": PI_B, "H": 0.125, "Z": 0.1}
    update = UPDATE_BYTES[task]
    kinds = {"B": 1, "H": len([s for s in range(per_plane) if s and s % 2 == 0]), "Z": len([s for s in range(per_plane) if s % 2])}
    participants = planes * sum(pi[kind] * count for kind, count in kinds.items())
    degree = 4
    flood = participants * REPORT_BYTES * (degree - 1)
    return {"participants_per_round": participants,
            "dual_channel": {"member_in_plane_sum": update, "member_broadcast": update, "root_ring_all_gather": (planes - 1) * update,
                             "flooded_reports": flood},
            "neighbour_averaging": {"root_to_two_neighbours": 2 * update},
            "update_bytes": update}


def topology(cache_dir="cache", seeds=(42, 43, 44), noise_levels=(0.5, 1.0, 2.0), flood_rounds=(0, 36, 72, 108)):
    result = {"scenarios": {}}
    for name, constellation in SCENARIOS.items():
        trace = ensure_trace(Path(cache_dir) / "sat" / "traces" / name, name)
        divergence = []
        for noise in noise_levels:
            runs = [replica_divergence(constellation["planes"], noise=noise, seed=seed) for seed in seeds]
            finals = [run["final"] for run in runs]
            divergence.append({"noise": noise, "final_mean": float(np.mean(finals)), "final_sd": float(np.std(finals, ddof=1)) if len(finals) > 1 else 0.0,
                               "half_share_rounds": runs[0]["half_share_rounds"], "curve": runs[0]["curve"]})
        result["scenarios"][name] = {"planes": constellation["planes"], "per_plane": constellation["per_plane"],
                                     "satellites": trace.count, "land_source": trace.meta["land_source"], "trace_sha256": trace.sha256,
                                     "divergence": divergence, "flood": flood_times(trace, flood_rounds),
                                     "traffic": {task: traffic_per_satellite(constellation["planes"], constellation["per_plane"], task) for task in UPDATE_BYTES}}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--output", default="outputs/sat/topology/topology.json")
    args = parser.parse_args(argv)
    result = topology(args.cache_dir)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    for name, scenario in result["scenarios"].items():
        noise1 = next(item for item in scenario["divergence"] if item["noise"] == 1.0)
        traffic = scenario["traffic"]["t2"]
        print(f"{name}: {scenario['satellites']} satellites in {scenario['planes']} planes | neighbour averaging: replica difference "
              f"{noise1['final_mean']:.3f} after a day (noise 1), an update needs {noise1['half_share_rounds']} rounds to reach the farthest plane | "
              f"flooding: {scenario['flood']['worst_s']:.2f} s worst case ({100 * scenario['flood']['share_of_deadline']:.2f}% of the deadline) | "
              f"root sends per round: ring {traffic['dual_channel']['root_ring_all_gather'] / 1e6:.1f} MB (dual channel), "
              f"{traffic['neighbour_averaging']['root_to_two_neighbours'] / 1e6:.1f} MB (neighbour averaging)", flush=True)
    return 0
