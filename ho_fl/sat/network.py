"""What the network does with the reports of a round (brief v2, section 5.5). This is the ideal network: no link
or satellite fails; faults and the protection against them arrive in milestone P-S4.

Timeline of a round of ``T_r`` seconds:

- a participant finishes training after its compute time and floods its report (a header, plus the zeroth-order
  scalars if it has a zeroth-order part) to every satellite;
- its first-order update travels along the shorter side of its plane to the plane root, each satellite on the way
  adding its own; an update that reaches the root after the deadline ``D_up`` is not used this round (the
  participant still counts in the average);
- at ``D_up`` the roots exchange the plane sums over the laser ring, then every root sends the global sum down its
  plane. ``D_up = min(deadline, T_r - T_ring - T_broadcast)``, so the broadcast always ends within the round.

Arrival times use the size of a satellite's own update, not the growing partial sum on its path [brief: a stated
simplification]. Byte and energy counts use what is actually forwarded: a partial sum has the size of the lowest
cut merged into it, because it covers the blocks from that cut upwards.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ..randomness import stable_seed
from .scenario import EDGE_IN_PLANE, EDGE_LASER


@dataclass
class Timeline:
    deadline_s: float     # D_up
    ring_s: float         # exchange of the plane sums between the roots
    broadcast_s: float    # the global sum from a root to the farthest satellite of its plane


def timeline(cfg, budget, trace, full_bytes):
    """Deadline of a round. The exchange and the broadcast are timed with the full update size."""
    roles = trace.roles
    ring = math.ceil(roles.planes / 2) * budget.worst_hop(np.flatnonzero(trace.edge_kind == EDGE_LASER), full_bytes)
    broadcast = roles.max_hops * budget.worst_hop(np.flatnonzero(trace.edge_kind == EDGE_IN_PLANE), full_bytes)
    return Timeline(min(cfg.deadline_s, cfg.round_s - ring - broadcast), ring, broadcast)


@dataclass
class Delivery:
    timeline: Timeline
    arrival_s: dict           # sid -> arrival of its first-order update at the plane root (only for those that send one)
    on_time: set              # sids whose first-order update is used
    late: list                # sids whose first-order update missed the deadline
    beacons: set              # sids every replica knows to have taken part: the size of this set divides the sum
    zo_received: set          # sids whose zeroth-order report every replica holds
    zo_dropped: list          # sids whose zeroth-order report no replica uses
    flood_s: float            # time from the start of the round until the last report has reached the last satellite
    bytes: dict               # bytes sent over "rf", "laser" and "ground" links
    tx_energy_j: np.ndarray   # energy every satellite spent sending, in joules
    components: list          # sets of planes whose roots exchanged their sums: one set of all planes when nothing fails


def plane_arms(roles, plane):
    """The two sides of a plane as paths from their far end to the root."""
    far = roles.per_plane // 2
    arms = [roles.path_to_root(roles.sid(plane, far))]
    if far + 1 < roles.per_plane:
        arms.append(roles.path_to_root(roles.sid(plane, far + 1)))
    return arms


def ground_delivery(trace, budget, times, decisions, backend, round_s, view, sites):
    """The ground-server baseline (m1, brief v2 section 6.5). For every participant the station sends the model to
    the satellite of its plane that sees a station in the round's first slot and is fewest in-plane hops away, the
    model goes along the plane to the participant; after training the update goes along the plane to the nearest
    satellite that sees a station in the last slot and down. An update that arrives after the end of the round is
    not used (the participant still counts). Ground links use the slant range to the nearest station that sees the
    satellite in that slot; the station's own transmissions cost no satellite energy."""
    from .links import GROUND_LINK, RF_TX_POWER_W, hop_delay_s
    from .scenario import slant_range_km

    roles = trace.roles
    participants = sorted(sid for sid, decision in decisions.items() if decision.participate)
    stations = list(trace.meta["ground_stations"])
    rows = [stations.index(name) for name in sites]
    sent, energy = {"rf": 0, "laser": 0, "ground": 0}, np.zeros(roles.count)
    ends = {"first": (view.first_slot, view.gs_first), "last": (view.last_slot, view.gs_last)}
    positions = {key: trace.ecef(slot) for key, (slot, _) in ends.items()}

    def ground_rate(key, sid):
        _, seen = ends[key]
        distance = min(float(slant_range_km(positions[key][sid], name)) for row, name in zip(rows, sites) if seen[row, sid])
        return GROUND_LINK.rate_bps(distance), distance

    def hops(path, size):
        for sender, receiver in zip(path, path[1:]):
            sent["rf"] += size
            energy[sender] += budget.tx_energy_j(sender, receiver, size)
        return budget.path(path, size)

    arrival, on_time = {}, set()
    for sid in participants:
        decision, plane = decisions[sid], roles.plane(sid)
        members = [roles.sid(plane, slot) for slot in range(roles.per_plane)]
        gateways = {key: [g for g in members if seen[rows][:, g].any()] for key, (_, seen) in ends.items()}
        if not gateways["first"] or not gateways["last"]:
            continue   # cannot happen: only reachable planes are invited
        down = min(gateways["first"], key=lambda g: (roles.hops_to_root(sid, roles.slot(g)), g))
        up = min(gateways["last"], key=lambda g: (roles.hops_to_root(sid, roles.slot(g)), g))
        rate, distance = ground_rate("first", down)
        model = backend.full_bytes
        sent["ground"] += model
        start = hop_delay_s(model, rate, distance) + hops(list(reversed(roles.path_to_root(sid, roles.slot(down)))), model)
        size = decision.fo_bytes + (backend.zo_bytes() if decision.zo else backend.beacon_bytes)
        back = hops(roles.path_to_root(sid, roles.slot(up)), size)
        rate, distance = ground_rate("last", up)
        sent["ground"] += size
        energy[up] += RF_TX_POWER_W * 8 * size / rate
        arrival[sid] = start + decision.tau_s + back + hop_delay_s(size, rate, distance)
        if arrival[sid] <= round_s:
            on_time.add(sid)
    reporting = {sid for sid in on_time if decisions[sid].zo}
    return Delivery(times, arrival, on_time, sorted(set(arrival) - on_time), set(participants), reporting,
                    sorted(sid for sid in participants if decisions[sid].zo and sid not in on_time), 0.0, sent, energy, [set(range(roles.planes))])


def deliver(trace, budget, times, decisions, backend, method, round_s, view=None, sites=None):
    """The outcome of a round's communication for the participants in ``decisions``. ``view`` and ``sites`` (the
    round's view of the trace, the ground stations) are what the ground-server baseline needs."""
    if method.exchange == "ground":
        return ground_delivery(trace, budget, times, decisions, backend, round_s, view, sites)
    roles = trace.roles
    participants = sorted(sid for sid, decision in decisions.items() if decision.participate)
    reporting = [sid for sid in participants if decisions[sid].zo]
    sent, energy = {"rf": 0, "laser": 0, "ground": 0}, np.zeros(roles.count)
    everyone = [list(range(roles.planes))]
    if method.exchange == "server":
        # A virtual server holds the model: nothing travels, nothing is late, nothing is spent on sending.
        senders = {sid for sid in participants if decisions[sid].fo_bytes}
        return Delivery(times, {}, senders, [], set(participants), set(reporting), [], 0.0, sent, energy, everyone)

    def account(sender, receiver, size):
        edge = trace.edge(sender, receiver)
        sent["laser" if budget.laser[edge] else "rf"] += size
        energy[sender] += budget.energy_per_byte[edge] * size

    if method.exchange == "neighbour":
        # Neighbour averaging (m3): only plane roots train; nothing goes round the ring. Every root sends its replica
        # to the roots of the two adjacent planes, and nothing is flooded. An update finished after the deadline is
        # not applied this round.
        senders = {sid: decisions[sid].tau_s for sid in participants if decisions[sid].fo_bytes}
        on_time = {sid for sid, finished in senders.items() if finished <= times.deadline_s}
        for plane in range(roles.planes):
            for neighbour in ((plane - 1) % roles.planes, (plane + 1) % roles.planes):
                account(roles.root(plane), roles.root(neighbour), backend.full_bytes)
        return Delivery(times, senders, on_time, sorted(set(senders) - on_time), set(participants), set(), [], 0.0, sent, energy,
                        [{plane} for plane in range(roles.planes)])

    # First-order updates towards the plane roots.
    cut = {sid: decisions[sid].cut for sid in participants if decisions[sid].fo_bytes}
    arrival = {sid: decisions[sid].tau_s + budget.path(roles.path_to_root(sid), decisions[sid].fo_bytes) for sid in cut}
    on_time = {sid for sid in cut if arrival[sid] <= times.deadline_s}
    for plane in range(roles.planes):
        for arm in plane_arms(roles, plane):
            lowest = None
            for sender, receiver in zip(arm, arm[1:]):
                if sender in cut:
                    lowest = cut[sender] if lowest is None else min(lowest, cut[sender])
                if lowest is not None:
                    account(sender, receiver, backend.fo_bytes(lowest))
    # Exchange between the roots: every plane sum goes both ways around the ring until each root has it.
    for plane in range(roles.planes):
        cuts = [cut[sid] for sid in on_time if roles.plane(sid) == plane]
        if not cuts:
            continue
        size = backend.fo_bytes(min(cuts))
        for direction, hops in ((1, roles.planes // 2), (-1, roles.planes - 1 - roles.planes // 2)):
            at = plane
            for _ in range(hops):
                following = (at + direction) % roles.planes
                account(roles.root(at), roles.root(following), size)
                at = following
    # The global sum from every root to the satellites of its plane.
    if on_time:
        size = backend.fo_bytes(min(cut[sid] for sid in on_time))
        for plane in range(roles.planes):
            for arm in plane_arms(roles, plane):
                for receiver, sender in zip(arm, arm[1:]):
                    account(sender, receiver, size)
    # Reports are flooded: a satellite passes a report on once over each of its links except the one it came by.
    received, dropped, flood = set(), [], 0.0
    if participants:
        ends = trace.edges.astype(int)
        delay = 8 * backend.zo_bytes() / budget.rate_bps + budget.distance_km * 1e3 / 299792458.0 + 1e-3
        graph = csr_matrix((delay, (ends[:, 0], ends[:, 1])), shape=(roles.count, roles.count))
        distance, previous = dijkstra(graph, directed=False, indices=participants, return_predecessors=True)
        nodes = np.arange(roles.count)
        links = np.bincount(ends.reshape(-1), minlength=roles.count)
        laser_links = np.bincount(ends[budget.laser].reshape(-1), minlength=roles.count)
        for row, sid in enumerate(participants):
            size = backend.zo_bytes() if decisions[sid].zo else backend.beacon_bytes
            others = nodes != sid
            came_by = trace.edge_matrix[previous[row, others], nodes[others]]
            energy[sid] += budget.node_energy_per_byte[sid] * size
            energy[others] += (budget.node_energy_per_byte[others] - budget.energy_per_byte[came_by]) * size
            over_laser = int(laser_links.sum() - budget.laser[came_by].sum())
            sent["laser"] += over_laser * size
            sent["rf"] += (int(links.sum()) - len(came_by) - over_laser) * size
            done = decisions[sid].tau_s + float(distance[row].max())
            flood = max(flood, done)
            if done > round_s:
                dropped.append(sid)   # cannot happen with the delays of this model; kept as a guard
            else:
                received.add(sid)
    return Delivery(times, arrival, on_time, sorted(set(cut) - on_time), received, {sid for sid in reporting if sid in received},
                    [sid for sid in reporting if sid not in received], flood, sent, energy, everyone)


def fault_views(delivery, faults, trace, protect, seed, r, rejected=None):
    """What every replica receives in a round with faults (experiment E3; ``ho_fl.sat.protect``), from the ideal
    ``delivery`` of the dual channel. Returns ``(assign, views)``: ``assign[plane]`` is the key of the information the
    plane's replica receives, ``None`` for a plane that receives nothing (no root and no handover); ``views[key]`` is a
    ``Delivery`` with the first-order updates, the counted participants and the zeroth-order reports of that key.

    Planes whose roots exchanged their sums form a connected part of the ring; a part sums the on-time updates of its
    planes. A replica holds the reports that reached its root by flooding; with protection the roots of a part
    reconcile, so all of them hold the union. Updates and reports the numerical envelope set aside (``rejected``) are
    left out; their senders still count."""
    from dataclasses import replace as replaced

    roles = trace.roles
    planes = roles.planes
    rejected = rejected or {"fo": set(), "zo": set()}
    root = {}
    for plane in range(planes):
        backbone = roles.root(plane)
        root[plane] = backbone if backbone not in faults.offline else (roles.sid(plane, 1) if protect else None)

    def linked(plane):
        following = (plane + 1) % planes
        if root[plane] is None or root[following] is None:
            return False
        if protect:
            return True   # the laser link, or a radio detour around it (or around a root that handed over)
        edge = trace.edge(roles.root(plane), roles.root(following))
        return edge not in faults.laser_down and root[plane] == roles.root(plane) and root[following] == roles.root(following)

    part, label = {}, 0
    start = next((plane for plane in range(planes) if not linked((plane - 1) % planes)), 0)   # where the ring is cut, if anywhere
    for offset in range(planes):
        plane = (start + offset) % planes
        if root[plane] is None:
            continue
        if offset and linked((plane - 1) % planes) and ((plane - 1) % planes) in part:
            part[plane] = part[(plane - 1) % planes]
        else:
            part[plane], label = label, label + 1
    participants = sorted(delivery.beacons)
    if faults.flood_loss or faults.offline:
        ends = trace.edges.astype(int)
        neighbours = {sid: [] for sid in range(roles.count)}
        for edge, (a, b) in enumerate(ends):
            neighbours[int(a)].append((int(b), edge))
            neighbours[int(b)].append((int(a), edge))
        reached = {}
        for sender in participants:
            seen, frontier = {sender}, [sender]
            while frontier:
                node = frontier.pop()
                for other, edge in neighbours[node]:
                    if other in seen or other in faults.offline:
                        continue
                    if faults.flood_loss and stable_seed(seed, "fault", "flood", r, sender, edge) / 2 ** 32 < faults.flood_loss:
                        continue
                    seen.add(other)
                    frontier.append(other)
            reached[sender] = seen
        held = {plane: {sender for sender in participants if root[plane] in reached[sender]} for plane in range(planes) if root[plane] is not None}
    else:
        held = {plane: set(participants) for plane in range(planes) if root[plane] is not None}
    if protect:   # report reconciliation between the roots of a connected part
        union = {}
        for plane, key in part.items():
            union.setdefault(key, set()).update(held[plane])
        held = {plane: union[part[plane]] for plane in held}
    assign, views = {}, {}
    for plane in range(planes):
        if root[plane] is None:
            assign[plane] = None
            continue
        key = (part[plane], frozenset(held[plane]))
        assign[plane] = key
        if key not in views:
            members = {other for other, value in part.items() if value == part[plane]}
            on_time = {sid for sid in delivery.on_time if roles.plane(sid) in members and sid not in rejected["fo"]}
            reports = set(held[plane])
            views[key] = replaced(delivery, on_time=on_time, beacons=reports,
                                  zo_received={sid for sid in delivery.zo_received if sid in reports and sid not in rejected["zo"]},
                                  components=[members])
    return assign, views
