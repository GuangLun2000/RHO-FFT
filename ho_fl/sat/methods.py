"""The methods of the comparison as sets of switches (brief v2, section 6.4).

    m0  ideal centralised training: every invited satellite backpropagates through the whole model and a virtual
        server averages; no memory, energy or link constraint. The upper bound.
    m2  in-orbit first-order training: every participant must backpropagate through the whole model, so only the
        satellites whose memory allows that (the backbone satellites) take part; plane sums are exchanged exactly.
    m4  zeroth-order flooding: every block of every satellite is forward-only (the head of a vision task is still
        trained by backpropagation, otherwise a randomly initialised head could not be trained at all).
    m7  the full method: the cut follows the class and the memory state of the satellite and moves up when the
        first-order update would miss the deadline; both channels; protection.

All of them average with the rule of HO-FL (sum over the participants divided by their number) and differ in who
takes part, where the cut is and whether the zeroth-order part exists. m1, m3, m5 and m6 follow in milestone P-S4.

Variants change single switches of a method (``resolve``). They exist because of what the session of 2026-11-25
measured (docs/reports/P-S3.md, section 4.3): the divide-by-everyone rule shrinks the first-order step of a block
to the share of the participants that can backpropagate through it (39% in the lowest blocks of the full method),
and a zeroth-order update along random directions is a vector as long as a first-order update with next to no
direction in it (cosine 0.0005 to the first-order part).

    fo_mean     the first-order sum of a tensor is divided by the number of participants that sent a first-order
                update for it, not by everyone: a block keeps its full first-order step however many satellites
                cannot backpropagate through it. The same arithmetic as before where everyone sends one (m0, m2).
    zo_zeroed   what the zeroth-order part would add to the model is left out; who takes part, what they compute
                and what is divided by what stay as they are (the control of section 6.7 of the brief).
    line        the forward-only budget is spent on one question forward passes answer well: how far to go. A
                satellite without backpropagation (cut at the model depth) evaluates its loss on its own batches at
                the model it received and one and two more of the previous global update further, and floods the
                three numbers; every replica fits a parabola to the pooled numbers and extends the round's update
                along the previous one towards the measured minimum, by at most one previous update
                (``aggregate.step_length``, ``extension``): a momentum with a measured coefficient.
                Satellites that backpropagate through part of the model leave the blocks below their cut alone. With
                ``zo_zeroed`` the probes are still taken and logged, and the extension is left out.

Variants added on 2026-12-04 (docs/reports/P-S4.md, section 4.2: the claim "the forward-only satellites decide how
far to go" needs two controls, and the class held by forward-only satellites alone was not learnt by any method):

    line_b      the step-length search of ``line``, measured by the backbone satellites (cut 0) on their own
                batches instead of the forward-only ones: the same three losses, the same extension rule. A
                backbone satellite then floods a report as well and spends q forward passes per batch more.
                Forward-only satellites train the head of a vision task and send their header only.
    mom50       a fixed coefficient instead of a measured one: every round adds 0.5 (``mom90``: 0.9) of the
    mom90       previous step to the fresh one (heavy-ball momentum on the replicas). With ``line`` the probes are
                still taken and logged, and the fixed coefficient replaces the measured extension.
    head_rows   the rows of the classification head (one per class) are averaged over the participants that saw
                the class in this participation's batches; the rows of the classes a participant did not see are
                left out of its update. Without it every participant without examples of a class pushes that
                class's output down at full strength (AdamW normalises the step), which is how a class held by a
                few satellites is never learnt. The principle of ``fo_mean`` applied to the rows of the head.
                Vision task only (the text task has no head).

Methods and controls added on 2026-12-05 (brief v2, sections 6.4 and 6.7; docs/reports/P-S4.md, section 8):

    m1          ground-server HO-FL (brief v2, section 6.5): a ground station is the server. Only planes that see a
                station in the round's first and last slot take part; the model goes up to a visible satellite and
                along the plane to each participant, the update back along the plane and down; what arrives after
                the end of the round is not used. Cuts as in m6 (fixed), zeroth-order part on, no protection.
                Variant ``fill`` scales the invitation probabilities by planes / reachable planes (brief: m1_fill).
    m3          neighbour averaging (DFedSat): as m2, only backbone satellites train, but nothing is summed over the
                laser ring: every plane keeps its own replica, applies its own backbone satellite's update and then
                averages with the replicas of the two adjacent planes (brief v2, section 6.6). Its replicas differ,
                and an evaluation reports their mean over the planes and how far apart they are.
    m5          per-node hybrid (HDO): the dual channel of the full method, but a satellite is either first-order
                through the whole model (backbone) or forward-only through all blocks (hybrid and forward-only
                satellites; the head of a vision task is still trained by backpropagation).
    m6          the static version of the full method: the cut of a hybrid satellite is its imaging cut at all
                times and never moves up; a first-order update that misses the deadline is dropped.
    fo_only     every zeroth-order part is switched off (brief: m7_fo_only): hybrid satellites train the blocks
                above their cut and leave the others alone; forward-only satellites train the head of a vision
                task and do not take part in a text task, where they would have nothing to train.

Variant added on 2026-12-05, from the step grids of hpc2 and hpc4 (colab_results_feedback/4_HPC_results/hpc2/分析.md):

    restart     with a search and a fixed coefficient (``line,mom90``): the coefficient is added in a round only when
                the pooled probes say the loss still falls along the previous step (``step_length`` finds a positive
                ``alpha``); when they say it now rises, or say nothing, the round adds none of the previous step and
                the momentum starts again from the fresh step. The forward-only satellites then do not size the
                step; they decide when the accumulated step has to be dropped (the gradient restart of accelerated
                methods, tested here with forward passes only). Why: a fixed 0.9 is the most accurate rule at small
                server steps and diverges from step 10 on; the measured extension is safe at every step but turns
                itself off often at small ones.
    trend       with a search (``line``): the forward-only satellites probe, and the search extends, along a running
                average of the past steps (each round keeps 0.9 of the old average and adds 0.1 of the step just
                applied) instead of along the last step alone. Why (hpc7, colab_results_feedback/4_HPC_results/hpc7/
                分析.md): at the steps where a fixed 0.9 is most accurate the probes along the last step say "uphill"
                in 81 to 97 % of the rounds, because the last step swings across the valley; momentum gains from the
                part of the steps that stays the same from round to round. The average keeps that part and cancels
                the swings, so the probes can see it and size the extension along it, and still stop it when the
                model would go uphill. Nothing more is sent: every satellite forms the average from the models it
                receives.
    back        with a search (``line``): the forward-only satellites probe one previous step behind the model they
                received, at it and one step ahead (-1, 0, 1 instead of 0, 1, 2), so the search also sees when the
                last step went too far, and the extension may then take back up to one previous step: the measured
                coefficient lies in [-1, 1] instead of [0, 1]. Why (hpc3, colab_results_feedback/4_HPC_results/
                hpc3/分析.md, and hpc18): with scarce backbone satellites on EuroSAT the revised method swings and
                sometimes collapses (93 % to 19 % within three simulated hours) while every probe says "uphill" and
                the search can only add nothing; a step that went too far stays. Forward passes at the previous model
                tell whether the last step raised the loss, and a share of it is undone in the next round. Nothing
                more is sent and the probes cost the same three forward passes per batch.
    fo_shrink   in place of ``fo_mean``: the mean of the n first-order updates of a tensor is shrunk by n / (n + B),
                where B is the noise scale of the round (McCandlish et al. 2018: how many updates it takes before
                their mean holds as much signal as noise), measured from the spread of the participants' own updates
                (``aggregate.noise_scale``); never below the share n / N the rule of HO-FL gives it. A block that
                many satellites sent keeps nearly its mean; one that one or two sent in a noisy round moves towards
                the rule of HO-FL. Why (hpc20 and hpc21, colab_results_feedback/4_HPC_results/hpc20/分析.md): the mean
                over the senders is right in orbit, where the lowest blocks have six senders a round, and wrong on
                the ground, where they have one in 42 % of the rounds (the revised aggregation on a ground server
                loses 3.4 points to HO-FL's rule); with scarce backbone satellites a round with a single sender for
                the lower blocks precedes every collapse found so far. Each sender adds one squared norm per tensor
                to its update (summed along the same path as the update; not counted in the bytes).
    no_z        the forward-only satellites do not take part at all (brief: m7_no_z).
    orbit_avg   evaluations also read the model a satellite would serve: every replica averaged over about one orbital
                period (an exponential moving average whose time constant is the period, ``engine.Averages``).
                Training never reads it, so a run with it trains exactly as the run without it. Why (hpc6, hpc10,
                hpc25): with uneven data within the planes, curves of every federated method swing by 9 points
                (EuroSAT) to 22 points (HumAID) over the last six evaluations while the centralised ideal swings by
                1 to 13, so a single last evaluation decides a comparison by when it falls. Who takes part follows the
                orbit, and so does the swing; an average over a period should not.
    hmore       the memory of a hybrid satellite, one ladder step more (hmore: idle cut 0, imaging cut 3 of 12 ViT
    hless       blocks) or less (hless: 6 and 9; hless2: 9 and 12): how much the depth a hybrid satellite can
    hless2      backpropagate through is worth. A sensitivity study of the hardware assumption, not a method.
    ztop        EXPLORATORY, CHANGES A HARDWARE ASSUMPTION: forward-only satellites backpropagate through the top
                blocks (the highest cut of the ladder below the model depth: 9 of 12 ViT blocks, 24 of 28 Qwen
                blocks), so that their data can reach the features and not only the head. The brief models them as
                inference chips without backpropagation; results with it answer "what if they could", nothing more.

Variant added on 2026-12-05, evening (colab_results_feedback/5_HPC_resluts_2/晚间总结.md, section 4):

    pick        with a search of the forward-only satellites (``line``) and the served average (implied): those
                satellites also evaluate their probed batches at the served average of their replica, and every
                replica serves whichever of the two models (itself or its average over one orbital period) had the
                lower pooled loss in the round's measurements; a group without measurements keeps its last choice
                (at first the average). Training never reads the choice; evaluations report the chosen model next to
                the two others (``picked_*``). Each prober spends one forward pass per measured batch more. Why: the
                forward-only satellites' data add next to no accuracy even with exact gradients (hpc10, hpc79), and
                forward passes measure a few numbers well; picking, at every evaluation, the model with the lower test
                loss raised the all-day mean of the main comparison's runs by 0.7 to 1.5 points (offline). The
                measurements are taken next to the probes and are not reached by the faults of E3.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    cut_rule: str       # "zero": cut 0 for everyone; "depth": cut L for everyone; "table": by class and memory state;
                        # "node": 0 for backbone satellites, L for the others; "static": 0, the imaging cut, L by class
    zo: bool            # participants run the zeroth-order part below their cut
    exchange: str       # "server": a virtual server, no network; "orbit": plane sums, laser ring, broadcast and flooding;
                        # "neighbour": every plane root averages its replica with those of the two adjacent planes;
                        # "ground": a ground station is the server, reached through the satellites it sees
    feasibility: bool   # energy and memory decide whether an invited satellite can take part
    c1: bool            # orbit-aware configuration: the cut moves up the ladder when the update would be late
    c3: bool            # protection measures (their checks arrive with the faults in milestone P-S4)
    fo_average: str = "all"   # what the first-order sum of a tensor is divided by: "all" counted participants, its "senders",
                              # or its senders plus the round's noise scale, at most all ("shrunk")
    zo_weight: float = 1.0    # weight of the zeroth-order part in the update; 0 leaves it out
    zo_search: bool = False   # forward-only satellites probe the step length along the previous update (variant "line")
    prober: str = "forward_only"   # who probes for the search: satellites without backpropagation, or the "backbone" (cut 0)
    momentum: float = 0.0     # fixed share of the previous step added to every round's step; replaces a measured one
    head_rows: bool = False   # every row of the head is averaged over the participants that saw its class
    exclude: tuple = ()       # classes of satellites that never take part (variant "no_z")
    z_top: bool = False       # forward-only satellites backpropagate through the top blocks (exploratory variant "ztop")
    fill: bool = False        # ground server: invitation probabilities scaled up to the number of reachable planes (m1_fill)
    h_shift: int = 0          # hybrid satellites' memory: their cuts move this many ladder steps (-1: more blocks first-order)
    restart: bool = False     # with a search and a fixed coefficient: none of the previous step when the probes say uphill
    trend: float = 0.0        # with a search: probe and extend along an average of past steps, keeping this share of it each round
    back: bool = False        # with a search: probe one previous step behind, at and ahead of the model; the extension may undo a step
    served_average: bool = False   # evaluations also read every replica averaged over one orbital period (variant "orbit_avg")
    probe_batches: int = 0    # with a search: the prober measures on this many of its participation's batches; 0: all E
                              # (variant "probe1": the first; the simulated clock and energy still charge the whole probe)
    serve_pick: bool = False  # with a search: the probers also measure the served average; each replica serves the lower (variant "pick")

    @property
    def upstream_rule(self):
        """Whether a round is aggregated exactly as upstream HO-FL does: one sum, divided by the participants."""
        return (self.fo_average == "all" and self.zo_weight == 1.0 and not self.zo_search and not self.momentum
                and not self.head_rows)

    def probes(self, cut, depth):
        """Whether a participant with this cut takes part in the step-length search: it measures three losses and
        floods them in a report of the zeroth-order format."""
        if not (self.zo and self.zo_search):
            return False
        return cut == 0 if self.prober == "backbone" else cut >= depth


METHODS = {
    "m0": Method("m0", "ideal centralised", "zero", False, "server", False, False, False),
    "m2": Method("m2", "in-orbit first-order", "zero", False, "orbit", True, False, True),
    "m4": Method("m4", "zeroth-order flooding", "depth", True, "orbit", True, False, True),
    "m7": Method("m7", "RHO-FFT", "table", True, "orbit", True, True, True),
    "m1": Method("m1", "ground-server HO-FL", "static", True, "ground", True, False, False),
    "m3": Method("m3", "neighbour averaging", "zero", False, "neighbour", True, False, True),
    "m5": Method("m5", "per-node hybrid", "node", True, "orbit", True, False, True),
    "m6": Method("m6", "RHO-FFT static", "static", True, "orbit", True, False, True),
}

VARIANTS = {
    "fo_mean": {"fo_average": "senders"},
    "zo_zeroed": {"zo_weight": 0.0},
    "line": {"zo_search": True},
    "line_b": {"zo_search": True, "prober": "backbone"},
    "mom50": {"momentum": 0.5},
    "mom90": {"momentum": 0.9},
    "head_rows": {"head_rows": True},
    "fo_only": {"zo": False},
    "no_z": {"exclude": ("Z",)},
    "ztop": {"z_top": True},
    "fill": {"fill": True},
    "hmore": {"h_shift": -1},
    "hless": {"h_shift": 1},
    "hless2": {"h_shift": 2},
    "restart": {"restart": True},
    "trend": {"trend": 0.9},
    "back": {"back": True},
    "fo_shrink": {"fo_average": "shrunk"},
    "orbit_avg": {"served_average": True},
    "probe1": {"probe_batches": 1},
    "pick": {"serve_pick": True, "served_average": True},
}
# Variants that cannot be combined: two searches, two fixed coefficients, and a fixed coefficient on a search whose
# extension is switched off (``zo_zeroed`` with a search leaves the extension out; which of the two would hold?).
EXCLUSIVE = (("line", "line_b"), ("mom50", "mom90"), ("hmore", "hless"), ("hmore", "hless2"), ("hless", "hless2"),
             ("fo_mean", "fo_shrink"))


def resolve(key, variants=()):
    """The method ``key`` with the switches of the given variants; names that are not method variants (the data
    variant ``zonly``) are ignored. Raises ``ValueError`` for a variant that has nothing to act on."""
    method = METHODS[key]
    chosen = [name for name in variants if name in VARIANTS]
    for pair in EXCLUSIVE:
        if all(name in chosen for name in pair):
            raise ValueError(f"Variants {pair[0]!r} and {pair[1]!r} exclude each other")
    searched = any(name in chosen for name in ("line", "line_b"))
    if searched and "zo_zeroed" in chosen and any(name in chosen for name in ("mom50", "mom90")):
        raise ValueError("A fixed coefficient and a switched-off extension exclude each other")
    if "restart" in chosen and not (searched and any(name in chosen for name in ("mom50", "mom90"))):
        raise ValueError("Variant 'restart' drops a fixed coefficient when the search's probes say uphill: it needs a search and mom50 or mom90")
    if "trend" in chosen and not (searched and not any(name in chosen for name in ("mom50", "mom90", "zo_zeroed"))):
        raise ValueError("Variant 'trend' moves the direction a search measures and extends along: it needs a search whose extension is used "
                         "(no fixed coefficient, no zo_zeroed)")
    if "back" in chosen and not (searched and "trend" not in chosen and not any(name in chosen for name in ("mom50", "mom90", "zo_zeroed"))):
        raise ValueError("Variant 'back' lets a search take back part of the last step: it needs a search whose extension is used "
                         "(no fixed coefficient, no zo_zeroed) and is not combined with trend")
    if "pick" in chosen and not ("line" in chosen and not any(name in chosen for name in ("ztop", "no_z"))):
        raise ValueError("Variant 'pick' lets the forward-only satellites that probe the step choose the served model: it needs line "
                         "and forward-only satellites that probe (no ztop, no no_z)")
    if "probe1" in chosen and not searched:
        raise ValueError("Variant 'probe1' shortens the probes of a step-length search: it needs line or line_b")
    if "fo_only" in chosen and any(name in chosen for name in ("zo_zeroed", "line_b")):
        raise ValueError("fo_only switches the zeroth-order part off; zo_zeroed and line_b have nothing left to act on")
    for name in chosen:
        if name in ("zo_zeroed", "line", "line_b", "fo_only") and not method.zo:
            raise ValueError(f"Variant {name!r} needs a method with a zeroth-order part; {key} has none")
        if name == "fill" and method.exchange != "ground":
            raise ValueError("Variant 'fill' belongs to the ground-server method m1")
        if name in ("hmore", "hless", "hless2") and method.cut_rule != "table":
            raise ValueError(f"Variant {name!r} moves the memory-driven cuts of hybrid satellites; {key} does not use them")
        if name in ("no_z", "ztop") and method.cut_rule in ("zero",):
            raise ValueError(f"Variant {name!r} acts on forward-only satellites; in {key} none of them backpropagates less than the others")
        method = replace(method, **VARIANTS[name])
    if chosen:
        method = replace(method, label=f"{method.label} [{', '.join(sorted(chosen))}]")
    return method
