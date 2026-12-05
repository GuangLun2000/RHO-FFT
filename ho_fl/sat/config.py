"""Configuration of the satellite scenario (brief v2, section 8.1 and appendix B).

``SatConfig`` describes one run. The functions reused from ``ho_fl`` (optimizer, hybrid step, replay, model
loading) expect the upstream ``Config``; ``SatConfig.train_config`` builds the one they see.
"""
import argparse
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from ..config import Config
from .methods import resolve as resolve_method

CLASSES = ("B", "H", "Z")   # backbone, hybrid (GPU) and forward-only (inference chip) satellites; tier 0, 1, 2

# Constellations as Walker-delta inclination: N / P / F at one altitude.
SCENARIOS = {
    "s1": {"planes": 12, "per_plane": 10, "phasing": 1, "inclination_deg": 53.0, "altitude_km": 550.0},
    "s2": {"planes": 72, "per_plane": 22, "phasing": 1, "inclination_deg": 53.0, "altitude_km": 550.0},
    # Twice s1's planes with s1's planes, classes and orbit (added on 2026-12-05): the scale study of training.
    "s3": {"planes": 24, "per_plane": 10, "phasing": 1, "inclination_deg": 53.0, "altitude_km": 550.0},
    # Half s1's planes with s1's planes, classes and orbit (added on 2026-12-05, evening): the third point of the scale study.
    "s4": {"planes": 6, "per_plane": 10, "phasing": 1, "inclination_deg": 53.0, "altitude_km": 550.0},
}
TRAINED_SCENARIOS = ("s1", "s3", "s4")   # s2 serves the topology computation only

# Ground stations as (latitude, longitude) in degrees. The first one is the default single station.
GROUND_STATIONS = {
    "cambridge": (52.2, 0.1),
    "punta_arenas": (-53.2, -70.9),
    "hartebeesthoek": (-25.9, 27.7),
}

# Pinned sources: (Hugging Face identifier, revision). HumAID comes from the per-event release because the
# pooled release (QCRI/HumAID-all) has no event field; the 19 event subsets add up to the same three splits.
SOURCES = {
    "humaid": ("QCRI/HumAID-events", "2e7ea23332006f075068b90d401b178d847b447a"),
    "eurosat": ("timm/eurosat-rgb", "b4e28552cd5f3932b6abc37eb20d3e84901ad728"),
    "vit": ("google/vit-base-patch16-224-in21k", "b4569560a39a0f1af58e3ddaf17facf20ab919b0"),
    "resisc45": ("timm/resisc45", "fe12fc5f1b7606543b0355eda392f1ddc54625c6"),
    # ViT-L/16 pre-trained on ImageNet-21k (added on 2026-12-05, evening): the vision task on a model about 3.5 times the size
    "vitl": ("google/vit-large-patch16-224-in21k", "6074eaf2211423e928c93b93ef773d5da618aa7e"),
}
VISION_MODELS = ("vit", "vitl")   # model keys whose checkpoint is SOURCES[key]


@dataclass(frozen=True)
class Task:
    key: str
    kind: str          # "text": causal LM with verbalizers; "vision": ViT with a trainable classification head
    model: str         # model key: enters the direction seeds and, for text, selects config.SPECS[model]
    dataset: str
    depth: int         # number of transformer blocks L
    ladder: tuple      # cuts of a hybrid satellite, lowest first: idle, imaging, one more step, L
    lr: float          # client learning rate, fixed per task
    t_fwd: float       # nominal seconds of one forward pass of a batch through all blocks (not a measurement)
    max_length: int = 0

    @property
    def cut_idle(self):
        return self.ladder[0]

    @property
    def cut_imaging(self):
        return self.ladder[1]


TASKS = {
    "t1": Task("t1", "text", "qwen", "humaid", 28, (8, 16, 24, 28), 1e-5, 0.04, max_length=192),
    "t2": Task("t2", "vision", "vit", "eurosat", 12, (3, 6, 9, 12), 1e-4, 0.01),
    # RESISC45: the harder image task of gate G3, the same model and settings as T2 (added on 2026-12-05)
    "t3": Task("t3", "vision", "vit", "resisc45", 12, (3, 6, 9, 12), 1e-4, 0.01),
    # HumAID on SmolLM3-3B (added on 2026-12-05): T1 on a model twice the size; data, prompts, partition, batches and
    # client step as T1, the cuts of upstream HO-FL for this model (ho_fl.config.SPECS)
    "t4": Task("t4", "text", "smollm3", "humaid", 36, (9, 18, 27, 36), 1e-5, 0.08, max_length=192),
    # Added on 2026-12-05, evening, as explorations of model size. T5: HumAID on Qwen2.5-3B (ho_fl.sat.models), T1's
    # family at T4's depth, with T4's cuts and nominal forward time. T6: RESISC45 on ViT-L/16 (24 blocks), T3's data
    # and client step, the cuts at the same quarters of the depth, a nominal forward time 3.5 times ViT-B's (its FLOPs).
    "t5": Task("t5", "text", "qwen3b", "humaid", 36, (9, 18, 27, 36), 1e-5, 0.08, max_length=192),
    "t6": Task("t6", "vision", "vitl", "resisc45", 24, (6, 12, 18, 24), 1e-4, 0.035),
    # T7: HumAID on Qwen2.5-0.5B (24 blocks), the small end of the scan of T1's family; nominal forward time in proportion
    # to the parameters outside the embeddings (0.36 of Qwen2.5-1.5B's 1.31 billion)
    "t7": Task("t7", "text", "qwen05b", "humaid", 24, (6, 12, 18, 24), 1e-5, 0.011, max_length=192),
}
# Trainable parameters of the real models: (LoRA parameters per block, parameters of the head). A run takes its
# sizes from the loaded model; these are for tables that are computed without loading one.
NOMINAL_PARAMETERS = {"t1": (38912, 0), "t2": (24576, 7690), "t3": (24576, 34605), "t4": (53248, 0), "t5": (51200, 0), "t6": (32768, 46125), "t7": (22528, 0)}

# The same tasks on the synthetic assets of ``ho_fl.sat.testing``: 12-block models, so the cut table is T2's.
TINY_TASKS = {
    "t1": Task("t1", "text", "opt", "humaid", 12, (3, 6, 9, 12), 1e-5, 0.04, max_length=32),
    "t2": Task("t2", "vision", "vit", "eurosat", 12, (3, 6, 9, 12), 1e-4, 0.01),
    "t3": Task("t3", "vision", "vit", "resisc45", 12, (3, 6, 9, 12), 1e-4, 0.01),   # uses the tiny EuroSAT images
    "t4": Task("t4", "text", "opt", "humaid", 12, (3, 6, 9, 12), 1e-5, 0.08, max_length=32),
    "t5": Task("t5", "text", "opt", "humaid", 12, (3, 6, 9, 12), 1e-5, 0.08, max_length=32),
    "t6": Task("t6", "vision", "vit", "resisc45", 12, (3, 6, 9, 12), 1e-4, 0.035),
    "t7": Task("t7", "text", "opt", "humaid", 12, (3, 6, 9, 12), 1e-5, 0.011, max_length=32),
}


@dataclass(frozen=True)
class ClassSpec:
    slowdown: float          # compute time relative to a backbone satellite
    power_sun_w: float       # compute power cap in sunlight
    power_eclipse_w: float   # compute power cap in eclipse
    battery_wh: float        # 0: the battery is not accounted (backbone satellites)
    solar_w: float           # solar input in sunlight
    bus_w: float             # platform load, always on


CLASS_SPECS = {
    "B": ClassSpec(1.0, 1000.0, 300.0, 0.0, 0.0, 0.0),
    "H": ClassSpec(30.0, 40.0, 10.0, 100.0, 80.0, 30.0),
    "Z": ClassSpec(150.0, 10.0, 0.0, 40.0, 25.0, 10.0),
}

METHODS = ("m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7")   # every method of the brief
DATA_VARIANTS = ("zonly",)           # another partition of the data (section 7.3)
# How alike the planes' data are (SatConfig.plane_mix, added on 2026-12-05, evening): "alike" gives every plane
# the overall mix, "apart" makes the planes very different (datasets.PLANE_MIX); level two stays as it is.
PLANE_MIXES = ("alike", "apart")
METHOD_VARIANTS = ("fo_mean", "zo_zeroed", "line", "line_b", "mom50", "mom90", "head_rows", "fo_only", "no_z", "ztop", "fill",
                   "hmore", "hless", "hless2", "restart", "trend", "back", "fo_shrink", "orbit_avg", "probe1", "pick")   # ho_fl.sat.methods.VARIANTS
VARIANTS = DATA_VARIANTS + METHOD_VARIANTS            # the remaining variants of section 6.7 follow with E2


@dataclass
class TrainConfig(Config):
    """The upstream ``Config`` handed to reused functions. The verbalizers and the prompt length come from the
    satellite task instead of the upstream dataset table. It is built ready to use and never resolved: the
    upstream checks only know the upstream models, datasets and device count."""
    task_verbalizers: tuple = ()
    task_max_length: int = 0

    @property
    def verbalizers(self):
        return list(self.task_verbalizers)

    @property
    def max_length(self):
        return self.task_max_length

    def resolve(self):
        raise RuntimeError("TrainConfig comes from SatConfig.train_config and is not resolved")


def _default_pi():
    return {"B": 0.5, "H": 0.125, "Z": 0.1}


def _default_slowdown():
    return {name: spec.slowdown for name, spec in CLASS_SPECS.items()}


@dataclass
class SatConfig:
    task: str = "t2"
    method: str = "m7"
    variant: str = ""                 # comma-separated variants of section 6.7
    scenario: str = "s1"
    seed: int = 42
    hours: float = 24.0               # simulated time
    round_s: int = 600
    slot_s: int = 30
    deadline_s: float = 480.0         # upper bound of the collection deadline D_up
    pi: dict = field(default_factory=_default_pi)            # invitation probability per class
    E: int = 5
    q: int = 2
    batch_size: int = 16
    mu: float = 1e-2
    lr: float = 0.0                   # client learning rate; 0 takes the task's value
    server_lr: float = 1.0
    t_fwd: float = 0.0                # nominal forward time in seconds; 0 takes the task's value
    slowdown: dict = field(default_factory=_default_slowdown)
    rf_gain_dbi: float = 20.0
    laser_gbps: float = 10.0
    gs_sites: list = field(default_factory=lambda: ["cambridge"])
    satellite_alpha: float = 0.0      # within-plane Dirichlet concentration of the partition; 0 keeps the default 5
    plane_mix: str = ""               # how alike the planes' data are (PLANE_MIXES); empty keeps the default skew
    pi_ramp: float = 0.0              # invitations go linearly over the run from (1 - pi_ramp) to (1 + pi_ramp) times pi
                                      # (negative: more early, fewer late); 0 keeps them
    served_periods: float = 1.0       # time constant of the served average (variant orbit_avg), in orbital periods
    served_warm: bool = False         # the served average starts as the plain mean of the rounds so far (until that
                                      # weighs less than the exponential one) instead of from the initial model
    server_warmup_h: float = 0.0      # the server step grows linearly over the first this many simulated hours, from
                                      # 1/n of server_lr in the first round to all of it (n: the rounds in them); 0 keeps it
    solar_scale: float = 1.0          # the solar input of every satellite multiplied by this (smaller or degraded arrays)
    class_pattern: str = ""           # the class of every slot of a plane, e.g. "BZZHZZZHZZ" (roles.Roles); empty keeps
                                      # the default: B in slot 0, H in the other even slots, Z in the odd ones
    eval_every: int = 6               # rounds between evaluations: one simulated hour
    faults: str = ""                  # fault of E3, e.g. "root:3", "laser:0.3", "flood:0.1", "bitflip:0.01" (ho_fl.sat.protect)
    protect: bool = True
    output: str = "outputs/sat/run"
    # Where things come from and where they run.
    trace: str = ""                   # trace directory; empty: <cache_dir>/sat/traces/<scenario>
    manifest: str = ""                # partition file; empty: <cache_dir>/sat/manifests/<task>-<variant>-s<seed>.json
    eval_split: str = "test"          # "validation" for step-size selection
    cache_dir: str = "cache"
    model_path: str = ""
    device: str = "cuda"
    num_threads: int = 4
    eval_batch_size: int = 64
    local_files_only: bool = False
    tiny: bool = False                # synthetic assets of ho_fl.sat.testing: checks the code path, not the method
    # Training constants shared with upstream HO-FL.
    weight_decay: float = 0.0005
    eps: float = 1e-8

    @property
    def spec(self):
        return (TINY_TASKS if self.tiny else TASKS)[self.task]

    @property
    def constellation(self):
        return SCENARIOS[self.scenario]

    @property
    def satellites(self):
        return self.constellation["planes"] * self.constellation["per_plane"]

    def server_step(self, r):
        """The server step of round ``r`` (counted from 0): ``server_lr``, reached linearly over the first
        ``server_warmup_h`` simulated hours when that is set."""
        if self.server_warmup_h <= 0:
            return self.server_lr
        return self.server_lr * min(1.0, (r + 1) * self.round_s / (3600.0 * self.server_warmup_h))

    @property
    def rounds(self):
        return int(round(self.hours * 3600 / self.round_s))

    @property
    def slots_per_round(self):
        return self.round_s // self.slot_s

    @property
    def variants(self):
        return [part.strip() for part in self.variant.split(",") if part.strip()]

    @property
    def data_variant(self):
        return "zonly" if "zonly" in self.variants else "base"

    @property
    def trace_dir(self):
        """The trace of one simulated day; a run longer than a day gets a longer trace of its own (the trace is
        deterministic, so its first day is the day of the others)."""
        if self.trace:
            return Path(self.trace)
        return Path(self.cache_dir) / "sat" / "traces" / (self.scenario if self.hours <= 24 else f"{self.scenario}-{self.hours:g}h")

    @property
    def trace_hours(self):
        """Simulated hours of the trace at ``trace_dir``: one day, or the run's length when that is longer."""
        return max(24.0, float(self.hours))

    @property
    def manifest_path(self):
        if self.manifest:
            return Path(self.manifest)
        tag = "-tiny" if self.tiny else ""
        alpha = f"-sa{self.satellite_alpha:g}" if self.satellite_alpha else ""
        mix = f"-{self.plane_mix}" if self.plane_mix else ""
        scenario = "" if self.scenario == "s1" else f"-{self.scenario}"   # another constellation partitions the data anew
        return Path(self.cache_dir) / "sat" / "manifests" / f"{self.task}{tag}-{self.data_variant}{alpha}{mix}{scenario}-s{self.seed}.json"

    def resolve(self):
        if self.task not in TASKS or self.scenario not in SCENARIOS:
            raise ValueError("Unsupported task or scenario")
        if self.method not in METHODS:
            raise ValueError(f"Unsupported method {self.method!r}; implemented: {', '.join(METHODS)}")
        unknown = [name for name in self.variants if name not in VARIANTS]
        if unknown:
            raise ValueError(f"Unsupported variant {unknown}; implemented: {', '.join(VARIANTS)}")
        resolve_method(self.method, self.variants)   # a variant has to fit the method
        if ("line" in self.variants or "line_b" in self.variants) and self.q != 2:
            raise ValueError("The step-length search takes its two probes per batch from q, which has to be 2")
        if "head_rows" in self.variants and self.spec.kind != "vision":
            raise ValueError("head_rows averages the rows of a classification head; the text task has none")
        if self.scenario not in TRAINED_SCENARIOS:
            raise ValueError(f"Training is defined on scenarios {', '.join(TRAINED_SCENARIOS)}; s2 is used for the topology computation")
        if self.satellite_alpha < 0:
            raise ValueError("satellite_alpha is a positive concentration (0 keeps the default)")
        if self.plane_mix not in ("",) + PLANE_MIXES:
            raise ValueError(f"plane_mix is one of {PLANE_MIXES} (empty keeps the default skew between planes)")
        if not -1 < self.pi_ramp < 1:
            raise ValueError("pi_ramp is a fraction in (-1, 1): the invitations go from (1 - pi_ramp) to (1 + pi_ramp) times pi")
        if not self.served_periods > 0:
            raise ValueError("served_periods is the time constant of the served average in orbital periods (> 0)")
        if self.server_warmup_h < 0:
            raise ValueError("server_warmup_h is a number of simulated hours (0 keeps the server step constant)")
        if not self.solar_scale > 0:
            raise ValueError("solar_scale multiplies the solar input of every satellite (> 0; 1 keeps config.CLASS_SPECS)")
        if self.class_pattern:
            from .roles import check_pattern
            check_pattern(self.class_pattern, SCENARIOS[self.scenario]["per_plane"])
            if self.data_variant != "base":
                raise ValueError("The zonly partition deals its held-out data by the default classes; a class pattern keeps the base partition")
        if self.lr == 0:
            self.lr = self.spec.lr
        if self.t_fwd == 0:
            self.t_fwd = self.spec.t_fwd
        if min(self.E, self.q, self.batch_size, self.eval_every, self.eval_batch_size) < 1:
            raise ValueError("Counts must be positive")
        if min(self.mu, self.lr, self.server_lr, self.t_fwd, self.hours, self.laser_gbps) <= 0:
            raise ValueError("mu, lr, server_lr, t_fwd, hours and laser_gbps must be positive")
        if self.round_s % self.slot_s or self.round_s <= 0 or not 0 < self.deadline_s <= self.round_s:
            raise ValueError("A round is a whole number of slots and the deadline lies within the round")
        if abs(self.hours * 3600 / self.round_s - self.rounds) > 1e-9 or self.rounds < 1:
            raise ValueError("hours must be a whole number of rounds")
        if set(self.pi) != set(CLASSES) or not all(0 <= value <= 1 for value in self.pi.values()):
            raise ValueError("pi needs a probability for each of B, H, Z")
        if set(self.slowdown) != set(CLASSES) or not all(value > 0 for value in self.slowdown.values()):
            raise ValueError("slowdown needs a positive factor for each of B, H, Z")
        if not self.gs_sites or any(site not in GROUND_STATIONS for site in self.gs_sites):
            raise ValueError(f"gs_sites are among {sorted(GROUND_STATIONS)}")
        if self.eval_split not in {"test", "validation"}:
            raise ValueError("eval_split is test or validation")
        if self.faults:
            from .protect import parse_faults
            parse_faults(self.faults)   # raises ValueError for a form it does not know
            if resolve_method(self.method, self.variants).exchange != "orbit":
                raise ValueError("Faults are defined for the dual channel (methods with an in-orbit exchange)")
        return self

    def train_config(self, k=1, verbalizers=()):
        """The upstream ``Config`` for the reused functions; ``k`` is the number of participants of the round."""
        spec = self.spec
        return TrainConfig(model=spec.model, dataset=spec.dataset, method="hofl", beta=0.0, seed=self.seed,
                           n=self.satellites, k=k, E=self.E, q=self.q, batch_size=self.batch_size, rounds=self.rounds,
                           mu=self.mu, lr=self.lr, weight_decay=self.weight_decay, eps=self.eps,
                           model_path=self.model_path, cache_dir=self.cache_dir, output=self.output, device=self.device,
                           num_threads=self.num_threads, eval_batch_size=self.eval_batch_size,
                           evaluate_every=self.eval_every, local_files_only=self.local_files_only,
                           server_lr=self.server_lr, scenario=self.scenario,
                           task_verbalizers=tuple(verbalizers), task_max_length=spec.max_length)

    def to_dict(self):
        return asdict(self)


def parse_sat_config(argv=None, **overrides):
    """``SatConfig`` from command-line options named like its fields (``--server-lr 3``, ``--no-protect``), on top
    of an optional ``--config`` JSON file. Dictionaries and lists are given as JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    for item in fields(SatConfig):
        name = "--" + item.name.replace("_", "-")
        if item.type is bool:
            parser.add_argument(name, action=argparse.BooleanOptionalAction, default=None)
        elif item.type in (dict, list):
            parser.add_argument(name, type=json.loads, default=None)
        else:
            parser.add_argument(name, type=item.type, default=None)
    args = vars(parser.parse_args(argv))
    path = args.pop("config")
    values = json.loads(path.read_text()) if path else {}
    unknown = set(values) - {item.name for item in fields(SatConfig)}
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    values.update({key: value for key, value in args.items() if value is not None})
    values.update(overrides)
    return SatConfig(**values).resolve()
