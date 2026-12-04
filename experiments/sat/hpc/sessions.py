"""The runs of the HPC sessions, as data: what each run is, what the report does with it.

A session is a list of training runs (``Run``) and what its report reads from them: the selection of the server
step (``Tuning``, brief v2 section 10.2) and questions answered by pairs of runs (``Question``). This module is plain
data and pure functions (it imports nothing heavy), so the tests check the lists without running anything and the
launcher plans a session without loading torch.

A configuration is named by what it is (``CONFIGS``); a run directory by its task and data split, its configuration
and what else differs (server step, seed, invitation probability of the backbone satellites, the head rule).
"""
from dataclasses import dataclass, field

TASK_NAMES = {"t1": "HumAID", "t2": "EuroSAT"}
DEFAULT_PI = {"B": 0.5, "H": 0.125, "Z": 0.1}   # SatConfig's invitation probabilities (brief v2, section 1.2)

# key -> (method, variants, what it is in plain words)
CONFIGS = {
    "ideal": ("m0", "", "理想中心化"),
    "backbone": ("m2", "", "只让强星训练"),
    "zo_flood": ("m4", "", "纯零阶泛洪"),
    "full": ("m7", "", "完整方法（实现说明里的规则）"),
    "revised": ("m7", "fo_mean,line", "修订后的方法"),
    "revised_nosearch": ("m7", "fo_mean,line,zo_zeroed", "修订后的方法，不用测出的步长"),
    "revised_bprobe": ("m7", "fo_mean,line_b", "修订后的方法，改由强星测步长"),
    "revised_fixed50": ("m7", "fo_mean,line,mom50", "修订后的方法，不用测出的步长、每轮固定加 0.5 个上一轮的更新"),
    "revised_fixed90": ("m7", "fo_mean,line,mom90", "修订后的方法，不用测出的步长、每轮固定加 0.9 个上一轮的更新"),
    "backbone_mom50": ("m2", "mom50", "只让强星训练，每轮固定加 0.5 个上一轮的更新"),
    "backbone_mom90": ("m2", "mom90", "只让强星训练，每轮固定加 0.9 个上一轮的更新"),
    "full_fomean": ("m7", "fo_mean", "完整方法，一阶按送来的人数平均"),
    "full_fomean_nozo": ("m7", "fo_mean,zo_zeroed", "完整方法，一阶按送来的人数平均、零阶不计入更新"),
    "zo_flood_nozo": ("m4", "zo_zeroed", "纯零阶泛洪，零阶不计入更新（只训分类头）"),
}

# The method study of 2026-11-26 (Colab) and 2026-12-04 (Zenith, job 42521190): its run directories under
# study/ and the hpc1 runs with the same settings (EuroSAT, 24 simulated hours, server step 1, seed 42, validation).
# hpc1 repeats all eleven, so its new runs are compared with runs whose numbers are known, on the same kind of GPU.
STUDY_1204 = (("t2-m2", "t2-backbone"), ("t2-m7-line", "t2-revised"), ("t2-m7-line-zo_zeroed", "t2-revised_nosearch"),
              ("t2-m7", "t2-full"), ("t2-m7-fo_mean", "t2-full_fomean"), ("t2-m7-fo_mean-zo_zeroed", "t2-full_fomean_nozo"),
              ("t2z-m2", "t2z-backbone"), ("t2z-m7-line", "t2z-revised"), ("t2z-m7-line-zo_zeroed", "t2z-revised_nosearch"),
              ("t2z-m0", "t2z-ideal"), ("t2-m4-zo_zeroed", "t2-zo_flood_nozo"))

# Wall minutes of a run of 24 simulated hours on one GPU by itself (Zenith MI355X, 2026-12-04, without the start-up;
# HumAID from the A100 estimate of docs/reports/P-S4.md). Only the order of the queue and the projection depend on it.
MINUTES_PER_DAY = {"t1": 45.0, "t2": 4.0}
SLOWER = {"m4": 1.4}   # every participant forward-only: more forward passes per participation


@dataclass(frozen=True)
class Run:
    label: str
    task: str
    config: str
    seed: int = 42
    hours: float = 24.0
    server_lr: float = 1.0
    eval_split: str = "validation"
    zonly: bool = False          # one class only on forward-only satellites (data variant of section 7.3)
    head_rows: bool = False      # the rows of the head averaged over the participants that saw the class
    pi_b: float = None           # invitation probability of the backbone satellites; None keeps 0.5

    @property
    def method(self):
        return CONFIGS[self.config][0]

    @property
    def variant(self):
        parts = (["zonly"] if self.zonly else []) + [part for part in CONFIGS[self.config][1].split(",") if part]
        return ",".join(parts + (["head_rows"] if self.head_rows else []))

    def fields(self):
        """The ``SatConfig`` fields of the run (the cache, the device and the output come from the launcher)."""
        values = {"task": self.task, "method": self.method, "variant": self.variant, "seed": self.seed, "hours": self.hours,
                  "server_lr": self.server_lr, "eval_split": self.eval_split}
        if self.pi_b is not None:
            values["pi"] = {**DEFAULT_PI, "B": self.pi_b}
        return values

    def describe(self):
        """The run in plain words, as the report names it."""
        data = TASK_NAMES[self.task] + ("（River 只在推理芯片卫星上）" if self.zonly else "")
        extra = [f"{self.hours:g} 个仿真小时", f"服务器步长 {self.server_lr:g}", f"种子 {self.seed}"]
        if self.head_rows:
            extra.insert(0, "分类头按类别平均")
        if self.pi_b is not None:
            extra.insert(0, f"强星受邀概率 {self.pi_b:g}")
        return f"{data} · {CONFIGS[self.config][2]} · " + "，".join(extra)

    def resources(self):
        """Files a run creates on first use and others then read: the trace, the task's prepared data, the
        partition of its split and seed. The launcher lets one run create each of them before others start."""
        return ("trace", f"task:{self.task}", f"partition:{self.task}:{'zonly' if self.zonly else 'base'}:{self.seed}")

    def expected_minutes(self):
        return MINUTES_PER_DAY[self.task] * self.hours / 24.0 * SLOWER.get(self.method, 1.0)


@dataclass(frozen=True)
class Tuning:
    """The server step of one configuration on one task: the runs that differ only in it."""
    task: str
    config: str
    labels: tuple        # ((server_lr, label), ...), smallest step first


@dataclass(frozen=True)
class Question:
    text: str            # the question in plain words
    pairs: tuple         # ((label of the run asked about, label of the run it is compared with), ...)
    held_out: bool = False   # also compare the accuracy on the class held by forward-only satellites alone


@dataclass(frozen=True)
class Session:
    name: str
    title: str
    runs: tuple
    tunings: tuple = ()
    questions: tuple = ()
    notes: tuple = field(default=())   # sentences the report repeats under its title
    previous: tuple = ()               # ((directory of an earlier run under study/, label of the run repeating it), ...)

    def run(self, label):
        return next(run for run in self.runs if run.label == label)


def tag(task, zonly=False):
    return task + ("z" if zonly else "")


def run_label(task, config, *, zonly=False, head_rows=False, server_lr=None, seed=None, pi_b=None, prefix=""):
    parts = [prefix + tag(task, zonly), config]
    if head_rows:
        parts.append("hr")
    if pi_b is not None:
        parts.append(f"pib{pi_b:g}")
    if server_lr is not None:
        parts.append(f"lr{server_lr:g}")
    if seed is not None:
        parts.append(f"s{seed}")
    return "-".join(parts)


# Server steps tried for every configuration (brief v2, section 10.2: 1, 3 and 10; 30 when 10 is best). The run with
# 30 is made up front, because a run costs minutes on the HPC; the selection rule decides whether it counts.
STEPS = (1.0, 3.0, 10.0, 30.0)
TUNE_HOURS = 12.0
TUNED = {"t2": ("ideal", "backbone", "zo_flood", "full", "revised", "revised_nosearch"),
         "t1": ("ideal", "backbone", "zo_flood", "revised", "revised_nosearch")}


def hpc1():
    """First HPC session (planned for 2026-12-05): the server step of every configuration on both tasks, the
    controls the claim about the step-length search needs, and the rule for the rows of the head."""
    runs, tunings = [], []
    for task, configs in TUNED.items():
        for config in configs:
            labels = []
            for step in STEPS:
                runs.append(Run(run_label(task, config, server_lr=step, prefix="tune-"), task, config, hours=TUNE_HOURS, server_lr=step))
                labels.append((step, runs[-1].label))
            tunings.append(Tuning(task, config, tuple(labels)))

    def day(config, **switches):
        return Run(run_label("t2", config, **switches), "t2", config, **switches)

    controls = [day(config) for config in ("backbone", "revised", "revised_nosearch", "revised_bprobe", "revised_fixed50",
                                           "revised_fixed90", "backbone_mom50", "backbone_mom90")]
    river = [day(config, zonly=True, head_rows=rows) for config in ("ideal", "backbone", "revised", "revised_nosearch") for rows in (False, True)]
    usual = [day(config, head_rows=True) for config in ("backbone", "revised")]
    repeat = [day(config) for config in ("full", "full_fomean", "full_fomean_nozo", "zo_flood_nozo")]   # the rest of the 12-04 study
    runs += controls + river + usual + repeat
    t2 = lambda config, **switches: run_label("t2", config, **switches)   # noqa: E731
    questions = (
        Question("由推理芯片卫星测步长，还是由强星测：哪个更好？（只差谁来测）",
                 ((t2("revised"), t2("revised_bprobe")),)),
        Question("测出来的步长，比每轮固定加同一个比例的上一轮更新好吗？（同样的训练和探测，只差系数从哪来）",
                 ((t2("revised"), t2("revised_fixed50")), (t2("revised"), t2("revised_fixed90")))),
        Question("给只让强星训练加上固定系数的动量，能追上修订后的方法吗？",
                 ((t2("revised"), t2("backbone_mom50")), (t2("revised"), t2("backbone_mom90")),
                  (t2("backbone_mom90"), t2("backbone")))),
        Question("不用测出的步长时，修订后的方法比只让强星训练好多少？（多出来的只有 GPU 卫星和推理芯片卫星的数据）",
                 ((t2("revised_nosearch"), t2("backbone")),)),
        Question("分类头按类别平均之后，只在推理芯片卫星上的 River 学得会吗？",
                 tuple((t2(config, zonly=True, head_rows=True), t2(config, zonly=True)) for config in ("ideal", "backbone", "revised", "revised_nosearch")),
                 held_out=True),
        Question("分类头按类别平均，在常规划分上有没有副作用？",
                 ((t2("backbone", head_rows=True), t2("backbone")), (t2("revised", head_rows=True), t2("revised")))),
    )
    notes = ("选步长的运行 12 个仿真小时、种子 42、在验证集上评估；其余运行 24 个仿真小时、服务器步长 1、种子 42、验证集，与 11 月 26 日和 12 月 4 日的对照实验完全相同。",
             "选步长对每种配置用同一条规则：最后三次评估的平均最高者；最好的是 10 时才看 30；发散的不参加。",
             "12 月 4 日在 Zenith 上跑过的 11 次运行在这里全部重跑一次（第 0 节），用来确认新代码在开关关闭时结果不变。")
    return Session("hpc1", "选服务器步长、步长搜索的两个对照、分类头按类别平均", tuple(runs), tuple(tunings), questions, notes, STUDY_1204)


MAIN = ("ideal", "backbone", "zo_flood", "revised", "revised_nosearch")
SEEDS = (42, 43, 44)
HEAD_ROWS_FOR_ALL = False   # set by the research lead's decision after hpc1 (docs/reports/P-S4.md, section 5, item 9)


def hpc2(steps):
    """Second HPC session: every main configuration with its selected server step (``steps``:
    ``{(task, config): server_lr}`` from hpc1), three seeds, one simulated day, test split; and how the gap moves
    when backbone satellites get scarcer. Raises ``KeyError`` naming a configuration that has no selected step."""
    missing = [(task, config) for task in TUNED for config in MAIN if (task, config) not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc1 and read its report first")
    runs = []
    for task in ("t2", "t1"):
        for config in MAIN:
            for seed in SEEDS:
                runs.append(Run(run_label(task, config, head_rows=HEAD_ROWS_FOR_ALL and task == "t2", seed=seed), task, config, seed=seed,
                                server_lr=steps[task, config], eval_split="test", head_rows=HEAD_ROWS_FOR_ALL and task == "t2"))
    scarce = []
    for pi_b in (0.25, 0.1, 0.05):
        for config in ("ideal", "backbone", "revised"):
            scarce.append(Run(run_label("t2", config, pi_b=pi_b, seed=42), "t2", config, server_lr=steps["t2", config], eval_split="test", pi_b=pi_b))
    runs += scarce
    label = lambda task, config, seed=42, **switches: run_label(task, config, head_rows=HEAD_ROWS_FOR_ALL and task == "t2", seed=seed, **switches)  # noqa: E731
    questions = tuple(
        Question(f"{TASK_NAMES[task]}，种子 {seed}：修订后的方法对其余方法", tuple((label(task, "revised", seed), label(task, other, seed)) for other in MAIN if other != "revised"))
        for task in ("t2", "t1") for seed in SEEDS) + (
        Question("强星越少，修订后的方法相对只让强星训练的优势越大吗？（EuroSAT，种子 42）",
                 tuple((run_label("t2", "revised", pi_b=pi_b, seed=42), run_label("t2", "backbone", pi_b=pi_b, seed=42)) for pi_b in (0.25, 0.1, 0.05))
                 + ((label("t2", "revised"), label("t2", "backbone")),)),)
    notes = ("各配置用 hpc1 选出的服务器步长；24 个仿真小时；在测试集上评估；三个种子。",)
    return Session("hpc2", "主比较（三个种子、选定的步长）与强星变少", tuple(runs), (), questions, notes)


SESSIONS = {"hpc1": hpc1, "hpc2": hpc2}
