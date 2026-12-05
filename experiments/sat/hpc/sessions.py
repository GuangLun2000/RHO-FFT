"""The runs of the HPC sessions, as data: what each run is, what the report does with it.

A session is a list of training runs (``Run``) and what its report reads from them: the selection of the server
step (``Tuning``, brief v2 section 10.2) and questions answered by pairs of runs (``Question``). This module is plain
data and pure functions (it imports nothing heavy), so the tests check the lists without running anything and the
launcher plans a session without loading torch.

A configuration is named by what it is (``CONFIGS``); a run directory by its task and data split, its configuration
and what else differs (server step, seed, invitation probability of the backbone satellites, the head rule).
"""
from dataclasses import dataclass, field

TASK_NAMES = {"t1": "HumAID", "t2": "EuroSAT", "t3": "RESISC45", "t4": "HumAID（SmolLM3-3B）", "t5": "HumAID（Qwen2.5-3B）",
              "t6": "RESISC45（ViT-L/16）", "t7": "HumAID（Qwen2.5-0.5B）"}
DEFAULT_PI = {"B": 0.5, "H": 0.125, "Z": 0.1}   # SatConfig's invitation probabilities (brief v2, section 1.2)
DEFAULT_SLOWDOWN = {"B": 1.0, "H": 30.0, "Z": 150.0}   # compute time relative to a backbone satellite (config.CLASS_SPECS)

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
    # 2026-12-05: the remaining comparisons of the brief that need no new network model, and one exploration.
    "fo_only": ("m7", "fo_mean,fo_only", "修订后的方法，关掉全部零阶（推理芯片卫星只训分类头，语言任务里不参加）"),
    "revised_noz": ("m7", "fo_mean,line,no_z", "修订后的方法，去掉推理芯片卫星"),
    "per_node_brief": ("m5", "", "按节点混合（强星全一阶，其余全零阶；HDO 的做法）"),
    "per_node": ("m5", "fo_mean,line", "按节点混合，用修订后的聚合和步长搜索"),
    "static": ("m6", "fo_mean,line", "修订后的方法的静态版（分界固定为成像时的分界）"),
    "static_nosearch": ("m6", "fo_mean,line,zo_zeroed", "静态版，不用测出的步长"),
    "revised_ztop": ("m7", "fo_mean,line,ztop", "修订后的方法，推理芯片卫星反传最上面几层（改变硬件假设，探索）"),
    "neighbour": ("m3", "", "只和相邻轨道面平均（DFedSat 的做法）"),
    "revised_hmore": ("m7", "fo_mean,line,hmore", "修订后的方法，GPU 卫星显存多一档"),
    "revised_hless": ("m7", "fo_mean,line,hless", "修订后的方法，GPU 卫星显存少一档"),
    "revised_hless2": ("m7", "fo_mean,line,hless2", "修订后的方法，GPU 卫星显存少两档"),
    "nosearch_hmore": ("m7", "fo_mean,line,zo_zeroed,hmore", "不用测出的步长，GPU 卫星显存多一档"),
    "nosearch_hless": ("m7", "fo_mean,line,zo_zeroed,hless", "不用测出的步长，GPU 卫星显存少一档"),
    "nosearch_hless2": ("m7", "fo_mean,line,zo_zeroed,hless2", "不用测出的步长，GPU 卫星显存少两档"),
    "ground": ("m1", "", "地面服务器版 HO-FL（1 个地面站）"),
    "ground_fill": ("m1", "fill", "地面服务器版 HO-FL，补足人数"),
    # 2026-12-05 (hpc7): a fixed momentum that the forward-only satellites' probes switch off for a round when they say uphill.
    "revised_restart90": ("m7", "fo_mean,line,mom90,restart", "修订后的方法，每轮加 0.9 个上一轮的更新、推理芯片卫星测到上坡时这一轮不加（重启）"),
    "revised_trend": ("m7", "fo_mean,line,trend", "修订后的方法，推理芯片卫星沿过去各轮更新的平均方向测步长"),
    # 2026-12-05 (hpc19): the ground server with the revised aggregation. Its cuts are HO-FL's fixed ones, the same as the
    # static version's, so against the static version it differs only in the exchange (ground station or laser ring).
    "ground_revised": ("m1", "fo_mean,line", "地面服务器版，用修订后的聚合和步长搜索（1 个地面站）"),
    # 2026-12-05 (hpc22): the search that can also take back part of the last step.
    "revised_back": ("m7", "fo_mean,line,back", "修订后的方法，推理芯片卫星也在上一步之前测损失、可以撤回上一步的一部分"),
    # 2026-12-05 (hpc24): the mean over the senders shrunk by the measured noise scale (towards HO-FL's rule when few send).
    "revised_shrink": ("m7", "fo_shrink,line", "修订后的方法，一阶平均按测出的噪声收缩（发来者少时向 HO-FL 的规则靠）"),
    "ground_shrink": ("m1", "fo_shrink,line", "地面服务器版，一阶平均按测出的噪声收缩，加步长搜索（1 个地面站）"),
    "shrink_hless2": ("m7", "fo_shrink,line,hless2", "修订后的方法，一阶平均按测出的噪声收缩，GPU 卫星显存少两档"),
    # 2026-12-05 (hpc26): the other end of the shrink, HO-FL's rule (divide by all participants) with the step search; the
    # shrunk mean sat at that rule in about half to three quarters of the rounds of hpc24, so this separates the two.
    "revised_all": ("m7", "line", "修订后的方法，但一阶部分照 HO-FL 的规则除以全部参与者（只加步长搜索）"),
    "ground_line": ("m1", "line", "地面服务器版 HO-FL，加步长搜索（1 个地面站）"),
    "all_hless2": ("m7", "line,hless2", "修订后的方法，一阶部分除以全部参与者，GPU 卫星显存少两档"),
    # 2026-12-05 (hpc28): the hybrid-by-node and static baselines under the same two rules, so that whichever rule the
    # method keeps, the baselines that share its aggregation get it too.
    "per_node_shrink": ("m5", "fo_shrink,line", "按节点混合，一阶平均按测出的噪声收缩，加步长搜索"),
    "per_node_all": ("m5", "line", "按节点混合，一阶部分除以全部参与者，加步长搜索"),
    "static_shrink": ("m6", "fo_shrink,line", "静态分界，一阶平均按测出的噪声收缩，加步长搜索"),
    "static_all": ("m6", "line", "静态分界，一阶部分除以全部参与者，加步长搜索"),
    # 2026-12-05 (hpc30): the same methods, also evaluated through the model a satellite serves, every replica
    # averaged over one orbital period (variant orbit_avg; training is unchanged, so each run trains as its twin).
    "ideal_avg": ("m0", "orbit_avg", "理想中心化（也评估一个轨道周期的平均模型）"),
    "backbone_avg": ("m2", "orbit_avg", "只让强星训练（也评估一个轨道周期的平均模型）"),
    "per_node_avg": ("m5", "fo_mean,line,orbit_avg", "按节点混合，用修订后的聚合和步长搜索（也评估一个轨道周期的平均模型）"),
    "revised_avg": ("m7", "fo_mean,line,orbit_avg", "修订后的方法（也评估一个轨道周期的平均模型）"),
    "all_avg": ("m7", "line,orbit_avg", "修订后的方法，一阶部分除以全部参与者（也评估一个轨道周期的平均模型）"),
}
# 2026-12-05 (hpc31): ablations of the revised method with HO-FL's rule (the ladder of the GPU satellites' memory, and
# without the forward-only satellites), at its step.
CONFIGS.update({
    "all_noz": ("m7", "line,no_z", "修订后的方法（一阶部分除以全部参与者），去掉推理芯片卫星"),
    "all_hmore": ("m7", "line,hmore", "修订后的方法（一阶部分除以全部参与者），GPU 卫星显存多一档"),
    "all_hless": ("m7", "line,hless", "修订后的方法（一阶部分除以全部参与者），GPU 卫星显存少一档"),
})
AVERAGED_OF = {"ideal_avg": "ideal", "backbone_avg": "backbone", "per_node_avg": "per_node", "revised_avg": "revised", "all_avg": "revised_all"}
# 2026-12-05 (hpc34): the two in-orbit baselines under HO-FL's rule, also evaluated through the served average. Kept out of
# AVERAGED_OF, whose entries define hpc30's runs.
CONFIGS.update({
    "per_node_all_avg": ("m5", "line,orbit_avg", "按节点混合，一阶部分除以全部参与者，加步长搜索（也评估一个轨道周期的平均模型）"),
    "static_all_avg": ("m6", "line,orbit_avg", "静态分界，一阶部分除以全部参与者，加步长搜索（也评估一个轨道周期的平均模型）"),
})
SERVED_OF = {**AVERAGED_OF, "per_node_all_avg": "per_node_all", "static_all_avg": "static_all"}
GROUND_THREE = ["cambridge", "punta_arenas", "hartebeesthoek"]   # the three stations of config.GROUND_STATIONS

# The method study of 2026-11-26 (Colab) and 2026-12-04 (Zenith, job 42521190): its run directories under
# study/ and the hpc1 runs with the same settings (EuroSAT, 24 simulated hours, server step 1, seed 42, validation).
# hpc1 repeats all eleven, so its new runs are compared with runs whose numbers are known, on the same kind of GPU.
STUDY_1204 = (("t2-m2", "t2-backbone"), ("t2-m7-line", "t2-revised"), ("t2-m7-line-zo_zeroed", "t2-revised_nosearch"),
              ("t2-m7", "t2-full"), ("t2-m7-fo_mean", "t2-full_fomean"), ("t2-m7-fo_mean-zo_zeroed", "t2-full_fomean_nozo"),
              ("t2z-m2", "t2z-backbone"), ("t2z-m7-line", "t2z-revised"), ("t2z-m7-line-zo_zeroed", "t2z-revised_nosearch"),
              ("t2z-m0", "t2z-ideal"), ("t2-m4-zo_zeroed", "t2-zo_flood_nozo"))

# The class of every slot of a plane for a number of GPU satellites besides the root (SatConfig.class_pattern): the
# GPU satellites spread over the plane so that their mean distance to the root stays near the default's (3 hops).
CLASS_PATTERNS = {0: "BZZZZZZZZZ", 2: "BZZHZZZHZZ", 4: "BZHZHZHZHZ", 7: "BHHZHHHZHH", 9: "BHHHHHHHHH"}

SCENARIO_WORDS = {"s3": "24 个轨道面 × 每面 10 颗 = 240 颗，其他和 s1 相同", "s4": "6 个轨道面 × 每面 10 颗 = 60 颗，其他和 s1 相同"}
SCENARIO_SIZE = {"s3": 2.0, "s4": 0.5}   # how many times s1's participants a round has
# How alike the planes' data are (Run.plane_mix): a group-key part in plain words, and the run's description.
PLANE_MIX_WORDS = {"alike": "各轨道面的数据几乎一样", "apart": "各轨道面的数据差异很大"}
PLANE_MIX_DETAIL = {"alike": "各轨道面的数据几乎一样（HumAID 每面不再按事件取数据，图像任务每面的类别比例和全部数据一样；原来 70% 取自本面的事件、类别先验取 Dirichlet(0.5)）",
                    "apart": "各轨道面的数据差异很大（HumAID 每面尽量全部取自本面的事件，图像任务每面的类别先验取 Dirichlet(0.1)；原来 70%、Dirichlet(0.5)）"}

# Wall minutes of a run of 24 simulated hours on one GPU by itself (Zenith MI355X, 2026-12-04, without the start-up;
# HumAID from the A100 estimate of docs/reports/P-S4.md). Only the order of the queue and the projection depend on it.
MINUTES_PER_DAY = {"t1": 16.0, "t2": 4.5, "t3": 5.0}   # measured in hpc1 (2026-12-05), three runs sharing one MI355X
MINUTES_PER_DAY["t4"] = 2 * MINUTES_PER_DAY["t1"]       # a model twice the size (not measured yet)
MINUTES_PER_DAY["t5"] = MINUTES_PER_DAY["t4"]           # Qwen2.5-3B: SmolLM3-3B's depth and size (not measured)
MINUTES_PER_DAY["t6"] = 3.5 * MINUTES_PER_DAY["t3"]     # ViT-L/16: about 3.5 times ViT-B's FLOPs (not measured)
MINUTES_PER_DAY["t7"] = 0.5 * MINUTES_PER_DAY["t1"]     # Qwen2.5-0.5B (not measured; evaluation does not shrink in proportion)
SLOWER = {"zo_flood": 2.8, "per_node_brief": 2.8, "zo_flood_nozo": 2.0}   # most participants run forward passes along random directions
EVALUATES_TWELVE = {"neighbour": {"t1": 3.0, "t2": 2.0, "t3": 2.0}}     # twelve replicas to evaluate instead of one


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
    gs3: bool = False            # ground server with three stations instead of one (brief: m1_3gs)
    faults: str = ""             # a fault of experiment E3 (ho_fl.sat.protect), e.g. "root:3"
    protect: bool = True         # the protection measures of C3 (only meaningful with a fault)
    satellite_alpha: float = None   # within-plane Dirichlet concentration of the partition; None keeps 5
    pi_scale: float = None       # every class's invitation probability multiplied by it (at most 1); None keeps them
    pi_ramp: float = None        # invitations from (1 - pi_ramp) to (1 + pi_ramp) times their value over the run; None keeps them
    served_periods: float = None  # time constant of the served average (orbit_avg) in orbital periods; None keeps one
    served_warm: bool = False     # the served average starts as the plain mean of the rounds so far
    q: int = None                 # zeroth-order directions per local step; None keeps SatConfig's 2
    scenario: str = None          # constellation (config.SCENARIOS); None keeps s1, 120 satellites
    local_steps: int = None       # local steps per participation (SatConfig.E); None keeps 5
    warmup_h: float = None        # the server step reached linearly over this many simulated hours; None keeps it constant
    chip_speed: float = None      # the GPU and inference-chip satellites compute this many times faster; None keeps config.CLASS_SPECS
    rf_gain: float = None         # antenna gain of the radios between satellites, dBi at each end; None keeps SatConfig's 20
    solar: float = None           # the solar input of every satellite multiplied by this; None keeps config.CLASS_SPECS
    gpus: int = None              # GPU satellites in a plane besides its root (CLASS_PATTERNS), the rest inference-chip ones; None keeps 4
    plane_mix: str = ""           # how alike the planes' data are (SatConfig.plane_mix, PLANE_MIX_WORDS); empty keeps the default skew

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
        if self.pi_scale is not None:
            values["pi"] = {kind: min(1.0, chance * self.pi_scale) for kind, chance in values.get("pi", DEFAULT_PI).items()}
        if self.gs3:
            values["gs_sites"] = list(GROUND_THREE)
        if self.faults:
            values["faults"], values["protect"] = self.faults, self.protect
        if self.satellite_alpha is not None:
            values["satellite_alpha"] = self.satellite_alpha
        if self.pi_ramp is not None:
            values["pi_ramp"] = self.pi_ramp
        if self.served_periods is not None:
            values["served_periods"] = self.served_periods
        if self.served_warm:
            values["served_warm"] = True
        if self.warmup_h is not None:
            values["server_warmup_h"] = self.warmup_h
        if self.rf_gain is not None:
            values["rf_gain_dbi"] = self.rf_gain
        if self.solar is not None:
            values["solar_scale"] = self.solar
        if self.gpus is not None:
            values["class_pattern"] = CLASS_PATTERNS[self.gpus]
        if self.plane_mix:
            values["plane_mix"] = self.plane_mix
        if self.chip_speed is not None:
            values["slowdown"] = {kind: slow / (1.0 if kind == "B" else self.chip_speed) for kind, slow in DEFAULT_SLOWDOWN.items()}
        if self.q is not None:
            values["q"] = self.q
        if self.scenario is not None:
            values["scenario"] = self.scenario
        if self.local_steps is not None:
            values["E"] = self.local_steps
        return values

    def describe(self):
        """The run in plain words, as the report names it."""
        data = TASK_NAMES[self.task] + ("（River 只在推理芯片卫星上）" if self.zonly else "")
        extra = [f"{self.hours:g} 个仿真小时", f"服务器步长 {self.server_lr:g}", f"种子 {self.seed}"]
        if self.head_rows:
            extra.insert(0, "分类头按类别平均")
        if self.pi_b is not None:
            extra.insert(0, f"强星受邀概率 {self.pi_b:g}")
        if self.gs3 and "（1 个地面站）" not in CONFIGS[self.config][2]:
            extra.insert(0, "3 个地面站")
        if self.faults:
            extra.insert(0, f"故障 {self.faults}，{'有' if self.protect else '无'}保护")
        if self.satellite_alpha is not None:
            extra.insert(0, f"面内数据差异 α={self.satellite_alpha:g}")
        if self.pi_scale is not None:
            extra.insert(0, f"所有卫星的受邀概率乘以 {self.pi_scale:g}（最多 1）")
        if self.pi_ramp is not None:
            extra.insert(0, f"受邀概率随时间线性变化，从开始的 {1 - self.pi_ramp:g} 倍到结束的 {1 + self.pi_ramp:g} 倍（总数不变）")
        if self.served_periods is not None:
            extra.insert(0, f"提供的模型在 {self.served_periods:g} 个轨道周期上平均")
        if self.served_warm:
            extra.insert(0, "提供的平均模型从头几轮的简单平均开始（不带初始模型）")
        if self.q is not None:
            extra.insert(0, f"每个本地步沿 {self.q} 个随机方向做零阶估计")
        if self.scenario is not None:
            extra.insert(0, f"星座 {self.scenario}（{SCENARIO_WORDS.get(self.scenario, self.scenario)}）")
        if self.local_steps is not None:
            extra.insert(0, f"每次参与 {self.local_steps} 个本地步（原来 5 个）")
        if self.warmup_h is not None:
            extra.insert(0, f"服务器步长在头 {self.warmup_h:g} 个仿真小时里线性升到设定值")
        if self.chip_speed is not None:
            extra.insert(0, f"GPU 卫星和推理芯片卫星的算力是原来的 {self.chip_speed:g} 倍（强星不变）")
        if self.rf_gain is not None:
            extra.insert(0, f"星间无线电天线增益每端 {self.rf_gain:g} dBi（原来 20）")
        if self.solar is not None:
            extra.insert(0, f"太阳能输入是原来的 {self.solar:g} 倍")
        if self.gpus is not None:
            extra.insert(0, f"每个轨道面除强星外有 {self.gpus} 颗 GPU 卫星、{9 - self.gpus} 颗推理芯片卫星（原来 4 颗和 5 颗）")
        if self.plane_mix:
            extra.insert(0, PLANE_MIX_DETAIL[self.plane_mix])
        return f"{data} · {config_text(self.config, self.gs3)} · " + "，".join(extra)

    def resources(self):
        """Files a run creates on first use and others then read: the trace, the task's prepared data, the
        partition of its split and seed. The launcher lets one run create each of them before others start."""
        trace = "trace" if self.hours <= 24 else f"trace:{self.hours:g}h"   # a run longer than a day has a trace of its own
        mix = f":{self.plane_mix}" if self.plane_mix else ""   # another mix of the planes' data is a partition of its own
        if self.scenario is not None:   # so does another constellation, and its partitions are its own
            return (f"{trace}:{self.scenario}", f"task:{self.task}",
                    f"partition:{self.task}:{'zonly' if self.zonly else 'base'}:{self.seed}:{self.scenario}{mix}")
        return (trace, f"task:{self.task}", f"partition:{self.task}:{'zonly' if self.zonly else 'base'}:{self.seed}{mix}")

    def expected_minutes(self):
        slower = SLOWER.get(self.config, 1.0) if self.task in ("t1", "t4") else 1.0
        if self.q is not None:   # forward passes along the directions grow with q (one plus q per step)
            slower *= (1 + self.q) / 3
        slower *= SCENARIO_SIZE.get(self.scenario, 1.0)   # participants per round grow with the constellation
        if self.local_steps is not None:   # training grows with the local steps (evaluation does not: an upper bound)
            slower *= max(1.0, self.local_steps / 5)
        if self.chip_speed is not None and self.chip_speed > 1:   # faster chips: more of the weaker satellites take part
            slower *= 1.5
        return MINUTES_PER_DAY[self.task] * self.hours / 24.0 * slower * EVALUATES_TWELVE.get(self.config, {}).get(self.task, 1.0)

    def group(self):
        """What the run is apart from its seed (and label): runs that differ only in the seed form one group."""
        config = (self.config + ("+3gs" if self.gs3 else "") + (f"+{self.faults}{'' if self.protect else '!'}" if self.faults else "")
                  + (f"+sa{self.satellite_alpha:g}" if self.satellite_alpha is not None else "")
                  + (f"+pix{self.pi_scale:g}" if self.pi_scale is not None else "")
                  + (f"+ramp{self.pi_ramp:g}" if self.pi_ramp is not None else "")
                  + (f"+sp{self.served_periods:g}" if self.served_periods is not None else "")
                  + ("+warm" if self.served_warm else "") + (f"+q{self.q}" if self.q is not None else "")
                  + (f"+{self.scenario}" if self.scenario is not None else "")
                  + (f"+e{self.local_steps}" if self.local_steps is not None else "")
                  + (f"+wu{self.warmup_h:g}" if self.warmup_h is not None else "")
                  + (f"+chip{self.chip_speed:g}" if self.chip_speed is not None else "")
                  + (f"+rf{self.rf_gain:g}" if self.rf_gain is not None else "")
                  + (f"+solar{self.solar:g}" if self.solar is not None else "")
                  + (f"+gpu{self.gpus}" if self.gpus is not None else "")
                  + (f"+{self.plane_mix}" if self.plane_mix else ""))
        return (self.task, config, self.zonly, self.head_rows, self.pi_b, self.server_lr, self.hours, self.eval_split)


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
class Contrast:
    """A paired comparison over seeds (brief v2, section 10.3): ``pairs`` are (seed, label asked about, label of the
    run it is compared with). The report gives the paired differences, their mean and spread, and whether every one
    is positive and the mean exceeds twice its standard error."""
    text: str
    pairs: tuple
    held_out: bool = False


@dataclass(frozen=True)
class Session:
    name: str
    title: str
    runs: tuple
    tunings: tuple = ()
    questions: tuple = ()
    notes: tuple = field(default=())   # sentences the report repeats under its title
    previous: tuple = ()               # ((directory of an earlier run under study/, label of the run repeating it), ...)
    contrasts: tuple = ()              # paired comparisons over seeds (``Contrast``)

    def run(self, label):
        return next(run for run in self.runs if run.label == label)


def config_text(config, gs3=False):
    """A configuration in plain words; with three ground stations the ground server's name says three, not one."""
    text = CONFIGS[config][2]
    return text.replace("（1 个地面站）", "（3 个地面站）") if gs3 else text


def tag(task, zonly=False):
    return task + ("z" if zonly else "")


def run_label(task, config, *, zonly=False, head_rows=False, server_lr=None, seed=None, pi_b=None, prefix="", gs3=False, q=None, size=None,
              local_steps=None, warmup_h=None, chip=None, rf=None, solar=None, gpus=None, mix=None):
    parts = [prefix + tag(task, zonly), config + ("-3gs" if gs3 else "")]
    if head_rows:
        parts.append("hr")
    if q is not None:
        parts.append(f"q{q}")
    if size is not None:   # satellites of another constellation than s1's 120
        parts.append(f"n{size}")
    if local_steps is not None:   # local steps per participation other than 5
        parts.append(f"e{local_steps}")
    if warmup_h is not None:   # the server step reached over this many simulated hours
        parts.append(f"wu{warmup_h:g}")
    if chip is not None:   # GPU and inference-chip satellites this many times faster
        parts.append(f"chip{chip:g}")
    if rf is not None:   # antenna gain of the radios between satellites, dBi
        parts.append(f"rf{rf:g}")
    if solar is not None:   # solar input scaled
        parts.append(f"solar{solar:g}")
    if gpus is not None:   # GPU satellites per plane besides the root
        parts.append(f"gpu{gpus}")
    if mix:   # how alike the planes' data are
        parts.append(mix)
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


# --- hpc2: the server-step grid of every configuration (2026-12-05) -----------------------------------------------------
# hpc1 showed nearly every configuration best at the top of the grid (30), so the grid goes to 100, and the selection
# rule of section 10.2 is continued upwards in the same way for every configuration: the next larger step counts only
# while the largest one evaluated so far is best (report.select).
STEPS_WIDE = (1.0, 3.0, 10.0, 30.0, 100.0)
GRID = ("ideal", "backbone", "backbone_mom90", "zo_flood", "full", "revised", "revised_nosearch", "revised_fixed90", "fo_only",
        "revised_noz", "per_node_brief", "per_node", "static", "static_nosearch", "revised_ztop")
ROBUST = ("ideal", "backbone", "backbone_mom90", "revised", "revised_nosearch", "revised_fixed90")   # two more seeds over the steps
ROBUST_SEEDS = (43, 44)


def hpc2():
    """The server step of every configuration on both tasks (12 simulated hours, seed 42, validation split, steps 1
    to 100), the same on EuroSAT with the head rule, and two more seeds over all steps for the configurations whose
    sensitivity to the step is the question (is the step-length search a way to need no step at all?)."""
    runs, tunings = [], []

    def grid(task, config, seed=42, head_rows=False):
        labels = []
        for step in STEPS_WIDE:
            seed_part = None if seed == 42 else seed
            runs.append(Run(run_label(task, config, head_rows=head_rows, server_lr=step, seed=seed_part, prefix="tune-"), task, config, seed=seed,
                            hours=TUNE_HOURS, server_lr=step, head_rows=head_rows))
            labels.append((step, runs[-1].label))
        return tuple(labels)

    for task in ("t2", "t1"):
        for config in GRID:
            tunings.append(Tuning(task, config, grid(task, config)))
    for config in GRID:
        tunings.append(Tuning("t2", config + "+hr", grid("t2", config, head_rows=True)))
    for config in ROBUST:
        for seed in ROBUST_SEEDS:
            grid("t2", config, seed=seed)
    notes = ("全部是 12 个仿真小时、验证集；服务器步长 1、3、10、30、100。选步长的规则对每种配置相同：整个网格里最高的那个（第 2 节同时写出实现说明的逐级规则会选哪个）。",
             "“+hr”表示分类头按类别平均。另外六种配置在种子 43、44 上也跑了全部步长，用来看对步长的敏感程度。")
    return Session("hpc2", "全部配置的服务器步长网格（1 到 100）", tuple(runs), tuple(tunings), (), notes)


# --- hpc3: the main comparison with five seeds (2026-12-05) ----------------------------------------------------------------
MAIN = ("ideal", "backbone", "zo_flood", "full", "revised", "revised_nosearch", "fo_only", "revised_noz", "per_node_brief",
        "per_node", "static", "static_nosearch", "backbone_mom90", "revised_fixed90")   # fixed momentum: the FedAvgM-style baselines
SEEDS = (42, 43, 44, 45, 46)
SCARCE = (0.25, 0.1, 0.05)
SCARCE_CONFIGS = ("ideal", "backbone", "revised", "revised_nosearch", "per_node")
HELD_CONFIGS = ("ideal", "backbone", "revised", "revised_nosearch", "revised_ztop")


def hpc3(steps):
    """Every configuration of the main comparison with its selected step (``steps``: ``{(task, config): server_lr}``,
    from hpc2, ``config + "+hr"`` for the head rule), five seeds, one simulated day, test split; EuroSAT with and
    without the head rule. Backbone satellites made scarcer (three seeds). The class held by forward-only satellites
    alone, with and without the head rule, and with forward-only satellites that backpropagate the top blocks.
    Raises ``KeyError`` naming a configuration that has no selected step."""
    needed = [(task, config) for task in ("t2", "t1") for config in MAIN] + [("t2", config + "+hr") for config in MAIN + ("revised_ztop",)]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc2 and read its report first")
    runs, contrasts = [], []

    def day(task, config, seed, head_rows=False, zonly=False, pi_b=None):
        step = steps[task, config + ("+hr" if head_rows else "")]
        label = run_label(task, config, zonly=zonly, head_rows=head_rows, pi_b=pi_b, seed=seed)
        runs.append(Run(label, task, config, seed=seed, server_lr=step, eval_split="test", zonly=zonly, head_rows=head_rows, pi_b=pi_b))
        return label

    labels = {}
    for task in ("t2", "t1"):
        for rows in ((False, True) if task == "t2" else (False,)):
            for config in MAIN:
                for seed in SEEDS:
                    labels[task, config, rows, None, False, seed] = day(task, config, seed, head_rows=rows)
    for pi_b in SCARCE:
        for config in SCARCE_CONFIGS:
            for seed in SEEDS[:3]:
                labels["t2", config, False, pi_b, False, seed] = day("t2", config, seed, pi_b=pi_b)
            labels["t1", config, False, pi_b, False, 42] = day("t1", config, 42, pi_b=pi_b)
    for config in HELD_CONFIGS:
        for rows in (False, True):
            if config == "revised_ztop" and not rows:
                continue
            for seed in SEEDS[:3]:
                labels["t2", config, rows, None, True, seed] = day("t2", config, seed, head_rows=rows, zonly=True)
    for seed in SEEDS[:3]:
        labels["t2", "revised_ztop", True, None, False, seed] = day("t2", "revised_ztop", seed, head_rows=True)

    def contrast(text, task, a, b, rows=False, pi_b=None, zonly=False, seeds=SEEDS, held_out=False, rows_b=None):
        pairs = tuple((seed, labels[task, a, rows, pi_b, zonly, seed], labels[task, b, rows if rows_b is None else rows_b, pi_b, zonly, seed])
                      for seed in seeds if (task, a, rows, pi_b, zonly, seed) in labels
                      and (task, b, rows if rows_b is None else rows_b, pi_b, zonly, seed) in labels)
        contrasts.append(Contrast(text, pairs, held_out))

    for task in ("t2", "t1"):
        name = TASK_NAMES[task]
        for rows in ((False, True) if task == "t2" else (False,)):
            suffix = "，分类头按类别平均" if rows else ""
            for ours in ("revised", "revised_nosearch"):
                for other in ("backbone", "backbone_mom90", "revised_fixed90", "zo_flood", "per_node_brief", "per_node", "static", "static_nosearch",
                              "full", "fo_only", "revised_noz", "ideal"):
                    if other != ours:
                        contrast(f"{name}{suffix}：{CONFIGS[ours][2]} 对 {CONFIGS[other][2]}", task, ours, other, rows)
    for pi_b in SCARCE:
        for ours in ("revised", "revised_nosearch", "per_node"):
            contrast(f"EuroSAT，强星受邀概率 {pi_b:g}：{CONFIGS[ours][2]} 对 只让强星训练", "t2", ours, "backbone", pi_b=pi_b, seeds=SEEDS[:3])
    for config in ("ideal", "backbone", "revised", "revised_nosearch"):
        contrast(f"River 只在推理芯片卫星上：{CONFIGS[config][2]}，分类头按类别平均 对 不按", "t2", config, config, rows=True, zonly=True,
                 seeds=SEEDS[:3], held_out=True, rows_b=False)
    contrast("River 只在推理芯片卫星上（都按类别平均）：推理芯片卫星反传最上面几层 对 修订后的方法", "t2", "revised_ztop", "revised", rows=True, zonly=True,
             seeds=SEEDS[:3], held_out=True)
    notes = ("所有运行 24 个仿真小时、在测试集上评估；各配置用 hpc2 选出的服务器步长（分类头按类别平均的版本用它自己选出的步长）。",
             "主比较五个种子（42 到 46），其余三个种子；配对判据按实现说明 §10.3：每个种子的配对差都为正，且平均差大于两倍标准误。")
    return Session("hpc3", "主比较（五个种子）、强星变少、只在推理芯片卫星上的数据", tuple(runs), (), (), notes, (), tuple(contrasts))


# --- hpc4: neighbour averaging and RESISC45, their server steps (2026-12-05) ----------------------------------------------
GRID_T3 = ("ideal", "backbone", "backbone_mom90", "zo_flood", "revised", "revised_nosearch", "revised_fixed90", "fo_only",
           "per_node", "static", "neighbour")


def hpc4():
    """The server step of the ground-server baseline (one station, filled up, three stations) and of neighbour
    averaging on EuroSAT and HumAID, and of the main configurations on RESISC45 with and without the head rule
    (12 simulated hours, seed 42, validation, steps 1 to 100)."""
    runs, tunings = [], []

    def grid(task, config, head_rows=False, gs3=False):
        labels = []
        for step in STEPS_WIDE:
            runs.append(Run(run_label(task, config, head_rows=head_rows, server_lr=step, prefix="tune-", gs3=gs3), task, config, hours=TUNE_HOURS,
                            server_lr=step, head_rows=head_rows, gs3=gs3))
            labels.append((step, runs[-1].label))
        tunings.append(Tuning(task, config + ("+hr" if head_rows else "") + ("+3gs" if gs3 else ""), tuple(labels)))

    for task in ("t2", "t1"):
        grid(task, "neighbour")
        grid(task, "ground")
        grid(task, "ground_fill")
        grid(task, "ground", gs3=True)
    grid("t2", "neighbour", head_rows=True)
    grid("t2", "ground", head_rows=True)
    for config in GRID_T3:
        for rows in (False, True):
            grid("t3", config, head_rows=rows)
    notes = ("全部是 12 个仿真小时、验证集、种子 42；服务器步长 1、3、10、30、100，选步长的规则与 hpc2 相同。",
             "RESISC45：45 类遥感图像，存成 128×128（模型照样放大到 224），划分方式与 EuroSAT 相同；River 一类留给推理芯片卫星的划分也一样。")
    return Session("hpc4", "地面服务器版、只和相邻轨道面平均、RESISC45：选服务器步长", tuple(runs), tuple(tunings), (), notes)


# --- hpc5: faults, the ground server and neighbour averaging with seeds, RESISC45 (2026-12-05) -----------------------------
FAULTS = ("root:1", "root:3", "laser:0.1", "laser:0.3", "flood:0.1", "flood:0.3", "bitflip:0.01", "bitflip:0.1")
MAIN_T3 = ("ideal", "backbone", "backbone_mom90", "zo_flood", "revised", "revised_nosearch", "revised_fixed90", "fo_only", "per_node", "static", "neighbour")


def hpc5(steps):
    """The ground server (one station, filled up, three stations) and neighbour averaging with five seeds on both tasks.
    RESISC45: the main configurations, with and without the head rule, three seeds; and the class held by forward-only
    satellites alone. All one simulated day on the test split, each configuration at its selected step (``steps``:
    hpc2 and hpc4 together)."""
    needed = [("t2", "ground"), ("t2", "ground_fill"), ("t2", "ground+3gs"), ("t2", "neighbour"), ("t1", "ground"),
              ("t1", "neighbour")] + [("t3", config + rows) for config in MAIN_T3 for rows in ("", "+hr")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc2 and hpc4 and read their reports first")
    runs, contrasts, labels = [], [], {}

    def day(task, config, seed, **switches):
        key = config + ("+hr" if switches.get("head_rows") else "") + ("+3gs" if switches.get("gs3") else "")
        label = run_label(task, config, seed=seed, zonly=switches.get("zonly", False), head_rows=switches.get("head_rows", False), gs3=switches.get("gs3", False))
        if switches.get("faults"):
            label += "-" + switches["faults"].replace(":", "") + ("" if switches.get("protect", True) else "-bare")
        runs.append(Run(label, task, config, seed=seed, server_lr=steps[task, key], eval_split="test", **switches))
        return label

    for task in ("t2", "t1"):
        for config in ("ground", "neighbour"):
            for seed in SEEDS:
                labels[task, config, seed] = day(task, config, seed)
    for seed in SEEDS[:3]:
        labels["t2", "ground_fill", seed] = day("t2", "ground_fill", seed)
        labels["t2", "ground+3gs", seed] = day("t2", "ground", seed, gs3=True)
    for config in MAIN_T3:
        for rows in (False, True):
            for seed in SEEDS[:3]:
                labels["t3", config, rows, seed] = day("t3", config, seed, head_rows=rows)
    for config in ("ideal", "backbone", "revised", "revised_nosearch"):
        for seed in SEEDS[:3]:
            labels["t3z", config, seed] = day("t3", config, seed, zonly=True, head_rows=True)
    for rows in (False, True):
        for other in MAIN_T3:
            if other not in ("revised",):
                contrasts.append(Contrast(f"RESISC45{'，分类头按类别平均' if rows else ''}：修订后的方法 对 {CONFIGS[other][2]}",
                                          tuple((seed, labels["t3", "revised", rows, seed], labels["t3", other, rows, seed]) for seed in SEEDS[:3])))
    notes = ("所有运行 24 个仿真小时、测试集；各配置用 hpc2 或 hpc4 选出的服务器步长。",
             "地面服务器版和只和相邻轨道面平均的对照对象在 hpc3（同样的种子和设置）；跨会话的比较在分析里做。")
    return Session("hpc5", "地面服务器、邻居平均（多种子）、RESISC45", tuple(runs), (), (), notes, (), tuple(contrasts))


def e3(step, task="t2", head_rows=False, name="e3"):
    """E3 (brief v2, section 10.1): the revised method (``task``, its selected server step ``step``; EuroSAT by
    default) under every fault at two strengths, with and without the protection measures, three seeds, one simulated
    day, test split; and the same runs without a fault. ``e3r`` is the same on RESISC45 with the head rule, the
    configuration of the main table."""
    runs, contrasts, labels = [], [], {}
    for seed in SEEDS[:3]:
        base = run_label(task, "revised", head_rows=head_rows, seed=seed)
        labels[None, True, seed] = base
        runs.append(Run(base, task, "revised", seed=seed, server_lr=step, eval_split="test", head_rows=head_rows))
        for fault in FAULTS:
            for protect in (True, False):
                label = base + "-" + fault.replace(":", "") + ("" if protect else "-bare")
                runs.append(Run(label, task, "revised", seed=seed, server_lr=step, eval_split="test", head_rows=head_rows, faults=fault, protect=protect))
                labels[fault, protect, seed] = label
    for fault in FAULTS:
        contrasts.append(Contrast(f"故障 {fault}：有保护 对 无保护", tuple((seed, labels[fault, True, seed], labels[fault, False, seed]) for seed in SEEDS[:3])))
        contrasts.append(Contrast(f"故障 {fault}（有保护）对 没有故障", tuple((seed, labels[fault, True, seed], labels[None, True, seed]) for seed in SEEDS[:3])))
    where = TASK_NAMES[task] + ("，分类头按类别平均" if head_rows else "")
    notes = (f"修订后的方法，{where}，24 个仿真小时，测试集，种子 42 到 44，服务器步长 {step:g}（{'hpc4' if task == 't3' else 'hpc2'} 选出的值）。",
             "强星下线：1 个轨道面（0 号）或 3 个（0、4、8 号），第 6 到 12 个仿真小时。激光链路中断、泛洪丢包：每轮每条链路按概率 0.1 或 0.3；比特翻转：每份更新或报告按概率 0.01 或 0.1。",
             "保护措施：汇总节点交接、射频绕行、汇总节点之间补齐报告、数值包络检查。")
    title = "故障与保护措施（E3）" if name == "e3" else f"故障与保护措施（E3，{where}）"
    return Session(name, title, tuple(runs), (), (), notes, (), tuple(contrasts))


def e3r(step):
    """E3 on RESISC45 with the head rule (the configuration of the main table), at the step hpc4 selected."""
    return e3(step, task="t3", head_rows=True, name="e3r")


# --- hpc6: where does hybrid order pay off? (2026-12-05) -------------------------------------------------------------------
ALPHAS = (0.1, 0.5, 100.0)            # within-plane concentration; 5 (the default) is in hpc3
REGIME = ("ideal", "backbone", "backbone_mom90", "revised", "revised_nosearch", "per_node")
MEMORY = (("revised", "revised_hmore", "revised_hless", "revised_hless2"), ("revised_nosearch", "nosearch_hmore", "nosearch_hless", "nosearch_hless2"))


def hpc6(steps):
    """Where the hybrid order pays off, on EuroSAT with three seeds (test split, one simulated day, the steps hpc2
    selected): (a) how different the satellites of one plane are in what they hold (within-plane Dirichlet
    concentration 0.1, 0.5, 100; the default 5 is in hpc3), (b) how many blocks a hybrid satellite can backpropagate
    through (one ladder step more, one and two less; the default is in hpc3). And (a) on HumAID with one seed."""
    needed = [("t2", config) for config in REGIME] + [("t1", config) for config in ("ideal", "backbone", "revised")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc2 first")
    runs, contrasts, labels = [], [], {}
    for alpha in ALPHAS:
        for config in REGIME:
            for seed in SEEDS[:3]:
                label = run_label("t2", config, seed=seed) + f"-sa{alpha:g}"
                runs.append(Run(label, "t2", config, seed=seed, server_lr=steps["t2", config], eval_split="test", satellite_alpha=alpha))
                labels["t2", config, alpha, seed] = label
        for config in ("ideal", "backbone", "revised"):
            label = run_label("t1", config, seed=42) + f"-sa{alpha:g}"
            runs.append(Run(label, "t1", config, seed=42, server_lr=steps["t1", config], eval_split="test", satellite_alpha=alpha))
    for family in MEMORY:
        base = family[0]
        for config in family[1:]:
            for seed in SEEDS[:3]:
                label = run_label("t2", config, seed=seed)
                runs.append(Run(label, "t2", config, seed=seed, server_lr=steps["t2", base], eval_split="test"))
                labels["t2", config, None, seed] = label
    for alpha in ALPHAS:
        for ours in ("revised", "revised_nosearch", "per_node"):
            contrasts.append(Contrast(f"EuroSAT，面内数据差异 α={alpha:g}：{CONFIGS[ours][2]} 对 只让强星训练",
                                      tuple((seed, labels["t2", ours, alpha, seed], labels["t2", "backbone", alpha, seed]) for seed in SEEDS[:3])))
        contrasts.append(Contrast(f"EuroSAT，面内数据差异 α={alpha:g}：修订后的方法 对 只让强星训练加动量",
                                  tuple((seed, labels["t2", "revised", alpha, seed], labels["t2", "backbone_mom90", alpha, seed]) for seed in SEEDS[:3])))
    for family in MEMORY:
        contrasts.append(Contrast(f"EuroSAT：{CONFIGS[family[1]][2]} 对 {CONFIGS[family[3]][2]}",
                                  tuple((seed, labels["t2", family[1], None, seed], labels["t2", family[3], None, seed]) for seed in SEEDS[:3])))
    notes = ("EuroSAT，24 个仿真小时，测试集，种子 42 到 44；各配置用 hpc2 选出的服务器步长（显存档位的版本用对应方法的步长）。",
             "面内数据差异：同一轨道面里各颗卫星的类别分布从 Dirichlet(α × 轨道面的分布) 抽取；α 越小，弱卫星手里的数据和强星越不一样。默认 α=5 的结果在 hpc3。",
             "GPU 卫星显存：默认空闲时分界 3、成像时 6（共 12 层）；多一档是 0 和 3，少一档是 6 和 9，少两档是 9 和 12。")
    return Session("hpc6", "混合阶在什么条件下收益最大：面内数据差异、GPU 卫星显存", tuple(runs), (), (), notes, (), tuple(contrasts))


# --- hpc7: momentum restarted by the forward-only satellites; the step sensitivity on every task (2026-12-05) --------------
def hpc7():
    """Is a fixed momentum that the forward-only satellites' probes switch off in an uphill round (``restart``) as
    accurate as the fixed momentum at small server steps and as safe as the measured extension at large ones? Steps 1
    to 100, 12 simulated hours, validation, seeds 42 to 44, on all three tasks, and seed 42 with the head rule on the
    two vision tasks. Two more seeds over all steps for the configurations it is compared with on RESISC45 and
    HumAID (EuroSAT's are in hpc2, seed 42 of every task in hpc2 and hpc4)."""
    runs, tunings = [], []

    def grid(task, config, seed=42, head_rows=False):
        labels = []
        for step in STEPS_WIDE:
            runs.append(Run(run_label(task, config, head_rows=head_rows, server_lr=step, seed=None if seed == 42 else seed, prefix="tune-"),
                            task, config, seed=seed, hours=TUNE_HOURS, server_lr=step, head_rows=head_rows))
            labels.append((step, runs[-1].label))
        return tuple(labels)

    for task in ("t3", "t2", "t1"):
        tunings.append(Tuning(task, "revised_restart90", grid(task, "revised_restart90")))
        for seed in ROBUST_SEEDS:
            grid(task, "revised_restart90", seed=seed)
    for task in ("t3", "t2"):
        tunings.append(Tuning(task, "revised_restart90+hr", grid(task, "revised_restart90", head_rows=True)))
    for task in ("t3", "t1"):
        for config in ROBUST:
            for seed in ROBUST_SEEDS:
                grid(task, config, seed=seed)
    notes = ("全部是 12 个仿真小时、验证集；服务器步长 1、3、10、30、100；新配置在种子 42 到 44 上跑，比较对象在种子 43、44 上补跑（种子 42 在 hpc2 和 hpc4）。",
             "重启：每轮照常加 0.9 个上一轮的更新；推理芯片卫星沿上一轮的方向测三次损失，测到“继续往前走损失会上升”（或者没有测量）的那一轮不加，动量从这一轮的新更新重新开始。")
    return Session("hpc7", "动量加重启（由推理芯片卫星判断）；三个任务上对步长的敏感程度", tuple(runs), tuple(tunings), (), notes)


# --- hpc8: RESISC45, the main comparison to five seeds and the backbone satellites made scarcer (2026-12-05) --------------
SCARCE_T3 = ("ideal", "backbone", "backbone_mom90", "revised", "revised_nosearch", "revised_fixed90", "per_node")


def hpc8(steps):
    """RESISC45, one simulated day, test split, each configuration at the step hpc4 selected (``steps``): the main
    configurations of hpc5 with and without the head rule on seeds 45 and 46 (hpc5 has 42 to 44, so the main table
    has five seeds as on the other tasks), and the backbone satellites made scarcer (invitation probability 0.25, 0.1,
    0.05; three seeds), where the data of the other satellites should matter most."""
    needed = [("t3", config + rows) for config in MAIN_T3 for rows in ("", "+hr")] + [("t3", config) for config in SCARCE_T3]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc4 and read its report first")
    runs, contrasts, labels = [], [], {}

    def day(config, seed, head_rows=False, pi_b=None):
        label = run_label("t3", config, head_rows=head_rows, pi_b=pi_b, seed=seed)
        runs.append(Run(label, "t3", config, seed=seed, server_lr=steps["t3", config + ("+hr" if head_rows else "")], eval_split="test",
                        head_rows=head_rows, pi_b=pi_b))
        return label

    for config in MAIN_T3:
        for rows in (False, True):
            for seed in SEEDS[3:]:
                day(config, seed, head_rows=rows)
    for pi_b in SCARCE:
        for config in SCARCE_T3:
            for seed in SEEDS[:3]:
                labels[config, pi_b, seed] = day(config, seed, pi_b=pi_b)
    for pi_b in SCARCE:
        for ours in ("revised", "revised_nosearch", "revised_fixed90", "per_node"):
            for other in ("backbone", "backbone_mom90"):
                contrasts.append(Contrast(f"RESISC45，强星受邀概率 {pi_b:g}：{CONFIGS[ours][2]} 对 {CONFIGS[other][2]}",
                                          tuple((seed, labels[ours, pi_b, seed], labels[other, pi_b, seed]) for seed in SEEDS[:3])))
    notes = ("RESISC45，24 个仿真小时，测试集；各配置用 hpc4 选出的服务器步长。",
             "主表的种子 45、46（种子 42 到 44 在 hpc5）；强星受邀概率从 0.5 降到 0.25、0.1、0.05 时的三个种子。")
    return Session("hpc8", "RESISC45：主表补到五个种子；强星变少", tuple(runs), (), (), notes, (), tuple(contrasts))


# --- hpc9: RESISC45, where the hybrid order pays off and whether the others catch up (2026-12-05) ---------------------------
REGIME_T3 = ("ideal", "backbone", "backbone_mom90", "revised", "revised_nosearch", "per_node")
LONG_T3 = ("ideal", "backbone", "backbone_mom90", "revised", "per_node")


def hpc9(steps):
    """RESISC45 with the head rule (the vision method of the main table), test split, the steps hpc4 selected
    (``steps``), three seeds: (a) how different the satellites of one plane are in what they hold (within-plane
    Dirichlet concentration 0.1, 0.5, 100; the default 5 is the main table), one simulated day; (b) two simulated days
    with the usual data: does the backbone-only method catch up given time?"""
    needed = [("t3", config + "+hr") for config in REGIME_T3 + LONG_T3]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc4 and read its report first")
    runs, contrasts, labels = [], [], {}
    for alpha in ALPHAS:
        for config in REGIME_T3:
            for seed in SEEDS[:3]:
                label = run_label("t3", config, head_rows=True, seed=seed) + f"-sa{alpha:g}"
                runs.append(Run(label, "t3", config, seed=seed, server_lr=steps["t3", config + "+hr"], eval_split="test", head_rows=True,
                                satellite_alpha=alpha))
                labels[config, alpha, seed] = label
    for config in LONG_T3:
        for seed in SEEDS[:3]:
            label = run_label("t3", config, head_rows=True, seed=seed) + "-48h"
            runs.append(Run(label, "t3", config, seed=seed, hours=48.0, server_lr=steps["t3", config + "+hr"], eval_split="test", head_rows=True))
            labels[config, "48h", seed] = label
    for alpha in ALPHAS + ("48h",):
        where = f"面内数据差异 α={alpha:g}" if alpha != "48h" else "两个仿真日"
        for ours in ("revised", "revised_nosearch"):
            for other in ("backbone", "backbone_mom90", "per_node"):
                if (ours, alpha, 42) in labels and (other, alpha, 42) in labels:
                    contrasts.append(Contrast(f"RESISC45，分类头按类别平均，{where}：{CONFIGS[ours][2]} 对 {CONFIGS[other][2]}",
                                              tuple((seed, labels[ours, alpha, seed], labels[other, alpha, seed]) for seed in SEEDS[:3])))
    notes = ("RESISC45，分类头按类别平均，测试集，种子 42 到 44；各配置用 hpc4 选出的服务器步长（分类头按类别平均的那一列）。",
             "面内数据差异：同一轨道面里各颗卫星的类别分布从 Dirichlet(α × 轨道面的分布) 抽取；α 越小，弱卫星手里的数据和强星越不一样。默认 α=5 的结果在主表（hpc5、hpc8）。",
             "两个仿真日：同样的设置跑 48 小时，看只让强星训练会不会追上。")
    return Session("hpc9", "RESISC45：面内数据差异与两个仿真日", tuple(runs), (), (), notes, (), tuple(contrasts))


# --- hpc10: what the forward-only satellites add on RESISC45; HumAID's data spread with three seeds (2026-12-05) ---------------
REGIME_T1 = ("ideal", "backbone", "backbone_mom90", "revised")


def hpc10(steps):
    """(a) RESISC45 with the head rule, five seeds: the revised method without the forward-only satellites (``no_z``:
    half of every plane's satellites and their data are gone), and, as an exploration that changes the hardware
    assumption, with forward-only satellites that backpropagate the top blocks (``ztop``, three seeds); both at the
    revised method's step. (b) HumAID's within-plane spread (hpc6 ran seed 42) on seeds 43 and 44, and the
    momentum baseline on all three. ``steps``: hpc2 and hpc4 together."""
    needed = [("t3", "revised+hr")] + [("t1", config) for config in REGIME_T1]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc2 and hpc4 first")
    runs, contrasts, labels = [], [], {}
    for config, seeds in (("revised_noz", SEEDS), ("revised_ztop", SEEDS[:3])):
        for seed in seeds:
            label = run_label("t3", config, head_rows=True, seed=seed)
            runs.append(Run(label, "t3", config, seed=seed, server_lr=steps["t3", "revised+hr"], eval_split="test", head_rows=True))
            labels[config, seed] = label
    for alpha in ALPHAS:
        for config in REGIME_T1:
            for seed in (SEEDS[:3] if config == "backbone_mom90" else SEEDS[1:3]):
                label = run_label("t1", config, seed=seed) + f"-sa{alpha:g}"
                runs.append(Run(label, "t1", config, seed=seed, server_lr=steps["t1", config], eval_split="test", satellite_alpha=alpha))
    notes = ("RESISC45，分类头按类别平均，测试集，24 个仿真小时；去掉推理芯片卫星和推理芯片卫星反传最上面几层，都用修订后的方法的步长。和主表（hpc5、hpc8）同样的种子比较。",
             "HumAID 的面内数据差异：hpc6 跑了种子 42，这里补种子 43、44，并加上只让强星训练加动量（三个种子）。")
    return Session("hpc10", "RESISC45：推理芯片卫星带来了什么；HumAID 的面内数据差异", tuple(runs), (), (), notes, (), tuple(contrasts))


# --- hpc11 and hpc12: the ground server on RESISC45; what the forward-only satellites add as the data spread grows -----------
GROUND_T3 = tuple("ground" + rows + gs for gs in ("", "+3gs") for rows in ("", "+hr"))   # the step keys: one station or three, head rule or not


def hpc11(steps):
    """(a) The server step of the ground-server baseline on RESISC45, one station and three, with and without the
    head rule (12 simulated hours, seed 42, validation, steps 1 to 100): the main table has no ground server on its
    main task yet (hpc12 runs it with seeds). (b) The revised method without the forward-only satellites at the
    within-plane spreads of hpc9 (three seeds, test split, at the revised method's step): how much of the gain at
    each spread comes from the forward-only satellites. ``steps``: hpc4's."""
    if ("t3", "revised+hr") not in steps:
        raise KeyError("no selected server step for ('t3', 'revised+hr'): run hpc4 and read its report first")
    runs, tunings = [], []
    for gs3 in (False, True):
        for rows in (False, True):
            labels = []
            for step in STEPS_WIDE:
                runs.append(Run(run_label("t3", "ground", head_rows=rows, server_lr=step, prefix="tune-", gs3=gs3), "t3", "ground",
                                hours=TUNE_HOURS, server_lr=step, head_rows=rows, gs3=gs3))
                labels.append((step, runs[-1].label))
            tunings.append(Tuning("t3", "ground" + ("+hr" if rows else "") + ("+3gs" if gs3 else ""), tuple(labels)))
    for alpha in ALPHAS:
        for seed in SEEDS[:3]:
            runs.append(Run(run_label("t3", "revised_noz", head_rows=True, seed=seed) + f"-sa{alpha:g}", "t3", "revised_noz", seed=seed,
                            server_lr=steps["t3", "revised+hr"], eval_split="test", head_rows=True, satellite_alpha=alpha))
    notes = ("地面服务器版在 RESISC45 上选步长：12 个仿真小时、验证集、种子 42，步长 1 到 100，规则与 hpc2、hpc4 相同；1 个和 3 个地面站，分类头按类别平均与否。",
             "去掉推理芯片卫星（每个轨道面一半的卫星和它们的数据都不参加）：RESISC45，分类头按类别平均，测试集，种子 42 到 44，面内数据差异 α=0.1、0.5、100，"
             "用修订后的方法的步长；和 hpc9 的同种子运行比较（α=5 在 hpc10）。")
    return Session("hpc11", "RESISC45：地面服务器选步长；面内数据差异下推理芯片卫星带来了什么", tuple(runs), tuple(tunings), (), notes)


def hpc12(steps):
    """The ground-server baseline on RESISC45 with five seeds, one station and three, with and without the head rule,
    test split, one simulated day, at the steps hpc11 selected: the ground-server rows of the main table on its main
    task. ``steps``: hpc11's."""
    missing = [("t3", key) for key in GROUND_T3 if ("t3", key) not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc11 and read its report first")
    runs = [Run(run_label("t3", "ground", head_rows=rows, seed=seed, gs3=gs3), "t3", "ground", seed=seed, eval_split="test", head_rows=rows, gs3=gs3,
                server_lr=steps["t3", "ground" + ("+hr" if rows else "") + ("+3gs" if gs3 else "")])
            for gs3 in (False, True) for rows in (False, True) for seed in SEEDS]
    notes = ("地面服务器版（HO-FL，地面站收齐各轨道面的更新再发回）在 RESISC45 上：1 个和 3 个地面站，分类头按类别平均与否，测试集，"
             "种子 42 到 46，24 个仿真小时，用 hpc11 选出的步长；和主表（hpc5、hpc8）同样的种子比较。",)
    return Session("hpc12", "RESISC45：地面服务器版，五个种子", tuple(runs), (), (), notes)


# --- hpc13 and hpc14: scarce backbone satellites with the server step selected again (2026-12-05) --------------------------
SCARCE_TUNED = (0.1, 0.05)
SCARCE_RETUNE = ("backbone", "per_node", "revised")


def hpc13():
    """The server step again for scarce backbone satellites (invitation probability 0.1 and 0.05) on RESISC45. hpc8
    ran them at the steps selected for the usual probability 0.5, and the backbone-only method fell to chance: is that
    the method, or a step chosen for about six senders a round applied to one? 12 simulated hours, seed 42,
    validation, steps 1 to 100; the step key is ``<config>+pib<probability>``."""
    runs, tunings = [], []
    for pi_b in SCARCE_TUNED:
        for config in SCARCE_RETUNE:
            labels = []
            for step in STEPS_WIDE:
                runs.append(Run(run_label("t3", config, pi_b=pi_b, server_lr=step, prefix="tune-"), "t3", config, hours=TUNE_HOURS, server_lr=step,
                                pi_b=pi_b))
                labels.append((step, runs[-1].label))
            tunings.append(Tuning("t3", f"{config}+pib{pi_b:g}", tuple(labels)))
    notes = ("RESISC45，强星受邀概率 0.1 和 0.05（常规 0.5）：只让强星训练、按节点混合、修订后的方法各自重新选服务器步长；"
             "12 个仿真小时、验证集、种子 42，步长 1 到 100，规则与 hpc2、hpc4 相同。",)
    return Session("hpc13", "RESISC45：强星变少时重新选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc14(steps):
    """Scarce backbone satellites on RESISC45 at the steps hpc13 selected for them (``steps``): three seeds, test
    split, one simulated day, the seeds of hpc8 (which used the steps of the usual probability)."""
    missing = [("t3", f"{config}+pib{pi_b:g}") for pi_b in SCARCE_TUNED for config in SCARCE_RETUNE
               if ("t3", f"{config}+pib{pi_b:g}") not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc13 and read its report first")
    runs, contrasts, labels = [], [], {}
    for pi_b in SCARCE_TUNED:
        for config in SCARCE_RETUNE:
            for seed in SEEDS[:3]:
                label = run_label("t3", config, pi_b=pi_b, seed=seed) + "-retuned"
                runs.append(Run(label, "t3", config, seed=seed, server_lr=steps["t3", f"{config}+pib{pi_b:g}"], eval_split="test", pi_b=pi_b))
                labels[config, pi_b, seed] = label
    for pi_b in SCARCE_TUNED:
        for other in ("backbone", "per_node"):
            contrasts.append(Contrast(f"RESISC45，强星受邀概率 {pi_b:g}，各自重新选步长：{CONFIGS['revised'][2]} 对 {CONFIGS[other][2]}",
                                      tuple((seed, labels["revised", pi_b, seed], labels[other, pi_b, seed]) for seed in SEEDS[:3])))
    notes = ("RESISC45，强星受邀概率 0.1 和 0.05，测试集，24 个仿真小时，种子 42 到 44；每种配置用 hpc13 为这个概率重新选出的步长。"
             "hpc8 用的是常规概率下选出的步长，同样的种子。",)
    return Session("hpc14", "RESISC45：强星变少、重新选步长之后", tuple(runs), (), (), notes, (), tuple(contrasts))


# --- hpc15 and hpc16: the search along the average of the past steps (variant trend, 2026-12-05) ----------------------------
def hpc15():
    """The server step of the revised method whose forward-only satellites probe along the average of the past steps
    (``trend``): steps 1 to 100, 12 simulated hours, validation, seeds 42 to 44 on all three tasks, and seed 42 with
    the head rule on the two vision tasks, as hpc7 did for the restart (the configurations it is compared with have
    all five steps on these seeds in hpc2, hpc4 and hpc7)."""
    runs, tunings = [], []

    def grid(task, seed=42, head_rows=False):
        labels = []
        for step in STEPS_WIDE:
            runs.append(Run(run_label(task, "revised_trend", head_rows=head_rows, server_lr=step, seed=None if seed == 42 else seed, prefix="tune-"),
                            task, "revised_trend", seed=seed, hours=TUNE_HOURS, server_lr=step, head_rows=head_rows))
            labels.append((step, runs[-1].label))
        return tuple(labels)

    for task in ("t3", "t2", "t1"):
        tunings.append(Tuning(task, "revised_trend", grid(task)))
        for seed in ROBUST_SEEDS:
            grid(task, seed=seed)
    for task in ("t3", "t2"):
        tunings.append(Tuning(task, "revised_trend+hr", grid(task, head_rows=True)))
    notes = ("全部是 12 个仿真小时、验证集；服务器步长 1、3、10、30、100；种子 42 到 44（分类头按类别平均的版本只有种子 42）。",
             "沿平均方向测步长：推理芯片卫星不再沿上一轮的更新测损失，而沿过去各轮更新的平均（每轮保留 0.9 的旧平均、加 0.1 的新更新）；"
             "测出的步长也加在这个平均方向上。平均把来回摆动的部分抵消掉，只留下各轮一致的方向。")
    return Session("hpc15", "沿过去各轮更新的平均方向测步长：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc16(steps):
    """The revised method with the search along the average of the past steps, test split, one simulated day, at the
    steps hpc15 selected: five seeds on RESISC45 with and without the head rule, EuroSAT and HumAID (the main table's
    seeds), and three seeds where the method matters most on RESISC45: within-plane spreads 0.1 and 0.5 with the head
    rule (hpc9's seeds) and backbone satellites invited with probability 0.1 and 0.05 (hpc8's seeds)."""
    keys = [("t3", "revised_trend"), ("t3", "revised_trend+hr"), ("t2", "revised_trend"), ("t1", "revised_trend")]
    missing = [key for key in keys if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc15 and read its report first")
    runs = [Run(run_label(task, "revised_trend", head_rows=rows, seed=seed), task, "revised_trend", seed=seed, eval_split="test", head_rows=rows,
                server_lr=steps[task, "revised_trend" + ("+hr" if rows else "")])
            for task, rows in (("t3", False), ("t3", True), ("t2", False), ("t1", False)) for seed in SEEDS]
    runs += [Run(run_label("t3", "revised_trend", head_rows=True, seed=seed) + f"-sa{alpha:g}", "t3", "revised_trend", seed=seed, eval_split="test",
                 head_rows=True, satellite_alpha=alpha, server_lr=steps["t3", "revised_trend+hr"]) for alpha in (0.1, 0.5) for seed in SEEDS[:3]]
    runs += [Run(run_label("t3", "revised_trend", pi_b=pi_b, seed=seed), "t3", "revised_trend", seed=seed, eval_split="test", pi_b=pi_b,
                 server_lr=steps["t3", "revised_trend"]) for pi_b in (0.1, 0.05) for seed in SEEDS[:3]]
    notes = ("沿过去各轮更新的平均方向测步长，测试集，24 个仿真小时，用 hpc15 选出的步长：RESISC45（分类头按类别平均与否）、EuroSAT、HumAID 各五个种子，"
             "和主表（hpc3、hpc5、hpc8）同样的种子比较；RESISC45 面内数据差异 α=0.1、0.5（分类头按类别平均，和 hpc9 同样的种子）"
             "和强星受邀概率 0.1、0.05（和 hpc8 同样的种子）各三个种子。",)
    return Session("hpc16", "沿平均方向测步长：主表、面内差异大、强星稀缺", tuple(runs), (), (), notes)


# --- hpc17: forward-only satellites that backpropagate the top blocks, where their data differ most (2026-12-05) ------------
def hpc17(steps):
    """EXPLORATORY, CHANGES A HARDWARE ASSUMPTION (``ztop``): on RESISC45 with the head rule, forward-only satellites
    that backpropagate the top blocks, (a) at the within-plane spreads of hpc9 (three seeds) and (b) with River held
    only by them (three seeds), at the revised method's step: what one block of backpropagation on the weakest
    satellites would add where their data are most their own. ``steps``: hpc4's."""
    if ("t3", "revised+hr") not in steps:
        raise KeyError("no selected server step for ('t3', 'revised+hr'): run hpc4 and read its report first")
    step = steps["t3", "revised+hr"]
    runs = [Run(run_label("t3", "revised_ztop", head_rows=True, seed=seed) + f"-sa{alpha:g}", "t3", "revised_ztop", seed=seed, server_lr=step,
                eval_split="test", head_rows=True, satellite_alpha=alpha) for alpha in ALPHAS for seed in SEEDS[:3]]
    runs += [Run(run_label("t3", "revised_ztop", zonly=True, head_rows=True, seed=seed), "t3", "revised_ztop", seed=seed, server_lr=step,
                 eval_split="test", head_rows=True, zonly=True) for seed in SEEDS[:3]]
    notes = ("探索，改变了硬件假设：推理芯片卫星反传最上面几层（ViT 12 层里的上 3 层）。RESISC45，分类头按类别平均，测试集，24 个仿真小时，"
             "种子 42 到 44，用修订后的方法的步长；面内数据差异 α=0.1、0.5、100（和 hpc9、hpc11 的同种子运行比较），以及 River 只放在推理芯片卫星上（和 hpc5 比较）。",)
    return Session("hpc17", "探索：推理芯片卫星反传最上面几层，在它们的数据最独特的地方", tuple(runs), (), (), notes)


# --- hpc18: the cut that follows the orbit, where the method matters most (2026-12-05) -----------------------------------
def hpc18(steps):
    """The static version (every hybrid satellite keeps its imaging cut) on RESISC45 where the method matters most:
    within-plane spreads 0.1 and 0.5 with the head rule (hpc9's seeds) and backbone satellites invited with probability
    0.1 and 0.05 (hpc8's seeds), three seeds, test split, one simulated day, at the static version's step from hpc4.
    The main table has the orbit-aware cut ahead by 1.8 points with the usual data; does that grow here?"""
    missing = [key for key in (("t3", "static"), ("t3", "static+hr")) if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc4 and read its report first")
    runs = [Run(run_label("t3", "static", head_rows=True, seed=seed) + f"-sa{alpha:g}", "t3", "static", seed=seed, eval_split="test",
                head_rows=True, satellite_alpha=alpha, server_lr=steps["t3", "static+hr"]) for alpha in (0.1, 0.5) for seed in SEEDS[:3]]
    runs += [Run(run_label("t3", "static", pi_b=pi_b, seed=seed), "t3", "static", seed=seed, eval_split="test", pi_b=pi_b,
                 server_lr=steps["t3", "static"]) for pi_b in (0.1, 0.05) for seed in SEEDS[:3]]
    notes = ("静态版（GPU 卫星的分界固定为成像时的分界，不随轨道状态往上移）：RESISC45，测试集，24 个仿真小时，三个种子，用 hpc4 选出的步长；"
             "面内数据差异 α=0.1、0.5（分类头按类别平均，和 hpc9 同样的种子），强星受邀概率 0.1、0.05（和 hpc8 同样的种子）。",)
    return Session("hpc18", "RESISC45：分界随轨道调整，在数据差异大和强星稀缺时值多少", tuple(runs), (), (), notes)


# --- hpc19 and hpc20: what the ground costs apart from the aggregation rule; scarce backbone satellites on EuroSAT ----------
GROUND_REVISED_T3 = tuple("ground_revised" + rows + gs for gs in ("", "+3gs") for rows in ("", "+hr"))   # the step keys
SCARCE_RETUNE_T2 = ("backbone", "per_node", "revised", "revised_nosearch", "revised_trend")


def hpc19():
    """(a) The server step of the ground server with the revised aggregation (first-order mean over the senders and
    the search; HO-FL's fixed cuts, which are the static version's) on RESISC45, one station and three, with and
    without the head rule. Against ground-server HO-FL it measures the aggregation rule; against the static version in
    orbit it measures the ground itself (which planes can take part and how the model travels). (b) The server step
    again for scarce backbone satellites on EuroSAT (invitation probability 0.1 and 0.05), as hpc13 did on RESISC45:
    hpc3 ran them at the usual probability's steps and every method swung. 12 simulated hours, seed 42, validation,
    steps 1 to 100."""
    runs, tunings = [], []
    for gs3 in (False, True):
        for rows in (False, True):
            labels = []
            for step in STEPS_WIDE:
                runs.append(Run(run_label("t3", "ground_revised", head_rows=rows, server_lr=step, prefix="tune-", gs3=gs3), "t3", "ground_revised",
                                hours=TUNE_HOURS, server_lr=step, head_rows=rows, gs3=gs3))
                labels.append((step, runs[-1].label))
            tunings.append(Tuning("t3", "ground_revised" + ("+hr" if rows else "") + ("+3gs" if gs3 else ""), tuple(labels)))
    for pi_b in SCARCE_TUNED:
        for config in SCARCE_RETUNE_T2:
            labels = []
            for step in STEPS_WIDE:
                runs.append(Run(run_label("t2", config, pi_b=pi_b, server_lr=step, prefix="tune-"), "t2", config, hours=TUNE_HOURS, server_lr=step,
                                pi_b=pi_b))
                labels.append((step, runs[-1].label))
            tunings.append(Tuning("t2", f"{config}+pib{pi_b:g}", tuple(labels)))
    notes = ("地面服务器换成修订后的聚合（一阶按送来的人数平均、推理芯片卫星测步长；分界和 HO-FL、静态版一样固定）：RESISC45 上选步长，"
             "1 个和 3 个地面站，分类头按类别平均与否。和地面服务器版 HO-FL 比，差的是聚合规则；和在轨的静态版比，差的只是地面站本身。",
             "EuroSAT，强星受邀概率 0.1 和 0.05（常规 0.5）：只让强星训练、按节点混合、修订后的方法、不测步长、沿平均方向测步长各自重新选步长，"
             "和 hpc13 在 RESISC45 上做的一样。",
             "都是 12 个仿真小时、验证集、种子 42，步长 1 到 100，规则与 hpc2、hpc4 相同。")
    return Session("hpc19", "地面站本身的代价；EuroSAT 强星变少时重新选步长", tuple(runs), tuple(tunings), (), notes)


def hpc20(steps):
    """The runs hpc19 selected steps for: the ground server with the revised aggregation on RESISC45 with the main
    table's five seeds, and scarce backbone satellites on EuroSAT with hpc3's three seeds, test split, one simulated
    day. ``steps``: hpc19's."""
    keys = [("t3", key) for key in GROUND_REVISED_T3] + [("t2", f"{config}+pib{pi_b:g}") for pi_b in SCARCE_TUNED for config in SCARCE_RETUNE_T2]
    missing = [key for key in keys if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc19 and read its report first")
    runs = [Run(run_label("t3", "ground_revised", head_rows=rows, seed=seed, gs3=gs3), "t3", "ground_revised", seed=seed, eval_split="test",
                head_rows=rows, gs3=gs3, server_lr=steps["t3", "ground_revised" + ("+hr" if rows else "") + ("+3gs" if gs3 else "")])
            for gs3 in (False, True) for rows in (False, True) for seed in SEEDS]
    labels, contrasts = {}, []
    for pi_b in SCARCE_TUNED:
        for config in SCARCE_RETUNE_T2:
            for seed in SEEDS[:3]:
                label = run_label("t2", config, pi_b=pi_b, seed=seed) + "-retuned"
                runs.append(Run(label, "t2", config, seed=seed, server_lr=steps["t2", f"{config}+pib{pi_b:g}"], eval_split="test", pi_b=pi_b))
                labels[config, pi_b, seed] = label
    for pi_b in SCARCE_TUNED:
        for ours, other in (("revised", "backbone"), ("revised", "per_node"), ("revised", "revised_nosearch"), ("revised_trend", "revised"),
                            ("revised_trend", "backbone")):
            contrasts.append(Contrast(f"EuroSAT，强星受邀概率 {pi_b:g}，各自重新选步长：{CONFIGS[ours][2]} 对 {CONFIGS[other][2]}",
                                      tuple((seed, labels[ours, pi_b, seed], labels[other, pi_b, seed]) for seed in SEEDS[:3])))
    notes = ("地面服务器换成修订后的聚合：RESISC45，1 个和 3 个地面站，分类头按类别平均与否，测试集，种子 42 到 46，24 个仿真小时，用 hpc19 选出的步长；"
             "和地面服务器版 HO-FL（hpc12）、在轨的静态版和修订后的方法（hpc5、hpc8）同样的种子比较。",
             "EuroSAT，强星受邀概率 0.1 和 0.05，测试集，24 个仿真小时，种子 42 到 44；每种配置用 hpc19 为这个概率重新选出的步长。"
             "hpc3 用的是常规概率下选出的步长，同样的种子。")
    return Session("hpc20", "地面站本身的代价（五个种子）；EuroSAT 强星变少、重新选步长之后", tuple(runs), (), (), notes, (), tuple(contrasts))


# --- hpc21: the hybrid satellites' memory where the method matters most (2026-12-05) ---------------------------------------
LADDER = ("revised_hmore", "revised_hless", "revised_hless2")   # one ladder step more, one and two less than the default


def hpc21(steps):
    """How many blocks the hybrid satellites can backpropagate through, on RESISC45 where the method matters most.
    hpc18 found the orbit-aware cut 7 to 13 points ahead of the static one when the data of a plane differ or the
    backbone satellites are scarce (1.8 with the usual data): is that the number of blocks the hybrid satellites
    train? One ladder step more (idle 0, imaging 3), one and two less (6 and 9; 9 and 12) than the default (3 and 6):
    within-plane spreads 0.1, 0.5 and the default with the head rule (hpc9's and the main table's seeds), backbone
    satellites invited with probability 0.1 and 0.05 (hpc8's seeds); three seeds, test split, one simulated day, at
    the revised method's step from hpc4. ``steps``: hpc4's."""
    missing = [key for key in (("t3", "revised"), ("t3", "revised+hr")) if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc4 and read its report first")
    runs, labels, contrasts = [], {}, []
    for alpha in (0.1, 0.5, None):
        for config in LADDER:
            for seed in SEEDS[:3]:
                label = run_label("t3", config, head_rows=True, seed=seed) + (f"-sa{alpha:g}" if alpha is not None else "")
                runs.append(Run(label, "t3", config, seed=seed, eval_split="test", head_rows=True, satellite_alpha=alpha,
                                server_lr=steps["t3", "revised+hr"]))
                labels[config, alpha, seed] = label
    for pi_b in (0.1, 0.05):
        for config in LADDER:
            for seed in SEEDS[:3]:
                label = run_label("t3", config, pi_b=pi_b, seed=seed)
                runs.append(Run(label, "t3", config, seed=seed, eval_split="test", pi_b=pi_b, server_lr=steps["t3", "revised"]))
                labels[config, f"pib{pi_b:g}", seed] = label
    for setting, text in ((0.1, "面内数据差异 α=0.1"), (0.5, "面内数据差异 α=0.5"), (None, "常规数据"), ("pib0.1", "强星受邀概率 0.1"),
                          ("pib0.05", "强星受邀概率 0.05")):
        contrasts.append(Contrast(f"RESISC45，{text}：{CONFIGS['revised_hmore'][2]} 对 {CONFIGS['revised_hless2'][2]}",
                                  tuple((seed, labels["revised_hmore", setting, seed], labels["revised_hless2", setting, seed]) for seed in SEEDS[:3])))
    notes = ("GPU 卫星的显存（能反传几层）：默认空闲时分界 3、成像时 6（ViT 共 12 层）；多一档是 0 和 3，少一档是 6 和 9，少两档是 9 和 12。",
             "RESISC45，测试集，24 个仿真小时，种子 42 到 44，用修订后的方法在 hpc4 选出的步长：面内数据差异 α=0.1、0.5 和常规数据（分类头按类别平均，"
             "和 hpc9、主表同样的种子），强星受邀概率 0.1、0.05（和 hpc8 同样的种子）。默认档位的结果在 hpc5、hpc8、hpc9。")
    return Session("hpc21", "RESISC45：GPU 卫星能反传几层，在数据差异大和强星稀缺时值多少", tuple(runs), (), (), notes, (), tuple(contrasts))


# --- hpc22: the search that can take back part of the last step (variant back, 2026-12-05) ---------------------------------
def hpc22():
    """The server step of the revised method whose forward-only satellites also probe one step behind the model, so
    that the search can take back part of a step that went too far (``back``): steps 1 to 100, 12 simulated hours,
    validation, seeds 42 to 44 on all three tasks and seed 42 with the head rule on the vision tasks (as hpc7 and
    hpc15 did for their variants), and seed 42 with scarce backbone satellites (invitation probability 0.1 and 0.05)
    on EuroSAT and RESISC45, where the plain search swings (as hpc13 and hpc19 did for the others)."""
    runs, tunings = [], []

    def grid(task, seed=42, head_rows=False, pi_b=None):
        labels = []
        for step in STEPS_WIDE:
            runs.append(Run(run_label(task, "revised_back", head_rows=head_rows, pi_b=pi_b, server_lr=step, seed=None if seed == 42 else seed,
                                      prefix="tune-"), task, "revised_back", seed=seed, hours=TUNE_HOURS, server_lr=step, head_rows=head_rows, pi_b=pi_b))
            labels.append((step, runs[-1].label))
        return tuple(labels)

    for task in ("t3", "t2", "t1"):
        tunings.append(Tuning(task, "revised_back", grid(task)))
        for seed in ROBUST_SEEDS:
            grid(task, seed=seed)
    for task in ("t3", "t2"):
        tunings.append(Tuning(task, "revised_back+hr", grid(task, head_rows=True)))
    for task in ("t2", "t3"):
        for pi_b in SCARCE_TUNED:
            tunings.append(Tuning(task, f"revised_back+pib{pi_b:g}", grid(task, pi_b=pi_b)))
    notes = ("全部是 12 个仿真小时、验证集；服务器步长 1、3、10、30、100；种子 42 到 44（分类头按类别平均、强星稀缺的版本只有种子 42）。",
             "可以往回走的测步长：推理芯片卫星在上一步之前（也就是上一轮的模型）、当前模型和往前一步三处测损失；"
             "如果损失在上一步之前最小，说明上一步走过头了，这一轮就撤回上一步的一部分（最多撤回整步）。原来的测步长只能往前加，不能撤回。")
    return Session("hpc22", "可以撤回上一步的测步长：选服务器步长", tuple(runs), tuple(tunings), (), notes)


# --- hpc23: the regime map and the scarce backbone satellites with five seeds (2026-12-05) ----------------------------------
REGIME_T3_FIVE = REGIME_T3 + ("revised_noz", "static")
SCARCE_T3_FIVE = ("ideal", "revised", "revised_nosearch", "static")
SCARCE_T3_RETUNED = ("backbone", "per_node")


def hpc23(steps):
    """Seeds 45 and 46 for the two figures of where the method matters most, so that they stand on five seeds as the
    main table does: (a) the within-plane spreads 0.1, 0.5 and 100 on RESISC45 with the head rule (hpc9, hpc11, hpc18:
    seeds 42 to 44), plus the static version at 100 with all five seeds (hpc18 ran 0.1 and 0.5 only); (b) backbone
    satellites invited with probability 0.1 and 0.05 (hpc8, hpc14, hpc18), the baselines at the steps hpc13 selected
    for them. ``steps``: hpc4's and hpc13's."""
    needed = ([("t3", config + "+hr") for config in REGIME_T3 + ("revised", "static")] + [("t3", config) for config in SCARCE_T3_FIVE]
              + [("t3", f"{config}+pib{pi_b:g}") for config in SCARCE_T3_RETUNED for pi_b in SCARCE_TUNED])
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc4 and hpc13 and read their reports first")
    runs, labels, contrasts = [], {}, []
    for alpha in ALPHAS:
        for config in REGIME_T3_FIVE:
            seeds = SEEDS if (config == "static" and alpha == 100.0) else SEEDS[3:]
            for seed in seeds:
                label = run_label("t3", config, head_rows=True, seed=seed) + f"-sa{alpha:g}"
                step = steps["t3", ("revised" if config == "revised_noz" else config) + "+hr"]
                runs.append(Run(label, "t3", config, seed=seed, server_lr=step, eval_split="test", head_rows=True, satellite_alpha=alpha))
    for pi_b in SCARCE_TUNED:
        for config in SCARCE_T3_FIVE:
            for seed in SEEDS[3:]:
                runs.append(Run(run_label("t3", config, pi_b=pi_b, seed=seed), "t3", config, seed=seed, server_lr=steps["t3", config],
                                eval_split="test", pi_b=pi_b))
        for config in SCARCE_T3_RETUNED:
            for seed in SEEDS[3:]:
                runs.append(Run(run_label("t3", config, pi_b=pi_b, seed=seed) + "-retuned", "t3", config, seed=seed,
                                server_lr=steps["t3", f"{config}+pib{pi_b:g}"], eval_split="test", pi_b=pi_b))
    notes = ("RESISC45，测试集，24 个仿真小时，种子 45、46（种子 42 到 44 在 hpc8、hpc9、hpc11、hpc14、hpc18），让面内数据差异和强星稀缺两张图也有五个种子，和主表一样。",
             "面内数据差异 α=0.1、0.5、100，分类头按类别平均：理想中心化、只让强星训练（也加动量）、修订后的方法、不测步长、按节点混合、去掉推理芯片卫星、静态版；"
             "静态版在 α=100 时五个种子都在这里跑。各配置用 hpc4 选出的步长（去掉推理芯片卫星用修订后的方法的步长）。",
             "强星受邀概率 0.1、0.05：理想中心化、修订后的方法、不测步长、静态版用 hpc4 的步长；只让强星训练和按节点混合用 hpc13 为稀缺时重新选出的步长。")
    return Session("hpc23", "RESISC45：面内数据差异和强星稀缺，补到五个种子", tuple(runs), (), (), notes)


# --- hpc24 and hpc25: the mean over the senders shrunk by the measured noise scale (2026-12-05) -----------------------------


def hpc24():
    """The server step of the revised method whose first-order mean is shrunk by the round's measured noise scale
    (``fo_shrink``): what hpc22 ran for ``back`` (steps 1 to 100, 12 simulated hours, validation; seeds 42 to 44 on all
    three tasks, seed 42 with the head rule and with scarce backbone satellites), and the ground server with the
    same aggregation, one and three stations, with the head rule (as hpc19 did for the mean over the senders)."""
    runs, tunings = [], []

    def grid(task, config="revised_shrink", seed=42, head_rows=False, pi_b=None, gs3=False):
        labels = []
        for step in STEPS_WIDE:
            runs.append(Run(run_label(task, config, head_rows=head_rows, pi_b=pi_b, server_lr=step, seed=None if seed == 42 else seed,
                                      prefix="tune-", gs3=gs3), task, config, seed=seed, hours=TUNE_HOURS, server_lr=step, head_rows=head_rows,
                            pi_b=pi_b, gs3=gs3))
            labels.append((step, runs[-1].label))
        return tuple(labels)

    for task in ("t3", "t2", "t1"):
        tunings.append(Tuning(task, "revised_shrink", grid(task)))
        for seed in ROBUST_SEEDS:
            grid(task, seed=seed)
    for task in ("t3", "t2"):
        tunings.append(Tuning(task, "revised_shrink+hr", grid(task, head_rows=True)))
    for task in ("t2", "t3"):
        for pi_b in SCARCE_TUNED:
            tunings.append(Tuning(task, f"revised_shrink+pib{pi_b:g}", grid(task, pi_b=pi_b)))
    for gs3 in (False, True):
        tunings.append(Tuning("t3", "ground_shrink+hr" + ("+3gs" if gs3 else ""), grid("t3", "ground_shrink", head_rows=True, gs3=gs3)))
    notes = ("全部是 12 个仿真小时、验证集；服务器步长 1、3、10、30、100；种子 42 到 44（分类头按类别平均、强星稀缺、地面服务器版只有种子 42）。",
             "按噪声收缩的平均：每一层的一阶更新原来除以发来者的人数 n（按发来者平均）；现在除以 n + c，c 是这一轮从各卫星自己的更新测出的噪声规模"
             "（要多少颗卫星的平均，信号才和噪声一样大），最多到 HO-FL 的规则（除以所有计入的卫星）。发来者多的层几乎不变，"
             "只有一两颗卫星发来、而这一轮的更新又很吵时，这一层的步子变小。")
    return Session("hpc24", "按测出的噪声收缩的一阶平均：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc25(steps):
    """The runs hpc24 selected steps for, test split, one simulated day, at the step selected with the usual data
    (no re-selection for a regime, which a deployment could not do): the main table (RESISC45 with and without the
    head rule, EuroSAT, HumAID; five seeds), the regimes where the mean over the senders swung or collapsed (RESISC45
    within-plane spreads 0.1 and 0.5 with the head rule, EuroSAT 0.1 and 0.5, HumAID 0.1, whose curves swing most under
    the mean over the senders; backbone satellites invited with probability 0.1 and 0.05 on
    RESISC45 and EuroSAT; the hybrid satellites two memory steps short with probability 0.1; three seeds), and the
    ground server with the same aggregation (one and three stations, head rule, five seeds). ``steps``: hpc24's."""
    keys = [("t3", "revised_shrink"), ("t3", "revised_shrink+hr"), ("t2", "revised_shrink"), ("t1", "revised_shrink"),
            ("t3", "ground_shrink+hr"), ("t3", "ground_shrink+hr+3gs")]
    missing = [key for key in keys if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc24 and read its report first")
    runs = []
    for task, rows in (("t3", False), ("t3", True), ("t2", False), ("t1", False)):
        for seed in SEEDS:
            runs.append(Run(run_label(task, "revised_shrink", head_rows=rows, seed=seed), task, "revised_shrink", seed=seed, eval_split="test",
                            head_rows=rows, server_lr=steps[task, "revised_shrink" + ("+hr" if rows else "")]))
    for alpha in (0.1, 0.5):
        for seed in SEEDS[:3]:
            runs.append(Run(run_label("t3", "revised_shrink", head_rows=True, seed=seed) + f"-sa{alpha:g}", "t3", "revised_shrink", seed=seed,
                            eval_split="test", head_rows=True, satellite_alpha=alpha, server_lr=steps["t3", "revised_shrink+hr"]))
    for task, alphas in (("t2", (0.1, 0.5)), ("t1", (0.1,))):   # where the mean over the senders swings most (hpc6, hpc10)
        for alpha in alphas:
            for seed in SEEDS[:3]:
                runs.append(Run(run_label(task, "revised_shrink", seed=seed) + f"-sa{alpha:g}", task, "revised_shrink", seed=seed,
                                eval_split="test", satellite_alpha=alpha, server_lr=steps[task, "revised_shrink"]))
    for task in ("t3", "t2"):
        for pi_b in SCARCE_TUNED:
            for seed in SEEDS[:3]:
                runs.append(Run(run_label(task, "revised_shrink", pi_b=pi_b, seed=seed), task, "revised_shrink", seed=seed, eval_split="test",
                                pi_b=pi_b, server_lr=steps[task, "revised_shrink"]))
    for seed in SEEDS[:3]:
        runs.append(Run(run_label("t3", "shrink_hless2", pi_b=0.1, seed=seed), "t3", "shrink_hless2", seed=seed, eval_split="test", pi_b=0.1,
                        server_lr=steps["t3", "revised_shrink"]))
    for gs3 in (False, True):
        for seed in SEEDS:
            runs.append(Run(run_label("t3", "ground_shrink", head_rows=True, seed=seed, gs3=gs3), "t3", "ground_shrink", seed=seed,
                            eval_split="test", head_rows=True, gs3=gs3, server_lr=steps["t3", "ground_shrink+hr" + ("+3gs" if gs3 else "")]))
    notes = ("测试集，24 个仿真小时；步长都是 hpc24 在常规数据上选的，面内数据差异、强星稀缺、显存少两档时不重新选（部署时做不到）。",
             "主表：RESISC45（分类头平均与否）、EuroSAT、HumAID，种子 42 到 46；面内数据差异 α=0.1、0.5（RESISC45 分类头平均、EuroSAT）和 α=0.1（HumAID）、"
             "强星受邀概率 0.1、0.05（RESISC45 和 EuroSAT）、GPU 卫星显存少两档且强星受邀 0.1，种子 42 到 44；地面服务器版 1 个和 3 个地面站（分类头平均），种子 42 到 46。",
             "对照（同样的种子）在主表（hpc5、hpc8 等）、hpc3、hpc8、hpc9、hpc12、hpc18、hpc20、hpc21 里，由分析脚本配对比较。")
    return Session("hpc25", "按测出的噪声收缩的一阶平均：测试集", tuple(runs), (), (), notes)


# --- hpc26 and hpc27: HO-FL's rule with the step search, the other end of the shrink (2026-12-05) -------------------------


def hpc26():
    """The server step of the revised method with HO-FL's rule for the first-order part (each tensor's sum divided by
    all participants, not by its senders) and the step search: the grid of hpc24, so that the three rules (mean over
    the senders, shrunk mean, HO-FL's rule) meet on the same runs. In hpc24 the shrunk mean sat at HO-FL's rule for
    the lowest block in 57 % to 89 % of the rounds; whether the measured noise scale adds anything beyond that rule is
    what this and hpc27 answer. The ground server with HO-FL's rule and the step search, one and three stations, with
    the head rule, separates the search from the rule there (hpc19 and hpc24 changed both at once)."""
    runs, tunings = [], []

    def grid(task, config="revised_all", seed=42, head_rows=False, pi_b=None, gs3=False):
        labels = []
        for step in STEPS_WIDE:
            runs.append(Run(run_label(task, config, head_rows=head_rows, pi_b=pi_b, server_lr=step, seed=None if seed == 42 else seed,
                                      prefix="tune-", gs3=gs3), task, config, seed=seed, hours=TUNE_HOURS, server_lr=step, head_rows=head_rows,
                            pi_b=pi_b, gs3=gs3))
            labels.append((step, runs[-1].label))
        return tuple(labels)

    for task in ("t3", "t2", "t1"):
        tunings.append(Tuning(task, "revised_all", grid(task)))
        for seed in ROBUST_SEEDS:
            grid(task, seed=seed)
    for task in ("t3", "t2"):
        tunings.append(Tuning(task, "revised_all+hr", grid(task, head_rows=True)))
    for task in ("t2", "t3"):
        for pi_b in SCARCE_TUNED:
            tunings.append(Tuning(task, f"revised_all+pib{pi_b:g}", grid(task, pi_b=pi_b)))
    for gs3 in (False, True):
        tunings.append(Tuning("t3", "ground_line+hr" + ("+3gs" if gs3 else ""), grid("t3", "ground_line", head_rows=True, gs3=gs3)))
    notes = ("全部是 12 个仿真小时、验证集；服务器步长 1、3、10、30、100；种子 42 到 44（分类头按类别平均、强星稀缺、地面服务器版只有种子 42）。和 hpc24 同一个网格。",
             "HO-FL 的规则：每一层的一阶更新之和除以这一轮所有计入的卫星，不管有几颗卫星发来了这一层。按噪声收缩的平均在 hpc24 里一半以上的轮次停在这个规则上；"
             "这里把两者分开：测出的噪声规模如果只是让我们回到 HO-FL 的规则，这一组应该和 hpc24 一样好。")
    return Session("hpc26", "HO-FL 的一阶规则加步长搜索：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc27(steps):
    """hpc25 with HO-FL's rule for the first-order part instead of the shrunk mean: the same runs, seeds and settings,
    at the step hpc26 selected with the usual data (no re-selection for a regime). ``steps``: hpc26's."""
    keys = [("t3", "revised_all"), ("t3", "revised_all+hr"), ("t2", "revised_all"), ("t1", "revised_all"),
            ("t3", "ground_line+hr"), ("t3", "ground_line+hr+3gs")]
    missing = [key for key in keys if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc26 and read its report first")
    runs = []
    for task, rows in (("t3", False), ("t3", True), ("t2", False), ("t1", False)):
        for seed in SEEDS:
            runs.append(Run(run_label(task, "revised_all", head_rows=rows, seed=seed), task, "revised_all", seed=seed, eval_split="test",
                            head_rows=rows, server_lr=steps[task, "revised_all" + ("+hr" if rows else "")]))
    for alpha in (0.1, 0.5):
        for seed in SEEDS[:3]:
            runs.append(Run(run_label("t3", "revised_all", head_rows=True, seed=seed) + f"-sa{alpha:g}", "t3", "revised_all", seed=seed,
                            eval_split="test", head_rows=True, satellite_alpha=alpha, server_lr=steps["t3", "revised_all+hr"]))
    for task, alphas in (("t2", (0.1, 0.5)), ("t1", (0.1,))):
        for alpha in alphas:
            for seed in SEEDS[:3]:
                runs.append(Run(run_label(task, "revised_all", seed=seed) + f"-sa{alpha:g}", task, "revised_all", seed=seed,
                                eval_split="test", satellite_alpha=alpha, server_lr=steps[task, "revised_all"]))
    for task in ("t3", "t2"):
        for pi_b in SCARCE_TUNED:
            for seed in SEEDS[:3]:
                runs.append(Run(run_label(task, "revised_all", pi_b=pi_b, seed=seed), task, "revised_all", seed=seed, eval_split="test",
                                pi_b=pi_b, server_lr=steps[task, "revised_all"]))
    for seed in SEEDS[:3]:
        runs.append(Run(run_label("t3", "all_hless2", pi_b=0.1, seed=seed), "t3", "all_hless2", seed=seed, eval_split="test", pi_b=0.1,
                        server_lr=steps["t3", "revised_all"]))
    for gs3 in (False, True):
        for seed in SEEDS:
            runs.append(Run(run_label("t3", "ground_line", head_rows=True, seed=seed, gs3=gs3), "t3", "ground_line", seed=seed,
                            eval_split="test", head_rows=True, gs3=gs3, server_lr=steps["t3", "ground_line+hr" + ("+3gs" if gs3 else "")]))
    notes = ("测试集，24 个仿真小时；步长都是 hpc26 在常规数据上选的，面内数据差异、强星稀缺、显存少两档时不重新选。运行、种子、设置和 hpc25 一一对应，"
             "只是一阶部分照 HO-FL 的规则除以全部参与者。",
             "三种一阶规则（按发来者平均、按噪声收缩、HO-FL 的规则）在同样的种子、同样的设置下由分析脚本配对比较。")
    return Session("hpc27", "HO-FL 的一阶规则加步长搜索：测试集", tuple(runs), (), (), notes)


# --- hpc28: the baselines that share the method's aggregation, under the two new rules (2026-12-05) ------------------------


def hpc28():
    """The server step of the hybrid-by-node and the static baselines under the shrunk mean and under HO-FL's rule (both
    with the step search), wherever their mean-over-the-senders versions have test runs: hybrid by node on RESISC45
    with and without the head rule, on EuroSAT, and with scarce backbone satellites on both (re-selected there, as
    hpc13 and hpc19 did); the static version on RESISC45 with and without the head rule. Seed 42, validation, 12
    simulated hours, steps 1 to 100. Whichever rule the method keeps, its paired baselines then get the same rule."""
    runs, tunings = [], []

    def grid(task, config, head_rows=False, pi_b=None):
        labels = []
        for step in STEPS_WIDE:
            runs.append(Run(run_label(task, config, head_rows=head_rows, pi_b=pi_b, server_lr=step, prefix="tune-"), task, config,
                            hours=TUNE_HOURS, server_lr=step, head_rows=head_rows, pi_b=pi_b))
            labels.append((step, runs[-1].label))
        key = config + ("+hr" if head_rows else "") + (f"+pib{pi_b:g}" if pi_b is not None else "")
        tunings.append(Tuning(task, key, tuple(labels)))

    for config in ("per_node_shrink", "per_node_all"):
        grid("t3", config)
        grid("t3", config, head_rows=True)
        grid("t2", config)
        for task in ("t3", "t2"):
            for pi_b in SCARCE_TUNED:
                grid(task, config, pi_b=pi_b)
    for config in ("static_shrink", "static_all"):
        grid("t3", config)
        grid("t3", config, head_rows=True)
    notes = ("按节点混合和静态分界这两个对照和我们的方法共用聚合规则；方法的一阶规则如果从“按发来者平均”换成“按噪声收缩”或“HO-FL 的规则”，"
             "它们也要换，才算公平。这里给两种规则各选一次步长：按节点混合在 RESISC45（分类头平均与否）、EuroSAT，以及两个任务上强星受邀 0.1、0.05"
             "（和 hpc13、hpc19 一样为稀缺设置重选）；静态分界在 RESISC45（分类头平均与否）。",
             "都是 12 个仿真小时、验证集、种子 42，步长 1 到 100。")
    return Session("hpc28", "两种新一阶规则下的按节点混合和静态分界：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc29(steps):
    """The hybrid-by-node and static baselines under the shrunk mean and under HO-FL's rule, test split, one simulated
    day, at the steps hpc28 selected: the main table (RESISC45 with and without the head rule, hybrid by node also on
    EuroSAT; five seeds), the within-plane spreads 0.1 and 0.5 on RESISC45 with the head rule and scarce backbone
    satellites (0.1, 0.05; hybrid by node on both tasks at the steps re-selected for scarcity, the static version on
    RESISC45 at its usual step, as hpc8, hpc14 and hpc20 did; three seeds). They pair with hpc25 and hpc27 seed by
    seed. ``steps``: hpc28's."""
    needed = [(task, f"per_node_{rule}{suffix}") for rule in ("shrink", "all")
              for task, suffix in (("t3", ""), ("t3", "+hr"), ("t2", ""), ("t3", "+pib0.1"), ("t3", "+pib0.05"), ("t2", "+pib0.1"), ("t2", "+pib0.05"))]
    needed += [("t3", f"static_{rule}{suffix}") for rule in ("shrink", "all") for suffix in ("", "+hr")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: run hpc28 and read its report first")
    runs = []
    for rule in ("shrink", "all"):
        node, static = f"per_node_{rule}", f"static_{rule}"
        for config, tasks in ((node, ("t3", "t2")), (static, ("t3",))):
            for task in tasks:
                for rows in ((False, True) if task == "t3" else (False,)):
                    for seed in SEEDS:
                        runs.append(Run(run_label(task, config, head_rows=rows, seed=seed), task, config, seed=seed, eval_split="test",
                                        head_rows=rows, server_lr=steps[task, config + ("+hr" if rows else "")]))
            for alpha in (0.1, 0.5):
                for seed in SEEDS[:3]:
                    runs.append(Run(run_label("t3", config, head_rows=True, seed=seed) + f"-sa{alpha:g}", "t3", config, seed=seed,
                                    eval_split="test", head_rows=True, satellite_alpha=alpha, server_lr=steps["t3", config + "+hr"]))
        for pi_b in SCARCE_TUNED:
            for task in ("t3", "t2"):
                for seed in SEEDS[:3]:
                    runs.append(Run(run_label(task, node, pi_b=pi_b, seed=seed) + "-retuned", task, node, seed=seed, eval_split="test",
                                    pi_b=pi_b, server_lr=steps[task, f"{node}+pib{pi_b:g}"]))
            for seed in SEEDS[:3]:
                runs.append(Run(run_label("t3", static, pi_b=pi_b, seed=seed), "t3", static, seed=seed, eval_split="test", pi_b=pi_b,
                                server_lr=steps["t3", static]))
    notes = ("测试集，24 个仿真小时；按节点混合和静态分界各用两种新一阶规则（按噪声收缩、HO-FL 的规则加步长搜索），步长是 hpc28 选的。",
             "主表：RESISC45（分类头平均与否，两个对照都跑）和 EuroSAT（按节点混合），种子 42 到 46；面内数据差异 α=0.1、0.5（RESISC45 分类头平均）"
             "和强星受邀 0.1、0.05（按节点混合在 RESISC45 和 EuroSAT 上用为稀缺重选的步长，静态分界在 RESISC45 上用常规步长），种子 42 到 44。",
             "和 hpc25、hpc27 里同一规则下的我们的方法逐个种子配对。")
    return Session("hpc29", "两种新一阶规则下的按节点混合和静态分界：测试集", tuple(runs), (), (), notes)


# --- hpc30: the served model, every replica averaged over one orbital period (2026-12-05) ----------------------------------


def hpc30(steps):
    """Whether the model a satellite serves should be the replica averaged over one orbital period (variant
    ``orbit_avg``): with uneven data within the planes the curves of the federated methods swing by 9 (EuroSAT) to
    22 points (HumAID) over the last six evaluations, the ideal's by 1 to 13, and a single last evaluation decides a
    comparison by when it falls. Every run evaluates both models, so the raw numbers also repeat earlier runs (same
    seeds, same steps). EuroSAT with within-plane spreads 0.1 and 0.5, HumAID with 0.1, RESISC45 with the head rule
    and 0.1, and the three usual settings; the ideal, the backbone, hybrid by node (vision), the revised method with
    the mean over the senders and with HO-FL's rule; seeds 42 to 44. ``steps``: hpc2's, hpc4's and hpc26's."""
    def step(task, config, head_rows):
        key = AVERAGED_OF[config] + ("+hr" if head_rows else "")
        return steps[task, key]

    needed = [(task, AVERAGED_OF[config] + ("+hr" if task == "t3" else "")) for config in AVERAGED_OF for task in ("t1", "t2", "t3")
              if not (config == "per_node_avg" and task == "t1")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc2's, hpc4's and hpc26's roots")
    runs = []
    for task, alphas in (("t2", (None, 0.1, 0.5)), ("t1", (None, 0.1)), ("t3", (None, 0.1))):
        rows = task == "t3"
        for alpha in alphas:
            for config in AVERAGED_OF:
                if config == "per_node_avg" and task == "t1":
                    continue
                for seed in SEEDS[:3]:
                    label = run_label(task, config, head_rows=rows, seed=seed) + (f"-sa{alpha:g}" if alpha is not None else "")
                    runs.append(Run(label, task, config, seed=seed, eval_split="test", head_rows=rows, satellite_alpha=alpha,
                                    server_lr=step(task, config, rows)))
    notes = ("测试集，24 个仿真小时，种子 42 到 44；每次运行同时评估复本本身和它在一个轨道周期（约 95 分钟）上的平均（时间常数为一个周期的指数平均），"
             "训练和不加平均时完全一样，所以复本本身的数字也是对以前同样运行的复现。",
             "EuroSAT 面内数据差异 α=0.1、0.5，HumAID α=0.1，RESISC45（分类头平均）α=0.1，以及三个常规设置；理想中心化、只让强星训练、按节点混合（视觉任务）、"
             "修订后的方法（按发来者平均、HO-FL 的规则两种）。步长各用原来选出的（hpc2、hpc4、hpc26）。")
    return Session("hpc30", "卫星提供的模型：一个轨道周期的平均", tuple(runs), (), (), notes)


# --- hpc31: the regime map and the ablations with HO-FL's rule, to five seeds (2026-12-05) ---------------------------------


def hpc31(steps):
    """The revised method with HO-FL's rule and its two in-orbit baselines under the same rule (hybrid by node, the
    static version), completed to five seeds where hpc27 and hpc29 ran three: within-plane spreads 0.1 and 0.5 on
    RESISC45 with the head rule and backbone satellites invited with probability 0.1 and 0.05 (seeds 45, 46), and the
    spread 100 (nearly even planes; seeds 42 to 46). The ablations under the same rule: without the forward-only
    satellites (the usual data and spreads 0.1 and 0.5, head rule, five seeds) and the ladder of the GPU satellites'
    memory at spread 0.1 (one step more, one and two less; three seeds), all at the method's step. The ideal and the
    backbone do not depend on the rule; their runs are in hpc5, hpc8, hpc9, hpc11, hpc14 and hpc23. ``steps``: hpc26's
    and hpc28's."""
    needed = [("t3", key) for key in ("revised_all", "revised_all+hr", "per_node_all+hr", "static_all", "static_all+hr")]
    needed += [("t3", f"per_node_all+pib{pi_b:g}") for pi_b in SCARCE_TUNED]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc26's and hpc28's roots")
    runs = []
    for alpha in (0.1, 0.5, 100.0):
        for config in ("revised_all", "per_node_all", "static_all"):
            for seed in (SEEDS if alpha == 100.0 else SEEDS[3:]):
                runs.append(Run(run_label("t3", config, head_rows=True, seed=seed) + f"-sa{alpha:g}", "t3", config, seed=seed, eval_split="test",
                                head_rows=True, satellite_alpha=alpha, server_lr=steps["t3", config + "+hr"]))
    for pi_b in SCARCE_TUNED:
        for seed in SEEDS[3:]:
            runs.append(Run(run_label("t3", "revised_all", pi_b=pi_b, seed=seed), "t3", "revised_all", seed=seed, eval_split="test", pi_b=pi_b,
                            server_lr=steps["t3", "revised_all"]))
            runs.append(Run(run_label("t3", "per_node_all", pi_b=pi_b, seed=seed) + "-retuned", "t3", "per_node_all", seed=seed,
                            eval_split="test", pi_b=pi_b, server_lr=steps["t3", f"per_node_all+pib{pi_b:g}"]))
            runs.append(Run(run_label("t3", "static_all", pi_b=pi_b, seed=seed), "t3", "static_all", seed=seed, eval_split="test", pi_b=pi_b,
                            server_lr=steps["t3", "static_all"]))
    for alpha in (None, 0.1, 0.5):
        for seed in SEEDS:
            runs.append(Run(run_label("t3", "all_noz", head_rows=True, seed=seed) + (f"-sa{alpha:g}" if alpha else ""), "t3", "all_noz",
                            seed=seed, eval_split="test", head_rows=True, satellite_alpha=alpha, server_lr=steps["t3", "revised_all+hr"]))
    for config in ("all_hmore", "all_hless", "all_hless2"):
        for seed in SEEDS[:3]:
            runs.append(Run(run_label("t3", config, head_rows=True, seed=seed) + "-sa0.1", "t3", config, seed=seed, eval_split="test",
                            head_rows=True, satellite_alpha=0.1, server_lr=steps["t3", "revised_all+hr"]))
    notes = ("RESISC45，测试集，24 个仿真小时；一阶部分都照 HO-FL 的规则除以全部参与者，步长是 hpc26、hpc28 选的（按节点混合在强星稀缺时用为稀缺重选的步长）。",
             "面内数据差异 α=0.1、0.5 和强星受邀 0.1、0.05 补种子 45、46（种子 42 到 44 在 hpc27、hpc29）；α=100（面内几乎一样）五个种子都在这里。",
             "消融（都用我们的方法的步长）：去掉推理芯片卫星，常规数据和 α=0.1、0.5，五个种子；GPU 卫星显存多一档、少一档、少两档，α=0.1，三个种子。")
    return Session("hpc31", "HO-FL 的一阶规则：适用范围图补到五个种子，消融", tuple(runs), (), (), notes)


# --- hpc32: the evidence beyond the main table again, with HO-FL's rule (2026-12-05) -------------------------------------------
GRID_ALL = (("t1", "per_node_all"), ("t1", "static_all"), ("t2", "static_all"))   # baselines whose step under the rule is missing


def hpc32(steps):
    """The evidence beyond the main table again with HO-FL's rule for the first-order part (hpc27 and hpc29 moved the
    main table to it), at the steps hpc26 and hpc28 selected (``steps``): (a) River held only by forward-only
    satellites, EuroSAT with and without the head rule and RESISC45 with it (three seeds, as hpc3 and hpc5); (b) two
    simulated days on RESISC45 with the head rule, the method and hybrid by node (three seeds, as hpc9); (c) every
    fault at two strengths with and without the protection measures, RESISC45 with the head rule and EuroSAT (three
    seeds, as e3r and e3; the runs without a fault are hpc27's); (d) hybrid by node on EuroSAT with within-plane spreads
    0.1 and 0.5 (three seeds, as hpc6); (e) the server step of the baselines whose step under the rule is missing:
    hybrid by node and the static version on HumAID, the static version on EuroSAT (seed 42, validation, 12 hours)."""
    needed = [("t2", "revised_all"), ("t2", "revised_all+hr"), ("t3", "revised_all+hr"), ("t3", "per_node_all+hr"), ("t2", "per_node_all")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc26's and hpc28's roots")
    runs, tunings = [], []
    for task, rows in (("t2", False), ("t2", True), ("t3", True)):
        for seed in SEEDS[:3]:
            runs.append(Run(run_label(task, "revised_all", zonly=True, head_rows=rows, seed=seed), task, "revised_all", seed=seed, eval_split="test",
                            zonly=True, head_rows=rows, server_lr=steps[task, "revised_all" + ("+hr" if rows else "")]))
    for config in ("revised_all", "per_node_all"):
        for seed in SEEDS[:3]:
            runs.append(Run(run_label("t3", config, head_rows=True, seed=seed) + "-48h", "t3", config, seed=seed, hours=48.0, eval_split="test",
                            head_rows=True, server_lr=steps["t3", config + "+hr"]))
    for task, rows in (("t3", True), ("t2", False)):
        for seed in SEEDS[:3]:
            base = run_label(task, "revised_all", head_rows=rows, seed=seed)
            for fault in FAULTS:
                for protect in (True, False):
                    runs.append(Run(base + "-" + fault.replace(":", "") + ("" if protect else "-bare"), task, "revised_all", seed=seed, eval_split="test",
                                    head_rows=rows, faults=fault, protect=protect, server_lr=steps[task, "revised_all" + ("+hr" if rows else "")]))
    for alpha in (0.1, 0.5):
        for seed in SEEDS[:3]:
            runs.append(Run(run_label("t2", "per_node_all", seed=seed) + f"-sa{alpha:g}", "t2", "per_node_all", seed=seed, eval_split="test",
                            satellite_alpha=alpha, server_lr=steps["t2", "per_node_all"]))
    for task, config in GRID_ALL:
        labels = []
        for step in STEPS_WIDE:
            runs.append(Run(run_label(task, config, server_lr=step, prefix="tune-"), task, config, hours=TUNE_HOURS, server_lr=step))
            labels.append((step, runs[-1].label))
        tunings.append(Tuning(task, config, tuple(labels)))
    notes = ("一阶部分都照 HO-FL 的规则除以全部参与者，加步长搜索；步长是 hpc26（我们的方法）和 hpc28（按节点混合）选的。除选步长的运行外都是测试集、种子 42 到 44。",
             "River 只在推理芯片卫星上：EuroSAT（分类头平均与否）和 RESISC45（分类头平均），和 hpc3、hpc5 里同样种子的理想中心化、只让强星训练、按发来者平均配对。"
             "两个仿真日：RESISC45 分类头平均，我们的方法和按节点混合，和 hpc9 配对。",
             "故障：强星下线 1 个或 3 个轨道面（第 6 到 12 小时）、激光链路中断和泛洪丢包（每轮每条链路概率 0.1、0.3）、比特翻转（每份更新或报告概率 0.01、0.1），"
             "各有保护措施和没有保护措施；没有故障的运行在 hpc27。EuroSAT 上按节点混合的面内数据差异 α=0.1、0.5，和 hpc27 配对。",
             "选步长：按节点混合和静态分界在 HumAID 上、静态分界在 EuroSAT 上，种子 42、验证集、12 个仿真小时、步长 1 到 100；测试集运行在下一个会话。")
    return Session("hpc32", "HO-FL 的一阶规则：主表以外的证据（只在弱卫星上的类别、两天、故障）", tuple(runs), tuple(tunings), (), notes)


# --- hpc33: does the measured noise scale predict when more participants help? (2026-12-05) -------------------------------


def hpc33(steps):
    """A test of what the measured noise scale predicts (hpc25: on RESISC45, EuroSAT and with three ground stations it
    grows from about 5 to 10 satellites in the first hours to 30 to 50 in the last; on HumAID it stays at 6 to 7). By
    McCandlish et al., a round's progress grows as n / (n + B) with its n participants, so with the usual 18 or so
    participants doubling them should add little early and much late on RESISC45 and EuroSAT, halving them the
    reverse, and on HumAID both should matter little all day. Written down before the runs: the paired gap of twice
    the invitations over the usual ones, in the last four simulated hours, exceeds the gap in the first four on RESISC45
    and EuroSAT. The method with HO-FL's rule (invitations of every class times 0.5 and 2, at most 1), five seeds, test
    split, one simulated day, at hpc26's steps (``steps``); the usual invitations are hpc27's runs. And the
    backbone-only method with every strong satellite invited every round (12 of them, against the method's 18 or so
    participants), which bounds how much of the method's gain is only the number of participants."""
    needed = [("t3", "revised_all+hr"), ("t2", "revised_all"), ("t1", "revised_all")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc26's root")
    runs = []
    for task, rows in (("t3", True), ("t2", False), ("t1", False)):
        for scale in (0.5, 2.0):
            for seed in SEEDS:
                runs.append(Run(run_label(task, "revised_all", head_rows=rows, seed=seed) + f"-pix{scale:g}", task, "revised_all", seed=seed,
                                eval_split="test", head_rows=rows, pi_scale=scale, server_lr=steps[task, "revised_all" + ("+hr" if rows else "")]))
    backbone = {"t3": "backbone+hr", "t2": "backbone", "t1": "backbone"}
    for task, rows in (("t3", True), ("t2", False), ("t1", False)):
        for seed in SEEDS:
            runs.append(Run(run_label(task, "backbone", head_rows=rows, seed=seed) + "-pix2", task, "backbone", seed=seed, eval_split="test",
                            head_rows=rows, pi_scale=2.0, server_lr=steps[task, backbone[task]]))
    notes = ("测试集，24 个仿真小时，种子 42 到 46；我们的方法（HO-FL 的规则加步长搜索），三类卫星的受邀概率都乘以 0.5 或 2（最多 1），步长是 hpc26 选的；"
             "受邀概率不变的运行在 hpc27，逐个种子配对。",
             "事先写下的预测：测得的噪声规模在 RESISC45、EuroSAT 上从开始的 5 到 10 颗卫星涨到最后的 30 到 50 颗，所以参与者加倍在最后四小时的好处应大于最初四小时；"
             "HumAID 的噪声规模一直是 6 到 7 颗，加倍、减半的影响都应该小。",
             "只让强星训练，每颗强星每轮都受邀（12 颗，我们的方法每轮约 18 颗参与）：我们的方法的优势有多少只是参与者多。步长用 hpc2、hpc4 为它选的。")
    return Session("hpc33", "测得的噪声规模能否预测参与者多少何时有用", tuple(runs), (), (), notes)


# --- hpc34: the main table complete under HO-FL's rule; the spreads on EuroSAT and HumAID to five seeds (2026-12-05) ------


def hpc34(steps):
    """(a) The baselines whose step under HO-FL's rule hpc32 selected: hybrid by node and the static version on HumAID,
    the static version on EuroSAT (five seeds), which completes the main table under the rule. (b) The within-plane
    spreads on EuroSAT (0.1, 0.5) and HumAID (0.1), where three seeds left most contrasts undecided: our method, the
    backbone and the ideal on seeds 45 and 46; hybrid by node (EuroSAT, seeds 45 and 46 after hpc32's 42 to 44) and the
    static version (all five seeds) under the rule. Test split, one simulated day; every run also evaluates the served
    average (variant orbit_avg, training unchanged), so each gives both numbers and pairs with the runs without it.
    ``steps``: hpc2's (backbone, ideal), hpc26's (the method), hpc28's (hybrid by node on EuroSAT) and hpc32's."""
    def step(task, config):
        return steps[task, SERVED_OF[config]]

    needed = [(task, SERVED_OF[config]) for task, config in (("t1", "per_node_all_avg"), ("t1", "static_all_avg"), ("t2", "static_all_avg"),
                                                              ("t2", "per_node_all_avg"))]
    needed += [(task, SERVED_OF[config]) for task in ("t1", "t2") for config in ("all_avg", "backbone_avg", "ideal_avg")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc2's, hpc26's, hpc28's and hpc32's roots")
    runs = []

    def add(task, config, seed, alpha=None):
        label = run_label(task, config, seed=seed) + (f"-sa{alpha:g}" if alpha is not None else "")
        runs.append(Run(label, task, config, seed=seed, eval_split="test", satellite_alpha=alpha, server_lr=step(task, config)))

    for task, config in (("t1", "per_node_all_avg"), ("t1", "static_all_avg"), ("t2", "static_all_avg")):
        for seed in SEEDS:
            add(task, config, seed)
    for task, alpha in (("t2", 0.1), ("t2", 0.5), ("t1", 0.1)):
        for config in ("all_avg", "backbone_avg", "ideal_avg") + (("per_node_all_avg",) if task == "t2" else ()):
            for seed in SEEDS[3:]:
                add(task, config, seed, alpha)
        for config in ("static_all_avg",) + (("per_node_all_avg",) if task == "t1" else ()):
            for seed in SEEDS:
                add(task, config, seed, alpha)
    notes = ("测试集，24 个仿真小时；每次运行同时评估复本本身和它在一个轨道周期上的平均（训练不变，所以复本的数字和不加平均的同样运行一样）。",
             "按节点混合、静态分界都用 HO-FL 的规则加步长搜索；HumAID 上两者和 EuroSAT 上静态分界的步长是 hpc32 选的，EuroSAT 上按节点混合是 hpc28 选的。",
             "(a) 主表：HumAID 上按节点混合、静态分界，EuroSAT 上静态分界，种子 42 到 46。(b) EuroSAT 面内差异 0.1、0.5 和 HumAID 面内差异 0.1："
             "我们的方法、只让强星训练、理想中心化补种子 45、46；按节点混合（EuroSAT 补 45、46，HumAID 五个种子）和静态分界（五个种子）。")
    return Session("hpc34", "HO-FL 的一阶规则：主表补全，EuroSAT 和 HumAID 的数据差异补到五个种子", tuple(runs), (), (), notes)


# --- hpc35: when a participation pays (invitations moved to the start or the end of the day), and the period of the
# served average (2026-12-05) -----------------------------------------------------------------------------------------


RAMPS = ((-0.5, "front0.5"), (0.5, "back0.5"))
SERVED_PERIODS = (0.5, 2.0)


def hpc35(steps):
    """hpc33 found that twice the participants help in the first hours of the day and not in the last, against the
    prediction from the measured noise scale: after 8 to 12 simulated hours the test loss stops falling, so the late
    phase is limited by the satellites' data, not by gradient noise. (a) The same number of invitations moved to the
    start of the day (pi_ramp -0.5: 1.5 times the usual at the start, 0.5 times at the end) or to its end (+0.5, the
    schedule the noise scale suggested): our method with HO-FL's rule and the search, the served average recorded,
    RESISC45 with the head rule, EuroSAT and HumAID, five seeds; the usual invitations are hpc30's runs (seeds 42 to 44)
    and seeds 45 and 46 here. Written down before the runs: moved to the start, the accuracy over the day rises and the
    final one stays within half a point; moved to the end, the reverse. (b) The served average over half and two
    orbital periods against hpc30's one: the same three settings and EuroSAT with within-plane spread 0.1 (the largest
    swing), seeds 42 to 44. Training is that of the usual runs, so the replica's numbers repeat them. ``steps``:
    hpc26's."""
    needed = [("t3", "revised_all+hr"), ("t2", "revised_all"), ("t1", "revised_all")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc26's root")
    runs = []

    def add(task, seed, suffix="", alpha=None, **fields):
        rows = task == "t3"
        label = run_label(task, "all_avg", head_rows=rows, seed=seed) + (f"-sa{alpha:g}" if alpha is not None else "") + suffix
        runs.append(Run(label, task, "all_avg", seed=seed, eval_split="test", head_rows=rows, satellite_alpha=alpha,
                        server_lr=steps[task, "revised_all" + ("+hr" if rows else "")], **fields))

    for task in ("t3", "t2", "t1"):
        for ramp, name in RAMPS:
            for seed in SEEDS:
                add(task, seed, f"-{name}", pi_ramp=ramp)
        for seed in SEEDS[3:]:
            add(task, seed)
    for task, alpha in (("t3", None), ("t2", None), ("t1", None), ("t2", 0.1)):
        for periods in SERVED_PERIODS:
            for seed in SEEDS[:3]:
                add(task, seed, f"-sp{periods:g}", alpha, served_periods=periods)
    notes = ("测试集，24 个仿真小时；我们的方法（HO-FL 的规则加步长搜索，步长是 hpc26 选的），每次运行同时评估复本和卫星提供的平均模型。",
             "(a) 受邀概率随时间线性变化、全天总数不变：开始 1.5 倍、结束 0.5 倍（前重），或反过来（后重）；RESISC45（分类头平均）、EuroSAT、HumAID，种子 42 到 46。"
             "受邀概率不变的运行：种子 42 到 44 在 hpc30，45、46 在这里。",
             "事先写下的预测（依据 hpc33：参与者加倍只在开头几小时有用，8 到 12 小时后测试损失不再下降）：前重让全天平均准确率上升、结束时的准确率变化不超过半个点；后重相反。",
             "(b) 卫星提供的平均模型的时间常数取半个和两个轨道周期（hpc30 是一个），同样三个设置加 EuroSAT 面内差异 0.1，种子 42 到 44。")
    return Session("hpc35", "参与在什么时候最值：受邀前移或后移（总数不变）；平均模型的时间常数", tuple(runs), (), (), notes)


# --- hpc36: RESISC45's comparison through the served model, at every within-plane spread (2026-12-05) ------------------


def hpc36(steps):
    """The comparison of RESISC45 with the head rule read through the model a satellite serves (the replica averaged
    over one orbital period), which hpc30 and hpc34 recorded for EuroSAT and HumAID: our method, hybrid by node and the
    static version under HO-FL's rule with the search, the backbone and the ideal, within-plane spreads 100, 5 (the
    usual), 0.5 and 0.1, five seeds. hpc30 ran the usual spread and 0.1 for our method, the backbone and the ideal on
    seeds 42 to 44. Training is unchanged, so the replica's numbers repeat hpc27, hpc29, hpc31 and the earlier runs of the
    backbone and the ideal. ``steps``: hpc4's (backbone, ideal), hpc26's (our method), hpc28's (hybrid by node, static)."""
    configs = ("all_avg", "per_node_all_avg", "static_all_avg", "backbone_avg", "ideal_avg")
    needed = [("t3", SERVED_OF[config] + "+hr") for config in configs]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc4's, hpc26's and hpc28's roots")
    runs = []
    for alpha in (100.0, None, 0.5, 0.1):
        for config in configs:
            for seed in SEEDS:
                if alpha in (None, 0.1) and config in ("all_avg", "backbone_avg", "ideal_avg") and seed in SEEDS[:3]:
                    continue   # in hpc30
                label = run_label("t3", config, head_rows=True, seed=seed) + (f"-sa{alpha:g}" if alpha is not None else "")
                runs.append(Run(label, "t3", config, seed=seed, eval_split="test", head_rows=True, satellite_alpha=alpha,
                                server_lr=steps["t3", SERVED_OF[config] + "+hr"]))
    notes = ("测试集，24 个仿真小时；RESISC45，分类头按类别平均；每次运行同时评估复本和卫星提供的平均模型（一个轨道周期），训练不变。",
             "我们的方法、按节点混合、静态分界（都用 HO-FL 的规则加步长搜索）、只让强星训练、理想中心化；面内数据差异 α=100、5（常规）、0.5、0.1，种子 42 到 46"
             "（常规和 0.1 下我们的方法、只让强星训练、理想中心化的种子 42 到 44 在 hpc30）。步长：hpc4、hpc26、hpc28。")
    return Session("hpc36", "RESISC45 的主要比较，读卫星提供的平均模型", tuple(runs), (), (), notes)


# --- hpc37: two simulated days on every task, through the served model (2026-12-05) -----------------------------------


def hpc37(steps):
    """Whether our method's lead grows over a second day on every task. hpc32 found it on RESISC45 with the head rule
    (three seeds): the baselines that learn from the strong satellites' data alone fall back on the second day while
    the method still climbs. Our method, hybrid by node and the static version under HO-FL's rule with the search, the
    backbone and the ideal, every run also evaluating the served average; RESISC45 with the head rule, EuroSAT and
    HumAID; two simulated days, test split, five seeds. ``steps``: hpc2's and hpc4's (backbone, ideal), hpc26's (our
    method), hpc28's and hpc32's (hybrid by node, static)."""
    configs = ("all_avg", "per_node_all_avg", "static_all_avg", "backbone_avg", "ideal_avg")

    def key(task, config):
        return task, SERVED_OF[config] + ("+hr" if task == "t3" else "")

    missing = [key(task, config) for task in ("t3", "t2", "t1") for config in configs if key(task, config) not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc2's, hpc4's, hpc26's, hpc28's and hpc32's roots")
    runs = []
    for task in ("t3", "t2", "t1"):
        rows = task == "t3"
        for config in configs:
            for seed in SEEDS:
                runs.append(Run(run_label(task, config, head_rows=rows, seed=seed) + "-48h", task, config, seed=seed, hours=48.0, eval_split="test",
                                head_rows=rows, server_lr=steps[key(task, config)]))
    notes = ("测试集，两个仿真日（48 小时），种子 42 到 46；每次运行同时评估复本和卫星提供的平均模型（一个轨道周期）。",
             "我们的方法、按节点混合、静态分界（都用 HO-FL 的规则加步长搜索）、只让强星训练、理想中心化；RESISC45（分类头平均）、EuroSAT、HumAID。"
             "步长：hpc2、hpc4（只让强星训练、理想中心化）、hpc26（我们的方法）、hpc28 和 hpc32（按节点混合、静态分界），和一天的运行相同。",
             "事先写下的预测（依据 hpc32 的 RESISC45 两天运行）：第二天我们的方法还在涨，只用强星数据做一阶更新的对照持平或下降，所以 48 小时的领先大于 24 小时的。")
    return Session("hpc37", "两个仿真日：领先是否随时间变大（三个任务，五个种子）", tuple(runs), (), (), notes)


# --- hpc38: the server step selected by the day average instead of the last three evaluations (2026-12-05) -----------


def hpc38(steps, day_steps):
    """The step protocol read another way. The brief selects the server step by the last three evaluations of a
    validation run (section 10.2). A satellite serves its model all day, and on HumAID that rule picks 100 for our
    method, hybrid by node and the backbone, which then predict one class for the first hours (hpc27) before they
    recover. Selected instead by the mean over the whole validation curve, from the same grids and by the same rule
    for every configuration (``day_steps``; ``steps`` are the brief's), the steps of the main comparison change only on
    HumAID (those three, 100 to 30), for the static version on RESISC45 without the head rule (100 to 30) and for our
    method on EuroSAT with the head rule (30 to 10, not a row of the main comparison, not run). Test runs, one simulated
    day, five seeds, every run also evaluating the served average: on HumAID (usual and within-plane spread 0.1) the
    configurations whose step changes, at the new step; on RESISC45 without the head rule every configuration at the
    brief's step (the served reading of that row is missing) and the static version at its new step too."""
    configs = ("all_avg", "per_node_all_avg", "static_all_avg", "backbone_avg", "ideal_avg")

    def key(task, config):
        return task, SERVED_OF[config]

    missing = [key(task, config) for task in ("t1", "t3") for config in configs for table in (steps, day_steps) if key(task, config) not in table]
    if missing:
        raise KeyError(f"no selected server step for {sorted(set(missing))}: give the roots of hpc2, hpc4, hpc26, hpc28 and hpc32")
    runs = []
    for alpha in (None, 0.1):
        for config in configs:
            k = key("t1", config)
            if day_steps[k] == steps[k]:
                continue   # the same step under both rules: those runs exist (hpc27, hpc30, hpc34, hpc35)
            for seed in SEEDS:
                label = run_label("t1", config, server_lr=day_steps[k], seed=seed) + (f"-sa{alpha:g}" if alpha is not None else "")
                runs.append(Run(label, "t1", config, seed=seed, eval_split="test", satellite_alpha=alpha, server_lr=day_steps[k]))
    for config in configs:
        k = key("t3", config)
        for step in sorted({steps[k], day_steps[k]}):
            for seed in SEEDS:
                label = run_label("t3", config, server_lr=None if step == steps[k] else step, seed=seed)
                runs.append(Run(label, "t3", config, seed=seed, eval_split="test", server_lr=step))
    main = {SERVED_OF[config] + rows for config in configs for rows in ("", "+hr")}
    changed = "，".join(f"{TASK_NAMES[task]} {config} {steps[task, config]:g} → {day_steps[task, config]:g}" for task, config in sorted(day_steps)
                       if config in main and (task, config) in steps and steps[task, config] != day_steps[task, config])
    notes = ("测试集，24 个仿真小时，种子 42 到 46；每次运行同时评估复本和卫星提供的平均模型。",
             "选步长的另一种读法：同样的验证集网格、对所有配置同样的规则，但按整条验证曲线的平均（而不是最后三次评估）选。变了的步长：" + changed + "。",
             "HumAID（常规和面内差异 0.1）上步长变了的配置在新步长下重跑；RESISC45 不加分类头平均时，所有配置在实现说明的步长下补上平均模型的读数，静态分界另在新步长下跑一次。")
    return Session("hpc38", "按全天平均选步长：HumAID 和 RESISC45（不加分类头平均）", tuple(runs), (), (), notes)


# --- hpc39: the cells of the main comparison still missing a served reading (2026-12-05) --------------------------------


def hpc39(steps):
    """The runs that complete the main comparison read through the served average (hpc30, hpc34, hpc35, hpc36 and hpc38
    hold the rest): hybrid by node on EuroSAT (usual data, five seeds; spreads 0.1 and 0.5, seeds 42 to 44), the backbone
    and the ideal on EuroSAT and HumAID with the usual data (seeds 45 and 46). Test split, one simulated day, at the
    brief's steps (``steps``: hpc2's, hpc28's)."""
    needed = [("t2", "per_node_all"), ("t2", "backbone"), ("t2", "ideal"), ("t1", "backbone"), ("t1", "ideal")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc2's and hpc28's roots")
    runs = []

    def add(task, config, seed, alpha=None):
        label = run_label(task, config, seed=seed) + (f"-sa{alpha:g}" if alpha is not None else "")
        runs.append(Run(label, task, config, seed=seed, eval_split="test", satellite_alpha=alpha, server_lr=steps[task, SERVED_OF[config]]))

    for seed in SEEDS:
        add("t2", "per_node_all_avg", seed)
    for alpha in (0.1, 0.5):
        for seed in SEEDS[:3]:
            add("t2", "per_node_all_avg", seed, alpha)
    for task in ("t2", "t1"):
        for config in ("backbone_avg", "ideal_avg"):
            for seed in SEEDS[3:]:
                add(task, config, seed)
    notes = ("测试集，24 个仿真小时；每次运行同时评估复本和卫星提供的平均模型。补齐主表里平均模型读数还缺的格子：",
             "EuroSAT 上按节点混合（HO-FL 的规则加步长搜索，hpc28 选的步长；常规数据五个种子，面内差异 0.1、0.5 的种子 42 到 44），"
             "EuroSAT 和 HumAID 常规数据上只让强星训练、理想中心化的种子 45、46（hpc2 选的步长）。")
    return Session("hpc39", "主表的平均模型读数补齐", tuple(runs), (), (), notes)


# --- hpc40: the served average without the initial model in its first hours (2026-12-05) ------------------------------


def hpc40(steps):
    """hpc35 found the served average's end-of-day accuracy and smoothing the same over half, one and two orbital
    periods, and its day average lower the longer the period: the exponential average starts from the initial model,
    which keeps a weight of 0.53 after the first hour (one period) and lags the fastest learning. With served_warm
    the first rounds are averaged with equal weights (the initial model drops out at once) until that weight falls
    below the exponential one, after about one period. Our method with HO-FL's rule and the search, one period, the
    settings of hpc35 (b): RESISC45 with the head rule, EuroSAT, HumAID, EuroSAT with spread 0.1; seeds 42 to 44;
    paired with hpc30's runs (training unchanged). ``steps``: hpc26's."""
    needed = [("t3", "revised_all+hr"), ("t2", "revised_all"), ("t1", "revised_all")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc26's root")
    runs = []
    for task, alpha in (("t3", None), ("t2", None), ("t1", None), ("t2", 0.1)):
        rows = task == "t3"
        for seed in SEEDS[:3]:
            label = run_label(task, "all_avg", head_rows=rows, seed=seed) + (f"-sa{alpha:g}" if alpha is not None else "") + "-warm"
            runs.append(Run(label, task, "all_avg", seed=seed, eval_split="test", head_rows=rows, satellite_alpha=alpha, served_warm=True,
                            server_lr=steps[task, "revised_all" + ("+hr" if rows else "")]))
    notes = ("测试集，24 个仿真小时，种子 42 到 44；我们的方法（HO-FL 的规则加步长搜索，hpc26 的步长），卫星提供的平均模型时间常数一个轨道周期，"
             "但开头不带初始模型：头几轮按简单平均，直到它的权重小于指数平均的权重（约一个周期后）。训练不变，和 hpc30 的同样运行配对。",)
    return Session("hpc40", "卫星提供的平均模型去掉开头的滞后", tuple(runs), (), (), notes)


# --- hpc41: the ladder of the GPU satellites' memory through the served model, and HumAID at spread 0.5 (2026-12-05) -----
# The rungs of hpc31's ladder, also evaluated through the served average (training unchanged, so each run trains as its
# twin without it).
CONFIGS.update({
    "all_hmore_avg": ("m7", "line,hmore,orbit_avg", "修订后的方法（一阶部分除以全部参与者），GPU 卫星显存多一档（也评估一个轨道周期的平均模型）"),
    "all_hless_avg": ("m7", "line,hless,orbit_avg", "修订后的方法（一阶部分除以全部参与者），GPU 卫星显存少一档（也评估一个轨道周期的平均模型）"),
    "all_hless2_avg": ("m7", "line,hless2,orbit_avg", "修订后的方法（一阶部分除以全部参与者），GPU 卫星显存少两档（也评估一个轨道周期的平均模型）"),
})
LADDER_SERVED = ("all_hmore_avg", "all_hless_avg", "all_hless2_avg")


def hpc41(steps):
    """(a) The ladder of the GPU satellites' memory read through the served average: hpc31 measured it on RESISC45 with
    the head rule and spread 0.1 on three seeds, replica only (76.3, 80.6, 85.9 and 87.0 from two rungs less to one
    more, 67.2 for hybrid by node, whose GPU satellites backpropagate through nothing). One rung more, one and two less,
    spread 0.1 and the usual data, five seeds, at the method's step; the default rung, hybrid by node, the backbone and
    the ideal through the served average are in hpc36. (b) HumAID at spread 0.5, the five methods through the served
    average, five seeds: at 0.1 every method failed on some partitions (hpc34), so the claim that the lead grows with
    the spread rests on the vision tasks; 0.5 is the point between. Prediction, written before the runs: our method's
    lead over hybrid by node and over the static version is larger than with the usual data (+1.6 and +2.3, served).
    ``steps``: hpc2's (backbone, ideal), hpc26's (the method), hpc32's (hybrid by node and static on HumAID)."""
    needed = [("t3", "revised_all+hr")] + [("t1", config) for config in ("revised_all", "per_node_all", "static_all", "backbone", "ideal")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc2's, hpc26's, hpc28's and hpc32's roots")
    runs = []
    for alpha in (0.1, None):
        for config in LADDER_SERVED:
            for seed in SEEDS:
                label = run_label("t3", config, head_rows=True, seed=seed) + (f"-sa{alpha:g}" if alpha is not None else "")
                runs.append(Run(label, "t3", config, seed=seed, eval_split="test", head_rows=True, satellite_alpha=alpha,
                                server_lr=steps["t3", "revised_all+hr"]))
    for config in ("all_avg", "per_node_all_avg", "static_all_avg", "backbone_avg", "ideal_avg"):
        for seed in SEEDS:
            runs.append(Run(run_label("t1", config, seed=seed) + "-sa0.5", "t1", config, seed=seed, eval_split="test", satellite_alpha=0.5,
                            server_lr=steps["t1", SERVED_OF[config]]))
    notes = ("测试集，24 个仿真小时，种子 42 到 46；每次运行同时评估复本和卫星提供的平均模型（训练不变）。",
             "(a) GPU 卫星的显存阶梯（能反传的层数，空闲 / 成像，共 12 层）：多一档 12/9、少一档 6/3、少两档 3/0（默认 9/6 在 hpc36）；"
             "RESISC45，分类头按类别平均，面内数据差异 0.1 和常规数据，我们的方法的步长（hpc26）。",
             "(b) HumAID 面内数据差异 0.5，五个方法（步长和主表一样：hpc2、hpc26、hpc32）。事先写下的预测：我们的方法对按节点混合、"
             "静态分界的领先比常规数据下（平均模型 +1.6、+2.3）大。")
    return Session("hpc41", "显存阶梯（平均模型，五个种子）；HumAID 面内数据差异 0.5", tuple(runs), (), (), notes)


# --- hpc42: the ground server and the method without its forward-only satellites through the served model; the
# method's step grid without the search (2026-12-05) -----------------------------------------------------------------
CONFIGS.update({
    "ground_line_avg": ("m1", "line,orbit_avg", "地面服务器版 HO-FL，加步长搜索（也评估一个轨道周期的平均模型）"),
    "all_noz_avg": ("m7", "line,no_z,orbit_avg", "修订后的方法（一阶部分除以全部参与者），去掉推理芯片卫星（也评估一个轨道周期的平均模型）"),
    "all_nosearch": ("m7", "line,zo_zeroed", "修订后的方法（一阶部分除以全部参与者），推理芯片卫星照样测，但不用测出的步长"),
})


def hpc42(steps):
    """Three readings the main comparison through the served model still lacks. (a) In orbit against a ground server:
    HO-FL with a ground station as its server, with the same rule and search (one and three stations; hpc27 measured
    our method 11.6 and 3.0 points ahead on the replica), RESISC45 with the head rule, five seeds. (b) Without the
    forward-only satellites (hpc31 on the replica: -0.4 with the usual data, +2.2 and +1.6 at spreads 0.5 and 0.1),
    RESISC45 with the head rule, five seeds. Both at the steps hpc26 selected. (c) What the forward-only satellites'
    search is worth under HO-FL's rule: our method with the probes taken and the extension left out (zo_zeroed), on
    hpc26's grid (steps 1 to 100, 12 simulated hours, validation, seeds 42 to 44, RESISC45, EuroSAT, HumAID), paired
    run for run with hpc26's grid of the method with the search. Under the mean over the senders (hpc1) the search
    made the step nearly irrelevant (EuroSAT at step 1: 93.3 with, 65.8 without) and added nothing at the best step.
    ``steps``: hpc26's."""
    needed = [("t3", "revised_all+hr"), ("t3", "ground_line+hr"), ("t3", "ground_line+hr+3gs")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc26's root")
    runs, tunings = [], []
    for gs3 in (False, True):
        key = "ground_line+hr" + ("+3gs" if gs3 else "")
        for seed in SEEDS:
            runs.append(Run(run_label("t3", "ground_line_avg", head_rows=True, seed=seed, gs3=gs3), "t3", "ground_line_avg", seed=seed,
                            eval_split="test", head_rows=True, gs3=gs3, server_lr=steps["t3", key]))
    for alpha in (None, 0.5, 0.1):
        for seed in SEEDS:
            runs.append(Run(run_label("t3", "all_noz_avg", head_rows=True, seed=seed) + (f"-sa{alpha:g}" if alpha is not None else ""), "t3",
                            "all_noz_avg", seed=seed, eval_split="test", head_rows=True, satellite_alpha=alpha,
                            server_lr=steps["t3", "revised_all+hr"]))
    for task in ("t3", "t2", "t1"):
        for seed in (42,) + ROBUST_SEEDS:
            labels = []
            for step in STEPS_WIDE:
                runs.append(Run(run_label(task, "all_nosearch", server_lr=step, seed=None if seed == 42 else seed, prefix="tune-"), task,
                                "all_nosearch", seed=seed, hours=TUNE_HOURS, server_lr=step))
                labels.append((step, runs[-1].label))
            if seed == 42:
                tunings.append(Tuning(task, "all_nosearch", tuple(labels)))
    notes = ("(a) 地面服务器版 HO-FL（和我们的方法同样的一阶规则和步长搜索，1 个和 3 个地面站，hpc26 选的步长）和 (b) 去掉推理芯片卫星"
             "（常规数据、面内数据差异 0.5 和 0.1）：RESISC45，分类头按类别平均，测试集，24 个仿真小时，种子 42 到 46，同时评估平均模型。",
             "(c) 步长搜索值多少：推理芯片卫星照样测三个损失，但测出的延长量不用；hpc26 同样的网格（步长 1 到 100，12 个仿真小时，验证集，"
             "种子 42 到 44，RESISC45、EuroSAT、HumAID），和带搜索的同一组运行逐个配对。")
    return Session("hpc42", "地面服务器和去掉推理芯片卫星（平均模型）；步长搜索值多少", tuple(runs), tuple(tunings), (), notes)


# --- hpc43: the ablations of the method on every task through the served model (2026-12-05) ---------------------------
CONFIGS.update({
    "all_nosearch_avg": ("m7", "line,zo_zeroed,orbit_avg", "修订后的方法（一阶部分除以全部参与者），推理芯片卫星照样测，但不用测出的步长（也评估一个轨道周期的平均模型）"),
})


def hpc43(steps):
    """The two ablations of the method that only RESISC45 had, on every task and through the served model, so that each
    part of the method has a row on all three tasks (the orbit-aware cut: the static version; the GPU satellites'
    blocks: hybrid by node; the head rule: RESISC45 without it, all in the main comparison): without the forward-only
    satellites on EuroSAT and HumAID (RESISC45 in hpc42), at the method's step; without the step search (probes taken,
    extension left out) on RESISC45 with and without the head rule, EuroSAT and HumAID, at the step hpc42 selected for
    it by the same protocol (RESISC45's grid was run without the head rule; its step is used for both). Five seeds,
    test split, one simulated day. ``steps``: hpc26's and hpc42's."""
    needed = [("t2", "revised_all"), ("t1", "revised_all"), ("t3", "all_nosearch"), ("t2", "all_nosearch"), ("t1", "all_nosearch")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc26's and hpc42's roots")
    runs = []
    for task in ("t2", "t1"):
        for seed in SEEDS:
            runs.append(Run(run_label(task, "all_noz_avg", seed=seed), task, "all_noz_avg", seed=seed, eval_split="test",
                            server_lr=steps[task, "revised_all"]))
    for task, rows in (("t3", True), ("t3", False), ("t2", False), ("t1", False)):
        for seed in SEEDS:
            runs.append(Run(run_label(task, "all_nosearch_avg", head_rows=rows, seed=seed), task, "all_nosearch_avg", seed=seed,
                            eval_split="test", head_rows=rows, server_lr=steps[task, "all_nosearch"]))
    notes = ("测试集，24 个仿真小时，种子 42 到 46，同时评估平均模型。让方法的每一部分在三个任务上都有一行消融：",
             "去掉推理芯片卫星（EuroSAT、HumAID；RESISC45 在 hpc42），用我们的方法的步长（hpc26）；"
             "不用步长搜索（推理芯片卫星照样测，延长量不用；RESISC45 加不加分类头平均、EuroSAT、HumAID），用 hpc42 为它按同一规则选的步长"
             "（RESISC45 的网格没有加分类头平均，两种都用这个步长）。")
    return Session("hpc43", "方法各部分的消融：三个任务、平均模型", tuple(runs), (), (), notes)


# --- hpc44: the main comparison on five seeds never used before (2026-12-05) -------------------------------------------
FRESH_SEEDS = (47, 48, 49, 50, 51)


def hpc44(steps):
    """The main comparison again on seeds 47 to 51, which no decision of the night looked at: the rule, the steps, the
    served model and the head rule were chosen while reading seeds 42 to 46. The five methods through the served
    average, the usual data of the three tasks (RESISC45 with the head rule), at the steps of the main comparison.
    Prediction, written before the runs: our method ahead of hybrid by node, the static version and the backbone on
    every task, by margins like those of seeds 42 to 46 (RESISC45 +4.0, +0.8, +10.8; EuroSAT +1.9, +0.4, +1.0; HumAID
    +1.6, +2.2, +2.8, served). New seeds draw new partitions, whose hashes expected.json does not hold.
    ``steps``: the five roots' (``report.steps_of_five``)."""
    configs = ("all_avg", "per_node_all_avg", "static_all_avg", "backbone_avg", "ideal_avg")
    keys = {(task, config): (task, SERVED_OF[config] + ("+hr" if task == "t3" else "")) for task in ("t3", "t2", "t1") for config in configs}
    missing = sorted({key for key in keys.values() if key not in steps})
    if missing:
        raise KeyError(f"no selected server step for {missing}: give the roots of hpc2, hpc4, hpc26, hpc28 and hpc32")
    runs = []
    for task in ("t3", "t2", "t1"):
        for config in configs:
            for seed in FRESH_SEEDS:
                runs.append(Run(run_label(task, config, head_rows=task == "t3", seed=seed), task, config, seed=seed, eval_split="test",
                                head_rows=task == "t3", server_lr=steps[keys[task, config]]))
    notes = ("测试集，24 个仿真小时；种子 47 到 51（今晚所有的决定都是看种子 42 到 46 做的，这五个种子没有用过）。",
             "五个方法，读平均模型（同时记录复本），三个任务的常规数据（RESISC45 加分类头平均），步长和主表一样。",
             "事先写下的预测：我们的方法在每个任务上领先按节点混合、静态分界、只让强星训练，幅度和种子 42 到 46 相近"
             "（平均模型：RESISC45 +4.0、+0.8、+10.8；EuroSAT +1.9、+0.4、+1.0；HumAID +1.6、+2.2、+2.8）。")
    return Session("hpc44", "主表换五个没用过的种子（47 到 51）", tuple(runs), (), (), notes)



# --- hpc45: the ladder of the GPU satellites' memory on EuroSAT and HumAID (2026-12-05) ------------------------------
def hpc45(steps):
    """The ladder of the GPU satellites' memory on the other two tasks, in the settings whose spread leaves room above
    hybrid by node: EuroSAT at spread 0.1 and HumAID at spread 0.5 (hpc41 measured it on RESISC45 only). One rung
    more, one and two less, five seeds, through the served average, at the method's step (hpc26); the default rung,
    hybrid by node (no rung), the static version, the backbone and the ideal of the same settings are in hpc30,
    hpc34, hpc39 and hpc41. HumAID's ladder is (8, 16, 24, 28) of 28 blocks: a GPU satellite backpropagates 28/20
    blocks idle/imaging one rung more, 20/12 by default, 12/4 and 4/0 one and two rungs less. Prediction, written
    before the runs: on both tasks every rung is ahead of the rung below it (served), and the static version is
    close to one rung less, as on RESISC45. ``steps``: hpc26's."""
    needed = [("t2", "revised_all"), ("t1", "revised_all")]
    missing = [key for key in needed if key not in steps]
    if missing:
        raise KeyError(f"no selected server step for {missing}: give hpc26's root")
    runs = []
    for task, alpha in (("t2", 0.1), ("t1", 0.5)):
        for config in LADDER_SERVED:
            for seed in SEEDS:
                runs.append(Run(run_label(task, config, seed=seed) + f"-sa{alpha:g}", task, config, seed=seed, eval_split="test",
                                satellite_alpha=alpha, server_lr=steps[task, "revised_all"]))
    notes = ("测试集，24 个仿真小时，种子 42 到 46；每次运行同时评估复本和卫星提供的平均模型（训练不变）。",
             "GPU 卫星的显存阶梯在另外两个任务上：EuroSAT 面内数据差异 0.1、HumAID 面内数据差异 0.5（这两个设置里按节点混合和理想中心化之间有余地）；"
             "多一档、少一档、少两档，我们的方法的步长（hpc26）。默认一档、按节点混合、静态分界、只让强星训练、理想中心化在 hpc30、hpc34、hpc39、hpc41。",
             "HumAID 的模型有 28 层，阶梯是 8、16、24、28：GPU 卫星能反传的层数（空闲 / 成像）多一档 28/20、默认 20/12、少一档 12/4、少两档 4/0。",
             "事先写下的预测：两个任务上每多一档都比低一档好（平均模型），静态分界和少一档差不多，和 RESISC45（hpc41）一样。")
    return Session("hpc45", "显存阶梯换到 EuroSAT（差异 0.1）和 HumAID（差异 0.5）", tuple(runs), (), (), notes)


# --- hpc46: HumAID with the steps picked by the mean over the day, on the five unused seeds (2026-12-05) -------------
def hpc46(steps, day_steps):
    """hpc38 picked HumAID's steps by the mean over the whole validation curve (100 to 30 for our method, hybrid by
    node and the backbone) after the runs of seeds 42 to 46 showed the slow first hours at 100; under that rule our
    method led every in-orbit baseline at spread 0.1 by 7.9 to 13.9 points (served). A rule proposed after seeing
    results is checked on seeds that took no part in it: 47 to 51, the seeds of hpc44. Usual data: the three
    configurations whose step changes (the static version and the ideal of these seeds are in hpc44); spread 0.1:
    the five methods. Prediction, written before the runs: usual data, our method ahead of hybrid by node and the
    static version at the end of the day and over the day, level with the backbone; spread 0.1, our method ahead of
    hybrid by node, the static version and the backbone at the end of the day (served).
    ``steps``, ``day_steps``: as in hpc38."""
    configs = ("all_avg", "per_node_all_avg", "static_all_avg", "backbone_avg", "ideal_avg")
    keys = {config: ("t1", SERVED_OF[config]) for config in configs}
    missing = sorted({key for key in keys.values() for table in (steps, day_steps) if key not in table})
    if missing:
        raise KeyError(f"no selected server step for {missing}: give the roots of hpc2, hpc4, hpc26, hpc28 and hpc32")
    runs = []
    for alpha in (None, 0.1):
        for config in configs:
            k = keys[config]
            changed = day_steps[k] != steps[k]
            if alpha is None and not changed:
                continue   # the same step under both rules: hpc44 holds these runs
            for seed in FRESH_SEEDS:
                label = run_label("t1", config, server_lr=day_steps[k] if changed else None, seed=seed) + (f"-sa{alpha:g}" if alpha is not None else "")
                runs.append(Run(label, "t1", config, seed=seed, eval_split="test", satellite_alpha=alpha, server_lr=day_steps[k]))
    notes = ("测试集，24 个仿真小时；种子 47 到 51（和 hpc44 一样，没有参与任何决定）。",
             "HumAID 按全天平均选的步长（hpc38：我们的方法、按节点混合、只让强星训练从 100 变成 30）。这个选法是看了种子 42 到 46 以后提出来的，"
             "所以在没用过的种子上复核。常规数据：步长变了的三个配置（静态分界、理想中心化在 hpc44）；面内数据差异 0.1：五个方法。",
             "事先写下的预测：常规数据下，我们的方法对按节点混合、静态分界在结束时和全天平均都领先，和只让强星训练打平；"
             "差异 0.1 时，我们的方法在结束时领先按节点混合、静态分界、只让强星训练（平均模型）。")
    return Session("hpc46", "HumAID 按全天平均选步长，在没用过的种子上复核", tuple(runs), (), (), notes)


# --- hpc47 and hpc48: the baseline types not run yet, and the step grid continued upwards (2026-12-05) -----------------
# Already run with seeds 42 to 46 (replica): ground-server HO-FL with one station (all tasks) and three (EuroSAT, three
# seeds; RESISC45), zeroth-order flooding, hybrid by node as in the brief (HumAID, EuroSAT), neighbour averaging, the
# backbone. Missing: HO-FL with three stations on HumAID and two seeds on EuroSAT, hybrid by node as in the brief on
# RESISC45, and the continuation of the grid where a configuration's best step is the largest one tried (100).
UPWARD = (("t1", "revised_all"), ("t1", "per_node_all"), ("t1", "backbone"), ("t3", "per_node_all+hr"), ("t1", "zo_flood"),
          ("t2", "zo_flood"), ("t3", "zo_flood+hr"), ("t1", "per_node_brief"), ("t1", "neighbour"))
UPWARD_STEPS = {"zo_flood": (300.0, 1000.0)}   # zeroth-order updates are small along any useful direction: two steps up
NEXT_STEP = {100.0: 300.0, 300.0: 1000.0, 1000.0: 3000.0}   # one step up from the largest tried, as the selection rule asks
TEST_OF = {"revised_all": "all_avg", "per_node_all": "per_node_all_avg", "backbone": "backbone_avg"}   # how the main table runs them


def hpc47(steps):
    """(a) The grid continued upwards (validation, 12 simulated hours, seed 42) for every configuration of the
    comparison whose best step by the last three evaluations is the largest one tried, 100 (``UPWARD``): the selection
    rule counts the next larger step while the largest is best, and the grid stopped at 100. 300 for each (zeroth-order
    flooding also 1000). (b) The grid of hybrid by node as in the brief on RESISC45 with the head rule (1 to 100), the
    one original baseline without a RESISC45 step. (c) Ground-server HO-FL with three stations: HumAID, seeds 42 to 46,
    and EuroSAT, seeds 45 and 46 (42 to 44 in hpc5), at the steps of hpc4. ``steps``: as in hpc44 (``steps_of_five``)."""
    missing = sorted((set(UPWARD) | {("t1", "ground+3gs"), ("t2", "ground+3gs")}) - set(steps))
    if missing:
        raise KeyError(f"no selected server step for {missing}: give the roots of hpc2, hpc4, hpc26, hpc28 and hpc32")
    runs, tunings = [], []
    for task, key in UPWARD:
        if steps[task, key] != max(STEPS_WIDE):
            continue
        config, rows = key.replace("+hr", ""), key.endswith("+hr")
        labels = []
        for step in UPWARD_STEPS.get(config, (300.0,)):
            runs.append(Run(run_label(task, config, head_rows=rows, server_lr=step, prefix="tune-"), task, config, hours=TUNE_HOURS,
                            server_lr=step, head_rows=rows))
            labels.append((step, runs[-1].label))
        tunings.append(Tuning(task, key, tuple(labels)))
    labels = []
    for step in STEPS_WIDE:
        runs.append(Run(run_label("t3", "per_node_brief", head_rows=True, server_lr=step, prefix="tune-"), "t3", "per_node_brief",
                        hours=TUNE_HOURS, server_lr=step, head_rows=True))
        labels.append((step, runs[-1].label))
    tunings.append(Tuning("t3", "per_node_brief+hr", tuple(labels)))
    for task, seeds in (("t1", SEEDS), ("t2", SEEDS[3:])):
        for seed in seeds:
            runs.append(Run(run_label(task, "ground", seed=seed, gs3=True), task, "ground", seed=seed, eval_split="test", gs3=True,
                            server_lr=steps[task, "ground+3gs"]))
    notes = ("没有重复已经跑过的对照：HO-FL 原版 1 个地面站（三个任务）、纯零阶泛洪、按节点混合原版（HumAID、EuroSAT）、只和相邻轨道面平均、只让强星训练都已经有种子 42 到 46。",
             "(a) 网格往上续：最后三次评估最好的步长是网格里最大的 100 时，选步长的规则要接着看下一档。验证集、12 个仿真小时、种子 42，300（纯零阶泛洪另加 1000）。",
             "(b) 按节点混合原版在 RESISC45（分类头平均）上选步长，1 到 100。(c) HO-FL 原版 3 个地面站：HumAID 种子 42 到 46，EuroSAT 种子 45、46（42 到 44 在 hpc5）。",
             "hpc48 用 (a)(b) 选出的步长跑测试：只有步长变了的配置才重跑。")
    return Session("hpc47", "还没跑过的对照；网格往上续一档", tuple(runs), tuple(tunings), (), notes)


def hpc48(steps, continued):
    """The test runs that hpc47's grids call for, seeds 42 to 46, a day: hybrid by node as in the brief on RESISC45
    (head rule) at its selected step, and every configuration of ``UPWARD`` whose step moves above 100 once the grid
    is continued (``continued``: the selection over the old grid and hpc47's steps together), at its new step. Labels
    carry the step when it differs from the main table's. Where the selection is still the largest step tried (100 for
    hybrid by node on RESISC45, the largest of hpc47's steps for the others), one more tuning run one step up
    (``NEXT_STEP``), as the selection rule asks; its test runs are left to a later session. ``steps``: as in hpc44."""
    if ("t3", "per_node_brief+hr") not in continued:
        raise KeyError("no selected server step for ('t3', 'per_node_brief+hr'): give the root of hpc47")
    runs = []
    for seed in SEEDS:
        runs.append(Run(run_label("t3", "per_node_brief", head_rows=True, seed=seed), "t3", "per_node_brief", seed=seed, eval_split="test",
                        head_rows=True, server_lr=continued["t3", "per_node_brief+hr"]))
    moved = []
    for task, key in UPWARD:
        if (task, key) not in continued or continued[task, key] == steps[task, key]:
            continue
        config, rows = TEST_OF.get(key.replace("+hr", ""), key.replace("+hr", "")), key.endswith("+hr")
        moved.append(f"{task} {key}: {steps[task, key]:g} -> {continued[task, key]:g}")
        for seed in SEEDS:
            runs.append(Run(run_label(task, config, head_rows=rows, server_lr=continued[task, key], seed=seed), task, config, seed=seed,
                            eval_split="test", head_rows=rows, server_lr=continued[task, key]))
    tunings, edge = [], []
    largest = [(("t3", "per_node_brief+hr"), max(STEPS_WIDE))] + [((task, key), max(UPWARD_STEPS.get(key.replace("+hr", ""), (300.0,))))
                                                               for task, key in UPWARD]
    for (task, key), top in largest:
        if continued.get((task, key)) != top:
            continue
        config, rows, step = key.replace("+hr", ""), key.endswith("+hr"), NEXT_STEP[top]
        runs.append(Run(run_label(task, config, head_rows=rows, server_lr=step, prefix="tune-"), task, config, hours=TUNE_HOURS,
                        server_lr=step, head_rows=rows))
        tunings.append(Tuning(task, key, ((step, runs[-1].label),)))
        edge.append(f"{task} {key}: {top:g} -> {step:g}")
    notes = ("测试集，24 个仿真小时，常规数据，种子 42 到 46。",
             "按节点混合原版在 RESISC45（分类头平均）上，用 hpc47 选出的步长。",
             "网格往上续以后步长变了的配置：" + ("；".join(moved) if moved else "没有（往上一档都不更好，原来的步长不变）") + "。",
             "选出的步长仍是试过的最大一档的配置，再往上试一档（验证集，12 个仿真小时，种子 42）：" + ("；".join(edge) if edge else "没有") + "。")
    return Session("hpc48", "按节点混合原版的 RESISC45；步长往上续以后变了的配置", tuple(runs), tuple(tunings), (), notes)

# --- hpc49 and hpc50: what the comparison still lacks, the evidence the cost section needs, HumAID at its day steps,
# and the literature's baselines on the five unused seeds (2026-12-05, afternoon) ---------------------------------------
STEPS_LONG = STEPS_WIDE + (300.0,)          # a grid made whole up front: the rule looks one step above the best
STEPS_ZO_LONG = STEPS_LONG + (1000.0,)      # zeroth-order updates need larger steps (hpc47: 300 on HumAID)
# The original baselines of the literature table (analysis/baselines.py) and the run of seed 42 whose server step each
# of them keeps: (task, config, head rule, three stations, label step) -> label of that run.
TABLE_B = (("t3", "ground", True, False, None), ("t3", "ground", True, True, None), ("t3", "per_node_brief", True, False, None),
           ("t3", "neighbour", True, False, None), ("t3", "zo_flood", True, False, None),
           ("t2", "ground", False, False, None), ("t2", "ground", False, True, None), ("t2", "per_node_brief", False, False, None),
           ("t2", "neighbour", False, False, None), ("t2", "zo_flood", False, False, None), ("t2", "full", False, False, None),
           ("t1", "ground", False, False, None), ("t1", "ground", False, True, None), ("t1", "per_node_brief", False, False, None),
           ("t1", "neighbour", False, False, None), ("t1", "zo_flood", False, False, 300.0), ("t1", "full", False, False, None))
NOZ_SCALE = 0.75   # 12 of about 16 participants a round are not inference-chip satellites: HO-FL's rule then divides by 12


def table_b_key(task, config, rows, gs3):
    return task, config + ("+hr" if rows else "") + ("+3gs" if gs3 else "")


def table_b_sources():
    """``{key: label}``: the seed-42 run of each original baseline, whose server step the new seeds keep."""
    return {table_b_key(task, config, rows, gs3): run_label(task, config, head_rows=rows, server_lr=lr, seed=42, gs3=gs3)
            for task, config, rows, gs3, lr in TABLE_B}


def hpc49():
    """Server-step grids (validation, 12 simulated hours, seed 42, 1 to 300; zeroth-order flooding to 1000) for the
    cells the comparison still lacks: the brief's full method (zeroth-order part along random directions below an
    orbit-aware cut) on RESISC45 with the head rule, the last empty cell of the literature table; HO-FL on a ground
    server with our rule and step search on EuroSAT and HumAID, one and three stations (RESISC45 only so far, hpc26
    and hpc42), so that "only the exchange changes" covers every task; hybrid by node as in the brief (HDO) and
    zeroth-order flooding with q = 8 directions per step instead of 2 on RESISC45 and EuroSAT: four times the forward
    passes, to see whether forward-only training gains from more compute. hpc50 tests at the selected steps."""
    runs, tunings = [], []

    def grid(task, config, key, *, rows=False, gs3=False, q=None, grid_steps=STEPS_LONG):
        labels = []
        for step in grid_steps:
            runs.append(Run(run_label(task, config, head_rows=rows, server_lr=step, prefix="tune-", gs3=gs3, q=q), task, config,
                            hours=TUNE_HOURS, server_lr=step, head_rows=rows, gs3=gs3, q=q))
            labels.append((step, runs[-1].label))
        tunings.append(Tuning(task, key, tuple(labels)))

    grid("t3", "full", "full+hr", rows=True)
    for task in ("t2", "t1"):
        for gs3 in (False, True):
            grid(task, "ground_line", "ground_line" + ("+3gs" if gs3 else ""), gs3=gs3)
    for task, rows in (("t3", True), ("t2", False)):
        tail = ("+hr" if rows else "") + "+q8"
        grid(task, "per_node_brief", "per_node_brief" + tail, rows=rows, q=8)
        grid(task, "zo_flood", "zo_flood" + tail, rows=rows, q=8, grid_steps=STEPS_ZO_LONG)
    notes = ("选服务器步长：验证集，12 个仿真小时，种子 42，步长 1 到 300（纯零阶泛洪到 1000）。",
             "RESISC45 上实现说明里的完整方法（分类头平均）；EuroSAT、HumAID 上地面服务器版 HO-FL 加我们的规则和步长搜索（1 个和 3 个地面站）；"
             "RESISC45、EuroSAT 上 HDO 式按节点混合原版和纯零阶泛洪，每步沿 8 个方向（原来 2 个）做零阶估计。hpc50 用选出的步长测试。")
    return Session("hpc49", "还缺的对照和每步 8 个零阶方向：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc51(steps, day_steps, table_b):
    """(a) Without the inference-chip satellites at 0.75 times the method's step: HO-FL's rule divides by every
    participant, so removing the 4 of about 16 that are inference chips also enlarges every block's step by about 4/3;
    the scaled step separates their data and probes from that change (hpc42 and hpc43 changed both at once). RESISC45
    with the head rule at the usual spread and at 0.5 and 0.1, EuroSAT, HumAID; five seeds, test, a day. (b) HumAID at
    the steps picked by the mean over the day (hpc38): two simulated days for the configurations whose step moves, and
    the memory ladder at spread 0.5 (hpc45 ran it at step 100, where the top rung collapsed on one seed and the rungs
    below did not separate). (c) The original baselines of the literature table on the five unused seeds 47 to 51
    (hpc44's), at the steps of their seed-42 runs (``table_b``), so that the literature table rests on ten seeds as
    the main one does. ``steps``, ``day_steps``: as in hpc38; ``table_b``: ``{table_b_key: step}``."""
    method = {"t3": ("t3", "revised_all+hr"), "t2": ("t2", "revised_all"), "t1": ("t1", "revised_all")}
    t1 = {config: ("t1", SERVED_OF[config]) for config in ("all_avg", "per_node_all_avg", "static_all_avg", "backbone_avg", "ideal_avg")}
    missing = sorted({key for key in method.values() if key not in steps} | {key for key in t1.values() for table in (steps, day_steps)
                                                                             if key not in table}
                     | {table_b_key(task, config, rows, gs3) for task, config, rows, gs3, _ in TABLE_B
                        if table_b_key(task, config, rows, gs3) not in table_b})
    if missing:
        raise KeyError(f"no server step for {missing}: give the runs root that holds hpc2, hpc4, hpc26, hpc28, hpc32 and the baselines")
    runs = []
    for task, alphas in (("t3", (None, 0.5, 0.1)), ("t2", (None,)), ("t1", (None,))):
        rows, step = task == "t3", NOZ_SCALE * steps[method[task]]
        for alpha in alphas:
            for seed in SEEDS:
                runs.append(Run(run_label(task, "all_noz_avg", head_rows=rows, server_lr=step, seed=seed) + (f"-sa{alpha:g}" if alpha is not None else ""),
                                task, "all_noz_avg", seed=seed, eval_split="test", head_rows=rows, satellite_alpha=alpha, server_lr=step))
    moved = [config for config, key in t1.items() if day_steps[key] != steps[key]]
    for config in moved:
        for seed in SEEDS:
            runs.append(Run(run_label("t1", config, server_lr=day_steps[t1[config]], seed=seed) + "-48h", "t1", config, seed=seed, hours=48.0,
                            eval_split="test", server_lr=day_steps[t1[config]]))
    rungs = ("all_hmore_avg", "all_avg", "all_hless_avg", "all_hless2_avg")
    for config in rungs + tuple(config for config in moved if config != "all_avg"):
        step = day_steps[t1["all_avg"]] if config in rungs else day_steps[t1[config]]
        for seed in SEEDS:
            runs.append(Run(run_label("t1", config, server_lr=step, seed=seed) + "-sa0.5", "t1", config, seed=seed, eval_split="test",
                            satellite_alpha=0.5, server_lr=step))
    for task, config, rows, gs3, lr in TABLE_B:
        for seed in FRESH_SEEDS:
            runs.append(Run(run_label(task, config, head_rows=rows, server_lr=lr, seed=seed, gs3=gs3), task, config, seed=seed, eval_split="test",
                            head_rows=rows, gs3=gs3, server_lr=table_b[table_b_key(task, config, rows, gs3)]))
    notes = ("测试集，种子 42 到 46（(c) 是 47 到 51），平均模型照常评估。",
             "(a) 去掉推理芯片卫星、步长乘 0.75：HO-FL 的规则除以全部参与者，去掉每轮约 16 个参与者里的 4 颗推理芯片卫星，其他各块的实际步长约变成 4/3 倍；"
             "把步长乘 0.75 抵消这一点，剩下的差就是它们的数据和测量本身。RESISC45（分类头平均；常规数据、面内差异 0.5 和 0.1）、EuroSAT、HumAID。",
             "(b) HumAID 按全天平均选的步长：步长变了的配置跑两个仿真日；显存阶梯在面内差异 0.5 下重跑（hpc45 用的是步长 100）。",
             "(c) 文献对照的原版方法在没用过的种子 47 到 51 上，用它们种子 42 的步长，让文献对照表也有十个种子。")
    return Session("hpc51", "推理芯片卫星的机制、HumAID 的全天步长、文献对照的新种子", tuple(runs), (), (), notes)


def hpc50(steps49, top49):
    """The test runs of hpc49's grids, at the steps they selected (``steps49``: ``{(task, key): step}``; ``top49``: the
    largest step each grid tried): the brief's full method on RESISC45 with the head rule, seeds 42 to 51 (the literature
    table's empty cell on both seed sets); HO-FL on a ground server with our rule, search and served average on
    EuroSAT and HumAID, one and three stations, seeds 42 to 46; hybrid by node and zeroth-order flooding with eight
    directions on RESISC45 and EuroSAT, seeds 42 to 46. Where a selected step is the largest tried, one more grid run a
    step above it (validation, 12 simulated hours, seed 42), as the selection rule asks."""
    plan = (("t3", "full", "full+hr", True, False, None, SEEDS + FRESH_SEEDS),
            ("t2", "ground_line_avg", "ground_line", False, False, None, SEEDS),
            ("t2", "ground_line_avg", "ground_line+3gs", False, True, None, SEEDS),
            ("t1", "ground_line_avg", "ground_line", False, False, None, SEEDS),
            ("t1", "ground_line_avg", "ground_line+3gs", False, True, None, SEEDS),
            ("t3", "per_node_brief", "per_node_brief+hr+q8", True, False, 8, SEEDS),
            ("t2", "per_node_brief", "per_node_brief+q8", False, False, 8, SEEDS),
            ("t3", "zo_flood", "zo_flood+hr+q8", True, False, 8, SEEDS),
            ("t2", "zo_flood", "zo_flood+q8", False, False, 8, SEEDS))
    missing = sorted((task, key) for task, _, key, *_ in plan if (task, key) not in steps49)
    if missing:
        raise KeyError(f"no selected server step for {missing}: give the root of hpc49")
    runs, tunings, edge = [], [], []
    for task, config, key, rows, gs3, q, seeds in plan:
        for seed in seeds:
            runs.append(Run(run_label(task, config, head_rows=rows, seed=seed, gs3=gs3, q=q), task, config, seed=seed, eval_split="test",
                            head_rows=rows, gs3=gs3, q=q, server_lr=steps49[task, key]))
        if steps49[task, key] == top49[task, key]:
            step = NEXT_STEP[top49[task, key]]
            tuned = "ground_line" if config == "ground_line_avg" else config   # its grid ran without the served average
            runs.append(Run(run_label(task, tuned, head_rows=rows, server_lr=step, prefix="tune-", gs3=gs3, q=q), task, tuned,
                            hours=TUNE_HOURS, server_lr=step, head_rows=rows, gs3=gs3, q=q))
            tunings.append(Tuning(task, key, ((step, runs[-1].label),)))
            edge.append(f"{task} {key}: {top49[task, key]:g} -> {step:g}")
    notes = ("测试集，24 个仿真小时，常规数据，用 hpc49 选出的步长：RESISC45 上实现说明里的完整方法（分类头平均，种子 42 到 51）；"
             "EuroSAT、HumAID 上地面服务器版 HO-FL 加我们的规则、步长搜索和平均模型（1 个和 3 个地面站，种子 42 到 46）；"
             "RESISC45、EuroSAT 上每步 8 个零阶方向的按节点混合原版和纯零阶泛洪（种子 42 到 46）。",
             "选出的步长是试过的最大一档的配置，再往上试一档（验证集，12 个仿真小时，种子 42）：" + ("；".join(edge) if edge else "没有") + "。")
    return Session("hpc50", "hpc49 选出步长的测试", tuple(runs), tuple(tunings), (), notes)


# --- hpc52 and hpc53: twice the constellation (2026-12-05, afternoon) -------------------------------------------------------
SCALE, SCALE_SIZE = "s3", 240   # config.SCENARIOS: 24 planes of 10 satellites, s1's orbit and classes
# (configuration whose grid selects the step, configuration of the test runs)
SCALE_CONFIGS = (("revised_all", "all_avg"), ("backbone", "backbone_avg"), ("per_node_all", "per_node_all_avg"), ("ideal", "ideal_avg"),
                 ("ground", "ground"))
SCALE_TASKS = ("t3", "t2", "t1")


def scale_key(config, rows):
    return config + ("+hr" if rows else "") + f"+n{SCALE_SIZE}"


def hpc52():
    """Server-step grids on a constellation twice the size (s3: 24 planes of 10 satellites, 240 in all, with s1's
    orbit, classes per plane and data, which the partition now spreads over twice as many satellites): validation,
    12 simulated hours, seed 42, steps 1 to 300. Our method (HO-FL's rule, step search), the strong satellites alone,
    hybrid by node under the same rule, the ideal, and HO-FL on a ground server with one station as in the literature;
    RESISC45 with the head rule, EuroSAT, HumAID. hpc53 tests at the selected steps."""
    runs, tunings = [], []
    for task in SCALE_TASKS:
        rows = task == "t3"
        for config, _ in SCALE_CONFIGS:
            labels = []
            for step in STEPS_LONG:
                runs.append(Run(run_label(task, config, head_rows=rows, server_lr=step, prefix="tune-", size=SCALE_SIZE), task, config,
                                hours=TUNE_HOURS, server_lr=step, head_rows=rows, scenario=SCALE))
                labels.append((step, runs[-1].label))
            tunings.append(Tuning(task, scale_key(config, rows), tuple(labels)))
    notes = (f"星座 {SCALE}：24 个轨道面 × 每面 10 颗 = 240 颗（主实验是 12 × 10 = 120 颗），轨道高度、倾角、每面的星种和数据都和主实验相同，同样的训练数据分给两倍的卫星。",
             "选服务器步长：验证集，12 个仿真小时，种子 42，步长 1 到 300。我们的方法、只让强星训练、按节点混合（都用 HO-FL 的一阶规则和步长搜索）、理想中心化、"
             "地面服务器版 HO-FL 原版（1 个地面站）；RESISC45（分类头平均）、EuroSAT、HumAID。hpc53 用选出的步长测试。")
    return Session("hpc52", "两倍大的星座（240 颗）：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc53(steps52, top52, seeds=SEEDS, name="hpc53"):
    """The test runs of hpc52's grids on the constellation of 240 satellites: test split, 24 simulated hours, seeds 42
    to 46, at the steps hpc52 selected (``steps52``: ``{(task, scale_key): step}``; ``top52``: the largest step each grid
    tried). The in-orbit configurations evaluate the served average too; where a selected step is the largest tried, one
    more grid run a step above it, as the selection rule asks. hpc59 is the same on the fresh seeds 47 to 51, without
    the grid runs (hpc53 made them)."""
    keys = [(task, scale_key(config, task == "t3")) for task in SCALE_TASKS for config, _ in SCALE_CONFIGS]
    missing = sorted(key for key in keys if key not in steps52)
    if missing:
        raise KeyError(f"no selected server step for {missing}: give the root of hpc52")
    runs, tunings, edge = [], [], []
    for task in SCALE_TASKS:
        rows = task == "t3"
        for tuned, config in SCALE_CONFIGS:
            key = scale_key(tuned, rows)
            for seed in seeds:
                runs.append(Run(run_label(task, config, head_rows=rows, seed=seed, size=SCALE_SIZE), task, config, seed=seed, eval_split="test",
                                head_rows=rows, server_lr=steps52[task, key], scenario=SCALE))
            if steps52[task, key] == top52[task, key] and name == "hpc53":
                step = NEXT_STEP[top52[task, key]]
                runs.append(Run(run_label(task, tuned, head_rows=rows, server_lr=step, prefix="tune-", size=SCALE_SIZE), task, tuned,
                                hours=TUNE_HOURS, server_lr=step, head_rows=rows, scenario=SCALE))
                tunings.append(Tuning(task, key, ((step, runs[-1].label),)))
                edge.append(f"{task} {key}: {top52[task, key]:g} -> {step:g}")
    notes = (f"星座 {SCALE}（240 颗），测试集，24 个仿真小时，种子 {seeds[0]} 到 {seeds[-1]}，用 hpc52 选出的步长；在轨的配置同时评估一个轨道周期的平均模型，地面服务器版只有服务器上的模型。",
             ("选出的步长是试过的最大一档的配置，再往上试一档（验证集，12 个仿真小时，种子 42）：" + ("；".join(edge) if edge else "没有") + "。")
             if name == "hpc53" else "没有用过的种子，和 hpc53 的五个种子合起来是十个；网格边上的续跑在 hpc53 里，这里不重复。")
    return Session(name, "两倍大的星座（240 颗）：测试" + ("" if name == "hpc53" else "，新种子 47 到 51"), tuple(runs), tuple(tunings), (), notes)


# --- hpc54 and hpc55: the text task on a model twice the size (2026-12-05, afternoon) --------------------------------------
LARGER = "t4"   # HumAID on SmolLM3-3B (config.TASKS)
# (configuration whose grid selects the step, configuration of the test runs, grid)
LARGER_CONFIGS = (("revised_all", "all_avg", STEPS_LONG), ("backbone", "backbone_avg", STEPS_LONG), ("per_node_all", "per_node_all_avg", STEPS_LONG),
                  ("ideal", "ideal_avg", STEPS_LONG), ("zo_flood", "zo_flood", STEPS_ZO_LONG))


def hpc54():
    """Server-step grids for HumAID on SmolLM3-3B (36 blocks, twice Qwen2.5-1.5B; the same data, prompts, partition,
    batches and client step, upstream HO-FL's cuts 9, 18 and 27): validation, 12 simulated hours, seed 42, steps 1 to 300 (zeroth-order
    flooding to 1000). Our method, the strong satellites alone, hybrid by node under HO-FL's rule, the ideal and
    zeroth-order flooding: whether the order of the methods, and the distance of forward-only training, hold on a
    larger model. hpc55 tests at the selected steps."""
    runs, tunings = [], []
    for config, _, grid_steps in LARGER_CONFIGS:
        labels = []
        for step in grid_steps:
            runs.append(Run(run_label(LARGER, config, server_lr=step, prefix="tune-"), LARGER, config, hours=TUNE_HOURS, server_lr=step))
            labels.append((step, runs[-1].label))
        tunings.append(Tuning(LARGER, config, tuple(labels)))
    notes = ("HumAID 换成 SmolLM3-3B（36 层，约为 Qwen2.5-1.5B 的两倍）：数据、提示、划分、每颗卫星的批次、客户端步长都和 HumAID 主实验相同，分界用 HO-FL 原代码给这个模型的 9、18、27 层（层数的 1/4、1/2、3/4）。",
             "选服务器步长：验证集，12 个仿真小时，种子 42，步长 1 到 300（纯零阶泛洪到 1000）。我们的方法、只让强星训练、按节点混合（HO-FL 的一阶规则、步长搜索）、"
             "理想中心化、纯零阶泛洪。hpc55 用选出的步长测试。")
    return Session("hpc54", "更大的语言模型（SmolLM3-3B）：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc55(steps54, top54, seeds=SEEDS, name="hpc55"):
    """The test runs of hpc54's grids: HumAID on SmolLM3-3B, test split, 24 simulated hours, seeds 42 to 46, at the
    steps hpc54 selected (``steps54``: ``{("t4", config): step}``; ``top54``: the largest step each grid tried); the
    in-orbit configurations evaluate the served average too. Where a selected step is the largest tried, one more
    grid run a step above it, as the selection rule asks. hpc60 is the same on the fresh seeds 47 to 51, without the
    grid runs (hpc55 made them)."""
    missing = sorted((LARGER, config) for config, _, _ in LARGER_CONFIGS if (LARGER, config) not in steps54)
    if missing:
        raise KeyError(f"no selected server step for {missing}: give the root of hpc54")
    runs, tunings, edge = [], [], []
    for tuned, config, _ in LARGER_CONFIGS:
        step = steps54[LARGER, tuned]
        for seed in seeds:
            runs.append(Run(run_label(LARGER, config, seed=seed), LARGER, config, seed=seed, eval_split="test", server_lr=step))
        if step == top54[LARGER, tuned] and name == "hpc55":
            following = NEXT_STEP[step]
            runs.append(Run(run_label(LARGER, tuned, server_lr=following, prefix="tune-"), LARGER, tuned, hours=TUNE_HOURS, server_lr=following))
            tunings.append(Tuning(LARGER, tuned, ((following, runs[-1].label),)))
            edge.append(f"{tuned}: {step:g} -> {following:g}")
    notes = (f"HumAID（SmolLM3-3B），测试集，24 个仿真小时，种子 {seeds[0]} 到 {seeds[-1]}，用 hpc54 选出的步长；在轨的配置同时评估一个轨道周期的平均模型。",
             ("选出的步长是试过的最大一档的配置，再往上试一档（验证集，12 个仿真小时，种子 42）：" + ("；".join(edge) if edge else "没有") + "。")
             if name == "hpc55" else "没有用过的种子，和 hpc55 的五个种子合起来是十个；网格边上的续跑在 hpc55 里，这里不重复。")
    return Session(name, "更大的语言模型（SmolLM3-3B）：测试" + ("" if name == "hpc55" else "，新种子 47 到 51"), tuple(runs), tuple(tunings), (), notes)


# --- hpc56: what the step-length search costs (2026-12-05, afternoon) ---------------------------------------------------------
CONFIGS["all_probe1_avg"] = ("m7", "line,probe1,orbit_avg", "修订后的方法（一阶部分除以全部参与者），推理芯片卫星只在一个批次上测步长（也评估一个轨道周期的平均模型）")


def hpc56(steps):
    """The step-length search measured on one batch instead of the participation's five: the benchmark (bench1)
    puts the probe at 3E forward passes, the largest compute item of our method on HumAID; on one batch it costs
    E + 2 on a vision task (the head is trained on all E) and 3 on the text task. Our method otherwise unchanged, at
    its step (``steps``: the main comparison's, as in hpc51), served average, test, a day, seeds 42 to 46, the
    three tasks, and RESISC45 at within-plane spreads 0.5 and 0.1, where the forward-only satellites contribute
    (hpc42); paired with the method's runs."""
    keys = {"t3": ("t3", "revised_all+hr"), "t2": ("t2", "revised_all"), "t1": ("t1", "revised_all")}
    missing = sorted(key for key in keys.values() if key not in steps)
    if missing:
        raise KeyError(f"no server step for {missing}: give the runs root that holds hpc2, hpc4, hpc26, hpc28 and hpc32")
    runs = [Run(run_label(task, "all_probe1_avg", head_rows=task == "t3", seed=seed) + (f"-sa{alpha:g}" if alpha else ""), task, "all_probe1_avg",
                seed=seed, eval_split="test", head_rows=task == "t3", satellite_alpha=alpha, server_lr=steps[keys[task]])
            for task, alphas in (("t3", (None, 0.5, 0.1)), ("t2", (None,)), ("t1", (None,))) for alpha in alphas for seed in SEEDS]
    notes = ("测试集，24 个仿真小时，种子 42 到 46，平均模型照常评估，用我们的方法原来的步长；RESISC45 另有面内数据差异 0.5 和 0.1"
             "（推理芯片卫星只在这两种设置下有贡献，hpc42）。",
             "推理芯片卫星只在本次参与的第一个批次上测三个点的损失（原来在全部 5 个批次上）；其他都不变，仿真里的计算时间和能耗仍按完整的测量算，"
             "所以谁参加、分界在哪、用哪些批次都和原来的运行完全一样，差别只来自测量。")
    return Session("hpc56", "步长搜索的成本：只在一个批次上测", tuple(runs), (), (), notes)


# --- hpc57 and hpc58: the strong satellites alone at our method's compute (2026-12-05, afternoon) -------------------------
MATCHED_STEPS = 14   # local steps per participation of the strong satellites: 14 / 5 = 2.8 times the backbone's daily compute
MATCHED_TASKS = ("t3", "t2", "t1")


def matched_key(rows):
    """The grid key of the strong satellites alone at MATCHED_STEPS local steps."""
    return "backbone" + ("+hr" if rows else "") + f"+e{MATCHED_STEPS}"


def hpc57():
    """Server-step grids for the strong satellites alone at our method's compute. bench1 and cost_bench.py put our
    method's daily compute at 2.4 to 2.7 times that of the strong satellites alone; with 14 local steps per
    participation instead of 5 they spend 2.8 times, at least as much as our method on every task, on their own data,
    with the same participations (a strong satellite needs seconds of compute in a 480 s deadline). Whether compute
    alone buys what the other satellites' data buys. Validation, 12 simulated hours, seed 42, steps 1 to 300;
    RESISC45 with the head rule, EuroSAT, HumAID. hpc58 tests at the selected steps."""
    runs, tunings = [], []
    for task in MATCHED_TASKS:
        rows = task == "t3"
        labels = []
        for step in STEPS_LONG:
            runs.append(Run(run_label(task, "backbone", head_rows=rows, server_lr=step, prefix="tune-", local_steps=MATCHED_STEPS), task, "backbone",
                            hours=TUNE_HOURS, server_lr=step, head_rows=rows, local_steps=MATCHED_STEPS))
            labels.append((step, runs[-1].label))
        tunings.append(Tuning(task, matched_key(rows), tuple(labels)))
    notes = (f"只让强星训练，但每次参与做 {MATCHED_STEPS} 个本地步（原来 5 个）：整个星座一天的计算是原来的 {MATCHED_STEPS / 5:g} 倍，"
             "不少于我们的方法（实测 2.4 到 2.7 倍，cost_bench.py）。参与的卫星和次数不变，多出来的计算都花在强星自己的数据上。",
             "选服务器步长：验证集，12 个仿真小时，种子 42，步长 1 到 300；RESISC45（分类头平均）、EuroSAT、HumAID。hpc58 用选出的步长测试。")
    return Session("hpc57", "只让强星训练，计算加到和我们的方法一样多：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc58(steps57, top57):
    """The test runs of hpc57's grids: the strong satellites alone at 14 local steps, test split, 24 simulated hours,
    seeds 42 to 46, served average too, at the steps hpc57 selected (``steps57``: ``{(task, matched_key): step}``;
    ``top57``: the largest step each grid tried), paired with the main comparison's runs of our method and of the strong
    satellites alone at 5 steps. Where a selected step is the largest tried, one more grid run a step above it."""
    keys = [(task, matched_key(task == "t3")) for task in MATCHED_TASKS]
    missing = sorted(key for key in keys if key not in steps57)
    if missing:
        raise KeyError(f"no selected server step for {missing}: give the root of hpc57")
    runs, tunings, edge = [], [], []
    for task, key in keys:
        rows = task == "t3"
        for seed in SEEDS:
            runs.append(Run(run_label(task, "backbone_avg", head_rows=rows, seed=seed, local_steps=MATCHED_STEPS), task, "backbone_avg", seed=seed,
                            eval_split="test", head_rows=rows, server_lr=steps57[task, key], local_steps=MATCHED_STEPS))
        if steps57[task, key] == top57[task, key]:
            step = NEXT_STEP[top57[task, key]]
            runs.append(Run(run_label(task, "backbone", head_rows=rows, server_lr=step, prefix="tune-", local_steps=MATCHED_STEPS), task, "backbone",
                            hours=TUNE_HOURS, server_lr=step, head_rows=rows, local_steps=MATCHED_STEPS))
            tunings.append(Tuning(task, key, ((step, runs[-1].label),)))
            edge.append(f"{task} {key}: {top57[task, key]:g} -> {step:g}")
    notes = (f"只让强星训练，每次参与 {MATCHED_STEPS} 个本地步，测试集，24 个仿真小时，种子 42 到 46，用 hpc57 选出的步长，同时评估一个轨道周期的平均模型；"
             "和主实验里我们的方法、只让强星训练（5 个本地步）按种子配对。",
             "选出的步长是试过的最大一档的配置，再往上试一档（验证集，12 个仿真小时，种子 42）：" + ("；".join(edge) if edge else "没有") + "。")
    return Session("hpc58", "只让强星训练，计算加到和我们的方法一样多：测试", tuple(runs), tuple(tunings), (), notes)


# --- hpc61: the ground server at the all-day step on HumAID (2026-12-05, afternoon) ----------------------------------------
def hpc61():
    """HO-FL on a ground server with our step search and served average, HumAID, at the step the all-day rule selects
    from hpc49's grids: 30 for one station and for three (the grid rule selected 3 and 100, hpc50). Test, a day,
    seeds 42 to 46, paired with our method at its all-day step (30, hpc38): whether in-orbit exchange still leads
    when every configuration takes the all-day rule (under the grid rule, hpc50: +9.6 against one station, +0.3
    against three)."""
    runs = [Run(run_label("t1", "ground_line_avg", gs3=gs3, server_lr=30.0, seed=seed), "t1", "ground_line_avg", seed=seed, eval_split="test",
                server_lr=30.0, gs3=gs3) for gs3 in (False, True) for seed in SEEDS]
    notes = ("HumAID，地面服务器版 HO-FL，加我们的步长搜索和平均模型，1 个和 3 个地面站；测试集，24 个仿真小时，种子 42 到 46。",
             "步长 30：按全天平均的规则从 hpc49 的网格选出（1 个地面站和 3 个地面站都是 30；按整个网格里最后三次评估选的是 3 和 100，hpc50 用的是那两个）。"
             "和我们的方法在全天平均规则下的步长 30（hpc38）按种子配对。")
    return Session("hpc61", "HumAID：地面服务器版 HO-FL 加强版，按全天平均选的步长", tuple(runs), (), (), notes)


# --- hpc62 and hpc63: the ground server with three stations at our method's compute (2026-12-05, afternoon) --------------
GROUND_MATCHED_STEPS = 10   # local steps per participation: 10 / 5 = 2 times the daily compute of the ground server


def ground_matched_key(rows):
    """The grid key of HO-FL on a ground server with three stations and our step search at GROUND_MATCHED_STEPS local steps."""
    return "ground_line" + ("+hr" if rows else "") + f"+3gs+e{GROUND_MATCHED_STEPS}"


def hpc62():
    """Server-step grids for HO-FL on a ground server with three stations, our step search, at our method's compute.
    cost_bench.py puts our method's daily compute at 1.9 times that of this configuration (its satellites take part
    about half as often: they deliver only through the stations); with 10 local steps per participation instead of 5
    it spends 2 times, at least as much as our method on every task. Whether compute closes the gap that in-orbit
    exchange opens (hpc42, hpc50: +1.9 on RESISC45, +0.7 on EuroSAT, +0.3 on HumAID at the end of a day). Validation,
    12 simulated hours, seed 42, steps 1 to 300; RESISC45 with the head rule, EuroSAT, HumAID. hpc63 tests."""
    runs, tunings = [], []
    for task in MATCHED_TASKS:
        rows = task == "t3"
        labels = []
        for step in STEPS_LONG:
            runs.append(Run(run_label(task, "ground_line", head_rows=rows, server_lr=step, prefix="tune-", gs3=True, local_steps=GROUND_MATCHED_STEPS),
                            task, "ground_line", hours=TUNE_HOURS, server_lr=step, head_rows=rows, gs3=True, local_steps=GROUND_MATCHED_STEPS))
            labels.append((step, runs[-1].label))
        tunings.append(Tuning(task, ground_matched_key(rows), tuple(labels)))
    notes = (f"地面服务器版 HO-FL，3 个地面站，加我们的步长搜索，但每次参与做 {GROUND_MATCHED_STEPS} 个本地步（原来 5 个）：一天的计算是原来的 "
             f"{GROUND_MATCHED_STEPS / 5:g} 倍，不少于我们的方法（实测我们是它的 1.9 倍，cost_bench.py）。参与的卫星和次数不变。",
             "选服务器步长：验证集，12 个仿真小时，种子 42，步长 1 到 300；RESISC45（分类头平均）、EuroSAT、HumAID。hpc63 用选出的步长测试。")
    return Session("hpc62", "地面服务器（3 个地面站），计算加到和我们的方法一样多：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc63(steps62, top62):
    """The test runs of hpc62's grids: HO-FL on a ground server with three stations and our step search at 10 local
    steps, test split, 24 simulated hours, seeds 42 to 46, served average too, at the steps hpc62 selected
    (``steps62``: ``{(task, ground_matched_key): step}``; ``top62``: the largest step each grid tried), paired with our
    method and with the same configuration at 5 steps (hpc42, hpc50). Where a selected step is the largest tried, one
    more grid run a step above it."""
    keys = [(task, ground_matched_key(task == "t3")) for task in MATCHED_TASKS]
    missing = sorted(key for key in keys if key not in steps62)
    if missing:
        raise KeyError(f"no selected server step for {missing}: give the root of hpc62")
    runs, tunings, edge = [], [], []
    for task, key in keys:
        rows = task == "t3"
        for seed in SEEDS:
            runs.append(Run(run_label(task, "ground_line_avg", head_rows=rows, seed=seed, gs3=True, local_steps=GROUND_MATCHED_STEPS), task,
                            "ground_line_avg", seed=seed, eval_split="test", head_rows=rows, gs3=True, server_lr=steps62[task, key],
                            local_steps=GROUND_MATCHED_STEPS))
        if steps62[task, key] == top62[task, key]:
            step = NEXT_STEP[top62[task, key]]
            runs.append(Run(run_label(task, "ground_line", head_rows=rows, server_lr=step, prefix="tune-", gs3=True, local_steps=GROUND_MATCHED_STEPS),
                            task, "ground_line", hours=TUNE_HOURS, server_lr=step, head_rows=rows, gs3=True, local_steps=GROUND_MATCHED_STEPS))
            tunings.append(Tuning(task, key, ((step, runs[-1].label),)))
            edge.append(f"{task} {key}: {top62[task, key]:g} -> {step:g}")
    notes = (f"地面服务器版 HO-FL，3 个地面站，加我们的步长搜索，每次参与 {GROUND_MATCHED_STEPS} 个本地步，测试集，24 个仿真小时，种子 42 到 46，"
             "用 hpc62 选出的步长，同时评估一个轨道周期的平均模型；和我们的方法、5 个本地步的同一配置（hpc42、hpc50）按种子配对。",
             "选出的步长是试过的最大一档的配置，再往上试一档（验证集，12 个仿真小时，种子 42）：" + ("；".join(edge) if edge else "没有") + "。")
    return Session("hpc63", "地面服务器（3 个地面站），计算加到和我们的方法一样多：测试", tuple(runs), tuple(tunings), (), notes)


# --- hpc64 and hpc65: our method at other numbers of local steps (2026-12-05, afternoon) --------------------------------
LOCAL_STEP_LADDER = (2, 3, 10)   # with 5 (the main comparison): 0.4, 0.6, 1 and 2 times our method's daily compute


def ladder_key(rows, local_steps):
    """The grid key of our method at ``local_steps`` local steps per participation."""
    return "revised_all" + ("+hr" if rows else "") + f"+e{local_steps}"


def hpc64():
    """Server-step grids for our method at 2, 3 and 10 local steps per participation instead of 5: the daily compute
    of every class scales with the local steps, so 2 puts our method at the compute of the strong satellites alone,
    3 at that of the ground server with three stations, 10 at twice its own (cost_bench.py). Our method's accuracy
    against its compute, beside the baselines at theirs and at ours (hpc58, hpc63). Validation, 12 simulated hours,
    seed 42, steps 1 to 300; RESISC45 with the head rule, EuroSAT, HumAID. hpc65 tests."""
    runs, tunings = [], []
    for local_steps in LOCAL_STEP_LADDER:
        for task in MATCHED_TASKS:
            rows = task == "t3"
            labels = []
            for step in STEPS_LONG:
                runs.append(Run(run_label(task, "revised_all", head_rows=rows, server_lr=step, prefix="tune-", local_steps=local_steps), task,
                                "revised_all", hours=TUNE_HOURS, server_lr=step, head_rows=rows, local_steps=local_steps))
                labels.append((step, runs[-1].label))
            tunings.append(Tuning(task, ladder_key(rows, local_steps), tuple(labels)))
    notes = ("我们的方法，每次参与做 2、3、10 个本地步（主实验是 5 个）：每类卫星一天的计算都按本地步数变，2 步时和只让强星训练一样多，"
             "3 步时和 3 个地面站的地面服务器版差不多，10 步时是原来的 2 倍（cost_bench.py）。看我们的方法的准确率怎样随计算变。",
             "选服务器步长：验证集，12 个仿真小时，种子 42，步长 1 到 300；RESISC45（分类头平均）、EuroSAT、HumAID。hpc65 用选出的步长测试。")
    return Session("hpc64", "我们的方法在不同本地步数下：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc65(steps64, top64):
    """The test runs of hpc64's grids: our method at 2, 3 and 10 local steps, test split, 24 simulated hours, seeds 42
    to 46, served average too, at the steps hpc64 selected (``steps64``: ``{(task, ladder_key): step}``; ``top64``: the
    largest step each grid tried), paired with the main comparison. Where a selected step is the largest tried, one
    more grid run a step above it."""
    keys = [(task, ladder_key(task == "t3", local_steps), local_steps) for local_steps in LOCAL_STEP_LADDER for task in MATCHED_TASKS]
    missing = sorted((task, key) for task, key, _ in keys if (task, key) not in steps64)
    if missing:
        raise KeyError(f"no selected server step for {missing}: give the root of hpc64")
    runs, tunings, edge = [], [], []
    for task, key, local_steps in keys:
        rows = task == "t3"
        for seed in SEEDS:
            runs.append(Run(run_label(task, "all_avg", head_rows=rows, seed=seed, local_steps=local_steps), task, "all_avg", seed=seed,
                            eval_split="test", head_rows=rows, server_lr=steps64[task, key], local_steps=local_steps))
        if steps64[task, key] == top64[task, key]:
            step = NEXT_STEP[top64[task, key]]
            runs.append(Run(run_label(task, "revised_all", head_rows=rows, server_lr=step, prefix="tune-", local_steps=local_steps), task,
                            "revised_all", hours=TUNE_HOURS, server_lr=step, head_rows=rows, local_steps=local_steps))
            tunings.append(Tuning(task, key, ((step, runs[-1].label),)))
            edge.append(f"{task} {key}: {top64[task, key]:g} -> {step:g}")
    notes = ("我们的方法，每次参与 2、3、10 个本地步，测试集，24 个仿真小时，种子 42 到 46，用 hpc64 选出的步长，同时评估一个轨道周期的平均模型；"
             "和主实验（5 个本地步）按种子配对。",
             "选出的步长是试过的最大一档的配置，再往上试一档（验证集，12 个仿真小时，种子 42）：" + ("；".join(edge) if edge else "没有") + "。")
    return Session("hpc65", "我们的方法在不同本地步数下：测试", tuple(runs), tuple(tunings), (), notes)


# --- hpc66 and hpc67: why our method only ties on SmolLM3-3B (2026-12-05, afternoon) ---------------------------------
CONFIGS.update({
    "all_nosearch_avg": ("m7", "line,zo_zeroed,orbit_avg",
                         "修订后的方法（一阶部分除以全部参与者），推理芯片卫星照样测，但不用测出的步长（也评估一个轨道周期的平均模型）"),
})
REFINED = {"revised_all": (17.0, 55.0), "backbone": (17.0, 55.0), "per_node_all": (55.0, 170.0), "ideal": (55.0, 170.0)}   # midpoints around each selection
NOSEARCH_STEPS = (10.0, 30.0, 55.0, 100.0, 300.0)
WARMUP_H, WARMUP_STEPS, WARMUP_TASKS = 3.0, (30.0, 100.0, 300.0), ("t1", "t4")   # the server step reached over 3 simulated hours


def hpc66():
    """Diagnostic grids for HumAID on SmolLM3-3B, outside the protocol of the brief (section 10.2). In hpc55 our
    method, the strong satellites alone and hybrid by node end the day within 0.5 of each other (75.3 to 75.8),
    below the ideal on the seeds where it holds (78.4); in hpc54 our method had 70.7 at step 30 and collapsed at
    100 (22.0), where the strong satellites alone, which have no search, held (70.7). (a) Does a finer grid, the
    geometric midpoints around each configuration's selected step, change the order? (b) Is it the search's
    extension (up to one previous step added per round) that stops our method at the larger step: our method with
    the probes taken but not used, steps 10 to 300? (c) At step 100 our method and the strong satellites alone sit
    at the majority class (27.8%) for hours, on Qwen2.5-1.5B as on SmolLM3-3B, and the ideal does so before it
    climbs to 78.4: does a server step reached linearly over the first 3 simulated hours (a warm-up, for every
    configuration alike) remove the plateau, and which steps hold then? Validation, 12 simulated hours, seed 42.
    hpc67 tests whatever these grids select differently."""
    runs, tunings = [], []
    for config, steps in REFINED.items():
        labels = []
        for step in steps:
            runs.append(Run(run_label(LARGER, config, server_lr=step, prefix="tune-"), LARGER, config, hours=TUNE_HOURS, server_lr=step))
            labels.append((step, runs[-1].label))
        tunings.append(Tuning(LARGER, config + "+fine", tuple(labels)))
    labels = []
    for step in NOSEARCH_STEPS:
        runs.append(Run(run_label(LARGER, "all_nosearch", server_lr=step, prefix="tune-"), LARGER, "all_nosearch", hours=TUNE_HOURS, server_lr=step))
        labels.append((step, runs[-1].label))
    tunings.append(Tuning(LARGER, "all_nosearch", tuple(labels)))
    for task in WARMUP_TASKS:
        for config in REFINED:
            labels = []
            for step in WARMUP_STEPS:
                runs.append(Run(run_label(task, config, server_lr=step, prefix="tune-", warmup_h=WARMUP_H), task, config, hours=TUNE_HOURS,
                                server_lr=step, warmup_h=WARMUP_H))
                labels.append((step, runs[-1].label))
            tunings.append(Tuning(task, config + f"+wu{WARMUP_H:g}", tuple(labels)))
    notes = ("诊断，不在实现说明 10.2 节的规则里：SmolLM3-3B 上我们的方法、只让强星训练、按节点混合一天结束时相差不到 0.5 个点（hpc55），"
             "我们的方法在网格上步长 100 塌掉，没有步长搜索的只让强星训练在 100 不塌。",
             "(a) 每个配置在选出的步长两边各加一个几何中点（我们的方法、只让强星训练：17、55；按节点混合、理想中心化：55、170）；"
             "(b) 我们的方法照样测步长但不用（去掉搜索往前多走的那一步），步长 10 到 300；"
             "(c) 服务器步长在头 3 个仿真小时里线性升到设定值（每个配置都一样），HumAID 的两个模型，步长 30、100、300。验证集，12 个仿真小时，种子 42。")
    return Session("hpc66", "SmolLM3-3B 上为什么只打平：更细的步长网格、去掉搜索的延伸、步长预热", tuple(runs), tuple(tunings), (), notes)


def hpc67(chosen, seeds=SEEDS, warm=None):
    """The test runs that hpc66 calls for: HumAID on SmolLM3-3B, test split, 24 simulated hours, ``seeds``, served
    average too; ``chosen``: ``{("t4", test configuration): step}``, the configurations whose step the union of
    hpc54's and hpc66's grids selects differently from hpc54 alone, and our method without the search's extension at
    the step its grid selects; ``warm``: ``{(task, test configuration): step}`` of runs whose server step is reached
    over the first WARMUP_H simulated hours, at the step the warm-up grid selects. Paired with hpc55 (and hpc60 on
    the fresh seeds) and, on HumAID, with the main comparison."""
    warm = warm or {}
    runs = [Run(run_label(task, config, server_lr=step, seed=seed), task, config, seed=seed, eval_split="test", server_lr=step)
            for (task, config), step in sorted(chosen.items()) for seed in seeds]
    runs += [Run(run_label(task, config, server_lr=step, seed=seed, warmup_h=WARMUP_H), task, config, seed=seed, eval_split="test",
                 server_lr=step, warmup_h=WARMUP_H)
             for (task, config), step in sorted(warm.items()) for seed in seeds]
    notes = ("诊断，不在实现说明 10.2 节的规则里：测试集，24 个仿真小时，种子 " + f"{seeds[0]} 到 {seeds[-1]}，"
             "HumAID（SmolLM3-3B）用 hpc54 和 hpc66 两个网格合起来选出的步长（只跑选出的步长变了的配置），和去掉搜索延伸的我们的方法；"
             f"另有服务器步长在头 {WARMUP_H:g} 个仿真小时里线性升到设定值（预热）的运行，用预热网格选出的步长。",
             "步长：" + "；".join(f"{TASK_NAMES[task]} {config} {step:g}" for (task, config), step in sorted(chosen.items()))
             + ("；预热：" + "；".join(f"{TASK_NAMES[task]} {config} {step:g}" for (task, config), step in sorted(warm.items())) if warm else "") + "。")
    return Session("hpc67", "SmolLM3-3B 上为什么只打平：测试", tuple(runs), (), (), notes)



# --- hpc68 and hpc69: larger models on both kinds of task (2026-12-05, evening, exploratory) ---------------------------
MODEL_TASKS = ("t5", "t6", "t7")   # HumAID on Qwen2.5-3B, RESISC45 on ViT-L/16, HumAID on Qwen2.5-0.5B (config.TASKS)
# (configuration whose grid selects the step, configuration of the test runs)
MODEL_CONFIGS = (("revised_all", "all_avg"), ("backbone", "backbone_avg"), ("per_node_all", "per_node_all_avg"), ("ideal", "ideal_avg"))


def model_key(config, rows):
    return config + ("+hr" if rows else "")


def hpc68():
    """Server-step grids on other model sizes (exploratory). HumAID on Qwen2.5-3B (36 blocks): T1's model family at
    SmolLM3-3B's depth, so that the tie of the three in-orbit methods on SmolLM3-3B (hpc55) can be told apart from the
    family of the model; HumAID on Qwen2.5-0.5B (24 blocks), the small end of the same family. RESISC45 on ViT-L/16
    (24 blocks, about 3.5 times ViT-B's compute) with the head rule: whether the lead on the main vision task holds on
    a larger backbone. Our method, the strong
    satellites alone, hybrid by node under HO-FL's rule and the ideal (the configurations of hpc54 without zeroth-order
    flooding); validation, 12 simulated hours, seed 42, steps 1 to 300. hpc69 tests at the selected steps."""
    runs, tunings = [], []
    for task in MODEL_TASKS:
        rows = task == "t6"
        for config, _ in MODEL_CONFIGS:
            labels = []
            for step in STEPS_LONG:
                runs.append(Run(run_label(task, config, head_rows=rows, server_lr=step, prefix="tune-"), task, config, hours=TUNE_HOURS,
                                server_lr=step, head_rows=rows))
                labels.append((step, runs[-1].label))
            tunings.append(Tuning(task, model_key(config, rows), tuple(labels)))
    notes = ("探索：换模型大小。HumAID 换成 Qwen2.5-3B（36 层，和 HumAID 主实验的 Qwen2.5-1.5B 同一个系列，和 SmolLM3-3B 一样深），"
             "用来分开 SmolLM3-3B 上三种在轨方法打平是因为模型大还是因为模型系列；HumAID 也换成同系列最小的 Qwen2.5-0.5B（24 层）；"
             "RESISC45 换成 ViT-L/16（24 层，计算量约为 ViT-B 的 3.5 倍，分类头按类别平均），"
             "看主视觉任务上的领先在更大的骨干上还在不在。数据、划分、客户端步长和对应的主任务相同，分界在层数的 1/4、1/2、3/4。",
             "选服务器步长：验证集，12 个仿真小时，种子 42，步长 1 到 300。我们的方法、只让强星训练、按节点混合（HO-FL 的一阶规则、步长搜索）、理想中心化。hpc69 用选出的步长测试。")
    return Session("hpc68", "换模型大小（Qwen2.5-3B、Qwen2.5-0.5B、ViT-L/16）：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc69(steps68, top68, seeds=SEEDS):
    """The test runs of hpc68's grids: HumAID on Qwen2.5-3B and RESISC45 on ViT-L/16 (head rule), test split, 24
    simulated hours, ``seeds``, at the steps hpc68 selected (``steps68``: ``{(task, model_key): step}``; ``top68``: the
    largest step each grid tried); the in-orbit configurations evaluate the served average too. Where a selected step
    is the largest tried, one more grid run a step above it, as the selection rule asks."""
    keys = [(task, model_key(config, task == "t6")) for task in MODEL_TASKS for config, _ in MODEL_CONFIGS]
    missing = sorted(key for key in keys if key not in steps68)
    if missing:
        raise KeyError(f"no selected server step for {missing}: give the root of hpc68")
    runs, tunings, edge = [], [], []
    for task in MODEL_TASKS:
        rows = task == "t6"
        for tuned, config in MODEL_CONFIGS:
            key = model_key(tuned, rows)
            for seed in seeds:
                runs.append(Run(run_label(task, config, head_rows=rows, seed=seed), task, config, seed=seed, eval_split="test", head_rows=rows,
                                server_lr=steps68[task, key]))
            if steps68[task, key] == top68[task, key]:
                step = NEXT_STEP[top68[task, key]]
                runs.append(Run(run_label(task, tuned, head_rows=rows, server_lr=step, prefix="tune-"), task, tuned, hours=TUNE_HOURS,
                                server_lr=step, head_rows=rows))
                tunings.append(Tuning(task, key, ((step, runs[-1].label),)))
                edge.append(f"{task} {key}: {top68[task, key]:g} -> {step:g}")
    notes = (f"探索：HumAID（Qwen2.5-3B、Qwen2.5-0.5B）和 RESISC45（ViT-L/16，分类头按类别平均），测试集，24 个仿真小时，种子 {seeds[0]} 到 {seeds[-1]}，"
             "用 hpc68 选出的步长；在轨的配置同时评估一个轨道周期的平均模型。",
             "选出的步长是试过的最大一档的配置，再往上试一档（验证集，12 个仿真小时，种子 42）：" + ("；".join(edge) if edge else "没有") + "。")
    return Session("hpc69", "换模型大小（Qwen2.5-3B、Qwen2.5-0.5B、ViT-L/16）：测试", tuple(runs), tuple(tunings), (), notes)


# --- hpc70 and hpc71: a constellation half the size (2026-12-05, evening) ---------------------------------------------
SMALL, SMALL_SIZE = "s4", 60   # config.SCENARIOS: 6 planes of 10 satellites, s1's orbit and classes


def small_key(config, rows):
    return config + ("+hr" if rows else "") + f"+n{SMALL_SIZE}"


def hpc70():
    """Server-step grids on a constellation half the size (s4: 6 planes of 10 satellites, 60 in all, with s1's orbit,
    classes per plane and data, which the partition spreads over half as many satellites): the third point of the
    scale study after s1 (120) and s3 (240, hpc52 and hpc53), with s3's configurations, tasks and grid. Validation,
    12 simulated hours, seed 42, steps 1 to 300. hpc71 tests at the selected steps."""
    runs, tunings = [], []
    for task in SCALE_TASKS:
        rows = task == "t3"
        for config, _ in SCALE_CONFIGS:
            labels = []
            for step in STEPS_LONG:
                runs.append(Run(run_label(task, config, head_rows=rows, server_lr=step, prefix="tune-", size=SMALL_SIZE), task, config,
                                hours=TUNE_HOURS, server_lr=step, head_rows=rows, scenario=SMALL))
                labels.append((step, runs[-1].label))
            tunings.append(Tuning(task, small_key(config, rows), tuple(labels)))
    notes = (f"星座 {SMALL}：6 个轨道面 × 每面 10 颗 = 60 颗（主实验 120 颗，hpc52/hpc53 是 240 颗），轨道高度、倾角、每面的星种和数据都和主实验相同，"
             "同样的训练数据分给一半的卫星。",
             "选服务器步长：验证集，12 个仿真小时，种子 42，步长 1 到 300。配置和任务同 240 颗的研究：我们的方法、只让强星训练、按节点混合"
             "（都用 HO-FL 的一阶规则和步长搜索）、理想中心化、地面服务器版 HO-FL 原版（1 个地面站）；RESISC45（分类头平均）、EuroSAT、HumAID。hpc71 用选出的步长测试。")
    return Session("hpc70", "一半大的星座（60 颗）：选服务器步长", tuple(runs), tuple(tunings), (), notes)


def hpc71(steps70, top70, seeds=SEEDS):
    """The test runs of hpc70's grids on the constellation of 60 satellites: test split, 24 simulated hours, ``seeds``,
    at the steps hpc70 selected (``steps70``: ``{(task, small_key): step}``; ``top70``: the largest step each grid
    tried); the in-orbit configurations evaluate the served average too. Where a selected step is the largest tried,
    one more grid run a step above it."""
    keys = [(task, small_key(config, task == "t3")) for task in SCALE_TASKS for config, _ in SCALE_CONFIGS]
    missing = sorted(key for key in keys if key not in steps70)
    if missing:
        raise KeyError(f"no selected server step for {missing}: give the root of hpc70")
    runs, tunings, edge = [], [], []
    for task in SCALE_TASKS:
        rows = task == "t3"
        for tuned, config in SCALE_CONFIGS:
            key = small_key(tuned, rows)
            for seed in seeds:
                runs.append(Run(run_label(task, config, head_rows=rows, seed=seed, size=SMALL_SIZE), task, config, seed=seed, eval_split="test",
                                head_rows=rows, server_lr=steps70[task, key], scenario=SMALL))
            if steps70[task, key] == top70[task, key]:
                step = NEXT_STEP[top70[task, key]]
                runs.append(Run(run_label(task, tuned, head_rows=rows, server_lr=step, prefix="tune-", size=SMALL_SIZE), task, tuned,
                                hours=TUNE_HOURS, server_lr=step, head_rows=rows, scenario=SMALL))
                tunings.append(Tuning(task, key, ((step, runs[-1].label),)))
                edge.append(f"{task} {key}: {top70[task, key]:g} -> {step:g}")
    notes = (f"星座 {SMALL}（60 颗），测试集，24 个仿真小时，种子 {seeds[0]} 到 {seeds[-1]}，用 hpc70 选出的步长；在轨的配置同时评估一个轨道周期的平均模型，地面服务器版只有服务器上的模型。",
             "选出的步长是试过的最大一档的配置，再往上试一档（验证集，12 个仿真小时，种子 42）：" + ("；".join(edge) if edge else "没有") + "。")
    return Session("hpc71", "一半大的星座（60 颗）：测试", tuple(runs), tuple(tunings), (), notes)


# --- hpc72: faster or slower on-board chips (2026-12-05, evening, exploratory) -----------------------------------------
CHIP_SPEEDS = (0.5, 3.0, 10.0)   # the GPU and inference-chip satellites compute this many times as fast (strong satellites unchanged)
# (configuration whose step the main comparison selected, configuration of the runs): the methods whose satellites of
# the two weaker classes train; the strong satellites alone and the ideal do not depend on those chips.
CHIP_CONFIGS = (("revised_all", "all_avg"), ("per_node_all", "per_node_all_avg"), ("static_all", "static_all_avg"))
CHIP_TASKS = ("t3", "t2", "t1")


def hpc72(steps):
    """What on-board compute buys (exploratory, changes a hardware assumption): the GPU satellites and the
    inference-chip satellites twice as slow, three times and ten times as fast (``slowdown`` 30 and 150 divided by
    the factor; the strong satellites, the power caps and the batteries unchanged). A faster chip finishes its
    participation sooner and with less energy, so more satellites make the deadline, and the orbit-aware cut can stay
    lower (more blocks by backpropagation). Our method, hybrid by node (its split by class does not move) and the
    static version (its cut does not move), all under HO-FL's rule with the search and the served average, at the
    steps of the main comparison (``steps``: ``{(task, model_key(config, rows)): step}``; no re-selection for a
    hardware, which a deployment could not do); RESISC45 with the head rule, EuroSAT, HumAID; test, a day, seeds 42 to
    46, paired with the main comparison's runs of the same configurations (factor 1)."""
    keys = [(task, model_key(tuned, task == "t3")) for task in CHIP_TASKS for tuned, _ in CHIP_CONFIGS]
    missing = sorted(key for key in keys if key not in steps)
    if missing:
        raise KeyError(f"no server step for {missing}: give the main comparison's steps")
    runs = [Run(run_label(task, config, head_rows=task == "t3", seed=seed, chip=speed), task, config, seed=seed, eval_split="test",
                head_rows=task == "t3", server_lr=steps[task, model_key(tuned, task == "t3")], chip_speed=speed)
            for task in CHIP_TASKS for tuned, config in CHIP_CONFIGS for speed in CHIP_SPEEDS for seed in SEEDS]
    notes = ("探索，改变硬件假设：GPU 卫星和推理芯片卫星的算力是原来的 0.5、3、10 倍（强星、功率上限、电池都不变）。算得快，一次参与就更早完成、更省电，"
             "能赶上截止时间的卫星更多，按轨道调整的分界也能更低（更多层用反向传播）。",
             "我们的方法、按节点混合（按星种分工，不会动）、静态版（分界不会动），都用 HO-FL 的一阶规则、步长搜索和一个轨道周期的平均模型；"
             "用主实验选出的步长（不为硬件重选）；RESISC45（分类头平均）、EuroSAT、HumAID；测试集，24 个仿真小时，种子 42 到 46，"
             "和主实验里同一配置的运行（算力 1 倍）按种子配对。只让强星训练和理想中心化不受这两类芯片影响，不用重跑。")
    return Session("hpc72", "星上算力变快或变慢", tuple(runs), (), (), notes)


# --- hpc73 and hpc74: weaker radios between satellites, less solar power (2026-12-05, evening, exploratory) ---------------
RADIO_GAINS = (15.0, 12.0, 10.0)   # dBi at each end (20 by default): about 2.7, 0.7 and 0.28 Mbit/s between in-plane neighbours
# The configurations whose updates travel over the radios of a plane: the strong satellites alone send from the plane's
# root over the laser ring (no radio hop) and the ideal exchanges nothing, so neither depends on the radios.
RADIO_CONFIGS = (("revised_all", "all_avg"), ("per_node_all", "per_node_all_avg"), ("static_all", "static_all_avg"),
                 ("ground_line", "ground_line_avg"))
SOLAR_SCALES, SOLAR_TASKS = (0.5,), ("t3", "t2")   # half the solar input: the GPU and inference-chip satellites run short by the afternoon


def hpc73(steps):
    """Weaker radios between the satellites of a plane (exploratory): the antenna gain of the inter-satellite radio at
    15, 12 and 10 dBi at each end instead of 20, which puts the rate between in-plane neighbours at about 2.7, 0.7 and
    0.28 Mbit/s instead of 20. A first-order update of the whole trainable state (1.2 MB on the vision tasks, 4.4 MB on
    HumAID) then takes seconds to minutes per hop, while the forward-only satellites send a few numbers; the
    orbit-aware cut moves up when a first-order update would miss the deadline. Our method, hybrid by node and the
    static version under HO-FL's rule with the search, and HO-FL on a ground server with our search (its satellites
    reach the station through the radios of their plane), all with the served average, at the steps of the main
    comparison (``steps``: ``{(task, model_key(config, rows)): step}``; no re-selection); RESISC45 with the head rule,
    EuroSAT, HumAID; test, a day, seeds 42 to 46, paired with the main comparison's runs (20 dBi). The strong
    satellites alone send from the plane's root over the laser ring and do not depend on the radios."""
    keys = [(task, model_key(tuned, task == "t3")) for task in CHIP_TASKS for tuned, _ in RADIO_CONFIGS]
    missing = sorted(key for key in keys if key not in steps)
    if missing:
        raise KeyError(f"no server step for {missing}: give the main comparison's steps")
    runs = [Run(run_label(task, config, head_rows=task == "t3", seed=seed, rf=gain), task, config, seed=seed, eval_split="test",
                head_rows=task == "t3", server_lr=steps[task, model_key(tuned, task == "t3")], rf_gain=gain)
            for task in CHIP_TASKS for tuned, config in RADIO_CONFIGS for gain in RADIO_GAINS for seed in SEEDS]
    notes = ("探索：同一轨道面内卫星之间的无线电变弱。天线增益每端从 20 dBi 降到 15、12、10 dBi，相邻卫星之间的速率从约 20 Mbit/s 降到约 2.7、0.7、0.28 Mbit/s；"
             "面间的激光链路不变。一阶更新（视觉任务 1.2 MB，HumAID 4.4 MB）每跳要几秒到几分钟，推理芯片卫星只发几个数；一阶更新赶不上截止时间时，按轨道调整的分界会往上移。",
             "我们的方法、按节点混合、静态版（HO-FL 的一阶规则和步长搜索）、地面服务器版 HO-FL 加我们的步长搜索（卫星经面内无线电接力到能看到地面站的卫星），"
             "都评估一个轨道周期的平均模型；用主实验选出的步长（不重选）；RESISC45（分类头平均）、EuroSAT、HumAID；测试集，24 个仿真小时，种子 42 到 46，"
             "和主实验（20 dBi）按种子配对。只让强星训练从面根经激光环发送、理想中心化不交换，都不受无线电影响，不用重跑。")
    return Session("hpc73", "面内无线电变弱", tuple(runs), (), (), notes)


def hpc74(steps):
    """Less solar power (exploratory): the solar input of every satellite at half its value. With the platform load
    unchanged, the GPU and inference-chip satellites then use more than they gain over an orbit and their batteries
    reach the floor in the afternoon. Our method, hybrid by node, the static version and HO-FL on a ground server with
    our search, served average, at the steps of the main comparison; RESISC45 with the head rule and EuroSAT; test, a
    day, seeds 42 to 46, paired with the main comparison. The strong satellites' power is not accounted and the
    ideal does not depend on it."""
    keys = [(task, model_key(tuned, task == "t3")) for task in SOLAR_TASKS for tuned, _ in RADIO_CONFIGS]
    missing = sorted(key for key in keys if key not in steps)
    if missing:
        raise KeyError(f"no server step for {missing}: give the main comparison's steps")
    runs = [Run(run_label(task, config, head_rows=task == "t3", seed=seed, solar=scale), task, config, seed=seed, eval_split="test",
                head_rows=task == "t3", server_lr=steps[task, model_key(tuned, task == "t3")], solar=scale)
            for task in SOLAR_TASKS for tuned, config in RADIO_CONFIGS for scale in SOLAR_SCALES for seed in SEEDS]
    notes = ("探索：太阳能输入减半（太阳能板小或者老化），平台负载不变：GPU 卫星和推理芯片卫星一个轨道周期里用的比充的多，下午电池会降到下限。",
             "我们的方法、按节点混合、静态版、地面服务器版 HO-FL 加我们的步长搜索，都评估平均模型；用主实验的步长；RESISC45（分类头平均）、EuroSAT；"
             "测试集，24 个仿真小时，种子 42 到 46，和主实验按种子配对。强星的电量不计、理想中心化不受影响。")
    return Session("hpc74", "太阳能减半", tuple(runs), (), (), notes)

# --- hpc75: the mix of hardware (2026-12-05, evening, exploratory) ----------------------------------------------------
GPU_COUNTS = (0, 2, 7, 9)   # GPU satellites per plane besides the root (4 by default, the main comparison)


def hpc75(steps):
    """The mix of hardware (exploratory, a question of constellation design): how many of a plane's nine satellites
    besides its root carry a GPU, the others an inference chip; 0, 2, 7 and 9 instead of 4 (CLASS_PATTERNS). Trace and
    partition stay those of the main comparison (every satellite holds the same amount of data whatever its class), so
    the runs pair with it by seed; the strong satellites alone and the ideal do not depend on the mix. Our method,
    hybrid by node and the static version under HO-FL's rule with the search and the served average, at the steps of
    the main comparison (``steps`` as for hpc72; no re-selection); RESISC45 with the head rule, EuroSAT, HumAID; test,
    a day, seeds 42 to 46. With nine GPU satellites nobody probes the step: our method applies the first-order mean
    at the server step without the extension, and the GPU satellites train the head."""
    keys = [(task, model_key(tuned, task == "t3")) for task in CHIP_TASKS for tuned, _ in CHIP_CONFIGS]
    missing = sorted(key for key in keys if key not in steps)
    if missing:
        raise KeyError(f"no server step for {missing}: give the main comparison's steps")
    runs = [Run(run_label(task, config, head_rows=task == "t3", seed=seed, gpus=gpus), task, config, seed=seed, eval_split="test",
                head_rows=task == "t3", server_lr=steps[task, model_key(tuned, task == "t3")], gpus=gpus)
            for task in CHIP_TASKS for tuned, config in CHIP_CONFIGS for gpus in GPU_COUNTS for seed in SEEDS]
    notes = ("探索，星座设计的问题：每个轨道面除了根上的强星，另外 9 颗里有几颗带 GPU、其余带推理芯片。主实验是 4 颗 GPU 卫星、5 颗推理芯片卫星，"
             "这里换成 0、2、7、9 颗 GPU 卫星（GPU 卫星在面内分散，到根的平均跳数和原来差不多）。轨道、数据划分都和主实验一样"
             "（不管哪类卫星，每颗持有的数据一样多），所以和主实验按种子配对；只让强星训练和理想中心化不受影响，不用重跑。",
             "我们的方法、按节点混合、静态版（HO-FL 的一阶规则、步长搜索、平均模型），用主实验选出的步长（不重选）；RESISC45（分类头平均）、EuroSAT、HumAID；"
             "测试集，24 个仿真小时，种子 42 到 46。9 颗都是 GPU 卫星时没有推理芯片卫星测步长，我们的方法就按设定的服务器步长走一阶平均，不延伸；分类头由 GPU 卫星训练。")
    return Session("hpc75", "每个轨道面里 GPU 卫星和推理芯片卫星的比例", tuple(runs), (), (), notes)


# --- hpc76: much slower on-board chips (2026-12-05, evening, exploratory) ----------------------------------------------
SLOW_CHIPS = (0.2, 0.1, 0.05)   # where a participation stops fitting in the round: HumAID's forward-only one takes 450,
                                # 900 and 1800 s in sunlight against a 480 s deadline (90 s at the default speed)


def hpc76(steps):
    """Where on-board compute starts to matter (exploratory, hpc72's follow-up): hpc72 found that from half to ten
    times the default speed not one participation changes (the deadline and the batteries never bind), so this
    session goes down to a fifth, a tenth and a twentieth of the default speed of the GPU and inference-chip
    satellites. HumAID's forward-only participation then takes 450, 900 and 1800 s in sunlight against the 480 s
    deadline, a GPU satellite's up to 1170 s in eclipse; the vision tasks reach the deadline only at a twentieth.
    The same configurations, steps, tasks and seeds as hpc72 (``steps`` as for hpc72)."""
    keys = [(task, model_key(tuned, task == "t3")) for task in CHIP_TASKS for tuned, _ in CHIP_CONFIGS]
    missing = sorted(key for key in keys if key not in steps)
    if missing:
        raise KeyError(f"no server step for {missing}: give the main comparison's steps")
    runs = [Run(run_label(task, config, head_rows=task == "t3", seed=seed, chip=speed), task, config, seed=seed, eval_split="test",
                head_rows=task == "t3", server_lr=steps[task, model_key(tuned, task == "t3")], chip_speed=speed)
            for task in CHIP_TASKS for tuned, config in CHIP_CONFIGS for speed in SLOW_CHIPS for seed in SEEDS]
    notes = ("探索，hpc72 的后续：算力从 0.5 倍到 10 倍，没有一次参与发生变化（截止时间和电量都没卡住），所以这里把 GPU 卫星和推理芯片卫星的算力降到原来的五分之一、"
             "十分之一、二十分之一，找算力从哪里开始起作用。HumAID 上推理芯片卫星一次参与在日照下要 450、900、1800 秒（截止时间 480 秒，原来 90 秒），"
             "GPU 卫星在地影里最长要 1170 秒；视觉任务要到二十分之一才碰到截止时间。",
             "配置、步长、任务、种子和 hpc72 相同。")
    return Session("hpc76", "星上算力慢很多", tuple(runs), (), (), notes)


# --- hpc77: every weaker assumption at once (2026-12-05, evening, exploratory) ---------------------------------------
HARSH = {"chip_speed": 0.5, "rf_gain": 12.0, "solar": 0.5}   # half the compute, 0.7 Mbit/s between in-plane neighbours, half the sun


def hpc77(steps):
    """A pessimistic satellite (exploratory): the weaker settings of hpc72, hpc73 and hpc74 at once: the GPU and
    inference-chip satellites at half their speed, the in-plane radios at 12 dBi per end (about 0.7 Mbit/s) and half
    the solar input. Each knob alone tests one assumption; together they test whether the effects compound, the
    case a deployment is more likely to meet. The configurations of hpc73 (our method, hybrid by node, the static
    version, HO-FL on a ground server with our search), the main comparison's steps (``steps`` as for hpc73);
    RESISC45 with the head rule, EuroSAT, HumAID; test, a day, seeds 42 to 46."""
    keys = [(task, model_key(tuned, task == "t3")) for task in CHIP_TASKS for tuned, _ in RADIO_CONFIGS]
    missing = sorted(key for key in keys if key not in steps)
    if missing:
        raise KeyError(f"no server step for {missing}: give the main comparison's steps")
    runs = [Run(run_label(task, config, head_rows=task == "t3", seed=seed, chip=HARSH["chip_speed"], rf=HARSH["rf_gain"], solar=HARSH["solar"]),
                task, config, seed=seed, eval_split="test", head_rows=task == "t3", server_lr=steps[task, model_key(tuned, task == "t3")], **HARSH)
            for task in CHIP_TASKS for tuned, config in RADIO_CONFIGS for seed in SEEDS]
    notes = ("探索：三个较弱的假设同时成立。GPU 卫星和推理芯片卫星的算力减半，面内无线电每端 12 dBi（相邻卫星约 0.7 Mbit/s），太阳能输入减半。"
             "每个旋钮单独试过（hpc72、hpc73、hpc74），这里看它们会不会叠加；部署时更可能碰到的是这种情况。",
             "配置和 hpc73 相同（我们的方法、按节点混合、静态版、地面服务器版 HO-FL 加我们的步长搜索），用主实验的步长；RESISC45（分类头平均）、EuroSAT、HumAID；"
             "测试集，24 个仿真小时，种子 42 到 46。")
    return Session("hpc77", "三个较弱的假设同时成立", tuple(runs), (), (), notes)


# --- hpc78: how alike the planes' data are (2026-12-05, evening, exploratory) -------------------------------------------
PLANE_MIXES = ("alike", "apart")   # SatConfig.plane_mix; the main comparison's partition lies between the two
# Every configuration whose result depends on the partition, the ideal included (its satellites hold the data); the
# static version is left out (it differs from our method in the cut, not in whose data enter).
MIX_CONFIGS = (("revised_all", "all_avg"), ("per_node_all", "per_node_all_avg"), ("backbone", "backbone_avg"), ("ideal", "ideal_avg"),
               ("ground_line", "ground_line_avg"))


def hpc78(steps):
    """How alike the planes' data are (exploratory): level one of the partition changed, level two kept. "alike":
    every plane holds the overall mix (HumAID: no main events; images: the class mix of all the data);
    "apart": the planes differ much more than in the main comparison (HumAID: a plane's examples all from its main
    events as far as they go; images: Dirichlet(0.1)). In a Walker constellation every plane passes over the whole
    Earth within a day, so "alike" is the case a reviewer will ask about; "apart" is the case of data tied to regions
    or times of day. A ground server receives only the planes in view of a station in a round, so the mix should
    matter most to it. Our method, hybrid by node, the strong satellites alone, the ideal, HO-FL on a ground server
    with our search (one station) and the closest competitor (three stations at our compute, hpc63), served average,
    at the steps of the main comparison (``steps``: ``{(task, key): step}`` with the keys of hpc72 and hpc63; no
    re-selection); RESISC45 with the head rule, EuroSAT, HumAID; test, a day, seeds 42 to 46."""
    keys = ([(task, model_key(tuned, task == "t3")) for task in CHIP_TASKS for tuned, _ in MIX_CONFIGS]
            + [(task, ground_matched_key(task == "t3")) for task in CHIP_TASKS])
    missing = sorted(key for key in keys if key not in steps)
    if missing:
        raise KeyError(f"no server step for {missing}: give the main comparison's steps")
    runs = [Run(run_label(task, config, head_rows=task == "t3", seed=seed, mix=mix), task, config, seed=seed, eval_split="test",
                head_rows=task == "t3", server_lr=steps[task, model_key(tuned, task == "t3")], plane_mix=mix)
            for task in CHIP_TASKS for tuned, config in MIX_CONFIGS for mix in PLANE_MIXES for seed in SEEDS]
    runs += [Run(run_label(task, "ground_line_avg", head_rows=task == "t3", seed=seed, gs3=True, local_steps=GROUND_MATCHED_STEPS, mix=mix), task,
                 "ground_line_avg", seed=seed, eval_split="test", head_rows=task == "t3", gs3=True, local_steps=GROUND_MATCHED_STEPS,
                 server_lr=steps[task, ground_matched_key(task == "t3")], plane_mix=mix)
             for task in CHIP_TASKS for mix in PLANE_MIXES for seed in SEEDS]
    notes = ("探索：各轨道面之间的数据有多不同（数据划分的第一层），面内的第二层不变。主实验里 HumAID 每面 70% 取自本面的事件、图像任务每面的类别先验取 Dirichlet(0.5)。"
             "这里换成两头：几乎一样（HumAID 不按事件分面，图像任务每面的类别比例和全部数据一样）和差异很大（HumAID 每面尽量全取自本面的事件，图像任务 Dirichlet(0.1)）。"
             "Walker 星座里每个轨道面一天内都会扫过整个地球，所以“几乎一样”是审稿人会问的情况；“差异很大”对应数据和地区或时段绑定的情况。"
             "地面服务器每轮只收得到看得见地面站的轨道面，所以这个旋钮应该对它影响最大。",
             "我们的方法、按节点混合、只让强星训练、理想中心化、地面服务器版 HO-FL 加我们的步长搜索（1 个地面站），以及离我们最近的对照"
             "（3 个地面站、每次 10 个本地步，计算和我们的方法一样多，hpc63），都评估平均模型；用主实验选出的步长（不重选）；"
             "RESISC45（分类头平均）、EuroSAT、HumAID；测试集，24 个仿真小时，种子 42 到 46。")
    return Session("hpc78", "各轨道面之间的数据有多不同", tuple(runs), (), (), notes)


# --- hpc79: the most the forward-only satellites' data could add on HumAID (2026-12-05, evening, exploratory) -----------
CONFIGS.update({
    "all_ztop_avg": ("m7", "line,ztop,orbit_avg", "修订后的方法（一阶部分除以全部参与者），推理芯片卫星反传最上面几层（改变硬件假设，探索；也评估一个轨道周期的平均模型）"),
})


def hpc79(steps):
    """The ceiling of the forward-only channel on HumAID (exploratory, changes a hardware assumption): our method with
    the forward-only satellites backpropagating the top blocks (``ztop``: 4 of Qwen2.5-1.5B's 28), at the main
    comparison's step of our method, so that their data reach the model with exact gradients. On HumAID these
    satellites train nothing today (the text task has no head) and only probe the step; no forward-only estimator of
    the top blocks can add more than exact gradients do, so the gap to the main comparison bounds what a better
    zeroth-order channel could give there. With ``ztop`` no satellite probes (every cut is below the depth), so its pair
    is the main comparison without the search (hpc43, ``all_nosearch_avg``: the probes are taken and nothing is
    applied); hpc10 and hpc17 measured the same on RESISC45. Test, a day, seeds 42 to 46. ``steps`` as for hpc72."""
    key = ("t1", model_key("revised_all", False))
    if key not in steps:
        raise KeyError(f"no server step for {key}: give the main comparison's steps")
    runs = [Run(run_label("t1", "all_ztop_avg", seed=seed), "t1", "all_ztop_avg", seed=seed, eval_split="test", server_lr=steps[key])
            for seed in SEEDS]
    notes = ("探索，改变了硬件假设：HumAID 上让推理芯片卫星反传最上面 4 层（Qwen2.5-1.5B 共 28 层），它们的数据就以精确梯度进入模型。"
             "主实验里这些卫星在 HumAID 上什么都不训（文本任务没有分类头），只测步长；任何只用前向的估计都不会比精确梯度给得更多，"
             "所以这组和主实验的差就是更好的零阶通道在 HumAID 上最多能带来的东西。",
             "这样设置时没有卫星测步长（所有分界都在最上面一层以下），所以和它配对的是主实验去掉步长搜索的运行（hpc43：照常测、不使用）；"
             "RESISC45 上的同一问题 hpc10、hpc17 已经回答过。用主实验选出的步长；测试集，24 个仿真小时，种子 42 到 46。")
    return Session("hpc79", "HumAID 上推理芯片卫星的数据最多能带来多少（反传最上面几层）", tuple(runs), (), (), notes)



# --- hpc80: the forward-only satellites choose the served model (2026-12-05, evening; prepared, not run) -----------------
CONFIGS.update({
    "all_pick_avg": ("m7", "line,orbit_avg,pick", "修订后的方法（一阶部分除以全部参与者），推理芯片卫星还用前向比较训练中的模型和平均模型、选对外用哪个"),
})


def hpc80(steps):
    """The forward-only satellites choose the served model (variant ``pick``): our method as in the main comparison,
    with the probers also measuring the served average on their probed batches; every replica serves the one of the
    two models with the lower pooled loss. Training differs from the main comparison only where the extra forward pass
    per batch changes a participation (deadline, battery), so each run is read twice: its picked model against its own
    served average (the same training), and against the main comparison's run of the same seed. The offline estimate
    (晚间总结 section 4.4, test loss as the measure) was +0.7 to +1.5 points of all-day mean. RESISC45 with the head
    rule, EuroSAT, HumAID; test, a day, seeds 42 to 46, the main comparison's steps (``steps`` as for hpc72)."""
    keys = [(task, model_key("revised_all", task == "t3")) for task in CHIP_TASKS]
    missing = sorted(key for key in keys if key not in steps)
    if missing:
        raise KeyError(f"no server step for {missing}: give the main comparison's steps")
    runs = [Run(run_label(task, "all_pick_avg", head_rows=task == "t3", seed=seed), task, "all_pick_avg", seed=seed, eval_split="test",
                head_rows=task == "t3", server_lr=steps[task, model_key("revised_all", task == "t3")])
            for task in CHIP_TASKS for seed in SEEDS]
    notes = ("推理芯片卫星选对外用哪个模型：测步长的推理芯片卫星在同样的批次上再算一次平均模型（一个轨道周期的平均）的损失，"
             "每个副本对外用两者里损失更低的那个；训练不读这个选择。每批多一次前向，只在它改变某次参与（截止时间、电量）时训练才和主实验不同。",
             "每次运行读两遍：选出的模型对它自己的平均模型（同一次训练），以及对主实验同种子的运行。离线估计（晚间总结 4.4，用测试损失代替）全天平均高 0.7 到 1.5 个点。"
             "RESISC45（分类头平均）、EuroSAT、HumAID；测试集，24 个仿真小时，种子 42 到 46，用主实验的步长。")
    return Session("hpc80", "推理芯片卫星选对外用哪个模型", tuple(runs), (), (), notes)

SESSIONS = {"hpc1": hpc1, "hpc2": hpc2, "hpc3": hpc3, "hpc4": hpc4, "hpc5": hpc5, "e3": e3, "hpc6": hpc6, "hpc7": hpc7, "hpc8": hpc8, "hpc9": hpc9,
            "e3r": e3r, "hpc10": hpc10, "hpc11": hpc11, "hpc12": hpc12, "hpc13": hpc13, "hpc14": hpc14, "hpc15": hpc15, "hpc16": hpc16,
            "hpc17": hpc17, "hpc18": hpc18, "hpc19": hpc19, "hpc20": hpc20, "hpc21": hpc21, "hpc22": hpc22, "hpc23": hpc23,
            "hpc24": hpc24, "hpc25": hpc25, "hpc26": hpc26, "hpc27": hpc27, "hpc28": hpc28, "hpc29": hpc29, "hpc30": hpc30, "hpc31": hpc31, "hpc32": hpc32, "hpc33": hpc33, "hpc34": hpc34,
            "hpc35": hpc35, "hpc36": hpc36, "hpc37": hpc37, "hpc38": hpc38, "hpc39": hpc39, "hpc40": hpc40, "hpc41": hpc41, "hpc42": hpc42, "hpc43": hpc43, "hpc44": hpc44, "hpc45": hpc45, "hpc46": hpc46, "hpc47": hpc47, "hpc48": hpc48, "hpc49": hpc49, "hpc50": hpc50, "hpc51": hpc51,
            "hpc52": hpc52, "hpc53": hpc53, "hpc54": hpc54, "hpc55": hpc55, "hpc56": hpc56, "hpc57": hpc57, "hpc58": hpc58,
            "hpc59": lambda steps52, top52: hpc53(steps52, top52, FRESH_SEEDS, "hpc59"), "hpc60": lambda steps54, top54: hpc55(steps54, top54, FRESH_SEEDS, "hpc60"), "hpc61": hpc61, "hpc62": hpc62, "hpc63": hpc63, "hpc64": hpc64, "hpc65": hpc65, "hpc66": hpc66, "hpc67": hpc67,
            "hpc68": hpc68, "hpc69": hpc69, "hpc70": hpc70, "hpc71": hpc71, "hpc72": hpc72, "hpc73": hpc73, "hpc74": hpc74, "hpc75": hpc75, "hpc76": hpc76, "hpc77": hpc77,
            "hpc78": hpc78, "hpc79": hpc79, "hpc80": hpc80}
