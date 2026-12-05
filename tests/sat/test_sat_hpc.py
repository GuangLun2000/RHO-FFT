"""The HPC launcher, its session lists and its report (experiments/sat/hpc/)."""
import importlib.util
import os
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from ho_fl.harness import tree_environment
from ho_fl.sat.config import SatConfig, parse_sat_config
from ho_fl.sat.methods import resolve

REPO = Path(__file__).resolve().parents[2]
HPC = REPO / "experiments" / "sat" / "hpc"


def load(name):
    spec = importlib.util.spec_from_file_location(f"sat_hpc_{name}", HPC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S, R, L, M = load("sessions"), load("report"), load("launch"), load("monitor")


def fake_steps():
    steps = {(task, config): 1.0 for task in ("t2", "t1") for config in S.GRID}
    steps.update({("t2", config + "+hr"): 3.0 for config in S.GRID})
    return steps


# --- the session lists -----------------------------------------------------------------------------------------------

def fake_steps5():
    keys = [("t2", "ground"), ("t2", "ground_fill"), ("t2", "ground+3gs"), ("t2", "neighbour"), ("t1", "ground"), ("t1", "neighbour")]
    return {**{key: 3.0 for key in keys}, **{("t3", config + rows): 10.0 for config in S.MAIN_T3 for rows in ("", "+hr")}}


def fake_steps51():
    """hpc51's inputs: the main comparison's steps by both rules (HumAID's step moved for three configurations) and the
    seed-42 steps of the original baselines."""
    t1 = ("revised_all", "per_node_all", "static_all", "backbone", "ideal")
    steps = {("t3", "revised_all+hr"): 30.0, ("t2", "revised_all"): 30.0, **{("t1", config): 100.0 for config in t1}}
    day = {("t1", config): 30.0 if config in ("revised_all", "per_node_all", "backbone") else 100.0 for config in t1}
    table_b = {S.table_b_key(task, config, rows, gs3): 30.0 for task, config, rows, gs3, _ in S.TABLE_B}
    return steps, day, table_b


def fake_steps50():
    """hpc50's inputs: hpc49's selections, two of them at the top of their grid."""
    built = S.hpc49()
    top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in built.tunings}
    steps = {key: (value if key in (("t3", "full+hr"), ("t2", "zo_flood+q8")) else 30.0) for key, value in top.items()}
    return steps, top


def fake_steps53():
    """hpc53's inputs: hpc52's selections, one of them at the top of its grid."""
    built = S.hpc52()
    top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in built.tunings}
    steps = {key: (value if key == ("t1", S.scale_key("ground", False)) else 30.0) for key, value in top.items()}
    return steps, top


def fake_steps65():
    """hpc65's inputs: hpc64's selections, HumAID at 10 local steps at the top of its grid."""
    built = S.hpc64()
    top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in built.tunings}
    return {key: (value if key == ("t1", "revised_all+e10") else 30.0) for key, value in top.items()}, top


def fake_steps_from(built, edge):
    """A test session's inputs from its grid session: every selection at 30, ``edge`` at the top of its grid."""
    top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in built.tunings}
    return {key: (value if key == edge else 30.0) for key, value in top.items()}, top


def fake_chip_steps():
    """hpc72's to hpc74's input: the main comparison's steps of the configurations whose weaker satellites train."""
    return {(task, S.model_key(tuned, task == "t3")): 30.0 for task in S.CHIP_TASKS for tuned, _ in S.CHIP_CONFIGS + S.RADIO_CONFIGS}


def fake_mix_steps():
    """hpc78's input: the main comparison's steps of its configurations and of the closest competitor (hpc63's key)."""
    return {**{(task, S.model_key(tuned, task == "t3")): 30.0 for task in S.CHIP_TASKS for tuned, _ in S.MIX_CONFIGS},
            **{(task, S.ground_matched_key(task == "t3")): 30.0 for task in S.CHIP_TASKS}}


def fake_steps63():
    """hpc63's inputs: hpc62's selections, RESISC45 at the top of its grid."""
    built = S.hpc62()
    top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in built.tunings}
    return {key: (value if key[0] == "t3" else 30.0) for key, value in top.items()}, top


def fake_steps58():
    """hpc58's inputs: hpc57's selections, HumAID at the top of its grid."""
    built = S.hpc57()
    top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in built.tunings}
    return {key: (value if key[0] == "t1" else 30.0) for key, value in top.items()}, top


def fake_steps55():
    """hpc55's inputs: hpc54's selections, zeroth-order flooding at the top of its grid."""
    built = S.hpc54()
    top = {(tuning.task, tuning.config): max(step for step, _ in tuning.labels) for tuning in built.tunings}
    return {key: (value if key == ("t4", "zo_flood") else 30.0) for key, value in top.items()}, top


@pytest.mark.parametrize("session", [S.hpc1(), S.hpc2(), S.hpc3(fake_steps()), S.hpc4(), S.hpc5(fake_steps5()), S.e3(3.0), S.hpc6(fake_steps()),
                                     S.hpc7(), S.hpc8(fake_steps5()), S.hpc9(fake_steps5()), S.e3r(30.0),
                                     S.hpc10({**fake_steps(), **fake_steps5()}), S.hpc11(fake_steps5()),
                                     S.hpc12({("t3", key): 3.0 for key in S.GROUND_T3}), S.hpc13(),
                                     S.hpc14({("t3", f"{config}+pib{pi:g}"): 3.0 for config in S.SCARCE_RETUNE for pi in S.SCARCE_TUNED}),
                                     S.hpc15(), S.hpc16({(task, "revised_trend" + rows): 3.0 for task in ("t1", "t2", "t3") for rows in ("", "+hr")}),
                                     S.hpc17(fake_steps5()), S.hpc18(fake_steps5()), S.hpc19(),
                                     S.hpc20({**{("t3", key): 3.0 for key in S.GROUND_REVISED_T3},
                                              **{("t2", f"{config}+pib{pi:g}"): 3.0 for config in S.SCARCE_RETUNE_T2 for pi in S.SCARCE_TUNED}}),
                                     S.hpc21(fake_steps5()), S.hpc22(),
                                     S.hpc23({**fake_steps5(), **{("t3", f"{config}+pib{pi:g}"): 3.0 for config in S.SCARCE_RETUNE for pi in S.SCARCE_TUNED}}),
                                     S.hpc24(), S.hpc25({**{(task, "revised_shrink"): 30.0 for task in ("t1", "t2", "t3")}, ("t3", "revised_shrink+hr"): 30.0,
                                                         ("t3", "ground_shrink+hr"): 10.0, ("t3", "ground_shrink+hr+3gs"): 30.0}),
                                     S.hpc26(), S.hpc27({**{(task, "revised_all"): 30.0 for task in ("t1", "t2", "t3")}, ("t3", "revised_all+hr"): 100.0,
                                                         ("t3", "ground_line+hr"): 30.0, ("t3", "ground_line+hr+3gs"): 30.0}), S.hpc28(),
                                     S.hpc29({(tuning.task, tuning.config): 30.0 for tuning in S.hpc28().tunings}),
                                     S.hpc30({(task, config + rows): 30.0 for task in ("t1", "t2", "t3") for rows in ("", "+hr")
                                              for config in ("ideal", "backbone", "per_node", "revised", "revised_all")}),
                                     S.hpc31({("t3", key): 30.0 for key in ("revised_all", "revised_all+hr", "per_node_all+hr", "static_all",
                                                                           "static_all+hr", "per_node_all+pib0.1", "per_node_all+pib0.05")}),
                                     S.hpc32({**{(task, key): 30.0 for task in ("t2", "t3") for key in ("revised_all", "revised_all+hr")},
                                              ("t3", "per_node_all+hr"): 100.0, ("t2", "per_node_all"): 30.0}),
                                     S.hpc33({("t3", "revised_all+hr"): 30.0, ("t2", "revised_all"): 30.0, ("t1", "revised_all"): 100.0,
                                              ("t3", "backbone+hr"): 10.0, ("t2", "backbone"): 10.0, ("t1", "backbone"): 10.0}),
                                     S.hpc34({(task, config): 30.0 for task in ("t1", "t2") for config in ("per_node_all", "static_all", "revised_all",
                                                                                                         "backbone", "ideal")}),
                                     S.hpc35({("t3", "revised_all+hr"): 30.0, ("t2", "revised_all"): 30.0, ("t1", "revised_all"): 100.0}),
                                     S.hpc36({("t3", config + "+hr"): 30.0 for config in ("revised_all", "per_node_all", "static_all", "backbone", "ideal")}),
                                     S.hpc37({(task, config + ("+hr" if task == "t3" else "")): 30.0 for task in ("t1", "t2", "t3")
                                              for config in ("revised_all", "per_node_all", "static_all", "backbone", "ideal")}),
                                     S.hpc38({(task, config): 100.0 for task in ("t1", "t3") for config in ("revised_all", "per_node_all", "static_all", "backbone", "ideal")},
                                             {(task, config): 30.0 for task in ("t1", "t3") for config in ("revised_all", "per_node_all", "static_all", "backbone", "ideal")}),
                                     S.hpc39({(task, config): 30.0 for task in ("t1", "t2") for config in ("per_node_all", "backbone", "ideal")}),
                                     S.hpc40({("t3", "revised_all+hr"): 30.0, ("t2", "revised_all"): 30.0, ("t1", "revised_all"): 100.0}),
                                     S.hpc41({("t3", "revised_all+hr"): 30.0, **{("t1", config): 30.0 for config in ("revised_all", "per_node_all",
                                                                                                                  "static_all", "backbone", "ideal")}}),
                                     S.hpc42({("t3", "revised_all+hr"): 30.0, ("t3", "ground_line+hr"): 30.0, ("t3", "ground_line+hr+3gs"): 30.0}),
                                     S.hpc43({("t2", "revised_all"): 30.0, ("t1", "revised_all"): 100.0, ("t3", "all_nosearch"): 30.0,
                                              ("t2", "all_nosearch"): 30.0, ("t1", "all_nosearch"): 100.0}),
                                     S.hpc44({(task, config + ("+hr" if task == "t3" else "")): 30.0 for task in ("t1", "t2", "t3")
                                              for config in ("revised_all", "per_node_all", "static_all", "backbone", "ideal")}),
                                     S.hpc45({("t2", "revised_all"): 30.0, ("t1", "revised_all"): 100.0}),
                                     S.hpc46({("t1", config): 100.0 for config in ("revised_all", "per_node_all", "static_all", "backbone", "ideal")},
                                             {("t1", config): 30.0 if config in ("revised_all", "per_node_all", "backbone") else 100.0
                                              for config in ("revised_all", "per_node_all", "static_all", "backbone", "ideal")}),
                                     S.hpc47({**{key: 100.0 for key in S.UPWARD}, ("t1", "ground+3gs"): 30.0, ("t2", "ground+3gs"): 30.0}),
                                     S.hpc48({key: 100.0 for key in S.UPWARD}, {("t3", "per_node_brief+hr"): 100.0, ("t1", "zo_flood"): 300.0,
                                                                                ("t1", "revised_all"): 100.0, ("t3", "per_node_all+hr"): 300.0}),
                                     S.hpc49(), S.hpc50(*fake_steps50()), S.hpc51(*fake_steps51()),
                                     S.hpc52(), S.hpc53(*fake_steps53()), S.hpc54(), S.hpc55(*fake_steps55()),
                                     S.hpc56(fake_steps51()[0]), S.hpc57(), S.hpc58(*fake_steps58()),
                                     S.SESSIONS["hpc59"](*fake_steps53()), S.SESSIONS["hpc60"](*fake_steps55()), S.hpc61(), S.hpc62(), S.hpc63(*fake_steps63()), S.hpc64(), S.hpc65(*fake_steps65()), S.hpc66(), S.hpc67({("t4", "all_avg"): 55.0, ("t4", "all_nosearch_avg"): 100.0}),
                                     S.hpc68(), S.hpc69(*fake_steps_from(S.hpc68(), ("t6", "ideal+hr"))), S.hpc70(),
                                     S.hpc71(*fake_steps_from(S.hpc70(), ("t2", S.small_key("ground", False)))), S.hpc72(fake_chip_steps()), S.hpc73(fake_chip_steps()), S.hpc74(fake_chip_steps()), S.hpc75(fake_chip_steps()), S.hpc76(fake_chip_steps()), S.hpc77(fake_chip_steps()), S.hpc78(fake_mix_steps()),
                                     S.hpc79(fake_chip_steps()), S.hpc80(fake_chip_steps())],
                         ids=["hpc1", "hpc2", "hpc3", "hpc4", "hpc5", "e3", "hpc6", "hpc7", "hpc8", "hpc9", "e3r", "hpc10", "hpc11", "hpc12",
                              "hpc13", "hpc14", "hpc15", "hpc16", "hpc17", "hpc18", "hpc19", "hpc20", "hpc21", "hpc22", "hpc23", "hpc24", "hpc25", "hpc26", "hpc27", "hpc28", "hpc29", "hpc30", "hpc31",
                              "hpc32", "hpc33", "hpc34", "hpc35", "hpc36", "hpc37", "hpc38", "hpc39", "hpc40", "hpc41", "hpc42", "hpc43", "hpc44", "hpc45", "hpc46", "hpc47", "hpc48", "hpc49", "hpc50", "hpc51",
                              "hpc52", "hpc53", "hpc54", "hpc55", "hpc56", "hpc57", "hpc58", "hpc59", "hpc60", "hpc61", "hpc62", "hpc63", "hpc64", "hpc65", "hpc66", "hpc67",
                              "hpc68", "hpc69", "hpc70", "hpc71", "hpc72", "hpc73", "hpc74", "hpc75", "hpc76", "hpc77", "hpc78", "hpc79", "hpc80"])
def test_sessions_are_well_formed(session):
    labels = [run.label for run in session.runs]
    assert len(labels) == len(set(labels))
    for run in session.runs:   # every configuration resolves (nothing is loaded)
        cfg = SatConfig(**run.fields()).resolve()
        assert (cfg.method, cfg.variant, cfg.server_lr) == (run.method, run.variant, run.server_lr)
        assert cfg.gs_sites == (S.GROUND_THREE if run.gs3 else ["cambridge"]) and (cfg.faults, cfg.protect) == (run.faults, run.protect)
        assert cfg.satellite_alpha == (run.satellite_alpha or 0.0)
        assert cfg.pi_ramp == (run.pi_ramp or 0.0) and cfg.served_periods == (run.served_periods or 1.0) and cfg.served_warm == run.served_warm
        assert run.expected_minutes() > 0 and run.describe().startswith(S.TASK_NAMES[run.task])
        assert cfg.scenario == (run.scenario or "s1") and cfg.E == (run.local_steps or 5)
        assert cfg.slowdown == {kind: slow / (run.chip_speed if run.chip_speed and kind != "B" else 1.0) for kind, slow in S.DEFAULT_SLOWDOWN.items()}
        assert cfg.rf_gain_dbi == (run.rf_gain or 20.0) and cfg.solar_scale == (run.solar or 1.0)
        assert cfg.plane_mix == run.plane_mix
    for tuning in session.tunings:
        steps = [step for step, _ in tuning.labels]   # a whole grid, or its continuation above the largest step (hpc47)
        assert (steps in (list(S.STEPS), list(S.STEPS_WIDE), list(S.STEPS_LONG), list(S.STEPS_ZO_LONG))
                or (steps == sorted(steps) and min(steps) > max(S.STEPS_WIDE))
                or (tuning.config.endswith("+fine") and steps == list(S.REFINED[tuning.config[:-5]]))   # hpc66, a diagnosis
                or (tuning.config == "all_nosearch" and steps == list(S.NOSEARCH_STEPS))
                or (tuning.config.endswith(f"+wu{S.WARMUP_H:g}") and steps == list(S.WARMUP_STEPS)))
        assert all(session.run(label).q == session.run(tuning.labels[0][1]).q for _, label in tuning.labels)
        assert all(label in labels for _, label in tuning.labels)
    for question in session.questions:
        assert question.pairs and all(a in labels and b in labels for a, b in question.pairs)
    for item in session.contrasts:
        assert item.pairs and all(a in labels and b in labels for _, a, b in item.pairs)
        assert all(session.run(a).seed == seed == session.run(b).seed for seed, a, b in item.pairs)
    assert S.DEFAULT_PI == SatConfig().pi and S.DEFAULT_SLOWDOWN == SatConfig().slowdown


def test_the_larger_constellation_is_a_switch_of_its_own():
    """s3 doubles the planes; s1's runs, labels, partition files and resources stay as they were."""
    assert S.run_label("t3", "all_avg", head_rows=True, seed=42) == "t3-all_avg-hr-s42"
    assert S.run_label("t3", "all_avg", head_rows=True, seed=42, size=240) == "t3-all_avg-hr-n240-s42"
    base, large = S.Run("x", "t2", "revised_all"), S.Run("x", "t2", "revised_all", scenario="s3")
    assert "scenario" not in base.fields() and large.fields()["scenario"] == "s3"
    assert base.resources() == ("trace", "task:t2", "partition:t2:base:42") and set(large.resources()).isdisjoint({"trace", "partition:t2:base:42"})
    assert large.expected_minutes() == 2 * base.expected_minutes() and base.group() != large.group()
    assert SatConfig(task="t2").manifest_path.name == "t2-base-s42.json"
    cfg = SatConfig(task="t2", scenario="s3").resolve()
    assert cfg.manifest_path.name == "t2-base-s3-s42.json" and cfg.satellites == 240 and cfg.trace_dir.name == "s3"
    with pytest.raises(ValueError):
        SatConfig(task="t2", scenario="s2").resolve()
    grids, tests = S.hpc52(), S.hpc53(*fake_steps53())
    assert all(run.scenario == "s3" and "-n240-" in run.label for run in grids.runs + tests.runs)
    assert sum(run.label.startswith("tune-") for run in tests.runs) == 1 and len(tests.runs) == 1 + 3 * 5 * 5
    fresh = S.SESSIONS["hpc59"](*fake_steps53())   # the same tests on seeds 47 to 51, without the grid run
    assert fresh.name == "hpc59" and len(fresh.runs) == 3 * 5 * 5 and {run.seed for run in fresh.runs} == set(S.FRESH_SEEDS)
    assert ({(run.task, run.config, run.server_lr) for run in fresh.runs}
            == {(run.task, run.config, run.server_lr) for run in tests.runs if not run.label.startswith("tune-")})


def test_the_local_steps_are_a_switch_of_their_own():
    """Fourteen local steps for the strong satellites alone: other runs, labels and groups stay as they were."""
    assert S.run_label("t2", "backbone_avg", seed=42) == "t2-backbone_avg-s42"
    assert S.run_label("t3", "backbone_avg", head_rows=True, seed=42, local_steps=14) == "t3-backbone_avg-hr-e14-s42"
    base, more = S.Run("x", "t2", "backbone_avg"), S.Run("x", "t2", "backbone_avg", local_steps=14)
    assert "E" not in base.fields() and more.fields()["E"] == 14 and SatConfig(**more.fields()).resolve().E == 14
    assert base.group() != more.group() and base.resources() == more.resources()
    grids, tests = S.hpc57(), S.hpc58(*fake_steps58())
    assert all(run.local_steps == 14 and "-e14-" in run.label for run in grids.runs + tests.runs)
    assert len(grids.runs) == 3 * len(S.STEPS_LONG) and len(tests.runs) == 3 * 5 + 1
    assert {run.config for run in tests.runs if not run.label.startswith("tune-")} == {"backbone_avg"}


def test_the_ground_server_at_our_compute_is_its_own_configuration():
    """Ten local steps for the ground server with three stations: grid and test runs carry them, nothing else changes."""
    grids, tests = S.hpc62(), S.hpc63(*fake_steps63())
    assert all(run.local_steps == 10 and run.gs3 and "-3gs-" in run.label and "-e10-" in run.label for run in grids.runs + tests.runs)
    assert len(grids.runs) == 3 * len(S.STEPS_LONG) and len(tests.runs) == 3 * 5 + 1
    assert {run.config for run in tests.runs if not run.label.startswith("tune-")} == {"ground_line_avg"}
    assert all(SatConfig(**run.fields()).resolve().E == 10 for run in tests.runs)
    assert {run.server_lr for run in tests.runs if run.task == "t3" and not run.label.startswith("tune-")} == {300.0}


def test_our_method_at_other_local_steps_keeps_everything_else():
    """2, 3 and 10 local steps for our method: grid and test runs carry them, the main comparison's runs are untouched."""
    grids, tests = S.hpc64(), S.hpc65(*fake_steps65())
    assert {run.local_steps for run in grids.runs + tests.runs} == set(S.LOCAL_STEP_LADDER)
    assert len(grids.runs) == 3 * 3 * len(S.STEPS_LONG) and len(tests.runs) == 3 * 3 * 5 + 1
    assert {run.config for run in tests.runs if not run.label.startswith("tune-")} == {"all_avg"}
    assert all(SatConfig(**run.fields()).resolve().E == run.local_steps for run in tests.runs)
    assert [run.server_lr for run in tests.runs if run.label.startswith("tune-")] == [S.NEXT_STEP[300.0]]
    assert "t1-all_avg-e10-s42" in {run.label for run in tests.runs} and "t3-all_avg-hr-e2-s46" in {run.label for run in tests.runs}


def test_the_larger_model_diagnosis_adds_only_new_runs():
    """hpc66 adds grid points hpc54 did not try and our method without the search's extension; hpc67 tests a mapping."""
    grids, old = S.hpc66(), S.hpc54()
    assert not {run.label for run in grids.runs} & {run.label for run in old.runs}
    assert all(run.eval_split != "test" and run.hours == S.TUNE_HOURS for run in grids.runs)
    assert len(grids.runs) == 2 * 4 + len(S.NOSEARCH_STEPS) + 2 * 4 * len(S.WARMUP_STEPS)
    warm = [run for run in grids.runs if run.warmup_h]
    assert {run.task for run in warm} == {"t1", "t4"} and all("-wu3-" in run.label for run in warm)
    assert all(SatConfig(**run.fields()).resolve().server_warmup_h == 3.0 for run in warm)
    nosearch = S.Run("x", "t4", "all_nosearch_avg")
    assert "zo_zeroed" in nosearch.fields()["variant"] and "orbit_avg" in nosearch.fields()["variant"]
    tests = S.hpc67({("t4", "all_avg"): 55.0, ("t4", "all_nosearch_avg"): 100.0})
    assert len(tests.runs) == 10 and {run.label for run in tests.runs} >= {"t4-all_avg-lr55-s42", "t4-all_nosearch_avg-lr100-s46"}
    warm = S.hpc67({("t4", "all_avg"): 55.0}, warm={("t4", "all_avg"): 100.0, ("t1", "per_node_all_avg"): 30.0})
    assert len(warm.runs) == 15 and {"t4-all_avg-lr55-s42", "t4-all_avg-wu3-lr100-s42", "t1-per_node_all_avg-wu3-lr30-s46"} <= {run.label for run in warm.runs}
    assert all((run.warmup_h == S.WARMUP_H) == ("-wu3-" in run.label) for run in warm.runs)


def test_the_server_step_warmup_is_off_by_default():
    """With server_warmup_h at 0 every round takes server_lr; with 3 hours the step grows over 18 rounds."""
    plain = SatConfig(task="t2", server_lr=30.0).resolve()
    assert plain.server_warmup_h == 0.0 and {plain.server_step(r) for r in range(144)} == {30.0}
    warm = SatConfig(task="t2", server_lr=30.0, server_warmup_h=3.0).resolve()
    assert abs(warm.server_step(0) - 30.0 / 18) < 1e-12 and warm.server_step(17) == 30.0 and warm.server_step(100) == 30.0
    assert "server_warmup_h" not in S.Run("x", "t2", "all_avg").fields()
    with pytest.raises(ValueError):
        SatConfig(task="t2", server_warmup_h=-1.0).resolve()


def test_the_report_names_every_part_of_a_group_key():
    """Only a part with a colon is a fault; local steps, another constellation or more directions are named as such."""
    for run in [S.Run("x", "t2", "backbone_avg", local_steps=14), S.Run("x", "t2", "all_avg", scenario="s3"),
                S.Run("x", "t2", "zo_flood", q=8), S.Run("x", "t2", "revised", faults="root:1", protect=False)]:
        name = R.config_name(run.group()[1])
        assert ("故障" in name) == bool(run.faults) and "+" not in name, name
    assert R.config_name("backbone_avg+e14").endswith("每次参与 14 个本地步（原来 5 个）")
    assert R.config_name("all_avg+s3").endswith("星座 s3（" + S.SCENARIO_WORDS["s3"] + "）")
    assert R.config_name("revised+laser:0.1+sa0.1").endswith("故障 laser:0.1（有保护），面内数据差异 α=0.1")


def test_the_larger_text_model_is_a_task_of_its_own():
    """t4 is T1 on SmolLM3-3B: the same data, prompts and client step, upstream HO-FL's cuts for that model."""
    from ho_fl.config import SPECS
    from ho_fl.sat.config import TASKS, TINY_TASKS
    t1, t4 = TASKS["t1"], TASKS["t4"]
    assert (t4.kind, t4.dataset, t4.lr, t4.max_length, t4.model) == (t1.kind, t1.dataset, t1.lr, t1.max_length, "smollm3")
    assert list(t4.ladder) == SPECS["smollm3"][3] + [SPECS["smollm3"][2]] == [9, 18, 27, 36] and "t4" in TINY_TASKS
    tests = S.hpc55(*fake_steps55())
    assert len(tests.runs) == 5 * 5 + 1 and all(run.task == "t4" for run in tests.runs)
    assert [run.server_lr for run in tests.runs if run.label.startswith("tune-")] == [3000.0]
    fresh = S.SESSIONS["hpc60"](*fake_steps55())
    assert fresh.name == "hpc60" and len(fresh.runs) == 5 * 5 and {run.seed for run in fresh.runs} == set(S.FRESH_SEEDS)


def test_the_invitation_scale_multiplies_every_class_up_to_one():
    assert SatConfig(**S.Run("x", "t3", "revised_all", pi_scale=2.0).fields()).resolve().pi == {"B": 1.0, "H": 0.25, "Z": 0.2}
    assert SatConfig(**S.Run("x", "t3", "revised_all", pi_scale=0.5, pi_b=0.1).fields()).resolve().pi == {"B": 0.05, "H": 0.0625, "Z": 0.05}
    assert "pi" not in S.Run("x", "t3", "revised_all").fields()
    assert S.Run("x", "t3", "revised_all", pi_scale=2.0).group() != S.Run("x", "t3", "revised_all").group()


def test_hpc1_asks_what_the_plan_says():
    session = S.hpc1()
    assert {(tuning.task, tuning.config) for tuning in session.tunings} == {(task, config) for task, configs in S.TUNED.items() for config in configs}
    tune = [run for run in session.runs if run.label.startswith("tune-")]
    assert all(run.hours == 12.0 and run.eval_split == "validation" and run.seed == 42 for run in tune)
    rest = [run for run in session.runs if run not in tune]
    assert all(run.task == "t2" and run.hours == 24.0 and run.server_lr == 1.0 for run in rest)
    assert {run.config for run in rest} >= {"revised_bprobe", "revised_fixed50", "revised_fixed90", "backbone_mom50", "backbone_mom90"}
    assert sum(run.zonly for run in rest) == 8 and sum(run.head_rows for run in rest) == 6
    with pytest.raises(KeyError):
        S.hpc3({})


# --- the selection of the server step ---------------------------------------------------------------------------------

def scored(**scores):
    """Results of a tuning group from ``lr1=0.8, lr30=None, ...``; a string is a status other than COMPLETED."""
    tuning = S.Tuning("t2", "backbone", tuple((step, f"lr{step:g}") for step in S.STEPS))
    results = {}
    for step in S.STEPS:
        value = scores.get(f"lr{step:g}")
        results[f"lr{step:g}"] = ({"status": value, "last3": None} if isinstance(value, str) else
                                  {"status": "COMPLETED" if value is not None else "NOT RUN", "last3": value})
    return R.select(tuning, results, "brief")


def test_server_step_is_selected_by_the_rule_of_the_brief():
    assert scored(lr1=0.80, lr3=0.85, lr10=0.83, lr30=0.90)[0] == 3.0        # 30 only counts when 10 is best
    assert scored(lr1=0.80, lr3=0.85, lr10=0.88, lr30=0.90)[:1] == (30.0,)
    best, _, note = scored(lr1=0.80, lr3=0.85, lr10=0.88, lr30=0.86)
    assert best == 10.0 and "不更好" in note
    best, _, note = scored(lr1=0.80, lr3=0.85, lr10=0.88)
    assert best == 10.0 and "没有完成" in note
    assert scored(lr1=0.85, lr3=0.85, lr10=0.80)[0] == 1.0                     # a tie goes to the smaller step
    assert scored(lr1=0.80, lr3="DIVERGED", lr10=0.82, lr30=0.95)[0] == 30.0   # a diverged run takes no part
    assert scored(lr1="FAILED", lr3="DIVERGED")[0] is None


# --- the report -------------------------------------------------------------------------------------------------------

def write_run(root, label, accuracies, status="COMPLETED", held_out=None, classes=("A", "B")):
    path = Path(root) / "runs" / label
    path.mkdir(parents=True)
    rows = []
    for index, accuracy in enumerate(accuracies):
        row = {"round": 6 * index, "sim_hours": float(index), "accuracy": accuracy, "macro_f1": accuracy - 0.05, "final": False,
               "groups": [{"per_class_accuracy": [accuracy + 0.1, accuracy - 0.2]}]}
        if held_out is not None:
            row["held_out_accuracy"] = held_out
        rows.append(row)
    (path / "eval.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (path / "summary.json").write_text(json.dumps({"status": status, "wall_s_per_round": 1.25}))
    (path / "run_meta.json").write_text(json.dumps({"status": status, "wall_s": 180.0}))
    (path / "config.json").write_text(json.dumps({"classes": list(classes), "land_source": "global_land_mask",
                                                  "trace_sha256": R.EXPECTED["trace_sha256"]["global_land_mask"],
                                                  "partition_sha256": R.EXPECTED["partition_sha256"]["t2-base-s42"]}))


def test_report_reads_run_directories_and_says_what_did_not_run(tmp_path):
    runs = (S.Run("a", "t2", "revised"), S.Run("b", "t2", "backbone"), S.Run("c", "t2", "ideal"),
            S.Run("lr1", "t2", "backbone", server_lr=1.0), S.Run("lr3", "t2", "backbone", server_lr=3.0))
    session = S.Session("test", "测试", runs, (S.Tuning("t2", "backbone", ((1.0, "lr1"), (3.0, "lr3"))),),
                        (S.Question("a 比 b 好吗？", (("a", "b"), ("a", "c"))),))
    write_run(tmp_path, "a", [0.1, 0.5, 0.92, 0.95, 0.96])
    write_run(tmp_path, "b", [0.1, 0.4, 0.70, 0.78, 0.80])
    write_run(tmp_path, "lr1", [0.1, 0.5, 0.60, 0.70])
    write_run(tmp_path, "lr3", [0.1, 0.5, 0.80, 0.85])
    data = R.collect(session, tmp_path)
    a = data["runs"]["a"]
    assert a["final"] == 0.96 and a["last3"] == pytest.approx((0.92 + 0.95 + 0.96) / 3) and a["reach"] == {0.8: 2.0, 0.9: 2.0, 0.95: 3.0}
    assert a["worst"] == (pytest.approx(0.76), "B") and a["inputs"] == {"trace": True, "partition": True}
    assert data["runs"]["c"]["status"] == "NOT RUN" and data["tunings"][0]["selected"] == 3.0
    text = R.render(data)
    assert "修订后的方法 94.3% 对 只让强星训练 76.0%" in text and "+18.3 个点" in text
    assert "`a` 对 `c`：未运行（c 没有结果）" in text and "## 6 没有运行的" in text and "`c`" in text.split("## 6 没有运行的")[1]
    assert "| EuroSAT | 只让强星训练 | 60.0 | 71.7 |" in text and "4 次运行记录了轨迹和划分的哈希：4 次" in text


# --- the launcher -----------------------------------------------------------------------------------------------------

def test_resources_let_one_run_create_a_shared_file_first():
    first, same, other = S.Run("x", "t2", "backbone"), S.Run("y", "t2", "revised"), S.Run("z", "t2", "revised", zonly=True)
    resources = L.Resources()
    assert resources.free(first)
    resources.take(first)
    assert not resources.free(same) and not resources.free(other)   # the trace is still being made
    resources.created(first)
    assert resources.free(same) and resources.free(other)
    resources.take(other)
    assert not resources.free(S.Run("w", "t2", "ideal", zonly=True)) and resources.free(S.Run("v", "t2", "ideal"))
    resources.release("z")
    assert resources.free(S.Run("w", "t2", "ideal", zonly=True))
    # A run longer than a simulated day builds a longer trace of its own: the day's trace being ready does not free it.
    long, longer = S.Run("l", "t2", "revised", hours=48.0), S.Run("m", "t2", "ideal", hours=48.0)
    assert resources.free(long) and long.resources()[0] == "trace:48h"
    resources.take(long)
    assert not resources.free(longer) and resources.free(S.Run("d", "t2", "ideal"))


def test_the_launcher_plans_without_importing_torch():
    """The launcher's own process plans the session and checks every configuration without torch (its import
    takes minutes on the project storage); only the workers import it."""
    code = ("import sys; sys.path[:0] = [%r, %r]; import launch as L, sessions as S; from ho_fl.sat.config import parse_sat_config; "
            "run = S.hpc1().runs[0]; L.existing_resources(run, parse_sat_config(L.argv_for(run, '/tmp/x', {'cache_dir': '/tmp/c', 'device': 'cpu'}))); "
            "print('torch' in sys.modules)") % (str(HPC), str(REPO))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert done.stdout.strip() == "False", done.stderr[-2000:]
    from ho_fl.sat.datasets import data_dir
    assert data_dir("/c", "humaid", True) == Path("/c/sat/data/humaid-tiny")


def test_arguments_reach_the_configuration_unchanged(tmp_path):
    run = S.Run("p", "t2", "revised_fixed90", seed=43, hours=12.0, server_lr=3.0, zonly=True, head_rows=True, pi_b=0.1)
    cfg = parse_sat_config(L.argv_for(run, tmp_path / "out", {"cache_dir": str(tmp_path), "device": "cpu"}))
    assert (cfg.method, cfg.variant, cfg.seed, cfg.hours, cfg.server_lr, cfg.pi["B"], cfg.pi["H"], cfg.output) == \
        ("m7", "zonly,fo_mean,line,mom90,head_rows", 43, 12.0, 3.0, 0.1, 0.125, str(tmp_path / "out"))


def test_launcher_runs_in_process_what_the_command_line_runs(tmp_path):
    """Four tiny runs on two CPU workers (two runs each), then the same runs from the command line: bit for bit the
    same final parameters. Launched again, the completed runs are reused and an interrupted one is started again."""
    runs = (S.Run("t2-a", "t2", "revised", hours=0.5), S.Run("t2-b", "t2", "backbone_mom90", hours=0.5),
            S.Run("t2z-c", "t2", "ideal", hours=0.5, zonly=True, head_rows=True), S.Run("t1-d", "t1", "revised", hours=0.5))
    session = S.Session("tiny", "tiny", runs)
    root = tmp_path / "session"
    args = Namespace(root=root, cache_dir=tmp_path / "cache", device="cpu", gpus=1, per_gpu=2, threads=2, only=None, tiny=True)
    assert L.launch(args, session) == 0
    record = json.loads((root / "session.json").read_text())
    assert record["finished_at"] and set(record["runs"]) == {run.label for run in runs} and record["running"] == {}
    assert [item["label"] for item in record["plan"]] == [run.label for run in runs] and record["plan"][0]["rounds"] == 3
    assert all(item["status"] == "COMPLETED" for item in record["runs"].values()) and len(record["workers"]) == 2
    assert {item["worker"] for item in record["runs"].values()} <= {0, 1}   # four runs on two workers: some ran after another
    for run in runs:
        meta = json.loads((root / "runs" / run.label / "run_meta.json").read_text())
        argv = meta["command"][4:]
        argv[argv.index("--output") + 1] = str(tmp_path / "cli" / run.label)
        done = subprocess.run([sys.executable, "-m", "ho_fl.sat.cli", "train", *argv], cwd=REPO, env={**tree_environment(REPO), "OMP_NUM_THREADS": "2"},
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        here = json.loads((root / "runs" / run.label / "summary.json").read_text())
        there = json.loads((tmp_path / "cli" / run.label / "summary.json").read_text())
        assert here["final_parameter_sha256"] == there["final_parameter_sha256"], run.label
    # The shared files now exist, so a later launch need not wait for any run to create them.
    for run in runs:
        meta = json.loads((root / "runs" / run.label / "run_meta.json").read_text())
        assert L.existing_resources(run, parse_sat_config(meta["command"][4:])) == set(run.resources())
    # Again: nothing to do but the run whose directory looks interrupted, which is moved aside and run again.
    (root / "runs" / "t2-a" / "summary.json").unlink()
    assert L.launch(args, session) == 0
    record = json.loads((root / "session.json").read_text())
    assert sorted(record["reused"]) == ["t1-d", "t2-b", "t2z-c"] and list(record["runs"]) == ["t2-a"] and len(record["stale"]) == 1
    text = L.write_report(session, root)
    assert "运行 4/4 完成" in text and (root / "report.md").exists()


def test_hpc1_repeats_the_whole_study_of_december_4(tmp_path):
    session = S.hpc1()
    olds = [old for old, _ in session.previous]
    assert len(olds) == len(set(olds)) == 11
    for old, label in session.previous:   # the same settings as the study: one day, server step 1, seed 42, validation
        run = session.run(label)
        assert (run.task, run.hours, run.server_lr, run.seed, run.eval_split, run.head_rows) == ("t2", 24.0, 1.0, 42, "validation", False)
        assert run.zonly == old.startswith("t2z")
    # The report puts each repeat next to its earlier run.
    previous = tmp_path / "previous"
    write_run(previous / "x", "unused", [0.1])   # a stray directory does not matter
    for name, values in (("t2-m2", [0.1, 0.5, 0.8]), ("t2-m7-line", [0.1, 0.6, 0.96])):
        write_run(previous, name, values)
        (previous / "runs" / name).rename(previous / "runs" / (name + ".tmp"))
        (previous / "study").mkdir(exist_ok=True)
        (previous / "runs" / (name + ".tmp")).rename(previous / "study" / name)
    write_run(tmp_path / "now", "t2-backbone", [0.1, 0.5, 0.8])
    write_run(tmp_path / "now", "t2-revised", [0.1, 0.6, 0.95])
    data = R.collect(session, tmp_path / "now", previous)
    rows = {row["label"]: row for row in data["previous"]}
    assert rows["t2-backbone"]["largest"] == 0.0 and rows["t2-revised"]["largest"] == pytest.approx(0.01)
    assert rows["t2-full"]["now"] is None and rows["t2-full"]["then"] is None
    text = R.render(data)
    assert "## 0 与 12 月 4 日的运行对齐" in text and "| `t2-m7-line` | `t2-revised` | 96.00 | 95.00 |" in text


def test_monitor_shows_how_far_a_session_is(tmp_path):
    """A session of four runs: one completed, one running on GPU 2 at round 30 of 144, one failed, one waiting."""
    plan = [{"label": label, "task": "t2", "rounds": 144, "expected_minutes": 4.0, "what": label} for label in ("a", "b", "c", "d")]
    record = {"session": "hpc1", "title": "测试", "started_at": "2026-12-05T10:00:00+00:00", "finished_at": None, "slots": 24,
              "workers": {str(i): {} for i in range(24)}, "plan": plan, "running": {"b": {"gpu": 2, "worker": 10}},
              "runs": {"a": {"status": "COMPLETED", "finished_at": "2026-12-05T10:05:00+00:00", "wall_s": 240.0},
                       "c": {"status": "FAILED", "finished_at": "2026-12-05T10:06:00+00:00", "wall_s": 10.0}}}
    (tmp_path / "session.json").write_text(json.dumps(record))
    for label, status in (("a", {"status": "COMPLETED", "last_completed_round": 144}), ("b", {"status": "RUNNING", "last_completed_round": 30})):
        (tmp_path / "runs" / label).mkdir(parents=True)
        (tmp_path / "runs" / label / "status.json").write_text(json.dumps(status))
    (tmp_path / "runs" / "a" / "summary.json").write_text(json.dumps({"status": "COMPLETED", "last_evaluation": {"accuracy": 0.962}}))
    loaded, rows, fraction = M.progress(tmp_path)
    states = {row["label"]: row["state"] for row in rows}
    assert states == {"a": "COMPLETED", "b": "RUNNING", "c": "FAILED", "d": "WAITING"}
    assert fraction == pytest.approx((1 + 30 / 144 + 1 + 0) / 4)   # a failed run counts as work that is over
    text = M.screen(Namespace(job="42", last=6), loaded, rows, fraction, {"state": "RUNNING", "elapsed": "10:00", "limit": "3:00:00", "node": "gpu-u-53"})
    assert "作业 42：运行中 · 节点 gpu-u-53" in text and "1/4 完成 · 1 在跑 · 1 等待 · 1 失败" in text
    assert "GPU 2: b 30/144" in text and "验证准确率 96.20%" in text and "失败的（日志在 logs/<运行>.log）：c" in text
    assert "还没有 session.json" in M.screen(Namespace(job=None, last=6), {}, [], 0.0, None)


def test_staging_copies_trees_with_their_links(tmp_path):
    stage = load("stage")
    source = tmp_path / "env"
    (source / "lib" / "pkg").mkdir(parents=True)
    (source / "lib" / "pkg" / "big.so").write_bytes(b"x" * 100000)
    (source / "lib" / "pkg" / "a.py").write_text("print(1)\n")
    (source / "bin").mkdir()
    (source / "bin" / "python").symlink_to("/usr/bin/python3")        # an absolute link stays as it is
    (source / "lib" / "alias").symlink_to("pkg", target_is_directory=True)   # a link to a directory is not followed
    (source / "empty").mkdir()
    total, _ = stage.stage([(str(source), str(tmp_path / "staged"))], threads=4, say=lambda text: None)
    staged = tmp_path / "staged"
    assert total == 100000 + 9 and (staged / "lib" / "pkg" / "big.so").read_bytes() == b"x" * 100000
    assert os.readlink(staged / "bin" / "python") == "/usr/bin/python3" and os.readlink(staged / "lib" / "alias") == "pkg"
    assert (staged / "empty").is_dir() and (staged / "lib" / "pkg" / "a.py").read_text() == "print(1)\n"


def test_the_step_rule_goes_on_upwards_while_the_largest_step_is_best():
    tuning = S.Tuning("t2", "backbone", tuple((step, f"s{step:g}") for step in S.STEPS_WIDE))

    def pick(*scores, rule="brief"):
        results = {f"s{step:g}": {"status": "COMPLETED", "last3": score} for step, score in zip(S.STEPS_WIDE, scores)}
        return R.select(tuning, results, rule)[0]
    assert pick(0.7, 0.8, 0.9, 0.95, 0.97) == 100.0
    assert pick(0.7, 0.8, 0.9, 0.95, 0.94) == 30.0
    assert pick(0.7, 0.8, 0.9, 0.85, 0.99) == 10.0    # 30 is not better than 10: 100 is never looked at
    assert pick(0.7, 0.9, 0.8, 0.99, 0.99) == 3.0     # 10 is not best: neither 30 nor 100 count
    # The rule used since every configuration runs the whole grid: the best of the grid, ties to the smaller step.
    assert pick(0.7, 0.9, 0.8, 0.99, 0.99, rule="grid") == 30.0 and pick(0.7, 0.8, 0.9, 0.95, 0.97, rule="grid") == 100.0


def test_paired_contrasts_and_seed_summaries(tmp_path):
    runs = tuple(S.Run(f"{config}-s{seed}", "t2", config, seed=seed, eval_split="test") for config in ("revised", "backbone", "ideal") for seed in (42, 43, 44))
    item = S.Contrast("revised vs backbone", tuple((seed, f"revised-s{seed}", f"backbone-s{seed}") for seed in (42, 43, 44)))
    session = S.Session("test", "测试", runs, contrasts=(item,))
    for seed, offset in ((42, 0.0), (43, 0.01), (44, 0.02)):
        write_run(tmp_path, f"revised-s{seed}", [0.1, 0.6, 0.90 + offset])
        write_run(tmp_path, f"backbone-s{seed}", [0.1, 0.5, 0.80 + offset / 2])
        write_run(tmp_path, f"ideal-s{seed}", [0.1, 0.7, 0.95])
    data = R.collect(session, tmp_path)
    result = data["contrasts"][0]
    assert result["n"] == 3 and result["holds"] and result["mean"] == pytest.approx(0.105) and not result["reversed"]
    row = next(row for row in data["groups"] if row["config"] == "revised")
    assert row["final"]["mean"] == pytest.approx(0.91) and row["target"] == pytest.approx(0.9025) and row["to_target"]["mean"] == pytest.approx(2.0)
    assert row["not_reached"] == 1   # seed 42 ends at 0.90, below 95% of the ideal's 0.95
    text = R.render(data)
    assert "### 2.3 配对比较" in text and "成立" in text and "### 2.2 多个种子的汇总" in text


def test_shard_records_are_merged(tmp_path):
    for index, (label, end) in enumerate((("a", "2026-12-05T01:10:00+00:00"), ("b", None))):
        (tmp_path / f"session.{index}of2.json").write_text(json.dumps({
            "session": "x", "gpus": 8, "per_gpu": 3, "started_at": f"2026-12-05T01:0{index}:00+00:00", "finished_at": end, "wall_s": 600.0 if end else None,
            "runs": {label: {"status": "COMPLETED"}}, "plan": [{"label": label}], "running": {}, "workers": {"0": {}}, "tails": {}}))
    merged = R.launch_record(tmp_path)
    assert merged["gpus"] == 16 and merged["started_at"].startswith("2026-12-05T01:00") and merged["finished_at"] is None
    assert set(merged["runs"]) == {"a", "b"} and len(merged["plan"]) == 2 and len(merged["workers"]) == 2
    (tmp_path / "session.1of2.json").unlink()   # the second shard's node is still starting: the session has not ended
    alone = R.launch_record(tmp_path)
    assert alone["finished_at"] is None and alone["wall_s"] is None and set(alone["runs"]) == {"a"} and alone["gpus"] == 8


def test_shards_split_the_runs_by_expected_work():
    runs = list(S.hpc2().runs)
    parts = [L.shard_runs(runs, index, 3) for index in range(3)]
    assert sorted(run.label for part in parts for run in part) == sorted(run.label for run in runs)   # every run in exactly one shard
    loads = [sum(run.expected_minutes() for run in part) for part in parts]
    assert max(loads) - min(loads) <= max(run.expected_minutes() for run in runs)
    assert [run.label for run in L.shard_runs(runs, 1, 3)] == [run.label for run in parts[1]]       # the same split every time
    assert L.parse_shard("2/3") == (2, 3) and L.parse_shard(None) is None
    with pytest.raises(SystemExit):
        L.parse_shard("3/3")


def test_the_larger_models_are_tasks_of_their_own():
    """t5 is T1 on Qwen2.5-3B (T4's depth and cuts), t6 is T3 on ViT-L/16 (cuts at the same quarters of the depth); the
    loader of the extra text models is upstream's ``load_model`` with another table."""
    from ho_fl.sat.config import NOMINAL_PARAMETERS, SOURCES, TASKS, TINY_TASKS, VISION_MODELS
    from ho_fl.sat.models import EXTRA_TEXT_MODELS
    t1, t3, t4, t5, t6 = (TASKS[key] for key in ("t1", "t3", "t4", "t5", "t6"))
    assert (t5.kind, t5.dataset, t5.lr, t5.max_length, t5.ladder, t5.t_fwd) == (t1.kind, t1.dataset, t1.lr, t1.max_length, t4.ladder, t4.t_fwd)
    assert EXTRA_TEXT_MODELS[t5.model][2:4] == (36, [9, 18, 27]) and t5.model not in ("qwen", "smollm3")
    assert (t6.kind, t6.dataset, t6.lr) == (t3.kind, t3.dataset, t3.lr) and t6.ladder == (6, 12, 18, 24) and t6.model in VISION_MODELS
    assert SOURCES[t6.model][0].startswith("google/vit-large") and {"t5", "t6"} <= set(TINY_TASKS) and {"t5", "t6"} <= set(NOMINAL_PARAMETERS)
    grids = S.hpc68()
    t7 = TASKS["t7"]
    assert (t7.kind, t7.dataset, t7.lr, t7.max_length) == (t1.kind, t1.dataset, t1.lr, t1.max_length) and EXTRA_TEXT_MODELS[t7.model][2] == 24
    assert len(grids.runs) == 3 * 4 * len(S.STEPS_LONG) and all(run.head_rows == (run.task == "t6") for run in grids.runs)
    tests = S.hpc69(*fake_steps_from(grids, ("t6", "ideal+hr")))
    assert len(tests.runs) == 3 * 4 * 5 + 1 and [run.label for run in tests.runs if run.label.startswith("tune-")] == ["tune-t6-ideal-hr-lr1000"]


def test_the_extra_text_loader_matches_upstream(tmp_path, monkeypatch):
    """``load_extra_model`` on upstream's tiny OPT gives the same parameters, wrapper type and verbalizer tokens as
    upstream's ``load_model``."""
    import dataclasses

    import torch

    from ho_fl.config import SPECS
    from ho_fl.model import load_model
    from ho_fl.sat import models
    from ho_fl.sat.datasets import verbalizers
    from ho_fl.sat.testing import build_tiny_assets
    from ho_fl.split import OPTPartition
    fields = build_tiny_assets(tmp_path)["t1"]
    cfg = SatConfig(**fields).resolve().train_config(verbalizers=verbalizers(6))
    monkeypatch.setitem(models.EXTRA_TEXT_MODELS, "opt_copy", (*SPECS["opt"], OPTPartition))
    upstream = load_model(cfg)
    extra = models.load_extra_model(dataclasses.replace(cfg, model="opt_copy"))
    assert list(upstream[2]) == list(extra[2]) and all(torch.equal(upstream[2][name], extra[2][name]) for name in upstream[2])
    assert type(upstream[1]) is type(extra[1]) and torch.equal(upstream[4], extra[4])


def test_the_chip_speed_and_the_small_constellation_are_switches_of_their_own():
    """Without chip_speed a run keeps config.CLASS_SPECS; with it the GPU and inference-chip satellites are faster or
    slower and the strong satellites are not. s4 halves s1's planes with its own partition files and resources."""
    base, fast = S.Run("x", "t2", "all_avg"), S.Run("x", "t2", "all_avg", chip_speed=10.0)
    assert "slowdown" not in base.fields() and SatConfig(**fast.fields()).resolve().slowdown == {"B": 1.0, "H": 3.0, "Z": 15.0}
    assert base.group() != fast.group() and fast.group()[1] == "all_avg+chip10"
    assert R.config_name("all_avg+chip10").endswith("GPU 卫星和推理芯片卫星的算力 ×10")
    assert S.run_label("t3", "all_avg", head_rows=True, seed=42, chip=0.5) == "t3-all_avg-hr-chip0.5-s42"
    chips = S.hpc72(fake_chip_steps())
    assert len(chips.runs) == 3 * 3 * len(S.CHIP_SPEEDS) * 5 and {run.chip_speed for run in chips.runs} == set(S.CHIP_SPEEDS)
    cfg = SatConfig(task="t2", scenario="s4").resolve()
    assert cfg.satellites == 60 and cfg.manifest_path.name == "t2-base-s4-s42.json" and cfg.trace_dir.name == "s4"
    small = S.Run("x", "t2", "all_avg", scenario="s4")
    assert set(small.resources()) - {"task:t2"} == {"trace:s4", "partition:t2:base:42:s4"} and small.expected_minutes() == 0.5 * base.expected_minutes()
    grids = S.hpc70()
    assert all(run.scenario == "s4" and "-n60-" in run.label for run in grids.runs) and len(grids.runs) == 3 * 5 * len(S.STEPS_LONG)
    assert R.config_name("all_avg+s4").endswith("星座 s4（" + S.SCENARIO_WORDS["s4"] + "）")


def test_the_radio_gain_and_the_solar_input_are_switches_of_their_own():
    """Without them a run keeps SatConfig's 20 dBi and config.CLASS_SPECS's solar input; the batteries take the scale."""
    from ho_fl.sat.energy import Batteries
    from ho_fl.sat.roles import Roles
    base, radio, solar = S.Run("x", "t2", "all_avg"), S.Run("x", "t2", "all_avg", rf_gain=10.0), S.Run("x", "t2", "all_avg", solar=0.5)
    assert "rf_gain_dbi" not in base.fields() and "solar_scale" not in base.fields() and SatConfig().resolve().solar_scale == 1.0
    assert SatConfig(**radio.fields()).resolve().rf_gain_dbi == 10.0 and SatConfig(**solar.fields()).resolve().solar_scale == 0.5
    assert radio.group()[1] == "all_avg+rf10" and solar.group()[1] == "all_avg+solar0.5"
    assert R.config_name("all_avg+rf10").endswith("星间无线电天线增益每端 10 dBi") and R.config_name("all_avg+solar0.5").endswith("太阳能输入 ×0.5")
    roles = Roles(12, 10)
    plain, half = Batteries(roles), Batteries(roles, 0.5)
    assert (half.solar_w == 0.5 * plain.solar_w).all() and (half.capacity == plain.capacity).all() and (plain.level == half.level).all()
    with pytest.raises(ValueError):
        SatConfig(task="t2", solar_scale=0.0).resolve()
    radios, solars = S.hpc73(fake_chip_steps()), S.hpc74(fake_chip_steps())
    assert len(radios.runs) == 3 * 4 * len(S.RADIO_GAINS) * 5 and len(solars.runs) == 2 * 4 * len(S.SOLAR_SCALES) * 5
    assert "t1-ground_line_avg-rf12-s44" in {run.label for run in radios.runs} and "t3-static_all_avg-hr-solar0.5-s42" in {run.label for run in solars.runs}


def test_the_mix_of_hardware_is_a_switch_of_its_own():
    """Without it a run keeps the default classes (CLASS_PATTERNS[4] is the default rule); with it the run's
    class_pattern has that many GPU satellites per plane besides the root."""
    from ho_fl.sat.roles import Roles
    base, mix = S.Run("x", "t2", "all_avg"), S.Run("x", "t2", "all_avg", gpus=2)
    assert "class_pattern" not in base.fields() and SatConfig().resolve().class_pattern == ""
    assert SatConfig(**mix.fields()).resolve().class_pattern == S.CLASS_PATTERNS[2]
    assert S.CLASS_PATTERNS[4] == "".join(Roles(12, 10).kind(slot) for slot in range(10))
    assert all(pattern.count("H") == count and pattern.count("B") == 1 and len(pattern) == 10 for count, pattern in S.CLASS_PATTERNS.items())
    assert mix.group()[1] == "all_avg+gpu2" and R.config_name("all_avg+gpu2").endswith("每个轨道面除强星外 2 颗 GPU 卫星")
    mixes = S.hpc75(fake_chip_steps())
    assert len(mixes.runs) == 3 * len(S.CHIP_CONFIGS) * len(S.GPU_COUNTS) * 5
    assert "t3-all_avg-hr-gpu7-s46" in {run.label for run in mixes.runs} and 4 not in S.GPU_COUNTS
    slow = S.hpc76(fake_chip_steps())
    assert len(slow.runs) == 3 * len(S.CHIP_CONFIGS) * len(S.SLOW_CHIPS) * 5 and "t1-static_all_avg-chip0.05-s43" in {run.label for run in slow.runs}
    assert not {run.label for run in slow.runs} & {run.label for run in S.hpc72(fake_chip_steps()).runs}
    harsh = S.hpc77(fake_chip_steps())
    assert len(harsh.runs) == 3 * len(S.RADIO_CONFIGS) * 5 and "t2-ground_line_avg-chip0.5-rf12-solar0.5-s45" in {run.label for run in harsh.runs}
    fields = SatConfig(**harsh.runs[0].fields()).resolve()
    assert (fields.rf_gain_dbi, fields.solar_scale, fields.slowdown["H"]) == (12.0, 0.5, 60.0)


def test_the_mix_of_the_planes_data_is_a_switch_of_its_own():
    """Without it a run keeps the main comparison's partition (file, resource, label); with it the partition is a
    file and a resource of its own, and the report names it."""
    base, alike = S.Run("x", "t2", "all_avg"), S.Run("x", "t2", "all_avg", plane_mix="alike")
    assert "plane_mix" not in base.fields() and SatConfig().resolve().plane_mix == ""
    assert SatConfig(**base.fields()).resolve().manifest_path.name == "t2-base-s42.json"
    assert SatConfig(**alike.fields()).resolve().manifest_path.name == "t2-base-alike-s42.json"
    assert base.resources()[2] == "partition:t2:base:42" and alike.resources()[2] == "partition:t2:base:42:alike"
    assert alike.group()[1] == "all_avg+alike" and R.config_name("all_avg+apart").endswith("各轨道面的数据差异很大")
    with pytest.raises(ValueError):
        SatConfig(plane_mix="mixed").resolve()
    mixes = S.hpc78(fake_mix_steps())
    assert len(mixes.runs) == 3 * (len(S.MIX_CONFIGS) + 1) * len(S.PLANE_MIXES) * 5
    assert {"t3-all_avg-hr-alike-s42", "t1-ground_line_avg-3gs-e10-apart-s46", "t3-ground_line_avg-3gs-hr-e10-alike-s44"} <= {run.label for run in mixes.runs}
    with pytest.raises(KeyError):
        S.hpc78({})


def test_the_ceiling_of_the_forward_only_channel_on_humaid():
    """hpc79: our method on HumAID with the forward-only satellites backpropagating the top blocks, at our method's
    step; every cut is then below the depth, so nobody probes and the extension never applies."""
    ceiling = S.hpc79(fake_chip_steps())
    assert [run.label for run in ceiling.runs] == [f"t1-all_ztop_avg-s{seed}" for seed in S.SEEDS]
    for run in ceiling.runs:
        cfg = SatConfig(**run.fields()).resolve()
        assert (cfg.method, cfg.server_lr, cfg.eval_split) == ("m7", 30.0, "test")
        method = resolve(cfg.method, cfg.variants)
        assert method.z_top and method.zo_search and method.served_average and method.fo_average == "all"
        assert not method.probes(cfg.spec.ladder[-2], cfg.spec.depth) and cfg.spec.ladder[-2] < cfg.spec.depth
    with pytest.raises(KeyError):
        S.hpc79({})


def test_the_forward_only_satellites_choose_the_served_model_in_a_session_of_their_own():
    """hpc80: our method with pick on the three tasks at the main comparison's steps; the variant brings the served
    average with it."""
    picked = S.hpc80(fake_chip_steps())
    assert len(picked.runs) == 15 and {"t3-all_pick_avg-hr-s42", "t1-all_pick_avg-s46"} <= {run.label for run in picked.runs}
    for run in picked.runs:
        method = resolve("m7", SatConfig(**run.fields()).resolve().variants)
        assert method.serve_pick and method.served_average and method.zo_search and method.fo_average == "all"
    with pytest.raises(KeyError):
        S.hpc80({})
