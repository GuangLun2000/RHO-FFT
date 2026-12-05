"""Replica groups and whole runs of the satellite engine on the tiny assets (CPU, a few seconds each)."""
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import ho_fl.sat.engine as engine
from ho_fl.aggregation import Update, aggregate, apply
from ho_fl.io import tensor_hash
from ho_fl.model import block_index, register_head
from ho_fl.sat.aggregate import Groups, Term, advance, channel_statistics, extension, first_order_turn, replica_difference, step_length, sum_terms, weigh_terms
from ho_fl.sat.backend import SatBackend
from ho_fl.sat.cli import main as cli_main
from ho_fl.sat.client import train_participation
from ho_fl.sat.config import SatConfig
from ho_fl.sat.energy import Batteries
from ho_fl.sat.engine import AVERAGED, Averages, run
from ho_fl.sat.links import LinkBudget
from ho_fl.sat.methods import METHODS, resolve
from ho_fl.sat.network import timeline
from ho_fl.sat.policy import decide
from ho_fl.sat.scenario import load_trace
from ho_fl.sat.testing import build_tiny_assets

METHOD_NAMES = ("m0", "m2", "m4", "m7")


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    return build_tiny_assets(tmp_path_factory.mktemp("sat-engine"))


@pytest.fixture(scope="module")
def make(assets, tmp_path_factory):
    """Factory for resolved tiny configurations with their own output directory."""
    root, counter = tmp_path_factory.mktemp("sat-runs"), iter(range(1000))

    def build(task="t2", hours=1.0, **fields):
        return SatConfig(**{**assets[task], "hours": hours, "output": str(root / f"run{next(counter)}"), **fields}).resolve()

    return build


@pytest.fixture(scope="module")
def runs(make):
    """One simulated hour (six rounds) of every method on the vision task, same seed."""
    result = {}
    for name in METHOD_NAMES:
        cfg = make(method=name)
        result[name] = (cfg, run(cfg))
    return result


# --- replica groups ------------------------------------------------------------------------------------------------------

def test_groups_are_copy_on_write():
    state = {"a.layers.0.w": torch.zeros(3), "a.layers.1.w": torch.ones(2)}
    groups = Groups(state, planes=4)
    assert groups.ids == [0] and groups.members(0) == [0, 1, 2, 3] and groups.state(groups.of_plane(2)) is state
    assert replica_difference(groups, state) == 0.0
    first, second = groups.split(0, [[0, 1, 2], [3]])
    assert (first, second) == (0, 1) and groups.state(second) is state and groups.members(second) == [3]
    update = Update({"a.layers.0.w": torch.full((3,), 4.0), "a.layers.1.w": torch.zeros(2)}, {"a.layers.0.w": 2, "a.layers.1.w": 2})
    groups.apply({first: update, second: None}, server_lr=3.0)
    # The updated group has new tensors; the old ones, still held by the other group, did not change.
    assert groups.state(first)["a.layers.0.w"].tolist() == [6.0, 6.0, 6.0] and groups.state(second) is state
    assert state["a.layers.0.w"].tolist() == [0.0, 0.0, 0.0]
    # Three planes are 6 away from the start in three coordinates, one plane did not move: mean 4.5.
    expected = ((0.75 * 3 * 1.5 ** 2 + 0.25 * 3 * 4.5 ** 2) / (3 * 4.5 ** 2)) ** 0.5
    assert replica_difference(groups, state) == pytest.approx(expected)
    groups.merge_identical()
    assert groups.ids == [0, 1]
    groups.apply({second: update}, server_lr=3.0)
    groups.merge_identical()
    assert groups.ids == [0] and groups.group_of == [0, 0, 0, 0] and replica_difference(groups, state) == 0.0
    with pytest.raises(AssertionError):
        groups.split(0, [[0, 1], [2]])


# --- the two channels of an update ----------------------------------------------------------------------------------------

def test_channel_statistics_split_the_update_by_channel():
    """Three participants on a model of two blocks and a head: a backbone satellite (first-order everywhere), a
    hybrid one with cut 1 and a forward-only one with cut 2 (zeroth-order below the cut, the head first-order)."""
    register_head(["head.w"], 2)
    low, high, head = "m.layers.0.w", "m.layers.1.w", "head.w"
    terms = [Term(0, {low: torch.tensor([3.0, 4.0]), high: torch.tensor([1.0, 0.0]), head: torch.tensor([2.0])}, {}),
             Term(1, {high: torch.tensor([1.0, 0.0]), head: torch.tensor([2.0])}, {low: torch.tensor([3.0, 4.0])}),
             Term(2, {head: torch.tensor([2.0])}, {low: torch.tensor([-3.0, 4.0]), high: torch.tensor([0.0, 5.0])})]
    before = [tensor.clone() for term in terms for part in (term.first_order, term.zeroth_order) for tensor in part.values()]
    stats = channel_statistics(terms)
    assert (stats["counted"], stats["blocks"], stats["fo_n"], stats["zo_n"]) == (3, [0, 1, 2], [1, 2, 3], [2, 1, 0])
    # Block 0: the first-order sum is (3, 4), the zeroth-order sum (0, 8); both are divided by the three participants.
    assert stats["fo_norm"] == pytest.approx([5 / 3, 2 / 3, 6 / 3]) and stats["zo_norm"] == pytest.approx([8 / 3, 5 / 3, 0.0])
    assert stats["cos"][0] == pytest.approx(0.8) and stats["cos"][1] == pytest.approx(0.0) and stats["cos"][2] is None
    # A diagnostic: the terms, which are the participants' own tensors, are left as they were.
    after = [tensor for term in terms for part in (term.first_order, term.zeroth_order) for tensor in part.values()]
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert channel_statistics([]) is None and channel_statistics([Term(0, {}, {})]) is None


# --- whole runs ----------------------------------------------------------------------------------------------------------

def test_run_writes_its_files(runs):
    cfg, summary = runs["m7"]
    out = Path(cfg.output)
    assert sorted(path.name for path in out.iterdir()) == ["config.json", "eval.jsonl", "ledger.jsonl", "rounds.jsonl", "status.json", "summary.json"]
    assert read_json(out / "status.json") == {"status": "COMPLETED", "last_completed_round": 6} and summary == read_json(out / "summary.json")
    rounds, ledger, evals, config = read_jsonl(out / "rounds.jsonl"), read_jsonl(out / "ledger.jsonl"), read_jsonl(out / "eval.jsonl"), read_json(out / "config.json")
    assert [row["round"] for row in rounds] == list(range(6)) and [row["sim_hours"] for row in rounds][-1] == 1.0
    # Evaluations at whole simulated hours: before the first round and after the sixth.
    assert [(row["round"], row["sim_hours"]) for row in evals] == [(0, 0.0), (6, 1.0)]
    assert all(row["replica_groups"] == 1 and row["replica_difference"] == 0.0 and row["count"] == 360 for row in evals)
    assert {"accuracy", "macro_f1", "loss", "groups", "split", "scope", "wall_s"} <= set(evals[0])
    assert len(ledger) == sum(row["participant_count"] for row in rounds) == sum(summary["participations"].values())
    for row in rounds:
        assert row["counted"] == row["participant_count"] == sum(row["participants"].values()) == sum(row["cut_histogram"].values())
        assert all(row["participants"][kind] <= row["invited"][kind] for kind in "BHZ")
        assert sum(row["invited"].values()) == row["participant_count"] + sum(row["skipped"].values())
        assert row["deadline_s"] == 480.0 and row["first_order_late"] == 0 and row["zo_reports"]["dropped"] == 0
        assert row["zo_reports"]["sent"] == row["zo_reports"]["used"] and row["replica_groups"] == 1
        assert row["bytes"]["ground"] == 0 and row["bytes"]["rf"] > 0 and row["bytes"]["laser"] > 0
    keys = {"round", "sid", "kind", "plane", "slot", "cut", "zo", "imaging", "sunlit", "tau_s", "arrival_s", "first_order_used", "late",
            "fo_bytes", "report_bytes", "energy_compute_wh", "energy_transmit_wh", "battery_before", "battery_after", "train_loss", "fault"}
    assert all(keys <= set(row) for row in ledger)
    for row in ledger:
        assert row["cut"] == {"B": 0, "Z": 12}.get(row["kind"], 6 if row["imaging"] else 3) and row["zo"] == (row["cut"] > 0)
        assert row["first_order_used"] and not row["late"] and row["report_bytes"] == (58 if row["zo"] else 18)
        assert (row["kind"], row["plane"], row["slot"]) == ("BZHZHZHZHZ"[row["sid"] % 10], row["sid"] // 10, row["sid"] % 10)
        assert row["sunlit"] or row["kind"] != "Z"
    for key in ("trace_sha256", "partition_sha256", "manifest_sha256", "data_sha256", "git", "initial_parameter_sha256"):
        assert summary[key] == config[key] and summary[key]
    assert config["method_switches"]["cut_rule"] == "table" and config["first_order_bytes_by_cut"]["12"] == 4 * 330
    assert summary["status"] == "COMPLETED" and summary["last_evaluation"]["sim_hours"] == 1.0 and summary["final_evaluation"] is None
    assert summary["final_parameter_sha256"]["0"] != summary["initial_parameter_sha256"]
    assert set(summary["energy_wh_per_satellite_day"]) == {"compute", "transmit"} and summary["bytes_per_day"]["laser"] > 0
    # Wall times are logged next to the results: per participation, per round with its parts, and their sums.
    assert all(row["wall_s"] > 0 for row in ledger) and all(set(row["wall_parts_s"]) == {"train", "deliver", "aggregate", "log"} for row in rounds)
    assert all(sum(row["wall_parts_s"].values()) <= row["wall_s"] + 1e-6 for row in rounds)
    parts = summary["wall_breakdown_s"]
    assert set(parts) == {"startup", "train", "deliver", "aggregate", "log", "evaluation"} and sum(parts.values()) <= summary["wall_s"] + 1e-6
    assert parts["train"] == pytest.approx(sum(row["wall_parts_s"]["train"] for row in rounds))
    assert parts["train"] >= sum(row["wall_s"] for row in ledger) - 1e-6 and config["prompt_tokens"] is None
    assert load_trace(cfg.trace_dir).sha256 == summary["trace_sha256"]
    with pytest.raises(RuntimeError):
        run(cfg)  # a run never writes into a directory that holds something


def test_methods_are_paired(runs):
    """Same seed: same trace, partition, initial model, invitations and zeroth-order directions for every method."""
    summaries = {name: summary for name, (_, summary) in runs.items()}
    for key in ("trace_sha256", "partition_sha256", "data_sha256", "initial_parameter_sha256"):
        assert len({summary[key] for summary in summaries.values()}) == 1
    rounds = {name: read_jsonl(Path(cfg.output) / "rounds.jsonl") for name, (cfg, _) in runs.items()}
    assert len({json.dumps([row["invited"] for row in rows]) for rows in rounds.values()}) == 1
    ledgers = {name: {(row["round"], row["sid"]): row for row in read_jsonl(Path(cfg.output) / "ledger.jsonl")} for name, (cfg, _) in runs.items()}
    for name in ("m0", "m2", "m4"):
        common = set(ledgers[name]) & set(ledgers["m7"])
        assert common and all(ledgers[name][key]["lottery"] == ledgers["m7"][key]["lottery"]
                              and ledgers[name][key]["direction_master_seed"] == ledgers["m7"][key]["direction_master_seed"] for key in common)
    assert len({summary["final_parameter_sha256"]["0"] for summary in summaries.values()}) == 4  # the methods do differ


def test_methods_behave_as_specified(runs):
    ledgers = {name: read_jsonl(Path(cfg.output) / "ledger.jsonl") for name, (cfg, _) in runs.items()}
    rounds = {name: read_jsonl(Path(cfg.output) / "rounds.jsonl") for name, (cfg, _) in runs.items()}
    # Ideal centralised: everyone invited trains with full backpropagation; nothing travels and nothing is skipped.
    assert all((row["cut"], row["zo"], row["report_bytes"]) == (0, False, 18) for row in ledgers["m0"])
    assert all(row["bytes"] == {"rf": 0, "laser": 0, "ground": 0} and not any(row["skipped"].values()) for row in rounds["m0"])
    assert all(row["participants"] == row["invited"] for row in rounds["m0"])
    # In-orbit first-order: backbone satellites only, the others lack the memory.
    assert {row["kind"] for row in ledgers["m2"]} == {"B"} and all(row["cut"] == 0 for row in ledgers["m2"])
    assert all(row["skipped"]["memory"] == row["invited"]["H"] + row["invited"]["Z"] for row in rounds["m2"])
    assert all(row["zo_reports"]["sent"] == 0 for row in rounds["m2"])
    # Zeroth-order flooding: every block forward-only; the head is the only first-order payload.
    assert all((row["cut"], row["zo"], row["fo_bytes"]) == (12, True, 4 * 330) for row in ledgers["m4"])
    assert {row["kind"] for row in ledgers["m4"]} == {"B", "H", "Z"}
    # The same satellites take part in the full method and in zeroth-order flooding (same constraints).
    assert [(row["round"], row["sid"]) for row in ledgers["m4"]] == [(row["round"], row["sid"]) for row in ledgers["m7"]]
    assert sum(row["skipped"]["eclipse"] for row in rounds["m7"]) > 0 and all(row["skipped"]["memory"] == 0 for row in rounds["m7"])
    # Who sends what to which block (``channels`` of a round): blocks 0 to 11 and the head as block 12.
    for name in METHOD_NAMES:
        for row in rounds[name]:
            stats, people, n = row["channels"], row["participants"], row["counted"]
            assert stats["counted"] == n and stats["blocks"] == list(range(13)) and stats["fo_n"][12] == n and stats["zo_n"][12] == 0
            assert all(value >= 0 for value in stats["fo_norm"] + stats["zo_norm"]) and stats["cos"][12] is None
            if name in ("m0", "m2"):      # everybody backpropagates through every block
                assert stats["fo_n"] == [n] * 13 and stats["zo_n"] == [0] * 13 and stats["cos"] == [None] * 13
                assert all(value > 0 for value in stats["fo_norm"]) and stats["zo_norm"] == [0.0] * 13
            elif name == "m4":            # every block forward-only, the head by backpropagation
                assert stats["fo_n"][:12] == [0] * 12 and stats["zo_n"][:12] == [n] * 12 and stats["cos"] == [None] * 13
                assert all(value > 0 for value in stats["zo_norm"][:12]) and stats["fo_norm"][:12] == [0.0] * 12
            else:                         # the full method: the first-order share of a block grows with its height
                idle = row["cut_histogram"].get("3", 0)
                assert stats["fo_n"][:3] == [people["B"]] * 3 and stats["zo_n"][:3] == [people["H"] + people["Z"]] * 3
                assert stats["fo_n"][3:6] == [people["B"] + idle] * 3 and stats["fo_n"][6:12] == [people["B"] + people["H"]] * 6
                assert stats["zo_n"][6:12] == [people["Z"]] * 6
                assert all(-1.0 <= value <= 1.0 for value in stats["cos"][:12] if value is not None)
    assert any(value is not None for row in rounds["m7"] for value in row["channels"]["cos"])


def test_runs_are_reproducible_and_depend_on_seed_and_step(make, runs):
    cfg, summary = runs["m7"]
    repeat = make(method="m7")
    again = run(repeat)
    assert again["final_parameter_sha256"] == summary["final_parameter_sha256"] and again["last_evaluation"]["accuracy"] == summary["last_evaluation"]["accuracy"]
    strip = lambda rows: [{key: value for key, value in row.items() if not key.startswith("wall")} for row in rows]  # noqa: E731
    for name in ("rounds.jsonl", "ledger.jsonl", "eval.jsonl"):  # identical up to the measured wall time
        assert strip(read_jsonl(Path(cfg.output) / name)) == strip(read_jsonl(Path(repeat.output) / name))
    other_seed, larger_step = run(make(method="m7", seed=43)), run(make(method="m7", server_lr=3.0))
    assert other_seed["initial_parameter_sha256"] != summary["initial_parameter_sha256"]
    assert other_seed["partition_sha256"] != summary["partition_sha256"] and other_seed["trace_sha256"] == summary["trace_sha256"]
    assert larger_step["final_parameter_sha256"] != summary["final_parameter_sha256"] and larger_step["initial_parameter_sha256"] == summary["initial_parameter_sha256"]


@pytest.mark.parametrize("task, method", [("t1", "m7"), ("t2", "m7"), ("t2", "m0"), ("t1", "m4")])
def test_first_round_equals_central_aggregation(task, method, make):
    """E0-a item 4 through the whole engine: one round on the ideal network ends in bitwise the state that
    ``ho_fl.aggregation.aggregate`` + ``apply`` give for the same participants (the replay is exact on the CPU)."""
    cfg = make(task=task, hours=1 / 6, method=method, server_lr=3.0)
    summary = run(cfg)
    b, trace = SatBackend(cfg), load_trace(cfg.trace_dir)
    view = trace.view(0, cfg.slots_per_round)
    budget = LinkBudget(trace, view, cfg.rf_gain_dbi, cfg.laser_gbps)
    decisions = decide(0, view, budget, timeline(cfg, budget, trace, b.full_bytes), Batteries(trace.roles), METHODS[method], cfg, b, trace.roles)
    state = {name: param.detach().clone() for name, param in b.params.items()}
    reports = [train_participation(b, state, 0, sid, d.cut, zo=d.zo) for sid, d in sorted(decisions.items()) if d.participate]
    assert len(reports) >= 5 and tensor_hash(state) == summary["initial_parameter_sha256"]
    update, _ = aggregate(reports, None, replace(b.cfg, k=len(reports)))
    apply(state, update, cfg.server_lr)
    assert tensor_hash(state) == summary["final_parameter_sha256"]["0"]
    assert read_jsonl(Path(cfg.output) / "rounds.jsonl")[0]["participant_count"] == len(reports)


def test_forward_only_data_variant_reports_the_held_out_part(make):
    cfg = make(task="t1", variant="zonly")
    summary = run(cfg)
    evals = read_jsonl(Path(cfg.output) / "eval.jsonl")
    assert all({"held_out_accuracy", "held_out_macro_f1"} <= set(row) and row["groups"][0]["held_out_count"] > 0 for row in evals)
    assert summary["held_out"]["held_out_accuracy"] == evals[-1]["held_out_accuracy"] and summary["variant"] == "zonly"
    assert read_json(Path(cfg.output) / "config.json")["evaluation"]["held_out_examples"] == evals[0]["groups"][0]["held_out_count"]


def test_validation_split_is_used_for_tuning(make):
    summary = run(make(eval_split="validation"))
    assert summary["eval_split"] == "validation" and summary["last_evaluation"]["scope"] == "whole split"


def test_non_finite_values_end_a_run_as_diverged(make, monkeypatch):
    original = engine.train_participation

    def broken(b, state, r, sid, cut, zo=True):
        report = original(b, state, r, sid, cut, zo=zo)
        if r == 2:
            next(iter(report.delta.values())).fill_(float("nan"))
        return report

    monkeypatch.setattr(engine, "train_participation", broken)
    cfg = make(hours=1.0)
    summary = run(cfg)
    out = Path(cfg.output)
    assert summary["status"] == "DIVERGED" and summary["diverged_round"] == 2
    assert read_json(out / "status.json") == {"status": "DIVERGED", "last_completed_round": 2, "diverged_round": 2}
    # Nothing of the broken round is logged; the run keeps its last finite evaluation.
    assert [row["round"] for row in read_jsonl(out / "rounds.jsonl")] == [0, 1] and summary["last_evaluation"]["round"] == 0


def test_train_command(assets, tmp_path, capsys):
    arguments = [part for key, value in assets["t2"].items() if key != "tiny" for part in (f"--{key.replace('_', '-')}", str(value))]
    out = tmp_path / "cli-run"
    assert cli_main(["train", *arguments, "--tiny", "--method", "m2", "--hours", "0.5", "--eval-every", "3", "--output", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "COMPLETED: t2 m2 seed 42" in printed and printed.count("EVAL ") == 2
    # Each evaluation is announced before it starts, with the number of examples it will go through.
    assert printed.count("EVALUATING at round") == 2 and "EVALUATING at round 0/" in printed and "examples of the" in printed
    assert read_json(out / "summary.json")["rounds"] == 3
    with pytest.raises(SystemExit):
        cli_main(["tune"])
    with pytest.raises(SystemExit):
        cli_main(["nothing"])


# --- variants of a method: who divides by what, and the step-length search ---------------------------------------------------

VARIANT_RUNS = {"m7 fo_mean": ("m7", "fo_mean"), "m7 zo_zeroed": ("m7", "zo_zeroed"), "m7 fo_mean,zo_zeroed": ("m7", "fo_mean,zo_zeroed"),
                "m7 line": ("m7", "fo_mean,line"), "m7 line,zo_zeroed": ("m7", "fo_mean,line,zo_zeroed"), "m2 fo_mean": ("m2", "fo_mean")}


@pytest.fixture(scope="module")
def variant_runs(make):
    """One simulated hour of the full method under every variant, and of the backbone-only method under ``fo_mean``."""
    result = {}
    for name, (method, variant) in VARIANT_RUNS.items():
        cfg = make(method=method, variant=variant)
        result[name] = (cfg, run(cfg))
    return result


def test_variants_are_switches_of_a_method(make):
    assert resolve("m7") is METHODS["m7"] and resolve("m7", ["zonly"]) is METHODS["m7"] and METHODS["m7"].upstream_rule
    changed = resolve("m7", ["fo_mean", "line", "zonly"])
    assert (changed.fo_average, changed.zo_weight, changed.zo_search, changed.upstream_rule) == ("senders", 1.0, True, False)
    assert (changed.key, changed.cut_rule, changed.zo, changed.label) == ("m7", "table", True, "RHO-FFT [fo_mean, line]")
    assert resolve("m4", ["zo_zeroed"]).zo_weight == 0.0 and not resolve("m2", ["fo_mean"]).upstream_rule
    for method, variant in (("m2", "line"), ("m0", "zo_zeroed")):   # nothing zeroth-order to act on
        with pytest.raises(ValueError):
            resolve(method, [variant])
        with pytest.raises(ValueError):
            make(method=method, variant=variant)
    with pytest.raises(ValueError):
        make(method="m7", variant="fo_mean,nothing")
    with pytest.raises(ValueError):
        make(method="m7", variant="line", q=3)   # the two probes per batch are the forward passes of q = 2 directions
    assert make(method="m7", variant="zonly,fo_mean,line").data_variant == "zonly"


def test_weigh_terms_divides_each_channel_by_its_own_number():
    """The three participants of the channel test. Block 0: first-order (3, 4) from one, zeroth-order (0, 8) from
    two. Block 1: first-order (2, 0) from two, zeroth-order (0, 5) from one. Head: first-order 6 from all three."""
    register_head(["head.w"], 2)
    low, high, head, idle = "m.layers.0.w", "m.layers.1.w", "head.w", "m.layers.1.v"
    state = {low: torch.zeros(2), high: torch.zeros(2), head: torch.zeros(1), idle: torch.zeros(2)}

    def terms():
        return [Term(0, {low: torch.tensor([3.0, 4.0]), high: torch.tensor([1.0, 0.0]), head: torch.tensor([2.0])}, {}),
                Term(1, {high: torch.tensor([1.0, 0.0]), head: torch.tensor([2.0])}, {low: torch.tensor([3.0, 4.0])}),
                Term(2, {head: torch.tensor([2.0])}, {low: torch.tensor([-3.0, 4.0]), high: torch.tensor([0.0, 5.0])})]

    def applied(method):
        update = weigh_terms(state, terms(), method)
        assert idle not in update.tensors   # nobody sent anything for it
        return {name: (tensor / update.divisor[name]).tolist() for name, tensor in update.tensors.items()}

    plain = applied(METHODS["m7"])
    reference = sum_terms(state, terms())
    assert plain == {name: (reference.tensors[name] / 3).tolist() for name in (low, high, head)}   # the rule of HO-FL
    assert applied(resolve("m7", ["zo_zeroed"])) == {low: [1.0, pytest.approx(4 / 3)], high: [pytest.approx(2 / 3), 0.0], head: [2.0]}
    own = applied(resolve("m7", ["fo_mean"]))
    assert own[low] == pytest.approx([3.0, 4.0 + 8 / 3]) and own[high] == pytest.approx([1.0, 5 / 3]) and own[head] == [2.0]
    assert applied(resolve("m7", ["fo_mean", "zo_zeroed"])) == {low: [3.0, 4.0], high: [1.0, 0.0], head: [2.0]}
    # A block without any first-order update keeps the zeroth-order mean over everyone.
    only_zo = weigh_terms(state, [Term(0, {head: torch.tensor([2.0])}, {low: torch.tensor([3.0, 6.0])})] * 3, resolve("m7", ["fo_mean"]))
    assert (only_zo.tensors[low] / only_zo.divisor[low]).tolist() == [3.0, 6.0] and only_zo.divisor[low] == 3
    assert weigh_terms(state, [], METHODS["m7"]) is None


def test_step_length_reads_three_losses():
    assert step_length([3.25, 1.25, 1.25]) == (pytest.approx(1.5), "minimum between the probes")    # (a - 1.5)^2 + 1
    assert step_length([3.0, 2.0, 1.0]) == (2.0, "minimum beyond the last probe")                    # still falling at the last probe
    assert step_length([25.0, 16.0, 9.0]) == (2.0, "minimum beyond the last probe")                  # (a - 5)^2: never past a measured point
    assert step_length([3.0, 2.4, 1.0]) == (2.0, "minimum beyond the last probe")                    # falling ever faster
    assert step_length([1.0, 2.0, 3.0]) == (0.0, "uphill") and step_length([1.0, 1.0, 1.0]) == (0.0, "uphill")
    assert step_length([1.0, float("nan"), 0.5]) == (0.0, "no valid probes") and step_length([1.0, 0.5, float("inf")])[0] == 0.0
    assert step_length(None) == (0.0, "no valid probes")


def test_extension_tops_up_the_fresh_step_by_at_most_one_previous_step():
    previous = {"a": torch.tensor([2.0, 0.0]), "b": torch.tensor([0.0])}
    along, across, back = {"a": torch.tensor([1.0, 0.0])}, {"a": torch.tensor([0.0, 7.0])}, {"a": torch.tensor([-1.0, 3.0])}
    assert extension(along, previous, 2.0) == (1.0, 0.5)                       # 2 - 0.5 would be 1.5: one previous step at most
    assert extension(along, previous, 1.2) == (pytest.approx(0.7), 0.5)        # the fresh step already covers half a previous step
    assert extension(along, previous, 0.3) == (0.0, 0.5) and extension(along, previous, 0.0) == (0.0, 0.5)   # never negative
    assert extension(across, previous, 0.8) == (pytest.approx(0.8), 0.0)
    assert extension(back, previous, 0.6) == (pytest.approx(0.6), -0.5)        # a fresh step pointing back is not made up for
    assert extension(along, None, 2.0) == (0.0, 0.0) and extension(along, {"a": torch.zeros(2)}, 2.0) == (0.0, 0.0)


def test_groups_keep_their_previous_step():
    state = {"a.layers.0.w": torch.zeros(2)}
    groups = Groups(state, planes=2)
    assert groups.step(0) is None
    step = {"a.layers.0.w": torch.ones(2)}
    groups.place(0, {"a.layers.0.w": torch.ones(2)}, step)
    first, second = groups.split(0, [[0], [1]])
    assert groups.step(second) is step and groups.state(second) is groups.state(first)
    groups.place(second, {"a.layers.0.w": torch.ones(2)}, {"a.layers.0.w": torch.full((2,), 2.0)})
    groups.merge_identical()
    assert groups.ids == [0, 1]          # the same state reached by different steps: the next search would differ
    groups.place(second, {"a.layers.0.w": torch.ones(2)}, {"a.layers.0.w": torch.ones(2)})
    groups.merge_identical()
    assert groups.ids == [0] and groups.step(0) is step


def test_first_order_turn_compares_two_rounds():
    register_head(["head.w"], 2)
    low, head = "m.layers.0.w", "head.w"
    first = [Term(0, {low: torch.tensor([1.0, 0.0]), head: torch.tensor([2.0])}, {}), Term(1, {head: torch.tensor([1.0])}, {low: torch.tensor([9.0, 9.0])})]
    turn, sums = first_order_turn(first)
    assert turn == {} and sums[low].tolist() == [1.0, 0.0] and sums[head].tolist() == [3.0]   # zeroth-order parts are not read
    second = [Term(0, {low: torch.tensor([1.0, 1.0]), head: torch.tensor([-4.0])}, {})]
    turn, _ = first_order_turn(second, sums)
    assert turn == {0: pytest.approx(0.5 ** 0.5), 2: pytest.approx(-1.0)}
    assert first_order_turn(None, sums) == ({}, {}) and first_order_turn([Term(0, {}, {})], sums)[0] == {}


def test_a_variant_that_changes_nothing_for_a_method_changes_no_bit(runs, variant_runs):
    """Backbone satellites only: every participant sends a first-order update for every tensor, so dividing each
    sum by its senders is dividing by everyone. The variant's code path ends in bitwise the default one's state."""
    assert variant_runs["m2 fo_mean"][1]["final_parameter_sha256"] == runs["m2"][1]["final_parameter_sha256"]
    assert variant_runs["m2 fo_mean"][1]["last_evaluation"] == runs["m2"][1]["last_evaluation"]


def test_variants_keep_the_runs_paired_and_do_what_they_say(runs, variant_runs):
    rounds = {name: read_jsonl(Path(cfg.output) / "rounds.jsonl") for name, (cfg, _) in variant_runs.items()}
    ledgers = {name: read_jsonl(Path(cfg.output) / "ledger.jsonl") for name, (cfg, _) in variant_runs.items()}
    full = {(row["round"], row["sid"]): row for row in read_jsonl(Path(runs["m7"][0].output) / "ledger.jsonl")}
    names = [name for name in VARIANT_RUNS if name.startswith("m7")]
    for name in names:   # the same satellites in the same rounds with the same cuts and the same lottery
        assert {(row["round"], row["sid"]): (row["cut"], row["lottery"], row["kind"]) for row in ledgers[name]} == \
            {key: (row["cut"], row["lottery"], row["kind"]) for key, row in full.items()}
        assert variant_runs[name][1]["initial_parameter_sha256"] == runs["m7"][1]["initial_parameter_sha256"]
    hashes = [variant_runs[name][1]["final_parameter_sha256"]["0"] for name in names] + [runs["m7"][1]["final_parameter_sha256"]["0"]]
    assert len(set(hashes)) == len(hashes)   # every variant changes the model
    for name in names:
        config = read_json(Path(variant_runs[name][0].output) / "config.json")
        switches = config["method_switches"]
        assert switches["fo_average"] == ("senders" if "fo_mean" in name or "line" in name else "all")
        assert switches["zo_weight"] == (0.0 if "zo_zeroed" in name else 1.0) and switches["zo_search"] == ("line" in name)
        assert "mean_all" not in config["aggregation"] and variant_runs[name][1]["variant"] == VARIANT_RUNS[name][1]
    # Without the search the participants compute what they always compute; a weight of zero only skips the replay.
    for name in ("m7 fo_mean", "m7 zo_zeroed", "m7 fo_mean,zo_zeroed"):
        assert all(row["zo"] == (row["cut"] > 0) and row["tau_s"] == full[row["round"], row["sid"]]["tau_s"] for row in ledgers[name])
        assert all(row["search"] is None for row in rounds[name])
        replayed = [sum(row["channels"]["zo_n"]) > 0 for row in rounds[name]]
        assert all(replayed) if "zo_zeroed" not in name else not any(replayed)
    # With the search only the satellites without backpropagation run a zeroth-order part: three losses per batch
    # instead of two random directions per batch, at the same compute time. The others leave the lower blocks alone.
    for name in ("m7 line", "m7 line,zo_zeroed"):
        for row in ledgers[name]:
            before = full[row["round"], row["sid"]]
            assert row["zo"] == (row["cut"] == 12) and row["report_bytes"] == (58 if row["zo"] else 18)
            assert row["tau_s"] == before["tau_s"] if row["kind"] in "BZ" else row["tau_s"] < before["tau_s"]
        assert all(sum(row["channels"]["zo_n"]) == 0 for row in rounds[name])   # no update along random directions any more
        for row in rounds[name]:
            search, forward_only = row["search"], row["participants"]["Z"]
            assert row["zo_reports"]["sent"] == row["zo_reports"]["used"] == forward_only
            assert 0.0 <= search["alpha"] <= 2.0 and 0.0 <= search["beta"] <= 1.0
            if row["round"] == 0:
                assert (search["reports"], search["examples"], search["loss"], search["beta"], search["case"]) == (0, 0, None, 0.0, "no previous step")
                continue
            assert (search["reports"], search["examples"]) == (forward_only, forward_only * 5 * 16) and len(search["loss"]) == 3
            assert search["alpha"] == step_length(search["loss"])[0] and search["case"] == step_length(search["loss"])[1]
            expected = min(1.0, max(0.0, search["alpha"] - max(search["kappa"], 0.0))) if name == "m7 line" else 0.0
            assert search["beta"] == pytest.approx(expected)
    assert any(row["search"]["beta"] > 0 for row in rounds["m7 line"])
    # The control takes the same probes and leaves them unused: until the first extension the two runs are the same run.
    first = next(row["round"] for row in rounds["m7 line"] if row["search"]["beta"] > 0)
    for a, b in zip(rounds["m7 line"][:first + 1], rounds["m7 line,zo_zeroed"][:first + 1]):
        assert a["task_loss"] == b["task_loss"] and a["search"]["loss"] == b["search"]["loss"] and a["search"]["kappa"] == b["search"]["kappa"]
    # How far the first-order sum turned since the previous round is logged for every block that has one in both rounds.
    for name, rows in rounds.items():
        assert rows[0]["channels"]["fo_cos_prev"] == [None] * 13
        assert all(-1.0 <= value <= 1.0 for row in rows[1:] for value in row["channels"]["fo_cos_prev"] if value is not None)
        assert all(row["channels"]["fo_cos_prev"][12] is not None for row in rows[1:])


def test_a_run_with_the_search_is_reproducible(make, variant_runs):
    cfg, summary = variant_runs["m7 line"]
    again = run(make(method="m7", variant="fo_mean,line"))
    assert again["final_parameter_sha256"] == summary["final_parameter_sha256"] and again["last_evaluation"]["accuracy"] == summary["last_evaluation"]["accuracy"]


def test_first_round_without_the_zeroth_order_part_is_the_first_order_mean(make):
    """One round of the full method with each tensor's first-order sum divided by its senders and nothing else
    added: bitwise the state computed here from the participants' own updates."""
    cfg = make(hours=1 / 6, method="m7", variant="fo_mean,zo_zeroed", server_lr=3.0)
    summary = run(cfg)
    b, trace = SatBackend(cfg), load_trace(cfg.trace_dir)
    view = trace.view(0, cfg.slots_per_round)
    budget = LinkBudget(trace, view, cfg.rf_gain_dbi, cfg.laser_gbps)
    decisions = decide(0, view, budget, timeline(cfg, budget, trace, b.full_bytes), Batteries(trace.roles), resolve("m7", cfg.variants), cfg, b, trace.roles)
    state = {name: param.detach().clone() for name, param in b.params.items()}
    reports = [train_participation(b, state, 0, sid, d.cut, zo=d.zo) for sid, d in sorted(decisions.items()) if d.participate]
    cuts = sorted({report.cut for report in reports})
    assert cuts == [0, 3, 12] or cuts == [0, 3, 6, 12]
    for name, tensor in state.items():
        senders = [report for report in reports if block_index(name) >= report.cut]
        total = torch.zeros_like(tensor)
        for report in senders:
            total.add_(report.delta[name])
        tensor.add_(total, alpha=cfg.server_lr / len(senders))
    assert tensor_hash(state) == summary["final_parameter_sha256"]["0"]


def test_the_search_runs_on_the_text_task(make):
    """No head on the text task: a forward-only satellite sends no first-order update at all, only its three losses."""
    cfg = make(task="t1", hours=0.5, method="m7", variant="fo_mean,line", eval_every=3)
    summary = run(cfg)
    rounds, ledger = read_jsonl(Path(cfg.output) / "rounds.jsonl"), read_jsonl(Path(cfg.output) / "ledger.jsonl")
    assert summary["status"] == "COMPLETED" and all(row["fo_bytes"] == 0 and row["zo"] for row in ledger if row["kind"] == "Z")
    assert all(row["search"]["reports"] == row["participants"]["Z"] for row in rounds[1:]) and rounds[1]["search"]["loss"] is not None


# --- variants added on 2026-12-04: the controls of the search and the rows of the head -------------------------------------

def test_new_variants_are_switches_too(make):
    probed = resolve("m7", ["fo_mean", "line_b"])
    assert (probed.zo_search, probed.prober, probed.upstream_rule) == (True, "backbone", False)
    assert probed.probes(0, 12) and not probed.probes(3, 12) and not probed.probes(12, 12)
    assert resolve("m7", ["line"]).probes(12, 12) and not resolve("m7", ["line"]).probes(0, 12) and not METHODS["m7"].probes(12, 12)
    assert resolve("m2", ["mom90"]).momentum == 0.9 and not resolve("m2", ["mom50"]).upstream_rule
    assert resolve("m0", ["head_rows"]).head_rows and not resolve("m0", ["head_rows"]).upstream_rule
    for variants in (["line", "line_b"], ["mom50", "mom90"], ["line", "zo_zeroed", "mom90"]):
        with pytest.raises(ValueError):
            resolve("m7", variants)
    with pytest.raises(ValueError):
        resolve("m2", ["line_b"])                          # nothing zeroth-order to probe with
    with pytest.raises(ValueError):
        make(task="t1", method="m2", variant="head_rows")  # the text task has no head
    with pytest.raises(ValueError):
        make(method="m7", variant="fo_mean,line_b", q=3)


def test_a_probe_on_one_batch_changes_only_the_probes(make):
    """probe1: the forward-only satellites probe on the first of their E batches; who takes part, with which cut and
    on which batches stays as with the whole probe (the simulated clock still charges it)."""
    assert resolve("m7", ["line", "probe1"]).probe_batches == 1 and METHODS["m7"].probe_batches == 0
    with pytest.raises(ValueError):
        resolve("m7", ["probe1"])
    whole, short = make(method="m7", variant="line"), make(method="m7", variant="line,probe1")
    run(whole), run(short)
    rows = [read_jsonl(Path(cfg.output) / "ledger.jsonl") for cfg in (whole, short)]
    keys = ("round", "sid", "cut", "zo", "late", "arrival_s")
    assert [[row[key] for key in keys] for row in rows[0]] == [[row[key] for key in keys] for row in rows[1]]
    searches = [[row["search"] for row in read_jsonl(Path(cfg.output) / "rounds.jsonl")] for cfg in (whole, short)]
    measured = [(a["examples"], b["examples"]) for a, b in zip(*searches) if a["reports"]]
    assert measured and all(b * whole.E == a for a, b in measured)   # one of the E batches of every probe


def test_head_rows_average_each_class_over_the_participants_that_saw_it():
    """Three participants on a head of three classes (weight 3 x 2, bias 3) and one block. Participant 0 saw
    classes 0 and 1, participant 1 class 1, participant 2 class 2; nobody saw a class twice except class 1."""
    register_head(["head.w", "head.b"], 1)
    block, weight, bias = "m.layers.0.w", "head.w", "head.b"
    state = {block: torch.zeros(2), weight: torch.zeros(3, 2), bias: torch.zeros(3)}
    rows = [torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]), torch.tensor([[5.0, 5.0], [4.0, 4.0], [7.0, 7.0]]),
            torch.tensor([[9.0, 9.0], [9.0, 9.0], [6.0, 6.0]])]
    terms = [Term(sid, {block: torch.tensor([float(sid), 1.0]), weight: rows[sid], bias: rows[sid][:, 0].clone()}, {}) for sid in range(3)]
    seen = {0: {0, 1}, 1: {1}, 2: {2}}
    method = resolve("m2", ["head_rows"])
    update = weigh_terms(state, terms, method, seen)
    assert update.divisor[weight] == update.divisor[bias] == 1 and update.divisor[block] == 3
    assert update.tensors[weight].tolist() == [[1.0, 1.0], [3.0, 3.0], [6.0, 6.0]]   # class 1: (2 + 4) / 2
    assert update.tensors[bias].tolist() == [1.0, 3.0, 6.0] and (update.tensors[block] / 3).tolist() == [1.0, 1.0]
    # A class nobody saw keeps its row; without the switch, or without the classes, the rule is the usual one.
    nobody = weigh_terms(state, terms, method, {0: {0}, 1: {0}, 2: {0}})
    assert nobody.tensors[weight][1:].abs().sum() == 0 and nobody.tensors[weight][0].tolist() == [5.0, 5.0]
    plain = weigh_terms(state, terms, METHODS["m2"])
    assert plain.divisor[weight] == 3 and plain.tensors[weight].tolist() == [[15.0, 15.0], [15.0, 15.0], [16.0, 16.0]]
    assert weigh_terms(state, terms, method).divisor[weight] == 3


def test_a_fixed_coefficient_adds_that_share_of_the_previous_step():
    """Heavy-ball momentum on one replica: step = fresh + 0.9 x previous step, the first round has no previous one."""
    from types import SimpleNamespace

    name = "m.layers.0.w"
    groups = Groups({name: torch.zeros(2)}, planes=1)
    delivery = SimpleNamespace(beacons={0}, on_time={0}, zo_received=set())
    method = resolve("m2", ["mom90"])
    expected = [[1.0, 0.0], [1.9, 1.0], [2.71, 1.9]]
    for delta, after in zip(([1.0, 0.0], [0.0, 1.0], [0.0, 0.0]), expected):
        report = SimpleNamespace(delta={name: torch.tensor(delta)}, cut=0, zo=False)
        _, found = advance(groups, {0: report}, delivery, None, method, 1.0)
        assert found is None and groups.state(0)[name].tolist() == pytest.approx(after)
    assert groups.step(0)[name].tolist() == pytest.approx([0.81, 0.9])


def test_restart_drops_the_coefficient_when_the_probes_say_uphill():
    """``restart``: 0.9 of the previous step while the pooled probes fall along it, none when they rise."""
    from types import SimpleNamespace

    name = "m.layers.0.w"
    groups = Groups({name: torch.zeros(2)}, planes=1)
    delivery = SimpleNamespace(beacons={0}, on_time={0}, zo_received={1})
    method = resolve("m7", ["fo_mean", "line", "mom90", "restart"])
    assert method.restart and method.momentum == 0.9 and not METHODS["m7"].restart
    downhill, uphill = [3.0, 2.0, 1.5], [1.0, 2.0, 3.0]
    betas = []
    for delta, losses in (([1.0, 0.0], downhill), ([0.0, 1.0], downhill), ([1.0, 1.0], uphill), ([0.0, 1.0], downhill)):
        report = SimpleNamespace(delta={name: torch.tensor(delta)}, cut=0, zo=False)
        _, found = advance(groups, {0: report}, delivery, None, method, 1.0, probes={1: {"losses": losses, "examples": 1}})
        betas.append(found["beta"])
    assert betas == [0.0, 0.9, 0.0, 0.9]    # no previous step; downhill; uphill: restart; downhill again
    assert groups.state(0)[name].tolist() == pytest.approx([3.8, 3.9])   # [1,0] + ([0,1] + 0.9 [1,0]) + [1,1] + ([0,1] + 0.9 [1,1])
    for variants in (["restart"], ["fo_mean", "line", "restart"], ["mom90", "restart"]):
        with pytest.raises(ValueError):
            resolve("m7", variants)


def test_trend_probes_and_extends_along_an_average_of_the_steps():
    """``trend``: the group keeps 0.9 of its average step and adds 0.1 of the step just applied; the extension is a
    share of that average, sized by the probes along it."""
    from types import SimpleNamespace

    name = "m.layers.0.w"
    groups = Groups({name: torch.zeros(2)}, planes=1)
    delivery = SimpleNamespace(beacons={0}, on_time={0}, zo_received={1})
    method = resolve("m7", ["fo_mean", "line", "trend"])
    assert method.trend == 0.9 and not METHODS["m7"].trend and not resolve("m7", ["fo_mean", "line"]).trend
    far = [3.0, 2.0, 1.0]   # still falling at the last probe: alpha = 2
    report = SimpleNamespace(delta={name: torch.tensor([1.0, 0.0])}, cut=0, zo=False)
    _, found = advance(groups, {0: report}, delivery, None, method, 1.0, probes={1: {"losses": far, "examples": 1}})
    assert found["beta"] == 0.0 and groups.step(0)[name].tolist() == [1.0, 0.0]   # the first round's step is the average
    report = SimpleNamespace(delta={name: torch.tensor([0.0, 1.0])}, cut=0, zo=False)
    _, found = advance(groups, {0: report}, delivery, None, method, 1.0, probes={1: {"losses": far, "examples": 1}})
    # fresh [0, 1] is orthogonal to the average [1, 0] (kappa 0), so the extension is min(1, 2 - 0) = 1 of the average.
    assert (found["alpha"], found["kappa"], found["beta"]) == (2.0, 0.0, 1.0)
    assert groups.state(0)[name].tolist() == pytest.approx([2.0, 1.0])
    assert groups.step(0)[name].tolist() == pytest.approx([0.9 * 1.0 + 0.1 * 1.0, 0.9 * 0.0 + 0.1 * 1.0])   # applied step [1, 1]
    for variants in (["trend"], ["fo_mean", "trend"], ["fo_mean", "line", "mom90", "trend"], ["fo_mean", "line", "zo_zeroed", "trend"]):
        with pytest.raises(ValueError):
            resolve("m7", variants)


def test_back_probes_behind_the_model_and_may_undo_part_of_the_last_step():
    """``back``: the probes sit one previous step behind, at and one ahead of the model; a minimum behind gives a
    negative coefficient, and the extension takes back that share of the previous step (at most all of it), less
    what the fresh step already takes back. Without ``back`` nothing changes."""
    from types import SimpleNamespace

    assert step_length([1.0, 0.5, 1.0], back=True) == (0.0, "minimum between the probes")
    assert step_length([2.0, 1.0, 0.5], back=True) == (1.0, "minimum beyond the last probe")     # parabola minimum at 1.5
    assert step_length([0.5, 1.0, 2.0], back=True) == (-1.0, "minimum behind the first probe")   # at -1.5
    alpha, case = step_length([0.9, 1.0, 1.5], back=True)                                       # slope 0.3, curvature 0.4
    assert alpha == pytest.approx(-0.75) and case == "minimum between the probes"
    assert step_length([1.0, 1.2, 0.9], back=True) == (1.0, "minimum beyond the last probe")     # concave: the lower end
    assert step_length([1.0, 1.0, 1.0], back=True)[0] == 0.0 and step_length([1.0, float("nan"), 1.0], back=True) == (0.0, "no valid probes")
    assert step_length([1.0, 0.5, 1.0]) == (1.0, "minimum between the probes")                   # the default probes 0, 1, 2
    name = "m.layers.0.w"
    previous = {name: torch.tensor([1.0, 0.0])}
    assert extension({name: torch.tensor([0.2, 1.0])}, previous, -0.5, back=True) == pytest.approx((-0.5, 0.2))
    assert extension({name: torch.tensor([-0.3, 1.0])}, previous, -0.5, back=True) == pytest.approx((-0.2, -0.3))
    assert extension({name: torch.tensor([0.0, 1.0])}, previous, -3.0, back=True)[0] == -1.0
    assert extension({name: torch.tensor([0.0, 1.0])}, previous, -0.5)[0] == 0.0                # never negative without back
    assert extension({name: torch.tensor([0.2, 1.0])}, previous, 0.7, back=True) == extension({name: torch.tensor([0.2, 1.0])}, previous, 0.7)
    # One round with a previous step: the probes say the last step went too far, and half of it is taken back.
    groups = Groups({name: torch.zeros(2)}, planes=1)
    delivery = SimpleNamespace(beacons={0}, on_time={0}, zo_received={1})
    method = resolve("m7", ["fo_mean", "line", "back"])
    assert method.back and not resolve("m7", ["fo_mean", "line"]).back
    report = SimpleNamespace(delta={name: torch.tensor([1.0, 0.0])}, cut=0, zo=False)
    advance(groups, {0: report}, delivery, None, method, 1.0, probes={1: {"losses": [1.0, 1.0, 1.0], "examples": 1}})
    report = SimpleNamespace(delta={name: torch.tensor([0.0, 1.0])}, cut=0, zo=False)
    _, found = advance(groups, {0: report}, delivery, None, method, 1.0, probes={1: {"losses": [1.0, 1.0, 3.0], "examples": 1}})   # minimum at -0.5
    assert found["alpha"] == pytest.approx(-0.5) and found["beta"] == pytest.approx(-0.5) and found["points"] == [-1.0, 0.0, 1.0]
    assert groups.state(0)[name].tolist() == pytest.approx([0.5, 1.0])
    for variants in (["back"], ["fo_mean", "back"], ["fo_mean", "line", "mom90", "back"], ["fo_mean", "line", "zo_zeroed", "back"],
                     ["fo_mean", "line", "trend", "back"]):
        with pytest.raises(ValueError):
            resolve("m7", variants)


def test_the_shrunk_mean_moves_thinly_sent_tensors_towards_the_rule_of_hofl():
    """Three participants. ``low`` comes from one of them, ``high`` from all three with updates (1, 1), (1, -1),
    (1, 0): F = (3, 0), |F|^2 = 9, Q = 5, so |G|^2 ~ (9 - 5) / 6 = 2/3, tr(Sigma) ~ (5 - 3) / 2 = 1 and B = 1.5."""
    register_head(["head.w"], 2)
    low, high, head = "m.layers.0.w", "m.layers.1.w", "head.w"
    state = {low: torch.zeros(2), high: torch.zeros(2), head: torch.zeros(1)}
    terms = [Term(0, {low: torch.tensor([2.0, 0.0]), high: torch.tensor([1.0, 1.0]), head: torch.tensor([50.0])}, {}),
             Term(1, {high: torch.tensor([1.0, -1.0]), head: torch.tensor([-50.0])}, {low: torch.tensor([3.0, 3.0])}),
             Term(2, {high: torch.tensor([1.0, 0.0]), head: torch.tensor([0.0])}, {low: torch.tensor([0.0, 3.0])})]
    method = resolve("m7", ["fo_shrink"])
    assert method.fo_average == "shrunk" and not method.upstream_rule
    stats = {}
    update = weigh_terms(state, terms, method, stats=stats)
    assert stats["noise_scale"] == pytest.approx(1.5)   # the head, with its far larger spread, is not part of the estimate
    # high: every participant sent it, so c = min(1.5, 3 - 3) = 0 and it keeps its mean.
    assert update.divisor[high] == 3 and update.tensors[high].tolist() == [3.0, 0.0]
    # low: one sender, c = min(1.5, 3 - 1) = 1.5; the zeroth-order part keeps its weight 1 / N.
    assert update.divisor[low] == pytest.approx(2.5)
    assert (update.tensors[low] / update.divisor[low]).tolist() == pytest.approx([2.0 / 2.5 + 3.0 / 3, 0.0 + 6.0 / 3])
    mean = weigh_terms(state, terms, resolve("m7", ["fo_mean"]))
    assert mean.divisor[low] == 1 and mean.divisor[high] == 3   # the mean over the senders, for comparison
    # Updates that cancel: no signal can be told from the noise, so every tensor gets the rule of HO-FL (divide by N).
    opposed = [Term(0, {low: torch.tensor([1.0, 0.0]), high: torch.tensor([1.0, 0.0])}, {}),
               Term(1, {high: torch.tensor([-1.0, 0.0])}, {}), Term(2, {}, {})]
    stats = {}
    update = weigh_terms(state, opposed, method, stats=stats)
    assert stats["noise_scale"] is None and update.divisor[low] == 3 and update.divisor[high] == 3
    # No tensor with two senders: no estimate either.
    stats = {}
    update = weigh_terms(state, [Term(0, {low: torch.ones(2)}, {}), Term(1, {}, {})], method, stats=stats)
    assert stats["noise_scale"] is None and update.divisor[low] == 2
    with pytest.raises(ValueError):
        resolve("m7", ["fo_mean", "fo_shrink", "line"])


VARIANT_RUNS_NEW = {"m7 line_b": ("m7", "fo_mean,line_b"), "m7 line mom90": ("m7", "fo_mean,line,mom90"),
                    "m2 mom90": ("m2", "mom90"), "m7 line head_rows": ("m7", "fo_mean,line,head_rows"),
                    "m0 zonly head_rows": ("m0", "zonly,head_rows"), "m7 line mom90 restart": ("m7", "fo_mean,line,mom90,restart"),
                    "m7 line trend": ("m7", "fo_mean,line,trend"), "m7 line back": ("m7", "fo_mean,line,back"),
                    "m7 line shrink": ("m7", "fo_shrink,line"), "m7 line all": ("m7", "line"),
                    "m7 line avg": ("m7", "fo_mean,line,orbit_avg")}


@pytest.fixture(scope="module")
def new_variant_runs(make):
    result = {}
    for name, (method, variant) in VARIANT_RUNS_NEW.items():
        cfg = make(method=method, variant=variant)
        result[name] = (cfg, run(cfg))
    return result


def test_new_variants_keep_the_runs_paired_and_do_what_they_say(runs, variant_runs, new_variant_runs):
    rounds = {name: read_jsonl(Path(cfg.output) / "rounds.jsonl") for name, (cfg, _) in new_variant_runs.items()}
    ledgers = {name: read_jsonl(Path(cfg.output) / "ledger.jsonl") for name, (cfg, _) in new_variant_runs.items()}
    assert all(summary["status"] == "COMPLETED" for _, summary in new_variant_runs.values())
    full = {(row["round"], row["sid"]): row for row in read_jsonl(Path(runs["m7"][0].output) / "ledger.jsonl")}
    line = {(row["round"], row["sid"]): row for row in read_jsonl(Path(variant_runs["m7 line"][0].output) / "ledger.jsonl")}
    for name in ("m7 line_b", "m7 line mom90", "m7 line head_rows", "m7 line shrink", "m7 line all"):   # the same satellites, rounds, cuts and lottery
        assert {(row["round"], row["sid"]): (row["cut"], row["lottery"], row["kind"]) for row in ledgers[name]} == \
            {key: (row["cut"], row["lottery"], row["kind"]) for key, row in full.items()}
    # The backbone satellites probe: they flood a report and spend 2 x 5 forward passes more; the forward-only ones
    # only train the head and send their header, so they spend the probes less. The pooled probes come from the
    # backbone participants.
    for row in ledgers["m7 line_b"]:
        before = line[row["round"], row["sid"]]
        assert row["zo"] == (row["kind"] == "B") and row["report_bytes"] == (58 if row["kind"] == "B" else 18)
        compare = {"B": float.__gt__, "H": float.__eq__, "Z": float.__lt__}[row["kind"]]
        assert compare(float(row["tau_s"]), float(before["tau_s"]))
    for row in rounds["m7 line_b"][1:]:
        assert row["search"]["reports"] == row["participants"]["B"] == row["zo_reports"]["used"]
    # A fixed coefficient replaces the measured extension; the probes are still taken.
    measured = read_jsonl(Path(variant_runs["m7 line"][0].output) / "rounds.jsonl")
    for row, other in zip(rounds["m7 line mom90"], measured):
        assert row["search"]["beta"] == (0.0 if row["round"] == 0 else 0.9) and row["search"]["reports"] == other["search"]["reports"]
    assert rounds["m7 line mom90"][1]["search"]["loss"] == measured[1]["search"]["loss"]   # same model until the first extension
    # Restart: the same probes decide whether the fixed coefficient is added; never anything but 0 or 0.9.
    restarted = rounds["m7 line mom90 restart"]
    assert all(row["search"]["beta"] == (0.9 if row["round"] and row["search"]["alpha"] > 0 else 0.0) for row in restarted)
    assert restarted[1]["search"]["loss"] == measured[1]["search"]["loss"]
    # Trend: the first probes are along the first step, as without it; later ones along the average of the steps.
    trended = rounds["m7 line trend"]
    assert trended[1]["search"]["loss"] == measured[1]["search"]["loss"] and trended[2]["search"]["loss"] != measured[2]["search"]["loss"]
    assert new_variant_runs["m7 line trend"][1]["final_parameter_sha256"] != variant_runs["m7 line"][1]["final_parameter_sha256"]
    # Back: the same rounds and reports; the probes sit at -1, 0, 1 (so the second round's differ) and the coefficient
    # may be negative.
    backed = rounds["m7 line back"]
    assert [row["search"]["reports"] for row in backed] == [row["search"]["reports"] for row in measured]
    assert all(row["search"]["points"] == [-1.0, 0.0, 1.0] and -1.0 <= row["search"]["beta"] <= 1.0 for row in backed)
    assert backed[1]["search"]["loss"] != measured[1]["search"]["loss"] and backed[1]["search"]["loss"][2] == measured[1]["search"]["loss"][1]
    # The shrunk mean: the same rounds and reports; every round logs its noise scale (None where none can be told),
    # and the model differs from the one of the mean over the senders.
    shrunk = rounds["m7 line shrink"]
    assert [row["search"]["reports"] for row in shrunk] == [row["search"]["reports"] for row in measured]
    assert all("noise_scale" in row["search"] for row in shrunk) and any(row["search"]["noise_scale"] for row in shrunk)
    assert all(row["search"]["noise_scale"] is None or row["search"]["noise_scale"] >= 0 for row in shrunk)
    assert new_variant_runs["m7 line shrink"][1]["final_parameter_sha256"] != variant_runs["m7 line"][1]["final_parameter_sha256"]
    config = read_json(Path(new_variant_runs["m7 line shrink"][0].output) / "config.json")
    assert config["method_switches"]["fo_average"] == "shrunk" and "noise scale" in config["aggregation"]
    # HO-FL's rule with the search: the same probes, no noise scale, and a third model.
    divided = rounds["m7 line all"]
    assert [row["search"]["reports"] for row in divided] == [row["search"]["reports"] for row in measured]
    assert all("noise_scale" not in row["search"] for row in divided)
    assert len({new_variant_runs[name][1]["final_parameter_sha256"]["0"] for name in ("m7 line all", "m7 line shrink")}
               | {variant_runs["m7 line"][1]["final_parameter_sha256"]["0"]}) == 3
    config = read_json(Path(new_variant_runs["m7 line all"][0].output) / "config.json")
    assert config["method_switches"]["fo_average"] == "all" and config["method_switches"]["zo_search"]
    # The served average trains exactly as the run without it and is evaluated next to it: equal at the start (the
    # average starts at the initial model), apart after rounds, and in the summary.
    averaged_cfg, averaged = new_variant_runs["m7 line avg"]
    assert averaged["final_parameter_sha256"] == variant_runs["m7 line"][1]["final_parameter_sha256"]
    assert [row["task_loss"] for row in rounds["m7 line avg"]] == [row["task_loss"] for row in measured]
    evaluations = read_jsonl(Path(averaged_cfg.output) / "eval.jsonl")
    plain = read_jsonl(Path(variant_runs["m7 line"][0].output) / "eval.jsonl")
    assert [row["accuracy"] for row in evaluations] == [row["accuracy"] for row in plain]
    assert evaluations[0]["averaged_accuracy"] == evaluations[0]["accuracy"] and evaluations[0]["averaged_loss"] == evaluations[0]["loss"]
    assert any(row["averaged_loss"] != row["loss"] for row in evaluations[1:])
    assert all("averaged_accuracy" in group for row in evaluations for group in row["groups"])
    assert all("averaged_accuracy" not in row for row in plain)
    assert set(AVERAGED) <= set(averaged["last_evaluation"]) and "averaged_accuracy" not in variant_runs["m7 line"][1]["last_evaluation"]
    config = read_json(Path(averaged_cfg.output) / "config.json")
    assert config["method_switches"]["served_average"] and "orbital period" in config["aggregation"]
    # Momentum on the backbone-only method: the first two rounds are the plain method's, later ones are not.
    plain = read_jsonl(Path(runs["m2"][0].output) / "rounds.jsonl")
    assert [row["task_loss"] for row in rounds["m2 mom90"][:2]] == [row["task_loss"] for row in plain[:2]]
    assert new_variant_runs["m2 mom90"][1]["final_parameter_sha256"] != runs["m2"][1]["final_parameter_sha256"]
    assert all(row["search"] is None for row in rounds["m2 mom90"])
    # The rows of the head change the model and nothing about who takes part.
    assert new_variant_runs["m7 line head_rows"][1]["final_parameter_sha256"] != variant_runs["m7 line"][1]["final_parameter_sha256"]
    config = read_json(Path(new_variant_runs["m0 zonly head_rows"][0].output) / "config.json")
    assert config["method_switches"]["head_rows"] and "every row of the head" in config["aggregation"]
    assert new_variant_runs["m0 zonly head_rows"][1]["held_out"] is not None


# --- methods and controls added on 2026-12-05: per-node hybrid, static cut, no zeroth order, no forward-only, top blocks ---

def test_new_methods_and_controls_resolve(make):
    assert (METHODS["m5"].cut_rule, METHODS["m6"].cut_rule, METHODS["m5"].c1, METHODS["m6"].c1) == ("node", "static", False, False)
    assert METHODS["m5"].upstream_rule and METHODS["m6"].upstream_rule   # as the brief defines them: the rule of HO-FL
    assert resolve("m7", ["fo_only"]).zo is False and resolve("m7", ["no_z"]).exclude == ("Z",) and resolve("m7", ["ztop"]).z_top
    for method, variants in (("m2", ["fo_only"]), ("m0", ["no_z"]), ("m2", ["ztop"]), ("m7", ["fo_only", "zo_zeroed"])):
        with pytest.raises(ValueError):
            resolve(method, variants)
    assert make(method="m5").method == "m5" and make(method="m6", variant="fo_mean,line").variant == "fo_mean,line"


def test_new_methods_and_controls_do_what_they_say(make):
    def ledger_of(**fields):
        cfg = make(**fields)
        summary = run(cfg)
        assert summary["status"] == "COMPLETED"
        return read_jsonl(Path(cfg.output) / "ledger.jsonl"), read_jsonl(Path(cfg.output) / "rounds.jsonl")

    full, _ = ledger_of(method="m7")
    lottery = {(row["round"], row["sid"]): row["lottery"] for row in full}
    node, _ = ledger_of(method="m5")
    assert all(row["cut"] == (0 if row["kind"] == "B" else 12) and row["zo"] == (row["kind"] != "B") for row in node)
    static, _ = ledger_of(method="m6")
    assert all(row["cut"] == {"B": 0, "H": 6, "Z": 12}[row["kind"]] and row["moved_up"] == 0 for row in static)
    only, _ = ledger_of(method="m7", variant="fo_mean,fo_only")
    assert all(not row["zo"] for row in only) and any(row["kind"] == "Z" and row["cut"] == 12 for row in only)
    text, _ = ledger_of(task="t1", method="m7", variant="fo_mean,fo_only", hours=0.5, eval_every=3)
    assert text and all(row["kind"] != "Z" for row in text)   # nothing to train on the text task: they stay out
    without, rounds = ledger_of(method="m7", variant="fo_mean,line,no_z")
    assert all(row["kind"] != "Z" for row in without) and all(row["invited"]["Z"] == 0 for row in rounds)
    top, _ = ledger_of(method="m7", variant="fo_mean,line,ztop")
    assert any(row["kind"] == "Z" for row in top) and all(row["cut"] == 9 and not row["zo"] for row in top if row["kind"] == "Z")
    for ledger in (node, static, only, without, top):   # the same draws for every method of a seed
        assert all(lottery.get((row["round"], row["sid"]), row["lottery"]) == row["lottery"] for row in ledger)


def test_neighbour_averaging_steps_each_plane_then_averages_with_its_neighbours():
    """Three planes, one tensor: plane 1's backbone satellite sends +3, planes 0 and 2 send nothing."""
    from types import SimpleNamespace
    from ho_fl.sat.aggregate import neighbour_round

    name = "m.layers.0.w"
    groups = Groups({name: torch.zeros(1)}, planes=3)
    groups.split(0, [[0], [1], [2]])
    roles = SimpleNamespace(plane=lambda sid: sid // 10)
    report = SimpleNamespace(delta={name: torch.tensor([3.0])}, cut=0)
    neighbour_round(groups, {10: report}, SimpleNamespace(on_time={10}), roles, server_lr=2.0)
    # After the step plane 1 is at 6; every plane then averages itself with its two neighbours (a ring of three).
    assert [groups.state(groups.of_plane(plane))[name].item() for plane in range(3)] == [2.0, 2.0, 2.0]
    neighbour_round(groups, {10: report}, SimpleNamespace(on_time=set()), roles, server_lr=2.0)   # late: no step
    assert [groups.state(groups.of_plane(plane))[name].item() for plane in range(3)] == [2.0, 2.0, 2.0]


def test_neighbour_averaging_runs_with_a_replica_per_plane(make):
    cfg = make(method="m3")
    summary = run(cfg)
    ledger, rounds = read_jsonl(Path(cfg.output) / "ledger.jsonl"), read_jsonl(Path(cfg.output) / "rounds.jsonl")
    evals = read_jsonl(Path(cfg.output) / "eval.jsonl")
    assert summary["status"] == "COMPLETED" and all(row["kind"] == "B" and row["cut"] == 0 for row in ledger)
    assert all(row["replica_groups"] == 12 for row in rounds) and all(row["zo_reports"]["sent"] == 0 for row in rounds)
    assert all(row["bytes"]["laser"] > 0 for row in rounds)   # every root sends its replica to its two neighbours
    assert evals[-1]["replica_groups"] == 12 and evals[-1]["replica_difference"] > 0   # the replicas drift apart


def test_the_resisc45_task_runs_on_the_tiny_images(make):
    """RESISC45 (t3) on the tiny assets: the code path of the harder image task, with EuroSAT's tiny images."""
    cfg = make(task="t3", method="m7", variant="zonly,fo_mean,line")
    summary = run(cfg)
    config = read_json(Path(cfg.output) / "config.json")
    assert summary["status"] == "COMPLETED" and config["task_dataset"] == "resisc45" and summary["held_out"] is not None
    assert cfg.manifest_path.name.startswith("t3-tiny-zonly")


def test_ground_server_uses_only_planes_that_see_a_station(make):
    """m1: only planes that see the ground station in the round's first and last slot take part; the model and the
    updates travel over the ground link; fill scales the invitations so more of the reachable satellites join."""
    from ho_fl.sat.policy import reachable_planes

    def ledger_of(variant=""):
        cfg = make(method="m1", variant=variant, hours=2.0)
        summary = run(cfg)
        assert summary["status"] == "COMPLETED"
        return cfg, read_jsonl(Path(cfg.output) / "ledger.jsonl"), read_jsonl(Path(cfg.output) / "rounds.jsonl")

    cfg, ledger, rounds = ledger_of()
    trace = load_trace(cfg.trace_dir)
    for r in range(cfg.rounds):
        planes = reachable_planes(trace.view(r, cfg.slots_per_round), trace.roles, trace.meta["ground_stations"], cfg.gs_sites)
        assert {row["plane"] for row in ledger if row["round"] == r} <= planes
    assert sum(row["bytes"]["ground"] for row in rounds) > 0 and any(row["first_order_used"] for row in ledger)
    assert all(row["cut"] == {"B": 0, "H": 6, "Z": 12}[row["kind"]] for row in ledger)   # the fixed cuts of HO-FL
    _, filled, _ = ledger_of("fill")
    assert len(filled) > len(ledger) and {(row["round"], row["sid"]) for row in ledger} <= {(row["round"], row["sid"]) for row in filled}
    # The revised aggregation on the ground server (the control that separates the ground from the aggregation rule):
    # the same participants and cuts, the first-order mean over the senders, and the search of the forward-only ones.
    _, revised, revised_rounds = ledger_of("fo_mean,line")
    assert {(row["round"], row["sid"], row["cut"]) for row in revised} == {(row["round"], row["sid"], row["cut"]) for row in ledger}
    assert any(row.get("search") for row in revised_rounds) and not any(row.get("search") for row in rounds)
    with pytest.raises(ValueError):
        resolve("m7", ["fill"])


# --- E3: faults and the protection measures (ho_fl/sat/protect.py) --------------------------------------------------------

@pytest.mark.parametrize("fault", ["root:3@1-4", "laser:1.0", "flood:0.5", "bitflip:1.0"])
def test_faults_split_replicas_without_protection_and_not_with_it(make, fault):
    def rounds_of(protect):
        cfg = make(method="m7", variant="fo_mean,line", faults=fault, protect=protect)
        summary = run(cfg)
        return summary, read_jsonl(Path(cfg.output) / "rounds.jsonl")

    guarded, rows = rounds_of(True)
    assert guarded["status"] == "COMPLETED" and all(row["replica_groups"] == 1 for row in rows) and all("faults" in row for row in rows)
    exposed, rows_exposed = rounds_of(False)
    if fault.startswith("bitflip"):
        corrupted = sum(len(row["faults"]["corrupted"]) for row in rows)
        assert corrupted > 0 and sum(len(row["faults"]["rejected"]["fo"]) for row in rows) > 0   # the envelope set them aside
        assert exposed["status"] in ("COMPLETED", "DIVERGED")
    else:
        assert max(row["replica_groups"] for row in rows_exposed) > 1   # replicas went separate ways
    if fault.startswith("root"):
        assert all(row["faults"]["offline"] == [0, 40, 80] for row in rows[1:4]) and rows[0]["faults"]["offline"] == []
        assert any(row["faults"]["without_update"] == [0, 4, 8] for row in rows_exposed)


def test_fault_forms_are_checked(make):
    from ho_fl.sat.protect import parse_faults
    assert parse_faults("root:3").window == (36, 72) and parse_faults("laser:0.3").level == 0.3 and parse_faults("") is None
    for text in ("root:2", "laser:1.5", "quake:0.1", "flood"):
        with pytest.raises(ValueError):
            parse_faults(text)
    with pytest.raises(ValueError):
        make(method="m0", faults="laser:0.1")   # no exchange in orbit to disturb


def test_hybrid_memory_and_within_plane_heterogeneity_are_knobs(make):
    """hmore / hless move the hybrid satellites' cuts along the ladder; satellite_alpha changes the partition (its own
    file) and nothing else."""
    def ledger_of(**fields):
        cfg = make(**fields)
        summary = run(cfg)
        return cfg, summary, read_jsonl(Path(cfg.output) / "ledger.jsonl")

    for variant, idle, imaging in (("hmore", 0, 3), ("hless", 6, 9), ("hless2", 9, 12)):
        _, _, ledger = ledger_of(method="m7", variant=f"fo_mean,line,{variant}")
        assert all(row["cut"] == (imaging if row["imaging"] else idle) for row in ledger if row["kind"] == "H" and not row["moved_up"])
    with pytest.raises(ValueError):
        resolve("m2", ["hless"])
    cfg, summary, _ = ledger_of(method="m7", variant="fo_mean,line", satellite_alpha=0.1)
    default, base, _ = ledger_of(method="m7", variant="fo_mean,line")
    assert cfg.manifest_path.name.endswith("-sa0.1-s42.json") and summary["partition_sha256"] != base["partition_sha256"]
    assert read_json(cfg.manifest_path)["parameters"]["satellite_alpha"] == 0.1


def test_the_served_average_period_changes_only_the_served_model(make, new_variant_runs):
    """served_periods sets the time constant of the served average; the replica and its training do not depend on it."""
    cfg = make(method="m7", variant="fo_mean,line,orbit_avg", served_periods=2.0)
    summary = run(cfg)
    usual_cfg, usual = new_variant_runs["m7 line avg"]
    assert summary["final_parameter_sha256"] == usual["final_parameter_sha256"]
    longer, plain = read_jsonl(Path(cfg.output) / "eval.jsonl"), read_jsonl(Path(usual_cfg.output) / "eval.jsonl")
    assert [row["accuracy"] for row in longer] == [row["accuracy"] for row in plain]
    assert longer[0]["averaged_loss"] == plain[0]["averaged_loss"]
    assert any(a["averaged_loss"] != b["averaged_loss"] for a, b in zip(longer[1:], plain[1:]))
    with pytest.raises(ValueError):
        make(method="m7", variant="fo_mean,line,orbit_avg", served_periods=0.0)


def test_pick_lets_the_forward_only_satellites_choose_the_served_model(make, new_variant_runs):
    """pick: the probers also measure the served average on their probed batches (one forward pass per batch more on
    the simulated clock), every replica serves the one of the two with the lower pooled loss, and evaluations repeat
    that model's metrics as picked_*. Without the variant none of it appears."""
    cfg = make(method="m7", variant="fo_mean,line,pick")
    assert resolve("m7", ["fo_mean", "line", "pick"]).served_average   # the served average comes with it
    summary = run(cfg)
    assert summary["status"] == "COMPLETED"
    plain_cfg, _ = new_variant_runs["m7 line avg"]
    plain = {(row["round"], row["sid"]): row for row in read_jsonl(Path(plain_cfg.output) / "ledger.jsonl")}
    first = [row for row in read_jsonl(Path(cfg.output) / "ledger.jsonl") if row["round"] == 0]
    assert first and {row["sid"] for row in first} == {sid for (r, sid) in plain if r == 0}
    for row in first:   # the same participants in the first round; only the forward-only ones spend more time
        compare = float.__gt__ if row["kind"] == "Z" else float.__eq__
        assert compare(float(row["tau_s"]), float(plain[0, row["sid"]]["tau_s"]))
    rounds = read_jsonl(Path(cfg.output) / "rounds.jsonl")
    assert rounds[0]["pick"]["measured"] == {} and any(row["pick"]["measured"] for row in rounds[1:])
    choice = "average"
    for row in rounds:
        for group, measured in row["pick"]["measured"].items():
            assert measured["examples"] > 0
            expected = "replica" if measured["replica_loss"] < measured["average_loss"] else "average"
            assert row["pick"]["chosen"][group] == expected
        choice = row["pick"]["chosen"].get("0", choice)
        row["choice_after"] = choice
    evals = read_jsonl(Path(cfg.output) / "eval.jsonl")
    after = {row["round"] + 1: row["choice_after"] for row in rounds}
    for row in evals:
        served = after.get(row["round"], "average")   # the initial evaluation: no choice yet
        group = row["groups"][0]
        assert group["picked"] == served
        source = ("accuracy", "loss") if served == "replica" else ("averaged_accuracy", "averaged_loss")
        assert (group["picked_accuracy"], group["picked_loss"]) == (group[source[0]], group[source[1]])
        assert row["picked_accuracy"] == (row["accuracy"] if served == "replica" else row["averaged_accuracy"])
    assert all("picked_accuracy" not in row for row in read_jsonl(Path(plain_cfg.output) / "eval.jsonl"))
    assert all("pick" not in row for row in read_jsonl(Path(plain_cfg.output) / "rounds.jsonl"))
    for variant in ("fo_mean,pick", "fo_mean,line,ztop,pick", "fo_mean,line,no_z,pick"):
        with pytest.raises(ValueError):
            make(method="m7", variant=variant)


def test_a_warm_served_average_is_the_plain_mean_until_the_exponential_one_weighs_more():
    """served_warm: the first rounds are averaged with equal weights (the initial model drops out), then the average
    is the usual exponential one; without it the average is unchanged."""
    from ho_fl.sat.aggregate import Groups
    groups = Groups({"w": torch.zeros(1)}, 2)
    warm, usual = Averages(groups, 0.75, warm=True), Averages(groups, 0.75)
    seen = []
    for value in (1.0, 3.0, 5.0, 7.0, 9.0, 11.0):
        groups.place(0, {"w": torch.full((1,), value)})
        warm.update(groups)
        usual.update(groups)
        seen.append((warm.state(0)["w"].item(), usual.state(0)["w"].item()))
    # weights 1, 1/2, 1/3, 1/4 (= 1 - keep), then 1/4 each round
    assert [round(w, 6) for w, _ in seen[:4]] == [1.0, 2.0, 3.0, 4.0]
    assert seen[4][0] == pytest.approx(0.75 * 4.0 + 0.25 * 9.0) and seen[5][0] == pytest.approx(0.75 * seen[4][0] + 0.25 * 11.0)
    assert seen[0][1] == pytest.approx(0.25) and seen[1][1] == pytest.approx(0.75 * 0.25 + 0.25 * 3.0)


def test_the_served_average_follows_splits_and_merges_of_the_replicas():
    """A split-off group starts from the average of its group; the average moves by (1 - keep) of the distance."""
    from ho_fl.sat.aggregate import Groups
    groups = Groups({"w": torch.zeros(2)}, 4)
    averages = Averages(groups, 0.5)
    groups.place(0, {"w": torch.ones(2)})
    averages.update(groups)
    assert torch.equal(averages.state(0)["w"], torch.full((2,), 0.5))
    first, second = groups.split(0, [[0, 1], [2, 3]])
    groups.place(second, {"w": torch.full((2,), 3.0)})
    averages.update(groups)
    assert torch.equal(averages.state(first)["w"], torch.full((2,), 0.75))   # 0.5 * 0.5 + 0.5 * 1
    assert torch.equal(averages.state(second)["w"], torch.full((2,), 1.75))  # 0.5 * 0.5 + 0.5 * 3
    groups.place(second, {"w": torch.ones(2)})
    groups.merge_identical()
    averages.update(groups)
    assert list(averages.states) == [first] and torch.equal(averages.state(first)["w"], torch.full((2,), 0.875))


def test_a_class_pattern_changes_who_does_what_and_nothing_else(make):
    """The mix of hardware (class_pattern): the satellites act by the pattern's classes, the trace and the partition
    stay the default's, and the strong satellites alone, who do not depend on the others' hardware, give the same bits.
    A pattern without forward-only satellites leaves the search without probes."""
    pattern = "BZZHZZZHZZ"
    cfg = make(method="m7", variant="fo_mean,line", class_pattern=pattern)
    summary, base = run(cfg), run(make(method="m7", variant="fo_mean,line"))
    ledger = read_jsonl(Path(cfg.output) / "ledger.jsonl")
    assert ledger and all(row["kind"] == pattern[row["slot"]] for row in ledger)
    assert summary["trace_sha256"] == base["trace_sha256"] and summary["partition_sha256"] == base["partition_sha256"]
    assert summary["participations"]["H"] < base["participations"]["H"] and summary["participations"]["Z"] > base["participations"]["Z"]
    backbone, plain = run(make(method="m2", class_pattern=pattern)), run(make(method="m2"))
    assert backbone["final_parameter_sha256"] == plain["final_parameter_sha256"]
    every_gpu = run(make(method="m7", variant="fo_mean,line", class_pattern="BHHHHHHHHH"))
    assert every_gpu["participations"]["Z"] == 0 and every_gpu["energy_wh_per_satellite_day"]["compute"]["Z"] is None
