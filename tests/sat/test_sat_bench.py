"""The cost benchmark of one participation (ho_fl.sat.bench) on the tiny assets: every operation runs through the
functions a run uses, its floating-point operations follow the forward-equivalent model's order, and a participation
of a run's ledger maps to the operations it computed."""
import json

import pytest

from ho_fl.sat import bench
from ho_fl.sat.config import SatConfig
from ho_fl.sat.testing import build_tiny_assets


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    return build_tiny_assets(tmp_path_factory.mktemp("sat-bench"))


@pytest.mark.parametrize("task", ["t1", "t2"])
def test_every_operation_is_measured(assets, tmp_path, task):
    sat = SatConfig(**assets[task]).resolve()
    result = bench.run(sat, tmp_path / "out", repetitions=2, warmups=0)
    rows = {row["operation"]: row for row in result["rows"]}
    assert list(rows) == [bench.key_of(name, cut) for name, cut in bench.operations(sat.spec)]
    assert json.loads((tmp_path / "out" / "bench.json").read_text())["status"] == "COMPLETED"
    assert all(len(row["seconds"]) == 2 and row["median_s"] > 0 and row["flops"] > 0 for row in rows.values())
    assert rows["infer"]["forward_equivalents_measured"] == 1.0
    # Backpropagating through fewer blocks costs less; the zeroth-order part adds forward passes below the cut.
    fo = [rows[f"fo:{cut}"]["flops"] for cut in (0, 3, 6, 9)]
    assert fo == sorted(fo, reverse=True)
    for cut in (3, 6, 9):
        assert rows[f"hybrid:{cut}"]["flops"] > rows[f"fo:{cut}"]["flops"]
    assert rows["zo"]["flops"] > rows["head"]["flops"]
    assert rows["probe"]["forward_equivalents_measured"] == pytest.approx(3 * sat.E, rel=0.05)
    assert all(row["working_bytes"] is None for row in rows.values())   # no CUDA: the memory columns stay empty
    with pytest.raises(RuntimeError):
        bench.run(sat, tmp_path / "out", repetitions=2, warmups=0)


def test_a_ledger_participation_maps_to_what_it_computed():
    depth = 12
    assert bench.operation_of(0, True, depth, search=False, probed=False) == ["fo:0"]
    assert bench.operation_of(3, False, depth, search=True, probed=False) == ["fo:3"]
    assert bench.operation_of(3, True, depth, search=False, probed=False) == ["hybrid:3"]
    assert bench.operation_of(3, True, depth, search=True, probed=False) == ["fo:3"]          # the search replaces it
    assert bench.operation_of(12, True, depth, search=False, probed=False) == ["zo"]
    assert bench.operation_of(12, True, depth, search=True, probed=True) == ["head", "probe"]
    assert bench.operation_of(12, False, depth, search=False, probed=False) == ["head"]
