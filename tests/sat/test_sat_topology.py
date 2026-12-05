"""E4: the topology computation (ho_fl/sat/topology.py)."""
import pytest

from ho_fl.sat.topology import replica_divergence, traffic_per_satellite


def test_neighbour_averaging_drifts_more_and_spreads_slower_with_more_planes():
    small, large = replica_divergence(12, rounds=48, dimension=256), replica_divergence(72, rounds=48, dimension=256)
    assert small["final"] < large["final"] and small["half_share_rounds"] < large["half_share_rounds"]
    assert replica_divergence(12, rounds=48, dimension=256) == small   # the same draws every time
    quiet = replica_divergence(12, rounds=48, dimension=256, noise=0.0)
    assert quiet["final"] == pytest.approx(0.0, abs=0.2)   # no noise: only who took part differs between planes


def test_traffic_of_a_root_grows_with_the_planes_only_for_the_exact_exchange():
    s1, s2 = traffic_per_satellite(12, 10), traffic_per_satellite(72, 22)
    assert s2["dual_channel"]["root_ring_all_gather"] / s1["dual_channel"]["root_ring_all_gather"] == pytest.approx(71 / 11)
    assert s1["neighbour_averaging"] == s2["neighbour_averaging"] and s1["dual_channel"]["member_in_plane_sum"] == s1["update_bytes"]
    assert s2["participants_per_round"] == pytest.approx(72 * (0.5 + 0.125 * 10 + 0.1 * 11))
