import numpy as np

from arb.degradation import equivalent_full_cycles, rainflow_half_cycles, throughput_cost


def test_efc_counts_throughput():
    assert equivalent_full_cycles(np.full(10, 10.0), energy_mwh=100.0) == 1.0


def test_throughput_cost_scales():
    d = np.full(10, 10.0)
    assert throughput_cost(d, 100.0, 50.0) == 50.0


def test_rainflow_finds_reversals():
    soc = np.array([0.5, 0.9, 0.2, 0.8, 0.3])
    depths = rainflow_half_cycles(soc)
    assert len(depths) == 4
    assert abs(depths[0] - 0.4) < 1e-9
