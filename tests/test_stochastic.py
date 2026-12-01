import numpy as np
import pytest

from arb.battery import BatterySpec
from arb.dispatch import stochastic_dispatch, value_of_stochastic_solution

SPEC = BatterySpec(power_mw=25.0, energy_mwh=100.0)


def spiky_scenarios(n=24, n_scen=20, spike_hour=18, seed=0):
    rng = np.random.default_rng(seed)
    base = 30 + 10 * np.sin(np.arange(n) / 4.0)
    scen = np.tile(base, (n_scen, 1)) + rng.normal(0, 2.0, (n_scen, n))
    scen[: n_scen // 4, spike_hour] += 2000.0  # scarcity in a quarter of futures
    return base, scen


def test_shapes_and_probability_validation():
    da, rt = spiky_scenarios()
    res = stochastic_dispatch(da, rt, SPEC)
    assert res.rt_charge_mw.shape == rt.shape
    assert len(res.scenario_revenue) == rt.shape[0]
    with pytest.raises(ValueError):
        stochastic_dispatch(da, rt, SPEC, probabilities=np.full(rt.shape[0], 0.1))
    with pytest.raises(ValueError):
        stochastic_dispatch(da, rt[:, :5], SPEC)


def test_recourse_differs_across_scenarios():
    """The whole point of two-stage: operation adapts, the bid does not."""
    da, rt = spiky_scenarios()
    res = stochastic_dispatch(da, rt, SPEC)
    spike_discharge = res.rt_discharge_mw[:, 18]
    assert spike_discharge.max() - spike_discharge.min() > 1.0


def test_value_of_stochastic_solution_is_non_negative():
    da, rt = spiky_scenarios()
    vss = value_of_stochastic_solution(da, rt, SPEC, soc0=0.5)
    assert vss["vss"] >= -1e-6
    assert vss["stochastic"] >= vss["expected_value_solution"] - 1e-6


def test_scarcity_makes_adaptation_valuable():
    """When a quarter of futures contain a price spike, planning on the mean
    leaves money on the table; VSS should be strictly positive."""
    da, rt = spiky_scenarios(n_scen=24, seed=3)
    vss = value_of_stochastic_solution(da, rt, SPEC, soc0=0.5, terminal_soc=0.5)
    assert vss["vss"] > 0


def test_cycle_cost_reduces_expected_throughput():
    da, rt = spiky_scenarios()
    free = stochastic_dispatch(da, rt, SPEC, cycle_cost=0.0)
    costly = stochastic_dispatch(da, rt, SPEC, cycle_cost=60.0)
    assert costly.rt_discharge_mw.sum() <= free.rt_discharge_mw.sum() + 1e-6
