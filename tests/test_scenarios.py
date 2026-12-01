import numpy as np
import pytest
from filt import ScenarioSet

from arb.scenarios import as_price_scenarios, reduce_scenarios


def test_accepts_price_scenario_set():
    ss = ScenarioSet(np.zeros((4, 12)), np.arange(12), "USD/MWh")
    assert as_price_scenarios(ss).shape == (4, 12)


def test_rejects_wrong_unit():
    ss = ScenarioSet(np.zeros((4, 12)), np.arange(12), "MW")
    with pytest.raises(ValueError, match="price ScenarioSet"):
        as_price_scenarios(ss)


def test_promotes_1d_array_and_checks_periods():
    assert as_price_scenarios(np.zeros(8)).shape == (1, 8)
    with pytest.raises(ValueError):
        as_price_scenarios(np.zeros((3, 8)), n_periods=12)


def test_reduction_preserves_probability_mass():
    rng = np.random.default_rng(0)
    scen = rng.normal(40, 10, (200, 24))
    reduced, w = reduce_scenarios(scen, k=8)
    assert reduced.shape[0] <= 8
    assert abs(w.sum() - 1.0) < 1e-12
    assert len(w) == reduced.shape[0]


def test_reduction_is_a_noop_when_k_exceeds_ensemble():
    scen = np.zeros((5, 10))
    reduced, w = reduce_scenarios(scen, k=50)
    assert reduced.shape == (5, 10)
    np.testing.assert_allclose(w, np.full(5, 0.2))


def test_reduction_keeps_the_tail():
    """A rare spike cluster must survive reduction - it is the whole point."""
    rng = np.random.default_rng(1)
    scen = rng.normal(40, 3, (100, 24))
    scen[:5, 18] += 2000.0
    reduced, w = reduce_scenarios(scen, k=6)
    assert reduced[:, 18].max() > 500.0
