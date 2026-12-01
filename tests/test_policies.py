import numpy as np
import pytest

from arb.backtest import run_backtest
from arb.battery import BatterySpec
from arb.policies import RollingIntrinsic, perfect_forecaster, persistence_forecaster

SPEC = BatterySpec(power_mw=25.0, energy_mwh=100.0)


def price_series(days=20, seed=0):
    rng = np.random.default_rng(seed)
    hours = np.arange(days * 24)
    shape = 35 + 25 * np.sin(2 * np.pi * (hours % 24) / 24 - 1.3)
    return shape + rng.normal(0, 4.0, hours.size)


def test_config_validation():
    with pytest.raises(ValueError):
        RollingIntrinsic(perfect_forecaster(np.ones(10)), lookahead_h=0)
    with pytest.raises(ValueError):
        RollingIntrinsic(perfect_forecaster(np.ones(10)), lookahead_h=4, commit_h=8)


def test_perfect_forecast_captures_most_of_the_upper_bound():
    """With an oracle forecast the only loss is horizon truncation."""
    prices = price_series()
    policy = RollingIntrinsic(perfect_forecaster(prices), lookahead_h=36, commit_h=1)
    res = run_backtest(prices, SPEC, policy)
    assert 0.90 <= res.capture_rate <= 1.0


def test_forecast_error_costs_capture():
    prices = price_series()
    oracle = run_backtest(
        prices, SPEC, RollingIntrinsic(perfect_forecaster(prices), 36, 1)
    ).capture_rate
    naive = run_backtest(
        prices, SPEC, RollingIntrinsic(persistence_forecaster(prices), 36, 1)
    ).capture_rate
    assert 0.0 < naive < oracle


def test_policy_respects_physical_limits():
    prices = price_series(days=10, seed=5)
    res = RollingIntrinsic(persistence_forecaster(prices), 24, 4).run(prices, SPEC)
    assert res.charge_mw.max() <= SPEC.power_mw + 1e-6
    assert res.discharge_mw.max() <= SPEC.power_mw + 1e-6
    assert res.soc_mwh.min() >= SPEC.soc_min * SPEC.energy_mwh - 1e-6
    assert res.soc_mwh.max() <= SPEC.soc_max * SPEC.energy_mwh + 1e-6


def test_longer_lookahead_helps_with_a_perfect_forecast():
    prices = price_series(days=15, seed=2)
    short = run_backtest(prices, SPEC, RollingIntrinsic(perfect_forecaster(prices), 6, 1))
    long = run_backtest(prices, SPEC, RollingIntrinsic(perfect_forecaster(prices), 48, 1))
    assert long.capture_rate >= short.capture_rate - 1e-9


def test_backtest_reports_blocks_and_summary():
    prices = price_series(days=70)
    res = run_backtest(prices, SPEC, RollingIntrinsic(perfect_forecaster(prices), 36, 1))
    assert len(res.block_capture) >= 2
    assert all(0.0 <= c <= 1.0 + 1e-9 for c in res.block_capture)
    assert "capture" in res.summary()
