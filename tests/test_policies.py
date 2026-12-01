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


def test_stochastic_rolling_runs_and_respects_limits():
    from arb.policies import StochasticRolling, ensemble_forecaster

    prices = price_series(days=6, seed=11)
    policy = StochasticRolling(
        ensemble_forecaster(prices, sigma=8.0, n_scen=16),
        lookahead_h=24,
        commit_h=4,
        max_scenarios=6,
    )
    res = run_backtest(prices, SPEC, policy)
    assert 0.0 < res.capture_rate <= 1.0 + 1e-9

    run = policy.run(prices, SPEC)
    assert run.charge_mw.max() <= SPEC.power_mw + 1e-6
    assert run.soc_mwh.min() >= SPEC.soc_min * SPEC.energy_mwh - 1e-6


def test_better_ensembles_capture_more():
    from arb.policies import StochasticRolling, ensemble_forecaster

    prices = price_series(days=8, seed=12)
    sharp = run_backtest(
        prices,
        SPEC,
        StochasticRolling(
            ensemble_forecaster(prices, sigma=2.0, n_scen=16), 24, 4, max_scenarios=6
        ),
    ).capture_rate
    noisy = run_backtest(
        prices,
        SPEC,
        StochasticRolling(
            ensemble_forecaster(prices, sigma=25.0, n_scen=16), 24, 4, max_scenarios=6
        ),
    ).capture_rate
    assert sharp > noisy


def test_parallel_backtest_matches_serial():
    """Spreading block oracles across processes must not change the answer."""
    prices = price_series(days=95, seed=21)
    policy = RollingIntrinsic(perfect_forecaster(prices), 36, 1)
    serial = run_backtest(prices, SPEC, policy, n_jobs=1)
    parallel = run_backtest(prices, SPEC, policy, n_jobs=4)
    assert abs(serial.capture_rate - parallel.capture_rate) < 1e-12
    assert len(serial.block_capture) == len(parallel.block_capture)
    for a, b in zip(serial.block_capture, parallel.block_capture, strict=True):
        assert abs(a - b) < 1e-12
