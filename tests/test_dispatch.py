import numpy as np
import pytest

from arb.battery import BatterySpec
from arb.dispatch import perfect_foresight
from arb.metrics import capture_rate

SPEC = BatterySpec(power_mw=25.0, energy_mwh=100.0, eta_charge=0.92, eta_discharge=0.92)


def test_buys_low_and_sells_high():
    prices = np.array([10.0] * 4 + [200.0] * 4)
    res = perfect_foresight(prices, SPEC, soc0=0.05)
    assert res.revenue > 0
    assert res.charge_mw[:4].sum() > 0
    assert res.discharge_mw[4:].sum() > 0
    assert res.charge_mw[4:].sum() < 1e-6


def test_flat_prices_earn_nothing_when_inventory_is_returned():
    """With a terminal SOC constraint, round-trip loss makes cycling pointless."""
    res = perfect_foresight(np.full(24, 40.0), SPEC, soc0=0.5, terminal_soc=0.5)
    assert res.revenue < 1e-6


def test_unconstrained_run_liquidates_initial_inventory():
    """Documents a real artifact: with no terminal constraint the LP simply
    sells whatever it started with, inflating revenue in flat markets. Storage
    studies that omit the constraint are usually booking this."""
    res = perfect_foresight(np.full(24, 40.0), SPEC, soc0=0.5)
    assert res.revenue > 0
    assert res.charge_mw.sum() < 1e-6
    assert res.soc_mwh[-1] < 0.5 * SPEC.energy_mwh


def test_respects_power_and_energy_limits():
    rng = np.random.default_rng(0)
    res = perfect_foresight(rng.uniform(0, 300, 48), SPEC, soc0=0.5)
    assert res.charge_mw.max() <= SPEC.power_mw + 1e-6
    assert res.discharge_mw.max() <= SPEC.power_mw + 1e-6
    assert res.soc_mwh.min() >= SPEC.soc_min * SPEC.energy_mwh - 1e-6
    assert res.soc_mwh.max() <= SPEC.soc_max * SPEC.energy_mwh + 1e-6


def test_cycle_cost_reduces_throughput():
    prices = np.tile([10.0] * 6 + [90.0] * 6, 4)
    free = perfect_foresight(prices, SPEC, cycle_cost=0.0)
    costly = perfect_foresight(prices, SPEC, cycle_cost=40.0)
    assert costly.discharge_mw.sum() <= free.discharge_mw.sum() + 1e-6


def test_terminal_soc_constraint_binds():
    prices = np.array([10.0] * 6 + [500.0] * 6)
    res = perfect_foresight(prices, SPEC, soc0=0.5, terminal_soc=0.5)
    assert abs(res.soc_mwh[-1] - 0.5 * SPEC.energy_mwh) < 1e-4


def test_capture_rate_of_perfect_foresight_is_one():
    prices = np.tile([15.0] * 6 + [120.0] * 6, 3)
    pf = perfect_foresight(prices, SPEC).revenue
    assert abs(capture_rate(pf, pf) - 1.0) < 1e-12
    with pytest.raises(ValueError):
        capture_rate(10.0, 0.0)
