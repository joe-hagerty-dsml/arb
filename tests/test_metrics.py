"""Metric tests, including the ones that keep a benchmark from being misread."""

import numpy as np
import pytest

from arb.battery import BatterySpec
from arb.dispatch import perfect_foresight
from arb.metrics import (
    RevenueStack,
    annualize,
    capture_rate,
    equivalent_full_cycles,
    realized_round_trip,
    tb_spread,
)

SPEC = BatterySpec(power_mw=50.0, energy_mwh=200.0)


def daily(days=30, seed=0):
    rng = np.random.default_rng(seed)
    hours = np.arange(24 * days) % 24
    return 30.0 + 25.0 * np.sin(2 * np.pi * (hours - 8) / 24) + rng.normal(0.0, 10.0, hours.size)


# ----------------------------------------------------------------------
# capture rate
# ----------------------------------------------------------------------
def test_capture_rate_is_a_ratio():
    assert capture_rate(85.0, 100.0) == pytest.approx(0.85)


def test_capture_rate_refuses_a_non_positive_denominator():
    with pytest.raises(ValueError, match="must be positive"):
        capture_rate(10.0, 0.0)


# ----------------------------------------------------------------------
# TB spread
# ----------------------------------------------------------------------
def test_tb_spread_on_a_known_day():
    prices = np.array([10.0, 20.0, 30.0, 40.0] * 6)  # 24 periods
    # top 2 of the sorted day are both 40, bottom 2 both 10
    assert tb_spread(prices, duration_h=2, periods_per_day=24) == pytest.approx(30.0)


def test_shorter_windows_capture_wider_spreads():
    """TB2 >= TB4 always: a narrower window selects more extreme hours."""
    prices = daily()
    assert tb_spread(prices, 2) >= tb_spread(prices, 4)


def test_efficiency_adjustment_scales_with_the_charging_price_not_the_spread():
    """The correction is p_low * (1/eta - 1), which is what makes a market
    with near-zero bottom hours almost unaffected by efficiency."""
    eta = 0.85
    cheap = np.array([0.0] * 12 + [100.0] * 12)
    expensive = np.array([40.0] * 12 + [140.0] * 12)  # same $100 spread
    cheap_gap = tb_spread(cheap, 2) - tb_spread(cheap, 2, round_trip=eta)
    expensive_gap = tb_spread(expensive, 2) - tb_spread(expensive, 2, round_trip=eta)
    assert cheap_gap == pytest.approx(0.0)
    assert expensive_gap == pytest.approx(40.0 * (1 / eta - 1), rel=1e-9)


def test_tb_spread_bounds_what_a_real_battery_achieves():
    """TB2 is an upper bound on per-MWh margin, not a revenue target.

    The LP faces power limits, state-of-charge continuity and efficiency, so
    its realized margin per MWh discharged must come in below the unadjusted
    benchmark.
    """
    prices = daily(days=30)
    result = perfect_foresight(prices, SPEC, soc0=0.5, terminal_soc=0.5)
    realized_margin = result.revenue / result.discharge_mw.sum()
    assert realized_margin < tb_spread(prices, int(SPEC.duration_h))


def test_tb_spread_rejects_an_impossible_window():
    with pytest.raises(ValueError, match="without overlap"):
        tb_spread(daily(), duration_h=13, periods_per_day=24)


def test_tb_spread_needs_a_full_day():
    with pytest.raises(ValueError, match="one day"):
        tb_spread(np.arange(10.0), duration_h=2, periods_per_day=24)


# ----------------------------------------------------------------------
# throughput
# ----------------------------------------------------------------------
def test_equivalent_full_cycles_counts_whole_cycles():
    assert equivalent_full_cycles(400.0, SPEC) == pytest.approx(2.0)


def test_realized_round_trip_equals_nameplate_on_a_closed_window():
    """With no self-discharge and a terminal SOC equal to the start, every
    charged megawatt-hour is sold, so the realized figure is the nameplate
    one. A deviation from it is therefore a signal about the window, not
    about the battery."""
    prices = daily(days=10)
    r = perfect_foresight(prices, SPEC, soc0=0.5, terminal_soc=0.5)
    realized = realized_round_trip(r.charge_mw.sum(), r.discharge_mw.sum())
    assert realized == pytest.approx(SPEC.round_trip, rel=1e-6)


def test_realized_round_trip_falls_when_the_window_ends_charged():
    """Energy left in the battery has been bought and not yet sold."""
    prices = daily(days=10)
    r = perfect_foresight(prices, SPEC, soc0=0.2, terminal_soc=0.8)
    realized = realized_round_trip(r.charge_mw.sum(), r.discharge_mw.sum())
    assert realized < SPEC.round_trip


def test_realized_round_trip_refuses_a_zero_denominator():
    with pytest.raises(ValueError, match="must be positive"):
        realized_round_trip(0.0, 10.0)


# ----------------------------------------------------------------------
# normalization
# ----------------------------------------------------------------------
def test_annualize_scales_to_a_full_year():
    assert annualize(100.0, 8760) == pytest.approx(100.0)
    assert annualize(100.0, 4380) == pytest.approx(200.0)


def test_annualize_rejects_a_degenerate_window():
    with pytest.raises(ValueError, match="must be positive"):
        annualize(1.0, 0)


def test_revenue_stack_normalizes_by_nameplate():
    stack = RevenueStack(
        energy_revenue=100_000.0,
        as_revenue=50_000.0,
        degradation_cost=10_000.0,
        spec=SPEC,
        n_periods=8760,
    )
    assert stack.gross_revenue == pytest.approx(150_000.0)
    assert stack.net_revenue == pytest.approx(140_000.0)
    assert stack.as_share == pytest.approx(1 / 3)
    assert stack.revenue_per_mw_year == pytest.approx(140_000.0 / 50.0)
    assert stack.revenue_per_mwh_year == pytest.approx(140_000.0 / 200.0)


def test_revenue_stack_handles_a_zero_gross():
    stack = RevenueStack(0.0, 0.0, 0.0, SPEC, 24)
    assert stack.as_share == 0.0


def test_revenue_stack_summary_renders():
    stack = RevenueStack(100_000.0, 50_000.0, 10_000.0, SPEC, 8760)
    text = stack.summary()
    assert "USD/MW-year" in text and "ancillary" in text
