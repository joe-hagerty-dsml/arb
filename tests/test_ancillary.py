import numpy as np
import pytest

from arb.ancillary import ERCOT_PRODUCTS, AncillaryPrices, AncillaryProduct
from arb.battery import BatterySpec
from arb.dispatch import dispatch

SPEC = BatterySpec(power_mw=25.0, energy_mwh=100.0)  # 4-hour battery
FLAT = np.full(24, 40.0)


def test_product_validation():
    with pytest.raises(ValueError):
        AncillaryProduct("x", "sideways", 1.0)
    with pytest.raises(ValueError):
        AncillaryProduct("x", "up", 0.0)
    with pytest.raises(ValueError):
        AncillaryProduct("x", "up", 1.0, deploy_fraction=2.0)


def test_prices_require_consistent_lengths():
    with pytest.raises(ValueError):
        AncillaryPrices({"regup": np.zeros(24), "ecrs": np.zeros(12)})


def test_untraded_product_prices_as_zero():
    assert AncillaryPrices({}).get("regup", 5).tolist() == [0.0] * 5


def test_as_awards_add_revenue():
    """With a reserve price and nothing to arbitrage, capacity still earns."""
    regup = (AncillaryProduct("regup", "up", 1.0, deploy_fraction=0.0),)
    prices = AncillaryPrices({"regup": np.full(24, 8.0)})
    without = dispatch(FLAT, SPEC, terminal_soc=0.5)
    with_as = dispatch(FLAT, SPEC, terminal_soc=0.5, products=regup, as_prices=prices)
    assert with_as.revenue > without.revenue
    assert with_as.as_revenue > 0


def test_awards_respect_inverter_headroom():
    regup = (AncillaryProduct("regup", "up", 1.0),)
    prices = AncillaryPrices({"regup": np.full(24, 50.0)})
    res = dispatch(FLAT, SPEC, products=regup, as_prices=prices)
    headroom = res.discharge_mw - res.charge_mw + res.awards["regup"]
    assert headroom.max() <= SPEC.power_mw + 1e-6


def test_energy_sufficiency_binds_for_long_duration_products():
    """A 1-hour battery cannot sell 4-hour reserve at full power."""
    short = BatterySpec(power_mw=25.0, energy_mwh=25.0, soc_min=0.0, soc_max=1.0)
    nonspin = (AncillaryProduct("nonspin", "up", duration_h=4.0),)
    prices = AncillaryPrices({"nonspin": np.full(24, 100.0)})
    res = dispatch(FLAT, short, soc0=1.0, products=nonspin, as_prices=prices)
    # 4 hours of sustained delivery from 25 MWh, derated by efficiency
    assert res.awards["nonspin"].max() <= 25.0 / 4.0 * short.eta_discharge + 1e-6


def test_full_ercot_stack_solves():
    n = 24
    rng = np.random.default_rng(0)
    prices = 30 + 20 * np.sin(np.arange(n) / 3.0)
    as_prices = AncillaryPrices({p.name: rng.uniform(2, 12, n) for p in ERCOT_PRODUCTS})
    res = dispatch(prices, SPEC, products=ERCOT_PRODUCTS, as_prices=as_prices)
    assert set(res.awards) == {p.name for p in ERCOT_PRODUCTS}
    assert res.revenue > 0
    assert res.soc_mwh.min() >= SPEC.soc_min * SPEC.energy_mwh - 1e-6
    assert res.soc_mwh.max() <= SPEC.soc_max * SPEC.energy_mwh + 1e-6
