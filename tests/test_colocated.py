"""Co-located generation and storage tests.

The constraints that distinguish a co-located battery from a standalone one -
the interconnection limit and the grid-charging share - are each verified to
actually bind, because a constraint that is present in the matrix and never
active is indistinguishable from one that is absent.
"""

import warnings

import numpy as np
import pytest

from arb.battery import BatterySpec
from arb.colocated import colocated_dispatch, generation_only_revenue

SPEC = BatterySpec(power_mw=50.0, energy_mwh=200.0)

# A realistic degradation charge. Not cosmetic: with a binding grid-charging
# ratio and no cost of throughput, the model can relax the ratio by cycling
# energy pointlessly to grow its denominator, and the library warns when it
# does. Every test that is not specifically about that behavior passes one.
CYCLE_COST = 5.0


def plant(days=20, seed=0, nameplate=150.0):
    """An over-built solar plant: prices low at midday, high at the evening peak."""
    rng = np.random.default_rng(seed)
    n = 24 * days
    hours = np.arange(n) % 24
    elevation = np.clip(np.sin(np.pi * (hours - 6) / 12), 0.0, None) ** 1.2
    clearness = 1.0 / (1.0 + np.exp(-(1.1 + 0.9 * rng.standard_normal(n))))
    generation = nameplate * elevation * np.clip(clearness, 0.0, 1.0)
    prices = (
        30.0
        + 25.0 * np.sin(2 * np.pi * (hours - 8) / 24)
        - 18.0 * elevation
        + rng.normal(0.0, 8.0, n)
    )
    return prices, generation


def solve(prices, generation, spec=SPEC, **kwargs):
    kwargs.setdefault("cycle_cost", CYCLE_COST)
    kwargs.setdefault("terminal_soc", 0.5)
    return colocated_dispatch(prices, generation, spec, **kwargs)


# ----------------------------------------------------------------------
# the counterfactual
# ----------------------------------------------------------------------
def test_generation_only_clips_at_the_interconnection_limit():
    prices = np.array([50.0, 50.0, 50.0])
    generation = np.array([80.0, 120.0, 40.0])
    revenue, spilled = generation_only_revenue(prices, generation, poi_mw=100.0)
    assert revenue == pytest.approx(50.0 * (80 + 100 + 40))
    assert spilled == pytest.approx(20.0)


def test_generation_only_curtails_rather_than_paying_to_export():
    prices = np.array([-10.0, 40.0])
    generation = np.array([50.0, 50.0])
    revenue, spilled = generation_only_revenue(prices, generation, poi_mw=100.0)
    assert revenue == pytest.approx(40.0 * 50.0)
    assert spilled == pytest.approx(50.0)


# ----------------------------------------------------------------------
# the interconnection limit
# ----------------------------------------------------------------------
def test_export_never_exceeds_the_interconnection_limit():
    prices, generation = plant()
    r = solve(prices, generation, poi_mw=100.0)
    assert r.export_mw.max() <= 100.0 + 1e-6
    assert r.export_mw.min() >= -100.0 - 1e-6


def test_storage_recovers_energy_the_interconnection_could_not_pass():
    """The revenue stream a standalone model cannot see.

    Generation above the POI limit is worth nothing to the plant alone. The
    battery's first job is to store it, and that megawatt-hour costs nothing
    rather than costing the spot price.
    """
    prices, generation = plant()
    _, spill = generation_only_revenue(prices, generation, poi_mw=100.0)
    assert spill > 0, "the test fixture must actually be over-built"
    r = solve(prices, generation, poi_mw=100.0)
    assert r.recovered_mwh > 0.5 * spill


def test_a_wider_interconnection_leaves_no_spill_to_recover():
    prices, generation = plant(nameplate=150.0)
    wide = solve(prices, generation, poi_mw=200.0)
    assert wide.recovered_mwh == pytest.approx(0.0, abs=1e-6)
    # And the uplift is then pure arbitrage, which is smaller.
    tight = solve(prices, generation, poi_mw=100.0)
    assert tight.uplift_pct > wide.uplift_pct


# ----------------------------------------------------------------------
# the grid-charging constraint
# ----------------------------------------------------------------------
def test_grid_charging_share_is_capped():
    prices, generation = plant()
    for cap in (0.0, 0.25, 0.5):
        with warnings.catch_warnings():
            # Whether this particular cap and cycle cost provoke the
            # ratio-gaming warning is not what is being tested here; the cap
            # itself must hold either way.
            warnings.simplefilter("ignore", RuntimeWarning)
            r = solve(prices, generation, poi_mw=100.0, grid_charge_fraction=cap)
        assert r.grid_charge_share <= cap + 1e-6, cap


def test_the_tax_credit_constraint_costs_real_money():
    """Forbidding grid charging must reduce revenue, and by a measurable amount.

    If it did not, the constraint would not be binding and the modeling would
    be pointless. Quantifying it is the point: this is the number a tax-equity
    structure is trading against the credit.
    """
    prices, generation = plant()
    free = solve(prices, generation, poi_mw=100.0, grid_charge_fraction=1.0)
    itc = solve(prices, generation, poi_mw=100.0, grid_charge_fraction=0.25)
    none = solve(prices, generation, poi_mw=100.0, grid_charge_fraction=0.0)
    assert free.revenue > itc.revenue > none.revenue


def test_export_only_interconnection_forbids_grid_charging_entirely():
    prices, generation = plant()
    r = solve(prices, generation, poi_mw=100.0, allow_import=False)
    assert r.charge_from_grid_mw.max() == pytest.approx(0.0, abs=1e-9)
    assert r.export_mw.min() >= -1e-6


# ----------------------------------------------------------------------
# the ratio, and what it does to a model with free throughput
# ----------------------------------------------------------------------
def test_a_realistic_cycle_cost_leaves_no_simultaneous_charge_and_discharge():
    """Charging and discharging in the same hour is never operable.

    It is, however, optimal for the problem as stated when throughput is free
    and the grid-charging ratio binds - see the test below. A degradation
    charge of a few dollars per megawatt-hour removes it entirely, which is
    both the remedy and evidence that the behavior was an artifact of pricing
    throughput at zero.
    """
    prices, generation = plant()
    r = solve(prices, generation, poi_mw=100.0, grid_charge_fraction=0.25)
    charging = r.charge_from_gen_mw + r.charge_from_grid_mw
    assert float(np.minimum(charging, r.discharge_mw).sum()) < 1e-6


def test_a_binding_ratio_with_free_throughput_is_warned_about():
    """The tax-credit limit is a ratio, and a ratio can be gamed.

    With no cost of throughput the model relaxes the limit by cycling energy
    pointlessly to grow the denominator. The schedule is optimal for the
    problem as stated and absurd as operations, so it is warned about rather
    than returned silently.
    """
    prices, generation = plant()
    with pytest.warns(RuntimeWarning, match="same period"):
        colocated_dispatch(
            prices,
            generation,
            SPEC,
            poi_mw=100.0,
            grid_charge_fraction=0.25,
            cycle_cost=0.0,
            terminal_soc=0.5,
        )


def test_no_warning_when_the_ratio_cannot_bind():
    """Nothing to game when grid charging is unrestricted, so the tie-break
    for a saturated interconnection is enough even with free throughput."""
    prices, generation = plant()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = colocated_dispatch(
            prices,
            generation,
            SPEC,
            poi_mw=100.0,
            grid_charge_fraction=1.0,
            cycle_cost=0.0,
            terminal_soc=0.5,
        )
    charging = r.charge_from_gen_mw + r.charge_from_grid_mw
    assert float(np.minimum(charging, r.discharge_mw).sum()) < 1e-6


# ----------------------------------------------------------------------
# physics
# ----------------------------------------------------------------------
def test_charging_never_exceeds_available_generation():
    prices, generation = plant()
    r = solve(prices, generation, poi_mw=100.0)
    assert np.all(r.charge_from_gen_mw + r.curtailed_mw <= generation + 1e-6)


def test_one_inverter_bounds_charging_and_discharging_together():
    """Charging and discharging share a power conversion system.

    Bounding each separately - which a net-power constraint does - permits
    full-rate charge and discharge in the same hour, and something in the
    problem eventually finds a use for the free capacity.
    """
    prices, generation = plant()
    r = solve(prices, generation, poi_mw=100.0)
    total = r.charge_from_gen_mw + r.charge_from_grid_mw + r.discharge_mw
    assert total.max() <= SPEC.power_mw + 1e-6


def test_state_of_charge_stays_inside_its_limits():
    prices, generation = plant()
    r = solve(prices, generation, poi_mw=100.0)
    lo, hi = SPEC.soc_min * SPEC.energy_mwh, SPEC.soc_max * SPEC.energy_mwh
    assert r.soc_mwh.min() >= lo - 1e-6
    assert r.soc_mwh.max() <= hi + 1e-6
    assert r.soc_mwh[-1] == pytest.approx(0.5 * SPEC.energy_mwh, abs=1e-5)


def test_energy_balance_closes_every_period():
    """Export must equal generation minus storage and curtailment, exactly."""
    prices, generation = plant(days=5)
    r = solve(prices, generation, poi_mw=100.0)
    implied = (
        generation - r.charge_from_gen_mw - r.curtailed_mw + r.discharge_mw - r.charge_from_grid_mw
    )
    np.testing.assert_allclose(r.export_mw, implied, atol=1e-9)


def test_reported_revenue_matches_the_settled_flows():
    prices, generation = plant(days=5)
    with warnings.catch_warnings():
        # Accounting must close whatever schedule came back, operable or not.
        warnings.simplefilter("ignore", RuntimeWarning)
        r = solve(prices, generation, poi_mw=100.0, cycle_cost=2.0)
    settled = float(np.sum(prices * r.export_mw) - 2.0 * r.discharge_mw.sum())
    assert r.revenue == pytest.approx(settled, rel=1e-9)


def test_storage_never_makes_the_plant_worse_off():
    """With a terminal state of charge equal to the start, the generation-only
    schedule is feasible for the co-located problem, so the optimum cannot be
    below it."""
    prices, generation = plant()
    r = solve(prices, generation, poi_mw=100.0, soc0=0.5)
    assert r.uplift >= -1e-6


# ----------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------
def test_misaligned_inputs_are_rejected():
    with pytest.raises(ValueError, match="must align"):
        colocated_dispatch(np.zeros(10), np.zeros(9), SPEC, poi_mw=50.0)


def test_negative_generation_is_rejected():
    with pytest.raises(ValueError, match="cannot be negative"):
        colocated_dispatch(np.zeros(5), -np.ones(5), SPEC, poi_mw=50.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"poi_mw": 0.0}, "poi_mw"),
        ({"grid_charge_fraction": 1.5}, "grid_charge_fraction"),
        ({"cycle_cost": -1.0}, "cycle_cost"),
        ({"terminal_soc": 1.5}, "terminal_soc"),
    ],
)
def test_invalid_arguments_are_rejected(kwargs, match):
    prices, generation = plant(days=2)
    args = {"poi_mw": 100.0, **kwargs}
    with pytest.raises(ValueError, match=match):
        colocated_dispatch(prices, generation, SPEC, **args)


def test_summary_renders():
    prices, generation = plant(days=5)
    text = solve(prices, generation, poi_mw=100.0).summary()
    assert "generation-only" in text and "grid charging" in text
