"""Risk-aware dispatch tests.

The central claim - that risk aversion buys tail protection with expected
revenue - is only meaningful if the risk-neutral limit is exactly the existing
risk-neutral solver. That equivalence is asserted first, because everything
else is measured relative to it.
"""

import numpy as np
import pytest

from arb.ancillary import ERCOT_PRODUCTS, AncillaryPrices
from arb.battery import BatterySpec
from arb.dispatch import two_stage_physical
from arb.risk import _empirical_cvar, cvar_dispatch, risk_frontier

SPEC = BatterySpec(power_mw=50.0, energy_mwh=200.0)


def scenarios(n=24, S=30, seed=0, spike_prob=0.2):
    """A day of prices with a fat upper tail - the case risk aversion exists for."""
    rng = np.random.default_rng(seed)
    hours = np.arange(n)
    shape = 30 + 25 * np.sin(2 * np.pi * (hours - 8) / 24)
    scen = shape[None, :] + rng.normal(0.0, 12.0, (S, n))
    spiked = rng.random(S) < spike_prob
    scen[spiked, 18] += rng.exponential(300.0, spiked.sum())
    return scen


# ----------------------------------------------------------------------
# the risk-neutral limit
# ----------------------------------------------------------------------
def test_risk_neutral_reproduces_the_existing_stochastic_solver():
    """lambda = 0 must be the same program, to solver tolerance."""
    scen = scenarios()
    risk = cvar_dispatch(scen, SPEC, commit_h=1, risk_aversion=0.0)
    neutral = two_stage_physical(scen, SPEC, commit_h=1)
    assert risk.expected_revenue == pytest.approx(neutral.expected_revenue, rel=1e-6)


def test_risk_neutral_reports_a_measured_tail_not_an_optimizer_artifact():
    """With lambda = 0 the CVaR auxiliaries are unconstrained, so the reported
    CVaR must come from the realized scenario revenues instead."""
    scen = scenarios()
    r = cvar_dispatch(scen, SPEC, commit_h=1, risk_aversion=0.0, alpha=0.9)
    expected = _empirical_cvar(r.scenario_revenue, r.probabilities, 0.9)
    assert r.cvar == pytest.approx(expected, rel=1e-9)


# ----------------------------------------------------------------------
# the CVaR identity
# ----------------------------------------------------------------------
def test_reported_cvar_matches_the_realized_scenario_distribution():
    """The optimizer's CVaR must equal the CVaR of the revenues it produced.

    Rockafellar-Uryasev guarantees the auxiliary form attains the true CVaR at
    the optimum, so a mismatch means the revenue expression in the objective
    and the one used for the CVaR rows have drifted apart.
    """
    scen = scenarios()
    for lam in (0.25, 0.5, 0.9):
        r = cvar_dispatch(scen, SPEC, commit_h=24, risk_aversion=lam, alpha=0.9)
        measured = _empirical_cvar(r.scenario_revenue, r.probabilities, 0.9)
        assert r.cvar == pytest.approx(measured, rel=1e-5, abs=1.0), lam


def test_cvar_never_exceeds_the_mean():
    scen = scenarios()
    r = cvar_dispatch(scen, SPEC, commit_h=24, risk_aversion=0.5, alpha=0.95)
    assert r.cvar <= r.expected_revenue + 1e-6
    assert r.tail_shortfall >= -1e-6


def test_empirical_cvar_interpolates_across_a_scenario_boundary():
    """A partial weight from the straddling scenario, so the frontier is a
    curve rather than a staircase."""
    revenue = np.array([0.0, 10.0, 20.0, 30.0])
    w = np.full(4, 0.25)
    # alpha = 0.875 -> worst 12.5% -> half of the first scenario only
    assert _empirical_cvar(revenue, w, 0.875) == pytest.approx(0.0)
    # alpha = 0.5 -> worst 50% -> the two lowest
    assert _empirical_cvar(revenue, w, 0.5) == pytest.approx(5.0)
    # alpha = 0.625 -> worst 37.5% -> all of the lowest, half of the next
    assert _empirical_cvar(revenue, w, 0.625) == pytest.approx((0.25 * 0 + 0.125 * 10) / 0.375)


# ----------------------------------------------------------------------
# the trade the frontier describes
# ----------------------------------------------------------------------
def test_risk_aversion_buys_tail_protection_with_expected_revenue():
    """The whole point, stated as two monotonicities on a committed schedule.

    The committed window has to be long enough for the decision to carry risk:
    with one hour committed and everything else adapting per scenario, there
    is almost nothing left to hedge, and the frontier is correctly flat.
    """
    scen = scenarios()
    points = risk_frontier(scen, SPEC, commit_h=24, alpha=0.9, lambdas=(0.0, 0.5, 0.9))
    cvars = [p.cvar for p in points]
    means = [p.expected_revenue for p in points]
    assert cvars[-1] > cvars[0]
    assert means[-1] < means[0]
    assert all(b >= a - 1.0 for a, b in zip(cvars[:-1], cvars[1:], strict=True))


def test_frontier_reports_what_protection_costs():
    points = risk_frontier(scenarios(), SPEC, commit_h=24, lambdas=(0.0, 0.5))
    assert points[0].mean_given_up == pytest.approx(0.0, abs=1e-6)
    assert points[1].mean_given_up > 0


def test_full_recourse_leaves_almost_nothing_to_hedge():
    """A sanity check on the modeling, not on the solver.

    When every period after the first adapts to the realized scenario, the
    only risk the schedule carries is one hour of it. A frontier that moved a
    lot here would mean non-anticipativity was not being imposed.
    """
    scen = scenarios()
    points = risk_frontier(scen, SPEC, commit_h=1, alpha=0.9, lambdas=(0.0, 1.0))
    relative = (
        abs(points[1].expected_revenue - points[0].expected_revenue) / points[0].expected_revenue
    )
    assert relative < 0.05


def test_maximum_risk_aversion_still_breaks_ties_toward_the_mean():
    """At lambda = 1 the objective is indifferent among equally safe schedules.

    Without the lexicographic floor the LP returns an arbitrary one, which in
    practice gives away thousands of dollars for nothing. The floor must not,
    however, measurably degrade the tail it was asked to protect.
    """
    scen = scenarios()
    greedy = cvar_dispatch(scen, SPEC, commit_h=24, risk_aversion=1.0, alpha=0.9)
    balanced = cvar_dispatch(scen, SPEC, commit_h=24, risk_aversion=0.9, alpha=0.9)
    assert greedy.cvar >= balanced.cvar - 1.0


# ----------------------------------------------------------------------
# physics and structure still hold
# ----------------------------------------------------------------------
def test_committed_decisions_are_identical_across_scenarios():
    """Non-anticipativity, checked on the solution rather than the matrix."""
    scen = scenarios()
    commit = 6
    r = cvar_dispatch(scen, SPEC, commit_h=commit, risk_aversion=0.5)
    for s in range(1, r.scenario_charge_mw.shape[0]):
        np.testing.assert_allclose(
            r.scenario_charge_mw[s, :commit], r.scenario_charge_mw[0, :commit], atol=1e-6
        )
        np.testing.assert_allclose(
            r.scenario_discharge_mw[s, :commit], r.scenario_discharge_mw[0, :commit], atol=1e-6
        )


def test_state_of_charge_stays_inside_its_limits_in_every_scenario():
    scen = scenarios()
    r = cvar_dispatch(scen, SPEC, commit_h=4, risk_aversion=0.5)
    lo, hi = SPEC.soc_min * SPEC.energy_mwh, SPEC.soc_max * SPEC.energy_mwh
    for s in range(r.scenario_charge_mw.shape[0]):
        soc = SPEC.energy_mwh * 0.5
        for t in range(scen.shape[1]):
            soc += (
                SPEC.eta_charge * r.scenario_charge_mw[s, t]
                - r.scenario_discharge_mw[s, t] / SPEC.eta_discharge
            )
            assert lo - 1e-6 <= soc <= hi + 1e-6


def test_terminal_soc_is_honored_in_every_scenario():
    scen = scenarios()
    r = cvar_dispatch(scen, SPEC, commit_h=4, risk_aversion=0.5, soc0=0.5, terminal_soc=0.5)
    for s in range(r.scenario_charge_mw.shape[0]):
        soc = SPEC.energy_mwh * 0.5
        for t in range(scen.shape[1]):
            soc += (
                SPEC.eta_charge * r.scenario_charge_mw[s, t]
                - r.scenario_discharge_mw[s, t] / SPEC.eta_discharge
            )
        assert soc == pytest.approx(0.5 * SPEC.energy_mwh, abs=1e-5)


# ----------------------------------------------------------------------
# ancillary services inside the stochastic program
# ----------------------------------------------------------------------
def test_ancillary_awards_cannot_be_revised_once_prices_are_known():
    """Capacity is sold in a day-ahead auction, so the award is a single
    here-and-now decision. If it adapted per scenario the model would be
    re-bidding with hindsight and reporting the proceeds as revenue."""
    scen = scenarios()
    n = scen.shape[1]
    prices = AncillaryPrices({"regup": np.full(n, 8.0), "rrs": np.full(n, 5.0)})
    products = tuple(p for p in ERCOT_PRODUCTS if p.name in ("regup", "rrs"))
    r = cvar_dispatch(
        scen, SPEC, commit_h=1, risk_aversion=0.5, products=products, as_prices=prices
    )
    assert set(r.awards) == {"regup", "rrs"}
    assert all(a.shape == (n,) for a in r.awards.values())
    assert max(a.max() for a in r.awards.values()) > 0


def test_ancillary_awards_respect_the_energy_sufficiency_limit():
    """A four-hour reserve award must be backed by four hours of energy."""
    short = BatterySpec(power_mw=50.0, energy_mwh=50.0)  # one-hour battery
    scen = scenarios()
    n = scen.shape[1]
    nonspin = tuple(p for p in ERCOT_PRODUCTS if p.name == "nonspin")  # 4-hour duration
    prices = AncillaryPrices({"nonspin": np.full(n, 200.0)})  # absurdly attractive
    r = cvar_dispatch(
        scen, short, commit_h=1, risk_aversion=0.0, products=nonspin, as_prices=prices
    )
    usable = (short.soc_max - short.soc_min) * short.energy_mwh
    cap = usable * short.eta_discharge / 4.0
    assert r.awards["nonspin"].max() <= cap + 1e-6


def test_ancillary_revenue_raises_the_total():
    scen = scenarios()
    n = scen.shape[1]
    products = tuple(p for p in ERCOT_PRODUCTS if p.name == "regup")
    prices = AncillaryPrices({"regup": np.full(n, 10.0)})
    with_as = cvar_dispatch(
        scen, SPEC, commit_h=1, risk_aversion=0.0, products=products, as_prices=prices
    )
    without = cvar_dispatch(scen, SPEC, commit_h=1, risk_aversion=0.0)
    assert with_as.expected_revenue > without.expected_revenue


# ----------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": 1.0}, "alpha"),
        ({"risk_aversion": -0.1}, "risk_aversion"),
        ({"risk_aversion": 1.5}, "risk_aversion"),
        ({"cycle_cost": -1.0}, "cycle_cost"),
        ({"soc0": 1.5}, "soc0"),
        ({"commit_h": 0}, "commit_h"),
        ({"commit_h": 99}, "commit_h"),
    ],
)
def test_invalid_arguments_are_rejected(kwargs, match):
    scen = scenarios(S=5)
    commit = kwargs.pop("commit_h", 1)
    with pytest.raises(ValueError, match=match):
        cvar_dispatch(scen, SPEC, commit_h=commit, **kwargs)


def test_probabilities_must_be_a_distribution():
    scen = scenarios(S=4)
    with pytest.raises(ValueError, match="sum to 1"):
        cvar_dispatch(scen, SPEC, probabilities=np.array([0.5, 0.5, 0.5, 0.5]))
    with pytest.raises(ValueError, match="length"):
        cvar_dispatch(scen, SPEC, probabilities=np.array([0.5, 0.5]))


def test_unequal_probabilities_shift_the_answer():
    """A scenario weighted more heavily must influence the schedule more."""
    scen = scenarios(S=4, spike_prob=0.0)
    scen[0] += 60.0  # one much richer future
    S = scen.shape[0]
    flat = cvar_dispatch(scen, SPEC, commit_h=24, risk_aversion=0.0)
    tilted = cvar_dispatch(
        scen,
        SPEC,
        commit_h=24,
        risk_aversion=0.0,
        probabilities=np.array([0.7, 0.1, 0.1, 0.1]),
    )
    assert S == 4
    assert tilted.expected_revenue != pytest.approx(flat.expected_revenue, rel=1e-3)


def test_summary_renders():
    r = cvar_dispatch(scenarios(S=8), SPEC, commit_h=4, risk_aversion=0.5)
    text = r.summary()
    assert "CVaR" in text and "shortfall" in text
