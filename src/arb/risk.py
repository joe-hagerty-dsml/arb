"""Risk-aware dispatch: maximizing the mean is not what an operator wants.

Every solver in :mod:`arb.dispatch` maximizes expected revenue. That is the
right objective for an infinitely diversified owner facing infinitely many
repetitions, and it is the wrong one for a single merchant asset with a debt
service coverage ratio in its credit agreement. A schedule earning $40k on
average is not preferable to one earning $37k on average if the first loses
$30k in the worst 5% of outcomes and the second loses nothing: the first
breaches a covenant that the second does not, and the covenant does not care
about the mean.

The objective here is a convex combination of the mean and the conditional
value at risk,

.. math::

    \\max\\; (1-\\lambda)\\,\\mathbb{E}[R] + \\lambda\\,\\mathrm{CVaR}_\\alpha(R)

with :math:`\\lambda = 0` recovering the risk-neutral program exactly and
:math:`\\lambda = 1` maximizing the tail alone.

**Why CVaR and not VaR.** Value at risk is the :math:`(1-\\alpha)` quantile of
the revenue distribution, and it is not convex in the decision variables -
optimizing it is a mixed-integer problem, and the result ignores *how bad* the
tail beyond it is. CVaR is the mean of that tail, it is coherent in the
Artzner et al. (1999) sense, and Rockafellar & Uryasev (2000) showed it is
representable as a linear program through the auxiliary form

.. math::

    \\mathrm{CVaR}_\\alpha(R) = \\max_{\\zeta}\\;
        \\zeta - \\frac{1}{1-\\alpha}\\sum_s w_s\\,[\\zeta - R_s]_+

The maximizing :math:`\\zeta` *is* the value at risk, so the program returns
both. Linearizing :math:`[\\cdot]_+` with one non-negative variable per
scenario adds :math:`S + 1` columns to a problem that already has
:math:`O(Sn)` of them - the risk measure is nearly free, which is the whole
reason this formulation won.

**What the frontier is for.** A single :math:`\\lambda` is a guess.
:func:`risk_frontier` sweeps it and returns the mean-CVaR efficient frontier,
which turns "how risk-averse should we be" into a question about a curve
rather than a parameter. The shape is the finding: where the frontier is flat,
tail protection is cheap and should be bought; where it turns steep, it is
being paid for out of the mean.

References
----------
Rockafellar, R. T., & Uryasev, S. (2000). Optimization of conditional
value-at-risk. *Journal of Risk*, 2(3), 21-41.

Artzner, P., Delbaen, F., Eber, J.-M., & Heath, D. (1999). Coherent measures
of risk. *Mathematical Finance*, 9(3), 203-228.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from arb.ancillary import AncillaryPrices, AncillaryProduct
from arb.battery import BatterySpec
from arb.scenarios import as_price_scenarios

__all__ = ["RiskResult", "cvar_dispatch", "risk_frontier", "FrontierPoint"]


@dataclass
class RiskResult:
    """A risk-aware schedule and the distribution it produces."""

    commit_charge_mw: np.ndarray
    commit_discharge_mw: np.ndarray
    commit_awards: dict[str, np.ndarray]
    scenario_charge_mw: np.ndarray
    """``(n_scenarios, n_periods)`` - the continuation after the committed window."""
    scenario_discharge_mw: np.ndarray
    scenario_revenue: np.ndarray
    probabilities: np.ndarray
    expected_revenue: float
    cvar: float
    """Mean revenue in the worst ``1 - alpha`` of scenarios."""
    value_at_risk: float
    """The optimizing :math:`\\zeta` - the revenue quantile the tail begins at."""
    alpha: float
    risk_aversion: float
    status: str
    awards: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def tail_shortfall(self) -> float:
        """How far the tail mean sits below the overall mean, in dollars.

        The number to put beside expected revenue in any report. A strategy
        with a large shortfall is carrying risk that an average does not
        show.
        """
        return self.expected_revenue - self.cvar

    def summary(self) -> str:
        return (
            f"E[R] {self.expected_revenue:,.0f}  "
            f"CVaR{100 * self.alpha:.0f} {self.cvar:,.0f}  "
            f"VaR {self.value_at_risk:,.0f}  "
            f"shortfall {self.tail_shortfall:,.0f}  "
            f"(lambda = {self.risk_aversion:.2f})"
        )


def _weights(probabilities: np.ndarray | None, S: int) -> np.ndarray:
    w = np.full(S, 1.0 / S) if probabilities is None else np.asarray(probabilities, dtype=float)
    if len(w) != S:
        raise ValueError(f"probabilities has length {len(w)}, expected {S}")
    if np.any(w < 0):
        raise ValueError("probabilities must be non-negative")
    if not np.isclose(w.sum(), 1.0):
        raise ValueError("probabilities must sum to 1")
    return w


def cvar_dispatch(
    scenarios,
    spec: BatterySpec,
    commit_h: int = 1,
    *,
    alpha: float = 0.95,
    risk_aversion: float = 0.5,
    soc0: float = 0.5,
    terminal_soc: float | None = None,
    cycle_cost: float = 0.0,
    probabilities: np.ndarray | None = None,
    products: tuple[AncillaryProduct, ...] = (),
    as_prices: AncillaryPrices | None = None,
    as_commit_h: int | None = None,
) -> RiskResult:
    """Mean-CVaR dispatch with scenario recourse and ancillary co-optimization.

    Parameters
    ----------
    scenarios:
        A ``filt.ScenarioSet`` of energy prices (as ``nodal`` emits) or an
        array shaped ``(n_scenarios, n_periods)``.
    commit_h:
        Periods of *physical* operation committed here and now. Decisions
        inside this window are forced equal across scenarios - the operator
        does not yet know which future arrives - and everything after it
        adapts. This is the non-anticipativity constraint, and leaving it out
        is how a stochastic program quietly becomes a perfect-foresight one.
    alpha:
        Tail probability for CVaR. ``0.95`` measures the mean of the worst 5%
        of scenarios.
    risk_aversion:
        :math:`\\lambda` in :math:`(1-\\lambda)\\mathbb{E}[R] + \\lambda\\,
        \\mathrm{CVaR}`. Zero reproduces risk-neutral dispatch exactly, which
        the test suite asserts rather than assumes.
    products, as_prices:
        Ancillary products to co-optimize. Awards are subject to the same
        headroom and energy-sufficiency constraints as in
        :func:`arb.dispatch.dispatch`.
    as_commit_h:
        Periods over which ancillary awards are non-anticipative. Defaults to
        the **whole horizon**, which is the realistic choice: capacity is sold
        in a day-ahead auction and the award cannot be revised once real-time
        prices are known. Setting it shorter lets the model re-bid capacity
        with hindsight and inflates ancillary revenue accordingly.

    Returns
    -------
    RiskResult
        The committed schedule, the per-scenario continuation, and the mean,
        CVaR and VaR of the resulting revenue distribution.

    Notes
    -----
    State of charge is an explicit variable with a sparse one-row-per-period
    balance equality, as in :func:`arb.dispatch.dispatch`, rather than the
    dense cumulative-sum formulation. With :math:`S` scenarios the dense form
    costs :math:`O(Sn^2)` non-zeros, so the difference stops being academic
    around a 48-hour horizon with a few dozen scenarios.
    """
    rt = as_price_scenarios(scenarios)
    S, n = rt.shape
    if not 1 <= commit_h <= n:
        raise ValueError(f"commit_h must lie in [1, {n}]")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly inside (0, 1)")
    if not 0.0 <= risk_aversion <= 1.0:
        raise ValueError("risk_aversion must lie in [0, 1]")
    if cycle_cost < 0:
        raise ValueError("cycle_cost must be non-negative")
    if not 0.0 <= soc0 <= 1.0:
        raise ValueError("soc0 is a fraction of capacity")
    as_commit = n if as_commit_h is None else int(as_commit_h)
    if products and not 1 <= as_commit <= n:
        raise ValueError(f"as_commit_h must lie in [1, {n}]")

    w = _weights(probabilities, S)
    k = len(products)
    E, P = spec.energy_mwh, spec.power_mw
    e0 = soc0 * E
    e_lo, e_hi = spec.soc_min * E, spec.soc_max * E
    prices_for = as_prices or AncillaryPrices({})

    # Layout: for each scenario, [charge(n) | discharge(n) | soc(n) | awards(k*n)],
    # then the CVaR auxiliaries u(S) and zeta.
    per = 3 * n + k * n
    n_var = S * per + S + 1
    i_u = S * per
    i_zeta = n_var - 1

    def base(s: int) -> int:
        return s * per

    # ---- revenue coefficients, per scenario, as a dense row ----------------
    # rev_s . x_s = revenue in scenario s. Reused by the objective and by the
    # CVaR rows, so the two cannot drift apart.
    rev = np.zeros((S, per))
    for s in range(S):
        p = rt[s]
        rev[s, 0:n] = -p
        rev[s, n : 2 * n] = p - cycle_cost
        for j, prod in enumerate(products):
            pi = prices_for.get(prod.name, n)
            deployed = prod.deploy_fraction * prod.duration_h
            sign = 1.0 if prod.direction == "up" else -1.0
            off = 3 * n + j * n
            rev[s, off : off + n] = pi + p * deployed * sign

    # ---- objective ---------------------------------------------------------
    # A tiny floor on the mean weight breaks ties lexicographically. At
    # lambda = 1 the CVaR objective is indifferent among every schedule
    # achieving the same tail, and an LP will return whichever vertex it
    # reaches first - frequently one that gives away thousands of dollars of
    # expected revenue for nothing. The floor makes it return the best mean
    # among the CVaR-optimal schedules, at a distortion of one part in a
    # million.
    mean_weight = max(1.0 - risk_aversion, 1e-6)
    obj = np.zeros(n_var)
    for s in range(S):
        obj[base(s) : base(s) + per] = -mean_weight * w[s] * rev[s]
    obj[i_u : i_u + S] = risk_aversion * w / (1.0 - alpha)
    obj[i_zeta] = -risk_aversion

    # ---- SOC balance, per scenario ----------------------------------------
    rows, cols, vals, b_eq = [], [], [], []
    r = 0
    for s in range(S):
        b = base(s)
        for t in range(n):
            rows += [r, r, r]
            cols += [b + 2 * n + t, b + t, b + n + t]
            vals += [1.0, -spec.eta_charge, 1.0 / spec.eta_discharge]
            if t > 0:
                rows.append(r)
                cols.append(b + 2 * n + t - 1)
                vals.append(-1.0)
            b_eq.append(e0 if t == 0 else 0.0)
            r += 1

    # ---- non-anticipativity ------------------------------------------------
    # Energy decisions over the committed window, and ancillary awards over
    # the auction window, must not depend on the scenario.
    for s in range(1, S):
        for t in range(commit_h):
            for leg in (0, n):
                rows += [r, r]
                cols += [base(0) + leg + t, base(s) + leg + t]
                vals += [1.0, -1.0]
                b_eq.append(0.0)
                r += 1
        for j in range(k):
            for t in range(as_commit):
                off = 3 * n + j * n + t
                rows += [r, r]
                cols += [base(0) + off, base(s) + off]
                vals += [1.0, -1.0]
                b_eq.append(0.0)
                r += 1

    A_eq = sparse.csr_matrix((vals, (rows, cols)), shape=(r, n_var))
    b_eq_arr = np.asarray(b_eq, dtype=float)

    # ---- inequalities: headroom, sufficiency, CVaR -------------------------
    ub_rows, ub_cols, ub_vals, b_ub = [], [], [], []
    r = 0

    def add(entries, rhs):
        nonlocal r
        for col, val in entries:
            ub_rows.append(r)
            ub_cols.append(col)
            ub_vals.append(val)
        b_ub.append(rhs)
        r += 1

    up_idx = [j for j, q in enumerate(products) if q.direction == "up"]
    dn_idx = [j for j, q in enumerate(products) if q.direction == "down"]
    for s in range(S):
        b = base(s)
        for t in range(n):
            up = [(b + 3 * n + j * n + t, 1.0) for j in up_idx]
            dn = [(b + 3 * n + j * n + t, 1.0) for j in dn_idx]
            add([(b + n + t, 1.0), (b + t, -1.0), *up], P)
            add([(b + t, 1.0), (b + n + t, -1.0), *dn], P)
            if up:
                need = [
                    (b + 3 * n + j * n + t, products[j].duration_h / spec.eta_discharge)
                    for j in up_idx
                ]
                add([(b + 2 * n + t, -1.0), *need], -e_lo)
            if dn:
                room = [
                    (b + 3 * n + j * n + t, products[j].duration_h * spec.eta_charge)
                    for j in dn_idx
                ]
                add([(b + 2 * n + t, 1.0), *room], e_hi)

    # CVaR: zeta - R_s - u_s <= 0
    if risk_aversion > 0:
        for s in range(S):
            entries = [(i_zeta, 1.0), (i_u + s, -1.0)]
            entries += [(base(s) + c, -float(v)) for c, v in enumerate(rev[s]) if v != 0.0]
            add(entries, 0.0)

    A_ub = sparse.csr_matrix((ub_vals, (ub_rows, ub_cols)), shape=(r, n_var))
    b_ub_arr = np.asarray(b_ub, dtype=float)

    # ---- bounds ------------------------------------------------------------
    bounds: list[tuple[float, float | None]] = []
    for _ in range(S):
        bounds += [(0.0, P)] * n + [(0.0, P)] * n + [(e_lo, e_hi)] * n + [(0.0, P)] * (k * n)
    bounds += [(0.0, None)] * S
    bounds.append((None, None))

    if terminal_soc is not None:
        if not 0.0 <= terminal_soc <= 1.0:
            raise ValueError("terminal_soc is a fraction of capacity")
        target = terminal_soc * E
        for s in range(S):
            bounds[base(s) + 2 * n + n - 1] = (target, target)

    res = linprog(
        obj,
        A_ub=A_ub,
        b_ub=b_ub_arr,
        A_eq=A_eq,
        b_eq=b_eq_arr,
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"CVaR dispatch LP failed: {res.message}")

    x = res.x
    sc = np.empty((S, n))
    sd = np.empty((S, n))
    scen_rev = np.empty(S)
    awards: dict[str, np.ndarray] = {}
    for s in range(S):
        b = base(s)
        sc[s] = x[b : b + n]
        sd[s] = x[b + n : b + 2 * n]
        scen_rev[s] = float(rev[s] @ x[b : b + per])
    for j, prod in enumerate(products):
        off = base(0) + 3 * n + j * n
        awards[prod.name] = x[off : off + n]

    expected = float(w @ scen_rev)
    zeta = float(x[i_zeta])
    if risk_aversion > 0:
        cvar = float(zeta - (w @ np.maximum(zeta - scen_rev, 0.0)) / (1.0 - alpha))
    else:
        # zeta is unconstrained when lambda is zero, so report the measured
        # tail rather than a meaningless optimizer artifact.
        zeta = float(np.quantile(scen_rev, 1.0 - alpha))
        cvar = _empirical_cvar(scen_rev, w, alpha)

    return RiskResult(
        commit_charge_mw=sc[0, :commit_h],
        commit_discharge_mw=sd[0, :commit_h],
        commit_awards={name: a[:commit_h] for name, a in awards.items()},
        scenario_charge_mw=sc,
        scenario_discharge_mw=sd,
        scenario_revenue=scen_rev,
        probabilities=w,
        expected_revenue=expected,
        cvar=cvar,
        value_at_risk=zeta,
        alpha=alpha,
        risk_aversion=risk_aversion,
        status=res.message,
        awards=awards,
    )


def _empirical_cvar(revenue: np.ndarray, w: np.ndarray, alpha: float) -> float:
    """Weighted mean of the worst ``1 - alpha`` of the revenue distribution.

    Walks the sorted scenarios accumulating probability, and takes a partial
    weight from the scenario that straddles the threshold - without that the
    estimate jumps discontinuously as ``alpha`` crosses a scenario boundary,
    which makes a frontier look like a staircase.
    """
    order = np.argsort(revenue)
    r, p = revenue[order], w[order]
    budget = 1.0 - alpha
    taken, total = 0.0, 0.0
    for value, prob in zip(r, p, strict=True):
        if taken >= budget:
            break
        use = min(prob, budget - taken)
        total += use * value
        taken += use
    return float(total / taken) if taken > 0 else float(r[0])


@dataclass(frozen=True)
class FrontierPoint:
    """One point on the mean-CVaR efficient frontier."""

    risk_aversion: float
    expected_revenue: float
    cvar: float
    value_at_risk: float

    @property
    def mean_given_up(self) -> float:
        """Dollars of expected revenue forgone against the risk-neutral point.

        Filled in by :func:`risk_frontier`, which knows the risk-neutral
        reference; zero at ``risk_aversion = 0`` by construction.
        """
        return self._mean_given_up

    _mean_given_up: float = 0.0


def risk_frontier(
    scenarios,
    spec: BatterySpec,
    commit_h: int = 1,
    *,
    alpha: float = 0.95,
    lambdas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0),
    **kwargs,
) -> list[FrontierPoint]:
    """Sweep risk aversion and return the mean-CVaR efficient frontier.

    The curve answers the question a single :math:`\\lambda` cannot: *what does
    tail protection cost?* Each point reports expected revenue and CVaR, and
    the gap to the risk-neutral expected revenue is the premium being paid.

    Read the shape rather than any single point. A frontier that is flat near
    :math:`\\lambda = 0` means the first slice of tail protection is nearly
    free - a schedule exists that gives up almost nothing on average and loses
    much less in the worst cases, and declining it is simply leaving a free
    option on the table. Where the curve turns, protection starts being paid
    for out of the mean, and that is a judgment call rather than an
    optimization.
    """
    points: list[FrontierPoint] = []
    reference: float | None = None
    for lam in lambdas:
        result = cvar_dispatch(
            scenarios, spec, commit_h, alpha=alpha, risk_aversion=float(lam), **kwargs
        )
        if reference is None:
            reference = result.expected_revenue
        points.append(
            FrontierPoint(
                risk_aversion=float(lam),
                expected_revenue=result.expected_revenue,
                cvar=result.cvar,
                value_at_risk=result.value_at_risk,
                _mean_given_up=reference - result.expected_revenue,
            )
        )
    return points
