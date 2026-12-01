"""Dispatch optimization.

Three solvers, all linear programs over the same battery physics:

``perfect_foresight``
    Known prices, no uncertainty. The denominator every other strategy is
    scored against.
``dispatch``
    Energy arbitrage co-optimized with ancillary capacity awards, subject to
    headroom and energy-sufficiency requirements.
``stochastic_dispatch``
    Two-stage, two-settlement: a day-ahead schedule chosen here-and-now, with
    real-time recourse that differs by price scenario.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from arb.ancillary import AncillaryPrices, AncillaryProduct
from arb.battery import BatterySpec
from arb.scenarios import as_price_scenarios


@dataclass
class DispatchResult:
    """Schedule and economics of a solved dispatch problem."""

    charge_mw: np.ndarray
    discharge_mw: np.ndarray
    soc_mwh: np.ndarray
    revenue: float
    status: str
    awards: dict[str, np.ndarray] = field(default_factory=dict)
    energy_revenue: float = 0.0
    as_revenue: float = 0.0
    degradation_cost: float = 0.0

    @property
    def net_mw(self) -> np.ndarray:
        """Positive is injection to the grid."""
        return self.discharge_mw - self.charge_mw

    @property
    def throughput_mwh(self) -> float:
        return float(self.discharge_mw.sum())


def _soc_matrix(n: int, spec: BatterySpec, n_extra_cols: int = 0) -> np.ndarray:
    """Lower-triangular map from (charge, discharge) decisions to SOC change.

    Row ``t`` gives the cumulative energy added to the battery through period
    ``t``: charging is credited at ``eta_charge``, discharging debited at
    ``1 / eta_discharge``, so round-trip loss cannot be skipped.
    """
    tri = np.tril(np.ones((n, n)))
    blocks = [spec.eta_charge * tri, -tri / spec.eta_discharge]
    if n_extra_cols:
        blocks.append(np.zeros((n, n_extra_cols)))
    return np.hstack(blocks)


def perfect_foresight(
    prices: np.ndarray,
    spec: BatterySpec,
    soc0: float = 0.5,
    terminal_soc: float | None = None,
    cycle_cost: float = 0.0,
) -> DispatchResult:
    """Maximize arbitrage revenue given known prices.

    ``cycle_cost`` is charged per MWh discharged, standing in for degradation.
    With no ``terminal_soc`` the optimizer will sell whatever it started with;
    pass ``terminal_soc=soc0`` to measure arbitrage alone.
    """
    return dispatch(prices, spec, soc0=soc0, terminal_soc=terminal_soc, cycle_cost=cycle_cost)


def dispatch(
    prices: np.ndarray,
    spec: BatterySpec,
    soc0: float = 0.5,
    terminal_soc: float | None = None,
    cycle_cost: float = 0.0,
    products: tuple[AncillaryProduct, ...] = (),
    as_prices: AncillaryPrices | None = None,
) -> DispatchResult:
    """Energy arbitrage co-optimized with ancillary capacity awards.

    Awards are constrained two ways, and both matter:

    * **Headroom** - committed capacity plus net power must stay inside the
      inverter rating.
    * **Energy sufficiency** - an upward award must be backed by enough stored
      energy to sustain it for the product's ``duration_h``, and a downward
      award by enough empty space. This is what prevents a 1-hour battery from
      selling 4-hour reserve.
    """
    p = np.asarray(prices, dtype=float)
    n = len(p)
    if n == 0:
        raise ValueError("prices must be non-empty")
    if not 0.0 <= soc0 <= 1.0:
        raise ValueError("soc0 is a fraction of capacity")
    if cycle_cost < 0:
        raise ValueError("cycle_cost must be non-negative")

    k = len(products)
    n_var = 2 * n + k * n
    E, P = spec.energy_mwh, spec.power_mw
    e0 = soc0 * E
    e_lo, e_hi = spec.soc_min * E, spec.soc_max * E
    prices_for = as_prices or AncillaryPrices({})

    # objective: minimize negative profit
    obj = np.zeros(n_var)
    obj[:n] = p  # buying energy costs money
    obj[n : 2 * n] = -(p - cycle_cost)  # selling earns, less degradation
    for j, prod in enumerate(products):
        pi = prices_for.get(prod.name, n)
        deployed = prod.deploy_fraction * prod.duration_h
        energy_value = p * deployed * (1.0 if prod.direction == "up" else -1.0)
        obj[2 * n + j * n : 2 * n + (j + 1) * n] = -(pi + energy_value)

    L = _soc_matrix(n, spec, k * n)
    rows: list[np.ndarray] = [L, -L]
    rhs: list[np.ndarray] = [np.full(n, e_hi - e0), np.full(n, e0 - e_lo)]

    eye = np.eye(n)
    zero = np.zeros((n, n))
    # headroom: net injection plus upward awards within rating, and the mirror
    rows.append(np.hstack([-eye, eye] + [eye if q.direction == "up" else zero for q in products]))
    rows.append(np.hstack([eye, -eye] + [eye if q.direction == "down" else zero for q in products]))
    rhs += [np.full(n, P), np.full(n, P)]

    if k:
        up_energy = np.hstack(
            [np.zeros((n, 2 * n))]
            + [
                (q.duration_h / spec.eta_discharge) * eye if q.direction == "up" else zero
                for q in products
            ]
        )
        dn_energy = np.hstack(
            [np.zeros((n, 2 * n))]
            + [
                (q.duration_h * spec.eta_charge) * eye if q.direction == "down" else zero
                for q in products
            ]
        )
        rows += [-L + up_energy, L + dn_energy]
        rhs += [np.full(n, e0 - e_lo), np.full(n, e_hi - e0)]

    A_ub = np.vstack(rows)
    b_ub = np.concatenate(rhs)

    A_eq = b_eq = None
    if terminal_soc is not None:
        if not 0.0 <= terminal_soc <= 1.0:
            raise ValueError("terminal_soc is a fraction of capacity")
        A_eq = L[-1:, :]
        b_eq = np.array([terminal_soc * E - e0])

    res = linprog(
        obj,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=[(0.0, P)] * n_var,
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"dispatch LP failed: {res.message}")

    x = res.x
    charge, discharge = x[:n], x[n : 2 * n]
    awards = {q.name: x[2 * n + j * n : 2 * n + (j + 1) * n] for j, q in enumerate(products)}
    soc = np.cumsum(spec.eta_charge * charge - discharge / spec.eta_discharge) + e0

    energy_rev = float(np.sum(p * (discharge - charge)))
    as_rev = 0.0
    for q in products:
        pi = prices_for.get(q.name, n)
        deployed = q.deploy_fraction * q.duration_h
        sign = 1.0 if q.direction == "up" else -1.0
        as_rev += float(np.sum((pi + p * deployed * sign) * awards[q.name]))
    degr = float(cycle_cost * discharge.sum())

    return DispatchResult(
        charge_mw=charge,
        discharge_mw=discharge,
        soc_mwh=soc,
        revenue=energy_rev + as_rev - degr,
        status=res.message,
        awards=awards,
        energy_revenue=energy_rev,
        as_revenue=as_rev,
        degradation_cost=degr,
    )


@dataclass
class StochasticResult:
    """First-stage schedule plus the recourse it implies."""

    da_charge_mw: np.ndarray
    da_discharge_mw: np.ndarray
    rt_charge_mw: np.ndarray  # (n_scenarios, n_periods)
    rt_discharge_mw: np.ndarray
    expected_revenue: float
    scenario_revenue: np.ndarray
    status: str

    @property
    def da_net_mw(self) -> np.ndarray:
        return self.da_discharge_mw - self.da_charge_mw


def stochastic_dispatch(
    da_prices: np.ndarray,
    rt_scenarios: np.ndarray,
    spec: BatterySpec,
    soc0: float = 0.5,
    terminal_soc: float | None = None,
    cycle_cost: float = 0.0,
    probabilities: np.ndarray | None = None,
    fixed_da: tuple[np.ndarray, np.ndarray] | None = None,
) -> StochasticResult:
    """Two-stage, two-settlement dispatch.

    The day-ahead schedule is a single here-and-now decision settled at
    ``da_prices``. Physical operation adapts per scenario and is settled at
    real-time prices on the *deviation* from the day-ahead position - the
    structure an actual storage desk faces.

    Parameters
    ----------
    rt_scenarios:
        A ``filt.ScenarioSet`` of prices (as emitted by ``nodal``) or an array
        shaped ``(n_scenarios, n_periods)``.
    fixed_da:
        Pin the first stage to a given ``(charge, discharge)`` schedule and
        optimize recourse only. Used to evaluate a deterministic plan under
        uncertainty, which is how the value of the stochastic solution is
        measured.
    """
    da = np.asarray(da_prices, dtype=float)
    rt = as_price_scenarios(rt_scenarios)
    n = len(da)
    S = rt.shape[0]
    if rt.shape[1] != n:
        raise ValueError(f"rt_scenarios has {rt.shape[1]} periods, da_prices has {n}")
    if cycle_cost < 0:
        raise ValueError("cycle_cost must be non-negative")

    w = np.full(S, 1.0 / S) if probabilities is None else np.asarray(probabilities, dtype=float)
    if len(w) != S:
        raise ValueError("probabilities must match the number of scenarios")
    if not np.isclose(w.sum(), 1.0):
        raise ValueError("probabilities must sum to 1")

    E, P = spec.energy_mwh, spec.power_mw
    e0 = soc0 * E
    e_lo, e_hi = spec.soc_min * E, spec.soc_max * E

    # variables: [da_c(n), da_d(n)] then per scenario [c(n), d(n)]
    n_var = 2 * n + S * 2 * n
    obj = np.zeros(n_var)
    exp_rt = w @ rt
    obj[:n] = da - exp_rt  # day-ahead purchase, bought back in RT
    obj[n : 2 * n] = -(da - exp_rt)  # day-ahead sale
    for s in range(S):
        off = 2 * n + s * 2 * n
        obj[off : off + n] = w[s] * rt[s]
        obj[off + n : off + 2 * n] = -w[s] * (rt[s] - cycle_cost)

    tri = np.tril(np.ones((n, n)))
    soc_block = sparse.csr_matrix(np.hstack([spec.eta_charge * tri, -tri / spec.eta_discharge]))

    rows, rhs = [], []
    for s in range(S):
        mid = [sparse.csr_matrix((n, 2 * n)) for _ in range(S)]
        mid[s] = soc_block
        block = sparse.hstack([sparse.csr_matrix((n, 2 * n))] + mid, format="csr")
        rows += [block, -block]
        rhs += [np.full(n, e_hi - e0), np.full(n, e0 - e_lo)]

    A_ub = sparse.vstack(rows, format="csr")
    b_ub = np.concatenate(rhs)

    eq_rows, eq_rhs = [], []
    if terminal_soc is not None:
        for s in range(S):
            mid = [sparse.csr_matrix((1, 2 * n)) for _ in range(S)]
            mid[s] = soc_block[-1]
            eq_rows.append(sparse.hstack([sparse.csr_matrix((1, 2 * n))] + mid, format="csr"))
            eq_rhs.append(terminal_soc * E - e0)

    bounds = [(0.0, P)] * n_var
    if fixed_da is not None:
        fc, fd = (np.asarray(a, dtype=float) for a in fixed_da)
        if len(fc) != n or len(fd) != n:
            raise ValueError("fixed_da schedules must match the horizon")
        for t in range(n):
            bounds[t] = (float(fc[t]), float(fc[t]))
            bounds[n + t] = (float(fd[t]), float(fd[t]))

    A_eq = sparse.vstack(eq_rows, format="csr") if eq_rows else None
    b_eq = np.array(eq_rhs) if eq_rhs else None

    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"stochastic dispatch LP failed: {res.message}")

    x = res.x
    da_c, da_d = x[:n], x[n : 2 * n]
    rt_c = np.empty((S, n))
    rt_d = np.empty((S, n))
    scen_rev = np.empty(S)
    da_net = da_d - da_c
    for s in range(S):
        off = 2 * n + s * 2 * n
        rt_c[s] = x[off : off + n]
        rt_d[s] = x[off + n : off + 2 * n]
        net = rt_d[s] - rt_c[s]
        scen_rev[s] = float(
            np.sum(da * da_net) + np.sum(rt[s] * (net - da_net)) - cycle_cost * rt_d[s].sum()
        )

    return StochasticResult(
        da_charge_mw=da_c,
        da_discharge_mw=da_d,
        rt_charge_mw=rt_c,
        rt_discharge_mw=rt_d,
        expected_revenue=float(w @ scen_rev),
        scenario_revenue=scen_rev,
        status=res.message,
    )


def value_of_stochastic_solution(
    da_prices: np.ndarray,
    rt_scenarios: np.ndarray,
    spec: BatterySpec,
    **kw,
) -> dict[str, float]:
    """VSS: what adapting to uncertainty is worth versus planning on the mean.

    Solves the stochastic program, then solves a deterministic program on mean
    real-time prices, pins that schedule as the first stage, and re-optimizes
    recourse. The difference is the value of the stochastic solution; it cannot
    be negative, and a near-zero value is itself a finding - it says the
    uncertainty does not change the decision.
    """
    rt = as_price_scenarios(rt_scenarios)
    stoch = stochastic_dispatch(da_prices, rt, spec, **kw)

    mean_plan = dispatch(
        rt.mean(axis=0),
        spec,
        soc0=kw.get("soc0", 0.5),
        terminal_soc=kw.get("terminal_soc"),
        cycle_cost=kw.get("cycle_cost", 0.0),
    )
    ev = stochastic_dispatch(
        da_prices, rt, spec, fixed_da=(mean_plan.charge_mw, mean_plan.discharge_mw), **kw
    )
    return {
        "stochastic": stoch.expected_revenue,
        "expected_value_solution": ev.expected_revenue,
        "vss": stoch.expected_revenue - ev.expected_revenue,
    }


@dataclass
class TwoStagePhysicalResult:
    """Committed near-term schedule plus scenario-dependent continuation."""

    commit_charge_mw: np.ndarray
    commit_discharge_mw: np.ndarray
    scenario_charge_mw: np.ndarray  # (n_scenarios, n_periods)
    scenario_discharge_mw: np.ndarray
    expected_revenue: float
    status: str


def two_stage_physical(
    scenarios,
    spec: BatterySpec,
    commit_h: int,
    soc0: float = 0.5,
    cycle_cost: float = 0.0,
    probabilities: np.ndarray | None = None,
) -> TwoStagePhysicalResult:
    """Here-and-now physical dispatch with scenario recourse.

    Unlike :func:`stochastic_dispatch`, which models a financial day-ahead
    position settled against real time, this commits *physical* operation for
    the next ``commit_h`` periods and lets everything after that adapt per
    scenario. Non-anticipativity is imposed as equality constraints across
    scenarios over the committed window - the committed decisions cannot
    depend on which future arrives, because the operator does not know yet.

    This is the formulation a rolling-horizon policy needs. Using the
    two-settlement program instead leaves the committed schedule unpriced
    whenever day-ahead equals the expected real-time price, and the solver is
    then free to return any schedule at all.
    """
    rt = as_price_scenarios(scenarios)
    S, n = rt.shape
    if not 1 <= commit_h <= n:
        raise ValueError("commit_h must lie in [1, horizon]")
    if cycle_cost < 0:
        raise ValueError("cycle_cost must be non-negative")

    w = np.full(S, 1.0 / S) if probabilities is None else np.asarray(probabilities, dtype=float)
    if len(w) != S:
        raise ValueError("probabilities must match the number of scenarios")
    if not np.isclose(w.sum(), 1.0):
        raise ValueError("probabilities must sum to 1")

    E, P = spec.energy_mwh, spec.power_mw
    e0 = soc0 * E
    e_lo, e_hi = spec.soc_min * E, spec.soc_max * E

    n_var = S * 2 * n
    obj = np.zeros(n_var)
    for s in range(S):
        off = s * 2 * n
        obj[off : off + n] = w[s] * rt[s]
        obj[off + n : off + 2 * n] = -w[s] * (rt[s] - cycle_cost)

    tri = np.tril(np.ones((n, n)))
    soc_block = sparse.csr_matrix(np.hstack([spec.eta_charge * tri, -tri / spec.eta_discharge]))

    rows, rhs = [], []
    for s in range(S):
        blocks = [sparse.csr_matrix((n, 2 * n)) for _ in range(S)]
        blocks[s] = soc_block
        block = sparse.hstack(blocks, format="csr")
        rows += [block, -block]
        rhs += [np.full(n, e_hi - e0), np.full(n, e0 - e_lo)]
    A_ub = sparse.vstack(rows, format="csr")
    b_ub = np.concatenate(rhs)

    # non-anticipativity over the committed window
    eq_rows = []
    for s in range(1, S):
        for t in range(commit_h):
            for leg in (0, n):
                row = np.zeros(n_var)
                row[leg + t] = 1.0
                row[s * 2 * n + leg + t] = -1.0
                eq_rows.append(sparse.csr_matrix(row))
    A_eq = sparse.vstack(eq_rows, format="csr") if eq_rows else None
    b_eq = np.zeros(len(eq_rows)) if eq_rows else None

    res = linprog(
        obj,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=[(0.0, P)] * n_var,
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"two-stage physical LP failed: {res.message}")

    x = res.x
    sc = np.empty((S, n))
    sd = np.empty((S, n))
    for s in range(S):
        off = s * 2 * n
        sc[s] = x[off : off + n]
        sd[s] = x[off + n : off + 2 * n]
    exp_rev = float(
        sum(w[s] * np.sum(rt[s] * (sd[s] - sc[s]) - cycle_cost * sd[s]) for s in range(S))
    )

    return TwoStagePhysicalResult(
        commit_charge_mw=sc[0, :commit_h],
        commit_discharge_mw=sd[0, :commit_h],
        scenario_charge_mw=sc,
        scenario_discharge_mw=sd,
        expected_revenue=exp_rev,
        status=res.message,
    )
