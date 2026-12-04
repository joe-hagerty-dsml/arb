"""Co-located generation and storage, with the constraints that actually bind.

A battery behind the same point of interconnection as a solar or wind plant is
not the same asset as a standalone battery, and modeling it as one overstates
its revenue in two directions at once.

**The interconnection limit binds.** Most co-located projects are
over-built relative to their point-of-interconnection rating, because the
interconnection queue is the scarce resource. A 150 MW solar plant behind a
100 MW POI spills its midday peak whether or not a battery is there, and the
battery's first job is to recover that spill - energy that would otherwise be
curtailed at zero marginal cost. A standalone model has no concept of this and
values the same megawatt-hour at the market price instead of at free.

**Grid charging is restricted.** Under the US investment tax credit, a
co-located battery must take at least 75% of its charging energy from the
generator over each of its first five years to retain the full credit (26 CFR
1.48-9); many PPAs and tax-equity structures go further and forbid grid
charging outright. A model that charges from the grid whenever it is cheap is
optimizing a project that would lose its tax credit.

The program here co-optimizes both: charge from generation, charge from the
grid, discharge, and deliberate curtailment, subject to the POI limit, the
grid-charging share, and the usual battery physics. It also solves the
generation-only counterfactual, because the number that matters to a developer
is not the co-located revenue - it is the *uplift* over the plant they would
have built anyway.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from arb.battery import BatterySpec

__all__ = ["ColocatedResult", "colocated_dispatch", "generation_only_revenue"]


@dataclass
class ColocatedResult:
    """Dispatch of a co-located plant, and what the storage added."""

    charge_from_gen_mw: np.ndarray
    charge_from_grid_mw: np.ndarray
    discharge_mw: np.ndarray
    soc_mwh: np.ndarray
    curtailed_mw: np.ndarray
    export_mw: np.ndarray
    """Net flow at the point of interconnection; negative is import."""
    revenue: float
    generation_only_revenue: float
    status: str

    @property
    def uplift(self) -> float:
        """Dollars the storage added over the generator alone."""
        return self.revenue - self.generation_only_revenue

    @property
    def uplift_pct(self) -> float:
        base = self.generation_only_revenue
        return float(self.revenue / base - 1.0) if base > 0 else float("nan")

    @property
    def grid_charge_share(self) -> float:
        """Fraction of charging energy taken from the grid.

        The number the tax-equity partner checks. It must stay below the
        statutory threshold in *each* of the first five years, not on average
        across them.
        """
        total = float(self.charge_from_gen_mw.sum() + self.charge_from_grid_mw.sum())
        return float(self.charge_from_grid_mw.sum() / total) if total > 0 else 0.0

    @property
    def recovered_mwh(self) -> float:
        """Energy charged from generation that the POI could not have exported.

        Not simply the charge-from-generation total: some of that energy could
        have been sold directly and was stored for a better hour instead. This
        is only the part that was genuinely surplus to the interconnection
        limit, which is the part with a zero opportunity cost.
        """
        return self._recovered

    _recovered: float = 0.0

    def summary(self) -> str:
        return (
            f"revenue {self.revenue:,.0f} USD against {self.generation_only_revenue:,.0f} "
            f"generation-only ({self.uplift_pct:+.1%}); "
            f"curtailed {self.curtailed_mw.sum():,.0f} MWh, "
            f"recovered {self.recovered_mwh:,.0f} MWh of spill, "
            f"grid charging {100 * self.grid_charge_share:.1f}%"
        )


def generation_only_revenue(
    prices: np.ndarray, generation_mw: np.ndarray, poi_mw: float
) -> tuple[float, float]:
    """Revenue of the generator alone, and the energy it spills.

    Export is clipped at the interconnection limit; everything above it is
    curtailed. Negative prices are handled by curtailing voluntarily rather
    than paying to export, which is what a plant without a PPA floor actually
    does.
    """
    p = np.asarray(prices, dtype=float)
    g = np.asarray(generation_mw, dtype=float)
    if p.shape != g.shape:
        raise ValueError(f"prices {p.shape} and generation {g.shape} must align")
    exported = np.minimum(g, poi_mw)
    exported = np.where(p < 0, 0.0, exported)
    return float(np.sum(p * exported)), float(np.sum(g - exported))


def colocated_dispatch(
    prices: np.ndarray,
    generation_mw: np.ndarray,
    spec: BatterySpec,
    poi_mw: float,
    *,
    soc0: float = 0.5,
    terminal_soc: float | None = None,
    cycle_cost: float = 0.0,
    grid_charge_fraction: float = 0.25,
    allow_import: bool = True,
) -> ColocatedResult:
    """Co-optimize a generator and a battery behind one interconnection.

    Parameters
    ----------
    generation_mw:
        Available generation per period, before any curtailment. This is the
        resource, not the delivered energy - the difference is what the
        battery exists to capture.
    poi_mw:
        Point-of-interconnection export limit. Set it below the plant's
        nameplate to model an over-built project, which is the normal case.
    grid_charge_fraction:
        Maximum share of total charging energy allowed to come from the grid.
        Defaults to ``0.25``, the US investment tax credit threshold. Set it
        to ``0.0`` for a PPA that forbids grid charging, or ``1.0`` to model a
        battery with no tax-credit constraint.

        Because the limit is a *ratio*, a model with no cost of throughput can
        relax it by cycling energy pointlessly to grow the denominator. Pass a
        realistic ``cycle_cost`` whenever this limit binds; a warning is
        raised if the solution shows the behavior.
    allow_import:
        Whether the POI may flow backwards at all. Some interconnection
        agreements are export-only, which makes grid charging physically
        impossible regardless of the tax treatment.

    Returns
    -------
    ColocatedResult
        The dispatch, the revenue, the generation-only counterfactual, and the
        share of charging taken from the grid.

    Notes
    -----
    The objective is revenue at the point of interconnection, so energy
    charged from generation is priced correctly without any special handling:
    storing a megawatt-hour removes it from exports at that hour's price, and
    the LP therefore charges from generation only when the stored value
    exceeds the spot value. When the POI is already saturated the export was
    worth nothing anyway, and the energy is free - which is exactly the
    arbitrage an over-built project is built to capture.

    That same saturation makes the objective flat in a direction the
    standalone problem has no analogue for, so a tiny throughput penalty is
    added internally to break the tie toward the schedule that moves the least
    energy. Reported revenue is recomputed from the realized flows and is
    unaffected; see the comment at the objective for why the tie exists.
    """
    p = np.asarray(prices, dtype=float)
    g = np.asarray(generation_mw, dtype=float)
    n = len(p)
    if g.shape != p.shape:
        raise ValueError(f"prices {p.shape} and generation {g.shape} must align")
    if n == 0:
        raise ValueError("prices must be non-empty")
    if poi_mw <= 0:
        raise ValueError("poi_mw must be positive")
    if np.any(g < 0):
        raise ValueError("generation cannot be negative")
    if not 0.0 <= grid_charge_fraction <= 1.0:
        raise ValueError("grid_charge_fraction must lie in [0, 1]")
    if cycle_cost < 0:
        raise ValueError("cycle_cost must be non-negative")

    E, P = spec.energy_mwh, spec.power_mw
    e0 = soc0 * E
    e_lo, e_hi = spec.soc_min * E, spec.soc_max * E

    # variables: [cg(n) | cn(n) | d(n) | e(n) | v(n)]
    i_cg, i_cn, i_d, i_e, i_v = 0, n, 2 * n, 3 * n, 4 * n
    n_var = 5 * n

    # export_t = g_t - cg_t - v_t + d_t - cn_t, so revenue is linear in x
    # plus the constant sum(p * g), which linprog does not need.
    obj = np.zeros(n_var)
    obj[i_cg : i_cg + n] = p
    obj[i_cn : i_cn + n] = p
    obj[i_d : i_d + n] = -(p - cycle_cost)
    obj[i_v : i_v + n] = p

    # A tiny throughput penalty, to break a tie this problem creates and the
    # standalone one does not.
    #
    # Whenever export is pinned at the interconnection limit, the marginal
    # value of moving a megawatt-hour at that hour is exactly zero - the POI
    # cannot pass it either way. Charging it, curtailing it, or cycling it
    # through the battery and back out all produce identical revenue, so with
    # no cycle cost the LP is indifferent and returns whichever vertex it
    # reaches first.
    #
    # Its size is set by the solver, not by taste: HiGHS converges to a
    # relative optimality tolerance around 1e-7, so on an objective of order
    # $10^5 a penalty of one part in a million is invisible to it. One part in
    # ten thousand of the price scale - about a cent per megawatt-hour - is
    # large enough to be seen and still two orders of magnitude below any real
    # cycle cost. Revenue is recomputed from the realized flows rather than
    # read off the objective, so the penalty never appears in a reported
    # number.
    #
    # It does not, and cannot, address the *other* source of simultaneous
    # charge and discharge in this problem - the grid-charging ratio, which
    # rewards it strictly rather than weakly. See the warning at the end of
    # this function.
    scale = float(np.abs(p).max()) if n else 1.0
    tie_break = 1e-4 * max(scale, 1.0)
    obj[i_cg : i_cg + n] += tie_break
    obj[i_cn : i_cn + n] += tie_break
    obj[i_d : i_d + n] += tie_break

    # SOC balance: e_t - e_{t-1} - eta_c (cg_t + cn_t) + d_t / eta_d = 0
    rows, cols, vals, b_eq = [], [], [], []
    for t in range(n):
        rows += [t, t, t, t]
        cols += [i_e + t, i_cg + t, i_cn + t, i_d + t]
        vals += [1.0, -spec.eta_charge, -spec.eta_charge, 1.0 / spec.eta_discharge]
        if t > 0:
            rows.append(t)
            cols.append(i_e + t - 1)
            vals.append(-1.0)
        b_eq.append(e0 if t == 0 else 0.0)
    A_eq = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n_var))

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

    for t in range(n):
        # export <= poi
        add(
            [(i_cg + t, -1.0), (i_v + t, -1.0), (i_d + t, 1.0), (i_cn + t, -1.0)],
            poi_mw - g[t],
        )
        # import limit: -export <= poi (or 0 when import is forbidden)
        import_cap = poi_mw if allow_import else 0.0
        add(
            [(i_cg + t, 1.0), (i_v + t, 1.0), (i_d + t, -1.0), (i_cn + t, 1.0)],
            import_cap + g[t],
        )
        # generation balance: cg_t + v_t <= g_t (the rest is exported directly)
        add([(i_cg + t, 1.0), (i_v + t, 1.0)], g[t])
        # Single power conversion system: charging and discharging share one
        # inverter, so their sum is bounded by its rating. Bounding each
        # separately - which is what a net-power constraint does - lets the
        # model charge and discharge at full power in the same hour, and
        # something in the problem will eventually find a use for that.
        add([(i_cg + t, 1.0), (i_cn + t, 1.0), (i_d + t, 1.0)], P)

    # grid-charging share: (1 - f) * sum(cn) - f * sum(cg) <= 0
    if grid_charge_fraction < 1.0:
        f = grid_charge_fraction
        entries = [(i_cn + t, 1.0 - f) for t in range(n)] + [(i_cg + t, -f) for t in range(n)]
        add(entries, 0.0)

    A_ub = sparse.csr_matrix((ub_vals, (ub_rows, ub_cols)), shape=(r, n_var))

    bounds = (
        [(0.0, P)] * n
        + [(0.0, P if allow_import else 0.0)] * n
        + [(0.0, P)] * n
        + [(e_lo, e_hi)] * n
        + [(0.0, float(mw)) for mw in g]
    )
    if terminal_soc is not None:
        if not 0.0 <= terminal_soc <= 1.0:
            raise ValueError("terminal_soc is a fraction of capacity")
        target = terminal_soc * E
        bounds[i_e + n - 1] = (target, target)

    res = linprog(
        obj,
        A_ub=A_ub,
        b_ub=np.asarray(b_ub, dtype=float),
        A_eq=A_eq,
        b_eq=np.asarray(b_eq, dtype=float),
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"co-located dispatch LP failed: {res.message}")

    x = res.x
    cg = x[i_cg : i_cg + n]
    cn = x[i_cn : i_cn + n]
    d = x[i_d : i_d + n]
    e = x[i_e : i_e + n]
    v = x[i_v : i_v + n]
    export = g - cg - v + d - cn

    revenue = float(np.sum(p * export) - cycle_cost * d.sum())
    gen_only, _ = generation_only_revenue(p, g, poi_mw)

    # Spill recovered: generation above what the POI could pass, that was
    # charged rather than curtailed. Charging below the limit is a timing
    # decision with a real opportunity cost and does not count here.
    surplus = np.maximum(g - poi_mw, 0.0)
    recovered = float(np.minimum(cg, surplus).sum())

    # Did the model inflate its charging volume to buy grid-charging headroom?
    #
    # The tax-credit rule is a *ratio* - grid energy over total charging
    # energy - so a model with no cost of throughput can relax it by cycling
    # energy pointlessly through the battery, charging from the plant and
    # discharging in the same hour purely to grow the denominator. The
    # resulting schedule is optimal for the problem as stated and absurd as
    # operations, and the giveaway is charge and discharge in the same period.
    #
    # A real operator does not do this because throughput is not free. Neither
    # does this model once ``cycle_cost`` reflects that - but the threshold is
    # not a constant: it is wherever the cost of a wasted round trip exceeds
    # the value of the grid charging it unlocks, which depends on the price
    # spread and on how tightly the limit binds. A few dollars per megawatt-
    # hour clears it on the documented fixture; a tighter cap or a wider
    # spread needs more. So the warning reports the measured magnitude rather
    # than asserting a safe number, and no cycle cost is chosen on the user's
    # behalf.
    overlap = float(np.minimum(cg + cn, d).sum())
    if overlap > 1e-3 and grid_charge_fraction < 1.0:
        warnings.warn(
            f"{overlap:,.0f} MWh was charged and discharged in the same period. With a "
            f"binding grid-charging limit ({grid_charge_fraction:.0%}) and "
            f"cycle_cost={cycle_cost:g}, the model can relax the limit by inflating total "
            "charging volume - the schedule is optimal for the problem as stated and is "
            "not operable. Set cycle_cost to a realistic degradation charge (a few USD "
            "per MWh is usually enough) and re-solve.",
            RuntimeWarning,
            stacklevel=2,
        )

    return ColocatedResult(
        charge_from_gen_mw=cg,
        charge_from_grid_mw=cn,
        discharge_mw=d,
        soc_mwh=e,
        curtailed_mw=v,
        export_mw=export,
        revenue=revenue,
        generation_only_revenue=gen_only,
        status=res.message,
        _recovered=recovered,
    )
