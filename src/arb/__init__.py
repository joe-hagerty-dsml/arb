"""arb - battery energy storage dispatch optimization under uncertainty.

What a storage asset earns depends on three things a revenue model usually
gets wrong: what it knew when it decided, what it is physically able to
deliver, and what it is contractually allowed to do.

===============================  ================================================
:mod:`arb.dispatch`              deterministic, two-settlement and two-stage LPs
:mod:`arb.risk`                  mean-CVaR dispatch and the efficient frontier
:mod:`arb.colocated`             generation and storage behind one interconnection
:mod:`arb.ancillary`             reserve products, with energy-sufficiency limits
:mod:`arb.degradation`           rainflow cycle counting and capacity fade
:mod:`arb.policies`              what can actually be run: rolling, stochastic
:mod:`arb.backtest`              capture rate against an inventory-matched oracle
:mod:`arb.metrics`               TB spreads, cycles, revenue stacks per MW-year
:mod:`arb.studies`               parameter sweeps, parallelized across cores
===============================  ================================================
"""

from arb.ancillary import ERCOT_PRODUCTS, AncillaryPrices, AncillaryProduct
from arb.backtest import run_backtest
from arb.basis import Basis, basis_adjusted, congestion_risk, nodal_basis
from arb.basis import Basis, basis_adjusted, congestion_risk, nodal_basis
from arb.battery import BatterySpec
from arb.colocated import colocated_dispatch, generation_only_revenue
from arb.degradation import DegradationModel, rainflow_cycles
from arb.dispatch import (
    dispatch,
    perfect_foresight,
    stochastic_dispatch,
    two_stage_physical,
    value_of_stochastic_solution,
)
from arb.markets.base import Cache, PriceSeries
from arb.metrics import (
    RevenueStack,
    annualize,
    capture_rate,
    equivalent_full_cycles,
    realized_round_trip,
    tb_spread,
)
from arb.policies import (
    RollingIntrinsic,
    StochasticRolling,
    ensemble_forecaster,
    perfect_forecaster,
    persistence_forecaster,
)
from arb.markets.base import Cache, PriceSeries
from arb.risk import cvar_dispatch, risk_frontier

__version__ = "0.4.0.dev0"
__all__ = [
    "PriceSeries",
    "Cache",
    "Basis",
    "nodal_basis",
    "congestion_risk",
    "basis_adjusted",
    "PriceSeries",
    "Cache",
    "Basis",
    "nodal_basis",
    "congestion_risk",
    "basis_adjusted",
    "BatterySpec",
    "AncillaryProduct",
    "AncillaryPrices",
    "ERCOT_PRODUCTS",
    "dispatch",
    "perfect_foresight",
    "stochastic_dispatch",
    "two_stage_physical",
    "value_of_stochastic_solution",
    "DegradationModel",
    "rainflow_cycles",
    "RollingIntrinsic",
    "StochasticRolling",
    "ensemble_forecaster",
    "perfect_forecaster",
    "persistence_forecaster",
    "run_backtest",
    "cvar_dispatch",
    "risk_frontier",
    "colocated_dispatch",
    "generation_only_revenue",
    "capture_rate",
    "tb_spread",
    "equivalent_full_cycles",
    "realized_round_trip",
    "annualize",
    "RevenueStack",
]
