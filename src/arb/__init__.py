"""arb - battery energy storage dispatch optimization under uncertainty."""

from arb.ancillary import ERCOT_PRODUCTS, AncillaryPrices, AncillaryProduct
from arb.backtest import run_backtest
from arb.battery import BatterySpec
from arb.degradation import DegradationModel, rainflow_cycles
from arb.dispatch import (
    dispatch,
    perfect_foresight,
    stochastic_dispatch,
    two_stage_physical,
    value_of_stochastic_solution,
)
from arb.metrics import capture_rate
from arb.policies import (
    RollingIntrinsic,
    StochasticRolling,
    ensemble_forecaster,
    perfect_forecaster,
    persistence_forecaster,
)

__version__ = "0.2.0"
__all__ = [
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
    "capture_rate",
]
