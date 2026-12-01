"""arb - battery energy storage dispatch optimization under uncertainty."""

from arb.battery import BatterySpec
from arb.dispatch import perfect_foresight
from arb.metrics import capture_rate

__version__ = "0.1.0"
__all__ = ["BatterySpec", "perfect_foresight", "capture_rate"]
