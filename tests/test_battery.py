import numpy as np
import pytest

from arb.battery import BatterySpec, simulate_soc


def test_rejects_impossible_specs():
    with pytest.raises(ValueError):
        BatterySpec(power_mw=0, energy_mwh=10)
    with pytest.raises(ValueError):
        BatterySpec(power_mw=10, energy_mwh=40, eta_charge=1.4)
    with pytest.raises(ValueError):
        BatterySpec(power_mw=10, energy_mwh=40, soc_min=0.9, soc_max=0.2)


def test_derived_properties():
    spec = BatterySpec(power_mw=25, energy_mwh=100, eta_charge=0.9, eta_discharge=0.9)
    assert spec.duration_h == 4.0
    assert abs(spec.round_trip - 0.81) < 1e-12


def test_soc_violation_is_loud():
    spec = BatterySpec(power_mw=10, energy_mwh=10)
    with pytest.raises(ValueError):
        simulate_soc(spec, charge_mw=np.full(5, 10.0), discharge_mw=np.zeros(5), soc0=0.5)
