import numpy as np
import pytest

from arb.degradation import Cycle, DegradationModel, rainflow_cycles, turning_points


def test_turning_points_drops_monotone_runs():
    x = np.array([0.0, 0.1, 0.2, 0.3, 0.1, 0.4])
    np.testing.assert_allclose(turning_points(x), [0.0, 0.3, 0.1, 0.4])


def test_extracts_embedded_full_cycle():
    """A small oscillation inside a large swing is one full cycle."""
    soc = np.array([0.0, 1.0, 0.4, 0.6, 0.0])
    cycles = rainflow_cycles(soc)
    full = [c for c in cycles if c.count == 1.0]
    assert len(full) == 1
    assert abs(full[0].depth - 0.2) < 1e-9


def test_residue_counted_as_half_cycles():
    soc = np.array([0.2, 0.9, 0.3])
    cycles = rainflow_cycles(soc)
    assert all(c.count == 0.5 for c in cycles)
    assert abs(sum(c.depth for c in cycles) - (0.7 + 0.6)) < 1e-9


def test_flat_path_has_no_cycles():
    assert rainflow_cycles(np.full(10, 0.5)) == []


def test_shallow_cycling_is_disproportionately_cheap():
    """The economic reason depth matters: fade is non-linear in depth."""
    m = DegradationModel(n_ref=5000, exponent=1.9, replacement_cost=1e7)
    deep = m.fade([Cycle(depth=1.0, mean=0.5, count=1.0)])
    shallow = m.fade([Cycle(depth=0.1, mean=0.5, count=10.0)])
    assert shallow < deep / 5  # ten 10% cycles cost far less than one full one


def test_cycles_to_failure_and_marginal_cost():
    m = DegradationModel(n_ref=5000, exponent=2.0, replacement_cost=1e7)
    assert abs(m.cycles_to_failure(1.0) - 5000) < 1e-9
    assert abs(m.cycles_to_failure(0.5) - 20000) < 1e-6
    assert m.marginal_cost_per_mwh(0.5, 100.0) > 0
    with pytest.raises(ValueError):
        m.cycles_to_failure(0.0)


def test_model_validation():
    with pytest.raises(ValueError):
        DegradationModel(n_ref=0)
    with pytest.raises(ValueError):
        DegradationModel(exponent=-1)
    with pytest.raises(ValueError):
        DegradationModel(replacement_cost=-5)
