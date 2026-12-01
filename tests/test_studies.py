import numpy as np
import pytest

from arb.battery import BatterySpec
from arb.studies import StudyCase, run_sweep


def _revenue(case):
    from arb.dispatch import perfect_foresight

    return perfect_foresight(case.prices, case.spec, **case.params).revenue


def _cases(n=4):
    rng = np.random.default_rng(0)
    return [
        StudyCase(
            label=f"case_{i}",
            prices=30 + 20 * np.sin(np.arange(48) / 3.0) + rng.normal(0, 2, 48),
            spec=BatterySpec(25, 100),
            params={"terminal_soc": 0.5},
        )
        for i in range(n)
    ]


def test_sweep_serial_and_parallel_agree():
    cases = _cases()
    serial = run_sweep(cases, _revenue, n_jobs=1)
    parallel = run_sweep(cases, _revenue, n_jobs=4)
    assert set(serial) == set(parallel) == {c.label for c in cases}
    for k in serial:
        assert abs(serial[k] - parallel[k]) < 1e-9


def test_duplicate_labels_rejected():
    cases = _cases(2)
    dup = [cases[0], cases[0]]
    with pytest.raises(ValueError, match="unique"):
        run_sweep(dup, _revenue)


def test_empty_sweep():
    assert run_sweep([], _revenue) == {}
