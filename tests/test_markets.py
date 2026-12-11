"""Market loader tests.

The CAISO request path is exercised against live OASIS in
``tests/test_markets_live.py`` and skipped by default; everything here runs
offline against recorded shapes, because a test suite that needs a working
internet connection is one that fails for reasons unrelated to the code.

ERCOT has no live path at all. Its parsers are tested here and its request
path is not tested anywhere, which is the honest state of it.
"""

import numpy as np
import pytest

from arb.basis import Basis, congestion_risk, nodal_basis
from arb.markets.base import Cache, PriceSeries
from arb.markets.ercot import CredentialsRequired, ErcotCredentials, parse_hour_ending
from arb.markets.ercot import rows_to_series as ercot_rows


def series(n=48, start="2025-06-10T00", minutes=60, node="X", values=None):
    ts = np.arange(
        np.datetime64(start, "s"),
        np.datetime64(start, "s") + np.timedelta64(n * minutes, "m"),
        np.timedelta64(minutes, "m"),
    )
    v = np.linspace(20.0, 80.0, ts.size) if values is None else np.asarray(values, float)
    return PriceSeries(ts, v, minutes, "CAISO", node)


# ----------------------------------------------------------------------
# the shared contract
# ----------------------------------------------------------------------
def test_an_empty_download_is_an_error_not_an_empty_series():
    with pytest.raises(ValueError, match="failed download"):
        PriceSeries(np.array([], dtype="datetime64[s]"), np.array([]), 60, "CAISO", "X")


def test_duplicate_timestamps_are_rejected_with_the_usual_cause_named():
    ts = np.array(["2025-11-02T08:00", "2025-11-02T08:00"], dtype="datetime64[s]")
    with pytest.raises(ValueError, match="daylight-saving"):
        PriceSeries(ts, np.array([10.0, 20.0]), 60, "CAISO", "X")


def test_a_gap_stays_a_gap_and_is_counted():
    v = np.linspace(20.0, 80.0, 48)
    v[10:14] = np.nan
    s = series(values=v)
    assert s.coverage()["missing"] == 4
    assert s.gaps() == [("2025-06-10T10:00:00", "2025-06-10T13:00:00")]


def test_sub_hourly_averages_up_rather_than_sampling():
    """A battery holding through the hour is paid the mean of the intervals."""
    s = series(n=24, minutes=5, values=np.arange(24.0))
    hourly = s.to_hourly()
    assert hourly.interval_minutes == 60
    assert len(hourly) == 2
    assert hourly.values[0] == pytest.approx(np.arange(12).mean())
    assert hourly.values[1] == pytest.approx(np.arange(12, 24).mean())


def test_an_hour_that_is_entirely_missing_stays_missing_through_aggregation():
    v = np.arange(24.0)
    v[:12] = np.nan
    hourly = series(n=24, minutes=5, values=v).to_hourly()
    assert np.isnan(hourly.values[0])
    assert np.isfinite(hourly.values[1])


def test_cache_survives_a_truncated_write(tmp_path):
    cache = Cache(root=tmp_path)
    key = {"iso": "caiso", "q": "PRC_LMP"}
    cache.put(key, [{"a": 1}])
    assert cache.get(key) == [{"a": 1}]
    cache.path(key).write_text("{not json")
    assert cache.get(key) is None  # discarded, not raised


# ----------------------------------------------------------------------
# ERCOT, parser only
# ----------------------------------------------------------------------
@pytest.mark.parametrize("spelling", ["0100", "01:00", "1"])
def test_every_hour_ending_spelling_means_the_same_hour(spelling):
    """ERCOT writes hour-ending three ways and one of them reads as 100."""
    assert parse_hour_ending("2025-03-05", spelling) == np.datetime64("2025-03-05T06:00:00", "s")


def test_hour_ending_24_is_the_last_hour_of_the_day_not_the_first():
    assert parse_hour_ending("2025-03-05", "2400") == np.datetime64("2025-03-06T05:00:00", "s")


def test_the_repeated_fall_back_hour_is_separated_by_its_flag():
    first = parse_hour_ending("2025-11-02", "0200", "Y")
    second = parse_hour_ending("2025-11-02", "0200", "N")
    assert second - first == np.timedelta64(1, "h"), (
        "without the DST flag both passes through 02:00 collapse to one hour"
    )


def test_ercot_rows_become_the_same_shape_as_caiso():
    rows = [
        {
            "DeliveryDate": "2025-03-05",
            "HourEnding": f"{h:02d}00",
            "SettlementPointPrice": str(20.0 + h),
            "DSTFlag": "N",
        }
        for h in range(1, 25)
    ]
    s = ercot_rows(rows, value_col="SettlementPointPrice", node="HB_NORTH")
    assert s.iso == "ERCOT" and len(s) == 24
    assert s.coverage()["coverage"] == 1.0
    assert "unverified" in s.source


def test_credentials_name_the_variables_rather_than_failing_inside_urllib(monkeypatch):
    monkeypatch.delenv("ERCOT_API_KEY", raising=False)
    monkeypatch.delenv("ERCOT_SUBSCRIPTION_KEY", raising=False)
    with pytest.raises(CredentialsRequired, match="ERCOT_API_KEY"):
        ErcotCredentials.from_env()


# ----------------------------------------------------------------------
# basis
# ----------------------------------------------------------------------
def test_basis_aligns_on_timestamps_rather_than_position():
    hub = series(n=48)
    node = series(n=48)
    # Drop an hour from the node, as a real gap would.
    node = PriceSeries(
        np.delete(node.timestamps, 5), np.delete(node.values, 5), 60, "CAISO", "NODE"
    )
    b = nodal_basis(node, hub)
    assert len(b) == 47
    assert np.allclose(b.basis, 0.0), "aligned by time, the two series are identical"


def test_series_that_never_overlap_say_why():
    a = series(start="2025-06-10T00")
    b = series(start="2026-06-10T00", node="OTHER")
    with pytest.raises(ValueError, match="share no timestamps"):
        nodal_basis(a, b)


def test_the_decomposition_closes():
    """Basis is a difference, so its parts are differences too."""
    hub = series(n=24, node="HUB", values=np.full(24, 40.0))
    node = series(n=24, node="NODE", values=np.full(24, 45.0))
    comp = {
        "congestion": series(n=24, values=np.full(24, 4.0)),
        "loss": series(n=24, values=np.full(24, 2.0)),
    }
    hub_comp = {
        "congestion": series(n=24, values=np.full(24, 1.0)),
        "loss": series(n=24, values=np.full(24, 0.0)),
    }
    b = nodal_basis(node, hub, components=comp, hub_components=hub_comp)
    s = b.summary()
    assert s["mean_congestion_basis"] + s["mean_loss_basis"] == pytest.approx(s["mean"])


def test_the_decomposition_is_withheld_when_the_hub_parts_are_missing():
    """Attributing basis to the node's own congestion level is the error
    this guards: it reported a 'share' of 3.8 on real NP15 data."""
    hub = series(n=24, node="HUB")
    node = series(n=24, node="NODE")
    b = nodal_basis(node, hub, components={"congestion": series(n=24)})
    assert b.congestion is None
    assert "congestion_share_of_variance" not in b.summary()


def test_congestion_risk_reads_the_adverse_tail():
    rng = np.random.default_rng(0)
    v = rng.normal(0.0, 1.0, 2000)
    v[:40] -= 25.0  # an intermittent binding constraint
    b = Basis(
        timestamps=np.arange(
            np.datetime64("2025-01-01T00", "s"),
            np.datetime64("2025-01-01T00", "s") + np.timedelta64(2000, "h"),
            np.timedelta64(1, "h"),
        ),
        basis=v,
        node="N",
        hub="H",
    )
    r = congestion_risk(b)
    assert r["cvar"] < r["var"] < 0
    assert r["worst"] <= r["cvar"]
    assert 0.0 < r["hours_below_hub"] < 1.0
