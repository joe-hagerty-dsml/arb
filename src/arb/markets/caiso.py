"""CAISO OASIS: day-ahead and real-time energy, and ancillary clearing.

OASIS is open, keyless and slow. It answers with a zip containing one CSV,
caps a request at roughly a month, and rate limits aggressively enough that
a year has to be pulled in pieces with a pause between them. All three of
those are handled here so a study can ask for a year and get one.

Three details decide whether the numbers are right:

**LMP decomposes, and the parts are published.** Every interval carries
``LMP`` alongside ``MCE`` (energy), ``MCC`` (congestion) and ``MCL``
(losses). The congestion component is what makes nodal basis a measurable
quantity rather than a residual, and :func:`load_lmp_components` keeps it.

**Real-time is five-minute, day-ahead is hourly.** FMM and RTD are
different products and comparing them to a day-ahead schedule needs the
sub-hourly side averaged up, not sampled.

**OASIS returns operating hour 1 through 24 in Pacific prevailing time**,
and the GMT interval columns beside it. Only the GMT columns are read here.
The local hour is ambiguous twice a year, and a battery that charges in the
repeated hour of a fall-back day is not a bug worth reproducing.
"""

from __future__ import annotations

import csv
import io
import time
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, datetime, timedelta

import numpy as np

from arb.markets.base import Cache, PriceSeries

OASIS = "http://oasis.caiso.com/oasisapi/SingleZip"
USER_AGENT = "arb market loader (https://github.com/joe-hagerty-dsml/arb)"

# OASIS rejects anything much beyond a month, and rate limits on top of it.
MAX_SPAN_DAYS = 28
PAUSE_SECONDS = 5.5

AS_PRODUCTS = {"RU": "reg_up", "RD": "reg_down", "SR": "spin", "NR": "non_spin"}

# The region that actually clears. OASIS accepts AS_CAISO, AS_SP26 and
# AS_NP26 and answers all three with structural zeros - they are reporting
# aggregates, not procurement regions - so a stack built on them comes out
# at exactly nothing and looks like a market with no ancillary value in it.
# Checked against 9 July 2025, a summer peak: AS_CAISO_EXP cleared reg-down
# at 4.44 and reg-up at 2.68 USD/MW-h while all three of the others sat at
# 0.00 for every product and every hour.
DEFAULT_AS_REGION = "AS_CAISO_EXP"


def _stamp(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y%m%dT%H:%M-0000")


def _parse(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _request(params: dict, *, tries: int = 4) -> list[dict]:
    """One OASIS call, unzipped into rows.

    OASIS signals 'no data' with an XML payload rather than an empty CSV,
    and signals throttling with a 429 that looks like a transient failure
    and is not. Both are distinguished here so a caller sees an empty list
    for the first and an exception for the second.
    """
    query = "&".join(f"{k}={v}" for k, v in params.items())
    url = f"{OASIS}?{query}&resultformat=6"
    last: Exception | None = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            raw = urllib.request.urlopen(req, timeout=120).read()
            archive = zipfile.ZipFile(io.BytesIO(raw))
            name = archive.namelist()[0]
            if not name.lower().endswith(".csv"):
                # An XML member is OASIS's way of saying the query matched
                # nothing, which is a result rather than a failure.
                return []
            body = archive.read(name).decode("utf-8", "replace")
            return list(csv.DictReader(io.StringIO(body)))
        except (urllib.error.URLError, zipfile.BadZipFile, OSError) as exc:
            last = exc
            time.sleep(PAUSE_SECONDS * (attempt + 1))
    raise RuntimeError(f"OASIS gave up after {tries} tries: {last}")


def _windows(start: datetime, end: datetime, days: int = MAX_SPAN_DAYS):
    cur = start
    while cur < end:
        stop = min(cur + timedelta(days=days), end)
        yield cur, stop
        cur = stop


def _collect(
    params_for, start: datetime, end: datetime, *, cache: Cache | None, key_base: dict
) -> list[dict]:
    """Walk the span in OASIS-sized windows, caching each one."""
    cache = cache if cache is not None else Cache()
    rows: list[dict] = []
    for i, (a, b) in enumerate(_windows(start, end)):
        key = {**key_base, "start": a.isoformat(), "end": b.isoformat()}
        hit = cache.get(key)
        if hit is None:
            if i:
                time.sleep(PAUSE_SECONDS)
            hit = _request(params_for(a, b))
            cache.put(key, hit)
        rows.extend(hit)
    return rows


def _series(
    rows: list[dict],
    *,
    value_col: str,
    interval_minutes: int,
    node: str,
    product: str,
    market: str,
    units: str,
    where=None,
) -> PriceSeries:
    keep = [r for r in rows if where is None or where(r)]
    if not keep:
        raise ValueError(
            f"OASIS returned no {product} rows for {node} in {market}; "
            "the node name or the date range is usually the cause"
        )
    stamps, values = [], []
    for r in keep:
        raw = r.get("INTERVALSTARTTIME_GMT", "")
        if not raw:
            continue
        stamps.append(np.datetime64(raw[:19], "s"))
        values.append(_parse(r.get(value_col, "")))
    order = np.argsort(np.asarray(stamps))
    ts = np.asarray(stamps)[order]
    vals = np.asarray(values, dtype=float)[order]
    # OASIS occasionally repeats an interval across window boundaries.
    ts, first = np.unique(ts, return_index=True)
    return PriceSeries(
        timestamps=ts,
        values=vals[first],
        interval_minutes=interval_minutes,
        iso="CAISO",
        node=node,
        product=product,
        market=market,
        units=units,
        source="CAISO OASIS SingleZip",
    )


def load_lmp(
    node: str, start: datetime, end: datetime, *, market: str = "DAM", cache: Cache | None = None
) -> PriceSeries:
    """Energy price at a node.

    ``market`` is ``DAM`` for the hourly day-ahead price or ``RTM`` for the
    five-minute real-time price.
    """
    market = market.upper()
    if market not in {"DAM", "RTM"}:
        raise ValueError(f"market must be DAM or RTM, got {market!r}")
    queryname = "PRC_LMP" if market == "DAM" else "PRC_INTVL_LMP"
    version = "12" if market == "DAM" else "3"
    interval = 60 if market == "DAM" else 5

    def params_for(a, b):
        return {
            "queryname": queryname,
            "startdatetime": _stamp(a),
            "enddatetime": _stamp(b),
            "version": version,
            "market_run_id": market,
            "node": node,
        }

    rows = _collect(
        params_for,
        start,
        end,
        cache=cache,
        key_base={"iso": "caiso", "q": queryname, "node": node, "market": market},
    )
    return _series(
        rows,
        value_col="MW",
        interval_minutes=interval,
        node=node,
        product="energy",
        market=market,
        units="USD/MWh",
        where=lambda r: r.get("LMP_TYPE") == "LMP",
    )


def load_lmp_components(
    node: str, start: datetime, end: datetime, *, market: str = "DAM", cache: Cache | None = None
) -> dict[str, PriceSeries]:
    """Energy, congestion and loss components alongside the total.

    Congestion is the component that makes a node differ from the hub, so
    keeping it is what turns basis from a residual into something with a
    cause attached.
    """
    market = market.upper()
    queryname = "PRC_LMP" if market == "DAM" else "PRC_INTVL_LMP"
    version = "12" if market == "DAM" else "3"
    interval = 60 if market == "DAM" else 5

    def params_for(a, b):
        return {
            "queryname": queryname,
            "startdatetime": _stamp(a),
            "enddatetime": _stamp(b),
            "version": version,
            "market_run_id": market,
            "node": node,
        }

    rows = _collect(
        params_for,
        start,
        end,
        cache=cache,
        key_base={"iso": "caiso", "q": queryname, "node": node, "market": market},
    )
    out = {}
    for tag, label in (("LMP", "lmp"), ("MCE", "energy"), ("MCC", "congestion"), ("MCL", "loss")):
        try:
            out[label] = _series(
                rows,
                value_col="MW",
                interval_minutes=interval,
                node=node,
                product=label,
                market=market,
                units="USD/MWh",
                where=lambda r, tag=tag: r.get("LMP_TYPE") == tag,
            )
        except ValueError:
            continue  # MGHG is present and the loss component sometimes is not
    return out


def load_ancillary(
    start: datetime,
    end: datetime,
    *,
    region: str = DEFAULT_AS_REGION,
    market: str = "DAM",
    cache: Cache | None = None,
) -> dict[str, PriceSeries]:
    """Ancillary clearing prices: regulation up and down, spin, non-spin.

    Returned in USD/MW-h, which is a capacity price and not an energy price.
    Mixing the two is the most common way an ancillary revenue stack comes
    out several times too large.

    ``region`` defaults to :data:`DEFAULT_AS_REGION` rather than
    ``AS_CAISO``, for the reason recorded beside it: the obvious-looking
    region names are reporting aggregates that clear at zero.
    """

    def params_for(a, b):
        return {
            "queryname": "PRC_AS",
            "startdatetime": _stamp(a),
            "enddatetime": _stamp(b),
            "version": "12",
            "market_run_id": market.upper(),
            "anc_region": region,
        }

    rows = _collect(
        params_for,
        start,
        end,
        cache=cache,
        key_base={"iso": "caiso", "q": "PRC_AS", "region": region, "market": market},
    )
    out = {}
    for code, label in AS_PRODUCTS.items():
        try:
            out[label] = _series(
                rows,
                value_col="MW",
                interval_minutes=60,
                node=region,
                product=label,
                market=market.upper(),
                units="USD/MW-h",
                where=lambda r, code=code: r.get("ANC_TYPE") == code,
            )
        except ValueError:
            continue
    return out


RENEWABLE_HUBS = ("NP15", "SP15", "ZP26")
RENEWABLE_TYPES = ("Solar", "Wind")

_RENEWABLE_RUNS = {
    # market_run_id -> (value column, interval minutes)
    "ACTUAL": ("MW", 60),
    "DAM": ("MW", 60),
    "RTPD": ("MW", 15),
}


def load_renewables(
    start: datetime,
    end: datetime,
    *,
    market: str = "ACTUAL",
    hubs: tuple[str, ...] = RENEWABLE_HUBS,
    types: tuple[str, ...] = RENEWABLE_TYPES,
    cache: Cache | None = None,
) -> dict[str, PriceSeries]:
    """Renewable output by trading hub and resource type.

    ``market`` selects which of CAISO's three published views to read:
    ``ACTUAL`` is metered output after the fact, ``DAM`` is the day-ahead
    forecast the market cleared against, and ``RTPD`` is the fifteen-minute
    pre-dispatch forecast. Asking for ``ACTUAL`` and ``DAM`` over the same
    span therefore yields a forecast and its own verification from one
    source, which is the only reason a forecast study here can be scored
    against CAISO's operational number rather than against a benchmark of
    my own choosing.

    The return is keyed ``"{hub}_{type}"`` - six series for the default
    arguments. They are a hierarchy whether or not anything exploits it:
    the three hubs sum to the CAISO total, and solar and wind sum within
    each hub. ``firm`` is the library that cares about that.

    These are megawatts, carried in :class:`PriceSeries` because what the
    class actually models is a gapped interval series with a known cadence
    and a declared unit, and that is what this is.
    """
    market = market.upper()
    if market not in _RENEWABLE_RUNS:
        raise ValueError(f"market must be one of {sorted(_RENEWABLE_RUNS)}, got {market!r}")
    value_col, interval = _RENEWABLE_RUNS[market]

    def params_for(a, b):
        return {
            "queryname": "SLD_REN_FCST",
            "startdatetime": _stamp(a),
            "enddatetime": _stamp(b),
            "version": "1",
            "market_run_id": market,
        }

    rows = _collect(
        params_for,
        start,
        end,
        cache=cache,
        key_base={"iso": "caiso", "q": "SLD_REN_FCST", "market": market},
    )
    out: dict[str, PriceSeries] = {}
    for hub in hubs:
        for kind in types:
            out[f"{hub}_{kind}"] = _series(
                rows,
                value_col=value_col,
                interval_minutes=interval,
                node=f"{hub} {kind}",
                product="generation",
                market=market,
                units="MW",
                where=lambda r, h=hub, k=kind: (
                    r.get("TRADING_HUB") == h and r.get("RENEWABLE_TYPE") == k
                ),
            )
    return out
