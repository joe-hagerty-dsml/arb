"""ERCOT: day-ahead settlement point prices, real-time SPPs, and AS clearing.

.. warning::

   **This loader has not been run against ERCOT.** It is written against the
   published Public API schema and the MIS report layouts, and every parser
   here is tested against recorded fixtures rather than against a live
   response. ERCOT moved its public reports behind an API subscription key,
   so until credentials exist the request path is unexercised and the
   response path is only as right as the documentation.

   Code in this state is worth shipping and not worth trusting. Everything
   that can be verified without credentials is: the URL construction, the
   DST handling, the column mapping, and the shape of what comes out. What
   cannot be verified is whether ERCOT agrees. Treat a first live run as a
   debugging session, not as a result.

   :func:`load_dam_spp` and friends raise :class:`CredentialsRequired` with
   the specific environment variable to set rather than failing with an
   authentication error from inside urllib.

The three ERCOT details this module exists to get right:

**Hour ending, not hour beginning.** ERCOT stamps an interval with the hour
it ends. A price labelled ``HourEnding 0100`` covers midnight to one. Read
naively against a CAISO-shaped series it shifts every price an hour early,
which systematically moves a battery's charging into the wrong hour.

**Repeated hour flag.** On the autumn fall-back day ERCOT publishes the
repeated 0200 hour twice, distinguished by ``DSTFlag``. There is no way to
recover the order after the fact if both rows are read as the same hour.

**Settlement points are not nodes.** A ``HB_`` hub and a ``LZ_`` load zone
are aggregates with their own prices; a resource node is a bus. Mixing them
in a basis calculation produces a number with no interpretation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from arb.markets.base import Cache, PriceSeries

PUBLIC_API = "https://api.ercot.com/api/public-reports"
TOKEN_ENV = "ERCOT_API_KEY"
SUBSCRIPTION_ENV = "ERCOT_SUBSCRIPTION_KEY"

# EMIL identifiers for the three reports this module reads.
REPORTS = {
    "dam_spp": "np4-190-cd",  # DAM Settlement Point Prices
    "rtm_spp": "np6-905-cd",  # Settlement Point Prices at Resource Nodes, Hubs and Load Zones
    "dam_as": "np4-188-cd",  # DAM Clearing Prices for Capacity
}

AS_COLUMNS = {
    "REGUP": "reg_up",
    "REGDN": "reg_down",
    "RRS": "responsive_reserve",
    "ECRS": "ercot_contingency_reserve",
    "NSPIN": "non_spin",
}

# ERCOT publishes in Central prevailing time with an explicit DST flag
# rather than in UTC, so the offset is applied here rather than inferred.
CENTRAL_STANDARD_OFFSET = timedelta(hours=-6)


class CredentialsRequired(RuntimeError):
    """Raised instead of letting an unauthenticated request fail obscurely."""


@dataclass(frozen=True)
class ErcotCredentials:
    api_key: str
    subscription_key: str

    @classmethod
    def from_env(cls) -> ErcotCredentials:
        api = os.environ.get(TOKEN_ENV, "")
        sub = os.environ.get(SUBSCRIPTION_ENV, "")
        if not api or not sub:
            raise CredentialsRequired(
                "ERCOT's public reports require a subscription. Set "
                f"{TOKEN_ENV} and {SUBSCRIPTION_ENV}, or use the CAISO "
                "loaders, which need no credentials. Register at "
                "https://apiexplorer.ercot.com/."
            )
        return cls(api_key=api, subscription_key=sub)


def parse_hour_ending(operating_day: str, hour_ending: str, dst_flag: str = "N") -> np.datetime64:
    """ERCOT's (day, hour-ending, DST flag) to a UTC interval *start*.

    ``hour_ending`` arrives as ``"0100"`` through ``"2400"``, or as ``"1"``
    through ``"24"`` depending on the report. Hour ending 24 is the last
    hour of the operating day, so its interval starts at 23:00 local.

    ``dst_flag`` is ``"Y"`` on the second pass through the repeated hour of
    a fall-back day. Without it the two rows are indistinguishable and a
    backtest silently keeps whichever came last.
    """
    day = datetime.strptime(operating_day[:10], "%Y-%m-%d")
    # Three spellings appear across ERCOT reports for the same thing:
    # "0100" (HHMM), "01:00", and "1". Only the first is ambiguous, and
    # reading it as an integer gives hour 100.
    raw = str(hour_ending).strip()
    if ":" in raw:
        he = int(raw.split(":")[0])
    elif len(raw) == 4 and raw.isdigit():
        he = int(raw[:2])
    else:
        he = int(raw)
    if not 1 <= he <= 25:
        raise ValueError(f"hour ending out of range: {hour_ending!r} parsed as {he}")
    local_start = day + timedelta(hours=he - 1)
    offset = CENTRAL_STANDARD_OFFSET
    if str(dst_flag).upper().startswith("Y"):
        # The repeated hour: the second pass is still on daylight time.
        offset = offset + timedelta(hours=1)
    return np.datetime64((local_start - offset).replace(tzinfo=None), "s")


def rows_to_series(
    rows: list[dict],
    *,
    value_col: str,
    node: str,
    interval_minutes: int = 60,
    market: str = "DAM",
    product: str = "energy",
    units: str = "USD/MWh",
    day_col: str = "DeliveryDate",
    hour_col: str = "HourEnding",
    dst_col: str = "DSTFlag",
) -> PriceSeries:
    """Turn parsed report rows into the common series shape.

    Split out from the request path so it can be tested without
    credentials, which is the only part of this module that currently is.
    """
    if not rows:
        raise ValueError("no rows: an empty ERCOT report is a failed query")
    stamps, values = [], []
    for r in rows:
        stamps.append(parse_hour_ending(r[day_col], r[hour_col], r.get(dst_col, "N")))
        try:
            values.append(float(r[value_col]))
        except (TypeError, ValueError, KeyError):
            values.append(float("nan"))
    ts = np.asarray(stamps, dtype="datetime64[s]")
    vals = np.asarray(values, dtype=float)
    order = np.argsort(ts, kind="stable")
    ts, vals = ts[order], vals[order]
    keep = np.concatenate(([True], np.diff(ts) > np.timedelta64(0, "s")))
    return PriceSeries(
        timestamps=ts[keep],
        values=vals[keep],
        interval_minutes=interval_minutes,
        iso="ERCOT",
        node=node,
        product=product,
        market=market,
        units=units,
        source="ERCOT Public API (schema-only: unverified against a live response)",
    )


def _fetch(report: str, params: dict, creds: ErcotCredentials) -> list[dict]:  # pragma: no cover
    """Unexercised. The request path has never run against ERCOT."""
    import json
    import urllib.parse
    import urllib.request

    query = urllib.parse.urlencode(params)
    url = f"{PUBLIC_API}/{report}?{query}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {creds.api_key}",
            "Ocp-Apim-Subscription-Key": creds.subscription_key,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as fh:
        payload = json.load(fh)
    fields = [f["name"] for f in payload.get("fields", [])]
    return [dict(zip(fields, row, strict=False)) for row in payload.get("data", [])]


def load_dam_spp(
    settlement_point: str,
    start: datetime,
    end: datetime,
    *,
    creds: ErcotCredentials | None = None,
    cache: Cache | None = None,
) -> PriceSeries:  # pragma: no cover
    """Day-ahead settlement point price. **Request path unverified.**"""
    creds = creds or ErcotCredentials.from_env()
    cache = cache or Cache()
    key = {
        "iso": "ercot",
        "report": REPORTS["dam_spp"],
        "sp": settlement_point,
        "start": start.isoformat(),
        "end": end.isoformat(),
    }
    rows = cache.get(key)
    if rows is None:
        rows = _fetch(
            REPORTS["dam_spp"],
            {
                "deliveryDateFrom": start.strftime("%Y-%m-%d"),
                "deliveryDateTo": end.strftime("%Y-%m-%d"),
                "settlementPoint": settlement_point,
                "size": 100000,
            },
            creds,
        )
        cache.put(key, rows)
    return rows_to_series(
        rows, value_col="SettlementPointPrice", node=settlement_point, market="DAM"
    )


def load_rtm_spp(
    settlement_point: str,
    start: datetime,
    end: datetime,
    *,
    creds: ErcotCredentials | None = None,
    cache: Cache | None = None,
) -> PriceSeries:  # pragma: no cover
    """Real-time settlement point price, 15-minute. **Unverified.**"""
    creds = creds or ErcotCredentials.from_env()
    cache = cache or Cache()
    key = {
        "iso": "ercot",
        "report": REPORTS["rtm_spp"],
        "sp": settlement_point,
        "start": start.isoformat(),
        "end": end.isoformat(),
    }
    rows = cache.get(key)
    if rows is None:
        rows = _fetch(
            REPORTS["rtm_spp"],
            {
                "deliveryDateFrom": start.strftime("%Y-%m-%d"),
                "deliveryDateTo": end.strftime("%Y-%m-%d"),
                "settlementPoint": settlement_point,
                "size": 100000,
            },
            creds,
        )
        cache.put(key, rows)
    return rows_to_series(
        rows,
        value_col="SettlementPointPrice",
        node=settlement_point,
        interval_minutes=15,
        market="RTM",
    )


def load_dam_as(
    start: datetime,
    end: datetime,
    *,
    creds: ErcotCredentials | None = None,
    cache: Cache | None = None,
) -> dict[str, PriceSeries]:  # pragma: no cover
    """DAM ancillary clearing prices for capacity. **Unverified.**"""
    creds = creds or ErcotCredentials.from_env()
    cache = cache or Cache()
    key = {
        "iso": "ercot",
        "report": REPORTS["dam_as"],
        "start": start.isoformat(),
        "end": end.isoformat(),
    }
    rows = cache.get(key)
    if rows is None:
        rows = _fetch(
            REPORTS["dam_as"],
            {
                "deliveryDateFrom": start.strftime("%Y-%m-%d"),
                "deliveryDateTo": end.strftime("%Y-%m-%d"),
                "size": 100000,
            },
            creds,
        )
        cache.put(key, rows)
    out = {}
    for code, label in AS_COLUMNS.items():
        picked = [r for r in rows if str(r.get("AncillaryType", "")).upper() == code]
        if picked:
            out[label] = rows_to_series(
                picked,
                value_col="MCPC",
                node="ERCOT",
                product=label,
                market="DAM",
                units="USD/MW-h",
            )
    return out
