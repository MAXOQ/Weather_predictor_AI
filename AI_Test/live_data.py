"""
Assemble the most recent N days of weather for all ten stations, so the trained
model can be run on today's conditions.

The problem this module solves: the archive we trained on is not up to date.
NCEI's GHCN-Daily is the authoritative record, but it lags about three days.
A forecast made from data that stops three days ago is really a six-day
forecast, so the recent gap has to be filled from faster sources.

Three sources are used, in descending order of trust:

  1. NCEI GHCN-Daily        the same quality-controlled archive used for
                            training. Authoritative, but ~3 days behind.
  2. NWS station observations (api.weather.gov)
                            the actual hourly METAR reports from the same
                            airports, aggregated into daily highs/lows. These
                            are the same instruments GHCN-Daily will later
                            publish, so they agree closely (verified to within
                            about 0.4 F -- see `--selftest`). No API key.
                            Two catches: observations only go back ~3-5 days,
                            and precipitation is not populated.
  3. Open-Meteo             a reanalysis/forecast blend on a grid, current
                            through today, including precipitation. Used for
                            precipitation and as the last-resort filler. It is
                            a model rather than a station reading, so it is
                            trusted least.

Every value carries a record of which source supplied it, so a prediction can
state exactly what it was based on.

Usage:
    python live_data.py                     # show the last 14 days
    python live_data.py --selftest          # score sources against GHCN truth
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import requests

import config

NCEI_URL = "https://www.ncei.noaa.gov/access/services/data/v1"
NWS_OBS = "https://api.weather.gov/stations/{sid}/observations"
OM_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OM_FORECAST = "https://api.open-meteo.com/v1/forecast"

# Source labels, best first. Used for both precedence and reporting.
SRC_NCEI, SRC_NWS, SRC_OM = "ncei", "nws", "open-meteo"


# --------------------------------------------------------------------------- #
# Unit helpers
# --------------------------------------------------------------------------- #
def c_to_f(c): return c * 9.0 / 5.0 + 32.0
def kmh_to_mph(k): return k * 0.621371


# --------------------------------------------------------------------------- #
# Source 1: NCEI GHCN-Daily
# --------------------------------------------------------------------------- #
def fetch_ncei(session: requests.Session, start: dt.date, end: dt.date,
               elements: tuple[str, ...],
               stations: tuple[config.Station, ...] | None = None
               ) -> dict[tuple[str, str], dict]:
    """{(date_iso, station_key): {element: value}} from the NCEI archive."""
    stations = stations or config.STATIONS
    # GHCN-Daily has no pressure, so those elements are not requested here;
    # they come from Open-Meteo, which is also what the model was trained on.
    elements = tuple(e for e in elements if e not in config.PRESSURE_ELEMENTS)
    out: dict[tuple[str, str], dict] = {}
    if not elements:
        return out
    ids = ",".join(s.ghcn_id for s in stations)
    by_ghcn = {s.ghcn_id: s.key for s in stations}
    try:
        r = session.get(NCEI_URL, params={
            "dataset": "daily-summaries", "stations": ids,
            "startDate": str(start), "endDate": str(end),
            "dataTypes": ",".join(elements), "format": "json", "units": "standard",
        }, timeout=120)
        r.raise_for_status()
        rows = r.json() if r.text.strip() else []
    except Exception as e:
        print(f"  ! NCEI unavailable ({type(e).__name__}); "
              f"relying on live sources only")
        return out

    for row in rows:
        key = by_ghcn.get(row.get("STATION"))
        if key is None:
            continue
        vals = {}
        for el in elements:
            v = row.get(el)
            if v not in (None, ""):
                try:
                    vals[el] = float(str(v).strip())
                except ValueError:
                    pass
        if vals:
            out[(row["DATE"][:10], key)] = vals
    return out


# --------------------------------------------------------------------------- #
# Source 2: NWS hourly observations -> GHCN-style daily values
# --------------------------------------------------------------------------- #
def _nws_pages(session: requests.Session, station: config.Station,
               start: dt.date, end: dt.date) -> list[dict]:
    """Fetch observations one UTC day at a time.

    api.weather.gov caps a response at 500 observations, and a busy airport
    reports every ~5 minutes (about 300/day), so a multi-day request silently
    truncates. Paging by day avoids that.
    """
    feats, seen = [], set()
    day = start - dt.timedelta(days=1)      # pad for the LST/UTC offset
    while day <= end + dt.timedelta(days=1):
        d0 = dt.datetime.combine(day, dt.time(0), dt.timezone.utc)
        try:
            r = session.get(NWS_OBS.format(sid=station.nws_id),
                            params={"start": f"{d0:%Y-%m-%dT%H:%M:%SZ}",
                                    "end": f"{d0 + dt.timedelta(days=1):%Y-%m-%dT%H:%M:%SZ}"},
                            headers={"User-Agent": config.USER_AGENT}, timeout=90)
            if r.ok:
                for f in r.json().get("features", []):
                    ts = f.get("properties", {}).get("timestamp")
                    if ts and ts not in seen:
                        seen.add(ts)
                        feats.append(f)
        except Exception:
            pass                             # a missing page is not fatal
        day += dt.timedelta(days=1)
    return feats


def aggregate_nws(station: config.Station, feats: list[dict]) -> dict[str, dict]:
    """Group observations into local-standard-time days and summarize them.

    Returns {date_iso: {TMAX, TMIN, AWND, WSF2, WDF2, _hours, _complete}}.

    A day is only marked complete if the observations actually cover the times
    of day when the high and low occur. Without that check, a station that
    stopped reporting at noon would hand us a daily "high" measured at 11am --
    which during testing produced an 11 F error on exactly one day.
    """
    buckets: dict[str, dict] = defaultdict(
        lambda: {"t": [], "w": [], "wd": [], "hours": set()})

    for f in feats:
        p = f.get("properties", {})
        ts = p.get("timestamp")
        if not ts:
            continue
        t_utc = dt.datetime.fromisoformat(ts)
        local = t_utc + dt.timedelta(hours=station.lst_offset)
        b = buckets[local.date().isoformat()]
        b["hours"].add(local.hour)

        temp = (p.get("temperature") or {}).get("value")
        if temp is not None:
            b["t"].append(c_to_f(temp))
        spd = (p.get("windSpeed") or {}).get("value")
        if spd is not None:
            mph = kmh_to_mph(spd)
            b["w"].append(mph)
            wdir = (p.get("windDirection") or {}).get("value")
            b["wd"].append((mph, wdir))

    out: dict[str, dict] = {}
    for day, b in buckets.items():
        hours = b["hours"]
        # Need broad coverage, plus the afternoon (high) and pre-dawn (low)
        # windows specifically.
        afternoon = len(hours & set(range(12, 19)))
        morning = len(hours & set(range(2, 10)))
        complete = len(hours) >= 20 and afternoon >= 5 and morning >= 5
        rec: dict = {"_hours": len(hours), "_complete": complete}
        if b["t"]:
            rec["TMAX"] = round(max(b["t"]))
            rec["TMIN"] = round(min(b["t"]))
        if b["w"]:
            rec["AWND"] = float(np.mean(b["w"]))
            rec["WSF2"] = float(max(b["w"]))
            # GHCN's WDF2 is the direction at the time of the fastest wind.
            fastest = max((x for x in b["wd"] if x[1] is not None),
                          default=None, key=lambda x: x[0])
            if fastest is not None:
                rec["WDF2"] = float(fastest[1])
        out[day] = rec
    return out


def fetch_nws(session: requests.Session, start: dt.date, end: dt.date,
              stations: tuple[config.Station, ...] | None = None,
              workers: int = 8) -> dict[tuple[str, str], dict]:
    """Daily values rebuilt from hourly observations, for every station.

    Stations are fetched in parallel because each one needs several sequential
    day-pages and there are up to 36 of them.
    """
    stations = stations or config.STATIONS
    out: dict[tuple[str, str], dict] = {}

    def one(st: config.Station):
        return st, aggregate_nws(st, _nws_pages(session, st, start, end))

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for st, agg in ex.map(one, stations):
            for day, rec in agg.items():
                if not rec.get("_complete"):
                    continue                # partial day -> do not use
                vals = {k: v for k, v in rec.items() if not k.startswith("_")}
                if vals:
                    out[(day, st.key)] = vals
    return out


# --------------------------------------------------------------------------- #
# Source 3: Open-Meteo
# --------------------------------------------------------------------------- #
OM_DAILY = ("temperature_2m_max,temperature_2m_min,precipitation_sum,"
            "wind_speed_10m_max,wind_speed_10m_mean,wind_direction_10m_dominant,"
            "pressure_msl_mean")
OM_MAP = {"temperature_2m_max": "TMAX", "temperature_2m_min": "TMIN",
          "precipitation_sum": "PRCP", "wind_speed_10m_mean": "AWND",
          "wind_speed_10m_max": "WSF2", "wind_direction_10m_dominant": "WDF2",
          "pressure_msl_mean": "PMSL"}


def load_bias() -> dict:
    """Open-Meteo bias corrections written by calibrate.py, if any.

    Open-Meteo reports a grid cell rather than the airport thermometer, so its
    daily highs run low and its lows run high by a couple of degrees. Where a
    measured correction exists we subtract it, which matters because today's
    row of input usually comes entirely from Open-Meteo.
    """
    path = config.ARTIFACT_DIR / "source_bias.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def apply_bias(vals: dict, station_key: str, bias: dict) -> dict:
    if not bias:
        return vals
    per = bias.get("per_station", {}).get(station_key, {})
    fb = bias.get("fallback", {})
    out = dict(vals)
    for el in bias.get("calibrated_elements", ()):
        if el in out:
            off = per.get(el, fb.get(el))
            if off is not None:
                out[el] = out[el] - off
    return out


def fetch_open_meteo(session: requests.Session, start: dt.date, end: dt.date,
                     stations: tuple[config.Station, ...] | None = None,
                     workers: int = 6, raw: bool = False
                     ) -> dict[tuple[str, str], dict]:
    """Daily values from Open-Meteo, bias-corrected unless `raw` is set."""
    stations = stations or config.STATIONS
    bias = {} if raw else load_bias()
    out: dict[tuple[str, str], dict] = {}

    def one(st: config.Station):
        return st, _open_meteo_one(session, st, start, end)

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for st, daily in ex.map(one, stations):
            if not daily:
                continue
            for i, day in enumerate(daily["time"]):
                vals = {}
                for om_key, el in OM_MAP.items():
                    series = daily.get(om_key)
                    if series and i < len(series) and series[i] is not None:
                        vals[el] = float(series[i])
                if vals:
                    out[(day, st.key)] = apply_bias(vals, st.key, bias)
    return out


def _open_meteo_one(session: requests.Session, st: config.Station,
                    start: dt.date, end: dt.date, retries: int = 4) -> dict | None:
    """Fetch one station's daily series: archive first, then forecast.

    Open-Meteo rate-limits free use, and a long date range counts for more than
    a short one, so a burst of multi-year requests gets refused. Each attempt
    backs off and retries rather than silently returning nothing -- a station
    that quietly fails here would be filled with climate normals instead of
    real weather.
    """
    base = {"latitude": st.lat, "longitude": st.lon, "daily": OM_DAILY,
            "temperature_unit": "fahrenheit", "precipitation_unit": "inch",
            "wind_speed_unit": "mph", "timezone": st.tzname}
    # The archive endpoint is the better reanalysis; the forecast endpoint's
    # past_days window is the fallback if the archive has not caught up.
    attempts = (
        (OM_ARCHIVE, {"start_date": str(start), "end_date": str(end)}),
        (OM_FORECAST, {"past_days": min(31, (end - start).days + 2),
                       "forecast_days": 1}),
    )
    for url, extra in attempts:
        for attempt in range(retries):
            try:
                r = session.get(url, params={**base, **extra}, timeout=90)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if not r.ok:
                    break                       # a real error, try next endpoint
                daily = r.json().get("daily") or {}
                if daily.get("time"):
                    return daily
                break
            except Exception:
                time.sleep(2.0 * (attempt + 1))
    return None


# --------------------------------------------------------------------------- #
# Merge
# --------------------------------------------------------------------------- #
def assemble(anchor: dt.date, lookback: int, elements: tuple[str, ...],
             station_keys: tuple[str, ...] | None = None,
             session: requests.Session | None = None,
             use_nws: bool = True, use_om: bool = True,
             verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the (lookback x stations x elements) table of days ending on `anchor`.

    Returns (wide, provenance): `wide` is indexed by date with columns
    'KEY_ELEMENT' exactly as dataset.load_wide produces, and `provenance` has
    the same shape but holds the name of the source each cell came from.
    """
    session = session or requests.Session()
    stations = config.stations_for(station_keys)
    days = [anchor - dt.timedelta(days=i) for i in range(lookback - 1, -1, -1)]
    start, end = days[0], days[-1]

    if verbose:
        print(f"collecting {lookback} days ({start} .. {end}) "
              f"for {len(stations)} stations")

    def span(table) -> str:
        got = sorted({d for d, _ in table})
        return f", {got[0]} .. {got[-1]}" if got else " (none)"

    layers: list[tuple[str, dict]] = []
    ncei = fetch_ncei(session, start, end, elements, stations)
    layers.append((SRC_NCEI, ncei))
    if verbose:
        print(f"  NCEI GHCN-Daily : {len(ncei):4d} station-days{span(ncei)}")
    if use_nws:
        # Only ask the NWS for the days the archive did not already cover.
        # Each station needs one request per day, and with 36 stations that
        # adds up fast; the archive usually leaves only a 3-4 day gap.
        # Observations are retained for roughly a week, so there is no point
        # asking for anything older than that either.
        n_stations = len(stations)
        per_day = {}
        for d, _ in ncei:
            per_day[d] = per_day.get(d, 0) + 1
        # A day counts as covered only if the archive supplied (nearly) every
        # station, not just one.
        gap = [d for d in days
               if per_day.get(d.isoformat(), 0) < n_stations - 1]
        if gap:
            nws_start = max(min(gap), anchor - dt.timedelta(days=7))
            nws = fetch_nws(session, nws_start, end, stations)
            layers.append((SRC_NWS, nws))
            if verbose:
                print(f"  NWS observations: {len(nws):4d} station-days{span(nws)}"
                      f"   [asked for {nws_start} .. {end}]")
        elif verbose:
            print("  NWS observations:    - (archive already covers every day)")
    if use_om:
        om = fetch_open_meteo(session, start, end, stations)
        layers.append((SRC_OM, om))
        if verbose:
            print(f"  Open-Meteo      : {len(om):4d} station-days{span(om)}")

    idx = pd.DatetimeIndex(pd.to_datetime([str(d) for d in days]))
    cols = [f"{s.key}_{el}" for s in stations for el in elements]
    wide = pd.DataFrame(np.nan, index=idx, columns=cols, dtype=float)
    prov = pd.DataFrame("", index=idx, columns=cols, dtype=object)

    # Fill the most trusted source first; each later source only fills the holes
    # the earlier ones left.
    for src, table in layers:
        for row_i, d in enumerate(days):
            key_date = d.isoformat()
            for st in stations:
                vals = table.get((key_date, st.key))
                if not vals:
                    continue
                for el in elements:
                    if el not in vals:
                        continue
                    col = f"{st.key}_{el}"
                    if pd.isna(wide.iat[row_i, wide.columns.get_loc(col)]):
                        wide.iat[row_i, wide.columns.get_loc(col)] = vals[el]
                        prov.iat[row_i, prov.columns.get_loc(col)] = src

    prov = prov.mask(wide.isna(), "MISSING")
    wide.index.name = "DATE"
    prov.index.name = "DATE"
    return wide, prov


def provenance_summary(prov: pd.DataFrame) -> pd.DataFrame:
    """Per-day count of cells from each source, for the prediction report."""
    rows = []
    for d, row in prov.iterrows():
        counts = row.value_counts().to_dict()
        rows.append({"date": d.date().isoformat(),
                     **{k: int(v) for k, v in counts.items()}})
    return pd.DataFrame(rows).fillna(0).set_index("date")


# --------------------------------------------------------------------------- #
# Self-test: score the live sources against the archive they will replace
# --------------------------------------------------------------------------- #
def selftest(days_back: int = 10) -> None:
    """Rebuild recent days from NWS/Open-Meteo and compare to GHCN truth.

    This is the honest check on the whole live pipeline: if the values we
    reconstruct for the last few days do not match what NCEI eventually
    publishes, the model is being fed something different from what it was
    trained on.
    """
    session = requests.Session()
    end = dt.date.today() - dt.timedelta(days=4)   # far enough back that NCEI has it
    start = end - dt.timedelta(days=days_back - 1)
    els = config.ELEMENTS

    print(f"self-test window: {start} .. {end} (GHCN-Daily used as truth)\n")
    truth = fetch_ncei(session, start, end, els, config.STATIONS)
    nws = fetch_nws(session, start, end, config.STATIONS)
    om = fetch_open_meteo(session, start, end, config.STATIONS, raw=True)

    for label, table in (("NWS observations", nws), ("Open-Meteo", om)):
        print(f"=== {label} vs GHCN-Daily ===")
        print(f"{'element':<8}{'n':>6}{'bias':>9}{'MAE':>8}{'max|err|':>10}")
        for el in els:
            diffs = []
            for key, tv in truth.items():
                if el in tv and key in table and el in table[key]:
                    a, b = table[key][el], tv[el]
                    if el == "WDF2":        # circular: wrap to +/-180 degrees
                        d = (a - b + 180) % 360 - 180
                    else:
                        d = a - b
                    diffs.append(d)
            if not diffs:
                print(f"{el:<8}{0:>6}{'--':>9}{'--':>8}{'--':>10}")
                continue
            a = np.array(diffs)
            print(f"{el:<8}{len(a):>6}{a.mean():>+9.2f}"
                  f"{np.abs(a).mean():>8.2f}{np.abs(a).max():>10.2f}")
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lookback", type=int, default=config.LOOKBACK)
    ap.add_argument("--elements", default=",".join(config.DEFAULT_ELEMENTS))
    ap.add_argument("--anchor", default=None, help="YYYY-MM-DD (default: today)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--days-back", type=int, default=10)
    args = ap.parse_args()

    if args.selftest:
        selftest(args.days_back)
        return

    anchor = (dt.date.fromisoformat(args.anchor) if args.anchor else dt.date.today())
    els = tuple(e.strip().upper() for e in args.elements.split(",") if e.strip())
    wide, prov = assemble(anchor, args.lookback, els)
    pd.set_option("display.width", 200)
    print("\nAtlanta columns:")
    print(wide[[f"ATL_{e}" for e in els]].to_string())
    print("\nwhere each value came from (cell counts per day):")
    print(provenance_summary(prov).to_string())
    n_missing = int((prov == "MISSING").sum().sum())
    print(f"\nmissing cells: {n_missing} / {prov.size}")


if __name__ == "__main__":
    main()
