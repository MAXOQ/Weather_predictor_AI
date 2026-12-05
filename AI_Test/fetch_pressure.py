"""
Download daily sea-level pressure for every station location.

Why this exists: GHCN-Daily records temperature, precipitation and wind, but not
pressure -- and pressure is the variable that describes the *weather pattern*
rather than its local effects. Highs and lows, the fronts between them, and the
direction air is being pushed are all pressure features. For a three-day
forecast that matters enormously: Atlanta's temperature on Thursday depends on
where the high and low centres sit on Monday, which a field of surface
temperatures only hints at.

Source: the Open-Meteo historical archive, which serves the ECMWF ERA5
reanalysis without an API key. ERA5 is a physics-based reconstruction of the
whole atmosphere, so its pressure field is reliable and -- unlike its 2-metre
temperature, which cannot resolve an individual airport -- needs no bias
correction. Crucially, the same provider serves pressure right up to today, so
the live forecast uses exactly the same source the model trained on.

One request covers one station's entire 60-year record (about 2 seconds), and
each is cached in data/cache/.

Output: data/pressure_daily.csv, columns DATE, station, PMSL.
  PMSL      daily mean sea-level pressure, hPa

Only the daily mean is requested. Open-Meteo's free tier has an hourly quota
billed by how many values a request returns, and a 60-year request for three
pressure variables at 36 stations exceeds it. The mean alone is enough: the
model reads a sequence of days, so it can see pressure rising or falling.

Usage:
    python fetch_pressure.py
    python fetch_pressure.py --refresh
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time

import pandas as pd
import requests

import config

class QuotaExceeded(RuntimeError):
    """Open-Meteo's hourly free-tier quota is used up."""


ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
DAILY_VARS = "pressure_msl_mean"


def _cache(station_key: str, start: str, end: str):
    # The variable list is part of the key: changing DAILY_VARS must not silently
    # reuse a cached response that lacks the new column.
    tag = DAILY_VARS.replace(",", "-")
    return config.CACHE_DIR / f"era5_{tag}_{station_key}_{start}_{end}.json"


def fetch_station(session: requests.Session, st: config.Station,
                  start: str, end: str, refresh: bool, retries: int = 5) -> dict:
    """One station's full daily pressure series, cached."""
    path = _cache(st.key, start, end)
    if path.exists() and not refresh:
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            path.unlink(missing_ok=True)

    params = {"latitude": st.lat, "longitude": st.lon, "daily": DAILY_VARS,
              "timezone": st.tzname, "start_date": start, "end_date": end}
    last = "no attempt made"
    for attempt in range(retries):
        try:
            r = session.get(ARCHIVE, params=params, timeout=300)
            if r.status_code == 429:
                # Open-Meteo's quota is hourly and shared across everything this
                # project asks of it. Retrying harder will not help, so say so
                # plainly -- the per-station cache means a later re-run resumes
                # exactly where this one stopped.
                raise QuotaExceeded(
                    (r.json().get("reason") if r.text.strip().startswith("{")
                     else r.text[:200]) or "rate limited")
            if r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                time.sleep(3.0 * (attempt + 1))
                continue
            r.raise_for_status()
            daily = r.json().get("daily") or {}
            if daily.get("time"):
                path.write_text(json.dumps(daily))
                return daily
            last = "empty response"
        except QuotaExceeded:
            raise
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"{st.key}: {last}")


def tail_from_forecast(session: requests.Session, st: config.Station,
                       days: int = 10) -> dict | None:
    """The last few days, in case the ERA5 archive has not caught up yet."""
    try:
        r = session.get(FORECAST, params={
            "latitude": st.lat, "longitude": st.lon, "daily": DAILY_VARS,
            "timezone": st.tzname, "past_days": days, "forecast_days": 1},
            timeout=120)
        r.raise_for_status()
        return r.json().get("daily") or None
    except Exception:
        return None


def to_frame(daily: dict, station_key: str) -> pd.DataFrame:
    df = pd.DataFrame({
        "DATE": pd.to_datetime(daily["time"]),
        "PMSL": daily.get("pressure_msl_mean"),
    })
    df["PMSL"] = pd.to_numeric(df["PMSL"], errors="coerce")
    df["station"] = station_key
    return df[["DATE", "station", "PMSL"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=f"{config.START_YEAR}-01-01")
    ap.add_argument("--end", default=None, help="default: today")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out", default=str(config.PRESSURE_CSV))
    args = ap.parse_args()

    start = args.start
    end = args.end or str(dt.date.today())
    session = requests.Session()

    frames = []
    stopped_early = False
    targets = config.stations_for(config.PRESSURE_STATION_KEYS)
    for i, st in enumerate(targets, 1):
        try:
            daily = fetch_station(session, st, start, end, args.refresh)
        except QuotaExceeded as e:
            print(f"\n  Open-Meteo hourly quota reached at station {i} of "
                  f"{len(targets)} ({st.key}): {e}")
            print("  Already-downloaded stations are cached, so just run this "
                  "again in an hour\n  and it will resume from here.")
            stopped_early = True
            break
        except RuntimeError as e:
            print(f"  !! {e}", file=sys.stderr)
            continue
        df = to_frame(daily, st.key)

        # Top up with the forecast endpoint if the archive stops short.
        want_end = pd.Timestamp(end)
        if df.DATE.max() < want_end:
            tail = tail_from_forecast(session, st)
            if tail:
                extra = to_frame(tail, st.key)
                extra = extra[extra.DATE > df.DATE.max()]
                if len(extra):
                    df = pd.concat([df, extra], ignore_index=True)

        frames.append(df)
        print(f"  [{i:2d}/{len(targets)}] {st.key:4s} "
              f"{len(df):6,d} days  {df.DATE.min().date()} .. {df.DATE.max().date()}")
        time.sleep(0.4)        # be polite to a free service

    if not frames:
        sys.exit("no pressure data downloaded")
    if stopped_early:
        print(f"PARTIAL: {len(frames)} of {len(targets)} stations.\n"
              f"Writing what we have; re-run later to finish.\n")

    full = (pd.concat(frames, ignore_index=True)
              .drop_duplicates(["DATE", "station"])
              .sort_values(["DATE", "station"])
              .reset_index(drop=True))
    full.to_csv(args.out, index=False)

    print(f"\nwrote {args.out}")
    print(f"  rows      : {len(full):,}")
    print(f"  date range: {full.DATE.min().date()} .. {full.DATE.max().date()}")
    print(f"  stations  : {full.station.nunique()}")
    print(f"  PMSL      : {full.PMSL.min():.0f} .. {full.PMSL.max():.0f} hPa, "
          f"{full.PMSL.isna().mean() * 100:.2f}% missing")



if __name__ == "__main__":
    main()
