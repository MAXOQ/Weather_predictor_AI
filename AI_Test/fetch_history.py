"""
Download the historical training data from NOAA/NCEI.

Source: the NCEI "Access Data Service", which serves GHCN-Daily station records
without an API key:

    https://www.ncei.noaa.gov/access/services/data/v1

GHCN-Daily is the quality-controlled daily summary archive for land stations --
the official record of what the high and low temperature actually were at each
airport. One request is made per station per decade, and every response is
cached in data/cache/ so re-running this script is nearly free.

Output: data/atlanta_area_daily.csv, one row per (date, station) with the
columns named in config.ELEMENTS.

Usage:
    python fetch_history.py                # 1996 -> today, all 10 stations
    python fetch_history.py --start 2005   # shorter record
    python fetch_history.py --refresh      # ignore the cache for recent chunks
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

NCEI_URL = "https://www.ncei.noaa.gov/access/services/data/v1"


def _chunk_path(ghcn_id: str, y0: int, y1: int):
    return config.CACHE_DIR / f"ncei_{ghcn_id}_{y0}_{y1}.json"


def fetch_chunk(session: requests.Session, station: config.Station,
                y0: int, y1: int, refresh: bool = False,
                retries: int = 4) -> list[dict]:
    """Fetch (and cache) one station's daily records for years y0..y1."""
    path = _chunk_path(station.ghcn_id, y0, y1)
    if path.exists() and not refresh:
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            path.unlink(missing_ok=True)   # corrupt cache entry, refetch

    params = {
        "dataset": "daily-summaries",
        "stations": station.ghcn_id,
        "startDate": f"{y0}-01-01",
        "endDate": f"{y1}-12-31",
        "dataTypes": ",".join(config.ELEMENTS),
        "format": "json",
        "units": "standard",          # degrees F, inches, mph
    }

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = session.get(NCEI_URL, params=params, timeout=180)
            r.raise_for_status()
            # An empty range legitimately returns an empty body rather than "[]".
            rows = r.json() if r.text.strip() else []
            path.write_text(json.dumps(rows))
            return rows
        except Exception as e:                      # network hiccup or 5xx
            last_err = e
            wait = 3 * (attempt + 1)
            print(f"    retry {attempt + 1}/{retries} after {wait}s ({type(e).__name__})",
                  file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch {station.ghcn_id} {y0}-{y1}: {last_err}")


def fetch_station(session: requests.Session, station: config.Station,
                  start_year: int, end_year: int, refresh: bool) -> pd.DataFrame:
    """Fetch one station's whole record, decade by decade."""
    rows: list[dict] = []
    for y0 in range(start_year, end_year + 1, 10):
        y1 = min(y0 + 9, end_year)
        # The chunk containing today is still filling up, so never serve it
        # from a stale cache.
        chunk_refresh = refresh or (y1 >= dt.date.today().year)
        got = fetch_chunk(session, station, y0, y1, refresh=chunk_refresh)
        print(f"    {y0}-{y1}: {len(got):5d} days")
        rows.extend(got)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["DATE"] = pd.to_datetime(df["DATE"])
    df["station"] = station.key

    # The service returns every value as a string (sometimes space-padded).
    for el in config.ELEMENTS:
        df[el] = pd.to_numeric(df.get(el), errors="coerce") if el in df else pd.NA
        df[el] = pd.to_numeric(df[el], errors="coerce")

    return df[["DATE", "station", *config.ELEMENTS]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=config.START_YEAR,
                    help=f"first year to download (default {config.START_YEAR})")
    ap.add_argument("--end", type=int, default=dt.date.today().year,
                    help="last year to download (default: this year)")
    ap.add_argument("--refresh", action="store_true",
                    help="re-download even if a cached copy exists")
    ap.add_argument("--out", default=str(config.HISTORY_CSV))
    args = ap.parse_args()

    session = requests.Session()
    frames = []
    for st in config.STATIONS:
        print(f"[{st.key}] {st.name}  ({st.ghcn_id})")
        df = fetch_station(session, st, args.start, args.end, args.refresh)
        if df.empty:
            print("    !! no data returned", file=sys.stderr)
            continue
        frames.append(df)

    if not frames:
        sys.exit("no data downloaded")

    full = (pd.concat(frames, ignore_index=True)
              .sort_values(["DATE", "station"])
              .reset_index(drop=True))
    full.to_csv(args.out, index=False)

    print(f"\nwrote {args.out}")
    print(f"  rows      : {len(full):,}")
    print(f"  date range: {full.DATE.min().date()} .. {full.DATE.max().date()}")
    print("\nmissing values per element (share of rows):")
    for el in config.ELEMENTS:
        print(f"  {el:5s} {full[el].isna().mean() * 100:5.2f}%")
    print("\nrows per station:")
    for k, n in full.station.value_counts().sort_index().items():
        print(f"  {k} {n:,}")


if __name__ == "__main__":
    main()
