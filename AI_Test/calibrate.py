"""
Measure and correct the bias of the live data sources.

The model is trained on NCEI's GHCN-Daily archive, so at prediction time every
input should look like a GHCN-Daily value. The two live sources do not quite:

* NWS station observations are the same instruments at the same airports, and
  reproduce GHCN-Daily highs and lows to within about half a degree.
* Open-Meteo is a gridded reanalysis, not a thermometer at the airport. It
  systematically understates daily highs and overstates daily lows -- grid cells
  average over terrain and cannot resolve an airport's local conditions. In
  testing it ran about 2.4 F low on highs and 2.3 F high on lows.

Open-Meteo is the only source that covers today and the only one that reports
precipitation, so it cannot be dropped. Instead this script measures its offset
per station per variable against the archive, and saves the corrections to
artifacts/source_bias.json, which live_data.py then applies automatically.

The offset is a median (not a mean) so that a few odd days cannot move it.

Usage:
    python calibrate.py                # 2 years of overlap, all stations
    python calibrate.py --days 400
    python calibrate.py --show         # print the saved corrections
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import requests

import config
import live_data

BIAS_PATH = config.ARTIFACT_DIR / "source_bias.json"

# Corrections are only fitted for variables where a constant offset makes
# sense. Precipitation is already accurate (and an additive offset on a
# mostly-zero quantity would be wrong); wind direction is circular.
CALIBRATED = ("TMAX", "TMIN", "AWND", "WSF2")


def calibrate(days: int = 730, min_samples: int = 60) -> dict:
    session = requests.Session()
    # End well before today so the archive has definitely published.
    end = dt.date.today() - dt.timedelta(days=7)
    start = end - dt.timedelta(days=days)

    print(f"comparing Open-Meteo with GHCN-Daily, {start} .. {end}")
    print(f"{len(config.STATIONS)} stations, fetched 2 at a time "
          f"to stay inside Open-Meteo's free rate limit\n")

    truth = live_data.fetch_ncei(session, start, end, config.ELEMENTS,
                                 config.STATIONS)
    print(f"  archive  : {len(truth):,} station-days")
    # Two workers, not the default: a two-year request per station is heavy
    # enough that more parallelism gets rate-limited and stations come back
    # empty (which would silently fall back to the network-average offset).
    om = live_data.fetch_open_meteo(session, start, end, config.STATIONS,
                                    workers=2, raw=True)
    print(f"  Open-Meteo: {len(om):,} station-days\n")

    no_data = [s.key for s in config.STATIONS
               if not any(k[1] == s.key for k in om)]
    if no_data:
        print(f"  WARNING: no Open-Meteo data for {no_data}\n"
              f"  these will use the network-average offset\n")

    out: dict[str, dict[str, float]] = {}
    print(f"{'station':<10}" + "".join(f"{el:>9}" for el in CALIBRATED)
          + f"{'n':>7}")
    for st in config.STATIONS:
        offsets, n_used = {}, 0
        for el in CALIBRATED:
            diffs = []
            for (day, key), tv in truth.items():
                if key != st.key or el not in tv:
                    continue
                mv = om.get((day, key), {})
                if el in mv:
                    diffs.append(mv[el] - tv[el])
            if len(diffs) >= min_samples:
                # Subtracting this median makes Open-Meteo agree with the
                # archive on typical days.
                offsets[el] = float(np.median(diffs))
                n_used = max(n_used, len(diffs))
        out[st.key] = offsets
        print(f"{st.key:<10}"
              + "".join(f"{offsets.get(el, float('nan')):>+9.2f}" for el in CALIBRATED)
              + f"{n_used:>7}")

    # A whole-network average, used for any station that lacked enough overlap.
    fallback = {}
    for el in CALIBRATED:
        vals = [o[el] for o in out.values() if el in o]
        if vals:
            fallback[el] = float(np.median(vals))
    print(f"\n{'NETWORK':<10}" + "".join(f"{fallback.get(el, float('nan')):>+9.2f}"
                                         for el in CALIBRATED))

    payload = {"source": live_data.SRC_OM,
               "fitted_at": dt.datetime.now().isoformat(timespec="seconds"),
               "window": {"start": str(start), "end": str(end)},
               "per_station": out, "fallback": fallback,
               "calibrated_elements": list(CALIBRATED)}
    BIAS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {BIAS_PATH}")
    print("live_data.py will now subtract these offsets from Open-Meteo values.")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    if args.show:
        if not BIAS_PATH.exists():
            print(f"no corrections saved yet; run: python calibrate.py")
            return
        d = json.loads(BIAS_PATH.read_text())
        print(f"fitted {d['fitted_at']} over {d['window']['start']} .. "
              f"{d['window']['end']}")
        print(f"{'station':<10}" + "".join(f"{e:>9}" for e in d["calibrated_elements"]))
        for k, v in d["per_station"].items():
            print(f"{k:<10}" + "".join(f"{v.get(e, float('nan')):>+9.2f}"
                                       for e in d["calibrated_elements"]))
        print(f"{'FALLBACK':<10}" + "".join(f"{d['fallback'].get(e, float('nan')):>+9.2f}"
                                            for e in d["calibrated_elements"]))
        return

    calibrate(args.days)


if __name__ == "__main__":
    main()
