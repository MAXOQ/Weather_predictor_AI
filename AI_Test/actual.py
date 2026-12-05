"""
Show what the weather in Atlanta actually was -- the right answer.

Use it to check a forecast after the fact, or just to look up a date.

    python actual.py                  # the most recent day with complete data
    python actual.py 2026-06-01       # one specific date
    python actual.py --last 14        # a table of the last 14 complete days
    python actual.py --last 30 --no-model     # just the observations

By default it also shows what the model *would have* predicted for that date,
using only data available 3 days beforehand, and the resulting error. That is a
real hindcast, not a replay of training: the test years were never trained on.
A line is marked `train` if the date falls inside the training period, where the
model has seen the answer and the error means much less.

"Complete data" means NOAA's quality-controlled daily archive has published the
day, or -- for the last day or two, which the archive has not reached yet -- that
the airport's hourly observations cover the whole day including the afternoon
and pre-dawn hours when the high and low occur.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys

import numpy as np
import pandas as pd
import requests
import torch

import config
import dataset as ds
import live_data

TARGET = config.TARGET_KEY


# --------------------------------------------------------------------------- #
# Observations
# --------------------------------------------------------------------------- #
def archive_observations(elements=("TMAX", "TMIN", "PRCP")) -> pd.DataFrame:
    """Atlanta's daily record from the local GHCN-Daily CSV."""
    long = pd.read_csv(config.HISTORY_CSV, parse_dates=["DATE"])
    atl = long[long.station == TARGET].set_index("DATE").sort_index()
    cols = [e for e in elements if e in atl.columns]
    return atl[cols]


def live_observations(days: list[dt.date]) -> dict[str, dict]:
    """Recent Atlanta observations straight from NCEI, then the NWS.

    Only Atlanta is fetched, so this is quick. The NWS is used for days the
    archive has not published yet, and only for days whose hourly coverage
    passed the completeness check in live_data.
    """
    session = requests.Session()
    atl = (config.STATION_BY_KEY[TARGET],)
    lo, hi = min(days), max(days)

    out: dict[str, dict] = {}
    for key, vals in live_data.fetch_ncei(session, lo, hi,
                                          ("TMAX", "TMIN", "PRCP"), atl).items():
        out[key[0]] = {**vals, "source": live_data.SRC_NCEI}
    for key, vals in live_data.fetch_nws(session, lo, hi, atl, workers=2).items():
        if key[0] not in out:
            out[key[0]] = {**vals, "source": live_data.SRC_NWS}
    return out


def resolve_dates(args, archive: pd.DataFrame) -> tuple[list[dt.date], dict]:
    """Work out which dates to report, and gather observations for them."""
    today = dt.date.today()

    if args.date:
        try:
            wanted = [dt.date.fromisoformat(args.date)]
        except ValueError:
            sys.exit(f"could not read the date {args.date!r}; use YYYY-MM-DD")
        if wanted[0] > today:
            sys.exit(f"{wanted[0]} is in the future -- there is no answer yet. "
                     f"Use predict.py for that.")
        # Fetch live too, in case the date is newer than the local CSV.
        live = live_observations(wanted) if _beyond(archive, wanted[0]) else {}
        return wanted, live

    # No date given: walk back from yesterday collecting complete days.
    #
    # Only the most recent stretch needs a live lookup -- the NWS keeps about a
    # week of hourly observations, and everything older is in the local archive
    # already. So a long --last does not mean a long download.
    LIVE_WINDOW = 9
    recent = [today - dt.timedelta(days=i) for i in range(1, LIVE_WINDOW + 1)]
    live = live_observations(recent)

    horizon = max(args.last, 1) + LIVE_WINDOW + 5
    span = [today - dt.timedelta(days=i) for i in range(1, horizon)]

    complete: list[dt.date] = []
    for d in span:                       # already newest-first
        rec = live.get(d.isoformat())
        if rec and rec.get("TMAX") is not None and rec.get("TMIN") is not None:
            complete.append(d)
        elif _in_archive(archive, d):
            complete.append(d)
        if len(complete) >= args.last:
            break
    if not complete:
        sys.exit("no complete day found in the last 9 days -- are the data "
                 "sources reachable?")
    return complete[:args.last][::-1], live


def _beyond(archive: pd.DataFrame, d: dt.date) -> bool:
    return len(archive) == 0 or pd.Timestamp(d) > archive.index.max()


def _in_archive(archive: pd.DataFrame, d: dt.date) -> bool:
    ts = pd.Timestamp(d)
    if ts not in archive.index:
        return False
    row = archive.loc[ts]
    return bool(pd.notna(row.get("TMAX")) and pd.notna(row.get("TMIN")))


def observation_for(d: dt.date, archive: pd.DataFrame, live: dict) -> dict | None:
    """The observed high/low for one date, with where it came from."""
    ts = pd.Timestamp(d)
    if ts in archive.index:
        row = archive.loc[ts]
        if pd.notna(row.get("TMAX")) and pd.notna(row.get("TMIN")):
            return {"TMAX": float(row["TMAX"]), "TMIN": float(row["TMIN"]),
                    "PRCP": (float(row["PRCP"]) if pd.notna(row.get("PRCP"))
                             else None),
                    "source": "archive"}
    rec = live.get(d.isoformat())
    if rec and rec.get("TMAX") is not None and rec.get("TMIN") is not None:
        return {"TMAX": float(rec["TMAX"]), "TMIN": float(rec["TMIN"]),
                "PRCP": rec.get("PRCP"), "source": rec.get("source", "live")}
    return None


# --------------------------------------------------------------------------- #
# Hindcast
# --------------------------------------------------------------------------- #
class Hindcaster:
    """Re-runs the model on a past date using only data from before it.

    Features are rebuilt from the local archive with the *saved* climatology and
    scaler, so the inputs are identical to what the model saw in training. That
    makes this fast enough to check hundreds of days at once.
    """

    def __init__(self, model):
        self.m = model
        start = model.ck.get("start", f"{config.START_YEAR}-01-01")
        raw = ds.load_wide(elements=model.elements, start=start,
                           station_keys=model.station_keys)
        wide, frac_missing = ds.impute(raw)
        X_daily = ds.build_features(wide, model.clim, frac_missing,
                                    model.elements, model.station_keys)
        self.X = ((X_daily - model.mean) / model.std).astype(np.float32)
        self.index = wide.index
        self.pos = {ts: i for i, ts in enumerate(wide.index)}

    def available(self, target: dt.date) -> bool:
        """True if the whole input window for `target` is in the archive."""
        anchor = pd.Timestamp(target) - pd.Timedelta(days=self.m.horizon)
        i = self.pos.get(anchor)
        return i is not None and i - self.m.lookback + 1 >= 0

    @torch.no_grad()
    def predict(self, target: dt.date) -> dict | None:
        if not self.available(target):
            return None
        anchor = pd.Timestamp(target) - pd.Timedelta(days=self.m.horizon)
        i = self.pos[anchor]
        window = self.X[i - self.m.lookback + 1:i + 1][None, ...]
        return self.m.forecast(window, pd.Timestamp(target))


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def split_of(d: dt.date) -> str:
    if d <= dt.date.fromisoformat(config.TRAIN_END):
        return "train"
    if d <= dt.date.fromisoformat(config.VAL_END):
        return "val"
    return "test"


def print_one(d: dt.date, obs: dict, normals, fc: dict | None) -> None:
    bar = "═" * 60
    print(f"\n{bar}")
    print(f"  ATLANTA, {d:%A, %B %-d, %Y}  — what actually happened")
    print(bar)
    hi_n, lo_n = normals
    print(f"\n    HIGH   {obs['TMAX']:5.1f} °F     "
          f"({obs['TMAX'] - hi_n:+5.1f} vs the normal {hi_n:.1f})")
    print(f"    LOW    {obs['TMIN']:5.1f} °F     "
          f"({obs['TMIN'] - lo_n:+5.1f} vs the normal {lo_n:.1f})")
    if obs.get("PRCP") is not None:
        print(f"    PRECIP {obs['PRCP']:5.2f} in")
    label = {"archive": "NOAA GHCN-Daily archive",
             live_data.SRC_NWS: "NWS hourly observations (archive not yet published)",
             live_data.SRC_NCEI: "NOAA GHCN-Daily archive"}
    print(f"\n    source: {label.get(obs['source'], obs['source'])}")

    if fc is None:
        print("\n    (no hindcast: the model's input window is not in the "
              "local archive)")
    else:
        p_hi, p_lo = fc["temperature"]
        e_hi, e_lo = p_hi - obs["TMAX"], p_lo - obs["TMIN"]
        anchor = d - dt.timedelta(days=fc["horizon"])
        print(f"\n  The model's forecast, made {fc['horizon']} days earlier "
              f"(from data through {anchor}):")
        print(f"    HIGH   predicted {p_hi:5.1f} °F   actual {obs['TMAX']:5.1f} °F"
              f"   off by {abs(e_hi):4.1f} ({e_hi:+.1f})")
        print(f"    LOW    predicted {p_lo:5.1f} °F   actual {obs['TMIN']:5.1f} °F"
              f"   off by {abs(e_lo):4.1f} ({e_lo:+.1f})")
        c_hi, c_lo = abs(obs["TMAX"] - hi_n), abs(obs["TMIN"] - lo_n)
        better = (abs(e_hi) + abs(e_lo)) < (c_hi + c_lo)
        print(f"\n    Guessing the seasonal normal would have been off by "
              f"{c_hi:.1f} and {c_lo:.1f}.")
        print(f"    The model did {'BETTER' if better else 'WORSE'} than that "
              f"on this day.")
        sp = split_of(d)
        if sp == "train":
            print("\n    NOTE: this date is inside the training period, so the "
                  "model has\n    already seen the answer. Pick a date after "
                  f"{config.VAL_END} for a fair test.")
    print(bar + "\n")


def print_table(rows: list[tuple], show_model: bool) -> None:
    if show_model:
        hdr = (f"{'date':<12}{'high':>6}{'low':>6} │ {'pred hi':>8}{'pred lo':>8}"
               f" │ {'err hi':>7}{'err lo':>7} │ {'vs normal':>10} {'split':>6}")
    else:
        hdr = (f"{'date':<12}{'high':>6}{'low':>6}{'precip':>8} │ "
               f"{'vs normal hi/lo':>18}   {'source':>9}")
    print("\n" + hdr)
    print("─" * len(hdr))
    e_hi, e_lo, c_hi, c_lo = [], [], [], []
    for d, obs, (hi_n, lo_n), fc in rows:
        dn_hi, dn_lo = obs["TMAX"] - hi_n, obs["TMIN"] - lo_n
        if show_model:
            if fc is None:
                print(f"{d.isoformat():<12}{obs['TMAX']:>6.0f}{obs['TMIN']:>6.0f}"
                      f" │ {'--':>8}{'--':>8} │ {'--':>7}{'--':>7} │ "
                      f"{dn_hi:+5.1f}/{dn_lo:+4.1f} {split_of(d):>6}")
                continue
            p_hi, p_lo = fc["temperature"]
            eh, el = p_hi - obs["TMAX"], p_lo - obs["TMIN"]
            e_hi.append(abs(eh)); e_lo.append(abs(el))
            c_hi.append(abs(dn_hi)); c_lo.append(abs(dn_lo))
            print(f"{d.isoformat():<12}{obs['TMAX']:>6.0f}{obs['TMIN']:>6.0f}"
                  f" │ {p_hi:>8.1f}{p_lo:>8.1f} │ {eh:>+7.1f}{el:>+7.1f} │ "
                  f"{dn_hi:+5.1f}/{dn_lo:+4.1f} {split_of(d):>6}")
        else:
            prcp = f"{obs['PRCP']:.2f}" if obs.get("PRCP") is not None else "--"
            print(f"{d.isoformat():<12}{obs['TMAX']:>6.0f}{obs['TMIN']:>6.0f}"
                  f"{prcp:>8} │ {dn_hi:>+9.1f} /{dn_lo:>+6.1f}   "
                  f"{obs['source']:>9}")

    if show_model and e_hi:
        pad = " " * 12
        print(f"{'MEAN |error|':<12}{pad} │ {'':>17} │ "
              f"{np.mean(e_hi):>7.2f}{np.mean(e_lo):>7.2f}   model")
        print(f"{'':<12}{pad} │ {'':>17} │ "
              f"{np.mean(c_hi):>7.2f}{np.mean(c_lo):>7.2f}   "
              f"guessing the normal")
        won = (np.mean(e_hi) + np.mean(e_lo)) < (np.mean(c_hi) + np.mean(c_lo))
        print(f"\nOver these {len(e_hi)} days the model beat climatology: "
              f"{'YES' if won else 'NO'}.")
        print(f"This is a {len(e_hi)}-day sample, far too small to judge a "
              f"forecaster by -- a single\nunusual spell can decide it. The "
              f"full 1,758-day evaluation is in RESULTS.md.")
        if not won:
            print("A run of days far from normal will flatter climatology "
                  "here: the model\nhedges toward the seasonal average, so a "
                  "sustained hot or cold spell is\nexactly when it looks "
                  "worst. Try --last 60 for a steadier comparison.")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("date", nargs="?", default=None,
                    help="YYYY-MM-DD (default: the most recent complete day)")
    ap.add_argument("--last", type=int, default=1, metavar="N",
                    help="show the last N complete days as a table")
    ap.add_argument("--model", default=str(config.MODEL_PATH))
    ap.add_argument("--no-model", action="store_true",
                    help="just the observations, no hindcast")
    args = ap.parse_args()

    archive = archive_observations()
    dates, live = resolve_dates(args, archive)

    model, hind = None, None
    if not args.no_model:
        try:
            from predict import Forecaster
            model = Forecaster(args.model)
            hind = Hindcaster(model)
        except SystemExit:
            print("(no trained model found; showing observations only)\n")
        except Exception as e:
            print(f"(could not load the model: {type(e).__name__}: {e})\n")

    if model is None:
        clim = ds.Climatology.fit(
            ds.load_wide(elements=("TMAX", "TMIN"), start="1996-01-01"),
            np.asarray(ds.load_wide(elements=("TMAX", "TMIN"),
                                    start="1996-01-01").index
                       <= config.TRAIN_END))
    else:
        clim = model.clim

    rows = []
    for d in dates:
        obs = observation_for(d, archive, live)
        if obs is None:
            print(f"{d}: no complete observation available yet.")
            continue
        di = pd.DatetimeIndex([pd.Timestamp(d)])
        normals = tuple(clim.predict(di, f"{TARGET}_{e}")[0]
                        for e in config.TARGETS)
        fc = None
        if hind is not None:
            fc = hind.predict(d)
            if fc is not None:
                fc["horizon"] = model.horizon
        rows.append((d, obs, normals, fc))

    if not rows:
        sys.exit(1)
    if len(rows) == 1:
        d, obs, normals, fc = rows[0]
        print_one(d, obs, normals, fc)
    else:
        print_table(rows, show_model=hind is not None)


if __name__ == "__main__":
    main()
