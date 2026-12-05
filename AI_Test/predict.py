"""
Make a forecast: Atlanta's high and low temperature three days from now.

Three ways to use it
--------------------
1. Pull everything automatically and forecast (the normal case):

       python predict.py

2. Write out a spreadsheet of the recent weather, pre-filled from the live
   sources, so you can read, check or change the numbers by hand:

       python predict.py --template my_data.csv

3. Forecast from a spreadsheet you have edited (or typed yourself):

       python predict.py --from-csv my_data.csv

Any cell you leave blank in the CSV is filled in for you -- temperatures from
that date's long-term normal for that station, precipitation as zero, and wind
from its typical training value -- so a partly-filled sheet still works. The
report always states how many values were filled in, because a forecast built
mostly from filled-in normals is really just a climatology guess.

What the numbers mean
---------------------
The model predicts a temperature *anomaly* (how far from normal), which is then
added to the target date's long-term normal to give a temperature in degrees F.
The +/- range is one standard deviation of the model's error on data it never
trained on, so the true value should land inside it about 2 times in 3.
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
from model import WeatherGRU


# --------------------------------------------------------------------------- #
# Loading the trained model
# --------------------------------------------------------------------------- #
class Forecaster:
    """A trained ensemble plus everything needed to reproduce its inputs.

    The checkpoint stores not just the network weights but the exact feature
    recipe used in training: which stations, which variables, the climatology
    coefficients and the feature scaling. Prediction must reuse all of it --
    rebuilding any part slightly differently would silently feed the network
    inputs on a different scale than it learned on.
    """

    def __init__(self, path=None):
        path = path or config.MODEL_PATH
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        except FileNotFoundError:
            sys.exit(f"no trained model at {path}\n"
                     f"train one first:  python train.py")
        self.ck = ck
        self.elements = tuple(ck["elements"])
        self.station_keys = tuple(ck.get("station_keys", config.ALL_KEYS))
        self.stations = config.stations_for(self.station_keys)
        self.lookback = int(ck["lookback"])
        self.horizon = int(ck["horizon"])
        self.clim = ds.Climatology.from_dict(ck["climatology"])
        self.mean = np.asarray(ck["scaler_mean"], dtype=np.float32)
        self.std = np.asarray(ck["scaler_std"], dtype=np.float32)
        self.feature_names = list(ck["feature_names"])
        self.medians = ck.get("column_medians", {})
        self.resid_std = np.asarray(ck.get("resid_std", [3.0, 3.0]), dtype=float)
        self.resid_bias = np.asarray(ck.get("resid_bias", [0.0, 0.0]), dtype=float)

        self.nets = []
        for sd in ck["state_dicts"]:
            net = WeatherGRU(int(ck["n_features"]), ck["hparams"]["hidden"],
                             ck["hparams"]["layers"], ck["hparams"]["dropout"],
                             ck["hparams"]["head_hidden"], len(config.TARGETS),
                             lookback=self.lookback,
                             skip=ck["hparams"].get("skip", False))
            net.load_state_dict(sd)
            net.eval()
            self.nets.append(net)

    # ---------------- input assembly ---------------- #
    def columns(self) -> list[str]:
        return [f"{s.key}_{el}" for s in self.stations for el in self.elements]

    def fill_missing(self, wide: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fill any remaining holes sensibly. Returns (filled, was_filled)."""
        was = wide.isna()
        out = wide.copy()

        # Short holes: interpolate in time -- weather is strongly autocorrelated
        # from one day to the next.
        out = out.interpolate(method="time", limit=2, limit_direction="both")

        clim_df = self.clim.frame(pd.DatetimeIndex(out.index))
        for st in self.stations:
            for el in self.elements:
                col = f"{st.key}_{el}"
                if col not in out or not out[col].isna().any():
                    continue
                if el in ("TMAX", "TMIN"):
                    # The best guess for an unknown temperature is the normal
                    # value for that date at that station.
                    out[col] = out[col].fillna(clim_df[f"{st.key}_{el}"])
                elif el == "PRCP":
                    out[col] = out[col].fillna(0.0)
                else:
                    out[col] = out[col].fillna(self.medians.get(col, 0.0))
        return out.fillna(0.0), was

    def features_from_wide(self, wide: pd.DataFrame, frac_filled: pd.Series
                           ) -> np.ndarray:
        """Wide table -> one scaled (1, lookback, n_features) input tensor."""
        X = ds.build_features(wide, self.clim, frac_filled,
                              self.elements, self.station_keys)
        if X.shape[1] != len(self.feature_names):
            sys.exit(f"feature mismatch: built {X.shape[1]}, model expects "
                     f"{len(self.feature_names)}. The station list or element "
                     f"list in config.py changed since training -- retrain.")
        Xs = (X - self.mean) / self.std
        return Xs[None, -self.lookback:, :].astype(np.float32)

    # ---------------- the forecast ---------------- #
    @torch.no_grad()
    def forecast(self, X: np.ndarray, target_date: pd.Timestamp) -> dict:
        xb = torch.from_numpy(X)
        member_anoms = np.stack([n(xb).numpy()[0] for n in self.nets])  # (k, 2)
        anom = member_anoms.mean(axis=0)
        spread = member_anoms.std(axis=0) if len(self.nets) > 1 else np.zeros(2)

        di = pd.DatetimeIndex([target_date])
        normals = np.array([self.clim.predict(di, f"{config.TARGET_KEY}_{el}")[0]
                            for el in config.TARGETS])

        # Correct the small systematic offset measured on held-out data.
        anom_corrected = anom - self.resid_bias
        return {
            "anomaly": anom_corrected,
            "normal": normals,
            "temperature": normals + anom_corrected,
            "uncertainty": self.resid_std,
            "ensemble_spread": spread,
            "members": member_anoms + normals,
        }


# --------------------------------------------------------------------------- #
# CSV template / manual entry
# --------------------------------------------------------------------------- #
def wide_to_long(wide: pd.DataFrame, elements, stations) -> pd.DataFrame:
    rows = []
    for d in wide.index:
        for st in stations:
            row = {"DATE": d.date().isoformat(), "station": st.key,
                   "name": st.name}
            for el in elements:
                v = wide.at[d, f"{st.key}_{el}"]
                row[el] = "" if pd.isna(v) else round(float(v), 2)
            rows.append(row)
    return pd.DataFrame(rows)


def long_to_wide(long: pd.DataFrame, elements, stations,
                 anchor: dt.date, lookback: int) -> pd.DataFrame:
    """Read an edited CSV back into the wide layout the model expects."""
    long = long.copy()
    long["DATE"] = pd.to_datetime(long["DATE"])
    days = pd.DatetimeIndex([pd.Timestamp(anchor - dt.timedelta(days=i))
                             for i in range(lookback - 1, -1, -1)])
    cols = [f"{s.key}_{el}" for s in stations for el in elements]
    wide = pd.DataFrame(np.nan, index=days, columns=cols, dtype=float)

    unknown = sorted(set(long["station"]) - {s.key for s in stations})
    if unknown:
        print(f"  note: ignoring unknown station(s) {unknown}")

    used = 0
    for _, r in long.iterrows():
        if r["station"] not in {s.key for s in stations} or r["DATE"] not in days:
            continue
        for el in elements:
            if el not in long.columns:
                continue
            v = pd.to_numeric(r.get(el), errors="coerce")
            if pd.notna(v):
                wide.at[r["DATE"], f"{r['station']}_{el}"] = float(v)
                used += 1
    print(f"  read {used:,} values from the CSV")
    wide.index.name = "DATE"
    return wide


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_report(fc: dict, anchor: dt.date, target: dt.date, model: Forecaster,
                 filled_note: str, prov: pd.DataFrame | None,
                 recent: pd.DataFrame | None) -> None:
    hi, lo = fc["temperature"]
    hi_n, lo_n = fc["normal"]
    hi_a, lo_a = fc["anomaly"]
    hi_u, lo_u = fc["uncertainty"]

    lead = (target - dt.date.today()).days
    when = {0: "later today", 1: "tomorrow", -1: "yesterday"}.get(
        lead, f"{lead} days from today" if lead > 0 else f"{-lead} days ago")

    bar = "═" * 64
    print(f"\n{bar}")
    print(f"  ATLANTA FORECAST FOR {target:%A, %B %-d, %Y}  ({when})")
    print(f"  {model.horizon} days after {anchor:%a %b %-d}, the last day of "
          f"input data")
    print(bar)
    print(f"\n    HIGH   {hi:5.1f} °F    ± {hi_u:.1f}      "
          f"(normal for the date: {hi_n:.1f})")
    print(f"    LOW    {lo:5.1f} °F    ± {lo_u:.1f}      "
          f"(normal for the date: {lo_n:.1f})")

    def phrase(a: float) -> str:
        if abs(a) < 1.5: return "about normal"
        word = "warmer" if a > 0 else "colder"
        mag = "slightly " if abs(a) < 3 else "much " if abs(a) > 8 else ""
        return f"{mag}{word} than normal"

    print(f"\n    high: {hi_a:+.1f} °F vs normal  ->  {phrase(hi_a)}")
    print(f"    low:  {lo_a:+.1f} °F vs normal  ->  {phrase(lo_a)}")

    if len(model.nets) > 1:
        sp_hi, sp_lo = fc["ensemble_spread"]
        mem = fc["members"]
        print(f"\n    the {len(model.nets)} ensemble members predicted:")
        print("      high  " + "  ".join(f"{m[0]:5.1f}" for m in mem)
              + f"   (spread {sp_hi:.2f})")
        print("      low   " + "  ".join(f"{m[1]:5.1f}" for m in mem)
              + f"   (spread {sp_lo:.2f})")
        print("    members agreeing closely means the models are confident; it "
              "does\n    NOT shrink the +/- above, which is measured error on "
              "real held-out days.")

    if recent is not None:
        print(f"\n  Atlanta over the {len(recent)} days feeding this forecast:")
        print(f"    {'date':<12}{'high':>7}{'low':>7}{'precip':>9}")
        for d, row in recent.iterrows():
            print(f"    {d.date().isoformat():<12}"
                  f"{row.get('ATL_TMAX', float('nan')):>7.0f}"
                  f"{row.get('ATL_TMIN', float('nan')):>7.0f}"
                  f"{row.get('ATL_PRCP', float('nan')):>9.2f}")

    if prov is not None and len(prov):
        # The final input day matters most, so say plainly where it came from.
        last = prov.iloc[-1].value_counts()
        measured = int(last.get(live_data.SRC_NCEI, 0) + last.get(live_data.SRC_NWS, 0))
        if measured < 0.6 * len(prov.columns):
            print(f"\n  NOTE: only {measured} of {len(prov.columns)} values for "
                  f"{prov.index[-1].date()} (the last input day) came from\n"
                  f"  station measurements; the rest are gridded estimates. "
                  f"Anchoring a day\n  earlier (--anchor "
                  f"{(prov.index[-1].date() - dt.timedelta(days=1))}) would use "
                  f"only measured data.")

    if prov is not None:
        counts = prov.stack().value_counts()
        total = int(prov.size)
        print(f"\n  where the {total:,} input values came from:")
        labels = {live_data.SRC_NCEI: "NCEI GHCN-Daily archive",
                  live_data.SRC_NWS: "NWS station observations",
                  live_data.SRC_OM: "Open-Meteo (gridded)",
                  "MISSING": "not available -> filled in"}
        for src, n in counts.items():
            print(f"    {labels.get(src, src):<28} {n:5d}  ({n / total:5.1%})")

    if filled_note:
        print(f"\n  {filled_note}")
    print(f"\n  model: {len(model.nets)}-member ensemble, "
          f"{len(model.station_keys)} stations, {model.lookback}-day lookback")
    ts = model.ck.get("test_scores", {})
    if ts:
        print(f"  measured on held-out days: high MAE {ts.get('mae_TMAX', 0):.2f} °F, "
              f"low MAE {ts.get('mae_TMIN', 0):.2f} °F")
    print(f"  trained {model.ck.get('trained_at', '?')}")
    print()
    print("  This is a science-fair model built from surface station data. For")
    print("  decisions, use the National Weather Service: weather.gov/ffc")
    print(bar + "\n")


def resolve_anchor(text: str | None) -> dt.date:
    """Work out the last day of input data.

    Defaults to yesterday rather than today. Today's high and low have not
    happened yet, so no station can report them and they would have to be filled
    in from a gridded model estimate; yesterday is a complete, measured day.
    """
    today = dt.date.today()
    if text is None:
        return today - dt.timedelta(days=config.DEFAULT_ANCHOR_LAG)
    t = text.strip().lower()
    if t == "today":
        return today
    if t == "yesterday":
        return today - dt.timedelta(days=1)
    try:
        return dt.date.fromisoformat(t)
    except ValueError:
        sys.exit(f"could not read --anchor {text!r}; use YYYY-MM-DD, "
                 f"'today' or 'yesterday'")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(config.MODEL_PATH))
    ap.add_argument("--anchor", default=None, metavar="DATE",
                    help="last day of input data: YYYY-MM-DD, 'yesterday' "
                         "(the default) or 'today'")
    ap.add_argument("--template", metavar="CSV",
                    help="write a pre-filled CSV of recent weather and exit")
    ap.add_argument("--from-csv", metavar="CSV",
                    help="read the recent weather from this CSV instead of the web")
    ap.add_argument("--no-nws", action="store_true",
                    help="skip NWS observations (offline/debug)")
    ap.add_argument("--no-open-meteo", action="store_true",
                    help="skip Open-Meteo (offline/debug)")
    ap.add_argument("--quiet", action="store_true", help="less chatter")
    args = ap.parse_args()

    model = Forecaster(args.model)
    anchor = resolve_anchor(args.anchor)
    target = anchor + dt.timedelta(days=model.horizon)

    prov = None
    if args.from_csv:
        print(f"reading recent weather from {args.from_csv}")
        long = pd.read_csv(args.from_csv)
        wide = long_to_wide(long, model.elements, model.stations,
                            anchor, model.lookback)
    else:
        wide, prov = live_data.assemble(
            anchor, model.lookback, model.elements,
            station_keys=model.station_keys,
            use_nws=not args.no_nws, use_om=not args.no_open_meteo,
            verbose=not args.quiet)

    if args.template:
        long = wide_to_long(wide, model.elements, model.stations)
        long.to_csv(args.template, index=False)
        n_blank = int((long[list(model.elements)] == "").sum().sum())
        print(f"\nwrote {args.template}")
        print(f"  {len(long):,} rows ({model.lookback} days x "
              f"{len(model.stations)} stations), {n_blank} blank cells")
        print("\nEdit it in any spreadsheet program, then run:")
        print(f"  python predict.py --from-csv {args.template} "
              f"--anchor {anchor}")
        print(f"\nThat will forecast {target:%A %B %-d} "
              f"({model.horizon} days after {anchor}).")
        return

    filled, was_missing = model.fill_missing(wide)
    n_missing = int(was_missing.sum().sum())
    frac_filled = was_missing.mean(axis=1).astype(float)

    note = ""
    if n_missing:
        pct = n_missing / was_missing.size
        note = (f"{n_missing:,} of {was_missing.size:,} input values "
                f"({pct:.1%}) were not available and were filled in.")
        if pct > 0.35:
            note += ("\n  WARNING: that is a large share of the input. With this "
                     "much missing\n  data the forecast leans mostly on seasonal "
                     "normals, not on today's weather.")

    X = model.features_from_wide(filled, frac_filled)
    fc = model.forecast(X, pd.Timestamp(target))

    atl_cols = [f"ATL_{e}" for e in ("TMAX", "TMIN", "PRCP")
                if f"ATL_{e}" in filled.columns]
    recent = filled[atl_cols].tail(7) if atl_cols and not args.quiet else None

    print_report(fc, anchor, target, model, note, prov, recent)


if __name__ == "__main__":
    main()
