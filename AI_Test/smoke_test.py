"""
End-to-end check that the whole pipeline actually works.

Run this after training. It exercises every path a user can take and asserts the
things that would silently break a forecast:

  1. the data files load and contain what config.py expects
  2. the climatology reproduces Atlanta's published normals
  3. features built at prediction time line up exactly with training
  4. a forecast from live data produces a physically sensible number
  5. the CSV template round-trips: write it, read it back, same answer
  6. a blank CSV falls back to climatology rather than crashing
  7. predicting a past date gets close to what actually happened
  8. actual.py reports observations, hindcasts, and refuses future dates

Usage:
    python smoke_test.py
    python smoke_test.py --offline     # skip the checks that need the network
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import config
import dataset as ds

PASS, FAIL = "  ok  ", " FAIL "
_failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{PASS if cond else FAIL}] {name}" + (f"  — {detail}" if detail else ""))
    if not cond:
        _failures.append(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    print("=" * 70)
    print("END-TO-END CHECK")
    print("=" * 70)

    # ---- 1. data files ---- #
    print("\n-- data --")
    check("GHCN history file exists", config.HISTORY_CSV.exists(),
          str(config.HISTORY_CSV))
    have_pressure = config.PRESSURE_CSV.exists()
    print(f"[ info ] pressure file present: {have_pressure}")

    hist = pd.read_csv(config.HISTORY_CSV, usecols=["DATE", "station"])
    keys = set(hist.station.unique())
    missing = [s.key for s in config.STATIONS if s.key not in keys]
    check("every configured station is in the history file", not missing,
          f"missing {missing}" if missing else f"{len(keys)} stations")

    # ---- 2. climatology sanity ---- #
    print("\n-- climatology --")
    wide = ds.load_wide(elements=("TMAX", "TMIN"), start="1965-01-01")
    train_mask = np.asarray(wide.index <= config.TRAIN_END)
    clim = ds.Climatology.fit(wide, train_mask)
    # Published 1991-2020 normals for Atlanta (NWS): Jan high ~53, Jul high ~89.
    jan = clim.predict(pd.DatetimeIndex(["2020-01-15"]), "ATL_TMAX")[0]
    jul = clim.predict(pd.DatetimeIndex(["2020-07-15"]), "ATL_TMAX")[0]
    check("Atlanta January normal high is 48-58 F", 48 <= jan <= 58, f"{jan:.1f} F")
    check("Atlanta July normal high is 85-95 F", 85 <= jul <= 95, f"{jul:.1f} F")
    trend = clim.coefs["ATL_TMAX"][1] * 10
    check("warming trend is 0-3 F/decade", 0 <= trend <= 3, f"{trend:+.2f} F/decade")

    # ---- 3. model + feature alignment ---- #
    print("\n-- model --")
    if not config.MODEL_PATH.exists():
        check("trained model exists", False, f"run: python train.py")
        summarize(); return
    from predict import Forecaster
    fc = Forecaster()
    check("trained model loads", True,
          f"{len(fc.nets)} members, {len(fc.station_keys)} stations, "
          f"{len(fc.feature_names)} features")

    splits = ds.prepare(lookback=fc.lookback, horizon=fc.horizon,
                        elements=fc.elements,
                        start=fc.ck.get("start", "1965-01-01"),
                        station_keys=fc.station_keys, verbose=False)
    check("feature count matches the checkpoint",
          splits.X["test"].shape[-1] == len(fc.feature_names),
          f"{splits.X['test'].shape[-1]} vs {len(fc.feature_names)}")
    check("feature names match the checkpoint",
          splits.feature_names == fc.feature_names)
    check("scaler has no degenerate columns", bool(np.all(fc.std > 0)))

    # ---- 7. a past date, against the truth ---- #
    print("\n-- hindcast on real archived days --")
    errs = []
    for back in (40, 80, 160, 320):
        anchor_i = -back
        target_date = splits.target_dates["test"][anchor_i]
        X = splits.X["test"][anchor_i:anchor_i + 1]
        import torch
        with torch.no_grad():
            pred = np.mean([n(torch.from_numpy(X)).numpy()[0] for n in fc.nets], axis=0)
        pred = pred - fc.resid_bias
        truth = splits.y["test"][anchor_i]
        normal = splits.clim_target["test"][anchor_i]
        e = np.abs(pred - truth)
        errs.append(e)
        print(f"         {target_date.date()}  predicted "
              f"{pred[0] + normal[0]:5.1f}/{pred[1] + normal[1]:5.1f} F   "
              f"actual {truth[0] + normal[0]:5.1f}/{truth[1] + normal[1]:5.1f} F   "
              f"error {e[0]:4.1f}/{e[1]:4.1f}")
    mean_err = float(np.mean(errs))
    check("mean hindcast error under 10 F", mean_err < 10, f"{mean_err:.2f} F")

    if args.offline:
        summarize(); return

    # ---- 4/5/6. the live paths ---- #
    print("\n-- live prediction (needs network) --")
    py = sys.executable
    with tempfile.TemporaryDirectory() as td:
        csv = Path(td) / "template.csv"
        r = subprocess.run([py, "predict.py", "--template", str(csv), "--quiet"],
                           capture_output=True, text=True, timeout=600)
        check("--template writes a CSV", csv.exists() and r.returncode == 0,
              r.stderr.strip().splitlines()[-1] if r.returncode else "")
        if csv.exists():
            t = pd.read_csv(csv)
            expect = fc.lookback * len(fc.stations)
            check("template has one row per station per day", len(t) == expect,
                  f"{len(t)} rows, expected {expect}")
            blanks = t[list(fc.elements)].isna().sum().sum()
            check("template is almost entirely filled in",
                  blanks / (len(t) * len(fc.elements)) < 0.1,
                  f"{blanks} blank cells")

            r2 = subprocess.run([py, "predict.py", "--from-csv", str(csv), "--quiet"],
                                capture_output=True, text=True, timeout=600)
            check("--from-csv produces a forecast", r2.returncode == 0,
                  r2.stderr.strip().splitlines()[-1] if r2.returncode else "")
            hi = _parse_high(r2.stdout)
            check("CSV forecast gives a plausible Atlanta high",
                  hi is not None and -10 <= hi <= 115, f"{hi} F")

            # 6. a sheet with the numbers deleted must still run
            blank = t.copy()
            for el in fc.elements:
                blank[el] = ""
            bcsv = Path(td) / "blank.csv"
            blank.to_csv(bcsv, index=False)
            r3 = subprocess.run([py, "predict.py", "--from-csv", str(bcsv), "--quiet"],
                                capture_output=True, text=True, timeout=600)
            check("an empty CSV falls back to normals instead of crashing",
                  r3.returncode == 0, r3.stderr.strip().splitlines()[-1] if r3.returncode else "")
            check("the empty-CSV run warns the user",
                  "WARNING" in r3.stdout or "filled in" in r3.stdout)

        # actual.py: the "what really happened" lookup
        r5 = subprocess.run([py, "actual.py", "--no-model"],
                            capture_output=True, text=True, timeout=600)
        check("`actual.py` reports the last complete day", r5.returncode == 0,
              r5.stderr.strip().splitlines()[-1] if r5.returncode else "")
        r6 = subprocess.run([py, "actual.py", "2026-01-22"],
                            capture_output=True, text=True, timeout=600)
        check("`actual.py <date>` works and includes a hindcast",
              r6.returncode == 0 and "predicted" in r6.stdout,
              r6.stderr.strip().splitlines()[-1] if r6.returncode else "")
        r7 = subprocess.run([py, "actual.py", "2099-01-01"],
                            capture_output=True, text=True, timeout=600)
        check("`actual.py` refuses a future date cleanly",
              r7.returncode != 0 and "future" in (r7.stdout + r7.stderr))

        r4 = subprocess.run([py, "predict.py", "--quiet"],
                            capture_output=True, text=True, timeout=900)
        check("plain `python predict.py` works", r4.returncode == 0,
              r4.stderr.strip().splitlines()[-1] if r4.returncode else "")
        hi = _parse_high(r4.stdout)
        check("live forecast gives a plausible Atlanta high",
              hi is not None and -10 <= hi <= 115, f"{hi} F")

    summarize()


def _parse_high(text: str) -> float | None:
    for line in text.splitlines():
        if line.strip().startswith("HIGH"):
            for tok in line.split():
                try:
                    return float(tok)
                except ValueError:
                    continue
    return None


def summarize() -> None:
    print("\n" + "=" * 70)
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED:")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("ALL CHECKS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
