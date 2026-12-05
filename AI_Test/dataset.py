"""
Turn the raw daily station records into tensors the network can learn from.

The pipeline, in order:

1.  PIVOT       long table (date, station, element) -> wide table, one row/day.
2.  IMPUTE      fill the small number of missing values (<1% of cells).
3.  CLIMATOLOGY fit each station's normal annual temperature cycle, so the
                model can work with *anomalies* ("7 degrees warmer than normal
                for this date") instead of raw temperatures.
4.  FEATURIZE   build the per-day feature vector.
5.  WINDOW      slice into (14 days of input -> temperature 3 days later) pairs.
6.  SPLIT/SCALE chronological train/val/test split; standardize using
                train-set statistics only.

Why anomalies?  Raw Atlanta highs swing from ~30F to ~100F across the year, and
almost all of that variance is just "what month is it". Subtracting the normal
annual cycle removes that easy, known part of the signal so the network can
spend its capacity on the genuinely hard part: how far from normal will it be?

The element set and start year are parameters, because they trade off against
each other: wind speed and direction only exist from 1996, while temperature and
precipitation reach back to 1948. Using wind costs two thirds of the training
data, so which is better is an empirical question -- see `sweep.py`.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

# How many harmonics of the annual cycle to fit. Three (annual, semiannual,
# four-month) is plenty to describe a smooth seasonal temperature curve.
N_HARMONICS = 3
REF_YEAR = 2010.0        # centre of the warming-trend term


# --------------------------------------------------------------------------- #
# 1-2. Load, pivot, impute
# --------------------------------------------------------------------------- #
def _pivot(path, elements: list[str], hint: str) -> pd.DataFrame:
    """Read one long CSV and pivot the requested elements to wide columns."""
    if not pathlib.Path(path).exists():
        raise FileNotFoundError(f"{path} not found; run: python {hint}")
    long = pd.read_csv(path, parse_dates=["DATE"])
    missing = set(elements) - set(long.columns)
    if missing:
        raise ValueError(f"{path} has no column(s) {sorted(missing)}; "
                         f"re-run {hint}")
    wide = long.pivot_table(index="DATE", columns="station",
                            values=list(elements), aggfunc="first")
    # Flatten the ('TMAX', 'ATL') MultiIndex into 'ATL_TMAX'.
    wide.columns = [f"{st}_{el}" for el, st in wide.columns]
    return wide


def load_wide(path=None, elements: tuple[str, ...] | None = None,
              start: str | None = None,
              station_keys: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Load the CSV and reshape to one row per date, columns 'STATION_ELEMENT'."""
    path = path or config.HISTORY_CSV
    elements = tuple(elements or config.DEFAULT_ELEMENTS)

    # Elements live in two files: the GHCN station record and the ERA5 pressure
    # series. Split the request by which file supplies it.
    ghcn_want = [e for e in elements if e not in config.PRESSURE_ELEMENTS]
    pmsl_want = [e for e in elements if e in config.PRESSURE_ELEMENTS]

    frames = []
    if ghcn_want:
        frames.append(_pivot(path, ghcn_want, "fetch_history.py"))
    if pmsl_want:
        frames.append(_pivot(config.PRESSURE_CSV, pmsl_want, "fetch_pressure.py"))

    wide = frames[0] if len(frames) == 1 else frames[0].join(frames[1:], how="outer")

    # The two sources end on different days -- the ERA5 pressure series runs
    # through today while GHCN-Daily lags about three days. Trim to the span
    # where the forecast target itself is real, so the imputation step below can
    # never invent an Atlanta temperature that the model is then scored against.
    for el in ("TMAX", "TMIN"):
        col = f"{config.TARGET_KEY}_{el}"
        if col in wide.columns:
            present = wide.index[wide[col].notna()]
            if len(present):
                wide = wide.loc[present.min():present.max()]

    if start:
        wide = wide[wide.index >= pd.Timestamp(start)]

    # Re-index onto a gap-free daily calendar so that row i+1 is always the day
    # after row i -- the windowing step below depends on that.
    full_idx = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    wide = wide.reindex(full_idx).sort_index()
    wide.index.name = "DATE"

    stations = config.stations_for(station_keys)
    want = []
    for s in stations:
        for el in elements:
            if el in config.PRESSURE_ELEMENTS and \
                    s.key not in config.PRESSURE_STATION_KEYS:
                continue
            want.append(f"{s.key}_{el}")
    have_cols = set(wide.columns)
    absent = [c for c in want if c not in have_cols]
    if absent:
        hint = ("fetch_pressure.py"
                if any(c.rsplit("_", 1)[-1] in config.PRESSURE_ELEMENTS
                       for c in absent)
                else "fetch_history.py")
        raise ValueError(f"missing {len(absent)} column(s), e.g. {absent[:4]}; "
                         f"re-run python {hint}")
    return wide[want]


def impute(wide: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Fill missing cells; also return the per-day share of cells imputed.

    Short gaps are interpolated in time (weather is highly autocorrelated, so a
    one-day hole is well approximated by its neighbours). Anything still missing
    falls back to that column's day-of-year mean.
    """
    frac_missing = wide.isna().mean(axis=1)

    out = wide.interpolate(method="time", limit=3, limit_direction="both")

    # Remaining holes (long outages) -> day-of-year mean for that column.
    doy = out.index.dayofyear
    for col in out.columns:
        if out[col].isna().any():
            doy_mean = out[col].groupby(doy).transform("mean")
            out[col] = out[col].fillna(doy_mean)
    # Last resort: a column absent for an entire day-of-year.
    out = out.fillna(out.mean(numeric_only=True)).fillna(0.0)
    return out, frac_missing


# --------------------------------------------------------------------------- #
# 3. Climatology
# --------------------------------------------------------------------------- #
def _harmonic_design(dates: pd.DatetimeIndex) -> np.ndarray:
    """Design matrix: [1, year-trend, cos/sin of 1..N_HARMONICS annual cycles]."""
    doy = np.asarray(dates.dayofyear, dtype=float)
    year = np.asarray(dates.year, dtype=float) + (doy - 1) / 365.25
    theta = 2.0 * np.pi * doy / 365.25

    cols = [np.ones_like(doy), year - REF_YEAR]
    for k in range(1, N_HARMONICS + 1):
        cols += [np.cos(k * theta), np.sin(k * theta)]
    return np.column_stack(cols)


@dataclass
class Climatology:
    """Normal TMAX/TMIN for every station as a smooth function of the date.

    Fitted by least squares as a constant + slow linear warming trend + three
    harmonics of the annual cycle. Fitted on the TRAINING period only, so that
    no information from the validation/test years leaks into the features.

    The linear year term matters: the Southeast has warmed about 1 F per decade
    over this record, so a climatology without a trend would make every recent
    year look anomalously warm.
    """
    coefs: dict[str, np.ndarray]

    @classmethod
    def fit(cls, wide: pd.DataFrame, fit_mask: np.ndarray,
            station_keys: tuple[str, ...] | None = None) -> "Climatology":
        X = _harmonic_design(wide.index)[fit_mask]
        coefs = {}
        for col in cls.columns(station_keys):
            if col not in wide.columns:
                continue        # that station's temperature was not loaded
            y = np.asarray(wide[col], dtype=float)[fit_mask]
            ok = np.isfinite(y)
            coefs[col], *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        return cls(coefs)

    @staticmethod
    def columns(station_keys: tuple[str, ...] | None = None) -> list[str]:
        """Every station's TMAX/TMIN gets a climatology."""
        return [f"{s.key}_{el}" for s in config.stations_for(station_keys)
                for el in ("TMAX", "TMIN")]

    def predict(self, dates: pd.DatetimeIndex, col: str) -> np.ndarray:
        return _harmonic_design(dates) @ self.coefs[col]

    def frame(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Normal values for every column this climatology was fitted for."""
        return pd.DataFrame({c: self.predict(dates, c) for c in self.coefs},
                            index=dates)

    def to_dict(self) -> dict:
        return {"coefs": {k: v.tolist() for k, v in self.coefs.items()},
                "n_harmonics": N_HARMONICS, "ref_year": REF_YEAR}

    @classmethod
    def from_dict(cls, d: dict) -> "Climatology":
        return cls({k: np.asarray(v, dtype=float) for k, v in d["coefs"].items()})


# --------------------------------------------------------------------------- #
# 4. Feature construction
# --------------------------------------------------------------------------- #
def feature_names(elements: tuple[str, ...] | None = None,
                  station_keys: tuple[str, ...] | None = None) -> list[str]:
    """Human-readable name of every column of the per-day feature vector."""
    elements = tuple(elements or config.DEFAULT_ELEMENTS)
    names: list[str] = []
    for s in config.stations_for(station_keys):
        if "TMAX" in elements:
            names.append(f"{s.key}_TMAX_anom")
        if "TMIN" in elements:
            names.append(f"{s.key}_TMIN_anom")
        if "TMAX" in elements and "TMIN" in elements:
            names.append(f"{s.key}_TRANGE")
        if "PRCP" in elements:
            names.append(f"{s.key}_PRCP_log")
        if "AWND" in elements:
            names.append(f"{s.key}_AWND")
        if "WSF2" in elements:
            names.append(f"{s.key}_WSF2")
        if "WDF2" in elements:
            names += [f"{s.key}_WDIR_sin", f"{s.key}_WDIR_cos"]
        if "PMSL" in elements and s.key in config.PRESSURE_STATION_KEYS:
            names.append(f"{s.key}_PMSL")

    names += ["doy_sin", "doy_cos", "frac_imputed"]
    return names


def build_features(wide: pd.DataFrame, clim: Climatology, frac_missing: pd.Series,
                   elements: tuple[str, ...] | None = None,
                   station_keys: tuple[str, ...] | None = None) -> np.ndarray:
    """Per-day feature matrix, shape (n_days, n_features)."""
    elements = tuple(elements or config.DEFAULT_ELEMENTS)
    clim_df = clim.frame(wide.index)
    cols: list[np.ndarray] = []

    def col(name: str) -> np.ndarray:
        return np.asarray(wide[name], dtype=float)

    for s in config.stations_for(station_keys):
        if "TMAX" in elements:
            # Departure from the date's normal value -- the core signal.
            cols.append(col(f"{s.key}_TMAX") - np.asarray(clim_df[f"{s.key}_TMAX"], float))
        if "TMIN" in elements:
            cols.append(col(f"{s.key}_TMIN") - np.asarray(clim_df[f"{s.key}_TMIN"], float))
        if "TMAX" in elements and "TMIN" in elements:
            # Diurnal range: wide => clear and dry, narrow => cloudy or wet.
            cols.append(col(f"{s.key}_TMAX") - col(f"{s.key}_TMIN"))
        if "PRCP" in elements:
            # Precipitation is extremely skewed (most days are 0.00"), so
            # compress it with log1p; wet ground and clouds both damp temps.
            cols.append(np.log1p(np.clip(col(f"{s.key}_PRCP"), 0, None)))
        if "AWND" in elements:
            cols.append(col(f"{s.key}_AWND"))
        if "WSF2" in elements:
            cols.append(col(f"{s.key}_WSF2"))
        if "WDF2" in elements:
            # Wind direction is circular: 359 deg and 1 deg are neighbours, so
            # it must be encoded as a point on the unit circle, not a number.
            wdir = np.deg2rad(col(f"{s.key}_WDF2"))
            cols += [np.sin(wdir), np.cos(wdir)]
        if "PMSL" in elements and s.key in config.PRESSURE_STATION_KEYS:
            # Sea-level pressure, left in hPa; the scaler centres it. Across
            # the network these values are a coarse map of the highs and lows
            # steering the weather toward Atlanta.
            cols.append(col(f"{s.key}_PMSL"))


    # Where we are in the year. The model needs this even though the seasonal
    # mean has been removed, because the *variability* is seasonal: January
    # anomalies in Georgia are far larger than July ones.
    theta = 2.0 * np.pi * np.asarray(wide.index.dayofyear, dtype=float) / 365.25
    cols += [np.sin(theta), np.cos(theta),
             np.asarray(frac_missing.reindex(wide.index).fillna(0.0), dtype=float)]

    X = np.column_stack(cols).astype(np.float32)
    expect = len(feature_names(elements, station_keys))
    assert X.shape[1] == expect, (X.shape, expect)
    return X


def build_targets(wide: pd.DataFrame, clim: Climatology) -> np.ndarray:
    """Atlanta's TMAX/TMIN anomaly on each day, shape (n_days, 2)."""
    clim_df = clim.frame(wide.index)
    return np.column_stack([
        np.asarray(wide[f"{config.TARGET_KEY}_{el}"], dtype=float)
        - np.asarray(clim_df[f"{config.TARGET_KEY}_{el}"], dtype=float)
        for el in config.TARGETS
    ]).astype(np.float32)


# --------------------------------------------------------------------------- #
# 5-6. Windowing, splitting, scaling
# --------------------------------------------------------------------------- #
@dataclass
class Splits:
    """Windowed, scaled data ready for PyTorch, plus the metadata to undo it."""
    X: dict[str, np.ndarray]            # (n_windows, lookback, n_features)
    y: dict[str, np.ndarray]            # (n_windows, 2) target anomalies, deg F
    target_dates: dict[str, pd.DatetimeIndex]
    clim_target: dict[str, np.ndarray]  # (n_windows, 2) normals on target day
    persistence: dict[str, np.ndarray]  # (n_windows, 2) last input day's anomaly
    mean: np.ndarray
    std: np.ndarray
    clim: Climatology
    feature_names: list[str]
    elements: tuple[str, ...] = config.ELEMENTS
    station_keys: tuple[str, ...] = config.ALL_KEYS
    info: dict = field(default_factory=dict)


def make_windows(n_days: int, lookback: int, horizon: int) -> np.ndarray:
    """Start index of every usable window.

    Window i uses days [i, i+lookback) as input and day i+lookback-1+horizon as
    the target, so the last valid start is n_days - lookback - horizon.
    """
    return np.arange(0, n_days - lookback - horizon + 1, dtype=int)


def prepare(path=None, lookback: int | None = None, horizon: int | None = None,
            elements: tuple[str, ...] | None = None, start: str | None = None,
            station_keys: tuple[str, ...] | None = None,
            verbose: bool = True) -> Splits:
    lookback = lookback or config.LOOKBACK
    horizon = horizon or config.HORIZON
    elements = tuple(elements or config.DEFAULT_ELEMENTS)
    start = start or f"{config.START_YEAR}-01-01"
    station_keys = tuple(station_keys) if station_keys else config.ALL_KEYS

    # The forecast target is always Atlanta's TMAX and TMIN, and the climatology
    # is built from them, so they are loaded whether or not they are used as
    # inputs. That makes feature sets like "pressure only" possible: the model
    # sees no temperatures at all, but there is still something to predict.
    load_elements = tuple(dict.fromkeys(elements + config.TARGETS))

    wide_raw = load_wide(path, load_elements, start, station_keys)
    wide, frac_missing = impute(wide_raw)
    dates = wide.index

    # Fit the climatology on training dates only (no leakage).
    train_mask = np.asarray(dates <= config.TRAIN_END)
    if train_mask.sum() < 365:
        raise ValueError("training period too short; check --start and TRAIN_END")
    clim = Climatology.fit(wide, train_mask, station_keys)

    X_daily = build_features(wide, clim, frac_missing, elements, station_keys)
    y_daily = build_targets(wide, clim)
    clim_daily = clim.frame(dates)

    starts = make_windows(len(dates), lookback, horizon)
    tgt_idx = starts + lookback - 1 + horizon
    target_dates = dates[tgt_idx]

    # Assign each window to a split by its TARGET date, so a window can never
    # straddle a boundary and peek into the next split.
    td = np.asarray(target_dates)
    which = np.where(td <= np.datetime64(config.TRAIN_END), "train",
             np.where(td <= np.datetime64(config.VAL_END), "val", "test"))

    # Standardize features with training statistics only.
    mean = X_daily[train_mask].mean(axis=0)
    std = X_daily[train_mask].std(axis=0)
    std[std < 1e-6] = 1.0

    Xs, ys, tds, cts, pers = {}, {}, {}, {}, {}
    for name in ("train", "val", "test"):
        sel = starts[which == name]
        if len(sel) == 0:
            continue
        idx = sel[:, None] + np.arange(lookback)[None, :]
        Xs[name] = ((X_daily[idx] - mean) / std).astype(np.float32)
        t = sel + lookback - 1 + horizon
        ys[name] = y_daily[t]
        tds[name] = dates[t]
        cts[name] = np.column_stack([
            np.asarray(clim_daily[f"{config.TARGET_KEY}_{el}"], float)[t]
            for el in config.TARGETS])
        # Persistence baseline: assume the last input day's anomaly continues.
        pers[name] = y_daily[sel + lookback - 1]

    # Typical training-period value of every raw column. `predict.py` uses
    # these as a last-resort filler when a live source cannot supply a cell.
    col_median = {c: float(v) for c, v in
                  wide.loc[train_mask].median(numeric_only=True).items()}

    info = {"column_medians": col_median,
            "start": str(dates.min().date()), "end": str(dates.max().date()),
            "frac_imputed": float(frac_missing.mean()),
            "n_features": int(X_daily.shape[1]),
            "n_stations": len(station_keys),
            "station_keys": list(station_keys)}

    if verbose:
        print(f"data             : {info['start']} .. {info['end']}  "
              f"({info['frac_imputed'] * 100:.2f}% of cells imputed)")
        print(f"stations         : {len(station_keys)}")
        print(f"elements         : {', '.join(elements)}")
        print(f"features per day : {X_daily.shape[1]}")
        print(f"lookback/horizon : {lookback}d / +{horizon}d")
        for name in ("train", "val", "test"):
            if name in Xs:
                d = tds[name]
                print(f"  {name:5s} {len(Xs[name]):6,d} windows "
                      f"({d.min().date()} .. {d.max().date()})")

    return Splits(Xs, ys, tds, cts, pers, mean, std, clim,
                  feature_names(elements, station_keys), elements,
                  tuple(station_keys), info)
