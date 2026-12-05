"""
Central configuration for the Atlanta 3-day temperature forecaster.

Everything that defines the experiment -- which weather stations we read, which
variables we use, how far back the model looks, and how the data is split into
train/validation/test -- lives here so that it can be changed in one place and
so that `train.py` and `predict.py` can never disagree about the feature layout.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
ARTIFACT_DIR = ROOT / "artifacts"
HISTORY_CSV = DATA_DIR / "atlanta_area_daily.csv"
PRESSURE_CSV = DATA_DIR / "pressure_daily.csv"
MODEL_PATH = ARTIFACT_DIR / "model.pt"

for _d in (DATA_DIR, CACHE_DIR, ARTIFACT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Identify ourselves to api.weather.gov, which requires a User-Agent.
USER_AGENT = "(atlanta-temp-forecast-sciencefair, maxoliverquinn@gmail.com)"


# --------------------------------------------------------------------------- #
# Stations
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Station:
    """One weather station, with the id it has in each data source.

    ghcn_id    -- NCEI GHCN-Daily station id (historical training data)
    nws_id     -- NWS/ICAO identifier (live observations from api.weather.gov)
    lst_offset -- hours from UTC of the station's LOCAL STANDARD time.

    `tier` is "local" for the ten stations in the immediate Atlanta region and
    "upstream" for the wider network across the South, Plains and Midwest.

    `lst_offset` matters more than it looks. GHCN-Daily defines a US airport
    station's "day" as midnight-to-midnight in local *standard* time, and it
    does not shift for daylight saving. So to rebuild a GHCN-style daily high
    and low from hourly observations we must bucket them in that same frame.
    Birmingham, Huntsville and Montgomery are Central time (UTC-6); the Georgia
    stations, Chattanooga and Greer are Eastern (UTC-5).
    """
    key: str
    name: str
    ghcn_id: str
    nws_id: str
    lat: float
    lon: float
    lst_offset: int = -5
    tier: str = "local"

    @property
    def tzname(self) -> str:
        """IANA timezone, used when asking Open-Meteo for daily aggregates."""
        return "America/Chicago" if self.lst_offset == -6 else "America/New_York"


# Atlanta is the forecast target. The other stations describe the airmass that
# is on its way there.
#
# WHY THE NETWORK IS THIS BIG. The obvious choice is a handful of stations near
# Atlanta, and that is the "local" tier below. But a 3-day forecast needs to see
# weather that is still 3 days away, and in the Southeast weather arrives from
# the west and northwest at roughly 300-600 miles a day. The air that will be
# over Atlanta on Thursday is over Oklahoma or Missouri on Monday. A network
# that reaches only 150 miles from Atlanta simply cannot see it yet, which is
# why the "upstream" tier spans the South, the Plains and the Midwest: a cold
# airmass sitting over Kansas today is the strongest available clue about
# Atlanta's temperature three days from now.
#
# Every station here is a long-running major-airport ASOS site, verified to
# report continuously from 1965 to the present in GHCN-Daily and to exist in
# the NWS observation API (so the same station can supply both the training
# history and today's conditions).

LOCAL_STATIONS: tuple[Station, ...] = (
    Station("ATL", "Atlanta, GA",     "USW00013874", "KATL", 33.6297, -84.4422, -5, "local"),
    Station("AHN", "Athens, GA",      "USW00013873", "KAHN", 33.9477, -83.3274, -5, "local"),
    Station("MCN", "Macon, GA",       "USW00003813", "KMCN", 32.6889, -83.6530, -5, "local"),
    Station("CSG", "Columbus, GA",    "USW00093842", "KCSG", 32.5163, -84.9422, -5, "local"),
    Station("AGS", "Augusta, GA",     "USW00003820", "KAGS", 33.3652, -81.9635, -5, "local"),
    Station("CHA", "Chattanooga, TN", "USW00013882", "KCHA", 35.0336, -85.2004, -5, "local"),
    Station("GSP", "Greer, SC",       "USW00003870", "KGSP", 34.9061, -82.2125, -5, "local"),
    Station("HSV", "Huntsville, AL",  "USW00003856", "KHSV", 34.6441, -86.7862, -6, "local"),
    Station("BHM", "Birmingham, AL",  "USW00013876", "KBHM", 33.5655, -86.7449, -6, "local"),
    Station("MGM", "Montgomery, AL",  "USW00013895", "KMGM", 32.2997, -86.4075, -6, "local"),
)

UPSTREAM_STATIONS: tuple[Station, ...] = (
    # Immediately upwind / nearby regional
    Station("BNA", "Nashville, TN",    "USW00013897", "KBNA", 36.1189, -86.6892, -6, "upstream"),
    Station("MEM", "Memphis, TN",      "USW00013893", "KMEM", 35.0565, -89.9865, -6, "upstream"),
    Station("SDF", "Louisville, KY",   "USW00093821", "KSDF", 38.1836, -85.7394, -5, "upstream"),
    Station("JAN", "Jackson, MS",      "USW00003940", "KJAN", 32.3206, -90.0778, -6, "upstream"),
    Station("MSY", "New Orleans, LA",  "USW00012916", "KMSY", 29.9934, -90.2581, -6, "upstream"),
    # Mid-South / Mississippi valley
    Station("LIT", "Little Rock, AR",  "USW00013963", "KLIT", 34.7294, -92.2243, -6, "upstream"),
    Station("SHV", "Shreveport, LA",   "USW00013957", "KSHV", 32.4467, -93.8242, -6, "upstream"),
    Station("STL", "St. Louis, MO",    "USW00013994", "KSTL", 38.7525, -90.3736, -6, "upstream"),
    Station("SGF", "Springfield, MO",  "USW00013995", "KSGF", 37.2392, -93.3906, -6, "upstream"),
    # Southern Plains -- where cold fronts and Gulf moisture originate
    Station("DFW", "Dallas-Ft Worth, TX", "USW00003927", "KDFW", 32.8978, -97.0189, -6, "upstream"),
    Station("OKC", "Oklahoma City, OK", "USW00013967", "KOKC", 35.3889, -97.6006, -6, "upstream"),
    Station("TUL", "Tulsa, OK",        "USW00013968", "KTUL", 36.1989, -95.8872, -6, "upstream"),
    Station("ICT", "Wichita, KS",      "USW00003928", "KICT", 37.6499, -97.4331, -6, "upstream"),
    Station("AMA", "Amarillo, TX",     "USW00023047", "KAMA", 35.2194, -101.7058, -6, "upstream"),
    Station("LBB", "Lubbock, TX",      "USW00023042", "KLBB", 33.6636, -101.8228, -6, "upstream"),
    Station("ABI", "Abilene, TX",      "USW00013962", "KABI", 32.4106, -99.6822, -6, "upstream"),
    # Midwest -- source region for continental cold air
    Station("ORD", "Chicago, IL",      "USW00094846", "KORD", 41.9603, -87.9316, -6, "upstream"),
    Station("IND", "Indianapolis, IN", "USW00093819", "KIND", 39.7253, -86.2817, -5, "upstream"),
    Station("DSM", "Des Moines, IA",   "USW00014933", "KDSM", 41.5341, -93.6531, -6, "upstream"),
    Station("MSP", "Minneapolis, MN",  "USW00014922", "KMSP", 44.8831, -93.2289, -6, "upstream"),
    Station("CMH", "Columbus, OH",     "USW00014821", "KCMH", 39.9950, -82.8767, -5, "upstream"),
    Station("PIT", "Pittsburgh, PA",   "USW00094823", "KPIT", 40.5045, -80.2461, -5, "upstream"),
    # Downstream / coastal, for context on the pattern already in place
    Station("CLT", "Charlotte, NC",    "USW00013881", "KCLT", 35.2236, -80.9552, -5, "upstream"),
    Station("RDU", "Raleigh, NC",      "USW00013722", "KRDU", 35.8923, -78.7819, -5, "upstream"),
    Station("JAX", "Jacksonville, FL", "USW00013889", "KJAX", 30.4950, -81.6938, -5, "upstream"),
    Station("TPA", "Tampa, FL",        "USW00012842", "KTPA", 27.9622, -82.5401, -5, "upstream"),
)

STATIONS: tuple[Station, ...] = LOCAL_STATIONS + UPSTREAM_STATIONS

TARGET_KEY = "ATL"
STATION_BY_KEY = {s.key: s for s in STATIONS}
LOCAL_KEYS = tuple(s.key for s in LOCAL_STATIONS)
ALL_KEYS = tuple(s.key for s in STATIONS)


def stations_for(keys=None) -> tuple[Station, ...]:
    """The Station objects for `keys`, in the canonical STATIONS order.

    Feature columns are built in this order, so it must stay stable between
    training and prediction. The saved model records the keys it was trained on.
    """
    if keys is None:
        return STATIONS
    want = set(keys)
    return tuple(s for s in STATIONS if s.key in want)


# --------------------------------------------------------------------------- #
# Weather variables
# --------------------------------------------------------------------------- #
# These are GHCN-Daily element names, in US "standard" units:
#   TMAX, TMIN  degrees F      AWND, WSF2  miles per hour
#   PRCP        inches         WDF2        degrees (0-360, direction wind came from)
#
# Only variables that we can obtain BOTH historically (NCEI) and for the last
# few days (NWS observations / Open-Meteo) are allowed here, otherwise the model
# would be trained on inputs we cannot supply at prediction time.
ELEMENTS: tuple[str, ...] = ("TMAX", "TMIN", "PRCP", "AWND", "WSF2", "WDF2")

# Pressure comes from a different place (see fetch_pressure.py): GHCN-Daily does
# not carry it, so it is read from the ERA5 reanalysis via Open-Meteo. It lives
# in its own CSV and is requested by name alongside the GHCN elements.
#   PMSL  daily mean sea-level pressure, hPa
#
# Only the daily mean is downloaded. Open-Meteo's free tier bills by the number
# of values returned, and asking for the daily min and max as well tripled the
# cost of a 60-year request for little gain: the GRU reads a sequence of days,
# so it can derive how fast pressure is changing from the means alone.
PRESSURE_ELEMENTS: tuple[str, ...] = ("PMSL",)

# Pressure is only downloaded for this spread-out subset of the network, not all
# 36 stations. Sea-level pressure is a large-scale, smooth field -- neighbouring
# airports read nearly the same value -- so a dozen well-separated points
# describe the pattern of highs and lows about as well as 36 would, at a third
# of the API cost. (Temperature is not like this: it varies sharply over short
# distances, which is why every station contributes its own temperature.)
PRESSURE_STATION_KEYS: tuple[str, ...] = (
    "ATL",                           # the target
    "BHM", "BNA", "JAX", "MSY",      # the Southeast quadrant
    "MEM", "STL", "SGF",             # mid-Mississippi valley
    "DFW", "OKC", "ICT", "AMA",      # southern Plains
    "ORD", "MSP", "PIT",             # Midwest and Northeast
)

# The default feature set: temperature, precipitation, the pressure pattern and
# wind. Each addition was tested on the validation split before being kept.
DEFAULT_ELEMENTS: tuple[str, ...] = ("TMAX", "TMIN", "PRCP", "PMSL",
                                    "AWND", "WSF2", "WDF2")

# Earliest year the model uses. Element availability differs by variable:
#   TMAX / TMIN / PRCP   back to the 1940s-60s at every station
#   AWND                 from ~1984
#   WSF2 / WDF2          from ~1996
# (Huntsville's record starts in 1958 and Greer's in 1962, so 1965 is the first
# clean year if wind is dropped.)
#
# 1996 is chosen because including wind won the comparison outright, even though
# it costs 60% of the available history -- 7,666 training windows instead of
# 18,984. Validation RMSE, each feature set with its own tuned penalty:
#   temperature + precipitation + pressure (1965)   6.708 F
#   ... + mean wind speed            (1984)         6.666 F
#   ... + gusts and wind direction   (1996)         6.645 F   <-- chosen
# Wind direction is what makes a temperature gradient into advection, so it
# carries information no amount of extra history substitutes for.
# See artifacts/sweep_data.json.
START_YEAR = 1996


# --------------------------------------------------------------------------- #
# Problem definition
# --------------------------------------------------------------------------- #
# Days of history fed to the model. Shorter won consistently -- every feature
# set tested improved monotonically from 7 days to 5 to 3, which makes sense for
# a 3-day forecast: the useful signal is in the most recent days, and extra days
# mostly add parameters. 3 and 5 were statistically tied for the chosen feature
# set (6.645 vs 6.650 F, a single-seed difference of 0.08%); 5 is used because
# the live feed assembles each day from a different mix of sources, and with 5
# days a single imperfect day is a smaller share of the input.
LOOKBACK = 5
HORIZON = 3        # predict this many days after the last input day

# How far back the last day of input data sits, by default, when forecasting.
#
# 1 means "anchor on yesterday". Today is deliberately NOT used: today is not
# over, so today's high and low do not exist yet, and the only source that can
# offer a value for them is a gridded model estimate rather than a finished
# station observation. Anchoring on yesterday means every input the model sees
# is a real, completed measurement.
#
# The cost is that the target date is HORIZON days after yesterday. To get a
# forecast for three days after *today* on fully observed input, train with
# --horizon 4 (see README).
DEFAULT_ANCHOR_LAG = 1
TARGETS = ("TMAX", "TMIN")

# Chronological splits. Time series must never be split randomly: a random
# split would let the model see the days either side of a validation day and
# effectively leak the answer.
TRAIN_END = "2016-12-31"
VAL_END = "2021-12-31"
# everything after VAL_END is the held-out test set


# --------------------------------------------------------------------------- #
# Model / training hyperparameters
# --------------------------------------------------------------------------- #
@dataclass
class HParams:
    hidden: int = 64          # GRU hidden size
    layers: int = 1           # stacked GRU layers
    dropout: float = 0.3
    head_hidden: int = 64     # width of the MLP that reads the GRU summary
    lr: float = 2e-3          # the residual sweep found this insensitive
    weight_decay: float = 1e-2
    skip: bool = True          # the linear shortcut path (see model.py)
    skip_weight_decay: float = 3.0   # much stronger; the linear path overfits
    batch_size: int = 128
    epochs: int = 150
    patience: int = 30        # early-stopping patience (epochs without val gain)
    noise_std: float = 0.05   # input jitter, in normalized units, for robustness
    seed: int = 1337
    huber_beta: float = 1.0   # SmoothL1 transition point, in degrees F
    ensemble: int = 5         # models trained with different seeds, then averaged
    extras: dict = field(default_factory=dict)


HP = HParams()
