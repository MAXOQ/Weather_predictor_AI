# Forecasting Atlanta's High and Low Temperature Three Days Ahead

A neural network, written in PyTorch, that reads the last five days of weather
from 36 airport weather stations across the southeastern and central United
States and predicts Atlanta's high and low temperature three days later.

On five years of held-out days it never trained on, it predicts the daily high
to within **4.9 °F** and the low to within **4.4 °F** on average — a **14.9 %**
reduction in error against guessing the seasonal normal, and it beats every
baseline tested. Full numbers in [RESULTS.md](RESULTS.md).

Everything it needs is free and needs no API key:

| What | Where it comes from |
|---|---|
| 60 years of daily weather history | **NOAA / NCEI** Access Data Service (GHCN-Daily) |
| Yesterday's and today's weather | **National Weather Service** station observations |
| Sea-level pressure, and precipitation for the last few days | **Open-Meteo** (ECMWF ERA5 reanalysis) |

---

## Quick start

```bash
# 1. Set up Python (3.10-3.13; PyTorch has no 3.14 wheels yet)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Download the data (a few minutes; everything is cached afterwards)
python fetch_history.py          # NOAA station records, 1948-present
python fetch_pressure.py         # ERA5 sea-level pressure, 1965-present
python calibrate.py              # measure the live sources' bias (optional)

# 4. Train (about 90 seconds on a laptop CPU)
python train.py
python train.py --horizon 4 --out artifacts/model_h4.pt   # optional variant

# 5. Check everything works end to end
python smoke_test.py

# 6. Forecast
python predict.py
```

---

## Making a prediction

### The easy way: let it fetch everything

```bash
python predict.py
```

It downloads the last 5 days of weather for all 36 stations, assembles them,
and prints a forecast for three days from today. Takes about 30 seconds.

```
════════════════════════════════════════════════════════════════
  ATLANTA FORECAST FOR Friday, October 30, 2026
  (3 days after Tue Oct 27, the last day of input data)
════════════════════════════════════════════════════════════════

    HIGH    71.8 °F    ± 5.6      (normal for the date: 71.4)
    LOW     49.1 °F    ± 5.3      (normal for the date: 51.6)

    high: +0.4 °F vs normal  ->  about normal
    low:  -2.5 °F vs normal  ->  slightly colder than normal
```

The report also lists every ensemble member's prediction, the Atlanta weather
that fed the forecast, and **which source each input value came from** — so you
can always see whether a forecast rests on real measurements or on filled-in
gaps.

### Entering data by hand

Write out a spreadsheet, pre-filled with the real recent weather:

```bash
python predict.py --template my_data.csv
```

That gives you one row per station per day:

```csv
DATE,station,name,TMAX,TMIN,PRCP,PMSL,PMSLRANGE
2026-10-21,ATL,"Atlanta, GA",75.0,50.0,0.0,1021.6,3.8
2026-10-21,AHN,"Athens, GA",76.0,46.0,0.0,1021.9,4.1
...
```

Open it in Excel, Numbers, or Google Sheets, change whatever you like, then:

```bash
python predict.py --from-csv my_data.csv
```

**Any cell you leave blank gets filled in for you** — temperatures from that
date's long-term normal for that station, precipitation as zero, pressure from
its typical value. So you can delete most of the sheet, type in just the numbers
you care about, and still get a prediction. The report tells you what fraction
was filled in, and warns you if so much was missing that the forecast is really
just a seasonal average.

To forecast from a date in the past (useful for checking it against what
actually happened):

```bash
python predict.py --anchor 2026-06-01
```

### Checking the answer afterwards

`actual.py` prints what the weather actually was, and — by default — what the
model had predicted for that day three days beforehand, so you can see the
error directly.

```bash
python actual.py                 # the most recent day with complete data
python actual.py 2026-01-22      # any past date
python actual.py --last 30       # a table of the last 30 complete days
python actual.py --last 30 --no-model    # just the observations
```

```
════════════════════════════════════════════════════════════
  ATLANTA, Monday, October 26, 2026  — what actually happened
════════════════════════════════════════════════════════════

    HIGH    72.0 °F     ( -0.8 vs the normal 72.8)
    LOW     54.0 °F     ( +1.0 vs the normal 53.0)

    source: NWS hourly observations (archive not yet published)

  The model's forecast, made 3 days earlier (from data through 2026-10-23):
    HIGH   predicted  77.4 °F   actual  72.0 °F   off by  5.4 (+5.4)
    LOW    predicted  56.3 °F   actual  54.0 °F   off by  2.3 (+2.3)

    Guessing the seasonal normal would have been off by 0.8 and 1.0.
    The model did WORSE than that on this day.
════════════════════════════════════════════════════════════
```

"Complete data" means NOAA's quality-controlled archive has published the day,
or — for the last day or two, which the archive has not reached yet — that the
airport's hourly observations covered the whole day, including the afternoon and
pre-dawn hours when the high and low actually occur. The default is therefore
usually yesterday, but it will step further back if yesterday's data is not
trustworthy yet, and it always tells you which source it used.

The table form prints a running comparison against climatology:

```
date          high   low │  pred hi pred lo │  err hi err lo │  vs normal  split
────────────────────────────────────────────────────────────────────────────────
2026-10-23      73    54 │     77.2    56.5 │    +4.2   +2.5 │  -0.8/-0.1   test
2026-10-24      70    51 │     78.6    57.6 │    +8.6   +6.6 │  -3.5/-2.8   test
────────────────────────────────────────────────────────────────────────────────
MEAN |error|             │                  │    4.07   3.21   model
                         │                  │    4.88   4.10   guessing the normal
```

Two honesty features worth knowing about. Each row is labelled `train`, `val` or
`test`: on a `train` date the model has already seen the answer, so the error
there means very little, and the single-date view says so explicitly. And a
short sample is a bad way to judge a forecaster — over any run of days far from
normal, a model that hedges toward the seasonal average will look worse than it
is, so the tool says that too rather than letting a lucky or unlucky fortnight
stand as the verdict.

---

## Where the data comes from, and why three sources

The model is trained on NOAA's **GHCN-Daily** archive: the official,
quality-controlled record of each airport's daily high, low and precipitation.
That is the right thing to train on, but it has one problem for forecasting —
**it lags about three days.** A prediction built from data that stops three days
ago is really a six-day forecast.

So the recent gap is filled from faster sources, most-trusted first:

1. **NCEI GHCN-Daily** — authoritative, ~3 days behind.
2. **NWS station observations** (`api.weather.gov`) — the raw hourly METAR
   reports from the *same airports*. These are re-aggregated into daily highs
   and lows and agree with GHCN-Daily to within about half a degree (measured —
   see below). They reach back only about 3–5 days, and they do not report
   precipitation.
3. **Open-Meteo / ERA5** — a gridded reanalysis, current through today.
   Supplies sea-level pressure (which no station source provides), precipitation
   for the last few days, and acts as the last-resort filler.

`python live_data.py --selftest` scores sources 2 and 3 against the archive they
are standing in for. A representative run:

```
=== NWS observations vs GHCN-Daily ===
element      n     bias     MAE  max|err|
TMAX        20    +0.05    0.55      1.00
TMIN        20    +0.10    0.30      1.00
AWND        20    +0.14    0.28      0.76

=== Open-Meteo vs GHCN-Daily ===
TMAX       100    -2.39    2.49      4.80
TMIN       100    +2.33    3.02      7.10
PRCP       100    +0.00    0.00      0.04
```

Two things fall out of that, and both are handled in the code:

- **NWS observations are essentially as good as the archive.** Rebuilding a
  daily high from hourly reports works — *provided* the day's observations
  actually cover the afternoon. One early test day was off by 11 °F because the
  station stopped reporting at noon, so `aggregate_nws()` now rejects any day
  that lacks broad hourly coverage including the afternoon and pre-dawn windows.
- **Open-Meteo systematically squashes the daily temperature range**, reading
  about 2.4 °F low on highs and 2.3 °F high on lows, because a grid cell
  averages over terrain and cannot resolve one airport. Its *precipitation*,
  though, is excellent. `calibrate.py` measures this offset per station over two
  years and saves it to `artifacts/source_bias.json`; `live_data.py` then
  subtracts it. This matters because today's row of input usually comes entirely
  from Open-Meteo.

### A practical warning about Open-Meteo's rate limit

Open-Meteo is free and keyless, but the free tier has an **hourly quota** billed
by how many values a request returns, and it is easy to exhaust: a 60-year daily
request is one HTTP call but tens of thousands of values. Running
`calibrate.py` and `fetch_pressure.py` back to back will hit it, and the API
then returns

```
429  {"reason":"Hourly API request limit exceeded. Please try again in the next hour."}
```

Two things in the code exist because of this:

- **`fetch_pressure.py` caches every station separately and resumes.** If it
  stops partway it says so and tells you to re-run it later; the stations it
  already has are not re-downloaded.
- **Pressure is only downloaded for 15 of the 36 stations.** Sea-level pressure
  is a large-scale, smooth field — neighbouring airports read nearly the same
  value — so a spread-out subset describes the pattern of highs and lows about
  as well as all 36 would, at well under half the API cost. (Temperature is
  *not* like this: it varies sharply over short distances, which is why every
  station contributes its own temperature.)

If a fetch stops early, just wait for the next clock hour and run it again. Note
also that `dataset.py` **refuses to run** if the pressure file is missing rather
than quietly substituting climate normals for it — a silently fabricated input
is far worse than a clear error.

### A detail that is easy to get wrong

GHCN-Daily defines a US airport's "day" as
midnight-to-midnight in **local standard time**, and never shifts for daylight
saving. Birmingham, Huntsville and Montgomery are Central time while the Georgia
stations are Eastern, so each station carries its own `lst_offset` and hourly
observations are bucketed accordingly.

---

## How the model works

### Predicting anomalies, not temperatures

Atlanta's daily high swings from about 30 °F to about 100 °F over a year, and
almost all of that variation is simply *what month it is*. Predicting raw
temperature would mean spending most of the model's capacity rediscovering the
seasons.

Instead the code fits a **climatology** — the normal high and low for each
station on each calendar date — and the network predicts only the *departure
from normal*:

```
predicted temperature  =  normal for that date  +  predicted anomaly
```

The climatology is a least-squares fit of a constant, three harmonics of the
annual cycle, and a slow linear trend. The trend term is not decoration: it
recovers a warming of about **+1.0 °F per decade** at Atlanta over the record,
and without it every recent year would look anomalously warm. It is fitted on
the training years only, so no information from the validation or test years
leaks into the features.

### Features

Per station per day:

| Feature | Why |
|---|---|
| high anomaly, low anomaly | the core signal: where the warm and cold air is |
| daily range (high − low) | wide range means clear and dry; narrow means cloudy or wet |
| precipitation, `log(1+x)` | wet ground and cloud cover damp the following days; log because most days are 0.00″ |
| mean wind, peak gust | how fast air is being moved in |
| wind direction (as sin/cos) | **which way** it is being moved — a temperature gradient only becomes a temperature *change* if the wind blows across it |
| sea-level pressure | **the weather pattern itself** — where the highs and lows sit |

Plus three whole-region features: sine and cosine of the day of year (the model
still needs the season, because the *variability* is seasonal — January
anomalies in Georgia are far larger than July ones), and the fraction of that
day's values that had to be imputed. That comes to **306 numbers per day**, and
the model reads five days at a time.

Wind direction is encoded as a point on the unit circle rather than as a number,
because 359° and 1° are neighbours, not opposites.

Each of these was kept only after it earned its place on the validation split:

| feature set | val RMSE | skill |
|---|---|---|
| temperature only | 6.902 | 9.3 % |
| + precipitation | 6.873 | 9.6 % |
| + sea-level pressure | 6.787 | 10.8 % |
| **+ wind speed, gusts and direction** | **6.645** | **12.2 %** |

Adding wind costs 60 % of the available history — gusts and direction only begin
in 1996, so the record shrinks from 18,984 training windows to 7,666 — and it
*still* won. Knowing which way the wind is blowing is worth more than twenty
extra years of data.

### Why 36 stations and not 10

This turned out to be the single most important design decision.

The intuitive choice is a handful of stations near Atlanta. But weather in the
Southeast moves west-to-east at roughly 300–600 miles a day, so **the air that
will be over Atlanta on Thursday is over Oklahoma or Missouri on Monday.** A
network reaching only 150 miles from Atlanta cannot see it yet.

So the station list has two tiers: 10 **local** stations (Athens, Macon,
Columbus, Augusta, Chattanooga, Greer, Huntsville, Birmingham, Montgomery) and
26 **upstream** stations spanning the South, the southern Plains, the Midwest
and the Atlantic coast — Nashville, Memphis, Little Rock, St. Louis, Dallas,
Oklahoma City, Wichita, Amarillo, Chicago, Minneapolis, Pittsburgh and others.
Every one is a long-running major-airport ASOS site, verified to report
continuously from 1965 to the present (well before the 1996 start date used
here) *and* to exist in the NWS observation API,
so the same station supplies both the training history and today's conditions.

Measured effect, holding everything else fixed (validation RMSE):

| Network | val RMSE | skill vs climatology |
|---|---|---|
| 10 local stations | 7.13 °F | 6.3 % |
| 36 local + upstream | 6.96 °F | **8.5 %** |

### Architecture

```
input   (5 days × 306 features, standardized)
          │
    ┌─────┴──────────────────────────────┐
    │                                    │
  GRU (hidden 64)                 FROZEN linear core
    │                             (ridge regression,
┌───┴────┐                         penalty tuned on
final  mean over                   validation)
state   days                              │
└───┬────┘                                │
LayerNorm → Linear → GELU → Dropout → Linear
    │   (starts at zero output)            │
    └──────────────────► + ◄───────────────┘
                         │
output  (high anomaly, low anomaly)  in °F
```

This shape is the result of a measurement, and the measurement is the most
interesting thing in the project.

**A tuned ridge regression beat every neural network I tried.** On the same
inputs, with its penalty chosen on the validation split:

| model | val RMSE |
|---|---|
| **ridge regression, λ = 10⁴** | **6.892 °F** |
| best plain GRU (hidden 96, 1 layer) | 6.966 °F |
| plain GRU, hidden 64, 2 layers | 7.009 °F |
| GRU with a *jointly trained* linear shortcut | 6.964 °F |

Training the two paths together did not fix it: the recurrent part overfits
within a couple of epochs and drags the linear part down with it.

So the linear part is **solved exactly in closed form and then frozen.** The
`skip` layer is loaded with the ridge solution and excluded from the optimizer,
and the GRU head is initialized to output zero. At initialization the whole
model therefore *is* the ridge regression, and since training keeps the
checkpoint with the best validation score, the recurrent part can only add
skill, never subtract it. The GRU's remaining job is the nonlinear residual:
whatever the best linear combination of the inputs gets wrong.

**How much is that worth? Almost nothing.** Sweeping the residual learning rate
across four orders of magnitude, with varying dropout and input noise, every
configuration landed on the same answer:

```
frozen linear core                      val RMSE 6.8922   <-- the floor
GRU residual, lr=2e-3                   val RMSE 6.873  (gain +0.019)
GRU residual, lr=5e-4                   val RMSE 6.875  (gain +0.018)
GRU residual, lr=2e-4                   val RMSE 6.874  (gain +0.018)
GRU residual, lr=5e-5                   val RMSE 6.874  (gain +0.018)
```

A gain of 0.018 °F — about a quarter of one percent. **For this problem, with
these inputs, the three-day predictability is essentially entirely linear.**

That is a genuine result rather than a failure, and it makes physical sense.
The signal the model is exploiting is temperature advection: cold air sitting
upstream today arrives here in a few days. Advection is close to a linear
operation on a temperature field, so a weighted sum of upstream observations
captures nearly all of it. The nonlinear parts of weather — convection,
thunderstorm initiation, cloud feedbacks — are either too small-scale for a
network of daily surface observations to see, or not predictable three days out
at all.

**But there is one striking exception, and it points at where the nonlinearity
actually lives.** Given *only* sea-level pressure as input — no temperatures at
all, just 15 pressure readings per day — the picture inverts:

| input | linear core | + GRU | the GRU's contribution |
|---|---|---|---|
| temperature + precipitation | 6.892 | 6.873 | 0.019 |
| **pressure only** | **7.168** | **6.913** | **0.255** |

The recurrent network adds **more than ten times as much** when it is working
from pressure. That makes physical sense. Pressure does not tell you the
temperature; it tells you the *wind*, and therefore which way air is moving.
Turning that into a temperature forecast means combining the flow with the
temperature contrast it is blowing across — a product of two quantities, which
is exactly the kind of interaction a linear model cannot express and a neural
network can. A field of upstream temperatures, by contrast, is already almost
the answer, and summing it is nearly optimal.

So "the problem is linear" is really "the problem *as posed by temperature
inputs* is linear." Change the inputs to something that only implies the answer
indirectly, and the network starts earning its keep.

The recurrent layer is therefore kept: it is cheap, the frozen core guarantees
it can never hurt, it gives a small consistent gain on the full feature set, and
it is doing real work on the pressure field.

Training details and the reasoning behind each:

- **SmoothL1 (Huber) loss**, not MSE. Temperature records contain a few genuine
  extremes, and squared error would let those few days dominate the gradient.
- **Chronological splits**, never random: train ≤ 2016, validate 2017–2021, test
  2022–present. A random split would let the model see the days either side of a
  held-out day and effectively leak the answer. Windows are assigned to a split
  by their *target* date, so no window straddles a boundary.
- **Input jitter** during training, which regularizes and specifically prepares
  the model for prediction time, when the last few days come from live sources
  and are slightly noisier than archived values.
- **Normalization statistics, climatology, and the ridge penalty all fitted on
  the training/validation years only** — never on test.
- **Early stopping** on validation RMSE, and a **5-model ensemble** trained from
  different random seeds whose predictions are averaged.

Every choice above was made against the validation split. The test years were
scored once, at the end.

---

## Results

Scored on **2022–2026**, five years of days the model never saw during training
or during any design decision. Full breakdown in [RESULTS.md](RESULTS.md),
regenerated by `python evaluate.py`.

| method | MAE (°F) | RMSE (°F) | skill |
|---|---|---|---|
| climatology (guess the seasonal normal) | 5.53 | 7.34 | 0.0 % |
| persistence (assume no change) | 6.62 | 9.00 | −22.6 % |
| damped persistence | 5.35 | 7.11 | +3.2 % |
| ridge regression | 4.70 | 6.26 | +14.7 % |
| **neural network (5-model ensemble)** | **4.67** | **6.25** | **+14.9 %** |

Daily high to within 4.92 °F, daily low to within 4.36 °F.

![model vs baselines](artifacts/fig1_methods.png)

Two baselines are worth dwelling on. **Persistence is worse than useless** at
this range — assuming tomorrow resembles today is actively misleading three days
out, which is a tidy demonstration that three days is long enough for the
weather to turn over completely. And **ridge regression gets within 0.2 % of the
neural network**, which is the finding discussed at length in the architecture
section above.

### The skill is strongly seasonal

![error by month](artifacts/fig2_monthly.png)

| season | model MAE | climatology MAE | skill |
|---|---|---|---|
| winter (DJF) | 6.73 | 8.11 | **+16.4 %** |
| spring (MAM) | 4.97 | 5.92 | +13.9 % |
| summer (JJA) | 2.67 | 2.81 | +7.3 % |
| autumn (SON) | 4.46 | 5.52 | +15.5 % |

Winter is twice as predictable as summer. Winter swings in Georgia come from
large cold fronts that are visibly marching across the upstream network days
ahead — exactly what this model is built to see. Summer highs are set mostly by
scattered afternoon thunderstorms: local, short-lived, and invisible to a
network of once-a-day surface observations. (Note that summer *errors* are
small in absolute terms simply because July in Atlanta is reliably hot; there is
little to get wrong.)

### It earns its keep on the days that matter

| the day turned out | model MAE | climatology MAE | skill |
|---|---|---|---|
| near normal (< 3 °F) | 2.43 | 1.77 | −44.1 % |
| mild (3–6 °F) | 4.07 | 4.43 | −1.5 % |
| notable (6–10 °F) | 5.70 | 7.55 | +14.5 % |
| extreme (> 10 °F) | 9.99 | 14.28 | **+25.0 %** |

The negative numbers are not a defect. This table groups days by how they
*turned out*, which is information nobody has in advance. On days that end up
near normal, guessing "normal" was always going to win; the model loses there
precisely because it is willing to commit to a departure. It pays about 0.7 °F
on quiet days to gain roughly 4 °F on the unusual ones — the days anyone
actually cares about. A forecaster that never deviated from normal would score
0 % everywhere and be worthless.

### Is the ± honest?

| target | stated ± | actual σ | within ±1σ | within ±2σ |
|---|---|---|---|---|
| high | 6.90 | 6.48 | 73.7 % | 96.3 % |
| low | 6.37 | 5.98 | 76.2 % | 94.3 % |

A well-calibrated interval catches the truth 68 % of the time at ±1σ and 95 % at
±2σ. These run slightly wide — the stated range is a little conservative, which
is the safer direction to err.

### The cost of one more day of lead time

| lead time | MAE (°F) | RMSE (°F) | skill |
|---|---|---|---|
| +3 days | 4.67 | 6.25 | +14.9 % |
| +4 days | 5.12 | 6.84 | +6.8 % |

One extra day costs **more than half the skill.** This is the clearest possible
illustration of why operational forecasting needs physics simulations rather
than statistics fitted to surface observations.

---

## The files

| File | What it does |
|---|---|
| `config.py` | The 36 stations, the variables, the splits, hyperparameters. Change the experiment here. |
| `fetch_history.py` | Downloads GHCN-Daily station records from NCEI → `data/atlanta_area_daily.csv` |
| `fetch_pressure.py` | Downloads ERA5 daily sea-level pressure → `data/pressure_daily.csv` |
| `dataset.py` | Pivot → impute → climatology → features → windows → scaled train/val/test splits |
| `model.py` | The PyTorch `WeatherGRU` |
| `train.py` | Trains the ensemble; prints the baseline comparison; writes `artifacts/model.pt` |
| `sweep.py` | Validation-only search over station network, variables, lookback, architecture |
| `evaluate.py` | Deep evaluation and the figures |
| `live_data.py` | Assembles the recent days from the three sources; `--selftest` scores them |
| `calibrate.py` | Measures Open-Meteo's bias against the archive |
| `predict.py` | **Makes a forecast.** Auto-fetch, CSV template, or CSV input |
| `actual.py` | **What really happened** on a date, plus the model's hindcast and error |
| `smoke_test.py` | End-to-end check: data, climatology, feature alignment, hindcasts, and all prediction paths |

### Reproducing from scratch

```bash
python fetch_history.py           # ~5 min first time, cached after
python fetch_pressure.py          # ~2 min
python calibrate.py               # ~3 min

python sweep.py --stage stations  # does the upstream network help?      -> yes
python sweep.py --stage data      # which variables, how much history?
python sweep.py --stage arch      # network size and regularization
python sweep.py --stage skip      # is a linear shortcut worth it?
python sweep.py --stage residual  # how fast should the residual learn?

python train.py                   # final model (~90 s on a laptop CPU)
python train.py --horizon 4 --out artifacts/model_h4.pt
python evaluate.py                # figures, breakdowns, RESULTS.md
python smoke_test.py              # end-to-end verification
python predict.py                 # a forecast
python actual.py                  # ...and, later, the right answer
```

Each sweep writes its full table to `artifacts/sweep_*.json`, so every claim in
this README can be re-checked.

Every sweep stage scores on the **validation** split only. The test years are
touched once, by `train.py` and `evaluate.py`, after all choices are made.

---

## Honest limitations

- **A real forecast is much better than this.** The National Weather Service is
  accurate to roughly 3 °F at three days out, because it runs a physics
  simulation of the whole atmosphere initialized with satellite, balloon,
  aircraft and radar data. This model sees only surface observations at 36
  points. It is a demonstration that there is real, measurable predictive
  information in that surface data — not a replacement for weather.gov.
- **Three days is near the limit of what surface data can do.** Measured here:
  one extra day of lead time more than halves the skill (14.9 % → 6.8 %). Most
  of the remaining predictability lives in the upper-air flow, which surface
  stations only hint at.
- **Most of the signal is linear.** A ridge regression on the same inputs scores
  within 0.2 % of the neural network. The network is doing real work only on the
  pressure field (see the architecture section); on temperature inputs the
  linear model is essentially optimal.
- **The default forecast is two days from today, not three.** The model is
  anchored on the last fully measured day (yesterday) rather than on today,
  because today's high and low have not happened yet. Train with `--horizon 4`
  for a genuine three-days-from-today forecast on fully observed input, at the
  cost of some accuracy.
- **Open-Meteo is a model, not a measurement.** Its pressure field is reliable
  (ERA5 is well constrained by observations), but its 2-metre temperature is a
  grid-cell average, which is why it is bias-corrected and used last.
- **It cannot predict the unprecedented.** Nothing outside the 1996–2016
  training range has been learned, and the record is short: choosing to include
  wind limited training to 7,666 days.
- **The stated ± is wide**, around ±6.5 °F for one standard deviation. That is
  the honest spread of this model's errors, not a presentational choice.

### Ideas that would likely help

- **500 hPa geopotential height** instead of (or alongside) surface pressure.
  The upper-air flow is what actually steers systems, and it is the single
  biggest piece of information this model is missing. Open-Meteo serves it
  hourly from ERA5. The pressure result above is the strongest evidence that
  this would pay off: pressure was both the biggest single accuracy gain *and*
  the only input the neural network could exploit nonlinearly. Upper-air fields
  are the same kind of information, but better.
- Predicting a **probability distribution** rather than a single number, by
  having the network output a mean and a variance and training with Gaussian
  likelihood, so the ± varies with how predictable the situation is.
- Multiple lead times from one model (day 1 through day 7), which lets the
  shared layers learn from more signal.

---

## Data citations

- Menne, M.J., I. Durre, R.S. Vose, B.E. Gleason, and T.G. Houston, 2012: *An
  overview of the Global Historical Climatology Network-Daily Database.* Journal
  of Atmospheric and Oceanic Technology, 29, 897-910.
  NOAA National Centers for Environmental Information. Accessed 2026 via the
  NCEI Access Data Service.
- NOAA National Weather Service API, `https://api.weather.gov`.
- Hersbach, H. et al., 2020: *The ERA5 global reanalysis.* Q. J. R. Meteorol.
  Soc., 146, 1999-2049. Accessed via Open-Meteo, `https://open-meteo.com`
  (CC-BY 4.0).
