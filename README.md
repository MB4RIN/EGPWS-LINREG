# Linear regression for TAWS/EGPWS

This code tests a hypothesis based on a very basic premise: whether a linear regression model
trained on real flight data can predict an airplane's height above terrain 60 seconds into the future
more accurately than the traditional rule-based TAWS look-ahead method, where an airplane continues
at the same vertical speed and track.

## Data

| Source | What it gives | Licence / access |
|---|---|---|
| 24 low-level flight-inspection (calibration) flights recorded by the OpenSky Network ADS-B receivers, as bundled in the sample data of the open-source [`traffic`](https://github.com/xoolive/traffic) library (`data/raw/*.json.gz`) | time, latitude, longitude, barometric altitude (ft), ground speed (kt), track (°), vertical rate (ft/min), every 5 s | MIT (traffic), OpenSky Network data |
| Copernicus DEM GLO-90 (ESA), downloaded from [AWS Open Data](https://registry.opendata.aws/copernicus-dem/) | terrain elevation, 90 m grid | free, no login |

The calibration planes perform repeated passes at low altitudes and approaches at 24
airports (Funchal, Nice, Kingston, Guatemala, Kiruna, Vienna, etc.) that are often in
mountainous or coastal locations, making them a good proxy for approach data.

After processing (`src/prepare_data.py`), the data set `data/approach_dataset.csv`
contains 37,903 points below 3,000 ft above terrain.

## Model

**Target:** height above ground level (AGL) 60 s ahead, in feet.

**Attributes:** current height above ground level (AGL), vertical speed, ground speed,
current terrain below the plane, future terrain in a straight line ahead of the aircraft at 60 s.

**Benchmarks:** persistence (AGL remains the same) and the rule-based look-ahead formula

```
AGL60 = altitude + vertical speed × 1 min − terrain ahead
```

The model is validated airport-wise: 6 airports (Funchal, Nice, Kingston, Vienna, London Gatwick,
Kiruna) are excluded from the training set.

## Results (unseen airports, 9,167 points)

| Method | MAE, ft | RMSE, ft | R² | Low-clearance points caught (<500 ft) | False alerts |
|---|---|---|---|---|---|
| Persistence | 322 | 495 | 0.51 | 101 / 594 | 440 |
| Rule-based look-ahead | 273 | 466 | 0.57 | 539 / 594 | 543 |
| Linear regression | **237** | **349** | **0.76** | 253 / 594 | 365 |
| Linear regression, alert limit 850 ft | 237 | 349 | 0.76 | 517 / 594 | 558 |

Airport-wise 6-fold CV: mean MAE 245 ft (linear regression) vs 277 ft (rule-based).

Fitted equation (ft, ft/min, kt):

```
AGL60 = 150.6 + 0.850·AGL + 0.536·VS + 0.656·GS + 0.428·Terrain(now) − 0.403·Terrain(ahead)
```

**Takeaway.** The regression is about 13% more accurate in predicting future clearance
on average and more stable across airports, but it is biased towards the mean and hence,
with the same 500 ft threshold, misses a lot of low-clearance situations.
Even after adding a safety margin, it cannot outperform the rule-based logic in
alerting. This supports the stance of our project that the ML model should be used only
as an advisory component (continuous estimation of clearance), while the certified
rule-based TAWS keeps the final warning.

![Predicted vs actual](taws/results/pred_vs_actual.png)
![Error per airport](taws/results/mae_per_airport.png)
![Coefficients](taws/results/coefficients.png)

## Run

```bash
cd taws
pip install -r requirements.txt
python src/prepare_data.py      # downloads ~200 MB of DEM tiles, builds the CSV
python src/linear_regression.py # trains, evaluates, writes results/
```

`data/approach_dataset.csv` is committed, so `linear_regression.py` runs without the download.

## Limitations

1. ADS-B altitude is barometric (standard pressure), not GPS or radio altitude, so height
   above terrain has errors of a few hundred feet on days far from standard pressure.
2. Copernicus DEM is a surface model (it includes buildings and trees) at 90 m resolution.
3. Calibration flights are not airline approaches, and there are no real TAWS alert logs:
   "low clearance" here means actual AGL in 60 s below 500 ft, which also happens on every
   normal landing.
4. A linear model cannot capture turns, so the look-ahead still assumes a straight track.
