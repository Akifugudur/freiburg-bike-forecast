# Freiburg Bike Forecast

Hourly forecasts of bicycle traffic at the 16 automatic counting stations in Freiburg im Breisgau, for the next 48 hours.

The project downloads the city's open counting data and weather, trains a gradient-boosted model on more than ten years of hourly counts, and serves the forecasts through an API and a map. Every forecast is stored, so once the real counts are published the model is also scored on what it actually predicted.

**Live map:** [akifugudur.github.io/freiburg-bike-forecast](https://akifugudur.github.io/freiburg-bike-forecast/), updated every morning.

![Map and forecast for Wiwilibrücke](docs/screenshot.png)

## Results

The model was tested on the most recent four months of data (6 July – 2 November 2026, 47,022 station-hours) that it never saw during training. It is compared with two simple forecasts that are hard to beat for traffic data.

| Method | Hourly WAPE | Daily WAPE |
|---|---:|---:|
| Same hour last week | 18.6 % | 13.2 % |
| Mean of the same hour over the last 4 weeks | 21.5 % | 17.4 % |
| **LightGBM** | **11.8 %** | **6.6 %** |

WAPE is the total absolute error divided by the total number of bikes. It does not blow up at night when counts are close to zero, which plain percentage error does.

- The model is better than "same hour last week" at every station. For example, at Wiwilibrücke, the busiest station with about 450 bikes an hour on average, the hourly error is 8.7 % against 15.4 %.
- Rainy hours are harder: 22.4 % hourly error, against 11.4 % for dry hours.
- The quieter stations on the edge of the city are the least accurate (20–32 %). Their counts are small, so random variation weighs more, and most of them have only been counting since December 2025.

These numbers use measured weather, so they are an upper bound. In real use the model gets a weather *forecast*. The forecast log measures that case, and the map page shows its error next to the test results.

### What each feature group adds

To measure what each group of features contributes, the model is retrained without that group and tested on the same four months:

| Model | Hourly WAPE | During school holidays |
|---|---:|---:|
| All features | **11.8 %** | **12.7 %** |
| without school holidays | 12.3 % | 13.4 % |
| without public holidays and Christmas | 12.1 % | 13.0 % |
| without weather | 15.7 % | 15.9 % |

- **Weather matters most.** Without it, the error rises by a third.
- **School holidays** were the last feature added. They lower the error from 12.3 % to 11.8 % overall, and during the holidays themselves from 13.4 % to 12.7 %. The test period includes the summer holidays and the autumn break, so the effect is measured on real holidays.

`bikecast train` runs this comparison every time and saves it in `models/metrics.json`.

### Forecast range

A single number hides how sure the model is, so every forecast comes with an 80 % range. Two extra LightGBM models predict the 10 % and 90 % quantiles. The map shows the range as a band around the forecast.

The raw quantile models were too confident on the test period: only 74.9 % of real counts fell inside the range, and 19.5 % fell below it. The range is therefore calibrated with split-conformal prediction. On the 30 validation days, the code measures how far real counts fell outside each bound, relative to the forecast, and widens each side until exactly 10 % of hours fall outside it. The models are not trained on these validation days.

| | Inside the range | Below | Above | Average width |
|---|---:|---:|---:|---:|
| Quantile models | 74.9 % | 19.5 % | 5.7 % | 41 % of traffic |
| **Calibrated** | **84.1 %** | **11.5 %** | **4.4 %** | **51 % of traffic** |
| Target | 80 % | 10 % | 10 % | |

After calibration the range errs on the safe side. It is least reliable in rain, where it contains 72.6 % of counts. The forecast log also checks the range on live forecasts.

## What drives cycling in Freiburg

Thirteen years of hourly counts also tell a story. The charts are made by [`analysis/insights.py`](analysis/insights.py) from the same data.

**Long-term growth.** Wiwilibrücke, the oldest station, went from 6,700 bikes a day in 2013 to 9,900 in 2025, an increase of 48 %. The pandemic set it back by 13 % in 2020, and it has been back at the 2019 level since 2022. This is one bridge, not the whole city, but it is the only station with a long enough history.

![Average bikes per day at Wiwilibrücke, 2013–2026](docs/figures/trend.png)

**The 2020 lockdown.** On weekdays in April 2020, 38 % fewer cyclists crossed the bridge than in April 2019. The morning rush lost 48 % and the evening rush only 30 %, which suggests that most of the loss was in commuting. By April 2025, traffic was 12 % above the pre-pandemic level.

![Average weekday in April 2019, 2020 and 2025](docs/figures/lockdown.png)

**Rain.** Each daytime hour is compared with dry hours of the same station, month, weekday and hour, so season and rush hour do not distort the result:

- drizzle: 9 % fewer cyclists
- light rain: 20 % fewer
- heavy rain: 28 % fewer

Even in heavy rain, about three quarters of the usual cyclists still ride. Rainy hours are also where the model is least accurate (22.4 % error, against 11.4 % for dry hours).

![Change in cyclists by rain intensity](docs/figures/rain.png)

**Weekdays and weekends.** Weekdays have two sharp commuter peaks, at 8:00 and 17:00. Weekends have a single broad peak in the early afternoon and 44 % fewer cyclists overall. So a Sunday changes traffic more than heavy rain does.

![Average hour on weekdays and weekends, 2025](docs/figures/week.png)

## How it works

```
MobiData BW (Eco-Counter)  ─┐
hourly counts, 2013 →       │    bikecast update     bikecast train        bikecast forecast
                            ├──▶ counts.parquet ───▶ LightGBM model ────▶ forecasts/*.parquet
Open-Meteo                  │    weather.parquet     metrics.json                │
archive + forecast         ─┘                                                    ▼
                                                                  FastAPI  ──▶ map (Leaflet, Chart.js)
```

**Data.** The city's Eco-Counter stations are published by MobiData BW, the mobility data portal of Baden-Württemberg, as one file per month plus a rolling seven-day file that is updated daily. `bikecast update` caches the monthly files and keeps the Freiburg rows of each daily file as a snapshot. This matters because the file for the running month is only refreshed now and then, so without the snapshots a few weeks would be missing. Some cleaning is done on the way in:

- Timestamps are converted to UTC. A few rows in the source have no time-zone offset; those are read as German local time.
- A station that was replaced by new hardware keeps one continuous series.
- Days on which a station counted zero bikes, or reported fewer than 20 hours, are dropped as outages rather than learned as quiet days.

**Features.** Everything the model uses must be known when the forecast is made:

- calendar: local hour, weekday, day of year, public holidays and school holidays in Baden-Württemberg, and the Christmas break
- weather for the target hour: temperature, rain, rain over the last three hours, wind
- past counts of the same station: 4 days, 1 week and 2 weeks earlier, and the mean of the same hour over the last 4 weeks

Published counts lag up to two days behind real time, and the forecast reaches two days ahead. So the shortest lag is four days, and a test checks that the last four days of counts cannot change any feature.

**Model.** A single LightGBM model covers all stations, with the station as a categorical feature, so new stations borrow patterns from the old ones. It uses a Poisson objective because the targets are counts. The split is by time: train, then 30 days for early stopping, then the four test months. After evaluation the model is retrained on all data for serving.

The most important features are the 4-week mean and last week's count; the model mainly learns how to correct them for weather, holidays and season.

## Running it

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

bikecast update     # download counts (about 170 files) and weather
bikecast train      # train, evaluate, write models/ (about 2 minutes)
bikecast forecast   # forecast the next 48 hours and score earlier forecasts
bikecast serve      # http://127.0.0.1:8000
bikecast export     # or: write the map and its data as a static site to site/
```

The map is in German by default, with an English switch.

### Daily updates

The [`Daily forecast`](.github/workflows/daily.yml) workflow runs every morning at 05:30 UTC, after MobiData BW has refreshed its data. Training takes about two minutes, including the comparison runs, so the models are retrained every day instead of being stored. Each run does the following:

1. Downloads the new counts and weather.
2. Retrains the model and forecasts the next 48 hours.
3. Publishes the map as a static site on GitHub Pages.
4. Pushes the daily count snapshots and the forecast log to the `data` branch. This is about 20 kB a day. The branch is overwritten on every run, so the repository does not grow with every update.

Setup for a fork: under *Settings → Pages*, set the source to *GitHub Actions*, then start the workflow once by hand under *Actions*. GitHub pauses scheduled workflows in repositories without activity for 60 days.

### API

| Method | Path | |
|---|---|---|
| GET | `/api/sites` | Stations with location and forecast total for the next 24 h |
| GET | `/api/sites/{id}?days=7` | Measured counts for the last days and the hourly forecast |
| GET | `/api/metrics` | Test results and the accuracy of logged forecasts |
| GET | `/docs` | Interactive API documentation |

## Tests

```bash
pytest
ruff check src tests
```

The tests run on synthetic data and need no network. They cover:

- parsing and time zones
- outage removal
- that the lag features never look less than four days back
- the time split
- the forecast horizon
- scoring of logged forecasts
- the API

GitHub Actions runs them on every push.

## Project structure

```
src/bikecast/
├── ingest.py      download and clean the counts
├── weather.py     Open-Meteo history and forecast
├── features.py    calendar, weather and lag features
├── train.py       baselines, LightGBM, evaluation
├── predict.py     forecasts, forecast log and live scoring
├── api.py         FastAPI app
├── export.py      static site for GitHub Pages
├── cli.py         `bikecast` command
└── static/        map page
analysis/
└── insights.py    charts and numbers for "What drives cycling in Freiburg"
tests/
```

## Limitations and next steps

- **University terms** are not a feature yet. The university does not publish its lecture periods in a machine-readable form.
- **One weather point** is used for the whole city. That is fine for the city centre, less so for the stations in the surrounding villages.
- **Calibration period.** The range is calibrated on the 30 days before the test period, in early summer. A longer or rolling calibration window would follow the seasons better.

## Data and licences

- Bicycle counts: City of Freiburg im Breisgau, Eco-Counter stations, via [MobiData BW](https://mobidata-bw.de/), [Datenlizenz Deutschland – Namensnennung 2.0](https://www.govdata.de/dl-de/by-2-0).
- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
- School holidays: [OpenHolidays API](https://www.openholidaysapi.org/).
- Map tiles: © OpenStreetMap contributors.

## Author

Mehmet Akif Üğüdür
