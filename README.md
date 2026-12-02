# Freiburg Bike Forecast

**English** · [Deutsch](README.de.md)

Hourly forecasts of bicycle traffic at the automatic counting stations in Freiburg im Breisgau, for the next 48 hours.

The project downloads the city's open counting data and weather, trains a gradient-boosted model on more than ten years of hourly counts, and serves the forecasts through an API and a map. Every forecast is stored, so once the real counts are published the model is also scored on what it actually predicted.

**Live map:** [akifugudur.github.io/freiburg-bike-forecast](https://akifugudur.github.io/freiburg-bike-forecast/), updated every morning.

![Map and forecast for Wiwilibrücke](docs/screenshot.png)

## Results

The model was tested on the most recent four months of data that it never saw during training. The numbers below are from the run of 2 December 2026: 31 July – 27 November 2026, 38,953 station-hours. (MobiData BW has not yet published 3–16 November, so those days are missing.) The test period moves forward with every daily run, so the [live map](https://akifugudur.github.io/freiburg-bike-forecast/) always shows the latest numbers.

The model is compared with two simple forecasts that are hard to beat for traffic data.

| Method | Hourly WAPE | Daily WAPE |
|---|---:|---:|
| Same hour last week | 20.1 % | 14.6 % |
| Mean of the same hour over the last 4 weeks | 24.7 % | 20.6 % |
| **LightGBM** | **12.8 %** | **7.7 %** |

WAPE is the total absolute error divided by the total number of bikes. It does not blow up at night when counts are close to zero, which plain percentage error does.

- The model is better than "same hour last week" at every station. For example, at Wiwilibrücke, the busiest station with about 420 bikes an hour on average, the hourly error is 9.3 % against 16.8 %.
- Rainy hours are harder: 26.0 % hourly error, against 12.3 % for dry hours.
- The quieter stations on the edge of the city are the least accurate (17–33 %). Their counts are small, so random variation weighs more, and most of them have only been counting since December 2025.

### With the weather forecast instead of measured weather

The table above gives the model the weather that was actually measured. In real use it only has a weather *forecast*, which is sometimes wrong. To measure that, every test hour is forecast again with the weather as it was predicted one and two days earlier, taken from the [Open-Meteo previous runs API](https://open-meteo.com/en/docs/previous-runs-api). The model itself is unchanged.

| Weather given to the model | Hourly WAPE | Daily WAPE | Rainy hours | Inside 80 % range |
|---|---:|---:|---:|---:|
| Measured | 12.8 % | 7.7 % | 26.0 % | 78.4 % |
| Forecast 1 day ahead | 13.8 % | 8.8 % | 42.1 % | 77.3 % |
| Forecast 2 days ahead | 13.4 % | 8.3 % | 37.1 % | 78.5 % |

- **The realistic error is about 1 point higher**: 13.4–13.8 % instead of 12.8 %. It is still far below the 20.1 % of "same hour last week".
- **Rain suffers most.** On rainy hours the error rises from 26 % to 37–42 %, because a forecast often misses when and where a shower falls. On dry hours it rises only from 12.3 % to 12.5–12.8 %. Rainy hours are few, so the two add up to about the same share of the overall loss.
- The 1-day forecast is not better than the 2-day forecast here. In this period it predicted rain (0.5 mm or more) in 5.5 % of hours, against 7.5 % measured, so it missed more showers. The 2-day forecast predicted 7.6 %.

`bikecast update` downloads these past forecasts and `bikecast train` repeats this comparison on every run.

### What each feature group adds

To measure what each group of features contributes, the model is retrained without that group and tested on the same four months:

| Model | Hourly WAPE | During school holidays | Within 2 weeks of a semester start or end |
|---|---:|---:|---:|
| All features | **12.8 %** | **13.0 %** | **12.8 %** |
| without school holidays | 13.0 % | 13.2 % | 13.3 % |
| without university lecture periods | 12.9 % | 13.2 % | 12.9 % |
| without public holidays and Christmas | 13.1 % | 13.3 % | 13.5 % |
| without weather | 17.0 % | 16.0 % | 18.5 % |

- **Weather matters most.** Without it, the error rises by a third.
- **The calendar groups each help a little**, by 0.1–0.3 points. These differences are small enough to change from one test period to the next: in an earlier period (July – early November), school holidays lowered the error during the holidays from 13.4 % to 12.7 %, in this one from 13.2 % to 13.0 %.
- **University lecture periods** were added last. On Wiwilibrücke, weekday traffic in the two weeks after a lecture period starts is a median 15 % higher than in the two weeks before (2013–2026, school holidays and public holidays left out; part of this is the season, as spring semesters start when it gets warmer). The model gains less than that suggests, 12.9 % to 12.8 %, and almost nothing around the semester change. Probably last week's count and the 4-week mean catch the new level within a week, and the day of the year carries the usual timing, so the exact dates add little. The test period contains one semester start (19 October), so this may look different in spring.

`bikecast train` runs this comparison every time and saves it in `models/metrics.json`.

### Forecast range

A single number hides how sure the model is, so every forecast comes with an 80 % range. Two extra LightGBM models predict the 10 % and 90 % quantiles. The map shows the range as a band around the forecast.

The raw quantile models are too confident: on the test period only 73.4 % of real counts fell inside the range, and 19.3 % fell below it. The range is therefore calibrated with conformal prediction. On hours the models were not trained on, the code measures how far real counts fell outside each bound, relative to the forecast, and widens each side until 10 % of those hours fall outside it.

The first version calibrated once, on the 30 days before the test period. How well that worked depended on the season: 84.1 % coverage in one run, 75.6 % in the next, when the 30 days fell in July and the correction did not fit the autumn. The range is now **recalibrated every day on the most recent 30 days**:

- In the backtest, the range for each test day uses only the hours that were already published when its forecast was made, that is, at least four days earlier.
- The errors are measured with the weather forecast, not the measured weather, because the served forecasts only have the forecast.
- The daily job does the same: the range served tomorrow is calibrated on the last 30 days of the test period.

| Calibration | Inside the range | Below | Above | Average width |
|---|---:|---:|---:|---:|
| none (quantile models) | 71.2 % | 21.7 % | 7.1 % | 40 % of traffic |
| once, on 30 days before the test | 74.5 % | 18.7 % | 6.8 % | 43 % of traffic |
| **rolling, last 30 days** | **77.3 %** | **13.3 %** | **9.4 %** | **45 % of traffic** |
| Target | 80 % | 10 % | 10 % | |

All rows use the weather forecast from one day ahead. Rolling calibration brings the upper side to the target and shrinks the gap at the lower side from 9 to about 3 points, for a range only 3 points wider. It still falls short in rain (51.8 % coverage), when traffic drops more than the forecast weather suggests. The forecast log also checks the range on live forecasts.

### Why this forecast?

The map explains each forecast. For the next 24 hours of the chosen station it shows how much the temperature, rain and wind change the forecast, and holidays when one falls in that time. Hovering over the forecast line shows the same for single hours. A cold November day, for example, reads: about 3,700 bikes with average weather, 3,200 forecast, temperature −14 %.

The numbers are SHAP values, which LightGBM computes exactly for tree models (`pred_contrib`). With the Poisson objective the model predicts the exponential of the sum of all contributions, so each group of features multiplies the forecast by a factor, and the factors can be read as percentages. Everything that is not shown (station, time of day and week, season, recent counts) makes up the usual level. A test checks that the contributions add up to the prediction.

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

Even in heavy rain, about three quarters of the usual cyclists still ride. Rainy hours are also where the model is least accurate (26.0 % error, against 12.3 % for dry hours).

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

- calendar: local hour, weekday, day of year, public holidays and school holidays in Baden-Württemberg, the Christmas break, and the lecture periods of the University of Freiburg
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
bikecast train      # train, evaluate, write models/ (a few minutes)
bikecast forecast   # forecast the next 48 hours and score earlier forecasts
bikecast serve      # http://127.0.0.1:8000
bikecast export     # or: write the map and its data as a static site to site/
```

The map is in German by default, with an English switch.

### Daily updates

The [`Daily forecast`](.github/workflows/daily.yml) workflow runs every morning at 05:30 UTC, after MobiData BW has refreshed its data. A run takes about four minutes on GitHub's runners, including the comparison runs, so the models are retrained every day instead of being stored. Each run does the following:

1. Downloads the new counts and weather.
2. Retrains the model and forecasts the next 48 hours.
3. Publishes the map as a static site on GitHub Pages.
4. Pushes the daily count snapshots, the forecast log and the past weather forecasts to the `data` branch. This is about 20 kB a day. The branch is overwritten on every run, so the repository does not grow with every update.

Setup for a fork: under *Settings → Pages*, set the source to *GitHub Actions*, then start the workflow once by hand under *Actions*. GitHub pauses scheduled workflows in repositories without activity for 60 days.

### API

| Method | Path | |
|---|---|---|
| GET | `/api/sites` | Stations with location and forecast total for the next 24 h |
| GET | `/api/sites/{id}?days=7` | Measured counts for the last days, the hourly forecast with its range and effects, and the explanation for the next 24 h |
| GET | `/api/metrics` | Test results and the accuracy of logged forecasts |
| GET | `/docs` | Interactive API documentation |

## Tests

```bash
pytest
ruff check src tests
```

The tests run on synthetic data and need no network. They cover:

- parsing and time zones
- retries of failed downloads
- outage removal
- that the lag features never look less than four days back
- the time split
- the backtest with forecast weather and the rolling calibration
- the lecture period table and its local-time boundaries
- that the explanations add up to the forecast
- the forecast horizon
- scoring of logged forecasts
- the API

GitHub Actions runs them on every push.

## Project structure

```
src/bikecast/
├── ingest.py      download and clean the counts
├── http.py        downloads with retries
├── weather.py     Open-Meteo history, forecast and past forecasts
├── school.py      school holidays in Baden-Württemberg
├── features.py    calendar, weather and lag features
├── train.py       baselines, LightGBM, evaluation
├── predict.py     forecasts, forecast log and live scoring
├── api.py         FastAPI app
├── export.py      static site for GitHub Pages
├── cli.py         `bikecast` command
├── data/          lecture periods of the university
└── static/        map page
analysis/
└── insights.py    charts and numbers for "What drives cycling in Freiburg"
tests/
```

## Limitations and next steps

- **Lecture periods after summer 2028** are not known yet. The table in `src/bikecast/data/lecture_periods.csv` has to be extended by hand when the university publishes new dates.
- **One weather point** is used for the whole city. That is fine for the city centre, less so for the stations in the surrounding villages.
- **Range in rain.** The rolling calibration treats all hours alike, so the range is much too narrow in rain (51.8 % coverage) and close to the target in dry weather (78.6 %). Calibrating rainy and dry hours separately would fix part of that.
- **Rain forecasts.** With forecast weather, rainy hours are the largest source of error. Using the forecast probability of rain, not only the amount, could help.

## Data and licences

- Bicycle counts: City of Freiburg im Breisgau, Eco-Counter stations, via [MobiData BW](https://mobidata-bw.de/), [Datenlizenz Deutschland – Namensnennung 2.0](https://www.govdata.de/dl-de/by-2-0).
- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), including its previous runs API for past forecasts.
- School holidays: [OpenHolidays API](https://www.openholidaysapi.org/).
- Lecture periods: [University of Freiburg, Semester- und Vorlesungszeiten](https://uni-freiburg.de/studium/im-studium/semester-und-vorlesungszeiten/), for earlier years its archived versions in the [Internet Archive](https://web.archive.org/).
- Map tiles: © OpenStreetMap contributors.

## Author

Mehmet Akif Üğüdür
