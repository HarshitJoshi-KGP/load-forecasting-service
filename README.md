# Load Forecasting Service

[![tests](https://github.com/HarshitJoshi-KGP/load-forecasting-service/actions/workflows/tests.yml/badge.svg)](https://github.com/HarshitJoshi-KGP/load-forecasting-service/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://5bdreipygmv86k8dutcauw.streamlit.app/)

Forecasts hourly electricity demand and flags unusual hours, with a REST API and a dashboard.
Built on 16 years of real load from PJM East, a grid region in the eastern US.

## Results

### Forecasting one week ahead

24 test weeks, one a month from August 2016 to August 2018, so every season is covered. Each
model is refitted for each week using earlier data only.

| Model | MAE (MW) | MAPE | 90% interval coverage |
|---|---|---|---|
| **XGBoost** | **2,339** | **7.4%** | 90.7% |
| Prophet | 3,263 | 10.6% | 84.6% |
| Same as last week (baseline) | 3,417 | 10.9% | 89.4% |
| SARIMA | 4,831 | 16.3% | 98.6% |

XGBoost's error is **32% lower than the baseline**, which it beats in 21 of 24 weeks. Weekly
error ranges from 3% to 19%, so the average hides some poor weeks. [All 96 results](results/backtest_folds.csv).

### Anomaly detection

Known faults (spikes, level shifts, drifts of 15% or more) are injected into a year of real
load. Thresholds are chosen on the year before. Scores are per hour, over 10 random sets.

| Detector | Precision | Recall | F1 | Shifts found | Spikes found |
|---|---|---|---|---|---|
| **Residual (XGBoost expectation)** | **0.45** | **0.56** | **0.50** | 94% | 84% |
| Isolation Forest | 0.42 | 0.50 | 0.46 | 95% | 90% |
| Rolling z-score (baseline) | 0.32 | 0.31 | 0.32 | 86% | 39% |

It finds most events but not every hour of them, and it flags about 6 hours a week of load with
no injected fault. The day after a fault is often flagged too, because yesterday is an input.

![Dashboard: injected faults in green, flagged hours in red](docs/dashboard.png)

**A real event:** trained only on data up to September 2012, the detector checked 54 days in
October and November 2012. It flagged two: 29 and 30 October, when Hurricane Sandy hit the region.

## How it works

* **Forecasting** (`src/forecasting.py`): XGBoost predicts one hour, then feeds its prediction
  into the next. Its interval is measured on 26 past weeks that a separate model forecasts
  without having seen, with a wider band for later days.
* **Anomalies** (`src/anomaly_detection.py`): a model estimates the load for each hour from the
  calendar, yesterday, last week and the median of the past 7 days. Hours far from that are
  flagged. It ignores the last few hours, so a long fault cannot hide itself.
* **Serving** (`src/service.py`): models are fitted on first use and saved. Retraining keeps the
  old model live until the new one is ready.

## Run

```
pip install -r requirements.txt
streamlit run app.py              # dashboard
uvicorn src.api:app               # API, docs at http://127.0.0.1:8000/docs
```

| Endpoint | What it does |
|---|---|
| `GET /forecast?model=xgboost&horizon=24` | Forecast 1 to 720 hours, with a 90% interval |
| `POST /detect_anomalies` | Check your own hourly readings (at least 169, the first 168 are context) |
| `POST /retrain?model=xgboost` | Refit on the current data file. Needs an `X-API-Key` header matching the server's `RETRAIN_API_KEY`, and is disabled if that is not set |
| `GET /health` | Status |

## Reproduce and test

```
python scripts/backtest.py               # about 15 minutes on 2 cores
python scripts/evaluate_anomalies.py     # about 1 minute

pip install -r requirements-dev.txt
python -m pytest
```

## Limitations

* No weather or holiday data, the main missing drivers of demand.
* SARIMA uses the latest 90 days and Prophet the latest 4 years, to keep fitting practical. With
  more tuning either could do better.
* Accuracy is tested up to 7 days ahead. The API allows 30.
* Anomaly scores come from injected faults. Real unusual hours in the test year count as false
  alarms, and the Sandy check is a single event.

## Data

`data/PJME_hourly.csv` is PJM East hourly load from 2002 to 2018, from the
[Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
dataset on Kaggle.
