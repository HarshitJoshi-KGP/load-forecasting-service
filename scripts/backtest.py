#!/usr/bin/env python
"""Rolling-origin backtest: 24 separate weeks, one a month over two years, so every season
counts. Each model is refitted for each week on earlier data only.

    python scripts/backtest.py                      # all models, about 15 minutes on 2 cores
    python scripts/backtest.py --models xgboost seasonal_naive
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_data
from src.evaluate import backtest_origins, forecast_metrics
from src.forecasting import MODELS


def run(name, y, cut, horizon):
    pred = MODELS[name]().fit(y.iloc[:cut]).predict(horizon)
    return {"model": name, "week_start": y.index[cut], **forecast_metrics(y.iloc[cut:cut + horizon], pred)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--folds", type=int, default=24)
    ap.add_argument("--horizon", type=int, default=168)
    ap.add_argument("--spacing", type=int, default=730, help="hours between test weeks")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    a = ap.parse_args()

    y = load_data()
    origins = backtest_origins(len(y), a.folds, a.horizon, a.spacing)
    rows = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(run)(m, y, c, a.horizon) for c in origins for m in a.models)
    folds = pd.DataFrame(rows)
    table = folds.groupby("model").mean(numeric_only=True).sort_values("MAE")
    a.out.mkdir(exist_ok=True)
    folds.round({c: 2 for c in table.columns}).to_csv(a.out / "backtest_folds.csv", index=False)
    table.round(2).to_csv(a.out / "backtest.csv")
    print(table.round(2))


if __name__ == "__main__":
    main()
