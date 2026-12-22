"""Fit models on all the data and save them to models/. Optional: the API and dashboard fit
any missing model on first use.

    python train.py                      # XGBoost and the anomaly detector
    python train.py --models all         # also SARIMA and Prophet
"""
import argparse
import time

from src.forecasting import MODELS
from src.service import ModelStore


def main():
    names = [*MODELS, "detector"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["xgboost", "detector"], choices=names + ["all"])
    a = ap.parse_args()
    store = ModelStore()
    for name in names if "all" in a.models else a.models:
        start = time.perf_counter()
        store.retrain(name)
        print(f"{name}: saved ({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
