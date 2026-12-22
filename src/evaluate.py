import numpy as np
import pandas as pd


def forecast_metrics(actual, pred: pd.DataFrame) -> dict:
    a = np.asarray(actual, dtype=float)
    err = a - pred["yhat"].to_numpy()
    inside = (a >= pred["yhat_lower"].to_numpy()) & (a <= pred["yhat_upper"].to_numpy())
    return {"MAE": np.abs(err).mean(), "RMSE": np.sqrt((err**2).mean()),
            "MAPE": 100 * np.abs(err / a).mean(), "coverage_90": 100 * inside.mean()}


def backtest_origins(n: int, folds: int, horizon: int, spacing: int) -> list:
    """Where each training set ends, oldest first. The last test window ends the data."""
    if spacing < horizon:
        raise ValueError("spacing must be at least the horizon, or test windows overlap")
    origins = [n - horizon - i * spacing for i in reversed(range(folds))]
    if origins[0] <= 0:
        raise ValueError("not enough data for that many folds")
    return origins


def detection_metrics(flag, label) -> dict:
    flag, label = np.asarray(flag, dtype=bool), np.asarray(label, dtype=bool)
    tp = (flag & label).sum()
    precision = tp / flag.sum() if flag.any() else 0.0
    recall = tp / label.sum() if label.any() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"precision": precision, "recall": recall, "F1": f1}


def best_threshold(score, label) -> float:
    """Threshold with the highest F1. Choose it on validation data, never on the test set."""
    grid = np.unique(np.quantile(score, np.linspace(0.5, 0.999, 300)))
    return float(max(grid, key=lambda t: detection_metrics(np.asarray(score) > t, label)["F1"]))
