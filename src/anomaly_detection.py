"""Three anomaly detectors with one interface: fit(series) -> detect(series).

Scores are higher for stranger hours, and an hour is flagged when score > threshold. The
first week of any series passed to `detect` is context and is not scored.
"""
import joblib
import numpy as np
import pandas as pd

WEEK = 168


def same_hour_median(y):
    """Median of the same hour on the previous 7 days: one bad day barely moves it."""
    return pd.concat([y.shift(24 * d) for d in range(1, 8)], axis=1).median(axis=1, skipna=False)


class BaseDetector:
    threshold: float

    def score(self, y: pd.Series) -> pd.Series:
        raise NotImplementedError

    def detect(self, y: pd.Series) -> pd.DataFrame:
        if len(y) <= WEEK:
            raise ValueError(f"need more than {WEEK} hours: the first week is context")
        s = self.score(y).iloc[WEEK:]
        return pd.DataFrame({"load_MW": y.iloc[WEEK:], "anomaly_score": s, "is_anomaly": s > self.threshold})

    def save(self, path):
        joblib.dump(self, path)


class RollingZScoreDetector(BaseDetector):
    """Baseline: distance from the mean of the previous week, in standard deviations."""

    def __init__(self, threshold=3.0):
        self.threshold = threshold

    def fit(self, y):
        return self

    def score(self, y):
        past = y.shift(1).rolling(WEEK)
        return (y - past.mean()).abs() / past.std()


class ResidualDetector(BaseDetector):
    """Compares each hour with the load a model expected for it.

    The model sees the calendar, the same hour yesterday and last week, and the same-hour
    median. It never sees the previous few hours: a fault that lasts all day would otherwise
    be copied into the expectation and hide itself. The score is the relative error divided
    by its typical (MAD) size on 26 weeks the model was not trained on.
    """

    def __init__(self, threshold=4.0, holdout_weeks=26):
        self.threshold, self.holdout_weeks = threshold, holdout_weeks

    @staticmethod
    def _features(y):
        return pd.DataFrame({"hour": y.index.hour, "dayofweek": y.index.day_of_week,
                             "dayofyear": y.index.day_of_year, "lag_24": y.shift(24).to_numpy(),
                             "lag_168": y.shift(WEEK).to_numpy(),
                             "same_hour_median": same_hour_median(y).to_numpy()}, index=y.index)

    def _relative_error(self, y):
        return y / self.model.predict(self._features(y).to_numpy()) - 1

    def fit(self, y):
        import xgboost as xgb

        cut = len(y) - self.holdout_weeks * WEEK
        if cut < 4 * WEEK:
            raise ValueError(f"need at least {(self.holdout_weeks + 4) * WEEK} hours of history")
        X = self._features(y).to_numpy()
        self.model = xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                                      colsample_bytree=0.8, random_state=42)
        self.model.fit(X[WEEK:cut], y.to_numpy()[WEEK:cut])
        held_out = self._relative_error(y).iloc[cut:]
        self.centre = float(held_out.median())
        self.scale = float(1.4826 * (held_out - self.centre).abs().median())
        return self

    def score(self, y):
        return (self._relative_error(y) - self.centre).abs() / self.scale


class IsolationForestDetector(BaseDetector):
    """Isolation Forest on how each hour compares with yesterday, last week and the hour before."""

    def __init__(self, threshold=0.0):
        self.threshold = threshold

    @staticmethod
    def _features(y):
        return pd.DataFrame({"vs_yesterday": y / y.shift(24), "vs_last_week": y / y.shift(WEEK),
                             "vs_same_hour": y / same_hour_median(y), "vs_last_hour": y / y.shift(1),
                             "hour": y.index.hour}, index=y.index)

    def fit(self, y):
        from sklearn.ensemble import IsolationForest

        X = self._features(y).iloc[WEEK:].to_numpy()
        self.model = IsolationForest(n_estimators=200, random_state=42).fit(X)
        return self

    def score(self, y):
        X = self._features(y)
        s = pd.Series(np.nan, index=y.index)
        s.iloc[WEEK:] = -self.model.decision_function(X.iloc[WEEK:].to_numpy())
        return s


DETECTORS = {"rolling_zscore": RollingZScoreDetector, "isolation_forest": IsolationForestDetector,
             "residual": ResidualDetector}


def inject_anomalies(y: pd.Series, events_per_type=10, seed=0, gap=24):
    """Add known faults to a clean series, for evaluation.

    spike: 1 hour, off by 15-40%. shift: 6-48 hours, off by 15-40%. drift: 12-72 hours, growing
    to 20-50%. Each goes up or down at random. Events never overlap or touch the first week.
    Returns the series, a label for every affected hour, and a table of events.
    """
    rng = np.random.default_rng(seed)
    y, label = y.copy(), pd.Series(False, index=y.index)
    busy, events = np.zeros(len(y), dtype=bool), []
    busy[:WEEK] = True
    for kind in [k for k in ("spike", "shift", "drift") for _ in range(events_per_type)]:
        hours = {"spike": 1, "shift": rng.integers(6, 49), "drift": rng.integers(12, 73)}[kind]
        for _ in range(1000):
            start = int(rng.integers(WEEK, len(y) - hours))
            if not busy[max(0, start - gap):start + hours + gap].any():
                break
        else:
            raise ValueError("series too short for that many events")
        busy[start:start + hours] = True
        size = rng.uniform(0.20, 0.50) if kind == "drift" else rng.uniform(0.15, 0.40)
        size *= rng.choice([-1, 1])
        shape = np.linspace(0, 1, hours + 1)[1:] if kind == "drift" else np.ones(hours)
        y.iloc[start:start + hours] *= 1 + size * shape
        label.iloc[start:start + hours] = True
        events.append({"kind": kind, "start": start, "hours": int(hours), "size": size})
    return y, label, pd.DataFrame(events)
