"""Four forecasters with one interface: fit(series) -> predict(horizon) -> DataFrame.

Every forecast starts one hour after the end of the training series and has the columns
yhat, yhat_lower and yhat_upper, where the last two bound a 90% interval.
"""
import warnings

import joblib
import numpy as np
import pandas as pd

HOUR = pd.Timedelta(hours=1)
WEEK = 168


def future_index(last, horizon):
    return pd.date_range(last + HOUR, periods=horizon, freq="h", name="Datetime")


def _frame(end, yhat, lower, upper):
    return pd.DataFrame({"yhat": yhat, "yhat_lower": lower, "yhat_upper": upper},
                        index=future_index(end, len(yhat)))


class BaseForecaster:
    def fit(self, y: pd.Series):
        raise NotImplementedError

    def predict(self, horizon: int) -> pd.DataFrame:
        raise NotImplementedError

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        """Only load files this project wrote: unpickling can run arbitrary code."""
        return joblib.load(path)


class SeasonalNaiveForecaster(BaseForecaster):
    """Baseline: repeat the last observed week."""

    def fit(self, y):
        self.week, self.end = y.to_numpy()[-WEEK:], y.index[-1]
        past = y.iloc[-WEEK * 27:]
        self.band = float((past - past.shift(WEEK)).abs().quantile(0.9))
        return self

    def predict(self, horizon):
        yhat = np.resize(self.week, horizon)
        return _frame(self.end, yhat, yhat - self.band, yhat + self.band)


class ARIMAForecaster(BaseForecaster):
    """SARIMA with a daily season, on the most recent 90 days (years would be very slow)."""

    def __init__(self, order=(1, 1, 1), seasonal_order=(1, 1, 1, 24), max_train_hours=24 * 90):
        self.order, self.seasonal_order = order, seasonal_order
        self.max_train_hours = max_train_hours

    def _model(self, y):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        return SARIMAX(y, order=self.order, seasonal_order=self.seasonal_order,
                       enforce_stationarity=False)

    def fit(self, y):
        self.y, self.end = y.iloc[-self.max_train_hours:], y.index[-1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.result = self._model(self.y).fit(disp=False)
        return self

    def __getstate__(self):
        # the fitted statsmodels object pickles to about 1 GB: keep what rebuilds it
        state = {k: v for k, v in self.__dict__.items() if k != "result"}
        return {**state, "params": self.result.params.to_numpy()}

    def __setstate__(self, state):
        params = state.pop("params")
        self.__dict__.update(state)
        self.result = self._model(self.y).filter(params)

    def predict(self, horizon):
        fc = self.result.get_forecast(steps=horizon)
        ci = fc.conf_int(alpha=0.1).to_numpy()
        return _frame(self.end, fc.predicted_mean.to_numpy(), ci[:, 0], ci[:, 1])


class ProphetForecaster(BaseForecaster):
    """Prophet on the most recent four years."""

    def __init__(self, max_train_hours=24 * 365 * 4):
        self.max_train_hours = max_train_hours

    def fit(self, y):
        from prophet import Prophet

        y = y.iloc[-self.max_train_hours:]
        self.end = y.index[-1]
        self.model = Prophet(interval_width=0.9).fit(pd.DataFrame({"ds": y.index, "y": y.to_numpy()}))
        return self

    def predict(self, horizon):
        fc = self.model.predict(pd.DataFrame({"ds": future_index(self.end, horizon)}))
        return _frame(self.end, *(fc[c].to_numpy() for c in ("yhat", "yhat_lower", "yhat_upper")))


class XGBoostForecaster(BaseForecaster):
    """One-step model applied recursively: each prediction feeds the next.

    Every feature uses past values only. The 90% interval is measured, not assumed: a model
    that has not seen the last `calibration_weeks` forecasts each of them, and the 90th
    percentile of its absolute error on day 1, 2, ... 7 becomes the half-width for that day.
    """

    lags = (1, 2, 3, 6, 12, 24, 168)
    windows = (3, 6, 12, 24)

    def __init__(self, calibration_weeks=26, n_estimators=500):
        self.calibration_weeks, self.n_estimators = calibration_weeks, n_estimators

    def _training_features(self, y):
        X = {"hour": y.index.hour, "dayofweek": y.index.day_of_week, "month": y.index.month}
        X.update({f"lag_{lag}": y.shift(lag).to_numpy() for lag in self.lags})
        past = y.shift(1)  # excludes the value being predicted
        for w in self.windows:
            X[f"roll_mean_{w}"] = past.rolling(w).mean().to_numpy()
            X[f"roll_std_{w}"] = past.rolling(w).std().to_numpy()
        return pd.DataFrame(X, index=y.index)

    def _step_features(self, hist, when):
        """The same features for the next hour. hist: (series, hours), when: one time each."""
        cols = [when.hour, when.day_of_week, when.month] + [hist[:, -lag] for lag in self.lags]
        for w in self.windows:
            cols += [hist[:, -w:].mean(axis=1), hist[:, -w:].std(axis=1, ddof=1)]
        return np.column_stack(cols)

    def _train(self, y):
        import xgboost as xgb

        X = self._training_features(y)
        ok = X.notna().all(axis=1).to_numpy()
        model = xgb.XGBRegressor(n_estimators=self.n_estimators, learning_rate=0.05, max_depth=6,
                                 subsample=0.8, colsample_bytree=0.8, random_state=42)
        return model.fit(X.to_numpy()[ok], y.to_numpy()[ok])

    def _recurse(self, model, histories, ends, horizon):
        hist, out = np.asarray(histories, dtype=float), []
        for h in range(1, horizon + 1):
            step = model.predict(self._step_features(hist, ends + h * HOUR)).astype(float)
            out.append(step)
            hist = np.column_stack([hist[:, 1:], step])
        return np.column_stack(out)

    def fit(self, y):
        n, values = self.calibration_weeks, y.to_numpy()
        cut = len(y) - n * WEEK
        if cut < 3 * WEEK:
            raise ValueError(f"need at least {(n + 3) * WEEK} hours of history, got {len(y)}")
        starts = cut + WEEK * np.arange(n)
        pred = self._recurse(self._train(y.iloc[:cut]), [values[s - WEEK:s] for s in starts],
                             y.index[starts - 1], WEEK)
        error = np.abs(pred - np.array([values[s:s + WEEK] for s in starts]))
        self.band = np.quantile(error.reshape(n, 7, 24), 0.9, axis=(0, 2))
        self.model, self.history, self.end = self._train(y), values[-WEEK:], y.index[-1]
        return self

    def predict(self, horizon):
        yhat = self._recurse(self.model, [self.history], pd.DatetimeIndex([self.end]), horizon)[0]
        band = self.band[np.minimum(np.arange(horizon) // 24, 6)]  # beyond a week: reuse day 7
        return _frame(self.end, yhat, yhat - band, yhat + band)


MODELS = {"seasonal_naive": SeasonalNaiveForecaster, "arima": ARIMAForecaster,
          "prophet": ProphetForecaster, "xgboost": XGBoostForecaster}
