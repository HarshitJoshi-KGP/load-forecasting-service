import joblib
import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import (WEEK, IsolationForestDetector, ResidualDetector, RollingZScoreDetector,
                                   inject_anomalies)
from src.data import load_data
from src.evaluate import backtest_origins, best_threshold, detection_metrics, forecast_metrics
from src.forecasting import ARIMAForecaster, ProphetForecaster, SeasonalNaiveForecaster, XGBoostForecaster


def make_load(weeks, seed=0):
    idx = pd.date_range("2020-01-01", periods=weeks * WEEK, freq="h", name="Datetime")
    rng = np.random.default_rng(seed)
    daily = 5000 * np.sin(2 * np.pi * (idx.hour - 8) / 24)
    weekend = -3000 * (idx.day_of_week >= 5)
    return pd.Series(30000 + daily + weekend + rng.normal(0, 300, len(idx)), index=idx, name="load_MW")


@pytest.fixture(scope="module")
def load():
    return make_load(20)


@pytest.fixture(scope="module")
def xgb_model(load):
    return XGBoostForecaster(calibration_weeks=4, n_estimators=60).fit(load.iloc[:-WEEK])


# ---------------------------------------------------------------- data
def test_load_data_handles_clock_changes(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("Datetime,PJME_MW\n2020-01-01 03:00:00,40\n2020-01-01 00:00:00,10\n"
                 "2020-01-01 01:00:00,20\n2020-01-01 01:00:00,99\n")
    assert load_data(p).tolist() == [10, 20, 30, 40]  # sorted, first duplicate kept, gap filled


def test_bundled_data_is_clean():
    y = load_data()
    assert y.index.freqstr == "h" and y.notna().all() and (y > 0).all() and len(y) > 145_000


# --------------------------------------------------------- forecasting
@pytest.mark.parametrize("make", [
    SeasonalNaiveForecaster,
    lambda: XGBoostForecaster(calibration_weeks=4, n_estimators=40),
    lambda: ARIMAForecaster(order=(1, 0, 0), seasonal_order=(0, 1, 0, 24), max_train_hours=24 * 14),
    ProphetForecaster,
], ids=["naive", "xgboost", "arima", "prophet"])
def test_every_model_forecasts_and_survives_saving(make, load, tmp_path):
    model = make().fit(load)
    pred = model.predict(48)
    assert list(pred.columns) == ["yhat", "yhat_lower", "yhat_upper"] and len(pred) == 48
    assert pred.index[0] == load.index[-1] + pd.Timedelta(hours=1)
    assert np.isfinite(pred.to_numpy()).all()
    assert (pred["yhat_lower"] <= pred["yhat"]).all() and (pred["yhat"] <= pred["yhat_upper"]).all()
    model.save(tmp_path / "m.pkl")
    again = joblib.load(tmp_path / "m.pkl").predict(48)
    np.testing.assert_allclose(again["yhat"], pred["yhat"], rtol=1e-4)


def test_step_features_match_training_features(load):
    # the forecast loop builds features by hand: they must equal what the model trained on
    m = XGBoostForecaster()
    for i in (WEEK, 500, 1001):
        step = m._step_features(load.to_numpy()[None, i - WEEK:i], load.index[[i]])[0]
        np.testing.assert_allclose(step, m._training_features(load).iloc[i].to_numpy(dtype=float))


def test_features_do_not_use_the_value_being_predicted(load):
    changed = load.copy()
    changed.iloc[-1] = 1e9
    m, d = XGBoostForecaster(), ResidualDetector()
    pd.testing.assert_series_equal(m._training_features(load).iloc[-1], m._training_features(changed).iloc[-1])
    pd.testing.assert_series_equal(d._features(load).iloc[-1], d._features(changed).iloc[-1])


def test_xgboost_learns_the_pattern(load, xgb_model):
    m = forecast_metrics(load.iloc[-WEEK:], xgb_model.predict(WEEK))
    assert m["MAPE"] < 3 and m["coverage_90"] > 70


def test_short_history_is_rejected():
    with pytest.raises(ValueError, match="history"):
        XGBoostForecaster().fit(make_load(10))
    with pytest.raises(ValueError, match="history"):
        ResidualDetector().fit(make_load(10))


# ---------------------------------------------------------- evaluation
def test_forecast_metrics_known_answer():
    pred = pd.DataFrame({"yhat": [90, 220], "yhat_lower": [80, 210], "yhat_upper": [100, 230]})
    m = forecast_metrics([100, 200], pred)
    assert m["MAE"] == 15 and m["MAPE"] == pytest.approx(10) and m["coverage_90"] == 50


def test_backtest_windows_do_not_overlap():
    o = backtest_origins(1000, folds=3, horizon=100, spacing=200)
    assert o == [500, 700, 900]
    with pytest.raises(ValueError):
        backtest_origins(1000, folds=3, horizon=100, spacing=50)
    with pytest.raises(ValueError):
        backtest_origins(1000, folds=9, horizon=100, spacing=200)


def test_detection_metrics_and_threshold():
    m = detection_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert m == {"precision": 0.5, "recall": 0.5, "F1": 0.5}
    assert detection_metrics([0, 0], [1, 0])["F1"] == 0
    score = np.concatenate([np.linspace(0, 1, 90), np.linspace(5, 6, 10)])
    t = best_threshold(score, score > 2)
    assert detection_metrics(score > t, score > 2)["F1"] == 1


# ----------------------------------------------------------- anomalies
def test_injected_faults_are_labelled_in_full(load):
    bad, label, events = inject_anomalies(load, events_per_type=3, seed=1)
    pd.testing.assert_series_equal(bad != load, label, check_names=False)  # every changed hour
    assert label.sum() == events["hours"].sum() and not label.iloc[:WEEK].any()
    assert sorted(events["kind"].unique()) == ["drift", "shift", "spike"]


@pytest.mark.parametrize("cls", [ResidualDetector, IsolationForestDetector, RollingZScoreDetector])
def test_detectors_score_faults_higher(cls):
    y = make_load(40)
    det = cls().fit(y.iloc[:-8 * WEEK])
    bad, label, _ = inject_anomalies(y.iloc[-8 * WEEK:], events_per_type=3, seed=2)
    out = det.detect(bad)
    assert len(out) == len(bad) - WEEK and out["anomaly_score"].notna().all()
    lab = label.iloc[WEEK:]
    assert out["anomaly_score"][lab].median() > out["anomaly_score"][~lab].median()
    with pytest.raises(ValueError, match="context"):
        det.detect(bad.iloc[:WEEK])


def test_residual_detector_catches_a_day_long_fault():
    y = make_load(40)
    det = ResidualDetector().fit(y.iloc[:-3 * WEEK])
    bad = y.iloc[-3 * WEEK:].copy()
    bad.iloc[300:324] *= 1.3
    flag = det.detect(bad)["is_anomaly"]
    assert flag.iloc[300 - WEEK:324 - WEEK].mean() > 0.9  # the whole fault, not just its start
