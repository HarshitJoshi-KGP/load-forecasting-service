from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import src.service as service
from src.anomaly_detection import WEEK, ResidualDetector
from src.api import app, get_store
from src.forecasting import SeasonalNaiveForecaster, XGBoostForecaster
from tests.test_core import make_load

ROOT = Path(__file__).resolve().parents[1]
DATA = make_load(40)


class SmallStore(service.ModelStore):
    def _build(self, name):
        return {"xgboost": lambda: XGBoostForecaster(calibration_weeks=4, n_estimators=40),
                "detector": ResidualDetector}.get(name, SeasonalNaiveForecaster)()


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return SmallStore(tmp_path_factory.mktemp("models"), loader=lambda: DATA)


@pytest.fixture
def client(store):
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def payload(y):
    return {"readings": [{"timestamp": t.isoformat(), "load_MW": v} for t, v in y.items()]}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("model", ["xgboost", "arima", "prophet", "seasonal_naive"])
def test_forecast_every_listed_model(client, model):
    body = client.get("/forecast", params={"model": model, "horizon": 5}).json()
    assert body["model"] == model and len(body["forecast"]) == 5
    assert set(body["forecast"][0]) == {"timestamp", "yhat", "yhat_lower", "yhat_upper"}


@pytest.mark.parametrize("params", [{"horizon": 0}, {"horizon": 721}, {"model": "nope"}])
def test_forecast_rejects_bad_input(client, params):
    assert client.get("/forecast", params=params).status_code == 422


def test_detect_finds_a_fault_and_names_the_hour(client):
    y = DATA.iloc[-2 * WEEK:].copy()
    y.iloc[250] *= 1.5
    body = client.post("/detect_anomalies", json=payload(y)).json()
    assert body["hours_checked"] == WEEK
    assert y.index[250].isoformat() in [a["timestamp"] for a in body["anomalies"]]


def test_detect_rejects_bad_series(client):
    y = DATA.iloc[-2 * WEEK:]
    assert client.post("/detect_anomalies", json=payload(y.iloc[:WEEK])).status_code == 422  # too short
    assert client.post("/detect_anomalies", json=payload(y.drop(y.index[200]))).status_code == 422  # gap
    assert client.post("/detect_anomalies", json=payload(-y)).status_code == 422  # negative load


def test_retrain_needs_a_key(client, monkeypatch):
    monkeypatch.delenv("RETRAIN_API_KEY", raising=False)
    assert client.post("/retrain").status_code == 403
    monkeypatch.setenv("RETRAIN_API_KEY", "right")
    assert client.post("/retrain").status_code == 401
    assert client.post("/retrain", headers={"X-API-Key": "wrong"}).status_code == 401


def test_retrain_really_replaces_the_model(tmp_path, monkeypatch):
    monkeypatch.setenv("RETRAIN_API_KEY", "right")
    data = {"y": DATA.iloc[:-WEEK]}
    store = SmallStore(tmp_path, loader=lambda: data["y"])
    app.dependency_overrides[get_store] = lambda: store
    try:
        client = TestClient(app)
        ask = {"model": "seasonal_naive", "horizon": 1}
        before = client.get("/forecast", params=ask).json()["forecast"][0]["timestamp"]
        data["y"] = DATA  # a new week of data arrives
        auth = {"headers": {"X-API-Key": "right"}, "params": {"model": "seasonal_naive"}}
        assert client.post("/retrain", **auth).json()["status"] == "retrained"
        after = client.get("/forecast", params=ask).json()["forecast"][0]["timestamp"]
        assert before == DATA.index[-WEEK].isoformat() and after > before
        # a restarted server picks up the new model from disk
        assert SmallStore(tmp_path, loader=None).get("seasonal_naive").end == DATA.index[-1]
        with store._lock("seasonal_naive"):
            assert client.post("/retrain", **auth).status_code == 409
    finally:
        app.dependency_overrides.clear()


def test_dashboard_runs(store, monkeypatch):
    monkeypatch.setattr(service, "ModelStore", lambda: store)
    monkeypatch.setattr("src.data.load_data", lambda: DATA)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.selectbox[0].set_value("Same as last week").run()
    at.toggle[0].set_value(False).run()
    assert not at.exception and not at.warning
