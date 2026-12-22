"""Shared by the API and the dashboard: fit-once models, saved on disk and kept in memory."""
import json
import os
import threading
from pathlib import Path

import joblib

from src.anomaly_detection import ResidualDetector
from src.data import load_data
from src.forecasting import MODELS

ROOT = Path(__file__).resolve().parents[1]


class ModelStore:
    """Loads a saved model, or fits and saves it the first time it is needed."""

    def __init__(self, model_dir=ROOT / "models", loader=load_data):
        self.model_dir, self.loader = Path(model_dir), loader
        self._cache, self._locks, self._guard = {}, {}, threading.Lock()

    def _lock(self, name):
        with self._guard:
            return self._locks.setdefault(name, threading.Lock())

    def _path(self, name):
        return self.model_dir / f"{name}.pkl"

    def _build(self, name):
        if name == "detector":
            path = ROOT / "results" / "thresholds.json"
            thresholds = json.loads(path.read_text()) if path.exists() else {}
            return ResidualDetector(**({"threshold": thresholds["residual"]} if thresholds else {}))
        return MODELS[name]()

    def _fit(self, name):
        model = self._build(name).fit(self.loader())
        self.model_dir.mkdir(parents=True, exist_ok=True)
        # write then rename: a crash mid-write cannot leave a half-written model
        tmp = self._path(name).with_suffix(".tmp")
        model.save(tmp)
        os.replace(tmp, self._path(name))
        self._cache[name] = model
        return model

    def get(self, name):
        if name not in self._cache:
            with self._lock(name):
                if name not in self._cache:
                    if self._path(name).exists():
                        self._cache[name] = joblib.load(self._path(name))
                    else:
                        self._fit(name)
        return self._cache[name]

    def retrain(self, name):
        """Refit on the current data. The old model keeps serving until the new one is ready.
        Returns None if this model is already being trained."""
        lock = self._lock(name)
        if not lock.acquire(blocking=False):
            return None
        try:
            return self._fit(name)
        finally:
            lock.release()
