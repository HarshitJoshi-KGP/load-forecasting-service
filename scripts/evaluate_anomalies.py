#!/usr/bin/env python
"""Score the detectors on faults injected into real load.

Train on everything up to two years before the end, choose each threshold on the next year
(validation), and report on the final year (test). Repeated with 10 random sets of faults.
Then a check on a real event: train up to September 2012 and list the days flagged in October
and November, when Hurricane Sandy hit the region.

    python scripts/evaluate_anomalies.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.anomaly_detection import DETECTORS, WEEK, inject_anomalies
from src.data import load_data
from src.evaluate import best_threshold, detection_metrics

YEAR, SEEDS = 24 * 365, 10


def main():
    y = load_data()
    train = y.iloc[:-2 * YEAR]
    # one extra week in front of each year: detectors use it as context, not for scoring
    val, test = y.iloc[-2 * YEAR - WEEK:-YEAR], y.iloc[-YEAR - WEEK:]
    val_sets = [inject_anomalies(val, seed=1000 + s) for s in range(SEEDS)]
    test_sets = [inject_anomalies(test, seed=s) for s in range(SEEDS)]

    rows, thresholds = [], {}
    for name, cls in DETECTORS.items():
        det = cls().fit(train)
        scores = pd.concat([det.score(x).iloc[WEEK:] for x, _, _ in val_sets])
        labels = pd.concat([lab.iloc[WEEK:] for _, lab, _ in val_sets])
        det.threshold = thresholds[name] = best_threshold(scores, labels)
        flags, truth, found = [], [], []
        for x, lab, events in test_sets:
            flag = det.score(x) > det.threshold
            flags.append(flag.iloc[WEEK:])
            truth.append(lab.iloc[WEEK:])
            for e in events.itertuples():
                found.append({"kind": e.kind, "hit": flag.iloc[e.start:e.start + e.hours].any()})
        flags, truth = pd.concat(flags), pd.concat(truth)
        by_kind = pd.DataFrame(found).groupby("kind")["hit"].mean()
        clean = det.detect(test)["is_anomaly"]
        rows.append({"detector": name, **detection_metrics(flags, truth),
                     **{f"{k}_events_found": by_kind[k] for k in ("spike", "shift", "drift")},
                     "flagged_hours_per_week_without_faults": clean.mean() * WEEK})
    table = pd.DataFrame(rows).set_index("detector").sort_values("F1", ascending=False)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    table.round(3).to_csv(out / "anomaly_detection.csv")
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    print(table.round(3).T.to_string(), "\n", thresholds)

    det = DETECTORS["residual"](threshold=thresholds["residual"]).fit(y[:"2012-09-30"])
    found = det.detect(y["2012-10-01":"2012-11-30"])
    days = found.groupby(found.index.date).agg(hours_flagged=("is_anomaly", "sum"),
                                               max_score=("anomaly_score", "max"))
    days = days[days["hours_flagged"] > 0].rename_axis("date").round(2)
    days.to_csv(out / "sandy_2012.csv")
    print(f"\nOct-Nov 2012, {len(found) // 24} days checked, days with flags:\n{days}")


if __name__ == "__main__":
    main()
