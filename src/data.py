"""Loading the PJM East hourly load."""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "PJME_hourly.csv"


def load_data(path=DATA_PATH) -> pd.Series:
    """Clean hourly series in MW, with no duplicates and no gaps.

    Timestamps are local time, so each autumn clock change repeats an hour (the first
    reading is kept) and each spring change skips one (filled by interpolation).
    """
    df = pd.read_csv(path, parse_dates=["Datetime"])
    y = df.set_index("Datetime")["PJME_MW"].sort_index()
    y = y[~y.index.duplicated(keep="first")].asfreq("h").interpolate(method="time")
    return y.astype(float).rename("load_MW")
