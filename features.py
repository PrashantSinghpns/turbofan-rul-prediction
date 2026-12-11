"""Data loading and feature engineering for the improved (v2) RUL model.

Two changes from the original workflow:
1. Training labels are capped (piecewise-linear RUL). Early in its life an engine shows no
   measurable wear, so "300 cycles left" and "200 cycles left" look the same in the sensors.
   Capping at 125 cycles stops the model from chasing that unpredictable part of the target.
2. Rolling-window features. Each sensor gets the mean and standard deviation of its last
   `window` readings for the same engine, which smooths sensor noise and adds trend context.
   Windows only look backwards and never cross from one engine to another.
"""

from pathlib import Path

import pandas as pd

ID_COLUMNS = ["unit_number", "time_cycles"]
SETTING_COLUMNS = [f"operational_setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
RAW_COLUMNS = ID_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS


def load_cmapss(path: Path) -> pd.DataFrame:
    """Read a C-MAPSS train/test file (26 whitespace-separated columns, no header)."""
    return pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLUMNS)


def load_test_rul(path: Path) -> pd.Series:
    """True RUL at the last observed cycle of each test engine, indexed by engine number."""
    values = pd.read_csv(path, sep=r"\s+", header=None).iloc[:, 0]
    return pd.Series(values.to_numpy(), index=range(1, len(values) + 1), name="Actual_RUL")


def add_training_rul(frame: pd.DataFrame, cap: int | None) -> pd.DataFrame:
    """Add `RUL` = cycles left before failure, optionally capped. Training engines run to failure."""
    out = frame.copy()
    last_cycle = out.groupby("unit_number")["time_cycles"].transform("max")
    out["RUL"] = last_cycle - out["time_cycles"]
    if cap is not None:
        out["RUL"] = out["RUL"].clip(upper=cap)
    return out


def informative_sensors(train: pd.DataFrame, min_relative_std: float = 1e-4) -> list[str]:
    """Sensors that actually vary in the training data; flat sensors carry no wear signal."""
    keep = []
    for column in SENSOR_COLUMNS:
        values = train[column]
        if values.nunique() > 2 and values.std() > min_relative_std * abs(values.mean()):
            keep.append(column)
    return keep


def build_features(frame: pd.DataFrame, sensors: list[str], window: int) -> pd.DataFrame:
    """Return one feature row per input row: cycle, raw sensors and per-engine rolling stats."""
    missing = [c for c in ID_COLUMNS + sensors if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if window < 1:
        raise ValueError("window must be at least 1")

    ordered = frame.sort_values(ID_COLUMNS)
    features = ordered[["unit_number", "time_cycles", *sensors]].copy()
    if window > 1:
        rolling = ordered.groupby("unit_number")[sensors].rolling(window, min_periods=1)
        means = rolling.mean().reset_index(level=0, drop=True).add_suffix("_mean")
        stds = rolling.std().reset_index(level=0, drop=True).fillna(0.0).add_suffix("_std")
        features = features.join(means).join(stds)
    return features.loc[frame.index]


def feature_columns(features: pd.DataFrame) -> list[str]:
    """Model inputs: everything except the engine identifier."""
    return [c for c in features.columns if c != "unit_number"]


def last_cycle_rows(features: pd.DataFrame) -> pd.DataFrame:
    """The final observed row of each engine, sorted by engine number."""
    ordered = features.sort_values(ID_COLUMNS)
    return ordered.groupby("unit_number").tail(1).set_index("unit_number").sort_index()
