"""Predict RUL for each engine from its sensor history, using the v2 model bundle.

    python predict_history.py --input examples/history_input.csv --output results/history_predictions.csv

The input holds one row per engine cycle (unit_number, time_cycles, the sensors the model uses,
and any other columns). The prediction is made at each engine's last observed cycle.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import build_features, last_cycle_rows

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "results/v2/model_bundle.joblib"


def predict_engines(history: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    needed = ["unit_number", "time_cycles", *bundle["sensors"]]
    missing = [c for c in needed if c not in history.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    values = history[needed].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Columns must contain finite numeric values without missing readings.")
    if values.duplicated(subset=["unit_number", "time_cycles"]).any():
        raise ValueError("Each (unit_number, time_cycles) pair must appear once.")

    rows = last_cycle_rows(build_features(values, bundle["sensors"], bundle["window"]))
    predicted = bundle["model"].predict(rows[bundle["feature_columns"]])
    return pd.DataFrame(
        {
            "unit_number": rows.index,
            "last_cycle": rows["time_cycles"].to_numpy(),
            "Predicted_RUL": predicted,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict turbofan RUL from engine histories.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    predictions = predict_engines(pd.read_csv(args.input), bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"Saved {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
