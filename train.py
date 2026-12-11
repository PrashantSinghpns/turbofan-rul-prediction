"""Train and evaluate the improved (v2) RUL model from the command line.

    python train.py --data data --output results/v2

Model selection uses 5-fold GroupKFold on the training engines only. The official test set is
used once, after the model is chosen, to report the final numbers.
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import (
    add_training_rul,
    build_features,
    feature_columns,
    informative_sensors,
    last_cycle_rows,
    load_cmapss,
    load_test_rul,
)

RUL_CAP = 125
WINDOWS = [1, 10]
SEED = 42


def make_models() -> dict:
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=10, max_features=0.5, n_jobs=-1, random_state=SEED
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=SEED
        ),
    }


def rmse(actual, predicted) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def nasa_score(actual, predicted) -> float:
    """PHM08 scoring function: late predictions (overestimating life) are penalised more."""
    error = np.asarray(predicted) - np.asarray(actual)
    return float(np.sum(np.where(error < 0, np.exp(-error / 13) - 1, np.exp(error / 10) - 1)))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cross_validate(train: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    rows = []
    folds = GroupKFold(n_splits=5)
    for window in WINDOWS:
        features = build_features(train, sensors, window)
        X, y = features[feature_columns(features)], train["RUL"]
        groups = train["unit_number"]
        for name, model in make_models().items():
            scores = []
            for fit_idx, val_idx in folds.split(X, y, groups):
                model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
                scores.append(rmse(y.iloc[val_idx], model.predict(X.iloc[val_idx])))
            rows.append(
                {
                    "Model": name,
                    "Window": window,
                    "CV_RMSE_mean": float(np.mean(scores)),
                    "CV_RMSE_std": float(np.std(scores)),
                }
            )
            print(f"  {name:18s} window={window:<2d} CV RMSE {np.mean(scores):6.2f} ± {np.std(scores):.2f}")
    return pd.DataFrame(rows).sort_values("CV_RMSE_mean").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/v2"))
    args = parser.parse_args()

    paths = {
        "train_FD001.txt": args.data / "train/train_FD001.txt",
        "test_FD001.txt": args.data / "test/test_FD001.txt",
        "RUL_FD001.txt": args.data / "rul/RUL_FD001.txt",
    }
    train = add_training_rul(load_cmapss(paths["train_FD001.txt"]), cap=RUL_CAP)
    test = load_cmapss(paths["test_FD001.txt"])
    actual = load_test_rul(paths["RUL_FD001.txt"])
    sensors = informative_sensors(train)
    print(f"Kept {len(sensors)} informative sensors: {', '.join(sensors)}")

    print("Model selection (5-fold GroupKFold on training engines, capped labels):")
    started = time.time()
    cv = cross_validate(train, sensors)
    best = cv.iloc[0]
    name, window = best["Model"], int(best["Window"])
    print(f"Selected: {name}, window={window}")

    train_features = build_features(train, sensors, window)
    columns = feature_columns(train_features)
    model = make_models()[name]
    model.fit(train_features[columns], train["RUL"])

    test_rows = last_cycle_rows(build_features(test, sensors, window))
    predicted = model.predict(test_rows[columns])
    predictions = pd.DataFrame(
        {"unit_number": test_rows.index, "Actual_RUL": actual.loc[test_rows.index].to_numpy(),
         "Predicted_RUL": predicted}
    )
    metrics = pd.DataFrame(
        [
            {
                "Model": name,
                "Window": window,
                "MAE": mean_absolute_error(predictions["Actual_RUL"], predicted),
                "RMSE": rmse(predictions["Actual_RUL"], predicted),
                "R2": r2_score(predictions["Actual_RUL"], predicted),
                "NASA_score": nasa_score(predictions["Actual_RUL"], predicted),
            }
        ]
    )
    print(metrics.round(3).to_string(index=False))

    args.output.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "sensors": sensors,
        "window": window,
        "feature_columns": columns,
        "rul_cap": RUL_CAP,
    }
    joblib.dump(bundle, args.output / "model_bundle.joblib", compress=3)
    cv.to_csv(args.output / "cv_model_comparison.csv", index=False)
    predictions.to_csv(args.output / "fd001_test_predictions.csv", index=False)
    metrics.to_csv(args.output / "final_metrics.csv", index=False)
    metadata = {
        "dataset": "NASA C-MAPSS FD001",
        "selected_model": name,
        "window": window,
        "rul_cap": RUL_CAP,
        "sensors": sensors,
        "cv": "5-fold GroupKFold on 100 training engines",
        "official_test_engines": len(predictions),
        "dataset_sha256": {file: sha256(path) for file, path in paths.items()},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "runtime_seconds": round(time.time() - started, 1),
    }
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved model and results to {args.output}")


if __name__ == "__main__":
    main()
