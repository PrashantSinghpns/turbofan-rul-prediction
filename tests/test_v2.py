"""Checks for the v2 feature engineering, saved model bundle and recorded results."""

import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import add_training_rul, build_features, informative_sensors, last_cycle_rows
from predict_history import predict_engines
from train import nasa_score

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "results/v2"


def tiny_engines() -> pd.DataFrame:
    """Two short engines whose sensor values make rolling results easy to check by hand."""
    return pd.DataFrame(
        {
            "unit_number": [1, 1, 1, 2, 2],
            "time_cycles": [1, 2, 3, 1, 2],
            "sensor_2": [10.0, 20.0, 30.0, 100.0, 200.0],
        }
    )


class FeatureChecks(unittest.TestCase):
    def test_training_rul_counts_down_to_zero_and_is_capped(self):
        frame = tiny_engines()
        uncapped = add_training_rul(frame, cap=None)["RUL"].tolist()
        self.assertEqual(uncapped, [2, 1, 0, 1, 0])
        capped = add_training_rul(frame, cap=1)["RUL"].tolist()
        self.assertEqual(capped, [1, 1, 0, 1, 0])

    def test_rolling_features_stay_within_each_engine(self):
        features = build_features(tiny_engines(), ["sensor_2"], window=2)
        # Engine 2's first row must not average in engine 1's last reading.
        self.assertEqual(features["sensor_2_mean"].tolist(), [10.0, 15.0, 25.0, 100.0, 150.0])
        self.assertEqual(features.loc[3, "sensor_2_std"], 0.0)

    def test_rolling_features_only_look_backwards(self):
        frame = tiny_engines()
        before = build_features(frame, ["sensor_2"], window=3)
        frame.loc[2, "sensor_2"] = 999.0  # change engine 1's last reading
        after = build_features(frame, ["sensor_2"], window=3)
        pd.testing.assert_frame_equal(before.iloc[:2], after.iloc[:2])

    def test_row_order_of_input_does_not_matter(self):
        frame = tiny_engines()
        shuffled = frame.sample(frac=1, random_state=0)
        a = build_features(frame, ["sensor_2"], window=2)
        b = build_features(shuffled, ["sensor_2"], window=2).loc[a.index]
        pd.testing.assert_frame_equal(a, b)

    def test_window_one_adds_no_rolling_columns(self):
        features = build_features(tiny_engines(), ["sensor_2"], window=1)
        self.assertEqual(list(features.columns), ["unit_number", "time_cycles", "sensor_2"])

    def test_flat_sensors_are_dropped(self):
        frame = tiny_engines().assign(sensor_1=518.67)
        self.assertEqual(informative_sensors(frame.assign(**{f"sensor_{i}": 1.0 for i in range(3, 22)})),
                         ["sensor_2"])

    def test_last_cycle_rows_picks_final_cycle_per_engine(self):
        rows = last_cycle_rows(build_features(tiny_engines(), ["sensor_2"], window=1))
        self.assertEqual(rows["time_cycles"].tolist(), [3, 2])
        self.assertEqual(rows.index.tolist(), [1, 2])

    def test_nasa_score_penalises_late_predictions_more(self):
        early = nasa_score([50], [40])  # predicted 10 cycles too early
        late = nasa_score([50], [60])   # predicted 10 cycles too late
        self.assertGreater(late, early)
        self.assertEqual(nasa_score([50], [50]), 0.0)


class ModelBundleChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(V2 / "model_bundle.joblib")
        cls.history = pd.read_csv(ROOT / "examples/history_input.csv")

    def test_saved_bundle_reproduces_recorded_example_predictions(self):
        expected = pd.read_csv(ROOT / "examples/history_expected_predictions.csv")
        actual = predict_engines(self.history, self.bundle)
        np.testing.assert_allclose(actual["Predicted_RUL"], expected["Predicted_RUL"], rtol=1e-9)

    def test_example_predictions_match_full_test_run(self):
        published = pd.read_csv(V2 / "fd001_test_predictions.csv").set_index("unit_number")
        actual = predict_engines(self.history, self.bundle).set_index("unit_number")
        np.testing.assert_allclose(actual["Predicted_RUL"], published.loc[actual.index, "Predicted_RUL"])

    def test_missing_sensor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            predict_engines(self.history.drop(columns="sensor_11"), self.bundle)

    def test_missing_value_is_rejected(self):
        broken = self.history.copy()
        broken.loc[0, "sensor_11"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite numeric"):
            predict_engines(broken, self.bundle)

    def test_duplicate_cycles_are_rejected(self):
        doubled = pd.concat([self.history, self.history.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "appear once"):
            predict_engines(doubled, self.bundle)

    def test_recorded_metrics_match_published_predictions(self):
        predictions = pd.read_csv(V2 / "fd001_test_predictions.csv")
        metrics = pd.read_csv(V2 / "final_metrics.csv").iloc[0]
        self.assertEqual(len(predictions), 100)
        self.assertTrue(predictions["unit_number"].is_unique)
        actual, predicted = predictions["Actual_RUL"], predictions["Predicted_RUL"]
        self.assertAlmostEqual(mean_absolute_error(actual, predicted), metrics["MAE"], places=8)
        self.assertAlmostEqual(np.sqrt(mean_squared_error(actual, predicted)), metrics["RMSE"], places=8)
        self.assertAlmostEqual(r2_score(actual, predicted), metrics["R2"], places=8)
        self.assertAlmostEqual(nasa_score(actual, predicted), metrics["NASA_score"], places=6)

    def test_selected_model_is_the_best_cross_validated_candidate(self):
        cv = pd.read_csv(V2 / "cv_model_comparison.csv")
        metadata = json.loads((V2 / "run_metadata.json").read_text())
        best = cv.sort_values("CV_RMSE_mean").iloc[0]
        self.assertEqual(metadata["selected_model"], best["Model"])
        self.assertEqual(metadata["window"], int(best["Window"]))
        self.assertEqual(self.bundle["window"], metadata["window"])


if __name__ == "__main__":
    unittest.main()
