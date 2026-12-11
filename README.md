# Turbofan Remaining Useful Life Prediction

[![Project checks](https://github.com/PrashantSinghpns/turbofan-rul-prediction/actions/workflows/checks.yml/badge.svg)](https://github.com/PrashantSinghpns/turbofan-rul-prediction/actions/workflows/checks.yml)

Predict **Remaining Useful Life (RUL)** in operating cycles from turbofan sensor readings using NASA C-MAPSS FD001. This project compares classical regression models, separates engine trajectories during validation, and exports a complete preprocessing/model pipeline for repeatable inference.

**Current model (v2):** a Random Forest trained on labels capped at 125 cycles reaches **RMSE 18.25 cycles, MAE 13.50 and R² 0.807** on the 100 official FD001 test engines, down from RMSE 31.25 (R² 0.434) in the original linear baseline (v1). Both versions and their artifacts are kept in this repository; see [Version 2](#version-2-capped-rul-labels).

## Problem and objective

An engine's sensor readings change as it degrades. The objective is to estimate how many operating cycles remain before failure using its current cycle, operating settings and sensor measurements.

This is a regression task. MAE and RMSE are measured in **cycles**; R² is a fit statistic, not a classification accuracy percentage.

## Dataset

Source: [NASA Prognostics Center of Excellence — Turbofan Engine Degradation Simulation](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).

This notebook evaluates **FD001 only**. The NASA dataset describes this subset as one operating condition and one fault mode, high-pressure-compressor degradation. Other C-MAPSS subsets are outside this project's reported results.

| Item | This run |
|---|---:|
| Training trajectories | 100 engines |
| Training records | 20,631 rows |
| Validation split | 80 training engines / 20 validation engines |
| Official test trajectories | 100 engines |
| Source schema | Engine ID, cycle, 3 operating settings, 21 sensors |
| Candidate predictors | 25; engine ID is excluded |

Training trajectories run to failure. Their labels are `RUL = final training cycle - current cycle`, without a cap. Official test trajectories stop before failure; their final observed rows are evaluated against `RUL_FD001.txt` in engine-number order. Test RUL is **not** calculated from the last observed test cycle.

The full source dataset is not bundled. [Data setup](data/README.md) explains the three files needed to reproduce the experiment. Three endpoint feature rows are included only as an inference example, with their expected predictions in `examples/expected_predictions.csv`.

## ML workflow (v1)

1. Load and name the 26 source columns; inspect missing values and duplicate engine/cycle records.
2. Explore engine lifetimes and an example sensor trajectory.
3. Create training RUL labels and exclude the engine identifier from predictors.
4. Split with `GroupShuffleSplit(test_size=0.2, random_state=42)` so no engine occurs in both partitions.
5. Fit constant-column removal inside each model pipeline; apply `StandardScaler` to linear models only.
6. Compare Linear Regression, Ridge and Random Forest on validation RMSE.
7. Tune Ridge's alpha with five-fold `GroupKFold` on training engines. Filtering and scaling are refitted within each fold.
8. Compare tuned Ridge with the baselines, freeze the selected candidate, then refit on all FD001 training data.
9. Evaluate one final observed record per official test engine; inspect large errors and export the matching artifacts.

The validation set is used for model selection. The official test data was already explored during development, so these results are a reproducible public benchmark, not new independent external validation.

## v1 baseline: models and measured results

Models tested: **Linear Regression**, **Ridge Regression**, and **Random Forest Regressor** with 100 trees. Ridge tuning tested alpha values `0.001, 0.01, 0.1, 1, 10, 100`; grouped CV selected **100** for that candidate.

**Linear Regression** achieved the lowest validation RMSE among the compared candidates and was selected for the final refit. The complete validation table is in [results/validation_model_comparison.csv](results/validation_model_comparison.csv).

| Official FD001 endpoint metric | Value |
|---|---:|
| MAE | 25.975 cycles |
| RMSE | 31.250 cycles |
| R² | 0.434 |

These values were reproduced by running the cleaned notebook end to end on 7 October 2026. Unrounded values, engine-level predictions and data fingerprints are included under `results/`.

![Actual versus predicted remaining useful life for the 100 official FD001 test engines](assets/actual_vs_predicted.png)

Positive prediction error means overestimating remaining life, potentially delaying maintenance. Predictions are evaluated without clipping. Validation scores pool all observed cycle rows, whereas official test scores use only engine endpoints; the two scores should not be treated as the same evaluation population.

## Version 2: capped RUL labels

The v1 model was trained on raw RUL labels. Early in an engine's life the sensors show no measurable wear, so a reading 300 cycles before failure looks the same as one 150 cycles before. Asking a model to tell those apart adds error everywhere. v2 uses the common **piecewise-linear target** for C-MAPSS: training labels are capped at **125 cycles**, so the model only has to learn the degradation phase. The official test labels are **not** capped; v2 is scored on exactly the same 100 endpoint labels as v1.

What changed, in [`features.py`](features.py) and [`train.py`](train.py):

1. Training RUL is capped at 125 cycles.
2. Flat sensors are removed using the training data only (12 informative sensors kept).
3. Optional rolling-window features: the mean and standard deviation of each sensor over the engine's last *w* cycles. Windows only look backwards and never cross engines (both are unit-tested).
4. Model selection uses **5-fold GroupKFold on all 100 training engines**, so no engine appears in both the fitting and validation folds. The official test set is used once, after selection.

### Model selection (capped training labels)

| Model | Rolling window | CV RMSE (cycles) |
|---|---|---:|
| Random Forest | none | 16.59 ± 0.71 |
| Gradient Boosting | none | 16.62 ± 0.71 |
| Random Forest | 10 cycles | 16.71 ± 0.63 |
| Gradient Boosting | 10 cycles | 16.94 ± 0.66 |
| Linear Regression | none | 20.15 ± 1.35 |
| Linear Regression | 10 cycles | 20.17 ± 1.34 |

Rolling windows did not improve cross-validated error for these models, so the selected model uses the current cycle's readings only. The window code stays in the repository because it was part of the tested search.

### Official FD001 test results

| Version | Model | Labels | MAE | RMSE | R² | NASA score |
|---|---|---|---:|---:|---:|---:|
| v1 | Linear Regression | uncapped | 25.98 | 31.25 | 0.434 | not computed |
| **v2** | **Random Forest** | **capped at 125** | **13.50** | **18.25** | **0.807** | **582** |

The NASA score is the PHM08 scoring function, which penalises late predictions (overestimating remaining life) more than early ones. Lower is better.

![Actual versus predicted RUL for v1 and v2 on the 100 official FD001 test engines](assets/v1_vs_v2_actual_vs_predicted.png)

Capping means the model never predicts much above 125 cycles. For engines far from failure it reports "healthy, about 125 or more cycles left" rather than an exact number, which is visible at the top right of the v2 plot. For maintenance planning the important region is the last 50 to 100 cycles, where errors are smallest.

### Run v2

```powershell
.\.venv\Scripts\python predict_history.py --input examples/history_input.csv --output results/history_predictions.csv  # Predict from engine histories.
.\.venv\Scripts\python train.py --data data --output results/v2  # Retrain and re-evaluate (needs the NASA files in data/).
```

`predict_history.py` takes one row per engine cycle and predicts at each engine's last observed cycle. `examples/history_input.csv` holds the last 10 cycles of test engines 1 to 3, and `examples/history_expected_predictions.csv` holds the matching outputs. Training takes under a minute on a laptop CPU. Exact metrics, the cross-validation table, engine-level predictions, data fingerprints and package versions are saved under `results/v2/`.

## Repository structure

```text
turbofan-rul-prediction/
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── predict.py              # v1 inference (single feature rows)
├── predict_history.py      # v2 inference (engine histories)
├── features.py             # v2 loading, RUL cap and rolling features
├── train.py                # v2 training and evaluation
├── notebooks/
│   └── 01_data_understanding.ipynb
├── data/
│   └── README.md
├── results/
│   ├── final_model_pipeline.joblib
│   ├── final_metrics.csv
│   ├── fd001_test_predictions.csv
│   ├── validation_model_comparison.csv
│   ├── run_metadata.json
│   └── v2/                 # v2 model bundle, CV table, predictions, metrics
├── examples/
│   ├── input_features.csv
│   ├── expected_predictions.csv
│   ├── history_input.csv
│   └── history_expected_predictions.csv
├── assets/
│   ├── actual_vs_predicted.png
│   └── v1_vs_v2_actual_vs_predicted.png
├── tests/
│   ├── test_project.py
│   └── test_v2.py
└── .github/workflows/checks.yml
```

## Run the project

The included model was generated using **Python 3.14.6** and the versions pinned in `requirements.txt`. Use Python 3.14 with those dependencies to load it. The model is stored as a single fitted pipeline, so filtering and scaling are applied consistently at prediction time.

From Windows PowerShell:

```powershell
git clone https://github.com/PrashantSinghpns/turbofan-rul-prediction.git  # Download the project.
cd turbofan-rul-prediction  # Enter its root folder.
python -m venv .venv  # Create an isolated environment.
.\.venv\Scripts\python -m pip install -r requirements.txt  # Install the inference dependencies.
.\.venv\Scripts\python predict.py --input examples/input_features.csv --output results/example_predictions.csv  # Run the included example.
```

On Linux/macOS, use `.venv/bin/python` instead of `.venv\Scripts\python`.

The input CSV must contain the 25 candidate feature columns shown in `examples/input_features.csv`. Extra columns such as `unit_number` are preserved in the output but excluded from model inputs. The CLI rejects missing features and non-finite values. Only load trusted joblib artifacts.

### Reproduce training and evaluation

1. Obtain the NASA data and place the three FD001 files as described in `data/README.md`.
2. Install the notebook dependencies and start Jupyter from the repository root:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt  # Install Jupyter and plotting tools.
.\.venv\Scripts\python -m jupyterlab  # Open the notebook interface.
```

Open `notebooks/01_data_understanding.ipynb` and run all cells. It contains 13 concise steps with only important comments. To export a new run, set `SAVE_RESULTS = True` in the final code cell; exports go to `results/cleaned_fd001_run/`. The included benchmark bundle remains intact.

### Checks

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v  # Check artifact inference, metrics and notebook syntax.
```

GitHub Actions runs these 21 dataset-free checks on Linux with Python 3.14: v1 and v2 inference, recorded metrics, feature engineering (per-engine windows, no look-ahead, RUL capping) and notebook syntax. It does not rerun model training or establish real-engine performance.

## Limitations and next work

- v2 reaches RMSE 18.25 cycles on FD001. Published deep-learning results on this subset are typically lower (roughly 12 to 16), so there is room for sequence models such as 1D-CNNs or LSTMs over sensor windows.
- Results cover FD001 only: one operating condition and one fault mode. FD002 to FD004 add operating regimes and a second fault mode and would need regime normalisation.
- The official test set was explored during v1 development, so these are reproducible public-benchmark numbers, not fresh external validation.
- No uncertainty estimates, field deployment or safety-critical maintenance validation are claimed.

## Dataset citation

A. Saxena and K. Goebel (2008), *Turbofan Engine Degradation Simulation Data Set*, NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.

Project author: **Prashant Singh**.
