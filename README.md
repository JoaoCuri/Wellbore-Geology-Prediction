# Wellbore Geology Prediction

This notebook was created for the **ROGII Wellbore Geology Prediction** competition on Kaggle.

The objective is to predict **True Vertical Thickness (TVT)** in the unknown sections of horizontal wells by combining geometric extrapolation, geological log matching, trajectory-based features, information from neighboring wells, and machine learning.

## Overview

The solution uses a hybrid modeling strategy:

1. An adaptive geometric baseline extrapolates TVT from the known section of each well.
2. Horizontal wells are matched with reference typewells using robustly normalized geological signals.
3. Continuous matching-confidence features are created to measure the reliability of each match.
4. Trajectory, tortuosity, rolling-log, and spatial features are engineered.
5. Offset-well priors are calculated without data leakage.
6. A LightGBM model predicts the residual relative to the baseline.
7. Group-stratified cross-validation is performed at the well level.
8. Out-of-fold predictions are used to evaluate clipping, blending, and smoothing strategies.
9. The final ensemble generates the Kaggle submission file.

## Dataset

The notebook expects the Kaggle competition files under:

```text
/kaggle/input/competitions/rogii-wellbore-geology-prediction/
├── train/
├── test/
└── sample_submission.csv
```

Each CSV file represents a well. The notebook separates horizontal wells from typewells and processes them according to their available columns and target information.

Dataset sizes observed during the notebook execution:

* Training horizontal-well data: 5,092,255 rows
* Training typewell data: 1,567,045 rows
* Test horizontal-well data: 19,221 rows
* Test typewell data: 5,798 rows
* Final prediction zone: 14,151 rows

## Main Workflow

### 1. Data Loading

All well CSV files are loaded and combined into training and test dataframes. Well identifiers are derived from the source filenames.

### 2. Missing-Value Handling

Missing geological and spatial variables are filled using a hot-deck strategy based on similar observations. The procedure is applied separately to training and test data.

### 3. Adaptive Geometric Baseline

The notebook creates an extrapolation baseline from the known TVT section of each well.

Depending on the amount and stability of the available data, the baseline may use:

* Linear extrapolation
* Quadratic extrapolation
* Curvature control
* Fit-quality diagnostics

This baseline provides a physically interpretable starting point for the final prediction.

### 4. Typewell Matching

Horizontal wells are matched with typewells using geological-log similarity.

The matching procedure includes:

* Robust normalization using median and MAD
* Pointwise geological-log differences
* Local correlation across multiple windows
* Search-radius expansion
* Continuity penalties to reduce unstable jumps
* Direct and carried-forward matches
* Match-confidence scores

The observed intrinsic matching performance in the known TVT region was:

* Coverage: 99.88%
* MAE: 35.56
* RMSE: 43.65
* 90th percentile absolute error: 69.47

### 5. Hybrid Baseline

The geometric baseline and typewell-based estimate are combined using confidence-dependent weights.

Higher-confidence matches receive more influence, while uncertain matches remain closer to the geometric baseline.

### 6. Feature Engineering

The notebook creates more than 100 model features, including:

* Measured-depth features
* Spatial coordinates
* Geological-log values
* Rolling statistics
* Geometric-baseline diagnostics
* Distance from the known section
* Typewell-match differences and confidence
* Well inclination and azimuth
* Three-dimensional trajectory changes
* Multi-window tortuosity features
* Offset-well TVT priors
* Differences between neighboring-well priors and the baseline

### 7. Leakage-Safe Offset-Well Features

Neighboring-well reference features are recalculated inside each cross-validation fold.

Only training wells from the current fold are used to create the offset-well reference for validation wells, reducing the risk of spatial leakage.

### 8. Group-Stratified Cross-Validation

Cross-validation is performed by well, ensuring that rows from the same well never appear in both training and validation sets.

Wells are stratified using characteristics such as:

* Known TVT distribution
* Spatial position
* Azimuth
* Prediction-zone size
* Trajectory properties

### 9. LightGBM Residual Model

A `LGBMRegressor` predicts:

```text
TVT residual = observed TVT - hybrid baseline
```

The final TVT prediction is reconstructed as:

```text
predicted TVT = hybrid baseline + predicted residual
```

Predicting the residual allows the model to focus on correcting the baseline instead of learning the full TVT level from scratch.

## Cross-Validation Results

Mean results across five folds:

| Metric                             |   Value |
| ---------------------------------- | ------: |
| Geometric baseline RMSE            | 2556.74 |
| Hybrid baseline RMSE               | 2079.82 |
| LightGBM model RMSE                |  780.85 |
| Hybrid gain vs. geometric baseline |  18.46% |
| Model gain vs. hybrid baseline     |  66.54% |
| Model gain vs. geometric baseline  |  72.77% |

The global out-of-fold RMSE in the prediction zone was:

```text
1073.86
```

The difference between the mean fold RMSE and global OOF RMSE indicates that a small number of difficult wells produce disproportionately large errors.

## Spatial Validation

An additional spatial block validation was performed by dividing wells according to their centroid coordinates.

Results:

| Scenario                         | Hybrid Baseline RMSE | Model RMSE |   Gain |
| -------------------------------- | -------------------: | ---------: | -----: |
| Train Block A → Validate Block B |              2501.84 |    1199.26 | 52.07% |
| Train Block B → Validate Block A |              1934.21 |     553.38 | 71.39% |

This test helps evaluate whether the model generalizes beyond nearby wells rather than relying only on location memorization.

## Important Features

Some of the most influential features were:

* Linear TVT baseline
* Typewell estimate minus baseline
* Offset-well prior difference from baseline
* Measured depth
* Baseline curvature
* Distance from the known TVT zone
* Distance from the prediction-zone start
* Spatial coordinates
* Baseline slope
* Offset-well TVT prior

The combined share of `X`, `Y`, and `MD` in total feature importance was 13.5%, which motivated the additional spatial validation analysis.

## Prediction Protection and Smoothing

Several out-of-fold post-processing strategies were evaluated:

* Residual clipping
* Fixed blending with the baseline
* Confidence-adaptive blending
* Anchored rolling smoothing

None improved the global OOF RMSE relative to the raw ensemble. Therefore, the final configuration selected:

```text
Protection: raw model prediction
Smoothing window: 1
```

## Output Files

The notebook creates:

```text
submission.csv
submission_protected_unsmoothed.csv
submission_raw.csv
```

The main submission contains:

```text
id,tvt
```

A total of 14,151 predictions are generated, with no missing values.

## Requirements

Main Python libraries:

```text
numpy
pandas
matplotlib
scikit-learn
lightgbm
scipy
```

Install them with:

```bash
pip install numpy pandas matplotlib scikit-learn lightgbm scipy
```

## Running the Notebook

1. Open the notebook in Kaggle.
2. Attach the **ROGII Wellbore Geology Prediction** competition dataset.
3. Confirm that the dataset is available at the expected Kaggle input path.
4. Run all cells in order.
5. Download `submission.csv`.
6. Submit the file to the Kaggle competition.

## Reproducibility Notes

* Cross-validation is grouped by well.
* Offset-well features are recalculated inside each fold.
* The model uses fixed random seeds where applicable.
* The notebook can require several gigabytes of memory because the training dataset contains more than five million rows.
* Full cross-validation may take a significant amount of time depending on the Kaggle runtime configuration.

## Disclaimer

This project was developed specifically for a Kaggle competition. The validation results are based on the provided competition data and validation strategy and may not represent performance on real-world geological datasets without additional testing, calibration, and domain validation.
::: 
