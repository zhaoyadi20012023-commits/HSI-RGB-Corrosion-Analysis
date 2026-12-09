# HSI-RGB Corrosion Indicator Prediction

## Overview

This repository provides a machine learning framework for predicting corrosion-related indicators from hyperspectral imaging (HSI) and RGB image features.

The framework establishes quantitative relationships between image-derived features and two corrosion descriptors:

- **PAI:** Protective Ability Index
- **CR:** Corrosion Rate

The implementation supports three input modalities: RGB-only, HSI-only, and HSI+RGB.

## Methodology

The framework includes:

- HSI spectral preprocessing and PLS-based feature extraction.
- RGB color and texture feature extraction.
- VIP-based feature selection.
- Five regression algorithms: PLSR, RBF-SVR, Random Forest, Extra Trees, and Gradient Boosting.
- Nested time-point-grouped cross-validation (5 outer folds × 4 inner folds).
- Time-only and single-feature baseline comparisons.
- SHAP-based feature importance analysis.

All image-based prediction models use imaging-derived features as inputs. Exposure time is used for grouped cross-validation and evaluation, rather than as an explicit predictor.

To prevent information leakage and pseudoreplication, all image observations sharing the same exposure-time reference label are assigned to the same cross-validation group.

## Requirements

Python and the following packages are required:

- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Joblib
- SHAP (optional)

## Usage

1. Prepare the required HSI and RGB feature tables.
2. Set the data directory using the `WEATHERING_STEEL_DATA_ROOT` environment variable, or place the input files in the working directory.
3. Install the required dependencies.
4. Run:

```bash
python corrosion_indicator_prediction_nested_cv.py
```

## Reproducibility

The random seed is fixed at 42. Model evaluation uses nested group-based cross-validation to ensure that observations from the same exposure time are not split across training and testing subsets.

