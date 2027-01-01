# Crop yield prediction with open-source gradient boosting

Supplementary material for the chapter "Open-Source Gradient Boosting for Crop Yield Prediction and Decision Support in Agricultural Robotics and Automation" (Kumar, S, Pulicken and Pillai, Christ University).

## Data

`smart_crop_recommendation_dataset.csv` is the dataset "Crop Yield Prediction", Version 1, by Arif Miah, listed on Kaggle as `crop-yield.csv`:
https://www.kaggle.com/datasets/miadul/smart-crop-recommendation-dataset

It is redistributed unchanged under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0). The dataset page states that it was prepared from FAO and World Bank sources.
SHA-256: `a43011686f301968b8ec504628900832405688021c30d4eb4d93b1133dcb9c18` (10,000 rows, 20 columns). `analysis.py` writes the checksum of your copy to `results/summary.json`.

## Reproduce

```
pip install -r requirements.txt
python analysis.py smart_crop_recommendation_dataset.csv out     # about 7 minutes; writes out/results and out/model
python figures.py out                                            # writes out/figures
python check_leakage.py smart_crop_recommendation_dataset.csv out/model
python yield_service.py out/model < example_records.jsonl        # prediction service demo
```

All random operations use seed 42.

## Files

| File | Purpose |
|---|---|
| analysis.py | Data audit, split, tuning, final models, test metrics with bootstrap CIs, repeated and grouped validation, ablation, gain/permutation/SHAP importance, prediction intervals, model export, latency |
| figures.py | Figures 1.1 to 1.9 of the chapter |
| yield_service.py | Reads JSON records (one per line) and returns predicted yield, crop-wise 90% interval and top three SHAP contributions |
| check_leakage.py | Confirms the saved model ignores the yield column |
| original_run_check.py | Reproduces the linear regression result of the original (February 2026) analysis from the same data file |
| results/ | All result tables (CSV) and summary.json as reported in the chapter |
| model/ | Exported XGBoost model (JSON), fitted pipeline (joblib), interval half-widths |
| figures/ | Chapter figures (PNG, 300 dpi) |

## Scope

Everything here runs offline on a public benchmark that appears to be simulated. No sensors, controllers or field trials are involved, and the model's associations are not agronomic recommendations.

## Licence

The code is under the MIT License (see LICENSE). The dataset is under the Apache License 2.0 (see DATASET_LICENSE_Apache-2.0.txt).
