# Freight Rate Prediction

LightGBM model that predicts the posted rate of a truckload from lane, distance, equipment, weight, date and market signals.
See `reports/Freight_Rate_Report.pdf` for the full write-up: validation design, data quality and the December chart.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Python 3.10+ is required.

## Run

```bash
python train.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python analysis.py
```

`train.py` does the following:

1. Runs a rolling-origin temporal cross-validation for five models and writes `reports/cv_results.csv`.
2. Trains the final model on all of `data/train_test.csv`.
3. Writes `validation_predictions.csv` (`load_id,predicted_rate`, 12,000 rows, template order).
4. Fills the `predicted_rate` column of `data/december_chart_inputs.csv` in place.
5. Writes `reports/feature_importance.csv` and `reports/run_summary.json`.

`python train.py --skip-cv` skips the cross-validation, so the final fit takes about 30 seconds.
`score.py` is the provided scorer. It validates both files and draws `scorer_results/candidate_december.png`.
`analysis.py` draws the exploratory figures used in the report into `reports/figures/`.

## Layout

```
freight_rate/
  data.py       loading, cleaning (negative weights, missing market index), daily market index
  features.py   model features, quarter-end calendar, hierarchical location encoder
  geo.py        city to state to census division lookup used as a fallback for unseen cities
  model.py      RatePipeline (outlier screening, out-of-fold encodings, LightGBM ensemble), RPM baseline
  metrics.py    MAE, RMSE, MAPE and metrics on non-corrupted labels
train.py        cross-validation, final training, prediction files
analysis.py     exploratory figures
score.py        provided scorer
```

## Approach in short

- Target: `log(posted_rate)`, L1 objective, so the model predicts the median rate and is not pulled by corrupted labels.
- Validation: the final set is November and December 2025, after the training period. Folds are therefore time based: train before July and test July to August, then train before September and test September to October. No random split.
- Data quality: 292 negative weights (sign flipped), 300 missing weights (left as missing for LightGBM), 374 missing market index values (filled with that day's mean market index), 677 labels (1.4%) that sit 0.2x to 5x away from the expected rate. They are screened out with out-of-fold residuals before the final fit.
- Features: log distance, equipment, weight, market index, quote signal, quarter, days to quarter end, and out-of-fold target encodings of pickup city, delivery city and lane. City encodings back off to state and census division, which covers the 8 cities that appear only in the validation set.
- Final model: average of 6 LightGBM models, two interaction structures times three seeds.

## Results (temporal CV, mean of two holdouts)

| Model | MAE, $ | MAPE | Median APE | MAPE on clean labels |
|---|---|---|---|---|
| RPM baseline (median rate per mile by equipment and distance decile) | 134.8 | 6.11% | 3.19% | 3.74% |
| LightGBM, load features | 129.8 | 5.78% | 2.56% | 3.47% |
| + calendar features | 111.9 | 5.07% | 1.99% | 2.72% |
| + location encodings (final) | 101.3 | 4.49% | 1.74% | 2.13% |

About 1.4% of labels are corrupted by a large multiplicative factor. They cannot be predicted from the features and dominate RMSE, so the report also shows MAPE on the rows whose label is within a factor of 1.5 of the prediction.
