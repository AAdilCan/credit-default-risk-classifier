# Credit Default Risk Classifier

Predicting whether a credit card client defaults on next month's payment, using the
[UCI "default of credit card clients"](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
dataset (30,000 Taiwanese clients, April–September 2005).

I'm building this to go past "train XGBoost, report accuracy". The questions I care about:

- How much do class-imbalance strategies (class weights vs. SMOTE vs. nothing) actually matter once the decision threshold is tuned?
- Do gradient-boosted trees beat a well-engineered logistic regression by enough to justify them?
- Are the predicted probabilities calibrated well enough to price risk with?
- What threshold minimises expected cost when a missed default costs 5x a false alarm?
- Does the model treat groups (sex, education, age) differently?

> Work in progress.

## Status

- [x] Scaffold, typed config, checksum-verified download, EDA
- [x] Data layer: cleaning, schema validation, splits, feature engineering
- [x] Model zoo + imbalance strategies + CV comparison
- [x] Optuna tuning, training pipeline, CLI
- [ ] Evaluation: ROC/PR, calibration, cost-aware threshold, bootstrap CIs
- [ ] SHAP explanations + fairness audit
- [ ] Documentation and final results

## First look at the data

From `scripts/explore_data.py` (full summary in [`reports/eda/summary.md`](reports/eda/summary.md)):

- 22.1% of clients default, so the classes are imbalanced roughly 3.5:1.
- `EDUCATION` has codes 0, 5, 6 and `MARRIAGE` has code 0 that the dataset documentation doesn't define (399 rows in total).
- Repayment status `PAY_*` uses -2 and 0, neither documented. They are usually read as "no consumption" and "revolving credit / paid minimum", so they can't be treated as a clean ordinal scale.
- The most recent repayment status (`PAY_0`) is by far the strongest single signal (|Spearman| 0.29).
- Around 2% of bills are negative (overpayment credits), and 795 clients had no bills and no payments for all six months.

![Default rate by repayment status](reports/eda/default_rate_by_pay0.png)

## Data layer

- `creditrisk.data.load` renames columns (`PAY_0` becomes `pay_1` so all six monthly columns share one index), folds the undocumented codes into the documented "other" codes, drops 35 exact duplicate records, and validates the result against a strict pandera schema (`creditrisk.data.schema`). Parsed data is cached as parquet.
- `creditrisk.data.split` makes a stratified 68/12/20 train/val/test split (20,376 / 3,596 / 5,993 rows, default rate 22.1% in each). Train is for CV and tuning, val for calibration and threshold choice, and test is only used once at the end.
- `creditrisk.features.engineering` adds 12 features computed from the six-month history: utilisation, balance growth, how much of the previous bill was paid, delay counts and severity, and whether the latest month is worse than the client's usual.
- `creditrisk.features.preprocess` has two preprocessors. The linear one applies a signed log to money columns, scales, and one-hot encodes categoricals plus `pay_1`. The tree one passes columns through unchanged. Both sit inside the model pipeline, so inference reuses exactly the same transform.

A plain logistic regression on the linear preprocessor already gets 0.795 ROC-AUC on the validation split.

## Model comparison

`creditrisk.models.compare` cross-validates 4 models (logistic regression, random forest, XGBoost, LightGBM) x 3 imbalance strategies (none, class weights, SMOTE) with 5 stratified folds on the train split. All 12 configurations share the same folds, so I compare strategies with per-fold paired differences instead of overlapping error bars. The fold-to-fold AUC std (~0.010) is bigger than most of the effects. Full table: [`reports/cv/cv_summary.md`](reports/cv/cv_summary.md).

| model | strategy | ROC-AUC | Δ AUC vs none (paired) | Brier | cost @ 1/6 | cost, tuned threshold |
|---|---|---|---|---|---|---|
| random_forest | none | 0.7851 | — | 0.1339 | 0.549 | 0.548 |
| xgboost | none | 0.7842 | — | 0.1344 | 0.544 | 0.542 |
| lightgbm | none | 0.7833 | — | 0.1347 | 0.547 | 0.541 |
| logreg | none | 0.7792 | — | 0.1353 | 0.548 | 0.544 |
| xgboost | class_weight | 0.7832 | -0.0011 ± 0.0023 | 0.1733 | 0.659 | 0.540 |
| logreg | class_weight | 0.7801 | +0.0009 ± 0.0010 | 0.1823 | 0.755 | 0.545 |
| lightgbm | smote | 0.7667 | -0.0166 ± 0.0049 | 0.1455 | 0.587 | 0.566 |
| xgboost | smote | 0.7652 | -0.0191 ± 0.0036 | 0.1474 | 0.595 | 0.564 |

Cost is per client with a missed default = 5 and a false alarm = 1. "Approve everyone" costs 1.10 per client, so the best configurations cut expected losses roughly in half.

What I took from it:

- **Class weights don't change ranking, only the probability scale.** AUC moves by about 0.001 either way. Brier gets much worse because the probabilities are inflated, and at the textbook Bayes threshold (1/6) cost goes up by 14–38%. Once the threshold is re-tuned (it moves from ~0.15 to 0.31–0.39), the cost is the same as with no weighting. Weighting is just a threshold shift with extra calibration damage.
- **SMOTE actively hurts the boosted trees** (-0.017 / -0.019 AUC, both more than 4 paired standard deviations) and never helps any model. Interpolating between clients gives fractional repayment-status codes that don't exist in the real data, and the boosters split on exactly those codes.
- **Boosting buys only about +0.005 AUC over a logistic regression with good features.** After threshold tuning the cost difference is about 0.003 per client. It's real but small, and that matters when you weigh it against explainability.

![CV comparison](reports/cv/cv_comparison.png)

For the next step I'm tuning XGBoost and LightGBM with no resampling, and keeping logistic regression as the interpretable baseline. Imbalance gets handled where it belongs: calibration plus a cost-aware threshold chosen on the validation split.

## Tuning

`creditrisk tune` runs 40 Optuna TPE trials per model, minimising 5-fold CV log loss on the train split, with a median pruner that drops weak trials after two folds. I tune on log loss instead of AUC because the probabilities drive a cost decision later, and AUC can't tell a well-scaled model from an overconfident one. Results: [`reports/tuning/`](reports/tuning).

| model | CV log loss, defaults | CV log loss, tuned | trials (pruned) | time | val ROC-AUC | val Brier | val cost @ 1/6 |
|---|---|---|---|---|---|---|---|
| xgboost | 0.4284 | 0.4245 | 40 (15) | 212 s | 0.8001 | 0.1298 | 0.530 |
| lightgbm | 0.4294 | 0.4247 | 40 (5) | 433 s | 0.8015 | 0.1296 | 0.520 |
| logreg | 0.4317 | 0.4316 | 40 (18) | 33 s | 0.7949 | 0.1313 | 0.510 |

Both boosters ended up at slow learning rates with heavy L2 (`reg_lambda` 7–14), which is what you'd expect on a noisy target where the CV std of AUC is about 0.01. Tuning helps them a little, and logistic regression barely moves. On validation, logistic regression has the lowest cost at the untuned Bayes threshold even with about 0.006 less AUC. That's one split of 3,596 clients, so I'm not reading anything into it until the evaluation step adds calibration, a tuned threshold and bootstrap confidence intervals.

Each trained model is saved as a bundle (`creditrisk.train.ModelBundle`) holding the fitted pipeline, its decision threshold and metadata: params, training rows, library versions and the full config. `predict` validates its input against the training schema before scoring.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # installs the `creditrisk` command

creditrisk prepare                        # download (sha256-checked), clean, validate, split
creditrisk compare                        # 4 models x 3 imbalance strategies, 5-fold CV (~75 s on 10 cores)
creditrisk tune --model lightgbm          # Optuna, 40 trials, CV log loss -> reports/tuning/
creditrisk train --model lightgbm         # fits on train with tuned params -> models/lightgbm.joblib
creditrisk evaluate --model lightgbm      # validation split metrics + cost -> reports/eval/
creditrisk predict --model lightgbm --input clients.csv --output scores.csv
pytest
```

`python scripts/explore_data.py` regenerates the EDA figures in `reports/eda`.

`predict` expects the cleaned column names (`limit_bal, sex, education, marriage, age, pay_1..6, bill_amt1..6, pay_amt1..6`, optional `id`). Input is validated against the same pandera schema as training data, so an out-of-range code fails loudly instead of being scored.

## License

MIT
