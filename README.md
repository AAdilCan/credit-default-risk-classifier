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
- [ ] Model zoo + imbalance strategies + CV comparison
- [ ] Optuna tuning, training pipeline, CLI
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

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python -m creditrisk.data.download      # fetches + sha256-checks the dataset into data/raw
python scripts/explore_data.py          # writes figures to reports/eda
python -m creditrisk.data.split         # clean, validate, split -> data/processed/*.parquet
pytest
```

## License

MIT
