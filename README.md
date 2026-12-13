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
- [ ] Data layer: cleaning, schema validation, splits, feature engineering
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

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python -m creditrisk.data.download      # fetches + sha256-checks the dataset into data/raw
python scripts/explore_data.py          # writes figures to reports/eda
pytest
```

## License

MIT
