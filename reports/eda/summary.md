# EDA summary (raw data)

- Rows: 30,000, raw features: 23
- Default rate: 22.12% (imbalanced ~3.5:1)
- Missing values: 0
- Duplicate rows (ignoring ID): 35
- Clients with no bills and no payments in 6 months: 795
- Repayment status values seen: [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]

## Undocumented category codes

| column | code: count |
|---|---|
| SEX | - |
| EDUCATION | 5: 280, 6: 51, 0: 14 |
| MARRIAGE | 0: 54 |

## Strongest monotonic association with the target (|Spearman|)

| feature | abs rho |
|---|---|
| PAY_0 | 0.292 |
| PAY_2 | 0.217 |
| PAY_3 | 0.195 |
| PAY_4 | 0.174 |
| LIMIT_BAL | 0.17 |
| PAY_AMT1 | 0.16 |
| PAY_5 | 0.159 |
| PAY_AMT2 | 0.151 |

## Figures

- `class_balance.png`
- `default_rate_by_pay0.png`
- `default_rate_by_categorical.png`
- `limit_and_age.png`
- `spearman_correlation.png`
