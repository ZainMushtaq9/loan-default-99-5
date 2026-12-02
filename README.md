# Loan Default Prediction — Loan Default Dataset

Loan default classification on 119,384 loans, with a leakage check that
changes the headline: two columns carry the answer for every defaulted loan,
so the honest verified number comes from a clean run without them.

- **Dataset:** Loan Default, ML-ready loan file — 119,384 rows, 24 columns, target `Status` (0 = non-default, 88,118; 1 = default, 31,266)
- **Notebook:** `loan-default-99-5.ipynb` (45 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`

## Verified results (clean run, test n = 23,877)

The two leaking columns are `Upfront_charges` and `rate_of_interest`: every
one of the 31,266 defaulted loans has exactly the same value of each
(`Upfront_charges` = 2598.735, `rate_of_interest` = 4.043794, standard
deviation 0.0), while non-default loans spread across 45,684 and 74 distinct
values. With those columns in, Random Forest scores 0.9942 on the test set —
but that number measures the leak, not the loan. Without them, the verified
results are:

| Model | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost (clean)** | **0.8401** | 0.8595 | 0.4589 | 0.5984 | 0.8163 |
| Random Forest (clean) | 0.8048 | 0.6729 | 0.4831 | 0.5624 | 0.7783 |
| Decision Tree (clean) | 0.7447 | 0.5080 | 0.5341 | 0.5207 | 0.6785 |
| Majority-class baseline | 0.7354 | — | — | — | — |

Clean XGBoost gets 20,058 of 23,877 test loans right (0.8401), beating the
majority baseline (0.7354) by 10.5 points. It is very good at spotting
non-defaults (recall 0.9737) and catches only 45.89% of defaults — the
per-class table is in `REPORT.md` §5. The 99.5% figure in the baseline's
title does not hold once the leaking columns are removed.

With the leaking columns kept in (for comparison only, same 80/20 split,
seed 42): Random Forest 0.9942, XGBoost 0.9941, Decision Tree 0.9865,
Logistic Regression 0.8276, SVM 0.8963, KNN 0.8458 (SVM and KNN trained on a
stratified 20,000-row subsample of the training set).

**What the data says:** income is the strongest genuine signal — default
rate 37.57% for income under 3,000 vs 18.78% above 9,000; LTV above 100
defaults at 84.26% vs 20.12% for LTV 60–75; loans under 100k default at
39.83% vs 16.69% above 500k; lump-sum-payment loans default at 78.49% vs
24.89% without. Credit score bands barely differ (25.75%–31.25%), and the
two leaking columns together carry 96.25% of a full-feature tree's
importance (Upfront 0.7098, rate 0.2527).

## Graphs

![Target balance](outputs/figures/eda04_target_balance.png)
![Upfront charges and rate by target — the leak](outputs/figures/eda11_upfront_by_target.png)
![Confusion matrix, clean run](outputs/figures/confusion_matrix_clean.png)
![ROC curves, clean run](outputs/figures/roc_curves_clean.png)
![Model comparison, clean run](outputs/figures/model_comparison_clean.png)
![Feature importance, full features](outputs/figures/feature_importance.png)

## What's inside

- `loan-default-99-5.ipynb` — clean notebook: 45 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), leakage check, six-model comparison, seven-feature models, grid search, and a clean re-run without the two leaking columns
- `data/loan_cleaned.csv` — dataset (119,384 rows)
- `outputs/figures/` — 30 PNG charts
- `outputs/tables/` — 31 CSV tables (model comparisons, tuning results, classification reports, dataset summary, …)

## How to run

```bash
cd 38-loan-default-99-5
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
loan-default-99-5.ipynb \
--output loan-default-99-5.ipynb \
--ExecutePreprocessor.timeout=1800
```

Runs in about 15 minutes and regenerates `outputs/figures/` and `outputs/tables/`.
