# Loan Default Prediction: The 99.5% Was a Leak — The Honest Number Is 85.57%

Predict whether a loan defaults on 119,384 loans — after removing four leaking columns, including one that is constant for every defaulted row.

## Results

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (3-fold) |
|---|---|---|---|---|---|---|
| XGBoost | 0.8557 | 0.8488 | 0.7592 | 0.7883 | 0.8434 | 0.8544 |
| Gradient Boosting | 0.8533 | 0.8584 | 0.7459 | 0.7786 | 0.8398 | — |
| Random Forest | 0.8493 | 0.8395 | 0.7494 | 0.7781 | 0.8307 | — |
| Decision Tree | 0.7652 | 0.6980 | 0.7036 | 0.7006 | 0.7036 | — |
| Logistic Regression | 0.7600 | 0.7128 | 0.5710 | 0.5658 | 0.6852 | — |

- Test set: **23,876 held-out loans** with **6,253 defaults**: the best model catches **3,480** and misses **2,773** (default recall 0.5565).
- The leak, fixed and verified: `Interest_rate_spread` is constant at 0.441357 for every defaulted row; it, `rate_of_interest`, `Upfront_charges` and the target's text copy `Status_str` were dropped before modelling.
- Credit_Score — the variable that should predict default — correlates **0.003** with it, and the default rate is flat (0.255–0.267) across every credit band. That is the ceiling.
- Final live demo in the notebook: **3/3 CORRECT** on the first three held-out test loans (all non-defaults).

## Data

Loan records in `loan_cleaned.csv` (119,384 rows): borrower, loan, property and target columns. After dropping the four leaking columns, 19 features remain (6 numeric, 13 categorical). The file is **not** shipped in the repository — place it beside the notebook before running. Missing values 0, exact duplicates 0; 119,380 rows after cleaning.

![Test accuracy by model](figures/model-comparison.png)

![Confusion matrix, XGBoost](figures/confusion-matrix.png)

![XGBoost top 15 feature importances](figures/feature-importance.png)

![Default rate by Credit_Score band — flat across every band](figures/default-rate-by-band.png)

## Files

- `38-loan-default-99-5-github.ipynb` — the full analysis, 33 code cells, executed with stored outputs (0 errors).
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's plot outputs: confusion-matrix.png, default-rate-by-band.png, feature-importance.png, model-comparison.png.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn and XGBoost. Place `loan_cleaned.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
