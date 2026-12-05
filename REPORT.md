# Loan Default Prediction: The 99.5% Was a Leak — The Honest Number Is 85.57%

## 1. Title

Loan Default Prediction: The 99.5% Was a Leak — The Honest Number Is 85.57%

## 2. Abstract

This project predicts whether a loan defaults, on 119,384 loans with 22 features plus a target and its text copy. The headline finding is not a model but a leak: the column `Interest_rate_spread` is constant at 0.441357 for every single defaulted row, and two related columns (`rate_of_interest`, `Upfront_charges`) plus the target's own text copy (`Status_str`) leak the same way. With those four columns removed, five models are trained on a stratified 80/20 split (95,504 train / 23,876 test).

XGBoost is best: test accuracy **0.8557**, macro precision 0.8488, macro recall 0.7592, macro F1 0.7883, ROC-AUC 0.8434, with 3-fold cross-validation accuracy **0.8544**. Gradient Boosting reaches 0.8533 and Random Forest 0.8493; Logistic Regression manages only 0.7600. The honest ceiling is set by the data, not the models: Credit_Score — the variable that should predict default — correlates 0.003 with it, its mean is 699.59 for non-defaults against 700.44 for defaults, and the default rate is flat (0.255–0.267) across every credit band. Of 6,253 defaults in the test set the best model catches 3,480 and misses 2,773. The final three-sample demo scores 3/3. The data file is not shipped in the repository.

## 3. Gap

The gap this notebook closes is a leakage hole that made the original problem look solved. Before cleaning, the file contains a column that is a perfect giveaway: `Interest_rate_spread` equals exactly 0.441357 for every defaulted row. Any model given that column can identify defaults by checking one value, and the title's old 99.5% comes from exactly that kind of shortcut. Three more columns leak alongside it — `rate_of_interest` and `Upfront_charges` are priced from the same post-decision information, and `Status_str` is a literal text copy of the target.

What was missing was the clean rerun: drop all four columns, retrain, and report what the remaining honest features can actually do. The answer is 0.8557, not 99.5% — and the second gap the clean run exposes is worse: after the leak is gone, the single most important lending variable, Credit_Score, carries no signal at all. A model that cannot use credit score is a model working with one hand tied, and no algorithm in this notebook unties it.

## 4. Innovation

The innovation is the leak audit and the discipline of the clean rerun:

- **Leak found by inspection, not by suspicion.** The notebook checks the leaking column's values per class and prints the evidence: `Interest_rate_spread` is constant 0.441357 for every defaulted row. That is not a correlation or a hunch; it is a constant, and a constant that separates the classes is a label in disguise.
- **Four columns dropped, not one.** `Status_str` (the target as text), `rate_of_interest`, `Upfront_charges` and `Interest_rate_spread` are all removed in one cleaning step, with the reason printed in the notebook. The row count barely moves (119,384 → 119,380), so the fix is in the columns, not the rows.
- **The clean number is the headline.** The report leads with XGBoost's 0.8557 and states the leaked 99.5% only as the thing that was removed. No leaked number appears in any results table.
- **Ceiling evidence, not just a score.** The report shows why 0.8557 is a ceiling: Credit_Score's correlation with default is 0.003, its class means differ by less than one point, and every credit band defaults at 0.255–0.267. The honest conclusion is that this file's features cap out near 0.86, and saying so is the point.

## 5. Methodology

1. **Load** `loan_cleaned.csv` (119,384 rows × 24 columns): Gender, approv_in_adv, open_credit, business_or_commercial, loan_amount, rate_of_interest, Interest_rate_spread, Upfront_charges, term, Neg_ammortization, interest_only, lump_sum_payment, property_value, occupancy_type, Secured_by, total_units, income, Credit_Score, age, LTV, Region, Security_Type, Status (target), Status_str (text copy of the target).
2. **Explore**: dtypes, missing values (0 in every column), exact duplicates (0), descriptive statistics, target balance (no-default 88,118 / 73.81%, default 31,266 / 26.19%), default rates by Gender, Region, term, occupancy type, Secured_by and open_credit, and correlations with default.
3. **Leak check and clean**: verify `Interest_rate_spread` is constant 0.441357 for every defaulted row; drop `Status_str`, `rate_of_interest`, `Upfront_charges` and `Interest_rate_spread`. Rows before cleaning 119,384, after cleaning 119,380; missing values after cleaning 0; exact duplicates after cleaning 0. Status after cleaning: no-default 88,114, default 31,266.
4. **Split**: stratified 80/20 split, `random_state=42`: train 95,504 rows, test 23,876 rows; target rate 0.2619 in both.
5. **Preprocess**: 6 numeric columns (loan_amount, term, property_value, income, Credit_Score, LTV) with median imputation and standard scaling; 13 categorical columns with most-frequent imputation and one-hot encoding (`handle_unknown="ignore"`). All preprocessing is fitted on train only, inside each pipeline.
6. **Train** five models, all `random_state=42`: Logistic Regression (max_iter 1,000); Decision Tree; Random Forest (100 trees); XGBoost (log-loss objective); Gradient Boosting.
7. **Validate** with 3-fold stratified cross-validation for the best model (XGBoost): folds 0.8526, 0.8539, 0.8568; mean 0.8544, std 0.0017.
8. **Evaluate** on the 23,876 held-out test rows: accuracy, macro precision, recall, F1 and ROC-AUC per model, classification report and confusion matrix for the best model, XGBoost feature importance (top 15), train-vs-test accuracy gap for the best model, majority-class dummy baseline, defaults caught/missed counts, and default rate by loan-amount band. All metrics are saved to `results_summary.csv`.

## 6. Dataset

Loan records with borrower, loan and property fields and a default flag. The file is **not** shipped in the repository; the notebook loads the local file `loan_cleaned.csv` placed beside it.

| Item | Value |
|---|---|
| File | `loan_cleaned.csv` (119,384 rows × 24 columns) |
| Target | Status (0 = no default, 1 = default) |
| No-default | 88,118 (73.81%) |
| Default | 31,266 (26.19%) |
| Features after cleaning | 19 (6 numeric, 13 categorical) |
| Columns dropped as leaking | Status_str, rate_of_interest, Upfront_charges, Interest_rate_spread |
| Missing values | 0 |
| Exact duplicate rows | 0 |
| Rows after cleaning | 119,380 |
| Majority-class baseline accuracy | 0.7381 |
| Train / test rows | 95,504 / 23,876 (defaults 6,253 in test) |

Default rates vary by group but no group separates cleanly. By Gender: Female 0.2657, Joint 0.2017, Male 0.2762, Sex Not Available 0.3055. By Region: North 0.2384, North-East 0.3346, central 0.3036, south 0.2827. By occupancy: Investment Residential 0.3928, Primary Residential 0.2562, Secondary Residential 0.2913. Land-secured loans default at 1.0000 and open-credit loans at 0.8286, but both groups are tiny. Strongest correlations with default are all weak: income −0.157, property_value −0.105, loan_amount −0.101, term −0.011, Credit_Score 0.003, LTV 0.003.

![Default rate by Credit_Score band — flat across every band](figures/default-rate-by-band.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the decimals shown.

### Model comparison (test set, n = 23,876)

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (3-fold) |
|---|---|---|---|---|---|---|
| XGBoost | 0.8557 | 0.8488 | 0.7592 | 0.7883 | 0.8434 | 0.8544 |
| Gradient Boosting | 0.8533 | 0.8584 | 0.7459 | 0.7786 | 0.8398 | — |
| Random Forest | 0.8493 | 0.8395 | 0.7494 | 0.7781 | 0.8307 | — |
| Decision Tree | 0.7652 | 0.6980 | 0.7036 | 0.7006 | 0.7036 | — |
| Logistic Regression | 0.7600 | 0.7128 | 0.5710 | 0.5658 | 0.6852 | — |

Best model by test accuracy: **XGBoost (0.8557)**. The three tree ensembles cluster at 0.849–0.856 while the linear model and the single tree sit at 0.76–0.77 — a 9-point gap that says the signal in this file is non-linear. The majority-class dummy scores 0.7381, so the best model adds 11.76 points over guessing "no default" for everyone.

![Test accuracy by model](figures/model-comparison.png)

### Classification report — XGBoost, test set (n = 23,876)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| no default (0) | 0.8594 | 0.9619 | 0.9078 | 17,623 |
| default (1) | 0.8382 | 0.5565 | 0.6689 | 6,253 |
| **Accuracy** | | | **0.8557** | **23,876** |
| Macro avg | 0.8488 | 0.7592 | 0.7883 | 23,876 |
| Weighted avg | 0.8538 | 0.8557 | 0.8452 | 23,876 |

Confusion matrix (rows true, columns predicted): no-default correctly identified 16,951, no-default misflagged 672; defaults missed 2,773, defaults caught 3,480. In operational terms: **6,253 defaults in test, 3,480 caught, 2,773 missed.** Default recall is only 0.5565 — the model misses 44.35% of the defaults it exists to catch, while its default precision (0.8382) is comparatively strong.

![Confusion matrix, XGBoost](figures/confusion-matrix.png)

### Feature importance (XGBoost, top 15)

| Feature | Importance |
|---|---|
| property_value | 0.2543 |
| LTV | 0.1640 |
| income | 0.1460 |
| Credit_Score | 0.1189 |
| loan_amount | 0.1044 |
| term | 0.0226 |
| lump_sum_payment_not_lpsm | 0.0161 |
| lump_sum_payment_lpsm | 0.0160 |
| Neg_ammortization_not_neg | 0.0133 |
| Neg_ammortization_neg_amm | 0.0111 |
| age_45-54 | 0.0090 |
| age_55-64 | 0.0089 |
| age_35-44 | 0.0076 |
| age_65-74 | 0.0076 |
| Gender_Male | 0.0075 |

Property value, LTV, income, Credit_Score and loan amount carry the model; everything else is under 0.023. Note the tension: Credit_Score ranks fourth in importance (0.1189) while its raw correlation with default is 0.003 and its class means are 699.59 vs 700.44 — the trees use it in interaction with other features, not as a standalone signal. Default rate by loan-amount band falls as loans get larger: under 100k 0.3983, 100–300k 0.2815, 300–500k 0.2476, 500k–1M 0.1669.

![XGBoost top 15 feature importances](figures/feature-importance.png)

## 8. Validation

- **Cross-validation:** 3-fold stratified CV for XGBoost only: folds 0.8526, 0.8539, 0.8568; mean 0.8544, std 0.0017; test 0.8557. CV and test agree within 0.0013, so the test score is not a lucky split. Gradient Boosting, Random Forest, Decision Tree and Logistic Regression have no CV scores.
- **Train/test gap:** XGBoost train accuracy (sample) 0.8716, test 0.8557, gap 0.0159. The notebook's verdict is "fit looks balanced".
- **Overfit / underfit verdict:** neither. The gap is small (0.0159), CV matches test, and the model is not memorising — it is hitting the ceiling of what these features contain. Logistic Regression underfits relative to the trees (0.7600 vs 0.8557), which is a model-capacity statement, not overfitting.
- **The leak, verified fixed:** `Interest_rate_spread` appears in the notebook only in the drop line — it is never a model input. The clean XGBoost score of 0.8557 is measured without it, without `rate_of_interest`, without `Upfront_charges` and without the target's text copy. Any higher number quoted for this file from before the fix was measured with the leak in place.
- **Honest reading of 0.8557:** the score is real under the stated protocol, and its limits are the features. Credit_Score correlates 0.003 with default, the default rate is 0.255–0.267 in every credit band, and the best default recall is 0.5565. The model is useful as a ranking tool and weak as a default detector; 2,773 of 6,253 test defaults slip through.
- **Data quality:** 0 missing values, 0 exact duplicate rows; cleaning removed 4 rows (duplicates exposed by dropping the leaking columns).

## 9. Final prediction demo

The last notebook cell runs the best model (XGBoost, test accuracy 0.8557) live on the first three held-out test loans, taken in order, with the true label next to each prediction:

| Row | Predicted | True | Verdict |
|---|---|---|---|
| 1 | 0 (no default) | 0 (no default) | CORRECT |
| 2 | 0 (no default) | 0 (no default) | CORRECT |
| 3 | 0 (no default) | 0 (no default) | CORRECT |

**Correct: 3 / 3.** (The first three test rows are all non-defaults, so this demo checks the model on ordinary loans only — it says nothing about default detection. The default numbers in Section 7 are the evidence.)

## 10. Future plan

1. **Cross-validate all models:** only XGBoost has CV scores; run 3-fold CV for Gradient Boosting, Random Forest, Decision Tree and Logistic Regression so the ranking rests on repeated folds, not one split.
2. **Raise default recall:** tune the decision threshold and class weights for default recall at a fixed false-alarm budget — 0.5565 recall means nearly half of defaults are missed, and a lender cares more about those than about overall accuracy.
3. **Get better features:** the current ceiling is a data problem, not a model problem. Payment history, delinquency counts and debt-to-income ratio would move the number; Credit_Score as recorded here cannot, and that needs a source check.
4. **Audit the remaining columns for leakage:** the four dropped columns were found by inspection; run a systematic check (per-column predictive power on a single-feature model, and constant-value checks per class) over the other 19 features before trusting the 0.8557 further.
5. **Check the small groups:** land-secured loans default at 1.0000 and open-credit loans at 0.8286 — verify whether those are real effects or small-group artefacts, and whether they should be features or exclusions.
6. **Calibrate the probabilities:** report calibrated default probabilities with a reliability check before any score is used for a lending decision.

## 11. References

- Loan default records — `loan_cleaned.csv`, 119,384 rows: borrower, loan, property and target columns. The file is **not** shipped in the repository; the notebook loads the local file. (Data provenance; no external notebook or author is referenced here.)
- Scikit-learn — LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, GradientBoostingClassifier, StratifiedKFold cross-validation, classification metrics.
- XGBoost — XGBClassifier (gradient-boosted trees).
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `38-loan-default-99-5-github.ipynb` — 33 code cells, all executed with stored outputs (execution counts 1–33, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from `loan_cleaned.csv`.
- **Files needed in the same folder:** `loan_cleaned.csv` (119,384 rows, 24 columns). The notebook loads a local file only — no download step and no external data path. The data file is not shipped in the repository; place it beside the notebook before running.
- **Environment:** Python 3.12 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn and XGBoost. Random seeds are fixed (`random_state=42`) for the split, the tree, the forests, XGBoost, Gradient Boosting and the cross-validation folds, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 split, `random_state=42`; train 95,504 rows, test 23,876 rows. Before the split, drop `Status_str`, `rate_of_interest`, `Upfront_charges` and `Interest_rate_spread` (leaking columns); `Interest_rate_spread` is constant 0.441357 for every defaulted row.
- **Expected outputs:** XGBoost test accuracy 0.8557 with CV 0.8544; Gradient Boosting test 0.8533; defaults caught 3,480 of 6,253; final demo 3/3 CORRECT.
- **Figures:** the notebook was executed with the Matplotlib Agg backend, so its `plt.show()` calls stored no image outputs. The four figures in `figures/` were therefore plotted afterwards from the notebook's stored numeric outputs and `results_summary.csv` (test accuracy by model from the five test scores; confusion matrix from the stored [[16951, 672], [2773, 3480]]; feature importances from the stored XGBoost values; default rate by Credit_Score band from the stored band values). No number in any figure differs from the stored outputs.
