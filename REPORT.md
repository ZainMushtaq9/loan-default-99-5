# Loan Default Prediction — Loan Default Dataset
## Complete Report
**Notebook:** `loan-default-99-5.ipynb` (45 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 42 (train/test split; the seven-feature models use split seed 10, same as the baseline)
**What changed in this rebuild:** training and results follow the checked baseline — same encoding (label-encode binary columns, one-hot the rest), same six-model comparison on an 80/20 split with seed 42, same seven-feature models (Decision Tree, Random Forest, XGBoost) and same grid searches. Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. Two adaptations were made and are stated plainly: (1) SVM and KNN are trained on a stratified 20,000-row subsample of the training set because full-data fits are not tractable here; (2) a leakage check was added (EDA 11 and EDA 30) and the models were re-run without the two leaking columns, because the headline number depends on them — the clean run is the verified result in Section 5.
**No-markdown rebuild (user rule):** the notebook is 45 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the verified numbers are in Section 5.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Loan Default, ML-ready loan file — 119,384 loans, 24 columns |
| Target | `Status`: **0 = non-default (88,118, 73.81%)**, 1 = default (31,266, 26.19%) |
| Models | Logistic Regression, Random Forest, XGBoost, Decision Tree, SVM, KNN (full features); Decision Tree, Random Forest, XGBoost (seven features); grid-searched Random Forest, Decision Tree, Logistic Regression; clean re-run (XGBoost, Random Forest, Decision Tree) without the two leaking columns |
| Split | 80/20, seed 42 → train 95,507, test 23,877 (test: 6,199 defaults, 17,678 non-defaults) |
| Headline result | **Clean XGBoost test accuracy 0.8401 (20,058/23,877)** — the 99.5% figure in the baseline's title does not hold once the leaking columns are removed (see Section 5) |
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Loan Default, ML-ready loan file, file `loan_cleaned.csv` |
| Local copy in this repo | `data/loan_cleaned.csv` (119,384 rows) |
| Rows | **119,384** |
| Columns | **24** — 9 numeric (`loan_amount`, `rate_of_interest`, `Interest_rate_spread`, `Upfront_charges`, `term`, `property_value`, `income`, `Credit_Score`, `LTV`), 13 categorical, target `Status` plus its text copy `Status_str` |
| Target | `Status`: **0 = non-default (88,118, 73.81%)**, **1 = default (31,266, 26.19%)** — imbalanced, about 1 default in 4 |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | 80/20, seed 42 → train **95,507**, test **23,877** (test: 6,199 defaults, 17,678 non-defaults; train default rate 0.2619, test default rate 0.2596) |
### Features (22, plus target and its text copy)
Loan: `loan_amount`, `term`, `property_value`, `LTV`, `Secured_by`, `Security_Type`, `total_units`, `occupancy_type`, `approv_in_adv`.
Borrower: `Gender`, `age` (7 bands), `Region`, `income`, `Credit_Score`.
Loan terms: `rate_of_interest`, `Interest_rate_spread`, `Upfront_charges`, `open_credit`, `business_or_commercial`, `Neg_ammortization`, `interest_only`, `lump_sum_payment`.
Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| loan_amount | 307,051.16 | 147,837.24 | 16,500 | 286,500 | 796,500 |
| rate_of_interest | 4.04 | 0.40 | 3.00 | 4.04 | 5.00 |
| Interest_rate_spread | 0.44 | 0.39 | −0.58 | 0.44 | 1.49 |
| Upfront_charges | 2,759.57 | 2,082.72 | 0 | 2,598.73 | 9,496 |
| term | 337.70 | 54.05 | 180 | 360 | 360 |
| property_value | 432,208.10 | 207,803.30 | 18,000 | 418,000 | 1,158,000 |
| income | 5,790.78 | 2,856.20 | 0 | 5,460 | 14,220 |
| Credit_Score | 699.82 | 115.89 | 500 | 699 | 900 |
| LTV | 73.62 | 18.83 | 20.08 | 75.72 | 128.35 |
---
## 3. EDA summary (30 cells)
All 30 EDA cells are code cells printing `EDA N` first; the full tables and figures are in `outputs/tables/` and `outputs/figures/`.
1. **Shape and dtypes** — 119,384 rows × 24 columns; 9 numeric, the rest text; target `Status` plus text copy `Status_str`.
2. **Head** — first 5 rows; the first two rows are both defaults with `Upfront_charges` 2598.735 and `rate_of_interest` 4.043794.
3. **Describe** — numeric summary; loan_amount 16,500–796,500, income 0–14,220, Credit_Score 500–900, LTV 20.08–128.35.
4. **Target balance** — Non-default 88,118 (73.81%), Default 31,266 (26.19%).
5. **Missing values** — 0 NaN in every column.
6. **Unique counts** — 0 duplicated rows; `Upfront_charges` 45,684 unique, `rate_of_interest` 75 unique, `Interest_rate_spread` 18,742 unique, `loan_amount` 79 unique, `income` 238 unique, `Credit_Score` 401 unique, `LTV` 4,375 unique; `term` 17 values, `age` 7 bands, `Gender` 4 values, `Region` 4 values.
7. **Skewness** — `term` −2.259, `LTV` −0.432, `property_value` +0.820, `Upfront_charges` +0.798, `income` +0.633, `loan_amount` +0.631; `Credit_Score` near-symmetric (+0.005).
8. **IQR outliers** — `term` 20,623 (17.27%), `rate_of_interest` 10,051 (8.42%), `Interest_rate_spread` 8,637 (7.23%), `Upfront_charges` 4,898 (4.10%), `property_value` 2,850 (2.39%), `income` 1,817 (1.52%), `loan_amount` 688 (0.58%), `LTV` 361 (0.30%), `Credit_Score` 0.
9. **Correlation heatmap** — loan_amount–property_value +0.808, rate_of_interest–Interest_rate_spread +0.513, loan_amount–income +0.575; no numeric column correlates with `Status` above 0.16 in magnitude.
10. **Feature–target correlation** — strongest: income −0.1567, property_value −0.1045, loan_amount −0.1007; weakest: LTV +0.0030, Credit_Score +0.0032, Interest_rate_spread +0.0042, rate_of_interest +0.0066.
11. **Leakage check** — every defaulted loan (31,266/31,266) has `Upfront_charges` exactly 2598.735 (std 0.0, 1 unique value) and `rate_of_interest` exactly 4.043794 (std 0.0, 1 unique value); non-default loans have 45,684 unique Upfront values (std 2,421.65) and 74 unique rates (std 0.4664). Only 2,191 of 88,118 non-default loans share the default Upfront value.
12. **Gender vs default** — Sex Not Available 30.55% (n=30,175), Male 27.62% (n=34,442), Female 26.57% (n=23,255), Joint 20.17% (n=31,512).
13. **Age vs default** — >74: 31.99% (n=5,767), <25: 30.32% (n=1,171), 65–74: 29.09%, 55–64: 28.23%, 45–54: 26.18%, 35–44: 23.14%, 25–34: 22.77% (n=16,666): default falls with younger age.
14. **Region vs default** — North-East 33.46% (n=1,022), central 30.36% (n=7,018), south 28.27% (n=50,754), North 23.84% (n=60,590).
15. **Term vs default** — 360 months dominates (98,761 loans, 25.64% default); 300 months 57.65% (n=2,465); 180 months 26.94% (n=9,779); 240 months 22.30% (n=5,019); the single 280-month loan defaulted.
16. **Occupancy vs default** — Investment Residential 39.28% (n=4,409), Secondary Residential 29.13% (n=2,087), Primary Residential 25.62% (n=112,888).
17. **Secured by vs default** — land 100% (n=32), home 26.17% (n=119,352): the land group is too small to trust.
18. **Open credit vs default** — open credit 82.86% (n=35), no open credit 26.17% (n=119,349): the open-credit group is too small to trust.
19. **Lump sum vs default** — lump-sum payment 78.49% (n=2,896) vs no lump sum 24.89% (n=116,488).
20. **Income by target** — non-defaults average 6,057.34 income vs 5,039.52 for defaults (medians 5,700 vs 4,560).
21. **Credit score by target** — near-identical: non-defaults mean 699.59, defaults 700.44; medians 699 vs 700. Credit score does not separate the classes here.
22. **LTV by target** — near-identical means (73.58 vs 73.71) but defaults spread wider (std 23.43 vs 16.90, max 128.35 vs 114.66).
23. **Loan vs property value** — correlation +0.8077 (5,000-loan sample, seed 42).
24. **Upfront vs rate scatter** — all Status=1 points sit at one `rate_of_interest` value; Status=0 points spread across the range (5,000-loan sample, seed 42).
25. **Credit bands vs default** — <500: 31.25% (n=304), 500–600: 26.15%, 600–700: 26.09%, 700–800: 25.75%, 800+: 26.71%: essentially flat.
26. **LTV bands vs default** — <60: 31.23% (n=28,507), 60–75: 20.12%, 75–90: 21.71%, 90–100: 25.86%, 100+: 84.26% (n=3,532): loans above the property value default far more often.
27. **Income bands vs default** — <3,000: 37.57% (n=18,717), 3,000–5,000: 27.91%, 5,000–7,000: 22.15%, 7,000–9,000: 20.75%, 9,000+: 18.78% (n=16,711): default falls steadily with income.
28. **Loan amount bands vs default** — <100k: 39.83% (n=4,695), 100–200k: 30.59%, 200–300k: 26.10%, 300–500k: 24.76%, 500k+: 16.69% (n=13,037): smaller loans default more often.
29. **Group means by target** — defaults: smaller loans (282,050 vs 315,922), lower property value (395,743 vs 445,147), lower income (5,040 vs 6,057); rate and Upfront means look identical (4.04, 2,599 vs 2,817) because the default values are constants.
30. **Unique values of the two dominant columns** — `Upfront_charges` 45,684 unique, `rate_of_interest` 75 unique overall, but all 31,266 defaulted loans share one value of each; only 2,191 non-default loans share the default Upfront value.
---
## 4. Models
| Item | Detail |
|---|---|
| Cleaning | No missing values, no duplicates; `Status_str` and the four band columns (`cs_band`, `ltv_band`, `inc_band`, `la_band`) dropped before modelling so they cannot leak; binary columns label-encoded, multi-value text columns one-hot encoded (drop first) |
| Preprocessing | Standard scaling for the six-model comparison; SVM and KNN trained on a stratified 20,000-row subsample of the training set |
| Class imbalance | None applied — the 26.19% default rate is handled by reporting per-class precision/recall alongside accuracy |
| Model 1 | Logistic Regression (full features, scaled) |
| Model 2 | Random Forest (full features, scaled) |
| Model 3 | XGBoost (full features, scaled) |
| Model 4 | Decision Tree (full features, scaled) |
| Model 5 | SVM (20,000-row subsample, scaled) |
| Model 6 | K-Nearest Neighbors (20,000-row subsample, scaled) |
| Seven-feature models | Decision Tree, Random Forest, XGBoost on the baseline's seven features, split seed 10 |
| Tuning | Grid search (3-fold CV) over Random Forest, Decision Tree and Logistic Regression on the seven features |
| Clean run | XGBoost, Random Forest, Decision Tree on five features only — `Interest_rate_spread`, `Credit_Score`, `property_value`, `loan_amount`, `age` (one-hot) — with `Upfront_charges` and `rate_of_interest` removed, split seed 10 |
---
## 5. Results
**Verified on the held-out test set (n = 23,877): the clean XGBoost model scores test accuracy 0.8401 (20,058/23,877), precision 0.8595, recall 0.4589, F1 0.5984, ROC-AUC 0.8163.** The majority-class baseline (predict "non-default" for everyone) is 0.7354, so clean XGBoost beats it by 10.5 points. The 99.5% figure from the baseline's title does **not** hold once the two leaking columns are removed: with them in, Random Forest scores 0.9942 on the same test set, but that number is produced by the leak (EDA 11), not by loan information.
### Full-feature comparison (test set, n = 23,877 — includes the leaking columns, for comparison only)
| Model | Train accuracy | Test accuracy | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|
| Random Forest | 1.0000 | **0.9942** | 0.9943 | 0.9942 | 0.9942 |
| XGBoost | 0.9947 | 0.9941 | 0.9943 | 0.9941 | 0.9942 |
| Decision Tree | 1.0000 | 0.9865 | 0.9865 | 0.9865 | 0.9865 |
| SVM (subsample-trained) | 0.9121 | 0.8963 | 0.8968 | 0.8963 | 0.8965 |
| K-Nearest Neighbors (subsample-trained) | 0.8997 | 0.8458 | 0.8458 | 0.8458 | 0.8458 |
| Logistic Regression | 0.8313 | 0.8276 | 0.8201 | 0.8276 | 0.8206 |
| Majority-class baseline | — | 0.7354 | — | — | — |
### Seven-feature models (test set, n = 23,877, split seed 10 — also include the leaking columns)
| Model | Train accuracy | Test accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Random Forest | 0.9999 | **0.9935** | 0.9761 | 0.9994 | 0.9876 |
| XGBoost | 0.9942 | 0.9935 | 0.9758 | 0.9998 | 0.9877 |
| Decision Tree | 0.9999 | 0.9879 | 0.9769 | 0.9764 | 0.9767 |
Grid search (3-fold CV) on the seven features: Random Forest best CV 0.9941, test 0.9936; Decision Tree best CV 0.9941, test 0.9936 (best depth 5); Logistic Regression best CV 0.7802, test 0.7794. Depth-limited trees: depth 3 → 0.9912, depth 5 → 0.9936, depth 8 → 0.9936. A depth-3 tree already scores 0.9912 — a single split on the leaking values is nearly enough, which is the leak showing again.
### Clean run — without `Upfront_charges` and `rate_of_interest` (test set, n = 23,877, split seed 10)
| Model | Train accuracy | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **XGBoost** | 0.8464 | **0.8401** | 0.8595 | 0.4589 | 0.5984 | 0.8163 |
| Random Forest | 0.9949 | 0.8048 | 0.6729 | 0.4831 | 0.5624 | 0.7783 |
| Decision Tree | 0.9950 | 0.7447 | 0.5080 | 0.5341 | 0.5207 | 0.6785 |
| Majority-class baseline | — | 0.7354 | — | — | — | — |
Per-class results, clean XGBoost (test set, n = 23,877):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 = non-default | 0.8369 | 0.9737 | 0.9001 | 17,678 |
| 1 = default | 0.8595 | 0.4589 | 0.5984 | 6,199 |
| Accuracy | | | 0.8401 | 23,877 |
| Macro avg | 0.8482 | 0.7163 | 0.7493 | 23,877 |
| Weighted avg | 0.8428 | 0.8401 | 0.8218 | 23,877 |
Confusion matrix (rows = actual, columns = predicted):
| | Predicted non-default | Predicted default |
|---|---|---|
| Actual non-default | 17,213 | 465 |
| Actual default | 3,354 | 2,845 |
The clean model misses 3,354 of 6,199 defaults — it is much better at confirming safe loans than at catching defaults. Random Forest and Decision Tree overfit the clean features badly (train 0.9949/0.9950 vs test 0.8048/0.7447); XGBoost generalises best (train 0.8464 vs test 0.8401), so it is the reported model.
---
## 6. Model validation
### 6.1 Leakage evidence (the core check)
- `Upfront_charges`: 1 unique value among defaults (2598.735, std 0.0) vs 45,684 among non-defaults (std 2,421.65).
- `rate_of_interest`: 1 unique value among defaults (4.043794, std 0.0) vs 74 among non-defaults (std 0.4664).
- Full-feature Decision Tree importance: Upfront 0.7098, rate 0.2527 — together 0.9625 of total importance; the next feature (Interest_rate_spread) is 0.0079. Tree depth 37, 1,026 leaves.
- The seven-feature Decision Tree confusion matrix shows the same pattern: [[17,526, 152], [0, 6,199]] — it misses zero defaults.
### 6.2 Confusion matrix (clean XGBoost, test set, n = 23,877; rows = true, columns = predicted)
| | Predicted non-default | Predicted default |
|---|---|---|
| Actual non-default | 17,213 | 465 |
| Actual default | 3,354 | 2,845 |
### 6.3 ROC-AUC (clean run, test set)
XGBoost 0.8163, Random Forest 0.7783, Decision Tree 0.6785.
### 6.4 Classification report (clean XGBoost, test set)
Non-default: precision 0.8369, recall 0.9737, F1 0.9001 (n = 17,678). Default: precision 0.8595, recall 0.4589, F1 0.5984 (n = 6,199). Accuracy 0.8401.
### 6.5 Learning curve (clean XGBoost, F1, 3-fold)
| Training examples | Train F1 | Validation F1 |
|---|---|---|
| 6,367 | 0.7859 | 0.5739 |
| 20,693 | 0.6691 | 0.5929 |
| 35,019 | 0.6473 | 0.5941 |
| 49,345 | 0.6340 | 0.5961 |
| 63,671 | 0.6265 | 0.5975 |
Validation F1 rises slowly with data (0.5739 → 0.5975) while train F1 falls (0.7859 → 0.6265) — the model is still data-limited, not saturated.
---
## 7. Graphs and tables
### Figures — `outputs/figures/` (30 files)
- `eda04_target_balance.png` — target balance (Non-default 73.81%, Default 26.19%)
- `eda07_histograms.png` — numeric distributions
- `eda08_boxplots.png` — boxplots with IQR outliers
- `eda09_correlation_heatmap.png` — numeric correlation heatmap
- `eda10_feature_target_corr.png` — ranked correlation with target
- `eda11_upfront_by_target.png` — Upfront charges and rate by target (the leak)
- `eda12_gender_default.png` — default rate by gender
- `eda13_age_default.png` — default rate by age band
- `eda14_region_default.png` — default rate by region
- `eda15_term_default.png` — default rate by term
- `eda16_occupancy_default.png` — default rate by occupancy type
- `eda17_secured_default.png` — default rate by secured-by
- `eda18_opencredit_default.png` — default rate by open credit
- `eda19_lumpsum_default.png` — default rate by lump-sum payment
- `eda20_income_by_target.png` — income distribution by target
- `eda21_credit_by_target.png` — credit score distribution by target
- `eda22_ltv_by_target.png` — LTV distribution by target
- `eda23_loan_vs_property.png` — loan amount vs property value (sample)
- `eda24_upfront_vs_rate.png` — Upfront charges vs rate, coloured by target (sample)
- `eda25_credit_bands.png` — default rate by credit-score band
- `eda26_ltv_bands.png` — default rate by LTV band
- `eda27_income_bands.png` — default rate by income band
- `eda28_loan_amount_bands.png` — default rate by loan-amount band
- `confusion_matrix.png` — confusion matrix, seven-feature Decision Tree
- `confusion_matrix_clean.png` — confusion matrix, clean XGBoost
- `roc_curve.png` — ROC curve, seven-feature Decision Tree
- `roc_curves_clean.png` — ROC curves, clean run
- `model_comparison_clean.png` — clean-run model comparison
- `feature_importance.png` — Decision Tree feature importance (full features)
- `learning_curve.png` — learning curve, clean XGBoost (F1)
### Tables — `outputs/tables/` (31 files)
- `dataset_summary.csv`, `eda01_dtypes.csv`, `target_distribution.csv`, `missing_counts.csv`, `unique_counts.csv`, `outliers_iqr.csv`, `correlation_matrix.csv`, `feature_target_corr.csv`, `leakage_check.csv`, `gender_default.csv`, `age_default.csv`, `region_default.csv`, `term_default.csv`, `occupancy_default.csv`, `secured_default.csv`, `opencredit_default.csv`, `lumpsum_default.csv`, `credit_bands.csv`, `ltv_bands.csv`, `income_bands.csv`, `loan_amount_bands.csv`, `group_means_by_target.csv`, `model_comparison_full.csv`, `model_comparison_7feat.csv`, `model_comparison_clean.csv`, `classification_report.csv`, `classification_report_clean.csv`, `tuning_results.csv`, `depth_limited_trees.csv`, `feature_importance.csv`, `learning_curve.csv`
### Other files in this folder
- `loan-default-99-5.ipynb` — the notebook (45 code cells, 0 markdown cells)
- `data/loan_cleaned.csv` — the dataset (119,384 rows)
- `outputs/models/run_summary.txt` — run summary with all headline numbers
---
## 8. Limitations
- The 99.5% figure in the baseline's title is not a real result on this data: two columns are constant for every defaulted loan, so any model that uses them scores ~0.99 by reading the leak. The honest verified accuracy is the clean run's 0.8401.
- The clean model catches only 45.89% of defaults (recall) — more than half of defaulting loans look like safe loans on the five clean features. A model with this recall would miss most defaults in production.
- SVM and KNN were trained on a stratified 20,000-row subsample of the training set, not the full 95,507 rows — their numbers are not directly comparable to the full-data models.
- The seven-feature models and the clean run use split seed 10 (same as the baseline) while the six-model comparison uses seed 42 — the test sets differ slightly between the two parts.
- Several small groups have extreme default rates on tiny counts (land-secured 32 loans at 100%, open credit 35 loans at 82.86%, 280-month term 1 loan) — those rates are noise, not signal.
- `term` is heavily skewed (−2.259) with 17.27% IQR outliers, and the file is a cleaned ML-ready copy, not the raw loan records — any upstream cleaning is already baked in.
- Credit score, the feature a lender would expect to matter most, barely separates the classes (default rates 25.75%–31.25% across bands; group means 699.59 vs 700.44).
---
## 9. How to run
```bash
# 1. Go to this folder
cd 38-loan-default-99-5
# 2. Use the project Python environment (pandas, matplotlib, seaborn, scikit-learn, xgboost, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute loan-default-99-5.ipynb --output loan-default-99-5.ipynb --ExecutePreprocessor.timeout=1800
```
Runs in about 15 minutes and regenerates `outputs/figures/`, `outputs/tables/` and `outputs/models/run_summary.txt`.
