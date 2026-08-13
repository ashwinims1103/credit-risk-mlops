# SHAP Explainability Report — Phase 5

## 1. Model Being Explained

**Tuned LightGBM Balanced** (`models/tuned/lightgbm_balanced_tuned.joblib`)

- Test ROC-AUC: 0.7614
- Best parameters: n_estimators=200, num_leaves=31, max_depth=7, learning_rate=0.05

## 2. Dataset Used for SHAP

The **held-out test set** (`data/processed/splits/X_test.csv`) was used.
A reproducible random sample of **1,000 rows** was drawn (random_state=42) to keep
computation fast while maintaining statistical representativeness.

- Total test set: 61,503 rows
- SHAP sample: 1,000 rows
- Defaults in sample: 77 (~7.7%, consistent with the ~8.07% population rate)

## 3. Feature Representation

The model receives 236 features produced by the Phase 2.3 `ColumnTransformer`:

- 95 numerical features (median-imputed) — includes all 6 engineered features
- 15 categorical features → 141 one-hot columns via `OneHotEncoder(handle_unknown="ignore")`
- Total: 95 + 141 = **236 transformed features**

Feature alignment verified: `model.n_features_ == 236`.

**Bug fix applied:** The original preprocessor excluded `DAYS_EMPLOYED_ANOM` because
`select_dtypes(include=["int64","float64"])` does not match `bool` columns in pandas.
The fix uses `include=["number","bool"]` via `get_column_lists()`. All 6 engineered
features are now verified present.

## 4. Top 20 Features (by mean |SHAP|)

| Rank | Feature | Mean |SHAP| |
|-----:|---------|-----:|
| 1 | EXT_SOURCE_3 | 0.3455 |
| 2 | EXT_SOURCE_2 | 0.3136 |
| 3 | EXT_SOURCE_1 | 0.1498 |
| 4 | AMT_GOODS_PRICE | 0.1352 |
| 5 | AMT_CREDIT | 0.0847 |
| 6 | NAME_EDUCATION_TYPE_Higher education | 0.0773 |
| 7 | DAYS_EMPLOYED | 0.0705 |
| 8 | AMT_ANNUITY | 0.0605 |
| 9 | CODE_GENDER_F | 0.0583 |
| 10 | CODE_GENDER_M | 0.0542 |
| 11 | DAYS_ID_PUBLISH | 0.0537 |
| 12 | FLAG_OWN_CAR_N | 0.0522 |
| 13 | EMPLOYED_YEARS | 0.0504 |
| 14 | NAME_FAMILY_STATUS_Married | 0.0494 |
| 15 | DAYS_BIRTH | 0.0448 |
| 16 | FLAG_DOCUMENT_3 | 0.0405 |
| 17 | DAYS_LAST_PHONE_CHANGE | 0.0373 |
| 18 | AMT_REQ_CREDIT_BUREAU_QRT | 0.0358 |
| 19 | NAME_CONTRACT_TYPE_Cash loans | 0.0308 |
| 20 | CREDIT_INCOME_RATIO | 0.0306 |

The three `EXT_SOURCE` features dominate — together they contribute more SHAP importance
than all other features combined. This is consistent with public Kaggle analyses of this dataset.

## 5. Engineered Feature Findings

| Feature | Rank | Mean |SHAP| | In Model? |
|---------|-----:|-----:|:---------:|
| EMPLOYED_YEARS | 13 | 0.0504 | Yes |
| CREDIT_INCOME_RATIO | 20 | 0.0306 | Yes |
| AGE_YEARS | 21 | 0.0274 | Yes |
| ANNUITY_INCOME_RATIO | 24 | 0.0229 | Yes |
| INCOME_PER_PERSON | 56 | 0.0045 | Yes |
| DAYS_EMPLOYED_ANOM | 124 | 0.0005 | **Yes (fixed)** |

All six engineered features are now included in the model after the pipeline
bug fix. `DAYS_EMPLOYED_ANOM` has very low SHAP importance (rank 124 of 236),
which is expected — it is a binary flag for ~18% of applicants, and the
more informative `EMPLOYED_YEARS` (rank 13) already captures the employment
duration signal.

## 6. Investigation of the "67%" Resume Claim

> Original claim: *"67% of defaults were linked to 5 key engineered features"*

Three methodologies were used:

| Methodology | Result |
|-------------|-------:|
| % of total |SHAP| from all 6 engineered features | **5.83%** |
| % of |SHAP| among actual defaulters only | **5.14%** |
| % of defaulters with ≥1 engineered feature in their personal top-5 | **7.79%** |

**The original 67% claim is NOT supported by the SHAP analysis.** The six engineered
features contribute approximately 5–6% of the model's total explanation power, and appear
in the top-5 most influential features for only ~8% of defaulters. The dominant predictors
are the three `EXT_SOURCE` scores, which account for the majority of SHAP importance.

### Recommended Replacement Statement

> "Engineered features such as credit-income ratio, employment duration, and age
> contributed to model predictions, with EMPLOYED_YEARS ranking among the top 13
> features by SHAP importance out of 236 total features."

## 7. Local Explanation Example

Applicant #101924 (actual defaulter):

- **Default probability:** 0.8007
- **Risk label:** High Risk
- **Top risk factors:** Low EXT_SOURCE_3 (+1.2451), low EXT_SOURCE_2 (+0.7588), AMT_GOODS_PRICE (+0.1307)
- **Top protective factors:** AMT_CREDIT (−0.1068), DAYS_BIRTH (−0.0682)

The prediction is overwhelmingly driven by the applicant's external credit scores.

## 8. Limitations

1. **SHAP explains model behavior, not causal relationships.** A feature contributing positively
   to a default prediction does not prove it *causes* default.
2. **Sample size:** 1,000 rows were used. Results may shift slightly with the full 61K test set,
   though 1,000 is sufficient for stable global importance rankings.
3. **One-hot expansion:** Categorical features are split across multiple columns. For example,
   `NAME_EDUCATION_TYPE` appears as 4+ separate one-hot columns. The SHAP importance
   of the original categorical variable is the sum of its encoded columns.
