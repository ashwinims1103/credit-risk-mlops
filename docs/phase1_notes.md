# Observation 1:

Dataset is highly imbalanced.

Non-default customers:
~92%

Default customers:
~8%

Accuracy alone cannot be used as evaluation metric.


# Missing Value Analysis

## Findings

- 41 columns contain more than 50% missing values.
- 55 columns contain no missing values.
- Highest missing columns:
    - COMMONAREA_AVG
    - COMMONAREA_MEDI
    - COMMONAREA_MODE

These columns have approximately 69.87% missing values.

Observation:
Many building and housing-related attributes contain substantial missing data and may require special treatment during preprocessing.



## Observation: DAYS_EMPLOYED Anomaly

The feature DAYS_EMPLOYED contains a maximum value of 365243.

This corresponds to approximately 1000 years and is not realistic.

Investigation shows that 365243 is used as a placeholder value representing missing or unknown employment information.

This value must be handled during preprocessing before model training.

## DAYS_EMPLOYED Investigation

Anomalous value detected:
365243

Count:
55,374 records

Percentage:
~18% of dataset

Interpretation:
The value 365243 is likely a placeholder representing missing or unknown employment information.

Action:
Replace 365243 with NaN during preprocessing and create an additional flag feature indicating whether employment history was missing.



## Target Distribution

TARGET = 0 (Non-default): 91.93%
TARGET = 1 (Default): 8.07%

Observation:
The dataset is highly imbalanced.

Implication:
Accuracy is not a suitable evaluation metric.
ROC-AUC, Precision-Recall AUC, Recall and F1 Score should be preferred.

---

## Income vs Default

Average Income (Non-default):
169,077

Average Income (Default):
165,612

Observation:
Default customers have slightly lower average income, but the difference is relatively small.

Conclusion:
Income alone is unlikely to be a strong predictor of default.


## Correlation Analysis

Strongest Negative Correlations:

- EXT_SOURCE_3 (-0.178)
- EXT_SOURCE_2 (-0.160)
- EXT_SOURCE_1 (-0.155)

Interpretation:
Higher external credit scores are associated with lower default risk.

Strongest Positive Correlations:

- DAYS_BIRTH (0.078)
- REGION_RATING_CLIENT_W_CITY (0.060)
- REGION_RATING_CLIENT (0.059)

Interpretation:
Younger customers and customers from higher-risk regions show higher default rates.

Additional Findings:

- Employment history impacts risk.
- Housing quality indicators are negatively correlated with default.
- Frequent phone changes are associated with increased default risk.    


## Income Distribution Analysis

Observations:

- AMT_INCOME_TOTAL is heavily right-skewed.
- Several extreme outliers are present.
- One observation exceeds 100 million income.

Interpretation:

The income distribution is not normal and may require
outlier handling or log transformation during preprocessing.

---

## Income vs Default

Observation:

The median and distribution of income for default
and non-default customers are relatively similar.

Conclusion:

Income alone is not a strong predictor of default risk.
Additional behavioural and credit history features are required.


## Gender Analysis

Female Default Rate: 7.00%
Male Default Rate: 10.14%

Observation:
Male applicants show higher default rates than female applicants.

---

## Education Analysis

Lower Secondary: 10.93%
Secondary: 8.94%
Higher Education: 5.35%
Academic Degree: 1.83%

Observation:
Default risk decreases as education level increases.

---

## Income Type Analysis

Highest Default:
- Maternity Leave
- Unemployed

Lowest Default:
- Pensioner
- State Servant

Observation:
Stable income sources are associated with lower default risk.

---

## Asset Ownership

Car Ownership:
7.24% vs 8.50%

House Ownership:
7.96% vs 8.32%

Observation:
Asset ownership has only weak predictive power compared to education and employment features.



## Understanding bureau.csv

bureau.csv contains multiple credit history records per customer.

Shape:
1,716,428 rows

Unique Customers:
305,811

Average Records per Customer:
5.61

Maximum Records per Customer:
116

Observation:
The table is one-to-many with application_train.

Implication:
Direct joins are not possible.

Feature aggregation must be performed before merging with the main application table.

Examples:
- bureau_record_count
- bureau_credit_sum_mean
- bureau_credit_sum_max
- active_loan_count