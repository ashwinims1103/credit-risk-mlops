# Phase 2 - Data Cleaning & Feature Engineering

## Objective

Transform the raw Home Credit application dataset into a machine-learning-ready dataset by:

* Handling data quality issues
* Treating anomalies
* Creating meaningful features
* Preparing for model training

---

# Step 1: Create Working Dataset

A copy of the original dataset was created to ensure that the raw dataset remains unchanged.

```python
app_train_clean = app_train.copy()
```

Dataset Shape:

```text
(307511, 122)
```

---

# Step 2: DAYS_EMPLOYED Anomaly Handling

## Problem

During EDA, an anomalous value was discovered:

```text
365243
```

This value appeared:

```text
55,374 times
```

representing approximately:

```text
18% of all records
```

This value is not realistic because it corresponds to more than 1000 years of employment.

---

## Solution

### Created Anomaly Indicator

```python
app_train_clean["DAYS_EMPLOYED_ANOM"]
```

Purpose:

* Preserve information about missing employment history.
* Allow the model to learn whether missing employment information is predictive.

Distribution:

```text
False : 252,137
True  : 55,374
```

---

### Replaced Anomaly With NaN

```python
app_train_clean["DAYS_EMPLOYED"] = (
    app_train_clean["DAYS_EMPLOYED"]
    .replace(365243, np.nan)
)
```

Verification:

```text
Remaining 365243 values = 0
```

---

# Step 3: Human Readable Features

## AGE_YEARS

Created from:

```python
abs(DAYS_BIRTH) / 365
```

Statistics:

```text
Mean Age ≈ 43.94 years
Minimum ≈ 20.52 years
Maximum ≈ 69.12 years
```

Business Meaning:

Represents applicant age in years.

---

## EMPLOYED_YEARS

Created from:

```python
abs(DAYS_EMPLOYED) / 365
```

Statistics:

```text
Mean ≈ 6.53 years
Median ≈ 4.52 years
Maximum ≈ 49.07 years
```

Business Meaning:

Represents employment stability.

Longer employment history generally indicates lower risk.

---

# Step 4: Financial Feature Engineering

## CREDIT_INCOME_RATIO

Formula:

```python
AMT_CREDIT / AMT_INCOME_TOTAL
```

Purpose:

Measures the loan burden relative to customer income.

Statistics:

```text
Mean ≈ 3.96
Median ≈ 3.27
Maximum ≈ 84.74
```

Interpretation:

Higher values indicate larger loans relative to income.

---

## ANNUITY_INCOME_RATIO

Formula:

```python
AMT_ANNUITY / AMT_INCOME_TOTAL
```

Purpose:

Measures repayment burden.

Interpretation:

Higher repayment burden may indicate increased default risk.

---

## INCOME_PER_PERSON

Formula:

```python
AMT_INCOME_TOTAL / CNT_FAM_MEMBERS
```

Purpose:

Measures effective income available per family member.

Interpretation:

Provides a better estimate of financial capacity than total income alone.

---

# Step 5: Feature Validation

Correlation with TARGET:

```text
AGE_YEARS            -0.078
EMPLOYED_YEARS       -0.075
CREDIT_INCOME_RATIO  -0.008
INCOME_PER_PERSON    -0.007
ANNUITY_INCOME_RATIO  0.014
```

---

# Key Findings

## Strongest Engineered Features

### AGE_YEARS

Correlation:

```text
-0.078
```

Observation:

Older customers tend to have lower default risk.

---

### EMPLOYED_YEARS

Correlation:

```text
-0.075
```

Observation:

Customers with stable employment histories are less likely to default.

---

## Moderate Features

### ANNUITY_INCOME_RATIO

Correlation:

```text
0.014
```

Observation:

Higher repayment burden slightly increases default risk.

---

## Weak Features

### CREDIT_INCOME_RATIO

Correlation:

```text
-0.008
```

### INCOME_PER_PERSON

Correlation:

```text
-0.007
```

Observation:

These features may become more useful when combined with additional bureau and repayment history features.

---

# Lessons Learned

Feature engineering creates more meaningful business signals than raw variables.

The strongest engineered predictors identified so far are:

1. AGE_YEARS
2. EMPLOYED_YEARS
3. DAYS_EMPLOYED_ANOM

These features will be retained for future model training.

---

# Next Steps

Phase 2.2:

* Missing Value Strategy
* Feature Selection
* Categorical Encoding
* Train/Test Split
* First Baseline Model

Goal:

Produce the first machine-learning-ready dataset and train an initial Logistic Regression model.


# Step 6: High Missing Value Removal

Criteria:

Columns with more than 65% missing values were removed.

Reason:

These columns contain insufficient information and would require excessive imputation.

Dropped Columns Count:
17

Examples:

- COMMONAREA_AVG
- COMMONAREA_MODE
- COMMONAREA_MEDI
- NONLIVINGAPARTMENTS_AVG
- YEARS_BUILD_AVG
- OWN_CAR_AGE

Observation:

Removing highly sparse columns reduces noise and simplifies preprocessing.


# Step 7: Missing Value Treatment

Strategy:

Numerical Features:
- Median Imputation

Categorical Features:
- Filled with "Unknown"

Reason:

Median is robust to extreme outliers and skewed distributions.

Unknown category preserves missing information without introducing bias.

Special Handling:

EXT_SOURCE_1 was retained despite 56% missing values because it showed strong predictive power during correlation analysis.

Outcome:

Dataset prepared for categorical encoding and model training.


## Missing Value Verification

After imputation:

Total Missing Values:
0

Verification:

app_train_model.isnull().sum().sum()

Output:
0

Conclusion:

The dataset is now fully populated and suitable for machine learning algorithms.