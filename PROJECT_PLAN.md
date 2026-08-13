# Credit Risk Prediction System — End-to-End MLOps Project

## 1. Project Overview

Build a production-oriented, explainable **Credit Risk Prediction System** using the **Home Credit Default Risk** dataset from Kaggle.

The project should demonstrate the complete lifecycle of a machine learning system:

```text
Raw Dataset
    ↓
Data Validation
    ↓
Exploratory Data Analysis
    ↓
Feature Engineering
    ↓
Missing Value Treatment
    ↓
Categorical Encoding
    ↓
Train/Test Split
    ↓
Baseline Model
    ↓
Advanced Models
    ↓
Hyperparameter Tuning
    ↓
Model Evaluation
    ↓
SHAP Explainability
    ↓
MLflow Experiment Tracking
    ↓
Model Registry
    ↓
FastAPI Inference API
    ↓
Docker Containerization
    ↓
Monitoring / Logging
    ↓
Production-Ready Pipeline
```

The goal is not only to achieve good prediction performance but also to understand:

* Why the model predicts a customer as high-risk
* Which features influence predictions
* How experiments are tracked
* How a model is deployed
* How predictions can be served through an API
* How the system can be monitored
* How the entire workflow can be reproduced

---

# 2. Dataset

Dataset:

**Home Credit Default Risk — Kaggle**

Primary file:

```text
application_train.csv
```

Additional files available:

```text
application_test.csv
bureau.csv
bureau_balance.csv
previous_application.csv
POS_CASH_balance.csv
credit_card_balance.csv
installments_payments.csv
HomeCredit_columns_description.csv
sample_submission.csv
```

The initial version of the project will primarily use:

```text
application_train.csv
```

and selectively incorporate other tables such as:

```text
bureau.csv
```

when useful.

Do not introduce additional datasets unless explicitly required.

---

# 3. Project Objectives

The final system should:

1. Predict whether a loan applicant is likely to default.
2. Handle the highly imbalanced target variable.
3. Perform reproducible preprocessing.
4. Engineer meaningful financial and demographic features.
5. Compare multiple ML algorithms.
6. Optimize the final model.
7. Evaluate using appropriate classification metrics.
8. Explain individual predictions using SHAP.
9. Track experiments using MLflow.
10. Save/version the best model.
11. Expose predictions through FastAPI.
12. Containerize the application using Docker.
13. Add logging and basic monitoring.
14. Make the complete workflow reproducible.

---

# 4. Important Rules

## Rule 1 — Do not fabricate results

Never hardcode or artificially produce a metric just to match a resume claim.

For example, the resume currently contains:

```text
0.78 ROC-AUC
67% of defaults linked to 5 key engineered features
50% reduction in retraining time
```

These numbers must be **measured from the actual implementation**.

If the final results are different, update the resume.

---

## Rule 2 — Preserve reproducibility

Use fixed random seeds wherever appropriate.

Default:

```python
RANDOM_STATE = 42
```

---

## Rule 3 — Prevent data leakage

Never allow information from:

```text
test set
future information
target
post-loan information
```

to influence training.

All preprocessing that learns statistics from data should be fitted only on training data.

Examples:

* Median imputation
* Scaling
* Encoding where applicable
* Feature selection
* Feature transformations

---

## Rule 4 — Prefer production-quality code

Do not keep the final implementation only inside notebooks.

Notebooks are for:

```text
EDA
experimentation
visualization
analysis
```

Production logic should eventually move into:

```text
src/
```

---

# 5. Technology Stack

Use:

```text
Python
Pandas
NumPy
Scikit-learn
XGBoost
LightGBM
Matplotlib
Seaborn
SHAP
MLflow
FastAPI
Uvicorn
Pydantic
Docker
Pytest
Joblib
```

Optional:

```text
Docker Compose
Prometheus
```

Do not introduce unnecessary technologies.

---

# 6. Final Project Structure

Build toward the following structure:

```text
credit-risk-mlops/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── snapshots/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_preprocessing.ipynb
│   ├── 05_baseline_model.ipynb
│   ├── 06_model_comparison.ipynb
│   ├── 07_hyperparameter_tuning.ipynb
│   └── 08_shap_explainability.ipynb
│
├── src/
│   ├── __init__.py
│   │
│   ├── config.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_data.py
│   │   └── validate_data.py
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   ├── feature_engineering.py
│   │   └── preprocessing.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   │
│   ├── explainability/
│   │   ├── __init__.py
│   │   └── shap_explainer.py
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── schemas.py
│   │   └── routes.py
│   │
│   └── monitoring/
│       ├── __init__.py
│       └── logging_config.py
│
├── models/
│   ├── baseline/
│   └── production/
│
├── reports/
│   ├── figures/
│   ├── metrics/
│   └── explanations/
│
├── tests/
│   ├── test_features.py
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_api.py
│
├── configs/
│   └── config.yaml
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── README.md
├── PROJECT_PLAN.md
└── run_pipeline.py
```

Adapt this structure if necessary, but maintain clear separation between:

```text
data
features
models
explainability
API
monitoring
tests
```

---

# 7. PHASE 0 — Project Setup

## Status

Completed.

Already done:

* GitHub repository created
* Virtual environment created
* Project structure created
* Dataset downloaded
* Dataset snapshot/versioning implemented

Verify:

```bash
git status
```

Verify Python environment:

```bash
python --version
```

Verify dependencies.

---

# 8. PHASE 1 — Exploratory Data Analysis

## Status

Completed.

The EDA should document:

### Dataset understanding

Determine:

```text
number of rows
number of columns
data types
target variable
categorical variables
numerical variables
```

### Target distribution

Target:

```text
0 = no default
1 = default
```

Known result:

```text
TARGET = 0 → approximately 91.93%
TARGET = 1 → approximately 8.07%
```

Document class imbalance.

---

## Missing Values

Analyze:

```python
df.isnull().sum()
```

Calculate:

```text
missing count
missing percentage
```

Visualize important missing-value patterns.

---

## Correlation Analysis

Analyze numerical correlations.

Pay particular attention to:

```text
EXT_SOURCE_1
EXT_SOURCE_2
EXT_SOURCE_3
```

---

## Numerical Features

Analyze important variables such as:

```text
AMT_INCOME_TOTAL
AMT_CREDIT
AMT_ANNUITY
DAYS_BIRTH
DAYS_EMPLOYED
```

---

## Categorical Features

Analyze:

```text
NAME_EDUCATION_TYPE
NAME_INCOME_TYPE
CODE_GENDER
NAME_FAMILY_STATUS
OCCUPATION_TYPE
```

---

## DAYS_EMPLOYED Anomaly

Investigate:

```text
DAYS_EMPLOYED = 365243
```

Treat it as an anomaly rather than a real employment duration.

---

## Bureau Relationship

Investigate:

```text
application_train
        ↓
SK_ID_CURR
        ↓
bureau.csv
```

Understand the one-to-many relationship.

Do not blindly merge bureau rows directly because this can duplicate applicants.

If bureau features are later used, aggregate them to applicant level.

---

# 9. PHASE 2.1 — Feature Engineering

## Status

Completed.

Current engineered features:

```text
DAYS_EMPLOYED_ANOM
AGE_YEARS
EMPLOYED_YEARS
CREDIT_INCOME_RATIO
ANNUITY_INCOME_RATIO
INCOME_PER_PERSON
```

---

## Feature Definitions

### DAYS_EMPLOYED_ANOM

Flag:

```python
DAYS_EMPLOYED == 365243
```

as:

```text
1 = anomaly
0 = normal
```

Replace anomalous employment duration appropriately.

---

### AGE_YEARS

Convert:

```text
DAYS_BIRTH
```

into:

```text
AGE_YEARS
```

Remember that DAYS_BIRTH is negative.

---

### EMPLOYED_YEARS

Convert:

```text
DAYS_EMPLOYED
```

into approximate years.

Handle the anomaly separately.

---

### CREDIT_INCOME_RATIO

Conceptually:

```text
AMT_CREDIT / AMT_INCOME_TOTAL
```

This represents how large the requested credit is relative to income.

---

### ANNUITY_INCOME_RATIO

Conceptually:

```text
AMT_ANNUITY / AMT_INCOME_TOTAL
```

---

### INCOME_PER_PERSON

Conceptually:

```text
AMT_INCOME_TOTAL / CNT_FAM_MEMBERS
```

Handle zero or missing family-member values safely.

---

# 10. PHASE 2.2 — Missing Value Treatment

## Status

Completed.

Current implementation:

```text
17 columns with >65% missing values → dropped
Numerical columns → median imputation
Categorical columns → "Unknown"
```

Current result:

```text
Numerical columns = 95
Categorical columns = 15
Final missing values = 0
```

Verification:

```python
app_train_model.isnull().sum().sum()
```

Expected:

```text
0
```

---

# 11. PHASE 2.3 — Categorical Encoding

## Current next step

Inspect categorical columns:

```python
categorical_cols = app_train_model.select_dtypes(
    include=["object"]
).columns

categorical_cols.tolist()
```

Apply one-hot encoding:

```python
app_train_encoded = pd.get_dummies(
    app_train_model,
    columns=categorical_cols,
    drop_first=True
)
```

Verify:

```python
app_train_encoded.shape
```

Ensure TARGET remains present.

---

# 12. PHASE 2.4 — Feature / Target Separation

Create:

```python
X = app_train_encoded.drop(columns=["TARGET"])
y = app_train_encoded["TARGET"]
```

Verify:

```python
X.shape
y.shape
```

Confirm:

```text
TARGET is not present in X
TARGET is present in y
```

---

# 13. PHASE 2.5 — Train/Test Split

Use:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

Verify target distribution:

```python
y.value_counts(normalize=True)
y_train.value_counts(normalize=True)
y_test.value_counts(normalize=True)
```

The distributions should be approximately equal.

---

# 14. IMPORTANT — Refactor Preprocessing

Before serious model training, move preprocessing logic out of the notebook.

Create:

```text
src/features/preprocessing.py
```

Prefer a Scikit-learn:

```python
Pipeline
ColumnTransformer
```

based approach where appropriate.

The final production pipeline should prevent preprocessing inconsistencies between:

```text
training
testing
API inference
```

The same preprocessing used during training must be applied to incoming API requests.

---

# 15. PHASE 3 — Logistic Regression Baseline

Objective:

Build the first actual ML model.

Why Logistic Regression?

Because it is:

* Simple
* Fast
* Interpretable
* A strong baseline for binary classification

---

## Model

Use:

```python
from sklearn.linear_model import LogisticRegression
```

Because the target is highly imbalanced, investigate:

```python
class_weight="balanced"
```

Do not assume it is automatically better. Compare results.

---

## Train

Train only using:

```text
X_train
y_train
```

Never use:

```text
X_test
y_test
```

for training.

---

# 16. PHASE 3.1 — Model Evaluation

Evaluate:

```text
ROC-AUC
PR-AUC
Accuracy
Precision
Recall
F1-score
Confusion Matrix
```

Primary metric:

# ROC-AUC

Because the target is highly imbalanced, do not rely on accuracy.

For example:

```text
If 92% of customers don't default,
a model predicting "no default" for everyone gets ~92% accuracy.
```

But that model is useless.

Therefore ROC-AUC and PR-AUC should receive more attention.

---

# 17. ROC-AUC

Generate:

```text
ROC curve
AUC score
```

Use:

```python
roc_auc_score(
    y_test,
    y_probability
)
```

where:

```python
y_probability = model.predict_proba(X_test)[:, 1]
```

Save metrics to:

```text
reports/metrics/
```

Example:

```text
logistic_regression_metrics.json
```

---

# 18. Confusion Matrix

Generate:

```text
True Positive
True Negative
False Positive
False Negative
```

Explain the business meaning.

For credit risk:

```text
False Negative
= risky customer predicted as safe
```

This can be particularly costly.

Therefore threshold selection should eventually consider business costs.

Do not automatically assume:

```text
threshold = 0.5
```

is optimal.

---

# 19. PHASE 4 — Advanced Models

Train and compare:

## Model 1

```text
Logistic Regression
```

## Model 2

```text
Random Forest
```

## Model 3

```text
XGBoost
```

## Model 4

```text
LightGBM
```

Use the same train/test split for fair comparison.

---

# 20. Model Comparison Table

Create a result table:

| Model               | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
| ------------------- | ------: | -----: | -------: | --------: | -----: | -: |
| Logistic Regression |         |        |          |           |        |    |
| Random Forest       |         |        |          |           |        |    |
| XGBoost             |         |        |          |           |        |    |
| LightGBM            |         |        |          |           |        |    |

Save:

```text
reports/metrics/model_comparison.csv
```

---

# 21. PHASE 4.1 — Handle Class Imbalance

Investigate multiple approaches:

```text
class_weight
scale_pos_weight
threshold tuning
```

For tree boosting models calculate:

```text
negative_samples / positive_samples
```

and evaluate whether:

```text
scale_pos_weight
```

improves validation performance.

Do not use SMOTE blindly.

If SMOTE is tested, it must be applied only to the training data and never before train/test splitting.

---

# 22. PHASE 4.2 — Hyperparameter Tuning

Tune the strongest model(s).

Use:

```text
RandomizedSearchCV
```

or:

```text
Optuna
```

if appropriate.

Do not perform extremely expensive searches unnecessarily.

Tune parameters relevant to the model.

For XGBoost, investigate parameters such as:

```text
n_estimators
max_depth
learning_rate
subsample
colsample_bytree
min_child_weight
reg_alpha
reg_lambda
```

Use cross-validation on the training data.

Do not repeatedly tune against the final test set.

---

# 23. Final Test Evaluation

After model selection:

```text
training data
    ↓
cross-validation / tuning
    ↓
select final model
    ↓
ONE final evaluation on test data
```

Do not repeatedly modify the model based on test-set results.

---

# 24. Target Resume Metric

The current resume says:

```text
achieving 0.78 ROC-AUC on test data
```

The final project should calculate the actual ROC-AUC.

If:

```text
ROC-AUC ≈ 0.78
```

the resume claim can remain.

If the actual result is:

```text
0.75
0.80
0.82
```

update the resume accordingly.

Never alter the experiment to manufacture 0.78.

---

# 25. PHASE 5 — SHAP Explainability

Objective:

Answer:

> Why did the model predict this applicant as high risk?

Use:

```text
SHAP
```

---

# 26. Global Explainability

Generate:

```text
SHAP feature importance
```

Identify the most influential features.

Create:

```text
SHAP summary plot
```

and:

```text
SHAP bar plot
```

Save under:

```text
reports/figures/
```

---

# 27. Local Explainability

For an individual applicant:

```text
Applicant
    ↓
Prediction
    ↓
Risk probability
    ↓
Top positive risk factors
    ↓
Top negative/protective factors
```

Example output concept:

```text
Prediction: High Risk

Default Probability: 0.73

Top Risk Factors:
- Low EXT_SOURCE_2
- High CREDIT_INCOME_RATIO
- Short employment duration

Protective Factors:
- Higher income
- Older age
- Stable employment
```

Do not invent explanations.

Generate them directly from SHAP values.

---

# 28. "67% of Defaults Linked to 5 Features" Claim

The resume currently says:

```text
67% of defaults were linked to 5 key engineered features
```

This statement requires careful validation.

Do NOT simply calculate:

```text
sum of feature correlations
```

and call it 67%.

Instead investigate whether a defensible statistic can be calculated using:

```text
SHAP
```

For example:

* Top 5 feature contribution
* Share of absolute SHAP importance
* Coverage of positive/default predictions

Clearly define what "67%" means.

If the analysis does not support the statement, change the resume wording.

A safer alternative may be:

```text
identified the five most influential features using SHAP explainability
```

if that is what the experiment actually demonstrates.

---

# 29. PHASE 6 — MLflow Experiment Tracking

Introduce:

```text
MLflow
```

Track every model experiment.

Log:

### Parameters

Examples:

```text
model_type
learning_rate
max_depth
n_estimators
class_weight
scale_pos_weight
```

### Metrics

```text
ROC-AUC
PR-AUC
accuracy
precision
recall
F1
```

### Artifacts

Store:

```text
confusion matrix
ROC curve
PR curve
SHAP plots
model
feature list
```

---

# 30. MLflow Experiment Structure

Use an experiment:

```text
credit-risk-prediction
```

Each run should contain:

```text
run_id
parameters
metrics
artifacts
model
```

Example:

```text
credit-risk-prediction
│
├── logistic-baseline
├── random-forest
├── xgboost-v1
├── xgboost-v2
├── lightgbm-v1
└── final-model
```

---

# 31. MLflow Model Registry

Register the selected production model.

Use stages/tags appropriate to the current MLflow version.

Example conceptual lifecycle:

```text
candidate
   ↓
validated
   ↓
production
```

Store metadata such as:

```text
model_version
training_dataset_version
feature_version
git_commit
ROC-AUC
PR-AUC
training_timestamp
```

---

# 32. Reproducibility

The model should be reproducible using:

```text
dataset version
code version
configuration
random seed
dependency versions
MLflow run
```

Record:

```text
Git commit hash
```

where practical.

---

# 33. PHASE 7 — Model Serialization

Save the final model and preprocessing pipeline.

Preferred:

```python
joblib
```

For example:

```text
models/production/
    model.joblib
    preprocessing.joblib
```

Better if possible:

```text
model_pipeline.joblib
```

containing preprocessing + model.

The API must load the same artifact used during training.

---

# 34. PHASE 8 — FastAPI Deployment

Build a REST API.

Main application:

```text
src/api/main.py
```

---

# 35. API Endpoints

Implement:

## Health Check

```http
GET /health
```

Response:

```json
{
  "status": "healthy"
}
```

---

## Model Information

```http
GET /model-info
```

Return information such as:

```json
{
  "model_name": "credit-risk-model",
  "version": "1",
  "model_type": "XGBoost"
}
```

---

## Prediction

```http
POST /predict
```

Input:

```json
{
  "AMT_INCOME_TOTAL": 180000,
  "AMT_CREDIT": 500000,
  "AMT_ANNUITY": 25000
}
```

The final schema must contain all features required by the trained pipeline.

Output should contain:

```json
{
  "default_probability": 0.23,
  "risk_class": "LOW"
}
```

Risk thresholds should be configurable rather than hardcoded throughout the code.

---

# 36. Explainability API

Implement:

```http
POST /explain
```

It should return:

```text
prediction
probability
top contributing features
```

Example conceptual response:

```json
{
  "default_probability": 0.73,
  "risk_class": "HIGH",
  "top_factors": [
    {
      "feature": "EXT_SOURCE_2",
      "impact": "increases_risk"
    }
  ]
}
```

Only return explanations generated by the actual SHAP model.

---

# 37. API Validation

Use:

```text
Pydantic
```

Validate:

```text
required fields
data types
numeric ranges
missing values
invalid inputs
```

Return proper HTTP errors.

---

# 38. PHASE 9 — Docker

Create:

```text
Dockerfile
```

The container should:

1. Install dependencies.
2. Copy application code.
3. Copy/load model artifact.
4. Start FastAPI.

Example command:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

---

# 39. Docker Compose

If useful, create:

```text
docker-compose.yml
```

Potential services:

```text
api
mlflow
```

Do not add unnecessary services.

---

# 40. Docker Verification

Build:

```bash
docker build -t credit-risk-api .
```

Run:

```bash
docker run -p 8000:8000 credit-risk-api
```

Test:

```text
http://localhost:8000/docs
```

Verify:

```text
/health
/model-info
/predict
/explain
```

---

# 41. PHASE 10 — Testing

Add automated tests using:

```text
pytest
```

Test:

### Feature Engineering

Verify:

```text
AGE_YEARS
EMPLOYED_YEARS
CREDIT_INCOME_RATIO
```

are created correctly.

---

### Preprocessing

Verify:

```text
no unexpected missing values
expected columns exist
```

---

### Model

Verify:

```text
prediction exists
probability is between 0 and 1
```

---

### API

Test:

```text
/health
/predict
/explain
invalid request
```

---

# 42. PHASE 11 — Logging

Add structured application logging.

Log:

```text
API request
prediction generated
model version
prediction latency
errors
```

Do NOT log sensitive applicant information unnecessarily.

Avoid logging personally identifiable information.

---

# 43. PHASE 12 — Monitoring

Implement basic model/API monitoring.

Track:

```text
request count
prediction latency
error count
model version
prediction distribution
```

Potential metrics:

```text
P50 latency
P95 latency
P99 latency
```

---

# 44. Data Drift

Add a basic mechanism for detecting feature distribution changes.

Compare:

```text
training distribution
```

against:

```text
production/request distribution
```

Possible approaches:

```text
PSI
Kolmogorov-Smirnov test
distribution statistics
```

Do not over-engineer this.

The purpose is to demonstrate understanding of model monitoring.

---

# 45. Model Drift

Where actual ground-truth outcomes become available, compare:

```text
production performance
```

against:

```text
training/test performance
```

Monitor:

```text
ROC-AUC
PR-AUC
default rate
```

Document that credit-risk labels may arrive later, so real-time model performance monitoring can be delayed.

---

# 46. Retraining Pipeline

Create a reproducible training command:

```bash
python run_pipeline.py
```

It should conceptually perform:

```text
load data
    ↓
validate
    ↓
feature engineering
    ↓
preprocessing
    ↓
train
    ↓
evaluate
    ↓
log MLflow experiment
    ↓
save model
```

---

# 47. Configuration

Avoid hardcoding parameters throughout the project.

Create:

```text
configs/config.yaml
```

Store:

```yaml
random_state: 42

test_size: 0.2

model:
  type: xgboost

training:
  cv_folds: 5

threshold:
  low_risk: ...
  high_risk: ...
```

Adjust based on implementation.

---

# 48. Environment Variables

Sensitive/configurable values should use environment variables.

Examples:

```text
MLFLOW_TRACKING_URI
MODEL_PATH
LOG_LEVEL
API_PORT
```

Do not commit secrets.

Create:

```text
.env.example
```

---

# 49. Git Hygiene

Ensure:

```text
.gitignore
```

contains:

```text
.venv/
__pycache__/
.ipynb_checkpoints/
.env
*.pyc
mlruns/
large datasets
temporary files
```

Do not commit the entire Kaggle dataset unless intentionally using Git LFS or another appropriate storage mechanism.

---

# 50. Dataset Versioning

Maintain a dataset snapshot/version.

Record:

```text
dataset name
source
download date
file hash
row count
column count
```

If the dataset changes, the pipeline should be able to identify the dataset version.

---

# 51. Final README

Create a professional:

```text
README.md
```

It should include:

## Project Overview

Explain the business problem.

## Architecture

Include an architecture diagram using Mermaid if appropriate.

Example:

```text
Dataset
   ↓
Feature Engineering
   ↓
Training Pipeline
   ↓
MLflow
   ↓
Model Registry
   ↓
FastAPI
   ↓
Docker
   ↓
Monitoring
```

## Dataset

Explain Home Credit Default Risk.

## EDA Findings

Document important findings.

## Feature Engineering

List engineered features and explain why they matter.

## Model Comparison

Include the actual model comparison table.

## Final Model

Explain:

```text
model
ROC-AUC
PR-AUC
precision
recall
F1
```

## Explainability

Include SHAP plots.

## API

Document endpoints.

## Docker

Explain how to run the container.

## MLflow

Explain how experiments are tracked.

## Testing

Show:

```bash
pytest
```

## Future Improvements

Mention:

```text
feature store
CI/CD
cloud deployment
advanced monitoring
automated retraining
model governance
```

---

# 52. Final Architecture

The completed system should look conceptually like:

```text
                    ┌──────────────────────┐
                    │ Home Credit Dataset  │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Data Validation      │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Feature Engineering  │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Preprocessing        │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Model Training       │
                    │ LR / RF / XGB / LGBM │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Model Evaluation     │
                    └──────────┬───────────┘
                               │
                 ┌─────────────┴──────────────┐
                 ▼                            ▼
       ┌──────────────────┐          ┌──────────────────┐
       │ SHAP             │          │ MLflow           │
       │ Explainability   │          │ Tracking/Registry│
       └──────────────────┘          └────────┬─────────┘
                                              │
                                              ▼
                                   ┌─────────────────────┐
                                   │ Production Model    │
                                   └──────────┬──────────┘
                                              │
                                              ▼
                                   ┌─────────────────────┐
                                   │ FastAPI             │
                                   │ /predict            │
                                   │ /explain            │
                                   └──────────┬──────────┘
                                              │
                                              ▼
                                   ┌─────────────────────┐
                                   │ Docker              │
                                   └──────────┬──────────┘
                                              │
                                              ▼
                                   ┌─────────────────────┐
                                   │ Monitoring          │
                                   │ Logging             │
                                   │ Drift Detection     │
                                   └─────────────────────┘
```

---

# 53. Final Acceptance Criteria

The project is considered complete only when all of the following are working.

## Data

* [ ] Dataset version recorded
* [ ] Data validation implemented
* [ ] No unexpected missing values
* [ ] Target distribution documented

## Feature Engineering

* [ ] DAYS_EMPLOYED_ANOM
* [ ] AGE_YEARS
* [ ] EMPLOYED_YEARS
* [ ] CREDIT_INCOME_RATIO
* [ ] ANNUITY_INCOME_RATIO
* [ ] INCOME_PER_PERSON

## Preprocessing

* [ ] Numerical imputation
* [ ] Categorical imputation
* [ ] Encoding
* [ ] Reproducible preprocessing pipeline
* [ ] No data leakage

## Modeling

* [ ] Logistic Regression baseline
* [ ] Random Forest
* [ ] XGBoost
* [ ] LightGBM
* [ ] Hyperparameter tuning
* [ ] Model comparison

## Evaluation

* [ ] ROC-AUC
* [ ] PR-AUC
* [ ] Precision
* [ ] Recall
* [ ] F1
* [ ] Confusion matrix
* [ ] ROC curve
* [ ] Precision-Recall curve

## Explainability

* [ ] SHAP global importance
* [ ] SHAP summary plot
* [ ] SHAP local explanation
* [ ] Top risk factors
* [ ] Explainable API response

## MLOps

* [ ] MLflow tracking
* [ ] MLflow artifacts
* [ ] Model registration
* [ ] Model versioning
* [ ] Reproducible training

## Deployment

* [ ] FastAPI
* [ ] `/health`
* [ ] `/model-info`
* [ ] `/predict`
* [ ] `/explain`
* [ ] Input validation
* [ ] Docker

## Quality

* [ ] Unit tests
* [ ] API tests
* [ ] Logging
* [ ] Error handling
* [ ] Configuration management
* [ ] `.env.example`
* [ ] `.gitignore`

## Monitoring

* [ ] Request metrics
* [ ] Latency
* [ ] Error tracking
* [ ] Prediction distribution
* [ ] Data drift concept/implementation
* [ ] Model drift concept/implementation

## Documentation

* [ ] README
* [ ] Architecture diagram
* [ ] EDA findings
* [ ] Feature engineering explanation
* [ ] Model comparison
* [ ] SHAP explanation
* [ ] API documentation
* [ ] Docker instructions
* [ ] MLflow instructions

---

# 54. Resume Validation

Only after the complete project is finished, calculate the actual results.

Potential resume metrics:

```text
ROC-AUC:
<actual measured value>

Top 5 SHAP feature contribution:
<actual measured value, if methodologically defensible>

Training/retraining time:
<actual measured baseline>

Training/retraining time with containerized pipeline:
<actual measured time>
```

Then update the resume.

Do NOT use estimated numbers.

---

# 55. Definition of "50% Faster Retraining"

The resume currently claims:

```text
cutting model retraining time by 50% versus the baseline notebook workflow
```

This claim must be measured.

Define:

```text
Baseline:
manual notebook-based training workflow

New:
reproducible scripted/containerized pipeline
```

Measure both using the same dataset and equivalent training configuration.

For example:

```text
baseline_time = X seconds
pipeline_time = Y seconds
```

Calculate:

```text
improvement =
(baseline_time - pipeline_time) / baseline_time * 100
```

Only claim 50% if the actual measurement supports it.

Document the benchmark methodology in:

```text
reports/metrics/retraining_benchmark.md
```

---

# 56. Final Deliverables

At the end, the repository should contain:

```text
1. Working ML training pipeline

2. EDA notebooks

3. Feature engineering code

4. Preprocessing pipeline

5. Multiple trained models

6. Final selected model

7. Model evaluation reports

8. SHAP explainability

9. MLflow experiment tracking

10. Registered model

11. FastAPI service

12. Docker image

13. Automated tests

14. Logging

15. Basic monitoring

16. Data/model drift approach

17. Reproducible retraining command

18. Professional README

19. Architecture documentation

20. Actual measured project metrics
```

---

# 57. Current Starting Point

The project is currently at:

```text
PHASE 2.2 — Missing Value Treatment
```

Completed:

```text
Phase 0 ✅
Phase 1 ✅
Phase 2.1 ✅
Phase 2.2 ✅
```

Current dataframe:

```python
app_train_model
```

Current state:

```text
Engineered features        ✅
Missing values handled     ✅
Numerical columns          95
Categorical columns        15
Missing values              0
```

---

# 58. IMMEDIATE NEXT TASK

Do NOT jump directly to advanced modeling.

First complete Phase 2.3.

Run:

```python
categorical_cols = app_train_model.select_dtypes(
    include=["object"]
).columns

print(categorical_cols.tolist())
```

Then:

```python
app_train_encoded = pd.get_dummies(
    app_train_model,
    columns=categorical_cols,
    drop_first=True
)
```

Then:

```python
X = app_train_encoded.drop(columns=["TARGET"])
y = app_train_encoded["TARGET"]
```

Then:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

Verify:

```python
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("\nTrain distribution:")
print(y_train.value_counts(normalize=True))

print("\nTest distribution:")
print(y_test.value_counts(normalize=True))
```

---

# 59. How GitHub Copilot Should Work

Do not implement the entire project blindly in one step.

Work phase by phase.

For each phase:

1. Inspect the existing repository.
2. Inspect existing code before modifying it.
3. Preserve working functionality.
4. Implement only the current phase.
5. Run tests/checks.
6. Explain what was changed.
7. Show commands to verify it.
8. Wait for validation before moving to the next major phase.

Do not overwrite existing notebooks or code unnecessarily.

If functionality already exists, improve/refactor it instead of duplicating it.

---

# 60. Mentorship Requirement

The developer is relatively new to Data Science/ML.

Therefore, when implementing each phase, explain:

```text
WHAT we are doing
WHY we are doing it
HOW it works
WHAT the result means
```

Do not simply generate code without explanation.

For important ML concepts, explain them with simple examples.

Important concepts to teach throughout the project:

```text
Features
Target
Train/Test Split
Data Leakage
Class Imbalance
Logistic Regression
ROC-AUC
PR-AUC
Precision
Recall
F1
Threshold
Cross Validation
Hyperparameter Tuning
Boosting
XGBoost
LightGBM
SHAP
MLflow
Model Registry
Inference
REST API
Docker
Data Drift
Model Drift
```

---

# 61. Final Goal

The final repository should demonstrate that the developer understands not only how to train a machine learning model, but how to build and operate a complete ML system:

```text
                    DATA SCIENCE
                         +
                    MACHINE LEARNING
                         +
                    EXPLAINABILITY
                         +
                       MLOps
                         +
                      DEPLOYMENT
                         +
                     MONITORING
```

The finished project should be strong enough to discuss during interviews for:

```text
Machine Learning Engineer
ML Engineer
Data Scientist
Python Developer
Backend Developer
MLOps Engineer
Software Engineer
```

The implementation must prioritize correctness, reproducibility, explainability, and production-quality engineering over artificially achieving a particular resume metric.
