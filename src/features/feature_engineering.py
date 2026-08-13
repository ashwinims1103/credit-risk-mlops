import numpy as np
import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all domain-specific engineered features. No statistics are learned — safe before train/test split."""
    df = df.copy()

    # 365243 is a sentinel value meaning employment duration is unknown
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

    df["AGE_YEARS"] = np.abs(df["DAYS_BIRTH"]) / 365
    df["EMPLOYED_YEARS"] = np.abs(df["DAYS_EMPLOYED"]) / 365  # NaN where anomalous

    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]

    # Protect against division by zero; imputer fills the resulting NaN later
    fam = df["CNT_FAM_MEMBERS"].replace(0, np.nan)
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / fam

    return df


def get_high_missing_columns(df: pd.DataFrame, threshold: float = 0.65) -> list:
    """Return column names where the fraction of missing values exceeds threshold."""
    missing_frac = df.isnull().mean()
    return missing_frac[missing_frac > threshold].index.tolist()
