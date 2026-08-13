import numpy as np
import pandas as pd
import pytest

from src.features.feature_engineering import add_engineered_features, get_high_missing_columns


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3, 4, 5],
        "TARGET": [0, 1, 0, 1, 0],
        "DAYS_BIRTH": [-10950, -15330, -20075, -12775, -18250],
        "DAYS_EMPLOYED": [365243, -1095, -2190, 365243, -730],
        "AMT_CREDIT": [100_000.0, 200_000.0, 300_000.0, 150_000.0, 250_000.0],
        "AMT_INCOME_TOTAL": [50_000.0, 60_000.0, 75_000.0, 45_000.0, 80_000.0],
        "AMT_ANNUITY": [5_000.0, 6_000.0, 7_500.0, 4_500.0, 8_000.0],
        "CNT_FAM_MEMBERS": [2.0, 3.0, 4.0, 0.0, 1.0],
    })


def test_days_employed_anom_flag(sample_df):
    result = add_engineered_features(sample_df)
    assert result["DAYS_EMPLOYED_ANOM"].iloc[0] == 1
    assert result["DAYS_EMPLOYED_ANOM"].iloc[1] == 0
    assert result["DAYS_EMPLOYED_ANOM"].iloc[3] == 1


def test_days_employed_anom_replaced_with_nan(sample_df):
    result = add_engineered_features(sample_df)
    assert pd.isna(result["DAYS_EMPLOYED"].iloc[0])
    assert pd.isna(result["DAYS_EMPLOYED"].iloc[3])
    assert not pd.isna(result["DAYS_EMPLOYED"].iloc[1])


def test_age_years_is_positive(sample_df):
    result = add_engineered_features(sample_df)
    assert (result["AGE_YEARS"] > 0).all()


def test_age_years_values(sample_df):
    result = add_engineered_features(sample_df)
    expected = np.abs(sample_df["DAYS_BIRTH"].values) / 365
    np.testing.assert_allclose(result["AGE_YEARS"].values, expected)


def test_employed_years_nan_when_anomalous(sample_df):
    result = add_engineered_features(sample_df)
    assert pd.isna(result["EMPLOYED_YEARS"].iloc[0])
    assert pd.isna(result["EMPLOYED_YEARS"].iloc[3])
    assert not pd.isna(result["EMPLOYED_YEARS"].iloc[1])


def test_credit_income_ratio(sample_df):
    result = add_engineered_features(sample_df)
    expected = sample_df["AMT_CREDIT"].values / sample_df["AMT_INCOME_TOTAL"].values
    np.testing.assert_allclose(result["CREDIT_INCOME_RATIO"].values, expected)


def test_annuity_income_ratio(sample_df):
    result = add_engineered_features(sample_df)
    expected = sample_df["AMT_ANNUITY"].values / sample_df["AMT_INCOME_TOTAL"].values
    np.testing.assert_allclose(result["ANNUITY_INCOME_RATIO"].values, expected)


def test_income_per_person_zero_family_is_nan(sample_df):
    result = add_engineered_features(sample_df)
    assert pd.isna(result["INCOME_PER_PERSON"].iloc[3])


def test_income_per_person_normal(sample_df):
    result = add_engineered_features(sample_df)
    assert result["INCOME_PER_PERSON"].iloc[0] == 50_000.0 / 2.0


def test_original_dataframe_not_modified(sample_df):
    original_cols = sample_df.columns.tolist()
    original_days_employed = sample_df["DAYS_EMPLOYED"].copy()
    add_engineered_features(sample_df)
    assert sample_df.columns.tolist() == original_cols
    pd.testing.assert_series_equal(sample_df["DAYS_EMPLOYED"], original_days_employed)


def test_get_high_missing_columns_above_threshold():
    df = pd.DataFrame({
        "A": [1, None, None, None, None],   # 80% missing
        "B": [1, 2, None, 4, 5],            # 20% missing
        "C": [1, 2, 3, 4, 5],               # 0% missing
    })
    cols = get_high_missing_columns(df, threshold=0.65)
    assert "A" in cols
    assert "B" not in cols
    assert "C" not in cols


def test_get_high_missing_columns_below_threshold():
    df = pd.DataFrame({"X": [None, None, 1, 1, 1]})  # 40% missing
    cols = get_high_missing_columns(df, threshold=0.65)
    assert "X" not in cols
