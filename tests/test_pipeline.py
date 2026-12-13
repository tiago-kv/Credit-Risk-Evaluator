"""Unit and integration tests for Credit Risk Evaluator pipeline.

Uses self-contained synthetic fixtures in ``tmp_path`` so CI runs cleanly without
requiring large external data files, while also validating leakage prevention,
calibration, batch inference, SHAP explanations, and Streamlit app helpers.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from src.data_processing import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    create_preprocessor,
    engineer_features,
    get_feature_names,
    load_raw_data,
    prepare_data,
)
from src.predict import RiskEvaluator, get_risk_tier
from src.train import (
    calculate_ks_statistic,
    compute_expected_cost,
    evaluate_predictions,
    find_cost_optimal_threshold,
)


@pytest.fixture(scope="session")
def synthetic_csv_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a realistic synthetic credit dataset in a temporary directory."""
    rng = np.random.default_rng(42)
    n = 240
    incomes = rng.integers(18000, 140000, size=n).astype(float)
    loan_amnt = rng.integers(2000, 28000, size=n).astype(float)
    int_rate = rng.uniform(6.0, 23.0, size=n).round(2)
    int_rate[::25] = np.nan  # deliberate missing values to verify zero leakage
    default_flag = np.where((int_rate > 16.0) | (loan_amnt / incomes > 0.30), "Y", "N")
    risk_score = 0.08 * np.nan_to_num(int_rate, nan=12.0) + 3.0 * (loan_amnt / incomes) + (default_flag == "Y") * 1.1
    y = (risk_score > np.median(risk_score)).astype(int)

    df = pd.DataFrame(
        {
            "person_age": rng.integers(20, 65, size=n),
            "person_income": incomes,
            "person_home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE", "OTHER"], size=n),
            "person_emp_length": rng.uniform(0.0, 20.0, size=n).round(1),
            "loan_intent": rng.choice(
                ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"],
                size=n,
            ),
            "loan_amnt": loan_amnt,
            "loan_int_rate": int_rate,
            "loan_status": y,
            "loan_percent_income": np.round(loan_amnt / incomes, 4),
            "cb_person_default_on_file": default_flag,
            "cb_person_cred_hist_length": rng.integers(1, 20, size=n),
        }
    )
    csv_path = tmp_path_factory.mktemp("credit_data") / "synthetic_credit.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture(scope="session")
def trained_synthetic_evaluator(
    synthetic_csv_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> RiskEvaluator:
    """Train a lightweight calibrated XGBoost evaluator on the synthetic dataset."""
    X_train, _, y_train, _ = prepare_data(synthetic_csv_path)
    preprocessor = create_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    feature_names = get_feature_names(preprocessor)

    base_xgb = XGBClassifier(
        n_estimators=20,
        max_depth=3,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
    )
    cal_model = CalibratedClassifierCV(estimator=base_xgb, method="isotonic", cv=3)
    cal_model.fit(X_train_proc, y_train.values)

    model_dir = tmp_path_factory.mktemp("credit_models")
    model_path = model_dir / "best_model.joblib"
    prep_path = model_dir / "preprocessor.joblib"
    names_path = model_dir / "feature_names.json"

    joblib.dump(cal_model, model_path)
    joblib.dump(preprocessor, prep_path)
    names_path.write_text(pd.Series(feature_names).to_json(orient="values"), encoding="utf-8")

    return RiskEvaluator(
        model_path=model_path,
        preprocessor_path=prep_path,
        feature_names_path=names_path,
    )


@pytest.fixture(scope="session")
def sample_applicant_prime() -> dict:
    return {
        "person_age": 45,
        "person_income": 120000,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 15.0,
        "loan_intent": "HOMEIMPROVEMENT",
        "loan_amnt": 10000,
        "loan_int_rate": 7.5,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 12,
    }


@pytest.fixture(scope="session")
def sample_applicant_subprime() -> dict:
    return {
        "person_age": 22,
        "person_income": 18000,
        "person_home_ownership": "RENT",
        "person_emp_length": 0.5,
        "loan_intent": "DEBTCONSOLIDATION",
        "loan_amnt": 15000,
        "loan_int_rate": 21.0,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 2,
    }


def test_data_loading_and_leakage_free_split(synthetic_csv_path: Path) -> None:
    df = load_raw_data(synthetic_csv_path)
    assert not df.empty
    assert set(df["loan_status"].unique()).issubset({0, 1})

    X_train, X_test, _, _ = prepare_data(synthetic_csv_path)
    assert set(NUMERICAL_FEATURES + CATEGORICAL_FEATURES) == set(X_train.columns)
    # Missing loan_int_rate must remain NaN before pipeline imputation (zero leakage)
    assert X_train["debt_burden_index"].isna().any() or X_test["debt_burden_index"].isna().any()


def test_feature_engineering_row_wise() -> None:
    df_sample = pd.DataFrame(
        [
            {
                "person_age": 30,
                "person_income": 60000,
                "person_home_ownership": "RENT",
                "person_emp_length": 5.0,
                "loan_intent": "PERSONAL",
                "loan_amnt": 12000,
                "loan_int_rate": np.nan,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 6,
            }
        ]
    )
    df_feat = engineer_features(df_sample)
    assert df_feat["loan_percent_income"].iloc[0] == round(12000 / 60000, 4)
    assert 0.0 <= df_feat["cred_hist_to_age_ratio"].iloc[0] <= 1.0
    assert pd.isna(df_feat["debt_burden_index"].iloc[0])


def test_preprocessor_pipeline(synthetic_csv_path: Path) -> None:
    X_train, X_test, _, _ = prepare_data(synthetic_csv_path)
    preprocessor = create_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    assert X_train_proc.shape[0] == len(X_train)
    assert X_test_proc.shape[0] == len(X_test)
    assert X_train_proc.shape[1] == X_test_proc.shape[1]
    assert not np.isnan(X_train_proc).any()
    assert not np.isnan(X_test_proc).any()
    feat_names = get_feature_names(preprocessor)
    assert any(name.startswith("missingindicator_") for name in feat_names)


def test_cost_optimal_threshold() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.25, 0.40, 0.22, 0.80])
    thr = find_cost_optimal_threshold(y_true, y_prob, cost_fn=5.0, cost_fp=1.0)
    assert thr < 0.50
    assert compute_expected_cost(y_true, y_prob, thr) <= compute_expected_cost(y_true, y_prob, 0.50)


def test_metrics_and_ks_statistic() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.15, 0.85, 0.9, 0.95])
    assert calculate_ks_statistic(y_true, y_prob) == 1.0

    metrics = evaluate_predictions(y_true, y_prob, threshold=0.5)
    for key in ("roc_auc", "pr_auc", "ks_statistic", "brier_score", "confusion_matrix"):
        assert key in metrics
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0


def test_risk_tier_mapping() -> None:
    assert get_risk_tier(0.05)["grade"] == "A"
    assert get_risk_tier(0.18)["grade"] == "B"
    assert get_risk_tier(0.35)["grade"] == "C"
    assert get_risk_tier(0.75)["grade"] == "D"


def test_single_missing_and_batch_inference(
    trained_synthetic_evaluator: RiskEvaluator,
    sample_applicant_prime: dict,
    sample_applicant_subprime: dict,
) -> None:
    res_prime = trained_synthetic_evaluator.predict(sample_applicant_prime)
    res_subprime = trained_synthetic_evaluator.predict(sample_applicant_subprime)

    assert 0.0 <= res_prime["default_probability"] <= 1.0
    assert res_subprime["default_probability"] > res_prime["default_probability"]
    assert len(res_subprime["shap_explanation"]["all_features"]) > 0

    # Single-row inference with missing interest rate must not crash
    missing_rate = {**sample_applicant_prime, "loan_int_rate": np.nan}
    res_missing = trained_synthetic_evaluator.predict(missing_rate)
    assert 0.0 <= res_missing["default_probability"] <= 1.0

    # Batch inference must return one dictionary per row
    batch_df = pd.DataFrame([sample_applicant_prime, sample_applicant_subprime])
    batch_results = trained_synthetic_evaluator.predict(batch_df)
    assert isinstance(batch_results, list)
    assert len(batch_results) == 2
    assert batch_results[1]["default_probability"] > batch_results[0]["default_probability"]


def test_streamlit_app_helpers_importable() -> None:
    from app.app import create_gauge_chart, create_shap_waterfall_chart, load_model_metrics

    fig_gauge = create_gauge_chart(18.5, "#3B82F6")
    assert fig_gauge is not None
    fig_shap = create_shap_waterfall_chart({"all_features": []})
    assert fig_shap is not None
    assert isinstance(load_model_metrics(), dict)
