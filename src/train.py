"""Model training, leakage-free CV, Optuna tuning, and isotonic calibration."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data_processing import (
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DATA_PATH,
    create_preprocessor,
    get_feature_names,
    prepare_data,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def calculate_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Calculate Kolmogorov-Smirnov (KS) statistic between default and non-default classes."""
    try:
        bads = y_prob[y_true == 1]
        goods = y_prob[y_true == 0]
        if len(bads) == 0 or len(goods) == 0:
            return 0.0
        return round(float(ks_2samp(bads, goods).statistic), 4)
    except Exception as exc:
        logger.warning("Error calculating KS statistic: %s", str(exc))
        return 0.0


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Calculate credit risk classification, ranking, and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    ks = calculate_ks_statistic(y_true, y_prob)
    brier = float(brier_score_loss(y_true, y_prob))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "roc_auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "ks_statistic": round(ks, 4),
        "brier_score": round(brier, 4),
        "f1_score": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "accuracy": round(acc, 4),
        "threshold": round(float(threshold), 4),
        "confusion_matrix": cm,
    }


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find decision threshold maximizing F1-score on out-of-fold probabilities."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.15, 0.85, 71):
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 4)


def compute_expected_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
) -> float:
    """Compute average financial misclassification cost per applicant (FN=5x FP by default)."""
    y_pred = (y_prob >= threshold).astype(int)
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    return float((fn * cost_fn + fp * cost_fp) / max(len(y_true), 1))


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
) -> float:
    """Find threshold minimizing expected credit loss (default: FN costs 5x FP)."""
    best_t, best_cost = 0.5, float("inf")
    for t in np.linspace(0.05, 0.85, 81):
        cost = compute_expected_cost(y_true, y_prob, float(t), cost_fn=cost_fn, cost_fp=cost_fp)
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return round(best_t, 4)


def benchmark_missing_strategies(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    xgb_estimator: XGBClassifier,
    n_splits: int = 5,
) -> List[Dict[str, Any]]:
    """Compare Median+Indicator vs Native NaN handling for XGBoost on 5-fold CV."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    configs = [
        ("Mediana + Indicador de Nulo", True),
        ("NaN Nativo (XGBoost)", False),
    ]
    results: List[Dict[str, Any]] = []
    for label, impute_flag in configs:
        aucs, prs, recalls, briers = [], [], [], []
        for train_idx, val_idx in skf.split(X_train, y_train):
            pipe = Pipeline(
                steps=[
                    ("preprocessor", create_preprocessor(impute_numeric=impute_flag)),
                    ("classifier", clone(xgb_estimator)),
                ]
            )
            pipe.fit(X_train.iloc[train_idx], y_train[train_idx])
            probs = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            m = evaluate_predictions(y_train[val_idx], probs)
            aucs.append(m["roc_auc"])
            prs.append(m["pr_auc"])
            recalls.append(m["recall"])
            briers.append(m["brier_score"])
        results.append(
            {
                "strategy": label,
                "roc_auc": round(float(np.mean(aucs)), 4),
                "pr_auc": round(float(np.mean(prs)), 4),
                "recall_at_050": round(float(np.mean(recalls)), 4),
                "brier_score": round(float(np.mean(briers)), 4),
            }
        )
    return results


def get_candidate_models(scale_pos_weight: float = 3.0) -> Dict[str, Any]:
    """Define candidate models for credit risk scoring."""
    return {
        "Logistic Regression (Baseline)": LogisticRegression(
            max_iter=1000,
            C=0.5,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            random_state=42,
            verbosity=-1,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }


def cross_validate_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    models: Dict[str, Any] | None = None,
    n_splits: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute leakage-free Stratified K-Fold CV wrapping preprocessor inside Pipeline."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    pos_count = int(np.sum(y_train == 1))
    neg_count = int(np.sum(y_train == 0))
    scale_pos = float(neg_count / max(pos_count, 1))

    candidate_models = models if models is not None else get_candidate_models(scale_pos_weight=scale_pos)
    cv_records: List[Dict[str, Any]] = []

    for model_name, model in candidate_models.items():
        logger.info("Starting %d-fold leakage-free CV for %s...", n_splits, model_name)
        fold_auc, fold_pr, fold_ks, fold_brier, fold_f1, fold_prec, fold_rec = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )

        for train_idx, val_idx in skf.split(X_train, y_train):
            X_f_train, X_f_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_f_train, y_f_val = y_train[train_idx], y_train[val_idx]

            pipe = Pipeline(
                steps=[
                    ("preprocessor", create_preprocessor()),
                    ("classifier", clone(model)),
                ]
            )
            pipe.fit(X_f_train, y_f_train)
            val_probs = pipe.predict_proba(X_f_val)[:, 1]

            metrics = evaluate_predictions(y_f_val, val_probs)
            fold_auc.append(metrics["roc_auc"])
            fold_pr.append(metrics["pr_auc"])
            fold_ks.append(metrics["ks_statistic"])
            fold_brier.append(metrics["brier_score"])
            fold_f1.append(metrics["f1_score"])
            fold_prec.append(metrics["precision"])
            fold_rec.append(metrics["recall"])

        cv_records.append(
            {
                "Model": model_name,
                "ROC-AUC (Mean)": round(float(np.mean(fold_auc)), 4),
                "ROC-AUC (Std)": round(float(np.std(fold_auc)), 4),
                "PR-AUC": round(float(np.mean(fold_pr)), 4),
                "KS Statistic": round(float(np.mean(fold_ks)), 4),
                "Brier Score": round(float(np.mean(fold_brier)), 4),
                "F1-Score": round(float(np.mean(fold_f1)), 4),
                "Precision": round(float(np.mean(fold_prec)), 4),
                "Recall": round(float(np.mean(fold_rec)), 4),
            }
        )

    benchmark_df = pd.DataFrame(cv_records).sort_values(by="ROC-AUC (Mean)", ascending=False)
    return benchmark_df, candidate_models


def tune_xgboost_optuna(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_trials: int = 15,
) -> Dict[str, Any]:
    """Tune XGBoost hyperparameters with Optuna using leakage-free Pipelines inside CV."""
    logger.info("Initiating Optuna hyperparameter tuning for XGBoost (%d trials)...", n_trials)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 350, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
            "subsample": trial.suggest_float("subsample", 0.70, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.70, 0.95),
            "gamma": trial.suggest_float("gamma", 0.0, 2.5),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
        }
        auc_scores = []
        for train_idx, val_idx in skf.split(X_train, y_train):
            pipe = Pipeline(
                steps=[
                    ("preprocessor", create_preprocessor()),
                    ("classifier", XGBClassifier(**params)),
                ]
            )
            pipe.fit(X_train.iloc[train_idx], y_train[train_idx])
            probs = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            auc_scores.append(roc_auc_score(y_train[val_idx], probs))
        return float(np.mean(auc_scores))

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    logger.info("Optuna Best Trial ROC-AUC: %.4f with params: %s", study.best_value, study.best_params)

    best_params = study.best_params.copy()
    best_params["eval_metric"] = "logloss"
    best_params["random_state"] = 42
    best_params["n_jobs"] = -1
    return best_params


def train_pipeline(
    data_path: str | Path = RAW_DATA_PATH,
    output_dir: str | Path = MODELS_DIR,
    run_optuna: bool = True,
) -> Dict[str, Any]:
    """Execute leakage-free training, tuning, isotonic calibration, and artifact persistence."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Leakage-free split + row-wise feature engineering
    X_train, X_test, y_train, y_test = prepare_data(data_path)
    X_train.assign(loan_status=y_train).to_csv(PROCESSED_DIR / "train.csv", index=False)
    X_test.assign(loan_status=y_test).to_csv(PROCESSED_DIR / "test.csv", index=False)

    # 2. Tune XGBoost inside leakage-free CV, then benchmark all models on 5 folds
    models = get_candidate_models()
    if run_optuna:
        best_xgb_params = tune_xgboost_optuna(X_train, y_train.values, n_trials=15)
        models["XGBoost (Optuna Tuned)"] = XGBClassifier(**best_xgb_params)
    else:
        models["XGBoost (Optuna Tuned)"] = clone(models["XGBoost"])

    benchmark_df, _ = cross_validate_models(
        X_train=X_train,
        y_train=y_train.values,
        models=models,
        n_splits=5,
    )
    print("\n" + "=" * 92)
    print("CROSS-VALIDATION BENCHMARK RESULTS (5-FOLD STRATIFIED, LEAKAGE-FREE)")
    print("=" * 92)
    print(benchmark_df.to_string(index=False))
    print("=" * 92 + "\n")

    # 3. Fit final preprocessor strictly on full X_train
    preprocessor = create_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = get_feature_names(preprocessor)

    # 4. Fit Baseline Logistic Regression
    baseline_lr = clone(models["Logistic Regression (Baseline)"])
    baseline_lr.fit(X_train_proc, y_train.values)
    baseline_probs = baseline_lr.predict_proba(X_test_proc)[:, 1]
    baseline_test_metrics = evaluate_predictions(y_test.values, baseline_probs)
    joblib.dump(baseline_lr, out_path / "logistic_baseline.joblib")

    # 5. Calibrated Champion XGBoost (Isotonic 5-fold calibration for true PD)
    base_xgb = clone(models["XGBoost (Optuna Tuned)"])
    calibrated_xgb = CalibratedClassifierCV(
        estimator=base_xgb,
        method="isotonic",
        cv=5,
    )
    logger.info("Fitting Isotonic-Calibrated Champion XGBoost...")
    calibrated_xgb.fit(X_train_proc, y_train.values)

    # Optimal F1 and Financial-Cost (FN=5x FP) thresholds learned on OOF training predictions
    oof_probs = cross_val_predict(
        clone(models["XGBoost (Optuna Tuned)"]),
        X_train_proc,
        y_train.values,
        cv=5,
        method="predict_proba",
    )[:, 1]
    opt_threshold = find_optimal_f1_threshold(y_train.values, oof_probs)
    cost_threshold = find_cost_optimal_threshold(y_train.values, oof_probs, cost_fn=5.0, cost_fp=1.0)

    missingness_benchmark = benchmark_missing_strategies(
        X_train, y_train.values, models["XGBoost (Optuna Tuned)"]
    )

    xgb_test_probs = calibrated_xgb.predict_proba(X_test_proc)[:, 1]
    xgb_test_metrics = evaluate_predictions(y_test.values, xgb_test_probs, threshold=0.50)
    xgb_test_opt_metrics = evaluate_predictions(y_test.values, xgb_test_probs, threshold=opt_threshold)
    xgb_test_cost_metrics = evaluate_predictions(y_test.values, xgb_test_probs, threshold=cost_threshold)
    xgb_test_cost_metrics["avg_cost_5to1_at_threshold"] = round(
        compute_expected_cost(y_test.values, xgb_test_probs, cost_threshold, 5.0, 1.0), 4
    )
    xgb_test_metrics["avg_cost_5to1_at_threshold"] = round(
        compute_expected_cost(y_test.values, xgb_test_probs, 0.50, 5.0, 1.0), 4
    )

    print("\n" + "=" * 80)
    print("CHAMPION MODEL (CALIBRATED XGBOOST) EVALUATION ON UNSEEN TEST SET")
    print("=" * 80)
    for k, v in xgb_test_metrics.items():
        print(f"  {k:26s}: {v}")
    print(f"  optimal_f1_threshold      : {opt_threshold} (F1={xgb_test_opt_metrics['f1_score']}, Recall={xgb_test_opt_metrics['recall']})")
    print(f"  cost_optimal_threshold    : {cost_threshold} (Recall={xgb_test_cost_metrics['recall']}, Cost={xgb_test_cost_metrics['avg_cost_5to1_at_threshold']})")
    print("=" * 80 + "\n")

    # 6. Persist artifacts
    joblib.dump(calibrated_xgb, out_path / "best_model.joblib")
    joblib.dump(preprocessor, out_path / "preprocessor.joblib")

    metadata = {
        "champion_model": "XGBoost (Optuna Tuned + Isotonic Calibrated)",
        "test_metrics": xgb_test_metrics,
        "test_metrics_optimal_threshold": xgb_test_opt_metrics,
        "test_metrics_cost_optimal": xgb_test_cost_metrics,
        "baseline_test_metrics": baseline_test_metrics,
        "cv_benchmark": benchmark_df.to_dict(orient="records"),
        "missingness_benchmark": missingness_benchmark,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
    }

    with open(out_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(out_path / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)

    logger.info("Successfully persisted all production artifacts to %s", out_path)
    return metadata


if __name__ == "__main__":
    train_pipeline()
