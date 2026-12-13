"""Production inference and explainability module for Credit Risk Evaluator."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
import shap

from src.data_processing import MODELS_DIR, PROJECT_ROOT, engineer_features

logger = logging.getLogger(__name__)

BASE_DIR = str(PROJECT_ROOT)

FEATURE_TRANSLATIONS: Dict[str, str] = {
    "person_age": "Idade do Proponente (anos)",
    "person_income": "Renda Anual (US$)",
    "person_emp_length": "Tempo de Emprego (anos)",
    "loan_amnt": "Valor do Empréstimo Solicitado (US$)",
    "loan_int_rate": "Taxa de Juros Anual (%)",
    "loan_percent_income": "Comprometimento da Renda (Loan/Income)",
    "cb_person_cred_hist_length": "Tempo de Histórico de Crédito (anos)",
    "cred_hist_to_age_ratio": "Maturidade Financeira Relativa",
    "debt_burden_index": "Índice de Carga Financeira",
    "person_home_ownership_OTHER": "Moradia: Outro",
    "person_home_ownership_OWN": "Moradia: Imóvel Próprio",
    "person_home_ownership_RENT": "Moradia: Alugado",
    "loan_intent_EDUCATION": "Finalidade: Educação",
    "loan_intent_HOMEIMPROVEMENT": "Finalidade: Reforma Residencial",
    "loan_intent_MEDICAL": "Finalidade: Despesas Médicas",
    "loan_intent_PERSONAL": "Finalidade: Despesas Pessoais",
    "loan_intent_VENTURE": "Finalidade: Empreendimento/Negócios",
    "cb_person_default_on_file_Y": "Histórico de Inadimplência Registrado",
    "missingindicator_person_emp_length": "Tempo de Emprego Não Informado",
    "missingindicator_loan_int_rate": "Taxa de Juros Não Informada",
    "missingindicator_debt_burden_index": "Carga Financeira Sem Taxa Informada",
}


def get_risk_tier(probability: float) -> Dict[str, str]:
    """Map calibrated default probability to credit risk grade and action."""
    if probability < 0.10:
        return {
            "grade": "A",
            "tier_name": "Baixo Risco (Prime)",
            "color": "#10B981",
            "badge_color": "green",
            "recommendation": "Aprovação Automática com taxas de juros competitivas.",
            "loss_provision": "Provisão mínima (PCLD ~1.5%)",
        }
    elif probability < 0.25:
        return {
            "grade": "B",
            "tier_name": "Risco Moderado (Regular)",
            "color": "#3B82F6",
            "badge_color": "blue",
            "recommendation": "Aprovação Padrão sujeita à comprovação de renda.",
            "loss_provision": "Provisão moderada (PCLD ~5.0%)",
        }
    elif probability < 0.50:
        return {
            "grade": "C",
            "tier_name": "Alto Risco (Atenção)",
            "color": "#F59E0B",
            "badge_color": "orange",
            "recommendation": "Encaminhar para Comitê de Crédito / Exigir garantias reais.",
            "loss_provision": "Provisão elevada (PCLD ~20.0%)",
        }
    else:
        return {
            "grade": "D",
            "tier_name": "Risco Crítico (Subprime)",
            "color": "#EF4444",
            "badge_color": "red",
            "recommendation": "Recusa Recomendada. Alta probabilidade de default.",
            "loss_provision": "Provisão integral (PCLD > 50.0%)",
        }


class RiskEvaluator:
    """Credit risk evaluator wrapping preprocessor, calibrated model, and SHAP explainer."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        preprocessor_path: Optional[Union[str, Path]] = None,
        feature_names_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else MODELS_DIR / "best_model.joblib"
        self.preprocessor_path = (
            Path(preprocessor_path) if preprocessor_path else MODELS_DIR / "preprocessor.joblib"
        )
        self.feature_names_path = (
            Path(feature_names_path) if feature_names_path else MODELS_DIR / "feature_names.json"
        )

        self.model: Any = None
        self.preprocessor: Any = None
        self.feature_names: List[str] = []
        self.explainer: Optional[Any] = None

        self._load_artifacts()

    def _resolve_shap_estimator(self) -> Any:
        """Unwrap CalibratedClassifierCV to obtain the underlying tree estimator for SHAP."""
        if hasattr(self.model, "calibrated_classifiers_") and self.model.calibrated_classifiers_:
            return self.model.calibrated_classifiers_[0].estimator
        return self.model

    def _load_artifacts(self) -> None:
        """Load model, preprocessor, and initialize SHAP explainer."""
        try:
            logger.info("Loading evaluator artifacts from %s", self.model_path.parent)
            self.model = joblib.load(self.model_path)
            self.preprocessor = joblib.load(self.preprocessor_path)

            if self.feature_names_path.exists():
                with open(self.feature_names_path, "r", encoding="utf-8") as f:
                    self.feature_names = json.load(f)

            base_estimator = self._resolve_shap_estimator()
            model_type = type(base_estimator).__name__
            logger.info("Initializing SHAP explainer for %s", model_type)

            if any(tag in model_type for tag in ("XGB", "LGBM", "Forest")):
                self.explainer = shap.TreeExplainer(base_estimator)
            else:
                self.explainer = shap.Explainer(base_estimator)

            logger.info("Evaluator ready for online and batch inference.")
        except Exception as exc:
            logger.error("Failed to load artifacts: %s", str(exc))
            raise RuntimeError(f"Could not load credit evaluator artifacts: {exc}") from exc

    def _format_single_result(
        self,
        prob: float,
        processed_vector: np.ndarray,
        raw_row: Dict[str, Any],
    ) -> Dict[str, Any]:
        prob_clipped = float(np.clip(prob, 0.0001, 0.9999))
        tier_info = get_risk_tier(prob_clipped)
        shap_details = self._explain_instance(processed_vector)
        return {
            "default_probability": round(prob_clipped, 4),
            "default_percentage": round(prob_clipped * 100, 2),
            "risk_grade": tier_info["grade"],
            "tier_name": tier_info["tier_name"],
            "tier_color": tier_info["color"],
            "recommendation": tier_info["recommendation"],
            "loss_provision": tier_info["loss_provision"],
            "shap_explanation": shap_details,
            "raw_features": raw_row,
        }

    def predict_batch(self, input_data: Union[pd.DataFrame, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Evaluate a batch of applicants and return one risk dictionary per row."""
        df_input = pd.DataFrame(input_data) if isinstance(input_data, list) else input_data.copy()
        if df_input.empty:
            return []

        df_feat = engineer_features(df_input)
        X_proc = self.preprocessor.transform(df_feat)

        try:
            probs = self.model.predict_proba(X_proc)[:, 1]
        except Exception:
            probs = self.model.predict(X_proc)

        return [
            self._format_single_result(float(probs[i]), X_proc[i], df_feat.iloc[i].to_dict())
            for i in range(len(df_feat))
        ]

    def predict(
        self, input_data: Union[pd.DataFrame, Dict[str, Any]]
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """Evaluate a single applicant (returns dict) or multi-row DataFrame (returns list of dicts)."""
        if isinstance(input_data, dict):
            return self.predict_batch([input_data])[0]
        if len(input_data) == 1:
            return self.predict_batch(input_data)[0]
        return self.predict_batch(input_data)

    def _explain_instance(self, processed_vector: np.ndarray) -> Dict[str, Any]:
        """Compute SHAP attribution for a single preprocessed observation vector."""
        try:
            vec_2d = processed_vector.reshape(1, -1)
            raw_shap = self.explainer(vec_2d)

            if len(raw_shap.values.shape) == 3:
                vals = raw_shap.values[0, :, 1]
                base_val = float(raw_shap.base_values[0, 1])
            else:
                vals = raw_shap.values[0]
                base_val = float(raw_shap.base_values[0])

            features = self.feature_names if self.feature_names else [f"f_{i}" for i in range(len(vals))]

            impacts = []
            for feat, val, feat_val in zip(features, vals, processed_vector):
                label_pt = FEATURE_TRANSLATIONS.get(feat, feat)
                impacts.append(
                    {
                        "feature": feat,
                        "label": label_pt,
                        "shap_value": round(float(val), 4),
                        "feature_value": round(float(feat_val), 3),
                        "impact_direction": "Aumenta Risco" if val > 0 else "Reduz Risco",
                    }
                )

            impacts_sorted = sorted(impacts, key=lambda x: abs(x["shap_value"]), reverse=True)
            risk_drivers = [item for item in impacts_sorted if item["shap_value"] > 0][:5]
            risk_mitigators = [item for item in impacts_sorted if item["shap_value"] < 0][:5]

            return {
                "base_value": round(base_val, 4),
                "all_features": impacts_sorted,
                "top_risk_drivers": risk_drivers,
                "top_risk_mitigators": risk_mitigators,
            }
        except Exception as exc:
            logger.warning("SHAP computation failed: %s. Returning fallback nulls.", str(exc))
            return {
                "base_value": 0.0,
                "all_features": [],
                "top_risk_drivers": [],
                "top_risk_mitigators": [],
            }


if __name__ == "__main__":
    evaluator = RiskEvaluator()
    sample_applicant = {
        "person_age": 28,
        "person_income": 45000,
        "person_home_ownership": "RENT",
        "person_emp_length": 3.0,
        "loan_intent": "DEBTCONSOLIDATION",
        "loan_amnt": 15000,
        "loan_int_rate": 14.5,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 4,
    }
    result = evaluator.predict(sample_applicant)
    print("=" * 60)
    print("SAMPLE EVALUATION RESULT:")
    print("Default Probability:", f"{result['default_percentage']}%")
    print("Rating Grade:", result["risk_grade"], "-", result["tier_name"])
    print("Recommendation:", result["recommendation"])
    print("=" * 60)
