# Credit Risk Evaluator & Decision Engine

[![CI](https://github.com/tiago-kv/tiago-kv-Credit-Risk-Evaluator-Decision-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/tiago-kv/tiago-kv-Credit-Risk-Evaluator-Decision-Engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn 1.6.1](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost & SHAP](https://img.shields.io/badge/ML-XGBoost%20%7C%20SHAP%20%7C%20Streamlit-1d4ed8)

Motor de decisão de risco de crédito que estima a **Probabilidade de Default (PD)** calibrada, classifica operações em faixas de rating (**A–D**) com diretriz de provisão e gera explicações locais por cliente via **SHAP** em uma interface interativa **Streamlit** com simulador *What-If*.

---

## Principais Melhorias de Engenharia e Modelagem

- **Zero *Data Leakage*:** o split estratificado (`80% / 20%`) ocorre antes da engenharia de atributos, as features em `src/data_processing.py` são estritamente por linha (sem medianas globais), e `SimpleImputer`, `RobustScaler` e `OneHotEncoder` rodam encapsulados dentro de `sklearn.pipeline.Pipeline` em cada fold de validação cruzada e no tuning com Optuna.
- **Probabilidades Calibradas (PD Real):** o campeão **XGBoost (Optuna Tuned)** recebe **calibração isotônica em 5 folds (`CalibratedClassifierCV`)**, evitando distorção de log-odds antes do mapeamento de ratings e provisão (Brier Score = `0,1024` no conjunto de teste).
- **Inferência Unitária e em Lote + Explicabilidade:** `RiskEvaluator.predict()` em `src/predict.py` trata tanto requisições individuais (`dict`) quanto lotes (`DataFrame`), extraindo os vetores SHAP do estimador subjacente.

---

## Política de Ratings e Decisão

| Rating | Faixa de PD Calibrada | Perfil | Diretriz de Política |
| :---: | :---: | :--- | :--- |
| **A** | `PD < 10,0%` | Baixo Risco (Prime) | Aprovação automática com taxas competitivas |
| **B** | `10,0% ≤ PD < 25,0%` | Risco Moderado (Regular) | Aprovação padrão com comprovação de renda |
| **C** | `25,0% ≤ PD < 50,0%` | Alto Risco (Atenção) | Comitê de crédito / exigência de garantias |
| **D** | `PD ≥ 50,0%` | Risco Crítico (Subprime) | Recusa recomendada |

---

## Resultados (Dataset de 15.000 Operações — Split 12.000 Treino / 3.000 Teste)

### Validação Cruzada Estratificada (5-Fold, sem vazamento)

| Modelo | ROC-AUC (Média ± DP) | PR-AUC | KS | Brier Score | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Optuna Tuned)** | 0,9082 ± 0,0068 | **0,8194** | 0,6661 | 0,0955 | **0,7290** | 0,8135 | **0,6615** |
| **Logistic Regression (Baseline)** | **0,9095 ± 0,0066** | 0,8146 | **0,6721** | **0,0953** | 0,7237 | 0,8080 | 0,6563 |
| **XGBoost (Default)** | 0,9028 ± 0,0067 | 0,8096 | 0,6603 | 0,0976 | 0,7229 | 0,8037 | 0,6579 |
| **Random Forest** | 0,9014 ± 0,0074 | 0,8092 | 0,6557 | 0,0977 | 0,7271 | **0,8160** | 0,6567 |
| **LightGBM** | 0,9005 ± 0,0068 | 0,8067 | 0,6570 | 0,0984 | 0,7239 | 0,8064 | 0,6576 |

### Avaliação no Conjunto de Teste Cego (`n = 3.000`)

- **XGBoost Tuned + Calibração Isotônica (limiar 0,50):** `ROC-AUC = 0,8872` | `PR-AUC = 0,7992` | `KS = 0,6334` | `Brier = 0,1024` | `F1 = 0,7152` | `Acurácia = 86,83%`
- **XGBoost Tuned + Calibração Isotônica (limiar ótimo F1 = 0,36 aprendido via OOF no treino):** `F1 = 0,7230` | `Recall = 70,89%` | `Precision = 73,76%`
- **Logistic Regression (Baseline):** `ROC-AUC = 0,8903` | `PR-AUC = 0,8003` | `KS = 0,6435` | `Brier = 0,1013` | `F1 = 0,7155`

> **Nota de modelagem:** a Regressão Logística é um baseline linear forte neste conjunto em métricas globais de ordenação (`ROC-AUC`/`KS`), enquanto o XGBoost calibrado entrega maior **PR-AUC (`0,8194` em CV)** e **F1-Score (`0,7290` em CV)** na detecção da classe minoritária inadimplente (`25,77%` da base).

---

## Evidências Visuais

![Análise exploratória e distribuição de risco](reports/figures/01_eda_distribuicao_risco.png)

![Curvas ROC, Precision-Recall e KS](reports/figures/02_model_roc_pr_ks.png)

![Curva de calibração isotônica e matriz de confusão](reports/figures/03_model_calibracao_confusao.png)

![Importância global SHAP](reports/figures/04_shap_explicabilidade.png)

---

## Estrutura do Repositório

```text
tiago-kv-Credit-Risk-Evaluator-Decision-Engine/
├── .github/workflows/ci.yml      # CI em Python 3.11 rodando pytest
├── app/
│   └── app.py                    # Dashboard Streamlit (Gauge, SHAP e simulador What-If)
├── data/
│   ├── raw/credit_risk_dataset.csv
│   └── processed/                # Splits train/test gerados localmente (ignorados no Git)
├── models/
│   ├── best_model.joblib         # XGBoost Tuned + CalibratedClassifierCV (isotônica)
│   ├── logistic_baseline.joblib
│   ├── preprocessor.joblib
│   ├── feature_names.json
│   └── metrics.json
├── notebooks/
│   ├── 01_eda.ipynb              # EDA executada com gráficos salvos
│   ├── 02_model_training.ipynb   # Consolidação do benchmark sem data leakage
│   └── 03_evaluation.ipynb       # ROC, PR, KS, calibração, matriz de confusão e SHAP
├── reports/figures/              # Figuras geradas pelos notebooks
├── src/
│   ├── data_processing.py        # Split pré-transformação e engenharia por linha
│   ├── train.py                  # Pipeline CV, Optuna, calibração isotônica e métricas
│   └── predict.py                # RiskEvaluator (unitário + batch) e TreeSHAP
├── tests/
│   └── test_pipeline.py          # Testes unitários e de integração com base sintética
├── .gitignore
├── LICENSE
├── pytest.ini
└── requirements.txt
```

---

## Execução Local

```powershell
git clone https://github.com/tiago-kv/tiago-kv-Credit-Risk-Evaluator-Decision-Engine.git
cd tiago-kv-Credit-Risk-Evaluator-Decision-Engine
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Rodar testes automatizados (base sintética, zero dependência externa)
python -m pytest -v

# Re-treinar o pipeline completo (Optuna + calibração isotônica)
python -m src.train

# Abrir o simulador Streamlit
streamlit run app/app.py
```
