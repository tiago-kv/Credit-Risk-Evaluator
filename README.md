# Credit Risk Evaluator & Decision Engine

[![CI](https://github.com/tiago-kv/tiago-kv-Credit-Risk-Evaluator-Decision-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/tiago-kv/tiago-kv-Credit-Risk-Evaluator-Decision-Engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn 1.6.1](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost & SHAP](https://img.shields.io/badge/ML-XGBoost%20%7C%20SHAP%20%7C%20Streamlit-1d4ed8)

Motor de decisão de risco de crédito que estima a **Probabilidade de Default (PD)** calibrada, classifica operações em faixas de rating (**A–D**) com diretriz de provisão e gera explicações locais por cliente via **SHAP** em uma interface interativa **Streamlit** com simulador *What-If*.

---

## Principais Melhorias de Engenharia e Modelagem

- **Zero *Data Leakage* e Tratamento de Nulos com Sinal:** o split estratificado (`80% / 20%`) ocorre antes da engenharia de atributos, as features em `src/data_processing.py` são estritamente por linha, e `SimpleImputer(strategy="median", add_indicator=True)` + `RobustScaler` + `OneHotEncoder` rodam dentro de `sklearn.pipeline.Pipeline` em cada fold. Os indicadores explícitos de ausência (`missingindicator_*`) preservam o sinal de campos não informados (`loan_int_rate` e `person_emp_length`), mantendo o mesmo `PR-AUC (0,8197)` do `NaN` nativo do XGBoost com leve ganho em Recall (`0,6615` vs `0,6576`) e compatibilidade total com a Regressão Logística.
- **Otimização de Limiar por Custo Financeiro (`FN = 5× FP`):** em risco de crédito, aprovar um inadimplente custa muito mais do que recusar um bom pagador. Aprendendo o ponto de corte estritamente no treino (*out-of-fold*), o limiar ótimo financeiro (`0,16`) eleva o **Recall de Default de `64,3%` para `83,1%`** e reduz o **custo médio esperado em `22,4%`** (`0,5007 → 0,3887`).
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
| **XGBoost (Optuna Tuned)** | 0,9084 ± 0,0070 | **0,8197** | 0,6665 | **0,0953** | **0,7291** | 0,8135 | **0,6615** |
| **Logistic Regression (Baseline)** | **0,9094 ± 0,0064** | 0,8147 | **0,6718** | 0,0954 | 0,7245 | 0,8096 | 0,6567 |
| **XGBoost (Default)** | 0,9029 ± 0,0065 | 0,8100 | 0,6598 | 0,0975 | 0,7252 | 0,8061 | 0,6599 |
| **Random Forest** | 0,9026 ± 0,0073 | 0,8088 | 0,6560 | 0,0974 | 0,7256 | **0,8142** | 0,6554 |
| **LightGBM** | 0,9002 ± 0,0076 | 0,8065 | 0,6547 | 0,0982 | 0,7261 | 0,8088 | 0,6596 |

### Avaliação no Conjunto de Teste Cego (`n = 3.000`, `773` inadimplentes)

| Política de Decisão (XGBoost Calibrado) | Limiar | Recall (Default) | Precision | F1-Score | Acurácia | Custo Médio (FN=5×FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Padrão** | `0,50` | 64,29% (`497/773`) | **80,29%** | 0,7141 | **86,73%** | 0,5007 |
| **Ótimo F1 (OOF Treino)** | `0,36` | 71,93% (`556/773`) | 73,45% | **0,7268** | 86,07% | — |
| **Ótimo Custo Financeiro (5:1)** | `0,16` | **83,05% (`642/773`)** | 55,68% | 0,6667 | 78,60% | **0,3887 (−22,4%)** |

- **Métricas globais no teste (`XGBoost Calibrado` vs `Logistic Baseline`):** `ROC-AUC = 0,8872` vs `0,8900` | `PR-AUC = 0,7992` vs `0,8001` | `KS = 0,6368` vs `0,6423` | `Brier = 0,1025` vs `0,1013`.

> **Nota de modelagem:** a Regressão Logística é um baseline linear forte neste conjunto em ordenação global (`ROC-AUC`/`KS`), enquanto o XGBoost calibrado entrega maior **PR-AUC (`0,8197`)**, **F1-Score (`0,7291`)** e menor **Brier Score (`0,0953`)** na validação cruzada.

---

## Evidências Visuais

![Análise exploratória e distribuição de risco](reports/figures/01_eda_distribuicao_risco.png)

![Curvas ROC, Precision-Recall e KS](reports/figures/02_model_roc_pr_ks.png)

![Curva de calibração isotônica e matriz de confusão](reports/figures/03_model_calibracao_confusao.png)

![Importância global SHAP](reports/figures/04_shap_explicabilidade.png)

![Custo financeiro esperado vs limiar de decisão](reports/figures/05_custo_limiar_nulos.png)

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
