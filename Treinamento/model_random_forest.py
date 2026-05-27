# ============================================================
# 📊 Credit Default Prediction — Random Forest Pipeline
# ============================================================
#
# Objetivo:
# Treinar e avaliar um modelo Random Forest utilizando
# os arquivos CSV gerados pelos pipelines de pré-processamento.
#
# Características:
# - Leitura de datasets processados
# - GridSearchCV para otimização de hiperparâmetros
# - Avaliação completa do modelo
# - Salvamento de métricas
# - Salvamento de gráficos
# - Salvamento do melhor modelo
# - Código modular e bem documentado
#
# Métricas utilizadas:
# - Accuracy
# - Precision
# - Recall
# - F1-Score
# - ROC-AUC
# - PR-AUC
#
# ============================================================

# ============================================================
# 0 — Imports
# ============================================================

import os
import json
import joblib
import warnings

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

warnings.filterwarnings("ignore")

plt.style.use("ggplot")

# ============================================================
# 1 — Configurações Gerais
# ============================================================

RANDOM_STATE = 42

# Caminhos dos datasets
TRAIN_PATH = "arquivos/exp_008/train_exp008.csv"
TEST_PATH = "arquivos/exp_008/test_exp008.csv"

# Nome da variável alvo
TARGET = "default.payment.next.month"

# Pasta de saída
OUTPUT_DIR = "random_forest_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2 — Leitura dos Dados
# ============================================================

print("Lendo datasets processados...")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print(f"Train shape: {train_df.shape}")
print(f"Test shape : {test_df.shape}")

# ============================================================
# 3 — Separação Features e Target
# ============================================================

X_train = train_df.drop(TARGET, axis=1)
y_train = train_df[TARGET]

X_test = test_df.drop(TARGET, axis=1)
y_test = test_df[TARGET]

print("\nSeparação treino/teste concluída.")

# ============================================================
# 4 — Modelo Base
# ============================================================

rf = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_jobs=-1
)

# ============================================================
# 5 — Espaço de Hiperparâmetros
# ============================================================
#
# n_estimators:
# Número de árvores da floresta.
#
# max_depth:
# Profundidade máxima das árvores.
#
# min_samples_split:
# Número mínimo de amostras para dividir um nó.
#
# min_samples_leaf:
# Número mínimo de amostras em uma folha.
#
# max_features:
# Número de features consideradas por split.
#
# ============================================================

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", "log2"]
}

# ============================================================
# 6 — Grid Search
# ============================================================

print("\nIniciando GridSearchCV...")

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1,
    verbose=2,
    refit=True
)

grid_search.fit(X_train, y_train)

print("\nGrid Search concluído.")

# ============================================================
# 7 — Melhor Modelo
# ============================================================

best_model = grid_search.best_estimator_

print("\nMelhores hiperparâmetros encontrados:")
print(grid_search.best_params_)

print(f"\nMelhor F1 (CV): {grid_search.best_score_:.4f}")

# ============================================================
# 8 — Predições
# ============================================================

y_pred = best_model.predict(X_test)

# Probabilidades necessárias para ROC-AUC e PR-AUC
y_prob = best_model.predict_proba(X_test)[:, 1]

# ============================================================
# 9 — Métricas de Avaliação
# ============================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)

metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": roc_auc,
    "pr_auc": pr_auc
}

print("\n================ MÉTRICAS ================")

for metric_name, metric_value in metrics.items():
    print(f"{metric_name}: {metric_value:.4f}")

# ============================================================
# 10 — Classification Report
# ============================================================

report = classification_report(y_test, y_pred)

print("\n================ CLASSIFICATION REPORT ================")
print(report)

# ============================================================
# 11 — Salvando Métricas
# ============================================================

metrics_path = os.path.join(OUTPUT_DIR, "metrics.json")

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)

print(f"\nMétricas salvas em: {metrics_path}")

# ============================================================
# 12 — Salvando Classification Report
# ============================================================

report_path = os.path.join(
    OUTPUT_DIR,
    "classification_report.txt"
)

with open(report_path, "w") as f:
    f.write(report)

print(f"Classification report salvo em: {report_path}")

# ============================================================
# 13 — Matriz de Confusão
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

cm_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.png"
)

plt.savefig(cm_path, bbox_inches="tight")
plt.close()

print(f"Confusion Matrix salva em: {cm_path}")

# ============================================================
# 14 — Curva ROC
# ============================================================

fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 5))

plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend()

roc_path = os.path.join(
    OUTPUT_DIR,
    "roc_curve.png"
)

plt.savefig(roc_path, bbox_inches="tight")
plt.close()

print(f"ROC Curve salva em: {roc_path}")

# ============================================================
# 15 — Curva Precision-Recall
# ============================================================

precision_curve, recall_curve, _ = precision_recall_curve(
    y_test,
    y_prob
)

plt.figure(figsize=(7, 5))

plt.plot(
    recall_curve,
    precision_curve,
    label=f"PR-AUC = {pr_auc:.4f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")

plt.legend()

pr_path = os.path.join(
    OUTPUT_DIR,
    "precision_recall_curve.png"
)

plt.savefig(pr_path, bbox_inches="tight")
plt.close()

print(f"Precision-Recall Curve salva em: {pr_path}")

# ============================================================
# 16 — Importância das Features
# ============================================================

feature_importances = pd.DataFrame({
    "feature": X_train.columns,
    "importance": best_model.feature_importances_
})

feature_importances = feature_importances.sort_values(
    by="importance",
    ascending=False
)

feature_importances_path = os.path.join(
    OUTPUT_DIR,
    "feature_importances.csv"
)

feature_importances.to_csv(
    feature_importances_path,
    index=False
)

# Top 15 features
top_features = feature_importances.head(15)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=top_features,
    x="importance",
    y="feature"
)

plt.title("Top 15 Feature Importances")

fi_plot_path = os.path.join(
    OUTPUT_DIR,
    "feature_importances.png"
)

plt.savefig(fi_plot_path, bbox_inches="tight")
plt.close()

print(f"Importância das features salva em: {fi_plot_path}")

# ============================================================
# 17 — Resultados do Grid Search
# ============================================================

results_df = pd.DataFrame(grid_search.cv_results_)

results_path = os.path.join(
    OUTPUT_DIR,
    "gridsearch_results.csv"
)

results_df.to_csv(results_path, index=False)

print(f"Resultados do Grid Search salvos em: {results_path}")

# ============================================================
# 18 — Salvando Melhor Modelo
# ============================================================

model_path = os.path.join(
    OUTPUT_DIR,
    "best_random_forest_model.pkl"
)

joblib.dump(best_model, model_path)

print(f"Melhor modelo salvo em: {model_path}")

# ============================================================
# 19 — Salvando Melhores Hiperparâmetros
# ============================================================

best_params_path = os.path.join(
    OUTPUT_DIR,
    "best_params.json"
)

with open(best_params_path, "w") as f:
    json.dump(grid_search.best_params_, f, indent=4)

print(f"Melhores hiperparâmetros salvos em: {best_params_path}")

# ============================================================
# 20 — Finalização
# ============================================================

print("\n================================================")
print("Treinamento e avaliação concluídos com sucesso.")
print("================================================")