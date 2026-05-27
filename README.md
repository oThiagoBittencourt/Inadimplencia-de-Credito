# Predição de Inadimplência com Machine Learning

Projeto desenvolvido para análise comparativa de técnicas de pré-processamento e modelos de aprendizado de máquina aplicados à previsão de inadimplência em cartões de crédito utilizando o dataset **Default of Credit Card Clients**.

[Kaggle Dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)

[Relatório de Planejamento/Resutlados](https://1drv.ms/x/c/fb9381050369e1e9/IQAcv6cw8SPMTIRC-jUJpoR4AUIlBigPYEPMSlBnGzidC2o?e=9h6pmj)

## 📌 Objetivo

Este repositório tem como objetivo armazenar todos os os dados, códigos, experimentos, gráficos, artigos e resultados relacionados ao projeto de previsão de inadimplência utilizando técnicas de Machine Learning.

O estudo investiga o impacto de diferentes estratégias de:

* Escalonamento de dados
* Balanceamento de classes
* Engenharia de atributos
* Tratamento de outliers
* Seleção de atributos

sobre o desempenho de modelos de classificação supervisionada.

---

## 🧠 Modelos Utilizados

Os seguintes algoritmos foram avaliados:

* K-Nearest Neighbors (KNN)
* Regressão Logística
* Random Forest
* XGBoost

Os hiperparâmetros foram ajustados utilizando **Grid Search** com validação cruzada baseada em **F1-score**.

---

## 📊 Dataset

Foi utilizado o dataset:

**Default of Credit Card Clients Dataset**
Disponível no UCI Machine Learning Repository.

Características do conjunto:

* 30.000 registros
* 24 atributos preditivos
* Problema de classificação binária
* Classes desbalanceadas:

  * 77.9% adimplentes
  * 22.1% inadimplentes

---

## ⚙️ Técnicas de Pré-processamento

Os experimentos foram organizados em pipelines incrementais (`EXP_001` até `EXP_008`).

As técnicas avaliadas incluem:

### Escalonamento

* StandardScaler
* RobustScaler

### Balanceamento

* SMOTE
* Condensed Nearest Neighbour (CNN)

### Engenharia de Atributos

Variáveis derivadas:

* Média de atraso nos pagamentos
* Média das faturas
* Razão dívida/limite
* Quantidade de meses em atraso

### Tratamento de Outliers

* Winsorization (1%)

### Seleção de Atributos

* SelectKBest (ANOVA F-test)

---

## 📈 Principais Resultados

### Impacto do Escalonamento

O maior ganho foi observado no KNN:

| Modelo | Sem Escalonamento | StandardScaler |
| ------ | ----------------- | -------------- |
| KNN    | 0.2715            | 0.4553         |

---

### Impacto do Balanceamento

O balanceamento teve o maior impacto geral no desempenho dos modelos.

O método **Condensed Nearest Neighbour (CNN)** apresentou melhor equilíbrio entre precision e recall quando comparado ao SMOTE.

---

### Melhor Resultado Geral

| Modelo        | Accuracy | F1-score | ROC-AUC |
| ------------- | -------- | -------- | ------- |
| Random Forest | 0.8008   | 0.5386   | 0.7740  |
| XGBoost       | 0.8018   | 0.5332   | 0.7690  |
