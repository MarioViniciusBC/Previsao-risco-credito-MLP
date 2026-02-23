# 🧠 Previsão de Risco de Crédito com Redes Neurais (MLP)

Projeto de ponta a ponta em Machine Learning para previsão de risco de crédito com Redes Neurais Artificiais (MLP). O notebook aborda o fluxo completo: carregamento de dados (Pickle), tuning de hiperparâmetros no scikit-learn, treinamento e avaliação robusta com Matriz de Confusão visual (Yellowbrick) e relatório de métricas de classificação.

---

## 🎯 Objetivo do Projeto

O objetivo principal deste projeto é construir um modelo preditivo capaz de classificar clientes de uma instituição financeira em duas categorias: **bons pagadores** ou **maus pagadores** (risco de inadimplência). 

Para isso, implementamos uma Rede Neural Artificial do tipo *Multi-Layer Perceptron* (MLP), ajustando sua arquitetura e hiperparâmetros para maximizar a capacidade de generalização do algoritmo em dados não vistos.

---

## 🛠️ Tecnologias e Bibliotecas Utilizadas

* **Python 3**
* **Scikit-Learn (`sklearn`)**: Para a construção, treinamento e extração de métricas da Rede Neural.
* **Pickle**: Para o carregamento eficiente da base de dados pré-processada.
* **Yellowbrick**: Para a visualização avançada e interpretação da Matriz de Confusão.
* **Google Colab / Jupyter Notebook**: Ambiente de desenvolvimento.

---

## 🧠 Arquitetura e Configuração do Modelo

O modelo foi construído utilizando a classe `MLPClassifier` com a seguinte parametrização (Ajuste de Hiperparâmetros):

* **`hidden_layer_sizes=(2, 2)`**: Duas camadas ocultas contendo 2 neurônios cada.
* **`activation='relu'`**: Função de ativação Rectified Linear Unit para introduzir não-linearidade.
* **`solver='adam'`**: Otimizador estocástico baseado em gradiente para ajuste dos pesos.
* **`max_iter=1500`**: Limite máximo de épocas de treinamento.
* **`tol=0.00001`**: Critério de tolerância rigoroso para parada antecipada (early stopping) e convergência.

---

## 📊 Avaliação e Métricas



Para garantir que o modelo não está apenas memorizando os dados, mas sim aprendendo os padrões de risco de crédito, a avaliação foi dividida em duas frentes:

1. **Métricas Globais e Detalhadas (`sklearn.metrics`)**:
   * Cálculo da **Acurácia** global (`accuracy_score`).
   * Geração do **Relatório de Classificação** (`classification_report`), extraindo métricas essenciais para bases desbalanceadas, como **Precisão**, **Recall** (Revocação) e **F1-Score**.
2. **Avaliação Visual (`yellowbrick`)**:
   * Plotagem da **Matriz de Confusão**, permitindo visualizar de forma clara a distribuição de Verdadeiros/Falsos Positivos e Negativos.

---
