# Detecção de Anomalias em Transações Bancárias
Este projeto aplica técnicas de Machine Learning para a identificação de fraudes em cartões de crédito. O foco central é a resolução do problema de dados altamente desbalanceados, garantindo a detecção de fraudes sem comprometer a transparência do modelo de Regressão Logística.

  Contexto do Problema

No setor financeiro, a identificação de fraudes enfrenta o desafio do desbalanceamento extremo de classes. A maioria das operações é legítima, enquanto os golpes representam uma fração mínima do volume total.

Este projeto utiliza um conjunto de dados real com 284.807 transações, sendo:

    Normais (Classe 0): 284.315 (99,83%)

    Fraudulentas (Classe 1): 492 (0,17%)

  Limitação da Acurácia

Um sistema que classificasse todas as transações como “normais” teria 99,83% de acurácia, mas falharia em detectar qualquer fraude. Por isso, métricas como ROC AUC e PR AUC foram priorizadas.
---


##  Arquitetura e Engenharia de Dados

O modelo foi estruturado com Pipeline do Scikit-Learn para evitar vazamento de dados e garantir consistência:

    Dados (PCA): Variáveis numéricas (V1 a V28) resultantes de transformação PCA, preservando apenas Time e Amount.

    Divisão Estratificada: Treino (80%) e teste (20%) com stratify=y.

    Padronização (StandardScaler): Escalonamento aplicado em cada etapa.

    Balanceamento de Pesos (class_weight='balanced'): Penalização proporcional à frequência da classe minoritária.

---

## Resultados Visuais

### 1. Desempenho do Modelo (Matriz de Confusão)
O modelo demonstrou uma excelente capacidade de retenção de fraudes reais (Falsos Negativos minimizados), priorizando a segurança financeira da instituição.

![Matriz de Confusão](resultados/matriz_confusao.png)

### 2. Avaliação de Limiares (Curvas ROC e PR)
As curvas evidenciam a capacidade de separação das classes e o desempenho do modelo muito acima da linha de base (prevalência aleatória), validando a eficácia da abordagem.

![Curvas ROC e PR](resultados/curvas_roc_pr.png)

### 3. Explicabilidade e Transparência (XAI)
Para garantir conformidade regulatória e facilitar a auditoria, extraímos os coeficientes do modelo linear para entender o peso de cada variável na decisão automatizada.

![Explicabilidade do Modelo](resultados/explicabilidade.png)

---

##  Como Reproduzir este Projeto

1. Clone este repositório:
   ```bash
   git clone [https://github.com/truework25/deteccao-fraudes-bancarias.git](https://github.com/truework25/deteccao-fraudes-bancarias.git)