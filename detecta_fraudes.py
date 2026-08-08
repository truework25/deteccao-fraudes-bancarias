"""
Projeto: Detecção de Anomalias em Transações Bancárias
Autor: Jânio S. Paulino
Github: @truework25
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve
)

# 1. Carregamento dos Dados. 
# O dataset utilizado é o "Credit Card Fraud Detection", disponibilizado via Kaggle/TensorFlow.
# Ele contém transações reais de cartões de crédito europeus. Por questões de privacidade
# e regras de proteção de dados (como LGPD/GDPR), as features originais do cliente foram 
# ocultadas e transformadas matematicamente usando PCA (Resultando nas colunas V1 a V28).
# Apenas as variáveis 'Time' (tempo) e 'Amount' (valor da transação) não foram transformadas.

URL_DATASET = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

print("Carregando o conjunto de dados.")
df = pd.read_csv(URL_DATASET)
df = df.dropna().copy()

print(f"Dataset carregado com sucesso: {df.shape[0]} linhas e {df.shape[1]} colunas.\n")
print("Distribuição das transações (Classe):")
print(df['Class'].value_counts())
print("\nPercentual por classe:")
print((df['Class'].value_counts(normalize=True) * 100).round(4).astype(str) + ' %')

# 2. Separação de Variáveis
X = df.drop(columns=['Class'])
y = df['Class']

# 3. Divisão Estratificada (Treino e Teste)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 4. Pipeline do Modelo
# Encapsula o pré-processamento e o classificador para evitar o vazamento de dados entre treino e teste.
modelo_fraude = Pipeline([
    ('padronizacao', StandardScaler()),
    ('regressao_logistica', LogisticRegression(
        class_weight='balanced',
        max_iter=2000,
        random_state=42
    ))
])

# 5. Treinamento
print("\nTreinando o modelo de Regressão Logística com pesos balanceados...")
modelo_fraude.fit(X_train, y_train)

# 6. Previsões e Probabilidades
limiar = 0.50
probabilidades = modelo_fraude.predict_proba(X_test)
indice_fraude = list(modelo_fraude.classes_).index(1)
y_proba = probabilidades[:, indice_fraude]
y_pred = (y_proba >= limiar).astype(int)

# 7. Métricas de Avaliação
roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)
precision_fraude = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
recall_fraude = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
f1_fraude = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

# 8. Exibição dos Resultados
print('\n' + '=' * 65)
print('DETECÇÃO DE ANOMALIAS EM TRANSAÇÕES BANCÁRIAS')
print('MODELO: REGRESSÃO LOGÍSTICA')
print('=' * 65)

print(f'\nLimiar de decisão: {limiar:.2f}')
print(f'ROC AUC:           {roc_auc:.4f}')
print(f'PR AUC:            {pr_auc:.4f}')
print(f'Precisão anomalia: {precision_fraude:.4f}')
print(f'Recall anomalia:   {recall_fraude:.4f}')
print(f'F1-score anomalia: {f1_fraude:.4f}')

print('\nRelatório de Classificação:')
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=['Transação Normal (0)', 'Transação Anômala (1)'],
        zero_division=0
    )
)

# 9. Cria a Matriz de Confusão. Mostra quantas fraudes reais foram detectadas.
matriz = confusion_matrix(y_test, y_pred, labels=[0, 1])

plt.figure(figsize=(7, 5))
sns.heatmap(
    matriz,
    annot=True,
    fmt='d',
    cmap='Blues',
    cbar=False,
    xticklabels=['Prevista Normal', 'Prevista Anômala'],
    yticklabels=['Real Normal', 'Real Anômala']
)
plt.title('Matriz de Confusão — Regressão Logística')
plt.xlabel('Classificação do Modelo')
plt.ylabel('Classe Real')
plt.tight_layout()
plt.savefig('matriz_confusao.png', dpi=300, bbox_inches='tight')
plt.show()

# 10. Curvas ROC e Precision-Recall
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Curva ROC
fpr, tpr, _ = roc_curve(y_test, y_proba, pos_label=1)
axes[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC AUC = {roc_auc:.4f}')
axes[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Aleatório (AUC = 0.50)')
axes[0].set_title('Curva ROC')
axes[0].set_xlabel('Taxa de Falsos Positivos')
axes[0].set_ylabel('Taxa de Verdadeiros Positivos')
axes[0].grid(alpha=0.3)
axes[0].legend(loc='lower right')

# Curva Precision-Recall
precisao, recall, _ = precision_recall_curve(y_test, y_proba, pos_label=1)
prevalencia = y_test.mean()
axes[1].plot(recall, precisao, color='green', lw=2, label=f'PR AUC = {pr_auc:.4f}')
axes[1].axhline(y=prevalencia, color='red', linestyle='--', label=f'Baseline (Prevalência = {prevalencia:.4f})')
axes[1].set_title('Curva Precision-Recall')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precisão')
axes[1].grid(alpha=0.3)
axes[1].legend(loc='upper right')

plt.tight_layout()
plt.savefig('curvas_roc_pr.png', dpi=300, bbox_inches='tight')
plt.show()

# 11. Explicabilidade do Modelo (XAI)
coefs = modelo_fraude.named_steps['regressao_logistica'].coef_[0]
df_importancia = pd.DataFrame({
    'Atributo': X.columns,
    'Coeficiente': coefs,
    'Abs_Coeficiente': np.abs(coefs)
}).sort_values(by='Abs_Coeficiente', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(
    data=df_importancia.head(10),
    x='Coeficiente',
    y='Atributo',
    palette='vlag'
)
plt.title('Top 10 Atributos Mais Impactantes no Modelo (Explicabilidade)')
plt.xlabel('Magnitude do Coeficiente (Positivo: Indício de Fraude | Negativo: Indício de Normalidade)')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('explicabilidade.png', dpi=300, bbox_inches='tight')
plt.show()