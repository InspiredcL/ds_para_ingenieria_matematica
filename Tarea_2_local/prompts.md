# Tarea 2, parte 1 — Reducción de Dimensionalidad (solo pre-procesamiento)

> **Objetivo:** practicar distintas técnicas de reducción de variables  

---

## Instrucciones generales

1. Descarga el dataset indicado desde Kaggle.  
2. Carga los datos en un notebook (`pandas`) e inspecciona su forma *(filas × columnas)*.  
3. Estandariza las variables numéricas cuando corresponda (`StandardScaler`).  
4. Aplica la técnica de reducción solicitada.  
5. Reporta en tu notebook:  
   - **Número de componentes** retenidos.  
   - **Porcentaje de varianza explicada** (o criterio equivalente).  
   - Una **visualización 2-D** o 3-D (scatter) coloreada con la etiqueta disponible, si existe.  
   - Una breve conclusión (2-3 frases) sobre si la proyección revela estructura o correlaciones.

---


## Lista de ejercicios

| # | Dataset (Kaggle slug) | Tipo / Dimensión | Técnica de reducción solicitada |
|---|-----------------------|------------------|---------------------------------|
| 1 | `zalando-research/fashionmnist` | 70 000 × 784 (imágenes) | **PCA** → conservar 95 % de la varianza |
| 2 | `mchrishtw/human-activity-recognition-with-smartphones` | 10 299 × 561 (sensores) | **PCA** (scree plot) + **ICA** (10 componentes); compara varianza vs. independencia |
| 3 | `wine-quality` | 6 497 × 11 (químico) | **LDA** (proyección supervisada) → 2 componentes y scatter tintos vs. blancos |
| 4 | `credit-card-fraud` | 284 807 × 30 (numérico) | **t-SNE** y **UMAP** a 2 D; colorea fraude / no fraude |
| 5 | `uci-ml/energy-efficiency` | 768 × 8 (regresión) | **PCA** a 2 D; muestra por qué a veces la reducción **no** es necesaria (varianza explicada ≥ 90 %?) |

---
---

# Parte 2 — Modelos Supervisados sobre Datos Reducidos

## 🎯 Objetivo
Aplicar modelos supervisados sobre datasets con y sin reducción de dimensionalidad, comparando su rendimiento y utilidad.

---

## 📌 Instrucciones Generales

Para cada uno de los datasets usados en la Parte 1:

1. **Prepara los datos**:
   - Usa la versión reducida del dataset (por PCA, ICA, LDA, etc.).
   - Si es necesario, vuelve a calcular la reducción con `scikit-learn`.

2. **Divide el dataset** en conjuntos de entrenamiento y prueba (ej. 80/20).

3. **Entrena al menos dos modelos supervisados**:
   - Para clasificación: `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, etc.
   - Para regresión: `LinearRegression`, `Ridge`, `RandomForestRegressor`, etc.

4. **Evalúa el rendimiento**:
   - Clasificación: `accuracy`, `precision`, `recall`, `F1-score`, `confusion_matrix`, `ROC-AUC`.
   - Regresión: `MAE`, `RMSE`, `R²`.

5. **Compara resultados**:
   - Entrena los mismos modelos usando las **features originales** (sin reducción).
   - Compara el rendimiento con y sin reducción de dimensionalidad.
   - Usa una tabla o resumen visual.

---

## 📊 Reporte Esperado para Cada Dataset

- ✅ Código bien comentado y organizado.
- 📈 Visualizaciones o métricas de evaluación.
- 📊 Tabla comparativa con rendimiento con vs. sin reducción.
- 💬 Mini-conclusión: ¿ayudó la reducción? ¿Cuál modelo funcionó mejor?

---

## 💡 Sugerencias por Dataset

| Dataset                           | Tipo         | Modelos recomendados                          |
|----------------------------------|--------------|-----------------------------------------------|
| Fashion MNIST                    | Clasificación| Logistic Regression, SVM, k-NN                 |
| Human Activity Recognition       | Clasificación| Random Forest, k-NN, Gradient Boosting         |
| Wine Quality                     | Clasificación| Logistic Regression, k-NN, LDA                 |
| Credit Card Fraud Detection      | Clasificación| Logistic Regression, Random Forest             |
| Energy Efficiency (regresión)    | Regresión    | Linear Regression, Ridge, Random Forest        |

---

## 📝 Reflexión Final

Al final del notebook, agrega una sección:

## 📌 Reflexión General
- ¿En qué casos la reducción de dimensionalidad **mejoró o perjudicó** el rendimiento?
- ¿Qué técnica y modelo te parecieron más adecuados para cada tipo de datos?
- ¿Recomendarías aplicar reducción de dimensionalidad antes de modelar?

---

Enlaces a los Datasets
Fashion MNIST (imágenes de ropa, 70,000 × 784)

Kaggle: https://www.kaggle.com/datasets/zalando-research/fashionmnist

Human Activity Recognition with Smartphones (sensores, 10,299 × 561)

Kaggle: https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones

Wine Quality (vino tinto y blanco, 6,497 × 11)

Kaggle: https://www.kaggle.com/datasets/rajyellow46/wine-quality

Credit Card Fraud Detection (transacciones, 284,807 × 30)

Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Energy Efficiency (regresión, 768 × 8)

Kaggle: https://www.kaggle.com/datasets/ujjwalchowdhury/energy-efficiency-data-set



### Entrega

- Notebook (.ipynb) bien comentado.  
- Incluye gráficos y celdas con los valores de varianza explicada / independencia.  
- Una sección final “Conclusiones” (máx. ½ página) donde resumas qué técnica te pareció más informativa para cada dataset.

---

## 1. Fashion MNIST: Parte I.

### 1.1. Descarga el dataset indicado desde Kaggle.
### 1.2. Carga los datos en un notebook (`pandas`) e inspecciona su forma *(filas × columnas)*.
### 1.3. Estandariza las variables numéricas cuando corresponda (`StandardScaler`).
### 1.4. Aplica la técnica de reducción solicitada.
### 1.5. Reporta en tu notebook:
#### 1.5.1. **Número de componentes** retenidos.
#### 1.5.2. **Porcentaje de varianza explicada** (o criterio equivalente).
#### 1.5.3. Una **visualización 2-D** o 3-D (scatter) coloreada con la etiqueta disponible, si existe.
#### 1.5.4. Una breve conclusión (2-3 frases) sobre si la proyección revela estructura o correlaciones.


---

## 1. Fashion MNIST: Parte II.

### 1.1. **Prepara los datos**:
#### 1.1.1 Usa la versión reducida del dataset (por PCA, ICA, LDA, etc.).
#### 1.1.2 Si es necesario, vuelve a calcular la reducción con `scikit-learn`.

### 1.2. **Divide el dataset** en conjuntos de entrenamiento y prueba (ej. 80/20).

### 1.3. **Entrena al menos dos modelos supervisados con la versión reducida**:
#### 1.3.1 Para clasificación: `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, etc.
#### 1.3.2 Para regresión: `LinearRegression`, `Ridge`, `RandomForestRegressor`, etc.

### 1.4. **Evalúa el rendimiento**:
#### 1.4.1 Clasificación: `accuracy`, `precision`, `recall`, `F1-score`, `confusion_matrix`, `ROC-AUC`.
#### 1.4.2 Regresión: `MAE`, `RMSE`, `R²`.

### 1.5. **Compara resultados**:
#### 1.5.1 Entrena los mismos modelos usando las **features originales** (sin reducción).
#### 1.5.2 Compara el rendimiento con y sin reducción de dimensionalidad.
#### 1.5.3 Usa una tabla o resumen visual.

---

import os
import kagglehub
import pandas as pd
import matplotlib as mpl
import numpy as np
from matplotlib import cm
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline

# Download latest version
path = kagglehub.dataset_download("zalando-research/fashionmnist")
print("-- Archivos en el directorio --")
for file in os.listdir(path):
    print(file)

df_train_fm = pd.read_csv(f"{path}/fashion-mnist_train.csv")
df_test_fm = pd.read_csv(f"{path}/fashion-mnist_test.csv")

X_train_fm = df_train_fm.drop(columns=["label"])
y_train_fm = df_train_fm["label"]
X_test_fm = df_test_fm.drop(columns=["label"])
y_test_fm = df_test_fm["label"]
# X_train_fm.shape, y_train_fm.shape, X_test_fm.shape, y_test_fm.shape

---

Wine Quality:

# Download latest version
path = kagglehub.dataset_download("rajyellow46/wine-quality")
print("\nFiles in path directory:")
for file in os.listdir(path):
    print(file)
# Carga
df_wq = pd.read_csv(f"{path}/winequalityN.csv")
# Forma
print(
    f"Numero de filas: {df_wq.shape[0]}, Numero de columnas: {df_wq.shape[1]}"
)
# Separar variables (X) y etiquetas (y)
X_wq = df_wq.drop(columns=["quality"])
y_wq = df_wq["quality"]
# Separar en entrenamiento y prueba
from sklearn.model_selection import train_test_split
X_train_wq, X_test_wq, y_train_wq, y_test_wq = train_test_split(
    X_wq, y_wq, test_size=0.2, random_state=0
)
# Aplicamos standard scaler
from sklearn.preprocessing import StandardScaler
# Escalar las variables numéricas
scaler_wq = StandardScaler()
X_train_wq_scaled = scaler_wq.fit_transform(X_train_wq)
X_test_wq_scaled = scaler_wq.transform(X_test_wq)

# Aplica lda tomando como entrada X_train_wq_scaled y X_test_wq_scaled

# Reporta:
# 1. Número de componentes retenidos.
# 2. Porcentaje de varianza explicada (o criterio equivalente).
# 3. Una **visualización 2-D** o 3-D (scatter) coloreada con la etiqueta disponible, si existe.
# 5. Una breve conclusión (2-3 frases) sobre si la proyección revela estructura o correlaciones.